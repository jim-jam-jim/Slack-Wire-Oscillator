"""Forward models: measured force f(t) (+ slack, stiffness setting) -> displacement x(t).

Simulation mode: no measured response is fed back, so a model can be used offline
to predict the response to a planned forcing (what the control step needs).

Models (all at 100 Hz)
  Physics : calibrated simulator with nominal M, c, Fc (physics_baseline.py)
  Linear  : FIR ridge regression on 1.5 s of force history (linear system ID baseline)
  MLP     : nonlinear FIR (NARX-type without output feedback) on the same window + slack, k
  LSTM    : 2-layer LSTM over [f, slack, k]
  Hybrid  : LSTM over [f, slack, k, x_phys] predicting the residual x - x_phys
Metrics : NRMSE of x(t) (whole record), peak |x| error, and steady-state FRC amplitude for sine dwells.
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt

from common import OUT, load_family, nrmse

torch.set_num_threads(8)
FAMS = ["sine", "random", "sweep_up", "sweep_down"]
DS = 10            # 1 kHz -> 100 Hz
LAGS = 150         # 1.5 s force history for FIR models
CHUNK = 1000       # 10 s training chunks for sequence models
_b, _a = butter(4, 40 / 500)


def load():
    recs = []
    for fam in FAMS:
        m, d = load_family(fam)
        ph = np.load(OUT / f"phys_{fam}.npz")["x_phys"]
        F = filtfilt(_b, _a, d["Force"].astype(float), axis=1)[:, ::DS]
        x = d["x"][:, ::DS].astype(float)
        for i in range(len(m)):
            recs.append(dict(family=fam, split=m.split[i], run_id=m.run_id[i],
                             slack=m.slack_factor[i], k=m.k_factor[i],
                             F=F[i].astype(np.float32), x=(x[i] * 1000).astype(np.float32),
                             xp=(ph[i] * 1000).astype(np.float32),
                             freq=m.get("force_freq_hz", pd.Series([np.nan] * len(m)))[i]))
    return recs


# ------------------------------------------------------------ FIR features
def lagmat(F, L=LAGS):
    Fp = np.concatenate([np.zeros(L - 1, np.float32), F])
    idx = np.arange(len(F))[:, None] + np.arange(L)[None, :]
    return Fp[idx][:, ::-1]          # column 0 = current force


def fir_xy(recs, stride=3):
    X, Y = [], []
    for r in recs:
        Lm = lagmat(r["F"])[::stride]
        st = np.tile([r["slack"], r["k"]], (len(Lm), 1)).astype(np.float32)
        X.append(np.hstack([Lm, st]))
        Y.append(r["x"][::stride])
    return np.vstack(X), np.concatenate(Y)


def fit_linear(recs, lam=1.0):
    X, Y = fir_xy(recs)
    X = X[:, :LAGS]                          # linear in force only
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ Y)
    return lambda r: lagmat(r["F"]) @ w[:-1] + w[-1]


class MLP(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.n = nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                               nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, x):
        return self.n(x).squeeze(-1)


def fit_mlp(recs, val, epochs=40):
    X, Y = fir_xy(recs)
    Xv, Yv = fir_xy(val, stride=5)
    fs, ys = float(np.abs(X[:, :LAGS]).std()), float(Y.std())
    norm = lambda X: np.hstack([X[:, :LAGS] / fs, X[:, LAGS:] - 1]).astype(np.float32)
    Xt, Yt = torch.tensor(norm(X)), torch.tensor(Y / ys, dtype=torch.float32)
    Xvt, Yvt = torch.tensor(norm(Xv)), torch.tensor(Yv / ys, dtype=torch.float32)
    torch.manual_seed(0)
    net = MLP(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, state = 1e9, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 1024):
            j = perm[b:b + 1024]
            loss = ((net(Xt[j]) - Yt[j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            vl = ((net(Xvt) - Yvt) ** 2).mean().item()
        if vl < best:
            best, state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    print(f"  MLP best val MSE (norm) {best:.4f}")

    def pred(r):
        Lm = lagmat(r["F"])
        st = np.tile([r["slack"], r["k"]], (len(Lm), 1))
        with torch.no_grad():
            return net(torch.tensor(norm(np.hstack([Lm, st])))).numpy() * ys
    return pred


# ------------------------------------------------------------ sequence models
class Seq(nn.Module):
    def __init__(self, d_in, h=96, zero_out=False):
        super().__init__()
        self.inp = nn.Linear(d_in, h)
        self.rnn = nn.LSTM(h, h, num_layers=2, batch_first=True)
        self.out = nn.Linear(h, 1)
        if zero_out:                      # hybrid starts exactly at the physics prediction
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        z, _ = self.rnn(torch.tanh(self.inp(x)))
        return self.out(z).squeeze(-1)


def seq_inputs(r, fs, xs, hybrid):
    n = len(r["F"])
    cols = [r["F"] / fs, np.full(n, r["slack"] - 1), np.full(n, r["k"] - 1)]
    if hybrid:
        cols.append(r["xp"] / xs)
    return np.stack(cols, 1).astype(np.float32)


def chunks(recs, fs, xs, hybrid):
    X, Y = [], []
    for r in recs:
        inp = seq_inputs(r, fs, xs, hybrid)
        tgt = (r["x"] - (r["xp"] if hybrid else 0)) / xs
        for s in range(0, len(inp) - CHUNK + 1, CHUNK):
            X.append(inp[s:s + CHUNK]); Y.append(tgt[s:s + CHUNK])
    return torch.tensor(np.array(X)), torch.tensor(np.array(Y), dtype=torch.float32)


def fit_seq(recs, val, hybrid, epochs=80):
    fs = float(np.std(np.concatenate([r["F"] for r in recs])))
    xs = float(np.std(np.concatenate([r["x"] for r in recs])))
    Xt, Yt = chunks(recs, fs, xs, hybrid)
    Xv, Yv = chunks(val, fs, xs, hybrid)
    torch.manual_seed(1)
    net = Seq(Xt.shape[-1], zero_out=hybrid)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * ((len(Xt) + 31) // 32))
    best, state = 1e9, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 32):
            j = perm[b:b + 32]
            loss = ((net(Xt[j])[:, 20:] - Yt[j][:, 20:]) ** 2).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            vl = ((net(Xv) - Yv) ** 2).mean().item()
        if vl < best:
            best, state = vl, {k: v.clone() for k, v in net.state_dict().items()}
        if ep % 10 == 9:
            print(f"  {'Hybrid' if hybrid else 'LSTM'} epoch {ep+1}: val {vl:.4f} (best {best:.4f})", flush=True)
    net.load_state_dict(state)

    def pred(r):
        with torch.no_grad():
            y = net(torch.tensor(seq_inputs(r, fs, xs, hybrid))[None])[0].numpy() * xs
        return y + (r["xp"] if hybrid else 0)
    return pred


_bh, _ah = butter(2, 0.3 / 50, "high")


def evaluate(models, recs):
    """nrmse: whole x(t). nrmse_dyn: after a 0.3 Hz high-pass, i.e. the oscillation without the
    quasi-static resting offset that Coulomb friction leaves (largely unpredictable)."""
    rows = []
    for r in recs:
        for name, f in models.items():
            yh = f(r)
            y = r["x"]
            row = dict(model=name, family=r["family"], split=r["split"], run_id=r["run_id"],
                       nrmse=float(nrmse(y, yh)),
                       nrmse_dyn=float(nrmse(filtfilt(_bh, _ah, y), filtfilt(_bh, _ah, yh))), peak_err_pct=float(abs(np.abs(yh).max() - np.abs(y).max()) / np.abs(y).max() * 100))
            if r["family"] == "sine":
                ss = slice(500, None)
                row["amp_true"] = float(0.5 * np.ptp(y[ss]))
                row["amp_pred"] = float(0.5 * np.ptp(yh[ss]))
                row["freq"] = float(r["freq"])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recs = load()
    tr = [r for r in recs if r["split"] == "train"]
    va = [r for r in recs if r["split"] == "val"]
    te = [r for r in recs if r["split"] in ("test", "test_unseen_slack")]
    print(f"train {len(tr)} val {len(va)} test {len(te)} records")
    models = {"Physics (nominal)": lambda r: r["xp"]}
    print("Linear FIR ..."); models["Linear FIR"] = fit_linear(tr)
    print("MLP ..."); models["MLP (NFIR)"] = fit_mlp(tr, va)
    print("LSTM ..."); models["LSTM"] = fit_seq(tr, va, hybrid=False)
    print("Hybrid ..."); models["Hybrid physics+LSTM"] = fit_seq(tr, va, hybrid=True)

    df = evaluate(models, te)
    df.to_csv(OUT / "forward_scores.csv", index=False)
    summ = df.groupby(["model", "split"]).agg(nrmse_median=("nrmse", "median"), nrmse_dyn_median=("nrmse_dyn", "median"),
                                              peak_err_pct=("peak_err_pct", "median")).round(3)
    fam = df.pivot_table(index="model", columns="family", values="nrmse_dyn", aggfunc="median").round(3)
    print(summ.to_string()); print(fam.to_string())
    s = df[df.family == "sine"]
    frc = s.groupby("model")[["amp_pred", "amp_true"]].apply(lambda g: float(np.median(np.abs(g.amp_pred - g.amp_true) / (g.amp_true + 1e-3) * 100)))
    print("FRC amplitude median abs error %:\n", frc.round(1).to_string())
    (OUT / "forward_summary.json").write_text(json.dumps({
        "by_split": summ.reset_index().to_dict("records"),
        "by_family_median_nrmse_dyn": fam.reset_index().to_dict("records"),
        "frc_amp_err_pct": frc.to_dict()}, indent=1, default=float))

    # plots: example traces, FRC
    names = list(models)
    ex = [next(r for r in te if r["family"] == f and r["split"] == "test_unseen_slack") for f in ("random", "sine", "sweep_up")]
    fig, ax = plt.subplots(3, 1, figsize=(12, 9))
    for a, r in zip(ax, ex):
        t = np.arange(len(r["x"])) / 100
        a.plot(t, r["x"], "k", lw=2, label="true")
        for nm, c in zip(names, ("C7", "C1", "C2", "C0", "C3")):
            a.plot(t, models[nm](r), color=c, lw=1, label=nm)
        a.set(title=f"{r['run_id']} ({r['family']}, unseen slack x{r['slack']:.2f})", ylabel="x [mm]")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7, ncol=3); ax[-1].set_xlabel("time [s]")
    plt.tight_layout(); plt.savefig(OUT / "forward_examples.png", dpi=95); plt.close()

    fig, ax = plt.subplots(1, len(names), figsize=(4 * len(names), 3.8), sharey=True)
    for a, nm in zip(ax, names):
        g = s[s.model == nm]
        a.scatter(g.freq, g.amp_true, s=8, c="k", label="true")
        a.scatter(g.freq, g.amp_pred, s=8, c="C3", alpha=0.6, label="predicted")
        a.set(title=nm, xlabel="forcing frequency [Hz]"); a.grid(alpha=0.3)
    ax[0].set_ylabel("steady amplitude [mm]"); ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "forward_frc.png", dpi=95); plt.close()
    print("saved to", OUT)


if __name__ == "__main__":
    main()
