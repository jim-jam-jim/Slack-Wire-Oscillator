"""Forward data-driven models trained on the dataset, compared with the numerical model.

A. Response-feature models (vibration-control view): (M, b, a, A, f) -> steady amplitude of x,
   wire engagements per second, RMS acceleration.  Models: MLP and gradient-boosted trees.
   Free vibration: (M, b, a, x0) -> number of wire engagements and final rest position.
B. Sequence model: LSTM that predicts the forced displacement x(t) from F(t) and (M, b, a)
   (100 Hz, simulation mode: no measured response is fed back).
Evaluation: 'test' configurations (unseen during training) and the held-out experimental configuration.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "dataset"
OUT = ROOT / "outputs" / "v2" / "ml"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)
plt.rcParams.update({"font.size": 9})


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def feature_models():
    Fr = pd.read_csv(D / "metadata_forced.csv")
    X = Fr[["M", "b", "a", "A_N", "f_hz"]].values
    targets = {"log10 steady amplitude": np.log10(Fr.ss_amp_x_m.values * 100 + 1e-3),
               "engagements per s": Fr.engagements_per_s.values,
               "log10 RMS acceleration": np.log10(Fr.ss_rms_acc.values + 1e-4)}
    tr = Fr.split.isin(["train", "val"]).values
    te, ex = (Fr.split == "test").values, (Fr.split == "test_experimental").values
    sc = StandardScaler().fit(X[tr])
    res, preds = {}, {}
    for name, y in targets.items():
        res[name] = {}
        for mname, mdl in (("MLP", MLPRegressor(hidden_layer_sizes=(128, 128, 64), max_iter=1500, early_stopping=True, random_state=0, alpha=1e-4)),
                           ("Gradient boosting", HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, random_state=0))):
            mdl.fit(sc.transform(X[tr]), y[tr])
            p = mdl.predict(sc.transform(X))
            preds[(name, mname)] = p
            res[name][mname] = {"R2_test": r2(y[te], p[te]), "MAE_test": float(np.mean(np.abs(y[te] - p[te]))),
                                "R2_experimental_config": r2(y[ex], p[ex]), "MAE_experimental_config": float(np.mean(np.abs(y[ex] - p[ex])))}
    # FRC plot at the experimental configuration: numerical vs ML
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sel = Fr[ex]
    for A, c in zip(sorted(sel.A_N.unique()), plt.cm.viridis(np.linspace(0, 0.9, 5))):
        g = sel[np.isclose(sel.A_N, A)].sort_values("f_hz")
        idx = g.index.values
        ax[0].plot(g.f_hz, g.ss_amp_x_m * 100, "o-", color=c, ms=3, label=f"numerical, A = {A} N")
        ax[0].plot(g.f_hz, 10 ** preds[("log10 steady amplitude", "Gradient boosting")][idx], "x--", color=c, ms=5)
        ax[1].plot(g.f_hz, g.engagements_per_s, "o-", color=c, ms=3)
        ax[1].plot(g.f_hz, preds[("engagements per s", "Gradient boosting")][idx], "x--", color=c, ms=5)
    ax[0].set(yscale="log", xlabel="forcing frequency [Hz]", ylabel="steady amplitude of x [cm]",
              title="Experimental configuration: numerical (o) vs ML (x)")
    ax[1].set(xlabel="forcing frequency [Hz]", ylabel="wire engagements per second", title="Engagement rate: numerical (o) vs ML (x)")
    ax[0].legend(fontsize=7)
    for a in ax: a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "frc_numerical_vs_ml.png", dpi=120); plt.close()

    # free vibration features
    fr = pd.read_csv(D / "metadata_free.csv")
    Xf = np.column_stack([fr.M, fr.b, fr.a, fr.x0_m.abs()])
    trf = fr.split.isin(["train", "val"]).values; tef = (fr.split == "test").values
    scf = StandardScaler().fit(Xf[trf])
    for name, y in (("free: number of engagements", fr.n_engagements.values.astype(float)),
                    ("free: |final rest position| [cm]", fr.final_x_m.abs().values * 100)):
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0).fit(scf.transform(Xf[trf]), y[trf])
        p = m.predict(scf.transform(Xf))
        res[name] = {"Gradient boosting": {"R2_test": r2(y[tef], p[tef]), "MAE_test": float(np.mean(np.abs(y[tef] - p[tef])))}}
    return res


# ------------------------------------------------------------------ LSTM for forced x(t)
class Seq(nn.Module):
    def __init__(self, d_in, h=96):
        super().__init__()
        self.inp = nn.Linear(d_in, h)
        self.rnn = nn.LSTM(h, h, num_layers=2, batch_first=True)
        self.out = nn.Linear(h, 1)

    def forward(self, x):
        z, _ = self.rnn(torch.tanh(self.inp(x)))
        return self.out(z).squeeze(-1)


def lstm_forced(n_train=2500, epochs=35):
    Fr = pd.read_csv(D / "metadata_forced.csv")
    d = np.load(D / "forced.npz")
    keep = ~Fr.exceeds_rod.values
    ds = 5  # 500 Hz -> 100 Hz
    x = d["x"][:, ::ds] * 100          # cm
    F = d["F"][:, ::ds]
    par = Fr[["M", "b", "a"]].values
    mu_p, sd_p = par.mean(0), par.std(0)

    def inputs(idx):
        n, T = len(idx), x.shape[1]
        st = np.repeat(((par[idx] - mu_p) / sd_p)[:, None, :], T, 1)
        return np.concatenate([F[idx][..., None], st], -1).astype(np.float32)

    rng = np.random.default_rng(0)
    tr_idx = np.where(keep & (Fr.split == "train").values)[0]
    tr_idx = rng.choice(tr_idx, min(n_train, len(tr_idx)), replace=False)
    va_idx = np.where(keep & (Fr.split == "val").values)[0][:400]
    te_idx = np.where(keep & (Fr.split == "test").values)[0]
    ex_idx = np.where(keep & (Fr.split == "test_experimental").values)[0]
    xs = float(x[tr_idx].std())
    Xt, Yt = torch.tensor(inputs(tr_idx)), torch.tensor(x[tr_idx] / xs, dtype=torch.float32)
    Xv, Yv = torch.tensor(inputs(va_idx)), torch.tensor(x[va_idx] / xs, dtype=torch.float32)
    torch.manual_seed(0)
    net = Seq(Xt.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * ((len(Xt) + 31) // 32))
    best, state = 1e9, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 32):
            j = perm[b:b + 32]
            loss = ((net(Xt[j]) - Yt[j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            vl = ((net(Xv) - Yv) ** 2).mean().item()
        if vl < best:
            best, state = vl, {k: v.clone() for k, v in net.state_dict().items()}
        print(f"  LSTM epoch {ep+1}/{epochs}: val {vl:.4f} (best {best:.4f})", flush=True)
    net.load_state_dict(state)

    def predict(idx):
        out = []
        with torch.no_grad():
            for s in range(0, len(idx), 256):
                out.append(net(torch.tensor(inputs(idx[s:s + 256]))).numpy() * xs)
        return np.concatenate(out)

    def nrmse(idx):
        p = predict(idx)
        y = x[idx]
        e = np.sqrt(np.mean((p - y) ** 2, 1)) / (y.std(1) + 1e-6)
        amp_t = 0.5 * np.ptp(y[:, 500:], 1); amp_p = 0.5 * np.ptp(p[:, 500:], 1)
        return {"NRMSE_median": float(np.median(e)), "amplitude_error_median_%": float(np.median(np.abs(amp_p - amp_t) / (amp_t + 0.05) * 100))}, p

    rte, _ = nrmse(te_idx)
    rex, pex = nrmse(ex_idx)
    torch.save(net.state_dict(), OUT / "lstm_forced.pt")
    # example plot at experimental configuration
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    t = np.arange(x.shape[1]) / 100
    for a_, (A, f) in zip(ax, ((0.7, 2.5), (0.9, 2.9), (0.5, 6.0))):
        k = np.where(np.isclose(Fr.A_N.values[ex_idx], A) & np.isclose(Fr.f_hz.values[ex_idx], f))[0]
        if len(k) == 0:
            continue
        k = k[0]
        a_.plot(t, x[ex_idx[k]], "k", lw=1.4, label="numerical x_n(t)")
        a_.plot(t, pex[k], "C3", lw=1, label="LSTM prediction")
        a_.set(ylabel="x [cm]", title=f"Experimental configuration, A = {A} N, f = {f} Hz (configuration never seen in training)")
        a_.grid(alpha=0.3)
    ax[0].legend(fontsize=8); ax[-1].set_xlabel("time [s]")
    plt.tight_layout(); plt.savefig(OUT / "lstm_forced_examples.png", dpi=120); plt.close()
    return {"train_runs": int(len(tr_idx)), "test": rte, "experimental_config": rex}


if __name__ == "__main__":
    res = {"feature_models": feature_models()}
    print(json.dumps(res, indent=1), flush=True)
    res["lstm_forced"] = lstm_forced()
    (OUT / "forward_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["lstm_forced"], indent=1))
