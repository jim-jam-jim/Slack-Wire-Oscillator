"""(1) Inverse model: free-decay accelerometer record -> mass M, anchor distance b, slack h.
       Trained on the dataset (accelerometer channel AZ), applied to the 10 measured free decays.
   (2) Experimental-data model: LSTM trained only on the measured forced records
       (measured force -> low-passed measured AZ), tested on held-out records and
       compared with the numerical model for the same records.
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
from scipy.signal import butter, filtfilt

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from io_utils import load_all          # noqa: E402

ROOT = HERE.parents[1]
D = ROOT / "dataset"
OUT = ROOT / "outputs" / "v2" / "ml"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)
FS = 1000
_b20, _a20 = butter(2, 20 / (FS / 2)); _b12, _a12 = butter(2, 12 / (FS / 2))
plt.rcParams.update({"font.size": 9})
TRUE_EXP = {"M": 0.075, "b": 0.150, "h": 0.028}


def channels(AZ, WIN=1200, PRE=50, DEC=5):
    AZ = np.atleast_2d(AZ).astype(float)
    y = AZ - np.median(AZ[:, -200:], 1, keepdims=True)
    env = filtfilt(_b20, _a20, np.abs(y), axis=1); lps = filtfilt(_b12, _a12, y, axis=1)
    out = np.zeros((len(y), 2, WIN))
    for i in range(len(y)):
        on = int(np.argmax(env[i] > max(0.02, 0.2 * env[i].max())))
        s = max(0, on - PRE)
        e, l = env[i, s:s + WIN], lps[i, s:s + WIN]
        out[i, 0, :len(e)] = e; out[i, 1, :len(l)] = l
    return out[:, :, ::DEC].astype(np.float32)


class Net(nn.Module):
    def __init__(self, nt=3):
        super().__init__()
        c = 32
        self.f = nn.Sequential(nn.Conv1d(2, c, 7, padding=3), nn.GELU(), nn.MaxPool1d(2),
                               nn.Conv1d(c, c, 5, padding=2), nn.GELU(), nn.MaxPool1d(2),
                               nn.Conv1d(c, 2 * c, 5, padding=2), nn.GELU(), nn.MaxPool1d(2),
                               nn.Conv1d(2 * c, 2 * c, 3, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(2 * c * 30, 64), nn.GELU(), nn.Linear(64, 2 * nt))
        self.nt = nt

    def forward(self, x):
        o = self.head(self.f(x))
        return o[:, :self.nt], o[:, self.nt:].clamp(-8, 4)


def inverse():
    fr = pd.read_csv(D / "metadata_free.csv")
    d = np.load(D / "free.npz")
    ok = (fr.n_engagements > 0).values           # decays with at least one wire engagement
    X = channels(d["AZ"][:, :2000])
    Y = fr[["M", "b", "h"]].values.astype(np.float32)
    tr = ok & fr.split.isin(["train"]).values
    va = ok & (fr.split == "val").values
    te = ok & (fr.split == "test").values
    ex = ok & (fr.split == "test_experimental").values
    ym, ys = Y[tr].mean(0), Y[tr].std(0)
    xs = float(np.abs(X[tr]).std())
    nets = []
    for seed in range(5):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
        best, st = 1e9, None
        xv, yv = torch.tensor(X[va] / xs), torch.tensor((Y[va] - ym) / ys)
        for ep in range(250):
            net.train(); idx = rng.permutation(np.where(tr)[0])
            for b in range(0, len(idx), 32):
                j = idx[b:b + 32]
                xa = X[j].copy()
                for i in range(len(xa)):
                    xa[i] = np.roll(xa[i], rng.integers(-6, 7), -1)
                xa *= rng.uniform(0.85, 1.15, (len(xa), 1, 1)).astype(np.float32)
                xa += rng.normal(0, 0.003, xa.shape).astype(np.float32)
                mu, lv = net(torch.tensor(xa / xs)); y = torch.tensor((Y[j] - ym) / ys)
                loss = (0.5 * (lv + (y - mu) ** 2 / lv.exp())).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                mu, lv = net(xv); vl = (0.5 * (lv + (yv - mu) ** 2 / lv.exp())).mean().item()
            if vl < best:
                best, st = vl, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(st); nets.append(net)
        print(f"  inverse CNN seed {seed}: val NLL {best:.3f}", flush=True)

    def predict(Xin):
        mus, vs = [], []
        with torch.no_grad():
            for n in nets:
                mu, lv = n(torch.tensor(Xin / xs)); mus.append(mu.numpy() * ys + ym); vs.append(lv.exp().numpy() * ys ** 2)
        mus, vs = np.array(mus), np.array(vs)
        return mus.mean(0), np.sqrt(vs.mean(0) + mus.var(0))

    names = ["M", "b", "h"]
    res = {}
    for nm, m in (("test configurations", te), ("experimental configuration (dataset)", ex)):
        mu, sd = predict(X[m])
        res[nm] = {t: {"MAE": float(np.mean(np.abs(mu[:, i] - Y[m, i]))),
                       "MAPE_%": float(np.mean(np.abs(mu[:, i] - Y[m, i]) / Y[m, i]) * 100),
                       "cover95_%": float(np.mean(np.abs(mu[:, i] - Y[m, i]) < 1.96 * sd[:, i]) * 100)} for i, t in enumerate(names)}
    free, _ = load_all()
    rn = [k for k in free if k not in ("Free_T3", "Free_T8")]
    Xr = channels(np.stack([free[k]["AZ"] for k in rn]))
    mu, sd = predict(Xr)
    res["measured free decays"] = {k: {t: [float(mu[i, j]), float(sd[i, j])] for j, t in enumerate(names)} for i, k in enumerate(rn)}
    res["measured summary"] = {t: {"mean": float(mu[:, j].mean()), "spread": float(mu[:, j].std()), "true": TRUE_EXP[t],
                                   "error_%": float(abs(mu[:, j].mean() - TRUE_EXP[t]) / TRUE_EXP[t] * 100)} for j, t in enumerate(names)}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for j, (t, unit, s) in enumerate((("M", "g", 1000), ("b", "cm", 100), ("h", "cm", 100))):
        ax[j].errorbar(np.arange(len(rn)), mu[:, j] * s, yerr=1.96 * sd[:, j] * s, fmt="o", color="C0", label="CNN estimate (95 %)")
        ax[j].axhline(TRUE_EXP[t] * s, color="k", ls="--", label="measured on rig")
        ax[j].set_xticks(range(len(rn)), [k.replace("Free_", "") for k in rn])
        ax[j].set(title=f"Estimated {t} from measured free decays", ylabel=f"{t} [{unit}]"); ax[j].grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT / "inverse_measured.png", dpi=120); plt.close()
    return res


# ------------------------------------------------------------------ experimental-data LSTM
class Seq(nn.Module):
    def __init__(self, h=48):
        super().__init__()
        self.rnn = nn.LSTM(1, h, num_layers=2, batch_first=True); self.out = nn.Linear(h, 1)

    def forward(self, x):
        z, _ = self.rnn(x); return self.out(z).squeeze(-1)


def experimental_model():
    _, forced = load_all()
    names = list(forced)
    DS = 10
    bF, aF = butter(4, 40 / 500)
    F = np.stack([filtfilt(bF, aF, np.nan_to_num(forced[k]["Force"]) - np.nanmean(forced[k]["Force"]))[::DS] for k in names]) * 1000
    Y = np.stack([filtfilt(_b12, _a12, forced[k]["AZ"] - np.median(forced[k]["AZ"]))[::DS] for k in names])
    num = np.load(ROOT / "outputs" / "v2" / "experiments" / "numerical_matched.npz")
    Yn = np.stack([filtfilt(_b12, _a12, a.astype(float) - np.median(a))[::DS] for a in num["forced_AZ"]])
    nidx = {n: i for i, n in enumerate(num["forced_names"])}
    train = ["Forced_Sample1_T1", "Forced_Sample1_T2", "Forced_Sample1_T4", "Forced_Sample1_T6", "Forced_Sample1_T8", "Forced_Sample1_T9"]
    val = ["Forced_Sample1_T3"]
    test = ["Forced_Sample1_T7", "Forced_Sample1_T10", "Forced_Sample1_T5"]
    fs_, ys_ = F.std(), Y.std()
    L = 200   # 2 s chunks
    def chunks(ks):
        xs, ys = [], []
        for k in ks:
            i = names.index(k)
            for s in range(100, F.shape[1] - L, 50):
                xs.append(F[i, s:s + L] / fs_); ys.append(Y[i, s:s + L] / ys_)
        return torch.tensor(np.array(xs)[..., None], dtype=torch.float32), torch.tensor(np.array(ys), dtype=torch.float32)
    Xt, Yt = chunks(train); Xv, Yv = chunks(val)
    torch.manual_seed(0); net = Seq(); opt = torch.optim.AdamW(net.parameters(), 2e-3)
    best, st = 1e9, None
    for ep in range(150):
        net.train(); perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 32):
            j = perm[b:b + 32]; loss = ((net(Xt[j])[:, 20:] - Yt[j][:, 20:]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = ((net(Xv)[:, 20:] - Yv[:, 20:]) ** 2).mean().item()
        if vl < best:
            best, st = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(st)
    res = {}
    fig, ax = plt.subplots(len(test), 1, figsize=(10, 7), sharex=True)
    for a_, k in zip(ax, test):
        i = names.index(k)
        with torch.no_grad():
            p = net(torch.tensor(F[i][None, :, None] / fs_, dtype=torch.float32))[0].numpy() * ys_
        y, yn = Y[i], Yn[nidx[k]]
        sl = slice(100, None)
        nr = lambda q: float(np.sqrt(np.mean((q[sl] - y[sl]) ** 2)) / y[sl].std())
        corr = lambda q: float(np.corrcoef(q[sl], y[sl])[0, 1])
        rms = lambda q: float(np.sqrt(np.mean(q[sl] ** 2)))
        res[k] = {"NRMSE_experimental_LSTM": nr(p), "NRMSE_numerical": nr(yn),
                  "corr_experimental_LSTM": corr(p), "corr_numerical": corr(yn),
                  "rms_measured_g": rms(y), "rms_LSTM_g": rms(p), "rms_numerical_g": rms(yn)}
        t = np.arange(len(y)) / 100
        a_.plot(t, y, "k", lw=1, label="measured (12 Hz low-pass)")
        a_.plot(t, yn, "C0", lw=0.9, label="numerical model")
        a_.plot(t, p, "C3", lw=0.9, label="LSTM trained on experimental data")
        a_.set(xlim=(3, 7), ylabel="AZ [g]", title=f"{k} (held-out record)"); a_.grid(alpha=0.3)
    ax[0].legend(fontsize=7); ax[-1].set_xlabel("time [s]")
    plt.tight_layout(); plt.savefig(OUT / "experimental_lstm.png", dpi=120); plt.close()
    return res


if __name__ == "__main__":
    out = {"inverse": inverse()}
    print(json.dumps(out["inverse"]["measured summary"], indent=1), flush=True)
    out["experimental_lstm"] = experimental_model()
    (OUT / "inverse_and_experimental.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["experimental_lstm"], indent=1))
