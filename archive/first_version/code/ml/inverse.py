"""Inverse models: one free decay (AZ) -> string slack and stiffness factors.

This is the 'fast-time' identification step of the digital twin.

Models
  GP   : PCA(20) of the aligned envelope/low-pass channels -> Gaussian process (ARD RBF + noise),
         one GP per target, gives a predictive standard deviation.
  CNN  : 1D-CNN deep ensemble (5 nets) with a Gaussian NLL head (mean + variance),
         trained with shift/scale/noise augmentation for robustness on real data.
Targets: slack_factor (h / h_nominal) and k_factor (stiffness / nominal).
Train: free + degrade 'train'; early stopping on 'val';
Test : 'test' (same slack levels), 'test_unseen_slack' (1.25x, never seen), degrade test sequences.
Also applied to the 10 real free-decay records.
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as Ck
from sklearn.preprocessing import StandardScaler

from common import OUT, load_family, free_decay_channels
import io_utils

TARGETS = ["slack_factor", "k_factor"]
torch.set_num_threads(8)


def build():
    parts = []
    for fam in ("free", "degrade"):
        m, d = load_family(fam)
        X = free_decay_channels(d["AZ"])
        parts.append((m, X))
    meta = pd.concat([p[0] for p in parts], ignore_index=True)
    X = np.concatenate([p[1] for p in parts])
    Y = meta[TARGETS].values.astype(np.float32)
    return meta, X.astype(np.float32), Y


# --------------------------------------------------------------------- GP
def fit_gp(Xtr, Ytr):
    flat = Xtr.reshape(len(Xtr), -1)
    sc1 = StandardScaler().fit(flat)
    pca = PCA(20, random_state=0).fit(sc1.transform(flat))
    Z = pca.transform(sc1.transform(flat))
    sc2 = StandardScaler().fit(Z)
    Z = sc2.transform(Z)
    gps = []
    for j in range(Ytr.shape[1]):
        k = Ck(1.0) * RBF(length_scale=np.ones(Z.shape[1]) * 3, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(1e-2)
        gp = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0)
        gp.fit(Z, Ytr[:, j])
        gps.append(gp)

    def predict(X):
        z = sc2.transform(pca.transform(sc1.transform(X.reshape(len(X), -1))))
        mu, sd = zip(*[g.predict(z, return_std=True) for g in gps])
        return np.stack(mu, 1), np.stack(sd, 1)

    return predict


# --------------------------------------------------------------------- CNN
class Net(nn.Module):
    def __init__(self, nt=2):
        super().__init__()
        c = 32
        self.f = nn.Sequential(
            nn.Conv1d(2, c, 7, padding=3), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(c, c, 5, padding=2), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(c, 2 * c, 5, padding=2), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(2 * c, 2 * c, 3, padding=1), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(2 * c * 30, 64), nn.GELU(), nn.Linear(64, 2 * nt))
        self.nt = nt

    def forward(self, x):
        o = self.head(self.f(x))
        return o[:, : self.nt], o[:, self.nt:].clamp(-10, 4)


def augment(x, rng):
    x = x.copy()
    n = len(x)
    sh = rng.integers(-8, 9, n)
    for i in range(n):
        x[i] = np.roll(x[i], sh[i], axis=-1)
    x *= rng.uniform(0.85, 1.15, (n, 1, 1)).astype(np.float32)
    x += rng.normal(0, 0.003, x.shape).astype(np.float32)
    return x


def fit_cnn_ensemble(Xtr, Ytr, Xva, Yva, n_models=5, epochs=200):
    xs = float(np.abs(Xtr).std())
    ym, ys = Ytr.mean(0), Ytr.std(0)
    nets = []
    for seed in range(n_models):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Net()
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best, best_state = 1e9, None
        yv = torch.tensor((Yva - ym) / ys)
        xv = torch.tensor(Xva / xs)
        for ep in range(epochs):
            net.train()
            idx = rng.permutation(len(Xtr))
            xa = augment(Xtr, rng) / xs
            for b in range(0, len(idx), 64):
                j = idx[b:b + 64]
                mu, lv = net(torch.tensor(xa[j]))
                y = torch.tensor((Ytr[j] - ym) / ys)
                loss = (0.5 * (lv + (y - mu) ** 2 / lv.exp())).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                mu, lv = net(xv)
                vl = (0.5 * (lv + (yv - mu) ** 2 / lv.exp())).mean().item()
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        nets.append(net)
        print(f"  CNN seed {seed}: best val NLL {best:.3f}")

    def predict(X):
        mus, vars_ = [], []
        with torch.no_grad():
            for net in nets:
                mu, lv = net(torch.tensor(X.astype(np.float32) / xs))
                mus.append(mu.numpy() * ys + ym)
                vars_.append(lv.exp().numpy() * ys ** 2)
        mus, vars_ = np.array(mus), np.array(vars_)
        mu = mus.mean(0)
        sd = np.sqrt(vars_.mean(0) + mus.var(0))   # aleatoric + epistemic
        return mu, sd

    return predict


def scores(Y, mu, sd):
    out = {}
    for j, t in enumerate(TARGETS):
        e = mu[:, j] - Y[:, j]
        ss = np.sum((Y[:, j] - Y[:, j].mean()) ** 2)
        out[t] = {"MAE": float(np.mean(np.abs(e))),
                  "MAPE_%": float(np.mean(np.abs(e) / Y[:, j]) * 100),
                  "R2": float(1 - np.sum(e ** 2) / ss) if ss > 0 else float("nan"),
                  "cover95_%": float(np.mean(np.abs(e) < 1.96 * sd[:, j]) * 100)}
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta, X, Y = build()
    sp = meta.split.values
    tr, va = sp == "train", sp == "val"
    print("train", tr.sum(), "val", va.sum())
    print("fitting GP ...")
    gp = fit_gp(X[tr], Y[tr])
    print("fitting CNN ensemble ...")
    cnn = fit_cnn_ensemble(X[tr], Y[tr], X[va], Y[va])

    sets = {
        "test (seen slack levels)": (sp == "test") & (meta.family == "free").values,
        "test_unseen_slack (1.25x)": sp == "test_unseen_slack",
        "degradation test sequences": (sp == "test") & (meta.family == "degrade").values,
    }
    res = {}
    preds = {}
    for name, model in (("GP", gp), ("CNN ensemble", cnn)):
        res[name] = {}
        preds[name] = model(X)
        for s, mask in sets.items():
            res[name][s] = scores(Y[mask], preds[name][0][mask], preds[name][1][mask])
    print(json.dumps(res, indent=1))

    # ---- real rig records
    free_r, _ = io_utils.load_all()
    names = list(free_r)
    Xr = free_decay_channels(np.stack([free_r[k]["AZ"] for k in names])).astype(np.float32)
    real = {}
    for name, model in (("GP", gp), ("CNN ensemble", cnn)):
        mu, sd = model(Xr)
        real[name] = {k: {"slack_factor": [float(mu[i, 0]), float(sd[i, 0])],
                          "k_factor": [float(mu[i, 1]), float(sd[i, 1])]} for i, k in enumerate(names)}
    (OUT / "inverse_results.json").write_text(json.dumps({"synthetic": res, "real": real}, indent=1))

    # ---- plots: parity, degradation tracking, real
    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    for r, name in enumerate(("GP", "CNN ensemble")):
        mu, sd = preds[name]
        for j, t in enumerate(TARGETS):
            a = ax[r, j]
            for s, mask, c in zip(sets, sets.values(), ("C0", "C3", "C2")):
                a.errorbar(Y[mask, j], mu[mask, j], yerr=1.96 * sd[mask, j], fmt="o", ms=3, alpha=0.5,
                           color=c, elinewidth=0.5, label=s)
            lo, hi = Y[:, j].min(), Y[:, j].max()
            a.plot([lo, hi], [lo, hi], "k--", lw=1)
            a.set(xlabel=f"true {t}", ylabel=f"predicted {t}", title=f"{name}: {t}")
            a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT / "inverse_parity.png", dpi=95); plt.close()

    dm = (meta.family == "degrade").values & (sp == "test")
    seqs = sorted(meta.loc[dm, "sequence_id"].unique())
    fig, ax = plt.subplots(len(seqs), 2, figsize=(11, 2.6 * len(seqs)), squeeze=False)
    mu, sd = preds["GP"]
    for r, s in enumerate(seqs):
        m = dm & (meta.sequence_id == s).values
        tt = meta.service_time.values[m]
        for j, t in enumerate(TARGETS):
            a = ax[r, j]
            a.plot(tt, Y[m, j], "k", lw=2, label="true")
            a.plot(tt, mu[m, j], "C0o", ms=3, label="GP estimate")
            a.fill_between(tt, mu[m, j] - 1.96 * sd[m, j], mu[m, j] + 1.96 * sd[m, j], color="C0", alpha=0.2)
            a.set_title(f"seq {s} ({meta.case.values[m][0]}): {t}", fontsize=9)
            a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8)
    ax[-1, 0].set_xlabel("service time"); ax[-1, 1].set_xlabel("service time")
    plt.tight_layout(); plt.savefig(OUT / "inverse_degradation_tracking.png", dpi=95); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    xi = np.arange(len(names))
    for j, t in enumerate(TARGETS):
        for o, (name, c) in enumerate((("GP", "C0"), ("CNN ensemble", "C3"))):
            mu_ = [real[name][k][t][0] for k in names]
            sd_ = [real[name][k][t][1] for k in names]
            ax[j].errorbar(xi + (o - 0.5) * 0.2, mu_, yerr=1.96 * np.array(sd_), fmt="o", color=c, label=name)
        ax[j].axhline(1.0, color="k", ls="--", lw=1, label="calibrated nominal")
        ax[j].set_xticks(xi, [n.replace("Free_", "") for n in names])
        ax[j].set(title=f"Real rig free decays: estimated {t}", ylabel=t)
        ax[j].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "inverse_real_records.png", dpi=95); plt.close()
    print("saved plots to", OUT)


if __name__ == "__main__":
    main()
