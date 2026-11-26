"""Additional figures for the report: measured signals, spectrograms, phase portraits,
bifurcation diagram (up/down sweeps), design maps and ML parity plot."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import spectrogram

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from io_utils import load_all                                           # noqa: E402
from model import simulate, restoring, M_EXP, B_EXP, A_EXP, H_EXP, G    # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "v2" / "extra"
OUT.mkdir(parents=True, exist_ok=True)
PAR = json.loads((ROOT / "outputs" / "v2" / "calibration" / "features" / "params.json").read_text())["params"]
EA, C, MU = PAR["EA_N"], PAR["c"], PAR["mu"]
K = EA / A_EXP
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 10})
FS = 1000


def P(n, M=M_EXP, b=B_EXP, a=A_EXP):
    return dict(M=np.full(n, M), a=np.full(n, a), b=np.full(n, b), EA=np.full(n, EA), c=np.full(n, C), mu=np.full(n, MU))


def measured_signals():
    free, forced = load_all()
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 6.4))
    t = np.arange(2000) / FS
    for k, c in (("Free_T1", "C0"), ("Free_T4", "C3"), ("Free_T7", "C2")):
        ax[0].plot(t, free[k]["AZ"], c, lw=0.6, label=k)
    ax[0].set(ylabel="AZ [g]", title="Measured free vibration (three of ten tests)"); ax[0].legend(fontsize=8, ncol=3)
    t2 = np.arange(10000) / FS
    ax[1].plot(t2, forced["Forced_Sample1_T7"]["AZ"], "k", lw=0.5)
    ax[1].set(xlim=(2, 6), ylabel="AZ [g]", title="Measured forced vibration, test T7 (f = 2.9 Hz): response")
    ax[2].plot(t2, forced["Forced_Sample1_T7"]["Force"] * 1000, "C3", lw=0.7)
    ax[2].set(xlim=(2, 6), ylabel="F [N]", xlabel="time [s]", title="Measured forced vibration, test T7: excitation (force channel)")
    for a in ax: a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "measured_signals.png", dpi=220); plt.close()


def spectrograms():
    free, forced = load_all()
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for a_, (sig, title, nper) in zip(ax, ((free["Free_T1"]["AZ"], "Free vibration, Free_T1", 128),
                                            (forced["Forced_Sample1_T7"]["AZ"], "Forced vibration, T7 (2.9 Hz)", 512))):
        f, t, S = spectrogram(np.nan_to_num(sig - np.nanmean(sig)), fs=FS, nperseg=nper, noverlap=int(nper * 0.85))
        m = f <= 40
        im = a_.pcolormesh(t, f[m], 10 * np.log10(S[m] + 1e-12), shading="gouraud", cmap="magma", vmin=-80)
        a_.set(xlabel="time [s]", ylabel="frequency [Hz]", title=title)
        plt.colorbar(im, ax=a_, label="power [dB]")
    plt.tight_layout(); plt.savefig(OUT / "spectrograms.png", dpi=220); plt.close()


def phase_portraits():
    cases = [("Free vibration, x$_0$ = 12 cm", lambda t: np.zeros(1), 0.12, 2.0, 0.0),
             ("Forced, A = 0.7 N, f = 2.5 Hz", lambda t: np.array([0.7 * np.sin(2 * np.pi * 2.5 * t)]), 0.0, 12.0, 4.0),
             ("Forced, A = 0.7 N, f = 6 Hz", lambda t: np.array([0.7 * np.sin(2 * np.pi * 6.0 * t)]), 0.0, 6.0, 3.0)]
    fig, ax = plt.subplots(2, 2, figsize=(7.4, 6.0))
    x = np.linspace(-0.13, 0.13, 600)
    L = np.sqrt(B_EXP ** 2 + x ** 2); V = K * np.maximum(L - A_EXP, 0) ** 2
    ax[0, 0].plot(x * 100, V * 1000, "k")
    ax[0, 0].axvspan(-H_EXP * 100, H_EXP * 100, color="orange", alpha=0.2, label="slack region")
    ax[0, 0].set(xlabel="x [cm]", ylabel="V(x) [mJ]", title="Potential energy of the wires"); ax[0, 0].legend(fontsize=8)
    for a_, (title, F, x0, T, skip) in zip([ax[0, 1], ax[1, 0], ax[1, 1]], cases):
        out = simulate(P(1), F, np.array([x0]), np.zeros(1), T, fs=FS, dt=2.5e-4)
        s = int(skip * FS)
        xx, vv = out["x"][0, s:] * 100, out["v"][0, s:] * 100
        a_.plot(xx, vv, lw=0.7, color="C0")
        a_.axvspan(-H_EXP * 100, H_EXP * 100, color="orange", alpha=0.2)
        a_.set(xlabel="x [cm]", ylabel="ẋ [cm/s]", title=title)
        if skip == 0:
            a_.plot(xx[0], vv[0], "go", ms=4); a_.plot(xx[-1], vv[-1], "rs", ms=4)
    for a in ax.flat: a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "phase_portraits.png", dpi=220); plt.close()


def bifurcation():
    """Stepped up- and down-sweeps; stroboscopic (Poincaré) samples of x once per forcing period."""
    freqs = np.round(np.arange(1.0, 8.01, 0.2), 2)
    amps = np.array([0.5, 0.7, 0.9])
    n = 2 * len(amps)
    A = np.concatenate([amps, amps])
    up = np.array([True] * len(amps) + [False] * len(amps))
    x = np.zeros(n); v = np.zeros(n)
    rec = {i: [] for i in range(n)}
    Tstep, dt = 6.0, 5e-4
    for j in range(len(freqs)):
        f = np.where(up, freqs[j], freqs[::-1][j])
        out = simulate(P(n), lambda t: A * np.sin(2 * np.pi * f * t), x, v, Tstep, fs=FS, dt=dt)
        x, v = out["x"][:, -1].astype(float), out["v"][:, -1].astype(float)
        for i in range(n):
            per = 1 / f[i]
            ts = np.arange(Tstep / 2, Tstep - 1e-9, per)
            idx = np.minimum((ts * FS).astype(int), out["x"].shape[1] - 1)
            rec[i] += [(f[i], xi) for xi in out["x"][i, idx]]
        print(f"  sweep step {j + 1}/{len(freqs)}", flush=True)
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
    for k, a_ in enumerate(ax):
        for i, col, lab in ((k, "C0", "up-sweep"), (k + len(amps), "C3", "down-sweep")):
            arr = np.array(rec[i])
            a_.scatter(arr[:, 0] + (0.04 if col == "C3" else -0.04), arr[:, 1] * 100, s=2, c=col, label=lab, alpha=0.6)
        a_.axhspan(-H_EXP * 100, H_EXP * 100, color="orange", alpha=0.15)
        a_.set(xlabel="forcing frequency [Hz]", title=f"A = {amps[k]} N"); a_.grid(alpha=0.3)
    ax[0].set_ylabel("Poincaré section of x [cm]"); ax[0].legend(fontsize=7, markerscale=3)
    plt.tight_layout(); plt.savefig(OUT / "bifurcation.png", dpi=220); plt.close()


def design_maps():
    Fr = pd.read_csv(ROOT / "dataset" / "metadata_forced.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9))
    rig = Fr[Fr.is_experimental]
    piv = rig.pivot_table(index="A_N", columns="f_hz", values="ss_amp_x_m") * 100
    im = ax[0].imshow(np.log10(piv.values), aspect="auto", origin="lower", cmap="viridis")
    ax[0].set(xticks=range(len(piv.columns)), xticklabels=[f"{c:g}" for c in piv.columns], yticks=range(len(piv.index)),
              yticklabels=piv.index, xlabel="f [Hz]", ylabel="A [N]", title="log$_{10}$ amplitude [cm], rig")
    ax[0].tick_params(axis="x", labelsize=7, rotation=90)
    plt.colorbar(im, ax=ax[0])
    sel = Fr[np.isclose(Fr.M, 0.075) & np.isclose(Fr.A_N, 0.7) & np.isclose(Fr.f_hz, 2.5)]
    for a_, col, title, cm in ((ax[1], "ss_amp_x_m", "amplitude [cm], f = 2.5 Hz", "viridis"),
                                (ax[2], "engagements_per_s", "engagements/s, f = 2.5 Hz", "magma")):
        pv = sel.pivot_table(index="h", columns="b", values=col) * (100 if col == "ss_amp_x_m" else 1)
        im = a_.imshow(pv.values, aspect="auto", origin="lower", cmap=cm)
        a_.set(xticks=range(len(pv.columns)), xticklabels=[f"{c*100:g}" for c in pv.columns], yticks=range(len(pv.index)),
               yticklabels=[f"{r*100:g}" for r in pv.index], xlabel="b [cm]", ylabel="h [cm]", title=title)
        plt.colorbar(im, ax=a_)
    plt.tight_layout(); plt.savefig(OUT / "design_maps.png", dpi=220); plt.close()


def parity():
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    Fr = pd.read_csv(ROOT / "dataset" / "metadata_forced.csv")
    X = Fr[["M", "b", "a", "A_N", "f_hz"]].values
    tr = Fr.split.isin(["train", "val"]).values
    te = Fr.split.isin(["test", "test_experimental"]).values
    sc = StandardScaler().fit(X[tr])
    y = np.log10(Fr.ss_amp_x_m.values * 100 + 1e-3)
    m = MLPRegressor(hidden_layer_sizes=(128, 128, 64), max_iter=1500, early_stopping=True, random_state=0, alpha=1e-4).fit(sc.transform(X[tr]), y[tr])
    p = m.predict(sc.transform(X[te]))
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
    s = ax[0].scatter(10 ** y[te], 10 ** p, c=Fr.f_hz.values[te], s=5, cmap="viridis")
    ax[0].plot([0.05, 60], [0.05, 60], "k--", lw=1)
    ax[0].set(xscale="log", yscale="log", xlabel="numerical amplitude [cm]", ylabel="MLP prediction [cm]", title="Unseen configurations (1,200 runs)")
    plt.colorbar(s, ax=ax[0], label="f [Hz]")
    err = (10 ** p - 10 ** y[te]) / 10 ** y[te] * 100
    ax[1].hist(np.clip(err, -60, 60), bins=40, color="C0")
    ax[1].set(xlabel="relative error [%]", ylabel="number of runs", title=f"Median |error| = {np.median(np.abs(err)):.1f} %")
    for a in ax: a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "ml_parity.png", dpi=220); plt.close()
    print("parity median abs err %", np.median(np.abs(err)))


if __name__ == "__main__":
    measured_signals(); print("measured")
    spectrograms(); print("spectrograms")
    phase_portraits(); print("phase")
    design_maps(); print("design")
    parity()
    bifurcation(); print("bifurcation")
