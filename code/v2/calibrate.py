"""Fit the unknown physical parameters of the PDF model to the 10 measured free decays.

Fixed (measured): M = 75 g, b = 15 cm, a = 15.26 cm (h = 2.8 cm).
Fitted (shared):  EA (wire axial rigidity, k = EA/a), c, mu,
                  sensor: chatter mean m, chatter threshold, AC-coupling corner fc, coupling gamma.
Per record:       release amplitude x0 and release time.
Sensor axis hypotheses: 'normal' (AZ ~ -gamma * 2T/(M g), out-of-plane, AC coupled)
                        'x'      (AZ = along-guide acceleration, AC coupled).
Fit on Free_T1, T4, T7; validate on T2, T5, T9, T10 (only x0/release refitted). T3, T8 weak.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from io_utils import load_all                     # noqa: E402
from slack_model import ac_couple                 # noqa: E402
from model import simulate, M_EXP, B_EXP, A_EXP, G  # noqa: E402

AXIS = sys.argv[1] if len(sys.argv) > 1 else "normal"
FS, T_FIT = 1000.0, 1.4
REF = ["Free_T1", "Free_T4", "Free_T7"]
VAL = ["Free_T2", "Free_T5", "Free_T9", "Free_T10"]
OUT = Path(__file__).resolve().parents[2] / "outputs" / "v2" / "calibration" / AXIS
_b, _a = butter(2, 12 / (FS / 2))
lp = lambda y: filtfilt(_b, _a, y, axis=-1)

NAMES = ["lgEA", "c", "mu", "m", "thr", "lgfc", "gamma"]
BOUNDS = [(0.5, 2.5), (0.0, 0.3), (0.0, 0.12), (0.0, 3.0), (0.02, 0.3), (-1.0, 1.3), (0.02, 3.0)]
RB = [(-0.15, 0.15), (0.0, 0.35)]


def measured(names):
    free, _ = load_all()
    return np.array([lp(free[k]["AZ"][: int(T_FIT * FS)] - np.median(free[k]["AZ"][-300:])) for k in names])


def predict(th, x0, trel, dt=1e-4):
    n = len(x0)
    th = np.atleast_2d(th)
    P = dict(M=np.full(n, M_EXP), a=np.full(n, A_EXP), b=np.full(n, B_EXP),
             EA=10 ** th[:, 0], c=th[:, 1], mu=th[:, 2])
    out = simulate(P, lambda t: np.zeros(n), x0, np.zeros(n), T_FIT, fs=FS, dt=dt)
    if AXIS == "normal":
        s = -th[:, 6:7] * 2 * out["T"] / (M_EXP * G)
    else:
        s = out["acc"] / G
    ez = s * (1 + th[:, 3:4] * (np.abs(s) > th[:, 4:5]))
    nT = int(T_FIT * FS)
    Y = np.zeros((n, nT))
    for i in range(n):
        k = int(round(trel[i] * FS))
        Y[i, k:] = ez[i, : nT - k]
    return lp(ac_couple(Y, FS, 10 ** th[:, 5]))


def fit(maxiter=80, popsize=12):
    Ym = measured(REF)
    R = len(REF)
    scale = np.mean(Ym ** 2, 1)

    def loss(X):
        X = X.T
        pop = len(X)
        th = np.repeat(X[:, :7], R, 0)
        x0 = X[:, 7::2].ravel()
        tr = X[:, 8::2].ravel()
        Yp = predict(th, x0, tr).reshape(pop, R, -1)
        return (np.mean((Yp - Ym[None]) ** 2, 2) / scale).mean(1)

    return differential_evolution(loss, BOUNDS + RB * R, vectorized=True, updating="deferred",
                                  maxiter=maxiter, popsize=popsize, seed=1, tol=1e-7, polish=False)


def refit_run(th, name):
    ym = measured([name])[0]
    X0, TR = [g.ravel() for g in np.meshgrid(np.linspace(-0.15, 0.15, 61), np.linspace(0, 0.35, 15))]
    Yp = predict(np.repeat(np.atleast_2d(th), len(X0), 0), X0, TR)
    e = np.mean((Yp - ym) ** 2, 1) / np.mean(ym ** 2)
    i = int(np.argmin(e))
    return X0[i], TR[i], float(e[i]), Yp[i], ym


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    res = fit()
    th = res.x[:7]
    par = dict(zip(NAMES, th.tolist()))
    par["EA_N"] = 10 ** par.pop("lgEA")
    par["fc_hz"] = 10 ** par.pop("lgfc")
    par["k_N_per_m"] = par["EA_N"] / A_EXP
    par["omega_n_rad_s"] = float(np.sqrt(2 * par["k_N_per_m"] / M_EXP))
    rep = {"axis": AXIS, "params": par, "fit_loss": float(res.fun), "runs": {}}
    fig, axs = plt.subplots(len(REF + VAL), 1, figsize=(11, 15), sharex=True)
    for ax, nm in zip(axs, REF + VAL):
        x0, tr, e, yp, ym = refit_run(th, nm)
        rep["runs"][nm] = {"role": "fit" if nm in REF else "validation", "x0_m": float(x0), "release_s": float(tr), "nmse": e}
        t = np.arange(len(ym)) / FS
        ax.plot(t, ym, "k", lw=1, label="measured (12 Hz LP)")
        ax.plot(t, yp, "C3", lw=1.1, label="model")
        ax.set_title(f"{nm} [{rep['runs'][nm]['role']}]  x0 = {x0*1000:.0f} mm  NMSE = {e:.2f}", fontsize=9)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8); axs[-1].set_xlabel("time [s]")
    plt.tight_layout(); plt.savefig(OUT / "calibration_fit.png", dpi=110)
    val = [r["nmse"] for r in rep["runs"].values() if r["role"] == "validation"]
    rep["val_mean_nmse"] = float(np.mean(val))
    (OUT / "params.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
