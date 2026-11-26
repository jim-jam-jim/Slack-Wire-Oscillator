"""Calibrate the simulator against the measured free-vibration decays.

Fit target: the 12 Hz low-passed measured AZ of a reference run vs the expected
sensor output of the simulation, E[AZ] = a/g * (1 + m * snap), where m is the
mean chatter amplification during snaps. Low-passing removes the individual
spikes but keeps their one-signed mean, which is why m is fitted too.

Shared rig parameters are fitted on REF_RUNS jointly (each run gets its own
release amplitude x0 and release time); the remaining good runs are held out
for validation with only x0/release fitted.
Assumptions (M, b, fs = 1000 Hz, AZ in g) are listed in RigParams / the docs.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.signal import butter, filtfilt

from io_utils import load_all
import sys
from slack_model import RigParams, simulate, G, sensed_axis, ac_couple

AXIS = sys.argv[1] if len(sys.argv) > 1 else "x"   # "x" or "normal"

FS = 1000.0
T_FIT = 1.4                    # s of each record used
REF_RUNS = ["Free_T1", "Free_T4", "Free_T7"]
VAL_RUNS = ["Free_T2", "Free_T5", "Free_T9", "Free_T10"]
BAD_RUNS = ["Free_T3", "Free_T8"]  # weak excitation / single burst
OUT = Path(__file__).resolve().parents[1] / "outputs" / "calibration" / AXIS

_b, _a = butter(2, 12 / (FS / 2))
lp = lambda y: filtfilt(_b, _a, y, axis=-1)

# shared: log10(gauge_mm), h1, h2, d1, d2, Fc, c, c_s, m, snap_thresh
SHARED = ["lg_gauge", "h1", "h2", "d1", "d2", "Fc", "c", "c_s", "m", "thr", "lg_fc", "gamma"]
SB = [(0.7, 2.6), (0.0, 0.08), (0.0, 0.08), (-0.06, 0.06), (-0.06, 0.06),
      (0.0, 0.3), (0.0, 1.0), (0.0, 5.0), (0.0, 3.0), (0.02, 0.3), (-1.0, 1.3), (0.02, 3.0)]
RB = [(-0.15, 0.15), (0.0, 0.35)]  # per run: x0 [m], release time [s]


def prep_measured(names):
    free, _ = load_all()
    Y = []
    for k in names:
        a = free[k]["AZ"][: int(T_FIT * FS)]
        a = a - np.median(free[k]["AZ"][-300:])
        Y.append(lp(a))
    return np.array(Y)


def params_from(theta_shared, n):
    P = RigParams().as_arrays(n)
    s = dict(zip(SHARED, np.atleast_2d(theta_shared).T))
    P["gauge_mm"] = 10 ** s["lg_gauge"]
    for k in ("h1", "h2", "d1", "d2", "Fc", "c", "c_s"):
        P[k] = s[k]
    return P, s["m"], s["thr"], 10 ** s["lg_fc"], s["gamma"]


def predict(theta_shared, x0, trel, dt=2e-4):
    """theta_shared (n, 10), x0 (n,), trel (n,) -> expected low-passed AZ (n, T)."""
    n = len(x0)
    P, m, thr, fc, gam = params_from(theta_shared, n)
    out = simulate(P, lambda t: np.zeros(n), x0, np.zeros(n), T_FIT, fs=FS, dt=dt)
    ag = sensed_axis(out, P, AXIS, gam[:, None])
    ez = ag * (1 + m[:, None] * (np.abs(ag) > thr[:, None]))
    # shift by release time (held still before release)
    nT = int(T_FIT * FS)
    Y = np.zeros((n, nT))
    for i in range(n):
        s = int(round(trel[i] * FS))
        Y[i, s:] = ez[i, : nT - s]
    return lp(ac_couple(Y, FS, fc))


def fit(maxiter=60, popsize=8, seed=0):
    Ym = prep_measured(REF_RUNS)
    R = len(REF_RUNS)
    bounds = SB + RB * R
    scale = np.mean(Ym ** 2, axis=1)

    def loss_batch(X):  # X: (D, pop)  vectorised DE
        X = X.T
        pop = X.shape[0]
        th = np.repeat(X[:, : len(SB)], R, axis=0)
        x0 = np.concatenate([X[:, len(SB) + 2 * r: len(SB) + 2 * r + 1] for r in range(R)], 1).ravel()
        tr = np.concatenate([X[:, len(SB) + 2 * r + 1: len(SB) + 2 * r + 2] for r in range(R)], 1).ravel()
        Yp = predict(th, x0, tr).reshape(pop, R, -1)
        return (np.mean((Yp - Ym[None]) ** 2, axis=2) / scale[None]).mean(1)

    res = differential_evolution(loss_batch, bounds, vectorized=True, maxiter=maxiter,
                                 popsize=popsize, seed=seed, tol=1e-6, polish=False,
                                 updating="deferred", disp=True)
    return res


def fit_run_only(theta_shared, name):
    """Validation: keep shared params, fit only x0 and release time."""
    ym = prep_measured([name])[0]
    grid_x = np.linspace(-0.15, 0.15, 31)
    grid_t = np.linspace(0, 0.35, 15)
    X0, TR = [g.ravel() for g in np.meshgrid(grid_x, grid_t)]
    th = np.repeat(np.atleast_2d(theta_shared), len(X0), 0)
    Yp = predict(th, X0, TR)
    err = np.mean((Yp - ym) ** 2, 1) / np.mean(ym ** 2)
    i = np.argmin(err)
    return X0[i], TR[i], err[i], Yp[i], ym


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    res = fit()
    th = res.x[: len(SB)]
    shared = dict(zip(SHARED, th.tolist()))
    shared["gauge_mm"] = 10 ** shared.pop("lg_gauge")
    shared["fc_hp_hz"] = 10 ** shared.pop("lg_fc")
    shared["axis"] = AXIS
    print("shared params:", json.dumps(shared, indent=1))
    print("ref loss (normalised MSE):", res.fun)

    names = REF_RUNS + VAL_RUNS
    report = {"shared": shared, "ref_loss": float(res.fun), "runs": {}}
    fig, axs = plt.subplots(len(names), 1, figsize=(12, 2.1 * len(names)), sharex=True)
    for ax, nm in zip(axs, names):
        x0, tr, err, yp, ym = fit_run_only(th, nm)
        report["runs"][nm] = {"role": "fit" if nm in REF_RUNS else "validation",
                              "x0_m": float(x0), "release_s": float(tr), "nmse": float(err)}
        t = np.arange(len(ym)) / FS
        ax.plot(t, ym, "k", lw=1, label="measured (12 Hz LP)")
        ax.plot(t, yp, "C3", lw=1.2, label="calibrated model")
        ax.set_title(f"{nm} [{report['runs'][nm]['role']}]  x0={x0*1000:.0f} mm  NMSE={err:.2f}", fontsize=9)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    axs[-1].set_xlabel("time [s]")
    plt.tight_layout()
    plt.savefig(OUT / "calibration_fit.png", dpi=100)
    (OUT / "calibrated_params.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["runs"], indent=1))
