"""Feature-based calibration of the PDF model on the free decays.

Waveform matching alone lets the optimiser fit only the first burst (the mass then stops
in the dead zone). Here the loss is built from the dead-zone signature itself:
  * times between successive bursts (each burst = wires snapping taut),
  * burst sizes (low-passed peak of the AZ signal),
  * plus a small waveform term.
Shared: EA, c, mu, sensor gamma, chatter m, AC corner fc.  Per run: x0, release time.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.signal import find_peaks

import calibrate as C            # reuses predict(), measured(), FS, T_FIT  (AXIS = normal)

OUT = Path(__file__).resolve().parents[2] / "outputs" / "v2" / "calibration" / "features"
REF, VAL = C.REF, C.VAL
K = 3                             # bursts compared per record


def bursts(y):
    """Burst times [s] and sizes from a low-passed AZ record (negative peaks)."""
    thr = max(0.04, 0.2 * np.abs(y).max())
    pk, pr = find_peaks(-y, height=thr, distance=int(0.12 * C.FS), prominence=0.03)
    return pk / C.FS, -y[pk]


def feat_loss(yp, tm, am, ym):
    tp, ap = bursts(yp)
    L = 0.0
    for i in range(K):
        if i < len(tm):
            if i < len(tp):
                if i > 0:
                    L += ((tp[i] - tp[i - 1]) - (tm[i] - tm[i - 1])) ** 2 / 0.03 ** 2
                else:
                    L += (tp[0] - tm[0]) ** 2 / 0.05 ** 2
                L += np.log(ap[i] / am[i]) ** 2 / 0.3 ** 2
            else:
                L += 25.0                       # missing burst
    L += 3 * np.mean((yp - ym) ** 2) / np.mean(ym ** 2)
    return L


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    Ym = C.measured(REF)
    feats = [bursts(y) for y in Ym]
    R = len(REF)
    bounds = C.BOUNDS + [(-0.15, -0.03), (0.0, 0.35)] * R

    def loss(X):
        X = X.T
        pop = len(X)
        th = np.repeat(X[:, :7], R, 0)
        Yp = C.predict(th, X[:, 7::2].ravel(), X[:, 8::2].ravel()).reshape(pop, R, -1)
        return np.array([np.mean([feat_loss(Yp[p, r], *feats[r], Ym[r]) for r in range(R)]) for p in range(pop)])

    res = differential_evolution(loss, bounds, vectorized=True, updating="deferred", maxiter=80,
                                 popsize=12, seed=3, tol=1e-8, polish=False)
    th = res.x[:7]
    par = dict(zip(C.NAMES, th.tolist()))
    par["EA_N"] = 10 ** par.pop("lgEA"); par["fc_hz"] = 10 ** par.pop("lgfc")
    par["k_N_per_m"] = par["EA_N"] / C.A_EXP
    par["omega_n_rad_s"] = float(np.sqrt(2 * par["k_N_per_m"] / C.M_EXP))
    rep = {"method": "burst-feature calibration", "params": par, "loss": float(res.fun), "runs": {}}

    # per-run refit of x0/release by feature loss, report NMSE and burst intervals
    fig, axs = plt.subplots(len(REF + VAL), 1, figsize=(11, 15), sharex=True)
    X0, TR = [g.ravel() for g in np.meshgrid(np.linspace(-0.15, -0.03, 49), np.linspace(0, 0.35, 15))]
    for ax, nm in zip(axs, REF + VAL):
        ym = C.measured([nm])[0]
        tm, am = bursts(ym)
        Yp = C.predict(np.repeat(np.atleast_2d(th), len(X0), 0), X0, TR)
        L = np.array([feat_loss(y, tm, am, ym) for y in Yp])
        i = int(np.argmin(L))
        yp = Yp[i]
        tp, _ = bursts(yp)
        nmse = float(np.mean((yp - ym) ** 2) / np.mean(ym ** 2))
        rep["runs"][nm] = {"role": "fit" if nm in REF else "validation", "x0_m": float(X0[i]), "nmse": nmse,
                           "burst_intervals_meas_s": np.round(np.diff(tm), 3).tolist(),
                           "burst_intervals_model_s": np.round(np.diff(tp), 3).tolist()}
        t = np.arange(len(ym)) / C.FS
        ax.plot(t, ym, "k", lw=1, label="measured (12 Hz LP)")
        ax.plot(t, yp, "C3", lw=1.1, label="model")
        ax.set_title(f"{nm} [{rep['runs'][nm]['role']}]  x0 = {abs(X0[i])*1000:.0f} mm  NMSE = {nmse:.2f}", fontsize=9)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8); axs[-1].set_xlabel("time [s]")
    plt.tight_layout(); plt.savefig(OUT / "calibration_fit.png", dpi=110)
    rep["val_mean_nmse"] = float(np.mean([r["nmse"] for r in rep["runs"].values() if r["role"] == "validation"]))
    (OUT / "params.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
