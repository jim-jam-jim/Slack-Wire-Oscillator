"""Second calibration stage: forced tests.

1. Pick the sensor-axis hypothesis ('x' or 'normal') with the lower mean
   validation NMSE on the free decays.
2. Replay each measured Force record through the calibrated model with an
   unknown force scale (N per logger unit; the logger's Force units are not
   stated anywhere) and pick the scale that best matches the measured AZ.
3. Write outputs/calibration/selected.json used by generate_dataset.py.
"""
import json
from pathlib import Path

import numpy as np

import calibrate as C
from io_utils import load_all
from slack_model import RigParams, simulate, sensed_axis, ac_couple

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "outputs" / "calibration"
FS = 1000.0
T_USE = 10.0


def pick_axis():
    best, scores = None, {}
    for ax in ("x", "normal"):
        f = CAL / ax / "calibrated_params.json"
        if not f.exists():
            continue
        rep = json.loads(f.read_text())
        val = [r["nmse"] for r in rep["runs"].values() if r["role"] == "validation"]
        scores[ax] = float(np.mean(val))
        if best is None or scores[ax] < scores[best[0]]:
            best = (ax, rep)
    return best[0], best[1], scores


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axis, rep, scores = pick_axis()
    sh = rep["shared"]
    print("axis scores (mean validation NMSE):", scores, "-> using", axis)
    _, forced = load_all()
    names = list(forced)
    scales = np.geomspace(0.02, 20, 25)     # N per unit of measured-force std
    nR, nS = len(names), len(scales)
    F_units = []
    Ym = []
    for k in names:
        f = np.nan_to_num(forced[k]["Force"]) - np.nanmean(forced[k]["Force"])
        F_units.append(f / f.std())
        a = forced[k]["AZ"] - np.median(forced[k]["AZ"])
        Ym.append(C.lp(a))
    F_units, Ym = np.array(F_units), np.array(Ym)
    n = nR * nS
    P = RigParams().as_arrays(n)
    for k in ("h1", "h2", "d1", "d2", "Fc", "c", "c_s", "gauge_mm"):
        P[k] = np.full(n, sh[k])
    Fall = np.repeat(F_units, nS, axis=0) * np.tile(scales, nR)[:, None]

    def force(t):
        u = t * FS
        i = min(int(u), Fall.shape[1] - 2)
        w = u - i
        return (1 - w) * Fall[:, i] + w * Fall[:, i + 1]

    out = simulate(P, force, np.zeros(n), np.zeros(n), T_USE - 0.002, fs=FS, dt=2e-4)
    ag = sensed_axis(out, P, axis, sh.get("gamma", 1.0))
    ez = ag * (1 + sh["m"] * (np.abs(ag) > sh["thr"]))
    Yp = C.lp(ac_couple(ez, FS, sh["fc_hp_hz"])).reshape(nR, nS, -1)
    L = min(Yp.shape[-1], Ym.shape[-1])
    sl = slice(1000, L)  # skip first second
    # Impact responses are phase-sensitive, so match statistics, not waveforms:
    # RMS of the low-passed signal and the number of bursts (negative peaks) per second.
    from scipy.signal import find_peaks

    def stats(y):
        y = y[sl]
        pk, _ = find_peaks(-y, height=max(0.03, 0.4 * np.abs(y).max()), distance=60)
        return np.sqrt(np.mean(y ** 2)), len(pk) / ((L - 1000) / FS)

    sm = np.array([stats(y) for y in Ym])
    sp = np.array([[stats(Yp[i, j]) for j in range(nS)] for i in range(nR)])
    err = (np.log(sp[..., 0] + 1e-6) - np.log(sm[:, None, 0])) ** 2 +           0.5 * (np.log(sp[..., 1] + 0.5) - np.log(sm[:, None, 1] + 0.5)) ** 2
    bi = err.argmin(1)
    for i, k in enumerate(names):
        print(f"{k}: measured rms={sm[i,0]:.3f} bursts/s={sm[i,1]:.2f} | model rms={sp[i,bi[i],0]:.3f} bursts/s={sp[i,bi[i],1]:.2f} scale={scales[bi[i]]:.2f} N")
    best_scale = scales[bi]
    raw_std = np.array([np.nanstd(forced[k]["Force"]) for k in names])
    per_unit = best_scale / raw_std
    res = {k: {"force_std_N": float(s), "N_per_logger_unit": float(u), "stat_err": float(err[i, bi[i]]), "meas_rms_g": float(sm[i,0]), "model_rms_g": float(sp[i,bi[i],0]), "meas_bursts_per_s": float(sm[i,1]), "model_bursts_per_s": float(sp[i,bi[i],1])}
           for i, (k, s, u) in enumerate(zip(names, best_scale, per_unit))}
    print(json.dumps(res, indent=1))
    med_std = float(np.median(best_scale))
    sel = {"shared": sh, "axis": axis, "axis_scores": scores, "free_runs": rep["runs"],
           "forced_runs": res, "force_std_N": med_std,
           "force_scale_N_per_unit": float(np.median(per_unit)),
           "force_amp_range_N": [0.3 * med_std * np.sqrt(2), 2.5 * med_std * np.sqrt(2)]}
    (CAL / "selected.json").write_text(json.dumps(sel, indent=1))

    fig, axs = plt.subplots(4, 1, figsize=(12, 9))
    for ax_, k in zip(axs, ["Forced_Sample1_T1", "Forced_Sample1_T5", "Forced_Sample1_T7", "Forced_Sample1_T10"]):
        i = names.index(k)
        t = np.arange(L) / FS
        ax_.plot(t, Ym[i, :L], "k", lw=0.8, label="measured (12 Hz LP)")
        ax_.plot(t, Yp[i, bi[i], :L], "C3", lw=0.9, label="model, replayed force")
        ax_.set_xlim(2, 6)
        ax_.set_title(f"{k}: force std = {best_scale[i]:.2f} N, bursts/s meas {sm[i,1]:.1f} vs model {sp[i,bi[i],1]:.1f}", fontsize=9)
        ax_.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(CAL / "forced_validation.png", dpi=100)
    print("selected ->", CAL / "selected.json")


if __name__ == "__main__":
    main()
