"""Experimental analysis with the FFT, and the matching numerical runs.

1. FFT spectra of every free and forced record (dominant frequency, harmonics).
2. Forcing frequency f and amplitude A of each forced record from the FFT of its Force channel.
3. Experimental displacement x(t) from the measured acceleration by FFT integration:
       X(w) = -A(w) / w^2  (band-limited 0.8-30 Hz, zero-padded), then inverse FFT.
4. Numerical response x_n(t) for the same properties (M = 75 g, b = 15 cm, a = 15.26 cm):
   free tests with the calibrated release amplitude, forced tests with the measured A and f.
Outputs: outputs/v2/experiments/*.png, experiments.json, numerical_matched.npz
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from io_utils import load_all                       # noqa: E402
from model import simulate, M_EXP, B_EXP, A_EXP, H_EXP, G   # noqa: E402
from generate import sensor                          # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "v2" / "experiments"
OUT.mkdir(parents=True, exist_ok=True)
FS = 1000.0
CAL = json.loads((ROOT / "outputs" / "v2" / "calibration" / "features" / "params.json").read_text())
PAR = CAL["params"]
plt.rcParams.update({"font.size": 9})


def spectrum(y, fs=FS):
    y = np.nan_to_num(y - np.nanmean(y))
    w = np.hanning(len(y))
    A = np.abs(np.fft.rfft(y * w)) * 2 / w.sum()
    return np.fft.rfftfreq(len(y), 1 / fs), A


def fft_displacement(acc_g, fs=FS, f_lo=0.8, f_hi=30.0):
    """Double integration in the frequency domain: X = -A / w^2 inside [f_lo, f_hi]."""
    a = (np.nan_to_num(acc_g) - np.nanmedian(acc_g)) * G
    n = len(a)
    N = int(2 ** np.ceil(np.log2(2 * n)))
    A = np.fft.rfft(a * np.hanning(n) ** 0 , n=N)
    f = np.fft.rfftfreq(N, 1 / fs)
    w = 2 * np.pi * f
    H = np.zeros_like(f)
    band = (f >= f_lo) & (f <= f_hi)
    H[band] = -1.0 / w[band] ** 2
    # cosine tapers at both band edges to limit ringing
    lo = (f >= f_lo) & (f < 1.5 * f_lo)
    H[lo] *= 0.5 * (1 - np.cos(np.pi * (f[lo] - f_lo) / (0.5 * f_lo)))
    return np.fft.irfft(A * H, n=N)[:n]


def bursts(y, fs=FS):
    b, a = butter(2, 12 / (fs / 2))
    yl = filtfilt(b, a, y - np.median(y))
    pk, _ = find_peaks(-yl, height=max(0.03, 0.2 * np.abs(yl).max()), distance=int(0.12 * fs), prominence=0.03)
    return pk / fs


def main():
    free, forced = load_all()
    res = {"free": {}, "forced": {}}

    # ---------------- forced: A and f from Force FFT
    for k, d in forced.items():
        f, X = spectrum(d["Force"])
        m = (f >= 1) & (f <= 40)
        c = np.where(m & (X > 0.4 * X[m].max()))[0][0]
        i = c - 3 + np.argmax(X[c - 3:c + 4])
        fa, XA = spectrum(d["AZ"])
        ma = (fa >= 0.5) & (fa <= 60)
        pk, _ = find_peaks(XA[ma], distance=3)
        top = fa[ma][pk][np.argsort(XA[ma][pk])[::-1][:4]]
        tb = bursts(d["AZ"])
        res["forced"][k] = {"f_hz": float(f[i]), "A_N": float(X[i] * 1000), "az_peaks_hz": np.round(top, 2).tolist(),
                            "az_amp_at_f_g": float(XA[np.argmin(abs(fa - f[i]))]),
                            "bursts_per_s": float(len(tb[tb > 1]) / ((len(d["AZ"]) - 1000) / FS))}
    # ---------------- free: dominant FFT peaks and burst intervals
    for k, d in free.items():
        fa, XA = spectrum(d["AZ"])
        ma = (fa >= 0.5) & (fa <= 60)
        pk, _ = find_peaks(XA[ma], distance=1)
        top = fa[ma][pk][np.argsort(XA[ma][pk])[::-1][:3]]
        tb = bursts(d["AZ"])
        res["free"][k] = {"az_peaks_hz": np.round(top, 2).tolist(), "burst_intervals_s": np.round(np.diff(tb), 3).tolist()}

    # ---------------- numerical runs for the same properties
    fnames = [k for k in free if k not in ("Free_T3", "Free_T8")]
    x0 = np.array([abs(CAL["runs"].get(k, {"x0_m": -0.12})["x0_m"]) for k in fnames])
    n = len(fnames)
    P = dict(M=np.full(n, M_EXP), a=np.full(n, A_EXP), b=np.full(n, B_EXP), EA=np.full(n, PAR["EA_N"]),
             c=np.full(n, PAR["c"]), mu=np.full(n, PAR["mu"]))
    rng = np.random.default_rng(0)
    nf = simulate(P, lambda t: np.zeros(n), x0, np.zeros(n), 2.0, fs=FS, dt=1e-4)
    nf["AZ"] = sensor(nf, P, FS, rng)
    for j, k in enumerate(fnames):
        res["free"][k]["x0_m"] = float(x0[j])
        on = np.where(np.diff(nf["taut"][j].astype(int)) == 1)[0]
        res["free"][k]["numerical_engagement_intervals_s"] = np.round(np.diff(on) / FS, 3).tolist()
    gnames = list(forced)
    fA = np.array([res["forced"][k]["f_hz"] for k in gnames]); AA = np.array([res["forced"][k]["A_N"] for k in gnames])
    m = len(gnames)
    P2 = {kk: np.full(m, v[0]) for kk, v in P.items()}
    ng = simulate(P2, lambda t: AA * np.sin(2 * np.pi * fA * t), np.zeros(m), np.zeros(m), 9.999, fs=FS, dt=1e-4)
    ng["AZ"] = sensor(ng, P2, FS, rng)
    for j, k in enumerate(gnames):
        tb = bursts(ng["AZ"][j])
        res["forced"][k]["numerical_bursts_per_s"] = float(len(tb[tb > 1]) / 9.0)
        xs = ng["x"][j, 5000:]
        res["forced"][k]["numerical_ss_amp_cm"] = float(50 * (xs.max() - xs.min()))
        xe = fft_displacement(forced[k]["AZ"])[5000:]
        res["forced"][k]["fft_x_amp_cm"] = float(50 * (np.percentile(xe, 99) - np.percentile(xe, 1)))
    np.savez_compressed(OUT / "numerical_matched.npz", free_x=nf["x"], free_AZ=nf["AZ"], forced_x=ng["x"],
                        forced_AZ=ng["AZ"], forced_F=ng["F"], free_names=np.array(fnames), forced_names=np.array(gnames))
    (OUT / "experiments.json").write_text(json.dumps(res, indent=1))

    # ---------------- figures
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.5))
    for k in ["Free_T1", "Free_T2", "Free_T7", "Free_T9"]:
        f, X = spectrum(free[k]["AZ"]); ax[0, 0].plot(f, X, lw=0.9, label=k)
    ax[0, 0].set(xlim=(0, 30), xlabel="frequency [Hz]", ylabel="|AZ| [g]", title="FFT of free-vibration records")
    for k, c in (("Forced_Sample1_T1", "C0"), ("Forced_Sample1_T7", "C3"), ("Forced_Sample1_T5", "C2")):
        f, X = spectrum(forced[k]["AZ"]); ax[0, 1].plot(f, X, c, lw=0.9, label=f"{k[-3:].strip('_')}: f = {res['forced'][k]['f_hz']:.1f} Hz")
    ax[0, 1].set(xlim=(0, 30), xlabel="frequency [Hz]", ylabel="|AZ| [g]", title="FFT of forced-vibration response (AZ)")
    for k, c in (("Forced_Sample1_T1", "C0"), ("Forced_Sample1_T7", "C3"), ("Forced_Sample1_T5", "C2")):
        f, X = spectrum(forced[k]["Force"]); ax[1, 0].plot(f, X * 1000, c, lw=0.9, label=k[-3:].strip("_"))
    ax[1, 0].set(xlim=(0, 30), xlabel="frequency [Hz]", ylabel="|F| [N]", title="FFT of the excitation (Force channel)")
    t = np.arange(10000) / FS
    xe = fft_displacement(forced["Forced_Sample1_T7"]["AZ"])
    j = gnames.index("Forced_Sample1_T7")
    ax[1, 1].plot(t, xe * 100, "k", lw=0.8, label="experimental x(t) from FFT integration of AZ")
    ax[1, 1].plot(t, ng["x"][j] * 100, "C3", lw=0.8, label="numerical x_n(t)")
    ax[1, 1].set(xlim=(4, 8), xlabel="time [s]", ylabel="x [cm]", title="Forced T7 (2.9 Hz): x(t) from FFT vs numerical")
    for a in ax.flat: a.grid(alpha=0.3); a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT / "fft_analysis.png", dpi=120); plt.close()

    fig, ax = plt.subplots(2, 1, figsize=(10, 5.5))
    tf = np.arange(2000) / FS
    xe = fft_displacement(free["Free_T1"]["AZ"])
    ax[0].plot(tf, xe * 100, "k", lw=0.9, label="experimental x(t) from FFT integration of AZ (Free_T1)")
    ax[0].set(ylabel="x [cm]", title="Free vibration: displacement from the FFT of the measured acceleration")
    jj = fnames.index("Free_T1")
    rel = CAL["runs"]["Free_T1"].get("release_s", 0.0) if "release_s" in CAL["runs"]["Free_T1"] else 0.0
    ax[1].plot(nf["t"], nf["x"][jj] * 100, "C3", label=f"numerical x_n(t), release {x0[jj]*100:.1f} cm")
    ax[1].axhspan(-H_EXP * 100, H_EXP * 100, color="orange", alpha=0.2, label="slack region |x| ≤ h")
    ax[1].set(xlabel="time [s]", ylabel="x [cm]", title="Numerical free vibration for the same properties")
    for a in ax: a.grid(alpha=0.3); a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT / "free_fft_x.png", dpi=120); plt.close()
    print(json.dumps(res["forced"], indent=1)[:3000])


if __name__ == "__main__":
    main()
