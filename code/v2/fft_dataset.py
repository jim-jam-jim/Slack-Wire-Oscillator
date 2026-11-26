"""FFT pipeline applied to every run of the dataset (virtual experiments).

Each run is treated like a measured test: its along-guide acceleration is 'measured' with sensor
noise (0.002 g RMS) and quantisation (0.000329 g), then processed with the same FFT steps as the
rig records:
  * spectrum of the acceleration -> dominant frequency, amplitudes of the 2nd and 3rd harmonics
  * displacement by FFT integration X = -A/w^2 (0.8-30 Hz band) -> x_FFT(t)
The FFT displacement is compared with the numerical displacement x_n(t) of the same run
(band-limited the same way, since frequencies below 0.8 Hz cannot be recovered from acceleration).
Outputs: outputs/v2/fft_dataset/fft_free.csv, fft_forced.csv, figures.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "dataset"
OUT = ROOT / "outputs" / "v2" / "fft_dataset"
OUT.mkdir(parents=True, exist_ok=True)
G = 9.81
plt.rcParams.update({"font.size": 9})


def band_filter(f, f_lo=0.8, f_hi=30.0):
    H = ((f >= f_lo) & (f <= f_hi)).astype(float)
    lo = (f >= f_lo) & (f < 1.5 * f_lo)
    H[lo] *= 0.5 * (1 - np.cos(np.pi * (f[lo] - f_lo) / (0.5 * f_lo)))
    return H


def process(acc, x, fs, rng, forcing_f=None, skip=0.0):
    """acc, x: (n, T) arrays. Returns per-run FFT features and x_FFT for the first run of the chunk."""
    n, T = acc.shape
    meas = acc / G + rng.normal(0, 0.002, acc.shape)
    meas = np.round(meas / 0.000329) * 0.000329 * G
    N = int(2 ** np.ceil(np.log2(2 * T)))
    f = np.fft.rfftfreq(N, 1 / fs)
    w = 2 * np.pi * f
    H = band_filter(f)
    Hx = np.zeros_like(f); Hx[f > 0] = -H[f > 0] / w[f > 0] ** 2
    A = np.fft.rfft(meas, n=N, axis=1)
    xf = np.fft.irfft(A * Hx, n=N, axis=1)[:, :T]
    xb = np.fft.irfft(np.fft.rfft(x, n=N, axis=1) * H, n=N, axis=1)[:, :T]   # numerical x, same band
    s = int(skip * fs)
    err = np.sqrt(np.mean((xf[:, s:] - xb[:, s:]) ** 2, 1)) / (xb[:, s:].std(1) + 1e-9)
    amp_f = 0.5 * (np.percentile(xf[:, s:], 99, 1) - np.percentile(xf[:, s:], 1, 1))
    amp_n = 0.5 * (np.percentile(xb[:, s:], 99, 1) - np.percentile(xb[:, s:], 1, 1))
    # spectrum of the measured acceleration (Hann window, steady part)
    seg = meas[:, s:]; win = np.hanning(seg.shape[1])
    S = np.abs(np.fft.rfft(seg * win, axis=1)) * 2 / win.sum()
    fS = np.fft.rfftfreq(seg.shape[1], 1 / fs)
    S[:, fS < 0.5] = 0
    dom = fS[np.argmax(S, 1)]
    out = {"fft_dominant_freq_hz": dom, "fft_x_amp_cm": amp_f * 100, "numerical_x_amp_band_cm": amp_n * 100, "fft_x_nrmse": err}
    if forcing_f is not None:
        def at(fr):
            idx = np.argmin(np.abs(fS[None, :] - fr[:, None]), 1)
            return S[np.arange(n), idx]
        a1 = at(forcing_f); out["fft_acc_amp_f_ms2"] = a1
        out["harmonic2_ratio"] = at(2 * forcing_f) / (a1 + 1e-9)
        out["harmonic3_ratio"] = at(3 * forcing_f) / (a1 + 1e-9)
    return out, xf, xb


def main():
    rng = np.random.default_rng(5)
    res = {}
    for kind, fs, skip in (("free", 1000.0, 0.0), ("forced", 500.0, 5.0)):
        meta = pd.read_csv(D / f"metadata_{kind}.csv")
        d = np.load(D / f"{kind}.npz")
        cols, ex = {}, {}
        for s in range(0, len(meta), 500):
            sl = slice(s, s + 500)
            ff = meta.f_hz.values[sl] if kind == "forced" else None
            o, xf, xb = process(d["acc"][sl].astype(float), d["x"][sl].astype(float), fs, rng, ff, skip)
            for k, v in o.items():
                cols.setdefault(k, []).append(v)
            for j in range(len(xf)):
                rid = s + j
                if meta.is_experimental.values[rid] and len(ex) < 3:
                    ex[rid] = (xf[j], xb[j], d["x"][rid].astype(float))
            print(f"  {kind}: {min(s + 500, len(meta))}/{len(meta)}", flush=True)
        for k, v in cols.items():
            meta[k] = np.concatenate(v)
        meta.to_csv(OUT / f"fft_{kind}.csv", index=False)
        res[kind] = (meta, ex, fs)
    # ------------------------------------------------ summaries
    fr, Fr = res["free"][0], res["forced"][0]
    eng = Fr.engagements_per_s > 0
    print("forced: dominant freq = forcing freq in %.1f %% of runs" % (np.mean(np.isclose(Fr.fft_dominant_freq_hz, Fr.f_hz, atol=0.15)) * 100))
    print("forced FFT-x NRMSE median: all %.3f | engaged %.3f | slack %.3f" % (Fr.fft_x_nrmse.median(), Fr.fft_x_nrmse[eng].median(), Fr.fft_x_nrmse[~eng].median()))
    print("forced amp ratio FFT/num median %.3f" % np.median(Fr.fft_x_amp_cm / Fr.numerical_x_amp_band_cm))
    print("2nd harmonic ratio median: engaged %.3f slack %.3f" % (Fr.harmonic2_ratio[eng].median(), Fr.harmonic2_ratio[~eng].median()))
    print("3rd harmonic ratio median: engaged %.3f slack %.3f" % (Fr.harmonic3_ratio[eng].median(), Fr.harmonic3_ratio[~eng].median()))
    print("free FFT-x NRMSE median %.3f; free dominant freq range %.2f-%.2f Hz" % (fr.fft_x_nrmse.median(), fr.fft_dominant_freq_hz.min(), fr.fft_dominant_freq_hz.max()))
    # ------------------------------------------------ figures
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    meta, ex, fs = res["forced"]
    rid = list(ex)[0] if ex else 0
    sel = meta[meta.is_experimental & np.isclose(meta.A_N, 0.7) & np.isclose(meta.f_hz, 2.5)]
    if len(sel):
        rid = sel.index[0]
        d = np.load(D / "forced.npz")
        o, xf, xb = process(d["acc"][rid:rid + 1].astype(float), d["x"][rid:rid + 1].astype(float), fs, rng, meta.f_hz.values[rid:rid + 1], 5.0)
        t = np.arange(xf.shape[1]) / fs
        ax[0, 0].plot(t, d["x"][rid] * 100, color="0.6", lw=1, label="numerical x_n(t)")
        ax[0, 0].plot(t, xb[0] * 100, "k", lw=1.2, label="numerical x_n(t), 0.8–30 Hz band")
        ax[0, 0].plot(t, xf[0] * 100, "C3--", lw=1, label="x(t) from FFT of measured acceleration")
        ax[0, 0].set(xlim=(4, 8), xlabel="time [s]", ylabel="x [cm]", title="Run at the rig configuration, A = 0.7 N, f = 2.5 Hz")
        ax[0, 0].legend(fontsize=7)
    for g, c in ((Fr[eng], "C3"), (Fr[~eng], "C0")):
        ax[0, 1].scatter(g.numerical_x_amp_band_cm, g.fft_x_amp_cm, s=3, alpha=0.4, c=c)
    lim = [1e-2, 60]
    ax[0, 1].plot(lim, lim, "k--", lw=1)
    ax[0, 1].set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="numerical amplitude [cm]", ylabel="FFT-derived amplitude [cm]",
                 title="All 7,500 forced runs: amplitude (red: wires engage, blue: slack)")
    bins = np.linspace(0, 1, 41)
    ax[1, 0].hist(Fr.fft_x_nrmse[eng].clip(0, 1), bins, alpha=0.6, color="C3", label="wires engage")
    ax[1, 0].hist(Fr.fft_x_nrmse[~eng].clip(0, 1), bins, alpha=0.6, color="C0", label="slack regime")
    ax[1, 0].hist(fr.fft_x_nrmse.clip(0, 1), bins, alpha=0.6, color="C2", label="free vibration")
    ax[1, 0].set(xlabel="NRMSE of x_FFT(t) against x_n(t)", ylabel="number of runs", title="Accuracy of FFT-derived displacement, all 8,000 runs")
    ax[1, 0].legend(fontsize=7)
    piv = Fr[np.isclose(Fr.A_N, 0.7) & np.isclose(Fr.M, 0.075)].groupby("f_hz")[["harmonic2_ratio", "harmonic3_ratio"]].median()
    ax[1, 1].plot(piv.index, piv.harmonic2_ratio, "o-", label="2nd harmonic / fundamental")
    ax[1, 1].plot(piv.index, piv.harmonic3_ratio, "s-", label="3rd harmonic / fundamental")
    ax[1, 1].set(xlabel="forcing frequency [Hz]", ylabel="amplitude ratio (median over b, h)", title="Harmonic content from the FFT (M = 75 g, A = 0.7 N)")
    ax[1, 1].legend(fontsize=7)
    for a in ax.flat: a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "fft_dataset_summary.png", dpi=120); plt.close()

    # FRC from FFT vs numerical, experimental configuration
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    S = Fr[Fr.is_experimental]
    for A_, cc in zip(sorted(S.A_N.unique()), plt.cm.viridis(np.linspace(0, 0.9, 5))):
        g = S[np.isclose(S.A_N, A_)].sort_values("f_hz")
        ax[0].plot(g.f_hz, g.numerical_x_amp_band_cm, "o-", color=cc, ms=3, label=f"A = {A_} N")
        ax[0].plot(g.f_hz, g.fft_x_amp_cm, "x--", color=cc, ms=5)
        ax[1].plot(g.f_hz, g.fft_dominant_freq_hz, "o-", color=cc, ms=3)
    ax[1].plot([1, 10], [1, 10], "k:", lw=1, label="dominant = forcing")
    ax[0].set(yscale="log", xlabel="forcing frequency [Hz]", ylabel="steady amplitude [cm]", title="Rig configuration: numerical (o) vs FFT-derived (x) amplitude")
    ax[1].set(xlabel="forcing frequency [Hz]", ylabel="dominant frequency of response [Hz]", title="Dominant response frequency from the FFT")
    ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
    for a in ax: a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "fft_frc_rig_config.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()
