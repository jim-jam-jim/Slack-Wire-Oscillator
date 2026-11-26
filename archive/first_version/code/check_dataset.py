"""Sanity plots: synthetic vs real, FRC, period-vs-amplitude, degradation trends."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from io_utils import load_all

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "synthetic_data"
OUT = ROOT / "outputs" / "synthetic_checks"
OUT.mkdir(parents=True, exist_ok=True)
meta = pd.read_csv(D / "metadata.csv")
free_r, forced_r = load_all()

# 1. real vs synthetic AZ, free and forced
f = np.load(D / "free.npz"); rp = np.load(D / "replay.npz")
mf = meta[meta.family == "free"].reset_index(drop=True)
mr = meta[meta.family == "replay"].reset_index(drop=True)
fig, ax = plt.subplots(4, 1, figsize=(12, 10))
ax[0].plot(np.arange(2000) / 1000, free_r["Free_T1"]["AZ"], "k", lw=0.6); ax[0].set_title("REAL Free_T1 (AZ, g)")
i = int(np.argmin(np.abs(mf.slack_factor - 1.0) + np.abs(mf.k_factor - 1.0)))
ax[1].plot(f["t"], f["AZ"][i], "C0", lw=0.6)
ax[1].set_title(f"SYNTHETIC free {mf.run_id[i]} (slack x{mf.slack_factor[i]:.2f}, k x{mf.k_factor[i]:.2f})")
ax[2].plot(np.arange(10000) / 1000, forced_r["Forced_Sample1_T7"]["AZ"], "k", lw=0.6); ax[2].set_xlim(2, 6)
ax[2].set_title("REAL Forced_Sample1_T7")
j = int(np.where((mr.source_record == "Forced_Sample1_T7") & (np.abs(mr.slack_factor - 1) < 0.1))[0][0])
ax[3].plot(rp["t"], rp["AZ"][j], "C0", lw=0.6); ax[3].set_xlim(2, 6)
ax[3].set_title(f"SYNTHETIC replay of T7 force ({mr.run_id[j]})")
for a in ax: a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT / "real_vs_synthetic.png", dpi=90); plt.close()

# 2. FRC from sine dwells, coloured by slack level
ms = meta[meta.family == "sine"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
sc = ax[0].scatter(ms.force_freq_hz, ms.ss_disp_amp_m * 1000, c=ms.slack_factor, s=10, cmap="viridis")
plt.colorbar(sc, ax=ax[0], label="slack factor"); ax[0].set(xlabel="forcing frequency [Hz]", ylabel="steady disp. amplitude [mm]", title="Synthetic FRC (sine dwells)")
# 3. period vs amplitude in free decays (from true x zero-crossings)
P_, A_, S_ = [], [], []
for r in range(len(mf)):
    x = f["x"][r]
    tt = f["taut1"][r] | f["taut2"][r]
    on = np.where(~tt[:-1] & tt[1:])[0]          # string-engagement events (snaps)
    for a, b in zip(on[:-1], on[1:]):
        if b - a < 30:
            continue
        P_.append((b - a) / 1000); A_.append(np.abs(x[a:b]).max() * 1000); S_.append(mf.slack_factor[r])
sc = ax[1].scatter(A_, P_, c=S_, s=6, cmap="viridis")
ax[1].set(xlabel="peak |x| between snaps [mm]", ylabel="time between snaps [s]",
          title="Free decay: snap interval vs amplitude & slack (dead-zone signature)")
for a in ax: a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT / "frc_and_period_amplitude.png", dpi=90); plt.close()

# 4. degradation sequences
md = meta[meta.family == "degrade"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for s, g in md.groupby("sequence_id"):
    ax[0].plot(g.service_time, g.slack_factor, alpha=0.7); ax[1].plot(g.service_time, g.k_factor, alpha=0.7)
ax[0].set(xlabel="service time (normalised)", ylabel="slack factor", title="Slow time: slack growth")
ax[1].set(xlabel="service time (normalised)", ylabel="stiffness factor", title="Slow time: stiffness loss")
for a in ax: a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT / "degradation_sequences.png", dpi=90); plt.close()
print("saved to", OUT)
