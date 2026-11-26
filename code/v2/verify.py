"""Verification plots and summary of the generated dataset."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from model import backbone_period, M_EXP, B_EXP, A_EXP      # noqa: E402
from io_utils import load_all                                # noqa: E402

ROOT = HERE.parents[1]
D = ROOT / "dataset"
OUT = ROOT / "outputs" / "v2" / "dataset_checks"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9})
cal = json.loads((D / "dataset_info.json").read_text())["calibrated"]
fr, Fr = pd.read_csv(D / "metadata_free.csv"), pd.read_csv(D / "metadata_forced.csv")
fd, Fd = np.load(D / "free.npz"), np.load(D / "forced.npz")

# 1. experimental configuration: measured AZ vs dataset AZ, and dataset x(t)
free_r, forced_r = load_all()
ie = fr.index[fr.is_experimental & np.isclose(fr.x0_m.abs(), 0.12)][0]
fig, ax = plt.subplots(3, 1, figsize=(10, 7.5))
ax[0].plot(np.arange(2000) / 1000, free_r["Free_T1"]["AZ"], "k", lw=0.6); ax[0].set_title("Measured free vibration, Free_T1 (AZ, g)")
ax[1].plot(fd["t"], fd["AZ"][ie], "C0", lw=0.6); ax[1].set_title(f"Dataset run {fr.run_id[ie]}: experimental configuration, release 12 cm (AZ, g)")
ax[2].plot(fd["t"], fd["x"][ie] * 100, "C3"); ax[2].axhspan(-fr.h[ie] * 100, fr.h[ie] * 100, color="orange", alpha=0.2, label="dead zone")
ax[2].set(title="Same run: displacement x(t)", ylabel="x [cm]", xlabel="time [s]"); ax[2].legend()
for a in ax: a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT / "experimental_config_free.png", dpi=110); plt.close()

# 2. backbone: frequency from engagement intervals vs release, against PDF eq. (14)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for a_, (var, lv) in zip(ax, (("M", sorted(fr.M.unique())), ("b", sorted(fr.b.unique())), ("h", sorted(fr.h.unique())))):
    base = dict(M=M_EXP, b=B_EXP, h=0.028)
    for v in lv:
        sel = fr.copy()
        for k2, v2 in base.items():
            if k2 != var:
                sel = sel[np.isclose(sel[k2], v2, atol=1e-3)]
        sel = sel[np.isclose(sel[var], v, atol=1e-4)]
        M, b, h = (v if var == "M" else M_EXP), (v if var == "b" else B_EXP), (v if var == "h" else 0.028)
        a = float(np.sqrt(b ** 2 + h ** 2)); k = cal["EA_N"] / a
        A = np.linspace(h * 1.15, 0.16, 40)
        a_.plot([1 / backbone_period(x, M, k, a, b) for x in A], A * 100, lw=1.2,
                label=f"{var} = {v*1000:.0f} {'g' if var == 'M' else 'mm'}")
        a_.scatter(sel.freq_from_engagements_hz, sel.x0_m.abs() * 100, s=14)
    a_.set(xlabel="frequency [Hz]", ylabel="amplitude [cm]", title=f"Backbone: effect of {var}")
    a_.legend(fontsize=7); a_.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT / "backbone_curves.png", dpi=110); plt.close()

# 3. frequency-response curves (A = 0.7 N): effect of M, b, h
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
F7 = Fr[np.isclose(Fr.A_N, 0.7)]
for a_, var in zip(ax, ("M", "b", "h")):
    base = dict(M=M_EXP, b=B_EXP, h=0.028)
    sel = F7.copy()
    for k2, v2 in base.items():
        if k2 != var:
            sel = sel[np.isclose(sel[k2], v2, atol=1e-3)]
    for v, g in sel.groupby(var):
        g = g.sort_values("f_hz")
        a_.plot(g.f_hz, g.ss_amp_x_m * 100, "o-", ms=3, label=f"{var} = {v*1000:.0f} {'g' if var == 'M' else 'mm'}")
    a_.set(xlabel="forcing frequency [Hz]", ylabel="steady amplitude [cm]", title=f"FRC (A = 0.7 N): effect of {var}", yscale="log")
    a_.legend(fontsize=7); a_.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT / "frequency_response.png", dpi=110); plt.close()

# 4. forced example at the experimental configuration (2.5 Hz)
j = Fr.index[Fr.is_experimental & np.isclose(Fr.f_hz, 2.5) & np.isclose(Fr.A_N, 0.7)][0]
fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
ax[0].plot(Fd["t"], Fd["F"][j], "C2"); ax[0].set(ylabel="F [N]", title=f"Dataset run {Fr.run_id[j]}: experimental configuration, A = 0.7 N, f = 2.5 Hz")
ax[1].plot(Fd["t"], Fd["x"][j] * 100, "C3"); ax[1].axhspan(-Fr.h[j] * 100, Fr.h[j] * 100, color="orange", alpha=0.2); ax[1].set(ylabel="x [cm]")
ax[2].plot(Fd["t"], Fd["AZ"][j], "C0", lw=0.6); ax[2].set(ylabel="AZ [g]", xlabel="time [s]")
for a in ax: a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT / "experimental_config_forced.png", dpi=110); plt.close()

summary = {
    "free_runs": len(fr), "forced_runs": len(Fr), "configurations": int(fr.config_id.nunique()),
    "free_runs_with_engagement_%": float((fr.n_engagements > 0).mean() * 100),
    "forced_runs_with_engagement_%": float((Fr.engagements_per_s > 0).mean() * 100),
    "forced_exceeding_rod_%": float(Fr.exceeds_rod.mean() * 100),
    "natural_length_range_cm": [float(fr.a.min() * 100), float(fr.a.max() * 100)],
    "k_range_N_per_m": [float(fr.k_N_per_m.min()), float(fr.k_N_per_m.max())],
    "split_runs_forced": Fr.split.value_counts().to_dict(), "split_runs_free": fr.split.value_counts().to_dict(),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
