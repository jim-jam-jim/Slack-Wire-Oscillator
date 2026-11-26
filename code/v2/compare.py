"""Experiment vs numerical model vs data-driven (ML) model for the 10 forced records.

ML = MLP response model trained on the dataset (experimental configuration never seen),
evaluated at the measured forcing (A, f) of each record.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "dataset"
OUT = ROOT / "outputs" / "v2" / "comparison"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9})

Fr = pd.read_csv(D / "metadata_forced.csv")
tr = Fr.split.isin(["train", "val"]).values
X = Fr[["M", "b", "a", "A_N", "f_hz"]].values
sc = StandardScaler().fit(X[tr])
amp = MLPRegressor(hidden_layer_sizes=(128, 128, 64), max_iter=1500, early_stopping=True, random_state=0, alpha=1e-4).fit(
    sc.transform(X[tr]), np.log10(Fr.ss_amp_x_m.values[tr] * 100 + 1e-3))
eng = MLPRegressor(hidden_layer_sizes=(128, 128, 64), max_iter=1500, early_stopping=True, random_state=0, alpha=1e-4).fit(
    sc.transform(X[tr]), Fr.engagements_per_s.values[tr])

ex = json.loads((ROOT / "outputs" / "v2" / "experiments" / "experiments.json").read_text())["forced"]
lstm = json.loads((ROOT / "outputs" / "v2" / "ml" / "inverse_and_experimental.json").read_text())["experimental_lstm"]
rows = []
for k, v in ex.items():
    q = sc.transform([[0.075, 0.150, 0.1526, v["A_N"], v["f_hz"]]])
    rows.append({"record": k.replace("Forced_Sample1_", ""), "f_Hz": v["f_hz"], "A_N": v["A_N"],
                 "exp_bursts_per_s": v["bursts_per_s"], "num_bursts_per_s": v["numerical_bursts_per_s"],
                 "ml_engagements_per_s": float(max(eng.predict(q)[0], 0)),
                 "exp_fft_x_amp_cm": v["fft_x_amp_cm"], "num_amp_cm": v["numerical_ss_amp_cm"],
                 "ml_amp_cm": float(10 ** amp.predict(q)[0]),
                 "exp_dominant_az_hz": v["az_peaks_hz"][0],
                 "explstm_corr": lstm.get(k, {}).get("corr_experimental_LSTM"), "num_corr": lstm.get(k, {}).get("corr_numerical")})
df = pd.DataFrame(rows)
df.to_csv(OUT / "forced_comparison.csv", index=False)
print(df.round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
xi = np.arange(len(df)); w = 0.27
ax[0].bar(xi - w, df.exp_bursts_per_s, w, label="experiment (bursts/s)", color="k")
ax[0].bar(xi, df.num_bursts_per_s, w, label="numerical model", color="C0")
ax[0].bar(xi + w, df.ml_engagements_per_s, w, label="ML (MLP on dataset)", color="C3")
ax[0].set(xticks=xi, xticklabels=df.record, ylabel="wire engagements per second", title="Engagement rate under forcing")
ax[1].bar(xi - w / 2, df.num_amp_cm, w, label="numerical model", color="C0")
ax[1].bar(xi + w / 2, df.ml_amp_cm, w, label="ML (MLP on dataset)", color="C3")
ax[1].plot(xi, df.exp_fft_x_amp_cm, "ks", label="experiment: x from FFT of AZ")
ax[1].set(xticks=xi, xticklabels=df.record, ylabel="steady amplitude [cm]", yscale="log", title="Displacement amplitude")
for a in ax: a.legend(fontsize=7); a.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(OUT / "forced_comparison.png", dpi=120); plt.close()
