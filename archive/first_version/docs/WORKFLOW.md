# BTP workflow — Slack-string mass system: physics, synthetic data, ML and digital twin

**Working title:** Data-driven response prediction and digital twin of a nonlinear slack-string (dead-zone) mass system for vibration control
Aryan Raj (2023CE10876) · Supervisor: Prof. Arnab Banerjee · Dept. of Civil Engineering, IIT Delhi

---

## 0. What exists and what is missing

| You have | You do not have, so synthetic data fills it in |
|---|---|
| Tensile test, 7 specimens: d = 2.8 mm, max load 112.8 N, 18.3 MPa | Measurements at **several slack levels** and **string stiffnesses** |
| 10 free-decay records (`Free_T1–T10`, AZ only, 2000 samples) | **Displacement / tension** (only acceleration was measured) |
| 10 forced records (`Forced_Sample1_T1–T10`, AZ + Force, 10 000 samples), excited near 2.5 Hz, 2.9 Hz and 8.5 Hz | **Frequency sweeps** (up and down), random excitation |
| Rig geometry photos, midterm deck | **Slow-time degradation histories** for the digital twin |

So the plan is: **calibrate a physics simulator on the real tests → generate a large labelled synthetic dataset → train and compare models on synthetic data → validate every model back on the 20 real records.** The real data are the referee; the synthetic data are the training ground.

---

## 1. Pipeline overview

```
 Tensile test ──► String law T(ε)  ─┐
                                    ├─► Physics simulator ──► Calibration on      ──► Synthetic dataset
 Rig geometry ──► Dead-zone model  ─┘    (RK4, batch)          free + forced tests      (6 families, ~3000 runs)
                                                                                              │
          ┌───────────────────────────────────────────────────────────────────────────────────┤
          ▼                              ▼                                ▼                   ▼
  Physics identification       ML response models               Digital twin (slow time)   Vibration control
  (k, h, c from 1 decay)       NARX → LSTM → hybrid/PINN        GP tracking of k(t), h(t)  slack choice, NN-MPC
          └──────────────────────────────┴───────── validate on the 20 real records ───────┘
```

Code lives in `code/`, results in `outputs/`, data in `synthetic_data/`.

| Step | Script | Output |
|---|---|---|
| 1 String law | `code/string_law.py` | `outputs/tensile/string_law.png` |
| 2 Simulator | `code/slack_model.py` | (module) |
| 3a Free-decay calibration | `code/calibrate.py x` / `code/calibrate.py normal` | `outputs/calibration/<axis>/` |
| 3b Forced calibration + axis choice | `code/calibrate_forced.py` | `outputs/calibration/selected.json`, `forced_validation.png` |
| 4 Synthetic data | `code/generate_dataset.py` | `synthetic_data/*.npz`, `metadata.csv` |
| 5+ ML, DT, control | (next steps) | |

---

## 2. Phase 1 — String force law from the tensile test

The digitised mean load–extension curve (Fig. 6) has three regimes:

1. **Initial stiff toe:** 0 → ~2 N within ~15 mm
2. **Soft plateau:** ~0.02 N/mm up to ~300 mm
3. **Lock-up:** ~0.67 N/mm to failure at ~113 N, ~500 mm

Fitted compact law (extension e in mm, load in N):

T(e) = F₀(1 − e^(−e/e₀)) + k₁e + k₂·w·ln(1 + e^((e − e_lock)/w))

with F₀ = 1.62 N, e₀ = 4.16 mm, k₁ = 0.020 N/mm, k₂ = 0.667 N/mm, e_lock = 347 mm, w = 17.4 mm.

It is used per unit strain, ε = (L − a)/a, so it rescales to the rig string length. The 7-specimen scatter becomes random "specimen variants" (an extension shift and a ±4 % load scale) for every synthetic string. On the rig the string only reaches the toe/plateau region, a few percent of breaking load. That is why the motion looks like a **snap** followed by a soft pull.

## 3. Phase 2 — Physics model (dead zone, two strings)

Mass M slides on the guide (x). String i goes from the mass to an anchor at (dᵢ, ±bᵢ), with natural length aᵢ = √(bᵢ² + hᵢ²). It is slack while |x − dᵢ| ≤ hᵢ.

M ẍ = −Σᵢ Tᵢ (x − dᵢ)/Lᵢ − c ẋ − F_c tanh(ẋ/v_ε) + f(t),  Lᵢ = √((x − dᵢ)² + bᵢ²)

Tᵢ = T_law(εᵢ) + c_s·ε̇ᵢ·aᵢ when taut, otherwise 0.

With d = 0, b₁ = b₂ and a linear law this is exactly the midterm equation F_s = 2k(L − a)x/L. Extras that the real data needed:

- **Coulomb friction on the rod (F_c):** the long flat plateaus
- **String internal damping (c_s):** short snaps
- **Anchor offsets dᵢ:** a slightly asymmetric dead zone

## 4. Phase 3 — Calibration against the real tests

- **Measurement model.** The logger signal is *not* the clean acceleration. It shows one-signed negative bursts, a positive recovery tail with near-zero net area (AC coupling of a piezo/IEPE sensor), ~0.00033 g quantisation and impact chatter spikes. The simulator therefore has a sensor layer: axis projection → chatter → noise → quantisation → first-order high-pass.
- **Two hypotheses tested** for what AZ measures: `x` (along-guide acceleration) and `normal` (out-of-plane jerk proportional to string tension). The one with the lower validation error is kept.
- **Free decays:** differential evolution fits the shared rig parameters on T1, T4 and T7 (each run with its own release amplitude and time). It is **validated** on T2, T5, T9 and T10. T3 and T8 are excluded as weak, single-burst runs.
- **Forced tests:** the measured Force records are replayed through the model to find the logger's force units (N per unit). The response is then compared with the measured AZ.
- **Results:** in `outputs/calibration/` (fit plots, `selected.json`).

**Calibration results:**

| | Along-rod axis (`x`) | Out-of-plane axis (`normal`) ✔ |
|---|---|---|
| Fit error on T1, T4, T7 (NMSE, 12 Hz low-passed) | 0.47 | **0.32** |
| Validation error on T2, T5, T9, T10 | 0.51 | **0.31** (0.18–0.43) |

The selected model reproduces the repeated bursts, the snap interval growing as the motion decays, and the positive AC-coupling tails.

Fitted values (effective, because M and b are assumed):

| Parameter | Value |
|---|---|
| Slack h₁ / h₂ | 49.5 / 33.3 mm |
| Anchor offset d₁ / d₂ | 36 / 3 mm |
| Guide friction F_c | 0.18 N |
| Viscous damping c | 0.32 N·s/m |
| String damping c_s | 1.54 N·s/m |
| Effective gauge length | 370 mm |
| Sensor high-pass corner | 1.48 Hz (typical of IEPE) |
| Out-of-plane coupling γ | 0.066 |

Forced tests (replaying the measured Force records, matched on RMS and burst rate):

- **Force level:** about 1.5–2.7 N std. The measured Force channel is therefore about 1,000–2,600 N per logger unit (median ≈ 1,460), which suggests the logger records Force in kN.
- **Response level:** RMS within about 1.2–1.5× of measured. The two weak runs (T4, T5) give no bursts in the model either.

**Known limitations, stated honestly in the report:**

- **Burst rate.** The rig bursts once per forcing cycle (~2.9/s). The model bursts only ~1–2/s, so it under-engages the strings under forcing. Likely causes are the forcing being applied through the base/anchor rather than on the mass, or friction being lower when moving. Measuring how the shaker is attached would settle it.
- **Unmodelled early bursts.** Free_T4 and Free_T10 have a burst before the main release, probably from handling.
- **Effective parameters.** M and b are assumptions, so k, h and c are effective values until the rig is measured.

**Assumptions to replace with measurements** (they change absolute numbers, not the method):

| Quantity | Assumed | How to get it |
|---|---|---|
| Sampling rate | 1000 Hz | Logger settings |
| AZ units | g | Logger / sensor datasheet |
| Force units | fitted scale | Force sensor sensitivity |
| Moving mass M | 0.15 kg | Weigh block + sensor |
| Anchor distance b | 0.20 m | Ruler on the rig |
| Tensile gauge length | absorbed into the fitted effective stiffness | UTM test record |
| Accelerometer axis | chosen by calibration | Check the mounting |

## 5. Phase 4 — Synthetic dataset (`synthetic_data/`)

| Family | Runs (default) | Length | Forcing | Purpose |
|---|---|---|---|---|
| `free` | 500 | 2 s | release from x₀ | period vs amplitude, identification of k, h |
| `sine` | 500 | 10 s | sine dwell, 1–14 Hz | frequency-response curve (FRC) |
| `sweep_up` / `sweep_down` | 100 + 100 (paired) | 30 s | stepped sine, 0.5 Hz steps | jumps, hysteresis |
| `random` | 300 | 10 s | band-limited noise, 0.5–20 Hz | ML training (richest data) |
| `replay` | 50 | 10 s | the 10 measured Force records × 5 slack levels | synthetic twins of the real tests |
| `degrade` | 25 sequences × 30 | 2 s each | free decay at each service time | digital twin: slack growth / stiffness loss (cases A, B, C, re-tensioning) |

**Varied parameters:**

- slack: 5 levels, 0.5–1.5 × nominal, with left/right mismatch
- stiffness: 0.8–1.2 × nominal, plus specimen scatter (degradation sequences go down to ~0.55×)
- mass: 0.85–1.3 × nominal
- damping and friction: ±30 %
- sensor noise: 0.001–0.006 g
- force amplitude: 0.6–3 N, capped so the stroke stays on the guide rod

**Channels per run:**

- `AZ`: logger-like acceleration [g]
- `Force`: measured force [N]
- truth: `x`, `v`, `a`, `f`, `T1`, `T2`, `taut1`, `taut2`
- `inst_freq_hz` (sweeps only)

`metadata.csv` holds one row per run with all parameters and labels, plus a `split` column:

- **train / val / test** are assigned by whole run.
- **`test_unseen_slack`:** slack level 1.25× is held out completely, to test generalisation.
- **Degradation sequences** are split by whole sequence.

`rig_format_examples/` has a few runs as 2-column CSV (AZ, Force) that look like your rig files.

**Loading the data:**

```python
import numpy as np, pandas as pd
meta = pd.read_csv("synthetic_data/metadata.csv")
d = np.load("synthetic_data/random.npz")           # arrays shaped (runs, samples)
m = meta[meta.family == "random"].reset_index(drop=True)   # row i  <->  d["AZ"][i]
train = m.split == "train"
X, Y = d["Force"][train], d["AZ"][train]           # e.g. force -> response model
```

**Regenerating the data** (re-run after you measure M, b, fs or the gauge length):

```powershell
cd D:\BTP\code; python string_law.py; python calibrate.py x; python calibrate.py normal; python calibrate_forced.py; python generate_dataset.py; python check_dataset.py
```

## 6. Phase 5 — Analysis on real + synthetic data

1. **Free decay:** burst/peak detection → period vs amplitude (dead-zone signature: period grows as amplitude decays; measured 0.25 → 0.40 s), energy decay, restoring-force curve.
2. **Forced:** steady-state amplitude vs frequency (FRC) at each slack level, up/down sweep comparison (jump, hysteresis), harmonics at 2f and 3f.

## 7. Phase 6 — Models (all scored on synthetic test sets **and** the 20 real records)

| # | Model | Input → output | Role |
|---|---|---|---|
| 0 | Calibrated physics model | f(t), params → x, a | Baseline |
| 1 | NARX / MLP | past AZ, past F → next AZ | Simple data-driven baseline |
| 2 | LSTM / GRU | F(t) sequence (+ slack) → AZ(t), x(t) | Sequence model |
| 3 | Hybrid (physics + NN residual) and PINN / PI-LSTM | as 2, with the equation of motion in the loss | Best of both |
| 4 | SINDy (optional) | x, v, a → equation | Interpretable law recovery |
| 5 | Inverse model: 1D-CNN / GP | a free decay → (k, h, c) with uncertainty | Parameter identification for the twin |

**Metrics:** NRMSE of the response, peak-amplitude error, FRC match (including jump frequency), and parameter error for k and h. Robustness is tested by varying noise level and down-sampling (midterm objective 5).

## 8. Phase 7 — Digital twin (slow time)

1. **Fast time:** the inverse model (5) turns each new free decay into estimates of k and h.
2. **Slow time:** a Gaussian process (as in Chakraborty & Adhikari, 2021) tracks k(τ) and h(τ) over service time, forecasts them with uncertainty bounds, and flags slack/stiffness changes and re-tensioning events.
3. **Test** on the `degrade` sequences (cases A = stiffness, B = slack, C = both), then on the rig by changing slack in known steps.

## 9. Phase 8 — Vibration control

- **Passive:** use the response model to map the FRC against slack and pick a slack/pretension that avoids resonance and jump zones.
- **Active, in simulation:** an NN surrogate inside a model-predictive controller. Compare the response with and without control.

## 10. Final report structure

Introduction & gap → String law & physics model → Experiments → Calibration & synthetic data → Physics identification → ML models → Digital twin → Control → Results comparison → Conclusions & future work.
