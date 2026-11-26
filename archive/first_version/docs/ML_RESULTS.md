# ML models — results (Phase 6)

Code: `code/ml/`. Results, plots and score files: `outputs/ml/`.
Libraries: PyTorch 2.15 (CPU), scikit-learn 1.9. All models train on the synthetic dataset, with splits by whole run.

---

## A. Inverse models: one free decay → slack and stiffness (digital-twin identification)

**Input:** the logger AZ signal of a free decay. It is aligned at the first burst, then turned into two channels sampled at 200 Hz over 1.2 s: the rectified envelope and the 12 Hz low-passed signal. The same preprocessing is applied to real records.
**Output:** `slack_factor` (h / h_nominal) and `k_factor` (stiffness / nominal), each with an uncertainty.
**Training data:** 749 free decays (free + degradation families); 198 more for validation.

| Model | Description |
|---|---|
| GP | PCA (20 components) → Gaussian process with ARD RBF + noise kernel, one per target |
| CNN ensemble | 5 × 1D-CNN with mean + variance outputs (Gaussian NLL loss), trained with shift / scale / noise augmentation |

### Synthetic test results (error in %, MAPE)

| Test set | GP slack | GP stiffness | **CNN slack** | **CNN stiffness** |
|---|---|---|---|---|
| Test runs (slack levels seen in training) | 25.3 % | 6.4 % | **12.5 %** (R² 0.88) | **6.0 %** |
| Unseen slack level 1.25× | 12.4 % | 8.1 % | **9.9 %** | **7.7 %** |
| Degradation test sequences | 10.6 % | 7.6 % | **5.1 %** (R² 0.71) | **6.0 %** (R² 0.69) |

- **Uncertainty:** the 95 % intervals contain the true value in 86–98 % of cases, so the uncertainty is reasonably well calibrated.
- **R² on the unseen-slack set is negative but not meaningful.** The true slack barely varies inside that set (1.25 ± 5 %), so the % error is the measure to use.
- **Limit:** both models squeeze the extremes toward the middle (slack above 1.5×, stiffness below 0.7×). The mass varies between runs (0.85–1.3×), and acceleration only identifies stiffness relative to mass, not stiffness alone. Fixing this needs a known mass or a second measurement. It belongs in the report as an identifiability result.

### Real rig records (Free_T1–T10)

All ten tests were on the same rig setting, so the estimates should agree with each other and sit near 1.

| Model | Slack (mean ± spread across runs) | Stiffness |
|---|---|---|
| CNN ensemble | 0.93 ± 0.18 (0.88 ± 0.15 without weak runs T3, T8) | 0.97 ± 0.06 (0.99 ± 0.03 without T3, T8) |
| GP | 1.07 for every good run, wide bands | 0.95 for every good run |

- **The CNN passes this real-data check.**
- **The GP returns the same value for every real record.** It has fallen back to its default guess because the real signals sit outside its training data. That makes it a useful "out-of-distribution" warning for the digital twin.

Plots: `outputs/ml/inverse_parity.png`, `inverse_degradation_tracking.png`, `inverse_real_records.png`.

---

## B. Forward models: force f(t) → displacement x(t) (for control)

**Input:** the measured force (low-passed, 100 Hz) plus the slack and stiffness settings.
**Output:** displacement x(t) over the whole record, in simulation mode (no measured response is fed back).
**Data:** 615 runs for training, 96 for validation, 289 for testing (sine, random, sweep up and sweep down).

**Error measures:**
- `NRMSE`: error on the whole x(t), divided by the spread of x.
- `NRMSE_dyn`: the same after a 0.3 Hz high-pass. This removes the resting offset that guide-rod friction leaves behind. That offset is about 1.3× the oscillation amplitude and is essentially unpredictable, so `NRMSE_dyn` is the fair score.

| Model | NRMSE_dyn test | NRMSE_dyn unseen slack | NRMSE (with offset) test | Frequency-response amplitude error |
|---|---|---|---|---|
| Physics (nominal M, c, F_c) | 0.37 | **0.31** | **0.42** | 26 % |
| Linear model (force history only) | 0.44 | 0.41 | 0.80 | 18 % |
| MLP (nonlinear, force history only) | 0.38 | 0.42 | 0.55 | 28 % |
| **LSTM** | **0.36** | 0.35 | 0.50 | **16 %** |
| Hybrid physics + LSTM | 0.43 | 0.41 | 0.43 | 16 % |

Error by test type (NRMSE_dyn, median):

| Model | random | sine | sweep down | sweep up |
|---|---|---|---|---|
| Physics | 0.36 | **0.33** | 0.25 | 0.28 |
| LSTM | 0.38 | 0.40 | 0.24 | **0.24** |
| Hybrid | 0.37 | 0.60 | **0.23** | 0.28 |

**Findings:**
1. **The LSTM is the best data-driven model.** It matches the physics model on response shape and predicts the steady-state amplitude much better (16 % vs 26 % error), which is what vibration control needs.
2. **On synthetic data the physics baseline is very strong.** The data come from the same equations, and the baseline is only missing the per-run mass, damping and friction. On the real rig the physics model will also carry modelling errors, so the margin should change in ML's favour. That has to be confirmed with a displacement sensor.
3. **The hybrid did not add value this time.** Its validation error was best at epoch ~20 and then it overfitted, getting worse on sine runs. Next tries: a smaller network, dropout, or adding the physics equation to the training loss (PINN).
4. **The linear model fails on absolute position** (NRMSE 0.80). The response really is nonlinear (dead zone plus friction).

**Not yet tested on real data:** the rig records only acceleration, so there is no measured x(t) to compare against. Adding a displacement sensor or video tracking would allow it.

Plots: `outputs/ml/forward_examples.png`, `forward_frc.png`. Per-run scores: `forward_scores.csv`.
