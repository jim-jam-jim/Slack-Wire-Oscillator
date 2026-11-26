# Slack-wire oscillator dataset (free and forced vibration)

Generated with `code/v2/generate.py` from the mathematical model in
*Slack_Wire_Oscillator_Mathematical_Model.pdf*, calibrated on the 10 measured free-vibration
records (M = 75 g, b = 15 cm, natural length a = 15.26 cm, slack h = 2.8 cm).

## Model
M x'' + c x' + μ M g sgn(x') + F_s(x) = F(t),  F_s(x) = 2 k x (1 − a/√(b² + x²)) H(|x| − h),  k = EA/a

Calibrated values (file `dataset_info.json`): EA = 4.02 N, c = 0.031 N·s/m, μ = 0.116.
The same string is used everywhere, so k = EA/a changes with the natural length (19.5–40 N/m).

## Grid (125 configurations)
| Variable | Levels |
|---|---|
| Mass M | 50, 75, 100, 125, 150 g |
| Anchor distance b | 10, 12.5, 15, 17.5, 20 cm |
| Slack h | 1.0, 2.0, 2.8, 4.0, 5.0 cm → natural length a = √(b² + h²) = 10.05–20.62 cm |

* **Free vibration** (`free.npz`, `metadata_free.csv`): 500 runs, release |x₀| = 8, 10, 12, 14 cm, 3 s at 1 kHz.
* **Forced vibration** (`forced.npz`, `metadata_forced.csv`): 7,500 runs, F(t) = A sin(2πft),
  A = 0.3, 0.5, 0.7, 0.9, 1.2 N; f = 1, 1.5, 2, 2.5, 2.9, 3.5, 4, 5, 6, 7, 8.5, 10 Hz; 10 s at 500 Hz.

## Channels (arrays of shape runs × samples; row i matches row i of the metadata file)
`x` displacement [m] · `v` velocity [m/s] · `acc` along-guide acceleration [m/s²] · `F` force [N] (forced) ·
`T` tension in each wire [N] · `AZ` logger-like accelerometer signal [g] (calibrated sensor model) · `t` time [s]

## Metadata columns
Parameters (M, b, h, a, k, x₀ or A and f), the configuration id, the split, and summary features:
peak |x|, steady-state amplitude, RMS acceleration, dominant frequency (FFT of x), wire engagements per second,
and `exceeds_rod` (|x| > 25 cm, beyond the guide rod).

## Splits (by configuration, so no configuration appears in two splits)
* `test_experimental`: the rig configuration (75 g, 15 cm, 15.26 cm), held out completely for the comparison with the experiment
* `train` / `val` / `test`: the other 124 configurations, about 70 / 15 / 15 %

## Loading
```python
import numpy as np, pandas as pd
meta = pd.read_csv("dataset/metadata_forced.csv")
d = np.load("dataset/forced.npz")
x = d["x"][meta.index[meta.split == "train"]]
```
