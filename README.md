# Nonlinear Dynamics of a Slack-Wire Oscillator

B.Tech. Project, Department of Civil Engineering, IIT Delhi
Aryan Raj (2023CE10876) · Supervisor: Prof. Arnab Banerjee · November 2026

A mass sliding on a guide rod is held by two slack elastic wires. The wires carry no force inside a slack region and stiffen geometrically outside it, so the oscillator has no single natural frequency. This project combines:

- experiments
- a mathematical model solved with several numerical methods
- FFT analysis
- a dataset of virtual experiments
- machine-learning models

Together they predict the response of the oscillator under free and forced vibration.

## Interactive virtual experiment

Open [`virtual-lab/index.html`](virtual-lab/index.html) in a browser to use the animated slack-wire setup offline. Adjust mass, anchor distance, natural wire length, initial conditions, damping and harmonic forcing; inspect response plots and export numerical results as CSV. See [`virtual-lab/README.md`](virtual-lab/README.md) for model assumptions and verification instructions.

**Final report:** [report/BTP_Report_Aryan_Raj.pdf](report/BTP_Report_Aryan_Raj.pdf) (Word version: `report/BTP_Report_Aryan_Raj.docx`), 46 pages.

---

## Folder layout

```
BTP/
├── README.md                     this file
├── Aryan_Raj_midterm_btp (1).pptx  mid-term presentation
├── Free Vibration/               10 measured free-vibration records (AZ, LabVIEW .xlsx)
├── Forced Vibration/             10 measured forced records (AZ + Force, LabVIEW .xlsx)
├── code/
│   ├── io_utils.py               reads the LabVIEW .xlsx files
│   ├── slack_model.py, string_law.py   sensor AC-coupling filter and tensile law (used by v2)
│   └── v2/                       all project code (see "Running the pipeline")
├── dataset/                      8,000 virtual experiments + README.md describing the files
├── outputs/v2/                   all results and figures
│   ├── calibration/              model calibration on the free-vibration tests
│   ├── numerical_methods/        RK4 / RK45+events / Newmark-β / central difference
│   ├── experiments/              FFT of the tests, x(t) by FFT, matched numerical runs
│   ├── dataset_checks/           backbone and frequency-response curves of the dataset
│   ├── fft_dataset/              FFT pipeline applied to all 8,000 runs
│   ├── ml/                       data-driven models (MLP, gradient boosting, LSTM, CNN)
│   ├── comparison/               experiment vs numerical vs ML
│   └── extra/                    phase portraits, bifurcation, spectrograms, design maps, parity
├── report/
│   ├── BTP_Report_Aryan_Raj.pdf / .docx   final report
│   ├── figures/                  photos, schematic, workflow and model figures
│   └── build/                    report generator (main.js, content.js, build.js, finalize.ps1)
└── archive/first_version/        earlier version of the project (kept for reference, not used)
```

## Rig and tested configuration

| Quantity | Value |
|---|---|
| Moving mass M (block 49 g + accelerometer 26 g) | 75 g |
| Anchor distance b | 15 cm |
| Natural length of each wire a | 15.26 cm |
| Slack half-width h = √(a² − b²) | 2.8 cm |
| Sampling rate | 1,000 Hz |

## Mathematical model

F_s(x) = 2k·x·(1 − a/√(b² + x²))·H(|x| − h),  k = EA/a

- **Free vibration:** M ẍ + c ẋ + μMg sgn(ẋ) + F_s(x) = 0
- **Forced vibration:** M ẍ + c ẋ + μMg sgn(ẋ) + F_s(x) = A sin(2πft)

Calibrated on the free-vibration tests:

| Parameter | Value |
|---|---|
| Wire axial rigidity EA | 4.02 N |
| Wire stiffness k = EA/a | 26.4 N/m |
| Viscous damping c | 0.031 N·s/m |
| Friction coefficient μ | 0.116 |

## Running the pipeline

Python 3.13 with numpy, scipy, pandas, matplotlib, scikit-learn and PyTorch (CPU). Run from `code/v2`, in this order:

```
python calibrate.py normal          # waveform calibration (first pass)
python calibrate_features.py        # burst-feature calibration -> outputs/v2/calibration/features/params.json
python numerical_methods.py         # comparison of numerical methods
python generate.py                  # dataset (about 10 minutes)
python verify.py                    # dataset checks
python experiments.py               # FFT of the tests, x(t) by FFT, matched numerical runs
python fft_dataset.py               # FFT of all dataset runs
python ml_forward.py                # response models + LSTM (about 25 minutes)
python ml_inverse.py                # inverse CNN + LSTM on experimental records
python compare.py                   # experiment vs numerical vs ML
python extra_figures.py             # phase portraits, bifurcation, spectrograms, design maps, parity
```

To rebuild the report (needs Node.js and Microsoft Word), run from `report/build`:

```
node main.js
powershell -ExecutionPolicy Bypass -File finalize.ps1
```

`finalize.ps1` updates the table of contents and the lists of figures and tables, then exports the PDF.

## Key results

- **FFT of the forced tests:** the forcing frequencies are 2.5 Hz (T1–T4, T6), 2.8–2.9 Hz (T7–T10) and 8.5 Hz (T5). The force amplitudes are 0.36–0.81 N, and 4.36 N for T5.
- **Numerical methods:** all four methods agree for free vibration. Repeated wire engagement needs RK4 with Δt = 0.1 ms or the Newmark-β method. Event detection is the most efficient accurate method, and central difference is unsuitable.
- **Nonlinear dynamics:**
  - the period grows as the amplitude decays
  - forcing gives irregular motion with jumps and hysteresis between about 1.4 and 3.6 Hz (bifurcation diagram)
  - only odd harmonics appear in the along-guide response
- **Dataset:** 125 configurations of mass (50–150 g), anchor distance (10–20 cm) and natural length (10.05–20.62 cm). 500 free runs and 7,500 forced runs (A = 0.3–1.2 N, f = 1–10 Hz).
- **Machine learning:**
  - amplitude predicted with R² = 0.99 at unseen configurations (median error 4.3 %)
  - engagement rate closest to the experiment (2.5–3.0 per second, against 2.3–2.9 measured)
  - the inverse CNN recovers the mass (1 % error) and anchor distance (3 % error) from measured free vibration
  - an LSTM trained on the experimental records predicts held-out tests with correlations of 0.86–0.95

## Notes

- **Dataset:** the dataset consists of *virtual experiments* generated by the calibrated model, not measurements. The report states this explicitly.
- **Accelerometer:** the rig accelerometer (channel AZ, mounted on top of the block) senses mainly the out-of-plane motion driven by wire tension. Displacement along the guide therefore cannot be measured directly with it.
- **Force units:** the force channel is interpreted in kN.
- **Archive:** `archive/first_version/` holds the first version of the project (asymmetric-string model, earlier dataset and report). The current results do not depend on it.
