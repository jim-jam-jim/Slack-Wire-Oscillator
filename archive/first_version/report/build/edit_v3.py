"""Edit content_v2.js: renumber chapters, add numerical-methods chapter, FFT of dataset, full-page workflow."""
import json
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
s = json.load(open(ROOT / "report/build/imgsizes.json"))
for f in ["report/figures/workflow_page.png", "outputs/v2/numerical_methods/methods_comparison.png",
          "outputs/v2/fft_dataset/fft_dataset_summary.png", "outputs/v2/fft_dataset/fft_frc_rig_config.png"]:
    s[f] = Image.open(ROOT / f).size
json.dump(s, open(ROOT / "report/build/imgsizes.json", "w"))

p = ROOT / "report/build/content_v2.js"
c = p.read_text(encoding="utf8")


def rep(a, b):
    global c
    assert a in c, "NOT FOUND: " + a[:80]
    c = c.replace(a, b, 1)


for old, new in [("11. CONCLUSIONS AND FUTURE WORK", "12. CONCLUSIONS AND FUTURE WORK"), ("11.1 Conclusions", "12.1 Conclusions"), ("11.2 Future work", "12.2 Future work"),
                 ("10. DISCUSSION", "11. DISCUSSION"), ("10.1 Behaviour", "11.1 Behaviour"), ("10.2 Numerical against", "11.2 Numerical against"), ("10.3 Limitations", "11.3 Limitations"),
                 ("9. COMPARISON OF EXPERIMENT", "10. COMPARISON OF EXPERIMENT"),
                 ("8. DATA-DRIVEN MODELS", "9. DATA-DRIVEN MODELS"), ("8.1 Response models", "9.1 Response models"), ("8.1.1 Response", "9.1.1 Response"),
                 ("8.1.2 LSTM", "9.1.2 LSTM"), ("8.2 Inverse", "9.2 Inverse"), ("8.3 Data-driven model trained", "9.3 Data-driven model trained"),
                 ("7. DATASET GENERATION", "8. DATASET GENERATION AND FFT OF THE DATASET"), ("7.1 Design", "8.1 Design"), ("7.2 Splits", "8.2 Splits"), ("7.3 Characteristics", "8.3 Characteristics"),
                 ("6. CALIBRATION OF THE MATHEMATICAL MODEL", "7. CALIBRATION OF THE MATHEMATICAL MODEL"), ("6.1 Parameters and method", "7.1 Parameters and method"),
                 ("6.2 Results", "7.2 Results"), ("6.3 Numerical response", "7.3 Numerical response"),
                 ("5. FFT ANALYSIS OF THE EXPERIMENTAL DATA", "6. FFT ANALYSIS OF THE EXPERIMENTAL DATA"), ("5.1 Frequency content", "6.1 Frequency content"),
                 ("5.2 Forcing amplitude", "6.2 Forcing amplitude"), ("5.3 Displacement response", "6.3 Displacement response")]:
    rep(old, new)

c = c.replace("(Section 10.3)", "(Section 11.3)").replace("(Section 5.3)", "(Section 6.3)").replace("(Section 5.2)", "(Section 6.2)").replace("(Section 8.3)", "(Section 9.3)")
c = c.replace("identified from the vibration tests in Chapter 6.", "identified from the vibration tests in Chapter 7.")
c = c.replace("compared with the experiment and the data-driven models in Chapter 9.", "compared with the experiment and the data-driven models in Chapter 10.")

rep('Chapter 2 reviews the relevant literature. Chapter 3 describes the experimental programme and Chapter 4 the mathematical model. Chapter 5 presents the FFT analysis of the experiments, and Chapter 6 the calibration of the model. Chapter 7 describes the dataset, Chapter 8 the data-driven models, and Chapter 9 compares the experiment, the numerical model and the data-driven models. Chapter 10 discusses the results and Chapter 11 concludes the report with future work.',
    'Chapter 2 reviews the relevant literature. Chapter 3 describes the experimental programme, Chapter 4 the mathematical model and Chapter 5 the numerical methods used to solve it. Chapter 6 presents the FFT analysis of the experiments, and Chapter 7 the calibration of the model. Chapter 8 describes the dataset and its FFT analysis, Chapter 9 the data-driven models, and Chapter 10 compares the experiment, the numerical model and the data-driven models. Chapter 11 discusses the results and Chapter 12 concludes the report with future work.')

rep('"Calibrate the unknown model parameters (wire axial rigidity, damping and friction) on the measured free vibration, and compute the numerical response x_{n}(t) for each experiment.",',
    '"Solve the model with different numerical methods (Runge–Kutta, adaptive integration with event detection, Newmark-β and central difference) and compare their accuracy and cost.",\n    "Calibrate the unknown model parameters (wire axial rigidity, damping and friction) on the measured free vibration, and compute the numerical response x_{n}(t) for each experiment.",')
rep('"Generate a dataset of free and forced responses for different masses, anchor distances and natural lengths of the wire, and different forcing amplitudes and frequencies.",',
    '"Generate a dataset of free and forced responses (virtual experiments) for different masses, anchor distances and natural lengths of the wire, and different forcing amplitudes and frequencies, and apply the FFT analysis to every run.",')

rep('p("The workflow followed in the project is shown in Fig. {fig:workflow}."),\n  fig("workflow", "report/figures/workflow_v2.png", 4.2, "Workflow of the project"),',
    'p("The complete workflow of the project is summarised on a single page in Fig. {fig:workflow}."),\n  B.pb(),\n  fig("workflow", "report/figures/workflow_page.png", 5.95, "Workflow of the project"),')

i0 = c.index('  h2("4.4 Numerical solution"),')
i1 = c.index('  // =====================================================================================\n  h1("6. FFT ANALYSIS')
c = c[:i0] + (ROOT / "report/build/ch5_numerical.js.txt").read_text(encoding="utf8") + c[i1:]

# FFT of the dataset section (end of dataset chapter, before data-driven chapter)
j = c.index('  // =====================================================================================\n  h1("9. DATA-DRIVEN MODELS")')
c = c[:j] + (ROOT / "report/build/sec_fft_dataset.js.txt").read_text(encoding="utf8") + c[j:]

# conclusions: add numerical methods and dataset FFT
rep('"A dataset of 8,000 free and forced runs was generated',
    '"Four numerical methods were compared. Free vibration and the slack regime are solved accurately by all of them, but repeated wire engagement under forcing requires a small time step (RK4, Δt = 0.1 ms) or the Newmark-β method; adaptive integration with event detection at |x| = h is the most efficient accurate method, and the explicit central difference method is unsuitable.",\n    "A dataset of 8,000 free and forced runs was generated')
rep('with forcing amplitudes of 0.3–1.2 N and frequencies of 1–10 Hz.",',
    'with forcing amplitudes of 0.3–1.2 N and frequencies of 1–10 Hz. Applying the FFT pipeline to all runs showed that, with an along-guide acceleration, the FFT-derived displacement matches the numerical displacement (median amplitude ratio 1.05 and NRMSE 0.13 when the wires engage), and that the response contains odd harmonics only, as expected for the symmetric restoring force.",')
p.write_text(c, encoding="utf8")
print("content edited")
