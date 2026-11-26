"""Build content_v4.js (target 44-46 pages) from content_v3.js plus material from content_v2.js."""
import json
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
v2 = (HERE / "content_v2.js").read_text(encoding="utf8")
c = (HERE / "content_v3.js").read_text(encoding="utf8")

s = json.load(open(HERE / "imgsizes.json"))
for f in ["outputs/v2/calibration/x/calibration_fit.png"]:
    s[f] = Image.open(ROOT / f).size
json.dump(s, open(HERE / "imgsizes.json", "w"))


def rep(a, b):
    global c
    assert a in c, "NOT FOUND: " + a[:80]
    c = c.replace(a, b, 1)


def block(src, start, end):
    i = src.index(start)
    j = src.index(end, i)
    return src[i:j]


# 1. full literature review from v2 (sections 2.1-2.4, renumbered references inside are fine)
lit_v2 = block(v2, '  h2("2.1 Non-smooth and slack-wire oscillators"),', '  // =====================================================================================\n  h1("3. EXPERIMENTAL PROGRAMME"),')
lit_v3 = block(c, '  p("**Non-smooth oscillators.**', '  // =====================================================================================\n  h1("3. EXPERIMENTAL PROGRAMME"),')
lit_v2 = lit_v2.replace(
    'Hybrid and physics-informed approaches (Raissi et al., 2019; Karniadakis et al., 2021) combine such models with governing equations.',
    'Hybrid and physics-informed approaches (Raissi et al., 2019; Karniadakis et al., 2021) combine such models with governing equations. For the numerical solution of structural-dynamics problems the Newmark-β method (Newmark, 1959; Chopra, 2012) and Runge–Kutta methods (Dormand and Prince, 1980) are standard; non-smooth systems benefit from detecting the instants at which the dynamics switch.')
c = c.replace(lit_v3, lit_v2, 1)

# 2. tensile: UTM photo + curves, and a tensile table
rep('  fig("tensile", "report/figures/tensile_curves.png", 4.2, "Load–extension curves of seven wire specimens"),',
    '''  fig2("tensile", ["report/figures/utm.jpg", "report/figures/tensile_curves.png"], [1.7, 4.3],
    "Tensile test of the wire", ["(a) Instron 3365 universal testing machine", "(b) Load–extension curves of seven specimens"]),
  tab("tens", "Results of the tensile test", ["Parameter", "Value"],
    [["Number of specimens", "7"], ["Diameter / cross-sectional area", "2.8 mm / 6.16 mm²"], ["Mean maximum load", "112.8 N"],
     ["Mean nominal strength", "18.32 MPa"], ["Extension at failure", "≈ 490–510 mm"], ["Behaviour", "stiff initial region, long soft region, lock-up before failure"]],
    [2.6, 3.6]),''')
rep('Seven wire specimens were tested on an Instron 3365 machine (Fig. {fig:tensile});', 'Seven wire specimens were tested on an Instron 3365 machine (Fig. {fig:tensile}, Table {tab:tens});')

# 3. full numerical-methods table
num_v2 = block(v2, '  tab("num", ', '  fig("num", ')
num_v3 = block(c, '  tab("num", ', '  fig("num", ')
c = c.replace(num_v3, num_v2, 1)

# 4. free-vibration x(t) from FFT figure (Section 5.2)
rep('The FFT method itself is verified on the dataset (Section 6.3)."),',
    'The FFT method itself is verified on the dataset (Section 6.3). Fig. {fig:fftx} shows the corresponding result for the free vibration Free_T1."),\n  fig("fftx", "outputs/v2/experiments/free_fft_x.png", 6.0, "Free vibration: displacement from FFT integration of the measured acceleration (Free_T1, top) and numerical response for the same properties (bottom)"),')

# 5. dataset: split table, backbone figure and forced example
rep('and the other 124 configurations are split 70/15/15 % into training, validation and test sets."),',
    '''and the other 124 configurations are split 70/15/15 % into training, validation and test sets (Table {tab:split})."),''')
rep('  h2("6.2 Characteristics of the dataset"),',
    '''  tab("split", "Number of runs per split", ["Split", "Configurations", "Free runs", "Forced runs"],
    [["Train", "89", "356", "5,340"], ["Validation", "16", "64", "960"], ["Test", "19", "76", "1,140"],
     ["Test (rig configuration)", "1", "4", "60"], ["**Total**", "**125**", "**500**", "**7,500**"]],
    [2.6, 1.4, 1.3, 1.3], { align: ["left", "center", "center", "center"] }),
  h2("6.2 Characteristics of the dataset"),''')
rep('  fig("frc", "outputs/v2/dataset_checks/frequency_response.png", 6.3,',
    '''  fig("bb", "outputs/v2/dataset_checks/backbone_curves.png", 6.3, "Free vibration in the dataset: frequency against release amplitude (points) and undamped backbone curves (lines) for different mass, anchor distance and slack"),
  fig("frc", "outputs/v2/dataset_checks/frequency_response.png", 6.3,''')
rep('The free-vibration frequency decreases with increasing mass and anchor distance, while the slack mainly matters at small amplitude;',
    'The free-vibration frequency (Fig. {fig:bb}, from the time between wire engagements) decreases with increasing mass and anchor distance, while the slack mainly matters at small amplitude; friction and damping lower it below the undamped backbone;')
rep('At the rig configuration the wires engage on nearly every cycle at 2.5 Hz, as in the experiment."),',
    'At the rig configuration the wires engage on nearly every cycle at 2.5 Hz, as in the experiment (Fig. {fig:dsx})."),\n  fig("dsx", "outputs/v2/dataset_checks/experimental_config_forced.png", 5.6, "Forced run at the rig configuration (A = 0.7 N, f = 2.5 Hz): force, displacement (slack region shaded) and simulated accelerometer signal"),')

# 6. FFT FRC at rig configuration
rep('which is even in x."),\n',
    'which is even in x. Fig. {fig:fftfrc} shows that, at the rig configuration, the amplitude and dominant frequency from the FFT agree with the numerical model at every amplitude and frequency."),\n  fig("fftfrc", "outputs/v2/fft_dataset/fft_frc_rig_config.png", 6.3, "Rig configuration in the dataset: steady amplitude from the numerical model (circles) and from the FFT of the acceleration (crosses), and dominant response frequency"),\n')

# 7. LSTM examples
rep('The LSTM reproduces the amplitude, frequency and settling of x(t) within 8 % in amplitude."),',
    'The LSTM reproduces the amplitude, frequency and settling of x(t) within 8 % in amplitude (Fig. {fig:lstm}); the phase drifts slowly during the irregular transient at low frequency."),\n  fig("lstm", "outputs/v2/ml/lstm_forced_examples.png", 6.0, "LSTM prediction of the displacement (red) against the numerical response (black) at the rig configuration, which was not used in training"),')

# 8. split chapter 8 into Discussion (v2 text) and Conclusions
disc_v2 = block(v2, '  h2("11.1 Behaviour of the slack-wire oscillator"),', '  // =====================================================================================\n  h1("12. CONCLUSIONS AND FUTURE WORK"),')
disc_v2 = disc_v2.replace("11.1 Behaviour", "8.1 Behaviour").replace("11.2 Numerical against", "8.2 Numerical against").replace("11.3 Limitations", "8.3 Limitations")
disc_v3 = block(c, '  h1("8. DISCUSSION, CONCLUSIONS AND FUTURE WORK"),', '  h2("8.2 Conclusions"),')
c = c.replace(disc_v3, '  h1("8. DISCUSSION"),\n' + disc_v2 + '  // =====================================================================================\n  h1("9. CONCLUSIONS AND FUTURE WORK"),\n', 1)
rep('  h2("8.2 Conclusions"),', '  h2("9.1 Conclusions"),')
rep('  h2("8.3 Future work"),', '  h2("9.2 Future work"),')
rep('Chapter 7 the data-driven models and the comparison, and Chapter 8 gives the discussion, conclusions and future work.',
    'Chapter 7 the data-driven models and the comparison, Chapter 8 discusses the results, and Chapter 9 gives the conclusions and future work.')

# 9. appendices: code table, dataset table, along-guide hypothesis calibration
app_old = block(c, 'const appendices = [', '\nmodule.exports')
app_new = '''const appendices = [
  { k: "h1", t: "APPENDIX A. CODE AND DATASET" },
  p("All code is written in Python 3.13 and can be re-run in the order of Table {tab:code}. The contents of the dataset are listed in Table {tab:chan}."),
  tab("code", "Code files and outputs", ["File (code/v2)", "Purpose", "Main output"],
    [["model.py", "Mathematical model, RK4 solver, backbone curve", "–"], ["numerical_methods.py", "Comparison of RK4, RK45 + events, Newmark-β, central difference", "outputs/v2/numerical_methods/"],
     ["calibrate.py, calibrate_features.py", "Calibration of EA, c, μ on free vibration", "outputs/v2/calibration/"],
     ["experiments.py", "FFT of the tests, x(t) by FFT, matched numerical runs", "outputs/v2/experiments/"], ["generate.py, verify.py", "Dataset generation and checks", "dataset/, outputs/v2/dataset_checks/"],
     ["fft_dataset.py", "FFT pipeline on all dataset runs", "outputs/v2/fft_dataset/"], ["ml_forward.py", "Response models (MLP, gradient boosting, LSTM)", "outputs/v2/ml/"],
     ["ml_inverse.py", "Inverse CNN ensemble, LSTM on experimental records", "outputs/v2/ml/"], ["compare.py", "Experiment vs numerical vs data-driven", "outputs/v2/comparison/"]],
    [2.2, 2.9, 2.0]),
  tab("chan", "Contents of the dataset", ["File", "Contents"],
    [["configurations.csv", "125 configurations (M, b, h, a) and their split"], ["metadata_free.csv, metadata_forced.csv", "One row per run: parameters, split and summary features"],
     ["free.npz", "500 runs × 3 s at 1 kHz: x, ẋ, ẍ, wire tension, simulated accelerometer signal"],
     ["forced.npz", "7,500 runs × 10 s at 500 Hz: x, ẋ, ẍ, force, wire tension, simulated accelerometer signal"],
     ["dataset_info.json, README.md", "Model, calibrated parameters, levels and channel descriptions"]],
    [2.4, 4.4]),
  { k: "h1", t: "APPENDIX B. CALIBRATION WITH AN ALONG-GUIDE SENSOR AXIS" },
  p("Before adopting the tension-driven sensor model of Section 5.3, the model was also calibrated assuming that the accelerometer measures the acceleration along the guide. The best fit (Fig. {fig:calx}) reproduces at most the first burst and then leaves the mass trapped in the slack region; its mean validation NMSE was 0.54, against 0.51 for the tension-driven model with the same fitting procedure, and the one-sided bursts of the measurement cannot be reproduced by an along-guide acceleration, which changes sign every half cycle. This, together with the small FFT-derived displacement and the strong second harmonic, is the basis for the sensor interpretation used in this report."),
  fig("calx", "outputs/v2/calibration/x/calibration_fit.png", 5.0, "Calibration assuming an along-guide sensor axis: measured (black) and model (red)"),
];
'''
c = c.replace(app_old, app_new, 1)
(HERE / "content_v4.js").write_text(c, encoding="utf8")
m = (HERE / "main_v3.js").read_text(encoding="utf8").replace('require("./content_v3")', 'require("./content_v4")')
(HERE / "main_v4.js").write_text(m, encoding="utf8")
print("content_v4.js written")
