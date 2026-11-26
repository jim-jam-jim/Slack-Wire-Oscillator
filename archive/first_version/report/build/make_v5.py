"""content_v5.js / main_v5.js: new title and additional figures."""
import json
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
c = (HERE / "content_v4.js").read_text(encoding="utf8")
s = json.load(open(HERE / "imgsizes.json"))
for f in ["measured_signals", "spectrograms", "phase_portraits", "bifurcation", "design_maps", "ml_parity"]:
    s[f"outputs/v2/extra/{f}.png"] = Image.open(ROOT / f"outputs/v2/extra/{f}.png").size
json.dump(s, open(HERE / "imgsizes.json", "w"))


def rep(a, b):
    global c
    assert a in c, "NOT FOUND: " + a[:80]
    c = c.replace(a, b, 1)


# measured signals (Section 3.2)
rep('A and f were obtained from the FFT of the force channel (Section 5.1)."),',
    'A and f were obtained from the FFT of the force channel (Section 5.1). Typical measured signals are shown in Fig. {fig:meas}: the response consists of one-sided bursts of acceleration, down to about −2 g, each time the wires snap taut, separated by quiet intervals that lengthen as the free vibration decays; under forcing the bursts recur about once per excitation cycle."),\n  fig("meas", "outputs/v2/extra/measured_signals.png", 6.1, "Measured signals: three free-vibration tests (top) and the response and excitation of forced test T7 (bottom)"),')

# phase portraits (Section 4.3)
rep('In non-dimensional form the dynamics depend only on γ = h/b, the damping ratio and the forcing."),',
    'In non-dimensional form the dynamics depend only on γ = h/b, the damping ratio and the forcing. Fig. {fig:phase} shows the potential energy of the wires, flat inside the slack region, and phase portraits at the rig configuration: the free vibration crosses the slack region at almost constant speed and is stopped by friction outside it; forcing at 2.5 Hz produces a large, irregular orbit that repeatedly enters the taut regions; forcing at 6 Hz produces a small elliptical orbit entirely inside the slack region."),')
rep('  fig("char", "report/figures/model_characteristics.png", 6.2, "Restoring force, tangent stiffness and backbone curve for b = 15 cm and three slack half-widths"),',
    '  fig("char", "report/figures/model_characteristics.png", 6.2, "Restoring force, tangent stiffness and backbone curve for b = 15 cm and three slack half-widths"),\n  fig("phase", "outputs/v2/extra/phase_portraits.png", 5.9, "Potential energy of the wires and phase portraits at the rig configuration (slack region shaded)"),')

# spectrograms (Section 5.1)
rep('  fig("fft", "outputs/v2/experiments/fft_analysis.png", 6.3,',
    '  fig("spec", "outputs/v2/extra/spectrograms.png", 6.2, "Spectrograms of a measured free vibration and a measured forced vibration"),\n  fig("fft", "outputs/v2/experiments/fft_analysis.png", 6.3,')
rep('The forcing frequency and amplitude (force channel in kN) were taken from the FFT of the force channel (Table {tab:force})."),',
    'The forcing frequency and amplitude (force channel in kN) were taken from the FFT of the force channel (Table {tab:force}). The spectrograms (short-time FFT, Fig. {fig:spec}) show the same behaviour in time: in free vibration each burst appears as a broadband vertical stripe, and the stripes become weaker and further apart until the motion stops at about 1.2 s; in forced vibration the energy is concentrated at the forcing frequency and its harmonics throughout the record."),')

# bifurcation + design maps (Section 6.2)
rep('At the rig configuration the wires engage on nearly every cycle at 2.5 Hz, as in the experiment (Fig. {fig:dsx})."),',
    '''At the rig configuration the wires engage on nearly every cycle at 2.5 Hz, as in the experiment (Fig. {fig:dsx})."),
  p("The nonlinear character of the forced response is shown most clearly by a bifurcation diagram (Fig. {fig:bif}). The forcing frequency was stepped slowly up and then down at the rig configuration, each step continuing from the final state of the previous one, and x was sampled once per forcing period (a Poincaré section). Above about 3.6 Hz the response is periodic: one point per frequency, inside the slack region. Between about 1.4 and 3.6 Hz, where the wires engage, the points scatter widely, indicating multi-periodic or chaotic motion, and the up- and down-sweeps follow different branches, i.e. the response depends on its history (hysteresis). The range of irregular response widens as the forcing amplitude increases."),
  fig("bif", "outputs/v2/extra/bifurcation.png", 6.2, "Bifurcation diagrams of the rig configuration: Poincaré samples of x for slow up-sweeps (blue) and down-sweeps (red) of the forcing frequency"),
  p("For the design of a tuned absorber, Fig. {fig:design} maps the steady amplitude over forcing frequency and amplitude at the rig configuration, and the amplitude and engagement rate over anchor distance and slack at 2.5 Hz. The response is largest for b = 12.5 cm, where the oscillator is closest to resonance at 2.5 Hz, and the wires engage on every cycle for small b but rarely for b ≥ 15 cm with large slack, showing how geometry can be used to tune the oscillator."),
  fig("design", "outputs/v2/extra/design_maps.png", 6.3, "Design maps from the dataset: steady amplitude over forcing frequency and amplitude at the rig configuration (left), and amplitude and wire-engagement rate over anchor distance and slack at A = 0.7 N, f = 2.5 Hz, M = 75 g"),''')

# ML parity (Section 7.1)
rep('  fig("frcml", "outputs/v2/ml/frc_numerical_vs_ml.png", 6.2,',
    '  fig("parity", "outputs/v2/extra/ml_parity.png", 5.9, "MLP prediction of the steady amplitude against the numerical model for 1,200 runs at configurations not used in training, and distribution of the relative error"),\n  fig("frcml", "outputs/v2/ml/frc_numerical_vs_ml.png", 6.2,')
rep('Table {tab:feat} gives the accuracy on configurations not used in training; Fig. {fig:frcml} compares the MLP with the numerical model at the rig configuration."),',
    'Table {tab:feat} gives the accuracy on configurations not used in training. Fig. {fig:parity} compares the predicted and numerical amplitudes of all 1,200 test runs: the points lie on the 1:1 line over three orders of magnitude, with a median error of 4.3 %, the larger errors occurring at low frequencies where the response is irregular. Fig. {fig:frcml} compares the MLP with the numerical model at the rig configuration."),')

# drop the redundant FFT-FRC figure to limit length
c = c.replace(' Fig. {fig:fftfrc} shows that, at the rig configuration, the amplitude and dominant frequency from the FFT agree with the numerical model at every amplitude and frequency.', '')
i = c.index('  fig("fftfrc"'); j = c.index("\n", i) + 1
c = c[:i] + c[j:]

(HERE / "content_v5.js").write_text(c, encoding="utf8")
m = (HERE / "main_v4.js").read_text(encoding="utf8").replace('require("./content_v4")', 'require("./content_v5")')
old = 'const TITLE = "MATHEMATICAL MODELLING AND DATA-DRIVEN RESPONSE PREDICTION OF A NONLINEAR SLACK-WIRE OSCILLATOR UNDER FREE AND FORCED VIBRATION";'
assert old in m
m = m.replace(old, 'const TITLE = "NONLINEAR DYNAMICS OF A SLACK-WIRE OSCILLATOR: EXPERIMENTS, NUMERICAL MODELLING AND MACHINE-LEARNING PREDICTION";')
m = m.replace('This project combines experiments, a mathematical model solved with several numerical methods, and data-driven models to predict its response."),',
              'This project studies its nonlinear dynamics by combining experiments, a mathematical model solved with several numerical methods, and machine-learning models."),')
(HERE / "main_v5.js").write_text(m, encoding="utf8")
print("v5 written")
