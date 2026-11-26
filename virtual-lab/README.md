# Slack-wire virtual laboratory

Open `index.html` in a modern browser. No installation, internet connection or build is required. Alternatively run `python -m http.server 8765 --directory virtual-lab` from the project root and visit http://localhost:8765.

1. Set mass M, anchor distance b and natural wire length a. Inputs use grams and centimetres; calculations and CSV use SI units.
2. Choose free vibration (initial displacement/velocity) or forced vibration (sinusoidal force amplitude and frequency).
3. Adjust material, damping, friction and duration if needed, then select **Run experiment**. Each run starts with the specified initial conditions; changing a control does not change the existing run.
4. Pause, scrub or slow down the animation. Inspect displacement, velocity, acceleration, phase portrait, spectrum and energy. Export the entire 1,000 Hz record with parameter metadata to CSV.

The model is a JavaScript port of `code/v2/model.py`, using 0.1 ms RK4 steps. Defaults come from `outputs/v2/calibration/features/params.json`, with the 75 g / 15 cm / 15.26 cm experimental geometry. The top-view drawing follows `report/figures/rig_top.jpg`. Wire sag is illustrative. Results are numerical predictions, not measurements; real-rig calibration and physical validation remain necessary. Friction uses the same tanh smoothing as the Python model. No hard stops, exact static friction or wire rupture are modeled.

There is no single natural frequency in the slack configuration. Spectrum estimates use the last power-of-two samples, mean subtraction and a Hann window; free responses may have already decayed in this window. The displayed final-quarter RMS should not be interpreted automatically as steady state.

Run physics verification with `node virtual-lab/physics.test.js`.

## Report-matched forced vibration and shaker table

Forced mode now has independent initial conditions: zero relative displacement and velocity, and a 10 s duration, matching `code/v2/experiments.py`. Free mode retains its 12 cm release. The **Motion → Reproduce a report test** selector loads any of the ten measured forcing amplitude/frequency pairs and restores calibrated geometry and material values.

`report-reference.json` contains 100 displacement samples per test extracted from `outputs/v2/experiments/numerical_matched.npz`. Physics tests compare all ten trajectories at these sample times; the maximum difference was 3.590e-9 m (float32 reference precision). This verifies agreement with the report's numerical model, not agreement with measured AZ acceleration.

The equivalent shaker displacement is `y = A/[M(2πf)²] sin(2πft)`. It satisfies `−M y'' = F(t)`, so the original report response is retained as relative mass motion. The table, anchors, guide and carriage translate together; absolute mass position is `x+y`. The actuator housing stays fixed. Free vibration holds the table stationary. The equivalent stroke is not a measured shaker stroke, and actuator dynamics are not modeled. Displayed table travel above 80 mm amplitude is visually reduced and labeled; plots and CSV retain the actual calculated values.

Run `node virtual-lab/rig3d.test.js` to check finite rendered geometry and moving/stationary table behavior. Run `python virtual-lab/package_share.py` to update the standalone HTML and ZIP.


## 3D rig and string material

The offline 3D mesh view supports pointer dragging, scroll zoom, arrow-key orbit, plus/minus zoom, and perspective/top/front/reset buttons. It visualizes the one-degree-of-freedom solver; it does not add out-of-plane dynamics. Wire sag is illustrative.

Choose diameter and Young’s modulus to compute area = πd²/4, EA = E × area and per-wire axial stiffness k = EA/a. Alternatively enter measured k; E is then inferred and diameter affects stress, not stiffness. The default 2.8 mm diameter comes from the project string-law file; its effective E is inferred from calibrated EA, not an independent material measurement. Stress and strain are displayed and included in CSV exports.

Stiff materials automatically use smaller RK4 steps. Runs exceeding 3 million steps are rejected with a request to shorten duration or reduce stiffness. Output remains 1,000 Hz; frequencies above 500 Hz cannot be resolved by the sampled results. No rupture, plasticity or extra material damping is inferred from E or diameter.
