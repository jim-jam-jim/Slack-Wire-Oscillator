"""Generate the synthetic slack-string dataset from the calibrated simulator.

Families (each run = one record, like one rig test):
  free      : release from x0, no forcing (2 s)               -> period vs amplitude, ID of k, h
  sine      : constant-frequency sine dwell (10 s)           -> frequency-response curve (FRC)
  sweep_up / sweep_down : stepped sine, 1->14 Hz / 14->1 Hz  -> jumps & hysteresis
  random    : band-limited Gaussian force 0.5-20 Hz          -> best ML training data
  replay    : the 10 measured rig Force records replayed     -> synthetic twins of the real tests
  degrade   : slow-time sequences, slack grows / stiffness drops over service life,
              one free decay per checkpoint                  -> digital-twin tracking, GP forecasting

Every run stores BOTH the logger-like measured channels (AZ [g], Force [N]) and
the clean physics truth (x, v, a, T1, T2, taut flags) so ML models can be
trained on realistic inputs and scored against true labels.

Usage:  python generate_dataset.py            (default sizes)
        python generate_dataset.py --small    (quick test)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from io_utils import load_all
from slack_model import RigParams, simulate, sensed_axis, ac_couple, SensorParams, apply_sensor
from string_law import specimen_variants

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "synthetic_data"
FS = 1000.0
DT = 2e-4
SLACK_LEVELS = np.array([0.5, 0.75, 1.0, 1.25, 1.5])   # x nominal slack
TEST_SLACK_LEVEL = 1.25                                  # held out entirely -> "unseen slack" test


def load_calibration():
    best = json.loads((ROOT / "outputs" / "calibration" / "selected.json").read_text())
    return best


# ------------------------------------------------------------------ sampling
def sample_params(n, cal, rng, slack_fac=None, k_fac=None, family=""):
    sh = cal["shared"]
    P = RigParams().as_arrays(n)
    if slack_fac is None:
        slack_fac = rng.choice(SLACK_LEVELS, n) * rng.uniform(0.95, 1.05, n)
    if k_fac is None:
        k_fac = rng.uniform(0.8, 1.2, n)           # stiffness relative to calibrated string
    asym = rng.uniform(0.85, 1.15, n)              # side-to-side slack mismatch
    P["h1"] = sh["h1"] * slack_fac * asym
    P["h2"] = sh["h2"] * slack_fac / asym
    P["d1"] = sh["d1"] + rng.normal(0, 0.003, n)
    P["d2"] = sh["d2"] + rng.normal(0, 0.003, n)
    P["gauge_mm"] = np.full(n, sh["gauge_mm"])
    s1, c1 = specimen_variants(n, rng, shift_sd_mm=0.3, scale_sd=0.04)
    s2, c2 = specimen_variants(n, rng, shift_sd_mm=0.3, scale_sd=0.04)
    P["k_scale1"], P["k_scale2"] = k_fac * c1, k_fac * c2
    P["shift1_mm"], P["shift2_mm"] = s1, s2
    P["M"] = P["M"] * rng.uniform(0.85, 1.3, n)
    P["c"] = sh["c"] * rng.uniform(0.7, 1.3, n)
    P["c_s"] = sh["c_s"] * rng.uniform(0.7, 1.3, n)
    P["Fc"] = sh["Fc"] * rng.uniform(0.7, 1.3, n)
    meta = pd.DataFrame({"family": family, "slack_factor": slack_fac, "k_factor": k_fac})
    return P, meta


# ------------------------------------------------------------------ forcing
class TableForce:
    """Force defined on the 1 kHz grid, linearly interpolated for the integrator."""

    def __init__(self, F):
        self.F = F
        self.N = F.shape[1]

    def __call__(self, t):
        u = t * FS
        i = min(int(u), self.N - 2)
        w = u - i
        return (1 - w) * self.F[:, i] + w * self.F[:, i + 1]


def sine_force(n, T, amp, freq, rng):
    t = np.arange(int(T * FS) + 1) / FS
    ph = rng.uniform(0, 2 * np.pi, n)
    ramp = np.clip(t / 0.5, 0, 1)                 # 0.5 s soft start
    return amp[:, None] * ramp * np.sin(2 * np.pi * freq[:, None] * t + ph[:, None])


def stepped_sweep(n, T, amp, f_lo, f_hi, up=True):
    t = np.arange(int(T * FS) + 1) / FS
    freqs = np.arange(f_lo, f_hi + 1e-9, 0.5)
    if not up:
        freqs = freqs[::-1]
    dwell = T / len(freqs)
    idx = np.minimum((t / dwell).astype(int), len(freqs) - 1)
    f_t = freqs[idx]
    phase = 2 * np.pi * np.cumsum(f_t) / FS      # continuous phase across steps
    ramp = np.clip(t / 0.5, 0, 1)
    return amp[:, None] * ramp * np.sin(phase)[None, :], np.tile(f_t, (n, 1))


def random_force(n, T, rms, rng, f_lo=0.5, f_hi=20.0):
    N = int(T * FS) + 1
    X = rng.normal(size=(n, N))
    Xf = np.fft.rfft(X, axis=1)
    f = np.fft.rfftfreq(N, 1 / FS)
    Xf[:, (f < f_lo) | (f > f_hi)] = 0
    x = np.fft.irfft(Xf, n=N, axis=1)
    x /= x.std(axis=1, keepdims=True)
    return rms[:, None] * x


def rig_force_templates():
    _, forced = load_all()
    temps = {}
    for k, d in forced.items():
        F = np.nan_to_num(d["Force"]) - np.nanmean(d["Force"])
        temps[k] = F / (F.std() + 1e-12)
    return temps


# ------------------------------------------------------------------ run + save
def run_family(name, P, meta, force, x0, T, cal, rng, sensor_kw=None, extra=None):
    n = len(x0)
    sh = cal["shared"]
    out = simulate(P, force, x0, np.zeros(n), T, fs=FS, dt=DT)
    S = SensorParams(**(sensor_kw or {}))
    raw = sensed_axis(out, P, sh["axis"], sh.get("gamma", 1.0))
    # per-run sensor noise level varies
    az_list, fm_list = [], []
    for i in range(n):
        S.noise_g = rng.uniform(0.001, 0.006)
        S.chatter_thresh_g = sh["thr"]
        S.chatter_prob = 0.35
        S.chatter_gain = sh["m"] / S.chatter_prob   # mean amplification = m (calibrated)
        az, fm = apply_sensor(raw[i:i + 1], out["f"][i:i + 1], S, rng)
        az_list.append(az[0])
        fm_list.append(fm[0])
    AZ = ac_couple(np.array(az_list), FS, sh["fc_hp_hz"])
    data = {
        "t": out["t"].astype(np.float32),
        "AZ": AZ.astype(np.float32),                 # logger-like signal [g]
        "Force": np.array(fm_list, np.float32),      # measured force [N]
        "x": out["x"].astype(np.float32),            # truth: displacement [m]
        "v": out["v"].astype(np.float32),            # truth: velocity [m/s]
        "a": out["a"].astype(np.float32),            # truth: along-guide acceleration [m/s^2]
        "f": out["f"].astype(np.float32),            # truth: applied force [N]
        "T1": out["T1"].astype(np.float32),          # truth: string tensions [N]
        "T2": out["T2"].astype(np.float32),
        "taut1": out["taut1"], "taut2": out["taut2"],
    }
    if extra:
        data.update(extra)
    meta = meta.copy()
    for k in ("M", "h1", "h2", "d1", "d2", "k_scale1", "k_scale2", "shift1_mm", "shift2_mm", "c", "c_s", "Fc"):
        meta[k] = P[k]
    meta["x0_m"] = x0
    meta["peak_abs_x_m"] = np.abs(out["x"]).max(1)
    meta["max_tension_N"] = np.maximum(out["T1"], out["T2"]).max(1)
    meta["frac_time_taut"] = (out["taut1"] | out["taut2"]).mean(1)
    return data, meta


def assign_split(meta, rng):
    lvl = meta["slack_factor"].values
    held = np.abs(lvl - TEST_SLACK_LEVEL) < 0.07
    r = rng.random(len(meta))
    split = np.where(held, "test_unseen_slack", np.where(r < 0.12, "test", np.where(r < 0.24, "val", "train")))
    return split


def save(name, data, meta):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", **data)
    return meta


def export_rig_format_examples(name, data, meta, k=3):
    """A few runs in the rig's own 2-column format (AZ[, Force]) as CSV, for eyeballing."""
    d = OUT / "rig_format_examples"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(min(k, len(meta))):
        cols = {"AZ": data["AZ"][i]}
        if name != "free" and name != "degrade":
            cols["Force"] = data["Force"][i]
        pd.DataFrame(cols).to_csv(d / f"{meta['run_id'].iloc[i]}.csv", index=False, float_format="%.6f")


def main(small=False, seed=42):
    rng = np.random.default_rng(seed)
    cal = load_calibration()
    sh = cal["shared"]
    force_scale = cal.get("force_scale_N_per_unit", 1.0)
    h_nom = 0.5 * (sh["h1"] + sh["h2"])
    sz = dict(free=60, sine=60, sweep=12, random=40, deg_seq=4, deg_pts=10) if small else \
        dict(free=500, sine=500, sweep=100, random=300, deg_seq=25, deg_pts=30)
    metas = []
    amp_lo, amp_hi = cal.get("force_amp_range_N", [0.1, 1.5])
    amp_hi = min(amp_hi, 3.0)   # keep stroke within the guide rod (~ +/-0.25 m)

    def label(meta, name):
        meta.insert(0, "run_id", [f"{name}_{i:05d}" for i in range(len(meta))])
        return meta

    # ---- free decays
    n = sz["free"]
    P, meta = sample_params(n, cal, rng, family="free")
    x0 = rng.choice([-1, 1], n) * np.maximum(rng.uniform(0.07, 0.16, n), P["h1"] + 0.02)  # calibrated release range
    data, meta = run_family("free", P, meta, lambda t: np.zeros(n), x0, 2.0, cal, rng)
    meta = label(meta, "free"); meta["test_type"] = "free_decay"
    metas.append(save("free", data, meta)); export_rig_format_examples("free", data, meta)
    print("free done")

    # ---- sine dwells (FRC)
    n = sz["sine"]
    P, meta = sample_params(n, cal, rng, family="sine")
    freq = rng.uniform(1.0, 14.0, n)
    amp = rng.uniform(amp_lo, amp_hi, n)
    F = sine_force(n, 10.0, amp, freq, rng)
    data, meta = run_family("sine", P, meta, TableForce(F), np.zeros(n), 10.0, cal, rng)
    meta["force_freq_hz"], meta["force_amp_N"] = freq, amp
    ss = data["x"][:, 5000:]                        # steady state = last 5 s
    meta["ss_disp_amp_m"] = 0.5 * (ss.max(1) - ss.min(1))
    meta["ss_acc_rms_ms2"] = data["a"][:, 5000:].std(1)
    meta = label(meta, "sine"); meta["test_type"] = "sine_dwell"
    metas.append(save("sine", data, meta)); export_rig_format_examples("sine", data, meta)
    print("sine done")

    # ---- stepped sweeps up / down (same params for each pair -> hysteresis)
    n = sz["sweep"]
    P, meta = sample_params(n, cal, rng, family="sweep")
    amp = rng.uniform(amp_lo, amp_hi, n)
    for up in (True, False):
        nm = "sweep_up" if up else "sweep_down"
        F, f_t = stepped_sweep(n, 30.0, amp, 1.0, 14.0, up)
        data, m2 = run_family(nm, P, meta.assign(family=nm), TableForce(F), np.zeros(n), 30.0, cal, rng,
                              extra={"inst_freq_hz": f_t.astype(np.float32)})
        m2["force_amp_N"] = amp
        m2 = label(m2, nm); m2["test_type"] = nm
        m2["pair_id"] = np.arange(n)
        metas.append(save(nm, data, m2)); export_rig_format_examples(nm, data, m2, k=1)
    print("sweeps done")

    # ---- band-limited random
    n = sz["random"]
    P, meta = sample_params(n, cal, rng, family="random")
    rms = rng.uniform(amp_lo, amp_hi, n) / np.sqrt(2)
    F = random_force(n, 10.0, rms, rng)
    data, meta = run_family("random", P, meta, TableForce(F), np.zeros(n), 10.0, cal, rng)
    meta["force_rms_N"] = rms
    meta = label(meta, "random"); meta["test_type"] = "random"
    metas.append(save("random", data, meta)); export_rig_format_examples("random", data, meta)
    print("random done")

    # ---- replay of the measured rig force records (nominal rig, several slack levels)
    temps = rig_force_templates()
    names = list(temps)
    reps = len(SLACK_LEVELS)
    n = len(names) * reps
    slack = np.repeat(SLACK_LEVELS, len(names))
    P, meta = sample_params(n, cal, rng, slack_fac=slack, k_fac=np.ones(n), family="replay")
    F = np.stack([temps[names[i % len(names)]] for i in range(n)])
    F = F * cal.get("force_std_N", 0.5)
    T = (F.shape[1] - 1) / FS
    data, meta = run_family("replay", P, meta, TableForce(F), np.zeros(n), T, cal, rng)
    meta["source_record"] = [names[i % len(names)] for i in range(n)]
    meta = label(meta, "replay"); meta["test_type"] = "rig_force_replay"
    metas.append(save("replay", data, meta)); export_rig_format_examples("replay", data, meta)
    print("replay done")

    # ---- slow-time degradation sequences (digital twin)
    S, K = sz["deg_seq"], sz["deg_pts"]
    tau = np.tile(np.linspace(0, 1, K), S)                       # normalised service time
    seq = np.repeat(np.arange(S), K)
    case = np.repeat(rng.choice(["A_stiffness", "B_slack", "C_both"], S), K)
    rate_h = np.repeat(rng.uniform(0.3, 0.9, S), K)              # slack growth over life
    rate_k = np.repeat(rng.uniform(0.15, 0.45, S), K)            # stiffness loss over life
    shape = np.repeat(rng.uniform(1.0, 2.0, S), K)               # nonlinear trend exponent
    slack_fac = 1 + np.where(case != "A_stiffness", rate_h * tau ** shape, 0)
    k_fac = 1 - np.where(case != "B_slack", rate_k * tau ** shape, 0)
    # step events: re-tensioning in some sequences at mid-life
    retension = np.repeat(rng.random(S) < 0.3, K) & (tau > 0.6)
    slack_fac = np.where(retension, 1 + 0.3 * (slack_fac - 1), slack_fac)
    n = S * K
    P, meta = sample_params(n, cal, rng, slack_fac=slack_fac, k_fac=k_fac, family="degrade")
    # keep M / damping fixed within a sequence
    for k in ("M", "c", "c_s", "Fc"):
        base = P[k].reshape(S, K)[:, :1]
        P[k] = np.repeat(base, K, axis=1).ravel()
    x0 = np.full(n, 0.12)   # same release at every checkpoint, so changes come from k and h only
    data, meta = run_family("degrade", P, meta, lambda t: np.zeros(n), x0, 2.0, cal, rng)
    meta["sequence_id"], meta["service_time"], meta["case"], meta["retensioned"] = seq, tau, case, retension
    meta = label(meta, "degrade"); meta["test_type"] = "free_decay_slow_time"
    metas.append(save("degrade", data, meta)); export_rig_format_examples("degrade", data, meta)
    print("degrade done")

    allm = pd.concat(metas, ignore_index=True)
    allm["split"] = assign_split(allm, rng)
    # degradation sequences: split by whole sequence
    dm = allm["family"] == "degrade"
    seq_split = {s: ("test" if s % 5 == 0 else "val" if s % 5 == 1 else "train") for s in range(S)}
    allm.loc[dm, "split"] = allm.loc[dm, "sequence_id"].map(seq_split)
    # sweeps: keep up/down pairs together (same split as the 'up' member)
    up = allm[allm["family"] == "sweep_up"].set_index("pair_id")["split"]
    dn = allm["family"] == "sweep_down"
    allm.loc[dn, "split"] = allm.loc[dn, "pair_id"].map(up).values
    allm.to_csv(OUT / "metadata.csv", index=False)
    (OUT / "dataset_info.json").write_text(json.dumps({
        "fs_hz": FS, "integrator_dt_s": DT, "calibration": cal, "sizes": sz,
        "slack_levels_x_nominal": SLACK_LEVELS.tolist(), "nominal_slack_m": h_nom,
        "held_out_slack_level": TEST_SLACK_LEVEL,
        "channels": {"AZ": "logger-like acceleration [g] (AC coupled, noise, chatter, quantised)",
                     "Force": "measured applied force [N] (+2% noise)",
                     "x,v,a": "true displacement [m], velocity [m/s], along-guide acceleration [m/s^2]",
                     "f": "true applied force [N]", "T1,T2": "true string tensions [N]",
                     "taut1,taut2": "string taut flags"},
    }, indent=1, default=float))
    print(allm.groupby(["family", "split"]).size())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.small, a.seed)
