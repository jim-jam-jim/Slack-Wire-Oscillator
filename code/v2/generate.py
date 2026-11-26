"""Generate the free- and forced-vibration dataset with the calibrated PDF model.

Grid (centred on the experimental rig: M = 75 g, b = 15 cm, natural length 15.26 cm):
  M  : 50, 75, 100, 125, 150 g
  b  : 10, 12.5, 15, 17.5, 20 cm
  h  : 1.0, 2.0, 2.8, 4.0, 5.0 cm  -> natural length a = sqrt(b^2 + h^2)
  Wire: same string for all configurations, EA fixed (calibrated), so k = EA / a.
  c, mu: calibrated values.
Free vibration : release from |x0| = 8, 10, 12, 14 cm (at least h + 3 cm, alternating sign), 3 s at 1 kHz.
Forced         : F(t) = A sin(2 pi f t), A = {0.3, 0.5, 0.7, 0.9, 1.2} N,
                 f = {1, 1.5, 2, 2.5, 2.9, 3.5, 4, 5, 6, 7, 8.5, 10} Hz, 10 s stored at 500 Hz.
Each run stores displacement x, velocity v, along-guide acceleration acc, force F,
wire tension T and a logger-like AZ signal (calibrated sensor model), plus a metadata row.
Splits are by configuration (M, b, h): the experimental configuration is held out
entirely ('test_experimental'); the rest is split 70/15/15 at random.

Usage: python generate.py [--small]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from model import simulate, slack_from, M_EXP, B_EXP, A_EXP, H_EXP, G   # noqa: E402
from slack_model import ac_couple                                        # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "dataset"
CAL = json.loads((ROOT / "outputs" / "v2" / "calibration" / "features" / "params.json").read_text())["params"]

M_LV = np.array([0.050, 0.075, 0.100, 0.125, 0.150])
B_LV = np.array([0.100, 0.125, 0.150, 0.175, 0.200])
H_LV = np.array([0.010, 0.020, 0.028, 0.040, 0.050])
X0_ABS = np.array([0.08, 0.10, 0.12, 0.14])   # release distances (experiment: ~0.11-0.135 m)
A_LV = np.array([0.3, 0.5, 0.7, 0.9, 1.2])
F_LV = np.array([1.0, 1.5, 2.0, 2.5, 2.9, 3.5, 4.0, 5.0, 6.0, 7.0, 8.5, 10.0])
ROD_HALF = 0.25   # m, usable half-length of the guide rod (stroke limit flag)


def configs():
    rows = []
    for M in M_LV:
        for b in B_LV:
            for h in H_LV:
                rows.append(dict(M=M, b=b, h=h, a=float(np.sqrt(b ** 2 + h ** 2))))
    df = pd.DataFrame(rows)
    df["config_id"] = np.arange(len(df))
    df["is_experimental"] = (np.isclose(df.M, M_EXP) & np.isclose(df.b, B_EXP) & np.isclose(df.a, A_EXP, atol=2e-4))
    rng = np.random.default_rng(7)
    r = rng.random(len(df))
    df["split"] = np.where(df.is_experimental, "test_experimental", np.where(r < 0.70, "train", np.where(r < 0.85, "val", "test")))
    return df


def params(df):
    n = len(df)
    return dict(M=df.M.values, a=df.a.values, b=df.b.values, EA=np.full(n, CAL["EA_N"]),
                c=np.full(n, CAL["c"]), mu=np.full(n, CAL["mu"]))


def sensor(out, P, fs, rng):
    """Logger-like AZ [g] from the calibrated sensor model (tension-driven, AC coupled)."""
    s = -CAL["gamma"] * 2 * out["T"].astype(float) / (P["M"][:, None] * G)
    snap = np.abs(s) > CAL["thr"]
    spikes = (rng.random(s.shape) < 0.35) * rng.exponential(CAL["m"] / 0.35, s.shape)
    az = s + snap * spikes * s + rng.normal(0, 0.002, s.shape)
    az = np.round(az / 0.000329) * 0.000329
    # the mass is held before release: prepend 2 s of the initial (held) value so the
    # AC-coupling filter starts settled, then drop the padding
    pad = int(2 * fs)
    az = np.concatenate([np.repeat(az[:, :1], pad, axis=1), az], axis=1)
    return ac_couple(az, fs, CAL["fc_hz"])[:, pad:].astype(np.float32)


def dominant_freq(y, fs):
    y = y - y.mean()
    w = np.hanning(len(y))
    X = np.abs(np.fft.rfft(y * w))
    f = np.fft.rfftfreq(len(y), 1 / fs)
    X[f < 0.3] = 0
    return float(f[np.argmax(X)])


def run_free(cf, rng, dt=2.5e-4, fs=1000.0, T=3.0):
    rep = cf.loc[cf.index.repeat(len(X0_ABS))].reset_index(drop=True)
    rep["x0_m"] = np.maximum(np.tile(X0_ABS, len(cf)), rep.h.values + 0.03)
    rep["x0_m"] *= np.where(np.arange(len(rep)) % 2 == 0, 1, -1)
    P = params(rep)
    out = simulate(P, lambda t: np.zeros(len(rep)), rep.x0_m.values, np.zeros(len(rep)), T, fs=fs, dt=dt)
    AZ = sensor(out, P, fs, rng)
    rep["k_N_per_m"] = CAL["EA_N"] / rep.a
    rep["peak_abs_x_m"] = np.abs(out["x"]).max(1)
    rep["n_engagements"] = (np.diff(out["taut"].astype(int), axis=1) == 1).sum(1)
    # oscillation frequency from the time between successive wire engagements (two per cycle)
    fq = []
    for tt in out["taut"]:
        on = np.where(np.diff(tt.astype(int)) == 1)[0]
        fq.append(float(1 / (2 * np.mean(np.diff(on)) / fs)) if len(on) >= 2 else np.nan)
    rep["freq_from_engagements_hz"] = fq
    rep["final_x_m"] = out["x"][:, -1]
    data = dict(t=out["t"], x=out["x"], v=out["v"], acc=out["acc"], T=out["T"], AZ=AZ)
    return rep, data


def run_forced(cf, rng, dt=2.5e-4, fs=500.0, T=10.0, chunk=1500):
    rep = cf.loc[cf.index.repeat(len(A_LV) * len(F_LV))].reset_index(drop=True)
    rep["A_N"] = np.tile(np.repeat(A_LV, len(F_LV)), len(cf))
    rep["f_hz"] = np.tile(F_LV, len(A_LV) * len(cf))
    rep["k_N_per_m"] = CAL["EA_N"] / rep.a
    store = {k: [] for k in ("x", "v", "acc", "F", "T", "AZ")}
    feats = {k: [] for k in ("peak_abs_x_m", "ss_amp_x_m", "ss_rms_acc", "dominant_freq_x_hz", "engagements_per_s")}
    t_out = None
    for s in range(0, len(rep), chunk):
        sub = rep.iloc[s:s + chunk]
        P = params(sub)
        A, f = sub.A_N.values, sub.f_hz.values
        out = simulate(P, lambda t: A * np.sin(2 * np.pi * f * t), np.zeros(len(sub)), np.zeros(len(sub)), T, fs=fs, dt=dt)
        out["AZ"] = sensor(out, P, fs, rng)
        for k in store:
            store[k].append(out[k])
        half = out["x"].shape[1] // 2
        xs = out["x"][:, half:]
        feats["peak_abs_x_m"] += np.abs(out["x"]).max(1).tolist()
        feats["ss_amp_x_m"] += (0.5 * (xs.max(1) - xs.min(1))).tolist()
        feats["ss_rms_acc"] += out["acc"][:, half:].std(1).tolist()
        feats["dominant_freq_x_hz"] += [dominant_freq(x, fs) for x in xs]
        feats["engagements_per_s"] += ((np.diff(out["taut"][:, half:].astype(int), axis=1) == 1).sum(1) / (T / 2)).tolist()
        t_out = out["t"]
        print(f"  forced {min(s + chunk, len(rep))}/{len(rep)}", flush=True)
    for k, v in feats.items():
        rep[k] = v
    rep["exceeds_rod"] = rep.peak_abs_x_m > ROD_HALF
    data = {k: np.concatenate(v) for k, v in store.items()}
    data["t"] = t_out
    return rep, data


def main(small=False):
    global M_LV, B_LV, H_LV, F_LV
    if small:
        M_LV, B_LV, H_LV, F_LV = M_LV[[1, 3]], B_LV[[2, 4]], H_LV[[2, 4]], F_LV[[3, 4, 10]]
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    cf = configs()
    print(f"{len(cf)} configurations")
    fr, fd = run_free(cf, rng)
    fr.insert(0, "run_id", [f"free_{i:05d}" for i in range(len(fr))]); fr.insert(1, "type", "free")
    np.savez_compressed(OUT / "free.npz", **fd)
    print("free done:", len(fr))
    Fr, Fd = run_forced(cf, rng)
    Fr.insert(0, "run_id", [f"forced_{i:05d}" for i in range(len(Fr))]); Fr.insert(1, "type", "forced")
    np.savez_compressed(OUT / "forced.npz", **Fd)
    print("forced done:", len(Fr))
    cf.to_csv(OUT / "configurations.csv", index=False)
    fr.to_csv(OUT / "metadata_free.csv", index=False)
    Fr.to_csv(OUT / "metadata_forced.csv", index=False)
    info = {"model": "M x'' + c x' + mu M g sgn(x') + Fs(x) = F(t), Fs = 2 k x (1 - a/sqrt(b^2+x^2)) H(|x|-h), k = EA/a",
            "calibrated": CAL, "levels": {"M_kg": M_LV.tolist(), "b_m": B_LV.tolist(), "h_m": H_LV.tolist(),
            "free_release_m": X0_ABS.tolist(), "forced_A_N": A_LV.tolist(), "forced_f_hz": F_LV.tolist()},
            "sampling": {"free_hz": 1000, "forced_hz": 500}, "durations_s": {"free": 3, "forced": 10},
            "channels": {"x": "displacement [m]", "v": "velocity [m/s]", "acc": "along-guide acceleration [m/s^2]",
                         "F": "applied force [N] (forced only)", "T": "tension in each wire [N]",
                         "AZ": "logger-like accelerometer signal [g] from the calibrated sensor model"},
            "splits": "by configuration; experimental configuration (75 g, b = 15 cm, a = 15.26 cm) held out as test_experimental"}
    (OUT / "dataset_info.json").write_text(json.dumps(info, indent=1))
    print(cf.split.value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--small", action="store_true")
    main(ap.parse_args().small)
