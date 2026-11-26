"""Shared data preparation for the ML models."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
DATA = ROOT / "synthetic_data"
OUT = ROOT / "outputs" / "ml"
OUT.mkdir(parents=True, exist_ok=True)
FS = 1000

_b20, _a20 = butter(2, 20 / (FS / 2))
_b12, _a12 = butter(2, 12 / (FS / 2))


def load_family(name):
    meta = pd.read_csv(DATA / "metadata.csv")
    m = meta[meta.family == name].reset_index(drop=True)
    d = np.load(DATA / f"{name}.npz")
    return m, d


def nrmse(y, yhat, axis=-1):
    return np.sqrt(np.mean((y - yhat) ** 2, axis=axis)) / (np.std(y, axis=axis) + 1e-12)


# ------------------------------------------------------------ free-decay features
WIN = 1200       # samples kept after alignment (1.2 s)
PRE = 50         # samples kept before the first burst
DEC = 5          # decimation -> 200 Hz, 240 samples per channel


def free_decay_channels(AZ):
    """AZ (n, T) logger signal [g] -> (n, 2, WIN/DEC): rectified envelope + low-passed signal.

    Aligned at the first burst so real records (unknown release time) and
    synthetic ones (release at t = 0) are treated the same way.
    """
    AZ = np.atleast_2d(AZ).astype(float)
    y = AZ - np.median(AZ[:, -200:], axis=1, keepdims=True)
    env = filtfilt(_b20, _a20, np.abs(y), axis=1)
    lps = filtfilt(_b12, _a12, y, axis=1)
    out = np.zeros((len(y), 2, WIN))
    for i in range(len(y)):
        thr = max(0.02, 0.2 * env[i].max())
        on = int(np.argmax(env[i] > thr))
        s = max(0, on - PRE)
        seg_e, seg_l = env[i, s:s + WIN], lps[i, s:s + WIN]
        out[i, 0, :len(seg_e)] = seg_e
        out[i, 1, :len(seg_l)] = seg_l
    return out[:, :, ::DEC]
