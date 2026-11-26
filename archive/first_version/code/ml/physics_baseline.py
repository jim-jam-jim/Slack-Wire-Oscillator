"""Physics-only forward prediction for every forced synthetic run.

Uses what a user would actually know: the measured force, the slack and stiffness
setting (slack_factor, k_factor), and the NOMINAL calibrated mass, damping and
friction. The true per-run M, c, c_s, Fc, slack mismatch and string scatter are
unknown to it, so its error is the 'model-form + parameter' error that the ML
residual has to learn. Saved at 100 Hz to outputs/ml/phys_<family>.npz.
"""
import json
import sys

import numpy as np

from common import ROOT, OUT, load_family
from slack_model import RigParams, simulate
from generate_dataset import TableForce

FAMILIES = ["sine", "random", "sweep_up", "sweep_down"]
sel = json.loads((ROOT / "outputs" / "calibration" / "selected.json").read_text())
sh = sel["shared"]


def run(fam):
    m, d = load_family(fam)
    n = len(m)
    P = RigParams().as_arrays(n)
    for k in ("d1", "d2", "Fc", "c", "c_s", "gauge_mm"):
        P[k] = np.full(n, sh[k])
    P["h1"] = sh["h1"] * m.slack_factor.values
    P["h2"] = sh["h2"] * m.slack_factor.values
    P["k_scale1"] = P["k_scale2"] = m.k_factor.values.astype(float)
    F = d["Force"].astype(float)
    T = (F.shape[1] - 1) / 1000.0
    out = simulate(P, TableForce(F), np.zeros(n), np.zeros(n), T - 0.002, fs=1000.0, dt=2e-4)
    xp = np.zeros_like(F)
    xp[:, : out["x"].shape[1]] = out["x"]
    np.savez_compressed(OUT / f"phys_{fam}.npz", x_phys=xp[:, ::10].astype(np.float32))
    print(fam, "done", flush=True)


if __name__ == "__main__":
    for fam in (sys.argv[1:] or FAMILIES):
        run(fam)
