"""Slack-wire oscillator, horizontal guide (model of 'Slack_Wire_Oscillator_Mathematical_Model.pdf').

    Free  :  M x'' + c x' + mu M g sgn(x') + Fs(x) = 0
    Forced:  M x'' + c x' + mu M g sgn(x') + Fs(x) = F(t),   F(t) = A sin(2 pi f t)

    Fs(x) = 2 k x (1 - a / sqrt(b^2 + x^2)) H(|x| - h),   k = EA / a,   a^2 = b^2 + h^2
    Each wire tension T = k * delta,  delta = max(sqrt(b^2 + x^2) - a, 0)

sgn() is smoothed as tanh(x'/v_eps). Vectorised fixed-step RK4 over a batch of runs.
"""
import numpy as np

G = 9.81
# Experimental configuration (user's rig)
M_EXP = 0.075      # kg  (49 g block + 26 g accelerometer)
B_EXP = 0.150      # m   anchor-guide distance
A_EXP = 0.1526     # m   natural length of each wire
H_EXP = float(np.sqrt(A_EXP ** 2 - B_EXP ** 2))   # 0.0281 m slack half-width


def slack_from(a, b):
    return np.sqrt(np.maximum(a ** 2 - b ** 2, 0.0))


def restoring(x, k, a, b):
    """Fs(x) and wire tension T for each run (arrays broadcast)."""
    L = np.sqrt(b ** 2 + x ** 2)
    delta = np.maximum(L - a, 0.0)
    T = k * delta
    return 2.0 * T * x / L, T


def simulate(P, force_fn, x0, v0, T_end, fs=1000.0, dt=1e-4, keep_every=None):
    """P: dict of arrays (n,) with M, EA, a, b, c, mu. force_fn(t)->(n,) [N].
    Returns t, x, v, acc (m/s^2), F, T (wire tension), taut flag; sampled at fs."""
    n = len(x0)
    M, a, b, c, mu = (np.asarray(P[k], float) for k in ("M", "a", "b", "c", "mu"))
    k = np.asarray(P["EA"], float) / a
    v_eps = 1e-3
    steps = int(round(T_end / dt))
    every = keep_every or int(round(1 / (fs * dt)))
    nout = steps // every + 1
    out = {key: np.zeros((n, nout), np.float32) for key in ("x", "v", "acc", "F", "T")}

    def acc(t, x, v):
        Fs, T = restoring(x, k, a, b)
        F = force_fn(t)
        return (F - c * v - mu * M * G * np.tanh(v / v_eps) - Fs) / M, F, T

    x = np.asarray(x0, float).copy(); v = np.asarray(v0, float).copy()
    j = 0
    for s in range(steps + 1):
        t = s * dt
        a1, F, T = acc(t, x, v)
        if s % every == 0 and j < nout:
            out["x"][:, j], out["v"][:, j], out["acc"][:, j], out["F"][:, j], out["T"][:, j] = x, v, a1, F, T
            j += 1
        if s == steps:
            break
        k2v = acc(t + dt / 2, x + dt / 2 * v, v + dt / 2 * a1)[0]
        k3v = acc(t + dt / 2, x + dt / 2 * (v + dt / 2 * a1), v + dt / 2 * k2v)[0]
        k4v = acc(t + dt, x + dt * (v + dt / 2 * k2v), v + dt * k3v)[0]
        x = x + dt / 6 * (v + 2 * (v + dt / 2 * a1) + 2 * (v + dt / 2 * k2v) + (v + dt * k3v))
        v = v + dt / 6 * (a1 + 2 * k2v + 2 * k3v + k4v)
    out["t"] = (np.arange(nout) * every * dt).astype(np.float32)
    out["taut"] = np.abs(out["x"]) > slack_from(a, b)[:, None]
    return out


def backbone_period(A, M, k, a, b, n=400):
    """Undamped period T(A) from the energy integral (PDF eq. 14)."""
    h = slack_from(a, b)
    V = lambda x: k * np.maximum(np.sqrt(b ** 2 + x ** 2) - a, 0) ** 2
    VA = V(A)
    v0 = np.sqrt(2 * VA / M)
    # substitution x = A - (A-h) s^2 removes the endpoint singularity
    s = (np.arange(n) + 0.5) / n
    x = A - (A - h) * s ** 2
    dx_ds = 2 * (A - h) * s
    integ = np.sum(dx_ds / np.sqrt(np.maximum(2 / M * (VA - V(x)), 1e-30))) / n
    return 4 * (h / v0 + integ)
