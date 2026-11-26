"""Physics simulator of the slack-string mass system (top view, Fig. 2 of the deck).

Mass M slides on a straight guide (coordinate x). String i runs from the mass at
(x, 0) to an anchor at (d_i, +/-b_i) with natural length a_i = sqrt(b_i^2 + h_i^2),
so it is slack while |x - d_i| <= h_i (the dead zone) and taut outside it.

    M x'' = -sum_i T_i (x - d_i)/L_i  - c x' - Fc*tanh(x'/v_eps) + f(t)
    L_i  = sqrt((x - d_i)^2 + b_i^2),  delta_i = L_i - a_i
    T_i  = T_law(delta_i / a_i)  +  c_s * d(delta_i)/dt   (only when delta_i > 0)

T_law is the tensile-test law (string_law.py), scaled from the specimen gauge
length to the rig string length via strain. With d_1 = d_2 = 0, b_1 = b_2 and a
linear law this reduces to the deck's  F_s = 2k(L - a) x / L.

Everything is vectorised over a batch of runs and integrated with fixed-step RK4.
"""
from dataclasses import dataclass, field, asdict

import numpy as np

from string_law import fit_parametric, parametric, GAUGE_LENGTH_MM

G = 9.81
_LAW = fit_parametric()


@dataclass
class RigParams:
    M: float = 0.15          # kg, moving mass + accelerometer      (ASSUMED - weigh it)
    b1: float = 0.20         # m, perpendicular anchor distance, string 1 (ASSUMED - measure)
    b2: float = 0.20         # m, string 2
    h1: float = 0.030        # m, slack of string 1 (half-width of its dead zone)
    h2: float = 0.030        # m, slack of string 2
    d1: float = 0.0          # m, anchor offset along the guide, string 1
    d2: float = 0.0          # m, anchor offset along the guide, string 2
    gauge_mm: float = GAUGE_LENGTH_MM  # tensile specimen gauge length (ASSUMED)
    k_scale1: float = 1.0    # string-to-string scatter on load (specimen variants)
    k_scale2: float = 1.0
    shift1_mm: float = 0.0   # specimen scatter on extension
    shift2_mm: float = 0.0
    c: float = 0.05          # N s/m, viscous damping (air + guide)
    c_s: float = 0.5         # N s/m, internal string damping while taut
    Fc: float = 0.02         # N, Coulomb friction on the guide rod
    v_eps: float = 2e-3      # m/s, friction smoothing

    def as_arrays(self, n):
        return {k: np.full(n, v, float) for k, v in asdict(self).items()}


def string_tension(delta, a, gauge_mm, scale, shift_mm):
    """Tension [N] for stretch delta [m] of a string with natural length a [m]."""
    ext_mm = np.clip(delta, 0, None) / a * gauge_mm - shift_mm
    T = parametric(np.clip(ext_mm, 0, None), *_LAW.values())
    return np.where(ext_mm > 0, scale * T, 0.0)


def restoring_force(x, v, P):
    """Total string force on the mass along x (vectorised). P: dict of arrays."""
    F = np.zeros_like(x)
    taut = []
    for i in ("1", "2"):
        b, h, d = P["b" + i], P["h" + i], P["d" + i]
        a = np.sqrt(b ** 2 + h ** 2)
        dx = x - d
        L = np.sqrt(dx ** 2 + b ** 2)
        delta = L - a
        T = string_tension(delta, a, P["gauge_mm"], P["k_scale" + i], P["shift" + i + "_mm"])
        on = delta > 0
        T = T + np.where(on, P["c_s"] * (dx / L) * v, 0.0)   # d(delta)/dt = (dx/L) v
        T = np.clip(T, 0, None)
        F -= T * dx / L
        taut.append(on)
        taut.append(T)
    return F, taut   # taut = [on1, T1, on2, T2]


def simulate(P, force_fn, x0, v0, T_end, fs=1000.0, dt=1e-4):
    """Integrate a batch of runs.

    P: dict of arrays (n,), force_fn(t) -> array (n,) applied force [N].
    Returns dict with t, x, v, a (m/s^2), f, taut1, taut2 sampled at fs.
    """
    n = len(x0)
    steps = int(round(T_end / dt))
    every = int(round(1 / (fs * dt)))
    nout = steps // every + 1
    out = {k: np.zeros((n, nout)) for k in ("x", "v", "a", "f")}
    out["taut1"] = np.zeros((n, nout), bool)
    out["taut2"] = np.zeros((n, nout), bool)
    out["T1"] = np.zeros((n, nout))
    out["T2"] = np.zeros((n, nout))
    M, c, Fc, ve = P["M"], P["c"], P["Fc"], P["v_eps"]

    def acc(t, x, v):
        Fs, taut = restoring_force(x, v, P)
        f = force_fn(t)
        return (Fs - c * v - Fc * np.tanh(v / ve) + f) / M, f, taut

    x, v = np.asarray(x0, float).copy(), np.asarray(v0, float).copy()
    k = 0
    for s in range(steps + 1):
        t = s * dt
        a1, f, taut = acc(t, x, v)
        if s % every == 0 and k < nout:
            out["x"][:, k], out["v"][:, k], out["a"][:, k], out["f"][:, k] = x, v, a1, f
            out["taut1"][:, k], out["T1"][:, k], out["taut2"][:, k], out["T2"][:, k] = taut
            k += 1
        if s == steps:
            break
        k1x, k1v = v, a1
        k2x, k2v = v + 0.5 * dt * k1v, acc(t + dt / 2, x + 0.5 * dt * k1x, v + 0.5 * dt * k1v)[0]
        k3x, k3v = v + 0.5 * dt * k2v, acc(t + dt / 2, x + 0.5 * dt * k2x, v + 0.5 * dt * k2v)[0]
        k4x, k4v = v + dt * k3v, acc(t + dt, x + dt * k3x, v + dt * k3v)[0]
        x = x + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    out["t"] = np.arange(nout) / fs
    return out


# --------------------------- measurement layer ---------------------------
def sensed_axis(out, P, axis, gamma=1.0):
    """Quantity the accelerometer axis sees, in g, before AC coupling.

    axis='x'      : along-guide acceleration.
    axis='normal' : out-of-plane jerk of the block when strings pull it against
                    the rod; proportional to total string tension (always one-signed).
                    gamma = effective inclination/coupling factor (fitted).
    """
    if axis == "x":
        return out["a"] / G
    return -gamma * (out["T1"] + out["T2"]) / (P["M"][:, None] * G)


def ac_couple(y, fs, fc):
    """First-order high-pass (piezo/IEPE AC coupling), corner fc [Hz]; vectorised over rows."""
    fc = np.broadcast_to(np.asarray(fc, float), (y.shape[0],))
    from scipy.signal import lfilter
    out = np.empty_like(y, dtype=float)
    for i in range(y.shape[0]):
        rc = 1.0 / (2 * np.pi * fc[i])
        al = rc / (rc + 1.0 / fs)
        out[i] = lfilter([al, -al], [1.0, -al], y[i])
    return out


@dataclass
class SensorParams:
    """Turns true acceleration into an 'AZ'-like logger signal (units of g).

    Mimics what the rig data show: quantisation (~0.00033 g steps), white noise,
    a small offset, and impact 'chatter' - dense one-signed spikes while a string
    snaps taut (guide-rod rattle / mount resonance). Chatter is an empirical
    measurement effect, NOT part of the physics labels.
    """
    noise_g: float = 0.002
    offset_g: float = 0.0
    quant_g: float = 0.000329
    chatter_gain: float = 3.0      # mean spike size relative to |a_true| during snaps
    chatter_prob: float = 0.35     # chance of a spike per sample while snapping
    chatter_thresh_g: float = 0.08 # |a_true| above which snapping chatter occurs
    force_noise: float = 0.02      # relative noise on measured force


def apply_sensor(a_g, f_true, S: SensorParams, rng):
    """a_g: sensed axis signal already in g (output of sensed_axis)."""
    ag = a_g
    snap = np.abs(ag) > S.chatter_thresh_g
    spikes = (rng.random(ag.shape) < S.chatter_prob) * rng.exponential(S.chatter_gain, ag.shape)
    az = ag + snap * spikes * ag
    az = az + rng.normal(0, S.noise_g, ag.shape) + S.offset_g
    az = np.round(az / S.quant_g) * S.quant_g
    fm = f_true + rng.normal(0, 1, f_true.shape) * S.force_noise * (np.std(f_true, axis=-1, keepdims=True) + 1e-9)
    return az, fm
