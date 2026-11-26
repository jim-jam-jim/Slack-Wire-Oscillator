"""Comparison of numerical methods for the slack-wire oscillator (free and forced vibration).

Methods
  1. RK4         : fixed-step 4th-order Runge-Kutta (used to generate the dataset)
  2. RK45-event  : scipy solve_ivp (Dormand-Prince, adaptive) with event detection at |x| = h,
                   integrating each smooth segment separately (wire engagement located exactly)
  3. Newmark-beta: average-acceleration method (gamma = 1/2, beta = 1/4) with Newton iterations
  4. Central difference: explicit 2nd-order method common in structural dynamics
Reference: RK45-event with rtol = 1e-10, atol = 1e-12.
Test cases at the experimental configuration: free vibration (release 12 cm) and forced vibration
(A = 0.7 N at 2.5 Hz and 6 Hz).
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from model import M_EXP, B_EXP, A_EXP, G   # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "v2" / "numerical_methods"
OUT.mkdir(parents=True, exist_ok=True)
PAR = json.loads((ROOT / "outputs" / "v2" / "calibration" / "features" / "params.json").read_text())["params"]
M, b, a = M_EXP, B_EXP, A_EXP
h = np.sqrt(a ** 2 - b ** 2)
k = PAR["EA_N"] / a
c, mu = PAR["c"], PAR["mu"]
VE = 1e-3
plt.rcParams.update({"font.size": 9})


def Fs(x):
    L = np.sqrt(b ** 2 + x ** 2)
    return np.where(np.abs(x) > h, 2 * k * x * (1 - a / L), 0.0)


def Kt(x):
    return np.where(np.abs(x) > h, 2 * k * (1 - a * b ** 2 / (b ** 2 + x ** 2) ** 1.5), 0.0)


def rhs_acc(t, x, v, F):
    return (F(t) - c * v - mu * M * G * np.tanh(v / VE) - Fs(x)) / M


def rk4(F, x0, T, dt):
    n = int(round(T / dt)); x, v = x0, 0.0
    X = np.empty(n + 1); X[0] = x
    for i in range(n):
        t = i * dt
        k1x, k1v = v, rhs_acc(t, x, v, F)
        k2x, k2v = v + dt / 2 * k1v, rhs_acc(t + dt / 2, x + dt / 2 * k1x, v + dt / 2 * k1v, F)
        k3x, k3v = v + dt / 2 * k2v, rhs_acc(t + dt / 2, x + dt / 2 * k2x, v + dt / 2 * k2v, F)
        k4x, k4v = v + dt * k3v, rhs_acc(t + dt, x + dt * k3x, v + dt * k3v, F)
        x += dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x); v += dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        X[i + 1] = x
    return np.arange(n + 1) * dt, X


def rk45_event(F, x0, T, rtol=1e-8, atol=1e-10, t_eval=None):
    f = lambda t, y: [y[1], rhs_acc(t, y[0], y[1], F)]
    ev_p = lambda t, y: y[0] - h; ev_m = lambda t, y: y[0] + h
    ev_p.terminal = ev_m.terminal = True
    t0, y0, ts, xs, nev = 0.0, [x0, 0.0], [], [], 0
    while t0 < T - 1e-12:
        sol = solve_ivp(f, (t0, T), y0, method="RK45", rtol=rtol, atol=atol, events=(ev_p, ev_m), dense_output=True)
        ts.append(sol.t); xs.append(sol.y[0])
        if sol.status == 1:
            te = min([e[0] for e in sol.t_events if len(e)])
            y0 = sol.sol(te); t0 = te + 1e-12; nev += 1
            # step slightly past the kink so the event does not retrigger immediately
            y0 = y0 + 1e-12 * np.array([y0[1], 0])
        else:
            break
    t = np.concatenate(ts); x = np.concatenate(xs)
    _, idx = np.unique(t, return_index=True)
    t, x = t[idx], x[idx]
    if t_eval is not None:
        return t_eval, np.interp(t_eval, t, x), nev
    return t, x, nev


def newmark(F, x0, T, dt, gam=0.5, beta=0.25):
    n = int(round(T / dt)); x, v = x0, 0.0
    acc = rhs_acc(0, x, v, F)
    X = np.empty(n + 1); X[0] = x
    for i in range(n):
        t1 = (i + 1) * dt
        xn = x + dt * v + dt ** 2 / 2 * acc          # predictor
        for _ in range(20):                           # Newton iterations on the dynamic equilibrium
            an = (xn - x - dt * v) / (beta * dt ** 2) - (0.5 - beta) / beta * acc
            vn = v + dt * ((1 - gam) * acc + gam * an)
            fric = mu * M * G * np.tanh(vn / VE)
            R = M * an + c * vn + fric + Fs(xn) - F(t1)
            dfric = mu * M * G * (1 - np.tanh(vn / VE) ** 2) / VE
            Kd = M / (beta * dt ** 2) + (c + dfric) * gam / (beta * dt) + Kt(xn)
            dx = -R / Kd; xn += dx
            if abs(dx) < 1e-13:
                break
        an = (xn - x - dt * v) / (beta * dt ** 2) - (0.5 - beta) / beta * acc
        v = v + dt * ((1 - gam) * acc + gam * an); x, acc = xn, an
        X[i + 1] = x
    return np.arange(n + 1) * dt, X


def central_difference(F, x0, T, dt):
    n = int(round(T / dt))
    X = np.empty(n + 1); X[0] = x0
    a0 = rhs_acc(0, x0, 0.0, F)
    xm = x0 + dt ** 2 / 2 * a0                       # fictitious x(-dt) for zero initial velocity
    x = x0
    for i in range(n):
        v = (x - xm) / dt                             # backward velocity (explicit)
        an = rhs_acc(i * dt, x, v, F)
        xp = 2 * x - xm + dt ** 2 * an
        xm, x = x, xp
        X[i + 1] = x
    return np.arange(n + 1) * dt, X


def run_case(name, F, x0, T):
    t_ref = np.arange(0, T + 1e-9, 1e-3)
    t0 = time.perf_counter(); _, xref, nev = rk45_event(F, x0, T, rtol=1e-10, atol=1e-12, t_eval=t_ref); tref = time.perf_counter() - t0
    rows, curves = [], {"reference": xref}
    for label, fn, dts in (("RK4", rk4, (1e-3, 2.5e-4, 1e-4)), ("Newmark-β", newmark, (1e-3, 2.5e-4, 1e-4)),
                           ("Central difference", central_difference, (1e-3, 2.5e-4, 1e-4))):
        for dt in dts:
            t0 = time.perf_counter(); t, x = fn(F, x0, T, dt); el = time.perf_counter() - t0
            xi = np.interp(t_ref, t, x)
            rows.append({"case": name, "method": label, "dt_ms": dt * 1e3, "max_error_mm": float(np.max(np.abs(xi - xref)) * 1e3),
                         "rms_error_mm": float(np.sqrt(np.mean((xi - xref) ** 2)) * 1e3), "cpu_s": el})
            if dt == 2.5e-4:
                curves[label] = xi
    for tol in (1e-6, 1e-8):
        t0 = time.perf_counter(); _, x, _ = rk45_event(F, x0, T, rtol=tol, atol=tol * 1e-2, t_eval=t_ref); el = time.perf_counter() - t0
        rows.append({"case": name, "method": f"RK45 + events (rtol {tol:g})", "dt_ms": float("nan"),
                     "max_error_mm": float(np.max(np.abs(x - xref)) * 1e3), "rms_error_mm": float(np.sqrt(np.mean((x - xref) ** 2)) * 1e3), "cpu_s": el})
    return rows, curves, t_ref, nev, tref


if __name__ == "__main__":
    cases = [("Free vibration, x0 = 12 cm", lambda t: 0.0, 0.12, 2.0),
             ("Forced, A = 0.7 N, f = 2.5 Hz", lambda t: 0.7 * np.sin(2 * np.pi * 2.5 * t), 0.0, 5.0),
             ("Forced, A = 0.7 N, f = 6 Hz", lambda t: 0.7 * np.sin(2 * np.pi * 6.0 * t), 0.0, 5.0)]
    allrows = []
    fig, ax = plt.subplots(len(cases), 1, figsize=(10, 8))
    for a_, (name, F, x0, T) in zip(ax, cases):
        rows, curves, t, nev, tref = run_case(name, F, x0, T)
        allrows += rows
        print(name, "engagement events:", nev, "ref cpu", round(tref, 2))
        a_.plot(t, curves["reference"] * 100, "k", lw=2.2, label="reference (RK45 + events, rtol 1e-10)")
        for lab, st in (("RK4", "C0--"), ("Newmark-β", "C3:"), ("Central difference", "C2-.")):
            a_.plot(t, curves[lab] * 100, st, lw=1.1, label=f"{lab}, Δt = 0.25 ms")
        a_.axhspan(-h * 100, h * 100, color="orange", alpha=0.15)
        a_.set(title=name, ylabel="x [cm]"); a_.grid(alpha=0.3)
    ax[0].legend(fontsize=7, ncol=2); ax[-1].set_xlabel("time [s]")
    plt.tight_layout(); plt.savefig(OUT / "methods_comparison.png", dpi=120); plt.close()
    import pandas as pd
    df = pd.DataFrame(allrows); df.to_csv(OUT / "methods_errors.csv", index=False)
    print(df.round(4).to_string())
