"""String force law from the Instron 3365 tensile test (7 specimens, d = 2.8 mm).

The mean load-extension curve was digitised from Fig. 6 of the midterm deck.
Shape: a short stiff initial toe (0 -> ~2 N in ~15 mm), a long soft plateau
(~0.025 N/mm up to ~300 mm), then lock-up / stiffening (~0.7 N/mm) to failure
at ~113 N. Typical of an elastic cord with a braided sheath.

The law is written per unit strain so it can be rescaled to any string length:
    T(eps) = F_tab(eps * G),   eps = (L - a) / a
G is the gauge length of the tensile specimen. It is NOT given in the deck;
GAUGE_LENGTH_MM below is an assumption and must be replaced with the real value.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import curve_fit

GAUGE_LENGTH_MM = 100.0  # ASSUMPTION - replace with the measured specimen gauge length
DIAMETER_MM = 2.8
AREA_MM2 = np.pi * DIAMETER_MM ** 2 / 4  # 6.16 mm^2 -> 112.8 N / 6.16 = 18.3 MPa (matches deck)

# Digitised mean curve (extension mm, load N)
EXT_MM = np.array([0, 5, 15, 50, 100, 150, 200, 250, 300, 320, 340, 360, 380, 400, 425, 450, 475, 500])
LOAD_N = np.array([0, 1.2, 2.0, 2.8, 3.6, 4.4, 5.3, 6.5, 8.8, 10.5, 14, 22, 33, 45, 62, 80, 97, 113])
MAX_LOAD_N = 112.8
EXT_AT_BREAK_MM = 500.0

_pchip = PchipInterpolator(EXT_MM, LOAD_N, extrapolate=False)
_slope_end = (LOAD_N[-1] - LOAD_N[-2]) / (EXT_MM[-1] - EXT_MM[-2])


def tension_from_extension(ext_mm, shift_mm=0.0, scale=1.0):
    """Tabulated (PCHIP) load in N for extension in mm. shift/scale give specimen variants."""
    e = np.asarray(ext_mm, float) - shift_mm
    out = np.where(e <= 0, 0.0, 0.0)
    inside = (e > 0) & (e <= EXT_MM[-1])
    out = np.where(inside, _pchip(np.clip(e, 0, EXT_MM[-1])), out)
    out = np.where(e > EXT_MM[-1], LOAD_N[-1] + _slope_end * (e - EXT_MM[-1]), out)
    return scale * out


def tension_from_strain(eps, gauge_mm=GAUGE_LENGTH_MM, shift_mm=0.0, scale=1.0):
    return tension_from_extension(np.asarray(eps) * gauge_mm, shift_mm, scale)


# ---- compact parametric form (for physics identification / PINN losses) ----
def parametric(ext_mm, F0, e0, k1, k2, e_lock, w):
    """T = F0(1-exp(-e/e0)) + k1 e + k2 * w*softplus((e-e_lock)/w)  (all mm, N)."""
    e = np.clip(ext_mm, 0, None)
    return F0 * (1 - np.exp(-e / e0)) + k1 * e + k2 * w * np.logaddexp(0, (e - e_lock) / w)


def fit_parametric():
    p0 = [2.0, 5.0, 0.02, 0.7, 340.0, 15.0]
    p, _ = curve_fit(parametric, EXT_MM, LOAD_N, p0=p0, maxfev=20000)
    return dict(zip(["F0", "e0", "k1", "k2", "e_lock", "w"], p))


def specimen_variants(n, rng, shift_sd_mm=8.0, scale_sd=0.04):
    """Random string variants mimicking the 7-specimen scatter in Fig. 6."""
    return rng.normal(0, shift_sd_mm, n), 1 + rng.normal(0, scale_sd, n)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    out = Path(__file__).resolve().parents[1] / "outputs" / "tensile"
    out.mkdir(parents=True, exist_ok=True)
    pp = fit_parametric()
    print("parametric fit:", {k: round(v, 4) for k, v in pp.items()})
    e = np.linspace(0, 520, 600)
    rng = np.random.default_rng(0)
    sh, sc = specimen_variants(7, rng)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for s, c in zip(sh, sc):
        ax[0].plot(e, tension_from_extension(e, s, c), color="0.75", lw=0.8)
    ax[0].plot(EXT_MM, LOAD_N, "ko", ms=4, label="digitised mean (Fig. 6)")
    ax[0].plot(e, tension_from_extension(e), "C0", label="PCHIP law")
    ax[0].plot(e, parametric(e, *pp.values()), "C3--", label="parametric fit")
    ax[0].set(xlabel="extension [mm]", ylabel="load [N]", title="String law, grey = synthetic specimen scatter")
    ax[0].legend()
    z = np.linspace(0, 60, 300)
    ax[1].plot(z, tension_from_extension(z), "C0")
    ax[1].set(xlabel="extension [mm]", ylabel="load [N]", title="Zoom: initial toe (operating range on rig)")
    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "string_law.png", dpi=110)
    print("saved", out / "string_law.png")
