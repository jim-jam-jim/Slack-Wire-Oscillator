"""Workflow of the project: topics only (no step details)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
C = {"exp": ("#eaf1f9", "#33506e"), "mod": ("#f3eefa", "#5b3b8c"), "dat": ("#fdf3e3", "#a8741f"),
     "ml": ("#e9f5ec", "#2f7a45"), "cmp": ("#f8e9e9", "#8c3b3b"), "sim": ("#e6f4f2", "#087f75"), "fut": ("#ffffff", "#777777")}

topics = [
    ("exp", "Experimental programme"),
    ("exp", "FFT analysis of the measured data"),
    ("mod", "Mathematical model (free and forced vibration)"),
    ("mod", "Numerical methods"),
    ("mod", "Calibration"),
    ("dat", "Dataset generation (virtual experiments)"),
    ("dat", "FFT of the whole dataset"),
    ("ml", "Data-driven (ML / AI) models"),
    ("cmp", "Comparison: experiment, numerical and data-driven"),
    ("sim", "Virtual experiment (interactive simulator)"),
    ("fut", "Applications and future work"),
]

W = 5.6
bh, gap = 0.52, 0.2
H = len(topics) * bh + (len(topics) - 1) * gap + 0.2
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
x0, bw = 0.3, W - 0.6
y = H - 0.1
for kind, title in topics:
    y -= bh
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x0, y), bw, bh, boxstyle="round,pad=0.0,rounding_size=0.08", fc=fc, ec=ec,
                                lw=1.4, ls="--" if kind == "fut" else "-"))
    ax.text(x0 + bw / 2, y + bh / 2, title, fontsize=12.5, fontweight="bold", ha="center", va="center", color=ec)
    if kind != "fut":
        ax.add_patch(FancyArrowPatch((x0 + bw / 2, y), (x0 + bw / 2, y - gap), arrowstyle="-|>", mutation_scale=13, color="#33506e", lw=1.3))
    y -= gap
fig.savefig("workflow_page.png", dpi=250)
print("saved", W, H)
