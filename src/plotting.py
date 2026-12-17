"""Shared plotting style (validated categorical palette, thin marks)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
           "#008300", "#6250d6", "#e34948"]
MODEL_COLORS = {
    "OLS (plug-in)": PALETTE[0],
    "OLS (full, t)": PALETTE[6],
    "BLR": PALETTE[1],
    "Het-NN": PALETTE[2],
    "Deep Ens. (M=5)": PALETTE[3],
    "Het-NN (no early stop)": PALETTE[4],
}
REGION_SHADE = {"dense": "#ffffff", "sparse": "#f1f0ec", "gap": "#e4e2dc",
                "extrap": "#d6d3cb"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "legend.frameon": False,
        "legend.fontsize": 8,
    })


def shade_regions(ax, regions, label=True, y=None):
    for r, ivs in regions.items():
        for a, b in ivs:
            ax.axvspan(a, b, color=REGION_SHADE[r], zorder=0, lw=0)
            lo, hi = ax.get_xlim() if ax.get_autoscalex_on() is False else (-1e9, 1e9)
            if label and lo <= (a + b) / 2 <= hi:
                yy = ax.get_ylim()[1] if y is None else y
                ax.text((a + b) / 2, yy, r, ha="center", va="top",
                        fontsize=7, color=INK2)
