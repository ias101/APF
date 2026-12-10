"""One chart style for every figure, sized in slide pixels (1920x1080 canvas)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import FIG_DIR  # noqa: E402

INK, INK2, GRID, BASE = "#191919", "#5c5c5c", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#d93a3b"
BLUE_LIGHT, GRAY = "#9dc8f7", "#bdbdbd"

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 17,
    "axes.titlesize": 19,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
    "axes.labelsize": 17,
    "axes.labelcolor": INK2,
    "axes.edgecolor": BASE,
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 1.0,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "text.color": INK,
    "legend.frameon": False,
    "legend.fontsize": 16,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def new_fig(width_px: int, height_px: int, nrows: int = 1, ncols: int = 1, **kw):
    fig, ax = plt.subplots(
        nrows, ncols, figsize=(width_px / 100, height_px / 100), layout="constrained", **kw
    )
    return fig, ax


def save(fig, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200)
    plt.close(fig)
    print("saved", name)
