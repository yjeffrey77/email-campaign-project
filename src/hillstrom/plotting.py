"""Shared plot settings so every figure in the project looks the same."""

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap

#one fixed color per arm, used in every figure (control, mens, womens)
ARM_COLORS = {"control": "#257de0", "mens": "#f47230", "womens": "#00b894"}

#single color for one-series charts
MAIN_COLOR = "#257de0"

#diverging scale for correlations: blue (negative) - gray (0) - orange (positive)
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_orange", ["#1757ac", "#efefef", "#e76624"]
)


def set_theme():
    """Light, recessive axes and grid."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#999999",
        "axes.labelcolor": "#191919",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "legend.frameon": False,
    })


#dollar tick labels, e.g. $1,000 (use on log-scale axes)
DOLLARS = FuncFormatter(lambda x, _: f"${x:,.0f}")


def escape_dollars(labels):
    """Stop matplotlib reading "$0 - $100" as math: "$" -> "\\$"."""
    return [str(x).replace("$", r"\$") for x in labels]
