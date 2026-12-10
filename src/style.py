"""Figure style, in one place so every figure in the report reads as one system.

Colour assignments follow the job each one does:
  identity  (sub-families)      -> a fixed-order categorical palette, never cycled
  magnitude (confusion matrices)-> one hue, light to dark
  polarity  (weight differences)-> two hues with a neutral midpoint

The categorical order below is Okabe-Ito, re-ordered so that every ADJACENT pair
clears a colour-vision-deficiency separation check (worst adjacent pair dE 9.6
deuteranopia). Verified with the dataviz palette validator rather than by eye.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# identity: 6 sub-families, fixed order
FAMILY_COLORS: list[str] = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#E69F00",  # orange
    "#CC79A7",  # purple
    "#56B4E9",  # sky blue
]

# identity: model tracks
TRACK_COLORS = {"classical": "#D55E00", "deep": "#0072B2", "reference": "#7F7F7F"}

SEQUENTIAL = "Blues"      # magnitude: single hue, light -> dark
DIVERGING = "coolwarm"    # polarity: two hues, neutral midpoint

INK = "#1A1A1A"
INK_MUTED = "#5C5C5C"
GRID = "#D9D9D9"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
    })


def caveat(ax, text: str) -> None:
    """Put a caveat on the figure itself, not only in the report text."""
    ax.annotate(text, xy=(0, -0.22), xycoords="axes fraction",
                fontsize=7, color=INK_MUTED, va="top")
