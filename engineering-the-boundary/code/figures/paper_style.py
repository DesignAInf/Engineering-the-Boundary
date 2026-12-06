"""Shared palette and print-size style for all figures of the paper.

Figures are drawn at their printed width (include fraction x 16 cm text width), so the font
sizes below are the sizes on the page: 8 pt titles/labels, 7 pt legends/annotations/ticks.
"""
import matplotlib as mpl

CM = 1 / 2.54
TEXTWIDTH_IN = 16 * CM

# one colour per agent, used in every figure
PAL = {
    "FB": "#7f7f7f",      # fixed blanket
    "PA": "#d9822b",      # adaptive precision
    "RND": "#9467bd",     # random moves
    "BE": "#1f4e9c",      # blanket engineering
    "OR": "#2a9d5c",      # oracle
    "IG": "#c0392b",      # information-gain learner
    "IGE": "#e9967a",     # IG-E
    "BOC": "#17becf",     # BOCPD
    "BEH": "#6baed6",     # BE-H (hazard inferred), dashed where drawn as a line
    "BOCH": "#7fd3dc",    # BOCPD-H
    "DUCB": "#4d4d4d",    # discounted UCB
    "SWUCB": "#a6a6a6",   # sliding-window UCB
    "DTS": "#636363",     # discounted Thompson sampling
    "TO": "#e69f00",      # tightening only
    "RO": "#56b4e9",      # redrawing only
}
# schematic state colours (exterior / boundary / interior)
STATE = {"exterior": "#bdbdbd", "boundary": "#f4a460", "interior": "#5b6fd6"}

SIZES = (8, 7, 7)


def apply(sizes=SIZES):
    """Set the shared rcParams (sizes = title/label, legend/annotation, tick font sizes in pt)."""
    base, sec, tick = sizes
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": sec, "xtick.labelsize": tick, "ytick.labelsize": tick, "axes.linewidth": 0.6,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": False, "legend.frameon": False, "figure.dpi": 200,
        "savefig.dpi": 300, "savefig.bbox": "tight", "axes.titleweight": "normal",
        "axes.titlelocation": "left", "lines.linewidth": 1.2, "patch.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42})
    mpl.rcParams.update({"axes.titlesize": sizes[0], "axes.titlepad": 4, "legend.handlelength": 1.6,
                         "legend.borderaxespad": 0.2, "savefig.pad_inches": 0.02})


def letter(ax, l, dx=-0.16, dy=1.02, size=10):
    """Bold lower-case panel letter, top-left outside the axes."""
    ax.text(dx, dy, l, transform=ax.transAxes, fontweight="bold", fontsize=size, va="bottom", ha="left")
