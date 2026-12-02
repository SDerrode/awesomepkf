"""
Matplotlib style of the figures produced by awesomepkf.

Importing this module has no side effect: it only defines constants. The style is applied to
``matplotlib.rcParams`` by :func:`apply_style`, which awesomepkf's plotting functions call before drawing, so
``import awesomepkf`` neither loads matplotlib nor changes the style of the user's own figures.
"""

# --------------------------------------------------
# Default display window
# (used by plot scripts, not applied to rcParams)
# --------------------------------------------------
WINDOW = {"xmin": 6000, "xmax": 7000}

# --------------------------------------------------
# General parameters
# --------------------------------------------------
DPI = 150
FACECOLOR = "#AAAAAA"

# --------------------------------------------------
# Font sizes
# --------------------------------------------------
SMALL_SIZE = 6
MEDIUM_SIZE = 8
BIG_SIZE = 10


def apply_style() -> None:
    """Apply awesomepkf's figure style to ``matplotlib.rcParams`` (idempotent; imports matplotlib, not pyplot)."""
    import matplotlib as mpl

    mpl.rcParams["figure.dpi"] = DPI
    mpl.rcParams["figure.facecolor"] = FACECOLOR
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=["r", "g", "b"], linestyle=["-", "--", ":"])
    mpl.rc("font", size=SMALL_SIZE)  # default text size
    mpl.rc("axes", titlesize=SMALL_SIZE)  # axis titles
    mpl.rc("axes", labelsize=MEDIUM_SIZE)  # x and y labels
    mpl.rc("xtick", labelsize=SMALL_SIZE)  # x tick labels
    mpl.rc("ytick", labelsize=SMALL_SIZE)  # y tick labels
    mpl.rc("legend", fontsize=SMALL_SIZE)  # legend
    mpl.rc("figure", titlesize=BIG_SIZE)  # figure title
