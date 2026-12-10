"""Publication figure style shared across all notebooks, gallery scripts, and physics animations.

Follows the Computational Rheology Trilogy house visual design (matching Volume I
``computational-rheology-fundamentals``, ``sheet-die-design``, and ``melt-printing``):
boxed four-spine axes (1.0 pt), inward major and minor ticks on all four sides, frameless
legends, constrained layout, and the 14-stop diverging palette adapted from
Josey, S. A. et al., Nature 636, 635-639 (2024), https://doi.org/10.1038/s41586-024-08368-y.

Matplotlib is imported here only, so the rest of the package needs NumPy alone.
"""

from __future__ import annotations

import re
import string

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

__all__ = [
    "JOSEY_RGB",
    "JOSEY_COLORS",
    "JOSEY_CMAP",
    "JOSEY_CMAP_R",
    "COLORS",
    "LINE_CYCLE",
    "PALETTE",
    "palette",
    "use_style",
    "panel_label",
    "label_panels",
    "log_ticks",
]

# 14-stop diverging RGB palette adapted from Josey, S. A. et al., Nature 636, 635-639 (2024)
# (cool plum -> deep violet -> indigo -> cobalt -> cerulean -> sky -> pale ice ->
#  pale peach -> apricot -> salmon -> warm coral -> vermilion -> crimson -> deep carmine).
JOSEY_RGB = (
    (128, 46, 128),   # 0  plum
    (89, 51, 115),    # 1  deep violet
    (77, 51, 153),    # 2  indigo
    (77, 102, 179),   # 3  cobalt blue
    (77, 153, 191),   # 4  cerulean
    (153, 204, 230),  # 5  sky blue
    (224, 236, 243),  # 6  pale ice
    (251, 229, 216),  # 7  pale peach
    (251, 204, 180),  # 8  soft apricot
    (245, 170, 137),  # 9  salmon peach
    (228, 128, 102),  # 10 warm coral
    (208, 85, 72),    # 11 vermilion
    (184, 37, 49),    # 12 crimson
    (153, 26, 38),    # 13 deep carmine
)

JOSEY_COLORS = tuple(f"#{r:02x}{g:02x}{b:02x}" for r, g, b in JOSEY_RGB)

JOSEY_CMAP = LinearSegmentedColormap.from_list(
    "josey2024",
    [(r / 255.0, g / 255.0, b / 255.0) for r, g, b in JOSEY_RGB],
    N=256,
)
JOSEY_CMAP_R = JOSEY_CMAP.reversed("josey2024_r")
if "josey2024" not in mpl.colormaps:
    mpl.colormaps.register(JOSEY_CMAP, name="josey2024")
if "josey2024_r" not in mpl.colormaps:
    mpl.colormaps.register(JOSEY_CMAP_R, name="josey2024_r")

COLORS = {
    "plum": JOSEY_COLORS[0],        # #802e80
    "violet": JOSEY_COLORS[1],      # #593373
    "indigo": JOSEY_COLORS[2],      # #4d3399
    "cobalt": JOSEY_COLORS[3],      # #4d66b3
    "cerulean": JOSEY_COLORS[4],    # #4d99bf
    "sky": JOSEY_COLORS[5],         # #99cce6
    "ice": JOSEY_COLORS[6],         # #e0ecf3  (shaded bands / light fills)
    "peach": JOSEY_COLORS[7],       # #fbe5d8  (shaded bands / light fills)
    "apricot": JOSEY_COLORS[8],     # #fbccb4
    "salmon": JOSEY_COLORS[9],      # #f5aa89
    "coral": JOSEY_COLORS[10],      # #e48066
    "vermilion": JOSEY_COLORS[11],  # #d05548
    "crimson": JOSEY_COLORS[12],    # #b82531
    "carmine": JOSEY_COLORS[13],    # #991a26
}

# Default categorical cycle: high-contrast Josey 2024 stops alternating cool and warm
LINE_CYCLE = (
    COLORS["cobalt"],
    COLORS["crimson"],
    COLORS["cerulean"],
    COLORS["coral"],
    COLORS["plum"],
    COLORS["indigo"],
    COLORS["carmine"],
    COLORS["vermilion"],
)

# High-contrast ordered progressions (cool -> warm) for parametric sweeps on white backgrounds
_ORDERED = {
    1: (COLORS["cobalt"],),
    2: (COLORS["cobalt"], COLORS["crimson"]),
    3: (COLORS["indigo"], COLORS["cerulean"], COLORS["crimson"]),
    4: (COLORS["indigo"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"]),
    5: (COLORS["plum"], COLORS["cobalt"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"]),
    6: (
        COLORS["plum"],
        COLORS["indigo"],
        COLORS["cerulean"],
        COLORS["salmon"],
        COLORS["vermilion"],
        COLORS["carmine"],
    ),
}

#: Semantic colour mapping backed by Josey et al. (2024) stops. The first six form the default cycle.
PALETTE = {
    "blue": COLORS["cobalt"],       # #4d66b3
    "red": COLORS["crimson"],       # #b82531
    "green": COLORS["cerulean"],    # #4d99bf
    "orange": COLORS["coral"],      # #e48066
    "purple": COLORS["plum"],       # #802e80
    "teal": COLORS["indigo"],       # #4d3399
    "gold": COLORS["salmon"],       # #f5aa89
    "grey": "#5b6570",
}


def palette(n: int) -> list[str]:
    """Return ``n`` high-contrast hex colours ordered cool-to-warm along the Josey 2024 colormap."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError("n must be a positive integer.")
    n_i = int(n)
    if n_i in _ORDERED:
        return list(_ORDERED[n_i])
    n_cool = n_i // 2
    n_warm = n_i - n_cool
    ts = np.concatenate([np.linspace(0.0, 0.35, n_cool), np.linspace(0.74, 1.0, n_warm)])
    return [mpl.colors.to_hex(JOSEY_CMAP(float(t))) for t in ts]


def use_style() -> None:
    """Apply the Trilogy's Josey 2024 Matplotlib style.

    Besides the rcParams, the one-letter colours of format strings such as ``"r-s"`` and ``"b-o"``
    are mapped onto ``PALETTE`` for this session, so that every figure uses the same Josey 2024 colours.
    """
    from cycler import cycler

    named = mpl.colors.get_named_colors_mapping()
    named.update(
        {
            "b": PALETTE["blue"],
            "r": PALETTE["red"],
            "g": PALETTE["green"],
            "m": PALETTE["purple"],
            "c": PALETTE["teal"],
            "y": PALETTE["gold"],
        }
    )
    mpl.colors.colorConverter.cache.clear()
    mpl.rcParams.update(
        {
            "axes.prop_cycle": cycler(color=[PALETTE[k] for k in ("blue", "red", "green", "orange", "purple", "teal")]),
            "image.cmap": "josey2024",
            "axes.titlepad": 8.0,
            "legend.handlelength": 1.8,
            "image.interpolation": "nearest",
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 10.5,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 9.0,
            "legend.frameon": False,
            "axes.linewidth": 1.0,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.grid": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.5,
            "errorbar.capsize": 2.5,
            "mathtext.fontset": "cm",
            "figure.constrained_layout.use": True,
        }
    )


def panel_label(ax, text: str, x: float = 0.03, y: float = 0.95, **kwargs) -> None:
    """Write a panel label such as ``(a)`` inside the top-left corner."""
    ha = kwargs.pop("ha", "left")
    va = kwargs.pop("va", "top")
    fontweight = kwargs.pop("fontweight", "bold")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontweight=fontweight, **kwargs)


def label_panels(fig) -> None:
    """Prefix the titles of the panels of a figure with (a), (b), ... (colour bars are skipped)."""
    axes = []
    for ax in fig.axes:  # skip colour bars and twin axes
        same_place = any(ax.get_position().bounds == other.get_position().bounds for other in axes)
        if ax.get_label() != "<colorbar>" and not same_place:
            axes.append(ax)
    if len(axes) < 2:
        return
    for letter, ax in zip(string.ascii_lowercase, axes):
        title = ax.get_title()
        if not re.match(r"\([a-z]\) ", title):
            ax.set_title(f"({letter}) {title}".rstrip())


def log_ticks(ax, axis: str, ticks) -> None:
    """Label a logarithmic axis that spans few decades with plain numbers at the given ticks.

    ``axis`` is ``"x"`` or ``"y"``; the minor ticks stay but carry no labels.
    """
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(FixedLocator(ticks))
    target.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
    target.set_minor_formatter(NullFormatter())
