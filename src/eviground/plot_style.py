"""Shared plotting style for all EviGround figures (journal-ready, colour-blind safe).

Ported from the manuscript v2 files of 4 Dec 2026 (``eviground_plot_style.py``): its palette,
rcParams, ``panel_label`` and ``save`` are kept as they were. Added on 17 Dec 2026 (PR E): the
journal widths ``WIDTH_MM``, fixed colours per model (``MODEL_COLOURS``), ``figsize`` and an
optional preview folder for ``save``. ``eviground.viz`` draws with this style too, so there is one
style source for every figure.

Drawn with seaborn (22 Dec 2026): ``apply_style`` sets seaborn's theme; the figures use
seaborn's plotting functions on frozen values (no seaborn bootstrap: every interval comes from the
tagged tables or per-image files).

Usage:
    from eviground.plot_style import apply_style, PALETTE, panel_label, save
    apply_style()
Every figure: vector PDF, 8 pt minimum text after scaling, Okabe-Ito palette, marker + line
differences so that grayscale printing stays readable, panel letters (a), (b), ...
Every metric shown must carry a 95% interval once seeds / per-image data exist.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl

# Okabe-Ito colour-blind-safe palette
PALETTE = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermillion": "#D55E00",
    "sky": "#56B4E9", "pink": "#CC79A7", "yellow": "#F0E442", "black": "#000000", "grey": "#7F7F7F",
}  # fmt: skip
SERIES = [PALETTE[k] for k in ("blue", "vermillion", "green", "orange", "sky", "pink")]

# journal column widths (mm): single and double column
WIDTH_MM = {"single": 84, "double": 174}
MM_PER_INCH = 25.4

# one fixed colour per model in every figure (a reader can follow a model across figures)
MODEL_COLOURS = {
    "detection": PALETTE["blue"],
    "unified": PALETTE["vermillion"],
    "NPR": PALETTE["green"],
    "AIDE": PALETTE["orange"],
    "TruFor": PALETTE["pink"],
    "probe": PALETTE["grey"],  # CLIP probe reference (a point or dashed line, never a curve)
}

PREVIEW_DPI = 200
VERBATIM_GID = "verbatim"  # gid of a text that quotes data verbatim (JSON keys, report text)
PIXEL_TAG = "pixels:"  # gid of an image artist that prints dataset pixels: "pixels:<dataset key>"


def apply_style() -> None:
    """Seaborn's "paper" context with the "ticks" style (22 Dec 2026, Dhanush: seaborn for every
    graph), the Okabe-Ito palette and the journal sizes below on top of it."""
    import seaborn as sns

    sns.set_theme(context="paper", style="ticks", palette=SERIES, font="sans-serif")
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType, editable text
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "lines.linewidth": 1.2, "lines.markersize": 4.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#E5E5E5", "grid.linewidth": 0.5, "axes.axisbelow": True,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
    })  # fmt: skip


def figsize(width: str, height_mm: float) -> tuple[float, float]:
    """Figure size in inches for a journal width (``"single"`` or ``"double"``) and a height."""
    return WIDTH_MM[width] / MM_PER_INCH, height_mm / MM_PER_INCH


def panel_label(ax: Any, letter: str, dx: float = -0.12, dy: float = 1.04) -> None:
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom")  # fmt: skip


def layout_artists(fig: Any) -> list[Any]:
    """Everything the saved (tight) crop must hold: the figure's own artists (as matplotlib picks
    them) and, per visible axes, its title, axis labels, texts and legend. Passed to ``savefig`` as
    ``bbox_extra_artists``: matplotlib 3.10.0 (Colab, 22 Dec 2026) leaves the width of axis labels
    out of the tight crop, which cut the right-most x-labels of two figures."""
    out = [
        a for a in fig.get_children()
        if a not in fig.axes and a.get_visible() and a.get_in_layout()
    ]  # fmt: skip
    for ax in (a for a in fig.axes if a.get_visible()):
        out += [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts]
        if ax.get_legend() is not None:
            out.append(ax.get_legend())
    return [
        a for a in out
        if a.get_visible() and (not hasattr(a, "get_text") or str(a.get_text()).strip())
    ]  # fmt: skip


def save(fig: Any, path: str | Path, preview_dir: str | Path | None = None) -> Path:
    """Vector PDF for the manuscript; also a PNG preview, next to it or in ``preview_dir``.
    Returns the PNG path. The crop holds every text (``layout_artists``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    extra = layout_artists(fig)
    fig.savefig(path, bbox_extra_artists=extra)
    png_dir = Path(preview_dir) if preview_dir is not None else path.parent
    png_dir.mkdir(parents=True, exist_ok=True)
    png = png_dir / f"{path.stem}.png"
    fig.savefig(png, dpi=PREVIEW_DPI, bbox_extra_artists=extra)
    return png
