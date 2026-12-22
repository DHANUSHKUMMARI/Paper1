"""Notebook 29: automatic checks of a drawn figure, run before it is saved (PR E2a, 22 Dec 2026).

Dhanush's review of 22 Dec 2026, "All figures": proper case (AI, IoU, F1, P1-P6, no snake_case),
an axis label and a panel letter on every panel, text of at least 7 pt at the printed width
(84 or 174 mm), no overlapping tick labels, and one fixed colour per model. ``lint`` returns the
problems found (empty: the figure may be saved); notebook 29 STOPs on any of them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eviground import plot_style as style

MIN_PT = 7.0
SNAKE = re.compile(r"\b[A-Za-z0-9]+_\w+\b", re.ASCII)
LOWER = re.compile(r"\b(ai|iou|f1|p[1-6])\b")
LETTER = re.compile(r"^\(([a-z])\)$")
LICENCES = Path(__file__).resolve().parents[1] / "docs" / "FIGURE_LICENCES.md"
CLEARANCE_HEADING = "## Pixel clearance"
MODEL_WORDS = (  # legend text -> the model whose fixed colour it must carry (first match)
    ("probe", "probe"),
    ("npr", "NPR"),
    ("aide", "AIDE"),
    ("unified", "unified"),
    ("detection", "detection"),
)


def _texts(fig: Any) -> list[Any]:
    """Every drawn text: figure texts and legends; per visible axes its titles, axis labels,
    in-view tick labels, texts and legend."""
    out = list(fig.texts)
    legends = list(fig.legends)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        out += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
        if ax.axison:
            out += [*ax.get_xticklabels(), *ax.get_yticklabels()]
        out += list(ax.texts)
        legends.append(ax.get_legend())
    for leg in legends:
        if leg is not None:
            out += [*leg.get_texts(), leg.get_title()]
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def printed_scale(fig: Any, renderer: Any) -> tuple[str, float]:
    """The journal width the figure is drawn for and the factor its saved (tight) PDF is scaled by
    when placed at that width."""
    w_mm = fig.get_figwidth() * style.MM_PER_INCH
    width = min(style.WIDTH_MM, key=lambda k: abs(style.WIDTH_MM[k] - w_mm))
    pad = 2 * float(style.mpl.rcParams["savefig.pad_inches"])
    saved = (  # inches, as style.save writes it
        fig.get_tightbbox(renderer, bbox_extra_artists=style.layout_artists(fig)).width + pad
    )
    return width, (style.WIDTH_MM[width] / style.MM_PER_INCH) / saved


def _wording(texts: Iterable[Any]) -> list[str]:
    out = []
    for t in texts:
        s = t.get_text()
        if s.startswith("$") or t.get_gid() == style.VERBATIM_GID:  # quoted data keeps its spelling
            continue
        if SNAKE.search(s):
            out.append(f"snake_case text: {s!r}")
        if LOWER.search(s):
            out.append(f"lowercase AI / IoU / F1 / P1-P6: {s!r}")
    return out


def _sizes(texts: Iterable[Any], scale: float, width: str) -> list[str]:
    small = sorted({(round(t.get_fontsize() * scale, 2), t.get_text()[:40]) for t in texts
                    if t.get_fontsize() * scale < MIN_PT - 1e-6})  # fmt: skip
    return [f"text {pt:g} pt < {MIN_PT:g} pt at {width} width: {s!r}" for pt, s in small]


def _numeric(labels: Sequence[Any]) -> bool:
    """Tick labels that are numbers (a numeric axis needs an axis label; categories do not)."""
    shown = [lab.get_text().replace("−", "-") for lab in labels if lab.get_text().strip()]
    if not shown:
        return False
    try:
        [float(x.rstrip("%")) for x in shown]
    except ValueError:
        return False
    return True


def _data_axes(fig: Any) -> list[Any]:
    """Axes that plot data: not colourbars, not image panels (no ticks on either axis)."""
    out = []
    for ax in fig.axes:
        if not ax.get_visible() or ax.get_label() == "<colorbar>" or not ax.axison:
            continue
        if not len(ax.get_xticks()) and not len(ax.get_yticks()):
            continue
        out.append(ax)
    return out


def _axis_labels(axes: Iterable[Any]) -> list[str]:
    out = []
    for ax in axes:
        title = ax.get_title() or "untitled panel"
        for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            labels = _tick_labels(axis)
            if _numeric(labels) and not axis.get_label_text().strip():
                out.append(f"{title!r}: no {name} axis label")
    return out


def _overlaps(axes: Iterable[Any], renderer: Any) -> list[str]:
    out = []
    for ax in axes:
        for axis in (ax.xaxis, ax.yaxis):
            boxes = [
                (lab.get_text(), lab.get_window_extent(renderer)) for lab in _tick_labels(axis)
            ]
            for (s1, b1), (s2, b2) in zip(boxes, boxes[1:], strict=False):
                if b1.overlaps(b2):
                    out.append(f"{ax.get_title()!r}: tick labels {s1!r} and {s2!r} overlap")
    return out


def _tick_labels(axis: Any) -> list[Any]:
    """The tick labels drawn: visible, non-empty, at a tick inside the axis' view interval."""
    lo, hi = sorted(axis.get_view_interval())
    eps = 1e-9 * max(1.0, abs(hi - lo))
    out = []
    for loc, lab in zip(axis.get_majorticklocs(), axis.get_majorticklabels(), strict=False):
        if lab.get_visible() and lab.get_text().strip() and lo - eps <= loc <= hi + eps:
            out.append(lab)
    return out


def _tick_boxes(ax: Any, tag: str, renderer: Any) -> list[tuple[str, Any]]:
    """Each in-view tick label of a visible axes frame, as a separate box."""
    if not ax.axison:
        return []
    return [
        (f"{tag} {n} tick {lab.get_text()!r}", lab.get_window_extent(renderer))
        for axis, n in ((ax.xaxis, "x"), (ax.yaxis, "y"))
        for lab in _tick_labels(axis)
    ]


def _layout_boxes(fig: Any, renderer: Any) -> list[tuple[str, Any]]:
    """Text blocks that must not overlap one another: per visible axes its title, axis labels,
    each axis' tick labels as one block, its texts and legend; the figure's texts and legends."""
    out: list[tuple[str, Any]] = []

    def add(name: str, artist: Any) -> None:
        if artist is not None and artist.get_visible():
            text = getattr(artist, "get_text", lambda: "legend")()
            if str(text).strip():
                out.append((f"{name} {str(text)[:30]!r}", artist.get_window_extent(renderer)))

    for ax in (a for a in fig.axes if a.get_visible()):
        tag = repr(ax.get_title()[:20]) if ax.get_title() else "panel"
        for t in (ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts, ax.get_legend()):
            add(tag, t)
        out += _tick_boxes(ax, tag, renderer)
    for t in (*fig.texts, *fig.legends):
        add("figure", t)
    return out


def _text_overlaps(fig: Any, renderer: Any) -> list[str]:
    boxes = _layout_boxes(fig, renderer)
    out = []
    for i, (n1, b1) in enumerate(boxes):
        for n2, b2 in boxes[i + 1 :]:
            if " tick " in n1 and " tick " in n2:
                continue  # tick labels against tick labels: ``_overlaps`` (per axis)
            if b1.overlaps(b2) and min(b1.width, b2.width, b1.height, b2.height) > 0:
                inter = min(b1.x1, b2.x1) - max(b1.x0, b2.x0), min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
                if min(inter) > 1.0:  # more than a pixel each way: a real overlap
                    out.append(f"text overlap: {n1} and {n2}")
    return out


def _legend_over_data(fig: Any, renderer: Any) -> list[str]:
    """A legend inside an axes must not cover a plotted series: a line or its markers in data
    coordinates (reference lines drawn with axhline/axvline are not series and are not checked)."""
    out = []
    for ax in (a for a in fig.axes if a.get_visible()):
        leg = ax.get_legend()
        if leg is None or not leg.get_visible():
            continue
        box = leg.get_window_extent(renderer).padded(-1.0)
        for ln in ax.get_lines():
            if not ln.get_visible() or ln.get_transform() is not ax.transData:
                continue
            xy = np.column_stack([ln.get_xdata(), ln.get_ydata()]).astype(float)
            xy = ax.transData.transform(xy[np.isfinite(xy).all(axis=1)])
            if ln.get_linestyle() not in ("None", "") and len(xy) > 1:
                t = np.linspace(0.0, 1.0, 12)[:, None, None]
                xy = (xy[:-1] + t * (xy[1:] - xy[:-1])).reshape(-1, 2)
            if len(xy) and box.count_contains(xy):
                name = leg.get_texts()[0].get_text() if leg.get_texts() else "legend"
                out.append(f"legend {name!r} covers the series {ln.get_label()!r}")
    return out


def cleared_datasets(path: Path = LICENCES) -> dict[str, bool]:
    """The pixel-clearance table of docs/FIGURE_LICENCES.md: dataset key -> whether a figure may
    print its pixels (the second column starts with "yes"). Rows whose key is not in backticks are
    not read."""
    out, inside = {}, False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            inside = line.strip() == CLEARANCE_HEADING
        elif inside and line.startswith("| `"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            out[cells[0].strip("`")] = cells[1].lower().startswith("yes")
    if not out:
        raise AssertionError(f"STOP: no {CLEARANCE_HEADING!r} table in {path}")
    return out


def _pixels(fig: Any, cleared: Mapping[str, bool]) -> list[str]:
    """No figure prints dataset pixels unless that dataset is cleared in docs/FIGURE_LICENCES.md.
    An image artist tagged ``pixels:<key>`` needs a cleared key; an untagged colour image (a photo,
    not a 2-D mask or map) STOPs, because its source cannot be checked."""
    out = []
    for ax in fig.axes:
        for im in ax.get_images():
            gid = im.get_gid() or ""
            if gid.startswith(style.PIXEL_TAG):
                key = gid[len(style.PIXEL_TAG) :]
                if not cleared.get(key, False):
                    out.append(f"prints pixels of {key!r}, not cleared in docs/FIGURE_LICENCES.md")
            elif np.ndim(im.get_array()) == 3:
                out.append("prints a colour image with no dataset tag ('pixels:<dataset>')")
    return out


def _handle_colour(h: Any) -> str | None:
    """The colour a legend handle shows: its line colour, else its face, else its edge (a fully
    transparent or white face is skipped, so a hollow marker or an unfilled patch counts too)."""
    from matplotlib.colors import to_hex, to_rgba

    if getattr(h, "lines", None):  # an errorbar container
        return _handle_colour(h.lines[0])
    for get in ("get_color", "get_facecolor", "get_edgecolor"):
        f = getattr(h, get, None)
        if f is None:
            continue
        c = f()
        if isinstance(c, np.ndarray) and c.ndim == 2:
            if not len(c):
                continue
            c = c[0]
        try:
            rgba = to_rgba(c)
        except (ValueError, TypeError):
            continue
        if rgba[3] == 0 or to_hex(rgba) == "#ffffff":
            continue
        return to_hex(rgba)
    return None


def _style_key(h: Any) -> tuple:
    h0 = h.lines[0] if getattr(h, "lines", None) else h
    ls = h0.get_linestyle() if hasattr(h0, "get_linestyle") else None
    mk = h0.get_marker() if hasattr(h0, "get_marker") else None
    return _handle_colour(h), str(ls), str(mk)


def _legends(fig: Any) -> list[tuple[Any, list[Any], list[str]]]:
    out = []
    for leg in [*(ax.get_legend() for ax in fig.axes), *fig.legends]:
        if leg is None:
            continue
        handles = getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", [])
        out.append((leg, handles, [t.get_text() for t in leg.get_texts()]))
    return out


def _colours(fig: Any) -> list[str]:
    """Every legend entry that names a model has that model's fixed colour; inside one legend no
    two entries share colour, line style and marker."""
    from matplotlib.colors import to_hex

    out = []
    for _leg, handles, labels in _legends(fig):
        seen: dict[tuple, str] = {}
        for h, lab in zip(handles, labels, strict=False):
            low = lab.lower()
            model = next((m for w, m in MODEL_WORDS if w in low), None)
            colour = _handle_colour(h)
            if model and colour and colour != to_hex(style.MODEL_COLOURS[model]):
                out.append(f"legend {lab!r}: colour {colour} is not {model}'s fixed colour")
            key = _style_key(h)
            if key in seen and key[0] is not None:
                out.append(f"legend entries {seen[key]!r} and {lab!r} look the same")
            seen.setdefault(key, lab)
    return out


def _letters(fig: Any, letters: str) -> list[str]:
    found = sorted(m.group(1) for t in _texts(fig) if (m := LETTER.match(t.get_text().strip())))
    if found != sorted(letters):
        return [f"panel letters {''.join(found) or 'none'} (expected {letters or 'none'})"]
    return []


def lint(fig: Any, letters: str, cleared: Mapping[str, bool] | None = None) -> list[str]:
    """The problems of one drawn figure (empty: it may be saved). ``letters``: the panel letters
    the figure must carry, e.g. ``"abc"`` (``""`` for a single-panel figure); ``cleared``: the
    pixel clearance (default: read from docs/FIGURE_LICENCES.md)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = _texts(fig)
    width, scale = printed_scale(fig, renderer)
    axes = _data_axes(fig)
    return [
        *_wording(texts),
        *_sizes(texts, scale, width),
        *_axis_labels(axes),
        *_overlaps(axes, renderer),
        *_text_overlaps(fig, renderer),
        *_legend_over_data(fig, renderer),
        *_colours(fig),
        *_letters(fig, letters),
        *_pixels(fig, cleared_datasets() if cleared is None else cleared),
    ]
