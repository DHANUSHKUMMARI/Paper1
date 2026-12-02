"""Notebook 20 figures, drawn only from the table rows (never from typed numbers).

PNG and PDF at 300 dpi (``eviground.viz.DPI`` set at call time). A figure whose inputs are
PENDING is not drawn; the reason is returned instead.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reporting import registry

DPI = 300


def _ready(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [
        r
        for r in rows
        if not registry.is_pending(r["value"])
        and isinstance(r["value"], (int, float))
        and not isinstance(r["value"], bool)
    ]


def bars(
    rows: Sequence[Mapping[str, Any]],
    metrics: Sequence[str],
    out_dir: Path,
    name: str,
    *,
    title: str,
    show: bool = False,
) -> Path | str:
    """Grouped bars of ``value`` by ``row`` and ``metric``. Returns the PNG path, or the reason
    nothing was drawn."""
    from eviground import viz

    data = [r for r in _ready(rows) if r["metric"] in metrics]
    if not data:
        return f"{name}: no input yet (PENDING)"
    sns, plt, pd = viz._libs()
    viz.DPI = DPI
    df = pd.DataFrame(
        [{"row": r["row"], "metric": r["metric"], "value": float(r["value"])} for r in data]
    )
    fig, ax = plt.subplots(figsize=(max(6.0, 0.55 * df["row"].nunique() + 3), 4.2))
    sns.barplot(data=df, x="row", y="value", hue="metric", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=35)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    return viz._save(fig, plt, Path(out_dir), name, show)
