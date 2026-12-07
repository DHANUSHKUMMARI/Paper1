"""Notebook 20 figures, drawn only from the table rows (never from typed numbers).

PNG and PDF at 300 dpi (``eviground.viz.DPI`` set at call time), plus ``<name>.csv`` with the
exact rows the figure plots (source file, key and SHA-256 included). A figure whose inputs are
PENDING is not drawn; the reason is returned instead.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reporting import registry, tables

DPI = 300


def _write_rows(rows: Sequence[Mapping[str, Any]], out_dir: Path, name: str) -> Path:
    """The plotted rows beside the figure (full precision, every provenance field)."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    return tables.write_csv(rows, Path(out_dir) / f"{name}.csv")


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
    _write_rows(data, out_dir, name)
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


def risk_coverage(
    rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    name: str,
    *,
    title: str,
    show: bool = False,
) -> Path | str:
    """Selective accuracy vs coverage, one line per row label and version (diagnostic)."""
    from eviground import viz

    data = [r for r in _ready(rows) if r["metric"].startswith("accuracy_at_")]
    if not data:
        return f"{name}: no input yet (PENDING)"
    sns, plt, pd = viz._libs()
    viz.DPI = DPI
    _write_rows(data, out_dir, name)
    df = pd.DataFrame([{
        "curve": f"{r['row']} ({r['version']})",
        "coverage": float(r["metric"].removeprefix("accuracy_at_")),
        "accuracy": float(r["value"]),
    } for r in data])  # fmt: skip
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    sns.lineplot(data=df, x="coverage", y="accuracy", hue="curve", marker="o", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("coverage (most confident first)")
    ax.set_ylabel("selective accuracy")
    return viz._save(fig, plt, Path(out_dir), name, show)
