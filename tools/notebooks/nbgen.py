"""Shared helpers for the notebook generators in ``tools/notebooks/`` (Dhanush, 14 Dec 2026).

Notebooks change only through these generators: each ``make_nbXX.py`` holds its notebook's cells
as text and writes the ``.ipynb`` with :func:`write`. ``tests/test_notebook_generators.py``
regenerates every notebook that has a generator and asserts it is byte-identical to the committed
file, so a hand edit of a generated notebook fails CI.

Output format (as the committed notebooks): nbformat 4.5, JSON with ``indent=1``, non-ASCII kept,
one trailing newline; empty outputs and execution counts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
METADATA = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}


def _lines(src: str) -> list[str]:
    return src.splitlines(keepends=True)


def md(cell_id: str, src: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(src), "id": cell_id}


def code(cell_id: str, src: str) -> dict[str, Any]:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _lines(src), "id": cell_id}  # fmt: skip


def render(cells: Sequence[dict[str, Any]], metadata: dict[str, Any] | None = None) -> str:
    """The notebook text; ``metadata`` replaces the default :data:`METADATA` when given (for
    example notebook 24b, which asks Colab for an L4 GPU)."""
    nb = {"cells": list(cells), "metadata": METADATA if metadata is None else metadata,
          "nbformat": 4, "nbformat_minor": 5}  # fmt: skip
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def main(target: str, cells: Sequence[dict[str, Any]], argv: Sequence[str] | None = None,
         metadata: dict[str, Any] | None = None) -> int:  # fmt: skip
    """Write ``target`` (a path from the repository root), or with ``--check`` exit 1 when the
    committed file differs from what the generator writes. ``metadata`` as in :func:`render`."""
    ap = argparse.ArgumentParser(description=f"generate {target}")
    ap.add_argument("--check", action="store_true", help="compare only; write nothing")
    args = ap.parse_args(argv)
    path = REPO / target
    text = render(cells, metadata)
    if args.check:
        same = path.is_file() and path.read_text(encoding="utf-8") == text
        print(f"{target}: {'identical' if same else 'DIFFERS from its generator'}")
        return 0 if same else 1
    path.write_text(text, encoding="utf-8")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit("run a make_nbXX.py generator, not this module")
