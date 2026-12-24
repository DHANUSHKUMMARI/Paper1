"""Six example reports for P7 (RESEARCH_SPEC, P7 row: "example reports"), drawn by a rule fixed
before any report was read (Dhanush, 24 Dec 2026): three real photos and three edited copies;
within each class the images are ordered by SHA-256 of ``"p7_examples|42|" + uid`` and the first
three are taken. No report is chosen by its content. Text only: no image is printed."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

SEED = 42
SALT = "p7_examples"
PER_CLASS = 3
CLASSES = ("real", "edited")


def order_key(uid: str) -> str:
    return hashlib.sha256(f"{SALT}|{SEED}|{uid}".encode()).hexdigest()


def select(labels: Mapping[str, str], per_class: int = PER_CLASS) -> list[str]:
    """The chosen uids, real first, each class in hash order. ``labels``: uid -> true class."""
    out: list[str] = []
    for c in CLASSES:
        pool = sorted((u for u, lab in labels.items() if lab == c), key=order_key)
        if len(pool) < per_class:
            raise ValueError(f"only {len(pool)} {c} images; need {per_class}")
        out += pool[:per_class]
    return out


def verdict_cell(true: str, predicted: str) -> str:
    return f"{true} -> {predicted}"


def tally(chosen: Sequence[str], labels: Mapping[str, str], verdicts: Mapping[str, str]) -> dict:
    """How many of the chosen reports fall in each true -> reported cell (for the caption)."""
    cells: dict[str, int] = {}
    for u in chosen:
        k = verdict_cell(labels[u], verdicts[u])
        cells[k] = cells.get(k, 0) + 1
    return dict(sorted(cells.items()))
