"""Notebook 29: example images chosen by a rule fixed in code before anything is drawn.

Dhanush, 17 Dec 2026: "Example images chosen by a rule fixed in the notebook before rendering:
seeded (42) random draw per IoU tertile (good / middle / failure), at least one failure shown;
... No hand-picking." The chosen ids are printed and written to the figures manifest before any
recompute; a recompute that disagrees with the saved counts STOPs and never swaps an image.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

SEED = 42
TERTILES = ("failure", "middle", "good")  # lowest IoU third first
N_RANDOMIZATION = 2


def iou(row: Mapping[str, Any]) -> float | None:
    """Per-image edited IoU tp / (tp + fp + fn); None when the image has no edited pixels."""
    tp, fp, fn = (int(row[k]) for k in ("tp", "fp", "fn"))
    if int(row["gt_pixels"]) <= 0 or tp + fp + fn == 0:
        return None
    return tp / (tp + fp + fn)


def tertiles(items: Sequence[tuple[str, float]]) -> dict[str, list[tuple[str, float]]]:
    """``(uid, iou)`` -> three groups of near-equal size by rank (ties broken by uid)."""
    ranked = sorted(items, key=lambda x: (x[1], x[0]))
    parts = np.array_split(np.arange(len(ranked)), len(TERTILES))
    return {name: [ranked[i] for i in idx] for name, idx in zip(TERTILES, parts, strict=True)}


def p2_examples(rows: Iterable[Mapping[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    """Six P2 images: per base type (sorted), one seeded draw from each IoU tertile, failure
    first. STOPs when a base type has an empty tertile (a failure must be shown)."""
    by_base: dict[str, list[tuple[str, float]]] = {}
    for r in rows:
        x = iou(r)
        if x is not None:
            by_base.setdefault(r["base_type"] or "unknown", []).append((r["uid"], x))
    rng = np.random.default_rng(seed)
    out = []
    for base in sorted(by_base):
        groups = tertiles(by_base[base])
        for name in TERTILES:
            g = groups[name]
            if not g:
                raise AssertionError(f"STOP: base type {base!r} has no {name} tertile")
            uid, x = g[int(rng.integers(len(g)))]
            out.append({"uid": uid, "base_type": base, "tertile": name, "iou": x,
                        "tertile_range": (g[0][1], g[-1][1]), "tertile_n": len(g)})  # fmt: skip
    if not any(o["tertile"] == "failure" for o in out):
        raise AssertionError("STOP: no failure example")
    return out


def randomization_examples(
    uids: Iterable[str], labels: Mapping[str, str], flagged: Iterable[str] = (), seed: int = SEED
) -> list[str]:
    """Two edited, non-flagged images of the P6 subset (its uid list is hashed in the tag), one
    seeded draw without replacement from the sorted pool."""
    bad = set(flagged)
    pool = sorted(u for u in set(uids) if labels.get(u) == "edited" and u not in bad)
    if len(pool) < N_RANDOMIZATION:
        raise AssertionError(f"STOP: only {len(pool)} edited P6 images in the pool")
    rng = np.random.default_rng(seed)
    return sorted(pool[int(i)] for i in rng.choice(len(pool), N_RANDOMIZATION, replace=False))
