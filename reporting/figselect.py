"""Notebook 29: example images chosen by a rule fixed in code before anything is drawn.

Dhanush, 17 Dec 2026: "Example images chosen by a rule fixed in the notebook before rendering:
seeded (42) random draw per IoU tertile (good / middle / failure), at least one failure shown;
... No hand-picking." Real-base images also need a cleared COCO licence (``figlicence``); that
check never reads IoU. The chosen ids are printed and written to the figures manifest before any
recompute; a recompute that disagrees with the saved counts STOPs and never swaps an image.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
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


REAL = "real"  # DiffSeg30k base types: "real" (COCO photo) or "ai"


def _pools(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[tuple[str, float]]]:
    by_base: dict[str, list[tuple[str, float]]] = {}
    for r in rows:
        x = iou(r)
        if x is not None:
            by_base.setdefault(r["base_type"] or "unknown", []).append((r["uid"], x))
    return by_base


def _walks(by_base: Mapping[str, list[tuple[str, float]]], seed: int) -> tuple[dict, dict]:
    """One seeded permutation per (base type, tertile) over uid order, all drawn up front."""
    rng = np.random.default_rng(seed)
    walks: dict[tuple[str, str], list[tuple[str, float]]] = {}
    info: dict[tuple[str, str], dict[str, Any]] = {}
    for base in sorted(by_base):
        groups = tertiles(by_base[base])
        for name in TERTILES:
            g = groups[name]
            if not g:
                raise AssertionError(f"STOP: base type {base!r} has no {name} tertile")
            info[(base, name)] = {"tertile_range": (g[0][1], g[-1][1]), "tertile_n": len(g)}
            by_uid = sorted(g)
            walks[(base, name)] = [by_uid[int(i)] for i in rng.permutation(len(by_uid))]
    return walks, info


def _first_cleared(walk, name: str, clear, visits: list) -> tuple[str, float] | None:
    for rank, (uid, x) in enumerate(walk):
        rec = dict(clear(uid))
        visits.append({"tertile": name, "rank": rank, **rec})
        if rec["ok"]:
            return uid, x
    return None


def _entry(pick: tuple[str, float], base: str, name: str, info: Mapping, **extra) -> dict:
    return {
        "uid": pick[0],
        "base_type": base,
        "tertile": name,
        "iou": pick[1],
        **info[(base, name)],
        **extra,
    }


def _fallback(name: str, bases: Sequence[str], walks: Mapping, chosen: list) -> tuple[str, tuple]:
    """The pre-declared extra AI-base draw: the next unused image of the AI-base walk."""
    ai = [b for b in bases if b != REAL]
    if not ai:
        raise AssertionError(f"STOP: no AI-base images for the {name} fallback")
    used = {x["uid"] for x in chosen if "uid" in x}
    rest = [w for w in walks[(ai[0], name)] if w[0] not in used]
    if not rest:
        raise AssertionError(f"STOP: no AI-base image left for the {name} fallback")
    return ai[0], rest[0]


def p2_examples(
    rows: Iterable[Mapping[str, Any]],
    seed: int = SEED,
    clear: Callable[[str], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Six P2 images: per base type (sorted) and IoU tertile (failure first), a seeded walk.

    Inside each tertile the images are put in uid order (IoU no longer matters) and shuffled by
    one seeded permutation per (base type, tertile), all drawn before anything is checked. AI-base:
    the first image of the walk. Real-base (Dhanush, 17 Dec 2026): the first image that ``clear``
    accepts (unique COCO match, licence allows derivatives, Flickr author found); every image it
    visits is recorded. When no real-base image of a tertile clears, that row is an extra AI-base
    draw from the same tertile (the next image of the AI-base walk), marked ``fallback``.
    ``clear`` None: no clearance (the first image of every walk).

    Returns ``{chosen, visits, fallbacks, tertiles}``; STOPs on an empty tertile."""
    by_base = _pools(rows)
    walks, info = _walks(by_base, seed)
    bases = sorted(by_base)
    chosen: list[dict[str, Any]] = []
    visits: list[dict[str, Any]] = []
    fallbacks: list[str] = []
    for base, name in ((b, t) for b in bases for t in TERTILES):
        walk = walks[(base, name)]
        pick = walk[0]
        if base == REAL and clear is not None:
            pick = _first_cleared(walk, name, clear, visits)
        if pick is None:
            fallbacks.append(name)
            chosen.append({"fallback_for": name})
        else:
            chosen.append(_entry(pick, base, name, info))
    for i, c in enumerate(chosen):
        if "fallback_for" in c:
            base, pick = _fallback(c["fallback_for"], bases, walks, chosen)
            chosen[i] = _entry(pick, base, c["fallback_for"], info, fallback=True)
    if not any(o["tertile"] == "failure" for o in chosen):
        raise AssertionError("STOP: no failure example")
    members = {f"{b}/{t}": sorted(u for u, _ in w) for (b, t), w in walks.items()}
    return {"chosen": chosen, "visits": visits, "fallbacks": fallbacks, "tertiles": members}


def pool_sizes(
    members: Mapping[str, Iterable[str]], cleared: Iterable[str]
) -> dict[str, dict[str, int]]:
    """Per base type / tertile: pool size before and after the licence filter."""
    ok = set(cleared)
    return {
        k: {"before": len(list(v)), "after": sum(1 for u in v if u in ok)}
        for k, v in ((k, list(v)) for k, v in members.items())
    }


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
