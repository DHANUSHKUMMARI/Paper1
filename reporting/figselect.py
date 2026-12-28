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
# Dhanush, 22 Dec 2026 (review A, examples figure): a shown image has an edited share of 1-90% of
# its pixels (the training-crop rule); a whole-image edit is not a localization example. Applied
# as a skip inside each seeded walk: the tertiles stay those of every P2 image, and a row changes
# only when its earlier pick is outside the range.
SHARE_RANGE = (0.01, 0.90)
SHARE_SKIP = "edited share outside 1-90%"


def iou(row: Mapping[str, Any]) -> float | None:
    """Per-image edited IoU tp / (tp + fp + fn); None when the image has no edited pixels."""
    tp, fp, fn = (int(row[k]) for k in ("tp", "fp", "fn"))
    if int(row["gt_pixels"]) <= 0 or tp + fp + fn == 0:
        return None
    return tp / (tp + fp + fn)


def edited_share(row: Mapping[str, Any]) -> float:
    """Edited pixels / all pixels of one image (``gt_pixels`` / ``pixels`` of the counts CSV)."""
    return int(row["gt_pixels"]) / int(row["pixels"])


def share_ok(row: Mapping[str, Any]) -> bool:
    lo, hi = SHARE_RANGE
    return lo <= edited_share(row) <= hi


class NeedsClearance(LookupError):
    """The walk reached a real-base image whose licence was never checked (``cached_clear``)."""


def cached_clear(visits: Iterable[Mapping[str, Any]]) -> Callable[[str], Mapping[str, Any]]:
    """``clear`` from the clearances recorded in an earlier ``p2_selection.json`` (no download,
    no oEmbed call); an image never cleared raises ``NeedsClearance`` (run the full clearance)."""
    done = {v["uid"]: v for v in visits if v.get("reason") != SHARE_SKIP and "match" in v}

    def clear(uid: str) -> Mapping[str, Any]:
        if uid not in done:
            raise NeedsClearance(uid)
        return {k: v for k, v in done[uid].items() if k not in ("tertile", "rank")}

    return clear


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


def _first_cleared(walk, name: str, clear, visits: list, ok: set) -> tuple[str, float] | None:
    for rank, (uid, x) in enumerate(walk):
        if uid not in ok:  # outside the edited-share range: skipped before any licence check
            visits.append({"tertile": name, "rank": rank, "uid": uid, "ok": False,
                           "reason": SHARE_SKIP})  # fmt: skip
            continue
        rec = dict(clear(uid))
        visits.append({"tertile": name, "rank": rank, **rec})
        if rec["ok"]:
            return uid, x
    return None


def _pick(base: str, name: str, walk, clear, visits: list, ok: set) -> tuple[str, float] | None:
    """Real-base with ``clear``: the first cleared eligible image (None: none cleared). Otherwise
    the first eligible image; an AI-base tertile without one STOPs."""
    if base == REAL and clear is not None:
        return _first_cleared(walk, name, clear, visits, ok)
    pick = next((w for w in walk if w[0] in ok), None)
    if pick is None and base != REAL:
        raise AssertionError(f"STOP: no {base}-base {name} image with a 1-90% edited share")
    return pick


def _entry(
    pick: tuple[str, float], base: str, name: str, info: Mapping, share: Mapping, **extra
) -> dict:
    return {
        "uid": pick[0],
        "edited_share": share[pick[0]],
        "base_type": base,
        "tertile": name,
        "iou": pick[1],
        **info[(base, name)],
        **extra,
    }


def _fallback(
    name: str, bases: Sequence[str], walks: Mapping, chosen: list, ok: set
) -> tuple[str, tuple]:
    """The pre-declared extra AI-base draw: the next unused image of the AI-base walk."""
    ai = [b for b in bases if b != REAL]
    if not ai:
        raise AssertionError(f"STOP: no AI-base images for the {name} fallback")
    used = {x["uid"] for x in chosen if "uid" in x}
    rest = [w for w in walks[(ai[0], name)] if w[0] not in used and w[0] in ok]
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
    ``clear`` None: no clearance (the first image of every walk). Every walk skips images whose
    edited share is outside ``SHARE_RANGE`` (22 Dec 2026), before any licence check.

    Returns ``{chosen, visits, fallbacks, tertiles}``; STOPs on an empty tertile."""
    rows = list(rows)
    by_base = _pools(rows)
    walks, info = _walks(by_base, seed)
    share = {r["uid"]: edited_share(r) for r in rows if int(r["pixels"]) > 0}
    ok = {r["uid"] for r in rows if int(r["pixels"]) > 0 and share_ok(r)}
    bases = sorted(by_base)
    chosen: list[dict[str, Any]] = []
    visits: list[dict[str, Any]] = []
    fallbacks: list[str] = []
    for base, name in ((b, t) for b in bases for t in TERTILES):
        pick = _pick(base, name, walks[(base, name)], clear, visits, ok)
        if pick is None:
            fallbacks.append(name)
            chosen.append({"fallback_for": name})
        else:
            chosen.append(_entry(pick, base, name, info, share))
    for i, c in enumerate(chosen):
        if "fallback_for" in c:
            base, pick = _fallback(c["fallback_for"], bases, walks, chosen, ok)
            chosen[i] = _entry(pick, base, c["fallback_for"], info, share, fallback=True)
    if not any(o["tertile"] == "failure" for o in chosen):
        raise AssertionError("STOP: no failure example")
    members = {f"{b}/{t}": sorted(u for u, _ in w) for (b, t), w in walks.items()}
    return {"chosen": chosen, "visits": visits, "fallbacks": fallbacks, "tertiles": members,
            "share_rule": list(SHARE_RANGE)}  # fmt: skip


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


def record_example(pool: Sequence[str], seed: int = SEED) -> str:
    """The evidence-record example: one seeded draw from the sorted pool
    (``claimflow.record_pool``; 17 Dec 2026 rule, narrowed 22 Dec 2026)."""
    if not pool:
        raise AssertionError("STOP: the record-example pool is empty")
    rng = np.random.default_rng(seed)
    return sorted(pool)[int(rng.integers(len(pool)))]


QUALITATIVE_ROWS = ("real", "generated", "edited_right", "wrong_verdict")


def region_claim_right(
    claim: Mapping[str, Any], known: Mapping[str, Any], truth: np.ndarray | None
) -> bool:
    """An edited-region claim is right when it cites at least one region, none is missing and
    every cited box has at least 10% inside the true edit (HR-GT's box rule, claim by claim).
    Shared by the pools and the figure's ticks, so a chosen claim is always drawn right."""
    from eviground.explain import verifier

    if claim.get("claim_type") != "edited_region":
        return False
    boxes, missing = verifier._claim_boxes(claim, known)
    if not boxes or missing:
        return False
    inside = [0.0 if truth is None else verifier.box_inside_fraction(b, truth) for b in boxes]
    return all(f >= verifier.BOX_INSIDE_MIN for f in inside)


def _has_right_region_claim(
    result: Mapping[str, Any], record: Mapping[str, Any], truth: np.ndarray | None
) -> bool:
    """True when a final edited-region claim is right under ``region_claim_right``."""
    from eviground.explain import verifier

    if truth is None:
        return False
    known = verifier.entries(record)
    return any(region_claim_right(c, known, truth) for c in result["final_report"]["claims"])


def qualitative_pools(
    results: Iterable[Mapping[str, Any]],
    labels: Mapping[str, str],
    records: Mapping[str, Mapping[str, Any]],
    masks: Mapping[str, np.ndarray | None],
    exclude: Iterable[str] = (),
) -> dict[str, list[str]]:
    """The four pools of the qualitative-examples figure (28 Dec 2026 rule), fixed before any draw.
    Every pool holds unflagged P6 images (``exclude``: the flagged images and the record example):

    - ``real``: a real image whose final verdict is real;
    - ``generated``: a fully generated image whose final verdict is fully generated;
    - ``edited_right``: a locally edited image whose final verdict is locally edited and whose final
      report has at least one edited-region claim that ``region_claim_right`` accepts (every cited
      region's box at least 10% inside the true edit);
    - ``wrong_verdict``: any image whose final verdict differs from its true class.

    The first three need a right verdict and the last a wrong one, so no image is in two pools."""
    from eviground.explain import verifier

    skip = set(exclude)
    pools: dict[str, list[str]] = {k: [] for k in QUALITATIVE_ROWS}
    for r in results:
        u = r["uid"]
        if u in skip or r.get("final_report") is None:
            continue
        label, verdict = labels[u], r["final_report"].get("verdict")
        if verdict != verifier.TRUE_VERDICT[label]:
            pools["wrong_verdict"].append(u)
        elif label in ("real", "generated"):
            pools[label].append(u)
        elif _has_right_region_claim(r, records[u], masks.get(u)):
            pools["edited_right"].append(u)
    return {k: sorted(v) for k, v in pools.items()}


def qualitative_examples(
    pools: Mapping[str, Sequence[str]], seed: int = SEED
) -> dict[str, str | None]:
    """One seeded draw per pool, in the fixed row order (one generator for all rows, so the draw
    does not depend on the order of a pool's input); an empty pool gives ``None`` (the row is
    reported as having no eligible image, never filled from another pool)."""
    rng = np.random.default_rng(seed)
    out: dict[str, str | None] = {}
    for k in QUALITATIVE_ROWS:
        pool = sorted(pools.get(k, ()))
        out[k] = pool[int(rng.integers(len(pool)))] if pool else None
    return out
