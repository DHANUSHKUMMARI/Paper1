"""Ablation 5 per-image HR-GT counts (docs/ANALYSIS_PLAN.md, 15 Dec 2026 clarification).

Notebook 18b sums ``verifier.hr_gt_counts`` over images (``verifier.hr_gt_summary``); ablation 5
needs the same counts kept per image, so a bootstrap can resample images and re-pool them. These
functions only split what ``hr_gt_summary`` already sums: ``pooled(per_image(...))`` returns the
same numbers, and notebook 18c checks that against ``cp6_analysis_seed42.json`` before any test.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from eviground.explain import verifier

COUNTS = ("checkable", "wrong", "no_region", "verdict_wrong", "region_checkable", "region_wrong")
RATE_TOL = 1e-12  # reproduction: counts exact, rates within this (Dhanush, 15 Dec 2026)


def per_image(
    reports: Mapping[str, Mapping[str, Any] | None],
    uids: Sequence[str],
    label: Mapping[str, str],
    mask: Mapping[str, np.ndarray | None],
    records: Mapping[str, Mapping[str, Any]] | None,
    *,
    variant: str,
    flagged: Collection[str] = (),
    score_all_boxes: bool = False,
) -> list[dict[str, Any]]:
    """One row per image of one variant: the ``hr_gt_counts`` of its report, whether its verdict
    is right, and whether its mask is flagged. ``records`` is None for the image baseline (its
    boxes come with the claims), as in ``hr_gt_summary``."""
    rows = []
    for u in uids:
        report = reports[u]
        c = verifier.hr_gt_counts(
            report, label[u], mask[u], records[u] if records is not None else None,
            score_all_boxes=score_all_boxes,
        )  # fmt: skip
        right = report is not None and report.get("verdict") == verifier.TRUE_VERDICT[label[u]]
        rows.append({"uid": u, "variant": variant, **c, "verdict_right": int(right),
                     "flagged": int(u in flagged)})  # fmt: skip
    return rows


def _rate(wrong: int, checkable: int) -> dict[str, Any]:
    return {"checkable": checkable, "wrong": wrong,
            "rate": wrong / checkable if checkable else None}  # fmt: skip


def pooled(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """``verifier.hr_gt_summary`` of the images in ``rows`` (same keys, same arithmetic)."""
    rows = list(rows)
    s = {k: int(sum(r[k] for r in rows)) for k in COUNTS}
    images, right = len(rows), int(sum(r["verdict_right"] for r in rows))
    return {
        "verdict_claims": _rate(s["verdict_wrong"], images),
        "region_claims": _rate(s["region_wrong"], s["region_checkable"]),
        "images": images,
        "checkable_claims": s["checkable"],
        "wrong_claims": s["wrong"],
        "claims_without_region": s["no_region"],
        "hr_gt": s["wrong"] / s["checkable"] if s["checkable"] else None,
        "verdict_accuracy": right / images if images else None,
    }


def select(rows: Iterable[Mapping[str, Any]], uids: Collection[str], *,
           include_flagged: bool = False) -> list[Mapping[str, Any]]:  # fmt: skip
    """The rows of ``uids`` (in row order), without flagged masks unless asked."""
    keep = set(uids)
    return [r for r in rows if r["uid"] in keep and (include_flagged or not r["flagged"])]


_EXACT = ("images", "checkable_claims", "wrong_claims", "claims_without_region")
_RATES = ("hr_gt", "verdict_accuracy")


def compare(ours: Mapping[str, Any], theirs: Mapping[str, Any]) -> list[str]:
    """Differences between two ``hr_gt_summary`` results: counts must be equal, rates within
    ``RATE_TOL``. Returns one line per difference (empty = reproduced)."""
    out = []
    for k in _EXACT:
        if ours[k] != theirs[k]:
            out.append(f"{k}: {ours[k]} != {theirs[k]}")
    for part in ("verdict_claims", "region_claims"):
        for k in ("checkable", "wrong"):
            if ours[part][k] != theirs[part][k]:
                out.append(f"{part}.{k}: {ours[part][k]} != {theirs[part][k]}")
    pairs = [(k, ours[k], theirs[k]) for k in _RATES]
    pairs += [(f"{p}.rate", ours[p]["rate"], theirs[p]["rate"])
              for p in ("verdict_claims", "region_claims")]  # fmt: skip
    for k, a, b in pairs:
        if (a is None) != (b is None) or (a is not None and abs(a - b) > RATE_TOL):
            out.append(f"{k}: {a!r} vs {b!r}")
    return out
