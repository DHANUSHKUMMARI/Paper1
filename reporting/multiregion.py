"""Multi-region check (post hoc, descriptive; Dhanush, 24 Dec 2026): on P6 images whose ground-truth
edit mask has two or more separate regions, how many of those regions the report pipeline's
predicted edit regions (notebook 14's evidence bundles, regions ``E1``, ``E2``, ...) cover.

Rules, fixed here before the run:

- A ground-truth region is a 4-connected component of the mask covering at least 0.5% of the image,
  the same rule as the predicted regions (``eviground.explain.regions.components``, ``MIN_FRAC``).
- A multi-region image has at least two such regions. Images whose mask was flagged at caching
  (``p6cache.is_aspect_mismatched``, the HR-GT exclusion) or whose mask shape is not the image's
  are left out and counted.
- The sample is up to ``N_SAMPLE`` multi-region images, ordered by a seeded hash (seed 42) of the
  uid; it is drawn before any prediction is read.
- A ground-truth region is *found* when the union of the predicted ``E`` regions covers at least
  ``FOUND_AT`` of its pixels. Each region's coverage is reported too, so the cut can be read.
  Attribution regions (``A``) are not predicted edits and are not counted; an image the model did
  not call edited has no ``E`` region, so its regions count as not found.
- A predicted ``E`` region is *on an edit* when at least ``FOUND_AT`` of its pixels lie inside the
  ground-truth mask.

Descriptive only: counts and coverage, no test and no tuning.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from eviground.explain import regions

SEED = 42
N_SAMPLE = 30
FOUND_AT = 0.5
LABEL = "post hoc, descriptive (Dhanush, 24 Dec 2026); not in the pre-registered analysis"


def gt_regions(mask: np.ndarray | None) -> list[np.ndarray]:
    """The ground-truth regions of one mask (none for a real or fully generated image)."""
    if mask is None:
        return []
    return regions.components(np.asarray(mask, dtype=bool), regions.MIN_FRAC)


def source_of(uid: str) -> str:
    """The P6 source dataset, from the uid's first path part (``diffseg30k``, ``sidset``, ...)."""
    return uid.split("/", 1)[0].lower()


def _key(seed: int, uid: str) -> str:
    return hashlib.sha256(f"{seed}:multi_region:{uid}".encode()).hexdigest()


def sample(uids: Iterable[str], n: int = N_SAMPLE, seed: int = SEED) -> list[str]:
    """Up to ``n`` uids in seeded-hash order (independent of the input order)."""
    return sorted(set(uids), key=lambda u: _key(seed, u))[:n]


def image_row(
    uid: str, gt: Sequence[np.ndarray], pred: Mapping[str, np.ndarray], found_at: float = FOUND_AT
) -> dict[str, Any]:
    """One image: each ground-truth region's area and coverage by the predicted ``E`` regions,
    and each predicted ``E`` region's share inside the ground truth."""
    if not gt:
        raise ValueError(f"{uid}: no ground-truth region")
    shape = gt[0].shape
    e_ids = sorted(k for k in pred if k.startswith("E"))
    for k in e_ids:
        if pred[k].shape != shape:
            raise ValueError(f"{uid}: region {k} has shape {pred[k].shape}, mask {shape}")
    union = np.zeros(shape, dtype=bool)
    for k in e_ids:
        union |= pred[k]
    gt_union = np.zeros(shape, dtype=bool)
    for g in gt:
        gt_union |= g
    total = float(np.prod(shape))
    gt_rows = []
    for g in gt:
        cov = float((g & union).sum() / g.sum())
        gt_rows.append(
            {
                "area_frac": round(float(g.sum()) / total, 4),
                "coverage": round(cov, 4),
                "found": cov >= found_at,
            }
        )
    pred_rows = []
    for k in e_ids:
        inside = float((pred[k] & gt_union).sum() / max(int(pred[k].sum()), 1))
        pred_rows.append({"id": k, "inside_gt": round(inside, 4), "on_edit": inside >= found_at})
    return {
        "uid": uid,
        "source": source_of(uid),
        "gt_regions": len(gt),
        "pred_e_regions": len(e_ids),
        "found": sum(r["found"] for r in gt_rows),
        "all_found": all(r["found"] for r in gt_rows),
        "gt": gt_rows,
        "pred": pred_rows,
    }


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts over the sampled images, overall and per source."""

    def part(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        regs = [g for r in rs for g in r["gt"]]
        preds = [p for r in rs for p in r["pred"]]
        return {
            "images": len(rs),
            "gt_regions": len(regs),
            "gt_found": sum(g["found"] for g in regs),
            "images_all_found": sum(r["all_found"] for r in rs),
            "images_none_found": sum(r["found"] == 0 for r in rs),
            "images_two_plus_found": sum(r["found"] >= 2 for r in rs),
            "mean_coverage": round(float(np.mean([g["coverage"] for g in regs])), 4)
            if regs
            else None,
            "pred_e_regions": len(preds),
            "pred_on_edit": sum(p["on_edit"] for p in preds),
        }

    by = Counter(r["source"] for r in rows)
    return {
        "label": LABEL,
        "found_at": FOUND_AT,
        "all": part(rows),
        "by_source": {s: part([r for r in rows if r["source"] == s]) for s in sorted(by)},
    }
