"""OpenSDID outcomes (Stage 2 plan, PR #230; 30 Dec 2026 night amendment): computed from the
per-image records of notebook 41, for one precision at a time.

- Primary: pooled MCC on the partial fakes, ours − TruFor, with a paired bootstrap 95% CI
  (10,000 resamples, seed 42) clustered by photo id. "Confirmed" only if the lower bound is
  above 0. The bf16 records decide it; fp32 is a sensitivity pass.
- Per-image MCC (an undefined MCC counts as 0), ours − TruFor, the same bootstrap.
- Verdict accuracy by class (partial fake → "edited", entire fake → "generated", partial real →
  "real"), ours.

A record carries ``uid``, ``cluster``, ``label``, ``label_pred`` and, for a partial fake,
``counts`` = {tp, fp, fn, tn} at the 0.5 rule.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from reporting import locref, stats


def _pooled(counts: Sequence[Mapping[str, int]]):
    arr = np.array([[c[k] for k in locref.KEYS] for c in counts], dtype=float)

    def stat(idx: np.ndarray) -> float:
        return locref.mcc(dict(zip(locref.KEYS, arr[idx].sum(axis=0), strict=True)))[0]

    return stat


def _mean(values: Sequence[float]):
    v = np.asarray(values, dtype=float)
    return lambda idx: float(v[idx].mean())


def per_image_mcc(counts: Mapping[str, int]) -> float:
    return locref.mcc(counts)[0]  # undefined -> 0


def primary(
    ours: Sequence[Mapping[str, Any]],
    other: Sequence[Mapping[str, Any]],
    n_boot: int = stats.N_BOOT,
    seed: int = stats.SEED,
) -> dict[str, Any]:
    """Ours − the other system on the partial fakes both scored, paired by uid."""
    theirs = {r["uid"]: r for r in other if r.get("counts")}
    pairs = [(r, theirs[r["uid"]]) for r in ours if r.get("counts") and r["uid"] in theirs]
    if not pairs:
        raise ValueError("no partial fake scored by both systems")
    a = [p[0]["counts"] for p in pairs]
    b = [p[1]["counts"] for p in pairs]
    clusters = [p[0]["cluster"] for p in pairs]
    n = len(pairs)
    pooled = stats.paired_bootstrap_diff(_pooled(a), _pooled(b), n, clusters=clusters,
                                         n_boot=n_boot, seed=seed)  # fmt: skip
    ma, mb = [per_image_mcc(c) for c in a], [per_image_mcc(c) for c in b]
    per_img = stats.paired_bootstrap_diff(_mean(ma), _mean(mb), n, clusters=clusters,
                                          n_boot=n_boot, seed=seed)  # fmt: skip
    return {
        "images": n,
        "pooled_mcc": {
            "ours": _pooled(a)(np.arange(n)),
            "other": _pooled(b)(np.arange(n)),
            "difference": pooled,
            "confirmed": bool(pooled["lo"] > 0),
        },  # fmt: skip
        "per_image_mcc": {
            "ours": float(np.mean(ma)),
            "other": float(np.mean(mb)),
            "difference": per_img,
        },  # fmt: skip
    }


def verdict_accuracy(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by[r["label"]].append(r["label_pred"] == r["label"])
    return {lab: {"images": len(v), "accuracy": float(np.mean(v))} for lab, v in sorted(by.items())}
