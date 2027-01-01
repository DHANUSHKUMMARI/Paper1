"""Stage 3b outcomes (ANALYSIS_PLAN, 31 Dec 2026, post hoc): ours against RADAR and Mesorch on the
1,500 OpenSDID partial fakes, from the per-image records.

- Each system alone: pooled and per-image MCC and IoU at 0.5 with the mark-every-pixel reference.
- Ours minus the other system, paired by uid: pooled and per-image MCC and IoU, bootstrap 95% CI
  (10,000 resamples, seed 42) clustered by photo id. Per editor (300 images each): descriptive.
- The rule fixed before scoring: the other system "beats us" when ours minus it has its whole
  interval below 0 (pooled MCC); a higher point estimate with an interval including 0 is reported
  as such; our lead is claimed only when the interval is above 0.
- RADAR (1 Jan 2027 amendment): scored after its gate was changed, so no lead over it is ever
  claimed (``lead_allowed=False``); if it beats us the paper says so. Results are also reported
  without the 5 images the gate scored (``without``).

A record carries ``uid``, ``cluster``, ``generator`` and ``counts`` = {tp, fp, fn, tn} at 0.5.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from reporting import locref, stats


def _arr(counts: Sequence[Mapping[str, int]]) -> np.ndarray:
    return np.array([[c[k] for k in locref.KEYS] for c in counts], dtype=float)


def _pooled(counts: Sequence[Mapping[str, int]], metric: str):
    arr = _arr(counts)

    def stat(idx: np.ndarray) -> float:
        c = dict(zip(locref.KEYS, arr[idx].sum(axis=0), strict=True))
        return locref.mcc(c)[0] if metric == "mcc" else (locref.iou(c) or 0.0)

    return stat


def _per_image(counts: Sequence[Mapping[str, int]], metric: str) -> np.ndarray:
    if metric == "mcc":
        return np.array([locref.mcc(c)[0] for c in counts])  # undefined -> 0
    return np.array([locref.iou(c) or 0.0 for c in counts])  # no edited pixel marked or true -> 0


def system(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = [r["counts"] for r in records if r.get("counts")]
    total = locref.summed(counts)
    ref = locref.mark_all(total)
    return {
        "images": len(counts),
        "images_no_pixel_at_0.5": sum(c["tp"] + c["fp"] == 0 for c in counts),
        "pooled_mcc": locref.mcc(total)[0],
        "pooled_iou": locref.iou(total),
        "per_image_mcc": float(_per_image(counts, "mcc").mean()),
        "per_image_iou": float(_per_image(counts, "iou").mean()),
        "mark_every_pixel": {"pooled_mcc": locref.mcc(ref)[0], "pooled_iou": locref.iou(ref)},
        "counts": total,
    }


def without(records: Sequence[Mapping[str, Any]], uids) -> list[Mapping[str, Any]]:
    """The records minus the given images (the gate's fidelity images)."""
    drop = set(uids)
    return [r for r in records if r["uid"] not in drop]


def paired(
    ours: Sequence[Mapping[str, Any]],
    other: Sequence[Mapping[str, Any]],
    n_boot: int = stats.N_BOOT,
    seed: int = stats.SEED,
    lead_allowed: bool = True,
) -> dict[str, Any]:
    """Ours minus the other system on the images both scored, paired by uid."""
    theirs = {r["uid"]: r for r in other if r.get("counts")}
    pairs = [(r, theirs[r["uid"]]) for r in ours if r.get("counts") and r["uid"] in theirs]
    if not pairs:
        raise ValueError("no partial fake scored by both systems")
    a, b = [p[0]["counts"] for p in pairs], [p[1]["counts"] for p in pairs]
    n, clusters = len(pairs), [p[0]["cluster"] for p in pairs]
    out: dict[str, Any] = {"images": n}
    for metric in ("mcc", "iou"):
        pa, pb = _pooled(a, metric), _pooled(b, metric)
        out[f"pooled_{metric}"] = {
            "ours": pa(np.arange(n)),
            "other": pb(np.arange(n)),
            "difference": stats.paired_bootstrap_diff(
                pa, pb, n, clusters=clusters, n_boot=n_boot, seed=seed
            ),
        }
        va, vb = _per_image(a, metric), _per_image(b, metric)
        out[f"per_image_{metric}"] = {
            "ours": float(va.mean()),
            "other": float(vb.mean()),
            "difference": stats.paired_bootstrap_diff(
                lambda i, v=va: float(v[i].mean()),
                lambda i, v=vb: float(v[i].mean()),
                n,
                clusters=clusters,
                n_boot=n_boot,
                seed=seed,
            ),
        }
    out["verdict"] = verdict(out["pooled_mcc"]["difference"], lead_allowed=lead_allowed)
    return out


def verdict(diff: Mapping[str, Any], lead_allowed: bool = True) -> str:
    """The plan's rule on ours minus the other system (pooled MCC). With ``lead_allowed=False``
    (RADAR, 1 Jan 2027 amendment) a difference above 0 is reported but no lead is claimed."""
    if diff["hi"] < 0:
        return "beats us: the paper says so and withdraws our lead over this system"
    if diff["estimate"] < 0:
        return "higher point estimate than ours, interval includes 0: reported; no lead claimed"
    if diff["lo"] > 0 and not lead_allowed:
        return "lower than ours, interval above 0: reported; no lead claimed (its gate was changed)"
    if diff["lo"] > 0:
        return "our lead: interval above 0"
    return "ours higher, interval includes 0: no lead claimed"


def per_editor(
    ours: Sequence[Mapping[str, Any]],
    other: Sequence[Mapping[str, Any]],
    n_boot: int = stats.N_BOOT,
    seed: int = stats.SEED,
    lead_allowed: bool = True,
) -> dict[str, Any]:
    """The same comparison within each editor (descriptive). An editor with no image scored by
    both (a system stopped early) is reported as such, not compared."""
    gens = sorted({r["generator"] for r in ours if r.get("counts")})
    scored = {r["uid"] for r in other if r.get("counts")}
    out: dict[str, Any] = {}
    for g in gens:
        mine = [r for r in ours if r["generator"] == g]
        if not any(r.get("counts") and r["uid"] in scored for r in mine):
            out[g] = {"images": 0, "status": "no image of this editor scored by both"}
            continue
        out[g] = paired(
            mine,
            [r for r in other if r["generator"] == g],
            n_boot=n_boot,
            seed=seed,
            lead_allowed=lead_allowed,
        )
    return out


def editors_above_us(by_editor: Mapping[str, Any]) -> list[str]:
    """Editors where the other system is above us, interval excluding 0 (named in the text)."""
    return [
        g
        for g, r in by_editor.items()
        if r.get("images") and r["pooled_mcc"]["difference"]["hi"] < 0
    ]
