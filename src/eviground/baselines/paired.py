"""Our model on TruFor's scored subset (T1-c rerun, Dhanush, 9 Dec 2026), from saved files.

TruFor scores only the P3 / P3b images that fit in GPU memory at full resolution
(:mod:`eviground.baselines.budget`). So that the comparison is paired, our model (unified, seed 42)
is summarized on exactly the uids TruFor scored, from its saved per-image rows; no GPU work,
no rescoring. Our full-set numbers are reported unchanged next to these.

- **P3:** notebook 17e's ``rescore_counts_s42_p3.csv`` holds integer TP / FP / FN / TN per image
  (checked against the main run when it was written), so pooled IoU, F1 and pixel accuracy on the
  subset are exact.
- **P3b:** notebook 17d's ``p3b_unified_postfreeze_seed42.csv`` holds each image's label and
  prediction (accuracy, F1, confusion are exact) and the per-image IoU and shares, not the counts.
  The counts are recovered (``rescore.image_counts``, with W x H from the image header) and used
  **only if** they reproduce every per-image IoU and the full-set pooled IoU of the 17d block
  exactly; otherwise the pixel rows are PENDING, never estimated.
- **AUC:** our pixel histograms were not saved, so our AUC exists only on the full set. TruFor's
  AUC on its subset is reported next to it, labelled "not paired"; no comparison is drawn.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from eviground.eval import phasec, rescore

TOLERANCE = rescore.TOLERANCE
NO_COUNTS = "a scored tampered image has no recovered counts"
NOT_REPRODUCED = "recovered counts do not reproduce the 17d block exactly"
AUC_LABEL = "not paired: ours on the full set, TruFor on its subset; no comparison is drawn"


def _truthy(v: Any) -> bool:
    return v is True or str(v).strip().lower() in ("true", "1")


def counts_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pooled pixel metrics from integer TP / FP / FN / TN and the image-level edited accuracy."""
    if not rows:
        return {"images": 0}
    c = rescore.pooled_counts(rows)
    return {
        "images": len(rows),
        **rescore.ratios(c),
        "image_acc_edited": sum(r["label_pred"] == "edited" for r in rows) / len(rows),
    }


def _record_counts(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """TruFor's records (with ``mask``) as rows of counts."""
    return [
        {
            "uid": r["uid"],
            "label_pred": r["label_pred"],
            **{k: int(r["mask"][k]) for k in ("tp", "fp", "fn", "tn")},
        }
        for r in records
        if "mask" in r
    ]


def _p3_groups(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    parts = {r["uid"]: phasec.brgen_parts(r["uid"]) for r in rows}
    unseen = [r for r in rows if parts[r["uid"]]["method"] != rescore.SEEN_EDITOR]
    methods = sorted({p["method"] for p in parts.values()})
    return {
        "all": counts_metrics(rows),
        "unseen_methods": counts_metrics(unseen),
        "sdxl": counts_metrics(
            [r for r in rows if parts[r["uid"]]["method"] == rescore.SEEN_EDITOR]
        ),
        "by_method": {
            m: counts_metrics([r for r in rows if parts[r["uid"]]["method"] == m]) for m in methods
        },
    }


def p3(
    trufor_records: Sequence[Mapping[str, Any]],
    our_rows: Sequence[Mapping[str, Any]],
    *,
    trufor_auc: Any = None,
    our_full: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """P3 on TruFor's scored uids: TruFor and ours, the same metrics from integer counts."""
    tru = _record_counts(trufor_records)
    uids = [r["uid"] for r in tru]
    ours_by = {r["uid"]: r for r in our_rows}
    missing = [u for u in uids if u not in ours_by]
    out: dict[str, Any] = {"subset_images": len(uids), "trufor": _p3_groups(tru)}
    if missing:
        out["ours"] = {
            "status": "PENDING",
            "reason": f"{len(missing)} scored uids not in our rows",
            "missing": missing[:20],
        }
    else:
        ours = [
            {**ours_by[u], **{k: int(ours_by[u][k]) for k in ("tp", "fp", "fn", "tn")}}
            for u in uids
        ]
        out["ours"] = _p3_groups(ours)
    out["ours_full_set"] = dict(our_full or {})
    out["auc"] = {
        "trufor_subset": trufor_auc,
        "ours_full_set": (our_full or {}).get("auc_pixel"),
        "label": AUC_LABEL,
    }
    return out


def _image_level(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    s = phasec.p3b_summary([{"label": r["label"], "label_pred": r["label_pred"]} for r in records])
    return {k: s[k] for k in ("images", "acc", "f1", "macro_f1", "confusion")}


def _reproduced_counts(
    r: Mapping[str, Any], sizes: Mapping[str, tuple[int, int]]
) -> dict[str, Any] | None:
    """One image's counts from its IoU, shares and W x H; None unless its IoU is reproduced."""
    uid = str(r["uid"])
    if uid not in sizes:
        return None
    h, w = sizes[uid]
    c = rescore.image_counts(r, h * w)
    if c is None:
        return None
    tp, fp, fn = c
    iou = tp / (tp + fp + fn) if tp + fp + fn else None
    ref = r.get("px_iou")
    ref = None if ref in ("", None, "None") else float(ref)
    if (iou is None) != (ref is None) or (iou is not None and abs(iou - ref) > TOLERANCE):
        return None
    return {
        "uid": uid,
        "label_pred": r["label_pred"],
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": h * w - tp - fp - fn,
    }


def recovered_p3b_counts(
    our_rows: Sequence[Mapping[str, Any]],
    sizes: Mapping[str, tuple[int, int]],
    full_pooled_iou: float | None,
) -> dict[str, Any]:
    """Our P3b tampered images' TP / FP / FN / TN, recovered from per-image IoU and shares with
    W x H from the headers, over the unflagged masks (the reported P3b pixel rows). ``ok`` only if
    every image's IoU is reproduced to ``TOLERANCE`` and the pooled IoU of all of them equals the
    17d block's ``full_pooled_iou`` to ``TOLERANCE``."""
    rows = [
        r
        for r in our_rows
        if str(r.get("px_share", "")).strip() not in ("", "None")
        and not _truthy(r.get("mask_aspect_mismatch"))
    ]
    counts: dict[str, dict[str, Any]] = {}
    bad: list[str] = []
    for r in rows:
        c = _reproduced_counts(r, sizes)
        if c is None:
            bad.append(str(r["uid"]))
        else:
            counts[c["uid"]] = c
    pooled = (
        rescore.ratios(rescore.pooled_counts(list(counts.values())))["iou_edited"]
        if counts
        else None
    )
    full_ok = (
        not bad
        and full_pooled_iou is not None
        and pooled is not None
        and abs(pooled - float(full_pooled_iou)) <= TOLERANCE
    )
    return {
        "ok": bool(full_ok),
        "images": len(rows),
        "not_reproduced": bad,
        "pooled_iou_recovered": pooled,
        "pooled_iou_block": full_pooled_iou,
        "counts": counts,
    }


def p3b(
    trufor_records: Sequence[Mapping[str, Any]],
    our_rows: Sequence[Mapping[str, Any]],
    sizes: Mapping[str, tuple[int, int]],
    *,
    our_full: Mapping[str, Any] | None = None,
    trufor_auc: Any = None,
) -> dict[str, Any]:
    """P3b on TruFor's scored uids: image level (exact) and, when the recovery reproduces our
    17d block, the tampered-pixel metrics over unflagged masks; else PENDING."""
    uids = [r["uid"] for r in trufor_records]
    ours_by = {str(r["uid"]): r for r in our_rows}
    missing = [u for u in uids if u not in ours_by]
    out: dict[str, Any] = {
        "subset_images": len(uids),
        "trufor": {"image": _image_level(trufor_records)},
    }
    tru_px = [r for r in trufor_records if "mask" in r and not r.get("mask_aspect_mismatch")]
    out["trufor"]["tampered_pixels"] = counts_metrics(_record_counts(tru_px))
    full = dict(our_full or {})
    if missing:
        out["ours"] = {
            "status": "PENDING",
            "reason": f"{len(missing)} scored uids not in our rows",
            "missing": missing[:20],
        }
    else:
        out["ours"] = {"image": _image_level([ours_by[u] for u in uids])}
        rec = recovered_p3b_counts(
            our_rows, sizes, (full.get("tampered_pixels") or {}).get("iou_edited")
        )
        check = {k: v for k, v in rec.items() if k != "counts"}
        check["not_reproduced"] = check["not_reproduced"][:20]
        out["ours"]["recovery_check"] = check
        if rec["ok"]:
            px = [rec["counts"][r["uid"]] for r in tru_px if r["uid"] in rec["counts"]]
            if len(px) == len(tru_px):
                out["ours"]["tampered_pixels"] = counts_metrics(px)
            else:
                out["ours"]["tampered_pixels"] = {"status": "PENDING", "reason": NO_COUNTS}
        else:
            out["ours"]["tampered_pixels"] = {"status": "PENDING", "reason": NOT_REPRODUCED}
    out["ours_full_set"] = full
    out["auc"] = {
        "trufor_subset": trufor_auc,
        "ours_full_set": (full.get("tampered_pixels") or {}).get("auc_pixel"),
        "label": AUC_LABEL,
    }
    return out
