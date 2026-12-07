"""P2 / P3 rescore (notebook 17e): per-image pixel counts for the pooled-IoU bootstrap CIs.

The Phase C main run (notebook 17) saved only pooled P2 / P3 pixel metrics, so the CIs of
``docs/ANALYSIS_PLAN.md`` section 2 (resample images, recompute pooled IoU from the summed TP/FP/FN
of the resampled images) could not be computed. Notebook 17e scores the same checkpoints on the
same verified tars with the same code path and writes one row of counts per image.

The counts are used only if they **reproduce the main run exactly**: the same number of images and
the same pooled edited IoU as the main run's block (to ``TOLERANCE``, i.e. the same integers).
Otherwise the CIs stay PENDING. Nothing here changes a rule, gate or threshold.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from eviground.data import brgen
from eviground.eval import phasec

TOLERANCE = 1e-12  # pooled IoU from the same integer counts is the same float
COUNTS = ("tp", "fp", "fn", "tn", "pixels", "gt_pixels")
HELDOUT = ("ho_tp", "ho_fp", "ho_fn", "ho_tn")
SEEN_EDITOR = "SDXL"  # P3: the BR-Gen method that is also a training editor (phasec.p3_summary)


def p2_rows(edited: Iterable[Mapping[str, Any]], head: str = "model") -> list[dict[str, Any]]:
    """One row per P2 image from ``runner.diagnosis_pass(...)['edited']``: the counts of ``head``
    and, where present, the held-out-editor counts."""
    out = []
    for r in edited:
        c = r["heads"][head]
        row = {"uid": r["uid"], "base_type": r.get("base_type") or "",
               "label_pred": r["labels"][head], **{k: int(c[k]) for k in COUNTS}}  # fmt: skip
        if all(k in c for k in HELDOUT):
            row.update({k: int(c[k]) for k in HELDOUT})
        out.append(row)
    return out


def p3_rows(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per BR-Gen image from ``phasec.score``: method, region, source, the source image's
    id (the P3 bootstrap cluster) and the counts. Records without pixel counts are refused."""
    out = []
    for r in records:
        if "mask" not in r:
            raise ValueError(f"{r['uid']}: no pixel counts (no mask)")
        parts = phasec.brgen_parts(r["uid"])
        sid = brgen.source_id(r["uid"])
        if sid is None:
            raise ValueError(f"{r['uid']}: not a BR-Gen forged file")
        c = r["mask"]
        # the cluster: one source image, whatever the method and region
        out.append({
            "uid": r["uid"], **parts, "source_id": sid, "cluster": f"{parts['source']}/{sid}",
            "label_pred": r["label_pred"], **{k: int(c[k]) for k in COUNTS},
        })  # fmt: skip
    return out


def pooled_iou(rows: Sequence[Mapping[str, Any]], prefix: str = "") -> float | None:
    """Edited-class IoU from the summed counts (``tiled.pooled``'s ``iou_edited``)."""
    tp, fp, fn = (sum(int(r[prefix + k]) for r in rows) for k in ("tp", "fp", "fn"))
    return tp / (tp + fp + fn) if tp + fp + fn else None


def unseen(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """P3 rows of the four methods that are not training editors."""
    return [r for r in rows if r["method"] != SEEN_EDITOR]


def main_csv_name(seed: int, kind: str) -> str:
    """The main run's per-image CSV of a seed's P2 / P3 block (notebook 17 ``write_rows``)."""
    return f"{kind}_unified_s{seed}_seed42.csv"


RATIOS = ("iou_edited", "f1_pooled", "pixel_acc", "fp_share_of_pixels", "fn_share_of_edited")


def pooled_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Summed TP / FP / FN / TN of ``rows`` (integers)."""
    return {k: sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn", "tn")}


def ratios(c: Mapping[str, int]) -> dict[str, float | None]:
    """The pooled ratios the main run saved (``tiled.pooled``), from integer counts."""
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    n = tp + fp + fn + tn
    return {
        "iou_edited": tp / (tp + fp + fn) if tp + fp + fn else None,
        "f1_pooled": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "pixel_acc": (tp + tn) / n if n else None,
        "fp_share_of_pixels": fp / n if n else None,
        "fn_share_of_edited": fn / (tp + fn) if tp + fn else None,
    }


def recovered_counts(summary: Mapping[str, Any], n: int) -> dict[str, int] | None:
    """The main run's integer TP / FP / FN / TN, recovered from its saved ratios and the total
    pixel count ``n`` of the same images (the main blocks saved ratios, not counts). None when a
    ratio is missing or the recovered counts do not reproduce every saved ratio."""
    try:
        keys = ("iou_edited", "pixel_acc", "fp_share_of_pixels")
        iou, acc, fps = (float(summary[k]) for k in keys)
    except (KeyError, TypeError, ValueError):
        return None
    fp = round(fps * n)
    tp_tn = round(acc * n)
    fn = n - tp_tn - fp
    tp = round(iou * (fp + fn) / (1 - iou)) if iou < 1 else None
    if tp is None or min(tp, fp, fn) < 0 or tp > tp_tn:
        return None
    c = {"tp": tp, "fp": fp, "fn": fn, "tn": tp_tn - tp}
    back = ratios(c)
    for k in RATIOS:
        ref = summary.get(k)
        if ref is None or back[k] is None or abs(back[k] - float(ref)) > TOLERANCE:
            return None
    return c


def _check(name: str, rows: Sequence[Mapping[str, Any]], ref: Mapping[str, Any]) -> dict[str, Any]:
    """One pooled comparison: image count, every saved ratio to ``TOLERANCE`` and the integer
    counts (recovered from the main run's ratios) all equal."""
    got_c = pooled_counts(rows)
    got = ratios(got_c)
    main_c = recovered_counts(ref, sum(got_c.values()))
    n_ref = ref.get("images")
    ratio_ok = all(
        isinstance(ref.get(k), (int, float)) and got[k] is not None
        and abs(got[k] - ref[k]) <= TOLERANCE for k in RATIOS
    )  # fmt: skip
    ref_iou = ref.get("iou_edited")
    diff = None if got["iou_edited"] is None or not isinstance(ref_iou, (int, float)) \
        else got["iou_edited"] - ref_iou  # fmt: skip
    deltas = None if main_c is None else {k: got_c[k] - main_c[k] for k in got_c}
    ok = ratio_ok and len(rows) == n_ref and deltas is not None and not any(deltas.values())
    return {"metric": name, "rescore": got["iou_edited"], "main_run": ref_iou, "diff": diff,
            "images": len(rows), "main_run_images": n_ref, "counts": got_c,
            "main_run_counts": main_c, "count_deltas": deltas, "match": bool(ok)}  # fmt: skip


def _labels(cell: Any) -> Any:
    """The ``labels`` cell of a main-run P2 CSV (a JSON dict) -> the model head's label."""
    if isinstance(cell, str) and cell.startswith("{"):
        return json.loads(cell).get("model")
    return cell.get("model") if isinstance(cell, Mapping) else cell


def image_counts(main_row: Mapping[str, Any], pixels: int) -> tuple[int, int, int] | None:
    """One image's TP / FP / FN from the main run's P3 CSV row: ``px_share`` = (tp + fn) / pixels,
    ``px_pred_share`` = (tp + fp) / pixels and ``px_iou`` (``tiled.per_image``), with ``pixels``
    the image's H x W (checked against the staged file). None when a value is missing."""
    try:
        share, pred_share = float(main_row["px_share"]), float(main_row["px_pred_share"])
    except (KeyError, TypeError, ValueError):
        return None
    gt, pred = round(share * pixels), round(pred_share * pixels)
    iou_cell = main_row.get("px_iou")
    if iou_cell in ("", None):
        return (0, 0, 0) if gt == pred == 0 else None
    iou = float(iou_cell)
    # the IoU is TP over the union (gt + pred - TP); solved for TP
    tp = round(iou * (gt + pred) / (1 + iou))
    return tp, pred - tp, gt - tp


def _p3_image_matches(row: Mapping[str, Any], main_row: Mapping[str, Any]) -> bool:
    """The rescore's TP / FP / FN of one P3 image equal those recovered from the main run's row,
    and its edited IoU equals the main run's to ``TOLERANCE``."""
    tp, fp, fn = (int(row[k]) for k in ("tp", "fp", "fn"))
    if image_counts(main_row, int(row["pixels"])) != (tp, fp, fn):
        return False
    ref = main_row.get("px_iou")
    iou = tp / (tp + fp + fn) if tp + fp + fn else None  # tiled.per_image's IoU
    if iou is None or ref in ("", None):
        return iou is None and ref in ("", None)
    return abs(iou - float(ref)) <= TOLERANCE


def per_image_check(kind: str, rows: Sequence[Mapping[str, Any]],
                    main_rows: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:  # fmt: skip
    """Image ids and per-image values against the main run's CSV: P2 the model's label per image
    (the main run saved no P2 per-image counts); P3 each image's TP / FP / FN exactly (recovered
    by :func:`image_counts`) and its edited IoU to ``TOLERANCE``. ``differing`` counts images
    missing on either side or with another value."""
    if main_rows is None:
        return {"available": False, "match": False}
    mine = {str(r["uid"]): r for r in rows}
    theirs = {str(r["uid"]): r for r in main_rows}
    only_rescore = sorted(set(mine) - set(theirs))
    only_main = sorted(set(theirs) - set(mine))
    bad = []
    for uid in sorted(set(mine) & set(theirs)):
        a, b = mine[uid], theirs[uid]
        if kind == "p2":
            same = str(a["label_pred"]) == str(_labels(b.get("labels")))
        else:
            same = _p3_image_matches(a, b)
        if not same:
            bad.append(uid)
    differing = len(only_rescore) + len(only_main) + len(bad)
    return {"available": True, "only_rescore": len(only_rescore), "only_main_run": len(only_main),
            "value_differs": len(bad), "differing": differing,
            "examples": (only_rescore + only_main + bad)[:10], "match": differing == 0}  # fmt: skip


def reproduce(kind: str, rows: Sequence[Mapping[str, Any]], main_block: Mapping[str, Any],
              main_rows: Sequence[Mapping[str, Any]] | None = None) -> dict:  # fmt: skip
    """Do the rescore counts reproduce the main run's block? ``kind`` 'p2' compares all images
    (``p2.all``); 'p3' compares all images and the unseen methods (``p3.all``,
    ``p3.unseen_methods``). Each check needs the same image count, every saved pooled ratio to
    ``TOLERANCE`` and identical integer TP / FP / FN / TN. With ``main_rows`` (the main run's
    per-image CSV) the image ids and per-image values are compared too. ``reproduces`` is True
    only when every check matches."""
    if kind == "p2":
        checks = [_check("p2.all", rows, main_block.get("p2", {}).get("all", {}))]
    elif kind == "p3":
        p3 = main_block.get("p3", {})
        un = p3.get("unseen_methods", {})
        checks = [_check("p3.all", rows, p3.get("all", {})),
                  _check("p3.unseen_methods", unseen(rows), un)]  # fmt: skip
    else:
        raise ValueError(kind)
    out: dict[str, Any] = {"checks": checks}
    ok = all(c["match"] for c in checks)
    if main_rows is not None:
        out["per_image"] = per_image_check(kind, rows, main_rows)
        ok = ok and out["per_image"]["match"]
    out["reproduces"] = ok
    return out


def diff_report(result: Mapping[str, Any]) -> str:
    """A short printout of where a rescore differs from the main run."""
    lines = []
    for c in result["checks"]:
        lines.append(f"{c['metric']}: dIoU {c['diff']} | images {c['images']} vs "
                     f"{c['main_run_images']} | count deltas {c['count_deltas']} | "
                     f"{'MATCH' if c['match'] else 'NO MATCH'}")  # fmt: skip
    pt = result.get("pixel_totals_match_images")
    if pt:
        lines.append(f"pixel totals vs image H x W: {pt['mismatched']} of {pt['rows']} rows differ"
                     f"{'' if pt['match'] else '; e.g. ' + str(pt['examples'][:3])}")  # fmt: skip
    pi = result.get("per_image")
    if pi and pi.get("available"):
        lines.append(f"per image: {pi['differing']} differing (only rescore {pi['only_rescore']}, "
                     f"only main run {pi['only_main_run']}, value differs {pi['value_differs']}); "
                     f"e.g. {pi['examples'][:3]}")  # fmt: skip
    return "\n".join(lines)


def run_with_pilot(
    order: Sequence[Any], run_one: Callable[[Any], Mapping[str, Any] | None]
) -> dict[str, Any]:
    """The pilot rule of notebook 17e (Dhanush, 7 Dec 2026): ``order[0]`` runs first; the other
    blocks run only if its result exists and reproduces the main run exactly. Otherwise nothing
    else runs (and no more compute is spent)."""
    first = run_one(order[0])
    ok = bool(first) and bool(first.get("reproduce", {}).get("reproduces"))
    if not ok:
        why = "the pilot does not reproduce" if first else "the pilot block failed or was skipped"
        return {"pilot": order[0], "pilot_reproduces": False, "ran": [order[0]], "stopped": why}
    for b in order[1:]:
        run_one(b)
    return {"pilot": order[0], "pilot_reproduces": True, "ran": list(order), "stopped": None}


def pixel_totals(rows: Sequence[Mapping[str, Any]], sizes: Mapping[str, tuple[int, int]]) -> dict:
    """Each row's TP + FP + FN + TN and ``pixels`` against H × W of its image, read from the
    staged file (``sizes``: uid -> (H, W); the tar is the main run's, by SHA-256). This total does
    not come from the rescore's scoring, so counts scaled by a common factor are caught even when
    every pooled ratio still matches (Codex, PR #100)."""
    bad = []
    for r in rows:
        uid = str(r["uid"])
        h, w = sizes.get(uid, (None, None))
        total = sum(int(r[k]) for k in ("tp", "fp", "fn", "tn"))
        if h is None or not total == int(r["pixels"]) == h * w:
            bad.append(uid)
    return {"rows": len(rows), "mismatched": len(bad), "examples": bad[:10],
            "match": not bad and bool(rows)}  # fmt: skip
