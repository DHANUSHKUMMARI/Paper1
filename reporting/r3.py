"""R3: SIDA-7B on our images (post hoc; ANALYSIS_PLAN amendments of 25 Dec 2026), from notebook 35's
and 35b's files in ``runs/r3``.

Descriptive, like TruFor and R2 (no tests, no decision rule):
- **Fidelity:** the authors' ``test()`` on the 2,000-image SID-Set test subset against the SIDA
  paper, with the pre-registered limits; the block was carried over a code-hash change after an
  identical CPU re-check, and that label travels with it.
- **Part A, P3 (BR-Gen, 6,000; and the 4,800 of the unseen editors) and P2 (the 1,948):** pooled
  edited IoU of SIDA (gated: its mask counts only when its verdict is "tampered", the main reading;
  mask always: the upper bound) and of ours (unified, seed 42; gated by our own verdict "edited",
  and as pre-registered, the mask whatever the verdict), paired on the same images: gated vs gated
  and mask always vs ungated. Bootstrap 10,000, seed 42; the unit is the image for P2 and the BR-Gen
  source image for P3. Also the share of these edited images each model calls edited.
- **P3b (SID-Set, 6,000):** SIDA's block values; ours is not paired here.
- **Part B:** its status ("not run (budget)") and why.

A per-image CSV is used only if it reproduces its block's pooled values (P2 exactly, from its
counts; P3 within REBUILD_TOL, from counts rebuilt out of its per-image IoU and area shares with
our image sizes, since that CSV stores no counts). Our rows are read only as the Phase C checks
accepted them (notebook 20 passes them in). Each part is PENDING on its own.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reporting import registry, stats

NAME = "SIDA-7B"
LABEL = "SIDA-7B, released weights, not retrained; post hoc (R3, 25 Dec 2026)"
RESULT = "r3_sida.json"
PARTB = "r3_partb.json"
BLOCKS = {"fidelity": "r3_fidelity", "p3": "r3_p3", "p2": "r3_p2", "p3b": "r3_p3b"}
HEADS = {"sida": "mask always", "sida_gated": "gated"}
SEEN_EDITOR = "SDXL"  # a training editor: left out of BR-Gen's unseen-editor part
REBUILD_TOL = 2e-4  # P3 counts rebuilt from rounded per-image shares
EXACT_TOL = 1e-9
PARTS = {  # the labels of the full sets (a subset is labelled by part_label)
    "p3": "P3 BR-Gen, all 6,000",
    "p3u": "P3 BR-Gen, unseen editors (4,800)",
    "p2": "P2 rest, 1,948",
}
COMPARISONS = {"gated": ("sida_gated", True), "mask always": ("sida", False)}


def _load(path: Path, res: dict[str, Any]) -> Any:
    if not path.is_file():
        return registry.pending(path.name)
    sha = registry.sha256(path)
    res["inputs"][path.name] = {"file": str(path), "sha256": sha}
    return {"data": json.loads(path.read_text()), "file": path.name, "sha256": sha}


def _csv(path: Path, res: dict[str, Any]) -> Any:
    if not path.is_file():
        return registry.pending(path.name)
    res["inputs"][path.name] = {"file": str(path), "sha256": registry.sha256(path)}
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _pooled(counts: Sequence[Sequence[int]]) -> float | None:
    tp = sum(c[0] for c in counts)
    den = sum(c[0] + c[1] + c[2] for c in counts)
    return tp / den if den else None


def counts_direct(rows: Sequence[Mapping[str, str]]) -> dict[str, tuple[int, int, int]]:
    return {r["uid"]: (int(r["tp"]), int(r["fp"]), int(r["fn"])) for r in rows}


def counts_rebuilt(
    rows: Sequence[Mapping[str, str]], pixels: Mapping[str, Any]
) -> dict[str, tuple[int, int, int]]:
    """TP / FP / FN from a per-image record's IoU and its true and predicted area shares, with the
    image's pixel count (the P3 CSV stores no counts)."""
    out = {}
    for r in rows:
        n = int(pixels[r["uid"]])
        gt = float(r["px_share"] or 0) * n
        pred = float(r["px_pred_share"] or 0) * n
        iou = float(r["px_iou"] or 0)
        tp = iou * (gt + pred) / (1 + iou) if gt + pred > 0 else 0.0
        out[r["uid"]] = (round(tp), round(pred - tp), round(gt - tp))
    return out


def _ours_counts(r: Mapping[str, Any], gated: bool) -> tuple[int, int, int]:
    if gated and r["label_pred"] != "edited":
        return (0, 0, int(r["gt_pixels"]))  # an "authentic" verdict shows no mask
    return (int(r["tp"]), int(r["fp"]), int(r["fn"]))


def _block_iou(block: Mapping[str, Any], head: str, kind: str, part: str) -> float:
    return float(block["heads"][head][kind][part]["iou_edited"])


def _pair(
    ours: Sequence[tuple[int, int, int]],
    sida: Sequence[tuple[int, int, int]],
    clusters: Sequence[str] | None,
    **boot: Any,
) -> dict[str, Any]:
    def stat(c: Sequence[tuple[int, int, int]]):
        return stats.pooled_pixel([x[0] for x in c], [x[1] for x in c], [x[2] for x in c], "iou")

    d = stats.paired_bootstrap_diff(stat(ours), stat(sida), len(ours), clusters=clusters, **boot)
    return {
        "images": len(ours),
        "ours": _pooled(ours),
        "sida": _pooled(sida),
        "diff": {"estimate": d["estimate"], "lo": d["lo"], "hi": d["hi"]},
        "unit": "BR-Gen source image" if clusters is not None else "image",
    }


def part_label(part: str, n: int, subset: bool) -> str:
    """A part's row label from what was scored: a budget-fallback subset (notebook 35's
    pre-registered ``p3_subset``) is never labelled as the full set."""
    if part == "p2":
        return f"P2 rest, {n:,}"
    if part == "p3":
        return (
            f"P3 BR-Gen, seeded subset of {n:,} (budget fallback)"
            if subset
            else f"P3 BR-Gen, all {n:,}"
        )
    return f"P3 BR-Gen, unseen editors ({n:,}{', subset' if subset else ''})"


def _head_counts(
    kind: str,
    block: Mapping[str, Any],
    heads: Mapping[str, Any],
    by: Mapping[str, Any],
    uids: Sequence[str],
) -> Any:
    """Per head, the counts of each image, or PENDING when a CSV lists other images or does not
    reproduce its block's pooled IoU."""
    counts = {}
    for head, rows in heads.items():
        if [r["uid"] for r in rows] != list(uids):
            return registry.pending(block["file"], f"the {head} CSV lists other images")
        if kind == "p2":
            c, tol = counts_direct(rows), EXACT_TOL
        else:
            c, tol = counts_rebuilt(rows, {u: by[u]["pixels"] for u in uids}), REBUILD_TOL
        got, ref = _pooled([c[u] for u in uids]), _block_iou(block["data"], head, kind, "all")
        if got is None or abs(got - ref) > tol:
            return registry.pending(
                block["file"], f"the {head} CSV gives IoU {got}, the block {ref}"
            )
        counts[head] = c
    return counts


def localization(
    kind: str,
    block: Any,
    heads: Mapping[str, Any],
    ours: Any,
    **boot: Any,
) -> Any:
    """The paired rows of P2 (``kind="p2"``) or P3 (``"p3"``, with its unseen-editor part), each
    part labelled from what was scored, or PENDING when a block, a CSV or our rows are missing,
    or a CSV does not reproduce its block."""
    for x in (block, ours, *heads.values()):
        if registry.is_pending(x):
            return x
    by = {str(r["uid"]): r for r in ours}
    uids = [r["uid"] for r in next(iter(heads.values()))]
    missing = [u for u in uids if u not in by]
    if missing:
        return registry.pending(
            f"rescore_counts_s42_{kind}.csv", f"{len(missing)} SIDA images not in our rows"
        )
    counts = _head_counts(kind, block, heads, by, uids)
    if registry.is_pending(counts):
        return counts
    subset = bool(block["data"].get("subset"))
    parts = (
        {"p2": uids}
        if kind == "p2"
        else {"p3": uids, "p3u": [u for u in uids if by[u]["method"] != SEEN_EDITOR]}
    )
    out: dict[str, Any] = {"parts": {}, "labels": {}, "subset": subset}
    for part, us in parts.items():
        clusters = [by[u]["cluster"] for u in us] if kind == "p3" else None
        out["labels"][part] = part_label(part, len(us), subset)
        out["parts"][part] = {
            comp: _pair(
                [_ours_counts(by[u], gated) for u in us],
                [counts[head][u] for u in us],
                clusters,
                **boot,
            )
            for comp, (head, gated) in COMPARISONS.items()
        }
    out["called"] = {
        "images": len(uids),
        "ours": sum(by[u]["label_pred"] == "edited" for u in uids) / len(uids),
        "sida": sum(r["label_pred"] == "edited" for r in heads["sida"]) / len(uids),
    }
    return out


def csv_name(block: Any, kind: str, head: str) -> str:
    """The per-image CSV a block's head names (notebook 35 records it), else the notebook's
    pattern (a missing block is PENDING either way)."""
    default = f"r3_{kind}_{head}_counts.csv"
    if registry.is_pending(block):
        return default
    return ((block["data"].get("heads") or {}).get(head) or {}).get("csv") or default


def run(r3_dir: Path, ours_p2: Any, ours_p3: Any, **boot: Any) -> dict[str, Any]:
    """``{"inputs", "hardware", "fidelity", "results": {"p2", "p3"}, "p3b", "partb"}``. ``ours_p2``
    / ``ours_p3`` are our seed-42 count rows as the Phase C checks accepted them
    (``baselines.ours_rescore``), or PENDING."""
    r3_dir = Path(r3_dir)
    res: dict[str, Any] = {"inputs": {}, "results": {}}
    result = _load(r3_dir / RESULT, res)
    res["result"] = result
    if registry.is_pending(result):
        res["hardware"] = registry.PENDING_TEXT
        res["fidelity"] = res["p3b"] = result
        res["results"] = {"p2": result, "p3": result}
    else:
        res["hardware"] = hardware(result["data"])
        res["fidelity"] = fidelity(result)
        res["p3b"] = p3b(result)
        ours = {"p2": ours_p2, "p3": ours_p3}
        for kind in ("p3", "p2"):
            block = _load(r3_dir / f"block_{BLOCKS[kind]}.json", res)
            heads = {h: _csv(r3_dir / csv_name(block, kind, h), res) for h in HEADS}
            res["results"][kind] = localization(kind, block, heads, ours[kind], **boot)
    res["partb"] = partb(_load(r3_dir / PARTB, res))
    return res


def hardware(data: Mapping[str, Any]) -> str:
    """The GPU from the session record and the precision the worker recorded (one per run)."""
    gpu = (data.get("session") or {}).get("gpu_name") or "GPU not recorded"
    fid = (data.get("results") or {}).get("r3_fidelity") or {}
    prec = ((fid.get("authors_code") or {}).get("env") or {}).get("precision")
    return f"{gpu} {prec}" if prec else f"{gpu}, precision not recorded"


def fidelity(result: Mapping[str, Any]) -> Any:
    """The fidelity block as recorded (its carry-over label too)."""
    f = (result["data"].get("results") or {}).get("r3_fidelity")
    if not f:
        return registry.pending(result["file"], "no fidelity result")
    s, a = f["setup_check"], f["authors_code"]
    carried = f.get("carried_over") or {}
    return {
        "ciou": a["ciou"] * 100,
        "class_mean_accuracy": f["authors_class_mean_accuracy"],
        "ciou_diff": s["iou_difference_points"],
        "accuracy_diff": s["class_mean_accuracy_difference_points"],
        "pass": bool(s["pass"]),
        "ciou_published": s["published"]["table3_tampered"]["iou"],
        "accuracy_published": s["published"]["table2_overall_accuracy"],
        "ciou_tolerance": s["tolerance"]["iou_points"],
        "accuracy_tolerance": s["tolerance"]["class_mean_accuracy_points"],
        "images": a["images"],
        "carried_over": carried.get("label"),
        "file": result["file"],
        "sha256": result["sha256"],
    }


def p3b(result: Mapping[str, Any]) -> Any:
    r = (result["data"].get("results") or {}).get("r3_p3b")
    if not r:
        return registry.pending(result["file"], "no P3b result")
    h, g = r["heads"]["sida"]["p3b"], r["heads"]["sida_gated"]["p3b"]
    return {
        "images": h["images"],
        "acc": h["acc"],
        "macro_f1": h["macro_f1"],
        "tampered_iou_gated": g["tampered_pixels"]["iou_edited"],
        "tampered_iou_mask_always": h["tampered_pixels"]["iou_edited"],
        "tampered_images": h["tampered_pixels"]["images"],
        "file": result["file"],
        "sha256": result["sha256"],
    }


def partb(rec: Any) -> Any:
    if registry.is_pending(rec):
        return rec
    d = rec["data"]
    plan = d.get("plan") or {}
    return {
        "status": d.get("status"),
        "described": (d.get("counts") or {}).get("described"),
        "images": (d.get("list") or {}).get("images"),
        "seconds_per_image": plan.get("seconds_per_image"),
        "projected_r3_total_cu": plan.get("projected_r3_total_cu"),
        "cap_cu": plan.get("cap_cu"),
        "file": rec["file"],
        "sha256": rec["sha256"],
    }
