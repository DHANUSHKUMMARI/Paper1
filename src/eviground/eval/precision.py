"""Stage 3P: float32 against bfloat16 on the final models, L4 (Dhanush, 30 Dec 2026; cap 1.0 CU).

bfloat16 stays the main record. Fixed here and in notebook 39 before the run:

- **Images:**
  - the frozen ``T4_parity`` sample (300 edited and 300 real validation images, notebook 17b),
    unified model;
  - a seeded P1 subset, :func:`p1_sample`: per GenImage generator, the 32 real and 32 generated
    images of the frozen 20,000-image P1 test subset with the lowest SHA-256 of
    ``"42:" + uid`` (512 images), scored with the unified and the detection-protocol model.
- **Reported:** verdict agreement; median and largest |ΔP(class)|; pooled edited IoU on the
  parity edited images; P1 mean accuracy over the 8 generators (real against non-real,
  ``cp4.p1_table``); all for both precisions, with the differences.
- **Stop rule:** if float32 and bfloat16 differ by more than :data:`STOP_DIFF` in P1 mean
  accuracy (either model) or in pooled edited IoU, the result says STOP, and no later run starts
  before Dhanush has seen it.
- **Per-tile class scores** are saved for every image (ANALYSIS_PLAN Stage 2, A6).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from eviground.eval import cp4
from eviground.eval.tiled import Item, TiledEvaluator, mask_record

PRECISIONS = ("bf16", "fp32")
STOP_DIFF = 0.01
P1_PER_CLASS = 32  # per generator and label
SEED = 42
CLASSES = ("real", "generated", "edited")


def p1_sample(
    rows: Iterable[Mapping[str, Any]], per_class: int = P1_PER_CLASS, seed: int = SEED
) -> list[str]:
    """Per generator and label, the ``per_class`` uids with the lowest SHA-256 of ``seed:uid``."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in rows:
        groups[(str(r["generator"]), str(r["label"]))].append(str(r["uid"]))
    key = lambda u: hashlib.sha256(f"{seed}:{u}".encode()).hexdigest()  # noqa: E731
    out: list[str] = []
    for g in sorted(groups):
        out += sorted(groups[g], key=key)[:per_class]
    return sorted(out)


def list_sha256(uids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(uids)).encode()).hexdigest()


def score(
    predict: Callable, items: Iterable[Item], device: torch.device, head: str = "model"
) -> list[dict[str, Any]]:
    """One record per image: label, generator, image-level probabilities and verdict (max over
    tiles for P(edited), as in every run), the per-tile class probabilities with their boxes,
    and, for an image with a mask, the pixel counts at threshold 0.5."""
    out: list[dict[str, Any]] = []

    def on_image(item: Item, res: Mapping[str, Mapping[str, Any]]) -> None:
        r = res[head]
        probs = {c: float(r["probs"][c]) for c in CLASSES}
        rec: dict[str, Any] = {
            "uid": item.uid,
            "label": item.meta.get("label"),
            "generator": item.meta.get("generator"),
            "probs": probs,
            "p_real": probs["real"],
            "label_pred": r["label"],
            "tiles": r["tiles"],
            "tile_probs": np.round(r["tile_probs"], 6).tolist(),
            "boxes": [list(map(int, b)) for b in r["boxes"]],
        }
        if item.mask is not None and item.mask.any():
            m = mask_record(r["prob_map"], item.mask)
            rec["counts"] = {k: m[k] for k in ("tp", "fp", "fn", "tn")}
        out.append(rec)

    ev = TiledEvaluator(predict, on_image, device=device, want_maps=True)
    for it in items:
        ev.add(it)
    ev.close()
    return sorted(out, key=lambda r: r["uid"])


def pooled_iou(records: Sequence[Mapping[str, Any]]) -> float | None:
    c = [r["counts"] for r in records if "counts" in r]
    if not c:
        return None
    tp, fp, fn = (sum(x[k] for x in c) for k in ("tp", "fp", "fn"))
    return tp / (tp + fp + fn) if tp + fp + fn else None


def p1_accuracy(records: Sequence[Mapping[str, Any]], name: str) -> float | None:
    """P1 mean accuracy over generators (``cp4.p1_table``: real against non-real, 1 − P(real))."""
    recs = [{**r, "head": name, "version": "raw"} for r in records if r.get("generator")]
    if not recs:
        return None
    return cp4.p1_table(recs)[name]["raw"]["mean_acc"]


METRICS = {"parity": ("pooled_iou",), "p1": ("p1_mean_acc",)}


def compare(
    a: Sequence[Mapping[str, Any]],
    b: Sequence[Mapping[str, Any]],
    name: str,
    metrics: Sequence[str] = ("pooled_iou", "p1_mean_acc"),
) -> dict[str, Any]:
    """bf16 records ``a`` against fp32 records ``b`` of the same images and model; ``metrics``
    are the set's gated metrics (:data:`METRICS`)."""
    ba = {r["uid"]: r for r in a}
    bb = {r["uid"]: r for r in b}
    if set(ba) != set(bb):
        raise ValueError(f"{name}: the two precisions scored different images")
    uids = sorted(ba)
    agree = sum(ba[u]["label_pred"] == bb[u]["label_pred"] for u in uids)
    diffs = {
        c: np.array([abs(ba[u]["probs"][c] - bb[u]["probs"][c]) for u in uids]) for c in CLASSES
    }
    out: dict[str, Any] = {
        "images": len(uids),
        "verdict_agreement": agree / len(uids) if uids else None,
        "verdicts_differing": len(uids) - agree,
        "abs_diff": {
            c: {"median": float(np.median(d)), "max": float(d.max())} for c, d in diffs.items()
        },
    }
    fns = {"pooled_iou": pooled_iou, "p1_mean_acc": lambda r: p1_accuracy(r, name)}
    for key in metrics:
        va, vb = fns[key](a), fns[key](b)
        if va is None or vb is None:
            continue
        out[key] = {"bf16": va, "fp32": vb, "fp32_minus_bf16": vb - va}
    # "more than 0.01", compared at 9 decimals so float error cannot turn exactly 0.01 into a stop
    out["stop"] = any(
        round(abs(out[k]["fp32_minus_bf16"]), 9) > STOP_DIFF
        for k in ("pooled_iou", "p1_mean_acc")
        if k in out
    )
    return out


def verdict(comparisons: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """STOP if any comparison crossed the rule; the parts that did, by name."""
    crossed = sorted(n for n, c in comparisons.items() if c.get("stop"))
    return {"stop": bool(crossed), "crossed": crossed, "rule": f"|fp32 - bf16| > {STOP_DIFF}"}


# ---- the cause test (ANALYSIS_PLAN, 30 Dec 2026 evening) ----

# setting -> (network autocast for runner.set_amp_dtype, ForensicViews.eval_precision)
# settings 1 and 2: the views followed the network ("inherit") when notebook 43 ran
CAUSE_SETTINGS = {
    "bf16_views_bf16_net": ("bf16", "bf16"),  # notebook 39's bf16 record
    "fp32_views_fp32_net": ("fp32", "fp32"),  # notebook 39's fp32 record
    "fp32_views_bf16_net": ("bf16", "fp32"),
    "bf16_views_fp32_net": ("fp32", "bf16"),  # the key setting
}
KEY_SETTING = "bf16_views_fp32_net"
STORED = {"bf16_views_bf16_net": "bf16", "fp32_views_fp32_net": "fp32"}
REPRO_PER_LABEL = 4  # re-scored images per model and label, in the two stored settings
REPRO_TOL = 0.01


def repro_uids(records: Sequence[Mapping[str, Any]], per_label: int = REPRO_PER_LABEL) -> list[str]:
    """The first ``per_label`` generated and the first ``per_label`` real images, in list order."""
    out: list[str] = []
    for lab in ("generated", "real"):
        out += [r["uid"] for r in records if r["label"] == lab][:per_label]
    return out


def reproduces(
    new: Sequence[Mapping[str, Any]], stored: Sequence[Mapping[str, Any]], tol: float = REPRO_TOL
) -> dict[str, Any]:
    """Re-scored records against the stored ones: same verdict, and every class probability
    within ``tol``."""
    old = {r["uid"]: r for r in stored}
    worst, wrong, diffs = 0.0, [], []
    for r in new:
        o = old[r["uid"]]
        d = max(abs(r["probs"][c] - o["probs"][c]) for c in CLASSES)
        if r["label_pred"] != o["label_pred"]:
            wrong.append(r["uid"])
        if r["label_pred"] != o["label_pred"] or round(d, 9) > tol:
            diffs.append(
                {
                    "uid": r["uid"],
                    "max_abs_prob_diff": d,
                    "stored": o["label_pred"],
                    "now": r["label_pred"],
                    "probs_stored": o["probs"],
                    "probs_now": r["probs"],
                }
            )
        worst = max(worst, d)
    return {"images": len(new), "verdicts_differing": wrong, "max_abs_prob_diff": worst,
            "pass": not diffs, "differences": diffs}  # fmt: skip


def cause_summary(
    records: Sequence[Mapping[str, Any]], bf16: Sequence[Mapping[str, Any]], name: str
) -> dict[str, Any]:
    """One setting's records against the bf16 record of the same model and images: mean P1
    accuracy (``cp4.p1_table``), generated recall (1 − P(real) ≥ 0.5), changed verdicts and
    verdict agreement, and the same accuracy and recall per generator."""
    ref = {r["uid"]: r for r in bf16}
    if {r["uid"] for r in records} != set(ref):
        raise ValueError(f"{name}: not the bf16 record's images")
    tab = cp4.p1_table([{**r, "head": name, "version": "raw"} for r in records])[name]["raw"]
    gen = [r for r in records if r["label"] == "generated"]
    changed = sum(r["label_pred"] != ref[r["uid"]]["label_pred"] for r in records)
    return {
        "images": len(records),
        "p1_mean_acc": tab["mean_acc"],
        "generated_recall": float(np.mean([1 - r["p_real"] >= 0.5 for r in gen])) if gen else None,
        "verdicts_changed_vs_bf16": changed,
        "agreement_with_bf16": 1 - changed / len(records),
        "per_generator": {
            g: {"acc": v["acc"], "generated_recall": v["acc_generated"]}
            for g, v in tab["per_generator"].items()
        },
    }


def cause_verdict(
    summaries: Mapping[str, Mapping[str, Mapping[str, Any]]], tol: float = STOP_DIFF
) -> dict[str, Any]:
    """``summaries[model][setting]``. PASS if, in the key setting, mean P1 accuracy is within
    ``tol`` of the bf16 record for every model."""
    gaps = {
        m: s[KEY_SETTING]["p1_mean_acc"] - s["bf16_views_bf16_net"]["p1_mean_acc"]
        for m, s in summaries.items()
    }
    ok = all(round(abs(g), 9) <= tol for g in gaps.values())
    rule = f"|key - bf16| <= {tol} for every model"
    return {"key_setting": KEY_SETTING, "rule": rule, "key_minus_bf16": gaps, "pass": ok}


def cause_reading(
    summaries: Mapping[str, Mapping[str, Mapping[str, Any]]], tol: float = STOP_DIFF
) -> dict[str, Any]:
    """How the four settings are read, per model (fixed before the run): "the views explain the
    drop" when setting 4 stays within ``tol`` of the bf16 record and setting 3 falls to within
    ``tol`` of the fp32 record; "partly explained" when exactly one holds; "cause not
    established" when neither does."""
    out = {}
    for m, s in summaries.items():
        acc = {k: v["p1_mean_acc"] for k, v in s.items()}
        d4 = acc[KEY_SETTING] - acc["bf16_views_bf16_net"]
        d3 = acc["fp32_views_bf16_net"] - acc["fp32_views_fp32_net"]
        a, b = round(abs(d4), 9) <= tol, round(abs(d3), 9) <= tol
        if a and b:
            reading = "the views explain the drop"
        elif a or b:
            reading = "partly explained"
        else:
            reading = "cause not established"
        out[m] = {
            "reading": reading,
            "setting4_minus_bf16": d4,
            "setting3_minus_fp32": d3,
            "setting4_within_bf16": a,
            "setting3_within_fp32": b,
            "accuracy": acc,
        }
    return out
