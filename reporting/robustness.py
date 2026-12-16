"""Notebook 20: our models' P4 (Chameleon), P5 (robustness) and CC from the Phase C stage B blocks.

ANALYSIS_PLAN amendment of 16 Dec 2026: P5 is reported as pre-registered and run on 3 Dec 2026 (the
frozen half-size P5 subset, the levels of ``eval/perturb.py``), descriptive only: no tests, no
Holm. Section 2's bootstrap (10,000 resamples, seed 42, the image as unit) gives the 95% CIs where
the per-image CSV allows them:

- P4 accuracy of both heads, and P5 accuracy of the detection model on the GenImage part, from
  each image's P(real) (the CSV must reproduce its block's summary exactly, or it is PENDING);
- P5 image-level edited accuracy of the unified model on the DiffSeg30k part, from each image's
  verdict (same check).

The main run's P5 CSV keeps per-image IoU / F1 but no TP / FP / FN counts (as P2 / P3 before the
17e rescore), so the pooled pixel metrics are point values from the block, without a CI. CC is
reported as its block's counts and share. Every block must come from the Phase C main run (the
code hash and hardware of ``phase_c_stats.run``), and the P5 blocks must carry the pre-registered
levels.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eviground.eval import perturb, phasec
from reporting import baselines, registry, stats

BLOCKS = ("p4", "p5_det", "p5_uni", "cc")
CONDITIONS = tuple(c for c, _, _ in perturb.iter_conditions())
# block -> (head, part of the P5 subset)
P5 = {"p5_det": ("detection", "genimage"), "p5_uni": ("unified", "diffseg30k")}
P4_HEADS = ("unified", "detection")
P4_POINT = ("real_recall", "fake_recall", "ap")
P5_DET_POINT = ("ap",)
P5_UNI_POINT = ("iou_edited", "f1_pooled", "auc_pixel", "mean_f1_per_image")
CC_GROUPS = ("all", "edited_images_only", "all_incl_flagged")
CC_KEYS = ("regions", "scored", "passed", "cc")
NOT_MAIN = "not from the Phase C main run (code or hardware)"


def _provenance_problem(block: Mapping[str, Any], main: Mapping[str, Any]) -> str | None:
    ref = main.get("hardware") or {}
    code = (block.get("_provenance") or {}).get("code")
    if registry.hardware(block) != ref.get("hardware") or code != ref.get("code"):
        return NOT_MAIN
    return None


def _levels_problem(block: Mapping[str, Any]) -> str | None:
    got = {k: [float(x) for x in v] for k, v in (block.get("levels") or {}).items()}
    want = {k: [float(x) for x in v] for k, v in perturb.LEVELS.items()}
    return None if got == want else f"levels {got} are not the pre-registered {want}"


def _rows(phase_c: Path, block: Mapping[str, Any], res: dict[str, Any]) -> Any:
    fname = block.get("csv")
    if not isinstance(fname, str):
        return registry.pending(Path(block["_file"]).name, "no per-image CSV named")
    path = Path(phase_c) / fname
    rows = registry.read_csv(path)
    if registry.is_pending(rows):
        return rows
    sha = registry.sha256(path)
    if block.get("csv_sha256") and block["csv_sha256"] != sha:
        return registry.pending(fname, baselines.CSV_SHA_DIFFERS)
    res["inputs"][fname] = {"file": str(path), "sha256": sha}
    return rows


def _acc_ci(correct: np.ndarray, **boot: Any) -> dict[str, Any]:
    return stats.bootstrap_ci(baselines.mean_stat(correct), int(correct.size), **boot)


def _source(block: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "file": Path(block["_file"]).name,
        "sha256": block["_sha256"],
        "hardware": registry.hardware(block),
        "code": ((block.get("_provenance") or {}).get("code") or {}).get("src", ""),
    }


# ---- P4 ------------------------------------------------------------------------------------


def p4(phase_c: Path, main: Mapping[str, Any], block: Any, res: dict[str, Any], **boot: Any) -> Any:
    """Per head: accuracy with its CI, real / fake recall and AP from the block. The rows are
    ``baselines.ours_p4`` (main-run provenance; the CSV recomputes the block exactly)."""
    if registry.is_pending(block):
        return block
    rows = baselines.ours_p4(phase_c, main, res)
    if registry.is_pending(rows):
        return rows
    out: dict[str, Any] = {"csv": block["csv"], "heads": {}}
    for head in P4_HEADS:
        d = baselines.p4_arrays(rows, head)
        ref = block[head]
        out["heads"][head] = {
            "images": int(d["uid"].size),
            "acc": {"value": ref["acc"], "ci": _acc_ci(d["correct"], **boot)},
            **{k: ref[k] for k in P4_POINT},
        }
    return out


# ---- P5 ------------------------------------------------------------------------------------


def _parse(rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    return [{**r, "probs": json.loads(r["probs"])} for r in rows]


def _num(v: Any) -> float | None:
    return None if v in (None, "") else float(v)


def p5_det(phase_c: Path, block: Mapping[str, Any], res: dict[str, Any], **boot: Any) -> Any:
    """Detection model, GenImage part: per condition accuracy (CI) and AP. The CSV must reproduce
    the block's images, accuracy and AP of every condition."""
    head, part = P5["p5_det"]
    rows = _rows(phase_c, block, res)
    if registry.is_pending(rows):
        return rows
    rows = [r for r in _parse(rows) if r["head"] == head]
    got = phasec.p5_summary(rows).get(head, {})
    out: dict[str, Any] = {"csv": block["csv"], "conditions": {}}
    for cond in CONDITIONS:
        ref = block["p5"][head][cond][part]
        mine = (got.get(cond) or {}).get(part) or {}
        why = baselines._differs(mine, ref, ("images", "acc", "ap"))
        if why:
            return registry.pending(block["csv"], f"does not recompute its block ({cond}: {why})")
        sel = [r for r in rows if r["condition"] == cond and str(r["source"]).startswith(part)]
        fake = np.array([r["label"] == "generated" for r in sel])
        called = np.array([1 - float(r["probs"]["real"]) >= stats.THRESHOLD for r in sel])
        out["conditions"][cond] = {
            "images": ref["images"],
            "acc": {"value": ref["acc"], "ci": _acc_ci(called == fake, **boot)},
            **{k: ref[k] for k in P5_DET_POINT},
        }
    return out


def p5_uni(phase_c: Path, block: Mapping[str, Any], res: dict[str, Any], **boot: Any) -> Any:
    """Unified model, DiffSeg30k part: per condition the image-level edited accuracy (CI) and the
    pooled pixel metrics (point values). The CSV must reproduce the block's images, edited
    accuracy and mean per-image F1 of every condition."""
    head, part = P5["p5_uni"]
    rows = _rows(phase_c, block, res)
    if registry.is_pending(rows):
        return rows
    rows = [r for r in rows if r["head"] == head and str(r["source"]).startswith("diffseg")]
    out: dict[str, Any] = {"csv": block["csv"], "conditions": {}}
    for cond in CONDITIONS:
        ref = block["p5"][head][cond][part]
        sel = [r for r in rows if r["condition"] == cond]
        edited = np.array([r["label_pred"] == "edited" for r in sel])
        f1 = [x for x in (_num(r.get("px_f1")) for r in sel) if x is not None]
        got = {
            "images": len(sel),
            "image_acc_edited": float(edited.mean()) if sel else None,
            "mean_f1_per_image": float(np.mean(f1)) if f1 else None,
        }
        why = baselines._differs(got, ref, ("images", "image_acc_edited", "mean_f1_per_image"))
        if why:
            return registry.pending(block["csv"], f"does not recompute its block ({cond}: {why})")
        out["conditions"][cond] = {
            "images": ref["images"],
            "image_acc_edited": {"value": ref["image_acc_edited"], "ci": _acc_ci(edited, **boot)},
            **{k: ref[k] for k in P5_UNI_POINT},
        }
    return out


# ---- CC ------------------------------------------------------------------------------------


CC_DIFFERS = "the CC CSV does not reproduce block_cc.json"


def _cc_counts(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """``cc.cc_summary``'s counts from CSV rows (booleans written as True / False)."""
    scored = [r for r in rows if r["scored"] == "True"]
    passed = sum(r["passed"] == "True" for r in scored)
    return {
        "regions": len(rows),
        "scored": len(scored),
        "passed": passed,
        "cc": passed / len(scored) if scored else None,
    }


def _cc_mismatch(want: Mapping[str, Any], got: Mapping[str, Any]) -> str | None:
    for k in CC_KEYS:
        a, b = want.get(k), got[k]
        same = a == b if a is None or b is None else abs(float(a) - float(b)) <= 1e-12
        if not same:
            return f"{k}: block {a}, CSV {b}"
    return None


def _cc_groups(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    keep = [r for r in rows if r["flagged_mask"] != "True"]
    parts = sorted({r["part"] or "null" for r in rows})
    return {
        "all": _cc_counts(keep),
        "edited_images_only": _cc_counts([r for r in keep if r["label"] == "edited"]),
        "all_incl_flagged": _cc_counts(rows),
        "by_part": {p: _cc_counts([r for r in keep if (r["part"] or "null") == p]) for p in parts},
        "images_with_regions": len({r["uid"] for r in rows}),
    }


def _cc_problem(block: Mapping[str, Any], got: Mapping[str, Any]) -> str | None:
    """The first value the CSV does not reproduce, or None."""
    if set(got["by_part"]) != set(block["by_part"]):
        return f"parts: block {sorted(block['by_part'])}, CSV {sorted(got['by_part'])}"
    n_block, n_csv = block["images_with_regions"], got["images_with_regions"]
    if n_block != n_csv:
        return f"images_with_regions: block {n_block}, CSV {n_csv}"
    checks = [(g, block[g], got[g]) for g in CC_GROUPS]
    parts = sorted(got["by_part"])
    checks += [(f"by_part.{p}", block["by_part"][p], got["by_part"][p]) for p in parts]
    for name, want, have in checks:
        bad = _cc_mismatch(want, have)
        if bad:
            return f"{name} {bad}"
    return None


def cc(phase_c: Path, block: Mapping[str, Any], res: dict[str, Any]) -> Any:
    """CC counts and share: all scored regions (the pre-registered rule, flagged SID-Set masks
    excluded), edited images only, the flagged masks included (sensitivity) and per part. Every
    value is recomputed from the per-region CSV (hash checked); any difference makes it PENDING."""
    rows = _rows(phase_c, block, res)
    if registry.is_pending(rows):
        return rows
    got = _cc_groups(rows)
    why = _cc_problem(block, got)
    if why:
        return registry.pending(block["csv"], f"{CC_DIFFERS} ({why})")
    out = {g: got[g] for g in CC_GROUPS}
    out["by_part"] = got["by_part"]
    out["images_with_regions"] = got["images_with_regions"]
    out["rule"] = dict(block["rule"])
    return out


# ---- all -----------------------------------------------------------------------------------


def _checked(name: str, blk: Mapping[str, Any], main: Mapping[str, Any]) -> Mapping[str, Any]:
    """The block, or PENDING with the reason when its provenance (or P5 levels) is wrong."""
    if registry.is_pending(blk):
        return blk
    why = _provenance_problem(blk, main)
    if not why and name in P5:
        why = _levels_problem(blk)
    return registry.pending(Path(blk["_file"]).name, why) if why else blk


def _result(
    name: str, phase_c: Path, main: Mapping[str, Any], blk: Mapping[str, Any],
    res: dict[str, Any], **boot: Any,
) -> Any:  # fmt: skip
    if name == "p4":
        return p4(phase_c, main, blk, res, **boot)
    if name == "p5_det":
        return p5_det(phase_c, blk, res, **boot)
    if name == "p5_uni":
        return p5_uni(phase_c, blk, res, **boot)
    return cc(phase_c, blk, res)


def run(phase_c: Path, main: Mapping[str, Any], **boot: Any) -> dict[str, Any]:
    """``{"blocks": {name: source or PENDING}, "results": {name: result or PENDING}, "inputs"}``."""
    res: dict[str, Any] = {"blocks": {}, "results": {}, "inputs": {}}
    blocks = registry.phase_c_blocks(phase_c, BLOCKS)
    for name in BLOCKS:
        blk = _checked(name, blocks[name], main)
        pending = registry.is_pending(blk)
        res["blocks"][name] = blk if pending else _source(blk)
        res["results"][name] = blk if pending else _result(name, phase_c, main, blk, res, **boot)
    return res
