"""Ablation 2, semantic-only (docs/ANALYSIS_PLAN.md, Tranche 2 amendment of 15 Dec 2026 and its
correction), from notebook 26's blocks and per-image CSVs, paired with the full model's seed 42.

- **Family (Holm, 5):** full - semantic-only on P1 mean accuracy over generators (raw; the image
  as unit, stratified by generator x label), P2 pooled edited IoU and F1 (all images; the image
  as unit), P3 pooled edited IoU and F1 (the unseen methods; the BR-Gen source image as unit).
- **Paired bootstrap**, 10,000 resamples, seed 42, the same resampled images for both models;
  plain 95% percentile CI; ``p = min(1, 2 * min(share <= 0, share >= 0))`` from the same draws
  (``stats.share_p``); Holm over the five p.
- **Decision rule:** "real" only if the CI excludes 0, the Holm p < 0.05 and |difference| >
  2 x the full model's 3-seed SD (``TWO_SD``, fixed in the amendment); otherwise "no detectable
  difference". A single seed: the ablation's own training variance is not measured.
- **Inputs:** the full model's rows only as the Phase C checks accepted them
  (``baselines.ours_p1`` / ``ours_rescore``); notebook 26's blocks must carry the main run's
  hardware label, one semantic-only checkpoint and config across the three, the full model's
  checkpoint and tars, a CSV with the block's SHA-256, and the
  CSV must recompute the block's headline (P1 raw mean accuracy, P2 / P3 pooled IoU). The two
  models must be on exactly the same images. Otherwise the family is PENDING, never partial.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eviground.eval import rescore
from reporting import baselines, registry, stats
from reporting import phase_c_stats as pcs

TAG = "ablation_semantic_only_s42"
LABEL = "ablation 2, semantic-only (seed 42)"
KINDS = ("p1", "p2", "p3")
BLOCKS = {k: f"{TAG}_{k}" for k in KINDS}
FULL_HEAD = "unified_s42"
FULL_BLOCKS = {k: f"s42_{k}" for k in KINDS}  # the Phase C main run's seed-42 blocks
TARS = {"p1": "p1_subset", "p2": "p2", "p3": "p3_brgen"}
ALPHA = 0.05
TOL = 1e-12
# (id, protocol, metric); the order of the amendment's family
FAMILY = (
    ("p1_mean_acc", "p1", "mean_acc"),
    ("p2_iou", "p2", "iou"),
    ("p2_f1", "p2", "f1"),
    ("p3_iou", "p3", "iou"),
    ("p3_f1", "p3", "f1"),
)
# 2 x the full model's 3-seed SD (seeds 42 / 123 / 2026), fixed in the amendment of 15 Dec 2026
TWO_SD = {
    "p1_mean_acc": 0.009399999999999964,
    "p2_iou": 0.0035091420648366268,
    "p2_f1": 0.0030393817352751544,
    "p3_iou": 0.028677359572093237,
    "p3_f1": 0.02998534658678023,
}
UNIT = {
    "p1": "image, stratified by generator x label",
    "p2": "image",
    "p3": "BR-Gen source image (cluster)",
}
SIGN = (
    "diff = full model - semantic-only; higher is better for every metric, so a positive "
    "difference means the full model (with the trace branch) is better"
)
REAL, NOT_DETECTED = "real", "no detectable difference"


@dataclass(frozen=True)
class Arm:
    """One arm of ablation 2: its notebook's file tag, label, sign text and 2 x SD values. The
    semantic-only arm (Tranche 2) is :data:`SEMANTIC`; the trace-only arm (Tranche 3) is in
    ``reporting.ablation2_trace``."""

    tag: str
    label: str
    sign: str
    two_sd: Mapping[str, float]
    name: str = "semantic-only"
    blocks: Mapping[str, str] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "blocks", {k: f"{self.tag}_{k}" for k in KINDS})


SEMANTIC = Arm(TAG, LABEL, SIGN, TWO_SD)


def _source(block: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "file": Path(block["_file"]).name,
        "sha256": block["_sha256"],
        "hardware": registry.hardware(block),
        "code": ((block.get("_provenance") or {}).get("code") or {}).get("src", ""),
    }


def _provenance_problem(
    kind: str, block: Mapping[str, Any], main: Mapping[str, Any], full_block: Any
) -> str | None:
    """Why notebook 26's block is not paired with the full model's seed 42, or None."""
    prov = block.get("_provenance") or {}
    hw = (main.get("hardware") or {}).get("hardware")
    if registry.hardware(block) != hw:
        return f"hardware {registry.hardware(block)!r} is not the main run's {hw!r}"
    if registry.is_pending(full_block):
        return f"the full model's block is missing ({full_block['why']})"
    full = (prov.get("full_model") or {}).get(kind) or {}
    ref = full_block.get("_provenance") or {}
    want_ckpt = (ref.get("checkpoints") or {}).get(FULL_HEAD)
    want_tar = (ref.get("tars") or {}).get(TARS[kind])
    if not want_ckpt or full.get("checkpoint") != want_ckpt:
        return "not paired with the full model's seed-42 checkpoint"
    if (
        not want_tar
        or full.get("tar") != want_tar
        or (prov.get("tars") or {}).get(TARS[kind]) != want_tar
    ):
        return "test-set tar differs from the full model's"
    return None


def _rows(phase_c: Path, block: Mapping[str, Any], res: dict[str, Any]) -> Any:
    fname = block.get("csv")
    if not isinstance(fname, str):
        return registry.pending(Path(block["_file"]).name, "no per-image CSV named")
    path = Path(phase_c) / fname
    rows = registry.read_csv(path)
    if registry.is_pending(rows):
        return rows
    sha = registry.sha256(path)
    if block.get("csv_sha256") != sha:
        return registry.pending(fname, baselines.CSV_SHA_DIFFERS)
    res["inputs"][fname] = {"file": str(path), "sha256": sha}
    return rows


def _close(a: Any, b: Any) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= TOL


def _headline_problem(
    kind: str, rows: Sequence[Mapping[str, Any]], block: Mapping[str, Any], arm: Arm = SEMANTIC
) -> str | None:
    """Why the CSV does not recompute the block's headline, or None."""
    if kind == "p1":
        d = pcs.p1_rows(rows, arm.tag, "raw")
        got = stats.mean_over_groups(d["correct"], d["generator"])(np.arange(d["uid"].size))
        want = (((block.get("table") or {}).get(arm.tag) or {}).get("raw") or {}).get("mean_acc")
        what = "P1 raw mean accuracy"
    else:
        part = "all" if kind == "p2" else "unseen_methods"
        sel = rows if kind == "p2" else rescore.unseen(rows)
        got = rescore.pooled_iou(sel)
        want = ((block.get(kind) or {}).get(part) or {}).get("iou_edited")
        what = f"{kind.upper()} {part} pooled IoU"
    return (
        None
        if _close(got, want)
        else f"the CSV does not recompute the block's {what} ({got} vs {want})"
    )


def _full_rows(phase_c: Path, main: Mapping[str, Any], kind: str) -> Any:
    if kind == "p1":
        return baselines.ours_p1(phase_c, main, "unified")
    return baselines.ours_rescore(phase_c, main, kind)


def _p1_pair(full: Any, abl: Any, arm: Arm = SEMANTIC) -> Any:
    """P1 raw arrays of both models on the same images (same order), or PENDING."""
    f, a = pcs.p1_rows(full, FULL_HEAD, "raw"), pcs.p1_rows(abl, arm.tag, "raw")
    fo, ao = np.argsort(f["uid"], kind="stable"), np.argsort(a["uid"], kind="stable")
    f, a = ({k: v[o] for k, v in d.items()} for d, o in ((f, fo), (a, ao)))
    if f["uid"].size != np.unique(f["uid"]).size or not np.array_equal(f["uid"], a["uid"]):
        return registry.pending(f"{arm.blocks['p1']}.csv", "not the full model's P1 images")
    if not (
        np.array_equal(f["generator"], a["generator"]) and np.array_equal(f["fake"], a["fake"])
    ):
        return registry.pending(
            f"{arm.blocks['p1']}.csv", "generator or label differs from the full model's rows"
        )
    return f, a


def _pixel_pair(kind: str, full: Any, abl: Any, arm: Arm = SEMANTIC) -> Any:
    """P2 rows (all) or P3 rows (unseen methods) of both models, aligned by uid, or PENDING."""
    if kind == "p3":
        full, abl = rescore.unseen(full), rescore.unseen(abl)
    fu, au = {r["uid"]: r for r in full}, {r["uid"]: r for r in abl}
    if len(fu) != len(full) or set(fu) != set(au) or len(au) != len(abl):
        return registry.pending(
            f"{arm.blocks[kind]}.csv", f"not the full model's {kind.upper()} images"
        )
    uids = sorted(fu)
    f, a = [fu[u] for u in uids], [au[u] for u in uids]
    if kind == "p3" and any(x["cluster"] != y["cluster"] for x, y in zip(f, a, strict=True)):
        return registry.pending(
            f"{arm.blocks[kind]}.csv", "BR-Gen source ids differ from the full model's"
        )
    return f, a


def _compare(
    cid: str, kind: str, metric: str, pair: Any, arm: Arm = SEMANTIC, **boot: Any
) -> dict[str, Any]:
    if kind == "p1":
        f, a = pair
        n = int(f["uid"].size)
        sa = stats.mean_over_groups(f["correct"], f["generator"])
        sb = stats.mean_over_groups(a["correct"], a["generator"])
        kw = {"strata": [f"{g}|{x}" for g, x in zip(f["generator"], f["fake"], strict=True)]}
    else:
        f, a = pair
        n = len(f)
        sa, sb = baselines.pixel_stat(f, metric), baselines.pixel_stat(a, metric)
        kw = {"clusters": [r["cluster"] for r in f]} if kind == "p3" else {}
    out, draws = stats.paired_bootstrap_draws(sa, sb, n, **kw, **boot)
    full_idx = np.arange(n)
    return {
        "id": cid,
        "protocol": kind.upper(),
        "metric": metric,
        "n": n,
        "unit": UNIT[kind],
        "full": sa(full_idx),
        "ablation": sb(full_idx),
        "diff": out,
        **stats.share_p(draws),
        "two_sd": arm.two_sd[cid],
    }


def decide(family: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Holm over the family's p, then the three-part rule, in place."""
    for c, adj in zip(family, stats.holm([c["p"] for c in family]), strict=True):
        d = c["diff"]
        c["p_holm"] = adj
        c["ci_excludes_0"] = bool(d["lo"] > 0 or d["hi"] < 0)
        c["holm_below_alpha"] = adj < ALPHA
        c["exceeds_two_sd"] = abs(d["estimate"]) > c["two_sd"]
        c["verdict"] = (
            REAL
            if c["ci_excludes_0"] and c["holm_below_alpha"] and c["exceeds_two_sd"]
            else NOT_DETECTED
        )
    return family


def _pair(
    phase_c: Path,
    main: Mapping[str, Any],
    kind: str,
    blk: Any,
    full_block: Any,
    res: dict[str, Any],
    arm: Arm = SEMANTIC,
) -> Any:
    """Both models' rows for ``kind`` on the same images, or PENDING (records the source)."""
    why = None if registry.is_pending(blk) else _provenance_problem(kind, blk, main, full_block)
    if why:
        blk = registry.pending(Path(blk["_file"]).name, why)
    if registry.is_pending(blk):
        res["blocks"][kind] = blk
        return blk
    res["blocks"][kind] = _source(blk)
    abl = _rows(phase_c, blk, res)
    if not registry.is_pending(abl):
        why = _headline_problem(kind, abl, blk, arm)
        abl = registry.pending(blk["csv"], why) if why else abl
    if registry.is_pending(abl):
        return abl
    full = _full_rows(phase_c, main, kind)
    if registry.is_pending(full):
        return full
    return _p1_pair(full, abl, arm) if kind == "p1" else _pixel_pair(kind, full, abl, arm)


def _one_model(blocks: Mapping[str, Any], arm: Arm = SEMANTIC) -> Any:
    """PENDING unless the three blocks name one checkpoint of the arm and one config."""
    for key in ("checkpoint", "config"):
        vals = {(b.get("_provenance") or {}).get(key) for b in blocks.values()}
        if len(vals) != 1 or not next(iter(vals)):
            return registry.pending(
                f"block_{arm.blocks['p1']}.json", f"blocks from different {arm.name} {key}s"
            )
    return None


def pairs_of(
    phase_c: Path, main: Mapping[str, Any], res: dict[str, Any], arm: Arm = SEMANTIC
) -> tuple[dict[str, Any], Any]:
    """Both models' aligned rows per kind (or PENDING), and the first PENDING that blocks the
    family (None when all three pairs and the one-model check are fine)."""
    blocks = registry.phase_c_blocks(phase_c, arm.blocks.values())
    full_blocks = registry.phase_c_blocks(phase_c, FULL_BLOCKS.values())
    pairs = {
        kind: _pair(phase_c, main, kind, blocks[name], full_blocks[FULL_BLOCKS[kind]], res, arm)
        for kind, name in arm.blocks.items()
    }
    missing = [p for p in pairs.values() if registry.is_pending(p)]
    if not missing and (mixed := _one_model(blocks, arm)):
        missing = [mixed]
    return pairs, (missing[0] if missing else None)


def run(phase_c: Path, main: Mapping[str, Any], **boot: Any) -> dict[str, Any]:
    """``{"blocks": {kind: source or PENDING}, "result": family or PENDING, "inputs"}``."""
    res: dict[str, Any] = {"blocks": {}, "inputs": {}}
    pairs, blocked = pairs_of(phase_c, main, res)
    if blocked:  # Holm needs all five: the family is never reported in part
        res["result"] = blocked
        return res
    family = [_compare(cid, kind, m, pairs[kind], **boot) for cid, kind, m in FAMILY]
    res["result"] = {"label": LABEL, "family": decide(family), "sign": SIGN, "alpha": ALPHA}
    return res
