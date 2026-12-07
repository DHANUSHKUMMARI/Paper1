"""Notebook 21: Phase C statistics from the named block files and per-image CSVs.

What the per-image files allow today (fact-checked 2 Dec 2026):
- P1 CSVs keep ``uid, head, version, generator, label, p_real, label_pred, ...``: CIs, McNemar
  (model vs its CLIP probe, same images) and the calibration diagnostics are computed.
- P2 and P3 CSVs keep no TP/FP/FN counts (P2 keeps uid / base_type / labels; P3 keeps per-image
  ratios only), so pooled pixel CIs are PENDING until notebook 17 writes the counts (the batched
  notebook-17 PR, decision D1 and its extension).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from reporting import registry, stats

SEEDS = (42, 123, 2026)
STAGE = ("s42_p1", "s42_p2", "s42_p3", "det_p1", "s123_p1", "s123_p2", "s123_p3",
         "s2026_p1", "s2026_p2", "s2026_p3", "timings")  # fmt: skip
P1_FILES = {"unified_s42": "p1_unified_s42_seed42.csv", "detection": "p1_detection_seed42.csv"}
P1_BLOCK = {"unified_s42": "s42_p1", "detection": "det_p1"}


def p1_rows(rows: Sequence[Mapping[str, str]], head: str, version: str) -> dict[str, np.ndarray]:
    sel = [r for r in rows if r["head"] == head and r["version"] == version]
    fake = np.array([r["label"] == "generated" for r in sel])
    score = 1 - np.array([float(r["p_real"]) for r in sel])
    return {
        "uid": np.array([r["uid"] for r in sel]),
        "generator": np.array([r["generator"] for r in sel]),
        "fake": fake, "score": score, "correct": (score >= stats.THRESHOLD) == fake,
    }  # fmt: skip


def p1_head_stats(rows: Sequence[Mapping[str, str]], head: str, version: str, **boot: Any) -> dict:
    d = p1_rows(rows, head, version)
    n = d["uid"].size
    strata = [f"{g}|{f}" for g, f in zip(d["generator"], d["fake"], strict=True)]
    acc = stats.bootstrap_ci(stats.mean_over_groups(d["correct"], d["generator"]), n,
                             strata=strata, **boot)  # fmt: skip
    return {
        "images": n, "mean_acc": acc, "ece": stats.ece(d["score"], d["fake"]),
        "threshold_sensitivity": stats.threshold_sensitivity(d["score"], d["fake"]),
        "risk_coverage": stats.risk_coverage(d["score"], d["fake"]),
    }  # fmt: skip


def csv_mismatch(
    rows: Sequence[Mapping[str, str]],
    block: Mapping[str, Any],
    fname: str,
    sha256: str | None = None,
) -> str | None:
    """None when the CSV is the one its block wrote: the block names it, its SHA-256 equals the
    block's ``csv_sha256`` when the block stores one (blocks written after 4 Dec 2026), and the
    CSV recomputes the block's per-generator image counts and mean accuracy (cp4.p1_table) for
    every head and version. Otherwise the reason."""
    if block.get("csv") != fname:
        return f"the block names {block.get('csv')!r}"
    if block.get("csv_sha256") and block["csv_sha256"] != sha256:
        return "its SHA-256 differs from the block's csv_sha256"
    return _table_mismatch(rows, block)


def _table_mismatch(rows: Sequence[Mapping[str, str]], block: Mapping[str, Any]) -> str | None:
    """None when the CSV rows recompute the block's P1 table (image counts and mean accuracy per
    head and version); otherwise the first difference."""
    from eviground.eval import cp4

    table = cp4.p1_table([{**r, "p_real": float(r["p_real"])} for r in rows])
    for head, versions in (block.get("table") or {}).items():
        for version, ref in versions.items():
            got = (table.get(head) or {}).get(version)
            if got is None:
                return f"{head}/{version} missing"
            counts = {g: v["images"] for g, v in got["per_generator"].items()}
            if counts != {g: v["images"] for g, v in ref["per_generator"].items()}:
                return f"{head}/{version} image counts differ"
            if abs(got["mean_acc"] - ref["mean_acc"]) > 1e-9:
                return f"{head}/{version} mean accuracy differs"
    return None


def model_vs_probe(rows: Sequence[Mapping[str, str]], head: str, version: str) -> dict[str, Any]:
    """McNemar on the same images: the model head against its own CLIP probe."""
    a, b = p1_rows(rows, head, version), p1_rows(rows, f"{head}_probe", version)
    probe = dict(zip(b["uid"], b["correct"], strict=True))
    if set(probe) != set(a["uid"]) or len(probe) != a["uid"].size:
        raise registry.RegistryError(f"{head} and its probe were not scored on the same images")
    return stats.mcnemar_exact(a["correct"], [probe[u] for u in a["uid"]])


def seeds(blocks: Mapping[str, Any]) -> dict[str, Any]:
    """Mean and sample std over the three seeds: P1 raw mean accuracy, P2 and P3 pooled IoU."""

    def take(fn):
        vals = []
        for s in SEEDS:
            b = blocks.get(f"s{s}_p{fn[0]}")
            if b is None or registry.is_pending(b):
                return registry.pending(f"block_s{s}_p{fn[0]}.json")
            vals.append(fn[1](b, s))
        return stats.seed_summary(vals)

    return {
        "p1_raw_mean_acc": take((1, lambda b, s: b["table"][f"unified_s{s}"]["raw"]["mean_acc"])),
        "p2_iou_edited": take((2, lambda b, s: b["p2"]["all"]["iou_edited"])),
        "p3_iou_unseen": take((3, lambda b, s: b["p3"]["unseen_methods"]["iou_edited"])),
        "note": "std over seeds = training variance; never merged with the image bootstrap CIs",
    }


def run(phase_c: Path, **boot: Any) -> dict[str, Any]:
    blocks = registry.phase_c_blocks(phase_c, STAGE)
    out: dict[str, Any] = {"inputs": {k: (v if registry.is_pending(v) else
                                          {"file": v["_file"], "sha256": v["_sha256"]})
                                      for k, v in blocks.items()}}  # fmt: skip
    out["hardware"] = registry.check_consistent({k: v for k, v in blocks.items()
                                                 if not registry.is_pending(v)})  # fmt: skip
    p1, tests = {}, []
    for head, fname in P1_FILES.items():
        if registry.is_pending(blocks[P1_BLOCK[head]]):  # the CSV counts only with its block
            p1[head] = registry.pending(fname, blocks[P1_BLOCK[head]]["why"])
            continue
        rows = registry.read_csv(Path(phase_c) / fname)
        if registry.is_pending(rows):
            p1[head] = rows
            continue
        csv_sha = registry.sha256(Path(phase_c) / fname)
        out["inputs"][fname] = {"file": str(Path(phase_c) / fname), "sha256": csv_sha}
        mismatch = csv_mismatch(rows, blocks[P1_BLOCK[head]], fname, csv_sha)
        if mismatch:
            p1[head] = registry.pending(fname, f"CSV does not reproduce its block: {mismatch}")
            continue
        p1[head] = {}
        for version in ("raw", "harmonized"):
            p1[head][version] = p1_head_stats(rows, head, version, **boot)
            probe = p1_head_stats(rows, f"{head}_probe", version, **boot)  # same images, same rule
            p1[head][version]["probe"] = {"images": probe["images"], "mean_acc": probe["mean_acc"],
                                          "risk_coverage": probe["risk_coverage"]}  # fmt: skip
            p1[head][version]["vs_probe"] = model_vs_probe(rows, head, version)
            tests.append((head, version, p1[head][version]["vs_probe"]))
    adjusted = stats.holm([t["p"] for _, _, t in tests])  # one family: this table
    for (head, version, _t), adj in zip(tests, adjusted, strict=True):
        p1[head][version]["vs_probe"]["p_holm"] = adj
    out["p1"] = p1
    out["seeds"] = seeds(blocks)
    out["timings"] = blocks["timings"]  # efficiency table: params, tiles/s, images/s, peak memory
    why = "notebook 17 keeps no per-image TP/FP/FN in this CSV (batched notebook-17 PR, D1)"
    out["p2_ci"] = registry.pending("p2_unified_s42_seed42.csv", why)
    out["p3_ci"] = registry.pending("p3_unified_s42_seed42.csv", why)
    return out
