"""Notebook 21: Phase C statistics from the named block files and per-image CSVs.

What the per-image files allow today (fact-checked 2 Dec 2026):
- P1 CSVs keep ``uid, head, version, generator, label, p_real, label_pred, ...``: CIs, McNemar
  (model vs its CLIP probe, same images) and the calibration diagnostics are computed.
- P2 and P3 CSVs of the main run keep no TP/FP/FN counts. Notebook 17e (the P2 / P3 rescore,
  7 Dec 2026) writes them per image; they are used for the pooled-pixel CIs only when its block and
  CSV pass every check of :func:`pixel_cis` (same checkpoint and tar as the main run, same
  hardware, CSV bound to its block, counts that reproduce the main run's pooled IoU exactly).
  Otherwise the CIs stay PENDING.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eviground.eval import rescore
from reporting import registry, stats

SEEDS = (42, 123, 2026)
STAGE = ("s42_p1", "s42_p2", "s42_p3", "det_p1", "s123_p1", "s123_p2", "s123_p3",
         "s2026_p1", "s2026_p2", "s2026_p3", "timings")  # fmt: skip
P1_FILES = {"unified_s42": "p1_unified_s42_seed42.csv", "detection": "p1_detection_seed42.csv"}
P1_BLOCK = {"unified_s42": "s42_p1", "detection": "det_p1"}
RESCORE = {(s, k): f"rescore_s{s}_{k}" for s in SEEDS for k in ("p2", "p3")}  # notebook 17e
TARS = {"p2": "p2", "p3": "p3_brgen"}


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
    out["pixel_ci"] = pixel_cis(Path(phase_c), blocks, out, **boot)
    out["p2_ci"] = _headline(out["pixel_ci"]["s42_p2"], "all")  # the C1 matrix row: seed 42
    out["p3_ci"] = _headline(out["pixel_ci"]["s42_p3"], "unseen_methods")
    return out


CHECKED = {
    "p2": ("pooled counts, image ids, labels per image, pixel totals (the main run saved no P2 "
           "per-image counts, so each image's split is not checked; ANALYSIS_PLAN 7 Dec 2026)"),
    "p3": "pooled counts, image ids, each image's TP/FP/FN, pixel totals",
}


def headline_text(entry: Any) -> str:
    """A P2 / P3 headline for a printout: ``estimate [lo, hi]`` or ``PENDING (why)``."""
    if registry.is_pending(entry):
        return f"PENDING ({entry.get('why')})"
    return f"{entry['estimate']:.4f} [{entry['lo']:.4f}, {entry['hi']:.4f}]"


def _headline(entry: Any, part: str) -> Any:
    """Seed 42's pooled edited IoU with its CI, or the entry's PENDING."""
    return entry if registry.is_pending(entry) else entry["parts"][part]["iou"]


def pixel_cis(phase_c: Path, main: Mapping[str, Any], out: dict[str, Any], **boot: Any) -> dict:
    """Pooled edited IoU and F1 with bootstrap CIs per seed from the notebook 17e count CSVs: P2
    (all images; unit the image), P3 unseen methods and P3 all (unit the BR-Gen source image).
    Each (seed, part) is PENDING unless its rescore block and CSV pass every check."""
    res = registry.phase_c_blocks(phase_c, RESCORE.values())  # one code hash and label among them
    hw = (out.get("hardware") or {}).get("hardware")
    result: dict[str, Any] = {}
    for (seed, kind), name in RESCORE.items():
        rows = _rescore_rows(phase_c, main.get(f"s{seed}_{kind}"), res[name], kind, seed, hw, out)
        if registry.is_pending(rows):
            result[f"s{seed}_{kind}"] = rows
            continue
        parts = (
            {"all": _pixel_ci(rows, None, **boot)} if kind == "p2" else
            {"unseen_methods": _pixel_ci(rescore.unseen(rows), "cluster", **boot),
             "all": _pixel_ci(rows, "cluster", **boot)}
        )  # fmt: skip
        result[f"s{seed}_{kind}"] = {"csv": res[name]["csv"], "parts": parts,
                                     "checked": CHECKED[kind]}  # fmt: skip
    return result


def _rescore_rows(phase_c: Path, main: Any, block: Any, kind: str, seed: int, hw: str | None,
                  out: dict[str, Any]) -> Any:  # fmt: skip
    """The count rows of one rescore block, or PENDING with the first failed check."""
    if main is None or registry.is_pending(main):
        return registry.pending(f"block_s{seed}_{kind}.json", "main-run block missing")
    if registry.is_pending(block):
        return block
    why = _provenance_problem(main, block, kind, seed, hw)
    if why:
        return registry.pending(Path(block["_file"]).name, why)
    fname = block["csv"]
    rows = registry.read_csv(Path(phase_c) / fname)
    if registry.is_pending(rows):
        return rows
    sha = registry.sha256(Path(phase_c) / fname)
    out["inputs"][fname] = {"file": str(Path(phase_c) / fname), "sha256": sha}
    if block.get("csv_sha256") != sha:
        return registry.pending(fname, "its SHA-256 differs from the block's csv_sha256")
    # each image's TP+FP+FN+TN = its H x W, checked in notebook 17e on the staged images (the
    # images are not on this CPU runtime); without it a common scaling of the counts would pass
    totals = (block.get("reproduce") or {}).get("pixel_totals_match_images") or {}
    if totals.get("match") is not True:
        return registry.pending(fname, "pixel totals unchecked against the images, or differ")
    return _reproduced(phase_c, fname, rows, main, kind, seed, out)


def _provenance_problem(main: Mapping[str, Any], block: Mapping[str, Any], kind: str, seed: int,
                        hw: str | None) -> str | None:  # fmt: skip
    """Why the rescore block is not from the main run's model, images and hardware, or None."""
    prov, ref = block.get("_provenance") or {}, main.get("_provenance") or {}
    if not isinstance(block.get("csv"), str):
        return "the block names no CSV"
    if registry.hardware(block) != hw:
        return f"hardware {registry.hardware(block)!r} is not the main run's {hw!r}"
    if not _same(prov, ref, "checkpoints", f"unified_s{seed}"):
        return "checkpoint differs from the main run's (or is not recorded)"
    if not _same(prov, ref, "tars", TARS[kind]):
        return "test-set tar differs from the main run's (or is not recorded)"
    return None


def _reproduced(phase_c: Path, fname: str, rows: Any, main: Mapping[str, Any], kind: str,
                seed: int, out: dict[str, Any]) -> Any:  # fmt: skip
    """``rows`` if they reproduce the main run (recomputed here, with its per-image CSV)."""
    main_csv = Path(phase_c) / rescore.main_csv_name(seed, kind)  # the main run's image ids
    main_rows = registry.read_csv(main_csv)
    if registry.is_pending(main_rows):
        return registry.pending(fname, f"the main run's per-image CSV {main_csv.name} is missing")
    out["inputs"][main_csv.name] = {"file": str(main_csv), "sha256": registry.sha256(main_csv)}
    check = rescore.reproduce(kind, rows, main, main_rows)
    if not check["reproduces"]:
        why = rescore.diff_report(check).replace("\n", "; ")
        return registry.pending(fname, f"counts do not reproduce the main run: {why}")
    return rows


def _same(a: Mapping[str, Any], b: Mapping[str, Any], group: str, key: str) -> bool:
    """Both provenances record ``[group][key]`` and the two hashes are equal."""
    x, y = (a.get(group) or {}).get(key), (b.get(group) or {}).get(key)
    return x is not None and x == y


def _pixel_ci(rows: Sequence[Mapping[str, Any]], cluster: str | None, **boot: Any) -> dict:
    tp, fp, fn = ([int(r[k]) for r in rows] for k in ("tp", "fp", "fn"))
    clusters = [r[cluster] for r in rows] if cluster else None
    n = len(rows)
    return {
        m: stats.bootstrap_ci(stats.pooled_pixel(tp, fp, fn, m), n, clusters=clusters, **boot)
        for m in ("iou", "f1")
    }
