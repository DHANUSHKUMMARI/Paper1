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
    out["p1_blocks"] = {head: blocks[b] for head, b in P1_BLOCK.items()}  # tiles per P1 image
    out["pixel_ci"] = pixel_cis(Path(phase_c), blocks, out, **boot)
    out["p2_ci"] = _headline(out["pixel_ci"]["s42_p2"], "all")  # the C1 matrix row: seed 42
    out["p3_ci"] = _headline(out["pixel_ci"]["s42_p3"], "unseen_methods")
    # last, and into its own key: nothing above (seed 42, the Holm family) depends on it
    out["detection_seeds"] = detection_seeds(Path(phase_c), blocks, out, **boot)
    return out


# ------------------------------------------------- detection seeds 123 and 2026 (Tranche 1)
# ANALYSIS_PLAN amendment of 8 Dec 2026: reported next to seed 42, not gated (CP4 stays as
# recorded), no McNemar for the new seeds (the Holm family above is unchanged), in a table of its
# own because the blocks come from notebook 23 (another code tree than the Phase C main run).
DET_SEEDS = (123, 2026)
DET_SEED_BLOCK = {s: f"t1a_det_p1_s{s}" for s in DET_SEEDS}  # notebook 23
DET_SEED_CSV = {s: f"p1_detection_seed{s}.csv" for s in DET_SEEDS}
VERSIONS = ("raw", "harmonized")


def detection_seeds(phase_c: Path, main: Mapping[str, Any], out: Mapping[str, Any],
                    **boot: Any) -> dict[str, Any]:  # fmt: skip
    """Per seed and version: the detection model's P1 mean accuracy with its 95% CI (seed 42's
    taken from ``out['p1']``, not recomputed); per version: mean and sample std over the three
    seeds' block values. A seed is PENDING unless its block is from the main run's hardware, P1
    tar and CLIP probe, holds another checkpoint than seed 42's, and its CSV is the one it wrote."""
    blocks = registry.phase_c_blocks(phase_c, DET_SEED_BLOCK.values())  # one code hash among them
    hw = (out.get("hardware") or {}).get("hardware")
    ref = main.get("det_p1")
    res: dict[str, Any] = {"inputs": {}, "hardware": hw, "per_seed": {}}
    if ref is None or registry.is_pending(ref) or registry.is_pending(out["p1"]["detection"]):
        res["per_seed"][42] = registry.pending(P1_FILES["detection"], "seed 42 detection pending")
    else:
        res["per_seed"][42] = {v: {"images": out["p1"]["detection"][v]["images"],
                                   "mean_acc": out["p1"]["detection"][v]["mean_acc"],
                                   "block_mean_acc": ref["table"]["detection"][v]["mean_acc"]}
                               for v in VERSIONS}  # fmt: skip
    for s in DET_SEEDS:
        res["per_seed"][s] = _det_seed(phase_c, s, blocks[DET_SEED_BLOCK[s]], ref, hw, res, **boot)
    res["seeds"] = {}
    for v in VERSIONS:
        vals = [res["per_seed"][s] for s in (42, *DET_SEEDS)]
        bad = next((x for x in vals if registry.is_pending(x)), None)
        res["seeds"][v] = bad or stats.seed_summary([x[v]["block_mean_acc"] for x in vals])
    res["note"] = "std over seeds = training variance; never merged with the image bootstrap CIs"
    return res


def _det_seed(phase_c: Path, seed: int, block: Any, ref: Any, hw: str | None,
              res: dict[str, Any], **boot: Any) -> Any:  # fmt: skip
    if registry.is_pending(block):
        return block
    res["inputs"][DET_SEED_BLOCK[seed]] = {"file": block["_file"], "sha256": block["_sha256"]}
    why = _det_provenance_problem(block, ref, hw, seed)
    if why:
        return registry.pending(Path(block["_file"]).name, why)
    fname = DET_SEED_CSV[seed]
    rows = registry.read_csv(Path(phase_c) / fname)
    if registry.is_pending(rows):
        return rows
    sha = registry.sha256(Path(phase_c) / fname)
    res["inputs"][fname] = {"file": str(Path(phase_c) / fname), "sha256": sha}
    if not block.get("csv_sha256"):
        return registry.pending(fname, "its block records no csv_sha256")
    mismatch = csv_mismatch(rows, block, fname, sha)
    if mismatch:
        return registry.pending(fname, f"CSV does not reproduce its block: {mismatch}")
    out: dict[str, Any] = {}
    for v in VERSIONS:
        s = p1_head_stats(rows, "detection", v, **boot)
        out[v] = {"images": s["images"], "mean_acc": s["mean_acc"],
                  "block_mean_acc": block["table"]["detection"][v]["mean_acc"]}  # fmt: skip
    return out


def _det_provenance_problem(block: Mapping[str, Any], ref: Any, hw: str | None,
                            seed: int) -> str | None:  # fmt: skip
    """Why a notebook 23 block is not comparable with seed 42's detection block, or None."""
    if ref is None or registry.is_pending(ref):
        return "seed 42's detection block (block_det_p1.json) is pending"
    if hw is None or registry.hardware(block) != hw:
        return f"hardware {registry.hardware(block)!r} is not the main run's {hw!r}"
    if block.get("seed") != seed:
        return f"the block is for seed {block.get('seed')!r}"
    return _det_hash_problem(block.get("_provenance") or {}, ref.get("_provenance") or {})


def _det_hash_problem(prov: Mapping[str, Any], rp: Mapping[str, Any]) -> str | None:
    """Same P1 tar and CLIP probe as seed 42's block, and another checkpoint; else why not."""
    if not prov.get("tar") or prov["tar"] != (rp.get("tars") or {}).get("p1_subset"):
        return "P1 tar differs from seed 42's (or is not recorded)"
    if not prov.get("probe") or prov["probe"] != (rp.get("probes") or {}).get("probe_detection.pt"):
        return "CLIP probe differs from seed 42's (or is not recorded)"
    s42 = (rp.get("checkpoints") or {}).get("detection")
    if not prov.get("checkpoint") or prov["checkpoint"] == s42:
        return "checkpoint is seed 42's (or is not recorded)"
    return None


CHECKED = {
    "p2": (
        "pooled counts, image ids, labels per image, pixel totals (the main run saved no P2 "
        "per-image counts, so each image's split is not checked; ANALYSIS_PLAN 7 Dec 2026)"
    ),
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
