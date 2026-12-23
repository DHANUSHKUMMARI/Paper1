"""Notebook 20: Tranche 1 baselines (ANALYSIS_PLAN amendment of 14 Dec 2026), reporting only.

NPR and AIDE (notebook 24, T1-b, "released SD v1.4 weights, not retrained") on P1 harmonized and
P4; TruFor (notebook 24b, T1-c, "released weights, zero-shot") on P2, P3 and P3b. Every block is
named, never globbed. A block counts only if its per-image CSV has the SHA-256 the block records
and recomputes the block's headline numbers; TruFor's per-image logs (P3, P3b) must carry the
block's provenance and recompute its pooled IoU. Otherwise PENDING, never estimated.

- **CIs:** 95% percentile bootstrap, 10,000 resamples, seed 42 (``reporting.stats``), from each
  system's per-image rows; the unit as for our model (P1: image, stratified by generator x label;
  P4, P2, P3b: image; P3: the BR-Gen source image).
- **Paired, ours - baseline:** the same resampled images for both (``stats.paired_bootstrap_diff``);
  descriptive, no tests, no multiplicity correction. NPR / AIDE against our unified and our
  detection model (seed 42: the only seed with P1 harmonized and P4 for both); TruFor against our
  unified model, P2 on the images TruFor scored (all of them; image-level edited accuracy, pooled
  IoU and F1 from the per-image counts of the 24b P2 rerun, Tranche 1 addendum of 15 Dec 2026),
  P3 / P3b on the images TruFor scored (n scored / N shown).
- **AUC:** point values only, labelled "not paired" (``paired.AUC_LABEL``).
- **Adapter checks** (a check, not a result): the fidelity blocks, recomputed from their CSVs.
- **Throughput:** ``phasec.throughput`` of each block; a resumed run whose sessions cannot be told
  apart is "not measured (resumed run)".
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eviground.baselines import paired
from eviground.baselines.wholeimage import _entry
from eviground.eval import cp4, phasec, rescore
from reporting import phase_c_stats as pcs
from reporting import registry, stats

T1B = {"NPR": "npr", "AIDE": "aide"}  # display name -> block / CSV name
TRUFOR = "TruFor"
T1B_PARTS = ("p1h", "p4")
T1C_PARTS = ("p2", "p3", "p3b")
LOGS = {"p3": "t1c_p3_brgen_trufor_images.jsonl", "p3b": "t1c_p3b_trufor_images.jsonl"}
# TruFor's P2 block: the 24b rerun with per-image pixel counts (Tranche 1 addendum, 15 Dec 2026;
# the same scoring code as P3 / P3b); run 3's block_t1c_trufor_p2.json is not read
P2_COUNTS_BLOCK = "t1c_trufor_p2_counts"
P2_METRICS = ("image_acc_edited", "iou_edited", "f1_pooled")
P3_PARTS = ("all", "unseen_methods")
CSV_SHA_DIFFERS = "its SHA-256 differs from the block's csv_sha256"
AUC_P2_LABEL = (
    "not paired: both on all P2 images; AUC is reported as point values only (ANALYSIS_PLAN "
    "amendment of 14 Dec 2026); no comparison is drawn"
)
TOL = 1e-9  # a headline recomputed from the per-image rows (float sums in another order)
CLASSES = ("real", "generated", "edited")
TRUTH = {
    "real": "real",
    "full_synthetic": "generated",
    "generated": "generated",
    "tampered": "edited",
    "edited": "edited",
}  # phasec.p3b_summary

OURS = {
    "unified": {
        "name": "ours: unified model, seed 42",
        "training": "GenImage SD v1.4 + DiffSeg30k (6 training editors) + COCO val2017 photos "
        "+ SID-Set train subset",
        "p1_head": "unified_s42",
        "p4_head": "unified",
    },
    "detection": {
        "name": "ours: detection model, seed 42",
        "training": "GenImage SD v1.4 only (40k real + 40k generated, seed 42)",
        "like_for_like": "like-for-like (trained on GenImage SD v1.4, as the baseline weights)",
        "p1_head": "detection",
        "p4_head": "detection",
    },
}
OURS_P4_BLOCK = "p4"  # notebook 17: block_p4.json, p4_seed42.csv (both heads)
OURS_P3B = ("block_p3b_postfreeze.json", "p3b_unified_postfreeze_seed42.csv")  # notebook 17d

Stat = Callable[[np.ndarray], float | None]


def block_name(baseline: str, part: str) -> str:
    if baseline == TRUFOR:
        return P2_COUNTS_BLOCK if part == "p2" else f"t1c_trufor_{part}"
    return f"t1b_{T1B[baseline]}_{part}"


# ---- inputs --------------------------------------------------------------------------------


def load_block(phase_c: Path, name: str, res: dict[str, Any]) -> Any:
    """``block_<name>.json`` with its file hash, or PENDING (missing, or no code / GPU recorded)."""
    path = Path(phase_c) / f"block_{name}.json"
    if not path.is_file():
        return registry.pending(path.name)
    block = json.loads(path.read_text())
    prov = block.get("_provenance") or {}
    if not (prov.get("code") or {}).get("src") or not (prov.get("hardware") or {}).get("gpu"):
        return registry.pending(path.name, "incomplete provenance (code or hardware missing)")
    sha = registry.sha256(path)
    res["inputs"][path.name] = {"file": str(path), "sha256": sha}
    return {**block, "_file": str(path), "_sha256": sha}


def code_src(block: Mapping[str, Any]) -> str:
    return block["_provenance"]["code"]["src"]


def hardware_label(block: Mapping[str, Any]) -> str:
    hw = block["_provenance"]["hardware"]
    dtype = str(hw.get("dtype", "")).split(" ")[0]
    return f"{hw['gpu']} {dtype}".strip()


def block_csv(phase_c: Path, block: Mapping[str, Any], res: dict[str, Any]) -> Any:
    """The block's per-image CSV rows; PENDING unless its SHA-256 is the one the block records."""
    fname = block.get("csv")
    if not isinstance(fname, str):
        return registry.pending(Path(block["_file"]).name, "the block names no CSV")
    path = Path(phase_c) / fname
    rows = registry.read_csv(path)
    if registry.is_pending(rows):
        return rows
    sha = registry.sha256(path)
    res["inputs"][fname] = {"file": str(path), "sha256": sha}
    if not block.get("csv_sha256"):
        return registry.pending(fname, "its block records no csv_sha256")
    if block["csv_sha256"] != sha:
        return registry.pending(fname, CSV_SHA_DIFFERS)
    return rows


def log_records(phase_c: Path, fname: str, block: Mapping[str, Any], res: dict[str, Any]) -> Any:
    """The records of a TruFor per-image log, or PENDING unless its header carries the block's
    provenance (the log a resumed block was built from)."""
    path = Path(phase_c) / fname
    if not path.is_file():
        return registry.pending(fname)
    res["inputs"][fname] = {"file": str(path), "sha256": registry.sha256(path)}
    lines = path.read_text().splitlines()
    head = _entry(lines[0]) if lines else None
    if not head or head.get("header", {}).get("provenance") != block.get("_provenance"):
        return registry.pending(fname, "its header is not the block's provenance")
    out = []
    for line in lines[1:]:
        e = _entry(line)
        if e is not None and "record" in e:
            out.append(e["record"])
    return out


def _close(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= TOL


def _differs(got: Mapping[str, Any], ref: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for k in keys:
        if k == "images":
            if got.get(k) != ref.get(k):
                return f"images {got.get(k)} != {ref.get(k)}"
        elif not _close(got.get(k), ref.get(k)):
            return f"{k} {got.get(k)} != {ref.get(k)}"
    return None


def _parse_probs(rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    return [{**r, "probs": json.loads(r["probs"])} for r in rows]


# ---- per-image arrays ----------------------------------------------------------------------


def p1h_arrays(rows: Sequence[Mapping[str, str]], head: str) -> dict[str, np.ndarray]:
    """P1 harmonized rows of ``head``: uid, generator, label and correct (1 - P(real) >= 0.5)."""
    return pcs.p1_rows(rows, head, "harmonized")


def p4_arrays(rows: Sequence[Mapping[str, Any]], head: str) -> dict[str, np.ndarray]:
    """P4 rows of ``head``: correct = (P(real) < 0.5) == (label is not real), as p4_summary."""
    sel = [r for r in rows if r["head"] == head]
    fake = np.array([r["label"] != "real" for r in sel])
    called = np.array([float(r["probs"]["real"]) < 0.5 for r in sel])
    return {
        "uid": np.array([r["uid"] for r in sel]),
        "label": np.array([str(r["label"]) for r in sel]),
        "correct": called == fake,
    }


# ---- statistics of an index (fast forms of the stats helpers) ------------------------------


def mean_stat(correct: Sequence[bool]) -> Stat:
    c = np.asarray(correct, dtype=float)
    return lambda idx: float(c[idx].mean()) if len(idx) else None


def group_mean_stat(correct: Sequence[bool], groups: Sequence[Any]) -> Stat:
    """``stats.mean_over_groups`` (accuracy per generator, then their mean) with bincount."""
    c = np.asarray(correct, dtype=float)
    _, code = np.unique(np.asarray(groups, dtype=object).astype(str), return_inverse=True)
    k = int(code.max()) + 1 if code.size else 0

    def stat(idx: np.ndarray) -> float | None:
        n = np.bincount(code[idx], minlength=k)
        s = np.bincount(code[idx], weights=c[idx], minlength=k)
        keep = n > 0
        return float((s[keep] / n[keep]).mean()) if keep.any() else None

    return stat


def macro_f1_stat(truth: Sequence[str], pred: Sequence[str]) -> Stat:
    """Mean over the three classes of the per-class F1 that is defined (``phasec.p3b_summary``)."""
    t = np.array([CLASSES.index(x) if x in CLASSES else -1 for x in truth])
    p = np.array([CLASSES.index(x) if x in CLASSES else -1 for x in pred])

    def stat(idx: np.ndarray) -> float | None:
        ti, pi = t[idx], p[idx]
        f1s = []
        for c in range(len(CLASSES)):
            tp = int(np.sum((ti == c) & (pi == c)))
            fp = int(np.sum((ti != c) & (ti >= 0) & (pi == c)))
            fn = int(np.sum((ti == c) & (pi != c)))
            if 2 * tp + fp + fn:
                f1s.append(2 * tp / (2 * tp + fp + fn))
        return float(np.mean(f1s)) if f1s else None

    return stat


def pixel_stat(rows: Sequence[Mapping[str, Any]], metric: str) -> Stat:
    return stats.pooled_pixel(
        [int(r["tp"]) for r in rows],
        [int(r["fp"]) for r in rows],
        [int(r["fn"]) for r in rows],
        metric,
    )


def _ci(stat: Stat, n: int, **kw: Any) -> dict[str, Any]:
    return stats.bootstrap_ci(stat, n, **kw)


def _paired(ours: Stat, base: Stat, n: int, total: int, **kw: Any) -> dict[str, Any]:
    out = stats.paired_bootstrap_diff(ours, base, n, **kw)
    out.update(n_scored=n, n_total=total, direction="ours - baseline")
    return out


# ---- our model's per-image rows (checked by phase_c_stats.run, or here) ---------------------


def ours_p1(phase_c: Path, main: Mapping[str, Any], model: str) -> Any:
    """Our P1 CSV for ``model``, if ``phase_c_stats.run`` accepted it (same SHA-256)."""
    head = OURS[model]["p1_head"]
    fname = pcs.P1_FILES[head]
    if registry.is_pending((main.get("p1") or {}).get(head, registry.pending(fname))):
        return registry.pending(fname, "not accepted by the Phase C checks")
    return _same_file(phase_c, fname, main)


def _same_file(phase_c: Path, fname: str, main: Mapping[str, Any]) -> Any:
    rec = (main.get("inputs") or {}).get(fname)
    path = Path(phase_c) / fname
    if not rec or registry.is_pending(rec) or not path.is_file():
        return registry.pending(fname, "not accepted by the Phase C checks")
    if registry.sha256(path) != rec["sha256"]:
        return registry.pending(fname, "changed since the Phase C checks read it")
    return registry.read_csv(path)


def ours_rescore(phase_c: Path, main: Mapping[str, Any], kind: str) -> Any:
    """Seed 42's notebook 17e count rows (P2 or P3) as ``phase_c_stats.pixel_cis`` accepted them."""
    entry = (main.get("pixel_ci") or {}).get(f"s42_{kind}")
    if entry is None or registry.is_pending(entry):
        return entry or registry.pending(f"rescore_s42_{kind}", "not computed")
    return _same_file(phase_c, entry["csv"], main)


def ours_p4(phase_c: Path, main: Mapping[str, Any], res: dict[str, Any]) -> Any:
    """Notebook 17's P4 rows (both heads): the block must be from the main run (code hash and
    hardware) and its CSV must recompute the block's P4 summary of both heads exactly."""
    block = registry.phase_c_blocks(phase_c, [OURS_P4_BLOCK])[OURS_P4_BLOCK]
    if registry.is_pending(block):
        return block
    res["inputs"][Path(block["_file"]).name] = {"file": block["_file"], "sha256": block["_sha256"]}
    ref = main.get("hardware") or {}
    if registry.hardware(block) != ref.get("hardware") or (block.get("_provenance") or {}).get(
        "code"
    ) != ref.get("code"):
        return registry.pending("block_p4.json", "not from the Phase C main run (code or hardware)")
    fname = block.get("csv")
    rows = registry.read_csv(Path(phase_c) / str(fname))
    if registry.is_pending(rows):
        return rows
    res["inputs"][fname] = {
        "file": str(Path(phase_c) / fname),
        "sha256": registry.sha256(Path(phase_c) / fname),
    }
    if block.get("csv_sha256") and block["csv_sha256"] != res["inputs"][fname]["sha256"]:
        return registry.pending(fname, CSV_SHA_DIFFERS)
    rows = _parse_probs(rows)
    for m in OURS.values():
        why = _differs(
            phasec.p4_summary(rows, m["p4_head"]),
            block[m["p4_head"]],
            ("images", "acc", "real_recall", "fake_recall", "ap"),
        )
        if why:
            return registry.pending(
                fname, f"does not recompute block_p4.json ({m['p4_head']}: {why})"
            )
    return rows


def ours_p3b(phase_c: Path, sizes: Mapping[str, tuple[int, int]], res: dict[str, Any]) -> Any:
    """Notebook 17d's P3b rows and, when every per-image IoU and the block's pooled IoU are
    reproduced exactly, their recovered tampered-pixel counts (``paired.recovered_p3b_counts``)."""
    bname, fname = OURS_P3B
    bpath, path = Path(phase_c) / bname, Path(phase_c) / fname
    if not bpath.is_file():
        return registry.pending(bname)
    block = json.loads(bpath.read_text())
    rows = registry.read_csv(path)
    if registry.is_pending(rows):
        return rows
    res["inputs"][bname] = {"file": str(bpath), "sha256": registry.sha256(bpath)}
    res["inputs"][fname] = {"file": str(path), "sha256": registry.sha256(path)}
    if block.get("csv") != fname:
        return registry.pending(fname, f"the block names {block.get('csv')!r}")
    if block.get("csv_sha256") != res["inputs"][fname]["sha256"]:
        return registry.pending(fname, CSV_SHA_DIFFERS)
    ref = block["p3b"]
    s = phasec.p3b_summary([{"label": r["label"], "label_pred": r["label_pred"]} for r in rows])
    why = _differs(s, ref, ("images", "acc", "macro_f1"))
    if why:
        return registry.pending(fname, f"does not recompute {bname}: {why}")
    full = (ref.get("tampered_pixels") or {}).get("iou_edited")
    return {"rows": rows, "recovery": paired.recovered_p3b_counts(rows, sizes, full)}


# ---- the run -------------------------------------------------------------------------------


def run(phase_c: Path, main: Mapping[str, Any], **boot: Any) -> dict[str, Any]:
    """All baseline numbers for the ``baselines``, ``adapter_checks`` and efficiency tables.
    ``main`` is ``phase_c_stats.run(phase_c)``: our rows are used only where it accepted them."""
    phase_c = Path(phase_c)
    res: dict[str, Any] = {
        "inputs": {},
        "blocks": {},
        "results": {},
        "adapter_checks": {},
        "throughput": {},
    }
    blocks = {}
    for b in (*T1B, TRUFOR):
        parts = ("fidelity", *T1B_PARTS) if b in T1B else T1C_PARTS
        for part in parts:
            name = block_name(b, part)
            blk = load_block(phase_c, name, res)
            blocks[name] = blk
            res["blocks"][name] = (
                blk
                if registry.is_pending(blk)
                else {
                    "file": Path(blk["_file"]).name,
                    "sha256": blk["_sha256"],
                    "code": code_src(blk),
                    "label": blk.get("label"),
                    "hardware": hardware_label(blk),
                }
            )
            res["throughput"][name] = blk if registry.is_pending(blk) else phasec.throughput(blk)
    ours = {m: ours_p1(phase_c, main, m) for m in OURS}
    ours_p4_rows = ours_p4(phase_c, main, res)
    for b, low in T1B.items():
        res["adapter_checks"][b] = adapter_check(phase_c, blocks[block_name(b, "fidelity")], res)
        res["results"][(b, "p1h")] = t1b_p1h(
            phase_c, blocks[block_name(b, "p1h")], low, ours, res, **boot
        )
        res["results"][(b, "p4")] = t1b_p4(
            phase_c, blocks[block_name(b, "p4")], low, ours_p4_rows, res, **boot
        )
    res["results"][(TRUFOR, "p2")] = trufor_p2(
        phase_c, blocks[block_name(TRUFOR, "p2")], ours_rescore(phase_c, main, "p2"), res, **boot
    )
    res["results"][(TRUFOR, "p3")] = trufor_p3(
        phase_c, blocks[block_name(TRUFOR, "p3")], ours_rescore(phase_c, main, "p3"), res, **boot
    )
    res["results"][(TRUFOR, "p3b")] = trufor_p3b(
        phase_c, blocks[block_name(TRUFOR, "p3b")], res, **boot
    )
    res["auc"] = auc_rows(blocks, phase_c)
    return res


def _pending_all(block: Any) -> dict[str, Any]:
    return {"pending": block}


def _common(block: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "label": block.get("label"),
        "code": code_src(block),
        "hardware": hardware_label(block),
        "csv": block.get("csv"),
    }


# ---- T1-b: NPR / AIDE ----------------------------------------------------------------------


def t1b_p1h(
    phase_c: Path, block: Any, head: str, ours: Mapping[str, Any], res: dict[str, Any], **boot: Any
) -> dict[str, Any]:
    if registry.is_pending(block):
        return _pending_all(block)
    rows = block_csv(phase_c, block, res)
    if registry.is_pending(rows):
        return _pending_all(rows)
    why = pcs._table_mismatch(rows, block)
    if why:
        return _pending_all(registry.pending(block["csv"], f"does not recompute its block: {why}"))
    d = p1h_arrays(rows, head)
    n = d["uid"].size
    strata = [f"{g}|{f}" for g, f in zip(d["generator"], d["fake"], strict=True)]
    base = group_mean_stat(d["correct"], d["generator"])
    out = {
        **_common(block),
        "images": n,
        "n_total": n,
        "metrics": {
            "mean_acc": {
                "value": block["table"][head]["harmonized"]["mean_acc"],
                "ci": _ci(base, n, strata=strata, **boot),
            }
        },
        "paired": {},
    }
    for m, rows_m in ours.items():
        out["paired"][m] = {
            "mean_acc": _paired_p1h(rows_m, OURS[m]["p1_head"], d, base, strata, **boot)
        }
    return out


def _paired_p1h(
    rows: Any,
    head: str,
    d: Mapping[str, np.ndarray],
    base: Stat,
    strata: Sequence[str],
    **boot: Any,
) -> Any:
    if registry.is_pending(rows):
        return rows
    o = p1h_arrays(rows, head)
    by = {u: i for i, u in enumerate(o["uid"])}
    if set(by) != set(d["uid"]) or len(by) != o["uid"].size:
        return registry.pending(pcs.P1_FILES[head], "not the same P1 harmonized images")
    ix = np.array([by[u] for u in d["uid"]])
    if not np.array_equal(o["generator"][ix], d["generator"]) or not np.array_equal(
        o["fake"][ix], d["fake"]
    ):
        return registry.pending(pcs.P1_FILES[head], "generator or label differs on a shared image")
    n = d["uid"].size
    return _paired(
        group_mean_stat(o["correct"][ix], d["generator"]), base, n, n, strata=strata, **boot
    )


def t1b_p4(
    phase_c: Path, block: Any, head: str, ours_rows: Any, res: dict[str, Any], **boot: Any
) -> dict[str, Any]:
    if registry.is_pending(block):
        return _pending_all(block)
    rows = block_csv(phase_c, block, res)
    if registry.is_pending(rows):
        return _pending_all(rows)
    rows = _parse_probs(rows)
    why = _differs(
        phasec.p4_summary(rows, head),
        block["p4"],
        ("images", "acc", "real_recall", "fake_recall", "ap"),
    )
    if why:
        return _pending_all(registry.pending(block["csv"], f"does not recompute its block: {why}"))
    d = p4_arrays(rows, head)
    n = d["uid"].size
    base = mean_stat(d["correct"])
    out = {
        **_common(block),
        "images": n,
        "n_total": n,
        "metrics": {"acc": {"value": block["p4"]["acc"], "ci": _ci(base, n, **boot)}},
        "paired": {},
    }
    for m, spec in OURS.items():
        out["paired"][m] = {"acc": _paired_p4(ours_rows, spec["p4_head"], d, base, **boot)}
    return out


def _paired_p4(rows: Any, head: str, d: Mapping[str, np.ndarray], base: Stat, **boot: Any) -> Any:
    if registry.is_pending(rows):
        return rows
    o = p4_arrays(rows, head)
    by = {u: i for i, u in enumerate(o["uid"])}
    if set(by) != set(d["uid"]) or len(by) != o["uid"].size:
        return registry.pending("p4_seed42.csv", "not the same P4 images")
    ix = np.array([by[u] for u in d["uid"]])
    if not np.array_equal(o["label"][ix], d["label"]):
        return registry.pending("p4_seed42.csv", "label differs on a shared image")
    n = d["uid"].size
    return _paired(mean_stat(o["correct"][ix]), base, n, n, **boot)


def adapter_check(phase_c: Path, block: Any, res: dict[str, Any]) -> Any:
    """A fidelity block (a check, not a result), recomputed from its CSV: per-generator accuracy,
    the sample hash (SHA-256 of the sorted uids, one per line), means, difference and pass."""
    if registry.is_pending(block):
        return block
    rows = block_csv(phase_c, block, res)
    if registry.is_pending(rows):
        return rows
    f = block["fidelity"]
    uids = sorted({r["uid"] for r in rows})
    sample = hashlib.sha256("\n".join(uids).encode()).hexdigest()
    if sample != f["sample"]["uids_sha256"] or len(uids) != len(rows):
        return registry.pending(block["csv"], "its uids are not the block's sample")
    table = cp4.p1_table([{**r, "p_real": float(r["p_real"])} for r in rows])
    per = next(iter(next(iter(table.values())).values()))["per_generator"]
    ours_pts = {g: 100 * v["acc"] for g, v in per.items()}
    comp = list(f["generators_compared"])
    if any(not _close(ours_pts.get(g), f["ours_per_generator_points"].get(g)) for g in comp):
        return registry.pending(block["csv"], "per-generator accuracy differs from the block")
    ref_mean = float(np.mean([f["reference_accuracy"][g] for g in comp]))
    ours_mean = float(np.mean([ours_pts[g] for g in comp]))
    diff = ours_mean - ref_mean
    passed = abs(diff) <= float(f["tolerance_points"])
    if not (
        _close(ref_mean, f["reference_mean_points"])
        and _close(ours_mean, f["ours_mean_points"])
        and passed == bool(f["passed"])
    ):
        return registry.pending(Path(block["_file"]).name, "its means or pass do not recompute")
    ref = f["reference"]
    return {
        "reference_source": f"{ref['source']}; {ref['where']}",
        "generators_compared": comp,
        "reference_mean": ref_mean,
        "ours": ours_mean,
        "difference": diff,
        "tolerance": float(f["tolerance_points"]),
        "pass": passed,
        "sample_hash": sample,
        "images": len(rows),
        "csv": block["csv"],
        "label": f.get("label", "check, not a result"),
        "code": code_src(block),
        "hardware": hardware_label(block),
    }


# ---- T1-c: TruFor --------------------------------------------------------------------------


def trufor_p2(
    phase_c: Path, block: Any, ours_rows: Any, res: dict[str, Any], **boot: Any
) -> dict[str, Any]:
    """P2 on the images TruFor scored, from the per-image counts of the 24b P2 rerun (Tranche 1
    addendum, 15 Dec 2026): image-level edited accuracy, pooled IoU and F1, each with its CI (the
    image as the unit) and ours - TruFor on the same images. The CSV must recompute the block's
    image count, accuracy and pooled IoU / F1."""
    if registry.is_pending(block):
        return _pending_all(block)
    rows = block_csv(phase_c, block, res)
    if registry.is_pending(rows):
        return _pending_all(rows)
    ref = block["p2"]["all"]
    why = _p2_mismatch(rows, ref)
    if why:
        return _pending_all(registry.pending(block["csv"], f"does not recompute its block: {why}"))
    n = len(rows)
    total = (block.get("coverage") or {}).get("total", n)
    base = _p2_stats(rows)
    out = {
        **_common(block),
        "images": n,
        "n_total": total,
        "metrics": {m: {"value": ref[m], "ci": _ci(base[m], n, **boot)} for m in P2_METRICS},
        "paired": {"unified": {}},
    }
    pr = out["paired"]["unified"]
    if registry.is_pending(ours_rows):
        pr.update(dict.fromkeys(P2_METRICS, ours_rows))
        return out
    by = {r["uid"]: r for r in ours_rows}
    missing = [r["uid"] for r in rows if r["uid"] not in by]
    if missing or len(by) != len(ours_rows):
        why = f"{len(missing)} scored images not in our rows" if missing else "duplicate uids"
        pr.update(dict.fromkeys(P2_METRICS, registry.pending("rescore_counts_s42_p2.csv", why)))
        return out
    ours = _p2_stats([by[r["uid"]] for r in rows])
    pr.update({m: _paired(ours[m], base[m], n, total, **boot) for m in P2_METRICS})
    return out


def _p2_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Stat]:
    return {
        "image_acc_edited": mean_stat([r["label_pred"] == "edited" for r in rows]),
        "iou_edited": pixel_stat(rows, "iou"),
        "f1_pooled": pixel_stat(rows, "f1"),
    }


def _p2_mismatch(rows: Sequence[Mapping[str, str]], ref: Mapping[str, Any]) -> str | None:
    """Why the P2 count rows are not the ones the block pooled, or None."""
    if len(rows) != ref["images"] or len({r["uid"] for r in rows}) != len(rows):
        return f"{len(rows)} rows (unique uids) for {ref['images']} images"
    acc = float(np.mean([r["label_pred"] == "edited" for r in rows])) if rows else None
    if not _close(acc, ref["image_acc_edited"]):
        return "image_acc_edited"
    got = rescore.ratios(rescore.pooled_counts(rows))
    for k in ("iou_edited", "f1_pooled"):
        if not _close(got[k], ref[k]):
            return k
    return None


def trufor_p3(
    phase_c: Path,
    block: Any,
    ours_rows: Any,
    res: dict[str, Any],
    log: str = LOGS["p3"],
    **boot: Any,
) -> dict[str, Any]:
    """P3 on a baseline's scored images (TruFor; R2's DeepLab v3+ with its own ``log``): pooled
    IoU and F1 (all, unseen methods), the BR-Gen source image as the unit (the clusters of our
    notebook 17e rows). A block without ``coverage`` scored every image of its log."""
    if registry.is_pending(block):
        return _pending_all(block)
    rows = block_csv(phase_c, block, res)
    if registry.is_pending(rows):
        return _pending_all(rows)
    recs = log_records(phase_c, log, block, res)
    if registry.is_pending(recs):
        return _pending_all(recs)
    tru = paired._record_counts(recs)
    why = _log_mismatch(recs, tru, rows, block["p3"])
    if why:
        return _pending_all(registry.pending(log, why))
    total = (block.get("coverage") or {}).get("total", len(tru))
    out = {**_common(block), "images": len(tru), "n_total": total, "metrics": {}, "paired": {}}
    by = {} if registry.is_pending(ours_rows) else {r["uid"]: r for r in ours_rows}
    missing = [r["uid"] for r in tru if r["uid"] not in by]
    for part in P3_PARTS:
        t = _p3_part(tru, part)
        clusters = None if missing else [by[r["uid"]]["cluster"] for r in t]
        n_total = len(t) if part != "all" else total
        for m, key in (("iou", "iou_edited"), ("f1", "f1_pooled")):
            name = f"{key}_{part}"
            ci = _ci_p3(t, m, clusters, **boot)
            out["metrics"][name] = {"value": block["p3"][part][key], "ci": ci}
            out["paired"].setdefault("unified", {})[name] = _paired_p3(
                ours_rows, by, missing, t, m, n_total, clusters, **boot
            )
    out["n_scored"] = len(tru)
    return out


def _ci_p3(t: Sequence[Mapping[str, Any]], m: str, clusters: Any, **boot: Any) -> Any:
    """TruFor's P3 CI with the BR-Gen source image as the unit, or PENDING without clusters."""
    if clusters is None:
        return registry.pending(
            "rescore_counts_s42_p3.csv", "the source-image clusters come from our P3 rows"
        )
    return _ci(pixel_stat(t, m), len(t), clusters=clusters, **boot)


def _paired_p3(
    ours_rows: Any,
    by: Mapping[str, Any],
    missing: Sequence[str],
    t: Sequence[Mapping[str, Any]],
    m: str,
    n_total: int,
    clusters: Any,
    **boot: Any,
) -> Any:
    """Ours - TruFor on TruFor's scored P3 images, or PENDING when our rows are missing."""
    if registry.is_pending(ours_rows):
        return ours_rows
    if missing:
        return registry.pending(
            "rescore_counts_s42_p3.csv", f"{len(missing)} scored images not in our rows"
        )
    o = [by[r["uid"]] for r in t]
    return _paired(pixel_stat(o, m), pixel_stat(t, m), len(t), n_total, clusters=clusters, **boot)


def _log_mismatch(
    recs: Sequence[Mapping[str, Any]],
    tru: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, str]],
    p3: Mapping[str, Any],
) -> str | None:
    """Why a per-image log is not the one the block and its CSV were built from, or None: the
    uids, and per part (all images, unseen methods) the image count and pooled IoU / F1."""
    if {r["uid"] for r in recs} != {r["uid"] for r in rows} or len(recs) != len(rows):
        return "its scored uids are not the CSV's"
    for part in P3_PARTS:
        ref = p3[part]
        t = _p3_part(tru, part)
        if len(t) != ref["images"]:
            return f"{part}: {len(t)} images, the block has {ref['images']}"
        c = rescore.ratios(rescore.pooled_counts(t))
        if not (
            _close(c["iou_edited"], ref["iou_edited"]) and _close(c["f1_pooled"], ref["f1_pooled"])
        ):
            return f"{part}: its counts do not recompute the block's pooled IoU / F1"
    return None


def _p3_part(tru: Sequence[Mapping[str, Any]], part: str) -> list[Mapping[str, Any]]:
    """The scored P3 images of a part: all, or those not edited with the seen editor."""
    if part == "all":
        return list(tru)
    return [r for r in tru if phasec.brgen_parts(r["uid"])["method"] != rescore.SEEN_EDITOR]


def trufor_p3b(phase_c: Path, block: Any, res: dict[str, Any], **boot: Any) -> dict[str, Any]:
    """P3b on TruFor's scored images: accuracy and macro F1 (image), and on the unflagged tampered
    images pooled IoU and F1 (image); ours only where its recovered counts reproduce 17d exactly."""
    if registry.is_pending(block):
        return _pending_all(block)
    rows = block_csv(phase_c, block, res)
    if registry.is_pending(rows):
        return _pending_all(rows)
    recs = log_records(phase_c, LOGS["p3b"], block, res)
    if registry.is_pending(recs):
        return _pending_all(recs)
    ref = block["p3b"]
    img = phasec.p3b_summary([{"label": r["label"], "label_pred": r["label_pred"]} for r in rows])
    why = _differs(img, ref, ("images", "acc", "macro_f1"))
    px = [r for r in recs if "mask" in r and not r.get("mask_aspect_mismatch")]
    tru_px = paired._record_counts(px)
    tp_ref = ref["tampered_pixels"]
    if why is None and ({r["uid"] for r in recs} != {r["uid"] for r in rows}):
        why = "its uids are not the CSV's"
    if why is None:
        c = rescore.ratios(rescore.pooled_counts(tru_px)) if tru_px else {}
        if len(tru_px) != tp_ref["images"] or not _close(c.get("iou_edited"), tp_ref["iou_edited"]):
            why = "its tampered-pixel counts do not recompute the block"
    if why:
        return _pending_all(registry.pending(f"{block['csv']} / {LOGS['p3b']}", why))
    total = block["coverage"]["total"]
    n = len(rows)
    truth = [TRUTH.get(r["label"], r["label"]) for r in rows]
    acc_b = mean_stat([t == r["label_pred"] for t, r in zip(truth, rows, strict=True)])
    f1_b = macro_f1_stat(truth, [r["label_pred"] for r in rows])
    out = {
        **_common(block),
        "images": n,
        "n_total": total,
        "n_scored": n,
        "paired": {},
        "pixel_images": len(tru_px),
        "metrics": {
            "acc": {"value": ref["acc"], "ci": _ci(acc_b, n, **boot)},
            "macro_f1": {"value": ref["macro_f1"], "ci": _ci(f1_b, n, **boot)},
            "tampered_iou_edited": {
                "value": tp_ref["iou_edited"],
                "ci": _ci(pixel_stat(tru_px, "iou"), len(tru_px), **boot),
            },
            "tampered_f1_pooled": {
                "value": tp_ref["f1_pooled"],
                "ci": _ci(pixel_stat(tru_px, "f1"), len(tru_px), **boot),
            },
        },
    }
    sizes = {
        r["uid"]: (1, sum(int(r["mask"][k]) for k in ("tp", "fp", "fn", "tn")))
        for r in recs
        if "mask" in r
    }  # TruFor scores the whole image: H x W
    ours = ours_p3b(phase_c, sizes, res)
    out["paired"]["unified"] = _paired_p3b(ours, rows, truth, acc_b, f1_b, tru_px, total, **boot)
    if not registry.is_pending(ours):
        rec = ours["recovery"]
        out["recovery_check"] = {
            k: rec[k] for k in ("ok", "images", "pooled_iou_recovered", "pooled_iou_block")
        }
        out["recovery_check"]["not_reproduced"] = len(rec["not_reproduced"])
    return out


def _paired_p3b(
    ours: Any,
    rows: Sequence[Mapping[str, str]],
    truth: Sequence[str],
    acc_b: Stat,
    f1_b: Stat,
    tru_px: Sequence[Mapping[str, Any]],
    total: int,
    **boot: Any,
) -> dict[str, Any]:
    keys = ("acc", "macro_f1", "tampered_iou_edited", "tampered_f1_pooled")
    if registry.is_pending(ours):
        return dict.fromkeys(keys, ours)
    by = {str(r["uid"]): r for r in ours["rows"]}
    missing = [r["uid"] for r in rows if r["uid"] not in by]
    if missing:
        return dict.fromkeys(
            keys, registry.pending(OURS_P3B[1], f"{len(missing)} scored images not in our rows")
        )
    o = [by[r["uid"]] for r in rows]
    n = len(rows)
    out: dict[str, Any] = {
        "acc": _paired(
            mean_stat([t == r["label_pred"] for t, r in zip(truth, o, strict=True)]),
            acc_b,
            n,
            total,
            **boot,
        ),
        "macro_f1": _paired(
            macro_f1_stat(truth, [r["label_pred"] for r in o]), f1_b, n, total, **boot
        ),
    }
    rec = ours["recovery"]
    if not rec["ok"]:
        out["tampered_iou_edited"] = out["tampered_f1_pooled"] = registry.pending(
            OURS_P3B[1], paired.NOT_REPRODUCED
        )
        return out
    if any(r["uid"] not in rec["counts"] for r in tru_px):
        out["tampered_iou_edited"] = out["tampered_f1_pooled"] = registry.pending(
            OURS_P3B[1], paired.NO_COUNTS
        )
        return out
    op = [rec["counts"][r["uid"]] for r in tru_px]
    m = len(tru_px)
    for name, metric in (("tampered_iou_edited", "iou"), ("tampered_f1_pooled", "f1")):
        out[name] = _paired(pixel_stat(op, metric), pixel_stat(tru_px, metric), m, m, **boot)
    return out


# ---- AUC: point values, not paired ---------------------------------------------------------


def auc_rows(blocks: Mapping[str, Any], phase_c: Path) -> dict[str, Any]:
    """TruFor's pixel AUC (its scored images) and ours (all images), labelled "not paired"."""
    out: dict[str, Any] = {
        "label": paired.AUC_LABEL,
        "labels": {"p2": AUC_P2_LABEL, "p3": paired.AUC_LABEL, "p3b": paired.AUC_LABEL},
    }
    ours_blocks = registry.phase_c_blocks(phase_c, ["s42_p2", "s42_p3"])
    p3b_path = Path(phase_c) / OURS_P3B[0]
    p3b: Any = registry.pending(OURS_P3B[0])
    if p3b_path.is_file():
        p3b = {**json.loads(p3b_path.read_text()), "_file": str(p3b_path),
               "_sha256": registry.sha256(p3b_path)}  # fmt: skip
    spec = {
        "p2": (("p2", "all"), ours_blocks["s42_p2"], ("p2", "all")),
        "p3": (("p3", "all"), ours_blocks["s42_p3"], ("p3", "all")),
        "p3b": (("p3b", "tampered_pixels"), p3b, ("p3b", "tampered_pixels")),
    }
    for part, (tkey, ob, okey) in spec.items():
        tb = blocks[block_name(TRUFOR, part)]
        out[part] = {
            "trufor": _dig(tb, (*tkey, "auc_pixel")),
            "ours": _dig(ob, (*okey, "auc_pixel")),
            "ours_source": None if registry.is_pending(ob) else {
                "file": tables_path(ob["_file"]), "sha256": ob["_sha256"],
                "hardware": registry.hardware(ob) or ""},
        }  # fmt: skip
    return out


def tables_path(path: str) -> str:
    """``runs/phase_c/<name>``, as the other rows' sources are written."""
    return f"runs/phase_c/{Path(path).name}"


def _dig(block: Any, keys: Sequence[str]) -> Any:
    if registry.is_pending(block):
        return block
    v: Any = block
    for k in keys:
        if not isinstance(v, Mapping) or k not in v:
            return registry.pending(Path(str(block.get("_file", "block"))).name, f"no {k}")
        v = v[k]
    return v
