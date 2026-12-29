"""Localization references after the r14 review (post hoc; ANALYSIS_PLAN amendment of 29 Dec 2026).

From the saved per-image TP / FP / FN / TN at threshold 0.5 only (no new inference):

- **mark-every-pixel reference:** every pixel predicted edited, so its pooled IoU is the edited
  share of the pixels of the same images and its MCC is undefined (0 by convention);
- **pooled MCC** beside pooled IoU, for ours (three seeds), DeepLab v3+ (R2), TruFor (T1-c) and
  SIDA-7B (R3, gated and mask-always);
- **DiffSeg30k (P2, the 1,948 images outside the CP4 dev hold-out):** all, real-photo base,
  AI-generated base; each on all edited pixels and on held-out-editor pixels (``ho_*``);
- **BR-Gen (P3, 6,000):** all, unseen editors, clean (ImageNet and Places, unseen editors), and
  region and source within the unseen editors;
- **paired differences** ours (seed 42) minus each baseline on the same images, IoU and MCC,
  bootstrap 95% CI (10,000 resamples, seed 42; the BR-Gen source image as cluster). SIDA gated
  is paired with ours gated (``r3.COMPARISONS``). Descriptive: no p, no family, no rule.

Counts rebuilt from rounded per-image shares (``r3.counts_rebuilt``; DeepLab and SIDA on P3 when
only their CSVs are read) take TN from our image's pixel count and are labelled as rebuilt.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eviground.baselines import paired
from eviground.eval import rescore
from reporting import baselines as bl
from reporting import errors, p2rest, r3, registry, stats

SEEDS = (42, 123, 2026)
MAIN_SEED = 42
CLEAN_SOURCES = ("ImageNet", "Places")
KEYS = ("tp", "fp", "fn", "tn")
HO = {"tp": "ho_tp", "fp": "ho_fp", "fn": "ho_fn", "tn": "ho_tn"}
# (name, label) in table order; "ours" is seed 42
MODELS = (
    ("deeplab", "DeepLab v3+ (R2, post hoc)"),
    ("trufor", "TruFor (T1-c)"),
    ("sida_mask", "SIDA-7B, mask always (upper bound)"),
    ("sida_gated", "SIDA-7B, gated (main SIDA reading)"),
)
GATED = {"sida_gated"}  # paired with ours gated (r3.COMPARISONS)
REVIEW = {  # the merged review's values, compared in the report (29 Dec 2026)
    ("p3", "all", "mark_all_iou"): 0.563,
    ("p2", "all", "mark_all_iou"): 0.367,
    ("p3", "all", "ours_mcc"): 0.254,
    ("p2", "all", "ours_mcc"): 0.492,
    ("p3", "all", "deeplab_mcc"): 0.160,
    ("p2", "all", "deeplab_mcc"): 0.548,
    ("p3", "all", "trufor_mcc"): 0.096,
}
REVIEW_TOL = 0.001


# ------------------------------------------------------------------ metrics from summed counts
def summed(counts: Sequence[Mapping[str, int]]) -> dict[str, int]:
    return {k: int(sum(int(c[k]) for c in counts)) for k in KEYS}


def iou(c: Mapping[str, int]) -> float | None:
    den = c["tp"] + c["fp"] + c["fn"]
    return c["tp"] / den if den else None


def mcc(c: Mapping[str, int]) -> tuple[float, bool]:
    """(MCC, defined). Undefined (a zero factor under the root) gives 0 by convention."""
    tp, fp, fn, tn = (float(c[k]) for k in KEYS)
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if den <= 0:
        return 0.0, False
    return (tp * tn - fp * fn) / math.sqrt(den), True


def mark_all(c: Mapping[str, int]) -> dict[str, int]:
    """The counts of marking every pixel edited, from the true counts of the same pixels."""
    pos, neg = c["tp"] + c["fn"], c["fp"] + c["tn"]
    return {"tp": pos, "fp": neg, "fn": 0, "tn": 0}


def summary(counts: Sequence[Mapping[str, int]]) -> dict[str, Any]:
    c = summed(counts)
    m, ok = mcc(c)
    return {"images": len(counts), "iou": iou(c), "mcc": m, "mcc_defined": ok, "counts": c}


def _stat(counts: Sequence[Mapping[str, int]], metric: str) -> Callable[[np.ndarray], float | None]:
    arr = np.array([[int(c[k]) for k in KEYS] for c in counts], dtype=float)

    def stat(idx: np.ndarray) -> float | None:
        tp, fp, fn, tn = arr[idx].sum(axis=0)
        if metric == "iou":
            den = tp + fp + fn
            return float(tp / den) if den else None
        d = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        return float((tp * tn - fp * fn) / math.sqrt(d)) if d > 0 else 0.0

    return stat


# ------------------------------------------------------------------ per-image count rows
def counts_of(row: Mapping[str, Any], heldout: bool = False) -> dict[str, int] | None:
    """A row's (held-out-pixel) counts, or None when the row has no held-out split."""
    keys = HO if heldout else {k: k for k in KEYS}
    if any(v not in row or row[v] in ("", None) for v in keys.values()):
        return None
    return {k: int(row[v]) for k, v in keys.items()}


def gated(c: Mapping[str, int], called_edited: bool) -> dict[str, int]:
    """An image the detector does not call edited shows no mask (r3._ours_counts)."""
    if called_edited:
        return dict(c)
    return {"tp": 0, "fp": 0, "fn": c["tp"] + c["fn"], "tn": c["fp"] + c["tn"]}


def with_tn(tpfpfn: Sequence[int], pixels: int) -> dict[str, int]:
    """Counts rebuilt without TN (r3.counts_rebuilt): TN from the image's pixel count."""
    tp, fp, fn = (int(x) for x in tpfpfn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": int(pixels) - tp - fp - fn}


# ------------------------------------------------------------------ subsets
def subsets(kind: str, meta: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, list[str]]]:
    """(name, uids) in table order; ``meta`` is our seed-42 rows by uid."""
    uids = sorted(meta)
    if kind == "p2":
        return [
            ("all", uids),
            ("real-photo base", [u for u in uids if meta[u]["base_type"] == "real"]),
            ("AI-generated base", [u for u in uids if meta[u]["base_type"] == "ai"]),
        ]
    unseen = [u for u in uids if meta[u]["method"] != rescore.SEEN_EDITOR]
    out = [
        ("all", uids),
        ("unseen editors", unseen),
        (
            "clean (ImageNet + Places, unseen)",
            [u for u in unseen if meta[u]["source"] in CLEAN_SOURCES],
        ),
    ]
    for key, label in (("region", "region"), ("source", "source")):
        for v in sorted({meta[u][key] for u in unseen}):
            out.append((f"unseen, {label} {v}", [u for u in unseen if meta[u][key] == v]))
    return out


# ------------------------------------------------------------------ the comparison
def compare(
    kind: str,
    meta: Mapping[str, Mapping[str, Any]],
    seeds: Mapping[int, Mapping[str, Mapping[str, Any]]],
    models: Mapping[str, Any],
    heldout: bool = False,
    **boot: Any,
) -> list[dict[str, Any]]:
    """Per subset: the mark-every-pixel reference, our seeds, each model and ours - model.

    ``seeds``: our rows by seed and uid (seed 42 = ``meta``); ``models``: per model
    ``{uid: counts}`` or PENDING. Paired rows use the images both scored."""
    out = []
    ours = seeds[MAIN_SEED]
    for name, uids in subsets(kind, meta):
        ours_c = {u: counts_of(ours[u], heldout) for u in uids}
        if any(c is None for c in ours_c.values()):
            out.append({"subset": name, "pending": "our rows have no held-out-pixel counts"})
            continue
        row: dict[str, Any] = {
            "subset": name,
            "images": len(uids),
            "mark_all": summary([mark_all(ours_c[u]) for u in uids]),
            "seeds": {},
            "models": {},
        }
        for s, rows in seeds.items():
            cs = [counts_of(rows[u], heldout) for u in uids]
            row["seeds"][s] = (
                registry.pending(f"rescore_counts_s{s}_{kind}.csv", "no held-out-pixel counts")
                if any(c is None for c in cs)
                else summary(cs)
            )
        ok = [row["seeds"][s] for s in seeds if not registry.is_pending(row["seeds"][s])]
        if len(ok) == len(seeds):
            row["seed_summary"] = {
                m: stats.seed_summary([v[m] for v in ok]) for m in ("iou", "mcc")
            }
        clusters_all = {u: meta[u].get("cluster") for u in uids}
        for m, _label in MODELS:
            mc = models.get(m)
            if mc is None or registry.is_pending(mc):
                row["models"][m] = mc if mc is not None else registry.pending(m, "not loaded")
                continue
            got = {u: mc[u] for u in uids if u in mc and not u.startswith("_")}
            if heldout:
                got = {u: c for u, c in got.items() if c.get("ho") is not None}
                if len(got) < len(uids):
                    row["models"][m] = registry.pending(m, "its counts have no held-out split")
                    continue
                got = {u: c["ho"] for u, c in got.items()}
            else:
                got = {u: c["all"] for u, c in got.items()}
            shared = [u for u in uids if u in got]
            if not shared:
                row["models"][m] = registry.pending(m, "no shared images")
                continue
            if m in GATED:
                o = [gated(ours_c[u], ours[u]["label_pred"] == "edited") for u in shared]
            else:
                o = [ours_c[u] for u in shared]
            b = [got[u] for u in shared]
            kw = {"clusters": [clusters_all[u] for u in shared]} if kind == "p3" else {}
            entry = {
                "images": len(shared),
                "model": summary(b),
                "ours": summary(o),
                "mark_all": summary([mark_all(ours_c[u]) for u in shared]),
                "rebuilt": bool(mc.get("_rebuilt")),
            }
            for metric in ("iou", "mcc"):
                d = stats.paired_bootstrap_diff(
                    _stat(o, metric), _stat(b, metric), len(shared), **kw, **boot
                )
                entry[f"diff_{metric}"] = {k: d[k] for k in ("estimate", "lo", "hi")}
            row["models"][m] = entry
        out.append(row)
    return out


def review_check(res: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The repository's values against the merged review's; every difference is listed."""
    out = []
    for (kind, subset, what), ref in REVIEW.items():
        rows = {r["subset"]: r for r in res[kind]["all_pixels"] if "pending" not in r}
        r = rows.get(subset)
        got = None
        if r is not None:
            if what == "mark_all_iou":
                got = r["mark_all"]["iou"]
            elif what == "ours_mcc":
                got = r["seeds"][MAIN_SEED]["mcc"]
            else:
                e = r["models"].get(what.split("_")[0])
                got = None if e is None or registry.is_pending(e) else e["model"]["mcc"]
        diff = None if got is None else got - ref
        out.append(
            {
                "set": kind,
                "subset": subset,
                "value": what,
                "review": ref,
                "repository": got,
                "difference": diff,
                "agrees": diff is not None and abs(diff) <= REVIEW_TOL,
            }
        )
    return out


def compute(
    meta: Mapping[str, Mapping[str, Mapping[str, Any]]],
    seeds: Mapping[str, Mapping[int, Mapping[str, Mapping[str, Any]]]],
    models: Mapping[str, Mapping[str, Any]],
    **boot: Any,
) -> dict[str, Any]:
    """Both sets; ``meta[kind]`` / ``seeds[kind]`` / ``models[kind]`` per set ("p2", "p3")."""
    res: dict[str, Any] = {}
    for kind in ("p2", "p3"):
        res[kind] = {"all_pixels": compare(kind, meta[kind], seeds[kind], models[kind], **boot)}
        if kind == "p2":
            res[kind]["heldout_pixels"] = compare(
                kind, meta[kind], seeds[kind], models[kind], heldout=True, **boot
            )
    res["review_check"] = review_check(res)
    return res


# ------------------------------------------------------------------ inputs (notebook 20)
def model_counts_direct(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """{uid: {"all": counts, "ho": held-out counts or None}} from count rows with TN."""
    return {r["uid"]: {"all": counts_of(r), "ho": counts_of(r, heldout=True)} for r in rows}


def model_counts_rebuilt(
    rebuilt: Mapping[str, Sequence[int]], pixels: Mapping[str, int]
) -> dict[str, Any]:
    out: dict[str, Any] = {
        u: {"all": with_tn(c, pixels[u]), "ho": None} for u, c in rebuilt.items()
    }
    out["_rebuilt"] = True
    return out


def run(
    phase_c: Path,
    main: Mapping[str, Any],
    checkpoints: Path,
    r3_dir: Path,
    expected_dev: str | None = p2rest.DEV_SHA256,
    sizes: tuple[int, int, int] | None = (p2rest.P2_ALL, p2rest.P2_DEV, p2rest.P2_REST),
    **boot: Any,
) -> dict[str, Any]:
    """Notebook 20: every input as its own table accepted it, then ``compute``. Anything missing
    leaves its part PENDING."""
    phase_c, r3_dir = Path(phase_c), Path(r3_dir)
    res: dict[str, Any] = {"inputs": {}}
    dev = p2rest.load_dev(checkpoints, expected_dev)
    seeds: dict[str, dict[int, Any]] = {"p2": {}, "p3": {}}
    for kind in ("p2", "p3"):
        for s in SEEDS:
            entry = (main.get("pixel_ci") or {}).get(f"s{s}_{kind}")
            if entry is None or registry.is_pending(entry):
                return {
                    "pending": entry or registry.pending(f"rescore_s{s}_{kind}", "not accepted")
                }
            rows = registry.read_csv(phase_c / entry["csv"])
            if registry.is_pending(rows):
                return {"pending": rows}
            res["inputs"][entry["csv"]] = main["inputs"].get(entry["csv"]) or {
                "file": str(phase_c / entry["csv"]),
                "sha256": registry.sha256(phase_c / entry["csv"]),
            }
            if kind == "p2":
                if registry.is_pending(dev):
                    return {"pending": dev}
                rows = p2rest.split_rows(rows, dev["uids"], sizes)
                if registry.is_pending(rows):
                    return {"pending": rows}
            seeds[kind][s] = {r["uid"]: r for r in rows}
    meta = {k: seeds[k][MAIN_SEED] for k in seeds}
    pixels = {k: {u: int(r["pixels"]) for u, r in meta[k].items()} for k in meta}
    models: dict[str, dict[str, Any]] = {"p2": {}, "p3": {}}
    # DeepLab v3+: both blocks from one run, CSV and P3 log checked against their blocks
    dl = errors._deeplab(phase_c, res)
    models["p2"]["deeplab"] = (
        dl["p2"] if registry.is_pending(dl["p2"]) else model_counts_direct(dl["p2"])
    )
    models["p3"]["deeplab"] = (
        dl["p3"] if registry.is_pending(dl["p3"]) else model_counts_direct(dl["p3"])
    )
    # TruFor: the P2 count CSV and the P3 log, each recomputing its block
    b2 = bl.load_block(phase_c, "t1c_trufor_p2_counts", res)
    rows = b2 if registry.is_pending(b2) else bl.block_csv(phase_c, b2, res)
    if not registry.is_pending(rows) and (why := bl._p2_mismatch(rows, b2["p2"]["all"])):
        rows = registry.pending(b2["csv"], f"does not recompute its block: {why}")
    models["p2"]["trufor"] = rows if registry.is_pending(rows) else model_counts_direct(rows)
    b3 = bl.load_block(phase_c, "t1c_trufor_p3", res)
    tru: Any = b3
    if not registry.is_pending(b3):
        rows3 = bl.block_csv(phase_c, b3, res)
        recs = (
            rows3 if registry.is_pending(rows3) else bl.log_records(phase_c, bl.LOGS["p3"], b3, res)
        )
        if registry.is_pending(recs):
            tru = recs
        else:
            tru = paired._record_counts(recs)
            if why := bl._log_mismatch(recs, tru, rows3, b3["p3"]):
                tru = registry.pending(bl.LOGS["p3"], why)
    models["p3"]["trufor"] = tru if registry.is_pending(tru) else model_counts_direct(tru)
    # SIDA-7B: the R3 count CSVs, each recomputing its block (P3 rebuilt within r3.REBUILD_TOL)
    for kind in ("p2", "p3"):
        block = r3._load(r3_dir / f"block_{r3.BLOCKS[kind]}.json", res)
        heads = {
            h: (
                block
                if registry.is_pending(block)
                else r3._csv(r3_dir / r3.csv_name(block, kind, h), res)
            )
            for h in r3.HEADS
        }
        for head, name in (("sida", "sida_mask"), ("sida_gated", "sida_gated")):
            rows = heads[head]
            if registry.is_pending(block) or registry.is_pending(rows):
                models[kind][name] = block if registry.is_pending(block) else rows
                continue
            uids = [r["uid"] for r in rows]
            got = r3._head_counts(kind, block, {head: rows}, meta[kind], uids)
            if registry.is_pending(got):
                models[kind][name] = got
            elif kind == "p2":
                models[kind][name] = model_counts_direct(rows)
            else:
                models[kind][name] = model_counts_rebuilt(got[head], pixels[kind])
    out = compute(meta, seeds, models, **boot)
    out["inputs"] = res["inputs"]
    return out
