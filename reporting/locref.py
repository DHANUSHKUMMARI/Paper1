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
def _seed_rows(
    kind: str, uids: Sequence[str], seeds: Mapping[int, Mapping[str, Any]], heldout: bool
) -> tuple[dict[int, Any], Any]:
    """Each seed's pooled IoU / MCC on ``uids``, and their mean and SD (None if one is missing)."""
    out: dict[int, Any] = {}
    for s, rows in seeds.items():
        cs = [counts_of(rows[u], heldout) for u in uids]
        missing = any(c is None for c in cs)
        why = "no held-out-pixel counts"
        out[s] = (
            registry.pending(f"rescore_counts_s{s}_{kind}.csv", why) if missing else summary(cs)
        )
    ok = [v for v in out.values() if not registry.is_pending(v)]
    if len(ok) != len(seeds):
        return out, None
    return out, {m: stats.seed_summary([v[m] for v in ok]) for m in ("iou", "mcc")}


def _model_counts(mc: Any, name: str, uids: Sequence[str], heldout: bool) -> Any:
    """A model's counts on ``uids`` it scored (held-out split when asked), or PENDING."""
    if mc is None or registry.is_pending(mc):
        return mc if mc is not None else registry.pending(name, "not loaded")
    got = {u: mc[u] for u in uids if u in mc}
    if heldout:
        if any(c.get("ho") is None for c in got.values()) or len(got) < len(uids):
            return registry.pending(name, "its counts have no held-out split")
        return {u: c["ho"] for u, c in got.items()}
    got = {u: c["all"] for u, c in got.items()}
    return got if got else registry.pending(name, "no shared images")


def _pair_entry(
    kind: str,
    name: str,
    shared: Sequence[str],
    ours_c: Mapping[str, Mapping[str, int]],
    ours: Mapping[str, Mapping[str, Any]],
    got: Mapping[str, Mapping[str, int]],
    meta: Mapping[str, Mapping[str, Any]],
    rebuilt: bool,
    **boot: Any,
) -> dict[str, Any]:
    """Ours - model on the shared images, IoU and MCC, with the model's own values."""
    if name in GATED:
        o = [gated(ours_c[u], ours[u]["label_pred"] == "edited") for u in shared]
    else:
        o = [ours_c[u] for u in shared]
    b = [got[u] for u in shared]
    kw = {"clusters": [meta[u].get("cluster") for u in shared]} if kind == "p3" else {}
    entry = {
        "images": len(shared),
        "model": summary(b),
        "ours": summary(o),
        "mark_all": summary([mark_all(ours_c[u]) for u in shared]),
        "rebuilt": rebuilt,
    }
    for metric in ("iou", "mcc"):
        d = stats.paired_bootstrap_diff(
            _stat(o, metric), _stat(b, metric), len(shared), **kw, **boot
        )
        entry[f"diff_{metric}"] = {k: d[k] for k in ("estimate", "lo", "hi")}
    return entry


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
        seed_rows, seed_sum = _seed_rows(kind, uids, seeds, heldout)
        row: dict[str, Any] = {
            "subset": name,
            "images": len(uids),
            "mark_all": summary([mark_all(ours_c[u]) for u in uids]),
            "seeds": seed_rows,
            "models": {},
        }
        if seed_sum is not None:
            row["seed_summary"] = seed_sum
        for m, _label in MODELS:
            mc = models.get(m)
            got = _model_counts(mc, m, uids, heldout)
            if registry.is_pending(got):
                row["models"][m] = got
                continue
            shared = [u for u in uids if u in got]
            rebuilt = bool(mc.get("_rebuilt"))
            row["models"][m] = _pair_entry(
                kind, m, shared, ours_c, ours, got, meta, rebuilt, **boot
            )
        out.append(row)
    return out


def _review_value(r: Mapping[str, Any] | None, what: str) -> float | None:
    if r is None:
        return None
    if what == "mark_all_iou":
        return r["mark_all"]["iou"]
    if what == "ours_mcc":
        return r["seeds"][MAIN_SEED]["mcc"]
    e = r["models"].get(what.split("_")[0])
    return None if e is None or registry.is_pending(e) else e["model"]["mcc"]


def review_check(res: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The repository's values against the merged review's; every difference is listed."""
    out = []
    for (kind, subset, what), ref in REVIEW.items():
        rows = {r["subset"]: r for r in res[kind]["all_pixels"] if "pending" not in r}
        got = _review_value(rows.get(subset), what)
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


def _ours_rows(
    phase_c: Path,
    main: Mapping[str, Any],
    kind: str,
    seed: int,
    dev: Any,
    sizes: tuple[int, int, int] | None,
    res: dict[str, Any],
) -> Any:
    """One seed's rows of one set, as the Phase C checks accepted them, or PENDING."""
    entry = (main.get("pixel_ci") or {}).get(f"s{seed}_{kind}")
    if entry is None or registry.is_pending(entry):
        return entry or registry.pending(f"rescore_s{seed}_{kind}", "not accepted")
    path = phase_c / entry["csv"]
    rows = registry.read_csv(path)
    if registry.is_pending(rows):
        return rows
    rec = (main.get("inputs") or {}).get(entry["csv"])
    res["inputs"][entry["csv"]] = rec or {"file": str(path), "sha256": registry.sha256(path)}
    if kind != "p2":
        return rows
    return dev if registry.is_pending(dev) else p2rest.split_rows(rows, dev["uids"], sizes)


def _ours_seeds(
    phase_c: Path,
    main: Mapping[str, Any],
    dev: Any,
    sizes: tuple[int, int, int] | None,
    res: dict[str, Any],
) -> Any:
    """Our rows per set and seed (P2 outside the dev list), or the first PENDING."""
    seeds: dict[str, dict[int, Any]] = {"p2": {}, "p3": {}}
    for kind in seeds:
        for s in SEEDS:
            rows = _ours_rows(phase_c, main, kind, s, dev, sizes, res)
            if registry.is_pending(rows):
                return rows
            seeds[kind][s] = {r["uid"]: r for r in rows}
    return seeds


def _direct_or(x: Any) -> Any:
    return x if registry.is_pending(x) else model_counts_direct(x)


def _trufor(phase_c: Path, res: dict[str, Any]) -> dict[str, Any]:
    """TruFor's P2 count CSV and P3 log, each recomputing its block."""
    b2 = bl.load_block(phase_c, "t1c_trufor_p2_counts", res)
    rows = b2 if registry.is_pending(b2) else bl.block_csv(phase_c, b2, res)
    if not registry.is_pending(rows) and (why := bl._p2_mismatch(rows, b2["p2"]["all"])):
        rows = registry.pending(b2["csv"], f"does not recompute its block: {why}")
    b3 = bl.load_block(phase_c, "t1c_trufor_p3", res)
    tru: Any = b3
    if not registry.is_pending(b3):
        rows3 = bl.block_csv(phase_c, b3, res)
        recs = rows3
        if not registry.is_pending(rows3):
            recs = bl.log_records(phase_c, bl.LOGS["p3"], b3, res)
        tru = recs
        if not registry.is_pending(recs):
            tru = paired._record_counts(recs)
            if why := bl._log_mismatch(recs, tru, rows3, b3["p3"]):
                tru = registry.pending(bl.LOGS["p3"], why)
    return {"p2": _direct_or(rows), "p3": _direct_or(tru)}


def _sida(
    r3_dir: Path, kind: str, meta: Mapping[str, Any], pixels: Mapping[str, int], res: dict
) -> dict[str, Any]:
    """SIDA-7B's two heads from the R3 count CSVs, each recomputing its block."""
    block = r3._load(r3_dir / f"block_{r3.BLOCKS[kind]}.json", res)
    out: dict[str, Any] = {}
    for head, name in (("sida", "sida_mask"), ("sida_gated", "sida_gated")):
        if registry.is_pending(block):
            out[name] = block
            continue
        rows = r3._csv(r3_dir / r3.csv_name(block, kind, head), res)
        if registry.is_pending(rows):
            out[name] = rows
            continue
        got = r3._head_counts(kind, block, {head: rows}, meta, [r["uid"] for r in rows])
        if registry.is_pending(got):
            out[name] = got
        elif kind == "p2":
            out[name] = model_counts_direct(rows)
        else:
            out[name] = model_counts_rebuilt(got[head], pixels)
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
    seeds = _ours_seeds(phase_c, main, dev, sizes, res)
    if registry.is_pending(seeds):
        return {"pending": seeds}
    meta = {k: seeds[k][MAIN_SEED] for k in seeds}
    pixels = {k: {u: int(r["pixels"]) for u, r in meta[k].items()} for k in meta}
    dl = errors._deeplab(phase_c, res)  # both blocks from one run, CSV and P3 log checked
    tru = _trufor(phase_c, res)
    models = {
        k: {
            "deeplab": _direct_or(dl[k]),
            "trufor": tru[k],
            **_sida(r3_dir, k, meta[k], pixels[k], res),
        }
        for k in ("p2", "p3")
    }
    out = compute(meta, seeds, models, **boot)
    out["inputs"] = res["inputs"]
    return out
