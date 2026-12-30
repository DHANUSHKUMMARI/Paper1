"""Stage 1 of the pre-submission review: localization on matched images, per image, by polarity and
gated (post hoc; ANALYSIS_PLAN amendment of 30 Dec 2026, items 1-5).

From the saved per-image TP / FP / FN / TN at threshold 0.5 only (no new inference), with the inputs
`reporting.locref` loads and checks:

1. **matched images:** every system on the BR-Gen images TruFor scored (5,995 of 6,000), with ours
   minus TruFor (source-clustered paired bootstrap);
2. **per-image scores:** mean per-image IoU (images with TP + FP + FN > 0) and mean per-image MCC
   (undefined set to 0), and ours minus each baseline on the same images;
3. **what drives the pooled scores:** pixel shares of the largest images and per source dataset,
   leave-one-image-out changes of two pooled differences, and the differences without the largest
   source dataset;
4. **polarity-invariant score:** |MCC| and the larger of IoU(mask) and IoU(complement);
5. **gated masks:** an image not called edited shows no mask; both readings.

Descriptive: bootstrap 95% CIs only (10,000 resamples, seed 42; BR-Gen clustered by source image).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from reporting import errors, locref, registry, stats

KEYS = locref.KEYS
BASELINES = ("deeplab", "trufor", "sida_mask", "sida_gated")
SYSTEMS = ("ours", *BASELINES, "mark_all")
TOP_SHARES = (0.01, 0.05, 0.10)
LOO_TOP = 10


# ------------------------------------------------------------------ per-image scores
def image_iou(c: Mapping[str, int]) -> float | None:
    den = c["tp"] + c["fp"] + c["fn"]
    return c["tp"] / den if den else None


def image_mcc(c: Mapping[str, int]) -> tuple[float, bool]:
    return locref.mcc(c)


def _per_image_arrays(counts: Sequence[Mapping[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Per-image IoU (NaN where undefined) and MCC (0 where undefined)."""
    vals = [image_iou(c) for c in counts]
    ious = np.array([np.nan if v is None else v for v in vals], dtype=float)
    mccs = np.array([image_mcc(c)[0] for c in counts], dtype=float)
    return ious, mccs


def _mean_stat(values: np.ndarray) -> Callable[[np.ndarray], float | None]:
    def stat(idx: np.ndarray) -> float | None:
        v = values[idx]
        v = v[~np.isnan(v)]
        return float(v.mean()) if v.size else None

    return stat


def per_image_summary(counts: Sequence[Mapping[str, int]]) -> dict[str, Any]:
    ious, mccs = _per_image_arrays(counts)
    return {
        "images": len(counts),
        "mean_iou": float(np.nanmean(ious)) if np.isfinite(ious).any() else None,
        "iou_images": int(np.isfinite(ious).sum()),
        "mean_mcc": float(mccs.mean()) if len(mccs) else None,
        "mcc_undefined": int(sum(not image_mcc(c)[1] for c in counts)),
    }


def per_image_ci(
    counts: Sequence[Mapping[str, int]], clusters: Sequence[Any] | None, **boot: Any
) -> dict[str, Any]:
    ious, mccs = _per_image_arrays(counts)
    kw = {"clusters": list(clusters)} if clusters is not None else {}
    out = per_image_summary(counts)
    for name, arr in (("mean_iou", ious), ("mean_mcc", mccs)):
        ci = stats.bootstrap_ci(_mean_stat(arr), len(counts), **kw, **boot)
        out[f"{name}_ci"] = [ci["lo"], ci["hi"]]
    return out


def per_image_diff(
    a: Sequence[Mapping[str, int]],
    b: Sequence[Mapping[str, int]],
    clusters: Sequence[Any] | None,
    **boot: Any,
) -> dict[str, Any]:
    """Mean per-image IoU and MCC of a minus b on the same images (paired)."""
    ai, am = _per_image_arrays(a)
    bi, bm = _per_image_arrays(b)
    both = np.isfinite(ai) & np.isfinite(bi)  # IoU: images where both are defined
    ai, bi = np.where(both, ai, np.nan), np.where(both, bi, np.nan)
    kw = {"clusters": list(clusters)} if clusters is not None else {}
    out = {}
    for name, x, y in (("iou", ai, bi), ("mcc", am, bm)):
        d = stats.paired_bootstrap_diff(_mean_stat(x), _mean_stat(y), len(a), **kw, **boot)
        out[name] = {k: d[k] for k in ("estimate", "lo", "hi")}
    out["iou_images"] = int(both.sum())
    return out


# ------------------------------------------------------------------ polarity and gating
def complement(c: Mapping[str, int]) -> dict[str, int]:
    """The counts of the complement mask: every unmarked pixel marked and the reverse."""
    return {"tp": c["fn"], "fp": c["tn"], "fn": c["tp"], "tn": c["fp"]}


def polarity_invariant(counts: Sequence[Mapping[str, int]]) -> dict[str, Any]:
    """|MCC| and the larger of IoU(mask) and IoU(complement), on the pooled counts."""
    s = locref.summed(counts)
    m, ok = locref.mcc(s)
    i, ic = locref.iou(s), locref.iou(complement(s))
    best = max(x for x in (i, ic) if x is not None) if (i is not None or ic is not None) else None
    return {
        "mcc": m,
        "mcc_inv": abs(m),
        "mcc_defined": ok,
        "iou": i,
        "iou_complement": ic,
        "iou_inv": best,
        "complement_better": ic is not None and (i is None or ic > i),
    }


def gated_counts(
    counts: Mapping[str, Mapping[str, int]], rows: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, int]]:
    return {u: locref.gated(c, rows[u]["label_pred"] == "edited") for u, c in counts.items()}


# ------------------------------------------------------------------ what drives the pooled score
def pixel_shares(
    pixels: Mapping[str, int], meta: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Share of all pixels in the largest images, and pixels per source dataset."""
    vals = sorted(pixels.values(), reverse=True)
    total = sum(vals)
    top = {}
    for f in TOP_SHARES:
        k = max(1, round(f * len(vals)))
        top[f"{f:.0%}"] = {"images": k, "pixel_share": sum(vals[:k]) / total}
    by_source: dict[str, int] = {}
    for u, p in pixels.items():
        src = meta[u]["source"]
        by_source[src] = by_source.get(src, 0) + p
    largest = max(pixels, key=lambda u: pixels[u])
    return {
        "images": len(vals),
        "pixels": total,
        "top": top,
        "by_source": {k: {"pixels": v, "share": v / total} for k, v in sorted(by_source.items())},
        "largest_image": {"uid": largest, "pixels": pixels[largest]},
    }


def _metric(c: Mapping[str, float], metric: str) -> float:
    if metric == "iou":
        den = c["tp"] + c["fp"] + c["fn"]
        return c["tp"] / den if den else 0.0
    d = (c["tp"] + c["fp"]) * (c["tp"] + c["fn"]) * (c["tn"] + c["fp"]) * (c["tn"] + c["fn"])
    return (c["tp"] * c["tn"] - c["fp"] * c["fn"]) / math.sqrt(d) if d > 0 else 0.0


def leave_one_out(
    a: Mapping[str, Mapping[str, int]],
    b: Mapping[str, Mapping[str, int]],
    metric: str,
    meta: Mapping[str, Mapping[str, Any]],
    top: int = LOO_TOP,
) -> dict[str, Any]:
    """Pooled metric of a minus b on their shared images, and its change when each image is left
    out; the ``top`` images with the largest absolute change, by file."""
    uids = sorted(set(a) & set(b))
    sa, sb = locref.summed([a[u] for u in uids]), locref.summed([b[u] for u in uids])
    full = _metric(sa, metric) - _metric(sb, metric)
    changes = []
    for u in uids:
        ra = {k: sa[k] - a[u][k] for k in KEYS}
        rb = {k: sb[k] - b[u][k] for k in KEYS}
        changes.append((_metric(ra, metric) - _metric(rb, metric) - full, u))
    changes.sort(key=lambda x: -abs(x[0]))
    return {
        "metric": metric,
        "images": len(uids),
        "difference": full,
        "largest_changes": [
            {
                "uid": u,
                "change": ch,
                "pixels": int(sum(a[u].values())),
                "source": meta[u]["source"],
                "region": meta[u]["region"],
            }
            for ch, u in changes[:top]
        ],
    }


def without_source(
    a: Mapping[str, Mapping[str, int]],
    b: Mapping[str, Mapping[str, int]],
    metric: str,
    meta: Mapping[str, Mapping[str, Any]],
    source: str,
) -> dict[str, Any]:
    uids = [u for u in sorted(set(a) & set(b)) if meta[u]["source"] != source]
    sa, sb = locref.summed([a[u] for u in uids]), locref.summed([b[u] for u in uids])
    return {"source_left_out": source, "images": len(uids),
            "difference": _metric(sa, metric) - _metric(sb, metric)}  # fmt: skip


# ------------------------------------------------------------------ the analyses
def _system_counts(
    meta: Mapping[str, Mapping[str, Any]], models: Mapping[str, Any]
) -> dict[str, dict[str, dict[str, int]]]:
    """{system: {uid: counts}} for ours (seed 42, ungated), each baseline and mark-every-pixel."""
    ours = {u: locref.counts_of(r) for u, r in meta.items()}
    out: dict[str, dict[str, dict[str, int]]] = {"ours": ours}
    for m in BASELINES:
        mc = models.get(m)
        if mc is None or registry.is_pending(mc):
            continue
        out[m] = {u: c["all"] for u, c in mc.items() if u != "_rebuilt" and u in ours}
    out["mark_all"] = {u: locref.mark_all(c) for u, c in ours.items()}
    return out


def _ours_for(name: str, sysc: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    """Ours as paired with ``name``: gated for SIDA gated (as locref pairs it), else ungated."""
    return gated_counts(sysc["ours"], meta) if name in locref.GATED else sysc["ours"]


def analyse(
    kind: str,
    meta: Mapping[str, Mapping[str, Any]],
    models: Mapping[str, Any],
    **boot: Any,
) -> dict[str, Any]:
    """Items 1-5 for one set ("p2" or "p3"); ``meta``: our seed-42 rows by uid."""
    sysc = _system_counts(meta, models)
    clus = (lambda us: [meta[u]["cluster"] for u in us]) if kind == "p3" else (lambda us: None)
    res: dict[str, Any] = {"subsets": []}
    for name, uids in locref.subsets(kind, meta):
        row: dict[str, Any] = {"subset": name, "images": len(uids), "systems": {}, "pairs": {}}
        if kind == "p3":
            row["scope"] = scope(kind, name)
        for s, cs in sysc.items():
            us = [u for u in uids if u in cs]
            counts = [cs[u] for u in us]
            row["systems"][s] = {
                "pooled": locref.summary(counts),
                "per_image": per_image_ci(counts, clus(us), **boot),
                "polarity_invariant": polarity_invariant(counts),
            }
        g = gated_counts({u: sysc["ours"][u] for u in uids}, meta)
        row["ours_gated"] = {
            "called_edited": sum(meta[u]["label_pred"] == "edited" for u in uids),
            "pooled": locref.summary(list(g.values())),
            "per_image": per_image_summary(list(g.values())),
        }
        for b in BASELINES:
            if b not in sysc:
                continue
            ours_b = _ours_for(b, sysc, meta)
            shared = [u for u in uids if u in sysc[b]]
            row["pairs"][b] = {
                "images": len(shared),
                "per_image_diff": per_image_diff(
                    [ours_b[u] for u in shared], [sysc[b][u] for u in shared], clus(shared), **boot
                ),
            }
        if kind == "p3" and "trufor" in sysc:
            matched = [u for u in uids if u in sysc["trufor"]]
            row["matched_trufor"] = _matched(matched, sysc, meta, **boot)
        res["subsets"].append(row)
    if kind == "p3":
        res["drivers"] = _drivers(sysc, meta)
    return res


def _matched(
    uids: Sequence[str], sysc: Mapping[str, Any], meta: Mapping[str, Any], **boot: Any
) -> dict[str, Any]:
    """Every system on the images TruFor scored, and ours minus TruFor (paired, clustered)."""
    out: dict[str, Any] = {"images": len(uids), "systems": {}}
    for s, cs in sysc.items():
        if all(u in cs for u in uids):
            out["systems"][s] = locref.summary([cs[u] for u in uids])
    o = [sysc["ours"][u] for u in uids]
    t = [sysc["trufor"][u] for u in uids]
    kw = {"clusters": [meta[u]["cluster"] for u in uids]}
    for metric in ("iou", "mcc"):
        d = stats.paired_bootstrap_diff(
            locref._stat(o, metric), locref._stat(t, metric), len(uids), **kw, **boot
        )
        out[f"ours_minus_trufor_{metric}"] = {k: d[k] for k in ("estimate", "lo", "hi")}
    m = [sysc["mark_all"][u] for u in uids]
    d = stats.paired_bootstrap_diff(
        locref._stat(o, "iou"), locref._stat(m, "iou"), len(uids), **kw, **boot
    )
    out["ours_minus_mark_all_iou"] = {k: d[k] for k in ("estimate", "lo", "hi")}
    return out


def _drivers(sysc: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    pixels = {u: int(meta[u]["pixels"]) for u in sysc["ours"]}
    shares = pixel_shares(pixels, meta)
    largest_src = max(shares["by_source"], key=lambda k: shares["by_source"][k]["pixels"])
    unseen = {name: set(us) for name, us in locref.subsets("p3", meta)}
    stuff = unseen["unseen, region Stuff"]
    o, t, m = sysc["ours"], sysc.get("trufor", {}), sysc["mark_all"]
    sub = lambda d, keep: {u: d[u] for u in d if u in keep}  # noqa: E731
    out: dict[str, Any] = {"pixel_shares": shares, "largest_source": largest_src}
    if t:
        out["ours_minus_trufor_mcc"] = {
            "leave_one_out": leave_one_out(o, t, "mcc", meta),
            "without_largest_source": without_source(o, t, "mcc", meta, largest_src),
        }
    out["stuff_ours_minus_mark_all_iou"] = {
        "all_2400": leave_one_out(sub(o, stuff), sub(m, stuff), "iou", meta),
        "trufor_scored": leave_one_out(sub(o, stuff & set(t)), sub(m, stuff & set(t)), "iou", meta)
        if t
        else None,
        "without_largest_source": without_source(
            sub(o, stuff), sub(m, stuff), "iou", meta, largest_src
        ),
    }
    return out


UNSEEN_SCOPE = "four unseen editors"
ALL_SCOPE = "all five editors"


def scope(kind: str, name: str) -> str | None:
    """The editor scope of a BR-Gen subset label (follow-up amendment, item 3)."""
    if kind != "p3":
        return None
    return ALL_SCOPE if name == "all" else UNSEEN_SCOPE


def region_source_cells(
    meta: Mapping[str, Mapping[str, Any]], models: Mapping[str, Any], **boot: Any
) -> list[dict[str, Any]]:
    """Ours against TruFor in each region x source cell of the four unseen editors, on the images
    TruFor scored: pooled and per-image mean MCC, and paired differences clustered by source image
    (follow-up amendment of 30 Dec 2026, item 2)."""
    sysc = _system_counts(meta, models)
    tru = sysc["trufor"]
    unseen = [
        u for u in sorted(meta) if meta[u]["method"] != locref.rescore.SEEN_EDITOR and u in tru
    ]
    out = []
    for region in sorted({meta[u]["region"] for u in unseen}):
        for source in sorted({meta[u]["source"] for u in unseen}):
            us = [u for u in unseen if meta[u]["region"] == region and meta[u]["source"] == source]
            if not us:
                continue
            o, t = [sysc["ours"][u] for u in us], [tru[u] for u in us]
            cl = [meta[u]["cluster"] for u in us]
            d = stats.paired_bootstrap_diff(
                locref._stat(o, "mcc"), locref._stat(t, "mcc"), len(us), clusters=cl, **boot
            )
            out.append({
                "region": region,
                "source": source,
                "scope": UNSEEN_SCOPE,
                "images": len(us),
                "source_images": len(set(cl)),
                "ours": {"pooled_mcc": locref.mcc(locref.summed(o))[0],
                         "per_image_mcc": per_image_summary(o)["mean_mcc"]},
                "trufor": {"pooled_mcc": locref.mcc(locref.summed(t))[0],
                           "per_image_mcc": per_image_summary(t)["mean_mcc"]},
                "ours_minus_trufor_pooled_mcc": {k: d[k] for k in ("estimate", "lo", "hi")},
                "ours_minus_trufor_per_image_mcc": per_image_diff(o, t, cl, **boot)["mcc"],
            })  # fmt: skip
    return out


def compute(
    meta: Mapping[str, Mapping[str, Mapping[str, Any]]],
    models: Mapping[str, Mapping[str, Any]],
    **boot: Any,
) -> dict[str, Any]:
    out = {kind: analyse(kind, meta[kind], models[kind], **boot) for kind in ("p2", "p3")}
    if "trufor" in _system_counts(meta["p3"], models["p3"]):
        out["p3"]["region_source_cells"] = region_source_cells(meta["p3"], models["p3"], **boot)
    return out


def run(
    phase_c: Path, main: Mapping[str, Any], checkpoints: Path, r3_dir: Path, **boot: Any
) -> Any:
    """Notebook 20's inputs, loaded and checked as `reporting.locref.run` loads them."""
    phase_c, r3_dir = Path(phase_c), Path(r3_dir)
    res: dict[str, Any] = {"inputs": {}}
    dev = locref.p2rest.load_dev(checkpoints, locref.p2rest.DEV_SHA256)
    sizes = (locref.p2rest.P2_ALL, locref.p2rest.P2_DEV, locref.p2rest.P2_REST)
    seeds = locref._ours_seeds(phase_c, main, dev, sizes, res)
    if registry.is_pending(seeds):
        return {"pending": seeds}
    meta = {k: seeds[k][locref.MAIN_SEED] for k in seeds}
    pixels = {k: {u: int(r["pixels"]) for u, r in meta[k].items()} for k in meta}
    dl = errors._deeplab(phase_c, res)
    tru = locref._trufor(phase_c, res)
    models = {
        k: {
            "deeplab": locref._direct_or(dl[k]),
            "trufor": tru[k],
            **locref._sida(r3_dir, k, meta[k], pixels[k], res),
        }
        for k in ("p2", "p3")
    }
    out = compute(meta, models, **boot)
    out["inputs"] = res["inputs"]
    return out
