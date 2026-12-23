"""Error breakdown of localization, ours (unified, seed 42) and DeepLab v3+ (R2), descriptive
(Dhanush, 24 Dec 2026: "Option A"; no new inference, no threshold or recipe change).

- **P2, the 1,948 images outside the CP4 dev hold-out:** all, by base type (real photo / AI-
  generated) and by edited share of the image (``phasec.SHARE_BINS``, the bins fixed for P3 before
  any result).
- **P3, all 6,000 BR-Gen images:** all, the unseen methods, by method and by region.
- For each subset and model: images, pooled edited IoU, **missed** = FN / edited pixels and
  **false marks** = FP / edited pixels; and ours - DeepLab v3+ pooled IoU, paired on the same images
  (bootstrap 95% CI, 10,000 resamples, seed 42; P3 with the BR-Gen source image as the unit).
- **Pixel AUC (threshold-free):** only the values the blocks already store, for parts stored for
  both models; no new inference.
Inputs as in ``reporting.r2``: both DeepLab blocks from one run, each CSV and log recomputing its
block, our rows only as the Phase C checks accepted them, the dev list by its pinned hash.
Anything missing leaves its part PENDING.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from eviground.baselines import paired
from eviground.eval import phasec, rescore
from reporting import baselines as bl
from reporting import p2rest, r2, registry, stats

OURS_BLOCKS = {"p2": "s42_p2", "p3": "s42_p3"}
UNIT = {"p2": "image", "p3": "BR-Gen source image (cluster)"}


def _share_bin(r: Mapping[str, Any]) -> str:
    share = int(r["gt_pixels"]) / max(1, int(r["pixels"]))
    for (lo, hi), name in zip(phasec.SHARE_BINS, phasec.BIN_NAMES, strict=True):
        if lo <= share < hi:
            return name
    return phasec.BIN_NAMES[-1]


def _rates(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tp, fp, fn = (sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn"))
    edited = tp + fn
    return {
        "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
        "missed": fn / edited if edited else None,
        "false_marks": fp / edited if edited else None,
    }


def _deeplab(phase_c: Path, res: dict[str, Any]) -> dict[str, Any]:
    """DeepLab v3+'s P2 count rows and P3 per-image counts, each checked against its block."""
    blocks = {k: bl.load_block(phase_c, n, res) for k, n in r2.BLOCKS.items()}
    if mixed := r2.one_run(blocks):
        return {"p2": mixed, "p3": mixed}
    out: dict[str, Any] = {}
    b2 = blocks["p2"]
    rows = b2 if registry.is_pending(b2) else bl.block_csv(phase_c, b2, res)
    if not registry.is_pending(rows) and (why := bl._p2_mismatch(rows, b2["p2"]["all"])):
        rows = registry.pending(b2["csv"], f"does not recompute its block: {why}")
    out["p2"] = rows
    b3 = blocks["p3"]
    rows3 = b3 if registry.is_pending(b3) else bl.block_csv(phase_c, b3, res)
    if not registry.is_pending(rows3):
        recs = bl.log_records(phase_c, r2.P3_LOG, b3, res)
        if registry.is_pending(recs):
            rows3 = recs
        else:
            counts = paired._record_counts(recs)
            why = bl._log_mismatch(recs, counts, rows3, b3["p3"])
            rows3 = registry.pending(r2.P3_LOG, why) if why else counts
    out["p3"] = rows3
    out["blocks"] = blocks
    return out


def _subsets(kind: str, rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, list]]:
    """(name, our rows) per subset, in a fixed order."""
    groups: list[tuple[str, Callable[[Mapping[str, Any]], str]]]
    if kind == "p2":
        out = [("all", list(rows))]
        groups = [("base type", lambda r: r["base_type"]), ("edited share", _share_bin)]
    else:
        out = [("all", list(rows)), ("unseen methods", rescore.unseen(rows))]
        groups = [("method", lambda r: r["method"]), ("region", lambda r: r["region"])]
    for label, key in groups:
        names = sorted(
            {key(r) for r in rows},
            key=lambda n: (phasec.BIN_NAMES.index(n) if n in phasec.BIN_NAMES else -1, n),
        )
        out += [(f"{label} {n}", [r for r in rows if key(r) == n]) for n in names]
    return out


def _compare(kind: str, ours: Sequence[Mapping[str, Any]], dl: Any, **boot: Any) -> Any:
    by = {r["uid"]: r for r in dl}
    if {r["uid"] for r in ours} != set(by) or len(by) != len(dl):
        return registry.pending(f"{r2.BLOCKS[kind]} rows", "not the same images as our rows")
    out = []
    for name, sel in _subsets(kind, ours):
        d = [by[r["uid"]] for r in sel]
        kw = {"clusters": [r["cluster"] for r in sel]} if kind == "p3" else {}
        diff = stats.paired_bootstrap_diff(
            bl.pixel_stat(sel, "iou"), bl.pixel_stat(d, "iou"), len(sel), **kw, **boot
        )
        out.append(
            {
                "subset": name,
                "n": len(sel),
                "ours": _rates(sel),
                "deeplab": _rates(d),
                "diff_iou": diff,
                "unit": UNIT[kind],
            }
        )
    return out


def _auc(phase_c: Path, dl_blocks: Any) -> Any:
    """Stored pixel AUCs for the parts both models' blocks hold: [{set, part, ours, deeplab}]."""
    ours = registry.phase_c_blocks(phase_c, OURS_BLOCKS.values())
    out = []
    for kind, name in OURS_BLOCKS.items():
        ob, db = ours[name], (dl_blocks or {}).get(kind)
        if registry.is_pending(ob) or db is None or registry.is_pending(db):
            continue
        for part, o, d in _auc_parts(ob.get(kind) or {}, db.get(kind) or {}):
            out.append(
                {
                    "set": kind.upper(),
                    "part": part,
                    "ours": o,
                    "deeplab": d,
                    "ours_file": Path(ob["_file"]).name,
                    "ours_sha256": ob["_sha256"],
                    "deeplab_file": Path(db["_file"]).name,
                    "deeplab_sha256": db["_sha256"],
                }
            )
    return out


def _auc_parts(o: Mapping[str, Any], d: Mapping[str, Any]) -> list[tuple[str, float, float]]:
    out = []
    for part, ov in o.items():
        dv = d.get(part)
        if not (isinstance(ov, dict) and isinstance(dv, dict)):
            continue
        if "auc_pixel" in ov and "auc_pixel" in dv:
            out.append((part, ov["auc_pixel"], dv["auc_pixel"]))
        for sub, ow in ov.items():
            dw = dv.get(sub)
            if (
                isinstance(ow, dict)
                and isinstance(dw, dict)
                and "auc_pixel" in ow
                and "auc_pixel" in dw
            ):
                out.append((f"{part} {sub}", ow["auc_pixel"], dw["auc_pixel"]))
    return out


def _hardware(main: Mapping[str, Any], dl: Mapping[str, Any]) -> dict[str, str]:
    b2 = (dl.get("blocks") or {}).get("p2")
    pending = b2 is None or registry.is_pending(b2)
    return {
        "ours": (main.get("hardware") or {}).get("hardware", registry.PENDING_TEXT),
        "deeplab": registry.PENDING_TEXT if pending else bl.hardware_label(b2),
    }


def _ours_rows(
    phase_c: Path,
    main: Mapping[str, Any],
    checkpoints: Path,
    expected: str | None,
    sizes: tuple[int, int, int] | None,
) -> dict[str, Any]:
    """Our P2 rows on the 1,948 images and our P3 rows, as the Phase C checks accepted them."""
    dev = p2rest.load_dev(checkpoints, expected)
    ours2 = bl.ours_rescore(phase_c, main, "p2")
    if registry.is_pending(dev):
        ours2 = dev
    elif not registry.is_pending(ours2):
        ours2 = p2rest.split_rows(ours2, dev["uids"], sizes)
    return {"p2": ours2, "p3": bl.ours_rescore(phase_c, main, "p3")}


def _ours_csvs(main: Mapping[str, Any], res: dict[str, Any]) -> None:
    """Record our count CSVs with the hashes the Phase C checks accepted."""
    res["ours_csv"] = {}
    for kind in OURS_BLOCKS:
        entry = (main.get("pixel_ci") or {}).get(f"s42_{kind}") or {}
        name = None if registry.is_pending(entry) else entry.get("csv")
        if name and name in (main.get("inputs") or {}):
            res["inputs"][name] = main["inputs"][name]
            res["ours_csv"][kind] = name


def _part(kind: str, ours: Any, dl: Any, **boot: Any) -> Any:
    if registry.is_pending(ours):
        return ours
    if registry.is_pending(dl):
        return dl
    if kind == "p2":
        keep = {r["uid"] for r in ours}
        dl = [r for r in dl if r["uid"] in keep]
    return _compare(kind, ours, dl, **boot)


def run(
    phase_c: Path,
    main: Mapping[str, Any],
    checkpoints: Path,
    *,
    expected: str | None = p2rest.DEV_SHA256,
    sizes: tuple[int, int, int] | None = (p2rest.P2_ALL, p2rest.P2_DEV, p2rest.P2_REST),
    **boot: Any,
) -> dict[str, Any]:
    """``{"inputs", "hardware", "ours_csv", "p2", "p3", "auc"}``; ``p2`` and ``p3`` are lists of
    subsets or PENDING."""
    phase_c = Path(phase_c)
    res: dict[str, Any] = {"inputs": {}}
    dl = _deeplab(phase_c, res)
    res["hardware"] = _hardware(main, dl)
    ours = _ours_rows(phase_c, main, checkpoints, expected, sizes)
    _ours_csvs(main, res)
    for kind in OURS_BLOCKS:
        res[kind] = _part(kind, ours[kind], dl[kind], **boot)
    res["auc"] = _auc(phase_c, dl.get("blocks"))
    return res
