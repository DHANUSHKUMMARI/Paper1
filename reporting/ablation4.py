"""Ablation 4, Grad-CAM++ vs the attention-pooling map alpha (docs/ANALYSIS_PLAN.md, 16 Dec 2026
pre-registration and its clarification), from notebook 27's result file and per-image CSV.

- **Descriptive only:** no Holm, no decision rule; CP5's verdicts and record are unchanged.
- **Token deletion on the L4 (bf16):** the mean per-image AUC of every order (oracle, random,
  decoder, Grad-CAM++, alpha) over the 300 P6 images, recomputed from the CSV, which must have the
  result file's SHA-256 and reproduce its verdict's means within 1e-12; otherwise PENDING.
- **Paired differences** alpha - Grad-CAM++ and alpha - decoder of the mean per-image AUC: plain
  95% bootstrap CI, 10,000 resamples, seed 42, the image as unit. Lower AUC = the class
  probability falls faster as tokens are deleted, so a negative difference favours alpha.
- **EPG and randomization:** alpha's values only (notebooks 14 / 15 saved summaries, so no paired
  CI); Grad-CAM++ and the decoder are in the faithfulness table.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from reporting import inputs, registry, stats

NAME = "ablation4"
ORDERS = ("oracle", "random", "decoder", "gradcam", "alpha")
PAIRS = (("alpha", "gradcam"), ("alpha", "decoder"))
TOL = 1e-12
SIGN = (
    "diff = alpha - other map, mean per-image token-deletion AUC; lower AUC is more faithful, so "
    "a negative difference favours alpha"
)


def _mean(x: np.ndarray) -> stats.Stat:
    return lambda idx: float(x[idx].mean())


def _reference(d: Mapping[str, Any], order: str) -> Any:
    v = (d.get("token_deletion_l4") or {}).get("verdict") or {}
    if order in ("oracle", "random"):
        return (v.get("validity") or {}).get(f"mean_{order}_auc")
    return ((v.get("maps") or {}).get(order) or {}).get("mean_auc")


def run(root: Path, src: Mapping[str, Any], **boot: Any) -> dict[str, Any]:
    """``{"result": ... or PENDING, "csv": {file, sha256} or None}``."""
    if registry.is_pending(src):
        return {"result": src, "csv": None}
    d, fname = src["data"], Path(src["file"]).name
    if d.get("complete") is not True:
        return {"result": registry.pending(fname, f"incomplete: {d.get('status')}"), "csv": None}
    rec = (d.get("csv") or {}).get("token_deletion") or {}
    path = inputs.path(root, NAME).parent / str(rec.get("file"))
    rows = registry.read_csv(path)
    if registry.is_pending(rows):
        return {"result": rows, "csv": None}
    sha = registry.sha256(path)
    if sha != rec.get("sha256") or len(rows) != rec.get("rows"):
        return {"result": registry.pending(path.name, "differs from the result file's record"),
                "csv": None}  # fmt: skip
    vals = {o: np.array([float(r[f"token_{o}"]) for r in rows]) for o in ORDERS}
    n = len(rows)
    means = {o: float(v.mean()) for o, v in vals.items()}
    for o in ORDERS:
        ref = _reference(d, o)
        if ref is None or abs(means[o] - float(ref)) > TOL:
            why = f"the CSV does not reproduce the {o} mean AUC ({means[o]} vs {ref})"
            return {"result": registry.pending(path.name, why), "csv": None}
    diffs = {f"{a}-{b}": stats.paired_bootstrap_diff(_mean(vals[a]), _mean(vals[b]), n, **boot)
             for a, b in PAIRS}  # fmt: skip
    verdict = d["token_deletion_l4"]["verdict"]
    hw = d.get("hardware") or {}
    result = {
        "images": n,
        "means": means,
        "verdicts": {o: m["verdict"] for o, m in verdict["maps"].items()},
        "valid": verdict["validity"]["valid"],
        "diffs": diffs,
        "sign": SIGN,
        "hardware": f"{hw.get('gpu', '?')}, {hw.get('dtype', '?')}",
        "versus_nb15": d["token_deletion_l4"].get("versus_notebook_15_t4") or {},
        "alpha_cp5": d.get("alpha_cp5_checks"),
    }
    return {"result": result, "csv": {"file": f"runs/ablation4/{path.name}", "sha256": sha}}
