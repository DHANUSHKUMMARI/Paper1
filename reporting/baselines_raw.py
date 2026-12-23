"""R1: NPR and AIDE on raw P1 (post hoc; ANALYSIS_PLAN amendment of 23 Dec 2026), from notebook
24c's blocks (``block_r1_{npr,aide}_p1r.json``) and per-image CSVs.

The same statistics as the harmonized comparison (``reporting.baselines.t1b_p1h``), on the raw
files of the same 20,000 P1 images:
- mean accuracy over the eight generators with an image bootstrap 95% CI (10,000 resamples,
  seed 42, stratified by generator x label);
- paired differences, ours - baseline, on the same images, for the detection-protocol model
  (like-for-like) and the unified model (seed 42), each read only as the Phase C checks accepted
  it (``baselines.ours_p1``); descriptive, no test or decision rule.
The rerun adapter checks (``r1_*_fidelity``) are recomputed from their CSVs, as notebook 24's; a
baseline whose check is PENDING or did not pass has its results PENDING (notebook 24c scores
P1 raw only after both checks pass).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from reporting import baselines as bl
from reporting import phase_c_stats as pcs
from reporting import registry

LABEL = "released SD v1.4 weights, not retrained; post hoc (R1, 23 Dec 2026)"
VERSION = "raw"


def block_name(low: str, part: str = "p1r") -> str:
    return f"r1_{low}_{part}"


def _arrays(rows: Sequence[Mapping[str, str]], head: str) -> dict[str, np.ndarray]:
    return pcs.p1_rows(rows, head, VERSION)


def _paired(
    rows: Any, head: str, d: Mapping[str, np.ndarray], base: Any, strata: list[str], **boot: Any
) -> Any:
    if registry.is_pending(rows):
        return rows
    o = _arrays(rows, head)
    by = {u: i for i, u in enumerate(o["uid"])}
    if set(by) != set(d["uid"]) or len(by) != o["uid"].size:
        return registry.pending(pcs.P1_FILES[head], "not the same P1 raw images")
    ix = np.array([by[u] for u in d["uid"]])
    if not np.array_equal(o["generator"][ix], d["generator"]) or not np.array_equal(
        o["fake"][ix], d["fake"]
    ):
        return registry.pending(pcs.P1_FILES[head], "generator or label differs on a shared image")
    n = d["uid"].size
    ours = bl.group_mean_stat(o["correct"][ix], d["generator"])
    return bl._paired(ours, base, n, n, strata=strata, **boot)


def p1r(
    phase_c: Path, block: Any, head: str, ours: Mapping[str, Any], res: dict[str, Any], **boot: Any
) -> dict[str, Any]:
    """One baseline on raw P1: its mean accuracy with CI and the paired differences."""
    if registry.is_pending(block):
        return bl._pending_all(block)
    rows = bl.block_csv(phase_c, block, res)
    if registry.is_pending(rows):
        return bl._pending_all(rows)
    why = pcs._table_mismatch(rows, block)
    if why:
        return bl._pending_all(
            registry.pending(block["csv"], f"does not recompute its block: {why}")
        )
    d = _arrays(rows, head)
    n = d["uid"].size
    strata = [f"{g}|{f}" for g, f in zip(d["generator"], d["fake"], strict=True)]
    base = bl.group_mean_stat(d["correct"], d["generator"])
    out = {
        **bl._common(block),
        "images": n,
        "n_total": n,
        "metrics": {
            "mean_acc": {
                "value": block["table"][head][VERSION]["mean_acc"],
                "ci": bl._ci(base, n, strata=strata, **boot),
            }
        },
        "paired": {},
    }
    for m, rows_m in ours.items():
        out["paired"][m] = {
            "mean_acc": _paired(rows_m, bl.OURS[m]["p1_head"], d, base, strata, **boot)
        }
    return out


def run(phase_c: Path, main: Mapping[str, Any], **boot: Any) -> dict[str, Any]:
    """``{"inputs", "blocks", "results": {baseline: ...}, "adapter_checks": {baseline: ...}}``."""
    phase_c = Path(phase_c)
    res: dict[str, Any] = {"inputs": {}, "blocks": {}, "results": {}, "adapter_checks": {}}
    ours = {m: bl.ours_p1(phase_c, main, m) for m in bl.OURS}
    for b, low in bl.T1B.items():
        for part in ("fidelity", "p1r"):
            name = block_name(low, part)
            blk = bl.load_block(phase_c, name, res)
            res["blocks"][name] = (
                blk
                if registry.is_pending(blk)
                else {
                    "file": Path(blk["_file"]).name,
                    "sha256": blk["_sha256"],
                    "code": bl.code_src(blk),
                    "label": blk.get("label"),
                    "hardware": bl.hardware_label(blk),
                }
            )
            if part == "fidelity":
                res["adapter_checks"][b] = bl.adapter_check(phase_c, blk, res)
            elif why := _check_problem(res["adapter_checks"][b], name):
                res["results"][b] = bl._pending_all(why)
            else:
                res["results"][b] = p1r(phase_c, blk, low, ours, res, **boot)
    return res


def _check_problem(chk: Any, name: str) -> Any:
    """PENDING unless the baseline's rerun adapter check was recomputed and passed: notebook 24c
    scores P1 raw only after both checks pass, so a result without one is never reported."""
    if registry.is_pending(chk):
        why = f"its adapter check is PENDING ({chk['why']})"
        return registry.pending(f"block_{name}.json", why)
    if chk.get("pass") is not True:
        return registry.pending(f"block_{name}.json", "its adapter check did not pass")
    return None
