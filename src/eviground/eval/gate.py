"""Phase C T4 gate (research lead, 1 Dec 2026; pre-registered before the run).

Seed 42's stage A (P1, P2, P3 of the unified model and the detection model on P1) runs first on
the T4. The gate below decides from it whether the rest of Phase C runs on the T4; on FAIL the
session stops, the record is kept, no block is retried or tuned, and Phase C waits for an L4.

The L4 references are fixed here and checked against their source files at run time
(:func:`check_refs`):

- G2: CP4 G2 on the final unified model (Drive ``cp4_generalization_gate_seed42_ctx.json``,
  ``p2.model.all.iou_edited``), on the 486 P2 dev images.
- G3, G4: the detection model on P1 dev (Drive ``cp4_generalization_gate_seed42.json``,
  ``p1.detection.raw``). The detection model is the same model on the L4 and the T4.
- Reported, never gated: the unified model's P1 values in that file belong to the CP3 unified
  model, not the final context-crop model that Phase C scores.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, NoReturn

STAGE_A = ("s42_p1", "s42_p2", "s42_p3", "det_p1")
STAGE_B = ("cc", "p3b", "p4", "p5_det", "p5_uni", "timings", "cp8")
STAGE_C_SEEDS = (123, 2026)
DONE = ("done", "rerun", "reused")
DET_HEAD, UNI_HEAD = "detection", "unified_s42"  # the P1 table heads notebook 17 writes
P2_DEV_IMAGES = 486
# the frozen CP4 dev split (P1 + P2 uids; Drive cp4_dev_split.json, 17 Nov), as in the CP4 record
DEV_SPLIT_SHA256 = "1e0792a8f474b54d302e504b785049d6da49a80cc3cc60af6f72981ce2841cbb"

CP4_FILE = "cp4_generalization_gate_seed42.json"
CP4_CTX_FILE = "cp4_generalization_gate_seed42_ctx.json"

REFS: dict[str, dict[str, Any]] = {
    "G2": {"value": 0.5101339042612494, "margin": 0.05, "source": CP4_CTX_FILE,
           "path": "p2.model.all.iou_edited",
           "what": "unified seed 42 (final ctx model) P2 pooled edited IoU, 486 dev images"},
    "G3": {"value": 0.7846093749999999, "margin": 0.03, "source": CP4_FILE,
           "path": "p1.detection.raw.mean_acc",
           "what": "detection model P1 raw mean accuracy over the 8 generators"},
    "G4": {"value": 0.9961197916666666, "margin": 0.03, "source": CP4_FILE,
           "path": "p1.detection.raw mean of per_generator.acc_real",
           "what": "detection model real accuracy on P1 raw real (mean over generators)"},
}  # fmt: skip
# printed beside the T4 numbers, never gated: they come from the CP3 unified model
CP3_UNIFIED = {"p1_raw_mean_acc": 0.8809895833333334, "p1_raw_real_acc": 0.987578125}


def threshold(ref: Mapping[str, Any]) -> float:
    return ref["value"] - ref["margin"]


def non_finite(obj: Any) -> int:
    """Number of NaN / inf floats anywhere in a nested result."""
    if isinstance(obj, bool) or obj is None:
        return 0
    if isinstance(obj, float):
        return int(not math.isfinite(obj))
    if isinstance(obj, Mapping):
        return sum(non_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(non_finite(v) for v in obj)
    return 0


def p1_raw(result: Mapping[str, Any], head: str = "model") -> tuple[float, float]:
    """(mean accuracy, real accuracy) of one head's raw P1 table: the CP4 definitions."""
    raw = result["table"][head]["raw"]
    real = [g["acc_real"] for g in raw["per_generator"].values()]
    return float(raw["mean_acc"]), float(sum(real) / len(real))


def dev_records(records: Iterable[Mapping[str, Any]], dev_uids: Iterable[str]) -> list:
    dev = set(dev_uids)
    return [r for r in records if r["uid"] in dev]


def _check(value: float | None, ref: Mapping[str, Any], why: str | None = None) -> dict[str, Any]:
    t = threshold(ref)
    ok = why is None and value is not None and math.isfinite(value) and value >= t
    out = {"value": value, "reference": ref["value"], "margin": ref["margin"], "threshold": t,
           "source": ref["source"], "pass": bool(ok)}  # fmt: skip
    if why:
        out["reason"] = why
    return out


def verdict(
    log_blocks: Mapping[str, Mapping[str, Any]],
    results: Mapping[str, Any],
    refs: Mapping[str, Mapping[str, Any]] = REFS,
    expected_dev: int = P2_DEV_IMAGES,
) -> dict[str, Any]:
    """The gate. ``results['s42_p2']['p2_dev']`` is the P2 summary on the dev uids found in the
    block's records, with ``dev_found`` their count; G2 fails unless it equals ``expected_dev``."""
    status = {b: (log_blocks.get(b) or {}).get("status") for b in STAGE_A}
    nan = {b: non_finite(results.get(b)) for b in STAGE_A}
    g1_ok = all(s in DONE for s in status.values()) and all(results.get(b) for b in STAGE_A)
    g1_ok = g1_ok and not any(nan.values())
    checks: dict[str, Any] = {"G1": {"status": status, "non_finite": nan, "pass": bool(g1_ok)}}

    p2 = (results.get("s42_p2") or {}).get("p2_dev") or {}
    found = p2.get("dev_found")
    why = None if found == expected_dev else f"dev uids found {found}, expected {expected_dev}"
    checks["G2"] = _check((p2.get("all") or {}).get("iou_edited"), refs["G2"], why)
    checks["G2"]["dev_found"] = found

    det = results.get("det_p1")
    acc, real = p1_raw(det, DET_HEAD) if det else (None, None)
    checks["G3"] = _check(acc, refs["G3"])
    checks["G4"] = _check(real, refs["G4"])

    reported: dict[str, Any] = {}
    uni = results.get("s42_p1")
    if uni:
        u_acc, u_real = p1_raw(uni, UNI_HEAD)
        reported["unified_s42_p1"] = {
            "raw_mean_acc": u_acc, "raw_real_acc": u_real, "cp3_reference": CP3_UNIFIED,
            "note": "CP3 unified model on the L4, not the final ctx model: not gated"}  # fmt: skip
    p2_all = (results.get("s42_p2") or {}).get("p2") or {}
    reported["p2_all_iou_edited"] = (p2_all.get("all") or {}).get("iou_edited")
    reported["test_b_real_acc_300_val"] = {"t4_fp16": 0.930, "l4_interval": [0.863, 0.933],
                                           "note": "supporting evidence only"}  # fmt: skip
    return {"checks": checks, "reported": reported, "pass": all(c["pass"] for c in checks.values())}


def _get(d: Mapping[str, Any], path: str) -> Any:
    for k in path.split("."):
        d = d[k]
    return d


def check_refs(cp4: Mapping[str, Any], cp4_ctx: Mapping[str, Any]) -> None:
    """Raise unless the fixed references equal the values in their source records."""
    _, real = p1_raw({"table": {"model": cp4["p1"]["detection"]}})
    found = {"G2": _get(cp4_ctx, REFS["G2"]["path"]),
             "G3": _get(cp4, REFS["G3"]["path"]), "G4": real}  # fmt: skip
    for k, v in found.items():
        if not math.isclose(v, REFS[k]["value"], rel_tol=0, abs_tol=1e-12):
            ref = REFS[k]
            raise ValueError(f"{k}: reference {ref['value']} differs from {v} in {ref['source']}")


def check_dev_split(split: Mapping[str, Any], expected: str = DEV_SPLIT_SHA256) -> None:
    """G2 compares with the L4 cohort only if the dev split is the frozen one: its uid digest
    must equal the one recorded with CP4 (a regenerated split passes its own self-check)."""
    got = split.get("dev_sha256")
    if got != expected:
        raise ValueError(f"dev split {got} is not the frozen CP4 split {expected}")


def require_pass(path: Path, hardware_label: str) -> dict[str, Any]:
    """Stage B and C cells start with this: the gate must have passed on this hardware."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"no gate record {path}: run stage A and the gate cell first")
    rec = json.loads(path.read_text())
    if rec.get("pass") is not True:
        raise RuntimeError(f"the gate FAILED ({path}): Phase C stops; wait for an L4")
    if rec.get("hardware_label") != hardware_label:
        got = rec.get("hardware_label")
        raise RuntimeError(f"the gate passed on {got!r}, not on {hardware_label!r}")
    return rec


def on_fail(
    record: Mapping[str, Any],
    path: Path,
    finish: Callable[[], Any],
    release: Callable[[], Any],
) -> NoReturn:
    """FAIL path: keep the gate record, write the compute record, release the runtime (billing
    stops), then raise so Run all stops. The order is fixed."""
    Path(path).write_text(json.dumps(dict(record), indent=1, default=str))
    finish()
    release()
    raise RuntimeError(f"Phase C T4 gate FAILED: {failed(record)}. Stop; wait for an L4.")


def failed(record: Mapping[str, Any]) -> list[str]:
    return [k for k, c in record["checks"].items() if not c["pass"]]
