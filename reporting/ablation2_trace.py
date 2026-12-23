"""Ablation 2, trace-only arm (Tranche 3; post hoc, ANALYSIS_PLAN amendment of 23 Dec 2026), from
notebook 26b's blocks and per-image CSVs, paired with the full model's seed 42.

The same analysis as the semantic-only arm (``reporting.ablation2``), with its own family:
- **Family (Holm, 5; separate from the semantic-only arm's):** full - trace-only on P1 mean
  accuracy (raw; the image as unit, stratified by generator x label), P2 pooled edited IoU and F1
  on the **1,948 images outside the CP4 dev hold-out** (the main P2 set since 23 Dec 2026; the
  image as unit), P3 pooled edited IoU and F1 (the unseen methods; the BR-Gen source image as
  unit).
- **Secondary, outside the family:** P2 on all 2,434 images (paired CIs, no Holm, no verdict).
- **Paired bootstrap**, 10,000 resamples, seed 42; Holm over the five; the three-part rule.
- **2 x SD:** P1 and P3 as fixed on 15 Dec 2026; P2 from the three seeds on the 1,948 images
  (2 x the SDs in ``p2_rest``), as written in the amendment.
- **Inputs:** checked as for the semantic-only arm (block provenance, the full model's checkpoint
  and tars, CSV hashes, CSV recomputes the block, same images); the dev list by its pinned hash.
  Anything missing leaves the family PENDING, never partial.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reporting import ablation2 as a2
from reporting import p2rest, registry

TAG = "ablation_trace_only_s42"
LABEL = (
    "ablation 2, trace-only arm (seed 42; post hoc, run after the ablation 2 result, 23 Dec 2026)"
)
SIGN = (
    "diff = full model - trace-only; higher is better for every metric, so a positive "
    "difference means the full model (with the semantic branch) is better"
)
# P1 and P3: fixed on 15 Dec 2026; P2: 2 x the three seeds' SD on the 1,948 images (p2_rest),
# written in the amendment of 23 Dec 2026
TWO_SD = {
    "p1_mean_acc": a2.TWO_SD["p1_mean_acc"],
    "p2_iou": 2 * 0.0022515728386111916,
    "p2_f1": 2 * 0.0019466039175165403,
    "p3_iou": a2.TWO_SD["p3_iou"],
    "p3_f1": a2.TWO_SD["p3_f1"],
}
ARM = a2.Arm(TAG, LABEL, SIGN, TWO_SD, name="trace-only")
P2_SET = "1,948 images outside the CP4 dev hold-out"
SECONDARY = "P2, all 2,434 images (secondary; outside the family, no Holm, no verdict)"


def _p2_rest(pair: Any, dev: frozenset[str], sizes: tuple[int, int, int] | None) -> Any:
    """Both models' P2 rows restricted to the 1,948 (same uids, same order), or PENDING."""
    full, abl = pair
    f_rest, a_rest = p2rest.split_rows(full, dev, sizes), p2rest.split_rows(abl, dev, sizes)
    for x in (f_rest, a_rest):
        if registry.is_pending(x):
            return x
    return f_rest, a_rest


def run(
    phase_c: Path,
    main: Mapping[str, Any],
    checkpoints: Path,
    *,
    expected: str | None = p2rest.DEV_SHA256,
    sizes: tuple[int, int, int] | None = (p2rest.P2_ALL, p2rest.P2_DEV, p2rest.P2_REST),
    **boot: Any,
) -> dict[str, Any]:
    """``{"blocks", "inputs", "dev", "result", "secondary"}``; ``result`` and ``secondary`` are
    PENDING together when any input is."""
    res: dict[str, Any] = {"blocks": {}, "inputs": {}}
    dev = p2rest.load_dev(checkpoints, expected)
    if registry.is_pending(dev):
        res.update(dev=dev, result=dev, secondary=dev)
        return res
    res["dev"] = {k: dev[k] for k in ("file", "sha256", "dev_sha256")}
    pairs, blocked = a2.pairs_of(phase_c, main, res, ARM)
    rest = blocked or _p2_rest(pairs["p2"], dev["uids"], sizes)
    if blocked or registry.is_pending(rest):
        res.update(result=blocked or rest, secondary=blocked or rest)
        return res
    use = {**pairs, "p2": rest}
    family = [a2._compare(cid, kind, m, use[kind], ARM, **boot) for cid, kind, m in a2.FAMILY]
    res["result"] = {
        "label": LABEL,
        "family": a2.decide(family),
        "sign": SIGN,
        "alpha": a2.ALPHA,
        "p2_set": P2_SET,
    }
    res["secondary"] = {
        "label": SECONDARY,
        "comparisons": [
            {
                k: v
                for k, v in a2._compare(cid, "p2", m, pairs["p2"], ARM, **boot).items()
                if k != "two_sd"
            }
            for cid, m in (("p2_iou", "iou"), ("p2_f1", "f1"))
        ],
    }
    return res
