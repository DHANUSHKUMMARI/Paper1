"""Full-fp32 detection run on P1 and the confirmation of the view fix (ANALYSIS_PLAN, 31 Dec 2026;
post hoc; notebooks 45a, 45 and 45b). Fixed here before the run:

- **fp32** means no network autocast and ``ForensicViews.eval_precision = "fp32"``, with
  PyTorch's TF32 defaults (matrix multiplications in fp32, cuDNN convolutions may use TF32), as
  notebooks 39 and 43. :func:`tf32_flags` records them and :func:`check_tf32` refuses others.
- **The confirmation list:** per generator x label, the images ranked 33 to 157 by SHA-256 of
  ``"42:" + uid`` (:func:`confirm_uids`), 2,000 on the frozen P1 subset, SHA-256
  :data:`CONFIRM_SHA256`. Notebook 39's 512 are ranks 1 to 32 (:data:`P512_SHA256`).
- **The confirmation rule:** notebook 43's (``precision.cause_verdict``): in the key setting (bf16
  views, fp32 network) mean P1 accuracy within 0.01 of the bf16 record, for both models.
- **The session guard:** 8 images (``precision.repro_uids``) re-scored must give the stored
  verdicts with every class probability within 0.01 (``precision.reproduces``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from eviground.eval import precision

SEED = precision.SEED
P512_PER_CLASS = precision.P1_PER_CLASS  # notebook 39's 512 images: ranks 1-32 per cell
CONFIRM_PER_CLASS = 157  # ranks 1-157 per cell, minus the 512: 125 per cell, 2,000 in all
P512_SHA256 = "0839e114fe7535a5c5a2cf04ffe1c7dd35ee2ceb918857d46c08e81609b2782b"
CONFIRM_SHA256 = "b311f0d34cb2be6c2da68ac4328d01d26cd7ad4a87e8febe7e07474d07820828"
FP32 = precision.CAUSE_SETTINGS["fp32_views_fp32_net"]  # (network, views): the full fp32 pass
KEY = precision.CAUSE_SETTINGS[precision.KEY_SETTING]  # bf16 views, fp32 network
TF32_DEFAULTS = {"matmul_allow_tf32": False, "cudnn_allow_tf32": True}
NAMES = {"model": "detection", "probe": "detection_probe"}  # the bf16 record's heads
CONFIRM_HEADS = {"detection": "detection", "unified": "unified_s42"}  # head in each bf16 CSV
CHUNK_MAIN = 1000
CHUNK_CONFIRM = 500

# measured times (L4), ANALYSIS_PLAN 31 Dec 2026
FP32_OVER_BF16 = round(59.1 / 18.6, 2)  # notebook 43, detection model, 512 images
BF16_SECONDS = {"raw": 838.2 / 20_000, "harmonized": 382.8 / 10_000}  # notebook 23, model + probe
KEY_SECONDS = 59.2 / 512  # notebook 43, key setting, mean of the two models
SETUP_MIN = 9.0
GUARD_MIN = 1.0


def confirm_uids(
    rows: Sequence[Mapping[str, Any]],
    seed: int = SEED,
    per_class: int | None = None,
    exclude_per_class: int | None = None,
) -> list[str]:
    """Per (generator, label), the images ranked ``exclude_per_class + 1`` to ``per_class`` by
    ``sha256(f"{seed}:{uid}")``, sorted (``precision.p1_sample`` minus notebook 39's sample).
    The defaults are read at call time (:data:`CONFIRM_PER_CLASS`, :data:`P512_PER_CLASS`)."""
    per_class = CONFIRM_PER_CLASS if per_class is None else per_class
    exclude_per_class = P512_PER_CLASS if exclude_per_class is None else exclude_per_class
    first = set(precision.p1_sample(rows, exclude_per_class, seed))
    return sorted(set(precision.p1_sample(rows, per_class, seed)) - first)


def tf32_flags() -> dict[str, bool]:
    return {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
    }


def check_tf32() -> dict[str, bool]:
    """The flags, refused unless they are PyTorch's defaults (notebooks 39 and 43 ran with them)."""
    got = tf32_flags()
    if got != TF32_DEFAULTS:
        raise RuntimeError(
            f"TF32 flags {got} are not the defaults {TF32_DEFAULTS} of notebooks 39/43"
        )
    return got


def estimate(
    left: Mapping[str, int], rate: float, factor: float, *, setup: bool = True
) -> dict[str, float]:
    """Minutes and CU of the images ``left`` (keys ``raw``, ``harmonized``, ``confirm``), from
    the measured times; ``by_balance`` is ``by_rate * factor`` (the plan's rule)."""
    sec = sum(left.get(v, 0) * BF16_SECONDS[v] * FP32_OVER_BF16 for v in BF16_SECONDS)
    sec += left.get("confirm", 0) * KEY_SECONDS
    minutes = sec / 60 + (SETUP_MIN if setup else 0.0) + (GUARD_MIN if left.get("confirm") else 0.0)
    by_rate = minutes / 60 * rate
    return {
        "minutes": round(minutes, 1),
        "by_rate": round(by_rate, 2),
        "by_balance": round(by_rate * factor, 2),
    }


def csv_records(rows: Sequence[Mapping[str, Any]], head: str, version: str) -> list[dict[str, Any]]:
    """One P1 CSV's rows of ``head`` and ``version`` as records (``p_real`` and ``p_edited`` as
    floats), in file order."""
    out = []
    for r in rows:
        if r["head"] == head and r["version"] == version:
            out.append(
                {
                    "uid": r["uid"],
                    "generator": r["generator"],
                    "label": r["label"],
                    "p_real": float(r["p_real"]),
                    "p_edited": float(r["p_edited"]),
                    "label_pred": r["label_pred"],
                }
            )
    return out


def confirmation(
    new: Mapping[str, Sequence[Mapping[str, Any]]],
    bf16: Mapping[str, Sequence[Mapping[str, Any]]],
    tol: float = precision.STOP_DIFF,
) -> dict[str, Any]:
    """``new[model]``: the key-setting records of the 2,000 images; ``bf16[model]``: the bf16
    record of the same images. Notebook 43's summary per model and its PASS rule."""
    summaries = {}
    for m, recs in new.items():
        uids = {r["uid"] for r in recs}
        ref = [r for r in bf16[m] if r["uid"] in uids]
        summaries[m] = {
            precision.KEY_SETTING: precision.cause_summary(recs, ref, m),
            "bf16_views_bf16_net": precision.cause_summary(ref, ref, m),
        }
    return {"summary": summaries, "verdict": precision.cause_verdict(summaries, tol)}


def consistency(
    new: Sequence[Mapping[str, Any]], stored: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Notebook 45's fp32 raw records (``p_real``, ``p_edited``) against notebook 39's fp32
    records (``probs``) of the same images: changed verdicts and the largest difference in
    P(real) and P(edited)."""
    by = {r["uid"]: r for r in new}
    if not set(r["uid"] for r in stored) <= set(by):
        raise ValueError("notebook 39's images are not all in the new records")
    changed, d_real, d_edited = [], [], []
    for o in stored:
        n = by[o["uid"]]
        d_real.append(abs(n["p_real"] - o["probs"]["real"]))
        d_edited.append(abs(n["p_edited"] - o["probs"]["edited"]))
        if n["label_pred"] != o["label_pred"]:
            changed.append(o["uid"])
    return {
        "images": len(stored),
        "verdicts_changed": len(changed),
        "changed": changed,
        "max_abs_p_real_diff": float(max(d_real)) if d_real else None,
        "max_abs_p_edited_diff": float(max(d_edited)) if d_edited else None,
        "median_abs_p_real_diff": float(np.median(d_real)) if d_real else None,
    }
