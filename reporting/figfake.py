"""Made-up inputs for notebook 29's dry run and ``tests/test_figures.py``.

Same table row / metric names and per-image columns as the real inputs (``reporting.tables``,
``reporting.ablation5``, the P1 and rescore CSVs), small sizes, fixed seeds. Never used for a
real figure: notebook 29 reads these only when ``EVIGROUND_DRY_RUN=1``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from reporting import msfigures as mf
from reporting import robustness as rmod
from reporting import tables

SRC, SHA = "fake/source.json", "0" * 64


def _r(table: str, row: str, metric: str, value: Any) -> dict[str, Any]:
    return {
        "table": table,
        "row": row,
        "metric": metric,
        "value": value,
        "split": "test",
        "version": "-",
        "hardware": "fake",
        "source": SRC,
        "key": metric,
        "sha256": SHA,
    }


def gate() -> dict[str, Any]:
    """A CP4 gate file whose detection numbers are the 4 Dec figure's."""
    gen = mf.FOUR_DEC["generated_called_generated"]
    det = {
        v: {
            "mean_acc": float(np.mean(list(mf.FOUR_DEC[v].values()))),
            "per_generator": {
                g: {"acc": mf.FOUR_DEC[v][g], "acc_generated": gen.get(g, 0.99), "ap": 0.9}
                for g in mf.GENERATORS
            },
        }
        for v in ("raw", "harmonized")
    }
    return {"p1": {"detection": det}}


def det_block() -> dict[str, Any]:
    pg = {g: {"acc": 0.5 + 0.05 * i, "ap": 0.6 + 0.04 * i} for i, g in enumerate(mf.GENERATORS)}
    return {
        "table": {
            "detection": {"raw": {"per_generator": pg}},
            "detection_probe": {"raw": {"per_generator": pg}},
        }
    }


def p5_rows() -> tuple[list, list]:
    ours, base = [], []
    for k, cond in enumerate(rmod.CONDITIONS):
        a = 0.9 - 0.02 * k
        d = f"detection model, GenImage part, {cond}"
        u = f"unified model, DiffSeg30k part, {cond}"
        ours += [
            _r("p5", d, "acc", a),
            _r("p5", d, "acc_ci_lo", a - 0.01),
            _r("p5", d, "acc_ci_hi", a + 0.01),
            _r("p5", u, "iou_edited", a - 0.4),
            _r("p5", u, "image_acc_edited", a - 0.1),
            _r("p5", u, "image_acc_edited_ci_lo", a - 0.12),
            _r("p5", u, "image_acc_edited_ci_hi", a - 0.08),
        ]
        for name in ("NPR", "AIDE"):
            v = tables.P5B_GAP if (name, cond) == ("AIDE", "resize_0.5") else a - 0.3
            base.append(_r("p5b", f"{name} {cond}", "acc", v))
    return ours, base


def ablation_rows() -> tuple[list, list, list]:
    ab2 = []
    for m in mf.AB2_METRICS:
        ab2 += [
            _r("ab2", m, k, v)
            for k, v in (
                ("diff", 0.02),
                ("diff_ci_lo", 0.01),
                ("diff_ci_hi", 0.03),
                ("p_holm", 0.0),
                ("two_sd", 0.015),
                ("verdict", "real"),
            )
        ]
    ab5 = []
    for cid in mf.AB5_IDS:
        row = f"{cid} on {mf.AB5_SETS[cid]} (Holm family)"
        n = 4 if cid == "image_shown" else 7
        ab5 += [
            _r("ab5", row, k, v)
            for k, v in (
                ("n", n),
                ("diff_hr_gt", -0.05),
                ("ci_lo", -0.08),
                ("ci_hi", -0.02),
                ("p_holm", 0.01),
            )
        ]
    for s, variants in (
        ("P6", ("grounded_final", "no_verifier", "template_fixed")),
        ("P6_mllm", mf.HALL_COMMON),
    ):
        for v in variants:
            row = f"{v} on {s} (level)"
            ab5 += [
                _r("ab5", row, "hr_gt", 0.2),
                _r("ab5", row, "hr_gt_ci_lo", 0.15),
                _r("ab5", row, "hr_gt_ci_hi", 0.25),
            ]
    ab4 = []
    for other in ("gradcam", "decoder"):
        row = f"token deletion: alpha-{other}"
        ab4 += [
            _r("ab4", row, "diff", -0.01),
            _r("ab4", row, "diff_ci_lo", -0.02),
            _r("ab4", row, "diff_ci_hi", 0.0),
        ]
    return ab2, ab5, ab4


def ablation5_per_image() -> tuple[list[dict[str, str]], dict[str, str]]:
    """8 P6 images (u7 flagged), the first 4 also in P6_mllm; and each image's part."""
    rows = []
    for i in range(8):
        variants = ["grounded_final", "no_verifier", "template_fixed"]
        if i < 4:
            variants += ["image_baseline"]
        for j, v in enumerate(variants):
            rc = (i + j) % 3
            rows.append(
                {
                    "uid": f"u{i}",
                    "variant": v,
                    "flagged": str(int(i == 7)),
                    "checkable": str(1 + rc),
                    "wrong": str((i * j) % (2 + rc)),
                    "no_region": "0",
                    "verdict_wrong": str(int(i % 2 == 0)),
                    "region_checkable": str(rc),
                    "region_wrong": str(min(rc, i % 2)),
                    "verdict_right": "1",
                }
            )
    parts = ("diffseg_heldout", "sidset_tampered", "brgen", "real")
    return rows, {f"u{i}": parts[i % 4] for i in range(8)}


def p1_csv(seed: int, heads: tuple[str, ...]) -> list[dict[str, str]]:
    rng = np.random.default_rng(seed)
    rows = []
    for head in heads:
        for g in mf.GENERATORS:
            for i in range(20):
                label = "generated" if i % 2 else "real"
                p = float(np.clip(rng.normal(0.3 if label == "generated" else 0.7, 0.2), 0, 1))
                rows.append(
                    {
                        "uid": f"{g}/{i}",
                        "head": head,
                        "version": "raw",
                        "generator": g,
                        "label": label,
                        "p_real": f"{p:.6f}",
                        "label_pred": "real" if p >= 0.5 else "generated",
                    }
                )
    return rows


def rescore_p2(n: int = 30) -> list[dict[str, str]]:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n):
        gt = int(rng.integers(100, 4000))
        tp = int(rng.integers(0, gt))
        rows.append(
            {
                "uid": f"p2/{i}",
                "base_type": ("real", "ai")[i % 2],
                "label_pred": "edited",
                "tp": str(tp),
                "fp": str(int(rng.integers(0, 500))),
                "fn": str(gt - tp),
                "tn": "0",
                "pixels": "65536",
                "gt_pixels": str(gt),
            }
        )
    return rows


def p3b_rows() -> list[dict[str, Any]]:
    c = ("real", "generated", "edited")
    return [_r("p3b", "confusion", f"{t}->{p}", 10 if t == p else 2) for t in c for p in c]


def faith_rows() -> list[dict[str, Any]]:
    out = []
    for part in mf.PARTS:
        for m in ("decoder", "gradcam", "random"):
            out.append(_r("faith", f"P6 {part} {m}", "token_deletion_auc", 0.3))
        out.append(_r("faith", f"P6 {part} decoder", "token_deletion_verdict", "faithful"))
    return out


def token() -> dict[str, Any]:
    steps = ("heads", "fusion", "trace", "semantic_lora")
    return {
        "randomization": {
            "validation": {
                m: [{"step": s, "ssim_mean": 0.6 - 0.1 * k} for k, s in enumerate(steps)]
                for m in ("decoder", "gradcam")
            }
        }
    }


def cp4_dev_rows() -> list[dict[str, Any]]:
    return [_r("cp4_dev", "P2 unified patch probe", "iou_edited", 0.2)]
