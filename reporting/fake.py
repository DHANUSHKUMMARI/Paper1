"""A fake Drive with every registry input, shaped like the real records (notebook 20's dry
run and tests). No real number is copied here."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from reporting import ablation5 as a5
from reporting import inputs, tables

L4 = "NVIDIA L4"
T4_GPU = "Tesla T4"

CP4 = {
    "session": {"gpu_name": L4},
    "verdict": "FAIL",
    "checks": {g: {"status": s} for g, s in (("G1", "FAIL"), ("RF", "PASS"), ("G2", "FAIL"))},
    "p1": {
        h: {
            v: {
                "mean_acc": 0.7,
                "mean_ap": 0.9,
                "per_generator": {
                    g: {"acc": 0.6, "acc_real": 0.99, "acc_generated": 0.2, "ap": 0.9}
                    for g in tables.GENERATORS
                },
            }
            for v in ("raw", "harmonized")
        }
        for h in tables.P1_HEADS
    },
    "p2": {
        h: {
            "all": {
                "iou_edited": 0.51,
                "f1_pooled": 0.67,
                "mean_boundary_f1": 0.23,
                "image_acc_edited": 0.97,
                "fp_share_of_pixels": 0.13,
                "fn_share_of_edited": 0.31,
                "heldout_pixels": {"iou_edited": 0.46},
            },
            "real_base": {"iou_edited": 0.75},
        }
        for h in ("model", "probe")
    },
}
CP5_MAP = {"epg": {"ratio": 1.4, "wilcoxon_p": 1e-7}, "randomization": {"ssim_last": 0.45}}
CP5 = {
    "session": {"gpu_name": L4},
    "cp5_validation": {"verdict": "FAIL", "maps": {m: copy.deepcopy(CP5_MAP) for m in tables.MAPS}},
    "p6": {
        "faithfulness_by_part": {
            p: {m: {"epg": {"ratio": 1.2}} for m in tables.MAPS} for p in tables.PARTS
        }
    },
}
LOCDIAG = {
    "session": {"gpu_name": L4},
    "edited": {
        "model": {
            "by_base_type": {
                b: {"fp_share_of_pixels": 0.3, "fn_share_of_edited": 0.2, "iou_edited": 0.4}
                for b in ("ai", "real")
            }
        }
    },
}
CP1 = {
    "session": {"gpu_name": None},
    "result": {"metadata_classifier": {"criterion_score": 0.51, "criterion_pass": True}},
}
STEPS = ("heads", "fusion", "trace", "semantic_lora")
TOKEN = {
    "session": {"gpu_name": T4_GPU},
    "randomization": {
        "validation": {
            m: [{"step": st, "ssim_mean": 0.4, "spearman_mean": 0.1} for st in STEPS]
            for m in tables.MAPS
        }
    },
    "primary_map": "decoder",
    "token_deletion": {
        p: {
            "validity": {"valid": True, "mean_random_auc": 0.57},
            "maps": {m: {"mean_auc": 0.5, "verdict": "PASS"} for m in tables.MAPS},
        }
        for p in tables.PARTS
    },
}
HR = {
    "images": 6,
    "checkable_claims": 10,
    "wrong_claims": 2,
    "hr_gt": 0.17,
    "verdict_claims": {"checkable": 6, "rate": 0.18},
    "region_claims": {"checkable": 4, "rate": 0.16},
    "verdict_accuracy": 0.82,
}
CP6 = {
    "session": {"gpu_name": None},
    "criterion_1_final_reports": {"passes": True},
    "hr_gt": {s: {v: copy.deepcopy(HR) for v in tables.VARIANTS} for s in tables.SETS},
    "template": {"as_run": {"reports": 6, "failing_claims": 2, "reports_with_a_failing_claim": 1}},
}
_FIRST = {
    "claims": 20,
    "passed": 19,
    "gr": 0.95,
    "hr_e": 0.05,
    "limitation_claims": {"failed": 1, "passed": 2},
    "rejections_by_rule": {"a": 1, "schema": 1},
    "rejections_by_rule_and_region": {"a:A": 1, "schema:other": 1},
}
REPORTS = {
    "session": {"gpu_name": T4_GPU},
    "first_pass_p6": _FIRST,
    "first_pass_p6_mllm": {**_FIRST, "gr": 0.96, "hr_e": 0.04},
}
_FLOPS = {"flops_per_tile": 2_000_000, "gflops_per_tile": 0.002, "params_total": 10,
          "params_trainable": 3}
FLOPS = {"models": {m: dict(_FLOPS) for m in tables.EFF_MODELS}, "config": "debug (fake)"}
BASELINE_FLOPS = {
    "models": {
        k: {"flops": 3_000_000, "gflops": 0.003, "inputs": "fake", "params_total": 50,
            "params_trainable": 50, "convention": "torch FlopCounterMode, 2 FLOPs per multiply-add"}
        for k, _label, _metric in tables.EFF_BASELINE_FLOPS
    },
    "not_counted": "fake",
    "hardware_label": "cpu",
}  # fmt: skip
CP8 = {
    "session": {"gpu_name": T4_GPU},
    "plan_images": 129,
    "full": {
        "kept_pairs": 126,
        "photos_without_instance": 21,
        "drop_share": 0.16,
        "drop_rule_pass": False,
        "tar": {"images": 255, "masks": 126, "tar_sha256": "b4"},
    },
}
T4 = {
    "hardware_label": "T4 fp16, parity failed",
    "pass": False,
    "checks": {g: {"value": 0.7, "threshold": 0.75, "pass": g != "G3"} for g in ("G2", "G3", "G4")},
}
_PIX = {
    "images": 3,
    "iou_edited": 0.27,
    "miou_two_class": 0.57,
    "f1_pooled": 0.42,
    "fn_share_of_edited": 0.67,
    "fp_share_of_pixels": 0.03,
    "auc_pixel": 0.82,
    "mean_boundary_f1": 0.06,
    "image_acc_edited": 0.7,
}
P3B = {
    "label": "post-freeze P3b rerun (fake)",
    "checks": {"all_pass": True},
    "p3b": {
        "images": 6,
        "acc": 0.5,
        "macro_f1": 0.5,
        "f1": {"real": 0.5, "generated": 0.5, "edited": 0.5},
        "confusion": {
            t: {p: int(t == p) * 2 for p in ("real", "generated", "edited")}
            for t in ("real", "generated", "edited")
        },
        "tampered_pixels": _PIX,
        "tampered_pixels_incl_flagged": {**_PIX, "images": 4},
        "masks_resized": 1,
        "masks_aspect_flagged": 1,
    },
    "_provenance": {"code": {"src": "postfreeze"}, "hardware_label": "L4 bf16"},
}
READ30 = {
    "hardware_label": "human read",
    "reports": 30,
    "unsupported": 2,
    "passes": False,
}


def _ablation5() -> dict:
    """Notebook 18c's result for a made-up 8-image P6 (one flagged mask), by its own code."""
    rows = []
    for i in range(8):
        for j, v in enumerate(sorted({*a5.LEVELS["P6"], *a5.LEVELS["P6_mllm"]})):
            rc = (i + j) % 3
            rows.append({"uid": f"u{i}", "variant": v, "flagged": int(i == 7), "checkable": 1 + rc,
                         "wrong": (i * j) % (2 + rc), "no_region": 0, "verdict_wrong": 0,
                         "region_checkable": rc, "region_wrong": min(rc, (i * j) % (2 + rc)),
                         "verdict_right": 1})  # fmt: skip
    p6 = [f"u{i}" for i in range(8)]
    return a5.analyse(rows, {"P6": p6, "P6_mllm": p6[:4]}, n_boot=50)


ABLATION5 = _ablation5()
WORLD = {
    "cp1_integrity": CP1,
    "cp4_dev": CP4,
    "cp4_dev_ctx": CP4,
    "cp4_locdiag": LOCDIAG,
    "cp4_locdiag_ctx": LOCDIAG,
    "cp5_faithfulness": CP5,
    "cp5_token_deletion": TOKEN,
    "cp6_analysis": CP6,
    "cp6_reports": REPORTS,
    "cp6_read30": READ30,
    "cp8_generation": CP8,
    "t4_gate": T4,
    "p3b_postfreeze": P3B,
    "efficiency_flops": FLOPS,
    "efficiency_baseline_flops": BASELINE_FLOPS,
    "ablation5": ABLATION5,
}


def write(root: Path, skip: tuple[str, ...] = ()) -> Path:
    for name, data in WORLD.items():
        if name in skip:
            continue
        p = inputs.path(root, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data))
    return Path(root)
