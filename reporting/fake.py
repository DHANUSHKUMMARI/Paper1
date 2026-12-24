"""A fake Drive with every registry input, shaped like the real records (notebook 20's dry
run and tests). No real number is copied here."""

from __future__ import annotations

import copy
import csv
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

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
_FLOPS = {
    "flops_per_tile": 2_000_000,
    "gflops_per_tile": 0.002,
    "params_total": 10,
    "params_trainable": 3,
}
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

# notebook 27: 6 made-up P6 images; the CSV is written by write() beside the result file
_A4_ORDERS = ("oracle", "random", "decoder", "gradcam", "alpha")
_A4_RNG = np.random.default_rng(27)
ABL4_ROWS = [{"uid": f"p6/{i}", "part": "p6", **{f"token_{o}": float(_A4_RNG.random())
             for o in _A4_ORDERS}} for i in range(6)]  # fmt: skip
ABL4_CSV = "ablation4_token_l4_seed42.csv"


def _csv_bytes(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def _ablation4() -> dict:
    import hashlib

    mean = {o: float(np.mean([r[f"token_{o}"] for r in ABL4_ROWS])) for o in _A4_ORDERS}
    maps = {o: {"mean_auc": mean[o], "mean_random_auc": mean["random"], "wilcoxon_p": 0.5,
                "verdict": "FAIL"} for o in ("decoder", "gradcam", "alpha")}  # fmt: skip
    return {
        "complete": True, "status": {"token_deletion": "complete"},
        "hardware": {"gpu": "NVIDIA L4", "dtype": "bf16 autocast"},
        "token_deletion_l4": {
            "verdict": {"images": 6, "validity": {"mean_oracle_auc": mean["oracle"],
                        "mean_random_auc": mean["random"], "wilcoxon_p": 0.5, "valid": False},
                        "maps": maps},
            "versus_notebook_15_t4": {"images": 6, "token_oracle": {"mean_diff": 0.001},
                                      "token_gradcam": {"mean_diff": -0.002}},
        },
        "alpha_cp5_checks": {"epg": {"mean_epg": 0.3, "ratio": 1.2, "wilcoxon_p": 0.04,
                                     "pass": False},
                             "randomization": {"ssim_last": 0.4, "pass": True}, "pass": False},
        "csv": {"token_deletion": {"file": ABL4_CSV, "rows": len(ABL4_ROWS),
                                   "sha256": hashlib.sha256(_csv_bytes(ABL4_ROWS)).hexdigest()}},
    }  # fmt: skip


ABLATION4 = _ablation4()
_P5C = tables.P5B_CONDITIONS
P5_BASELINES = {
    "complete": {"npr": True, "aide": False},
    "p5": {
        "npr": {c: {"images": 4, "acc": 0.75, "ap": 0.9} for c in _P5C},
        "aide": {c: {"images": 4, "acc": 0.5, "ap": 0.8} for c in _P5C if c != "resize_0.5"},
    },
    "blocks": {"p5b_aide_resize_0.5": {"status": "failed", "error": "RuntimeError: unfold"}},
    "peak_memory": {"npr": {"peak_gpu_memory_gb": 0.026, "images": 4, "images_per_s": 10.0},
                    "aide": {"peak_gpu_memory_gb": 3.804, "images": 4, "images_per_s": 2.0}},
    "hardware_label": "L4",
}  # fmt: skip
# the P5 GenImage images' sizes (h, w) in the fake P1 tar: one below 64 px per side
P5_SIZES = {"g/0": (48, 80), "g/1": (128, 96), "g/2": (300, 200), "d/0": (40, 40)}

# the Claims-Edit rebuild (notebooks 19b, 33, 34) and the multi-region check (notebook 32): the
# real files' schemas, toy values
CP8_V2 = {
    "full": {"drop_rule": {"pairs": 6, "dropped": 1, "max_drops": 1, "pass": True},
             "tar": {"images": 11, "masks": 5, "tar_sha256": "f" * 64}},
    "screen": {"checked": 9, "sensitivity_7_10": {"drawn": 1, "screened": 2}},
    "session": {"gpu_name": "NVIDIA L4"},
}  # fmt: skip
_CC = {"regions": 8, "scored": 8, "unscored_no_tokens": 0, "passed": 3, "cc": 0.375}
P7_SCORING = {
    "p7": {"images": 11, "acc": 0.7272727, "acc_real": 0.8333333, "acc_edited": 0.6,
           "confusion": {"real": {"real": 5, "generated": 0, "edited": 1},
                         "edited": {"real": 2, "generated": 0, "edited": 3}},
           "pixel": {"images": 5, "f1_pooled": 0.55, "iou_edited": 0.38, "auc_pixel": 0.88,
                     "mean_f1_per_image": 0.5, "fp_share_of_pixels": 0.02,
                     "fn_share_of_edited": 0.5},
           "band_iou_mean": 0.07, "cc": _CC},
    "cc_edited_only": {**_CC, "regions": 6, "scored": 6, "passed": 2, "cc": 0.3333333},
    "session": {"gpu_name": "NVIDIA L4"},
}  # fmt: skip


def _hrgt(wrong: int) -> dict[str, object]:
    return {"images": 4, "hr_gt": wrong / 8, "wrong_claims": wrong, "checkable_claims": 8,
            "verdict_accuracy": 0.75, "claims_without_region": 0,
            "verdict_claims": {"checkable": 4, "wrong": 1, "rate": 0.25},
            "region_claims": {"checkable": 4, "wrong": wrong - 1,
                              "rate": (wrong - 1) / 4}}  # fmt: skip


P7_REPORTS = {
    "first_pass": {"claims": 20, "passed": 19, "gr": 0.95, "hr_e": 0.05},
    "hr_gt": {s: {"grounded_final": _hrgt(2), "no_verifier": _hrgt(3), "template": _hrgt(4)}
              for s in ("all", "real", "edited")},
    "reports_retried": 1,
    "session": {"gpu_name": "Tesla T4"},
}  # fmt: skip
_MR = {"images": 2, "gt_regions": 5, "gt_found": 3, "images_all_found": 1, "images_none_found": 0,
       "mean_coverage": 0.6, "pred_e_regions": 4, "pred_on_edit": 3}  # fmt: skip
MULTIREGION = {
    "counts": {"masked": 20, "excluded_flagged_or_shape": 1, "one_region": 12, "multi_region": 6,
               "multi_region_by_source": {"br-gen": 2, "diffseg30k": 3, "sidset": 1}},
    "summary": {"all": {**_MR, "images": 6, "gt_regions": 15, "gt_found": 9},
                "by_source": {s: _MR for s in ("br-gen", "diffseg30k", "sidset")}},
}  # fmt: skip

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
    "ablation4": ABLATION4,
    "p5_baselines": P5_BASELINES,
    "cp8_v2_generation": CP8_V2,
    "p7_scoring": P7_SCORING,
    "p7_reports": P7_REPORTS,
    "multiregion": MULTIREGION,
}


def write(root: Path, skip: tuple[str, ...] = ()) -> Path:
    for name, data in WORLD.items():
        if name in skip:
            continue
        p = inputs.path(root, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data))
    if "ablation4" not in skip:
        (inputs.path(root, "ablation4").parent / ABL4_CSV).write_bytes(_csv_bytes(ABL4_ROWS))
    _p1_tar(Path(root))
    return Path(root)


def _p1_tar(root: Path) -> None:
    """A P1 test-set tar and manifest (testcache layout) and eval_subsets.json with a P5 part."""
    from eviground.data import testcache

    with tempfile.TemporaryDirectory() as tmp:
        rows = []
        for uid, (h, w) in P5_SIZES.items():
            f = Path(tmp) / f"{uid.replace('/', '_')}.png"
            Image.new("RGB", (w, h)).save(f)
            rows.append({"uid": uid, "path": str(f), "label": "real"})
        testcache.build(rows, "p1_subset", root / "runs" / "cache" / "tests")
    part = {u: ("genimage" if u.startswith("g/") else "diffseg_heldout") for u in P5_SIZES}
    sub = root / "runs" / "checkpoints" / "eval_subsets.json"
    sub.parent.mkdir(parents=True, exist_ok=True)
    sub.write_text(json.dumps({"P5": {"part_of": part}}))
