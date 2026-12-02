"""A fake Drive with the seven registry inputs, shaped like the real records (notebook 20's dry
run and tests). No real number is copied here."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from reporting import inputs, tables

CP4 = {
    "session": {"gpu_name": "NVIDIA L4"},
    "verdict": "FAIL",
    "checks": {g: {"status": s} for g, s in (("G1", "FAIL"), ("RF", "PASS"), ("G2", "FAIL"))},
    "p1": {
        h: {v: {"mean_acc": 0.7, "mean_ap": 0.9} for v in ("raw", "harmonized")}
        for h in tables.P1_HEADS
    },
    "p2": {
        h: {
            "all": {
                "iou_edited": 0.51,
                "f1_pooled": 0.67,
                "mean_boundary_f1": 0.23,
                "image_acc_edited": 0.97,
            }
        }
        for h in ("model", "probe")
    },
}
CP5_MAP = {"epg": {"ratio": 1.4, "wilcoxon_p": 1e-7}, "randomization": {"ssim_last": 0.45}}
CP5 = {
    "session": {"gpu_name": "NVIDIA L4"},
    "cp5_validation": {"verdict": "FAIL", "maps": {m: copy.deepcopy(CP5_MAP) for m in tables.MAPS}},
    "p6": {
        "faithfulness_by_part": {
            p: {m: {"epg": {"ratio": 1.2}} for m in tables.MAPS} for p in tables.PARTS
        }
    },
}
TOKEN = {
    "session": {"gpu_name": "Tesla T4"},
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
    "hr_gt": 0.17,
    "verdict_claims": {"rate": 0.18},
    "region_claims": {"rate": 0.16},
    "verdict_accuracy": 0.82,
}
CP6 = {
    "session": {"gpu_name": None},
    "criterion_1_final_reports": {"passes": True},
    "hr_gt": {s: {v: copy.deepcopy(HR) for v in tables.VARIANTS} for s in tables.SETS},
}
CP8 = {
    "session": {"gpu_name": "Tesla T4"},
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
READ30 = {
    "hardware_label": "human read",
    "reports": 30,
    "unsupported": 2,
    "passes": False,
}
WORLD = {
    "cp4_dev": CP4,
    "cp4_dev_ctx": CP4,
    "cp5_faithfulness": CP5,
    "cp5_token_deletion": TOKEN,
    "cp6_analysis": CP6,
    "cp6_read30": READ30,
    "cp8_generation": CP8,
    "t4_gate": T4,
}


def write(root: Path, skip: tuple[str, ...] = ()) -> Path:
    for name, data in WORLD.items():
        if name in skip:
            continue
        p = inputs.path(root, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data))
    return Path(root)
