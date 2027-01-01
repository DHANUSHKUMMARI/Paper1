"""CPU unit tests for Batch 2 helpers (``eviground.eval.batch2``)."""

from __future__ import annotations

import json

import pytest

from eviground.eval import batch2


def test_caps_have_04_cu_spare():
    for key, cfg in batch2.CAPS.items():
        assert round(cfg["cap"] - cfg["stop"], 2) == batch2.SPARE_CU, key


def test_select_examples_deterministic_and_flux_failure():
    rows = [
        {"uid": f"u{i:03d}", "dataset": "OpenSDID", "source": "megalith-10m",
         "editor": "FLUX" if i == 5 else "SDXL", "iou": i / 20.0}
        for i in range(20)
    ]
    a = batch2.select_examples(rows, per_bucket=2, seed=42, require_flux_failure=True)
    b = batch2.select_examples(rows, per_bucket=2, seed=42, require_flux_failure=True)
    assert a == b
    assert len(a) == 6
    assert len({r["uid"] for r in a}) == 6
    buckets = {r["bucket"] for r in a}
    assert buckets == {"success", "median", "failure"}
    failures = [r for r in a if r["bucket"] == "failure"]
    assert any(r["editor"] == "FLUX" for r in failures)
    assert all(r["licence"]["share_alike"] is True for r in a)


def test_licence_info_sources():
    assert batch2.licence_info("OpenSDID")["share_alike"] is True
    assert batch2.licence_info("BR-Gen", "ImageNet")["redistribute_raw"] is False
    assert batch2.licence_info("BR-Gen", "Places")["redistribute_raw"] is False
    assert batch2.licence_info("BR-Gen", "COCO")["journal_figure_check_required"] is True
    assert "UNVERIFIED" in batch2.licence_info("Other", "mystery")["licence"]


def test_cap_check_timing_projects_balance_cu():
    res = batch2.cap_check_timing(
        elapsed_s=200.0, n_done=20, n_total=486, rate_cu_h=2.74, stop_at=5.6
    )
    assert res["sec_per_image"] == 10.0
    assert res["projected_cu_balance"] > res["projected_cu_rate"]
    assert res["fits"] is True

    too_slow = batch2.cap_check_timing(
        elapsed_s=2000.0, n_done=20, n_total=486, rate_cu_h=2.74, stop_at=5.6
    )
    assert too_slow["fits"] is False


def test_paired_prefix_drops_incomplete_images():
    recs = [
        {"uid": "a", "condition": "image_only"},
        {"uid": "a", "condition": "image_verdict"},
        {"uid": "a", "condition": "image_full_record"},
        {"uid": "b", "condition": "image_only"},
        {"uid": "b", "condition": "image_verdict"},
    ]
    complete, dropped = batch2.paired_prefix(recs)
    assert complete == ["a"]
    assert dropped == 1


def test_filter_region_claims_rules():
    claims = [
        {"type": "edited_region", "box": [0.1, 0.1, 0.5, 0.5]},
        {"type": "", "box": [0.2, 0.2, 0.4, 0.4]},
        {"type": "noise_anomaly", "box": [0.1, 0.1, 0.3, 0.3]},
        {"type": "edited_region", "box": [0.5, 0.5, 0.2, 0.8]},  # invalid x1 <= x0
        {"type": "edited_region", "box": None},
    ]
    assert len(batch2.filter_region_claims(claims, all_boxes=False)) == 2
    assert len(batch2.filter_region_claims(claims, all_boxes=True)) == 3


def test_prompts_exclude_ground_truth():
    p1 = batch2.build_qwen3vl_prompt("image_only")
    assert "verdict" in p1
    p2 = batch2.build_qwen3vl_prompt(
        "image_verdict",
        verdict={"label_pred": "edited", "p_real": 0.1, "p_generated": 0.1, "p_edited": 0.8},
    )
    assert "Detector verdict" in p2
    p3 = batch2.build_qwen3vl_prompt(
        "image_full_record",
        evidence_record={"gt_mask": "SECRET", "label": "edited", "items": [{"id": "E1"}]},
    )
    assert "SECRET" not in p3
    assert "E1" in p3
    with pytest.raises(ValueError):
        batch2.build_qwen3vl_prompt("image_verdict")
    with pytest.raises(ValueError):
        batch2.build_qwen3vl_prompt("image_full_record")


def test_weak_control_summary_carries_mandatory_label():
    s = batch2.weak_control_summary(0.389, 0.254, 0.280, 0.150, sem_iou=0.366, sem_mcc=0.230)
    assert s["control_label"] == batch2.WEAK_CONTROL_LABEL
    assert "weak control" in s["control_label"]
    assert s["ours_minus_probe_iou"] == pytest.approx(0.109, abs=1e-4)
    assert s["semantic_only_minus_probe_mcc"] == pytest.approx(0.080, abs=1e-4)
    assert json.loads(json.dumps(s)) == s


def test_kaggle_t4_qwen_config():
    dual = batch2.kaggle_t4_qwen_config(2)
    assert dual["dtype"] == "float16"
    assert dual["load_in_4bit"] is False
    single = batch2.kaggle_t4_qwen_config(1)
    assert single["load_in_4bit"] is True
    assert single["quantization"] == "bitsandbytes-nf4-4bit"
    cpu = batch2.kaggle_t4_qwen_config(0)
    assert cpu["quantization"] == "dry-run"
    assert set(batch2.KAGGLE_WALL_CAPS_H) == {"c", "g", "e"}

