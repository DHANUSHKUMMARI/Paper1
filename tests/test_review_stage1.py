"""reporting.review_stage1: per-image scores, polarity, gating, drivers (post hoc, 30 Dec)."""

import math

import pytest

from reporting import review_stage1 as R

A = {"tp": 30, "fp": 10, "fn": 10, "tn": 50}  # IoU 0.6
B = {"tp": 0, "fp": 0, "fn": 20, "tn": 80}  # nothing marked: IoU 0, MCC undefined -> 0
C = {"tp": 0, "fp": 0, "fn": 0, "tn": 100}  # a real image: IoU undefined


def test_image_scores():
    assert R.image_iou(A) == pytest.approx(0.6)
    assert R.image_iou(B) == 0.0
    assert R.image_iou(C) is None
    assert R.image_mcc(B) == (0.0, False)


def test_per_image_summary_skips_undefined_iou():
    s = R.per_image_summary([A, B, C])
    assert s["iou_images"] == 2
    assert s["mean_iou"] == pytest.approx(0.3)
    assert s["mcc_undefined"] == 2  # B
    assert C


def test_per_image_ci_and_diff_shapes():
    ci = R.per_image_ci([A, B, A, B], clusters=["s1", "s1", "s2", "s2"], n_boot=200, seed=1)
    assert ci["mean_iou_ci"][0] <= ci["mean_iou"] <= ci["mean_iou_ci"][1]
    d = R.per_image_diff([A, A], [B, C], clusters=None, n_boot=200, seed=1)
    assert d["iou_images"] == 1  # C has no defined IoU, so only the first pair counts
    assert d["iou"]["estimate"] == pytest.approx(0.6)


def test_complement_and_polarity():
    inv = {"tp": 10, "fp": 50, "fn": 30, "tn": 10}  # a mostly inverted mask
    assert R.complement(inv) == {"tp": 30, "fp": 10, "fn": 10, "tn": 50}
    p = R.polarity_invariant([inv])
    assert p["mcc"] < 0
    assert p["mcc_inv"] == pytest.approx(-p["mcc"])
    assert p["complement_better"]
    assert p["iou_inv"] == pytest.approx(0.6)


def test_gated_counts_move_pixels_to_negatives():
    g = R.gated_counts({"u": A}, {"u": {"label_pred": "real"}})["u"]
    assert g == {"tp": 0, "fp": 0, "fn": 40, "tn": 60}
    assert R.gated_counts({"u": A}, {"u": {"label_pred": "edited"}})["u"] == A


def test_pixel_shares_and_leave_one_out():
    meta = {u: {"source": s, "region": "Stuff"} for u, s in (("a", "COCO"), ("b", "Places"))}
    big = {k: v * 10 for k, v in A.items()}
    sh = R.pixel_shares({"a": sum(big.values()), "b": sum(B.values())}, meta)
    assert sh["largest_image"]["uid"] == "a"
    assert sh["by_source"]["COCO"]["share"] == pytest.approx(1000 / 1100)
    lo = R.leave_one_out({"a": big, "b": B}, {"a": B, "b": B}, "iou", meta, top=1)
    assert lo["largest_changes"][0]["uid"] == "a"
    full = (300 / (300 + 100 + 100 + 20)) - 0.0
    assert lo["difference"] == pytest.approx(full)
    assert lo["largest_changes"][0]["change"] == pytest.approx(-full)
    w = R.without_source({"a": big, "b": B}, {"a": B, "b": B}, "mcc", meta, "COCO")
    assert w["images"] == 1
    assert math.isclose(w["difference"], 0.0)
