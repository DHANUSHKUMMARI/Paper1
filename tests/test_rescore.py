"""P2 / P3 rescore (notebook 17e): count rows and the exact-reproduction check."""

import json

import numpy as np
import pytest

from eviground.eval import phasec, rescore
from eviground.eval.tiled import mask_record, pooled


def _counts(rng, h=16, w=16, editors=False):
    prob = rng.random((h, w))
    gt = np.zeros((h, w), bool)
    gt[4:10, 3:12] = True
    ed = np.where(gt, 3, 0) if editors else None
    return mask_record(prob, gt, editors=ed)


def _p2_record(i, rng):
    c = _counts(rng, editors=True)
    return {"uid": f"diffseg30k/validation/{i}.png", "base_type": "real" if i % 2 else "ai",
            "heads": {"model": c}, "labels": {"model": "edited"}}  # fmt: skip


def _p3_record(uid, rng):
    return {"uid": uid, "label_pred": "edited", "mask": _counts(rng)}


P3_UIDS = [
    "BR-Gen/Forged/LaMa/Stuff/ImageNet/n01440764_10026_stuff.png",
    "BR-Gen/Forged/SDXL/Stuff/ImageNet/n01440764_10026_stuff.png",
    "BR-Gen/Forged/MAT/Background/COCO/000000232161_background.png",
    "BR-Gen/Forged/SDXL/Background/COCO/000000232161_background.png",
]


def test_p2_rows_keep_every_count_and_pool_like_the_main_run():
    rng = np.random.default_rng(0)
    recs = [_p2_record(i, rng) for i in range(5)]
    rows = rescore.p2_rows(recs)
    assert [r["uid"] for r in rows] == [r["uid"] for r in recs]
    assert all(set(rescore.COUNTS + rescore.HELDOUT) <= set(r) for r in rows)
    ref = pooled([r["heads"]["model"] for r in recs])
    assert rescore.pooled_iou(rows) == ref["iou_edited"]
    assert (
        rescore.pooled_iou(rows, "ho_")
        == pooled([r["heads"]["model"] for r in recs], "ho_")["iou_edited"]
    )


def test_p3_rows_carry_method_and_the_source_image_cluster():
    rng = np.random.default_rng(1)
    recs = [_p3_record(u, rng) for u in P3_UIDS]
    rows = rescore.p3_rows(recs)
    assert [r["method"] for r in rows] == ["LaMa", "SDXL", "MAT", "SDXL"]
    # the same source image under two methods is one cluster; the region suffix is dropped
    assert rows[0]["cluster"] == rows[1]["cluster"] == "ImageNet/n01440764_10026"
    assert rows[2]["cluster"] == rows[3]["cluster"] == "COCO/000000232161"
    assert [r["uid"] for r in rescore.unseen(rows)] == [P3_UIDS[0], P3_UIDS[2]]


def test_p3_rows_refuse_records_without_counts_or_outside_brgen():
    with pytest.raises(ValueError, match="no pixel counts"):
        rescore.p3_rows([{"uid": P3_UIDS[0], "label_pred": "edited"}])
    mask = _counts(np.random.default_rng(2))
    outside = [{"uid": "other/x.png", "label_pred": "edited", "mask": mask}]
    with pytest.raises(ValueError, match="not a BR-Gen"):
        rescore.p3_rows(outside)


def test_reproduce_matches_the_main_run_summaries_exactly():
    rng = np.random.default_rng(3)
    p2 = [_p2_record(i, rng) for i in range(4)]
    from eviground.eval import runner

    block2 = {"p2": runner.p2_summary(p2, "model")}
    assert rescore.reproduce("p2", rescore.p2_rows(p2), block2)["reproduces"] is True
    p3 = [_p3_record(u, rng) for u in P3_UIDS]
    block3 = {"p3": phasec.p3_summary(p3)}
    out = rescore.reproduce("p3", rescore.p3_rows(p3), block3)
    assert out["reproduces"] is True
    assert [c["images"] for c in out["checks"]] == [4, 2]


def test_reproduce_fails_on_one_pixel_or_one_image():
    rng = np.random.default_rng(4)
    recs = [_p2_record(i, rng) for i in range(4)]
    from eviground.eval import runner

    block = {"p2": runner.p2_summary(recs, "model")}
    rows = rescore.p2_rows(recs)
    rows[0]["fp"] += 1  # one pixel
    bad = rescore.reproduce("p2", rows, block)
    assert bad["reproduces"] is False
    assert bad["checks"][0]["diff"] != 0
    assert rescore.reproduce("p2", rescore.p2_rows(recs[:3]), block)["reproduces"] is False
    assert rescore.reproduce("p2", rescore.p2_rows(recs), {})["reproduces"] is False  # no reference
    with pytest.raises(ValueError):
        rescore.reproduce("p4", rows, block)


def _main_rows(kind, rows):
    if kind == "p2":
        return [{"uid": r["uid"], "labels": json.dumps({"model": r["label_pred"]})} for r in rows]
    return [_px(r) for r in rows]


def _px(r):
    """What notebook 17 wrote per P3 image (``phasec.strip_hist``): px_* from tiled.per_image."""
    tp, fp, fn, n = r["tp"], r["fp"], r["fn"], r["pixels"]
    return {"uid": r["uid"], "px_iou": repr(tp / (tp + fp + fn)), "px_share": repr((tp + fn) / n),
            "px_pred_share": repr((tp + fp) / n)}  # fmt: skip


def test_main_run_counts_are_recovered_exactly_from_its_saved_ratios():
    rng = np.random.default_rng(5)
    recs = [_p2_record(i, rng) for i in range(6)]
    from eviground.eval import runner

    summary = runner.p2_summary(recs, "model")["all"]
    rows = rescore.p2_rows(recs)
    counts = rescore.pooled_counts(rows)
    assert rescore.recovered_counts(summary, sum(counts.values())) == counts
    assert rescore.recovered_counts({"iou_edited": 0.5}, 100) is None  # a ratio missing


def test_reproduce_checks_image_ids_and_per_image_values():
    rng = np.random.default_rng(6)
    from eviground.eval import runner

    p2 = [_p2_record(i, rng) for i in range(4)]
    rows2 = rescore.p2_rows(p2)
    block2 = {"p2": runner.p2_summary(p2, "model")}
    ok = rescore.reproduce("p2", rows2, block2, _main_rows("p2", rows2))
    assert ok["reproduces"] is True
    assert ok["per_image"]["differing"] == 0
    other = _main_rows("p2", rows2)
    other[0]["labels"] = json.dumps({"model": "real"})  # one label differs
    other[1]["uid"] = "elsewhere.png"  # one image id differs
    bad = rescore.reproduce("p2", rows2, block2, other)
    assert bad["reproduces"] is False
    assert bad["checks"][0]["match"] is True  # the pooled counts alone still match
    pi = bad["per_image"]
    assert (pi["only_rescore"], pi["only_main_run"], pi["value_differs"]) == (1, 1, 1)
    p3 = [_p3_record(u, rng) for u in P3_UIDS]
    rows3 = rescore.p3_rows(p3)
    block3 = {"p3": phasec.p3_summary(p3)}
    main3 = _main_rows("p3", rows3)
    assert rescore.reproduce("p3", rows3, block3, main3)["reproduces"] is True
    main3[2]["px_iou"] = repr(float(main3[2]["px_iou"]) + 1e-9)  # one image's IoU off
    assert rescore.reproduce("p3", rows3, block3, main3)["per_image"]["value_differs"] == 1


def test_one_pixel_moved_between_classes_is_caught_and_reported():
    rng = np.random.default_rng(7)
    from eviground.eval import runner

    recs = [_p2_record(i, rng) for i in range(4)]
    block = {"p2": runner.p2_summary(recs, "model")}
    rows = rescore.p2_rows(recs)
    rows[0]["tn"] -= 1  # a background pixel now a false positive: same image size
    rows[0]["fp"] += 1
    out = rescore.reproduce("p2", rows, block)
    assert out["reproduces"] is False
    assert out["checks"][0]["count_deltas"] == {"tp": 0, "fp": 1, "fn": 0, "tn": -1}
    text = rescore.diff_report(out)
    assert "NO MATCH" in text
    assert "'fp': 1" in text


def test_pilot_rule_runs_the_rest_only_after_an_exact_reproduction():
    def runner_with(pilot_result):
        ran = []

        def run_one(b):
            ran.append(b)
            return pilot_result if b == "pilot" else {"reproduce": {"reproduces": True}}

        return ran, run_one

    ran, fn = runner_with({"reproduce": {"reproduces": True}})
    out = rescore.run_with_pilot(["pilot", "a", "b"], fn)
    assert ran == ["pilot", "a", "b"]
    assert out["pilot_reproduces"] is True
    for bad in ({"reproduce": {"reproduces": False}}, None):  # no match; failed / skipped block
        ran, fn = runner_with(bad)
        out = rescore.run_with_pilot(["pilot", "a", "b"], fn)
        assert ran == ["pilot"]
        assert out["pilot_reproduces"] is False
        assert out["stopped"]


def test_pixel_totals_catch_counts_scaled_by_a_common_factor():
    rng = np.random.default_rng(8)
    from eviground.eval import runner

    recs = [_p2_record(i, rng) for i in range(4)]
    rows = rescore.p2_rows(recs)
    sizes = {r["uid"]: (16, 16) for r in rows}  # the images' H x W, as staged
    assert rescore.pixel_totals(rows, sizes)["match"] is True
    doubled = [{**r, **{k: 2 * r[k] for k in (*rescore.COUNTS, *rescore.HELDOUT)}} for r in rows]
    block = {"p2": runner.p2_summary(recs, "model")}
    # every pooled ratio still matches, and the recovered counts are scaled with them ...
    assert rescore.reproduce("p2", doubled, block)["reproduces"] is True
    # ... but the totals no longer equal the images' pixel counts
    out = rescore.pixel_totals(doubled, sizes)
    assert out["match"] is False
    assert out["mismatched"] == 4
    assert rescore.pixel_totals(rows, {})["match"] is False  # an image without its size


def test_p3_counts_moved_between_images_with_pooled_sums_and_ious_kept_are_caught():
    def row(uid, tp, fp, fn, method="LaMa"):
        n = 100
        return {"uid": uid, "method": method, "tp": tp, "fp": fp, "fn": fn, "tn": n - tp - fp - fn,
                "pixels": n, "gt_pixels": tp + fn}  # fmt: skip

    rows = [row("a", 2, 2, 0), row("b", 1, 1, 0)]  # IoU 0.5 each
    main_rows = [_px(r) for r in rows]
    pooled = {**rescore.ratios(rescore.pooled_counts(rows)), "images": 2}
    block = {"p3": {"all": pooled, "unseen_methods": pooled}}
    assert rescore.reproduce("p3", rows, block, main_rows)["reproduces"] is True
    moved = [row("a", 1, 1, 0), row("b", 2, 2, 0)]  # same pooled counts, same IoU per image
    assert rescore.pooled_counts(moved) == rescore.pooled_counts(rows)
    out = rescore.reproduce("p3", moved, block, main_rows)
    assert out["checks"][0]["match"] is True
    assert out["per_image"]["value_differs"] == 2
    assert out["reproduces"] is False
    assert rescore.image_counts(main_rows[0], 100) == (2, 2, 0)
