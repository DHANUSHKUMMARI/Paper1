"""reporting.locref: the localization references of the 29 Dec 2026 amendment (post hoc)."""

import math

import numpy as np
import pytest

from reporting import locref as L


def _c(tp, fp, fn, tn):
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def test_mcc_matches_the_formula_and_is_zero_when_undefined():
    c = _c(30, 10, 20, 40)
    want = (30 * 40 - 10 * 20) / math.sqrt(40 * 50 * 50 * 60)
    assert L.mcc(c) == (pytest.approx(want), True)
    assert L.mcc(_c(0, 0, 5, 5)) == (0.0, False)  # nothing marked: undefined -> 0
    perfect = L.mcc(_c(10, 0, 0, 90))
    assert perfect[0] == pytest.approx(1.0)
    assert perfect[1]


def test_mark_every_pixel_scores_the_edited_share_and_carries_no_information():
    rows = [_c(3, 1, 2, 4), _c(0, 5, 6, 9)]
    m = L.summary([L.mark_all(c) for c in rows])
    edited = sum(c["tp"] + c["fn"] for c in rows)
    total = sum(sum(c.values()) for c in rows)
    assert m["iou"] == pytest.approx(edited / total)
    assert m["mcc"] == 0.0
    assert not m["mcc_defined"]


def test_gated_counts_hide_the_mask_of_an_image_not_called_edited():
    c = _c(5, 2, 3, 10)
    assert L.gated(c, True) == c
    assert L.gated(c, False) == _c(0, 0, 8, 12)
    assert sum(L.gated(c, False).values()) == sum(c.values())


def test_rebuilt_counts_take_tn_from_the_pixel_count():
    assert L.with_tn((5, 2, 3), 100) == _c(5, 2, 3, 90)


def _p3_meta():
    meta = {}
    k = 0
    for method in ("BrushNet", "SDXL"):
        for region in ("Stuff", "Background"):
            for source in ("COCO", "ImageNet", "Places"):
                for i in range(4):
                    u = f"BR-Gen/{method}/{region}/{source}/{i}.png"
                    meta[u] = {
                        "uid": u, "method": method, "region": region, "source": source,
                        "cluster": f"{source}/{i}", "label_pred": "edited" if k % 3 else "real",
                        "tp": 5 + i, "fp": 2, "fn": 3, "tn": 20,
                        "pixels": 30 + i, "gt_pixels": 8 + i,
                    }  # fmt: skip
                    k += 1
    return meta


def test_p3_subsets_follow_the_amendment():
    meta = _p3_meta()
    names = dict(L.subsets("p3", meta))
    assert len(names["all"]) == 48
    assert len(names["unseen editors"]) == 24  # SDXL left out
    assert len(names["clean (ImageNet + Places, unseen)"]) == 16
    assert set(names) >= {
        "unseen, region Stuff",
        "unseen, region Background",
        "unseen, source COCO",
    }
    assert all(meta[u]["method"] != "SDXL" for u in names["unseen, source Places"])


def test_identical_model_gives_zero_differences_and_gated_pairs_with_ours_gated():
    meta = _p3_meta()
    same = {u: {"all": L.counts_of(r), "ho": None} for u, r in meta.items()}
    models = {"deeplab": same, "sida_gated": same, "trufor": {u: same[u] for u in list(same)[:-2]}}
    rows = L.compare("p3", meta, {42: meta, 123: meta, 2026: meta}, models, n_boot=200, seed=1)
    allrow = rows[0]
    d = allrow["models"]["deeplab"]
    assert d["diff_iou"]["estimate"] == pytest.approx(0.0)
    assert d["diff_mcc"]["estimate"] == pytest.approx(0.0)
    assert allrow["models"]["trufor"]["images"] == 46  # only the shared images
    g = allrow["models"]["sida_gated"]
    gated_ours = L.summary(
        [L.gated(L.counts_of(r), r["label_pred"] == "edited") for r in meta.values()]
    )
    assert g["ours"]["iou"] == pytest.approx(gated_ours["iou"])
    assert L.registry.is_pending(allrow["models"]["sida_mask"])
    assert allrow["seed_summary"]["iou"]["std"] == pytest.approx(0.0)


def test_heldout_rows_need_heldout_counts():
    meta = {
        f"d/{i}.png": {
            "uid": f"d/{i}.png",
            "base_type": "real" if i % 2 else "ai",
            "label_pred": "edited",
            "tp": 5,
            "fp": 1,
            "fn": 2,
            "tn": 9,
            "pixels": 17,
            "gt_pixels": 7,
            "ho_tp": 3,
            "ho_fp": 1,
            "ho_fn": 1,
            "ho_tn": 9,
        }  # fmt: skip
        for i in range(6)
    }
    with_ho = {
        u: {"all": L.counts_of(r), "ho": L.counts_of(r, heldout=True)} for u, r in meta.items()
    }
    without = {u: {"all": L.counts_of(r), "ho": None} for u, r in meta.items()}
    rows = L.compare("p2", meta, {42: meta}, {"deeplab": with_ho, "trufor": without},
                     heldout=True, n_boot=100, seed=1)  # fmt: skip
    r = rows[0]
    assert r["mark_all"]["iou"] == pytest.approx(
        4 / 14
    )  # ho_tp + ho_fn over held-out-relevant pixels
    assert r["models"]["deeplab"]["diff_iou"]["estimate"] == pytest.approx(0.0)
    assert L.registry.is_pending(r["models"]["trufor"])
    assert [x["subset"] for x in rows] == ["all", "real-photo base", "AI-generated base"]


def test_review_check_lists_every_value_and_flags_differences():
    meta = _p3_meta()
    same = {u: {"all": L.counts_of(r), "ho": None} for u, r in meta.items()}
    res = {
        "p3": {
            "all_pixels": L.compare(
                "p3", meta, {42: meta}, {"deeplab": same, "trufor": same}, n_boot=50, seed=1
            )
        },  # fmt: skip
        "p2": {"all_pixels": []},
    }
    chk = L.review_check(res)
    assert len(chk) == len(L.REVIEW)
    p3 = [c for c in chk if c["set"] == "p3"]
    assert all(c["repository"] is not None for c in p3)
    assert not any(c["agrees"] for c in chk if c["set"] == "p2")  # nothing computed there
    m = next(c for c in chk if c["value"] == "mark_all_iou" and c["set"] == "p3")
    assert m["difference"] == pytest.approx(m["repository"] - 0.563)


def test_stat_matches_summary():
    rows = [_c(3, 1, 2, 4), _c(7, 2, 1, 30), _c(0, 0, 3, 8)]
    idx = np.arange(3)
    assert L._stat(rows, "iou")(idx) == pytest.approx(L.summary(rows)["iou"])
    assert L._stat(rows, "mcc")(idx) == pytest.approx(L.summary(rows)["mcc"])


def test_run_is_pending_without_inputs(tmp_path):
    out = L.run(tmp_path, {"pixel_ci": {}, "inputs": {}}, tmp_path, tmp_path, n_boot=10)
    assert L.registry.is_pending(out["pending"])


def test_table_rows_carry_every_value_and_label_rebuilt_counts():
    from reporting import tables

    meta = _p3_meta()
    same = {u: {"all": L.counts_of(r), "ho": None} for u, r in meta.items()}
    rebuilt = {**same, "_rebuilt": True}
    p2meta = {
        f"d/{i}.png": {
            "uid": f"d/{i}.png",
            "base_type": "real" if i % 2 else "ai",
            "label_pred": "edited",
            "tp": 5,
            "fp": 1,
            "fn": 2,
            "tn": 9,
            "pixels": 17,
            "gt_pixels": 7,
            "ho_tp": 3,
            "ho_fp": 1,
            "ho_fn": 1,
            "ho_tn": 9,
        }  # fmt: skip
        for i in range(6)
    }
    p2same = {
        u: {"all": L.counts_of(r), "ho": L.counts_of(r, heldout=True)} for u, r in p2meta.items()
    }
    res = L.compute(
        {"p2": p2meta, "p3": meta},
        {"p2": {42: p2meta}, "p3": {42: meta}},
        {"p2": {"deeplab": p2same}, "p3": {"deeplab": rebuilt}},
        n_boot=20,
        seed=1,
    )
    res["inputs"] = {"rescore_counts_s42_p3.csv": {"sha256": "ab" * 32}}
    rows = tables.locref({"locref": res, "hardware": {"hardware": "T4 bf16"}})
    got = {(r["row"], r["metric"]): r for r in rows}
    key = ("P3 BR-Gen, 6,000, all pixels, all", "mark_all_iou")
    assert got[key]["value"] == pytest.approx(res["p3"]["all_pixels"][0]["mark_all"]["iou"])
    assert "rebuilt" in got[("P3 BR-Gen, 6,000, all pixels, all", "deeplab_mcc")]["version"]
    assert "post hoc" in got[key]["version"]
    assert got[("P3 BR-Gen, 6,000, all pixels, all", "mark_all_mcc_defined")]["value"] is False
    assert got[("P3 BR-Gen, 6,000, all pixels, all", "deeplab_mcc_defined")]["value"] is True
    assert got[("P3 BR-Gen, 6,000, all pixels, all", "ours_s42_mcc_defined")]["value"] is True
    assert L.registry.is_pending(got[("P3 BR-Gen, 6,000, all pixels, all", "trufor_iou")]["value"])
    assert ("P2 DiffSeg30k, 1,948, heldout pixels, all", "deeplab_diff_iou_estimate") in got
    pend = tables.locref({})
    assert len(pend) == 1
    assert L.registry.is_pending(pend[0]["value"])
