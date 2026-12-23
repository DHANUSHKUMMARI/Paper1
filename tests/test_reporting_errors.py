"""Error breakdown (reporting/errors.py) on small synthetic rows; no inference."""

import pytest

from eviground.eval import phasec
from reporting import errors, registry, tables

BOOT = {"n_boot": 200}


def _p2(i, base, tp, fp, fn, gt_share=0.2):
    pixels = 1000
    return {
        "uid": f"p2/{i}",
        "base_type": base,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": 0,
        "pixels": pixels,
        "gt_pixels": int(gt_share * pixels),
    }


def _p3(i, method, region, tp, fp, fn):
    return {
        "uid": f"p3/{i}",
        "method": method,
        "region": region,
        "cluster": f"s{i // 2}",
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": 0,
    }


def test_rates_definitions():
    r = errors._rates([{"tp": 60, "fp": 30, "fn": 40}])
    assert r["iou"] == pytest.approx(60 / 130)
    assert r["missed"] == pytest.approx(0.4)  # FN / edited pixels
    assert r["false_marks"] == pytest.approx(0.3)  # FP / edited pixels


def test_share_bins_are_the_p3_bins():
    names = [errors._share_bin(_p2(0, "ai", 1, 0, 0, s)) for s in (0.005, 0.03, 0.1, 0.2, 0.5)]
    assert names == list(phasec.BIN_NAMES)


def test_p2_subsets_and_paired_sign():
    ours = [_p2(i, "ai" if i % 2 else "real", 80, 10, 20) for i in range(20)]
    dl = [{**r, "tp": 50, "fn": 50} for r in ours]
    out = errors._compare("p2", ours, dl, **BOOT)
    names = [s["subset"] for s in out]
    assert names[:3] == ["all", "base type ai", "base type real"]
    assert "edited share 15-40%" in names
    assert out[0]["n"] == 20
    assert out[0]["diff_iou"]["estimate"] > 0  # ours better in this fake


def test_p3_subsets_use_clusters():
    ours = [
        _p3(i, ("SDXL", "LaMa")[i % 2], ("Stuff", "Background")[i % 3 == 0], 50, 5, 30)
        for i in range(24)
    ]
    out = errors._compare("p3", ours, [dict(r) for r in ours], **BOOT)
    names = [s["subset"] for s in out]
    assert names[:2] == ["all", "unseen methods"]
    assert out[1]["n"] == 12  # LaMa only (SDXL is the seen editor)
    assert {"method LaMa", "method SDXL", "region Background", "region Stuff"} <= set(names)
    assert out[0]["diff_iou"]["estimate"] == pytest.approx(0.0)


def test_compare_pending_on_different_images():
    ours = [_p2(i, "ai", 5, 1, 1) for i in range(4)]
    assert registry.is_pending(errors._compare("p2", ours, ours[:3], **BOOT))


def test_auc_parts_only_where_both_store():
    o = {"all": {"auc_pixel": 0.8}, "by_method": {"LaMa": {"auc_pixel": 0.6}, "MAT": {}}}
    d = {"all": {"auc_pixel": 0.7}, "by_method": {"LaMa": {"auc_pixel": 0.5}}}
    assert errors._auc_parts(o, d) == [("all", 0.8, 0.7), ("by_method LaMa", 0.6, 0.5)]


def test_run_pending_without_inputs(tmp_path):
    out = errors.run(tmp_path, {}, tmp_path / "checkpoints", expected=None, **BOOT)
    assert registry.is_pending(out["p2"])
    assert registry.is_pending(out["p3"])
    assert out["auc"] == []


def _result():
    ours = [_p2(i, "ai" if i % 2 else "real", 80, 10, 20) for i in range(10)]
    sub = errors._compare("p2", ours, [dict(r) for r in ours], **BOOT)
    return {
        "inputs": {
            "rescore_counts_s42_p2.csv": {"sha256": "a" * 64},
            "r2_counts_deeplab_p2.csv": {"sha256": "b" * 64},
        },
        "ours_csv": {"p2": "rescore_counts_s42_p2.csv"},
        "hardware": {"ours": "L4 bf16", "deeplab": "NVIDIA L4 bfloat16"},
        "p2": sub,
        "p3": registry.pending("r2_p3_deeplab_images.jsonl"),
        "auc": [
            {
                "set": "P2",
                "part": "all",
                "ours": 0.83,
                "deeplab": 0.87,
                "ours_file": "block_s42_p2.json",
                "ours_sha256": "c" * 64,
                "deeplab_file": "block_r2_deeplab_p2.json",
                "deeplab_sha256": "d" * 64,
            }
        ],
    }


def test_table_rows_sources_and_pending():
    rows = tables.errors({"errors": _result()})
    filled = [r for r in rows if not registry.is_pending(r["value"])]
    assert all(r["sha256"] for r in filled)
    by = {(r["row"], r["metric"]): r for r in filled}
    assert by[("P2 all", "ours_iou")]["sha256"] == "a" * 64
    assert by[("P2 all", "deeplab_iou")]["sha256"] == "b" * 64
    assert by[("P2 pixel AUC all", "deeplab_auc_pixel")]["value"] == 0.87
    assert by[("P2 pixel AUC all", "ours_auc_pixel")]["hardware"] == "L4 bf16"
    assert len(tables.pending_rows(rows)) == 1  # P3, one row


def test_table_not_run_and_caption():
    rows = tables.errors({})
    assert len(rows) == 1
    assert registry.is_pending(rows[0]["value"])
    assert "no new inference" in tables.errors_caption(None)


def test_caption_names_pending_parts():
    cap = tables.errors_caption(_result())
    assert cap.endswith("P3, all 6,000 BR-Gen images: PENDING (missing).")
    assert "PENDING" not in tables.errors_caption({**_result(), "p3": []})
    assert tables.ERR_NOT_RUN in tables.errors_caption(None)
