"""R3 core (``eviground.baselines.sida``): pins, seeded subsets, SIDA's mask rule, the authors'
metrics, the setup check and the fallback order (ANALYSIS_PLAN amendments of 25 Dec 2026)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from eviground.baselines import sida
from eviground.eval.tiled import mask_record


# ------------------------------------------------------------------------------- weights
def _pin_files(tmp_path, monkeypatch):
    data = {"a.bin": b"weights-a", "tokenizer.model": b"tok"}
    files = {}
    for name, blob in data.items():
        (tmp_path / name).write_bytes(blob)
        files[name] = (len(blob), hashlib.sha256(blob).hexdigest())
    monkeypatch.setitem(sida.WEIGHTS, "sida", {**sida.WEIGHTS["sida"], "files": files})
    return data


def test_check_weights_accepts_the_pinned_files(tmp_path, monkeypatch):
    _pin_files(tmp_path, monkeypatch)
    rec = sida.check_weights("sida", tmp_path)
    assert rec["revision"] == sida.WEIGHTS["sida"]["revision"]
    assert set(rec["files"]) == {"a.bin", "tokenizer.model"}


@pytest.mark.parametrize("change", ["missing", "size", "hash"])
def test_check_weights_refuses_a_wrong_file(tmp_path, monkeypatch, change):
    data = _pin_files(tmp_path, monkeypatch)
    if change == "missing":
        (tmp_path / "a.bin").unlink()
    elif change == "size":
        (tmp_path / "a.bin").write_bytes(data["a.bin"] + b"x")
    else:
        (tmp_path / "a.bin").write_bytes(b"WEIGHTS-A")  # same size, other bytes
    with pytest.raises(sida.SidaError):
        sida.check_weights("sida", tmp_path)


def test_the_pins_are_recorded_in_full():
    assert len(sida.CODE["commit"]) == 40
    for w in sida.WEIGHTS.values():
        assert len(w["revision"]) == 40
        assert len(w["readme_sha256"]) == 64
        assert all(len(d) == 64 and size > 0 for size, d in w["files"].values())
    assert "torch==1.13.1" in sida.ENV_PACKAGES
    assert "transformers==4.31.0" in sida.ENV_PACKAGES
    assert sida.FIXED_ANSWER == "[CLS] The image is tampered [SEG]"


# ------------------------------------------------------------------------------- subsets
def test_draw_is_seeded_reproducible_and_order_free():
    uids = [f"u{i}" for i in range(50)]
    a = sida.draw(uids, 10, "salt")
    assert a == sida.draw(list(reversed(uids)), 10, "salt")
    assert a != sida.draw(uids, 10, "other salt")
    assert len(set(a)) == 10
    with pytest.raises(sida.SidaError):
        sida.draw(uids, 51, "salt")


def test_fidelity_subset_draws_1000_500_500():
    by = {c: [f"{c}/{i}" for i in range(1200)] for c in sida.CLASSES}
    out = sida.fidelity_subset(by)
    assert {c: len(v) for c, v in out.items()} == {"tampered": 1000, "real": 500,
                                                   "full_synthetic": 500}  # fmt: skip
    assert out == sida.fidelity_subset(by)
    assert len(sida.list_sha256(sum(out.values(), []))) == 64
    with pytest.raises(sida.SidaError):
        sida.fidelity_subset({"real": by["real"], "tampered": by["tampered"]})


def test_p3b_subset_takes_1000_per_class():
    rows = [{"uid": f"sidset/validation/{c}/{i}", "label": c} for c in sida.CLASSES
            for i in range(2000)]  # fmt: skip
    out = sida.p3b_subset(rows)
    assert len(out) == 3000
    assert all(sum(u.split("/")[2] == c for u in out) == 1000 for c in sida.CLASSES)


def _brgen_rows(sources=90, drop=None):
    rows = []
    for region, suffix in (("Background", "background"), ("Stuff", "stuff")):
        for src in ("COCO", "ImageNet", "Places"):
            for i in range(sources):
                for meth in ("BrushNet", "LaMa", "MAT", "PowerPaint", "SDXL"):
                    if drop and drop == (region, src, i, meth):
                        continue
                    name = f"{i:06d}_{suffix}.png"
                    rows.append({"uid": f"BR-Gen/Forged/{meth}/{region}/{src}/{name}"})
    return rows


def test_p3_subset_keeps_the_paired_design():
    out = sida.p3_subset(_brgen_rows())
    assert len(out) == 6 * 80 * 5
    assert out == sida.p3_subset(list(reversed(_brgen_rows())))


def test_p3_subset_refuses_a_source_without_all_five_methods():
    rows = _brgen_rows(sources=80, drop=("Stuff", "COCO", 3, "MAT"))  # every source is drawn
    with pytest.raises(sida.SidaError, match="not the 5 methods"):
        sida.p3_subset(rows)


# ------------------------------------------------------------------------ SIDA's mask rule
def test_mask_prob_marks_exactly_the_positive_logits():
    logits = np.array([[-3.0, -1e-6, 0.0], [1e-6, 0.5, 9.0]])
    prob = sida.mask_prob(logits)
    assert ((prob >= 0.5) == (logits > 0)).all()


def test_scoring_through_mask_record_equals_counts_of_positive_logits():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(40, 50))
    logits[::7, ::5] = 0.0  # exactly zero: unmarked, as SIDA's logit > 0
    gt = rng.random((40, 50)) < 0.3
    rec = mask_record(sida.mask_prob(logits), gt)
    pred = logits > 0
    assert rec["tp"] == int((pred & gt).sum())
    assert rec["fp"] == int((pred & ~gt).sum())
    assert rec["fn"] == int((~pred & gt).sum())
    assert rec["tn"] == int((~pred & ~gt).sum())


def test_prediction_maps_classes_and_gates_the_secondary_mask():
    logits = np.ones((4, 4))
    real = sida.prediction([3.0, 0.0, 0.0], logits, gated=False)
    assert real["label"] == "real"
    assert real["sida_class"] == "real"
    assert real["prob_map"].min() >= 0.5  # primary: the mask on every image
    gated = sida.prediction([3.0, 0.0, 0.0], logits, gated=True)
    assert not (gated["prob_map"] >= 0.5).any()  # secondary: emptied when not tampered
    tamp = sida.prediction([0.0, 0.0, 3.0], logits, gated=True)
    assert tamp["label"] == "edited"
    assert (tamp["prob_map"] >= 0.5).all()
    assert sum(tamp["probs"].values()) == pytest.approx(1.0)
    assert set(tamp["probs"]) == {"real", "generated", "edited"}
    with pytest.raises(sida.SidaError):
        sida.prediction([1.0, 2.0], logits, gated=False)


# ------------------------------------------------------------------- the authors' metrics
def test_authors_metrics_follow_their_test_py():
    rows = [
        {"true": 0, "pred": 0}, {"true": 0, "pred": 2},
        {"true": 1, "pred": 1}, {"true": 1, "pred": 1},
        {"true": 2, "pred": 2, "intersection": 30, "union": 60},
        {"true": 2, "pred": 0, "intersection": 10, "union": 40},
        {"true": 2, "pred": 2, "intersection": 0, "union": 0},
    ]  # fmt: skip
    m = sida.authors_metrics(rows)
    assert m["images"] == 7
    assert m["tampered_images"] == 3
    assert m["accuracy"] == pytest.approx(5 / 7 * 100)
    assert m["ciou"] == pytest.approx(40 / 100)
    # gIoU: 30/60, 10/40, and 1 for the empty union
    assert m["giou"] == pytest.approx((30 / (60 + 1e-5) + 10 / (40 + 1e-5) + 1.0) / 3)
    acc = 5 / 7
    assert m["f1_authors"] == pytest.approx(2 * 0.4 * acc / (0.4 + acc))
    pc = m["per_class"]
    assert pc["real"]["accuracy"] == pytest.approx(0.5)
    assert pc["tampered"]["accuracy"] == pytest.approx(2 / 3)
    assert m["class_mean_accuracy"] == pytest.approx((0.5 + 1.0 + 2 / 3) / 3 * 100)
    mean_p = (
        pc["real"]["precision"] + pc["full_synthetic"]["precision"] + pc["tampered"]["precision"]
    ) / 3
    mean_r = (0.5 + 1.0 + 2 / 3) / 3
    assert m["auc_authors"] == pytest.approx(mean_p * mean_r)
    with pytest.raises(sida.SidaError):
        sida.authors_metrics([])


def test_setup_check_uses_the_class_mean_accuracy_and_the_ciou():
    ok = sida.setup_check({"ciou": 0.45, "class_mean_accuracy": 92.0})
    assert ok["pass"]
    assert ok["iou_difference_points"] == pytest.approx(1.2)
    low = sida.setup_check({"ciou": 0.30, "class_mean_accuracy": 93.5})
    assert not low["pass"]
    assert "cIoU" in low["reasons"][0]
    acc = sida.setup_check({"ciou": 0.438, "class_mean_accuracy": 89.0})
    assert not acc["pass"]
    assert "class-mean accuracy" in acc["reasons"][0]


# ------------------------------------------------------------------ projection, fallbacks
BASE = {"spent_cu": 2.0, "cap_cu": 15.0, "rate": 1.71, "part_b_cu": 1.5,
        "todo_subset": {"p3b": 3000, "p3": 2400}}  # fmt: skip


def test_plan_applies_no_fallback_when_the_projection_fits():
    out = sida.plan(**BASE, seconds_per_image=0.5, todo={"p3": 6000, "p2": 1948, "p3b": 6000})
    assert out["applied"] == []
    assert not out["stop"]
    assert out["part_b"]


def test_plan_applies_the_fallbacks_in_their_fixed_order():
    todo = {"p3": 6000, "p2": 1948, "p3b": 6000}
    a = sida.plan(**BASE, seconds_per_image=2.2, todo=todo)  # 18.1 CU in full, 14.9 with fallback a
    assert a["applied"] == ["p3b_subset"]
    assert a["todo"]["p3b"] == 3000
    assert not a["stop"]
    b = sida.plan(**BASE, seconds_per_image=3.0, todo=todo)  # 19.1 after a, 14.0 after b
    assert b["applied"] == ["p3b_subset", "p3_subset"]
    assert b["todo"]["p3"] == 2400
    assert b["part_b"]
    c = sida.plan(**BASE, seconds_per_image=20.0, todo=todo)
    assert c["applied"] == list(sida.FALLBACK_ORDER)
    assert not c["part_b"]
    assert c["stop"]


def test_projected_cu_is_rate_times_hours():
    assert sida.projected_cu(3.6, 1000, 2.0) == pytest.approx(2.0)
    assert sida.projected_cu(-1, 10, 2.0) == 0.0


def test_classify_members_follows_sidas_layout_rule():
    names = ["test/", "test/real/a.jpg", "test/real/b.png", "test/full_synthetic/c.png",
             "test/tampered/d.png", "test/tampered/e.png", "test/masks/d_mask.png",
             "test/readme.txt"]  # fmt: skip
    c = sida.classify_members(names)
    assert c["by_class"] == {
        "real": ["test/real/a.jpg"],
        "full_synthetic": ["test/full_synthetic/c.png"],
        "tampered": ["test/tampered/d.png"],
    }
    assert c["mask_of"] == {"test/tampered/d.png": "test/masks/d_mask.png"}
    assert c["tampered_without_mask"] == ["test/tampered/e.png"]
    assert set(c["other"]) == {"test/real/b.png", "test/readme.txt"}


def test_p3_subset_refuses_a_non_canonical_method_name():
    rows = _brgen_rows(sources=80)
    rows = [{"uid": r["uid"].replace("/MAT/", "/MATX/")} if "/Stuff/COCO/000003" in r["uid"] else r
            for r in rows]  # fmt: skip
    with pytest.raises(sida.SidaError, match="not the 5 methods"):
        sida.p3_subset(rows)


def test_p3b_subset_accepts_the_p3b_labels_exactly_as_stored():
    # the P3b tars store our labels (real / generated / edited); the draw must be the same as for
    # SIDA's class names, since the salt keeps SIDA's names (bug found in notebook 35, 25 Dec 2026)
    ours = {"real": "real", "full_synthetic": "generated", "tampered": "edited"}
    stored = [{"uid": f"sidset/validation/{c}/{i}", "label": ours[c]} for c in sida.CLASSES
              for i in range(2000)]  # fmt: skip
    sidas = [{"uid": r["uid"], "label": r["uid"].split("/")[2]} for r in stored]
    out = sida.p3b_subset(stored)
    assert len(out) == 3000
    assert out == sida.p3b_subset(sidas)
    assert all(sum(u.split("/")[2] == c for u in out) == 1000 for c in sida.CLASSES)
