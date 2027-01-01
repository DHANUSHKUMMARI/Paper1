"""Stage 3b (RADAR and Mesorch on the OpenSDID partial fakes, plan of 31 Dec 2026): the adapters
against the official paths on fake repositories, the weights_only rule, the checks fixed before
scoring and the outcomes."""

from __future__ import annotations

import copy
import pickle
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from eviground.baselines import fake3b, stage3b
from eviground.eval.tiled import Item
from reporting import stage3b_outcomes as out3b

SIZE = 112


@pytest.fixture
def pins():
    saved = copy.deepcopy(stage3b.PINS)
    yield
    stage3b.PINS.clear()
    stage3b.PINS.update(saved)


def _jpeg(tmp_path, h=60, w=90, name="img.jpg"):
    a = np.full((h, w, 3), 25, np.uint8)
    a[10:40, 20:60] = 230
    p = tmp_path / name
    Image.fromarray(a).save(p, quality=90)
    with Image.open(p) as im:
        return p, np.asarray(im.convert("RGB"))


def test_radar_official_path_equals_ours_and_polarity(tmp_path, pins):
    root, ckpt, commit = fake3b.radar(tmp_path)
    assert stage3b.clone("unused", commit, root) == root
    path, arr = _jpeg(tmp_path)
    with stage3b.pinned():
        m = stage3b.radar_build(root, ckpt, "cpu")
        ours = stage3b.radar_predictor(m, "cpu", SIZE)(arr)
        official = stage3b.radar_official(root, ckpt, path, SIZE)
    assert ours.shape == arr.shape[:2]
    fid = stage3b.fidelity(official, ours)
    assert fid["pass"] and fid["within_1e-5"], fid
    assert not (tmp_path / "img_pred.png").exists()  # the script's heat map is kept, not drawn
    with Image.open(root / stage3b.PINS["radar"]["example"]) as im:
        example = np.asarray(im.convert("RGB"))
    with stage3b.pinned():
        p = stage3b.radar_predictor(stage3b.radar_build(root, ckpt, "cpu"), "cpu", SIZE)(example)
    assert stage3b.polarity(p)["high_means_edited"]
    # a flipped map fails; it is never flipped back
    assert not stage3b.polarity(1.0 - p)["high_means_edited"]


class Odd:  # a type weights_only=True refuses
    pass


def test_pinned_forces_weights_only_on_the_scripts_own_calls(tmp_path):
    bad = tmp_path / "bad.pth"
    torch.save({"w": torch.zeros(1), "odd": Odd()}, bad)
    with stage3b.pinned(), pytest.raises(pickle.UnpicklingError, match="refused"):
        torch.load(bad, weights_only=False)  # as the official scripts call it
    good = tmp_path / "good.pth"
    torch.save({"model": {"w": torch.ones(2)}}, good)
    with stage3b.pinned():
        assert torch.load(good, weights_only=False)["model"]["w"].sum() == 2
    assert torch.load is not None and torch.load.__module__.startswith("torch")  # restored


def test_pinned_restores_everything_when_the_depth_import_fails(tmp_path, monkeypatch):
    load, hub = torch.load, torch.hub.load
    monkeypatch.setitem(sys.modules, "transformers", None)  # the import raises
    with pytest.raises(ImportError), stage3b.pinned(depth_dir=tmp_path):
        pass
    assert torch.load is load
    assert torch.hub.load is hub


def test_pinned_can_be_nested(tmp_path):
    good = tmp_path / "good.pth"
    torch.save({"model": {"w": torch.ones(2)}}, good)
    load = torch.load
    with stage3b.pinned():
        with stage3b.pinned():
            assert torch.load(good, weights_only=False)["model"]["w"].sum() == 2
        assert torch.load(good, weights_only=False)["model"]["w"].sum() == 2  # outer still works
    assert torch.load is load


def test_mesorch_build_paths_and_missing_weights(tmp_path, pins):
    root, ckpt, _, transform = fake3b.mesorch(tmp_path)
    model, keys = stage3b.mesorch_build(root, ckpt, "cpu", 512)
    assert keys == {"missing": [], "unexpected": []}
    path, arr = _jpeg(tmp_path)
    ours = stage3b.mesorch_predictor(model, transform, "cpu")(arr)
    assert ours.shape == arr.shape[:2]
    # the official steps are written out separately and compared at 512 x 512, before the resize
    official = stage3b.mesorch_official(model, transform, "cpu", path)
    ours_512 = stage3b.mesorch_predictor(model, transform, "cpu", raw=True)(arr)
    assert official.shape == ours_512.shape == (512, 512)
    assert stage3b.fidelity(official, ours_512)["within_1e-5"]
    state = torch.load(ckpt, weights_only=False)
    state["model"].pop("head.bias")
    torch.save(state, ckpt)
    with pytest.raises(stage3b.Stage3bError, match="missing"):
        stage3b.mesorch_build(root, ckpt, "cpu", 512)


def test_fidelity_rule():
    a = np.full((100, 100), 0.2)
    b = a.copy()
    b[0, 0] += 5e-4
    assert stage3b.fidelity(a, b)["pass"] and not stage3b.fidelity(a, b)["within_1e-5"]
    b[0, 0] = a[0, 0] + 2e-3
    assert not stage3b.fidelity(a, b)["pass"]  # largest difference above 1e-3
    c = np.full((100, 100), 0.4996)
    d = c.copy()
    d[0, 0] = 0.5004  # one label flip in 10,000: 99.99% equal, passes
    assert stage3b.fidelity(c, d)["pass"]
    d[0, 1] = 0.5004  # two flips: fails
    assert not stage3b.fidelity(c, d)["pass"]
    assert not stage3b.fidelity(a, a[:, :50])["pass"]


def _items(n=6):
    rng = np.random.default_rng(0)
    items = []
    for i in range(n):
        img = rng.integers(0, 60, (40, 50, 3), dtype=np.uint8)
        mask = np.zeros((40, 50), bool)
        mask[5:20, 10:30] = True
        img[mask] = 200
        items.append(Item(f"u{i}", img, mask, None, {}))
    return items


def test_score_items_and_upper_bound():
    def predict(img):  # bright pixels score 0.7, others 0.3, with a little noise
        return np.where(img[..., 0] > 128, 0.7, 0.3) + (img[..., 1] % 7) * 1e-3

    recs = stage3b.score_items(predict, _items())
    assert len(recs) == 6 and all(len(r["hist_pos"]) == 1000 for r in recs)
    assert all(r["counts"]["fn"] == 0 and r["counts"]["fp"] == 0 for r in recs)
    ub = stage3b.upper_bound(recs)
    assert ub["label"].startswith("upper bound") and ub["pooled_mcc"] == pytest.approx(1.0)
    assert ub["pooled_mcc_at_0.5_from_histograms"] == pytest.approx(1.0)

    # every score below 0.5: nothing marked at 0.5, but a lower threshold separates
    def shifted(img):
        return predict(img) - 0.25

    recs2 = stage3b.score_items(shifted, _items())
    assert sum(r["counts"]["tp"] for r in recs2) == 0
    ub2 = stage3b.upper_bound(recs2)
    assert ub2["pooled_mcc"] == pytest.approx(1.0) and ub2["threshold"] < 0.5
    assert ub2["pooled_mcc_at_0.5_from_histograms"] == 0.0


def test_fix_hashes(tmp_path):
    saved = tmp_path / "hashes.json"
    got = {"a.pth": {"file": "a.pth", "bytes": 3, "sha256": "x"}}
    assert stage3b.fix_hashes(got, saved)["recorded_now"]
    assert not stage3b.fix_hashes(got, saved)["recorded_now"]
    with pytest.raises(stage3b.Stage3bError, match="differ"):
        stage3b.fix_hashes({"a.pth": {**got["a.pth"], "sha256": "y"}}, saved)
    with pytest.raises(stage3b.Stage3bError, match="differ"):
        stage3b.fix_hashes({}, saved)


def _rec(uid, gen, tp, fp, fn, tn):
    return {
        "uid": uid,
        "cluster": uid,
        "generator": gen,
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def test_outcomes_paired_verdicts_and_editors():
    ours = [_rec(f"{g}{i}", g, 80, 5, 10, 900) for g in ("sd15", "flux") for i in range(20)]
    same = out3b.paired(ours, ours, n_boot=200)
    assert same["pooled_mcc"]["difference"]["estimate"] == 0.0 and same["images"] == 40
    assert set(same) >= {"pooled_mcc", "per_image_mcc", "pooled_iou", "per_image_iou", "verdict"}
    better = [_rec(r["uid"], r["generator"], 89, 1, 1, 904) for r in ours]
    worse = [_rec(r["uid"], r["generator"], 40, 40, 50, 865) for r in ours]
    assert out3b.paired(ours, better, n_boot=200)["verdict"].startswith("beats us")
    assert out3b.paired(ours, worse, n_boot=200)["verdict"].startswith("our lead")
    mixed = [
        _rec(
            r["uid"],
            r["generator"],
            *((89, 1, 1, 904) if r["generator"] == "flux" else (40, 40, 50, 865)),
        )
        for r in ours
    ]
    by = out3b.per_editor(ours, mixed, n_boot=200)
    assert set(by) == {"flux", "sd15"} and out3b.editors_above_us(by) == ["flux"]
    s = out3b.system(ours)
    assert s["images"] == 40 and s["mark_every_pixel"]["pooled_mcc"] == 0.0
    assert s["pooled_iou"] == pytest.approx(80 / 95)
    assert out3b.verdict({"estimate": -0.01, "lo": -0.03, "hi": 0.01}).startswith(
        "higher point estimate"
    )
    assert out3b.verdict({"estimate": 0.01, "lo": -0.01, "hi": 0.03}).startswith("ours higher")


def test_per_editor_reports_an_editor_the_other_system_never_scored():
    ours = [_rec(f"{g}{i}", g, 80, 5, 10, 900) for g in ("sd15", "flux") for i in range(20)]
    stopped = [_rec(r["uid"], "flux", 89, 1, 1, 904) for r in ours if r["generator"] == "flux"]
    by = out3b.per_editor(ours, stopped, n_boot=200)
    assert by["sd15"] == {"images": 0, "status": "no image of this editor scored by both"}
    assert by["flux"]["images"] == 20
    assert out3b.editors_above_us(by) == ["flux"]


def test_amended_gate_sets_aside_only_the_polarity_problem():
    # notebook 46c's numbers: no pixel at 0.5 anywhere, the mean still higher inside the box
    pol = {
        "mean_inside": 3.67e-7,
        "mean_outside": 4.31e-8,
        "share_marked_inside": 0.0,
        "share_marked_outside": 0.0,
        "high_means_edited": False,
    }
    fail = {
        "pass": False,
        "polarity": pol,
        "problems": ["RADAR polarity: high scores do not mark ..."],
    }
    g = stage3b.amended_gate(fail)
    assert g["pass"]
    assert g["problems"] == []
    assert g["original_pass"] is False
    assert g["original_problems"] == fail["problems"]
    assert g["rule"].startswith("1 Jan 2027")
    flipped = {**fail, "polarity": {**pol, "mean_inside": 1e-8}}
    assert stage3b.amended_gate(flipped)["problems"] == [
        "RADAR direction: the mean score inside the box is not above the mean outside"
    ]
    other = {**fail, "problems": [*fail["problems"], "fidelity: radar 4 of 5 pass (tell Claude)"]}
    assert stage3b.amended_gate(other)["problems"] == ["fidelity: radar 4 of 5 pass (tell Claude)"]
    assert not stage3b.amended_gate({**fail, "polarity": None})["pass"]
    gate = {"fidelity": {"radar": [{"uid": "b"}, {"uid": "a"}], "mesorch": [{"uid": "a"}]}}
    assert stage3b.seen_uids(gate) == ["a", "b"]


def test_radar_outcomes_never_claim_a_lead_and_count_empty_images():
    ours = [_rec(f"{g}{i}", g, 80, 5, 10, 900) for g in ("sd15", "flux") for i in range(20)]
    worse = [_rec(r["uid"], r["generator"], 0, 0, 90, 905) for r in ours]
    assert out3b.paired(ours, worse, n_boot=200)["verdict"].startswith("our lead")
    no_lead = out3b.paired(ours, worse, n_boot=200, lead_allowed=False)["verdict"]
    assert no_lead.startswith("lower than ours")
    assert "no lead claimed" in no_lead
    better = [_rec(r["uid"], r["generator"], 89, 1, 1, 904) for r in ours]
    assert out3b.paired(ours, better, n_boot=200, lead_allowed=False)["verdict"].startswith(
        "beats us"
    )
    by = out3b.per_editor(ours, worse, n_boot=200, lead_allowed=False)
    assert all(r["verdict"].startswith("lower than ours") for r in by.values())
    assert out3b.system(worse)["images_no_pixel_at_0.5"] == 40
    assert out3b.system(ours)["images_no_pixel_at_0.5"] == 0
    kept = out3b.without(ours, ["sd150", "flux3"])
    assert len(kept) == 38
    assert {"sd150", "flux3"}.isdisjoint(r["uid"] for r in kept)
