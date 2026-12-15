"""Upstream baselines (T1-b, T1-c): commit pin, weight hashes, isolated import, the NPR / AIDE /
TruFor adapters on tiny fake upstream repositories, and the whole-image passes."""

import argparse
import pickle
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import torch

from eviground.baselines import aide, fake, npr, trufor, upstream, wholeimage
from eviground.eval import cp4, phasec, runner
from eviground.eval.tiled import Item


def _fake(monkeypatch, tmp_path, name):
    monkeypatch.setitem(upstream.PINS, name, upstream.PINS[name])  # restored after the test
    root, weights, commit = getattr(fake, name)(tmp_path)
    fake.pin(name, commit, weights)
    return root, weights, commit


@pytest.fixture
def npr_repo(tmp_path, monkeypatch):
    root, weights, _ = _fake(monkeypatch, tmp_path, "npr")
    return root, weights


def test_no_upstream_import_at_module_import():
    code = (
        "import sys; import eviground.baselines.npr, eviground.baselines.aide, "
        "eviground.baselines.trufor, eviground.baselines.fidelity; "
        "bad = [m for m in ('networks', 'models', 'data', 'lib', 'open_clip', 'clip') "
        "if m in sys.modules]; assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_commit_pin_enforced(npr_repo, monkeypatch):
    root, _ = npr_repo
    assert upstream.check_commit("npr", root) == upstream.PINS["npr"]["commit"]
    monkeypatch.setitem(upstream.PINS, "npr", {**upstream.PINS["npr"], "commit": "0" * 40})
    with pytest.raises(upstream.UpstreamError, match="pinned"):
        upstream.check_commit("npr", root)


def test_not_a_checkout(tmp_path):
    with pytest.raises(upstream.UpstreamError, match="not a git checkout"):
        upstream.head(tmp_path)


def test_weights_hash_and_size_refused(npr_repo, tmp_path):
    _, w = npr_repo
    assert upstream.check_weights("npr", w)["sha256"] == upstream.PINS["npr"]["weights"]["sha256"]
    bad = tmp_path / "bad.pth"
    data = bytearray(w.read_bytes())
    data[-1] ^= 1
    bad.write_bytes(bytes(data))
    with pytest.raises(upstream.UpstreamError, match="SHA-256"):
        upstream.check_weights("npr", bad)
    bad.write_bytes(bytes(data[:-1]))
    with pytest.raises(upstream.UpstreamError, match="B, recorded"):
        upstream.check_weights("npr", bad)
    with pytest.raises(upstream.UpstreamError, match="not found"):
        upstream.check_weights("npr", tmp_path / "missing.pth")


def test_real_pins_match_compute_plan():
    plan = open("docs/COMPUTE_PLAN.md").read()
    for pin in upstream.PINS.values():
        assert pin["weights"]["sha256"] in plan
        assert len(pin["commit"]) == 40


class _Unsafe:
    pass


def test_load_checkpoint_allows_args_and_refuses_other_types(tmp_path):
    ok = tmp_path / "ok.pth"
    torch.save({"model": {"w": torch.ones(1)}, "args": argparse.Namespace(lr=1.0)}, ok)
    assert upstream.load_checkpoint(ok)["args"].lr == pytest.approx(1.0)
    bad = tmp_path / "bad.pth"
    torch.save({"model": {}, "x": _Unsafe()}, bad)
    with pytest.raises(pickle.UnpicklingError):
        upstream.load_checkpoint(bad)


def _as_numpy1_pickle(src, dst):
    """Rewrite a checkpoint so its pickle names numpy 1's ``numpy.core`` path (TruFor's weights)."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zout:
        for name in zin.namelist():
            data = zin.read(name)
            if name.endswith("data.pkl"):
                data = data.replace(b"numpy._core.multiarray", b"numpy.core.multiarray")
            zout.writestr(name, data)


def test_load_checkpoint_accepts_numpy1_scalar_name(tmp_path):
    src, old = tmp_path / "new.pth", tmp_path / "old.pth"
    torch.save({"state_dict": {"w": torch.ones(1)}, "best": np.float64(0.5)}, src)
    _as_numpy1_pickle(src, old)
    assert upstream.load_checkpoint(old)["best"] == pytest.approx(0.5)
    bad, bad_old = tmp_path / "bad.pth", tmp_path / "bad_old.pth"
    torch.save({"best": np.float64(0.5), "x": _Unsafe()}, bad)
    _as_numpy1_pickle(bad, bad_old)
    with pytest.raises(pickle.UnpicklingError, match="_Unsafe"):
        upstream.load_checkpoint(bad_old)


def test_isolated_import_purges_clashing_modules(tmp_path):
    for tag in ("a", "b"):
        fake._repo(tmp_path / tag, {"data/__init__.py": f"WHO = '{tag}'\n"})
    for tag in ("a", "b"):
        with upstream.isolated(tmp_path / tag, ("data",)):
            import data  # noqa: PLC0415

            assert data.WHO == tag
        assert "data" not in sys.modules
        assert str(tmp_path / tag) not in sys.path


def test_npr_build_and_predict(npr_repo):
    root, w = npr_repo
    model = npr.build(root, w, "cpu")
    out = npr.predictor(model, "cpu")(np.zeros((100, 150, 3), np.uint8))
    assert out["label"] in ("real", "generated")
    assert out["probs"]["real"] + out["probs"]["generated"] == pytest.approx(1.0)
    assert out["probs"]["edited"] == 0.0


def test_npr_strict_load_fails_on_wrong_keys(npr_repo, tmp_path):
    root, _ = npr_repo
    w = tmp_path / "other.pth"
    torch.save({"model": {"x": torch.zeros(1)}}, w)
    fake.pin("npr", upstream.PINS["npr"]["commit"], w)
    with pytest.raises(RuntimeError, match="state_dict"):
        npr.build(root, w, "cpu")


def test_npr_preprocess_translate_duplicate_and_crop():
    small = np.arange(100 * 150 * 3, dtype=np.uint8).reshape(100, 150, 3)
    from PIL import Image  # noqa: PLC0415

    tiled = npr.translate_duplicate(Image.fromarray(small))
    assert tiled.size == (300, 300)
    assert np.array_equal(np.asarray(tiled)[100:200, 150:300], small)
    big = Image.fromarray(np.zeros((300, 400, 3), np.uint8))
    assert npr.translate_duplicate(big) is big
    assert npr.preprocess(small).shape == (3, 224, 224)


def test_aide_build_and_predict(tmp_path, monkeypatch):
    root, w, _ = _fake(monkeypatch, tmp_path, "aide")
    model, dct = aide.build(root, w, "cpu")
    x = aide.preprocess(np.zeros((64, 80, 3), np.uint8), dct)
    assert x.shape == (5, 3, 256, 256)
    out = aide.predictor(model, dct, "cpu")(np.full((64, 80, 3), 200, np.uint8))
    assert out["probs"]["generated"] + out["probs"]["real"] == pytest.approx(1.0)
    assert out["label"] == "generated"
    assert aide.predictor(model, dct, "cpu")(np.zeros((64, 80, 3), np.uint8))["label"] == "real"
    assert "models" not in sys.modules
    assert "data" not in sys.modules


def test_trufor_build_and_predict(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "enabled", torch.backends.cudnn.enabled)
    root, archive, commit = _fake(monkeypatch, tmp_path, "trufor")
    assert upstream.check_weights("trufor", archive)["bytes"] == archive.stat().st_size
    got = upstream.extract_member("trufor", archive, tmp_path / "x")
    assert got.name == "trufor.pth.tar"
    model = trufor.build(root, got, "cpu")
    img = np.zeros((40, 50, 3), np.uint8)
    img[:20] = 255
    with pytest.raises(ModuleNotFoundError, match="lib"):  # forward imports at call time
        model(trufor.preprocess(img), save_np=False)
    out = trufor.predictor(model, "cpu")(img)
    assert not [m for m in sys.modules if m.split(".")[0] == "lib"]  # still isolated afterwards
    assert out["prob_map"].shape == (40, 50)
    assert out["prob_map"][:20].min() > 0.5 > out["prob_map"][20:].max()
    assert out["probs"]["generated"] == 0.0
    assert out["label"] in ("real", "edited")
    prov = upstream.provenance("trufor", root, {"sha256": "x"})
    assert prov["commit"] == commit
    assert "non-profit" in prov["licence"]


def _det(p):
    return lambda image: wholeimage.detection_result(p(image))


def test_p1_pass_feeds_p1_table():
    items = [
        Item(
            f"{g}-{lab}-{i}",
            np.full((8, 8, 3), 255 if lab == "generated" else 0, np.uint8),
            meta={"generator": g, "label": lab},
        )
        for g in ("adm", "glide")
        for lab in ("real", "generated")
        for i in range(3)
    ]
    recs, stats = wholeimage.p1_pass(_det(lambda im: im.mean() / 255), items, "npr", "harmonized")
    assert stats["images"] == 12
    assert stats["tiles"] is None
    assert all(r["tiles"] is None and r["head"] == "npr" for r in recs)
    table = cp4.p1_table(recs)["npr"]["harmonized"]
    assert table["mean_acc"] == 1.0
    assert set(table["per_generator"]) == {"adm", "glide"}


def _loc(image):
    m = (image[..., 0] > 0).astype(np.float32)
    return wholeimage.localization_result(float(m.mean() > 0), m)


def test_diagnosis_and_score_passes_feed_summaries():
    img = np.zeros((16, 16, 3), np.uint8)
    img[:8] = 255
    mask = np.zeros((16, 16), bool)
    mask[:8] = True
    items = [
        Item("e1", img, mask=mask, meta={"source": "diffseg", "base_type": "real"}),
        Item("r1", np.zeros((16, 16, 3), np.uint8), meta={"label": "real", "source": "coco"}),
        Item("g1", img, meta={"label": "generated"}),  # neither edited nor real: skipped
    ]
    diag = wholeimage.diagnosis_pass(_loc, items)
    assert diag["stats"]["images"] == 2
    p2 = runner.p2_summary(diag["edited"], "model")
    assert p2["all"]["images"] == 1
    assert p2["all"]["image_acc_edited"] == pytest.approx(1.0)
    assert diag["real"][0]["heads"]["model"]["marked_share"] == 0.0
    recs, _ = wholeimage.score(
        _loc,
        [
            Item("t1", img, mask=mask, meta={"label": "tampered"}),
            Item("r2", np.zeros((16, 16, 3), np.uint8), meta={"label": "real"}),
        ],
        "trufor",
    )
    p3b = phasec.p3b_summary(recs)
    assert p3b["acc"] == pytest.approx(1.0)
    assert p3b["images"] == 2
    no_map = [Item("t2", img, mask=mask)]
    det_only = _det(lambda im: 0.9)
    with pytest.raises(ValueError, match="no map"):
        wholeimage.score(det_only, no_map, "npr")
    wrong = [Item("t3", img, mask=mask)]

    def small_map(im):
        return wholeimage.localization_result(0.9, np.zeros((2, 2)))

    with pytest.raises(ValueError, match="map"):
        wholeimage.score(small_map, wrong, "trufor")


def test_trufor_p2_count_rows_pool_exactly_to_the_p2_summary(tmp_path):
    """The 24b P2 rerun (Tranche 1 addendum, 15 Dec 2026) writes TruFor's per-image counts with
    ``rescore.p2_rows``: integers equal to each image's mask record, and, read back from the CSV,
    they give the block's pooled IoU and F1 exactly."""
    import csv

    from eviground.eval import rescore

    rng = np.random.default_rng(1)
    items = []
    for i in range(4):
        img = rng.integers(0, 256, (12, 20, 3), dtype=np.uint8)
        mask = np.zeros((12, 20), bool)
        mask[2 : 6 + i, 3:11] = True
        items.append(Item(f"e{i}", img, mask=mask, meta={"base_type": "real" if i % 2 else "ai"}))
    diag = wholeimage.diagnosis_pass(_loc, items)
    rows = rescore.p2_rows(diag["edited"], "model")
    ref = runner.p2_summary(diag["edited"], "model")["all"]
    for row, rec in zip(rows, diag["edited"], strict=True):
        assert all(
            type(row[k]) is int and row[k] == rec["heads"]["model"][k] for k in rescore.COUNTS
        )
    path = tmp_path / "t1c_p2_trufor_counts.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(path, newline="") as fh:
        back = list(csv.DictReader(fh))
    got = rescore.ratios(rescore.pooled_counts(back))
    assert len(back) == ref["images"] == 4
    assert all(got[k] == ref[k] for k in rescore.RATIOS)
    assert 0 < got["iou_edited"] < 1  # a non-degenerate case: TP, FP and FN all present
