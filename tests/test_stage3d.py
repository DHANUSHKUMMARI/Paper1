"""eviground.eval.stage3d: the OpenSDID scoring helpers (Stage 3d) and the downscaled run (3a)."""

import hashlib

import numpy as np
import pytest
from PIL import Image

from eviground.data import opensdid
from eviground.eval import stage3d as S


def _files(tmp_path):
    img = np.zeros((20, 30, 3), np.uint8)
    mask = np.zeros((20, 30), np.uint8)
    mask[2:6, 2:10] = 200
    mask[10, 10] = 100  # a soft-edge value below the threshold
    ip, mp = tmp_path / "a.png", tmp_path / "a_mask.png"
    Image.fromarray(img).save(ip)
    Image.fromarray(mask, "L").save(mp)
    key = "partial/sd15/fake/001.png"
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    items = [{"key": key, "generator": "sd15", "cell": opensdid.PARTIAL_FAKE, "cluster": "001",
              "image_sha256": sha(ip), "mask_sha256": sha(mp)}]  # fmt: skip
    frozen = {"items": items, "list_sha256": opensdid.list_sha256(items)}
    return [{"uid": key, "path": str(ip), "mask_path": str(mp)}], frozen


def test_check_staged_and_item(tmp_path):
    rows, frozen = _files(tmp_path)
    out = S.check_staged(rows, frozen)
    assert out[0]["label"] == "edited"
    assert out[0]["cluster"] == "001"
    item = S.opensdid_item(out[0])
    assert item.mask.sum() == 4 * 8  # > 127 only: the soft pixel (100) is not edited
    assert item.meta["generator"] == "sd15"


def test_check_staged_refuses_changes(tmp_path):
    rows, frozen = _files(tmp_path)
    bad = {**frozen, "list_sha256": "0" * 64}
    with pytest.raises(ValueError, match="its own list_sha256"):
        S.check_staged(rows, bad)
    Image.fromarray(np.ones((20, 30, 3), np.uint8)).save(rows[0]["path"])
    with pytest.raises(ValueError, match="image differs"):
        S.check_staged(rows, frozen)
    with pytest.raises(ValueError, match="not staged"):
        S.check_staged([], frozen)


def test_downscaled_keeps_size_and_records_scale():
    seen = {}

    def predict(img):
        seen["shape"] = img.shape
        return {"probs": {"real": 0.5, "generated": 0.0, "edited": 0.5}, "label": "edited",
                "prob_map": np.ones(img.shape[:2], np.float32)}  # fmt: skip

    run = S.downscaled(predict, max_pixels=100)
    out = run(np.zeros((40, 60, 3), np.uint8))
    assert seen["shape"][0] * seen["shape"][1] <= 100
    assert out["prob_map"].shape == (40, 60)
    assert 0 < out["scale"] < 1
    assert run(np.zeros((5, 5, 3), np.uint8))["scale"] == 1.0


def test_true_regions_matches_notebook_37_rules():
    mask = np.zeros((100, 100), bool)
    mask[10:30, 10:30] = True  # 400 px: kept
    mask[60:80, 60:70] = True  # 200 px: kept
    mask[95, 95] = True  # 1 px < 0.1% of 10,000: small
    regions = [{"id": "E1", "bbox": [10, 10, 20, 20]}, {"id": "E2", "bbox": [50, 50, 40, 40]},
               {"id": "E3", "bbox": [-10, -10, 5, 5]}]  # fmt: skip
    t = S.true_regions(mask, regions)
    assert t["sizes"] == [400, 200]
    assert t["small"] == 1
    assert t["shares"]["E1"] == 1.0
    assert t["inside"]["E1"] == [1.0, 0.0]
    assert t["inside"]["E2"] == [0.0, 200 / 1600]
    assert t["shares"]["E2"] == 200 / 1600
    assert t["shares"]["E3"] == 0.0
    assert t["inside"]["E3"] == [0.0, 0.0]
