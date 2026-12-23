"""R2: DeepLab v3+ trained by us (ANALYSIS_PLAN amendment of 23 Dec 2026). CPU, random encoder,
no downloads."""

from __future__ import annotations

import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

from PIL import Image  # noqa: E402

from eviground.baselines import deeplab as dl  # noqa: E402


class _Reader:
    """A stand-in for ShardReader: PNG bytes and boolean masks by row."""

    def __init__(self, images, masks):
        self.images, self.masks = images, masks

    def read(self, e, which="img"):
        buf = io.BytesIO()
        Image.fromarray(self.images[e["uid"]]).save(buf, format="PNG")
        return buf.getvalue()

    def mask(self, e):
        return self.masks[e["uid"]]


def _world():
    rng = np.random.default_rng(0)
    rows, images, masks = [], {}, {}
    for i, (src, split, h, w) in enumerate(
        [
            ("diffseg30k", "train", 600, 700),
            ("coco", "train", 300, 400),
            ("genimage", "train", 64, 64),
            ("diffseg30k", "val", 64, 64),
            ("sidset", "train", 64, 64),
        ]
    ):
        uid = f"{src}/{split}/{i}"
        rows.append({"uid": uid, "source": src, "split": split})
        images[uid] = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        m = np.zeros((h, w), bool)
        if src == "diffseg30k":
            m[h // 4 : h // 2, w // 4 : w // 2] = True
        masks[uid] = m
    return rows, _Reader(images, masks)


def test_train_rows_are_our_diffseg30k_and_coco_training_rows():
    rows, _ = _world()
    got = {r["uid"] for r in dl.train_rows(rows)}
    assert got == {"diffseg30k/train/0", "coco/train/1"}


def test_crops_are_fixed_by_seed_and_index_and_padding_is_left_out():
    rows, reader = _world()
    ds = dl.CropDataset(reader, dl.train_rows(rows), n=6, crop=512)
    a, b = ds[3], dl.CropDataset(reader, dl.train_rows(rows), n=6, crop=512)[3]
    assert all(torch.equal(a[k], b[k]) for k in a)
    resumed = dl.CropDataset(reader, dl.train_rows(rows), n=6, crop=512, start=3)
    assert len(resumed) == 3
    assert all(torch.equal(resumed[0][k], a[k]) for k in a)
    for k in range(6):
        s = ds[k]
        assert s["image"].shape == (3, 512, 512)
        assert s["mask"].shape == (1, 512, 512)
        assert set(torch.unique(s["valid"]).tolist()) <= {0.0, 1.0}
        assert float((s["mask"] * (1 - s["valid"])).sum()) == 0.0  # no mask on padding
    small = dl.crop_sample(
        np.full((300, 400, 3), 9, np.uint8),
        np.ones((300, 400), np.float32),
        np.random.default_rng(1),
    )
    assert small[2].sum() == 300 * 400
    assert small[1].sum() == 300 * 400


def test_loss_ignores_padded_pixels():
    logits = torch.zeros(1, 1, 4, 4)
    mask = torch.zeros(1, 1, 4, 4)
    valid = torch.zeros(1, 1, 4, 4)
    valid[..., :2, :] = 1
    mask[..., 2:, :] = 1  # only on padding: must not count
    assert torch.isclose(
        dl.loss_fn(logits, mask, valid), torch.tensor(np.log(2.0), dtype=torch.float32)
    )


def test_poly_lr_and_the_fixed_recipe():
    assert dl.poly_lr(0) == dl.LR
    assert dl.poly_lr(dl.ITERATIONS) == 0.0
    assert dl.poly_lr(10_000) == pytest.approx(0.01 * 0.5**0.9)
    assert dl.RECIPE["iterations"] == 20_000
    assert dl.RECIPE["batch"] == 8
    assert dl.RECIPE["crop"] == 512
    assert dl.RECIPE["seed"] == 42
    assert dl.RECIPE["threshold"] == 0.5


@pytest.mark.parametrize("n", [512, 513, 600, 896, 1000])
def test_windows_cover_the_side(n):
    starts = dl.windows(n)
    covered = np.zeros(n, bool)
    for s in starts:
        covered[s : s + dl.CROP] = True
    assert covered.all()
    assert starts[-1] == n - dl.CROP
    assert starts[0] == 0


def test_training_steps_resume_and_sliding_inference_on_cpu():
    rows, reader = _world()
    torch.manual_seed(0)
    model = dl.build(pretrained=False)
    opt = dl.optimizer(model)
    seen = []
    nxt = dl.run_training(
        model,
        opt,
        lambda s: dl.CropDataset(reader, dl.train_rows(rows), n=2 * 3, start=s, crop=128),
        start=0,
        device=torch.device("cpu"),
        total=3,
        on_iteration=lambda it, loss: seen.append((it, loss)),
    )
    # 6 items with batch 8: one batch, then the data ends, so one iteration ran
    assert nxt == 1
    assert seen[0][0] == 0
    assert np.isfinite(seen[0][1])
    stop = dl.run_training(
        model,
        opt,
        lambda s: dl.CropDataset(reader, dl.train_rows(rows), n=40, start=s, crop=128),
        start=1,
        device=torch.device("cpu"),
        total=3,
        should_stop=lambda it: it >= 2,
    )
    assert stop == 2
    pred = dl.predictor(model, torch.device("cpu"))
    out = pred(np.zeros((300, 700, 3), np.uint8))
    assert out["prob_map"].shape == (300, 700)
    assert out["label"] in ("edited", "real")
    assert 0.0 <= out["probs"]["edited"] <= 1.0


def test_projection_and_state_hash():
    assert dl.projected_cu(1.8, 10_000, 2.0, 2.74) == pytest.approx(
        1.8 * 10_000 / 3600 * 2.74 + 2.0
    )
    torch.manual_seed(123)  # whatever the RNG state before, build seeds it: the same weights
    a = dl.build(pretrained=False)
    torch.manual_seed(7)
    b = dl.build(pretrained=False)
    assert dl.state_sha256(a) == dl.state_sha256(b)
    assert dl.state_sha256(dl.build(pretrained=False, seed=1)) != dl.state_sha256(a)
    assert len(dl.encoder_sha256(a)) == 64
