"""Ablation 4 (notebook 27): alpha brought to image size and normalised as Grad-CAM++ in notebooks
14 / 15, its randomization, the token orders of the L4 rerun, the stop rule and the note against
notebook 15."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from eviground.explain import ablation4, cp5, evidence, gradcam  # noqa: E402


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("timm")
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    from eviground.config import load_config
    from eviground.models.eviground import build_model

    torch.manual_seed(0)
    m = build_model(load_config("debug").model)
    m.eval()
    return m


def test_tiled_alpha_is_stitched_then_normalised_once(model):
    x = torch.rand(3, 300, 520)
    m = ablation4.tiled_alpha(model, x)
    assert m.shape == (300, 520)
    assert float(m.min()) >= 0
    assert float(m.max()) == pytest.approx(1.0)
    one = torch.rand(3, 256, 256)  # one tile: the tile's alpha map over its maximum
    want = gradcam.normalize(gradcam.alpha_map(model, one[None])[0])
    assert torch.allclose(ablation4.tiled_alpha(model, one), want, atol=1e-6)


def test_a_blank_tile_keeps_its_scale_after_stitching(monkeypatch):
    def fake(model, crops):  # tile 0 strong, tile 1 weak: one normalisation per image
        out = torch.zeros(crops.shape[0], crops.shape[2], crops.shape[3])
        out[0] = 5.0
        if crops.shape[0] > 1:
            out[1] = 0.01
        return out

    monkeypatch.setattr(gradcam, "alpha_map", fake)
    m = ablation4.tiled_alpha(None, torch.rand(3, 256, 512))
    assert float(m[:, :256].mean()) == pytest.approx(1.0)
    assert float(m[:, 256:].max()) < 0.01


def test_batch_alpha_normalises_each_tile_and_randomization_changes_it(model):
    x = torch.rand(3, 3, 256, 256)
    b = ablation4.batch_alpha(model, x, batch=2)
    assert b.shape == (3, 256, 256)
    assert torch.allclose(b.flatten(1).amax(1), torch.ones(3))
    steps = ablation4.randomization(model, x, seed=42)
    assert [s["step"] for s in steps] == ["heads", "fusion", "trace", "semantic_lora"]
    assert all(len(s["ssim"]) == 3 and len(s["spearman"]) == 3 for s in steps)
    # the model itself is untouched (a deep copy is randomized)
    assert torch.equal(ablation4.batch_alpha(model, x, batch=2), b)


def test_token_orders_read_maps_as_notebook_15_read_the_bundles():
    rng = np.random.default_rng(0)
    full = rng.random((300, 400)).astype(np.float32)
    small = ablation4.bundle_like(full)
    assert small.dtype == np.float16
    assert np.array_equal(small, evidence._down(full))
    mask = np.zeros((300, 400), bool)
    mask[50:150, 100:200] = True
    box = (64, 32, 320, 288)
    le, tp, ri, bo = box
    orders = ablation4.token_orders(mask[tp:bo, le:ri], {"gradcam": small, "alpha": small}, box)
    assert set(orders) == {"oracle", "gradcam", "alpha"}
    assert np.array_equal(orders["oracle"], cp5.token_scores(mask[tp:bo, le:ri].astype(float)))
    assert np.array_equal(orders["alpha"], cp5.token_scores(cp5.bundle_tile(small, box)))
    assert orders["alpha"].shape == (cp5.TOKEN_GRID**2,)


def _rec(uid, oracle, rnd, dec=0.4, gc=0.5, al=0.45):
    return {"uid": uid, "token_oracle": oracle, "token_random": rnd, "token_decoder": dec,
            "token_gradcam": gc, "token_alpha": al}  # fmt: skip


def test_sanity_stops_when_the_oracle_is_not_below_random():
    rng = np.random.default_rng(1)
    good = [_rec(i, 0.3 + 0.01 * rng.random(), 0.6 + 0.01 * rng.random()) for i in range(30)]
    bad = [_rec(i, 0.6 + 0.01 * rng.random(), 0.3 + 0.01 * rng.random()) for i in range(30)]
    assert ablation4.sanity(good)["stop"] is False
    assert ablation4.sanity(bad)["stop"] is True
    v = cp5.token_deletion_verdict(good, maps=ablation4.TOKEN_MAPS)
    assert set(v["maps"]) == {"decoder", "gradcam", "alpha"}


def test_versus_nb15_reports_the_l4_minus_t4_difference():
    l4 = [_rec("a", 0.3, 0.6), _rec("b", 0.32, 0.61), _rec("c", 0.1, 0.1)]
    t4 = [_rec("a", 0.31, 0.6), _rec("b", 0.30, 0.6)]
    out = ablation4.versus_nb15(l4, t4)
    assert out["images"] == 2
    assert out["token_oracle"]["mean_diff"] == pytest.approx(0.005)
    assert out["token_oracle"]["max_abs_diff"] == pytest.approx(0.02)
    assert out["token_random"]["max_abs_diff"] == pytest.approx(0.01)
