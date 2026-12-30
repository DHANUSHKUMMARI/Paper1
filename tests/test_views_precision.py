"""ForensicViews.eval_precision (the precision cause test, ANALYSIS_PLAN 30 Dec 2026 evening).

The default (None) must be bit-identical to the views as they were before the switch, with and
without an outer autocast; "bf16" must reproduce the bf16 views of the record without an outer
autocast; "fp32" must reproduce the plain fp32 views under an outer bf16 autocast."""

import pytest
import torch
import torch.nn.functional as F

from eviground.models.views import ForensicViews


def _reference(v: ForensicViews, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """The forward pass as it was before the switch (copied verbatim, frozen here)."""
    grey = (x * v.grey_w).sum(dim=1, keepdim=True)
    noise = F.conv2d(grey * 255.0, v.srm, padding=2).clamp(-3.0, 3.0) / 3.0
    b, _, h, w = grey.shape
    n = v.block
    hb, wb = h // n, w // n
    freq = torch.zeros_like(grey)
    g = grey[:, 0, : hb * n, : wb * n] * 255.0
    blocks = g.reshape(b, hb, n, wb, n).permute(0, 1, 3, 2, 4)
    mag = torch.log1p((v.dct @ blocks @ v.dct.T).abs())
    flat = mag.reshape(b, -1)
    mag = (mag - flat.mean(dim=1).view(b, 1, 1, 1, 1)) / (
        flat.std(dim=1).view(b, 1, 1, 1, 1) + 1e-6
    )
    freq[:, 0, : hb * n, : wb * n] = mag.permute(0, 1, 3, 2, 4).reshape(b, hb * n, wb * n)
    rgb = F.interpolate(x, size=(v.clip_size, v.clip_size), mode="bilinear", antialias=True,
                        align_corners=False)  # fmt: skip
    return {"rgb": (rgb - v.mean) / v.std, "noise": noise, "freq": freq,
            "trace": torch.cat([noise, freq], dim=1)}  # fmt: skip


@pytest.fixture
def batch():
    g = torch.Generator().manual_seed(0)
    return torch.rand(2, 3, 64, 72, generator=g)


def _same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].dtype == b[k].dtype, k
        assert torch.equal(a[k], b[k]), k


def test_default_is_bit_identical_without_autocast(batch):
    v = ForensicViews()
    _same(v(batch), _reference(v, batch))


def test_default_is_bit_identical_under_bf16_autocast(batch):
    v = ForensicViews()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got, want = v(batch), _reference(v, batch)
    _same(got, want)


def test_bf16_views_reproduce_the_record_without_outer_autocast(batch):
    v = ForensicViews()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        record = {k: t.float() for k, t in v(batch).items()}
    v.eval_precision = "bf16"
    got = v(batch)  # no outer autocast: the fp32-network setting
    assert all(t.dtype == torch.float32 for t in got.values())
    _same(got, record)
    assert not torch.equal(got["noise"], ForensicViews()(batch)["noise"])  # bf16 really differs


def test_fp32_views_under_bf16_autocast_equal_plain_fp32(batch):
    v = ForensicViews()
    plain = v(batch)
    v.eval_precision = "fp32"
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = v(batch)
    _same(got, plain)


def test_unknown_precision_is_refused(batch):
    v = ForensicViews()
    v.eval_precision = "int8"
    with pytest.raises(ValueError, match="eval_precision"):
        v(batch)
