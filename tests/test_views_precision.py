"""ForensicViews precision (the precision cause test and its fix, ANALYSIS_PLAN 30 Dec 2026).

``precision=None`` ("inherit") is bit-identical to the views as they were before, with and
without an outer autocast. The default, a fixed bf16, reproduces exactly the views of the bf16
record (training and the main evaluation ran under an outer bf16 autocast), with or without an
outer autocast; "fp32" reproduces the plain fp32 views under an outer bf16 autocast."""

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


def _values(d):
    return {k: t.float() for k, t in d.items()}


def test_inherit_is_bit_identical_without_autocast(batch):
    v = ForensicViews(precision=None)
    _same(v(batch), _reference(v, batch))


def test_inherit_is_bit_identical_under_bf16_autocast(batch):
    v = ForensicViews(precision=None)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got, want = v(batch), _reference(v, batch)
    _same(got, want)


def test_default_bf16_is_the_record_under_bf16_autocast(batch):
    """The main path (outer bf16 autocast, as training and the record): the same values;
    the trace and rgb tensors the network reads are identical, dtype included."""
    v = ForensicViews()
    assert v.precision == "bf16"
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got, want = v(batch), _reference(v, batch)
    _same(_values(got), _values(want))
    for k in ("trace", "rgb"):
        assert got[k].dtype == want[k].dtype
        assert torch.equal(got[k], want[k])


def test_default_bf16_is_the_record_without_outer_autocast(batch):
    v = ForensicViews()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        record = _values(_reference(v, batch))
    got = v(batch)  # an fp32 network: the views stay bf16
    assert all(t.dtype == torch.float32 for t in got.values())
    _same(got, record)
    assert not torch.equal(got["noise"], _reference(v, batch)["noise"])  # bf16 really differs


def test_fp32_views_under_bf16_autocast_equal_plain_fp32(batch):
    v = ForensicViews(precision="fp32")
    plain = _reference(v, batch)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = v(batch)
    _same(got, plain)


def test_eval_override_and_inherit(batch):
    v = ForensicViews()
    v.eval_precision = "inherit"
    _same(v(batch), _reference(v, batch))
    v.eval_precision = "fp32"
    _same(v(batch), _reference(v, batch))


def test_unknown_precision_is_refused(batch):
    with pytest.raises(ValueError, match="precision"):
        ForensicViews(precision="int8")
    v = ForensicViews()
    v.eval_precision = "int8"
    with pytest.raises(ValueError, match="eval_precision"):
        v(batch)


def test_model_output_is_bit_identical_on_the_bf16_path():
    """The whole debug model under an outer bf16 autocast: fixed bf16 views (the new default)
    and inherited views (the old behaviour) give identical outputs."""
    from eviground.config import load_config
    from eviground.models.eviground import build_model

    cfg = dict(load_config("debug").model)
    torch.manual_seed(0)
    a = build_model({**cfg, "view_precision": "inherit"}).eval()
    b = build_model({**cfg, "view_precision": "bf16"}).eval()
    b.load_state_dict(a.state_dict())
    assert a.views.precision is None
    assert b.views.precision == "bf16"
    x = torch.rand(2, 3, 128, 128, generator=torch.Generator().manual_seed(1))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        oa, ob = a(x), b(x)
    assert oa.keys() == ob.keys()
    for k in oa:
        if torch.is_tensor(oa[k]):
            assert torch.equal(oa[k], ob[k]), k
