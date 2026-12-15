"""Tranche 2, spec ablation 2 (semantic-only): the ``model.branches`` switch (ANALYSIS_PLAN
amendment of 15 Dec 2026 and its correction). CPU, tiny random CLIP, no downloads.

The default ``fused`` must stay the full model bit for bit: the same modules built in the same
order (so the same initial weights for a given seed), the same state-dict keys, and the same
outputs and gradients (the forward identity is also covered by
``test_models.py::test_trace_pooling_refactor_matches_f2d0e1c``)."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from torch import nn  # noqa: E402

from eviground.config import load_config  # noqa: E402
from eviground.models import eviground as eg  # noqa: E402
from eviground.models.eviground import build_model, disable_dropout  # noqa: E402
from eviground.models.fusion import BiFusion  # noqa: E402
from eviground.models.heads import ClassHead, MaskDecoder, _conv, stride_size  # noqa: E402
from eviground.models.semantic import SemanticBranch  # noqa: E402
from eviground.models.trace import TraceBranch  # noqa: E402
from eviground.models.views import ForensicViews  # noqa: E402

ABLATION_CONFIG = "ablation_semantic_only"


def _debug(branches: str | None = None):
    over = [] if branches is None else [f"model.branches={branches}"]
    return load_config("debug", over).model


def _build(branches: str | None = None, seed: int = 0):
    torch.manual_seed(seed)
    return build_model(_debug(branches))


class _OldMaskDecoder(nn.Module):
    """``MaskDecoder.__init__`` before the switch (main ``5b8b46d``), verbatim."""

    def __init__(self, d, c8, c4, width=128):
        super().__init__()
        self.top = _conv(2 * d, width)
        self.lat8 = nn.Conv2d(c8, width, 1)
        self.lat4 = nn.Conv2d(c4, width, 1)
        self.fuse8 = _conv(width, width)
        self.fuse4 = _conv(width, width)
        self.out = nn.Conv2d(width, 1, 1)


class _OldInit(nn.Module):
    """``EviGround.__init__`` before the switch: the module order that sets the initial weights."""

    def __init__(self, *, d, clip_size, semantic, trace, fusion, head_dropout, **_):
        super().__init__()
        self.views = ForensicViews(clip_size=clip_size)
        self.semantic = SemanticBranch(d=d, **semantic)
        self.trace = TraceBranch(d=d, **trace)
        self.fusion = BiFusion(d=d, **fusion)
        self.cls_head = ClassHead(d, dropout=head_dropout)
        c4, c8, _ = self.trace.channels
        self.decoder = _OldMaskDecoder(d, c8=c8, c4=c4)


def _old_kwargs(monkeypatch) -> dict:
    """The keyword arguments ``build_model`` passes for the debug config."""
    seen = {}
    monkeypatch.setattr(eg, "EviGround", lambda **kw: seen.update(kw) or "captured")
    build_model(_debug())
    monkeypatch.undo()
    return seen


# ------------------------------------------------------------------ fused: unchanged


def test_default_is_fused_and_explicit_fused_is_the_same_model():
    a, b = _build(None), _build("fused")
    assert a.branches == b.branches == "fused"
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb)
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k


def test_fused_initial_weights_and_keys_match_the_pre_switch_construction(monkeypatch):
    kw = _old_kwargs(monkeypatch)
    assert kw["branches"] == "fused"
    torch.manual_seed(0)
    old = _OldInit(**kw)
    new = _build(None, seed=0)
    so, sn = old.state_dict(), new.state_dict()
    assert list(so) == list(sn)  # same keys, same order
    for k in so:
        assert torch.equal(so[k], sn[k]), k


@pytest.mark.parametrize("size", [256, 320])
def test_fused_output_keeps_the_gate_and_its_keys(size):
    m = _build()
    m.eval()
    with torch.no_grad():
        out = m(torch.rand(2, 3, size, size))
    assert set(out) == {"logits", "mask_logits", "alpha", "gate", "z"}


@pytest.mark.parametrize("size", [250, 256, 320, 512])
def test_stride_sizes_equal_the_trace_maps_of_the_full_model(size):
    m = _build()
    with torch.no_grad():
        tr = m.trace(m.views(torch.rand(1, 3, size, size))["trace"])
    assert tuple(tr["s8"].shape[-2:]) == stride_size((size, size), 8) == (math.ceil(size / 8),) * 2
    assert tuple(tr["s4"].shape[-2:]) == stride_size((size, size), 4) == (math.ceil(size / 4),) * 2


# ------------------------------------------------------------------ semantic-only


def test_semantic_only_has_no_trace_fusion_gate_or_laterals():
    m = _build("semantic_only")
    names = [n for n, _ in m.named_parameters()] + [n for n, _ in m.named_buffers()]
    assert not any(n.startswith(("trace.", "fusion.")) for n in names)
    assert not any(n.startswith(("decoder.lat8", "decoder.lat4")) for n in names)
    assert not hasattr(m, "trace")
    assert not hasattr(m, "fusion")
    assert m.decoder.lateral is False
    assert m.decoder.top[0].in_channels == m.d  # Z alone, d channels instead of 2d


def test_semantic_only_keeps_every_other_module_of_the_full_model():
    full = {n for n, _ in _build().named_parameters()}
    abl = {n for n, _ in _build("semantic_only").named_parameters()}
    removed = {n for n in full - abl}
    assert all(
        n.startswith(("trace.", "fusion.", "decoder.lat8", "decoder.lat4", "decoder.top"))
        for n in removed
    )
    assert abl - full == set()  # nothing new: the decoder's top keeps its name, with d inputs
    assert {n for n in abl if n.startswith(("semantic.", "cls_head."))} == {
        n for n in full if n.startswith(("semantic.", "cls_head."))
    }


@pytest.mark.parametrize("size", [256, 320])
def test_semantic_only_forward_shapes_and_no_gate(size):
    m = _build("semantic_only")
    m.eval()
    with torch.no_grad():
        out = m(torch.rand(2, 3, size, size))
    n = out["z"].shape[1]
    assert set(out) == {"logits", "mask_logits", "alpha", "z"}
    assert out["logits"].shape == (2, 3)
    assert out["mask_logits"].shape == (2, 1, size, size)
    assert out["alpha"].shape == (2, n)
    assert out["z"].shape == (2, n, m.d)
    assert torch.allclose(out["alpha"].sum(-1), torch.ones(2))


def test_semantic_only_z_is_the_semantic_patch_tokens():
    m = _build("semantic_only")
    m.eval()
    x = torch.rand(2, 3, 256, 256)
    with torch.no_grad():
        out = m(x)
        s = m.semantic(m.views(x)["rgb"])
    assert torch.equal(out["z"], s[:, 1:])
    with torch.no_grad():
        logits, alpha = m.cls_head(s[:, 0], s[:, 1:])
    assert torch.equal(out["logits"], logits)
    assert torch.equal(out["alpha"], alpha)


def test_semantic_only_trains_lora_projection_heads_and_decoder():
    m = _build("semantic_only")
    m.train()
    disable_dropout(m)
    out = m(torch.rand(2, 3, 256, 256))
    (out["logits"].sum() + out["mask_logits"].sum() + out["alpha"].sum()).backward()
    missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == []
    groups = {g["lr"]: g["params"] for g in m.param_groups(1e-4, 5e-5, 0.05)}
    assert len(groups[5e-5]) == len(m.semantic.lora_parameters()) > 0
    assert sum(p.numel() for g in groups.values() for p in g) == sum(
        p.numel() for p in m.parameters() if p.requires_grad
    )


def test_semantic_only_predict_tiled_has_no_gate():
    m = _build("semantic_only")
    m.eval()
    res = m.predict_tiled(torch.rand(3, 300, 260))
    assert res["gate"] is None
    assert res["mask"].shape == (300, 260)
    assert res["label"] in ("real", "generated", "edited")


def test_semantic_only_refuses_the_token_methods_and_bad_names():
    m = _build("semantic_only")
    image = torch.rand(1, 3, 256, 256)
    cls, patches = torch.zeros(1, 1, m.d), torch.zeros(1, 0, m.d)
    bad_cfg = load_config("debug", ["model.branches=trace_only"]).model
    z = t = torch.zeros(1, m.d, 4, 4)
    with pytest.raises(RuntimeError, match="fused"):
        m.branch_tokens(image)
    with pytest.raises(RuntimeError, match="fused"):
        m.logits_from_tokens(cls, patches)
    with pytest.raises(ValueError, match="branches"):
        build_model(bad_cfg)
    with pytest.raises(ValueError):
        MaskDecoder(8, c8=4, c4=None)
    with pytest.raises(ValueError, match="Z alone"):
        m.decoder(z, t, None, None, (64, 64))


# ------------------------------------------------------------------ the ablation config


def test_ablation_config_is_base_plus_context_share_plus_the_switch():
    """Matches ``Paper 1/runs/eviground_ctx_unified_seed42/config.yaml`` (the full model's seed 42,
    notebook 11) except ``model.branches`` (correction of 15 Dec 2026)."""
    from omegaconf import OmegaConf

    base = OmegaConf.to_container(load_config("base", ["data.context_crop_share=0.3333"]))
    abl = OmegaConf.to_container(load_config(ABLATION_CONFIG))
    assert abl["model"].pop("branches") == "semantic_only"
    assert abl == base
    assert abl["data"]["context_crop_share"] == 0.3333
