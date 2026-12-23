"""Tranche 3, ablation 2's trace-only arm: the ``model.branches`` switch (ANALYSIS_PLAN amendment of
23 Dec 2026). CPU, tiny random CLIP for the full model, no downloads.

The default ``fused`` model must stay the full model bit for bit; that is covered in
``test_ablation_semantic_only.py`` (same construction order, same keys and weights) and re-checked
here for the decoder change."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from eviground.config import load_config  # noqa: E402
from eviground.models.eviground import TOKEN_GRID, build_model, disable_dropout  # noqa: E402
from eviground.models.heads import MaskDecoder  # noqa: E402
from eviground.train import checkpoint as ckpt  # noqa: E402

ABLATION_CONFIG = "ablation_trace_only"


def _build(branches: str | None = None, seed: int = 0):
    over = [] if branches is None else [f"model.branches={branches}"]
    torch.manual_seed(seed)
    return build_model(load_config("debug", over).model)


def test_trace_only_has_no_semantic_fusion_gate_and_keeps_the_laterals():
    m = _build("trace_only")
    names = [n for n, _ in m.named_parameters()] + [n for n, _ in m.named_buffers()]
    assert not any(n.startswith(("semantic.", "fusion.")) for n in names)
    assert not hasattr(m, "semantic")
    assert not hasattr(m, "fusion")
    assert m.decoder.lateral is True
    assert m.decoder.top_alone is True
    assert m.decoder.top[0].in_channels == m.d  # Z alone, d channels instead of 2d
    assert any(n.startswith("decoder.lat8") for n in names)
    assert any(n.startswith("decoder.lat4") for n in names)


def test_trace_only_keeps_every_other_module_of_the_full_model():
    full = {n for n, _ in _build().named_parameters()}
    abl = {n for n, _ in _build("trace_only").named_parameters()}
    removed = full - abl
    assert all(n.startswith(("semantic.", "fusion.", "decoder.top")) for n in removed)
    assert abl - full == set()  # nothing new: the decoder's top keeps its name, with d inputs
    assert {n for n in abl if n.startswith(("trace.", "cls_head.", "decoder.lat"))} == {
        n for n in full if n.startswith(("trace.", "cls_head.", "decoder.lat"))
    }


@pytest.mark.parametrize("size", [256, 320, 512])
def test_trace_only_forward_shapes_and_no_gate(size):
    m = _build("trace_only")
    m.eval()
    with torch.no_grad():
        out = m(torch.rand(2, 3, size, size))
    n = TOKEN_GRID * TOKEN_GRID
    assert set(out) == {"logits", "mask_logits", "alpha", "z"}
    assert out["logits"].shape == (2, 3)
    assert out["mask_logits"].shape == (2, 1, size, size)
    assert out["alpha"].shape == (2, n)
    assert out["z"].shape == (2, n, m.d)
    assert torch.allclose(out["alpha"].sum(-1), torch.ones(2))


def test_trace_only_z_is_the_trace_tokens_and_the_class_token_their_mean():
    m = _build("trace_only")
    m.eval()
    x = torch.rand(2, 3, 256, 256)
    with torch.no_grad():
        out = m(x)
        t16 = m.trace(m.views(x)["trace"])["t16"]
    z = t16.flatten(2).transpose(1, 2)  # 256 input: the stride-16 map is already 16 x 16
    assert t16.shape[-2:] == (TOKEN_GRID, TOKEN_GRID)
    assert torch.equal(out["z"], z)
    with torch.no_grad():
        logits, alpha = m.cls_head(z.mean(dim=1), z)
    assert torch.equal(out["logits"], logits)
    assert torch.equal(out["alpha"], alpha)


def _no_grad(branches: str) -> set[str]:
    m = _build(branches)
    m.train()
    disable_dropout(m)
    out = m(torch.rand(2, 3, 256, 256))
    (out["logits"].sum() + out["mask_logits"].sum() + out["alpha"].sum()).backward()
    return {n for n, p in m.named_parameters() if p.requires_grad and p.grad is None}


def test_trace_only_trains_trace_heads_and_decoder_with_no_lora_group():
    # the trace backbone's last stages (EfficientNet blocks 5 and 6) feed nothing in the full model
    # either: the trace-only arm leaves exactly the same parameters without a gradient
    untouched = _no_grad("trace_only")
    assert untouched == _no_grad("fused")
    assert all(
        n.startswith(("trace.backbone.blocks.5.", "trace.backbone.blocks.6.")) for n in untouched
    )
    m = _build("trace_only")
    groups = m.param_groups(1e-4, 5e-5, 0.05)
    by_lr = {g["lr"]: g["params"] for g in groups}
    assert by_lr[5e-5] == []  # no CLIP, no LoRA
    assert sum(p.numel() for g in groups for p in g["params"]) == sum(
        p.numel() for p in m.parameters() if p.requires_grad
    )
    opt = torch.optim.AdamW(groups)  # an empty LoRA group is accepted
    opt.step()


def test_trace_only_checkpoint_round_trip_with_no_frozen_clip():
    m = _build("trace_only")
    h = ckpt.frozen_clip_sha256(m)
    assert h == ckpt.frozen_clip_sha256(_build("trace_only", seed=1))  # no CLIP state: constant
    state = {"model": m.state_dict(), "clip_revision": "tiny", "clip_sha256": h}
    m2 = _build("trace_only", seed=3)
    ckpt.restore_model(m2, state, clip_revision="tiny", clip_sha256=h)
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), k


def test_trace_only_predict_tiled_has_no_gate():
    m = _build("trace_only")
    m.eval()
    res = m.predict_tiled(torch.rand(3, 300, 260))
    assert res["gate"] is None
    assert res["mask"].shape == (300, 260)
    assert res["label"] in ("real", "generated", "edited")


def test_trace_only_refuses_probe_token_methods_and_a_bad_decoder():
    m = _build("trace_only")
    image = torch.rand(1, 3, 256, 256)
    with pytest.raises(RuntimeError, match="no CLIP"):
        m(image, probe=True)
    with pytest.raises(RuntimeError, match="fused"):
        m.branch_tokens(image)
    z = t = torch.zeros(1, m.d, 4, 4)
    s8, s4 = torch.zeros(1, 4, 8, 8), torch.zeros(1, 4, 16, 16)
    with pytest.raises(ValueError, match="Z alone"):
        m.decoder(z, t, s8, s4, (64, 64))
    with pytest.raises(ValueError, match="top_in"):
        MaskDecoder(8, c8=None, c4=None, top_in=8)
    with pytest.raises(ValueError, match="top_in"):
        MaskDecoder(8, c8=4, c4=4, top_in=16)


def test_fused_decoder_is_unchanged_by_the_top_in_argument():
    torch.manual_seed(0)
    a = MaskDecoder(8, c8=4, c4=4)
    torch.manual_seed(0)
    b = MaskDecoder(8, c8=4, c4=4, top_in=None)
    assert a.top_alone is False
    assert a.top[0].in_channels == 16
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k]), k


def test_ablation_config_is_base_plus_context_share_plus_the_switch():
    from omegaconf import OmegaConf

    base = OmegaConf.to_container(load_config("base", ["data.context_crop_share=0.3333"]))
    abl = OmegaConf.to_container(load_config(ABLATION_CONFIG))
    assert abl["model"].pop("branches") == "trace_only"
    assert abl == base
