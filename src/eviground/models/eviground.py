"""EviGround: M1 views + M2 semantic + M3 trace + M4 fusion and heads (spec section 8).

``EviGround.forward`` takes images in [0, 1] (B, 3, H, W) and returns class logits (B, 3), mask
logits (B, 1, H, W), the pooling weights alpha (B, 256), the gate g (B, 1) and the fused tokens Z.
Views are computed inside the model, on its device. ``predict_tiled`` applies the test-time rule:
256 tiles, P(real) and P(fully generated) the mean over tiles, P(edited) the maximum, edited if
P(edited) >= the edit threshold, otherwise the larger of the other two; tile masks are stitched.

The detection-protocol model is the same network with the edited class never sampled; its P1
score is 1 - P(real) (decision of 15 Nov 2026).

``branches`` selects the full model (``"fused"``, the default) or spec ablation 2, semantic-only
(``"semantic_only"``; ANALYSIS_PLAN amendment of 15 Dec 2026): no trace branch, no fusion and no
gate; the class head reads the semantic class token and patch tokens (Z = the semantic patch
tokens), and the mask decoder runs without the trace laterals. Its output has no ``"gate"``.

``"trace_only"`` is ablation 2's other arm (Tranche 3; ANALYSIS_PLAN amendment of 23 Dec 2026): no
semantic branch (no CLIP, no LoRA), no RGB view, no fusion and no gate. Z = the trace tokens (the
stride-16 trace map on the 16 x 16 token grid); the class head's class-token input is their mean;
the mask decoder's top layer reads Z alone and keeps the stride-8 and stride-4 trace laterals.
Its output has no ``"gate"``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from eviground.data import tiles as tiling
from eviground.models.fusion import BiFusion
from eviground.models.heads import CLASSES, ClassHead, MaskDecoder
from eviground.models.semantic import DEFAULT_BACKBONE, SemanticBranch
from eviground.models.trace import TraceBranch
from eviground.models.views import DEFAULT_PRECISION, ForensicViews

EDITED = CLASSES.index("edited")
REAL = CLASSES.index("real")
BRANCHES = ("fused", "semantic_only", "trace_only")
TOKEN_GRID = 16  # CLIP ViT-L/14 at 224: the grid the trace-only arm pools its trace map to


class EviGround(nn.Module):
    def __init__(
        self,
        *,
        d: int = 512,
        clip_size: int = 224,
        semantic: Mapping[str, Any] | None = None,
        trace: Mapping[str, Any] | None = None,
        fusion: Mapping[str, Any] | None = None,
        head_dropout: float = 0.1,
        edit_threshold: float = 0.5,
        branches: str = "fused",
        view_precision: str | None = DEFAULT_PRECISION,
    ) -> None:
        super().__init__()
        if branches not in BRANCHES:
            raise ValueError(f"model.branches must be one of {BRANCHES}, not {branches!r}")
        semantic = dict(semantic or {})
        trace = dict(trace or {})
        fusion = dict(fusion or {})
        self.branches = branches
        self.views = ForensicViews(clip_size=clip_size, precision=view_precision)
        if branches == "trace_only":  # ablation 2's trace-only arm: no SemanticBranch, no BiFusion
            self.trace = TraceBranch(d=d, **trace)
            self.cls_head = ClassHead(d, dropout=head_dropout)
            c4, c8, _ = self.trace.channels
            self.decoder = MaskDecoder(d, c8=c8, c4=c4, top_in=d)
            self.d = d
            self.edit_threshold = edit_threshold
            return
        self.semantic = SemanticBranch(d=d, **semantic)
        if branches == "fused":  # the full model: modules built in the original order
            self.trace = TraceBranch(d=d, **trace)
            self.fusion = BiFusion(d=d, **fusion)
            self.cls_head = ClassHead(d, dropout=head_dropout)
            c4, c8, _ = self.trace.channels
            self.decoder = MaskDecoder(d, c8=c8, c4=c4)
        else:  # ablation 2, semantic-only: no TraceBranch, no BiFusion, no decoder laterals
            self.cls_head = ClassHead(d, dropout=head_dropout)
            self.decoder = MaskDecoder(d, c8=None, c4=None)
        self.d = d
        self.edit_threshold = edit_threshold

    def forward(self, images: torch.Tensor, probe: bool = False) -> dict[str, torch.Tensor]:
        """With ``probe``, the output also holds the plain frozen CLIP's features for the CLIP
        probe (``probe_cls``, ``probe_patches``) from the same pass (shared trunk)."""
        b, _, h, w = images.shape
        if self.branches == "trace_only":
            if probe:
                raise RuntimeError("the trace-only arm has no CLIP: no probe features")
            return self._trace_only_heads(self.views(images)["trace"], b, (h, w))
        if self.branches == "semantic_only":  # the trace view is not used: RGB view only
            v = {"rgb": self.views.rgb_view(images)}
        else:
            v = self.views(images)
        extra: dict[str, torch.Tensor] = {}
        if probe:
            tokens, cls, patches = self.semantic.joint_tokens(v["rgb"])
            extra = {"probe_cls": cls, "probe_patches": patches}
            s = self.semantic.proj(tokens)
        else:
            s = self.semantic(v["rgb"])  # (B, 1 + g*g, d)
        grid = int(round((s.shape[1] - 1) ** 0.5))
        if self.branches == "semantic_only":
            return {**self._semantic_only_heads(s, grid, b, (h, w)), **extra}
        tr = self.trace(v["trace"])
        t = _trace_tokens(tr["t16"], grid)
        f = self.fusion(s, t)
        logits, alpha = self.cls_head(f["s"][:, 0], f["z"])
        z_map = f["z"].transpose(1, 2).reshape(b, self.d, grid, grid)
        t_map = f["t"].transpose(1, 2).reshape(b, self.d, grid, grid)
        mask_logits = self.decoder(z_map, t_map, tr["s8"], tr["s4"], (h, w))
        return {
            "logits": logits,
            "mask_logits": mask_logits,
            "alpha": alpha,
            "gate": f["gate"],
            "z": f["z"],
            **extra,
        }

    def _semantic_only_heads(
        self, s: torch.Tensor, grid: int, b: int, size: tuple[int, int]
    ) -> dict[str, torch.Tensor]:
        """Ablation 2: Z = the semantic patch tokens; class head and lateral-free decoder."""
        z = s[:, 1:]
        logits, alpha = self.cls_head(s[:, 0], z)
        z_map = z.transpose(1, 2).reshape(b, self.d, grid, grid)
        mask_logits = self.decoder(z_map, None, None, None, size)
        return {"logits": logits, "mask_logits": mask_logits, "alpha": alpha, "z": z}

    def _trace_only_heads(
        self, trace_view: torch.Tensor, b: int, size: tuple[int, int]
    ) -> dict[str, torch.Tensor]:
        """Trace-only arm: Z = the trace tokens; class token = their mean; decoder with laterals."""
        tr = self.trace(trace_view)
        z = _trace_tokens(tr["t16"], TOKEN_GRID)
        logits, alpha = self.cls_head(z.mean(dim=1), z)
        z_map = z.transpose(1, 2).reshape(b, self.d, TOKEN_GRID, TOKEN_GRID)
        mask_logits = self.decoder(z_map, None, tr["s8"], tr["s4"], size)
        return {"logits": logits, "mask_logits": mask_logits, "alpha": alpha, "z": z}

    def _require_fused(self, what: str) -> None:
        if self.branches != "fused":
            raise RuntimeError(f"{what} needs the trace branch and the fusion (branches='fused')")

    def branch_tokens(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The two branches' tokens before fusion: semantic ``s`` (B, 1 + N, d; class token
        first) and trace ``t`` (B, N, d) on the same grid (CP5 token deletion, 24 Nov 2026)."""
        self._require_fused("branch_tokens")
        v = self.views(images)
        s = self.semantic(v["rgb"])
        grid = int(round((s.shape[1] - 1) ** 0.5))
        return s, _trace_tokens(self.trace(v["trace"])["t16"], grid)

    def logits_from_tokens(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Fusion, gate and class head on given branch tokens: the class logits (B, 3)."""
        self._require_fused("logits_from_tokens")
        f = self.fusion(s, t)
        return self.cls_head(f["s"][:, 0], f["z"])[0]

    @torch.no_grad()
    def predict_tiled(
        self, image: torch.Tensor, batch_size: int = tiling.TILE_BATCH
    ) -> dict[str, Any]:
        """``image``: (3, H, W) in [0, 1]. Every tile (full coverage), run in batches of
        ``batch_size``; aggregated probabilities, the stitched mask (mean where tiles overlap) and
        the mean gate."""
        _, h, w = image.shape
        boxes = tiling.tile_boxes(h, w)
        probs, masks, gates = [], [], []
        for i in range(0, len(boxes), batch_size):
            crops = torch.stack([image[:, t:b, le:r] for le, t, r, b in boxes[i : i + batch_size]])
            out = self(crops)
            probs.append(torch.softmax(out["logits"].float(), dim=-1))
            masks.append(torch.sigmoid(out["mask_logits"].float())[:, 0])
            if "gate" in out:
                gates.append(out["gate"].float().reshape(-1))
        p = torch.cat(probs)
        agg = aggregate_tiles(p)
        mask = tiling.stitch(torch.cat(masks), boxes, h, w)
        return {
            "probs": agg,
            "label": decide(agg, self.edit_threshold),
            "mask": mask,
            # the semantic share g, mean over tiles (M5 evidence G1); None without a gate
            "gate": float(torch.cat(gates).mean()) if gates else None,
            "tiles": len(boxes),
            "coverage": tiling.coverage(h) * tiling.coverage(w),
        }

    def param_groups(self, lr: float, lr_lora: float, weight_decay: float) -> list[dict[str, Any]]:
        """AdamW groups: LoRA at ``lr_lora``; projection, trace, fusion and heads at ``lr``."""
        lora_params = self.semantic.lora_parameters() if hasattr(self, "semantic") else []
        lora = {id(p) for p in lora_params}
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in lora]
        return [
            {
                "params": lora_params,
                "lr": lr_lora,
                "weight_decay": weight_decay,
            },
            {"params": rest, "lr": lr, "weight_decay": weight_decay},
        ]


def _trace_tokens(t16: torch.Tensor, grid: int) -> torch.Tensor:
    """The stride-16 trace map as tokens (B, grid*grid, d); inputs other than 256 are pooled to
    CLIP's grid."""
    if t16.shape[-2:] != (grid, grid):
        t16 = F.adaptive_avg_pool2d(t16, (grid, grid))
    return t16.flatten(2).transpose(1, 2)


def aggregate_tiles(p: torch.Tensor) -> dict[str, float]:
    """Image-level probabilities from tile probabilities (n, 3): P(real) and P(generated) the
    mean over tiles, P(edited) the maximum (spec section 8, test-time rule; unchanged 16 Nov)."""
    return {
        "real": float(p[:, REAL].mean()),
        "generated": float(p[:, CLASSES.index("generated")].mean()),
        "edited": float(p[:, EDITED].max()),
    }


def decide(agg: Mapping[str, float], edit_threshold: float) -> str:
    """Edited if P(edited) >= the threshold, otherwise the larger of real and generated."""
    if agg["edited"] >= edit_threshold:
        return "edited"
    return "real" if agg["real"] >= agg["generated"] else "generated"


def disable_dropout(model: nn.Module) -> None:
    """Dropout off everywhere (64-image overfit test of CP2)."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        elif isinstance(m, nn.MultiheadAttention):
            m.dropout = 0.0
        elif hasattr(m, "lora_dropout"):
            for drop in m.lora_dropout.values():
                if isinstance(drop, nn.Dropout):
                    drop.p = 0.0


def build_model(cfg: Mapping[str, Any]) -> EviGround:
    """From the ``model`` section of a config (see ``configs/base.yaml``)."""
    sem = dict(cfg.get("semantic", {}))
    lora = dict(sem.pop("lora", {}) or {})
    semantic = {
        "backbone": sem.get("backbone", DEFAULT_BACKBONE),
        "tiny": dict(sem["tiny"]) if sem.get("tiny") else None,
        "cache_dir": sem.get("cache_dir"),
        "local_files_only": bool(sem.get("local_files_only", False)),
        "revision": sem.get("revision"),
        "weights_sha256": sem.get("weights_sha256"),
        "lora_rank": int(lora.get("rank", 8)),
        "lora_alpha": int(lora.get("alpha", 16)),
        "lora_layers": list(lora.get("layers", [20, 21, 22, 23])),
        "lora_targets": list(lora.get("targets", ["q_proj", "v_proj"])),
        "lora_dropout": float(lora.get("dropout", 0.0)),
    }
    tr = dict(cfg.get("trace", {}))
    fu = dict(cfg.get("fusion", {}))
    return EviGround(
        d=int(cfg.get("d", 512)),
        clip_size=int(cfg.get("clip_size", 224)),
        semantic=semantic,
        trace={
            "name": tr.get("name", "efficientnet_b0"),
            "pretrained": bool(tr.get("pretrained", True)),
            "channels_last": bool(tr.get("channels_last", False)),
        },
        fusion={
            "layers": int(fu.get("layers", 2)),
            "heads": int(fu.get("heads", 8)),
            "dropout": float(fu.get("dropout", 0.1)),
        },
        head_dropout=float(cfg.get("head_dropout", 0.1)),
        edit_threshold=float(cfg.get("edit_threshold", 0.5)),
        branches=str(cfg.get("branches", "fused")),
        view_precision=_view_precision(cfg.get("view_precision", DEFAULT_PRECISION)),
    )


def _view_precision(value: Any) -> str | None:
    """``model.view_precision``: "bf16" (default), "fp16", "fp32", or "inherit" (the caller's
    autocast, the behaviour before 30 Dec 2026)."""
    return None if value in (None, "inherit") else str(value)
