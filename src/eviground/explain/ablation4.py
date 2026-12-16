"""Ablation 4: Grad-CAM++ vs the attention-pooling map alpha (ANALYSIS_PLAN, 16 Dec 2026
pre-registration and its clarification of the same day; notebook 27).

alpha is brought to image size and normalised exactly as the Grad-CAM++ map is in notebooks 14 / 15:

- whole image: one map per tile (:func:`gradcam.alpha_map`, bilinear to the tile), stitched with
  :func:`tiles.stitch`, then divided once by the image maximum (:func:`gradcam.tiled_map`);
- randomization tiles: each tile's map divided by its own maximum (``cp5._batch_maps``);
- token deletion: the whole-image map downscaled as a notebook 14 bundle map
  (``evidence._down``, 1/4) and read back on the best tile (``cp5.bundle_tile``), then averaged
  per token (``cp5.token_scores``), as notebook 15 read the Grad-CAM++ and decoder maps.

Nothing here changes CP5: the metrics and thresholds are CP5's (``cp5.map_verdict``,
``cp5.token_deletion_verdict``)."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from eviground.data import tiles
from eviground.explain import cp5, evidence, faithfulness, gradcam

NAME = "alpha"
TOKEN_MAPS = ("decoder", "gradcam", NAME)  # the orders compared in the L4 token-deletion rerun


def tiled_alpha(
    model: torch.nn.Module, image: torch.Tensor, amp: cp5.Amp = cp5._no_amp,
    batch_size: int = tiles.TILE_BATCH,
) -> torch.Tensor:  # fmt: skip
    """alpha over every tile of ``image`` (3, H, W): tile maps stitched, then normalised once by
    the image maximum, as :func:`gradcam.tiled_map`."""
    _, h, w = image.shape
    boxes = tiles.tile_boxes(h, w)
    maps = []
    for i in range(0, len(boxes), batch_size):
        crops = torch.stack([image[:, t:b, le:r] for le, t, r, b in boxes[i : i + batch_size]])
        with amp():
            maps.append(gradcam.alpha_map(model, crops).float())
    return gradcam.normalize(tiles.stitch(torch.cat(maps), boxes, h, w))


def alpha_image(
    model: torch.nn.Module, image: np.ndarray, device: torch.device, amp: cp5.Amp = cp5._no_amp
) -> np.ndarray:
    """:func:`tiled_alpha` of an (H, W, 3) uint8 image, as a float32 array."""
    return tiled_alpha(model, cp5.to_tensor(image, device), amp).cpu().numpy().astype(np.float32)


def batch_alpha(
    model: torch.nn.Module, x: torch.Tensor, amp: cp5.Amp = cp5._no_amp,
    batch: int = tiles.TILE_BATCH,
) -> torch.Tensor:  # fmt: skip
    """alpha of each tile in ``x`` (N, 3, h, w), each divided by its own maximum
    (``cp5._batch_maps``)."""
    out = []
    for i in range(0, x.shape[0], batch):
        with amp():
            out.append(gradcam.alpha_map(model, x[i : i + batch]).float())
    return cp5._norm_each(torch.cat(out)).cpu()


def randomization(
    model: torch.nn.Module,
    tiles_x: torch.Tensor,
    *,
    steps: Sequence[tuple[str, Sequence[str]]] = faithfulness.RANDOMIZATION,
    seed: int = 0,
    amp: cp5.Amp = cp5._no_amp,
    batch: int = tiles.TILE_BATCH,
) -> list[dict[str, Any]]:
    """``cp5.randomization`` for alpha: the same cumulative steps on one deep copy of ``model``,
    randomized with the same seeded generator in the same order, so each step's weights equal
    those notebooks 14 / 15 used for Grad-CAM++ and the decoder. SSIM (the criterion) and
    Spearman per tile against the trained model's map."""
    base = batch_alpha(model, tiles_x, amp, batch)
    work = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    out: list[dict[str, Any]] = []
    for step, names in steps:
        for n in names:
            faithfulness._randomize(getattr(work, n), only_lora=(n == "semantic"), gen=gen)
        cur = batch_alpha(work, tiles_x, amp, batch)
        values = [faithfulness.ssim(base[i], cur[i]) for i in range(len(tiles_x))]
        rho = [cp5.spearman(base[i], cur[i]) for i in range(len(tiles_x))]
        out.append({
            "step": step,
            "ssim_mean": float(np.mean(values)),
            "ssim": values,
            "spearman_mean": float(np.nanmean(rho)) if np.isfinite(rho).any() else None,
            "spearman": rho,
        })  # fmt: skip
    del work
    return out


def bundle_like(m: np.ndarray) -> np.ndarray:
    """A full-size map stored as notebook 14 stored its bundle maps (1/4 resolution, float16)."""
    return evidence._down(m)


def token_orders(
    mask_tile: np.ndarray, maps_small: Mapping[str, np.ndarray], box: Sequence[int]
) -> dict[str, np.ndarray]:
    """The token rankings of the L4 rerun on one best tile: the oracle (true edited share per
    token) and each bundle-format map in ``maps_small`` read back on ``box``
    (``cp5.bundle_tile``)."""
    out = {"oracle": cp5.token_scores(np.asarray(mask_tile, dtype=float))}
    for name, m in maps_small.items():
        out[name] = cp5.token_scores(cp5.bundle_tile(m, box))
    return out


def sanity(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The clarification's stop rule: the L4 oracle AUC must be below the L4 random AUC, by
    notebook 15's validity test (mean lower and one-sided paired Wilcoxon p < 0.01)."""
    v = cp5.token_deletion_verdict(records, maps=TOKEN_MAPS)["validity"]
    return {**v, "stop": not v["valid"]}


def versus_nb15(
    l4: Sequence[Mapping[str, Any]], t4: Sequence[Mapping[str, Any]],
    keys: Sequence[str] = ("token_oracle", "token_random", "token_decoder", "token_gradcam"),
) -> dict[str, Any]:  # fmt: skip
    """The one-line note: per order, the mean L4 - T4 difference of the per-image AUC and the
    largest absolute one, over the images in both (notebook 15's CSV holds the T4 values)."""
    old = {str(r["uid"]): r for r in t4}
    common = [r for r in l4 if str(r["uid"]) in old]
    out: dict[str, Any] = {"images": len(common),
                           "hardware": "L4 bf16 (this run) vs T4 fp16 (notebook 15)"}  # fmt: skip
    for k in keys:
        d = [float(r[k]) - float(old[str(r["uid"])][k]) for r in common]
        out[k] = {"mean_diff": float(np.mean(d)) if d else None,
                  "max_abs_diff": float(np.max(np.abs(d))) if d else None}  # fmt: skip
    return out
