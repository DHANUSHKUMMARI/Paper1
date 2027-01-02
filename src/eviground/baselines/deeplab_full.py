"""Batch 3 (f): DeepLab v3+ (ResNet-50) retrained on the full training index with matching
EviGround augmentation (ANALYSIS_PLAN, 2 Jan 2027, post hoc).

Reuses the pinned architecture, encoder SHA-256 verification, optimizer schedule, and
sliding-window inference from :mod:`eviground.baselines.deeplab`, while expanding:
1. training rows to **all** ``split == 'train'`` sources (GenImage, SID-Set, DiffSeg30k, COCO);
2. augmentation to :class:`eviground.data.transforms.Augment` (resize, flip, JPEG, blur, noise).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from eviground.data.transforms import Augment, resize_image, resize_mask, scaled_size

CROP = 512
SEED = 42
LABEL = (
    "DeepLab v3+ (ResNet-50), trained on full training index with matching augmentation; "
    "post hoc (Batch 3 f)"
)
KAGGLE_WALL_CAP_H = 10.5
RECIPE = {
    "smp": "0.5.0",
    "encoder": "resnet50",
    "encoder_weights": "smp-hub/resnet50.imagenet@00cb74e366966d59cd9a35af57e618af9f88efe9",
    "encoder_sha256": "5aa23ec5990bd5a0e87f10b8d235217d3a8a3ba55d1bb0284a47aeb006bc911a",
    "crop": CROP,
    "stride": 384,
    "batch": 8,
    "iterations": 20_000,
    "lr": 0.01,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "poly_power": 0.9,
    "seed": SEED,
    "threshold": 0.5,
    "loss": "BCE (padded pixels left out)",
    "train_sources": "all split=='train' sources (GenImage, SID-Set, DiffSeg30k, COCO)",
    "augmentation": (
        "eviground.data.transforms.Augment: resize 0.5-1.5x (p=0.3), hflip (p=0.5), "
        "JPEG 60-100 (p=0.5), blur 0-2 (p=0.2), noise 0-3/255 (p=0.2)"
    ),
    "precision_t4": "float16 autocast + GradScaler (no native bf16 on sm_75)",
}


def full_train_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """All ``split == 'train'`` rows across the full packed shards (no source filtering)."""
    return [r for r in rows if r.get("split") == "train"]


def augment_pair(
    image: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    aug: Augment | None = None,
    crop: int = CROP,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply matching EviGround augmentation (resize, crop/pad, flip, JPEG, blur, noise)."""
    aug = aug or Augment()
    h, w = image.shape[:2]
    scale = aug.scale(rng, w, h, crop)
    if scale != 1.0:
        nw, nh = scaled_size(w, h, scale)
        image = resize_image(image, nw, nh)
        mask = resize_mask(mask, nw, nh)
        h, w = image.shape[:2]

    # Random crop to at most (crop, crop)
    if h > crop:
        y0 = int(rng.integers(0, h - crop + 1))
        image = image[y0 : y0 + crop]
        mask = mask[y0 : y0 + crop]
    if w > crop:
        x0 = int(rng.integers(0, w - crop + 1))
        image = image[:, x0 : x0 + crop]
        mask = mask[:, x0 : x0 + crop]

    image, flipped = aug.photometric(image, rng)
    if flipped:
        mask = mask[:, ::-1]
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)
