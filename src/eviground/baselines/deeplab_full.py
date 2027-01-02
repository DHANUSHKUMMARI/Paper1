"""Batch 3 (f): DeepLab v3+ (ResNet-50) retrained on the full training index with matching
EviGround augmentation (ANALYSIS_PLAN, 2 Jan 2027, post hoc).

Reuses the pinned architecture, encoder SHA-256 verification, optimizer schedule, and
sliding-window inference from :mod:`eviground.baselines.deeplab`, while expanding:
1. training rows to **all** ``split == 'train'`` sources (GenImage, SID-Set, DiffSeg30k, COCO);
2. augmentation to :class:`eviground.data.transforms.Augment` (resize, flip, JPEG, blur, noise).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eviground.data.transforms import Augment, resize_image, resize_mask

CROP = 512
SEED = 42
SHARD_SOURCES = ("coco", "diffseg30k", "genimage", "sidset")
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
        from PIL import Image

        image = np.asarray(resize_image(Image.fromarray(image), scale), dtype=np.uint8)
        mask = resize_mask(mask > 0, scale).astype(mask.dtype)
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


def link_kaggle_shards(input_root: Path | str, dest_dir: Path | str) -> Path:
    """Build a zero-copy ``ShardReader`` directory by symlinking from ``/kaggle/input/``."""
    import os

    src_root = Path(input_root)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    needed = {"_DONE.json", "index.parquet", *SHARD_SOURCES}
    found: dict[str, Path] = {}
    if src_root.is_dir():
        for fname in ("_DONE.json", "index.parquet"):
            hits = sorted(src_root.rglob(fname))
            if hits:
                found[fname] = hits[0]
        for src in SHARD_SOURCES:
            # 1. Explicit <...>/<src>/ directory containing shard-*.tar or shard-* dirs
            for cand in sorted(src_root.rglob(src)):
                if cand.is_dir() and any(cand.glob("shard-*")):
                    found[src] = cand
                    break
            if src not in found:
                # 2. Dataset root whose path includes -<src> with shard-*.tar or shard-* dirs
                for hit in sorted(src_root.rglob("shard-*")):
                    parent = hit.parent
                    if f"-{src}" in str(parent) or parent.name == src:
                        found[src] = parent
                        break
    missing = sorted(needed - set(found))
    if missing:
        sample = [str(p.relative_to(src_root)) for p in sorted(src_root.rglob("*"))[:25]]
        raise FileNotFoundError(
            f"missing Kaggle shard inputs under {src_root}: {missing} | sample={sample}"
        )
    for name, target in found.items():
        link = dest / name
        if link.is_symlink() or link.exists():
            continue
        try:
            os.symlink(target, link, target_is_directory=target.is_dir())
        except OSError:
            import shutil

            if target.is_dir():
                shutil.copytree(target, link)
            else:
                shutil.copy2(target, link)
    return dest


class KaggleShardReader:
    """Drop-in ``ShardReader`` supporting both packed ``.tar`` shards and Kaggle-unpacked
    ``shard-XXXXX/`` directories (created when Kaggle extracts ``-r tar`` datasets)."""

    def __init__(self, shard_dir: Path | str, rows: Sequence[dict[str, Any]] | None = None) -> None:
        from eviground.data import pack

        self.shard_dir = Path(shard_dir)
        self._tar_reader: Any = None
        self.rows = (
            list(rows) if rows is not None else pack.read_index(self.shard_dir / pack.INDEX_FILE)
        )
        # Map (shard_rel, img_offset) -> sequential index i inside shard-XXXXX/
        by_shard: dict[str, list[int]] = {}
        for r in self.rows:
            by_shard.setdefault(str(r["shard"]), []).append(int(r["img_offset"]))
        self._idx_map: dict[tuple[str, int], int] = {}
        for sh, offs in by_shard.items():
            for i, off in enumerate(sorted(set(offs))):
                self._idx_map[(sh, off)] = i

    def _unpacked_dir(self, shard_rel: str) -> Path | None:
        p = self.shard_dir / shard_rel
        if p.is_file():
            return None
        stem_dir = p.with_suffix("")
        return stem_dir if stem_dir.is_dir() else None

    def read(self, e: dict[str, Any], which: str = "img") -> bytes | None:
        off, size = e.get(f"{which}_offset"), e.get(f"{which}_size")
        if off is None or size is None:
            return None
        udir = self._unpacked_dir(str(e["shard"]))
        if udir is None:
            if self._tar_reader is None:
                from eviground.data.datasets import ShardReader

                self._tar_reader = ShardReader(self.shard_dir, rows=self.rows)
            return self._tar_reader.read(e, which)
        idx = self._idx_map[(str(e["shard"]), int(e["img_offset"]))]
        if which == "mask":
            p = udir / f"{idx:06d}.mask.png"
            return p.read_bytes() if p.is_file() else None
        fmt = str(e.get("img_format") or "jpg").lower()
        p = udir / f"{idx:06d}.{fmt}"
        if not p.is_file():
            hits = sorted(udir.glob(f"{idx:06d}.*"))
            hits = [h for h in hits if not h.name.endswith(".mask.png")]
            if not hits:
                raise FileNotFoundError(f"missing unpacked shard image {idx:06d} in {udir}")
            p = hits[0]
        return p.read_bytes()

    def mask(self, e: dict[str, Any]) -> np.ndarray:
        import io

        from PIL import Image

        data = self.read(e, "mask")
        if data is None:
            return np.zeros((int(e["height"]), int(e["width"])), dtype=bool)
        with Image.open(io.BytesIO(data)) as m:
            return np.asarray(m.convert("L")) > 0
