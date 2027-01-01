"""Tiny fake RADAR and Mesorch repositories for the tests and the notebook 46a / 46 dry runs (never
used in a real run). They keep the official module layout, class names and call signatures, so
the adapters, the official RADAR ``infer()`` path and the ``weights_only`` rule are exercised; the
models are untrained but bright pixels score high. :func:`pin` points :data:`stage3b.PINS` at them.
"""

# ruff: noqa: E501 (the fake repositories copy the official scripts' long lines)
from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from eviground.baselines import stage3b, upstream
from eviground.baselines.fake import _repo

RADAR_FILES = {
    "models/__init__.py": "",
    "models/feature_extractor.py": """
        import torch
        class _Patch(torch.nn.Module):   # 14-pixel patches -> embed_dim, bright patches get large features
            def __init__(self):
                super().__init__()
                self.patch_size, self.embed_dim = 14, 16
                self.proj = torch.nn.Conv2d(3, 16, 14, stride=14)
                torch.nn.init.constant_(self.proj.weight, 0.01); torch.nn.init.zeros_(self.proj.bias)
            def forward(self, x):
                return self.proj(x.clamp(min=0)).flatten(2).transpose(1, 2)
        class FeatureExtractor(_Patch):
            pass
        class FeatureExtractorDepth(_Patch):
            pass
    """,
    "models/fuser.py": """
        import torch
        class DoubleCrossAttentionFusion(torch.nn.Module):
            def __init__(self, hidden_dim=768, num_heads=8, dropout=0.1):
                super().__init__()
                self.mix = torch.nn.Linear(2 * hidden_dim, hidden_dim)
            def forward(self, rgb_features, depth_features):
                return self.mix(torch.cat([rgb_features, depth_features], dim=-1))
    """,
    "models/projector.py": """
        import torch
        class SiameseProjector(torch.nn.Module):
            def __init__(self, inner_features=None, act_layer=torch.nn.GELU):
                super().__init__()
                self.inner_features = inner_features
                self.probe = torch.nn.Conv2d(inner_features, 1, kernel_size=3)
            def forward(self, x):
                s = int(x.shape[1] ** 0.5)
                seg = self.probe(x.permute(0, 2, 1).reshape(x.shape[0], self.inner_features, s, s))
                return x, seg
    """,
    "loaders/__init__.py": "",
    "loaders/loader_utils.py": """
        from torchvision import transforms
        class SquarePad:
            def __call__(self, image):
                max_wh = max(image.size)
                p_left, p_top = [(max_wh - s) // 2 for s in image.size]
                p_right, p_bottom = [max_wh - (s + pad) for s, pad in zip(image.size, [p_left, p_top])]
                return transforms.functional.pad(image, (p_left, p_top, p_right, p_bottom), padding_mode='edge')
    """,
    # the official script's steps, call for call (weights_only=False, as upstream; plt.imsave at the end)
    "C_infer_single-image.py": """
        import os, torch, torchvision
        import matplotlib.pyplot as plt
        from PIL import Image
        from models.feature_extractor import FeatureExtractor, FeatureExtractorDepth
        from models.projector import SiameseProjector
        from models.fuser import DoubleCrossAttentionFusion
        from loaders.loader_utils import SquarePad
        def infer(args):
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model_name = f'{args.label}_{args.epochs_no}ep_{args.batch_size}bs'
            rgb_transform = torchvision.transforms.Compose([
                SquarePad(),
                torchvision.transforms.Resize((args.image_size, args.image_size), interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                torchvision.transforms.Lambda(lambda img: img.unsqueeze(0))])
            fe_rgb = FeatureExtractor().to(device).eval()
            fe_depth = FeatureExtractorDepth().to(device).eval()
            fusion_block = DoubleCrossAttentionFusion(hidden_dim=fe_rgb.embed_dim).to(device)
            fusion_block.load_state_dict(torch.load(os.path.join(args.checkpoint_savepath, 'fusion_block_' + model_name + '.pth'), weights_only=False))
            fusion_block.eval()
            projector = SiameseProjector(inner_features=fe_rgb.embed_dim).to(device)
            projector.load_state_dict(torch.load(os.path.join(args.checkpoint_savepath, 'projector_' + model_name + '.pth'), weights_only=False))
            projector.eval()
            rgb_input = Image.open(args.image_path)
            rgb = rgb_transform(rgb_input).to(device)
            with torch.no_grad():
                fused_feat = fusion_block(fe_rgb(rgb), fe_depth(rgb))
                _, segmentation_map = projector(fused_feat)
                segmentation_map = torch.sigmoid(segmentation_map)
                segmentation_map = torch.nn.functional.interpolate(segmentation_map, size=[max(rgb_input.size), max(rgb_input.size)], mode='bilinear').squeeze()
                segmentation_map = torchvision.transforms.functional.center_crop(segmentation_map, rgb_input.size[::-1])
                plt.imsave(args.image_path.replace('.png', '_pred.png'), segmentation_map.cpu().detach().numpy(), cmap='jet')
    """,
}

MESORCH_FILES = {
    "extractor/__init__.py": "",
    "mesorch.py": """
        import torch, torch.nn as nn
        from IMDLBenCo.registry import MODELS
        @MODELS.register_module()
        class MesorchFull(nn.Module):
            def __init__(self, seg_pretrain_path=None, conv_pretrain=False, image_size=512):
                super().__init__()
                self.head = nn.Conv2d(3, 1, 1)
                self.resize = nn.Upsample(size=(image_size, image_size), mode='bilinear', align_corners=True)
                self.loss_fn = nn.BCEWithLogitsLoss()
            def forward(self, image, mask, *args, **kwargs):
                pred_mask = self.resize(self.head(image))
                loss = self.loss_fn(pred_mask, mask)
                return {'backward_loss': loss, 'pred_mask': torch.sigmoid(pred_mask.float()), 'pred_label': None}
    """,
}


def _resize_transform(size: int | None = None):
    """Stands in for IMDL-BenCo's albumentations 'resize' transform in the dry run (no cv2 there);
    without ``size`` it reads the pinned size at each call."""

    def transform(image: np.ndarray, masks: list[np.ndarray]) -> dict[str, Any]:
        side = size or stage3b.PINS["mesorch"]["image_size"]
        img = (
            np.asarray(
                Image.fromarray(image).resize((side, side), Image.BILINEAR), dtype=np.float32
            )
            / 255.0
        )
        img = (img - np.array(stage3b.IMAGENET["mean"])) / np.array(stage3b.IMAGENET["std"])
        resized = [  # masks resized too (nearest), as tensors, like albumentations' ToTensorV2
            torch.from_numpy(
                np.asarray(
                    Image.fromarray(np.asarray(m, dtype=np.float32)).resize(
                        (side, side), Image.NEAREST
                    )
                )
            )
            for m in masks
        ]
        return {
            "image": torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32)),
            "masks": resized,
        }

    return transform


def _states(root: Path, modules: tuple[str, ...], build) -> list[dict[str, Any]]:
    with upstream.isolated(root, modules):
        return build()


def radar(folder: Path) -> tuple[Path, Path, str]:
    """(clone, checkpoint folder, commit) of a fake RADAR (plain state dicts, as the real ones)."""
    root = Path(folder) / "radar"
    example = root / stage3b.PINS["radar"]["example"]
    example.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_example()).save(example)
    commit = _repo(root, RADAR_FILES)

    def build():
        from models.feature_extractor import FeatureExtractor
        from models.fuser import DoubleCrossAttentionFusion
        from models.projector import SiameseProjector

        torch.manual_seed(0)
        dim = FeatureExtractor().embed_dim
        fusion, proj = (
            DoubleCrossAttentionFusion(hidden_dim=dim),
            SiameseProjector(inner_features=dim),
        )
        torch.nn.init.constant_(fusion.mix.weight, 0.05)
        torch.nn.init.zeros_(fusion.mix.bias)
        torch.nn.init.constant_(proj.probe.weight, 0.05)
        torch.nn.init.constant_(proj.probe.bias, -0.2)
        return [fusion.state_dict(), proj.state_dict()]

    fusion, proj = _states(root, stage3b.PINS["radar"]["modules"], build)
    ckpt = Path(folder) / "radar_weights"
    ckpt.mkdir(parents=True, exist_ok=True)
    for state, w in zip((fusion, proj), stage3b.PINS["radar"]["weights"], strict=True):
        torch.save(state, ckpt / w["file"])
    return root, ckpt, commit


def _example() -> np.ndarray:
    """A dark 2048 x 1366 image with a bright block inside the fixed box (the fake 'motorcycle')."""
    a = np.full((1366, 2048, 3), 30, dtype=np.uint8)
    x0, y0, x1, y1 = stage3b.EXAMPLE_BOX
    a[y0 + 60 : y1 - 60, x0 + 60 : x1 - 60] = 235
    return a


def mesorch(folder: Path) -> tuple[Path, Path, str, Any]:
    """(clone, checkpoint, commit, transform) of a fake Mesorch; the checkpoint holds ``model`` and
    an ``args`` Namespace, as IMDL-BenCo's trainer saves them."""
    root = Path(folder) / "mesorch"
    commit = _repo(root, MESORCH_FILES)

    def build():
        stage3b._registry_stub()
        import mesorch as m  # type: ignore[import-not-found]

        net = m.MesorchFull(image_size=stage3b.PINS["mesorch"]["image_size"])
        torch.nn.init.constant_(net.head.weight, 1.0)
        torch.nn.init.constant_(net.head.bias, 0.0)
        return net.state_dict()

    state = _states(root, stage3b.PINS["mesorch"]["modules"], build)
    ckpt = Path(folder) / "mesorch_weights" / stage3b.PINS["mesorch"]["weights"][0]["file"]
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "args": argparse.Namespace(model="Mesorch")}, ckpt)
    return root, ckpt, commit, _resize_transform()


def pin(
    radar_commit: str, radar_ckpt: Path, mesorch_commit: str, mesorch_ckpt: Path, size: int
) -> None:
    """Point the pins at the fakes (byte counts of the fake files; image sizes small for CPU)."""
    r = stage3b.PINS["radar"]
    r.update(
        commit=radar_commit,
        image_size=size,
        weights=[{**w, "bytes": (radar_ckpt / w["file"]).stat().st_size} for w in r["weights"]],
    )
    m = stage3b.PINS["mesorch"]
    m.update(
        commit=mesorch_commit,
        image_size=size,
        weights=[{**m["weights"][0], "bytes": Path(mesorch_ckpt).stat().st_size}],
    )


# ---- the dry-run world of notebooks 46a and 46 ----


def opensdid_world(local: Path, cache: Path, frozen_path: Path, seed: int = 42) -> dict[str, Any]:
    """A tiny opensdid tar and its frozen list (two editors, every cell): partial fakes have a
    bright edited block and a mask; the list is written to ``frozen_path``."""
    from eviground.data import opensdid, testcache

    rng = np.random.default_rng(seed)
    src = Path(local) / "dry_src"
    src.mkdir(parents=True, exist_ok=True)
    rows, items = [], []
    for k, (cell, gen) in enumerate([(c, g) for g in ("sd15", "flux") for c in opensdid.QUOTAS]):
        img = rng.integers(0, 56, (96, 128, 3), dtype=np.uint8)
        key = f"{cell.split('/')[0]}/{gen}/{cell.split('/')[1]}/{k:03d}.png"
        ip = src / f"{k}.png"
        partial = cell == opensdid.PARTIAL_FAKE
        if partial:
            img[24:48, 32:64] = 230
        Image.fromarray(img).save(ip)
        row = {"uid": key, "path": str(ip)}
        it = {
            "key": key,
            "generator": gen,
            "cell": cell,
            "cluster": f"{k:03d}",
            "image_sha256": testcache.sha256_file(ip),
        }
        if partial:
            m = np.zeros((96, 128), np.uint8)
            m[24:48, 32:64] = 255
            mp = src / f"{k}_mask.png"
            Image.fromarray(m, "L").save(mp)
            row["mask_path"], it["mask_sha256"] = str(mp), testcache.sha256_file(mp)
        rows.append(row)
        items.append(it)
    build = Path(local) / "dry_build"
    tar = testcache.publish(testcache.build(rows, "opensdid", build), build, cache, seed=seed)
    frozen = {
        "items": items,
        "list_sha256": opensdid.list_sha256(items),
        "tar": {"name": "opensdid", "tar_sha256": tar["tar_sha256"]},
    }
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    frozen_path.write_text(json.dumps(frozen))
    return frozen


def nb41_world(frozen: Mapping[str, Any], result: Path, logs: Mapping[str, Path]) -> dict[str, str]:
    """Notebook 41's saved records of ours (bf16 and fp32) and its result file, for the partial
    fakes of ``frozen``; returns the SHA-256 of the result file and of each log."""
    from eviground.data import opensdid, testcache

    for name, path in logs.items():
        prec = name.split("_")[1]
        lines = [
            {
                "header": {
                    "frozen_list_sha256": frozen["list_sha256"],
                    "system": name,
                    "network": prec,
                    "views": prec,
                }
            }
        ]
        for i, it in enumerate(it for it in frozen["items"] if it["cell"] == opensdid.PARTIAL_FAKE):
            tp = 600 + 40 * i + (20 if prec == "fp32" else 0)
            lines.append(
                {
                    "uid": it["key"],
                    "cluster": it["cluster"],
                    "generator": it["generator"],
                    "cell": it["cell"],
                    "label": "edited",
                    "counts": {"tp": tp, "fp": 50, "fn": 768 - tp, "tn": 96 * 128 - 768 - 50},
                }
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    files = {k: {"file": p.name, "sha256": testcache.sha256_file(p)} for k, p in logs.items()}
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps({"files": files, "dry_run": True}))
    return {"result": testcache.sha256_file(result), **{k: v["sha256"] for k, v in files.items()}}


def reuse(
    upstream_dir: Path, radar_ckpt: Path, mesorch_ckpt: Path, size: int
) -> tuple[dict[str, Path], Any]:
    """Notebook 46's dry run: the fake repositories notebook 46a's dry run made, pinned again."""
    roots = {n: Path(upstream_dir) / n for n in ("radar", "mesorch")}
    pin(
        upstream.head(roots["radar"]),
        radar_ckpt,
        upstream.head(roots["mesorch"]),
        mesorch_ckpt,
        size,
    )
    return roots, _resize_transform(size)
