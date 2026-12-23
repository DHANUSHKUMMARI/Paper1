"""R2: DeepLab v3+ trained by us on our DiffSeg30k training split (post hoc; ANALYSIS_PLAN amendment
of 23 Dec 2026). The DiffSeg30k paper's binary localization baseline (arXiv 2511.19111v3, Table 4),
retrained so that it sees exactly the localization images our unified model trains on and is
scored on exactly our P2 and P3 images.

- **Model:** ``segmentation_models_pytorch`` DeepLab v3+, ResNet-50 encoder with ImageNet weights
  (Hugging Face ``smp-hub/resnet50.imagenet`` at a pinned revision; the encoder state's SHA-256 is
  checked after loading), one output logit.
- **Training rows:** the training split of our shards, DiffSeg30k (edited by the six training
  editors, plus its unedited images) and the COCO negatives; masks as packed (1-bit).
- **Recipe (fixed before any run):** random 512 x 512 crops (zero-padded when the image is smaller;
  padded pixels are left out of the loss), horizontal flip, BCE; SGD lr 0.01, momentum 0.9, weight
  decay 5e-4, poly decay with power 0.9; batch 8; 20,000 iterations; bfloat16 autocast on the GPU;
  seed 42. The last iteration is the model: nothing is chosen on validation or test data.
- **Inference:** sliding 512 x 512 windows with stride 384 at the original resolution (zero-padded
  to at least 512), logits averaged where windows overlap; a pixel is edited at sigmoid >= 0.5. The
  image label follows the DiffSeg30k paper's rule (edited if at least 1% of the pixels are marked);
  it is descriptive only: R2 compares pixel metrics.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from eviground.baselines import wholeimage

SMP_VERSION = "0.5.0"
ENCODER = "resnet50"
ENCODER_REPO = "smp-hub/resnet50.imagenet"
ENCODER_REVISION = "00cb74e366966d59cd9a35af57e618af9f88efe9"
ENCODER_SHA256 = "5aa23ec5990bd5a0e87f10b8d235217d3a8a3ba55d1bb0284a47aeb006bc911a"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

CROP = 512
STRIDE = 384
BATCH = 8
ITERATIONS = 20_000
LR, MOMENTUM, WEIGHT_DECAY, POLY_POWER = 0.01, 0.9, 5e-4, 0.9
SEED = 42
THRESHOLD = 0.5
IMAGE_RULE_SHARE = 0.01  # the DiffSeg30k paper's image-level rule (descriptive only)
TRAIN_SOURCES = ("diffseg30k", "coco")
LABEL = "DeepLab v3+ (ResNet-50), trained by us on our DiffSeg30k training split; post hoc (R2)"
RECIPE = {
    "smp": SMP_VERSION,
    "encoder": ENCODER,
    "encoder_weights": f"{ENCODER_REPO}@{ENCODER_REVISION}",
    "encoder_sha256": ENCODER_SHA256,
    "crop": CROP,
    "stride": STRIDE,
    "batch": BATCH,
    "iterations": ITERATIONS,
    "lr": LR,
    "momentum": MOMENTUM,
    "weight_decay": WEIGHT_DECAY,
    "poly_power": POLY_POWER,
    "seed": SEED,
    "threshold": THRESHOLD,
    "loss": "BCE (padded pixels left out)",
    "augmentation": "random 512 crop, horizontal flip",
    "train_sources": list(TRAIN_SOURCES),
}


class EncoderMismatch(RuntimeError):
    pass


def build(*, pretrained: bool = True, seed: int = SEED) -> torch.nn.Module:
    """DeepLab v3+ with one logit; with ``pretrained`` the ImageNet encoder is loaded at the pinned
    revision and its state hash checked. The RNG is seeded with ``seed`` first, so the randomly
    initialized decoder and head are the same in every fresh run (Codex on #167)."""
    import segmentation_models_pytorch as smp

    torch.manual_seed(seed)

    if pretrained:
        from segmentation_models_pytorch.encoders import encoders

        pin = encoders[ENCODER]["pretrained_settings"]["imagenet"]
        if pin.get("revision") != ENCODER_REVISION or pin.get("repo_id") != ENCODER_REPO:
            raise EncoderMismatch(
                f"smp {smp.__version__} pins {pin}, expected {ENCODER_REPO}@{ENCODER_REVISION}"
            )
    model = smp.DeepLabV3Plus(
        encoder_name=ENCODER, encoder_weights="imagenet" if pretrained else None, classes=1
    )
    if pretrained and encoder_sha256(model) != ENCODER_SHA256:
        raise EncoderMismatch("the ImageNet encoder weights differ from the pinned ones: stop")
    return model


def encoder_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.encoder.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def state_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The training rows R2 uses: our training split, DiffSeg30k and the COCO negatives."""
    return [r for r in rows if r["split"] == "train" and r["source"] in TRAIN_SOURCES]


def normalize(x: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) in [0, 1] -> ImageNet-normalized."""
    mean = torch.tensor(MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def _decode(data: bytes, mode: str) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert(mode))


def crop_sample(
    image: np.ndarray, mask: np.ndarray, rng: np.random.Generator, crop: int = CROP
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One training crop: (crop, crop, 3) uint8 image, (crop, crop) float mask, (crop, crop) valid
    weight (0 on padding). Smaller images are zero-padded at the bottom and right."""
    h, w = mask.shape
    top = int(rng.integers(0, max(h - crop, 0) + 1))
    left = int(rng.integers(0, max(w - crop, 0) + 1))
    img = np.zeros((crop, crop, 3), np.uint8)
    msk = np.zeros((crop, crop), np.float32)
    valid = np.zeros((crop, crop), np.float32)
    ch, cw = min(crop, h), min(crop, w)
    img[:ch, :cw] = image[top : top + ch, left : left + cw]
    msk[:ch, :cw] = mask[top : top + ch, left : left + cw]
    valid[:ch, :cw] = 1.0
    if rng.random() < 0.5:
        img, msk, valid = img[:, ::-1], msk[:, ::-1], valid[:, ::-1]
    return np.ascontiguousarray(img), np.ascontiguousarray(msk), np.ascontiguousarray(valid)


class CropDataset(torch.utils.data.Dataset):
    """Item ``k`` is fixed by (seed, k): the row drawn uniformly over the training rows, the crop
    and the flip. ``reader`` is an :class:`eviground.data.datasets.ShardReader`."""

    def __init__(
        self,
        reader: Any,
        rows: Sequence[Mapping[str, Any]],
        n: int,
        seed: int = SEED,
        start: int = 0,
        crop: int = CROP,
    ) -> None:
        if not rows:
            raise ValueError("no training rows")
        self.reader, self.rows, self.n, self.seed, self.start, self.crop = (
            reader,
            list(rows),
            int(n),
            int(seed),
            int(start),
            int(crop),
        )

    def __len__(self) -> int:
        return self.n - self.start

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        k = self.start + int(i)
        rng = np.random.default_rng([self.seed, k])
        e = self.rows[int(rng.integers(0, len(self.rows)))]
        image = _decode(self.reader.read(e), "RGB")
        mask = self.reader.mask(e).astype(np.float32)
        img, msk, valid = crop_sample(image, mask, rng, self.crop)
        return {
            "image": torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
            "mask": torch.from_numpy(msk)[None],
            "valid": torch.from_numpy(valid)[None],
        }


def poly_lr(it: int, total: int = ITERATIONS, base: float = LR, power: float = POLY_POWER) -> float:
    return base * (1.0 - min(it, total) / total) ** power


def optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)


def loss_fn(logits: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    per_pixel = F.binary_cross_entropy_with_logits(logits.float(), mask, reduction="none")
    return (per_pixel * valid).sum() / valid.sum().clamp_min(1.0)


def train_step(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    batch: Mapping[str, torch.Tensor],
    it: int,
    device: torch.device,
    total: int = ITERATIONS,
) -> float:
    """One SGD step at iteration ``it`` (0-based; the poly lr is set first)."""
    for g in opt.param_groups:
        g["lr"] = poly_lr(it, total)
    x = normalize(batch["image"].to(device))
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(x)
    loss = loss_fn(logits, batch["mask"].to(device), batch["valid"].to(device))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach())


def windows(n: int, crop: int = CROP, stride: int = STRIDE) -> list[int]:
    """Window starts along one side of length ``n`` (n >= crop): every ``stride``, the last one
    aligned to the end, so the windows cover the side."""
    starts = list(range(0, n - crop + 1, stride))
    if starts[-1] != n - crop:
        starts.append(n - crop)
    return starts


@torch.no_grad()
def slide_probs(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    crop: int = CROP,
    stride: int = STRIDE,
) -> np.ndarray:
    """H x W edited probability of one H x W x 3 uint8 image (eval mode)."""
    h, w = image.shape[:2]
    x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()[None] / 255.0
    ph, pw = max(h, crop), max(w, crop)
    x = F.pad(x, (0, pw - w, 0, ph - h))
    x = normalize(x).to(device)
    acc = torch.zeros((1, 1, ph, pw), device=device)
    cnt = torch.zeros((1, 1, ph, pw), device=device)
    for top in windows(ph, crop, stride):
        for left in windows(pw, crop, stride):
            tile = x[:, :, top : top + crop, left : left + crop]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(tile)
            acc[:, :, top : top + crop, left : left + crop] += logits.float()
            cnt[:, :, top : top + crop, left : left + crop] += 1
    return torch.sigmoid(acc / cnt)[0, 0, :h, :w].cpu().numpy()


def result(prob_map: np.ndarray) -> dict[str, Any]:
    """The whole-image record: the map, P(edited) = its maximum, and the paper's image rule."""
    share = float((prob_map >= THRESHOLD).mean())
    p = float(prob_map.max())
    return {
        "probs": {"real": 1.0 - p, "generated": 0.0, "edited": p},
        "label": "edited" if share >= IMAGE_RULE_SHARE else "real",
        "prob_map": np.asarray(prob_map, dtype=np.float32),
    }


def predictor(model: torch.nn.Module, device: torch.device) -> wholeimage.ImagePredictor:
    model.eval()

    def predict(image: np.ndarray) -> Mapping[str, Any]:
        return result(slide_probs(model, image, device))

    return predict


def batches(
    ds: CropDataset, batch: int = BATCH, workers: int = 0
) -> Iterator[dict[str, torch.Tensor]]:
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch,
        shuffle=False,
        num_workers=workers,
        drop_last=False,
        persistent_workers=workers > 0,
    )
    yield from loader


def projected_cu(
    seconds_per_it: float, iterations_left: int, score_cu: float, rate: float
) -> float:
    """CU still needed: the remaining iterations at the measured speed plus the scoring estimate."""
    return seconds_per_it * iterations_left / 3600.0 * rate + score_cu


def run_training(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    ds_factory: Callable[[int], CropDataset],
    start: int,
    device: torch.device,
    *,
    total: int = ITERATIONS,
    should_stop: Callable[[int], bool] = lambda it: False,
    on_iteration: Callable[[int, float], None] = lambda it, loss: None,
    batch: int = BATCH,
    workers: int = 0,
) -> int:
    """Iterations ``start`` .. ``total - 1``; returns the next iteration (``total`` when done).
    ``should_stop(it)`` is asked before each iteration (deadline, checkpoint and projection
    checks live in the caller)."""
    model.train()
    it = start
    for b in batches(ds_factory(start), batch, workers):
        if it >= total or should_stop(it):
            break
        on_iteration(it, train_step(model, opt, b, it, device, total))
        it += 1
    return it
