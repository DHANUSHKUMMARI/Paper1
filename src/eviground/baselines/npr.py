"""NPR (Tan et al., CVPR 2024), released GenImage SD v1.4 weights, not retrained (T1-b).

The model is the authors' ``networks.resnet.resnet50(num_classes=1)`` from the clone pinned in
:mod:`upstream`. Test preprocessing is the GenImage protocol of the authors' README at the pinned
commit: "translate and duplicate" in place of resize (an image smaller than 224 on a side is tiled
up to it), center crop 224 (``no_crop`` False), ``ToTensor`` and ImageNet normalisation. The
output is a logit; ``sigmoid`` is P(generated) (``validate.py``).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from eviground.baselines import upstream
from eviground.baselines.wholeimage import ImagePredictor, detection_result

CROP = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def translate_duplicate(img: Image.Image, crop: int = CROP) -> Image.Image:
    """The README's ``translate_duplicate`` (commit 781ced3), unchanged in behaviour."""
    if min(img.size) >= crop:
        return img
    width, height = img.size
    new = Image.new("RGB", (width * math.ceil(crop / width), height * math.ceil(crop / height)))
    for i in range(0, new.size[0], width):
        for j in range(0, new.size[1], height):
            new.paste(img, (i, j))
    return new


_TRANSFORM = transforms.Compose(
    [
        transforms.Lambda(translate_duplicate),
        transforms.CenterCrop(CROP),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ]
)


def preprocess(image: np.ndarray) -> torch.Tensor:
    """H x W x 3 uint8 -> 3 x 224 x 224 float, as the authors' GenImage test loader."""
    return _TRANSFORM(Image.fromarray(image).convert("RGB"))


def build(root: Path | str, weights: Path | str, device: Any) -> torch.nn.Module:
    """The model from the pinned clone at ``root``, weights checked and loaded strictly."""
    upstream.check_commit("npr", root)
    upstream.check_weights("npr", weights)
    with upstream.isolated(root, upstream.PINS["npr"]["modules"]):
        from networks.resnet import resnet50

        model = resnet50(num_classes=1)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]  # validate.py's layout; test.py loads the raw state dict
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def predictor(model: torch.nn.Module, device: Any) -> ImagePredictor:
    @torch.no_grad()
    def predict(image: np.ndarray) -> dict[str, Any]:
        x = preprocess(image).unsqueeze(0).to(device)
        return detection_result(torch.sigmoid(model(x)).flatten()[0].item())

    return predict
