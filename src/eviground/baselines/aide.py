"""AIDE (Yan et al., ICLR 2025), released GenImage SD v1.4 weights, not retrained (T1-b).

The model is the authors' ``models.AIDE.AIDE`` from the clone pinned in :mod:`upstream`, built
with ``resnet_path=None`` and ``convnext_path=None`` (no backbone download; open_clip builds an
untrained ConvNeXt-XXL) and then loaded strictly from ``sd14_train.pth`` (``checkpoint["model"]``).
A failed strict load raises: the checkpoint must hold the whole model.

Test preprocessing is the authors' ``TestDataset`` (``data/datasets.py``): ``ToTensor``, the
upstream ``data.dct.DCT_base_Rec_Module`` on the whole image (two lowest- and two
highest-frequency 32-pixel patches), then ``Resize([256, 256])`` and ImageNet normalisation on each
patch and on the image, stacked [min, max, min1, max1, image]. The two torchvision transforms are
restated here so that ``data/datasets.py`` (which needs kornia) is not imported; the resize uses
``antialias=False``, the behaviour of the pinned torchvision 0.12 on tensors. Output: ``softmax``
over 2 logits; index 1 is P(generated).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision import transforms

from eviground.baselines import upstream
from eviground.baselines.wholeimage import ImagePredictor, detection_result

SIZE = 256
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

_TO_TENSOR = transforms.ToTensor()
_TRAIN = transforms.Compose(
    [transforms.Resize([SIZE, SIZE], antialias=False), transforms.Normalize(mean=MEAN, std=STD)]
)


def preprocess(image: np.ndarray, dct: torch.nn.Module) -> torch.Tensor:
    """H x W x 3 uint8 -> 5 x 3 x 256 x 256, as the authors' ``TestDataset``."""
    x = _TO_TENSOR(image)
    views = dct(x)  # x_minmin, x_maxmax, x_minmin1, x_maxmax1
    return torch.stack([_TRAIN(v) for v in views] + [_TRAIN(x)], dim=0)


def build(root: Path | str, weights: Path | str, device: Any) -> tuple[torch.nn.Module, Any]:
    """(model, DCT module) from the pinned clone at ``root``; weights checked, strict load."""
    upstream.check_commit("aide", root)
    upstream.check_weights("aide", weights)
    with upstream.isolated(root, upstream.PINS["aide"]["modules"]):
        from data.dct import DCT_base_Rec_Module
        from models.AIDE import AIDE

        model = AIDE(None, None)
        dct = DCT_base_Rec_Module()
    # the file's hash was checked above; the checkpoint also holds non-tensor training state
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval(), dct.eval()


def predictor(model: torch.nn.Module, dct: torch.nn.Module, device: Any) -> ImagePredictor:
    @torch.no_grad()
    def predict(image: np.ndarray) -> dict[str, Any]:
        x = preprocess(image, dct).unsqueeze(0).to(device)
        return detection_result(torch.softmax(model(x), dim=1)[0, 1].item())

    return predict
