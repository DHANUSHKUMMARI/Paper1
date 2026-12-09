"""TruFor (Guillaro et al., CVPR 2023), released weights, zero-shot (T1-c).

The model is the authors' ``lib.utils.get_model`` (``detconfcmx``) with the configuration
``lib/config/trufor_ph3.yaml`` from the clone pinned in :mod:`upstream`, loaded strictly from
``weights/trufor.pth.tar`` (``checkpoint["state_dict"]``) inside the checked ``TruFor_weights.zip``.
Test protocol of the authors' ``test.py``: the whole image at full resolution, batch 1,
``torch.tensor(rgb.transpose(2, 0, 1), float) / 256.0``; cuDNN set from the config (disabled).
The localization map is ``softmax(pred)[1]``; the image score is ``sigmoid(det)``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from eviground.baselines import upstream
from eviground.baselines.wholeimage import ImagePredictor, localization_result

EXPERIMENT = "trufor_ph3"


def preprocess(image: np.ndarray) -> torch.Tensor:
    """H x W x 3 uint8 -> 1 x 3 x H x W float, as the authors' ``TestDataset``."""
    return torch.tensor(image.transpose(2, 0, 1), dtype=torch.float).unsqueeze(0) / 256.0


def build(root: Path | str, checkpoint: Path | str, device: Any) -> torch.nn.Module:
    """The model from the pinned clone at ``root`` (``TruFor_train_test``) and the extracted
    ``trufor.pth.tar`` (the zip's hash is checked by the caller with ``upstream.check_weights``)."""
    upstream.check_commit("trufor", root)
    root = Path(root)
    with upstream.isolated(root, upstream.PINS["trufor"]["modules"]):
        from lib.config import config
        from lib.utils import get_model

        config.defrost()
        config.merge_from_file(str(root / "lib" / "config" / f"{EXPERIMENT}.yaml"))
        config.merge_from_list(["TEST.MODEL_FILE", str(checkpoint)])
        config.freeze()
        torch.backends.cudnn.benchmark = config.CUDNN.BENCHMARK
        torch.backends.cudnn.deterministic = config.CUDNN.DETERMINISTIC
        torch.backends.cudnn.enabled = config.CUDNN.ENABLED
        model = get_model(config)
        import lib.models.cmx.layer_utils  # noqa: F401  (imported by forward at call time)

        modules = upstream.modules_of(upstream.PINS["trufor"]["modules"])
    ckpt = upstream.load_checkpoint(checkpoint)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.upstream_modules = modules  # the clone's ``lib`` modules, put back around each call
    return model.to(device).eval()


def predictor(model: torch.nn.Module, device: Any) -> ImagePredictor:
    @torch.no_grad()
    def predict(image: np.ndarray) -> dict[str, Any]:
        with upstream.restored(model.upstream_modules):
            pred, _conf, det, _npp = model(preprocess(image).to(device), save_np=False)
        prob_map = F.softmax(torch.squeeze(pred, 0), dim=0)[1].float().cpu().numpy()
        return localization_result(torch.sigmoid(det).item(), prob_map)

    return predict


def blank_fits(model: torch.nn.Module, device: Any) -> Callable[[int], bool]:
    """``fits(side)``: the model runs on a blank side x side image on ``device`` without running
    out of memory (for :func:`eviground.baselines.budget.calibrate`, before any image is scored)."""
    predict = predictor(model, device)

    def fits(side: int) -> bool:
        try:
            predict(np.zeros((side, side, 3), np.uint8))
            return True
        except torch.OutOfMemoryError:
            return False
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return fits
