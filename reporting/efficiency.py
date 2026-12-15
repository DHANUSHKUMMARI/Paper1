"""Efficiency-table inputs that need no GPU: FLOPs per tile and parameter counts (notebook 20).

FLOPs are counted with ``torch.utils.flop_counter.FlopCounterMode`` on one forward pass of one
256 x 256 tile (batch 1, eval mode, no gradients), at 2 FLOPs per multiply-add. They depend on the
architecture only, so the network is built from the config without loading a checkpoint; an
image's cost is (its tile count) x (FLOPs per tile). Throughput and peak memory are measured on the
GPU, not here: they come from the Phase C ``timings`` block (and, for the run baselines, from
Tranche 1).

The baselines (notebook 20b) are counted with the same counter on the inputs their adapters feed
them (:func:`count_call`); :data:`NOT_COUNTED` lists what the counter leaves out.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

TILE = 256
CONVENTION = "torch FlopCounterMode, 2 FLOPs per multiply-add"


def _counter(fn: Callable[[], Any]) -> Any:
    """The ``FlopCounterMode`` after one call ``fn()`` with no gradients."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn()
    return fc


def _params(model: Any) -> dict[str, int]:
    return {
        "params_total": int(sum(p.numel() for p in model.parameters())),
        "params_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }


def count_call(fn: Callable[[], Any], model: Any, inputs: str) -> dict[str, Any]:
    """FLOPs of one call ``fn()`` (no gradients) and ``model``'s parameter counts. ``inputs``
    names what ``fn`` feeds the model (e.g. ``"1 x 3 x 224 x 224"``)."""
    total = int(_counter(fn).get_total_flops())
    return {"flops": total, "gflops": total / 1e9, "inputs": inputs, **_params(model),
            "convention": CONVENTION}  # fmt: skip


def count(model: Any, tile: int = TILE) -> dict[str, Any]:
    """FLOPs of one forward pass on one ``tile`` x ``tile`` image, and the parameter counts."""
    import torch

    model.eval()
    x = torch.zeros(1, 3, tile, tile)
    fc = _counter(lambda: model(x))
    total = int(fc.get_total_flops())
    by_module = {
        str(k): int(sum(v.values()))
        for k, v in fc.get_flop_counts().items()
        if k != "Global" and str(k).count(".") == 1  # top-level children of the model
    }
    return {
        "flops_per_tile": total,
        "gflops_per_tile": total / 1e9,
        "by_module": dict(sorted(by_module.items())),
        **_params(model),
        "tile": tile,
        "convention": CONVENTION,
    }


def per_image(gflops_per_tile: float, tiles: int, images: int) -> float:
    """Our GFLOPs per image over a scored set: every tile costs the same, so the set's total
    (``tiles`` x ``gflops_per_tile``) over its ``images``."""
    if images <= 0:
        raise ValueError("per_image needs at least one image")
    return gflops_per_tile * tiles / images


# Baselines (notebook 20b): what FlopCounterMode counts and what it does not
NOT_COUNTED = (
    "elementwise ops, normalisation, activations, pooling and resampling inside forward; and all "
    "work outside forward (preprocessing: NPR's translate-and-duplicate and crop, AIDE's DCT "
    "views, TruFor's scaling)"
)


PROVENANCE = ("utc", "git_commit")


def write(path: Path, models: dict[str, dict[str, Any]], extra: dict[str, Any]) -> Path:
    """``efficiency_flops.json``: one ``count`` per model name, with provenance in ``extra``.

    Written only when its values change (Dhanush, 15 Dec 2026): when ``path`` already holds a file
    whose every field except ``PROVENANCE`` (``utc``, ``git_commit``) equals the new record exactly
    (parsed JSON, no tolerance), the file is kept byte for byte, so its SHA-256 in RESULTS does not
    change on a rerun. Its ``utc`` and ``git_commit`` then name the run that wrote these values. A
    missing or unreadable file is written."""
    rec = {
        "models": models,
        **extra,
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    path = Path(path)
    if _values(_read(path)) == _values(json.loads(json.dumps(rec))):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1))
    return path


def write_baselines(path: Path, models: dict[str, dict[str, Any]], extra: dict[str, Any]) -> Path:
    """``efficiency_baseline_flops.json`` (notebook 20b): one :func:`count_call` record per baseline
    and input, with the same rule as :func:`write` (kept byte for byte when only ``utc`` or
    ``git_commit`` would change)."""
    return write(path, models, {"not_counted": NOT_COUNTED, **extra})


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _values(rec: Any) -> Any:
    """A record without its provenance keys; ``None`` for anything that is not a record."""
    if not isinstance(rec, dict):
        return None
    return {k: v for k, v in rec.items() if k not in PROVENANCE}
