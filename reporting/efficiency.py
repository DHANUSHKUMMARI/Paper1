"""Efficiency-table inputs that need no GPU: FLOPs per tile and parameter counts (notebook 20).

FLOPs are counted with ``torch.utils.flop_counter.FlopCounterMode`` on one forward pass of one
256 x 256 tile (batch 1, eval mode, no gradients), at 2 FLOPs per multiply-add. They depend on the
architecture only, so the network is built from the config without loading a checkpoint; an
image's cost is (its tile count) x (FLOPs per tile). Throughput and peak memory are measured on the
GPU, not here: they come from the Phase C ``timings`` block (and, for the run baselines, from
Tranche 1).
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

TILE = 256
CONVENTION = "torch FlopCounterMode, 2 FLOPs per multiply-add"


def count(model: Any, tile: int = TILE) -> dict[str, Any]:
    """FLOPs of one forward pass on one ``tile`` x ``tile`` image, and the parameter counts."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    model.eval()
    x = torch.zeros(1, 3, tile, tile)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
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
        "params_total": int(sum(p.numel() for p in model.parameters())),
        "params_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "tile": tile,
        "convention": CONVENTION,
    }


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
