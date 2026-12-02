"""Explicit inputs for the reporting notebooks (docs/ANALYSIS_PLAN.md, section 5).

Files are named, never globbed (``runs/phase_c/`` holds the failed T4 gate attempt of 1 Dec).
Main-table Phase C blocks must share one code hash and one GPU label; a mix is refused, and the
T4 deviation's blocks are never used for results. A missing input becomes ``PENDING``.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

# the 1 Dec T4 attempt (gate FAIL on G3): kept on Drive, reported only in its own labelled table
EXCLUDED_LABELS = frozenset({"T4 fp16, parity failed", "T4 fp32, parity failed"})
PENDING_TEXT = "PENDING"


class RegistryError(ValueError):
    """Inputs that must not be combined in one table."""


def pending(name: str, why: str = "missing") -> dict[str, Any]:
    return {"PENDING": name, "why": why}


def is_pending(x: Any) -> bool:
    return isinstance(x, Mapping) and "PENDING" in x


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hardware(block: Mapping[str, Any]) -> str | None:
    prov = block.get("_provenance") or {}
    return prov.get("hardware_label") or (prov.get("gpu") or {}).get("gpu")


def phase_c_blocks(out_dir: Path, names: Iterable[str]) -> dict[str, Any]:
    """``block_<name>.json`` for each named block, or PENDING (missing, the excluded T4 attempt,
    or no code / hardware provenance). Then one code hash and one hardware label across the
    blocks that remain."""
    out: dict[str, Any] = {}
    for name in names:
        path = Path(out_dir) / f"block_{name}.json"
        if not path.is_file():
            out[name] = pending(path.name)
            continue
        block = json.loads(path.read_text())
        if hardware(block) in EXCLUDED_LABELS:
            out[name] = pending(path.name, f"excluded hardware: {hardware(block)}")
            continue
        if not (block.get("_provenance") or {}).get("code") or hardware(block) is None:
            out[name] = pending(path.name, "incomplete provenance (code or hardware missing)")
            continue
        out[name] = {**block, "_file": str(path), "_sha256": sha256(path)}
    check_consistent({k: v for k, v in out.items() if not is_pending(v)})
    return out


def check_consistent(blocks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any] | None:
    """One code hash and one hardware label across the blocks of a main table."""
    if not blocks:
        return None
    codes = {_code(b) for b in blocks.values()}
    labels = {hardware(b) for b in blocks.values()}
    if len(codes) > 1:
        raise RegistryError(f"blocks from {len(codes)} code versions: {sorted(blocks)}")
    if len(labels) > 1:
        raise RegistryError(f"blocks from several hardware labels {sorted(map(str, labels))}")
    return {"hardware": labels.pop(), "code": json.loads(codes.pop())}


def _code(block: Mapping[str, Any]) -> str:
    return json.dumps((block.get("_provenance") or {}).get("code"), sort_keys=True)


def read_csv(path: Path) -> list[dict[str, str]] | dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return pending(path.name)
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))
