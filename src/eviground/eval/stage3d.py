"""Stage 3d helpers: the OpenSDID scoring session (plan of 30 Dec 2026, PR #230; batch 1).

- :func:`check_staged`: every staged row of the ``opensdid`` tar is in the committed frozen list
  with the same image (and mask) SHA-256, and nothing in the list is missing.
- :func:`opensdid_item`: one OpenSDID image as an :class:`~eviground.eval.tiled.Item`, with the mask
  binarized at > 127 (the plan's rule; DiffSeg30k's mask reader would use > 0).
- :class:`ResumableLog`: one system's per-image records on Drive, appended as they are made; a
  restart resumes on the same frozen list and refuses records made from another.
- :func:`view_check`: fixed bf16 views against views inherited under a bf16 autocast (bit-identity
  gate before scoring), and the largest CPU-to-device difference of the views (information).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from eviground.data import opensdid
from eviground.eval.tiled import Item

LABELS = {opensdid.PARTIAL_FAKE: "edited", opensdid.ENTIRE_FAKE: "generated",
          opensdid.PARTIAL_REAL: "real"}  # fmt: skip


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_staged(
    rows: Sequence[Mapping[str, Any]], frozen: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The staged rows, each joined with its frozen-list entry; raises on any mismatch."""
    items = {r["key"]: r for r in frozen["items"]}
    if opensdid.list_sha256(frozen["items"]) != frozen["list_sha256"]:
        raise ValueError("the frozen list does not match its own list_sha256")
    out, seen = [], set()
    for r in rows:
        f = items.get(r["uid"])
        if f is None:
            raise ValueError(f"staged image {r['uid']} is not in the frozen list")
        if _sha(r["path"]) != f["image_sha256"]:
            raise ValueError(f"{r['uid']}: image differs from the frozen list")
        if f.get("mask_sha256") and (
            not r.get("mask_path") or _sha(r["mask_path"]) != f["mask_sha256"]
        ):
            raise ValueError(f"{r['uid']}: mask differs from the frozen list")
        seen.add(r["uid"])
        out.append({**r, "generator": f["generator"], "cell": f["cell"], "cluster": f["cluster"],
                    "label": LABELS[f["cell"]], "source": "opensdid"})  # fmt: skip
    if missing := sorted(set(items) - seen):
        raise ValueError(f"{len(missing)} frozen images were not staged, e.g. {missing[0]}")
    return out


def opensdid_item(row: Mapping[str, Any]) -> Item:
    with Image.open(row["path"]) as im:
        image = np.asarray(im.convert("RGB"))
    mask = None
    if row.get("mask_path"):
        with Image.open(row["mask_path"]) as m:
            mask = np.asarray(m.convert("L")) > opensdid.MASK_THRESHOLD
        if mask.shape != image.shape[:2]:
            raise ValueError(f"{row['uid']}: mask {mask.shape} for image {image.shape[:2]}")
    meta = {k: row.get(k) for k in ("label", "generator", "cell", "cluster", "source")}
    return Item(row["uid"], image, mask, None, meta)


# ---- per-system logs and the view check (ANALYSIS_PLAN, 30 Dec 2026 night) ----


class ResumableLog:
    """``path``: JSON lines, the first a header (frozen list, system, precisions). Records are
    appended as they are made; on a restart :attr:`done` holds the uids already written. A file
    made from another frozen list, system or precision is refused (nothing is mixed)."""

    def __init__(self, path: Path | str, header: Mapping[str, Any]) -> None:
        self.path, self.header = Path(path), dict(header)
        self.records: list[dict[str, Any]] = []
        if self.path.is_file():
            lines = [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]
            if not lines or lines[0].get("header") != self.header:
                raise ValueError(f"{self.path.name} was made from other inputs: move it aside")
            self.records = lines[1:]
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"header": self.header}) + "\n")

    @property
    def done(self) -> set[str]:
        return {r["uid"] for r in self.records}

    def add(self, records: Iterable[Mapping[str, Any]]) -> None:
        new = [dict(r) for r in records]
        with open(self.path, "a") as fh:
            for r in new:
                fh.write(json.dumps(r, default=str) + "\n")
        self.records += new


def view_check(views: Any, images: Sequence[Any], device: Any) -> dict[str, Any]:
    """``views``: a ``ForensicViews``; ``images``: float (3, H, W) tensors in [0, 1]. Gate: the
    fixed bf16 views equal the views inherited under a bf16 autocast, bit for bit. Information:
    the largest |CPU - device| of the fixed bf16 views, per view."""
    import torch

    saved = views.eval_precision
    out: dict[str, Any] = {"images": len(images), "identical": True, "cpu_vs_device_max_abs": {}}
    try:
        for img in images:
            x = img.unsqueeze(0).to(device)
            views.eval_precision = "bf16"
            fixed = views(x)
            views.eval_precision = "inherit"
            with torch.autocast(device.type, dtype=torch.bfloat16):
                inherited = {k: t.float() for k, t in views(x).items()}
            out["identical"] &= all(torch.equal(fixed[k], inherited[k]) for k in fixed)
            views.eval_precision = "bf16"
            cpu = views.to("cpu")(img.unsqueeze(0).cpu())
            views.to(device)
            for k in fixed:
                d = float((fixed[k].cpu() - cpu[k]).abs().max())
                out["cpu_vs_device_max_abs"][k] = max(out["cpu_vs_device_max_abs"].get(k, 0.0), d)
    finally:
        views.eval_precision = saved
    return out
