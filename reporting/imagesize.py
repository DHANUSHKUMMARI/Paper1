"""Image sizes of the P5 GenImage images, for the AIDE resize-0.5 gap (Dhanush, 17 Dec 2026):
how many images have a side below ``side`` px, and the smallest. Read-only: the images' headers in
the P1 test-set tar on Drive (``testcache`` layout), nothing is decoded or written."""

from __future__ import annotations

import json
import tarfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from reporting import registry

SIDE = 64  # AIDE needs >= 32 px per side after scaling by 0.5


def small_images(tar: Path, manifest: Path, uids: Sequence[str], side: int = SIDE) -> Any:
    """``{"images", "below", "side", "smallest_hw", "seconds", "tar_bytes"}`` or PENDING."""
    tar, manifest = Path(tar), Path(manifest)
    if not tar.is_file() or not manifest.is_file():
        return registry.pending(tar.name, "P1 test-set tar or manifest not found")
    man = json.loads(manifest.read_text())
    if tar.stat().st_size != man.get("tar_bytes"):
        return registry.pending(tar.name, "size differs from its manifest")
    entries = man.get("entries") or {}
    want = {}
    for u in uids:
        if u not in entries:
            return registry.pending(manifest.name, f"uid {u} not in the manifest")
        want[entries[u]["image"]] = u
    t, sizes = time.time(), {}
    with tarfile.open(tar) as tf:
        for m in tf:
            if m.name in want:
                with Image.open(tf.extractfile(m)) as im:  # the header only
                    sizes[want[m.name]] = (int(im.height), int(im.width))
    if len(sizes) != len(want):
        return registry.pending(tar.name, f"{len(want) - len(sizes)} images not in the tar")
    smallest = min(sizes.values(), key=lambda hw: (min(hw), hw[0] * hw[1]))
    return {
        "images": len(sizes),
        "below": sum(min(hw) < side for hw in sizes.values()),
        "side": side,
        "smallest_hw": list(smallest),
        "seconds": round(time.time() - t, 1),
        "tar_bytes": man["tar_bytes"],
    }
