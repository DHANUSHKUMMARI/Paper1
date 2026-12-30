"""Image sizes TruFor can score on one GPU (T1-c rerun, Dhanush, 9 Dec 2026).

TruFor's test protocol runs the whole image at full resolution and never resizes it, so its memory
grows with the pixel count (run 3 of notebook 24b: P3 and P3b stopped on CUDA out-of-memory; one
P3b image asked for 77.58 GiB). Resizing would destroy the noise traces TruFor relies on, so the
images that cannot fit are skipped, never resized, and every skip is listed with its size.

The pixel limit is fixed **before any image is scored**: the largest blank square the model runs
on, measured on the session's GPU, times ``MARGIN``; it is applied to W x H whatever the aspect
ratio. It never depends on a result.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

MARGIN = 0.9  # Dhanush, 9 Dec 2026: the limit is 0.9 x the measured maximum pixel count


def header_size(path: Path | str) -> tuple[int, int]:
    """(H, W) from the image header; the pixels are not decoded."""
    with Image.open(path) as im:
        w, h = im.size
    return h, w


def calibrate(fits: Callable[[int], bool], lo: int, hi: int, step: int) -> dict[str, Any]:
    """The largest square side, a multiple of ``step`` in ``[lo, hi]``, for which ``fits(side)``
    holds (a binary search: ``fits`` is assumed monotone). ``fits`` runs the model on a blank
    side x side image and returns False on out-of-memory. Raises if even ``lo`` does not fit."""
    if lo % step or hi % step or lo > hi:
        raise ValueError(f"lo {lo} and hi {hi} must be multiples of step {step}, lo <= hi")
    tried: list[dict[str, Any]] = []

    def check(side: int) -> bool:
        ok = bool(fits(side))
        tried.append({"side": side, "pixels": side * side, "fits": ok})
        return ok

    if not check(lo):
        raise RuntimeError(f"a blank {lo} x {lo} image does not fit; nothing can be scored")
    a, b = lo // step, hi // step  # a fits; search the largest fitting multiple in [a, b]
    if check(b * step):
        a = b
    while b - a > 1:
        mid = (a + b) // 2
        if check(mid * step):
            a = mid
        else:
            b = mid
    side = a * step
    return {"side": side, "max_pixels": side * side, "margin": MARGIN,
            "pixel_limit": math.floor(MARGIN * side * side), "lo": lo, "hi": hi, "step": step,
            "tried": tried}  # fmt: skip


def split_by_size(
    rows: Iterable[Mapping[str, Any]],
    limit: int,
    size: Callable[[str], tuple[int, int]] = header_size,
) -> tuple[list[Mapping[str, Any]], list[dict[str, Any]], dict[str, tuple[int, int]]]:
    """Rows whose W x H is at most ``limit`` (kept, in order), the skipped ones (uid, h, w,
    pixels), and every row's (H, W)."""
    keep: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    sizes: dict[str, tuple[int, int]] = {}
    for r in rows:
        uid = str(r["uid"])
        h, w = size(r["path"])
        sizes[uid] = (h, w)
        if h * w <= limit:
            keep.append(r)
        else:
            skipped.append({"uid": uid, "h": h, "w": w, "pixels": h * w})
    return keep, skipped, sizes


def coverage(total: int, scored: Sequence[str], size_skips: Sequence[Mapping[str, Any]],
             oom_skips: Sequence[Mapping[str, Any]], limit: int) -> dict[str, Any]:  # fmt: skip
    """``n scored / N`` and the two kinds of skip, listed apart."""
    return {
        "total": total,
        "scored": len(scored),
        "scored_share": len(scored) / total if total else None,
        "pixel_limit": limit,
        "skipped_size": list(size_skips),
        "skipped_oom": list(oom_skips),
    }


def downscaled(predict: Callable[[Any], Mapping[str, Any]], max_pixels: int):
    """``predict`` on images shrunk (Lanczos, aspect kept, even sides) so that W x H <=
    ``max_pixels``; the map is resized back (bilinear) to the input size. The result carries
    ``scale`` (1.0 for an image already within the limit, passed unchanged). For the images a
    baseline skipped for size, reported as "downscaled" and never merged with the others."""
    import numpy as np

    def run(image: Any) -> dict[str, Any]:
        h, w = image.shape[:2]
        if h * w <= max_pixels:
            return {**predict(image), "scale": 1.0}
        s = math.sqrt(max_pixels / (h * w))
        nh, nw = max(2, int(h * s) // 2 * 2), max(2, int(w * s) // 2 * 2)
        small = np.asarray(Image.fromarray(image).resize((nw, nh), Image.Resampling.LANCZOS))
        res = dict(predict(small))
        if res.get("prob_map") is not None:
            pm = Image.fromarray(np.asarray(res["prob_map"], np.float32), mode="F")
            res["prob_map"] = np.asarray(pm.resize((w, h), Image.Resampling.BILINEAR), np.float32)
        return {**res, "scale": round(s, 6)}

    return run
