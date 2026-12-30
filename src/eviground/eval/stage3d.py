"""Stage 3d helpers: the OpenSDID scoring session (plan of 30 Dec 2026, PR #230; batch 1).

- :func:`check_staged`: every staged row of the ``opensdid`` tar is in the committed frozen list
  with the same image (and mask) SHA-256, and nothing in the list is missing.
- :func:`opensdid_item`: one OpenSDID image as an :class:`~eviground.eval.tiled.Item`, with the mask
  binarized at > 127 (the plan's rule; DiffSeg30k's mask reader would use > 0).
- :func:`downscaled`: Stage 3a, a whole-image predictor run on an image shrunk to fit a pixel
  limit (aspect kept, even sides), its map resized back to the image; the result carries
  ``scale`` (labelled "downscaled" in every output).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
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


def downscaled(predict: Callable[[np.ndarray], Mapping[str, Any]], max_pixels: int):
    """``predict`` on images shrunk (Lanczos) so that W x H <= ``max_pixels``; the map is resized
    back (bilinear) to the input size. Images already within the limit are passed unchanged."""

    def run(image: np.ndarray) -> dict[str, Any]:
        h, w = image.shape[:2]
        if h * w <= max_pixels:
            return {**predict(image), "scale": 1.0}
        s = (max_pixels / (h * w)) ** 0.5
        nh, nw = max(2, int(h * s) // 2 * 2), max(2, int(w * s) // 2 * 2)  # even sides
        small = np.asarray(Image.fromarray(image).resize((nw, nh), Image.Resampling.LANCZOS))
        res = dict(predict(small))
        if res.get("prob_map") is not None:
            pm = Image.fromarray(np.asarray(res["prob_map"], np.float32), mode="F")
            res["prob_map"] = np.asarray(pm.resize((w, h), Image.Resampling.BILINEAR), np.float32)
        return {**res, "scale": round(s, 6)}

    return run


# ---- the reports' region truth (notebook 37's definitions, 29 Dec 2026 amendment item 2b) ----

MIN_SHARE = 0.001  # a true region has at least 0.1% of the image's pixels
EIGHT = np.ones((3, 3), dtype=int)  # 8-connected components


def _box_counts(box, lab: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    """Mask pixels of each component inside the box, and the box area
    (``verifier.box_inside_fraction``'s rule: the whole box counts, outside the image too)."""
    h, w = lab.shape
    bx0, by0 = int(round(box[0])), int(round(box[1]))
    bx1, by1 = int(round(box[0] + box[2])), int(round(box[1] + box[3]))
    area = (bx1 - bx0) * (by1 - by0)
    x0, y0, x1, y1 = max(0, bx0), max(0, by0), min(w, bx1), min(h, by1)
    if area <= 0 or x1 <= x0 or y1 <= y0:
        return np.zeros(n + 1, dtype=np.int64), max(area, 0)
    return np.bincount(lab[y0:y1, x0:x1].ravel(), minlength=n + 1), area


def true_regions(mask: np.ndarray, regions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """For one edited image: each evidence region's box share inside the whole mask
    (``shares``), and notebook 37's per-component record (``sizes`` of the scored components,
    ``small`` components below :data:`MIN_SHARE`, ``inside``: region id -> share of its box inside
    each scored component). Numbers only; no pixel is kept."""
    from scipy import ndimage

    from eviground.explain import verifier

    mask = np.asarray(mask, dtype=bool)
    lab, n = ndimage.label(mask, structure=EIGHT)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    keep = [k for k in range(n) if sizes[k] >= MIN_SHARE * mask.size]
    shares, inside = {}, {}
    for e in regions:
        cnt, area = _box_counts(e["bbox"], lab, n)
        whole = 0.0 if area <= 0 else float(cnt[1:].sum()) / area
        ref = verifier.box_inside_fraction(e["bbox"], mask)
        if repr(float(ref)) != repr(whole):
            raise ValueError(f"region {e['id']}: component shares do not add up to the mask share")
        shares[e["id"]] = whole
        inside[e["id"]] = [0.0 if area <= 0 else float(cnt[k + 1]) / area for k in keep]
    return {
        "pixels": int(mask.size),
        "mask_share": float(mask.mean()),
        "sizes": [int(sizes[k]) for k in keep],
        "small": int(n - len(keep)),
        "inside": inside,
        "shares": shares,
    }
