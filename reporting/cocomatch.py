"""Notebook 29: find the COCO 2014 photo behind a DiffSeg30k real-base image by unedited pixels.

DiffSeg30k publishes no COCO ids (its files are sequential numbers). Its paper (arXiv:2511.19111v3,
"Editing data preparation") says real bases are COCO 2014 photos, resized so the shorter side is
1024 and centre-cropped to 1024 x 1024, and that pixels outside the edit mask stay unchanged.

Dhanush, 17 Dec 2026: match on unedited pixels only (the ground-truth edit mask is masked out),
downscaled, with a metric and thresholds fixed in code before the run; accept only a unique best
match with a clear margin over the second best, otherwise "licence unknown" (excluded). Nothing
here reads IoU.

Method (fixed before the run):
- every COCO image: centre square crop (the paper's crop, before its resize), then area-averaged
  to ``FINE`` x ``FINE`` and ``COARSE`` x ``COARSE`` (RGB, float32);
- every DiffSeg30k image: area-averaged to the same grids; a cell counts only if no pixel in it or
  in its 8 neighbours is edited (one cell of margin for blending at the mask edge);
- coarse search over all of COCO on the clean coarse cells -> the ``TOP_K`` nearest, then the
  mean absolute difference (0-255 scale) on the clean fine cells;
- verdict: ``unique`` when best <= ``MAX_MAD`` and second best >= best + ``MARGIN``; ``ambiguous``
  when best <= ``MAX_MAD`` but the margin fails; ``no_match`` when best > ``MAX_MAD``;
  ``too_few_unedited`` when under ``MIN_CLEAN`` of the fine cells (or under ``MIN_CLEAN_COARSE``
  coarse cells) are clean.
"""

from __future__ import annotations

import hashlib
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

FINE = 64
COARSE = 16
TOP_K = 50
MAX_MAD = 8.0  # mean absolute difference, 0-255, on clean fine cells
MARGIN = 10.0  # second best must be at least this much worse
MIN_CLEAN = 0.15  # share of fine cells that must be clean
MIN_CLEAN_COARSE = 8  # clean coarse cells needed for the coarse search
VERDICTS = ("unique", "ambiguous", "no_match", "too_few_unedited")

# COCO 2014: the official zips (images.cocodataset.org is the S3 bucket of that name), fetched
# over https by the bucket's path-style address on s3.amazonaws.com. https://images.cocodataset.org
# failed certificate verification on Colab (wget exit 5, notebook 29 run of 17 Dec 2026): the
# certificate does not cover that dotted host name; the path-style address has a valid one. COCO
# publishes no checksums: each zip is CRC-tested, its members counted and its SHA-256 recorded in
# the figures manifest (as the val2017 download).
_COCO_S3 = "https://s3.amazonaws.com/images.cocodataset.org"
COCO2014 = {
    "train2014.zip": {
        "url": f"{_COCO_S3}/zips/train2014.zip",
        "prefix": "train2014/",
        "count": 82_783,
    },
    "val2014.zip": {
        "url": f"{_COCO_S3}/zips/val2014.zip",
        "prefix": "val2014/",
        "count": 40_504,
    },
    "annotations_trainval2014.zip": {
        "url": f"{_COCO_S3}/annotations/annotations_trainval2014.zip",
        "required": ("annotations/captions_train2014.json", "annotations/captions_val2014.json"),
    },
}


def _area(img: np.ndarray, size: int) -> np.ndarray:
    """Area average of an (H, W[, C]) array to (size, size[, C]) float32 (PIL box filter)."""
    from PIL import Image

    a = np.asarray(img)
    if a.ndim == 2:
        return np.asarray(
            Image.fromarray(a.astype(np.float32), mode="F").resize((size, size), Image.BOX),
            dtype=np.float32,
        )
    chans = [_area(a[..., c], size) for c in range(a.shape[-1])]
    return np.stack(chans, axis=-1)


def centre_square(img: np.ndarray) -> np.ndarray:
    """The paper's centre crop, taken before its resize (same region of the photo)."""
    h, w = img.shape[:2]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    return img[top : top + s, left : left + s]


def coco_thumbs(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(fine, coarse) thumbnails of a COCO photo, uint8 (FINE, FINE, 3) and (COARSE, COARSE, 3)."""
    sq = centre_square(np.asarray(img)[..., :3])
    fine = _area(sq.astype(np.float32), FINE)
    coarse = _area(fine, COARSE)
    return np.rint(fine).astype(np.uint8), np.rint(coarse).astype(np.uint8)


def clean_cells(edited: np.ndarray, size: int) -> np.ndarray:
    """(size, size) bool: cells with no edited pixel in them or in their 8 neighbours."""
    share = _area(np.asarray(edited, dtype=np.float32), size)
    dirty = share > 0
    pad = np.pad(dirty, 1)
    grown = np.zeros_like(dirty)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            grown |= pad[dy : dy + size, dx : dx + size]
    return ~grown


class Bank:
    """All COCO thumbnails: ``ids`` (n,), ``fine`` (n, FINE, FINE, 3), ``coarse`` (n, C, C, 3)."""

    def __init__(self, ids: Iterable[int], fine: np.ndarray, coarse: np.ndarray) -> None:
        self.ids = np.asarray(list(ids), dtype=np.int64)
        self.fine = np.asarray(fine, dtype=np.uint8)
        self.coarse = np.asarray(coarse, dtype=np.uint8)
        assert len(self.ids) == len(self.fine) == len(self.coarse)
        assert len(set(self.ids.tolist())) == len(self.ids), "duplicate COCO ids in the bank"

    @classmethod
    def from_images(cls, items: Iterable[tuple[int, np.ndarray]]) -> Bank:
        ids, fine, coarse = [], [], []
        for i, img in items:
            f, c = coco_thumbs(img)
            ids.append(i)
            fine.append(f)
            coarse.append(c)
        return cls(ids, np.stack(fine), np.stack(coarse))


def match(image: np.ndarray, edited: np.ndarray, bank: Bank) -> dict[str, Any]:
    """The verdict for one DiffSeg30k image: ``{verdict, coco_id, best, second, clean}``.
    ``coco_id`` is set only for ``unique``."""
    out: dict[str, Any] = {
        "verdict": "too_few_unedited",
        "coco_id": None,
        "best": None,
        "second": None,
    }
    cf, cc = clean_cells(edited, FINE), clean_cells(edited, COARSE)
    out["clean"] = round(float(cf.mean()), 4)
    if cf.mean() < MIN_CLEAN or cc.sum() < MIN_CLEAN_COARSE:
        return out
    q = _area(np.asarray(image)[..., :3].astype(np.float32), FINE)
    qc = _area(q, COARSE)
    coarse = bank.coarse[:, cc].astype(np.float32)  # (n, k, 3)
    d0 = np.abs(coarse - qc[cc][None]).mean(axis=(1, 2))
    k = min(TOP_K, len(d0))
    top = np.argpartition(d0, k - 1)[:k]
    d1 = np.abs(bank.fine[top][:, cf].astype(np.float32) - q[cf][None]).mean(axis=(1, 2))
    order = np.argsort(d1, kind="stable")
    best = float(d1[order[0]])
    second = float(d1[order[1]]) if len(order) > 1 else float("inf")
    out.update(best=round(best, 3), second=None if second == float("inf") else round(second, 3))
    if best > MAX_MAD:
        out["verdict"] = "no_match"
    elif second < best + MARGIN:
        out["verdict"] = "ambiguous"
    else:
        out.update(verdict="unique", coco_id=int(bank.ids[top[order[0]]]))
    return out


def counts(results: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """Verdict counts (every verdict listed, zeros included)."""
    c = dict.fromkeys(VERDICTS, 0)
    for r in results.values():
        c[r["verdict"]] += 1
    return c


# ---- the COCO 2014 files (local Colab disk only; images deleted after the run) ----


def verify_zip(
    path: Path, prefix: str | None = None, count: int | None = None, required=()
) -> dict:
    """CRC test, member count / required members, SHA-256. Raises on any failure."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad is not None:
            raise AssertionError(f"STOP: {path.name}: CRC error in {bad}")
        names = z.namelist()
    if prefix is not None:
        n = sum(1 for m in names if m.startswith(prefix) and m.endswith(".jpg"))
        if count is not None and n != count:
            raise AssertionError(f"STOP: {path.name}: {n} images, expected {count}")
    for r in required:
        if r not in names:
            raise AssertionError(f"STOP: {path.name}: {r} missing")
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def coco_meta(captions_json: Iterable[Mapping[str, Any]]) -> tuple[dict[int, dict], dict[int, str]]:
    """From COCO caption files: ``{image id: {file_name, license, flickr_url}}`` (only these fields
    are used) and ``{licence id: licence name}``."""
    images: dict[int, dict] = {}
    names: dict[int, str] = {}
    for js in captions_json:
        for lic in js["licenses"]:
            names[int(lic["id"])] = lic["name"]
        for im in js["images"]:
            images[int(im["id"])] = {
                "file_name": im["file_name"],
                "license": int(im["license"]),
                "flickr_url": im.get("flickr_url", ""),
            }
    return images, names


def zip_images(
    path: Path, prefix: str, ids_by_name: Mapping[str, int]
) -> Iterable[tuple[int, np.ndarray]]:
    """``(coco id, RGB array)`` for every JPEG in the zip (JPEG draft mode: decoded at a reduced
    size no smaller than needed for the FINE grid)."""
    from PIL import Image

    with zipfile.ZipFile(path) as z:
        for m in z.namelist():
            if not (m.startswith(prefix) and m.endswith(".jpg")):
                continue
            with z.open(m) as fh:
                im = Image.open(fh)
                im.draft("RGB", (FINE * 2, FINE * 2))
                yield ids_by_name[m[len(prefix) :]], np.asarray(im.convert("RGB"))


def side_by_side(coco_img: np.ndarray, diffseg_img: np.ndarray, edited: np.ndarray) -> np.ndarray:
    """Preview for checking a match by eye: the COCO crop (resized to the DiffSeg30k size) next to
    the DiffSeg30k image, edited region tinted. uint8 (H, 2W + 8, 3)."""
    from PIL import Image

    h, w = diffseg_img.shape[:2]
    left = np.asarray(Image.fromarray(centre_square(coco_img)).resize((w, h), Image.BICUBIC))
    right = np.asarray(diffseg_img[..., :3]).copy()
    e = np.asarray(edited, bool)
    right[e] = (0.5 * right[e] + 0.5 * np.array([213, 94, 0])).astype(np.uint8)
    gap = np.full((h, 8, 3), 255, np.uint8)
    return np.concatenate([left, gap, right], axis=1)


def read_image(path: Path, member: str) -> np.ndarray:
    """One full-size COCO image from its zip (for the side-by-side preview)."""
    from PIL import Image

    with zipfile.ZipFile(path) as z, z.open(member) as fh:
        return np.asarray(Image.open(fh).convert("RGB"))
