"""OpenSDID frozen sample (Stage 2 plan of 30 Dec 2026 with additions A3-A5; CPU, before scoring).

The OpenSDID test set (``nebula/OpenSDI_test`` at :data:`REVISION`) has keys
``partial|entire/<generator>/fake|real/<id>.<ext>``. Per generator the sample takes, in the order of
the SHA-256 of ``"42:" + key``:

- 300 ``partial/<gen>/fake`` (the primary set),
- 100 ``entire/<gen>/fake`` and 100 ``partial/<gen>/real`` (the verdict secondaries),

skipping, in this order: a partial fake whose binarized mask (> 127) is empty or covers the whole
image; an exact (SHA-256) or near duplicate (pHash Hamming <= 6, CP1's rule) of a training image;
a partial real whose source photo was already taken (A5). Bare SD1.5 keys are never used.

Also computed here, for the frozen list: the pixel change between each sampled partial fake and its
partial real (A3, luminance Y, inside and outside the mask), and the file format, JPEG quality and
sizes of every sampled image (A4). The list stores keys and hashes only, no pixels.
"""

from __future__ import annotations

import hashlib
import io
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from PIL import Image

from eviground.data import hashing, imageinfo

REPO = "nebula/OpenSDI_test"
REVISION = "7e233eaf98fcfee4c74c788f0e34d06feb7ad0df"
GENERATORS = ("flux", "sd15", "sd2", "sd3", "sdxl")
PARTIAL_FAKE, ENTIRE_FAKE, PARTIAL_REAL = "partial/fake", "entire/fake", "partial/real"
QUOTAS = {PARTIAL_FAKE: 300, ENTIRE_FAKE: 100, PARTIAL_REAL: 100}
SEED = 42
NEAR_DUP = hashing.NEAR_DUP_PRIMARY  # 6
MASK_THRESHOLD = 127  # white (> 127) = edited
OUTSIDE_DIFF = 8  # A3: an outside pixel counts as changed when |dY| > 8
REGENERATED_SHARE = 0.5  # A3: the median outside share above which a generator regenerated it
QUALITY_GAP = 5  # A4: median JPEG quality differing by this much or more flags a format difference
KEY = re.compile(r"^(partial|entire)/([a-z0-9]+)/(fake|real)/([^/]+)\.(\w+)$")

Fetch = Callable[[Sequence[str]], Mapping[str, Mapping[str, Any]]]


def parse(key: str) -> dict[str, str] | None:
    """The kind, generator, class, photo id and cell of a structured key; None if bare."""
    m = KEY.match(key)
    if not m:
        return None
    kind, gen, cls, photo, _ = m.groups()
    return {"kind": kind, "generator": gen, "cls": cls, "photo": photo, "cell": f"{kind}/{cls}"}


def order_key(key: str, seed: int = SEED) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def counterpart(key: str) -> str | None:
    """The partial real of a partial fake (same generator and id), as a key stem."""
    p = parse(key)
    if not p or p["cell"] != PARTIAL_FAKE:
        return None
    return f"partial/{p['generator']}/real/{p['photo']}"


def mask_share(mask_bytes: bytes) -> float:
    with Image.open(io.BytesIO(mask_bytes)) as m:
        a = np.asarray(m.convert("L"))
    return float((a > MASK_THRESHOLD).mean())


def file_info(data: bytes) -> dict[str, Any]:
    with Image.open(io.BytesIO(data)) as img:
        q = imageinfo.jpeg_quality(img) if img.format == "JPEG" else None
        return {"format": img.format, "width": img.width, "height": img.height, "bytes": len(data),
                "jpeg_quality": q[0] if q else None}  # fmt: skip


def _luma(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as img:
        return np.asarray(img.convert("YCbCr"))[..., 0].astype(np.int16)


def pixel_change(fake: bytes, real: bytes, mask_bytes: bytes) -> dict[str, Any]:
    """A3: mean |dY| inside and outside the mask and the share of outside pixels with |dY| > 8;
    ``aligned`` False (nothing measured) when the two images differ in size."""
    yf, yr = _luma(fake), _luma(real)
    if yf.shape != yr.shape:
        return {"aligned": False}
    with Image.open(io.BytesIO(mask_bytes)) as m:
        inside = np.asarray(m.convert("L")) > MASK_THRESHOLD
    if inside.shape != yf.shape:
        return {"aligned": False}
    d = np.abs(yf - yr)
    out = ~inside
    return {
        "aligned": True,
        "inside_mean_abs": float(d[inside].mean()) if inside.any() else None,
        "outside_mean_abs": float(d[out].mean()) if out.any() else None,
        "outside_changed_share": float((d[out] > OUTSIDE_DIFF).mean()) if out.any() else None,
    }


def candidates(keys: Iterable[str], seed: int = SEED) -> dict[tuple[str, str], list[str]]:
    """Per (generator, cell), the structured keys in selection order."""
    cells: dict[tuple[str, str], list[str]] = defaultdict(list)
    for k in keys:
        p = parse(k)
        if p and p["generator"] in GENERATORS and p["cell"] in QUOTAS:
            cells[(p["generator"], p["cell"])].append(k)
    return {c: sorted(v, key=lambda k: order_key(k, seed)) for c, v in cells.items()}


def select(
    keys: Iterable[str],
    fetch: Fetch,
    ref_phash: np.ndarray,
    ref_sha256: set[str],
    quotas: Mapping[str, int] = QUOTAS,
    seed: int = SEED,
    batch: int = 64,
) -> dict[str, Any]:
    """The frozen sample: walk each cell in order, skip excluded images (counted by reason)."""
    order = candidates(keys, seed)
    state: dict[str, Any] = {
        "chosen": [],
        "excluded": Counter(),
        "used_real_photos": set(),
        "fetch": fetch,
        "ref": (ref_phash, ref_sha256),
        "batch": batch,
    }
    for gen in GENERATORS:
        for cell, quota in quotas.items():
            taken = _fill_cell(order.get((gen, cell), []), cell, quota, state)
            if taken < quota:
                raise ValueError(f"{gen} {cell}: only {taken} of {quota} images after exclusions")
    return {"items": state["chosen"], "excluded": dict(state["excluded"])}


def _fill_cell(pool: Sequence[str], cell: str, quota: int, state: dict[str, Any]) -> int:
    """Walk one cell's ordered pool in batches until its quota is met; returns the number taken."""
    taken, i = 0, 0
    while taken < quota and i < len(pool):
        part = pool[i : i + state["batch"]]
        i += state["batch"]
        got = state["fetch"](part)
        for k in part:
            if taken >= quota:
                break
            rec, why = _judge(k, got[k], *state["ref"], state["used_real_photos"])
            if why:
                state["excluded"][f"{cell}: {why}"] += 1
                continue
            if cell == PARTIAL_REAL:
                state["used_real_photos"].add(rec["photo"])
            state["chosen"].append(rec)
            taken += 1
    return taken


def _judge(
    key: str,
    row: Mapping[str, Any],
    ref_phash: np.ndarray,
    ref_sha256: set[str],
    used_real_photos: set[str],
) -> tuple[dict[str, Any], str | None]:
    p = parse(key)
    data = row["image"]
    rec: dict[str, Any] = {
        "key": key, "generator": p["generator"], "cell": p["cell"], "photo": p["photo"],
        "cluster": p["photo"], "image_sha256": hashlib.sha256(data).hexdigest(),
    }  # fmt: skip
    if p["cell"] == PARTIAL_FAKE:
        mb = row.get("mask")
        if mb is None:
            return rec, "no mask"
        rec["mask_sha256"] = hashlib.sha256(mb).hexdigest()
        rec["edited_share"] = mask_share(mb)
        if rec["edited_share"] in (0.0, 1.0):
            return rec, "mask empty or full"
    elif row.get("mask") is not None:
        return rec, "unexpected mask"
    if p["cell"] == PARTIAL_REAL and p["photo"] in used_real_photos:
        return rec, "source photo already used"
    if rec["image_sha256"] in ref_sha256:
        return rec, "exact duplicate of a training image"
    with Image.open(io.BytesIO(data)) as img:
        ph = hashing.phash(img)
    d, _ = hashing.min_hamming(hashing.as_uint64([ph]), ref_phash)
    rec["phash"] = str(ph)
    rec["nearest_training_hamming"] = int(d[0])
    if d[0] <= NEAR_DUP:
        return rec, "near duplicate of a training image"
    rec.update(file_info(data))
    return rec, None


def pixel_changes(items: Sequence[Mapping[str, Any]], fetch: Fetch) -> dict[str, Any]:
    """A3 per generator, on the sampled partial fakes and their partial reals."""
    fakes = [r for r in items if r["cell"] == PARTIAL_FAKE]
    stems = {r["key"]: counterpart(r["key"]) for r in fakes}
    real_keys = fetch_keys_by_stem(stems.values(), fetch)
    per: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in fakes:
        rk = real_keys.get(stems[r["key"]])
        if rk is None:
            per[r["generator"]].append({"aligned": False, "missing_real": True})
            continue
        rows = fetch([r["key"], rk])
        per[r["generator"]].append(
            pixel_change(rows[r["key"]]["image"], rows[rk]["image"], rows[r["key"]]["mask"])
        )
    out = {}
    for gen in GENERATORS:
        rs = per.get(gen, [])
        al = [x for x in rs if x.get("aligned")]
        med = {k: _median([x[k] for x in al if x[k] is not None]) for k in _A3_KEYS}
        share = med["outside_changed_share"]
        out[gen] = {
            "pairs": len(rs), "aligned": len(al), "not_aligned": len(rs) - len(al),
            "median_inside_mean_abs": med["inside_mean_abs"],
            "median_outside_mean_abs": med["outside_mean_abs"],
            "median_outside_changed_share": share,
            "outside_regenerated": share is not None and share > REGENERATED_SHARE,
        }  # fmt: skip
    return out


_A3_KEYS = ("inside_mean_abs", "outside_mean_abs", "outside_changed_share")


def _median(v: Sequence[float]) -> float | None:
    return statistics.median(v) if v else None


def fetch_keys_by_stem(stems: Iterable[str | None], fetch: Fetch) -> dict[str, str]:
    """Map key stems (no extension) to full keys, via ``fetch.keys`` (the set of all keys)."""
    known = getattr(fetch, "keys", None) or ()
    by_stem = {k.rsplit(".", 1)[0]: k for k in known}
    return {s: by_stem[s] for s in stems if s and s in by_stem}


def formats(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A4: format share, JPEG quality and sizes by cell and generator; the format flag."""
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in items:
        groups[(r["cell"], r["generator"])].append(r)
    table = {}
    for (cell, gen), rs in sorted(groups.items()):
        qs = [r["jpeg_quality"] for r in rs if r.get("jpeg_quality") is not None]
        table[f"{cell}/{gen}"] = {
            "images": len(rs),
            "formats": dict(Counter(r["format"] for r in rs)),
            "median_jpeg_quality": statistics.median(qs) if qs else None,
            "median_bytes": statistics.median(r["bytes"] for r in rs),
            "median_pixels": statistics.median(r["width"] * r["height"] for r in rs),
        }
    flag = [
        f"{cell}/{gen}"
        for gen in GENERATORS
        for cell in (PARTIAL_FAKE, ENTIRE_FAKE)
        if _differs(table.get(f"{PARTIAL_REAL}/{gen}"), table.get(f"{cell}/{gen}"))
    ]
    return {"table": table, "differs_from_real": flag,
            "verdict_label": "possibly affected by file format" if flag else None}  # fmt: skip


def _differs(real: Mapping[str, Any] | None, fake: Mapping[str, Any] | None) -> bool:
    """A4's rule: a different format share, or median JPEG quality apart by QUALITY_GAP or more."""
    if not real or not fake:
        return False
    if _shares(real["formats"]) != _shares(fake["formats"]):
        return True
    qr, qf = real["median_jpeg_quality"], fake["median_jpeg_quality"]
    return qr is not None and qf is not None and abs(qr - qf) >= QUALITY_GAP


def _shares(c: Mapping[str, int]) -> dict[str, float]:
    n = sum(c.values())
    return {k: round(v / n, 2) for k, v in sorted(c.items())}


def photo_repeats(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A5: source photos recurring across generators among the sampled partial fakes."""
    gens: dict[str, set[str]] = defaultdict(set)
    for r in items:
        if r["cell"] == PARTIAL_FAKE:
            gens[r["photo"]].add(r["generator"])
    n = Counter(len(v) for v in gens.values())
    return {"photos": len(gens), "in_2_or_more_generators": sum(v for k, v in n.items() if k >= 2),
            "by_generator_count": {str(k): v for k, v in sorted(n.items())}}  # fmt: skip


def list_sha256(items: Sequence[Mapping[str, Any]]) -> str:
    lines = sorted(f"{r['key']}\t{r['image_sha256']}\t{r.get('mask_sha256', '')}" for r in items)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


class ParquetStore:
    """Rows of the OpenSDID parquet files by key: ``keys`` (every key) and ``__call__(keys)`` (a
    :data:`Fetch`: ``{key: {'image': bytes, 'mask': bytes | None}}``), reading whole row groups and
    keeping the last few in memory."""

    def __init__(self, files: Sequence[Any], keep: int = 4) -> None:
        import pyarrow.parquet as pq

        self._pq, self.files, self.keep = pq, [str(f) for f in files], keep
        self.where: dict[str, tuple[int, int, int]] = {}
        for fi, f in enumerate(self.files):
            pf = pq.ParquetFile(f)
            for g in range(pf.metadata.num_row_groups):
                ks = pf.read_row_group(g, columns=["key"]).column("key").to_pylist()
                for j, k in enumerate(ks):
                    if k in self.where:
                        raise ValueError(f"key {k} appears twice")
                    self.where[k] = (fi, g, j)
        self.keys = list(self.where)
        self._cache: dict[tuple[int, int], list[dict[str, Any]]] = {}

    def _group(self, fi: int, g: int) -> list[dict[str, Any]]:
        if (fi, g) not in self._cache:
            if len(self._cache) >= self.keep:
                self._cache.pop(next(iter(self._cache)))
            t = self._pq.ParquetFile(self.files[fi]).read_row_group(g, columns=["image", "mask"])
            self._cache[(fi, g)] = t.to_pylist()
        return self._cache[(fi, g)]

    def __call__(self, keys: Sequence[str]) -> dict[str, dict[str, Any]]:
        out = {}
        for k in sorted(keys, key=lambda k: self.where[k][:2]):
            fi, g, j = self.where[k]
            row = self._group(fi, g)[j]
            m = row.get("mask")
            out[k] = {"image": row["image"]["bytes"], "mask": m["bytes"] if m else None}
        return out


def write_fake_parquet(
    folder: Any, rows: Mapping[str, Mapping[str, Any]], per_file: int = 7
) -> list:
    """Dry runs and tests: ``rows`` (key -> image / mask bytes) as small parquet files."""
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    items, files = list(rows.items()), []
    for n in range(0, len(items), per_file):
        part = items[n : n + per_file]
        table = pa.table({
            "key": [k for k, _ in part],
            "image": [{"bytes": r["image"], "path": None} for _, r in part],
            "mask": [{"bytes": r["mask"], "path": None} if r.get("mask") else None
                     for _, r in part],
            "label": [0 if "/real/" in k else 1 for k, _ in part],
        })  # fmt: skip
        f = folder / f"part-{n // per_file:05d}.parquet"
        pq.write_table(table, f, row_group_size=3)
        files.append(f)
    return files
