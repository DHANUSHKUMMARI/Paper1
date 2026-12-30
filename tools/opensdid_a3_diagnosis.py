"""OpenSDID A3 diagnosis (after the freeze, before any scoring; Dhanush, 30 Dec 2026).

Why 1,269 of the 1,500 sampled partial fakes had no aligned real image, and whether every mask has
its image's size. CPU only. Reads the committed frozen list and the pinned dataset over HTTP: the
key column of every row group, then the mask column of the row groups that hold the sampled fakes.
Only counts are written; no pixel is kept.

    python tools/opensdid_a3_diagnosis.py
"""

from __future__ import annotations

import collections
import io
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from PIL import Image

from eviground.data import opensdid

FROZEN = Path(__file__).resolve().parents[1] / "docs" / "frozen" / "opensdid_frozen_list.json"
ROOT = f"datasets/{opensdid.REPO}@{opensdid.REVISION}"


def key_index(fs: HfFileSystem) -> dict[str, tuple[str, int, int]]:
    """Every key of the dataset -> (parquet file, row group, row), from the key column only."""
    info = HfApi().dataset_info(opensdid.REPO, revision=opensdid.REVISION)
    index = {}
    for fn in sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet")):
        with fs.open(f"{ROOT}/{fn}", "rb") as f:
            pf = pq.ParquetFile(f)
            for g in range(pf.metadata.num_row_groups):
                keys = pf.read_row_group(g, columns=["key"]).column("key").to_pylist()
                index.update({k: (fn, g, r) for r, k in enumerate(keys)})
    return index


def partial_ids(index) -> dict[str, dict[str, set[str]]]:
    """cell -> photo id -> the generators that have that partial image."""
    ids: dict[str, dict[str, set[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )
    for k in index:
        p = opensdid.parse(k)
        if p and p["kind"] == "partial":
            ids[p["cell"]][p["photo"]].add(p["generator"])
    return ids


def pair_reason(fake_key: str, ids) -> str:
    p = opensdid.parse(fake_key)
    gens = ids[opensdid.PARTIAL_REAL].get(p["photo"], set())
    if p["generator"] in gens:
        return "real image present (same generator)"
    if gens:
        return "real image only under another generator"
    return "real image missing (any generator)"


def mask_mismatches(fs: HfFileSystem, index, fakes) -> list[str]:
    """Sampled fakes whose mask size differs from the image size in the frozen list."""
    by_file: dict[str, dict[int, list]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for i in fakes:
        fn, g, r = index[i["key"]]
        by_file[fn][g].append((r, i))
    bad = []
    for fn, groups in sorted(by_file.items()):
        with fs.open(f"{ROOT}/{fn}", "rb") as f:
            pf = pq.ParquetFile(f)
            for g, rows in groups.items():
                col = pf.read_row_group(g, columns=["mask"]).column("mask").to_pylist()
                bad += [
                    i["key"] for r, i in rows if _size(col[r]["bytes"]) != (i["width"], i["height"])
                ]
    return bad


def _size(data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as m:
        return m.width, m.height


def main() -> dict[str, Any]:
    frozen = json.loads(FROZEN.read_text())
    fs = HfFileSystem()
    index = key_index(fs)
    ids = partial_ids(index)
    fakes = [i for i in frozen["items"] if i["cell"] == opensdid.PARTIAL_FAKE]
    real = ids[opensdid.PARTIAL_REAL]
    overlap = {
        g: sum(
            1
            for ph, gs in ids[opensdid.PARTIAL_FAKE].items()
            if g in gs and g in real.get(ph, set())
        )
        for g in opensdid.GENERATORS
    }
    return {
        "sampled_partial_fakes": len(fakes),
        "pair_reasons": dict(collections.Counter(pair_reason(i["key"], ids) for i in fakes)),
        "masks_checked": len(fakes),
        "mask_size_differs": mask_mismatches(fs, index, fakes),
        "dataset_fake_ids_with_same_id_real": overlap,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
