"""OpenSDID A3 diagnosis (after the freeze, before any scoring; Dhanush, 30 Dec 2026).

Why 1,269 of the 1,500 sampled partial fakes had no aligned real image, and whether every mask has
its image's size. CPU only. Reads the pinned dataset over HTTP: the key column of every row group,
then the mask column of the row groups that hold the sampled fakes. Only counts are written; no
pixel is kept.

    python tools/opensdid_a3_diagnosis.py docs/frozen/opensdid_frozen_list.json
"""

from __future__ import annotations

import collections
import io
import json
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from PIL import Image

from eviground.data import opensdid


def main(frozen_path: str) -> dict:
    frozen = json.loads(open(frozen_path).read())
    root = f"datasets/{opensdid.REPO}@{opensdid.REVISION}"
    fs = HfFileSystem()
    info = HfApi().dataset_info(opensdid.REPO, revision=opensdid.REVISION)
    index = {}
    for fn in sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet")):
        with fs.open(f"{root}/{fn}", "rb") as f:
            pf = pq.ParquetFile(f)
            for g in range(pf.metadata.num_row_groups):
                for r, k in enumerate(
                    pf.read_row_group(g, columns=["key"]).column("key").to_pylist()
                ):
                    index[k] = (fn, g, r)
    ids = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )  # cell -> photo -> generators
    for k in index:
        p = opensdid.parse(k)
        if p and p["kind"] == "partial":
            ids[p["cell"]][p["photo"]].add(p["generator"])
    fakes = [i for i in frozen["items"] if i["cell"] == opensdid.PARTIAL_FAKE]
    reasons = collections.Counter()
    for i in fakes:
        p = opensdid.parse(i["key"])
        gens = ids[opensdid.PARTIAL_REAL].get(p["photo"], set())
        reasons["real image present (same generator)" if p["generator"] in gens
                else "real image missing (any generator)" if not gens
                else "real image only under another generator"] += 1  # fmt: skip
    need = collections.defaultdict(list)
    for i in fakes:
        fn, g, r = index[i["key"]]
        need[(fn, g)].append((r, i))
    mismatch = []
    by_file = collections.defaultdict(list)
    for (fn, g), rows in need.items():
        by_file[fn].append((g, rows))
    for fn, groups in sorted(by_file.items()):
        with fs.open(f"{root}/{fn}", "rb") as f:
            pf = pq.ParquetFile(f)
            for g, rows in groups:
                col = pf.read_row_group(g, columns=["mask"]).column("mask").to_pylist()
                for r, i in rows:
                    with Image.open(io.BytesIO(col[r]["bytes"])) as m:
                        if (m.width, m.height) != (i["width"], i["height"]):
                            mismatch.append(i["key"])
    overlap = {g: sum(1 for ph, gs in ids[opensdid.PARTIAL_FAKE].items()
                      if g in gs and g in ids[opensdid.PARTIAL_REAL].get(ph, set()))
               for g in opensdid.GENERATORS}  # fmt: skip
    return {"sampled_partial_fakes": len(fakes), "pair_reasons": dict(reasons),
            "masks_checked": len(fakes), "mask_size_differs": mismatch,
            "dataset_fake_ids_with_same_id_real": overlap}  # fmt: skip


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))
