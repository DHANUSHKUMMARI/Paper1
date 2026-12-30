"""eviground.data.opensdid: the OpenSDID frozen sample (Stage 2, A3-A5)."""

import io

import numpy as np
import pytest
from PIL import Image

from eviground.data import hashing
from eviground.data import opensdid as O


def _png(arr, mode="RGB"):
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode).save(buf, "PNG")
    return buf.getvalue()


def _jpg(arr, q=90):
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, "JPEG", quality=q)
    return buf.getvalue()


def _world(n=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = {}
    for gen in O.GENERATORS:
        for k in range(n):
            base = rng.integers(0, 255, (32, 40, 3))
            mask = np.zeros((32, 40), np.uint8)
            mask[4:12, 4:16] = 255
            fake = base.copy()
            fake[4:12, 4:16] = 255 - fake[4:12, 4:16]
            rows[f"partial/{gen}/real/{gen}{k}.png"] = {"image": _png(base), "mask": None}
            rows[f"partial/{gen}/fake/{gen}{k}.jpg"] = {
                "image": _jpg(fake),
                "mask": _png(mask, "L"),
            }
            rows[f"entire/{gen}/fake/e{gen}{k}.jpg"] = {
                "image": _jpg(rng.integers(0, 255, (32, 40, 3))), "mask": None}  # fmt: skip
    rows["4085469.png"] = {"image": _png(rng.integers(0, 255, (8, 8, 3))), "mask": None}

    def fetch(keys):
        return {k: rows[k] for k in keys}

    fetch.keys = list(rows)
    return rows, fetch


Q = {"partial/fake": 2, "entire/fake": 1, "partial/real": 1}


def test_parse_and_bare_keys():
    assert O.parse("partial/sd3/fake/001951718.jpg")["cell"] == "partial/fake"
    assert O.parse("4085469.png") is None
    assert O.counterpart("partial/sd3/fake/001951718.jpg") == "partial/sd3/real/001951718"


def test_select_quota_order_and_determinism():
    rows, fetch = _world()
    ref = hashing.as_uint64([])
    a = O.select(rows, fetch, ref, set(), quotas=Q)
    assert len(a["items"]) == 5 * 4
    assert a == O.select(list(reversed(list(rows))), fetch, ref, set(), quotas=Q)
    assert all(r["cluster"] == r["photo"] for r in a["items"])
    assert all("mask_sha256" in r for r in a["items"] if r["cell"] == "partial/fake")


def test_exclusions_near_duplicate_exact_and_full_mask():
    rows, fetch = _world()
    first = O.candidates(rows)[("flux", "partial/fake")][0]
    with Image.open(io.BytesIO(rows[first]["image"])) as img:
        ref = hashing.as_uint64([hashing.phash(img)])
    out = O.select(rows, fetch, ref, set(), quotas=Q)
    assert first not in {r["key"] for r in out["items"]}
    assert out["excluded"]["partial/fake: near duplicate of a training image"] >= 1
    full = O.candidates(rows)[("sd2", "partial/fake")][0]
    rows[full]["mask"] = _png(np.full((32, 40), 255), "L")
    out2 = O.select(rows, fetch, hashing.as_uint64([]), set(), quotas=Q)
    assert out2["excluded"]["partial/fake: mask empty or full"] == 1
    import hashlib

    sha = hashlib.sha256(rows[O.candidates(rows)[("sd3", "entire/fake")][0]]["image"]).hexdigest()
    out3 = O.select(rows, fetch, hashing.as_uint64([]), {sha}, quotas=Q)
    assert out3["excluded"]["entire/fake: exact duplicate of a training image"] == 1


def test_one_photo_per_partial_real_and_quota_shortfall():
    rows, fetch = _world(n=2)
    # the same photo id under two generators: only one partial real may use it
    for gen in ("sd2", "sd3"):
        rows[f"partial/{gen}/real/shared.png"] = rows[f"partial/{gen}/real/{gen}0.png"]
    fetch.keys = list(rows)
    out = O.select(rows, fetch, hashing.as_uint64([]), set(), quotas={"partial/real": 2})
    photos = [r["photo"] for r in out["items"] if r["cell"] == "partial/real"]
    assert len(photos) == len(set(photos))
    with pytest.raises(ValueError, match="only"):
        O.select(rows, fetch, hashing.as_uint64([]), set(), quotas={"partial/fake": 50})


def test_pixel_change_inside_outside():
    rows, fetch = _world()
    out = O.select(rows, fetch, hashing.as_uint64([]), set(), quotas=Q)
    a3 = O.pixel_changes(out["items"], fetch)
    g = a3["flux"]
    assert g["pairs"] == 2
    assert g["aligned"] == 2
    assert g["median_inside_mean_abs"] > g["median_outside_mean_abs"]  # only the mask was inverted
    assert g["outside_regenerated"] is False


def test_pixel_change_not_aligned():
    a = np.zeros((10, 10, 3))
    b = np.zeros((12, 10, 3))
    m = np.zeros((10, 10))
    assert O.pixel_change(_png(a), _png(b), _png(m, "L")) == {"aligned": False}


def test_formats_flag_and_photo_repeats():
    rows, fetch = _world()
    out = O.select(rows, fetch, hashing.as_uint64([]), set(), quotas=Q)
    f = O.formats(out["items"])
    assert f["table"]["partial/real/flux"]["formats"] == {"PNG": 1}
    assert "partial/fake/flux" in f["differs_from_real"]  # JPEG fakes against PNG reals
    assert f["verdict_label"] == "possibly affected by file format"
    rep = O.photo_repeats(out["items"])
    assert rep["photos"] == 10
    assert rep["in_2_or_more_generators"] == 0
    assert len(O.list_sha256(out["items"])) == 64


def test_parquet_store_round_trip(tmp_path):
    rows, _ = _world(n=2)
    files = O.write_fake_parquet(tmp_path, rows)
    store = O.ParquetStore(files, keep=2)
    assert sorted(store.keys) == sorted(rows)
    some = sorted(rows)[:5]
    got = store(some)
    assert all(got[k]["image"] == rows[k]["image"] for k in some)
    assert all(got[k]["mask"] == rows[k]["mask"] for k in some)
    a = O.select(store.keys, store, hashing.as_uint64([]), set(), quotas=Q)
    b, fetch = _world(n=2)
    assert a["items"] == O.select(b, fetch, hashing.as_uint64([]), set(), quotas=Q)["items"]
