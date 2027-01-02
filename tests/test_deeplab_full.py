"""CPU unit tests for Batch 3 (f) full DeepLab v3+ helpers."""

from __future__ import annotations

import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from eviground.baselines import deeplab_full as dlf
from eviground.data.transforms import Augment


def test_full_train_rows_keeps_all_train_sources():
    rows = [
        {"uid": "1", "split": "train", "source": "genimage"},
        {"uid": "2", "split": "train", "source": "sidset"},
        {"uid": "3", "split": "train", "source": "diffseg30k"},
        {"uid": "4", "split": "train", "source": "coco"},
        {"uid": "5", "split": "val", "source": "diffseg30k"},
    ]
    kept = dlf.full_train_rows(rows)
    assert [r["uid"] for r in kept] == ["1", "2", "3", "4"]


def test_augment_pair_shapes_and_determinism():
    img = np.full((80, 80, 3), 128, dtype=np.uint8)
    msk = np.zeros((80, 80), dtype=np.uint8)
    msk[10:30, 10:30] = 1
    a1, m1 = dlf.augment_pair(img, msk, np.random.default_rng(42), Augment(), crop=64)
    a2, m2 = dlf.augment_pair(img, msk, np.random.default_rng(42), Augment(), crop=64)
    assert np.array_equal(a1, a2)
    assert np.array_equal(m1, m2)
    assert a1.shape[:2] == m1.shape[:2]
    assert a1.shape[0] <= 64 and a1.shape[1] <= 64

    # Explicitly exercise the resize branch (resize_p=1.0)
    a3, m3 = dlf.augment_pair(
        img, msk, np.random.default_rng(7), Augment(resize_p=1.0), crop=64
    )
    assert a3.shape[:2] == m3.shape[:2]
    assert a3.shape[0] <= 64 and a3.shape[1] <= 64


def test_link_kaggle_shards_builds_symlinks(tmp_path):
    inp = tmp_path / "kaggle_input"
    idx_ds = inp / "paper1-shards-index"
    idx_ds.mkdir(parents=True)
    (idx_ds / "_DONE.json").write_text("{}")
    (idx_ds / "index.parquet").write_bytes(b"PAR1")
    for src in dlf.SHARD_SOURCES:
        sdir = inp / f"paper1-shards-{src}" / src
        sdir.mkdir(parents=True)
        (sdir / "shard-00000.tar").write_bytes(b"")

    dest = dlf.link_kaggle_shards(inp, tmp_path / "shards")
    assert (dest / "_DONE.json").exists()
    assert (dest / "index.parquet").exists()
    for src in dlf.SHARD_SOURCES:
        assert (dest / src / "shard-00000.tar").exists()


def test_link_kaggle_shards_nested_mount_layout(tmp_path):
    inp = tmp_path / "kaggle_input" / "datasets" / "dhanush781"
    idx_ds = inp / "paper1-shards-index"
    idx_ds.mkdir(parents=True)
    (idx_ds / "_DONE.json").write_text("{}")
    (idx_ds / "index.parquet").write_bytes(b"PAR1")
    for src in dlf.SHARD_SOURCES:
        sdir = inp / f"paper1-shards-{src}" / "shard-00000"
        sdir.mkdir(parents=True)
        (sdir / "000000.jpg").write_bytes(b"")

    dest = dlf.link_kaggle_shards(tmp_path / "kaggle_input", tmp_path / "shards_nested")
    assert (dest / "_DONE.json").exists()
    assert (dest / "index.parquet").exists()
    for src in dlf.SHARD_SOURCES:
        assert (dest / src / "shard-00000" / "000000.jpg").exists()


def test_kaggle_shard_reader_reads_unpacked_dirs(tmp_path):
    sh = tmp_path / "shards"
    sdir = sh / "coco" / "shard-00000"
    sdir.mkdir(parents=True)
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (10, 20, 30)).save(buf, format="JPEG")
    (sdir / "000000.jpg").write_bytes(buf.getvalue())
    mbuf = io.BytesIO()
    Image.new("L", (16, 16), 255).save(mbuf, format="PNG")
    (sdir / "000000.mask.png").write_bytes(mbuf.getvalue())
    (sh / "_DONE.json").write_text("{}")

    row = {
        "uid": "u0", "source": "coco", "label": "edited", "generator": "", "editors": "",
        "split": "train", "role": "train", "dataset_split": "train",
        "shard": "coco/shard-00000.tar", "img_offset": 512, "img_size": len(buf.getvalue()),
        "img_format": "jpg", "mask_offset": 1024, "mask_size": len(mbuf.getvalue()),
        "width": 16, "height": 16, "h_action": "keep", "h_quality": 95,
        "h_subsampling": "4:2:0", "mask_base": "real", "base_type": "real",
        "valid_crop": True, "mask_rule": "v1",
    }
    pq.write_table(pa.Table.from_pylist([row]), sh / "index.parquet")

    reader = dlf.KaggleShardReader(sh)
    assert reader.read(reader.rows[0], "img") == buf.getvalue()
    assert reader.mask(reader.rows[0]).all()
