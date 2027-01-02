"""CPU unit tests for Batch 3 (f) full DeepLab v3+ helpers."""

from __future__ import annotations

import numpy as np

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
