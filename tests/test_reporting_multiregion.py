import numpy as np
import pytest

from reporting import multiregion as mr


def _box(shape, y0, y1, x0, x1):
    m = np.zeros(shape, dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


SHAPE = (100, 100)


def test_gt_regions_counts_separate_components_and_drops_tiny_ones():
    mask = _box(SHAPE, 0, 10, 0, 10) | _box(SHAPE, 50, 60, 50, 60) | _box(SHAPE, 90, 92, 90, 92)
    # the 2 x 2 box is 0.04% of the image, under the 0.5% rule
    assert len(mr.gt_regions(mask)) == 2
    assert mr.gt_regions(None) == []


def test_sample_is_seeded_and_order_free():
    uids = [f"diffseg30k/x{i}.png" for i in range(50)]
    a = mr.sample(uids, n=10)
    assert a == mr.sample(list(reversed(uids)), n=10)
    assert len(a) == 10
    assert len(set(a)) == 10
    assert mr.sample(uids, n=10, seed=7) != a


def test_image_row_found_and_missed_regions():
    g1, g2 = _box(SHAPE, 0, 10, 0, 10), _box(SHAPE, 50, 60, 50, 60)
    pred = {"E1": _box(SHAPE, 0, 10, 0, 6), "E2": _box(SHAPE, 80, 90, 80, 90), "A1": g2}
    row = mr.image_row("diffseg30k/a.png", [g1, g2], pred)
    assert row["gt_regions"] == 2
    assert row["pred_e_regions"] == 2
    assert [g["coverage"] for g in row["gt"]] == [0.6, 0.0]  # A regions are not predicted edits
    assert row["found"] == 1
    assert row["all_found"] is False
    assert [p["on_edit"] for p in row["pred"]] == [True, False]
    assert row["source"] == "diffseg30k"


def test_image_row_without_e_regions_finds_nothing():
    g = [_box(SHAPE, 0, 10, 0, 10), _box(SHAPE, 50, 60, 50, 60)]
    row = mr.image_row("sidset/b.png", g, {})
    assert row["found"] == 0
    assert row["pred_e_regions"] == 0


def test_image_row_rejects_mismatched_shapes_and_empty_gt():
    g = [_box(SHAPE, 0, 10, 0, 10)]
    with pytest.raises(ValueError):
        mr.image_row("u", g, {"E1": np.zeros((50, 50), dtype=bool)})
    with pytest.raises(ValueError):
        mr.image_row("u", [], {})


def test_summary_counts():
    g1, g2 = _box(SHAPE, 0, 10, 0, 10), _box(SHAPE, 50, 60, 50, 60)
    rows = [
        mr.image_row("diffseg30k/a.png", [g1, g2], {"E1": g1, "E2": g2}),
        mr.image_row("sidset/b.png", [g1, g2], {}),
    ]
    s = mr.summary(rows)
    assert s["all"]["images"] == 2
    assert s["all"]["gt_regions"] == 4
    assert s["all"]["gt_found"] == 2
    assert s["all"]["images_all_found"] == 1
    assert s["all"]["images_none_found"] == 1
    assert s["all"]["images_two_plus_found"] == 1
    assert s["by_source"]["diffseg30k"]["gt_found"] == 2
    assert s["by_source"]["sidset"]["gt_found"] == 0
    assert s["label"].startswith("post hoc")
