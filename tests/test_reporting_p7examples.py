"""The P7 example-report rule: fixed seeded order, three per class, never by content."""

from __future__ import annotations

import pytest

from reporting import p7examples as px


def _labels(n_real=5, n_edited=5):
    lab = {f"r{i}": "real" for i in range(n_real)}
    lab.update({f"e{i}": "edited" for i in range(n_edited)})
    return lab


def test_three_per_class_real_first_in_hash_order():
    lab = _labels()
    chosen = px.select(lab)
    assert len(chosen) == 6
    assert [lab[u] for u in chosen] == ["real"] * 3 + ["edited"] * 3
    reals = sorted((u for u in lab if lab[u] == "real"), key=px.order_key)[:3]
    assert chosen[:3] == reals


def test_the_draw_does_not_depend_on_input_order():
    lab = _labels()
    shuffled = dict(reversed(list(lab.items())))
    assert px.select(lab) == px.select(shuffled)


def test_too_few_images_stop():
    labels = _labels(n_real=2)
    with pytest.raises(ValueError, match="only 2 real"):
        px.select(labels)


def test_tally_counts_true_to_reported_cells():
    lab = {"a": "real", "b": "edited"}
    assert px.tally(["a", "b"], lab, {"a": "real", "b": "real"}) == {
        "edited -> real": 1,
        "real -> real": 1,
    }
