"""Ablation 5 statistics: pooled-ratio draws, the Holm family of 3, n after exclusion, the sign."""

import numpy as np
import pytest

from reporting import ablation5 as a5
from reporting import stats


def _row(uid, variant, wrong, checkable, *, rw=0, rc=0, vw=0, flagged=0):
    return {"uid": uid, "variant": variant, "flagged": flagged, "checkable": checkable,
            "wrong": wrong, "no_region": 0, "verdict_wrong": vw, "region_checkable": rc,
            "region_wrong": rw, "verdict_right": 1 - vw}  # fmt: skip


def _world(n=40, seed=0):
    rng = np.random.default_rng(seed)
    p6 = [f"u{i}" for i in range(n)]
    mllm = p6[: n // 2]
    rows = []
    for i, u in enumerate(p6):
        fl = int(i == 1)  # one flagged mask, inside P6_mllm
        rc = int(rng.integers(0, 4))
        for v, extra in (("grounded_final", 0), ("no_verifier", 1), ("template_fixed", 1),
                         ("template_as_run", 2)):  # fmt: skip
            rw = min(rc + extra, int(rng.integers(0, rc + 1)) + extra) if rc + extra else 0
            rows.append(_row(u, v, rw, 1 + rc + extra, rw=rw, rc=rc + extra, flagged=fl))
        if u in mllm:
            for v in ("image_baseline", "image_baseline_all_boxes"):
                rows.append(_row(u, v, 3, 4, rw=2, rc=3, vw=1, flagged=fl))
    return rows, {"P6": p6, "P6_mllm": mllm}


def test_family_of_three_with_holm_n_after_exclusion_and_sign():
    rows, sets = _world()
    out = a5.analyse(rows, sets, n_boot=300)
    assert [f["id"] for f in out["family"]] == ["no_verifier", "template_fixed", "image_shown"]
    assert out["n"]["no_verifier"] == 39
    assert out["n"]["image_shown"] == 19  # flagged dropped
    assert out["n"]["common_no_verifier"] == 19
    assert [f["p_holm"] for f in out["family"]] == stats.holm([f["p"] for f in out["family"]])
    shown = out["family"][2]
    # the image baseline is worse: grounded - variant < 0, every draw below 0 -> the floor
    assert shown["estimate"] == pytest.approx(shown["control_value"] - shown["variant_value"])
    assert shown["estimate"] < 0
    assert shown["no_draw_crosses_0"] is True
    assert shown["p"] == 1 / 301
    assert shown["p_display"] == "< 1/300"
    assert all("p" not in d for d in out["descriptive"])
    assert {d["id"] for d in out["descriptive"]} >= {"template_as_run", "common_template_fixed"}


def test_each_draw_pools_counts_not_per_image_rates():
    rows = [_row("a", "x", 1, 1), _row("b", "x", 0, 9)]  # rates 1.0 and 0.0; pooled 0.1
    stat = a5._ratio(rows, "hr_gt")
    assert stat(np.array([0, 1])) == pytest.approx(0.1)
    assert stat(np.array([0, 1])) != pytest.approx(np.mean([1.0, 0.0]))
    # an image with 0 region claims stays in: it adds images, not region claims
    region = a5._ratio([_row("a", "x", 1, 2, rw=1, rc=1), _row("b", "x", 0, 1)], "region_claims")
    assert region(np.array([0, 1])) == 1.0
    assert region(np.array([1, 1])) is None


def test_a_variant_missing_an_image_is_refused():
    rows, sets = _world(n=6)
    rows = [r for r in rows if not (r["variant"] == "no_verifier" and r["uid"] == "u0")]
    with pytest.raises(ValueError, match="no_verifier"):
        a5.analyse(rows, sets, n_boot=50)
