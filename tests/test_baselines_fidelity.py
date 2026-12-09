"""Adapter fidelity check (Tranche 1, T1-b): references, sample and stop rule."""

import pytest

from eviground.baselines import fidelity
from eviground.data.probe import GENIMAGE_GENERATORS

NPR6 = ["adm", "biggan", "glide", "midjourney", "vqdm", "wukong"]


def test_npr_reference_mean_six_generators_excludes_sdv5():
    assert fidelity.reference_mean("npr", NPR6) == pytest.approx(89.35, abs=1e-9)
    assert "sdv5" not in fidelity.REFERENCES["npr"]["accuracy"]
    assert "sdv5" in fidelity.REFERENCES["npr"]["excluded"]
    assert fidelity.REFERENCES["npr"]["kind"].startswith("README")
    assert "781ced3" in fidelity.REFERENCES["npr"]["source"]


def test_aide_reference_mean_eight_generators():
    assert fidelity.reference_mean("aide", GENIMAGE_GENERATORS) == pytest.approx(86.88, abs=1e-9)
    assert "Table 4, p. 8" in fidelity.REFERENCES["aide"]["where"]


def test_reference_keys_are_p1_generators():
    for ref in fidelity.REFERENCES.values():
        assert set(ref["accuracy"]) <= set(GENIMAGE_GENERATORS)


def test_reference_mean_rejects_unknown_and_empty():
    with pytest.raises(KeyError):
        fidelity.reference_mean("npr", ["sd14"])
    with pytest.raises(ValueError):
        fidelity.reference_mean("npr", [])


def _rows():
    return [
        {"uid": f"{g}-{lab}-{i:04d}", "generator": g, "label": lab}
        for g in ("adm", "biggan", "sd14")
        for lab in ("real", "generated")
        for i in range(50 if g != "sd14" else 30)
    ]


def test_sample_fixed_stratified_and_hashed():
    rows = _rows()
    a = fidelity.sample(rows, n=100, seed=42)
    b = fidelity.sample(list(reversed(rows)), n=100, seed=42)
    assert [r["uid"] for r in a] == [r["uid"] for r in b]
    assert len(a) == 100
    assert len({r["uid"] for r in a}) == 100
    counts = {}
    for r in a:
        counts[(r["generator"], r["label"])] = counts.get((r["generator"], r["label"]), 0) + 1
    # 260 rows: 50/260*100 = 19.23 and 30/260*100 = 11.54; 2 left over go to the 0.54s
    assert sorted(counts.values()) == [12, 12, 19, 19, 19, 19]
    assert fidelity.uids_sha256(a) == fidelity.uids_sha256(b)
    assert fidelity.uids_sha256(a) != fidelity.uids_sha256(fidelity.sample(rows, n=100, seed=7))
    with pytest.raises(ValueError):
        fidelity.sample(rows, n=1000)


def _per(acc):
    return {g: {"acc_real": a, "acc_generated": a, "acc": a, "images": 10} for g, a in acc.items()}


def test_check_pass_at_exactly_five_points_and_stop_above():
    ref = fidelity.REFERENCES["npr"]["accuracy"]
    at = {g: (ref[g] - 5.0) / 100 for g in NPR6}
    out = fidelity.check("npr", _per({**at, "sd15": 0.9}), uids="x", n=20)
    assert out["label"] == "check, not a result"
    assert out["generators_compared"] == sorted(NPR6)
    assert "sd15" in out["generators_excluded"]
    assert out["reference_mean_points"] == pytest.approx(89.35)
    assert out["difference_points"] == pytest.approx(-5.0)
    assert out["passed"] is True
    above = {g: (ref[g] - 5.01) / 100 for g in NPR6}
    assert fidelity.check("npr", _per(above), uids="x", n=20)["passed"] is False


def test_check_balanced_accuracy_and_skip():
    per = {"adm": {"acc_real": 1.0, "acc_generated": 0.5, "acc": 0.9, "images": 10}}
    out = fidelity.check("aide", per, uids="x", n=10)
    assert out["ours_per_generator_points"]["adm"] == pytest.approx(75.0)
    assert out["generators_compared"] == ["adm"]
    skip = fidelity.check("npr", _per({"sd14": 0.9}), uids="x", n=10)
    assert skip["passed"] is None
    assert "skipped" in skip
    with pytest.raises(ValueError):
        fidelity.check("npr", {"adm": {"acc_real": None, "acc_generated": 1.0}}, uids="x", n=1)
