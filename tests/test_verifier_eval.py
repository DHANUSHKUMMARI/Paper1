"""reporting.verifier_eval: the verifier v2 study (post hoc, 29 Dec 2026)."""

import numpy as np
import pytest

from eviground.explain import verifier as v1
from reporting import verifier_eval as E

RECORD = {
    "prediction": {"real": 0.02, "fully_generated": 0.01, "locally_edited": 0.97},
    "verdict": "locally_edited",
    "global": [
        {"id": "G1", "type": "branch_reliance", "semantic": 0.707, "trace": 0.293},
        {"id": "G2", "type": "image_freq_anomaly", "value": 0.001},
        {"id": "G3", "type": "image_noise_anomaly", "value": 0.011},
    ],
    "regions": [
        {
            "id": "E1",
            "bbox": [2, 2, 10, 10],
            "area_pct": 3.08,
            "mask_conf": 0.91,
            "attr_mass": 0.42,
            "freq_anomaly": 1.21,
            "noise_anomaly": 0.68,
        },  # fmt: skip
        {
            "id": "E2",
            "bbox": [40, 40, 10, 10],
            "area_pct": 0.9,
            "mask_conf": 0.77,
            "attr_mass": 0.1,
            "freq_anomaly": 2.4,
            "noise_anomaly": 1.5,
        },  # fmt: skip
    ],
}


def _c(text, ids, ctype="edited_region"):
    return {"claim_type": ctype, "text": text, "evidence_ids": ids}


def test_split_is_seeded_disjoint_and_20_percent():
    uids = [f"u{i}" for i in range(100)]
    dev, ev = E.split(uids)
    assert len(dev) == 20
    assert len(ev) == 80
    assert not set(dev) & set(ev)
    assert E.split(list(reversed(uids))) == (dev, ev)


@pytest.mark.parametrize(
    ("kind", "claim"),
    [
        ("M1 wrong number", _c("Region E1 shows a frequency anomaly of 1.21.", ["E1"])),
        (
            "M2 right number, wrong field",
            _c("Region E1 shows a frequency anomaly of 1.21.", ["E1"]),
        ),
        ("M3a non-existent identifier", _c("Region E1 covers 3.08% of the image.", ["E1"])),
        ("M3b uncited identifier", _c("Region E1 covers 3.08% of the image.", ["E1"])),
        ("M4 changed verdict", _c("The image is locally edited.", ["PRED"], "verdict")),
    ],
)
def test_each_catchable_mutation_is_made_and_caught_by_v2(kind, claim):
    assert not E.caught_v1(claim, RECORD)
    assert not E.caught_v2(claim, RECORD)
    m = E.mutate(claim, RECORD, kind, np.random.default_rng(0))
    assert m is not None
    assert m["text"] != claim["text"]
    assert E.caught_v2(m, RECORD), (kind, m["text"])


def test_v1_misses_the_wrong_field_and_uncited_identifier_mutants():
    rng = np.random.default_rng(0)
    c = _c("Region E1 shows a frequency anomaly of 1.21.", ["E1"])
    assert not E.caught_v1(E.mutate(c, RECORD, "M2 right number, wrong field", rng), RECORD)
    c2 = _c("Region E1 covers 3.08% of the image.", ["E1"])
    assert not E.caught_v1(E.mutate(c2, RECORD, "M3b uncited identifier", rng), RECORD)


def test_direction_mutation_is_made_and_not_applicable_without_a_direction_word():
    rng = np.random.default_rng(0)
    m = E.mutate(
        _c("E1 shows a High frequency anomaly (1.21).", ["E1"]),
        RECORD,
        "M5 reversed direction",
        rng,
    )
    assert m["text"] == "E1 shows a Low frequency anomaly (1.21)."
    assert (
        E.mutate(_c("E1 covers 3.08% of the image.", ["E1"]), RECORD, "M5 reversed direction", rng)
        is None
    )


def test_share_based_hr_gt_equals_v1_on_masks():
    rng = np.random.default_rng(3)
    for _ in range(30):
        mask = rng.random((64, 64)) > rng.uniform(0.2, 0.9)
        claims = [
            _c("x", ["E1"]),
            _c("y", ["E1", "E2"]),
            _c("z", ["G2"], "global"),
            _c("w", ["E5"]),
        ]
        report = {"verdict": "locally_edited", "claims": claims[: int(rng.integers(1, 5))]}
        shares = {e["id"]: v1.box_inside_fraction(e["bbox"], mask) for e in RECORD["regions"]}
        for label in ("edited", "real"):
            m = mask if label == "edited" else None
            sh = shares if label == "edited" else dict.fromkeys(shares, 0.0)
            want = v1.hr_gt_counts(report, label, m, RECORD)
            got = E._shares_counts(report["claims"], report["verdict"], label, sh, RECORD)
            assert got == want


def test_run_stops_unless_v1_reproduces_and_reports_on_the_evaluation_split():
    uids = [f"u{i}" for i in range(10)]
    claims = [_c("Region E1 covers 3.08% of the image.", ["E1"]),
              _c("Region E1 covers 68% of the image.", ["E1"])]  # fmt: skip
    rep = {"verdict": "locally_edited", "claims": claims, "limitations": ""}
    results = [{"uid": u, "first_report": rep, "final_report": rep} for u in uids]
    records = dict.fromkeys(uids, RECORD)
    labels = dict.fromkeys(uids, "edited")
    shares = {u: {"E1": 0.5, "E2": 0.0} for u in uids}
    good = {v: {"checkable_claims": 30, "wrong_claims": 0, "images": 10}
            for v in ("grounded_final", "no_verifier")}  # fmt: skip
    out = E.run(results, records, labels, set(), shares, good, n_boot=50, seed=1)
    assert out["split"]["evaluation"] == 8
    f = out["filtering"]["final"]
    assert f["claims"] == 16
    assert f["pass_v1"] == 16
    assert f["pass_v1_fail_v2"] == 8
    assert out["hr_gt"]["final, passing v2"]["region_checkable"] == 8
    assert out["removed_by_v2"]["final"]["removed_right"] == 8
    assert out["false_rejections"]["rejected_by_v2"] == 8
    bad = {v: {**x, "wrong_claims": 1} for v, x in good.items()}
    with pytest.raises(ValueError, match="do not reproduce"):
        E.run(results, records, labels, set(), shares, bad, n_boot=50, seed=1)
