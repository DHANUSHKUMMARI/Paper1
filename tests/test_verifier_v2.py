"""Verifier v2 (post hoc, ANALYSIS_PLAN 29 Dec 2026): the review's three accepted false claims must
fail, v1 is unchanged, and numbers whose field cannot be identified are counted, not guessed."""

from eviground.explain import verifier as v1
from eviground.explain import verifier_v2 as v2

RECORD = {  # the Fig. 4 values that matter (the review's test record)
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
            "bbox": [12, 40, 68, 30],
            "area_pct": 3.08,
            "mask_conf": 0.91,
            "attr_mass": 0.42,
            "freq_anomaly": 1.21,
            "noise_anomaly": 0.68,
        },  # fmt: skip
        {
            "id": "E2",
            "bbox": [100, 5, 20, 20],
            "area_pct": 0.9,
            "mask_conf": 0.77,
            "attr_mass": 0.1,
            "freq_anomaly": 2.4,
            "noise_anomaly": 1.5,
        },  # fmt: skip
    ],
}


def _claim(text, ids, ctype="edited_region"):
    return {"claim_type": ctype, "text": text, "evidence_ids": ids}


def _rules(res):
    return {r for r, _ in res["errors"]}


def test_the_reviews_three_false_claims_pass_v1_and_fail_v2():
    area = _claim("Region E1 covers 68% of the image.", ["E1"])
    ghost = _claim(
        "Region E9 shows a frequency anomaly of 1.21 and was inpainted with Photoshop.", ["E1"]
    )
    real = _claim("The image is a real photograph.", ["PRED"], "verdict")
    for c in (area, ghost, real):
        assert v1.check_claim(c, RECORD) == []  # v1 unchanged: all three accepted
    assert "b2" in _rules(v2.check_claim(area, RECORD))
    assert "ids" in _rules(v2.check_claim(ghost, RECORD))
    assert "verdict" in _rules(v2.check_claim(real, RECORD))


def test_right_claims_pass_v2():
    ok = [
        _claim("Region E1 covers 3.08% of the image.", ["E1"]),
        _claim("Region E1 shows a frequency anomaly of 1.21 and a noise anomaly of 0.68.", ["E1"]),
        _claim("The mask confidence of E1 is 0.91.", ["E1"]),
        _claim("The image is locally edited with a confidence of 0.97.", ["PRED"], "verdict"),
        _claim(
            "The model relies on the semantic branch (0.707) more than the trace branch (0.293).",
            ["G1"],
            "global",
        ),  # fmt: skip
        _claim("There are 2 edited regions, E1 and E2.", ["E1", "E2"]),
        _claim("The probability that the image is real is low, at 0.02.", ["PRED"], "limitation"),
    ]
    for c in ok:
        res = v2.check_claim(c, RECORD)
        assert res["errors"] == [], (c["text"], res["errors"])


def test_box_coordinates_never_match():
    c = _claim("Region E1 starts at 12 and spans 68.", ["E1"])  # bbox numbers, no other field
    res = v2.check_claim(c, RECORD)
    assert res["errors"]
    assert res["unclear"] == 2  # no field named: counted, not guessed


def test_right_number_on_the_wrong_field_fails():
    c = _claim("Region E1 shows a noise anomaly of 1.21.", ["E1"])  # 1.21 is the frequency value
    assert v1.check_claim(c, RECORD) == []
    assert "b2" in _rules(v2.check_claim(c, RECORD))


def test_an_uncited_but_existing_identifier_fails():
    c = _claim("Region E2 shows a frequency anomaly of 1.21.", ["E1"])
    assert "ids" in _rules(v2.check_claim(c, RECORD))


def test_negated_or_probability_statements_are_not_verdict_assertions():
    for text in (
        "The image is not a real photograph.",
        "The probability of a real photograph is 0.02.",
    ):
        res = v2.check_claim(_claim(text, ["PRED"], "global"), RECORD)
        assert "verdict" not in _rules(res), text


def test_unclear_fields_fall_back_to_v1_without_bbox_and_are_counted():
    c = _claim("E1 has a value of 0.91.", ["E1"])  # no field cue
    res = v2.check_claim(c, RECORD)
    assert res["errors"] == []
    assert res["unclear"] == 1


def test_limitations_text_is_checked():
    good = {"verdict": "locally_edited", "confidence": 0.97, "claims": [],
            "limitations": "The noise ratio of E1 (0.68) is a ratio, not proof."}  # fmt: skip
    bad = {**good, "limitations": "Region E7 covers 40% of the image, which is a real photograph."}
    assert v2.check_limitations(good, RECORD)["errors"] == []
    rules = {r for r, _ in v2.check_limitations(bad, RECORD)["errors"]}
    assert {"ids", "b2", "verdict"} <= rules


def test_verify_keeps_v1_rules_and_adds_v2():
    report = {"verdict": "locally_edited", "confidence": 0.97, "limitations": "",
              "claims": [_claim("Region E1 covers 68% of the image.", ["E1"]),
                         _claim("Region E1 covers 3.08% of the image.", ["E1"]),
                         _claim("Region E3 covers 3.08% of the image.", ["E3"])]}  # fmt: skip
    out = v2.verify(report, RECORD)
    assert [len(c["errors"]) > 0 for c in out["checked"]] == [True, False, True]
    assert "a" in {r for r, _ in out["checked"][2]["errors"]}  # v1's rule (a) is kept
    assert len(out["passed"]) == 1
    assert out["limitations"]["errors"] == []
