"""reporting.number_strict: decimal-exact number check (post hoc, 30 Dec 2026)."""

from decimal import Decimal

import pytest

from eviground.explain import verifier as v1
from reporting import number_strict as NS

RECORD = {
    "prediction": {"real": 0.02, "fully_generated": 0.01, "locally_edited": 0.97},
    "verdict": "locally_edited",
    "global": [{"id": "G3", "type": "image_noise_anomaly", "value": 0.0115}],
    "regions": [
        {
            "id": "E1",
            "bbox": [2, 2, 10, 10],
            "area_pct": 3.08,
            "mask_conf": 0.9125,
            "freq_anomaly": 1.21,
            "noise_anomaly": 0.68,
        },  # fmt: skip
        {
            "id": "E2",
            "bbox": [40, 40, 10, 10],
            "area_pct": 0.9,
            "mask_conf": 0.77,
            "freq_anomaly": 2.4,
            "noise_anomaly": 1.5,
        },  # fmt: skip
    ],
}


def _c(text, ids, ctype="edited_region"):
    return {"claim_type": ctype, "text": text, "evidence_ids": ids}


def test_rounded_half_up_from_decimal_form():
    assert NS.rounded(0.0115, 3) == Decimal("0.012")  # binary float would give 0.011
    assert NS.rounded(0.2865, 3, 100) == Decimal("28.650")
    assert NS.rounded(2.5, 0) == Decimal("3")


@pytest.mark.parametrize(
    "token,pct,ok",
    [
        ("0.91", False, True),  # 0.9125 -> 0.91
        ("0.913", False, True),  # 0.9125 -> 0.913 (half up)
        ("0.912", False, False),
        ("0.9", False, True),
        ("3.08", True, True),  # area_pct
        ("3.1", True, True),
        ("3.0", True, False),
        ("91.25", True, True),  # 100 x mask_conf
        ("91.3", True, True),
        ("91.2", True, False),
    ],
)
def test_strict_match(token, pct, ok):
    vals = v1._values(RECORD["regions"][0])
    assert NS.strict_match(token, pct, vals) is ok


def test_strict_rejects_what_v1_tolerates():
    c = _c("E1 has mask confidence 0.92.", ["E1"])  # within v1's 2% of 0.9125
    assert not v1.check_claim(c, RECORD)
    assert NS.check_claim_strict(c, RECORD) == [
        ("b-strict", "the number 0.92 matches no cited value")
    ]


def test_counts_and_other_rules_unchanged():
    assert not NS.check_claim_strict(
        _c("There are 2 edited regions, E1 and E2.", ["E1", "E2"]), RECORD
    )
    errs = NS.check_claim_strict(_c("E9 covers 3.08% of the image.", ["E9"]), RECORD)
    assert any(r == "a" for r, _ in errs)


def test_graded_mutants_skip_round_back_and_keep_decimals():
    base = [("u1", _c("E1 covers 3.08% of the image.", ["E1"]))]
    g = NS.graded_mutants(base, {"u1": RECORD})
    assert [m["text"] for _, m in g[0.005]["mutants"]] == ["E1 covers 3.10% of the image."]
    short = NS.graded_mutants([("u1", _c("E1 covers 3.1% of the image.", ["E1"]))], {"u1": RECORD})
    assert short[0.005]["mutants"] == []  # 3.1155 -> 3.1
    assert short[0.005]["skipped"] == 1
    texts = {r: [m["text"] for _, m in g[r]["mutants"]] for r in (0.1, -0.5)}
    assert texts[0.1] == ["E1 covers 3.39% of the image."]
    assert texts[-0.5] == ["E1 covers 1.54% of the image."]


def test_graded_mutants_ignore_counts():
    base = [("u1", _c("There are 2 edited regions, E1 and E2.", ["E1", "E2"]))]
    g = NS.graded_mutants(base, {"u1": RECORD})
    assert all(v["claims_with_numbers"] == 0 for v in g.values())


def test_rescore_counts_claims_v1_keeps_and_strict_rejects():
    rep = {"claims": [_c("E1 has mask confidence 0.92.", ["E1"]), _c("E1 covers 3.08%.", ["E1"])]}
    res = NS.rescore([{"uid": "u1", "first_report": rep, "final_report": None}], {"u1": RECORD})
    assert res["first pass"]["claims"] == 2
    assert res["first pass"]["pass_v1"] == 2
    assert res["first pass"]["pass_v1_fail_strict"] == 1
    assert res["final"] == {"examples": []}
