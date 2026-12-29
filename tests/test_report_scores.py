"""Report scores (ANALYSIS_PLAN amendment of 29 Dec 2026): slot scoring equals ``hr_gt_counts``,
the whole-image reference, recall, the MLLM rows and the 'concentrates' check."""

from __future__ import annotations

import numpy as np
import pytest

from eviground.explain import verifier as v1
from reporting import report_scores as S

MASK = np.zeros((100, 100), dtype=bool)
MASK[0:50, 0:50] = True  # 25% of the image; two boxes below, one inside and one outside
RECORD = {
    "prediction": {"real": 0.1, "fully_generated": 0.1, "locally_edited": 0.8},
    "verdict": "locally_edited",
    "global": [{"id": "G1", "type": "branch_reliance", "semantic": 0.6, "trace": 0.4}],
    "regions": [
        {"id": "E1", "bbox": [0, 0, 40, 40], "area_pct": 16.0, "mask_conf": 0.9, "attr_mass": 0.5},
        {"id": "E2", "bbox": [60, 60, 30, 30], "area_pct": 9.0, "mask_conf": 0.8, "attr_mass": 0.0},
    ],
}
REPORT = {
    "verdict": "locally_edited",
    "claims": [
        {"claim_type": "verdict", "text": "Edited.", "evidence_ids": ["PRED"]},
        {
            "claim_type": "edited_region",
            "text": "E1 and E2 are edited.",
            "evidence_ids": ["E1", "E2"],
        },
        {"claim_type": "edited_region", "text": "Something is edited.", "evidence_ids": []},
        {"claim_type": "global", "text": "Semantic 0.6.", "evidence_ids": ["G1"]},
    ],
}
SHARES = {"u1": {e["id"]: v1.box_inside_fraction(e["bbox"], MASK) for e in RECORD["regions"]}}


def _row(report=REPORT, label="edited", part="diffseg_heldout", uid="u1"):
    return S.image_row(uid, report, RECORD, label, part)


def test_slot_scoring_equals_hr_gt_counts():
    want = v1.hr_gt_counts(REPORT, "edited", MASK, RECORD)
    got = S.counts(_row(), S.region_share(SHARES))
    assert {k: got[k] for k in S.COUNT_KEYS} == {k: want[k] for k in S.COUNT_KEYS}
    assert got == {"checkable": 4, "wrong": 2, "verdict_wrong": 0, "region_checkable": 3,
                   "region_wrong": 2}  # fmt: skip
    # a real image: no mask, every region slot is wrong, and the verdict too
    real = S.counts(_row(label="real", part="real"), S.region_share({}))
    assert real == {k: v1.hr_gt_counts(REPORT, "real", None, RECORD)[k] for k in S.COUNT_KEYS}


def test_unparsed_report_is_one_wrong_verdict():
    got = S.counts(_row(report=None), S.region_share(SHARES))
    assert got == dict(zip(S.COUNT_KEYS, (1, 1, 1, 0, 0), strict=True))


def test_whole_image_reference():
    row = _row()
    assert S.counts(row, S.whole_image_share({"u1": 0.25}))["region_wrong"] == 0
    assert S.counts(row, S.whole_image_share({"u1": 0.05}))["region_wrong"] == 3
    assert S.counts(row, S.whole_image_share({"u1": None}))["region_wrong"] == 3
    one = S.one_whole_box([row])[0]
    assert S.counts(one, S.whole_image_share({"u1": 0.25}))["region_checkable"] == 1
    # thresholds: 0.25 passes at 0.25, fails at 0.5
    assert S.counts(row, S.whole_image_share({"u1": 0.25}), 0.25)["region_wrong"] == 0
    assert S.counts(row, S.whole_image_share({"u1": 0.25}), 0.5)["region_wrong"] == 3


def test_ratio_and_paired_ci():
    ci = S.ratio_ci([1, 0, 1, 0], [2, 2, 2, 2], n_boot=500)
    assert 0.0 <= ci[0] <= 0.25 <= ci[1] <= 0.5
    assert S.ratio_ci([], []) is None
    d = S.paired_diff_ci([1, 1], [2, 2], [0, 0], [2, 2], n_boot=200)
    assert d["diff"] == pytest.approx(0.5)
    assert d["ci"] == [0.5, 0.5]


def test_recall_image_and_region_level():
    rows = [_row(), _row(uid="u2", report={"verdict": "locally_edited", "claims": []})]
    img = S.image_recall(rows, S.region_share(SHARES), n_boot=200)
    assert (img["all"]["n"], img["all"]["of"]) == (1, 2)
    comps = {
        "u1": {"sizes": [2500, 400], "small": 1, "inside": {"E1": [1.0, 0.0], "E2": [0.0, 0.05]}},
        "u2": {"sizes": [100], "small": 0, "inside": {}},
    }
    reg = S.region_recall(rows, comps, n_boot=200)
    assert (reg["all"]["n"], reg["all"]["of"], reg["all"]["small_components"]) == (1, 3, 1)


def test_mllm_rows_drop_flagged_images():
    keys = dict.fromkeys(S.COUNT_KEYS, "1")
    variants = ("grounded_final", "image_baseline", "image_baseline_all_boxes")
    rows = [{"uid": u, "variant": v, **keys} for u in ("a", "b") for v in variants]
    out = S.mllm_rows(rows, flagged={"b"})
    assert out["images"] == 1
    assert out["image_baseline_all_boxes"]["checkable"] == 1


def test_concentrates_counts_mass_against_area():
    rep = {"claims": [
        {"text": "The evidence concentrates in E1.", "evidence_ids": ["E1"]},   # 0.5 > 0.16
        {"text": "Evidence is concentrated in E2.", "evidence_ids": ["E2"]},    # 0.0 <= 0.09, zero
        {"text": "E1 and E2 hold the evidence.", "evidence_ids": ["E1", "E2"]},  # no 'concentrat'
        {"text": "It concentrates on G1.", "evidence_ids": ["G1"]},              # no E region
    ]}  # fmt: skip
    out = S.concentrates({"u1": rep}, {"u1": RECORD}, n_boot=200)
    assert out["claims"] == 2
    assert (out["at_or_below_area"]["n"], out["mass_zero"]["n"]) == (1, 1)
    kept = S.concentrates({"u1": rep}, {"u1": RECORD}, keep=lambda c, r: "E1" in c["evidence_ids"])
    assert kept["claims"] == 1


def test_reproduce_stops_on_a_difference():
    rows = [_row()]
    hashed = {"grounded_final": {"checkable_claims": 4, "wrong_claims": 2},
              "template_fixed": {"checkable_claims": 4, "wrong_claims": 2}}  # fmt: skip
    assert S.reproduce(rows, rows, SHARES, hashed)["ours"] == {"checkable": 4, "wrong": 2}
    hashed["template_fixed"]["wrong_claims"] = 3
    with pytest.raises(RuntimeError, match="stop"):
        S.reproduce(rows, rows, SHARES, hashed)


def test_template_rows_score_the_template_report():
    row = S.template_rows(["u1"], {"u1": RECORD}, {"u1": "edited"}, {"u1": "brgen"})[0]
    assert row["slots"] == ["E1", "E2"]
    assert row["verdict_wrong"] == 0


def test_main_reads_the_runs_folder_and_writes_the_scores(tmp_path):
    import csv
    import json

    (tmp_path / "verifier_v2").mkdir()
    (tmp_path / "cp6").mkdir()
    (tmp_path / "explain" / "p6_unified_ctx_seed42").mkdir(parents=True)
    ev = {"uid": "u1", "part": "diffseg_heldout", "label": "edited", "flagged": False,
          "evidence": RECORD}  # fmt: skip
    (tmp_path / "verifier_v2" / "p6_evidence_records_seed42.jsonl").write_text(json.dumps(ev))
    with open(tmp_path / "verifier_v2" / "p6_region_truth_seed42.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["uid", "region", "bbox", "inside_share", "mask_present"])
        w.writerows(["u1", k, "[]", repr(v), 1] for k, v in SHARES["u1"].items())
    rep = {"uid": "u1", "first_report": REPORT, "final_report": REPORT}
    (tmp_path / "cp6" / "p6_grounded_reports_seed42.jsonl").write_text(json.dumps(rep))
    hashed = {"grounded_final": {"checkable_claims": 4, "wrong_claims": 2},
              "template_fixed": {"checkable_claims": 3, "wrong_claims": 1}}  # fmt: skip
    (tmp_path / "cp6" / "cp6_analysis_seed42.json").write_text(
        json.dumps({"hr_gt": {"P6": hashed}})
    )
    with open(tmp_path / "cp6" / "ablation5_per_image_seed42.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["uid", "variant", *S.COUNT_KEYS])
        for v in ("grounded_final", "image_baseline", "image_baseline_all_boxes"):
            w.writerow(["u1", v, 4, 2, 0, 3, 2])
    idx = {"uid": "u1", "part": "diffseg_heldout", "area_fraction": 0.25}
    (tmp_path / "explain" / "p6_unified_ctx_seed42" / "p6_records.jsonl").write_text(
        json.dumps(idx)
    )
    assert S.main(["--runs", str(tmp_path), "--n-boot", "50"]) == 0
    out = json.loads((tmp_path / "report_scores" / "report_scores_seed42.json").read_text())
    assert out["reproduce"]["template"] == {"checkable": 3, "wrong": 1}
    assert out["region_recall"] == "pending: notebook 37"
    assert out["whole_image"]["same_claims"]["all"]["region_error"]["n"] == 0
    assert set(out["inputs_sha256"]) == set(S.INPUTS) - {"true_regions"}


def _record_with(regions):
    return {**RECORD, "regions": regions}


def test_confident_regions_largest_first_above_the_threshold():
    rec = _record_with([
        {"id": "E1", "bbox": [0, 0, 1, 1], "area_pct": 5.0, "mask_conf": 0.9},
        {"id": "E2", "bbox": [0, 0, 1, 1], "area_pct": 9.0, "mask_conf": 0.5},  # below 0.6
        {"id": "E3", "bbox": [0, 0, 1, 1], "area_pct": 7.0, "mask_conf": 0.6},
        {"id": "E4", "bbox": [0, 0, 1, 1], "area_pct": 7.0, "mask_conf": 0.7},  # tie: record order
        {"id": "A1", "bbox": [0, 0, 1, 1], "area_pct": 50.0, "mask_conf": 0.9},
    ])  # fmt: skip
    assert S.confident_regions(rec) == ["E3", "E4", "E1"]


def test_largest_and_same_count_templates():
    rows = [_row()]  # our report has 3 region slots (E1, E2, no region)
    largest = S.largest_rows(rows, {"u1": RECORD})
    assert largest[0]["slots"] == ["E1"]
    same, short = S.same_count_rows(rows, {"u1": RECORD})
    assert same[0]["slots"] == ["E1", "E2", None]
    assert short == 1
    got = S.counts(same[0], S.region_share(SHARES))
    assert (got["region_checkable"], got["region_wrong"]) == (3, 2)


def test_paired_by_source_is_zero_against_itself():
    rows = [_row(), _row(uid="u2", part="brgen")]
    shares = {**SHARES, "u2": SHARES["u1"]}
    out = S.paired_by_source(rows, S.region_share(shares), rows, S.region_share(shares), n_boot=50)
    assert out["all"]["hr_gt"] == {"diff": 0.0, "ci": [0.0, 0.0]}
    assert out["real"]["hr_gt"] is None
