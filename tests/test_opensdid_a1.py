"""A1 on OpenSDID (amendment of 31 Dec 2026): the three systems from ``report_scores`` only, the
template-verdict check, the ``hr_gt_counts`` sample check, the decision rule, the two verdict passes
and the clustered intervals."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from eviground.eval import stage3d
from eviground.explain import verifier as v1
from reporting import opensdid_a1 as A
from reporting import report_scores as S

MASK = np.zeros((100, 100), dtype=bool)
MASK[0:50, 0:50] = True
MASK[80:90, 80:90] = True  # a second true region
REGIONS = [
    {"id": "E1", "bbox": [0, 0, 40, 40], "area_pct": 16.0, "mask_conf": 0.9, "attr_mass": 0.5},
    {"id": "E2", "bbox": [60, 0, 30, 30], "area_pct": 9.0, "mask_conf": 0.8, "attr_mass": 0.0},
    {"id": "E3", "bbox": [80, 80, 10, 10], "area_pct": 1.0, "mask_conf": 0.7, "attr_mass": 0.0},
]


def _record(verdict="locally_edited", regions=REGIONS):
    return {
        "prediction": {"real": 0.1, "fully_generated": 0.1, "locally_edited": 0.8},
        "verdict": verdict,
        "global": [{"id": "G1", "type": "branch_reliance", "semantic": 0.6, "trace": 0.4}],
        "regions": copy.deepcopy(regions),
    }


def _report(verdict="locally_edited", ids=("E2", "E3")):
    return {
        "verdict": verdict,
        "claims": [
            {"claim_type": "verdict", "text": "x", "evidence_ids": ["PRED"]},
            *({"claim_type": "edited_region", "text": "x", "evidence_ids": [i]} for i in ids),
        ],
    }


UIDS = ["e1", "e2", "e3", "g1", "r1"]
LABELS = {"e1": "edited", "e2": "edited", "e3": "edited", "g1": "generated", "r1": "real"}
GEN = {"e1": "flux", "e2": "sd15", "e3": "sd15", "g1": "flux", "r1": "sdxl"}
CLUSTER = {"e1": "p1", "e2": "p2", "e3": "p3", "g1": "p4", "r1": "p1"}
RECORDS = {u: _record() for u in UIDS}
RECORDS["r1"]["verdict"] = "real"
REPORTS = {u: {"uid": u, "final_report": _report(RECORDS[u]["verdict"])} for u in UIDS}
TRUTH = {u: stage3d.true_regions(MASK, REGIONS) for u in UIDS if LABELS[u] == "edited"}


def _rows(reports=REPORTS, records=RECORDS):
    return A.system_rows(reports, records, LABELS)


def test_three_systems_use_report_scores_rows():
    rows, check = _rows()
    assert check["templates_given_the_record_verdict"] == 0
    lm = {r["uid"]: r for r in rows["language_model"]}
    big = {r["uid"]: r for r in rows["largest"]}
    assert lm["e1"]["slots"] == ["E2", "E3"]
    assert big["e1"]["slots"] == ["E1"]  # the largest confident E region only
    assert {r["uid"]: r["slots"] for r in rows["template"]}["e1"] == ["E1", "E2", "E3"]


def test_missing_or_different_final_report_gives_templates_the_record_verdict():
    reports = copy.deepcopy(REPORTS)
    reports["e1"]["final_report"] = None
    reports["e2"]["final_report"]["verdict"] = "real"  # cannot happen after the verifier; tested
    rows, check = _rows(reports)
    assert check["final_reports_missing"] == 1
    assert check["final_verdict_differs_from_record"] == 1
    lm = {r["uid"]: r for r in rows["language_model"]}
    big = {r["uid"]: r for r in rows["largest"]}
    assert lm["e1"]["verdict_wrong"] == 1
    assert lm["e2"]["verdict_wrong"] == 1
    assert big["e1"]["verdict_wrong"] == 0
    assert big["e2"]["verdict_wrong"] == 0


def test_sample_check_equals_hr_gt_counts_and_stops_on_a_difference():
    rows, _ = _rows()
    shares = {u: t["shares"] for u, t in TRUTH.items()}
    masks = {u: (MASK if LABELS[u] == "edited" else None) for u in UIDS}
    out = A.sample_check(rows, REPORTS, RECORDS, LABELS, shares, masks)
    assert all(v["equal"] for v in out.values())
    bad = {**shares, "e1": {**shares["e1"], "E2": 0.5}}  # a share that is not the mask's
    with pytest.raises(RuntimeError, match="differ from hr_gt_counts"):
        A.sample_check(rows, REPORTS, RECORDS, LABELS, bad, masks)


def test_decision_needs_the_whole_ci_below_zero():
    assert A.decision({"diff": -0.2, "ci": [-0.3, -0.01]}) == "Template advantage confirmed"
    assert A.decision({"diff": -0.2, "ci": [-0.3, 0.0]}) == "not confirmed"
    assert A.decision({"diff": 0.1, "ci": [0.05, 0.2]}) == "not confirmed"
    assert A.decision(None).startswith("not confirmed")


def test_scores_primary_secondary_and_descriptive():
    rows, _ = _rows()
    out = A.scores(rows, TRUTH, GEN, CLUSTER, late=["r1"], n_boot=200)
    main = out["by_rule"]["0.1"]
    lm, big = main["systems"]["language_model"], main["systems"]["largest"]
    # E1 is 100% inside, E2 0%, E3 100% inside the second region
    assert lm["region_claims"] == 6
    assert lm["scores"]["region_error"]["n"] == 3
    assert big["region_claims"] == 3
    assert big["scores"]["region_error"]["n"] == 0
    assert out["primary"]["diff"] == pytest.approx(0 - 0.5)
    assert out["primary"]["decision"] in ("Template advantage confirmed", "not confirmed")
    assert lm["image_recall"]["rate"] == 1.0
    assert lm["region_recall"]["rate"] == 0.5
    assert big["region_recall"]["rate"] == 0.5
    assert main["role"] == "primary"
    assert out["by_rule"]["0.5"]["role"].startswith("secondary")
    assert out["verdict_accuracy"]["late_reports"]["on_partial_fakes"] == 0
    assert out["verdict_accuracy"]["without_late_reports"]["language_model"]["all"]["of"] == 4
    # the entire fake is called edited: its region claims count as wrong (no mask)
    nomask = out["descriptive"]["region_claims_without_mask"]["language_model"]["generated"]
    assert nomask["region_claims"] == 2
    assert nomask["reports_with_region_claim"] == 1
    assert set(out["descriptive"]["by_editor"]) == {"flux", "sd15"}
    assert out["descriptive"]["whole_image_box"]["0.1"]["scores"]["region_error"]["n"] == 0


def test_clustered_interval_equals_image_interval_with_one_image_per_cluster():
    rng = np.random.default_rng(1)
    num, den = rng.integers(0, 3, 50), rng.integers(1, 4, 50)
    one = [f"c{i}" for i in range(50)]
    assert S.ratio_ci(num, den, 500) == S.ratio_ci(num, den, 500, clusters=one)
    two = [f"c{i // 2}" for i in range(50)]
    assert S.ratio_ci(num, den, 500, clusters=two) != S.ratio_ci(num, den, 500)
    sums = S.cluster_sums([num], two)[0]
    assert len(sums) == 25
    assert sums.sum() == num.sum()


def test_verdict_passes_counts_and_reasons():
    recs = {"a": _record("locally_edited"), "b": _record("real"), "c": _record("fully_generated")}
    labels = {"a": "edited", "b": "edited", "c": "generated"}
    p = lambda r, g, e: {"real": r, "generated": g, "edited": e}  # noqa: E731
    scoring = {"a": {"label_pred": "edited", "probs": p(0.2, 0.1, 0.9)},
               "b": {"label_pred": "edited", "probs": p(0.4, 0.1, 0.51)},
               "c": {"label_pred": "real", "probs": p(0.30, 0.29, 0.2)}}  # fmt: skip
    bundle = {"a": p(0.2, 0.1, 0.9), "b": p(0.4, 0.1, 0.49), "c": p(0.29, 0.30, 0.2)}
    out = A.verdict_passes(scoring, bundle, recs, labels)
    assert out["differ"] == 2
    assert out["differ_by_class"] == {"edited": 1, "generated": 1}
    reasons = {r["uid"]: r["reason"] for r in out["images"]}
    assert reasons["b"].startswith("P(edited) on opposite sides")
    assert reasons["c"].startswith("P(edited) below 0.5 in both")
    assert out["confusion_scoring_pass"]["edited -> edited"] == 2
    assert out["confusion_bundle_pass"]["edited -> edited"] == 1


def test_per_image_rows_hold_what_recomputes_the_scores():
    rows, _ = _rows()
    out = A.per_image(rows, TRUTH, GEN, CLUSTER, late=["r1"])
    assert len(out) == 3 * len(UIDS)
    e1 = next(r for r in out if r["uid"] == "e1" and r["system"] == "language_model")
    assert e1["slot_shares"] == [0.0, 1.0]
    assert e1["true_regions"] == 2
    big_e1 = next(r for r in out if (r["uid"], r["system"]) == ("e1", "largest"))
    assert big_e1["claims"] is None
    assert next(r for r in out if r["uid"] == "r1")["late_report"] is True
    assert v1.BOX_INSIDE_MIN == S.MAIN_T == 0.1


def test_notebook_44_checks_the_hashes_recorded_in_the_plan_and_runs_on_cpu(monkeypatch):
    import json
    import re
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo / "tools" / "notebooks"))
    import make_nb44

    plan = (repo / "docs" / "ANALYSIS_PLAN.md").read_text()
    block = make_nb44.C02[make_nb44.C02.index("EXPECTED = {") :]
    hashes = dict(re.findall(r"'(\w+)': '([0-9a-f]{64})'", block[: block.index("}")]))
    assert len(hashes) == 10
    for name, sha in hashes.items():
        assert sha[:12] in plan, name  # each verified hash is cited in the plan
    meta = json.loads((repo / make_nb44.TARGET).read_text())["metadata"]
    assert "accelerator" not in meta
    assert "gpuType" not in json.dumps(meta)
    assert "A1_CAP_CU = 0.3 " in make_nb44.C02
    assert "EST_CU = 0.1 " in make_nb44.C02
