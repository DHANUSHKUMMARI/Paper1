"""Phase C T4 gate (research lead, 1 Dec 2026): verdict, references, FAIL path."""

import json

import pytest

from eviground.eval import gate


def _p1(head, mean_acc, real):
    per = {g: {"acc": mean_acc, "acc_real": real, "images": 10} for g in ("adm", "sd14")}
    return {"table": {head: {"raw": {"per_generator": per, "mean_acc": mean_acc}}}}


def _p2(iou, found=486):
    return {"all": {"images": found, "iou_edited": iou}, "dev_found": found}


def _results(iou=0.50, det_acc=0.78, det_real=0.99):
    return {
        "s42_p1": _p1(gate.UNI_HEAD, 0.85, 0.97),
        "s42_p2": {"p2": {"all": {"iou_edited": 0.48}}, "p2_dev": _p2(iou)},
        "s42_p3": {"p3": {"unseen_methods": {"iou_edited": 0.3}}},
        "det_p1": _p1(gate.DET_HEAD, det_acc, det_real),
    }


_LOG = {b: {"status": "done"} for b in gate.STAGE_A}


def test_thresholds_are_the_l4_references_minus_the_margins():
    assert gate.threshold(gate.REFS["G2"]) == pytest.approx(0.4601339042612494)
    assert gate.threshold(gate.REFS["G3"]) == pytest.approx(0.7546093749999999)
    assert gate.threshold(gate.REFS["G4"]) == pytest.approx(0.9661197916666666)


def test_gate_passes():
    v = gate.verdict(_LOG, _results())
    assert v["pass"] is True
    assert gate.failed(v) == []


def test_g1_fails_on_a_failed_block():
    log = {**_LOG, "s42_p3": {"status": "failed"}}
    v = gate.verdict(log, _results())
    assert v["checks"]["G1"]["pass"] is False
    assert v["pass"] is False


def test_g1_fails_on_a_skipped_or_missing_block():
    log = {k: v for k, v in _LOG.items() if k != "det_p1"}
    assert gate.verdict(log, _results())["checks"]["G1"]["pass"] is False


def test_g1_fails_on_a_nan_in_the_outputs():
    res = _results()
    res["s42_p3"]["p3"]["unseen_methods"]["iou_edited"] = float("nan")
    v = gate.verdict(_LOG, res)
    assert v["checks"]["G1"]["non_finite"]["s42_p3"] == 1
    assert v["pass"] is False


def test_g1_fails_on_inf():
    res = _results()
    res["s42_p1"]["table"][gate.UNI_HEAD]["raw"]["mean_acc"] = float("inf")
    assert gate.verdict(_LOG, res)["checks"]["G1"]["pass"] is False


_G2_CASES = [(0.4602, True), (0.4601339042612494, True), (0.4600, False)]


@pytest.mark.parametrize(("iou", "ok"), _G2_CASES)
def test_g2_on_either_side_of_the_threshold(iou, ok):
    assert gate.verdict(_LOG, _results(iou=iou))["checks"]["G2"]["pass"] is ok


def test_g2_fails_unless_exactly_486_dev_images():
    res = _results()
    res["s42_p2"]["p2_dev"] = _p2(0.60, found=485)
    c = gate.verdict(_LOG, res)["checks"]["G2"]
    assert c["pass"] is False
    assert c["reason"] == "dev uids found 485, expected 486"


def test_g2_uses_only_the_dev_uids():
    records = [{"uid": "dev1"}, {"uid": "test9"}, {"uid": "dev2"}]
    kept = gate.dev_records(records, ["dev1", "dev2", "dev3"])
    assert [r["uid"] for r in kept] == ["dev1", "dev2"]


def test_g2_ignores_the_all_images_iou():
    res = _results(iou=0.50)
    res["s42_p2"]["p2"]["all"]["iou_edited"] = 0.01  # all 2,434: reported only
    v = gate.verdict(_LOG, res)
    assert v["checks"]["G2"]["pass"] is True
    assert v["reported"]["p2_all_iou_edited"] == 0.01


def test_g3_fails_below_the_detection_threshold():
    v = gate.verdict(_LOG, _results(det_acc=0.75))
    assert v["checks"]["G3"]["pass"] is False
    assert v["checks"]["G4"]["pass"] is True
    assert v["pass"] is False


def test_g4_fails_below_the_detection_real_threshold():
    v = gate.verdict(_LOG, _results(det_real=0.96))
    assert v["checks"]["G4"]["pass"] is False
    assert v["checks"]["G3"]["pass"] is True
    assert v["pass"] is False


def test_g4_is_the_mean_over_generators_of_acc_real():
    det = _p1(gate.DET_HEAD, 0.8, 0.0)
    det["table"][gate.DET_HEAD]["raw"]["per_generator"]["adm"]["acc_real"] = 1.0
    det["table"][gate.DET_HEAD]["raw"]["per_generator"]["sd14"]["acc_real"] = 0.94
    assert gate.p1_raw(det, gate.DET_HEAD) == (0.8, pytest.approx(0.97))


def test_unified_numbers_are_reported_never_gated():
    res = _results()
    res["s42_p1"] = _p1(gate.UNI_HEAD, 0.10, 0.10)  # far below the CP3 values
    v = gate.verdict(_LOG, res)
    assert v["pass"] is True
    assert v["reported"]["unified_s42_p1"]["cp3_reference"] == gate.CP3_UNIFIED


def test_reused_blocks_count_as_done_on_a_resume():
    log = {b: {"status": "reused"} for b in gate.STAGE_A}
    assert gate.verdict(log, _results())["pass"] is True


def test_check_refs_matches_the_source_records_and_refuses_a_change():
    cp4 = {"p1": {"detection": {"raw": {
        "mean_acc": 0.7846093749999999,
        "per_generator": {g: {"acc_real": 0.9961197916666666} for g in ("a", "b")},
    }}}}  # fmt: skip
    ctx = {"p2": {"model": {"all": {"iou_edited": 0.5101339042612494}}}}
    gate.check_refs(cp4, ctx)
    ctx["p2"]["model"]["all"]["iou_edited"] = 0.51
    with pytest.raises(ValueError, match="G2"):
        gate.check_refs(cp4, ctx)


def test_require_pass(tmp_path):
    path = tmp_path / "gate.json"
    with pytest.raises(RuntimeError, match="no gate record"):
        gate.require_pass(path, "T4 fp16, parity failed")
    path.write_text(json.dumps({"pass": False, "hardware_label": "T4 fp16, parity failed"}))
    with pytest.raises(RuntimeError, match="FAILED"):
        gate.require_pass(path, "T4 fp16, parity failed")
    path.write_text(json.dumps({"pass": True, "hardware_label": "L4 bf16"}))
    with pytest.raises(RuntimeError, match="not on"):
        gate.require_pass(path, "T4 fp16, parity failed")
    path.write_text(json.dumps({"pass": True, "hardware_label": "T4 fp16, parity failed"}))
    assert gate.require_pass(path, "T4 fp16, parity failed")["pass"] is True


def test_fail_path_order_finish_release_raise(tmp_path):
    calls = []
    path = tmp_path / "phase_c_gate_seed42.json"
    record = gate.verdict(_LOG, _results(det_acc=0.5))

    def finish():
        assert path.is_file()  # the gate record is written first
        calls.append("finish")

    with pytest.raises(RuntimeError, match="G3"):
        gate.on_fail(record, path, finish=finish, release=lambda: calls.append("release"))
    assert calls == ["finish", "release"]
    assert json.loads(path.read_text())["pass"] is False


def test_g2_needs_the_frozen_cp4_dev_split():
    gate.check_dev_split({"dev_sha256": gate.DEV_SPLIT_SHA256})
    with pytest.raises(ValueError, match="not the frozen CP4 split"):
        gate.check_dev_split({"dev_sha256": "0" * 64})


def test_a_changed_dev_split_forces_the_p2_block_to_rerun(tmp_path):
    from eviground.eval import phasec

    prov = {"code": "abc", "dev_split": gate.DEV_SPLIT_SHA256}
    calls = []

    def run(provenance):
        log = {}
        phasec.run_block(
            "s42_p2", 0.0, lambda: calls.append(1) or {"x": 1}, out_dir=tmp_path, log=log,
            t0=0.0, cu_cap=10.0, clock=lambda: 0.0, provenance=provenance,
        )
        return log["blocks"]["s42_p2"]

    assert run(prov)["status"] == "done"
    assert run(prov)["status"] == "reused"
    again = run({**prov, "dev_split": "0" * 64})
    assert again["status"] == "rerun"
    assert again["changed_inputs"] == ["dev_split"]
    assert len(calls) == 2
