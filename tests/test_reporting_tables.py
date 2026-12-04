"""reporting.inputs, reporting.tables and reporting.results_md on a fake Drive."""

import csv
import json

import pytest

from reporting import fake, inputs, registry, results_md, tables


def _drive(tmp_path, skip=()):
    fake.write(tmp_path, skip)
    return inputs.load_all(tmp_path)


def _all(srcs):
    return {n: b(srcs) for n, b in tables.BUILDERS.items()}


def test_every_row_carries_split_version_hardware_and_its_source_hash(tmp_path):
    srcs = _drive(tmp_path)
    for name, rows in _all(srcs).items():
        assert rows, name
        for r in rows:
            assert set(tables.FIELDS) <= set(r)
            assert r["split"] in ("dev", "val", "test")
            assert r["version"]
            assert r["hardware"]
            assert r["sha256"] == registry.sha256(tmp_path / r["source"])


def test_a_missing_file_is_pending_with_its_name(tmp_path):
    srcs = _drive(tmp_path, skip=("cp6_analysis",))
    rows = [r for r in tables.explanations(srcs) if r["key"].startswith(("hr_gt.", "criterion_1"))]
    assert all(registry.is_pending(r["value"]) for r in rows)
    assert rows[0]["value"]["PENDING"] == "cp6_analysis_seed42.json"
    assert rows[0]["sha256"] == ""
    assert rows[0]["hardware"] == registry.PENDING_TEXT


def test_a_missing_key_is_pending_and_names_the_path(tmp_path):
    srcs = _drive(tmp_path)
    del srcs["cp8_generation"]["data"]["full"]["tar"]
    r = next(r for r in tables.cp8_generation(srcs) if r["metric"] == "tar_images")
    assert r["value"]["why"] == "missing key full.tar.images"


def test_hardware_comes_from_the_record(tmp_path):
    srcs = _drive(tmp_path)
    assert {r["hardware"] for r in tables.cp4_dev(srcs)} == {"NVIDIA L4"}
    assert {r["hardware"] for r in tables.explanations(srcs)} == {"cpu", "human read", "Tesla T4"}
    assert {r["hardware"] for r in tables.data_integrity(srcs)} == {"cpu"}
    assert {r["hardware"] for r in tables.t4_gate_attempt(srcs)} == {"T4 fp16, parity failed"}


def test_t4_gate_rows_never_enter_another_table(tmp_path):
    srcs = _drive(tmp_path)
    built = _all(srcs)
    tables.check_t4_isolated(built)
    bad = dict(built)
    bad["cp4_dev"] = built["cp4_dev"] + built["t4_gate_attempt"][:1]
    with pytest.raises(registry.RegistryError, match="T4 gate rows"):
        tables.check_t4_isolated(bad)
    assert built["t4_gate_attempt"][0]["table"] == tables.T4_TITLE


def test_only_named_files_are_read(tmp_path):
    _drive(tmp_path)
    stray = tmp_path / "runs" / "phase_c" / "block_s42_p1.json"
    stray.write_text(json.dumps({"p1": {"detection": {"raw": {"mean_acc": 0.99}}}}))
    srcs = inputs.load_all(tmp_path)
    assert set(srcs) == set(inputs.FILES)
    assert all(
        r["source"] != "runs/phase_c/block_s42_p1.json"
        for rows in _all(srcs).values()
        for r in rows
    )


def test_tex_writes_pending_and_csv_keeps_full_precision(tmp_path):
    srcs = _drive(tmp_path, skip=("cp8_generation",))
    rows = tables.faithfulness(srcs)
    rows[0] = {**rows[0], "value": 0.123456789}
    tex = tables.write_tex(rows + tables.cp8_generation(srcs), tmp_path / "t.tex", "CP5_x")
    text = tex.read_text()
    assert "\\PENDING{cp8\\_generation\\_seed42.json}" in text
    assert "0.1235" in text
    out = tables.write_csv(rows, tmp_path / "t.csv")
    with open(out) as fh:
        first = next(csv.DictReader(fh))
    assert first["value"] == "0.123456789"


def test_results_md_lists_hashes_and_the_matrix_statuses(tmp_path):
    srcs = _drive(tmp_path)
    built = _all(srcs)
    built["phase_c_test"] = tables.phase_c(
        {
            "p1": {"detection": registry.pending("p1.csv")},
            "seeds": {},
            "p2_ci": registry.pending("p2.csv"),
        }
    )
    rows = results_md.matrix(built)

    def m(c, start):
        return next(
            r["status"]
            for r in rows
            if r["contribution"] == c and r["experiment"].startswith(start)
        )

    assert m("C1", "P1 cross-generator d") == "PENDING"
    assert m("C1", "CP4 gate on the dev s") == "FAIL"
    assert m("C2", "CP6 criterion 1: eve") == "PASS"
    assert m("C3", "CP5 token deletion, d") == "PASS"
    assert m("C4", "CP8 Claims-Edit gener") == "FAIL"
    text = results_md.render(built, {"cp4_dev": "cp4_dev.csv"}, "test")
    assert srcs["cp4_dev"]["sha256"] in text
    assert "T4 gate attempt (not used for results)" not in text.split("## Outputs")[0]


def test_status_reads_verdicts_and_booleans():
    assert results_md.status(True) == "PASS"
    assert results_md.status("FAIL") == "FAIL"
    assert results_md.status(registry.pending("x")) == "PENDING"
    assert results_md.status(0.5) == "REPORTED"


def test_cp6_criterion_2_comes_from_the_exported_read(tmp_path):
    built = _all(_drive(tmp_path))
    rows = {
        r["metric"]: r["value"] for r in built["explanations"] if r["row"] == "P6 30 reports read"
    }
    assert rows == {"criterion_2_passes": False, "unsupported_reports": 2, "reports_read": 30}
    status = next(
        m["status"]
        for m in results_md.matrix(built)
        if m["experiment"].startswith("CP6 criterion 2")
    )
    assert status == "FAIL"
    missing = _all(_drive(tmp_path / "x", skip=("cp6_read30",)))
    status = next(
        m["status"]
        for m in results_md.matrix(missing)
        if m["experiment"].startswith("CP6 criterion 2")
    )
    assert status == "PENDING"


def test_list_indexes_and_the_added_rows(tmp_path):
    srcs = _drive(tmp_path)
    assert inputs.get(srcs["cp5_token_deletion"], "randomization.validation.decoder.-1.step") == (
        "semantic_lora"
    )
    assert inputs.get(srcs["cp5_token_deletion"], "randomization.validation.decoder.9.step")[
        "why"
    ] == "missing key randomization.validation.decoder.9.step"
    built = _all(srcs)
    keys = {r["key"] for rows in built.values() for r in rows}
    assert "p1.detection.raw.per_generator.adm.acc_generated" in keys
    assert "edited.model.by_base_type.ai.fp_share_of_pixels" in keys
    assert "first_pass_p6.gr" in keys
    assert "result.metadata_classifier.criterion_score" in keys
    assert not any(registry.is_pending(r["value"]) for rows in built.values() for r in rows)


def test_p3b_postfreeze_has_its_own_labelled_table_only(tmp_path):
    srcs = _drive(tmp_path)
    built = _all(srcs)
    rows = built["p3b_postfreeze"]
    assert {r["table"] for r in rows} == {tables.P3B_TITLE}
    assert {r["hardware"] for r in rows} == {"L4 bf16"}
    assert not tables.pending_rows(rows)
    by = {(r["row"], r["metric"], r["version"]): r["value"] for r in rows}
    assert by[("tampered pixels", "images", "flagged masks excluded")] == 3
    assert by[("tampered pixels", "images", "flagged masks included")] == 4
    assert by[("confusion", "edited->edited", "-")] == 2
    tables.check_t4_isolated(built)
    bad = dict(built)
    bad["explanations"] = built["explanations"] + rows[:1]
    with pytest.raises(registry.RegistryError, match="P3b post-freeze rows"):
        tables.check_t4_isolated(bad)


def test_p3b_postfreeze_is_pending_when_missing_or_its_checks_failed(tmp_path):
    rows = tables.p3b_postfreeze(_drive(tmp_path, skip=("p3b_postfreeze",)))
    assert all(registry.is_pending(r["value"]) for r in rows)
    p = inputs.path(tmp_path, "p3b_postfreeze")
    p.write_text(json.dumps({**fake.P3B, "checks": {"all_pass": False}}))
    rows = tables.p3b_postfreeze(inputs.load_all(tmp_path))
    assert all(registry.is_pending(r["value"]) for r in rows)
    assert {r["value"]["why"] for r in rows} == {"the block's checks did not all pass"}


def test_hardware_of_reads_a_block_provenance_label():
    assert inputs.hardware_of({"_provenance": {"hardware_label": "L4 bf16"}}) == "L4 bf16"
    assert inputs.hardware_of({"session": {"gpu_name": "NVIDIA L4"}}) == "NVIDIA L4"
    assert inputs.hardware_of({}) == "cpu"


@pytest.mark.parametrize(
    ("value", "text"),
    [(2.59e-44, "2.59e-44"), (4.38e-25, "4.38e-25"), (0.3333, "0.3333"), (0.0, "0.0000"),
     (0.00005, "0.0001"), (0.00004, "4.00e-05"), (-1e-9, "-1.00e-09")],
)
def test_small_floats_are_not_rounded_to_zero(value, text):
    assert tables.fmt_float(value) == text
    assert tables.cell(value) == text
    assert results_md._value_text(value) == text
