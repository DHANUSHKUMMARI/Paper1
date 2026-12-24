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
    assert (
        inputs.get(srcs["cp5_token_deletion"], "randomization.validation.decoder.9.step")["why"]
        == "missing key randomization.validation.decoder.9.step"
    )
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
    [
        (2.59e-44, "2.59e-44"),
        (4.38e-25, "4.38e-25"),
        (0.3333, "0.3333"),
        (0.0, "0.0000"),
        (0.00005, "0.0001"),
        (0.00004, "4.00e-05"),
        (-1e-9, "-1.00e-09"),
    ],
)
def test_small_floats_are_not_rounded_to_zero(value, text):
    assert tables.fmt_float(value) == text
    assert tables.cell(value) == text
    assert results_md._value_text(value) == text


def test_verifier_table_compares_first_pass_and_final_and_lists_rejections(tmp_path):
    rows = tables.verifier(_drive(tmp_path))
    assert not tables.pending_rows(rows)
    by = {(r["row"], r["metric"]): r for r in rows}
    for s in ("P6", "P6_mllm"):
        first = by[(f"{s} first pass (no verifier)", "hr_gt_region")]
        final = by[(f"{s} final (grounded)", "hr_gt_region")]
        assert first["key"] == f"hr_gt.{s}.no_verifier.region_claims.rate"
        assert final["key"] == f"hr_gt.{s}.grounded_final.region_claims.rate"
        assert by[(f"{s} final (grounded)", "images")]["value"] == 6
        # rejection counts are enumerated from the log itself, never from a typed rule list
        assert by[(f"{s} rejections_by_rule", "a")]["value"] == 1
        assert by[(f"{s} rejections_by_rule_and_region", "schema:other")]["value"] == 1
        assert (f"{s} rejections_by_rule", "c") not in by
    missing = tables.verifier(_drive(tmp_path / "b", skip=("cp6_reports",)))
    log_rows = [r for r in missing if "first-pass log" in r["row"] or "rejections" in r["row"]]
    assert log_rows
    assert all(registry.is_pending(r["value"]) for r in log_rows)


def _timings(tmp_path):
    block = {
        m: {
            "total": 9,
            "trainable": 3,
            "batch": 32,
            "tiles_per_s_batch": 120.0,
            "images_per_s_p1": 80.0,
            "peak_gpu_memory_gb": 2.0,
        }  # fmt: skip
        for m in tables.EFF_MODELS
    }
    p = tmp_path / "block_timings.json"
    p.write_text(json.dumps(block))
    return {**block, "_file": str(p), "_sha256": registry.sha256(p),
            "_provenance": {"hardware_label": "L4 bf16"}}  # fmt: skip


def test_efficiency_reads_timings_and_flops_and_leaves_baselines_pending(tmp_path):
    srcs = _drive(tmp_path)
    rows = tables.efficiency(srcs, {"timings": _timings(tmp_path)})
    by = {(r["row"], r["metric"]): r for r in rows}
    assert by[("unified", "tiles_per_s")]["value"] == 120.0
    assert by[("unified", "tiles_per_s")]["hardware"] == "L4 bf16"
    assert by[("detection", "gflops_per_tile")]["value"] == 0.002
    assert by[("detection", "gflops_per_tile")]["source"] == inputs.FILES["efficiency_flops"]
    for b in tables.EFF_BASELINES:  # no baselines.run() result: every per-block row is PENDING,
        # except peak memory, which those runs never recorded (a stated gap, not PENDING)
        rows_b = [r for r in rows if r["row"].startswith(f"{b} (") and "per image" not in r["row"]
                  and "stated input" not in r["row"] and "notebook 2" not in r["row"]
                  and "notebook 31" not in r["row"]]  # fmt: skip
        assert rows_b
        mem = [r for r in rows_b if r["metric"] == "peak_gpu_memory_gb"]
        assert mem
        assert all(r["value"] == tables.EFF_NOT_RECORDED for r in mem)
        assert all(registry.is_pending(r["value"]) for r in rows_b if r not in mem)
    assert registry.is_pending(by[("TruFor (P3b)", "images_per_s")]["value"])
    none = tables.efficiency(
        _drive(
            tmp_path / "b", skip=("efficiency_flops", "efficiency_baseline_flops", "p5_baselines")
        ),
        {},
    )
    assert all(
        registry.is_pending(r["value"]) or r["value"] == tables.EFF_NOT_RECORDED for r in none
    )


def _p1_block(tmp_path, name, stats):
    p = tmp_path / f"block_{name}.json"
    p.write_text(json.dumps({"stats": stats}))
    return {"stats": stats, "_file": str(p), "_sha256": registry.sha256(p),
            "_provenance": {"hardware_label": "L4 bf16"}}  # fmt: skip


def test_our_gflops_per_p1_image_is_per_tile_times_tiles_over_images(tmp_path):
    srcs = _drive(tmp_path)
    st = {"raw": {"images": 4, "tiles": 9, "max_tiles": 4, "seconds": 1.0},
          "harmonized": {"images": 4, "tiles": 4, "max_tiles": 1, "seconds": 1.0}}  # fmt: skip
    blk = _p1_block(tmp_path, "s42_p1", st)
    rows = tables.efficiency(srcs, {"p1_blocks": {"unified_s42": blk}})
    by = {(r["row"], r["version"], r["metric"]): r for r in rows}
    raw = by[("unified", "raw", "gflops_per_image_p1")]
    assert raw["value"] == 0.002 * 9 / 4
    assert by[("unified", "harmonized", "gflops_per_image_p1")]["value"] == 0.002
    assert raw["sha256"] == blk["_sha256"]
    assert raw["source"] == "block_s42_p1.json"
    assert raw["hardware"] == "L4 bf16"
    assert "stats.raw.tiles" in raw["key"]
    det = by[("detection", "raw", "gflops_per_image_p1")]  # its block not loaded: PENDING
    assert registry.is_pending(det["value"])
    no_flops = tables.efficiency(_drive(tmp_path / "b", skip=("efficiency_flops",)),
                                 {"p1_blocks": {"unified_s42": blk}})  # fmt: skip
    r = next(r for r in no_flops if r["metric"] == "gflops_per_image_p1" and r["row"] == "unified")
    assert r["value"]["PENDING"] == "efficiency_flops.json"


def test_baseline_flops_rows_come_from_notebook_20b_or_are_pending(tmp_path):
    rows = tables.baseline_flops(_drive(tmp_path)["efficiency_baseline_flops"])
    by = {(r["row"], r["metric"]): r for r in rows}
    assert len(rows) == 4 * len(tables.EFF_BASELINE_FLOPS)
    npr = by[("NPR (per image: one 3 x 224 x 224 crop)", "gflops_per_image")]
    assert npr["value"] == 0.003
    assert npr["source"] == inputs.FILES["efficiency_baseline_flops"]
    assert npr["hardware"] == "cpu"
    assert by[("TruFor (stated input 3 x 1024 x 1024)", "gflops_at_input")]["value"] == 0.003
    assert by[("AIDE (per image: 5 views of 3 x 256 x 256)", "params_total")]["value"] == 50
    gone = tables.baseline_flops(
        _drive(tmp_path / "b", skip=("efficiency_baseline_flops",))["efficiency_baseline_flops"]
    )
    assert all(r["value"]["PENDING"] == "efficiency_baseline_flops.json" for r in gone)


def test_efficiency_params_come_from_the_flops_count_without_a_timings_block(tmp_path):
    rows = tables.efficiency(_drive(tmp_path), {})
    by = {(r["row"], r["metric"]): r for r in rows}
    for m in tables.EFF_MODELS:
        for k in ("params_total", "params_trainable", "gflops_per_tile"):
            assert not registry.is_pending(by[(m, k)]["value"]), (m, k)
            assert by[(m, k)]["source"] == inputs.FILES["efficiency_flops"]
        assert registry.is_pending(by[(m, "tiles_per_s")]["value"])


def test_risk_coverage_rows_for_model_and_probe_and_pending():
    rc = {"rows": [{"coverage": 0.5, "accuracy": 0.9}, {"coverage": 1.0, "accuracy": 0.8}],
          "aurc": 0.1}  # fmt: skip
    p1 = {v: {"risk_coverage": rc, "probe": {"risk_coverage": {**rc, "aurc": 0.2}}}
          for v in ("raw", "harmonized")}  # fmt: skip
    rows = tables.risk_coverage({"p1": {"detection": p1}, "hardware": {"hardware": "L4 bf16"}})
    by = {(r["row"], r["version"], r["metric"]): r["value"] for r in rows}
    assert by[("P1 detection", "raw", "accuracy_at_0.5")] == 0.9
    assert by[("P1 detection probe", "harmonized", "aurc")] == 0.2
    assert {r["table"] for r in rows} == {tables.RISK_TABLE}
    pend = tables.risk_coverage({"p1": {"detection": registry.pending("p1_detection_seed42.csv")}})
    assert pend
    assert all(registry.is_pending(r["value"]) for r in pend)


def test_figures_write_the_plotted_rows_as_csv(tmp_path):
    pytest.importorskip("seaborn")
    from reporting import figures

    rows = [r for r in tables.verifier(_drive(tmp_path)) if r["metric"] == "hr_gt_region"]
    png = figures.bars(rows, ("hr_gt_region",), tmp_path / "f", "v", title="t")
    with open(tmp_path / "f" / "v.csv", newline="") as fh:
        got = list(csv.DictReader(fh))
    assert png.name == "v.png"
    assert len(got) == len(rows)
    assert {g["key"] for g in got} == {r["key"] for r in rows}
    rc = [{**rows[0], "metric": f"accuracy_at_{c}", "value": c} for c in (0.5, 1.0)]
    figures.risk_coverage(rc, tmp_path / "f", "rc", title="t")
    assert (tmp_path / "f" / "rc.csv").is_file()
    assert (tmp_path / "f" / "rc.pdf").is_file()


def test_phase_c_pixel_ci_rows_and_the_c1_p2_matrix_row():
    ci = {"estimate": 0.52, "lo": 0.5, "hi": 0.54}
    pix = {f"s{s}_p2": registry.pending("x.csv", "counts do not reproduce") for s in (123, 2026)}
    pix["s42_p2"] = {"csv": "c2.csv", "parts": {"all": {"iou": ci, "f1": ci}}}
    parts3 = {p: {"iou": ci, "f1": ci} for p in ("unseen_methods", "all")}
    pix["s42_p3"] = {"csv": "c3.csv", "parts": parts3}
    inputs = {"c2.csv": {"sha256": "a" * 64}, "c3.csv": {"sha256": "b" * 64}}
    stats = {"p1": {}, "seeds": {}, "pixel_ci": pix, "hardware": {"hardware": "L4 bf16"},
             "inputs": inputs}  # fmt: skip
    rows = tables.phase_c(stats)
    by = {(r["row"], r["metric"]): r for r in rows}
    assert by[("P2 unified_s42 all", "iou_lo")]["value"] == 0.5
    assert by[("P2 unified_s42 all", "iou_lo")]["source"] == "c2.csv"
    assert by[("P3 unified_s42 unseen_methods", "f1_hi")]["sha256"] == "b" * 64
    assert registry.is_pending(by[("P2 unified_s123 all", "iou_estimate")]["value"])
    assert registry.is_pending(by[("P3 unified_s2026 all", "iou_estimate")]["value"])  # not given
    assert len([r for r in rows if r["row"].startswith(("P2 ", "P3 "))]) == 3 * 3 * 2 * 3
    matrix = results_md.matrix({"phase_c_test": rows})
    m = next(r for r in matrix if r["experiment"].startswith("P2 edit"))
    assert m["value"] == 0.52
    assert m["status"] == "REPORTED"


def test_block_rows_name_their_file_relative_to_the_drive_root():
    path = "/content/drive/MyDrive/Paper 1/runs/phase_c/block_timings.json"
    assert tables.drive_relative(path) == "runs/phase_c/block_timings.json"
    assert tables.drive_relative("block_timings.json") == "block_timings.json"
    block = {"_file": path, "_sha256": "ab", "hardware_label": "L4 bf16",
             "unified": {"tiles_per_s_batch": 123.7}}  # fmt: skip
    key = "unified.tiles_per_s_batch"
    out = tables._block_row("efficiency", "unified", "tiles_per_s", block, key)
    assert out["source"] == "runs/phase_c/block_timings.json"
    assert out["value"] == 123.7


def test_p2_pixel_rows_are_labelled_with_how_far_they_were_checked():
    rows = tables._pixel_rows({"pixel_ci": {}, "inputs": {}}, "L4 bf16")
    versions = {r["row"].split()[0]: r["version"] for r in rows}
    assert versions == {"P2": "pooled-checked", "P3": "per-image-checked"}


def test_ablation5_table_reads_notebook_18c_by_position_with_its_checks(tmp_path):
    rows = tables.ablation5(_drive(tmp_path))
    assert rows
    assert not tables.pending_rows(rows)
    v = {(r["row"], r["metric"]): r["value"] for r in rows}
    fam = fake.ABLATION5["family"]
    assert v[("no_verifier on P6 (Holm family)", "diff_hr_gt")] == fam[0]["estimate"]
    assert v[("image_shown on P6_mllm (Holm family)", "p_holm")] == fam[2]["p_holm"]
    assert v[("image_shown on P6_mllm (Holm family)", "n")] == fake.ABLATION5["n"]["image_shown"]
    assert ("common_template_fixed on P6_mllm (descriptive)", "diff_hr_gt") in v
    assert ("image_baseline_all_boxes on P6_mllm (level)", "region_claims_ci_hi") in v
    assert {r["version"] for r in rows} == {tables.FLAGGED_EXCLUDED}
    # missing file: every row PENDING with the file's name
    missing = tables.ablation5(_drive(tmp_path / "m", skip=("ablation5",)))
    assert all(r["value"]["PENDING"] == "ablation5_seed42.json" for r in missing)
    # a reordered family is never mislabelled: those rows turn PENDING
    srcs = _drive(tmp_path / "r")
    srcs["ablation5"]["data"]["family"].reverse()
    swapped = {(r["row"], r["metric"]): r["value"] for r in tables.ablation5(srcs)}
    assert registry.is_pending(swapped[("no_verifier on P6 (Holm family)", "diff_hr_gt")])
    assert not registry.is_pending(swapped[("template_fixed on P6 (Holm family)", "diff_hr_gt")])


def test_ablation5_caption_reads_every_number_from_the_files(tmp_path):
    srcs = _drive(tmp_path)
    cap = tables.ablation5_caption(srcs["ablation5"], srcs["cp6_analysis"])
    n = fake.ABLATION5["n"]
    assert f"no_verifier {n['no_verifier']:,}, template_fixed {n['template_fixed']:,}" in cap
    assert "with 2 claims in 1 of 6 reports" in cap
    assert "P6: 0.1700 as run, 0.1700 fixed" in cap
    assert "negative diff means the grounded final report is better" in cap
    assert "2 x SD condition does not apply" in cap
    assert "run-to-run variance" in cap
    none = _drive(tmp_path / "n", skip=("ablation5", "cp6_analysis"))
    cap = tables.ablation5_caption(none["ablation5"], none["cp6_analysis"])
    assert "n PENDING (notebook 18c not run)" in cap
    assert "PENDING claims" in cap


def test_ablation5_claims_rows_read_the_holm_family_with_cis(tmp_path):
    built = _all(_drive(tmp_path))
    rows = [r for r in results_md.matrix(built) if r["experiment"].startswith("Ablation 5")]
    assert len(rows) == 6
    fam = fake.ABLATION5["family"]
    diffs = [r for r in rows if r["experiment"].startswith("Ablation 5 (CP9): HR-GT")]
    assert [r["value"] for r in diffs] == [c["estimate"] for c in fam]
    assert [r["ci"] for r in diffs] == [(c["lo"], c["hi"]) for c in fam]
    holm = [r for r in rows if "Holm p" in r["experiment"]]
    assert [r["value"] for r in holm] == [c["p_holm"] for c in fam]
    assert all(r["ci"] is None for r in holm)
    assert {r["status"] for r in rows} == {"REPORTED"}
    assert all(r["source"].endswith(tables.A5_FILE) for r in rows)
    # no notebook 18c output: PENDING, with a PENDING interval never printed as a number
    missing = results_md.matrix(_all(_drive(tmp_path / "m", skip=("ablation5",))))
    gone = [r for r in missing if r["experiment"].startswith("Ablation 5")]
    assert {r["status"] for r in gone} == {"PENDING"}
