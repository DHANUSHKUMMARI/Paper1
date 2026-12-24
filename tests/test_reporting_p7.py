"""The Claims-Edit rebuild's tables (p7_generation, p7_scoring, p7_reports), the multi-region
table, and the claims matrix's post-tag C4 rows (ANALYSIS_PLAN 23 and 24 Dec 2026)."""

from __future__ import annotations

from reporting import fake, inputs, registry, results_md, tables

P7_TABLES = ("p7_generation", "p7_scoring", "p7_reports")
ROWS = {"p7_generation": 10, "p7_scoring": 24, "p7_reports": 85, "multiregion": 39}


def _built(tmp_path):
    fake.write(tmp_path)
    srcs = inputs.load_all(tmp_path)
    return {t: tables.BUILDERS[t](srcs) for t in ROWS}


def _value(rows, label, metric):
    return next(r["value"] for r in rows if r["row"] == label and r["metric"] == metric)


def test_every_value_is_read_from_its_file(tmp_path):
    built = _built(tmp_path)
    for t, n in ROWS.items():
        assert len(built[t]) == n, t
        assert not tables.pending_rows(built[t]), t
    gen, sc, rep = built["p7_generation"], built["p7_scoring"], built["p7_reports"]
    assert _value(gen, "Claims-Edit rebuild", "drop_rule_pass") is True
    assert _value(gen, "Claims-Edit rebuild", "dropped") == 1
    assert _value(sc, tables.P7_ROW, "edited_called_real") == 2
    assert _value(sc, tables.P7_ROW, "pixel_images") == 5
    assert _value(sc, tables.P7_ROW, "cc_edited_only_passed") == 2
    assert _value(rep, "grounded_final, all", "hr_gt") == 0.25
    assert _value(rep, "template, edited", "region_wrong") == 3
    assert _value(rep, "first pass", "hr_e") == 0.05


def test_the_files_and_hardware_are_the_sources(tmp_path):
    built = _built(tmp_path)
    assert {r["source"] for r in built["p7_scoring"]} == {inputs.FILES["p7_scoring"]}
    assert {r["hardware"] for r in built["p7_scoring"]} == {"NVIDIA L4"}
    assert {r["hardware"] for r in built["p7_reports"]} == {"Tesla T4"}
    assert {r["hardware"] for r in built["multiregion"]} == {"cpu"}


def test_missing_files_are_pending(tmp_path):
    srcs = inputs.load_all(tmp_path)
    for t in ROWS:
        rows = tables.BUILDERS[t](srcs)
        assert rows, t
        assert all(registry.is_pending(r["value"]) for r in rows), t


def test_without_the_rebuild_the_first_build_reads_not_run(tmp_path):
    matrix = {
        m["experiment"]: m for m in results_md.matrix(_built(tmp_path), {"cp8_generation": "x"})
    }
    assert matrix[results_md.C4_P7]["status"] == "NOT RUN"
    assert "CP8 Claims-Edit generation (P7 set)" in matrix
    assert not [e for e in matrix if "rebuild" in e]


def test_with_the_rebuild_its_rows_follow_and_the_first_build_is_relabelled(tmp_path):
    outputs = dict.fromkeys(P7_TABLES, "x")
    rows = results_md.matrix(_built(tmp_path), outputs)
    by = {m["experiment"]: m for m in rows}
    first = "P7 metrics on the first Claims-Edit build (not run; the rebuild's rows are below)"
    assert by[first]["status"] == "NOT RUN"
    assert "15 Dec 2026" in by[first]["value"]
    assert "CP8 Claims-Edit generation, first build (P7 set; failed, 15 Dec 2026)" in by
    assert results_md.C4_P7 not in by
    rebuild = [m for m in rows if "Claims-Edit rebuild" in m["experiment"]]
    assert len(rebuild) == 5
    assert all(m["contribution"] == "C4" for m in rebuild)
    assert rebuild[0]["status"] == "PASS"
    assert {m["status"] for m in rebuild[1:]} == {"REPORTED"}
    hr = by["P7 HR-GT, grounded reports on the Claims-Edit rebuild (unified model, seed 42)"]
    assert hr["value"] == 0.25
    assert hr["source"] == inputs.FILES["p7_reports"]


def test_relabels_depend_only_on_their_own_table(tmp_path):
    built = _built(tmp_path)
    p2 = {m["experiment"] for m in results_md.matrix(built, {"p2_rest": "x"})}
    assert results_md.C4_P7 in p2
    p7 = {m["experiment"] for m in results_md.matrix(built, dict.fromkeys(P7_TABLES, "x"))}
    assert "P2 edit localization, unseen editors, test (Phase C)" in p7
    assert results_md.C4_P7 not in p7


def test_the_first_build_relabel_waits_for_the_metric_tables(tmp_path):
    # Codex on #186: "the rebuild's rows are below" only once those rows are shown
    built = _built(tmp_path)
    gen_only = {m["experiment"] for m in results_md.matrix(built, {"p7_generation": "x"})}
    assert results_md.C4_P7 in gen_only
    assert "CP8 Claims-Edit generation, first build (P7 set; failed, 15 Dec 2026)" in gen_only
    one_metric = {m["experiment"] for m in results_md.matrix(built, {"p7_scoring": "x"})}
    assert results_md.C4_P7 in one_metric
    metrics = {
        m["experiment"] for m in results_md.matrix(built, {"p7_scoring": "x", "p7_reports": "x"})
    }
    assert results_md.C4_P7 not in metrics
    assert (
        "P7 HR-GT, grounded reports on the Claims-Edit rebuild (unified model, seed 42)" in metrics
    )


def test_the_tagged_rebuild_is_unchanged(tmp_path):
    # no outputs (a rebuild against the tagged RESULTS.md): the tagged rows only, as tagged
    rows = results_md.matrix(_built(tmp_path))
    assert [m["experiment"] for m in rows] == [m[1] for m in results_md.MATRIX]


def _note_rows():
    a5 = "grounded_final on P6_mllm (level)"
    d = "image_shown on P6_mllm (descriptive)"
    rows = [
        {"row": "unified", "metric": "params_trainable", "value": 19526433},
        {"row": a5, "metric": "region_claims", "value": 0.1308},
        {"row": d, "metric": "ci_lo_region_claims", "value": -0.13},
        {"row": d, "metric": "ci_hi_region_claims", "value": 0.026},
    ]
    return {"efficiency": rows[:1], "ablation5": rows[1:]}


def test_v2_notes_fill_from_table_rows_and_mark_missing_ones_pending():
    text = "\n".join(results_md.v2_notes(_note_rows()))
    assert "parameter-efficient (19.5 M trainable parameters" in text
    assert "error 0.131 for the grounded reports" in text
    assert "its interval includes 0" in text
    assert "PENDING (r2_deeplab / ours: unified model, seed 42 - DeepLab v3+, P2 rest /" in text
    assert 'lightweight", never' not in text  # the rule names the banned word once, as banned
    assert text.count('never "lightweight"') == 1


def test_v2_notes_ci_reads_an_interval_that_excludes_0():
    rows = _note_rows()
    rows["ablation5"][1]["value"] = 0.01  # ci_lo above 0
    assert "its interval excludes 0" in "\n".join(results_md.v2_notes(rows))


def test_v2_notes_only_once_the_rebuild_report_table_is_written(tmp_path):
    built = _built(tmp_path)
    with_notes = results_md.render(built, dict.fromkeys(P7_TABLES, "x"), "test")
    assert "## Notes for v2 (fixed wording, Dhanush, 24 Dec 2026)" in with_notes
    assert with_notes.index("## Notes for v2") < with_notes.index("## Outputs and their sources")
    without = results_md.render(built, {"p7_generation": "x", "p7_scoring": "x"}, "test")
    assert "## Notes for v2" not in without
    assert "## Notes for v2" not in results_md.render(built, {}, "test")


def test_v2_note_b_names_the_real_photo_bases_where_deeplab_is_ahead():
    real = "P2 base type real"
    rows = {
        "errors": [
            {"row": real, "metric": "deeplab_iou", "value": 0.8158},
            {"row": real, "metric": "ours_iou", "value": 0.7648},
            {"row": real, "metric": "diff_iou_estimate", "value": -0.051},
            {"row": real, "metric": "diff_iou_lo", "value": -0.0673},
            {"row": real, "metric": "diff_iou_hi", "value": -0.0352},
        ]
    }
    text = "\n".join(results_md.v2_notes(rows))
    assert "DeepLab v3+ is ahead on real-photo bases: IoU 0.816 against 0.765" in text
    assert "ours minus DeepLab -0.051 [-0.067, -0.035]" in text


def test_v2_note_g_reads_raw_p1_from_the_r1_table():
    lfl = " [like-for-like (trained on GenImage SD v1.4, as the baseline weights)]"
    npr = "ours: detection model, seed 42 - NPR, P1 raw" + lfl
    rows = {
        "baselines_raw": [
            {"row": "NPR P1 raw", "metric": "mean_acc", "value": 0.8806},
            {"row": "AIDE P1 raw", "metric": "mean_acc", "value": 0.8717},
            {"row": npr, "metric": "diff_mean_acc_estimate", "value": -0.0981},
            {"row": npr, "metric": "diff_mean_acc_lo", "value": -0.104},
            {"row": npr, "metric": "diff_mean_acc_hi", "value": -0.092},
        ]
    }
    text = "\n".join(results_md.v2_notes(rows))
    assert "NPR reaches 0.881 and AIDE 0.872 mean accuracy" in text
    assert "-0.098 [-0.104, -0.092] against NPR" in text
    assert "Never claim state-of-the-art detection" in text
    assert "PENDING (baselines_raw / ours: detection model, seed 42 - AIDE, P1 raw" in text
