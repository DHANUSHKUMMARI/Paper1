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
