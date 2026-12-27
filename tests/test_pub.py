"""PR B (25 Dec 2026): reviewer tables, figures, style, colour-vision check, one command."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from eviground import plot_style as style
from reporting import cvdcheck, figlint, pubfigs, pubrender, pubtables, tables
from reporting.pubtables import Block, Cell, Col, Row, Table

PDFLATEX = shutil.which("pdflatex") is not None


class Spy(pubtables.Source):
    """A Source that answers every key with its own value (in (0.05, 0.95), unique per key) and
    remembers the keys: a cell is right only if it holds the value of the key it asked for."""

    def __init__(self, text: dict[str, str] | None = None):
        self.rows, self.sha256, self.used = {}, {}, set()
        self.asked: dict[tuple, float] = {}
        self.text = text or {}

    def has(self, table: str) -> bool:
        return True

    def get(self, table, row, metric, version=None):
        key = (table, row, metric, version)
        if metric in self.text:
            return self.text[metric]
        if metric.endswith("_lo") or metric.endswith("ci_lo"):
            base = 0.30
        elif metric.endswith("_hi") or metric.endswith("ci_hi"):
            base = 0.60
        else:
            base = 0.40
        h = int(hashlib.sha256(repr(key).encode()).hexdigest()[:8], 16) / 16**8
        v = round(base + 0.1 * h, 9)
        self.asked[key] = v
        return v


TEXT = {"verdict": "real", "status": "not run (budget)", "pass": True}


@pytest.mark.parametrize("name", list(pubtables.BUILDERS))
def test_every_cell_holds_the_value_of_its_own_key(name):
    spy = Spy(TEXT)
    t = pubtables.BUILDERS[name](spy)
    answers = set(spy.asked.values())
    pub = {r.label for b in t.blocks if not b.compare for r in b.rows}
    for (label, _key), v in pubtables.all_values(t).items():
        if label in pub or not isinstance(v, float):
            continue
        ok = v in answers or any(abs(v * 1e6 - a) < 1e-9 for a in answers)  # parameters in M
        assert ok, (name, label, v)


def test_published_block_reads_published_module():
    t = pubtables.sid_set(Spy(TEXT))
    pub = next(b for b in t.blocks if not b.compare)
    vals = pubtables.all_values(Table("x", "", "", t.cols, [pub]))
    assert vals[("EviDet (arXiv:2611.41218)", "acc")] == pytest.approx(0.994)
    assert vals[("EviDet (arXiv:2611.41218)", "iou")] == pytest.approx(0.642)
    assert vals[(f"SIDA-7B ({pubtables.published.SIDA})", "iou")] == pytest.approx(0.438)
    assert not any(c.mark for r in pub.rows for c in r.cells.values())  # never bolded


def _table(pairs, better="higher", values=(0.5, 0.4)):
    cols = [Col("m", "M", "", "f3", better, "iou")]
    rows = [Row("A", {"m": Cell(values[0])}), Row("B", {"m": Cell(values[1])})]
    t = Table("t", "T", "c", cols, [Block("", rows)], {"m": pairs})
    pubtables.highlight(t)
    return rows


def test_bold_only_when_the_paired_ci_excludes_zero():
    a, _ = _table({("A", "B"): (0.05, 0.15)})
    assert a.cells["m"].mark.startswith("bold")
    a, _ = _table({("A", "B"): (-0.01, 0.15)})
    assert a.cells["m"].mark.strip() == pubtables.NS
    a, _ = _table({})
    assert a.cells["m"].mark == ""  # no paired comparison: plain
    a, b = _table({("B", "A"): (-0.15, -0.05)})  # stored the other way round
    assert a.cells["m"].mark.startswith("bold")


def test_direction_lower_is_better():
    a, b = _table({("A", "B"): (0.05, 0.15)}, better="lower")  # A - B > 0: B (lowest) wins
    assert b.cells["m"].mark.startswith("bold")
    assert a.cells["m"].mark == ""
    a, b = _table({("B", "A"): (-0.15, 0.01)}, better="lower")
    assert b.cells["m"].mark.strip() == pubtables.NS


def test_formats():
    assert pubtables.fmt(2.6e-44, "p") == "2.6e-44"
    # no draw crossed 0 (ablation 2 share rule): raw p < 2/B, Holm over five -> < 5 x 2/B
    assert pubtables.fmt(0.0, "p") == "< 1.0e-03"
    assert pubtables.fmt(0.3333, "p") == "0.333"
    assert pubtables.fmt(37.473, "cu") == "37.47"
    assert pubtables.fmt((0.1, 0.2), "ci") == "[0.100, 0.200]"
    assert pubtables.fmt({"PENDING": "x.csv", "why": "w"}, "f3") == pubtables.PENDING_MARK
    assert pubtables.parse("PENDING:x.csv (missing)")["PENDING"] == "x.csv"


def test_source_lookup_is_exact(tmp_path):
    rows = [
        {
            "table": "t",
            "row": "r",
            "metric": "m",
            "value": "0.5",
            "split": "test",
            "version": "raw",
            "hardware": "-",
            "source": "-",
            "key": "m",
            "sha256": "",
        },
        {
            "table": "t",
            "row": "r",
            "metric": "m",
            "value": "0.6",
            "split": "test",
            "version": "harmonized",
            "hardware": "-",
            "source": "-",
            "key": "m",
            "sha256": "",
        },
    ]
    tables.write_csv(rows, tmp_path / "t.csv")
    src = pubtables.Source(tmp_path, ["t", "missing"])
    assert src.get("t", "r", "m", "harm") == 0.6
    assert src.get("t", "r", "m", "raw") == 0.5
    with pytest.raises(LookupError):
        src.get("t", "r", "m")  # two rows match
    with pytest.raises(LookupError):
        src.get("t", "r", "other")
    assert not src.has("missing")
    assert "t.csv" in src.used
    assert len(src.sha256["t.csv"]) == 64


def test_latex_markdown_html():
    t = pubtables.localization(Spy(TEXT))
    tex = pubrender.to_latex(t)
    assert "S[table-format=1.3]" in tex
    assert r"\toprule" in tex
    assert r"\cmidrule" in tex
    md = pubrender.to_markdown(t)
    assert md.count("|") > 20
    assert "95% CI" in md
    html = pubrender.to_html(t)
    assert "background:#" in html
    assert "color:" in html
    assert (
        pubrender._html_number(Col("p", "p", "", "p"), "2.6e-44") == "2.6 × 10<sup>\u221244</sup>"
    )
    assert pubrender.tex_escape("Δ ours − row †") == r"$\Delta$ ours $-$ row \textsuperscript{\dag}"


@pytest.mark.skipif(not PDFLATEX, reason="pdflatex not installed")
@pytest.mark.parametrize("name", list(pubtables.BUILDERS))
def test_every_table_compiles(name, tmp_path):
    t = pubtables.BUILDERS[name](Spy(TEXT))
    pubtables.highlight(t)
    assert pubrender.compile_check(t, tmp_path) is None


def test_colormaps_one_per_quantity():
    maps = style.QUANTITY_CMAPS
    assert len(set(maps.values())) == len(maps)  # different quantity -> different map
    for q in maps:
        assert style.colormap(q).N > 2  # every map exists (seaborn's registered on import)
    with pytest.raises(KeyError):
        style.cmap("unknown")
    assert style.text_on((0.05, 0.05, 0.2, 1)) == "white"
    assert style.text_on((0.95, 0.95, 0.9)) == "black"


def test_model_marks_and_colours():
    assert set(style.MODEL_MARKS) == set(style.MODEL_COLOURS)
    for m in style.MODEL_COLOURS:
        kw = style.mark_kw(m)
        assert kw["color"] == style.MODEL_COLOURS[m]
        filled = style.MODEL_MARKS[m][2]
        assert (kw["markerfacecolor"] == kw["color"]) is filled
    marks = [(mk, str(ls)) for mk, ls, _ in style.MODEL_MARKS.values()]
    assert len(set(marks)) == len(marks)  # grayscale: every model has its own marker / line


def test_save_writes_pdf_svg_and_300_dpi_png(tmp_path):
    import matplotlib.pyplot as plt
    from PIL import Image

    style.apply_style()
    fig, ax = plt.subplots(figsize=(2, 1))
    ax.plot([0, 1], [0, 1])
    png = style.save(fig, tmp_path / "f.pdf")
    assert (tmp_path / "f.svg").is_file()
    assert (tmp_path / "f.pdf").is_file()
    assert style.PREVIEW_DPI >= 300
    assert round(Image.open(png).info["dpi"][0]) == style.PREVIEW_DPI


def test_cvd_check():
    assert cvdcheck.delta_e("#ff0000", "#ff0000") == 0
    near = cvdcheck.check(
        {
            "a": {"colour": "#d55e00", "marker": "o", "linestyle": "-"},
            "b": {"colour": "#d55e01", "marker": "s", "linestyle": "--"},
        }
    )
    assert near
    assert all(f["told_apart_by_marker_or_line"] for f in near)
    far = cvdcheck.check({"a": {"colour": "#000000"}, "b": {"colour": "#ffffff"}})
    assert far == []
    g = cvdcheck.view(cvdcheck.to_rgb("#0072b2"), "gray")
    assert g[0] == pytest.approx(g[1]) == pytest.approx(g[2])
    rep = cvdcheck.group_report({"localization": ("unified", "TruFor", "DeepLab v3+", "SIDA-7B")})
    assert all(f["told_apart_by_marker_or_line"] for f in rep["localization"])


@pytest.mark.parametrize("name", list(pubfigs.FIGURES))
def test_figures_draw_and_pass_figlint(name):
    import matplotlib.pyplot as plt

    fig, caps = pubfigs.FIGURES[name](Spy(TEXT))
    assert caps
    assert all(isinstance(c["value"], float) for c in caps)
    assert figlint.lint(fig, pubfigs.LETTERS[name]) == []
    plt.close(fig)


def test_make_results_end_to_end(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "make_results", Path(__file__).resolve().parents[1] / "tools" / "make_results.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    empty = tmp_path / "tables"
    empty.mkdir()
    rep = mod.make(empty, tmp_path / "out", None, tex=False)
    man = (tmp_path / "out" / "MANIFEST.md").read_text()
    assert rep["tables"] == {}
    assert "not built" in man
    assert "never copied" in man
    nb29 = tmp_path / "fig"
    (nb29 / "previews").mkdir(parents=True)
    for n in ("robustness", "localization_examples"):
        (nb29 / f"{n}.pdf").write_bytes(b"%PDF")
        (nb29 / "previews" / f"{n}.png").write_bytes(b"png")
    head = "table,row,metric,value,split,version,hardware,source,key,sha256\n"
    (empty / "figures.csv").write_text(
        head
        + "figures,robustness,clean_acc,0.788,-,-,-,runs/p5.csv,clean_acc,abc\n"
        + "figures,robustness,example,BR-Gen/x/0001.png,-,-,-,runs/p5.csv,example,abc\n"
        + "figures,record_example,uid,BR-Gen/x/0002.png,-,-,-,runs/p6.jsonl,uid,def\n"
    )
    rep = mod.make(empty, tmp_path / "out2", nb29, tex=False)
    assert "robustness.pdf" in rep["copied"]
    figs = tmp_path / "out2" / "figures"
    assert not (figs / "localization_examples.pdf").exists()
    values = (figs / "robustness_values.csv").read_text()
    assert "clean_acc,0.788" in values
    assert ".png" not in values  # a dataset image's name is never written
    assert not (figs / "record_example_values.csv").exists()


def test_main_takes_paths_from_get_paths(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "make_results", Path(__file__).resolve().parents[1] / "tools" / "make_results.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("EVIGROUND_DRIVE_ROOT", str(tmp_path))
    (tmp_path / "runs" / "report" / "tables").mkdir(parents=True)
    assert mod.main(["--no-tex"]) == 0
    assert (tmp_path / "runs" / "results" / "MANIFEST.md").is_file()


class PendingR3(Spy):
    """notebook 20 wrote r3_sida with its parts PENDING: every R3 row key is missing."""

    def get(self, table, row, metric, version=None):
        if table == "r3_sida":
            raise LookupError(f"{table} / {row} / {metric}: 0 rows")
        return super().get(table, row, metric, version)


def test_pending_r3_rows_are_left_out_and_said_so():
    src = PendingR3(TEXT)
    t2 = pubtables.localization(src)
    assert not any("SIDA" in r.label for b in t2.blocks for r in b.rows)
    assert any(pubtables.R3_PENDING in n for n in t2.notes)
    t3 = pubtables.sid_set(src)
    assert not any("SIDA-7B†" in r.label for b in t3.blocks for r in b.rows)
    assert any(pubtables.R3_PENDING in n for n in t3.notes)
    assert not any("SIDA" in r["label"] for r in pubfigs.forest_rows(src)["IoU"])
    with pytest.raises(LookupError):
        pubtables.r3_fidelity(src)  # build_all reports this as a warning, not a crash


def test_html_headers_are_scoped_and_styles_never_empty():
    import re

    html = pubrender.to_html(pubtables.localization(Spy(TEXT)))
    assert re.findall(r"<th(?=[\s>])(?![^>]*scope=)[^>]*>", html) == []
    assert 'style=""' not in html


def test_manifest_stamp_flags_uncommitted_code(monkeypatch):
    import importlib.util
    import subprocess

    spec = importlib.util.spec_from_file_location(
        "make_results", Path(__file__).resolve().parents[1] / "tools" / "make_results.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def fake(status):
        def _git(*args):
            out = "abc1234\n" if args[0] == "rev-parse" else status
            return subprocess.CompletedProcess(args, 0, out, "")

        return _git

    monkeypatch.setattr(mod, "_git", fake(" M reporting/pubtables.py\n"))
    assert mod._commit() == "abc1234, with uncommitted changes in reporting, src, tools"
    monkeypatch.setattr(mod, "_git", fake(""))
    assert mod._commit() == "abc1234"


def test_r3_ledger_matches_experiment_log():
    """Every R3 balance reading in reporting.ledger appears in its docs/EXPERIMENT_LOG.md row."""
    from reporting import ledger

    log = (Path(__file__).resolve().parents[1] / "docs" / "EXPERIMENT_LOG.md").read_text()
    rows = [line for line in log.splitlines() if line.startswith("| 2026-12-25 |")]
    for label, nb, gpu, hours, cu, before, after in ledger.R3_SESSIONS:
        hits = [r for r in rows if f"`{nb}`" in r and f"({before:.2f} → {after:.2f}" in r]
        assert len(hits) == 1, (label, len(hits))
        assert f"**{cu:.2f} by balance**" in hits[0], label
        assert gpu in hits[0], label
        if hours is not None:
            assert f"| {hours:.3f} |" in hits[0], label


def test_tex_escape_math_glyphs_and_adjacent_math():
    """`<`, `>` and `|` are printed in math (OT1 text fonts show other glyphs), and adjacent inline
    math is joined, since "$$" would open display math."""
    from reporting.pubrender import tex_escape

    assert tex_escape("p < 0.05") == "p $<$ 0.05"
    assert tex_escape("|Δ| < 2") == r"$|\Delta|$ $<$ 2"
    assert "$$" not in tex_escape("|Δ|−|α|")


def test_latex_wraps_long_text_and_fits_page():
    """Long text cells and row labels wrap in p-columns, the tabular is capped at the text width,
    and a numeric column is as wide as its largest value (22.988 needs two integer digits)."""
    from reporting.pubrender import to_latex
    from reporting.pubtables import Block, Cell, Col, Row, Table

    cols = [Col("v", "Value"), Col("r", "Reading", fmt="text")]
    long_label = "a row label that is longer than thirty characters"
    rows = [
        Row(long_label, {"v": Cell(22.988), "r": Cell("a long reading text")}),
        Row("short", {"v": Cell(0.5), "r": Cell("real")}),
    ]
    tex = to_latex(Table("t", "T", "C", cols, [Block("", rows)]))
    assert r"\begin{adjustbox}{max width=\textwidth}" in tex
    assert r"\end{adjustbox}" in tex
    assert tex.count(r"p{") == 2  # the stub and the text column
    assert "S[table-format=2.3]" in tex


def test_captions_name_no_internal_table_ids():
    """A caption is read in the manuscript, where builder ids such as "t2b" mean nothing; it names
    a table by what it shows ("the IoU table", "ablation 4") instead."""
    import re

    from reporting import pubtables

    src = Path(pubtables.__file__).read_text(encoding="utf-8")
    assert not re.findall(r"Tables? t\d", src)
    assert "damage photos" not in src  # the Claims-Edit rebuild edits COCO objects


def test_share_rule_floor_is_holm_times_two_over_b():
    from reporting import stats

    assert stats.share_p_holm_floor(5) == 5 * 2 / stats.N_BOOT
    assert stats.share_p_holm_floor(1, 10_000) == 2e-4
