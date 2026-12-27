"""The constants the manuscript's equations state are the constants the code uses (22 Dec review,
STEP 3), and every ``% source:`` comment in the manuscript names a file and function that exist."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from eviground.explain import cc, cp5, verifier
from eviground.train import losses

ROOT = Path(__file__).resolve().parents[1]
TEX = (ROOT / "paper" / "eviground_manuscript.tex").read_text(encoding="utf-8")


def test_epg_criterion():
    assert (cp5.EPG_RATIO, cp5.P_MAX) == (1.5, 0.01)
    assert r"\rho\ge1.5" in TEX
    assert "$p<0.01$" in TEX


def _epg_records(epg: float, n: int = 20) -> list[dict]:
    return [{"epg_decoder": epg + 1e-3 * i, "area_fraction": 0.2 + 1e-3 * i} for i in range(n)]


def test_epg_pass_rule_uses_ratio_of_means():
    ok = cp5.map_verdict(_epg_records(0.31), [], "decoder")["epg"]
    low = cp5.map_verdict(_epg_records(0.29), [], "decoder")["epg"]
    assert ok["ratio"] > 1.5
    assert ok["wilcoxon_p"] < 0.01
    assert ok["pass"]
    assert low["ratio"] < 1.5
    assert not low["pass"]


def test_counterfactual_constants():
    assert (cc.DELTA, cc.MIN_TOKEN_SHARE, cc.N_RANDOM) == (0.2, 0.25, 10)
    for s in (r"\delta=0.2", "25\\%", "ten random token sets"):
        assert s in TEX


def test_verifier_tolerances():
    assert (verifier.ABS_TOL, verifier.REL_TOL, verifier.PCT_TOL) == (0.01, 0.02, 1.0)
    assert verifier.TAU_E == 0.6
    assert "mask confidence at least 0.6" in TEX
    assert r"\max\bigl(0.01,\;0.02\,|x|\bigr)" in TEX
    assert "within 1 percentage point of $100x$" in TEX


@pytest.mark.parametrize(
    ("quoted", "percent", "value", "ok"),
    [
        (0.109, False, 0.10, True),  # absolute 0.01 dominates for small values
        (0.111, False, 0.10, False),
        (10.19, False, 10.0, True),  # relative 2% dominates for large values
        (10.21, False, 10.0, False),
        (40.9, True, 0.40, True),  # a percentage: within 1 point of 100x
        (41.1, True, 0.40, False),
    ],
)
def test_number_tolerance_edges(quoted, percent, value, ok):
    assert verifier.number_matches(quoted, percent, [("x", value)]) is ok


def _box_report() -> dict:
    claim = {"claim_type": "edited_region", "text": "x", "evidence_ids": [], "box": [0, 0, 10, 10]}
    return {"verdict": "locally_edited", "claims": [claim]}


@pytest.mark.parametrize(("inside_px", "wrong"), [(10, 0), (9, 1)])
def test_hr_gt_ten_percent_box_rule(inside_px, wrong):
    assert verifier.BOX_INSIDE_MIN == 0.10
    assert r"|b\cap M_i|/|b|<0.1]" in TEX
    mask = np.zeros((32, 32), dtype=bool)
    mask[0, :inside_px] = True  # 10 of the box's 100 pixels is exactly the 10% bar
    counts = verifier.hr_gt_counts(_box_report(), "edited", mask)
    assert (counts["checkable"], counts["wrong"]) == (2, wrong)


def test_hr_gt_missing_report_is_one_wrong_claim():
    counts = verifier.hr_gt_counts(None, "edited", np.zeros((4, 4), dtype=bool))
    assert (counts["checkable"], counts["wrong"]) == (1, 1)


def test_loss_weights_match_config_and_manuscript():
    cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))["loss"]
    assert cfg == {"lambda_seg": 1.0, "lambda_att": 0.1, "label_smoothing": 0.05}
    defaults = inspect.signature(losses.eviground_loss).parameters
    assert {k: defaults[k].default for k in cfg} == cfg
    for s in (r"\varepsilon=0.05", r"\lambda_{\mathrm{seg}}=1", r"\lambda_{\mathrm{att}}=0.1"):
        assert s in TEX


SOURCE = re.compile(r"^% source(?:\[[^\]]*\])?: (.+)$", re.M)
PATH_NAMES = re.compile(r"((?:src|configs)/[\w/]+\.(?:py|yaml))(?::([\w., ]+))?")


def _defined(text: str, name: str) -> bool:
    parts = name.split(".")
    return all(re.search(rf"^\s*(?:def|class) {p}\b", text, re.M) for p in parts)


def test_source_comments_name_existing_code():
    comments = SOURCE.findall(TEX)
    assert len(comments) >= 9
    for line in comments:
        found = PATH_NAMES.findall(line)
        assert found, line
        for path, names in found:
            text = (ROOT / path).read_text(encoding="utf-8")
            for name in filter(None, (n.strip() for n in names.split(","))):
                assert _defined(text, name), f"{path}:{name}"


def test_no_verify_tags_or_fleiss_in_method_section():
    method = TEX[TEX.index(r"\section{Method") : TEX.index(r"\section{Results")]
    assert r"\VC{" not in method
    assert "Fleiss" not in method


V2 = (ROOT / "paper" / "v2" / "eviground_manuscript_v2.tex").read_text(encoding="utf-8")
V2_PATHS = re.compile(
    r"((?:src|configs|notebooks|docs|reporting|results|tools)/[\w/.-]+\.(?:py|yaml|ipynb|md|tex|csv))"
    r"(?::([\w., ]+))?"
)
# The v2 results text reads the round-2 tables (PR #209). Until that PR is merged into this branch,
# results/ paths and the number check below are skipped; they run once results/ holds the tables.
ROUND2 = (ROOT / "results" / "tables" / "t9_claims_edit.md").is_file()


def test_v2_source_comments_name_existing_code():
    """Every `% source:` comment of manuscript v2 names files that exist and, in code, functions
    that are defined there."""
    comments = SOURCE.findall(V2)
    assert len(comments) >= 9
    for line in comments:
        found = V2_PATHS.findall(line)
        assert found, line
        for path, names in found:
            if path.startswith("results/") and not ROUND2:
                continue
            assert (ROOT / path).is_file(), path
            if path.endswith(".py"):
                text = (ROOT / path).read_text(encoding="utf-8")
                for name in filter(None, (n.strip() for n in names.split(","))):
                    assert _defined(text, name), f"{path}:{name}"


def test_v2_wording_rules():
    """docs/RESULTS.md note a and docs/LITERATURE_NOTES.md: v2 never says "lightweight", and calls
    the verifier a rule-based verifier."""
    body = V2[V2.index(r"\begin{document}") :]
    assert "lightweight" not in body.lower()
    assert "rule-based verifier" in body


def _v2_results_text() -> str:
    """The abstract and the text from the Setup section to the end of the appendix, without
    comments, citations, references and lengths."""
    body = V2[V2.index(r"\abstract{") : V2.index(r"\section{Introduction}")]
    body += V2[V2.index(r"\section{Experimental Setup}") : V2.index(r"\begin{thebibliography}")]
    body = re.sub(r"(?m)^%.*$", "", body)
    body = re.sub(
        r"\\(?:cite|ref|label|includegraphics|restable)(?:\[[^\]]*\])?\{[^}]*\}", "", body
    )
    return re.sub(r"width=[\d.]+\\textwidth", "", body)


@pytest.mark.skipif(not ROUND2, reason="the round-2 tables (PR #209) are not on this branch yet")
def test_v2_results_numbers_have_a_source():
    """Every decimal number of the v2 results text is, at its printed precision, a value in a
    results table, a figure's values file or a dated record (docs/RESULTS.md, CHECKPOINTS,
    EXPERIMENT_LOG, ANALYSIS_PLAN); a percentage may be a share (17.4% as 0.174)."""
    files = [*(ROOT / "results/tables").glob("*.md"), *(ROOT / "results/figures").glob("*.csv")]
    files += [ROOT / "docs" / n for n in ("RESULTS.md", "CHECKPOINTS.md", "EXPERIMENT_LOG.md",
                                          "ANALYSIS_PLAN.md")]  # fmt: skip
    known: set[str] = set()
    for f in files:
        for tok in re.findall(r"\d+\.\d+", f.read_text(encoding="utf-8")):
            known.add(tok)
            known.update(f"{float(tok):.{d}f}" for d in range(1, 5))
    missing = []
    for m in re.finditer(r"(\d+\.\d+)(\\%)?", _v2_results_text()):
        num, pct = m.group(1), m.group(2)
        forms = {num}
        if pct:
            forms.add(f"{float(num) / 100:.{len(num.split('.')[1]) + 2}f}")
        if not forms & known:
            missing.append(m.group(0))
    assert not missing, missing


def test_v2_comments_hide_no_text():
    """A `%` comment runs to the end of its line, so text written after a `% source:` comment on
    the same line never reaches the PDF (the trace-branch description was lost this way)."""
    for i, line in enumerate(V2.splitlines(), 1):
        if line.lstrip().startswith("%"):
            assert not re.search(r"\\(cite|ref)\{", line), f"line {i}: {line[:80]}"
            assert not re.search(r"\)\s+[A-Z][a-z]+ [a-z]+ [a-z]+ ", line), f"line {i}: {line[:80]}"


# ----------------------------------------------------------------------------- manuscript v3
V3 = (ROOT / "paper" / "v3" / "eviground_manuscript_v3.tex").read_text(encoding="utf-8")
# The values that no run record holds yet; each is printed as \VERIFY{...} until it is supplied.
V3_CLICHES = ("delve", "tapestry", "underscores the importance", "ever-evolving", "groundbreaking",
              "seamless", "paramount", "lightweight")  # fmt: skip


def test_v3_source_comments_name_existing_code():
    comments = SOURCE.findall(V3)
    assert len(comments) >= 30
    for line in comments:
        found = V2_PATHS.findall(line)
        assert found, line
        for path, names in found:
            assert (ROOT / path).is_file(), path
            if path.endswith(".py"):
                text = (ROOT / path).read_text(encoding="utf-8")
                for name in filter(None, (n.strip() for n in names.split(","))):
                    assert _defined(text, name), f"{path}:{name}"


def test_v3_wording_rules():
    body = V3[V3.index(r"\begin{document}") : V3.index(r"\begin{thebibliography}")].lower()
    assert "rule-based verifier" in body
    assert not [c for c in V3_CLICHES if c in body]


def _v3_checked_text() -> str:
    """Abstract, Related Work (Table 1 holds measured and published numbers) and the text from the
    Setup section to the end of the appendix, without comments, citations and lengths."""
    body = V3[V3.index(r"\abstract{") : V3.index(r"\section{Introduction}")]
    body += V3[V3.index(r"\section{Related Work}") : V3.index(r"\section{Proposed Methodology")]
    body += V3[V3.index(r"\section{Experimental Setup") : V3.index(r"\begin{thebibliography}")]
    body = re.sub(r"(?m)^%.*$", "", body)
    body = re.sub(r"\\VERIFY\{[^}]*\}", "", body)
    body = re.sub(
        r"\\(?:cite|ref|label|includegraphics|restable)(?:\[[^\]]*\])?\{[^}]*\}", "", body
    )
    body = re.sub(r"\{[\d.]+cm\}", "", body)  # column widths
    return re.sub(r"width=[\d.]+\\textwidth", "", body)


def test_v3_numbers_have_a_source():
    """Every decimal number of the checked v3 text is, at its printed precision, a value of a
    results table, a figure's values file, a dated record or the literature notes (published
    numbers); a percentage may be a share."""
    files = [*(ROOT / "results/tables").glob("*.md"), *(ROOT / "results/figures").glob("*.csv")]
    files += [ROOT / "docs" / n for n in ("RESULTS.md", "CHECKPOINTS.md", "EXPERIMENT_LOG.md",
                                          "ANALYSIS_PLAN.md", "LITERATURE_NOTES.md")]  # fmt: skip
    known: set[str] = set()
    for f in files:
        for tok in re.findall(r"\d+\.\d+", f.read_text(encoding="utf-8")):
            known.add(tok)
            known.update(f"{float(tok):.{d}f}" for d in range(1, 5))
    missing = []
    for m in re.finditer(r"(\d+\.\d+)(\\%)?", _v3_checked_text()):
        num, pct = m.group(1), m.group(2)
        forms = {num}
        if pct:
            forms.add(f"{float(num) / 100:.{len(num.split('.')[1]) + 2}f}")
        if not forms & known:
            missing.append(m.group(0))
    assert not missing, missing


def test_v3_comments_hide_no_text():
    for i, line in enumerate(V3.splitlines(), 1):
        if line.lstrip().startswith("%"):
            assert not re.search(r"\\(cite|ref)\{", line), f"line {i}: {line[:80]}"
            assert not re.search(r"\)\s+[A-Z][a-z]+ [a-z]+ [a-z]+ ", line), f"line {i}: {line[:80]}"


def test_v3_captions_are_unique():
    """The reference paper reused Fig. 1's caption for Fig. 3; no two v3 captions may share their
    opening words."""
    starts = [c[:60] for c in re.findall(r"\\caption\{([^}]{20,})", V3)]
    assert len(starts) >= 15
    assert len(starts) == len(set(starts)), [s for s in starts if starts.count(s) > 1]


def test_v3_has_no_open_values():
    """Every value once printed as \\VERIFY{...} now comes from a run record (27 Dec 2026)."""
    assert not re.findall(r"\\VERIFY\{", V3.split(r"\begin{document}")[1])


def test_v3_every_float_is_referenced():
    """Every figure, table and algorithm label of v3 is cited in the text."""
    labels = set(re.findall(r"\\label\{((?:fig|tab|alg):[^}]+)\}", V3))
    gen = set()
    for name in re.findall(r"\\restable\{([^}]+)\}", V3):
        gen.add(f"tab:{name}")
    refs = set(re.findall(r"\\ref\{([^}]+)\}", V3))
    assert not (labels | gen) - refs, sorted((labels | gen) - refs)


# ----------------------------------------------------------------------------- manuscript v4
V4 = (ROOT / "paper" / "v4" / "eviground_manuscript_v4.tex").read_text(encoding="utf-8")
V4_BODY = V4[V4.index(r"\begin{document}") : V4.index(r"\begin{thebibliography}")]
# values no project file holds; each is printed as \MISSING{...} until a verified source is added
V4_MISSING: tuple[str, ...] = ()  # none open


def test_v4_source_comments_name_existing_code():
    comments = SOURCE.findall(V4)
    assert len(comments) >= 40
    for line in comments:
        found = V2_PATHS.findall(line)
        assert found, line
        for path, names in found:
            assert (ROOT / path).is_file(), path
            if path.endswith(".py"):
                text = (ROOT / path).read_text(encoding="utf-8")
                for name in filter(None, (n.strip() for n in names.split(","))):
                    assert _defined(text, name), f"{path}:{name}"


def test_v4_wording_and_clichés():
    body = re.sub(r"(?m)%.*$", "", V4_BODY).lower()
    assert "rule-based verifier" in body
    banned = (*V3_CLICHES, "leverage", "cutting-edge", "paradigm", "notably", "crucially",
              "in the realm of", "it is worth noting", "pivotal", "game-changer")  # fmt: skip
    assert not [c for c in banned if c in body]
    assert "state-of-the-art" not in body  # note g


def _v4_checked_text() -> str:
    body = V4[V4.index(r"\abstract{") : V4.index(r"\section{Introduction}")]
    body += V4[V4.index(r"\section{Related Work}") : V4.index(r"\section{Method}")]
    body += V4[V4.index(r"\section{Experimental Setup}") : V4.index(r"\begin{thebibliography}")]
    body = re.sub(r"(?m)^%.*$", "", body)
    body = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "", body, flags=re.S)
    body = re.sub(r"\\MISSING\{[^}]*\}", "", body)
    body = re.sub(
        r"\\(?:cite|ref|label|includegraphics|restable)(?:\[[^\]]*\])?\{[^}]*\}", "", body
    )
    body = re.sub(r"\{[\d.]+cm\}", "", body)
    return re.sub(r"width=[\d.]+\\textwidth", "", body)


def test_v4_numbers_have_a_source():
    files = [*(ROOT / "results/tables").glob("*.md"), *(ROOT / "results/figures").glob("*.csv")]
    files += [ROOT / "docs" / n for n in ("RESULTS.md", "CHECKPOINTS.md", "EXPERIMENT_LOG.md",
                                          "ANALYSIS_PLAN.md", "LITERATURE_NOTES.md",
                                          "EQUATIONS_REVIEW.md")]  # fmt: skip
    known: set[str] = set()
    for f in files:
        for tok in re.findall(r"\d+\.\d+", f.read_text(encoding="utf-8")):
            known.add(tok)
            known.update(f"{float(tok):.{d}f}" for d in range(1, 5))
    missing = []
    for m in re.finditer(r"(\d+\.\d+)(\\%)?", _v4_checked_text()):
        num, pct = m.group(1), m.group(2)
        forms = {num}
        if pct:
            forms.add(f"{float(num) / 100:.{len(num.split('.')[1]) + 2}f}")
        if not forms & known:
            missing.append(m.group(0))
    assert not missing, missing


def test_v4_comments_hide_no_text():
    for i, line in enumerate(V4.splitlines(), 1):
        if line.lstrip().startswith("%"):
            assert not re.search(r"\\(cite|ref)\{", line), f"line {i}: {line[:80]}"
            assert not re.search(r"\)\s+[A-Z][a-z]+ [a-z]+ [a-z]+ ", line), f"line {i}: {line[:80]}"


def test_v4_structure_follows_the_writing_prompt():
    abstract = V4[V4.index(r"\abstract{") + 10 : V4.index(r"\keywords{")].split("}\n")[0]
    words = len(re.sub(r"\\[a-zA-Z]+", "", abstract).split())
    assert words <= 250, words
    assert r"\cite" not in abstract
    keywords = V4[V4.index(r"\keywords{") + 10 :].split("}")[0].split(",")
    assert 4 <= len(keywords) <= 6
    for rq in ("RQ1", "RQ2", "RQ3", "RQ4"):
        assert f"\\textbf{{{rq}}}" in V4_BODY, rq
        assert f"Answer to {rq}" in V4_BODY, rq
    for c in ("C1", "C2", "C3"):  # review of 27 Dec 2026, C7: the former C4 merged into C3
        assert f"\\textbf{{{c}}}" in V4_BODY, c
    assert r"\textbf{C4}" not in V4_BODY
    for sec in ("Introduction", "Related Work", "Method", "Experimental Setup", "Results",
                "Discussion", "Conclusion"):  # fmt: skip
        assert f"\\section{{{sec}}}" in V4_BODY, sec
    assert r"\section*{Statements and Declarations}" in V4_BODY


def test_v4_notes_and_open_values():
    for g in re.findall(r"(?m)^% note: ([^\n]*)", V4):
        letters = re.findall(r"\b([a-z])\b(?=[ ,(;)]|$)", g)
        assert letters, g
        assert all("a" <= x <= "m" for x in letters), g
    found = re.findall(r"\\MISSING\{([^}]*)\}", V4_BODY)
    assert len(found) == len(V4_MISSING)
    for f in found:
        assert any(f.startswith(k) for k in V4_MISSING), f"unexpected open value: {f}"


def test_v4_captions_unique_and_floats_referenced():
    starts = [c[:60] for c in re.findall(r"\\caption\{([^}]{20,})", V4)]
    assert len(starts) == len(set(starts))
    labels = set(re.findall(r"\\label\{((?:fig|tab|alg):[^}]+)\}", V4))
    labels |= {f"tab:{n}" for n in re.findall(r"\\restable\{([^}]+)\}", V4)}
    refs = set(re.findall(r"\\ref\{([^}]+)\}", V4))
    assert not labels - refs, sorted(labels - refs)


def test_v4_self_check_is_current():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, str(ROOT / "tools" / "v4_selfcheck.py"), "--check"],
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr


V4_SUPP = (ROOT / "paper" / "v4" / "eviground_v4_supplement.tex").read_text(encoding="utf-8")
INTERNAL = re.compile(
    r"(?<![-\w])(?:R[123]|T3|CP\d)\b|Phase C|notebook \d+|\bnb \d+|docs/|tools/|ANALYSIS_PLAN"
    r"|tagged results"
)


def test_v4_main_text_has_no_internal_labels():
    """Review C1: run names, notebooks, files and gate codes stay in the repository and the
    supplement; the main text and its generated main-text tables use descriptive names."""
    body = re.sub(r"(?m)%.*$", "", V4_BODY)
    assert not INTERNAL.findall(body)
    for name in re.findall(r"\\restable\{([^}]+)\}", V4):
        tex = (ROOT / "results" / "tables" / f"{name}.tex").read_text(encoding="utf-8")
        tex = re.sub(r"(?m)^%.*$", "", tex)
        assert not INTERNAL.findall(tex), name


def test_v4_supplement_order_matches_the_s_numbers():
    numbers = dict(re.findall(r"\\defS\{([^}]+)\}\{(\d+)\}", V4))
    tables = re.findall(r"\\restable\{([^}]+)\}", V4_SUPP)
    assert [int(numbers[t]) for t in tables] == list(range(1, len(tables) + 1))
    figures = re.findall(r"\\label\{(fig:[^}]+)\}", V4_SUPP)
    assert [int(numbers[f]) for f in figures] == list(range(1, len(figures) + 1))
    cited = set(re.findall(r"\\Sref\{([^}]+)\}", V4))
    assert cited <= set(numbers), cited - set(numbers)
    assert set(tables) | set(figures) == set(numbers)
    for t in tables:
        assert (ROOT / "results" / "tables" / f"{t}.tex").is_file(), t
