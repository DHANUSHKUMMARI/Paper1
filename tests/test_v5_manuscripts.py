"""Manuscript v5 (27 Dec 2026): two self-contained copies with plain test-set names.

Copy 2 (``eviground_v5_springer.tex``) follows the journal guidelines; copy 1
(``eviground_v5_reference.tex``) follows the reference paper's structure and is built from copy 2
by ``tools/make_v5_reference_copy.py``. Both carry every table and figure in the main text.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_manuscript_constants import SOURCE, V2_PATHS, V3_CLICHES, _defined

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "paper" / "v5"
COPIES = {
    "journal": V5 / "eviground_v5_springer.tex",
    "reference": V5 / "eviground_v5_reference.tex",
}
sys.path.insert(0, str(ROOT))
from reporting.plainnames import leftovers  # noqa: E402


def _tex(name: str) -> str:
    return COPIES[name].read_text(encoding="utf-8")


def _body(tex: str) -> str:
    """Document body without comments, the author block and the bibliography."""
    body = tex[tex.index(r"\begin{document}") : tex.index(r"\begin{thebibliography}")]
    body = re.sub(r"\\author\*?\[[^\]]*\]\{.*?\}\}", "", body)
    return "\n".join(line for line in body.split("\n") if not line.lstrip().startswith("%"))


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT)


@pytest.fixture(params=sorted(COPIES))
def copy(request) -> str:
    return request.param


def test_generated_parts_are_current():
    r = _run("tools/make_v5_assets.py", "--check")
    assert r.returncode == 0, r.stdout + r.stderr
    r = _run("tools/make_v5_reference_copy.py", "--check")
    assert r.returncode == 0, r.stdout + r.stderr


def test_no_supplementary_file_and_no_internal_names(copy):
    tex = _tex(copy)
    body = _body(tex)
    assert r"\Sref" not in tex
    assert r"\defS" not in tex
    assert not re.search(r"[Ss]upplementar", body)
    assert not leftovers(body), leftovers(body)
    for name in re.findall(r"\\restable\{([^}]+)\}", tex):
        table = (V5 / "tables" / f"{name}.tex").read_text(encoding="utf-8")
        assert not leftovers(table), (name, leftovers(table))


def test_every_figure_exists_and_uses_plain_labels(copy):
    tex = _tex(copy)
    optional = set(re.findall(r"\\IfFileExists\{([^}]+)\}", tex))  # each has a TikZ fallback
    for path in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        if path in optional:
            continue
        path = path.replace(r"\resdir", "../../results")
        assert (V5 / path).resolve().is_file(), path
        if "/results/figures/" in str((V5 / path).resolve()):
            svg = (V5 / path).resolve().with_suffix(".svg").read_text(encoding="utf-8")
            texts = " ".join(re.findall(r"<text\b[^>]*>([^<]*)</text>", svg))
            assert not leftovers(texts), (path, leftovers(texts))


def test_citations_numbered_by_first_appearance(copy):
    r = _run("tools/sort_bibliography.py", str(COPIES[copy]), "--check")
    assert r.returncode == 0, r.stdout + r.stderr


def test_every_float_is_introduced_before_and_discussed_after(copy):
    """Each table, figure and algorithm is cited in its own (sub)section before it appears, and
    prose follows it before the next heading; a float directly followed by another float (a table
    and the chart drawn from it) shares the discussion that follows the pair."""
    text = _body(_tex(copy))
    heads = [m.start() for m in re.finditer(r"\\(?:sub)*section\*?\{", text)] + [len(text)]
    items = []
    for m in re.finditer(r"\\begin\{(figure|table|algorithm)\}(.*?)\\end\{\1\}", text, re.S):
        items.append((re.search(r"\\label\{([^}]+)\}", m.group(2)).group(1), m.start(), m.end()))
    for m in re.finditer(r"\\restable\{([^}]+)\}", text):
        items.append((f"tab:{m.group(1)}", m.start(), m.end()))
    items.sort(key=lambda x: x[1])
    assert len(items) >= 50
    for k, (label, a, b) in enumerate(items):
        start = max(h for h in heads if h <= a)
        end = min(h for h in heads if h > a)
        assert re.search(re.escape(f"\\ref{{{label}}}"), text[start:a]), (
            f"{label}: not cited before"
        )
        nxt = min([end] + [i[1] for i in items[k + 1 :] if i[1] >= b])
        gap = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", "", text[b:nxt])
        paired = nxt < end and nxt - b < 200
        assert paired or len(gap.split()) >= 15, f"{label}: no discussion after it"


def _checked_text(tex: str) -> str:
    """Abstract, introduction, related work, and setup to the end (Method holds equations)."""
    body = tex[tex.index(r"\abstract{") : tex.index(r"\label{sec:method}")]
    body += tex[tex.index(r"\label{sec:setup}") : tex.index(r"\begin{thebibliography}")]
    body = re.sub(r"(?m)^%.*$", "", body)
    body = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "", body, flags=re.S)
    body = re.sub(
        r"\\(?:cite|ref|label|includegraphics|restable)(?:\[[^\]]*\])?\{[^}]*\}", "", body
    )
    body = re.sub(r"\{[\d.]+cm\}|width=[\d.]+\\textwidth|fraction\}\{[\d.]+\}", "", body)
    return body


def test_numbers_have_a_source(copy):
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
    for m in re.finditer(r"(\d+\.\d+)(\\%)?", _checked_text(_tex(copy))):
        num, pct = m.group(1), m.group(2)
        forms = {num}
        if pct:
            forms.add(f"{float(num) / 100:.{len(num.split('.')[1]) + 2}f}")
        if not forms & known:
            missing.append(m.group(0))
    assert not missing, missing


def test_source_comments_name_existing_code(copy):
    comments = SOURCE.findall(_tex(copy))
    assert len(comments) >= 50
    for line in comments:
        for path, names in V2_PATHS.findall(line):
            assert (ROOT / path).is_file(), path
            if path.endswith(".py"):
                text = (ROOT / path).read_text(encoding="utf-8")
                for name in filter(None, (n.strip() for n in names.split(","))):
                    assert _defined(text, name), f"{path}:{name}"


def test_wording_captions_and_references(copy):
    tex = _tex(copy)
    body = _body(tex).lower()
    banned = (*V3_CLICHES, "leverage", "cutting-edge", "paradigm", "notably", "crucially",
              "in the realm of", "it is worth noting", "pivotal", "game-changer",
              "state-of-the-art")  # fmt: skip
    assert not [c for c in banned if c in body]
    starts = [c[:60] for c in re.findall(r"\\caption\{([^}]{20,})", tex)]
    assert len(starts) == len(set(starts))
    labels = set(re.findall(r"\\label\{((?:fig|tab|alg):[^}]+)\}", tex))
    labels |= {f"tab:{n}" for n in re.findall(r"\\restable\{([^}]+)\}", tex)}
    assert not labels - set(re.findall(r"\\ref\{([^}]+)\}", tex))
    abstract = tex[tex.index(r"\abstract{") + 10 : tex.index(r"\keywords{")].split("}\n")[0]
    assert len(re.sub(r"\\[a-zA-Z]+", "", abstract).split()) <= 250


def test_structure_of_each_copy():
    journal, reference = _tex("journal"), _tex("reference")
    for sec in ("Introduction", "Related Work", "Method", "Experimental Setup", "Results",
                "Discussion", "Conclusion"):  # fmt: skip
        assert f"\\section{{{sec}}}" in journal, sec
    assert r"\section*{Statements and Declarations}" in journal
    for sec in ("Introduction", "Related research studies", "System architecture",
                "Dataset summary and evaluation criteria", "Experimental result analysis",
                "Conclusion"):  # fmt: skip
        assert f"\\section{{{sec}}}" in reference, sec
    assert r"\subsection{Discussion}" in reference
    assert r"\section*{Declarations}" in reference
    assert r"\label{tab:litreview}" in reference
    assert "The remainder of this paper" in reference
    # copy 1 holds every number of copy 2 (it only adds the literature review)
    nums = set(re.findall(r"\d+\.\d+", _body(journal)))
    assert nums <= set(re.findall(r"\d+\.\d+", _body(reference)))
