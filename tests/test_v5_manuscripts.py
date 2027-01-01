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

from tests import manuscript_checks as mc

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
    return mc.body(tex)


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
    assert not mc.float_problems(_tex(copy))


def test_numbers_have_a_source(copy):
    assert not mc.unsourced_numbers(_tex(copy))


def test_source_comments_name_existing_code(copy):
    assert not mc.source_comment_problems(_tex(copy))


def test_wording_captions_and_references(copy):
    assert not mc.wording_problems(_tex(copy))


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
