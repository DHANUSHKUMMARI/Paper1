"""Manuscript v6 (27 Dec 2026): the reference paper's format, self-contained in ``paper/v6``.

The checks of ``tests/test_v5_manuscripts.py`` (sources of every number, plain names, floats
introduced and discussed, citations by first appearance) plus the v6 house rules: no comma before
"and", the plain hyphen as the only dash, unnumbered headings referred to by name, superscript
citations and every figure and table inside ``paper/v6``.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from tests.test_manuscript_constants import SOURCE, V2_PATHS, V3_CLICHES, _defined
from tests.test_v5_manuscripts import _checked_text

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT / "paper" / "v6"
TEX = (V6 / "eviground_v6.tex").read_text(encoding="utf-8")
sys.path.insert(0, str(ROOT))
from reporting.plainnames import leftovers  # noqa: E402


def _body(tex: str = TEX) -> str:
    body = tex[tex.index(r"\begin{document}") : tex.index(r"\begin{thebibliography}")]
    body = re.sub(r"\\author\*?\[[^\]]*\]\{.*?\}\}", "", body)
    return "\n".join(line for line in body.split("\n") if not line.lstrip().startswith("%"))


def _prose(tex: str = TEX) -> str:
    """The body without TikZ pictures, whose ``--`` is a path operator."""
    return re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "", _body(tex), flags=re.S)


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT)


def test_assets_current_and_citations_in_order():
    r = _run("tools/make_v6_assets.py", "--check")
    assert r.returncode == 0, r.stdout + r.stderr
    r = _run("tools/sort_bibliography.py", str(V6 / "eviground_v6.tex"), "--check")
    assert r.returncode == 0, r.stdout + r.stderr


def test_house_rules_no_comma_before_and_and_plain_hyphens():
    texts = [_prose()]
    texts += [p.read_text(encoding="utf-8") for p in (V6 / "tables").glob("*.tex")]
    bib = TEX[TEX.index(r"\begin{thebibliography}") : TEX.index(r"\end{thebibliography}")]
    assert "--" not in bib  # page ranges with a plain hyphen; titles keep their own commas
    assert not re.search("[\u2013\u2014]", bib)
    for t in texts:
        t = "\n".join(line for line in t.split("\n") if not line.lstrip().startswith("%"))
        assert not re.findall(r",\s+and\b", t), re.findall(r".{30},\s+and\b", t)[:3]
        assert "--" not in t, re.findall(r".{20}--.{10}", t)[:3]
        assert not re.search("[\u2013\u2014]", t)
    for tikz in re.findall(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", TEX, re.S):
        labels = " ".join(re.findall(r"\{([^{}]*)\};", tikz))
        assert "--" not in labels
        assert not re.search(r",\s+and\b", labels)


def test_reference_format():
    assert r"\setcounter{secnumdepth}{0}" in TEX
    assert r"\setcitestyle{super" in TEX
    assert "sn-nature" in TEX
    assert "Section~\\ref" not in TEX
    assert "Sections~\\ref" not in TEX
    for sec in ("Introduction", "Related research studies", "System architecture",
                "Dataset summary and evaluation criteria", "Experimental result analysis",
                "Conclusion"):  # fmt: skip
        assert f"\\section{{{sec}}}" in TEX, sec
    for head in ("Author contributions", "Data availability", "Competing interests"):
        assert f"\\bmhead{{{head}}}" in TEX, head
    assert r"\section*{Declarations}" in TEX
    assert r"\label{tab:litreview}" in TEX
    # every equation explained in the next sentence (reference style: "Here, ...")
    assert _prose().count("Here, ") >= 8
    # references: Nature style, "Author, A. et al. Title. Venue (year)."
    bib = TEX[TEX.index(r"\begin{thebibliography}") :]
    items = re.findall(r"\\bibitem\{[^}]+\} ([^\n]+)", bib)
    assert len(items) >= 60
    assert all(re.search(r"\(\d{4}[a-z]?\)\.", it) for it in items)


def test_self_contained_and_plain_names():
    for path in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", TEX):
        if path in re.findall(r"\\IfFileExists\{([^}]+)\}", TEX):
            continue
        assert path.startswith("figs/"), path
        assert (V6 / path).is_file(), path
    for name in re.findall(r"\\restable\{([^}]+)\}", TEX):
        assert (V6 / "tables" / f"{name}.tex").is_file(), name
    assert not leftovers(_body()), leftovers(_body())
    assert not re.search(r"[Ss]upplementar", _body())


def test_every_float_is_introduced_before_and_discussed_after():
    text = _body()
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
        assert (nxt < end and nxt - b < 200) or len(gap.split()) >= 15, f"{label}: no discussion"


def test_numbers_have_a_source():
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
    for m in re.finditer(r"(\d+\.\d+)(\\%)?", _checked_text(TEX)):
        num, pct = m.group(1), m.group(2)
        forms = {num}
        if pct:
            forms.add(f"{float(num) / 100:.{len(num.split('.')[1]) + 2}f}")
        if not forms & known:
            missing.append(m.group(0))
    assert not missing, missing


def test_sources_wording_and_captions():
    comments = SOURCE.findall(TEX)
    assert len(comments) >= 50
    for line in comments:
        for path, names in V2_PATHS.findall(line):
            assert (ROOT / path).is_file(), path
            if path.endswith(".py"):
                text = (ROOT / path).read_text(encoding="utf-8")
                for name in filter(None, (n.strip() for n in names.split(","))):
                    assert _defined(text, name), f"{path}:{name}"
    body = _body().lower()
    banned = (*V3_CLICHES, "leverage", "cutting-edge", "paradigm", "notably", "crucially",
              "in the realm of", "it is worth noting", "pivotal", "game-changer",
              "state-of-the-art")  # fmt: skip
    assert not [c for c in banned if c in body]
    starts = [c[:60] for c in re.findall(r"\\caption\{([^}]{20,})", TEX)]
    assert len(starts) == len(set(starts))
    labels = set(re.findall(r"\\label\{((?:fig|tab|alg):[^}]+)\}", TEX))
    labels |= {f"tab:{n}" for n in re.findall(r"\\restable\{([^}]+)\}", TEX)}
    assert not labels - set(re.findall(r"\\ref\{([^}]+)\}", TEX))
    abstract = TEX[TEX.index(r"\abstract{") + 10 : TEX.index(r"\keywords{")].split("}\n")[0]
    assert len(re.sub(r"\\[a-zA-Z]+", "", abstract).split()) <= 250
