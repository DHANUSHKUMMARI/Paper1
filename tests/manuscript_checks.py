"""Checks shared by the v5 and v6 manuscript tests (one place, so the copies cannot drift)."""

from __future__ import annotations

import re
from pathlib import Path

from tests.test_manuscript_constants import SOURCE, V2_PATHS, V3_CLICHES, _defined

ROOT = Path(__file__).resolve().parents[1]
BANNED = (*V3_CLICHES, "leverage", "cutting-edge", "paradigm", "notably", "crucially",
          "in the realm of", "it is worth noting", "pivotal", "game-changer",
          "state-of-the-art")  # fmt: skip
SOURCE_FILES = ("RESULTS.md", "CHECKPOINTS.md", "EXPERIMENT_LOG.md", "ANALYSIS_PLAN.md",
                "LITERATURE_NOTES.md", "EQUATIONS_REVIEW.md")  # fmt: skip


def body(tex: str) -> str:
    """Document body without comments, the author block and the bibliography."""
    text = tex[tex.index(r"\begin{document}") : tex.index(r"\begin{thebibliography}")]
    text = re.sub(r"\\author\*?\[[^\]]*\]\{.*?\}\}", "", text)
    return "\n".join(line for line in text.split("\n") if not line.lstrip().startswith("%"))


def float_problems(tex: str) -> list[str]:
    """Floats not cited earlier in their own (sub)section, or followed by no discussion before
    the next heading; a float directly followed by another float (a table and the chart drawn
    from it) shares the discussion that follows the pair."""
    text = body(tex)
    heads = [m.start() for m in re.finditer(r"\\(?:sub)*section\*?\{", text)] + [len(text)]
    items = []
    for m in re.finditer(r"\\begin\{(figure|table|algorithm)\}(.*?)\\end\{\1\}", text, re.S):
        items.append((re.search(r"\\label\{([^}]+)\}", m.group(2)).group(1), m.start(), m.end()))
    for m in re.finditer(r"\\restable\{([^}]+)\}", text):
        items.append((f"tab:{m.group(1)}", m.start(), m.end()))
    items.sort(key=lambda x: x[1])
    problems = [] if len(items) >= 50 else [f"only {len(items)} floats"]
    for k, (label, a, b) in enumerate(items):
        start = max(h for h in heads if h <= a)
        end = min(h for h in heads if h > a)
        if not re.search(re.escape(f"\\ref{{{label}}}"), text[start:a]):
            problems.append(f"{label}: not cited before")
        nxt = min([end] + [i[1] for i in items[k + 1 :] if i[1] >= b])
        gap = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", "", text[b:nxt])
        if not (nxt < end and nxt - b < 200) and len(gap.split()) < 15:
            problems.append(f"{label}: no discussion after it")
    return problems


def checked_text(tex: str) -> str:
    """Abstract, introduction, related work, and setup to the end (Method holds equations)."""
    text = tex[tex.index(r"\abstract{") : tex.index(r"\label{sec:method}")]
    text += tex[tex.index(r"\label{sec:setup}") : tex.index(r"\begin{thebibliography}")]
    text = re.sub(r"(?m)^%.*$", "", text)
    text = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "", text, flags=re.S)
    text = re.sub(r"\\(?:cite|ref|label|includegraphics|restable)(?:\[[^\]]*\])?\{[^}]*\}", "",
                  text)  # fmt: skip
    return re.sub(r"\{[\d.]+cm\}|width=[\d.]+\\textwidth|fraction\}\{[\d.]+\}", "", text)


def known_numbers() -> set[str]:
    """Every decimal of the results tables, the records and the chart value files, with its
    roundings. Value files count by their value and interval columns only, and the ROC file by
    its summary rows: its 1,620 curve points would otherwise accept almost any decimal."""
    import csv

    tokens: list[str] = []
    for f in [*(ROOT / "results/tables").glob("*.md"), *(ROOT / "docs" / n for n in SOURCE_FILES)]:
        tokens += re.findall(r"\d+\.\d+", f.read_text(encoding="utf-8"))
    for f in (ROOT / "results/figures").glob("*_values.csv"):
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                label = row.get("label", "")
                if f.name == "roc_pr_values.csv" and not re.search(
                    r"\| (auc_roc|average_precision|eer)$", label
                ):
                    continue
                for col in ("value", "ci_lo", "ci_hi"):
                    tokens += re.findall(r"\d+\.\d+", row.get(col) or "")
                tokens += re.findall(r"\d+\.\d+", label)
    known: set[str] = set()
    for tok in tokens:
        known.add(tok)
        known.update(f"{float(tok):.{d}f}" for d in range(1, 5))
    return known


def unsourced_numbers(tex: str) -> list[str]:
    """Decimals of the checked text that no results table, chart value file or record holds."""
    known = known_numbers()
    missing = []
    for m in re.finditer(r"(\d+\.\d+)(\\%)?", checked_text(tex)):
        num, pct = m.group(1), m.group(2)
        forms = {num}
        if pct:
            forms.add(f"{float(num) / 100:.{len(num.split('.')[1]) + 2}f}")
        if not forms & known:
            missing.append(m.group(0))
    return missing


def source_comment_problems(tex: str) -> list[str]:
    comments = SOURCE.findall(tex)
    problems = [] if len(comments) >= 50 else [f"only {len(comments)} source comments"]
    for line in comments:
        for path, names in V2_PATHS.findall(line):
            if not (ROOT / path).is_file():
                problems.append(path)
            elif path.endswith(".py"):
                text = (ROOT / path).read_text(encoding="utf-8")
                wanted = filter(None, (x.strip() for x in names.split(",")))
                problems += [f"{path}:{n}" for n in wanted if not _defined(text, n)]
    return problems


def wording_problems(tex: str) -> list[str]:
    """Banned phrases, repeated captions, unreferenced floats and an abstract over 250 words."""
    problems = [c for c in BANNED if c in body(tex).lower()]
    starts = [c[:60] for c in re.findall(r"\\caption\{([^}]{20,})", tex)]
    problems += [f"caption repeated: {s}" for s in set(starts) if starts.count(s) > 1]
    labels = set(re.findall(r"\\label\{((?:fig|tab|alg):[^}]+)\}", tex))
    labels |= {f"tab:{n}" for n in re.findall(r"\\restable\{([^}]+)\}", tex)}
    problems += [f"not referenced: {x}" for x in labels - set(re.findall(r"\\ref\{([^}]+)\}", tex))]
    abstract = tex[tex.index(r"\abstract{") + 10 : tex.index(r"\keywords{")].split("}\n")[0]
    if len(re.sub(r"\\[a-zA-Z]+", "", abstract).split()) > 250:
        problems.append("abstract over 250 words")
    return problems


def _numbers_in(path: Path) -> set[str]:
    out: set[str] = set()
    for tok in re.findall(r"\d+\.\d+", path.read_text(encoding="utf-8")):
        out.add(tok)
        out.update(f"{float(tok):.{d}f}" for d in range(1, 5))
    return out


def source_mismatches(tex: str) -> list[str]:
    """Stricter than ``unsourced_numbers``: each paragraph followed by a ``% source:`` comment
    that names results or record files must take every decimal from those files."""
    text = tex[tex.index(r"\abstract{") : tex.index(r"\begin{thebibliography}")]
    blocks = re.split(r"\n(?=% source: )", text)
    out = []
    for i in range(1, len(blocks)):
        src = blocks[i].split("\n", 1)[0]
        paths = [ROOT / p for p in re.findall(r"((?:results|docs)/[\w./-]+\.(?:md|csv))", src)]
        if not paths or not all(p.is_file() for p in paths):
            continue
        para = re.split(r"\n\s*\n|\\end\{(?:figure|table|algorithm)\}|\\restable\{[^}]*\}",
                        blocks[i - 1])[-1]  # fmt: skip
        para = "\n".join(line for line in para.split("\n") if not line.lstrip().startswith("%"))
        para = re.sub(r"\\(?:cite|ref|label|includegraphics|nameref)(?:\[[^\]]*\])?\{[^}]*\}",
                      "", para)  # fmt: skip
        para = re.sub(r"\{[\d.]+cm\}|width=[\d.]+\\textwidth", "", para)
        known = set().union(*(_numbers_in(p) for p in paths))
        for m in re.finditer(r"(\d+\.\d+)(\\%)?", para):
            num, pct = m.group(1), m.group(2)
            forms = {num}
            if pct:
                forms.add(f"{float(num) / 100:.{len(num.split('.')[1]) + 2}f}")
            if not forms & known:
                out.append(f"{m.group(0)} not in {src[10:]}")
    return out
