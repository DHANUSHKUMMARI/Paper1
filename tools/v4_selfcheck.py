"""Per-section self-check of manuscript v4 (the writing prompt's "SELF-CHECK BEFORE RETURNING
EACH SECTION"): every decimal number with the source files that hold it at its printed
precision, every citation with its DOI or arXiv id, every [MISSING] placeholder and every
wording note of docs/RESULTS.md ("% note: <letters>") that a sentence follows.

Writes paper/v4/SELF_CHECK.md; ``--check`` exits 1 if that file is out of date or a number has
no source. Read-only on everything else.

Usage::

    python tools/v4_selfcheck.py [--check]
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "paper" / "v4" / "eviground_manuscript_v4.tex"
OUT = ROOT / "paper" / "v4" / "SELF_CHECK.md"
DOCS = (
    "RESULTS.md",
    "CHECKPOINTS.md",
    "EXPERIMENT_LOG.md",
    "ANALYSIS_PLAN.md",
    "LITERATURE_NOTES.md",
    "EQUATIONS_REVIEW.md",
)
# sections whose numbers come from code constants checked by % source: comments, not from results
CODE_SECTIONS = ("Introduction", "Method")


def source_files() -> list[Path]:
    files = sorted((ROOT / "results" / "tables").glob("*.md"))
    files += sorted((ROOT / "results" / "figures").glob("*_values.csv"))
    return files + [ROOT / "docs" / d for d in DOCS]


def decimals(text: str) -> set[str]:
    """Every <digits>.<digits> pair in the text, e.g. 2.14 and 14.1 from "2.14.1" (linear scan)."""
    out = set()
    for tok in re.findall(r"[\d.]+", text):
        parts = tok.split(".")
        out.update(f"{a}.{b}" for a, b in zip(parts, parts[1:], strict=False) if a and b)
    return out


def index_numbers(files: Sequence[Path]) -> dict[str, list[str]]:
    """Printed form -> the files holding a number that rounds to it."""
    where: dict[str, list[str]] = {}
    for f in files:
        rel = str(f.relative_to(ROOT))
        for tok in decimals(f.read_text(encoding="utf-8")):
            forms = {tok} | {f"{float(tok):.{d}f}" for d in range(1, 5)}
            for form in forms:
                lst = where.setdefault(form, [])
                if rel not in lst:
                    lst.append(rel)
    return where


def clean(text: str) -> str:
    text = re.sub(r"(?m)^%.*$", "", text)
    text = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "", text, flags=re.S)
    text = re.sub(r"\\(?:ref|label|includegraphics|restable)(?:\[[^\]]*\])?\{[^}]*\}", "", text)
    text = re.sub(r"\\MISSING\{[^}]*\}", "", text)
    text = re.sub(r"\{[\d.]+cm\}", "", text)
    return re.sub(r"width=[\d.]+\\textwidth", "", text)


def sections(tex: str) -> list[tuple[str, str]]:
    body = tex[tex.index(r"\begin{document}") : tex.index(r"\begin{thebibliography}")]
    abstract = body[body.index(r"\abstract{") : body.index(r"\keywords{")]
    parts = [("Abstract", abstract)]
    heads = list(re.finditer(r"\\section\*?\{([^}]*)\}", body))
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(body)
        parts.append((m.group(1), body[m.start() : end]))
    return parts


def bib_ids(tex: str) -> dict[str, str]:
    out = {}
    bib = tex[tex.index(r"\begin{thebibliography}") : tex.index(r"\end{thebibliography}")]
    for chunk in bib.split(r"\bibitem{")[1:]:
        key, entry = chunk.split("}", 1)
        doi = re.search(r"doi:\s*(\S+)", entry)
        arx = re.search(r"arXiv(?: preprint arXiv)?:\s*(\d{4}\.\d{4,5})", entry)
        if doi:
            out[key] = "doi:" + doi.group(1).rstrip(".")
        elif arx:
            out[key] = "arXiv:" + arx.group(1)
        else:
            out[key] = "no DOI"
    return out


def number_lines(name: str, text: str, where: dict[str, list[str]], unsourced: list[str]):
    seen: dict[str, list[str] | None] = {}
    for m in re.finditer(r"(\d+\.\d+)(\\%)?", clean(text)):
        num, pct = m.group(1), m.group(2)
        forms = [num]
        if pct:
            forms.append(f"{float(num) / 100:.{len(num.split('.')[1]) + 2}f}")
        src = next((where[f] for f in forms if f in where), None)
        if src is None and name not in CODE_SECTIONS:
            unsourced.append(f"{name}: {m.group(0)}")
        seen.setdefault(m.group(0).replace("\\%", "%"), src)
    lines = [f"- **Numbers ({len(seen)} distinct):**"]
    for n, src in seen.items():
        if src:
            lines.append(f"  - {n}: " + ", ".join(f"`{s}`" for s in src[:3]))
        elif name in CODE_SECTIONS:
            lines.append(f"  - {n}: code constant (`% source:` comment)")
        else:
            lines.append(f"  - {n}: **no source**")
    return lines


def other_lines(text: str, ids: dict[str, str]) -> list[str]:
    keys: list[str] = []
    for g in re.findall(r"\\cite\{([^}]*)\}", text):
        keys += [k.strip() for k in g.split(",") if k.strip() not in keys]
    cites = "; ".join(f"`{k}` {ids.get(k, '?')}" for k in keys) or "none"
    missing = re.findall(r"\\MISSING\{([^}]*)\}", text)
    notes = sorted(
        {n for g in re.findall(r"% note: ([^\n]*)", text) for n in re.findall(r"\b([a-m])\b", g)}
    )
    return [
        f"- **Citations ({len(keys)}):** {cites}",
        "- **[MISSING]:** " + ("; ".join(missing) if missing else "none"),
        "- **Wording notes followed:** " + (", ".join(notes) if notes else "none"),
        "",
    ]


def report(tex: str) -> tuple[str, list[str]]:
    where = index_numbers(source_files())
    ids = bib_ids(tex)
    lines = [
        "# Manuscript v4: per-section self-check",
        "",
        "Generated by `tools/v4_selfcheck.py` from `paper/v4/eviground_manuscript_v4.tex`; "
        "do not edit. For each section: every decimal number with the files that hold it at "
        "its printed precision, every citation with its DOI or arXiv id, the open "
        "`[MISSING]` placeholders and the wording notes of `docs/RESULTS.md` that its "
        "sentences follow. Numbers in the Introduction and Method are code constants, "
        "checked by the `% source:` comments (`tests/test_manuscript_constants.py`).",
        "",
    ]
    unsourced: list[str] = []
    for name, text in sections(tex):
        lines += [f"## {name}", ""]
        lines += number_lines(name, text, where, unsourced)
        lines += other_lines(text, ids)
    return "\n".join(lines) + "\n", unsourced


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    text, unsourced = report(TEX.read_text(encoding="utf-8"))
    if unsourced:
        print("numbers without a source:", unsourced, file=sys.stderr)
    if a.check:
        ok = OUT.is_file() and OUT.read_text(encoding="utf-8") == text and not unsourced
        print("SELF_CHECK.md up to date" if ok else "SELF_CHECK.md out of date or unsourced")
        return 0 if ok else 1
    OUT.write_text(text, encoding="utf-8")
    print(OUT)
    return 1 if unsourced else 0


if __name__ == "__main__":
    raise SystemExit(main())
