"""Notebook 25 (CP10): text-only integrity checks of the manuscript. No LaTeX build.

Checks, all on the ``.tex`` source and the files notebook 20 wrote (``runs/report/``):
1. **Tags:** every ``\\PENDING{}``, ``\\CITE{}``, ``\\VC{}`` and ``\\figslot{}`` left in the text,
   and every ``\\UV`` (unverified entry) in the bibliography only (line numbers).
2. **Claim words** (outperform, state of the art, SOTA, generalizes, robust): each use outside
   comments and the bibliography must carry ``% claim: C<n>`` on its line, and contribution C<n>
   must have at least one PASS row in the RESULTS.md claims–evidence matrix.
3. **Number tracing:** every decimal number and every percentage in the body (``0.785``,
   ``97.5\\%``, ``20\\%``) must equal, at the printed precision, a value in one of the named
   table CSVs (``reporting.tables``). A line marked ``% source: <where>`` (a published baseline,
   a pre-registered threshold) is exempt and listed as declared; ``% source[0.951, 10\\%]: <where>``
   declares only the numbers named in the brackets, so the rest of the line is still traced.
   "At the printed precision" means within half a unit of the last printed digit (a stored
   0.4725 printed as 0.473 is traced; binary rounding would give 0.472).
4. **Secrets:** the repository's own token patterns (``repo_audit.scan_blob``).
The verdict is PASS only when every list is empty.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

TAGS = ("PENDING", "CITE", "VC", "figslot", "UV")
CLAIM_WORDS = re.compile(
    r"\b(outperform(?:s|ed|ing)?|state[- ]of[- ]the[- ]art|sota|generali[sz]e[sd]?|robust)\b",
    re.IGNORECASE,
)
CLAIM_MARK = re.compile(r"%\s*claim:\s*(C[1-4])")
SOURCE_MARK = re.compile(r"%\s*source(?:\[([^\]]*)\])?:\s*(\S.*)$")
# a full stop after a number ends the sentence; only ".<digit>" continues it (a version)
NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(\\%)?(?!\d|\.\d)")
TABLE_NAMES = (
    "data_integrity",
    "cp4_dev",
    "faithfulness",
    "explanations",
    "cp8_generation",
    "t4_gate_attempt",
    "phase_c_test",
    "detection_seeds",
    "baselines",
    "adapter_checks",
    "p2_rest",  # P2 on the other 80% (23 Dec 2026)
    "ablation2_rest",
    "ablation2_trace",  # T3, post hoc (23 Dec 2026)
    "baselines_raw",  # R1, post hoc (23 Dec 2026)
    "r2_deeplab",  # R2, post hoc (23 Dec 2026)
    "errors",  # error breakdown, descriptive (24 Dec 2026)
    "p7_generation",  # the Claims-Edit rebuild (C4; 23 Dec 2026)
    "p7_scoring",
    "p7_reports",
    "multiregion",  # multi-region check, post hoc (24 Dec 2026)
    "figures",  # notebook 29: every number a figure caption may print (PR E, 17 Dec 2026)
)


def body_lines(tex: str) -> list[tuple[int, str]]:
    """(line number, text without its comment) for the body: definitions (``\\newcommand``) and
    the bibliography are left out."""
    out = []
    for i, line in enumerate(tex.splitlines(), 1):
        if "\\begin{thebibliography}" in line or line.lstrip().startswith("\\bibitem"):
            break
        code = re.split(r"(?<!\\)%", line, maxsplit=1)[0]
        if code.strip() and "\\newcommand" not in code:
            out.append((i, code))
    return out


def _code_lines(tex: str) -> list[tuple[int, str]]:
    """(line number, text without its comment) for every line, definitions left out."""
    out = []
    for i, line in enumerate(tex.splitlines(), 1):
        code = re.split(r"(?<!\\)%", line, maxsplit=1)[0]
        if code.strip() and "\\newcommand" not in code:
            out.append((i, code))
    return out


def _bibliography_lines(tex: str) -> list[tuple[int, str]]:
    """(line number, text without its comment) inside the bibliography: from its start (the
    first line the body leaves out) up to ``\\end{thebibliography}``."""
    body = {i for i, _ in body_lines(tex)}
    last_body = max(body, default=0)
    out = []
    for i, code in _code_lines(tex):
        if i <= last_body or i in body:
            continue
        out.append((i, code))
        if "\\end{thebibliography}" in code:
            break
    return out


def tags(tex: str) -> dict[str, list[int]]:
    """Line numbers of each tag. ``\\UV`` marks bibliography entries, so it is counted in the
    bibliography only; the other tags in the body."""
    found: dict[str, list[int]] = {t: [] for t in TAGS}
    for i, code in body_lines(tex):
        for t in TAGS:
            if t != "UV":
                found[t] += [i] * len(re.findall(r"\\" + t + r"\s*\{", code))
    for i, code in _bibliography_lines(tex):
        found["UV"] += [i] * len(re.findall(r"\\UV(?![A-Za-z])", code))
    return found


def matrix_status(results_md: str) -> dict[str, set[str]]:
    """Statuses per contribution from the RESULTS.md matrix rows ``| C1 | ... | **PASS** | ...``."""
    out: dict[str, set[str]] = {}
    for line in results_md.splitlines():
        m = re.match(r"\|\s*(C[1-4])\s*\|.*\|\s*\*\*(PASS|FAIL|PENDING|REPORTED)\*\*\s*\|", line)
        if m:
            out.setdefault(m.group(1), set()).add(m.group(2))
    return out


def claim_words(tex: str, statuses: Mapping[str, set[str]]) -> list[dict[str, Any]]:
    """Claim-word uses that are unmarked, or marked with a contribution that has no PASS row."""
    raw = tex.splitlines()
    bad = []
    for i, code in body_lines(tex):
        for m in CLAIM_WORDS.finditer(code):
            if m.group(0).lower() == "robust" and code[m.end() : m.end() + 4].lower() == "ness":
                continue
            mark = CLAIM_MARK.search(raw[i - 1])
            if not mark:
                bad.append({"line": i, "word": m.group(0), "why": "no '% claim: C<n>' mark"})
            elif "PASS" not in statuses.get(mark.group(1), set()):
                bad.append(
                    {
                        "line": i,
                        "word": m.group(0),
                        "why": f"{mark.group(1)} has no PASS row in RESULTS.md",
                    }
                )
    return bad


def _parse(m: re.Match[str]) -> tuple[float, int] | None:
    """(value, decimals) of a matched number, or None for integers, section numbers and versions
    such as "v1.4" (fewer than two decimals and no percent sign). A percentage is divided by 100
    and gains two decimals of precision."""
    text, percent = m.group(1), bool(m.group(2))
    decimals = len(text.split(".")[1]) if "." in text else 0
    if decimals < 2 and not percent:
        return None
    if percent:
        return float(text) / 100, decimals + 2
    return float(text), decimals


def _declared(mark: re.Match[str] | None, text: str) -> str | None:
    """The declared source of one printed number: the whole line's ``% source:``, or only the
    numbers listed in ``% source[...]``."""
    if not mark:
        return None
    if mark.group(1) is None:
        return mark.group(2).strip()
    listed = {t.strip() for t in mark.group(1).split(",")}
    return mark.group(2).strip() if text in listed else None


def numbers(tex: str) -> list[dict[str, Any]]:
    raw = tex.splitlines()
    out = []
    for i, code in body_lines(tex):
        declared = SOURCE_MARK.search(raw[i - 1])
        for m in NUMBER.finditer(code):
            parsed = _parse(m)
            if parsed:
                out.append(
                    {
                        "line": i,
                        "text": m.group(0),
                        "value": parsed[0],
                        "decimals": parsed[1],
                        "declared": _declared(declared, m.group(0)),
                    }
                )
    return out


def table_values(paths: Iterable[Path]) -> list[float]:
    vals = []
    for p in paths:
        if not Path(p).is_file():
            continue
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    vals.append(float(r["value"]))
                except (TypeError, ValueError):
                    continue
    return vals


def untraced(nums: Sequence[Mapping[str, Any]], values: Sequence[float]) -> list[dict[str, Any]]:
    """Numbers that no table value reproduces at the printed precision."""
    out = []
    for n in nums:
        if n.get("declared"):
            continue
        d = n["decimals"]
        if not any(abs(v - n["value"]) <= 0.5 * 10**-d + 1e-12 for v in values):
            out.append(dict(n))
    return out


def check(tex: str, results_md: str | None, table_csvs: Iterable[Path]) -> dict[str, Any]:
    """The full report. ``results_md`` None (notebook 20 has not run) is reported and fails."""
    from eviground.utils import repo_audit

    statuses = matrix_status(results_md or "")
    found_tags = tags(tex)
    nums = numbers(tex)
    values = table_values(table_csvs)
    report = {
        "tags": {t: {"count": len(v), "lines": v} for t, v in found_tags.items()},
        "claim_words": claim_words(tex, statuses),
        "numbers": {
            "found": len(nums),
            "table_values": len(values),
            "declared": [n for n in nums if n["declared"]],
            "untraced": untraced(nums, values),
        },
        "secrets": repo_audit.scan_blob("manuscript.tex", tex.encode()),
        "results_md_found": results_md is not None,
    }
    report["pass"] = (
        not any(found_tags.values())
        and not report["claim_words"]
        and not report["numbers"]["untraced"]
        and not report["secrets"]
        and report["results_md_found"]
    )
    return report
