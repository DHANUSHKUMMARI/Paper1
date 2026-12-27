"""Build manuscript v5 copy 1 (structure of the reference paper) from copy 2 (journal guidelines).

Copy 1 has the same content, numbers, tables and figures as copy 2, arranged like the reference
paper chosen by Dhanush (27 Dec 2026): Introduction ending in an organization paragraph; "Related
research studies" reviewed one study at a time and summarized in a literature table; "System
architecture"; "Dataset summary and evaluation criteria"; "Experimental result analysis" with the
discussion inside it; Conclusion; "Declarations". The parts copy 2 lacks are kept in
``paper/v5/reference_parts.tex``. Building copy 1 from copy 2 keeps the two copies identical in
every number; ``--check`` fails when copy 1 is out of date.

    python tools/make_v5_reference_copy.py [--check]
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from sort_bibliography import sort_bibliography  # noqa: E402

V5 = ROOT / "paper" / "v5"
SOURCE = V5 / "eviground_v5_springer.tex"
PARTS = V5 / "reference_parts.tex"
OUT = V5 / "eviground_v5_reference.tex"

RENAMES = (  # copy 2 heading -> copy 1 heading (labels unchanged, so every reference still works)
    (r"\section{Related Work}\label{sec:related}",
     r"\section{Related research studies}\label{sec:related}"),
    (r"\subsection{Positioning}", r"\subsection{Positioning against the closest systems}"),
    (r"\section{Method}\label{sec:method}", r"\section{System architecture}\label{sec:method}"),
    (r"\subsection{Overview}\label{sec:overview}",
     r"\subsection{Overview of the proposed system}\label{sec:overview}"),
    (r"\section{Experimental Setup}\label{sec:setup}",
     r"\section{Dataset summary and evaluation criteria}\label{sec:setup}"),
    (r"\subsection{Datasets and protocols}\label{sec:data}",
     r"\subsection{Dataset description}\label{sec:data}"),
    (r"\subsection{Evaluation metrics}\label{sec:metrics}",
     r"\subsection{Metrics for evaluation}\label{sec:metrics}"),
    (r"\section{Results}\label{sec:results}",
     r"\section{Experimental result analysis}\label{sec:results}"),
    (r"\section*{Statements and Declarations}", r"\section*{Declarations}"),
)  # fmt: skip


def parts() -> dict[str, str]:
    text = PARTS.read_text(encoding="utf-8")
    found = dict(re.findall(r"(?ms)^%%PART (\w+)\n(.*?)^%%END$", text))
    for name in ("organization", "explain", "littable"):
        if name not in found:
            raise SystemExit(f"STOP: part {name} missing from {PARTS.name}")
    return {k: v.strip("\n") for k, v in found.items()}


def replace_once(s: str, old: str, new: str) -> str:
    if s.count(old) != 1:
        raise SystemExit(f"STOP: expected one {old[:60]!r} in copy 2, found {s.count(old)}")
    return s.replace(old, new)


def build() -> str:
    s = SOURCE.read_text(encoding="utf-8")
    p = parts()
    head = "% EviGround manuscript v5, copy 2: Springer Nature journal guidelines (sn-jnl), "
    copy1 = (
        "% EviGround manuscript v5, copy 1: structure of the reference paper, built from\n"
        "% copy 2 by tools/make_v5_reference_copy.py (do not edit; edit copy 2 or\n"
        "% reference_parts.tex). Copy 2 header follows: Springer Nature journal guidelines "
        "(sn-jnl), "
    )
    s = replace_once(s, head, copy1)
    for old, new in RENAMES:
        s = replace_once(s, old, new)
    # the organization paragraph closes the Introduction
    a = s.index(r"Section~\ref{sec:related} groups prior work by task")
    b = s.index("\n", a)
    s = s[:a] + p["organization"] + s[b:]
    # explainable systems reviewed one by one
    a = s.index(r"\subsection{Explaining forensic decisions}")
    a = s.index("\n", a) + 1
    b = s.index(r"\subsection{Positioning against the closest systems}")
    s = s[:a] + p["explain"] + "\n\n" + p["littable"] + "\n\n" + s[b:]
    # the discussion becomes the last part of the result analysis
    a = s.index(r"\section{Discussion}\label{sec:discussion}")
    b = s.index(r"\section{Conclusion}")
    disc = s[a:b].replace(r"\subsection{", r"\subsubsection{")
    disc = disc.replace(r"\section{Discussion}", r"\subsection{Discussion}", 1)
    s = s[:a] + disc + s[b:]
    return sort_bibliography(s)  # numbered by first citation in this copy's own order


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    out = build()
    if a.check:
        ok = OUT.is_file() and OUT.read_text(encoding="utf-8") == out
        print("copy 1 current" if ok else "copy 1 out of date: run tools/make_v5_reference_copy.py")
        return 0 if ok else 1
    OUT.write_text(out, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
