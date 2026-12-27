"""Put a manuscript's \\bibitem entries in the order of first citation, so that references are
numbered 1, 2, 3, ... as they first appear in the text (Springer and Nature numbered styles).

Comments are ignored when finding the first citation. An entry that is never cited is an error.

    python tools/sort_bibliography.py paper/v5/<file>.tex [--check]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CITE = re.compile(r"\\cite[pt]?\*?(?:\[[^\]]*\])?\{([^}]*)\}")


def first_citation_order(tex: str) -> list[str]:
    """Citation keys in order of first appearance in the body (comments removed)."""
    body = tex[: tex.index(r"\begin{thebibliography}")]
    body = re.sub(r"(?<!\\)%.*", "", body)
    seen: list[str] = []
    for group in CITE.findall(body):
        for key in (k.strip() for k in group.split(",")):
            if key and key not in seen:
                seen.append(key)
    return seen


def sort_bibliography(tex: str) -> str:
    start = tex.index(r"\begin{thebibliography}")
    end = tex.index(r"\end{thebibliography}")
    bib = tex[start:end]
    head, *items = re.split(r"(?=\\bibitem\{)", bib)
    entries = {
        re.match(r"\\bibitem\{([^}]*)\}", it).group(1): it.rstrip("\n") + "\n" for it in items
    }
    order = first_citation_order(tex)
    missing = [k for k in order if k not in entries]
    unused = [k for k in entries if k not in order]
    if missing or unused:
        raise SystemExit(f"STOP: cited without an entry {missing}; entries never cited {unused}")
    return tex[:start] + head + "".join(entries[k] for k in order) + tex[end:]


def checked_path(path: Path) -> Path:
    real = os.path.realpath(path)
    top = os.path.realpath(REPO)
    if not real.startswith(top + os.sep):
        raise SystemExit(f"STOP: {path} is outside the repository")
    return Path(real)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tex", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    path = checked_path(a.tex)
    tex = path.read_text(encoding="utf-8")
    out = sort_bibliography(tex)
    if a.check:
        ok = out == tex
        print("bibliography in citation order" if ok else "bibliography NOT in citation order")
        return 0 if ok else 1
    path.write_text(out, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
