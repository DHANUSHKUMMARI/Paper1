"""One command for the reviewer tables and figures in ``results/`` (PR B, 25 Dec 2026).

    python tools/make_results.py [--no-tex]

Paths come from ``eviground.env.get_paths()`` (Drive on Colab; set EVIGROUND_DRIVE_ROOT
elsewhere): notebook 20's tables in ``runs/report/tables``, notebook 29's figures in
``runs/figures``, output in ``runs/results`` (copied into the repository's ``results/`` after a
check).

- Tables (``reporting.pubtables`` / ``pubrender``): LaTeX, Markdown and one HTML page, every cell
  read from notebook 20's table CSVs by exact key; each .tex is compiled alone with pdflatex.
- Figures (``reporting.pubfigs``): drawn from the same CSV rows, PDF + SVG + 300-dpi PNG.
- Notebook 29's eight data figures are copied in (PDF, SVG, PNG); the two figures that
  print dataset pixels (``localization_examples``, ``record_example``) are never copied.
- ``results/MANIFEST.md``: each input's SHA-256, the colormap per quantity, the model colours and
  marks, the colour-vision check, the LaTeX build, warnings and pending cells.
Presentation only: no number is computed here that notebook 20 did not write.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from eviground import plot_style as style  # noqa: E402
from reporting import cvdcheck, figlint, pubfigs, pubrender, pubtables, registry  # noqa: E402

DATA_FIGURES = (
    "detection_per_generator",
    "robustness",
    "ablation",
    "hallucination",
    "confusion",
    "localization",
    "ranking",
    "faithfulness",
)
PIXEL_FIGURES = ("localization_examples", "record_example")  # dataset pixels: never in results/
GROUPS = {  # models drawn together (the colour-vision check runs within each group)
    "detection figures": ("detection", "unified", "NPR", "AIDE", "probe"),
    "localization figures": ("unified", "TruFor", "DeepLab v3+", "SIDA-7B"),
}
INTRO = (
    "Reviewer tables built from notebook 20's table CSVs (the rows RESULTS.md is made from). "
    "Bold: best in its column and block where the paired 95% CI against every other row of the "
    "block excludes 0; n.s.: best, but a paired CI includes 0. Shading: one colormap per "
    "quantity. † post hoc."
)


CODE_DIRS = ("reporting", "src", "tools")  # the code a build depends on


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(REPO), *args],  # noqa: S603, S607
        capture_output=True,
        text=True,
        check=False,
    )


def _commit() -> str:
    """The commit the build ran on; flagged when the code folders differ from it, so a stamp never
    names a revision that cannot reproduce the output (Codex review, 26 Dec 2026)."""
    try:
        head = _git("rev-parse", "--short", "HEAD")
        if head.returncode != 0:
            return "unknown"
        dirty = _git("status", "--porcelain", "--", *CODE_DIRS).stdout.strip()
    except OSError:
        return "unknown"
    sha = head.stdout.strip()
    return f"{sha}, with uncommitted changes in {', '.join(CODE_DIRS)}" if dirty else sha


def make(tables_dir: Path, out: Path, nb29: Path | None = None, tex: bool = True) -> dict:
    out = Path(out)
    t_dir, f_dir = out / "tables", out / "figures"
    for d in (t_dir, f_dir):
        d.mkdir(parents=True, exist_ok=True)
    tables, src, warnings = pubtables.build_all(Path(tables_dir))
    built = {}
    with tempfile.TemporaryDirectory() as work:
        for name, t in tables.items():
            pubrender.write(t, t_dir)
            built[name] = pubrender.compile_check(t, Path(work)) if tex else "not checked"
    (t_dir / "tables.html").write_text(pubrender.html_page(list(tables.values()), INTRO))
    figs, cvd = {}, {}
    for name, fn in pubfigs.FIGURES.items():
        missing = [n for n in pubfigs.NEEDS[name] if not src.has(n)]
        if missing:
            warnings.append(f"{name}: not drawn, missing {', '.join(m + '.csv' for m in missing)}")
            continue
        try:
            fig, _caps = fn(src)
        except LookupError as e:  # a row notebook 20 did not write (e.g. a PENDING R3 part)
            warnings.append(f"{name}: not drawn, {e}")
            continue
        problems = figlint.lint(fig, pubfigs.LETTERS[name])
        if problems:  # notebook 29's rules: nothing is saved that fails them
            warnings.append(f"{name}: not saved, figure lint: {'; '.join(problems)}")
            continue
        figs[name] = style.save(fig, f_dir / f"{name}.pdf")
        _write_values(f_dir / f"{name}_values.csv", _caps)  # the plotted numbers (source data)
        cvd[name] = cvdcheck.check(
            {
                m: {
                    "colour": style.MODEL_COLOURS[m],
                    "marker": style.MODEL_MARKS[m][0],
                    "linestyle": str(style.MODEL_MARKS[m][1]),
                }
                for m in pubfigs.SERIES[name]
            }
        )
        import matplotlib.pyplot as plt

        plt.close(fig)
    copied = _copy_nb29(Path(nb29), f_dir, warnings) if nb29 else {}
    _nb29_values(Path(tables_dir) / "figures.csv", f_dir, {p.split(".")[0] for p in copied})
    if not nb29:
        warnings.append("notebook 29's data figures not copied (no --nb29 folder given)")
    rep = {
        "tables": tables,
        "built": built,
        "figures": figs,
        "copied": copied,
        "cvd": cvd,
        "groups": cvdcheck.group_report(GROUPS),
        "warnings": warnings,
        "src": src,
    }
    (out / "MANIFEST.md").write_text(manifest(rep))
    return rep


VALUE_COLS = ("figure", "label", "value", "ci_lo", "ci_hi", "source", "sha256")
IMAGE_NAME = (".png", ".jpg", ".jpeg", ".tif", ".webp")  # a dataset image's name is never written


def _write_values(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, VALUE_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _nb29_values(figures_csv: Path, f_dir: Path, names: set[str]) -> None:
    """Notebook 29's plotted numbers for each copied data figure, from its ``figures.csv`` rows.
    The pixel figures are never copied, so their rows (an image name among them) are never
    written; any value that names an image file is dropped as well."""
    if not figures_csv.is_file():
        return
    with figures_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for name in sorted(names & set(DATA_FIGURES)):
        out = [
            {"figure": name, "label": r["metric"], "value": r["value"],
             "source": r["source"], "sha256": r["sha256"]}
            for r in rows
            if r["row"] == name and not r["value"].lower().endswith(IMAGE_NAME)
        ]  # fmt: skip
        _write_values(f_dir / f"{name}_values.csv", out)


def _copy_nb29(src_dir: Path, f_dir: Path, warnings: list[str]) -> dict[str, str]:
    copied = {}
    for name in DATA_FIGURES:
        files = [
            src_dir / f"{name}.pdf",
            src_dir / f"{name}.svg",
            src_dir / "previews" / f"{name}.png",
        ]
        have = [p for p in files if p.is_file()]
        if not have:
            warnings.append(f"notebook 29 figure {name}: not found in {src_dir}")
            continue
        for p in have:
            shutil.copy2(p, f_dir / p.name)
            copied[p.name] = registry.sha256(p)
        if len(have) < len(files):
            warnings.append(
                f"notebook 29 figure {name}: only {', '.join(p.suffix for p in have)} "
                "(rerun notebook 29 for the SVG and the 300-dpi PNG)"
            )
    return copied


SEP3 = "| --- | --- | --- |"
WHERE = {
    "row_share": "confusion matrices",
    "iou": "IoU shading (tables), error breakdown",
    "cost": "efficiency shading",
    "paired_difference": "paired-difference shading",
    "attribution": "explanation maps (faithfulness figure)",
    "accuracy": "accuracy shading",
    "f1": "F1 shading",
    "error_rate": "HR-GT shading",
}


def _inputs(rep: dict) -> list[str]:
    src = rep["src"]
    lines = ["## Inputs (SHA-256)", "", "| File | SHA-256 | Used |", SEP3]
    lines += [
        f"| `{f}` | `{sha}` | {'yes' if f in src.used else 'no'} |"
        for f, sha in sorted(src.sha256.items())
    ]
    lines += [
        f"| `{f}` (notebook 29) | `{sha}` | copied |" for f, sha in sorted(rep["copied"].items())
    ]
    return lines


def _colour() -> list[str]:
    lines = [
        "## Colour",
        "",
        "One colormap per quantity (same quantity, same map):",
        "",
        "| Quantity | Colormap | Where |",
        SEP3,
    ]
    lines += [f"| {q} | `{cm}` | {WHERE.get(q, '-')} |" for q, cm in style.QUANTITY_CMAPS.items()]
    lines += [
        "",
        "Model colours and marks (the same in every figure):",
        "",
        "| Model | Colour | Marker | Line | Filled |",
        "| --- | --- | --- | --- | --- |",
    ]
    for m, c in style.MODEL_COLOURS.items():
        mk, ls, filled = style.MODEL_MARKS[m]
        lines.append(f"| {m} | `{c}` | `{mk}` | `{ls}` | {'yes' if filled else 'no (baseline)'} |")
    return lines


def _cvd(rep: dict) -> list[str]:
    lines = [
        "## Colour-vision check (protanopia, deuteranopia, grayscale)",
        "",
        f"Pairs closer than ΔE {cvdcheck.MIN_DE:g} (OKLab × 100) under a view:",
        "",
    ]
    for scope, found in [*rep["groups"].items(), *rep["cvd"].items()]:
        if not found:
            lines.append(f"- {scope}: none")
        for f in found:
            sep = (
                "told apart by marker / line style"
                if f["told_apart_by_marker_or_line"]
                else "NOT told apart: fix"
            )
            lines.append(
                f"- {scope}: {f['pair'][0]} / {f['pair'][1]}, {f['view']}, ΔE {f['delta_e']}: {sep}"
            )
    return lines


def _outputs(rep: dict) -> list[str]:
    lines = ["## Tables", "", "| Table | LaTeX build | Pending cells |", SEP3]
    for name, t in rep["tables"].items():
        b = rep["built"][name]
        lines.append(f"| `{name}` | {'compiles' if b is None else b} | {len(t.pending())} |")
    lines += ["", "## Figures", ""]
    lines += [
        f"- `{n}`: drawn here (PDF, SVG, PNG at {style.PREVIEW_DPI} dpi)" for n in rep["figures"]
    ]
    lines += [f"- `{n}`: notebook 29" for n in DATA_FIGURES if f"{n}.pdf" in rep["copied"]]
    lines.append(f"- never copied (dataset pixels): {', '.join(PIXEL_FIGURES)}")
    pend = pubrender.pending_cells(list(rep["tables"].values()))
    lines += ["", "## Warnings and pending", ""]
    lines += [f"- {w}" for w in rep["warnings"]] + [f"- pending: {p}" for p in pend]
    if not rep["warnings"] and not pend:
        lines.append("- none")
    return lines


def manifest(rep: dict) -> str:
    head = [
        "# results/: manifest",
        "",
        f"Built {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} from commit "
        f"`{_commit()}` by `tools/make_results.py`. Presentation only: every number is read "
        "from the inputs below; none is computed here.",
        "",
    ]
    parts = [head, _inputs(rep), [""], _colour(), [""], _cvd(rep), [""], _outputs(rep)]
    return "\n".join(line for part in parts for line in part) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Paths come from ``eviground.env.get_paths()`` (Drive on Colab; the EVIGROUND_DRIVE_ROOT
    folder elsewhere), never from the command line: tables from ``runs/report/tables``, notebook
    29's figures from ``runs/figures``, output to ``runs/results``."""
    from eviground.env import get_paths

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-tex", action="store_true", help="skip the pdflatex build check")
    a = ap.parse_args(argv)
    runs = get_paths().runs
    rep = make(runs / "report" / "tables", runs / "results", runs / "figures", tex=not a.no_tex)
    bad = [n for n, b in rep["built"].items() if b not in (None, "not checked")]
    print(
        f"tables: {len(rep['tables'])}, figures drawn: {len(rep['figures'])}, "
        f"copied: {len(rep['copied'])}, warnings: {len(rep['warnings'])} -> {runs / 'results'}"
    )
    for w in rep["warnings"]:
        print(" warning:", w)
    if bad:
        print("LaTeX build failed:", bad)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
