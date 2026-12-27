# Manuscript v5 (27 Dec 2026)

Two copies of the same paper, each self-contained: every table and figure is in the main text and
there is **no supplementary file**. Test sets are named by their datasets (GenImage test,
DiffSeg30k held-out editors, BR-Gen, SID-Set, Chameleon, perturbed sets, explanation set and its
MLLM subset, Claims-Edit) instead of the protocol codes P1–P7 used in the repository and in v4.

| File | What it is |
| --- | --- |
| `eviground_v5_springer.tex` | **Copy 2**: Springer Nature journal guidelines (`sn-jnl`, `sn-mathphys-num`): Introduction, Related Work, Method, Experimental Setup, Results, Discussion, Conclusion, Statements and Declarations. Edit this file. |
| `eviground_v5_reference.tex` | **Copy 1**: the structure of the reference paper (Sci. Rep. CDSS-IALD): Introduction ending in an organization paragraph, Related research studies reviewed one study at a time with a literature summary table, System architecture, Dataset summary and evaluation criteria, Experimental result analysis (with the discussion), Conclusion, Declarations. **Generated**; do not edit. |
| `reference_parts.tex` | The parts copy 1 adds (organization paragraph, per-study review, literature table). Every fact about another system comes from `docs/LITERATURE_NOTES.md`. |
| `tables/` | Plain-name copies of `results/tables/*.tex` (`tools/make_v5_assets.py`); the numbers of every table body are checked to be unchanged. |
| `figs/` | Five results figures relabelled with plain names from their own SVGs and printed to vector PDF (labels only; drawings unchanged). |
| `ASSETS.md` | SHA-256 of every source of `tables/` and `figs/`. |

## Rebuild

```bash
python tools/make_v5_assets.py
python tools/make_v5_reference_copy.py
python tools/sort_bibliography.py paper/v5/eviground_v5_springer.tex --check
```

Both copies compile with `pdflatex` from this folder (the class file `sn-jnl.cls` must be beside
them, as on Overleaf). Checked here with the 2019 `sn-jnl` class: copy 2 55 pages, copy 1 58 pages,
0 errors, one overfull box of 0.74 pt; with a stand-in article class: 0 errors, 0 overfull.

## What changed from v4

- **Citations** are numbered 1, 2, 3, ... in order of first appearance in each copy
  (`tools/sort_bibliography.py`).
- **References** no longer run past the margin: DOIs are set with `\url` (`xurl`), which may break
  them at any character, and the list is set ragged right.
- **Floats**: every table, figure and algorithm is cited before it in its own section or
  subsection and is followed by its discussion; no float leaves the (sub)section that discusses it
  (`placeins` and a barrier before each subsection); placement `!htbp`, so pages are not left half
  empty. A table and the chart drawn from it appear as a pair, discussed after the pair.
- **No supplement**: the 14 former supplementary tables and the confusion matrices are in the
  Results, each introduced and discussed.
- **Three-class results** (real, AI-generated, locally edited): confusion matrices, per-class
  precision, recall and F1, and a precision–recall chart, with what each error means.
- **Nine further chart types** from the run records (`tools/make_v5_figures.py`): slope chart,
  radar chart, heat map, violin and box plot, dumbbell chart, forest plot, bubble chart, seed dot
  plot and a precision–recall scatter with equal-F1 curves.

## Supplementary material and the journal's file rules

v5 needs no supplementary file, so the journal's supplementary rules do not constrain it. Springer's
guideline pages returned HTTP 503 from this environment on 27 Dec 2026, so the target journal's
exact rules (one combined PDF or separate files; accepted formats; size limits) were **not**
checked here. If a later version adds supplementary material, check the journal's "Submission
guidelines" page, keep the main text self-contained, cite every supplementary item from the main
text ("Supplementary Table S1"), and remember that supplementary files are reviewed but published
as uploaded, without copyediting.

## Still open (unchanged from v4)

- A build with the official current Springer class on Overleaf (the class is not reachable here).
- Author statements (funding, competing interests, ethics, data and code availability, CRediT,
  AI-tool disclosure) are marked `\PENDING{...}`.
- The language model's time per report was not logged.
