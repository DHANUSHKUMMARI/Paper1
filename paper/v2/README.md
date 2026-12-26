# Manuscript v2 (from scratch, 26 Dec 2026)

- `eviground_manuscript_v2.tex`: Springer Nature `sn-jnl` v3.1. First target: Multimedia Systems.
- **Written so far:**
  - Introduction;
  - Related Work, with the positioning table updated for EviDet, Defake-o3 and So-Fake-R1;
  - Method.
- **Next:** Setup, Results and Discussion, after Dhanush reviews the final tables (`results/`,
  PR #209). The abstract comes last.
- **Rules:**
  - every number comes from `results/` or a cited source;
  - code facts carry `% source:` comments, which a test checks
    (`tests/test_manuscript_constants.py`);
  - wording follows `docs/RESULTS.md` (Notes for v2) and `docs/LITERATURE_NOTES.md`.
- **References:**
  - 60, in citation order, each looked up on 26 Dec 2026;
  - all authors when six or fewer, else the first three;
  - DOIs from the records.
- **Build:** Overleaf (`sn-jnl.cls` is not in TeX Live). The sandbox check uses an `article` stub:
  0 errors, 0 undefined citations or references, 0 overfull boxes, 15 pages.
- `paper/v1/` stays frozen.
