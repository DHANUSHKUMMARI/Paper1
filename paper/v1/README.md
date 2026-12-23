# Manuscript version 1 (frozen 23 Dec 2026)

This folder is a frozen copy of the manuscript as it stood on `main` after PR J merged ([DHANUSHKUMMARI/Paper1#163](https://github.com/DHANUSHKUMMARI/Paper1/pull/163), merge commit `fbf222e`). It is never edited.

- **`eviground_manuscript_v1.tex`:** byte-identical to `paper/eviground_manuscript.tex` at `fbf222e`, SHA-256 `0fa3c2dcfc5edd814760ea15f9828292ab1113732de66c9eaa9794d952b8fc17`.
- **`figs/`:** the nine figure PDFs it includes, copied from `paper/figs/` at `fbf222e`.

Compile it with the Springer Nature LaTeX template (`sn-jnl`), which is not in this repository.

**What version 1 holds:** every result of the pre-registered runs (tag `v1.0-results`), with P2 reported on the 1,948 images outside the CP4 development hold-out.

Notebook 25 checked it on `ea02637`, the head of #163, which has the same manuscript:
- 0 untraced numbers out of 369;
- no secrets;
- 12 PENDING author statements.

**Version 2** is written fresh after the three post-hoc runs approved on 23 Dec 2026 have finished and been reported (ANALYSIS_PLAN amendment of 23 Dec 2026):
- R1, NPR and AIDE on raw P1;
- T3, ablation 2's trace-only arm;
- R2, DeepLab v3+ trained on our split.

The working file stays `paper/eviground_manuscript.tex`, which notebook 25 checks. The finished version 2 will be frozen in `paper/v2/` the same way.
