# Manuscript v3 (27 Dec 2026)

- `eviground_manuscript_v3.tex`: Springer Nature `sn-jnl` v3.1, the v2 text restructured in the
  layout of the reference paper Dhanush chose (Introduction; Related Work with a gap table;
  Methodology with Figs. 1–5 and Algorithm 1; Setup with metric definitions; Results and
  Discussion; Conclusion and Future Work). v2 (`paper/v2/`) is unchanged.
- **Open values**, printed in red as `[VERIFY_FROM_LOG: ...]` (a test lists them):
  1. class counts of the unified training index;
  2. CPU, RAM, Python, PyTorch and CUDA versions of the seed-42 sessions.
- **ROC/PR (Fig. 7)**: from Dhanush's Colab CPU run of `tools/make_roc_pr.py` at `e0af825` on
  27 Dec 2026 (inputs `p1_detection_seed42.csv` a186a6b8…, `p1_unified_s42_seed42.csv`
  85363a87…); files copied read-only from Drive `runs/figures/v3/`.
- **Fig. 2** draws a schematic until `figs/views_example.pdf` exists
  (`tools/make_views_figure.py` on a licence-cleared photo; never committed).
- **Back matter** (`\PENDING`): acknowledgements, funding, competing interests, ethics, data and
  code availability, CRediT roles, AI-use disclosure — by the authors.
- **Build:** Overleaf with `sn-jnl.cls`. The sandbox check uses an `article` stub: 0 errors,
  0 undefined references, 0 overfull boxes.
