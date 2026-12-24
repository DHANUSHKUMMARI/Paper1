# Notebook generators

**Rule (Dhanush, 14 Dec 2026):** a notebook changes only through its generator, committed here.
Never edit a generated `.ipynb` by hand.

- `make_nbXX.py` holds notebook `XX`'s cells as text and writes `notebooks/XX_*.ipynb` with
  `nbgen.render` (nbformat 4.5, JSON `indent=1`, non-ASCII kept, one trailing newline).
- To change a notebook, edit its generator and run it:
  `python tools/notebooks/make_nb20.py`. With `--check`, the generator only compares and exits 1 on a
  difference.
- `tests/test_notebook_generators.py` runs every `make_nb*.py --check` in CI, so a notebook that
  differs from its generator fails the build.
- The earlier generators lived outside the repository and were lost. A notebook that has no
  generator here gets one rebuilt from the committed notebook the next time it changes, in its own
  PR, with the same byte-identity test before any cell changes.

| Notebook | Generator | Rebuilt |
| --- | --- | --- |
| `notebooks/18c_ablation5.ipynb` | `make_nb18c.py` | new, 16 Dec 2026 (PR 1b: ablation 5 statistics, CPU); cells 1 and 3 (clone; the dry P6 world) are notebook 18b's, word for word |
| `notebooks/20_report.ipynb` | `make_nb20.py` | 14 Dec 2026, from the notebook at main `15295fb` |
| `notebooks/20b_baseline_flops.ipynb` | `make_nb20b.py` | new, 15 Dec 2026 (PR 4: baseline FLOPs and parameters, CPU); takes cell 1 (clone and install) from `make_nb20.py` |
| `notebooks/24b_trufor.ipynb` | `make_nb24b.py` | 15 Dec 2026, from the notebook at main `c3b47b1`; sets the L4 GPU metadata (`nbgen.render(..., metadata=...)`) |
| `notebooks/24c_baselines_p1_raw.ipynb` | `make_nb24c.py` | new, 23 Dec 2026 (post-hoc run R1: NPR and AIDE on raw P1); built from notebook 24's cells with only the raw-P1 block, `r1_*` file names and R1's caps changed; L4 GPU metadata |
| `notebooks/26_ablation_semantic_only.ipynb` | `make_nb26.py` | new, 15 Dec 2026 (Tranche 2); takes cell 1 (clone and install) from `make_nb24b.py`; L4 GPU metadata |
| `notebooks/26b_ablation_trace_only.ipynb` | `make_nb26b.py` | new, 23 Dec 2026 (Tranche 3: ablation 2's trace-only arm, post hoc); notebook 26 with only the arm, the file names and the caps changed; L4 GPU metadata |
| `notebooks/19b_claims_edit_v2.ipynb` | `make_nb19b.py` | new, 24 Dec 2026 (Claims-Edit post-hoc rebuild from COCO train2017: screen on CPU, then generate on a T4); cell 1 from notebook 19, Kolors pins only in generate mode; T4 GPU metadata |
| `notebooks/30_r2_deeplab.ipynb` | `make_nb30.py` | new, 23 Dec 2026 (post-hoc run R2: DeepLab v3+ trained on our DiffSeg30k split, then P2 and P3); cell 1 from `make_nb24b.py`; L4 GPU metadata |
| `notebooks/31_trufor_peak_memory.ipynb` | `make_nb31.py` | new, 24 Dec 2026 (TruFor's peak GPU memory for the efficiency table, as notebook 28 measured NPR and AIDE); cells 1 and 4 from `make_nb24b.py`; L4 GPU metadata |
| `notebooks/27_ablation4_alpha.ipynb` | `make_nb27.py` | new, 16 Dec 2026 (ablation 4, inference only); cell 1 from `make_nb24b.py`; the dry world and P6 cache of notebook 15; L4 GPU metadata |
| `notebooks/28_baselines_p5.ipynb` | `make_nb28.py` | new, 16 Dec 2026 (NPR / AIDE under P5, post hoc, and peak memory); cell 1 from `make_nb24b.py`; upstream checks and staging as notebook 24; L4 GPU metadata |
| `notebooks/29_figures.ipynb` | `make_nb29.py` | new, 17 Dec 2026 (manuscript figures, PR E): tag-checked inputs, seeded image choice, exact-count P2 recompute (CPU bf16, L4 fallback); CPU runtime |
