### Trace branch only (Holm family of 5; T3)

Full model minus the trace-only model on the same images (seed 42); paired bootstrap 95% CI (10,000 resamples, seed 42) and Holm-adjusted p over the five pre-registered metrics. Three-part rule (pre-registered): a difference is real only if its CI excludes 0, its Holm p is below 0.05 and |Δ| exceeds 2 × SD (the seed spread of the full model); the rule's label for any other case is "no detectable difference". p < 1.0e-3: no bootstrap draw crossed 0; with B = 10,000 the smallest non-zero two-sided p of the share rule is 2/B = 2.0e-4, and Holm over five tests multiplies it by at most 5. Δ is the semantic branch's contribution. T3 was added after the main run by a dated ANALYSIS_PLAN amendment, before it ran; its statistics are pre-registered there, exactly as for ablation 2. The trace-only model failed the training-health checks A2 (real crops: any mark 0.443, area 0.055) and A3 (generated crops: 0.184, 0.0255); it over-marks unedited images, so these Δ may overstate the semantic branch's contribution (docs/EXPERIMENT_LOG.md, 23 Dec 2026).

| Metric | Full model | Ablation | Δ full − ablation | 95% CI | Holm p | 2 × SD | Pre-registered reading |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| *Main (P2: the 1,948 images left after the development hold-out)* | | | | | | | |
| P1 mean accuracy | 0.888 | 0.847 | +0.041 | [+0.036, +0.046] | < 1.0e-03 | 0.009 | real |
| P2 IoU | 0.523 | 0.413 | +0.110 | [+0.100, +0.120] | < 1.0e-03 | 0.005 | real |
| P2 F1 | 0.687 | 0.584 | +0.103 | [+0.093, +0.112] | < 1.0e-03 | 0.004 | real |
| P3 unseen editors (4,800) IoU | 0.396 | 0.255 | +0.141 | [+0.130, +0.152] | < 1.0e-03 | 0.029 | real |
| P3 unseen editors (4,800) F1 | 0.568 | 0.406 | +0.161 | [+0.151, +0.172] | < 1.0e-03 | 0.030 | real |
| *Secondary: P2, all 2,434 images (descriptive)* | | | | | | | |
| P2 IoU | 0.520 | 0.411 | +0.109 | [+0.101, +0.118] |  |  |  |
| P2 F1 | 0.685 | 0.582 | +0.102 | [+0.094, +0.110] |  |  |  |
