### Trace branch only (Holm family of 5; T3)

Full model minus the trace-only model on the same images (seed 42); paired bootstrap 95% CI (10,000 resamples, seed 42) and Holm-adjusted p over the five pre-registered metrics. Three-part rule (pre-registered): a difference is real only if its CI excludes 0, its Holm p is below 0.05 and |Δ| exceeds 2 × SD (the seed spread of the full model); the rule's label for any other case is "no detectable difference". p < 1.0e-4: no bootstrap draw crossed 0 (B = 10,000). Δ is the semantic branch's contribution. T3 was added after the main run by a dated ANALYSIS_PLAN amendment, before it ran; its statistics are pre-registered there, exactly as for ablation 2.

| Metric | Full model | Ablation | Δ full − ablation | 95% CI | Holm p | 2 × SD | Pre-registered reading |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| *Main (P2: the 1,948 images left after the development hold-out)* | | | | | | | |
| P1 mean accuracy | 0.888 | 0.847 | +0.041 | [+0.036, +0.046] | < 1.0e-04 | 0.009 | real |
| P2 IoU | 0.523 | 0.413 | +0.110 | [+0.100, +0.120] | < 1.0e-04 | 0.005 | real |
| P2 F1 | 0.687 | 0.584 | +0.103 | [+0.093, +0.112] | < 1.0e-04 | 0.004 | real |
| P3 IoU | 0.396 | 0.255 | +0.141 | [+0.130, +0.152] | < 1.0e-04 | 0.029 | real |
| P3 F1 | 0.568 | 0.406 | +0.161 | [+0.151, +0.172] | < 1.0e-04 | 0.030 | real |
| *Secondary: P2, all 2,434 images (descriptive)* | | | | | | | |
| P2 IoU | 0.520 | 0.411 | +0.109 | [+0.101, +0.118] |  |  |  |
| P2 F1 | 0.685 | 0.582 | +0.102 | [+0.094, +0.110] |  |  |  |
