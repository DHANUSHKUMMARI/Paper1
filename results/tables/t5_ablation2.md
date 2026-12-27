### Ablation 2: semantic branch only (Holm family of 5)

Full model minus the semantic-only model on the same images (seed 42); paired bootstrap 95% CI (10,000 resamples, seed 42) and Holm-adjusted p over the five pre-registered metrics. Three-part rule (pre-registered): a difference is real only if its CI excludes 0, its Holm p is below 0.05 and |Δ| exceeds 2 × SD (the seed spread of the full model); the rule's label for any other case is "no detectable difference". p < 1.0e-3: no bootstrap draw crossed 0; with B = 10,000 the smallest non-zero two-sided p of the share rule is 2/B = 2.0e-4, and Holm over five tests multiplies it by at most 5. Δ is the trace branch's contribution.

| Metric | Full model | Ablation | Δ full − ablation | 95% CI | Holm p | 2 × SD | Pre-registered reading |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| *Main (P2: the 1,948 images left after the development hold-out)* | | | | | | | |
| P1 mean accuracy | 0.888 | 0.893 | −0.005 | [−0.008, −0.002] | 6.0e-04 | 0.009 | no detectable difference (CI excludes 0, Holm p < 0.05, \|Δ\| < 2 × SD; semantic-only slightly higher) |
| P2 IoU | 0.523 | 0.455 | +0.069 | [+0.061, +0.076] | < 1.0e-03 | 0.005 | real |
| P2 F1 | 0.687 | 0.625 | +0.062 | [+0.055, +0.069] | < 1.0e-03 | 0.004 | real |
| P3 unseen editors (4,800) IoU | 0.396 | 0.366 | +0.031 | [+0.023, +0.038] | < 1.0e-03 | 0.029 | real |
| P3 unseen editors (4,800) F1 | 0.568 | 0.536 | +0.032 | [+0.024, +0.040] | < 1.0e-03 | 0.030 | real |
| *Secondary: P2, all 2,434 images (descriptive)* | | | | | | | |
| P2 IoU | 0.520 | 0.456 | +0.065 | [+0.057, +0.072] |  |  |  |
| P2 F1 | 0.685 | 0.626 | +0.058 | [+0.052, +0.065] |  |  |  |
