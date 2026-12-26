### Ablation 2 (Holm family of 5)

Full model minus the ablation on the same images (seed 42); paired bootstrap 95% CI (10,000 resamples, seed 42) and Holm-adjusted p over the five pre-registered metrics. The reading column is the pre-registered decision rule's verdict, as recorded. p < 1.0e-4: no bootstrap draw crossed 0 (B = 10,000).

| Metric | Full model | Ablation | Δ full − ablation | 95% CI | Holm p | Pre-registered reading |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| P1 mean accuracy | 0.888 | 0.893 | −0.005 | [−0.008, −0.002] | 6.0e-04 | no detectable difference |
| P2 IoU | 0.520 | 0.456 | +0.065 | [+0.057, +0.072] | < 1.0e-04 | real |
| P2 F1 | 0.685 | 0.626 | +0.058 | [+0.052, +0.065] | < 1.0e-04 | real |
| P3 IoU | 0.396 | 0.366 | +0.031 | [+0.023, +0.038] | < 1.0e-04 | real |
| P3 F1 | 0.568 | 0.536 | +0.032 | [+0.024, +0.040] | < 1.0e-04 | real |
