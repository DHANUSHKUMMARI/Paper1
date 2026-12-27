### Detection on P1 (eight GenImage generators)

Mean accuracy over the eight generators, 95% bootstrap CIs (10,000 resamples, seed 42; image unit stratified by generator × label). Holm p: McNemar against a linear probe on frozen CLIP ViT-L/14 features (no LoRA) trained on the same data as each model (pre-registered family). NPR and AIDE: released GenImage SD v1.4 weights; ours − baseline paired CIs are descriptive (no tests). The detection protocol is like-for-like with the baselines (trained on GenImage SD v1.4). † NPR and AIDE on raw files are post hoc (R1); their harmonized values are in the tagged results.

| Model | P1 raw files · Mean acc. | P1 raw files · 95% CI | P1 raw files · Holm p vs probe | P1 harmonized · Mean acc. | P1 harmonized · 95% CI | P1 harmonized · Holm p vs probe |
| :--- | ---: | :---: | :---: | ---: | :---: | :---: |
| *P1 test (20,000 images)* | | | | | | |
| EviGround (detection protocol) | 0.782 | [0.779, 0.786] | 2.6e-44 | 0.775 | [0.772, 0.779] | 4.4e-25 |
| Linear probe on frozen CLIP, trained on the detection-protocol data | 0.813 | [0.809, 0.817] |  | 0.798 | [0.794, 0.801] |  |
| EviGround (unified, seed 42) | 0.888 | [0.884, 0.892] | 0.333 | 0.871 | [0.867, 0.875] | 0.804 |
| Linear probe on frozen CLIP, trained on the unified model's data | 0.891 | [0.887, 0.895] |  | 0.870 | [0.866, 0.875] |  |
| NPR (released weights) | 0.881 † | [0.876, 0.885] † |  | 0.759 | [0.753, 0.764] |  |
| AIDE (released weights) | 0.872 † | [0.868, 0.875] † |  | 0.607 | [0.604, 0.611] |  |
