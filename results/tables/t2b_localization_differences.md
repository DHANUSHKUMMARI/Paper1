### Localization: ours minus each baseline

Pooled edited IoU, ours − row on the same images; paired bootstrap 95% CIs (10,000 resamples, seed 42; P2 the image, P3 the BR-Gen source image). Descriptive: no tests. In the gated block, ours is gated by its own verdict.

| Model | Δ IoU, ours − row [95% CI] · P2, 1,948 | Δ IoU, ours − row [95% CI] · P3 BR-Gen, 6,000 | Δ IoU, ours − row [95% CI] · P3 unseen editors, 4,800 |
| :--- | :---: | :---: | :---: |
| *Pre-registered protocol: each model's mask, whatever its verdict* | | | |
| TruFor | +0.204 [+0.185, +0.224] | +0.210 [+0.191, +0.229] | +0.223 [+0.204, +0.241] |
| DeepLab v3+ (trained on our split)† | +0.026 [+0.007, +0.045] | +0.215 [+0.199, +0.229] | +0.262 [+0.244, +0.277] |
| SIDA-7B†, upper bound (told the image is tampered) | +0.214 [+0.196, +0.232] | +0.209 [+0.194, +0.223] | +0.210 [+0.195, +0.225] |
| *Gated by each model's own verdict (R3, SIDA's main reading)* | | | |
| SIDA-7B† (main reading) | +0.425 [+0.408, +0.441] | +0.335 [+0.316, +0.351] | +0.342 [+0.322, +0.358] |

- †: post hoc (dated ANALYSIS_PLAN amendments); descriptive, CIs only.
