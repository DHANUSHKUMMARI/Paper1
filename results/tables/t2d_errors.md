### Where the localization errors are: ours vs DeepLab v3+

Pooled edited IoU by subset; missed: share of edited pixels not marked; false marks: falsely marked pixels as a share of the edited area (the error table's own measure, not over-marking). Δ: paired bootstrap 95% CI on the same images (10,000 resamples, seed 42); the rows All (1,948), All (6,000) and Unseen editors use the same bootstrap record as the localization table and the forest plot. Descriptive (no tests). † DeepLab v3+ post hoc (R2).

| Subset | Images | EviGround · IoU | EviGround · Missed | EviGround · False marks | DeepLab v3+† · IoU | DeepLab v3+† · Missed | DeepLab v3+† · False marks | Δ IoU, ours − DeepLab [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| *P2* | | | | | | | | |
| All (1,948) | 1,948 | 0.523 | 0.274 | 0.387 | 0.497 | 0.447 | 0.111 | +0.026 [+0.007, +0.045] |
| AI-generated base | 918 | 0.441 | 0.325 | 0.529 | 0.354 | 0.599 | 0.132 | +0.087 [+0.065, +0.108] |
| Real-photo base | 1,030 | 0.765 | 0.167 | 0.089 | 0.816 | 0.129 | 0.068 | −0.051 [−0.067, −0.035] |
| Edited share < 1% | 12 | 0.036 | 0.138 | 22.988 | 0.007 | 0.541 | 68.885 | +0.029 [+0.007, +0.090] |
| 1–5% | 62 | 0.127 | 0.152 | 5.692 | 0.248 | 0.457 | 1.188 | −0.121 [−0.210, −0.052] |
| 5–15% | 252 | 0.309 | 0.176 | 1.667 | 0.415 | 0.427 | 0.379 | −0.106 [−0.147, −0.067] |
| 15–40% | 879 | 0.464 | 0.231 | 0.658 | 0.478 | 0.438 | 0.175 | −0.014 [−0.033, +0.005] |
| > 40% | 743 | 0.623 | 0.309 | 0.109 | 0.522 | 0.455 | 0.045 | +0.101 [+0.074, +0.127] |
| *P3 BR-Gen* | | | | | | | | |
| All (6,000) | 6,000 | 0.389 | 0.548 | 0.162 | 0.174 | 0.816 | 0.057 | +0.215 [+0.199, +0.229] |
| Unseen editors | 4,800 | 0.396 | 0.537 | 0.167 | 0.134 | 0.858 | 0.053 | +0.262 [+0.244, +0.277] |
| BrushNet | 1,200 | 0.258 | 0.689 | 0.207 | 0.132 | 0.856 | 0.091 | +0.126 [+0.111, +0.141] |
| LaMa | 1,200 | 0.254 | 0.706 | 0.157 | 0.041 | 0.959 | 0.019 | +0.214 [+0.193, +0.234] |
| MAT | 1,200 | 0.665 | 0.264 | 0.107 | 0.137 | 0.859 | 0.027 | +0.528 [+0.495, +0.556] |
| PowerPaint | 1,200 | 0.425 | 0.491 | 0.197 | 0.223 | 0.760 | 0.077 | +0.202 [+0.175, +0.227] |
| SDXL (a training editor) | 1,200 | 0.358 | 0.591 | 0.140 | 0.329 | 0.647 | 0.071 | +0.029 [+0.008, +0.050] |
