### Ablation 4: token deletion (descriptive)

Mean area under the token-deletion curve on the L4 rerun (lower = the order removes the evidence the model uses sooner, i.e. more faithful). Paired differences with bootstrap 95% CIs; descriptive, no tests. The oracle is a reference, not a method.

| Order | Mean AUC | Against random | Δ | 95% CI |
| :--- | ---: | :---: | ---: | :---: |
| *Mean AUC per deletion order* | | | | |
| Oracle (reference) | 0.511 |  |  |  |
| Random order | 0.569 |  |  |  |
| Mask decoder | 0.435 | PASS |  |  |
| Grad-CAM++ | 0.502 | PASS |  |  |
| α (evidence weights) | 0.433 | PASS |  |  |
| *Paired differences* | | | | |
| α − Grad-CAM++ |  |  | −0.070 | [−0.087, −0.054] |
| α − mask decoder |  |  | −0.002 | [−0.010, +0.005] |
