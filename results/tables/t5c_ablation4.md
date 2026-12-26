### Ablation 4: token deletion (descriptive)

Mean area under the token-deletion curve on the L4 rerun (lower = the order removes the evidence the model uses sooner, i.e. more faithful). Paired differences with bootstrap 95% CIs; descriptive, no tests. The oracle deletes tokens in order of their true edited share (from the ground-truth mask), not of any model's evidence: it is the validity check of the test (it must beat random), and a model map can beat it because the model's decision does not rest only on the edited pixels. Source: notebook 27 (L4, bf16) on the 300 P6 deletion images; the faithfulness (CP5) table gives notebook 15's run on the same images (T4), hence Grad-CAM++ 0.502 here and 0.503 there.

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
