### Ablation 5 (Holm family of 3)

HR-GT (wrong / checkable claims, lower is better) of the grounded final report minus each variant on the same images (flagged masks excluded); paired bootstrap 95% CI (10,000 resamples, seed 42) and Holm-adjusted p over the three pre-registered comparisons. A negative Δ means fewer contradicted claims in the grounded report. Ablation 5 pre-registered Δ, its CI and Holm p only: it has no practical threshold (the three-part rule with 2 × SD is ablation 2's), so no reading label is given.

| Comparison | Images | HR-GT · Grounded (final) | HR-GT · Variant | Δ grounded − variant | 95% CI | Holm p |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| No verifier (P6, 1,474 images) | 1,474 | 0.174 | 0.176 | −0.003 | [−0.005, −0.001] | 0.011 |
| Fixed template (P6, 1,474 images) | 1,474 | 0.174 | 0.220 | −0.046 | [−0.059, −0.033] | 3.0e-04 |
| Image shown (P6 image subset, 486 images) | 486 | 0.158 | 0.591 | −0.432 | [−0.487, −0.379] | 3.0e-04 |
