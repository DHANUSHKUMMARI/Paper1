### Robustness (P5)

One perturbation at a time on the frozen P5 subset (detection: 4,000 GenImage images; unified: 500 DiffSeg30k images). The 500 were drawn from all 2,434 P2 images, so 100 of them are CP4 development images; edited-image recall on the 400 others differs from all 500 by at most 0.0105 (noise σ 20), below the 0.02 stop rule, and pooled IoU on the 400 cannot be computed (the P5 file keeps no pixel counts). Detection accuracy with its 95% bootstrap CI (image unit); NPR, AIDE and edited IoU are point values. Descriptive (no tests); no bold: the rows are conditions, not competitors. n/c: AIDE at resize ×0.5 raised a RuntimeError in its 32×32 patch unfold on a 28×37 input (a limit of the model, not rerun). † NPR and AIDE on P5 are post hoc (notebook 28, 16 Dec 2026).

| Condition | EviGround detection · Accuracy | EviGround detection · 95% CI | NPR† · Accuracy | AIDE† · Accuracy | EviGround unified · Edited IoU |
| :--- | ---: | :---: | ---: | ---: | ---: |
| Clean | 0.788 | [0.776, 0.801] | 0.871 | 0.869 | 0.511 |
| JPEG quality 95 | 0.787 | [0.774, 0.799] | 0.667 | 0.588 | 0.495 |
| JPEG quality 75 | 0.767 | [0.754, 0.779] | 0.670 | 0.600 | 0.462 |
| JPEG quality 50 | 0.762 | [0.749, 0.775] | 0.656 | 0.616 | 0.445 |
| Resize × 0.5 | 0.756 | [0.743, 0.769] | 0.605 | n/c | 0.470 |
| Resize × 0.75 | 0.778 | [0.765, 0.791] | 0.778 | 0.785 | 0.504 |
| Resize × 1.5 | 0.769 | [0.756, 0.782] | 0.764 | 0.714 | 0.471 |
| Blur σ (px) 1 | 0.736 | [0.722, 0.749] | 0.519 | 0.811 | 0.453 |
| Blur σ (px) 2 | 0.716 | [0.702, 0.729] | 0.502 | 0.676 | 0.411 |
| Blur σ (px) 3 | 0.703 | [0.689, 0.717] | 0.503 | 0.649 | 0.396 |
| Noise σ (0–255) 5 | 0.735 | [0.721, 0.748] | 0.614 | 0.697 | 0.446 |
| Noise σ (0–255) 10 | 0.662 | [0.647, 0.676] | 0.606 | 0.646 | 0.344 |
| Noise σ (0–255) 20 | 0.544 | [0.529, 0.559] | 0.553 | 0.543 | 0.178 |
