### Evidence-map faithfulness (CP5) and counterfactual consistency

CP5 gate (pre-registered): FAIL; neither map passes all three checks, and the decoder stays the primary map. EPG ratio: energy share inside the true region over the region's area share; the bar is 1.5 with a one-sided Wilcoxon p < 0.01. Randomization: SSIM between the trained map and the map after the last step of top-down layer re-initialization, bar SSIM < 0.5, with Spearman beside it; the record is notebook 15, the pre-registered repair, and notebook 14's first run is shown for reference. Deletion: AUC of the prediction as tokens are deleted in the map's order, against random order (lower is better); notebook 15 ran on a T4, not the planned L4 (ablation 4 reruns it on the L4). CC: share of cited regions where replacing the region's tokens (those with at least 25% of their pixels in it) by their tile's mean token lowers the predicted class's probability by at least 0.2 and by more than the mean fall for 10 random token sets of the same size.

| Map / check | Validation (nb 14) · EPG ratio | Randomization (nb 15, record) · SSIM | Randomization (nb 15, record) · Spearman | SSIM, first run (nb 14) | Token deletion (nb 15, 300 P6 images, T4) · AUC | Token deletion (nb 15, 300 P6 images, T4) · Random order | Token deletion (nb 15, 300 P6 images, T4) · Verdict | P6 evidence · CC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Mask decoder (primary map) | 2.00 (pass) | 0.546 (FAIL) | 0.130 | 0.545 | 0.435 | 0.569 | PASS |  |
| Grad-CAM++ | 1.38 (fail) | 0.376 (pass) | 0.043 | 0.455 | 0.503 | 0.569 | PASS |  |
| Cited regions, all images |  |  |  |  |  |  |  | 0.113 |
| Cited regions, edited images |  |  |  |  |  |  |  | 0.108 |
