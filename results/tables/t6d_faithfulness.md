### Evidence-map faithfulness (CP5) and counterfactual consistency

CP5 gate (pre-registered): FAIL. EPG ratio: energy share inside the true region over the region's area share; the bar is 1.5 with a one-sided Wilcoxon p < 0.01. Randomization: SSIM between the trained map and the map after the last step of top-down layer re-initialization; the bar is SSIM < 0.5 (the gate run decides; the rerun mean is shown beside it). Deletion: AUC of the prediction as tokens are deleted in the map's order, against random order (lower is better). CC: share of cited regions where replacing the region's tokens (those with at least 25% of their pixels in it) by their tile's mean token lowers the predicted class's probability by at least 0.2 and by more than the mean fall for 10 random token sets of the same size.

| Map / check | Validation · EPG ratio | Validation · Randomization SSIM | Validation · SSIM, rerun (mean) | P6, 1,500 · Deletion AUC | P6, 1,500 · Random order | P6, 1,500 · Deletion | P6 evidence · CC |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Mask decoder (primary map) | 2.00 (pass) | 0.545 (FAIL) | 0.546 | 0.435 | 0.569 | PASS |  |
| Grad-CAM++ | 1.38 (fail) | 0.455 (pass) | 0.376 | 0.503 | 0.569 | PASS |  |
| Cited regions, all images |  |  |  |  |  |  | 0.113 |
| Cited regions, edited images |  |  |  |  |  |  | 0.108 |
