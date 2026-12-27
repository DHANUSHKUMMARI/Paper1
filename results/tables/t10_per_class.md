### Per-class precision, recall and F1 (seed 42)

From the confusion counts behind the confusion-matrix figure (results/figures/confusion_values.csv, sha256 1960e52d013c): the final three-class decision rule at threshold 0.5 (P1: the raw files). Pooled over images under the three-class rule, so the P1 accuracy here is not the detection table's, which thresholds 1 − p_real at 0.5 per image and averages over the eight generators. Validation AUC: the in-domain validation split at the selected epoch (training logs). Descriptive; no tests.

| Model / set | Class | Precision | Recall | F1 | Images |
| :--- | :--- | ---: | ---: | ---: | ---: |
| *Detection-protocol model, P1 (two classes)* | | | | | |
| | real | 0.696 | 0.998 | 0.820 | 10,000 |
| | generated | 0.996 | 0.565 | 0.721 | 10,000 |
| | macro mean | 0.846 | 0.781 | 0.771 | 20,000 |
| | accuracy (pooled) | | | 0.781 | 20,000 |
| *Unified model, P1 real/generated + P2 edited* | | | | | |
| | real | 0.816 | 0.948 | 0.877 | 10,000 |
| | generated | 0.984 | 0.486 | 0.651 | 10,000 |
| | edited | 0.353 | 0.979 | 0.519 | 1,948 |
| | macro mean | 0.718 | 0.805 | 0.683 | 21,948 |
| | accuracy (pooled) | | | 0.740 | 21,948 |
| *Unified model, SID-Set P3b* | | | | | |
| | real | 0.711 | 0.708 | 0.709 | 2,000 |
| | generated | 0.980 | 0.567 | 0.718 | 2,000 |
| | edited | 0.496 | 0.708 | 0.583 | 2,000 |
| | macro mean | 0.729 | 0.660 | 0.670 | 6,000 |
| | accuracy (pooled) | | | 0.660 | 6,000 |
| *Validation AUC at the selected epoch (in-domain)* | | | | | |
| Detection-protocol model | real vs generated, epoch 15 | | | 0.9997 | |
| Unified model | macro over 3 classes, epoch 16 | | | 0.9979 | |
