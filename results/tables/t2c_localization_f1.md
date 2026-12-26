### Localization: pixel F1 and pixel AUC

Pooled edited-pixel F1 on the images and protocol of the IoU table, with 95% bootstrap CIs; bold only where every paired CI of ours − row excludes 0. Pixel AUC is a point value on the sets notebook 20 scored it on (P2: all 2,434 images; P3: our full set, TruFor within its pixel limit; DeepLab v3+ from the error breakdown on the same sets as ours), not paired, never bolded. † post hoc (R2).

| Model | P2, 1,948 · F1 | P2, 1,948 · 95% CI | P3 BR-Gen, 6,000 · F1 | P3 BR-Gen, 6,000 · 95% CI | P3 unseen editors, 4,800 · F1 | P3 unseen editors, 4,800 · 95% CI | Pixel AUC (not paired) · P2, all 2,434 | Pixel AUC (not paired) · P3 BR-Gen |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | ---: | ---: |
| EviGround (unified, seed 42) | **0.687** | [0.675, 0.699] | **0.560** | [0.537, 0.577] | **0.568** | [0.545, 0.585] | 0.830 | 0.703 |
| TruFor | 0.484 | [0.461, 0.507] | 0.317 | [0.295, 0.338] | 0.309 | [0.287, 0.331] | 0.764 | 0.559 |
| DeepLab v3+ (trained on our split)† | 0.664 | [0.646, 0.683] | 0.296 | [0.278, 0.314] | 0.237 | [0.221, 0.253] | 0.872 | 0.633 |

- Bold: best in its column and block, with the paired 95% CI against every other row of the block excluding 0.
- †: post hoc (dated ANALYSIS_PLAN amendments); descriptive, CIs only.
