### Localization of edited pixels

Pooled edited-pixel IoU; 95% bootstrap CIs (10,000 resamples, seed 42; P2 the image, P3 the BR-Gen source image). Paired differences: the forest plot. P3 unseen editors leaves out SDXL, one of our training editors. TruFor's P3 scores only images within its pixel limit; its paired difference uses those images.

| Model | P2, 1,948 · IoU | P2, 1,948 · 95% CI | P3 BR-Gen, 6,000 · IoU | P3 BR-Gen, 6,000 · 95% CI | P3 unseen editors, 4,800 · IoU | P3 unseen editors, 4,800 · 95% CI |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: |
| *Pre-registered protocol: each model's mask, whatever its verdict* | | | | | | |
| EviGround (unified, seed 42) | **0.523** | [0.510, 0.537] | **0.389** | [0.367, 0.406] | **0.396** | [0.375, 0.413] |
| TruFor | 0.319 | [0.299, 0.339] | 0.188 | [0.173, 0.203] | 0.183 | [0.168, 0.198] |
| DeepLab v3+ (trained on our split)† | 0.497 | [0.477, 0.518] | 0.174 | [0.161, 0.186] | 0.134 | [0.124, 0.145] |
| SIDA-7B†, upper bound (told the image is tampered) | 0.309 | [0.292, 0.326] | 0.180 | [0.166, 0.193] | 0.186 | [0.172, 0.200] |
| *Gated by each model's own verdict (R3, SIDA's main reading)* | | | | | | |
| EviGround, gated† | **0.523** |  | **0.388** |  | **0.395** |  |
| SIDA-7B† (main reading) | 0.098 | [0.086, 0.111] | 0.052 | [0.046, 0.059] | 0.053 | [0.046, 0.061] |
| *Published: DiffSeg30k paper, Glide + Kolors held out; own split and label* | | | | | | |
| DeepLab v3+ (arXiv:2511.19111v3, Table 4, p. 5) | 0.927 |  |  |  |  |  |
| SegFormer-B2 (arXiv:2511.19111v3, Table 4, p. 5) | 0.951 |  |  |  |  |  |

- SIDA-7B (R3): released weights, not retrained; its mask is read with a fixed 'tampered' answer. Gated: a mask counts only when the model's own verdict is edited / tampered. SIDA's own CIs: the same bootstrap on CPU from its per-image files (tools/extra_cis.py); our gated row has no CI.
- Published: the DiffSeg30k paper's binary mIoU with Glide and Kolors held out, on its own split. Its label keeps every pixel of an AI-generated base positive; ours marks edited pixels only, so the rows are not comparable (the label check rescores P2 under both).
- Bold: best in its column and block, with the paired 95% CI against every other row of the block excluding 0.
- †: post hoc (dated ANALYSIS_PLAN amendments); descriptive, CIs only.
