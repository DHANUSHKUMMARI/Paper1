### P2 under two label definitions (seed 42, 1,948 images)

Pooled edited IoU on the 1,948 P2 images. Our label: only edited pixels are positive (an AI-generated base is read as background). DiffSeg30k label (arXiv 2511.19111v3, Annotations): every pixel of an AI-generated base is positive. What-if: the measured real-base counts plus every AI-base pixel marked. 95% image bootstrap CIs (10,000 resamples, seed 42). Post hoc (review of 27 Dec 2026); descriptive.

| Model | Our label · IoU | 95% CI | Real bases | AI bases | DiffSeg30k label · IoU | 95% CI | AI bases | What-if: all AI-base pixels marked |
| :--- | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| EviGround (unified, seed 42) | 0.523 | [0.510, 0.537] | 0.765 | 0.441 | 0.485 | [0.475, 0.497] | 0.433 | 0.963 |
| DeepLab v3+ (trained on our split) | 0.497 | [0.477, 0.518] | 0.816 | 0.354 | 0.288 | [0.275, 0.303] | 0.192 | 0.971 |

- Images: 1,030 real bases, 918 AI-generated bases; AI bases hold 0.690 of all P2 pixels.
- Published (DiffSeg30k paper, Table 4, Glide + Kolors held out, its own split and label): DeepLab v3+ 0.927, SegFormer 0.951 (mIoU, binary). Not comparable with the rows above; quoted with their source.

### P3 BR-Gen by source (seed 42)

Pooled edited IoU with 95% bootstrap CIs (10,000 resamples, seed 42; the BR-Gen source image as cluster). Δ: ours − row, paired on the same images; descriptive. DiffSeg30k's COCO bases carry no ids, so a COCO overlap with BR-Gen's COCO sources cannot be ruled out (RESEARCH_SPEC, P3); ImageNet + Places with the four unseen editors is free of both. TruFor scores only images within its pixel limit. Post hoc presentation of pre-registered rows (review of 27 Dec 2026).

| Part | Model | Images | IoU | 95% CI | Δ ours − row [95% CI] |
| :--- | :--- | ---: | ---: | :---: | :---: |
| COCO sources, unseen editors (1,600) | EviGround (unified, seed 42) | 1,600 | 0.463 | [0.448, 0.479] |  |
| COCO sources, unseen editors (1,600) | DeepLab v3+ (trained on our split) | 1,600 | 0.164 | [0.147, 0.182] | +0.299 [+0.279, +0.319] |
| COCO sources, unseen editors (1,600) | TruFor | 1,600 | 0.112 | [0.095, 0.130] | +0.351 [+0.329, +0.373] |
| COCO sources, unseen editors (1,600) | SIDA-7B, upper bound (told the image is tampered) | 1,600 | 0.179 | [0.160, 0.200] | +0.284 [+0.262, +0.305] |
| COCO sources, unseen editors (1,600) | SIDA-7B, gated by its verdict | 1,600 | 0.077 | [0.064, 0.091] | +0.386 [+0.368, +0.404] |
| ImageNet sources, unseen editors (1,600) | EviGround (unified, seed 42) | 1,600 | 0.385 | [0.310, 0.444] |  |
| ImageNet sources, unseen editors (1,600) | DeepLab v3+ (trained on our split) | 1,600 | 0.188 | [0.154, 0.224] | +0.196 [+0.148, +0.240] |
| ImageNet sources, unseen editors (1,600) | TruFor | 1,596 | 0.160 | [0.134, 0.189] | +0.268 [+0.230, +0.304] |
| ImageNet sources, unseen editors (1,600) | SIDA-7B, upper bound (told the image is tampered) | 1,600 | 0.181 | [0.144, 0.218] | +0.203 [+0.159, +0.246] |
| ImageNet sources, unseen editors (1,600) | SIDA-7B, gated by its verdict | 1,600 | 0.039 | [0.030, 0.051] | +0.345 [+0.277, +0.402] |
| Places sources, unseen editors (1,600) | EviGround (unified, seed 42) | 1,600 | 0.357 | [0.343, 0.372] |  |
| Places sources, unseen editors (1,600) | DeepLab v3+ (trained on our split) | 1,600 | 0.086 | [0.076, 0.097] | +0.271 [+0.257, +0.285] |
| Places sources, unseen editors (1,600) | TruFor | 1,600 | 0.246 | [0.219, 0.275] | +0.111 [+0.077, +0.143] |
| Places sources, unseen editors (1,600) | SIDA-7B, upper bound (told the image is tampered) | 1,600 | 0.194 | [0.176, 0.211] | +0.164 [+0.146, +0.181] |
| Places sources, unseen editors (1,600) | SIDA-7B, gated by its verdict | 1,600 | 0.043 | [0.033, 0.053] | +0.315 [+0.298, +0.332] |
| ImageNet + Places, unseen editors (3,200) | EviGround (unified, seed 42) | 3,200 | 0.366 | [0.338, 0.388] |  |
| ImageNet + Places, unseen editors (3,200) | DeepLab v3+ (trained on our split) | 3,200 | 0.121 | [0.109, 0.133] | +0.246 [+0.222, +0.265] |
| ImageNet + Places, unseen editors (3,200) | TruFor | 3,196 | 0.218 | [0.198, 0.240] | +0.161 [+0.135, +0.186] |
| ImageNet + Places, unseen editors (3,200) | SIDA-7B, upper bound (told the image is tampered) | 3,200 | 0.189 | [0.170, 0.207] | +0.177 [+0.160, +0.194] |
| ImageNet + Places, unseen editors (3,200) | SIDA-7B, gated by its verdict | 3,200 | 0.041 | [0.034, 0.050] | +0.325 [+0.299, +0.347] |

### Three-class decisions of the unified model (seed 42)

Shares from the confusion counts of the final three-class rule at threshold 0.5 (`results/figures/confusion_values.csv`, sha256 1960e52d013cd8f3cae3d17cd53c425a83d4027b1b0e972f18aedb4f69485a53). P1: the raw files.

| Share | Count | Of | Share |
| :--- | ---: | ---: | ---: |
| P1 generated images called generated (unified model) | 4,859 | 10,000 | 0.4859 |
| P1 generated images called edited (unified model) | 3,026 | 10,000 | 0.3026 |
| P1 real images called edited (unified model) | 464 | 10,000 | 0.0464 |
| SID-Set real images called edited (unified model) | 573 | 2,000 | 0.2865 |
| P1 real-vs-not-real accuracy under the three-class rule (pooled) | 17,367 | 20,000 | 0.8683 |

- Pooled three-class accuracy (P1 real and generated + P2 edited): 0.740.

Inputs (sha256):
- `block_r2_deeplab_p3.json` b13495f8466771b525364c8d3a071c9f8762b139fdd1eab2491b937847de2ed2
- `block_r3_p3.json` a89112f81a5fa6a9bb636f6518667a2caed4f8b05d702a34a04a45f310867b35
- `block_s42_p3.json` ded49986adb5bd2f7c71b912cb0c388f979e12d5ea41af64ca535cbeb6381a01
- `block_t1c_trufor_p3.json` f6ec70a0b33a2a6c9d8729748714f1c689fe413f43fa0f61f8b82dd84294c1a6
- `cp4_dev_split.json` 8b39a94d315ec0476ccfc4d61d308b385a0d0b35e63fb6dc20e5e6a3c0ec27ca
- `r2_counts_deeplab_p2.csv` ac719bd41031829e1f6e9ed657ceef3cd0a420cc7890fae3b22bb42f3f4fbd94
- `r2_deeplab_p3.csv` 362c57e242ee3edb542a902e28b58b0ea70352e1caaebf4a6257c269f7631ad2
- `r3_p3_sida_counts.csv` 57a56de86bc796884698129a9f61c0845cdb7e66ba96d1ff2efa97a7b9ec9aec
- `r3_p3_sida_gated_counts.csv` d1dd0d56ecf589659278ca86d1cd5be8973906f0de3a80d24077f2157ea94c0f
- `rescore_counts_s42_p2.csv` 7b4df4e9071843e8346d98698fed76a3c2e9852ae1b32334894b650c824cb2ab
- `rescore_counts_s42_p3.csv` 2831c1ffe131b0799493ef16490aacb32f37db8b4e8cc3e1bd74d25ea2f4d073
- `t1c_p3_trufor.csv` 5ff81f4193fbf954553c13b3a96b9e0b944d8c329b9b8ba76c376d138a50e7b4
