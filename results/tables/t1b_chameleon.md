### Detection on P4 (Chameleon, 5,000 images)

Accuracy at threshold 0.5 on Chameleon (never used in training), with 95% image bootstrap CIs (10,000 resamples, seed 42). NPR and AIDE: released GenImage SD v1.4 weights on the same images. Δ: ours − baseline, paired on the same images; descriptive (no tests). The detection protocol is like-for-like with the baselines (trained on GenImage SD v1.4). Our two models ran on the same images but are not compared: there is no pre-registered test between them, so neither is bolded over the other.

| Model | Accuracy | 95% CI | Δ unified − row [95% CI] | Δ detection − row [95% CI] |
| :--- | ---: | :---: | :---: | :---: |
| EviGround (unified, seed 42) | 0.720 | [0.708, 0.733] |  |  |
| EviGround (detection protocol) | 0.679 | [0.667, 0.692] |  |  |
| NPR (released weights) | 0.616 | [0.603, 0.629] | +0.105 [+0.087, +0.122] | +0.064 [+0.045, +0.083] |
| AIDE (released weights) | 0.569 | [0.555, 0.583] | +0.151 [+0.130, +0.172] | +0.110 [+0.092, +0.128] |
