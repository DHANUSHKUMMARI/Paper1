### SID-Set (P3b)

SID-Set validation split (6,000 images; tampered pixels on the 1,874 unflagged tampered masks). Ours and TruFor paired on the same images (descriptive); SIDA-7B is not paired with ours, so its values are never bolded against ours. SID-Set is SIDA's training distribution. Published numbers use SID-Set's own test split and protocol: shown for reference, never compared.

| Model | Three-class · Accuracy | Three-class · 95% CI | Three-class · Macro F1 | Tampered pixels · IoU | Tampered pixels · 95% CI |
| :--- | ---: | :---: | ---: | ---: | :---: |
| *Same images (validation split)* | | | | | |
| EviGround (unified, seed 42; post-freeze rerun) | 0.660 |  | 0.670 | 0.267 |  |
| TruFor | 0.403 | [0.390, 0.415] | 0.308 | 0.159 | [0.147, 0.170] |
| SIDA-7B† (main reading: gated) | 0.965 |  | 0.965 | 0.504 |  |
| SIDA-7B†, upper bound (told the image is tampered) |  |  |  | 0.521 |  |
| *Published: own split and protocol (not compared)* | | | | | |
| SIDA-7B (arXiv:2412.04292v3) | 0.935 |  | 0.935 | 0.438 |  |
| EviDet (arXiv:2611.41218) | 0.994 |  |  | 0.642 |  |

- Our P3b values are point values: the post-freeze rerun records no CI.
- Published F1 is the paper's overall F1 as printed (SIDA: Table 2).
- †: post hoc (dated ANALYSIS_PLAN amendments); descriptive, CIs only.
