### SID-Set (P3b)

SID-Set validation split (6,000 images; tampered pixels on the 1,874 unflagged tampered masks). Ours and TruFor paired on the same images (descriptive); SIDA-7B is not paired with ours, so its values are never bolded against ours. SID-Set is SIDA's training distribution. Our row is the post-freeze rerun (notebook 17d, 4 Dec 2026): the main run's P3b failed on a code defect (a 1024×1018 SID-Set mask against its 1024×1024 image; the pre-registered SID-Set mask rule was not applied), and the fixed path was rerun as a labelled rerun (docs/CHECKPOINTS.md, Phase C, 3–4 Dec; ANALYSIS_PLAN, 9 Dec 2026). It is in the v1.0-results tag. TruFor has no fully generated class: its image score maps to tampered (score ≥ 0.5) or real, so every fully generated image is an error in its three-class accuracy and macro F1. Published numbers use SID-Set's own test split and protocol: shown for reference, never compared.

| Model | Three-class · Accuracy | Three-class · 95% CI | Three-class · Macro F1 | Three-class · 95% CI | Tampered pixels · IoU | Tampered pixels · 95% CI |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: |
| *Same images (validation split)* | | | | | | |
| EviGround (unified, seed 42; post-freeze rerun) | 0.660 | [0.648, 0.672] | 0.670 | [0.658, 0.682] | 0.267 |  |
| TruFor | 0.403 | [0.390, 0.415] | 0.308 | [0.299, 0.318] | 0.159 | [0.147, 0.170] |
| SIDA-7B† (main reading: gated) | 0.965 | [0.960, 0.970] | 0.965 | [0.960, 0.970] | 0.504 |  |
| SIDA-7B†, upper bound (told the image is tampered) |  |  |  |  | 0.521 |  |
| *Published: own split and protocol (not compared)* | | | | | | |
| SIDA-7B (arXiv:2412.04292v3) | 0.935 |  | 0.935 |  | 0.438 |  |
| EviDet (arXiv:2611.41218) | 0.994 |  |  |  | 0.642 |  |

- Our accuracy and macro F1 CIs, and SIDA-7B's: the same bootstrap on CPU from the per-image files (tools/extra_cis.py). Tampered-pixel IoU of ours and SIDA-7B has no CI: those per-image files store area shares, not pixel counts.
- Published F1 is the paper's overall F1 as printed (SIDA: Table 2).
- †: post hoc (dated ANALYSIS_PLAN amendments); descriptive, CIs only.
