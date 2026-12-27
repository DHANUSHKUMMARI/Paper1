# Response to the v4 manuscript review of 27 Dec 2026

Each item is marked **done**, **partly done** or **not done**, with the new wording or the change.
No GPU run was needed: the A0 check found no error in our labels or training.

## A. Must fix

**A0: done.**
- **CPU check.** The DiffSeg30k code is not released: alphaXiv lists none, and the Hugging Face
  dataset has only the card and two zip files. The paper's own text settles the label
  ("Annotations", p. 4): "for AI-generated base images, unedited pixels retain their AI-generated
  labels". Our notebook-03 measurement agrees: AI-base masks contain no 0 pixel.
- **Our labels and training are not wrong.** They follow our rule of 14 Nov 2026: edited pixels
  only, with an AI base read as background.
- **Quantified from the saved per-image counts** (`tools/review_checks.py`; every point value
  checked against its run record):
  - AI bases hold 0.690 of the P2 pixels.
  - Under the paper's label, our model scores 0.485 and our DeepLab v3+ 0.288.
  - With our measured real-base counts and every AI-base pixel marked, as that label asks, they
    score 0.963 and 0.971, at or above the published 0.927.
- **New wording (Sec. 5.2):** "The DiffSeg30k paper reports a binary mIoU of 0.927 for DeepLab v3+
  and 0.951 for SegFormer-B2 with the same two editors held out … The two sets of numbers measure
  different targets … The published numbers are therefore quoted with their source and not
  compared with ours."
- Table 7 gains a "Published: DiffSeg30k paper, Glide + Kolors held out; own split and label"
  block. The rescoring is Supplementary Table S6. The real-base comparison is stated too: 0.816
  for our DeepLab v3+ on held-out editors, against the paper's 0.911 with all editors seen.

**A1: done.** New wording: "DeepLab v3+ falls from 0.497 on held-out editors of its training
dataset to 0.174 on BR-Gen".

**A2: done.**
- **New wording:** "the semantic-only model already reaches 0.366 on the unseen BR-Gen editors,
  against 0.134 for DeepLab v3+, and the trace branch adds +0.031 there, against +0.069 on P2.
  Most of the transfer therefore comes with the CLIP semantic branch".
- **Deleted:** "Fusing … helps localization most where the data are new" and "consistent with a
  localizer that reads residual traces …".
- The RQ1 answer and the Discussion are rewritten to match.

**A3: done.**
- **One description everywhere:** "linear probe on frozen CLIP ViT-L/14 features without LoRA,
  trained on each model's data". It is confirmed in code: `SemanticBranch.probe_features` runs
  with the adapters off.
- Table 6's row labels and caption are regenerated (`reporting/pubtables.py`).

**A4: done.**
- **Abstract:** "Detection matches a linear probe on frozen CLIP features for one model and trails
  it for the other."
- **Sec. 5.1:** "The detection-protocol model is significantly worse than its probe, 0.782
  [0.779, 0.786] against 0.813 (Holm p = 2.6 × 10⁻⁴⁴)."

**A5: done.**
- New main-text Table 8 gives P3 by source, with cluster-bootstrap CIs and paired differences for
  every localizer, from saved per-image files. TruFor's P3 file was fetched read-only; its hash
  matches its run record.
- **New wording:** "On the 3,200 ImageNet and Places images edited by the four unseen editors …
  our IoU is 0.366 [0.338, 0.388], against 0.121 for DeepLab v3+, 0.218 for TruFor and 0.189 for
  SIDA-7B's upper bound … On the COCO sources our IoU is higher, 0.463 [0.448, 0.479], so the
  all-source BR-Gen numbers may be optimistic for our model".
- Sec. 4.5 now states what was checked: the pHash screen covered P1, P2, P3b and P7; P3 was
  screened by source id (168 ImageNet sources left out); Chameleon (P4) was not screened.

**A6: done.**
- Moved to Sec. 5.1: three-class accuracy 0.740; 48.6% of generated images labelled generated and
  30.3% called edited; 4.6% of real P1 images and 573 of the 2,000 real SID-Set images called
  edited. The shares come from the committed confusion counts.
- Sec. 4.3: "P2 and P3 contain no unedited images, so their IoU does not measure false alarms on
  real images".

**A7: done.** New wording: "the like-for-like detection-protocol model reaches 0.679 [0.667,
0.692] against 0.616 for NPR and 0.569 for AIDE; the unified model reaches 0.720 [0.708, 0.733],
but it was trained on more data than NPR and AIDE".

**A8: done.**
- A Holm p with no draw crossing 0 is now shown as "< 1.0e-3", in `pubtables.py` (Tables S7 and
  S8) and `msfigures.py`. The bound is `stats.share_p_holm_floor`: 5 × 2/B. Captions and tests
  are updated. No verdict changes.
- **Not regenerated:** notebook 29's ablation figure, which is not in the paper, still carries the
  old label until notebook 29 is rerun.

**A9: done.**
- So-Fake-R1 is now listed among the systems that target local edits ("boxes of tampered
  regions, scored as masks").
- FakeScope is no longer said to localize: "FakeScope, FakeVLM, AIGI-Holmes and FakeXplain explain
  fully generated images".
- ManipShield and FakeScope get rows in Table 1, from the papers read on 27 Dec 2026 and added to
  `docs/LITERATURE_NOTES.md`.

## B. Should fix

**B1: done.** At Eq. 7: "The image-level scores are therefore the maximum over tiles for the
edited class and the mean over tiles for the other two. They are scores, not a probability
distribution, and need not sum to one: in the record of Fig. 4 they are 0.174, 0.019 and 0.971,
which sum to 1.164." Fig. 4's caption says the same.

**B2: done.** New paragraph after Fig. 4 describes three passed claims:
- the "not significant enough to suggest manipulation" claim under an edited verdict;
- frequency anomalies of 0.02 and 0.07 both called "moderate";
- a noise anomaly of 0.68 called "high" while the uncited E4 has 2.24.

The paragraph ends: "nothing in the procedure compares the meaning of a claim with the image or
with the rest of the record." The caption adds "wording is not checked".

**B3: done.** Abstract: "Every kept claim cites a recorded item and matches its numbers; its
wording is not checked."

**B4: done.**
- Sec. 5.1 explains that the confusion counts use the three-class rule on the raw P1 files, so the
  pooled real-versus-not-real accuracy there, 0.868, differs from the 0.888 that thresholds
  1 − p_real per image and averages over generators.
- Fig. S1 and Table S1 now say "P1: the raw files".

**B5: done.** Table 5 defines both measures: GPU hours count only the training-step loop, with
per-epoch validation and checkpointing excluded (`Trainer._add_time`); 178.21 and 84.95 min are
the wall clock of the whole training call.

**B6: done.** The error table's rows All (1,948), All (6,000) and Unseen editors now read the same
`r2_deeplab` record as Table 7 and Fig. 8 (P2 +0.026 [+0.007, +0.045]; P3 +0.215 [+0.199, +0.229]).

**B7: done.** The Baselines paragraph gives the full DeepLab v3+ recipe from the analysis plan:
ResNet-50 with ImageNet weights, 512 × 512 crops with flips, BCE, SGD 0.01 / 0.9 / 5 × 10⁻⁴ with
poly decay, batch 8, 20,000 iterations, the last iteration as the model, and 512 × 512 sliding
windows with stride 384.

**B8: done.** New wording: "AIDE beats our model at blur s.d. 1 (0.811 against 0.736) and at
resize ×0.75 (0.785 against 0.778), where NPR ties with it (0.778)". RQ2's answer now covers the
baselines too.

**B9: done.** "The image-seeing reference is a general-purpose MLLM used zero-shot, not a forensic
one … its verdict accuracy is 0.313 against 0.819 … it makes 115 checkable region claims against
405". The RQ3 answer is restricted to "a general zero-shot MLLM shown the image" and adds
"Whether the same holds against a forensic MLLM is untested."

**B10: done.** "show no sign of overfitting".

**B11: done.** Sec. 2.2 names BR-Gen's three diffusion-based (BrushNet, PowerPaint, SDXL) and two
GAN-based (LaMa, MAT) methods. Sec. 5.2: "our model localizes the GAN-based MAT edits best
(0.665)".

**B12: partly done.**
- The cost text and Table 14's caption state the batch and precision difference, and speed and
  memory are no longer compared.
- The figure with the speed panel is removed from the paper (C4).
- **Not done:** the language model's time per report was never logged, so the paper says so.

## C. Presentation

**C1: done for the main text and its tables.**
- **Removed:** notebook numbers, docs/tools paths, file hashes, CP4/CP5/CP6, G1/G2, R1/R2/R3, T3,
  "Phase C" and the CU figures.
- **Equation codes:** E1–E16 now appear only in comments.
- **Generated tables:** main-text tables use reader-facing captions and header terms
  (`reporting/papertext.py`, LaTeX only). The Markdown and HTML keep the audit text.
- **Supplement:** the tables keep their audit captions, with a glossary at the top.
- **Removed tables:** Table 26 (SIDA-7B cost) is gone, and Table 28 is reduced to the compute line
  of Table 5.
- **Test:** a new test fails if any internal label appears in the main text or its tables.

**C2: done.**
- `\sisetup{input-decimal-markers={.}, input-ignore={,}, group-separator={,}}`: a comma is never
  read as a decimal marker, so 1,948 prints as 1,948.
- Table 18's overlap came from the same cause.

**C3: partly done.**
- **Class:** the official v3.1 class could not be downloaded (Springer's site returned 503; CTAN
  is blocked here). Every public copy on GitHub is the 2019 class; I built with the copy
  redistributed by rstudio/rticles.
- **Problem found:** that class wraps every table in `threeparttable`, which breaks any boxed
  table (adjustbox).
- **Fix:** the manuscript now restores the standard table float, but only if the class defines
  `\tableorg`; it does nothing otherwise.
- **Result:** with that class the main text builds with 0 errors in 42 pages, and the supplement
  in 13. Main-text tables print at 78–100% of their natural size, the supplement's at 69–100%.
- **Table changes:** `\scriptsize`, 3 pt column gaps, two-line headers, narrower label columns,
  and a restructured Table 8.
- **Still to do:** build once on Overleaf with the current class and check the tables.

**C4: done.**
- Tables 14–25 and 27, and the confusion figure, moved to the supplement (Tables S1–S14, Fig. S1).
- Figs. 14 and 15 are removed because they repeated tables.
- The main text is 42 pages with the 2019 class (it was 50 with the stand-in class); the
  supplement is separate.

**C5: done.** The "What and why. / How." labels and the "Table X reports … Table X shows …"
pattern are cut; findings are stated with the table or figure in brackets.

**C6: done.** "clearly" is removed; the abstract says "with all systems run on the same images".

**C7: done.** The former C4 is merged into C3: "… and apply it with TruFor, a DeepLab v3+ trained
on our split, NPR, AIDE and SIDA-7B on the same images …".

**C8: not done (authors' decision).** Every [PENDING] item remains: funding, competing interests,
ethics, data and code availability, CRediT roles and the AI-use disclosure.

**C9: done.** All 67 references were looked up on 27 Dec 2026, with the evidence per entry in
`paper/v4/REFERENCES_CHECK.md`.
- 66 were verified by the reference checker (DOI, arXiv id or title).
- Holm (1979), which has no DOI, was found by title in OpenAlex (W2121044470).
