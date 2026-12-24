# P7: six example reports (Claims-Edit rebuild, notebook 34)

**Rule, fixed before any report was read** (`reporting/p7examples.py`, committed in `2126f9b`):
three real photos and three edited copies; within each class the images are ordered by SHA-256
of `"p7_examples|42|" + uid` and the first three are taken. No report was chosen by its content.

**Source:** `runs/cp8_v2/p7_grounded_reports_seed42.jsonl`, SHA-256 `0d6137db7d58…`, equal to the
hash in `p7_reports_seed42.json`. True class, detector class and pixel IoU are from
`p7_records_seed42.csv` (notebook 33). Text only; no image is printed.

**The draw covers every outcome cell:** edited -> locally_edited 2, edited -> real 1, real -> locally_edited 1, real -> real 2.

**How to read the probabilities.** The image-level values come from the tiles (`aggregate_tiles`):
P(real) and P(generated) are tile means, and P(edited) is the tile **maximum**, so they need not
sum to 1. The class is "edited" when P(edited) ≥ 0.5 (`decide`), otherwise the larger of real and
generated. So example 5 is "edited" although its P(real) is higher.

Each report is the **final** report (after the verifier), quoted verbatim. *Global* and *attribution*
claims are not checkable against ground truth (HR-GT counts verdicts and edited-region claims only).

## Example 1: `coco/train2017/000000276620.jpg`

- **True class:** real; object class in the pair: couch
- **Detector:** real; probabilities {'real': 0.9592613577842712, 'generated': 0.01508588157594204, 'edited': 0.04151159152388573}
- **Report verdict:** real (confidence 0.959); outcome cell **real -> real**
- **Verifier:** 0 retries; 0 rejections; 0 claims dropped; verdict replaced: False; confidence replaced: False

| # | Type | Evidence | Claim |
|---|---|---|---|
| 1 | global | G2 | The image shows a low frequency anomaly, indicating it is not frequently encountered, which supports the real verdict. |
| 2 | global | G3 | The image noise anomaly is relatively high, suggesting it might have been captured in a noisy environment, which is consistent with a real image. |
| 3 | attribution | PRED | The model's evidence concentrates on the real category, with a confidence of 0.959, indicating that the image is most likely real. |

*Limitations stated:* The evidence does not provide information about any edited or manipulated regions, limiting the analysis to global characteristics of the image.

## Example 2: `coco/train2017/000000251242.jpg`

- **True class:** real; object class in the pair: dining table
- **Detector:** real; probabilities {'real': 0.9636502265930176, 'generated': 0.01417271327227354, 'edited': 0.032707978039979935}
- **Report verdict:** real (confidence 0.964); outcome cell **real -> real**
- **Verifier:** 0 retries; 0 rejections; 0 claims dropped; verdict replaced: False; confidence replaced: False

| # | Type | Evidence | Claim |
|---|---|---|---|
| 1 | global | G2, G3 | The image shows a low frequency anomaly, indicating it is not frequently encountered, and a moderate noise anomaly, suggesting some artificial elements but not a fully generated image. |
| 2 | attribution | PRED | The model's evidence concentrates on the real image category, indicating that the image is authentic and not locally edited. |

*Limitations stated:* The evidence suggests the image is real, but the low frequency anomaly and noise anomaly indicate some artificial elements that could be due to editing or processing.

## Example 3: `coco/train2017/000000428241.jpg`

- **True class:** real; object class in the pair: chair
- **Detector:** edited; probabilities {'real': 0.5714150667190552, 'generated': 0.02917308360338211, 'edited': 0.8568627834320068}
- **Report verdict:** locally_edited (confidence 0.857); outcome cell **real -> locally_edited**
- **Verifier:** 0 retries; 0 rejections; 0 claims dropped; verdict replaced: False; confidence replaced: False

| # | Type | Evidence | Claim |
|---|---|---|---|
| 1 | global | G1, G3 | The image shows a branch reliance and a minor image noise anomaly, indicating natural elements but with some artificial intervention. |
| 2 | attribution | E2 | The model's evidence concentrates in the edited region E2, suggesting localized manipulation. |
| 3 | edited_region | E2 | Region E2 has a high frequency anomaly and a significant noise anomaly, indicating it was edited. |
| 4 | limitation |  | The fully generated content is minimal, and the locally edited content is extensive, suggesting the image has been significantly altered. |

*Limitations stated:* The prediction is based on the model's output and may not capture all forms of manipulation, especially if the editing is subtle.

## Example 4: `claims_edit/000000519784_edited.png`

- **True class:** edited; edit: dents on a car
- **Detector:** edited; probabilities {'real': 0.7867802381515503, 'generated': 0.016448499634861946, 'edited': 0.9783114790916443}; pixel IoU 0.841
- **Report verdict:** locally_edited (confidence 0.978); outcome cell **edited -> locally_edited**
- **Verifier:** 0 retries; 0 rejections; 0 claims dropped; verdict replaced: False; confidence replaced: False

| # | Type | Evidence | Claim |
|---|---|---|---|
| 1 | global | G2, G3 | The image shows a low frequency anomaly (G2) and high noise anomaly (G3), indicating potential issues with the image itself. |
| 2 | attribution | E1 | The model's evidence concentrates in a small region (E1) where the noise anomaly is particularly high. |
| 3 | limitation |  | The global evidence suggests the image has inherent issues, but the local evidence indicates the image was likely edited in a specific area. |

*Limitations stated:* The global evidence points to the image having inherent anomalies, but the local evidence suggests the image was edited in a specific area, which limits the overall assessment.

## Example 5: `claims_edit/000000161877_edited.png`

- **True class:** edited; edit: stains on a couch
- **Detector:** edited; probabilities {'real': 0.8435878157615662, 'generated': 0.01701197400689125, 'edited': 0.6983221173286438}; pixel IoU 0.097
- **Report verdict:** locally_edited (confidence 0.698); outcome cell **edited -> locally_edited**
- **Verifier:** 1 retries; 1 rejections; 0 claims dropped; verdict replaced: False; confidence replaced: False

| # | Type | Evidence | Claim |
|---|---|---|---|
| 1 | global | G2, G3 | The image shows a low frequency anomaly (G2) and moderate noise anomaly (G3), indicating some irregularities but not significant enough to suggest manipulation. |
| 2 | edited_region | E1 | Region E1, covering 90% of the image, shows a high noise anomaly (0.36) and a moderate frequency anomaly (0.09), suggesting localized editing. |
| 3 | attribution | E1 | The model's evidence concentrates in the top-left corner of the image, indicating that the editing is localized to this area. |

*Limitations stated:* The analysis is limited to the evidence provided and does not account for potential global manipulations that may not be captured by local analysis.

## Example 6: `claims_edit/000000528555_edited.png`

- **True class:** edited; edit: cracks on a chair
- **Detector:** real; probabilities {'real': 0.8800814151763916, 'generated': 0.025430861860513687, 'edited': 0.46410757303237915}; pixel IoU 0.000
- **Report verdict:** real (confidence 0.88); outcome cell **edited -> real**
- **Verifier:** 0 retries; 0 rejections; 0 claims dropped; verdict replaced: False; confidence replaced: False

| # | Type | Evidence | Claim |
|---|---|---|---|
| 1 | verdict | PRED | The overall confidence in the image being real is high, with a confidence score of 0.88. |
| 2 | global | G1, G2, G3 | Global evidence includes a branch reliance score of 0.668, an image frequency anomaly score of 0.006, and an image noise anomaly score of 0.054. |

*Limitations stated:* The evidence suggests that the image is real, but the locally edited score of 0.464 indicates some areas may have been altered, though not necessarily by manipulation.

## What the six show (descriptive; six reports, no rate is inferred)

- **The verdict follows the detector in all six.** The two detector errors are restated as the
  evidence gives them:
  - example 3, a real photo called edited;
  - example 6, a cracked chair called real.
  This is the limit already measured on P6 and P7.
- **A wrong region claim reaches the final report when the detector is wrong.** Example 3's
  edited-region claim on E2 is consistent with the evidence, so the verifier keeps it. It is wrong
  against the truth, and HR-GT counts it as wrong.
- **Region claims inherit the mask's errors.** Example 5's edited region E1 covers 90% of the image
  for a stain edit; its pixel IoU is 0.097. The report says "localized editing" next to "90% of the
  image".
- **Interpretation is not checked.** Example 1 cites G2 (`image_freq_anomaly`, the mean of the
  spectral map) and reads "low frequency anomaly" as "not frequently encountered".
  - The verifier checks that cited IDs exist and that numbers, verdict and confidence agree. It
    does not check what a claim says the evidence means.
  - Global claims are also outside HR-GT.
  - State this as a limitation in v2.
- **The verifier did work once in the six.** Example 5's first answer used a claim type
  (`prediction`) outside the schema; the verifier rejected it and the retry passed.
