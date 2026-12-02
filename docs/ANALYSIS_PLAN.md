# EviGround statistical analysis plan

**Frozen 2 Dec 2026**, before the code that implements this plan (`reporting/`) exists and before
any Phase C test-set result on the reporting hardware (the T4 gate attempt of 1 Dec failed and is not used for results). Approved by
Dhanush (final plan of 2 Dec 2026). Changes after this date are made only as **dated amendments**
at the end of this file, never by editing the sections above them. Section 6 is the exception: it is
**proposed, pending approval** and is not frozen.

The code that implements this plan lives in the top-level package `reporting/` (outside the Phase C
code hash, `phasec.CODE_PATHS`), with notebooks 20, 21, 22 (packets), 22b (analysis) and 25.

## 1. Seeds and the two kinds of uncertainty
- Unified model, final configuration, on P1, P2 and P3: seeds 42, 123 and 2026. Seed 42 only for the
  detection model, the CLIP probes (trained once), P3b, P4, P5 and CC.
- **Across seeds:** mean ± sample standard deviation (n − 1). It measures training variance.
- **Within one seed:** a bootstrap 95% confidence interval over test images. It measures image
  sampling.
- The seeds share the same test images, so the two are reported side by side and never merged.

## 2. Confidence intervals
- **Bootstrap:** 10,000 resamples, fixed seed 42, percentile intervals.
- **Resampling unit:**
  - P1, P2, P4 and P5: the image. P1 is stratified by generator × label, and each resample's
    accuracy is the mean over generators (the CP4 definition).
  - P3 (BR-Gen): the source image (`brgen.source_id`), because the five methods share each source's
    images and masks.
- **Pixel metrics** (IoU, F1): resample images, then recompute pooled values from the summed
  TP/FP/FN of the resampled images. Pixels are never resampled.

## 3. Hypothesis tests
- **McNemar, exact, two-sided**, on the discordant pairs: same images, same threshold (0.5).
  - Only against systems with per-image predictions: the CLIP probe and our own variants.
  - Published baselines are quoted with their source and never tested.
- **Ablations:** a paired bootstrap of the difference (control − variant), same images, same
  resampling unit as section 2.
- **Multiplicity:** Holm correction within one family, one family per table. Raw and adjusted p are
  both reported.
- **Threshold:** 0.5 stays the reported operating point everywhere.

## 4. Diagnostics (allowed, always labelled as diagnostics)
- Reliability diagram and expected calibration error (15 equal-width bins).
- Threshold sensitivity curves (0.5 remains the reported number).
- Per-generator tables.
- A failure taxonomy from 30–50 wrong images, drawn by a seeded rule.

## 5. Input registry (tables, figures, RESULTS)
- Every reported number is read from a result file listed in an **explicit input registry**. No
  directory is globbed; `runs/phase_c/` in particular is never globbed. No number is typed by hand.
- A missing or mismatched input is written `\PENDING{file}`, never left blank, 0 or an old value.
- **Main-table Phase C blocks must share one code hash and one GPU label.** A mix is refused.
  - The T4 gate files of 1 Dec appear only in a table labelled "T4 gate attempt (not used for
    results)".
  - T4 and L4 numbers are never mixed in one comparison.
- Every row carries `split` (dev / test), `version` (raw / harmonized) and `hardware`.
- `docs/RESULTS.md` lists, for each output, its source file, row and the file's SHA-256, plus a
  claims–evidence matrix for contributions C1–C4:
  - the experiment;
  - the value with its CI;
  - the pre-registered criterion;
  - PASS / FAIL / PENDING.

## 6. Human study — PROPOSED, pending the research lead's approval and the KL University ethics question (not frozen)
- **Images:** 50 P6_mllm images, including at least 15 where the detector's verdict is wrong; the
  rest drawn seeded from the correct-verdict images. The uid list is frozen by SHA-256 before any
  packet is written.
- **Systems:** 4, each producing one report per image: grounded final, no-verifier first pass,
  template, image baseline. That is 200 reports, the same images for every system.
- **Raters:** 3 independent raters, each rating all 200 reports plus 5 unscored calibration items.
  - The author is not a rater.
  - The system is hidden from raters, and each rater sees the items in their own seeded random order.
  - The answer key is kept apart from the packets.
- **Rubric:** correctness, usefulness and clarity, each scored 1–5.
- **Analysis:**
  - Fleiss' kappa per criterion (≥ 0.40 is read as moderate agreement) and percent agreement;
  - Krippendorff's alpha (ordinal) as a sensitivity check;
  - per-system mean with a bootstrap CI (resampling unit: the image);
  - paired comparison by image (Wilcoxon signed-rank, Holm within the criterion).
- **Before any packet is generated:** the lead approves this design, and the need for ethics
  clearance at KL University is settled. Approval is then recorded as a dated amendment, which
  freezes this section.

## 7. Software
- `scipy` (already a project dependency; `explain/cp5.py` uses its Wilcoxon test for CP5), plus
  `statsmodels` and `krippendorff` pinned in `reporting/requirements.txt`. These are
  installed only by the reporting notebooks and CI; nothing notebooks 17–19 install changes.
- Tests check the implementation against these libraries and analytic results.

## Amendments
(none)
