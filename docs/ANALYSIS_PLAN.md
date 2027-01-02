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

**Not run (16 Dec 2026, time and ethics; see the amendment of that date).** The proposal below is kept as written.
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

### 4 Dec 2026 — EviGround v2 pre-registration (written before any v2 code or run)

- **Status: deferred, not scheduled** (Dhanush, 4 Dec 2026). It is not in the compute plan and has no cap. The
  rules below stay fixed; running v2 needs a later dated amendment and a separately approved cap.
- **Label:** "EviGround v2", a post-hoc variant. It is never the headline: every headline table, claim and the
  claims–evidence matrix stay on v1 (the final configuration of 18 Nov).
- **What changes, fixed now; nothing else changes:**
  1. *Data:* the GenImage SD v1.4 training pool is the full training set (about 162,000 real + 162,000
     generated) instead of the 40,000 + 40,000 subset, for both models. The CP1 rules apply (hashing,
     near-duplicates of test images at pHash ≤ 6 left out, the same validation share).
  2. *One localization change, unified model only:* the context-crop share on edited draws with an
     AI-generated base goes from 1/3 to **2/3** (`data.context_crop_share = 0.6667`), with the same acceptance
     rule (edited share exactly 0, relabelled generated, or 1–90%). Reason, from the record: at 1/3 it cut
     over-marking on AI bases from 0.3589 to 0.2628 of pixels (validation, notebook 08), and over-marking on
     AI bases is the stated localization limit. Before training, the sampler shortcut check (notebook 10)
     must show no material change under its existing thresholds; otherwise stop.
- **Primary metric:** over-marking (`fp_share_of_pixels`, pooled) on the AI-base images of the frozen CP4 P2
  dev hold-out (229 of the 486 images; dev SHA-256 `1e0792a8f474…`). The saved v1 gate file reports P2 dev
  only for all images (0.1339) and real bases (0.0347). So the v1 value on AI bases is computed by the same
  evaluation code, in the same session, from the v1 checkpoint, and both values are reported.
- **Secondary, reported:**
  - P2 dev: edited IoU (v1 0.5101), misses (v1 0.3148), real-base IoU (v1 0.7471);
  - validation diagnosis (v1: AI-base over-marking 0.2628, misses 0.2276, edited IoU 0.4335, real images
    called edited 0.1053);
  - detection v2 P1 dev mean accuracy, raw and harmonized (v1 0.7846 and 0.7771).
- **Evaluation set:** the CP4 dev hold-out and validation data only. No test set (the P1 subset, the rest of
  P2, P3, P3b, P4, P5, P6, CP8) is scored with v2 unless a later dated amendment, approved by Dhanush and the
  research lead, allows it.
- **Seed 42 first, no iteration:** one training run per model. No value, rule or threshold above changes
  after any v2 number is seen.
- **Stop condition:** stop after seed 42, and report v2 as a negative or neutral variant, if any one holds:
  - CP3 health S1 or S2 fails;
  - the primary metric is not lower than v1's by at least **0.03** absolute;
  - P2 dev edited IoU is lower than v1's by more than **0.02**;
  - P2 dev misses are higher than v1's by more than **0.05**;
  - real validation images called edited rise by more than **0.02**.
  Otherwise seeds 123 and 2026 of v2 may be proposed, under a separately approved cap.
- **Compute:** not scheduled. `docs/COMPUTE_PLAN.md` gives an estimate (21.1 CU, including the v1 recompute on
  the 229 AI-base images) for reference only.

### 7 Dec 2026 — added diagnostics and reporting tables (no rule, gate or threshold changes)

- **Risk-coverage (diagnostic, section 4):** P1 test selective accuracy vs coverage for each model head and
  version and for its CLIP probe on the same images. Images are ranked by confidence max(p, 1 − p), most
  confident first (ties keep their input order); at coverage c the ceil(c · n) most confident images are kept
  and scored at the 0.5 threshold; coverages 0.1 to 1.0 in steps of 0.1; AURC is the mean selective risk over
  every k = 1..n. Pooled over images (the frozen P1 subset is balanced per generator and label). Always
  labelled as a diagnostic; the reported operating point stays full coverage at threshold 0.5, and no test or
  CI is attached.
- **Reporting only (section 5), no new statistics:** a verifier table (first pass vs final reports on the
  same images: HR-GT for all, verdict and region claims, verdict accuracy; first-pass rejections per rule and
  per rule and region kind, read from the notebook 18 log); an efficiency table (parameters, FLOPs per
  256 × 256 tile counted on the CPU from the configuration, and throughput and peak GPU memory from the Phase
  C `timings` block; run baselines from their Tranche 1 timings); and a CSV of the exact plotted rows beside
  every figure.

### 7 Dec 2026 — P2 / P3 per-image counts by a labelled rescore (notebook 17e); written before any run

No rule, gate, threshold, resampling unit or reported point estimate changes. This only states how the
per-image TP / FP / FN that section 2 needs for the pooled P2 / P3 CIs are obtained, since the Phase C main
run (notebook 17, src tree `4030c72…` = commit `13b239c`) saved only pooled values.

- **What runs:** the three unified checkpoints (seeds 42, 123, 2026) on the same verified P2 and P3 BR-Gen
  tars, L4 bf16, with the main run's scoring path: `runner.diagnosis_pass` (P2) and `phasec.score` (P3), the
  unified model alone (no probe), order-preserving prefetch (6 workers, depth 64), 32 tiles per batch,
  PyTorch's default cuDNN flags (the main run set none). Checkpoint and tar SHA-256 must equal those in the
  main run's blocks. Output: one row of counts per image, in files of its own (`rescore_*`); main-run files
  are only read.
- **Code difference:** `git diff 13b239c` of `src/` before this run touches only `eval/phasec.py` (CSV
  hashing, the P3b mask audit, a mask resize applied only when a mask's size differs from its image) and
  `eval/p6data.py` (a refactor). Tiling, thresholding, `mask_record`, `pooled`, `pixel_summary` and the
  models are unchanged. In the main run every P2 / P3 mask matched its image (a mismatch crashed P3b), so the
  resize branch cannot fire on P2 / P3.
- **Exact reproduction, required for use:** a block's counts are used only if (a) the image ids equal the
  main run's per-image CSV (P2: the same label per image; P3: each image's TP / FP / FN exactly, recovered
  from the CSV's `px_iou`, `px_share` and `px_pred_share` with the image's H × W, and its IoU to 1e-12),
  (b) every pooled ratio the main block saved (edited IoU, pooled F1, pixel accuracy, FP share, FN share)
  matches to 1e-12, and (c) the integer TP / FP / FN / TN recovered from those ratios equal the rescore sums.
  P3 is checked on all images and on the four unseen methods. Notebook 21 recomputes all of it from the CSVs.
  In addition (d), each image's TP + FP + FN + TN must equal its H × W, read from the staged image file (the
  main run's tar, by SHA-256), so that counts scaled by a common factor cannot pass (c); notebook 17e records
  this check per block and notebook 21 keeps the CI PENDING unless it passed.
- **Limit for P2 (stated, Dhanush 7 Dec 2026):** the main run saved no P2 per-image counts (its CSV has the
  image id, base type and labels only), so each P2 image's split of TP / FP / FN cannot be checked against
  the main run. P2 CIs rest on (a) labels per image, (b), (c) and (d); a redistribution between images that
  keeps all of these cannot be ruled out from the saved files. P2 rows are labelled `pooled-checked`, P3
  rows `per-image-checked`, and the P2 matrix criterion says so.
- **Pilot and stop rule:** the block seed 42 / P2 runs first. Only if it reproduces exactly do the other
  five blocks run, in the same session. Otherwise the session stops after the pilot: the differences (dIoU,
  count deltas, number of differing images) are printed and recorded, no other block runs, and no further
  compute is spent on the rescore.
- **Fallback:** a block that does not reproduce keeps its CIs PENDING, and so do all P2 / P3 CIs if the
  pilot fails. No tolerance is relaxed later, and no further rescore is attempted without a new dated
  amendment approved by Dhanush.
- **Compute:** cap 3.0 real CU (2.4 counted at 2.2 CU/h); estimates ≈ 0.8 real CU for the pilot alone and
  ≈ 2.65 real CU for all six blocks (main-run block times, 2.74 CU/h measured).

### 8 Dec 2026 — detection seeds 123 and 2026 (Tranche 1), reporting only; written before any table code

No rule, gate, threshold, resampling unit, test or seed-42 number changes. Tranche 1 (cap 17.6 CU,
approved 8 Dec 2026) trained the detection model on seeds 123 and 2026 (notebook 23, main `8cf5a36`)
and scored them on the frozen P1 subset. This states how they are reported.

- **Section 1:** the detection model now has seeds 42, 123 and 2026 on P1. The CLIP probe is still
  trained once (seed-independent), so it is reported once, from seed 42's block.
- **Per seed (section 2):** P1 mean accuracy with the bootstrap 95% CI, as for seed 42: 10,000
  resamples, seed 42, the image as unit, stratified by generator × label, mean over generators.
- **Across seeds (section 1):** mean ± sample standard deviation (n − 1) of the three block mean
  accuracies, raw and harmonized; never merged with the CIs.
- **No hypothesis test for the new seeds:** no McNemar, so the Holm family of the P1 table and seed
  42's p and Holm-adjusted p are unchanged.
- **Own table (section 5):** `detection_seeds`. Seed 42's block is from the Phase C main run (src
  `4030c72…`, notebook 17), the new seeds' from notebook 23 (src `9dad736…`), so they are never
  mixed into `phase_c_test`. Between the two trees the P1 scoring path (`runner.p1_pass`,
  `cp4.p1_table`, `testsets`, tiling, models) is unchanged; seeds 123 and 2026 were trained on code
  newer than seed 42's (`f2d0e1c`), whose training-path changes are off by default (context-crop
  share 0) or refactors. The table caption says so.
- **Inputs:** a new seed is used only if its block has the main run's hardware label, the same P1 tar
  and CLIP probe hashes as seed 42's detection block, a checkpoint other than seed 42's, a
  `csv_sha256` equal to its CSV's, and a CSV that recomputes the block's P1 table. Otherwise PENDING.
- **Not gated:** the rows are reported only; CP4 stays FAIL as recorded, and the C1 matrix row stays
  seed 42.

### 14 Dec 2026 — Tranche 1 baselines (T1-b NPR and AIDE, T1-c TruFor), reporting only, no gate; written before any table code

No rule, gate, threshold, resampling unit, test or number of ours changes. Tranche 1 ran released
baseline weights on our test sets: NPR and AIDE (notebook 24, T1-b, label "released SD v1.4 weights,
not retrained") on P1 harmonized and P4, and TruFor (notebook 24b, T1-c, label "released weights,
zero-shot") on P2, P3 and P3b. This states how they are reported (Dhanush, 14 Dec 2026).

- **Own tables (section 5):** `baselines` and `adapter_checks`. The blocks come from notebooks 24 and
  24b (other code trees than the Phase C main run), so they are never mixed into `phase_c_test`. Each
  row carries its block's label.
- **Inputs:** blocks are named, never globbed (`block_t1b_{npr,aide}_{fidelity,p1h,p4}.json`,
  `block_t1c_trufor_{p2,p3,p3b}.json`). A block counts only if its per-image CSV has the SHA-256 the
  block records and recomputes the block's headline numbers. Otherwise PENDING, never estimated.
- **Code hash: one per block** (Dhanush, 14 Dec 2026). Each row shows its block's code hash. Notebook
  24's blocks share src `ba53c62…`; notebook 24b's come from two trees, P2 from run 3 (src
  `7738ddd…`) and P3 / P3b from runs 4 and 5 (src `31e00a5…`), and the caption names both. Condition:
  the TruFor scoring path (adapter, preprocessing, pixel metric, threshold) is the same in both trees,
  apart from the run-4 additions (size filter, out-of-memory catch, per-image log, in-block time
  limit); otherwise the P2 rows are PENDING. Checked on 14 Dec 2026 (docs/TESTING.md): `trufor.predictor`,
  `tiled.mask_record`, `wholeimage.diagnosis_pass`, `configs/` and notebook 24b's `p2_block` are
  unchanged; `wholeimage.score` moved its record into `_record` with the same fields. Of the 2,434 P2
  images none exceeds the run-4 pixel limit (5,898,240; the largest has 1,048,576 pixels, from the
  pixel totals of our P2 rescore rows), so the size filter would have skipped no P2 image.
- **Per-baseline CI (section 2 rules):** 10,000 resamples, seed 42, percentile, from the baseline's
  per-image file. P1 harmonized: mean accuracy over generators, the image as unit, stratified by
  generator × label. P4: accuracy, the image. TruFor P2: image-level edited accuracy, the image (its
  pooled IoU and F1 are the block's point values, CI PENDING: see pixel counts). P3: pooled
  edited IoU and F1, the BR-Gen source image. P3b: accuracy and macro F1, the image; tampered-pixel pooled
  IoU and F1, the image.
- **Paired difference, ours − baseline:** on the same images, both systems resampled with the same
  indices (`stats.paired_bootstrap_diff`), same units as above; a 95% CI of the difference.
  - NPR and AIDE on P1 harmonized and P4: our **unified** and our **detection** model, seed 42, in
    separate rows (only seed 42 has P1 harmonized and P4 for both models). Each row names the model's
    training data; the detection rows are marked "like-for-like (trained on GenImage SD v1.4, as the
    baseline weights)".
  - TruFor: our unified model, seed 42. P2 on the full set (2,434 images; image-level edited accuracy
    only); P3 and P3b on the images TruFor scored, with
    **n scored / N** shown (images above TruFor's pixel limit are listed in its blocks, never scored
    another way).
- **Pixel counts:** TruFor's per-image TP / FP / FN for P3 and P3b come from its per-image logs, and
  must recompute the block's pooled IoU. TruFor P2 (run 3) saved no per-image pixel data: its CSV holds
  uid, base type, image label and score only, and run 3 kept no per-image log. So its P2 pixel CI and
  the paired P2 pixel difference are PENDING ("no per-image pixel data saved, run 3"), never recovered
  or estimated. Our P3b counts are recovered as in notebook 24b, and a row using them is reported only
  if they reproduce **every per-image IoU** and the 17d block's **pooled IoU exactly**; otherwise
  PENDING (the rule of 9 Dec 2026). Deferred, run only if requested: a notebook 24b P2 rerun that saves
  per-image counts (about 0.8 CU, a figure from the rate). Baseline block writers are to save per-image
  TP / FP / FN / TN from now on (a later change, with a test).
- **Our P3b rows** are the post-freeze rerun (notebook 17d), as in notebook 24b (Dhanush, 9 Dec 2026).
  Its block may feed the `baselines` table as well as its own; every such row says "post-freeze P3b
  rerun, notebook 17d". No other table may use it (the isolation check in `reporting/tables.py`).
- **No tests:** no McNemar and no Holm for baselines. Paired CIs are descriptive, with no multiplicity
  correction; the caption says so.
- **AUC:** TruFor's pixel AUC (on its subset) and ours (full set) stay in rows labelled "not paired",
  with no CI and no difference.
- **Adapter fidelity checks** (NPR, AIDE; a check, not a result) go in `adapter_checks`, in the RESULTS
  section "Adapter fidelity checks, not results": reference source (NPR: the README at `781ced3`; AIDE:
  ICLR 2025, Table 4, p. 8), generators compared, reference mean, ours, difference, tolerance 5 points,
  pass, sample hash. The `baselines` caption points to it.
- **Efficiency (section 5):** a baseline's throughput is `phasec.throughput` of its block (images
  finished in that session over that session's seconds; "not measured (resumed run)" when the sessions
  cannot be told apart), one row per block. Rows from resumed runs are listed in the caption (TruFor
  P3b). Parameters, FLOPs and peak memory of the baselines were not measured in Tranche 1: PENDING.
- **Not gated:** the rows are reported only; no checkpoint, gate or claim threshold changes.

### 15 Dec 2026 — Tranche 2: ablation 2 (semantic-only), C4 not run, baseline efficiency; written before any Tranche 2 code or run

Approved by Dhanush on 15 Dec 2026 (Tranche 2 cap 11.4 CU; `docs/COMPUTE_PLAN.md`). No rule, gate,
threshold, resampling unit or reported number of the main run changes.

**Naming.** The spec's ablations (RESEARCH_SPEC section 10) keep their numbers. Ablation 5 is the
LLM-variant comparison (grounded LLM vs LLM shown the image vs no verifier vs fixed template). It is
reported from the notebook 18 / 18b outputs with exactly the analysis of section 3 (paired bootstrap,
Holm within its table), with nothing added. Tranche 2 is **ablation 2, semantic-only**. Trace-only
(Tranche 3) needs its own approval and, if run, is a separate Holm family.

**Ablation 2, semantic-only, seed 42, defined exactly** (switch `model.branches: semantic_only`;
config `configs/ablation_semantic_only.yaml` = `base.yaml` + that switch; the default `fused` is the
full model; **the config and the two bullets "Trained" and "Code provenance" are corrected in the
correction of 15 Dec 2026 below**):
- **Removed:** the trace branch (`TraceBranch`, the EfficientNet-B0 on the trace view), the fusion
  (`BiFusion`: the cross blocks and the gate) and the decoder's two trace lateral inputs (`lat8`,
  `lat4`). The trace view is not used.
- **Kept, unchanged:** the views' RGB path, the semantic branch (frozen CLIP ViT-L/14, LoRA on layers
  20–23, projection to d = 512), the class head (class token + attention pooling α), the losses
  (BCE + Dice, L_att at 0.1, label smoothing 0.05) and the threshold 0.5.
- **Wiring:** the class head takes the semantic class token and the semantic patch tokens in place of
  the fused ones (Z = the semantic patch tokens). The mask decoder's top layer takes Z alone (input
  channels d instead of 2d); it is upsampled to the stride-8 and then the stride-4 size of the input
  as in the full model, with `fuse8` and `fuse4` applied to the upsampled map alone (no lateral add).
  There is no gate: evidence G1 (branch reliance) is "not applicable".
- **Trained** (corrected below): the LoRA weights, the projection, the class head and the decoder, from scratch where
  the full model's were; the full model's data, crops, schedule and optimiser (`base.yaml`: unified
  profile, 20 epochs, 24,000 crops per epoch, batch 32, AdamW, lr 1e-4, LoRA lr 5e-5, weight decay
  0.05, 1 warm-up epoch then cosine), seed 42.
- **Code provenance** (corrected below): the full model's seed-42 checkpoint was trained on commit `f2d0e1c` (notebook
  06). The ablation is trained on today's code. Since `f2d0e1c` the full model's forward pass was
  refactored (trace pooling); `tests/test_models.py::test_trace_pooling_refactor_matches_f2d0e1c`
  shows outputs and gradients bit-identical to the `f2d0e1c` forward on CPU at 256, 320 and 512 (the
  latter two take the pooling path), and the training-path changes since then are off by default
  (context-crop share 0) or refactors (amendment of 8 Dec 2026). The default `fused` model must stay
  bit-identical under the new switch (a test in the code PR).

**Scoring.** P1, P2 and P3 with the same blocks and scoring code as the full unified model (notebook
17: `runner.p1_pass` P1 subset, `runner.diagnosis_pass` P2, `phasec.score` P3; tiling, threshold 0.5),
per-image rows and per-image TP / FP / FN / TN saved. Paired with the **full model's seed 42** on the
same images; checkpoint, tar and probe hashes are recorded in the block.

**Family (Holm, 5 comparisons):** full − semantic-only on
1. P1 mean accuracy over generators (raw), the image as unit, stratified by generator × label;
2. P2 pooled edited IoU and 3. P2 pooled F1, all 2,434 images, the image as unit;
4. P3 pooled edited IoU and 5. P3 pooled F1, the unseen methods, the BR-Gen source image as unit.

Each difference has a paired bootstrap 95% percentile CI (10,000 resamples, seed 42; section 2).
Its two-sided p comes from the same resamples: p = min(1, 2 × min(share of resampled differences
≤ 0, share ≥ 0)). Holm runs over the five p. The table shows, side by side for each comparison, the
plain (unadjusted) 95% CI, the raw p and the Holm-adjusted p, all from the same bootstrap
distribution of differences.

**Pre-registered decision rule.** A difference is **"real"** only if all three hold: (a) its plain
(unadjusted) paired 95% bootstrap CI excludes 0, **and** (b) its Holm-adjusted p < 0.05, Holm over
the 5-comparison family above, **and** (c) |difference| > 2 × the full model's 3-seed SD for that
protocol and metric. The CI in (a) and the p in (b) come from the same bootstrap distribution of
paired differences (10,000 resamples, seed 42). Otherwise it is reported as **"no detectable
difference"** (Dhanush, 15 Dec 2026). The SDs (sample SD,
n − 1, seeds 42 / 123 / 2026, from the Phase C blocks), fixed now:

| Protocol, metric | Seeds 42 / 123 / 2026 | SD | 2 × SD |
|---|---|---|---|
| P1 mean accuracy (raw) | Phase C `seeds` table (`phase_c_test.csv`, `9b1b9e15…`) | 0.004699999999999982 | 0.009399999999999964 |
| P2 pooled IoU (all) | 0.5203727047553287 / 0.5213776175841603 / 0.5179634312409493 | 0.0017545710324183134 | 0.0035091420648366268 |
| P2 pooled F1 (all) | 0.684533079458397 / 0.6854019824638553 / 0.6824452033307672 | 0.0015196908676375772 | 0.0030393817352751544 |
| P3 pooled IoU (unseen) | 0.39637805810788507 / 0.3944064952187082 / 0.3706157167961387 | 0.014338679786046618 | 0.028677359572093237 |
| P3 pooled F1 (unseen) | 0.5677231259920881 / 0.5656980178607771 / 0.5408017903989394 | 0.014992673293390116 | 0.02998534658678023 |

P2 and P3 values are `p2.all` and `p3.unseen_methods` of `block_s{42,123,2026}_p{2,3}.json`
(SHA-256 `3ee41c03…`, `5f0ed4ae…`, `8ddd6754…`; `ded49986…`, `b72adb04…`, `829b4d8e…`); the two IoU
SDs equal the Phase C `seeds` table's. The ablation is a single seed, so its own training variance is
not measured; the 2 × SD clause stands in for it and the caption says so.

**Compute rule.** Cap 11.4 CU by balance from 77.93, checked before each block and, inside a block,
by the deadline of notebook 24b (stop before the cap, keep finished work, resume in a later session
within the same cap). A block that has not finished is reported as incomplete and its rows stay
PENDING.

**C4 (P7 metrics on Claims-Edit): not run.** "Not run: generation failed the pre-registered drop rule
(24/150 = 0.16 > 0.10)." Of the 24 drops, 21 come from planning (no instance of the edit categories
with 2–40% area in the photo, CP8 plan `6db4e9d1…`), before any generation; so a retry under the
same rule fails with certainty (21/150 = 0.14 > 0.10), and a passing retry would need another photo
selection. No retry (Dhanush, 15 Dec 2026).

**Baseline efficiency (section 5).** Parameters and FLOPs of NPR, AIDE and TruFor are counted on the
CPU from the architectures at the pinned upstream commits, with no weights, with the counter of our
own model (`torch.utils.flop_counter.FlopCounterMode`, 2 FLOPs per multiply-add; it counts matrix
products and convolutions, not elementwise operations, norms, activations or resampling; anything a
model runs outside its `forward`, such as AIDE's DCT patch selection, is listed as not counted).
- **GFLOPs per image is the primary column, for every model.** Ours: GFLOPs per 256 × 256 tile ×
  the mean number of tiles per image on P1 (stated with the tile count). NPR: at the P1 mean image
  size (it ran on whole images), with 224 × 224 as a reference row. AIDE: one image = 5 views of 256 ×
  256. TruFor: 512 × 512 (its training crop) and 1024 × 1024. Every input size is stated.
- **Per tile** (ours) or per stated input stays as a secondary column.
- **Peak memory** of the baselines: "not measured (needs GPU)".

### 15 Dec 2026 — correction to the Tranche 2 amendment (seed-42 provenance, training config); written before any Tranche 2 code or run

The amendment above named the wrong full-model checkpoint. Approved by Dhanush on 15 Dec 2026, before
any Tranche 2 code or run. The decision rule, the Holm family, the SDs, the scoring, the compute rule
and the cap are unchanged.

- **The full model's seed 42** (the model that Phase C scores and that the ablation is paired with)
  is `runs/eviground_ctx_unified_seed42/best.pt`, SHA-256 `48df4d47ee07…`: the CP4 fix run, notebook
  11, commit `ff36b71`, `data.context_crop_share = 0.3333`, best epoch 15 of 20 (early stop). It is
  **not** the `f2d0e1c` run of notebook 06 (that is the CP3 unified model, which Phase C does not
  use; the detection model, `adb170e3…`, is `f2d0e1c` and is not in this family). Source: notebook
  17's `unified_dir` (`eviground_ctx_unified_seed{seed}`, notebook blob `efece1c…` of the Phase C
  blocks) and the blocks' `_provenance.checkpoints`.
- **Config, corrected:** `configs/ablation_semantic_only.yaml` = `base.yaml` +
  `data.context_crop_share: 0.3333` + `model.branches: semantic_only`. Checked against the run's own
  record: `Paper 1/runs/eviground_ctx_unified_seed42/config.yaml` (SHA-256 `f000df15971f…`) equals,
  byte for byte, today's `load_config('base', …)` with notebook 11's three overrides
  (`model.semantic.cache_dir`, a path; `compute.cu_per_hour`, bookkeeping; `data.context_crop_share
  = 0.3333`). With `model.branches = semantic_only` added, the only line that differs is
  `branches: semantic_only`. Notebook 11 passes nothing else to the trainer (seed 42, profile
  unified, resume).
- **Trained, corrected:** as written above, plus the context-crop sampler at share 0.3333, as the
  full model was trained.
- **Code provenance, corrected:** the ablation is trained on today's code; the full model on
  `ff36b71`. Between `ff36b71` and today's main (`5b8b46d`) nothing on the training path changed
  (`train/`, `config.py`, `configs/`, the views, semantic, trace, fusion and head modules, and the
  datasets, sampler, epoch, transforms, crops and tiles modules are identical), except
  `models/eviground.py`: the trace-pooling refactor (`_trace_tokens`) and two new methods the trainer
  does not call (`branch_tokens`, `logits_from_tokens`), plus the gate mean in `predict_tiled`.
  `pack.py` changed only in shard staging (an optional SHA-256 check while copying). **Relation to
  the `f2d0e1c` test:** from `f2d0e1c` to `ff36b71` the forward gained only the `probe=True` branch
  (CLIP probe, shared trunk); with `probe=False`, as the trainer calls it, `ff36b71`'s forward is the
  same code as `f2d0e1c`'s, line for line. The reference forward in
  `test_trace_pooling_refactor_matches_f2d0e1c` is that code, so the test (outputs and gradients
  bit-identical at 256, 320 and 512) covers `ff36b71`'s forward too.
- **The 3-seed SDs:** all from the unified context-crop runs with share 0.3333. The three run configs
  (`eviground_ctx_unified_seed{42,123,2026}/config.yaml`) are byte-identical (`f000df15971f…`, share
  0.3333; the seed is passed to the trainer separately). The six P2 / P3 blocks list checkpoints
  `48df4d47…` / `bb2cfab6…` / `179dfc69…` (seeds 42 / 123 / 2026), code `4030c72…`, label L4 bf16;
  the P1 SD is the Phase C `seeds` row, `block_s{seed}_p1.json` → `table.unified_s{seed}.raw.mean_acc`
  (`reporting/phase_c_stats.seeds`), from the same Phase C run and checkpoints (TESTING.md, the
  Phase C seed-blocks entry). No SD changes.

### 15 Dec 2026 — ablation 5: the primary metric (clarification); written before any ablation 5 test

Approved by Dhanush on 15 Dec 2026. **Written after the CP6 results** (notebook 18, 25 Nov 2026,
commit `f2fd5b9`; notebook 18b, 27 Nov 2026), whose point values are already reported. It only pins
the metric that notebook 18's header named before notebook 18 ran: "**HR-GT and verdict accuracy**
for every variant; HR-GT is the cross-system comparison" (`notebooks/18_cp6_reports.ipynb`, first
cell, commit `feeaf6b`, 24 Nov 2026). No rule, threshold, exclusion or resampling unit of section 2
or 3 changes, and no ablation 5 test had been run when this was written.

- **Primary metric:** HR-GT (RESEARCH_SPEC section 10: wrong checkable claims / checkable claims; the
  verdict claim and the edited-region claims, as `verifier.hr_gt_counts` scores them).
- **Holm family (3 comparisons):** control = the grounded final report; diff = control − variant:
  1. no verifier (the first pass), on P6;
  2. fixed template (`variants.template_report` with the spec rule, an E region described only if
     `mask_conf` ≥ τ_E), on P6;
  3. LLM shown the image (Qwen2-VL), on P6_mllm (it exists only there).
- **Images:** the 26 flagged SID-Set masks are excluded everywhere (the rule of 24 Nov). Each
  comparison uses every image both systems have after the exclusion; its n is computed from the data
  and stated with the result.
- **Statistics:** paired bootstrap (section 3), 10,000 resamples, seed 42, the image as unit (a
  report is one image; its claims move together). The HR-GT of each resample is the pooled ratio
  Σ wrong / Σ checkable over the resampled images (not a mean of per-image rates); images are kept
  whatever their number of claims. Percentile 95% CI of the diff. Two-sided p from the same draws:
  p = (k + 1) / (B + 1), with B = 10,000 and k = min(B, 2 × min(#draws ≤ 0, #draws ≥ 0)); when no
  draw crosses 0 the table states p < 1 / 10,000. Holm over the three p. The table gives, per
  comparison, the diff, its plain CI, the raw p and the Holm-adjusted p.
- **Sign:** diff = grounded final − variant. Lower HR-GT is better, so a negative diff means the
  grounded reports hallucinate less.
- **Descriptive only (95% CIs, no tests, outside the family):** verdict accuracy; HR-GT of the verdict
  claims and of the region claims; the template as run in Phase D (its bug stated: it broke rule (c)
  with 108 claims in 91 of 1,500 reports); the image baseline with every box scored; and a
  common-subset sensitivity: grounded vs no verifier and vs fixed template on the P6_mllm images.
- **The 2 × SD condition** of the Tranche 2 decision rule does not apply here: there is one
  deterministic LLM run (temperature 0), and the 3-seed SD measures detector variance, not the LLM's.
  Only the CI, the raw p and the Holm p are reported.
- **Limitation (stated with the table):** LLM run-to-run variance is not measured.

### 16 Dec 2026 — scope to submission: ablations, human study, robustness; written before any ablation 2, ablation 4 or baseline P5 result

Decided by Dhanush on 16 Dec 2026 (master plan of that date). No rule, gate, threshold, resampling unit
or reported number of any run changes. Every item below is filed before the results it concerns exist:
notebook 26 (ablation 2) has not run, ablation 4 has no code, and NPR / AIDE were never run under P5.

**Naming.** The spec's ablation numbers (RESEARCH_SPEC section 10) are kept. "Ablation 3" means with vs
without L_att. The trace-only variant, called "Ablation 3 (trace-only)" in the 16 Dec discussion, is
**ablation 2's trace-only arm (Tranche 3)**.

**Spec ablations: what runs.**

| Spec ablation | Decision | Reason |
|---|---|---|
| 1. Without F; without R | **Not run** | Budget: two retrainings (about 22 CU) |
| 2. Semantic only (Tranche 2, notebook 26) | **Run**, as in the 15 Dec amendment and its correction, unchanged (seed 42, cap 11.4 CU, family of 5, the three-part rule) | It is reported as **the trace branch's contribution** (full model minus semantic-only), not as a claim about the semantic branch |
| 2. Trace-only arm (Tranche 3) | **Not run** | Budget; decided before any ablation 2 result. The notebook 20 ablation 2 table shows this arm as "not run" |
| 3. With vs without L_att | **Not run** | Budget: one retraining (about 11 CU) |
| 4. Grad-CAM++ vs α | **Run** (inference only; defined below) | No training needed |
| 5. LLM variants | Reported (notebook 18c; 15 Dec amendment) | |
| 6. With vs without M7 tools | **Not run** | M7 is optional in the spec |

The manuscript states each "not run" with its reason in the limitations. CP9's criterion "each of the 6
ablations compared with the full model by a paired test" is recorded as not met for ablations 1, 3, 6
and the trace-only arm.

**Ablation 4: Grad-CAM++ vs the attention-pooling map α (pre-registration).**
- **Model:** the unified final configuration, seed 42 (the CP5 model).
- **Map:** `explain.gradcam.alpha_map` (α on the token grid), brought to image size and normalised
  exactly as the Grad-CAM++ map is in notebooks 14 / 15.
- **Sets, metrics and thresholds:** those of CP5, unchanged:
  - EPG on the 200 edited validation images (ratio to the mean mask area fraction, one-sided paired
    Wilcoxon, pass at ≥ 1.5× and p < 0.01);
  - the randomization test on the 30 tiles (last-step SSIM < 0.5, Spearman beside it);
  - token deletion on the 300 P6 images against random order (notebook 15's test, with its
    validity check and the SID-Set aspect-ratio rule of 24 Nov).
- **Comparison:** descriptive. α is shown beside the CP5 / notebook 15 values of Grad-CAM++ and the
  decoder, each against the CP5 thresholds. Paired per-image differences with a bootstrap 95% CI
  (10,000 resamples, seed 42, image as unit) are added only where notebooks 14 / 15 saved per-image
  Grad-CAM++ values; Grad-CAM++ is not recomputed. No Holm, no decision rule; CP5's FAIL and the
  decoder as primary map do not change whatever α shows.
- **Compute cap:** 1.0 CU by balance; an estimate is written with the notebook before it runs.
- **Clarification (16 Dec 2026, Dhanush, before notebook 27 ran): token deletion is rerun on the L4.**
  The only per-image Grad-CAM++ values saved are notebook 15's token-deletion AUCs, and notebook 15
  ran on a T4 (fp16); notebook 17b's T4 / L4 parity check failed, so pairing them with α on the L4
  would mix hardware. Notebook 27 therefore reruns token deletion on the L4 (bf16) for the oracle,
  random, decoder, Grad-CAM++ and α orders: the decoder and Grad-CAM++ maps are notebook 14's saved
  L4 maps (not recomputed); the same 300 P6 images, deletion steps, random-order seed and AUC
  definition as notebook 15.
  - These L4 values are used only for ablation 4's paired CIs (α − Grad-CAM++ and α − decoder;
    descriptive, no Holm). CP5's as-run notebook 15 (T4) numbers and its verdict stay the record
    and are not re-judged. RESULTS shows the L4 values in the ablation 4 table with the hardware
    label and a one-line note of the difference from notebook 15.
  - Sanity check: the L4 oracle AUC must be below the L4 random AUC (as in notebook 15); otherwise
    notebook 27 stops.
  - EPG and randomization: notebooks 14 / 15 saved only summaries for the CP5 sets, so α is shown
    beside them, descriptive, with no paired CI.

**CP9 human study: not run** (time and ethics; decided 16 Dec 2026). Section 6 stays unfrozen and
unused. HR-GT measures factual grounding against ground truth, not perceived usefulness or trust; the
manuscript states this as a limitation and makes no claim that explanations are useful to, or trusted
by, people.

**Robustness = P5 as pre-registered.** The P5 results of Phase C stage B (3 Dec 2026; `block_p5_det.json`
and `block_p5_uni.json`) are reported as run: the frozen half-size P5 subset (24 Nov, 4,500 images), the
levels in `eval/perturb.py` (JPEG 95 / 75 / 50; resize 0.5 / 0.75 / 1.5; blur σ 1 / 2 / 3 px; noise
σ 5 / 10 / 20 on 0–255) and the metrics stored in those files, nothing recomputed. Descriptive only
(severity curves; no tests, no Holm). The robustness specification discussed on 16 Dec (other levels,
the P1 test split) was never filed and is withdrawn.

**Optional, post hoc: NPR and AIDE under P5.** Labelled **post hoc**: added 16 Dec 2026, after our
models' P5 results (3 Dec) existed. If run: the released weights as in Tranche 1, the GenImage part of
the frozen P5 subset, the same 13 conditions and seeds (`perturb.seed_for`), accuracy and AP as for our
detection model; descriptive only. Cap 1.5 CU by balance.
- **Update (16 Dec 2026, Dhanush, before the notebook was written):** both models are run, on the
  4,000 GenImage images of the frozen P5 subset (detection only), all 13 conditions: 52,000 images
  per model. **Cap for this notebook: 4.6 CU by balance** (replaces 1.5). Estimate by rate, from the
  T1-b speeds (`t1b_baselines.json`, 9 Dec 2026, P1 harmonized, 20,000 images per model): NPR
  0.0074 s per image (147.1 s), so about 6.4 min and 0.29 CU; AIDE 0.095 s per image (1,905.4 s),
  so about 82.6 min and 3.77 CU; at 2.74 CU/h, setup excluded.
- Each (model, condition) is its own block with an in-block deadline; finished chunks of images are
  kept, and a later session resumes from them. If AIDE reaches the cap it stops: the conditions it
  completed are reported as **partial**, with the stop recorded; nothing is extrapolated.

**Optional: baseline peak GPU memory** in the same GPU session, cap 0.3 CU; otherwise the cells read
"not measured".

**GPU session order and total cap (Dhanush, 16 Dec 2026):** ablation 4 (1.0 CU) → NPR under P5 →
baseline peak memory (0.3) → AIDE under P5 (NPR + AIDE 4.6) → notebook 26, ablation 2 (11.4). Total
cap **17.3 CU** by balance. A stop in an earlier notebook does not change notebook 26.

**Tranche 2 start balance re-based; GPU-session cap raised (Dhanush, 17 Dec 2026; no notebook 26 result exists).** The run order changed: notebooks 27 and 28 ran before notebook 26, and their spend (77.93 → 71.65) would have been counted against Tranche 2 (cap left 11.4 − 6.28 = 5.12 CU, below the 8.4 CU training estimate). Tranche 2 is therefore counted from **71.65**; its cap is unchanged at **11.4 CU**. The GPU-session total cap (notebooks 27 + 28 + 26) is raised from 17.3 to **17.6 CU**, declared before notebook 26 runs, so that notebook 26's 0.3 CU reserve fits (spent before notebook 26: 77.77 → 71.65 = 6.12 CU). No rule, gate, metric or decision rule changes.

**Unattributed compute.** The 2.22 CU of 28 Nov – 1 Dec stays recorded as not attributed to a run
(`docs/EXPERIMENT_LOG.md`); it is not investigated further.

### 22 Dec 2026 — figures: post-hoc CP6 inputs for the record example and the claim flow; record-example pool narrowed (Dhanush)

Figures only; no rule, gate, threshold, test or reported number changes.

- **Post-hoc inputs, verified by reproduction.** `runs/cp6/p6_grounded_reports_seed42.jsonl` and notebook 14's evidence bundles (`runs/explain/p6_unified_ctx_seed42/`) have no SHA-256 in tag `v1.0-results`. They are used for the record example and the claim flow only. Notebook 29 (cell 5b, `reporting/claimflow.py`) STOPs unless all three of these hold:
  1. the reports file reproduces every tagged CP6 count exactly (5,089 first-pass claims, 4,849 accepted, 240 rejected, 77 dropped, retries 1,088 / 301 / 111, 5,369 final claims, 0 failing);
  2. the claim-flow split of checkable claims sums exactly to the tagged HR-GT totals: first pass 482 wrong of 2,735 checkable, final 470 of 2,707;
  3. every value in the record example's JSON panel and every number in its report equals its bundle and report, and its ticks and crosses are recomputed by running the verifier.
  
  Both SHA-256 values go into the figures manifest marked "post hoc, verified by reproduction, not in the tag".
- **Claim flow.** A retry rewrites the whole report, so a rejected claim cannot be matched one-to-one to a final claim. The flow is therefore counted in four groups:
  - first pass = accepted at once + rejected;
  - final = kept unchanged + written in a retry;
  - dropped = the verifier's count of claims still failing after the last retry, a subset of the rejected claims.
- **Record-example pool narrowed after the first draw.** The 17 Dec 2026 rule was: unflagged P6 images with at least one claim accepted at once and at least one claim rejected and then dropped; one seeded draw, seed 42. The pool is now restricted to images whose first-pass or final report has at least one claim citing an E region; the other conditions and the seed are unchanged.
  - Reason: the first draw (BR-Gen n03887697_3655) had no E region (decoder map 0.35% above 0.5), so it cannot illustrate region citation.
  - The figure is illustrative; no statistic depends on it.
  - 39 of the 66 eligible images cite an E region.

### 23 Dec 2026 — P2 reported on the other 80%; P5's DiffSeg30k part labelled (Dhanush)

**What was found.** Codex's review of #162 found that every Phase C P2 test result includes the 486 images of the frozen CP4 development hold-out:
- the P2 IoU and F1 for seeds 42, 123 and 2026;
- the TruFor comparison;
- ablation 2's P2 comparisons;
- the localization figure;
- the P2 part of the confusion figure.

The context-crop fix was adopted on 18 Nov after the CP4 gates on that hold-out. The rule already existed. RESEARCH_SPEC (CP4 row, in revision 175 of 17 Nov, before the fix notebook was committed) says: "If no fix is used the paper reports the full test sets; if the fix is used, the other 80%, with baselines on the same 80%." The P2 test tar was built from all 2,434 `test_P2` rows (notebook 16), and the 80% rule was not applied when it was scored. No amendment ever overrode the rule. This entry applies it.

**The dev list.**
- `runs/checkpoints/cp4_dev_split.json`: seed 42, salt `cp4_dev_v1`, 20,486 uids (P1 20,000, P2 486).
- Written 17 Nov 2026, 06:31 UTC, before the fix notebook was committed (15:31) and before the first gate file.
- Its sorted-list SHA-256, `1e0792a8f474…`, recomputes exactly and is the value recorded in the tag-hashed CP4 gate file. `reporting/p2rest.py` refuses any other list.

**P2: the 1,948 images become the main result.**
- Recomputed from the per-image counts already hashed in the tag, with the same code:
  - `phase_c_stats._pixel_ci` for ours (seeds 42 / 123 / 2026, then mean and SD);
  - `baselines._p2_stats` / `_paired` for TruFor;
  - `ablation2._compare` / `decide` for ablation 2: paired bootstrap, 10,000 resamples, seed 42; Holm over the family of 5; the three-part rule.
- Sanity check: on all 2,434 images the same code reproduces every tagged number exactly (all three seeds, TruFor, ablation 2).
- Ablation 2's 2 × SD bar for P2 uses the three seeds on the same 1,948 images; the 15 Dec value is kept as `two_sd_fixed`. No verdict changes under either bar.
- Notebook 20 writes the tables `p2_rest` and `ablation2_rest`, and RESULTS.md gets one added C1 row. The full-set rows stay in `phase_c_test` and `baselines` as the labelled secondary.
- Notebook 29 draws the localization figure, the confusion panel (b) and ablation panel (a) from the 1,948, after checking the dev list against the gate file.

**Overlap with other protocols.**
- P1 test subset, P4, P6, P6_mllm and P6_deletion contain no dev image.
- P5's DiffSeg30k part contains 100 of its 500 images: P5 drew from all 2,434 P2 images; its GenImage part has none.

**P5: kept on all 500 images, labelled.** The P5 per-image file keeps no pixel counts, so pooled IoU on the 400 non-dev images cannot be computed exactly, and it is not reconstructed from per-image shares.
- Sensitivity check, exact only: edited-image recall per condition on the 400 non-dev images against all 500, from the hashed `p5_unified_seed42.csv`.
- The largest absolute difference is 0.0105 (Gaussian noise 20), below the 0.02 stop rule. Table in docs/TESTING.md.
- The robustness caption and text state the overlap and this bound.

**Other choices made on the 486 images.** Only the decision to keep the context-crop fix (CP4 record, 18 Nov).
- The fix itself came from validation evidence (notebook 08).
- The 0.5 threshold was fixed in the spec before the gate; its sweep ran on validation only.
- Checkpoint selection used validation; the tiling rule was fixed before the gate.

### 23 Dec 2026 — three post-hoc runs: raw P1 baselines, ablation 2's trace-only arm, a trained localization baseline (Dhanush); written before any code or run

**Why.** The pre-submission audit of 23 Dec 2026 found three weak points. Dhanush approved three runs the same day, with caps by balance counted from 62.33 CU.
1. P1 compares NPR and AIDE with our models on harmonized files only, while the adapter check shows both reproduce their published raw GenImage accuracy.
2. RQ1 (does fusing CLIP with forensic traces help?) is tested in one direction only: ablation 2's trace-only arm (Tranche 3) was not run (decided 16 Dec 2026, budget).
3. The only localization baseline we scored is TruFor, zero-shot.

All three runs are **post hoc**: decided after the main results, the ablation 2 result and the TruFor result were known. Each is labelled so wherever it is reported. No earlier rule, gate, threshold, number or verdict changes, and none of the runs can change one.

**R1: NPR and AIDE on raw P1.** Cap 2.5 CU.
- **Setup:** the same released checkpoints, pinned commits, hashes, adapters, batch size 1 and float32 as the harmonized run (notebook 24). Inputs are the raw files of the frozen P1 test subset (20,000 images, the same uids as the harmonized run).
- **Metrics:** mean accuracy over the eight generators at each model's threshold of 0.5, and AP. Each has an image bootstrap 95% CI, stratified by generator × label, as in `reporting.baselines`.
- **Paired differences:** ours − baseline on the same raw images, for the detection-protocol model (seed 42, like-for-like) and the unified model (seed 42).
- **Status:** descriptive, no test or decision rule, as for the harmonized comparison.

**T3: ablation 2's trace-only arm (the Tranche 3 run planned on 4 Dec 2026 as "the same as Tranche 2 for the trace-only variant"; its wiring is defined here, mirroring ablation 2's).** Cap 11.4 CU.
- **Removed:** the semantic branch (CLIP ViT-L/14 and its LoRA adapters), the fusion (`BiFusion`: the cross blocks and the gate) and the RGB view. Only the trace view is used.
- **Kept, unchanged:** the trace branch (EfficientNet-B0 on the trace view, projection to d = 512), the class head, the mask decoder's stride-8 and stride-4 trace laterals, the losses (BCE + Dice, L_att at 0.1, label smoothing 0.05) and the threshold 0.5.
- **Wiring:**
  - Z = the trace tokens (the stride-16 trace map on the 16 × 16 grid).
  - The class head's class-token input is the mean of the trace tokens (there is no CLIP class token).
  - The decoder's top layer reads Z alone (input channels d instead of 2d) and keeps both laterals.
  - There is no gate, so evidence G1 is "not applicable".
- **Training:** the final unified configuration (with the context crops), from scratch where the full model's weights were, with the full model's data, crops, schedule and optimiser, seed 42. The default `fused` model must stay bit-identical under the new switch; a test in the code PR checks this.
- **Scoring:** P1, P2 and P3 with the same blocks and code as ablation 2 (notebook 26), with per-image rows and per-image TP / FP / FN / TN saved.
- **Family (Holm, 5 comparisons, a separate family from ablation 2's):** full − trace-only on
  - P1 mean accuracy (raw);
  - P2 pooled edited IoU and pooled F1 on the 1,948 images outside the CP4 dev hold-out (the main P2 set since 23 Dec 2026); all 2,434 images are reported as a labelled secondary, outside the family;
  - P3 pooled edited IoU and pooled F1 (unseen methods, the BR-Gen source image as unit).
- **Statistics:** paired bootstrap 95% CI, 10,000 resamples, seed 42; p, Holm and the three-part rule exactly as for ablation 2 (amendment of 15 Dec 2026).
- **2 × SD values:**
  - P1 and P3: those fixed on 15 Dec 2026.
  - P2: from the three seeds on the 1,948 images, IoU 0.00450314567 and F1 0.00389320784 (2 × the SDs in `p2_rest`).
- **Labels:** the arm is single-seed, so the 2 × SD clause stands in for its own training variance, as before. Wherever it is reported it is labelled "run after the ablation 2 result (decided 23 Dec 2026)".

**R2: a trained localization baseline, DeepLab v3+.** Cap 15 CU.
- **Why this model:** the DiffSeg30k paper's binary baseline; 0.927 edited IoU on the Glide + Kolors hold-out (arXiv 2511.19111v3, Table 4).
- **Model:** DeepLab v3+ with a ResNet-50 encoder, ImageNet weights, from `segmentation_models_pytorch` (version pinned in the notebook), with one output logit.
- **Training data:** the DiffSeg30k images of our training split, read from our shards: edited only by the six training editors, plus the DiffSeg30k unedited images and the COCO negatives (all-zero masks). These are the localization images our unified model trains on.
- **Training recipe:**
  - random 512 × 512 crops (padded when smaller) with horizontal flip, no other augmentation;
  - BCE loss;
  - SGD, lr 0.01, momentum 0.9, weight decay 5e-4, poly decay (power 0.9);
  - batch 8, 20,000 iterations, bfloat16 autocast, seed 42.
- **Model choice:** the last iteration is the model. No selection on any validation or test set; the validation split is logged only.
- **Inference:** sliding 512 × 512 windows, stride 384, at the original resolution, with logits averaged where windows overlap. A pixel is edited when sigmoid ≥ 0.5.
- **Scoring:** the same per-image TP / FP / FN / TN, the same ground-truth reading and the same pooled metrics as our P2 and P3 rescore.
  - P2 on the 1,948 images (main) and on all 2,434 (secondary);
  - P3 on all 6,000 images and on the unseen methods.
- **Comparison:** image bootstrap CIs and paired differences, ours (unified, seed 42) − DeepLab v3+, 10,000 resamples, seed 42. Descriptive, like TruFor.
- **Labels:** "post hoc; trained by us on our training split; not the DiffSeg30k paper's checkpoint". The paper's 0.927 and 0.951 stay quoted with their source, as published numbers on their own split.
- **Compute stop:** after the first 200 iterations the notebook projects the whole run (training plus scoring) at the measured rate. If the projection exceeds the cap it stops before training on and asks.

**Compute rule (all three).** The cap is by balance, checked before each block. Inside a block a deadline stops it before the cap; finished work is kept and resumes in a later session within the same cap. A block that has not finished is reported as incomplete and its rows stay PENDING.

**Reporting.** Dhanush, 23 Dec 2026:
- The results of R1, T3 and R2, and the presentation fixes found by the audit, go into **manuscript version 2**. That covers the raw-P1 comparison, the published GenImage SD v1.4 baselines, DeepLab v3+ beside SegFormer, and the reason NFA-ViT is not run.
- Version 2 is written fresh after all three runs have finished and been checked.
- Version 1, the manuscript after PR J, is frozen in `paper/v1/` and not edited.

**Not run, with reasons stated in the paper.**
- NFA-ViT: its released weights are trained on BR-Gen (our P3), the download is Baidu-only and the licence is academic-only (COMPUTE_PLAN, 8 Dec 2026).
- UnivFD and FatFormer: their only public weights are ProGAN-trained, so they appear as published SD v1.4-trained numbers only.

### 23 Dec 2026 — Claims-Edit (C4): post-hoc rebuild from COCO train2017 (Dhanush); written before any code or run

**Status and label.** Post hoc. The first build failed its pre-registered drop rule (24/150 = 0.16
> 0.10; 21 of the 24 drops came from planning, amendment of 15 Dec 2026). Every table, caption and
the manuscript call this set "post hoc rebuild (23 Dec 2026) after the first build failed its
pre-registered drop rule (24/150)" and report the first attempt beside it. Kolors is also P2's
held-out editor, so the set is not independent of P2; v2 says so wherever Claims-Edit results are
read. The run starts only after R2, within its own cap (below).

**Why train2017.** The 150 photos CP1 reserved came from COCO val2017. The other val2017 photos are
real negatives in our training data, so a new draw from val2017 would test on training photos.
COCO train2017 is not in our training data as COCO; it may still appear inside other datasets
(DiffSeg30k and BR-Gen are built on COCO photos), which the screen below removes.

**Eligibility (all of it decided before the seeded draw).** A train2017 photo is eligible only if all
of these hold:
1. **Geometry.** Its planned instance exists: the largest non-crowd instance of car, couch, chair,
   dining table or laptop whose area is 2–40% of the image (ties broken by a seeded hash, as in the
   first build). The photo's category is that instance's category. This removes the first build's
   planning drops by construction.
2. **Licence.** The COCO licence allows derivatives (`reporting.figlicence.allows_derivatives`:
   every -ND or unknown licence is excluded) and Flickr oEmbed returns an author for the photo
   (`figlicence.oembed_author`); a photo without an author is excluded.
3. **Screen against every image we use.** The photo is excluded if any of these match:
   - **COCO id:** the same COCO image id as a source photo in a dataset that keeps one (BR-Gen's
     `source = COCO` rows and their `source_id`);
   - **near duplicate:** a pHash Hamming distance ≤ 6 (CP1's rule and hash, `eviground.data.hashing`)
     to any reference image. The references are the CP1 manifest (GenImage SD v1.4, GenImage val,
     DiffSeg30k all splits and their base photos, SID-Set, COCO val2017) plus every test set as
     cached (P1, P2, P3 BR-Gen, P3b SID-Set, P4 Chameleon, P5, P6), hashed at screen time.
   For every screened photo the record keeps its nearest distance and the reference it came from.
   **Sensitivity count (reported, not a rule):** how many of the 150 drawn photos, and how many of
   all screened photos, have a nearest distance of 7–10.

**Seeded, stratified draw.** Per category (car, couch, chair, dining table, laptop): a seeded
permutation (seed 42, salt `claims_edit_v2`) of the photos that pass rule 1, fixed before any licence
or screen check is made. The permutation is walked in order and the first 30 photos passing rules
2 and 3 are taken. Because the order is fixed first, this is the same as a uniform draw of 30 from
the eligible photos, and the checks cannot change which photos come first. Each photo's edit
follows the first build's plan rules with the new salt: damage from the same list (`broken glass`
only for a car or a laptop), the same prompt and negative prompt, steps 25, guidance 6.0, dilation
8 px, per-photo seed from the salted hash.

**Frozen before generation.** The 150-photo list is written with its SHA-256 before Kolors is
loaded. Each row holds the id, category, instance, area share, damage, seed, licence, author and
nearest pHash distance. Generation refuses to start, or to resume, if the hash differs.

**Editor.** Kolors inpainting, pinned as in the first build (`Kwai-Kolors/Kolors-Inpainting` @
`3bb98b424c9a`, repo @ `038818d244ed`). It is not changed.

**Drop rule (the 10% rule, restated for this build).** A pair is dropped if its edit is not visible:
mean |edited − original| inside the dilated mask < 10 on the 0–255 scale (`claims_edit.keep_pair`).
Planning drops cannot occur here (rule 1). A generation error is also counted as a drop: this is
stricter, never looser. **Pass:** at most 15 of 150 pairs dropped (≤ 10%).

**If it fails.** STOP. Claims-Edit is reported as failed, with both attempts and their drop counts.
There is no third build and no change to the rule, the editor, the threshold or the photo pool.

**If it passes.** The P7 metrics as pre-registered (ACC, pixel F1, HR-GT, CC), on the frozen seed-42
unified model, with no tuning on the set. The 30-pair eye check is drawn as in the first build
(`claims_edit.eye_check_sample`, seed 42) and read before the P7 numbers are looked at.

**Compute.** Cap 3.5 CU by balance, after R2. The screen (hashing about 40,000 test images and the
candidate photos) and the oEmbed lookups run on a CPU runtime; only generation and scoring use the
GPU.

**Order.** This amendment (docs) → a code PR with a test that the screen rejects a known DiffSeg30k
and a known BR-Gen COCO photo → Dhanush's run.

### 24 Dec 2026 — Multi-region check on P6 (post hoc, descriptive; Dhanush)

Written before notebook 32 runs. **Not part of the pre-registered analysis.** The question: when an
image is edited in more than one place, do the predicted edit regions the reports cite (`E1`, `E2`,
...) cover each edited place?

- **Data:** P6 images whose ground-truth mask has at least two separate regions. A region is a
  4-connected part of the mask covering at least 0.5% of the image, the same rule as the predicted
  regions. Images with a flagged mask (the HR-GT exclusion) are left out and counted.
- **Sample:** up to 30 such images, ordered by a seeded hash (seed 42) of the uid, drawn before any
  prediction is read. The number of multi-region images in all of P6 is reported beside it.
- **Predictions:** notebook 14's evidence bundles (seed-42 unified model), checked against the folder
  SHA-256 notebook 29 recorded. Only `E` regions (predicted edits) count; `A` (attribution) regions do
  not.
- **Found:** a ground-truth region is found when the `E` regions cover at least half of its pixels.
  Each region's coverage is reported, so the cut can be read.
- **Reported:** counts only (regions found, images with all regions found, `E` regions on an edit),
  overall and per source. No test, no interval, no tuning, and no change to any model, threshold or
  pre-registered result.
- **Compute:** CPU only, cap 0.1 CU by balance (notebook 32).

### 24 Dec 2026 — Claims-Edit (C4): compute cap raised for the P7 metrics (Dhanush); before any P7 run

The rebuild's cap rises from **3.5 to 4.5 CU by balance**, still counted from 52.73. Generation used
2.70 CU (52.73 → 50.03) and passed its drop rule (4/150). The P7 metrics are estimated at 0.55–0.85
CU for scoring on an L4 (notebook 33: ACC, pixel F1, seam band, CC) plus 0.3–0.5 CU for the grounded
reports on a T4 (HR-GT, part 2). That is more than the 0.80 CU left. A compute cap is not a
scientific setting: the metrics, the model, the threshold, the set and every rule stay as
pre-registered on 23 Dec 2026, and no P7 number exists yet.

### 24 Dec 2026 — Notebook 31 (TruFor peak memory): cap raised from 0.2 to 0.5 CU (Dhanush); before the rerun

The first run stopped at its cap guard before measuring anything. With the clock counted from the
runtime's start (Codex's review of #173), 0.2 CU minus the 0.03 reserve allows about 3.7 minutes on
an L4. The clone, the installs, staging the P2 tar and building TruFor take longer than that. A
realistic run is about 0.3–0.35 CU. The measurement (images, batch, precision, pixel limit) does
not change. No value was measured in the first run.
The cap applies to the rerun session (the notebook counts from its own runtime's start). The first run
cost 0.12 CU by balance (49.86 → 49.74) and is recorded beside it, so notebook 31 can use at most
0.62 CU in all.

### 25 Dec 2026 — R3: SIDA-7B on our images (post hoc; Dhanush); written before any code or run

**Why.** SIDA (Huang et al., CVPR 2025; arXiv 2412.04292) is the closest prior system: one model for
real / fully synthetic / tampered images, with a mask and a text explanation. Its published numbers
are on its own SID-Set test split. R3 scores its released weights on our images, under our scoring,
so that the comparison is on the same images. Approved by Dhanush on 25 Dec 2026.

**Status and label.** Post hoc: decided after every main result was known. Wherever it is reported
it carries "post hoc (25 Dec 2026); SIDA's released 7B weights, not retrained". No earlier rule,
gate, threshold, number or verdict changes, and R3 cannot change one. Whatever comes out is
reported; where SIDA is ahead, the paper says so plainly. No rerun or rescoring to change an
outcome. SIDA is described as "the closest prior system", never as a base paper.

**What is run (pinned; nothing is committed, vendored or redistributed).**
- **Code:** `github.com/hzlsaber/SIDA` at commit `6b1c3aa9097a79849ea7aae95601854763014a9d`, run
  unmodified. Any adapter or path handling lives in our own wrapper, outside their code.
- **Weights:**
  - `saberzl/SIDA-7B` at revision `5caf72a8a535473ab1c12e57115cdf86e198bd61`; SHA-256
    `4a9d554052a9…` (`pytorch_model-00001-of-00002.bin`), `52c406c369a7…` (`-00002`), `9e556afd4421…`
    (`tokenizer.model`). The full hashes are checked by the notebook before loading.
  - `saberzl/SIDA-7B-description` at revision `282cffe609bea1917d9d63138a4989aac7314e2a`; SHA-256
    `41d2add40fb3…` (`-00001`), `b4bc74528674…` (`-00002`), `9e556afd4421…` (`tokenizer.model`).
  - The checkpoints include SAM's image encoder, so no SAM download is needed. CLIP
    `openai/clip-vit-large-patch14` at revision `32bd64288804d66eefd0ccbe215aa642df71cc41`.
  - A file whose SHA-256 differs from the one recorded here stops the notebook before loading.
- **Licences, as recorded on 25 Dec 2026:**
  - **Code:** no licence file at the pinned commit and no terms in the README. It is run for
    research evaluation only and is not redistributed (as for NPR).
  - **Weights:** Llama 2 Community License (research use allowed), stated in each model card. The
    model cards hold the licence (`license: llama2`; neither repository has a separate licence
    file): README SHA-256 `8be5e46877a5…` (SIDA-7B) and `05e2b26c5008…` (SIDA-7B-description).
  - **SID-Set:** CC BY 4.0.
  - None of these repositories is gated. If one becomes gated, Dhanush accepts the licence
    himself on Hugging Face, and the token comes only from Colab Secrets.
- **Inference:** the authors' settings: input 1,024 × 1,024 as in their code, batch 1, bf16 (the
  default of their `chat.py`; their `test.py` defaults to fp16, recorded), on an L4. No tuning of
  any setting. Prompt, as in the paper: "Can you identify if this image is real, full synthetic, or
  tampered? Please mask the tampered object/part if it is tampered."
- **Two masks from one forward pass.** The authors' benchmark forward (their `test.py`) gives the
  three-class logits and the mask logits. The mask is logits > 0, resized (nearest) to the ground
  truth's size.
  - **Primary:** the mask on every image, as in their `test.py` and as for our decoder, whose mask
    is never gated by the class.
  - **Secondary:** the mask emptied when SIDA's class is not "tampered", as their `evaluate()`
    (used by `chat.py`) returns it.
  - The code PR checks that no ground truth enters the forward pass. If any does, it stops.

**Order of the blocks (fixed).** Fidelity check → P3 BR-Gen → P2 → P3b → Part B.

**1. Fidelity check (SIDA-7B, first).**
- **Data:** SID-Set's test split (`test.zip`, the authors' Google Drive link in their README). Its
  SHA-256 is recorded on download; it is never committed. Our P3b is a validation subset, so it is
  not the split of the paper's tables (the paper splits SID-Set 7:1:2; Hugging Face holds train
  210,000 and validation 30,000; the test images are only in `test.zip`).
- **Subset:** seeded (seed 42, salt `r3_fid_v1`): 1,000 tampered, 500 real and 500 fully synthetic
  images. The list's SHA-256 is written before any image is scored.
- **Metrics with the authors' code (their `test()` in `test.py`):** accuracy, cIoU, gIoU, their
  "F1" and their "AUC". Compared with Table 2 (overall accuracy 93.5) and Table 3 (tampered AUC
  87.3, F1 73.9, IoU 43.8), with the differences reported.
- **Overall accuracy is the class mean.** Table 2's caption defines overall accuracy as the average
  of the three per-class accuracies. The subset is 1,000 / 500 / 500, so its raw accuracy weights
  tampered images twice. The value compared with 93.5 is therefore the mean of the per-class
  accuracies (real, fully synthetic, tampered). The raw accuracy and the authors'-code accuracy
  (`correct / total`) are reported beside it. The draw is unchanged: the tampered images carry the
  localization metrics. (Codex review of #194, 25 Dec 2026.)
- **What their code computes (read on 25 Dec 2026), reported beside the numbers:**
  - "IoU" is pooled intersection over union over tampered images, comparable to our pooled IoU;
  - "F1" is 2·IoU·accuracy / (IoU + accuracy), not a pixel F1;
  - "AUC" is mean precision × mean recall over the three classes, not a ROC AUC.
  - Our standard values on the same images are reported beside them: pooled pixel F1, IoU and
    pixel ROC AUC.
- **Setup check, not a gate on results:** if the authors'-code IoU differs from 43.8 by more than
  5 points, or the class-mean accuracy from 93.5 by more than 3 points, the notebook stops before Part A and asks
  Dhanush. Nothing is changed to close a gap; the gap is reported either way.

**2. Part A (main): localization and the three-class verdict, SIDA-7B.**
- **Sets:**
  - P3 BR-Gen, 6,000 images, with the unseen-methods subset as in our P3;
  - P2, the 1,948 images outside the CP4 dev hold-out only. The 2,434-image secondary set is not
    run for SIDA;
  - P3b, the 6,000 SID-Set validation images.
- **Scoring:** the same per-image TP / FP / FN / TN counts, mask reading and pooled metrics as our
  rescore. Each per-image count file is saved with its SHA-256. Pixel AUC comes from per-image
  histograms, as for our model, and is a point value.
- **P3b also:** SIDA's three-class verdict against ours (confusion matrix, accuracy, per-class F1).
- **Paired comparison:** ours (unified, seed 42) − SIDA on exactly the same images, 10,000
  bootstrap resamples, seed 42, 95% intervals. The unit is the image for P2 and P3b, and the BR-Gen
  source image for P3. Descriptive: no tests.
- **Domain labels (corrected from the plan's draft):**
  - **P3b** is in-domain for SIDA in all three classes. For our model it is in-domain only for real
    and synthetic: SID-Set tampered images were left out of our training (14 Nov 2026), so its
    tampered class is unseen by us. SID-Set validation may also have been used by SIDA's authors
    for model selection.
  - **P2 and P3** are cross-dataset for SIDA.
  - SIDA's training also used MagicBrush and COCO-based images. DiffSeg30k (P2) uses COCO bases,
    so shared base photos are possible; this is reported as a threat to validity, not checked.

**3. Part B (only if Part A finishes under the cap): SIDA-7B-description on P6_mllm.**
- **Images:** the 486 scorable images, with the same exclusions as ablation 5 (the 26 flagged
  SID-Set masks).
- **Run:** SIDA-7B-description through its own `evaluate()`, as in `chat_description.py`. It gives
  the text (their `max_new_tokens` of 512, no sampling), the class, and a mask only when the class
  is "tampered".
- **Claims:**
  - **Verdict claim:** the verdict stated in the text, as extracted below. If the text states
    none, SIDA's class output is used. Agreement of the text with the class is reported.
  - **Region claims:** one per connected component of SIDA's mask, cut by our own
    `explain.regions.components` (min share 0.005) and boxed by `regions.bbox`, the rule that
    makes our E regions. Each is wrong when under 10% of its box lies inside the ground-truth
    mask (`BOX_INSIDE_MIN`), as for every region claim in HR-GT.
  - Region statements in the text are counted and reported, but not scored.
- **Extraction (text only).** The text is turned into our claim schema by the same frozen
  Qwen2.5-7B-Instruct-AWQ (`b25037543e9394b818fdfca67ab2a00ecc7dd641`), greedy, with the vLLM
  settings of notebook 18 and at most 768 tokens. The fixed prompt is:

  > System: You convert a forensic image explanation into JSON claims. Copy the meaning only: never
  > add, infer or correct anything. Reply with JSON only.
  >
  > User: Explanation: """{text}"""
  > Return {"claims": [{"claim_type": "verdict" | "edited_region" | "global" | "limitation",
  > "text": string, "verdict": "real" | "fully_generated" | "locally_edited" | null}]}.
  > Rules: 1. One claim per statement, its text copied word for word. 2. A statement of what the
  > image is (real; full synthetic or generated; tampered, object tampered or part tampered) is a
  > "verdict" claim, with "verdict" set to "real", "fully_generated" or "locally_edited"
  > (tampered of any kind). 3. A statement that a named object or place in the image was changed
  > is an "edited_region" claim. 4. A statement about the whole image (lighting, texture,
  > artefacts, consistency) is a "global" claim. 5. A statement of doubt is a "limitation" claim.
  > 6. Set "verdict" to null for every claim that is not a verdict claim.

- **Extraction audit:** Dhanush checks 30 extractions drawn by a seeded rule (seed 42, salt
  `r3_extract_v1`) against SIDA's text. If more than 3 are wrong, Part B is reported as "not
  scorable" and no HR-GT is given.
- **Reported:** HR-GT (all checkable claims) and HR-GT on region claims only, beside our grounded
  reports (0.158) and Qwen2-VL (0.591) on the same 486 images. Paired 95% intervals (10,000
  resamples, seed 42) come from the ablation 5 machinery. Descriptive.

**Compute rule.**
- **Cap: 15 CU by balance** (confirmed by Dhanush, 25 Dec 2026), counted from the balance read at
  the start of R3's first session.
- Throughput is measured on the first 50 images of each block. After those 50 and after each
  block, the rest of R3 is projected at the measured rate.
- **If the projection exceeds the cap**, the fallbacks apply in this order, each decided before the
  next block starts:
  - a. **P3b:** a seeded stratified subset of 3,000 (1,000 real, 1,000 synthetic, 1,000 tampered;
    seed 42, salt `r3_p3b_v1`). The list is hashed before scoring.
  - b. **P3 BR-Gen:** a seeded subset of 2,400 keeping the paired design (480 source images × 5
    methods: 80 of the 200 sources in each of the 6 region × source groups; salt `r3_p3_v1`). The code PR checks that every chosen
    source has all five methods, and stops if not.
  - c. **Part B** is skipped and reported as "not run (budget)".
  - In every case ours is compared with SIDA on exactly the same images, and subsets are labelled.
- **If the projection still exceeds the cap after a–c,** the notebook stops and asks.
- A deadline guard stops a block before the cap, and the block resumes in a later session, as in
  R1 and R2. A block that has not finished is reported as incomplete, and its rows stay PENDING.

**Code PR (after this amendment merges).**
- Notebook 35 from a generator with `--check` (notebook 31 is already TruFor's peak memory), and a
  CI dry run on fake data.
- **Tests:**
  - scoring identical to our rescore on a synthetic mask;
  - the projection stop and the fallback order;
  - refusal on a wrong SHA-256 or a missing licence record;
  - the seeded subsets are reproducible;
  - no ground truth reaches SIDA's forward pass.

**After the run.**
- An EXPERIMENT_LOG row with CU by balance.
- The tables with SHA-256, and the fidelity check, sent to Dhanush before any further use.

### 25 Dec 2026 — R3: SIDA's mask without ground truth, and SIDA's software environment (Dhanush); before any R3 code

**Found while designing the R3 code, by reading SIDA's released code; no R3 code had been written (the check the R3 amendment asked for).** SIDA's benchmark forward
pass (`test.py` → `model_forward`, commit `6b1c3aa`) uses the ground truth in two ways:
- The input text is teacher-forced with each image's **true** answer, built from its class label
  (`utils/SID_Set.py`, `_generate_response`): "[CLS] The image is real", "[CLS] The image is full
  synthetic", or "[CLS] The image is tampered [SEG]".
- The mask is computed only `if (cls_labels == 2).any()`, the **true** class.

The class prediction is read at the `[CLS]` token, the first token of the answer. SIDA's language
model is causal, so that hidden state does not see the answer words after it, and the class does
not leak. The mask, from `[SEG]`, follows "The image is tampered" and exists only for truly tampered
images. The R3 amendment's primary mask ("the mask on every image, as in their `test.py`") cannot
be taken from that code without ground truth. As that amendment requires, the code stopped here and
Dhanush decided.

**Decision 1 (Dhanush, 25 Dec 2026): one fixed answer for every image.**
- In Part A, every image gets the same input text, "[CLS] The image is tampered [SEG]", whatever its
  truth. Nothing in the input depends on the image's label.
- **Class:** the argmax of SIDA's class head at `[CLS]`.
- **Primary mask:** from `[SEG]`, on every image (logits > 0, nearest resize to the ground truth's
  size). On a tampered image this input is exactly the authors' `test.py` input, so on P2 and P3
  (all edited) the primary mask equals the authors' benchmark mask.
- **Secondary mask:** the primary mask emptied when SIDA's own class is not "tampered" (as their
  `evaluate()` returns it).
- **Label:** "SIDA's mask is read with a fixed 'tampered' answer for every image (no ground truth
  in the input); on tampered images this is the authors' benchmark input".

**The fidelity check is unchanged.** It runs the authors' `test.py` as released, ground truth
included, because it reproduces their Table 2 and 3 protocol. It is labelled "authors' benchmark
code, which uses the true answer as input text".

**Decision 2 (Dhanush, 25 Dec 2026): SIDA runs in its authors' software environment.**
- The pinned versions are torch 1.13.1, transformers 4.31.0 and peft 0.4.0 (their
  `requirements.txt`). torch 1.13.1 has no wheels for Colab's Python 3.12.
- The notebook builds a separate **Python 3.10 environment** (uv) with the authors' versions. SIDA
  runs there in a subprocess, writing per-image class logits and mask logits. Our own code, in the
  main environment, scores them with the rescore counts.
- The environment's package list and its torch/CUDA build are recorded. If it cannot be built, the
  notebook stops and asks; it never falls back to other versions.
- Setup costs about 0.3–0.5 CU per session (an estimate); it counts against the 15 CU cap.

**Unchanged:** the block order, the fallbacks, the cap, Part B (which uses SIDA-7B-description's own
`evaluate()`, so its text and mask carry no ground truth), and every label of the R3 amendment.

### 25 Dec 2026 — R3: the question text (clarification; before any R3 run)

The R3 amendment quoted the question from SIDA's paper ("... or tampered? Please mask the tampered
object/part if it is tampered."). SIDA's own test dataset (`utils/SID_Set.py`, the code `test.py`
runs) sends a slightly different question: "Can you identify if this image is real, full
synthetic, or tampered image? Please mask the tampered regions if it is tampered." The second R3
amendment requires the input on tampered images to be exactly the authors' `test.py` input, so R3
uses the dataset's question: the worker builds every input with SIDA's own dataset code. Nothing
else changes.

### 25 Dec 2026 — R3: the fallback fix, the carried-over fidelity block, and the main SIDA metric (Dhanush; before any Part A result is seen)

**What happened.** Notebook 35's second L4 session finished the fidelity block. The setup check
passed against the pre-registered tolerance of 5 IoU points and 3 class-mean accuracy points:
- the authors' cIoU was 42.69 against 43.8;
- the class-mean accuracy was 95.10 against 93.5.

Then P3, P2 and P3b each stopped after their first 50 images, at the projection step. The cause
was a bug in the fallback code (`sida.p3b_subset`): it looked for SIDA's class names in the P3b
rows, which store our labels (real / generated / edited). No Part A result has been looked at.

**The fix.** `p3b_subset` reads our labels through `TO_OURS`. The draw's salt keeps SIDA's class
names, as pre-registered, so the subset is the one the amendment defines. A test uses the labels
exactly as stored. The dry run's fake P3b rows now carry the same labels as the real tar.

**The fidelity block is carried over, not rerun.** The fix changes the code hash recorded with
every block. The finished fidelity block is reused only if all of the following hold, and the
notebook checks each one:
1. Everything in its provenance except the code hash matches: weights and their SHA-256, SIDA's
   commit, CLIP, and the fidelity tar's SHA-256. So do the subset list hash, the SHA-256 of
   `test.zip`, the Python version and the versions of the pinned packages in SIDA's environment.
   The commit that produced the block is recorded.
2. The fix's diff touches nothing on the fidelity path (inference, mask binarisation, metric code).
   The PR shows the diff. If it did touch that path, the block would rerun instead.
3. A CPU re-check, with no GPU: the fidelity metrics are recomputed under the fixed code from the
   stored files (the authors' `test()` JSON and the 2,000 per-image records). They must equal the
   recorded values exactly, or the notebook stops.
   - The re-check was run before the PR on the files from Drive. It was identical: cIoU 0.42694,
     class-mean accuracy 95.10, setup check passed, fixed-answer metrics unchanged.

Every report carries the label: "fidelity block carried over from commit <x> (code hash differs
only by the fallback fix; metrics recomputed under the fixed code and identical)".

**The old Part A records.** The first 50 images of P3, P2 and P3b, about 150, were logged under
the old code. They are renamed `*.superseded.jsonl`, kept and never used, and rescored under the
fixed code. Their CU stays in the ledger.

**The main SIDA localization metric is the gated one.** This replaces the primary/secondary order
of the second R3 amendment.
- **Main (gated):** SIDA's mask counts only when SIDA's own verdict is "tampered"; otherwise its
  mask is empty.
- **Labelled upper bound:** the mask read with the fixed "tampered" answer on every image, labelled
  "SIDA told the image is tampered".

**Ours is reported both ways too,** so each SIDA number has a like-for-like partner:
- as pre-registered, the mask whatever the verdict;
- gated by our own verdict, where the mask counts only when we say "edited".

The paired comparisons (ours − SIDA, bootstrap 10,000, seed 42, 95% CIs, descriptive) are
**gated vs gated** and **forced vs ungated**.

**Fidelity record, stated plainly:**
- The tolerance used is the one pre-registered (5 IoU points, 3 class-mean accuracy points).
- The authors' test code feeds the true answer as input text.
- Our fixed-answer read gives the same classification confusion matrix on the 2,000 images.
- On the tampered images it gives a pooled IoU of 0.444 (our counts at each image's original size),
  against 0.427 from their `test()` formula.

**Then:** P3 → P2 → P3b, with the projection stops as pre-registered, cap 15 CU. Part B follows
in its own notebook, written before it runs.

### 25 Dec 2026 — R3 Part B: how SIDA-7B-description is run (clarification; before Part B runs)

Part A finished under the cap (R3 at 11.60 of 15 CU by balance), so Part B runs as item 3 of the
R3 amendment. These details were left open there; they are fixed here, before any Part B output
exists:

- **Images.** Only the 486 scorable images are run: P6_mllm minus the flagged SID-Set masks, by
  ablation 5's own rule (`p6cache.is_aspect_mismatched`). The list's SHA-256 is written before the
  first image.
- **The question.** `chat_description.py` asks the user to type a prompt. Part B uses the question
  SIDA-7B-description was trained on (`utils/SID_Set_description.py` at the pinned commit): "Can
  you identify if this image is real, full synthetic, or tampered image? Please mask the tampered
  regions if it is tampered and answer why."
- **The set-up and the generation** are `chat_description.py`'s own: its tokenizer and
  `from_pretrained`, the vision modules, the `llava_v1` conversation with start/end image tokens,
  and its image transforms. Then SIDA's `evaluate()`, unmodified: greedy, 512 new tokens.
- **The text.** `evaluate()` returns the prompt and the answer together. The text that is extracted
  is SIDA's answer only: the generated tokens, cleaned as `chat_description.py` cleans its output.
  The full decode is kept beside it. SIDA's markup tokens ([CLS], [SEG], [END]) stay in the text.
- **The class.** `evaluate()` does not return SIDA's class. It is read with a forward hook on
  SIDA's class head, applying `evaluate()`'s own [CLS]-position rule to the ids it returns, so
  `evaluate()` itself is not changed. If SIDA writes no [CLS] token, the class is "none".
- **The mask.** It comes only when SIDA's class is "tampered", as `evaluate()` gives it, thresholded
  at 0 as in `chat_description.py`. Several masks are joined; the region claims are cut from that
  union.
- **The verdict claim.** It is the first verdict claim in the extraction. If there is none, SIDA's
  class is used. Every verdict claim in the text is kept, and agreement with the class is
  reported.
- **The extraction model.** The extraction runs on the same L4 as SIDA, after SIDA's process has
  exited. It uses notebook 18's vLLM settings (float16 AWQ, temperature 0, seed 0, max model length
  4,096) and the pre-registered prompt, sent as a system message plus a user message, with at most
  768 tokens. Notebook 18 ran on a T4. A reply that is not the prompt's JSON counts as a failed
  extraction; it is never repaired, and it is shown to Dhanush in the audit if drawn.
- **Compute.** After the first 20 images, the projection (the measured speed, the worker's start,
  and 0.4 CU for the extraction) is compared with R3's 15 CU cap. If R3 would pass it, Part B stops
  and is reported "not run (budget)", as pre-registered. Nothing is subsetted.
- **What notebook 35b writes:**
  - the descriptions, the extractions, the reports and the 30-item audit sheet;
  - no HR-GT. HR-GT is scored only after Dhanush's audit, in the reporting step, beside ours
    (0.158) and Qwen2-VL (0.591), with paired intervals from ablation 5's code.

### 25 Dec 2026 — Reviewer tables and figures (`results/`): presentation only (Dhanush)

Presentation only; no number, threshold or test changes. Every value in `results/` is read from
notebook 20's table CSVs (exact keys) or copied from notebook 29's figures; published numbers
(SIDA, EviDet) come from `reporting/published.py`.

- **Colour:**
  - one colormap per quantity (`plot_style.QUANTITY_CMAPS`): every confusion matrix shares one map,
    and the error breakdown, cost, paired differences (diverging, grey midpoint at 0), explanation
    maps, accuracy and F1 shading each have their own;
  - annotation text switches to white on dark cells;
  - model colours stay fixed; SIDA-7B and DeepLab v3+ were added, checked within the models they
    are drawn with.
- **Grayscale and colour-vision deficiency:** every model also has its own marker and line style;
  baselines are drawn hollow. The colour-vision check (protanopia, deuteranopia, grayscale) is
  reported in `results/MANIFEST.md`.
- **Bold:** the best value of a column, using the metric's direction (lower for HR-GT, FP share,
  cost and memory), only where the paired 95% CI against every other row of its block excludes 0.
  A best value with a paired CI that includes 0 is marked "n.s.". Unpaired rows are never bolded.
- **Holm p** is printed only for the pre-registered families (ablation 2, T3, ablation 5, the CLIP
  probe). R1, R2, R3, TruFor and P7 are descriptive, with CIs only. No new tests.
- **SID-Set:** published EviDet and SIDA rows sit in their own block ("published, own split and
  protocol"), never bolded or compared. For R3, gated is SIDA's main row; the mask-always reading
  is labelled "upper bound (told the image is tampered)".
- **Forest plot:** one panel per metric (IoU, F1, accuracy); post-hoc rows marked †; no mixed units
  on one axis.
- **Output:**
  - fonts embedded (`pdf.fonttype` 42), SVG text kept as text;
  - PNG at 300 dpi;
  - p below 0.001 in scientific notation, CU to 2 decimals, CIs in their own column;
  - every `.tex` table compiled.
- **Callouts** state values only.
- **Gate for v2:** the v2 manuscript does not start until R3 Part B is done and Dhanush has
  reviewed the final tables.

### 26 Dec 2026 — Notebook 29's table gate: one exact allowlisted difference (Dhanush)

Citation change only; `p5_baselines.json` SHA-256 unchanged; no number changed.

- **Why:** commit `4efaad8` (24 Dec 2026, "Close the 10 PENDING efficiency cells") changed the
  efficiency table's sources.
  - TruFor's peak-memory row used to cite `p5_baselines.json` as "not measured"; it now cites
    notebook 31's `trufor_peak_memory.json`.
  - The Tranche 1 blocks' peak-memory cells now say "not recorded in this run".
  - Notebook 29's cell 3 rebuilds the tagged tables and requires their render to equal
    `docs/RESULTS.md` at `v1.0-results` line for line, so it stopped at the efficiency section.
- **Rule:** cell 3 keeps the exact line-by-line match everywhere, except one exact block of the
  efficiency section (`reporting/figinputs.py`, `ALLOWED_DIFFS`):

  | Tagged | Rebuilt |
  |---|---|
  | `p5_baselines.json` cited for 7 values | `p5_baselines.json` cited for 6 values (same SHA-256) |
  | "PENDING values: 10 of 88." | `trufor_peak_memory.json` cited for 3 values (SHA-256 `e61c0aad…`) |

  Any other difference, inside or outside the efficiency section, still STOPs. A rebuild that does
  not show this exact change also STOPs.
- **Record:** the figures manifest lists each allowlisted block that was applied, with its tagged
  and rebuilt lines, the reason and the commit.


### 26 Dec 2026 — Table fixes before the v2 results section (Dhanush)

Presentation only, plus descriptive intervals; no number, threshold or test changes.

- **Ablation 2:**
  - the P2 rows come from `ablation2_rest` (the 1,948 images; main), with all 2,434 as a
    secondary block;
  - the P3 rows are the unseen-editor set (4,800) and are labelled so;
  - the P1 row keeps the rule's label, "no detectable difference", followed by "(CI excludes 0,
    Holm p < 0.05, |Δ| < 2 × SD; semantic-only slightly higher)" (round 2, 26 Dec 2026).
- **New tables, from existing notebook 20 tables:**
  - T3 trace-only (Holm family of 5, the three-part rule);
  - Claims-Edit P7 (descriptive);
  - CP5 faithfulness, with its FAIL;
  - the error breakdown;
  - R3 cost by balance. The balance readings are kept in `reporting/ledger.py`; a test checks
    them against `docs/EXPERIMENT_LOG.md`.
- **Round 2 (26 Dec 2026), captions and labels only:**
  - P5 states that 100 of its 500 DiffSeg30k images are CP4 development images, with the recall
    bound (0.0105); NPR and AIDE on P5 carry the post-hoc mark;
  - T3 discloses the trace-only arm's failed health checks A2 and A3;
  - ablation 5 states that its statistics have no practical threshold;
  - ablation 4 defines the oracle order and names its source run;
  - the CP5 table shows notebook 15 (the pre-registered repair) as the record;
  - the SID-Set row states why it was rerun;
  - the Chameleon caption says the two models are not compared (no pre-registered test).
- **Descriptive CIs, post hoc, computed on CPU** (`tools/extra_cis.py`) with the same bootstrap
  as every other CI (`reporting.stats.bootstrap_ci`, 10,000 resamples, seed 42; image unit, P3
  the BR-Gen source image). Each point value must equal the tables' value, else the tool stops.
  - SIDA-7B's own IoU on P2 / P3;
  - our and SIDA-7B's P3b accuracy and macro F1.
  - No test is added. P3b pooled IoU has no CI: its per-image files store area shares, not
    pixel counts.

### 29 Dec 2026 — localization references after the r14 review: a mark-every-pixel reference, pooled MCC, BR-Gen splits and held-out-editor pixels (post hoc; Dhanush); written before any of these is computed in the repository

**Why.** A three-reviewer review of manuscript r14 (29 Dec 2026) found the following:
- BR-Gen edits are large: about 56% of all pixels are edited.
- A predictor that marks every pixel as edited would therefore score a pooled IoU of about 0.563 on BR-Gen. That is above every system we report, ours included (0.389).
- IoU rewards large marked areas on such data. The Matthews correlation coefficient (MCC) does not.

The reviewers' numbers were computed outside this repository from the saved per-image counts. This amendment fixes how the repository computes them. Any mismatch with the review is reported, and the repository's value stands.

**Status.** Post hoc and descriptive.
- Decided after every localization result and after the review's numbers were known. Labelled "post hoc (29 Dec 2026)" wherever it is reported.
- No test, no Holm family, no decision rule.
- No earlier rule, gate, threshold, number or verdict changes.
- No new inference: only the saved per-image TP / FP / FN / TN at threshold 0.5 are used.

**Definitions** (all pooled over the images of a set, from summed integer counts):
- **IoU** = ΣTP / (ΣTP + ΣFP + ΣFN), as before (`rescore.pooled_iou`).
- **MCC** = (TP·TN − FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN)), from the summed counts. When a factor under the root is 0, MCC is undefined and reported as 0 by convention, with the row marked.
- **Mark-every-pixel reference:** every pixel of every image predicted edited, so TP = edited pixels, FP = unedited pixels, FN = TN = 0. Its IoU is Σ edited pixels / Σ pixels. Its MCC is undefined, hence 0 by the convention above. It is computed on exactly the images of each row it is compared with.
- **Held-out-editor pixels (DiffSeg30k):** the saved `ho_*` counts (`tiled.mask_record`). Positives are the pixels edited by a held-out editor (Glide, Kolors). Negatives are unedited pixels. Pixels edited by a training editor are ignored. The mark-every-pixel reference on these pixels is Σ(ho_tp + ho_fn) / Σ(ho_tp + ho_fn + ho_fp + ho_tn) of the same images.

**Sets.**
- **DiffSeg30k (P2): the 1,948 images outside the CP4 dev hold-out** (main P2 set since 23 Dec 2026), with dev list hash as in `p2rest`. Rows: all, real-photo base, AI-generated base; each on all edited pixels and on held-out-editor pixels.
- **BR-Gen (P3): all 6,000 images.** Rows:
  - all;
  - unseen editors (4,800);
  - clean (the 3,200 ImageNet and Places images of unseen editors);
  - by region (Stuff, Background) within the unseen editors;
  - by source (COCO, ImageNet, Places) within the unseen editors.

**Models** (each from the files its own table already reads, accepted by the same checks):
- **Ours, unified:** seed 42 (main), and seeds 123 and 2026, each per seed with mean ± SD over the three (`rescore_counts_s{seed}_{p2,p3}.csv`).
- **DeepLab v3+ (R2).**
- **TruFor (T1-c):** on the images it scored. Its image count is printed, and paired differences use only the shared images.
- **SIDA-7B (R3):** gated (main) and mask-always (upper bound, "told the image is tampered").
  - Its P3 counts are rebuilt from rounded per-image shares within `r3.REBUILD_TOL`, as in the R3 table. Its MCC is labelled as computed from rebuilt counts.
  - A model whose saved counts lack the held-out split shows PENDING with that reason for the held-out rows.

**Paired differences.** Ours (seed 42) minus each baseline, on pooled IoU and pooled MCC, on the same images. SIDA-7B gated is compared with ours gated, where an image our detector does not call edited shows no mask; this is the pairing of the R3 table (`r3.COMPARISONS`). Every other comparison uses our mask as scored. Details:
- paired bootstrap 95% percentile CI, 10,000 resamples, seed 42 (`stats.paired_bootstrap_diff`);
- image unit on P2, and the BR-Gen source image as cluster on P3, as before;
- descriptive, no p.

**Checks against the review.** The repository's values are compared with the review's and every difference larger than 0.001 is listed:
- mark-every-pixel IoU 0.563 (BR-Gen, all) and 0.367 (DiffSeg30k, 1,948);
- our MCC 0.254 (BR-Gen) and 0.492 (DiffSeg30k);
- DeepLab v3+ MCC 0.160 and 0.548;
- TruFor MCC 0.096 (BR-Gen).

**Where it goes.**
- A new notebook 20 table, `locref` (code in `reporting/locref.py`), built from the same inputs as the existing localization tables, with PENDING where an input is missing.
- No manuscript text changes until the review's PRs 2 and 3 are done.

### 29 Dec 2026 — verifier v2: field-aware rules, a mutation test and filtering-only HR-GT (post hoc; Dhanush); written before any v2 code runs on a report

**Why.** The r14 review (29 Dec 2026, item M2) ran the released `check_claim` and found that it accepts three kinds of false claim:
- "Region E1 covers 68% of the image", when the true area is 3.08%; the 68 matched the noise ratio 0.68;
- a claim that names a non-existent region E9 in its text while citing E1;
- "The image is a real photograph" under the verdict "locally edited".

Rule (b) lets a number match any field of any cited item, identifiers inside the text are ignored, and the report's free-text `limitations` field is never checked.

**Status.** Post hoc, descriptive and CPU only.
- The current verifier stays unchanged as **v1**, and all v1 results stay the main record.
- **v2** is new code (`eviground.explain.verifier_v2`), labelled "post hoc (29 Dec 2026)" wherever it is reported.
- No language-model call is made. v2 runs on the saved first-pass and final reports, so it shows **filtering only**: it cannot show what a retry with v2's error messages would have written.
- No test, no decision rule. No earlier number, rule or verdict changes.

**v2 rules.** All v1 rules (schema, (a), (c), (c'), the limitation-claim rule) are kept. Rule (b) is replaced by (b2) and four rules are added:
1. **(b2) field-aware numbers.**
   - Each number in a claim's text is tied to the field the sentence names, from a fixed cue lexicon:
     - area ("area", "covers", "covering", "of the image");
     - mask confidence ("mask confidence", "confidence of the mask");
     - frequency ("frequency");
     - noise ("noise");
     - attribution mass ("attribution", "evidence mass");
     - branch reliance ("semantic", "trace", "reliance");
     - the probability of a named class ("real", "generated", "edited", with "probability", "confidence" or "score").
   - The number must match that field of a cited item, with v1's tolerances. If no cited item has that field, the claim fails.
   - **Field unclear:** when no cue, or two conflicting cues, sit in the number's clause, v2 does not guess. The number is checked as in v1 (any field of a cited item) and counted as **field unclear**; these counts are reported.
2. **(bbox) box coordinates never match.** `bbox` values are left out of every number check, in (b2) and in the field-unclear fallback.
3. **(ids) identifiers in the text must be cited.** Every `PRED`, `G<n>`, `E<n>` and `A<n>` written in the text must be in the claim's `evidence_ids`, and must exist in the record.
4. **(verdict) no other verdict.** A claim whose text states a verdict ("the image is a real photograph / fully generated / locally edited", and fixed synonyms) different from the record's verdict fails. A statement inside a negated or comparative clause ("not", "no", "low probability of") is not an assertion.
5. **(limits) the `limitations` text is checked.** It must satisfy (b2), (bbox) and (verdict), with every record item counted as cited, and (ids) with "cited" read as "exists in the record". A failing `limitations` field is counted per report, apart from the claims.

The cue lexicon and the verdict patterns are fixed on the development split (below) and frozen in a commit before the evaluation split is read.

**Sample and split.**
- All 1,500 P6 images and their saved reports (`p6_grounded_reports_seed42.jsonl`) with notebook 14's evidence records.
- **Development split (20%):** the 300 images with the lowest SHA-256 of `"42:" + uid`; v2's lexicon and patterns may be written by reading these images' claims only.
- **Evaluation split (80%):** the other 1,200 images. Every v2 result is reported on these only.
- HR-GT uses the unflagged images of the evaluation split, as HR-GT does.

**Inputs (notebook 36, CPU, Dhanush; no pixels).** One export, cap 0.3 CU by balance:
- the 1,500 evidence records as one JSONL;
- per image and region, the share of the region's box inside the true edit mask (`verifier.box_inside_fraction`), and whether a true mask exists;
- the flagged list.

The export must reproduce the hashed CP6 HR-GT of v1, else STOP (no tolerance): grounded final and no-verifier, `checkable_claims` and `wrong_claims`.

**Mutation test.**
- **Base claims:** claims of the evaluation split's final reports that pass both v1 and v2 unmodified.
- Each applicable mutation is made once per base claim, with a seeded choice (seed 42) of the number or identifier changed:
  - **M1 wrong number:** a quoted number is replaced by one that differs from every value of the cited items beyond tolerance (the original × 1.37 + 0.13, rounded to the same decimals, moved on until it matches nothing);
  - **M2 right number, wrong field:** a quoted number is replaced by the value of another field of a cited item (not `bbox`), formatted with the same decimals and differing from the original beyond tolerance;
  - **M3a non-existent identifier:** an identifier in the text is replaced by one not in the record (E9, G9, A9);
  - **M3b uncited identifier:** an identifier in the text is replaced by an existing item the claim does not cite;
  - **M4 changed verdict:** in a claim that states the record's verdict, the verdict phrase is replaced by another class's;
  - **M5 reversed direction:** "high" ↔ "low", "higher" ↔ "lower", "strong" ↔ "weak", "increased" ↔ "decreased", "above" ↔ "below". v2 has no direction rule, so this type is expected to go uncaught; it is reported as such.
- **Reported per type, for v1 and v2:** applicable claims, mutants made, caught (the mutant fails), catch rate with a bootstrap 95% CI (10,000 resamples, seed 42, the image as unit).

**False rejections.**
- Unmodified final-report claims of the evaluation split that pass v1 but fail v2: count, share with its CI, and the split by rule.
- 30 of them drawn at random (seed 42) are listed with v2's reason, for Dhanush to judge each.

**v2 on the saved reports (filtering only).** For the first pass and the final reports of the evaluation split: claims, claims passing v1, claims passing v2, and v2's rejections by rule; `limitations` fields checked and failing; field-unclear numbers and claims.

**HR-GT before and after filtering.** On the unflagged evaluation images, for the final reports (and, beside them, the first pass):
- HR-GT, checkable and wrong claims, with every claim kept, then with only the claims passing v2;
- the right checkable claims lost and the wrong checkable claims removed.

The report's verdict is scored once per report, as in HR-GT, so filtering changes only the region claims.

**Not changed.** v1, its results and the manuscript.

### 29 Dec 2026 — report scores after the r14 review: HR-GT by source, claims per report, recall, a whole-image-box reference, box-inside thresholds, the all-boxes MLLM row and "concentrates" claims (post hoc; Dhanush); written before any of these is computed in the repository

**Why.** The r14 review (point M7) found that the HR-GT row hides what drives it: no counts, no per-source rows, no recall and no simple reference. Everything here is **post hoc and descriptive**: bootstrap 95% CIs only, no new p-values, no language-model call, CPU only. v1 and the CP6 record stay the main result, and the 10% box-inside rule stays the main threshold. Results that go against EviGround are reported in the same tables.

**Sets and reports.**
- **P6:** the 1,474 scorable images: 1,500 minus the 26 SID-Set images with mismatched masks. By source (`part` in notebook 14's P6 index): BR-Gen 400, DiffSeg30k held-out 400, SID-Set tampered 374, real 150, generated 150.
- **Ours:** the grounded final reports as run (v1 verifier), scored as `verifier.hr_gt_counts` scores them:
  - one verdict claim per report;
  - one region claim per cited E box per claim, right when at least 10% of the box lies inside the true edit mask;
  - no mask (real or generated image) counts as nothing inside.
- **Fixed template:** `variants.template_report`, rebuilt from the evidence records and scored the same way, beside ours where stated.
- **Inputs:** notebook 36's export, notebook 14's P6 index, the ablation-5 per-image CSV, and for item 2b notebook 37 below. The local scoring must reproduce the hashed CP6 HR-GT of ours and of the fixed template (`checkable_claims`, `wrong_claims`) exactly, else STOP.

**CIs.** Bootstrap over images, 10,000 resamples, seed 42. A rate is resampled as the ratio of summed counts. A difference between two rows on the same images is paired: the same resampled images for both.

**1. HR-GT by source (final reports).** Per source and in total:
- images, checkable claims, wrong claims, HR-GT;
- verdict errors (wrong verdicts / images) and region errors (wrong region claims / region claims), separately;
- the same for the fixed template.

**2. Claims per report and recall.**
- **Claims per report:** mean and median claims per final report, and region claims per report, by source, for ours and the fixed template.
- **2a. Image-level recall**, on the 874 unflagged edited images (BR-Gen, DiffSeg30k and SID-Set tampered): the share whose report makes at least one right region claim.
- **2b. Region-level recall.**
  - **True edited regions:** the 8-connected components of the true mask with at least 0.1% of the image's pixels. Smaller components are counted and reported, not scored.
  - A true region is **found** when at least one region claim of the report has at least 10% of its box inside that component.
  - **Recall** = found true regions / true regions, pooled, by source; for ours and the fixed template.
  - This needs the masks. **Notebook 37** (CPU only, about 0.02 CU, run by Dhanush) exports, for every E region of every evidence record on those images, the share of its box inside each true component, plus each component's pixel count. It writes no image or mask, and it STOPs unless its per-region whole-mask shares equal notebook 36's.

**3. Whole-image-box reference**, scored exactly like our region claims. A whole-image box is right when the true mask covers at least 10% of the image: `area_fraction` in the P6 index, which equals `verifier.box_inside_fraction` of the whole-image box. It is wrong when there is no mask.
- **3a. Same claims:** each of our region claims is given the whole-image box instead of its own; same images and claim counts; our verdict claims kept.
- **3b. One claim per image:** one whole-image region claim on each of the 1,474 images, with our verdicts.

Reported for each: region claims, wrong, region error, HR-GT, by source, and the paired difference ours − 3a in region error.

**4. Box-inside thresholds.** Region error and HR-GT at 0.25 and 0.5 beside the main 0.10, for ours, the fixed template and reference 3a. **0.10 stays the main result.**

**5. All-boxes MLLM row.** On the 486 scorable images of P6_mllm, from the ablation-5 per-image CSV: the image-shown MLLM scored with all its boxes (`image_baseline_all_boxes`, already computed in notebook 18b and not printed) beside its first-box row and ours on the same images. Each row gives counts, HR-GT, verdict errors and region errors.

**6. "Concentrates" claims** (added after seeing the reviewer's counts: 807 claims, 309 and 48).
- **Claim:** a final-report claim whose text has a word starting "concentrat" (any case) and that cites at least one E region.
- **Comparison:** the summed `attr_mass` of the cited E regions against their summed `area_pct` / 100, as recorded.
- **Counted:** claims; claims whose mass is at or below the area share; claims whose summed mass is 0.00.
- **Sets:**
  - (i) the reviewer's: the 1,200 evaluation-split reports of the verifier-v2 study, final claims passing v2;
  - (ii) the main record: all 1,500 final reports, all final claims (v1).
- Shares are given with CIs.

**Not changed.** v1, every earlier number, the 10% rule as the main threshold, and the manuscript.

### 29 Dec 2026 (later) — report scores, additions: two largest-region templates and paired intervals by source (post hoc; Dhanush); added after seeing the reviewer's numbers for them

**Why.** The independent check of the report scores proposed two simpler references, and gave its values for them, before this text was written. So these rows are **post hoc and added after seeing those numbers**; they are descriptive, with the same bootstrap as the amendment above (images, 10,000 resamples, seed 42, paired where two rows share images).

**Two template references** (from the evidence record, no language model; verdict claims as the fixed template, which equal ours):
- **T-largest:** the fixed template, keeping only one region claim, for the E region with the largest `area_pct` among those with `mask_conf` at or above the verifier threshold (`verifier.TAU_E`, 0.6). Ties go to the first region in record order. An image with no such region gets no region claim.
- **T-same-count (a diagnostic, since it uses our claim counts):** per image, the largest such regions, as many as our final report has region claims. If there are fewer, each missing claim is scored on an empty box (wrong), and their number is reported.

**Reported**, at box-inside thresholds 0.10 (main), 0.25 and 0.50, in total and by source:
- region error, HR-GT and image-level recall of both;
- paired intervals of ours minus each, in region error and HR-GT.

**Also added: paired intervals by source** for ours minus the fixed template and ours minus the whole-image box (3a), in region error and HR-GT.

**Region-level recall** (item 2b) is also given for both new templates once notebook 37 has run.

**Correction to the amendment above** (written 29 Dec 2026, item 2a): it says "the 874 unflagged edited images". The correct number is **1,174**: BR-Gen 400, DiffSeg30k 400 and SID-Set tampered 374. The computed results already used 1,174; only the amendment's text was wrong.

### 30 Dec 2026 — Stage 1 of the pre-submission review: matched TruFor images, per-image localization scores, a polarity-invariant score, gated masks, the false-"edited" rate by tile count and a decimal-exact number check (post hoc; Dhanush); written before any of these is computed in the repository

**Why.** The pre-submission review of r17 (30 Dec 2026) found that some localization comparisons mix image sets, that pooled pixel scores may depend on a few large images, that the masks' gating is unstated, that the false-"edited" rate on SID-Set synthetic images is not examined, and that the number tolerance of the verifier is loose for small values. Everything here is **post hoc and descriptive**:
- bootstrap 95% CIs only: no new p-value, family or decision rule;
- CPU only, from saved per-image files: no training, no inference, no language-model call;
- every earlier number, v1, verifier v2 and the 10% box-inside rule stay as they are;
- results that go against EviGround are reported in the same tables.

**Bootstrap.** 10,000 resamples, seed 42. BR-Gen (P3) is resampled by source image (`cluster`), DiffSeg30k (P2, the 1,948 images outside the CP4 dev hold-out) by image. Differences between two systems on the same images are paired.

**1. TruFor on matched images.** TruFor scored 5,995 of the 6,000 BR-Gen images (five exceed its pixel limit). Every TruFor comparison is given on those 5,995 images:
- pooled IoU and MCC of ours (seed 42), DeepLab v3+, SIDA-7B (both readings), TruFor and mark-every-pixel;
- ours minus TruFor, with the source-clustered interval.

This is done for all of BR-Gen, the unseen editors, the clean subset, each region type and each source. The 6,000-image values of the other systems are kept beside them, labelled.

**2. Per-image scores.** For each system on BR-Gen and DiffSeg30k:
- per-image IoU = TP / (TP + FP + FN), on images where that sum is positive (the others are counted and left out);
- per-image MCC from the image's TP, FP, FN, TN, with an undefined value set to 0 as in the pooled score (counted);
- mean over images with the interval above, and ours minus each baseline on the same images (paired).

**3. What drives the pooled scores (BR-Gen).**
- the share of the pooled pixels in the largest 1%, 5% and 10% of images, and the pixel count per source dataset;
- for ours minus TruFor in pooled MCC, and for ours minus mark-every-pixel in pooled IoU on Stuff edits, the change when each single image is left out; the ten images with the largest changes, named by file;
- the same differences with the images of the largest source dataset (by pixels) left out.

**4. Polarity-invariant score (sensitivity analysis).** For each system and set, applied to all systems alike on the pooled counts:
- MCC_inv = |MCC|, since the complement of a mask has MCC equal to −MCC;
- IoU_inv = the larger of IoU(mask) and IoU(complement), where the complement has TP' = FN, FP' = TN, FN' = TP.

**5. Gated masks.** Our saved masks are ungated: an image whose verdict is not "edited" keeps its mask. The gated reading sets such an image's prediction to no pixel (TP = FP = 0; FN and TN take the edited and unedited pixels). Pooled and per-image IoU and MCC, both readings, BR-Gen and DiffSeg30k, seed 42, with the share of images called edited.

**6. False "edited" rate by tile count (SID-Set, P3b, 6,000 validation images).**
- From the per-image records of the post-freeze P3b run: label, predicted label and number of tiles.
- Counted: real and synthetic images called edited.
- The rate is given by tile-count bin (1, 2-4, 5-8, 9-16, 17 or more), with Wilson 95% intervals and a plot.
- **No aggregation rule is chosen here.** Per-tile scores were not saved, so any alternative to the maximum over tiles needs a new inference run on validation data (Stage 3). No rule is chosen on SID-Set or on any test set.

**7. Decimal-exact number check (verifier, post hoc; v1 stays the main record).**
- **The rule:** a quoted number with d decimals matches a cited value v when v rounded half-up to d decimals equals it. A percentage with d decimals matches when 100·v, or the stored area percent of a cited region, rounded to d decimals equals it. Counts keep the v1 rule.
- **Applied to:**
  - the saved first-pass and final claims of the 1,500 P6 reports: how many v1-accepted claims the rule would reject, and why;
  - the mutation test of the verifier-v2 study: the relative error |x' − x| / |x| of each numeric mutation, and the share caught by v1 and by the decimal-exact rule, by relative-error bin (below 1%, 1-5%, 5-20%, 20-50%, 50% or more). A mutant of a quoted 0 has no relative error: such mutants are counted in their own bucket ("relative error undefined") and reported beside the bins.
- **Graded mutations** (added before computing, after reading the mutation code; same day). The wrong-number mutation (M1) of the verifier-v2 study is built to fall outside v1's tolerance: its generator moves the number until v1 no longer accepts it. Its catch rate is therefore 100% for v1 by construction and says nothing about small errors. So each base claim of that mutation test (evaluation split; final claims that pass v1 and v2 unmodified) that quotes a non-count number gets graded mutants:
  - one quoted number, chosen with a seeded generator (seed 42) and the same for every size, is replaced by q·(1 + r), rounded to the decimals it was quoted with;
  - r ∈ {±0.5%, ±1%, ±2%, ±5%, ±10%, ±20%, ±50%};
  - a mutant that rounds back to q is skipped and counted.
  - Reported per r: mutants, and the share caught by v1 and by the decimal-exact rule, with image-unit bootstrap 95% CIs.

**Checks of text and records (no computation).** Each is answered from the code and run records:
- what the detection score counts and what the CLIP probe predicts;
- which MLLM claims are scored (only claims typed `edited_region`; "all boxes" scores every claim with a box);
- what the claim counts of the verifier-v2 study include;
- what the T4 gate of 1 December failed, from `docs/CHECKPOINTS.md`.

**Not changed.** v1, verifier v2, every earlier number and table, the 10% rule and the manuscript.

### 30 Dec 2026 (afternoon) — Stage 1 follow-up: false-"edited" rate on GenImage by tile count, ours against TruFor by region × source, wording and record checks (post hoc; Dhanush); written before the two new computations

Dhanush accepted Stage 1 after an independent recalculation and asked for these follow-ups. All are post hoc and descriptive (no test, no decision rule).

**1. False "edited" rate on GenImage real images by tile count (final unified model, seed 42, L4).**
- Source: the `false_edited_real` table that notebook 17 stored in `block_s42_p1.json` at run time (`cp4.false_edited`, the pre-specified bins 1, 2-4, 5-9, 10-16, 17+). This table was read before this amendment was written; it is a stored value, not a new computation.
- Notebook 17 appends a copy of every raw real record as a "harmonized" record with the same prediction and tile count, so each raw real image is counted twice. The rates are therefore the raw-real rates. The counts reported are half the stored counts (10,000 raw real images).
- Reported beside it: the CP3 unified model's rates from `docs/CHECKPOINTS.md` (1 tile 0.68% to 17+ 21.64%). Wilson 95% intervals on the halved counts.
- The SID-Set result is re-binned with the same pre-specified bins (from the same per-image P3b records). Its conclusion is limited to SID-Set: all 2,000 synthetic SID-Set images have 16 tiles, so SID-Set cannot test a trend for synthetic images.

**2. Ours against TruFor by region × source (BR-Gen, the four unseen editors: BrushNet, LaMa, MAT, PowerPaint).**
- Six cells: region (Background, Stuff) × source (COCO, ImageNet, Places), on the images TruFor scored.
- Per cell: pooled MCC and per-image mean MCC for ours (seed 42, ungated) and TruFor, and ours − TruFor for both, with paired bootstrap 95% intervals (10,000 resamples, seed 42, clustered by source image).
- Same counts, rules and code path as item 1-2 of the morning amendment (`reporting.review_stage1`).

**3. Labels and record checks (no computation).**
- Every BR-Gen subset is labelled with its scope: "four unseen editors" (4,800 images; 2,400 per region) or "all five editors" (6,000; 3,000 per region). The 2,400 Stuff images are not "all" Stuff images.
- The source shares (Places 44.0%, COCO 32.6%, ImageNet 23.4%) are shares of all pixels of the 6,000 images, not of edited pixels.
- The 5 images TruFor did not score are named from the files.
- T4 gate: whether the detection model's P1 score on the L4 (0.7825) and on the T4 (0.719) used the same 20,000 images, from the run records (the cached P1 tar, its manifest and its SHA-256).
- Number check wording: "almost none" for errors of 1% or less; about 35% at 2%; 216 of 226 missed at +50% for values of 0.02 or less; the near-complete catch of the study's M1 mutants covers only large mutations.
- OpenSDI reference: pages 4291-4301 from the official dataset card.

**Not changed.** v1, every earlier number and rule, the manuscript.

### 30 Dec 2026 — Stage 2: OpenSDID confirmation, plan (pre-registered before any OpenSDID image is scored; Dhanush)

**Status.** Written before any OpenSDID image is scored by any system. The scoring run is Stage 3d, which needs its own estimate and a cap approved by Dhanush. Nothing here is tuned on OpenSDID, and every result is reported whichever way it goes.

**Data and the checks already made** (30 Dec 2026, on a sample, no model run):
- **Dataset:** OpenSDID test set, `nebula/OpenSDI_test` on Hugging Face (revision `7e233eaf98fc`), 100,000 rows: five generators (SD1.5, SD2.1, SDXL, SD3, Flux.1) × 20,000. Licence CC BY-SA 4.0 ("for academic use"). The real photographs come from megalith-10m (Flickr images marked no known copyright restrictions, US Government work, CC0 or Public Domain Mark).
- **Structure (all 100,000 keys and the parquet footers read):** per generator, 5,000 `partial/<gen>/fake` (locally edited), 5,000 `partial/<gen>/real` (their source photos, same id), 5,000 `entire/<gen>/fake` (fully generated) and 5,000 `entire/<gen>/real`. SD1.5 has 4,000 rows with bare keys instead of 2,000 entire fakes and 2,000 entire reals. These bare rows are not used, because their type is not stated.
- **Masks present:** each generator has exactly 5,000 non-null masks, the number of its partial fakes. In a seeded sample, all 60 masked rows read from the parquet were `partial/*/fake`; all 40 partial fakes had a mask; no entire fake or real image had one.
- **Polarity:** white (> 127) = edited. Checked visually on 3 images (the masks cover the inserted objects) and on 60 masks, whose edited share ranges from 1.0% to 89.1%.
- **Format:** masks are PNG, 8-bit grey, with soft edges; at most 1.5% of a mask's pixels lie strictly between 10 and 245. They are binarized at > 127. Mask size equals image size in every sampled row. The edited images are JPEG.
- **Partial edits separable from fully generated images:** yes, by the key prefix (`partial/` or `entire/`), which agrees with mask presence.
- **Image sizes:** 504 to 1,264 px per side in the sample (for example 1024 × 683, 1168 × 880). All are far below TruFor's measured pixel limit (5,898,240 pixels), so no image is skipped or downscaled for TruFor.

**Which editors are new to our model.** Our localization training editors (DiffSeg30k, `data/inpaint.TRAINING_EDITORS`) are SDXL, FLUX, SD 3.5, SD 2, HunyuanDiT and Kandinsky 2.2.
- **SD1.5 is the only OpenSDID editor outside our training set.**
- SD2.1 and SD3 are related versions of training editors (SD 2, SD 3.5), not the same models.
- SDXL and FLUX are training editors.
- GenImage SD v1.4, a whole-image generator in our training data, is SD1.5's direct predecessor.
- The paper states all of this, and reports SD1.5 apart from the other four.

**Frozen sample** (built by a CPU step before any scoring; Stage 3d prepares it):
- **Images:** per generator, 300 partial fakes (primary set: 1,500 in total), plus 100 entire fakes and 100 partial reals (verdict and false-edit secondaries: 1,000 in total). Total 2,500.
- **Selection:** within each generator × type, the images with the lowest SHA-256 of `"42:" + key`, taken in that order after the exclusions below until the quota is met.
- **Exclusions, applied in this order:**
  1. bare SD1.5 keys;
  2. a partial fake whose binarized mask has 0 edited pixels or edits the whole image;
  3. a near-duplicate of any image of our training index: pHash Hamming distance ≤ 6 (CP1's rule, `hashing.NEAR_DUP_PRIMARY`), using the training index's stored pHashes.
  - Each exclusion is counted and reported.
- **Why this size:** on BR-Gen, a paired pooled-MCC difference on 1,600 images from 400 source images had a 95% CI half-width of about 0.04 to 0.05. With 1,500 partial edits, mostly from distinct source photos, the expected half-width is about 0.03 to 0.04, enough to separate a difference of 0.05 from 0. Per generator (300 images) it is about 0.07, so the per-generator results are descriptive. This is a planning approximation from BR-Gen, not a power analysis.
- **Clusters:** the source-photo id (the file stem, shared by a partial fake, its partial real and the same photo edited by another generator; 4,094 ids recur across generators). Every interval is clustered by it.
- **The frozen list is committed before scoring:** key, generator, type, cluster id, SHA-256 of the image bytes and of the mask bytes, the mask's edited share, and the exclusion counts. No pixels are committed.

**Systems and fixed settings** (fixed now; blob hashes at `main`):
- **EviGround:** unified seed 42, the final checkpoint (`48df4d47ee07…`). Tiling and the edit threshold 0.5 (`configs/base.yaml` `beedb8920c3a`), L4 bf16. Masks ungated as in the main tables, with the gated reading as a secondary.
- **TruFor:** released weights, run as in Tranche 1 on the whole image, threshold 0.5.
- **Reports, all from the same evidence records:**
  - **default:** the largest-region template (`report_scores.largest_rows`, one region claim for the largest E region with `mask_conf` ≥ `TAU_E` = 0.6; `report_scores.py` `aaf6dc4e8ab4`);
  - **compared with it:** the language model with verifier v1 (Qwen2.5-7B-Instruct-AWQ at revision `b25037543e93`, temperature 0; `prompts.py` `4d833e1a4422`, `llm.py` `d044f9acf7cc`, `verifier.py` `eee71d60d733` with ABS_TOL 0.01, REL_TOL 0.02, PCT_TOL 1.0, TAU_E 0.6), and the original template (`variants.template_report`, `variants.py` `123704df9c19`);
  - the evidence records come from `evidence.py` `b1a635b9da25`.
- **HR-GT:** the 10% box rule (`BOX_INSIDE_MIN` = 0.10) is the main threshold, with 0.25 and 0.5 secondary, as before.

**Primary outcome.** Pooled MCC on the 1,500 partial fakes, EviGround − TruFor, with a paired bootstrap 95% CI (10,000 resamples, seed 42, clustered by source-photo id). **"Confirmed" only if the lower bound is above 0.** Otherwise the paper says the BR-Gen MCC lead was not confirmed on OpenSDID.

**Required secondary outcomes** (descriptive; no test):
- per-image mean MCC (an undefined MCC counts as 0);
- pooled and per-image IoU;
- the mark-every-pixel IoU;
- all of these per generator, with SD1.5 apart;
- ours gated;
- on the reports, HR-GT of the three report systems on the partial fakes, and the verdict accuracy on all 2,500 images (partial fakes, entire fakes and partial reals).
- **If pooled and per-image MCC disagree** (opposite signs, or one CI excludes 0 and the other does not), both go into the abstract.

**Not allowed.** No threshold, rule, prompt, checkpoint or sample change after any OpenSDID score is seen. If the run fails part-way, it resumes on the same frozen list.

#### Additions to the Stage 2 plan (Dhanush, 30 Dec 2026; still before any OpenSDID image is scored)

**A1. Report comparison, declared now.**
- **Main report outcome:** region error at the 10% rule on the 1,500 partial fakes, defined as wrong region claims / checkable region claims (`verifier.hr_gt_counts` rules).
- **Comparison:** the largest-region template minus the language model (with verifier v1), as a difference of ratios with a paired bootstrap 95% CI (10,000 resamples, seed 42, clustered by source-photo id).
- **"Template advantage confirmed"** only if the CI is below 0.
- **Also reported for all three report systems** (largest-region template, language model, original template), because the template makes fewer claims:
  - HR-GT (verdict plus region claims);
  - image recall: the share of partial fakes with at least one region claim whose box has ≥ 10% inside the true mask;
  - region recall: true regions found by a region claim with ≥ 10% of its box inside, where true regions are the 8-connected mask components with at least 0.1% of the image's pixels (notebook 37's definitions).

**A2. Secondary localization systems.**
- **Systems:** DeepLab v3+ (our R2 checkpoint), RADAR and Mesorch.
- **Same frozen images and the same metrics** as ours and TruFor: pooled and per-image MCC and IoU, the mark-every-pixel reference, per generator.
- **When they run:** DeepLab v3+ runs in the Stage 3d session if it fits that cap. RADAR and Mesorch run in Stage 3b, with their own cap.
- **Overlap statement:**
  - DeepLab v3+ was trained on our training split, so it shares our training editors (SDXL, FLUX, SD 3.5, SD 2, HunyuanDiT, Kandinsky 2.2).
  - RADAR's and Mesorch's training data (editors and photo sources) are listed from their papers and repositories before Stage 3b, together with any overlap with OpenSDID's editors or with megalith-10m photos.
- **If any secondary system beats us:** a higher pooled MCC than ours, with its paired 95% CI excluding 0, or a higher point estimate described as such. The text says so.

**A3. What the editors changed outside the mask (CPU, before scoring).**
- **Pairs:** each sampled partial fake against its partial real (same id and generator). A pair counts as aligned when the two images have the same size; otherwise it is counted as "not aligned" and skipped.
- **Measured** on luminance Y (0-255):
  - the mean |ΔY| inside the binarized mask;
  - the mean |ΔY| outside it;
  - the share of outside pixels with |ΔY| > 8.
- **Reported per generator.**
- **Rule fixed now:** if the median outside share exceeds 0.5 for a generator, the paper states that this generator also regenerated the area outside the mask, and that localization there measures the mask against a regenerated background.
- **The primary outcome does not change.**

**A4. File format.**
- **Reported** by class (partial fake, entire fake, partial real) and generator: file format, JPEG quality (estimated from the quantization tables, `imageinfo.jpeg_quality`), file size and image size.
- **If real and fake files differ** (a different format share, or median JPEG quality differing by 5 or more), verdict accuracy is labelled "possibly affected by file format".

**A5. Source photos.**
- **Each source photo is used at most once** among the 500 partial reals: the selection goes in SHA-256 order and skips a photo id already taken.
- **Reported:** how many source photos recur across generators among the 1,500 partial fakes (intervals stay clustered by photo).

**A6. Per-tile scores.**
- **Saved:** the per-tile class probabilities and the tile positions, in this run and in the precision check (Stage 3P).
- **Max over tiles stays the main image rule.** No other rule is chosen on OpenSDID.
- **Limitation:** the rise in false "edited" calls with tile count (GenImage real images: 1.69% at 1 tile to 22.22% at 17 or more) is stated as a limitation.

**Order.** This plan PR is merged, then the CPU freeze runs and the frozen list (with A3, A4 and A5) is committed. Only then is any OpenSDID image scored.

### 30 Dec 2026 (evening) — after the precision check: the record, a cause test for the bf16/fp32 gap, and TruFor on the 5 skipped BR-Gen images (post hoc; Dhanush); written before the cause test runs

**Record of the precision check (Stage 3P, notebook 39, L4).** The verdict stays **STOP**. Its limit (0.01) and its images do not change.
- **Pooled IoU, unified model, T4-parity sample (600):** bf16 0.4247, fp32 0.4245 (−0.0002); verdicts agree on 97.7%.
- **Mean P1 accuracy, unified model, P1 subset (512):** bf16 0.8848, fp32 0.8652 (**−0.0195**); verdicts agree on 93.0%.
- **Mean P1 accuracy, detection model, same 512:** bf16 0.7891, fp32 0.7148 (**−0.0742**); verdicts agree on 92.0%.
- **Direction:** on generated images, fp32 lowers P(generated) for 243 of 256 (detection model) and 212 of 256 (unified model). 40 of the detection model's 41 changed verdicts go from "generated" to "real". Real images show no consistent shift.
- **Result file:** `runs/checkpoints/precision_check_seed42.json`, SHA-256 `054aa2e05efb432e73c575cba2c1fb68f1285f87fdba4fb4152a8af5a3c05514`.
- **Main record:** bf16 stays the main record. Both models were trained under bf16 autocast (`configs/base.yaml` `precision: bf16`).
- **Compute:** 1.05 CU by balance (34.64 → 33.59, Dhanush), and 0.709 CU by the notebook's own rate count (cap 1.0). Both are recorded.

**Budget rule (from now on).** Every cap is counted by balance. A new notebook stops itself with **0.4 CU to spare**: it stops when its use reaches the cap minus 0.4.
- **Estimating balance use inside a notebook:** the notebook cannot read the balance. It multiplies its rate count by notebook 39's measured ratio, 1.05 / 0.709 = **1.48**.

**Hypothesis (not a finding).** `ForensicViews` runs inside the outer autocast, so its SRM `conv2d` and DCT `matmul` run in bf16.
- **A separate CPU check on 4 sample photos, not in the repository:** the rounding error was 15-21% of the noise-view signal in bf16 and 2-3% in fp16. For the frequency view it was 6-9% in bf16 and about 1% in fp16.

**Cause test (one L4 session, combined cap 1.5 CU by balance with the TruFor step below; it stops at 1.1).** The cap was raised from 1.2 by Dhanush before the run.
- **Images:** the same 512 P1 images as notebook 39 (list `0839e114fe75…`, P1 tar `b9d659ed5f4e…`), both final models.
- **Four settings:**
  1. bf16 views + bf16 network (notebook 39's bf16 record);
  2. fp32 views + fp32 network (notebook 39's fp32 record);
  3. fp32 views + bf16 network (new);
  4. **bf16 views + fp32 network (new, the key setting).**
- **The switch is evaluation-only.** It is an attribute of `ForensicViews` that runs the views at a fixed precision inside their own autocast, whatever the outer one is. Left unset (the default), the code path is unchanged and bit-identical. A test proves this.
- **Reproduction first.** Before the new settings run, the session re-scores images in the two stored settings.
  - **Setting 1 (bf16):** all 512 images, in list order. The tiled evaluator batches 32 tiles across images, so re-scoring a few images would batch differently from notebook 39, and in bf16 that alone can move a probability by more than 0.01.
  - **Setting 2 (fp32):** 8 images per model (the first 4 generated and the first 4 real of the list).
  - **Pass:** each re-scored image has the stored verdict, and its class probabilities are within 0.01 of the stored ones.
  - **Otherwise:** the session saves the differences, writes the compute record and releases the runtime. No new setting runs.
- **Saving:** each model's finished settings are written to Drive as soon as they are done. The full cause-test result is written before TruFor starts, and TruFor then updates the file. A TruFor error is recorded as "failed: <reason>", and it does not block the saving, the compute record or the release.
- **Reported per model and setting:**
  - mean P1 accuracy (the mean over generators of per-generator accuracy, as notebook 39);
  - generated recall;
  - the number of changed verdicts against the bf16 record;
  - verdict agreement with the bf16 record;
  - and the same per generator.
- **How the four settings are read** (fixed before the run; each model is judged separately):
  - **"The views explain the drop"** needs both of these:
    - setting 4 (bf16 views, fp32 network) stays within 0.01 of the bf16 record;
    - setting 3 (fp32 views, bf16 network) falls to within 0.01 of the full fp32 record.
  - **"Partly explained"** means exactly one of the two holds.
  - **"Cause not established"** means neither holds.
  - Each reading is reported with its numbers.
- **PASS rule (for adopting the fix; unchanged):** in the key setting (4), mean P1 accuracy is within 0.01 of the bf16 record for **both** models.
- **If PASS:** a PR makes the bf16 view computation an explicit, fixed preprocessing step, independent of the outer autocast. The current bf16 path stays bit-identical, with a test that proves it. The views are then compared on L4, T4 and CPU; no GPU time is used for this without a cap from Dhanush.
- **If FAIL:** the four settings are reported. If they do not explain the drop, the record says "cause not established", and no other variant is tried.
- **Either way:** the report says whether the result fits the failed T4 parity gate (fp16, 0.719).

**TruFor on the 5 BR-Gen images it skipped for size (Stage 3a)** runs in the same session, after the cause test, and only if what remains before the 1.1 CU stop allows it. These are `n03666591_1674_stuff.png` from all five editors.
- **Method:** each image is downscaled (Lanczos, aspect kept) to fit TruFor's measured pixel limit, and its map is resized back.
- **Labelling:** the results are labelled "downscaled" and reported beside the 5,995, not merged with them.

**OpenSDID waits.** No OpenSDID image is scored until Dhanush has checked the cause-test table.
- **Freeze:** the CPU freeze (notebook 40) may run, and its frozen list may be committed.
- **Before scoring:** an fp32 sensitivity pass is added to this plan and to notebook 41 after the cause test is approved. It covers primary pooled MCC, per-image MCC and verdict accuracy by class.
  - bf16 decides the primary outcome.
  - If the primary conclusion differs in fp32, the abstract says so.
- **Cap:** OpenSDID's cap stays 3.5 CU. If its estimate plus 0.4 does not fit, Dhanush is told before scoring.

**Rules for the r19 text (recorded now, applied later).**
- **Precision:** state the precision used for training and for testing, and that the model's detection results depend on it.
- **fp32 results:** report the full fp32 results, including the per-generator losses, whatever the cause test shows.
- **Detection claims:** do not claim a detection lead over NPR or AIDE, or on Chameleon, unless it holds in both bf16 and fp32.
### 30 Dec 2026 (night) — OpenSDID after the freeze, before any scoring: the A3 limit, its cause, and a correction to the Stage 2 data description (Dhanush)

**Unchanged:** the sample (frozen list `edd1f1e709c7…`), the primary outcome, and the original A3 result.

**A3 limit.**
- **Aligned pairs:** only 231 of the 1,500 sampled partial fakes have an aligned real image (flux 21, sd15 13, sd2 53, sd3 88, sdxl 56).
- **What can be claimed:** "the area outside the mask was not regenerated" holds only for these 231 pairs. The paper gives this count.

**Why the other 1,269 pairs are not aligned** (CPU diagnosis, `tools/opensdid_a3_diagnosis.py`, reading the pinned dataset; no pixel kept):

| Reason | Pairs |
|---|---|
| No partial real with the same photo id under any generator | **1,269** |
| Fake and real images of different sizes | 0 |
| Mask and fake image of different sizes | 0 |

- **The cause is the dataset, not resizing.** OpenSDID's partial reals are mostly not the source photos of its partial fakes. Of 5,000 partial-fake ids per generator, only some have a partial real with the same id: flux 427, sd15 281, sd2 968, sd3 1,463, sdxl 955 (4,094 of 25,000 in all). The Stage 2 plan's description, "5,000 `partial/<gen>/real` (their source photos, same id)", is therefore wrong for about 84% of the partial images. This is corrected here.
- **Masks:** all 1,500 sampled masks (8-bit grey PNG) have exactly the size of their image. Scoring is not affected.
- **No supplementary A3.** A resize-based A3 was to be proposed only if the cause were a resize, and it is not. The 1,269 fakes have no counterpart image to compare with, so A3 stays as measured, on 231 pairs.

**What this means for the other outcomes** (no change to any rule):
- **Partial reals:** the 500 partial reals in the sample are real photographs, as before, but mostly not the sources of the sampled fakes. They serve the verdict-accuracy and false-edit secondaries, as planned; nothing paired them with the fakes.
- **Clusters:** clusters stay the photo id. With 1,500 distinct photos among the partial fakes (A5), the clustered bootstrap is effectively per image for the primary outcome.

### 30 Dec 2026 (night) — result of the precision cause test (notebook 43; read by the rules fixed before the run)

**Run:** notebook 43, L4, main `1cae5b3`. Result file `runs/checkpoints/precision_cause_seed42.json`, SHA-256 `353954a7379a177c86ad243d58e2fc75cd13a9598fd08e402cd8f459308bbc4a`. It did not stop early.

**Reproduction: passed.**
- **Setting 1 (bf16), all 512 images:** every verdict identical to notebook 39, and the largest probability change is 0 for both models.
- **Setting 2 (fp32), 8 images:** the largest change is 9.3e-05 (unified) and 3.9e-06 (detection).

**Four settings, 512 P1 images.** Accuracy is the mean over generators; recall is generated recall; "changed" and "agreement" are against the bf16 record.

| Model | Setting (views / network) | Mean P1 accuracy | Generated recall | Changed | Agreement |
|---|---|---|---|---|---|
| unified | 1: bf16 / bf16 (record) | 0.8848 | 0.7969 | 0 | 1.0000 |
| unified | 2: fp32 / fp32 | 0.8652 | 0.7461 | 36 | 0.9297 |
| unified | 3: fp32 / bf16 | 0.8613 | 0.7383 | 36 | 0.9297 |
| unified | **4: bf16 / fp32** | **0.8867** | 0.7969 | 4 | 0.9922 |
| detection | 1: bf16 / bf16 (record) | 0.7891 | 0.5898 | 0 | 1.0000 |
| detection | 2: fp32 / fp32 | 0.7148 | 0.4375 | 41 | 0.9199 |
| detection | 3: fp32 / bf16 | 0.7168 | 0.4414 | 42 | 0.9180 |
| detection | **4: bf16 / fp32** | **0.7832** | 0.5781 | 3 | 0.9941 |

**Reading (pre-registered rules):**
- **Unified: "the views explain the drop."** Setting 4 − bf16 is +0.0020, and setting 3 − fp32 is −0.0039.
- **Detection: "the views explain the drop."** Setting 4 − bf16 is −0.0059, and setting 3 − fp32 is +0.0020.
- **What this shows:** the precision of the forensic views (SRM convolution and block DCT) accounts for the gap. The precision of the network does not.

**PASS rule for adopting the fix: PASS.** Setting 4 is within 0.01 of the bf16 record for both models (+0.0020 and −0.0059).

**Fit with the failed T4 parity gate (fp16, detection P1 0.719 against the 0.721 limit): consistent, not proven.**
- Under fp16 autocast the views carry much less rounding than in bf16 (the separate 4-photo CPU check: 2-3% against 15-21% of the noise-view signal). So the T4 run is expected to behave like fp32 views.
- 0.719 lies next to settings 2 and 3 (0.715, 0.717) and well below the bf16 record (0.789 on these 512, 0.7825 on all of P1). This was not tested directly.

**What follows (Dhanush's rules of 30 Dec 2026):**
- **bf16 stays the main record.** The full fp32 results, with the per-generator losses, are reported in r19.
- **No detection lead over NPR or AIDE, or on Chameleon, is claimed** unless it holds in both bf16 and fp32.
- **The fix (a fixed bf16 view step, independent of the outer autocast) comes in its own PR.** The current bf16 path stays bit-identical.

**TruFor on the 5 BR-Gen images it skipped for size (Stage 3a; "downscaled", reported beside the 5,995, not merged).**
- **Images:** `n03666591_1674_stuff.png` from five editors, each 2,480 × 2,480. Each was downscaled by 0.9793 to fit TruFor's pixel limit of 5,898,240 (L4), and its map resized back.
- **True edited share:** 0.855 of the image (a "stuff" edit).

| Editor | Verdict | P(edited) | Pixel IoU | Pixel F1 | Predicted share |
|---|---|---|---|---|---|
| BrushNet | edited | 0.941 | 0.0021 | 0.0043 | 0.135 |
| LaMa | real | 0.338 | 0.0002 | 0.0004 | 0.033 |
| MAT | edited | 0.514 | 0.0002 | 0.0003 | 0.125 |
| PowerPaint | edited | 0.985 | 0.0001 | 0.0003 | 0.108 |
| SDXL | real | 0.140 | 0.0000 | 0.0001 | 0.018 |

- **Verdicts:** 3 of 5 are "edited".
- **Localization:** TruFor marks 3% to 14% of each image, and almost none of those pixels fall inside the true edited region (pixel IoU at most 0.0021). On these "stuff" edits the editor replaced the background, so TruFor's marks miss it. This fits the polarity issue already recorded in Stage 1.
- **Not saved:** TP/FP/FN/TN counts (the notebook kept only per-image metrics). These 5 can therefore not be pooled into an MCC; they are reported per image.

**Compute.**
- **By balance:** 0.34 CU (33.58 → 33.24, Dhanush).
- **By rate:** 0.646 CU (0.236 h).
- **The notebook's own estimate:** 0.956 by balance, using the 1.48 factor.
- **Note:** the balance fell by less than the rate count, so 1.48 overstated this run. The 33.24 reading may also lag.
### 30 Dec 2026 (night, after the cause test) — OpenSDID scoring: gate, full-fp32 sensitivity pass, view check, order, saving and cap (Dhanush); written before any OpenSDID image is scored

**Status.** The cause test (notebook 43) was approved, and its PASS accepted. bf16 stays the main record. Retraining (E2) is dropped. Nothing here changes the frozen list, the primary outcome or any threshold.

**Gate (replaces "notebook 41 stops if notebook 39 says STOP"):** notebook 41 runs only if both hold:
- notebook 39's STOP is on record (`precision_check_seed42.json` `054aa2e0…`, verdict `stop: true`);
- `precision_cause_seed42.json` (`353954a7…`) says PASS.

Neither result file is edited.

**Full-fp32 sensitivity pass.**
- **Settings:** the network runs in fp32 and the views are set to fp32 explicitly (`eval_precision = "fp32"`). After the fix (#240), `set_amp_dtype('fp32')` alone keeps bf16 views, so it is not enough.
- **Recorded:** every record and result carries both precisions (network, views).
- **Outputs, on the same frozen images:**
  - the pooled-MCC difference to TruFor, with its paired 95% CI clustered by photo id;
  - per-image MCC;
  - verdict accuracy by class.
- **bf16 decides the primary outcome.** If the primary conclusion differs in fp32, the abstract says so.
- **The reports are not re-run in fp32**, and the paper states this.

**View check on the L4, before scoring.**
- **Gate:** on a few frozen images, the fixed bf16 views must be bit-identical to the views inherited under a bf16 autocast. If they are not, the run stops.
- **For information only:** the CPU-to-L4 difference of the views on the same images is recorded.

**Order:**
1. ours in bf16;
2. TruFor;
3. ours in full fp32;
4. the evidence bundles;
5. DeepLab v3+, only if it fits.

The TruFor step for the 5 BR-Gen images is removed here, since notebook 43 did it.

**Saving.**
- Each system's results are written to Drive as soon as that system finishes. Our scores are also written during the run.
- The compute record is always written, and the runtime always released.
- A DeepLab error does not affect the rest.
- A restart resumes on the same frozen list. Results made from another list are refused.

**Cap.**
- **Amount:** **4.6 CU** by balance for OpenSDID, with notebooks 40, 41 and 42 together (raised from 3.5 by Dhanush on 30 Dec 2026 after the estimate: notebook 41 about 3.5 and notebook 42 about 1.2 by the cautious factor). Each notebook stops with 0.4 CU to spare.
- **What counts:** notebook 40's 0.01 counts; notebook 43's 0.34 does not.
- **Estimate inside a notebook:** rate × 1.48 is kept as the cautious estimate.

**Config hash.**
- **Old:** the Stage 2 plan fixed `configs/base.yaml` at `beedb8920c3a`.
- **New:** #240 adds `model.view_precision: bf16`, which gives blob `7ffac960c017` (`7ffac960c0172e5467bb0d0debb2ead84516004d`).
- **Reason:** the forensic views are computed in bf16 whatever the outer autocast is (the cause test's fix).
- **Effect:** on an L4 in bf16 the views, and so the bf16 scores, are bit-identical under either hash. #240's tests show this on CPU, and the view check above shows it on the L4.

**Rules for r19 (recorded now).**
- Write "the precision of the forensic views accounts for the gap".
- For the T4 parity gate, write "consistent with", never "caused by".

### 31 Dec 2026 — result of the OpenSDID scoring (notebook 41, run 30 Dec; read by the rules fixed before the run)

**Run:** notebook 41, L4, main `eddda2e`. Result `runs/opensdid/opensdid_scoring_seed42.json`, SHA-256 `07b60e7fda6955592fde1a9c4a6c6d0b9934fdfbf787277cca74caf93b20c750`.
- **Inputs:** frozen list `edd1f1e709c7…`, tar `8e96c5c920ea…`, unified seed 42 `48df4d47ee07…`, TruFor at commit `ae54475df6f4` with weights `953f1f7eda0d…`. The gate passed: notebook 39's STOP (`054aa2e0…`) and notebook 43's PASS (`353954a7…`).
- **Per-image files** (SHA-256 checked against the result):
  - `opensdid_ours_bf16_seed42.jsonl` `0da356f7ee35…` (2,500 images; network bf16, views bf16);
  - `opensdid_ours_fp32_seed42.jsonl` `574a36a48374…` (2,500 images; network fp32, views fp32);
  - `opensdid_trufor.jsonl` `ef039f2d8036…` (the 1,500 partial fakes).
- **Checked again on CPU (Claude, 31 Dec):** every record is on the frozen list and every number below was recomputed from these files. A second MCC written separately agrees and the bootstrap CIs agree to 4 decimals.
- **View check on the L4: passed.** Fixed bf16 views were bit-identical to inherited bf16 views (4 images). For information: the largest CPU-to-L4 difference was 0.33 on the noise view and 0.38 on the frequency view.
- **Stopped at the cap during the bundles.** Ours bf16, TruFor and ours fp32 finished. The bundles stopped part-way and DeepLab v3+ (A2) did not run. The reports (notebook 42) have not run.

**Primary outcome: confirmed.** Pooled MCC on the 1,500 partial fakes, ours − TruFor, paired bootstrap 95% CI (10,000 resamples, seed 42, clustered by photo id):

| Precision | Ours | TruFor | Ours − TruFor [95% CI] |
|---|---|---|---|
| **bf16 (decides)** | 0.3795 | 0.1992 | **+0.1803 [0.1489, 0.2119]** |
| full fp32 (sensitivity) | 0.3739 | 0.1992 | +0.1747 [0.1437, 0.2059] |

- **The lower bound is above 0 in bf16**, so the BR-Gen MCC lead is confirmed on OpenSDID. It also holds in full fp32, as the r19 rule requires for any lead.
- **Pooled and per-image MCC agree** (both positive, both CIs exclude 0), so the disagreement rule does not apply.

**Required secondary outcomes** (descriptive; no test). Pooled / per-image, on the partial fakes; undefined per-image MCC counts as 0.

| Set (images) | System | Pooled IoU | Pooled MCC | Per-image IoU | Per-image MCC |
|---|---|---|---|---|---|
| All five (1,500) | mark every pixel | 0.1757 | 0 | 0.1764 | 0 |
| | ours bf16 | 0.2761 | 0.3795 | 0.2323 | 0.2854 |
| | ours bf16 gated | 0.2717 | 0.3778 | 0.2185 | 0.2592 |
| | ours fp32 | 0.2542 | 0.3739 | 0.2113 | 0.2675 |
| | ours fp32 gated | 0.2478 | 0.3700 | 0.1941 | 0.2352 |
| | TruFor | 0.1359 | 0.1992 | 0.1560 | 0.1643 |
| SD1.5 apart (300) | mark every pixel | 0.1773 | 0 | 0.1770 | 0 |
| | ours bf16 | 0.2446 | 0.3445 | 0.1968 | 0.2468 |
| | ours fp32 | 0.2214 | 0.3373 | 0.1806 | 0.2361 |
| | TruFor | 0.1264 | 0.1972 | 0.1329 | 0.1403 |
| Other four (1,200) | ours bf16 | 0.2839 | 0.3880 | 0.2411 | 0.2951 |
| | ours fp32 | 0.2623 | 0.3828 | 0.2189 | 0.2753 |
| | TruFor | 0.1382 | 0.1998 | 0.1618 | 0.1703 |

Per generator (300 each), bf16 ours / TruFor / mark every pixel:

| Generator | Pooled MCC (ours / TruFor) | Pooled IoU (ours / TruFor / mark all) | Per-image IoU (ours / TruFor) | Per-image MCC (ours / TruFor) |
|---|---|---|---|---|
| FLUX | 0.2717 / 0.2259 | 0.1804 / 0.1681 / 0.1717 | **0.1574 / 0.1825** | 0.2038 / 0.1939 |
| SD1.5 | 0.3445 / 0.1972 | 0.2446 / 0.1264 / 0.1773 | 0.1968 / 0.1329 | 0.2468 / 0.1403 |
| SD2.1 | 0.3918 / 0.1261 | 0.2829 / 0.0894 / 0.1990 | 0.2408 / 0.1225 | 0.2908 / 0.1185 |
| SD3 | 0.4848 / 0.2471 | 0.3867 / 0.1660 / 0.1657 | 0.3362 / 0.2069 | 0.3979 / 0.2262 |
| SDXL | 0.3909 / 0.2021 | 0.2777 / 0.1343 / 0.1649 | 0.2302 / 0.1354 | 0.2877 / 0.1425 |

- **FLUX is the weak case.** Our pooled IoU (0.180) is barely above marking every pixel (0.172) and TruFor's per-image IoU is above ours (0.183 against 0.157). Our pooled MCC is still higher (0.272 against 0.226). These are point estimates; no per-generator CI was planned.
- **SD1.5, the one editor outside our training set,** shows the lead as well (pooled MCC 0.345 against 0.197).
- **Gating by our own verdict** costs little pooled (0.3795 → 0.3778) and more per image (0.2854 → 0.2592), because the 441 partial fakes we call "real" lose their masks.

**Verdict accuracy, ours, all 2,500 images.** A4 found no format difference between real and fake files (all JPEG; median quality 85-88), so no "possibly affected by file format" label applies.

| Precision | Edited (1,500) | Generated (500) | Real (500) |
|---|---|---|---|
| bf16 | 0.6913 | 0.2340 | 0.7360 |
| full fp32 | 0.6213 | 0.2120 | 0.8240 |

- **bf16 confusion** (rows true, columns predicted): edited → 1,037 edited, 441 real, 22 generated; generated → 117 generated, 371 edited, 12 real; real → 368 real, 130 edited, 2 generated.
- **Generated accuracy by generator (bf16):** FLUX 0.33, SD1.5 0.64, SD2.1 0.14, SD3 0.04, SDXL 0.02. The entire fakes are mostly called "edited", not "real".
- **Post hoc reading (not pre-registered):** 488 of the 500 entire fakes (97.6%) are called either edited or generated.
- **Precision moves the verdicts, not the localization:** 259 verdicts (10.4%) change between bf16 and fp32. fp32 calls more images real: 124 partial fakes are right only in bf16 and 51 partial reals are right only in fp32.

**Not yet available:** the bundles are incomplete, DeepLab v3+ (A2) did not run and the reports and region truth (notebook 42, A1) have not run. RADAR and Mesorch belong to Stage 3b.

**Compute.**
- **By balance:** 2.73 CU (33.24 → 30.51, Dhanush).
- **By rate:** 2.898 CU (1.058 h on the L4), a balance-to-rate ratio of 0.94.
- **The notebook's own count** (rate × 1.48) reached 4.29, about 0.1 past its 4.19 stop, because the check runs between steps. The real cost stayed far inside the cap.
- **OpenSDID so far, by balance:** notebook 40 0.01 + notebook 41 2.73 = 2.74 of 4.6. That leaves 1.46 before the 0.4 spare.

**Approved by Dhanush (31 Dec 2026).** The scoring result above is approved. To finish OpenSDID, the cap is raised from 4.6 to **7.0 CU by balance** (notebooks 40, 41 and 42 together, 0.4 spare, rate × 1.48 inside the notebooks). Written before anything else runs:
- **Notebook 41 restarts** on the same frozen list. The gate and the L4 view check run again. The scores already on Drive are kept and skipped (`stage3d.ResumableLog`). The remaining bundles are written, and DeepLab v3+ (A2) runs if it fits.
- **Nothing is overwritten.** The first session's result (`07b60e7f…`) and compute record (`bbc7ac54…`) are kept as `*.session1.json`. The new result records them.
- **The primary outcome stays as recorded above.** The restart recomputes the outcomes from the same per-image files, so they must match exactly; any difference is reported, not replaced.
- **Then notebook 42** (reports and region truth, A1) runs under the same cap.
- **Estimates by balance (rate × 1.48):** the restart about 1.8, notebook 42 about 1.2. This run's real ratio was 0.94, so these are cautious.

### 31 Dec 2026 — result of the notebook 41 restart: the bundles and DeepLab v3+ (A2); read by the rules fixed before the run

**Run:** notebook 41, L4, main `0bf1b6b` (after #243). Result `runs/opensdid/opensdid_scoring_seed42.json`, SHA-256 `1a5fc5c509f5cc47…`; compute record `f17a584e8206e5e9…`.
- **Nothing was overwritten.** The result records both first-session files under `previous_sessions`: `opensdid_scoring_seed42.session1.json` `07b60e7f…` and `compute_opensdid_scoring.session1.json` `bbc7ac54…`. These are the hashes cited above, checked on the Drive copies.
- **The gate and the view check passed again:** 4 images, bit-identical. The CPU-against-L4 differences are the same as in the first session (noise 0.33, freq 0.38; information only).
- **The scores were kept:** the bf16, fp32 and TruFor files have the same SHA-256 as in the first session (`0da356f7…`, `574a36a4…`, `ef039f2d…`).
- **Every outcome recorded above is unchanged.** The recomputed outcomes are identical to the first session's, field by field. The only addition is the DeepLab comparison.
- **Bundles:** done; 944 written in this session, the rest in the first. Status "done" means every one of the 2,500 frozen images has a bundle.

**DeepLab v3+ (A2; our R2 checkpoint; trained on our training split, so it shares our training editors: SD1.5 is the only OpenSDID editor outside it).** 1,500 partial fakes, the same images as TruFor; `opensdid_deeplab.jsonl` `f3c7fea3…`. Recomputed on CPU from the per-image file: every number matches the notebook.
- **Pooled MCC, ours (bf16) − DeepLab:** 0.3795 against 0.3047, **+0.0747 [0.0482, 0.1020]** (paired bootstrap 95% CI, 10,000 resamples, seed 42, clustered by photo id).
- **Per-image MCC:** 0.2854 against 0.1778, +0.1076 [0.0922, 0.1231].
- **By the A2 rule, DeepLab does not beat us:** its pooled MCC is lower overall with the CI excluding 0. Its point estimate is also lower for every generator.

| Generator | Pooled MCC (ours / DeepLab) | Pooled IoU (ours / DeepLab / mark all) | Per-image IoU (ours / DeepLab) | Per-image MCC (ours / DeepLab) |
|---|---|---|---|---|
| FLUX | 0.2717 / 0.2575 | 0.1804 / 0.1612 / 0.1717 | 0.1574 / 0.1350 | 0.2038 / 0.1598 |
| SD1.5 | 0.3445 / 0.3302 | 0.2446 / 0.1878 / 0.1773 | 0.1968 / 0.1208 | 0.2468 / 0.1466 |
| SD2.1 | 0.3918 / 0.2595 | 0.2829 / 0.1427 / 0.1990 | 0.2408 / 0.1212 | 0.2908 / 0.1498 |
| SD3 | 0.4848 / 0.3745 | 0.3867 / 0.2496 / 0.1657 | 0.3362 / 0.2140 | 0.3979 / 0.2585 |
| SDXL | 0.3909 / 0.3068 | 0.2777 / 0.1836 / 0.1649 | 0.2302 / 0.1435 | 0.2877 / 0.1742 |
| All | 0.3795 / 0.3047 | 0.2761 / 0.1837 / 0.1757 | 0.2323 / 0.1469 | 0.2854 / 0.1778 |

- **The margin is small on FLUX and SD1.5** (pooled MCC +0.014 for each). These are point estimates; no per-generator CI was planned.
- **DeepLab marks nothing on 587 of the 1,500 partial fakes.** Its pooled IoU (0.184) is barely above marking every pixel (0.176) and below it on FLUX (0.161 against 0.172).
- **Descriptive only:** DeepLab's pooled MCC is above TruFor's overall (0.3047 against 0.1992) and for every generator. No DeepLab − TruFor comparison was planned, so no CI is given.

**Compute.**
- **By balance:** 0.67 CU (30.51 → 29.84, Dhanush).
- **By rate:** 0.929 CU (0.339 h on the L4), a balance-to-rate ratio of 0.72.
- **The start balance entered in the notebook was 30.57,** not the 30.51 recorded after the first session. Its own spent-before figure was therefore 2.68 rather than 2.74. Its stop was 3.92 rather than 3.86. Its own count reached 1.37, far inside either stop.
- **OpenSDID so far, by balance:** notebook 40 0.01 + notebook 41 2.73 + 0.67 = **3.41 of 7.0**. That leaves 3.19 before the 0.4 spare for notebook 42.

**Still to run:** notebook 42 (reports and region truth, A1). RADAR and Mesorch belong to Stage 3b.

### 31 Dec 2026 — notebook 42's first session stopped at its cap; the OpenSDID cap is raised to 8.0 for the restart (Dhanush); written before the restart

**First session** (T4, main `a1bd8f3`): it stopped at its own count of 3.30 against its 3.19 stop, with **2,432 of the 2,500 reports written**. Each saved report carries the run's fingerprint (bundles, model, report code), so a restart keeps and skips them. Cell 7 did not run, so no result file or compute record was written.
- **Times, from the files on Drive:** setup (install, staging, the input gate and the region truth) about 51 minutes; model load and smoke test about 5 minutes; 2,432 reports in about 44 minutes (about 55 per minute).
- **The 68 missing reports** are the last 68 images in staging order. They are not a random subset, so the reports are finished rather than analysed as 2,432.
- **Compute, by balance:** 1.97 CU (29.84 → 27.87, Dhanush); about 2.23 by rate at the stop. OpenSDID so far: 3.41 + 1.97 = **5.38**.
- **My estimate was wrong:** I gave 40–60 minutes from the Stage 3 cost table without checking it against this notebook's setup. The restart estimate below uses the times measured above.

**Cap raised to 8.0 CU by balance** (Dhanush, 31 Dec 2026; from 7.0), for notebooks 40, 41 and 42 together, still with 0.4 to spare and rate × 1.48 inside the notebook.
- **Why:** under 7.0 the restart would stop after about 39 minutes (1.22 CU left), during setup again.
- **The restart:** same inputs; the gate runs again; the saved reports are kept; the last 68 are written; then the result and the compute record. The region-truth file is rewritten from the same masks.
- **Estimate:** about 1 hour on a T4 (setup 51 minutes, model 5, reports 1.5): 1.9 CU by balance at rate × 1.48, about 1.1 at the measured ratio. With the balance at 27.87 the notebook stops at 2.22, after about 70 minutes.
- **Nothing else changes:** prompts, model, verifier, thresholds and the A1 rules are as fixed before any OpenSDID image was scored.

### 31 Dec 2026 — notebook 42's restart stopped in setup; the gate moves to a CPU runtime (notebook 42a); written before either runs

**Restart** (T4, main after #246, cap 8.0): it stopped at its own count of 2.24 against its 2.22 stop, during the input gate, before any report. Nothing on Drive changed: the 2,432 saved reports and the region-truth file are as the first session left them.
- **Compute, by balance:** 1.21 CU (27.87 → 26.66, Dhanush). OpenSDID so far: 5.38 + 1.21 = **6.59 of 8.0**.
- **Why it stopped:** the notebook's clock starts when the runtime starts (the machine's uptime). The gate (staging the archive, reading 7,500 bundle files from Drive, re-checking each image's regions, hashing every bundle file) took over 70 minutes instead of 51. The gate needs no GPU. Its time also varies too much to fit a T4 margin.
- **My error:** the restart had about 10 minutes of margin on one measured session. That was too thin.

**The split** (Dhanush approved, 31 Dec 2026), within the 8.0 cap; nothing that decides a report changes:
- **Notebook 42a, CPU runtime (0.08 CU/h):** the same gate and region-truth code as notebook 42 before the split. It also reads the saved reports (a report with another fingerprint stops it) and writes a gate file: the verified inputs, the report fingerprint, each image's class, plus the evidence record and bundle-file hashes of each image still without a report. It stops itself at 0.4 CU by balance (estimate 0.3, rate × 1.48).
- **Notebook 42, T4:** it checks the gate file against notebook 41's result, the committed list, the fingerprint recomputed from the current report code, the bundle files and evidence records of the images still to report, the region-truth file and the saved reports. It then loads the model and writes only the missing reports, then the result and the compute record. Estimate 0.8 by balance (25 minutes at rate × 1.48). Notebook 34, which also installed vLLM, checked 296 bundles and wrote 296 reports, used 0.52 by balance in all. Each cell prints the minutes since the runtime started.
- **Unchanged:** prompts, model, verifier, thresholds, the fingerprint and the A1 rules.
- **Budget:** 8.0 − 6.59 − 0.4 = 1.01 before notebook 42a. Notebook 42 refuses to start if its 0.8 estimate does not fit what 42a leaves.

### 31 Dec 2026 — result of notebooks 42a and 42: all 2,500 OpenSDID reports and the region truth (A1)

**Notebook 42a** (CPU runtime, main `7897f53`): result `opensdid_reports_gate_seed42.json` (SHA-256 `1d8603dbf8bc…`), not a dry run.
- It matched the committed frozen list (`edd1f1e709c7…`), the tar (`8e96c5c920ea…`) and notebook 41's result (`1a5fc5c509f5…`). All 7,500 bundle files (`a8b7de012203…`) and every image's regions passed the gate.
- **2,432 reports saved** under the report fingerprint `4eaef73deef8…`; **68 to write, all partial reals from SDXL** (the last 68 in staging order).
- Region truth rewritten from the same masks: `opensdid_region_truth_seed42.json` (`96607337566e…`).
- **Compute:** 0.66 h on the CPU runtime; 0.04 CU by balance (26.66 → 26.62, Dhanush); 0.053 by rate.

**Notebook 42** (T4, main `7897f53`): result `opensdid_reports_seed42.json` (SHA-256 `96cf4192b5ee…`), not a dry run.
- It checked the gate file (same hash) and wrote the 68 missing reports in 5.5 minutes, model load included. The reports file `opensdid_grounded_reports_seed42.jsonl` (`d78ade58426a…`) now holds all 2,500, each with the same fingerprint (bundles, model, report code).
- **The 2,500 reports come from two sessions.** Both used the same model revision, temperature 0, prompts and verifier. The 68 were generated in their own batch: vLLM's greedy decoding can differ slightly with batch composition, which is recorded here and not tested.
- **First pass (descriptive, as written by the notebook):** 8,044 claims, 7,599 passed (GR 0.9447, HR-E 0.0553); 0 unparsed first answers; 631 reports retried.
- **Final verdicts by class (counts):**

| True class | locally_edited | fully_generated | real | Total |
|---|---|---|---|---|
| Partial fake (edited) | 1,035 | 22 | 443 | 1,500 |
| Entire fake (generated) | 372 | 116 | 12 | 500 |
| Partial real (real) | 131 | 2 | 367 | 500 |

- These are the notebook's counts only. The A1 scores (HR-GT for the three report systems, against the region truth) are computed on CPU by the analysis, with the rules fixed before scoring. Nothing here is a claim yet.
- **Compute:** 0.22 h on the T4; 0.15 CU by balance (26.62 → 26.47, Dhanush); 0.282 by rate.

**OpenSDID compute, by balance:** notebook 40 0.01, notebook 41 2.73 + 0.67, notebook 42 1.97 + 1.21 (both stopped) + 0.15, notebook 42a 0.04 = **6.78 of 8.0**. Of this, 3.18 went to the two notebook 42 sessions that stopped at their cap (the first of them wrote 2,432 reports).

**Still to do:** the A1 analysis on CPU. RADAR and Mesorch belong to Stage 3b.

### 31 Dec 2026 — A1 on OpenSDID: how the report comparison is computed (notebook 44, CPU runtime); written before it runs (Dhanush)

**What runs.** Notebook 44 on a CPU runtime scores the three report systems of A1 (30 Dec) on the 2,500 frozen images. It uses `reporting.report_scores` only; no scoring rule is new. **Cap:** 0.3 CU by balance, inside OpenSDID's 8.0 (6.78 used before it). **Estimate:** 0.1 CU by balance (about 50 minutes). Notebook 42a did more on the same runtime in 40 minutes (0.66 h): the same bundle reads and hashes, plus staging the whole tar and reproducing every region from its image, which notebook 44 does not do. No A1 score is printed or read before the notebook is merged.

1. **Inputs, each checked before anything is scored; any mismatch stops the notebook:**
   - the reports file (`d78ade58426a…`, the hash in notebook 42's result `96cf4192b5ee…`);
   - the region truth (`96607337566e…`), the gate file (`1d8603dbf8bc…`) and the committed frozen list (`edd1f1e709c7…`);
   - the 7,500 bundle files, hashed again (`a8b7de012203…`);
   - the report fingerprint (`4eaef73deef8…`), recomputed from the bundles, model and report code at the commit that runs; it must be on all 2,500 reports;
   - exactly one report per frozen image.
2. **Evidence records:** the 2,500 records are read from the bundles and saved to Drive as one file, `opensdid_evidence_records_seed42.jsonl`, with its SHA-256 in the result.
3. **Scoring:**
   - Each slot is scored with its box's share inside the mask, taken from the region truth (`report_scores.region_share`).
   - **Check on a sample:** 100 partial fakes, 20 entire fakes and 20 partial reals (seed 42) are scored again through `verifier.hr_gt_counts`, with the masks read from the tar. The two must agree on every count, for all three systems, or the notebook stops.
   - **Intervals:** every interval is clustered by source-photo id, as the Stage 2 plan fixes. `report_scores` gets an optional cluster argument for this; its rules and its earlier outputs do not change (tested). The 1,500 partial fakes come from 1,500 distinct photos, so for the primary outcome this is the same as resampling images.
4. **Template verdicts:**
   - `largest_rows` copies the verdict from the language-model report.
   - The notebook checks, for every image, that the final report exists and that its verdict equals the evidence record's.
   - If a final report is missing or differs, the record's verdict is used for both templates and the count is reported.
   - The original template takes its verdict from the record by construction; this is checked too.
5. **Verdicts from the two passes of notebook 41:**
   - The **scoring pass** (`precision.score`, `opensdid_ours_bf16_seed42.jsonl` `0da356f7…`) called 1,037 partial fakes edited.
   - The **bundle pass** (`cp5.explain_image`, one image at a time, written across two sessions) gives the evidence records. The reports' verdicts are the bundle pass's, because the verifier replaces any other verdict; the reports call 1,035 partial fakes edited.
   - The notebook counts every image whose verdict differs between the two passes, by class. For each such image it gives the three class probabilities from both passes.
   - **A reason is written only if those numbers show it** (for example, P(edited) on opposite sides of 0.5).
   - The two sets of numbers are never put in one table. A1 uses the bundle pass; notebook 41's verdict accuracy and confusion stay as recorded.
6. **Primary outcome (A1, unchanged):**
   - region error at the 10% rule on the 1,500 partial fakes: the largest-region template minus the language model;
   - a paired bootstrap 95% CI, clustered by photo;
   - **"Template advantage confirmed"** only if the whole CI is below 0, otherwise **"not confirmed"**.
7. **Always given beside it, for all three systems** (language model, largest-region template, original template) on the partial fakes:
   - the number of region claims and the reports with no region claim;
   - image recall, region recall and HR-GT.
   - **Secondary:** the same numbers and the same difference at the 25% and 50% box rules. No decision is attached to them.
8. **Descriptive, labelled as such:**
   - the whole-image-box reference (`report_scores.one_whole_box`, the language model's verdicts, each image's mask share);
   - the same scores per editor (300 partial fakes each), with clustered intervals and no test;
   - the region claims each system makes on entire fakes and partial reals, which have no mask, so each such claim counts as wrong.
9. **The 68 late reports** (notebook 42's second session) are all partial reals from SDXL.
   - They cannot affect the primary outcome, which is on partial fakes only.
   - Verdict accuracy is given on all 2,500 images and again without the 68.
10. **Per-image rows** are saved for every system, so everything can be recomputed: `opensdid_a1_per_image_seed42.jsonl`, with its SHA-256 in the result `opensdid_a1_seed42.json`.

**For the paper (Dhanush, 31 Dec 2026; checked against the results recorded above):**
- **No lead is claimed over DeepLab v3+ on SD1.5 or FLUX** (pooled MCC +0.014 on each; point estimates, no per-generator CI).
- **No lead is claimed over TruFor on FLUX.** TruFor's per-image IoU is above ours (0.183 against 0.157), although our pooled MCC is higher (0.272 against 0.226).
- **Most entire fakes are called partly edited:** 371 of 500 in the scoring pass, 372 of 500 in the reports. The text says so; each number names its pass.

### 31 Dec 2026 — result of notebook 44: A1 on OpenSDID (read by the rules fixed before the run)

**Notebook 44** (CPU runtime, main `c011895`): result `opensdid_a1_seed42.json` (SHA-256 `e64756f59292…`), not a dry run. Stage 2 analysis: pre-registered on 30 Dec 2026 before any OpenSDID image was scored, with items 1-10 fixed before this run; post hoc relative to the v1 results.
- **Inputs (item 1):** all ten hashes matched (reports `d78ade58426a…`, region truth `96607337566e…`, gate `1d8603dbf8bc…`, frozen list `edd1f1e709c7…`, tar `8e96c5c920ea…`, bundles `a8b7de012203…`, fingerprint `4eaef73deef8…` on all 2,500 reports, notebook 41's result `1a5fc5c509f5…` and scoring pass `0da356f7ee35…`, notebook 42's result `96cf4192b5ee…`). Images: 1,500 partial fakes, 500 entire fakes, 500 partial reals.
- **Evidence records (item 2):** `opensdid_evidence_records_seed42.jsonl` (2,500 records, `e8fef2f98aa0…`).
- **Sample check (item 3):** 140 images (100, 20, 20): the slot counts equal `verifier.hr_gt_counts` for all three systems.
- **Template verdicts (item 4):** no final report missing, none differing from its record, so neither template needed the record's verdict in place of the report's.
- **Per-image rows (item 10):** `opensdid_a1_per_image_seed42.jsonl` (7,500 rows, `634ea0423b56…`). The primary counts and difference were recomputed from these rows outside the notebook and agree exactly (the CI to within resampling noise).
- **Compute:** 0.45 h on the CPU runtime; 0.01 CU by balance (26.47 → 26.46, Dhanush); 0.036 by rate.

**Primary outcome (item 6), 10% rule, 1,500 partial fakes (1,500 photos):** region error, largest-region template minus language model = **−0.078, 95% CI [−0.101, −0.055]**. The whole CI is below 0: **Template advantage confirmed.**

**Beside it (item 7), partial fakes, 10% rule (95% CIs clustered by photo):**

| System | Region claims | Reports with no region claim | Region error | Image recall | Region recall (of 2,891) | HR-GT |
|---|---|---|---|---|---|---|
| Language model | 1,230 | 620 | 0.259 (319) [0.233, 0.287] | 0.483 [0.457, 0.508] | 0.272 [0.252, 0.293] | 0.287 [0.270, 0.306] |
| Largest-region template | 1,008 | 492 | 0.182 (183) [0.158, 0.206] | 0.550 [0.525, 0.575] | 0.296 [0.276, 0.318] | 0.258 [0.241, 0.277] |
| Original template | 2,288 | 492 | 0.322 (736) [0.297, 0.345] | 0.606 [0.581, 0.631] | 0.375 [0.351, 0.400] | 0.317 [0.300, 0.334] |

- The three systems share the verdicts (verdict error 465 of 1,500 for each), so HR-GT differs only through region claims.
- The largest-region template makes fewer claims (1,008 against 1,230) but on more reports (1,008 against 880). Its image and region recall are also higher.
- **Post hoc (Dhanush, 31 Dec 2026; computed after the result, from the per-image rows, with the same clustered bootstrap):**
  - On the 880 reports where both make a region claim, region error is 0.185 (163 of 880) for the largest-region template against 0.259 (319 of 1,230) for the language model: difference −0.074 [−0.097, −0.052].
  - On the 584 reports where the language model makes exactly one region claim (the template makes one on each), region error is 0.175 (102 of 584) against 0.205 (120 of 584): difference −0.031 [−0.055, −0.007].
- The original template finds the most true regions and has the highest region error.
- **Secondary rules (no decision):** template minus language model, region error, −0.064 [−0.087, −0.042] at 25% and −0.060 [−0.084, −0.036] at 50%. Region error at 25% / 50%: language model 0.300 / 0.478, largest-region template 0.236 / 0.418, original template 0.364 / 0.500.

**Descriptive (item 8):**
- **Whole-image box** (one box per partial fake, the language model's verdicts), 10% rule: region error 0.471, image recall 0.529. At 25% and 50% its region error is 0.747 and 0.935.
  - At 10% this single box has a higher image recall (0.529) than the language model (0.483). Recall is therefore always given with region error and with the 25% and 50% rules.
- **Per editor** (300 partial fakes each), region error at 10%, language model / largest-region template: FLUX 0.253 / 0.220, SD1.5 0.324 / 0.206, SD2 0.211 / 0.161, SD3 0.249 / 0.144, SDXL 0.271 / 0.194. Point estimates; no test.
  - **Post hoc:** the template's lead on FLUX is not clear: difference −0.033 [−0.088, 0.020] (clustered bootstrap, 10,000 resamples, seed 42).
- **Region claims where there is no mask** (each counts as wrong):
  - Entire fakes: language model 425 claims on 320 of 500 reports; largest-region template 358 on 358; original template 1,065 on 358.
  - Partial reals: language model 130 on 94 of 500; largest-region template 118 on 118; original template 234 on 118.

**Verdicts from the two passes (item 5).** These counts come from the two passes of notebook 41 and are not combined with each other in any table.
- 14 images have a different verdict in the scoring pass and the bundle pass: 6 partial fakes, 7 partial reals and 1 entire fake.
- **Reason, shown by the numbers for all 14:** P(edited) lies on opposite sides of 0.5 in the two passes. The largest absolute difference in any class probability is 0.091 and the median is 0.0025.
- The changes partly cancel. Partial fakes called edited: 1,037 in the scoring pass, 1,035 in the bundle pass (4 changed one way and 2 the other). Partial reals called real: 368 and 367. Entire fakes called generated: 117 and 116.
- A1 uses the bundle pass. Notebook 41's verdict accuracy and confusion stay as recorded.

**Late reports (item 9).** The 68 reports written in notebook 42's second session are all partial reals, so they cannot affect the primary outcome (0 on partial fakes). Verdict accuracy, bundle pass:
- **All 2,500 images:** 0.607 [0.588, 0.626]. Partial fakes 0.690, entire fakes 0.232, partial reals 0.734.
- **Without the 68:** 0.600 [0.581, 0.619] of 2,432. Partial reals 0.715 (309 of 432); the other classes are unchanged.

**For the paper (Stage 2; post hoc relative to v1):**
- On OpenSDID the language model's region claims are less often right than a fixed rule that names the largest confident evidence region: region error 0.259 against 0.182, difference −0.078 [−0.101, −0.055]. The rule also finds more of the edited images and regions. The text does not credit the language model with localization. The verifier checks claims against the evidence record; A1 checks region claims against the true mask.
- Image recall is never given without region error and the 25% and 50% rules: at 10% a single whole-image box reaches 0.529 against the language model's 0.483.
- No template lead is claimed on FLUX (post hoc, −0.033 [−0.088, 0.020]).
- Each number names its system and its box rule (10% primary; 25% and 50% secondary).
- The report verdicts are the bundle pass's (1,035 partial fakes called edited). The scoring pass's numbers (1,037) appear only with notebook 41's detection results.

**OpenSDID compute, by balance:** 6.78 before + notebook 44 0.01 = **6.79 of 8.0**.

### 31 Dec 2026 — full-fp32 detection run on P1 against NPR and AIDE with a confirmation of the view fix on 2,000 more images (post hoc; Dhanush); written before any of it runs

**Approved by Dhanush on 31 Dec 2026:** cap **5.5 CU by balance** for notebooks 45a, 45 and 45b together, stopping with **0.4 to spare**. Everything here is post hoc and is labelled so in the text and in every table. The bf16 record stays the main record.

**Rule fixed now, before the run (Dhanush).** A detection lead over NPR or AIDE is claimed only if the paired 95% interval of detection model − baseline lies above 0 in **both** bf16 and fp32.
- The same rule applies to mean accuracy, to each generator's accuracy and to generated recall, on P1 raw and on P1 harmonized.
- An interval below 0 in both precisions is reported as a deficit. Any other case is "no lead claimed". When one precision excludes 0 and the other does not, the text says the result depends on the precision.
- **Not covered:** Chameleon and the unified model get no fp32 detection pass here, so no detection lead is claimed for either.

**What "fp32" means here.**
- **Network:** no autocast (`runner.set_amp_dtype("fp32")`).
- **Forensic views:** `ForensicViews.eval_precision = "fp32"`.
- **CLIP probe:** it runs in the same pass on the same CLIP trunk, so its features are fp32. Its head always computes in fp32 (it casts its inputs to float32). In the bf16 record the probe's features came from the bf16 trunk.
- **TF32:** PyTorch's defaults, as in notebooks 39 and 43. Matrix multiplications stay in full fp32 (`torch.backends.cuda.matmul.allow_tf32` False). cuDNN may use TF32 for convolutions (`torch.backends.cudnn.allow_tf32` True): the CLIP patch embedding and the SRM convolution of the views. The notebook records both flags and refuses other values, so its fp32 matches notebook 39's fp32 record. Notebook 45a checks on CPU, where no TF32 is used, whether this matters at 0.01 (below). A strict variant without TF32 is not planned: its time is not measured.

**Notebook 45a (CPU runtime, before the GPU is connected).**
1. **Input check:** SHA-256 of every input, against the values verified from the Drive copies on 31 Dec 2026. Any other file stops it.

   | input | SHA-256 |
   |---|---|
   | `p1_detection_seed42.csv` (bf16 record, model and probe) | `a186a6b8e8128ed7…` |
   | `p1_unified_s42_seed42.csv` (bf16 record, unified model) | `85363a87ec48db6a…` |
   | `r1_p1r_npr.csv`, `r1_p1r_aide.csv` (raw, notebook 24c) | `e99f6b1fb0dc9275…`, `70a0c53531fd8714…` |
   | `t1b_p1h_npr.csv`, `t1b_p1h_aide.csv` (harmonized) | `3c67896a7874eea9…`, `be3546ab356d3d97…` |
   | detection and unified checkpoints | `adb170e31f5f0d33…`, `48df4d47ee07d6c3…` |
   | `probe_detection.pt` | `54df62607cdf6679…` |
   | `cp1_data_integrity.json` (harmonization table) | `45e178a8c62620a7…` |
   | P1 tar | `b9d659ed5f4e6db0…` |
   | `precision_check_seed42.json` (notebook 39) | `054aa2e05efb432e…` |
   | `precision_cause_seed42.json` (notebook 43) | `353954a7379a177c…` |
   | NPR and AIDE blocks, raw (`block_r1_npr_p1r.json`, `block_r1_aide_p1r.json`) | `1589b583297eb679…`, `d4ce08409cb4cfa3…` |
   | NPR and AIDE blocks, harmonized (`block_t1b_npr_p1h.json`, `block_t1b_aide_p1h.json`) | `9bd796968b107568…`, `43b7d830fce003fd…` |
   | `eval_subsets.json`, key P1 (the frozen 20,000-image list; the file itself may gain other keys) | list `881098bb04db866d…` |

2. **Same images:** each baseline CSV recomputes its block's table. The four systems cover the same 20,000 raw and 20,000 harmonized images with the same generator and label.
3. **The lists, from the bf16 record:** notebook 39's 512 (`0839e114fe75…`) and the 2,000 for the confirmation (below, `b311f0d34cb2…`) must reproduce.
4. **The code path on CPU:** the detection model with its probe, in fp32, on the 8 guard images of notebook 39 (its first 4 generated and first 4 real). It reports the largest class-probability difference against notebook 39's GPU fp32 record and the changed verdicts. This is informational: within 0.01 means the cuDNN TF32 convolutions do not matter at that tolerance. It does not block the run; it is reported either way.
5. **Gate file** `runs/checkpoints/fp32_detection_gate_seed42.json` with every hash and PASS or FAIL. Notebook 45 refuses to start without a PASS gate whose hashes match its own inputs.
- **Own cap:** 0.1 CU by balance; estimate 0.04 (about 20 minutes, mostly the CLIP download and the CPU pass).

**Notebook 45 (L4; one or more sessions).**
- **Guard at the start of every session:** the detection model in full fp32 on notebook 39's 8 guard images must give notebook 39's fp32 verdicts, with every class probability within 0.01. Otherwise the session saves the differences, writes its compute record and releases the runtime. Nothing else runs.
- **Main pass (in this order):**
  1. P1 raw, all 20,000 images;
  2. P1 harmonized, the 10,000 generated images (harmonized as in the main run, seeded per image), with the raw real images copied, as the main run did.
  - Scoring code: notebook 17's (`runner.joint_predictor` with the probe, `runner.p1_pass`, tiling, threshold 0.5), with the model and its probe in one pass.
- **Saving and restart:** each block is scored in parts of 1,000 images. Each finished part is written to Drive with its image ids and provenance. A later session reuses a part only when both are unchanged, so it resumes where the last one stopped. Before a part starts, the session checks that it will finish before the stop, using the longest part so far as the margin.
- **Output:** `runs/phase_c/p1_detection_fp32_seed42.csv`, with the same columns as the bf16 record. Its SHA-256 goes into the result file `runs/checkpoints/fp32_detection_seed42.json`.
- **The confirmation of the view fix (last, only if it fits the cap):**
  - **Images:** 2,000 P1 raw images outside notebook 39's 512. For each of the 16 generator × label cells, they are the 125 images ranked 33 to 157 by SHA-256 of "42:" + uid (`precision.p1_sample` with 157 per cell, minus the 512).
  - **List SHA-256:** `b311f0d34cb2be6c2da68ac4328d01d26cd7ad4a87e8febe7e07474d07820828` (the sorted ids joined by line breaks), fixed now.
  - **Setting:** bf16 views + fp32 network (notebook 43's key setting), both final models, the model alone, in list order, in parts of 500, saved.
  - **Guard first:** the same setting on 8 of notebook 43's key-setting images per model must reproduce notebook 43's records within 0.01.
  - **Rule (as notebook 43's):** PASS if mean P1 accuracy is within 0.01 of the bf16 record on the same 2,000 images, for **both** models. Reported with generated recall, changed verdicts, agreement and the same per generator.
  - **If FAIL:** it is reported. The precision text says the fix held on the 512 images but not on the 2,000. No other variant is tried without a new plan.

**Notebook 45b (CPU runtime, after notebook 45).**
- **Systems:** the detection model (`detection`), its CLIP probe (`detection_probe`), NPR and AIDE. bf16 is the record above; fp32 is notebook 45's CSV. NPR and AIDE are their saved scores (released weights, whole image, their own preprocessing); they do not change with our precision.
- **Sets:** P1 raw (20,000 images) and P1 harmonized (10,000 harmonized generated images and the 10,000 raw real ones).
- **Metrics:**
  - mean accuracy (the mean over the 8 generators of per-generator accuracy, real against not real, 1 − P(real) ≥ 0.5);
  - each generator's accuracy;
  - generated recall (the share of the 10,000 generated images called not real);
  - real accuracy (descriptive).
- **Intervals:** percentile bootstrap, 10,000 resamples, seed 42, stratified by generator × label. A difference resamples the same images for both systems. bf16 and fp32 use the same draws, as they score the same images. The draws are those of `reporting.stats`; a test checks they are identical.
- **Reported side by side, bf16 and fp32:**
  - each system's value with its interval;
  - detection model − NPR and detection model − AIDE (paired), with the rule above;
  - detection model − its probe in fp32 (descriptive; the bf16 Holm-corrected McNemar test is unchanged and is not redone);
  - detection fp32 − bf16 (paired, descriptive).
- **Consistency check (reported):** on notebook 39's 512 images, notebook 45's fp32 raw records against notebook 39's fp32 records: changed verdicts and the largest P(real) difference.
- **Confirmation result:** read by the rule above.
- **Output:** `runs/checkpoints/fp32_detection_analysis_seed42.json`.
- **Own cap:** 0.1 CU by balance; estimate 0.03.

**Estimate, from measured times (L4).**
- **fp32 against bf16:** notebook 43 scored the 512 images with the detection model in 59.1 s with the fp32 network and 18.6 s in bf16, so fp32 takes **3.18 times** as long.
- **The bf16 P1 pass with the probe:** notebook 23's detection blocks took 838 s on P1 raw (20,000 images, 88,561 tiles) and 383 s on harmonized (10,000 images, 40,000 tiles).
- **Main pass in fp32:** about 2,665 s raw and 1,218 s harmonized, **64.7 minutes**.
- **Setup:** about 9 minutes. Notebook 43's session took 14.1 minutes from the runtime's start, of which 3.3 minutes were scoring and about 2 were TruFor's step. Setup includes the 2.7-minute P1 tar staging.
- **Session 1:** about 73.7 minutes = 3.36 CU by rate = **4.98 by balance** by the 1.48 rule. The session stops at 5.5 − 0.4 = **5.1 by balance**, 75.5 minutes after the runtime starts. The margin is under 2 minutes, so it may stop before the last part or two of the harmonized block. A second session then resumes them.
- **Confirmation:** 2 models × 2,000 images × 0.1155 s = 7.7 minutes, plus the guard and the model loads, about 9 minutes. In a second session, with its 9 minutes of setup, that is about 18 minutes = 0.81 by rate = **1.20 by balance** by the rule.
- **All of it by the rule:** about 6.2, above the 5.5 cap. Between sessions, though, the spend is read from the real balance. The last two GPU notebooks used 0.53 of their rate count (notebook 43: 0.34 by balance for 0.646 by rate; notebook 42 on T4: 0.15 for 0.282).
  - **If that holds:** session 1 uses about 1.8 by balance. Session 2 then has about 5.5 − 1.8 − 0.4 = 3.3 by the rule, enough for the confirmation.
  - **If session 1 uses as much as the rule says:** session 2 has about 0.1. The confirmation is then not run. It is reported as "not run: does not fit the cap".
- **Budget record:** notebook 45a writes the first balance to `runs/checkpoints/fp32_detection_sessions.json`. Each later session reads it and computes its spend as that balance minus the current one, minus `EXCLUDED_CU` (other notebooks run in between).

### 31 Dec 2026 — result of notebooks 45a, 45 and 45b: full-fp32 detection on P1 (read by the rule fixed before the run; post hoc)

**Runs** (main `ba5a735`; none a dry run). The bf16 record stays the main record.
- **45a** (CPU): gate PASS with no problem (`fp32_detection_gate_seed42.json`, `ef8c74785c48…`).
  - All 16 input hashes matched the plan's.
  - The four systems cover the same 20,000 raw and 20,000 harmonized images.
  - Both lists reproduced (512 `0839e114fe75…`, confirmation `b311f0d34cb2…`).
  - CPU fp32 check on the 8 guard images: no verdict changed, largest difference 5.9e-5 from notebook 39's L4 record (informational).
- **45** (L4, two sessions): result `fp32_detection_seed42.json` (`af1fa78953cd…` by its compute record).
  - **Session 1:** the guard passed (largest difference 3.9e-6). It stopped by its own rule after 27 of 30 parts (all 20 raw, 7 of 10 harmonized), 399 s before its stop.
  - **Session 2:** it reused the 27 parts, scored the last 3 and ran the confirmation.
  - CSV `p1_detection_fp32_seed42.csv` (80,000 rows, `f761420ba80e…`); confirmation records `fp32_confirm_records_seed42.json` (`63168d440068…`).
- **45b** (CPU): `fp32_detection_analysis_seed42.json` (`583fe1ed4b2b…`); 10,000 resamples, seed 42.
- **Session 2 was started with the balance of session 1** (26.46), so it read its spend as 0 and its stop as 5.1. It did not need it: it ran 21 minutes. The run's real spend is inside the cap (below). Notebook 45 does not yet refuse such a balance; a fix is proposed, not made.

**Precision.** Training and the bf16 record: bf16 autocast with bf16 forensic views. This run: the network without autocast, views in fp32 (`eval_precision`), TF32 at PyTorch's defaults (matmul off, cuDNN on), as notebooks 39 and 43. The CLIP probe takes its features from the same pass; its head always computes in fp32 (in the bf16 record its features came from the bf16 trunk). Detection results depend on this precision.

**Checks.**
- **Against notebook 39 (the 512):** this run's fp32 records reproduce notebook 39's, no verdict changed, largest difference 3.0e-6.
- **Per-generator sums:** the mean of the eight fp32 per-generator accuracies is the mean accuracy (raw 0.724, harmonized 0.7047). The bf16, NPR and AIDE values equal the stored blocks (detection 0.7825 and 0.7754; NPR 0.8805 and 0.7586; AIDE 0.8717 and 0.6075; probe 0.8128 and 0.7975).
- The CSVs are above the Drive connector's 10 MB limit, so the intervals were not recomputed outside the notebook.

**Mean accuracy, generated recall and real accuracy** (95% percentile intervals in the JSON):

| Set | System | bf16 mean acc | fp32 mean acc | bf16 generated recall | fp32 generated recall | bf16 real acc | fp32 real acc |
|---|---|---|---|---|---|---|---|
| raw | Detection model | 0.7825 | 0.7240 | 0.5679 | 0.4488 | 0.9971 | 0.9992 |
| raw | Its CLIP probe | 0.8128 | 0.8123 | 0.6444 | 0.6428 | 0.9812 | 0.9818 |
| raw | NPR | 0.8805 | (same) | 0.9471 | (same) | 0.8140 | (same) |
| raw | AIDE | 0.8717 | (same) | 0.7441 | (same) | 0.9992 | (same) |
| harmonized | Detection model | 0.7754 | 0.7047 | 0.5537 | 0.4103 | 0.9971 | 0.9992 |
| harmonized | Its CLIP probe | 0.7975 | 0.7971 | 0.6139 | 0.6123 | 0.9812 | 0.9818 |
| harmonized | NPR | 0.7586 | (same) | 0.7033 | (same) | 0.8140 | (same) |
| harmonized | AIDE | 0.6075 | (same) | 0.2157 | (same) | 0.9992 | (same) |

**fp32 minus bf16** (paired):
- **Detection model, mean accuracy:** raw −0.0585 [−0.0616, −0.0554]; harmonized −0.0706 [−0.0741, −0.0673].
- **Detection model, generated recall:** raw −0.1191 [−0.1253, −0.1129]; harmonized −0.1434 [−0.1502, −0.1367].
- **Probe, mean accuracy:** −0.0005 [−0.0014, 0.0004] on both sets.
- **Per-generator losses of the detection model** (accuracy, fp32 minus bf16; every interval below 0):

  | Set | ADM | BigGAN | GLIDE | Midjourney | SD1.4 | SD1.5 | VQDM | Wukong |
  |---|---|---|---|---|---|---|---|---|
  | raw | −0.041 | −0.070 | −0.088 | −0.123 | −0.006 | −0.008 | −0.066 | −0.067 |
  | harmonized | −0.040 | −0.079 | −0.102 | −0.134 | −0.023 | −0.027 | −0.062 | −0.098 |

**Detection model minus NPR and AIDE, by the rule** (a lead only if the paired interval is above 0 in both precisions):

| Set | Against | Metric | bf16 | fp32 | Reading |
|---|---|---|---|---|---|
| raw | NPR | mean acc | −0.0980 [−0.1035, −0.0925] | −0.1565 [−0.1619, −0.1512] | deficit |
| raw | NPR | generated recall | −0.3792 [−0.3872, −0.3711] | −0.4983 [−0.5057, −0.4909] | deficit |
| raw | AIDE | mean acc | −0.0892 [−0.0941, −0.0843] | −0.1477 [−0.1524, −0.1428] | deficit |
| raw | AIDE | generated recall | −0.1762 [−0.1860, −0.1664] | −0.2953 [−0.3047, −0.2856] | deficit |
| harmonized | NPR | mean acc | +0.0168 [+0.0102, +0.0232] | −0.0539 [−0.0603, −0.0476] | no lead claimed: depends on the precision |
| harmonized | NPR | generated recall | −0.1496 [−0.1602, −0.1392] | −0.2930 [−0.3029, −0.2832] | deficit |
| harmonized | AIDE | mean acc | +0.1679 [+0.1632, +0.1728] | +0.0973 [+0.0927, +0.1017] | **lead** |
| harmonized | AIDE | generated recall | +0.3380 [+0.3284, +0.3475] | +0.1946 [+0.1856, +0.2033] | **lead** |

**Per generator, by the same rule:**
- **raw, against NPR:** lead on SD1.4 and SD1.5; Wukong depends on the precision; deficit on the other five.
- **raw, against AIDE:** no lead. Deficit on ADM, GLIDE, Midjourney and VQDM; BigGAN, SD1.4, SD1.5 and Wukong depend on the precision.
- **harmonized, against NPR:** lead on BigGAN, SD1.4, SD1.5 and Wukong; VQDM depends on the precision; deficit on ADM, GLIDE and Midjourney.
- **harmonized, against AIDE:** lead on seven generators; Midjourney depends on the precision.

**Reading.**
- The bf16 lead over NPR on harmonized P1 (+0.017) does not hold in fp32 (−0.054): no lead over NPR is claimed on any P1 set.
- The lead over AIDE on harmonized P1 holds in both precisions (mean accuracy and generated recall).
- On raw P1 the detection model is below NPR and AIDE in both precisions.
- **Detection model minus its CLIP probe, mean accuracy** (descriptive; the bf16 Holm McNemar is unchanged): bf16 raw −0.030 [−0.034, −0.026], harmonized −0.022 [−0.026, −0.018]; fp32 raw −0.088 [−0.092, −0.084], harmonized −0.092 [−0.096, −0.088]. It is below its probe in both precisions.
- Chameleon and the unified model are not covered: no lead is claimed there.

**For the r19 text (Dhanush, 31 Dec 2026):**
- Detection is not a main contribution of the paper.
- The localization lead on OpenSDID is overall, not on every editor (no lead over DeepLab v3+ on SD1.5 or FLUX, or over TruFor on FLUX).

**Confirmation of the view fix** (2,000 P1 images outside the 512; bf16 views with an fp32 network against the bf16 record; notebook 43's rule):
- Guards against notebook 43's records passed (largest difference 1.5e-4 detection, 3.9e-4 unified).
- **Detection model:** mean accuracy 0.7770 against 0.7820 (−0.005); generated recall 0.556 against 0.566; 10 verdicts changed.
- **Unified model:** 0.8815 against 0.8855 (−0.004); 0.785 against 0.793; 24 verdicts changed.
- Both within 0.01: **PASS**. The precision of the forensic views accounts for the gap, now on 2,512 images.

**Compute, by balance** (cap 5.5, 0.4 to spare):
- 45a: 0.11 h on CPU, 0.008 by rate (the balance still read 26.46 when notebook 45 started).
- 45, both sessions: 1.17 h and 0.35 h on the L4, 3.21 and 0.96 by rate.
- 45b: 0.16 h on CPU, 0.013 by rate.
- **Total: 3.68 by balance** (26.46 → 22.78, Dhanush) against 4.19 by rate: a ratio of 0.88, higher than the 0.53 of notebooks 42 and 43. Later estimates keep the 1.48 rule.

----
### 31 Dec 2026 — Stage 3b plan: RADAR and Mesorch on the OpenSDID partial fakes, with a fresh estimate (written before any run; post hoc; steps 1 and 2 approved 31 Dec 2026)

**Status.** **Approved (Dhanush, 31 Dec 2026): RADAR and Mesorch on the 1,500 OpenSDID partial fakes, cap 4.5 CU by balance, stop at 4.1. BR-Gen is not approved.** The plan changes of the same day (below, marked "31 Dec, before scoring") were written before any image was scored. Nothing runs on a GPU until Dhanush confirms the notebook. Both systems are added after the main results were known, so every number from them is labelled **post hoc** in the text and tables. This section replaces the cost row "b" of the Stage 3 table (5.5 estimate, 8.0 cap, 10,000 images × 2 at a guessed 5 images/s).

**Order.** Each step has its own cost. A step runs only if its estimate fits what is left of the cap.
1. RADAR on the 1,500 OpenSDID partial fakes of the frozen list (`edd1f1e7…`).
2. Mesorch on the same 1,500 images.
3. BR-Gen (P3, 6,000 images): only if the budget allows. It needs its own approval (costs below).

**What was checked before the estimate (31 Dec 2026).**

| | RADAR | Mesorch |
|---|---|---|
| Paper | Costanzino et al., "Towards Reliable Identification of Diffusion-based Image Manipulations", NeurIPS 2025, arXiv:2506.05466 | Zhu et al., "Mesoscopic Insights: Orchestrating Multi-scale & Hybrid Architecture for Image Manipulation Localization", AAAI 2025, arXiv:2412.13753 |
| Code | `alex-costanzino/RADAR-code`, commit `06dba26e89766fbb41440046b6e75262ac89e6d9` | `scu-zjz/Mesorch`, commit `f6c67cf9ebc3d4399b742ae94a8baa51059b2b13`; test transforms from `imdlbenco` 0.1.46 (PyPI wheel, SHA-256 `426d2cdddda8c453…`, CC BY 4.0) |
| Licence | Code and weights: Apache 2.0 (README; `LICENSE.txt`, © 2025 BBC R&D, based on DINOv2). **It loads Depth-Anything-V2-Base (`depth-anything/Depth-Anything-V2-Base-hf`, revision `b1958afc87fb45a9e3746cb387596094de553ed8`), which is CC BY-NC 4.0: non-commercial use only.** Our use is non-commercial research. The paper states this. DINOv2 ViT-B/14 with registers comes through `torch.hub` (`facebookresearch/dinov2`, commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8`, cloned at that commit and loaded locally, Apache 2.0) | MIT (`LICENSE`, © 2024 K-Squad) |
| Official weights | Public Google Drive folder of the first author (linked from the README): `fusion_block_multimodal_15k_10inp_120ep_4bs.pth` (23,646,170 bytes) and `projector_multimodal_15k_10inp_120ep_4bs.pth` (14,208,328 bytes). Depth-Anything-V2-Base `model.safetensors`: SHA-256 `9996d15c334d264cfcc29f4318d7d3789a006ecc444782c2fb82f7eaa1acb8bf` (from the Hugging Face LFS record, 389,916,980 bytes) | Public Google Drive folder (linked from the README; Baidu mirror): `mesorch-98.pth` (1,023,886,070 bytes). Mesorch-P (`mesorch_p-118.pth`) is not used |
| SHA-256 of the weights | **Not yet computed.** The Drive connector reads at most 10 MB and this sandbox cannot reach drive.google.com. Notebook 46a (CPU) downloads each file to Drive and writes its SHA-256 and byte count to the gate file; notebook 46 stops if a file differs. The DINOv2 backbone file that `torch.hub` downloads is hashed the same way. The byte counts above must match | Same |

**Training data and overlap with OpenSDID.**
- **OpenSDID** (our frozen list): five editors (SD1.5, SD2.1, SDXL, SD3, Flux.1); real photos from megalith-10m (Flickr).
- **RADAR** was trained on BBC-PAIR-ID: 15,000 OpenImages-v7 photos, each inpainted by 10 editors: SD 1.4, 1.5 and 2.1, SD 3 and 3.5, SDXL, Kandinsky 2.2 and 3.1, FLUX.1 schnell and dev (paper, Sect. 4.1).
  - All five OpenSDID editor families are among them.
  - RADAR is therefore described as **"trained on these editor families"**, never as unseen.
  - The editor versions, prompts and masks differ from OpenSDID's.
  - Photos: OpenImages and megalith-10m both draw on Flickr. A shared photo is possible and is not checked.
- **Mesorch** was trained on the CAT-Net protocol (paper, "Training"; `balanced_dataset.json`): CASIA v2, FantasticReality, IMD2020 and tampCOCO (splicing, copy-move and two blended copy-move sets).
  - These are splicing, copy-move and classical inpainting edits, with no diffusion editor. None of OpenSDID's editors is in its training data.
  - Photos: tampCOCO uses COCO (Flickr). A shared photo with megalith-10m is possible and is not checked.
- **Comparison.** The overlap differs for every system: RADAR (all five families), ours and DeepLab v3+ (four of five: SD1.5 is outside our training split) and Mesorch and TruFor (none). Every table states it beside each system.

**Scoring, fixed now (before any score is seen).** Both follow the official code. The changes we make are listed.
- **RADAR** (`C_infer_single-image.py`):
  - edge-padded to a square (`SquarePad`), bicubic resize to 896 × 896, ImageNet mean and std;
  - DINOv2 and Depth-Anything features, fusion block, projector, sigmoid;
  - bilinear resize to the longer side, then centre-cropped to the image size.
  - Checkpoint label `multimodal_15k_10inp`, 120 epochs, batch 4 (the README's defaults).
  - **Precision:** fp32, no autocast, PyTorch's default TF32 settings (matmul off, cuDNN on), as in the official script.
  - **Changes:** images are converted to RGB first (the script assumes RGB). The script draws a heat map and sets no localization threshold, so **0.5 on the sigmoid** is fixed here: the paper's detection threshold and the threshold used for ours, TruFor and DeepLab v3+.
- **Mesorch** (IMDL-BenCo `test.py`, `test_mesorch_f1.sh`):
  - model `Mesorch`, checkpoint `mesorch-98.pth`. At the pinned commit the repository's class is named `MesorchFull` (renamed on 28 Feb 2026 to avoid a clash with IMDL-BenCo's own `Mesorch`) and its `test.py` still imports `Mesorch`, so it fails to import. We build `MesorchFull` from the pinned `mesorch.py`. It is the same network as IMDL-BenCo 0.1.46's `Mesorch`: the two files differ only in comments and relative imports (checked 31 Dec 2026);
  - the checkpoint's `model` weights are loaded as the script does (`strict=False`); the run stops if any weight of the network is missing. Unexpected keys are recorded;
  - resize to 512 × 512 (`--if_resizing`: IMDL-BenCo's `get_albu_transforms('resize')`, loaded from the pinned wheel), ImageNet normalisation, sigmoid output;
  - **threshold 0.5** (the paper's and the script's `PixelF1(threshold=0.5)`).
  - **Precision:** fp32, as in the script.
  - **Change:** IMDL-BenCo scores the mask at 512 × 512. Here the map is resized bilinearly to the image size before the threshold, so every system is scored at the true mask's size.
- **Fidelity check (31 Dec, before scoring; replaces "within 1e-5"):**
  - **RADAR:** the official `infer()` of `C_infer_single-image.py` is run on 5 OpenSDID partial fakes (the first five of the frozen list's partial fakes), reading each file from disk. Only two things are changed: the weights are loaded with `weights_only=True`; its heat-map writer is replaced so the map is kept instead of drawn. Our path scores the same images from the decoded array.
  - **Mesorch:** `test.py` does not import at the pinned commit (above), so its path is rebuilt from IMDL-BenCo's loader (`Image.open(path).convert('RGB')`), the wheel's resize transform and the network, then the same bilinear resize. Our path uses the decoded array. This check therefore covers decoding and batching only.
    - **Made stronger before any run (1 Jan 2027, after a review of the notebook code):** the official steps are written out separately from our predictor, following IMDL-BenCo's dataset code (`pil_loader`, the all-zero mask fused to one channel, the wheel's 'resize' post-transform on the image and the mask list, a batch dict of size 1, `model(**batch)`). They are compared with our map at 512 × 512, before our one change (the bilinear resize to the image size). The pass rule is unchanged.
  - **Both paths use batch size 1** on the same device.
  - **Pass:** the largest absolute difference between the two maps is at most 1e-3 **and** at least 99.99% of pixels get the same 0.5-threshold label. Whether the largest difference is also within 1e-5 is recorded.
  - It runs in notebook 46a on CPU, before any GPU. The run stops on a failure.
- **Polarity check, RADAR (31 Dec, before scoring):** before any OpenSDID image is scored, RADAR is run on the repository's own example, `examples/example_tampered.png` (2048 × 1366). The repository ships no mask for it. By eye, the edit is the red motorcycle (the paper's figure 1 draws the edited region in red on the same colour scale), so a box is fixed now: x 650 to 1420, y 860 to 1230 (pixels).
  - **High means edited** if the mean score inside the box is above the mean outside it **and** the share of pixels at or above 0.5 is higher inside than outside.
  - If either fails, nothing is scored and Dhanush is told. The map is never flipped.
  - For information, the same two numbers are recorded on the 5 fidelity images against their true masks, for both systems.
- **Weights load (31 Dec, before scoring):** every downloaded checkpoint is loaded with `torch.load(..., weights_only=True)` (`upstream.load_checkpoint`), including the two scripts' own calls (they use `weights_only=False`) and the DINOv2 file that `torch.hub` fetches. Depth-Anything is a safetensors file. If any load fails, the notebook stops, names the types it refused. Dhanush is told. Nothing is loaded another way.
- **Never changed after scores are seen:** threshold, resize, checkpoint or precision. A failure to load or run is reported as such. No other setting is tried.

**Metrics.** These are the same as for ours, TruFor and DeepLab v3+ (A2), on the same 1,500 partial fakes against the same binarized true masks.
- Pooled and per-image MCC and IoU; the mark-every-pixel reference.
- Per editor: 300 images each.
- **Score histograms and an upper bound (31 Dec, before scoring):** RADAR has no official threshold, so **0.5 stays the main result**. For both systems, each image's record also keeps the histograms of its scores inside and outside the true mask (1,000 bins). From them the best single threshold over the 1,500 images is found and its pooled MCC is reported as **"upper bound: threshold chosen on the evaluation images"**. It never replaces the main result, is never compared with ours as a result and gets no interval.
- **Paired intervals:** ours minus each system, for pooled and per-image MCC and IoU, using our bf16 record (primary) and our full-fp32 record (sensitivity, already saved). 10,000 resamples, seed 42, clustered by photo id (1,500 distinct photos, so per image in effect). Per-editor intervals are descriptive.
- No new test and no Holm family: the comparisons are descriptive, with intervals.

**Rule, fixed now: if either beats us, the paper reports it.**
- **Beats us:** a higher pooled MCC than ours with the paired 95% interval excluding 0. The paper's OpenSDID table and its text say so, beside the overlap statement. The claim "our localization lead on OpenSDID" is then withdrawn for that system.
- **Higher point estimate, interval includes 0:** reported as such; no lead over that system is claimed.
- **Per editor:** any editor where a system is above us with the interval excluding 0 is named in the text.
- These hold in both of our precisions. A result that depends on the precision is reported as depending on it.

**Fresh estimate (L4, 2.74 CU/h; by balance = by rate × 1.48).**
- **Measured inputs:**
  - TruFor on the 2,500 OpenSDID images: 1,117.1 s (notebook 41, L4), 0.447 s per image.
  - Setup about 9 min (notebook 43).
  - Recent balance use against the rate count: notebook 41 0.94, notebooks 45a, 45 and 45b 0.88. The 1.48 rule is kept.
- **Per-image assumptions** (not measured; the notebook times the first 50 images and stops early if the projection exceeds the stop):
  - **RADAR:** two ViT-B/14 encoders at 896 × 896 (4,096 patches each) plus the fusion, in fp32. By our count about 2 TFLOPs per image, about twice TruFor at its input size. Planned at **0.9 s per image**.
  - **Mesorch:** 125 GFLOPs at 512 × 512 (paper, Table 3). Planned at TruFor's measured **0.45 s per image** as an upper bound: loading and resizing dominate.
- **Downloads and installs:** RADAR about 4 min (DINOv2 about 0.35 GB, Depth-Anything 0.39 GB, weights 38 MB); Mesorch about 4 min (`imdlbenco`, checkpoint 1.02 GB).

| Step | Minutes | CU by rate | CU by balance (× 1.48) |
|---|---|---|---|
| 1. RADAR, OpenSDID 1,500 (setup 9, downloads 4, scoring 22.5, metrics 1) | 36.5 | 1.67 | 2.47 |
| 2. Mesorch, OpenSDID 1,500, same session (downloads 4, scoring 11.2, metrics 1) | 16.2 | 0.74 | 1.09 |
| 1 + 2 in one session | 52.7 | 2.41 | **3.56** |
| 2 alone, own session (+ 9 setup) | 25.2 | 1.15 | 1.70 |
| 3a. RADAR, BR-Gen 6,000 (staging 3, scoring 90) | 93 | 4.25 | 6.29 |
| 3b. Mesorch, BR-Gen 6,000 (staging 3, scoring 45) | 48 | 2.19 | 3.24 |

- **Proposed cap for steps 1 and 2:** 4.5 CU by balance. The run stops at 4.1 with 0.4 spare, about 0.5 above the estimate. It uses the session ledger and the balance check (refuses a typed balance not below the last session's, unless overridden in writing). Parts are saved and resume after a stop.
- **BR-Gen** (steps 3a and 3b, 9.5 by balance together) does not fit with steps 1 and 2 in one cap. It needs its own approval. The balance is 22.78.
- **CPU first (notebooks 46a and 46):** notebook 46a runs on a CPU runtime: downloads, hashes, the `weights_only` loads, the polarity check and the fidelity check, then a PASS or FAIL gate file. Notebook 46 (L4) refuses to start without a PASS and with any file whose hash differs. 46a counts against the same 4.5 cap (estimated under 0.1 CU by balance).
- **Intervals on CPU (notebook 46b, added 31 Dec 2026 before any run):** the paired bootstraps take about 40 s per comparison and 50 s per editor table (measured here at 1,500 images and 10,000 resamples), about 6 min in all. On the L4 that is about 0.4 CU by balance, so notebook 46 saves the records and point values only, and notebook 46b (CPU, about 0.02 CU, stop at 0.1) computes the intervals, the per-editor tables and the upper bounds from the saved records, each file checked against its recorded hash. No number or rule changes; it counts against the same 4.5 cap.
- **Balance check:** notebooks 46a, 46 and 46b use the session ledger and `session.check_balance`. Under a written `BALANCE_OVERRIDE`, the earlier sessions' use is counted by rate (`session.run_spent`), so the stop still works.

**Not run and not claimed:** RADAR's and Mesorch's detection scores; the 500 partial reals and 500 fully generated images (localization is scored on partial fakes only, as in A2); any retraining or fine-tuning.

----

### 1 Jan 2027 — Stage 3b: one rerun of the gate under the RADAR authors' package versions (written after notebook 46a's FAIL and before any OpenSDID image was scored; post hoc; Dhanush asked for this plan on 1 Jan 2027)

**Result of notebook 46a (CPU, commit `6b4fdf1`, `stage3b_gate.json`): FAIL, on RADAR's polarity only.**
- Passed: every file hashed and recorded (`stage3b_files_sha256.json`); RADAR and Mesorch loaded with `weights_only=True`; Mesorch with no missing or unexpected keys; fidelity on the 5 images for both systems with a largest difference of 0.0.
- Failed: on its own example RADAR scored under 0.5 everywhere. The mean inside the box was 3.7e-7 and outside 4.3e-8; the share at 0.5 was 0 inside and 0 outside. The rule needs both to be higher inside, so the gate failed. The map was not flipped and nothing was scored.
- The same shows on OpenSDID (information only): RADAR scored near 0 on 3 of the 5 fidelity images and gave strong maps with higher scores inside the true mask on the other 2.
- Environment: Colab CPU with torch 2.14.1, transformers 5.24.1 and albumentations 2.0.8; 41.8 min; 0.056 CU by rate.

**Checked here before this plan (CPU, no Colab):**
- The box (650, 860, 1420, 1230) covers the inserted motorcycle in `examples/example_tampered.png`.
- Depth-Anything-V2-Base at the pinned revision gives identical last-layer features on the example (largest difference 0.0) under transformers 4.57.1 and 5.24.1, with RADAR's preprocessing at 896.
- Not checked here: RADAR end to end (its weights are on Google Drive and DINOv2's on a host this session cannot reach).

**The rerun (notebook 46c, CPU):** notebook 46a's cells with three changes only.
1. torch 2.8.0, torchvision 0.23.0 and transformers 4.57.1 (RADAR's `requirements.txt` at commit `06dba26e`) are installed first from PyPI and checked before anything else runs. huggingface_hub is held below 1.0, as transformers 4.57 requires. DINOv2's hub code stays at the pinned commit `7764ea0f` (the authors do not pin it).
2. The gate goes to its own file, `stage3b_gate_authors_versions.json`; 46a's FAIL file is kept.
3. Recorded as information only (no rule uses them): the largest score and the 99th percentile of RADAR's map on the example and the official script's own map on the example compared with ours.

**Unchanged:** the polarity rule (mean and share at 0.5 both higher inside the box), the box, the 0.5 threshold, the fidelity rule and its 5 images, the weights (checked against the SHA-256 that 46a recorded) and the `weights_only=True` loads. The map is never flipped.

**One try, with both outcomes fixed now:**
- **PASS:** both systems are scored in notebook 46 under these three versions, since the gate was passed under them (Mesorch's fidelity is rechecked in 46c under them). Notebook 46 is changed in a separate PR to read 46c's gate, install the same versions and refuse any other. That PR gives a fresh estimate with the install time (about 5 min on the L4, about 0.34 CU by balance).
- **FAIL:** RADAR is dropped. The text says that in our runs RADAR did not mark the edited region of its own example, under both Colab's and its authors' package versions and that it was not scored. No further tries. Mesorch alone goes to notebook 46 under Colab's versions (its 46a gate passed), in a separate PR with its own estimate.
- Either way 46a's FAIL is reported with 46c's result.

**Cost (inside the approved 4.5 CU Stage 3b cap, by balance, stop at 4.1):** 46a took 41.8 min; 46c adds about 5 min of install and 2 min for the official script on the example. Estimate about 50 min on CPU: 0.07 CU by rate, **about 0.1 by balance**. It stops at 0.3. Its session joins the Stage 3b ledger.
- After a PASS the whole of Stage 3b comes close to the stop: 46a about 0.08, 46c about 0.1, notebook 46 3.56 plus about 0.34 for the install, 46b about 0.02: about 4.1. If the fresh estimate for notebook 46 does not fit, the PR says so and asks for a cap change before any run.

----

### 1 Jan 2027 — Stage 3b: RADAR scored with its failed check disclosed (Dhanush changed the rule of 1 Jan 2027 after seeing notebook 46c's FAIL and the 5 fidelity images; written before any OpenSDID image is scored; post hoc)

**What happened, stated plainly.**
- RADAR's pre-registered polarity check **failed twice**: in notebook 46a (Colab's packages, `stage3b_gate.json`) and in notebook 46c (the authors' torch 2.8.0, torchvision 0.23.0 and transformers 4.57.1, `stage3b_gate_authors_versions.json`, gate file SHA-256 `b1656670be47…`). The numbers are identical in both: on its own example the mean score is 3.7e-7 inside the box and 4.3e-8 outside, no pixel reaches 0.5 anywhere and the largest score is 1.1e-6. The official script's own map on the example equals ours exactly (largest difference 0.0).
- The plan above said that after a second FAIL RADAR is dropped, with no further tries.
- **Dhanush changed this on 1 Jan 2027, after seeing that result and the per-image results on the 5 fidelity images.** This is a change made after seeing data, not a pre-registered step. Both FAIL files are kept unchanged and are reported.

**Dhanush's reason (checked against the files before writing it here).**
- The check was meant to test the direction of the map only (that high scores mean edited), so that a flipped map is never scored. The mean score is higher inside the edit on the example (3.7e-7 against 4.3e-8) and inside the true mask on all 5 fidelity images (46c: 3.8e-8 against 2.4e-8; 6.9e-8 against 3.7e-8; 0.68 against 0.066; 1.3e-7 against 5.9e-8; 0.99 against 0.34).
- The example's XMP metadata names Adobe Photoshop Web (2025.9.1.0), created and saved on 19 May 2025. Photoshop Web is not among the 10 inpainters RADAR was trained on (Stable Diffusion 1.4, 1.5, 2.1, 3 and 3.5, SDXL, Kandinsky 2.2 and 3.1, FLUX.1 schnell and dev; the RADAR paper, arXiv 2506.05466, Section 4.1). Adobe Firefly appears there only in the unseen test set. Which tool made the edit in the example is not stated by the authors.
- Against it, stated here too: RADAR's paper reports a conservative bias (precision over recall, Appendix D.1), which is consistent with no pixel at 0.5 on an unseen editor, but we did not test why. The change makes RADAR's entry weaker evidence than a system that passed its check.

**The new gate (replaces the polarity rule for RADAR only).**
- RADAR passes when the **mean score inside the box is above the mean outside** on its own example. The 0.5 share is no longer required.
- Every other check of the gate stays and must pass: the `weights_only=True` loads, Mesorch's keys, the fidelity rule on the 5 images for both systems and the file hashes recorded by 46a.
- **Nothing else changes:** threshold 0.5, the weights (SHA-256 as 46a recorded), the preprocessing, fp32 with PyTorch's TF32 defaults, the box and the images. The map is never flipped.
- Code: `stage3b.amended_gate` applies this to 46c's gate file; notebook 46 refuses to start unless it passes. Notebook 46 also checks the direction once more on the GPU before the first OpenSDID image, with the same rule; if it fails there, nothing is scored.

**Fixed now, before any OpenSDID image is scored by RADAR.**
- **If RADAR beats us** (pooled MCC higher with the paired 95% interval below 0 for ours minus RADAR), the paper reports it and **our lead claim over RADAR is dropped**.
- **If RADAR scores lower, we claim no lead over it**, whatever the interval. The code reports "lower than ours, interval above 0: reported; no lead claimed (its gate was changed)" (`stage3b_outcomes.verdict(..., lead_allowed=False)`).
- A higher RADAR point estimate with an interval including 0 is reported as such, as in the 31 Dec rule.
- Every RADAR number is labelled **"released weights, as run by us"**, with the failed check beside it: no pixel at 0.5 inside the edit on its own example, notebooks 46a and 46c.
- Mesorch keeps the 31 Dec rule unchanged (a lead may be claimed over Mesorch only with the interval above 0).

**Also reported (notebook 46b).**
- Every comparison once more **without the 5 fidelity images** seen before the rule was changed (1,495 images): `without_seen_vs_ours_bf16` and `_fp32` with each system alone on them.
- **How many images each system leaves with no pixel at 0.5** (`images_no_pixel_at_0.5`), for RADAR, Mesorch and ours.
- Per editor as before (descriptive), with no lead claimed over RADAR on any editor.

**One session, under the authors' versions.** RADAR and Mesorch are scored in one L4 session (notebook 46) under torch 2.8.0, torchvision 0.23.0 and transformers 4.57.1, installed first as in 46c. Mesorch passed its loads and its fidelity check under these versions in 46c (5 of 5, largest difference 0.0). Notebook 46 refuses to start if the installed versions differ from 46c's record.

**Budget (cap unchanged: 4.5 CU by balance for 46a, 46c, 46 and 46b together, stop at 4.1).**
- Used so far: 0.05 by balance (22.78 before 46a, 22.73 after 46c). Notebook 46 therefore stops at 4.5 − 0.05 − 0.4 = 4.05.
- Fresh estimate for notebook 46 (L4, 2.74 CU/h, × 1.48): setup 9, install 5, downloads 8, the example 0.5, RADAR scoring 22.5, Mesorch scoring 11.2, records 2: **58.2 min, 2.66 by rate, 3.93 by balance**. The per-image times are still the 31 Dec assumptions (0.9 s RADAR, 0.45 s Mesorch), not measured on the L4.
- The Mesorch guard is corrected to what Mesorch still needs when it starts: scoring 11.2 and records 1 min, **0.83 by balance**. The 1.09 of 31 Dec also counted its 4 min of downloads, which notebook 46 does in cell 5 before RADAR; with the 5 min install added, that figure would refuse Mesorch even at the planned pace.
- Notebook 46b: about 14 min of CPU, **0.03 by balance** (8 paired comparisons instead of 4).
- Total: 0.05 + 3.93 + 0.03 = **4.01**, under the stop of 4.1. The margin is thin: at the planned pace RADAR ends at about 3.11 and Mesorch needs 0.83, so Mesorch starts only if RADAR runs no more than about 7% slower than planned (0.12 CU, about 1.7 min of L4). If it does not start, what is scored is kept and Mesorch needs its own session (about 26 min with setup and install, about 1.8 by balance), which does not fit the cap: Claude then asks Dhanush before anything else runs.
- No GPU run until Dhanush confirms.

### 1 Jan 2027 — Stage 3b: notebook 46b's own stop raised from 0.1 to 0.3 CU (Dhanush, after its first run stopped; budget only, no analysis change)

**What happened.** Notebook 46b's first run (commit ff82788, balance 22.01 at the start) reached its own stop of 0.1 CU by balance after 50.8 min of CPU. RADAR's comparisons were all finished (6 paired comparisons against each of our two records, 10,000 resamples each, as planned); Mesorch's had not started. The plan's estimate of 14 min for both systems was wrong by a factor of about 7: the time per paired comparison was assumed, not measured.

**Change.** Dhanush raised notebook 46b's own stop to **0.3 CU by balance**. Nothing else changes: the same comparisons, the same 10,000 resamples and seed 42, the same verdict rules (no lead is ever claimed over RADAR), the same inputs checked against their recorded hashes.

**Fresh estimate (measured, not assumed).** About 50 min of CPU per system and 2 systems, with setup: about **100 min, 0.20 by balance** (0.08 CU/h × 1.48). The stop of 0.3 allows about 152 min, a margin of about 50%.

**The rerun recomputes RADAR too.** With the same seed, RADAR's numbers must equal the first run's; Claude checks this when reading the result. The first run's result and compute record are kept on Drive under a new name (`..._before_<time>.json`), not overwritten.

**Budget (cap unchanged: 4.5 CU by balance for 46a, 46c, 46 and 46b together, stop at 4.1).** Used so far by the balance Colab shows: 0.05 before notebook 46, 0.72 for notebook 46 (22.73 to 22.01) and at most 0.1 for 46b's first run: about 0.87. Notebook 46's compute record gives 1.21 by rate (0.44 h of L4), which is about 1.79 by balance, so the balance shown may not have caught up yet. Even then the total is about 1.94 + 0.20 = 2.14, well under the stop of 4.1.

### 1 Jan 2027 — Stage 3b results: RADAR and Mesorch on the 1,500 OpenSDID partial fakes (notebooks 46 and 46b; post hoc)

**Runs.** Notebook 46 (L4, main `ff82788`, result `a72c96bb5ed0…`) scored both systems under the RADAR authors' package versions (torch 2.8.0, torchvision 0.23.0, transformers 4.57.1). Every weight hash matched. The amended check passed on the runtime (mean inside 3.67e-7, above the mean outside, 4.31e-8). Notebook 46b (CPU, main `19b2602`, result `0cda959a60cd…`) computed the outcomes in its second run. RADAR's outcomes and our own records are identical to its first run, which stopped at its own stop (files kept as `*_before_2027-01-01T132330.json`).

**RADAR is reported only as:** "RADAR, released weights, as run by us; it failed the pre-registered check on its own example (no pixel at 0.5 inside the edit, notebooks 46a and 46c)". No lead over RADAR is claimed (rule of 1 Jan 2027).

**At 0.5, ours (bf16, the main record) minus each system, pooled MCC with paired 95% intervals (10,000 resamples, seed 42):**

| | RADAR (disclosed) | Mesorch |
|---|---|---|
| Their pooled MCC (ours 0.379) | 0.187 | 0.116 |
| Ours minus them | +0.192 [+0.156, +0.228] | +0.264 [+0.230, +0.297] |
| Without the 5 images seen in the gate (1,495) | +0.195 [+0.158, +0.231] | +0.266 [+0.232, +0.300] |
| Images with no pixel at 0.5 | 1,222 of 1,500 (1,219 of 1,495 without the seen) | 655 of 1,500 (654 of 1,495) |
| Verdict | lower than ours, interval above 0: reported; no lead claimed (its gate was changed) | our lead: interval above 0 |
| Upper bound (threshold chosen on these images; never the main result) | 0.196 at 0.007 | 0.180 at 0.003 |

- **Other measures (bf16):** RADAR per-image MCC +0.242 [+0.226, +0.259], pooled IoU +0.180 [+0.157, +0.203], per-image IoU +0.187 [+0.173, +0.200]. Mesorch +0.220 [+0.202, +0.237], +0.233 [+0.214, +0.252], +0.181 [+0.167, +0.195].
- **Our fp32 record:** the same verdicts. Pooled MCC ours minus RADAR +0.187 [+0.151, +0.222], minus Mesorch +0.258 [+0.225, +0.290].
- **Per editor (pooled MCC, ours bf16 minus them; descriptive):**
  - RADAR: FLUX +0.009 [−0.076, +0.099], interval includes 0. SD1.5 +0.266, SD2 +0.264, SD3 +0.207 and SDXL +0.213, all intervals above 0.
  - Mesorch: all 5 editors above 0, FLUX the smallest (+0.131 [+0.051, +0.206]).
  - Neither system is above us on any editor, in either precision.
- **For the r19 text:**
  - The RADAR disclosure goes beside every RADAR number.
  - No lead over RADAR is claimed, overall or per editor.
  - RADAR marks no pixel at 0.5 on 81% of the partial fakes, consistent with the conservative localisation (precision over recall) its paper reports (Appendix D.1).
  - Mesorch is reported as "released weights, as run by us".

**Compute, by balance (cap 4.5, stop 4.1):**
- 46a 0.02 and 46c 0.03.
- Notebook 46 and 46b's first run together 0.97 (22.73 → 21.76). The display read 22.01 after notebook 46 and had not caught up; 46b's first run used at most its stop of 0.1.
- 46b's second run 0.03.
- **Total 1.05** (22.78 → 21.73, Dhanush). By rate: 0.056 + 0.053 + 1.208 + 0.068 + 0.034 = 1.42.

---

### 1 Jan 2027 — Batch 2 plan: qualitative example masks (c), CLIP patch probe on BR-Gen (g) and Qwen3-VL-8B (e) (written before any run; post hoc; NOT YET APPROVED for GPU)

**Status.** Code, notebooks and dry runs only. **No GPU run is approved yet.** Colab balance remaining after Stage 3b: **21.73 CU**.

All three items are **post hoc** (added after the main results were seen) and follow the standing rules:
- fixed caps by balance, each stopping with **0.4 CU to spare** (`BALANCE_FACTOR = 1.48`; L4 2.74, T4 1.28, CPU 0.08 CU/h);
- session ledger per item (`check_balance`, `run_spent`, `close_entry`), keeping earlier files via `keep_earlier`;
- no dataset pixels committed to the public repository (outputs go to Drive `MyDrive/Paper 1/runs/batch2/`);
- bf16 stays our main record; nothing in earlier tables, rules or verdicts is changed.

| Item | Notebook | Runtime | Proposed cap (by balance) | Stop at | Purpose (r17 review rank) |
|---|---|---|---|---|---|
| **c** Example masks | `47_batch2_example_masks.ipynb` | CPU / L4 | **2.5 CU** | **2.1 CU** | Qualitative comparison grid on fixed, non-cherry-picked images (Rank 8) |
| **g** CLIP patch probe on BR-Gen | `48_batch2_clip_patch_probe.ipynb` | L4 | **1.0 CU** | **0.6 CU** | Weak control for the semantic-only / fusion localization question (Rank 3) |
| **e** Qwen3-VL-8B (3 conditions) | `49_batch2_qwen3vl.ipynb` | L4 | **6.0 CU** | **5.6 CU** | Current MLLM baseline, paired image by image on the 486-image MLLM subset (Rank 4) |

Total proposed caps across Batch 2: **9.5 CU** (leaving **12.23 CU** if all three run to their full caps; actual estimates are lower). Batch 3 (**f**, DeepLab v3+ retrain, cap 7.0 CU) and deferred items (**S** SIDA-7B text, **h** ablations, **BR-Gen** RADAR/Mesorch) remain unapproved and are stated as limitations unless separately approved.

#### c. Qualitative example masks (notebook 47; cap 2.5 CU, stop 2.1 CU)

- **Selection rule (fixed before viewing any mask):** deterministic stratified selection by saved per-image **IoU** (from the official bf16 seed-42 records, matching the pre-submission review report's primary BR-Gen/DiffSeg30k metric) with **12 images total**:
  - **BR-Gen (6 images, unseen editors):** 2 successes (highest IoU among `ImageNet` / `Places` / `COCO` strata), 2 median (closest to stratum median IoU), 2 failures (lowest IoU with non-empty prediction or worst missed mask, tie-broken by lowest SHA-256 of `"42:" + uid`).
  - **OpenSDID partial fakes (6 images, from the frozen 1,500 list):** 2 successes (top IoU), 2 median, 2 failures (lowest IoU, including at least one `FLUX` image because FLUX is the documented weak case).
- **Columns rendered (on Drive only, never committed):** Input image, Ground-truth mask, EviGround (bf16 seed 42), DeepLab v3+ (R2), TruFor, and — on OpenSDID — RADAR (labelled "released weights, as run by us; failed pre-reg gate") and Mesorch. On BR-Gen, SIDA-7B is included when its saved mask is available.
- **Licence check (recorded per selected image in `example_masks_manifest.json`):**
  - OpenSDID: **CC BY-SA 4.0** (source photos from megalith-10m; derived journal figure must carry attribution and share-alike notice — flag for publisher policy before publication).
  - BR-Gen: source dataset recorded (`COCO` / `ImageNet` / `Places`); ImageNet and Places restrict redistribution of raw images, so the manifest marks `redistribute_raw: false` and `journal_figure_check_required: true`.
- **Outputs:** `runs/batch2/example_masks_manifest.json`, PNG/PDF grids on Drive, `compute_batch2_c.json`. Zero pixels leave Drive.

#### g. CLIP patch probe on BR-Gen (notebook 48; cap 1.0 CU, stop 0.6 CU)

- **Label (required everywhere):** **"weak control: linear patch probe on frozen CLIP ViT-L/14 features without LoRA"**. It does **not** replace the full control (CLIP ViT-L/14 encoder with a light decoder trained with the same augmentation), which remains a stated limitation.
- **Method:** reuses `eviground.baselines.clip_probe` (`PatchProbes` / `ProbeHead`) with the pinned frozen CLIP ViT-L/14 features (no LoRA). Uses the saved unified-model patch probe weights when present; otherwise stops with a clear error rather than retraining silently.
- **Evaluation set:** all **6,000 BR-Gen** images (and the **5,995** TruFor-matched subset, plus the **four unseen editors** and **clean ImageNet + Places** subsets).
- **Metrics:** pooled and per-image IoU and MCC (10,000-resample paired bootstrap 95% CIs clustered by source photo, seed 42) for **ours (unified, bf16) minus patch probe** and **semantic-only arm minus patch probe**, plus mark-every-pixel reference.
- **Outputs:** `runs/batch2/clip_patch_probe_brgen.jsonl`, `runs/batch2/clip_patch_probe_brgen_summary.json`, `compute_batch2_g.json`.

#### e. Qwen3-VL-8B baseline on the 486-image MLLM subset (notebook 49; cap 6.0 CU, stop 5.6 CU)

- **Model:** `Qwen/Qwen3-VL-8B-Instruct` (Hugging Face; exact commit revision SHA recorded at runtime before scoring; loaded in bf16, greedy decoding `temperature=0`, `max_new_tokens=512`, batch size 1).
- **Timing gate (first 20 images):** times all 3 conditions on the first 20 images and projects total runtime for all 486 images. If the projected balance CU exceeds `STOP_AT`, the notebook stops immediately after saving the 20 paired images and reports the projection.
- **Paired execution order (image by image):** for each image `i` in the frozen 486-image MLLM subset (in deterministic sorted `uid` order), run all **3 conditions** before advancing to image `i + 1`, appending to `qwen3vl_records.jsonl` after every image so any cap stop leaves a **100% paired** prefix:
  1. `image_only` — the image with the report schema prompt (no detector output).
  2. `image_verdict` — the image plus EviGround's detector verdict (`label_pred` and class scores `p_real`, `p_generated`, `p_edited`).
  3. `image_full_record` — the image plus EviGround's full structured evidence record (ID-tagged items, excluding ground truth).
- **Scoring:** same box-filtering rule as the main table (claims typed `edited_region` plus untyped claims with a valid box) **and** the all-boxes row (every claim carrying a box). Uses `verifier.hr_gt_counts` / `report_scores` for verdict error, region error, HR-GT and image/region recall, with paired image-bootstrap 95% CIs (10,000 resamples, seed 42) between conditions and against EviGround.
- **Outputs:** `runs/batch2/qwen3vl_records.jsonl`, `runs/batch2/qwen3vl_summary.json`, `runs/batch2/qwen3vl_timing.json`, `compute_batch2_e.json`.

#### Kaggle T4 execution update (1 Jan 2027, before any run)

To preserve the remaining **21.73 Colab CU**, notebooks **47**, **48** and **49** are configured to run on **Kaggle T4 GPUs** (`0.0` Colab CU; wall-clock caps inside Kaggle's 12 h session limit, `/kaggle/working` for outputs, `/kaggle/input` for attached read-only datasets):

| Item | Notebook | Kaggle hardware | Wall-clock cap | Precision / quantization note |
|---|---|---|---|---|
| **c** Example masks | `47_batch2_example_masks.ipynb` | CPU or 1×T4 | **2.0 h** | Renders cached masks; no model rerun needed if masks are attached. |
| **g** CLIP patch probe (BR-Gen) | `48_batch2_clip_patch_probe.ipynb` | 1×T4 (16 GB) | **2.0 h** | T4 has no native bf16; uses **fp32** (or fp16) and records exact dtype in summary. |
| **e** Qwen3-VL-8B (3 paired conditions) | `49_batch2_qwen3vl.ipynb` | **2×T4 (32 GB)** preferred, or 1×T4 | **8.0 h** | **2×T4:** `float16` with `device_map="auto"`. **1×T4 fallback:** 4-bit NF4 (`bitsandbytes`); exact dtype/quantization recorded in every output JSON and stated in the paper. |

- All Colab budget/ledger logic remains supported if switched back to `PLATFORM = 'colab'`.
- Datasets/weights/inputs must be attached as private Kaggle Datasets (or downloaded via Kaggle Secrets — never hardcoded tokens). Outputs saved under `/kaggle/working/Paper1_batch2/` should be downloaded/uploaded back to `MyDrive/Paper 1/runs/batch2/`.

#### 1 Jan 2027 — Batch 2 (g) result: CLIP linear patch probe on BR-Gen (notebook 48; Kaggle T4; post hoc)

- **Label (required everywhere):** **"weak control: linear patch probe on frozen CLIP ViT-L/14 features without LoRA"**.
- **Runtime:** Kaggle `Tesla T4` (`fp32`, `0.0` Colab CU; `review/remaining-r17` @ `bac034e` with `pw.reshape(-1, 1)` fix).
- **Inputs pulled via `GDRIVE_TOKEN`:** `probe_unified.pt` (`head.patch_w` shape `(1024, 1)`, `head.patch_b` shape `(1,)`) and `p3_brgen.tar` (6,000 `.image.png`/`.mask.png` pairs).
- **Outputs uploaded to Google Drive `runs/batch2/clip_patch_probe/`:** `batch2_g_sessions.json`, `clip_patch_probe_brgen.jsonl`, `clip_patch_probe_brgen_summary.json`, `compute_batch2_g.json`.
- **Results (6,000 BR-Gen images, threshold 0.5, exact pooled counts):**
  - `tp = 505,868,654`, `fp = 282,564,683`, `fn = 441,956,606`, `tn = 452,280,782`
  - **Pooled MCC:** **`0.1483`** (vs. EviGround unified `0.254` and DeepLab v3+ `0.160`)
  - **Pooled IoU:** **`0.4111`** (vs. EviGround unified `0.389` and mark-every-pixel `0.563`)
  - **Per-image IoU:** **`0.3497`**
- **Note for r19:** this is a weak control only (linear patch probe without LoRA, not a CLIP ViT-L/14 + light decoder trained with matching augmentation); note the `fp32` T4 precision alongside EviGround's `bf16` main record.

---

### 2 Jan 2027 — Batch 3 (f) plan: DeepLab v3+ retrained on full training index with matching augmentation (notebook 50; Kaggle T4; written before any run; post hoc)

- **Purpose (r17 review Rank 3):** address the unequal-training-data critique of R2 (`deeplab.py`, which trained only on DiffSeg30k + COCO with horizontal flips). Retrain DeepLab v3+ (`resnet50`, pinned ImageNet weights `smp-hub/resnet50.imagenet@00cb74e366966d59cd9a35af57e618af9f88efe9`) on **all** `split == "train"` rows across our full packed shards (GenImage, SID-Set, DiffSeg30k, COCO) with **matching EviGround augmentation** (`eviground.data.transforms.Augment`: resize 0.5–1.5x, horizontal flip, JPEG 60–100, blur σ 0–2, noise σ 0–3/255).
- **Training recipe:** 512 × 512 crops (padded pixels masked out of BCE loss), SGD lr 0.01, momentum 0.9, weight decay 5e-4, poly decay 0.9, batch 8, **20,000 iterations**, seed 42; last iteration is the model.
- **Hardware & precision (Kaggle `GPU T4 x2`, `0.0` Colab CU):** Tesla T4 (`sm_75`) has no native bfloat16, so training and sliding-window inference use **`float16` autocast + `GradScaler`** (recorded explicitly in every output JSON). Wall-clock cap: **10.5 h** per Kaggle session (checkpoints saved every 500 iterations to `last.pt` and synced to Drive `runs/batch3/deeplab_full/` so multi-session resume is seamless).
- **Evaluation:** sliding 512 × 512 windows (stride 384, threshold 0.5) on **DiffSeg30k held-out editors (P2)**, **BR-Gen (P3, 6,000)**, and **OpenSDID (1,500 partial fakes)**; pooled & per-image IoU and MCC with paired bootstrap 95% CIs against EviGround (`bf16` main record).
- **Label:** `"DeepLab v3+ (ResNet-50), trained on full training index with matching augmentation; post hoc (Batch 3 f)"`.

#### 2 Jan 2027 — Batch 3 (f) result: DeepLab v3+ full training index + matching augmentation (notebook 50; Kaggle T4; post hoc)

- **Runtime & precision:** Kaggle `Tesla T4` (`0.0` Colab CU), `20,000` iterations, `float16` autocast + `GradScaler`, `review/remaining-r17` (with `KaggleShardReader`, matching `Augment`, and extension-agnostic `.image.`/`.mask.` tar scoring).
- **Results (threshold `0.5`, sliding 512 × 512 windows with stride 384):**
  - **BR-Gen (6,000 images):** pooled MCC **`0.0656`**, pooled IoU **`0.0367`**, per-image IoU **`0.0262`** (`tp = 35,240,214`, `fp = 11,370,589`, `fn = 912,585,046`, `tn = 723,474,876`).
  - **OpenSDID (1,500 partial fakes):** pooled MCC **`0.1098`**, pooled IoU **`0.0294`**, per-image IoU **`0.0149`** (`tp = 5,549,550`, `fp = 3,223,432`, `fn = 180,236,114`, `tn = 868,279,105`).
  - **P2 (`p2.tar` + `p2_manifest.json`, all 2,434 DiffSeg30k held-out images, A0 AI-base-as-0 rule):** pooled MCC **`0.2738`**, pooled IoU **`0.3098`**, per-image IoU **`0.2571`** (`tp = 168,661,719`, `fp = 107,717,209`, `fn = 268,089,760`, `tn = 630,571,510`; note all 2,434 P2 images are scored here, whereas main-text P2 excludes the CP4 dev hold-out to leave 1,948).
- **Note for r19:** When trained uniformly across all `split == "train"` rows (which include GenImage and SID-Set all-zero masks as well as DiffSeg30k and COCO) with matching EviGround augmentation, DeepLab v3+ under-predicts edited pixels and trails EviGround across all three datasets (`P2 MCC 0.2738` vs `0.492`, `BR-Gen MCC 0.0656` vs `0.254`, `OpenSDID MCC 0.1098` vs `0.379`) as well as the DiffSeg30k+COCO R2 DeepLab v3+ baseline.

