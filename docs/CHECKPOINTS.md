# Verification checkpoints (CP0–CP10)

Criteria are defined in section 9.1 of the Research Specification. The day for each checkpoint is in the 15-day execution plan.

Claude Code: after each checkpoint, fill in its entry below. Record what was run, the exact numbers, the run folder or commit, and PASS or FAIL against the criteria. Do not start the next stage while a checkpoint is FAIL. Dhanush verifies each entry and initials it.

| CP | Day | Stage | Status | Verified by |
|----|-----|-------|--------|-------------|
| CP0 | 1 | Environment | **PASS** (11 Nov 2026) | DHANUSH|
| CP1 | 2 | Data integrity and leakage | **PASS** (14 Nov 2026, run 5, DiffSeg30k mask reading; runs 1–4 below) | DHANUSH|
| CP2 | 4 | Model build | **PASS** (15 Nov 2026, notebook 05 on an L4; script verdict, verified by Dhanush) |DHANUSH |
| CP3 | 5 | Training health | **PASS** (seed 42, both models; notebook 06 on an L4, 15–16 Nov 2026; script verdict, verified by Dhanush) |DHANUSH |
| CP4 | 6 | Generalization gate | **FAIL** (G1 and G2; RF PASS; one fix used, no second fix; 17–18 Nov 2026; Dhanush's decision: the one fix stays with the unified model, G1 recorded as failed, the claims narrowed) | |
| CP5 | 7 | Evidence faithfulness | **FAIL** (19 Nov, notebook 14; repaired token-deletion test 24 Nov, notebook 15: both maps pass deletion, decoder fails randomization SSIM 0.546, Grad-CAM++ fails EPG 1.38×; fallback: decoder primary) | |
| CP6 | 8 | Grounded explanations | **FAIL on criterion 2** (27 Nov 2026): 7 of 30 reports read are unsupported, every one a wrong detector verdict restated faithfully; 0 claims unsupported by their evidence. Criteria 1, 3 and 4 pass | |
| CP7 | 10 | Full benchmark | pending | |
| CP8 | 11 | Claims-Edit case study | **FAIL on the drop rule** (28 Nov 2026): 21 of 150 photos have no instance covering 2–40% (mask rule) and 3 of 129 edits were not visible, (21 + 3)/150 = 0.16 > 0.10. 126 pairs generated; C4 (P7 metrics) not run (ANALYSIS_PLAN, 15 Dec 2026) | |
| CP9 | 14 | Ablations, statistics, human study | pending (scope: ANALYSIS_PLAN 16 Dec 2026; human study and ablations 1, 3, 6 and the trace-only arm not run) | |
| CP10 | 15 | Manuscript integrity | pending | |

## Entry template (copy once per checkpoint)

### CPn — <stage> — <date>

- **Run / commit:** `runs/...` · `git <short sha>`
- **What was run:** commands or notebook cells
- **Numbers:** each pass criterion with its measured value
- **Result:** PASS | FAIL
- **If FAIL:** fix applied, re-run result, or fallback taken (and why)
- **Verified by Dhanush:** ☑ (the 30-report read, 27 Nov)

---

### CP0 — Environment — 2026-11-11

- **Run / commit:** branch `m1-environment` · `git 45a9329` · CI run [42877556236](https://github.com/DHANUSHKUMMARI/Paper1/actions/runs/42877556236)
- **What was run:** `ruff check src tests`; `pytest -q`; `python -m eviground.utils.repo_audit --history`; `EVIGROUND_DRY_RUN=1 pytest -q --nbmake notebooks/00_setup_and_data.ipynb`. Locally in the build sandbox (Python 3.13.18, torch 2.15.0, CPU) and in GitHub Actions (Python 3.10 and 3.12, CPU).
- **Numbers, against the pass criteria of Research Specification 9.1:**

| Criterion | Measured | Result |
|-----------|----------|--------|
| All tests pass in CI | Python 3.10: success; Python 3.12: success (lint, tests, audit, notebook dry run all green) | PASS |
| All tests pass locally | 52 passed, 0 failed, 0 skipped | PASS |
| No tokens in the repository | 0 findings in 38 tracked files; 0 findings across all 5 commits (36 blobs), including inside the `.docx` | PASS |
| No dataset, checkpoint or secret file tracked | 0 forbidden files; 0 images outside `docs/`; largest tracked file 40 KB (limit 5 MB) | PASS |
| `.gitignore` works | 9 of 9 sample data, checkpoint and secret paths ignored; 3 of 3 source paths not ignored | PASS |
| Layout under `src/eviground/` | `data`, `models`, `train`, `eval`, `explain`, `baselines`, `utils` present; 19 of 19 required paths exist | PASS |
| All tests pass in a fresh Colab runtime (mount Drive, clone, `pytest`) | 52 of 52 tests passed; Drive mounted; repository audit ok (40 tracked files, 0 findings); commit `dc6fdc2` | PASS |

- **Colab run (by Dhanush), 2026-11-11 16:16 UTC:** `notebooks/00_setup_and_data.ipynb` on a CPU runtime, commit `dc6fdc2`. Record: Drive `Paper 1/runs/checkpoints/cp0_colab.json`; package versions: `requirements.lock.txt` in the same folder.

| Item | Value from `cp0_colab.json` |
|------|------------------------------|
| Status | PASS |
| Tests | passed, 52 of 52 |
| Repository audit | ok: 40 tracked files, 0 tracked-file, secret, .gitignore or structure findings (shallow clone: 1 commit, 35 blobs; full history is scanned in CI) |
| Runtime | Python 3.13.18, torch 2.14.1 (CPU build), no GPU |
| Key library versions | transformers 5.22.1, peft 0.21.2, timm 1.0.31, numpy 2.4.6, omegaconf 2.4.0 |
| Drive | mounted at `/content/drive/MyDrive/Paper 1`; free space reported by the mount: 109.7 GB |
| Dataset folders seen | 01_GenImage, 02_DiffSeg30k, 03_SID-Set, 04_BR-Gen, 05_Chameleon, 06_MMTD-Set, 07_FaceForensics++_optional, plus `Chameleon.zip` and `INVENTORY.csv` |

- **Result: PASS.** Every CP0 criterion is met in the build sandbox, in CI and in Colab.
- **Carried forward to later checkpoints:** (1) this run used a CPU runtime, so the GPU is first exercised at CP2; (2) Colab ships transformers 5.x, so the CLIP layer names targeted by LoRA are asserted at CP2; (3) `bitsandbytes`, `grad-cam` and `diffusers` inpainting are not needed yet and are installed and locked when first used; (4) whether each dataset folder is complete (`_DONE` markers, file counts) is checked at CP1, not here.
- **Not checked by this checkpoint:** the Drive copy of the downloader notebook, and whether the tokens pasted in chat on 10 Nov were rotated (only Dhanush can confirm).
- **Verified by Dhanush:** PASS

---

### CP1 — Data integrity and leakage — 2026-11-14

- **Run / commit:** Colab CPU runtime, `main` at `git a14d717`; record Drive
  `Paper 1/runs/checkpoints/cp1_data_integrity.json` (written 2026-11-14 09:28 UTC); sample grids
  and `manifest_cp1.csv.gz` in `Paper 1/runs/checkpoints/cp1/`. Wall time 161.5 min (Cells 1–5;
  `run_cp1` itself 5,715.7 s). CU not recorded.
- **What was run:** `notebooks/01_cp1_data_integrity.ipynb`, Cells 1–5 (`ensure_data('cp1',
  stage_local=True)`, `run_cp1` with 3,000 sampler crops per class, seed 42). COCO negatives were
  still prepared with the earlier rule (shorter side 1024, centre crop 1024); the DiffSeg30k-size
  rule decided on 14 Nov is not yet in this run.
- **Scanned:** 255,999 images (COCO 5,000; DiffSeg30k 34,999; GenImage SD v1.4 80,000; GenImage
  Validation 100,000; SID-Set 36,000); 0 unreadable; local copies complete (80,000 / 70,000 /
  48,000 / 5,000 files).
- **Numbers, against the pass criteria of Research Specification 9.1 (rev 49):**

| Criterion | Measured | Result |
|-----------|----------|--------|
| 0 duplicate image hashes across train / val / test | 169 file-hash groups and 169 pixel-hash groups shared across splits (test+train 149, test+val 14, train+val 6); all 20 recorded examples are GenImage SD v1.4 training "nature" (ImageNet train) = GenImage Validation "nature" (ImageNet val) images. Within-split duplicate groups (reported only): 70 | **FAIL** |
| Class counts equal the manifests | all 13 (source, split, class) counts equal (e.g. SD v1.4 40,000 + 40,000; DiffSeg30k 28,998 / 6,001; SID-Set 10,000 / 2,000 per class; COCO 5,000) | PASS |
| Metadata classifier (format, JPEG quality, crop size) ≤ 60% real vs not real | 0.5353 balanced accuracy on 7,866 harmonized crops (format 0.50, JPEG quality 0.5353, crop width 0.50, crop height 0.50); three classes 0.3821 | PASS |
| Blockiness per class: a clear class difference means stop and ask | harmonized medians: GenImage real 1.0156 / generated 1.0451; SID-Set real 1.2586 / synthetic 1.2984 / tampered 1.3267; DiffSeg30k edited 1.0222; COCO real 1.0501. Separation above 0.60: GenImage generated vs real 0.6675; SID-Set tampered vs real 0.6587; all sources (sampler mix) generated vs edited 0.6089 | **stop and ask** |

- **Near-duplicates of test images in train + val** (pHash Hamming ≤ 6; more than 1% means stop and
  ask): P1 GenImage Validation 193 of 100,000 (0.19%); P2 DiffSeg30k Glide/Kolors 33 of 2,809
  (**1.18%**, 30 of them nearest to SID-Set training tampered images); P3b SID-Set validation 353 of
  6,000 (**5.88%**, 315 nearest to SID-Set training images, 35 to DiffSeg30k); P7 Claims-Edit 1 of 150
  (0.67%, an identical SID-Set training real image). COCO negatives dropped as near-duplicates of a
  test image: 10 of 4,850.
- **Other diagnostics:** DiffSeg30k mask values {0,…,8}, PNG mode L, no size mismatch; roles: train
  pool 12,746, excluded hold-out 11,252, **excluded with an empty mask 5,000**, P2 test 2,809, unused
  validation 3,192. Harmonization: GenImage real kept 35,811, too small 4,189; SID-Set real
  recompressed to 75 / 4:2:0 8,800, kept 1,000, skipped below 75: 193, no quality: 7. Crops: 1,134 of
  9,000 draws failed the 1–90% edited share in 10 tries (DiffSeg30k 948 of 2,000 edited draws
  succeeded). Diagnostics (not criteria): original size 0.818, harmonized file bytes 0.6151, raw
  files 0.8715.
- **Result:** **FAIL** (cross-split duplicates), with two stop-and-ask flags (near-duplicates over 1%
  in P2 and P3b; blockiness class differences). Reported to Dhanush with proposed fixes; nothing
  changed until he decides.
- **Verified by Dhanush:** ☐

### CP1 run 2 — Data integrity and leakage — 2026-11-14

- **Run / commit:** Colab CPU runtime, `main` at `git c001cb2` (fixes of PR #12); record Drive
  `Paper 1/runs/checkpoints/cp1_data_integrity.json` (written 2026-11-14 10:35 UTC, replacing run 1's
  file; run 1's numbers are in the entry above). Wall time 25.7 min (scan reused from run 1).
  CU not recorded.
- **What was run:** `notebooks/01_cp1_data_integrity.ipynb`, Cells 1–5. Local copies checked file by
  file: 80,000 / 70,000 / 48,000 / 5,000 files, 0 missing, 0 other size, 0 extra.
- **Left out of training** (test sets unchanged): 28 exact duplicates of test images (GenImage → P1);
  467 near-duplicates (pHash ≤ 6): GenImage 128 → P1, 2 → P3b; DiffSeg30k 16 → P1, 58 → P2, 118 → P3b;
  SID-Set 14 → P1, 1 → P2, 117 → P3b, 1 → P7; COCO 12 → P1; 10,000 SID-Set tampered (fallback).
  DiffSeg30k unedited images in training as real negatives: 4,370 train + 486 val. COCO negatives
  at DiffSeg30k sizes: 176 unchanged, 478 cropped, 180 downscaled, 4,016 upscaled.
- **Numbers, against the pass criteria of Research Specification 9.1 (rev 49):**

| Criterion | Measured | Result |
|-----------|----------|--------|
| 0 duplicate image hashes across train / val / test | 0 file-hash and 0 pixel-hash groups across splits (within-split groups, reported only: 43) | PASS |
| Class counts equal the manifests | all 13 equal | PASS |
| Metadata classifier (format, JPEG quality, crop size) ≤ 60% real vs not real | 0.5411 on 7,426 harmonized crops (JPEG quality alone 0.5411; format, crop width, crop height 0.50); three classes 0.4294 | PASS |
| Blockiness per class: a clear class difference means stop and ask | harmonized medians: GenImage real 1.0158 / generated 1.0406; SID-Set real 1.2515 / synthetic 1.2827; DiffSeg30k real 1.0241 / edited 1.0383; COCO 1.0408. Above 0.60: GenImage generated vs real 0.6675; all sources (sampler mix) real vs edited 0.6205, generated vs edited 0.642 | **stop and ask** |

- **Near-duplicates of test images in train + val** (pHash ≤ 6): 0 in P1, P2, P3b and P7 (at ≤ 8:
  791, 50, 272, 0).
- **Diagnostics for the blockiness stop:** GenImage generated vs real separates already on the raw
  files (0.6225) and on mid-block lines of the raw files, where JPEG puts no edges (0.6575; medians
  1.0066 vs 0.9955): a trace of the generator, not of the harmonization. The pooled separations against
  "edited" come from SID-Set's quality-75 images being one third of real and generated but absent from
  edited since SID-Set tampered left training.
- **Decisions by Dhanush (14 Nov 2026):** accept GenImage's difference as a generator trace (reported,
  not a stop); compress one seeded third of DiffSeg30k edited training images at quality 75, 4:2:0, so
  quality-75 images make up one third of every class. Run 3 measures the result.
- **Other diagnostics:** metadata original size 0.7575, harmonized file bytes 0.5326, raw files
  0.7948; crops: 1,574 of 9,000 draws failed the 1–90% edited share in 10 tries (DiffSeg30k edited:
  1,426 of 3,000 succeeded).
- **Result:** criteria met; **stop and ask** on blockiness, resolved by the decisions above; CP1
  is recorded as PASS only after run 3.
- **Verified by Dhanush:** ☐

### CP1 run 3 — Data integrity and leakage — 2026-11-14 — **PASS**

- **Run / commit:** Colab CPU runtime, `main` at `git 2feec5a` (decisions of run 2 merged in PR #13);
  record Drive `Paper 1/runs/checkpoints/cp1_data_integrity.json` (written 2026-11-14 11:19 UTC;
  replaces the run-2 file, whose numbers are in the entry above); sample grids and
  `manifest_cp1.csv.gz` in `Paper 1/runs/checkpoints/cp1/`. Wall time 21.5 min (scan reused).
  CU not recorded.
- **What was run:** `notebooks/01_cp1_data_integrity.ipynb`, Cells 1–5. Local copies checked file by
  file: 80,000 / 70,000 / 48,000 / 5,000 files, 0 missing, 0 other size, 0 extra. 255,999 images
  indexed, 0 unreadable.
- **Left out of training** (test sets unchanged): 28 exact and 467 near duplicates of test images,
  10,000 SID-Set tampered. DiffSeg30k edited harmonization: 8,431 with the GenImage real
  distribution, 4,220 at quality 75 / 4:2:0 (the seeded third), 47 too small.
- **Numbers, against the pass criteria of Research Specification 9.1 (rev 49):**

| Criterion | Measured | Result |
|-----------|----------|--------|
| 0 duplicate image hashes across train / val / test | 0 file-hash and 0 pixel-hash groups across splits (within-split groups, reported only: 43) | PASS |
| Class counts equal the manifests | 13 of 13 equal | PASS |
| Metadata classifier (format, JPEG quality, crop size) ≤ 60% real vs not real | 0.5089 on 7,426 harmonized crops (JPEG quality alone 0.5089; format, crop width, crop height 0.50); three classes 0.3451 | PASS |
| Blockiness per class: a clear class difference means stop and ask | harmonized medians: GenImage real 1.0158 / generated 1.0406; SID-Set real 1.2515 / synthetic 1.2827; DiffSeg30k real 1.0241 / edited 1.0765; COCO 1.0408. Separations: DiffSeg30k edited vs real 0.5904; SID-Set synthetic vs real 0.5825; sampler mix real vs not real 0.5472, real vs generated 0.5917, real vs edited 0.4675, generated vs edited 0.5717. No clear difference; GenImage generated vs real 0.6675 reported as accepted (generator trace, decision of 14 Nov 2026) | PASS (no stop) |

- **Near-duplicates of test images in train + val** (pHash ≤ 6): 0 in P1, P2, P3b and P7 (at ≤ 8:
  791, 50, 272, 0). DiffSeg30k mask values {0,…,8}.
- **Diagnostics (not criteria):** metadata with subsampling 0.512, original size
  0.7575, harmonized file bytes 0.5461, raw files 0.7948; crops: 1,574 of 9,000 draws
  failed the 1–90% edited share in 10 tries (DiffSeg30k edited: 1,426 of 3,000 succeeded); COCO
  negatives at DiffSeg30k sizes: 176 unchanged, 478 cropped, 180 downscaled, 4,016 upscaled.
- **Result:** **PASS**. All three criteria met and no stop flag (the GenImage generator trace is
  accepted and reported).
- **Verified by Dhanush:** ☐

### CP1 run 4 — Data integrity and leakage — 2026-11-14 — **PASS**

- **Run / commit:** Colab CPU runtime, `main` at `git 0f8b35c` (spec-review design merged in PR #15);
  record Drive `Paper 1/runs/checkpoints/cp1_data_integrity.json` (written 2026-11-14 15:54 UTC;
  replaces the run-3 file, whose numbers are in the entry above); sample grids and
  `manifest_cp1.csv.gz` in `Paper 1/runs/checkpoints/cp1/`. Wall time 70.1 min (Cells 1–5, copies
  made again; `run_cp1` 23.9 min). CU not recorded.
- **What changed since run 3** (data/README decisions 13–14): DiffSeg30k unedited images left out
  of training; the same seeded third of DiffSeg30k (all classes) and COCO compressed at quality 75,
  4:2:0; real shares GenImage 1/3, SID-Set 1/6, COCO 1/2.
- **What was run:** `notebooks/01_cp1_data_integrity.ipynb`, Cells 1–5. Local copies checked file by
  file: 80,000 / 70,000 / 48,000 / 5,000 files, 0 missing, 0 other size, 0 extra. 255,999 images
  indexed, 0 unreadable.
- **Left out of training** (test sets unchanged): 28 exact and 323 near duplicates of test images,
  10,000 SID-Set tampered, 5,000 DiffSeg30k unedited. Harmonization: COCO 3,208 with the GenImage
  real distribution, 1,604 at quality 75 / 4:2:0 (seeded third), 26 too small; DiffSeg30k edited
  8,431 / 4,220 / 47.
- **Numbers, against the pass criteria of Research Specification 9.1 (rev 49):**

| Criterion | Measured | Result |
|-----------|----------|--------|
| 0 duplicate image hashes across train / val / test | 0 groups across splits | PASS |
| Class counts equal the manifests | 13 of 13 equal | PASS |
| Metadata classifier (format, JPEG quality, crop size) ≤ 60% real vs not real | 0.5055 on 7,415 harmonized crops (JPEG quality alone 0.5055; format, crop width, crop height 0.50); three classes 0.3418 | PASS |
| Blockiness per class: a clear class difference means stop and ask | harmonized medians: GenImage real 1.0201 / generated 1.0406; SID-Set real 1.261 / synthetic 1.2827; COCO 1.0878; DiffSeg30k edited 1.0768. Separations: real (COCO) vs DiffSeg30k edited 0.4911; SID-Set synthetic vs real 0.545; sampler mix real vs not real 0.5155, real vs generated 0.5537, real vs edited 0.4539, generated vs edited 0.5183. DiffSeg30k edited vs real: not applicable (no DiffSeg30k reals). GenImage generated vs real 0.6325 reported as accepted (generator trace) | PASS (no stop) |

- **Stop flags:** all false (blockiness, near-duplicates, mask values outside 0–8, DiffSeg30k
  `.jsonl` unexpected keys, `.jsonl` census incomplete, images not scanned).
- **DiffSeg30k `.jsonl` census (every line):** `train_copy/metadata.jsonl` 28,998 lines,
  `validation_copy/metadata.jsonl` 6,001 lines; keys `image_file_name` and `mask_file_name` on
  every line, nothing else; 0 unparsable. No field gives the base type.
- **Image-size indication (not a field):** the 5,000 unedited training images all have both
  sides ≤ 640 px (COCO size); the 12,698 edited training-pool images: 6,389 at 1024×1024, 6,309
  with both sides ≤ 640. Dhanush kept the unedited images out (14 Nov 2026).
- **Quality 75, 4:2:0 as sampled:** real 0.363, generated 0.3703, edited 0.3654 (target one third
  plus GenImage's own quality-75 files). By source: COCO 0.366, GenImage real 0.042, GenImage
  generated 0.0555, SID-Set real 0.996, SID-Set synthetic 1.0, DiffSeg30k edited 0.3654.
- **Near-duplicates of test images in train + val** (pHash ≤ 6): 0 in P1, P2, P3b and P7 (at ≤ 8:
  778, 18, 260, 0). DiffSeg30k mask values {0,…,8}.
- **Diagnostics (not criteria):** metadata with subsampling 0.5055, original size 0.7701,
  harmonized file bytes 0.5527, raw files 0.8843; raw-file blockiness separation GenImage 0.5725,
  SID-Set 0.8025; mid-block raw GenImage 0.6775. Crops: 1,585 of 3,000 edited draws failed the
  1–90% edited share (1,415 succeeded; Milestone 2 loader proposal pending). COCO negatives at
  DiffSeg30k sizes: 176 unchanged, 478 cropped, 180 downscaled, 4,016 upscaled.
- **Result:** **PASS**. All three criteria met and no stop flag (the GenImage generator trace is
  accepted and reported).
- **Verified by Dhanush:** ☐

### CP1 run 5 — Data integrity and leakage — 2026-11-14 — **PASS** (accepted by Dhanush)

- **Run / commit:** Colab CPU runtime, `main` at `git 9a134bc` (mask reading merged in PR #18); record
  Drive `Paper 1/runs/checkpoints/cp1_data_integrity.json` (written 2026-11-14 19:51 UTC; replaces the
  run-4 file); grids and `manifest_cp1.csv.gz` in `Paper 1/runs/checkpoints/cp1/`. Wall time 88.7 min
  (`run_cp1` 26.4 min). CU not recorded.
- **What changed since run 4** (data/README decisions 15–17): an AI-generated base's mask value is
  read as 0 (border majority = most frequent value; disagreements leave training); Glide / Kolors
  out of training wherever they appear, P2 = validation images where they made an edit;
  DiffSeg30k's unedited images are real negatives again (real = 1/3, 1/6, 1/4, 1/4); edited crops
  with the training rule, failed draws replaced.
- **Numbers, against the pass criteria of Research Specification 9.1:**

| Criterion | Measured | Result |
|-----------|----------|--------|
| 0 duplicate image hashes across train / val / test | 0 groups across splits | PASS |
| Class counts equal the manifests | 13 of 13 equal | PASS |
| Metadata classifier (format, JPEG quality, crop size) ≤ 60% real vs not real | 0.5071 on 9,000 harmonized crops (JPEG quality alone 0.5071; format, crop width, crop height 0.50); three classes 0.3469 | PASS |
| Blockiness per class: a clear class difference means stop and ask | harmonized medians: GenImage real 1.0201 / generated 1.0406; SID-Set real 1.2702 / synthetic 1.2827; COCO 1.0746; DiffSeg30k real 1.0815 / edited 1.0913. Separations: DiffSeg30k edited vs real 0.4906; real (COCO + DiffSeg30k) vs DiffSeg30k edited 0.4745; SID-Set 0.5375; sampler mix real vs not real 0.5429, real vs generated 0.5579, real vs edited 0.5086, generated vs edited 0.5274. GenImage generated vs real 0.6325 reported as accepted (generator trace) | PASS (no stop) |

- **Stop flag raised:** `diffseg_base_unclear_over_5pct` (a limit I added in PR #18, not a spec 9.1
  criterion): border and pixel count disagree on the base for 2,048 of 15,687 full masks (13.1%).
  By role: 645 left out of training (`excluded_base_unclear`), 1,016 held out anyway, 235 in P2,
  152 unused validation. **Dhanush accepted run 5 as PASS** (14 Nov 2026); the disagreements stay
  out of training and counted. The accepted share is in `CP1Config.base_unclear_accepted` (0.1306),
  so a rerun on the same data does not stop again; a higher share still does. All other stop flags
  false.
- **Mask readings:** agree 13,033, disagree 2,048, no edit left 606, real base 14,312, unedited
  5,000. Training pool: 5,560 AI-base edited, 6,266 real-base edited, 4,856 unedited (real
  negatives); left out: 645 base unclear, 228 no edit, 11,252 hold-out.
- **P2:** 2,434 validation images where Glide or Kolors made an edit: 1,287 real-base (the subset
  compared with the DiffSeg30k paper), 1,147 AI-base (235 of them with a base disagreement); 375
  images with Glide/Kolors only as the base are left out.
- **Valid crops (read masks):** 21,477 of 28,998 train-split images; 11,639 of 11,826 edited
  training images.
- **Edited crops (training rule):** 68 of 3,000 first-pass draws failed (65 every try above 90%, 3
  below 1%); shares of their tries: (0.1–0.5%] 12, (0.5–1%) 18, (90–99%] 99, (99–100%) 204, 100% 347;
  69 failed draws in all, replaced in 2 rounds, 0 unresolved. The 1% minimum stays.
- **Quality 75, 4:2:0 as sampled:** real 0.3643, generated 0.3703, edited 0.377 (COCO 0.3533,
  DiffSeg30k real 0.384, DiffSeg30k edited 0.377).
- **Left out of training** (test sets unchanged): 28 exact and 466 near duplicates of test images,
  10,000 SID-Set tampered. Near-duplicates at ≤ 6: 0 in P1, P2, P3b and P7.
- **Diagnostics:** metadata original size 0.7868, harmonized file bytes 0.5232, raw files 0.7685;
  COCO negatives at DiffSeg30k sizes: 204 unchanged, 490 cropped, 189 downscaled, 3,967 upscaled.
- **Result:** **PASS** (criteria met; the base-disagreement stop accepted by Dhanush).
- **Verified by Dhanush:** DHANUSH


---

### CP2 — Model build — 2026-11-15 — **PASS** (script verdict; awaiting Dhanush)

- **Run / commit:** `notebooks/05_cp2_model_build.ipynb`, commit `2673e8f` (main after PR #25), NVIDIA L4
  (23.7 GB), torch 2.14.1+cu130, Python 3.13.16. Record: Drive `Paper 1/runs/checkpoints/cp2_model_build.json`
  (2026-11-15 17:20 UTC); run folders `Paper 1/runs/cp2/` (`overfit`, `resume_ref`, `resume_cut`,
  `validation`).
- **Inputs:**
  - CLIP `openai/clip-vit-large-patch14` at commit `32bd6428…`; weights SHA-256 `a2bf730a…`, checked
    before loading.
  - Shards: 116,759 images, index sha256 `1085a527…`, manifest `ef4f4f12…`, mask rule v1 of 14 Nov.
    They were copied to `/content/data/shards` (18 shards, 15.75 GB, 404 s).
- **What was run:** Cells 1–9 (Run all, fresh session), `CU_PER_HOUR` 1.7.
- **Numbers, against the pass criteria (Research Specification 9.1 and Implementation Brief):**

| Criterion | Measured | Result |
|-----------|----------|--------|
| Output shapes as in section 8 (input 2 × 256²) | logits (2, 3); mask logits (2, 1, 256, 256); α (2, 256); g (2, 1); Z (2, 256, 512) | PASS |
| M2 trainable parameters < 5 M | 655,872 (LoRA 131,072, projection 524,800). Model total 322,706,209: frozen CLIP 303,179,776, trainable 19,526,433 (M3 3,653,532, M4 fusion 13,138,945, heads 2,078,084) | PASS |
| Frozen CLIP weights unchanged after training steps | SHA-256 `cdd5e4900ac8dc4d…` before and after the overfit run (the same value as the sandbox CPU build of 15 Nov) | PASS |
| 64-image overfit: ≥ 99% train accuracy within 300 steps, augmentation and dropout off | 64 images (21 real, 21 generated, 22 edited): accuracy 1.000 at the first evaluation, step 25 (total loss 1.120); 0.32 min | PASS |
| Killed run resumes at the same step, loss within 1% | killed after step 30 (exit 137), resumed from the step-20 checkpoint, finished at step 40; same batches at every step; loss difference max 0.024%, mean 0.0088% | PASS |
| Views < 5 ms per image | 0.064 ms (0.074 ms with channels_last), batch 32, bf16 | PASS |
| Trace branch < 15 ms per image | 0.631 ms (0.614 ms with channels_last) | PASS |
| Batch 32 at 256² in bf16 fits | peak 5.64 GB of 23.7 GB (5.66 GB with channels_last); training step 0.466 s (0.459 s with channels_last) | PASS |
| Loader ≥ 150 images/s | 253.9 images/s, 4 workers, from the local copy | PASS |
| Validation pass (≤ 0.5 CU) | 11,689 images in 1.78 min | PASS |

- **Untrained baseline on validation** (expected near chance):
  - macro one-vs-rest AUC 0.523: real 0.513, generated 0.545, edited 0.512;
  - mask F1 per image 0.216, pooled F1 0.234, IoU 0.133;
  - every real crop has some predicted edited pixels; mean predicted area 0.141;
  - gate mean 0.452;
  - selection score 0.370.
- **Data the model trains on:**
  - pools: real GenImage 32,139, SID-Set 8,804, COCO 4,340, DiffSeg30k 4,344; generated GenImage 35,937,
    SID-Set 8,890; edited DiffSeg30k 10,476;
  - 126 training and 14 validation edited images have no valid crop and are left out;
  - 24,000 crops per epoch.
- **Compute:** 0.246 h of wall time (Cells 2–9) at 1.7 CU/h = **0.42 CU**.
- **Notes:**
  - The four earlier attempts of 15 Nov stopped in Cell 4 (see `docs/EXPERIMENT_LOG.md`). The fixes are
    PRs #24 (CLIP cache on the local disk, torchao, pinned commit and weights hash) and #25 (local copy
    of the shards).
  - PyTorch warns that the flash-attention backward pass is not deterministic. The resumed run's losses
    stay within 0.024% of the reference.
  - channels_last stays **off** (Dhanush, 15 Nov). The training step was 1.5% faster (0.459 vs
    0.466 s), but the views stage was 16% slower in the same measurement (0.074 vs 0.064 ms per
    image), so the difference is within noise.
  - The run passed the CLIP commit as an override, which is redundant now that `configs/base.yaml`
    pins it; notebook 05 no longer adds it. Colab ran Python 3.13, so 3.13 joins CI.
- **Result:** **PASS** on every criterion (script verdict).
- **Verified by Dhanush:** DHANUSH

---

### CP3 — Training health, seed 42 — 2026-11-16 — **PASS** (script verdict; awaiting Dhanush)

- **Run / commit:** `notebooks/06_cp3_training.ipynb`, commit `f2d0e1c` (main after PR #28), branch `main`,
  NVIDIA L4 (23.7 GB), torch 2.14.1+cu130, Python 3.13.16, `CU_PER_HOUR` 1.94.
  - Unified: run folder Drive `Paper 1/runs/eviground_unified_seed42/`; A1 record
    `Paper 1/runs/eviground_unified_seed42_overfit/overfit_a1.json`; result
    `Paper 1/runs/checkpoints/cp3_training_health_unified_seed42.json` (2026-11-15 22:25 UTC).
  - Detection: run folder `Paper 1/runs/eviground_detection_seed42/`; result
    `Paper 1/runs/checkpoints/cp3_training_health_detection_seed42.json` (2026-11-16 07:09 UTC).
- **Inputs (both runs):** CLIP `openai/clip-vit-large-patch14` at `32bd6428…` (frozen-weights SHA-256
  `cdd5e4900ac8…`, as in CP2); shard index `1085a527…`, manifest `ef4f4f12…`, mask rule v1 of 14 Nov;
  channels_last off; batch 32, bf16, seed 42.
- **What was run:** Run all, once with `PROFILE = 'unified'` (A1, then 20 epochs × 750 steps) and once with
  `PROFILE = 'detection'` (15 epochs × 500 steps). Neither run stopped early; both ran their full length.
- **Criteria** (plan approved 15 Nov; masks are the raw decoder output at 0.5, no class-gating). Epochs are
  counted from 1 here; the JSON files count from 0 (`best_epoch` 19 and 14).

**Unified model** — best epoch 20 of 20 (selection 0.880127):

| # | Criterion | Untrained (CP2) | Measured at the best epoch | Result |
|---|-----------|-----------------|----------------------------|--------|
| S1 | Every loss term and gradient norm finite; best-epoch training loss below epoch 1's | — | 15,000 steps, 0 non-finite values, no `nonfinite.json`; loss 1.704758 → 0.765366 | PASS |
| S2a | Macro one-vs-rest AUC ≥ 0.90; stop if any class < 0.80 | 0.5234 | 0.998221 (real 0.998345, generated 0.999297, edited 0.997022) | PASS |
| S2b | Early stop, or selection gain < 0.005 over the last 4 epochs | — | gain 0.000122 (no early stop) | PASS |
| S3 | (judged on the detection model) GenImage accuracy, 3 classes | — | 0.9838 | REPORT |
| A1 | 64-image overfit: accuracy ≥ 0.99 within 300 steps; per-image mask F1 on the 22 edited ≥ 0.80 within 1,000 steps | — | accuracy 1.0 at step 25; mask F1 0.6145 at step 25, 0.8710 at step 50; 1.91 min | PASS |
| A2 | Real crops: share with any mark ≤ 0.20; mean marked area ≤ 0.01 | 1.0 / 0.1405 | 0.081515 / 0.008319 | PASS |
| A3 | Generated crops: the same limits | — | 0.017868 / 0.004010 | PASS |
| A4 | Validation per-image mask F1 ≥ 0.50 | 0.2162 | 0.762032 | PASS |
| R1 | Called-edited gap, DiffSeg30k real − COCO real; stop if > 0.10 | — | 0.031315 − 0.012422 = 0.018893 | REPORT (no stop) |
| R2 | Validation binary mIoU (guide; not comparable with CP4's P2) | — | 0.661394 | REPORT |

- Other validation numbers at the best epoch: accuracy 0.9753, balanced 0.9657; mask F1 pooled 0.807117,
  IoU pooled 0.676610; gate mean 0.62018 (untrained 0.452).
  - Accuracy per source and class: GenImage real 0.9791 / generated 0.9880; SID-Set real 0.9442 / generated
    0.9848; COCO real 0.9834; DiffSeg30k real 0.9687 / edited 0.9372.
  - Marks on real crops per source (any / area): COCO 0.060041 / 0.006803; GenImage 0.057548 / 0.004727;
    SID-Set 0.131846 / 0.021051; DiffSeg30k 0.179541 / 0.010606.
- Training subset (2,000 images, fixed crops) at the same epoch: selection 0.884048 (validation 0.880127),
  mask F1 0.769206 (0.762032), macro AUC 0.998889 (0.998221): no train–validation gap.

**Detection model** — best epoch 15 of 15 (binary AUC 0.999717):

| # | Criterion | Measured at the best epoch | Result |
|---|-----------|----------------------------|--------|
| S1 | Every loss term and gradient norm finite; best-epoch loss below epoch 1's | 7,500 steps, 0 non-finite values; loss 0.824854 → 0.206964 | PASS |
| S2a | Binary AUC ≥ 0.90 | 0.999717 | PASS |
| S2b | Early stop, or gain < 0.005 over the last 4 epochs | gain 0.000078 (no early stop) | PASS |
| S3 | In-distribution SD v1.4 accuracy ≥ 0.95, by 1 − P(real) ≥ 0.5 | 0.991568 (real 0.9905, generated 0.9925); 0.971673 already at epoch 1 | PASS |

- Gate mean 0.815278; training subset accuracy 0.9955.

- **Compute:**
  - unified session (A1 and training): 3.015 h wall time = **5.85 CU** at 1.94 CU/h
    (`compute.json`: 2.0562 GPU training hours = 3.989 CU);
  - detection session: 1.547 h = **3.00 CU** (`compute.json`: 1.023 h = 1.985 CU);
  - seed 42 in all: **8.85 CU** (plan estimate about 8).
- **Notes for Dhanush:**
  - A2 passed with a small margin: real marked area 0.008319 against 0.01. It swung between epochs during
    the run (0.0060 to 0.0493) and stayed between 0.0060 and 0.0099 from epoch 12, as the learning rate
    decayed. On their own, DiffSeg30k real crops are at 0.010606 and SID-Set real crops at 0.021051.
  - R1: the class decision shows no DiffSeg30k-style shortcut (gap 0.019), but the mask marks DiffSeg30k
    real crops three times as often as COCO real crops (0.180 vs 0.060). Carried to CP4 and BR-Gen.
  - R2 (binary mIoU 0.661 on crops of the training editors) is well below CP4's P2 bar (0.80 on whole images
    of held-out editors). The two are not directly comparable, but localization is the CP4 risk.
  - The gate leans on the semantic tokens more in the detection model (0.815) than in the unified model
    (0.620), where the trace branch carries about 38% of the fused tokens.
  - Both best epochs are the last epochs (the cosine schedule ends at learning rate 0); the plateau test
    passed in both runs, so no extension is needed.
  - The detection JSON's `vs_untrained_cp2` block compares a macro AUC the detection profile does not log
    (`best: null`); CP2 has no untrained detection value. A cosmetic fix for `cp3.py`, carried to the next
    code change.
- **Result:** **PASS** on every criterion for both models (script verdict). Seeds 123 and 2026 wait for CP3
  and CP4 to be accepted.
- **Verified by Dhanush:** DHANUSH

---

### CP4 — Generalization gate, seed 42 — 2026-11-18 — **FAIL** (G1 and G2; RF PASS; no second fix)

- **Judged on:** the frozen development hold-out only. `cp4_dev_split.json`, seed 42, salt `cp4_dev_v1`,
  SHA-256 `1e0792a8f474…`.
  - P1: 20,000 images, 20% of each GenImage validation folder.
  - P2: 486 images (229 on AI-generated bases, 257 on real bases).
  - No other test image was read. Thresholds stay at 0.5.
- **Models:**
  - detection = CP3's `eviground_detection_seed42/best.pt`;
  - unified, gated = the CP4 fix run, `eviground_ctx_unified_seed42/best.pt` (below).
- **Result files** (Drive `Paper 1/runs/checkpoints/`):
  - `cp4_generalization_gate_seed42.json`: P1, G1 and RF. Written on 17 Nov (commit `616bec5`), then
    overwritten on 18 Nov (`33707a3`) with identical P1 values by the mistaken run below.
  - `cp4_generalization_gate_seed42_ctx.json`: G2 (commit `ff1b14d`, 12:53 UTC; P1 reused from the file above,
    `p1_rerun: false`).
  - `localization_diagnosis_seed42.json` and `localization_diagnosis_seed42_ctx.json`: validation only.

**Gate**

| # | Criterion | Measured | Result |
|---|-----------|----------|--------|
| G1 | P1 mean accuracy over 8 generators > 0.721 **and** > the detection CLIP probe, raw and harmonized | detection model 0.7846 raw / 0.7771 harmonized; probe 0.8136 / 0.8015 | **FAIL** (above 0.721, below the probe) |
| RF | Accuracy ≥ 0.98 on every unseen generator (raw) | SD v1.5 0.9969, Wukong 0.9813, Midjourney 0.7342, BigGAN 0.7088, VQDM 0.6758, GLIDE 0.6221, ADM 0.5592 | PASS (not raised) |
| G2 | P2 edited-class IoU (DiffSeg30k mIoU, pooled) ≥ 0.80, unified model | **0.5101** (two-class mIoU 0.5799) | **FAIL** |

**G1, details** (P1 dev, mean over 8 generators; per-generator numbers are in the JSON):

| | detection model | detection probe | unified model | unified probe |
|---|---|---|---|---|
| accuracy, raw | 0.7846 | 0.8136 | 0.8810 | 0.8953 |
| accuracy, harmonized | 0.7771 | 0.8015 | 0.8642 | 0.8777 |
| AP, raw | 0.9479 | 0.9194 | 0.9692 | 0.9563 |

- **The detection model's misses are at the 0.5 threshold, not in its ranking.**
  - Real images are classed correctly 99.4–99.8% of the time.
  - Generated images, raw: ADM 0.122, GLIDE 0.248, VQDM 0.354, BigGAN 0.423, Midjourney 0.473.
  - Its AP is above the probe's (0.948 vs 0.919).
  - Raw and harmonized differ by 0.008, so compression does not explain it.
- **Unified-model rows (reported, not judged):** they are for the CP3 unified model. The fixed model's P1 row
  comes with the full evaluation.
- **Real P1 images called edited** by the CP3 unified model: 3.85%. By tile count: 1: 0.68%; 2–4: 3.05%;
  5–9: 9.07%; 10–16: 15.56%; 17+: 21.64%.

**G2, details** (P2 dev, whole images, 0.5):

| | fixed unified model (gated) | patch probe |
|---|---|---|
| edited IoU, all 486 | **0.5101** | 0.1392 |
| edited IoU, held-out-editor pixels only | 0.4588 | 0.1355 |
| edited IoU, real base (257) | 0.7471 | 0.1574 |
| edited IoU, real base, held-out pixels | 0.6792 | 0.1287 |
| over-marking (share of pixels) / misses (share of edited pixels), all | 0.1339 / 0.3148 | 0.0331 / 0.8489 |
| pixel AUC / mean boundary F1, all | 0.8137 / 0.2320 | 0.6530 / 0.0624 |
| edited images called edited (P(edited) ≥ 0.5) / by the paper's 1% area rule | 0.9753 / 0.9938 | 0.9671 / 0.7016 |

- **The DiffSeg30k paper's SegFormer** reaches 0.951 on its Glide + Kolors hold-out (all images; arXiv
  2511.19111v2, Table 4). Our 0.5101 is far below it, so the localization claim is narrowed.

**The one fix (context crops on AI-generated bases; Dhanush, 17 Nov)**
- **Why:** the localization diagnosis (validation, CP3 unified) found:
  - whole-image edited IoU 0.3946;
  - over-marking 28.9% of pixels;
  - on AI-generated bases, 35.9% of pixels over-marked, IoU 0.3303 (real bases 0.7209).
- **Change:** for 1/3 of the edited training draws on an AI-generated base, a crop is taken anywhere in the image.
  - It is kept at edited share exactly 0, labelled generated with an empty mask.
  - Or kept at 1–90%, labelled edited.
  - `data.context_crop_share = 0.3333`; nothing else changed.
- **Shortcut check (notebook 10, CPU):** no material change.
  - Real vs not real 0.5122 → 0.5120.
  - Every quality-75 and source share moved by ≤ 0.002, apart from the designed move: DiffSeg30k is now
    4.75% of the generated class.
- **Retrain (notebook 11, `runs/eviground_ctx_unified_seed42/`, commit `ff36b71`):**
  - best epoch 15 of 20 (early stop);
  - macro AUC 0.997864;
  - mask F1 0.758295.
  - **A2 FAILED by 0.0003:** real-crop marked area 0.010302 against ≤ 0.01. Dhanush let it go on to
    notebook 08; the bar is unchanged.
- **Whole-image validation (notebook 08), CP3 → fixed:**
  - edited IoU 0.3946 → 0.4335;
  - over-marking 0.2886 → 0.2148 (AI bases 0.3589 → 0.2628);
  - misses 0.1908 → 0.2276;
  - real images called edited 0.0893 → 0.1053.
  - Interior tiles (≥ 90% edited) miss 33.4% of their pixels, against 18.1% elsewhere.
- **The gated model:** Dhanush chose the fixed model for G2 on 17 Nov, from validation only, before any P2
  number existed.

**Run on the wrong model, 18 Nov (recorded, not the gate)**
- Notebook 09 ran with `P2_ENABLED = True` and `RUN_EXPERIMENT` left at `None`, so P2 was scored on the
  **CP3** unified model. Edited IoU 0.4904 (real base 0.7518; held-out pixels 0.4162). It cost 4.33 CU.
- It does not change the gated model.
- A guard now stops a real P2 run unless `RUN_EXPERIMENT == 'eviground_ctx'`. It caught one more wrong
  attempt before any scoring.

- **Compute (from the result files; CU/h as entered in each session):**

| Run | Notebook | Hours | CU |
|---|---|---|---|
| Localization diagnosis, CP3 unified | 08 | 0.827 | 1.60 |
| Sampler shortcut check | 10 (CPU) | 0.082 | not recorded |
| Gate, CP3 models, P2 off | 09 | 1.405 | 2.73 |
| Fix retrain (session; training 3.421) | 11 | 3.056 | 5.20 |
| Localization diagnosis, fixed unified | 08 | 0.652 | 1.26 |
| Gate with P2 on the CP3 model (mistake) | 09 | 2.232 | 4.33 |
| **G2 gate, fixed unified, P2 only** | 09 | 0.370 | **0.72** |
| **CP4 in all** | | | **15.84** |

- **Result:** **FAIL** on G1 and G2. RF passed. The one fix was used (context crops, unified model), and
  there is no second fix. As the CP4 row says, the claims are narrowed:
  - **Detection:** above the GenImage ResNet-50 bar (0.785 vs 0.721) but below a CLIP linear probe trained on
    the same data, in accuracy at threshold 0.5. Above the probe in AP.
  - **Localization:** held-out-editor localization reaches edited IoU 0.510 (0.747 on real bases), not the 0.80
    target. Interior misses and over-marking on AI-generated bases are the stated limits.
  - The **final configuration** is the context-crop unified model, which seeds 123 and 2026 use.
- **Verified by Dhanush:** ☐

### CP3 training health of the extra seeds (final configuration) — 2026-11-18

Notebook 13 (L4, commit `911e680`) trained the unified model in the final configuration (context crops,
`data.context_crop_share = 0.3333`) with seeds 123 and 2026, and ran the CP3 checks on each. The A1 overfit record of CP3
was reused (a pipeline check, not a seed one). Values are on validation crops, at each run's best epoch.

| Seed | Best epoch | Selection | Macro AUC | Pooled edited IoU | Mask F1 (A4 ≥ 0.5) | Real crops: any mark (A2 ≤ 0.2) / area (A2 ≤ 0.01) | Generated crops: any / area (A3) | Verdict |
|---|---|---|---|---|---|---|---|---|
| 42 (17 Nov, notebook 11) | 15 | 0.87808 | 0.997864 | 0.668879 | 0.758295 | 0.10532 / **0.010302** | 0.0345 / 0.0067 | FAIL on A2 only |
| 123 | 18 of 20 | 0.87056 | 0.997629 | 0.650245 | 0.743497 | 0.102074 / 0.008986 | 0.029512 / 0.004327 | **PASS** |
| 2026 | 12 (early stop at 17) | 0.87596 | 0.997456 | 0.666702 | 0.754473 | 0.102435 / **0.010192** | 0.041558 / 0.005523 | FAIL on A2 only |

- **Over the three seeds:**
  - selection 0.8749 ± 0.0039;
  - pooled edited IoU 0.6619 ± 0.0101;
  - macro AUC 0.99765 ± 0.00020 (mean ± sample sd).
- **Reported checks (seeds 123 / 2026):**
  - S3 GenImage 3-class accuracy 0.9848 / 0.9826;
  - R1 gap in "called edited" 0.0335 / 0.0356;
  - R2 binary mIoU 0.6385 / 0.6540.
- **A2:** two of the three seeds exceed the 0.01 area bar by 0.0002–0.0003. That is a property of the configuration, not of
  one seed. **Decision (Dhanush, 18 Nov):** each is recorded as FAIL, the bar is unchanged, and all three seeds are kept
  for the three-seed results. A2 is reported per seed in the training-health appendix.
- **Compute:** the session ran 5.77 h on an L4. Dhanush's Colab balance fell from about 44.3 to about 31–32 CU, so
  about 12.5–13 CU. The notebook's own record (1.7 CU/h) says 9.805; the real rate is about 2.2 CU/h.
- **Verified by Dhanush:** ☐

### CP5 — Evidence faithfulness, seed 42 — 2026-11-19 — **FAIL** (fallback applied; the deletion test is repaired, notebook 15)

- **Run:** notebook 14 (L4, commit `1973329`), on the unified final configuration, seed 42.
  - The go/no-go uses 200 edited validation images (training editors) and 30 randomization tiles.
  - P6 (1,500 images) is reported only.
- **Rule** (Dhanush, 19 Nov):
  - EPG ≥ 1.5 × the mean area fraction with a one-sided paired Wilcoxon p < 0.01;
  - last-step randomization SSIM < 0.5;
  - deletion AUC below random-order deletion.

| Map | EPG ratio (p) | SSIM, last step | Deletion vs random | Result |
|---|---|---|---|---|
| Grad-CAM++ | 1.38× (2.3e-7) | 0.455 | 0.919 vs 0.832 | fail (EPG, deletion) |
| Mask decoder | 2.00× (4.1e-33) | 0.545 | 0.921 vs 0.832 | fail (SSIM, deletion) |

- **P6 masks:** some real P6 masks differ in size from their images. They were resized to the image (nearest, then > 0) by Dhanush's patch in cell 7; the loaders now apply the same rule (PR U), and notebook 15 reports the count per part.
- **The pixel deletion test was confounded:** the blur that removes pixels is itself a local edit, so P(edited) stayed near 0.9 in every order (deletion ≈ insertion).
- **Decision (Dhanush, 24 Nov):** CP5 is FAIL. The spec's fallback applies: **the mask decoder is the primary evidence map**, Grad-CAM++ secondary, and CP6 uses the decoder map.
- **Repair of the test:** one pre-registered repair (spec cards `sg_jrepjxk8bs`, `sg_rdyd3wa8x3`, accepted 24 Nov before the run): token deletion before fusion, oracle validity first, and Spearman beside SSIM, in notebook 15.
- **Notebook 15 result (24 Nov, commit `1050c24`; run on a T4, not the planned L4):**

| Map | EPG ratio (validation) | Randomization, last step, validation: SSIM (Spearman) | Token deletion, 300 P6 images, vs random 0.569 | Result under the rules |
|---|---|---|---|---|
| Mask decoder (primary) | 2.00× pass | 0.546 fail (0.130) | 0.435, p 2.5e-35, pass | fails randomization only |
| Grad-CAM++ | 1.38× fail | 0.376 pass (0.043) | 0.503, p 1.7e-17, pass | fails EPG only |

  - **Validity:** the oracle order beat random (0.511 vs 0.569, p 5.3e-6), so the test is informative overall. Per part: DiffSeg30k held-out valid (0.692 vs 0.823, p 2.6e-7), BR-Gen valid (0.510 vs 0.544, p 0.008), **SID-Set tampered not valid** (0.331 vs 0.340, p 0.52; mean P(edited) on the full tile 0.400, against 0.885 on DiffSeg30k).
  - **SID-Set masks:** 26 of 400 had another aspect ratio than their 1024×1024 image and were stretched to it (the notebook 14 rule); 9 of them are in the deletion set. Without those 9, all-image results are unchanged in substance (oracle 0.512 vs 0.571, p 6.5e-6; decoder 0.436, Grad-CAM++ 0.504, both pass) and SID-Set stays not valid.
  - **P6 randomization, last step:** Grad-CAM++ SSIM 0.260 (Spearman 0.011), decoder 0.289 (0.002).
  - **Outcome:** neither map passes all three criteria, so **CP5 stays FAIL** and the decoder stays primary (Dhanush, 24 Nov). Both maps are faithful by token deletion where the test can measure. The decoder's validation SSIM 0.546 is between near-flat maps; its Spearman 0.130 shows the ranking is lost, which is reported beside the failed criterion, not instead of it.
  - **Compute:** 1.71 CU by balance (28.19 → 26.48).
- **SID-Set aspect-ratio rule (decided 24 Nov, after CP5 and notebook 15; applies prospectively):** SID-Set masks whose aspect ratio differs from the image's by more than 2% are excluded from mask-based metrics in runs not yet done (CP6 HR-GT, Phase C CC, any later EPG), with the included variant as a sensitivity check (spec card). **The CP5 as-run numbers above are unchanged and remain the record:** notebooks 14 and 15 ran with the 26 masks resized and included. The exclusion variant for CP5 is reported beside them as a sensitivity check only.
- **Compute:** notebook 14 about 7 CU by balance (28.19 left); notebook 15 1.71 CU (26.48 left).
- **Verified by Dhanush:** ☐

### CP6 — Grounded explanations, seed 42 — 2026-11-25 / 27 — **FAIL (criterion 2)**
- **Run:** notebook 18 on a paid T4, commit `f2fd5b9` (session 2), result `runs/cp6/cp6_reports_seed42.json`. The full numbers are in `docs/TESTING.md`.
- **Criteria (spec §9.1):**
  1. **100% of claims in verified reports cite an existing evidence ID:** **pass** (notebook 18b, 27 Nov). All 5,369 final claims of the 1,500 reports pass every verifier rule. There are 0 reports without a final report, 0 verdict mismatches and 0 confidence mismatches.
  2. **0 unsupported claims in 30 reports read beside their evidence JSON and image:** **FAIL** (Dhanush's read, 27 Nov).
     - **Result:** 23 supported, 7 unsupported (reports 4, 17, 18, 21, 26, 27, 29 of `runs/cp6/cp6_read30_seed42.json`).
     - **Report 16:** first marked unsure, with a note about the Qwen2-VL baseline. Dhanush re-marked it supported, since its grounded report is correct.
     - **Cause:** every unsupported report carries a wrong detector verdict that the LLM restated faithfully:
       - 5 edited images called real (reports 21, 26, 27, 29) or fully generated (report 4);
       - 2 generated images called real (report 17) or edited (report 18).
     - **No claim contradicts its evidence JSON** (criterion 1).
     - 7/30 = 23% wrong verdicts in the read, against 271/1474 = 18.4% verdict claims wrong on P6.
     - **Recorded as measured:** the rule is unchanged (Dhanush, 27 Nov). **Limitation for the paper:** grounding makes a report faithful to the detector's evidence, not correct against the image; a wrong verdict passes through the verifier.
  3. **Pre-verifier rejection rate logged (HR):** yes. First pass on P6: 5,089 claims, GR 0.9528, HR-E 0.0472. On P6_mllm: GR 0.9568, HR-E 0.0432.
  4. **The LLM input never contains image pixels or paths; MockLLM tests pass:** yes (`tests/test_cp6.py`, CI).
- **HR-GT (without the 26 flagged SID-Set masks):** grounded final 0.1736 on P6 and 0.1582 on P6_mllm; image baseline 0.5907 on P6_mllm. Verdict accuracy 0.8161 (the detector's verdict) vs 0.3128 (image baseline).
- **HR-GT split (notebook 18b; P6, flagged masks excluded):**
  - verdict claims wrong: 271/1474 for every EviGround variant;
  - region claims wrong: grounded 199/1233 = 0.1614, no verifier 0.1673, template fixed 0.2415.
  - **P6_mllm, region claims only:** grounded 53/405 = 0.1309 vs image baseline 21/115 = 0.1826. Scoring every box of the image baseline gives 234/703 = 0.3329 (sensitivity).
- **Template bug (fixed):** the as-run template broke rule (c) with 108 `edited_region` claims (mask_conf < 0.6) in 91 of 1,500 reports. The fixed template has 0 failing claims; its HR-GT on P6 is 0.2279 as run and 0.2195 fixed.
- **Compute:** 2.94 CU by balance over two T4 sessions (26.37 → 23.43).
- **Verified by Dhanush:** ☐

### CP8 — Claims-Edit generation, seed 42 — 2026-11-28 — **FAIL (drop rule)**; scoring pending
- **Run:** notebook 19 on a standard T4 (12.7 GB system RAM), commit `8c91b24`. Kolors-Inpainting @ `3bb98b424c9a`, Kolors repo @ `038818d244ed`, loaded in two stages (#71). Result `runs/cp8/cp8_generation_seed42.json`.
- **Plan** (`CP8_plan`, frozen before any generation): sha256 `6db4e9d16f5262abd7622d9c6299b4bc9908d7b520dbd6d0b3abe5fb74974288`, 129 edits from the 150 reserved COCO photos.
- **Drop rule** (≤ 10% of the 150 dropped, photos without an instance included): **FAIL**, decided by Dhanush's research lead on 28 Nov at the smoke test, before the full run; the rule is unchanged.
  - **Excluded by the mask rule:** 21 of 150 photos have no car, couch, chair, dining table or laptop covering 2–40% of the image (their object is larger); 21/150 = 14% alone exceeds the rule.
  - **Among the 129 attempted pairs (descriptive):** 126 kept, 3 dropped as not visible (mean change inside the mask 9.50, 8.97 and 8.89 against 10.0: `000000015335`, `000000029675`, `000000172877`), 0 generation failures.
  - Total (21 + 3)/150 = 0.16.
- **Generation:** median 25.86 s per image, peak GPU memory 12.826 GB, median 474,579 bytes per pair.
- **Tar `claims_edit`:** 255 images (129 real photos + 126 edited copies) and 126 masks, sha256 `b4aa62fe97daed4b047b27395942a5a6c3f4b9ca52f2876c705aa6f9bd39eb0c`. The 21 excluded photos are not in it.
- **Eye check (pending):** the seeded sample of 30 contains 2 dropped pairs (`000000015335`, `000000172877`), so 28 pairs can be checked.
- **P7 metrics (pending):** the `cp8` block of notebook 17 on an L4 (Phase C); reports as a notebook 18-style T4 run.
- **Compute:** notebook 19 in all 2.67 CU by balance (22.71 → 20.04): failed attempts and the smoke test 1.45, the full run 1.22.
- **Verified by Dhanush:** ☐
### Phase C hardware: T4 as a labelled deviation; Test A sensitivity of the 17b parity — 2026-12-01
- **Decision (Dhanush's research lead, 1 Dec 2026):** Phase C runs on a T4 as a labelled deviation, since Colab offers no L4. The notebook 17b parity result (25 Nov) **stays FAIL**: no rerun, no rule change. Tests A and B are diagnostics; they quantify the T4 uncertainty and do not reverse 17b.
- **Test A** (CPU, 0 CU), from the saved 17b and notebook 08 outputs. Result `runs/checkpoints/17b_t4_sensitivity.json`. The real sample was rebuilt and matched its frozen hash `c9933911af5e…`.
  - **Flips sit at uncertain images:** 11 of the 13 real-verdict flips are images the L4 already classed wrongly (10 called edited, 1 generated). The flip rate is 11/30 = 0.367 where the L4 was wrong, against 2/270 = 0.0074 where it was right. Proxy for the distance to the threshold: the flipped edited calls marked a median 0.0393 of the image, against 0.087 for those that did not flip.
  - **Real-image accuracy:** L4 0.900 (95% CI 0.863–0.933). On the T4 it lies between 0.893 and 0.930, inside the L4 CI.
  - **Per-image edited IoU** (300 images):
    - mean L4 0.5314, T4 0.5231, with overlapping CIs (0.501–0.562 and 0.494–0.554);
    - paired difference −0.0083 (CI −0.0141 to −0.0029), so the T4 is slightly but systematically lower;
    - median |Δ| 0.016; 95th percentile 0.088; 1.3% of images change by more than 0.2.
  - Pooled P2 IoU difference: −0.0019.
  - Time per tile T4/L4: 1.411.
  - **Not computable from the saved outputs:**
    - the distance to the threshold (no probabilities were saved on either side);
    - per-class F1 (no edited-image verdicts were saved);
    - the exact T4 real accuracy (bounds only).
  - **For the paper:** a "T4 uncertainty" note in the limitations.
- **Test B** (notebook 17c, T4, commit `6270382`, 1 Dec; result `runs/checkpoints/t4_fp32_check_seed42.json`). The rule was fixed before the run: fp32 for Phase C only if the fp32 verdict agreement with the L4 is ≥ 99.5% **and** the fp32/fp16 time per tile is ≤ 1.3; otherwise fp16.
  - **Result: fp16.** fp32 agreement with the L4 was 0.96 (12 of 300 differ), and the time ratio fp32/fp16 was 3.406 (0.05441 against 0.01598 s per tile, on the same 1,928 tiles). Both criteria failed. The test is not repeated.
  - **fp16 reproduced 17b exactly:** agreement 0.9567, and the same 13 images.
  - **On the T4, fp16 and fp32 agree on 299 of 300 verdicts** (median |ΔP(edited)| 0.00066). The fp32 flips are 12 of fp16's 13. So the gap to the L4 does not come from fp16 precision: the T4 at full precision differs from the L4 bf16 run on the same images. The flips sit nearer the edited threshold: median |P(edited) − 0.5| is 0.136 (fp16) and 0.149 (fp32), against 0.469 over all 300.
  - **Real-image accuracy:** L4 bf16 0.900, T4 fp16 0.930, T4 fp32 0.927. 10 of the 12 fp32 flips turn a wrong L4 call into "real".
  - **Compute:** 0.2142 h, 0.274 CU by rate.
- **Phase C setting:** `GPU_CHOICE = 'T4'` with `T4_DEVIATION = True` (notebook 17). Every output carries the label "T4 fp16, parity failed" and the 17b numbers.

### Phase C T4 gate (seed 42, pre-registered) — 2026-12-01 — **FAIL on G3** (result below)

Decided by Dhanush and his research lead on 1 Dec 2026, before any Phase C block ran. The criteria and
references below are fixed now and are never changed after results are seen.

- **Order in notebook 17:**
  - **Stage A (the gate):** `s42_p1`, `s42_p2`, `s42_p3`, `det_p1`.
  - **The gate cell.**
  - **Stage B:** `cc`, `p3b`, `p4`, `p5_det`, `p5_uni`, `timings`, `cp8`.
  - **Stage C (last):** seeds 123 and 2026 (`s123_*`, `s2026_*`).
  - Block names, provenance, the CU cap and the between-block check are unchanged.
- **Gate** (`src/eviground/eval/gate.py`; one-sided, a higher value passes):

| | Check | L4 reference (source) | Threshold |
|---|---|---|---|
| G1 | Every stage A block is done (or reused on a resume): no crash or OOM, 0 NaN/inf in its outputs | — | all |
| G2 | Unified seed 42 P2 pooled edited IoU on the **486 P2 dev uids** (`cp4_dev_split.json`) inside the P2 block's records; G2 fails if not exactly 486 are found | 0.5101339042612494, the final context-crop model (Drive `cp4_generalization_gate_seed42_ctx.json`, `p2.model.all.iou_edited`) | ≥ 0.4601339042612494 (−0.05) |
| G3 | Detection model (`det_p1`) P1 raw mean accuracy over the 8 generators (the CP4 table definition), on the 20,000-image P1 test subset | 0.7846093749999999 (Drive `cp4_generalization_gate_seed42.json`, `p1.detection.raw.mean_acc`) | ≥ 0.7546093749999999 (−0.03) |
| G4 | Detection model real accuracy on P1 raw real: the mean over generators of `acc_real` | 0.9961197916666666 (same file, `p1.detection.raw`, the mean of `per_generator.acc_real`) | ≥ 0.9661197916666666 (−0.03) |

- **Why the detection model for G3 and G4:**
  - It is the same model on the L4 and the T4.
  - The unified P1 values in the CP4 record (raw mean accuracy 0.8809895833333334, real accuracy 0.987578125) come from the **CP3** unified model, not the final context-crop model that Phase C scores.
  - So they are printed beside the T4 unified seed-42 numbers and **not gated**.
- **Reported, not gated:**
  - the P2 pooled edited IoU over all 2,434 P2 images;
  - Test B's T4 fp16 real accuracy, 0.930 on the 300 validation images (L4 interval 0.863–0.933), cited only as supporting evidence.
- **Reference check:** at run time the notebook checks that the fixed references equal the values in both Drive records, and stops otherwise.
- **The gate record** `runs/phase_c/phase_c_gate_seed42.json` holds:
  - every value, threshold and verdict;
  - the hardware label;
  - the references with their source files and the files' SHA-256;
  - `CU_BALANCE_START`.
- **PASS:** stages B and C run. Each of their cells first requires a gate record with `pass: true` for the same hardware label.
- **FAIL:**
  1. the gate record and `compute_phase_c.json` are saved;
  2. the runtime is released, so billing stops;
  3. Run all stops.
  - No block is retried or tuned. Phase C then waits for an L4, and on the L4 seed 42 runs again, since the lead's rule is one hardware for all of Phase C.

#### Result (1 Dec 2026, T4 fp16, commit `13b239c`): **FAIL on G3**

Read from Drive `runs/phase_c/phase_c_gate_seed42.json` (written 19:30 UTC) and `block_det_p1.json`.
The reference check passed: `cp4_generalization_gate_seed42.json` SHA-256 `d920ecabdbc00e6618e7aa7109680ed9a7733a8ec6efb4c8ff4ced4ea4c0087f`,
`cp4_generalization_gate_seed42_ctx.json` `50c4e0c7751ffc7241b6f516e09f3582bff2451421f0061358d42e0ac9d6670d`.

| | Value (T4) | Threshold | Result |
|---|---|---|---|
| G1 | 4 of 4 stage A blocks done, 0 non-finite values | all | PASS |
| G2 | 0.5082518788345196 (486 dev uids found) | ≥ 0.4601339042612494 | PASS |
| G3 | **0.719** | ≥ 0.7546093749999999 | **FAIL** (−0.0656 from the L4 reference) |
| G4 | 0.9994 | ≥ 0.9661197916666666 | PASS |

- **Reported, not gated:** unified seed 42 P1 raw mean accuracy 0.86755 and real accuracy 0.9898 (CP3 model on the L4: 0.8809895833333334 / 0.987578125); P2 pooled edited IoU over all 2,434 images 0.5216250826904237.
- **G2 equals the 17b T4 value** (0.5082518788), so stage A reproduces the 17b parity pipeline.
- **Where G3 is lost** (detection model, P1 raw; recall on generated images, L4 CP4 → T4 Phase C): ADM 0.1217 → 0.0408, BigGAN 0.4225 → 0.2144, GLIDE 0.2483 → 0.0552, Midjourney 0.4725 → 0.1968, SD v1.4 0.9992 → 0.9808, SD v1.5 0.9981 → 0.9800, VQDM 0.3542 → 0.2328, Wukong 0.9683 → 0.8080. Real accuracy rises on every generator (0.9942–0.9983 → 0.9984–1.0000).
  - On the T4 the model calls more images real, on all 8 generators. This is consistent with the 17b flips (fp16 moving borderline scores across the 0.5 threshold); the run does not test that cause.
  - The two sides are different images of the same distribution: the L4 values are on the CP4 dev split (2,400 per generator; SD v1.5 3,200), the T4 values on the frozen 20,000-image P1 test subset (2,500 per generator).
- **Outcome, as pre-registered:** the run stopped after the gate (record saved, runtime released). No block is retried or tuned. **All T4 blocks are excluded from results** (`reporting.registry.EXCLUDED_LABELS`). Phase C waits for an L4 (or a hardware route the lead approves, with its own parity step), where seed 42 runs again.
- **Compute:** 2.3254 h wall, 2.976 CU by rate; **3.01 CU by balance** (17.51 → 14.5).

### Phase C on the L4, session 1 — 2026-12-03 — gate PASS; stage B done except P3b; stage C pending

- **Hardware:** L4 bf16 (commit `c273030`); the T4 blocks of 1 Dec were rerun, none reused.
- **Gate (seed 42): PASS** — G1 4/4, 0 non-finite; G2 0.5101339042612494 (= the CP4 L4 reference); G3 0.7825 (≥ 0.7546); G4 0.9971 (≥ 0.9661).
- **Stage B:** cc, p4, p5_det, p5_uni, timings, cp8 done. **P3b failed**: a SID-Set mask (1024×1018) does not match its image (1024×1024), and the P3b path does not apply the pre-registered SID-Set mask rule. It is a code defect; P3b is **not scored in the main run**. The fix (the pre-registered rule, no new rule; a 1024×1018 regression test; every SID-Set mask path checked) merges after Phase C ends, and P3b then runs as a labelled post-freeze rerun with its own code hash. This failed attempt stays in the log.
- **Stage C** (unified seeds 123 and 2026 on P1, P2, P3): pending, for a resume session; P3b is not rerun there.
- **Compute:** 3.1971 h wall; **8.76 CU by balance** (14.5 → 5.74); the record's 7.034 is at 2.2 CU/h.
- All numbers: `docs/TESTING.md`, "Phase C session 1 run".

### Phase C on the L4, resume session — 2026-12-03/04 — main run complete

- **Stage C done:** unified seeds 123 and 2026 on P1, P2 and P3, same code hash and "L4 bf16" as session 1. Phase C's main run is complete for P1/P2/P3 × 3 seeds, plus det_p1, CC, P4, P5, timings and cp8 on seed 42.
- **3 seeds, mean ± sample sd:** P1 raw mean accuracy 0.8834 ± 0.0047 (harmonized 0.8651 ± 0.0054); P2 edited IoU all 2,434 0.5199 ± 0.0018 (dev 0.5136 ± 0.0033); P3 BR-Gen all 0.3780 ± 0.0152, unseen methods 0.3871 ± 0.0143.
- **P3b: not scored in the main run.** It runs as a labelled post-freeze rerun ("post-freeze rerun, code hash X") after the fix; the failed attempt stays in the log.
- **Compute:** 3.57 CU by balance this session (5.74 → 2.17); **Phase C 12.33 CU** (14.5 → 2.17), within `CU_CAP` 12.60 (raised from 11, Dhanush 3 Dec, logged deviation in `EXPERIMENT_LOG.md`).
- All numbers: `docs/TESTING.md`, "Phase C resume session run".

### P3b post-freeze rerun — 2026-12-04 — scored (labelled; not part of the main run)

- Notebook `17d_p3b_postfreeze.ipynb` (main `4a5c605`), L4 bf16, unified seed 42. Code after PR #89 (src `2424a6a…`, differs from the main run's `4030c72…`); checkpoint and P3b tar are the main run's. The main run's failed attempt (3 Dec) stays in the log.
- Attempt 1 stopped 0.45 min in (Drive mount dropped during the tar copy; nothing scored); attempt 2 done, all consistency checks pass.
- **P3b (6,000 images):** accuracy 0.6605, macro F1 0.6701 (edited 0.5830). Tampered pixels, 126 aspect-flagged masks excluded (1,874 images): edited IoU 0.2671, missed share 0.6714, wrongly marked 0.0322; incl. flagged 0.2661.
- **Compute:** 1.00 CU by balance (2.17 → 1.17). All numbers: `docs/TESTING.md`, "Notebook 17d run".

