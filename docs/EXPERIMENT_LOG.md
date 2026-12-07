# Experiment log

One entry per run: what ran, on which GPU, how long, compute units (CU) used, and the outcome.
Hours and CU are measured values from `runs/<run>/compute.json`, never estimates.

## Compute-unit ledger

| Date | Run | GPU | Hours | CU used | CU left (of 100) | Outcome |
|------|-----|-----|-------|---------|------------------|---------|
| 2026-11-11 | Milestone 1 build and CP0 local checks | none (sandbox CPU) | n/a | 0 | 100 | Tests, lint and audit pass; no Colab session used yet |
| 2026-11-11 | CP0 Colab check (`00_setup_and_data.ipynb`) | none (CPU runtime) | not recorded | not recorded (CPU runtime; read the balance in Colab) | not recorded | PASS |
| 2026-11-12 | Download 1 (`00c`, commit `b3f304a`): genimage_val, diffseg30k, sidset | none (CPU runtime) | 0.366 | not recorded (`CU_PER_HOUR` not set) | not recorded | DiffSeg30k downloaded and verified; SID-Set verified in place; GenImage Validation: 5 of 8 generators |
| 2026-11-12 | Download 2 (`00c`, commit `ad3b07d`, reused runtime) | none (CPU runtime) | 0.023 | not recorded | not recorded | Both failed: old code still in memory; Kaggle secret not visible |
| 2026-11-12 | Download 3 (`00c`, commit `ad3b07d`): genimage_val, genimage_sd14 | none (CPU runtime) | 0.534 | not recorded | not recorded | Validation fill wrote 3 tar files (36,000 images), count 96,411 vs 100,000 expected; SD v1.4 archive downloaded (96.5 GB) but subset stopped by the wrong "Drive free" figure (machine disk) |
| 2026-11-13 | Download 4 (`00c`, commit `74e08af`): genimage_sd14 | none (CPU runtime) | 0.186 (since the last run of Cell 2) | not recorded | not recorded | SD v1.4 subset verified: 80,000 images (40,000 + 40,000), 8 tar files, 22.9 GB; local archive deleted |
| 2026-11-13 | Download 5 (`00c`, commit `dc87494`): genimage_val | none (CPU runtime) | 0.385 | not recorded | not recorded | SD v1.4 fill tar found unreadable, 12,000 images refilled from the archive (25.4 GB download, local only); count 96,411: Midjourney 6,000 real / 2,411 generated |
| 2026-11-13 | Download 6 (`00c`, after PR #7): genimage_val | none (CPU runtime) | 0.653 (39.2 min) | not recorded | not recorded | 3,589 missing Midjourney images added; Drive equals the archive counts; **verified: 100,000 images, 8 generators** |
| 2026-11-13 | Data probe (`00b`, commit `0c6d6d4`), read-only | none (CPU runtime) | 0.869 (52.1 min) | not recorded | not recorded | `cp1_probe*.json` in `runs/checkpoints`: formats, JPEG qualities, sizes, blockiness per source and class; DiffSeg30k card (mask map 0–8) |
| 2026-11-14 | CP1 run (`01`, commit `a14d717`), Cells 1–5 | none (CPU runtime) | 2.692 (161.5 min) | not recorded | not recorded | **CP1 FAIL**: 169 cross-split duplicate groups; near-duplicates P2 1.18%, P3b 5.88%; blockiness separations 0.6675 (GenImage) and 0.6587 (SID-Set); metadata classifier 0.5353 |
| 2026-11-14 | CP1 run 2 (`01`, commit `c001cb2`), Cells 1–5 | none (CPU runtime) | 0.429 (25.7 min) | not recorded | not recorded | Criteria met (0 cross-split duplicates; counts equal; metadata 0.5411); stop and ask on blockiness (GenImage 0.6675, pooled vs edited 0.6205 / 0.642) |
| 2026-11-14 | CP1 run 3 (`01`, commit `2feec5a`), Cells 1–5 | none (CPU runtime) | 0.359 (21.5 min) | not recorded | not recorded | **CP1 PASS**: 0 cross-split duplicates; counts equal; metadata 0.5089; no blockiness stop (GenImage trace accepted) |
| 2026-11-14 | CP1 run 4 (`01`, commit `0f8b35c`), Cells 1–5 | none (CPU runtime) | 1.169 (70.1 min) | not recorded | not recorded | **CP1 PASS** (spec-review design): 0 cross-split duplicates; counts equal; metadata 0.5055; no stop; `.jsonl` keys only file names; q75 share 0.363 / 0.370 / 0.365 |
| 2026-11-14 | Crop diagnostic (`02`, commit `b087db6`), Cells 1–4 | none (CPU runtime) | 0.343 (20.6 min) | not recorded | not recorded | Run 4 reproduced (1,585 of 3,000 edited draws failed); 1,583 failed above 90%, 2 below 1%; 5,930 of 11,382 edited training images have no valid window; median edited share 100% (1,048,576 px) |
| 2026-11-14 | CP1 run 5 (`01`, commit `9a134bc`), Cells 1–5 | none (CPU runtime) | 1.478 (88.7 min) | not recorded | not recorded | **CP1 PASS** (accepted): criteria met (metadata 0.5071); stop flag base disagreement 13.1% accepted by Dhanush; P2 2,434 (1,287 real-base); 68 of 3,000 edited draws failed, all replaced |
| 2026-11-15 | Pack training shards (`04`, commit `7c7dcfb`), Cells 1–5 | none (CPU runtime) | 1.239 (74.3 min; about 44 min of it staging the four sources) | 0.10 (1.239 h × 0.08 CU/h, the rate shown in Colab's resource panel) | 88 (balance read in Colab after the run) | 116,759 images in 18 shards, 15.75 GB (estimate 16.30 GB); 11,779 edit masks; packed bytes equal a fresh harmonization for 800 / 800 sampled images (200 per source); index sha256 `1085a527…` |
| 2026-11-15 | CP2 attempts (`05`, commits `7c7dcfb`–`911bf37`), stopped | L4 | not recorded (no run record: the notebook stopped before Cell 9) | not recorded (1.7 CU/h; read the balance in Colab) | not recorded | Stopped in Cell 4: (1) Drive-cached CLIP file was 79 bytes of link text; (2) Colab's torchao 0.10 refused by peft; (3) an old copy of the notebook's cells pointed at the Drive cache again, caught by the new weights hash check; (4) the epoch plan read ~9,000 edit masks through the Drive mount (>40 min, interrupted). Fixes: PRs #24 and the local shard copy |
| 2026-11-15 | CP2 (`05`, commit `2673e8f`), Cells 1–9 | L4 | 0.246 (Cells 2–9) | 0.42 (1.7 CU/h) | not recorded (read the balance in Colab) | **CP2 PASS** (script verdict): overfit 100% at step 25; kill-resume max loss difference 0.024%; views 0.064 ms, trace 0.631 ms per image; peak 5.64 GB at batch 32 bf16; loader 253.9 images/s; shards staged in 404 s |
| 2026-11-15 | CP3 unified, seed 42 (`06`, commit `f2d0e1c`): A1 + 20 epochs | L4 | 3.015 (session; 2.056 GPU training hours) | 5.85 (1.94 CU/h) | not recorded (read the balance in Colab) | **CP3 PASS** (script verdict): A1 accuracy 1.0 at step 25, mask F1 0.871 at step 50; best epoch 20: macro AUC 0.998221, mask F1 0.762032, real marks 0.0815 / area 0.008319, generated 0.0179 / 0.004010, binary mIoU 0.661394 |
| 2026-11-16 | CP3 detection, seed 42 (`06`, commit `f2d0e1c`): 15 epochs | L4 | 1.547 (session; 1.023 GPU training hours) | 3.00 (1.94 CU/h) | not recorded (read the balance in Colab) | **CP3 PASS** (script verdict): best epoch 15: binary AUC 0.999717, SD v1.4 accuracy 0.991568 |
| 2026-11-17 | Localization diagnosis, CP3 unified (`08`, commit `c8ed936`), validation only | L4 | 0.827 | 1.60 (1.94 CU/h) | not recorded | Whole-image edited IoU 0.3946 (crops 0.677); over-marking 28.9% of pixels (AI bases 35.9%), misses 19.1%; real images called edited 8.9% |
| 2026-11-17 | CP4 fix sampler check (`10`, commit `616bec5`) | none (CPU runtime) | 0.082 (294 s) | not recorded (CPU runtime) | not recorded | No material change: real vs not real 0.5122 → 0.5120; every change ≤ 0.002 |
| 2026-11-17 | CP4 gate, CP3 models, P2 off (`09`, commit `616bec5`), P1 development split | L4 | 1.405 | 2.73 (1.94 CU/h) | not recorded | **G1 FAIL** (detection 0.7846 raw / 0.7771 harmonized; probe 0.8136 / 0.8015); RF PASS; G2 not run |
| 2026-11-17 | CP4 fix: unified seed 42 with context crops (`11`, commit `ff36b71`): 20 epochs | L4 | 3.056 (session; 2.0126 GPU training hours) | 5.20 session, of which training 3.421 (1.7 CU/h) | not recorded | Health FAIL on A2 only (real-crop marked area 0.010302 > 0.01); best epoch 15: macro AUC 0.997864, mask F1 0.758295 |
| 2026-11-17 | Localization diagnosis, fixed unified (`08`, `RUN_EXPERIMENT='eviground_ctx'`, commit `ff36b71`) | L4 | 0.652 | 1.26 (1.94 CU/h) | not recorded | Whole-image edited IoU 0.4335; over-marking 21.5% (AI bases 26.3%); misses 22.8%; real images called edited 10.5% |
| 2026-11-18 | CP4 gate with P2 on, **by mistake on the CP3 unified model** (`09`, `RUN_EXPERIMENT` left `None`, commit `33707a3`) | L4 | 2.232 | 4.33 (1.94 CU/h) | not recorded | Not the gate run (G2 is gated on the fixed model). CP3 unified on P2 dev: edited IoU 0.4904; G1/RF identical to 17 Nov |
| 2026-11-18 | **CP4 G2 gate**, fixed unified, P2 only (`09`, `RUN_EXPERIMENT='eviground_ctx'`, `P1_ENABLED=False`, commit `ff1b14d`) | L4 | 0.370 | 0.72 (1.94 CU/h) | about 44.3 (45 reported by Dhanush before the run, minus 0.72) | **G2 FAIL**: edited IoU 0.5101 (real base 0.7471; held-out pixels 0.4588). CP4 FAIL (G1, G2); RF PASS |
| 2026-11-18 | Frozen evaluation subsets (`12`, CPU, commit after PR #46) | none (CPU runtime) | 0.0977 | 0.008 (0.08 CU/h) | about 44.3 | Chameleon.zip 2,683,359,341 bytes, 26,033 images (real 14,863, generated 11,170), 0 unreadable; P4 2,500 + 2,500 (`50167dd2…`); P1 20,000 = 1,250 per generator and label (`881098bb…`) |
| 2026-11-18 | Unified, final configuration, seeds 123 and 2026 (`13`, commit `911e680`), one session | L4 | 5.768 (session; training 2.0364 + 1.7304 GPU h) | **about 12.5–13 measured from the balance** (44.3 → 31–32 reported by Dhanush); the notebook recorded 9.805 at 1.7 CU/h (runs 3.462 + 2.942), so the real rate is about 2.2 CU/h | about 31–32 | Seed 123 health **PASS** (best epoch 18; macro AUC 0.997629; mask F1 0.743497; A2 area 0.008986). Seed 2026 health **FAIL on A2 only** (area 0.010192 > 0.01; early stop at epoch 17, best 12; macro AUC 0.997456; mask F1 0.754473); kept, as seed 42 was (Dhanush, 18 Nov) |
| 2026-11-18 | Frozen P6 subsets (`12b`, CPU, commit `a843a74`) | none (CPU runtime) | 0.182 | 0.015 (0.08 CU/h) | about 31–32 | P6 1,500 (`c12ba888…`), P6_mllm 500 (`1aa9bb7e…`), P6_deletion 300 (`c42ed65c…`); real images GenImage 50 / SID-Set validation real 50 (no unedited DiffSeg30k validation image exists) / Chameleon 50; 0 near-duplicates of training |
| 2026-11-19 | CP5 + P6 explanation pass (`14`, commit `1973329`), unified final configuration seed 42 | L4 | 0.639 (last session only) | **about 7 by balance** (the record: 1.405 at 2.2 CU/h, last session only; an earlier session went unrecorded; estimate 3.0) | 28.19 | **CP5 FAIL**: Grad-CAM++ EPG 1.38× (bar 1.5×), SSIM 0.455; decoder EPG 2.00×, SSIM 0.545; pixel deletion confounded (≈ insertion). Fallback: decoder primary. P6 EPG ratio Grad-CAM++ 1.16× / decoder 1.65× |
| 2026-11-24 | CP5 repair: token deletion + randomization rerun, P6 cache built (`15`, commit `1050c24`), unified final configuration seed 42 | **T4** (the record says `Tesla T4`; planned L4) | 1.3405 | **1.71 by balance** (28.19 → 26.48, Dhanush); the record says 2.949 at the L4 rate of 2.2 CU/h, which does not apply to a T4; its `cu_balance_start` reads 28.02 | 26.48 | Token deletion **VALID** (oracle 0.511 vs random 0.569, p 5.3e-6); decoder **PASS** (0.435, p 2.5e-35); Grad-CAM++ **PASS** (0.503, p 1.7e-17). Randomization last step, validation: Grad-CAM++ SSIM 0.376, decoder 0.546 (fail; Spearman 0.130). 26 SID-Set masks stretched to their image (aspect mismatch) |
| 2026-11-24 | Test-set tar cache + P5 freeze (`16`, commit `ac15b6e`) | none (CPU runtime) | 1.4031 | **0.11 by balance** (26.48 → 26.37, Dhanush); the record says 0.112 (0.08 CU/h × wall) | 26.37 | 6 verified tars on Drive `runs/cache/tests/` (each re-hashed from Drive, one member decoded): p1_subset 20,000 (5.12 GB), p2 2,434 + masks (1.69 GB), p3_brgen 6,000 + masks (2.72 GB), p3b 6,000 / 2,000 masks (3.40 GB), p4 5,000 (0.52 GB), claims_edit_src 150 (0.02 GB). P5 frozen: 4,500 images, `7d62dd00a4a9…`. `claims_edit_src` first failed (COCO not staged; fixed by a Colab cell, then in the repo) |
| 2026-11-25 | **CP6 / Phase D**: grounded reports (Qwen2.5-7B AWQ) for P6 1,500, template, no-verifier, image baseline (Qwen2-VL-7B AWQ) on P6_mllm 500 (`18`; session 1 on the old main, session 2 commit `f2fd5b9`) | T4 (paid) | session 2: 0.9228 (session 1 not recorded) | **2.94 by balance for both sessions** (26.37 → 23.43, Dhanush); the record gives 1.181 for session 2 (1.28 CU/h × wall), so session 1 took about 1.76. Estimate 1.5 for one session; missed because the first session ran the grounded loop and then stopped on the image-baseline smoke test (the prompt bug fixed in #59) plus diagnostics, and the second session repeated the vLLM install and the model download | 23.43 | First pass GR 0.9528 / HR-E 0.0472 (P6). HR-GT P6: grounded 0.1736, no verifier 0.1762, template (as run; 91 templates broke rule (c)) 0.2279; P6_mllm: grounded 0.1582, image baseline 0.5907. Verdict accuracy 0.8161 (detector) vs 0.3128 (image baseline). CP6 pending criterion 2 |
| 2026-11-25 | 17b CPU freeze step(s) of the T4 parity sample and other runtime time, not attributed to one run (notebook 18b had not run) | CPU runtime(s) | not recorded | **0.46 by balance** (23.43 → 22.97) | 22.97 | `T4_parity` frozen: 300 + 300 validation images, `9cb0713ed211…` |
| 2026-11-25 | **T4 (fp16) vs L4 parity** (`17b`, commit `705c038`), unified final configuration seed 42 | T4 (paid) | 0.2259 | **0.22 by balance** (22.97 → 22.75, Dhanush); the record says 0.289 at 1.28 CU/h | 22.75 | **FAIL** (pre-registered, card `sg_7l6fqqbkw1`): P2 IoU 0.50825 vs 0.51013 (pass); real verdict agreement 0.9567, median \|ΔIoU\| 0.0160, probe agreement 0.9867 (all fail). Phase C waits for an L4 |
| 2026-11-27 | **CP6 analysis** (`18b`, on main), the stored Phase D reports re-scored: template fix, HR-GT split, image-baseline confusion, CP6 criterion 1 | none (CPU runtime) | 0.4944 | **0.04 by balance** (22.75 → 22.71, Dhanush); the record says 0.04 (0.08 CU/h × wall) | 22.71 | As-run HR-GT reproduces notebook 18. CP6 criterion 1 **pass** (5,369 final claims, 0 failing). Region-only HR-GT on P6_mllm: grounded 0.1309 vs image baseline 0.1826 |
| 2026-11-28 | CP8 notebook 19 failed attempts 1–2 (`19`): the tokenizers build on Python 3.13, then Colab's peft (fixed in #68, #69) | T4 | not recorded | **0.33 by balance** (22.71 → 22.38, Dhanush) | 22.38 | No pairs generated |
| 2026-11-28 | CP8 notebook 19 attempts 3–7 and the smoke test (`19`): `NameError` after a restart, the hub pin (#70), a download drop, a system-RAM crash on the 12.7 GB T4 (fixed by the two-stage load, #71), an old cell after the merge; then the 2-pair smoke test | T4 | smoke 0.1308 (others not recorded) | **1.12 by balance** (22.38 → 21.26, Dhanush); the smoke test alone 0.167 by rate | 21.26 | Smoke: 2/2 kept, median 22.21 s/image, peak GPU 12.826 GB, CU estimate for 150 pairs 1.33 |
| 2026-11-28 | **CP8 generation, full run** (`19`, commit `8c91b24`), Kolors-Inpainting, two-stage load | T4 (standard, 12.7 GB RAM) | 0.989 | **1.22 by balance** (21.26 → 20.04, Dhanush); the record says 1.266 (1.28 CU/h × wall) | 20.04 | 129 attempted: 126 kept, 3 not visible. Drop rule **FAIL**: (21 + 3)/150 = 0.16. Tar `claims_edit` 255 images (129 real + 126 edited), 126 masks, `b4aa62fe97da…` |
| 2026-11-28 to 2026-12-01 | Not attributed to a recorded run (between the CP8 full run and Test B) | unknown | not recorded | **2.22 by balance** (20.04 → 17.82, Dhanush); cause unknown, flagged to Dhanush | 17.82 | No result file belongs to this spending |
| 2026-12-01 | Test A, T4 sensitivity of the 17b result, from the saved 17b and notebook 08 outputs (sandbox) | none (sandbox CPU) | n/a | 0 | 17.82 | 11 of the 13 real-verdict flips are images the L4 got wrong (flip rate 11/30 = 0.367 vs 2/270 = 0.0074); real accuracy L4 0.900 (CI 0.863–0.933), T4 bounds 0.893–0.930; per-image IoU paired difference −0.0083 (CI −0.0141 to −0.0029); T4/L4 time per tile 1.411. File `17b_t4_sensitivity.json` |
| 2026-12-01 | **Test B**, T4 fp32 vs fp16 vs L4 (`17c`, commit `6270382`), unified final configuration seed 42 | T4 | about 0.214 (from the rate figure) | **0.29 by balance** (17.82 → 17.53, Dhanush); the record says 0.274 (1.28 CU/h × wall) | **17.53** | fp32 agreement 0.96 (rule ≥ 0.995) and time ratio 3.406 (rule ≤ 1.3): **fp32 rejected, Phase C precision fp16**. fp16 reproduced the 13 flips; fp16 and fp32 agree on 299/300 |
| 2026-12-01 | **Phase C stage A + seed-42 gate** (`17`, commit `13b239c`), T4 fp16 deviation; one session including an attempt stopped and rerun inside it | T4 | 2.3254 | **3.01 by balance** (17.51 → 14.5, Dhanush; the gate record's start balance is 17.51, 0.02 below the 17.53 after Test B); the record says 2.976 (1.28 CU/h × wall) | **14.5** | **Gate FAIL on G3**: detection P1 raw mean accuracy 0.719 < 0.7546 (L4 0.7846). G1, G2 (0.50825), G4 (0.9994) pass. Stopped after the gate; all T4 blocks excluded from results |
| 2026-12-02 | Tables, figures and RESULTS.md (`20`, commit `e7b74e5`), from the input registry | none (CPU runtime) | 0.0051 | 0.0004 by rate (0.08 CU/h × wall; the notebook rounds to 0.0) | 14.5 (no balance read) | 6 tables, 2 figures, `RESULTS.md` (copied to `docs/RESULTS.md`, SHA-256 `8d3bc1f363f5…`). Matrix: C1 Phase C PENDING, CP4 dev FAIL; C2 CP6 criterion 1 PASS; C3 CP5 validation FAIL, token deletion PASS ×2; C4 CP8 drop rule FAIL; Phase C 24 of 24 values PENDING |
| 2026-12-02 | Notebook 20 reruns after the CP6 criterion-2 fix: one on main (`e7b74e5`, 0.0054 h, old code, criterion 2 still PENDING) and one on the #82 branch (`2c5d8b0`) | none (CPU runtime) | about 0.005 each | about 0.0004 each by rate | 14.5 (no balance read) | Second run: CP6 criterion 2 **FAIL** (7 of 30 unsupported) from `runs/cp6/cp6_read30_marks_seed42.json` (`c581eac6…`); `docs/RESULTS.md` replaced (SHA-256 `e5ce83e70725…`) |
| 2026-12-03 | Notebook 25, manuscript integrity (text only), four CPU runs on main: `f7a86fd` (0.0029 h), `8e3bf9e` (0.0031 h), `338a707` (0.0025 h), `36fb19e` (0.0027 h) | none (CPU runtime) | 0.0112 in all | 0.0 by rate (rounded; about 0.0009 at 0.08 CU/h) | not read | Untraced numbers 41 → 0 → 0 → 0; numbers found 104 / 110 / 132 / 132; `\PENDING` 21 / 21 / 21 / 29; `\CITE` 7 each; `\VC` 0; claim words 0; secrets 0. `pass` false only because of the PENDING and CITE tags |
| 2026-12-03 | Notebook 20 rerun (`8e3bf9e`), tables, figures and RESULTS.md | none (CPU runtime) | not recorded | about 0.0004 by rate | not read | `docs/RESULTS.md` replaced (SHA-256 `b27c3b755dd6…`); matrix unchanged; new sources listed (`cp1_data_integrity.json`, both localization diagnoses, `cp6_reports_seed42.json`) and more key paths per source for the manuscript tables |
| 2026-12-03 | **Phase C session 1** (`17`, commit `c273030`): stage A (rerun on the L4) + gate, stage B; stage C interrupted by hand | L4 | 3.1971 | **8.76 by balance** (14.5 → 5.74, Dhanush); the record says 7.034 (2.2 CU/h × wall), so the measured value is 24.5% above the notebook's count (measured rate about 2.74 CU/h) | **5.74** | Gate **PASS**. Stage B done except **P3b failed** (SID-Set mask 1024×1018 on a 1024×1024 image; code defect, not scored; fixed after Phase C). Stage C (seeds 123, 2026) not run |
| 2026-12-03/04 | **Phase C resume session** (`17`): cells 1–6 (stage A reused, gate PASS), stage C seeds 123 and 2026 (P1, P2, P3), cell 12; P3b not run | L4 | 1.1641 | **3.57 by balance** (5.74 → 2.17, Dhanush: B1 5.58 before cell 11, B2 3.98 after seed 123 = 1.60, B3 2.17 after seed 2026 + cell 12 = 1.81); the record says 2.561 (2.2 CU/h × wall) | **2.17** | Unified 3 seeds, mean ± sd: P1 raw 0.8834 ± 0.0047; P2 all 0.5199 ± 0.0018; P3 unseen methods 0.3871 ± 0.0143. **Phase C total 12.33 CU by balance (14.5 → 2.17)**, within the approved cap 12.60 |
| 2026-12-04 | **P3b post-freeze rerun** (`17d`, commit `4a5c605`; labelled, not part of the main run): attempt 1 failed (Drive mount dropped during the tar copy, nothing scored), attempt 2 done | L4 | 0.0219 + 0.3345 | **1.00 by balance** (2.17 → 1.17, Dhanush: attempt 1 + setup 0.10, attempt 2 0.90); the records say 0.048 + 0.736 (2.2 CU/h × wall) | **1.17** | P3b 6,000 images: accuracy 0.6605, macro F1 0.6701; tampered-pixel edited IoU 0.2671 (1,874 images, 126 flagged masks excluded; 0.2661 incl.). Phase C + P3b rerun: 13.33 CU by balance (14.5 → 1.17) |
| 2026-12-04 | Statistics (`21`, commit `a993f81`) on the Phase C blocks | none (CPU runtime) | 0.2648 | **0.02 by balance** (1.17 → 1.15); the record says 0.021 (0.08 CU/h × wall) | **1.15** | P1 test: detection raw 0.7825 vs probe 0.8128 (McNemar Holm 2.59e-44); unified raw 0.8881 vs probe 0.8911 (Holm 0.3333). P2/P3 CIs PENDING |
| 2026-12-04 | Tables and RESULTS (`20`, commit `a993f81`) | none (CPU runtime) | 0.2423 | **0.02 by balance** (1.15 → 1.13); the record says 0.019 | **1.13** | `phase_c_test` 40 values, 2 PENDING; P3b rerun table; `docs/RESULTS.md` replaced (SHA-256 `e14e393bce9d…`) |
| 2026-12-04 | Tables and RESULTS rerun after the `fmt_float` fix (`20`, commit `d150c0d`) | none (CPU runtime) | 0.2386 | **0.019 by rate** (Dhanush read 1.13 → 1.13; 0.019 by rate would show about 1.11, so that reading is unverified, possibly delayed) | **1.13** | C1 Holm p now printed 2.59e-44 (was "0.0000"); all else unchanged, 2 of 40 PENDING; `docs/RESULTS.md` replaced (SHA-256 `4b8f481ff60b…`) |
| 2026-12-07 | Statistics (`21`, commit `87a08db`) after PR #97 (risk-coverage, timings in the stats) | none (CPU runtime) | 0.2409 | about 0.019 by rate (balance not read) | not read (101.12 after the AIDE attempt earlier today) | Same Phase C inputs; adds P1 risk-coverage and the timings block to the statistics |
| 2026-12-07 | Tables and RESULTS (`20`): first attempt on `87a08db` stopped in cell 4 (HF cache on Drive, fixed in PR #98); rerun on `84f2f56` done | none (CPU runtime) | failed attempt not recorded; rerun 0.2699 | rerun about 0.022 by rate (balance not read) | not read | New tables: verifier, risk-coverage, efficiency (165.51 GFLOPs per 256 tile; 322,706,209 parameters, 19,526,433 trainable); matrix unchanged; `docs/RESULTS.md` replaced (SHA-256 `08980f48c416…`) |

**Cap after Phase C (4 Dec 2026):** balance 1.17 CU after the P3b rerun (1.13 after notebooks 21 and 20 on CPU; still read as 1.13 after the notebook 20 rerun, an unverified reading, about 1.11 by rate); no cap beyond it is in force. `docs/COMPUTE_PLAN.md` (revised 4 Dec) proposes per-tranche caps: Tranche 1 (detection seeds + trimmed CP7 baselines) 18.4 CU, Tranche 2 (Phase F semantic-only) 11.4 CU, optional Tranche 3 (trace-only) 11.4 CU; EviGround v2 deferred. No GPU run starts until Dhanush approves a tranche cap in writing.

**Budget deviation (approved by Dhanush, 3 Dec 2026, after seed 123):** `CU_CAP` raised from 11 (the 25 Nov hard limit) to **12.60** (= 14.5 − 3.98 + 2.08), so that seed 2026 could run under the pre-agreed rule (seed 123 cost ≤ 1.9 CU and B2 ≥ 0.7 reserve + 1.3 × seed 123's cost: 1.60 and 3.98 ≥ 2.78, both met). Phase C used 12.33 CU by balance; 2.17 CU remain, ≥ the 0.7 kept for the P3b post-freeze rerun.

**Decision recorded (1 Dec 2026, Dhanush's research lead):** Phase C runs entirely on a T4 in **fp16**
as a labelled deviation ("T4 fp16, parity failed"): the 17b parity check failed (real verdict agreement
0.9567, median |ΔIoU| 0.0160, probe agreement 0.9867; pooled P2 IoU 0.50825 vs 0.51013 passed) and
stays FAIL; Test B rejected fp32. `CU_CAP` stays 9.7; `PHASE_C_BALANCE_START = 17.53` for the first
start and every resume.
**Outcome (1 Dec 2026):** the seed-42 gate failed on G3, so the T4 run stopped after stage A; its blocks are excluded from results and Phase C waits for an L4 (or a lead-approved hardware route with its own parity step).

## Runs

Training runs so far (seed 42, notebook 06, commit `f2d0e1c`); the numbers per criterion are in
`docs/CHECKPOINTS.md` (CP3), the compute in the table above:

- `Paper 1/runs/eviground_unified_seed42/` (A1 record in `eviground_unified_seed42_overfit/`);
- `Paper 1/runs/eviground_detection_seed42/`.

The CP4 fix run (notebook 11, `data.context_crop_share=0.3333`, commit `ff36b71`):
`Paper 1/runs/eviground_ctx_unified_seed42/` (A1 record reused from CP3).

The extra seeds of the final configuration (notebook 13, commit `911e680`, 18 Nov 2026; A1 record reused from CP3);
CP3 health per seed in `docs/CHECKPOINTS.md`:

- `Paper 1/runs/eviground_ctx_unified_seed123/`;
- `Paper 1/runs/eviground_ctx_unified_seed2026/`;
- the health files `training_health_unified_ctx_seed{123,2026}.json` and the session record `compute_unified_seeds.json`
  in `Paper 1/runs/checkpoints/`.

Frozen evaluation subsets: P1 and P4 (notebook 12) and P6, P6_mllm, P6_deletion (notebook 12b), all in
`Paper 1/runs/checkpoints/eval_subsets.json`; no model has been scored on them yet.

Test-set evaluation so far: only the CP4 development splits, for the gate. P1 dev was scored on the CP3 models (notebook 09,
17 Nov 2026), and P2 dev on the fixed unified model (G2, 18 Nov 2026; and once on the CP3 unified model by mistake, as
recorded above).

### Training shards (Milestone 3), 15 Nov 2026

From Drive `Paper 1/runs/checkpoints/pack_shards.json` (notebook 04, commit `7c7dcfb`):

- Manifest: CP1 run 5 (`manifest_sha256` `ef4f4f12…`); mask rule "diffseg30k: AI-generated base read
  as 0 (border + most frequent value), v1, 14 Nov 2026"; `index_sha256` `1085a527…`.
- 116,759 images (train / val): COCO real 4,340 / 483; DiffSeg30k edited 10,602 / 1,177 and real
  4,344 / 479; GenImage generated 35,937 / 3,993 and real 32,139 / 3,597; SID-Set generated 8,890 / 988
  and real 8,804 / 986. Edit masks: 11,779 (every edited image, no other).
- 18 shards, 15.75 GB on Drive (estimate 16.30 GB: 3.5% above); Drive quota free before: 5,250.8 GB.
- Check: packed bytes equal a fresh harmonization (and the stored edit mask the CP1 mask) for 200
  seeded images of each source: 0 mismatches.
- The session record's `drive_free_gb` (109.8) is the Colab file system's figure, not the quota.

### Data downloads (Milestone 2), 12–13 Nov 2026

Hours are the `wall_time_h` of each run record in Drive `Paper 1/runs/checkpoints/cp1_download_*.json`
(time from Cell 2 to Cell 4 of `00c_data_download.ipynb`). CU were not recorded: the runs used CPU
runtimes and `CU_PER_HOUR` was left empty; read the balance in Colab to fill this in.

- The run records' "Drive free" figures before 13 Nov are the Colab machine's disk, not the Drive
  quota (see `docs/TESTING.md`, 12 Nov). Drive usage on 12 Nov: 134.28 GB of 5 TB (read by Dhanush).
- State after download 6 (13 Nov 2026): all four CP1 datasets verified (`_DONE`): GenImage
  Validation (100,000 images; per generator 6,000 real + 6,000 generated, SD v1.5 8,000 + 8,000, as in
  the Kaggle archive), GenImage SD v1.4 subset (40,000 + 40,000), DiffSeg30k (both zips, SHA-256),
  SID-Set (10,000 / 2,000 per class). Drive quota after the run: 244.0 GB used of about 5.5 TB.
- Leftover: `01_GenImage/Validation/genimage_val_sd14.tar` (3.2 GB, unreadable) and its `.json`; SD v1.4
  was refilled as loose files, so both can be deleted.
- Data probe (13 Nov 2026, `cp1_probe_summary.json`, 300 headers and 40 blockiness samples per
  group): see the CP1 findings in `docs/CHECKPOINTS.md` once CP1 is recorded. Open questions raised
  with Dhanush: SID-Set compression history differs by class; DiffSeg30k has no JPEG images to
  measure a harmonization quality from; source image size versus crop size in the metadata check;
  `Chameleon.zip` not found.
