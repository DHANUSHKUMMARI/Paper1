# Compute plan after Phase C — proposal, 4 Dec 2026 (revised after Dhanush's review; Tranches 1 and 2 approved, Tranche 3 not approved)

**Status (8 Dec 2026):** **Tranche 1 approved by Dhanush, cap 17.6 CU**, from a tranche start balance of 99.14 CU.
**9 Dec 2026:** Dhanush raised the Tranche 1 cap to **21.1 CU** (+3.5) for the notebook 24b P3/P3b rerun (below).
**Tranche 1 closed (14 Dec 2026):** 99.14 → 78.86 = **20.28 CU by balance**, of the 21.1 CU cap (0.82 unused). Later runs are not counted in it.

**Tranche 2 approved (Dhanush, 15 Dec 2026): ablation 2 (semantic-only), cap 11.4 CU by balance, counted from 77.93.** Defined, scored and decided as in the `docs/ANALYSIS_PLAN.md` amendment of 15 Dec 2026 (written before any code or run). Estimate 10.3 CU by rate (training 8.4, P1 + P2 + P3 blocks 1.9). Checked before each block and inside it (the 24b deadline). Tranche 3 (trace-only) is decided after Tranche 2's results.

**Notebook 29, light L4 rerun of the figure masks (approved by Dhanush, 18 Dec 2026; recorded before the run).**
- **Why:** notebook 29's CPU pass (bf16) recomputed the 6 shown P2 masks and every TP / FP / FN differed from `rescore_counts_s42_p2.csv` (`runs/figures/recompute_state.json`), so the pre-declared L4 bf16 fallback applies.
- **What:** one L4 session runs cells 1-5 with `RERUN_ON_L4 = True`. Only the table rebuild is skipped; the checkpoint, P2 / P6 tars and counts CSV are checked against the tag and the CPU gate's manifest. It rescores the differing images and computes the randomization maps, and saves both with their SHA-256 (`runs/figures/l4_recompute.json`). A CPU session then runs cells 1-7 and reads them back (hashes checked).
- **Cap:** **0.5 CU, counted from cell 2**, at the measured L4 rate 2.74 CU/h (about 11 min), checked before each image and each randomization step; outputs scored before a cap STOP are kept with their hashes. Actual CU by balance goes into the ledger.
- **Rule unchanged:** exact counts or STOP. Pre-declared fallback if an L4 count still differs: the localization-examples figure is not drawn and its manuscript slot is removed (superseded 22 Dec 2026, Dhanush: image, ground truth and saved IoU alone are not published; until then the fallback dropped only the prediction columns). The 21 Dec L4 run differed on 6 of 6 images, so this applies.

**Tranche 1 addendum: TruFor P2 rerun with per-image pixel counts (approved by Dhanush, 15 Dec 2026; recorded before the run).**
- **What:** notebook 24b scores P2 only (TruFor, released weights, zero-shot), on an **L4**, and saves integer TP / FP / FN / TN per edited image (`t1c_p2_trufor_counts.csv`, block `block_t1c_trufor_p2_counts.json`). P3 and P3b are not rerun.
- **Cap:** **1.5 CU by balance**, counted from **78.77** (the balance when it was approved), checked before the block and inside it; plus the per-session cap of 11.4 CU. Estimate 1.4 CU by rate: the P2 block 1.0 (run 3's P2 block took 15.96 min for 2,434 images, 0.73 CU at 2.74 CU/h), so the block starts only if setup used at most 0.5 CU, plus 0.4 setup. Inside the block the deadline of P3 and P3b (run 4) is checked before each image: it stops cleanly before the cap, keeps every finished image and resumes in a later session (still within this cap). A stopped P2 block is reported as incomplete and its values stay PENDING until it finishes (Dhanush, 15 Dec 2026, on Codex's finding on #125).
- **Replaces run 3 for the P2 rows only**, with the **same scoring code as P3/P3b** (the `src` tree `31e00a5` of runs 4 and 5), not the same code tree: the scoring path (adapter, preprocessing, pixel metric, threshold, size filter, configs) is unchanged and only the counts writer and the P2-only notebook path differ. The diff is recorded in `docs/TESTING.md` before the run; if the scoring path differed, there would be no run.
- **Size filter:** the run 4 pixel limit (5,898,240 pixels, L4) is applied to P2 too; skips are reported as n / N (expected 0).
- **Pre-registered stop rule:** if the pooled edited IoU differs from run 3's **0.31662559647909677** by more than **0.005**, stop and report before any reporting change.

T1-a runs in notebook 23 (`23_detection_seeds.ipynb`), under the per-session cap of 11.4 CU and the tranche
cap, both checked before every block. Tranche 2 is approved (15 Dec 2026, cap 11.4 CU by balance from 77.93); Tranche 3 is not approved (decided after Tranche 2's results). C4 (P7 metrics on Claims-Edit) is not run (ANALYSIS_PLAN amendment of 15 Dec 2026). **No GPU run starts until
Dhanush approves a tranche cap in writing.** Each tranche is approved on its own. Estimates below are not
measurements; every run is entered in `EXPERIMENT_LOG.md` by balance.

**Rules:**
- Rate: **2.74 CU/h** on the L4, measured by balance (Phase C session 1: 8.76 CU over 3.1971 h). The
  notebooks' 2.2 CU/h is not used for planning. The P3b rerun measured 2.69 CU/h; notebook 13's balance gave
  about 2.2, so 2.74 is the conservative choice.
- L4 bf16 only. **No A100** until the research lead approves the route and a 17b-style parity step passes
  with the same rules.
- All changes to `src/`, `configs/` or notebook 17 go in **one batched PR**, merged before the first run.
- Each tranche runs under its own `CU_CAP` = its estimate + 10%. The existing between-block check stops a
  session cleanly before a block would pass it.

## Measured basis (wall hours × 2.74)

**Setup rule:** rows marked "session" are whole Colab sessions, so their hours already include setup
(install, staging, model load); nothing is added for them. Rows marked "block" exclude session setup, so each
separate GPU session built from blocks carries **0.7 CU** of setup (about 0.25 h).

| Work | Measured wall (source) | Kind | CU |
|---|---|---|---|
| Unified training, one seed (notebook 11) | 3.056 h | session | 8.4 |
| Detection training, one seed (notebook 06) | 1.547 h | session | 4.2 |
| Unified P1 + P2 + P3 test blocks, one seed, incl. staging (notebook 17, seed 42) | 41.1 min | block | 1.9 |
| Detection P1 block, raw + harmonized, with probes (notebook 17) | 20.7 min | block | 0.95 |
| Unified P2 / P3 / P3b blocks (notebook 17 / 17d) | 6.4 / 9.1 / 19.76 min | block | — |
| Validation localization diagnosis (notebook 08) | 0.652 h | session | 1.8 |
| Dev gate, P1 dev only (notebook 09, P2 off) | 1.405 h | session | 3.85 |
| Dev gate, P2 dev only (notebook 09, P1 off) | 0.370 h | session | 1.0 |
| CPU runtime | — | — | 0.08 per hour |

Correction to the first version: the 1.405 h row was notebook 09 with P2 **off** (P1 dev only), not P1 + P2 dev.

## Tranches

### Tranche 1 — detection seeds and trimmed CP7 baselines: estimate 16.0, **cap 17.6 CU, raised to 21.1 on 9 Dec (TruFor P3/P3b)**

| Session | Content | CU |
|---|---|---|
| T1-a | Detection model seeds 123 and 2026 (v1 configuration, 40k + 40k SD v1.4 subset), trained in one session: 2 × 1.547 h ≈ 3.1 h (each measured hour already includes setup, so this over-counts by about one setup) | 8.5 |
| T1-a | Detection P1 block for seeds 123 and 2026 on the frozen 20,000-image subset, raw + harmonized (2 × 20.7 min) | 1.9 |
| T1-b | **NPR and AIDE**: P1 raw uses their published GenImage SD v1.4 numbers (spec rule: same protocol, not re-run); their released SD v1.4 weights (NPR `NPR_GenImage_sdv4.pth`, AIDE `sd14_train.pth`, both confirmed in their folders) run only on P1 harmonized and P4, labelled "released SD v1.4 weights, not retrained" (8 Dec 2026; was "zero-shot"), ≈ 0.32 h each, after the adapter fidelity check below | 1.8 |
| | Session setup | 0.7 |
| T1-c | TruFor, labelled "released weights, zero-shot", on P2, P3 and P3b: ≈ 1.5 × our 35.3 min for the same blocks ≈ 0.88 h (TruFor not yet measured) | 2.4 |
| | Session setup (own session: TruFor's dependencies are kept apart from the detection environment; −0.7 if they install together with T1-b) | 0.7 |
| | **Tranche 1 total** | **16.0** |

- T1-b basis: the earlier 0.45 h per detector covered ≈ 35k image passes (P1 raw 20k + the 10k harmonized
  generated + P4 5k). Harmonized alone still needs the 10k real images, so 20k + P4 5k = 25k → 0.45 × 25/35 ≈
  0.32 h; 2 × 0.32 × 2.74 = 1.75 → 1.8 CU (estimate; no baseline measured yet).
- Stage 1 alone (T1-a: the missing seeds' training + their detection P1 blocks + one setup): 8.5 + 1.9 + 0.7 =
  **11.1 CU**. It runs in notebook 23, one L4 session capped at 11.4 CU. (8 Dec 2026: the P1 block was listed
  under T1-b by mistake; it is part of T1-a, as Dhanush set.)
- **Not run, published numbers only** (labelled "published, not re-run" in every table): CNNSpot and DIRE
  (full GenImage protocol); NPR and AIDE on P1 raw (published, not re-run, full GenImage protocol); UnivFD and FatFormer, whose only public weights are ProGAN-trained, so a re-run
  would not use our training data.
- **NFA-ViT is not run on P3:** its released weights are trained on BR-Gen, which is our P3 test set, and the
  download is Baidu-only.
- P3b, P4 and P5 stay seed 42 for our models (decided 18 Nov).

### Tranche 2 — Phase F, semantic-only: estimate 10.3, **cap 11.4 CU**

- Semantic-only unified variant, seed 42, full schedule (training session 8.4, setup included), then the
  P1 + P2 + P3 test blocks in the same session (1.9). One session, no extra setup: **10.3 CU**.
- If the test blocks have to run in a second session: + 0.7 (still inside the cap).
- **Tranche 2 start balance re-based; GPU-session cap raised (Dhanush, 17 Dec 2026; no notebook 26 result exists).** The run order changed: notebooks 27 and 28 ran before notebook 26, and their spend (77.93 → 71.65) would have been counted against Tranche 2 (cap left 11.4 − 6.28 = 5.12 CU, below the 8.4 CU training estimate). Tranche 2 is therefore counted from **71.65**; its cap is unchanged at **11.4 CU**. The GPU-session total cap (notebooks 27 + 28 + 26) is raised from 17.3 to **17.6 CU**, declared before notebook 26 runs, so that notebook 26's 0.3 CU reserve fits (spent before notebook 26: 77.77 → 71.65 = 6.12 CU). No rule, gate, metric or decision rule changes.

### Tranche 3 — Phase F, trace-only (optional; separate approval): estimate 10.3, **cap 11.4 CU**

**Not run (Dhanush, 16 Dec 2026, budget; decided before any ablation 2 result; ANALYSIS_PLAN amendment of 16 Dec 2026).**

- Same as Tranche 2 for the trace-only variant.

### Post-hoc runs approved 23 Dec 2026 (Dhanush): caps by balance from 62.33 CU

| Run | What | Cap |
|---|---|---|
| R1 | NPR and AIDE on raw P1 (20,000 images; notebook 24c) | 2.5 |
| T3 | Ablation 2's trace-only arm (Tranche 3 design; notebook 26b) | 11.4 |
| R2 | DeepLab v3+ trained on our DiffSeg30k split, scored on P2 and P3 (notebook 30) | 15.0 |
| C4 rebuild | Claims-Edit from COCO train2017, after R2 (ANALYSIS_PLAN amendment of 23 Dec 2026, C4 rebuild); raised from 3.5 for the P7 metrics (24 Dec 2026, Dhanush) | 4.5 |
| TruFor memory | TruFor's peak GPU memory for the efficiency table (notebook 31; Dhanush, 24 Dec 2026). The first run (cap 0.2) stopped in setup: 0.12 by balance. The rerun's cap is 0.5 | 0.62 |
| Multi-region check | P6 multi-region coverage, CPU only (notebook 32; post hoc, descriptive; Dhanush, 24 Dec 2026) | 0.1 |
| **Total** | | **34.12** |

Defined in the ANALYSIS_PLAN amendment of 23 Dec 2026, written before any code or run.
- Tranche 3 was marked "not run" on 16 Dec 2026. It is now approved: the same run as Tranche 2 for the trace-only variant, with P2 on the 1,948 images.
- Actual CU, read by balance, goes into the ledger.

### Totals

| | Estimate | Cap (+10%) |
|---|---|---|
| Tranche 1 | 16.0 | 17.6, raised to 21.1 on 9 Dec (TruFor P3/P3b) |
| Tranche 2 | 10.3 | 11.4 |
| **Tranches 1 + 2** | **26.3** | **29.0** (with the original 17.6) |
| Tranche 3 (optional) | 10.3 | 11.4 |
| **All three** | **36.6** | **40.4** (with the original 17.6) |

Order: Tranche 1, then 2, then 3 only on its own written approval.

## CPU-only work before any tranche (≈ 0.1 CU each at 0.08 CU/h; no GPU)

1. **Notebook 21 (statistics), on the Phase C main-run files:** bootstrap 95% intervals (10,000 resamples),
   seed mean ± sd, McNemar model vs probe with Holm, ECE with reliability bins and threshold sensitivity
   (diagnostics). Exists; Dhanush runs it.
2. **Notebook 20 (tables, figures, `RESULTS.md`):** exists; Dhanush runs it after notebook 21.
3. **A small `reporting/` PR first** (outside `src/`, `configs/` and notebook 17, so not part of the batched
   GPU PR), then notebooks 21 and 20 are rerun:
   - the labelled P3b post-freeze rerun added to the input registry (today the reporting code does not read it);
   - **risk-coverage curves** (selective accuracy vs coverage, ranked by the model's confidence) from the
     per-image P1 CSVs, labelled as a diagnostic, added by a dated amendment to `ANALYSIS_PLAN.md` §4;
   - **figure CSVs:** each figure also writes the exact rows it plots, beside its PNG and PDF.

## Baseline weights check (4 Dec 2026, 0 CU)

Read from each repository's README and licence. The weight links were not reachable from the sandbox (Google
Drive and grip.unina.it are blocked by its proxy), so a CPU Colab cell downloaded them and recorded name, size
and SHA-256 per file in Drive `Paper 1/runs/baselines/weights_record.json` (run 4 Dec 21:40 UTC; errors none;
0.0061 h, 0.0005 CU by rate).

| Baseline | Code | Released weights | Training data of the weights | Licence | Use here |
|---|---|---|---|---|---|
| NPR | github.com/chuangchuangtan/NPR-DeepfakeDetection | Google Drive folder | GenImage SD v1.4 (seed 70) | no licence file in the repo | published numbers for P1 raw; run on P1 harmonized and P4, released SD v1.4 weights, not retrained (T1-b) |
| AIDE | github.com/shilinyan99/AIDE | Google Drive folder: `GenImage_train.pth`, `progan_train.pth`, `sd14_train.pth` | ProGAN and GenImage | MIT | published numbers for P1 raw; run on P1 harmonized and P4, released SD v1.4 weights, not retrained (T1-b); SD v1.4 checkpoint `sd14_train.pth` confirmed (7 Dec) |
| UnivFD | github.com/Yuheng-Li/UniversalFakeDetect | `fc_weights.pth` in the repo (on CLIP ViT-L/14) | ProGAN | MIT | published numbers only |
| FatFormer | github.com/Michel-liu/FatFormer | Baidu, OneDrive, Google Drive | ProGAN (2- or 4-class) | Apache 2.0 | published numbers only |
| TruFor | github.com/grip-unina/TruFor | zip from grip.unina.it | its own training sets (zero-shot here) | non-commercial | run on P2, P3, P3b (T1-c) |
| NFA-ViT | github.com/clpbc/BR-Gen (`model_zoo/nfa_vit`) | Baidu only | BR-Gen (= our P3) | academic only | not run |

NPR's README reports, for its GenImage SD v1.4 model, a mean accuracy of 90.1 and AP 96.9 over 7 generators
(ADM, BigGAN, GLIDE, Midjourney, SD v1.5, VQDM, Wukong); those are its own numbers, not a re-run.

### Weights confirmed (4 Dec, Colab; from `weights_record.json`)

| Baseline | File | Bytes | SHA-256 |
|---|---|---|---|
| NPR | `NPR_GenImage_sdv4.pth` | 5,842,385 | `9bc961e7d643581aa0ea879cbd322dcc2e543877568a43d2f6cdb92906379015` |
| NPR | `opt.txt` | 2,695 | `f23d97cdc4149144f191b95af6d9952fc1baec7c1add3fcd026d851eba844d27` |
| NPR | `log.log` | 2,758 | `559fe56f087397519b16446d86758fdaea2e3a50fdcd513d562f2da4730c5231` |
| NPR | `train/events.out.tfevents.1718438652.node79v2` | 1,115 | `b45a6f8b69d98456bf808f495233d7acb4454b86396cc579c2887a057cc96524` |
| NPR | `val/events.out.tfevents.1718438652.node79v2` | 128 | `47f4d579f7798317879b6ab2654cd06f3c1b140c3e3e4d38c18a880f85078469` |
| TruFor | `TruFor_weights.zip` (member `weights/trufor.pth.tar`) | 260,878,690 | `953f1f7eda0dd2c5ece322ae9c185ba1079c1265aa5fdf319ef5a20604d206d8` |
| UnivFD | `fc_weights.pth` | 4,083 | `477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847` |
| AIDE | `sd14_train.pth` (via a Drive copy; gdown was quota-blocked) | 3,592,077,976 | `382a50d199541db79d4bb4f3b1647e69289dff3e88eb2d6907081f6f12f91989` |

### T1-b / T1-c: how the baselines are run (Dhanush, 8 and 9 Dec 2026; notebooks 24 and 24b)

- **Upstream code**, cloned in the Colab runtime at a pinned commit (`src/eviground/baselines/upstream.py`),
  never committed here or copied to Drive; the commit is checked with `git rev-parse` before use:

  | Baseline | Repository | Commit | Licence at that commit |
  |---|---|---|---|
  | NPR | chuangchuangtan/NPR-DeepfakeDetection | `781ced3f7ca2cdc69ec9dd4ef27e8d0b3c07752a` | none stated (no licence file); run, never redistributed; the paper is cited |
  | AIDE | shilinyan99/AIDE | `6725b710d5c437ab2f59792908ce0377dfc907de` | MIT (`LICENSE`, © 2024 Shilin Yan) |
  | TruFor | grip-unina/TruFor | `ae54475df6f41a491d7615100feb19263dec13f7` | GRIP-UNINA: non-profit and informational use only, notices kept, authors cited (`LICENSE.txt`); CMX part MIT |

- **Weights** are used only when size and SHA-256 equal the "Weights confirmed" table above; a mismatch stops
  the notebook. AIDE is built with `resnet_path=None, convnext_path=None` (no download) and loaded strictly
  from `sd14_train.pth`; NPR and TruFor are loaded strictly too.
- **Preprocessing: each model's own whole-image test protocol** (this replaces "on the tiled path"):
  - NPR: its README's GenImage test at `781ced3`: translate-and-duplicate to 224 (in place of resize), center
    crop 224, ImageNet normalisation; P(generated) = sigmoid of the logit.
  - AIDE: its `TestDataset`: the DCT patch module on the whole image, then `Resize([256, 256])` (tensor,
    `antialias=False` as in the pinned torchvision 0.12) and ImageNet normalisation on the 4 patches and the
    image; P(generated) = softmax index 1.
  - TruFor: its `test.py`: the whole image at full resolution, batch 1, `/ 256.0`, cuDNN as `trufor_ph3.yaml`
    sets it; map = softmax(pred)[1], image score = sigmoid(det); it has no "generated" class.
  - All three run in float32 (the upstream test code uses no autocast).
- **Adapter fidelity check (notebook 24, before any scoring; a check, not a result).** NPR and AIDE each
  score a fixed 1,000-image sample of the frozen P1 subset (raw; seed 42; stratified by generator × label,
  largest-remainder allocation; the uid list and its SHA-256 are in the file). Per generator, accuracy is the
  mean of the real and generated accuracies, as the papers average it. The mean over the generators shared
  with the reference is compared with the reference mean; **if they differ by more than 5 points the notebook
  stops before scoring**. Files: `fidelity_npr.json`, `fidelity_aide.json`; never in a result table. On a
  failed check only clear adapter bugs are fixed, every attempt is logged in `TESTING.md`, and nothing is tuned
  toward the reference (the sample is test data). References, same checkpoint setting only (trained on GenImage
  SD v1.4, tested on GenImage; never ProGAN-trained results):
  - **AIDE:** Yan et al., "A Sanity Check for AI-generated Image Detection", ICLR 2025 (arXiv 2406.19435v3),
    **Table 4, p. 8**, row AIDE, accuracy (%): Midjourney 79.38, SD v1.4 99.74, SD v1.5 99.76, ADM 78.54,
    GLIDE 91.82, Wukong 98.65, VQDM 80.26, BigGAN 66.89 (mean 86.88). The reference mean is recomputed over
    the generators in the sample; the P1 subset holds all 8, so it is 86.88.
  - **NPR:** the paper (CVPR 2024, arXiv 2312.10461v2) has ProGAN-trained results only. The reference is the
    **authors' README at commit `781ced3`** — a README, not a paper — section GenImage, "Train with sdv4 as the
    training set, using a random seed of 70", Acc.: ADM 87.8, BigGAN 80.7, GLIDE 93.2, Midjourney 91.7, VQDM
    88.7, Wukong 94.0. Its row `sdv5` is not explained there and is excluded, and it has no SD v1.4 row
    (Dhanush, 9 Dec 2026): **6 generators, mean 89.35**, compared with our mean on the same 6.
- **Caps:** notebook 24 2.6 CU (T1-b 1.8 + the fidelity pass 0.1, 2 × 1,000 images + setup 0.7; raised
  from 2.5 by Dhanush, 9 Dec 2026, after Codex noted the estimates sum to 2.6 on #112), notebook 24b 3.1 CU (T1-c 2.4 + 0.7); both also check the 11.4 CU session cap and the 17.6 CU
  tranche cap from the 99.14 start balance.
- **Notebook 24b rerun of P3 and P3b (Dhanush, 9 Dec 2026, option 2).** Run 3 (main `6c3c40c`, L4) scored P2
  (2,434 images; the result stands, labelled "released weights, zero-shot"); P3 and P3b stopped on CUDA
  out-of-memory, because TruFor runs the whole image at full resolution (its `test.py` never resizes).
  Resizing would destroy TruFor's noise traces, so it is not used. Instead:
  - **Caps:** notebook 24b 3.5 CU; Tranche 1 21.1 CU. P2 is not rerun: its block file is kept and its
    SHA-256 recorded. P3 runs first, then P3b; each starts only if its estimate (P3 0.8, P3b 2.3) fits.
  - **Pixel limit, fixed before scoring:** once per GPU, a binary search over blank square images finds the
    largest side a forward pass survives; the limit is 0.9 × that side² pixels (W × H, every aspect ratio).
    It is saved to `trufor_pixel_limit.json` (GPU, sides tried, side, limit) and reused; a later session on
    another GPU stops.
  - **Size pre-filter:** image dimensions are read from the file header before loading; images above the
    limit are skipped and each is listed with its size.
  - **Runtime OOM:** an image that still runs out of memory is logged as "skipped (OOM)" with its size,
    separately from the size skips; the CUDA cache is emptied and scoring continues.
  - **Resume and time limit:** each finished image is appended to a per-image log
    (`t1c_<set>_trufor_images.jsonl`, header = provenance + pixel limit; a mismatch stops). A block stops
    cleanly before the session cap (reserve 0.15 CU) and resumes from the log in the next session.
  - **Reporting:** "n scored / N" for each set. Our model (unified, seed 42) is scored on the same subset
    from our saved per-image files, next to our full-set numbers (`t1c_trufor_paired.json`): accuracy, F1
    and pooled IoU are paired; AUC is ours on the full set and TruFor's on its subset, labelled "not paired",
    with no comparison drawn. P3b pixel rows are reported only if the counts recovered from our CSV
    reproduce every per-image IoU and the full-set pooled IoU exactly (to `rescore.TOLERANCE`, float rounding only); otherwise PENDING, never estimated.
- **Not in these notebooks:** any table or RESULTS row. The baseline rows are added after the runs, in a
  reporting PR built against the real block files.

## Deferred, not scheduled: EviGround v2

Its pre-registration stays in `ANALYSIS_PLAN.md` (amendment of 4 Dec 2026), marked deferred. It is not part of
this plan and has no cap. If it is proposed later, the estimate is **21.1 CU**: CPU preparation 0.8; unified v2
training 8.4; detection v2 training 4.2; validation diagnosis 1.8; detection P1 dev 3.85; P2 dev in one
session for v2 **and** the v1 recompute on the 229 AI-base images, 2 × 1.0 = 2.0 (the v1 recompute was missing
from the first version). All rows are whole sessions, so setup is included. Storage then: the full SD v1.4
training set is about 93 GB against 114.8 GB free on Drive.

## Code needed (the batched PR; built only after a tranche cap is approved, merged before its first run)

- Tranche 1: baseline wrappers for NPR, AIDE and TruFor (tests on tiny fakes); new notebooks (detection
  seeds; baselines) with dry runs in CI. The wrappers use each model's own whole-image test protocol, not
  the tiled path (Dhanush, 8 Dec 2026; see "T1-b / T1-c: how the baselines are run").
- Tranche 2 / 3: semantic-only and trace-only switches in the model (the default forward bit-identical and
  tested); the two ablation configs; the Phase F notebook with a dry run.
- Notebook 17 stays as it is if possible.
