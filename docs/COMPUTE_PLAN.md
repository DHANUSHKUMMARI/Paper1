# Compute plan after Phase C — proposal, 4 Dec 2026 (revised after Dhanush's review; pending approval)

**Status:** proposal only. The balance is 1.17 CU and no cap beyond it is in force. **No GPU run starts until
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

### Tranche 1 — detection seeds and trimmed CP7 baselines: estimate 16.7, **cap 18.4 CU**

| Session | Content | CU |
|---|---|---|
| T1-a | Detection model seeds 123 and 2026 (v1 configuration, 40k + 40k SD v1.4 subset), trained in one session: 2 × 1.547 h ≈ 3.1 h (each measured hour already includes setup, so this over-counts by about one setup) | 8.5 |
| T1-b | Detection P1 block for seeds 123 and 2026 on the frozen 20,000-image subset, raw + harmonized (2 × 20.7 min) | 1.9 |
| | **NPR and AIDE** with their released GenImage SD v1.4 weights (AIDE only if its checkpoint folder holds an SD v1.4 model; otherwise NPR alone, −1.25 CU), on P1 raw + harmonized and P4, ≈ 0.45 h each | 2.5 |
| | Session setup | 0.7 |
| T1-c | TruFor, zero-shot, on P2, P3 and P3b: ≈ 1.5 × our 35.3 min for the same blocks ≈ 0.88 h (TruFor not yet measured) | 2.4 |
| | Session setup (own session: TruFor's dependencies are kept apart from the detection environment; −0.7 if they install together with T1-b) | 0.7 |
| | **Tranche 1 total** | **16.7** |

- Stage 1 alone (missing seeds: T1-a + the detection P1 block + one setup): 8.5 + 1.9 + 0.7 = **11.1 CU**.
- **Not run, published numbers only** (labelled "published, not re-run" in every table): CNNSpot and DIRE
  (full GenImage protocol); UnivFD and FatFormer, whose only public weights are ProGAN-trained, so a re-run
  would not use our training data.
- **NFA-ViT is not run on P3:** its released weights are trained on BR-Gen, which is our P3 test set, and the
  download is Baidu-only.
- P3b, P4 and P5 stay seed 42 for our models (decided 18 Nov).

### Tranche 2 — Phase F, semantic-only: estimate 10.3, **cap 11.4 CU**

- Semantic-only unified variant, seed 42, full schedule (training session 8.4, setup included), then the
  P1 + P2 + P3 test blocks in the same session (1.9). One session, no extra setup: **10.3 CU**.
- If the test blocks have to run in a second session: + 0.7 (still inside the cap).

### Tranche 3 — Phase F, trace-only (optional; separate approval): estimate 10.3, **cap 11.4 CU**

- Same as Tranche 2 for the trace-only variant.

### Totals

| | Estimate | Cap (+10%) |
|---|---|---|
| Tranche 1 | 16.7 | 18.4 |
| Tranche 2 | 10.3 | 11.4 |
| **Tranches 1 + 2** | **27.0** | **29.8** |
| Tranche 3 (optional) | 10.3 | 11.4 |
| **All three** | **37.3** | **41.2** |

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
Drive and grip.unina.it are blocked by its proxy), so they are **not yet confirmed**: a CPU Colab cell downloads
them and records name, size and SHA-256 per file in `runs/baselines/weights_record.json` (PENDING).

| Baseline | Code | Released weights | Training data of the weights | Licence | Use here |
|---|---|---|---|---|---|
| NPR | github.com/chuangchuangtan/NPR-DeepfakeDetection | Google Drive folder | GenImage SD v1.4 (seed 70) | no licence file in the repo | run on P1 + P4 (T1-b) |
| AIDE | github.com/shilinyan99/AIDE | Google Drive folder (contents to be listed) | ProGAN and GenImage | MIT | run on P1 + P4 if an SD v1.4 checkpoint is present (T1-b) |
| UnivFD | github.com/Yuheng-Li/UniversalFakeDetect | `fc_weights.pth` in the repo (on CLIP ViT-L/14) | ProGAN | MIT | published numbers only |
| FatFormer | github.com/Michel-liu/FatFormer | Baidu, OneDrive, Google Drive | ProGAN (2- or 4-class) | Apache 2.0 | published numbers only |
| TruFor | github.com/grip-unina/TruFor | zip from grip.unina.it | its own training sets (zero-shot here) | non-commercial | run on P2, P3, P3b (T1-c) |
| NFA-ViT | github.com/clpbc/BR-Gen (`model_zoo/nfa_vit`) | Baidu only | BR-Gen (= our P3) | academic only | not run |

NPR's README reports, for its GenImage SD v1.4 model, a mean accuracy of 90.1 and AP 96.9 over 7 generators
(ADM, BigGAN, GLIDE, Midjourney, SD v1.5, VQDM, Wukong); those are its own numbers, not a re-run.

## Deferred, not scheduled: EviGround v2

Its pre-registration stays in `ANALYSIS_PLAN.md` (amendment of 4 Dec 2026), marked deferred. It is not part of
this plan and has no cap. If it is proposed later, the estimate is **21.1 CU**: CPU preparation 0.8; unified v2
training 8.4; detection v2 training 4.2; validation diagnosis 1.8; detection P1 dev 3.85; P2 dev in one
session for v2 **and** the v1 recompute on the 229 AI-base images, 2 × 1.0 = 2.0 (the v1 recompute was missing
from the first version). All rows are whole sessions, so setup is included. Storage then: the full SD v1.4
training set is about 93 GB against 114.8 GB free on Drive.

## Code needed (the batched PR; built only after a tranche cap is approved, merged before its first run)

- Tranche 1: baseline wrappers for NPR, AIDE and TruFor on the tiled path (tests on tiny fakes); new
  notebooks (detection seeds; baselines) with dry runs in CI.
- Tranche 2 / 3: semantic-only and trace-only switches in the model (the default forward bit-identical and
  tested); the two ablation configs; the Phase F notebook with a dry run.
- Notebook 17 stays as it is if possible.
