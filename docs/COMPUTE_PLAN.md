# Compute plan after Phase C — proposal, 4 Dec 2026 (pending Dhanush's approval)

**Status:** proposal only. The balance is 1.17 CU and no cap beyond it is in force, so **no GPU run starts**
until Dhanush approves a cap and buys CU. Estimates below are not measurements; every run is then entered
in `EXPERIMENT_LOG.md` by balance.

**Rules:**
- Rate: **2.74 CU/h** on the L4, measured by balance (Phase C session 1: 8.76 CU over 3.1971 h). The
  notebooks' 2.2 CU/h is not used for planning. The P3b rerun measured 2.69 CU/h; notebook 13's balance gave
  about 2.2, so 2.74 is the conservative choice.
- L4 bf16 only. **No A100** until the research lead approves the route and a 17b-style parity step passes
  with the same rules.
- All changes to `src/`, `configs/` or notebook 17 go in **one batched PR**, merged before the first run.
- Each stage runs under its own `CU_CAP` (the existing between-block check stops cleanly before a block
  would pass it).

## Measured basis (wall hours × 2.74)

| Work | Measured wall (source) | CU |
|---|---|---|
| Unified training, one seed, own session | 3.056 h (notebook 11) | 8.4 |
| Unified training, per seed, two seeds in one session | 2.88 h (notebook 13, 5.768 h) | 7.9 |
| Detection training, one seed | 1.547 h (notebook 06) | 4.2 |
| Unified P1 + P2 + P3 test blocks, one seed, incl. staging | 41.1 min (notebook 17, seed 42) | 1.9 |
| Detection P1 block (raw + harmonized, with probes) | 20.7 min (notebook 17) | 0.95 |
| Validation localization diagnosis | 0.652 h (notebook 08) | 1.8 |
| Dev gate, P1 dev + P2 dev / P2 dev only | 1.405 h / 0.370 h (notebook 09) | 3.85 / 1.0 |
| CPU runtime | — | 0.08 per hour |

Setup per GPU session (install, staging, model load): about 0.25 h, so about 0.7 CU.

## Estimates

| Stage | Content | CU |
|---|---|---|
| **1. Missing seeds** | Detection-protocol model seeds 123 and 2026 (v1 configuration, 40k + 40k SD v1.4 subset), trained in one session (≈ 2.9 h, 7.9 CU), then P1 on the frozen 20,000-image subset, raw and harmonized (2 × 20.7 min + setup, 2.6 CU). P3b, P4 and P5 stay seed 42 (decided 18 Nov). | **10.5** |
| **2. CP7 baselines, same splits** | Published GenImage SD v1.4 numbers first (0 CU). Released weights run only after their code and weights are checked: detection UnivFD, NPR, FatFormer, AIDE on the P1 subset (raw + harmonized) and P4 (≈ 0.45 h each, 5.0 CU); CNNSpot and DIRE from published numbers only. Localization TruFor and NFA-ViT, zero-shot, on P2, P3 and P3b (≈ 1.5 × our 33 min, 4.7 CU). Two sessions' setup 1.4 CU. No baseline has been run yet: range 8–13. | **11.1** |
| **3. Phase F** | Spec ablation 2, also the "same training data" localization baselines: semantic-only and trace-only unified variants, seed 42, full schedule. Each: training 8.4 + P1/P2/P3 test blocks 1.9. Semantic-only alone: 10.3. No-L_att (ablation 3) would add 10.3; it is not in this proposal. | **20.6** |
| **4. EviGround v2, seed 42** | Pre-registered in `ANALYSIS_PLAN.md` (amendment of 4 Dec 2026). CPU preparation (full SD v1.4 download, near-duplicate check against every test set, harmonize and pack): ≈ 10 h, 0.8. Unified v2 training 8.4; detection v2 training 4.2. Dev-only evaluation: validation diagnosis 1.8, P1 dev + P2 dev 3.85. Seeds 123 and 2026 of v2 (≈ 25) only if its stop condition passes and a separate cap is approved. | **19.1** |
| Contingency, 10% | | **6.1** |
| **Proposed cap** | | **67.4** |

**Order:** 1 → 2 → 4 → 3. Stages 1 and 2 complete the headline (v1) tables; v2 comes before Phase F so its stop
condition is known early. If less than 67.4 CU is bought, stages are dropped from the end of that order.

**Storage:** the full SD v1.4 training set is about 93 GB (the 80,000-image subset was 22.9 GB), against
114.8 GB free on Drive. It is downloaded to the Colab local disk (120.8 GB), packed to Drive, and the raw files
are not kept on Drive.

**Code needed (the batched PR, after the cap is approved):**
- semantic-only and trace-only switches in the model (default path unchanged and tested);
- baseline wrappers on the tiled path;
- a full SD v1.4 registry entry;
- four experiment configs (v2 unified, v2 detection, two ablations);
- new notebooks with dry runs in CI. Notebook 17 stays as it is if possible.
