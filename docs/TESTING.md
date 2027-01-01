# Testing log

Commands and results for every milestone, newest first. The local checks (lint, tests, notebook dry
runs) run on CPU with synthetic data: no GPU, no Kaggle or Hugging Face access, no real images.
Entries titled as a notebook "run" record real Colab sessions (GPU or CPU runtime) instead; their numbers
are read from the result files the notebooks write to Drive.

## PR CC: Stage 3b, notebook 46b's own stop raised from 0.1 to 0.3 CU (1 Jan 2027)

- **Notebook 46 run (L4, commit ff82788):** RADAR and Mesorch both done on all 1,500 partial fakes. RADAR 760.8 s, Mesorch 191.8 s; 0.44 h of L4, 1.21 CU by rate; balance 22.73 to 22.01. The amended check passed on the runtime (mean inside 3.67e-7, above the mean outside, 4.31e-8). All weight hashes matched, and the authors' versions were installed.
- **Notebook 46b first run (CPU, commit ff82788):** stopped at its own stop of 0.1 CU by balance after 50.8 min. RADAR's comparisons finished; Mesorch's did not start. The 14 min estimate was assumed, not measured.
- **Change:** `OWN_CAP` 0.3 and `EST_CU` 0.20, from the measured time. An earlier run's result and compute record are renamed (`..._before_<time>.json`, with `_1`, `_2` if the name is taken) by the new `session.keep_earlier`, never overwritten; the names are recorded in the ledger entry and in the new result (`earlier_files_kept`). Graphify review: the names were first only printed, and a same-second name could have replaced an earlier kept file; both fixed, with `test_keep_earlier_never_overwrites_a_kept_file`. No analysis change.
- **Checks:** `pytest -q tests/test_notebook_generators.py tests/test_stage3b.py tests/test_session.py`; `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 46a, 46 and 46b in order; `ruff check`.

## PR CB: Stage 3b, RADAR scored with its failed check disclosed, notebooks 46 and 46b (1 Jan 2027; Dhanush changed the rule after notebook 46c's FAIL; amendment written before any OpenSDID image is scored; post hoc)

- **Notebook 46c run (CPU, commit `53c6e00`):** gate FAIL again on RADAR's polarity only, with numbers identical to 46a (mean 3.7e-7 inside the box against 4.3e-8 outside; largest score 1.1e-6; the official script's map on the example equals ours, largest difference 0.0). Installed torch 2.8.0, torchvision 0.23.0 and transformers 4.57.1. Mesorch loads and fidelity passed (5 of 5, largest difference 0.0). 39.6 min, 0.053 CU by rate; balance 22.76 before and 22.73 after. Read from `stage3b_gate_authors_versions.json` and `compute_stage3b_gate_authors_versions.json` on Drive.
- **Checked here:** the example's XMP names Adobe Photoshop Web (2025.9.1.0), 19 May 2025; RADAR's paper (arXiv 2506.05466, Section 4.1) lists its 10 training inpainters, none of them Photoshop.
- **Library:** `stage3b.amended_gate` (only the RADAR polarity problem may be set aside, and only with the mean inside above the mean outside), `stage3b.direction_ok`, `stage3b.seen_uids`, `stage3b.RADAR_DISCLOSURE`; `stage3b_outcomes.verdict/paired/per_editor(..., lead_allowed=False)` never claims a lead; `stage3b_outcomes.without`; `system()` counts `images_no_pixel_at_0.5`.
- **Notebook 46:** installs and checks the authors' versions first (notebook 46c's cell 1b), reads 46c's gate under the amended rule, keeps and hashes 46a's FAIL file, checks RADAR's direction on the example once more on the GPU before scoring, records the 5 seen images and the disclosure. Estimate 3.93 CU by balance; Mesorch guard corrected to 0.83 (its downloads are done before RADAR).
- **Notebook 46b:** no lead over RADAR; every comparison also without the 5 seen images; images with no pixel at 0.5; the disclosure label on RADAR's results. Estimate 0.03.
- **Tests:** `pytest -q tests/test_stage3b.py`: passed (two new tests: the amended gate on 46c's numbers, a flipped map, another problem and a missing polarity; no lead over RADAR, empty images, `without`).
- **Dry run:** `EVIGROUND_DRY_RUN=1 pytest -q --nbmake notebooks/46a_stage3b_gate.ipynb notebooks/46_stage3b_scoring.ipynb notebooks/46b_stage3b_outcomes.ipynb`: passed. The dry world has 2 partial fakes, both among the seen images, so the "without the seen images" comparison is exercised there only as the empty case; `without` and the no-lead verdict are covered by the unit tests.


## PR CA: Stage 3b, one rerun of the gate under the RADAR authors' package versions, notebook 46c (1 Jan 2027; plan of that day, post hoc, written after notebook 46a's FAIL and before any OpenSDID image was scored)

- **Notebook 46a run (CPU, commit `6b4fdf1`):** gate FAIL on RADAR's polarity only (mean 3.7e-7 inside the box against 4.3e-8 outside; share at 0.5 is 0 on both sides). Loads, hashes and both fidelity checks passed (largest difference 0.0). 41.8 min, 0.056 CU by rate. Read from `stage3b_gate.json` on Drive.
- **Checked here (CPU):** the box covers the motorcycle in RADAR's example; Depth-Anything-V2-Base at the pinned revision gives identical last-layer features on the example under transformers 4.57.1 and 5.24.1 (largest difference 0.0).
- **Files:** `tools/notebooks/make_nb46c.py` and `notebooks/46c_stage3b_rerun.ipynb`: notebook 46a's cells, with torch 2.8.0, torchvision 0.23.0 and transformers 4.57.1 installed and checked first, the gate in `stage3b_gate_authors_versions.json`, and the map's largest score and the official script's map on the example recorded as information. The generator stops if any of 46a's cells it changes no longer contains the text it replaces.
- **Dry run:** `EVIGROUND_DRY_RUN=1 pytest -q --nbmake notebooks/46c_stage3b_rerun.ipynb`: passed (its own temporary world, so the 46a, 46, 46b run is untouched); also in CI.
- **Tests:** `pytest -q tests/test_notebook_generators.py` (byte identity of the new notebook): passed.


## PR BZ: Stage 3b, RADAR and Mesorch on the OpenSDID partial fakes, notebooks 46a, 46 and 46b (31 Dec 2026; plan of that day, post hoc, written before any run)

- **New:**
  - `src/eviground/baselines/stage3b.py`: the pins (commits, revisions, byte counts, Drive ids); downloads and SHA-256 records fixed on first sight; `pinned()`, which forces `weights_only=True` on every `torch.load` (the official scripts' own calls and DINOv2's file too) and points DINOv2 and Depth-Anything at their pinned local copies; RADAR's and Mesorch's predictors and official paths; the fidelity, polarity and upper-bound rules; per-image counts at 0.5 with histograms inside and outside the true mask;
  - `reporting/stage3b_outcomes.py`: pooled and per-image MCC and IoU, ours minus each system with paired cluster-bootstrap intervals, the plan's reading, per editor;
  - `src/eviground/baselines/fake3b.py`: tiny fake RADAR and Mesorch repositories and weights (the RADAR script mirrors the official `infer()`) and the dry-run world;
  - `tools/notebooks/make_nb46a.py`, `make_nb46.py`, `make_nb46b.py` and their notebooks: 46a (CPU) gate; 46 (L4) scoring; 46b (CPU) outcomes. Cap 4.5 CU by balance for the three, 0.4 spare.
- **Changed after the review of 1 Jan 2027 (code only, not a test):** notebooks 46a, 46 and 46b release the runtime even if the compute record or the Drive flush fails; 46a records any failed checkpoint load in the gate instead of stopping; 46 keeps each system's point summary if another one fails.
- **Tests:** `tests/test_stage3b.py` (10).
  - The official RADAR path equals ours to 1e-5 and writes no heat map; high scores mark the bright block of the fake example.
  - A pickled type outside the safe list is refused inside `pinned()`, even by the script's own load.
  - A Mesorch checkpoint with a missing weight stops the build.
  - The fidelity rule: a largest difference of 5e-4 passes (not within 1e-5), 2e-3 fails; one 0.5-label flip in 10,000 pixels passes, two fail; maps of different shapes fail.
  - On exact maps the counts have no error and the upper bound is labelled; on a map that is right but below 0.5, the upper bound finds a threshold under 0.5 while the result at 0.5 stays 0.
  - A changed or missing file is caught against the recorded hashes (and in notebook 46a's dry run, a changed weight file).
  - The Mesorch official steps (written out separately from IMDL-BenCo's dataset code) equal our map at 512 × 512 to 1e-5.
  - `pinned()` restores `torch.load` and `torch.hub.load` when the Depth-Anything import fails, and can be nested.
  - An editor the other system never scored is reported as such; the other editors are still compared.
  - The outcomes' readings cover all four cases.
- **Dry runs:** `EVIGROUND_DRY_RUN=1 pytest -q --nbmake notebooks/46a_stage3b_gate.ipynb notebooks/46_stage3b_scoring.ipynb notebooks/46b_stage3b_outcomes.ipynb`: 3 passed (in order; CI step added).
- **Not run:** nothing on a GPU. The real weights, Depth-Anything and the IMDL-BenCo wheel are downloaded only in notebook 46a on Colab; this sandbox cannot reach drive.google.com.


## PR BY: balance check for notebooks 45a, 45 and 45b and every new notebook (31 Dec 2026; Dhanush)

- **New:** `session.check_balance(sessions, typed, override)`. If a saved session exists and the typed balance is not below that session's start, the notebook stops before it spends anything. A written `BALANCE_OVERRIDE` (the display lags, or units were bought) lets it run, and the reason is saved in the ledger.
- **Changed:** 45a, 45 and 45b call it right after reading the ledger. 45b now also appends its own ledger entry. Every new notebook with a session ledger uses the same check.
- **Under an override the spend is counted by rate (Dhanush, 31 Dec 2026):** `session.run_spent` sums each earlier session's own estimate (rate × wall time × 1.48, written into its ledger entry at its finish by `session.close_entry`). A session that never finished counts its whole allowance (`stop_at`, saved at its start). The larger of this total and the balance difference is the run's spend, so the stop still works when the display lags or units were bought. A ledger entry with neither field stops the notebook.
- **Why:** notebook 45's second session was started with session 1's balance, so it counted its spend as 0.
- **Tests:** `tests/test_fp32_detection.py` (+2): a repeated or higher balance stops; a blank override does not count; a written override passes and is returned. Under an override with a lagging display or bought units, the rate count (4.95) holds the stop; an entry with neither field stops; `close_entry` writes the estimate into the saved ledger. The three dry runs pass.


## PR BX: notebooks 45a, 45 and 45b run, the full-fp32 detection run on P1 (31 Dec 2026)

- **Run:** 45a (CPU), 45 (L4, two sessions) and 45b (CPU) on main `ba5a735`, none a dry run. Results read from Drive: gate `ef8c74785c48…`, analysis `583fe1ed4b2b…`, compute records of each notebook.
- **Checked here:**
  - every hash in the result files against the gate and the plan;
  - the mean of the eight per-generator accuracies equals each mean accuracy;
  - the bf16, NPR and AIDE values equal the stored blocks.
- **Not checked here:** the intervals. The per-image CSVs are above the Drive connector's 10 MB limit.
- Docs only: the result in `ANALYSIS_PLAN.md`, ledger rows in `EXPERIMENT_LOG.md`.


## PR BW: the full-fp32 detection run, notebooks 45a, 45 and 45b (31 Dec 2026; plan amendment of that day, written before the run)

- **New:**
  - `src/eviground/eval/fp32det.py`: the confirmation list (ranks 33 to 157 per generator × label, SHA-256 `b311f0d34cb2…`), the TF32 check, the estimate from measured times, the CSV records, the confirmation summary (notebook 43's rule) and the check against notebook 39's fp32 record;
  - `reporting/fp32_detection.py`: the four systems aligned on the same images, one set of stratified bootstrap draws for every system and difference, the lead rule and the side-by-side table;
  - `tools/notebooks/make_nb45a.py`, `make_nb45.py`, `make_nb45b.py` and their notebooks: 45a and 45b on a CPU runtime, 45 on an L4 (cap 5.5 CU by balance for the three, 0.4 to spare).
- **Tests:** `tests/test_fp32_detection.py` (11).
  - The draws are those of `stats.resample_indices`.
  - The paired mean-accuracy, generated-recall and per-generator intervals equal `stats.paired_bootstrap_diff` to 1e-12.
  - The rule's five cases are covered; misaligned images or labels are refused.
  - The confirmation list has 125 images per cell and none of the 512.
  - The estimate is the plan's (4.98 by balance for the main pass).
  - The TF32 flags must be PyTorch's defaults.
  - Every hash notebook 45a checks is cited in the plan; 45a and 45b have no GPU metadata; 45 is L4.
- **Dry run** (one CI step, in order), on a fake world with tiny models:
  - 45a's gate passes; a changed CSV is caught;
  - 45's guard passes; the main pass stops after one part at a simulated deadline, the next run reuses that part and finishes; the confirmation's guards pass;
  - 45b recomputes everything from the saved files.
- No fp32 detection score has been computed on P1.

## PR BV: notebook 44 run, A1 on OpenSDID (31 Dec 2026)

- **Run:** notebook 44 on a CPU runtime (main `c011895`), not a dry run; result `opensdid_a1_seed42.json` (`e64756f59292…`), read from Drive.
- **Checked here:** the result's hashes against the per-image rows (`634ea0423b56…`) and evidence records (`e8fef2f98aa0…`) downloaded from Drive. The primary counts (319 of 1,230 and 183 of 1,008) and the difference (−0.0778) were recomputed from the per-image rows with separate code; a separate clustered bootstrap gives [−0.100, −0.055] against the notebook's [−0.101, −0.055].
- Docs only: the result in `ANALYSIS_PLAN.md`, a ledger row in `EXPERIMENT_LOG.md`.

## PR BU: notebook 44, A1 on OpenSDID on a CPU runtime (31 Dec 2026; plan amendment of that day, items 1-10)

- **New:**
  - `reporting/opensdid_a1.py`: the three report systems from `report_scores` rows, the template-verdict check, the `hr_gt_counts` sample check, the decision rule, the two verdict passes and the per-image rows;
  - `tools/notebooks/make_nb44.py` and `notebooks/44_opensdid_a1_reports.ipynb` (CPU; cap 0.3 CU by balance, estimate 0.1).
- **Changed:** `report_scores` takes an optional cluster argument (every A1 interval is clustered by photo) and an optional list of masked parts. With neither given, its outputs are unchanged: its own tests pass as before, and with one image per cluster the clustered interval is the image interval, to the bit.
- **Tests:** `tests/test_opensdid_a1.py` (9). The slot counts must equal `hr_gt_counts`, and a wrong share stops the check. Templates take the record's verdict when a final report is missing or differs. The decision needs the whole CI below 0. Both reasons for a changed verdict are covered. The per-image rows recompute the scores. Every hash notebook 44 checks is cited in the plan, and the notebook has no GPU metadata.
- **Dry run** (CI step added), on fake inputs:
  - every check passes, the sample check covers all six images and one changed verdict between the passes is found;
  - a changed reports file stops the input gate.
- No A1 score has been computed on OpenSDID.

## PR BT: notebooks 42a and 42 run, all 2,500 OpenSDID reports (31 Dec 2026)

- **Docs only:** the result section in ANALYSIS_PLAN, two EXPERIMENT_LOG rows.
- **Checked on CPU from the Drive copies:**
  - notebook 42a's gate file matches the committed list, the tar and notebook 41's result hash;
  - it records 2,432 saved reports and 68 to write (all partial reals from SDXL), with 204 bundle-file hashes;
  - notebook 42's result cites the same gate-file hash and fingerprint and covers 2,500 images;
  - its final verdicts sum to 1,500, 500 and 500 by class;
  - the region-truth hash agrees in both files.
- The reports file itself (11.6 MB) is above the Drive connector's download limit, so its hash is taken from the notebook's result, not recomputed here.

## PR BS: notebook 42 split, gate on a CPU runtime (42a) and reports on a T4 (31 Dec 2026)

- **Why:** notebook 42's restart stopped during its input gate, which needs no GPU and took over 70 minutes on the T4 (51 in the first session). Dhanush approved moving it to a CPU runtime (ANALYSIS_PLAN, 31 Dec).
- **`make_nb42a.py` (new), CPU runtime:**
  - the gate and region truth, with the code unchanged from notebook 42;
  - it writes `opensdid_reports_gate_seed42.json`, holding the verified inputs, the fingerprint, the classes, plus the evidence records and bundle-file hashes of the images still to report;
  - a saved report with another fingerprint stops it;
  - it refuses a GPU runtime and stops itself at 0.4 CU by balance.
- **`make_nb42.py`, T4:**
  - checks the gate file (notebook 41's result hash, list, tar, the recomputed fingerprint, the bundle files and records of the images still to report, the region-truth hash, the saved reports), then writes only the missing reports;
  - `EST_CU` 0.8;
  - each cell prints the minutes since the runtime started;
  - its dry run builds the inputs and runs notebook 42a's gate code before reading the gate file.
- **Checks:** both dry runs pass. Notebook 42a's dry run counts 2 saved reports and 4 to write. It catches a saved report with another fingerprint. Notebook 42's dry run writes the 6 reports and catches a report with another fingerprint. CI runs both dry runs. Full `pytest -q` and ruff pass.

## PR BR: notebook 42 restart under the 8.0 OpenSDID cap (31 Dec 2026)

- **Why:** the first session stopped at its cap with 2,432 of 2,500 reports written. A restart repeats about 56 minutes of setup and model load. Under 7.0 it would stop after about 39 minutes. Dhanush raised the cap to 8.0 (ANALYSIS_PLAN, 31 Dec).
- **Change (`make_nb42.py`):** `D_CAP` 8.0; `EST_CU` 1.9 by balance for the restart, from the first session's measured times; the header explains the restart. Inputs, the gate, the model, the prompts and the report-code fingerprint are unchanged, so the saved reports are kept and skipped.
- **Checks:** with the balance at 27.87 the notebook's stop is 8.0 − 5.38 − 0.4 = 2.22 and the 1.9 estimate fits. The dry run passes. Full `pytest -q` and ruff pass.

## PR BQ: the notebook 41 restart result (31 Dec 2026)

- **Docs only.** ANALYSIS_PLAN (31 Dec, restart result), EXPERIMENT_LOG row and `paper/v4/SELF_CHECK.md` regenerated.
- **Checked on CPU from the Drive files:**
  - the first session's result and compute record are kept as `*.session1.json` with the cited hashes;
  - the recomputed outcomes are identical to the first session's;
  - the DeepLab comparison and its per-generator table were recomputed from `opensdid_deeplab.jsonl` with `reporting.opensdid_outcomes.primary` and `reporting.locref`. They match the notebook exactly.
- **Checks:** full `pytest -q` passes.

## PR BJ: notebook 42, OpenSDID language-model reports and region truth (Stage 3d part 2; batch 1, 30 Dec 2026)

- **Approved:** Dhanush, 30 Dec 2026 (batch 1). The scoring result of notebook 41 was approved on 31 Dec; notebook 42 runs after notebook 41's restart (PR BP).
- **Cap:** it shares OpenSDID's 7.0 CU by balance (Dhanush: 3.5, then 4.6, then 7.0 on 31 Dec) with notebooks 40 and 41, and stops with 0.4 to spare. Notebook 43's 0.34 is excluded, and balance use is estimated as rate × 1.48, as in notebook 41.
- **Estimate:** 1.2 CU, from the Stage 3 cost table.
- **Gate:** notebook 41's result must show its bf16 scores and all bundles done.
- **Input gate:** notebook 41's result scored the committed frozen list and the same `opensdid` tar. Every staged image and mask matches the list (`stage3d.check_staged`). There are 3 bundle files per image, and each bundle's regions are reproduced from its image (`claimflow.region_mismatches`, as notebook 34).
- **Reports:** Qwen2.5-7B AWQ with verifier v1 on all frozen images, exactly as notebooks 18 and 34 (temperature 0, batch 128). The resume fingerprint covers the bundles, the model and the report code.
- **Region truth:** `stage3d.true_regions`, numbers only. For each partial fake it records:
  - each box's share inside the > 127 mask (`verifier.box_inside_fraction`);
  - the 8-connected components with at least 0.1% of the pixels, plus the count of smaller ones;
  - each box's share inside each component (notebook 37's rule).
  It stops if a box's component shares do not add up to its mask share.
- **Left to the CPU analysis:** both templates and all scores (HR-GT, region error at the 10% rule, image and region recall, the paired template − language-model difference).
- **Checks:**
  - `tests/test_stage3d.py` (4 tests; `true_regions` is checked against hand counts);
  - the generator byte check;
  - the dry run (mock LLM, fake tar, list and bundles), which is added to CI and checks that a report from another input stops a resume.
## PR BP: notebook 41 restart under the 7.0 cap, keeping the first session's files (31 Dec 2026)

- **Why:** the first session (30 Dec) stopped at its cap during the bundles; DeepLab v3+ did not run. Dhanush approved the scoring result and raised the OpenSDID cap to 7.0 by balance (ANALYSIS_PLAN, 31 Dec).
- **Change (`make_nb41.py`):**
  - `D_CAP` 7.0; `EST_CU` 1.8 by balance for the restart (setup, the rest of the bundles, DeepLab). With the balance at 30.51, this session stops at 3.86.
  - **Nothing is overwritten:** before its first save, a restart copies the existing result and compute record to `*.session1.json` (then `session2`, …) and records their SHA-256 under `previous_sessions`.
  - **Seconds per step add up** over the sessions instead of restarting from 0.
  - Scores on Drive are skipped (`stage3d.ResumableLog`); bundles already written are skipped (unchanged).
- **Checks:** the dry run passes, and now also checks that a restart keeps the result and compute record under `session1` names, byte for byte. Full `pytest -q` and ruff pass.

## PR BO: the OpenSDID scoring result (notebook 41; recorded 31 Dec 2026)

- **Notebook 41 run** (L4, main `eddda2e`, 30 Dec): ours bf16, TruFor and ours full fp32 finished; the bundles stopped at the cap; DeepLab v3+ did not run. Result `opensdid_scoring_seed42.json` `07b60e7f…`; compute 2.73 by balance (33.24 → 30.51), 2.898 by rate.
- **Checks (CPU, Claude):**
  - the three per-image files match the SHA-256 values in the result;
  - every record is on the frozen list (`edd1f1e7…`), with the expected classes and counts;
  - the primary outcome, per-image MCC and verdict accuracy recomputed with `reporting.opensdid_outcomes` and with a separate MCC agree with the result (CIs to 4 decimals);
  - the required secondaries (IoU, mark every pixel, per generator with SD1.5 apart, ours gated) computed with `reporting.locref`.
- **Recorded in:** ANALYSIS_PLAN (31 Dec result section) and EXPERIMENT_LOG. Docs only; no code changes.

## PR BN: forensic views at a fixed bf16 precision, independent of the outer autocast (the fix after the cause test; 30 Dec 2026)

- **Why:** the cause test passed (ANALYSIS_PLAN, 30 Dec night). The bf16/fp32 gap comes from the precision of the views (SRM conv, block DCT), not the network. Both final models were trained and recorded with bf16 views.
- **Change:**
  - `ForensicViews(precision=...)`, default `"bf16"`: the views are always computed in their own bf16 autocast, whatever the caller set, and returned as float32.
  - `precision=None` keeps the old behaviour (the caller's autocast).
  - `eval_precision` still overrides, with `"inherit"` for the caller's autocast.
  - `model.view_precision` in `configs/base.yaml` (`bf16`) feeds `build_model`.
  - `configs/debug.yaml` sets `inherit`, so CPU fp32 tests and dry runs behave exactly as before.
  - `precision.CAUSE_SETTINGS` now names the view precision of settings 1 and 2 explicitly (`bf16`, `fp32`). These are exactly what those settings computed when notebook 43 ran.
- **What does not change:**
  - **The bf16 path is bit-identical.** The new `tests/test_views_precision.py` (8 tests) checks:
    - `inherit` equals a frozen copy of the old forward, with and without an outer bf16 autocast;
    - the default bf16, under an outer bf16 autocast, gives the same values, and the `trace` and `rgb` tensors the network reads are identical, dtype included;
    - without an outer autocast it reproduces the bf16 record exactly;
    - `fp32` under an outer bf16 autocast equals plain fp32;
    - unknown values are refused;
    - **the whole debug model** under a bf16 autocast gives identical outputs with fixed bf16 views and with inherited views.
  - **Checkpoints:** the views have no stored state, so checkpoints load unchanged.
- **What changes:** an fp32 or fp16 run now gets bf16 views, the views the models were trained with. The cause test predicts this removes most of the gap: setting 4 against bf16 was +0.0020 (unified) and −0.0059 (detection).
- **Not checked yet: views on L4, T4 and CPU.** CPU bf16 against GPU bf16 needs GPU time, which needs a cap. The CPU tests here show only that the code paths are identical.
- **Plan reference:** `configs/base.yaml` gets a new blob hash. The OpenSDID plan fixed `beedb8920c3a`; scoring in bf16 on an L4 gives bit-identical views either way, as the tests show.
- **Checks:** full `pytest -q` and ruff pass, including `test_pre_pr3_training_step` (the debug config keeps `inherit`).

## PR BH: notebook 41, OpenSDID scoring (Stage 3d) after the cause test: bf16 primary, full-fp32 sensitivity (30 Dec 2026, night)

- **Plan:** the Stage 2 plan (#230) and the 30 Dec night amendment (#241), both written before any scoring.
- **Cap:** 4.6 CU by balance for OpenSDID (raised from 3.5 by Dhanush after the estimate), stopping with 0.4 to spare.
  - **What counts:** notebook 40's 0.01 counts; notebook 43's 0.34 is excluded (`EXCLUDED_CU`).
  - **Formula:** `SPENT = 33.59 − balance now − 0.34` and `STOP_AT = 4.6 − SPENT − 0.4`. Balance use is estimated as rate × 1.48.
- **Gate:** notebook 39's result (`054aa2e0…`) has `stop: true` **and** notebook 43's result (`353954a7…`) says PASS. Both files are checked by SHA-256 and neither is edited. The gate also checks the committed frozen list, the tar, every image and mask, and the checkpoint.
- **View check on the GPU** (`stage3d.view_check`): on 4 frozen images, fixed bf16 views must equal views inherited under bf16 autocast, bit for bit, or the run stops. The largest CPU-to-GPU view difference is recorded.
- **Order:**
  1. ours bf16: network bf16, views `eval_precision="bf16"`;
  2. TruFor;
  3. ours **full fp32**: network fp32, views `eval_precision="fp32"` set explicitly;
  4. bundles (bf16);
  5. DeepLab v3+ only if 0.3 CU is left.
- **Saving:**
  - each system writes per-image JSON lines to Drive every 64 images through `stage3d.ResumableLog`, whose header holds the frozen list, the system and both precisions;
  - a restart resumes, and a file from another list is refused;
  - bundles already written are skipped (`evidence._stem` names);
  - a DeepLab error is recorded as "failed: …";
  - the stop or an error ends the scoring, but the result, the compute record and the release always run.
- **Removed:** the TruFor step for the 5 BR-Gen images, which notebook 43 did.
- **Outcomes** (`reporting.opensdid_outcomes`, 2 tests), for bf16 and for fp32:
  - pooled MCC, ours − TruFor, with a paired bootstrap CI clustered by photo ("confirmed" only if the lower bound is above 0);
  - per-image MCC (an undefined value counts as 0);
  - verdict accuracy by class;
  - ours − DeepLab in bf16 when DeepLab ran.
  The reports are not re-run in fp32.
- **Checks:**
  - `tests/test_stage3d.py`, 4 tests including the resumable log and the view check;
  - the dry run, which asserts both precisions on every record and in the result, all 2,500 records per pass, the outcomes, the bundles and a clean resume.
## PR BM: the precision cause test result (notebook 43; 30 Dec 2026, night)

- **Recorded in:** ANALYSIS_PLAN (30 Dec night, result) and the compute log. No code change.
- **Checked here from the result file** (`353954a7…`):
  - reproduction passed;
  - the four-setting table for both models;
  - `cause_verdict` PASS (key setting − bf16: +0.0020 unified, −0.0059 detection);
  - `cause_reading`: "the views explain the drop" for both models;
  - TruFor on the 5 images: done, downscaled by 0.9793, per-image metrics only (the counts were not saved).
- **Compute:** 0.34 CU by balance against 0.646 by rate. The balance factor of 1.48 overstated this run.

## PR BL: the OpenSDID frozen list (notebook 40's output, committed before any scoring; 30 Dec 2026)

- **File:** `docs/frozen/opensdid_frozen_list.json`, byte-identical to Drive `runs/opensdid/opensdid_frozen_list.json` (SHA-256 `a8cb0e94a93c067d6105e3fae99cd7b18a376d04f34c5694be036ac9bb79c7dd`).
- **What it holds:** keys, SHA-256 of the image and mask bytes, pHash, sizes, format and edited shares. **No pixels.** The `session` block has only the generic Colab paths, and no personal data.
- **Run:** notebook 40 on main `b6a01b0`, CPU, 0.15 h: 0.01 CU by balance (33.59 → 33.58) and 0.012 CU by rate.
- **Checked here:**
  - `list_sha256` recomputes to `edd1f1e709c7…`;
  - 2,500 items: 300 partial fakes, 100 entire fakes and 100 partial reals per generator (flux, sd15, sd2, sd3, sdxl);
  - 500 distinct source photos among the partial reals;
  - the closest selected image is at pHash distance 8 from the training index (the rule excludes ≤ 6);
  - edited shares 1.0% to 98.4%;
  - tar `8e96c5c920ea…` with 2,500 images and 1,500 masks.
- **Exclusions:** 3 partial fakes and 1 partial real as near duplicates of a training image.
- **A3, pixel change outside the mask:** no generator regenerated the background. The median outside-changed share is 0.006 to 0.020, far below the 0.5 rule.
  - **Limitation:** only 231 of 1,500 pairs are aligned (flux 21, sd15 13, sd2 53, sd3 88, sdxl 56), so the claim holds only for those pairs, and the paper gives the count.
  - **Cause** (`tools/opensdid_a3_diagnosis.py`, CPU, reading the committed list and the pinned dataset): all 1,269 unaligned fakes have no partial real with the same photo id under any generator. None is unaligned because of a size difference.
  - **The dataset's partial reals are mostly not the fakes' sources:** only 4,094 of 25,000 partial-fake ids have a same-id real. The Stage 2 plan's description is corrected (ANALYSIS_PLAN, 30 Dec night).
  - **Masks:** all 1,500 sampled masks have their image's size.
- **A4, file format:** every class is JPEG. Median quality is 85 to 88 in every class, and no class differs from the partial reals by 5 or more, so there is no "possibly affected by file format" label.
- **A5, source photos:** the 1,500 partial fakes come from 1,500 different photos, with none repeated across generators.
- **Scoring:** none. OpenSDID waits for the cause-test review (ANALYSIS_PLAN, 30 Dec 2026 evening).
## PR BK: notebook 43, the precision cause test and TruFor on the 5 skipped BR-Gen images (30 Dec 2026, evening)

- **Plan:** ANALYSIS_PLAN, 30 Dec 2026 (evening), merged before this runs. One L4 session with a combined cap of 1.5 CU by balance (raised from 1.2 by Dhanush). It stops at 1.1: the cap minus the 0.4 spare, estimated as rate × 1.48, notebook 39's measured balance/rate ratio.
- **`ForensicViews.eval_precision`** is an evaluation-only switch.
  - `None` (the default, the only value training uses) keeps the old code path.
  - `"bf16"`, `"fp16"` or `"fp32"` computes the views in their own autocast and returns float32 tensors.
  - `tests/test_views_precision.py` (5 tests) checks four things:
    - the default is bit-identical to a frozen copy of the old forward, with and without an outer bf16 autocast;
    - `"bf16"` without an outer autocast reproduces the bf16 views exactly;
    - `"fp32"` under an outer bf16 autocast equals plain fp32;
    - an unknown value is refused.
- **`precision`:**
  - `CAUSE_SETTINGS`: the four (network autocast, view precision) pairs;
  - `repro_uids` and `reproduces`: same verdict, class probabilities within 0.01, and every image that differs is kept with both probability sets;
  - `cause_summary`: mean P1 accuracy, generated recall, changed verdicts and agreement with the bf16 record, per generator too;
  - `cause_verdict`: the key setting within 0.01 of the bf16 record for both models;
  - `cause_reading`, fixed before the run and applied per model: "the views explain the drop" (setting 4 within 0.01 of bf16 and setting 3 within 0.01 of fp32), "partly explained" (one of the two) or "cause not established" (neither).
  - 3 new tests.
- **`testcache.stage_members`:** reads only the named members of a large tar on Drive, each checked against the manifest. The 5 BR-Gen images are read without copying the 6,000-image tar. 1 test.
- **`budget.downscaled`:** Lanczos to the pixel limit with even sides, the map resized back, `scale` recorded. 1 test.
- **Notebook 43:**
  - **gate:** the checkpoint SHA-256 (full values printed on a mismatch), notebook 39's result SHA-256 `054aa2e0…`, its 512-image list and the P1 tar;
  - **reproduction:** setting 1 (bf16) on all 512 images in list order, because the evaluator batches 32 tiles across images; setting 2 (fp32) on 8 images per model. On a failure it saves the differences, runs no new setting and still writes the compute record and releases the runtime;
  - **saving:** each model's finished settings are written to Drive at once, and the full cause-test result before TruFor starts;
  - **new settings:** 3 and 4 on all 512 images;
  - **TruFor:** only if 0.25 CU by balance is left, and only after the P3 tar's recorded SHA-256 is checked. Any error is recorded as "failed: <reason>" and never blocks the saving, the compute record or the release;
  - the result and compute records.
- **Dry run:** tiny models, a fake notebook 39 result scored in the dry world, fake TruFor and a 6-image P3 tar. It is added to CI.
- **Failure path, checked once by hand:** a copy of the notebook with reproduction forced to fail saves the differences, marks TruFor "not run" and reaches the release.

## PR BG: notebook 40, the OpenSDID freeze (Stage 2 plan with A3-A5; CPU, nothing scored; 30 Dec 2026)

- **Order:** runs only after PR #230 (the plan) is merged. Its frozen list is then committed before any OpenSDID image is scored. It counts against Stage 3d's cap (3.5 CU); CPU, estimate 0.05 CU.
- **Code:** `eviground/data/opensdid.py`:
  - **key parser:** bare SD1.5 keys are never used;
  - **seeded order** per generator and cell: SHA-256 of `"42:" + key`;
  - **`select`:** quotas 300 / 100 / 100. Exclusions, each counted: mask empty or full; exact or near duplicate of the training index (pHash ≤ 6); a partial real whose source photo is already used. It STOPs on a quota shortfall;
  - **`pixel_changes` (A3):** luminance, inside and outside the mask, and the outside share with |dY| > 8; a generator is "regenerated" when its median share is above 0.5;
  - **`formats` (A4):** a flag when format shares differ, or median JPEG quality differs by 5 or more;
  - **`photo_repeats` (A5)**, `list_sha256`;
  - **`ParquetStore`:** reads row groups by key.
- **Notebook 40** (generator `make_nb40.py`, CPU):
  - downloads the pinned revision `7e233eaf98fc` and reads the training hashes (`train_pool` rows of `manifest_cp1.csv.gz`);
  - writes the 2,500 frozen images and masks as a verified Drive tar (`runs/cache/tests/opensdid.tar`; each member checked against the list), so the L4 session stages them;
  - writes `runs/opensdid/opensdid_frozen_list.json`, with keys, hashes, cluster, edited share, nearest training distance and file facts, but no pixels.
- **Checks:** `tests/test_opensdid.py` (8 tests: parse, seeded quota and order independence, the three exclusions, one photo per partial real, quota shortfall, A3 inside against outside and misaligned pairs, the A4 flag, A5, the parquet round trip). The `EVIGROUND_DRY_RUN=1` nbmake run passes, and is added to CI.
## PR BI: notebook 39, the unified checkpoint SHA-256 corrected (30 Dec 2026)

- **What happened:** notebook 39 stopped at its input gate on the first run, as it should. The checkpoint was right; my constant was wrong. Its 13th character was `c`, while the recorded value is `d` (`48df4d47ee07d6c3…`).
- **Fix:** the constant now equals the value recorded in `runs/phase_c/block_det_p1.json` (`_provenance.checkpoints.unified_s42`) and in notebook 29's `figures_manifest.json` (chained to `v1.0-results`).
- **Also checked against `block_det_p1.json`:** the detection SHA-256 and the P1 tar SHA-256 match. Nothing was scored before the stop.

## PR BF: notebook 39, precision check (Stage 3P, batch 1; 30 Dec 2026)

- **Approved:** Dhanush, 30 Dec 2026 (batch 1): cap **1.0 CU**, run first. bfloat16 stays the main record.
- **Code:** `eviground/eval/precision.py`:
  - `p1_sample`: the seeded P1 subset, 32 real and 32 generated images per generator with the lowest SHA-256 of `"42:" + uid` (512 in all);
  - `score`: one record per image with the per-tile class probabilities and boxes, and pixel counts for an image with a mask;
  - `compare` and `verdict`: the stop rule, "more than 0.01" in P1 mean accuracy or pooled edited IoU, compared at 9 decimals.
- **Notebook 39** (generator `make_nb39.py`, L4):
  - checks both checkpoints against the main run's SHA-256 (`48df4d47ee07…`, `adb170e31f5f…`), the frozen `T4_parity` sample and the P1 tar (`b9d659ed5f4e…`);
  - reads the 600 parity images once from the shards on Drive (no shard staging) and stages the P1 tar;
  - scores unified/parity, unified/P1 and detection/P1, each in bf16 then fp32;
  - writes `precision_check_seed42.json` (comparisons, verdict, every record with per-tile scores) and the compute record;
  - stops itself before the cap.
- **Checks:** `tests/test_precision.py` (5 tests: seeded sample, pooled IoU, P1 accuracy, the stop rule and its boundary, image mismatch); the generator byte check; the `EVIGROUND_DRY_RUN=1` nbmake run passes (also added to CI). The dry world has no edited validation image, so the pooled-IoU path is covered by the unit tests.
## PR BE: Stage 1 follow-up (post hoc, 30 Dec 2026, afternoon)

- **Plan first:** ANALYSIS_PLAN follow-up amendment (6d488c2, 11:55 UTC), pushed before the two new computations. The GenImage tile table was read from its block before the amendment was written; it is a stored value.
- **Code:**
  - `tile_rate.from_block`: GenImage real images from notebook 17's stored `false_edited_real` table. Notebook 17 appends a copy of every raw real record as "harmonized", so the stored counts are halved; it STOPs on odd counts.
  - `tile_rate.PRESPECIFIED_BINS`: the bins of `locdiag.tile_bin`.
  - `review_stage1.region_source_cells`: ours against TruFor in the six region × source cells of the four unseen editors, pooled and per-image MCC, clustered paired CIs.
  - `review_stage1.scope`: "four unseen editors" or "all five editors".
- **Results (read-only Drive copies; 10,000 resamples, seed 42):**
  - **GenImage real images, final unified model** (`block_s42_p1.json`, SHA-256 `dfeafc75e715…`):
    - 1 tile: 2 / 118 (1.69%);
    - 2-4 tiles: 332 / 9,000 (3.69%);
    - 5-9 tiles: 58 / 492 (11.79%);
    - 10-16 tiles: 42 / 255 (16.47%);
    - 17+ tiles: 30 / 135 (22.22%);
    - all: 464 / 10,000 (4.64%).
    - The rate rises with tile count, as for the CP3 model (0.68% to 21.64%).
  - **SID-Set in the same bins:**
    - real images: 6 / 30 at 5-9 tiles, 566 / 1,969 at 10-16 and 1 / 1 at 17+;
    - synthetic images: all 2,000 at 16 tiles (866 called edited).
    - SID-Set therefore cannot test a trend.
  - **Region × source, four unseen editors**, as pooled MCC, ours − TruFor:
    - Background: COCO +0.488, ImageNet +0.411, Places +0.097;
    - Stuff: COCO +0.234, ImageNet +0.160, **Places −0.314 [−0.380, −0.250]** (ours 0.219, TruFor 0.533). This matches Dhanush's recalculation.
- **Record checks:**
  - The 5 images TruFor did not score are `n03666591_1674_stuff.png` from all five editors.
  - The P1 tar `p1_subset.tar` and its manifest have been unchanged on Drive since 24 Nov 2026, 20:12 UTC. Notebook 17 re-hashes the tar on staging (`testcache.stage`), and the L4 block records `b9d659ed5f4e…`. So the T4 run (1 Dec, 0.719) and the L4 run (3 Dec, 0.7825) scored the same 20,000 images. The T4 block itself was replaced on 3 Dec.
- **Tests:** 6 new tests across `tests/test_tile_rate.py` and `tests/test_review_stage1.py`, including empty cells and odd stored counts.
- **Not changed:** v1, earlier numbers and rules, the manuscript.

## PR BD: Stage 1 of the pre-submission review (post hoc, 30 Dec 2026)

- **Plan first:** the ANALYSIS_PLAN amendment of 30 Dec 2026 (216666f, 10:30 UTC; #227) was pushed before any item was computed in the repository. Two additions were also written before computing:
  - graded mutations (99a36b6), added after reading the mutation code: M1 is built to fall outside v1's tolerance;
  - the zero-value bucket (eef0987), from Codex on #227.
- **Code:**
  - `reporting/review_stage1.py` (items 1-5): every system on the 5,995 images TruFor scored; per-image mean IoU and MCC with source-clustered CIs and paired differences; a polarity-invariant score; our masks gated by our verdict; and drivers (pixel shares, leave-one-out, largest source left out). `run()` takes notebook 20's inputs as `locref.run` does.
  - `reporting/tile_rate.py` (item 6): SID-Set false-"edited" rate by tile count, with Wilson CIs and a plot. Run with `python -m reporting.tile_rate --runs "<Drive>/Paper 1/runs"`.
  - `reporting/number_strict.py` (item 7): the decimal-exact rule, the saved P6 claims re-scored, the size of the study's M1 mutants, and graded mutants q·(1 + r). Run with `python -m reporting.number_strict --runs ...`; its output holds claim texts and is not committed.
- **Local run on read-only Drive copies** (scratchpad driver, the same checks as PR BA):
  - the dev list hash passed, and the seed-42 P3 rows reproduce 0.3889379408203758;
  - the DeepLab and TruFor hashes and rebuilt values equal their blocks; the SIDA files reproduce their blocks;
  - 10,000 resamples, seed 42.
  - Matched TruFor values reproduce PR BA: ours − TruFor MCC +0.169 [+0.141, +0.198] on 5,995 images; Stuff IoU +0.023 [−0.015, +0.061].
  - Both CLIs give output identical to the driver's: the tile-rate JSON is identical, and the number check matches in every count.
- **Tests:** `tests/test_review_stage1.py` (6), `tests/test_tile_rate.py` (5) and `tests/test_number_strict.py` (16). They cover half-up rounding from the decimal form, the strict rule against v1, round-back skips, count claims, the complement counts, gating, leave-one-out and Wilson intervals.
- **Not changed:** v1 stays the main record; no manuscript text, earlier number, rule or verdict changes; no aggregation rule is chosen (per-tile scores were not saved).

## PR BC: report scores (post hoc, 29 Dec 2026)

- **Plan first:** the ANALYSIS_PLAN amendment of 29 Dec 2026 (b976c4d, 13:50 UTC) was pushed before any of its items was computed in the repository. Item 6 ("concentrates" claims) was added after seeing the reviewer's counts and is labelled so.
- **Code:** `reporting/report_scores.py` reduces each report to region-claim slots, scored as `verifier.hr_gt_counts` scores them. Thresholds, the whole-image box and recall all go through that one scoring path.
- **Entry point (Codex on #224):** `python -m reporting.report_scores --runs "<Drive>/Paper 1/runs"` loads every input from the Drive layout and writes `report_scores/report_scores_seed42.json` with the inputs' SHA-256. Item 2b is included once notebook 37's file exists. On the real files, its output is identical to the results reported to Dhanush.
- **Reproduction gate:** the local scoring reproduces the hashed CP6 HR-GT exactly, else it STOPs:
  - ours: 2,707 checkable / 470 wrong;
  - the fixed template, rebuilt from the records: 3,872 / 850.
- **Whole-image box:** scored on `area_fraction` from notebook 14's P6 index. Wherever a cited box covers the whole image, it equals notebook 36's box-inside share exactly (for example 0.7722 and 0.9059).
- **Region-level recall (item 2b):** needs the masks, so **notebook 37** (CPU, generator `make_nb37.py`, cap 0.3 CU) exports, per unflagged edited image:
  - the 8-connected components with at least 0.1% of the pixels;
  - each record box's share inside each component.
  - It STOPs unless the per-component shares add up to notebook 36's whole-mask share for every region.
  - **Run (Dhanush, 29 Dec 2026, CPU, commit 6ecf2ea, 0.019 CU):**
    - the gate passed: 2,372 regions checked, 0 mismatches;
    - 1,174 edited images, 2,367 true regions with at least 0.1% of the pixels; 23,820 smaller components were counted but not scored, 23,275 of them on BR-Gen.
  - **Region-level recall** (true regions found by a region claim with at least 10% of its box inside), image bootstrap 95% CIs:
    - ours 986 / 2,367 = 0.417 [0.388, 0.446] (BR-Gen 0.336, DiffSeg30k 0.478, SID-Set 0.465);
    - fixed template 0.550 [0.517, 0.584];
    - T-largest 0.425 [0.397, 0.452];
    - T-same-count 0.423 [0.394, 0.452].
- **"Concentrates" (item 6):** 824 claims, 320 at or below their area share, 54 with mass 0.00, on the reviewer's set by the amendment's definition. **Confirmed** by Dhanush's independent recomputation (29 Dec 2026): the reviewer's 807 / 309 / 48 wrongly excluded texts containing "no" or "not". Under eight other readings, 764-847 claims and about 39% at or below the area share.
- **Independent check:** Dhanush's independent recomputation confirms the PR 3 numbers (29 Dec 2026).
- **Additions (later amendment of 29 Dec 2026, 205f781, 14:15 UTC; added after seeing the reviewer's numbers):**
  - **T-largest:** the largest confident E region only;
  - **T-same-count:** a diagnostic, as many of the largest confident regions as our report has region claims, with 0 claims missing;
  - both at 0.10, 0.25 and 0.50, by source;
  - paired intervals by source of ours minus the template, T-largest, T-same-count and the whole-image box (3a).
- **Every reviewer value reproduced exactly:**
  - T-largest: 123/1,084, 394/2,558, recall 961/1,174, ours minus it +0.048 [+0.031, +0.065] in region error and +0.020 [+0.012, +0.027] in HR-GT;
  - T-same-count: 183/1,233, recall 881/1,174, ours minus it +0.013 [+0.004, +0.022].
- **Correction:** the first amendment's "874 edited images" is 1,174, corrected in a dated note.
- **Tests:** `tests/test_report_scores.py`, 13 tests, including one that runs the entry point on a small runs folder and three for the new templates. They check that the slot scoring equals `hr_gt_counts` on real boxes and masks, plus the whole-image reference and thresholds, the CIs, both recalls, the MLLM rows with flagged images dropped, the "concentrates" counts and the reproduction STOP.
- **Not committed:** results with claim texts. The numbers go to Dhanush. Not changed: v1, earlier numbers and the manuscript.

## PR BB: verifier v2 (post hoc, 29 Dec 2026)

- **Plan first:** the ANALYSIS_PLAN amendment of 29 Dec 2026 (4976d27, 12:46 UTC) was pushed before any v2 code ran on a report.
- **v1 unchanged:** `eviground/explain/verifier.py` has no diff, and all v1 results stay the main record.
- **v2** (`eviground/explain/verifier_v2.py`) adds five rules:
  - field-aware numbers, with numbers whose field is unclear counted rather than guessed;
  - box coordinates never match;
  - identifiers in the text must be cited;
  - a claim may not state another verdict;
  - the `limitations` text is checked.
- **Unit tests:** the review's three false claims pass v1 and fail v2.
- **Development and freeze:** the lexicon and the verdict patterns were refined on the 20% development split (300 images) only, and frozen in 01dfef4 (13:26 UTC) before the evaluation split was read.
- **Inputs:** notebook 36 (CPU, about 0.017 CU) exported the evidence records and the per-region mask shares, with no pixels.
  - It reproduced the hashed v1 HR-GT exactly: final 2,707 / 470 and no-verifier 2,735 / 482 on 1,474 images.
  - Its cell 1 cloned `main` (9002a3b); the export calls only v1 code, which is identical there.
- **Study** (`reporting/verifier_eval.py`), on the 80% evaluation split:
  - mutation test with catch rates for v1 and v2;
  - false rejections, with 30 shown to Dhanush;
  - filtering only (no rewrites);
  - HR-GT before and after filtering.
  - The study STOPs unless the shares reproduce the hashed v1 HR-GT.
  - The share-based HR-GT is tested equal to `verifier.hr_gt_counts` on random masks.
- **Checks:**
  - `pytest -q tests/test_verifier_v2.py tests/test_verifier_eval.py` (19 tests);
  - `EVIGROUND_DRY_RUN=1` nbmake of notebook 36 passed;
  - full pytest and ruff: see the PR.
- **Not committed:** raw reports, claim texts and the 30 shown rejections. The repository is public, so they go to Dhanush only.
- **Judgement of all 62 newly rejected claims** (Dhanush's table of 29 Dec 2026, then Claude's check against the evidence records):
  - Dhanush's reading: 26 rejection right, 26 citation missing only, 10 rejection wrong.
  - The 10 wrong rejections are confirmed:
    - 6 are correct quotes of the cited region's own box (nos. 18, 21, 25, 27 and two outside the 30, including "from (0, 346) to (1024, 1024)" = `bbox` [0, 346, 1024, 678]);
    - 2 are paired lists "frequency and noise anomalies (x, y)" whose values are both right;
    - 2 are verdict misreads (no. 17 and one with the same text, both fully generated images).
  - Claude disagrees on two claims, judged "rejection right" in the table: no. 14 ("attribution mass in regions E2 and E3 is 0"; both are 0.0) and "evidence mass is 0.0 in both edited regions" (both are 0.0). The values are true; only the citation is missing.
  - **Final (Dhanush, 29 Dec 2026): 24 right, 28 citation missing only, 10 wrong.**
- **Wording:** 62 / 4,304 = 1.4% [1.1, 1.8] are **newly rejected** claims, not "false rejections". The code key is now `newly_rejected`; the amendment's "False rejections" heading is kept as dated.
- **Catch rates by construction:** M1, M3a, M3b and M4 at 100% are checks by construction, not general accuracy. The mutants are made where v2's own parser finds a number, an identifier or a verdict statement.
- **Gaps of frozen v2:**
  - direction words (M5: 0%);
  - 21% of wrong-field numbers;
  - verdicts it does not parse (for example "The photo was not edited", or "suggesting it was real" about a region);
  - overlapping branch cues;
  - a non-assertion word elsewhere in the clause (Codex on #223).
  - v2 stays frozen; it is not tuned on the evaluation split, even for these known mistakes (Dhanush, 29 Dec 2026).
- **Notebook 36 input check (Codex on #223):** cell 4 now STOPs unless the flagged list and the CP6 summary have the SHA-256 notebook 29 recorded. The run that produced the inputs used matching files: `ablation5_per_image` ef1e0e25c4e90046…, `cp6_analysis` 39a0c76fc9e876f7….

## PR BA: localization references after the r14 review (post hoc, 29 Dec 2026)

- **Plan first:** the ANALYSIS_PLAN amendment of 29 Dec 2026 was committed and pushed (e795c73, 11:43 UTC; the gated-pairing clarification 41cb003, 11:45 UTC) before any of these values was computed in the repository.
- **What:**
  - `reporting/locref.py`: the mark-every-pixel reference, pooled MCC, the DiffSeg30k held-out-editor pixels and the BR-Gen splits (unseen, clean, region, source). It covers ours (three seeds), DeepLab v3+, TruFor and SIDA-7B (gated, paired with ours gated, and mask-always), with paired bootstrap CIs on IoU and MCC.
  - The table `locref` in notebook 20 (generator), with its caption.
  - The loaders reuse each table's own checks: dev list hash, our CSVs as the Phase C checks accepted them, the DeepLab / TruFor blocks and logs, and the R3 count files recomputing their blocks.
- **Local run on read-only Drive copies** (`scratchpad` driver, not committed; same `compute`):
  - every input check passed: the dev list hash; seed-42 P3 rows reproduce 0.3889379408203758 exactly; the DeepLab / TruFor CSV hashes equal their blocks'; the SIDA files reproduce their blocks (P2 exact, P3 within `r3.REBUILD_TOL`);
  - DeepLab and TruFor on P3 were read from their CSVs (their logs exceed the Drive connector's 10 MB limit), so their counts are rebuilt from rounded shares; notebook 20 reads the logs' exact counts.
  - All seven values checked against the merged review agree within 0.001 (largest difference 0.0005).
- **Checks:**
  - `pytest -q tests/test_locref.py` (11 tests); SonarCloud refactor checked: the old and new module give identical output on the real inputs (200 resamples, seed 42);
  - `make_nb20.py --check` identical;
  - `EVIGROUND_DRY_RUN=1` nbmake of notebook 20 passed;
  - full pytest and ruff: see the PR.
- **Not changed:** no manuscript text, no earlier number, rule or verdict.

## PR AZ: qualitative-examples figure in notebook 29 (28 Dec 2026)

- **What:** a new data figure, `qualitative_examples`, with one explanation-set (P6) image per row.
  - Rows: (a) a real image with a right verdict; (b) a fully generated image with a right verdict; (c) a locally edited image whose report has a region claim that HR-GT scores right; (d) a wrong verdict, restated by the report.
  - Each row shows the predicted mask with the record's E and A regions and the true-edit outline, next to the final report's claims marked against the ground truth.
  - No dataset image is drawn: masks and text only, as in the record example.
- **Selection** (`figselect.qualitative_pools`, `qualitative_examples`):
  - fixed before any draw;
  - unflagged P6 images, excluding the record example;
  - one seeded draw per pool (seed 42);
  - an empty pool gives "no eligible image in this run" and is never filled from another pool.
  - A real run STOPs if any pool is empty; the dry world has no fully generated image, so its row (b) is empty.
- **Drawing:** `msfigures.fig_qualitative`, `qualitative_claim_marks` and `qualitative_lines`. The region-claim rule is `verifier.hr_gt_counts`'s, claim by claim.
- **Notebook 29:** the new cell sits after the record example. The manifest's `chosen` gets `qualitative`, and the dry run expects 11 figures.
- **Docs:** `FIGURE_LICENCES.md` checklist item 3 rewritten and 3b added for the Word Figs. 1 and 2 (the Codex finding on #220).
- **Checks:**
  - `pytest -q tests/test_figures.py -k qualitative` passed;
  - `make_nb29.py --check` identical;
  - `EVIGROUND_DRY_RUN=1` nbmake of notebook 29 passed;
  - full pytest and ruff: see the PR.
- **To run:** Dhanush runs notebook 29 on a CPU runtime (no GPU).

## PR AY: per-image licence clearances for Figs. 1 and 2 of the Word manuscript (28 Dec 2026)

Docs only (`docs/FIGURE_LICENCES.md`); no code, no number, no figure file committed.

- **Decision (Dhanush, 28 Dec 2026):** keep the SID-Set tiger and portrait in Fig. 2, with a licence-cleared DiffSeg30k photo in place of the tampered bird; record the clearances.
- **Checks made before the change:**
  - Tiger `0be8f77f1614556e`: the id is in Open Images' `train-images-boxable-with-rotation.csv` (2018_04), License `https://creativecommons.org/licenses/by/2.0/`, author Alias 0591.
  - Portrait `full_synthetic_000239`: generated by the SID-Set authors; card CC BY 4.0 at revision `dc03ead`. The generator's terms were not checked (accepted by Dhanush).
  - SID-Set tampered images: `img_id` is SID-Set's own (`tampered_*`); no source photo can be identified, so none is cleared.
  - DiffSeg30k `00004207`: cleared in notebook 29 (21 Dec 2026); the card now reads CC BY 4.0 (revision `603c4d98c450`), Apache-2.0 on 17 Dec.
- **Lint unchanged:** the pixel table still reads `diffseg30k` yes, `brgen` no, `sidset` no (`figlint.cleared_datasets()`), so no notebook-29 figure may print SID-Set pixels.
- **Checks run:** `pytest -q tests -k "figlint or licence or figure"` passed; `repo_audit` ok.

## PR AX: manuscript v6 in the reference paper's format, with Word and LaTeX deliverables (27 Dec 2026)

**What changes** (presentation and CPU-only work; no GPU run, and no pre-registered number,
threshold or test changes)

- `paper/v6/eviground_v6.tex`: the reference paper's format (unnumbered headings referred to by
  name, superscript citations by first appearance, Nature-style references, "Here, ..." after
  equations, back matter as in the reference), the house rules (no comma before "and"; "-" as the
  only dash) and one bright, CVD-checked palette in the charts and diagrams.
- `tools/make_v6_assets.py`: self-contained `paper/v6/tables` and `paper/v6/figs` (numbers checked
  unchanged; labels plain; colours bright).
- `tools/make_v6_docx.py`: Word version from the LaTeX source and its `.aux` (numbered figures,
  tables and equations; superscript citations; native Word equations; TikZ and algorithms as
  300-dpi images; three-rule tables). Each table is parsed on its own, because pandoc's one-pass
  LaTeX reader dropped some tables.
- `reporting/plainnames.py`: the table note "post hoc (dated ANALYSIS\_PLAN amendments)" is now
  rewritten and the leftover check catches the escaped name; v5 table copies regenerated (3 notes).

| Check | Result |
| --- | --- |
| `ruff check src tests reporting tools` | All checks passed |
| `pytest -q tests/` | 1,343 passed, 0 failed |
| `tests/test_v6_manuscript.py` | 7 passed: assets current, citation order, house rules in text, tables, TikZ labels and references, reference format, self-contained figures and plain names, floats introduced and discussed, numbers sourced, sources, wording, captions |
| v6, 2019 `sn-jnl` class | 58 pages, 0 errors, 1 overfull box (0.74 pt) |
| LaTeX zip compiled as extracted | 58 pages, 0 errors |
| Word file | 29 tables, 22 figures, 2 algorithms, 17 numbered display equations and 496 inline equations as native Word math; rendered with LibreOffice and read |


## PR AW: manuscript v5, two self-contained copies with plain test-set names (27 Dec 2026)

**What changes** (presentation and CPU-only work; no GPU run, and no pre-registered number,
threshold or test changes)

- `paper/v5/`: copy 2 (journal guidelines) and copy 1 (reference-paper structure, generated by
  `tools/make_v5_reference_copy.py` from copy 2 and `reference_parts.tex`); no supplementary file;
  citations numbered by first appearance (`tools/sort_bibliography.py`); DOIs breakable (`xurl`).
- `reporting/plainnames.py` and `tools/make_v5_assets.py`: plain-name copies of 23 tables (the
  1,012 numbers of all 25 table bodies checked unchanged) and five relabelled figures printed from
  their SVGs with Chromium.
- `tools/make_v5_figures.py`: nine further chart types from table cells and per-image counts.
- Generated tables leave float placement to the manuscript (`[t]` removed; tables otherwise
  byte-identical).

| Check | Result |
| --- | --- |
| `ruff check src tests reporting tools` | All checks passed |
| `pytest -q tests/` | 1,336 passed, 0 failed |
| `tests/test_v5_manuscripts.py` (both copies) | 16 passed: assets and copy 1 current; no supplement and no internal names; every figure present with plain labels; citations by first appearance; every float cited before and discussed after; every number sourced; source comments resolve; wording, captions, structure |
| `tests/test_v5_figures.py` | 4 passed: every plotted value and interval bound is in its source table; violin pooled values equal the table |
| Copy 2, 2019 `sn-jnl` class | 55 pages, 0 errors, 1 overfull box (0.74 pt) |
| Copy 1, 2019 `sn-jnl` class | 58 pages, 0 errors, 1 overfull box (0.74 pt) |
| Both copies, stand-in article class | 0 errors, 0 overfull, 0 undefined references |
| Visual check | reference pages, literature table, every relabelled figure and the Results pages rendered and read |


## PR AV, revision: v4 after the manuscript review of 27 Dec 2026

**What changes** (presentation and CPU-only checks; no GPU run, and no pre-registered number,
threshold or test changes)
- `tools/review_checks.py` (new) works from saved per-image files, with every point value checked
  against its run record (the script stops on a mismatch). It produces:
  - P2 rescored under the DiffSeg30k label, plus a what-if;
  - P3 by source with cluster-bootstrap CIs and paired differences;
  - three-class shares from the committed confusion counts.
- `reporting/papertext.py` (new): reader-facing captions and header terms for the main-text
  tables (LaTeX only).
- `reporting/pubtables.py`:
  - probe labels;
  - DiffSeg30k published block in Table 7;
  - the error table reads the `r2_deeplab` record for its shared rows;
  - the share-rule p floor.
- `reporting/stats.share_p_holm_floor`; `reporting/msfigures.py` uses the same floor.
- `reporting/pubrender.py`: `\scriptsize`, 3 pt column gaps, two-line headers, narrower wrapped
  columns.
- `reporting/published.py`: DiffSeg30k Table 4 numbers.
- `paper/v4`:
  - the revised manuscript;
  - the new supplement;
  - `REVIEW_RESPONSE.md` and `REFERENCES_CHECK.md`.

**Checks**
- **Rebuild baseline:** `tools/make_results.py` from the 24 manifest inputs, matched by SHA-256,
  first reproduced the committed tables byte for byte (41 files); the presentation changes were
  made after that.
- **Tests:**
  - `pytest -q tests/test_manuscript_constants.py tests/test_pub.py tests/test_figures.py`;
  - new tests: no internal labels in the main text or its tables; the supplement order matches
    the S-numbers; three contributions; the share-rule floor.
- **Builds:**
  - stand-in class: 0 errors, 0 undefined references, 0 overfull boxes;
  - 2019 `sn-jnl` class (rstudio/rticles copy, in a build directory only): main text 0 errors,
    42 pages; supplement 0 errors, 13 pages.

## PR AV: manuscript v4 to the writing prompt, with a per-section self-check (27 Dec 2026)

**What changes** (presentation only; no number, threshold or test of the analysis plan changes)
- `paper/v4/eviground_manuscript_v4.tex`:
  - RQ1–RQ4 and C1–C4;
  - a design-comparison Table 1 from `docs/RESEARCH_SPEC.md` §11 and the literature notes;
  - Fig. 1 with frozen and trained modules, tensor shapes and the "no pixels" boundary;
  - Algorithm 1 (inference) and Algorithm 2 (verifier);
  - equations E1–E16;
  - metric definitions with their forensic meaning;
  - results by RQ, each ending with its answer;
  - limitations paired with fixes, and an ethics paragraph;
  - Statements and Declarations.
- `tools/make_v3_figures.py --health-*`: `t11_environment` from the two seed-42 session records.
- `tools/v4_selfcheck.py`: `paper/v4/SELF_CHECK.md` (numbers and their sources, citations and
  DOIs, `[MISSING]` and wording notes per section).

**Checks**
- `pytest -q tests/test_manuscript_constants.py`. New v4 tests:
  - every decimal of the abstract, Related Work and Setup-to-appendix text has a source;
  - source comments name existing code;
  - no banned wording, and no "state-of-the-art";
  - abstract ≤ 250 words with no citation; 4–6 keywords;
  - every RQ answered and every contribution present, with the section order of the prompt;
  - wording-note letters valid, and no `\MISSING` item left open;
  - unique captions, and every float referenced;
  - `SELF_CHECK.md` current.
- Stub build (article class): 0 errors, 0 undefined references, 0 overfull boxes, 50 pages.
  Fig. 1, Table 1, the record figure and the claim life cycle were inspected as rendered pages.

## PR AU: manuscript v3 in the reference-paper layout, with new figures from run records (27 Dec 2026)

**What changes** (presentation only; no number, threshold or test of the analysis plan changes)
- `paper/v3/eviground_manuscript_v3.tex`: v2 restructured into Introduction, Related Work with a
  gap table (Table 1: authors, model, data and modality, outcome, gap and the EviGround component
  that answers it), Methodology (Fig. 1 redrawn as a five-stage pipeline with schematic
  thumbnails, Fig. 2 forensic views, Fig. 3 evidence maps, Fig. 4 verifier logic, Fig. 5 execution
  flow, Algorithm 1 end to end with tensor shapes, metric and test equations), Setup, Results and
  Discussion, Conclusion and Future Work. v2 is unchanged.
- `tools/make_v3_figures.py`: training curves (seed-42 `metrics.csv` of both runs, read-only from
  Drive), grouped benchmark bars and efficiency bars (generated tables), per-class precision,
  recall and F1 (`t10_per_class`, from the committed confusion counts) and the three detection
  seeds (`t10b_seeds`, from `detection_seeds.csv`). Every value is written with its source and
  SHA-256.
- `tools/make_roc_pr.py`: ROC/PR, AUC-ROC, AP and EER on P1 (post hoc, descriptive). The per-image
  file is 11.5 MB, above the Drive connector's limit, so Dhanush ran it on a Colab CPU runtime
  (27 Dec 2026, code `e0af825`, inputs a186a6b8… and 85363a87…); `results/figures/roc_pr*` are
  that run's files, copied read-only from Drive.
- `tools/make_views_figure.py`: Fig. 2 from `ForensicViews` for a licence-cleared photo; output
  only to the git-ignored `paper/v3/figs/`, and the manuscript draws a schematic while it is absent.

**Checks**
- `pytest -q tests/test_manuscript_constants.py tests/test_v3_figures.py`: every decimal of the
  v3 abstract, Related Work and Setup-to-appendix text has a source at its printed precision;
  source comments name existing code; no text hides behind a comment; captions are unique; every
  figure, table and algorithm is referenced; no `\VERIFY` marker remains (training-index counts
  from `pack_shards.json`, environment from the two seed-42 session records; CPU and RAM stated as
  not recorded); ROC/AUC/AP/EER known-answer tests; bar values equal their table cells.
- Stub build (article class): 0 errors, 0 undefined references, 0 overfull boxes; every new
  figure and table inspected as a rendered page.

## PR AT: table captions name no internal table ids (26 Dec 2026)

**What changes** (captions only; no number changes)
- Four captions named builder ids that mean nothing in the manuscript; they now say what they
  point at:
  - "Table t2b" → "the forest plot";
  - "Table t2" → "the IoU table";
  - "Table t6d" → "the faithfulness (CP5) table";
  - "Table t5c" → "ablation 4".
- The Claims-Edit caption said "damage photos". The rebuild edits one object (a car, couch,
  chair, dining table or laptop) in COCO photos (ANALYSIS_PLAN, 23 Dec 2026), and the caption
  now says so.
- `results/` is rebuilt.

**How it was checked**
- `test_captions_name_no_internal_table_ids` flags all five on main and passes here.

## PR AS: v2 critique fixes, top three (26 Dec 2026)

**What changes** (text only; no number, table or run changes)
- The verifier is presented as a guarantee of form with a 0.3-point HR-GT effect, both in
  contribution 2 and in the abstract and conclusion. The record-only writer carries the accuracy.
  The Discussion cites the as-run template's 108 unchecked low-confidence claims (91 of 1,500
  reports) as the form errors a verifier prevents.
- Qwen2-VL-7B is labelled a general-purpose MLLM used zero-shot (abstract, Setup, Results), and
  the text says that no forensic MLLM's explanations were scored.
- "Grounded in the detector's evidence record" (contribution 2). The abstract adds CC: 11.3% of
  cited regions pass the counterfactual check. Results and Discussion add the CLIP patch probe's
  IoU of 0.139 (development split).
- The abstract has 245 words (the limit is 250).

**How it was checked**
- `tests/test_manuscript_constants.py`: 19 passed, including the number-source test (0.139 from
  `results/figures/localization_values.csv`, 11.3% as 0.113).
- Stub build: 0 errors, 0 undefined references, 0 overfull boxes, 37 pages.

## PR AR: manuscript v2, Introduction, Related Work and Method (26 Dec 2026)

**Update, same day: Setup, Results, Discussion, Conclusion and the abstract** (Dhanush's go-ahead
after the round-2 table review)
- Tables and figures are `\input` / `\includegraphics` from `results/` (`\restable`, `\resdir`);
  no number is retyped into a caption. Six secondary tables are in Appendix A; `placeins` keeps
  floats in their section.
- Wording follows docs/RESULTS.md notes b–m: the P2 lead over DeepLab v3+ as threshold-dependent;
  detection on par with the probe; region-claim gap n.s.; the verifier's −0.003 called small;
  SIDA-7B strong in-domain, failing across datasets; 662 GFLOPs the highest; P3 IoU to 4 decimals.
- New references (looked up 26 Dec 2026): Qwen2-VL (arXiv), McNemar (DOI), Holm (OpenAlex), Efron
  and Tibshirani (OpenAIRE), COCO (as in v1).
- `test_v2_results_numbers_have_a_source`: every decimal number of the abstract and the Setup to
  Appendix text is, at its printed precision, a value in `results/tables/*.md`,
  `results/figures/*_values.csv` or a dated record. It skips until #209's tables are on this branch;
  on a scratch merge of #209 and #210 it passes, and it fails on an injected 0.947.
- Stub build (article class): 0 errors, 0 undefined references, 0 overfull boxes.

**What changes**
- `paper/v2/eviground_manuscript_v2.tex`: written from scratch (Dhanush's go-ahead, 26 Dec 2026);
  Setup, Results and Discussion are `\PENDING` until the table review.
- **Wording:**
  - "parameter-efficient", never "lightweight";
  - "rule-based verifier at inference";
  - one model for three classes with localization and a pixel-free explainer stated as shared
    with SIDA and EviDet;
  - SIDA called "the closest prior system".
- **Method:**
  - checked against the code (`% source:` comments);
  - adds the final model's context crops (notebook 13, `data.context_crop_share = 0.3333`);
  - CC as `cc.py` implements it (predicted class, tile-mean tokens, random-set test).
- **References:** 60, in citation order. The 51 v1 entries and 10 new ones were looked up today; So-Fake's
  title was corrected to its v5 record.

**How it was checked**
- `tests/test_manuscript_constants.py`:
  - every v2 `% source:` comment names existing files and defined functions;
  - no "lightweight" in the body.
- Sandbox build (article stub for `sn-jnl`): 0 errors, 0 undefined citations or references,
  0 overfull boxes, 15 pages. Table 1 and Algorithm 1 were viewed as images.

## PR AQ: table fixes before the v2 results section (26 Dec 2026)

**What changes** (presentation, plus descriptive CPU intervals; no number changes)
- Fixes:
  - DeepLab v3+ pixel AUC (0.872 / 0.633) from the error breakdown, replacing "has none";
  - ablation 2 P2 rows from `ablation2_rest` (1,948 main, 2,434 secondary), with the P1 reading
    per the three-part rule;
  - TruFor's P3b class mapping in the caption;
  - † only on NPR / AIDE raw-file cells.
- New tables:
  - `t5d_trace_only` (T3);
  - `t9_claims_edit` (P7);
  - `t6d_faithfulness` (CP5, EPG and SSIM with the gate's FAIL);
  - `t2d_errors`;
  - `t8b_r3_cost` (`reporting/ledger.py`).
- Round 2 (captions and labels; Dhanush, 26 Dec 2026): P5 dev overlap and recall bound, NPR / AIDE
  P5 †, T3 health FAIL, "P3 unseen editors (4,800)", the rule's exact P1 label, ablation 5 and 4
  notes, the CP5 record (notebook 15), the SID-Set rerun reason, the Chameleon caption.
- LaTeX for the manuscript: long text cells and row labels wrap in p-columns, each tabular is
  capped at `\textwidth` (adjustbox), numeric columns are sized to their largest value, and `<`,
  `>`, `|` are printed in math. The v2 stub build has 0 overfull boxes.
- Figure source data: each figure in `results/figures/` has a `<name>_values.csv` with the plotted
  numbers (the forest plot with its CIs; notebook 29's figures from their `figures.csv` rows). The
  pixel figures are never copied, so their rows are never written, and a value naming an image file
  is dropped (`test_make_results_end_to_end`).
- CIs: `tools/extra_cis.py` (CPU, `reporting.stats.bootstrap_ci`) computes SIDA-7B's own P2 / P3
  IoU CIs and both models' P3b accuracy and macro F1 CIs into `results/inputs/extra_cis.csv`.
  Each per-image file's SHA-256 is in its rows.

**How it was checked**
- `extra_cis.py` stops unless every point value equals the tables' value (P3 counts rebuilt
  within `r3.REBUILD_TOL` and checked against each R3 block).
- A test checks every ledger value against its `docs/EXPERIMENT_LOG.md` row.
- Spy tests cover the new builders. All tables compile with pdflatex.

## PR AP: v1 results restored in results/ (26 Dec 2026)

**What changes** (presentation only; no number changes)
- Comparing v1's results tables with `results/` found v1 results that no new table showed. Added:
  - `t1b_chameleon`: P4 (Chameleon) accuracy of both our models, NPR and AIDE, with paired
    ours − baseline CIs (descriptive). Source: `p4_ours.csv`, `baselines.csv`.
  - `t2c_localization_f1`: pooled edited-pixel F1 on T2's images (TruFor, DeepLab v3+, paired),
    and pixel AUC (point values, not paired, never bolded).
  - `t6b_claim_flow`: claims through the verifier (post hoc), from notebook 29's `figures.csv`
    (SHA-256 `bcc823e0fd60…`, as recorded by notebook 29).
  - `t6c_grounding`: first-pass GR and HR-E (spec definition).
  - `t7_efficiency`: an images/s column and a TruFor row (never bolded: settings differ).
- Not added: v1's EPG ratio (no notebook 20 table holds it) and the single randomization SSIM per
  map (`figures.csv` holds per-layer values; v1's number is their maximum, a computation).

**How it was checked**
- Every restored value equals v1's printed value (Chameleon 0.720 / 0.679, NPR 0.616, AIDE 0.569;
  F1 0.687 / 0.560 / 0.568; pixel AUC 0.830 / 0.703; claim flow 4,753 / 1,220 / 198 …).
- All 15 tables compile with pdflatex; the spy test covers the new builders; HTML viewed.

## PR AO: results/ committed, and three more reviewer tables (26 Dec 2026)

**What changes** (presentation only; no number changes)
- `reporting/pubtables.py`: three more tables from notebook 20's CSV rows:
  - `t5b_ablation5`: ablation 5's Holm family of 3 (grounded − variant on HR-GT, paired CI, Holm p);
  - `t5c_ablation4`: ablation 4 (mean deletion AUC per order; α − Grad-CAM++ and α − decoder with
    CIs; descriptive);
  - `t6_explanations`: HR-GT on P6 and on the 486-image subset. Bold and n.s. use ablation 5's
    paired CIs (Holm family for HR-GT where it exists, descriptive rows otherwise).
- `plot_style`: an `error_rate` colormap (HR-GT shading). `pubrender`: α in LaTeX.
- `results/` committed:
  - 11 tables (LaTeX, Markdown, one HTML page);
  - 10 figures (the forest plot and the R3 summary drawn here; notebook 29's 8 data figures as PDF,
    SVG and 300-dpi PNG);
  - `MANIFEST.md`.
- `docs/EXPERIMENT_LOG.md`: the 26 Dec row (notebooks 20 and 29; 0.27 CU by balance).
- `repo_audit`: images stay allowed only under `docs/`, plus exactly the 10 named data figures in
  `results/figures/` (`RESULTS_FIGURES`, tested equal to `make_results.DATA_FIGURES` and
  `pubfigs.FIGURES`). The two figures with dataset pixels stay forbidden.

**How it was checked**
- Inputs:
  - notebook 20's table CSVs from Drive (read-only), each equal to the SHA-256 in notebook 29's
    `runs/results/MANIFEST.md`; `ablation5.csv` and `ablation4.csv` re-fetched after notebook
    20's rerun;
  - notebook 29's 24 figure files, each equal to its SHA-256 in that manifest.
- Every table compiles with pdflatex. The spy test covers the new builders (every cell holds the
  value of its own key). The HTML was viewed.

## PR AN: notebook 29's table gate allows one exact, documented difference (26 Dec 2026)

**What changes**
- `reporting/figinputs.py`:
  - `ALLOWED_DIFFS` holds one entry: commit `4efaad8`'s citation change in the efficiency section
    (the exact tagged lines and the exact rebuilt lines).
  - `compare` / `expected_render` apply an entry only where its block occurs exactly once inside
    its section, then require an exact line-by-line match.
  - `check_tables` returns the entries applied; `allowlist_record` writes them for the manifest.
- Notebook 29 (generator): cell 3 prints each applied entry; the figures manifest records it under
  `tables_allowlist`.

**How it was checked**
- `tests/test_figinputs_allowlist.py`:
  - the allowlisted difference passes;
  - any other changed line in the efficiency section stops, including a change inside the
    allowlisted lines;
  - a changed line elsewhere stops;
  - a rebuild without the expected change stops;
  - the block outside its section is not applied;
  - the real tag holds the block exactly once.
- The notebook 29 dry run (manifest `tables_allowlist` is empty there); the full suite.

## PR AM: reviewer tables and figures in `results/`, one command (25 Dec 2026)

**What changes** (presentation only; no number changes)
- `reporting/pubtables.py`: reviewer tables built from notebook 20's table CSVs by exact key (a
  key that matches no row, or more than one, raises; PENDING prints "—ᵖ"):
  - detection, localization and its paired differences, SID-Set, robustness, ablation 2,
    efficiency and the R3 fidelity check;
  - bold and n.s. by the rules of the dated ANALYSIS_PLAN note;
  - published rows in their own block.
- `reporting/pubrender.py`: LaTeX (booktabs, siunitx `S` columns, CIs in their own column),
  Markdown and HTML, with shading on one scale per quantity and black or white text per cell.
- `reporting/pubfigs.py`: a forest plot (one panel per metric) and the R3 summary, from the same
  rows; both pass notebook 29's figure lint.
- `reporting/cvdcheck.py`: protanopia, deuteranopia and grayscale checks of the series colours.
- `plot_style`:
  - `QUANTITY_CMAPS`, `MODEL_MARKS`, `mark_kw`, `colormap` and `text_on`;
  - SIDA-7B and DeepLab v3+ colours;
  - SVG beside every PDF; PNG at 300 dpi; SVG text kept as text.
- `msfigures`:
  - the confusion matrices use the row-share map, with text colour per cell;
  - the explanation maps use the attribution map;
  - NPR and AIDE get their own marker and dash.
- `tools/make_results.py`: the one command (paths from `eviground.env.get_paths()`, none on the
  command line). It writes `results/tables`, `results/figures` and
  `results/MANIFEST.md`, and never copies the two figures that print dataset pixels.
- Notebook 29 (generator): moves the SVGs; cell 6b runs the one command on Drive.
- `reporting/published.py`: EviDet's SID-Set numbers as printed.

**How it was checked**
- `tests/test_pub.py`: every cell holds the value of the key it asked for (a spy source); the bold,
  n.s. and direction rules; formats; exact lookup; LaTeX, Markdown and HTML; every table compiles;
  one colormap per quantity; marks; 300-dpi PNG and SVG; the colour-vision check; both figures pass
  figlint; the one command end to end.
- On the real table CSVs (read-only Drive copies): all tables build with no PENDING cell, every
  `.tex` compiles, and the PNGs were viewed in colour and in simulated deuteranopia and grayscale.

## PR AL: R3 in notebook 20 (the r3_sida table, its caption and v2 note i) (25 Dec 2026)

**What changes**
- `reporting/r3.py` (new): reads notebook 35 / 35b's files in `runs/r3` and builds:
  - the fidelity record, with its carry-over label;
  - P3 (all 6,000; unseen editors 4,800, without SDXL) and P2 (the 1,948): pooled edited IoU of
    SIDA-7B and ours (seed 42, as the Phase C checks accepted our rows), gated (main) and mask
    always, ours - SIDA paired (10,000 resamples, seed 42; P2 the image, P3 the BR-Gen source
    image);
  - the share of edited images each model calls edited; SIDA on P3b; Part B's status.
  - A per-image CSV is used only if it reproduces its block: P2 exactly from its counts; P3 within
    2e-4 from counts rebuilt out of per-image IoU and area shares with our image sizes (that CSV
    stores no counts). Each CSV is the one its block names.
- `reporting/tables.py`: the `r3_sida` table and caption.
- `reporting/results_md.py`: v2 note i (gated main reading; mask always only as an upper bound;
  SIDA leads on SID-Set; no explanation comparison, since Part B was not run).
- Notebook 20 (generator): calls `reporting.r3`; the dry run asserts every R3 row is PENDING (no
  notebook 35 files).

**How it was checked**
- `tests/test_r3_reporting.py` (7 tests, fake files): pooled values and pairing, the SDXL-free
  part, counts rebuilt exactly, a CSV that does not reproduce its block is PENDING, missing rows
  or files are PENDING, table rows carry `runs/r3/...` sources and SHA-256.
- On the real Drive files (read-only): every value equals the R3 report already reviewed (e.g.
  BR-Gen gated +0.335 [+0.316, +0.351], P2 gated +0.425 [+0.408, +0.441]); hardware read from the
  record: NVIDIA L4 bf16.
- Notebook 20 dry run; full test suite.

## PR AK: R3 Part B, notebook 35b (SIDA-7B-description, extraction, audit sheet) (25 Dec 2026)

**What changes**
- `baselines/sida_partb.py` (new):
  - the training question, and the pre-registered extraction prompt verbatim (a test compares it
    word for word with ANALYSIS_PLAN);
  - claim parsing that refuses anything malformed;
  - the report rule (the text's first verdict, else SIDA's class; one boxed region claim per mask
    component, min share 0.005);
  - the seeded 30-item audit draw;
  - a mock extractor for the dry run.
- `sida_worker.py`: modes `describe` (SIDA-7B-description set up as `chat_description.py`, through
  its own `evaluate()`) and `fake_describe`.
  - The class is read with a forward hook on the class head.
  - The extracted text is SIDA's answer only; the full decode is kept.
- `sida_run.load_description`; `llm.VLLMBackend.generate_with_system`.
- `make_nb35b.py` → `notebooks/35b_r3_sida_description.ipynb` (L4):
  - the 486 images, with the list hash written first;
  - the description weights checked;
  - the projection after 20 images ("not run (budget)" if R3 would pass 15 CU);
  - the extraction, the reports, the audit sheet;
  - no HR-GT.
- ANALYSIS_PLAN: dated Part B clarification. CI: a notebook 35b dry-run step.

**Checks run**
- **In the authors' Python 3.10 environment**, on a tiny random SIDA-7B-description built with
  SIDA's own `SIDA_description` class and its real tokenizer at the pinned revision (vocabulary
  32,006):
  - `describe` runs through `sida_run.Worker` and `worker.json`;
  - with generation and the class head forced in a scratch harness (not committed), the hook reads
    class 2, the mask comes back at each image's original size, and the text is the answer only.
  - This found and fixed one problem before any run: `evaluate()`'s ids include the prompt, so the
    first decode carried the question into the text.
- `tests/test_sida_partb.py` (7):
  - the prompt word for word;
  - the worker's question;
  - the parsing and its refusals;
  - the report rule;
  - the audit draw and the "more than 3" rule;
  - the system message;
  - the `describe` protocol round trip.
- Dry run of notebook 35b: the flagged mask left out, extraction, reports with a boxed claim, the
  audit sheet, and a rerun that redoes nothing.

## PR AJ: R3 fallback label fix, the carried-over fidelity block, old logs set aside (25 Dec 2026)

**What changes**
- `sida.p3b_subset` reads the P3b rows' stored labels (real / generated / edited) as SIDA's classes.
  The salt is unchanged.
- `sida.SIDSET_TEST_ZIP` carries the SHA-256 that notebook 35a recorded.
- `baselines/sida_carry.py` (new) holds:
  - the carry-over checks (everything but the code hash; the subset list, `test.zip`, Python and
    the pinned package versions);
  - the CPU re-check, which recomputes the fidelity metrics by `fidelity_block`'s formulas from the
    stored files and stops on any difference;
  - the label.
- Notebook 35:
  - carries the fidelity block over when those checks pass; otherwise `run_block` reruns it;
  - sets aside a Part A log written under other code as `*.superseded.jsonl`;
  - lists the superseded logs in `r3_sida.json`;
  - gives the fake P3b rows our labels and the fake fidelity manifest its `zip` hash, as in the
    real files.
  - `fidelity_block` is not changed.

**Checks run**
- The CPU re-check on the real files from Drive (`block_r3_fidelity.json`,
  `r3_fidelity_authors.json`, the 2,000 records of `r3_fidelity_sida_images.jsonl`): identical.
- `tests/test_sida_carry.py` (4):
  - an identical re-check;
  - a stop on a one-pixel change or a changed authors' cIoU;
  - the carry-over refused for changed weights, list, zip, Python or a pinned package (an unpinned
    package may differ);
  - logs read whatever their header.
- `tests/test_sida.py`: the subset from the labels as stored equals the subset from SIDA's names.
- Dry run of notebook 35: the subset on the stored labels; the carry-over accepted (code hash only)
  and refused (SIDA commit changed); an old Part A log set aside. Dry run of 35a.

## PR AI: R3 fidelity mode, the process group SIDA's test() needs (25 Dec 2026)

**What changed**
- Notebook 35's first L4 session failed at the end of the fidelity block. SIDA's `test()` scored
  all 2,000 images, then its metric meters called `torch.distributed.all_reduce`, which needs a
  process group. `test.py`'s `main()` creates one with `deepspeed.init_distributed()`, and the
  worker had skipped `main()`.
- The worker now does the same: `deepspeed.init_distributed()` with one process (rank 0, world
  size 1, a free local port; nccl on the GPU). On one process the sum is the value itself, so the
  metrics are those of a one-GPU run of `test.py`.
- The dry run's fake fidelity output now uses `test()`'s real key names and scales (per-class
  accuracy as a fraction, overall accuracy in percent, cIoU as a fraction), so the setup check's
  reading of them is exercised.
- Nothing from the failed session was saved; the block reruns.

**Why it was missed:** the earlier local checks ran fixed mode only. Fidelity mode had run only
in fake mode, because SIDA's `test()` hard-codes `cuda`.

**Checks run**
- Fidelity mode, end to end, in the authors' Python 3.10 environment on the tiny random SIDA,
  through `sida_run.Worker` and `worker.json`, on a 7-image set in SID-Set's layout. For this
  local check only, a scratch wrapper (not committed) maps `cuda` to the CPU and casts `histc`'s
  input to float, since CPU `histc` has no integer kernel. Results:
  - the process group starts (gloo on the CPU);
  - `test()` runs to the end and its meters are summed;
  - the JSON is written with accuracy, gIoU, cIoU and per-class metrics.
- Notebook 35 and 35a dry runs; `tests/test_sida*.py`.

## PR AH: R3 worker, orchestrator, notebooks 35a and 35 (25 Dec 2026)

**What changes**
- `src/eviground/baselines/sida_worker.py` runs SIDA in the authors' Python 3.10 environment and
  never imports `eviground`. It takes no command-line arguments: `sida_run.Worker` writes its
  settings to `worker.json` in the folder it starts in, and every path must lie inside `root`.
  Modes:
  - `fixed`: SIDA's own dataset code and `collate_fn`, class 2 for every image, the label tensor
    at the original size;
  - `fidelity`: SIDA's own `test()`;
  - `fake`: dry runs only.
- `src/eviground/baselines/sida_run.py`: the environment commands, the worker subprocess
  (`done.jsonl`, the stop file, its log on failure), and both heads scored with `wholeimage`'s
  records.
- `sida.py`: `classify_members` (SIDA's layout rule); the question text is the one SIDA's test
  dataset sends (dated clarification in ANALYSIS_PLAN).
- `make_nb35a.py` → `notebooks/35a_r3_sidset_fidelity_subset.ipynb` (CPU): `test.zip` and its
  SHA-256, the seeded fidelity draw (list hash first), and a tar in SIDA's layout with a manifest.
- `make_nb35.py` → `notebooks/35_r3_sida.ipynb` (L4):
  - the authors' environment, SIDA at its commit, the weights at their revisions (hash checked);
  - the fidelity block and its setup check: Part A does not start if it fails;
  - P3 → P2 (the 1,948) → P3b with per-image logs;
  - the projection after the first 50 images of each block. It uses the slower of the worker's
    speed and ours, plus the measured worker startup; the fallbacks are saved in `r3_plan.json`.
- CI: dry-run steps for notebooks 35a and 35.

**Checks run**
- **In a local Python 3.10 environment with the authors' versions** (torch 1.13.1+cu117 from PyPI,
  transformers 4.31.0, peft 0.4.0, deepspeed 0.14.0, torchviz), on a tiny random SIDA built with
  SIDA's own classes and its real tokenizer at the pinned revision:
  - `[CLS]` 32004, `[SEG]` 32003, vocabulary 32,005, as in the checkpoint;
  - the worker writes masks at each image's original size;
  - the `[CLS]` logits are bit-identical whatever the answer text (real, full synthetic,
    tampered), so the class cannot see the answer;
  - the orchestrator scores both heads from the real worker's outputs.
- **From SIDA-7B's weight index:** 594 `visual_model` tensors (SAM included, so no SAM download)
  and no LoRA tensors (merged).
- `tests/test_sida_run.py`: 11 tests (fake worker; replay; stop file; failure log; fidelity file;
  both heads and gating; P2 records; environment commands; a path outside the root refused; the
  `worker.json` settings and an unknown setting refused). `tests/test_sida.py`: 19.
- Dry runs of notebooks 35a and 35. The full check also runs.


## PR AG: R3 core, SIDA-7B pins, subsets, mask rule, authors' metrics (25 Dec 2026)

**What changes:** `src/eviground/baselines/sida.py` (new). It runs in the main environment and
never imports SIDA's code. It implements the R3 amendments of 25 Dec 2026:
- the pins: code commit, both HF revisions with every weight file's size and SHA-256, CLIP
  revision, licences, and the authors' versions for the Python 3.10 environment;
  `accelerate==0.21.0` is recorded as an addition;
- the fixed answer for every image;
- the seeded subsets: the fidelity draw 1,000 / 500 / 500, and fallbacks a (P3b 3 × 1,000) and
  b (BR-Gen 80 sources per group × 5 methods, refusing a source without all five);
- SIDA's mask rule, `logit > 0`, carried exactly through our `prob >= 0.5` scoring (float32);
- the secondary mask, gated on SIDA's class;
- the authors' `test()` metrics: their "F1" and "AUC" formulas, and the class-mean accuracy;
- the setup check, and the projection with the fixed fallback order.

**Checks run:** `tests/test_sida.py`, 18 tests:
- weight refusal (missing, size, hash);
- the subsets are seeded and order-free;
- the paired-design refusal;
- the mask rule, exactly, through `mask_record`;
- the gated mask;
- the authors' metrics against hand values;
- the setup check;
- the fallback order.

The full test suite also runs.


## PR AF: Notes for v2, items b, c and g from the overall plan (Dhanush, 25 Dec 2026)

**What changes** (`reporting/results_md.py`, the fixed wording; numbers still come from table rows)
- **b:** adds the base-type split from table `errors`. DeepLab v3+ is ahead on real-photo bases;
  our P2 lead comes from AI-generated bases.
- **c:** adds the region-claim counts, 53 of 405 against 21 of 115. They are cited to
  `docs/CHECKPOINTS.md` (CP6), since no table notebook 20 writes holds them; their ratios equal the
  table values 0.131 and 0.183. The plan's "0.816 vs 0.313" mixes two image sets: 0.816 is on all
  1,474 images, 0.819 on the same 486 as the baseline. The note keeps 0.819 beside 0.313.
- **g (new):** detection on raw files (R1), from table `baselines_raw`. The like-for-like model is
  about 0.10 below NPR and 0.09 below AIDE; never claim state-of-the-art detection.
- **h:** over-marking, formerly g; text unchanged.

**Checks run**
- Rendered against notebook 20's real tables from its run on `3fc227e` (`baselines_raw.csv` added,
  copied from Drive, not committed): every placeholder filled, 0 PENDING.
- `tests/test_reporting_p7.py`, 2 new tests (13 in the file); notebook 20 dry run.


## PR AE: fixed "Notes for v2" section in RESULTS.md (Dhanush, 24 Dec 2026)

**What changes**
- `reporting/results_md.py`: RESULTS.md gains a fixed section after the claims matrix, items a–g:
  - a. wording: "parameter-efficient", not "lightweight";
  - b. P2 against DeepLab v3+, and P3 as the robust localization claim;
  - c. region claims against the image-seeing MLLM, with the verdict share of the HR-GT gap;
  - d. the verifier arm of ablation 5;
  - e. P7 side by side, with no test pre-registered;
  - f. the cap amendment;
  - g. over-marking.
- **Numbers:** the wording is fixed, but every number comes from a `{{table::row::metric::format}}`
  placeholder, read from that table row when the file is rendered. A missing row prints PENDING
  naming the row. `{{ci0::…}}` prints whether an interval includes 0.
- **When it shows:** only when `p7_reports` is among the written outputs, so the rebuild against
  the tagged RESULTS.md (notebook 29, `figinputs.check_tables`) is unchanged.
- Notebook 20's dry run checks that the section is written.

**Checks run**
- Rendered against notebook 20's real tables from its run on `3fc227e` (ablation5, r2_deeplab,
  errors, p7_reports, efficiency; copied from Drive, not committed): every placeholder filled,
  0 PENDING.
- `tests/test_reporting_p7.py`, 3 new tests (11 in the file):
  - placeholders fill, and a missing row prints PENDING;
  - the interval wording follows its ends;
  - the section shows only with `p7_reports`, and the tagged render is unchanged.
- Full check.

## PR AD: reporting the Claims-Edit rebuild (P7) and the multi-region check in notebook 20 — 2026-12-24

**What changes**
- `reporting/inputs.py`: four new inputs, by exact path:
  - notebook 19b's generation result;
  - notebook 33's and notebook 34's P7 results;
  - notebook 32's multi-region result.
- `reporting/tables.py`: four tables, every value read by key from its file (never typed):
  - **p7_generation:** the drop rule, the tar, the screen and its sensitivity count;
  - **p7_scoring:** ACC, the confusion counts, pixel F1/IoU/AUC, the seam-band IoU, CC (all, and
    edited copies only);
  - **p7_reports:** the first pass's GR and HR-E, then HR-GT, verdict accuracy and the verdict and
    region claim counts for 3 variants × 3 scopes;
  - **multiregion:** the P6 counts and the sample's coverage, overall and per source.
- `reporting/results_md.py`: the rebuild's drop rule and its ACC, pixel F1, HR-GT and CC are
  post-tag matrix rows, shown only when their table is written. Once they are, the first build's
  two rows are relabelled as the first build; they are never removed, and the "not run" reason of
  15 Dec 2026 stays. A relabel waits for every table its new label refers to (the first build's
  P7 row for both p7_scoring and p7_reports; Codex on #186), so the P2 and C4 relabels are
  independent. A rebuild against the tagged RESULTS.md (no outputs) is unchanged.
- `reporting/fake.py`: fakes with the real files' schemas. Notebook 20 gains the captions, the
  header text and dry-run checks.

**Checks run**
- The four builders on the real result files (read from Drive into the scratchpad, not
  committed): 158 values, 0 PENDING.
- `tests/test_reporting_p7.py` (8 tests): the values and their keys; source and hardware; missing
  files read PENDING; the matrix without the rebuild (first build NOT RUN), with it (5 rows,
  drop rule PASS, the first build relabelled), the relabels' independence, and the tagged matrix
  unchanged.
- Notebook 20 dry run passed: every value of the four tables comes from the fake files, and
  RESULTS.md shows the relabelled first build and the rebuild's rows.

## PR AC: notebook 34, P7 reports and HR-GT on the Claims-Edit rebuild (part 2, T4) — 2026-12-24

**What changes**
- `tools/notebooks/make_nb34.py` → `notebooks/34_p7_claims_edit_reports.ipynb`. It runs notebook 18's
  report pipeline unchanged on notebook 33's 296 evidence bundles:
  - Qwen2.5-7B-Instruct AWQ (pinned) via vLLM 0.33.0 on a T4, temperature 0;
  - the verifier with at most 2 retries, keeping the first pass and the final report;
  - the fixed template.
  Cell 1 is notebook 18's own, read from that notebook.
- **HR-GT and verdict accuracy** for the grounded final report, the first pass (no verifier) and the
  template, against the saved edit masks (real photos: no edited region). Split by all, real and
  edited. GR and HR-E on the first pass. The image baseline is not run.
- **Gate:** notebook 33's result is not a dry run; the tar against its manifest and notebook 33's
  hash; a bundle for each of the 296 images (888 files, hashed into the result); each bundle's
  region values reproduced from its image (`claimflow.region_mismatches`).
- **Cap:** the rebuild's 4.5 CU from 52.73 (1.63 CU left after part 1), enforced from the
  runtime's start. A dropped session resumes from the written reports, but only those with the same
  fingerprint: the bundles' hash, the pinned model and the git hashes of the report code (Codex on
  #184). Any other fingerprint stops the run.
- CI step.

**Checks run**
- Notebook 34 dry run: a 5-image tar and its bundles, and a mock LLM whose second report quotes a
  wrong number. All 5 reports written, the bad one retried, and HR-GT computed for 3 variants (real
  3 and edited 2).
- Full check: ruff clean, 1,144 tests passed, all 31 notebook dry runs passed (33 and 34 included).

## PR AB: notebook 31's cap raised to 0.5 CU (Dhanush) — 2026-12-24

**Why**
- The first run stopped at its cap guard during setup and measured nothing. 0.2 CU minus the
  reserve is about 3.7 minutes from the runtime's start on an L4. Setup takes about 4–6 minutes
  (notebook 33's setup took about 4).

**What changes**
- `CAP_CU` 0.5 (was 0.2) for the rerun session and `EST_CU` 0.35 (was 0.15), recorded in ANALYSIS_PLAN
  and COMPUTE_PLAN before the rerun. The first run's 0.12 CU by balance is counted beside it
  (row 0.62, total 34.12). Nothing else changes.

**Checks run**
- Notebook 31 dry run passed.

## PR AA: notebook 33, P7 scoring on the Claims-Edit rebuild (part 1, L4) — 2026-12-24

**What changes**
- `tools/notebooks/make_nb33.py` → `notebooks/33_p7_claims_edit_scoring.ipynb`. It runs notebook 17's
  `cp8` block unchanged (`cp8.score_item`, `cc.region_cc`, `cp8.cp8_summary`) on the frozen seed-42
  unified model, on an L4 in bf16 as Phase C.
  - Outputs: verdict and probabilities, pixel counts against the mask and its 8 px seam band, the
    evidence bundle per image, and CC on every predicted `E` region.
  - Results: `runs/cp8_v2/p7_scoring_seed42.json`, `p7_records_seed42.csv` and
    `p7_cc_regions_seed42.csv`.
- **Gate:**
  - the checkpoint against the SHA-256 notebook 29 chains to the tag;
  - the tar against its manifest and notebook 19b's `tar_sha256`;
  - the frozen list's SHA-256 against notebook 19b's;
  - the drop rule must have passed.
- **Cap:** the rebuild's, by balance from 52.73: 3.5 raised to 4.5 CU for P7 (ANALYSIS_PLAN note
  of 24 Dec 2026, before any P7 run). Enforced during the run from the runtime's start.
- COMPUTE_PLAN: C4 rebuild 4.5 (total 33.7). CI step.

**Checks run**
- Notebook 33 dry run: a tiny unified model trained in the fake CP1 world, and a 5-image tar
  (3 real, 2 edited, one pair dropped). All 5 were scored with pixel metrics on the edited copies,
  and 5 bundles were saved.

## PR Z: multi-region check on P6, notebook 32 (post hoc, descriptive) — 2026-12-24

**What changes**
- `reporting/multiregion.py`: ground-truth regions (the predicted regions' 0.5% rule), the seeded
  sample (seed 42, up to 30), each region's coverage by the predicted `E` regions, *found* at half its
  pixels, and the summary overall and per source. Labelled post hoc and descriptive.
- `tools/notebooks/make_nb32.py` → `notebooks/32_multi_region_check.ipynb` (CPU). The gate comes
  first:
  - the P6 tar is checked against its manifest and against the hash notebook 29 chains to the tag;
  - all 4,500 bundle files must give notebook 29's folder SHA-256;
  - each sampled bundle's region values are reproduced from its image (`claimflow.region_mismatches`).
  - the 0.1 CU cap is enforced during the run (Codex on #179): a guard before the bundle hash and
    before each image stops at the cap, by rate from the runtime's start.
- Outputs: `runs/report/multi_region_check.json` and `.csv`. No image is shown or saved.
- ANALYSIS_PLAN note (24 Dec 2026, before the run), a COMPUTE_PLAN row (0.1 CU, CPU) and a CI step.

**Checks run**
- `pytest -q tests/test_reporting_multiregion.py` (6 new).
- Notebook 32 dry run: a fake P6 cache (3 two-region and 3 one-region masks, 1 real image) and fake
  bundles. Each two-region image has 1 of 2 regions found; a run over the cap and a changed bundle
  folder both stop.
- Full check: ruff clean, 1,142 tests passed, all 29 notebook dry runs passed (32 included).

## PR X: notebook 19b keeps the 22 pairs made under #175 — 2026-12-24

**Why**
- The run on #176 stopped at `check_resume`: 22 saved pairs carry the generation fingerprint
  `bd2f502222ab`. They are pairs 1-22 of the plan, in order, all kept (mean change 13.7 or more,
  9.4-27.7 s each). They were made by the #175 version (main `5a577df`) when cell 6 was run again
  after the download drop. The new fingerprint `cc7413de2e93` differs only because the notebook
  file is part of it.

**Evidence (fingerprints recomputed from git, per commit)**

| commit | fingerprint | claims_edit.py | claims_edit_v2.py | inpaint.py | notebook |
|---|---|---|---|---|---|
| d1d2f25 (smoke) | 7c941bba6413 | 3a5af444 | f1c1ceb3 | 327b994e | 4c77f6ed |
| 5a577df (#175, the 22 pairs) | bd2f502222ab | 3a5af444 | 751232bc | 327b994e | 5c5ecffb |
| 90e997a (#176) | cc7413de2e93 | 3a5af444 | 751232bc | 327b994e | 7e6117ab |

- The diff 5a577df..90e997a touches only the notebook: the `NB_REV` guard, the download retry loop
  and the Drive flush. It changes nothing in generation (seeds, steps, guidance, mask, composite,
  drop rule, Kolors pins).

**What changes**
- Cell 2: `EQUIVALENT_FPS` lists `bd2f502222ab…` with this reason. Records under it are kept as
  made. Any other foreign fingerprint still stops (`check_resume`). The result file records
  `equivalent_fingerprints` and `pairs_by_fingerprint`.
- Keeping the 22 pairs follows "each pair generated once". Making them again would be a second
  generation of pairs that were already made and all kept.
- Header: every session opens the notebook in a new tab from the GitHub link (Codex on #176).

**Checks run**
- Cell 6's resume, run on the real 22 records: kept by fingerprint `{bd2f502222ab: 22}`, none
  archived, 128 to generate. A record under any other fingerprint still stops.
- Cell 3's estimate on the real records: 1.669 CU for 128 pairs. It starts at a balance of 51.30
  (cap left 2.07) and at 51.02 (1.79).
- The 22 pairs' edited images and masks are on Drive (09:47-09:55 UTC).
- Full check: ruff clean, 1,135 tests passed, all 28 notebook dry runs passed (19b included).

## PR W: notebook 19b audited before the full run — 2026-12-24

**Why**
- Two full-run attempts generated nothing. The first: a Colab tab opened before #175 ran the old
  cells, which stopped at `check_resume`. The second: Hugging Face broke the Kolors weights download
  (`ChunkedEncodingError`, IncompleteRead), which the pinned hub 0.23.4 does not retry (its
  `http_get` retries only `ConnectionError` and `ReadTimeout`). Dhanush asked for every cell and
  path to be checked before the next run.

**What changes**
- Cell 1 carries `NB_REV`, a hash of every cell's source written by the generator. Cell 2 compares it
  with the cloned repo's copy and stops with instructions if they differ, so a stale tab stops in
  about a minute, before the install or the weights download.
- Cell 6: the weights download is retried up to 8 times (20 s, 40 s, ... between tries, 4 workers).
  Checked in hub 0.23.4's source: with a commit-pinned revision, finished files are skipped
  (local metadata) and a partial file is resumed (`.incomplete`, HTTP Range).
- Cell 8: `drive.flush_and_unmount()` before the runtime is released, so the records, pairs, tar and
  result are uploaded first.
- `docs/EXPERIMENT_LOG.md`: a row for the two attempts (0.23 CU by balance for the first).

**Audit (every cell, real run)**
- Cell 1: a fresh runtime clones `main`; the Kolors pins reinstall huggingface-hub 0.23.4 after
  `pip install -e` (nothing imports it before), and a torch change asks for a restart. Unchanged.
- Cells 2-3: cap 3.5 from 52.73; at 51.80 the cap left is 2.57 CU, above the 2.055 CU estimate.
  The full run starts while the balance is at least 51.29.
- Cells 4-5: a frozen, intact list is only checked; the screen is skipped in generate mode.
- Cell 6: the 150 photo hashes are checked; the real smoke records (the first two planned uids) are
  archived with their 4 images; then 150 pairs to generate. Each pair's images are written before
  its record, so a disconnect never leaves a record without images. Stops: cap minus 0.1 CU from
  runtime start, one image over 120 s, 3 generation failures in a row.
- Cell 7: the drop rule counts not visible and generation failed as drops; it passes only with all
  150 recorded and at most 15 dropped. The tar and the 30-pair eye-check list follow only on a pass.
- Cell 8: the result file, the compute record, the Drive flush, the release.

**Checks run**
- The real-run branches the dry run skips, run directly:
  - the version check passes with the repo copy and stops a stale tab;
  - the download loop resumes after 2 drops and raises after 8;
  - the estimate and the archive run on the real Drive records and list: 2.055 CU of 2.57, two
    pairs archived, 150 to generate.
- `pytest -q tests/test_claims_edit_v2.py tests/test_claims_edit.py` passed.
- Full check: ruff clean, 1,135 tests passed, and all 28 notebook dry runs passed, including 19b.

## PR V: notebook 19b's full-run estimate comes from the smoke test — 2026-12-24

**Why**
- The full run stopped at its pre-flight: a fixed planning estimate of 3.0 CU was above what was
  left of the 3.5 CU cap (2.96 CU). The smoke test had measured 22.6 s per pair, which is about 1.2 CU
  for 150 pairs. No pair was generated, and the cap itself is unchanged.

**What changes**
- `claims_edit_v2.generate_estimate`: the full run's estimate is 150 pairs x the smoke test's mean
  seconds x 1.5, at 1.28 CU/h, plus 0.25 CU setup. On the real smoke records that is 2.055 CU. With
  no timed smoke record, the full run refuses to start.
- `claims_edit_v2.pairs_left` (Codex review): a resumed full run estimates only its unfinished
  pairs (90 made: 0.972 CU), and a finished run estimates 0. Smoke records alone count as all 150.
- `claims_edit_v2.smoke_to_archive`: the change to the notebook changes the generation
  fingerprint, so the 2 smoke pairs cannot be resumed. If the only saved records are the smoke
  pairs, they are moved (with their images) to `runs/cp8_v2/smoke_archive/<fingerprint>/` and
  reported in the result file (`smoke_archived`). The full run then makes all 150 pairs once,
  under one fingerprint, with the same per-pair seeds. Any other mix still stops (`check_resume`).
- The result file also records `estimate_cu`.
- `docs/EXPERIMENT_LOG.md`: rows for the screen session (0.43 CU) and the smoke test (0.11 CU).

**Checks run**
- `pytest -q tests/test_claims_edit_v2.py` (24 passed, 4 new).
- The real-run estimate branch run on the real smoke records: 2.055 CU, below 2.96; with 90 pairs
  made, 0.972 CU.
- Notebook 19b dry run passed. It now writes 2 smoke records under an older fingerprint, and asserts
  that they are archived and that all pairs are then made under the new fingerprint.

## PR U: notebook 19b's cap clock starts when the runtime started — 2026-12-24

**What changes**
- `tools/notebooks/make_nb19b.py`: `T0` is the runtime's start (now minus `/proc/uptime`), as in
  notebook 31 (Codex's finding on #173). Cell 1's clone and the Kolors install now count against
  the 3.5 CU cap, in the generation loop's cap check and in the compute record. Before, the
  clock started in cell 2, after the install. The dry run counts from now. Nothing else changes.

**Checks run**
- The real-run branch was run directly (it is not reached by the dry run): `T0` is set before
  now by the container's uptime, in both 19b and 31.
- Notebook 19b dry run passed.

## PR T: the 10 PENDING efficiency cells: labelled gaps and TruFor's peak memory (notebook 31) — 2026-12-24

**What changes** (Dhanush, 24 Dec 2026: label NPR / AIDE "see notebook 28" and measure TruFor, cap 0.2 CU)
- `reporting/tables.py`: the 9 per-block peak-memory cells of the Tranche 1 baseline blocks (NPR ×3,
  AIDE ×3, TruFor ×3) are now `EFF_NOT_RECORDED` ("not recorded in this run (see the separate
  peak-memory row)"), a stated gap rather than PENDING. Those runs never recorded it.
- TruFor's own row reads `runs/phase_c/trufor_peak_memory.json` (new in `reporting/inputs.py`)
  through `baseline_peak_memory`, and stays PENDING until that file exists. `EFF_MEM_HOW` (the
  caption) describes TruFor's measurement and the gap.
- `tools/notebooks/make_nb31.py` → `notebooks/31_trufor_peak_memory.ipynb` (L4). Cells 1 and 4 are
  notebook 24b's: clone and install; pinned upstream code, checked weights and P2 staging.
  - It measures `torch.cuda.max_memory_allocated` after a reset, with TruFor alone on the GPU,
    batch 1, float32, whole image, over the first 200 P2 images within the reused run-4 pixel
    limit. This is the same measurement notebook 28 made for NPR and AIDE.
  - It stops before 0.2 − 0.03 CU.
- Notebook 20: the caption sentence "peak memory not measured" is removed (the caption now
  explains the gap), and the dry-run assertions are updated.
- CI dry-run step, README row, and the COMPUTE_PLAN cap row (0.2 CU; total 32.6).

**Checks run**
- Reporting tests: 208 passed. They include:
  - TruFor's row is filled from a notebook 31 file (value, images, hardware, hash);
  - the 9 block cells say "not recorded" and none is PENDING;
  - the two older tests now expect the gap instead of PENDING.
- Notebook 31 dry run (fake TruFor repository and P2 tar): 3 images measured; the result file is
  written.
- Full check: ruff clean; 1,131 tests passed; 28 notebook dry runs passed, including 20 and 31.

## PR S: Claims-Edit (C4) post-hoc rebuild: code and notebook 19b, as pre-registered — 2026-12-24

**What changes**
- `src/eviground/data/claims_edit_v2.py` (new), the rules of the ANALYSIS_PLAN amendment of 23 Dec 2026:
  - `geometry_pool` (rule 1: the largest non-crowd instance of the five categories with 2-40% area);
  - `make_check` (rules 2 and 3 in a fixed order: licence with no network, then the screen, which
    downloads the photo, then the Flickr author);
  - `screen` (COCO-id match, or pHash distance ≤ 6; nearest distance and reference logged);
  - `seeded_order` and `walk` (per category, an order fixed before any check; the first 30
    eligible are taken);
  - `sensitivity` (nearest distance 7-10), `freeze_list` / `list_intact` (SHA-256),
    `drop_rule` (at most 15 of 150) and `brgen_coco_id`.
- `src/eviground/data/claims_edit.py`: `planned_instance` and `plan_row` factored out of
  `plan_edits`, so both builds share the plan rules. The first build's tests are unchanged.
- `tools/notebooks/make_nb19b.py` → `notebooks/19b_claims_edit_v2.ipynb`, in two modes:
  - **screen** (CPU runtime): the CP1 manifest pinned by the hash the training runs record, and
    every cached test set hashed (notebook 16's tars P1, P2, P3 BR-Gen, P3b, P4, which hold P5, plus
    notebook 15's P6 image cache checked against its manifest; Codex review); a self-check that a real BR-Gen COCO id and a real DiffSeg30k
    reference are excluded; the eligibility and the draw; the list of 150 frozen with its
    SHA-256 and the photos saved with their SHA-256;
  - **generate** (T4, Kolors pinned as the first build): the list and photos are checked first;
    each pair is generated once (a failure is a drop, never retried); stops at 120 s per image,
    3 failures in a row, or the cap (3.5 CU from the rebuild's first balance); then the drop
    rule, and on a pass the tar and the eye-check list.
- CI runs notebook 19b's dry run. README row added.
- `docs/EXPERIMENT_LOG.md`: the 0.32 CU row of notebook 20 after #170.

**Checks run**
- `pytest -q tests/test_claims_edit_v2.py`: 20 passed. They cover:
  - **the screen rejects a known DiffSeg30k photo** (a re-encoded copy, by pHash) **and a known
    BR-Gen COCO photo** (by id, with unrelated pixels), and keeps an unrelated photo;
  - an unreadable photo is excluded; the sensitivity count is 7-10;
  - the geometry rule and categories; the seeded order is fixed and independent of the checks;
    `walk` stops at n;
  - the check order: an -ND photo is never downloaded, and a screened-out photo gets no oEmbed
    query; an author is required; the list carries the check fields;
  - the frozen-list hash detects a change; the drop rule passes at 15 and fails at 16 or with
    149 pairs; a generation error is a drop.
- The first build's Claims-Edit tests pass unchanged (30).
- Notebook 19b dry run (fake world). The known DiffSeg30k photo, the known BR-Gen COCO photo and
  an -ND photo all fail the full check; the self-check fires; the list is intact; the 10
  mock pairs pass the drop rule; the tar is ready.
- Full check: ruff clean; 1,128 tests passed; 27 notebook dry runs passed, including 19b.

## PR R: error breakdown of localization, ours and DeepLab v3+ (CPU only; descriptive) — 2026-12-24

**What changes**
- `reporting/errors.py` (new; Dhanush's Option A, 24 Dec 2026):
  - P2 on the 1,948 images by base type and edited share (`phasec.SHARE_BINS`);
  - P3 on all 6,000 images, the unseen methods, by method and by region;
  - per subset and model: images, pooled IoU, missed share (FN / edited) and false-mark ratio
    (FP / edited), plus ours − DeepLab v3+ pooled IoU paired with a bootstrap 95% CI (P3 by
    BR-Gen source image);
  - pixel AUCs only where both models' blocks already store them.
  - Inputs are checked as for R2: one run, each CSV and log recomputing its block, our rows as
    Phase C accepted them, the dev list by hash.
- `reporting/tables.py`: table `errors` and its caption; sources and hardware come from the
  records. `reporting/integrity.py` knows the table.
- `notebooks/20_report.ipynb` (generator `make_nb20.py`) runs it; the dry run asserts PENDING.
- `docs/V2_NOTES.md`: the error-breakdown record (Dhanush's note, and the AUC caveat).

**Checks run**
- `pytest -q tests/test_reporting_errors.py`: 10 passed. They cover:
  - the definitions of missed and false marks;
  - the share bins are the P3 bins;
  - the P2 and P3 subsets and the paired sign;
  - P3 clusters, with the unseen methods excluding SDXL;
  - PENDING on different images and without inputs;
  - AUC only where both blocks store it;
  - table sources and hashes, and the PENDING row;
  - the caption names a PENDING part with its reason.
- On the real files (local), ours − DeepLab P2 IoU:
  - AI-generated bases +0.087 [+0.064, +0.108];
  - real-photo bases −0.051 [−0.067, −0.036];
  - 123 table rows, all with sources; P3 PENDING locally (the 46 MB log is read in notebook 20).
- Full check: ruff clean; 1,106 tests passed; 26 notebook dry runs passed, including 20.

## PR Q: R2 (DeepLab v3+) reporting (CPU only); log rows for notebook 20 and R2 — 2026-12-23

**What changes**
- `reporting/r2.py` (new): R2, descriptive like TruFor.
  - P2 on the 1,948 images (main) and all 2,434 (secondary), P3 on all and the unseen methods.
  - Each value has its CI, with ours (unified, seed 42) − DeepLab v3+ paired on the same images.
  - The published DiffSeg30k numbers (0.927, 0.951) are quoted with their source, never paired.
- The TruFor code paths are reused, so each CSV and log must recompute its block.
  `baselines.trufor_p3` takes a `log` name, and a block without `coverage` scored every image.
  `p2rest._trufor` takes a `block_name`. TruFor's own behaviour is unchanged.
- `reporting/tables.py`: table `r2_deeplab` with its caption (recipe, protocol and model hash
  from the block, published numbers). TruFor's 1,948-image rows are factored into `_rest_rows`,
  which both tables use. `reporting/integrity.py` knows the table.
- `notebooks/20_report.ipynb` (generator `make_nb20.py`) runs `r2.run`; its dry run asserts the
  table stays PENDING without notebook 30's blocks.
- `docs/EXPERIMENT_LOG.md`: rows for notebook 20 (0.08 CU by balance) and R2 (3.26 CU by
  balance). The R2 row records training health from `training_log.json` and that the blocks'
  `stats.protocol` "whole image" text is a shared default, not the protocol.
- `docs/V2_NOTES.md`: the R2 section.

**Checks run**
- `pytest -q tests/test_reporting_r2.py`: 13 passed. They cover:
  - the main P2 set is the rest (32 of 40) and the secondary set is all of it;
  - P3 PENDING names its own log, not TruFor's;
  - a wrong dev hash leaves only the rest PENDING;
  - a CSV that does not recompute its block gives PENDING;
  - the table rows and caption, and the PENDING table;
  - the TruFor rest still reads its own block;
  - blocks from different runs (model, code, hardware or recipe differ) leave every result and
    table row PENDING (Codex review); matching blocks pass.
- On the real R2 P2 files (local): the module gives P2 on the 1,948 ours − DeepLab IoU
  +0.0258 [+0.0074, +0.0445] and F1 +0.0226 [+0.0064, +0.0393]. Both CSVs recompute their
  blocks. P3 is PENDING locally (the 46 MB log is read in notebook 20).
- Full check: ruff clean; 1,092 tests passed; 26 notebook dry runs passed, including 20.

## PR P: Claims-Edit (C4) post-hoc rebuild pre-registered (docs only) — 2026-12-23

**What changes**
- `docs/ANALYSIS_PLAN.md`: amendment "23 Dec 2026 — Claims-Edit (C4): post-hoc rebuild from COCO
  train2017", written before any code or run. It covers:
  - label and first-attempt reporting, and that Kolors is also P2's editor;
  - eligibility before the draw: geometry, licence (no -ND, author via oEmbed), and a screen of
    every image we use (COCO id and pHash ≤ 6, nearest distance logged, 7–10 sensitivity count);
  - a seeded stratified draw of 30 per category (new salt), with the list hashed before generation;
  - Kolors pinned as before;
  - the 10% rule on non-visible edits (generation errors also count as drops);
  - if it fails, STOP with both attempts reported and no third build;
  - P7 metrics, the eye check and the order of work.
- `docs/COMPUTE_PLAN.md`: the C4 rebuild row (3.5 CU, after R2); total approved caps 32.4.

**Checks run**
- Facts in the amendment checked against the repo:
  - first build 24/150 with 21 planning drops (`ANALYSIS_PLAN.md`, 15 Dec);
  - Kolors pins (`src/eviground/data/inpaint.py`);
  - plan rules and drop rule (`src/eviground/data/claims_edit.py`: 2–40%, steps 25, guidance
    6.0, dilation 8, MIN_VISIBLE 10);
  - licence helpers (`reporting/figlicence.py`);
  - CP1 pHash sources (`src/eviground/data/cp1.py`);
  - cached test tars `p1_subset`, `p2`, `p3_brgen`, `p3b`, `p4`, `p5_subset`, `p6_cache`.
- Docs only: no code, notebook or test changed.

## PR O: reporting of the post-hoc runs R1 and T3 (CPU only); log rows; v2 notes — 2026-12-23

**What changes**
- `reporting/ablation2.py`: the analysis is parameterized by an `Arm` (tag, label, sign, 2 x SD).
  The semantic-only arm is `SEMANTIC`, with the same values as before; `pairs_of()` is split out
  of `run()`. Its outputs are unchanged (the existing ablation 2 tests pass unchanged).
- `reporting/ablation2_trace.py` (new): T3, full − trace-only, as pre-registered. It is its own
  Holm family of 5 (P1 raw mean accuracy; P2 IoU and F1 on the 1,948 images; P3 IoU and F1 on the
  unseen methods), with the three-part rule and the amendment's 2 x SD. P2 on all 2,434 images is
  in secondary rows, outside the family. The P2 split reuses `p2rest` (dev list by its pinned hash).
- `reporting/baselines_raw.py` (new): R1, NPR and AIDE on raw P1. Each gets a 95% CI, and
  ours − baseline is paired for the detection-protocol and unified models (descriptive). The
  rerun adapter checks are recomputed. The CSV must match its block's hash and recompute its table.
- `reporting/tables.py`: tables `ablation2_trace` and `baselines_raw`; `reporting/integrity.py`
  knows both. `notebooks/20_report.ipynb` (generator `make_nb20.py`) runs both, with captions.
  Its dry run asserts both stay PENDING without their blocks.
- `docs/EXPERIMENT_LOG.md`: ledger rows for the CPU sessions 62.5 → 62.33, R1 (1.92 CU by balance)
  and T3 (4.02 CU by balance; the trainer's `compute.cu_per_hour=1.7` bookkeeping noted; T3's
  `clip_sha256` is the empty-input hash, CLIP not used).
- `docs/V2_NOTES.md` (new): hand-written notes for manuscript version 2 (RESULTS.md is generated).

**Checks run**
- `pytest -q tests/test_reporting_t3_r1.py`: 22 passed (fake Phase C worlds; R1 results PENDING unless the baseline's adapter check passed). They cover: the T3
  family on the rest (n 60 / 32 / 32 / 26 / 26), its 2 x SD, Holm, secondary rows without a verdict,
  PENDING on a missing block or a wrong dev hash, and only the trace-only blocks read. For R1 they
  cover: the CI brackets the block value, the paired sign (ours − baseline), PENDING on a CSV hash
  or table mismatch, our rows PENDING stay PENDING, and the table rows and PENDING rows.
- The semantic-only arm still passes its own tests unchanged.
- Cross-check on the real hashed count CSVs (local, same code, 10,000 resamples, seed 42):
  T3 P2 (1,948) IoU +0.1103 [+0.1003, +0.1204], F1 +0.1025 [+0.0932, +0.1118]; P3 unseen IoU
  +0.1414 [+0.1304, +0.1516], F1 +0.1613 [+0.1509, +0.1715]. P1 is computed in notebook 20.
- Full check: ruff clean; 1,080 tests passed; 26 notebook dry runs passed, including 20.

## PR N: R2, DeepLab v3+ trained on our DiffSeg30k split: module and notebook 30 — 2026-12-23

The ANALYSIS_PLAN amendment of 23 Dec 2026 (R2, cap 15 CU from 62.33).

**`src/eviground/baselines/deeplab.py`:**
- **Model:** `segmentation_models_pytorch` 0.5.0 DeepLab v3+, ResNet-50 encoder, one logit.
  - The ImageNet weights come from `smp-hub/resnet50.imagenet` at revision `00cb74e3…`.
  - The encoder state's SHA-256 (`5aa23ec5…`, measured here on 23 Dec) is checked after loading; a different pin or hash stops the run.
- **Training rows:** `train_rows` keeps our shards' training split for DiffSeg30k and COCO.
- **Crops:** `CropDataset` gives item `k` fixed by (seed, k): the row, the 512 crop (zero-padded, padding left out of the loss) and the flip. A resume starts at item `start`.
- **Recipe:** BCE; SGD 0.01, momentum 0.9, weight decay 5e-4; poly decay with power 0.9; batch 8; 20,000 iterations; bf16.
- **Inference:** `slide_probs` uses 512 windows with stride 384 at full resolution, with logits averaged where windows overlap.
- **Image label:** the DiffSeg30k paper's 1% rule, descriptive only.
- **Cost check:** `projected_cu` gives the projection the notebook checks.

**Tests:** `tests/test_baselines_deeplab.py` (11, CPU, random encoder). They check:
- the training rows;
- crops fixed by seed and index, and the resume start;
- no mask on padding, and the loss ignoring padding;
- poly lr and the fixed recipe;
- window coverage of a side;
- training steps with stop and resume;
- sliding inference shapes;
- the projection arithmetic and the state hash.

CI installs `segmentation-models-pytorch==0.5.0` so these tests run there.

**Notebook 30** (`make_nb30.py`):
- **Before any GPU work:** caps from 62.33, staged shards and tars.
- **Training:** a resume from `last.pt` (refused if the recipe, shard index, row count or encoder differs).
- **Checkpoints and stops:** `last.pt` every 500 iterations and at the stop; the deadline stop; and the projection check after 200 iterations, which stops if R2's spend so far plus the projected rest passes 15 CU.
- **The model:** `final.pt` once 20,000 iterations are done.
- **Scoring:**
  - P2 (all 2,434) and P3 with per-image logs (notebook 24b's `diagnosis_logged` / `score_logged`);
  - P2 count rows `r2_counts_deeplab_p2.csv` that must pool to the block;
  - P3 records `r2_deeplab_p3.csv`.

**Checks:**
- dry run (fake shards, CPU, 6 tiny iterations, then P2 and P3 scoring and block reuse): passed;
- `make_nb30.py --check`: identical;
- full check with notebooks 24c, 26b and 30.

## PR M: ablation 2's trace-only arm (Tranche 3): the model switch and notebook 26b — 2026-12-23

The ANALYSIS_PLAN amendment of 23 Dec 2026 (T3, cap 11.4 CU from 62.33).

**Code:**
- **`model.branches: trace_only`** in `models/eviground.py`: no `SemanticBranch` (no CLIP, no LoRA), no `BiFusion`, no gate.
  - Z = the trace tokens: the stride-16 trace map pooled to the 16 × 16 grid, as in the full model.
  - The class head's class-token input is the mean of the trace tokens.
  - `param_groups` gives an empty LoRA group.
  - `probe=True` is refused.
- **`MaskDecoder(..., top_in=d)`** in `models/heads.py`: the top layer reads Z alone and both trace laterals are kept. The default `top_in=None` leaves the fused decoder unchanged.
- **Config:** `configs/ablation_trace_only.yaml` = `base.yaml` + `data.context_crop_share: 0.3333` + the switch.
- The trainer docstring names the arm.

**Tests:** `tests/test_ablation_trace_only.py` (12). They check:
- no semantic, fusion or gate, and the laterals kept;
- every other module kept, nothing new;
- forward shapes at 256, 320 and 512, with no gate;
- Z = the trace tokens and the class token = their mean;
- it trains, and the only parameters without a gradient are trace backbone blocks 5–6, exactly the same set as the full model (those stages feed nothing there either);
- an empty LoRA group is accepted by AdamW;
- the checkpoint round trip works with no frozen CLIP (constant hash);
- `predict_tiled` has no gate;
- the probe and token methods are refused;
- the fused decoder is unchanged by `top_in`;
- the config = base + share + switch.

In `test_ablation_semantic_only.py`, the "bad branch name" example changed from `trace_only` (now valid) to `rgb_only`. The full model's bit-identity tests (`test_ablation_semantic_only.py`, `test_models.py`) pass unchanged.

**Notebook 26b** (`make_nb26b.py`) is notebook 26 with only these changes:
- the arm and its file names (`ablation_trace_only_*`);
- the caps (from 62.33);
- the model check: no `semantic` and no `fusion`;
- the dry-run parameter check: trainable = total, because there is no frozen CLIP.

**Checks:**
- dry runs of 26b and of 26 (unchanged) pass;
- generator checks: identical;
- full check with notebooks 24c and 26b.

## PR L: notebook 24c, post-hoc run R1 (NPR and AIDE on raw P1) — 2026-12-23

The ANALYSIS_PLAN amendment of 23 Dec 2026 (R1, cap 2.5 CU from 62.33).

**What `tools/notebooks/make_nb24c.py` does:** it builds the notebook from notebook 24's cells (T1-b, tag v1.0-results) with only these changes:
- The P1 harmonized and P4 blocks are replaced by one P1 **raw** block per model: every image of the frozen P1 subset as it is on disk, scored with `wholeimage.p1_pass` and summarized with `cp4.p1_table`.
- Every output file starts with `r1_` or `block_r1_`, so no notebook 24 file is overwritten. The dry run asserts that no `t1b_`, `block_t1b_` or `fidelity_` file is written.
- R1's caps apply.
- The adapter fidelity check is rerun first on the same 1,000-image sample. Nothing is scored if either model is more than 5 points from its reference.

**Unchanged from notebook 24:** pinned commits and weight hashes, adapters, batch 1, float32.

**Checks:**
- `make_nb24c.py --check`: identical;
- dry run (`EVIGROUND_DRY_RUN=1`, fake world and fake upstream): passed, including the mount-drop retry, the fidelity stop path and the block reuse;
- full check with notebook 24c added.

## PR K: manuscript version 1 frozen; three post-hoc runs pre-registered (docs only) — 2026-12-23

**Why:** the pre-submission audit of 23 Dec 2026 compared every item of RESEARCH_SPEC section 10 with what ran and what the manuscript reports. It found:
- **Gaps in presentation:**
  - raw P1 is not compared, although the adapter check shows NPR and AIDE reproduce their published raw accuracy (88.3 vs 89.35, 86.2 vs 86.88);
  - the published GenImage SD v1.4 baselines are missing;
  - DeepLab v3+ and NFA-ViT are silently absent.
- **Missing tests of the claims:**
  - half of RQ1 (the trace-only arm was never run);
  - a localization baseline trained on the same data.

Dhanush approved three runs: R1 2.5, T3 11.4 and R2 15 CU, counted from 62.33. All manuscript changes wait for version 2, written fresh once every run is reported.

**This PR (no code, no manuscript edit):**
- `paper/v1/`: the manuscript after PR J (main `fbf222e`), byte-identical (checked with `cmp`), with its nine figure PDFs and a README. No PDF, because the `sn-jnl` class is not in the repository.
- ANALYSIS_PLAN amendment of 23 Dec 2026, written before any code or run:
  - R1, T3 and R2 defined exactly: data, recipe, metrics, the T3 Holm family with the three-part rule and its 2 × SD values, and the R2 projection stop;
  - each run labelled post hoc;
  - NFA-ViT, UnivFD and FatFormer "not run" with their reasons;
  - the reporting rule: version 2.
- COMPUTE_PLAN: the three caps (28.9 CU in total).
- Notebook 25 on #163's head `ea02637`: 0 untraced numbers of 369, no secrets, 12 PENDING (author statements only).

**Next, one PR each:** notebook 24c (R1), the trace-only switch with notebook 26b (T3), the DeepLab v3+ module with notebook 30 (R2). Each is already built and dry-run locally.

## PR J: P2 on the other 80% (1,948 images); P5's DiffSeg30k part labelled — 2026-12-23

Why: Codex found on #162 that the Phase C P2 test results include the 486 CP4 development images, and RESEARCH_SPEC's CP4 rule requires the other 80% once a fix is used. Dhanush chose option A, CPU only (ANALYSIS_PLAN amendment of 23 Dec 2026).

**Provenance checks (read-only, before any change):**
- **Dev list:** `cp4_dev_split.json`, written 17 Nov 06:31 UTC. Its uid list recomputes `1e0792a8f474…`, the value in the tag-hashed CP4 gate file (`d920ecab…`). RESEARCH_SPEC revision 175 (the rule) was committed at 10:21 that day, and notebook 11 (the fix) at 15:31.
- **Hashes:** all five per-image files match the tag: `rescore_counts_s{42,123,2026}_p2.csv`, `counts_ablation_semantic_only_s42_p2.csv` (chained via its block) and `t1c_p2_trufor_counts.csv`.
- **Overlap with the 486:** P1 test subset 0, P4 0, P6 0, P6_mllm 0, P6_deletion 0, P5 100 (all in its 500-image DiffSeg30k part).
- **Other choices on the dev images:** only keeping the fix (CP4 record of 18 Nov). Threshold, checkpoint selection and tiling were not chosen on them.

**Sanity check:** on all 2,434 images the same code reproduces every tagged number exactly: the three seeds' IoU and F1 with their CIs, the seed mean and SD, TruFor's metrics and paired differences, and ablation 2's P2 values.

**Old vs new (seed 42 unless stated; 95% image bootstrap, 10,000 resamples, seed 42):**

| P2 | All 2,434 (tagged) | Other 80% (1,948) |
|---|---|---|
| Ours IoU | 0.520 [0.509, 0.532] | 0.523 [0.510, 0.537] |
| Ours F1 | 0.685 [0.674, 0.695] | 0.687 [0.675, 0.699] |
| Ours IoU, three seeds | 0.520 (SD 0.002) | 0.522 (SD 0.002) |
| TruFor IoU | 0.317 [0.299, 0.334] | 0.319 [0.299, 0.339] |
| TruFor F1 | 0.481 [0.460, 0.501] | 0.484 [0.461, 0.507] |
| TruFor image-level edited accuracy | 0.650 [0.631, 0.670] | 0.645 [0.624, 0.666] |
| Ours − TruFor IoU | 0.204 [0.186, 0.221] | 0.204 [0.185, 0.224] |
| Ours − TruFor F1 | 0.204 [0.185, 0.223] | 0.203 [0.182, 0.224] |
| Ablation 2, full − semantic-only, IoU | 0.065 [0.057, 0.072], real | 0.069 [0.061, 0.076], real |
| Ablation 2, full − semantic-only, F1 | 0.058 [0.052, 0.065], real | 0.062 [0.055, 0.069], real |

No verdict changes: ablation 2's P2 results stay "real" with the 2 × SD bar from the 1,948 seeds and with the fixed 15 Dec bar.

**P5 sensitivity:** edited-image recall, unified model, DiffSeg30k part, all 500 images vs the 400 non-dev images (from `p5_unified_seed42.csv`, SHA-256 `bb901c10…`, tag v1.0-results):

| Condition | All 500 | 400 non-dev | Difference |
|---|---|---|---|
| clean | 0.9660 | 0.9675 | +0.0015 |
| JPEG 95 | 0.9640 | 0.9650 | +0.0010 |
| JPEG 75 | 0.9540 | 0.9550 | +0.0010 |
| JPEG 50 | 0.9420 | 0.9500 | +0.0080 |
| resize 0.5 | 0.9000 | 0.9000 | +0.0000 |
| resize 0.75 | 0.9560 | 0.9575 | +0.0015 |
| resize 1.5 | 0.9860 | 0.9850 | −0.0010 |
| blur 1 | 0.9380 | 0.9475 | +0.0095 |
| blur 2 | 0.9220 | 0.9275 | +0.0055 |
| blur 3 | 0.9640 | 0.9625 | −0.0015 |
| noise 5 | 0.9380 | 0.9450 | +0.0070 |
| noise 10 | 0.8440 | 0.8500 | +0.0060 |
| noise 20 | 0.6320 | 0.6425 | +0.0105 |

The largest absolute difference is 0.0105 (noise 20), under the 0.02 stop rule. Pooled IoU is not reconstructed: the file keeps no pixel counts.

**Code:**
- `reporting/p2rest.py` checks the dev list's hash and the counts (2,434 / 486 / 1,948), then re-scores ours, TruFor and ablation 2 with the existing functions.
- New tables `p2_rest` and `ablation2_rest`.
- `results_md.MATRIX_POST_TAG` adds the 1,948 C1 row only when `p2_rest` is written, so notebook 29's line-for-line check against the tagged RESULTS.md still holds.
- `integrity.TABLE_NAMES` gains both tables.
- Notebooks 20 and 29 are regenerated:
  - notebook 29 chains the dev list to the gate file;
  - it draws the localization figure, the confusion panel (b) and ablation panel (a) from the 1,948;
  - its dry run asserts that the dev rows are left out.
- Tests: `tests/test_reporting_p2rest.py` (5): dev-list hash checks, exact counts, the same code on the rest, P1 and P3 unchanged, Holm rerun, tables and the matrix row, PENDING without the dev file.

**Manuscript:** every P2 test number is now on the 1,948: abstract (IoU 0.52), protocol table, §5.2, the BR-Gen comparison, Table 10 (full set as one secondary row), and the localization, confusion and ablation captions. The P5 overlap and recall bound are in the robustness caption and text.

**Runs (Dhanush, CPU, 23 Dec 2026, branch head 15eae77):**
- **Notebook 20** wrote `p2_rest.csv` and `ablation2_rest.csv`. Every value equals the preview above: our three seeds, TruFor and ablation 2, each on 1,948 images.
- **Notebook 29** re-rendered three figures; `figures_manifest.json` records `code_commit` 15eae77 and the dev list chained through the CP4 gate.
  - localization: n = 1,948, 918 AI-base and 1,030 real-base images;
  - confusion panel (b): the edited row sums to 1,948;
  - ablation panel (a): P2 Δ IoU 0.069, F1 0.062.
- **Committed:** `paper/figs/fig_{ablation,confusion,localization}.pdf`.
- **Number trace** (notebook 25's check on the new tables, run locally): 0 untraced of 369 numbers. The open markers are the 12 author-only PENDING items.

## PR I: every marker that can be verified is cleared — 2026-12-23

**Why notebook 25 reads `pass: false`:** it fails while any `\PENDING`, `\UV`, `\CITE` or `\VC` marker remains, even with 0 untraced numbers. This PR clears every marker that can be checked against the repository, the tag or the cited papers: from 20 `\PENDING`, 8 `\UV`, 1 `\CITE` and 1 `\VC` down to 12 `\PENDING`. All 12 are author-only items (email and back matter).

**`\UV` (8 references):**
- CLIP, LoRA, EfficientNet, COCO and "Fake or JPEG?" verified on arXiv and OpenAlex, page numbers included: CLIP 8748–8763, EfficientNet 6105–6114, COCO 740–755.
- Rich Models verified on OpenAlex: 7(3), 868–882; the DOI is added.
- Qwen2.5: the arXiv record lists the Qwen team and named authors, so the entry now reads "Qwen Team: Yang, A., Yang, B., et al.".
- AWQ: the MLSys proceedings record was not found, so the entry cites the verified arXiv version (2306.00978, 2023).

**`\CITE`:** no verifiable source for "provenance metadata is often removed on upload". The candidate found (Phan et al., MMSP 2018) does not state it in its record. The clause is removed, as the marker instructed.

**`\VC` (positioning table):** each row was checked in the paper itself (alphaXiv full text).
- FakeShield: explanation text is GPT-4o, not GPT-4 (Fig. 2, Sec. 3.1, expert proofreading); LLaVA-v1.5 with LoRA.
- ManipShield: GPT-4o drafts accepted or rewritten by annotators (Supp. 10.2); InternVL3.5 with LoRA.
- FakeScope: GPT-4V reasoning steered by human-annotated cue categories and examples (ACoTI, Sec. III), not human-annotated text; full fine-tuning of the language model.
- SIDA: GPT-4o descriptions reviewed by five experts; LISA with LoRA.
- No paper describes a rule-based check of the claims.

The table and the related-work sentence are corrected, and the caption records the check.

**`\PENDING` cleared:**
- Protocol table: rows for P1 and P2 test, P3 BR-Gen, P3b SID-Set, P4 Chameleon and P5, from RESEARCH_SPEC and the tagged tables (P5 levels from `block_timings.json`).
- Implementation table: optimizer and schedule from `configs/base.yaml` and `trainer.py`; hardware and throughput from the efficiency table.
- P1 table: the final configuration's P1 test accuracy from `phase_c_test`.
- Explanation table: 95% image bootstrap intervals for HR-GT and verdict accuracy from the tagged `ablation5` level rows; the point values match. GR and HR-E have no interval in any table, and the caption says so.
- Evidence coverage: an exploratory measure promised as "we will also report" but never computed. The sentence is removed rather than left as a promise.
- Training GPU-hours and report time: no tagged record, so a plain statement replaces the tag.
- Appendix:
  - A.1 gives the exact report prompt, schema and retry text from `prompts.py`;
  - A.2 gives the pre-registered gates and their outcomes from the RESULTS claims matrix;
  - B (per-generator results for the unified model) is not in any table and C (failure-case images) would need dataset pixels, so neither is included.

**Left for the author (12 `\PENDING`):** email, supplementary material, acknowledgements, funding, competing interests, ethics, consent, data availability, materials availability, code availability, author contributions, use of AI tools.

**Checks:**
- No new untraced numbers, and every new number reproduces from the tagged tables.
- No claim words.
- Compile: 0 errors, 0 undefined references; the one overfull box is Table 4 (existing).
- Full check passes.

## PR H: cross-dataset, baseline and cost results written from the existing tables — 2026-12-22

**Text and tables only; no run.** The sources are the nb20 tables on Drive `runs/report/tables/` (read-only): `phase_c_test`, `p3b_postfreeze`, `p4_ours`, `baselines` and `efficiency`. Every source file behind them has its SHA-256 in the tagged `docs/RESULTS.md` (`v1.0-results`, `fc70eed`).

**Hashes rechecked on Drive:**
- `block_p3b_postfreeze.json`: b35d571d9396…
- `block_timings.json`: fb83634ee1ae…
- `cp6_reports_seed42.json`: 1a2e0aa69cee…

**New in the manuscript:**
- **Table `tab:loccross`.** Localization of the unified model against TruFor on P2, P3 BR-Gen (all and unseen methods) and P3b SID-Set:
  - pooled edited IoU and pixel F1 with 95% image bootstrap intervals;
  - paired Δ;
  - pixel AUC as point values, with no comparison drawn (14 Dec amendment).
- **Table `tab:p4base`.** P1 harmonized and P4 Chameleon accuracy at threshold 0.5 for both of our models, NPR and AIDE, with paired Δ. The detection-protocol model is the like-for-like comparison.
- **Table `tab:cost`.** For each model: parameters (total and trainable), GFLOPs per image, and images/s, with hardware, precision and batch:
  - ours: L4, bf16, batches of 32 tiles;
  - NPR and AIDE: L4, fp32, batch 1 (one image per call in `npr.py` and `aide.py`);
  - TruFor: L4, fp32, batch 1, full resolution (`make_nb24b.py`).
- **Text paragraphs.** Cross-dataset localization, Chameleon (reported straight: both models drop from P1; the unified model calls most real images generated, with real recall 0.538), baselines (checkpoint file and upstream commit from `baselines/upstream.py`, released weights not retrained, protocols scored), and cost.

**Post-hoc and post-freeze labels:**
1. P3b (`tab:loccross` and the `fig:confusion` caption): "post-freeze P3b rerun, notebook 17d, run 4 Dec 2026, labelled and not part of the main run". The table values equal `block_p3b_postfreeze.json`, which is hashed in the tag. There is no bootstrap, so these are point values.
2. NPR and AIDE on P5 (`fig:robustness` caption): "post hoc, added after our models' P5 results, ANALYSIS_PLAN amendment of 16 Dec 2026, run 16 Dec 2026". `p5_baselines.json` is hashed in the tag.

**Left out (no tagged source):**
- Training GPU-hours of the final models: only the ledger records them, from session time, and no hashed run record does.
- LLM report-generation time: `cp6_reports_seed42.json` records 0.0 min for the grounded reports in its session (they ran in an earlier session) and 26.15 min for the image baseline only.

Both stay as one Open item (`\PENDING`).

**Also (Codex, on #160, optional):** the limitation now gives the human study's reason: "time and ethics; decided on 16 Dec 2026", as the ANALYSIS_PLAN amendment of 16 Dec records it.

**Checks:**
- Every new number reproduces from the table CSVs at its printed precision; the only exception is the confidence level "95%", which is declared.
- Every new line carries a `% source` comment; no new untraced numbers.
- No claim words.
- Compile: 0 errors, 0 undefined references; the one overfull box is Table 4 (existing).
- No figure changed and no BR-Gen pixels anywhere; the figure and licence lint pass in the full check.
- `\PENDING` goes from 21 to 20.
- Abstract unchanged: no headline claim changes.

## PR G: stale limitations, open items and conclusion brought up to date — 2026-12-22

- **Seeds limitation** (was "Single seed … none carries an interval yet"):
  - only the detection-protocol P1 results and ablation 2's seed spread use three seeds; everything else is seed 42;
  - the 95% bootstrap intervals are over images and leave out seed variation;
  - P1 and P2 development splits were fixed before testing.
  
  Sources: RESULTS.md tables `detection_seeds` and `ablation2`.
- **Not run** (new paragraph; required by the ANALYSIS_PLAN amendment of 16 Dec, "the manuscript states each 'not run' with its reason in the limitations"):
  - ablations 1, 3 and 6 and ablation 2's trace-only arm, with their reasons; the CP9 "every ablation by a paired test" criterion is therefore not met;
  - the insurance-claim set (CP8 failed its drop rule);
  - no human study.
- **Open items:** now lists only what is computed but not yet written into the results: cross-dataset (Chameleon; BR-Gen and SID-Set localization), baselines (NPR, AIDE, TruFor), computational cost. Three-seed, robustness and ablation results are no longer called pending; the figures report them.
- **Conclusion:** the "remaining work" sentence matches the open items, plus the open calibration question.
- **Checks:** compile 0 errors and 0 undefined references; no new untraced numbers; `\PENDING` count unchanged at 21 (two tags replaced by two).

## PR F: case study, human study and the CP9 fragment removed; equations checked — 2026-12-22

- **Removed (Dhanush, 22 Dec):**
  - §5.6, the insurance-claim case study, with the Claims-Edit paragraph and its `\PENDING{CP8 …}`; C4 / P7 and CP8 were not run;
  - §5.7, the human study and its `\PENDING` (Fleiss' κ); CP9 was not run;
  - the leftover `\PENDING{Phase C results: … (CP9); computational cost.}` fragment before the robustness, confusion and ablation figures.
  
  A dated comment marks the place.
- **Sentences that named the removed studies:**
  - the abstract's "Three-class, robustness, ablation, case-study and human-study results are pending" (the figures now report three-class, robustness and ablation results);
  - the contribution sentence "… an insurance-claim case study and a human study are planned";
  - the "Case study independence" limitation;
  - "the human study" and CP9 in "Open items";
  - "the insurance-claim case study" and "a three-rater human study" (and CP8, CP9) in the conclusion;
  - the human-study consent text in the ethics declaration, now `\PENDING{to be supplied by the author}`.
- **Equations E1–E11 (review file, 22 Dec):** all are already in the manuscript from PR #154, each with its `% source:` line:
  - forensic views, fusion with a per-image gate, attention pooling, the loss with ε, λ_seg and λ_att;
  - verifier tolerance with the percentage rule; inference ties;
  - pooled IoU, OM and Miss in counts; EPG as a ratio of means with the Wilcoxon test; token-replacement CC;
  - pooled HR-GT; GR and HR-E on first-pass claims.
  
  E12's Fleiss' κ sentence went with §5.7. The one `\VC` left is the design-comparison table (Related Work), not an equation.
- **Checks:**
  - compile: 0 errors, 0 undefined references;
  - no new untraced numbers (four removed: 10%, 40%, 14%, 0.16, all from the case study);
  - `test_reporting_integrity` and `test_manuscript_constants` pass;
  - full check passes.
- **Code untouched:** the Claims-Edit and CP1 code and its tests stay; only the manuscript changes.

## PR E2, review round: verifier text, E4 check, record display, claim-flow accounting — 2026-12-22

- **Verifier text against `verifier.py`:** rule (c′) and Algorithm 1 are rewritten to match the code:
  - a claim citing an A region must be an attribution claim and must not call that region edited;
  - rule (c) applies to every cited E region;
  - a limitation claim is exempt from "cites at least one identifier" but may not cite an E or A region;
  - an integer equal to a region count passes rule (b);
  - a retry rewrites the whole report.
  
  The verdict check is enforced, at report level: `verify` sets `verdict_error` (`verifier.py:177`), `_needs_retry` retries on it (`:198`), and `_finalize` replaces the verdict with the evidence verdict. The text says so as a report-level check, not as part of rule (c′).
- **E4 check:** E4's `freq_anomaly` equals its `area_pct` (9.76).
  - `area_pct` reproduces exactly from the bundle's region masks for all 5 regions of the record.
  - `freq_anomaly` and `noise_anomaly` need the image's frequency and noise maps, which the bundle does not keep. Notebook 29 cell 5b therefore recomputes bbox, `area_pct`, `freq_anomaly` and `noise_anomaly` for every region of every P6 record from its image (hash-checked P6 tar) and region mask, and writes `runs/figures/region_stats_check.json`.
  - Any difference STOPs, with the number of records, regions and values affected and the impact on the verifier counts (first-pass metrics and final check, verifier rerun) and on HR-GT (boxes changed).
  - New unit test: both anomalies are inside/outside ratios of the maps. A constant map gives 1.0 at any area, so neither follows `area_pct` by construction.
- **Record display:**
  - a rule (b) error on a claim with no identifier reads "cites no identifier, so its numbers cannot be checked" (once);
  - the JSON panel is valid JSON (`json.loads` gives the record back);
  - panel (a) has a key ("grey = predicted edited") and the true edit mask as a contour line (no image; the licence check passes);
  - caption rows give each cited E region's box share inside the true mask.
- **Claim flow:** a new group, "accepted at once, then gone after a retry". Accepted = kept + that group, or STOP. The table leaves out limitation statements, the totals must still equal 2,735 / 482 and 2,707 / 470 or STOP, and the caption gives the 1,500-report totals.
- **Text:** the verifier enforces consistency with the record; against the ground truth it changes wrong claims only from 482 to 470, mostly because 271 are verdicts (detector errors), consistent with ablation 5 (Δ −0.0026). No other sentence claims a larger ground-truth effect: the abstract's and conclusion's comparisons are grounded reports against the image-seeing baseline.
- **New tests (`tests/test_figures.py`, 5):** the anomaly maps; the region check and its correction; valid JSON and the no-ID message; the accepted-then-rewritten accounting; the truth outline and legend with no image.
- **E4 settled here, on the real image (22 Dec 2026, Dhanush: "use whatever you need"):**
  - The P6 tar (1.05 GB) is over the Drive connector's 10 MB limit, so the image and its mask were fetched from BR-Gen on Hugging Face (`clpbc/BR-Gen`, split zip). HTTP range requests read only the central directory (25.7 MB) and the two members.
  - Both hash exactly to the P6 manifest: image `10b55080b694…`, mask `0b20cf84e7c9…`. The P6 manifest is chained to the tag's P6 tar hash.
  - All 5 regions reproduce exactly: bbox, `area_pct`, `freq_anomaly` and `noise_anomaly`, 20 of 20 values. E4's `freq_anomaly` is 9.7606 (mean high-frequency share 0.0562 inside, 0.0058 outside) and its `area_pct` is 9.7611; both round to 9.76. A coincidence, not a bug: no stored value is wrong, so nothing STOPs and no count changes.
  - Notebook 29's cell 5b check of every region of every record stays in place for the next run.
  - The image and mask were deleted from the scratchpad after use; nothing from them is committed.
- **Record example, final:** rendered in this session with matplotlib 3.10.0 (as on Colab), by the same code and the same hash-verified inputs notebook 29 uses: reports file, bundle, the true mask above, and the pool of 39 / 66.
  - Lint and licence check pass; the committed `paper/figs/fig_record_example.pdf` is that render.
  - E1's box is 0.52 inside the true edit mask, so the final report's region claim is right.
- **Claim-flow table:** filled from the 15:26 branch run's `figures.csv` (1,474 images, limitation statements left out):
  - accepted 4,753 (1,220 / 198) = kept 4,749 (1,219 / 198) + then rewritten 4 (1 / 0, the difference);
  - rejected 240 (41 / 13); written in a retry 98 (14 / 1); dropped 74;
  - totals 2,735 / 482 and 2,707 / 470.
- **Compile check:** 0 errors, 0 undefined references, no `\figslot`; the one overfull box is Table 4 (existing). Algorithm 1's one-line tests are single statements.
- **Approval text fixes (no rerun):**
  - Results: "all 4,943 final claims (5,369 with limitation statements)", the same unit as the first pass.
  - Record caption: "in the other 27, no claim cites an E region".
  - Claim-flow caption: the 26 flagged images, checked against the reports file with `claimflow._groups`. They have 96 first-pass claims without limitation statements: 96 accepted at once, 96 kept, 0 rejected, 0 rewritten. So all 240 rejected claims fall in the 1,474 images (4,849 = 4,753 + 96 accepted).
  - Their 3 dropped claims come one each from three reports with two retries. The reports file does not keep them, since `_finalize` stores only their count. In each report the claim rejected in the round before was the limitation statement, and every other claim was kept unchanged. The caption says exactly that, not that the dropped claims are limitation statements.

## PR E2: figures into the manuscript, record example and claim flow (post-hoc inputs) — 2026-12-22

- **Dhanush's decisions (22 Dec 2026):**
  - figures 0–7 approved;
  - the record example and the claim flow use the reports file and notebook 14's bundles post hoc, verified by reproduction (option A);
  - the record-example pool is narrowed to images citing an E region. The first draw had no region: decoder map 0.35% above 0.5.
- **Checked here on the real reports file** (downloaded read-only from Drive; SHA-256 e45d76a4d71ed38a…):
  - `verifier.first_pass_metrics` reproduces all 10 tagged `first_pass_p6` fields; retries 1,088 / 301 / 111 and 77 dropped match;
  - the narrowed rule (seed 42) picks BR-Gen COCO 000000325488 (39 of 66 eligible);
  - on its bundle, the verifier rerun gives the stored checks: 3 passes and the limitation claim's two rule (b) errors;
  - the figure draws lint-clean under matplotlib 3.10.0.
  
  The claim split and the final check need all 1,500 bundles and the P6 masks, so they run in notebook 29 (cell 5b).
- **Claim identity:** a retry rewrites the whole report (over 1,500 reports: 452 rejected first-pass claims, 188 claims written in a retry, 77 dropped, 25 accepted claims gone after a rewrite). The flow is therefore accepted / rejected → kept unchanged / written in a retry, plus the dropped count.
- **Code:**
  - `reporting/claimflow.py`: reproduction, the split, the record checks and the pool;
  - `figselect.record_example`;
  - `msfigures.fig_record_example` and `claim_flow_rows`;
  - `figinputs.Manifest.post_hoc_file` / `post_hoc_files`;
  - a lint exemption for verbatim data text (gid `verbatim`);
  - `figfake.cp6_world`, a dry-run world built by the real verifier and bundle code;
  - notebook 29 cell 5b and the `record_example` draw.
- **Manuscript:**
  - the 7 remaining slots are replaced by figures with captions from the caption rows; the record example goes in the M6 section, and the claim-flow table goes in Grounded explanations;
  - every figure is cited; the per-generator caption now says three seeds;
  - `\figslot` and its macro are gone;
  - the claim-flow table cells are `\PENDING{nb29}` until the run on the branch.
- **New tests (`tests/test_figures.py`, 5):**
  - reproduction and three tamper cases;
  - the split sums to the tagged HR-GT, and an altered total STOPs;
  - the record checks (verifier rerun, numbers, a stale stored check STOPs) and a lint-clean draw without a photo;
  - the verbatim exemption;
  - post-hoc manifest entries.
- **Compile check** (stub class): 0 errors, 0 undefined references, no `\figslot`, 26 pages. Two overfull boxes: Table 4 (existing) and the claim-flow table while its cells are `\PENDING`.
- **Notebook 29 on the branch** (`9762314`, 15:26 UTC, CPU): the three checks passed on the real data. The claim flow on 1,474 images:
  - first pass: accepted 5,101 claims (1,220 checkable, 198 wrong); rejected 444 (41 / 13); verdict 1,474 / 271; total 2,735 / 482;
  - final: kept 5,076 (1,219 / 198); written in a retry 185 (14 / 1); total 2,707 / 470;
  - dropped (unflagged): 74.
  
  The record example is BR-Gen COCO 000000325488, as computed locally. An earlier run (14:00) opened main's notebook cells with the branch code, so it skipped cell 5b; the branch notebook link fixed that.
- **Table and PDFs:** the claim-flow table is filled from `figures.csv`. The 9 data-figure PDFs from that run are committed to `paper/figs/`; no figure prints a dataset photo, and `.gitignore` no longer excludes the record example.
- **Compile check, real figures:** 0 errors, 0 undefined references, no `\figslot`, 30 pages; the one overfull box is Table 4 (existing). A full-graphics build embeds every figure.

## Figure review of the 9 previews: robustness, faithfulness, examples, pixel clearance — 2026-12-22

- **Dhanush's review (nb29 run at 9020c2a):** figures 0 and 2–6 approved. Requested changes:
  - robustness: the unified model's GenImage accuracy if P5 scored it;
  - faithfulness: no dataset photos in (c), named rows, and the per-map-maximum sentence;
  - localization examples: explain the missing prediction column;
  - caption notes for the AIDE gap and for HR-GT on the real and generated sources.
- **Localization examples: removed (pre-declared fallback, not a bug).** All 6 recomputed P2 masks differed from the saved counts on the CPU (18 Dec) and the L4 (21 Dec): `recompute_state.json` and `l4_recompute.json` list 6 of 6 mismatches, a few hundred to a few thousand pixels each.
  - `fig_examples` has no image-only mode now, and notebook 29 leaves the figure out under the fallback (manifest `not_drawn`). An earlier run's examples PDF and preview are deleted.
  - The slot is removed from the manuscript; the localization-breakdown figure carries localization.
- **Claim-flow and record-example:** not drawn. Their slots were removed in #153 (inputs without a hash in the tag).
- **Robustness:** `block_p5_uni.json` holds the DiffSeg30k part only (500 images, 13 conditions), so there is no GenImage line for the unified model. The figure draws one if P5 rows for it exist; otherwise a caption row says so.
  - The AIDE "n/c" caption row gives the logged reason (32 × 32 unfold on a 28 × 37 px input after halving) and the image count read from the table (4,000 on the real data).
- **Faithfulness (c), option A:** the Image column is removed; each row shows the ground-truth tile (full frame) and the 5 maps.
  - Rows are labelled "BR-Gen (background regenerated)" and "SID-Set tampered".
  - Caption rows name each image (BR-Gen, COCO 2017 id 392985; SID-Set tampered_01660), and the per-map-maximum sentence is used verbatim.
  - Row 1's all-white ground truth is a real BR-Gen edit mask: the tile with the largest edited share lies inside the regenerated background.
- **Hallucination:** the source note is worded from the counts. On the real data every wrong claim on a real or generated image is on an image whose verdict is wrong: GenImage 128 of 128, Chameleon 44 of 44, SID-Set real 33 of 33 (computed here from `ablation5_per_image_seed42.csv`).
- **Pixel clearance:**
  - `docs/FIGURE_LICENCES.md` is corrected: the faithfulness grid did print two dataset photos until this change. It gains a "Pixel clearance" table: DiffSeg30k yes; BR-Gen no (licence unknown); SID-Set no (source photos not checked).
  - New lint check `figlint._pixels` reads that table. An image tagged `pixels:<dataset>` needs a cleared dataset, and an untagged colour image STOPs. The examples photos are tagged `diffseg30k`.
- **New tests (`tests/test_figures.py`, 11):**
  - grid rows and no photo;
  - the clearance table;
  - the pixel lint (6 cases: untagged photo, BR-Gen, SID-Set, unknown key, DiffSeg30k, 2-D map);
  - the AIDE note;
  - the unified GenImage line when scored;
  - the verdict note (both wordings);
  - no image-only mode.
- All tests use real-shaped inputs (the two real grid uids). Figures 1 and 7 were checked as images rendered with matplotlib 3.10.0.

## Figure crop and legends: defects in the nb29 previews the lint did not catch — 2026-12-22

- **Dhanush's nb29 run (CPU, main at 2ec89de, 08:25Z):** all 9 figures were written. Reading the previews and PDFs on Drive showed three defects:
  - robustness and hallucination: the right-most x-labels were cut off, in the PDF too ("Gaussian noise σ (0–255 scale", "HR-GT (wrong / checkable claims), 95%");
  - ranking (b): the legend covered the detection curve;
  - per-generator (b) and robustness (a): a dotted reference line ran through the value labels "0.364", "0.347" and "n/c".
- **Cause of the cut labels:** Colab has matplotlib 3.10.0 (read from the PDF metadata). Its tight crop leaves the width of axis labels out. Reproduced here in a scratch venv with 3.10.0, which gives the same 1,356 px preview width as Colab; 3.11 does not show it.
- **Fixes (layout only; no number, rule or caption value changes):**
  - `eviground.plot_style.save` passes every text (titles, axis labels, texts, legends; `layout_artists`) as `bbox_extra_artists`, so the crop holds them under both versions. `figlint.printed_scale` measures the same crop;
  - ranking (b): the legend is placed where it covers the least data (`loc="best"`) on a white background; a fixed corner was not enough, because with the dry run's fake scores the curve runs through the lower right;
  - the value labels and "n/c" sit on a white backing above the reference line.
- **Lint:** a new check, `_legend_over_data`: a legend inside an axes must not cover a plotted series (lines and markers in data coordinates; axhline and axvline reference lines are not checked).
- **New tests (`tests/test_figures.py`, 2):**
  - the save crop holds a long right-most x-label with the 3.10.0 behaviour forced. It fails on the old `save` and passes on the new one;
  - the reliability legend, with the observed shares of the 22 Dec run, does not cover a curve, and the lint flags the old upper-left place.
- All 41 figure tests also pass under matplotlib 3.10.0, and the four changed figures were checked as images rendered with 3.10.0.

## Figure layout for the real data: 3 figures the nb29 lint stopped — 2026-12-22

- **Dhanush's nb29 run (CPU, main after #153):** the figure lint stopped three figures before anything was written, so nothing reached Drive. The fake data in the dry run has short labels and small counts, so the dry run never showed these:
  - ablation: the 2-line row label "Ablation 5: HR-GT…" overlapped the title "vs no verifier (n = 1,474 images)";
  - localization: the share-bin tick labels in panel (c) overlapped;
  - faithfulness: "BR-Gen PASS" overlapped "SID-Set tampered UNINFORMATIVE".
- **Fixes (`reporting/msfigures.py`, layout only; no number, rule or caption value changes):**
  - ablation: the ablation-5 titles take 2 lines (name, then n);
  - localization: (a) and (b) on top and (c) full width below (174 × 125 mm); group names one word a line; share bins as percent ticks (`share_pct`: "5–10%"), with the x label "Edited share of the image, %". Caption keys keep the `share_bin` names;
  - faithfulness: the top row is 1.5 : 1, so panel (a) has room for the verdict under each part.
- **New tests (`tests/test_figures.py`, 4):** each of the three figures, drawn from inputs with the real shapes (n = 1,474 / 486; 2,434 images in the five bins 98 / 159 / 401 / 851 / 925; two editors; an UNINFORMATIVE verdict), lints clean; and the percent ticks. The 3 layout tests fail on the old code with the same messages as the Colab run and pass on the new code. The figures were also checked as images.
- Checks: ruff (src tests reporting tools) clean; pytest 1008 passed; nb29 dry run rc=0.

## PR F: manuscript equations E1–E11 from the 22 Dec review — 2026-12-22

- **Equations rewritten from the code** (`paper/eviground_manuscript.tex`). Each has a `% source: file:function` comment, checked against the code before writing:
  - E1 forensic views (`views.py`): SRM residual on 255 × grey, clipped to ±3 and divided by 3; standardised log-magnitude of the orthonormal 8×8 DCT-II.
  - E2 fusion (`fusion.py`): 2 pre-norm cross-attention layers, 8 heads, both branches reading the previous layer; one scalar gate per image from the mean patch tokens.
  - E3 heads (`heads.py`): attention pooling (new reference b51, Ilse et al. 2018; title, authors and year verified against arXiv:1802.04712, page range left out).
  - E4 loss (`losses.py`, `configs/base.yaml`): λ_seg = 1, λ_att = 0.1, label smoothing 0.05; Dice and attention terms on edited images only.
  - E5 verifier tolerances, with the percentage rule (1 point).
  - E6 tile aggregation (a real–generated tie goes to real).
  - E9 counterfactual consistency: δ = 0.2, 25% token share, 10 random sets.
  - E7 IoU / over-marking / miss: over-marking = FP / all pixels.
  - E8 EPG: ratio of means ≥ 1.5 and a one-sided Wilcoxon test at p < 0.01.
  - E10/E11 GR and HR-E on first-pass claims; HR-GT pooled with the 10% box rule, a missing report counted as one wrong claim, and a no-region claim scored on an empty box.
- **Removed:** both equation `\VC` tags and the human-study / Fleiss sentence. The statistics paragraph now says three seeds for the detection-protocol model (P1) and seed 42 for everything else.
- **Notation and settings:** the notation table gains the gate g and α_p / M̄_p. The settings table gains the loss weights.
- **Number tracing (notebook 25):** the grey weights, ε = 0.05 and the 25% share carry same-line `% source[...]` marks. No number is newly untraced compared with `c0ac01f` (`reporting.integrity.numbers`).
- **New `tests/test_manuscript_constants.py` (16 tests).** They pin the stated constants to the code and the manuscript text:
  - EPG 1.5 / 0.01, with the pass rule on ratio of means;
  - CC 0.2 / 25% / 10;
  - verifier 0.01 / 0.02 / 1 point, with tolerance edge cases;
  - region confidence 0.6;
  - HR-GT 10% box rule at exactly 10 of 100 pixels, and a missing report;
  - loss weights in `base.yaml` equal the `eviground_loss` defaults;
  - every `% source:` comment names an existing file and function;
  - no `\VC` and no Fleiss in Method or Setup.
- **Compile check (sandbox, TeX Live from Ubuntu, pdfLaTeX):**
  - sn-jnl.cls is not in TeX Live, so the build used an `article` stub for the class macros, at a conservative 398 pt text width.
  - Result: 0 errors, 0 undefined references, 24 pages. The pages with equations (1)–(11) were checked as images.
  - One overfull box remains, in Table 4. It is also present in the `c0ac01f` base, and Overleaf showed that table fitting.
  - This check found and fixed one fault: a source comment had swallowed the "An FPN decoder…" sentence.
  - The Overleaf build with sn-jnl remains the final check.
- Checks (full check): ruff (src tests reporting tools) clean; pytest 1004 passed; `repo_audit --history` 0 findings (563 commits, 1,672 blobs); 23 notebook dry runs rc=0.
- Follow-up (#154: Codex 1 × P2, SonarCloud 7 × S9073; all confirmed):
  - Codex: the statistics paragraph claimed three-seed mean ± SD for every P1 result and intervals on every rate, but `tab:detect` / `tab:pergen` are seed 42 and some intervals are still pending. The paragraph now says the three-seed P1 results are mean ± SD, each table and figure states its seeds, and intervals not yet computed are marked.
  - Sonar: the composite `and` assertions in `test_manuscript_constants.py` are split into separate asserts. No test count change.
  - Checks: ruff clean; pytest 1004 passed; nb25 dry run rc=0; same-line source marks unchanged (no newly untraced number); manuscript recompiled with 0 errors.

## PR E2a: figure review of 22 Dec 2026 (seaborn, figure lint, edited-share rule, 3-seed per-generator) — 2026-12-22

- **All 9 figures redrawn with seaborn**, as Dhanush asked on 22 Dec.
  - `plot_style.apply_style` sets the seaborn theme.
  - Every interval comes from the tagged tables or per-image files; seaborn never bootstraps.
  - Bars use `saturation=1`, so the fixed model colours are kept.
- **Changes per figure, following the review:**
  - **Robustness:**
    - detection CI band; NPR and AIDE dashed;
    - "n/c" marks the AIDE resize-0.5 gap;
    - unified edited-image recall shown with IoU.
  - **Ablation:** each panel shows the direction of the difference and the 3-part ablation-2 reading.
  - **Hallucination:** four lettered panels, with n per bar.
  - **Confusion:** heatmaps sharing one colour scale.
  - **Localization:** over-marking is FP / all pixels.
  - **Ranking:** distinct per-generator styles and an AP block.
  - **Faithfulness:**
    - the grid has image and ground-truth columns, a per-row scale and a colourbar;
    - the decoder maps are CP5's: each sigmoid map divided by its own maximum (`cp5._norm_each`; corrected after Codex on #153), so a weak, flat randomized map shows bright everywhere. The caption says so, and one 0-1 scale is used.
  - **Examples:** rows are the IoU thirds, column groups are the base types.
  - **Per-generator:** the P1 test split over seeds 42 / 123 / 2026, mean ± SD (`per_generator_seeds`). It no longer uses the 4 Dec gate check.
  - The claim-flow and record-example slots are removed from the manuscript (their inputs have no SHA-256 in the tag).
- **`reporting/figlint.py`** runs in nb29 cell 6 before each figure is saved. Any problem STOPs that figure, and nothing reaches Drive. It checks for:
  - snake_case or lower-case ai / iou / f1 / p1-p6;
  - text under 7 pt at the printed 84 / 174 mm width;
  - a numeric axis with no label;
  - overlapping tick labels or text boxes;
  - a model colour other than `MODEL_COLOURS`, or two identical legend entries;
  - panel letters other than the expected ones.
- **Edited-share rule** (`figselect.SHARE_RANGE` = 1-90%):
  - The P2 walk skips images outside the range before any licence check, and records the skip.
  - An older `p2_selection.json` is re-walked from its recorded clearances (`cached_clear`). The 17 Dec file is kept, with its hash. The full COCO clearance runs only if the walk reaches an image that was never cleared (`NeedsClearance`).
- **`read_back(load=...)`:** a newly chosen image that the L4 did not score is loaded image-only from the hash-checked P2 tar (the no-prediction fallback).
- **`example_records`** checks and records each shown image: its pixel SHA-256, its shape, and that its mask share equals the counts' `gt_pixels / pixels` to the pixel.
- **Tests:** 6 new; 4 updated for seaborn and the 3-seed per-generator figure. `figfake.p1_csv` now writes harmonized rows too.
- **Simulations on the dry world:**
  - Real 22 Dec sequence: an old selection without the rule, plus an L4 record missing one newly chosen image, then cells 3-7. The selection is redone from the cached clearances, the image is loaded image-only, and all 9 figures draw with lint 0.
  - Failure path: two figure STOPs are reported together, and nothing reaches Drive.
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 986 passed; `repo_audit --history` 0 findings (559 commits, 1,651 blobs); 23 notebook dry runs rc=0. (The ranking AP-text backing was added during the dry runs; `tests/test_figures.py`, ruff and the nb29 dry run passed after it.)
- Follow-up (SonarCloud on #153: 12 new issues, Quality Gate passed). The fixes:
  - Cognitive complexity: `figlint._tick_boxes`, `figselect._pick`, and `msfigures._bare` / `_example_row`.
  - Legend-location constants.
  - `\w` with `re.ASCII` in the snake_case check.
  - Split composite test assertions, and a single raising call per `pytest.raises`.
  
  No behaviour change: all 9 figures still lint 0.
- Follow-up (Codex on #153, 2 × P2, both confirmed):
  - The faithfulness grid caption wrongly said "no per-map normalisation". CP5 divides each decoder map by its maximum. The caption now says so, the grid uses one fixed 0-1 scale, and the colourbar label is "Map ÷ its maximum".
  - An image loaded image-only (not rescored) now gets its own caption row `not_rescored_{i}`, and the fallback note covers that case.
  
  2 new tests.
- Checks before the second follow-up push (full check): ruff (src tests reporting tools) clean; pytest 988 passed; `repo_audit --history` 0 findings (561 commits, 1,667 blobs); 23 notebook dry runs rc=0.
- Follow-up (SonarCloud on #153: 1 cognitive-complexity finding in `fig_examples`): the row labels and the not-rescored note moved into `_example_labels` and `_unscored_caps`. No behaviour change. Checks: ruff clean; pytest 988 passed; nb29 dry run rc=0; all figures lint 0 (only `msfigures.py` changed).
- Checks before the follow-up push (full check): ruff (src tests reporting tools) clean; pytest 986 passed; `repo_audit --history` 0 findings (560 commits, 1,662 blobs); 23 notebook dry runs rc=0.

## Notebook 29 cell 6: per-generator check on exact halves; all figure STOPs reported together — 2026-12-21

- Dhanush's runs on main `c683075`. L4 session (cells 1-5): all 6 P2 counts still differ on the L4 in bf16 (for example TP 149,190 vs 148,375), so the pre-declared fallback applies. `l4_recompute.json` is complete (not stopped, nothing unscored; masks and maps with SHA-256). CPU session: cells 1-5 passed, and cell 5 read the L4 record back. Cell 6 stopped at its first check: `raw biggan: 0.7088 != 0.7087`, `raw wukong: 0.9813 != 0.9812`.
- Cause: the raw accuracies are exact halves (0.70875, 0.98125). The 4 Dec figure printed them with Python's float formatting (0.7087, 0.9812); the check rounded them half up. The gate values are unchanged. `check_per_generator` now accepts a value within half a unit of the printed digit, and a change of 0.00006 is still caught (new test with the two values).
- Cell 6 now tries every figure and reports all failures together, before `figures.csv` or the manifest is written.
- Real-data preflight in Dhanush's CPU session (after cells 1-5, this branch's `msfigures.py`, nothing final written): per-generator check unchanged; all 9 figures draw (caption numbers 23, 32, 46, 79, 30, 32, 21, 28, 17).
- The full CPU read-back sequence (all 6 differing on the CPU and the L4, then cells 3-7) was also simulated on the dry world: read-back passes, and the examples figure is drawn without the prediction columns.
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 981 passed; `repo_audit --history` 0 findings (554 commits, 1,645 blobs); 23 notebook dry runs rc=0.
- Follow-up (Codex on #151, 2 P2): cell 6 now draws to a local stage and moves the PDFs and previews to Drive only when every figure draws; the `cp4_dev` probe lookup is inside `draw`, so a missing row is reported with the other failures. Tested on the dry world with two failing figures: both listed, 7 drawn to the stage, nothing in the Drive folder, no `figures.csv`.
- Checks before the follow-up push (full check): ruff (src tests reporting tools) clean; pytest 981 passed; `repo_audit --history` 0 findings (555 commits, 1,646 blobs); 23 notebook dry runs rc=0.

## Notebook 29: light L4 path for the figure masks — 2026-12-18

- Dhanush's CPU run of notebook 29 (main `ef82699`): cell 4 cleared the real-base images (62 unique matches of 1,287; 3 shown, no fallback). Cell 5 stopped as designed: all 6 P2 masks differ from `rescore_counts_s42_p2.csv` on the CPU in bf16 (for example TP 149,254 vs 148,375). As written, an L4 rerun would also have rebuilt the tables (cell 3, about 45-60 min) inside the cap.
- Light L4 path (Dhanush, 18 Dec 2026). With `RERUN_ON_L4`, cell 3 skips only the table rebuild and still checks every input against the tag. `figrecompute.light_gate` then requires the checkpoint, the P2 / P6 tars and the counts CSV to carry the same SHA-256 in the CPU gate's manifest (whose own SHA-256 is recorded); the images come from it. Cell 5 scores one image at a time (`p2_each`, guard before each) and computes the randomization maps whatever the counts. `write_l4_record` saves the masks (a prediction only where the counts are equal) and the maps with their SHA-256, also on a cap STOP. A differing L4 count STOPs (`stop_on_mismatch`, no tolerance).
- CPU session: cell 5 reads the L4 record back (`read_back`: same inputs and images, file hashes, a finished run). Cell 6 draws from it and records the hardware per output, the L4 record and `prediction_column` in the manifest. Pre-declared fallback: `fig_examples(no_pred=True)` draws image and ground truth only, with a caption row. L4 cap 0.5 CU from cell 2 at 2.74 CU/h (`docs/COMPUTE_PLAN.md`).
- Dry run: light gate pass, tampered input STOP, L4 count mismatch STOP, record and read-back, the fallback, and a changed file STOP on read-back. 5 new tests.
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 980 passed; `repo_audit --history` 0 findings (550 commits, 1,628 blobs); 23 notebook dry runs rc=0.
- Follow-up (SonarCloud on #150: 1 major S6549, 2 critical S3776, 2 minor). `read_back` now opens files only at the notebook's own paths (`L4_READ`); the paths in the L4 record are informational, and each file must carry the SHA-256 the record lists. `read_back` and `fig_examples` are split into helpers with the same output. The notebook uses `dict.fromkeys` and a dict literal.
- Checks before the follow-up push (full check): ruff (src tests reporting tools) clean; pytest 980 passed; `repo_audit --history` 0 findings (551 commits, 1,635 blobs); 23 notebook dry runs rc=0.

## COCO 2014 downloads over https by the S3 path-style address — 2026-12-17

- `reporting/cocomatch.COCO2014`: the 3 official zips (train2014, val2014, annotations) are fetched from `https://s3.amazonaws.com/images.cocodataset.org/...`, the path-style address of the same S3 bucket. `https://images.cocodataset.org` fails certificate verification (the dotted bucket host is not covered by the certificate: Colab `wget` exit 5); the path-style address has a valid certificate. Checked from this session: HTTP 200 for all 3 objects (Content-Length 13,510,573,713, 6,645,013,297 and 252,872,794 bytes), `wget --spider` rc=0. Each zip is still CRC-tested, counted and SHA-256-recorded. This removes the 3 SonarCloud S5332 findings instead of marking them "won't fix".
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 975 passed; `repo_audit --history` 0 findings (548 commits, 1,624 blobs); 23 notebook dry runs rc=0.

## COCO 2014 downloads back to http (notebook 29 cell 4 STOP) — 2026-12-17

- Dhanush's run of notebook 29 (main `847d332`) stopped in cell 4: `wget` exit 5 (SSL verification failure) on `https://images.cocodataset.org/zips/train2014.zip`. As pre-declared (17 Dec), `reporting/cocomatch.COCO2014` goes back to the official http URLs, commented "won't fix: official URL; checksum verified" (each zip is CRC-tested, counted and SHA-256-recorded in the manifest). SonarCloud S5332 on these 3 lines is to be marked "won't fix" with that reason in SonarCloud (needs Dhanush's login).
- Cell 4: a failed download now removes its partial file before stopping, so a rerun of cell 4 starts clean.
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 975 passed; `repo_audit --history` 0 findings (547 commits, 1,620 blobs); 23 notebook dry runs rc=0.

## Manuscript figures: notebook 29, shared plot style, tag-checked inputs (PR E1) — 2026-12-17

- `src/eviground/plot_style.py` (moved from `reporting/` on the CI follow-up, so `eviground.viz` imports it in notebooks 08/09): the manuscript v2 style (Okabe-Ito palette, rcParams, `panel_label`, `save`), plus widths 84 / 174 mm, fixed per-model colours and a PNG preview per PDF. `eviground.viz` now uses it (one style; the seaborn theme is gone).
- `reporting/figinputs.py` (gate): the rebuilt notebook 20 tables must render the tagged `docs/RESULTS.md` line for line; every other input's SHA-256 must be in the tag, directly or chained (ablation 5 per-image CSV; checkpoint, P2 / P6 tars and P6 subset via `block_det_p1` provenance). `reporting/figbuild.py` rebuilds the tables as notebook 20's cell 5.
- `reporting/figselect.py`: seeded (42) image choice per IoU tertile and base type (a failure always shown); 2 edited non-flagged P6 images for the randomization grid.
- `reporting/figrecompute.py`: P2 masks through `runner._edited_record` (CPU bf16 first; exact TP / FP / FN or STOP; L4 bf16 fallback for the differing images only, hardware checked, 0.3 CU cap); CP5's randomization cascade keeping the maps.
- `reporting/msfigures.py`: 9 figures (detection per generator, robustness, ablation, hallucination, confusion, localization, ranking, faithfulness, localization examples) and their caption rows (`figures.csv`, traced by notebook 25: `figures` added to `integrity.TABLE_NAMES`). Per-generator numbers checked equal to the 4 Dec figure (half-up).
- Notebook 29 (generator `make_nb29.py`): gate, recompute, draw, compute record; dry run covers a changed RESULTS line, an untagged file, a changed count, and the 9 PDFs / previews. CI step added.
- Manuscript: human-study and case-study figure slots removed (dated comments); `\figimage` stops the build when an image figure is missing. `docs/FIGURE_LICENCES.md`: DiffSeg30k Apache-2.0 (card), COCO-base question open; submission-bundle checklist.
- `tests/test_figures.py`: 14 tests (style, unchanged numbers, caption values, PENDING STOP, AIDE gap not a point, Holm markers only for ablations 2 / 5, Holm-set n, 2 x 2 detection matrix, pooled CI, seeded choice, manifest good / tampered, exact counts).
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 967 passed; `repo_audit --history` 0 findings (539 commits, 1,567 blobs); 23 notebook dry runs rc=0.
- Follow-up (SonarCloud on #148: 1 blocker S5607, 5 critical S3776 / S1192, 10 major S9073): the notebook 29 balance check no longer compares with None; the hallucination, ranking and faithfulness figures and `figfake.p1_csv` are split into per-panel helpers (same output); one legend-placement constant; composite test asserts split.
- Checks before the follow-up push (full check): ruff (src tests reporting tools) clean; pytest 967 passed; `repo_audit --history` 0 findings (540 commits, 1,586 blobs); 23 notebook dry runs rc=0.
- Follow-up 2 (CI on #148: notebooks 08 / 09 failed with `No module named 'reporting'`, since `eviground.viz` imported the style from the top-level `reporting` package, which is not importable from `notebooks/`): the style moved to `src/eviground/plot_style.py` (outside `TRAIN_CODE_PATHS`). Codex P2: the L4 cap is now checked before each P2 image and each randomization forward pass (`figrecompute.cu_guard` / `guarded`, 1 new test); the CPU pass has no deadline.
- Checks before the follow-up 2 push (full check): ruff (src tests reporting tools) clean; pytest 968 passed; `repo_audit --history` 0 findings (541 commits, 1,592 blobs); 23 notebook dry runs rc=0; notebooks 08 / 09 dry runs rc=0 from `notebooks/`.
- Follow-up 3 (SonarCloud major S5778 on the new guard test): the test now steps the guarded iterator with `next`, so only one call can raise. Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 968 passed; `repo_audit --history` 0 findings (542 commits, 1,600 blobs); 23 notebook dry runs rc=0.
- Follow-up 4 (Dhanush, 17 Dec 2026: keep real-base rows, licence-cleared): `reporting/cocomatch.py` (COCO 2014 match on unedited pixels, 64 / 16 grids, best <= 8.0 MAD and second best >= best + 10.0, else "licence unknown"; CRC / count / SHA-256 of the zips) and `reporting/figlicence.py` (licence allow-list without -ND, Flickr oEmbed author at 1 request/s, 10 s timeout, never retried). `figselect.p2_examples` is now a seeded walk per base type and tertile (uid order, one permutation each, drawn before any check), with the pre-declared extra AI-base draw; `fig_examples` takes per-image attribution and STOPs on a real-base row without one. Notebook 29 gets cell 4 (clearance; selection saved once in `p2_selection.json`, read back on a rerun; COCO deleted at the end; `previews/match_<uid>.png`); later cells renumbered. Dry run: a fake COCO world (`figfake.coco_world`) with -ND photos, duplicates and 404s. `docs/FIGURE_LICENCES.md`: the DiffSeg30k card (Apache-2.0) and paper (CC BY 4.0 for the authors' contributions) differ; both are named. 7 new tests.
- Checks before the follow-up 4 push (full check): ruff (src tests reporting tools) clean; pytest 975 passed; `repo_audit --history` 0 findings (543 commits, 1,602 blobs); 23 notebook dry runs rc=0.
- Follow-up 5 (SonarCloud on 0c72bf5: 2 critical S3776, 6 major S9073): `figselect.p2_examples` and `figfake.coco_world` split into helpers (same walk, same fake world; the fake Flickr URLs now use https); composite test assertions split. The 4 minor S5332 (plain-http COCO download URLs in `cocomatch.COCO2014`) are left as they are: the zips are CRC-, count- and SHA-256-checked. Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 975 passed; `repo_audit --history` 0 findings (544 commits, 1,612 blobs); 23 notebook dry runs rc=0.
- Follow-up 6 (Dhanush, 17 Dec 2026, S5332): the COCO 2014 download URLs (2 zips + annotations) use https. https could not be checked from this session (the host is not in its network allowlist), so notebook 29 cell 4 STOPs with a message if the https download fails; then the URLs go back to http, marked "won't fix: official URL; checksum verified". `flickr_url` values are COCO data stored unchanged (if flagged: "won't fix: data value, not a request target"); the oEmbed request goes to `https://www.flickr.com/services/oembed/`. Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 975 passed; `repo_audit --history` 0 findings (545 commits, 1,616 blobs); 23 notebook dry runs rc=0. (A first full-check attempt hung in pytest at 96 % and was stopped; the rerun passed unchanged.)

## RESULTS.md from the notebook 20 run on `a40b340`; ledger row — 2026-12-17

- `docs/RESULTS.md`: replaced by the Drive file of the notebook 20 run of 17 Dec on main `a40b340` (read-only copy). New against the repo copy: P4 Chameleon claim rows, C4 "not run", and the p4_ours, p5_robustness, cc, ablation2, ablation4 and p5_baselines sections. PENDING values 10 of 88 (efficiency only).
- Checked on Drive: `p5_baselines.tex` has 0 PENDING, and the three AIDE resize_0.5 cells are `--`.
- EXPERIMENT_LOG: ledger row (0.8512 h; 0.06 CU by balance, 64.07 → 64.01).
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 952 passed; `repo_audit --history` 0 findings (538 commits, 1,567 blobs); 22 notebook dry runs rc=0.

## NPR / AIDE P5: a block that raised is a gap, not PENDING; notebook 20 run ledger — 2026-12-17

- `reporting/tables.py`: a P5 block that raised (AIDE `resize_0.5`, RuntimeError) gives `P5B_GAP` (`--`) in its cells instead of PENDING, as decided on 17 Dec (a gap, not filled); a block not yet run stays PENDING. Caption: "1 of 4,000 images has" (singular when one) and "its cells show --". Unit test: no PENDING row in the table for the fake run; plural caption checked. Notebook 20 dry-run assert updated; `make_nb20.py --check` identical; dry run passed.
- EXPERIMENT_LOG: ledger row for the notebook 20 run of 17 Dec (0.8982 h; 0.07 CU by balance, 64.14 → 64.07).
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 952 passed; `repo_audit --history` 0 findings (536 commits, 1,564 blobs); 22 notebook dry runs rc=0.

## Ablation 4 and NPR / AIDE P5 reporting, baseline peak memory, notebook 26 ledger — 2026-12-17

- `reporting/ablation4.py`: reads notebook 27's result and token-deletion CSV; PENDING if the run is incomplete, the CSV's SHA-256 or row count differs from the result's record, or the CSV does not reproduce the verdict's mean AUC of any order within 1e-12 (unit test for each). Paired 95% CIs alpha - Grad-CAM++ and alpha - decoder (descriptive). Checked against the real `ablation4_seed42.json` on Drive (read-only): its keys match what the code reads.
- `reporting/tables.py`: `ablation4` and `p5_baselines` tables and captions; a condition a model did not score is PENDING "not computable (RuntimeError)" for a block that raised (AIDE `resize_0.5`), never filled; NPR / AIDE peak GPU memory rows in `efficiency` (TruFor: not measured) and the method difference from ours in its caption (batch 1 float32 whole image vs batch 32 tiles bf16). Checked against the real `p5_baselines.json` (read-only).
- `reporting/imagesize.py`: the P5 GenImage images' sizes from the P1 test-set tar's headers (read-only; tar size checked against its manifest); unit tests on a fake tar.
- Notebook 20 (generator): the new tables, captions and size count; dry-run asserts for each. `make_nb20.py --check` identical; dry run passed.
- EXPERIMENT_LOG: notebook 26 ledger row (2.7962 h; 7.51 CU by balance, 71.65 → 64.14) and a dated update to the ablation 2 deferral paragraph.
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 952 passed; `repo_audit --history` 0 findings (533 commits, 1,554 blobs); 22 notebook dry runs rc=0.
- Follow-up (SonarCloud on #145: 2 major S1244, 1 major S3358): the notebook 20 dry-run float asserts use `math.isclose`; `tables._row` without nested conditionals (behaviour unchanged, same tests).
- Checks before the follow-up push (full check): ruff (src tests reporting tools) clean; pytest 952 passed; `repo_audit --history` 0 findings (534 commits, 1,558 blobs); 22 notebook dry runs rc=0.

## Ablation 2 reporting (Holm family of 5, three-part rule) — 2026-12-17

- `reporting/stats.py`: `paired_bootstrap_draws` returns the draws with the CI; `paired_bootstrap_diff` calls it and its output is unchanged (unit test). `share_p` = the pre-registered p, min(1, 2 x min(share <= 0, share >= 0)); unit tests for all-positive (0), symmetric (1), ties (counted on both sides) and no draws (error).
- `reporting/ablation2.py`: notebook 26's P1 / P2 / P3 blocks paired with the full model's seed 42 (rows as the Phase C checks accepted them). PENDING as a whole if any block is missing, the hardware label, the full model's checkpoint or a test-set tar differs, the CSV's SHA-256 differs from the block's, the CSV does not recompute the block's headline (within 1e-12), or the images differ; each case has a unit test. On a fake Phase C folder: 5 comparisons in the amendment's order, n 60 / 40 / 40 / 26 / 26 (P3 unseen methods only), Holm p = `stats.holm` of the raw p, verdict = the three-part rule.
- Notebook 20 (generator): `ablation2` table and caption (n per comparison from the data); the dry run asserts PENDING with no notebook 26 blocks. `make_nb20.py --check` identical; dry run passed.
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 941 passed; `repo_audit --history` 0 findings (529 commits, 1,533 blobs); 22 notebook dry runs rc=0.
- Follow-up (SonarCloud on #144: 1 critical S3776, 2 major S9073): `ablation2.run` split into `_pair` (one protocol's pairing; behaviour unchanged, same tests); composite test assertions split.
- Checks before the follow-up push (full check): ruff (src tests reporting tools) clean; pytest 941 passed; `repo_audit --history` 0 findings (530 commits, 1,536 blobs); 22 notebook dry runs rc=0.
- Follow-up (Codex P2 on #144, Dhanush: add the check): the three notebook 26 blocks must name one semantic-only `_provenance.checkpoint` and one `config` (non-empty), otherwise the family is PENDING; unit tests for a differing and a missing checkpoint / config.
- Checks before the second follow-up push (full check): ruff (src tests reporting tools) clean; pytest 943 passed; `repo_audit --history` 0 findings (531 commits, 1,539 blobs); 22 notebook dry runs rc=0.

## Tranche 2 start balance re-based to 71.65; GPU-session cap 17.6 — 2026-12-17

- `make_nb26.py`: `TRANCHE_BALANCE_START` 77.93 → 71.65 (Dhanush, 17 Dec 2026, before any notebook 26 run); notebook regenerated, `--check` identical. With `CU_BALANCE_START = 71.65` cell 3 prints `caps: session 11.4 | tranche 11.4 - spent (71.65 - 71.65) = 11.4 | this session: 11.4 CU` (`phasec.session_cap(11.4, 71.65, 71.65)` = 11.4, checked); with 77.93 it would have been 5.12 CU.
- ANALYSIS_PLAN and COMPUTE_PLAN: dated note (re-base; Tranche 2 cap unchanged at 11.4; GPU-session total cap 17.3 → 17.6, declared before notebook 26). EXPERIMENT_LOG: ledger rows for notebook 27 (0.87 CU), notebook 28's two failed attempts (1.03 CU) and its completed run (4.22 CU).
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 930 passed; `repo_audit --history` 0 findings (527 commits, 1,526 blobs); 22 notebook dry runs rc=0 (notebook 26 included).

## Notebook 28: a per-image log of another code version is moved aside — 2026-12-16

- Rerun of notebook 28 on main `37d35c9` (after #141): all 13 NPR P5 blocks failed in 0.01 min each with `ValueError: p5b_npr_<cond>.jsonl: written for other inputs; move it away to start over`. The first run's per-image logs carry the previous notebook hash in their header, and `wholeimage.ImageLog` refuses to append to a log of other inputs. Nothing was saved for those blocks (a failed block saves nothing), so they run again.
- Fix: `image_log(path, header)` moves a log written for other inputs to `p5b_logs/superseded/<key>.<UTC time>.jsonl` (kept, for the run-1 vs rerun comparison) and starts a new log; a log for the same inputs still resumes. The dry run checks that a log with another `code` value is moved aside with its 3 records kept and a new empty log is started.
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 930 passed; `repo_audit --history` 0 findings (523 commits, 1,517 blobs); 22 notebook dry runs rc=0.
- Follow-up (SonarCloud on #142, 1 critical S1192): the dry run's log path `dry_stop.jsonl` is named once (`_dry_log`).
- Checks before the follow-up push (full check): ruff (src tests reporting tools) clean; pytest 930 passed; `repo_audit --history` 0 findings (525 commits, 1,520 blobs); 22 notebook dry runs rc=0.

## Notebook 28: T1-b check reads T1-b's CSV format — 2026-12-16

- First L4 run (main `6ccb607`): all 13 NPR P5 blocks finished and were saved, then `t1b_check('npr')` raised `KeyError: 'probs'`: T1-b's `t1b_p1h_<model>.csv` stores P(real) in a `p_real` column, while this notebook's CSVs store a `probs` JSON. The dry run never exercised the check (no T1-b CSV in the fake world). Fix: `p_real(row)` reads either format; the dry run now writes a T1-b-format CSV (T1-b's columns) from the clean NPR block and checks that the check compares every real image, passes with no shift and fails with a 1e-3 shift on one image.
- Offline check on the run's files (Drive, read-only): `p5b_npr_clean.csv` vs `t1b_p1h_npr.csv`, 2,000 real images compared, largest |P(real) difference| 2.6285648345947266e-05, within the 1e-4 tolerance.
- The fix changes notebook 28's git hash, which is in every block's provenance, so a rerun scores the NPR blocks again (not reused).
- Checks before the push (full check): ruff (src tests reporting tools) clean; pytest 930 passed; `repo_audit --history` 0 findings (519 commits, 1,511 blobs); 22 notebook dry runs rc=0.
- Follow-up (SonarCloud on #141, 1 major S1244): the dry-run check loops over a boolean `_shifted` instead of comparing a float shift with 0.0.
- Checks before the follow-up push (full check): ruff (src tests reporting tools) clean; pytest 930 passed; `repo_audit --history` 0 findings (520 commits, 1,514 blobs); 22 notebook dry runs rc=0.

## Notebooks 27 (ablation 4, α) and 28 (NPR / AIDE under P5, post hoc; peak memory) — 2026-12-16

- `src/eviground/explain/ablation4.py` (new): α over the tiles, stitched and normalised once by the image maximum, as `gradcam.tiled_map`; per-tile α for randomization (each tile over its maximum, as `cp5._batch_maps`) and `randomization`, which mirrors `cp5.randomization` (same steps, same seeded generator, on a deep copy); `bundle_like` / `token_orders`, which read α as nb15 read the nb14 bundle maps (1/4, float16, `cp5.bundle_tile`, `cp5.token_scores`); `sanity`, the clarification's stop rule (nb15's validity test on the L4 values); `versus_nb15` (L4 − T4 per order). `tests/test_ablation4.py`: 6 tests (one tile = its normalised α; a weak tile keeps its scale after stitching; per-tile normalisation and an untouched model after randomization; token orders equal the bundle path; the stop rule both ways; the L4 − T4 note).
- `tools/notebooks/make_nb27.py` → `notebooks/27_ablation4_alpha.ipynb` (L4): token deletion rerun on the L4 for oracle, random, decoder, Grad-CAM++ (nb14's saved maps) and α on the 300 `P6_deletion` images; STOP if the L4 oracle AUC is not below random; EPG + pixel deletion of α on CP5's 200 edited validation images, read from the Drive shards by offset (no 15.75 GB staging); randomization on CP5's 30 tiles; per-image logs with resume and a deadline before each image; cap 1.0 CU and the 17.3 CU GPU session cap. Dry run: nb15's fake world; the same code on the same hardware reproduces the nb15 stand-in's per-image AUCs exactly (max |diff| 0.0 for oracle, random, decoder, Grad-CAM++); the stop rule fires on 3 images (p < 0.01 is impossible there) and the run goes on; a log written for other inputs is refused; a resumed log is reused.
- `tools/notebooks/make_nb28.py` → `notebooks/28_baselines_p5.ipynb` (L4): NPR then AIDE on the 4,000 GenImage images of the frozen P5 subset (checked intact; levels asserted equal to the pre-registered ones), 13 conditions, one block per (model, condition) with a per-image log (`wholeimage.ImageLog`) and a deadline before each image; peak memory of each model alone on the GPU over 200 clean P1 images, between NPR and AIDE; a clean real-image check against T1-b's CSV (a check, not a result); caps P5 4.6, memory 0.3, GPU session 17.3. Dry run: both models complete 13 conditions; a finished block is reused; the deadline stops a block after 3 images and keeps them; a stopped block saves nothing; a record with one AIDE condition missing reads `complete: aide False` and leaves that condition out; a wrong weights hash and a spent GPU session cap are refused.
- CI: dry runs of notebooks 27 and 28 added; `tests/test_notebook_generators.py` lists both generators; `tools/notebooks/README.md` rows.
- Checks before the push (full check, on main after #139): ruff (src tests reporting tools) clean; pytest 930 passed; `repo_audit --history` 0 findings (514 commits, 1,495 blobs); 22 notebook dry runs rc=0 (the 20 plus 27 and 28).
- Follow-up (SonarCloud on #140, 3 major): notebook 27's exact-reproduction assert reads `max_abs_diff <= 0.0` and notebook 28's dry-run accuracy assert reads `acc >= 1.0` (S1244, no float equality; same meaning, as |diff| >= 0 and acc <= 1); the `# noqa: E731` on notebook 27's `AMP` line no longer carries trailing text (S7632). Both notebooks regenerated by their generators (`--check` identical).
- Checks before the follow-up push (full check): ruff (src tests reporting tools) clean; pytest 930 passed; `repo_audit --history` 0 findings (515 commits, 1,500 blobs); 22 notebook dry runs rc=0.
- Follow-up (Codex P2 ×3 and Sonar minor on #140, approved by Dhanush): notebook 27's log header adds `model_sha256` (`best.pt`) and `nb14_bundles_sha256` (one SHA-256 over the 300 images' nb14 bundle files), so a replaced checkpoint or bundle at the same path makes the old log refused (dry run: a changed seed, model hash or bundle hash is each refused); on the stop rule notebook 27 now saves the stop record and the compute record (with `stopped`) and releases the runtime before it raises (dry run: `stop_run` raises STOP and both records carry the reason); notebook 28's memory blocks share one deadline set by the first (both models within `MEM_CAP`), checked before every image through `until` (dry run: a past deadline stops, a future one passes all); the dry-run stop in notebook 28 uses a named function instead of a generator `.throw` (S7500).
- Checks before the second follow-up push (full check): ruff (src tests reporting tools) clean; pytest 930 passed; `repo_audit --history` 0 findings (516 commits, 1,505 blobs); 22 notebook dry runs rc=0.
- Follow-up (SonarCloud on #140, 1 critical S1192): notebook 27 names its compute file once (`COMPUTE_NAME`, used by the stop path, its dry-run check and the final `session.finish`).
- Checks before the third follow-up push (full check): ruff (src tests reporting tools) clean; pytest 930 passed; `repo_audit --history` 0 findings (517 commits, 1,508 blobs); 22 notebook dry runs rc=0.

## Reporting: our P4, P5 and CC, published FakeShield / SIDA numbers, C4 NOT RUN — 2026-12-16

- `reporting/robustness.py` (new): reads the Phase C main-run blocks `block_p4.json`, `block_p5_det.json`, `block_p5_uni.json` and `block_cc.json`. Each block must match the main run's code hash and hardware, and the P5 blocks must carry the pre-registered levels; otherwise it is PENDING. The per-image CSVs must reproduce each block exactly (P4 through `baselines.ours_p4`; P5 detection: images, accuracy and AP of all 13 conditions; P5 unified: images, edited accuracy and mean per-image F1).
  - 95% CIs (image bootstrap, 10,000 resamples, seed 42): P4 accuracy, P5 detection accuracy, P5 edited accuracy.
  - Point values only: AP, recalls, and the pooled pixel metrics. The main-run P5 CSV keeps per-image IoU and F1 but no TP / FP / FN, so a pooled pixel CI would need a rescore (GPU).
  - CC: counts and share (all, edited images only, flagged masks included as a sensitivity row, per part).
- `reporting/tables.py`: new tables `p4_ours`, `p5_robustness` and `cc` (STATS_BUILDERS). `reporting/results_md.py`: C1 matrix rows for P4 accuracy (both models, with CI); C4 "P7 metrics" now reads **NOT RUN** with the 15 Dec reason. Published sources are listed as "published (no file)".
- `reporting/published.py` (new): SIDA-7B / 13B SID-Set detection (Table 2, p. 7) and SIDA-7B localization (Table 3, p. 7) of arXiv:2412.04292v3, as printed. Model sizes as stated: LISA-7B / 13B with LoRA; FakeShield LLaVA-v1.5-13B with LoRA plus SAM with LoRA (arXiv:2410.02761v4, section 4.1, p. 7). Neither paper prints a parameter count, and FakeShield publishes no SID-Set result.
- Notebook 20 (generator): runs `robustness.run`, writes the four new tables with captions, and in the dry run asserts that the new tables are PENDING without blocks and that the published table is complete.
- Tests: `tests/test_reporting_robustness.py`, 8 tests:
  - reproduction;
  - a changed CSV value → PENDING;
  - other levels → PENDING;
  - other code → PENDING, and mixed code stops;
  - missing blocks;
  - table rows and matrix rows (P4 REPORTED with CI, C4 NOT RUN);
  - published rows.
- Checks before the push (full check, on main after #138): ruff (src tests reporting tools) clean; pytest 921 passed; `repo_audit --history` 0 findings (510 commits, 1,485 blobs); 20 notebook dry runs rc=0.
- Follow-up (SonarCloud on #139, 13 issues, all critical/major): `reporting/published.py` builds the three SIDA-7B localization rows from one generator (S1192, no repeated literals); `results_md.render` moves the per-table source list into `_outputs_section`, and `robustness.run` moves the block check into `_checked` and the dispatch into `_result` (S3776, cognitive complexity); 9 composite asserts in `tests/test_reporting_robustness.py` split (S9073). Outputs unchanged; the robustness tests pass as before.
- Checks before the follow-up push (full check): ruff (src tests reporting tools) clean; pytest 921 passed; `repo_audit --history` 0 findings (510 commits, 1,485 blobs); 20 notebook dry runs rc=0.
- Follow-up (Codex P2 on #139, approved by Dhanush): `robustness.cc` now reads `cc_regions_seed42.csv` through the same hash check as P4 and P5 and recomputes every CC count and share (all, edited images only, with flagged masks, per part) and `images_with_regions` from its rows; a missing CSV, a different hash, or any value that differs from `block_cc.json` makes the CC rows PENDING with the reason. Test fixture now writes the CSV and builds the block with `cc.cc_summary` (as notebook 17 does); new test: missing CSV, one changed `passed`, and two dropped rows are each PENDING.
- Checks before the second follow-up push (full check): ruff (src tests reporting tools) clean; pytest 922 passed; `repo_audit --history` 0 findings (511 commits, 1,490 blobs); 20 notebook dry runs rc=0.

## Scope to submission: dated decisions (docs only) — 2026-12-16

- `docs/ANALYSIS_PLAN.md`: amendment of 16 Dec 2026, filed before any ablation 2, ablation 4 or baseline P5 result. Ablations 1, 3, 6 and ablation 2's trace-only arm (Tranche 3) not run (budget / M7 optional); ablation 2 run as planned and worded as the trace branch's contribution; ablation 4 pre-registered (inference only, CP5 sets and thresholds, descriptive, cap 1.0 CU); CP9 human study not run (section 6 marked); robustness = the pre-registered P5 of Phase C stage B, the 16 Dec robustness spec withdrawn; optional post hoc NPR / AIDE under P5 (cap 1.5 CU) and baseline peak memory (cap 0.3 CU); the 2.22 CU stays unattributed.
- Follow-up commit (16 Dec 2026, Dhanush's decision): NPR and AIDE under P5 both run, notebook cap 4.6 CU (was 1.5), estimates from the T1-b speeds (NPR 0.0074 s, AIDE 0.095 s per image), partial-report rule on a cap stop; GPU session order ablation 4 → NPR P5 → peak memory → AIDE P5 → notebook 26, total cap 17.3 CU.
- Follow-up commit (16 Dec 2026, Dhanush's decision): ablation 4 token deletion rerun on the L4 for every order (saved notebook 14 L4 maps; notebook 15 ran on a T4 and 17b parity failed); paired CIs α − Grad-CAM++ and α − decoder only from the L4 rerun; CP5's notebook 15 record unchanged; STOP if the L4 oracle AUC is not below random.
- `docs/RESEARCH_SPEC.md`: ablations 1, 2 (trace-only arm), 3 and 6 marked "not run". `docs/COMPUTE_PLAN.md`: Tranche 3 marked not run.
- `docs/CHECKPOINTS.md`: CP2 / CP3 "verified by Dhanush"; CP4 records the narrowing decision; CP8 "C4 not run"; CP9 scope.
- Checks before the push (full check): ruff clean; pytest 913 passed; repo_audit --history 0 findings (497 commits, 1,452 blobs); 20 notebook dry runs rc=0.
- Checks before the follow-up push (full check): ruff clean; pytest 913 passed; repo_audit --history 0 findings (505 commits, 1,477 blobs); 20 notebook dry runs rc=0.

## Run: notebook 20 on main `9f39d25` (docs only) — 2026-12-16

- `docs/RESULTS.md` replaced by the notebook 20 output (Drive copy, 13:45 UTC). Its only difference from the previous copy: the six Ablation 5 (CP9) rows, REPORTED, source `ablation5_seed42.json` (4f8bb799a036). PENDING values 9 of 81 (unchanged).
- Ledger: one row in `docs/EXPERIMENT_LOG.md`, 0.06 CU by balance (77.83 → 77.77).
- Checks before the push (full check): ruff clean; pytest 913 passed; repo_audit --history 0 findings (496 commits, 1,452 blobs); 20 notebook dry runs rc=0.

## RESULTS claims matrix: the Ablation 5 (CP9) rows read notebook 18c — 2026-12-16

- `reporting/results_md.py`: the hard-coded empty C2 "Ablation 5 (CP9)" row is replaced by six rows read from the `ablation5` table: for each Holm-family comparison (no verifier and fixed template on P6, LLM shown the image on P6_mllm), the HR-GT difference (grounded final - variant) with its 95% CI, and the Holm p. `CI_ENDS` maps the table's `ci_lo` / `ci_hi` rows; the `*_estimate` rule is unchanged.
- Test (`tests/test_reporting_tables.py`): on the fake Drive the six rows carry notebook 18c's estimates, CIs and Holm p, status REPORTED, source `ablation5_seed42.json`; without the file all six read PENDING.
- RESULTS.md on Drive changes only after notebook 20 is rerun (CPU).
- Checks before the push (full check): ruff clean; pytest 913 passed; repo_audit --history 0 findings (492 commits, 1,446 blobs); 20 notebook dry runs rc=0.
- Review fix (SonarCloud S1192, 2 critical): the two repeated criterion strings are constants `A5_DIFF_RULE` / `A5_HOLM_RULE`; no behaviour change. Checks before the push (full check): ruff clean; pytest 913 passed; repo_audit --history 0 findings (494 commits, 1,449 blobs); 20 notebook dry runs rc=0.

## Runs: notebooks 20b, 18c and 20 on main `9df78ce` (docs only) — 2026-12-16

- Result files read from Drive (read-only). `docs/RESULTS.md` replaced by the notebook 20 output (Drive copy, 09:55 UTC).
- 20b: `efficiency_baseline_flops.json`, errors none.
- 18c: 20 of 20 results reproduced, 0 differences; subset checks passed; n = 1,474 (P6) and 486 (P6_mllm).
- 20: `ablation5` table 0 PENDING; RESULTS PENDING 9 of 81 (was 27 of 79), all baseline peak GPU memory.
- Ledger: three rows in `docs/EXPERIMENT_LOG.md`, CU 0.10 by balance for 18c and 20 together (77.93 → 77.83).
- Open: the RESULTS claims-matrix row "Ablation 5 (CP9)" is hard-coded empty in `reporting/results_md.py`, so it still reads PENDING; left for a separate change.
- Checks before the push (full check): ruff clean; pytest 912 passed; repo_audit --history 0 findings (489 commits, 1,441 blobs); 20 notebook dry runs rc=0. (A first full check stalled in pytest at about 94% and hit its time limit; a verbose rerun passed, 912 in 4 min 35 s, then this full check passed.)

## PR 1b: ablation 5 statistics (notebook 18c) and the notebook 20 ablation5 table — 2026-12-16

Per `docs/ANALYSIS_PLAN.md`, 15 Dec 2026 clarification (merged in #132):
- `reporting/stats.py`: `paired_bootstrap_diff(..., p_value=True)` adds p = (k + 1) / (B + 1) (`bootstrap_p`). The default stays `p_value=False`, and its output was compared byte for byte with main's before the change (plain, clustered and stratified calls): identical. Tests: symmetric draws (p = 1.0), all positive (the floor 1 / 10,001), ties at 0 counted on both sides, the opt-in keeps the interval.
- `src/eviground/explain/ablation5.py`: per-image `verifier.hr_gt_counts`; `pooled(per_image(...))` equals `verifier.hr_gt_summary` (tested with and without flagged masks, and for the image baseline with and without all boxes); `compare` flags a changed count and a rate off by more than 1e-12.
- `reporting/ablation5.py`: the Holm family of 3 (HR-GT; grounded final - variant), the descriptive comparisons and the levels. Each draw pools the counts. Tested: a pooled draw differs from the mean of per-image rates; an image with 0 region claims stays in; n after excluding the flagged mask; Holm p = `stats.holm`; a variant missing an image is refused.
- Notebook 18c (`tools/notebooks/make_nb18c.py`; cells 1 and 3 are notebook 18b's, word for word). The dry run passes: P6_mllm subset and grounded-entry checks; 20 of 20 (set, variant) results reproduce the dry `cp6_analysis` file; one changed count makes the reproduction check STOP; n asserted (P6 5 of 6, P6_mllm 4 of 4 in the dry world); the per-image CSV's SHA-256 is in the result JSON.
- Notebook 20: `ablation5` table (PENDING until notebook 18c has run; rows read by position and checked by id / set / metric, so a reordered file turns PENDING); the caption reads every n from notebook 18c's file and the template bug and its HR-GT from `cp6_analysis`. The 18c dry output read by the table: 250 rows, 0 PENDING. The notebook 20 dry run passes.
- CI: the notebook 18c dry run; `tests/test_notebook_generators.py` and the CPU-metadata test list 18c.
- Checks before the push (full check): ruff clean; pytest 912 passed; repo_audit --history 0 findings (486 commits, 1,433 blobs); 20 notebook dry runs rc=0 (18c added).
- Review fix (SonarCloud S9073, 12 major): split the composite `assert a and b` lines in `tests/test_reporting_ablation5.py`, `test_reporting_stats.py` and `test_reporting_tables.py` into separate asserts; no behaviour change. Checks before the push (full check): ruff clean; pytest 912 passed; repo_audit --history 0 findings (486 commits, 1,434 blobs); 20 notebook dry runs rc=0.
- Review fix (Codex P2, Dhanush approved 16 Dec): notebook 18c cell 3 stops unless each stored subset (P6, P6_mllm) lists every uid once and its stored count and SHA-256 match its list (`subsets.intact`). The dry run injects a repeated uid with a count and hash recomputed over the repeat and asserts the check stops. Checks before the push (full check): ruff clean; pytest 912 passed; repo_audit --history 0 findings (487 commits, 1,438 blobs); 20 notebook dry runs rc=0.

## EXPERIMENT_LOG: ablation 2 deferred (docs only) — 2026-12-16

- Dhanush (16 Dec): notebook 26 is not being run for now; option A (keep the 15 Dec plan, the notebook 20 ablation 2 table stays PENDING, no ANALYSIS_PLAN change). One tracking line added to `docs/EXPERIMENT_LOG.md` (after the Tranche 1 cap), in Dhanush's words: if ablation 2 has not run before the manuscript results freeze, option B is filed.
- No code, notebook or rule changes.
- Checks before the push (full check): ruff clean; pytest 898 passed; repo_audit --history 0 findings (483 commits, 1,431 blobs); 19 notebook dry runs rc=0 (notebook 18c is not on main yet).

## PR 1a: ablation 5 primary metric (ANALYSIS_PLAN clarification, docs only) — 2026-12-15

**Why:** the Tranche 2 amendment reports ablation 5 "with exactly the analysis of section 3" but names no metric. Dhanush (15 Dec): pin HR-GT, the metric notebook 18's header named before it ran (`feeaf6b`, 24 Nov 2026), before any ablation 5 test or code.

**Changes:** `docs/ANALYSIS_PLAN.md`, a new dated amendment: HR-GT primary; Holm family of 3 (grounded final − no verifier on P6, − fixed template on P6, − LLM shown the image on P6_mllm); flagged masks excluded, n computed and stated; image as unit, pooled ratio per resample, p = (k + 1) / (B + 1); sign (negative = grounded better); descriptive rows; the 2 × SD condition does not apply; the limitation (LLM run-to-run variance not measured); written after the CP6 results, no rule changes. No code, notebook or number changes.

**Checked:** the quoted header line is in `notebooks/18_cp6_reports.ipynb` at `feeaf6b` (committed 2026-11-24T17:01:19Z); notebook 18 ran on 25 Nov at `f2fd5b9` (the notebook 18 run entry below; CHECKPOINTS CP6); the 108 claims / 91 reports of the template bug are CHECKPOINTS CP6's.

- Checks before the push (full check): ruff clean; pytest 898 passed; repo_audit --history 0 findings (480 commits, 1,411 blobs); 19 notebook dry runs rc=0.

## PR 4: baseline FLOPs and parameters (notebook 20b, CPU) — 2026-12-15

**Why:** decided on 15 Dec 2026: the efficiency table reports FLOPs per image for every model. The baselines' parameters and FLOPs were PENDING ("not measured in Tranche 1").

**Changes:**
- `reporting/efficiency.py`: `count_call(fn, model, inputs)` (the same `FlopCounterMode` counter as `count`, on any call); `per_image(gflops_per_tile, tiles, images)`; `write_baselines` (the same keep-if-unchanged rule as `write`); `NOT_COUNTED`. `count` now goes through the shared counter; its output on the debug model is byte-identical to main's (compared as sorted JSON against `git archive origin/main reporting`).
- `tools/notebooks/make_nb20b.py` -> `notebooks/20b_baseline_flops.ipynb` (CPU): clones the pinned upstreams on the local disk, checks the weights, builds each model with its adapter's own `build()`, and counts one forward pass on the input that adapter's own `preprocess` makes from a blank image: NPR 1 x 3 x 224 x 224 and AIDE 1 x 5 x 3 x 256 x 256 (per image), TruFor 1 x 3 x 512 x 512 and 1 x 3 x 1024 x 1024 (stated inputs, not per P1 image). A model that fails is listed under `errors` and the others are still written. Writes `runs/report/efficiency_baseline_flops.json`.
- `reporting/inputs.py`: `efficiency_baseline_flops`. `reporting/phase_c_stats.py`: passes the P1 blocks on (`p1_blocks`).
- `reporting/tables.py`: `baseline_flops` (parameters, trainable parameters, GFLOPs and the input per baseline row, PENDING until notebook 20b's file exists); our `gflops_per_image_p1` per version = GFLOPs per tile x the P1 block's `stats.<version>.tiles` / `images` (source and SHA-256: the block); per baseline block, peak memory "not measured (needs GPU)" and the throughput rows as before (its per-block parameter and FLOPs rows are gone).
- Notebook 20 (generator): the efficiency caption names notebook 20b, what is not counted, and the TruFor stated inputs; dry-run asserts updated.
- CI: the notebook 20b dry run. `tools/notebooks/README.md`: its row. Tests: CPU metadata of notebooks 20 and 20b.

**Tests:** a 3 x 3 conv on 1 x 3 x 8 x 8 counts 2 x 8 x 8 x 4 x 3 x 9 FLOPs; a linear layer on a batch of 5 counts 5 times a batch of 1; parameters total / trainable; `per_image` arithmetic and its refusal at 0 images; `write_baselines` keeps the file byte for byte when only the commit changes and states `NOT_COUNTED`; table rows: per-image values from a P1 block, PENDING without the block or without the FLOPs file, baseline rows from the file or PENDING. Notebook 20b dry run: fake upstream repositories and weights (`eviground.baselines.fake`) through the real `build()` paths; a TruFor input that runs out of memory is listed and skipped while the others are written; the rerun keeps the file byte for byte; a wrong weights hash is refused; notebook 20's rows read the file with nothing PENDING.

- Checks before the push: ruff clean; pytest 898 passed; `repo_audit --history` ok, 0 findings (478 commits, 1,394 history blobs); 19 nbmake dry runs rc=0 (the 18 earlier ones and 20b), one at a time after pytest.

## Tranche 2 code: SonarCloud fixes on the JSON parts — 2026-12-15

**Why:** SonarCloud on `5474b64` (#130): S3776 (critical, cognitive complexity 18 > 15) on `phasec.encode_part` and S3358 (major, nested conditional) in `phasec._float_out`.

**Changes:** the numpy branch of `encode_part` moved into `_encode_numpy` (arrays and scalars, the same dtype check); `_float_out` names NaN / inf / -inf with plain `if` statements. Same output for every value; the refusal message for a non-numeric numpy value now reads "numpy value" for arrays and scalars alike (no test matched the old wording).

- Checks before the push: ruff clean; pytest 888 passed; `repo_audit --history` ok, 0 findings (476 commits, 1,392 history blobs); 18 nbmake dry runs rc=0, one at a time after pytest.

## Tranche 2 code: resumable parts as JSON (Codex P2), S7500 — 2026-12-15

**Why:** Codex on #130 (P2): `chunked_score` read its resumable parts with `pickle.load` before the provenance and uid checks, so whoever can edit that Drive folder could run code in the Colab session. Dhanush (15 Dec): switch to JSON with explicit numpy -> Python conversion, dtypes restored on load, NaN / infinity handled explicitly, the checks kept; a resumed part must be bit-identical to a fresh score. Also SonarCloud's minor S7500 in notebook 26.

**Changes:**
- `phasec.encode_part` / `decode_part`: numpy arrays (bool, int, uint, float) as `{dtype, shape, data}` and numpy scalars as `{dtype, v}`, restored with the same dtype; tuples kept; finite floats as JSON numbers (the shortest repr, which reads back as the same double); NaN, inf and -inf as tagged strings, and the file written with `allow_nan=False` (strict JSON); anything else (object or complex arrays, non-string keys, sets, the tag key) raises `TypeError`.
- `chunked_score` writes `part_kkkk.json` and reads it with `json.loads` (no pickle import left in `phasec.py`); the provenance and uid checks are unchanged. Notebook 26's dry run looks for `part_*.json`.
- Notebook 26 (generator): `list(difflib.unified_diff(...))` in place of the comprehension (S7500).

**Tests (new, `tests/test_chunked_parts_json.py`):** every value type (int64 beyond 2^63, -0.0, 5e-324, NaN / inf / -inf as floats, in float32 arrays and as numpy scalars, empty arrays, bool and uint64 arrays, tuples, nesting) comes back bit-identical, from strict JSON; six unsupported values are refused; a part file is strict JSON named `.json`; for P1 (`runner.p1_pass`), P2 (`runner.diagnosis_pass`) and P3 (`phasec.score`) with a deterministic stand-in predictor on notebook 17's dry-run rows: the resumed records (all parts reused, the scorer refuses to run), and their summaries (`cp4.p1_table`, `strip_hist`, `rescore.p2_rows` / `p3_rows`, `runner.p2_summary`, `phasec.p3_summary`) equal the fresh ones bit for bit: same types, dtypes, shapes, float bits; a second independent fresh score equals them too. Check that it can fail: with arrays decoded as float64 in a temporary edit, the type test and the P2 and P3 resume tests fail (P1 records hold no arrays).

- Checks before the push: ruff clean; pytest 888 passed; `repo_audit --history` ok, 0 findings (475 commits, 1,387 history blobs); 18 nbmake dry runs rc=0, one at a time after pytest.

## Tranche 2 code: SonarCloud fixes on #130 — 2026-12-15

**Why:** SonarCloud on #130 (head `e68b2d7`): 2 critical and 13 major maintainability issues, fixed without asking (standing rule); 1 minor (S7500, a set comprehension in notebook 26) left and asked.

**Changes:** notebook 26 (generator): a `CONFIG_YAML` constant for the four `'config.yaml'` literals (S1192). `config.flat_diff`: the flattening moved to module-level `_flatten` / `_flat` (S3776, cognitive complexity 16 > 15); same behaviour and tests. `phasec.chunked_score`: the `noqa` comment's explanation moved to its own line (S7632). Tests: composite assertions split (S9073), one possibly-raising call per `pytest.raises` block (S5778) in `test_ablation_semantic_only.py`, `test_phasec.py`, `test_trainer.py`. The Codex P2 (pickle for resumable parts) was answered on its thread; fixed in the next entry.

- Checks before the push: ruff clean; pytest 877 passed; `repo_audit --history` ok, 0 findings (474 commits, 1,379 history blobs); 18 nbmake dry runs rc=0, one at a time after pytest.

## Tranche 2 code: semantic-only switch, training deadline, chunked scoring, notebook 26 — 2026-12-15

**Why:** Tranche 2 (spec ablation 2, semantic-only, seed 42; cap 11.4 CU by balance from 77.93), defined in the ANALYSIS_PLAN amendment of 15 Dec 2026 and its correction. No GPU run; Dhanush runs notebook 26 after the merge.

**Changes:**
- `models/eviground.py`, `models/heads.py`: `model.branches: fused | semantic_only` (default `fused`; a bad name raises). `semantic_only` builds no `TraceBranch`, no `BiFusion`, no decoder laterals; Z = the semantic patch tokens; the decoder's top layer takes d channels and is upsampled to `ceil(H/8)` and `ceil(H/4)` (`heads.stride_size`) with `fuse8` / `fuse4` alone; no gate in the output. `branch_tokens` / `logits_from_tokens` refuse it.
- `train/trainer.py`: `model.branches` added to the resume check; `predict` / `evaluate` handle a missing gate (`gate_mean` empty); `fit(deadline=...)` stops after the step that passes the deadline, saves `last.pt`, sets `stopped_at_deadline` (in `summary()`).
- `eval/phasec.py`: `chunked_score` scores a block in parts (pickled with uids and provenance; reused only when both match), raises `StopAtCap` before a part that would pass the deadline.
- `configs/ablation_semantic_only.yaml` = `base` + `data.context_crop_share: 0.3333` + `model.branches: semantic_only`.
- `config.py`: `flat_diff(a, b)` (dotted key -> (a, b), `<absent>` for a missing key) and `require_only_diff(a, b, allowed)` (`ValueError` listing every difference unless the diff is exactly `allowed`).
- `tools/notebooks/make_nb26.py` → `notebooks/26_ablation_semantic_only.ipynb` (L4): pre-flight (L4, balance, caps, the full model's blocks name the same tars and checkpoint `48df4d47ee07…`, hashes of its files checked again at the end); training with the deadline (resume from `last.pt`); a descriptive training-health report (A1 not run); **config preflight before any training** (Dhanush, 15 Dec): `eviground_ctx_unified_seed42/config.yaml` (now in `NEEDED`) against the ablation's resolved config, text diff and differing keys printed, the notebook stops unless the only difference is `model.branches` (absent -> `semantic_only`); the same check on the run's saved `config.yaml` after training (replaces the line diff); **the model's total and trainable parameter counts** in every block and in the result file (not in the provenance); then P1 (raw + harmonized), P2, P3 with notebook 17's scoring code via `run_block` + `chunked_score`, writing the P1 CSV and per-image TP / FP / FN / TN for P2 / P3 (notebook 17e's columns). CI dry run added; GPU-metadata and generator tests list it.

**Tests (new):** `tests/test_pre_pr3_training_step.py` (Dhanush, 15 Dec): one fused optimizer step of the debug model (CPU, one thread, fp32, seed 42, unified, the fake-world shards) on the code before the switch (`git archive` of main `1c3a32b` after #129; its `src` and `configs` equal `5b8b46d`) and on this branch, each in its own process: the loss terms, every gradient just before the optimizer step and the trainable weights after it are `torch.equal`, with the same names (fails under `CI` if the commit is missing; CI clones the full history). Check that it can fail: with the old decoder output scaled by 1 + 1e-6 in a temporary copy, 207 of 211 gradients and 141 of 276 trainable weights differ. `tests/test_config.py`: `flat_diff` (changed, missing, list values); `require_only_diff` passes `base` + share 0.3333 against `ablation_semantic_only` with only `model.branches`, stops on `train.epochs`, stops when the allowed difference is missing. `tests/test_ablation_semantic_only.py` (12 tests, 17 cases): default and explicit `fused` identical; `fused` initial weights and state-dict keys equal the pre-switch construction; `stride_size` equals the trace s8 / s4 shapes at 256 / 320 / 512; semantic-only parameters, removed modules, forward shapes, gradients, param groups, `predict_tiled` without a gate, refused methods, the config. `tests/test_trainer.py`: resume with other branches stops; semantic-only smoke run (no gate) resumes; a deadline stops after the step and saves `last.pt` (global step 1); no deadline by default. `tests/test_phasec.py`: `chunked_score` order and stats; deadline stop and resume; rescoring when provenance or uids change.

**Notebook 26 dry run:** the config preflight passes on a stand-in full config (the resolved config without `branches`; diff `+ branches: semantic_only`) and a stand-in with `train.epochs` changed is shown to stop; parameter counts equal a fresh `build_model` (trainable < total) and are in all three blocks; training stops at a passed deadline after one step and resumes to the end; P2 stops after 1 of 2 parts (block file and CSV not written), then resumes reusing that part; P1 (12 images, CSV 16 rows), P2 (3 count rows, 1 real image), P3 (4 count rows) done; counts are integers; a second `run_block` reuses P3; the full model's stand-in files unchanged.

- Checks before the push (on main `1c3a32b` + this PR): ruff clean; pytest 877 passed; `repo_audit --history` ok, 0 findings (475 commits, 1,381 history blobs); 18 nbmake dry runs rc=0 (the 17 earlier ones and 26), one at a time after pytest.

## ANALYSIS_PLAN correction: Tranche 2 seed-42 provenance and training config — 2026-12-15

**Why:** the amendment merged in #128 said the full model's seed-42 checkpoint was trained on `f2d0e1c` (notebook 06) and set the ablation to plain `base.yaml`. Phase C scores `eviground_ctx_unified_seed42/best.pt` (notebook 11, commit `ff36b71`, context-crop share 0.3333). Dhanush chose a docs-only correction before any Tranche 2 code (15 Dec), with three checks first.

**Checks (read-only; Drive files downloaded to the scratchpad, nothing committed):**
1. **Config.** `Paper 1/runs/eviground_ctx_unified_seed42/config.yaml` (SHA-256 `f000df15971f7e00e4fe2c0847e1a651b0c7bf4f1c57719f0d1486218d7dfd7c`) vs `OmegaConf.save(load_config('base', [cache_dir=/content/hf_cache, compute.cu_per_hour=1.7, data.context_crop_share=0.3333]))` on main `5b8b46d`: `diff` empty (byte-identical). With `model.branches=semantic_only` added: one line differs, `branches: semantic_only`. Notebook 11's `OVERRIDES` are exactly those three.
2. **Training path `ff36b71` → `5b8b46d`.** `git diff --quiet` on `src/eviground/train`, `config.py`, `configs/`, models `views`, `semantic`, `trace`, `fusion`, `heads`, data `datasets`, `sampler`, `epoch`, `transforms`, `crops`, `tiles`: unchanged. Changed: `models/eviground.py` (trace-pooling refactor `_trace_tokens`, `branch_tokens`, `logits_from_tokens`, gate mean in `predict_tiled`); `data/pack.py` (optional SHA-256 check while staging); test-set and generation modules not used in training; `pyproject.toml` (scipy dependency, pytest path, ruff ignores). `f2d0e1c` → `ff36b71`: the forward gained only the `probe=True` branch; the `probe=False` path equals `_forward_f2d0e1c` in `tests/test_models.py` line for line, so the bit-identity test covers `ff36b71`.
3. **SDs.** The three run configs `eviground_ctx_unified_seed{42,123,2026}/config.yaml` are byte-identical (`f000df15…`, share 0.3333). The six P2 / P3 blocks (`3ee41c03…`, `5f0ed4ae…`, `8ddd6754…`, `ded49986…`, `b72adb04…`, `829b4d8e…`) all list checkpoints unified s42 `48df4d47…`, s123 `bb2cfab6…`, s2026 `179dfc69…`, src `4030c72…`, L4 bf16. Notebook 17 blob `efece1c…` (first in `774c0a4`) maps `unified_dir(seed)` to `eviground_ctx_unified_seed{seed}`. The P1 SD row reads `block_s{seed}_p1.json` → `table.unified_s{seed}.raw.mean_acc` (`reporting/phase_c_stats.seeds`). All five SDs: context-crop runs, share 0.3333. No SD changes.

**Changes (docs only):** `docs/ANALYSIS_PLAN.md`: a dated correction after the amendment (seed-42 checkpoint, config = `base.yaml` + `data.context_crop_share: 0.3333` + the switch, training-path diff, SD sources); pointers "(corrected below)" on the amendment's config line and its "Trained" and "Code provenance" bullets. The rule, family, SDs, scoring and cap are unchanged.

- Checks before the push (docs only): ruff clean; pytest 848 passed; `repo_audit --history` ok, 0 findings (471 commits, 1,359 history blobs: more than the earlier 691 because the clone was unshallowed to diff `ff36b71` and `f2d0e1c`); 17 nbmake dry runs rc=0, one at a time after pytest.

## ANALYSIS_PLAN amendment: Tranche 2 (ablation 2, semantic-only), C4 not run, baseline efficiency — 2026-12-15

**Why:** Dhanush approved Tranche 2 (cap 11.4 CU, 15 Dec) on condition that the ablation, its pairing and its decision rule are fixed before any code. The spec's "ablation 5" is the LLM-variant comparison (RESEARCH_SPEC section 10), so Tranche 2 is spec ablation 2 (Dhanush, Option A).

**Changes (docs only):**
- `docs/ANALYSIS_PLAN.md`, amendment of 15 Dec 2026:
  - the exact semantic-only model (what is removed, kept, wired and trained);
  - scoring paired with the full model's seed 42 on P1, P2 and P3;
  - the 5-comparison Holm family;
  - the bootstrap p used for Holm;
  - the decision rule (CI excludes 0 and Holm-adjusted p < 0.05, and |diff| > 2 × the 3-seed SD), with the SDs fixed;
  - the `f2d0e1c` provenance of the seed-42 checkpoint and the bit-identity test;
  - C4 not run (21 planning drops + 3 not visible);
  - the baseline efficiency inputs: GFLOPs per image for every model.
- `docs/COMPUTE_PLAN.md`: the Tranche 2 approval and cap, counted from 77.93.

**SDs, checked read-only from Drive:**
- `block_s{42,123,2026}_p2.json` (`3ee41c03…`, `5f0ed4ae…`, `8ddd6754…`) and `_p3.json` (`ded49986…`, `b72adb04…`, `829b4d8e…`), sample SD (n − 1).
- P2 IoU 0.0017545710324183134 and P3 unseen IoU 0.014338679786046618 equal the Phase C `seeds` table (`phase_c_test.csv`, `9b1b9e15…`) exactly. P1 raw mean accuracy SD 0.004699999999999982 is that table's value.
- New: P2 F1 0.0015196908676375772, P3 unseen F1 0.014992673293390116. The 2 × SD values were computed in Python, not by hand.

- Checks before the push (docs only): ruff clean; pytest 848 passed; `repo_audit --history` ok (688 history blobs); 17 nbmake dry runs rc=0, one at a time after pytest.
- Second push (Codex P2 on COMPUTE_PLAN, and Dhanush's wording of the rule, 15 Dec):
  - the rule now reads: plain 95% CI excludes 0 AND Holm-adjusted p < 0.05 AND |diff| > 2 × the 3-seed SD; the plain CI, raw p and Holm p are shown side by side from the same bootstrap distribution;
  - the COMPUTE_PLAN title and status sentence record only decided items (Tranche 2 approved at 11.4 CU from 77.93; Tranche 3 not approved; C4 not run).
  - Checks before the push: ruff clean; pytest 848 passed; `repo_audit --history` ok (688 history blobs); 17 nbmake dry runs rc=0, one at a time after pytest.
- Third push (Dhanush, 15 Dec, before merging):
  - the rule sentence now states every part itself: plain 95% CI excludes 0; Holm-adjusted p < 0.05 with Holm over the 5-comparison family; |diff| > 2 × the 3-seed SD; CI and p from the same bootstrap distribution;
  - COMPUTE_PLAN: the old Tranche 1 cap is annotated "17.6, raised to 21.1 on 9 Dec (TruFor P3/P3b)" in the Tranche 1 heading and the totals table; the two sums built on it are marked "(with the original 17.6)". Nothing deleted or recomputed.
  - Checks before the push: ruff clean; pytest 848 passed; `repo_audit --history` ok (691 history blobs); 17 nbmake dry runs rc=0, one at a time after pytest.

## Notebook 20 run after #126: TruFor P2 values filled — 2026-12-15

**Run:** notebook 20 on main `983e224`, CPU runtime; wall 1.2313 h (`compute_report.json`); **0.10 CU by balance** (78.03 → 77.93, Dhanush); 0.099 by rate. Cell 5 (every bootstrap CI, 10,000 resamples) took most of the wall time, as in earlier runs.

**Checked read-only from Drive `runs/report/`:**
- `RESULTS.md` SHA-256 `6b1f3632b47d107d2c5694784e7be99241e46468eca671c38b42763fdd16eca6`, copied to `docs/RESULTS.md`. Against the previous copy (`0b9b5776…`, 12a6dce) it differs only in: the header line (date, commit); the TruFor P2 sources, now `t1c_p2_trufor_counts.csv` (`7056db23…`) and `block_t1c_trufor_p2_counts.json` (`b183e62f…`) in the baselines and efficiency source lists, in place of run 3's `t1c_p2_trufor.csv` and `block_t1c_trufor_p2.json`; and the line "PENDING values: 10 of 116." is gone.
- `tables/baselines.csv` (`a6dd4431…`): 116 values, 0 PENDING. The 10 formerly PENDING values (TruFor P2 IoU and F1 CIs; ours − TruFor IoU and F1 estimate and CI) and the image-accuracy rows equal the preview in the entry below to every digit. Spot check of unchanged rows: NPR P1 harmonized 0.7586499999999999 [0.75305, 0.76410125], AIDE P1 harmonized 0.60745 [0.60405, 0.61085], as on 14 Dec.
- `tables/efficiency.csv` (`e72e93d1…`): the TruFor (P2) row now reads the rerun block: 2,434 images, 966.8 s, 2.52 images/s, not resumed (16.11 min, as verified for the run). The P3 and P3b rows still read `block_t1c_trufor_p3.json` and `block_t1c_trufor_p3b.json` (Drive keeps no downloadable older revision, so the rest was not compared value by value).

- Checks before the push (docs only): ruff clean; pytest 848 passed; `repo_audit --history` ok (685 history blobs); 17 nbmake dry runs rc=0, one at a time after pytest.

## Reporting: TruFor P2 CIs and paired pixel differences from the 24b rerun counts — 2026-12-15

**Why:** step 4 of the Tranche 1 addendum (Dhanush, 15 Dec). The 24b P2 rerun (main `67744b1`, L4, 78.77 → 78.03 = 0.74 CU by balance) finished in one session and passed the pre-registered stop rule: pooled IoU 0.31662559647909677, run 3 0.31662559647909677, |diff| 0.0 ≤ 0.005. All 44 P2 values of its block equal run 3's exactly; 2,434 / 2,434 scored, size and OOM skips 0; its CSV (`7056db23…`) is the block's `csv_sha256` and pools to its IoU, F1, pixel accuracy, FP and FN shares exactly.

**Changes:**
- `reporting/baselines.py`: TruFor's P2 block is now `block_t1c_trufor_p2_counts.json` (`P2_COUNTS_BLOCK`; run 3's `block_t1c_trufor_p2.json` is not read). `trufor_p2` reads its counts CSV (SHA-256 as the block records), requires it to recompute the block's image count, image-level edited accuracy and pooled IoU / F1, then gives each of the three a 95% bootstrap CI (image unit, 10,000 resamples, seed 42) and ours − TruFor on the same images (our `rescore_counts_s42_p2.csv`, n scored / N from the block's coverage). A scored image missing from our rows makes the pairs PENDING. `P2_PIXELS_PENDING` removed; the P2 AUC label now says "point values only".
- Notebook 20 caption (through `tools/notebooks/make_nb20.py`): the two-tree note is replaced by the provenance note "P2 rerun with per-image pixel counts on src 367964a, the same scoring code as P3 and P3b" (P3 / P3b: runs 4 and 5, src 31e00a5); the "no CI, run 3" sentence is replaced by "TruFor P2 is paired on image-level edited accuracy and pooled IoU and F1".

**Preview on the real files** (read-only copies from Drive; notebook 20 makes the reported numbers): TruFor P2, 2,434 images: IoU 0.31662559647909677 [0.2990851070859924, 0.3343501689989423], F1 0.48096527566502256 [0.4604549855169227, 0.5011430683889708], image accuracy 0.6503697617091208 [0.6314708299096138, 0.6696795398520953]. Ours (unified, seed 42) − TruFor on the same 2,434 images: IoU 0.20374710827623194 [0.1864383867651636, 0.22101235093682883], F1 0.20356780379337447 [0.18469008081665456, 0.22280724768313173], image accuracy 0.32826622843056696 [0.30895645028759244, 0.34716516023007393].

**Tests** in `tests/test_reporting_baselines.py`: the fake P2 world now writes the rerun's block and count rows; new tests: P2 CIs and pairs computed from the counts (paired estimate = ours − TruFor pooled on the same images), counts that do not pool to the block → PENDING, a scored image missing from our rows → pairs PENDING, run 3's block is not read; the tables test now expects no PENDING baseline row.

- Checks before the push: ruff clean; pytest 848 passed (845 − 1 replaced + 4 new); `repo_audit --history` ok (677 history blobs); 17 nbmake dry runs rc=0, one at a time after pytest; `make_nb20.py --check` and `make_nb24b.py --check` identical.

## Notebook 24b: TruFor P2 rerun saves per-image pixel counts (Tranche 1 addendum) — 2026-12-15

**Why:** Dhanush approved (15 Dec) a TruFor P2 rerun, cap 1.5 CU by balance, recorded in `docs/COMPUTE_PLAN.md` before the run. Run 3 scored P2 but its CSV kept only uid, base type, labels and p_edited, so the P2 pooled IoU and F1 have no CI and no paired difference (10 PENDING values in RESULTS).

**Scoring code, recorded before the run** (pre-registration wording corrected by Dhanush: "same scoring code as P3/P3b", not "same code tree"):
- P3 and P3b (runs 4 and 5, main `f686288`) were scored with `src` tree `31e00a5ba88bc946be4e769796a7ddb55bdf8f2b` and `configs` `f5559a6e50812154c951cf1ef5f491d840c4a5ae` (their block provenance on Drive).
- This PR's tree: `src` `367964a414d6cde95f3a43aab5bb443d937ba431` (first commit `ad31de7…`, unchanged `src`; the later commits add the logged P2 pass below), `configs` `f5559a6…` (unchanged).
- `git diff 31e00a5 ad31de7` (src): only `eviground/eval/phasec.py`, 50 insertions and 12 deletions, all in the throughput bookkeeping of `run_block` (#118: images per second counts only this session's images). Zero diff lines in the TruFor scoring path: `baselines/trufor.py` (adapter), `baselines/upstream.py` (pins, weights), `baselines/wholeimage.py` (preprocessing, passes), `baselines/budget.py` (size filter), `eval/tiled.py` (pixel metric, threshold 0.5), `eval/runner.py` (`p2_summary`), `eval/testsets.py`, `data/` (decoding), `eval/rescore.py` (the counts writer `p2_rows`).
- Second commit (Codex P2 finding on #125, Dhanush's choice): `git diff 31e00a5 367964a` (src) adds `eviground/baselines/wholeimage.py`: 76 insertions, 5 deletions, all in the per-image log, not in scoring. New `diagnosis_logged` = the `diagnosis_pass` loop (same `keep` filter, same `runner._edited_record(..., ceilings=False, sweep=False)` / `runner._real_record`, same predictor call and map-shape check) with `score_logged`'s log, deadline and out-of-memory handling; `_restore_hists` also restores the histograms under `heads` (P2 records) on reload. `diagnosis_pass`, `score_logged`, `_record`, `mask_record`, the adapter, size filter, metric and threshold are unchanged.
- So only the counts writer path, the per-image log and the P2-only notebook path differ. (Run 3's P2 used `src` `7738ddd…`, an older tree; that is the two-tree note this rerun removes.)

**Notebook 24b** (changed only through `tools/notebooks/make_nb24b.py`):
- P2 only: TruFor scores the P2 images within the run 4 pixel limit (`trufor_pixel_limit.json`, reused, measured on the L4) and writes one row per edited image through `rescore.p2_rows` (integer tp, fp, fn, tn, pixels, gt_pixels, held-out-editor counts, label), the columns of our own `rescore_counts_s42_p2.csv`, to `t1c_p2_trufor_counts.csv` in a new block `block_t1c_trufor_p2_counts.json`. The block asserts that the rows' summed counts give its pooled ratios exactly.
- The size filter is applied to P2 and its skips are printed and saved as n / N (expected 0).
- The stop rule is printed and saved (`stop_rule` in `t1c_trufor_p2_counts.json`): |IoU − 0.31662559647909677| ≤ 0.005, else STOP.
- P3 and P3b blocks are loaded read only (not rerun); `t1c_trufor.json`, `t1c_trufor_paired.json` and run 3's `block_t1c_trufor_p2.json` are never written. The P3/P3b pairing cell runs only in the dry run.
- Caps: 1.5 CU counted from 78.77, the 11.4 CU session cap; estimate 1.4 CU by rate: the P2 block 1.0 (was 0.8; run 3's P2 block took 15.96 min = 0.73 CU at 2.74 CU/h), so it starts only if setup used at most 0.5 CU, plus 0.4 setup.
- In-block stop (Codex P2 finding on #125, Dhanush 15 Dec 2026: "(b) and the in-block deadline"): the P2 block uses the deadline of P3 and P3b (run 4), `T0 + (CAP − 0.15) / RATE`, checked before each image; every finished image is kept in `t1c_p2_trufor_images.jsonl` and a later session resumes from it. A stopped block is incomplete: no block file, no CSV, `stop_rule` = `{'within': None, 'complete': False, 'scored': n, 'total': N, ...}`, and the P2 values stay PENDING until it finishes.
- Dry run: builds the P3 and P3b stand-in blocks with the same code (including the stop-after-one-image resume), keeps them, stops P2 after one image (status stopped, 1 image in the log, no block file, no CSV) and resumes it (3 more images scored, 1 kept), scores P2 (4 rows, 4 kept, 0 skipped), reads the counts CSV back and checks it pools exactly to the block, and checks the stop rule and that no earlier result file is written.

**Test** in `tests/test_baselines.py`: TruFor P2 records from `wholeimage.diagnosis_pass` go through `rescore.p2_rows`; each count is an integer equal to the image's mask record, and the rows read back from a CSV give `runner.p2_summary`'s pooled IoU, F1 and the other ratios exactly (a non-degenerate case with TP, FP and FN). Two more for the in-block stop: `diagnosis_logged` stops at `should_stop` with the finished images kept, resumes without rescoring them, and the resumed records, `p2_rows` and `p2_summary` equal one uninterrupted `diagnosis_pass` exactly (histograms reloaded as int64); an out-of-memory image is logged as skipped with its size and the pass goes on. The incomplete path of cell 6 was also run by hand on the dry-run outputs with the deadline already passed: status stopped, 0 / 4 scored, `within` None.

**Updated tests** in `tests/test_notebook_gpu_metadata.py`: 24b's caps are now the addendum's (`TRANCHE_BALANCE_START = 78.77`, `TRANCHE_CAP = 1.5`, `NOTEBOOK_CAP = 1.5`; were 99.14, 21.1 and 3.5 for runs 4 and 5). New checks: P2 rows through `rescore.p2_rows`, only P2 images within the pixel limit scored, the new result and block names, the stop-rule constants, P3 / P3b kept with no `block(...)` call in the real session, and the pairing cell only in the dry run; then the logged P2 call with `should_stop=stop or STOP`, the per-image log name, EST 1.0 and no `wholeimage.diagnosis_pass(` call left.

- Checks before the push: ruff clean; pytest 843 passed (842 + 1 new); `repo_audit --history` ok (663 history blobs); 17 nbmake dry runs rc=0, one at a time after pytest (24b runs the P2-only path); `make_nb24b.py --check` and `make_nb20.py --check` identical.
- Third commit (SonarCloud: 1 critical cognitive-complexity issue in `diagnosis_logged`, 5 major composite assertions in the new tests, fixed without asking per the review rule): the per-image record and the kind split moved into `_diagnosis_record` / `_split_kinds` / `_is_edited` (same record helpers, same map-shape check); the composite assertions split.
- Checks before the second push (in-block stop): ruff clean; pytest 845 passed (843 + 2 new); `repo_audit --history` ok (674 history blobs, 193 commits); 17 nbmake dry runs rc=0, one at a time after pytest (24b stops P2 after one image and resumes); `make_nb24b.py --check` identical.
- Checks before the third push (Sonar fixes): ruff clean; pytest 845 passed; `repo_audit --history` ok (674 history blobs); 17 nbmake dry runs rc=0, one at a time after pytest; `make_nb24b.py --check` identical.

## Generator for notebook 24b rebuilt; `nbgen` takes notebook metadata — 2026-12-15

**Why:** Dhanush approved (15 Dec) a TruFor P2 rerun (Tranche 1 addendum, cap 1.5 CU). Notebook 24b had no generator, so by the generator rule it is rebuilt first, byte for byte, before any cell changes (the per-image counts come in the next PR).

**Change:**
- `tools/notebooks/nbgen.py`: `render(cells, metadata=None)` and `main(..., metadata=None)`. `None` keeps the default `METADATA`, so notebook 20 is unchanged.
- `tools/notebooks/make_nb24b.py`: new, built from `notebooks/24b_trufor.ipynb` at main `c3b47b1`: 9 cells (c00 markdown, c01–c08 code) with their ids, and the notebook's metadata (`accelerator: GPU`, `colab.gpuType: L4`). No cell changed; `notebooks/24b_trufor.ipynb` is not modified.
- `tools/notebooks/README.md`: table row for 24b.

**Tests** in `tests/test_notebook_generators.py`:
- The byte-identity test now covers `make_nb24b.py` (`--check`: identical), and `test_there_are_generators` requires both generators.
- `render` writes the given metadata, and without it writes the default (unchanged output).
- The committed 24b notebook asks for an L4 GPU.

- Checks before the push: ruff clean; pytest 842 passed (839 + 3 new); `repo_audit --history` ok (655 history blobs); 17 nbmake dry runs rc=0, one at a time after pytest; `make_nb24b.py --check` and `make_nb20.py --check` identical.

## Notebook 20 run after #122: FLOPs file kept — 2026-12-15

Run on main `3617eb0`, CPU, by Dhanush. The balance went 78.83 → 78.77, so 0.06 CU by balance. Checked read-only from Drive.

- **`runs/report/efficiency_flops.json` kept:** SHA-256 `5049193b32528e729d91d505f46ea7af47792d69e4cb52bac70436aa89530d6b`, the same as before the run and as cited in `docs/RESULTS.md`. Its Drive modified time is still 2026-12-14 17:49 UTC, and it still carries `git_commit` 12a6dce and `utc` 2026-12-14T17:49:36+00:00. This confirms the #122 fix on real data.
- **RESULTS.md:** the Drive copy (written 2026-12-15T08:15:43+00:00, commit 3617eb0) differs from `docs/RESULTS.md` only in line 3, the header (run time and commit). All other lines, including the efficiency source row, are byte-identical.
  - `docs/RESULTS.md` (repo, from the 12a6dce run): SHA-256 `0b9b5776d5b31627bae009cc3717dca7035f9c62b436d8a08bea7a08c33a12b7`.
  - Drive RESULTS.md (this run): SHA-256 `7e51943b9dcdb1ba1fab5f272bad93be3a95fb62e962374bc2f03816bf3847d5`.
  - The Drive header is newer than `docs/RESULTS.md`, with identical content; `docs/RESULTS.md` is left unchanged (Dhanush, 15 Dec).
- Checks before the push: ruff clean; pytest 839 passed; `repo_audit --history` ok (653 history blobs); 17 nbmake dry runs rc=0, one at a time after pytest.

## `efficiency_flops.json` rewritten only when its values change — 2026-12-15

**Why:** notebook 20 cell 4 calls `reporting.efficiency.write` on every run. Each call wrote a new `utc` and `git_commit`, so the file's SHA-256 in `docs/RESULTS.md` changed on every rerun even with identical values (#121: `f0f4928d…` → `5049193b…`). Logged as deferred in #121 and fixed on Dhanush's request (option A, 15 Dec).

**Change:** in `reporting/efficiency.py`, `write` keeps the existing file byte for byte when every field except `PROVENANCE = ("utc", "git_commit")` is exactly equal (parsed JSON, no tolerance).
- Otherwise it rewrites the file.
- A missing or unreadable file is written.
- A kept file's `utc` and `git_commit` name the run that wrote those values.
- Notebook 20 is unchanged (`make_nb20.py --check`: identical).

**Tests** in `tests/test_reporting_efficiency.py`:
- **Identical values, later commit:** the file bytes are unchanged and `git_commit` is still the first one. This test failed on main `844ff92` (`write` always rewrote) and passes now.
- **`gflops_per_tile` changed in its last digit** (165.511734272 → 165.511734273): the file is rewritten with the new commit.
- **Missing file:** it is written.
- **Corrupt file:** it is rewritten.

**Expected on the next notebook-20 run** with unchanged values: the efficiency source row keeps SHA-256 `5049193b…` (the Drive file from the 12a6dce run).

- Checks before the push: ruff clean; pytest 839 passed (835 + 4 new); `repo_audit --history` ok (650 history blobs); 17 nbmake dry runs rc=0, one at a time after pytest; `make_nb20.py --check` identical.

## Notebook 20 run after #120: `docs/RESULTS.md` copied, Tranche 1 closed — 2026-12-14

Run on main `12a6dce`, CPU, by Dhanush. The balance went 78.86 → 78.83, so 0.03 CU by balance.

The new `RESULTS.md` was read from Drive (read-only). SHA-256 `0b9b5776d5b31627bae009cc3717dca7035f9c62b436d8a08bea7a08c33a12b7`, 186 lines; the old file was `140d8eca3eed…`, 143 lines.

**Section comparison** (a scratchpad script that splits the file on `### ` headings and compares sections and lines):
- **Added sections:** `### baselines` and `### Adapter fidelity checks, not results`. No section was removed.
- **Unchanged:** every other section, byte for byte, except the 3 lines below. Dhanush accepted these 3 lines (14 Dec):
  1. **Preamble header line.** "Generated by notebook 20 (2026-12-09T07:43:11+00:00, commit 8b0a927)" became "(2026-12-14T18:27:19+00:00, commit 12a6dce)". It changes on every run.
  2. **Efficiency source row `runs/report/efficiency_flops.json`.** Its SHA-256 went `f0f4928d…` → `5049193b…` because notebook 20 cell 4 rewrites the file on every run with `utc` and `git_commit`. Its 8 values are unchanged in `tables/efficiency.csv` on Drive: `params_total` 322706209, `params_trainable` 19526433, `gflops_per_tile` 165.511734272 and `flops_per_tile` 165511734272, the same for the unified and detection models.
  3. **Efficiency row `tranche1_baseline_timings | 12 values | PENDING`.** It is replaced by 9 baseline block rows of 7 values each (the #120 design). The section's PENDING line follows: "12 of 28" → "27 of 79".
     - The old 12 were 3 baselines (NPR, AIDE, TruFor) × `params_total`, `gflops_per_tile`, `images_per_s`, `peak_gpu_memory_gb`.
     - The new 63 are 9 blocks (NPR and AIDE: fidelity, P1h, P4; TruFor: P2, P3, P3b) × 7. Of these, 36 are measured (images, seconds, `images_per_s`, resumed) and 27 are PENDING (params, GFLOPs, peak memory for each block: "not measured in Tranche 1").
     - Total: 16 ours + 63 = 79.

**Every value still PENDING, with its reason:**
- efficiency: the 27 above;
- baselines: 10 of 116, the TruFor P2 pooled IoU / F1 CI bounds (4) and the paired estimate, lo and hi for both (6), all "no per-image pixel data saved, run 3";
- adapter_checks: 0;
- every earlier section: unchanged.

**Spot-check against the 500-resample validation of #120** (now 10,000 resamples):
- NPR P1 harmonized 0.75865 [0.75305, 0.76410]; NPR P4 0.6156 [0.6026, 0.6290]; paired: unified 0.1048, detection 0.0638.
- AIDE P1 harmonized 0.60745 [0.60405, 0.61085]; AIDE P4 0.5692 [0.5554, 0.5828].
- TruFor P2 image accuracy 0.6504 [0.6315, 0.6697], paired 0.3283 [0.3090, 0.3472].
- Adapter checks: NPR −1.0371 and AIDE −0.7065 points, both pass, sample hash `bfd9390d…`.
- Only TruFor P3b is a resumed run (1.42 img/s).

**Paths tested only on fakes in #120 now run on the real files:**
- The TruFor P3 rows are computed (5995 / 6000 scored, pooled IoU 0.1881), so the P3 log passed the `all` and `unseen_methods` checks.
- The TruFor P3b pixel pairs are computed, not PENDING, so the recovered 17d counts reproduced exactly.
- The P3b pixel rows read "test, tampered pixel images 1874 / 5999 scored".

**Other files in this PR:**
- `docs/EXPERIMENT_LOG.md`: a ledger row (0.03 by balance; balance 78.83).
- `docs/COMPUTE_PLAN.md`: "Tranche 1 closed (14 Dec 2026): 99.14 → 78.86 = 20.28 CU by balance, of the 21.1 CU cap".

**Deferred** (a later notebook-20 PR through `make_nb20.py`, on request): `efficiency_flops.json` should be rewritten only when its values change, or RESULTS should cite a hash of its values. This stops the false SHA diff on every rerun.

- Checks before the push: ruff `check src tests reporting tools` all checks passed; pytest 835 passed; `repo_audit --history` `"ok": true` (646 history blobs); 17 notebook dry runs (one at a time, after pytest) all passed.

## Tranche 1 baselines in notebook 20: `baselines` and `adapter_checks` tables — 2026-12-14

Reporting only, no gate (ANALYSIS_PLAN amendment of 14 Dec 2026, written before the table code). CPU only;
no GPU run, no Drive write.

- `reporting/baselines.py`: named blocks only (`block_t1b_{npr,aide}_{fidelity,p1h,p4}.json`,
  `block_t1c_trufor_{p2,p3,p3b}.json`). Each block counts only if its CSV has the recorded SHA-256 and
  recomputes the block's headline; TruFor's P3 / P3b logs must carry the block's provenance in their header
  and recompute its pooled IoU / F1. Our rows are used only where `phase_c_stats.run` accepted them (same
  SHA-256); our P4 block must be from the main run and its CSV must recompute both heads; our P3b (17d)
  rows must match their block's `csv_sha256` and recompute it, and their recovered counts must be exact.
- Per-baseline 95% CIs and paired ours − baseline CIs (`stats.paired_bootstrap_diff`), 10,000 resamples,
  seed 42; no McNemar, no Holm. AUC rows: point values, "not paired".
- TruFor P2: `t1c_p2_trufor.csv` (SHA-256 a705f306…be48, equal to its block's) holds uid, base type, image
  label and score only, and run 3 kept no per-image log. Its pooled IoU / F1 CIs and the paired P2 pixel
  differences are PENDING ("no per-image pixel data saved, run 3"); P2 is paired on image-level edited
  accuracy (the CSV recomputes the block's 0.6503697617091208 exactly). Deferred, run only if requested: a
  notebook 24b P2 rerun that saves per-image counts (about 0.8 CU, a figure from the rate).
- Code hash per block (Dhanush, 14 Dec). TruFor scoring path, src tree `7738ddd` (P2, run 3; commit
  6c3c40c) vs `31e00a5` (P3 / P3b, runs 4 and 5; commit 437cf41), `git diff 7738ddd 31e00a5`:
  `trufor.predictor`, `tiled.mask_record`, `wholeimage.diagnosis_pass`, `runner._edited_record`, the
  threshold and `configs/` (f5559a6 in both) are unchanged; `wholeimage.score` moved its record into
  `_record` with the same fields; notebook 24b's `p2_block` body is identical in both notebook blobs
  (412d273, e7dc489). The rest is the run-4 additions: `budget.py` (size filter), `ImageLog` /
  `score_logged` (per-image log, OOM catch), `phasec.StopAtCap` (in-block time limit), `trufor.blank_fits`,
  `paired.py`, the fake model's OOM. So the P2 rows stand.
- P2 sizes against the run-4 pixel limit (5,898,240): from the pixel totals of `rescore_counts_s42_p2.csv`
  (2,434 images, the same uids as TruFor's P2 CSV), the largest image has 1,048,576 pixels; 0 images exceed
  the limit.
- Throughput (`phasec.throughput` on the Drive blocks): only TruFor P3b is resumed, 2,011 images / 1,413.4 s
  = 1.42 img/s; the others are single sessions (NPR P1h 135.96, NPR P4 151.06, AIDE P1h 10.5, AIDE P4 7.77,
  TruFor P2 2.54, TruFor P3 4.51 img/s).
- Checked on the Drive copies here (500 resamples): NPR P1h and P4, AIDE P4, TruFor P2 and the NPR adapter
  check reproduce their blocks; the NPR sample hash recomputes (bfd9390d…3f03). Our P1 CSVs and TruFor's
  P3 / P3b logs are over the connector's 10 MB limit, so those paths are tested on fake files only; notebook
  20 runs them on the real files.
- `reporting/tables.py`: `baselines`, `adapter_checks`, per-block baseline efficiency rows, `resumed_rows`;
  the isolation check lets the 17d P3b block feed `baselines` (rows labelled "post-freeze P3b rerun,
  notebook 17d"), no other table. `results_md`: section "Adapter fidelity checks, not results".
- Notebook 20 changed only through `tools/notebooks/make_nb20.py` (regenerated; `--check` identical):
  `baselines.run`, the two tables, captions, resumed rows printed and in the efficiency caption, new dry
  asserts.
- `tests/test_reporting_baselines.py` (13 tests, fake files); `tests/test_reporting_tables.py` efficiency
  test updated for per-block rows.
- `ruff check src tests reporting tools`: all checks passed.
- `python -m pytest -p no:warnings -o addopts="" -q`: 831 passed (818 + 13 new).
- `python -m eviground.utils.repo_audit --history`: `"ok": true` (636 history blobs).
- 17 notebook dry runs (`EVIGROUND_DRY_RUN=1`, one at a time, after pytest): all passed.
- SonarCloud fix on #120 (17 issues: 7 critical, 10 major). Changes:
  - S1192: added the constants `CSV_SHA_DIFFERS` and `NOT_COMPUTED`.
  - S3776: split `trufor_p3` (twice: `_paired_p3`, then `_ci_p3` for the 16 left), `baseline_efficiency`, `_baseline_rows`, `_auc_rows` and `adapter_checks`
    into helpers (`_paired_p3`, `_baseline_eff_rows`, `_paired_label`, `_ours_auc_row`).
  - S3358: un-nested the sha ternary in `_baseline_row`.
  - S1172: dropped the unused `main` parameter of `auc_rows`.
  - S9073: split 8 composite asserts.

  The rows did not change: on the test fake world, `tables.baselines` + `adapter_checks` +
  `baseline_efficiency` give identical rows before (c0c7cbb) and after (194 rows with results; 92 rows
  when no result was computed). `make_nb20.py --check`: identical. Checks rerun: see the next line.
- Checks before the push: `ruff check src tests reporting tools` all checks passed; pytest 831 passed;
  `repo_audit --history` `"ok": true` (637 history blobs); 17 dry runs (one at a time, after pytest) all
  passed (20_report 11.14 s).

- Codex P2 findings on #120, fixed on Dhanush's OK (one test each, each failing on 92dfca5):
  1. **P4 pairs.** They now also require the same label per uid; otherwise PENDING with "label
     differs on a shared image". Test: `test_p4_pairs_are_pending_when_a_shared_image_has_another_label`.
  2. **Adapter-check rows.** They cite both inputs: the CSV and the fidelity block, giving paths and
     SHA-256 as "csv, block". Test: `test_adapter_rows_cite_the_csv_and_the_fidelity_block`.
  3. **P3.** The log must also recompute the block's `unseen_methods` image count and pooled IoU / F1;
     otherwise every P3 row is PENDING. Test: `test_p3_is_pending_when_the_unseen_method_summary_is_not_the_log`.
  4. **P3b pixel rows.** The tampered-pixel IoU / F1 rows, their CIs and their paired rows get the split
     "test, tampered pixel images n / N scored", and a `pixel_images` row is added. Test:
     `test_p3b_pixel_rows_show_the_tampered_pixel_image_count`; the post-freeze test was updated.

  Reported values that change:
  - **P3b.** The pixel rows' n reads 1874 / 5999 scored (real block: `tampered_pixels.images` 1874,
    scored 5999), and the new `pixel_images` row = 1874. No point value or CI changes.
  - **P4.** On the real CSVs, NPR and AIDE P4 against `p4_seed42.csv` have the same 5,000 uids and 0
    label differences for both heads, so no pair changes. The AIDE CSV SHA-256 equals its block's
    `csv_sha256`.
  - **P3.** The `unseen_methods` check could not be run on the real files: the P3 log is over the 10 MB
    Drive-connector limit. It was tested on fakes only.
  - **Adapter rows.** Only their source and SHA-256 fields change.
- Checks before the push (P2 fixes and the last S3776 split): ruff all checks passed; pytest 835 passed
  (831 + 4 new); `repo_audit --history` `"ok": true` (642 history blobs); 17 dry runs (one at a time, after
  pytest) all passed; `make_nb20.py --check` identical.

## Notebook generators committed: `tools/notebooks/make_nb20.py` — 2026-12-14

No notebook change. Rule (Dhanush, 14 Dec): notebooks change only through generators committed under
`tools/notebooks/`. The earlier generators lived outside the repository and were lost with a container.

- `tools/notebooks/nbgen.py` (shared `md`, `code`, `render` and `main` with `--check`) and `make_nb20.py`, rebuilt
  from `notebooks/20_report.ipynb` at main `15295fb`: `python tools/notebooks/make_nb20.py --check` gives
  "identical", and running it without `--check` leaves `git status` clean.
- `tests/test_notebook_generators.py` (3 tests) runs every `make_nb*.py --check` in CI.
- `pyproject.toml`: E501 ignored in `tools/notebooks/make_nb*.py` only (they hold the cells' text verbatim).
  CI lint is now `ruff check src tests reporting tools`.
- `ruff check src tests reporting tools`: all checks passed.
- `python -m pytest -p no:warnings -o addopts="" -q`: 818 passed (815 + 3 new).
- `python -m eviground.utils.repo_audit --history`: `"ok": true` (624 history blobs).
- 17 notebook dry runs (`EVIGROUND_DRY_RUN=1`, one at a time): all passed.
- SonarCloud fix (2 MAJOR S8997: the test changed `sys.path` by hand): `test_render_is_valid_nbformat_4_5`
  now uses `monkeypatch.syspath_prepend`. Rerun before the push: ruff all checks passed; pytest 818 passed;
  `repo_audit --history` `"ok": true`; 17 dry runs (one at a time, after pytest): all passed.

## Throughput of resumed blocks: this session's images only — 2026-12-14

Code change in `phasec`; no GPU run. `run_block` used to divide every image in a resumed block's
per-image log by the current session's seconds; T1-c P3b saved 4.24 img/s although run 5 scored 2,011
images in 1413.4 s (1.42 img/s). Rule (Dhanush, 14 Dec): count only the images finished in this session,
over this session's wall time, using the count of lines the per-image log writer added in this session; when the sessions
cannot be told apart (or no image finished this session), report "not measured (resumed run)" and never
estimate.

- `phasec.throughput(result)` (replaces `_throughput`): `images_this_session` over this session's
  `seconds`; `resumed` is true when the log already held earlier images. `NOT_MEASURED_RESUMED` is used
  when `images_this_session` is missing, out of range or not an int, or is 0. It works on saved block
  files, so the report recomputes older speeds. `run_block` saves `_block.resumed`;
  `_block.images` now counts this session's images.
- New tests in `tests/test_trufor_budget.py`:
  - `test_resumed_run_speed_counts_only_this_sessions_images`: a fake run across three sessions.
    Session 1 stops after 3 images. Session 2 scores 2 more in 4 s, giving 0.5 img/s (the old code gave
    5 / 4 = 1.25). Session 3 scores nothing, giving "not measured (resumed run)".
  - `test_throughput_recomputes_a_saved_resumed_block`: the run 5 P3b stats (5,999 / 2,011 / 1413.4 s)
    give 1.42, plus fresh, legacy and unseparable cases.
- Same container as the entry below (PyPI torch 2.15.0+cu132 on CPU; 7z and zip installed).
- `ruff check src tests reporting`: all checks passed.
- `python -m pytest -p no:warnings -o addopts="" -q`: 815 passed (813 + 2 new).
- `python -m eviground.utils.repo_audit --history`: `"ok": true` (615 history blobs).
- 17 notebook dry runs (`EVIGROUND_DRY_RUN=1`, one at a time, after pytest): 14, 15, 16, 17, 17b, 17c,
  17d, 17e, 18, 18b, 19, 20, 21, 25, 23, 24, 24b all passed (2.3 s to 36.3 s each).
- SonarCloud on #118 flagged 3 major findings (python:S9073, composite assertions) in the new test:
  each `assert a and b` was split into two asserts. Checks rerun: ruff clean; pytest 815 passed;
  audit `"ok": true` (617 history blobs); the 17 dry runs all passed. Codex: no findings.

## Ledger: the 89.6 CU reading was a misreading — 2026-12-14

Docs only. Dhanush confirmed on 14 Dec that the 89.6 balance reading between the two failed 24b
attempts was a human error (no CU were added); the `EXPERIMENT_LOG.md` row now says so. The ledger
arithmetic (86.9 → 86.67 → 86.42) and the current balance (78.86) are unchanged.

- New container: CI's CPU torch index (download.pytorch.org) is blocked here, so the checks ran on the
  PyPI build, torch 2.15.0+cu132 / torchvision 0.29.2+cu132 on CPU (CI pins 2.14.1 CPU); 7z and zip
  installed with apt for `test_cp4_prep`.
- `ruff check src tests reporting`: all checks passed.
- `python -m pytest -p no:warnings -o addopts="" -q`: 812 passed, 1 skipped (7z not yet installed);
  `tests/test_cp4_prep.py` then rerun with 7z: 17 passed.
- `python -m eviground.utils.repo_audit --history`: `"ok": true` (611 history blobs).
- 17 notebook dry runs (`EVIGROUND_DRY_RUN=1`, one at a time): 14, 15, 16, 17, 17b, 17c, 17d, 17e, 18,
  18b, 19, 20, 21, 25, 23, 24, 24b all passed (3.2 s to 37.1 s each).

## Notebook 24b runs 4 and 5: T1-c complete — 2026-12-11

Real Colab sessions (L4); numbers read from the files the notebook wrote to Drive (`runs/phase_c/`).

- **Run 4 (main `f686288`, 9 Dec; balance 82.95 → 80.00 = 2.95 CU by balance):**
  - Pixel limit (`trufor_pixel_limit.json`, measured once before any image): largest blank square side 2560
    (6,553,600 pixels; 10 sides tried, 0.62 min), × 0.9 = **5,898,240 pixels**; NVIDIA L4, torch 2.14.1+cu130.
  - P2 kept from run 3: `block_t1c_trufor_p2.json` SHA-256 `5fa57e8cf1996f52de4a56e9af39440ccc251d0d561631f34f3312a15e4c1004`.
  - P3 done: 5,995 / 6,000 scored, 5 skipped (size), 0 skipped (OOM); 22.16 min, 4.51 img/s; edited IoU
    (pooled) 0.18806990879484128.
  - P3b mask audit: 2,000 masks, 1,872 same size, 2 resized, 126 flagged (aspect > 2%), none missing or
    unreadable. P3b stopped cleanly by the time limit after 47.17 min: 3,988 images kept in
    `t1c_p3b_trufor_images.jsonl`.
- **Blocker for the resume, and why there was no PR:**
  - `phasec.run_block` skips a block when CU used + its estimate > the session cap. The notebook's P3b
    estimate is 2.3 (the whole set), and the session cap at 80.00 was 1.96 (21.1 − (99.14 − 80.00)), so a
    resume would have skipped P3b.
  - A code change could not fix it: every block and per-image log records `phasec.code_tree` (the git
    hashes of `src/`, `configs/` and the 24b notebook) in its provenance and header. Any change would have
    rerun P3 and made the P3b log refuse to load, losing the 3,988 images.
  - **Run 5 used main `f686288` unchanged**, with one line added in Dhanush's Colab copy of cell 2 (Dhanush,
    11 Dec): `EST['t1c_trufor_p3b'] = 1.1`. The estimate is not part of the provenance. 1.1 is an estimate by
    rate: 2,011 images left × (47.17 min / 3,988 images) = 23.79 min = 0.3964 h × 2.74 CU/h = 1.086 CU.
- **Run 5 (main `f686288`, 11 Dec; balance 80.00 → 78.86 = 1.14 CU by balance; record 0.4558 h, 1.249 by rate):**
  - P3 `reused` (provenance unchanged); P3b resumed: 3,988 already in the log, 2,011 scored, 23.65 min,
    **1.42 img/s** (2,011 / 1413.4 s scoring; run 4's P3b: 3,988 in 47.17 min = 1.41 img/s). The block file's
    `images_per_s` 4.24 divides all 5,999 logged images by this session's 1413.4 s, so it overstates the
    rate (Codex review on #116). **P3b 5,999 / 6,000 scored**, 1 skipped (size), 0 skipped (OOM). Accuracy
    0.4025670945157526, macro F1 0.30820808804536015 (TruFor has no "generated" class: its F1 is 0.0).
  - Tranche 1: 99.14 → 78.86 = **20.28 of 21.1 used, 0.82 left**.
- **Paired comparison** (`t1c_trufor_paired.json`; our model = unified, seed 42, from our saved files, no
  rescoring; inputs `rescore_counts_s42_p3.csv` `2831c1ff…d073`, `block_s42_p3.json` `ded49986…1a01`,
  `p3b_unified_postfreeze_seed42.csv` `1299198b…dad9`, `block_p3b_postfreeze.json` `b35d571d…8dc4`):

  | set | images | metric | TruFor | ours (same images) | ours (full set) |
  |---|---|---|---|---|---|
  | P3 | 5,995 | edited IoU (pooled) | 0.18806990879484128 | 0.39812831320942677 | 0.3889379408203758 (6,000) |
  | P3 | 5,995 | F1 (pooled) | 0.31659737765030393 | 0.5695161301690781 | 0.560050855246491 |
  | P3b | 5,999 | accuracy | 0.4025670945157526 | 0.6606101016836139 | 0.6605 (6,000) |
  | P3b | 5,999 | macro F1 | 0.30820808804536015 | 0.6701976340342822 | 0.6700983193168987 |
  | P3b tampered pixels | 1,874 | edited IoU (pooled) | 0.15885592887384686 | 0.26714905519264276 | 0.26714905519264276 |

  - P3b pixel counts: the recovery check passed (1,874 images, 0 not reproduced; pooled IoU recovered
    0.26714905519264276 = the block's), so the P3b pixel rows are reported, not PENDING.
  - AUC, **not paired** (no comparison drawn): P3 TruFor on its subset 0.5593023274532803, ours on the full
    set 0.7027796495079724; P3b tampered pixels TruFor 0.7452512336432408, ours 0.8158403437304493.
- **Ledger:** rows for notebook 24, the 0.20 runtime before it, the two failed 24b attempts, and 24b runs 3, 4
  and 5 added to `docs/EXPERIMENT_LOG.md`. Docs only: no code or notebook changed.
- **Checks before the push:** `ruff check src tests reporting` clean; pytest 813 passed; `repo_audit --history` ok; the 17 nbmake dry runs (14 … 25, 23, 24, 24b) passed.
- **Checks after the throughput fix (docs only):** ruff clean; pytest 813 passed; `repo_audit --history` ok; 17 dry runs passed. Dry runs 14 and 15 first failed after 7.5 and 5.9 min while pytest ran alongside; each rerun alone passed (29.60 s and 22.11 s). No code changed.

## Notebook 24b: P3/P3b rerun under a pixel limit, per-image resume and a time stop — 2026-12-09

- **Run 3 (main `6c3c40c`, L4; balance 86.42 → 82.95 = 3.47 CU by balance, 0.37 over its 3.1 cap):**
  - P2 done: 2,434 images in 15.96 min; edited IoU (pooled) 0.31662559647909677. It stands.
  - P3 failed after 3.35 min: CUDA out of memory, 8.49 GiB requested.
  - P3b failed after 49.55 min: CUDA out of memory, 77.58 GiB requested.
  - Cause: TruFor runs the whole image at full resolution (the authors' `test.py` has no resize,
    `batch_size=1 # to allow arbitrary input sizes`). The overrun came from P3b, which started under
    the cap and ran 49.55 min before failing; the cap is only checked between blocks.
- **Decision (Dhanush, 9 Dec 2026): option 2,** no resizing. Tranche 1 cap 21.1 CU, notebook 24b cap
  3.5 CU. The rules are in `COMPUTE_PLAN.md` (T1-b / T1-c section).
- **Code:**
  - `baselines/budget.py` (new): `header_size` reads (H, W) from the header; `calibrate` binary-searches the
    largest blank square side that fits and sets `pixel_limit = floor(0.9 × side²)`; `split_by_size` and
    `coverage` give n scored / N with the size and OOM skips listed separately.
  - `baselines/wholeimage.py`: `ImageLog` (JSON lines, flushed and fsynced per image; a header mismatch
    refuses; a line cut off by a crash is ignored) and `score_logged` (skips finished uids, logs a caught
    OOM with the size, raises `phasec.StopAtCap` when the time limit is reached).
  - `eval/phasec.py`: `StopAtCap`; `run_block` logs it as `stopped`, saves nothing, and the later blocks are
    skipped.
  - `baselines/trufor.py`: `blank_fits` runs the predictor on a blank image and returns False on OOM.
  - `baselines/paired.py` (new): our model on TruFor's subset from our saved files (P3 from 17e's integer
    counts; P3b from 17d's CSV, with the pixel counts recovered and checked against every per-image IoU and
    the full-set pooled IoU, else PENDING); AUC labelled "not paired".
  - `baselines/fake.py`: the fake TruFor runs out of memory above 20,000 pixels (and on odd heights), so the
    dry run covers calibration (side 140, limit 17,640), a size skip, a runtime OOM skip, a stop and resume.
- **Notebook 24b** (generator `make_nb24b.py`): `expandable_segments` set before CUDA starts; calibration
  and the size pre-filter before any image; P2 kept from run 3 (SHA-256 recorded); P3, then P3b; a paired
  cell writes `t1c_trufor_paired.json`. The dry run asserts all of the above.
- **Tests:** `tests/test_trufor_budget.py` (8 new); `tests/test_notebook_gpu_metadata.py` (24b caps 21.1 /
  3.5, calibration before the size filter before scoring, the mask audit before P3b, P3 before P3b).
- **Checks before the push:** `ruff check src tests reporting` clean; pytest 811 passed; `repo_audit --history` ok (1,267 history blobs); the 17 nbmake dry runs (14 … 25, 23, 24, 24b) passed.

- **SonarCloud on #115 (3 critical, 15 major; fixed, no behaviour change):**
  - S3776 cognitive complexity: `ImageLog`'s loading moved into `_load`, `_entry` and `_restore_hists`, and
    `recovered_p3b_counts`' per-image check into `_reproduced_counts`;
  - S1192: the repeated `'| ours'` print label in the notebook is now a constant;
  - S9073 / S5778 in the tests: composite asserts split, and the arguments built before `pytest.raises`.
- **Checks after the fix:** `ruff check src tests reporting` clean; pytest 811 passed; `repo_audit --history` ok (1,273 history blobs); the 17 nbmake dry runs passed.

- **Simplification (no behaviour change):**
  - `budget.calibrate`: a redundant loop condition removed.
  - `split_by_size`: the uid is computed once.
  - `paired.py`:
    - one `_missing` helper for the PENDING-on-missing-uids result;
    - `_p3_groups` filters through one `where`;
    - our P3b pixel rows come from `_our_pixels`, which uses guard clauses.
  - Tests unchanged.
- **Checks after the simplification:** `ruff check src tests reporting` clean; pytest 811 passed; `repo_audit --history` ok (1,276 history blobs); the 17 nbmake dry runs passed.

- **Codex P2 on #115: a log line cut by a crash (fixed on Dhanush's OK, 9 Dec).**
  - The problem: bytes after the log's last newline were skipped on load but left in the file, so the next
    appended record was glued onto them and lost on the next load. Reproduced: crash during u1, resume,
    reload → `['u0', 'u2']`.
  - The fix: `ImageLog` now cuts the file back to just after its last newline before loading
    (`_drop_cut_tail`); the cut image is scored again, as before. If even the header line was cut, the log
    starts over.
  - Two new tests: crash, resume and reload keeps u0, u1 and u2; and a cut header. Both fail without the fix.
- **Checks after the fix:** `ruff check src tests reporting` clean; pytest 813 passed; `repo_audit --history` ok (1,279 history blobs); the 17 nbmake dry runs passed.

## Notebook 24b: TruFor imports at call time (adapter fix, attempt 2) — 2026-12-09

- **What happened:** the 24b rerun on main `f708e4b` (L4, 11:29–11:32 UTC, `compute_t1c_trufor.json` 0.0577 h)
  loaded the TruFor checkpoint strictly (the numpy fix worked), then all three blocks (P2, P3, P3b) failed
  on their first image with `ModuleNotFoundError: No module named 'lib'`. Nothing was scored; no block file
  was written.
- **Cause:** TruFor's `EncoderDecoder.encode_decode` runs `from .layer_utils import
  weighted_statistics_pooling` inside `forward` (`lib/models/cmx/builder_np_conf.py:251` at `ae54475`).
  `upstream.isolated` drops the clone's `lib` modules from `sys.modules` after the build (so `lib`, `data`,
  `models` of different baselines cannot clash), and the relative import then has no parent package. It is
  the only import inside a function on the forward path (`grep` over `lib/` at the pinned commit).
- **Fix:**
  - `upstream.modules_of` captures the clone's `lib` modules at build time.
  - `upstream.restored` puts those same module objects back around each model call and drops them again,
    so nothing is re-imported and isolation holds between calls.
  - `trufor.build` imports `lib.models.cmx.layer_utils` while building, and `trufor.predictor` calls the
    model inside `restored`.
  - Preprocessing, thresholds and the model are unchanged.
- **Checked on the real upstream code** (scratch clone at `ae54475`, CPU, a random-initialised `detconfcmx`
  saved and loaded strictly through `trufor.build`, since the real weights cannot be fetched here):
  - calling the model directly reproduces `No module named 'lib'`;
  - `trufor.predictor` returns a 96 × 128 map and a score, with no `lib` module left in `sys.modules` afterwards.
- **Fake repo:** `baselines/fake.py`'s TruFor now imports `.layer_utils` inside `forward`, as the real one
  does, so the notebook 24b dry run covers this path. `tests/test_baselines.py` asserts that the direct call
  fails, that the predictor works, and that isolation holds.
- **Attempt log (adapter fidelity rule):**
  - attempt 1: the numpy-1 checkpoint name (#113);
  - attempt 2: this import-time failure.
  - Neither touched preprocessing, thresholds or outputs.
- **Checks before the push:** `ruff check src tests reporting` clean; pytest 803 passed; `repo_audit --history` ok
  (1,254 history blobs); the 17 nbmake dry runs (14 … 25, 23, 24, 24b) passed.
- **SonarCloud S5655 (critical ×2) on #114:** `restored()` passed a set to `_purge`, which was annotated
  `Sequence[str]`. `_purge` and `modules_of` now take `Collection[str]`; type annotation only, no behaviour
  change. Checks before that push: ruff clean; pytest 803 passed; audit ok (1,255 history blobs); 17 dry runs passed.

## Notebook 24b: TruFor checkpoint load under numpy 2 (adapter-load fix) — 2026-12-09

- **What happened:** the first notebook 24b run (Dhanush, L4, main `5d07d0f`) stopped at the strict
  TruFor load, before any block was scored: `UnpicklingError: Unsupported global: GLOBAL
  numpy.core.multiarray.scalar` from `upstream.load_checkpoint`. The weights hash check had passed.
- **Cause:** `weights/trufor.pth.tar` was pickled under numpy 1, so it names `numpy.core.multiarray.scalar`.
  Colab has numpy 2, where the type lives at `numpy._core.multiarray.scalar`, and torch matches allowed
  globals by name. Reproduced here in memory (torch 2.15, numpy 2.5.3): a checkpoint whose `data.pkl`
  names the numpy 1 path fails with the old allowlist and loads with the alias.
- **Fix** (`baselines/upstream.py`): under numpy 2 the allowlist also carries
  `(numpy._core.multiarray.scalar, "numpy.core.multiarray.scalar")`, the same type under its old name. No new
  type is allowed and `weights_only=True` stays. On any further refusal, `load_checkpoint` now lists every
  global in the checkpoint that is not allowed (`torch.serialization.get_unsafe_globals_in_checkpoint`), so
  a rerun shows all of them at once; nothing is scored.
- **Not checked on the real file here:** the weights host is blocked by this sandbox's network policy and the
  260,878,690-byte zip is over the Drive connector's download limit. The notebook still stops safely, naming
  every missing type, if the checkpoint needs anything else.
- **Tests:** `tests/test_baselines.py` (+1): a checkpoint rewritten to the numpy 1 name loads; a non-allowed
  type under the same rewrite is still refused and named.
- **Attempt log (adapter fidelity rule):** attempt 1 = the load error above; this change touches only how
  the checkpoint is unpickled, not preprocessing, thresholds or the model.
- **Checks before the push:** `ruff check src tests reporting` clean; pytest 803 passed; `repo_audit --history`
  ok (1,249 history blobs); 17 dry runs passed (14, 15, 16, 17, 17b, 17c, 17d, 17e, 18, 18b, 19, 20, 21, 25,
  23, 24, 24b).

## Tranche 1 PR 2: NPR / AIDE / TruFor baselines, notebooks 24 and 24b (code and dry runs only) — 2026-12-09

- **No GPU run, 0 CU.** Upstream code was read at the pinned commits in a scratch clone (never committed):
  NPR `781ced3f7ca2…`, AIDE `6725b710d5c4…`, TruFor `ae54475df6f4…`.
- **Adapters, each the authors' own whole-image test code path** (Dhanush, 8 Dec):
  - NPR: `networks.resnet.resnet50(num_classes=1)`; README GenImage test transform (translate-and-duplicate
    to 224, center crop 224, ImageNet normalisation); sigmoid = P(generated) (`validate.py`). Both
    checkpoint layouts load strictly (raw state dict as `test.py`, `['model']` as `validate.py`).
  - AIDE: `models.AIDE.AIDE(None, None)` (no download), strict load of `checkpoint['model']`;
    `data.dct.DCT_base_Rec_Module` from the clone; the two torchvision transforms of `data/datasets.py` are
    restated so its kornia import is not needed; `Resize` with `antialias=False`, the tensor behaviour of the
    pinned torchvision 0.12; softmax index 1 = P(generated).
  - TruFor: `lib.config` + `trufor_ph3.yaml` (absolute path), `lib.utils.get_model`, strict load of
    `['state_dict']` from `weights/trufor.pth.tar` in the checked zip; input `/ 256.0`, batch 1, cuDNN flags
    from the config; map = softmax(pred)[1], score = sigmoid(det).
  - Checkpoints load with `torch.load(weights_only=True)` (`upstream.load_checkpoint`), allowing only
    `argparse.Namespace` and numpy scalars / dtypes besides tensors (training scripts store `args` next to the
    weights). Any other type raises and names it, so the notebook stops before scoring. (SonarCloud S6985 on
    #112: the first push used `weights_only=False` after the hash check for AIDE and TruFor.)
- **Fidelity check** (`baselines/fidelity.py`): references and means checked by test — NPR README at
  `781ced3`, 6 generators, `sdv5` excluded, mean 89.35 (536.1 / 6); AIDE Table 4 p. 8, 8 generators, mean
  86.88 (695.04 / 8). Stop only when |difference| > 5.0 (exactly 5.0 passes, 5.01 stops). The sample is fixed
  (seed 42, rows sorted by uid, largest remainder by generator × label) and independent of row order.
- **Tests:** `tests/test_baselines_fidelity.py` (7), `tests/test_baselines.py` (13: commit pin, wrong
  hash / size / missing weights refused, strict load failure, isolated import, no upstream module imported
  by our modules, each adapter on a fake upstream repo, the whole-image passes feeding `cp4.p1_table`,
  `runner.p2_summary`, `phasec.p3b_summary`), `tests/test_notebook_gpu_metadata.py` (+5: L4 metadata, the
  three caps, pin and hash before any model, the fidelity gate before scoring, labels, P3b mask audit first).
- **Dry runs** (fake upstream repos from `baselines/fake.py`, CPU): notebook 24 — staging retry, strict
  loads, fidelity files labelled "check, not a result" with the uid hash, the stop path against the
  published references (the fake models are 100%, > 5 points away, so both would stop), then P1 harmonized
  and P4 blocks, reuse on rerun, a wrong weights hash refused. Notebook 24b — P2 (pooled edited IoU 1.0 on
  the fake), P3, P3b (mask audit first; the fully synthetic image is called real: TruFor has no generated
  class), reuse on rerun. Both added to CI.
- **Checks before the push:** `ruff check src tests reporting` clean; pytest 801 passed; `repo_audit --history` ok
  (1,227 history blobs); 17 dry runs passed (14, 15, 16, 17, 17b, 17c, 17d, 17e, 18, 18b, 19, 20, 21, 25, 23,
  24, 24b).
- **Checks before the SonarCloud fix push:** ruff clean; pytest 802 passed; `repo_audit --history` ok (1,238
  history blobs); the same 17 dry runs passed.
- **SonarCloud S5778 (MAJOR) on 159d90f**, `tests/test_baselines.py`: the predictor is now built before the
  `pytest.raises` block, so only `wholeimage.score` can raise inside it. Test-only change.
  Checks before the push: ruff clean; pytest 802 passed; `repo_audit --history` ok (1,240 history blobs);
  the same 17 dry runs passed.
- **Notebook 24 cap 2.5 → 2.6 CU** (Dhanush, 9 Dec 2026, on the Codex P2 thread of #112: the estimates
  sum to 2.6 = fidelity 0.1 + scoring 1.8 + setup 0.7). Changed in `make_nb24.py` (regenerated), the source
  test and COMPUTE_PLAN; estimates unchanged. Notebook 24b unchanged.
  Checks before the push: ruff clean; pytest 802 passed; `repo_audit --history` ok (1,245 history blobs);
  the same 17 dry runs passed.

## Notebook 20 rerun with detection seeds (CPU) on main 8b0a927 — 2026-12-09

- **Run:** Dhanush, CPU runtime, after #110 merged. `compute_report.json`: 0.5394 h, 2026-12-09T07:43:11Z,
  0.043 CU by rate (0.08 CU/h); balance 89.4 → 89.37 = **0.03 CU by balance** (ledger row added).
- **`RESULTS.md`** (Drive, SHA-256 `140d8eca3eed6167a948eb8a14b07a97e863784ad14c1eae318fbfad26b1ade1`) against
  the copy on main (`ab7513630353…`), diffed line by line here:
  - header: new time and commit `8b0a927`;
  - new `detection_seeds` section: the 3 per-seed CSVs with their hashes and the 3 block files
    (`4267da33…`, `b30dc662…`, `42af17c3…`);
  - `efficiency_flops.json` hash `ba2a8123…` → `f0f4928d…`: `reporting/efficiency.write` stamps `utc` and
    `git_commit` on every run. Its values are unchanged: 165.511734272 GFLOPs per 256 tile, 322,706,209
    parameters, 19,526,433 trainable (as on 7 Dec);
  - nothing else differs: the claims–evidence matrix and every other source and hash are identical.
- **`detection_seeds.csv`** (28 rows, 20,000 images per row), P1 detection mean accuracy with 95% CI:

  | seed | raw | harmonized |
  |---|---|---|
  | 42 | 0.7825 [0.77895, 0.78605] | 0.7754 [0.7718, 0.7789999999999999] |
  | 123 | 0.76785 [0.7644, 0.7712512499999999] | 0.7612000000000001 [0.7577, 0.76465] |
  | 2026 | 0.77825 [0.7746999999999999, 0.78175] | 0.7678499999999999 [0.76445, 0.77145] |

  Mean ± SD over seeds: raw 0.7761999999999999 ± 0.007537075029479244; harmonized 0.76815 ±
  0.007104751930926227. These equal the block-value preview in #110. Seed 42's rows cite the same CSV
  hash (`a186a6b8…`) as `phase_c_test`.
- **`phase_c_test.csv`:** SHA-256 `9b1b9e15774aefe829d85a27f9093c971a3d4602e2651210ae9da53b47252619`,
  92 rows, 18,789 B. Drive's API does not serve older revisions, so it could not be byte-compared with the
  8 Dec file. Evidence it is unchanged: the matrix rows built from it are identical, every source hash
  in RESULTS is identical, P1 detection is still 0.7825 / 0.7754, and #110's guard test asserts the
  `phase_c_test` rows are equal with and without the T1-a files. The hash is recorded here so the next
  rerun can be compared byte for byte.
- **Ledger correction:** the 0.20 CU between 99.14 and 98.94 was a runtime left connected before the
  notebook 23 session (Dhanush, 8 Dec), not a rerun; fixed in `docs/EXPERIMENT_LOG.md` and in the
  L4 rate entry below.
- **Checks before the push:** `ruff check src tests reporting` clean; `pytest -q` 775 passed; `repo_audit --history`
  ok; 15 nbmake dry runs passed (14, 15, 16, 17, 17b, 17c, 17d, 17e, 18, 18b, 19, 20, 21, 25, 23). The first
  run hit the 10-minute background limit during 17c ("NBMAKE INTERNAL ERROR" at the kill); 17c to 23 were
  rerun and all passed (17c 22.17 s).

## Pooling-refactor equivalence with seed 42's training code (f2d0e1c) — 2026-12-08

- **Why:** seed 42's detection model trained on `f2d0e1c`; seeds 123 and 2026 on `8cf5a36`
  (Dhanush's review of #110: test the trace-token pooling refactor or state what differs).
- **What differs, `git diff f2d0e1c 8cf5a36 -- src/eviground/models`:**
  1. `EviGround.forward`: the inline trace pooling (`adaptive_avg_pool2d` to CLIP's grid when the
     input is not 256, then `flatten(2).transpose(1, 2)`) moved unchanged into `_trace_tokens`.
  2. `forward` gained `probe=False`; with False it runs the old `self.semantic(v["rgb"])` path
     and returns the same keys.
  3. New methods `branch_tokens` and `logits_from_tokens` (CP5); training does not call them.
  4. `predict_tiled` (test time only): default batch 9 → `tiles.TILE_BATCH` = 32, crops stacked
     per batch, the aggregation and label rule moved into `aggregate_tiles` / `decide`, and a
     `gate` key added.
  - `semantic.py`: additions only (`adapters_off`, `joint_tokens`, `probe_features`); `forward`
    and `clip_tokens` unchanged.
- **Tests (`tests/test_models.py`):** the f2d0e1c `forward` and aggregation/label code copied
  verbatim into the test (CI clones shallow).
  - `test_trace_pooling_refactor_matches_f2d0e1c[256|320|512]`: debug-config model, dropout off;
    `torch.equal` on every output key and on every trainable parameter's gradient after one
    backward pass. 320 and 512 take the pooling path. 3 passed.
  - `test_predict_tiled_aggregation_matches_f2d0e1c`: `aggregate_tiles` and `decide` equal the
    old code on random tile probabilities (1, 4, 9, 33 tiles), a real = generated tie and
    P(edited) exactly at the threshold, thresholds 0, 0.5, 0.9, 1.0. 1 passed.
- **Scope of the claim:** the training forward and backward are bit-identical on CPU on the debug
  model. Whether seed 42 reruns bit for bit on an L4 is not claimed (GPU kernels, and the other
  training diffs listed in the 3-seed entry below: context-crop share 0, the probe flag off).
- **Checks before the push:** `ruff check src tests reporting` clean; pytest 775 passed;
  `repo_audit --history` ok; 15 nbmake dry runs passed (14, 15, 16, 17, 17b, 17c, 17d, 17e, 18, 18b,
  19, 20, 21, 25, 23).

## Detection seeds 123 and 2026 in the reports (amendment of 8 Dec 2026) — 2026-12-08

- **What:** `phase_c_stats.detection_seeds` (called last in `run`, into its own key) and the table
  `detection_seeds` (`tables.detection_seeds`, notebook 20, `integrity.TABLE_NAMES`). Per seed and
  version, the detection model's P1 mean accuracy with its 95% CI and image count. Seed 42's CI is
  taken from `p1.detection`, not recomputed. Per version, the mean and sample std over the three
  block values. ANALYSIS_PLAN amendment of 8 Dec 2026. No McNemar for the new seeds, so the Holm
  family is unchanged. No gate: CP4 stays FAIL, and the C1 matrix row stays seed 42.
- **Inputs read from Drive before the code (SHA-256 of the downloaded bytes):**
  - `block_t1a_det_p1_s123.json` `b30dc66235c2…`; `block_t1a_det_p1_s2026.json` `42af17c3c1af…`;
    `block_det_p1.json` (seed 42) `4267da33a6de…`.
  - Code: src `9dad736…` with notebook 23 for the new seeds; `4030c72…` with notebook 17 for seed 42.
  - Common to all three: L4 bf16, P1 tar `b9d659ed5f4e…` and probe `54df62607cdf…`.
  - Checkpoints: `3e926bd27fbf…` (seed 123), `90176d88c2f3…` (seed 2026), `adb170e31f5f…` (seed 42).
  - CSVs: `p1_detection_seed123.csv` `02a06e51b32d…` and `p1_detection_seed2026.csv` `c031dbeda264…`,
    each equal to its block's `csv_sha256`.
  - Health: `training_health_detection_seed123.json` `aa7fa9773e87…` PASS;
    `…seed2026.json` `53de5e54a8be…` PASS.
  - `train_inputs.json`: seed 123 `b499977de273…`, seed 2026 `92dadce74cac…`. Each equals the
    `train_inputs` hash in its P1 block. Both training blocks ran as new runs.
- **Block values:**

  | model | version | s42 | s123 | s2026 |
  |---|---|---|---|---|
  | detection, mean accuracy | raw | 0.7825 | 0.76785 | 0.77825 |
  | detection, mean accuracy | harmonized | 0.7754 | 0.7612 | 0.7678499999999999 |
  | detection probe, mean accuracy (seed-independent) | raw / harmonized | 0.8128 / 0.79755 | same | same |

  The CIs and the mean ± std come from the notebook 20 rerun.
- **Code difference:**
  - `git diff 13b239c 8cf5a36 -- src` touches only `data/pack.py`, `eval/p6data.py`,
    `eval/phasec.py` and `eval/rescore.py`; the P1 scoring path is unchanged.
  - Image and tile counts are equal per version.
  - Seed 42 was trained on `f2d0e1c`. The training-path differences are off by default (context-crop
    share 0) or are refactors.
- **Tests:** `tests/test_reporting_registry.py`, 8 new:
  - CIs plus `seed_summary`;
  - seed 42, Holm, seed rows and risk-coverage are equal with and without the notebook 23 files;
  - PENDING on a tar, probe or checkpoint mismatch;
  - PENDING on a rewritten or missing CSV;
  - table rows, and sources equal to `phase_c_test`'s for seed 42.
- **Checks:**
  - `ruff check src tests reporting` clean;
  - pytest 771 passed;
  - `repo_audit --history` ok;
  - all 15 dry runs passed (14, 15, 16, 17, 17b, 17c, 17d, 17e, 18, 18b, 19, 20, 21, 25, 23).
  - In notebook 20's dry run, every `detection_seeds` row is PENDING (no Phase C blocks).
- **Next:** one notebook 20 rerun (CPU). Every existing `phase_c_test` row must be unchanged; this is
  checked against the current Drive copy.
- **SonarCloud on `45a6c32` (2 critical, fixed):** S3776 cognitive complexity 16 in
  `_det_provenance_problem`, whose hash checks are now split into `_det_hash_problem`; S1192 for
  `"runs/phase_c (blocks)"` used 3 times in `tables.py`, now the constant `BLOCKS_SOURCE`. Same
  behaviour. Checks rerun: ruff clean, pytest 771 passed, audit ok, 15 dry runs passed.

## L4 rate in compute records: 2.2 → 2.74 CU/h — 2026-12-08

Code change; no notebook run, no compute.
- `session.CU_RATES['L4']` was 2.2 (notebook 13's early reading), so `session.finish` wrote 2.2 into every L4
  compute record even though the caps and block estimates use the measured 2.74 (`docs/COMPUTE_PLAN.md`);
  notebook 23's record said 8.019 CU by rate. Now 2.74; the balance drop, when typed in, still wins.
- `tests/test_session.py`: the L4 rate and the 1-hour L4 estimate now expect 2.74.
- Records already on Drive are unchanged; the ledger uses the balance for them.
- Ledger: the 0.20 CU between 99.14 and 98.94 was a runtime left connected before the notebook 23 session (Dhanush, 8 Dec; corrected 9 Dec).

## Notebook 23 run (T1-a, L4) on main 8cf5a36 — 2026-12-08

Real Colab session; numbers read from `t1a_detection_seeds.json` and `compute_t1a_detection_seeds.json` on Drive.
- Blocks: `t1a_train_s123` 83.51 min, `t1a_det_p1_s123` 20.45 min, `t1a_train_s2026` 82.92 min, `t1a_det_p1_s2026` 20.41 min; no cap stop.
- Staging: 1 attempt each; 18 shards, 15,751,905,280 B in 507.1 s; index SHA-256 `1085a5271447…` (= seed 42's); P1 tar `b9d659ed5f4e…`.
- Training: 15 epochs, 7,500 steps per seed; best s123 0.9997369945639509, s2026 0.9996409827846493 (epoch 14); health PASS for both.
- P1 mean accuracy, detection model: raw s123 0.76785, s2026 0.77825; harmonized s123 0.7612, s2026 0.76785. Detection probe rows are identical
  across seeds (raw 0.8128, harmonized 0.79755; probe `54df6260…` does not depend on the seed).
- Compute: 9.54 CU by balance (98.94 → 89.4) over 3.6449 h. Known issue: `compute_t1a_detection_seeds.json` uses `cu_per_hour` 2.2
  (8.019 by rate) and `cu_balance_end` null, while the blocks used 2.74; the ledger uses the balance.

## Tranche 1, T1-a: notebook 23 (detection seeds 123 and 2026) — 2026-12-08

Code, notebook and docs change; no notebook run, no compute (Dhanush runs it on an L4).
- Path check before the PR: compared the detection training path and the P1 evaluation path between
  seed 42's detection run commit (`f2d0e1c`) and main `4d66588`.
  - Files on the training path changed (refactors), but the output is bit-identical. A detection Trainer
    run (seed 123, debug config, fake shards) at both commits gives the same trained-weights SHA-256
    (`7ef80c35…`) and identical `metrics.csv` and `steps.csv`.
  - The P1 path is unchanged since `13b239c`, apart from phasec bookkeeping.
- `pack.stage_shards(verify_sha256=True)`: test that the returned hashes equal the Drive shards' and that a
  bad local copy raises and leaves no partial file.
- `phasec.detection_seed_outputs`: tests that seed 123 and 2026 names never contain seed 42 and that seed 42
  is refused; test of the tranche cap (17.6 from 99.14) together with the session cap (11.4).
- Notebook 23 dry run, also added to CI. The asserts cover:
  - one simulated mount drop per staging copy, retried;
  - every block done, and its output names checked;
  - seed 42's P1 files unchanged;
  - a finished P1 block reused, and a finished training not run again;
  - a block over the cap skipped.
- Checks: ruff clean; pytest 756 passed; repo_audit --history ok; 15 notebook dry runs passed (14, 15, 16, 17,
  17b, 17c, 17d, 17e, 18, 18b, 19, 20, 21, 25, 23).
- SonarCloud fixes on #107: `stage_shards` copy loop moved to `_copy_shards` (cognitive complexity 16 → under 15,
  critical), composite test asserts split (major), float equality in the notebook 23 dry run replaced by a
  tolerance (major), `dict.fromkeys` (minor). Re-checked: ruff clean; pytest 756 passed; repo_audit ok;
  15 dry runs passed.
- Graphify P2 fixes on #107 (pushed on Dhanush's word, 8 Dec), with his extension to resume:
  - `stage_shards(verify_sha256=True)` stores each copied shard's SHA-256 in the staging marker (written after every
    shard) and, on a resume, reuses a local shard only if its hash on disk equals the stored one; otherwise it is
    copied again. Tests: a same-size altered shard is recopied; shards staged without a hash are recopied.
  - `phasec.training_inputs_check`: a run's inputs (config hash, shard index + per-shard hashes, training-path code
    hash `src/eviground/{train,data,models}` + `configs`, seed) are recorded in `train_inputs.json` before training;
    a finished run is reused, and a partial run (`last.pt`) resumed, only if they match; otherwise the notebook
    stops and names the changed keys. Tests: reuse and resume, each with a changed config, shards, code and seed,
    and a run with no record. Notebook 23 dry run asserts the reuse stop and the resume stop.
  - Checks: ruff clean; pytest 764 passed; repo_audit --history ok; 15 notebook dry runs passed.
- SonarCloud majors on #107 (S5778): the two `pytest.raises` blocks in `tests/test_phasec.py` now call only the
  checked function. Re-checked: ruff clean; pytest 764 passed; repo_audit ok; 15 dry runs passed.

## Bibliography b1–b50 checked against OpenAlex and arXiv — 2026-12-08

Docs change only; no notebook run, no compute.
- All 50 entries matched an OpenAlex record on title, first author and year (48 exact, 2 likely:
  b47 COCO 0.87 and b49 AWQ 0.82, both the cited paper). The 20 arXiv ids were looked up on
  export.arxiv.org, and each points to the paper it is cited for. Every `\cite` has an entry and every entry
  is cited. Whether each source supports its sentence was not checked.
- Seven preprints updated to their published versions (DOIs from the OpenAlex records): b10
  Multimedia Systems 2026; b15 IEEE TIFS 2026; b19 IEEE TMM 2026; b39 and b40 ACM MM 2026; b41
  CVPR 2026 Findings; b50 ECCV 2024 Workshops (LNCS, 2025). arXiv ids kept where they existed.
- b49 unchanged: the arXiv record's comment says "MLSys 2024", the venue cited.
- b19 author fix (Codex P2 on #105, pushed on Dhanush's word): third author "Jiang, W." → "He, Z.",
  as in the published record (OpenAlex W4417098578, doi:10.1109/TMM.2026.3755582) and the latest
  arXiv version of 2508.01248. The other six updated entries match their published author lists.
- `\UV` kept on b43–b50, as Dhanush asked (8 Dec), although all eight now match OpenAlex.
- Integrity check (local, notebook 20 tables): 151 numbers, 8 declared, 0 untraced; tags PENDING 40,
  CITE 1, VC 3, figslot 12, UV 8, the same as before.
- Checks (after the b19 fix): ruff clean; pytest 749 passed; repo_audit --history ok; 14 notebook dry runs passed.

## Manuscript v2 in the v3.1 template; notebook 25 counts \UV and \figslot — 2026-12-08

Docs and reporting change; no notebook run, no compute.
- `paper/eviground_manuscript.tex` replaced by the v2 draft (uploaded 8 Dec), as Dhanush chose:
  main's Springer Nature v3.1 preamble kept (`[pdflatex,sn-mathphys-num]`), v2's macros added
  (`\UV`, `\figslot`, `\pedit`; `\VC` prints `[VERIFY: ...]`), v2's body and bibliography b1–b50 with
  `\UV` kept; `\affil` in the template's `\orgaddress{\country{...}}` form.
- Numbers not in a table now carry `% source[...]` on their line: the verifier tolerances 0.01/0.02
  (`src/eviground/explain/verifier.py`), the 0.0075 raw−harmonized gap (cp4_dev mean_acc 0.7846 −
  0.7771) with its 0.01 bound, and the DiffSeg30k SegFormer 0.951 (arXiv 2511.19111v2, Table 4; two lines).
- Numbers checked by key (not only by value), all trace: Grad-CAM++ randomization SSIM 0.376
  (faithfulness, validation gradcam rerun, 0.37567); token deletion AUC 0.435 / 0.503 / 0.569 (P6 all:
  decoder / gradcam / random); Spearman 0.13 (validation decoder rerun, 0.1302); decoder SSIM 0.546
  (0.5458). No number needed `\VC`.
- `reporting/integrity.py`: TAGS add `figslot` (counted in the body) and `UV` (counted over the whole file,
  bibliography included, `\newcommand` lines skipped). New test; the committed-manuscript test no longer
  assumes 0 `\VC`; notebook 25's dry-run assert checks the tag keys instead.
- Integrity check run locally on the new file with the notebook 20 tables of 8 Dec (07:48 UTC): 151 numbers,
  8 declared, **0 untraced**; claim words 0; secrets 0; RESULTS.md found. Tags left: PENDING 40, CITE 1,
  VC 3 (v2's own), figslot 12, UV 8. Verdict FAIL only because of those tags (expected).
- Review fixes (Dhanush: push all three): Graphify P2, `\UV` counted in the bibliography only (test with a
  body `\UV`, fails without the fix); Graphify P3, the committed-manuscript test asserts any left tag fails
  the verdict; Codex P2, the introduction states exactly what the verifier checks (rules a–c, not the
  meaning of prose). Integrity on the edited file unchanged: 151 numbers, 0 untraced, UV 8.
- Graphify follow-up (8 Dec): the committed-manuscript test now also caps `\VC` at the 3 the v2 port kept, so
  a new `\VC` fails it (shown by adding one: 1 failed); the body-`\UV` finding was already fixed in c575604.
- Graphify P2s (Dhanush: push both): body tags allow whitespace before `{` (`\figslot {..}` was missed);
  `\UV` scan stops at `\end{thebibliography}` (appendix text was counted). Both shown failing without the fix;
  manuscript tag counts unchanged (PENDING 40, CITE 1, VC 3, figslot 12, UV 8).
- No LaTeX build here: Dhanush builds on Overleaf.
- Checks: `ruff check src tests reporting` clean; pytest 749 passed; `repo_audit --history` ok; 14 dry runs (14, 15, 16, 17, 17b, 17c, 17d, 17e, 18, 18b, 19, 20, 21, 25) passed.

## Notebook 20 rerun after #102 (matrix CIs, per-file seed hashes) on main 0f658ba — 2026-12-08

Real Colab run (CPU runtime); numbers read from the Drive `runs/report/RESULTS.md` and Dhanush's printout.
- `RESULTS.md` generated 2026-12-08T07:48:49+00:00 at commit 0f658ba; 8,430 B; SHA-256
  `ab7513630353e5e000a460720f3852f815e8296f96e105248f494d1f65df40a4`. Copied unedited to `docs/RESULTS.md`
  (hash checked after the copy).
- Matrix column "Value [95% CI]": C1 P1 detection 0.7825 [0.7790, 0.7861]; C1 P2 pooled edited IoU
  0.5204 [0.5088, 0.5323] (source `rescore_counts_s42_p2.csv`, `7b4df4e90718`). No row with a CI rule is bare.
  All other matrix rows unchanged from the 7 Dec copy (McNemar Holm 2.59e-44; CP4 dev FAIL; CP6 criterion 1
  PASS, criterion 2 FAIL; ablation 5 PENDING; CP5 validation FAIL, token deletion PASS for both maps; CP8
  generation FAIL; P7 metrics PENDING).
- `phase_c_test` seed rows: each lists its three block files with their own SHA-256 (P1 s42 `dfeafc75…`,
  s123 `99569f78…`, s2026 `8e4f7483…`; P2 `3ee41c03…`, `5f0ed4ae…`, `8ddd6754…`; P3 `ded49986…`,
  `b72adb04…`, `829b4d8e…`) instead of "PENDING". 92 values, 0 PENDING.
- Efficiency: sources Drive-relative; 12 of 28 PENDING (`tranche1_baseline_timings`). The
  `efficiency_flops.json` SHA-256 changed (`e629a600…` → `ba2a8123…`): notebook 20 rewrites the file each run
  and it records the git commit; its values were not re-read here.
- Compute: 0.02 CU by balance (99.16 → 99.14, Dhanush).
- Checks (main 0f658ba + this docs commit): `ruff check src tests reporting` clean; pytest 748 passed;
  `repo_audit --history` ok; 14 notebook dry runs passed (14, 15, 16, 17, 17b, 17c, 17d, 17e, 18, 18b, 19, 20,
  21, 25).

## Matrix CIs and per-file hashes for the seed rows (reporting) — 2026-12-07

Codex P2 on #101 (valid; Dhanush: fix in a reporting PR, not in #101). Code only; nothing run.
- `reporting/results_md.py`: a matrix row whose metric is an `*_estimate` prints `est [lo, hi]` (95% CI)
  from the same table's `_lo` / `_hi` rows, or `est [CI PENDING]` when either is missing or PENDING; the
  CI is never computed in the matrix (P2's comes only from the 17e counts that reproduce the main run).
  Rows with a CI rule: P1 detection mean accuracy and P2 pooled edited IoU. Column header "Value [95% CI]".
- `reporting/tables.py`: the six seed-summary rows of `phase_c_test` name each block file (Drive-relative)
  and list each one's SHA-256 in the same order, instead of `runs/phase_c (blocks)` with "PENDING"; a
  missing block leaves the hash empty (shown PENDING).
- The Drive-relative efficiency source asked for again is already on main (#100).
- Tests: a CI-rule row always shows an interval or "CI PENDING", never a bare number; a pending or missing
  bound gives "CI PENDING"; seed rows carry the three block hashes.
- After merge: notebook 20 on CPU once, then a docs PR copying RESULTS.md.
- Checks (main b250902 + this commit): `ruff check src tests reporting` clean; pytest 748 passed;
  `repo_audit --history` ok; 14 notebook dry runs passed (14, 15, 16, 17, 17b, 17c, 17d, 17e, 18, 18b, 19, 20,
  21, 25).
- SonarCloud S9073 (major) on the new test: composite assertion split in two; ruff clean, reporting tests pass.

## Notebook 17e run (P2/P3 rescore) and notebooks 21, 20 on main 75f11c0 — 2026-12-07

Real Colab runs; numbers read from the notebooks' printouts and the Drive files.
- **17e (L4, labelled, not part of the main run):** provenance code 3, checkpoints 3, tars 2, GPU 3,
  hardware "L4 bf16". Pilot `rescore_s42_p2` reproduced the main run exactly, so the other five blocks ran.
  Every block: dIoU 0.0, TP/FP/FN/TN deltas 0, 0 differing images (none only in the rescore or only in the
  main run), 0 rows whose pixel total differs from the image's H × W; P3 unseen methods (4,800) also MATCH.
  Main-run files unchanged: 15.

  | Block | Images | Minutes | Images/s | Counts CSV SHA-256 |
  |---|---|---|---|---|
  | s42 P2 | 2,434 | 5.49 | 8.27 | `7b4df4e9071843e8346d98698fed76a3c2e9852ae1b32334894b650c824cb2ab` |
  | s42 P3 | 6,000 | 7.34 | 13.64 | `2831c1ffe131b0799493ef16490aacb32f37db8b4e8cc3e1bd74d25ea2f4d073` |
  | s123 P2 | 2,434 | 4.97 | 8.31 | `74a433ded0160f0e4a4e893287891777aa8b30c45ea2775caa4fd7afe2fe09be` |
  | s123 P3 | 6,000 | 7.32 | 13.68 | `f7428b5efbf48e4fe807a91c512aa42a26c5a5c28d09c3a5dc339d5bac1afda1` |
  | s2026 P2 | 2,434 | 4.97 | 8.32 | `df88a227a9e10f6b8065de0c446c7d1b2b8d0984e35bd41b2c5a6dc5788534f4` |
  | s2026 P3 | 6,000 | 7.36 | 13.6 | `153bf08d92db443aa1f83706e16b094ff2b9d87e02e917ac3b0724b488f2e49e` |

  Result `runs/phase_c/phase_c_rescore_p2p3.json`. Compute: 0.6662 h wall, 1.466 CU by the record (2.2 CU/h;
  about 1.83 at the measured 2.74 CU/h); balance after 99.21 (before not read).
- **21 (CPU):** one code hash (src `4030c72…`), "L4 bf16"; the six rescore CSVs and the main run's per-image
  CSVs as inputs. P1 rows unchanged. Pooled edited IoU [95% CI] (10,000 resamples; P2 unit the image,
  `pooled-checked`; P3 unit the BR-Gen source image, `per-image-checked`):

  | Seed | P2 all (2,434) | P3 unseen methods (4,800) | P3 all (6,000) |
  |---|---|---|---|
  | 42 | 0.5204 [0.5088, 0.5323] | 0.3964 [0.3749, 0.4132] | 0.3889 [0.3674, 0.4058] |
  | 123 | 0.5214 [0.5097, 0.5334] | 0.3944 [0.3725, 0.4119] | 0.3844 [0.3624, 0.4017] |
  | 2026 | 0.5180 [0.5064, 0.5297] | 0.3706 [0.3499, 0.3872] | 0.3606 [0.3401, 0.3770] |

  Point values equal the main-run blocks.
- **20 (CPU):** `phase_c_test` 92 values, 0 PENDING (was 40 values, 2 PENDING); C1 P2 row REPORTED (0.5204,
  `rescore_counts_s42_p2.csv`); efficiency rows now name `runs/phase_c/block_timings.json` (Drive-relative);
  efficiency 12 of 28 PENDING (baseline timings). Open matrix rows: ablation 5 and P7 metrics.
  `docs/RESULTS.md` replaced with the Drive file unedited (7,494 B, SHA-256 `e39f981a82fa…`).
  Noted, not changed: the `runs/phase_c (blocks)` source row shows "PENDING" in its SHA-256 column though
  its 6 values are reported (it stands for several block files, so it has no single hash).
- Compute for 21 + 20: 0.05 CU by balance (99.21 → 99.16).
- Checks (docs only): `ruff check src tests reporting` clean; pytest 745 passed; `repo_audit --history` ok; 14
  notebook dry runs passed.

## P2/P3 rescore for pooled-pixel CIs: notebook 17e with a pilot, reporting checks — 2026-12-07

Code only; nothing run on a GPU. Rules in `docs/ANALYSIS_PLAN.md` (amendment "7 Dec 2026 — P2 / P3 per-image
counts"), written in this PR before any run.
- Main run's code: src tree `4030c72…` = commit `13b239c` (#75). `git diff 13b239c` of `src/` touches only
  `eval/phasec.py` (CSV hashing in `run_block`; `mask_audit`; `item_from_row` resizes a mask only when its
  size differs from the image, the P3b fix; `p3b_summary`) and `eval/p6data.py` (`align_item`, a refactor of
  `_aligned`). Tiling (`TILE_BATCH` 32), `mask_record`, `pooled`, `pixel_summary`, `p3_summary`, `score`,
  `prefetch`, `runner` and the models are unchanged. Every main-run P2/P3 mask matched its image (a mismatch
  crashed P3b), so the resize branch cannot fire on P2/P3: exact reproduction is possible.
- Main-run settings copied and asserted in 17e: unified model alone (no probe), prefetch 6 workers / depth
  64 (order-preserving), 32 tiles per batch, L4 bf16, PyTorch's default cuDNN flags (notebook 17 set none),
  checkpoint and tar SHA-256 equal to each main block's provenance.
- `eval/rescore.py`: per-image count rows; `reproduce` needs the same image ids as the main run's per-image
  CSV (P2 label, P3 per-image IoU), every saved pooled ratio to 1e-12 and identical TP/FP/FN/TN (recovered
  from the main block's ratios); `diff_report`; `run_with_pilot` (seed 42 P2 first, the rest only after an
  exact pilot).
- Notebook 17e: both tars staged before any GPU cell, each copy retried up to 3 times with its hash checked,
  a dropped Drive mount stops at once; `staged <block>` printed per block; own files only, main-run files
  (blocks, gate, per-image CSVs) checked unchanged at the end. Dry run: pilot and five blocks reproduce
  their fake main-run blocks; a tampered reference stops after the pilot; a changed image id is caught.
- Reporting: notebook 21 recomputes every check from the CSVs (including the main run's per-image CSV) and
  gives pooled IoU / F1 CIs (P2 unit the image; P3 the BR-Gen source image); 54 rows in `phase_c_test`.
- Efficiency rows from the timings block now name `runs/phase_c/block_timings.json` (Drive-relative) as
  their source (`tables.drive_relative`). RESULTS.md is not copied now; notebook 20 reruns once after the
  rescore.
- CU (estimates, 2.74 real CU/h): pilot alone ≈ 0.8; all six blocks ≈ 2.65; cap 3.0 real (2.4 counted).
- Checks: `ruff check src tests reporting` clean; pytest 740 passed; `repo_audit --history` ok; 14 notebook
  dry runs passed (14, 15, 16, 17, 17b, 17c, 17d, 17e, 18, 18b, 19, 20, 21, 25).
- SonarCloud fixes (pushed under the standing rule): S1192 critical (`MAIN_HARDWARE` constant in 17e), S3776
  critical (`tables._pixel_rows` split, same rows), S5778 major (one call per `pytest.raises`). Checks rerun:
  same results (740 passed, audit ok, 14 dry runs).
- Codex P2 (pushed on Dhanush's word): the total used to recover the main run's counts came from the rescore,
  so counts scaled by a common factor passed (shown by a test: doubled counts reproduce every ratio). Now
  each image's TP + FP + FN + TN must equal its H × W from the staged file (`rescore.pixel_totals`), recorded
  per block; notebook 21 keeps the CI PENDING without it. ANALYSIS_PLAN amendment updated (still before any
  run). Checks rerun: ruff clean; pytest 741 passed; audit ok; 14 dry runs passed.
- SonarCloud S3776 critical on `phase_c_stats._rescore_rows` (complexity 17): split into
  `_provenance_problem` and `_reproduced`, same checks in the same order. Checks rerun: 741 passed, audit ok,
  14 dry runs.
- Graphify P2s (pushed on Dhanush's word, "fix both; P2 on stated checks"): (1) notebook 21 printed
  `p2_ci['why']`, a `KeyError` once a rescore reproduces; now `phase_c_stats.headline_text` prints the
  interval or PENDING, with a test on reproduced CIs. (2) P3 per-image TP / FP / FN are now checked exactly
  (`rescore.image_counts` from the main CSV's px_iou, px_share, px_pred_share); a test moves counts between
  two images with pooled sums and per-image IoU kept, and it fails. P2 per-image counts are not in the main
  run's files: P2 CIs rest on pooled counts, ids, labels and totals, labelled `pooled-checked` (ANALYSIS_PLAN).
  Checks rerun: ruff clean; pytest 745 passed; audit ok; 14 dry runs passed.
- SonarCloud S125 major (a formula in a comment read as code, `rescore.image_counts`): reworded as prose (comment only). Rerun: pytest 745 passed; audit ok; 17e and 21 dry runs passed.

## Notebooks 21 and 20 run on main (`87a08db` / `84f2f56`) — 2026-12-07

CPU runtime, Dhanush. Read from Drive `runs/report/` (read-only).
- Notebook 21 (`87a08db`): 0.2409 h, about 0.019 CU by rate (record `compute_stats.json`; balance not read).
- Notebook 20: the first attempt on `87a08db` stopped in cell 4 (`SafetensorError: header too large`, Hugging
  Face cache on Drive; fixed in PR #98). Rerun on `84f2f56`: 0.2699 h, about 0.022 CU by rate.
- `docs/RESULTS.md` replaced by the Drive file unedited (SHA-256
  `08980f48c416bb74e685c03071bd0939856d516e116b156a658240272bf01c99`). Claims–evidence matrix unchanged from
  4 Dec; `phase_c_test` 2 of 40 PENDING (P2/P3 CIs); new sections verifier, risk_coverage, efficiency.
- Efficiency (`efficiency_flops.json`, config base): 165.511734272 GFLOPs per 256 × 256 tile (semantic branch
  155.868, fusion 6.456, decoder 2.151, trace 0.990, class head 0.035, views 0.012); 322,706,209 parameters,
  19,526,433 trainable (both models share one network). From the timings block (L4 bf16, batch 32): unified
  123.7 tiles/s, detection 123.5; 86.96 P1 images/s; peak GPU memory 2.007 / 2.009 GB. Run baselines: 12 values
  PENDING until Tranche 1.
- Risk-coverage (diagnostic; P1 test, AURC lower is better): detection raw 0.0669 vs its probe 0.1079,
  harmonized 0.0731 vs 0.1215; unified raw 0.0297 vs 0.0392, harmonized 0.0393 vs 0.0561. Accuracy on the
  most confident 50%: detection 0.9748 vs probe 0.8933; unified 0.9842 vs 0.9672. Full coverage equals the
  reported accuracies (detection 0.7825, unified 0.8881).
- Verifier (flagged masks excluded): region-claim HR-GT first pass → final, P6 0.1673 → 0.1614, P6_mllm
  0.1404 → 0.1309; verdict-claim HR-GT unchanged (0.1839 P6, 0.1811 P6_mllm).
- Known cosmetic issue, fixed in the next code PR (Dhanush, 7 Dec): efficiency rows from the timings block
  show the absolute Colab path of `block_timings.json` as their source instead of the Drive-relative path.
- Checks before the push: `ruff check src tests reporting` clean; pytest 725 passed; `repo_audit --history` ok;
  13 notebook dry runs passed.

## Notebook 20 fix: Hugging Face cache off Drive — 2026-12-07

- Dhanush's notebook 20 run on main `87a08db` (after notebook 21 finished) stopped in cell 4 (FLOPs) with
  `SafetensorError: Error while deserializing header: header too large`.
- Cause (mine, PR #97): cell 4 set `model.semantic.cache_dir` to `paths.cache / 'hf'` on Google Drive. Drive
  stores Hugging Face's cache symlinks as small text files; the weights' hash check reads the real blob and
  passes, but `from_pretrained` opens the snapshot's `model.safetensors` link and reads text as the header.
  Notebooks 05 and 06 already use the local disk for this; the dry run builds the tiny model, so CI could not
  catch it.
- Fix: `HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')` (the notebook 06 rule), and a
  source test. No change to `src/`, results or any rule.
- Checks: `ruff check src tests reporting` clean; pytest 725 passed; `repo_audit --history` ok; 13 notebook dry
  runs (14, 15, 16, 17, 17b, 17c, 17d, 18, 18b, 19, 20, 21, 25) passed.

## Reporting: verifier and efficiency tables, risk-coverage, figure CSVs — 2026-12-07

- CPU only, 0 CU. Assessment item 1 (Dhanush, 7 Dec), plus the CPU half of item 2. No frozen rule, gate
  or threshold changed; the one new diagnostic is a dated amendment in `ANALYSIS_PLAN.md` (7 Dec 2026).
- Already in place before this PR: P3b in the registry (`p3b_postfreeze`, its own labelled table, PR #93);
  HR-GT split into verdict and region claims and verdict accuracy, per variant, on P6 and P6_mllm (the 486
  checkable images; flagged masks excluded, plus the sensitivity sets).
- New:
  - `tables.verifier`: first pass (no verifier) vs final (grounded) on the same images: images, checkable and
    wrong claims, HR-GT for all / verdict / region claims, verdict accuracy; first-pass claims, GR, HR-E,
    limitation claims, and rejections per rule and per rule × region kind, enumerated from the notebook 18
    log (`cp6_reports_seed42.json`), never from a typed list. `explanations` also gains the `images` count.
  - `stats.risk_coverage` (diagnostic) → `phase_c_stats` (per head, version, and the probe) →
    `tables.risk_coverage` + figure `risk_coverage_p1`.
  - `reporting/efficiency.py`: FLOPs per 256 × 256 tile (`FlopCounterMode`, 2 FLOPs per multiply-add) and
    parameter counts, from the config only (no checkpoint); notebook 20 writes
    `runs/report/efficiency_flops.json` (new registry input). `tables.efficiency` adds parameters,
    tiles/s, images/s and peak GPU memory from the Phase C `timings` block, now read through the registry
    with the other Phase C blocks (same code hash and hardware check). NPR, AIDE and TruFor rows are
    PENDING until their Tranche 1 timings exist.
  - `figures.bars` and the new `figures.risk_coverage` write `<name>.csv` (the exact plotted rows, with
    source, key and SHA-256) beside the PNG and PDF.
  - Notebook 20 (generator): a FLOPs cell (CPU; downloads the pinned CLIP and EfficientNet weights to build
    the network), the three new tables with captions, two new figures, dry-run asserts.
- Tests: risk-coverage by hand (AURC, ties, full coverage = plain accuracy); verifier rows and rejection
  enumeration, PENDING when the log is missing; efficiency rows and PENDING baselines; risk-coverage rows for
  model and probe; figure CSVs; FLOPs and parameters on the tiny model; Phase C stats carry risk-coverage and
  the timings block.
- SonarCloud on the first push: 1 critical (S3776, `tables.risk_coverage` complexity 29 → split into
  `_risk_source` and `_risk_rows`, same rows) and 6 major (S9073 composite asserts in the new tests, split);
  1 minor (S7519, notebook 20 dict comprehension → a per-key copy). Fixed in the second push.
- Codex P2 (Dhanush: push now): the efficiency table read parameter counts from the Phase C `timings` block,
  so they stayed PENDING whenever that block was missing although notebook 20 counts them on the CPU. Now
  `params_total` / `params_trainable` (with FLOPs) come from `efficiency_flops.json`; only batch, throughput
  and peak memory come from the timings block. New test: parameter rows are filled with no timings block.
- Checks before the push: `ruff check src tests reporting` clean; pytest 724 passed (723 before the P2 fix); `repo_audit --history` ok;
  13 notebook dry runs (14, 15, 16, 17, 17b, 17c, 17d, 18, 18b, 19, 20, 21, 25) passed.

## Baseline availability check and Tranche 1 revision — 2026-12-04

- 0 CU, docs only. Read the README and licence of NPR, AIDE, UnivFD, FatFormer, TruFor and NFA-ViT (BR-Gen
  repo); the table and decisions are in `docs/COMPUTE_PLAN.md` ("Baseline weights check").
- Tranche 1, T1-b: "UnivFD and one recent detector" → NPR and AIDE with released GenImage SD v1.4 weights
  (AIDE only if its folder holds an SD v1.4 checkpoint). Same 2 × 0.45 h, so Tranche 1 stays 16.7 / cap 18.4.
- UnivFD and FatFormer: published numbers only (ProGAN weights). NFA-ViT: not run on P3 (weights trained on
  BR-Gen; Baidu-only).
- Not verified here: the Google Drive folders and the TruFor zip (the sandbox proxy refuses Google Drive and
  grip.unina.it). They are checked in Colab by a CPU cell that writes `runs/baselines/weights_record.json`.
- No code change. Checks before the first push: `ruff check src tests reporting` clean; pytest 715 passed; `repo_audit --history` ok; 13 notebook dry runs (14, 15, 16, 17, 17b, 17c, 17d, 18, 18b, 19, 20, 21, 25) passed.
- **Codex P2 on #96 (Dhanush: "Published for P1 raw"):** the spec's Baselines rule uses published GenImage SD
  v1.4 numbers where they exist, so NPR and AIDE are not re-run on P1 raw (published, not re-run). Their released
  SD v1.4 weights run only on P1 harmonized and P4, labelled zero-shot: ≈ 0.32 h each (25k of the 35k image
  passes), 1.8 CU. Tranche 1 16.7 → **16.0**, cap 18.4 → **17.6**; T1 + T2 26.3 / 29.0; all three 36.6 / 40.4.
- **Weights cell run (Colab, CPU, 4 Dec 21:40 UTC):** 0.0061 h, 0.0005 CU by rate (balance before/after not
  given); errors none. NPR 5 files, TruFor zip, UnivFD `fc_weights.pth` downloaded and hashed (full SHA-256 in
  `COMPUTE_PLAN.md`, "Weights confirmed"). AIDE folder listed only: `GenImage_train.pth`, `progan_train.pth`,
  `sd14_train.pth` → an SD v1.4 checkpoint exists, AIDE stays in T1-b; its download is the next cell run.
- **AIDE checkpoint (Colab, CPU, 7 Dec):** gdown download of `sd14_train.pth` failed on Drive's quota lock
  ("Too many users have viewed or downloaded this file recently"; 0.0121 h, 0.0010 CU by rate; balance 101.12
  after, before not given). Dhanush made a Drive copy; the hash cell then recorded 3,592,077,976 B, SHA-256
  `382a50d199541db79d4bb4f3b1647e69289dff3e88eb2d6907081f6f12f91989` (12:39:42 UTC; 0.0238 h, 0.0019 CU by rate).
  Weights work in total ≈ 0.0034 CU by rate. `GenImage_train.pth` and `progan_train.pth` not used.
- Checks before the third push: `ruff check src tests reporting` clean; pytest 715 passed; `repo_audit --history` ok; 13 notebook dry runs passed.
- Checks before the second push: `ruff check src tests reporting` clean; pytest 715 passed; `repo_audit --history` ok; 13 notebook dry runs (14, 15, 16, 17, 17b, 17c, 17d, 18, 18b, 19, 20, 21, 25) passed.

## Notebook 20 rerun on main `d150c0d` (CPU) — 2026-12-04

- Rerun after #94 (`tables.fmt_float`), 20:22 UTC: CPU, 0.2386 h; 0.019 CU by rate (0.08 CU/h). Dhanush read the balance as 1.13 before and after; at the rate it should show about 1.11, so that reading is recorded as unverified (possibly delayed) and the cost is taken by rate.
- The one change in `RESULTS.md`: the C1 detection-vs-probe McNemar Holm p-value now prints **2.59e-44** (was "0.0000"). Every other matrix row, source and SHA-256 is unchanged; PENDING values 2 of 40.
- `docs/RESULTS.md` replaced with the run's file unedited (5,664 bytes, SHA-256 `4b8f481ff60b…`).
- No code change in this entry.
- Checks before the push: `ruff check src tests reporting` clean; pytest 715 passed; `repo_audit --history` ok; 13 notebook dry runs (14, 15, 16, 17, 17b, 17c, 17d, 18, 18b, 19, 20, 21, 25) passed.

## Reporting: small values no longer print as 0.0000 — 2026-12-04

- Codex P2 on #94 (Dhanush: "fix it now"): `RESULTS.md` showed the detection-vs-probe Holm p-value 2.59e-44 as "0.0000", because `results_md._value_text` and `tables.cell` (TeX) formatted every float with 4 decimals.
- New `tables.fmt_float`: fixed point with 4 decimals, or scientific notation with 3 significant digits (`2.59e-44`) when a non-zero value would round to zero. Used by both writers. CSVs keep full precision, as before; the integrity check (notebook 25) reads the CSVs, so it is unaffected.
- Test: `test_small_floats_are_not_rounded_to_zero` (7 cases, including 0.0, the 5e-5 boundary and a negative value).
- `docs/RESULTS.md` in this PR is still the 19:16 UTC file; it changes only after notebook 20 is rerun on the merged code (CPU, about 0.02 CU).
- Checks before the push: `ruff check src tests reporting` clean; pytest 715 passed; `repo_audit --history` ok; 13 notebook dry runs passed.

## Notebooks 21 and 20 run on main `a993f81` (CPU) — 2026-12-04

- **Notebook 21 (statistics), 18:55 UTC:** CPU, 0.2648 h; 0.02 CU by balance (1.17 → 1.15; 0.021 by rate). One code hash (src `4030c72…`) and hardware "L4 bf16" across all Phase C inputs; 10,000 bootstrap resamples.
  - P1 test (20,000 images), mean accuracy [95% CI] vs own CLIP probe, McNemar exact, Holm over 4:
    - unified s42 raw 0.8881 [0.8843, 0.89185] vs 0.8911 [0.88705, 0.8952]; discordant 880 / 940; p 0.1667, Holm 0.3333; ECE 0.0307;
    - unified harmonized 0.87105 [0.8671, 0.8749] vs 0.87045 [0.86605, 0.87475]; 985 / 973; p 0.8037, Holm 0.8037; ECE 0.0408;
    - detection raw 0.7825 [0.77895, 0.78605] vs 0.8128 [0.80885, 0.8167]; 639 / 1245; p 6.48e-45, Holm 2.59e-44; ECE 0.1493;
    - detection harmonized 0.7754 [0.7718, 0.779] vs 0.79755 [0.79355, 0.8015]; 682 / 1125; p 1.46e-25, Holm 4.38e-25; ECE 0.1549.
  - Seeds (42/123/2026): P1 raw 0.8834 ± 0.0047; P2 edited IoU 0.5199 ± 0.0018; P3 unseen methods 0.3871 ± 0.0143. P2/P3 CIs PENDING (no per-image TP/FP/FN in the blocks).
  - Reading: the detection model is below its probe on the test subset too (as at CP4 G1 on dev); the unified model does not differ from its probe.
- **Notebook 20 (tables, RESULTS), 19:16 UTC:** CPU, 0.2423 h; 0.02 CU by balance (1.15 → 1.13; 0.019 by rate). `phase_c_test` 40 values, 2 PENDING (P2/P3 CIs), equal to notebook 21's; P3b post-freeze rerun in its own labelled table (37 values).
  - Matrix: C1 P1 detection test 0.7825 REPORTED; detection vs probe Holm p shown as "0.0000" (true 2.59e-44; 4-decimal formatting); C1 P2 test PENDING; CP4 dev FAIL. C2 CP6 criterion 1 PASS, criterion 2 FAIL; ablation 5 PENDING. C3 CP5 validation FAIL; token deletion (decoder, Grad-CAM++) PASS. C4 CP8 drop rule FAIL; P7 metrics PENDING.
  - `docs/RESULTS.md` replaced with the run's file unedited (SHA-256 `e14e393bce9d…`).
- Balance now **1.13 CU**. No code change in this entry.
- Checks before the push: `ruff check src tests reporting` clean; pytest 708 passed; `repo_audit --history` ok; 13 notebook dry runs (14, 15, 16, 17, 17b, 17c, 17d, 18, 18b, 19, 20, 21, 25) passed.

## Reporting: the labelled P3b post-freeze rerun in the input registry — 2026-12-04

- `reporting/inputs.py`: new named input `p3b_postfreeze` = `runs/phase_c/block_p3b_postfreeze.json` (notebook 17d). Not a Phase C main-table block: its code hash differs from the main run (`2424a6a…` vs `4030c72…`), so it never goes through `registry.phase_c_blocks`. `hardware_of` also reads a block's `_provenance.hardware_label` ("L4 bf16").
- `reporting/tables.py`: new table `p3b_postfreeze`, titled "P3b post-freeze rerun (labelled; not part of the main run)": label, checks, 3-class accuracy / macro F1 / per-class F1, the 3×3 confusion, tampered-pixel metrics with the aspect-flagged masks excluded (pre-registered rule) and included (sensitivity), mask audit counts. The whole table is PENDING if the block's `checks.all_pass` is not true. `check_t4_isolated` now also refuses P3b rerun rows in any other table. Not added to the claims–evidence matrix (no pre-registered criterion).
- `reporting/results_md.py`: the table's section uses its labelled title. Notebook 20 (generator): caption, dry-run asserts.
- Tests: own table only, values read from the fake block, PENDING when missing or when its checks failed, refusal in another table, `hardware_of` on a block.
- Read on the real block (Drive, read-only, not committed): 37 values, 0 PENDING, hardware "L4 bf16"; accuracy 0.6605, macro F1 0.6700983193168987, the confusion and edited IoU 0.26714905519264276 (excl. flagged, 1,874 images) / 0.2661360811868718 (incl., 2,000) match the 17d record.
- Checks: ruff all checks passed; pytest 708 passed; repo audit no findings; 13 dry runs (14, 15, 16, 17, 17b, 17c, 17d, 18, 18b, 19, 20, 21, 25) passed.
- SonarCloud S1192 (critical) on the PR: "flagged masks excluded" repeated 3 times in `reporting/tables.py`; now constants `FLAGGED_EXCLUDED` / `FLAGGED_INCLUDED`, outputs unchanged. Checks rerun: see the next line.
- Checks after the fix: ruff all checks passed; pytest 708 passed; repo audit no findings; the same 13 dry runs passed.

## Compute plan and EviGround v2 pre-registration (docs only) — 2026-12-04

- `docs/COMPUTE_PLAN.md` (new): CU for (1) detection seeds 123/2026, (2) CP7 baselines on the same splits, (3) Phase F, (4) EviGround v2 seed 42, from measured wall hours × 2.74 CU/h; proposed cap 67.4 CU, pending approval. No GPU run until then.
- `docs/ANALYSIS_PLAN.md`: dated amendment (4 Dec 2026) pre-registering v2 (full SD v1.4 pool; context-crop share 2/3 on AI bases), its primary metric, dev-only evaluation, seed 42 first, no iteration, and the stop condition. v1 P2 dev references read from Drive `cp4_generalization_gate_seed42_ctx.json` (edited IoU 0.5101, misses 0.3148, real-base IoU 0.7471, over-marking all 0.1339, real bases 0.0347).
- `docs/EXPERIMENT_LOG.md`: note that no cap beyond the 1.17 balance is in force.
- **Revision after Dhanush's review (same day):** Stage 1 used the unified per-seed time; now detection 2 × 1.547 h = 8.5 CU (Stage 1 11.1 CU). The 1.405 h basis row was P1 dev only (P2 off), corrected. Setup rule stated (session rows include setup; each block-built session + 0.7 CU). Re-scoped into tranches with caps +10%: T1 16.7 → 18.4 (detection seeds; UnivFD + one of AIDE/FatFormer on P1 and P4; TruFor on P2/P3/P3b; no NFA-ViT; CNNSpot/DIRE published only), T2 semantic-only 10.3 → 11.4, T3 trace-only 10.3 → 11.4 (separate approval); T1+T2 cap 29.8, all three 41.2. v2 moved out and marked deferred in `ANALYSIS_PLAN.md` (its estimate, now 21.1 CU with the v1 P2-dev recompute, kept for reference). CPU-only work listed to run before any tranche.
- Checks: ruff all checks passed; pytest 705 passed; repo audit ok; 13 dry runs (14, 15, 16, 17, 17b, 17c, 17d, 18, 18b, 19, 20, 21, 25) passed.
- Checks on the revision: ruff all checks passed; pytest 705 passed; repo audit ok; the same 13 dry runs passed.

## Notebook 17d run: P3b post-freeze rerun — 2026-12-04

Labelled post-freeze rerun (option A; not part of the main run), notebook `17d_p3b_postfreeze.ipynb` on main `4a5c605`, L4 bf16. Results read from `runs/phase_c/phase_c_p3b_postfreeze_seed42.json` and `block_p3b_postfreeze.json` (13:19 UTC).

- **Attempt 1 (failed, nothing scored):** `OSError: [Errno 107] Transport endpoint is not connected` 0.45 min into the block, while the 3.4 GB P3b tar was being copied from Drive (`testcache.stage`; the Drive mount dropped). No block file; record 0.0219 h (0.048 CU at 2.2 CU/h). Its two files are kept on Drive as `phase_c_p3b_postfreeze_seed42_attempt1.json` and `compute_phase_c_p3b_postfreeze_attempt1.json`. Not a code defect; rerun unchanged.
- **Attempt 2 (done):** staging 2.95 min; block 19.76 min; scoring 967.8 s for 6,000 images (89,444 tiles, at most 580 per image; 6.2 images/s); peak GPU 2.005 GB, CPU RAM 3.561 GB. Main-run files unchanged (SHA-256 checked).
- **Provenance:** code src `2424a6abc9fa…` (main run `4030c7271de7…`; `code_differs_from_main_run: true`), configs `f5559a6e5081…` (same), notebook `29f0ebc85b14…`; checkpoint `48df4d47ee07…` and tar `471f7e09ed10…` = the main run's; main gate PASS on `L4 bf16`. CSV `p3b_unified_postfreeze_seed42.csv`, SHA-256 `1299198b2f7903b927a199b0a99eff6d3420bcad8d9d6ae74c699ca3cacfdad9`.
- **Mask audit (2,000 SID-Set masks):** same size 1,872; resized within the 2% rule 2 (1024×1018 and 1012×1024 on 1024×1024); aspect > 2%, resized and flagged 126; missing 0; unreadable 0. Consistency checks: all pass (one record per row, every audited mask scored, resized and flagged counts match the audit, no non-finite value).
- **Image level (6,000; 2,000 per class), unified model seed 42:** accuracy 0.6605; macro F1 0.6701 (real 0.7093, generated 0.7180, edited 0.5830).

| True \ predicted | real | generated | edited |
|---|---|---|---|
| real | 1,415 | 12 | 573 |
| generated | 1 | 1,133 | 866 |
| edited (SID-Set tampered) | 574 | 11 | 1,415 |

- **Tampered pixels** (pre-registered rule: the 126 flagged masks excluded; included as sensitivity):

| Metric | Excl. flagged (1,874 images) | Incl. flagged (2,000) |
|---|---|---|
| Edited IoU (DiffSeg30k mIoU) | 0.2671 | 0.2661 |
| Two-class mIoU | 0.5675 | 0.5649 |
| Pooled pixel F1 | 0.4217 | 0.4204 |
| Missed share of tampered pixels | 0.6714 | 0.6654 |
| Wrongly marked share of pixels | 0.0322 | 0.0362 |
| Pixel AUC | 0.8158 | 0.8109 |
| Mean boundary F1 | 0.0592 | 0.0580 |
| Tampered images called edited | 0.6953 | 0.7075 |

- **Compute:** **1.00 CU by balance** (2.17 → 1.17, Dhanush): attempt 1 and setup 0.10 (2.17 → 2.07, `CU_BALANCE_START` of attempt 2), attempt 2 0.90 (2.07 → 1.17); the record says 0.736 (0.3345 h × 2.2 CU/h), so about 2.69 CU/h measured. Balance left **1.17**.

Docs-only record (this entry, the ledger row, CHECKPOINTS). Checks on main `4a5c605` + these docs: ruff all checks passed; pytest 705 passed; repo audit ok; 13 dry runs (14, 15, 16, 17, 17b, 17c, 17d, 18, 18b, 19, 20, 21, 25) passed.

## Notebook 17d: labelled post-freeze P3b rerun (option A) — 2026-12-04

P3b was not scored in the main Phase C run (3 Dec: SID-Set mask 1024×1018 on a 1024×1024 image; `ValueError` in `mask_record`, 3.03 min, recorded in `phase_c_seed42_session1_2026-12-03.json`). Option A (Dhanush and his research lead, 3 Dec): rerun it after Phase C on the fixed code, labelled, in its own files. New notebook `17d_p3b_postfreeze.ipynb` (L4 bf16; estimate 0.7 counted CU ≈ 0.85 real CU at 2.74 CU/h):

- **One block, own files:** `block_p3b_postfreeze.json`, `p3b_unified_postfreeze_seed42.csv` (SHA-256 in the block), `phase_c_p3b_postfreeze_seed42.json`, `compute_phase_c_p3b_postfreeze.json`. Main-run files (`block_p3b.json`, `phase_c_seed42.json`, `compute_phase_c.json`, the gate record) are only read; their SHA-256 is checked unchanged at the end.
- **Pre-flight, before any staging:** an L4; balance ≥ 1.0 CU; the main run's gate passed on `L4 bf16` (`gate.require_pass`); the main run's provenance (`block_s42_p1.json`) has label `L4 bf16`; **the checkpoint and the P3b tar are the main run's** (checkpoint `48df4d47…`, tar `471f7e09…` on Drive, read 4 Dec): only the code differs. RAM ≥ 12 GB, disk ≥ 15 GB, GPU ≥ 14 GB.
- **Before scoring:** `phasec.mask_audit` on every SID-Set mask (6,000 images, 2,000 masks in the tar manifest); stops if any is missing or unreadable.
- **After scoring, recorded (not asserted, so results are always saved):** one record per row and = manifest images; every audited mask scored and = manifest masks; resized and flagged counts match the audit; no non-finite value.
- **Result file:** the label, the main run's code hash and hardware label, `code_differs_from_main_run`, the failed attempt (file SHA-256 and its p3b entry), resources, block log with peak GPU/CPU memory.
- **Dry run** (fake world with the real manifest's labels real / generated / edited): same-size mask, a mask 96×127 on 96×128 (resized, not flagged) and 96×96 on 96×128 (flagged, excluded from `tampered_pixels`, in `tampered_pixels_incl_flagged`); block reused on the same inputs; a gate on other hardware is refused.
- Test: `tests/test_notebook_gpu_metadata.py` (L4 metadata; own file names, gate and main-run pins in the source). CI step added.

| Check | Result |
|---|---|
| `ruff check src tests reporting` | All checks passed |
| `python -m pytest -p no:warnings -o addopts="" -q` | 705 passed |
| `python -m eviground.utils.repo_audit --history` | ok: true |
| `EVIGROUND_DRY_RUN=1` nbmake: 14, 15, 16, 17, 17b, 17c, 17d, 18, 18b, 19, 20, 21, 25 | 13 passed |

SonarCloud on `7b7b6d9` (quality gate passed, 2 new issues) fixed: 2 × S9073 major (composite assertions in the new notebook 17d test, split). Checks rerun: ruff all passed; pytest 705 passed; audit ok; 13 dry runs passed.

## Post-Phase C fixes: P3b mask alignment, SID-Set mask audit, gate label, CC staging, CSV SHA-256 — 2026-12-04

Phase C ended on 4 Dec (Dhanush); the main freeze on `src/`, `configs/` and notebook 17 is over. This changes the Phase C code hash, so the finished blocks keep their recorded provenance and are not rerun.

- **P3b fix** (`phasec.item_from_row`): a mask whose size differs from its image is resized by `p6data.align_item` (the notebook 14 rule; nearest, > 0) and its original size recorded in `mask_resized_from`. SID-Set masks whose aspect ratio differs by more than 2% are resized and flagged `mask_aspect_mismatch` (the pre-registered rule of 24 Nov); elsewhere such a mask stops the run. `p3b_summary` reports `tampered_pixels` without flagged masks, `tampered_pixels_incl_flagged` (sensitivity), `masks_resized` and `masks_aspect_flagged`. Masks of the same size are unchanged, so no block already scored changes.
- **Regression test:** mask 1024×1018 on a 1024×1024 image (the 3 Dec P3b failure) is resized to 1024×1024, not flagged (aspect difference 0.6%), and `mask_record` runs on it.
- **SID-Set mask-path audit** (`phasec.mask_audit`): every row with a mask path — exists, decodes (PIL `verify`), size vs image (same / resized / aspect mismatch), missing or unreadable uids. The P3b block runs it before scoring, stops if any mask is missing or unreadable, and stores the audit in the block.
- **Gate header** prints "Phase C gate, <hardware label>" (it printed "T4 gate" on the L4).
- **CC block:** the P6 evidence bundles are copied to the local disk once (they were read from the Drive mount, 64.75 min on 3 Dec), and progress is printed every 100 images.
- **CSV SHA-256:** `phasec.run_block` stores `csv_sha256` of the block's CSV; `reporting.phase_c_stats.csv_mismatch` refuses a CSV whose SHA-256 differs from it. Phase C blocks written before this have no `csv_sha256` and keep the existing check.
- **Dry run:** the fake SID-Set tampered mask is 96×127 on a 96×128 image; notebook 17 asserts it is resized, counted in `tampered_pixels`, and that p3b, p4 and cc carry a 64-hex `csv_sha256`.

| Check | Result |
|---|---|
| `ruff check src tests reporting` | All checks passed |
| `python -m pytest -p no:warnings -o addopts="" -q` | 703 passed |
| `python -m eviground.utils.repo_audit --history` | ok: true |
| `EVIGROUND_DRY_RUN=1` nbmake: 14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 20, 21, 25 | 12 passed |

SonarCloud on `774c0a4` (quality gate passed, 3 new issues) fixed: S3776 critical (`csv_mismatch` complexity 17 → the P1 table comparison moved into `_table_mismatch`), S7632 (the `noqa` comment in `mask_audit`), S9073 (a composite assertion split). Checks rerun: ruff all passed; pytest 703 passed; audit ok; 12 dry runs passed.

## Phase C resume session run (notebook 17, L4 bf16) — 2026-12-03/04

Read from Drive `runs/phase_c/` (the block files and `compute_phase_c.json`, written 00:52:55 UTC 4 Dec) and the cell 11/12 output Dhanush sent. Numbers as measured; no interpretation.

- **Recipe (no code edit):** session-1 records backed up on Drive (`*_session1_2026-12-03.json`); cells 1–6 run (stage A reused, gate recomputed, PASS); cells 7–10 skipped (stage B files stay on Drive; P3b not run); balance B1 read; cell 11 (stage C) run; balance B2 read; a scratch cell raised `CU_CAP` 11 → 12.60 (logged deviation, Dhanush 3 Dec) and the session cap; cell 11 rerun (seed 123 reused); cell 12 (record + release); balance B3 read.
- **Provenance:** every s42 / s123 / s2026 block has the same code hash as session 1 (src `4030c7271de7…`, configs `f5559a6e…`, notebook 17 `efece1c…`) and hardware "L4 bf16". Checkpoints: unified s42 `48df4d47…`, s123 `bb2cfab6…`, s2026 `179dfc69…`.
- **Blocks done in this session** (minutes, images/s; "—" = not read):

| Block | Min | Images/s |
|---|---|---|
| s123_p1 | 19.48 | 27.3 |
| s123_p2 | 5.71 | — |
| s123_p3 | 8.44 | — |
| s2026_p1 | 18.28 | 27.37 |
| s2026_p2 | 4.91 | 8.26 |
| s2026_p3 | 7.38 | 13.57 |

  s42_*, det_p1 and the session-1 stage B blocks were reused (not rerun).
- **Results per seed (unified model):**

| Metric | s42 | s123 | s2026 | Mean ± sample sd |
|---|---|---|---|---|
| P1 raw mean acc (20,000) | 0.8881 | 0.8834 | 0.8787 | 0.8834 ± 0.0047 |
| P1 harmonized mean acc | 0.87105 | 0.86365 | 0.86065 | 0.8651 ± 0.0054 |
| P1 raw mean AP | 0.9683283712839998 | 0.9686615785198737 | 0.9683664642521935 | 0.9685 |
| P1 real called edited | 0.0464 | 0.032 | 0.0378 | 0.0387 ± 0.0073 |
| P2 edited IoU, all 2,434 | 0.5203727047553287 | 0.5213776175841603 | 0.5179634312409493 | 0.5199 ± 0.0018 |
| P2 dev 486 | 0.5101339042612494 | 0.5167028558879065 | 0.5140887475317514 | 0.5136 ± 0.0033 |
| P2 held-out pixels | 0.458995264251588 | 0.4571344547341534 | 0.46004 | 0.4587 ± 0.0015 |
| P3 BR-Gen all 6,000 | 0.3889379408203758 | 0.3844062097827677 | 0.3606496393999709 | 0.3780 ± 0.0152 |
| P3 unseen methods (4,800) | 0.39637805810788507 | 0.3944064952187082 | 0.3706157167961387 | 0.3871 ± 0.0143 |
| P3 SDXL (1,200) | 0.35847933665807935 | 0.3436063593018655 | 0.32001 | 0.3407 ± 0.0194 |
| P3 image acc, edited | 0.8792 | 0.8607 | 0.8528 | — |

  Means and sample sd (n − 1) computed by hand from the block values; the formal statistics come from notebook 21.
- **P3b:** not run in this session; **not scored in the main run** (session-1 failure kept on record above). It runs as a labelled post-freeze rerun after the fix.
- **Compute:** record wall 1.1641 h, 2.561 CU at 2.2 CU/h (`cu_balance_start` 5.58, `cu_balance_end` null, cap 12.6, session cap 3.069). The session cap is not `phasec.session_cap` (12.6 − (14.5 − 5.58) = 3.68): the scratch cell after seed 123 set it directly as counted CU so far + 1.67 (2.08 real CU of headroom at 2.2/2.74), which gives 3.069 as recorded. **By balance (Dhanush):** 5.74 → 5.58 (cells 1–6) → B2 3.98 (seed 123: 1.60) → B3 2.17 (seed 2026 + cell 12: 1.81); **session 3.57 CU**. Seed-2026 rule: 1.60 ≤ 1.9 and B2 3.98 ≥ 0.7 + 1.3 × 1.60 = 2.78 → run. Runtime released.
- **Checks before this docs-only push:** `ruff check src tests reporting` clean; full pytest 696 passed; `repo_audit --history` ok; `EVIGROUND_DRY_RUN=1` nbmake dry runs of notebooks 14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 20, 21, 25: 12 passed.

## Phase C session 1 run (notebook 17, L4 bf16, commit `c273030`) — 2026-12-03

Read from Drive `runs/phase_c/` (`phase_c_seed42.json`, `compute_phase_c.json`, the block files), written 22:58:41 UTC. Numbers as measured; no interpretation.

- **Gate (seed 42): PASS.** G1 4/4 blocks, 0 non-finite; G2 0.5101339042612494 (486 dev images; threshold 0.4601); G3 0.7825 (threshold 0.7546); G4 0.9971 (threshold 0.9661).
- **Blocks** (status, minutes, images/s, peak GPU GB):

| Block | Status | Min | Images/s | Peak GPU GB |
|---|---|---|---|---|
| s42_p1 | rerun | 25.68 | 24.36 | 2.073 |
| s42_p2 | rerun | 6.33 | 8.34 | 2.005 |
| s42_p3 | rerun | 9.10 | 13.76 | 2.005 |
| det_p1 | rerun | 20.57 | 24.47 | 2.073 |
| cc | done | 64.75 | — | 2.654 |
| **p3b** | **failed** | 3.03 | — | 2.005 |
| p4 | done | 12.41 | 13.92 | 2.005 |
| p5_det | done | 33.70 | 25.73 | 2.005 |
| p5_uni | done | 12.13 | 8.99 | 2.005 |
| timings | done | 0.46 | — | 2.009 |
| cp8 | done | 1.76 | 2.73 | 2.792 |

  "rerun" = the T4 blocks of 1 Dec were replaced (hardware changed). Staging minutes: p1_subset 4.42, p2 1.44, p3_brgen 1.81, p3b 2.71, p4 0.35, claims_edit 0.13.
- **P1 mean accuracy, raw / harmonized:** unified s42 0.8881 / 0.87105; unified probe 0.8911 / 0.87045; detection 0.7825 / 0.7754; detection probe 0.8128 / 0.79755. Unified s42 P1 raw real accuracy 0.9828.
- **P2 pooled edited IoU:** all 2,434 images 0.5203727047553287; dev 486 0.5101339042612494.
- **P3 (BR-Gen) pooled edited IoU:** all 0.3889379408203758; unseen methods 0.39637805810788507; SDXL 0.35847933665807935; ImageNet + Places, unseen methods 0.3663743414333096.
- **P4 (Chameleon, 5,000):** unified acc 0.7204, AP 0.8178723617110673; detection acc 0.6794, AP 0.6896158637342641.
- **CC (P6 E regions, 26 flagged SID-Set masks excluded):** 282/2,506 = 0.1125 on 1,109 images (flagged included 289/2,576 = 0.1122).
- **P5:** detection on 4,000 GenImage images, acc / AP clean 0.7885 / 0.9554 … noise 20 0.544 / 0.8570; unified on 500 DiffSeg30k held-out, edited IoU clean 0.5111 … noise 20 0.1784 (all 13 conditions in `block_p5_det.json`, `block_p5_uni.json`).
- **Timings:** 123.7 (unified) / 123.5 (detection) tiles/s at batch 32; 86.96 images/s on 200 P1 images; peak 2.007 / 2.009 GB; unified 322,706,209 parameters, 19,526,433 trainable.
- **CP8 (255 images):** accuracy 0.7765 (real 0.8605, edited 0.6905); pixel IoU edited 0.4101, F1 0.5816, boundary-band IoU 0.0572; CC 70/198 = 0.3535.
- **P3b failed (code defect, not scored):** `ValueError: operands could not be broadcast together with shapes (1024,1024) (1024,1018)` in `tiled.mask_record`, via `phasec.on_image`. A SID-Set mask is 1024×1018 on a 1024×1024 image. The P3b path does not apply the pre-registered SID-Set mask rule (`p6data.align_mask`), which only the P6 path uses. Decision (Dhanush, 3 Dec): fixed after Phase C ends (main freeze), with a regression test and a check of every SID-Set mask path; P3b then runs as a labelled "post-freeze rerun" with its own code hash, and this failed attempt stays in the log. Until then P3b is "not scored in the main run".
- **Not run:** stage C (seeds 123, 2026). Cell 11 was interrupted before any block finished; no file written. Cell 12 ran by hand.
- **Compute:** wall 3.1971 h; **8.76 CU by balance** (14.5 → 5.74, Dhanush), about 2.74 CU/h. The record says 7.034 (2.2 CU/h × wall): the measured value is 24.5% above the notebook's count. `cu_balance_end` is null.
- **Checks for this docs commit:** `ruff check src tests reporting` clean; pytest 696 passed; `repo_audit --history` ok; `EVIGROUND_DRY_RUN=1` dry runs of notebooks 14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 20, 21, 25: 12 passed.

## Docs: RESULTS.md from the notebook 20 run on `8e3bf9e`; notebook 20/25 runs and the Overleaf build recorded — 2026-12-03

- **`docs/RESULTS.md`:** replaced by Drive `Paper 1/runs/report/RESULTS.md` from the notebook 20 run on main `8e3bf9e` (2026-12-03T16:50:38Z), copied unchanged (SHA-256 `b27c3b755dd64e94999d3cd60cb185e3bb8d288de71eac9f90856a4666e1d42c`; previous `e5ce83e70725…` from `2c5d8b0`). The C1–C4 matrix is unchanged. Differences: the generated time and commit; a new `data_integrity` output (`cp1_data_integrity.json`, 2 values); `cp4_dev` now also reads both localization diagnoses (6 values each) and more key paths of the two CP4 gate files (15 and 80 values, was 11 and 16); token deletion 29 values (was 25); `explanations` adds `cp6_reports_seed42.json` (4 values). Phase C: 24 of 24 values PENDING, as before.
- **Ledger (`EXPERIMENT_LOG.md`):** rows for the four notebook 25 runs (`f7a86fd`, `8e3bf9e`, `338a707`, `36fb19e`) and the notebook 20 rerun on `8e3bf9e`; all CPU, about 0 CU.
- **Overleaf build of main `c273030`** (Dhanush, pdfLaTeX, sn-jnl v3.1): the PR-25e fixes hold. Fig. 1 fits the text width with the head outputs entering M5 from above; Table 3 fits with its wrapped headings; Table 5's Status column wraps inside the margin. Only the expected `[PENDING]` and `[CITE]` markers remain.
- **Checks:** `ruff check src tests reporting` clean; full pytest 696 passed; `repo_audit --history` ok; `EVIGROUND_DRY_RUN=1` nbmake dry runs of notebooks 14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 20, 21 and 25: 12 passed.

## Notebook 25 rerun; PR-25e: Overleaf build fixes (Fig. 1, Tables 3 and 5) — 2026-12-03

- **Notebook 25 rerun** (CPU, main `36fb19e`; 0.0027 h, 0.0 CU by rate): 132 numbers found, 232 table values, 14 declared, **0 untraced**; claim words 0; secrets 0; RESULTS.md found. 29 `\PENDING`, 7 `\CITE`, 0 `\VC`, so `pass` is false only because of those tags.
- **Overleaf build** (Dhanush, pdfLaTeX, sn-jnl v3.1, main `36fb19e`): compiles, 16 pages, references [1]–[42] in citation order. Three layout faults: Fig. 1 ran past the right margin (verifier box cut off; M5 box under the mask decoder, crossed by an arrow); Table 3 wider than the text; Table 5's Status column past the right margin.
- **PR-25e (layout only, no wording or number changed):** Fig. 1's bottom row (M5 → M6 → verifier) now starts under the image box; the head outputs join below the mask decoder and enter M5 from above; the figure sits in `adjustbox{max width=\linewidth}`. Table 3's two long headings wrap onto two lines. Table 5 uses wrapping `p` columns. Added packages `array` and `adjustbox`.
- **Checks:** integrity on the new file, the same 132 numbers as before (identical list), PENDING 29, CITE 7, VC 0. `ruff check src tests reporting` clean; full pytest 696 passed; `repo_audit --history` ok; `EVIGROUND_DRY_RUN=1` nbmake dry runs of notebooks 14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 20, 21 and 25: 12 passed. No TeX installed here (lead's rule); the build is checked on Overleaf.

## Notebook 25 rerun; PR-25d: manuscript moved into the Springer Nature template v3.1 — 2026-12-03

- **Notebook 25 rerun** (CPU, main `338a707`; 0.0025 h, 0.0 CU by rate; `Paper 1/runs/report/integrity.json`): 132 numbers found, 232 table values, 14 declared, **0 untraced**; claim words 0; secrets 0. 21 `\PENDING`, 7 `\CITE`, 0 `\VC`, so `pass` is false only because of those tags.
- **PR-25d (`paper/eviground_manuscript.tex` only):** the preamble is the sn-jnl v3.1 template's (header comment, `\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}`, its 14 standard packages, theorem styles, `\raggedbottom`), plus `tikz` for Fig. 1 and the three draft-marker macros. `\country` moved inside `\orgaddress`, as in the template. Back matter in the template's order: Supplementary information, Acknowledgements, and `\section*{Declarations}` with its 8 items. The old "Data and code availability" text now sits under both Data availability and Code availability; the old "Ethics statement" under Ethics approval; the other 6 items are `\PENDING`. The inline `thebibliography` (r1–r64) replaces the template's `\bibliography{sn-bibliography}`. No template sample content kept.
- **Body unchanged:** a diff of `\begin{document}` … `\backmatter` between the old and new file shows only the `\affil` line; the bibliography is byte-identical.
- **Local integrity check** (`reporting.integrity.check`, older local copies of the tables): old and new file give the same 132 numbers and the same untraced set (9 values whose rows are only in the newer Drive tables; Drive's run above gives 0). `\PENDING` 21 → 29 (+8: Supplementary information, Acknowledgements, and 5 declaration items with no text yet (Funding, Competing interests, Consent for publication, Materials availability, Author contribution) = 7 new; the old data/code text now appears twice, under Data and Code availability = +1); `\CITE` 7; `\VC` 0.
- **Checks:** `ruff check src tests reporting` clean; `python -m pytest -p no:warnings -o addopts="" -q` 696 passed; `repo_audit --history` ok; `EVIGROUND_DRY_RUN=1` nbmake of notebooks 14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 20, 21, 25: 12 passed.
- **Not run here:** a LaTeX build (no TeX in the sandbox, by the lead's rule). Dhanush builds on Overleaf with the template's `sn-jnl.cls`.
- **Codex P2 (reference order), pushed on Dhanush's word:** with numbered references, `thebibliography` numbers by list order, so the 42 `\bibitem`s are reordered by first `\cite` in the text (first key `r48`). Keys and entry text unchanged (same 42 lines as a set). The checks above were rerun on that commit: ruff clean, 696 passed, audit ok, 12 dry runs passed.

## Notebooks 20 + 25 rerun; PR-25c: manuscript fixes from the lead's sheet — 2026-12-03

- **Notebooks 20 and 25 rerun** (CPU, main `8e3bf9e`; notebook 25: 0.0031 h, 0.0 CU by rate; `Paper 1/runs/report/integrity.json`): 110 numbers found, 232 table values, 12 declared, **0 untraced**; claim words 0; secrets 0; RESULTS.md found. 21 `\PENDING`, 7 `\CITE`, 0 `\VC`, so `pass` is false only because of those tags.
- **Line 153 (Dhanush's wording):** "Raw and harmonized accuracy differ by less than 0.01 ..." replaced by "The mean raw and harmonized accuracy differ by 0.0075 (0.7846 against 0.7771) ... For four generators the two settings differ by more than 0.01 (Table~\ref{tab:p1gen}) ...". 0.0075 = 0.7846093750 − 0.7770703125 = 0.0075390625 (`cp4_dev` mean_acc rows). The AP/threshold sentences after it are unchanged.
- **New table `tab:p1gen`:** detection-protocol model, per-generator accuracy raw vs harmonized (8 rows + mean), 4 decimals, copied from `cp4_dev.csv` keys `p1.detection.{raw,harmonized}.per_generator.<g>.acc`. Differences > 0.01: BigGAN 0.0262, VQDM 0.0237, GLIDE −0.0217, Wukong 0.0187 (the four the sheet names).
- **`\CITE` markers:** none binds to a row of the citation map (all name works outside the 64 references: provenance-stripping web source, SRM filters, CLIP/LoRA, EfficientNet, Qwen2.5/AWQ, COCO, Grommelt et al. 2024), so all 7 stay visible and r59 is not added. Line 126's marker drops "and the DiffSeg30k release", which the same sentence already cites as `\cite{r12}`.
- **Checks:** integrity check on the edited file against the local `cp4_dev` table copy: lines 150–175 fully traced (the caption's 0.01 declared); CITE 7, PENDING 21. `ruff check src tests reporting` clean; `python -m pytest -p no:warnings -o addopts="" -q` **696 passed**; `repo_audit --history` ok; dry runs 14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 20, 21, 25 **12 passed**. Notebook 25 reruns on Drive after the merge.

## Notebook 25 run; PR-25b: trace the manuscript's numbers to named files — 2026-12-03

- **Notebook 25 run** (CPU, main `f7a86fd`, 0.0029 h, 0.0 CU by rate; `Paper 1/runs/report/integrity.json`): FAIL. 21 `\PENDING`, 7 `\CITE`, 0 `\VC`; claim words 0; secrets 0; RESULTS.md found; 104 numbers found, 143 table values read, 0 declared, **41 untraced**. Same counts as the local check in the PR-25 entry.
- **Why the 41:** (a) thresholds and design rules (crop share, region size, verifier tolerance, HR-GT box rule, CP8 plan and drop limit) and the published SegFormer 0.951 had no `% source:` mark; (b) values the tables did not export: detection-model per-generator rows, P2 real-base / held-out-pixel IoU and over-marking / misses, the validation diagnosis by base type, the notebook 15 randomization rerun (SSIM 0.546 / 0.376), first-pass GR / HR-E, and the CP1 metadata classifier (0.507); (c) a checker bug: `round()` on the stored value (0.4725 → 0.472) while the manuscript printed 0.473.
- **Changes:**
  - `reporting/inputs.py`: four named inputs (`cp1_data_integrity.json`, `localization_diagnosis_seed42.json` and `_ctx.json`, `cp6_reports_seed42.json`); `get` takes integer parts as list indexes (`-1` = last randomization step).
  - `reporting/tables.py`: new `data_integrity` table (CP1); `cp4_dev` gains 64 per-generator rows (raw and harmonized), 4 P2 rows and 12 validation-diagnosis rows (`split = val`); `faithfulness` gains the randomization-rerun SSIM and Spearman; `explanations` gains first-pass GR and HR-E for P6 and P6_mllm.
  - `reporting/integrity.py`: a number is traced when a table value lies within half a unit of its last printed digit (inclusive); `% source[a, b]: <where>` declares only the listed numbers, so the rest of the line is still traced; **bug fixed:** a number followed by a full stop (sentence end) was never matched (the pattern refused any following `.`), so 6 numbers were not checked at all (104 → 110 found).
  - `paper/eviground_manuscript.tex`: comments only (`% source[...]` on lines 97, 114, 117, 131, 153, 156, 218, 224); no text changed.
  - Notebook 20 (generator): captions for the new and extended tables.
- **Local check on the Drive records copied earlier** (the four new files not copied; their five values read from Drive in this session): 110 numbers, 12 declared, 2 untraced: 0.507 (CP1) and 36\% (CP3 diagnosis), both in the newly registered files, so they trace once notebook 20 runs on Drive.
- **Flag (text not changed):** line 153 "Raw and harmonized accuracy differ by less than 0.01" holds for the mean (0.7846 vs 0.7771) but not per generator (BigGAN 0.0262, VQDM 0.0237, GLIDE −0.0217, Wukong 0.0187); marked as a bound on the mean.
- **Checks:** `ruff check src tests reporting` clean; `pytest` 696 passed; `repo_audit --history` ok; `EVIGROUND_DRY_RUN=1` nbmake 14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 20, 21, 25: 12 passed. Nothing touches `src/`, `configs/` or notebook 17.
- **SonarCloud (PR #83):** 2 CRITICAL S1192 in `reporting/fake.py` ("NVIDIA L4" and "Tesla T4" repeated 3 times each) fixed with the constants `L4` and `T4_GPU`; full checks rerun: ruff clean, pytest 696 passed, audit ok, 12 dry runs passed.

## Notebook 20 run recorded; `docs/RESULTS.md` added (docs only) — 2026-12-02

- **Run:** notebook 20 on a CPU runtime, commit `e7b74e5`, 0.0051 h (0.0004 CU by rate). Its `Paper 1/runs/report/RESULTS.md` is copied unchanged to `docs/RESULTS.md` (SHA-256 `8d3bc1f363f5c0bc8de95770bf7ce3720a8c055f23eba614bb81bc72523de415`); it is generated, not edited by hand.
- **Inputs and hashes** equal the local check on the same Drive records (PR-20 entry): cp4 `d920ecab…` and `50c4e0c7…`, cp5 `6699cd41…` and `1b470606…`, cp6 `39a0c76f…`, cp8 `c0741bc5…`, T4 gate `c7804556…`.
- **Matrix:** C1 Phase C PENDING (only the excluded T4 blocks exist), CP4 dev FAIL; C2 CP6 criterion 1 PASS, criterion 2 and ablation 5 PENDING; C3 CP5 validation FAIL, token deletion PASS for both maps; C4 CP8 drop rule FAIL, P7 metrics PENDING. Phase C table: 24 of 24 values PENDING (model and probe CIs, McNemar, seeds, P2/P3 CIs).
- **Codex P2 on #82 (on Dhanush's word, hold #82 and fix):** CP6 criterion 2 showed PENDING although it is recorded as FAIL (27 Nov read). The 30 marks were exported from the reading page's database (artifact `B5ZDqiwxnoK1BFPHcDqqDR`, collection `marks`) into `cp6_read30_marks_seed42.json` (23 supported, 7 unsupported: reports 4, 17, 18, 21, 26, 27, 29; equal to `docs/CHECKPOINTS.md`). It is a new registry input (`runs/cp6/`), with three rows in `explanations` (`criterion_2_passes`, `unsupported_reports`, `reports_read`), and the C2 matrix row reads it (FAIL; PENDING while the file is missing). Test added. The file was uploaded to Drive `runs/cp6/` by Claude on Dhanush's word (read back, same SHA-256 `c581eac6…`). Notebook 20 was rerun on the #82 branch (`2c5d8b0`); the new `docs/RESULTS.md` (SHA-256 `e5ce83e70725…`) differs from the first only in the generated time, the C2 criterion-2 row (now **FAIL**, from the file) and its source line. A rerun on main (`e7b74e5`) before that used the old code and still showed PENDING; it is not used.
- **Checks:** ruff clean; pytest 693 passed; repo audit ok; 12 notebook dry runs passed.

## PR-25: manuscript integrity, text only (`reporting/integrity.py`, notebook 25) — 2026-12-02

- **What (CP10; the lead: text only, no build):** on `paper/eviground_manuscript.tex` and notebook 20's outputs (`runs/report/RESULTS.md`, the six table CSVs by name):
  - tags: every `\PENDING{}`, `\CITE{}`, `\VC{}` in the body (definitions, comments and the bibliography skipped);
  - claim words (outperform, state of the art, SOTA, generalizes, robust; not "robustness"): each needs `% claim: C<n>` on its line and a PASS row for C<n> in the RESULTS.md matrix;
  - number tracing: every decimal in the body (two or more decimals, or a percentage) must equal a table value at the printed precision; `% source: <where>` lines are listed as declared (published baselines, pre-registered thresholds);
  - secrets: `repo_audit.scan_blob`.
  - PASS only when every list is empty. Notebook 25 (CPU) writes `runs/report/integrity.json`; nothing is built or edited.
- **On the committed manuscript with the local notebook-20 outputs** (real records, scratchpad, not committed): 21 `\PENDING`, 7 `\CITE`, 0 `\VC`; 0 claim words needing evidence; 85 numbers, 57 traced, 28 untraced (per-generator RF accuracies, CP1 0.507, held-out-pixel 0.459, real-base 0.747, SSIM 0.546, GR 0.9528 / HR-E 0.0472 and 0.953 / 0.047 / 0.957 / 0.043, the published 0.951, thresholds 0.01): they need a registry source or a `% source:` mark; 0 secrets. Verdict FAIL, as expected while Phase C is PENDING.
- **Codex P2 fix** (second commit, on Dhanush's word): whole-number percentages (`20\%`, `36\%`) are now scanned too (value / 100, compared at the printed precision); integers without `\%` and one-decimal numbers stay out (section numbers, versions). On the real manuscript: 104 numbers found (was 85), 41 untraced (was 28; new: 10%, 1%, 2%, 36%, 40% and others). Note: a two-decimal match can be coincidental; the `% source:` marks and the registry inputs are the real fix.
- **SonarCloud fix** (third commit): S3776 critical (`numbers()` cognitive complexity 16 > 15) — the parsing moved into `_parse`; same 104 numbers and 41 untraced on the real manuscript.
- **Tests:** `tests/test_reporting_integrity.py` (6). CI: notebook 25 dry-run step.
- **Checks:** ruff clean; pytest 692 passed; repo audit ok; 12 notebook dry runs (14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 20, 21, 25) passed.

## PR-20: tables, figures and RESULTS (`reporting/inputs.py`, `tables.py`, `figures.py`, `results_md.py`, notebook 20) — 2026-12-02

- **What:** `docs/ANALYSIS_PLAN.md` section 5. An explicit registry of seven named result files (`reporting/inputs.py`; nothing globbed); long-format table builders where every number is one row with `split`, `version`, `hardware`, source file, key path and SHA-256; a missing file or key becomes `\PENDING{file}` (TeX) or `PENDING:<file> (<why>)` (CSV); Phase C rows come from `phase_c_stats.run` through `registry.phase_c_blocks`; the 1 Dec T4 gate only in "T4 gate attempt (not used for results)" (`check_t4_isolated`); `RESULTS.md` with the C1–C4 claims–evidence matrix, statuses read from recorded verdicts or booleans.
- **Tables:** `cp4_dev` (dev split, L4), `faithfulness` (CP5), `explanations` (CP6 HR-GT, verdict / region split, sensitivity with flagged masks), `cp8_generation`, `t4_gate_attempt`, `phase_c_test` (all PENDING today).
- **Notebook 20** (CPU): writes `runs/report/{tables,figures}/` and `RESULTS.md` on Drive; never commits. The dry run uses `reporting/fake.py` with one input deleted and a stray T4 block present.
- **Local check on the real records** (copied read-only from Drive to the scratchpad, not committed): 166 table values outside Phase C (156 in the four result tables + 10 in the T4 table), 0 PENDING; 14 Phase C values, all PENDING (the only block is the excluded T4 attempt). Matrix: C1 Phase C PENDING, CP4 dev FAIL; C2 CP6 criterion 1 PASS, criterion 2 and ablation 5 PENDING; C3 CP5 validation FAIL, token deletion PASS (decoder, Grad-CAM++); C4 CP8 drop rule FAIL, P7 metrics PENDING.
- **SonarCloud fixes** (second commit): S3776 critical (`tables.phase_c` split into `_p1_rows` and `_pick`, same 14 rows on the real records), S1192 critical (`HLINE` constant), S9073 major ×4 (assertions split), S7519 minor ×2. **Third commit:** that `dict.fromkeys` shared one mutable dict across keys (SonarCloud S8508 BLOCKER ×2, quality gate failed); replaced by a per-key `copy.deepcopy`. Checks rerun: ruff clean, pytest 684 passed, audit ok, 11 dry runs passed.
- **Codex P2 fix** (fourth commit, on Dhanush's word): `phase_c_stats.run` also computes the CLIP probe's P1 mean accuracy with its 95% CI on the same images and the same stratified bootstrap; `tables.phase_c` emits, per version, the model's and the probe's mean accuracy (estimate, lo, hi) and McNemar `vs_probe_p` / `vs_probe_p_holm`; RESULTS.md gets a C1 row for model vs probe. Two tests (L4 fake world; PENDING path). No current number changes (Phase C is PENDING). Checks: ruff clean, pytest 686 passed, audit ok, 11 dry runs passed.
- **Not in this PR:** FLOPs (needs the checkpoint; later small PR), latency and memory (notebook 17 `timings`, PENDING), ablation tables (CP9).
- **Tests:** `tests/test_reporting_tables.py` (9): row fields and hashes, missing file, missing key, hardware from the record, T4 isolation, no glob, TeX `\PENDING` and full-precision CSV, RESULTS.md hashes and matrix statuses, status rules.
- **Checks:** ruff clean; pytest 684 passed; repo audit ok; 11 notebook dry runs (14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 20, 21) passed.

## Phase C T4 gate run recorded (docs only) — 2026-12-02

- **Run:** notebook 17, stage A and the seed-42 gate, T4 fp16 ("T4 fp16, parity failed"), commit `13b239c`, 1 Dec 2026. Read from Drive `phase_c_gate_seed42.json`, `compute_phase_c.json` and `block_det_p1.json`; the L4 comparison from `cp4_generalization_gate_seed42.json` (SHA-256 `d920ecab…`, equal to the gate record's reference hash).
- **Gate:** G1 PASS (4/4 blocks, 0 non-finite); G2 PASS 0.5082518788345196 (486 dev uids); **G3 FAIL 0.719** (threshold 0.7546093749999999); G4 PASS 0.9994. Generated-image recall falls on all 8 generators (e.g. ADM 0.1217 → 0.0408, GLIDE 0.2483 → 0.0552); real accuracy rises.
- **Compute:** 2.3254 h, 2.976 CU by rate; 3.01 CU by balance (17.51 → 14.5).
- **Recorded in:** `docs/CHECKPOINTS.md` (gate result), `docs/EXPERIMENT_LOG.md` (ledger row). No code change.
- **Checks:** ruff clean; pytest 675 passed; repo audit ok; 10 notebook dry runs (14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 21) passed.

## Manuscript: the four `\VC` citation checks — 2026-12-02

- **Source:** the papers' abstract and PDF pages on `export.arxiv.org` (`arxiv.org` itself and the arXiv query API answer 403 from the sandbox).
- **r17 BR-Gen (`arXiv:2504.11922`):** 150,000 locally forged images; "stuff" and background regions; sources ImageNet, COCO, Places; inpainting by LaMa, MAT (GAN) and SDXL, BrushNet, PowerPaint (diffusion). Matches our Drive listing (150,000 forged, 5 methods × 2 regions × 3 sources).
- **r61 Chameleon (`arXiv:2406.19435`):** the paper introduces Chameleon and reports that almost all of 9 tested detectors call its AI-generated images real.
- **r48, r15, r54, r60:** all four fine-tune a multimodal language model: FakeShield LoRA (`2410.02761`); ManipShield contrastive LoRA on the InternVL3.5 vision encoder (`2511.14259`); FakeScope full fine-tuning of language model and projector (`2503.24267`); SIDA LoRA (`2412.04292`). Their explanation quality rests on checked training text (GPT-4/GPT-4o descriptions reviewed by experts or by hand; FakeScope: human-annotated cues). A keyword search found no inference-time check of a generated explanation; the draft does not claim one.
- **Corrected:** "three of them built on multimodal language models" → all four (ManipShield is InternVL3.5-based); r15 added to the introduction's citation.
- **Tags:** 0 `\VC` left; the dataset-provenance tag became a `\CITE{}` gap (COCO and the DiffSeg30k release are not in the 64-entry list), so 7 `\CITE{}` gaps. arXiv ids added to r17, r48, r60, r61.
- **Checks:** ruff clean; pytest 675 passed; repo audit ok; 10 notebook dry runs (14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 21) passed. No TeX build (none in the sandbox; Dhanush builds on Overleaf).

## Manuscript working draft (`paper/eviground_manuscript.tex`) — 2026-12-02

- **What:** Dhanush's draft, committed unchanged. It is the single draft in the repo; the generated draft failed the `\PENDING` and numbers checks.
- **Follow-up commit:**
  - **bound from the 64-entry list by title topic:** reconstruction r5, r6, r33; frequency r1, r32, r35, r36; noise r34;
  - **explanation systems:** the sentence now states only what the titles state (r48, r15, r54, r60, r49, r50, r53, r51);
  - **references not in the list** became 6 visible `\CITE{}` gaps (provenance source, SRM, CLIP/LoRA, EfficientNet, Qwen2.5/AWQ, Grommelt et al.);
  - **CP8 paragraph:** now the recorded result (126 of 129 kept; 24 of 150 = 0.16 dropped).
- **Checks:**
  - every `\cite` key has a `\bibitem`, and every `\bibitem` is cited;
  - 4 `\VC{}` tags remain (r17 BR-Gen twice, r61 Chameleon, and whether r48/r15/r54/r60 fine-tune). They need the papers, and arxiv.org is blocked in this session;
  - 21 `\PENDING{}`; `repo_audit --history` 0 findings.
- **Not checked here:** a LaTeX build. There is no TeX in the sandbox, and `sn-jnl.cls` is not in TeX distributions.

## PR-21: statistics (`reporting/stats.py`, `reporting/registry.py`, `reporting/phase_c_stats.py`, notebook 21) — 2026-12-02

- **What:** the code for `docs/ANALYSIS_PLAN.md` (frozen 2 Dec 2026), sections 1–5.
  - `reporting/stats.py`:
    - seed mean ± sample std;
    - percentile bootstrap (10,000, seed 42): plain, stratified, or by cluster;
    - mean over generators, and pooled IoU/F1 from summed counts;
    - exact McNemar, paired bootstrap difference, Holm;
    - ECE (15 bins) and threshold sensitivity, labelled as diagnostics.
  - `reporting/registry.py`: named block files only; the 1 Dec T4 attempt is excluded; one code hash and one hardware label are required; missing inputs become `PENDING`.
  - `reporting/phase_c_stats.py` and notebook 21 (CPU): P1 CIs, McNemar of each model against its own CLIP probe with Holm, P1 calibration diagnostics, and seed summaries.
- **Outside the Phase C code hash:** the top-level `reporting/` package. Its dependencies are in `reporting/requirements.txt` (statsmodels 0.14.4, krippendorff 0.8.1, pinned), installed only by the reporting notebooks and CI.
- **Imports:** `pythonpath = ["."]` for pytest. Notebook 21 inserts the repo root and asserts that `reporting` resolves there.
- **Finding:** the P3 (and P3b/P4/P5) CSVs that notebook 17 writes keep per-image IoU/F1 ratios but not the TP/FP/FN counts (`phasec.strip_hist`), and P2 keeps none. Pooled pixel CIs need the counts, so they are `PENDING` here. The fix belongs in the batched notebook-17 PR (D1, extended to every pixel CSV).
- **Tests:** `tests/test_reporting_stats.py` (16) and `tests/test_reporting_registry.py` (6):
  - McNemar vs statsmodels exact, Holm vs `multipletests`, the binomial test vs scipy;
  - bootstrap vs the analytic proportion interval, determinism, permutation invariance, a coverage simulation;
  - stratum and cluster resampling, pooled counts, ECE, threshold sensitivity;
  - importing `reporting` from another working directory;
  - the registry's exclusion, mix refusal and SHA-256.
- **Notebook 21 dry run:** a fake `runs/phase_c` with L4 blocks, plus a T4 file that is never read.
- **CI:** ruff now covers `reporting`, the reporting requirements are installed, and a notebook 21 dry-run step is added.
- **SonarCloud fixes** (3 MAJOR):
  - CI now installs the two reporting pins inline with `--only-binary :all:`, and a test keeps that line equal to `reporting/requirements.txt` (S8541, S8544);
  - a nested conditional in `pooled_pixel` is split up (S3358).
- **Codex P2 fixes:**
  - a block without code or hardware provenance becomes `PENDING`;
  - each P1 CSV is SHA-256-hashed and used only if it reproduces its block (the block's `csv` field names it, and `cp4.p1_table` on the CSV matches the block's per-generator image counts and mean accuracy for every head and version).
  - 4 new tests.
- **SonarCloud S1192 (2 CRITICAL):** notebook 21's dry run now uses `phase_c_stats.P1_FILES` instead of repeating the CSV names.
- **Checks:** ruff clean; pytest 675 passed; `repo_audit --history` 0 findings; dry runs of notebooks 14, 15, 16, 17, 17b, 17c, 18, 18b, 19 and 21 pass.

## Statistical analysis plan frozen (`docs/ANALYSIS_PLAN.md`) — 2026-12-02

- **What:** the analysis plan, frozen and dated before the code that implements it (`reporting/`) exists: seeds versus bootstrap CIs, resampling units, McNemar, paired bootstrap, Holm, diagnostics, and the input registry rules.
- **Not frozen:** the human-study section is marked proposed, pending the lead's approval and the KL University ethics question.
- **Change rule:** later changes are dated amendments only.
- **Checks:** docs only; `repo_audit --history` 0 findings.

## Phase C: seed-42 gate before the full T4 run (research lead, 1 Dec) — 2026-12-01

- **Why:** to spend little CU on the T4 before knowing it behaves. Seed 42's stage A runs first and is a gate; on FAIL the run stops and Phase C waits for an L4. The criteria and exact references are in `docs/CHECKPOINTS.md` ("Phase C T4 gate"), written before any run.
- **Code:**
  - **New `src/eviground/eval/gate.py`:**
    - `verdict` (G1–G4; G2 fails unless exactly 486 dev uids are found);
    - `check_refs` (the fixed references must equal the Drive CP4 records);
    - `require_pass` (stage B and C cells need a passed record for the same hardware label);
    - `on_fail` (writes the record, then `finish`, `release`, raise).
  - **Notebook 17** (generator `make_nb17.py`):
    - the order is stage A (s42_p1, s42_p2, s42_p3, det_p1), then the gate cell, then stage B (cc, p3b, p4, p5_det, p5_uni, timings, cp8), then stage C (seeds 123, 2026);
    - the P2 block adds `p2_dev`, the summary on the dev uids with their count;
    - the dev split joins the inputs, and the two CP4 records join them on a real run;
    - the dry run writes a fake dev split and gates with zero references, so it passes end to end through every cell.
  - Block names, provenance, the cap and the between-block check are unchanged.
  - The PR #74 items (the Codex fix, the pre-flight, prefetch depth, `empty_cache`, per-block peaks) are already on `main` and are kept.
- **Tests:**
  - `tests/test_phase_c_gate.py`, 20 tests: PASS; G1 on a failed, missing, NaN and inf block; G2 on both sides of 0.4601, with 485 dev uids, and on dev uids only; G3 and G4 each failing alone; unified numbers never gating; reused blocks; `check_refs`; `require_pass`; the FAIL order finish → release → raise.
  - The block order test in `tests/test_notebook_gpu_metadata.py`.
- **Codex P2 (G2 cohort), fixed:**
  - `gate.DEV_SPLIT_SHA256` pins the frozen CP4 dev split `1e0792a8f474b54d302e504b785049d6da49a80cc3cc60af6f72981ce2841cbb`. It equals the digest in the CP4 record (`dev_split.dev_sha256`), the one stored in Drive `cp4_dev_split.json`, and the one recomputed from its 20,486 uids (20,000 P1 + 486 P2).
  - A real run refuses any other split; the dry run keeps the fake world's split.
  - The split's digest is in `PROV`, so a changed split reruns the blocks. Tests cover the pin and the rerun.
- **Checks:** ruff clean; pytest 649 passed; `repo_audit --history` 0 findings; the dry runs of notebooks 14, 15, 16, 17, 17b, 17c, 18, 18b and 19: 9 passed.

## Phase C on a T4: Codex safety check, runtime pre-flight, prefetch depth, per-block memory (research lead, 1 Dec) — 2026-12-01

- **Codex finding (P2, PR #74):** `phasec.gpu_setup` accepted the T4 deviation with any parity record, including one with `pass` missing or `True`, or with a failed number missing. It now raises unless the 17b record has `pass: False` and all four failed numbers (real verdict agreement, median |ΔIoU|, pooled P2 IoU for T4 and L4, probe agreement). Tests cover both refusals. No other `phasec.py` logic changed.
- **Notebook 17** (generator `make_nb17.py`):
  - **Cell 3 pre-flight:** before any staging or model load, it measures CPU RAM (`/proc/meminfo` MemTotal), free local disk (`paths.local_data`) and GPU total memory. It prints them and stops unless RAM ≥ 12 GB, disk ≥ 40 GB and GPU ≥ 14 GB (GB = 10⁹ bytes; the dry run prints them only).
  - **`PREFETCH`:** depth 16 when `GPU_CHOICE == 'T4'`, 64 on the L4, 6 workers. Prefetch keeps the order, so results do not depend on the depth, and `PREFETCH` is not part of a block's provenance.
  - **`block()` wrapper:**
    - resets the GPU peak at the start;
    - samples this process's resident memory every 0.5 s;
    - in a `finally`, writes `peak_gpu_memory_gb` (`torch.cuda.max_memory_allocated`) and `peak_cpu_ram_gb` into the block's log entry for blocks that ran (done, rerun or failed), which goes into the result file's `blocks`;
    - calls `torch.cuda.empty_cache()` after every block, failed ones included.
    - The `cp8` block now goes through the same wrapper.
  - **Dry run:** asserts that every block, including the failing one, has both peaks, that the L4 depth is 64, and that the three resources were measured.
- **Test:** `test_phase_c_resource_preflight_prefetch_and_block_memory` (notebook source): the thresholds, the check placed before staging, the T4 depth, and `empty_cache` inside the wrapper's `finally`.
- **Ledger:** balance after Test B 17.53 CU (0.29 by balance); the 20.04 → 17.82 drop (2.22) is recorded as not attributed; the T4 fp16 deviation decision is recorded.
- **SonarCloud S5778 (MAJOR)** in `test_t4_deviation_needs_its_inputs`: the record without `pass` is now built outside `pytest.raises`, so one call can raise.
- **Checks** (rerun after the Sonar fix): ruff clean; pytest 625 passed; `repo_audit --history` 0 findings; the dry runs of notebooks 14, 15, 16, 17, 17b, 17c, 18, 18b and 19: 9 passed.

## Phase C on a T4: Test B result and the explicit T4 override in notebook 17 (1 Dec) — 2026-12-01

- **Test B run** (notebook 17c, T4, commit `6270382`; Drive `runs/checkpoints/t4_fp32_check_seed42.json`):
  - fp32 agreement 0.96 and time ratio 3.406 → **Phase C precision fp16**;
  - fp16 agreement 0.9567 reproduces 17b's 13 flips exactly;
  - fp16 and fp32 agree on 299 of 300 images;
  - 0.274 CU by rate.
  - The details are in `docs/CHECKPOINTS.md` (Phase C hardware).
- **Override:**
  - `phasec.gpu_setup(choice, parity, deviation)` allows a T4 with a failed parity only when given the deviation. That needs the 17b record and Test B's precision. On a T4 with the deviation, both probes run on the T4 (no mixing). The setup carries the label "T4 fp16, parity failed" and the 17b numbers into every block's provenance.
  - Notebook 17 adds `T4_DEVIATION = False` (opt-in), reads Test B's file, prints the deviation, and writes `hardware_label` and `deviation` into the result file and `PROV`.
  - The L4 path is unchanged.
- **Tests:**
  - the deviation runs everything on the T4 with the label and the numbers;
  - missing inputs, a wrong precision, and a deviation on an L4 are refused;
  - the notebook source opts in explicitly.
- **Checks:** ruff clean; pytest 624 passed; audit ok; the dry runs of notebooks 14, 15, 16, 17, 17b, 17c, 18, 18b and 19 pass.

## Phase C on a T4 (deviation): Test A sensitivity and the Test B notebook (1 Dec) — 2026-12-01

- **Decision (Dhanush's research lead):** Phase C runs on a T4 as a labelled deviation, and 17b stays FAIL. The Test A numbers are in `docs/CHECKPOINTS.md` (section "Phase C hardware").
- **Test A:** computed in the sandbox from Drive's `t4_parity_seed42.json` and `diagnosis_real_seed42_ctx.csv` (read-only), with 10,000 bootstrap resamples (seed 42). The result file was handed to Dhanush to place in `runs/checkpoints/`.
- **Test B code:**
  - `runner.set_amp_dtype('fp32')` means no autocast;
  - `parity.fp32_decision` applies the fixed rule (≥ 0.995 agreement, ≤ 1.3 time ratio);
  - **notebook 17c** (`17c_t4_fp32_check.ipynb`) runs the 300 frozen real images in fp16 and fp32 in one T4 session, after a warm-up. It refuses if its result file exists, never touches `t4_parity_seed42.json`, and saves P(edited) per image in both precisions.
- **Tests:** the rule's pass, the time and agreement misses, the 199/200 boundary, a missing image, fp32 meaning no autocast, and the notebook's run-once guard. The 17c dry run is a CI step.
- **Checks:** ruff clean; pytest 621 passed; audit ok; the dry runs of notebooks 14, 15, 16, 17, 17b, 17c, 18, 18b and 19 pass.

## CP8 Claims-Edit code: plan, generation notebook 19 (T4), and the cp8 block of notebook 17 (Dhanush, 27 Nov) — 2026-11-27

Sandbox only. Nothing has been generated or scored; the T4 smoke test needs Dhanush's word.

- **Model** (Dhanush, 27 Nov): Kolors-Inpainting, HF `Kwai-Kolors/Kolors-Inpainting` @ `3bb98b424c9a17c09bf9e4fa1d53ce4f5aa32dc6` (Apache-2.0, not gated).
  - **Pipeline:** the README runs it through the Kolors repository, so the repo is pinned too: `Kwai-Kolors/Kolors` @ `038818d244ed103056abd10f429729a26af4d239`, installed with `--no-deps`. The libraries come from the repository's `requirements.txt` pins: diffusers 0.28.2, transformers 4.42.4, huggingface-hub 0.23.4, accelerate 0.27.2.
  - **Install:** in notebook 19's cell 1, before torch is imported, with the same restart rule as notebook 18.
  - **Overlap:** Kolors is a P2 held-out editor, never a training editor (asserted and logged). CP8 is therefore not independent of the P2 Kolors pixels.
  - **Memory:** the repository script moves the whole pipeline to the GPU. A ChatGLM-6B text encoder (about 12.5 GB in fp16) plus the UNet does not fit a 16 GB T4, so `KolorsInpainter` uses `enable_model_cpu_offload()` and attention slicing. Not verified here: that is what the smoke test is for.
- **`data/claims_edit.py`** (model-independent):
  - `plan_edits`: one edit per reserved photo. The mask is the largest non-crowd instance of car, couch, chair, dining table or laptop with 2–40% of the image, with seeded ties. The damage comes by a seeded hash from cracks, dents, stains and broken glass (glass only for car and laptop), with the prompt "realistic {damage} on the {category}, photo". The negative prompt is fixed; the seed is per photo; steps 25, guidance 6.0, mask dilation 8 px.
  - `freeze` / `intact`: the SHA-256 over the plan and its settings.
  - `instance_mask`: COCO polygons, or the box.
  - `composite`: a hard seam, inside the dilated mask only.
  - `keep_pair`: a pair is dropped when generation failed, or when the mean change inside the mask is < 10/255.
  - `boundary_band` / `band_iou`: the seam diagnostic.
  - `eye_check_sample` (30, seeded) and `claims`.
- **`data/inpaint.py`:** `MockInpainter` (deterministic), `KolorsInpainter` (lazy, fp16, CPU offload; records s/image and peak GPU memory), and `assert_not_training_editor`.
- **Notebook 19 `19_cp8_generation.ipynb`** (T4):
  - It stages the verified `claims_edit_src` tar and reads the instances from `annotations_trainval2017.zip`.
  - It freezes the plan in `eval_subsets.json` (key `CP8_plan`) before any generation; a changed plan is refused.
  - **`SMOKE_ONLY = True` by default:** 2 images; it records s/image (median), peak GPU memory and output bytes per pair, and estimates CU for 150 (and for 100). It stops if one image takes more than 120 s.
  - **`SMOKE_ONLY = False`:** all photos, resumable. It applies the drop rule (> 10% dropped fails CP8) and builds and publishes the `claims_edit` tar: the real photos, plus each kept edited copy with its mask.
  - Its dry run (mock inpainter, fake COCO with polygons) is a CI step.
- **Notebook 17 `cp8` block** (lowest priority, estimate 0.15 CU; `eval/cp8.py`). It does one pass per image:
  - `cp5.explain_image` gives the verdict and probabilities;
  - pixel counts of the decoder map against the edit mask, and against its 8 px boundary band;
  - the M5 evidence bundle goes to `runs/explain/cp8_unified_ctx_seed42/`, as notebook 14 did for P6, so the CP8 reports can run on a T4 later with no further L4 session;
  - then CC (the Phase C rule) on every E region, asserting each region mask's shape.
  - `cp8.cp8_summary` gives image accuracy (all, real, edited) and the confusion, pooled pixel metrics on the edited copies, the mean boundary-band IoU, and CC.
  - **Skip rule:** without a verified `claims_edit` tar the block is logged as skipped ("inputs missing").
  - **Provenance:** the tar's hash enters this block's provenance only, so its later arrival never reruns the other blocks.
  - The edited masks are read as binary (`phasec.BINARY_SOURCES` gains `claims_edit`).
- **Found in the dry run:** the crash safety of `run_block` caught a real bug. The band record kept its pixel histograms and the CSV could not encode them; the block was logged as `failed` with its traceback, and the run went on. Fixed by keeping the band's counts only.
- **Tests:** `tests/test_claims_edit.py` (9):
  - the plan rules and determinism; the hash detects any change;
  - polygon and box masks;
  - composite and the drop rule;
  - the band IoU;
  - the eye-check sample;
  - the claims and the training-editor guard;
  - the Kolors size fit;
  - `cp8_summary`.
- **Checks (sandbox):** ruff clean; pytest 601 passed, 0 failed; repo audit ok; dry runs of notebooks 14, 15, 16, 17, 17b, 18, 18b and 19 passed. **Not run here:** Kolors itself (no GPU, no weights) and the T4 smoke test.
- **Main is frozen during Phase C:** this changes `src/` and notebook 17, so it merges before notebook 17 starts, or after Phase C has fully finished.
- **SonarCloud fixes (PR #65):**
  - S1172 ×5, major: `MockInpainter.inpaint` now uses its interface arguments. It edits only inside the mask and records the request in `last_call`, with a new test.
  - S3358, major: notebook 19's `EST_CU` is no longer a nested conditional.
  - S7508, minor: `eye_check_sample` uses `heapq.nsmallest`, which selects the same uids.
  - **Checks after the fixes:** ruff clean; pytest 602 passed; audit ok; the dry runs of notebooks 14–19 pass.
- **Codex P2 (PR #65): resume is bound to the generation configuration.**
  - Each pair record in notebook 19 now carries `generation_fingerprint`: a SHA-256 over the inpainter name with its pins, the plan SHA-256 and the git hashes of only the files that decide the pixels (`claims_edit.GEN_CODE_PATHS`: `data/claims_edit.py`, `data/inpaint.py`, notebook 19).
  - The `src` tree as a whole is left out (Dhanush, 27 Nov), so an unrelated merge (e.g. CP9 code) never blocks a resume. A test checks both directions: an unrelated `src` change allows the resume, and a `claims_edit.py` change refuses it.
  - **Rule (Dhanush, 27 Nov):** no merges between the CP8 smoke test and the end of the full notebook 19 run, the same rule as for Phase C.
  - On resume, `claims_edit.check_resume` stops if any saved record has another fingerprint, or has none, so one tar never mixes generations.
  - The fingerprint is written to the result file. A new test covers it.
  - **Checks:** ruff clean; pytest 604 passed; audit ok; the dry runs of notebooks 14–19 pass.
  - SonarCloud S5778 (major) on the new test: the fingerprint is now computed before the `pytest.raises` block, so only `check_resume` can raise inside it. The checks above pass again.

## Notebook 19 run: CP8 smoke test and full generation (T4) (28 Nov) — 2026-11-28

Real Colab sessions on a standard T4 (12.7 GB system RAM, 15.6 GB GPU), Kolors loaded in two stages (#71). Numbers from Drive `runs/cp8/cp8_generation_seed42.json` and `compute_cp8_generation.json`.

- **Seventh attempt:** `TypeError: KolorsInpainter.__init__() missing 'prompts' and 'negative'`: the Colab tab still had the old cells while cell 1 pulled the new code. Fixed by pasting the new cell 5 line; no code change.
- **Smoke test** (2 pairs): 2/2 kept, 0 failed; median 22.21 s/image; peak GPU 12.826 GB; median 405,112 bytes per pair; CU estimate 1.33 for 150 pairs, 0.94 for 100 (under 3, so the card's 150 stays); session 0.1308 h, 0.167 CU by rate.
- **Plan:** `CP8_plan` sha256 `6db4e9d16f5262abd7622d9c6299b4bc9908d7b520dbd6d0b3abe5fb74974288`, 129 edits; 21 of 150 photos without a 2–40% instance. That alone fails the drop rule (21/150 = 14%); recorded as FAIL before the full run (Dhanush's research lead), rule unchanged, card suggestion `sg_b6r1mwho55`.
- **Full run** (commit `8c91b24`, generation fingerprint `d0d1c44914fb…`): 129 attempted, 126 kept, 3 not visible (mean change 9.50, 8.97, 8.89 < 10.0), 0 generation failures, not stopped. Drop share (21 + 3)/150 = 0.16 → `drop_rule_pass: false`. Median 25.86 s/image; peak GPU 12.826 GB; median 474,579 bytes per pair. Tar `claims_edit`: 255 images, 126 masks, sha256 `b4aa62fe97daed4b047b27395942a5a6c3f4b9ca52f2876c705aa6f9bd39eb0c`. Wall 0.989 h, 1.266 CU by rate, **1.22 CU by balance** (21.26 → 20.04).
- **Eye-check sample:** 30 seeded uids; 2 of them are dropped pairs, so 28 can be checked.
- **Compute, notebook 19 in all:** 2.67 CU by balance (22.71 → 20.04).

## Notebook 19: Kolors loaded in two stages to fit a standard T4 (12.7 GB RAM) (28 Nov) — 2026-11-28

- **Fifth attempt:** the weights download broke off (`ChunkedEncodingError`, IncompleteRead on a ChatGLM shard) — a network drop; re-running the cell resumed it.
- **Sixth attempt:** the Colab runtime crashed out of system RAM while loading Kolors (cell 5). The runtime had 12.7 GB; Colab offers no High-RAM T4 to this account.
  - Cause: with `enable_model_cpu_offload()` every model waits in system RAM: ChatGLM-6B (about 12.5 GB fp16) plus the UNet (5.16 GB, loaded in fp32 first), about 18 GB or more.
  - No pairs were generated.
- **Fix (`inpaint.KolorsInpainter`):**
  1. ChatGLM is loaded alone straight onto the GPU (`device_map`, shard by shard), encodes every distinct prompt of the frozen plan with the fixed negative through the pinned pipeline's own `encode_prompt`, and is freed;
  2. the UNet and VAE are loaded in fp16 onto the GPU; the pipeline's `encode_prompt` becomes a lookup into those embeddings (a prompt outside the plan is an error).
  - Each model still runs on the GPU in fp16, as under CPU offload. Pins and model unchanged.
- **Notebook 19:** `MIN_RAM_GB` 18 → 12; no High-RAM request in the metadata; the inpainter gets the plan's prompts and `ce.NEGATIVE`. Also carries the Codex P2 fix from #70 (restart when the pins are reinstalled after `huggingface_hub` was imported).
- **Tests:** each prompt encoded once and looked up, unknown prompt refused; no CPU offload in the loader; notebook metadata and call.
- **Not testable here:** the real load and the RAM and GPU peaks (no GPU, no weights); the smoke test measures them.
- **Checks:** ruff clean; pytest 616 passed; audit ok; the dry runs of notebooks 14, 15, 16, 17, 17b, 18, 18b and 19 pass.

## Notebook 19, third and fourth attempts: the huggingface-hub pin undone by the repo install (28 Nov) — 2026-11-28

- **Third attempt:** `NameError: OUT` in cell 6. The session restarted during Run all, so cells 5–6 ran without cells 1–2. No code change; no pairs.
- **Fourth attempt (Restart session, Run all):**
  - the weights at the pinned revision were found and checked (42 files, 1 min 24 s);
  - building the inpainter failed: `import diffusers` → `ImportError: cannot import name 'cached_download' from 'huggingface_hub'`. No pairs were generated.
- **Cause:**
  - `pyproject.toml` needs `huggingface_hub>=0.24`, so cell 1's `pip install -e REPO` upgrades the hub to the latest on every Run all;
  - the Kolors pin install (which restores 0.23.4) was skipped on a second Run all, because its condition checked only kolors, diffusers and transformers;
  - diffusers 0.28.2 imports `cached_download`, removed in huggingface-hub 0.26.
  - The first attempts did not show it: there the pins were installed after the repo, in the same cell.
- **Fix:** the pin install also runs when huggingface-hub is not 0.23.4. Pins and card unchanged.
- **Test:** the hub check comes after the repo install and before the pin install.
- **Checks:** ruff clean; pytest 614 passed; audit ok; the dry runs of notebooks 14, 15, 16, 17, 17b, 18, 18b and 19 pass.

## Notebook 19, second attempt: Colab's peft vs the accelerate pin (28 Nov) — 2026-11-28

- **What worked on the T4:**
  - the new install (transformers 4.45.2, tokenizers 0.20.3);
  - the weights download at the corrected revision (42 files; the seven text-encoder shards, the UNet and the VAE; about 25 min);
  - the ChatGLM text encoder load (7/7 shards).
- **What failed:** building `StableDiffusionXLInpaintPipeline`.
  - diffusers 0.28.2 `register_modules` calls `_unwrap_model`, which does `from peft import PeftModel` whenever peft is installed.
  - Colab ships peft 0.21.2, which imports `accelerate.utils.memory.clear_device_cache`, absent from the pinned accelerate 0.27.2 → `ImportError`.
  - No pairs were generated.
- **Fix:**
  - notebook 19 uninstalls peft after the pin install. Notebook 19 never uses it; eviground imports it only lazily, for the detector.
  - If diffusers was already imported in the session, the notebook asks for Runtime → Restart session (diffusers caches the peft check at import).
  - Pins and card unchanged.
- **Test:** the peft removal comes after the pins and before the inpainter is built.
- **Checks:** ruff clean; pytest 613 passed; audit ok; the dry runs of notebooks 14–19 pass.

## Notebook 19 install fix: Python 3.13 stack and the full Kolors weights revision (28 Nov) — 2026-11-28

- **What happened:** the first smoke-test attempt stopped in cell 1 before anything was generated (no plan frozen, no pairs). `pip install ... transformers==4.42.4 ...` exited 1 on Colab.
- **Cause:**
  - transformers 4.42.4 (Kolors' requirement) needs `tokenizers>=0.19,<0.20`;
  - `tokenizers 0.19.1` ships no Python 3.13 wheel;
  - built from source with Rust it still fails, even with `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`: `PyUnicode_FromKindAndData` / `PyUnicode_4BYTE_KIND` are missing from the limited API, so `tokenizers-python` does not compile (sandbox, Python 3.13.18).
  - On Python 3.13 the oldest working pair is transformers 4.45.2 + tokenizers 0.20.3 (0.20.0 has no cp313 wheel; 4.44.2 still needs 0.19).
- **Second bug, found on the way:** `KOLORS_WEIGHTS_REV` was `3bb98b424c9a17c09bf9e4fa1d53ce4f5aa32dc6`. Only its first 12 characters (the card's `3bb98b424c9a`) match the real commit, `3bb98b424c9aa02d11164bf78904a3e7fba17c09`. The Hugging Face API refuses the old value ("Invalid rev id"), so the weight download would have failed next. Fixed.
- **Fix (Dhanush, 28 Nov):**
  - notebook 19 pins `transformers==4.45.2`, `tokenizers==0.20.3`, with diffusers 0.28.2, huggingface-hub 0.23.4 and accelerate 0.27.2 unchanged;
  - pip output is captured and its last 30 lines shown on failure;
  - `inpaint.patch_chatglm_pad`: transformers >= 4.45 passes `padding_side` to the Kolors `ChatGLMTokenizer._pad`, which lacks it (`TypeError`, reproduced). The shim checks it is `None` or `left` and drops it.
- **Verification (sandbox, CPU):**
  - **Tokenization:** all 17 plan prompts and the negative prompt, tokenized as the Kolors inpainting pipeline does (`padding="max_length"`, `max_length=256`, `truncation=True`). The token ids and masks are identical (one SHA-256, `91986a35…`) under transformers 4.42.4 / tokenizers 0.19.1 on Python 3.12 and under 4.45.2 / 0.20.3 with the shim on Python 3.13. Without the shim the new stack raises the `TypeError`.
  - **Encoder and pipeline:** on transformers 4.45.2 (torch 2.15, CPU), the Kolors inpainting pipeline imports. A 2-layer ChatGLM built from the pinned text-encoder config, with random weights, runs the pipeline's encoder call: finite outputs, and left padding leaves the real tokens' hidden states unchanged (max difference 0.0).
  - **Not run here:** the real 6B text encoder, the UNet and the GPU path. The smoke test is the first real run.
- **Spec:** suggestion `sg_tbpawif6rs` updates the CP8 card's pin line. It is pending Dhanush.
- **Tests:** the weights revision is the full 40-character commit; the shim (accepts `left`, refuses `right`, idempotent); notebook 19's pins and error tail.
- **Checks:** ruff clean; pytest 612 passed; audit ok; the dry runs of notebooks 14–19 pass.

## Notebook 18b run: CP6 analysis on CPU (27 Nov) — 2026-11-27

- **Compute:** CPU runtime, 0.4944 h. **0.04 CU by balance** (22.75 → 22.71, Dhanush); the record says 0.04 at 0.08 CU/h.
- **As-run HR-GT reproduces notebook 18: True.**
- **Template:**
  - as run, 108 of 5,831 claims fail, all rule (c) and all `edited_region`, in 91 reports (1,409 pass);
  - fixed, 0 of 5,723 claims fail and 1,500 reports pass.
- **HR-GT split, wrong / checkable:**

| Part | Variant | HR-GT | Verdict claims | Region claims |
|---|---|---|---|---|
| P6 | grounded final | 0.1736 | 271/1474 | 199/1233 = 0.1614 |
| P6 | no verifier | 0.1762 | 271/1474 | 211/1261 = 0.1673 |
| P6 | template as run | 0.2279 | 271/1474 | 636/2506 = 0.2538 |
| P6 | template fixed | 0.2195 | 271/1474 | 579/2398 = 0.2415 |
| P6, flagged included | grounded final | 0.1750 | 273/1500 | 211/1265 = 0.1668 |
| P6_mllm | grounded final | 0.1582 | 88/486 | 53/405 = 0.1309 |
| P6_mllm | no verifier | 0.1624 | 88/486 | 58/413 = 0.1404 |
| P6_mllm | template fixed | 0.2003 | 88/486 | 171/807 = 0.2119 |
| P6_mllm | image baseline | 0.5907 | 334/486 | 21/115 = 0.1826 |
| P6_mllm | image baseline, all boxes (sensitivity) | 0.4777 | 334/486 | 234/703 = 0.3329 |
| P6_mllm, flagged included | grounded final / image baseline | 0.1618 / 0.5939 | 89/500 / 345/500 | 60/421 = 0.1425 / 22/118 = 0.1864 |

- **Image baseline verdicts (true → said, 500):**
  - real: 43 real, 3 generated, 3 edited, 1 unparsed;
  - generated: 33, 7, 4, 6;
  - edited: 238, 43, 105, 14.
  - 155/500 are correct, and it answers "real" 314 times.
- **Image baseline claim types:** every claim carries a box (attribution 88, edited_region 118, global 269, limitation 67, verdict 176). The primary rule scores only `edited_region`.
- **Limitation claims that failed:**
  - P6: 212 of 569 (by rule: b 168, a 53, limitation 42, c 6, c′ 1);
  - P6_mllm: 74 of 194 (b 55, limitation 18, a 16, c 2).
- **CP6 criterion 1: pass.** 5,369 final claims, 0 failing, 0 reports without a final report, 0 verdict and 0 confidence mismatches.
- **Criterion 2: FAIL** (Dhanush's read on the reading page, 27 Nov; the images were not uploaded).
  - 23 supported, 7 unsupported (reports 4, 17, 18, 21, 26, 27, 29).
  - Every unsupported report is a wrong detector verdict restated faithfully; no claim contradicts its evidence.
  - Report 16 was first marked unsure (the note was about the Qwen2-VL baseline) and was re-marked supported on Dhanush's word.

## PR #65 review fixes (Dhanush's research lead, 27 Nov) — 2026-11-27

- **`claims_edit.boundary_band`:** `binary_erosion(..., border_value=1)`. A mask touching the image edge no longer gets a fake seam strip along that edge.
  - The interior band is unchanged: 920 px and band IoU 1.0 on the 60×60 test square, before and after.
  - New test: a mask touching the top edge.
- **Notebook 19, High-RAM:** the metadata asks for `machine_shape: "hm"`, and the intro and settings say why (ChatGLM-6B + UNet + VAE with CPU offload need about 18 GB of system RAM). Outside the dry run, the pre-flight prints the RAM and warns below 18 GB.
- **Notebook 19, cell 6:** stops after `MAX_FAILS = 3` generation failures in a row and reports `STOPPED` with the last error. `claims_edit.consecutive_failures` is tested, and the failed record keeps its error.
- **Card `sg_4xe6wnswpt`:** "8 dilation iterations (cross structuring element)". The band is now described as 8 dilation and 8 erosion iterations, with the image edge not counted as a mask edge.
- **`CLAUDE.md`:** the token and workflow efficiency rules.
- **Checks:** ruff clean; pytest 608 passed; audit ok; the dry runs of notebooks 14–19 pass. SonarCloud S9073 ×3 (major; composite asserts in the new tests) split, then the checks passed again.

## Colab GPU request in the notebooks (Dhanush, 27 Nov: notebook 17 kept getting a T4) — 2026-11-27

- **Found:** no notebook carried a runtime request. The metadata (copied from notebook 06) had only `kernelspec` and `language_info`, so Colab, opening a notebook from GitHub, reused the runtime type last used: a T4 after notebooks 17b and 18.
  - Nothing in notebook 17 refuses an L4. Its only GPU check runs after connecting (`session.gpu_type(GPU) == GPU_CHOICE`; `"NVIDIA L4"` reads as `"L4"`).
- **Fix:** `"accelerator": "GPU"` and `"colab": {"gpuType": ...}` in the metadata, written by the generators: L4 for notebook 17, T4 for notebooks 17b and 18.
  - Colab now asks for that GPU when the notebook opens. It cannot create capacity; when no L4 is free, Colab still says so.
  - The cells are unchanged. Notebook 17's file hash is part of the Phase C provenance, which is harmless since no Phase C block has run yet.
- **CU per hour:** Colab gives code no billing rate. `session.CU_RATES` (L4 2.2, T4 1.28, CPU 0.08; measured from balances) is used only for estimates and the cap, and the CU recorded comes from the balance.
- **Test:** `tests/test_notebook_gpu_metadata.py`, which checks the three notebooks' requests.
- **`PHASE_C_BALANCE_START` is now a required setting** in notebook 17 (Dhanush, 27 Nov).
  - It is None by default and asserted like `CU_BALANCE_START`: the balance at the actual first Phase C start, typed again unchanged on every resume. It replaces the fixed 23.43, which had already passed before Phase C started (22.75 on 25 Nov) and would have cut the cap.
  - The pre-flight prints the effective cap of the session.
- **`cp8` block in notebook 17** (lowest priority, estimate 0.15 CU): until CP8 generation (notebook 19) has written a verified `claims_edit` tar, the block is logged as `skipped` ("inputs missing") and nothing is saved, so a later session runs it. The scoring itself comes with the CP8 code PR.
- **Tests:** the setting is required and feeds `session_cap`; the cp8 block skips cleanly. The dry run asserts the skip.
- **Main is frozen during Phase C:** a PR touching `src/`, `configs/` or notebook 17 merges before notebook 17 starts, or after Phase C has fully finished (any resume included), never between Phase C sessions.
- **Checks (27 Nov, on main `84566f3` plus these two commits):** `ruff check src tests` clean; `python -m pytest` 592 passed; `repo_audit --history` ok; `EVIGROUND_DRY_RUN=1` nbmake dry runs pass for notebooks 14 (30 s), 15 (22 s), 16 (7 s), 17 (13 s), 17b (17 s), 18 (2 s) and 18b (3 s).

## Notebook 17b runs: T4 parity FAIL, so Phase C waits for an L4 — 2026-11-25

- **Step 1, CPU freeze:**
  - `eval_subsets.json` key `T4_parity` holds 300 of 1,177 edited and 300 of 5,545 real validation images (the pools match notebook 08's counts).
  - SHA-256 `9cb0713ed2115352daaf26b8cce9fdc40795a2c6a4fbffcde0920cc28d953951`.
  - The run Dhanush reported printed "T4_parity already frozen", so an earlier Run all had frozen it. Its stored sample equalled a fresh draw.
  - The hash went into card `sg_7l6fqqbkw1`, which Dhanush accepted before the T4 run (spec rev 224).
- **Step 2, T4 run:** 18:53 UTC, commit `705c038`, fp16 autocast; result `runs/checkpoints/t4_parity_seed42.json`.

| Criterion | T4 (fp16) | L4 reference | Rule | Result |
|---|---|---|---|---|
| (1) P2 pooled edited IoU, 486 images | 0.5082518788 | 0.5101339043 | ±0.005 (diff −0.001882) | pass |
| (2) real verdict agreement, 300 images | 0.95667 (13 differ) | notebook 08 `model_label` | ≥ 0.995 | **fail** |
| (3) median \|Δ per-image IoU\|, 300 edited | 0.015975 (max 0.405361) | notebook 08 `model_iou` | ≤ 0.01 | **fail** |
| (4) unified probe verdict agreement, 300 real | 0.98667 (4 differ) | notebook 08 `probe_label` | ≥ 0.995 | **fail** |

- **Outcome:** "wait for an L4", as pre-registered. No rule changed and no rerun.
  - Notebook 17 keeps refusing `GPU_CHOICE = 'T4'`, since the parity file says `pass: false`.
  - The pooled P2 IoU agrees, but single verdicts and masks move under fp16, which only the per-image criteria could show.
- **CU:**
  - The T4 run used 0.22 CU by balance (22.97 → 22.75, Dhanush); the record says 0.289 (0.2259 h × 1.28 CU/h).
  - Before it, the balance fell from 23.43 to 22.97 (0.46 CU) without notebook 18b having run (its outputs are not on Drive). That covers the 17b CPU freeze run(s) and any other runtime time in between, and is not attributed to one run.

## T4 fallback for Phase C: parity notebook 17b and a GPU option in notebook 17 (Dhanush, 25 Nov) — 2026-11-25

No L4 was available on 25 Nov. Everything here is code only; the T4 runs only on Dhanush's word.

- **L4 references:** nothing per-image was saved for the P2 dev images (CP4 G2 kept only the pooled edited IoU, 0.5101339042612494), and P(edited) was never saved on the L4. The design (Dhanush) therefore uses:
  - the P2 pooled IoU;
  - notebook 08's per-image L4 files for the final model. `diagnosis_edited_seed42_ctx.csv` holds the per-image IoU and **no predicted label**, so verdicts are compared on the real images only (`diagnosis_real_seed42_ctx.csv`, `model_label`).
- **`eval/parity.py`:**
  - `sample_parity` draws 300 edited + 300 real uids (seed 42, salt `t4_parity_v1`) from the reference files, sorted and hashed. `intact` checks the frozen lists against their hashes.
  - `parity_verdict` applies the three pre-registered criteria, and passes only if all three hold:
    1. P2 pooled edited IoU within ±0.005 of 0.5101;
    2. real-image verdict agreement ≥ 99.5%;
    3. median |Δ per-image IoU| ≤ 0.01 on the edited images.
  - A sampled image without a T4 result is an error.
- **`runner.set_amp_dtype`:** the autocast dtype of every predictor ('bf16' by default, 'fp16' on a T4). Probe training (`clip_probe._features`) keeps bf16; Phase C loads the cached probes.
- **Probe rows on a T4 (Codex P2; Dhanush's decision, 25 Nov):** on a T4, the cached probes would score fp16 features, though they were fitted on bf16 ones. Forcing bf16 is not reliable on a T4, which has no native bf16.
  - **A 4th rule:** the cached unified probe, on the same 300 real images, must agree with notebook 08's L4 `probe_label` ≥ 99.5%.
  - **Outcomes:**
    - model and probe both pass: a T4 run with the unified probe rows;
    - the model passes but the probe fails: a T4 run without probe rows, which run later in a short L4 session (about 0.5 CU estimated);
    - the model fails: wait for an L4.
  - **The detection probe** has no L4 per-image reference in notebook 08's files, so its rows never run on a T4.
  - **Code:** `parity_verdict` returns `model_pass`, `probe_pass` and `outcome`. `phasec.gpu_setup(...)['probes']` tells notebook 17's `probe_of` which probes may score. The rule is in card `sg_7l6fqqbkw1`.
- **Notebook 17b `17b_t4_parity.ipynb`:**
  - **Step 1, CPU:** `FREEZE_ONLY = True` draws the sample and freezes it in `eval_subsets.json` (key `T4_parity`), printing the hash for the spec card.
  - **Step 2, T4:** it refuses unless the frozen sample is intact and equals a fresh draw. It then runs P2 dev (486 images, from the verified `p2` tar and the CP4 dev split) and the 600 validation images (shards, full-coverage tiling, `runner.diagnosis_pass`, as in notebooks 08 and 09).
  - **Outputs:** `t4_parity_seed42.json` holds the verdict, the sample hashes, the per-image IoU pairs and the seconds per tile on each GPU. `compute_t4_parity.json` is the compute record.
  - **Dry run (CI):** the references are written by the same code, so it passes; a shifted result fails.
- **Notebook 17:**
  - `GPU_CHOICE = 'L4'` (default, bf16) or `'T4'` (fp16). `phasec.gpu_setup` refuses a T4 without a passed parity file.
  - The pre-flight asserts that the runtime matches the choice. The rate is `CU_RATES[GPU_CHOICE]`.
  - On a T4, `phasec.scale_estimates` moves the L4 estimates by the parity run's measured seconds per tile.
  - The GPU, the dtype and the parity file's hash are in `PROV`, so no block is reused across GPUs. The result file records `gpu_choice`, `autocast` and `parity_pass`.
- **Tests:**
  - `tests/test_parity.py` (6): the sample is seeded and hashed and detects changes; identical results pass; each criterion fails on its own; a missing result is an error; the autocast dtype is settable and bf16 by default; the probe criterion sets the outcome.
  - `tests/test_phasec.py`: a T4 is refused without a passed parity check; it allows the unified probe only if its parity passed, and never the detection probe; the estimates are scaled.
- **Checks (sandbox):** ruff clean; pytest 587 passed, 0 failed (after the probe rule); repo audit ok; dry runs of notebooks 14, 15, 16, 17, 17b, 18 and 18b passed.

## Notebook 17 review fixes before Phase C (Dhanush, 25 Nov) — 2026-11-25

1. **Crash safety (`phasec.run_block`):**
   - An exception from a block is caught. The block is logged as `failed`, with the error, the traceback and its minutes, and nothing is saved for it, so a later session runs it again.
   - The next block runs, and cell 10 (result file, compute record, release) always runs. Cell 10 prints every failed block with its error.
   - **Test:** a raising block is logged as failed and the next block runs and is saved. The dry run has a block that raises (`dry_fail`, 1/0); every later block is done and the release is reached.
2. **Cap across resumes:**
   - `PHASE_C_BALANCE_START = 23.43` is fixed in cell 2.
   - `phasec.session_cap` gives this session's cap: `CU_CAP − (PHASE_C_BALANCE_START − CU_BALANCE_START)`. A balance that went up counts as nothing spent, and the function refuses at ≤ 0.
   - The pre-flight prints the cap and passes it to every block. The result and the compute record keep `cap_cu_session`.
   - **Tests:** a first session gives 9.7; a session resumed at 19.0 gives 5.27; 13.73 is refused; a block above the session cap is skipped.
3. **CC:** before `region_cc`, each E region mask must have the image's shape. A mismatch fails the block (via point 1) and is never scored.
4. **Prefetch:**
   - `phasec.prefetch(tasks, workers=6, depth=64)` runs each task in a thread pool, at most `depth` ahead, and keeps the order. A task's exception is raised at its turn, and pending work is cancelled when the consumer stops.
   - The work is split into one task per image: `phasec.item_tasks` / `item_from_row` (decode, P5 perturbation) and `testsets.file_item_tasks` / `file_item` (decode, harmonize). `items_from_rows` and `file_items` are unchanged in output.
   - It wraps the item streams of the P1, P2, P3, P3b, P4 and P5 blocks. The timings block stays unprefetched, as the reference.
   - **Speed is measured:** each block logs `images_per_s` from its own stats, and cell 10 prints status, minutes and images/s per block.
   - **Test:** the prefetched P5 items equal the plain ones (uids and arrays, in order, with 6 workers and depth 4); a worker's error propagates.
- **Checks (sandbox):** ruff clean; pytest 579 passed, 0 failed; repo audit ok; dry runs of notebooks 14, 15, 16, 17, 18 and 18b passed.
- **Not measured here:** the real speed-up, which comes from the L4 run's `images_per_s`.

## Notebook 18 run (Phase D, CP6) and the CP6 analysis code (Dhanush's review) — 2026-11-25

### Notebook 18 run (T4, paid; commit `f2fd5b9`; result `runs/cp6/cp6_reports_seed42.json`)
- **Sessions:** two.
  - **Session 1** (from the old main): the grounded loop finished; the image-baseline smoke test stopped the run (Qwen2-VL looped on `evidence_ids`, fixed in #59). No compute record was saved for this session.
  - **Session 2** (main `f2fd5b9`): the grounded reports were reused (0.0 min), and the image baseline ran in 26.15 min. The session took 0.9228 h of wall time; torch 2.14.0 was unchanged by the vLLM install.
- **CU:** **2.94 by balance for both sessions** (26.37 → 23.43, Dhanush), against an estimate of 1.5 for one session. The record gives 1.181 for session 2 (the 1.28 CU/h rate × wall time), so session 1 took about 1.76 by difference.
- **Models:** `Qwen/Qwen2.5-7B-Instruct-AWQ` @ `b25037543e93…` and `Qwen/Qwen2-VL-7B-Instruct-AWQ` @ `6ec2560b0afc…`; vLLM 0.33.0, float16, temperature 0. Verifier rules as pre-registered (τ_E 0.6, tolerances 0.01 / 2% / 1 point, 2 retries).
- **First pass, P6** (limitation claims are left out of GR / HR-E, per the spec card):
  - 5,089 claims, 4,849 passed: **GR 0.9528, HR-E 0.0472**.
  - Rejections by rule: a 102, schema 67, b 57, c′ 31, c 30. A claim breaking two rules counts under both.
  - Unparsed first answers 0; verdict mismatches 0; confidence mismatches 5.
  - Limitation claims: 357 passed, 212 failed.
- **First pass, P6_mllm:** 1,689 claims, **GR 0.9568, HR-E 0.0432**.
- **Final reports (1,500):** retries 0 / 1 / 2 for 1,088 / 301 / 111 reports; 77 claims dropped; 0 verdicts and 0 confidences replaced.
- **HR-GT** (wrong / checkable), without the 26 flagged SID-Set masks; the value with them is in brackets:

| Variant | P6 (1,474 images) | P6_mllm (486 images) |
|---|---|---|
| Grounded, final | 470/2,707 = 0.1736 [0.1750] | 141/891 = 0.1582 [0.1618] |
| No verifier (first pass) | 482/2,735 = 0.1762 [0.1776] | 146/899 = 0.1624 [0.1658] |
| Template (as run, see the bug below) | 907/3,980 = 0.2279 [0.2316] | 283/1,329 = 0.2129 [0.2229] |
| Image baseline (Qwen2-VL) | — | 355/601 = 0.5907 [0.5939] |

- **Verdict accuracy:** 0.8161 on P6 [0.818] and 0.8189 on P6_mllm [0.822], the same for all three EviGround variants because the verdict is the detector's. The image baseline scores 0.3128 [0.31].
- **Edited-region claims without a region:** 0 in every variant.
- **Image-baseline boxes:** 718 ok; 0 partly off, 0 fully off, 0 missing, 0 unparseable. Only 601 claims are checkable, so about 100 boxes sit on claims that HR-GT does not score (types other than `edited_region`).
- **Smoke tests on the T4:** image verdicts `locally_edited`, `real`; raw boxes [734, 0, 1000, 500] and [0, 0, 1000, 1000].

### Bug: the template failed the verifier on 91 of 1,500 reports (1,409 passed)
- **What happened:** `variants.template_report` described every E region, including those with mask_conf < τ_E = 0.6. Rule (c) rejects exactly that, so the template claimed what the grounded LLM is not allowed to claim, and its HR-GT counts those claims.
- **Why the run did not stop:** notebook 18 asserts that every template passes only in the dry run, where every dry E region was above τ.
- **Diagnosis (sandbox):** evidence numbers are rounded to 2–3 decimals, so rule (b) cannot fail on them, and every other template claim is built from the cited entry. The only rule the template can break is (c). Notebook 18b counts the failing rule on all 1,500 reports to confirm it.
- **Fix:** `template_report(record, min_mask_conf=τ_E)` skips an E region below τ_E, as the LLM must. `min_mask_conf=None` reproduces the as-run template, and is kept only to report the Phase D numbers beside the fixed ones.
- **Tests:** the fixed template passes every rule on 90 records built by the real M5 code (`evidence.evidence_record`; all three verdicts, 0–2 E regions with mask confidence 0.5–1.0). The as-run template breaks exactly rule (c) on a 0.55 region and the fixed one drops it.

### CP6 analysis code (Dhanush's review, 25 Nov; 0 GPU)
- **`verifier.hr_gt_counts` / `hr_gt_summary`:** HR-GT is also split into the verdict (one checkable claim per report) and the region claims, as `verdict_claims` / `region_claims` = {checkable, wrong, rate}. The totals are unchanged.
- **`score_all_boxes=True`:** a sensitivity check for the image baseline that scores every claim carrying its own box, whatever its type. EviGround claims carry no box, so they are unaffected. The pre-registered rule stays primary.
- **`verifier.first_pass_metrics`:** adds `limitation_rejections_by_rule` (failed limitation claims by rule); GR / HR-E are unchanged.
- **New `explain/cp6analysis.py`:**
  - `rule_counts` (failing claims by rule and by claim type);
  - `final_check` (CP6 criterion 1: every final claim passes every rule, and the final verdict and confidence match the evidence);
  - `verdict_confusion` (3 × 3, plus unparsed);
  - `boxes_by_claim_type`;
  - `read_entry` (one report to read, each claim with its verifier errors).
- **Notebook 18b `18b_cp6_analysis.ipynb` (CPU runtime, about 0.05 CU estimated):**
  - It reads notebook 18's JSONL files, the P6 bundles and the P6 image tar.
  - It recomputes the as-run HR-GT and **stops unless it matches `cp6_reports_seed42.json` exactly**; outside the dry run that file is a required pre-flight input (Codex P2), so the check cannot be skipped.
  - It writes `cp6_analysis_seed42.json` (items 1–5 of the review) and `cp6_read30_seed42.json` (the same 30 reports as notebook 18, for Dhanush's read beside the images).
  - Dry run in CI: one dry E region below τ, so the as-run template fails once on rule (c) and the fixed one passes.
- **Tests:** `tests/test_cp6_analysis.py` (8 tests; composite asserts split, SonarCloud S9073). The older HR-GT tests in `tests/test_cp6.py` now compare the totals only, since the split adds keys.
- **Checks (sandbox):** ruff clean; pytest 576 passed, 0 failed; repo audit ok; dry runs of notebooks 14, 15, 16, 17, 18 and 18b passed.
- **Not run here:** the real analysis (needs the Drive files). Dhanush runs notebook 18b on a CPU runtime.

## Review fixes for notebooks 17 and 18 (Dhanush, 25 Nov) — 2026-11-25

- **Notebook 18:**
  - **vLLM is installed in cell 1, before anything imports torch.** `vllm==0.33.0` pins torch, and a torch replaced after it was imported would not match vLLM.
  - Cell 1 records torch's version before and after the install. If it changed, it prints "Runtime -> Restart session, then Run all" and stops.
  - A second Run all finds vLLM 0.33.0 already installed and skips the install.
  - The result file records `torch.before` / `torch.after`. The dry run is unchanged (no install).
- **Notebook 17:**
  1. **Block provenance:** the git object hashes at HEAD of `src/`, `configs/` and notebook 17 itself (`phasec.code_tree`) replace the commit. A resume after a docs-only merge therefore reuses finished blocks, while a change to the code, a config or the notebook reruns them (Codex P1 on #59). The commit stays in the result file for reference.
  2. **Estimates:** `EST['p5_det']` = 1.7 (52k image passes, with resize ×1.5), so the total estimate is 9.45 CU. The 8.9 I quoted before was off; the old sum was 9.05.
  3. **Codex #58 P2:** no check inside a block, since a block-level resume would discard partial work. The check between blocks stays, and the thread is answered and resolved.
  4. **`CU_CAP` = 9.7** is prefilled (the hard limit is 11; the largest block, about 1.7 CU, cannot push past it).
- **Notebook 18 image baseline (T4 smoke test, 25 Nov):** cell 5 stopped on its smoke test; 1 of the 2 answers had no JSON object.
  - **Raw text:** Qwen2-VL filled `evidence_ids` with 1, 2, 3, … and never closed the JSON. This happened at both 768 and 2048 tokens, so it is a loop, not truncation.
  - **Fix:** the image baseline has no evidence record, so `IMAGE_SCHEMA` drops `evidence_ids`; `parse_report` still adds an empty list, so the report shape is unchanged. The prompt also asks for at most 5 claims and no other fields.
  - **Unchanged:** the grounded prompt; a looping answer in the full run still counts as unparseable, which is a wrong verdict in HR-GT.
  - **Tests:** the image prompt has no `evidence_ids` and has the claim limit; a looping answer raises `ReportError`.
  - **Checked on the T4 in the open session:** with the fixed prompt, both smoke images parse, with boxes [734, 0, 1000, 500] and [0, 0, 1000, 1000] on the 0–1000 grid.
- **Test:** `test_a_docs_only_commit_keeps_the_code_hashes_and_reuses_blocks` uses a temporary git repo.
  - A docs-only commit changes HEAD but none of the hashes, and the block is reused.
  - A change under `src/`, in `configs/` or in the notebook each reruns the block.
- **Checks (sandbox, after the image-prompt fix):** ruff clean; pytest 568 passed, 0 failed; repo audit ok; dry runs of notebooks 14, 15, 16, 17 and 18 passed.

## PR Z — Phase C code: CC, P5 perturbations, notebook 17 under a CU cap — 2026-11-25

Sandbox only. Phase C needs Dhanush's go-ahead and a `CU_CAP`.

- **`explain/cc.py` (the CC rule fixed by Dhanush on 24 Nov; spec card `sg_a9hzcfnc3m`):**
  - each tile runs once through CLIP and the trace CNN (`branch_tokens`);
  - a token belongs to a region at ≥ 25% of its pixels;
  - the region's tokens are replaced by the tile's mean token in every tile it covers, with the class token kept, and fusion, gate and head re-run;
  - the image level is re-aggregated (mean of P(real) and P(generated), max of P(edited));
  - a region passes at a drop of P(predicted class) ≥ 0.2 **and** above the mean drop of 10 equal-size random token sets, drawn per tile and seeded per image and region;
  - a region with no token at 25% is counted apart.
- **`eval/perturb.py` (P5):** JPEG 95/75/50 (4:2:0), resize ×0.5/0.75/1.5 (bicubic, masks nearest), blur σ 1/2/3, Gaussian noise σ 5/10/20 (seeded per uid and level). That makes 13 conditions with the clean image. The levels are proposed in card `sg_a9hzcfnc3m`.
- **`eval/phasec.py`:**
  - `run_block`: before each block, the CU used (2.2 CU/h × wall) plus the estimate is checked against `CU_CAP`. The first block over the cap stops the session cleanly: it and every later block are logged as skipped. A saved block is reused.
  - Items from staged test-set rows: DiffSeg30k masks as in training, BR-Gen and SID-Set masks at L > 127.
  - Generic tiled scoring, and summaries for P3 (BR-Gen per method, region, source and edited-share bin, SDXL apart), P3b (3-class accuracy, per-class F1, pixels on tampered images), P4 (accuracy, real and fake recall, AP) and P5 (per condition).
- **Notebook 17 (`make_nb17.py`; L4, bf16; estimate 8.9 CU for every block):**
  - The inputs are the test-set tars of notebook 16, the P6 tar and bundles, the four checkpoints and the cached probes.
  - The blocks run in priority order: P1/P2/P3 for seed 42, the detection model on P1, P1/P2/P3 for seeds 123 and 2026, then CC, P3b, P4, P5 and the timings.
  - The result goes to `runs/phase_c/phase_c_seed42.json`, followed by the compute record (balance) and `release()`.
  - A CI dry run uses tiny checkpoints and fake tars.
- **Tests:**
  - CC: the 25% membership, including small tiles; mean-token removal with the class token kept; random sets matching the per-tile counts; a region carrying the evidence passes while a dark region does not; the tile-aggregated probability; unscored regions; seeding.
  - Perturbations: each one's effect and determinism; resize keeps the mask aligned.
  - Blocks: run, reuse, stop at the cap, and skip everything after the stop.
  - Mask reading by source, and the P3/P3b/P4/P5 summaries.
- **Review fixes (PR #58):**
  - **Codex P1:** a saved block is reused only when its recorded inputs match exactly: the git commit, the hashes of the checkpoints, probes, test tars and P6 tar, the subsets, the P5 levels and the CC rule. Otherwise it runs again, logged as `rerun` with the changed inputs.
  - **Codex P2** (the cap is checked between blocks, not inside them): answered on the thread; Dhanush decides whether to add a check inside blocks.
  - **SonarCloud:**
    - S3776: the timing block is split into helpers;
    - S1192: `BEST` replaces the repeated `'best.pt'`;
    - S7632: a function replaces a lambda that carried a suppression comment (named `amp_ctx`, S1542);
    - S7519: `dict.fromkeys`.
- **Checks (sandbox, after the review fixes):** ruff clean; pytest 565 passed, 0 failed; repo audit ok; dry runs of notebooks 14, 15, 16, 17 and 18 passed. The notebook 17 dry run checks both reuse and rerun.
- **Not run here:** real models and data, GPU timing.

## Notebook 16 run (test-set tar cache, CPU) and its COCO staging fix — 2026-11-24

- **Run:** CPU runtime, commit `ac15b6e`, 1.4031 h wall. **0.11 CU by balance** (26.48 → 26.37); the record says 0.112 (0.08 CU/h × wall).
  - Every tar was re-hashed from its Drive copy (`drive_sha256_ok` true) and one seeded member decoded from it.

| Set | Images | Masks | Tar size | Tar SHA-256 | Build minutes |
|---|---|---|---|---|---|
| `p1_subset` | 20,000 | 0 | 5,120,768,000 B | `b9d659ed5f4e6db0d62386d3be3597eb22f648bcd325fe59290dd11a65e5af61` | 14.22 |
| `p2` | 2,434 | 2,434 | 1,687,879,680 B | `03da7010357d49c4a4609be43bedeb5a828ad4480228c126d61be20be3e25977` | 12.2 (DiffSeg30k staged in 10.8) |
| `p3_brgen` | 6,000 | 6,000 | 2,717,265,920 B | `7521bef5e9b39f4c68a93b56188f63210a3038d47ec77116658b5aa93e73424b` | 19.16 |
| `p3b` | 6,000 | 2,000 | 3,402,178,560 B | `471f7e09ed1079ca829541b005b029908daca8a66a549e9eb6a17215709a6cdc` | 28.57 (SID-Set staged in 25.6, 21.1 GB) |
| `p4` | 5,000 | 0 | 520,243,200 B | `a7563ddb51a74fcab4acce1eb678b1ea8a1e4a308e6709be7dbe5dadbd0805d8` | 2.35 |
| `claims_edit_src` | 150 | 0 | 21,913,600 B | `e69840a2912cb1d8c6308ce79791a0877ada3d44a75c9232bdc59d69c5b9b02f` | 0.02 |

  - The build minutes of the first five come from the cell output. After the restart (below) the record file shows those sets as "reused", at about 0 min.
- **P5 frozen** (before any model saw it): 4,500 images (250 + 250 per generator from the P1 subset, plus 500 DiffSeg30k held-out); seed 42, salt `p5_half_v1`; SHA-256 `7d62dd00a4a919b59f12f83e5d86b22f18faadaf773362e0d2e5b8100c716c8d`.
- **Stage round trip (`p2`):** 2,434 rows, and the first 2 items decoded.
- **CP5 sensitivity (cell 6; the CP5 record stays as run):** 26 aspect-mismatched SID-Set uids were left out.
  - EPG ratio, Grad-CAM++ / decoder, as run → without them:
    - all parts: 1.162 / 1.654 → 1.161 / 1.652 (1,200 → 1,174 images);
    - SID-Set: 1.420 / 3.041 → 1.424 / 3.123 (400 → 374);
    - DiffSeg30k held-out (1.292 / 1.782) and BR-Gen (1.002 / 1.197): unchanged.
  - Token deletion: valid with both maps PASS for all parts, DiffSeg30k and BR-Gen; SID-Set uninformative in both variants (100 → 91 images).
- **Bug (cell 5, `claims_edit_src`):** `FileNotFoundError` on `/content/data/coco_val2017/val2017/….jpg`.
  - The manifest's `test_P7` paths point at the local staged COCO copy, but only the DiffSeg30k and SID-Set sets called `_ensure`.
  - The dry run did not catch it, because its fake world had staged COCO in cell 3.
  - **In Colab:** one cell ran `ensure_data(datasets=['coco_val2017'], stage_local=True)`, then cell 5 was re-run. The five finished sets were reused after a size check, and `claims_edit_src` was built.
  - **Fix:** `rows_claims` calls `_ensure(['coco_val2017'])`. In the dry run, `_ensure` now also runs `ensure_data` (fake sources), and cell 3 deletes the local COCO copy. Without the fix the dry run fails with the same `FileNotFoundError`, and with it the run passes (both checked).
- **Checks (sandbox):** ruff clean; pytest 543 passed, 0 failed; repo audit ok; dry runs of notebooks 14, 15, 16 and 18 passed. A copy of notebook 16 without the fix fails its dry run with the Colab error.

## PR Y — CP6 code: grounded reports, the verifier, the A5 variants (notebook 18, MockLLM) — 2026-11-24

- **Pre-registered (spec card `sg_8niham6bui`, waiting for Dhanush; decided 24 Nov before CP6):**
  - **Claim schema:** each claim has a `claim_type` (`verdict`, `edited_region`, `attribution`, `global`, `limitation`).
  - **Rule (b), numbers:** a quoted number matches if |quoted − value| ≤ max(0.01, 2% of |value|); a percentage is compared with value × 100 for values in 0–1, and with `area_pct` directly, within 1 point.
  - **Rule (c), E regions:** mask_conf ≥ 0.6.
  - **Rule (c′), A regions:** attribution claims only, never "edited". Rejections are reported per rule and per region type.
- **`explain/llm.py`:**
  - `MockLLM` is deterministic and schema-valid. Its faults can be injected: a missing ID, a wrong number, a weak region, an A region called edited, broken JSON. It repairs the fault on a retry.
  - `VLLMBackend` runs vLLM with the official AWQ checkpoints at revisions pinned by commit (`Qwen/Qwen2.5-7B-Instruct-AWQ` `b2503754…`, `Qwen/Qwen2-VL-7B-Instruct-AWQ` `6ec2560b…`): float16, temperature 0, batched, with `close()` between models. vLLM is imported only when the backend is built.
  - `MockVL` stands in for the image baseline.
- **`explain/prompts.py`:**
  - The grounded prompt is built from the evidence record's own keys only: no uid, no path, no pixels.
  - It also holds the retry prompt, the image-baseline prompt (the same schema plus a box per region claim) and `parse_report`.
- **`explain/verifier.py`:**
  - `check_claim` applies the schema check and rules (a), (b), (c) and (c′).
  - `run_grounded` runs a batched first pass, then at most 2 retry rounds. Claims still failing are dropped, and the first pass and the final report are both kept.
  - `first_pass_metrics` gives GR and HR-E with rejections per rule and region type.
  - `hr_gt_counts` / `hr_gt_summary` score HR-GT: the verdict, plus region boxes with < 10% inside the mask counted as wrong. They also give verdict accuracy.
- **Review fixes (Codex, PR #56):**
  - P1: attribution claims (A regions of a fully generated verdict) are not scored against an edit mask, because they have no ground truth. Only edited-region claims are checkable for HR-GT.
  - P2: the report's top-level verdict must equal the evidence verdict. It is returned on retry, and still-wrong verdicts are replaced by the evidence verdict (`verdict_replaced`, counted in notebook 18).
  - P2: any part of a box outside the image counts as outside the mask.
- **Review fixes (Dhanush, 24 Nov; spec card `sg_987rukk5z8` for the additions):**
  1. **Image-baseline boxes:** Qwen2-VL is asked for its native format, (x1, y1, x2, y2) on a 0–1000 grid. `variants.grid_box_to_pixels` converts each box to a pixel [x, y, w, h] with that image's width and height; `to_pixel_boxes` counts boxes that are ok, partly off the image, fully off it, or unparseable. An unparseable box counts as a wrong region.
  2. **Retry edge case:** an unparseable retry now keeps the last parsed report and its checks, and the final report is built from those. The verdict is replaced whenever it differs from the evidence verdict.
  3. **Rule additions:**
     - rule (b) accepts region counts;
     - `limitation` claims are exempt from rule (a), may not cite E/A, and are left out of GR/HR-E (counted apart);
     - the top-level confidence is checked against PRED[verdict], with a retry, then replaced and flagged.
  4. **Notebook 18 pins `vllm==0.33.0`**, after reading its source: CUDA arch 7.5 is in its build list, AWQ needs capability ≥ 7.5, there is a float16 path for Turing, Triton/FlashInfer/SDPA fallbacks below sm80, and abi3 wheels for Python 3.11–3.14. Smoke cells run 4 grounded prompts and 2 images on the GPU, and stop if any answer does not parse.
  5. **Notebook 18 cell 6** keeps only each image's size, mask and metadata, not the images.
  - **Tests:** the grid-to-pixel conversion on a 640×480 image, box counts, the unparseable-retry case, region counts, limitation claims, confidence.
- **`explain/variants.py`:** the fixed template (it passes the verifier by construction, which the tests check) and the image baseline.
- **`eval/p6cache.py`:** the P6 cache reader and the aspect check, moved out of `p6data` so that the CP6 session never imports the detector code. `p6data` re-exports them.
- **Notebook 18** (`make_nb18.py`; T4, fp16; about 1.5 CU paid, 0 on a free account; estimate):
  - grounded reports for all P6 images, with resume;
  - the image baseline on P6_mllm, with resume;
  - HR-GT and verdict accuracy for every variant, without and with the flagged SID-Set masks;
  - 30 reports saved for reading beside their evidence;
  - the result file, then the compute record (balance), then `release()`.
  - A CI dry run with MockLLM and MockVL is added.
- **Rule added 25 Nov (Dhanush; spec card `sg_24pyjd64if`): edited-region claims without a region.**
  - **The rule:** an `edited_region` claim is checkable in HR-GT and counts as wrong when it gives no box (image baseline) or cites no existing E region (EviGround, first pass or final). That includes a claim citing only A or G entries, or an unknown E id.
  - **Reporting:** `hr_gt_counts` returns `no_region`, and `hr_gt_summary` reports `claims_without_region` per variant. The image baseline's box counts gain `missing`, which used to be counted as `unparseable`.
  - **Smoke cell:** notebook 18's Qwen2-VL smoke cell (2 images) prints the raw boxes and stops unless every numeric box lies in 0–1000 (`variants.raw_grid_boxes`, `boxes_on_grid`), so the native-format assumption is checked before the 500-image run.
  - **Tests:**
    - an empty citation, an unknown E, A only and G only each count as wrong and as no-region;
    - an image claim with no box counts the same way;
    - the per-variant totals;
    - global claims are still not checkable;
    - the grid check rejects pixel-sized and negative boxes.
- **SonarCloud fix (S3776, critical):** the claim count in `verifier.first_pass_metrics` moved into a helper, `_tally_claims`, which brings the cognitive complexity from 17 to under 15. The output is unchanged: checked equal to the previous version on 2,000 random sets of results.
- **Checks (sandbox, after the review and Sonar fixes and the 25 Nov rule):** ruff clean; pytest 543 passed, 0 failed; repo audit ok; dry runs of notebooks 14, 15, 16 and 18 passed.
- **Not run here:** vLLM, the real Qwen models, GPU timing. Notebook 18 pins `vllm==0.33.0` and records the installed version at run time.

## PR X — Drive test-set tars and the P5 freeze (notebook 16, CPU) — 2026-11-24

- **`data/testcache.py`:** one tar per test set, holding the **original file bytes** (images and masks, not re-encoded) and a manifest. The manifest records the SHA-256 of each member and of the tar, and each image's row with the paths left out.
  - **`build`:** writes the tar and the manifest.
  - **`publish`:** copies both to Drive, re-hashes the tar **from Drive**, and decodes one seeded random member of the Drive copy (`drive_sha256_ok`, `decode_check`). If either check fails, nothing is written to Drive.
  - **`is_ready`:** true when a verified tar of the recorded size is on Drive.
  - **`stage`:** copies the tar and checks it and every member against the manifest. It refuses unknown or missing members, unpacks, and returns rows that `testsets.file_items` reads unchanged.
- **`subsets.p5_subset`:** P5 at about half the spec's size (Dhanush, 24 Nov): 250 real + 250 generated per GenImage generator, drawn from the frozen P1 subset, plus 500 DiffSeg30k held-out images from P2. The images are already in the P1 and P2 tars, and the perturbations are applied at run time.
- **`cp5.aspect_sensitivity`:** CP5 per part, as run and without the 26 aspect-mismatched SID-Set masks: the EPG ratio per map (notebook 14) and the token-deletion verdict (notebook 15). This is a sensitivity check only.
- **Notebook 16** (`make_nb16.py`, CPU runtime, about 0.2–0.3 CU estimated):
  - freezes P5 into `eval_subsets.json`, or reuses it if already frozen;
  - builds and publishes `p1_subset`, `p2`, `p3_brgen`, `p3b`, `p4` and `claims_edit_src`, one at a time, freeing the staged files after each; a set already verified on Drive is skipped;
  - prints the CP5 sensitivity table if the notebook 14/15 files are on Drive;
  - does one full staging round trip (`p2`), then writes `test_cache_record.json` and `compute_test_cache.json`.
- **Checks (sandbox):** ruff clean; pytest 508 passed; repo audit ok; notebook 16 dry run passed (fake world, every set, Drive re-hash and decode check). CI step added.
- **Not run here:** the real data, sizes and timing on Colab.

## PR W — compute record per GPU type; SID-Set aspect-ratio exclusion pre-registered — 2026-11-24

- **Compute record (`utils/session.py`):**
  - `CU_RATES` gives the rate per runtime type: L4 2.2 and T4 1.28 CU/h, both measured from Dhanush's balance (notebook 13; notebook 15: 1.71 CU over 1.3405 h), plus CPU 0.08.
  - `finish(..., gpu=...)` takes the rate of the GPU the session ran on and writes `gpu_type`, `cu_estimate`, `cu_balance_start`, `cu_balance_end`, `cu_measured` and `cu`.
  - `cu` is the balance drop when both balances are known (`cu_source: balance`), otherwise the rate estimate. `compute_units` stays as an alias.
  - `with_balance(info, balance_end)` returns the record with the balance read after the run (no file I/O).
  - Notebooks 14 and 15 pass the GPU name.
  - **Why:** notebook 15 ran on a T4 and its record priced it at the L4 rate (2.949 CU against 1.71 by balance).
- **SID-Set aspect-ratio exclusion (`eval/p6data.py`; spec card `sg_nj9cpnxxvd`, decided after CP5, prospective):**
  - A SID-Set mask whose aspect ratio differs from its image's by more than 2% is resized (the notebook 14 rule) and flagged `mask_aspect_mismatch`; it no longer stops the run.
  - Any other part still stops on such a mask (none was found).
  - `mask_metric_items` is the one filter for EPG, HR-GT and CC: flagged masks are left out unless `include_mismatched=True` (the sensitivity check).
  - Items from the notebook 15 P6 tar, cached before the flag existed, are recognised from their recorded mask size (`is_aspect_mismatched`).
  - **Review fixes (PR #54):**
    - SonarCloud S2083 (blocker): the balance helper that read and rewrote a JSON file is replaced by the pure `with_balance(info, balance_end)`.
    - Codex P1: notebook 14 writes `mask_aspect_mismatch` into each P6 record. `faithfulness_by_part` stays the as-run CP5 record (all masks); `faithfulness_by_part_excl_mismatched` is the sensitivity check (`p6data.record_variants`). Records resumed from before the flag count as not flagged, and their number is saved.
    - The rule applies prospectively (CP6 HR-GT, Phase C CC, later EPG); the CP5 as-run numbers are unchanged (Dhanush, 24 Nov).
  - `resize_summary` counts the flagged masks per part.
- **Checks (sandbox):**
  - ruff clean; `pytest` 497 passed; `repo_audit --history` ok; notebook 14 and 15 dry runs passed.
  - New tests: rate per GPU, balance preferred, `with_balance`, unknown GPU; SID-Set flagged not raised, DiffSeg still raises, the filter's default and sensitivity modes, old cache entries recognised.

## Notebook 15 run: CP5 token deletion and randomization rerun (Colab, **T4**) — 2026-11-24

Run on main at `1050c24`, files written 13:18 UTC: `cp5_token_deletion_seed42.json`, `p6_token_deletion_seed42.csv`, `p6_token_deletion_records_seed42.jsonl`, `cp5_token_curves.png`, `compute_cp5_token.json`, and the P6 cache `runs/cache/p6_images.tar` (1,500 images, SHA-256 `1ae27a38fce2…`) with its manifest.

- **GPU:** the record says `Tesla T4`; the run was planned for the L4. Autocast was bf16 as in the L4 notebooks. The notebook 14 maps it reads came from the L4.
- **Cell 4 stopped once** on the 2% aspect-ratio guard (a 764×1024 mask on a 1024×1024 SID-Set image). With Dhanush's approval a Colab cell resized every mismatched mask to its image (the notebook 14 rule) and listed the aspect mismatches, then built the cache without staging again. Resized: SID-Set tampered 26 of 400 (all aspect mismatches, from sizes such as 764×1024, 1024×683 and 527×1024), DiffSeg30k 0, BR-Gen 0. The list is in the result file under `p6_mask_resize`.
- **Token deletion (300 `P6_deletion` images, 10 random orders, 12.26 min):**

| | All | DiffSeg30k held-out | BR-Gen | SID-Set tampered |
|---|---|---|---|---|
| Oracle vs random (p) | 0.511 vs 0.569 (5.3e-6), **valid** | 0.692 vs 0.823 (2.6e-7), valid | 0.510 vs 0.544 (0.008), valid | 0.331 vs 0.340 (0.52), **not valid** |
| Decoder | **0.435, PASS** (p 2.5e-35) | 0.630, pass | 0.438, pass | 0.238 (uninformative) |
| Grad-CAM++ | **0.503, PASS** (p 1.7e-17) | 0.704, pass | 0.494, pass | 0.310 (uninformative) |

  - Without the 9 deletion images whose SID-Set mask was stretched: oracle 0.512 vs 0.571 (p 6.5e-6), decoder 0.436, Grad-CAM++ 0.504, both pass; SID-Set still not valid.
- **Randomization, SSIM (Spearman) per cumulative step:**
  - validation Grad-CAM++: heads 0.287 (0.113), fusion 0.287 (0.091), trace 0.243 (0.040), LoRA 0.376 (0.043);
  - validation decoder: 0.123 (−0.045), 0.122 (−0.044), 0.546 (0.184), **0.546 (0.130)**;
  - P6 Grad-CAM++: 0.325 (0.129), 0.271 (0.065), 0.117 (0.043), 0.260 (0.011);
  - P6 decoder: 0.085 (0.017), 0.085 (0.017), 0.289 (0.027), 0.289 (0.002).
  - Grad-CAM++ on validation ended at 0.376 here and 0.455 in notebook 14 (same tiles); the randomized weights differ between runs.
- **Verdict:** CP5 stays FAIL (decoder fails randomization SSIM, Grad-CAM++ fails EPG); decoder primary. Recorded in `docs/CHECKPOINTS.md`.
- **Compute:** 1.3405 h wall. **1.71 CU by balance** (28.19 → 26.48). The record's 2.949 CU uses the L4 rate (2.2 CU/h), which does not apply to a T4; its `cu_balance_start` reads 28.02.

## Notebook 14 run: CP5 on validation and the P6 explanation pass (Colab L4) — 2026-11-19

Run on main at `1973329`; the result files were written at 18:56 UTC. Results are read from Drive: `cp5_evidence_faithfulness_seed42.json`, `compute_cp5.json`, `p6_randomization_seed42.json`, `p6_faithfulness_seed42.csv` and the bundles in `runs/explain/p6_unified_ctx_seed42/`.

**CP5 on validation: FAIL** under the agreed rule (200 edited validation images; randomization on 30 best tiles):

| Map | EPG / area (bar 1.5×, p < 0.01) | Randomization, last-step SSIM (bar < 0.5) | Deletion AUC vs random (must be lower) | Insertion AUC vs random |
|---|---|---|---|---|
| Grad-CAM++ | 0.4060 / 0.2952 = **1.38×** (p 2.3e-7): fail | **0.455**: pass | 0.919 vs 0.832: fail | 0.922 vs 0.832 |
| Mask decoder | 0.5910 / 0.2952 = **2.00×** (p 4.1e-33): pass | **0.545**: fail | 0.921 vs 0.832: fail | 0.936 vs 0.832 |

- **The deletion test was confounded.** Removed pixels are replaced by a blurred copy, and a blurred patch inside a sharp image is itself a local edit. So P(edited) stayed near 0.9 in every order, and deletion and insertion AUCs came out almost equal (0.919 / 0.922).
- **The decoder's randomization SSIM** falls to 0.21 once the decoder is randomized, then rises to 0.54 when the trace branch is randomized too. That is SSIM between two near-flat maps.
- **Decision (Dhanush, 24 Nov):**
  - CP5 recorded as FAIL;
  - the spec's fallback applied (the mask decoder is primary, Grad-CAM++ secondary; CP6 uses the decoder map);
  - one pre-registered repair of the test (PR U, notebook 15).
- **P6 (1,500 images, all written as bundles):**
  - **EPG ratio, Grad-CAM++ / decoder:** all 1.16× / 1.65×; DiffSeg30k held-out 1.29× / 1.78×; SID-Set tampered 1.42× / 3.04×; BR-Gen 1.00× (p 0.52) / 1.20×.
  - **Randomization last step (50 tiles):** Grad-CAM++ 0.507, decoder 0.290.
  - **Deletion (300):** 0.890 / 0.912 vs random 0.730; insertion 0.878 / 0.919 vs 0.732.
- **P6 masks of another size:** some real P6 masks are not the size of their image, and cell 7 crashed on them. Dhanush patched cell 7 in Colab: such a mask is resized to the image with `F.interpolate(mode='nearest')`, then > 0. The P6 numbers here were computed with that patch. The loaders now do the same (PR U), and notebook 15 reports how many masks were resized, per part.
- **P6 verdicts:**
  - edited images → 1,040 edited, 150 real, 10 generated;
  - generated → 79 generated, 45 edited, 26 real;
  - real → 108 real, 31 edited, 11 generated.
- **Compute:**
  - the record covers only the last session (0.639 h, 1.405 CU at 2.2 CU/h; staging 9.28 min, the P6 pass 5.1 min in that session);
  - Dhanush's balance after the run: **28.19 CU**, about **7 CU** spent against an estimate of 3.0. The difference was an earlier, slower or restarted session that the notebook did not record.

## PR U — CP5 repair: token-level deletion before fusion, the P6 cache (notebook 15) — 2026-11-24

- **Rules pre-registered in the spec** (cards `sg_jrepjxk8bs`, `sg_rdyd3wa8x3`, waiting for Dhanush) before notebook 15 runs:
  - **Removal:** fused-grid positions in attribution order; at each removed position the semantic patch token **and** the trace token become their per-tile mean token; fusion + gate + class head are re-run. The CLIP class token is kept.
  - **Orders:** oracle, decoder, Grad-CAM++, and the mean of 10 seeded random orders.
  - **Validity first:** the oracle must beat random with p < 0.01, else the test is uninformative.
  - **Per-map pass:** below random with p < 0.01.
  - **Randomization:** SSIM < 0.5 stays the criterion; Spearman is reported beside it.
- **`EviGround.branch_tokens` / `logits_from_tokens`:** the branch tokens before fusion, then fusion → class head. `forward` now shares `_trace_tokens`.
- **`explain/cp5.py`:** `token_scores`, `token_deletion`, `token_deletion_verdict`, `bundle_tile`, `spearman`. `randomization` also reports Spearman per step.
- **`eval/p6data.py`:** `write_cache` / `read_cache` / `cached_items`, a tar of the decoded P6 images and masks with a SHA-256 manifest. Any changed member stops the run.
- **`p6data.align_mask`:** the notebook 14 cell 7 patch moved into the loaders. An edit mask of another size is resized to its image with `torch.nn.functional.interpolate(mode='nearest')`, then > 0, for all three edited parts (DiffSeg30k's editor map too). The original size goes to `meta['mask_resized_from']`, and the cache stores the aligned mask. A mask whose aspect ratio differs from its image's by more than 2% stops the run (Dhanush, 24 Nov). `resize_summary` gives the count per part, which notebook 15 prints and saves as `p6_mask_resize`.
  - **My miss:** the loaders never compared mask and image sizes, and the fake world had only same-size masks, so no dry run could catch it. The dry world now has half-size SID-Set and DiffSeg30k masks.
- **`session.finish(..., balance_start=)`:** records `cu_balance_start`.
- **Notebook 15** (`make_nb15.py`, L4, estimate 1.5 CU):
  - `CU_BALANCE_START` is required;
  - the P6 cache is reused if present, else built from staging;
  - token deletion on the 300 `P6_deletion` images, with resume;
  - randomization reruns on the 30 validation and 50 P6 tiles;
  - result file, CSV, curves and compute record, then `release()`.
  - A CI step runs its dry run.

### Checks (sandbox, CPU)
- **New tests:**
  - `test_token_hooks_reproduce_the_forward_logits`;
  - token deletion with a synthetic head: the oracle beats random, a good map passes, a random map fails, and a flat head is flagged uninformative;
  - `token_scores` and Spearman;
  - `bundle_tile`;
  - the cache round trip, and a changed member refused;
  - `align_mask`: unchanged at the same size, equal to the notebook 14 rule on a half-size mask, a 1% rounding difference accepted, another aspect ratio refused; each edited part aligned from a half-size mask (DiffSeg30k editor values kept), the loader stopping on a misshaped mask, and the cache keeping the aligned mask.
- **Notebook 15 dry run:** passed.
  - **One-off check** (`/tmp/claude-0/-home-user-Paper1/d56e2aef-4c2a-5b25-a13a-a24272263c08/scratchpad/nb15chk/run.py`): running the cache and token cells a second time reported "P6 cache reused" and "3 images done earlier, 0 to go".
  - The dry verdict was UNINFORMATIVE, as expected for an untrained tiny model.
- Notebook 14 regenerated unchanged before the mask alignment; it now carries the half-size dry-run masks.
- **After the mask alignment (24 Nov):** `ruff` clean, `pytest` 488 passed, `repo_audit --history` ok; the dry runs of notebooks 14 and 15 passed, with half-size SID-Set and DiffSeg30k masks resized in both.
- **Not run here:** the real model, the real data, and L4 timing.

## PR T — notebook 14: CP5 evidence faithfulness and the P6 explanation pass (code, CPU-tested) — 2026-11-19

The code and notebook for CP5. Nothing has run on real data yet: notebook 14 runs on an L4 (Dhanush, 19 Nov 2026: L4 only, one session).

- **CP5 rule** (spec §9.1; decided by Dhanush on 19 Nov), checked for both maps, Grad-CAM++ and the mask decoder:
  - **EPG:** mean EPG ≥ 1.5 × the mean area fraction of the edit, and a one-sided paired Wilcoxon test with p < 0.01;
  - **randomization:** mean SSIM after the last cumulative step (heads → fusion → trace → LoRA) < 0.5;
  - **deletion:** mean deletion AUC below the random-order AUC.
  - **Result:** Grad-CAM++ passes all three → `PASS` (Grad-CAM++ is primary). Otherwise the decoder is primary → `FALLBACK` (the spec's fix). Neither passes → `FAIL`, stop and ask.
  - The go/no-go uses validation images only: 200 edited (training editors) with seeded salt `cp5_val_v1`, 30 tiles for randomization, and 20 overlays.
- **New `explain/cp5.py`:**
  - `explain_image`: probabilities, gate, decoder map, Grad-CAM++ for the edited class and for the predicted class;
  - `faithfulness_record`: EPG, area fraction, and deletion / insertion against a random order on the best tile;
  - `randomization`: one model copy per batch of tiles, both maps;
  - `map_verdict` / `cp5_verdict`, `summarize`, `overlay_figure`.
- **New `eval/p6data.py`:** P6 images by part:
  - DiffSeg30k masks by the training rule;
  - SID-Set and BR-Gen masks binarized at > 127;
  - Chameleon read from the zip;
  - BR-Gen files checked against notebook 12b's SHA-256 (`check_brgen`).
- **`EviGround.predict_tiled`:** now also returns the mean gate (`None` when a forward has no gate).
- **Notebook 14** (generator `make_nb14.py`; L4):
  - pre-flight at 2.2 CU/h, estimate 3.0 CU;
  - stages the shards and the P6 files;
  - runs CP5 on validation;
  - writes a P6 evidence bundle per image, plus faithfulness (EPG on all edited images, deletion on `P6_deletion`). The pass resumes from `p6_records.jsonl`.
  - Randomization on 50 P6 tiles.
  - Writes `cp5_evidence_faithfulness_seed42.json`, `p6_faithfulness_seed42.csv`, `cp5_overlays_val.png` and `compute_cp5.json`, then releases the runtime.
  - A CI step runs its dry run.

### Checks (sandbox, Python 3.13.18, CPU)
- `tests/test_explain.py`: 17 passed (3 new: the verdict rules, including the 1.25× ratio, too few images for p < 0.01, unchanged maps and deletion no better than random; summaries and the overlay file; the CP5 functions on the tiny model).
- `tests/test_p6data.py`: 3 passed (every part with its mask rule; the BR-Gen hash check and missing files; the manifest rows).
- **A first full run failed twice** in `test_models.py`: the fake forwards in those tests return no `gate`. Fixed by making the gate optional in `predict_tiled`.
- **`EVIGROUND_DRY_RUN=1 pytest --nbmake notebooks/14_cp5_explanations.ipynb`:** passed (fake world, tiny model trained one epoch, fake P6 of 9 images, fake BR-Gen and Chameleon zips).
  - The dry verdict was `FAIL`, as expected for an untrained tiny model.
  - **One-off resume check** (`/tmp/claude-0/-home-user-Paper1/d56e2aef-4c2a-5b25-a13a-a24272263c08/scratchpad/nb14chk/run.py`, not committed): the P6 cell run a second time reported "9 images done earlier, 0 to go".
- **The fake world has no edited validation image in its shards,** so the dry run (only) uses edited training rows, as notebook 08's does. The real run requires edited validation images.
- Dry runs of notebooks 08, 09, 12, 12b and 13: passed.
- `ruff check src tests`: clean. `python -m pytest -p no:warnings`: 476 passed. `python -m eviground.utils.repo_audit --history`: ok.
- **Not run here:** the real model, the real data and L4 timing. The 3.0 CU figure is an estimate.

## Notebook 12b run: frozen P6 subsets (Colab CPU) — 2026-11-18

Run on main at `a843a74`, finished 23:29 UTC; wall 0.182 h, **0.015 CU** at 0.08 CU/h (estimate 0.05). Results are read from Drive:
`p6_subsets_record.json`, `compute_p6_subsets.json` and the new keys of `eval_subsets.json` (P1 and P4 untouched).

| Subset | Images | Per part (DiffSeg30k held-out / SID-Set tampered / BR-Gen / generated / real) | SHA-256 |
|---|---|---|---|
| P6 | 1,500 | 400 / 400 / 400 / 150 / 150 | `c12ba888637b8f6fce0f4ac9f67d180823062f31d39c01ad7736b4a55df17415` |
| P6_mllm | 500 | 134 / 133 / 133 / 50 / 50 | `1aa9bb7e9096e0b8572e341f382addab98fb40c9099715c8b069c0005442976e` |
| P6_deletion | 300 | 100 / 100 / 100 / – / – | `c42ed65cea118494de2f89319dc8b2a1f617f9d47a4d16f643dedf908b267ab3` |

- **Pools:**
  - DiffSeg30k held-out 1,948;
  - SID-Set tampered / real / generated 2,000 each;
  - P1 generated 40,000;
  - GenImage real outside the dev split and P1 30,000;
  - training pool 121,229 rows.
- **The 150 real images are GenImage 50, SID-Set validation real 50 and Chameleon 50.**
  - The manifest has **no unedited DiffSeg30k validation image**: all 3,192 `unused_validation` rows carry editors, so that pool is empty.
  - The approved fallback filled the 50 from SID-Set validation real (`sidset_top_up: 50`).
  - The record still lists these 50 under the frozen key `diffseg_unedited`, but they are SID-Set images.
  - These SID-Set real images are `test_P3b` rows, so they also appear in the P3b evaluation (a different protocol).
- **Training check:** 0 real images skipped as exact or near (pHash ≤ 6) duplicates of training, in every source.
- **Chameleon:** 26,033 images unpacked to the local disk; 12,363 real outside P4; the first 400 in P6 rank order hashed in 116 s.
- **BR-Gen:**
  - the 400 chosen images and their masks were extracted with 7z, fully decoded and size-checked in 517 s, with 0 problems;
  - file-list hash `e58434f264fca68d79db88aa1db24c03e6297a205933f2a8eba96223cc4edf58` (per-file SHA-256 in `P6_brgen_files`).
- **The runtime was released** by the notebook's last cell.

## Notebook 13 run: unified seeds 123 and 2026 (Colab L4) — 2026-11-18

Run on main at `911e680`, 17:05–22:50 UTC; wall 5.768 h. Results are read from Drive: `training_health_unified_ctx_seed{123,2026}.json`,
`compute_unified_seeds.json`, and each run's `summary.json` / `compute.json`.
- **Seed 123:**
  - 20 epochs, best at 18, selection 0.87056;
  - health **PASS**: macro AUC 0.997629, mask F1 0.743497, real-crop area 0.008986;
  - 181.1 min of training.
- **Seed 2026:**
  - early stop at epoch 17, best at 12, selection 0.87596;
  - health **FAIL on A2 only**: real-crop area 0.010192 against the 0.01 bar; macro AUC 0.997456, mask F1 0.754473;
  - 153.8 min of training.
  - Kept, as seed 42 was (Dhanush, 18 Nov).
- **No NaN or inf** in either run (S1); both stayed within the same configuration (index `1085a527…`, CLIP `32bd6428…`).
- **Compute:**
  - the notebook recorded 9.805 CU at 1.7 CU/h;
  - Dhanush's balance fell from about 44.3 to about 31–32 CU (about 12.5–13 CU), so the real L4 rate is about 2.2 CU/h;
  - the CU in earlier rows recorded at 1.7 or 1.94 CU/h are therefore low by roughly 15–30%.
- **The runtime was released** by the notebook's last cell.

## PR Q — CP5 explanation code and the frozen P6 subsets, notebook 12b (CPU) — 2026-11-18

Code and tests only, on CPU with the tiny model and hand-made maps; no real image, no real model and no GPU in the sandbox. The CP5 run itself is notebook 14 (GPU, later, after its own estimate and Dhanush's go-ahead). Design as approved by Dhanush on 18 Nov 2026.

**New `src/eviground/explain/`:**
- **`gradcam.py`:** Grad-CAM++ on the fused 16×16 tokens Z (`gradcam_pp` returns the raw relu map, upsampled to the tile). `tiled_map` stitches the raw tile maps like the mask and then normalizes once per image by the image max (no per-tile normalization). `decoder_map` (the CP5 fallback) and `alpha_map` (ablation 4).
- **`regions.py`:** connected components with `scipy.ndimage.label` (4-connectivity, components under 0.5% dropped); box, area %, mask confidence, attribution mass, frequency anomaly (8×8 block-DCT high-frequency energy, u+v ≥ 8) and noise anomaly (variance of the image minus its 3×3 mean); `top_attribution_regions` (A1–A3); `rle_encode` / `rle_decode`.
- **`evidence.py`:** the §8 M5 record (E regions for an edited verdict, A1–A3 for fully generated, none for real; G1 branch reliance, G2/G3 image anomalies; unique IDs). The region pixel masks go to a side file keyed by region ID; the LLM record carries no mask. `save_bundle` / `load_bundle`: the evidence JSON, the region RLEs, float16 maps at 1/4 resolution, the probabilities and the gate (what CP6 reads).
- **`faithfulness.py`:** EPG and the area fraction; one `remove_region` (blur baseline) shared by deletion/insertion and counterfactual consistency; RISE deletion/insertion AUC with a random-order baseline; `best_tile`; Gaussian SSIM; cascading randomization (heads → fusion → trace → semantic LoRA) on a deep copy.

**P6 (`eval/subsets.py`):** `P6_PARTS` (400 DiffSeg30k held-out, 400 SID-Set tampered, 400 BR-Gen without SDXL, 150 real, 150 generated); `TrainingIndex` (exact SHA-256 / pixel SHA-256 and pHash ≤ 6 against the training pool); `take_clean`; `p6_pools`; `even_over`; `chameleon_candidates`; `p6_subset`, which builds P6, `P6_mllm` (500, by part) and `P6_deletion` (300, edited only) and stops if any part is short.

**Notebook 12b `12b_p6_subsets.ipynb`** (generator `make_nb12b.py`; CPU; estimate 0.05 CU):
- pre-flight; checks that P1 and P4 in `eval_subsets.json` and `brgen_subset.json` are intact;
- unpacks Chameleon again to the local disk and hashes the first 400 real images outside P4 in P6 rank order (the pick equals the one from hashing all of them while 50 pass; tested);
- builds P6, extracts the 400 BR-Gen images and their masks with 7z, opens them, checks image and mask sizes, and records their SHA-256 (`P6_brgen_files`) for notebook 14;
- adds `P6`, `P6_mllm`, `P6_deletion` and `P6_brgen_files` to `eval_subsets.json`, leaving P1 and P4 untouched; an existing P6 is kept only if identical, otherwise it stops;
- writes `p6_subsets_record.json` and `compute_p6_subsets.json`, then releases the runtime.
- **Dependency:** `scipy>=1.11` (preinstalled on Colab). **CI:** a step for the notebook 12b dry run.

### Checks (sandbox, Python 3.13.18, CPU)
- `tests/test_explain.py`: 12 passed (components, RLE round trip, noise anomaly, EPG, `remove_region`, deletion below random order, `best_tile`/SSIM, the evidence record by verdict, the bundle round trip, Grad-CAM++ on the tiny model, a blank tile next to a strong one stays below 0.01 after stitching, randomization changes the map).
- **A bug found by the randomization test:** the first `_randomize` zeroed the LayerNorm weights, so the randomized map was all zero. It now calls each layer's `reset_parameters()`; SSIM after each step is 0.05–0.10 on the tiny model.
- `tests/test_eval_subsets.py`: 11 passed (4 new: the P6 mix, real-source split and SID-Set top-up, nested subsets, deletion edited only, deterministic hash; exact and near duplicates refused; a short part stops; hashing only the Chameleon head gives the same pick). One fixture was wrong at first (its training pHash sat one bit from the test rows'), and the code refused those rows correctly.
- **`EVIGROUND_DRY_RUN=1 pytest --nbmake notebooks/12b_p6_subsets.ipynb`:** passed. Fake world: P6 1,500 (400/400/400/150/150); real 50/50/50 with 20 topped up from SID-Set; `P6_mllm` 134/133/133/50/50; `P6_deletion` 100/100/100; 400 BR-Gen files extracted with 7z, 0 problems.
- Dry runs of notebooks 12 and 13: passed.
- `ruff check src tests`: clean. `python -m pytest -p no:warnings`: 468 passed (470 after the review fixes). `python -m eviground.utils.repo_audit --history`: ok.
- **Not run here:** the real data (the manifest, Chameleon, BR-Gen) and anything on the real models; Grad-CAM++ speed on an L4.
- **Review fixes (SonarCloud and Codex on `08d6cff`):**
  - S3776 (critical): `p6_pools` classifies each row in a helper, `_p6_pool`; the rules are unchanged. S9073: the composite test assertions are split.
  - Codex P1: the Grad-CAM++ denominator used the sum over positions of A·g³. It is now 2g² + (sum over positions of A)·g³, in `channel_weights`, tested against a loop written from the formula.
  - Codex P2: when fewer than 10% of pixels carry attribution, the 90th-percentile cutoff is 0, and the A regions took in the zero background. Only positive pixels are kept now (test: a 100-pixel square gives one 100-pixel region).
  - Codex P2: notebook 12b decodes each BR-Gen image and mask (`load()`), not only the header, before recording its hash.
  - After the fixes: `tests/test_explain.py` 14 passed; full suite below.

## PR P — notebook 13: the unified model, seeds 123 and 2026, in one L4 session — 2026-11-18

**Notebook 12 ran first** (Colab CPU, 0.0977 h, **0.008 CU**). Results from its printout and `eval_subsets_record.json`:
- **`Chameleon.zip`:**
  - 2,683,359,341 bytes; 26,033 members, all images;
  - real 14,863, generated 11,170;
  - unpacked to the local disk, 0 unreadable, 0 unlabelled;
  - copy 60.6 s, unpack 47.6 s, open 135.6 s.
- **P4:** 2,500 real + 2,500 generated (`balanced`). SHA-256 `50167dd2d6df9dc46ade467822f27449c9dcef46bd316810bffb7fe67b5a2cb3`.
- **P1:** 20,000 images, 1,250 per generator and label in all 16 strata (ADM, for example, has 4,800 per label available outside the dev split). SHA-256 `881098bb04db866dc879478551f86c7bc57fcd643cad2bfb06d54c55b93d6dad`.
- The runtime was released by the notebook.

**Notebook 13 `13_unified_seeds.ipynb`** (generator, built from notebook 11's), for Dhanush's item 4: unified seeds 123 and 2026 first, both in one session.
- **Configuration:** the final configuration (`data.context_crop_share = 0.3333`, experiment `eviground_ctx`), CP3's schedule, CP3's A1 record reused (A1 checks the pipeline, not the seed).
- **Pre-flight:** an estimate of 7.5 CU. It requires the A1 record and seed 42's run of the final configuration.
- **Shards:** staged once.
- **Seeds:** one after the other. A seed whose `summary.json` exists is skipped on a rerun; a seed in progress resumes (the trainer checks the seed and the context share).
- **Per seed:**
  - curves;
  - the CP3 checks;
  - a comparison with seed 42 on validation crops (`fixcompare.compare_runs`, each run at its best epoch);
  - the result file `training_health_unified_ctx_seed{seed}.json`.
- **Last cell:** writes `compute_unified_seeds.json` (with each run's `compute.json` CU), then releases the runtime.
- **CI:** a step for the notebook 13 dry run.

### Checks (sandbox, Python 3.13.18, CPU)
- **`EVIGROUND_DRY_RUN=1 pytest --nbmake notebooks/13_unified_seeds.ipynb`:** passed (fake world, tiny model, both seeds trained, both result files written, release dry).
- **One-off rerun check** (`/tmp/claude-0/-home-user-Paper1/d56e2aef-4c2a-5b25-a13a-a24272263c08/scratchpad/nb13chk/run.py`, not committed): cells 5 and 7 run again in the same kernel, and both seeds are reported as "finished earlier, skipped".
- `ruff check src tests`: clean. `ruff format --check src tests`: 93 files already formatted.
- `python -m pytest -p no:warnings`: 452 passed. `python -m eviground.utils.repo_audit --history`: ok.

### Review fixes (PR #47)
- **SonarCloud S1192 (critical):** the `'summary.json'` literal was repeated. It is now the constant `SUMMARY`.
- **SonarCloud S3776 (critical, complexity 21 against 15) and S117 (minor):** `plot_curves(RUN)` is split into `_loss_axis`, `_auc_axis`, `_mask_axis` and `_marks_axis`, with the parameter renamed `run`.
- **Rerun:** the notebook 13 dry run passed.

### Not run here
- The L4 session itself: about 7.5 CU (estimated), only after Dhanush's go-ahead.

## PR O — frozen evaluation subsets: Chameleon (P4) and P1, notebook 12 (CPU) — 2026-11-18

**Why (Dhanush, 18 Nov):**
- **Chameleon was incomplete:** `05_Chameleon` held only 1,412 loose images (1,280 real, 132 fake, from the 13 Nov data probe). The authors' full `Chameleon.zip` (2.68 GB) is now a Drive shortcut in that folder.
- **P4:** a seeded, class-balanced 5,000 subset (2,500 + 2,500, or stratified if a class is short), frozen by SHA-256 before any scoring. Seed 42 only.
- **P1:** 1,250 real + 1,250 generated per generator from the 80% outside the CP4 dev split (decided the same day).

**New code:**
- **`src/eviground/data/chameleon.py`:**
  - `label_of`: `0_real` / `real` and `1_fake` / `fake` path components;
  - `is_image`: skips `__MACOSX` and dot files;
  - `inspect_zip`: size, `testzip` CRC check of every member, images per class. It stops on a missing or unreadable archive, or an image count more than 10% from about 26,000;
  - `unpack`: the whole archive, to the local disk;
  - `unreadable`: PIL `verify` and `load` of every image;
  - `items`.
- **`src/eviground/eval/subsets.py`:**
  - `p1_test_subset`: per generator and label, outside the dev split; stops when a stratum is short;
  - `p4_subset` with `balanced_counts`: half each, else proportional, with largest remainders;
  - both use the seeded SHA-256 rank of `devsplit` and `file_list_sha256`.
- **Notebook 12 `12_eval_subsets.ipynb`** (generator), CPU, estimated 0.1 CU:
  1. pre-flight (zip shortcut, dev split, CP1 manifest);
  2. copies the zip to the local disk (one read through Drive), checks it, unpacks it in full locally and opens every image. It stops and asks on any failure, unreadable image or unlabelled image;
  3. freezes `runs/checkpoints/eval_subsets.json`. An existing file is reused only when both hashes match; otherwise it stops;
  4. writes `eval_subsets_record.json`: counts per class available and frozen, the zip check, timings, compute;
  5. writes the compute record and releases the runtime.
- **CI:** a step for the notebook 12 dry run.

### Checks (sandbox, Python 3.13.18, CPU)
- **5 new tests in `tests/test_eval_subsets.py`:**
  - labels from paths;
  - zip check, unpack and read on a fake archive, including one corrupted image found;
  - stops on a missing archive, a non-zip and a wrong count;
  - P4 balanced (10/10), proportional (49 → 20 + 29) and deterministic under reordering;
  - P1 excludes the dev split, takes `per_label`, has a stable hash, and stops on a short stratum.
- `ruff check src tests`: clean. `python -m pytest -p no:warnings`: 450 passed. `python -m eviground.utils.repo_audit --history`: ok.
- **`EVIGROUND_DRY_RUN=1 pytest --nbmake notebooks/12_eval_subsets.ipynb`:** passed.
  - Fake zip of 40 images (24 real, 16 fake) → P4 10 + 10.
  - Fake manifest (2 generators × 5 per label, 1 per stratum in the dev split) → P1 12 images.
  - Then release (dry).

### Review fixes (PR #46)
- **Codex P2:** on a rerun, the frozen file was reused when its stored hash equalled the new one, without recomputing that hash from the stored uid list.
  - New `subsets.intact()` recomputes the hash and image count.
  - Cell 4 reuses the file only when it is intact and its hash matches; otherwise it stops and asks.
  - A new test covers an altered uid list.
- **SonarCloud S7519 (minor):** `dict.fromkeys` in `balanced_counts`.
- **Codex P2 (second finding):** a whole missing generator/label stratum was not caught, so P1 could have been frozen below 20,000.
  - `p1_test_subset` now requires both labels for every generator in the P1 rows after the dev split is removed.
  - With `generators=8` (the real run), it also checks the generator count.
  - A new test covers a removed stratum and a wrong count.
- **Rerun:** ruff clean; 452 passed; the notebook 12 dry run passed.

### Not run here
- The real `Chameleon.zip` (Drive only) and the real manifest: notebook 12 on a Colab CPU runtime.

## PR M — the CP4 record — 2026-11-18

**Docs only:** `docs/CHECKPOINTS.md` (the CP4 entry and its status row) and `docs/EXPERIMENT_LOG.md` (the G2 ledger row).

- **Every number comes from the result files on Drive:**
  - `cp4_generalization_gate_seed42.json`;
  - `cp4_generalization_gate_seed42_ctx.json`;
  - `localization_diagnosis_seed42{,_ctx}.json`;
  - `cp4_fix_training_health_unified_seed42.json`;
  - `cp4_fix_sampler_check.json` (from notebook 10's printout).
- **The G2 gate run** (notebook 09, `RUN_EXPERIMENT = 'eviground_ctx'`, `P1_ENABLED = False`, `P2_ENABLED = True`,
  commit `ff1b14d`, 0.370 h, 0.72 CU):
  - `p1_source` names the saved CP3 file (`p1_rerun: false`), and G1/RF equal it;
  - G2: edited IoU 0.5101, FAIL;
  - the patch-probe numbers equal the mistaken run's, as expected: the probe is trained once and cached.
- **CP4 compute in all:** 15.84 CU, summed from the seven runs in the CP4 entry's table.

### Checks
- `ruff check src tests`: clean. `python -m pytest -p no:warnings`: 445 passed. `python -m eviground.utils.repo_audit --history`: ok.

## PR N — lean GPU sessions: pre-flight, compute record, runtime release — 2026-11-18

**Why:** compute is the binding constraint, with 45 CU left (Dhanush, 18 Nov). Every GPU notebook now:
1. checks and prints the run before any staging;
2. writes its own compute record;
3. releases the Colab runtime as its last step.

**New `src/eviground/utils/session.py`:**
- **`preflight(what, paths, est_cu, cu_left, expect)`**
  - prints the run's settings, the estimated CU and the balance after it;
  - stops (`PreflightError`) when an input is missing, a setting differs from `expect`, or the estimate exceeds `cu_left`.
- **`finish(folder, t0, cu_per_hour, name, extra)`** writes the session's compute record: wall hours × rate, the commit and the GPU.
- **`release(dry)`** calls `google.colab.runtime.unassign()`. It does nothing outside Colab and in the dry run, and says so.

**Notebooks 06, 08, 09 and 11** (via their generators) get:
- **a cell 2b, pre-flight.** It sets `CU_LEFT = None` (enter the Colab balance to enforce it) and `EST_CU`, both estimated from measured runs:
  - 06: 5.9 unified / 3.0 detection;
  - 08: 1.6;
  - 09: 2.8 with P1, 0.3 P2-only;
  - 11: 5.2.
- **a last cell** that writes the session's compute record, then releases the runtime:
  - `compute_session.json` in the run folder for 06 and 11 (the trainer's `compute.json` still holds GPU training hours);
  - `runs/cp4/compute_*.json` for 08 and 09.
- **`FIGURES_ONLY` instructions** now say to run cells 1, 2 and the last two cells.

### Checks (sandbox, Python 3.13.18, CPU)
- **7 new tests in `tests/test_session.py`:**
  - the printout and the balance after the run;
  - the three refusals;
  - the `compute.json` fields;
  - `release` in the dry run, outside Colab, and with a fake `google.colab` (`unassign` called once).
- `ruff check src tests`: clean. `ruff format --check src tests`: 90 files already formatted.
- `python -m pytest -p no:warnings`: **445 passed**.
- `python -m eviground.utils.repo_audit --history`: ok.
- **`EVIGROUND_DRY_RUN=1 pytest --nbmake`** on notebooks 06, 07, 08, 09, 10 and 11: all passed.
  - In 06, 08, 09 and 11 the release cell asserts that it was reached (`'dry'`).
- **The one-off P2-only dry run of notebook 09** (`P1_ENABLED = False`, a `_ctx` model) was run again with the new cells: passed.

### Review fixes (PR #44)
- **SonarCloud S3358 ×3 (major):** nested conditional expressions in the pre-flight cells of 06 and 09. They are now plain `if` statements.
- **Codex P2:** notebook 09's pre-flight now also requires `runs/checkpoints/cp1/manifest_cp1.csv.gz` and `cp1_data_integrity.json`, which cell 4 reads. A missing CP1 file now stops the run before staging, not after.
  - Checked by running the cell's code outside the dry run, with both files absent: refused, naming both.
- **Rerun:** ruff clean; 445 passed; the dry runs of 06, 08, 09 and 11 passed; the P2-only dry run of 09 passed.
- **SonarCloud S1192 (critical), from the fix above:** notebook 09 now repeated `'manifest_cp1.csv.gz'` 3 times. It is now the constant `CP1_MANIFEST`, set in cell 2. Rerun: the dry runs of 08 and 09 and the P2-only dry run passed; 445 passed.

### Not run here
- `runtime.unassign()` on a real Colab runtime. It is checked only against a fake module.

## CP4 PR L — a P2-only gate run, and a guard after a run on the wrong model — 2026-11-18

**What happened.** Notebook 09 ran on 18 Nov with `P2_ENABLED = True`, but `RUN_EXPERIMENT` was left at `None` (commit `33707a3`, L4, 2.232 h, 4.33 CU).

- **It scored P2 on the CP3 unified model.** Dhanush had chosen the fixed model for G2 on 17 Nov, from validation data only, before any P2 number existed.
- **Evidence:**
  - the unified model's P1 raw mean is 0.8809895833, identical to the CP3 run;
  - the file was written without the `_ctx` suffix, so it replaced the 17 Nov `cp4_generalization_gate_seed42.json`. Its G1 and RF values are identical.
- **These numbers are recorded as a mistaken run, not as the gate.** G2 is still gated once, on the fixed model (Dhanush, 18 Nov).

**CP3 unified model on P2 dev** (486 images; whole images, 0.5 threshold):

| | model | patch probe |
|---|---|---|
| edited IoU (G2 metric) | **0.4904** (bar 0.80) | 0.1392 |
| two-class mIoU | 0.5362 | 0.3761 |
| over-marking, share of pixels | 0.1948 | 0.0331 |
| misses, share of edited pixels | 0.2648 | 0.8489 |
| pixel AUC | 0.7943 | 0.6530 |
| mean boundary F1 | 0.2306 | 0.0624 |
| edited images called edited | 0.9794 | 0.9671 |
| held-out-editor pixels only: edited IoU | 0.4162 | 0.1355 |
| real base (257 images): edited IoU | 0.7518 | 0.1574 |
| real base, held-out-editor pixels: edited IoU | 0.6779 | 0.1287 |

**Changes:**

- **Notebook 09 (via its generator), new setting `P1_ENABLED` (default `True`).** With `False`:
  - P1 is not staged or scored;
  - only the unified model and its probe are loaded;
  - the P1 table of the detection model and its probe comes from the saved CP3 gate file;
  - G1 and RF are recomputed from those rows, so they are identical;
  - the report records `p1_source` (file, its `utc`, its commit, `p1_rerun: false`);
  - the unified P1 row and the false-"edited" rate are left out. The saved ones belong to the CP3 unified model.
- **Guard `cp4.check_run_settings`:** a real run with `P2_ENABLED = True` stops unless `RUN_EXPERIMENT` is exactly `'eviground_ctx'` (`cp4.FIXED_EXPERIMENT`). Review fix, Codex P2: the first version accepted any non-empty value, so `'eviground'` (the CP3 run) would have passed.
- **`cp4.p1_from_report`:** returns the saved P1 table, the probes and the false-edited rates. It raises if a detection or detection-probe version is missing.

### Checks (sandbox, Python 3.13.18, CPU)
- **3 new tests in `tests/test_cp4_eval.py`:**
  - a reused P1 table gives the same G1 and RF as the saved checks;
  - a missing harmonized row raises;
  - the guard refuses P2 on the CP3 model in a real run, and allows it with the fixed model or in a dry run.
- **One-off dry run of notebook 09** (fake world, tiny models, script
  `/tmp/claude-0/-home-user-Paper1/d56e2aef-4c2a-5b25-a13a-a24272263c08/scratchpad/p1off/run.py`, not committed):
  1. a full pass with P2 on;
  2. then a P2-only pass with `P1_ENABLED = False` on a `_ctx` copy of the model, writing `cp4_generalization_gate_seed42_ctx.json`.
  - Asserted: `p1_source` points to the first file; G1 and RF are equal; only the detection rows are kept; P2 is scored; there are no P1 statistics. Passed.
- `ruff check src tests`: clean. `ruff format --check src tests`: 88 files already formatted.
- `python -m pytest -p no:warnings`: 438 passed (the guard test now also rejects `'eviground'`).
- `python -m eviground.utils.repo_audit --history`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 08 and 09: 2 passed. Notebook 08 is unchanged.

## CP4 PR K — notebook 09 restored after a Colab save; the CP4 runs recorded — 2026-11-17

**Why:** on main, `ff36b71` "Created using Colab" (17:55 UTC) saved notebook 09 with its outputs.
That copy was opened before PR #41, so it removed PR #41's `RUN_EXPERIMENT` / `RUN_TAG` cells. Notebook 09
is now generated again from its generator script, with no outputs. Its cell sources are identical to
`d41bba6`, the version PR #41 merged. Notebook 11 was not touched by the save. A second Colab save, `722b31d` (22:02 UTC), did the
same to notebook 08: it added outputs and the cell-2 edit `RUN_EXPERIMENT = 'eviground_ctx'`. Notebook 08
is generated again too, so both notebooks equal `d41bba6` (`RUN_EXPERIMENT = None` by default). Please do not use
"Save a copy in GitHub" in Colab: the results go to Drive.

### Real runs (Colab; numbers from the result files on Drive; validation data and the P1 development split only)
- **Notebook 10, sampler shortcut check** (CPU, commit `616bec5`, 294 s): epochs 0–2, 72,000 draws per sampler.
  - **Metadata classifier, real vs not real:** 0.5122 (CP3) → 0.5120 (fix); 3-class 0.3443 → 0.3434. CP1 run 5 for reference: 0.5071 / 0.3469.
  - **Quality-75 share (`q75_any`):** real 0.3727 → 0.3727; generated 0.3700 → 0.3716; edited 0.3679 → 0.3659.
  - **Stored image size, real vs not real** (a diagnostic, not a criterion): 0.7832 → 0.7833.
  - **Classes:** edited 24,000 → 22,802; generated 24,000 → 25,198.
  - **Context draws:** 2,608 stay edited; 1,198 are edit-free and relabelled generated.
  - **Generated-class sources:** GenImage 0.6666 → 0.6349, SID-Set 0.3334 → 0.3175, DiffSeg30k 0 → 0.0475.
  - **Verdict:** `material changes: none`.
- **Notebook 09, CP4 gate on the CP3 models, P2 off** (L4, commit `616bec5`, 1.405 h, 2.73 CU). **G1 FAIL; RF PASS.**
  - **Mean accuracy over 8 generators** (detection model / detection probe / unified model / unified probe):
    - raw: 0.7846 / 0.8136 / 0.8810 / 0.8953;
    - harmonized: 0.7771 / 0.8015 / 0.8642 / 0.8777.
  - **Mean AP, raw:** 0.9479 / 0.9194 / 0.9692 / 0.9563.
  - **Detection model, raw:** real accuracy 0.994–0.998 on every generator. Generated accuracy:
    - ADM 0.122, GLIDE 0.248, VQDM 0.354, BigGAN 0.423, Midjourney 0.473;
    - Wukong 0.968, SD v1.4 0.999, SD v1.5 0.998.
  - **RF:** only SD v1.5 (0.9969) and Wukong (0.9813) reach 0.98.
  - **Unified model, real P1 images called edited:** 3.85% overall.
    - By tile count: 1: 0.68%; 2–4: 3.05%; 5–9: 9.07%; 10–16: 15.56%; 17+: 21.64%.
  - **Probes:** class token L2 0.001 (validation AUC: detection 0.9965, unified 0.9784); patch probe validation mask F1 0.2471.
  - **Dhanush's decision:** the one fix stays with the unified model. G1 is recorded as failed, and the detection claim is narrowed.
- **Notebook 11, retrain of the unified model with context crops** (L4, commit `ff36b71`; training 2.0126 GPU h, 3.421 CU at 1.7 CU/h; session 3.056 h, 5.2 CU).
  - **Run:** best epoch 15 of 20, stopped early.
  - **Health checks:** S1, S2a (macro AUC 0.997864), S2b, A1 (step 25 / 50), A3 and A4 (mask F1 0.758295) passed.
  - **A2 FAILED:** real-crop marked area 0.010302 against a bar of ≤ 0.01; any mark 0.10532.
  - **Against CP3's best (validation crops):**
    - pooled edited IoU 0.67661 → 0.668879;
    - generated crops with any mark: GenImage 0.0153 → 0.0273, SID-Set 0.0283 → 0.0638;
    - real crops with any mark: 0.0815 → 0.1053.
  - **Dhanush's decision:** run notebook 08 anyway; the A2 bar is unchanged.
- **Notebook 08 on the fixed model** (L4, commit `ff36b71`, 0.652 h, 1.26 CU), against CP3's diagnosis (c8ed936, 0.827 h, 1.6 CU):

| whole image, 1,177 edited images | CP3 | fix |
|---|---|---|
| edited IoU (DiffSeg30k mIoU) | 0.3946 | 0.4335 |
| over-marking, share of all pixels | 0.2886 | 0.2148 |
| misses, share of edited pixels | 0.1908 | 0.2276 |
| AI base: IoU / over-marking / misses | 0.3303 / 0.3589 / 0.1945 | 0.3689 / 0.2628 / 0.2425 |
| real base: IoU / over-marking / misses | 0.7209 / 0.0486 / 0.1821 | 0.7082 / 0.0507 / 0.1923 |
| real images called edited (5,545) | 0.0893 | 0.1053 |

  - **Real images called edited, by source** (fix): SID-Set 0.283, DiffSeg30k 0.190, COCO 0.079, GenImage 0.049.
  - **Interior tiles** (model; 1,065 tiles that are ≥ 90% edited, holding 30.3% of the edited pixels):
    - 10.7% are called fully generated; mean P(generated) is 0.147;
    - 33.4% of their edited pixels are missed, against 18.1% elsewhere;
    - in the 40–100% bin: 35.6% against 17.1%.
  - **Threshold sweep:** best 0.4458 at 0.70. The gate stays at 0.5.
  - **Patch probe:** edited IoU 0.1527.
  - **Dhanush's decision:** G2 is gated once, on the fixed model.

### Checks (sandbox, Python 3.13.18, CPU)
- `ruff check src tests`: clean. `ruff format --check src tests`: 88 files already formatted.
- `python -m pytest -p no:warnings`: 435 passed.
- `python -m eviground.utils.repo_audit --history`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 08 and 09: 2 passed.
- `git diff d41bba6 -- notebooks/`: empty, so notebooks 08 and 09 are back to the version PR #41 merged.

## CP4 PR J — the retrain notebook and the evaluation of the fixed model — 2026-11-17

Prepared while PR I waits. **The L4 retrain runs only after Dhanush's go-ahead,** and after notebook 10 found no material change.

- **New notebook 11 `11_cp4_fix_unified.ipynb` (L4),** built from notebook 06's generator:
  - trains unified seed 42 with `data.context_crop_share = 0.3333` into `runs/eviground_ctx_unified_seed42/`; CP3's model is not touched, and CP3's A1 record is reused;
  - runs the CP3 checks on the run;
  - writes `cp4_fix_training_health_unified_seed42.json`;
  - **compares with CP3's `best.pt` on validation crops** (`fixcompare.compare_runs`, each run at its best epoch): macro AUC, pooled edited IoU, mask F1, SID-Set and GenImage generated crops called edited or with any mark, and real crops with any mark.
- **Notebooks 08 and 09:** `RUN_EXPERIMENT = 'eviground_ctx'` selects the fixed unified model (detection stays CP3's), and every result file then gets the suffix `_ctx`, so the CP3 results are kept.
  - Notebook 08 with the fixed model also compares its whole-image numbers with the CP3 diagnosis (`fixcompare.compare_diagnoses`): edited IoU, over-marking and misses, overall, on AI bases and on real bases.
- **Interior tiles** (Dhanush's prompt; measured on the fixed model only):
  - the tiled evaluator keeps each tile's class probabilities and box;
  - `locdiag.interior_record` takes the tiles at least 90% edited, counts how often the tile's class head calls them fully generated and their mean P(generated), and splits the missed edited pixels into those inside such tiles and the rest;
  - `interior_summary` pools them, overall and by edit-size bin, for the model and the probe.

### Results (sandbox: Python 3.13.18, CPU)
- `ruff check src tests`: clean. `ruff format --check src tests`: 88 files already formatted.
- `python -m pytest -p no:warnings`: **435 passed**, 4 of them new, in `tests/test_fix_eval.py`:
  - `interior_record` on a hand-made map (1 interior tile called generated; 16 of 32 interior pixels missed; 0 of 16 others);
  - pooling;
  - `compare_runs` at each run's best epoch;
  - `compare_diagnoses` by base.
- `python -m eviground.utils.repo_audit --history`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 06, 07, 08, 09, 10 and 11: all passed. The 08 dry run asserts the interior block for both heads.

### Review fix (PR #41)
- SonarCloud S1192 (critical; the quality gate passed): notebook 11 repeated the literal `'metrics.csv'` 3 times. It is now a constant, `METRICS`, set through the generator.
- Rerun: ruff clean; 435 passed; audit ok; the notebook 11 dry run passed.

### Not run here
- Notebook 11 (L4, ≈ 4.5–5.5 CU estimated): after Dhanush's go-ahead.
- Then notebook 08 and notebook 09 with `RUN_EXPERIMENT = 'eviground_ctx'`.

## CP4 PR I — the one CP4 fix: context crops on AI-generated bases, and its shortcut check — 2026-11-17

**Why:** the localization diagnosis (notebook 08 on validation data of the training editors, CP3 unified seed 42) found:
- whole-image edited IoU 0.395 (crops: 0.677);
- **over-marking** on 28.9% of all pixels; misses on 19.1% of edited pixels;
- by base: AI-generated bases IoU **0.330** with 35.9% of pixels over-marked, real-photo bases **0.721** with 4.9%.

Every edited training crop held part of the edit (`crops.edited_crop`), so the model never saw an AI-generated base far from an edit.

**Dhanush's decision (17 Nov 2026):**
- For edited images with an AI-generated base, **1/3 of the training draws take a crop anywhere** in the image.
- A draw is kept only if its edited share is **exactly 0** (labelled `generated`, with an all-zero mask) or **1–90%** (`edited`, with the true mask). A share in (0, 1%) or above 90% is redrawn, up to 10 tries, and the CP3 rule is the fallback.
- Every other edited crop keeps the 1–90% rule. Real-base edits are unchanged.
- The interior-tile hypothesis (crops inside an edit) is not part of the fix: notebook 08 found misses of 19.1%, and 21.1% in the 40–100% bin.
- The gate stays at threshold 0.5.

Code:
- **`crops.context_crop`:** a uniform window, accepted at share 0 or within (1%, 90%).
- **`datasets.ForensicDataset(context_share=…)`:**
  - **Only AI-base edited rows** take context crops; the generator draws nothing extra when the share is 0, so CP3's plans are identical.
  - A crop spec carries the tag `context` or `context_generated`. `__getitem__` relabels `context_generated` as `generated`, with `has_mask` False and a zero mask.
  - **The loader re-checks the edit mask** and raises `ContextCropError` if a crop labelled generated holds any edited pixel.
  - `context_counts()` counts both kinds.
- **`configs/base.yaml`:** `data.context_crop_share: 0.0`, so CP3 is unchanged. The trainer passes the share through and logs the counts per epoch.
- **New `data/sampler_check.py`** reruns the CP1 shortcut checks on the trainer's own draws:
  - the metadata lookup table on CP1's criterion features (format, JPEG quality, crop size), real vs not real (≤ 0.60) and 3-class;
  - the stored image size, as a diagnostic;
  - the quality-75 share per class and per class/source;
  - the source mix per class.
  - `compare` flags a material change: real vs not real above 0.60; a balanced-accuracy change above 0.02; a quality-75 or class/source share change above 0.03.
- **New notebook 10 `10_cp4_fix_sampler_check.ipynb`** (CPU, before any GPU time):
  - builds epochs 0–2 of the CP3 sampler and of the fixed one (72,000 draws each);
  - runs and compares the checks, showing CP1 run 5's numbers for reference;
  - writes `cp4_fix_sampler_check.json`;
  - **stops** on a material change.

### Results (sandbox: Python 3.13.18, CPU)
- `ruff check src tests`: clean. `ruff format --check src tests`: 86 files already formatted.
- `python -m pytest -p no:warnings`: **429 passed**, 7 of them new, in `tests/test_data_pipeline.py`:
  - `context_crop` keeps edit-free windows and 1–90% windows, and refuses fully edited ones;
  - share 0 gives the CP3 plan, unchanged;
  - context crops only on AI-base edits, edit-free ones labelled generated with a zero mask, seeded;
  - the share is near the one requested;
  - a crop wrongly tagged edit-free is refused (`ContextCropError`);
  - per-class counts: edited loses exactly the edit-free draws and generated gains them;
  - the sampler check and its comparison (DiffSeg30k appears in the generated class only with the fix).
- `python -m eviground.utils.repo_audit --history`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 06, 08, 09 and 10: all passed. In the fake world, notebook 10 found no change between the samplers apart from the context crops. Its stop fires on the fake world's own metadata score (0.84), as intended for real data above 0.60.

### Review fixes (second push)
- **SonarCloud, 2 critical (S3776):** `sampler_check.compare` was split into `_q75_changes` and `_material`, `_diffs` into `_number` and `_mapping` (third push), and the trainer reads the share through `_context_share`. The other 6 findings were minor: one `endswith` with a tuple, and 5 composite test assertions split.
- **Codex P2, resume:** a run resumed with a different `data.context_crop_share` would rebuild a different epoch plan and skip the wrong draws. `Trainer._check_run_settings` now compares profile, seed and the share with the checkpoint's config (a CP3 checkpoint without the setting counts as 0) and stops with `CheckpointMismatch`. New test.
- **Codex P2, quality 75 by source:** the comparison also covers `per_class_source`, for pools present on both sides. New test: the sources move while the class total stays the same, and the change is flagged.
- **Materiality of the source mix:** the fix moves DiffSeg30k into the generated class by design, which also dilutes the other generated sources.
  - Materiality is now judged on the mix without the edit-free context crops (`source_mix_without_context_generated`).
  - The designed change is reported apart (`source_share_change_designed`).
- After the fixes: **431 passed**; ruff clean; the audit ok; the notebook 06 and 10 dry runs passed.

### Not run here
- Notebook 10 on the real shards: a CPU runtime, a shard copy, then 2 × 72,000 draws.
- The retrain (notebook 11, PR J): after Dhanush's go-ahead.

## CP4 — the BR-Gen subset is frozen (notebook 07 on Colab, CPU) — 2026-11-17

Run on main at `c8ed936`, 09:59–10:00 UTC, 0.003 CU. Results are read from Drive: `cp4_prep.json`, `brgen_subset.json` and `brgen_sample_check.json` in `runs/checkpoints/`.

- **Development split:** reused and verified, `1e0792a8…` (P1 20,000 of 100,000; P2 486 of 2,434).
- **Archive:** 13 volumes kept, 0 downloaded. The listing found 150,000 image–mask pairs, 5,000 in each of the 30 method × region × source groups, with 0 unpaired and 0 ambiguous.
- **Subset `bebb86c5c9d20ba8ccb603307011e9e07eb0f52a2fe85b894a90c3ce2eebf0bb`:**
  - 6,000 forged images: 1,200 source images × 5 methods, 200 per region × source group;
  - every source image has all 5 methods, and its 1,200 masks are shared by the methods;
  - distinct source ids: COCO 391, ImageNet 396, Places 389.
- **Training overlap, by id:** ImageNet **168** of 5,000 BR-Gen source images are among the GenImage training reals. All 168 are excluded, and each ImageNet group still got 200. COCO and Places: 0.
  - BR-Gen's own lists name its images the way our data does (`000000120836.jpg`, `n01797886_20962.JPEG`, `h-hangar-outdoor-00002800.jpg`). The ImageNet list also gives 168 matches.
  - Training rows carrying a COCO or ImageNet id: COCO 4,837 of 4,837; GenImage 39,912 of 79,842 (the real half); SID-Set 50 of 19,868; DiffSeg30k 0 of 16,682. DiffSeg30k (COCO-based) therefore cannot be checked by id, so P3 is reported per source and on ImageNet + Places alone.
- **Sample check: pass.**
  - 20 images extracted in 33.3 s, 375–949 px wide, 4–12 tiles each.
  - Every mask has the image's size and the values {0, 255}. Coverage is 1.0, and stitching returns the mask exactly.
  - The edited share ranges from 4.9% to 99.85%, with a median of 46.6%. Background edits can cover almost the whole image, so P3 is also reported per region.

On 10:06 UTC a Colab save committed this notebook with its outputs to main (`e281e79`); its cell sources were unchanged. PR H's merge keeps the generated notebook without outputs, as for every notebook here. The numbers above are the record.

The same happened to notebook 08 at 10:59 UTC (`cd6d6b0`: 25 outputs and Colab metadata, cell sources unchanged), and it was resolved the same way. Its results are in `localization_diagnosis_seed42.json` on Drive. The one warning in its outputs (a read-only NumPy array in `tiled.py`) is fixed: the tile is copied.

## CP4 PR H — seaborn figures, drawn from the saved result files — 2026-11-17

Dhanush asked for seaborn in the notebooks' plots, for a clearer view.

New `src/eviground/viz.py`:
- **Drawn only from saved files.** Figures come from what a notebook already wrote to Drive (its result JSON and per-image CSV), never from objects in memory. A figure can therefore be redrawn or restyled on a CPU runtime without running a model again.
- **Theme:** seaborn `whitegrid` with the colour-blind palette. Legends sit below the axes, and every figure is saved as PNG (150 dpi) and PDF.
- **Tidy rows:** `curve_rows`, `sweep_rows`, `per_image_rows` (a multi-turn image gives one row per editor) and `p1_rows` need only the standard library.
- **Notebook 08 figures** (`diagnosis_figures`):
  - the CP3 training curves (mask metrics, with the G2 bar; marks on real crops, symlog);
  - the validation threshold sweep (pixel metrics; image calls; dotted line at 0.5);
  - per-image IoU by edit size, beside the 16 × 16 and 64 × 64 resolution ceilings, with n per bin;
  - per-image IoU by editor and by base type, EviGround against the CLIP patch probe.
- **Notebook 09 figure** (`p1_figure`): P1 accuracy per generator, raw and harmonized side by side, all four heads, with the 0.721 bar.

Notebooks (via their generators):
- **Notebook 08:** the two matplotlib blocks in cell 6 are removed. A new cell 8 draws the figures from `localization_diagnosis_seed42.json` and `diagnosis_edited_seed42.csv` into `runs/cp4/figures/`. To redraw: cells 1, 2 and 8 on a CPU runtime.
- **Notebook 09:** a new cell 9 draws the P1 figure from `cp4_generalization_gate_seed42.json`.
- **Notebook 07:** the sample check copies the decoded image (`np.array`), which silences PyTorch's "array is not writable" warning. The frozen BR-Gen subset is unaffected.

Dependencies: `seaborn>=0.13` in `train` (already preinstalled on Colab) and in `dev` (CI draws the figures in the tests and in the notebook dry runs).

Carried over: the split composite assertion in `tests/test_shared_trunk.py` (SonarCloud S9073 on PR #37).

### Results (sandbox: Python 3.13.18, CPU, seaborn 0.13.2, matplotlib 3.11.2, pandas 3.0.5)
- `ruff check src tests`: clean. `ruff format --check src tests`: 85 files already formatted.
- `python -m pytest -p no:warnings`: **422 passed**, 5 of them new, in `tests/test_viz.py`:
  - curve rows skip missing epochs;
  - sweep rows name the heads and keep boundary F1 only where it was measured;
  - per-image rows explode editors and skip missing values;
  - P1 rows;
  - all five figures are drawn from a saved and re-read JSON, as PNG + PDF.
- `python -m eviground.utils.repo_audit --history`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 07, 08 and 09: all passed. 08 wrote 4 figures and 09 wrote 1, each as PNG + PDF.
- I checked the figures by eye on synthetic data: no legend covers data, epochs are whole numbers, and the real-crop panel has no negative ticks.

### Review fixes (second push)
- **SonarCloud S3776, critical, ×3:** `sweep_rows`, `per_image_rows` and `diagnosis_figures` had cognitive complexity 16–17 (limit 15). They are split into one helper per row kind (`_sweep_point`, `_image_rows`) and one per figure (`_curves_figure`, `_sweep_figure`, `_size_figure`, `_editor_figure`). The output is unchanged: the 5 figure tests pass.
- **Codex P2:** the "redraw on a CPU runtime" instruction failed, because cell 2 required a GPU.
  - Cell 2 of notebooks 08 and 09 now has `FIGURES_ONLY = False`. Set to True, it skips the GPU check, and cell 3 stops at once, so no model runs.
  - Checked without a GPU: cell 2 with `FIGURES_ONLY = True`, then the figures cell, on the saved files of the 08 dry run copied to a stand-in Drive. All 4 figures (PNG + PDF) were drawn, and cell 3 stopped with its message.
- Full checks after both fixes: 422 passed; 08 and 09 dry runs passed; ruff clean; audit ok.

### Not run here
- The figures on real results: they come with notebook 08's run, and with notebook 09's.

## CP4 fix — the CLIP probe training kept every batch's tokens on the GPU — 2026-11-17

**What went wrong:** notebook 08, cell 4, stopped with `CUDA out of memory`: 21.48 GiB was allocated on the 22 GiB L4 before the trained model was even moved to it. No probe was saved (`runs/cp4/probes/` is empty).

**Cause:**
- `SemanticBranch.joint_tokens` returns the class token as `post[:, 0]`, a view of the whole `(B, 257, D)` token tensor.
- Under bf16 autocast, LayerNorm outputs fp32, so `cls.float()` in `clip_probe._features` returned that same view.
- `train_probes` keeps every batch's class token in `xs`. Each one therefore held all the batch's tokens: about 67 MB per batch of 64 with the real CLIP (D = 1,024) instead of 0.26 MB.
- 3 epochs × 24,000 crops is 1,125 batches, about 76 GB in all. The L4 fills after about 320 batches.

**Fix:** `_features` copies the class token out (`cls.float().clone()`). `train_probes` then keeps about 0.3 GB of class tokens in all. `collect_cls` and notebook 09 use the same function.

### Results (sandbox: Python 3.13.18, CPU)
- New test `test_probe_features_do_not_keep_the_whole_token_tensor` in `tests/test_shared_trunk.py`. On the tiny CLIP it failed before the fix (a 1,024-byte class token held 263,168 bytes of storage) and passes after it.
- `ruff check src tests`: clean. `python -m pytest -p no:warnings`: **417 passed**. `repo_audit --history`: ok. `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 08 and 09: passed.

### Not run here
- The L4 run: restart the Colab session (to free the 21.5 GB), then run notebook 08 from the top.

## CP4 PR G — the paired BR-Gen subset, without the training overlap — 2026-11-17

Notebook 07, rerun after PR F, listed BR-Gen correctly: **150,000 pairs**, 5,000 in each of the 30 method × region × source groups, 0 images without a mask, 0 masks without an image, 0 ambiguous (18.8 s, 0.001 CU, commit `0025262`). The dev split was reused unchanged (`1e0792a8…`).

Dhanush's decisions (17 Nov 2026):
- **Paired subset, 200 per group:** in each of the 6 region × source groups, 200 source images, each with all 5 methods' forged files. That is 1,200 source images and 6,000 forged images; the methods are compared on the same images.
- **P3 reports pixel metrics only:** BR-Gen ships no real images, so there is no image-level accuracy or AUC.
- **Training overlap checked and left out:** a source image whose id appears in the CP1 `train_pool` is not chosen.
- **Kept COCO, reported by source:** DiffSeg30k's real bases are COCO photos (its paper, Sec. 3.1), but its file names are sequential numbers (e.g. `diffseg30k/train_copy/00034156.image.png`), so a COCO overlap with them cannot be checked by id. P3 is therefore reported per source, and also on ImageNet + Places alone.

Code (`data/brgen.py`):
- `source_id` reads the source image's id from a forged or mask path (`000000232161_background.png` → `000000232161`).
- `training_ids` collects ids from the manifest rows with role `train_pool`: each uid's file stem, plus every COCO id (12 digits) or ImageNet training id (`n########_#`) in the uid. `coverage` counts, per source, the rows whose uid carries such an id, so a source that cannot be checked by id shows 0.
- `overlap` counts BR-Gen source images per source whose id is in training.
- `paired_subset` ranks the source images of each region/source group by a hash of (seed, salt, group, id). It skips images that miss a method or are in `exclude`, takes the first `per_group`, and returns all methods' files of those images, their masks and the SHA-256 of the sorted list.
- `released_paths(..., ids=...)` lets tests and the dry run choose source-image ids.

Notebook 07:
- Cell 2: `FREEZE_BRGEN = True`, `SAMPLE_CHECK = True`, `PER_GROUP = 200`, plus `P3_METRICS` and `P3_REPORTING`, which are stored in the subset file.
- Cell 7 freezes the paired subset once, into `brgen_subset.json`. It extracts the three source-image lists (text only) and records their entry count, 3 examples and how many match training ids. It records the id coverage per training source and the overlap per BR-Gen source. It stops if a group falls short of 200.
- The dry-run archive holds one COCO and one ImageNet id that the fake training pool also holds. The dry run asserts that both are found and left out.

### Results (sandbox: Python 3.13.18, CPU)
- `ruff check src tests`: clean; `ruff format --check src tests`: 83 files already formatted.
- `python -m pytest -p no:warnings`: **416 passed**, 3 of them new, in `tests/test_cp4_prep.py`:
  - every chosen source image has all 5 methods, the subset is seeded and independent of input order, and the masks follow;
  - an image missing a method is skipped;
  - overlap by COCO and ImageNet id is found and excluded, a `test_P7` COCO image does not count as training, and a source whose names carry no id shows 0 coverage.
- `python -m eviground.utils.repo_audit --history`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 07, 08 and 09: all passed. In 07, the overlap was found as 1 COCO and 1 ImageNet image, and each COCO and ImageNet group excluded 1; the sample check passed.

### Not run here
- The real freeze: notebook 07 must be rerun on a CPU runtime. It extracts 3 text lists and about 20 sample images, a few minutes and under 0.05 CU.
- How many training rows of each real source carry ids, and how many BR-Gen source images overlap: known only after that run.

## CP4 PR F — BR-Gen's released layout is parsed and paired — 2026-11-17

Notebook 07 listed the complete archive: 13 volumes, 180,003 files, 68,555,453,840 bytes, read in 21.5 s for 0.015 CU. It paired **0** images with masks, because the code expected the README layout (`Au/`, `Tp/`, `Gt/`, `<stem>_mask.png`). The released archive, read from `brgen_listing.json` and `brgen_members.txt.gz` (file names only), is laid out like this:

- **Forged images:** `BR-Gen/Forged/<Method>/<Region>/<Source>/<stem>_<region>.png`. There are 5 methods (BrushNet, LaMa, MAT, PowerPaint, SDXL), 2 regions (Background, Stuff) and 3 sources (COCO, ImageNet, Places). Each of the 30 combinations holds 5,000 images, so 150,000 in all.
- **Masks:** `BR-Gen/Mask/<Region>/<Source>/<stem>_<region>.png`, 30,000 in all. Each mask is shared by the five methods' images of that file name. Every forged image has its mask.
- **Real images:** `BR-Gen/RealImage/<Source>/<Source>_image_list.txt` holds lists only. The archive contains no real images.

Code (`data/brgen.py`):
- `parse_member` reads the method, region, source and name from a path in the released layout.
- `kind`, `method_of`, `stratum_key` (method/region/source) and `_pair_key` (region/source/name) use those fields. The README layout is still recognised as a fallback.
- `pair_masks` now pairs every image that shares a mask. A key counts as ambiguous only when it has more than one mask.
- `summarize` adds `layout`, `strata`, `mask_strata`, `source_images` and `real_lists`.
- `released_paths` and `fake_listing(layout="released")` build the released layout for tests and dry runs.

Notebook 07:
- The dry-run archive uses the released layout.
- On a released-layout archive, the listing asserts that the number of pairs equals the number of forged images.
- The subset cell no longer needs `STRATUM_DEPTH` for this layout.
- The sample check records a mask/image size mismatch instead of stopping.

### Results (sandbox: Python 3.13.18, CPU)
- `ruff check src tests`: clean.
- `python -m pytest -p no:warnings`: **413 passed**, one of them new, in `tests/test_cp4_prep.py`. It checks parsing, pairing (60 of 60), the 30 strata, per-source counts, the real-image lists and a 1-per-stratum subset. All earlier README-layout tests still pass.
- `python -m eviground.utils.repo_audit --history`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake notebooks/07_cp4_prep.ipynb`: passed, with the pairs = forged-images assertion.

### Not run here
- The real listing: notebook 07 must be rerun. It is expected to find 150,000 pairs.

## CP4 PR E — notebook 07 completes the BR-Gen split archive before listing it — 2026-11-17

**What went wrong:** notebook 07 stopped at the BR-Gen listing because the last volume, `BR-Gen_split.zip`, was missing.
- Drive's `04_BR-Gen` held only `BR-Gen_split.z01`–`z08`.
- The Hugging Face repo `clpbc/BR-Gen` (public) publishes `z01`–`z12` at 5,368,709,120 bytes each, plus `BR-Gen_split.zip` at 4,081,350,779 bytes. That `.zip` volume holds the archive's central directory.
- So about 25.5 GB was missing.
- The development split had already been frozen in cell 4: `cp4_dev_split.json` was on Drive at 06:31 UTC.

**Decision (Dhanush, 17 Nov):** fetch only the missing volumes.

Code:
- `download.make_context`: the download context from `ensure_data`, moved into its own function (Drive-quota check, upload-cache wait, network sources created only when needed). `ensure_data` behaves as before.
- `brgen.complete_split(ctx, folder)`:
  - **Which volumes:** takes the published list from the repo and keeps the `BR-Gen_split.*` files.
  - **Kept volumes:** a volume already on Drive at exactly the published size is kept. Its size is checked, but it is not re-hashed (too slow through the Drive mount); the report marks it `size_only`.
  - **Downloaded volumes:** a missing volume, or one of the wrong size, is downloaded after the Drive-quota and upload-cache checks. Its size and SHA-256 are then checked against Hugging Face, and a stamp file is written.
    - A hash mismatch removes the file and raises an error.
    - A wrong-size local copy is replaced, and the report lists it under `replaced`.
  - **Extra files:** files with the same prefix that the repo does not publish are reported and never removed.
- **Notebook 07:**
  - A new cell 5 completes the archive before the listing.
  - The listing cell (now 6) asserts that every published volume is present.
  - In the dry run, the fake BR-Gen zip is served through `FakeSources`, so CI exercises the download path.

### Results (sandbox: Python 3.13.18, CPU)
- `ruff check src tests`: clean.
- `python -m pytest -p no:warnings`: **412 passed** (407 before, plus 5 new in `tests/test_cp4_prep.py`).
- `python -m eviground.utils.repo_audit --history`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake`: notebook 07 passed; notebooks 00c, 08 and 09 also passed.

### What the new tests cover
- **Missing volumes:** only those are downloaded. A truncated copy is replaced, an unpublished file is reported and kept, and a second run downloads nothing.
- **Hash mismatch:** the file is removed and an error is raised.
- **Too little Drive space:** refused before any download or write, including when there is room for one volume but not for all the missing ones (the total is checked first; Codex P2 on PR #35).
- **No published volumes:** an error is raised.

### Not run here
- The real download, about 25.5 GB from Hugging Face to Drive on a CPU runtime.
- The real 7z listing.

## CP4 PR D — metric definitions checked against the DiffSeg30k paper — 2026-11-17

Checked against DiffSeg30k, arXiv 2511.19111v2, sections 4.1–4.2 (read 17 Nov). The paper says: "The background class is excluded from mIoU and bF1 calculations." So its binary mIoU, including SegFormer's 0.951 on the unseen Glide + Kolors pair (Table 4), is the IoU of the edited class alone.

Dhanush decided on 17 Nov:
- **G2** uses the paper's definition: the IoU of the edited class, pooled over all P2 dev pixels, must be at least 0.80.
- **The paper's image rule** is reported beside ours: an image counts as edited when more than 1% of its pixels are predicted edited.

Code:
- **`eval/tiled.py`**
  - `pooled` reports `miou_diffseg30k` (edited-class IoU) and `miou_two_class` (the mean of the edited and background IoU, our earlier `miou_binary`).
  - `per_image` reports `pred_share`.
  - New `area_rule` and `AREA_RULE = 0.01`.
- **`eval/thresholds.py`:** the sweep reports both mIoU values. `best` defaults to `miou_diffseg30k`.
- **`eval/cp4.py`**
  - G2 reads `miou_diffseg30k` and also records `miou_two_class`.
  - The published GenImage numbers are checked against arXiv 2511.01293, Table 7, SD v1.4 training: ResNet-50 72.1, NPR 88.6, FatFormer 88.9, Ojha 73.3. All four match.
- **`eval/locdiag.py` and `runner.p2_summary`:** both report `called_edited_area_rule` / `image_acc_edited_area_rule`. These come from records that already exist, so there is no extra model pass.
- **`eval/metrics.py`:** a docstring correction only. CP3's `mask_miou_binary` is the two-class mean; the paper's mIoU on crops is `mask_iou_pooled`. No CP3 number changes.
- **Notebook 08**
  - `crop_vs_full` puts both definitions side by side.
  - The sweep plot uses the paper's mIoU.
  - The result file names its definitions and their source.

Not stated in the paper, so these stay ours:
- whether the mIoU is pooled over pixels or averaged per image (we pool, which is mmsegmentation's default);
- the boundary tolerance of bF1 (we use 2 px);
- the boundary rule (we use 4 neighbours, and the image edge is not a boundary).

The paper's bF1 also excludes the background; ours measures only the edited class's boundary, so the two agree on that.

### Results (sandbox: Python 3.13.18, torch 2.15.0, CPU)
- `ruff check src tests`: clean.
- `python -m pytest -p no:warnings`: **407 passed** (406 before, plus 1 area-rule test; the existing gate test gains a two-class-versus-edited-IoU case).
- `python -m eviground.utils.repo_audit --history`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake notebooks/08_localization_diagnosis.ipynb notebooks/09_cp4_gate.ipynb`: 2 passed.

## CP4 PR C — validation-only threshold sweep in the localization diagnosis — 2026-11-16

Requested by Dhanush before notebook 08 runs.
- **Diagnostic only:** every headline number and the CP4 gate stay at 0.5. Validation images only (training editors); no test image is read.
- Whether the gate ever uses a validation-chosen threshold is his decision after the diagnosis.

Code:
- **`eval/thresholds.py`:**
  - `confusion_at` and `pixel_sweep` give pooled edited and background IoU, binary mIoU, pooled F1, mean per-image F1, and the FP and FN shares at 0.05–0.95, step 0.05.
  - They are computed from the 1,000-bin score histograms `mask_record` already keeps, so the model is not run again.
  - `boundary_grid` gives the boundary counts at 0.1–0.9, step 0.1, computed on the CPU while the image is evaluated.
  - `image_sweep` sweeps the P(edited) threshold τ: the share of edited images called edited, and the false-"edited" rate on real images, overall and by tile count.
  - `best` gives the arg-max threshold, with the value at 0.5 beside it. `diagnosis_sweeps` builds the result block.
- **`eval/tiled.py`:** `boundary_counts` and `boundary_f1` are split out of `mask_record` and `per_image`. Their results are unchanged.
- **`eval/runner.py`:** `diagnosis_pass` records `p_edited` per head, and the boundary grid when `sweep=True`. Notebook 09's P2 pass sets `sweep=False`, so no threshold is ever measured on test data.
- **Notebook 08:** cell 6 adds the sweep and a plot (`diagnosis_threshold_sweep_seed42.png`). Cell 7 writes `threshold_sweep` into `localization_diagnosis_seed42.json`, and the dry run asserts it.

### Results (sandbox: Python 3.13.18, torch 2.15.0, CPU)
- `ruff check src tests`: clean.
- `python -m pytest -p no:warnings`: **406 passed** (394 before, plus 12 in `tests/test_thresholds.py`).
- `python -m eviground.utils.repo_audit --history`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake notebooks/08_localization_diagnosis.ipynb notebooks/09_cp4_gate.ipynb`: 2 passed.

### What the new tests cover
- The histogram sweep equals direct thresholding of the probability maps at 0.1, 0.25, 0.5, 0.75 and 0.9. At 0.5 it equals the recorded counts.
- `confusion_at` on a hand-made histogram.
- `boundary_counts` at 0.5 equals the boundary counts inside `mask_record`. Boundary F1 appears only at the thresholds on the boundary grid.
- The image sweep: rates and tile-count bins worked out by hand.
- `best`: the arg-max, the value at 0.5, and an empty sweep.
- The shape of the `diagnosis_sweeps` block.

### Not checked
- The DiffSeg30k paper's definitions of binary mIoU and boundary F1 (arxiv.org is blocked from the sandbox).

## CP4 PR B — evaluator, CLIP probes, localization diagnosis, P1 gate — 2026-11-16

From the CP4 plan approved on 16 Nov, with Dhanush's changes:
- P2 is not scored until he has seen the localization diagnosis;
- G1 must also beat the probe on harmonized files;
- the published results are shown for context;
- the false "edited" rate is reported on large real images;
- there is no second fix;
- the shared-trunk features are tested against a plain CLIP.

Code:
- **Shared trunk:** `models/semantic.py` `joint_tokens` / `probe_features`, and `EviGround.forward(probe=True)`.
  - CLIP layers before the first LoRA layer (`first_trainable`, read from the config) run once.
  - The later layers run twice: with LoRA for the model, and with the adapters off for the probe.
  - `adapters_off` sets peft's disable flag only and restores it afterwards; it leaves `requires_grad` untouched.
- `baselines/clip_probe.py`:
  - the class-token logistic regression (L-BFGS, L2 chosen by validation AUC);
  - online patch probes, 6 L2 strengths side by side, chosen by validation mask F1; a patch is positive at ≥ 50% edited, and real and generated crops are all-zero;
  - `ProbeHead`, which gives the model's output contract. The features are computed in bf16 on a GPU; the fits always run in fp32.
- `eval/tiled.py`:
  - tiles of many images are batched by shape; image scores follow the unchanged rule, and masks are stitched;
  - `mask_record` keeps the pixel counts of each image: confusion matrix, AUC histograms, boundary matches at 2 px, and held-out-editor pixels;
  - from those counts: pooled metrics, per-image metrics, histogram AUC.
- `eval/locdiag.py`:
  - grid ceilings (16 × 16 and 64 × 64 per tile, majority per cell, stitched);
  - summaries by edit size, editor and base type;
  - real-image rates by tile count and source.
- `eval/testsets.py`:
  - whole validation images from the shards;
  - P1 and P2 from files, raw or harmonized (GenImage rule, `min_side=None`);
  - P2 masks with the AI base read as 0, plus per-pixel editor values;
  - parallel staging of files.
- `eval/runner.py`:
  - `load_trained` seeds as the trainer does, then checks the frozen-CLIP hash;
  - probe data from the models' epoch plans;
  - the joint predictor;
  - the diagnosis, P1 and P2 passes.
- `eval/cp4.py`:
  - G1, the red flag RF, and G2 (`NOT_RUN` until P2 is enabled; the verdict is then `PENDING_P2`);
  - the P1 table with accuracy and AP;
  - the false "edited" rate by tile count;
  - the published results for context.
- `notebooks/08_localization_diagnosis.ipynb` (L4, validation only) and `notebooks/09_cp4_gate.ipynb` (L4, P1 dev; P2 behind `P2_ENABLED = False`).
- **CI:** dry runs of notebooks 08 and 09.

Tests:
- `tests/test_shared_trunk.py` (4):
  - the probe's class token and patch tokens equal a plain `CLIPVisionModel` with the same weights, exactly (`torch.equal`), with LoRA made active;
  - this holds at LoRA layers 2–3 and 1–3 (the boundary moves with the fix);
  - the model's tokens are unchanged by the joint pass;
  - the adapters and `requires_grad` are restored afterwards;
  - `forward(probe=True)` keeps the model outputs.
- `tests/test_cp4_eval.py` (11):
  - cross-image batching by tile shape, with the stitched map reproducing the input;
  - pixel counts and pooled metrics checked against hand-worked values, including the held-out-editor split;
  - boundary F1 and histogram AUC;
  - aligned masks reach a ceiling of 1.0, and a 7 px edit vanishes on the 16-grid;
  - edit-size and tile-count bins, and the summaries;
  - the probes separate synthetic features, the L2 is chosen on validation, and the patch-label half rule holds;
  - harmonized P1 compresses a 128² generated PNG and leaves real JPEGs untouched;
  - P2 masks and editor values, and staging is idempotent;
  - gate PASS, FAIL (below 0.721, or losing on harmonized files), red flag and `PENDING_P2`;
  - AP and false-edited bins.

Sandbox runs:
- `ruff check` and `ruff format --check`: clean.
- `python -m pytest -p no:warnings`: 393 passed (after rebasing on main with PR #31).
- `python -m eviground.utils.repo_audit`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 05, 06 (both profiles), 07, 08 and 09: passed.
  - In 08 and 09, a tiny trained model is scored on the fake world.
  - The fake world has no edited validation image, so in 08's dry run only, training images stand in for them.
- **Real-CLIP CPU smoke run** (pinned commit `32bd6428…`, weights hash checked; not in CI):
  - with LoRA made active, the shared pass's probe features equal a plain `CLIPVisionModel` forward exactly (maximum difference 0.0, class token and patches);
  - the model's tokens differ from the plain CLIP's;
  - the tiled path with the real CLIP and a probe head ran on a 300 × 520 image (6 tiles).

Not run here:
- the L4 throughput, the real probe fits and the real metrics (notebooks 08 and 09);
- the DiffSeg30k paper's definitions of binary mIoU, image accuracy and boundary F1. arxiv.org is blocked from this sandbox, so ours are used until they can be checked.

## CP4 PR A — full-coverage tiling, development split, BR-Gen tools — 2026-11-16

From the CP4 plan approved on 16 Nov.

Code:
- `data/tiles.py`: full coverage by default.
  - Stride 256, the last tile aligned to the border, no 3-per-axis cap: a 1024² image takes 16 tiles.
  - The earlier capped rule stays available through `max_per_axis` for comparison.
  - New `tile_count`.
  - Overlapping tiles: mean of the probabilities (unchanged).
- `models/eviground.py`:
  - `predict_tiled` runs fixed-size batches (`TILE_BATCH` = 32) and reports the tile count and coverage.
  - The image-level rule moved into `aggregate_tiles` and `decide`. The rule itself is unchanged: P(real) and P(generated) are means over tiles, P(edited) is the maximum.
- `eval/devsplit.py`: the CP4 development hold-out.
  - P1: 20% of each GenImage validation folder. P2: 20% per base type.
  - Seed 42, salt `cp4_dev_v1`; half rounds up.
  - Identical bytes or pixels form one group and land on one side.
  - The split is frozen by the SHA-256 of its sorted uid list. `load` checks that hash, and `verify` rebuilds the split from the manifest.
- `data/brgen.py`:
  - a parser for `7z l -slt` output;
  - listing of the split archive through its last volume;
  - a summary per folder and kind;
  - image–mask pairing;
  - a seeded stratified subset frozen by its list SHA-256;
  - extraction of named members only.
- `notebooks/07_cp4_prep.ipynb` (CPU):
  - freezes the dev split once, then reuses and verifies it;
  - lists BR-Gen;
  - behind flags, after the subset design is approved: freezes the subset and runs the sample check (untrained model, no scoring).

Tests:
- `tests/test_models.py` (tiling):
  - full coverage on sizes 128–2304;
  - 1024 → 16 tiles; 1000 → last tile at 744;
  - the mean where tiles overlap;
  - stitching identity tiles gives the image back;
  - the capped rule still available;
  - fixed batch sizes (16 tiles at batch 5 → 5, 5, 5, 1).
- `tests/test_cp4_prep.py` (7):
  - the dev split takes 20% per stratum, is deterministic and independent of row order, and depends on the salt;
  - duplicates stay together across strata;
  - save, load and verify, including a tampered list;
  - the BR-Gen listing: parse, summary and pairing (folder and suffix forms);
  - a deterministic subset;
  - a real split zip made with `zip -s` (3 volumes), listed and partly extracted with 7z (skipped where 7z or zip is missing).

Sandbox runs:
- `ruff check` and `ruff format --check`: clean.
- `python -m pytest -p no:warnings`: 377 passed.
- `python -m eviground.utils.repo_audit`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 05 and 07: passed.
  - Notebook 07 ran on the fake world, with a fake BR-Gen zip of 32 files. The subset was frozen and the sample check passed on 4 images, up to 12 tiles.
  - The fake world has only 2 images per GenImage folder, so its dev split is nearly empty; the real folders have 6,000–8,000.

Review fixes (PR #31):
- **Codex (P1):** BR-Gen's README lays its data out as `Au/` (authentic), `Tp/` (tampered) and `Gt/` (masks named `<tampered stem>_mask.png`).
  - The pairing dropped `Gt` but kept `Tp`, so it would have paired nothing.
  - Folders are now matched by exact name for images and masks, plus the `_mask` suffix. `gt` no longer matches inside other words.
  - Authentic images are counted separately.
  - Strata now combine folders with the file's method prefix (`MAT_Stuff_...` → `MAT`).
  - The fake listing and the dry-run archive use this layout.
- **SonarCloud:**
  - a float equality check in notebook 07's sample check is replaced with a tolerance;
  - `devsplit._groups` is split, with a small union-find;
  - a combined test assertion is split.

Not run here: the real manifest (Drive), the real BR-Gen archive (its listing is notebook 07's first job), Colab timings.

## CP3 — training health, seed 42 (Milestone 3) — 2026-11-15

Built from the CP3 plan Dhanush approved on 15 Nov (criteria S1–S3, A1–A4, R1, R2).

Code:
- `eval/metrics.py`:
  - `mask_scores` adds `mask_miou_binary` (the DiffSeg30k paper's binary mIoU over the edited
    crops: the mean of edited-class and background IoU from the pooled confusion matrix),
    `gen_any_pred` and `gen_pred_area`;
  - `per_source_mask_report` gives, per source and class, the share called edited, `any_pred` and
    `pred_area`;
  - the detection selection adds `det_acc` (1 − P(real) ≥ 0.5);
  - `plateau_gain` (best of the last 4 epochs minus the best before).
- `train/trainer.py`:
  - the A1 overfit runs until accuracy ≥ 0.99 and per-image mask F1 on the edited images ≥ 0.80,
    or 1,000 steps. It records accuracy, loss and mask F1 every 25 steps;
  - a non-finite loss term or gradient norm stops the run with no optimizer step. It writes
    `nonfinite.json` and `last.pt`;
  - `grad_norm` in `steps.csv`;
  - a fixed 2,000-image training subset is scored each epoch (`train_eval_*` columns);
  - per-source mask columns;
  - `best_epoch`;
  - a tqdm progress bar per epoch;
  - `summary()` adds `plateau_gain` and `still_improving_at_end`.
- `eval/cp3.py` scores a run folder at its best epoch against the thresholds. It writes them into
  its JSON.
- `notebooks/06_cp3_training.ipynb` (L4), one run per profile:
  - stage the shards;
  - A1 (unified; reused if recorded for the same index; training does not start if it fails);
  - training in the foreground, resumable;
  - curves;
  - `runs/checkpoints/cp3_training_health_<profile>_seed42.json`.
- `configs/base.yaml`: the A1 settings and `train_eval_images: 2000`. The channels_last comment now
  says it stays off.

Tests (`tests/test_cp3.py`, 20, plus the adjusted overfit test in `tests/test_trainer.py`):
- binary mIoU, `gen_*` and real-crop numbers on masks worked out by hand;
- the per-source mask report;
- `det_acc`;
- `plateau_gain`;
- a run writes the new columns and finite `grad_norm`;
- the overfit stops once both targets hold and fails A1 when accuracy arrives after its window;
- a NaN loss at step 3 stops with global step 2, `nonfinite.json` and `last.pt`;
- `still_improving_at_end`;
- `cp3.py` on hand-made `metrics.csv` files:
  - a healthy run passes;
  - each threshold fails on its own (S2a, A2 any-pixel and area, A3, A4);
  - an all-empty-mask model passes A2 and A3 but fails A4;
  - stop-and-ask on a per-class AUC below 0.80, on an R1 gap of 0.17, and on a still-rising run;
  - S1 fails on a NaN step, and A1 fails when the mask target is missed;
  - the detection run and S3;
  - the report round trip.

Sandbox runs:
- `ruff check src tests scripts` and `ruff format --check src tests scripts`: clean.
- `python -m pytest -p no:warnings`: 366 passed (after the review fixes below).
- `python -m eviground.utils.repo_audit`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake`:
  - notebooks 00–05: 8 passed;
  - notebook 06 with `EVIGROUND_PROFILE=unified` and with `detection`: passed.
  - In the dry run the CP3 verdict is FAIL with 2 epochs of a tiny CPU model, as expected.
  - The fake world has no DiffSeg30k real validation image, so R1's gap is empty there. The real
    data has 486 (CP1 run 5).
- Real-CLIP CPU smoke run of notebook 06's code path (not in CI). It used the pinned commit
  `32bd6428…`, with the weights hash checked on load, on the fake-world shards at batch 4:
  - A1 for 4 steps;
  - one training epoch of 3 steps (about 2.4 s per step on CPU);
  - validation with the training-subset evaluation;
  - `cp3.evaluate_run`.
  - Everything ran; 56 s in all.

Review fixes (PR #28):
- Codex: under bf16 and fp32 a non-finite gradient norm stopped the run only after the optimizer
  and the scheduler had moved, so `last.pt` could hold the bad step's weights. The norm is now
  checked before the step. Under fp16 the GradScaler skips such a step itself.
  - New test: a NaN norm at step 3 leaves 2 optimizer calls and `last.pt` at step 2.
  - The test fails with the guard removed and passes with it.
- SonarCloud:
  - `_train_epoch` and `overfit()` split into smaller helpers;
  - a `LAST` constant replaces the repeated `"last.pt"`;
  - `cp3._verdict` replaces a nested conditional;
  - the composite test assertions are split.

Not run here: the L4 times, real convergence, the compute units used, and whether the criteria
hold on the real data. Notebook 06 records these.

## Local copy of the shards — 2026-11-15

The fourth CP2 attempt stalled for over 40 minutes in notebook 05's Cell 4 while it planned
epoch 0. The plan reads about 9,000 edit masks from the shards on Drive, and each read through
Colab's Drive mount took about a quarter of a second. In the sandbox, the computation per edited
draw (decode a 1-bit 1024 × 1024 mask, resize with p 0.3, `edited_crop`) takes 2.8 ms, so 8,000
draws need 0.4 min of compute. The rest was waiting on Drive. Training would have had the same
problem: every crop reads its image from the shards.

Changes (approved by Dhanush, 15 Nov):
- `pack.stage_shards(shard_dir, local_dir)` copies the 18 shards, `index.parquet` and
  `_DONE.json` byte for byte to a local disk:
  - each shard's size is checked against its side-car;
  - the index must hash the same, so the data versions in checkpoints do not change;
  - shards already there with the right size are skipped;
  - it stops if the local disk lacks the space plus 2 GB.
- Notebook 05 stages the shards to `<local data>/shards` (`/content/data/shards` on Colab) in Cell 3
  and reads them there. It records the staging summary in `cp2_model_build.json`.
- `scripts/train.py --stage-local` does the same for training runs; the folder comes from the
  environment, not the command line (SonarCloud S8707).
- `ShardReader` opens each shard once per process and reads with `os.pread`, which takes the
  offset as an argument and so is safe for forked loader workers. It does not pickle descriptors.

Tests (6 new in `tests/test_data_pipeline.py`):
- a staged copy is byte-identical (every shard's sha256, index and `_DONE.json`);
- staging again skips everything, and a cut-off local shard is copied again;
- a disk without space stops staging;
- training items from the local copy equal those from the original (plans, images, masks);
- the reader opens each shard once over two passes of every image and returns the same bytes as
  `pack.read_image_bytes`; a pickled reader carries no descriptor and still reads.
- (Codex) a local copy made for another pack is never reused: after a re-pack whose shard keeps
  its size but not its bytes, every shard is copied again. `_STAGED.json` names the index the
  local shards belong to;
- an interrupted staging resumes for the same pack: shards copied before the interruption are
  skipped, and the marker turns complete at the end.

Sandbox runs:
- `ruff check src tests scripts`: clean.
- `python -m pytest -q`: 345 passed.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 00–05: passed.
- Repo audit: ok.

Not measurable here: Drive's latency, and the copy speed and planning time on Colab. Notebook 05
records both.

## CP2 set-up fixes and the pinned CLIP weights — 2026-11-15

After the first CP2 run on Colab (notebook 05) failed twice:
- The Hugging Face cache on Google Drive held a 79-byte `model.safetensors`: Drive stores the
  cache's symbolic links as text. Notebook 05 now caches CLIP on the local disk.
- Colab's `torchao` 0.10.0 made `peft` raise an ImportError while adding the LoRA layers. The
  setup cell removes a `torchao` older than 0.16.
- `configs/base.yaml` pins the commit (`revision` `32bd6428…`) and the SHA-256 of its
  `model.safetensors` (`weights_sha256` `a2bf730a…`, 1,710,540,580 bytes, from the Hub's metadata).
  `semantic.verified_snapshot` hashes the cached file and loads from that same snapshot folder, so
  the file checked is the file loaded. A different file stops the run (`WeightsMismatch`) with its
  size and hash. The trainer refuses a real backbone without both pins.

Sandbox runs with the real weights (Hugging Face reachable since 15 Nov; scratch scripts, not in
CI), on CPU:
- **Weights:** the downloaded file is 1,710,540,580 bytes and its SHA-256 equals the Hub's
  `a2bf730a…`.
- **Model through `build_model(base)`:**
  - 322,706,209 parameters, of which 303,179,776 are frozen CLIP and 19,526,433 trainable;
  - M2 trainable 655,872 (LoRA 131,072, projection 524,800);
  - M3 3,653,532; M4 fusion 13,138,945; heads 2,078,084.
- **Shapes at 256 (batch 2):** logits (2, 3), mask (2, 1, 256, 256), α (2, 256), g (2, 1),
  Z (2, 256, 512). α sums to 1; g in (0, 1).
- **No-grad split:** layers 0–19 without autograd give exactly CLIP's own last hidden state
  (max abs difference 0.0).
- **One AdamW step:**
  - the frozen CLIP SHA-256 is unchanged (`cdd5e490…`), no frozen parameter gets a gradient, and
    LoRA moves;
  - step 1 gives non-zero gradients to the 8 `lora_B` tensors only (B starts at zero); from step 2
    all 16 LoRA tensors have gradients;
  - loss terms on a random batch: total 2.558, CE 1.182, BCE 0.492, Dice 0.796, attention 0.877.
- **CPU times** (not the L4's): forward 1.24 s and a training step 1.90 s for batch 2.
- **The hash check:**
  - the verified load passes, with the same frozen-CLIP hash as above; hashing the file takes
    1.4 s;
  - a Drive-like 79-byte file stops (`WeightsMismatch`), and so does the file one byte short.

Tests (`tests/test_clip_weights.py`, 6, CI, no network; a fake cache with a tiny CLIP laid out
like Hugging Face's):
- matching weights load from the checked snapshot folder, with identical tensors;
- a wrong hash stops before anything loads;
- the 79-byte link text is caught;
- the file is hashed once per version in a process;
- the config pins both values;
- the trainer refuses a real backbone without `weights_sha256`.

## Milestone 3, PR C — trainer, checkpoints, notebooks 04 and 05 — 2026-11-15

Modules: `train/checkpoint.py`, `train/trainer.py`, `scripts/train.py`; metrics added to
`eval/metrics.py`; `configs/base.yaml` gets `train` and `model.semantic.revision`.

With Dhanush's five fixes of 14 Nov 2026:
1. **Checkpoint contents:** the full `state_dict` of every module except the frozen CLIP, buffers
   included (BatchNorm running statistics, `num_batches_tracked`); optimizer, scheduler and scaler
   states; Python, NumPy, torch CPU and CUDA RNG states.
2. **Frozen CLIP:** the Hugging Face revision is pinned (`model.semantic.revision`; training refuses
   a real backbone without one). Its SHA-256 over the frozen weights is computed once per run and
   stored in every checkpoint; a resume checks both and stops on a mismatch.
3. **Augmentation RNG:** keyed by (seed, epoch, item) only, so items are identical with 0 or 2
   loader workers and after a restart.
4. **Validation metrics:** the selection score uses the mean of per-image mask F1 on edited crops.
   Also logged: pooled F1 and IoU, and on real crops the share with any predicted edited pixel and
   the mean predicted area. Losses and metrics are computed in float32 outside autocast.
5. **Versions:** the shard index sha256, the manifest sha256 and the mask-rule version are in every
   checkpoint and every `metrics.csv` row; a resume on a different index stops.

Rest of the trainer:
- AdamW with two learning rates; 1-epoch linear warm-up, then cosine; gradient clip 1.0;
  gradient accumulation.
- bf16, or fp16 with GradScaler.
- Early stopping, patience 4.
- `step_*.pt` and `last.pt` every 500 optimizer steps and at epoch end (2 step files kept);
  `best.pt` on improvement; atomic writes.
- `metrics.csv`, `steps.csv`, and `compute.json` (cumulative GPU hours × CU rate).
- 64-image overfit mode: fixed crops, augmentation and dropout off, base learning rates.
- `scripts/train.py`: `--resume auto`, `--fresh` (moves the old folder aside), `--dry-run`,
  `--max-steps`, `--overfit`, `--kill-at-step` (ends the process abruptly, for CP2).

Notebooks:
- `04_pack_shards.ipynb` (CPU): Drive free space, then stage, pack (stops and asks if free space <
  estimate + 10 GB; resumable) and verify. Writes `runs/checkpoints/pack_shards.json`.
- `05_cp2_model_build.ipynb` (L4): parameter counts, shapes, frozen-CLIP SHA-256 before and after
  training steps, 64-image overfit, kill and resume in subprocesses (reference run vs a run killed
  after step 30 with checkpoints every 20, compared step by step), timings and peak memory with and
  without channels_last, loader images/s, and a validation pass. It resolves and records the CLIP
  commit hash. Writes `runs/checkpoints/cp2_model_build.json` with the script's verdict.

Tests (`tests/test_trainer.py`, 17, CPU, tiny CLIP on the fake-world shards):
- a 2-epoch run writes `config.yaml`, `metrics.csv` (with every new column), `steps.csv`,
  `compute.json`, `best.pt` and `last.pt`, and keeps 2 step files;
- a checkpoint holds BatchNorm buffers, LoRA, no frozen CLIP key, the RNG states and the versions;
- a model loaded from a checkpoint gives bit-identical eval outputs (logits, mask logits, α, g);
- kill after step 3 (checkpoint at 2), then `resume auto`: global step 2, then the same batches
  and the same losses (within 1%) as the uninterrupted run up to step 12;
- an interrupted save keeps the previous checkpoint;
- rotation;
- a changed frozen weight or a different revision stops a resume; so does a different shard index;
- a real backbone without a pinned revision is refused;
- items are equal with 0 and 2 workers and in a restarted process;
- the overfit path runs with dropout 0;
- binary AUC equals the pair count;
- per-image vs pooled mask F1, IoU and the real-crop numbers;
- the selection score for both profiles.
- review fixes: a short last accumulation group is scaled by its own size; a resume with another
  profile or seed stops; an epoch stopped by `max_steps` or a kill reports its loss over all its
  micro-batches; checkpoints load with `torch.load(weights_only=True)`.

Sandbox runs:
- `ruff check src tests scripts` and `ruff format --check`: clean.
- `python -m pytest -q`: 333 passed (17 new, after the SonarCloud and Codex review fixes).
- `python -m eviground.utils.repo_audit`: ok.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 00–05: passed. The dry run of 05 runs every
  cell on the CPU with the tiny CLIP: kill and resume passes there. The overfit and timing checks
  report FAIL in the dry run, as expected: 4 CPU steps and no GPU, so nothing is measured.

Not run here:
- the real CLIP (Hugging Face is blocked from the sandbox, so the commit hash could not be looked
  up: notebook 05 resolves and records it, and it then goes into `configs/base.yaml`);
- GPU timing, memory, bf16 and the real overfit (notebook 05 on an L4);
- packing the real data (notebook 04).

## Milestone 3, PR B — packed shards, datasets, augmentation — 2026-11-15

Modules (decisions of 15 Nov 2026): `data/pack.py` writes the training and validation images that
harmonization keeps as their **harmonized bytes** (`cp1.harmonized_bytes`: the CP1 plan, COCO
prepared to its DiffSeg30k size) into ~1 GB tar shards per source, plus a **1-bit PNG edit mask**
for every edited image (CP1 reading rule: an AI base's value read as 0); `index.parquet` holds one
row per image (labels, roles, generator / editors, byte offsets of image and mask, `mask_base`,
`valid_crop`, the mask-rule version); `_DONE.json` holds the counts, the manifest sha256 and the
size estimate. Before writing, the shard size is estimated from a seeded sample per source and
packing stops (`PackSpaceError`, stop and ask) if Drive free space < estimate + 10 GB. Shards are
written atomically with a side-car index, so an interrupted pack resumes; with `_DONE.json` for the
same manifest nothing is read again. `data/datasets.py` (`ForensicDataset`) reads by offset and
decodes (no harmonization at load time, no local cache): training follows a deterministic plan per
(seed, epoch) with the sampler shares, `edited_crop` on the (resized) edit mask and replacement of
failed draws (`epoch.epoch_plan`); edited images with `valid_crop` False are left out and listed;
validation has one fixed crop per image from (seed, uid), no augmentation; the detection profile
has GenImage real and generated only. `data/transforms.py` (`Augment`): resize 0.5–1.5× before
the crop (p 0.3, short side ≥ 256, mask nearest), flip (p 0.5), JPEG 60–100 (p 0.5), blur σ 0–2
(p 0.2), noise σ 0–3/255 (p 0.2); `Augment(enabled=False)` switches it off. `epoch.CropFn` may now
return any crop spec (here box + resize factor).

Tests (`tests/test_data_pipeline.py`, 19, CPU, ~13 s, on the fake CP1 world): the shards hold
exactly the kept training and validation images, no test or excluded row; no held-out uid and no
Glide/Kolors name; packed bytes equal a fresh harmonization for every packed image of every source
(coco, diffseg30k, genimage, sidset); shard round trip by offset; the stored edit mask equals
`edit_mask(mask, mask_base) > 0`, 1-bit, with the rule version; the free-space stop (also before
anything is written); no source image read when `_DONE` exists; a shard cut off mid-write is
rewritten and the rest skipped; training crops are 256 × 256 inside the (resized) image, never
padded; edited crops hold 1–90% edited pixels; class ratio exactly 1 : 1 : 1 and every source
share within ±5% over 3,000 draws; plans and items identical across instances (resume at any
item) and different between epochs; never-valid edited images left out and listed; validation
crops fixed across instances and epochs; the detection profile; flip and resize keep image and
mask aligned (> 98% agreement on a test pattern); augmentation off returns the crop unchanged;
photometric steps are seeded.

Sandbox runs: `ruff check src tests`, `ruff format --check src tests`, `python -m pytest -q` →
313 passed. Fake-world pack: 73 images, 21 shards, estimate 3.29 MB vs 3.33 MB written,
`verify_sample` 73 / 73 equal. Not run here: packing the real data on Drive (notebook 04, PR C),
loader throughput (CP2 notebook).

## Milestone 3, PR A — model M1–M4 and losses — 2026-11-15

Modules (spec section 8; brief M1–M4): `models/views.py` (RGB 224 CLIP-normalised; SRM with the
3 fixed kernels, clamped ±3 on the 0–255 scale, scaled to ±1; orthonormal 8 × 8 block DCT, log,
per-image standardised, at full resolution; computed on the model's device), `models/semantic.py`
(`transformers` `CLIPVisionModel`, SDPA, frozen, `peft` LoRA r 8 / α 16 on q_proj and v_proj of
layers 20–23, projection to d = 512; layers before the first LoRA layer run without autograd; works
with transformers 4.x and 5.x), `models/trace.py` (`timm` efficientnet_b0, 4 input channels,
strides 4/8/16, 1 × 1 projection; optional channels_last), `models/fusion.py` (2 bidirectional
pre-norm cross-attention blocks, gate g, Z), `models/heads.py` (attention pooling + MLP → 3 logits
with α; FPN-lite mask decoder), `models/eviground.py` (`EviGround`, `build_model(cfg.model)`,
`param_groups` for the two learning rates, `predict_tiled`, `disable_dropout`), `data/tiles.py`
(test-time tiles) and `train/losses.py` (CE with label smoothing; BCE on all samples, Dice on
edited samples only; L_att on edited samples). Configs: `model`, `loss`, `optim` sections in
`configs/base.yaml`; `configs/debug.yaml` uses a tiny random CLIP (no download). CI now installs
`torch` 2.14.1 and `torchvision` 0.29.2 together from the PyTorch CPU index (the first CI run
failed because `timm` pulled a CUDA `torchvision` from PyPI: `operator torchvision::nms does not
exist`), and `timm` 1.0.31, `peft` 0.21.3, `transformers` 5.20.2, all pinned and binary-only; the
unused `open_clip_torch` dependency is removed.

Tests (`tests/test_models.py`, 23, CPU, ~8 s): view shapes at full resolution; the DCT matrix is
orthonormal and a constant block has only the DC term; SRM of a constant image is 0; views are
deterministic; frequency view for sides that are not multiples of 8; only LoRA and the projection
train in M2; M2 trainable parameters at real ViT-L/14 width (built on the meta device, no weights)
0.66 M < 5 M, LoRA 131,072; the no-grad split gives the same tokens as the full CLIP; output shapes
at 128 / 256 / 512 with α summing to 1 and g in (0, 1); only the planned parameters require grad;
frozen CLIP weights byte-identical after an AdamW step while LoRA moves; gradients reach the
trace branch's first convolution, the class head and the decoder; the two parameter groups and
their learning rates; dropout off makes the model deterministic; Dice 0 for identical masks; a
real image feeds BCE (non-zero gradient) and not Dice; L_att 0 inside the mask and 1 outside; the
loss is the weighted sum of its terms; the tile rule (≤ 9 tiles, never padded, full coverage up
to 768 px per side, 75% for 1024); stitching; tiled prediction with one edited tile returns
"edited" and a mask of the image size; channels_last in the trace branch gives the same output.

Sandbox runs: `ruff check src tests`, `ruff format --check`; `python -m pytest -q` → 294 passed
(torch 2.15, transformers 5.23); `tests/test_models.py` again in a venv with the CI pins
(transformers 5.20.2, timm 1.0.31, peft 0.21.3) → 23 passed. Not run here: the PyTorch CPU index
is blocked from the sandbox, so the exact torch 2.14.1 + torchvision 0.29.2 CPU pair is checked
by CI only.

Not testable here: the real CLIP weights, GPU timing and memory (CP2 notebook on an L4).

Open question for Dhanush (Milestone 5): for a side over 768 px, at most 3 tiles per axis cannot
cover the image (1024 → 75% per axis); uncovered pixels currently take the nearest tile's value.

## Milestone 2 — DiffSeg30k mask reading, strict hold-out, real negatives back — 2026-11-14

Changes (data/README decisions 15–17): `diffseg_mask.read_base` / `edit_mask` (an AI base's value,
the border-majority and most frequent value, read as 0); `splits.diffseg_role` with edit values
and the reading (strict Glide/Kolors hold-out; P2 = Glide/Kolors as editor; `real_pool`,
`excluded_base_unclear`, `excluded_no_edit`, `excluded_holdout_base_only`); `cp1.diffseg_bases`
(a watched pass over the masks: base, reading, valid crop on the read mask);
`cp1.base_reading_report` and the stop flag `diffseg_base_unclear_over_5pct`; `cp1.draw_crops`
(training crop rule on read masks, failed edited draws replaced round by round, failure kinds
and the share histogram of every failed try); sampler real = 1/3, 1/6, 1/4, 1/4; manifest columns
`mask_base`, `base_type`, `base_reading`, `edit_values`, `valid_crop`. The fake DiffSeg30k masks now
have the real layout (real bases, AI bases labelled on every pixel, a Glide base, a Kolors base in
validation, an AI base without an edit, a border/count disagreement, empty masks).

Tests: `tests/test_diffseg_mask.py` (AI base agree, real base, unedited, no edit, disagreement,
border counts, the report's counts and disagreement share, `draw_crops` keeps 40 crops per class
when half the edited images never crop, histogram = 10 tries per failure, replacements logged);
`tests/test_cp1_core.py` (the strict hold-out role matrix, 14 cases; quotas and draws with the new
real shares; q75 = 1/3 per class); the fake CP1 run (roles, base readings 12/2/2/12/2, P2 6 = 4 real
+ 2 AI base, valid crops 6 of 8, 60 edited crops after replacement, real crops 20/10/15/15).

After Codex review of PR 18: the record also holds the share histogram of every failed try
(replacement rounds included) beside the first-pass one, and two stop flags,
`diffseg_masks_unreadable` (a mask that could not be read again in the base pass) and
`edited_crops_unresolved` (edited crops still failing after every round); tests in
`tests/test_diffseg_mask.py`.

Not testable here: the real masks and CP1 run 5 (Colab).

## Milestone 2 — DiffSeg30k mask-label diagnostic — 2026-11-14

Why: notebook 02 (run 4 reproduced) found 1,583 of 1,585 failed edited draws above 90% and 5,930
of 11,382 edited training images without a valid window; their masks have no zero pixel.
`mask_diagnostic` + `notebooks/03_mask_diagnostic.ipynb` (read-only, in the CI dry runs) measure
every DiffSeg30k mask: value shares, full vs partial by size and role, dominant and second value,
per value dominant vs minority, the Glide / Kolors hold-out as background vs edit region, and a
counted-only what-if (a full mask's dominant value as background: valid crops, masks left without
an edit, role changes); `mask_examples.png` shows 8 full and 4 partial masks.

Tests (`tests/test_mask_diagnostic.py`): mask facts of a full two-value mask, a partial mask and an
empty mask; the what-if edited pixels; on six synthetic masks (full 7+3, full Kolors base + 5, full
single value, partial Kolors edit in P2, partial, empty): counts, dominant values, per-value
split, Kolors as background in the hold-out vs as an edit in P2, one mask with no edit left, the
role changes (hold-out → training pool, training pool → unedited), valid crops now 1 → what-if 3,
and the example sheet written. The notebook dry run uses the fake world, which has no full masks
(they are covered by the unit tests only).

Not testable here: the real masks (Colab).

## Milestone 2 — training crop rule, crop diagnostic, per-source accuracy — 2026-11-14

Changes: `crops.edited_crop` (random edited pixel, window uniform among those containing it,
1–90% share or an optional pixel minimum, 10 tries), `crops.window_counts` and
`crops.has_valid_window` (every window, integral image); `epoch.epoch_plan` (sampler draws, a
failed crop replaced from the same pool, failures and replacements logged) and
`epoch.screen_never_valid`; `crop_diagnostic` and `notebooks/02_crop_diagnostic.ipynb` (CP1 run 4's
edited draws rebuilt from its manifest, every try's share recorded; added to the CI notebook
dry runs); `eval.metrics.per_source_accuracy` and `metrics_row` (validation accuracy per source and
class, flat columns for `metrics.csv`). CP1 keeps `crops.edited_box`.

Tests (`tests/test_crops_epoch.py`, `tests/test_metrics.py`, one in `tests/test_cp1.py`): over 4,000
draws the edited blob's position inside the crop is uniform (mean 128 ± 6, sd 66–82, every quarter
> 850 of 4,000, < 10% in the central 64 × 64; a centred crop would give 100%); windows stay inside
the image at a border; every returned box has a 1–90% share; a 300-pixel edit fails the 1% rule
and passes a 256-pixel minimum; empty and small masks fail cleanly; `has_valid_window` equals brute
force on 40 random masks; replacement keeps the exact per-pool quotas when half the edited images
never crop, logs the failures, is deterministic, and stops when no edited image can crop; the
tracing twin repeats `edited_box` exactly (same random numbers, both outcomes covered); the
diagnostic sorts failed draws into below-1% and above-90% kinds, its histogram sums to 10 tries per
failure, and on the fake CP1 run it rebuilds the run's edited draws (60) and reproduces its
failure count; per-source accuracy on a hand-computed case, a missing source, unknown sources,
fixed column order.

Speed: `edited_crop` sums only the chosen window (0.13 ms per call on a 1024 × 1024 mask; a
whole-image integral image per call took about 27 ms).

Not testable here: the real failure histogram (Dhanush runs notebook 02 in Colab), and training.

## Milestone 2 — spec review: DiffSeg30k unedited images out, q75 thirds by source — 2026-11-14

Changes (data/README decisions 13–14): `splits.diffseg_role` gives empty-mask train images
`excluded_unedited`; `harmonize.plan_image` compresses the seeded third (`q75_third`) of every
DiffSeg30k and COCO image at quality 75, 4:2:0 whatever the class; `sampler.SHARES` real =
GenImage 1/3, SID-Set 1/6, COCO 1/2; `cp1.jsonl_census` counts the keys of every `.jsonl` line
(stop flags `diffseg_jsonl_unexpected_keys`, and `diffseg_jsonl_census_incomplete` when no
`.jsonl` is found or a line cannot be read, after Codex review of PR 15); `diffseg_mask_report.size_indication`;
`blockiness_check` adds "real (coco) vs diffseg30k edited" and reports the within-DiffSeg30k pair
as not applicable; `run_cp1` records `quality_75` per class and per class × source and the failed
edited crop draws; the fake DiffSeg30k `.jsonl` now has the real layout (two file names per line).

Tests: role of empty masks; the same q75 ids in every class of DiffSeg30k and COCO, GenImage
generated never; q75 is exactly 1/3 of every class from the sampler shares; quotas and draws with
the new shares; `.jsonl` census (line, unparsable and key counts; an unexpected key is reported);
size kinds; pooled real vs DiffSeg30k edited under the stop rule; q75 share per class; the fake run
records census, size indication, q75 shares, new separation and failed crop draws; the pooled
blockiness test rewritten for the new mix (no stop when every class is one third q75; a real
SID-Set difference still stops). Results of the commands are in the pull request.

Not testable here: the full `.jsonl` census and every run-4 number (real data, Colab).

## Milestone 2 — CP1 run-2 decisions: q75 third for edited, accepted GenImage trace — 2026-11-14

CP1 run 2: criteria met; blockiness stop (GenImage 0.6675, a generator trace by the raw and
mid-block diagnostics; pooled real/generated vs edited 0.6205 / 0.642 from SID-Set's q75 images).
Decisions implemented: `harmonize.q75_third` sends a seeded third of DiffSeg30k edited images to
quality 75, 4:2:0; `CP1Config.blockiness_accepted` lists GenImage generated vs real, which
`blockiness_check` reports under `accepted` and leaves out of the stop flag.

| Check | Result |
|-------|--------|
| `ruff check src tests` / `ruff format --check src tests` | All checks passed / 42 files already formatted |
| `pytest` | 231 passed (3 new) |
| Notebook dry runs (`00`, `00c`, `00b`, `01`) | 4 passed |

## Milestone 2 — CP1 fixes after the first real run — 2026-11-14

CP1 run of 14 Nov (FAIL): 169 cross-split duplicate groups (ImageNet photos in both GenImage SD v1.4
training and GenImage Validation), near-duplicates in P2 (1.18%) and P3b (5.88%), blockiness
separations 0.6675 (GenImage) and 0.6587 (SID-Set); 5,000 DiffSeg30k training images with an empty
mask. Decisions by Dhanush, implemented: `cp1.filter_training_leaks` leaves training images out when
they equal (file or pixel hash) or nearly equal (pHash ≤ 6) a test image, and leaves SID-Set tampered
out of training; identical images inside the pool share a split; DiffSeg30k empty-mask images become
real negatives; new sampler shares; blockiness diagnostics on raw files and mid-block lines. Also the
Codex finding on PR #12: `stage()` re-extracts missing or resized files of an unpacked copy.

| Check | Result |
|-------|--------|
| `ruff check src tests` / `ruff format --check src tests` | All checks passed / 42 files already formatted |
| `pytest` | 228 passed (tests changed where the decided behaviour changed: duplicates of test images are now left out of training instead of failing the run; 7 new tests) |
| Notebook dry runs (`00`, `00c`, `00b`, `01`) | 4 passed |

## Milestone 2 — COCO negatives at DiffSeg30k sizes; exact staged-file check — 2026-11-14

Decisions of 14 Nov 2026 (Dhanush): COCO negatives match DiffSeg30k's measured image sizes (each
negative gets a size drawn, seeded by its id, from the sizes of the DiffSeg30k training images;
Lanczos resize by the smallest factor that covers it, then centre crop; no resampling when the
size already matches); defaults 2–5 confirmed; the Codex finding on PR #11 accepted: `stage()`
records every staged file with its size, and `check_staged` requires the disk to match that list
exactly (missing, other size and extra files each stop CP1). The COCO pHash after preparation
is computed after the scan (its target size is known only then).

| Check | Result |
|-------|--------|
| `ruff check src tests` / `ruff format --check src tests` | All checks passed / 42 files already formatted |
| `pytest` | 223 passed (4 new; 7 tests that edit staged files on purpose now record the edit as the staged state) |
| Notebook dry runs (`00`, `00c`, `00b`, `01`) | 4 passed |

## Milestone 2, fix — CP1 started without local copies — 2026-11-14

Colab report: Cell 4 printed `indexed 136000 images: {'genimage_val': 100000, 'sidset': 36000}` and
stopped with `ValueError: no colour JPEG among the measured images`. The local copies of GenImage
SD v1.4, DiffSeg30k and COCO were gone (a new runtime; Cell 3 not run again), so only the datasets
indexed from Drive were found. Changes: `cp1.check_staged` runs first in `run_cp1` and stops with
"local copies are missing or incomplete (…): run Cell 3 first" unless every local copy has its
`_STAGED.json` and at least the files it records; unpacked files take the archive's timestamp and
copied files keep the source's, so staging again reproduces the same size and time and the scan
saved on Drive is reused; the quality-distribution error says how many images were measured.

| Check | Result |
|-------|--------|
| `ruff check src tests` / `ruff format --check src tests` | All checks passed / 42 files already formatted |
| `pytest` | 220 passed (3 new; the class-count mismatch test now changes the card count instead of deleting a staged file) |
| Notebook dry runs (`00`, `00c`, `00b`, `01`) | 4 passed |
| `test_scan_cache_survives_restaging` on the previous `storage.py` | fails: `scanned again after re-staging` |

## Milestone 2, fix — CP1 scan stalls on Drive reads — 2026-11-13

Colab report: Cell 4 resumed from the scan cache (COCO, DiffSeg30k, GenImage SD v1.4 done) and printed
three part lines for GenImage Validation (44,000 / 46,000 / 48,000 of 100,000 at 8, 164 and 135
images/s), then nothing while the cell kept running; every run got three parts further. GenImage
Validation is read in place on the Drive mount; one read that never returns blocked the whole
process pool, which had no timeout. Change: `eviground.data.watchdog.run_watched` knows which image
each worker is reading; a worker busy with one image for more than 180 s is killed and replaced and
the image retried; after two stalls the image is recorded as `read timeout`. Progress every 500
images. Any image that could not be read sets the new stop flag `images_not_scanned`.

| Check | Result |
|-------|--------|
| `ruff check src tests` / `ruff format --check src tests` | All checks passed / 42 files already formatted |
| `pytest` | 217 passed (7 new: 6 in `test_watchdog.py`, 1 in `test_cp1.py`) |
| Notebook dry runs (`00`, `00c`, `00b`, `01`) | 4 passed |
| Old `scan()` (main before this fix) with one read that never returns, `timeout 60` | still stuck after 60 s (exit 124) |
| New scan, same situation (`test_stuck_drive_read_is_recorded_and_run_finishes`) | finishes in about 11 s; the image is a `read timeout`, run reports `images_not_scanned` |

Not testable here: why the Drive mount stalls, and whether a retried read succeeds on Colab.

## Milestone 2, fix — staging speed and progress — 2026-11-13

Colab report (13 Nov, after the merge of PR #8): Cell 3 of `01_cp1_data_integrity.ipynb` was still
running after 3.25 h with no output. Cause: `copy_files` copied SID-Set's 48,003 loose files one at
a time through the Drive mount (one round trip per file), and neither `copy_files` nor
`extract_archive` reported progress. Change: `copy_files` copies with 16 threads (same `.part` →
rename, same size check, resumable); both functions log a line every 2,000 files or 2 GB (files/s,
MB/s, minutes left); `stage` logs the time per dataset.

| Check | Result |
|-------|--------|
| `ruff check src tests` | All checks passed |
| `pytest` (all) | 210 passed (5 new) |
| Notebook dry runs (`00`, `00c`, `00b`, `01`) | 4 passed |
| Copy of 200 files with 30 ms simulated latency per file | 1 worker 6.12 s, 4 workers 1.54 s, 16 workers 0.41 s |

Not measurable here: the real Drive mount's per-file latency and how many parallel reads it serves.

## Milestone 2, step 4 — checkpoint CP1 code (spec revision 49) — 2026-11-13 — branch `claude/nice-curie-3tzxzr`

New: `hashing.py` (file / pixel SHA-256, 64-bit DCT pHash, chunked Hamming search),
`harmonize.py` (the per-source table of spec section 8), `crops.py`, `sampler.py` (shares of
section 9), `splits.py` (10% stratified split, DiffSeg30k editor map and hold-out), `shortcut.py`
(lookup-table metadata classifier, weighted threshold classifier), `cp1.py` (`run_cp1`), the
`coco_val2017` download step (`url_files`, resumable, CRC-tested), `fake_cp1.py` (a fake Drive with
the layouts the probe found) and `notebooks/01_cp1_data_integrity.ipynb`.

### How to run

```
ruff check src tests && ruff format --check src tests
python -m pytest -q
EVIGROUND_DRY_RUN=1 python -m pytest -q --nbmake notebooks/00_setup_and_data.ipynb \
    notebooks/00c_data_download.ipynb notebooks/00b_data_probe.ipynb \
    notebooks/01_cp1_data_integrity.ipynb
python -m eviground.utils.repo_audit --history
```

### Results (sandbox: Python 3.13.18, 4 CPU cores, no GPU)

| Check | Result |
|-------|--------|
| `ruff check src tests` / `ruff format --check src tests` | All checks passed / 40 files already formatted |
| `pytest` | 205 passed, 0 failed (149 before; 56 new: 36 in `test_cp1_core.py`, 20 in `test_cp1.py`) |
| `pytest` with 8.1 GB free simulated (CI runner) | all passed |
| Notebook dry runs (`00`, `00c`, `00b`, `01`) | 4 passed |
| Repository audit (full history) | ok |

### What the new tests cover

- Harmonization: every row of the spec table (GenImage, SID-Set incl. at-target / below-75 / other
  subsampling, DiffSeg30k and COCO); the written JPEG has exactly the planned quality and
  subsampling; the same image always gets the same draw; compression raises blockiness.
- Hashes: pixel hash equal for the same pixels in different files; pHash near for a recompressed
  or resized copy (<= 2 bits), far for another image (> 10 bits); Hamming search and counts.
- Splits: 10% per stratum, independent of input order; DiffSeg30k roles for every case (training
  editors, Glide/Kolors in train and validation, empty mask, value outside 0-8).
- Sampler: quotas per class and source, seeded draws; crops: 256 without padding, edited share
  1-90% in at most 10 tries.
- Metadata classifier: finds a leaking feature (single-feature and drop-one scores), ~0.5 on noise;
  on the fake world the raw-file positive control scores > 0.9 while the harmonized criterion
  features (one format, one crop size) stay <= 0.60.
- CP1 end to end on the fake Drive: COCO download, CRC failure, wrong member count, interrupted
  download resumed with HTTP Range (also the real `NetworkSources` against a local HTTP server);
  Claims-Edit reservation rules; class counts against the manifests (and a deliberate mismatch);
  a cross-split exact duplicate (FAIL); a recompressed copy of a test image among the COCO
  negatives (dropped); near-duplicates over 1% of a test set (stop); a mask value 9 (stop); a
  corrupt image (excluded, counted); the scan resumed from its cache with no re-scan; the same
  result with 1 or 2 worker processes.
- Pooled blockiness uses the sampler's mix of sources, each measured image once with a weight.
  Found while testing: redrawing values from a small group puts copies in both cross-validation
  folds and made a no-difference case score 0.62; fixed with weights and covered by two tests.

### Not testable here

Real images and their volumes (about 256,000 scanned, about 70 GB staged), Colab's CPU and Drive
(FUSE) speed, the COCO host, real JPEG headers with non-standard tables (quality then reported as
the nearest standard quality, flagged as not exact). Scan cost measured here on one core: 5 ms
(ImageNet JPEG), 11 ms (512² PNG), 42 ms (1024² PNG), 32 ms (COCO photo incl. preparation).

## Milestone 2, fix — complete a partially copied generator (Midjourney) — 2026-11-13

Colab run of 13 Nov (`00c`, `['genimage_val']`): the SD v1.4 fill tar had been left unreadable on
Drive and was refilled from the archive; the count then stopped at 96,411 of 100,000 with
`adm 6000/6000, biggan 6000/6000, glide 6000/6000, midjourney 6000/2411, sd14 6000/6000,
sd15 8000/8000, vqdm 6000/6000, wukong 6000/6000` (real/generated). Midjourney's generated images
were only partly copied by the retired downloader (2,411 of 6,000); with SD v1.5 at 8,000 + 8,000 the
total is 100,000.

Change: whenever the Kaggle Validation archive is listed, its images per generator and class are
saved to `archive_counts.json`; the fill plans only images that are absent from Drive in generators
holding fewer images than the archive (existing files are never overwritten; a different size is
only counted and reported); verification requires Drive to equal the archive counts. Once the counts
are recorded, a complete folder is verified without any download.

| Check | Result |
|-------|--------|
| `ruff check src tests` | All checks passed |
| `pytest` | 149 passed, 0 failed, 0 skipped (2 new; both fail on the previous code) |
| Space-related tests with 8.1 GB free (CI runner) | 17 passed |
| Notebook dry runs (`00`, `00c`, then `00b`) | 3 passed |

## Milestone 2, fix — real Drive quota, Drive upload cache, tar-to-loose conversion — 2026-11-12

Third Colab download run (15:4x UTC, commit `ad3b07d`, before PR #5): the Validation fill worked
(the tar version: `genimage_val_{glide,sd14,vqdm}.tar`, 12,000 images each) but verification stopped
at `96411 images, expected 100000`; the SD v1.4 subset stopped with "needs 23.1 GB on Drive, only
14.6 GB free". Finding: on Colab, the free space of the Drive mount is the machine's own disk, not
the Drive quota. Evidence from the run records: writing 26.5 GB of DiffSeg30k zips to Drive moved
"Drive free" from 109.6 to 104.8 GB together with the local disk (115.4 → 110.4), and the 96.5 GB SD
v1.4 archive on the local disk brought "Drive free" to 14.6 GB. Fixes:

- Drive space is read from the Google Drive quota through the Drive API whenever the data folder is
  on the Colab mount (`env.drive_quota`); if it cannot be read, the step stops (`SpaceUnknownError`).
- Before each write to Drive, the step waits (up to 30 min) until the local disk can hold the
  Drive upload cache, instead of failing next to a large local archive.
- A failed verification records its measured numbers (`details`), and the Validation error lists
  real/generated counts per generator.
- Fill tar files from that run are unpacked into the loose layout (each file checked against its
  recorded SHA-256), then removed; nothing is downloaded again.
- Notebook `00c` reports the Drive quota (used and free) and the local disk separately.

| Check | Result |
|-------|--------|
| `ruff check src tests` | All checks passed |
| `pytest` | 147 passed, 0 failed, 0 skipped (7 new) |
| Space-related tests with free space limited to 8.1 GB (CI runner) | 14 passed |
| Notebook dry runs (`00`, `00c`, then `00b`) | 3 passed |

## Milestone 2, step 5 (Validation fill as loose files, not tar) — 2026-11-12

Change of decision (12 Nov 2026): the five generators already on Drive are loose files, so GLIDE,
SD v1.4 and VQDM are now written as loose files in the same layout (the archive's own paths,
`GenImage/<Generator>/val/{ai,nature}`) instead of one tar file each. Each file is written as
`.part` and renamed; `fill_plan.csv` lists every file and size and `fill_manifest_<generator>.json`
its SHA-256. Every run re-checks the filled files' sizes, so a file cut short on Drive is rewritten
(this replaces the damaged-tar repair of PR #4). `stage("genimage_val")` reads everything in place.

| Check | Result |
|-------|--------|
| `ruff check src tests` | All checks passed |
| `pytest` | 141 passed, 0 failed, 0 skipped |
| Fill tests with free space limited to 8.1 GB (as on the CI runner) | 6 passed |
| Notebook dry runs (`00`, `00c`, then `00b`) | 3 passed |

Fill tests now check: files land in the existing layout, the 20 loose images already there are not
touched, no tar or `.part` file is left, SHA-256 manifest written, archive deleted, second run makes
no network call, nothing to stage; resume after an interrupted download; a generator missing from
the archive is named; space check before any download; a filled file cut short is rewritten.

## Milestone 2, fix — stale code in a reused Colab runtime — 2026-11-12

Second Colab run of `00c_data_download.ipynb` (15:13 UTC, commit `ad3b07d`): both datasets failed in
1.4 min. `genimage_sd14`: `MissingSecretError` (Kaggle secret not visible to the notebook).
`genimage_val`: the same error text as the first run, including the SD v1.5 symptom fixed in PR #3,
and Cell 2 printed the old registry text. Cause: the runtime from the first run was reused, so
Python still held the old `eviground` modules in memory while `git pull` had updated the files.
Fix: Cell 1 of every notebook now drops loaded `eviground` modules after pulling; Cell 2 of `00c`
prints which code file is in use.

| Check | Result |
|-------|--------|
| Module purge (sandbox: patch a loaded module, run Cell 1's lines, import again) | fresh module loaded, `fill_from` present |
| Notebook dry runs (`00`, `00c`, then `00b`) | 3 passed |

## Milestone 2, step 4 (fill the missing GenImage generators as tar files) — 2026-11-12

Decision of 12 Nov 2026 ("recommended, tar"): GLIDE, SD v1.4 and VQDM, missing from the Validation
folder on Drive, are taken from the Kaggle `vtphatt2/GenImage-Validation` archive (to the local disk,
not extracted, deleted afterwards) and stored as `genimage_val_<generator>.tar` beside the five loose
generators. Verification counts loose files and tar members together; `stage("genimage_val")`
unpacks the tars, the loose folders are read in place. If a generator is not in the archive, the
step names it and lists the archive's top folders, and no `_DONE` is written.

| Check | Result |
|-------|--------|
| `ruff check src tests` | All checks passed |
| `pytest` | 141 passed, 0 failed, 0 skipped (6 new) |
| Notebook dry runs (`00`, `00c`, then `00b`) | 3 passed |

New tests: the three generators are added as three tar files and the five loose ones are untouched,
the archive is deleted, a second run makes no network call, staging unpacks the tars; an interrupted
archive download resumes; a generator absent from the archive is named, existing tars are kept, no
`_DONE`; too little space stops before any download; the probe reads a filled Validation as complete;
a fill tar damaged on Drive is rewritten on the next run instead of crashing the count (review of
PR #4). CI runs these tests with a tiny space estimate (the runner has about 8 GB free).

## Milestone 2, fix — GenImage generator names of the Kaggle mirror — 2026-11-12

First Colab run of `00c_data_download.ipynb` (12 Nov 2026): DiffSeg30k downloaded and verified
(SHA-256), SID-Set verified in place, GenImage Validation **failed**. Listing the Drive folder
showed the mirror's layout `Validation/GenImage/<Generator>/val/{ai,nature}` with only 5 of 8
generators (`ADM`, `BigGAN`, `Midjourney`, `stable_diffusion_v_1_5`, `wukong`). It also showed a
bug: the SD patterns did not accept `stable_diffusion_v_1_5` (underscore between `v` and `1`), and
generators were matched on the whole path, file names included, so SD v1.5's real images were
counted as unassigned. Fix: patterns accept `v_1_4` / `v_1_5`; generators are matched on folder
names only.

| Check | Result |
|-------|--------|
| `ruff check src tests` | All checks passed |
| `pytest` | 135 passed, 0 failed, 0 skipped (2 new; both fail on the previous code) |

New tests: the mirror's folder names give 8 generators and 0 unassigned images, and a file whose
name mentions another generator is counted by its folder; with the 5 generators present on Drive
the error names exactly GLIDE, SD v1.4 and VQDM as missing.

## Milestone 2, step 3 (SID-Set verified in place, option A) — 2026-11-12 — branch `claude/nice-curie-3tzxzr`

SID-Set is already on Drive (10,000 per class train, 2,000 per class validation, written by the
retired downloader on 7 Nov 2026). Decision of 12 Nov 2026: verify it in place instead of
downloading it again. New step `verify_sid_folder`; `stage("sidset")` copies the listed files to the
local disk (`storage.copy_files`, resumable, size-checked, space-checked). The probe now also reads
mask values and image/mask pairing for loose mask folders. The parquet download is kept as a tested
fallback (`hf_parquet_subset`).

| Check | Result |
|-------|--------|
| `ruff check src tests` | All checks passed |
| `pytest` | 133 passed, 0 failed, 0 skipped (125 before + 8: SID-Set verification failures (6), parquet fallback with staging, `copy_files`) |
| `repo_audit --history` | ok: 54 tracked files, 0 findings |
| Notebook dry runs (`00`, `00c`, then `00b`) | 3 passed |

New SID-Set tests: verified in place with no download and no repacking; each of these stops it
with no `_DONE`: a listed file missing, a tampered image without a mask, a mask on a real image,
a class below its cap, a label that disagrees with the folder (label map), a row pointing into
the other split's folder (review of PR #2: no validation image may enter training). `_DONE` now
records the step that produced the data, and `stage()` follows it, so data from the parquet
fallback is unpacked from its tar files (review of PR #2).

## Milestone 2, step 2 (data download: `ensure_data`) — 2026-11-12 — branch `claude/nice-curie-3tzxzr`

Code: `src/eviground/data/{storage,registry,sources,fake_sources,download}.py`, archive support in
`probe.py`, `notebooks/00c_data_download.ipynb`. Follows the storage rules of spec revision 45.
Network code (`sources.NetworkSources`) is not run in the sandbox; every test uses
`fake_sources.FakeSources`, which serves small synthetic zip, tar and parquet files through the
same interface.

### How to run

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -q
python -m eviground.utils.repo_audit --history
EVIGROUND_DRY_RUN=1 pytest -q --nbmake notebooks/00_setup_and_data.ipynb notebooks/00c_data_download.ipynb notebooks/00b_data_probe.ipynb
```

### Results (sandbox: Python 3.13.18, torch 2.15.0, pyarrow 26.0.1, huggingface_hub 2.4.0, CPU)

| Check | Result |
|-------|--------|
| `ruff check src tests` | All checks passed |
| `pytest` | 125 passed, 0 failed, 0 skipped (91 before + 12 storage + 21 download + 1 probe) |
| `repo_audit --history` | ok: 54 tracked files, 0 findings, 16 commits / 69 blobs scanned |
| Notebook dry runs (`00`, `00c`, then `00b`) | 3 passed |
| Downloads on Drive (Colab, CPU runtime) | pending: run `00c_data_download.ipynb` twice, then `00b_data_probe.ipynb` |

### What the new tests cover

| File | Tests | Covers |
|------|-------|--------|
| `tests/test_storage.py` | 12 | Space check message names the step, the disk and how much to free; zip and tar members read without extraction (directory entries ignored); tar shards are byte-reproducible, verified (names and sizes) before they appear, and leave nothing behind on a mismatch; unpacking resumes (skips complete files, redoes partial ones), checks space first and rejects `../` member names |
| `tests/test_download.py` | 21 | Full run on fake sources: GenImage Validation verified in place (8 generators, stated total; the old marker text kept); SD v1.4 subset = seeded 5 + 5 *training* images (never `val`) in 3 tar files with SHA-256 manifest, local archive deleted; DiffSeg30k zips byte-identical to the source, no loose files on Drive; SID-Set caps per class, masks only on tampered, no parquet on Drive. A second run makes no network call. Same seed → byte-identical subsets. Interrupted transfers resume from the partial file (each file transferred exactly twice) and no `_DONE` appears before verification. Shard-level resume: all shards present → no Kaggle download; one shard deleted → only it is rewritten. Too little space on Drive or on the local disk → stops before writing anything. Checksum mismatch → file removed, no `_DONE`. Incomplete Validation → no `_DONE`, original marker untouched. BR-Gen and Chameleon are never downloaded. Unpacking per session and its resume. Kaggle credentials: token → Bearer, legacy key → Basic, none → message naming both options, and no `_DONE` |
| `tests/test_probe.py` | 19 (was 18) | Archive contents listed per folder; DiffSeg30k mask format, mode, distinct values and image/mask pairing read from inside the zips; image statistics for archive members; `not verified` until `ensure_data` has checked a zip; card splits without a zip are `missing`; end-to-end: probe after `ensure_data` reports every item `present` |

## Milestone 2, step 1 (read-only data probe for CP1) — 2026-11-11 — branch `claude/nice-curie-3tzxzr`

Code: `src/eviground/data/imageinfo.py`, `src/eviground/data/probe.py`,
`make_fake_drive()` in `src/eviground/data/synthetic.py`, `notebooks/00b_data_probe.ipynb`.
The probe only reads `Paper 1/datasets/`; the Colab run writes `runs/checkpoints/cp1_probe*.json`.

### How to run

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -q
python -m eviground.utils.repo_audit --history
EVIGROUND_DRY_RUN=1 pytest -q --nbmake notebooks/00_setup_and_data.ipynb notebooks/00b_data_probe.ipynb
```

### Results (sandbox: Python 3.13.18, torch 2.15.0 from PyPI, CPU)

| Check | Result |
|-------|--------|
| `ruff check src tests` | All checks passed |
| `pytest` | 91 passed, 0 failed, 0 skipped (52 from Milestone 1 + 21 + 18 new) |
| `repo_audit --history` | ok: 45 tracked files, 0 findings, 11 commits / 52 blobs scanned |
| Notebook dry runs (`nbmake`, both notebooks) | 2 passed |
| Probe on Drive (Colab, CPU runtime) | pending: run `notebooks/00b_data_probe.ipynb` |

### What the 39 new tests cover

| File | Tests | Covers |
|------|-------|--------|
| `tests/test_imageinfo.py` | 21 | Format from the file bytes, not the extension (PNG, JPEG, WebP, BMP, TIFF, unknown); JPEG quality estimated exactly for libjpeg files at 30/75/90/95/96/100 and flagged as not exact for custom tables; chroma subsampling 4:4:4/4:2:2/4:2:0; unreadable and missing files reported, not raised; 8×8 blockiness about 1.0 for PNG and clearly higher for JPEG q20; blockiness follows the grid phase of a shifted crop |
| `tests/test_probe.py` | 18 | On a miniature, partially downloaded Drive: folder inventory; GenImage generators found and missing (3 of 8, no SD v1.4 train → `partial` / `missing`); per-folder format, JPEG quality, subsampling, size (<256 count) and blockiness; DiffSeg30k mask format, mode, distinct values, unedited masks, image/mask pairing; SID-Set counts against the 10k/2k caps; Chameleon folder counts equal the zip's; BR-Gen archive parts; the probe changes no file and is deterministic; no network call unless cards are requested; Hugging Face token sent only after a 401 and never stored; network failure recorded, not raised; card split sizes feed the present/missing assessment; after review of PR #1: a split named on the card but absent on Drive is reported `missing`, a generator folder without images does not count as found, a DiffSeg30k split with unpaired image/mask names is not `present`, and a GenImage subset without its `_DONE` marker is `partial` |

## Milestone 1 (environment) — 2026-11-11 — commit `45a9329`

### How to run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CI; Colab already has torch
pip install -e ".[dev]"
ruff check src tests
pytest -q
python -m eviground.utils.repo_audit --history
EVIGROUND_DRY_RUN=1 pytest -q --nbmake notebooks/00_setup_and_data.ipynb
```

### Results

| Check | Where | Result |
|-------|-------|--------|
| `ruff check src tests` | sandbox, Python 3.13.18 | All checks passed |
| `pytest -q` | sandbox, Python 3.13.18, torch 2.15.0 (CPU) | 52 passed, 0 failed, 0 skipped, 2.86 s |
| `repo_audit --history` | sandbox | ok: 38 tracked files, 5 commits and 36 blobs scanned, 0 findings |
| Notebook dry run (`nbmake`) | sandbox | 1 passed |
| GitHub Actions `ci`, Python 3.10 | run 42877556236 | success: lint, tests, audit, notebook dry run |
| GitHub Actions `ci`, Python 3.12 | run 42877556236 | success: lint, tests, audit, notebook dry run |
| Fresh Colab runtime (`notebooks/00_setup_and_data.ipynb`) | Colab CPU runtime, Python 3.13.18, torch 2.14.1, commit `dc6fdc2`, 2026-11-11 | PASS: 52 tests passed, audit ok, Drive mounted (record: Drive `Paper 1/runs/checkpoints/cp0_colab.json`) |

CI run: https://github.com/DHANUSHKUMMARI/Paper1/actions/runs/42877556236

### What the 52 tests cover

| File | Tests | Covers |
|------|-------|--------|
| `tests/test_env.py` | 11 | Paths from environment variables; never a real Drive outside Colab; dry-run override; missing secret names the secret; secrets removed from the environment after use, also on error; `session_info` complete and free of secret values |
| `tests/test_seed.py` | 15 | Seeds 42, 123, 2026 reproduce Python, NumPy and PyTorch numbers and layer initialisation; invalid seeds rejected; deterministic switches set; seeded generator |
| `tests/test_config.py` | 6 | `base.yaml`; `debug.yaml` composes and overrides `base`; overrides; no machine paths in configs; missing and circular configs; save and reload |
| `tests/test_synthetic_fixture.py` | 5 | 12 images per class at 128×128; masks only on edited images; edit lies exactly inside its mask; no duplicate images; same seed gives identical bytes |
| `tests/test_repo_hygiene.py` | 15 | No weights, archives, dataset images or oversized files tracked; no secrets in tracked files or in git history; `.gitignore` blocks data, checkpoints and secrets; required layout exists; the scanner detects planted tokens (also inside `.docx`) and flags a deliberately dirty repository |

### Limits of this sandbox (stated so nothing is assumed)

- No GPU and no access to Kaggle, Hugging Face or Google Drive files. Anything that touches the
  real datasets (CP1 onwards) or a GPU (CP2's GPU validation run, CP3 onwards) runs in Colab.
- `download.pytorch.org` is not reachable from the sandbox, so the local run used the default
  PyPI build of torch; CI uses the CPU build.
