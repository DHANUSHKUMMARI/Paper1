# Plan archive

Closed plan sections: merged PRs, finished runs and old decisions, kept as they were written. The working plan holds only open items. Newest archive block first.

## Archived 2026-12-08 10:40 UTC (plan state up to PR #104 merged and PR #105 opened)

The text below is the plan file as it stood, unedited, with its headings pushed down two levels.

### EviGround: plan to the end of the paper (Dhanush, 24 Nov 2026) — CP5 closed; PR #54 fixes now

#### 17e DONE (7 Dec, L4, main `75f11c0`): 6 of 6 blocks reproduce the main run exactly — WAIT for Dhanush's order
- Pilot s42 P2 MATCH (dIoU 0.0, count deltas 0, 0 differing images, pixel totals 0 of 2434 differ) → other five ran.
- Every block: dIoU 0.0, TP/FP/FN/TN deltas 0, 0 per-image differences, 0 pixel-total mismatches; P3 unseen_methods (4,800) also MATCH.
- Minutes / img/s: s42 p2 5.49 / 8.27; s42 p3 7.34 / 13.64; s123 p2 4.97 / 8.31; s123 p3 7.32 / 13.68; s2026 p2 4.97 / 8.32; s2026 p3 7.36 / 13.6.
- CSV SHA-256: s42_p2 `7b4df4e9…`, s42_p3 `2831c1ff…`, s123_p2 `74a433de…`, s123_p3 `f7428b5e…`, s2026_p2 `df88a227…`, s2026_p3 `153bf08d…`. Main-run files unchanged: 15. Result `runs/phase_c/phase_c_rescore_p2p3.json`.
- Compute: 0.6662 h wall; record 1.466 CU at 2.2/h; balance after 99.21 (balance before not given → ask; at the measured 2.74/h ≈ 1.83).
- **nb21 done on main 75f11c0 (7 Dec):** one code hash (src 4030c72…), L4 bf16; inputs incl. 6 rescore CSVs (hashes = 17e). P1 rows unchanged (0.8881 / 0.87105 / 0.7825 / 0.7754, same p/Holm/ECE). Pooled edited IoU [95% CI], P2 all 2,434 (pooled-checked): s42 0.5204 [0.5088, 0.5323], s123 0.5214 [0.5097, 0.5334], s2026 0.5180 [0.5064, 0.5297]. P3 unseen methods (4,800; per-image-checked, clustered by source): s42 0.3964 [0.3749, 0.4132], s123 0.3944 [0.3725, 0.4119], s2026 0.3706 [0.3499, 0.3872]; P3 all 6,000: 0.3889 [0.3674, 0.4058] / 0.3844 [0.3624, 0.4017] / 0.3606 [0.3401, 0.3770]. Point values = block files. nb20 running; balance before nb21 = 99.21.
- **nb20 done (7 Dec 23:08 UTC):** balance 99.21 → 99.16 (nb21 + nb20 = 0.05 CU by balance). Drive RESULTS.md id `12uXkpjPYborYQ8FPNP0Oz1KIs8t9xe5H`, 7,494 B, sha256 `e39f981a82fa…`. phase_c_test 92 values, 0 PENDING (was 40 / 2). C1 P2 row 0.5204 REPORTED (source `rescore_counts_s42_p2.csv`). Efficiency source now Drive-relative (fix confirmed); 12 of 28 PENDING = baseline timings. Only open matrix rows: ablation 5, P7 metrics.
- Finding (cosmetic, ask Dhanush, not in docs PR): phase_c_test source `runs/phase_c (blocks)` shows SHA-256 "PENDING" though its 6 values are not PENDING (several block files → no single hash). Fix option: list each block file with its hash. Needs a reporting PR + nb20 rerun.

##### Status 10:06 UTC 8 Dec: PR #104 green on `a3fe63f` (Graphify follow-ups pushed on Dhanush's word)
- 6 test jobs + SonarCloud success (0 new issues); mergeable clean.
- Pushed since the last status:
  - `857a235`: \VC cap in the manuscript test;
  - `0be6993`: figslot/tags allow whitespace before `{`; the \UV scan stops at `\end{thebibliography}`;
  - `a3fe63f`: TESTING line.
- On leaving plan mode:
  1. Resolve threads 4838789340, 4838789349, 4838789359, one call each: `gh api -X POST repos/DHANUSHKUMMARI/Paper1/pulls/104/ccr/comments/<id>/resolve`.
  2. Delete check-in `trig_01FvTr3HgAEE3F9ZLm4RCKHq` (10:44).
  3. Tell Dhanush #104 is ready to merge.

##### Status 09:25 UTC 8 Dec: PR #104 (manuscript v2 port, head `c575604`) green
- 6 test jobs + SonarCloud success (0 new issues); mergeable clean.
- The three review fixes were pushed on Dhanush's word ("push all three fixes to 104"):
  - Graphify P2: `\UV` counted in the bibliography only;
  - Graphify P3: the manuscript test asserts that any tag left fails the verdict;
  - Codex P2: the verifier wording in the introduction.
- Replies are posted on all three threads; the threads are still unresolved.
- On leaving plan mode:
  1. Resolve the threads, one call each: `gh api -X POST repos/DHANUSHKUMMARI/Paper1/pulls/104/ccr/comments/{4838281499,4838281510,4838286804}/resolve`.
  2. Delete check-in `trig_01FumtvcnxwJ62DB3jbsK1Fo` (10:03).
  3. Tell Dhanush #104 is ready to merge.
- After the merge: re-sync the branch to main. Then wait on Dhanush (tranche caps, human study/ethics, v2 decision).

##### NOW (8 Dec 08:50): #103 MERGED, branch synced to main c80a659 → manuscript v2 port PR
- Dhanush's choices: (1) keep main's v3.1 preamble ([pdflatex,sn-mathphys-num]) + add v2's array pkg, \UV, \figslot, \pedit macros; (2) v2's bibliography b1–b50 with \UV kept; extend reporting/integrity.py TAGS to count UV and figslot (+test); (3) any v2 number not traceable to a result file/table → wrap in \VC{...} and list in PR body (known suspects: Grad-CAM++ SSIM 0.376, token deletion 0.435/0.503 vs 0.569, Spearman 0.13, 30-report read 7 unsupported).
- Source v2: /root/.claude/uploads/d56e2aef-4c2a-5b25-a13a-a24272263c08/e6a744a1-eviground_manuscript_v2.tex (538 lines). Every number gets `% source[...]: <file/key>`; keep \PENDING/\CITE/\VC. Run integrity check locally (nb25 tables). Own docs PR; checks; subscribe; send_later.

##### Status 08:10 UTC 8 Dec: PR #103 (docs: RESULTS.md from nb20 on 0f658ba, head `996fbd9`) green
- 6 test jobs + SonarCloud (0 new issues) + Graphify success; Codex no findings; 0 threads; mergeable clean.
- On leaving plan mode: delete check-in `trig_01S3vxYitXdXsgLzBs2QRTgs` (08:48); tell Dhanush #103 is ready to merge.
- After merge: re-sync branch to main; then manuscript v2 port PR (own docs PR; `% source` per number; `\PENDING`/`\CITE` kept; nb25 integrity check locally).

##### DONE (8 Dec): nb20 rerun on main `0f658ba` done (CPU; balance 99.16 → 99.14 = 0.02 CU) → docs PR
- Drive RESULTS.md (id `12uXkpjPYborYQ8FPNP0Oz1KIs8t9xe5H`, 8,430 B, sha256 `ab7513630353e5e0…`, generated 07:48:49 UTC, commit 0f658ba), read-only check:
  - Matrix "Value [95% CI]": C1 P1 `0.7825 [0.7790, 0.7861]`; C1 P2 `0.5204 [0.5088, 0.5323]`; no CI-rule row bare.
  - Seed rows list 3 block files each with its own SHA-256 (no PENDING).
  - Table counts as Dhanush's printout; only PENDING = efficiency 12 of 28 (baseline timings).
- Steps:
  1. Branch already at main `0f658ba`. `docs/RESULTS.md` ← the Drive bytes unedited (copy the saved blob; verify sha256 `ab75136…`).
  2. `docs/TESTING.md` entry "Notebook 20 rerun after #102 (matrix CIs, per-file hashes) — 2026-12-08": the values above, table counts, compute.
  3. `docs/EXPERIMENT_LOG.md` ledger row: nb20 CPU, 0.02 CU by balance (99.16 → 99.14).
  4. Checks once (ruff, pytest, audit --history, 14 dry runs); commit (trailers); push; PR "Docs: RESULTS.md from notebook 20 on 0f658ba (matrix CIs, per-file seed hashes)"; subscribe; send_later ~50 min.
- Then: manuscript v2 port PR (own docs PR).

##### Status 07:20 UTC 8 Dec: PR #102 green on `8ec82bb` (6 test jobs, SonarCloud 0 issues after S9073 fix, Graphify, Codex no findings; mergeable clean; check-in deleted)
- Nothing to execute: Dhanush merges #102. After merge: re-sync branch; he runs nb20 on CPU once (send balance before/after); I read RESULTS.md from Drive → docs PR (RESULTS.md + TESTING + ledger). Then manuscript v2 port PR.

##### DONE (8 Dec 06:54 UTC): #101 MERGED → open the matrix-CI reporting PR
1. `git fetch origin main && git checkout -B claude/nice-curie-3tzxzr origin/main`; `git cherry-pick 112f910` (from `local/matrix-ci`); resolve TESTING.md conflict if any (keep both entries).
2. Full checks once: `ruff check src tests reporting`; `python -m pytest -p no:warnings -o addopts="" -q` (expect 748); `python -m eviguard.utils.repo_audit --history` → `python -m eviground.utils.repo_audit --history`; 14 nbmake dry runs (EVIGROUND_DRY_RUN=1, from notebooks/). Put the results in the TESTING checks line (amend nothing; new commit if the line changes).
3. `git push -u origin claude/nice-curie-3tzxzr`; open PR "Reporting: matrix values with 95% CI; per-file hashes for seed rows" (body: what, why = Codex P2 on #101 + Dhanush's order, tests, checks, "then nb20 CPU rerun once, then docs PR copying RESULTS.md"; footer). Subscribe; send_later ~50 min.
4. Tell Dhanush: PR open; after it merges he reruns nb20 on CPU (~0.02 CU) and sends the balance.

##### Status 8 Dec: #101 green (CI 8/8 + SonarCloud, mergeable clean), Codex P2 replied + resolved, check-in deleted → Dhanush merges
- Dhanush's order: #101 merge as is; matrix CI fix in a reporting PR. Committed locally `112f910` on `local/matrix-ci` (on top of #101's head):
  results_md prints `est [lo, hi]` or `[CI PENDING]` for `*_estimate` rows (never computed there); seed rows list block files + SHA-256s; tests (3 new); TESTING entry. Efficiency Drive-relative fix already on main (#100). Targeted tests 49 pass; nb20/21 dry runs pass.
- After #101 merges: re-sync branch to main, cherry-pick `112f910`, full checks (ruff, pytest, audit, 14 dry runs), push, PR, subscribe, check-in. Then Dhanush runs nb20 on CPU once; docs PR copies RESULTS.md. Then manuscript v2 PR.

##### Docs PR now (docs only; branch at main 75f11c0)
1. `docs/RESULTS.md` ← Drive bytes unedited; verify sha256 e39f981a….
2. `docs/TESTING.md` entry "17e P2/P3 rescore and notebooks 21, 20 on main 75f11c0 — 2026-12-07": 17e all numbers above (6/6 MATCH, minutes, CSV hashes, 0.6662 h, 1.466 CU at 2.2/h, balance after 99.21); nb21 P2/P3 CIs table; nb20 outputs.
3. `docs/EXPERIMENT_LOG.md` ledger: 17e L4 0.6662 h, balance before not given → by rate 1.466 (2.2/h) / ≈1.83 (2.74/h), after 99.21; nb21+nb20 CPU 0.05 by balance (99.21 → 99.16).
4. Checks once (ruff, pytest, audit --history, 14 dry runs); commit; push; PR; subscribe; check-in ~50 min.

- Dhanush asked for nb21/nb20 links (answer only; main `75f11c0` has the rescore-aware 21 and 20). After his run: read Drive outputs, report P2/P3 CIs, then docs PR.
- Next, only on Dhanush's order: nb21 then nb20 on CPU (P2/P3 CIs should leave PENDING); docs PR (RESULTS.md, TESTING, ledger rows incl. 17e); manuscript v2 port PR.

#### Status 19:08 UTC 7 Dec: PR #100 (P2/P3 rescore, head `300b36d`) green
- 6 test jobs + SonarCloud success; open, mergeable clean; 3 threads unresolved (all fixed and replied).
- On leaving plan mode:
  1. Resolve threads: `gh api -X POST repos/DHANUSHKUMMARI/Paper1/pulls/100/ccr/comments/{4830028118,4830252761,4830252735}/resolve` (one call each).
  2. Delete check-in `trig_016QR1b2PYnAZL7D8971j5Gt` if still pending.
  3. Tell Dhanush #100 is ready to merge. After merge: re-sync branch; he runs 17e on an L4 (set CU_BALANCE_START; Run all; send cell 6 printout + balance after; pilot ≈ 0.8 real CU, full ≈ 2.65, cap 3.0). Then the manuscript v2 docs PR.

#### NOW (7 Dec): P2/P3 rescore PR (Dhanush: "carefully and with no errors; check the code before giving")

##### Context
Phase C main run saved only pooled P2/P3 metrics → pooled-IoU CIs PENDING (ANALYSIS_PLAN §2). Notebook 17e rescores the same 3 unified checkpoints on the same tars with the main run's code path and writes per-image counts; used only if they reproduce the main block exactly (same images, |ΔIoU| ≤ 1e-12), else PENDING. No rule/gate/threshold change.

##### Done (uncommitted, branch at main `fc27eb2`; targeted tests pass)
- `src/eviground/eval/rescore.py` + `tests/test_rescore.py` (5 tests).
- `reporting/phase_c_stats.py` pixel CIs (9 ordered checks), `tables._pixel_rows` (54 rows), `results_md` C1 P2 row; registry/tables tests.
- Generator `…/scratchpad/make_nb17e.py` written. Read-only checks against src done: `run_block` adds `csv_sha256` to the returned result and reuses on equal provenance; `pixel_summary` counts only records with masks (= `p3_rows` filter); `stats._unit` gives "cluster"; `registry.is_pending`, `phasec._json_default` exist.

##### Dhanush's review (7 Dec): approved with 7 changes — the steps below include them

###### Item 2 findings (read-only, done now)
- Main run's code: src tree `4030c72…` = commit `13b239c` (#75, 1 Dec). `git diff 13b239c origin/main -- src` touches only `eval/phasec.py` and `eval/p6data.py`. No change in `tiled.py` (thresholding, `mask_record`, `pooled`), `data/tiles.py` (tiling, `TILE_BATCH = 32`), `testsets.py`, `runner.py` (`diagnosis_pass`, `p2_summary`, `joint_predictor`), models, or `diffseg_mask.py`.
- `phasec.py` changes: `run_block` adds `csv_sha256` (bookkeeping); `mask_audit` (new, not on the P2/P3 path); `item_from_row` now resizes a mask whose size differs from its image (the P3b fix; SID-Set flagging only for `sidset*` sources); `p3b_summary` split. `pixel_summary` / `p3_summary` / `score` / `prefetch` unchanged.
- **Does the P3b fix touch P3?** Only when a mask's size differs from its image. In the main run such a mask would have crashed `mask_record` (exactly how P3b failed); all six P2/P3 blocks finished, so every P2/P3 mask already matched → the resize branch never fires → P2 and P3 can reproduce exactly. (Proof by construction; the pilot confirms it.) `p6data.align_item` is a refactor of `_aligned` with the same rule.
- Main-run settings to copy in 17e: predictor = `runner.joint_predictor(model, None, DEVICE)` (no probe for P2/P3); `PREFETCH = {'workers': 6, 'depth': 64}` (order-preserving); `TILE_BATCH = 32` from src; `runner.set_amp_dtype` from `phasec.gpu_setup('L4', …)` → bf16; L4 asserted; cuDNN: the main notebook never called `seed_everything` outside the dry run, so PyTorch defaults (benchmark False, deterministic False) — 17e sets nothing either (and asserts `torch.backends.cudnn.benchmark is False` before scoring, printing both flags). Checkpoint SHA-256s are asserted equal to each main block's `_provenance.checkpoints`.
- Main blocks store pooled ratios (`iou_edited`, `f1_pooled`, `pixel_acc`, `fp_share_of_pixels`, `fn_share_of_edited`), not raw TP/FP/FN. Main-run CSVs give image ids: `p2_unified_s{seed}_seed42.csv` (uid, base_type, labels) and `p3_unified_s{seed}_seed42.csv` (uid + per-image `px_*` metrics).

###### Steps
1. **Code (`rescore.py`, tests):** `reproduce` also checks (a) the same uid set as the main-run CSV (ids read from that CSV; P2 labels compared per image; P3 per-image `px_iou` compared, differing-image count reported), (b) every pooled ratio above to 1e-12, (c) TP/FP/FN/TN: the main run's integers recovered from its ratios and the total pixels (`fp = fp_share·N`, `fn = fn_share·(tp+fn)`, `tp` from IoU) must equal the rescore sums exactly. A `diff_report` gives dIoU, count deltas and the number of differing images. Tests for each mismatch kind.
2. **Notebook 17e (generator):**
   - Staging: `testcache.stage` wrapped in up to 3 tries (Drive `OSError` → remount check, wait, retry); the tar SHA-256 verified before use (stage already checks it; printed); `staged <block>: n rows, sha …` per block; a dropped mount after 3 tries raises before any GPU cell (fail fast). Both tars staged in the cell before the blocks.
   - **Pilot:** block `rescore_s42_p2` runs first; full check prints MATCH or the diff report. Not exact → stop: no more blocks, CIs stay PENDING, record + finish + release. Exact → the other five blocks in the same session.
   - Settings check cell prints and asserts the item-2 settings.
   - Dry run: the pilot passes; a second dry pass with a tampered main block stops after the pilot (no other block file written).
3. **Efficiency path fix (folded in):** `tables._block_row` writes the source relative to the Drive root (`runs/phase_c/block_timings.json`), as other rows do; test in `tests/test_reporting_tables.py`. RESULTS.md not copied now; nb20 reruns once after the rescore.
4. **`docs/ANALYSIS_PLAN.md` amendment "7 Dec 2026":** rescore rule, the pilot and stop rule, the fallback (CIs stay PENDING; no tolerance relaxed later), the main code hash and the item-2 diff — written in this PR, before any run. `docs/TESTING.md` entry (diff findings, CU estimates, checks).
5. Metadata test (17e asks for an L4) + CI dry-run step; full checks once (ruff, pytest, audit, 14 dry runs incl. 17e).
6. Commit, push, PR, subscribe, check-in.
7. **CU (estimates, at 2.74 real CU/h measured):**
   - Pilot alone: set-up + model load ≈ 8 min, p2 tar staging (1.69 GB) ≈ 2 min, s42 P2 scoring 6.4 min (main run) ≈ 17 min → **≈ 0.8 real CU** (stops here if no match).
   - Full run: scoring 6.4+9.1+5.7+8.4+4.9+7.4 = 41.9 min, both tars (4.4 GB) ≈ 5 min, 3 model loads ≈ 3 min, set-up ≈ 8 min ≈ 58 min → **≈ 2.65 real CU**; cap 3.0 real (2.4 counted) stands; the between-block check stops cleanly before passing it.
8. **Then, separate docs PR (after the rescore PR merges, one PR per change):** port `eviground_manuscript_v2.tex` (uploaded, 537 lines) into `paper/eviground_manuscript.tex` — read it fully first, keep every number traced (`% source` comments), `\PENDING`/`\CITE` markers intact, run notebook 25's integrity check locally; report anything in v2 that has no source.
9. After the run: nb21 and nb20 on CPU once, then a docs PR (RESULTS.md, TESTING, ledger).

#### NOW (7 Dec ~16:45 UTC): notebook 20 done on main `84f2f56` → docs PR (RESULTS.md + TESTING + ledger)

##### Read from Drive (read-only)
- `RESULTS.md` (16:33:43 UTC, 6,834 B, sha256 `08980f48c416…`): matrix unchanged vs 4 Dec (C1 0.7825, Holm 2.59e-44; CP4 FAIL; CP6 crit 1 PASS, crit 2 FAIL; CP5 val FAIL, token deletion both PASS; CP8 drop FAIL; P2 CIs, ablation 5, P7 PENDING). New sections: verifier, risk_coverage, efficiency (12 of 28 PENDING = baselines). phase_c_test PENDING 2 of 40 unchanged.
- `efficiency_flops.json`: 165.511734272 GFLOPs per 256 tile (semantic 155.87 G, fusion 6.46 G, decoder 2.15 G, trace 0.99 G); params 322,706,209 total / 19,526,433 trainable (= timings block); config base, commit 84f2f56.
- Efficiency rows: unified 123.7 tiles/s, detection 123.5; P1 86.96 img/s; peak 2.007 / 2.009 GB; batch 32; L4 bf16.
- Risk-coverage AURC (P1 test): unified raw 0.0297 vs probe 0.0392; harm 0.0393 vs 0.0561; detection raw 0.0669 vs probe 0.1079; harm 0.0731 vs 0.1215. Accuracy at 50% coverage: detection 0.9748 vs probe 0.8933; unified 0.9842 vs 0.9672. Diagnostic only.
- Verifier: region HR-GT first pass → final: P6 0.1673 → 0.1614; P6_mllm 0.1404 → 0.1309; verdict HR-GT unchanged (0.1839 / 0.1811).
- nb20 compute record 0.2699 h, 0.022 CU by rate (balances null). nb21: no record read yet.

##### Finding (small reporting bug)
- Efficiency rows from the timings block show the absolute Colab path `/content/drive/MyDrive/Paper 1/runs/phase_c/block_timings.json` as source (from `registry.phase_c_blocks` `_file`); all other rows are Drive-relative. Fix: `tables._block_row` writes the path relative to the Drive root (as `phase_c` rows already show `runs/phase_c (blocks)`), plus a test. Needs a nb20 rerun (≈0.02 CU) to change RESULTS. Ask Dhanush: fix now (then rerun 20 and copy RESULTS after) or copy RESULTS now and fix later.

##### Docs PR (after his answer)
1. `docs/RESULTS.md` ← Drive bytes unedited (sha256 `08980f48c416…`).
2. `docs/TESTING.md`: "Notebooks 21 and 20 run on main 84f2f56 — 2026-12-07": the 98 fix, numbers above, compute.
3. `docs/EXPERIMENT_LOG.md`: ledger rows nb21 + nb20 (CPU; by balance if given, else by rate stated).
4. Checks once; commit; push; PR; subscribe; check-in.

#### Status 16:13 UTC 7 Dec: PR #98 (nb20 HF cache fix, head `093110c`) green
- 6 test jobs + SonarCloud success, Codex no findings, 0 threads, mergeable clean.
- On leaving plan mode: delete check-in `trig_01QUUQRd6mJqAWSzfFwYXA6s` (16:50); tell Dhanush #98 is ready to merge, then rerun notebook 20 on CPU (link), send balance + last lines (also nb21's).

#### Earlier (7 Dec ~14:30 UTC): notebook 20 cell 4 fails — `SafetensorError: header too large` (PR #97 merged; nb21 done)

##### Cause (my bug, PR #97)
- Cell 4 (FLOPs) sets `model.semantic.cache_dir = paths.cache / 'hf'`, i.e. **Google Drive**. Drive cannot store Hugging Face's cache symlinks: it saves each link as a small text file (the warning already in `semantic.verified_snapshot`).
- `verified_snapshot` hashes the real blob (passes), then `CLIPVisionModel.from_pretrained(snapshot)` opens `snapshot/model.safetensors`, which on Drive is the link-text file → safetensors reads garbage as the header length → "header too large".
- Notebooks 05/06 already avoid this: `HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')`. I didn't copy that rule into notebook 20. The dry run uses the tiny model (no download), so CI couldn't catch it.

##### Fix (small PR; reporting notebook only, no src/ change)
- `make_nb20.py` cell 4: `HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')`; pass `model.semantic.cache_dir={HF_CACHE}` (same line as notebook 06). Comment: Drive cannot hold HF's symlinks.
- Test in `tests/test_notebook_gpu_metadata.py` (or the reporting notebook test): notebook 20's source uses `/content/hf_cache` outside the dry run and never `paths.cache / 'hf'` unguarded.
- `docs/TESTING.md`: entry (the error, cause, fix).
- Checks once: ruff, full pytest, audit --history, 13 dry runs. Commit, push, PR, subscribe, check-in ~50 min.

##### For Dhanush now
- No compute lost beyond the download; notebook 21's outputs stand (send its last lines + balance).
- After the fix merges: open notebook 20 fresh, CPU runtime, Run all. Optional cleanup: delete Drive folder `Paper 1/cache/hf` (the broken link-text cache, ~1.7 GB; not used again).
- Workaround without waiting for the PR (if he wants): in the open Colab session add a cell before cell 4 — not recommended; the fix is one line and keeps the run reproducible from main.

#### PR #97 merged (14:02 UTC); branch re-synced to `87a08db`

#### Earlier (7 Dec 13:57 UTC): PR #97 green on `d6e8db8` (Codex P2 fix pushed on Dhanush's word)
- 6 test jobs + SonarCloud success (0 new issues); mergeable clean. One thread open: Codex P2 4826025443 (fixed, replied 4826181851).
- On leaving plan mode:
  1. `gh api -X POST repos/DHANUSHKUMMARI/Paper1/pulls/97/ccr/comments/4826025443/resolve`
  2. Delete check-in `trig_01QB53zj2N3u8TfQKdPyAXze` (14:17) — PR is green.
  3. Tell Dhanush #97 is ready to merge. After merge: re-sync branch; he reruns nb21 then nb20 on CPU (≈0.05 CU); then a docs PR copies RESULTS.md.
- Still waiting on Dhanush: written tranche caps (rescore 3.0, T1 17.6, T2 11.4, T3 11.4; T4 L_att 10.3 separate), the v2 .tex file location.

#### NOW (7 Dec 12:45 UTC): add AIDE's confirmed hash to PR #96 (still open, clean, green on `027c68c`)

##### Context
AIDE download via gdown hit Drive's quota lock (attempt 12:2x UTC: 0.0121 h, 0.0010 CU by rate; balance after 101.12). Dhanush made a Drive copy and the hash cell succeeded: `AIDE/sd14_train.pth` 3,592,077,976 B, SHA-256 `382a50d199541db79d4bb4f3b1647e69289dff3e88eb2d6907081f6f12f91989`, source id `1JYD1QO62wHwrvh2MVWS1GPjV314WsHcx`, copied via Drive "Make a copy", 12:39:42 UTC; hash run 0.0238 h, 0.0019 CU by rate. #96 is not merged, so this goes on #96 (one small docs commit) rather than a follow-up PR.

##### Changes (docs only)
- `docs/COMPUTE_PLAN.md` "Weights confirmed" table: AIDE row → `sd14_train.pth` | 3,592,077,976 | full SHA-256 (note: obtained via a Drive copy; gdown quota-blocked). Baseline table AIDE "Use here": drop "download pending".
- `docs/TESTING.md` (#96 entry): AIDE lines — failed gdown attempt (quota lock; 0.0010 CU by rate) and the copy + hash run (0.0019 CU by rate); balance 101.12 after the failed attempt, before-value not given; total weights work ≈ 0.0034 CU by rate. Checks line updated.
- Checks once (ruff, pytest, audit --history, 13 dry runs) → commit with trailers → push → update PR body line ("AIDE hash pending" → confirmed) → `send_later` ~50 min → when green tell Dhanush #96 is ready to merge.

#### Status 7 Dec 12:07 UTC (after restart): ready to execute the #96 revision below
- Notifications read (0 left): CI check suites on `ad01c28` completed (none failed); check-in `trig_01GZcts7Qjq7MKmbZo26nm2K` fired (one-shot, nothing to delete). #96 not ready to merge: Codex P2 thread 4806302853 still open → the fix below.
- `weights_record.json` read from Drive (id `1BV2ebQvisb96kr-F3zaqR_GDUAECJwkR`, 2,740 B, 21:40:01 UTC 4 Dec); matches the printout; errors {}; wall 0.0061 h, 0.0005 CU by rate. Full SHA-256 for the "Weights confirmed" table:
  - NPR `NPR_GenImage_sdv4.pth` 5,842,385 B `9bc961e7d643581aa0ea879cbd322dcc2e543877568a43d2f6cdb92906379015`
  - NPR `opt.txt` 2,695 B `f23d97cdc4149144f191b95af6d9952fc1baec7c1add3fcd026d851eba844d27`
  - NPR `log.log` 2,758 B `559fe56f087397519b16446d86758fdaea2e3a50fdcd513d562f2da4730c5231`
  - NPR train tfevents 1,115 B `b45a6f8b69d98456bf808f495233d7acb4454b86396cc579c2887a057cc96524`; val tfevents 128 B `47f4d579f7798317879b6ab2654cd06f3c1b140c3e3e4d38c18a880f85078469`
  - TruFor `TruFor_weights.zip` 260,878,690 B `953f1f7eda0dd2c5ece322ae9c185ba1079c1265aa5fdf319ef5a20604d206d8` (members `weights/trufor.pth.tar`)
  - UnivFD `fc_weights.pth` 4,083 B `477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847`
  - AIDE listed only: `GenImage_train.pth`, `progan_train.pth`, `sd14_train.pth` (not downloaded).
- Execute: edits below → full checks → commit (trailers) → push → reply on 4806302853 → PR body → `send_later` ~50 min → resolve after CI green → tell Dhanush (AIDE_PATTERN rerun, T1 16.0 / cap 17.6, still no GPU without written cap approval).

#### NOW (21:45 UTC 4 Dec): PR #96 Codex P2 — follow the spec for NPR/AIDE on P1 raw (Dhanush chose "Published for P1 raw")

##### Context
Codex P2 (comment 4806302853, `docs/COMPUTE_PLAN.md:45`): `RESEARCH_SPEC.md` "Baselines" says detection baselines use their published GenImage SD v1.4 numbers and run released weights only where no such number exists. NPR publishes 90.1 / 96.9 on GenImage, so a P1-raw re-run breaks the protocol. Dhanush chose: P1 raw uses the published numbers; released weights are run only on P1 harmonized and P4 (no published numbers), labelled zero-shot. SonarCloud passed on #96; CI tests were still running.

##### Changes (docs only, on #96)
- `docs/COMPUTE_PLAN.md`, T1-b row: "NPR and AIDE: published GenImage SD v1.4 numbers for P1 raw (spec rule); their released SD v1.4 weights run only on P1 harmonized and P4, labelled zero-shot (AIDE only if its folder holds an SD v1.4 checkpoint; otherwise NPR alone, −0.9 CU), ≈ 0.32 h each | 1.8".
  - Estimate basis, stated in the row or a note: the old 0.45 h covered P1 raw 20k + the extra 10k harmonized generated + P4 5k ≈ 35k image passes; harmonized alone still needs the 10k real images, so it is 20k + P4 5k = 25k → 0.45 × 25/35 ≈ 0.32 h; 2 × 0.32 × 2.74 = 1.75 → 1.8 CU.
- Totals: Tranche 1 16.7 → **16.0**, cap 18.4 → **17.6**; header line, the T1 total row, the Totals table (T1 16.0 / 17.6; T1+T2 26.3 / 29.0; all three 36.6 / 40.4). Stage 1 alone unchanged (11.1).
- Baseline table "Use here" column: NPR/AIDE → "published numbers for P1 raw; run on P1 harmonized and P4 (T1-b)".
- `docs/TESTING.md` entry for this PR: a line for the Codex P2 fix with the new totals; check results updated.
- Checks once (ruff, pytest, audit --history, 13 dry runs); commit with trailers; push; reply on thread 4806302853 (fix pushed; spec rule followed; numbers); resolve it after CI is green; update the PR body (totals).
- Keep check-in `trig_01GZcts7Qjq7MKmbZo26nm2K` (22:27).

##### Colab weights cell
No change: the cell still downloads NPR and AIDE weights (needed for the harmonized and P4 runs).

##### Weights cell run 1 (Dhanush, 4 Dec; CPU; 0.0061 h, 0.0005 CU by rate; errors none)
- NPR folder: 5 files, incl. `NPR_GenImage_sdv4.pth` 5,842,385 B (sha256 `9bc961e7d643…`), `opt.txt`, `log.log`, 2 tfevents.
- AIDE folder (listed only, `AIDE_PATTERN = None`): `GenImage_train.pth`, `progan_train.pth`, `sd14_train.pth` → **an SD v1.4 checkpoint exists, so AIDE stays in T1-b** (no −0.9 fallback).
- TruFor `TruFor_weights.zip` 260,878,690 B (`953f1f7eda0d…`); UnivFD `fc_weights.pth` 4,083 B (`477100745713…`).
- Record: Drive `Paper 1/runs/baselines/weights_record.json`.

##### Folded into this #96 push (same commit)
- Read `weights_record.json` from Drive (read-only) for the full SHA-256s; add a "Weights confirmed (4 Dec, Colab)" table to the baseline-check section (file, bytes, full SHA-256); replace "links confirmed in Colab: PENDING" with the record path; AIDE row: "SD v1.4 checkpoint `sd14_train.pth` present; download pending".
- T1-b row: drop the "AIDE only if…" clause → "AIDE `sd14_train.pth` (confirmed in its folder)". Totals as above (16.0 / 17.6).
- TESTING entry: the weights run (0.0005 CU by rate; balance before/after asked).
- Tell Dhanush: rerun the cell with `AIDE_PATTERN = r'^sd14_train\.pth$'` (only that file; `GenImage_train.pth` is not used — its training set is not stated as SD v1.4 only, check AIDE's README before any use); send the printout + balance before/after; I then add AIDE's hash in a follow-up.

#### Earlier (4 Dec, after "check baselines"): revise Tranche 1 baselines + a CPU Colab cell to fetch and hash the weights

##### Context
The 0-CU check (READMEs and licenses, read 4 Dec) found: NPR has a GenImage SD v1.4 checkpoint (Google Drive folder `1_mD17F94xMbJqEAsWRW1gVsZ5db6YamI`); AIDE has a checkpoint folder (`1qx76UFvDpgCxaPLBCmsA2WY-SSzeJrd4`, MIT), contents unknown; UnivFD (MIT) and FatFormer (Apache 2.0) only have ProGAN-trained weights; TruFor weights are a zip from grip.unina.it (non-commercial licence); NFA-ViT's weights are on Baidu and trained on BR-Gen (= our P3). The sandbox proxy blocks Google Drive and grip.unina.it, so the links are unconfirmed. `docs/COMPUTE_PLAN.md` Tranche 1 still says "UnivFD and one recent detector (AIDE or FatFormer)". No GPU run until a tranche cap is approved in writing.

##### 1. Docs PR (docs only; branch `claude/nice-curie-3tzxzr`, already at main `78af562`)
- `docs/COMPUTE_PLAN.md`, Tranche 1 row "UnivFD and one recent detector …" → "**NPR and AIDE**, released GenImage SD v1.4 weights (AIDE only if its folder holds an SD v1.4 checkpoint; else NPR alone, −1.25 CU), on P1 raw + harmonized and P4, ≈ 0.45 h each | 2.5". Totals unchanged (16.7 / cap 18.4) since the line keeps 2 detectors at the same estimate.
- Same file, "Not run" bullet: UnivFD and FatFormer → published numbers only (their public weights are ProGAN-trained; labelled "published, not re-run"); NFA-ViT not run on P3 because its released weights are trained on BR-Gen (our P3), and download is Baidu-only.
- "Code needed" bullet: wrappers for NPR, AIDE and TruFor (not UnivFD).
- New short section "Baseline weights check (4 Dec 2026)": the table from the check (code, weights, training data, licence, use), with the source repo URLs, plus "links confirmed in Colab: PENDING (`runs/baselines/weights_record.json`)".
- `docs/TESTING.md`: entry "Baseline availability check — 2026-12-04" (0 CU; what was read; proxy-blocked links). Ledger unchanged (0 CU).
- Checks once (ruff, pytest, audit --history, 13 dry runs) logged; commit with trailers; push; PR; subscribe; send_later ~50 min.

##### 2. Colab cell (given in chat, not committed; CPU runtime; ≈ 0.01–0.05 CU estimate; no token, no repo clone)
Standalone, one cell. Writes only to Drive `Paper 1/runs/baselines/weights/` and `Paper 1/runs/baselines/weights_record.json`.
- `drive.mount`; `pip install -q gdown`.
- Settings: `AIDE_PATTERN = None` (first run: list AIDE's folder only; after Dhanush sends the listing, set a name pattern to download the SD v1.4 checkpoint).
- Sources:
  - NPR: `gdown.download_folder(<NPR folder>)` → all files.
  - AIDE: `gdown.download_folder(<AIDE folder>, skip_download=True)` → print names/ids; download only files matching `AIDE_PATTERN`.
  - TruFor: `https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip` via `urllib` (streamed), kept as the zip plus its member list.
  - UnivFD: `fc_weights.pth` from the repo (4,083 bytes per the sandbox HEAD) — kept for the record even though not run.
- For each file: size, SHA-256 (streamed, 8 MB chunks), source URL, UTC time; a file already on Drive with a matching record is not downloaded again. Any failure is recorded per source (error text) and the cell continues.
- Prints a summary table and the record path; `CU`: wall time × 0.08.
- After the run: Dhanush sends the printout; I read `weights_record.json` from Drive, report, and add the confirmed hashes to the docs PR (or a follow-up).

##### Not in this step
Baseline wrapper code and notebooks (batched PR, only after a tranche cap is approved). No GPU.

#### Status 21:10 UTC 4 Dec: PR #95 (docs: nb20 rerun) green on `a5d1d79`
- 6 test jobs + SonarCloud success, 0 unresolved threads (Codex P2 balance wording fixed in `a5d1d79`, resolved), mergeable clean.
- On leaving plan mode: delete check-in `trig_01N41oPBggLtQ7exevV9gAoa` (21:30); tell Dhanush #95 is ready to merge; after merge re-sync branch.
- Open with Dhanush: "check baselines" (0-CU check of UnivFD/NPR/FatFormer/AIDE/TruFor/NFA-ViT code+weights); Tranche 1 cap approval; human study keep/drop (lead + KL ethics).

#### Notebook 20 rerun on main `d150c0d` (4 Dec 20:22 UTC; CPU; 0.2386 h; 0.019 CU by rate; balance 1.13 → 1.13 unchanged)
- Drive RESULTS.md (id `12uXkpjPYborYQ8FPNP0Oz1KIs8t9xe5H`, 5,664 B): C1 Holm now "2.59e-44" (was "0.0000"); all other rows, sources, SHA-256s and "PENDING values: 2 of 40" unchanged.
- Docs-only PR:
  1. `docs/RESULTS.md` ← raw bytes from Drive (download_file_content → base64 decode), unedited; record SHA-256.
  2. `docs/TESTING.md`: entry "Notebook 20 rerun on main d150c0d — 2026-12-04" (the one change, compute).
  3. `docs/EXPERIMENT_LOG.md`: ledger row nb20 rerun CPU 0.2386 h, record 0.019 CU by rate, balance unchanged 1.13 (below display resolution); cap line balance stays 1.13.
  4. Checks once (ruff, pytest, audit --history, 13 dry runs) logged; commit with trailers; push; PR; subscribe; send_later ~50 min.

#### Status 19:58 UTC 4 Dec: PR #94 green on `0b305a2` (docs nb21+nb20 + fmt_float fix)
- 6 test jobs + SonarCloud success, mergeable clean. One thread (Codex P2, 0.0000 p-value) addressed in `0b305a2`, still unresolved.
- On leaving plan mode: resolve thread 4804980842 (`gh api -X POST repos/DHANUSHKUMMARI/Paper1/pulls/94/ccr/comments/4804980842/resolve`); delete check-in `trig_01XEh5fpvNtVdEm5kuei9Lsj`; tell Dhanush #94 is ready to merge; after merge he reruns nb20 on CPU (≈0.02 CU, send balance), then I copy RESULTS.md in a small docs PR and re-sync the branch.

#### Notebook 20 run (4 Dec, 19:16 UTC; CPU; main `a993f81`; 0.2423 h, record 0.019 CU; balance 1.15 → 1.13 = 0.02 CU)
##### Context
Dhanush ran notebook 20 after 21. Outputs on Drive `runs/report/` (read-only): `RESULTS.md` (id `12uXkpjPYborYQ8FPNP0Oz1KIs8t9xe5H`), `compute_report.json`, `tables/*.csv|tex` incl. `phase_c_test` (40 values, 2 PENDING = P2/P3 CIs) and `p3b_postfreeze`. Phase C numbers equal notebook 21's exactly.
- Matrix: C1 P1 test 0.7825 REPORTED; C1 McNemar Holm shown "0.0000" (true 2.59e-44: 4-decimal formatting); C1 P2 test PENDING; CP4 dev FAIL; C2 CP6 crit 1 PASS, crit 2 FAIL (read30 marks); ablation 5 PENDING; C3 CP5 validation FAIL, token deletion decoder PASS, Grad-CAM++ PASS; C4 CP8 drop rule FAIL; P7 metrics PENDING.
- By design `results_md.status` marks test-split numbers REPORTED (gate decided on dev only); the detection model is below its probe on test too (0.7825 vs 0.8128).

##### Plan: one docs-only PR recording notebooks 21 + 20
1. Sync branch to main (already at `a993f81`; check `git fetch` first).
2. `docs/RESULTS.md` ← the raw RESULTS.md bytes downloaded from Drive (download_file_content, base64 → file), unedited.
3. `docs/TESTING.md`: entry "Notebooks 21 and 20 run on main a993f81 — 2026-12-04" with the nb21 numbers (section below) and nb20 matrix states, PENDING 2 of 40, compute.
4. `docs/EXPERIMENT_LOG.md` ledger rows: nb21 CPU 0.2648 h, 0.02 by balance (1.17 → 1.15; record 0.021); nb20 CPU 0.2423 h, 0.02 by balance (1.15 → 1.13; record 0.019). Balance 1.13.
5. Full checks once (ruff, pytest, audit --history, 13 dry runs) logged; commit with trailers; push; PR; subscribe; send_later ~50 min.
- Not in this PR (ask Dhanush): small reporting fix so p-values < 1e-4 print in scientific notation instead of "0.0000" (then rerun nb20, ~0.02 CU).

#### Notebook 21 run (4 Dec, 18:55 UTC; CPU; main `a993f81`; 0.2648 h; 1.17 → 1.15 = 0.02 CU by balance; record 0.021 at 0.08/h)
- Hardware "L4 bf16", one code hash (src 4030c72…); inputs s42/s123/s2026 p1-p3 + det_p1 + 2 P1 CSVs; n_boot 10,000.
- P1 test (20,000), mean acc [95% CI] vs own CLIP probe, McNemar exact, Holm over 4:
  - unified s42 raw 0.8881 [0.8843, 0.89185] vs probe 0.8911 [0.88705, 0.8952]: 880 vs 940 discordant, p 0.1667, Holm 0.3333; ECE 0.0307
  - unified harmonized 0.87105 [0.8671, 0.8749] vs 0.87045 [0.86605, 0.87475]: 985 vs 973, p 0.8037, Holm 0.8037; ECE 0.0408
  - detection raw 0.7825 [0.77895, 0.78605] vs probe 0.8128 [0.80885, 0.8167]: 639 vs 1245, p 6.48e-45, Holm 2.59e-44; ECE 0.1493
  - detection harmonized 0.7754 [0.7718, 0.779] vs 0.79755 [0.79355, 0.8015]: 682 vs 1125, p 1.46e-25, Holm 4.38e-25; ECE 0.1549
- Seeds: P1 raw 0.8834 ± 0.0047; P2 edited IoU 0.5199 ± 0.0018; P3 unseen 0.3871 ± 0.0143. P2/P3 CIs PENDING (no per-image TP/FP/FN; batched nb17 PR).
- Reading: detection model below its probe on the test subset too (as CP4 G1 on dev) → C1 "> probe" criterion FAIL for detection; unified model not different from its probe.
- On leaving plan mode: report; give notebook 20 link. Then one docs PR recording nb21 + nb20 (TESTING, ledger rows by balance).

#### Status 18:32 UTC 4 Dec: PR #93 (P3b rerun in reporting, head `9cdf563`) green
- #92 merged 18:03. #93: 6 test jobs + SonarCloud success (S1192 critical fixed in `9cdf563`), Codex no findings, 0 threads, mergeable clean.
- On leaving plan mode: delete check-in `trig_0152RNEagrJCmXoqpWSiMEEd`; tell Dhanush #93 is ready to merge; then he runs notebooks 21 and 20 on CPU. Still open: tranche-cap approval; risk-coverage + figure CSVs PR yes/no.

#### Status 17:20 UTC 4 Dec: PR #92 revised (head `8068fbb`, tranches T1 18.4 / T2 11.4 / T3 11.4 caps; v2 deferred) green
- 6 test jobs + SonarCloud success, 0 threads, mergeable clean. Check-in `trig_01HrN8GbdUyZ61Eev2FhopEg` deleted.
- P3b registry PR committed locally `a733e65` on `local/p3b-registry` (from main; 708 passed, 13 dry runs). After #92 merges: re-sync branch, cherry-pick/fast-forward `a733e65`, push, open PR, subscribe, check-in.
- Waiting on Dhanush: merge #92; written tranche-cap approval; whether to add risk-coverage + figure CSVs to the P3b PR.
- On leaving plan mode: only tell Dhanush #92 is ready to merge (nothing else to execute).

#### Status 16:52 UTC 4 Dec: PR #92 (compute plan + v2 pre-registration, head `131ad34`) green
- 6 test jobs + SonarCloud success, Codex no findings, 0 threads, mergeable clean (verified).
- On leaving plan mode: delete check-in `trig_01FGG4PjaqiD2Gqe1RFxhvmo`; tell Dhanush #92 is ready to merge; decisions still open (cap, v2 scope, Phase F scope, storage, P3b registry PR).

#### NOW (4 Dec, after #91 merged): one-page compute plan + v2 pre-registration (docs-only PR; no GPU run)

##### Context
Dhanush will buy more CU. Before any GPU run: a one-page plan with CU from the run logs at the measured **2.74 CU/h** (Phase C session 1: 8.76 CU / 3.1971 h), for (1) missing seeds, (2) CP7 baselines on the same splits, (3) Phase F, (4) one labelled "EviGround v2" variant; a proposed new CU cap; and, for (4), a dated pre-registration entry before any run. Balance now 1.17; no cap in force beyond it, so nothing runs until a new cap is approved. No A100 (lead + 17b parity rules first). All src/, configs/, notebook 17 changes go in one batched PR merged before the first run.

##### Measured basis (from EXPERIMENT_LOG / TESTING; wall hours × 2.74)
| Item | Measured wall | CU at 2.74 |
|---|---|---|
| Unified training, one seed, own session (nb 11) | 3.056 h | 8.4 |
| Unified training, per seed in a 2-seed session (nb 13: 5.768 h) | 2.88 h | 7.9 (balance said ≈ 6.4/seed → 2.74 is conservative) |
| Detection training, one seed (nb 06) | 1.547 h | 4.2 |
| Phase C per-seed unified P1+P2+P3 blocks incl. staging (s42) | 41.1 min | 1.9 |
| det_p1 block (P1 subset raw + harmonized, + probes) | 20.7 min | 0.95 |
| P3b block + staging (17d) | 19.76 + 2.95 min | 1.0 |
| Localization diagnosis, validation (nb 08) | 0.652 h | 1.8 |
| CP4-style dev gate, P1 dev + P2 dev (nb 09) / P2 dev only | 1.405 h / 0.370 h | 3.85 / 1.0 |
| CPU runtime | — | 0.08 CU/h |

##### Estimates (rounded up; + setup ≈ 0.25 h ≈ 0.7 CU per GPU session)
1. **Missing seeds** — detection-protocol model seeds 123, 2026 (v1 config, 40k+40k subset) so P1 has 3 seeds for both models: one training session 2 × 1.547 h − shared staging ≈ 2.9 h → **7.9**; eval det P1 on the frozen 20,000 subset raw+harmonized, 2 × 20.7 min + setup ≈ 0.95 h → **2.6**. **Total ≈ 10.5.** (P3b/P4/P5 stay seed 42, as decided 18 Nov.)
2. **CP7 baselines on the same splits** (frozen P1 20k subset, P4 5k, P2 2,434, P3 6,000, P3b 6,000): published GenImage numbers first (0 CU); run released weights only where public code + weights are verified (sandbox check before costing as final). Detection: UnivFD, NPR, FatFormer, AIDE released weights, ≈ 0.45 h each on P1 raw+harm + P4 → 4 × 1.25 = **5.0**; CNNSpot published only; DIRE published only (diffusion reconstruction too costly). Localization: TruFor, NFA-ViT zero-shot on P2+P3+P3b, ≈ 1.5 × our 33 min ≈ 0.85 h each → **4.7**; 2 sessions setup **1.4**. **Total ≈ 11.1** (estimate, no baseline measured yet; range 8–13).
3. **Phase F** (spec ablation 2, also the "same training data" localization baselines): semantic-only and trace-only unified variants, seed 42, full schedule, each 3.0 h train (8.4) + test blocks P1/P2/P3 41 min (1.9) ≈ **10.3 each → 20.6**. Minimum (semantic-only only): 10.3. No-L_att (ablation 3) optional +10.3, not in the cap.
4. **EviGround v2, seed 42 only** (labelled; v1 stays the headline): CPU prep (download full SD v1.4 ≈ 162k + 162k, near-duplicate check vs all test sets, harmonize + pack) ≈ 10 h × 0.08 = **0.8**; unified v2 train **8.4**; detection v2 train (full SD v1.4, no other change) **4.2**; dev-only evaluation: nb 08 validation diagnosis **1.8** + nb 09-style P1 dev + P2 dev **3.85**. **Total ≈ 19.1.** Seeds 123/2026 of v2 (≈ 25) only if the stop condition passes and a separate cap is approved.

| Stage | CU (est.) |
|---|---|
| (1) missing seeds | 10.5 |
| (2) CP7 baselines | 11.1 |
| (3) Phase F, both variants | 20.6 |
| (4) v2 seed 42 | 19.1 |
| Contingency 10% | 6.1 |
| **Proposed cap** | **≈ 67 (sub-caps per stage; order 1 → 2 → 4 → 3)** |
- Each stage gets its own `CU_CAP`; a stage that would pass its sub-cap stops cleanly (existing between-block check). Ledger by balance. Storage flag: full SD v1.4 raw ≈ 93 GB vs Drive free 114.8 GB → download to Colab local disk, pack to Drive, never keep raw on Drive.

##### v2 pre-registration (dated docs entry before any run; `docs/ANALYSIS_PLAN.md` amendment "4 Dec 2026")
- **Label:** "EviGround v2 (post-hoc variant; not the headline)". v1 results stay the headline everywhere.
- **Changes, exactly two, fixed now:** (a) data: GenImage SD v1.4 pool = full training set (both models); everything else as v1 final config; (b) **one localization change**, unified model only: context-crop share on AI-base edited draws **1/3 → 2/3** (`data.context_crop_share = 0.6667`; same 0 or 1–90% acceptance rule). Rationale from the record: at 1/3 it cut AI-base over-marking 0.3589 → 0.2628 (validation); the remaining over-marking is the stated limit. Config only, uses tested code; sampler shortcut check (nb 10, CPU) must show no material change before training (existing thresholds).
- **Primary metric:** pooled over-marking share of pixels on AI-base edited images, **CP4 P2 dev hold-out (486 images, frozen `1e0792a8…`)**; v1 reference read from `cp4_generalization_gate_seed42_ctx.json` and written into the entry before training. Secondary (reported): P2 dev edited IoU (v1 0.5101), misses, real-base IoU; validation diagnosis (v1: AI-base over-marking 0.2628, misses 0.2276, IoU 0.4335); detection v2 P1 dev mean acc raw/harmonized (v1 0.7846 / 0.7771).
- **Evaluation:** dev hold-out and validation only; no test set (P1 subset, P2 rest, P3, P3b, P4, P5) is scored for v2 unless a later dated amendment, approved by Dhanush and the lead, allows it.
- **Seed 42 first; no iteration:** one training run per model; no change to the rule, value or threshold after seeing any v2 number.
- **Stop condition** (decided now): stop after seed 42 and report v2 as a negative/neutral variant if any of: CP3 health S1/S2 fails (NaN, divergence); primary metric not lower than v1 by ≥ 0.03 absolute; P2 dev edited IoU lower than v1 by > 0.02; misses higher than v1 by > 0.05; real validation images called edited higher by > 0.02. Otherwise v2 seeds 123/2026 may be proposed (separate cap).

##### Batched code PR (one PR, merged before the first GPU run; not built until the cap is approved)
- `src/eviground/models`: semantic-only / trace-only switches (config flags; fused path unchanged; tests that the default forward is bit-identical).
- `src/eviground/baselines/`: wrappers for verified released baselines (tiled path, same splits), tests on tiny fakes.
- `src/eviground/data/registry.py` + download step: full SD v1.4 entry.
- `configs/experiment/`: `eviground_v2_unified.yaml`, `eviground_v2_detection.yaml`, `ablation_semantic_only.yaml`, `ablation_trace_only.yaml`.
- New notebooks (generators in scratchpad): detection seeds (train + det P1 eval), baselines, v2 data prep (CPU), v2 train, v2 dev eval, Phase F train + test blocks. Notebook 17 untouched if possible.
- Checks: ruff, full pytest, audit, all dry runs; one PR; Dhanush merges; then runs start.

##### This PR now (docs only)
1. `docs/COMPUTE_PLAN.md` (new, one page): the tables above, the cap proposal, stage order, rules (2.74 CU/h, ledger by balance, no A100, batched PR).
2. `docs/ANALYSIS_PLAN.md`: dated amendment "4 Dec 2026 — EviGround v2 pre-registration" (text above); the v1 P2-dev AI-base over-marking reference marked "read from Drive before training" (I read it from Drive now if reachable; else left as a named field the run fills and the PR records).
3. `docs/EXPERIMENT_LOG.md`: note "cap proposal pending approval; no cap in force beyond balance 1.17".
4. Checks once; commit; push; PR; subscribe; check-in.
- Open question to Dhanush in the report: P3b registry PR for notebooks 20/21 (reporting/, outside src) — still unanswered.

#### Status 13:55 UTC 4 Dec: PR #91 (docs: P3b rerun record, head `09de4e1`) green
- 6 test jobs + SonarCloud success (0 new issues), Codex no findings, 0 threads, mergeable clean (verified).
- On leaving plan mode: delete check-in `trig_01AfytgPaGbnf1piKotk4Bvo`; tell Dhanush #91 is ready to merge; still waiting on his answer: registry PR for P3b before notebooks 20/21, or run them now with P3b PENDING.

#### 17d done (4 Dec, 13:19 UTC; commit 4a5c605): docs PR recording the P3b rerun (docs only)

##### Context
- Attempt 2 finished; result file uploaded by Dhanush; balance after **1.17**. Attempt 1 (Drive Errno 107, 0.45 min) kept as `*_attempt1.json` on Drive.
- CU by balance: 2.17 → 2.07 (attempt 1 + idle, 0.10); 2.07 → 1.17 (attempt 2, **0.90**; record 0.736 at 2.2/h over 0.3345 h → 2.69 CU/h measured). P3b rerun total **1.00 CU**. Phase C + P3b = 14.5 → 1.17 = 13.33.
- Results (block_p3b_postfreeze.json, checks all_pass): 6,000 images, acc 0.6605, macro F1 0.6701 (real 0.7093 / generated 0.7180 / edited 0.5830); confusion real 1415/12/573, generated 1/1133/866, edited 574/11/1415. Tampered pixels (excl. 126 flagged, 1,874 images): edited IoU 0.2671, two-class 0.5675, F1 0.4217, FN share 0.6714, FP share 0.0322, AUC 0.8158, boundary F1 0.0592, image acc edited 0.6953; incl. flagged (2,000): 0.2661 / 0.5649 / 0.4204 / 0.6654 / 0.0362 / 0.8109 / 0.0580 / 0.7075. Mask audit 2,000: same 1,872, resized 2, flagged 126, missing 0, unreadable 0. 89,444 tiles, max 580, 967.8 s scoring, block 19.76 min, staging 2.95 min, peak GPU 2.005 GB, CPU 3.561 GB. CSV SHA-256 `1299198b2f79…`. Code src `2424a6a…` (differs from main `4030c72…`), configs same, ckpt/tar = main run's.

##### Changes (docs only)
1. `docs/TESTING.md`: new top entry "Notebook 17d run — P3b post-freeze rerun — 2026-12-04": attempt 1 (Errno 107 during tar copy, 0.0219 h, nothing scored, files renamed `_attempt1`), attempt 2 numbers above, provenance, CU by balance.
2. `docs/EXPERIMENT_LOG.md`: ledger row after the resume row: 17d (commit 4a5c605), L4, 0.0219 + 0.3345 h, **1.00 by balance** (2.17 → 1.17; attempt 1 0.10, attempt 2 0.90; records 0.048 + 0.736 at 2.2/h), balance **1.17**, one-line results.
3. `docs/CHECKPOINTS.md`: new subsection "P3b post-freeze rerun — 2026-12-04 — scored (labelled)" after the resume session: not part of the main run; code hash differs; ckpt/tar same; headline numbers; compute; pointer to TESTING. Leave the existing "not scored in the main run" lines (true).
4. Checks once (ruff, full pytest, audit --history, 13 dry runs) logged; commit with trailers; push; PR; subscribe; send_later ~50 min.

##### Then
- Dhanush runs notebooks 21 and 20 on CPU (P3b now in the registry? — check `reporting/registry` reads block_p3b_postfreeze; if not, that is a separate small PR on his word). Phase F not affordable at 1.17 CU (needs ≥ 9).

#### Dhanush: "17d cell 5 time" (answer only)
- Block cell (code comment "Cell 4"; 5th cell counting the intro): stage ≈2–3 min (main run failed at 3.03 min incl. staging) + mask audit ~1 min + load ~1 min + scoring 6,000 SID-Set images ≈ 96k tiles at ~110–124 tiles/s ≈ 13–15 min → ≈ 17–22 min (EST 0.55 counted CU = 15 min). Record cell ("Cell 5"): seconds. No progress prints inside scoring; check nvidia-smi if worried; > 40 min → send output.

#### 17d attempt 1 (4 Dec): block failed after 0.45 min, OSError Errno 107 (Drive mount dropped during the 3.4 GB p3b tar copy in testcache.stage; "staged p3b" never printed) — answer only, no code change
- Nothing scored, no block file; record + compute files written (0.0219 h, 0.048 CU by rate). Provenance OK (src 2424a6a…, ckpt/tar match main run).
- Advice: rename the 2 attempt-1 files on Drive (keep as record), fresh L4, CU_BALANCE_START = balance now, Run all. Ask balance now. If 107 repeats: small PR adding retry to the tar copy.

#### PR #90 merged by Dhanush (11:45 UTC 4 Dec); auto-unsubscribed; no check-in pending
- On leaving plan mode: `git fetch origin main`; check `git diff origin/main HEAD -- src tests reporting docs notebooks .github` is empty; `git checkout -B claude/nice-curie-3tzxzr origin/main`; `git push -u origin claude/nice-curie-3tzxzr` (no force; if refused, report).
- Tell Dhanush: synced; next he runs 17d on an L4 (CU_BALANCE_START = balance shown), sends printout + balance after.

#### Status 10:15 UTC 4 Dec: PR #90 (notebook 17d) green on `952ad53`
- 6 test jobs + SonarCloud success (0 new issues), Codex no findings, 0 review threads, mergeable clean (verified).
- Check-in `trig_019uX16KVGu5RKA7ERKdUKaS` DELETED (10:16 UTC). Only step left: tell Dhanush #90 is ready to merge, with run steps: open 17d fresh from GitHub on an L4, set `CU_BALANCE_START` = balance shown, Run all, send the printout + balance after. After merge: re-sync branch.

#### PR #89 merged by Dhanush (09:38 UTC 4 Dec); auto-unsubscribed; check-in already deleted
- On leaving plan mode: `git fetch origin main`; check `git diff origin/main HEAD -- src tests reporting docs notebooks` is empty; `git checkout -B claude/nice-curie-3tzxzr origin/main`; `git push -u origin claude/nice-curie-3tzxzr` (no force).
- Tell Dhanush: synced; next on his word: notebook 17d (labelled P3b rerun, ≈0.7 CU on an L4), then he runs notebooks 21 and 20 on CPU.

#### Status 08:58 UTC 4 Dec: PR #89 green on `9548a1a`
- 6 test jobs + SonarCloud success (0 new issues), Codex no findings, 0 review threads, mergeable clean.
- On leaving plan mode: delete check-in `trig_01RPAYg2CKDumhcgRZp8GsHC`; tell Dhanush #89 is ready to merge. After merge: re-sync branch; next PR = notebook 17d (labelled post-freeze P3b rerun, ≈0.7 CU) on his word.

#### PR #89 (post-Phase C fixes, head `774c0a4`): SonarCloud 3 new issues → fix and push (critical/major rule)
- Quality gate passed, Codex no findings, CI tests green so far (2 jobs still running).
- Fixes:
  1. CRITICAL S3776 `reporting/phase_c_stats.py:51` `csv_mismatch` complexity 17: move the head/version table loop into `_table_mismatch(rows, block)`; same messages.
  2. MAJOR S7632 `src/eviground/eval/phasec.py:316`: `# noqa: BLE001 - …` → bare `# noqa: BLE001`, reason as a comment line above.
  3. MAJOR S9073 `tests/test_phasec.py:379`: split `assert it.mask[:512].all() and not it.mask[512:].any()` into two asserts.
- Checks: ruff; full pytest; audit; 12 dry runs; TESTING line (Sonar fixes); commit, push; then when green tell Dhanush #89 is ready. Check-in `trig_01RPAYg2CKDumhcgRZp8GsHC` (09:20) stays.

#### Status 08:05 UTC 4 Dec: #88 tests green on `5a3714b`
- All 6 test jobs success; SonarCloud cancelled ("analysis failed", bot comment 7405336556 — its own failure, no issues reported); mergeable_state unstable only because of that cancelled run.
- On leaving plan mode:
  1. resolve threads: `gh api -X POST repos/DHANUSHKUMMARI/Paper1/pulls/88/ccr/comments/4796621179/resolve` and the same for `4796621184`;
  2. tell Dhanush #88 is ready to merge (docs only); he can re-run SonarCloud from its dashboard if he wants it first. No new check-in needed (merge event wakes the session).

#### Check-in 07:58 UTC 4 Dec: #88 head `5a3714b` (pushed after full checks: ruff ok, 696 passed, audit ok, 12 dry runs)
- 6 test jobs in progress. **SonarCloud Code Analysis: "analysis failed", conclusion cancelled** (07:53–07:58) — its own failure, no issues reported; I cannot re-run check runs (writes refused) and no empty commits. Dhanush can re-run it from the SonarCloud dashboard (PR 88) if he wants it before merge; the docs-only diff can't add code issues.
- Threads 4796621179 / 4796621184 still unresolved (replied); resolve once tests are green.
- On leaving plan mode: arm one check-in ~40 min out (tests); then resolve both threads; tell Dhanush #88 ready (noting the Sonar status).

#### Dhanush (4 Dec): "push 5a3714b to 88 now"
- Context: docs-only fix for the two Codex P2s on #88 (CHECKPOINTS bullet placement; TESTING cap 3.069 explanation). Already committed locally on `claude/nice-curie-3tzxzr`.
- Steps:
  1. `git status` / `git log origin/claude/nice-curie-3tzxzr..HEAD` → exactly `5a3714b`.
  2. Checks (standing rule): `ruff check src tests reporting`; full pytest; `repo_audit --history`; 12 dry runs. Docs-only, so expect unchanged (696 passed, 12 dry runs). Log line in TESTING if not already in `5a3714b`.
  3. `git push -u origin claude/nice-curie-3tzxzr` (fast-forward; no force).
  4. Wait for CI (event wakes session); then resolve threads 4796621179 and 4796621184 via `gh api .../pulls/88/ccr/comments/<id>/resolve`.
  5. Tell Dhanush #88 is ready to merge; delete check-in `trig_01VSHKFLYy7VvnY41mGsLPfq` if still pending, or keep as safety net.

#### Status 07:20 UTC 4 Dec: PR #88 (docs: Phase C resume) green on `229d726`
- 6 test jobs + SonarCloud pass (0 new issues); mergeable clean.
- Two Codex P2s (session-1 bullets moved under the resume heading; session cap 3.069 vs 3.68) are real; fixed locally in `5a3714b` (unpushed) and replied on both threads.
- Waiting for Dhanush: push `5a3714b` (recommended; docs only) or merge as is and carry it to the next PR. Check-in `trig_01VSHKFLYy7VvnY41mGsLPfq` (07:58) stays.
- On his go: push `5a3714b`, resolve threads 4796621179 and 4796621184 after CI, tell him #88 is ready.

#### Phase C main run complete (4 Dec): B3 = 2.17; docs PR next

##### Context
- Dhanush sent B3 = 2.17 CU and the last lines of cells 11/12: s2026 p1/p2/p3 done (18.28 / 4.91 / 7.38 min); everything else reused; `compute_phase_c.json` written; runtime released.
- All 3 seeds have p1/p2/p3 under one code hash (src `4030c72…`, configs `f5559a6…`, nb17 `efece1c…`) and "L4 bf16". Only P3b is missing; it is the labelled post-freeze rerun (option A).

##### CU (by balance)
- Seed 2026 plus cell 12: 3.98 − 2.17 = **1.81**.
- Resume session: 5.74 − 2.17 = **3.57** (5.74 → 5.58 = 0.16 for cells 1–6 before B1; seed 123 1.60; seed 2026 1.81).
- Phase C in total: 14.5 − 2.17 = **12.33**, within the approved 12.60 cap (deviation from 11).
- Reserve: 2.17 ≥ 0.7 for the P3b rerun.
- The record's 2.561 counted CU (2.2/h × 1.1641 h) understates this; the ledger uses the balances.

##### 3-seed results (unified model; seeds 42 / 123 / 2026 → mean ± sample sd), read from the block files

| Metric | 42 | 123 | 2026 | Mean ± sd |
|---|---|---|---|---|
| P1 raw mean acc (20,000) | 0.8881 | 0.8834 | 0.8787 | 0.8834 ± 0.0047 |
| P1 harmonized mean acc | 0.87105 | 0.86365 | 0.86065 | 0.8651 ± 0.0054 |
| P1 raw mean AP | 0.96833 | 0.96866 | 0.96837 | 0.9685 |
| P1 real called edited | 0.0464 | 0.0320 | 0.0378 | 0.0387 ± 0.0073 |
| P2 edited IoU, all 2,434 | 0.52037 | 0.52138 | 0.51796 | 0.5199 ± 0.0018 |
| P2 dev 486 | 0.51013 | 0.51670 | 0.51409 | 0.5136 ± 0.0033 |
| P2 held-out pixels | 0.45900 | 0.45713 | 0.46004 | 0.4587 ± 0.0015 |
| P3 BR-Gen all 6,000 | 0.38894 | 0.38441 | 0.36065 | 0.3780 ± 0.0152 |
| P3 unseen methods (4,800) | 0.39638 | 0.39441 | 0.37062 | 0.3871 ± 0.0143 |
| P3 SDXL (1,200) | 0.35848 | 0.34361 | 0.32001 | 0.3407 ± 0.0194 |

- P2 is very stable across seeds (sd < 0.004). P1 varies by about 0.005. P3 varies the most, and seed 2026 is the lowest on it (−0.024 against the others). This is reported only, with no decision attached.
- The formal tests (bootstrap CIs, McNemar, Holm) come from notebook 21 (statistics) and notebook 20 (tables and RESULTS) on CPU, run by Dhanush.

##### Docs PR (docs only; the freeze allows it)
1. `git fetch origin main`, then `git checkout -B claude/nice-curie-3tzxzr origin/main`.
2. `docs/TESTING.md`: the resume session (backups, cells 1–6, B1 5.58, seed 123, the scratch cap cell, seed 2026, cell 12, released). Per-block minutes and images/s, the table above, and the P3b failure kept on record.
3. `docs/EXPERIMENT_LOG.md` ledger rows:
   - session 1: 14.5 → 5.74 = 8.76;
   - resume: 5.74 → 2.17 = 3.57 (B1 5.58, B2 3.98, B3 2.17);
   - Phase C total 12.33;
   - the deviation CU_CAP 11 → 12.60, approved by Dhanush on 3 Dec, with the seed-2026 rule check (B2 3.98 ≥ 2.78).
4. `docs/CHECKPOINTS.md`, CP7 / Phase C: the main run is complete for P1/P2/P3 × 3 seeds, plus CC, P4, P5 and the timings on seed 42. P3b is "not scored in the main run" and pending the labelled post-freeze rerun.
5. Checks once (ruff, full pytest, audit `--history`, the 12 dry runs). Then commit with the trailers, push, open the PR, subscribe, and arm a check-in about 50 min out.

##### Then (on Dhanush's word)
- Main freeze: under option A it ends now that the main run is done. Confirm with Dhanush before merging anything under `src/` or `configs/`.
- The batched post-Phase C PR:
  - P3b mask fix, the 1024×1018 regression test, and the SID-Set mask-path audit;
  - the gate header label;
  - CC local staging and progress prints;
  - the CSV SHA in each block.
- Then the labelled P3b rerun (≈ 0.7 CU), and notebooks 21 and 20 on CPU.

#### Dhanush (27 Nov): "what do I have to do now" (answer only)
1. Merge PR #63 (docs only; green).
2. Run notebook 18b on a CPU runtime and send the balance before and after.
3. Accept spec card `sg_4xe6wnswpt` (CP8) when happy.
4. After I push them: merge the GPU-request PR, then the CP8 PR. Both go in before Phase C starts.
5. On his word: the notebook 19 smoke test on a T4.
6. Retry an L4 for notebook 17 from time to time.

#### Phase C L4 gate (3 Dec, cell 6): PASS (report only; freeze stays on)
- G1 PASS (4/4 rerun, 0 non-finite). G2 0.5101339042612494 = CP4 L4 reference exactly (pipeline reproduces CP4). G3 0.7825 vs 0.7846 (−0.0021; bar 0.7546). G4 0.9971 vs 0.9961 (bar 0.9661).
- Reported: unified s42 P1 raw 0.8881 / real 0.9828 (final ctx model; CP3 refs 0.8810 / 0.9876 are another model); P2 all 2,434 IoU 0.5204.
- Cosmetic: gate header prints "T4 gate" though the label is L4 bf16 → fix in the batched post-Phase C PR, not now.
- Dhanush: Run all (no cell can be inserted); wants 9.7 real CU. So the notebook's own cap (9.7 counted ≈ 12.0 real) won't stop it in time. Advice (answer only): watch the Colab balance; at ≤ 4.8 (14.5 − 9.7) do Runtime → Interrupt execution, then run cell 12 (record + release) by hand. Finished blocks are already saved on Drive; only the block in progress is lost, and it reruns on a resume. Send the balance now and at the end.
- Drive check (read-only, `runs/phase_c/`): only stage A blocks written today (s42_p1 20:13, s42_p2 20:20, s42_p3 20:29, det_p1 + gate 20:49 UTC). No CC, P3b/P4/P5, s123_* or s2026_* files yet; compute_phase_c.json is still the 1 Dec T4 one. Seeds 123/2026 are cell 11 (stage C), not run yet. Balance 11.66 at cell 7 (2.84 CU used).
- Dhanush: "how much time cell 7 take" (answer only): EST['cc'] = 0.4 counted CU → 0.4/2.2 h ≈ 11 min of scoring, plus loading the unified model and the P6 cache tar (≈ few min) → expect ≈ 10–20 min. Stage A blocks came in near their estimates (s42_p2 6.4 min vs 9.5 est; s42_p3 9.1 vs 6.8; det_p1 20.7 vs 24.5). If no block_cc.json by ~40 min, send the last output lines.
- Cell 7 at 40 min, balance 10.07 (1.59 CU in cell 7). nvidia-smi: GPU 0% with short 56–87% bursts, 3.7 GB → working, not hung; CPU/IO-bound: cc_block reads each P6 bundle (3 files: .json, .regions.json, .npz) straight from the Drive mount (`paths.runs/explain/p6_unified_ctx_seed42`) + full-res RLE decode, then a short GPU burst per image with E regions. Post-Phase C batched PR: stage the bundles locally (one tar/copy) before the loop, and print progress every N images.
- Cell 7 (CC) done 21:54 UTC, 64.75 min (est 0.4 CU ≈ 11 min; Drive-read bound). Balance 8.93 (5.57 real CU used since 14.5; 4.13 left before 4.8). block_cc.json: excl. 26 flagged SID-Set masks: 2,506 regions on 1,109 images, CC 282/2506 = 0.1125; mean drop 0.0746 vs random 0.0255; drop ≥ 0.2: 298; drop > random: 1,063. Incl. flagged 289/2576 = 0.1122. By part: brgen 66/860 = 0.0767, diffseg_heldout 52/955 = 0.0545, sidset_tampered 135/533 = 0.2533, generated 18/78 = 0.2308, real 11/80 = 0.1375. Edited images only 253/2348 = 0.1078. pred label matches bundle 1.0. Report only.
- Projection: stage B left (counted) p3b 0.55 + p4 0.2 + p5_det 1.7 + p5_uni 0.4 + timings 0.2 + cp8 ≈ 3.1–3.3 → ≈ 3.9–4.1 real → stop at 4.8 lands near the end of stage B (timings/cp8); stage C (seeds) needs a resume session.
- Cell 8 done, balance 8.02 (0.91 CU). block_p4.json (22:09): unified acc 0.7204 (real rec 0.538, fake 0.9028, AP 0.8179); detection 0.6794 (0.7124 / 0.6464, AP 0.6896); 12.41 min. **No block_p3b.json → P3b failed** (traceback asked from Dhanush); reruns on resume.
- Cell 9 time (answer only): P5 = 13 conditions; det on 4,000 GenImage images (52,000 image-passes, ≈4 tiles each), uni on 500 DiffSeg held-out (6,500, ≈12–16 tiles each, masks). From det_p1 (≈24 img/s) and s42_p2 (2,434 in 6.4 min): det ≈35–50 min, uni ≈15–20 min → ≈50–70 min, ≈2.1–2.9 real CU → balance ≈5.1–5.9 after; may cross 4.8 near the end of p5_uni.
- block_p5_det.json (22:43 UTC): 33.7 min, 25.73 img/s, 52,000 scorings. Detection acc / AP on 4,000 GenImage: clean 0.7885 / 0.9554; jpeg95 0.78675 / 0.9482, jpeg75 0.76675 / 0.9308, jpeg50 0.76175 / 0.9101; resize0.5 0.75625 / 0.9479, 0.75 0.77775 / 0.9568, 1.5 0.76925 / 0.9301; blur1 0.736 / 0.8658, blur2 0.7155 / 0.8266, blur3 0.70325 / 0.7928; noise5 0.735 / 0.9340, noise10 0.66175 / 0.9097, noise20 0.544 / 0.8570. cu_before 5.2397 counted. The load log Dhanush pasted = unified model loading for p5_uni (normal warnings).
- **Session 1 ended (22:58 UTC):** Dhanush interrupted cell 11 (no s123/s2026 file written), ran cell 12. Balance 14.5 → **5.74 = 8.76 real CU**; wall 3.1971 h → 2.74 CU/h; record says 7.034 at 2.2/h, cu_balance_end null (ledger takes 5.74).
- p5_uni (12.13 min): unified on 500 DiffSeg held-out, edited IoU clean 0.5111 (held-out pixels 0.4463), jpeg95/75/50 0.4952/0.4625/0.4448, resize 0.5/0.75/1.5 0.4696/0.5043/0.4712, blur1/2/3 0.4530/0.4113/0.3956, noise5/10/20 0.4456/0.3442/0.1784; image acc edited clean 0.966, noise20 0.632.
- timings: 123.7 / 123.5 tiles/s (batch 32), 86.96 P1 img/s, peak 2.007 / 2.009 GB; 322,706,209 params, 19,526,433 trainable.
- cp8 (1.76 min): 255 images acc 0.7765 (real 111/129 = 0.8605, edited 87/126 = 0.6905, 0 generated); pixel IoU 0.4101, F1 0.5816, misses 0.5452 of edited px, band IoU 0.0572; CC 70/198 = 0.3535 (edited-only 58/159 = 0.3648).
- **P3b failure cause:** `mask_record` broadcast error (1024,1024) vs (1024,1018): a SID-Set mask 6 px narrower than its image. The P3b path (`phasec.item_tasks` → `testsets.file_items`) does not use `p6data.align_mask`; the pre-registered SID-Set rule (resize; >2% aspect → excluded, sensitivity) was only wired into P6. Code bug in src → freeze: a fix changes the code hash, so all finished blocks would rerun on resume. Decision for Dhanush: (A) fix after Phase C ends; P3b then runs in a separate labelled run on the new code (recommended); (B) in-session Colab patch for the resume (hash unchanged, deviation logged).
- Resume budget: stage C ≈ 3.3–3.6 + P3b ≈ 0.7 → ≈ 4–4.3 of 5.74; leaves ≈ 1.5 (Phase F not affordable without more CU).
- **Decisions (Dhanush + lead, 3 Dec, after session 1):** P3b = option A (fix after Phase C; labelled post-freeze rerun, failed attempt kept; regression test 1024×1018 vs 1024×1024; audit every SID-Set mask path; manuscript "not scored in the main run"). Docs PR now → added to #87 as a second commit (branch rule). Budget at 2.74 CU/h. Stage C = per seed p1+p2+p3 only (det_p1 is seed 42 only; verified in nb17 cell 5/11). Session 1 staging inside blocks; s42 per-seed blocks 41.1 min incl. staging + probe rows → seed 123 ≈ 41 min ≈ 1.9 CU, seed 2026 ≈ 33.4 min (staged) ≈ 1.5 CU, + setup → ≈ 3.6–3.8 CU. Run seed 123, read balance, seed 2026 only if balance ≥ 1.3 × seed 123's measured CU; else stop, log budget deviation.
- **Resume recipe (no code edit):** back up `phase_c_seed42.json`, `compute_phase_c.json`, `phase_c_gate_seed42.json` on Drive (cell 6/12 overwrite them); cell 2: `PHASE_C_BALANCE_START = 14.5`, `CU_BALANCE_START` = balance + time read, `CU_CAP` raised (session cap = CU_CAP − (14.5 − balance) = 0.94 with 9.7 → stage C would stop after s123_p1; needs ≈ 12.5 → over the 25 Nov hard limit 11, Dhanush's word); run cells 1–6 (stage A reused, gate recomputed), skip 7–10 (block files stay on Drive; p3b not run), scratch call `seed_blocks(123)`, balance check, `seed_blocks(2026)`, cell 12.
- **Seed 2026 DONE + cell 12 ran (Drive, read 05:16 UTC 4 Dec):** block_s2026_p1 00:40:27 (18.28 min), p2 00:45:22 (4.91 min), p3 00:52:44 (7.38 min); compute_phase_c.json 00:52:55: wall 1.1641 h, cu_estimate 2.561 @2.2, cu_balance_start 5.58, end null, cap 12.6, session cap 3.069. Same code hash (src 4030c72…, nb17 efece1c…) + L4 bf16 as s42/s123. Expected B3 ≈ 5.58 − 1.1641×2.74 ≈ 2.39 (≥ 0.7 reserve) — needs Dhanush's real balance.
  - s2026 P1 raw mean acc 0.8787 (AP 0.9684), harmonized 0.86065 (AP 0.9603); false-edited real 0.0378.
  - s2026 P2 all 2,434: edited IoU 0.51796 (held-out px 0.46004; real base 0.73882); P2 dev 486: 0.51409.
  - s2026 P3 BR-Gen 6,000: edited IoU 0.36065 (unseen methods 0.37062, SDXL 0.32001; MAT 0.6260 best, LaMa 0.2331 worst), image acc edited 0.8528.
  - Next: Dhanush sends B3 + last lines of cells 11/12; I read s123 blocks for the 3-seed table; docs PR (TESTING, ledger, CHECKPOINTS, CU_CAP 11→12.60 deviation).
- **00:36 UTC 4 Dec check (answer only):** s123 p1/p2/p3 on Drive (00:02:51 / 00:08:34 / 00:17:01). Nothing in runs/phase_c newer than 00:17:01 → no s2026 block finished yet; can't tell from Drive if s2026 is running (p1 ≈ 25 min; skipped blocks write no file). Ask Dhanush: cell 11 spinner still running with no "skipped" line → running; or nvidia-smi GPU util. If cell 11 ended printing s2026 skipped → cap cell not applied; send output.
- **Seed 123 done (4 Dec): B1 5.58, B2 3.98 → cost 1.60 real CU.** Rule: 1.60 ≤ 1.9 ✓; need B2 ≥ 0.7 + 1.3×1.60 = 2.78 → 3.98 ✓ → seed 2026 runs (Dhanush: "we can run 2026"). Approved budget deviation: CU_CAP 11 → 12.60 (= 14.5 − 3.98 + 2.08); used so far 10.52. Session CAP headroom in counted CU: 2.08 × 2.2/2.74 ≈ 1.67. Expected after s2026 ≈ 3.98 − 1.5…1.6 ≈ 2.4 (≥ 0.7 reserve). Scratch cell: `CU_CAP = 12.60`; `CAP = (time.time()-T0)/3600*RATE + 1.67`; `LOG.pop('stopped', None)`; rerun cell 11 (s123 reused); then cell 12 at once; send B3 + outputs. Ledger: log as deviation in the post-run docs PR.
- **Resume, cell 11 started** (Dhanush pasted log): gate.require_pass OK; p1_subset staged 0.88 min; CLIP (UNEXPECTED text keys) + EfficientNet (3→4 ch, unexpected keys) load = normal. Now inside s123_p1 (no progress prints). Expect from s42 session 1: p1 ≈ 25 min, p2 ≈ 6–8 min + staging, p3 ≈ 9 min + staging → seed 123 ≈ 40–45 min. Answer only: normal, don't interrupt; check block_s123_p1.json at ~25–30 min; B1 should have been read before cell 11.
- **23:31 UTC: backups done** (`*_session1_2026-12-03.json` ×3 in runs/phase_c). Dhanush: CU_CAP 11; resume = cells 1–6, skip 7–10, read B1, cell 11 (cap stops it before s2026), check block_s123_p1/p2/p3.json, read B2; s2026 only if B2 ≥ 0.7 + 1.3×(B1−B2) (then raise CU_CAP/CAP, logged deviation); cell 12 at once. "How to calculate B1" (answer only): B1 is read, not calculated — Colab balance just before cell 11.
- **23:26 UTC: PR #87 merged by Dhanush** (auto-unsubscribed; check-in already deleted). On leaving plan mode: `git fetch origin main`; check `git diff origin/main HEAD -- docs` is empty; `git checkout -B claude/nice-curie-3tzxzr origin/main`; `git push -u origin claude/nice-curie-3tzxzr` (no force; if refused, report). Then wait for his CU_CAP / seed_blocks answers.
- **Status 23:25 UTC: PR #87 green on `e8c6bd4`** (6 test jobs + SonarCloud, 0 new issues; mergeable clean). On leaving plan mode: delete check-in `trig_01B6ekqEc8PR8uDsTRPex9VX`; tell Dhanush #87 is ready to merge. Waiting on: his CU_CAP value and OK on `seed_blocks` scratch calls for the resume.
- Next: stages B and C. Need from Dhanush: balance now, Run all vs cell by cell, cap choice (rate 2.73 vs counted 2.2). After the run: read gate + block files + compute_phase_c.json, report, docs PR.

#### Status 20:05 UTC 3 Dec: PR #87 (docs: RESULTS.md from nb20 on 8e3bf9e; nb20/25 ledger; Overleaf build) green on `b661e03`
- 6 test jobs + SonarCloud pass (0 new issues), Codex no findings, 0 review threads, mergeable clean. Check-in `trig_01Ej2MjmDs7KKLnoLYZ7MNmy` deleted.
- Docs only: safe to merge during Phase C (code hash covers src/, configs/, notebook 17 only).
- On leaving plan mode: tell Dhanush #87 is ready to merge. Nothing else.
- Phase C on an L4 is running (Dhanush, started ~19:55 UTC; balance 14.5; Colab rate 2.73 CU/h vs notebook's 2.2 → real ≈ 1.24× counted; cap 9.7 counted ≈ 12.0 real). Waiting on: whether he used Run all, and his choice (RATE/EST cell before cell 7, optional CU_CAP 11). After the run: read `phase_c_gate_seed42.json` + block files, report, ledger with balance.

#### Dhanush's Overleaf build (3 Dec): the PDF is the template's own sample, not our manuscript (answer only, no code change)
- The uploaded 12-page PDF shows "Article Title", "First Author", sample sections (Equations, Tables, Figures, Algorithms, Theorem examples, Methods/Discussion), and the template's 13 sample references. None of our text appears. So Overleaf compiled the template's `sn-article.tex`, not `eviground_manuscript.tex`. The template and its class compile cleanly, but this does not test our file.
- Steps for him: in the Overleaf project, upload `eviground_manuscript.tex` (main `36fb19e`); Menu → Main document → `eviground_manuscript.tex`; Compiler pdfLaTeX; Recompile. Or replace the contents of `sn-article.tex` with our file. Then send the PDF or the log.
- Expected in a correct build: title "EviGround: Verifiable, Evidence-Grounded…", Fig. 1 framework diagram (tikz), Tables incl. `tab:p1gen`, bold [PENDING: …] / [CITE: …] markers, Declarations list, 42 references numbered [1]–[42] in first-citation order.
- Nothing to change in the repo.

#### Status 18:42 UTC 3 Dec: PR #85 (PR-25d) green on `b241e03`
- 6 test jobs + SonarCloud pass (0 new issues); mergeable clean; 0 open threads. Codex P2 (reference order) fixed in `b241e03` on Dhanush's word; thread resolved.
- On leaving plan mode: delete check-in `trig_01W7rnc9bsWa8NP6zHNGk6U6` (19:03); tell Dhanush #85 is ready to merge; after merge he reruns notebook 25 (expect 0 untraced, PENDING 29, CITE 7) and builds on Overleaf with the updated .tex.

#### PR-25d: move the manuscript into the Springer Nature template v3.1 (Dhanush, 3 Dec: "write our manuscript in this template")

##### Context
Dhanush pasted the current sn-jnl template (v3.1, Dec 2024; active class line `\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}`). Our `paper/eviground_manuscript.tex` (main `338a707`, notebook 25: 132 numbers, 0 untraced, PENDING 21, CITE 7) uses `\documentclass[sn-basic]{sn-jnl}` and a minimal preamble. Goal: the same paper in the template's skeleton, ready for his Overleaf build. No wording or number of ours changes.

##### Changes (only `paper/eviground_manuscript.tex`, plus TESTING)
1. **Preamble = the template's:** the v3.1 header comment; `\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}` (the line active in his paste; numbered refs); the template's package list (graphicx, multirow, amsmath/amssymb/amsfonts, amsthm, mathrsfs, appendix, xcolor, textcomp, manyfoot, booktabs, algorithm, algorithmicx, algpseudocode, listings); the theorem styles; `\raggedbottom`. Added after them: `tikz` + `positioning, arrows.meta` (our Fig. 1) and our `\PENDING`, `\VC`, `\CITE` macros. Our draft header comment (tags, AI-use note) kept.
2. **Front matter in template form:** `\title[EviGround]{…}`, `\author*[1]{\fnm{Dhanush} \sur{Kummari}}\email{…}`, `\affil*[1]{\orgname{KL University (Deemed to be University)}, \orgaddress{\country{India}}}` (`\country` moved inside `\orgaddress`, as the template does), `\abstract{…}`, `\keywords{…}`, `\maketitle`. Text unchanged.
3. **Body:** sections 1–6 copied verbatim (same labels, tables, tikz figure, `% source` comments on the same lines as their numbers). All template sample sections (Equations, Tables, Figures, Algorithms, theorem examples, sample Methods/Discussion) dropped.
4. **Back matter in template order:** `\backmatter`; `\bmhead{Supplementary information}` and `\bmhead{Acknowledgements}` with `\PENDING{…}` only (no invented text); then `\section*{Declarations}` with the template's 8 items as a list: Funding, Competing interests, Ethics approval and consent to participate, Consent for publication, Materials availability, Author contribution → `\PENDING{author to complete}`; **Data availability** and **Code availability** carry our existing "Data and code availability" PENDING; our existing "Ethics statement" PENDING goes under Ethics approval. AI-use disclosure stays a comment (journal-policy item for Dhanush).
5. **References:** keep our inline `thebibliography` (64-list entries r1…r64 as now), in place of the template's `\bibliography{sn-bibliography}` (the template's own comment allows pasting the reference list; no .bib exists). No `\appendices` block (we have no appendix).

##### Not changed
No sentence, number, table value, citation key or `\CITE`/`\VC` marker. New PENDINGs only for the declaration items with no text yet (expected ≈ +7; exact count from notebook 25 rerun).

##### Verification
- Integrity check locally (`reporting.integrity.check`) on the new file with the `nb25_check/` tables: 0 untraced; CITE 7; PENDING 21 + the new declaration items; numbers found unchanged (132) except none added.
- `diff` of the body between old and new file shows only the moved back matter.
- Full checks once (ruff, pytest, audit --history, 12 dry runs incl. 25); TESTING entry; commit; push; PR-25d; subscribe; check-in. No TeX install (lead's rule): Dhanush builds on Overleaf with the template's `sn-jnl.cls` and replies "clean" or the log.
- Also send him the file directly (SendUserFile) so he can start the Overleaf build before the merge.

#### PR #84 merged by Dhanush (3 Dec 17:41 UTC); auto-unsubscribed; check-in already deleted
- On leaving plan mode: `git fetch origin main`; confirm `git diff origin/main HEAD -- paper docs` is empty (squash of my commits); `git checkout -B claude/nice-curie-3tzxzr origin/main`; `git push -u origin claude/nice-curie-3tzxzr` (fast-forward; no force; if refused because the old head isn't an ancestor, report and ask).
- Tell Dhanush: branch synced; his next steps: notebook 25 on CPU (expect PENDING 21, CITE 7, 0 untraced), Overleaf build ("clean" or the log). Mine next (on his word): RESULTS.md docs PR, FLOPs PR.

#### Status 17:27 UTC 3 Dec: PR #84 (PR-25c) green on `43ab14e`
- 6 test jobs + SonarCloud pass (0 new issues), Codex no findings, mergeable clean.
- On leaving plan mode: delete check-in `trig_01J7phdPmxsBtHuQMbp7eNRT` (18:05); tell Dhanush #84 is ready to merge; after merge he reruns notebook 25 (CPU) and builds on Overleaf.

#### PR-25c: manuscript fixes from the lead's sheet (line 153, per-generator table, CITE binding)

##### Context
Dhanush sent the lead's fix sheet (xlsx). Three things: replace the line-153 sentence; put the per-generator raw/harmonized values in a table (not prose); bind the 7 `\CITE` markers to the 64 refs by claim, leaving unmatched ones visible. Overleaf build is Dhanush's.

##### Facts checked (read-only)
- cp4_dev.csv (Drive, notebook 20 run on `8e3bf9e`), detection model P1 acc raw / harmonized: ADM 0.5592/0.5500, BigGAN 0.7088/0.6825, GLIDE 0.6221/0.6438, Midjourney 0.7342/0.7317, SD v1.4 0.9988/0.9975, SD v1.5 0.9969/0.9966, VQDM 0.6758/0.6521, Wukong 0.9813/0.9625; mean 0.7846/0.7771 (diff 0.00754). >0.01: BigGAN, GLIDE, VQDM, Wukong (4, matches the sheet).
- The 7 markers (lines 40, 97, 100, 117, 126, 134) all name works **not in the 64 refs**: provenance-stripping web source (40), SRM filters (97), CLIP+LoRA and EfficientNet (100), Qwen2.5+AWQ (117), COCO + "the DiffSeg30k release" (126), Grommelt et al. 2024 (134). None fits a row of the map → all stay visible. Lines 100/117 are the lead's four "VC gaps" (Dhanush supplies). The only partial fit is the DiffSeg30k part of line 126, which the same sentence already cites as `\cite{r12}`. No marker binds to r59 → r59 is not added.

##### Changes (`paper/eviground_manuscript.tex`, docs)
1. Line 153: replace "Raw and harmonized accuracy differ by less than 0.01, so compression does not explain the gap." with the lead's two sentences verbatim, plus "(Table~\ref{tab:p1gen})" after "For four generators"; keep the AP/threshold sentences unchanged. Source comment: `% source[0.0075, 0.01]: 0.0075 = mean_acc raw 0.7846 - harmonized 0.7771 (table cp4_dev); 0.01 bound`.
2. New `table` `tab:p1gen` right after `tab:p1`: detection model, P1 dev, per-generator accuracy raw vs harmonized (8 rows, 4 decimals, copied from cp4_dev.csv; caption: harmonized = compression only, seed 42, threshold 0.5). Traced by notebook 25 against cp4_dev.
3. Line 126 marker: drop "and the DiffSeg30k release" (already `\cite{r12}`), keep COCO. Other 6 markers unchanged.
4. `docs/TESTING.md`: notebook 20/25 run on `8e3bf9e` (110 numbers, 0 untraced, 21 PENDING, 7 CITE, 0.0 CU) + this PR.

##### Verification
- Local integrity check on the edited tex with the Drive cp4_dev values: 0 untraced, CITE still 7, PENDING 21.
- Full checks once: ruff, pytest, audit --history, 12 dry runs. Commit, push, PR, subscribe. After merge: Dhanush reruns notebook 25 (CPU).

#### Notebooks 20 + 25 rerun on main `8e3bf9e` (3 Dec, 16:52 UTC; CPU, 0.0031 h, 0.0 CU)
- integrity.json: 110 numbers, 232 table values, 12 declared, **0 untraced**; claim words 0; secrets 0; RESULTS.md found; PENDING 21, CITE 7, VC 0 → pass false only because of those tags (expected).
- Next (on Dhanush's word): docs PR recording both runs in TESTING.md (+ RESULTS.md copy from Drive into docs/); FLOPs small PR; line-153 wording; Overleaf; A100 decision.

#### Status after restart: check-in `trig_0197RJtKKbyF3YQBv6dhRs1j` deleted; #83 still open, clean, head `c583f4b`. Only step left: tell Dhanush #83 is ready to merge (no further action until he merges).

#### Status 16:20 UTC 3 Dec: PR #83 (PR-25b, trace manuscript numbers) green on `c583f4b`
- 6 test jobs + SonarCloud pass (0 issues after the S1192 fix), Codex no findings, no review threads, mergeable clean.
- On leaving plan mode: delete check-in `trig_0197RJtKKbyF3YQBv6dhRs1j` (16:51); tell Dhanush #83 is ready to merge; after merge he reruns notebook 20 then 25 (CPU); line-153 wording is his call.

#### PR #82 merged by Dhanush (3 Dec 15:40 UTC, main `f7a86fd`)
- On leaving plan mode: `git fetch origin main`; `git checkout -B claude/nice-curie-3tzxzr origin/main`; `git push -u origin claude/nice-curie-3tzxzr` (fast-forward; no force). The 3 local commits ahead are #82's, already in main (squash) — check `git diff origin/main` is empty for them first.
- Tell Dhanush: branch synced; next for him: notebook 25 (CPU), Overleaf build, lead's A100 decision. Next for me (on his word): FLOPs small PR or `% source:` marks for the 41 untraced numbers.

#### Check-in 20:58 UTC 2 Dec: PR #82 still green on `dce78b5` (6 test jobs + SonarCloud success, 0 open Sonar issues, mergeable clean). Codex thread 4775314435 still unresolved (outdated). Check-in `trig_01UWLHGsCbSMByCF6dUiuUdX` has fired (one-shot). On leaving plan mode: resolve the thread; tell Dhanush #82 is ready to merge.

#### Status 20:43 UTC 2 Dec: PR #82 (RESULTS.md + CP6 criterion-2 input) green on `dce78b5`
- 6 test jobs + SonarCloud (analysed `dce78b5`) pass; mergeable clean. On leaving plan mode: resolve Codex thread 4775314435; delete check-in `trig_01UWLHGsCbSMByCF6dUiuUdX`; tell Dhanush #82 is ready to merge.

#### Status 19:48 UTC 2 Dec: PR #81 green on `ab812c3` (6 test jobs + SonarCloud, mergeable clean). On leaving plan mode: resolve Codex thread 4773899335; tell Dhanush #81 is ready to merge. No further check-in.

#### Status 19:06 UTC 2 Dec (check-in): PR #81 head `ab812c3` — SonarCloud passed on the head (0 issues); 6 test jobs still in progress; mergeable_state unstable (pending checks). On leaving plan mode: re-arm a check-in ~40 min; when tests are green resolve Codex thread 4773899335 and tell Dhanush #81 is ready.

#### PR #80 merged (main `00abe78`). Open PR-25 (Dhanush: "merged 80, open PR-25")
- Rebase `local/pr-25` (`b8f1539`, one commit) onto `origin/main`; `checkout -B claude/nice-curie-3tzxzr`; rerun full checks (ruff, pytest, audit, 12 dry runs) since main moved; push (fast-forward over the merged branch); open PR-25 with the body (what, the real-manuscript numbers, checks, "notebook 25 runs after notebook 20"); subscribe; 50-min check-in.

#### Status 17:42 UTC 2 Dec (check-in): PR #80 head `65f17aa`: 3 test jobs green, mergeable clean, SonarCloud 0 open issues but its last analysis is of `67572be` (16:52); no SonarCloud run and no second CI workflow run appeared for `65f17aa`. Can't re-trigger (check-suite writes refused; no empty commits).
- On leaving plan mode: resolve Codex thread 4772588240; tell Dhanush #80 is ready to merge on the green tests, and that SonarCloud didn't analyse the last commit (he can re-run it from SonarCloud's dashboard if he wants it before merging; the next push (PR-25) triggers a fresh analysis anyway). No further check-in (nothing left to watch but the merge event).

#### Status 17:05 UTC 2 Dec: PR #80 head `65f17aa` (P2 fix pushed, thread replied); CI on the old head `67572be` completed; CI on `65f17aa` still running; check-in `trig_01EXF5eDDMWjWPZ1oFsmDxE3` at 17:41. Nothing to do until it finishes.

#### PR #80 Codex P2 (Dhanush: "push the P2 fix to 80 now")
- `reporting/phase_c_stats.py` `run`: for each head, also compute `p1_head_stats(rows, f"{head}_probe", version)` on the same rows (same stratified bootstrap) → `p1[head][version]["probe"] = {"images", "mean_acc"}`.
- `reporting/tables.py` `_p1_rows`: per version, emit model `mean_acc_estimate/lo/hi`, probe `probe_mean_acc_estimate/lo/hi`, and McNemar `vs_probe_p`, `vs_probe_p_holm`.
- `reporting/results_md.py`: add a C1 matrix row "P1: detection model vs its CLIP probe (McNemar, Holm)" reading `vs_probe_p_holm`.
- Tests: L4 fake world (`tests/test_reporting_registry.py`) — probe CI present and ordered; `tables.phase_c` rows include probe and p rows; PENDING path unchanged.
- Checks: targeted, then full (ruff, pytest, audit, 11 dry runs); TESTING line; commit; push; reply on thread 4772588240; resolve after CI.

#### Status 16:31 UTC 2 Dec: PR #80 at `e10e352` — SonarCloud quality gate FAILED (2 BLOCKER bugs, S8508)
- My S7519 fix (`dict.fromkeys(keys, CP5_MAP)` / `dict.fromkeys(..., HR)`) shares one mutable dict across keys in `reporting/fake.py` lines 34 and 61. Fix: `{m: copy.deepcopy(CP5_MAP) for m in tables.MAPS}` and the same for `HR` (a per-key copy satisfies both S8508 and S7519).
- Blocker → push without asking: rerun the targeted tests and the notebook 20 dry run, then the full checks; TESTING line; commit; push.
- Still open: Codex P2 (probe accuracy in the Phase C rows) answered on thread 4772588240; waiting for Dhanush's word on push-now vs next PR.

#### PR-20 (Dhanush: "start PR-20", 2 Dec): tables, figures and RESULTS from an explicit input registry — CPU notebook 20

##### Context
- `docs/ANALYSIS_PLAN.md` §5 (frozen): every reported number comes from a named result file, never a glob; a missing or mismatched input is `\PENDING{file}`; Phase C main tables need one code hash + one GPU label; the 1 Dec T4 gate files appear only in a table labelled "T4 gate attempt (not used for results)"; every row carries `split`, `version`, `hardware`; `docs/RESULTS.md` lists source file, row and SHA-256 per output, plus a claims–evidence matrix C1–C4 (experiment, value with CI, pre-registered criterion, PASS/FAIL/PENDING).
- Today: all Phase C test-set results are PENDING (T4 gate FAIL). Results that exist and are final: CP4 dev split (L4), CP5 faithfulness + token deletion, CP6 analysis (P6 reports), CP8 generation. Nothing touches `src/`, `configs/` or notebook 17.

##### Code (top-level `reporting/`, outside the Phase C hash)
1. **`reporting/inputs.py`** — the explicit registry of non-Phase C files: a dict `name → (Drive-relative path, provenance label)` for `cp4_generalization_gate_seed42.json`, `cp4_generalization_gate_seed42_ctx.json`, `cp5_evidence_faithfulness_seed42.json`, `cp5_token_deletion_seed42.json`, `cp6_analysis_seed42.json`, `cp8_generation_seed42.json`, `phase_c_gate_seed42.json` (T4 table only). `load(root, name)` → `{data, file, sha256}` or `registry.pending(...)` (reuse `registry.pending`, `registry.sha256`). A required key path missing → PENDING with the path named.
2. **`reporting/tables.py`** — pure builders, each returning rows (`dict`, every row with `split`, `version`, `hardware`, `source`, `sha256`, `key` = JSON path) and the table's own `pending` list:
   - `p1_test` / `p2_test` / `p3_test` / `seeds` — from `phase_c_stats.run` (PR-21) and the Phase C blocks via `registry.phase_c_blocks`; today all PENDING;
   - `cp4_dev` — the dev-split rows (detection, unified CP3, both probes; raw + harmonized; P2 dev for the final ctx model), labelled `split=dev`, `hardware=L4`;
   - `faithfulness` — CP5 EPG ratios (validation + P6 parts), token deletion verdicts;
   - `explanations` — CP6 GR, HR-E, HR-GT (verdict / region split), image baseline, template as run vs fixed;
   - `cp8_generation` — kept/dropped, drop rule FAIL, tar hash (P7 metrics PENDING);
   - `t4_gate_attempt` — the 1 Dec gate values, titled "T4 gate attempt (not used for results)".
   - `write_csv(rows, path)` and `write_tex(rows, path, columns)`; a PENDING cell is written `\PENDING{<file>}`; numbers formatted from the stored value only (no rounding before writing the CSV; TeX rounds to 4 decimals).
3. **`reporting/figures.py`** — thin wrappers that set `eviground.viz.DPI = 300` at runtime and save PNG + PDF: P1 per-generator figure via `viz.p1_figure` (PENDING → no figure, logged), CP6 HR-GT verdict-vs-region bars, CP5 EPG-ratio bars. Nothing redrawn from typed numbers.
4. **`reporting/results_md.py`** — `render(outputs, matrix)` → Markdown: per output its file, key path and SHA-256; the claims–evidence matrix C1–C4 (spec §11: C1 by P1–P5, C2/C3 by P6 + ablation 5, C4 by everything incl. P7) with each row's value, criterion and PASS / FAIL / PENDING read from the tables (C1 PENDING today; C2/C3 rows from CP5/CP6 with their recorded verdicts).
5. **Notebook `20_report.ipynb`** (CPU, ≈0.01 CU estimate; generator `make_nb20.py` in the scratchpad, setup copied from `make_nb21.py` incl. the `reporting` import assertion): stage inputs read-only from Drive, build tables, figures and `RESULTS.md` into `runs/report/` (Drive); the notebook never commits — RESULTS.md goes into the repo by a later docs PR. Dry run: a fake Drive with the seven files (shapes copied from the real ones), asserts T4 rows never enter a main table, a deleted input becomes `\PENDING{…}`, and SHA-256 values are listed.
6. **CI**: notebook 20 dry-run step; ruff already covers `reporting`.

##### Not in this PR (stated in the PR)
- FLOPs via `FlopCounterMode` (needs the checkpoint; later small PR); latency/memory come from notebook 17 `timings` (PENDING).
- Ablations (CP9), P4/P5/P3b tables beyond PENDING stubs.

##### Tests (`tests/test_reporting_tables.py`)
- missing file → PENDING with its name; missing key → PENDING with the key path;
- T4 gate rows only in `t4_gate_attempt`, never in `p1_test`/`cp4_dev` (and a T4-labelled Phase C block is refused by the registry, already tested);
- every row has `split`, `version`, `hardware`, `source`, `sha256`;
- TeX writer emits `\PENDING{file}` and the CSV keeps full precision;
- RESULTS.md lists each source's SHA-256 and the C1–C4 matrix states;
- `inputs` never globs (the registry is a fixed dict; a stray file in the folder is ignored).

##### Verification and PR
- ruff (`src tests reporting`), full pytest, `repo_audit --history`, dry runs 14, 15, 16, 17, 17b, 17c, 18, 18b, 19, 20, 21; TESTING entry; push; PR; subscribe. Dhanush then runs notebook 20 on a CPU runtime; I read `runs/report/` and open the RESULTS docs PR.

#### Status 14:28 UTC 2 Dec: PR #79 merged by Dhanush
- Unsubscribed automatically; no check-in pending. Next on leaving plan mode: fast-forward the branch to main, then PR-20.

#### Status 10:22 UTC 2 Dec: PR #79 (docs: T4 gate FAIL, 3.01 CU by balance 17.51 → 14.5) green on `1185710`
- 6 CI jobs + SonarCloud pass, Codex no findings, mergeable clean. On leaving plan mode: delete check-in `trig_017HquKypF97XJu6xgbfuAQc`; tell Dhanush #79 is ready to merge. Then PR-20.

#### Status 10:01 UTC 2 Dec: PR #78 merged by Dhanush; main = `bb63c397f936`
- Unsubscribed automatically. Next on leaving plan mode: restart the branch from main; PR-20 (tables, figures, RESULTS on the registry), then PR-25 (notebook 25, text-only checks).

#### Status 09:42 UTC 2 Dec: PR #78 green on `18846f4` (the four \VC checks resolved from export.arxiv.org)
- 6 CI jobs + SonarCloud pass (0 new issues); mergeable clean; no new review comments. Nothing to do: Dhanush merges. Next: PR-20.

#### Status 09:12 UTC 2 Dec: PR #78 (manuscript) green on `7d1612f`
- 6 CI jobs pass, SonarCloud 0 open issues, mergeable clean.
- On leaving plan mode: resolve Codex threads 4767000104 and 4767000093; delete check-in `trig_01EMGkUTNA4PLjEtc42pTS17`; tell Dhanush #78 is ready to merge. Notebook 25 checks text only (Dhanush). Next: PR-20.

#### Status 08:40 UTC 2 Dec: PR #77 green on `ca6c316`
- 6 CI jobs pass, SonarCloud passes with 0 open issues, mergeable clean.
- On leaving plan mode:
  - resolve Codex threads 4766525629 and 4766525660;
  - delete check-in `trig_016MhzY5ZBQ2LNWLpmMcaabm`;
  - tell Dhanush #77 is ready to merge;
  - then start PR-20 (tables, figures, RESULTS) locally.

#### PR #77 (PR-21) — Sonar fixed in `7f7defb`; two Codex P2s on `cbd05bc` (both real)
1. **Incomplete provenance** (`registry.py`): a block without `_provenance.code` or without any hardware field becomes PENDING (`"incomplete provenance"`) before the consistency check. Test.
2. **P1 CSV not bound to its block** (`phase_c_stats.py`):
   - record the CSV's SHA-256 in `out["inputs"]`;
   - accept the CSV only if it **reproduces its block**: the block's `csv` field names this file, and for every head and version, the CSV's per-generator image counts and its recomputed `mean_acc` equal the block's `table` (to 1e-9);
   - otherwise mark the CSV PENDING ("CSV does not reproduce its block").
   - Tests cover a stale CSV, a wrong name, and the hash recorded.
   - For the batched notebook-17 PR: store each CSV's SHA-256 inside its block (stronger binding).
- P2s don't start a push on their own: implement locally, reply on both threads, ask Dhanush whether to push before merge (recommended, since #77 hasn't merged and the fix is small).

#### Status 06:23 UTC 2 Dec: PR #76 (PR-0 analysis plan) green on `d97226b`
- 6 CI jobs + SonarCloud pass (0 new issues); mergeable clean. Codex P2 (timing claim) fixed in `676c2a5`; fact check fixes in `d97226b`.
- On leaving plan mode: resolve Codex thread 4765458307; delete check-in `trig_01PJtN7NhJKR6S68P2eoMqRz`; tell Dhanush #76 is ready to merge. Then build PR-21 locally; open it after #76 merges.

#### Final plan (uploaded `EviGround_final_plan.md`, 2 Dec): build CPU notebooks 21, 22, 20, 25 now; nothing touches notebook 17, `src/` or `configs/`

##### Context
- Phase C is paused (T4 gate FAIL on G3; wait for an L4). The remaining CPU work (statistics, human study, tables/figures/RESULTS, manuscript integrity) can be built now **outside the Phase C code hash** (`phasec.CODE_PATHS = src, configs, notebooks/17…` — verified), so it can merge any time without invalidating Phase C blocks.
- D1 (P2 `heads` in notebook 17) needs the lead's yes → not touched. D4 → notebook 24 later. 26 after the cp8 block. A100 question stays with the lead.

##### Verified before planning
- `CODE_PATHS` as stated; `pyproject` packages come from `src/` only and pytest `testpaths = ["tests"]` → a top-level `reporting/` needs `pythonpath = ["."]` under `[tool.pytest.ini_options]` (pyproject is outside the hash). CI lints `ruff check src tests` → add `reporting` to the CI ruff line and to the local check command.
- `requirements.txt` uses lower bounds only (Colab ships its own stack) → add `statsmodels` and `krippendorff` as **exact pins** as the plan asks, with a one-line comment (they are not in Colab's base set the same way); I'll say so in the PR.
- `make_nb17.py` lives only in my scratchpad (not needed here; notebook 17 is not touched).

##### Package `reporting/` (top level; one small PR per notebook, each with tests, a notebook generator in the scratchpad, a dry run, CI step, TESTING + EXPERIMENT_LOG entries)
1. **PR-21 statistics — `reporting/stats.py` + notebook `21_statistics.ipynb` (CPU)** (built first: 22 and 20 use it):
   - `seed_summary` (mean, sample std over 42/123/2026); `bootstrap_ci` (10,000 resamples, fixed seed, percentile; stratified option; cluster option); `mcnemar_exact` (two-sided, discordant pairs); `paired_bootstrap_diff`; `holm` (raw + adjusted, one family per table); `pooled_iou_ci` (resample images, recompute IoU/F1 from summed TP/FP/FN); P1 stratified by generator × label then averaged over generators; P3 clustered by `brgen.source_id`.
   - Diagnostics, labelled: `ece` + reliability bins, threshold sensitivity (0.5 stays reported), per-generator tables.
   - Tests: vs `scipy.stats.binomtest`/`wilcoxon`, `statsmodels` `mcnemar`/`multipletests`, permutation invariance, binomial CI vs analytic (Clopper–Pearson / normal), a small coverage simulation (seeded, fast), pooled-IoU recompute vs `tiled.pooled`.
   - Notebook 21 reads only through the registry (PR-20's) — until then it runs on the CP3–CP8 files that exist and writes `runs/report/stats/*.json`; Phase C inputs missing → `PENDING`.
2. **PR-22 human study — `reporting/human_study.py` + `22_human_study.ipynb` (CPU)**:
   - Packets per D5: 50 P6_mllm images (seeded draw, frozen by SHA-256 in `eval_subsets.json`-style record under `runs/human_study/`), 4 systems (grounded final, no-verifier first pass, template, image baseline) = 200 reports; same images for all systems; per-rater random order (seeded per rater id), system hidden, a separate answer key, 5 unscored calibration items, rubric (correctness, usefulness, clarity, 1–5), consent text. Outputs: one CSV/HTML packet per rater + `answer_key.json` (never in the packets).
   - Analysis (after ratings come back): Fleiss' kappa per criterion (statsmodels), percent agreement, Krippendorff's alpha ordinal (sensitivity), per-system mean with bootstrap CI, paired Wilcoxon by image with Holm.
   - Tests: blinding (no system name / variant hint in packet text), every rater sees all 200 + 5, answer key round-trips, kappa/alpha vs the libraries, deterministic packets per seed.
   - Flag in the PR: the author is not a rater; ethics clearance at KL University is Dhanush's to check before collecting ratings. Packets hold dataset-derived image uids only; images come from the P6 tar on Drive, never committed.
3. **PR-20 tables/figures/RESULTS — `reporting/registry.py`, `tables.py`, `figures.py` + `20_report.ipynb` (CPU)**:
   - **Explicit input registry** (`reporting/registry.yaml`): each input's Drive path, expected keys, required provenance (Phase C: GPU = L4 + expected code hash; T4 gate files only in the labelled "T4 gate attempt (not used for results)" table); never globs `runs/phase_c/`; a missing or mismatched input → `\PENDING{file}`.
   - Sole writer of `runs/report/tables/*.{csv,tex}`, `runs/report/figures/*.{png,pdf}` and `docs/RESULTS.md` (RESULTS.md written by the notebook to Drive and copied into the repo by a docs PR — the notebook never commits). Every row carries `split`, `version`, `hardware`; RESULTS.md lists source file, row and SHA-256 for each output; claims–evidence matrix C1–C4 (experiment, value with CI, pre-registered criterion, PASS/FAIL/PENDING).
   - Tables and figures as listed in the plan; reuse `eviground.viz` with `viz.DPI = 300` set at runtime; PDF vector. Efficiency: FLOPs via `torch.utils.flop_counter.FlopCounterMode` on the real checkpoint on CPU (2 FLOPs per MAC, stated), latency/memory from notebook 17's `timings` (PENDING now).
   - Acceptance: runs today on CP3–CP8 results and produces every table, with `PENDING` where Phase C is missing. Dry run on a fake registry. Tests: PENDING on a missing file, provenance refusal (T4 file in a main table), no glob of `runs/phase_c/`, SHA-256 listing.
4. **PR-25 manuscript integrity (CP10) — `reporting/integrity.py` + `25_integrity.ipynb` (CPU)**:
   - First commit the manuscript `.tex` (my draft `…/scratchpad/manuscript/eviground_draft.tex`) under `paper/` — **Dhanush confirms which version** before it is committed.
   - Checks: 15 seeded random numbers traced to a table CSV row and run folder; input SHA-256 recomputed; fail on any `\PENDING`, any claim word (outperforms, state-of-the-art, generalizes, robust) without a matching matrix row, any token pattern found by `git grep` (reuse `repo_audit`'s patterns); availability statement and release checklist present.

##### Additions (Dhanush, on acceptance) — they override the sections above where they differ
1. **PR-0 first: `docs/ANALYSIS_PLAN.md`**, frozen and dated (2 Dec 2026), before any stats code. It covers:
   - every test, resampling unit, CI method, correction family, seed rule and diagnostic exactly as in PR-21;
   - the human-study design (D5 plus the stratification below) marked **"proposed, pending the lead's approval and the KL University ethics question"** — not frozen; frozen later by a dated amendment once approved;
   - the registry rules.
   - Later changes only as dated amendments, never edits.
2. **Notebook 22 is split:**
   - `22_human_study_packets.ipynb` (packet generation) comes first;
   - `22b_human_study_analysis.ipynb` (analysis) comes later, once ratings exist.
3. **(Proposed, pending approval as above; packets are not generated until then.) The 50 images are stratified to include at least 15 wrong-verdict images** (detector verdict ≠ ground truth on P6_mllm). The rest are drawn seeded from the correct-verdict ones, and the uid list is frozen by SHA-256 before any packet is written.
4. **Dependencies:**
   - `reporting/requirements.txt` holds `statsmodels` and `krippendorff`, pinned. Only the reporting notebooks and CI install it.
   - The root `requirements.txt` is unchanged, and nothing notebooks 17–19 install changes.
5. **Imports:**
   - each reporting notebook inserts `sys.path` to the repo root, then asserts `import reporting` resolves to the repo copy;
   - a test imports `reporting` from another working directory;
   - plus `pythonpath = ["."]` for pytest.
6. **Registry:** instead of a hardcoded hash, it checks that all main-table Phase C blocks share **one code hash and one GPU label**, and it refuses a mix.
7. **One batched PR later for all notebook 17 / `src` changes,** then a git tag before Phase C restarts:
   - D1 (P2 `heads`);
   - A100 support with off-Colab mode;
   - a **17b-style parity step for the A100** with the same pass rules, run before the gate.
   - Nothing runs until the lead approves that rule. Not built now.
- **Order now:** PR-0 → PR-21 → PR-20 → PR-25; PR-22 (packets) code may be built and dry-run, but packets are generated only after the lead approves the design and the ethics question is settled; PR-22b once ratings exist.

##### Checks per PR
- ruff on `src tests reporting`; full pytest; `repo_audit --history`; the new notebook's dry run plus the standing dry runs (14–19, 17b, 17c, 18b). TESTING + EXPERIMENT_LOG (CPU, 0 CU for the sandbox build). Dhanush merges each.

##### Not now
- D1 (notebook 17 P2 `heads`), notebook 24 (Phase F, after D4 and a GPU go), notebook 26 (after the cp8 block), the A100 route (lead).

#### Dhanush (2 Dec): "A100 on my cloud provider at 104/hour — can I run 17 on it?"

##### Context
- The T4 gate failed (G3, fp16 shifts the detection model toward "real"). Phase C waits for an L4; Colab has none. He found an A100 outside Colab (a cloud provider, 104/h; currency assumed ₹ — confirm).
- **A likely candidate; the parity step decides.** The A100 runs bf16, like the L4 the models were trained and CP4-scored on. But the T4 difference is not simply fp16: Test B showed T4 fp16 and fp32 agree with each other (299/300) while both differ from the L4 bf16 result by about 4% (real-verdict agreement 0.9567 / 0.96). So the A100 may or may not match the L4; a 17b-style parity step with the same pass rules decides, before the gate. A100 ≠ L4, and the lead's rule is "one hardware, use an L4 when one is free" → **the lead must approve the A100 route and its parity rule**.
- **Today the code refuses it:** `phasec.gpu_setup` accepts only 'L4'/'T4' (`GPU_DTYPES`); `session.CU_RATES` has no A100; notebook 17 assumes Colab (Drive mount, Colab Secrets, `runtime.unassign`). `env.get_paths` already reads paths from environment variables and `get_secret` falls back to env vars, so off-Colab is mostly config.

##### Proposed (all needs the lead's OK first; nothing runs before)
1. **Rule (lead):** Phase C on an A100 in bf16, labelled "A100 bf16"; the existing seed-42 gate (G1–G4, same L4 references, same margins) is reused as its acceptance check; FAIL → stop, wait for an L4. Whole Phase C on the A100, never mixed. Spec card + CHECKPOINTS entry before the run.
2. **Small PR (before the restart; the T4 attempt is over, Phase C restarts from scratch — the lead confirms the freeze allows it):**
   - `phasec.GPU_DTYPES['A100'] = 'bf16'`; `gpu_setup('A100')` → bf16, both probes, label "A100 bf16"; tests.
   - Notebook 17 (generator): `GPU_CHOICE='A100'` allowed; off-Colab mode: no `drive.mount`/`userdata`/`unassign` when not in Colab; paths from `EVIGROUND_DRIVE_ROOT` / `EVIGROUND_LOCAL_DATA`; GitHub token from an env var; a `COST_PER_HOUR` setting (₹) instead of CU for the cap/ledger (cap in ₹ or hours, lead decides).
   - A short `docs/RUN_OFF_COLAB.md`: how to copy the Drive inputs (verified tars ≈ 14 GB for p1/p2/p3/p3b/p4 + P6 cache, checkpoints, probes, bundles, eval_subsets, CP4 records, dev split) with rclone using his own Google login, and copy `runs/phase_c/` back afterwards. Tokens only as environment variables on his machine, never in the repo.
   - Checks: ruff, pytest, audit, dry runs; the dry run also exercises the off-Colab mode.
3. **Cost (estimate):** Phase C ≈ 4.3 h on an L4; an A100 is ≈ 2–3× faster for this inference → ≈ 1.5–2.5 h of scoring + ≈ 0.5–1 h setup and data copy → **≈ 2–3.5 h ≈ ₹210–360**. The gate (stage A) alone ≈ 30–45 min ≈ ₹50–80.
4. **Before paying:** confirm the instance has an A100 (40 or 80 GB), ≥ 12 GB RAM and ≥ 60 GB disk, Python ≥ 3.10, and outbound access to GitHub, Hugging Face and Google Drive.

#### Phase C T4 gate result (1 Dec): **FAIL on G3** — stop, wait for an L4 (pre-registered; no retry, no tuning)
- G1 PASS (4/4 done, 0 non-finite). G2 PASS 0.5082518788 (= the 17b T4 value exactly → pipeline reproduces 17b). **G3 FAIL: detection P1 raw mean acc 0.719 < 0.7546** (L4 0.7846, −0.066). G4 PASS 0.9994 (L4 0.9961).
- Reading: on the T4 the detection model calls more images real (real acc up, mean acc down) → generated recall falls; consistent with fp16 shifting borderline scores at the 0.5 threshold (same pattern as 17b flips). 20,000 images per side: not sampling noise; test vs dev images of the same distribution.
- Reported: unified s42 P1 0.86755 / real 0.9898 (CP3 ref 0.8810 / 0.9876, not gated); P2 all 2,434 IoU 0.5216.
- Compute: record 2.3254 h → 2.976 CU by rate (whole session incl. the stopped attempt); balance after needed. Runtime released.
- Next (on approval): (1) read Drive `phase_c_gate_seed42.json` + `block_det_p1.json` (per-generator acc / acc_real / acc_generated vs CP4) to describe where the drop is — report only, no new decision; (2) docs-only PR (TESTING, EXPERIMENT_LOG ledger row, CHECKPOINTS gate FAIL) — ask whether the freeze allows a docs merge now; (3) Phase C waits for an L4: on the L4 every block reruns (gpu in provenance), the gate reruns there.

#### Phase C: s42_p1, s42_p2, s42_p3 done; p3_brgen staged (6,000 rows, 2.12 min); model reload = detection model for det_p1 (last stage A block, ≈40–55 min), then the gate. Answer only.

#### Phase C: 39 min into s42_p1 rerun, no output, balance 16.18 (1.35 CU used) (answer only)
- s42_p1 estimate 0.9 L4-CU ≈ 25 L4-min → ≈35 T4-min; so 39 min is past the estimate but not alarming. Likely cause: CPU-bound decode + harmonize (JPEG re-encode of 10,000 generated) on a standard T4's 2 vCPUs vs 12 on the L4; the T4/L4 ratio 1.41 from Test A was GPU-only.
- Check without stopping: Colab Terminal (left bar) → `nvidia-smi` (GPU-Util %) and `top` (python CPU %). Busy → keep waiting (give it to ~70 min). Both idle → hung: send screenshot.
- No change can merge now (freeze); a progress print would be a post-Phase C item.

#### Phase C: Dhanush interrupted s42_p1 at ~20 min and reran cell 5 (≈0.5 CU lost; nothing saved for the block). Now 12 min into the rerun: RAM 4.1 GB, GPU RAM 2.5 GB steady = working. Answer: wait, don't stop; first output ≈35–40 min after start.

#### Phase C run started (1 Dec, T4): log after 25 min (answer only)
- p1_subset staged (20,000 rows, 3.32 min); CLIP + EfficientNet loaded. The UNEXPECTED text-model keys and the timm 3→4-channel / unexpected-keys warnings are normal (vision tower only; trace-branch stem). Now inside s42_p1: the scoring loop prints nothing until a block ends (no tqdm in runner/phasec/tiled). Expected s42_p1 ≈35–40 min. Check life via Colab "View resources" (GPU util / RAM) or Drive `runs/phase_c/block_s42_p1.json` appearing. Don't interrupt.

#### Dhanush: "how long does cell 5 of 17 take" (answer only)
- Stage A estimates (L4 CU): s42_p1 0.9, s42_p2 0.35, s42_p3 0.25, det_p1 0.9 = 2.4 → 1.09 L4-h; × T4/L4 time per tile 1.411 (Test A) → ≈1.5 h of scoring on the T4. Plus first staging of the p1_subset (5.12 GB), p2 (1.69 GB) and p3_brgen (2.72 GB) tars inside cell 5 (≈10–20 min, estimate) → ≈1.7–2 h; ≈2.2–2.5 CU at 1.28/h. Estimates only; the block log gives real minutes.

#### Dhanush: "give new and enhanced 17" (answer only)
- Link to notebook 17 on main `13b239c` (has the seed-42 gate, verified), the cell 2 settings, what to check, and what happens on PASS/FAIL. No code change.

#### Status 13:33 UTC 1 Dec: PR #75 merged by Dhanush; main = `13b239c4b4c877885e2317a9f4ee6ac26aa60f85`
- Main freeze now on (src/, configs/, notebook 17) until Phase C fully ends. Next: Dhanush runs notebook 17 on a T4 (stage A + gate, ≈2.3 CU); I read the gate JSON and report.

#### Status 13:03 UTC 1 Dec: PR #75 (seed-42 gate) green on `4e2718f`; waiting for Dhanush's "go"
- All 6 CI jobs and SonarCloud pass (0 new issues); mergeable clean. Codex P2 (pin G2 to the frozen dev split `1e0792a8f474b54d302e504b785049d6da49a80cc3cc60af6f72981ce2841cbb`, split in PROV) fixed in `aef3aee` + `4e2718f`; thread resolved. Check-in deleted.
- Next: report to Dhanush; merge only on his go, then give the main sha; then Phase C stage A on a T4 (≈2.3 CU).

#### Lead's task (1 Dec, after #74 merged): one-seed gate in notebook 17 before the full T4 run

##### Context
- Dhanush wants to spend little CU on the T4 before knowing it behaves. Seed 42's stage A runs first and is a gate. On FAIL: stop, keep the record, and wait for an L4.
- **#74 and #67 are already merged** (`main` = `6104d63`), so this is a **new small PR** that merges before Phase C starts. Phase C has not started, so the main freeze is respected.
- All #74 items (the Codex fix, the pre-flight, PREFETCH 16, empty_cache, per-block peaks) are on main; this PR keeps them.

##### Gate criteria (pre-registered; references read from the CP4 record on Drive `cp4_generalization_gate_seed42.json` and CHECKPOINTS)
| | Check | Reference (L4) | Threshold |
|---|---|---|---|
| G1 | blocks s42_p1, s42_p2, s42_p3, det_p1 all done (or reused), no crash/OOM, 0 NaN/inf in their outputs | — | all |
| G2 | seed 42 P2 pooled edited IoU on the **486 P2 dev uids** (`cp4_dev_split.json`), from the P2 block's records | 0.5101339043 (final ctx model, CP4 G2) | ≥ 0.4601 (−0.05) |
| G3 | det_p1 P1 raw mean accuracy (the CP4 table definition) | 0.7846093750 | ≥ 0.7546 (−0.03) |
| G4 | det_p1 real accuracy on P1 raw real (mean over generators of `acc_real`) | 0.9961197917 | ≥ 0.9661 (−0.03) |
- **Reported, not gated:**
  - P2 IoU over all 2,434 images;
  - the unified s42 P1 raw mean accuracy and real accuracy, printed beside the CP3 values 0.8809895833 / 0.9875781250, with a note that those come from the CP3 model;
  - Test B's 0.930 on the 300 validation images, cited as support.
- All gate checks are one-sided (higher passes), and the thresholds are computed from the exact references.

##### Code
1. **New `src/eviground/eval/gate.py`** (new module; no change to existing logic):
   - `REFS` (the exact values above, with their sources), `MARGINS`, `STAGE_A = ('s42_p1','s42_p2','s42_p3','det_p1')`;
   - `non_finite(obj)` counts NaN/inf in nested results;
   - `verdict(log_blocks, results, refs=REFS)` returns `{'checks': {G1..G4: {value, threshold, reference, pass}}, 'reported': {...}, 'pass': bool}`. G2 reads `results['s42_p2']['p2_dev']['all']['iou_edited']`; G3/G4 read `results['det_p1']['table']['model']['raw']` (mean_acc; mean of per-generator acc_real).
2. **Notebook 17** (`make_nb17.py`):
   - `p2_block` adds `'p2_dev': runner.p2_summary([r for r in diag['edited'] if r['uid'] in DEV_P2], 'model')`, where `DEV_P2` comes from `cp4_dev_split.json`, which joins `NEEDED`.
   - **Block order:**
     - Stage A: s42_p1, s42_p2, s42_p3, det_p1;
     - the **gate cell**;
     - Stage B: cc, p3b, p4, p5_det, p5_uni, timings, cp8;
     - Stage C (a new cell before the record cell): s123_*, s2026_*.
   - Names, provenance, the cap and the between-block check stay unchanged.
   - **Gate cell:**
     - prints each value, its threshold and PASS/FAIL, and writes `runs/phase_c/phase_c_gate_seed42.json`;
     - on FAIL (not dry): `session.finish(OUT, ..., name='compute_phase_c.json', balance_start=CU_BALANCE_START)`, then `session.release()`, then `raise RuntimeError`, so Run all stops;
     - in the dry run it only records the verdict (the tiny model cannot pass) and asserts that the file exists.
3. **Tests:**
   - New `tests/test_phase_c_gate.py`:
     - PASS;
     - G1 FAIL (a failed block; a NaN in the outputs);
     - G2 on both sides of 0.4601, using only the dev uids (a bad non-dev record does not change it);
     - G3 FAIL; G4 FAIL;
     - the unified numbers never gate.
   - `tests/test_notebook_gpu_metadata.py`: stage A < gate < stage B < stage C, by block-name positions in the source.
4. **Docs:**
   - `docs/CHECKPOINTS.md`: a "Phase C T4 gate (pre-registered, 1 Dec)" section with the criteria and exact references, in this commit;
   - `TESTING.md` entry;
   - a spec card suggestion for Dhanush to accept.

##### Additions (lead, on approval)
- **G2 dev-uid count:** G2 fails with the reason "dev uids found N, expected 486" unless exactly 486 dev uids are in the P2 block's records (the count is stored in `p2_dev`).
- **Later cells need a PASS:** Stage B and Stage C cells start with `gate.require_pass(GATE_FILE, PROV['hardware_label'])`, which asserts that the file exists with `pass: true` and the same hardware label.
- **Gate JSON contents:** the verdict plus `hardware_label`, thresholds, references with their source file and its SHA-256 (the CP4 gate JSON on Drive and `docs/CHECKPOINTS.md`), and `CU_BALANCE_START`.
- **FAIL path:** `gate.on_fail(record, path, finish, release)` writes the JSON, then calls `finish()`, then `release()`, then raises. A test with stubs checks this exact order.
- (Status: `main` = `6104d63`; #67 and #74 are merged; the stale "Test C" section is removed.)

##### Verification and report
- ruff; pytest (full suite); audit; the dry runs of notebooks 14, 15, 16, 17, 17b, 17c, 18, 18b, 19; push; open the PR; subscribe.
- Report to Dhanush:
  - the gate numbers (thresholds);
  - the CI result and the head sha;
  - that the #74 items are on main;
  - that #67 and #74 were merged already;
  - an estimate of stage A on a T4: about 2.3 CU including setup.
- Merge only on his "go". Settings unchanged (T4, deviation, 9.7, 17.53/17.53).

#### Status 10:22 UTC 1 Dec: PR #74 green on `60761be`
- Pushed: `12c71a8` (Codex P2), `aa7c855` (the six items plus the ledger), `60761be` (SonarCloud S5778 MAJOR in `test_phasec.py`; full checks rerun: 625 passed, 9 dry runs passed).
- All 6 CI jobs and SonarCloud pass on `60761be`; SonarCloud has 0 new issues; mergeable clean.
- **On leaving plan mode:**
  1. resolve Codex thread 4751352452 via `gh api .../pulls/74/ccr/comments/4751352452/resolve`;
  2. delete check-in `trig_01DSL7bAiDSUKsaTzwXpncES` (10:29), since its job is done;
  3. report to Dhanush: CI green, head `60761be`, plus the S5778 fix. Merge only on his "go"; then give the final main sha.

#### Lead's 6 steps (1 Dec, ~09:40): #74 update — done locally, checks passed; commit + push left
##### Context
- The lead asked for one push to #74 with: the Codex fix; a resource pre-flight; PREFETCH 16 on a T4; empty_cache in a `finally` in `block()`; per-block peak GPU/CPU memory; tests, dry run and TESTING kept green. Also: report back, the notebook 19 / #67 answer, ledger rows. Merge only on his "go".
##### Done (uncommitted, on `claude/nice-curie-3tzxzr`, on top of `f44fd5d`)
- Cherry-picked `857f071` (Codex P2: `gpu_setup` refuses the deviation unless the 17b record has `pass: False` and all four failed numbers).
- `make_nb17.py` → notebook 17:
  - cell 3 checks RAM ≥ 12 GB (`/proc/meminfo`), free local disk ≥ 40 GB, GPU memory ≥ 14 GB (GB = 1e9), prints them, and asserts before any staging;
  - `PREFETCH` depth 16 on a T4, 64 on an L4 (not in PROV);
  - `block()` wrapper: resets the GPU peak, samples RSS every 0.5 s, and in a `finally` logs `peak_gpu_memory_gb` / `peak_cpu_ram_gb` (done/rerun/failed) and calls `empty_cache()`;
  - cp8 goes through the wrapper; dry-run asserts added.
- `tests/test_notebook_gpu_metadata.py`: a new source test.
- `docs/EXPERIMENT_LOG.md`: rows for the unattributed 2.22, Test A (0), Test B (0.29 by balance, 17.82 → **17.53**), plus the deviation decision note.
- Checks passed: ruff clean; pytest **625 passed**; audit 0 findings; dry runs 14, 15, 16, 17, 17b, 17c, 18, 18b, 19 **9 passed**.
##### Left on approval
1. `docs/TESTING.md` entry (the six items, the checks above).
2. Commit with the trailers; push; update the PR #74 body; reply on Codex thread 4751352452 (fix pushed); resolve it after CI.
3. Wait for CI (re-arm a check-in), then report to Dhanush:
   - the Codex finding and its fix;
   - CI status and the head sha;
   - 625 passed;
   - all six items done as written. Notes: no psutil dependency (`/proc` used); GB means 1e9 bytes; peaks are not logged for reused or cap-skipped blocks.
4. **Notebook 19 / #67:** #67 merged 28 Nov 07:25 UTC (`1b4c2f8`), before the full run, whose commit `8c91b24` contains it. The run had 0 generation failures, so the retry path had nothing to do. **No rerun needed: 0 CU.** "Merge #67" is moot; only #74 is left to merge on his "go".
5. Give the Phase C settings (17.53 for both at the first start; on a resume, `CU_BALANCE_START` = the balance shown then).

#### Status 08:53 UTC 1 Dec: PR #74 (T4 override, Test B fp16 recorded) green on `f44fd5d`
- 6 CI jobs + SonarCloud pass, mergeable clean. One Codex P2 (require pass False + all 17b numbers): fixed locally `857f071` on `local/deviation-p2`, answered on the thread, not pushed (P2 rule). Waiting for Dhanush: push the fix (CI ~15 min) or merge as is (fix after Phase C, since nothing merges during it).
- Check-in `trig_01Tv7xd4owRJ1FPURnXzxG7M` (09:31) remains.

#### Dhanush: "why did we never train for 100/1000 epochs measuring accuracy and loss?" (answer only)
- We did train: notebooks 06 (CP3, both models), 11 (context-crop fix), 13 (seeds 123, 2026); per-epoch loss/AUC/accuracy/mask F1/IoU in each run's metrics.csv, best checkpoint by validation, early stopping (patience 4).
- Epochs: unified 20 × 24,000 crops (15,000 steps), detection 15 × 16,000; runs plateaued (best epochs 15, 18, 12; seed 2026 early-stopped at 17), so more epochs would overfit. Frozen CLIP + LoRA converges fast.
- Cost: one 20-epoch unified run ≈ 3.4 CU training (≈ 5.2 session); 100 epochs ≈ 17 CU, 1000 ≈ 170 CU.
- "Predict" = evaluation notebooks 08/09 (done) and 17 (Phase C, pending).

#### Status 07:06 UTC 1 Dec: PR #73 green on `c158d5e` (6 CI jobs + SonarCloud 0 issues; Codex none; mergeable clean)
- On leaving plan mode: cancel check-in `trig_017C1JNQBQGbSKrDBmgrTtax`; tell Dhanush to merge #73, then run 17c on a T4.

#### Status 06:53 UTC 1 Dec: PR #73 (Test A record + Test B notebook 17c) on `c158d5e`
- Card `sg_6nbo8r0a14` accepted (rev 241). Codex: no findings on `8a0759f`. SonarCloud: 4 MAJOR S9073 fixed in `c158d5e` (full checks passed). CI rerunning; check-in `trig_017C1JNQBQGbSKrDBmgrTtax` at 07:39.
- Next: when green, tell Dhanush to merge, then run 17c on a T4 (CU_BALANCE_START = balance shown; 17.82 last reported; 2.22 CU unexplained drop since 20.04 flagged to him).

#### Lead's decision 1 Dec: Phase C on T4 as a labelled deviation; 17b stays FAIL. Order: Test A → (Dhanush) → Test B → override PR
- **Test A done (CPU, 0 CU):** `17b_t4_sensitivity.json` (sent; Dhanush uploads to Drive `runs/checkpoints/`; I can't write Drive). Real sample reconstructed, hash matched `c9933911…`.
  - Flips: 11 of 13 were images L4 already got wrong (10 false "edited", 1 "generated"): flip rate 11/30 = 0.367 where L4 wrong vs 2/270 = 0.0074 where right → flips cluster at uncertain images. Proxy: flipped "edited" calls had median marked share 0.0393 vs 0.087 not flipped. Distance to threshold not computable (no probabilities saved either side).
  - Real accuracy L4 0.900 (CI 0.863–0.933); T4 bounds 0.893–0.930, inside the CI.
  - Per-image IoU: mean L4 0.5314 vs T4 0.5231; CIs overlap (0.501–0.562 / 0.494–0.554); paired diff −0.0083, CI −0.0141 to −0.0029 (excludes 0: T4 slightly lower). |Δ| median 0.016, 95th pct 0.088, 1.3% over 0.2. Pooled P2 IoU diff −0.0019.
  - Per-class F1 not computable (no edited verdicts saved). Time T4/L4 per tile 1.411 → Phase C T4 estimate ≈ 9.45 × 1.28/2.2 × 1.41 ≈ 7.8 CU (+ setup).
- **Next:** CHECKPOINTS entry (docs PR after #72 merges, or stacked); ask Dhanush his balance → Test B only if ≥ 9 CU left for Phase F after Phase C (lead's condition: "balance after CP8 leaves ≥ 9 CU for Phase F"). Then override PR.

#### Guide says "it works on T4": can Phase C (notebook 17) run on a T4? (1 Dec)
- **Technically yes.** Notebook 17 already has `GPU_CHOICE='T4'` (fp16 autocast); notebooks 15, 17b, 18 and 19 all ran on T4s. Memory is not the issue.
- **What blocks it is our own pre-registered rule** (card `sg_7l6fqqbkw1`, Dhanush 25 Nov): `phasec.gpu_setup` refuses T4 unless `t4_parity_seed42.json` has `pass: true`. The 25 Nov parity run failed 3 of 4: real verdict agreement 0.9567 (13/300 flips, need ≥ 0.995), median |ΔIoU| 0.0160 (need ≤ 0.01), probe agreement 0.9867; pooled P2 IoU passed (0.50825 vs 0.51013).
- Why: the model was trained in bf16 on L4; fp16 on T4 shifts scores slightly, which flips images near the 0.5 threshold.
- **If Dhanush/guide decide to run on T4 anyway:** a small PR adding an explicit, logged override (e.g. `T4_DEVIATION = True` in cell 2, recorded in the result file and PROV, results labelled "T4 fp16, parity failed"), plus a spec card recording the deviation and the parity numbers, accepted before the run. Estimate: T4 slower (~1.5–2× per tile, estimate) at 1.28 CU/h → roughly 8–11 CU, ~7–9 h, across possibly 2 sessions; CU_CAP may need raising to fit all blocks.
- Decision is theirs; ask.

#### Manuscript draft (Dhanush's prompt `d35ce21a-manuscript_draft_prompt_1.md`, 30 Nov) — waiting for `references_cleaned.docx`

##### Context
- He wants a Springer `sn-jnl` LaTeX draft of EviGround from me (not Antigravity), limited to verified CP0–CP6 (+CP8 generation) results, `[PENDING]` for the rest, with a self-audit. Citations only from the 64-entry `references_cleaned.docx`, which is not in the repo, uploads or Drive; **he will upload it**.
- Delivery: **chat/artifact only, no repo change** (his choice).

##### Steps once the docx arrives
1. Read the docx (64 refs) in full; read `CLAUDE.md`, `docs/RESEARCH_SPEC.md` (EPG definition §10, verifier rules M6, architecture §7–8), `docs/CHECKPOINTS.md`, `docs/EXPERIMENT_LOG.md`, `docs/TESTING.md` from origin/main plus PR #72's branch (CP8 numbers), and `git log`.
2. Verify every prompt number against the files, e.g. 0.785/0.777/0.948 (detection), 0.881/0.864/0.969 (unified CP3), real retention 99.4–99.8%, ADM 0.56 / GLIDE 0.62 / VQDM 0.68 / BigGAN 0.71, probe 0.8136, P2 dev 486 images, edited-called-edited 97.5% (check: the record has 0.979 for the CP3 model; find the fixed model's figure), IoU 0.5101, CP5 (token deletion pass both; decoder SSIM 0.546; Grad-CAM++ EPG 1.38×), CP6 7/30, CP1 leak, CP8 129/21/14% and the full-run (126 kept, 0.16). List conflicts in the audit; files win.
3. Write the LaTeX (title/abstract `% PROVISIONAL`, intro, related work with `[CITE]`/keys from the 64 only, method, setup + verified-metrics table with `[PENDING]` rows, failure analysis, conclusion `% PROVISIONAL`, AI-use comment). No compute/Colab/schedule facts.
4. Self-audit outside the LaTeX: (a) PENDINGs, (b) CITE/VERIFY tags, (c) number → source file, (d) prompt vs repo conflicts, (e) no-invention confirmation.
5. Deliver as a file in the scratchpad sent to him (SendUserFile) plus a short chat summary; no commit.

#### Dhanush: "walk me through setting up notebook 17 in VS Code" (answer only)
- Google's Colab extension for VS Code: kernel picker → Colab → New Colab Server → pick accelerator (L4/A100 for paid). Same Colab GPU pool and CU, so it does not create L4 capacity.
- Unverified for us: `drive.mount` (Colab FAQ excludes local/Enterprise runtimes; extension not stated) and Colab Secrets (one guide says not available; cell 1 falls back to an unauthenticated clone if `userdata` fails). Steps: install VS Code + Jupyter + Colab extensions, clone/open notebook, connect a **CPU** server first and run a 2-line test (drive.mount, userdata.get), then switch to L4 only if both work.

#### Dhanush: "is it not connecting to L4 because it asks for GitHub authorisation?" (answer only)
- No. The GitHub prompt is Colab asking to read the repo to open the notebook from GitHub (or to save to it); it has nothing to do with which GPU is assigned. The GPU comes only from Runtime → Change runtime type and Colab's free capacity at connect time. Authorising is safe; just never use "Save a copy in GitHub".

#### Dhanush: alternatives to get an L4 for Phase C (Colab gives only T4) — answer only, his decision
- Phase C needs an L4 (bf16; the T4 parity run failed, so fp16 on T4 is refused by the pre-registered rule). About 4.3 h, the inputs on his Drive (~25–35 GB of verified tars + checkpoints).
- Options found (web search 29 Nov; prices change):
  1. **Keep retrying Colab L4** at off-peak hours (free besides CU already bought). No code change.
  2. **RunPod (or similar) L4**, about $0.44–0.69/GPU-h on RunPod's page; Modal about $0.80/h. ~4.5–5 h incl. copying the data → roughly $2–4. Needs a small PR: notebook 17 runnable off Colab (paths from env vars, no `drive.mount`/`userdata`/`unassign`, data copied from Drive with rclone or a Drive download), plus the token from that platform's secrets. Results copied back to Drive.
  3. **Google Cloud (Colab Enterprise / Vertex Workbench / Compute Engine G2) in asia-south1 Mumbai** (G2 listed there; not in asia-south2): the free-trial credit does not cover GPUs; needs a paid account and an L4 quota request, which personal accounts report being refused. Billed separately from Colab CU.
  4. **Kaggle:** no L4 found (T4 ×2 or P100), so it doesn't help.
  5. Not recommended: T4 in fp32 (would need a new parity test; much slower, CU cost likely 2–3× Phase C's estimate).
- Recommendation: 1 for a day or two; if it still fails, 2 (cheapest real L4), with my PR first.

#### Dhanush: "can I run 17 in VS Code" (answer only)
- Locally: no (needs an L4, the Drive mount for the ~25–35 GB test tars and checkpoints, Colab Secrets, `google.colab` calls in cell 1 and the release step).
- Through Google's Colab extension for VS Code (kernel on a Colab runtime): possible in principle, but not tested here; whether `drive.mount`, Secrets and `runtime.unassign` behave as in the browser is not verified by me. Recommend the browser for this 4 h, ~9.45 CU run.

#### Dhanush: "give new 17" (answer only)
- Main `8c91b24` has notebook 17 with the cp8 block (reads the verified `claims_edit` tar: 255 images, 126 masks; any count works); metadata asks for an L4.
- Settings: `CU_BALANCE_START` = `PHASE_C_BALANCE_START` = balance shown (20.04 if unchanged), `CU_CAP` 9.7, `GPU_CHOICE` 'L4'. Estimate 9.45 CU (~4.3 h). Main freeze for src/configs/nb17 until Phase C ends; docs PR #72 may merge any time.

#### Dhanush: "send me the spec cards info" (answer only)
- 4 open suggestions in the CP8 card (rev 239), all mine, none typed into: `sg_tbpawif6rs` (pins), `sg_59k70aqqug` (resume retry), `sg_1z0qgx9qf9` (two-stage load), `sg_b6r1mwho55` (drop-rule FAIL note). Summarise each; accept only on his word, one decide call each.

#### CP8 full run done (28 Nov, 11:40 UTC; T4; commit `8c91b24`) — read from Drive `runs/cp8/`
- 129 attempted: **126 kept**, 3 dropped (edit not visible: 000000015335 mean change 9.50, 000000029675 8.97, 000000172877 8.89; threshold 10.0); 0 generation failures; not stopped.
- Photos excluded by the mask rule: 21. Drop share (21 + 3)/150 = **0.16 → drop rule FAIL** (as recorded; 3/129 = 2.3% among attempted, descriptive).
- Median 25.86 s/image over all 129; peak GPU 12.826 GB; median 474,579 B/pair.
- Tar `claims_edit`: 255 images (129 real + 126 edited), 126 masks, sha256 `b4aa62fe97daed4b047b27395942a5a6c3f4b9ca52f2876c705aa6f9bd39eb0c`. Note: 129 real photos, not 150 (the 21 excluded photos are not in the tar).
- Compute: 0.989 h wall, 1.266 CU by rate; balance start 21.26; **end balance needed**.
- Eye-check sample (30 uids, seeded) contains 2 dropped pairs (015335, 172877): only 28 checkable. Flag for Dhanush: check the 28 and report 28, or redraw from kept pairs (a deviation). His call.
- Freeze over: the full run has ended, merges allowed again.

##### Next (after he gives the end balance)
1. One docs PR: `TESTING.md` (attempts 5–7, smoke, full run, all numbers above); `EXPERIMENT_LOG.md` ledger rows (failed attempts 0.33 + 1.12 incl. smoke, full run by balance); `CHECKPOINTS.md` CP8: drop rule FAIL (21/150 mask rule; 24/150 total), generation done, eye check and P7 metrics pending. Checks, PR.
2. Eye check by Dhanush from Drive `runs/cp8/pairs/` (dataset-derived images are not uploaded to artifacts).
3. Scoring: notebook 17's cp8 block, part of Phase C on an L4.

#### CP8 smoke test done (28 Nov) + lead's decision: FAIL on drop rule, still run 129
- Smoke: 2/2 kept, 0 failed; median 22.21 s/image; peak GPU 12.826 GB; median 405,112 B/pair; CU est 150 = 1.33, 100 = 0.94; session 0.1308 h = 0.167 CU by rate (balance pending). Fingerprint `d0d1c44914fb`. Plan sha256 `6db4e9d1…4288`: 129 edits, 21 photos without a 2–40% instance.
- **Decision (lead):** keep plan and rule; CP8 FAIL on drop rule (21/150 = 14%); run 129 (`SMOKE_ONLY=False`); report the 21 mask-rule exclusions and kept/dropped among 129 (descriptive) separately; card suggestion `sg_b6r1mwho55` laid (rev 239). No merges until the full run ends.
- **Balance 21.26** before the full run (Dhanush). 22.38 → 21.26 = **1.12 CU** for attempts 3–7 plus the smoke test (smoke alone 0.167 by rate). With the earlier 0.33 (22.71 → 22.38), notebook 19 so far = 1.45 CU by balance. Ledger rows go in the docs PR after the full run.
- **Freeze active now:** no PR merges (the docs PR with ledger rows waits until after the full run, or is docs-only and still held).
- **Later code (after the full run):** the results/report in notebook 19 cell 7 should print the 21 exclusions and the 129 kept/dropped split; check what cell 7 already prints from the record before changing anything.

#### Notebook 19, seventh attempt (28 Nov): `TypeError: KolorsInpainter.__init__() missing 'prompts' and 'negative'`. Not a code bug
- His Colab tab still shows the **old** notebook cells (cell 5 calls `KolorsInpainter(WEIGHTS)`), while cell 1's `git pull` loaded the new `src` from main. Weights already present (42 files in 0 s), so the runtime is kept.
- **Advice (answer only, no restart):** replace the line in cell 5 with the new call and run cell 5, then cells 6–8 (unchanged between versions). Next time open the notebook fresh from GitHub.

#### Status 10:18 UTC: PR #71 (two-stage Kolors load) ready to merge on `44753a4`
- All CI suites complete, SonarCloud 0 new issues, Codex no findings, mergeable clean.
- **On leaving plan mode:** cancel check-in `trig_01UzVUYPxf3DFa1mXe8R415P` (10:55); tell Dhanush to merge, then notebook 19 on a standard T4 (fresh), Run all; accept `sg_1z0qgx9qf9`.

#### Fix (28 Nov): Kolors on a 12.7 GB T4 — two-stage load, no CPU offload (Dhanush: High-RAM not offered on T4)

##### Context
- Colab gives Dhanush only 12.7 GB system RAM on a T4. `KolorsInpainter` loads ChatGLM-6B (~12.5 GB fp16) and the UNet (5.16 GB file, loaded fp32 then `.to(fp16)`) into CPU RAM for `enable_model_cpu_offload()`: ~18–28 GB peak → RAM crash in cell 5. No pairs exist, so the change can merge before the smoke test.
- The GPU (15 GB) holds each model alone: ChatGLM 12.5 GB, or UNet + VAE ~5.3 GB. The text encoder is only needed for ~17 distinct prompts + 1 negative.

##### Change (`src/eviground/data/inpaint.py`, notebook 19 via `make_nb19.py`)
1. **Stage 1, text encoder:** `ChatGLMModel.from_pretrained(d/'text_encoder', torch_dtype=fp16, device_map={'': 'cuda'})` — shards go straight to the GPU, RAM peak ≈ one 2 GB shard. Encode every distinct prompt with the fixed negative by calling the pinned pipeline's own `StableDiffusionXLInpaintPipeline.encode_prompt` on a small stub (`tokenizer`, `text_encoder`, `config.force_zeros_for_empty_prompt`) → the 4 tensors (prompt, negative, pooled, negative pooled), kept on the CPU. Then `del` the encoder, `gc.collect()`, `torch.cuda.empty_cache()`.
2. **Stage 2, denoiser:** `UNet2DConditionModel.from_pretrained(d/'unet', torch_dtype=fp16)` and the VAE the same way (no fp32 copy); pipeline built with `text_encoder=None`, moved to `cuda`; no CPU offload; attention slicing kept.
3. **`inpaint`** passes the cached tensors via `prompt_embeds=..., negative_prompt_embeds=..., pooled_prompt_embeds=..., negative_pooled_prompt_embeds=...`? No: the pinned `encode_prompt` leaves `text_proj` unset when embeds are given (UnboundLocalError). So the pipeline instance's `encode_prompt` is replaced by a lookup into the cache (keyed by prompt; an unknown prompt raises `KeyError` naming it).
   - The same fp16 GPU computation as before (offload also ran each model on the GPU in fp16), so outputs are the same model; only where weights wait between uses changes.
4. **API:** `KolorsInpainter(weights_dir, prompts, negative)`; notebook cell 5 passes the distinct prompts of the whole frozen plan and `ce.NEGATIVE`. Small pure helper `_encode_all(encode_fn, prompts, negative)` for the cache.
5. **Notebook 19:** RAM threshold `MIN_RAM_GB` 18 → 12; drop the High-RAM note and `machine_shape: "hm"` (and its test assertion), since standard T4 RAM now suffices. Intro states the two-stage load.
6. **Spec:** if card `sg_4xe6wnswpt` (accepted) mentions CPU offload, lay a one-line suggestion; Dhanush accepts.

##### Tests
- `_encode_all` with a fake encode function: each distinct prompt encoded once, negative passed every time, results on CPU.
- The lookup raises for a prompt not in the plan.
- The notebook source passes the plan's prompts to `KolorsInpainter`; no `enable_model_cpu_offload`; metadata test updated.
- Real Kolors cannot run in the sandbox (no GPU, no weights); stated.

##### Checks and PR
- ruff, pytest, audit, dry runs 14–19 once; TESTING entry (the RAM crash, 12.7 GB, the cause, the fix); PR with the main-freeze note; Dhanush merges, then Run all on a standard T4 (weights download again unless the runtime still has them).
- Carry the held Codex P2 fix (`local/hub-restart`, `9c8c17f`) into this PR.

#### Notebook 19, sixth attempt (28 Nov): system RAM crash while loading Kolors; the runtime has only ~12 GB (standard T4, High-RAM not on). No code change
- Kolors with CPU offload keeps ChatGLM-6B fp16 (~12.5 GB) + UNet (~5 GB) in system RAM, ~18 GB, so a 12.7 GB runtime cannot load it (cell 3 warns below 18 GB).
- **Advice (answer only):** Runtime → Disconnect and delete runtime → Change runtime type → T4 GPU **and** turn on **High-RAM** → Save → Run all (weights download again, ~25 min). If the High-RAM switch is greyed out / not offered, stop and tell me: fallback options are an L4 (comes with ~53 GB RAM; 2.2 CU/h) or a code change, his decision.

#### Notebook 19, fifth attempt (28 Nov): weights download cut off (`ChunkedEncodingError`, IncompleteRead on a ChatGLM shard). Not a code bug; no change
- A network drop from Hugging Face (shards 3–6 had slowed to ~0.7 MB/s). No pairs; nothing frozen.
- **Advice (answer only):** stay connected; re-run **cell 5 only** (the inpainter cell). `snapshot_download` skips the finished files and fetches the rest. Do not restart (nothing is imported that needs it) and do not delete the runtime (the 12+ GB done would be lost). If it fails again, re-run cell 5 again. Then run cells 6–8.

#### Status 09:22 UTC: PR #70 (hub pin reinstall) ready to merge on `d6c4bc4`
- All 6 CI jobs and SonarCloud pass (0 new issues); mergeable clean.
- One Codex P2 (restart if the hub was already imported): answered; fix `9c8c17f` held on local branch `local/hub-restart`, not pushed (P2 rule). A fresh runtime avoids that case.
- **On leaving plan mode:** cancel check-in `trig_01Hj9P3EXudDwi7RLZYJoFum` (10:02). Dhanush merges, then notebook 19 on a fresh T4 High-RAM runtime, `CU_BALANCE_START` = balance shown, Run all.

#### Notebook 19 third attempt (28 Nov): `NameError: OUT` in cell 6. Not a code bug; no change needed
- `OUT` is set unconditionally in cell 2. So the session restarted during Run all, and the queued cells 5–6 ran in a fresh session without cells 1–2.
- Cell 6 stopped at its first line, so **no pairs exist** and the freeze has not started.
- **Advice:** stay connected; Runtime → Restart session → Run all. The install is skipped and the weights are kept.
  - Disconnecting deletes the weights: about 25 min again, ≈ 0.2–0.3 CU.
  - If he leaves the runtime idle for long, disconnecting is cheaper.
- No PR. Waiting for his results and balance.

#### Status 08:44 UTC: PR #69 (peft removal) fully green on `1569f24`
- All 6 CI jobs and SonarCloud pass; Codex found nothing; it merges cleanly.
- The balance is **22.38**: the two failed notebook 19 attempts used **0.33 CU** by balance (22.71 → 22.38). It goes into the ledger with the smoke result.
- **On leaving plan mode:** cancel check-in `trig_011cgokDUikWN2PZenV5yV9a` (09:24), then tell Dhanush #69 is ready to merge.
- **Then:** Restart session (keeps the weights), Run all.

#### Notebook 19 second attempt (28 Nov): ImportError from Colab's peft at pipeline construction

##### Context
- **What worked:** the install (transformers 4.45.2, tokenizers 0.20.3); the weights download at the fixed revision (42 files, about 25 min); the ChatGLM text encoder load (7/7 shards).
- **What failed:** `StableDiffusionXLInpaintPipeline(...)` → diffusers 0.28.2 `register_modules` → `_unwrap_model` → `if is_peft_available(): from peft import PeftModel`.
  - Colab ships peft 0.21.2, which imports `accelerate.utils.memory.clear_device_cache`; that doesn't exist in our pin, accelerate 0.27.2.
  - Notebook 19 never uses peft (eviground imports it only lazily, in `models/semantic.py`, for the detector).
- No pairs were generated. Whether cell 4 froze `CP8_plan` doesn't matter: the plan hash doesn't depend on code. So the fix can still merge before generation.

##### Fix (small PR; the pins and the card stay)
- **`make_nb19.py`, the Kolors install step:**
  - uninstall peft (`pip uninstall -y peft`) when it is present, before anything imports diffusers;
  - add `or _version('peft') is not None` to the reinstall condition, so a restarted session also removes it.
  - **A session that already imported diffusers with peft present:** diffusers caches `is_peft_available` at import. So if peft was removed in a session where diffusers is already loaded (`'diffusers' in sys.modules`), print "Restart session, then Run all" and raise, as for a torch change.
  - Comment: Colab's peft needs accelerate ≥ 1.x; Kolors pins accelerate 0.27.2; peft is unused here.
- **Test:** notebook source check that the peft uninstall comes before the Kolors pins install, and that the reinstall condition checks peft.
- **Docs:** a TESTING entry with the run's facts (download about 25 min, text encoder loaded).
- **Checks:** once before the push. PR with the main-freeze note; Dhanush merges.
- **For Dhanush after the merge (no new weight download):**
  - Runtime → **Restart session** (not delete runtime: `/content/kolors_weights` stays);
  - Run all. The install step removes peft; `snapshot_download` finds the files and only checks them.
- **Ask him** for the balance now. The two attempts so far used T4 time.

#### Status 08:14 UTC: PR #68 (Python 3.13 stack + full weights rev) fully green on `499853d`
- All 6 CI jobs and SonarCloud pass; Codex found nothing; no threads; it merges cleanly.
- **On leaving plan mode:** cancel check-in `trig_0152zbUPTr6vPPQJQ6SpKbLy` (08:55), then tell Dhanush #68 is ready to merge (he merges).
- **Then Dhanush:**
  - accept suggestions `sg_tbpawif6rs` (pins) and `sg_59k70aqqug` (retry rule);
  - rerun notebook 19 from a fresh T4 High-RAM runtime with `SMOKE_ONLY = True` and `CU_BALANCE_START` set.

#### Notebook 19 smoke test stopped at the pin install (28 Nov): `tokenizers 0.19.1` has no Python 3.13 wheel

##### Context
- Cell 1's `pip install diffusers==0.28.2 transformers==4.42.4 huggingface-hub==0.23.4 accelerate==0.27.2 sentencepiece` exits 1 on Colab (Python 3.13).
- **Cause:**
  - transformers 4.42.4 requires `tokenizers>=0.19,<0.20`;
  - `tokenizers 0.19.1` (the last 0.19) ships no cp313 or abi3 wheel (checked on PyPI);
  - so pip builds it from source, which needs a Rust toolchain that Colab lacks.
  - The sandbox dry run on Python 3.13 hung in that build.
  - The other pins are fine: diffusers is pure Python; safetensors and sentencepiece have cp313 wheels.
- **Nothing was generated:** the plan is not frozen and there are no pairs. So the "no merges after the smoke test" rule has not started, and a fix to notebook 19 can still merge first. Notebook 19 is in `GEN_CODE_PATHS`, so a later change would block the resume.

##### Fix (one small PR, before any generation) — recommended: keep every pin, build tokenizers with Rust
- **`make_nb19.py`, cell 1:**
  - before the pin install, if `tokenizers==0.19.1` is not installed, install a minimal Rust toolchain;
  - then `pip install tokenizers==0.19.1`;
  - run every pip call without `-q` hiding the error: capture the output and print its last 30 lines on failure, then raise.
  - Nothing else changes, so the pins in the accepted card ("libraries pinned to that repository's requirements") stay exact.
  - The cost is a few minutes of build time on the T4 (my estimate: about 5–10 min, ≈ 0.1–0.2 CU), paid again in every fresh session.
- **Test:** the notebook metadata test checks that cell 1 installs tokenizers 0.19.1 before the pins, and checks the error tail.
- **Docs:** a TESTING entry with the cause.
- **Checks:** ruff, pytest, audit, dry runs 14–19 once before the push. Then the PR (main-freeze note), CI, and Dhanush merges.
- **Not chosen:** a newer transformers (≥ 4.45 has tokenizers 0.20 wheels). It changes the pinned stack, which would need a card change, and Kolors' vendored ChatGLM tokenizer is known to break on newer transformers.

#### Status 28 Nov ~07:05 UTC: PR #67 (CP8 resume retries failed pairs; from another session, branch `cp8-retry-failed`)
- Reviewed: no bug found. Dhanush chose "merge as it is once CI is green"; **he merges, I don't**.
- I'm subscribed to #67, watching only (not my PR: no pushes; report to Dhanush).
- Spec suggestion `sg_59k70aqqug` is laid (rev 234): the resume retry rule in the CP8 card. It waits for Dhanush's word.
- **Next:** when CI on `ad79ceb` is green, tell Dhanush #67 is ready to merge. It must merge before the notebook 19 smoke test.
- **07:12 UTC: green.** All 6 CI jobs and SonarCloud pass; no threads; it merges cleanly.
  - **On leaving plan mode:** cancel check-in `trig_01GWzcHEUy3xSCv2mMv7ud2m` (07:53), then tell Dhanush it's ready (he merges).
  - Then he gives the go-ahead for the smoke test.

#### Status 21:56 UTC: #66 green again on `01f1160` (now includes the CP6 criterion 2 FAIL record)
- All 6 CI jobs and SonarCloud pass; no review threads.
- **On leaving plan mode:** cancel check-in `trig_014HbEFafh5Mytdh26eC6ewk` (22:34), then tell Dhanush #66 is ready to merge.

#### Status 21:21 UTC: docs PR #66 fully green on `c96eb6c`
- All 6 CI jobs and SonarCloud pass (0 issues); Codex found nothing; it merges cleanly.
- **On leaving plan mode:** cancel check-in `trig_01XDKcaF3jQFeaXDbcQKLUAY` (21:59), then tell Dhanush #66 is ready to merge.
- **Waiting on Dhanush:**
  - the 30-report read on the page (https://claude.ai/artifact/B5ZDqiwxnoK1BFPHcDqqDR);
  - card `sg_4xe6wnswpt`;
  - the go-ahead for the notebook 19 smoke test.
- The balance is 22.71 CU.

#### Notebook 18b run (27 Nov, CPU): results, and next steps

##### Context
- Notebook 18b finished on CPU: 0.4944 h, 0.04 CU by rate. The balance before and after is still needed for the ledger.
- The as-run HR-GT reproduces notebook 18 (True).
- Outputs on Drive: `runs/cp6/cp6_analysis_seed42.json`, `cp6_read30_seed42.json`, `compute_cp6_analysis.json`.

##### Results (exact)
- **Template bug confirmed:**
  - all 108 failing claims break rule (c), all of them `edited_region` (E regions with mask_conf < 0.6), in 91 reports;
  - the fixed template has 0 failing claims, 1,500/1,500 reports pass;
  - template HR-GT on P6: 0.2279 as run → 0.2195 fixed.
- **HR-GT split, P6 (flagged masks excluded):**
  - verdict claims wrong: 271/1474 = 0.1839, the same for every EviGround variant (the verdict is the detector's);
  - region claims wrong: grounded 199/1233 = 0.1614; no verifier 211/1261 = 0.1673; template fixed 579/2398 = 0.2415 (as run 0.2538).
- **Headline, P6_mllm, region claims only:**
  - grounded 53/405 = **0.1309** vs image baseline 21/115 = **0.1826** (pre-registered rule);
  - sensitivity, every boxed claim scored: baseline 234/703 = 0.3329;
  - verdict claims wrong: EviGround 88/486 = 0.1811 vs baseline 334/486 = 0.6872.
  - With the flagged masks included: grounded 0.1425 vs baseline 0.1864.
- **Image baseline verdicts (500):**
  - it says "real" for 238/400 edited and 33/50 generated images, 314/500 "real" in all;
  - 21 answers are unparsed;
  - correct: 43 + 7 + 105 = 155/500.
  - Every one of its 718 claims carries a box, verdict (176) and global (269) claims included. Only the 118 `edited_region` claims count in the primary rule, so it makes few checkable region claims.
- **Limitation claims that failed:**
  - P6: 212 of 569 (b 168, a 53, limitation 42, c 6, c′ 1; a claim can break several rules);
  - P6_mllm: 74 of 194.
  - Rule (b), numbers, dominates.
- **Verifier effect:** small. Region HR-GT goes from 0.1673 to 0.1614 on P6; most HR-GT errors come from the detector's verdict and regions.
- **CP6 status:**
  - **criterion 1 PASSES:** 5,369 final claims, 0 failing, 0 reports without a final report, 0 verdict and 0 confidence mismatches;
  - criterion 3 (logged) and criterion 4 (tests) pass;
  - **criterion 2 is pending**: Dhanush reads the 30 reports.

##### Next (after approval)
1. **Ask Dhanush** for the balance before and after 18b.
2. **Reading page for criterion 2 (private Artifact):**
   - read `cp6_read30_seed42.json` from Drive (read-only);
   - load the artifact skills; build one page with the 30 reports (evidence, first pass, final report, template, image baseline, verifier errors per claim) and the image uid of each;
   - **no images are uploaded**, since they are dataset images: Dhanush opens them from the P6 tar or Drive by uid;
   - a per-report "supported / unsupported" mark kept in the page's own store, so I can read his marks back.
3. **Docs PR** (one small PR; docs only, so it's not affected by the main freeze):
   - `TESTING.md`: the 18b run with the numbers above;
   - `EXPERIMENT_LOG.md`: a ledger row (CPU, 0.04 CU by rate, plus the balance once given);
   - `CHECKPOINTS.md`, CP6: criteria 1, 3 and 4 pass, 2 pending;
   - checks before the push (ruff, pytest, the audit, the dry runs of notebooks 17 and 19), then the PR.
4. **Then notebook 19 smoke test** on Dhanush's word.

#### PR #65 review (Dhanush's research lead, 27 Nov): four changes before merge, then push and report CI. Do not merge.

##### Context
- #65 is green on `09d6155`.
- The lead asks for three code changes and one card wording change.
- Plus a new `CLAUDE.md` with the efficiency rules.

##### Changes
1. **`src/eviground/data/claims_edit.py`, `boundary_band`:** use `ndimage.binary_erosion(m, iterations=px, border_value=1)`.
   - Today the default `border_value=0` erodes a mask touching the image edge from that edge, which makes a fake seam strip there.
   - Dilation is unchanged.
   - **Tests** (`tests/test_claims_edit.py`):
     - new: a mask touching the top edge (rows 0–29). Assert `band[0:px, centre]` is False on the edge rows and the real lower border is in the band.
     - existing band tests (`test_band_iou_is_high_for_a_border_only_prediction`; a 15:45 square, not touching) are unchanged. Run them before and after to confirm the same values.
2. **Notebook 19, High-RAM** (generator `make_nb19.py`):
   - metadata `"colab": {"gpuType": "T4", "machine_shape": "hm", ...}`;
   - a cell-2 note: Runtime → Change runtime type → High-RAM, since ChatGLM-6B + UNet + VAE with CPU offload need about 18 GB of system RAM;
   - outside the dry run, the pre-flight prints the total RAM and a warning when it is below 18 GB.
   - Extend `tests/test_notebook_gpu_metadata.py`: notebook 19 asks for a T4 with `machine_shape` "hm".
3. **Notebook 19 cell 6:** stop after 3 consecutive generation failures.
   - A new helper `claims_edit.consecutive_failures(records)` counts the trailing run of `reason == "generation failed"`.
   - The loop sets `STOPPED = "3 consecutive generation failures (...last error...): stop and report"` and breaks.
   - The report cell already prints `STOPPED`, and the full run is skipped when `STOPPED` is set.
   - `MAX_FAILS = 3` goes in the cell-2 settings. Test the helper.
4. **Card `sg_4xe6wnswpt`** (mine, `via mcp`): change it in place with `"suggest":"sg_4xe6wnswpt"`, replacing by `find`:
   - "the mask dilated by 8 px" → "the mask dilated by 8 iterations of binary dilation (cross structuring element)";
   - "an 8 px boundary band" → "a boundary band of 8 dilation and 8 erosion iterations (cross structuring element; the image border does not count as a mask edge)", so the card matches the fix in 1.
5. **`CLAUDE.md`** (new, repo root): the "Token & Workflow Efficiency" section, verbatim. It goes in the #65 push (docs only), and I'll say so.
- **`docs/TESTING.md`:** one entry for the review fixes.

##### Status 19:59 UTC: done; #65 fully green on `a538f93`
- All 6 CI jobs and SonarCloud pass (0 new issues, after the S9073 fix). No open threads.
- **On leaving plan mode:** cancel check-in `trig_011VicGc7ykgYymbQKXRTYCv` (20:30), then report the CI result in short bullets. No merge until Dhanush says so.

##### Progress (done)
- **Done, uncommitted:**
  - `boundary_band` uses `border_value=1`; the interior band is unchanged (920 px, IoU 1.0 before and after);
  - `consecutive_failures` helper added;
  - both new tests appended to `tests/test_claims_edit.py`, not yet run.
- **Next:**
  1. run the CP8 tests;
  2. notebook 19 High-RAM and `MAX_FAILS` stop, via the generator, plus the metadata test;
  3. the card wording;
  4. `CLAUDE.md`;
  5. TESTING;
  6. full checks;
  7. push to #65;
  8. report CI.

##### Verification
- While iterating: `python -m pytest -q tests/test_claims_edit.py tests/test_notebook_gpu_metadata.py`.
- Once before the push:
  - `ruff check src tests`;
  - `python -m pytest`;
  - `repo_audit --history`;
  - the dry runs of notebooks 17 and 19, as the lead asked. The standing rule also asks for 14–18b; those notebooks are untouched, so I'll run them too and say so.
- Then push to #65, update the PR body, and report the CI result in short bullets. No merge.

#### Status 14:49 UTC: PR #65 (CP8 code) fully green on `09d6155`
- All 6 CI jobs and SonarCloud pass (0 new issues, after the S1172/S3358/S7508 fixes in `a6a6e32` and S5778 in `09d6155`).
- The Codex P2 (resume bound to a generation fingerprint) is fixed in `1a636b0` on Dhanush's word, and answered on the thread.
- **On leaving plan mode:**
  1. resolve thread `PRRT_kwDOVplMR8680cn7`, as Dhanush asked ("resolve after CI");
  2. cancel check-in `trig_01SQUpUcwDkaithqYfnbvDAM` (15:04);
  3. tell Dhanush #65 is ready to merge.
- **Then Dhanush:** merge #65 before Phase C. Run 18b on CPU and send the balance before and after. Accept card `sg_4xe6wnswpt`. Give the go-ahead for the notebook 19 smoke test when ready. No merges between the smoke test and the end of the full notebook 19 run.

#### Rule (Dhanush, 27 Nov): no merges between the CP8 smoke test and the end of the full notebook 19 run (same as for Phase C)
- The CP8 pair fingerprint covers only `claims_edit.GEN_CODE_PATHS` (claims_edit.py, inpaint.py, notebook 19), the Kolors pins and the plan hash; PR #65 `1a636b0`.

#### APPROVED (Dhanush, 27 Nov), and it overrides the section below where they differ
- **Rule:** main is frozen during Phase C. A PR touching src/, configs/ or notebook 17 merges BEFORE notebook 17 starts, or AFTER Phase C has fully finished (any resume included). Never between Phase C sessions. Every PR description says so.
1. **GPU-request PR** (after #63 merges):
   - cherry-pick `41e5a16`;
   - plus `PHASE_C_BALANCE_START` becomes a REQUIRED setting in notebook 17 (None by default, asserted like `CU_BALANCE_START`; the balance at the real Phase C start). The pre-flight prints the effective cap; test it;
   - plus a `cp8` block in notebook 17 that skips cleanly ("inputs missing", logged) when no CP8 tar exists yet.
2. **CP8 code plus card:**
   - Kolors-Inpainting @ `3bb98b424c9a`, plus Kwai-Kolors/Kolors @ `038818d244ed` with `--no-deps`.
   - **150 pairs.** The smoke test estimates CU for 150; only if that is > ~3 CU does the card fix 100, giving the reason.
   - **Smoke test:** 2 images, stop and report. If Kolors runs out of memory or takes > ~2 min/image, stop and ask.
   - **Hard composite seam:** kept, stated in the card, plus a scoring diagnostic: per-image IoU of the predicted mask with an 8 px boundary band of the GT mask, beside pixel F1.
   - **The card** as listed in the section below, plus the seam note.
   - **Dhanush's addition:** the real `cp8` block in notebook 17, in the CP8 code PR, does three things on the 300 images:
     - scores them;
     - saves evidence bundles, as notebook 14 did for P6;
     - runs CC with the Phase C rule.
     That way the later CP8 reports on a T4 need no further L4 session. The PR says it changes notebook 17 and src/, so it must merge before Phase C starts.
3. **CP9:** sandbox, planned separately after step 2.
4. **Optional, read-only:** Google Cloud GPU regions for L4 (G2) in asia-south1 / asia-south2, and a rough cost for ~4–5 h. Report only.
- **Dhanush:** merges #63, runs 18b on CPU, sends the balance before and after.

#### No-L4 work (Dhanush, 27 Nov), in his order; sandbox first
**Context:** no L4 is available in India. Dhanush merges #63 and runs 18b on CPU (sending the balance before and after). CP8 uses **Kolors-Inpainting, pinned `3bb98b424c9a`** (his choice).

##### 1. Colab GPU-request PR, after #63 merges
- Restart the branch from main and cherry-pick `41e5a16` (local branch `local/colab-gpu`): the metadata for 17 = L4, 17b and 18 = T4, plus its test and TESTING entry.
- Checks; push; PR; subscribe.

##### 2. CP8 generation (T4 notebook 19) plus its spec card. No GPU run without Dhanush's word.
**Facts found (read-only):**
- **The photos:** CP1 reserved 150 COCO val2017 photos (`reserve_claims_edit`: categories car, couch, chair, dining table and laptop, with an instance ≥ 5% of the image, seed 42). They are in the `claims_edit_src` tar (`e69840a2912c…`). Instance annotations are read from `annotations_trainval2017.zip` on Drive (`cp1.coco_instances`).
- **Kolors-Inpainting** (HF `Kwai-Kolors/Kolors-Inpainting` @ `3bb98b424c9a`, Apache-2.0, not gated):
  - its `model_index.json` lists the text encoder `kolors.ChatGLMModel` (`trust_remote_code`, 7 `.bin` shards), not a plain diffusers pipeline;
  - its README runs it through the GitHub repo `Kwai-Kolors/Kolors` (HEAD `038818d244ed`, read 27 Nov) and `inpainting/sample_inpainting.py`;
  - so that repo is pinned too, installed with `--no-deps` on Colab's diffusers/transformers; the smoke test shows whether that works.

**Code:**
- **New `src/eviground/data/claims_edit.py`** (model-independent, CPU-tested):
  - `plan_edits(rows, instances, seed=42, salt='claims_edit_v1')` → one plan per photo:
    - the largest non-crowd instance of the 5 categories with area 2–40%, ties broken by a seeded hash; a photo without one is dropped and counted;
    - the damage, drawn by a seeded hash from {cracks, dents, stains, broken glass}, with broken glass only for car and laptop;
    - the prompt "realistic {damage} on the {category}, photo";
    - a fixed negative prompt;
    - a generation seed per photo;
    - fixed steps, guidance, and an 8 px mask dilation.
  - `instance_mask` (COCO polygon → bool via PIL; no pycocotools needed).
  - `freeze` / `intact`: the plan's SHA-256 over uid, annotation id, damage, prompt, seed and settings. Frozen in `eval_subsets.json` as `CP8_plan` before any generation.
  - `composite` (generated pixels inside the dilated mask only).
  - `visible_change` (drop rule: mean |Δ| inside the mask < 10/255 means the pair is dropped).
  - `eye_check_sample(30)` (seeded).
  - `claims(plan)`: the per-image ground truth for HR-GT, i.e. the verdict and the edited mask.
- **New `src/eviground/data/inpaint.py`:**
  - an `Inpainter` interface;
  - `MockInpainter` (deterministic, for the dry run and tests);
  - `KolorsInpainter`, lazy-loaded: the pinned repo and weights, fp16, `enable_model_cpu_offload()`. It records seconds per image and peak GPU memory. Inputs are resized so the long side is 1024 (Kolors' native size), and the output is resized back and composited inside the mask only.
- **Notebook 19 `19_cp8_generation.ipynb`** (T4; generator `make_nb19.py`):
  1. Setup, settings: `SMOKE_ONLY = True` (default), `CU_BALANCE_START`; the pre-flight asserts a T4 and that the model is not a training editor (Kolors, logged).
  2. Stage the `claims_edit_src` tar (hash-checked) and read the instances from the zip.
  3. Freeze the plan; refuse if a frozen `CP8_plan` differs.
  4. **Smoke test:** 2 images, recording s/image, peak GPU memory and output size, and estimating CU for 100 images and for all eligible photos. **Stop and report.**
     - If Kolors fails (out of memory, or > ~2 min/image), stop and ask. There is no silent model switch.
  5. Full run (only with `SMOKE_ONLY = False`, after Dhanush's go-ahead): resumable; edited images and masks plus the manifest go to Drive `runs/cp8/`; the drops are counted; the tar `claims_edit` (150 real + the edited) is built through `testcache` for scoring.
  6. Compute record and release.
- **Tests:**
  - plan determinism and hash;
  - the mask rule (2–40%, ties) and the broken-glass restriction;
  - polygon → mask;
  - composite touches only the mask;
  - the drop rule;
  - the eye-check sample is seeded;
  - the Mock inpainter path.
  - Plus the notebook 19 dry run with `MockInpainter` on fake COCO (a CI step).
- **CP8 spec card** (a suggestion; before any run). It covers:
  - the set and plan hash rule;
  - the model and both pins, with the overlap note: Kolors is a P2 held-out editor, never trained on, so CP8 is not independent of the P2 Kolors pixels;
  - the mask, prompt, dilation, steps, guidance and seed rules;
  - the drop rule (> 10% dropped fails CP8);
  - the 30-pair eye check: Dhanush marks ok / not ok, and the count is reported;
  - the P7 metrics: image accuracy, pooled pixel F1 on edited images, HR-GT of the grounded reports, CC (the Phase C rule), and 6 example reports chosen by a seeded rule;
  - no tuning on the set;
  - CP8 is a case study, not a benchmark claim;
  - scoring as a notebook 17 block on an L4, and reports as a notebook 18-style T4 run (both later PRs).
- **Open for the card:** the spec says about 150 pairs, while Dhanush asked for an estimate "for 100 images". Both estimates are reported, and he fixes the number in the card.

##### 3. Then CP9 (sandbox)
- Paired tests and bootstrap CIs for the seeds and ablations.
- Generators for the paper's tables and figures from saved result files.
- Planned separately after step 2's PR.

**Checks for each PR:** ruff, pytest, the audit, the dry runs of notebooks 14–19. Report what ran and what could not: Kolors itself cannot be run in the sandbox (no GPU, no weights).

#### Dhanush (27 Nov): how much of the research is done, excluding the write-up? (answer only, no change)
A judgement from `docs/CHECKPOINTS.md` and the ledger, not a measurement:
- **Code: about 80–85%.**
  - **Done:** data, CP1, models, training, the CP4 gate, CP5, CP6, Phase C, the T4 parity check.
  - **Left:** CP8 generation and its scoring block, the CP9 ablation runs and their paired statistics, the 30-report page, the final tables and figures.
- **Experiments: about 60–65%.**
  - **Done:** CP0–CP5, the 3 unified seeds, CP6 reports.
  - **Left:**
    - CP6 criterion 2 and 18b;
    - Phase C, the full test-set evaluation (CP7), the largest block;
    - CP8;
    - CP9 ablations and the human study.
  - **By CU:** about 46 CU spent since 16 Nov (69.18 → 22.75), against about 21 still planned (C 9.45, E about 2.5–4, F/CP9 about 9). That gives about 69% by compute.
- **Overall: about 70–75%.**

#### Dhanush (27 Nov): why does notebook 17 not get an L4? (read-only check, findings)
1. **Nothing in the notebook refuses an L4.**
   - The only GPU check runs after connecting: cell 3 asserts that `session.gpu_type(GPU) == GPU_CHOICE`. `gpu_type("NVIDIA L4")` reads `"L4"`, as the 18 Nov G2 run logged.
   - The notebook cannot choose or reserve a GPU. Colab assigns the runtime.
2. **Found: the notebook carries no runtime request.** Its metadata has only `kernelspec` and `language_info`, with no `accelerator` and no `colab.gpuType`.
   - This holds for every notebook here (they copy notebook 06's metadata).
   - So opening from GitHub, Colab uses whatever runtime type the session or last use had. That likely explains it "automatically connecting to T4" after notebooks 17b and 18 ran on T4s.
   - **Fix:** add `"accelerator": "GPU"` and `"colab": {"gpuType": "L4"}` to notebook 17's metadata, via `make_nb17.py`. Notebooks 17b and 18 get `"T4"`.
   - This only makes Colab *ask* for an L4 when the notebook is opened. It cannot create capacity; when none is free, Colab still says so.
3. **CU per hour:**
   - Colab never tells code its billing rate. The notebook uses `session.CU_RATES` (L4 2.2, T4 1.28, CPU 0.08), measured earlier from Dhanush's balances, only for estimates and the cap.
   - The real CU comes from the balance, which is why `CU_BALANCE_START` exists. There is no error there.
   - The live rate is shown in Colab's resource panel ("View resources"), for him to compare.
4. **Region:**
   - Consumer Colab (Pro or pay-as-you-go) lets no one pick a region or zone. GPUs come from Google's shared pool; location (Andhra Pradesh) is not something the user controls, and a VPN is not a supported way to change it.
   - What does help, per Colab's own FAQ wording (to quote it, not paraphrase from memory):
     - paid compute units give priority over free;
     - retrying later, when demand is lower;
     - closing other Colab runtimes.
   - **Region control exists only outside consumer Colab:** Colab Enterprise or Vertex AI Workbench on Google Cloud, where an L4 machine (G2) is chosen per region. Whether a given Indian region (asia-south1 Mumbai, asia-south2 Delhi) offers L4s has to be read from Google Cloud's GPU-regions page before saying so. It is billed separately from Colab CU, so it is Dhanush's decision.

**Next, after approval:**
- One small PR: Colab runtime metadata in the generators of notebooks 17 (L4), 17b and 18 (T4).
- A test that notebook 17's metadata asks for an L4.
- Checks; push; PR.
- Optionally read Google Cloud's GPU-regions page (if reachable) to say which Indian regions offer L4s.

#### T4 parity run (25 Nov, 18:53 UTC; notebook 17b on a T4; commit `705c038`): FAIL, so Phase C waits for an L4
**Results** (`runs/checkpoints/t4_parity_seed42.json`; the rules are in card `sg_7l6fqqbkw1`, accepted):

| Criterion | T4 (fp16) | L4 reference | Rule | Result |
|---|---|---|---|---|
| (1) P2 pooled edited IoU, 486 images | 0.5082518788 | 0.5101339043 | ±0.005 (diff −0.001882) | **pass** |
| (2) real verdict agreement, 300 images | 0.95667 (13 disagree) | notebook 08 `model_label` | ≥ 0.995 | **fail** |
| (3) median \|Δ per-image IoU\|, 300 edited | 0.015975 (max 0.405361) | notebook 08 `model_iou` | ≤ 0.01 | **fail** |
| (4) unified probe verdict agreement, 300 real | 0.98667 (4 disagree) | notebook 08 `probe_label` | ≥ 0.995 | **fail** |

- **Outcome:** "wait for an L4", as pre-registered. No change to the rules, and no rerun to rescue it.
- **Compute:** wall 0.2259 h → 0.289 CU by rate.
  - The record's `cu_balance_start` is **22.97**, against 23.43 before 18b. So about 0.46 CU went before this run: 18b, the 17b freeze step and anything else.
  - The end balance is needed from Dhanush.
- **Where the gap shows (not used to change anything):** the pooled P2 IoU agrees, but 13/300 real verdicts flip and single images move by up to 0.41 IoU. The decision on the real images and per-image masks is precision-sensitive near the thresholds. The result is reported as measured.

**Next, after approval (sandbox, 0 CU):**
1. A docs PR:
   - `TESTING.md`: the notebook 17b runs, the CPU freeze and the T4 run, with the exact numbers above and the outcome;
   - `EXPERIMENT_LOG.md`: ledger rows for 17b freeze (CPU) and 17b T4 (0.289 CU by rate; balance from Dhanush), plus 18b once its balance is given;
   - the notebook 17 intro already says T4 only after a pass. Nothing else changes in the code: `GPU_CHOICE='T4'` stays refused, because `t4_parity_seed42.json` has `pass: false`.
2. Ask Dhanush for:
   - the balance now (after 17b T4);
   - 18b's before/after, and whether 18b has run. If yes, read `cp6_analysis_seed42.json` and report.
3. **Phase C:** notebook 17 on an L4 when one is free, with `CU_BALANCE_START` = the balance then. `PHASE_C_BALANCE_START` stays 23.43 (fixed)?
   - **Flag:** that constant assumed Phase C starts at 23.43. The balance is already 22.97 before Phase C, so `session_cap` would treat 0.46 CU (non-Phase C spending) as Phase C spending and cut the cap to about 9.24.
   - Ask Dhanush to set `PHASE_C_BALANCE_START` to the balance at the actual Phase C start: a one-line change in the notebook 17 generator (small PR), or his decision to keep 23.43.

#### Status 18:21 UTC: PR #62 (T4 fallback plus the probe rule) fully green on `c60f5cd`
- **Checks:** all 6 CI jobs and SonarCloud pass.
- **One open review thread:** `PRRT_kwDOVplMR868CMMv` (Codex P2, probe dtype). It was answered and fixed by Dhanush's chosen probe criterion in `c60f5cd`.
- **On leaving plan mode:**
  1. resolve thread `PRRT_kwDOVplMR868CMMv`;
  2. cancel check-in `trig_018Kwg8j43DZeymehZfJizVN` (18:59);
  3. tell Dhanush #62 is ready to merge.
- **Still waiting on Dhanush:**
  - the 18b balance (before and after);
  - Kolors or IF for CP8;
  - an L4 for Phase C, or the go-ahead for the T4 route: the CPU freeze step first, then the T4 parity run, both after #62 merges and the card `sg_7l6fqqbkw1` is accepted.

#### CP8 / Phase E draft (for Dhanush's review; no code; a spec card only after his approval)

##### Spec today (§9.1 CP8 row; P7 row; the Claims-Edit paragraph)
- **The set:** about 300 images: 150 real everyday-object photos (COCO categories car, couch, chair, dining table, laptop) and 150 edited copies. A diffusion inpainting model adds damage (cracks, dents, stains, broken glass) inside a random object mask, and each mask is saved.
- **Inpainting model:** Kolors inpainting; BrushNet or PowerPaint if it fails to load.
- **Pass:** the inpainting model is not a training editor (asserted in the log); ≤ 10% of pairs dropped; no tuning on the set.
- **Fallback:** swap the inpainting model and rebuild.
- **Outputs:** the manifest, 30 pairs checked by eye, the P7 table (ACC, pixel F1, HR-GT, CC) and 6 example reports.
- **Conflict with Dhanush's rule (prefer no overlap):** the spec's choice and fallbacks all overlap. Kolors is a P2 held-out editor; BrushNet and PowerPaint are BR-Gen (P3) methods.

##### Candidates (read from the Hugging Face API on 25 Nov; nothing run)
| Model | Revision | License | Overlap with training editors / GenImage / Glide+Kolors / BR-Gen | Notes |
|---|---|---|---|---|
| `Kwai-Kolors/Kolors-Inpainting` | `3bb98b424c9a` | Apache-2.0, not gated | Kolors = a **P2 held-out editor** (not a training editor) | The spec's choice. Native ~1024 px. Its ChatGLM3-6B text encoder (~12 GB fp16) plus the UNet means CPU offload on a T4 (16 GB), not verified. |
| `DeepFloyd/IF-I-XL-v1.0` (+ IF-II stage) | `c03d510e9b75` | DeepFloyd IF license, **gated** (Dhanush accepts it on HF; token from Colab Secrets) | **none** | Pixel-space cascade; diffusers `IFInpaintingPipeline` (to verify). Stage I is 64 px and stage II 256 px. Stage III is the SD ×4 upscaler (SD-2 family, a DiffSeg30k training editor), so it is not used. The inpainted area is generated at 256 px and pasted into the mask, which is a resolution artifact. |

- **Recommendation:** Kolors-Inpainting, as the spec chose, with the overlap stated plainly. The P2 held-out family is never trained on, so CP8 still tests an unseen editor, but CP8 and the P2 Kolors pixels are then not independent.
- **If Dhanush prefers no overlap at all:** DeepFloyd IF stages I + II, accepting its 256 px edits and the gating.
- **His decision.**

##### Frozen before any generation (seed 42, salt `claims_edit_v1`; manifest SHA-256 in the card)
- **Images:** the 150 reserved COCO val2017 photos (`claims_edit_src` tar `e69840a2912c…`, 150 images).
- **Mask:** per photo, the largest COCO instance of {car, couch, chair, dining table, laptop} with area 2–40% of the image. Ties are broken by a seeded hash. A photo with none is dropped and counted, and must stay within the ≤ 10% rule.
- **Prompt:** "realistic {damage} on the {category}". The damage is drawn by a seeded hash from {cracks, dents, stains, broken glass}; broken glass only for car and laptop. The negative prompt is fixed. The generation seed per image comes from the hash; steps and guidance are fixed.
- **Composite:** generated pixels inside the dilated mask only; the original outside it. The saved ground-truth mask is the dilated mask.
- **Drop rule (automatic, pre-registered):** a pair is dropped if generation fails, or if the mean |Δ| inside the mask is < 10/255 (no visible edit). Drops are counted; > 10% fails CP8.
- **Claims:** for HR-GT, the claims come from the grounded reports (EviGround) on the 300 images, scored like CP6: the verdict plus `edited_region` boxes against the saved masks.

##### Sessions and costs (estimates; each needs Dhanush's go-ahead)
1. **Generation on a T4:** 150 inpaintings plus the manifest and hashes. Kolors with CPU offload is about 30–60 s per image, ≈ 1.5–2.5 h ≈ 2–3 CU. IF I + II is about 1 h ≈ 1.3 CU. These are rough and get measured on 2 images first.
2. **Detector scoring and evidence bundles:** a block `cp8` in notebook 17 after timings (300 images, ≈ 0.1–0.2 CU).
3. **Grounded reports for the 300 images:** a notebook 18-style T4 run, ≈ 0.3–0.5 CU.
4. **Dhanush's eye check** of 30 pairs (seeded sample).
- **P7 table:** ACC, pixel F1, HR-GT, CC (the Phase C CC rule), and 6 example reports chosen by a seeded rule.

#### Approved (Dhanush, 25 Nov ~14:00): sandbox work while no L4 is free (0 CU; nothing runs on a GPU without his word)

##### A. Notebook 18b: Dhanush runs it now on CPU
- He sends the balance before and after.
- I then report items 1–5 and build the 30-report page, as in section 2 below.

##### B. T4 fallback for Phase C, used only on Dhanush's word
**B1. Parity notebook `17b_t4_parity.ipynb`** (generator `make_nb17b.py`; T4; estimate about 0.3–0.4 CU at 1.28 CU/h, stated first):
- **Model:** unified seed 42, final configuration (`eviground_ctx_unified_seed42/best.pt`), fp16 autocast on the T4.
- **Criterion 1:** P2 dev, the 486 images of the frozen CP4 dev split (`cp4_dev_split.json` → `testsets.dev_rows(..., 'test_P2')`), read from the verified `p2` tar.
  - It runs through the same `runner.diagnosis_pass` as notebook 09, with full-coverage tiling.
  - **Pass:** pooled edited IoU (`runner.p2_summary(...)['all']['iou_edited']`) within ±0.005 of **0.5101**, the saved L4 value (`cp4_generalization_gate_seed42_ctx.json`).
- **Validation references** are notebook 08's L4 outputs (17 Nov, commit `ff36b71`, the same final model): `runs/cp4/diagnosis_edited_seed42_ctx.csv` (per-image `model_iou`) and `diagnosis_real_seed42_ctx.csv` (per-image `model_label`).
  - **Sample:** 300 edited + 300 real validation images, drawn with a fixed seed (42, salt `t4_parity_v1`) from those CSVs' uids.
  - **Freezing:** the sorted uid lists and their SHA-256 are frozen in `eval_subsets.json` (key `T4_parity`) **before the run**. They go into the spec card, and the notebook refuses the run if the hash changed.
  - **Same pipeline as notebook 08:** whole validation images from the shards, the same full-coverage tiling, and `runner.diagnosis_pass` with `ceilings=False`.
- **Criterion 2:** verdict agreement ≥ 99.5% on the 300 real images (T4 `label` vs L4 `model_label`).
  - The edited CSV has no predicted label (columns: uid, share, editors, base_type, tiles, model_iou, model_f1, model_boundary_f1, probe_iou, probe_f1, ceiling16_iou, ceiling64_iou), so the card says so: verdicts are checked on real images only.
- **Criterion 3:** median |Δ per-image IoU| ≤ 0.01 on the 300 edited images. This replaces median |ΔP(edited)|, since P(edited) was never saved on the L4.
- **Pass = all three criteria.** Any miss means Phase C waits for an L4.
- **Outputs:** `t4_parity_seed42.json` (every criterion with its value, the subset hash, the per-image deltas) and `compute_t4_parity.json`.
- **Dry run in CI:** the fake world with a tiny model. The references are written by the same code in the dry run, so all criteria pass there. A test makes sure a perturbed reference fails.
- **New `eval/parity.py`:**
  - `sample_parity(edited_uids, real_uids, n, seed, salt)` gives the subset and its hash;
  - `parity_verdict(t4, ref, ...)` returns the criteria and a pass flag.
  - Tests: from hand-made numbers, a pass and each criterion failing.
- **The card**, a suggestion in the spec for Dhanush to accept before any run, covers the criteria, the subset seed and hash, and the edited-label gap.

**B2. Notebook 17: a `GPU` option.**
- `GPU = 'L4'` (default, bf16) or `'T4'` (fp16 autocast), plus `RATE = session.CU_RATES[GPU]`. The pre-flight asserts that the runtime matches `GPU`.
- `'T4'` is allowed only if `runs/cp4/t4_parity_seed42.json` exists with `pass: true`; otherwise it stops.
- **Recorded:** the GPU, the dtype and the parity file hash in the result file and in `PROV`. A block made on one GPU is never reused on the other.
- **Estimate:** on a T4 the estimates scale by the measured L4/T4 tile-rate ratio from the parity run, stated before the run.
- **Code:** `runner.autocast(device, dtype=...)` (extend it if it only does bf16) and an `amp_ctx` dtype. Tests: provenance differs by GPU; T4 is refused without a passed parity file.

##### C. Phase E / CP8: split, and a draft only, no code
- **Generation:** inpainting on a T4 (data generation, so no parity issue), from `claims_edit_src` (150 reserved COCO val2017 photos, tar `e69840a2912c…`).
- **Scoring:** CP8 detector scoring becomes one more notebook 17 block after timings, at the lowest priority with a small estimate, so no extra L4 session.
- **The draft for Dhanush's review covers:**
  - a pinned open inpainting model that fits fp16 on a T4, with its overlap stated against our 6 training editors, Glide/Kolors and the BR-Gen methods (BrushNet, LaMa, MAT, PowerPaint, SDXL); prefer none;
  - masks (COCO instance masks, seeded selection), prompts and claims, frozen by seed and hash before generation;
  - metrics and pass rules from the spec's CP8 row, read-only from the Claude Docs spec, for a spec card before any run;
  - the cost of the T4 generation session.
- Candidate model names and their licenses are checked against their pages before the draft names one.

##### Order
1. B1 and B2 code, tests and dry runs, then one PR (checks: ruff, pytest, the audit, the dry runs of notebooks 14–18b and 17b).
2. Lay the parity spec card.
3. The CP8 draft, in chat and in the plan.
4. Dhanush's go-ahead for the T4 parity run, only if L4s stay unavailable.

#### While no L4 is free (25 Nov, ~13:50 UTC): work that needs no L4
1. **Dhanush: run notebook 18b now on a CPU runtime** (about 0.05 CU estimated; already on main via #60).
   - It needs nothing from Phase C, and running it before Phase C keeps the two CU figures apart. Dhanush notes the balance before and after.
   - Inputs on Drive: `runs/cp6/*.jsonl`, `cp6_reports_seed42.json`, the P6 bundles and the P6 tar.
   - It stops unless its as-run HR-GT reproduces notebook 18 exactly.
2. **Me, after 18b (sandbox, 0 CU):**
   - Read `cp6_analysis_seed42.json` and `cp6_read30_seed42.json`. Report:
     - the template as run vs fixed;
     - the HR-GT split, with the region-only row (grounded vs image baseline) as the headline;
     - the verdict confusion;
     - boxes by claim type and the all-box sensitivity;
     - limitation failures by rule;
     - criterion 1.
   - Build the private reading page of the 30 reports (Artifact; load the artifact skill first) for criterion 2.
   - Record everything in a docs PR: TESTING, the ledger, CP6.
3. **Me, in parallel (sandbox, 0 CU): draft the Phase E / CP8 Claims-Edit plan for Dhanush's review**, in the plan file only, no code. The plan file has only the outline so far: about 100 images from `claims_edit_src` (150 reserved COCO val2017 photos, tar `e69840a2912c…`), about 2–2.5 CU estimated. The draft covers:
   - the inpainting model, an open one fitting an L4 or a T4 in fp16, pinned by revision;
   - how edit masks and the edit prompt are chosen;
   - the claim set per image, i.e. which statements are checked;
   - the metrics;
   - one session with an estimate, on an L4 or a T4.
   - Sources: the spec's CP8 row (read from the Claude Docs spec, read-only) and the existing COCO/claims code in the repo.
   - A spec card only if Dhanush approves the draft.
4. **Phase C** waits for an L4 (L4-only, bf16). Dhanush retries every 10–30 min. A T4 fallback is his call only.

#### Dhanush: notebook 17 attaches to a T4 instead of an L4 (no code change)
- **Checked:** no notebook pins a GPU in its metadata (`accelerator` and `colab.gpuType` are None in all of them), so Colab picks the runtime. Most likely the T4 from notebook 18 is still attached, or no L4 is free.
- **Steps for Dhanush:**
  1. Runtime → Disconnect and delete runtime, and close any other open Colab tabs (notebook 18 / 18b), which may hold the T4.
  2. Runtime → Change runtime type → L4 GPU → Save. Then Connect, and check the RAM/Disk badge says L4 (or run `!nvidia-smi`).
  3. If Colab says no L4 is available, wait and retry in 10–30 min. **Do not run on the T4:** Phase C is L4-only (bf16 as in training; Dhanush, 24 Nov), and cell 3 stops on any other GPU anyway, with almost no CU spent.
- **A T4 fallback would need Dhanush's decision:** fp16 instead of bf16 changes numbers against training and CP4, and it costs about 1.5–2× the wall time. I won't propose it unless L4s stay unavailable.

#### Status 13:42 UTC: PR #61 (notebook 17 review fixes) fully green on `0c78190`
- **Checks:** all 6 CI jobs pass (3.10, 3.12 and 3.13, in both workflows). SonarCloud passes with 0 new issues; the S1244 float-equality bug is fixed in `0c78190`. Codex found nothing. No review threads.
- **On leaving plan mode:** cancel check-in `trig_019KXRKU2ite9bwrchTCCi5N` (14:21), then tell Dhanush #61 is green and ready to merge. After he merges, he runs notebook 17 on an L4 with `CU_BALANCE_START` = the balance shown (23.43 if unchanged) and `CU_CAP` 9.7.
- **Then wait** for the Phase C balance. I report each block's status, minutes and images/s, and CU by balance.

#### Status 13:12 UTC: PR #60 green on `7ac674c`
- **Checks:** CI passed (every check suite complete, none failed) and SonarCloud has 0 new issues. The Codex P2 fix (`63b15d8`) is pushed, as Dhanush asked.
- **On leaving plan mode** (Dhanush asked for this: "reply on the Codex thread and resolve it after CI"):
  1. Reply on Codex thread 4695172621: "Pushed in `63b15d8` (with a TESTING note, `7ac674c`); CI and SonarCloud green on `7ac674c`."
  2. Resolve that thread.
  3. Cancel check-in `trig_01RuJ1jqb59Ez7qpkF9Fqfrn` (13:53). Nothing is left to check until Dhanush reports Phase C.
- **Then wait. Do NOT ask Dhanush to merge #60** until he reports that notebook 17 (Phase C) has finished and gives its balance.
  - After that he merges #60 and runs 18b on CPU.
  - I report Phase C: each block's status and minutes, and CU by balance.
  - Then I report the 18b analysis and build the 30-report reading page.

#### Phase D done (25 Nov, 11:54 UTC; notebook 18 on a paid T4; commit `f2fd5b9`)

##### Context
- The second session ran only the image baseline: 26.15 min, wall 0.9228 h, 1.181 CU at the rate. The grounded reports were reused (0.0 min).
- **CU by balance:** 26.37 → 23.43 = **2.94 CU for both notebook 18 sessions**, against an estimate of 1.5. By difference, the first session (grounded loop, failed smoke test, diagnostics) took ≈ 1.76.
- **Left: 23.43 CU.**
- Files on Drive `runs/cp6/`:
  - `cp6_reports_seed42.json`
  - `compute_cp6.json` (no end balance recorded; the ledger takes Dhanush's)
  - `cp6_reports_to_read_seed42.json` (30 reports)
  - `p6_grounded_reports_seed42.jsonl` (7.2 MB)
  - `p6_image_baseline_seed42.jsonl` (0.5 MB)

##### Results (exact)
**First pass, P6 (limitation claims excluded, per the spec card):**
- 5,089 claims, 4,849 passed: GR **0.9528**, HR-E **0.0472**.
- Rejections: a 102, schema 67, b 57, c′ 31, c 30. A claim can break more than one rule.
- Unparsed 0, verdict mismatches 0, confidence mismatches 5.
- Limitation claims: 357 passed, 212 failed.

**First pass, P6_mllm:** 1,689 claims, GR **0.9568**, HR-E **0.0432**.

**Final reports (1,500):**
- Retries: 0 for 1,088 reports, 1 for 301, 2 for 111.
- 77 claims dropped.
- Verdicts replaced 0; confidences replaced 0.

**HR-GT** (wrong / checkable), with the 26 flagged SID-Set masks excluded; the included variant is in brackets:

| Variant | P6 (1,474 images) | P6_mllm (486) |
|---|---|---|
| grounded final | 470/2,707 = **0.1736** [0.1750] | 141/891 = **0.1582** [0.1618] |
| no verifier (first pass) | 482/2,735 = 0.1762 [0.1776] | 146/899 = 0.1624 [0.1658] |
| template | 907/3,980 = 0.2279 [0.2316] | 283/1,329 = 0.2129 [0.2229] |
| image baseline (Qwen2-VL) | — | 355/601 = **0.5907** [0.5939] |

- **Verdict accuracy:** 0.8161 on P6 and 0.8189 on P6_mllm for all three EviGround variants, because the verdict is the detector's. The image baseline scores **0.3128** [0.31].
- **Claims without a region:** 0 in every variant.
- **Image-baseline boxes:** 718 ok; 0 partly off, 0 fully off, 0 missing, 0 unparseable. Only 601/618 of its claims are checkable, so about 100 boxes sit on claims HR-GT does not score.

##### CP6 criteria (spec §9.1)
1. **100% of claims in the final reports cite an existing ID:** true by construction, since failing claims are dropped. It still has to be confirmed on the JSONL.
2. **0 unsupported claims in the 30 reports read:** Dhanush reads them beside the image. I check the evidence side first.
3. **Pre-verifier rejection rate logged:** yes, HR-E 0.0472.
4. **No pixels or paths in the LLM input, and the MockLLM tests pass:** yes, in CI.
- **Verdict:** pending item 2, and the item 1 check.

##### Findings to raise
- **The template fails our own verifier on 91 of 1,500 reports** (1,409 pass).
  - The assert only runs in the dry run, so the real run went on.
  - Likely cause: the template cites E regions with mask_conf < 0.6 (rule c). To be confirmed.
  - Effect: the template's HR-GT includes claims the grounded LLM is not allowed to make.
- **The verifier barely moves HR-GT:** 482 → 470 wrong on P6.
  - Most HR-GT errors come from the evidence itself: wrong verdicts (18%) and detector regions off the mask. They do not come from LLM hallucination.
  - A split into verdict claims vs region claims would show this.
- **37% of limitation claims fail (212/569):** reason to be found from the JSONL.
- **The image baseline's verdict accuracy (0.31) is very low:** check its verdict confusion (e.g. most answers "real"?).

##### Dhanush's review (25 Nov): approved, with six analysis points; the Phase C go-ahead runs in parallel
- **Phase C:** notebook 17 on an L4 with `CU_BALANCE_START = 23.43` and `CU_CAP = 9.7` (link given). After it, report each block (status, minutes) and CU by balance.
- **Phase F:** decided on the measured balance after E; it needs ≥ 9 CU.

**One PR (CPU code + a CPU notebook 18b + docs), 0 GPU:**
1. **Template bug:**
   - Find the failing rule from the to-read file and the JSONL; expected: rule (c), E regions with mask_conf < 0.6.
   - Fix `variants.template_report` in `src/eviground/explain/variants.py` to obey the same rules: skip an E region with mask_conf < `verifier.TAU_E`, and guard any other failing rule that is found.
   - **Test:** every template passes `verifier.check_claim` on real-shaped records (E regions below and above τ, A regions, real verdicts, rounding cases), plus the existing tests.
   - **Recompute** in notebook 18b: rebuild the templates from the P6 bundles (`evidence.load_bundle`) and score HR-GT with the P6 tar masks (`p6data.read_cache`). Report the as-run and the fixed template; `TESTING.md` names the bug.
2. **HR-GT split, per variant:** verdict claims vs region claims (wrong / checkable each), on P6 and P6_mllm, with and without the flagged masks.
   - Add a split to `verifier.hr_gt_counts` / `hr_gt_summary`: keys `verdict` and `region`, with the totals unchanged; tests from hand counts.
   - **Headline row:** region-only HR-GT, grounded vs image baseline.
3. **Image baseline:**
   - a 3×3 verdict confusion matrix on P6_mllm;
   - boxes by `claim_type`;
   - a **sensitivity** HR-GT that scores every boxed claim whatever its claim_type, in a `score_all_boxes` option. The pre-registered rule stays primary.
4. **Limitation failures (212/569):** counted by rule. `_tally_claims` adds `limitation_rule:<r>`; this is new output, the existing keys are unchanged.
5. **CP6 criterion 1** on the JSONL: every final claim passes all rules, checked with `verifier.check_claim` against the record.
   - **Criterion 2:** a readable page of the 30 reports (evidence, first pass, final, template, image baseline) for Dhanush to read; he adds the image check. A private Artifact, published from the notebook 18b output after I read it.
6. **Docs:**
   - `TESTING.md`: the Phase D numbers plus the analysis;
   - `EXPERIMENT_LOG.md`: T4, 2.94 CU by balance, 26.37 → 23.43. The miss against the 1.5 estimate is explained: two sessions, the smoke failure and diagnostics, and the vLLM install and model download repeated;
   - `CHECKPOINTS.md`: CP6 pending criterion 2.

**Notebook 18b (`18b_cp6_analysis.ipynb`, CPU runtime, ≈ 0.05–0.1 CU estimated; generator `make_nb18b.py`):**
- Reads `runs/cp6/*.jsonl`, the P6 bundles and the P6 tar (`read_cache`, hash-checked).
- Computes items 1–5 and writes `cp6_analysis_seed42.json` and `cp6_read30.html` (the page source).
- Dry run on the fake world (MockLLM outputs from the notebook 18 dry run); CI step.
- **CU note:** if 18b runs while Phase C runs, the Phase C balance difference includes it. Dhanush notes the balance at the start and end of 18b, or the ledger subtracts 18b at the CPU rate, stated as such.

**Order:**
1. Write the code and tests.
2. Build the notebook and run its dry run.
3. Run the checks: ruff, pytest, the audit, the dry runs of notebooks 14–18b.
4. Push, open the PR, subscribe.
5. Dhanush merges and runs 18b on CPU.
6. I read the outputs, publish the 30-report page, and add the numbers to the docs PR, or to a follow-up docs PR if the first has merged.

##### Next (superseded by the review above; kept for reference)
1. **Sandbox analysis (CPU, 0 CU):**
   - Download the two JSONLs and the to-read file to the scratchpad; they are never committed.
   - A script that:
     - (a) confirms every final claim passes all rules, including rule (a);
     - (b) counts template failures by rule;
     - (c) counts limitation failures by rule;
     - (d) splits HR-GT into verdict vs region claims, per variant;
     - (e) gives the image baseline's verdict confusion and its boxes by claim type;
     - (f) checks the 30 reports against their evidence JSON.
   - Build a readable page of the 30 reports for Dhanush's read.
2. **Docs PR:**
   - `TESTING.md`: the Phase D run, with the numbers above and the analysis.
   - `EXPERIMENT_LOG.md`: ledger row (T4, 2.94 CU by balance over two sessions, 26.37 → 23.43).
   - `CHECKPOINTS.md`: CP6 row, pending the read or recorded once Dhanush confirms.
   - Checks before the push: ruff, pytest, the audit, the dry runs of notebooks 14–18.
3. **Then notebook 17 (Phase C, L4):** `CU_BALANCE_START = 23.43`, `CU_CAP = 9.7`, after Dhanush's go-ahead.
   - About 13.7 CU would be left after Phase C. E (≈ 2–2.5) leaves ≈ 11, so F (≥ 9 needed) is likely affordable. These are estimates.

#### Status 10:28 UTC: PR #59 fully green on `f185745` (with the image-prompt fix)
- **Checks:** all 6 CI jobs and SonarCloud pass, with 0 new issues; no open review threads.
- **Waiting for Dhanush:**
  1. merge;
  2. notebook 18 fresh on a paid T4, keeping `CU_BALANCE_START` at this morning's balance (the grounded reports resume);
  3. then report Phase D.
- **No action now.**

#### Notebook 18 stop (25 Nov, 10:02 UTC): the image-baseline smoke test failed, 1 of 2 answers unparseable ("no JSON object")
- **What it means:** the smoke cell did its job and stopped the run before the 500-image loop. The grounded reports (cell 4) are on Drive and resume.
- **Likely causes,** unknown until the raw text is seen:
  - (a) the answer was cut at `MAX_TOKENS` 768 before the closing `}`, so the regex finds no `{...}`;
  - (b) the model answered in prose or in a fenced block with no braces.
- **Dhanush runs a diagnostic cell now (no reload; `VL` and `SMOKE_IMAGE` are in memory):**
  - print both raw texts (`repr`, the length and the first/last 400 chars);
  - optionally rerun those 2 images with `max_tokens` 2048 to test (a).
- **No repo change yet.** The fix depends on the raw text:
  - for (a): raise the image baseline's `max_tokens`, or ask for a short report;
  - for (b): a stricter prompt or a fenced-JSON extract.
- That fix is a small PR. Then cell 5 is rerun; the grounded part is already saved.

#### Check-in 08:53 UTC: PR #59 unchanged (open, clean, green on `20b6d27`)
- This is empty check-in 1 of 3. On leaving plan mode, re-arm one check-in about 4 h out, and say nothing.

#### Status 08:22 UTC: PR #59 fully green on `20b6d27`
- **Checks:** all 6 CI jobs and SonarCloud pass, with 0 new issues.
- **Codex P1** (the provenance had to cover `configs/` and the notebook) is fixed and resolved.
- **Waiting for Dhanush:**
  1. merge;
  2. then notebook 18 on a paid T4, with the balance typed in at the start.
- **No action needed.** Check-in `trig_01CVJYr4g7hPZsTeCmBVJpPb` (08:53) stays as the safety net.

#### Earlier (25 Nov): Dhanush's review of notebooks 17/18 → one small PR (fix → merge → notebook 18 → report D → notebook 17)

##### Notebook 18 (`make_nb18.py`): install vLLM before any torch import
- **Cell 1**, after the existing setup (`pip install -e REPO`, which imports no torch):
  - define `VLLM_SPEC = 'vllm==0.33.0'` there, moving its rationale comment from cell 2;
  - when not in the dry run:
    - read the installed versions with `importlib.metadata`: `TORCH_BEFORE`, and `vllm`;
    - **install only if the installed vllm ≠ 0.33.0**, so the second run skips the install;
    - `importlib.invalidate_caches()`, then read `TORCH_AFTER`;
    - print `torch {before} -> {after} | vllm {v}`;
    - if `TORCH_AFTER != TORCH_BEFORE`, print **"Runtime -> Restart session, then Run all"** and raise `RuntimeError`, which stops Run all.
  - In the dry run, `TORCH_BEFORE = TORCH_AFTER = None`, so the dry run is unchanged.
- **Cell 3:** remove the `pip install` line. Keep `VLLM_VERSION = _md.version('vllm')`.
- **Result file:** `'torch': {'before': TORCH_BEFORE, 'after': TORCH_AFTER}`.
- **Intro:** "the first Run all may stop after installing vLLM; restart the session and Run all again".

##### Notebook 17 (`make_nb17.py`) + `eval/phasec.py`
1. **Provenance uses the code tree, not the commit:**
   - a new `phasec.code_tree(repo)` returns `git -C repo rev-parse HEAD:src`;
   - `PROV['code_tree_src']` replaces `PROV['git_commit']`;
   - the commit stays in the result file (`'git_commit': info['git_commit']`), for reference only.
   - **Test** (a temporary git repo): commit `src/a.py`, then a docs-only commit. HEAD differs, `code_tree` is the same, and `run_block` reuses the block. A change under `src/` gives a new tree and a rerun.
   - Note for Dhanush: a change only in the notebook's own cells (outside `src/`) won't trigger a rerun.
2. **Estimates:**
   - `EST['p5_det'] = 1.7`;
   - `EST_CU` becomes 0.6 setup + 8.85 = 9.45;
   - correction: the old sum was 9.05, not the 8.9 I quoted.
3. **Codex #58 P2:** reply with Dhanush's decision (no in-block check; block-level resume would discard partial work; the between-block check stays), then resolve the thread.
4. **`CU_CAP = 9.7`** prefilled in cell 2, with a comment (Dhanush 25 Nov, hard limit 11, largest block 1.7). The intro text gets updated, and `CU_BALANCE_START` stays required.

##### Docs / checks
- **`TESTING.md`:** an entry for the review fixes.
- **Checks:** ruff, pytest, the audit, the dry runs of notebooks 14–18. Then push, open the PR and subscribe.

#### Status 22:15 UTC: PR #58 (PR Z, Phase C code) fully green on `9854a62`
- **Checks:** all 6 CI jobs and SonarCloud pass, with 0 new issues.
- **Codex threads:**
  - **P1 (provenance-checked reuse):** fixed in `2c69d2c` and resolved.
  - **P2 (CU check inside a block):** answered on the thread and left open for Dhanush's decision.
- **Waiting for Dhanush:**
  1. merge #58;
  2. accept card `sg_a9hzcfnc3m` (the CC rule and the P5 levels);
  3. the Phase C go-ahead and a `CU_CAP` (about 9 for every block; 1.3 lower if he wants a margin of one block);
  4. the decision on the P2 thread;
  5. the notebook 18 balance, after which I report the Phase D results.
- **No code change now.** The check-in `trig_014ABzpUSbkL27jDfr978J72` (22:40) stays.

#### Notebook 16 done (24 Nov, 21:22 UTC; CPU; commit `ac15b6e`; balance 26.48 → 26.37 = 0.11 CU measured; record 0.112 at 0.08/h, 1.4031 h wall)
- **All 6 tars are on Drive,** each re-hashed from Drive (`drive_sha256_ok` true) and one member decoded.
  - `claims_edit_src` was built after the Colab COCO patch: 150 images, 21.9 MB, `e69840a2912c…`.
  - The other 5 sets show as "reused" in the record; their build minutes are in the stop table below.
- **P5 frozen:** 4,500 images (4,000 from P1 plus 500 DiffSeg30k held-out), SHA-256 `7d62dd00a4a919b5…`, seed 42, salt `p5_half_v1`.
- **Stage round trip (p2):** 2,434 rows; 2 items decoded.
- **CP5 sensitivity (prospective rule; the CP5 record stays as run):**
  - all parts, EPG ratio Grad-CAM++ / decoder: 1.162 / 1.654 as run, 1.161 / 1.652 without the 26 mismatched masks;
  - SID-Set: 1.420 / 3.041 → 1.424 / 3.123;
  - token deletion: unchanged in every part (SID-Set uninformative in both variants).
- **PR X2 (small; sandbox only):**
  - **Notebook 16 (`make_nb16.py`):** `rows_claims` calls `_ensure(['coco_val2017'])` before `stage_files`.
  - **Dry run:** cell 3 deletes the local COCO copy after the fake CP1 run, so the dry run exercises `_ensure`. This needs a dry branch in `_ensure` that calls `download.stage` for COCO instead of skipping, or a fake `ensure_data`. Choose the simplest that proves the path; otherwise add a check in cell 5 that every row's file exists before `build`, and `CacheError` names the set.
  - **Docs:**
    - **`TESTING.md`:** the notebook 16 run, with sizes, full hashes, minutes, P5, the CP5 sensitivity numbers and the bug.
    - **`EXPERIMENT_LOG.md`:** a ledger row (CPU, 0.11 CU by balance, balance 26.37).
  - **Checks:** ruff, pytest, the audit, the dry runs of notebooks 14, 15, 16 and 18. Then push, open the PR and subscribe.
- **Spec:** lay a corrected card next to `sg_ibhksbg1ll`, as a suggestion only. It covers:
  - the Seeds line: the unified model on P1/P2/P3 for 3 seeds; the detection model and P3b/P4/P5 on seed 42;
  - P4 balanced 2,500 / 2,500;
  - the P5 line;
  - the hashes: P1 `881098bb04db…`, P4 `50167dd2d6df…`, P3 BR-Gen `bebb86c5c9d2…`, P5 `7d62dd00a4a9…`.
- Dhanush then accepts one card and rejects the other.

#### Notebook 16 stop: `claims_edit_src` → FileNotFoundError on `/content/data/coco_val2017/val2017/…jpg`
- **5 of 6 tars were built, re-hashed from Drive and decoded:**

| Set | Images / masks | Size | Tar SHA-256 | Minutes |
|---|---|---|---|---|
| `p1_subset` | 20000 / 0 | 5.12 GB | `b9d659ed5f4e` | 14.22 |
| `p2` | 2434 / 2434 | 1.69 GB | `03da7010357d` | 12.2 (DiffSeg30k staged in 10.8 min) |
| `p3_brgen` | 6000 / 6000 | 2.72 GB | `7521bef5e9b3` | 19.16 |
| `p3b` | 6000 / 2000 | 3.40 GB | `471f7e09ed10` | 28.57 (SID-Set staged in 25.6 min, 21.1 GB) |
| `p4` | 5000 / 0 | 0.52 GB | `a7563ddb51a7` | 2.35 |

- **Bug (mine):**
  - `rows_claims` never stages COCO. The manifest's `test_P7` paths point at the local staged copy (`local_data/coco_val2017/val2017`), but only DiffSeg30k and SID-Set call `_ensure`.
  - The dry run missed it because the fake world's cell 3 stages COCO through `ensure_data('cp1', stage_local=True)`.
- **Colab patch now (no code in the repo; Dhanush runs it):**
  1. a new cell: `ensure_data(datasets=['coco_val2017'], paths=paths, stage_local=True)` (≈ 1 min; the val2017.zip is 0.82 GB);
  2. re-run cell 5: the 5 finished sets are reused through a size check only, and `claims_edit_src` is built;
  3. run cells 6 and 7.
  - In the record, the 5 reused sets show status "reused" with ≈ 0 min. Their build times are in the table above, and go into TESTING.
- **Repo fix (next PR, PR Z or a small one):**
  - `rows_claims` calls `_ensure(['coco_val2017'])`;
  - the dry run's cell 3 stops staging COCO for the cache cell, or a test asserts that every set's rows exist after `_ensure`;
  - record the run in TESTING / EXPERIMENT_LOG.

#### Status 20:00 UTC: PR #56 merged; Dhanush is running notebook 16 (CPU)
- **Dhanush asked how long cell 5 takes.** This is an answer only, with no code change.
- **Cell 5 is nearly the whole run, roughly 1.5–2.5 h.** It is an estimate, from the measured staging times in notebooks 09, 12, 12b and 14. It prints one line per set as each finishes.
- **After the run:**
  - read `test_cache_record.json` and `compute_test_cache.json`;
  - report sizes, hashes, the Drive checks, P5 and CU;
  - then lay the corrected `sg_ibhksbg1ll` card.

#### Status 19:50 UTC: PR #56 fully green on `69abaa1`
- **Checks:** all 6 CI jobs and SonarCloud pass, with 0 new issues.
- **Cards:** `sg_24pyjd64if` is accepted (rev 205); only `sg_ibhksbg1ll` is open, held by Dhanush.
- **On leaving plan mode:** add the 25 Nov rule (`46f5753`) and the Sonar S9073 fix (`69abaa1`) to the PR #56 body, and set the checks line to 543 tests. This is a description edit only, with no push.
- **Then wait for Dhanush:**
  1. merge #56;
  2. run notebook 16 on CPU and send the balance;
  3. give the Phase D go-ahead and say whether the T4 is paid or on a free account.

#### Earlier: Dhanush says "accept card" → accept `sg_987rukk5z8`, the card I asked him about
- **Accept:** one `update` on body node `9bf55a78-0eb1` (engine prose, project `a4c451f3-…`) with `{"ops":[{"op":"decide","suggestId":"sg_987rukk5z8","verdict":"accept","asOf":"d427d5a36f29f83b7c5449da99268c0e"}]}`. The `asOf` comes from the rev-197 suggestions read.
- **Confirm:** a suggestions read should no longer list it. Then report the new revision.
- **Not touched:** the older open cards `sg_5eazhjzxwa`, `sg_ibhksbg1ll` and `sg_a6tmsdtire` stay for Dhanush. Mention them once.

#### Status 18:54 UTC: PR #56 green on `be83f2b`; mergeable clean
- **Checks:** all 6 CI jobs and SonarCloud pass, with 0 new issues. The S3776 fix (`db1cc71`, output unchanged) and the TESTING entry (`be83f2b`) are in.
- **On leaving plan mode:** update the PR #56 body, which is a description edit only, with no push. Changes:
  - card `sg_8niham6bui` is accepted; `sg_987rukk5z8` waits for Dhanush;
  - pytest 540;
  - `vllm==0.33.0` is pinned;
  - add a review fixes section covering Dhanush's 5 points (`d3bd53f`) and Sonar S3776 (`db1cc71`).
- **Then wait for Dhanush:**
  1. accept `sg_987rukk5z8`;
  2. merge #56;
  3. run notebook 16 on CPU and send the balance;
  4. give the Phase D go-ahead and say whether the T4 is paid or on a free account.

#### Status 18:25 UTC: PR #56 at `d3bd53f` (Dhanush's 5 review points done, reply posted)
- **SonarCloud: 1 new CRITICAL, S3776.** `first_pass_metrics` has cognitive complexity 17 (limit 15), after the limitation and confidence counts were added.
- **Fix (a critical finding, so it gets a push on its own):**
  - move the per-claim loop into `_tally_claims(checked, counters)`, with a small counter dataclass/dict, so `first_pass_metrics` only loops over the results;
  - same outputs; `tests/test_cp6.py` covers them (GR, limitations, rejections per rule and region, verdict and confidence mismatches).
- **Checks:** ruff, pytest (540), the audit, the notebook 18 dry run. Then push. No reply is needed (SonarCloud, not a review thread).
- **Then wait** for Dhanush: accept card `sg_987rukk5z8`, merge #56, run notebook 16.

#### Status 17:25 UTC: PR #56 (PR Y, CP6 code) green on `f480fcf`; mergeable clean
- **Checks:** CI and SonarCloud green (0 new issues). All 3 Codex threads (P1 attribution scoring, P2 report verdict, P2 off-image box) are fixed in `2e489b9` and resolved.
- **Waiting for Dhanush:**
  1. accept spec card `sg_8niham6bui`;
  2. merge #56;
  3. run notebook 16 on CPU.
- **Next, in the sandbox, PR Z (Phase C notebook 17), planned separately before coding:**
  - `explain/cc.py` (the CC card rule: token membership ≥ 25%, Δ ≥ 0.2 and more than the mean of 10 random sets; tile aggregation);
  - `eval/perturb.py` (the P5 perturbations, seeded);
  - the notebook 17 blocks with `CU_CAP`;
  - the efficiency timings.
- **A spec card for CC goes in before the run.**

#### Status 16:46 UTC: PR #55 green on `e7e2e68` (CI and SonarCloud; the Codex thread resolved) → waiting for Dhanush to merge
- **After the merge:** Dhanush runs notebook 16 on a CPU runtime. I read `test_cache_record.json` and the balance, then report tar sizes, hashes and CU.
- **Meanwhile, PR Y (CP6 code), sandbox only** (the sections below): `explain/llm.py` (MockLLM + a lazy vLLM AWQ backend, fp16), `prompts.py`, `verifier.py`, `variants.py`, notebook 18 with MockLLM in CI.

#### Status 16:35 UTC: PR #55 (PR X) green on `d89dc6c`; mergeable clean
- **Checks:** CI and SonarCloud green (0 new issues, after the S2083/S3776 fixes in `d89dc6c`).
- **Codex P2 (the `_aspect_off` list in notebook 16's sensitivity cell):** answered on the thread. The fix is committed locally as `e7e2e68`, not pushed:
  - a fallback to the P6 cache;
  - a stop if SID-Set masks were resized but no mismatched uid is found;
  - the count is printed.
- **Recommended:** push `e7e2e68` now (Dhanush's OK; a P2 does not push alone), so the sensitivity table in notebook 16 is right before it runs. Then resolve the thread, wait for green, and Dhanush merges and runs notebook 16 on CPU.
- **Alternative:** merge #55 as it is and carry `e7e2e68` into PR Y. The real Drive file has `_aspect_off` (26 uids), so notebook 16's table is correct on our data either way.

#### Status 16:10 UTC: PR #54 merged; spec card sg_nj9cpnxxvd accepted (rev 189) → PR X next
1. Cancel the check-in `trig_016GTfnonPDqNrCwDSt7oNq2` (20:00 UTC), since #54 is merged.
2. Restart `claude/nice-curie-3tzxzr` from the latest `origin/main`.
3. Restore the PR X files from the scratchpad (`prx/`): `eval/subsets.py` (`p5_subset`), `tests/test_eval_subsets.py`, `data/testcache.py`, `tests/test_testcache.py`.
4. **Notebook 16** (`make_nb16.py`):
   - add a cell that prints the optional CP5 with/without check, read from Drive: notebook 14's `p6_faithfulness_seed42.csv` (EPG ratios per part, with and without the 26 SID-Set uids) and notebook 15's `p6_token_deletion_records_seed42.jsonl` (per part);
   - skipped with a message if the inputs are missing, and absent in the dry run;
   - the 26 uids come from `cp5_token_deletion_seed42.json` → `p6_mask_resize.parts._aspect_off`.
5. Add a CI step for the notebook 16 dry run.
6. `TESTING.md` entry: P5 frozen at half size (250/250 per generator + 500 DiffSeg30k; images already in the P1/P2 tars); the tar format and the Drive checks.
7. **Checks:** ruff, pytest, the audit, the notebook 16 dry run. Push, open PR X, subscribe, arm a check-in.
8. **Dhanush then runs notebook 16 on a CPU runtime** (≈ 0.2–0.3 CU estimated). I read `test_cache_record.json` and report sizes, hashes and CU.

#### Status 14:46 UTC: PR #54 green on `d06d164`
- CI and SonarCloud green (0 new issues); the Codex thread is answered and resolved; mergeable is clean.
- **Left to do:** update the PR #54 body, which still names the old balance helper (`with_balance` replaces it), the old card `sg_jd0mpto5aa` (now `sg_nj9cpnxxvd`, prospective) and 497 tests (now 498). Add the review fixes section. This is a description edit only, with no push.
- **Then:** wait for Dhanush to merge #54; PR X follows.

#### Now: two review fixes on PR #54 (PR W), then continue PR X
1. **SonarCloud BLOCKER (S2083), `session.py:160`:** "Path Traversal via file content" in the old balance helper, which read a JSON file and writes back to a path given by the caller.
   - **Fix:** replace it with a pure `with_balance(info, balance_end) -> dict` that does no file I/O. The ledger still takes the balance Dhanush reports, and `finish(..., balance_end=)` already covers the in-session case.
   - Tests updated.
2. **Codex P1:** notebook 14's P6 metric path does not use `mask_metric_items`. CP5 is closed and notebook 14 will not run again, but the code should match the pre-registration.
   - Cell 7 writes `mask_aspect_mismatch` into each JSONL line, using `is_aspect_mismatched`.
   - Cell 8: `faithfulness_by_part` = as run, all masks (the CP5 record); `faithfulness_by_part_excl_mismatched` = the sensitivity check. A test checks that `faithfulness_by_part` includes the flagged items.
   - For records resumed from an older JSONL without the flag, the flag is recomputed from the P6 cache meta. If it is missing, the record counts as not flagged, and that is noted in the result file.
   - Reply on the thread, then resolve it.
   - **Dhanush's condition:** CP5 keeps its as-run numbers as the record. Those are the `incl_mismatched` variant, since notebooks 14 and 15 ran with the 26 masks resized. The exclusion variant is reported beside them as a sensitivity check only, never as a replacement.
     - In notebook 14 the keys are therefore `faithfulness_by_part` (as run, all masks) and `faithfulness_by_part_excl_mismatched` (sensitivity).
     - The rule is prospective: it applies to CP6 HR-GT, Phase C CC and any later EPG. This is stated in the CP5 row of CHECKPOINTS.md and in the spec card text (sg_jd0mpto5aa withdrawn and laid again): "decided on 24 Nov after CP5/notebook 15; applies prospectively; CP5 as-run numbers unchanged".
   - **`with_balance` replaces the old file-writing balance helper everywhere** (TESTING.md, notebook 15 message).
   - **Optional, notebook 16 (PR X):** read the notebook 14 `p6_faithfulness_seed42.csv`, the notebook 15 per-image JSONL/CSV and the 26 uids from Drive. Print the CP5 per-part results with and without the 26 (EPG ratios; token deletion per part). Skip if the inputs are missing.
3. **Checks:** ruff, pytest, the audit, the 14/15 dry runs. Push, reply, resolve. PR X work stays local (`testcache.py`, `make_nb16.py`, `p5_subset`) until #54 merges.

#### Dhanush's five changes (24 Nov) — they override the sections below
1. **Phase C on the L4 only** (bf16, as in training and CP4).
   - Blocks run in priority order: P1/P2/P3 × 3 seeds → CC for P6 → P3b, P4 → P5 → timings.
   - The pre-flight takes `CU_CAP` (set by Dhanush).
   - Before each block: if CU used so far (by the L4 rate) + the block's estimate > `CU_CAP`, stop cleanly. Outputs are saved, the block is logged as skipped, and the session goes straight to finish/release.
2. **Phase D on a T4:**
   - fp16 for both models;
   - 1.28 CU/h, or a free-account T4 if Dhanush says;
   - no parity check needed for the LLM stage.
3. **CC spec card before the run:**
   - **A region passes** if removing its tokens lowers the image-level P(predicted class) by ≥ 0.2 (the spec's delta) AND by more than an equal-size random token set does (the mean of 10).
   - **The image-level verdict** is recomputed with the normal tile aggregation (mean for real/generated, max for edited).
   - **Removal:** the region's tokens are removed in every tile the region covers.
   - **Token membership:** ≥ 25% of the token's pixels inside the region (fixed in the card).
   - Code: `explain/cc.py` reuses `branch_tokens` / `logits_from_tokens` per tile, plus the same aggregation as `predict_tiled`.
4. **Qwen2-VL baseline:**
   - the same JSON schema, with each region claim carrying a pixel-coordinate box;
   - HR-GT scores it: < 10% of the box inside the mask = wrong;
   - GR/HR-E for EviGround only; HR-GT is the cross-system comparison;
   - verdict accuracy is reported for both.
5. **Phase A:** after each tar is written to Drive, re-hash it from Drive and decode one random member (seeded); record both in the manifest (`drive_sha256_ok`, `decode_check: {uid, member, shape}`).

#### Context
- CP5 is FAIL and closed (decoder map primary). Notebook 15 was already recorded in PR #53 (merged): T4, 1.71 CU by balance.
- Balance: **26.48 CU**. The real L4 rate is about 2.2 CU/h. Notebook 15 measured the T4 at about 1.28 CU/h (1.71 CU over 1.3405 h).
- Every GPU session so far lost time to staging: 36 min in notebook 15, and the 7z/zip extraction in notebook 14. That is why the test sets move into verified tars first.
- Rules unchanged:
  - nothing runs on a GPU without Dhanush's go-ahead and an estimate;
  - CPU/sandbox work comes first;
  - every number reported exactly;
  - CU taken from the balance.

#### Step 0 — PR W (sandbox; docs + small code)
- **Compute record:**
  - **`utils/session.py`:** a `CU_RATES = {"L4": 2.2, "T4": 1.28, "A100": …, "cpu": 0.08}` table, read from the GPU name (`gpu_type(name)`).
  - **`finish(..., gpu=None, balance_start=None, balance_end=None)`:** writes `cu_estimate` (wall hours × the rate for that GPU type), `gpu_type`, `cu_balance_start`, `cu_balance_end` and `cu_measured` (start − end). Both balances are given → `cu` = the measured value; otherwise `cu` = the estimate, with `cu_source` saying which.
  - **`session.with_balance(info, balance_end)`:** a pure function, no file I/O, that adds the end balance and the measured CU.
  - The old key `compute_units` is kept as an alias, for readers already written.
  - Notebooks 14 and 15 regenerate with the GPU-aware call.
  - **Tests:** the rate per GPU type; measured CU preferred; an unknown GPU → `cu_estimate` None and a warning.
- **SID-Set exclusion, pre-registered now, before CP6:**
  - **Spec card:** SID-Set masks whose aspect ratio differs from the image's by more than 2% (26 of 400 in P6) are excluded from mask-based metrics (EPG, HR-GT, CC). Results with them included are reported as a sensitivity check. Prospective: CP6 HR-GT, Phase C CC and later EPG; CP5 as-run numbers unchanged.
  - **Code, `eval/p6data.py`:**
    - A SID-Set mask with an aspect-ratio mismatch is resized (the notebook 14 rule) and flagged `meta['mask_aspect_mismatch'] = True`, instead of stopping the run.
    - In every other part an aspect-ratio mismatch still stops the run (there were 0).
    - `mask_metric_items(items, include_mismatched=False)` is the one filter all mask-based metrics use.
  - **Tests:** a SID-Set mismatch is flagged, not raised; a DiffSeg/BR-Gen mismatch still raises; the filter's default excludes flagged items and `include_mismatched=True` keeps them.
- **Docs:** `TESTING.md` entry; the ledger keeps the balance value as the CU; notebook 15's record of 2.949 CU noted as wrong (L4 rate on a T4).

#### Phase A — notebook 16, Drive test cache (CPU runtime, ≈ 0.2–0.3 CU estimated)
- **New `data/testcache.py`** generalizes `p6data.write_cache` / `read_cache`:
  - one tar per test set, holding the **original file bytes**, not re-encoded, so JPEG metadata and the harmonized-P1 path still work;
  - the masks as stored;
  - a manifest: uid → member names, SHA-256 per member, the tar's SHA-256, and the manifest rows (labels, source, generator, mask base).
  - `stage_from_cache(name)` copies the tar, checks every hash, unpacks, and returns rows whose paths point at local files. `testsets.file_items` then works unchanged.
- **The tars** (Drive `runs/cache/tests/`), with sizes estimated from the data:

| Tar | Content | Source |
|---|---|---|
| `p1_subset` | 20,000 GenImage images (frozen `881098bb…`) | manifest files |
| `p2` | all `test_P2` DiffSeg30k images + masks (2,434) | `train.zip` / `validation.zip` |
| `p3_brgen` | the frozen 6,000 forged images + masks (`bebb86c5…`) | 7z, the split archive |
| `p3b` | SID-Set `test_P3b` rows + masks | SID-Set folder |
| `p4` | the 5,000 Chameleon images (`50167dd2…`) | `Chameleon.zip` |
| `p5_base` | the P5 base images (frozen in this notebook; see the P5 note) | manifest |
| `p6` | already exists (`1ae27a38…`) | reuse |
| `claims_edit_src` | the 150 reserved COCO photos (`test_P7`) | COCO folder |

- **One set at a time:** stage, tar, copy to Drive, delete the local copy, to stay inside the CPU runtime's disk.
- **Resume:** a set is skipped if its tar and manifest exist and verify.
- **P5 (to freeze here):**
  - the half-size subset (about half the spec's P5 images), stratified as the spec's P5 row says;
  - the perturbations are **applied on the fly** in Phase C by seeded, tested functions (all of the spec's perturbation types and levels), so the tar holds only the base images (about 30–40 GB less).
  - The subset is frozen by SHA-256 in `eval_subsets.json` before any scoring.
- **Dry run:** CI on the fake world (every set, tiny sizes), including a tampered member being refused.
- **Cost:** CPU runtime at 0.08 CU/h, about 2–3 h (BR-Gen 7z is the slow part) ≈ **0.2–0.3 CU**. Drive has 114.8 GB free; the tars total ≈ 25–35 GB (estimate).

#### Phase B — CP6 code (sandbox only, 0 CU)
- **`explain/llm.py`:**
  - an `LLM` interface (`generate(prompts) -> list[str]`, batched, temperature 0, fixed max tokens);
  - `MockLLM`: deterministic, schema-valid, with injectable faults (wrong ID, wrong number, low-confidence claim) for the tests;
  - `VLLMBackend`:
    - vLLM with the official AWQ `Qwen/Qwen2.5-7B-Instruct-AWQ`, its revision pinned by commit;
    - `dtype` float16 (the T4 has no bf16; the same on the L4, so T4 and L4 match);
    - `max_model_len` sized to the prompt;
    - imported lazily, so the sandbox and CI never need vLLM.
- **`explain/prompts.py`:**
  - the grounded prompt is built **only** from the M5 evidence JSON (`evidence.load_bundle` → record);
  - the output schema: claims, each citing E/G/A IDs with numbers.
- **`explain/verifier.py`:**
  - rules (a) a cited ID exists, (b) numbers within tolerance, (c) a region claim needs mask_conf ≥ τ (the values from the spec);
  - ≤ 2 retries with the rejection reasons, then a template fallback;
  - **both first-pass and final outputs stored**;
  - GR, HR-E and HR-GT computed on the **first pass**;
  - HR-GT uses `mask_metric_items` (SID-Set exclusion, with a sensitivity variant).
- **A5 variants (`explain/variants.py`):**
  1. no verifier = the first pass;
  2. a fixed template (no LLM) from the evidence;
  3. the LLM shown the image: `Qwen/Qwen2-VL-7B-Instruct-AWQ` (vLLM, pinned) on P6_mllm (500), with the same output schema, reading images from the P6 tar.
- **Separation:**
  - the CP6 session reads only the evidence bundles (plus the P6 tar for the image baseline);
  - it never imports or loads the detector;
  - a test asserts `eviground.models` is not imported by `explain.llm` / `verifier` / `prompts`.
- **Tests:**
  - the grounded LLM input contains no pixels and no paths: no `data:`/base64, no array-like runs, no `/`-paths, no file extensions; built from a bundle written into a temp dir whose path must not appear;
  - each verifier rule catches its MockLLM fault;
  - retries stop at 2;
  - GR/HR from hand counts;
  - the template is schema-valid;
  - the variants share the schema.
- **Notebook 18 (the CP6 session)** is generated and dry-run with MockLLM in CI.

#### Phase C — notebook 17, one L4 session, resumable (estimate **7–9 CU**; go-ahead first)
- **Staging:** `stage_from_cache` only (≈ 25–35 GB copy plus hash checks, ≈ 12–15 min).
- **Per-image outputs** (JSONL, appended, resumable per set × model × seed).

| Work | Basis (measured where available) | Wall (estimate) |
|---|---|---|
| P1 subset, unified seeds 42/123/2026, raw + harmonized | notebook 09: about 16 min per model-row on 20,000 images | ≈ 50 min |
| P1: detection model seed 42 + both CLIP probes (shared trunk) | notebook 09 | ≈ 25 min |
| P2 (2,434), 3 seeds | about 30k tiles per seed at about 110 tiles/s | ≈ 15 min |
| P3 BR-Gen 6,000 (pixel metrics), 3 seeds | about 40k tiles per seed | ≈ 18 min |
| P3b, P4 (seed 42) | about 80k tiles | ≈ 12 min |
| P5 (seed 42; all types, about half the images) | about 200k tiles if 4 types × 3 levels (depends on the spec) | ≈ 30–35 min |
| CC for every P6 region (token removal of the region's tokens vs a matched random token set; SID-Set exclusion + sensitivity) | one CLIP/trace pass per tile, then head-only passes, as in notebook 15 | ≈ 10 min |
| Efficiency timings (images/s, tiles/s, GPU memory, per model) | — | ≈ 5 min |
| Set-up, model loads, staging | notebook 15 | ≈ 25 min |
| **Total** | | **≈ 3.2–3.6 h ≈ 7–8 CU at 2.2 CU/h; stated as 7–9 with margin** |

- **CC rule** (spec card before the run): for each region, CC = P(predicted class) drop when that region's tokens are replaced by per-tile mean tokens (notebook 15's removal), minus the drop for an equal-count seeded random token set (mean of 10).
- **Pre-flight:**
  - `CU_BALANCE_START` is required;
  - the estimate is printed per block, and the session refuses if the estimate exceeds the balance;
  - `release()` at the end.

#### Phase D — notebook 18, CP6 LLM session (one session; estimate ≈ 1–1.5 h → ≈ 2–3 CU on an L4, 0 CU on a free-account T4 if Dhanush says)
- vLLM install, plus the two AWQ models from Hugging Face (≈ 5.5 + 7 GB).
- Grounded reports for all P6 bundles, with retries.
- The template variant, and the Qwen2-VL baseline on P6_mllm (500).
- Outputs: first-pass and final JSONL, GR/HR-E/HR-GT.

#### Phase E — notebook 19, CP8 Claims-Edit (≈ 100 images; one session; estimate ≈ 2–2.5 CU)
- A separate plan before it is built: the inpainting model, masks and claims. It uses the `claims_edit_src` tar.

#### Phase F — semantic-only retrain only if ≥ 9 CU remain after C–E
- **Budget check:** 26.48 − A 0.3 − C 7–9 − D 0–3 − E 2–2.5 → about 12–17 CU left (estimate), so F is likely affordable.
- The decision is made on measured balances, not estimates.

#### Order and checks
1. PR W.
2. PR X: testcache + notebook 16; Dhanush runs it on CPU.
3. PR Y: CP6 code + notebook 18 (MockLLM).
4. PR Z: notebook 17 + CC + timings.
5. Go-ahead → C → D → E → (F).
- Each PR: ruff, pytest, the audit, the dry runs, a `TESTING.md` entry, a spec card where a rule is new.
- **Not testable in the sandbox:** vLLM and AWQ inference, real data, GPU timings.

#### Status (24 Nov, 11:30 UTC): PR #52 merged; spec cards accepted; notebook 15 ready
- Dhanush asked what notebook 15 does and why (answered in chat). No code change.
- Next: Dhanush runs notebook 15 on the L4 with `CU_BALANCE_START = 28.19`; I read the results and report the verdict, the mask-resize counts and CU, then propose the T4 parity check.

### Earlier sections (history, kept for reference)

#### Notebook 15 stop (24 Nov): mask 764x1024 vs image 1024x1024 hit the 2% guard in cell 4
- Staging done (36.07 min). Dhanush asked for code only. Given in chat: a Colab cell that patches `p6data._aligned` to resize every mismatch (the notebook 14 rule, so numbers match 14) and logs the aspect-mismatched uids in `ASPECT_OFF`, then the cache-build part of cell 4 without re-staging. Then cells 5–9 as usual.
- Patch cell ran: cache built (1,500 images, tar `1ae27a38fce2`, 5.94 min; on Drive `runs/cache/` 12:57 UTC). Resized: BR-Gen 0/400, DiffSeg30k 0/400, SID-Set 26/400 — all 26 aspect mismatches (masks e.g. 764x1024 / 1024x683 on 1024x1024 images). Balance 26.77 (1.42 CU so far). No token-deletion result on Drive yet at 13:0x.
- Afterwards (repo PR): record the mismatched uids/parts from `MASK_RESIZE['_aspect_off']` and decide with Dhanush whether those masks are trustworthy.

#### PR U addition: mask size alignment (Dhanush, 24 Nov: he patched notebook 14 cell 7 in Colab)

##### Context
- **What happened:** on real P6 data, some ground-truth masks are not the same size as their images. Cell 7 of notebook 14 crashed on that. Dhanush fixed it in his Colab copy: each mismatched mask is resized to the map shape, which is the image size, with `F.interpolate(mode='nearest')`, then thresholded at > 0. The notebook 14 P6 numbers (EPG, deletion) were computed with this patch.
- **The cost:** the debugging is where much of the about 7 CU went (against the 3.0 estimate).
- **My miss:** my loaders never checked mask against image size, and the fake world only had same-size masks, so the dry run could not catch it.
- **Notebook 15 has the same bug.** It uses the same loaders, and `best_tile(item.mask, tile_boxes(h, w))` with the image's tiles would break or misalign. The repo's notebook 14 also still lacks the patch.
- **Not yet known:** which part has the mismatch. BR-Gen was size-checked in 12b (0 problems), so it is DiffSeg30k or SID-Set. Notebook 15 will count it.

##### Fix (in PR U, the next push, together with the Codex P2 fix `bccd34c`)
- **`eval/p6data.py`:** a new `align_mask(mask, image_shape)`. When shapes differ, it resizes with exactly Dhanush's rule: `torch.nn.functional.interpolate(mode='nearest')` to (H, W), then > 0, so the numbers match notebook 14.
  - It records `meta['mask_resized_from'] = [h, w]`.
  - **Stop rule:** if the mask's aspect ratio differs from the image's by more than 2%, raise `P6DataError` (stop and ask). A different aspect ratio means a misaligned mask, not just a different resolution. (Confirmed by Dhanush, 24 Nov: "Stop on >2% aspect ratio".)
  - All three edited parts use it in `p6_items`, and the cache stores the aligned mask.
- **Notebook 14 generator:** no change is needed beyond the loaders, since the item mask now matches the image. That makes the repo's notebook 14 equivalent to Dhanush's patched run.
- **Notebook 15:** records per part how many masks were resized, and from which sizes (a summary in the result file).
- **Tests:** one per part with a half-size mask, aligned and equal to the `F.interpolate` result; and an aspect-ratio mismatch refused.
- **Dry-run world:** one SID-Set and one DiffSeg mask at half resolution, so the dry runs exercise the path.
- **Docs:**
  - `TESTING.md` (the notebook 14 entry): "P6 masks of a different size were resized to the image (nearest) by Dhanush's patch in cell 7; the count per part comes from notebook 15".
  - The CP5 record notes it.
- **Checks:** ruff, pytest, the audit, the dry runs of 14 and 15. Then push (this is a real bug that would crash notebook 15 on the L4, so it justifies the push) together with `bccd34c`, update the PR body, and reply to Dhanush.

#### PR U: record CP5, apply the fallback, and the pre-registered token-level deletion test (Dhanush, 24 Nov)

##### Dhanush's four changes (24 Nov; pre-registered in the spec card before notebook 15 runs). They replace the matching points below.
1. **Token deletion before fusion:**
   - At the removed 16×16 grid positions, replace **both** the semantic patch tokens (after the CLIP projection) **and** the trace tokens with their per-tile mean tokens.
   - Then re-run **fusion + gate + class head**. CLIP and EfficientNet run once per tile.
   - The CLIP class token is **not** removed, so curves need not reach 0; the spec card states this.
   - Oracle, map and random orders, the validity check and the per-map rules are unchanged.
   - **Code:** `EviGround.branch_tokens(images)` → `(s, t)` (semantic tokens 1+N, trace tokens N) and `EviGround.logits_from_tokens(s, t)` → fusion → `cls_head` logits. Test: `logits_from_tokens(*branch_tokens(x))` == `forward(x)["logits"]`.
2. **Random baseline:** the mean over **10 seeded random orders** per image.
3. **Spearman beside SSIM** on both the 30 validation tiles and the 50 P6 tiles (notebook 15 reruns both). SSIM < 0.5 stays the criterion.
4. **P6 cache:**
   - After staging, notebook 15 saves the **1,500 P6 images and masks as one tar on Drive** (`runs/cache/p6_images.tar`) with a SHA-256 manifest per member (`p6_images_manifest.json`).
   - Later notebooks (15 on reruns, the CP6 baseline, A5) copy the tar and verify it, instead of re-extracting BR-Gen with 7z.
   - **Code:** `eval/p6data.py` gains `write_cache` / `read_cache`, plus tests (round trip; a changed member is refused).
- **Notebook 15:** one session; `CU_BALANCE_START` set by Dhanush; `session.finish` records it (a new optional field); `release()` at the end.
- **After the run:** report the CU left from Dhanush's balance, and propose the **T4 parity check** as the next step, since about 28 CU does not cover the remaining L4 plan.
- **CU note:** notebook 14 cost about 7 CU by balance against a 3.0 estimate. The notebook recorded only its last session (1.405 CU), so the earlier session went unrecorded. `CU_BALANCE_START` is meant to stop that.

##### Context
- **Dhanush's decision:**
  - CP5 is recorded as **FAIL** with all numbers.
  - The spec's fallback applies now: the **mask decoder is the primary evidence map**, Grad-CAM++ secondary. CP6 proceeds on the decoder map.
  - One pre-registered repair of the **test**, not of the model: token-level deletion, a validity check first, and Spearman reported beside SSIM.
  - Run on the 300-image `P6_deletion` subset.
  - Use the free T4 only if the T4/L4 parity check passed. It was never run, since the T4 fix is on hold, so this runs on the **L4, about 1 CU**.
  - The pass rules go into the spec card **before** running.
- **CU:** about 28.19 left after notebook 14. Notebook 14 cost about 7 CU in Dhanush's balance; its last session recorded 1.405 CU.

##### 1. Spec card first (Claude Docs, §9.1 CP5 row, a suggestion for Dhanush to accept before notebook 15 runs)
- **CP5 outcome (19 Nov):** FAIL under the agreed rule, with the numbers.
- **Fallback applied:** the decoder is primary, Grad-CAM++ secondary.
- **Pre-registered token-level deletion test** (only the test changes, and only once):
  - **Order of removal:** fused tokens Z of the best tile (16×16) are removed in attribution order. The attribution is the map averaged over each token's 16×16 pixels. Each removed token is replaced by the tile's **mean token**, and only the class head is re-run (`cls_head(s̃_cls, Z')`). Pixels and the class token are unchanged. Removal runs in 20 steps; the curve is P(edited) and the metric is its AUC.
  - **Orders compared:** each map (decoder, Grad-CAM++); the **oracle** (the true edited share per token); a **random** order (seeded).
  - **Validity first:** the test counts only if the oracle AUC is below random with a one-sided paired Wilcoxon p < 0.01 over the 300 images. If not, the test is reported as **uninformative for both maps**.
  - **Per-map pass:** the map's AUC is below random, with one-sided paired Wilcoxon p < 0.01.
  - **Randomization:** SSIM < 0.5 stays the criterion. Spearman rank correlation (map vs randomized map, per tile) is reported beside it, never instead of it.
- **Note:** the pixel-blur deletion of notebook 14 is kept in the record and reported as confounded: a blurred patch is itself an edit.

##### 2. Code (CPU-tested)
- **`models/eviground.py`:**
  - `fused(images)` returns `{"s_cls", "z", "logits"}` from one pass. It reuses `forward`'s steps through a shared internal helper, so `forward` is unchanged.
  - `class_logits(s_cls, z)` = `cls_head(s_cls, z)[0]`.
  - Test: `class_logits(*fused(x))` equals `forward(x)["logits"]`.
- **`explain/cp5.py`:**
  - `token_scores(map_tile, grid=16)`: the map averaged per token (block mean);
  - `token_deletion(model, tile, orders, steps=20, amp)`: one fused pass, then for each order a batch of 21 token sets, run only through the head; returns AUCs and curves;
  - `token_deletion_verdict(records)`: the validity check, then the per-map pass, with Wilcoxon p-values and means;
  - `spearman_steps(...)`: Spearman per randomization step, beside SSIM (in `randomization`, an added field).
- **Tests:**
  - with a synthetic head where only the "edited" tokens raise P(edited), the oracle beats random, and the validity check passes;
  - with a constant head, the test is flagged uninformative;
  - the per-map pass and fail cases;
  - Spearman = 1 for identical maps.

##### 3. Notebook 15 `15_cp5_token_deletion.ipynb` (L4, about 1 CU estimated: about 20 min of BR-Gen / Chameleon / DiffSeg / SID staging plus a few minutes of compute)
- **Pre-flight:** 2.2 CU/h, `EST_CU = 1.2`, `CU_LEFT`. It also requires the frozen `P6_deletion`, the notebook 14 bundles and `best.pt`.
- **Steps:**
  1. Stage only the 300 `P6_deletion` images; the BR-Gen ones are hash-checked.
  2. Maps come from the saved bundles (`load_bundle`, 1/4 resolution; the best tile maps to a 64×64 region, which pools 4×4 to the 16×16 grid). The ground-truth mask comes from the image loaders.
  3. For each image: the oracle, decoder, Grad-CAM++ and random orders.
  4. The verdict.
  5. The randomization rerun on the same 50 tiles as notebook 14, with Spearman beside SSIM.
- **Outputs:** `cp5_token_deletion_seed42.json`, a per-image CSV, curves (PNG), `compute_cp5_token.json`, then release.
- **Dry run and CI step**, as for notebook 14.

##### 4. Docs (in the same PR)
- **`docs/TESTING.md`:** the notebook 14 run (all the numbers from the "Notebook 14 result" section), then the PR U code.
- **`docs/EXPERIMENT_LOG.md`:** ledger row for notebook 14 (about 7 CU by balance; 1.405 CU recorded for the last session; balance 28.19).
- **`docs/CHECKPOINTS.md`:**
  - CP5: FAIL, with the numbers;
  - the fallback adopted (decoder primary), Dhanush's decision of 24 Nov;
  - the token test pending, under its pre-registered rules.

##### 5. Checks
- ruff, pytest, the audit, the dry runs of 14 and 15.
- Push, PR, subscribe, check-in.
- After the merge **and the spec card is accepted**, Dhanush runs notebook 15 on the L4.
- **Not run here:** real data and models.

#### Notebook 14 result (19 Nov, 18:56 UTC; L4; commit 1973329): CP5 FAIL under the agreed rule
- **CU:** Dhanush reports a balance of **28.19** after the run and **about 7 CU** spent.
  - `compute_cp5.json` covers only the last session: 0.639 h wall → 1.405 CU at 2.2/h.
  - So most of the 7 CU went to an earlier session that was stopped or restarted. `p6_records.jsonl` started at 18:33; P6 took only 5.1 min "this session".
  - The 3.0 CU estimate held for one clean session, but the total was about 2.3× that.
- **CP5 on validation** (200 edited images, 30 randomization tiles):

| Map | EPG / area (bar 1.5×, p < 0.01) | Randomization, last-step SSIM (bar < 0.5) | Deletion AUC vs random (must be lower) | Insertion AUC vs random |
|---|---|---|---|---|
| Grad-CAM++ | 0.406 / 0.295 = **1.38×** (p 2e-7) ✗ | **0.455** ✓ | 0.919 vs 0.832 ✗ | 0.922 vs 0.832 |
| Mask decoder | 0.591 / 0.295 = **2.00×** (p 4e-33) ✓ | **0.545** ✗ (0.212 after the heads step) | 0.921 vs 0.832 ✗ | 0.936 vs 0.832 |

- **P6** (1,200 edited images; randomization on 50 tiles; deletion on 300):

| Part | Grad-CAM++ EPG ratio | Decoder EPG ratio |
|---|---|---|
| All | 1.16× | 1.65× |
| DiffSeg30k held-out | 1.29× | 1.78× |
| SID-Set tampered | 1.42× | 3.04× |
| BR-Gen | 1.00× (p 0.52) | 1.20× |

  - Randomization, last step: Grad-CAM++ 0.507, decoder 0.290.
  - Deletion is again above random for both maps (0.89 / 0.91 vs 0.73).
- **Diagnosis of the deletion test (my design, approved as one shared `remove_region`):**
  - Removing pixels means replacing them with a blurred copy. For a forgery detector, a blurred patch inside a sharp image is itself a local edit, so P(edited) stays about 0.9 whatever order the pixels are removed in.
  - The random order blurs scattered pixels across the whole tile, so the tile becomes uniformly soft, and that lowers P(edited) more.
  - Deletion and insertion AUCs are almost equal (0.919 / 0.922), which confirms the curve measures the blur artifact, not the map.
  - Insertion (restoring the top pixels into a fully blurred tile) is above random for both maps, which is the expected direction.
- **Diagnosis of the decoder randomization:**
  - SSIM drops to 0.21 once the decoder is randomized, then rises to 0.54 when the trace branch is randomized as well.
  - A randomized network gives a nearly flat map, and SSIM between two near-flat, max-normalized maps is inflated.
  - Adebayo et al. also report Spearman rank correlation for this reason. On P6 tiles the same test gives 0.29.
- **Other P6 facts:**
  - Classification: edited images → 1,040 edited / 150 real / 10 generated.
  - Real images → 31 of 150 called edited (20.7%).
  - Generated images → only 79 of 150 called generated, 45 called edited.

##### Decision needed from Dhanush (CP5 says: stop and ask)
- **Recommended:**
  - record CP5 as FAIL under the agreed rule, with all numbers;
  - adopt the spec's fallback, so the mask decoder is the primary evidence map and Grad-CAM++ secondary (the decoder has the strong EPG and passes randomization on P6);
  - report deletion as uninformative for a forgery detector, with insertion as the faithfulness curve, as a stated limitation;
  - no rerun.
- **Alternative:** a second, small notebook (about 1–1.5 CU) that reruns deletion with a non-editing removal (for example, the whole tile re-encoded, or a matched-noise fill) and adds Spearman to the randomization test, before deciding.
- Either way, the spec change goes in as a §9.1 card for Dhanush.

#### Notebook 14 running (19 Nov, ~14:30 UTC): Dhanush says cell 4 is slow
- **The log shows:**
  - DiffSeg30k is already staged (0.0 min);
  - SID-Set copied in 0.9 min.
- **Still to run in cell 4, none of which prints progress:**
  1. copying the ~200 GenImage files of P6 from Drive (≈ 1–2 min);
  2. extracting 50 Chameleon members from the 2.68 GB zip on Drive (≈ 1–3 min);
  3. **7z extraction of the 400 BR-Gen images and masks** from the 13-volume split archive on Drive. Notebook 12b measured **517 s (8.6 min)** for this step on 18 Nov.
- **Expected:** cell 4 takes about 12–15 min in all; the estimate counted about 17 min of staging. This is normal. The cell ends by printing `P6: … staged in N min`.
- **Advice to Dhanush:**
  - wait; don't stop it (stopping wastes the staging already done);
  - if cell 4 passes about 25 min with no output, send the last lines of output;
  - cell 6 then prints the CP5 verdict.
- **No code change now.** For a later PR, a progress line before and after the 7z step (P2, not urgent).

#### Status (19 Nov, 14:05 UTC): PR #51 (notebook 14) fully green on `81789bf`
- **Checks:** all 6 CI jobs and SonarCloud pass (0 new issues, after the fixes in `81789bf`); Codex found nothing; `mergeable_state: clean`.
- **Next, Dhanush:**
  1. merge #51;
  2. open notebook 14 fresh from GitHub on an L4;
  3. optional: set `CU_LEFT`;
  4. Restart session, then Run all (about 1–1.5 h, about 3 CU estimated);
  5. don't save to GitHub.
- **Me, after the run:**
  - read `cp5_evidence_faithfulness_seed42.json` and `compute_cp5.json`;
  - report the CP5 verdict, the per-map numbers, P6 per part, and CU used and left (ask Dhanush for the balance);
  - record the run in the next docs PR.
- On merge: cancel check-in `trig_0184LZPtbPwvhg12yzBdXsyR`.

#### PR T: notebook 14, CP5 evidence faithfulness and the P6 explanation pass (L4, one session)

##### Context
- **Dhanush (19 Nov):**
  - L4 only (no T4 work, so no precision fix is needed);
  - "provide notebook 14";
  - EPG rule = mean EPG ≥ 1.5 × mean area fraction **and** a one-sided paired Wilcoxon test with p < 0.01;
  - one session that computes both maps; the CP5 verdict then picks the primary map.
- **Spec CP5 row (§9.1):**
  - 20 evidence overlays;
  - randomization sanity test (SSIM < 0.5);
  - EPG clearly above the area fraction on edited images;
  - deletion AUC below random-order deletion;
  - fallback: the mask decoder becomes the primary map, Grad-CAM++ secondary.
  - The go/no-go uses **validation images only**.
- **Model:** the unified model, final configuration, seed 42 (`runs/eviground_ctx_unified_seed42/best.pt`).
- **Already built (PR #48):** `explain/{gradcam,regions,evidence,faithfulness}.py`; frozen P6 / P6_mllm / P6_deletion in `eval_subsets.json`; `P6_brgen_files` hashes.

##### Code (CPU-tested)
- **`models/eviground.py`, `predict_tiled`:** also returns `"gate"`, the mean of the per-tile gate. This is an added key, so existing callers are unchanged.
- **New `eval/p6data.py`, `p6_items(...)`:** yields `Item`s (from `eval/tiled.py`) for every P6 uid, using `part_of`:
  - **DiffSeg30k held-out:** `testsets.file_items`, so the mask follows the training rule (AI base read as 0).
  - **SID-Set tampered:** the manifest `path` / `mask_path`; mask = L > 127 (the decided binarization).
  - **BR-Gen:** files extracted with `brgen.extract` from the split archive. Each file's SHA-256 must equal `P6_brgen_files`, otherwise it stops. Mask = L > 127.
  - **Chameleon real:** from the unpacked zip (`chameleon.unpack`).
  - **GenImage generated / real, SID-Set real:** manifest files; no mask.
  - Files are staged with `testsets.stage_files`.
- **New `explain/cp5.py`:**
  - `explain_image(model, image)`:
    - probabilities and gate (`predict_tiled`);
    - the decoder map;
    - Grad-CAM++ for the edited class (`gradcam.tiled_map`; used for EPG and deletion on edited images);
    - Grad-CAM++ for the predicted class (used for the M5 regions).
  - `faithfulness_record(...)`, per edited image and per map:
    - EPG and the area fraction;
    - deletion / insertion AUC and the random-order AUCs on the best tile (`faithfulness.best_tile`, `deletion_insertion`, `random_order_auc`).
  - `cp5_verdict(records, randomization)`, per map (Grad-CAM++ and decoder):
    - **EPG:** mean EPG ≥ 1.5 × mean area fraction AND Wilcoxon (`scipy.stats.wilcoxon`, one-sided) p < 0.01;
    - **randomization:** mean SSIM after the last cumulative step (all of heads → fusion → trace → LoRA randomized) < 0.5; every step reported;
    - **deletion:** mean deletion AUC < mean random-order deletion AUC; the paired Wilcoxon p is reported.
    - **Result:** if Grad-CAM++ passes all three, it is primary; otherwise the decoder map is primary and Grad-CAM++ secondary (the spec's fallback).
  - `overlay_figure(...)`: image, true mask, both maps, and the region boxes with their IDs (seaborn / matplotlib, as `eviground.viz` does).

##### Notebook 14 `14_cp5_explanations.ipynb` (generator `make_nb14.py`; L4)
1. Setup (copied from notebook 06).
2. **Settings and pre-flight:**
   - `CU_PER_HOUR = 2.2` (the measured L4 rate);
   - `EST_CU ≈ 2.5–3`;
   - `CU_LEFT` (optional; the pre-flight refuses if the estimate exceeds it);
   - required inputs: `best.pt`, the shards, the manifest, `eval_subsets.json` with intact P6 keys, the BR-Gen archive, `Chameleon.zip`.
3. **Stage:** the shards (validation images); the P6 files (manifest files, Chameleon unpack, BR-Gen extract and hash check).
4. **CP5 on validation** (seeded, salt `cp5_val_v1`; training editors only, no test image):
   - EPG and deletion on 200 edited validation images;
   - randomization on 30 of them;
   - 20 overlays (10 edited, 5 generated, 5 real);
   - the verdict, for both maps.
5. **P6 pass**, all 1,500 images:
   - one evidence bundle per image (`evidence.save_bundle`; maps: decoder, Grad-CAM++ edited class, Grad-CAM++ predicted class), into `runs/explain/p6_unified_ctx_seed42/`.
   - **Resume:** an image whose bundle exists is skipped, so a dropped session restarts cheaply.
6. **P6 faithfulness:**
   - EPG for both maps on the 1,200 edited images;
   - deletion / insertion on `P6_deletion` (300, best tile);
   - randomization on 50 edited P6 images;
   - results per part (DiffSeg30k held-out / SID-Set / BR-Gen), each against its random baseline.
7. **Outputs:**
   - `cp5_evidence_faithfulness_seed42.json` (verdict, numbers, primary map);
   - `p6_faithfulness_seed42.csv` (per image);
   - the overlay PNGs;
   - `compute_cp5.json`.
8. `release()`.

##### Estimate (at 2.2 CU/h)
- P6: about 1,500 images × about 8 tiles × (1 forward + 2 Grad-CAM++ passes ≈ 5 forward-equivalents), about 60k tile-passes at about 110 per second ≈ 10 min.
- Deletion: 300 × 84 single-tile forwards × 2 maps ≈ 6 min.
- Validation: about 5 min.
- Staging: Chameleon ≈ 3 min, BR-Gen extraction ≈ 9 min, P6 files ≈ 5 min.
- Set-up and models: ≈ 10 min.
- **Total:** about 1–1.2 h ≈ **2.5 CU** (pre-flight states 3 for margin). Balance about 31–32 → about 29 after.

##### Tests and checks
- **`tests/test_explain.py` additions:**
  - `cp5_verdict` on hand-made records (pass, the EPG ratio failing, the p-value failing, the SSIM failing → the decoder becomes primary);
  - `explain_image` on the tiny model (shapes; both class maps);
  - `predict_tiled` returns the gate.
- **New `tests/test_p6data.py`:** each loader on fake files:
  - the SID-Set mask > 127;
  - a BR-Gen hash mismatch stops the run;
  - Chameleon real has no mask;
  - DiffSeg uses `edit_mask`.
- **The notebook 14 dry run** on a fake world (tiny model; small P6; all cells, including resume when the cell runs twice); a CI step.
- ruff, pytest, the audit, the dry runs of 12, 12b, 13 and 14. Then the TESTING entry, push, PR, subscribe, check-in.
- **Not run here:** the real data and the real model on the L4.

#### Check-in 19 Nov, 10:17 UTC: PR #50 unchanged (open, clean, green on `9120a4c`)
- This is empty check-in 1 of 3. On leaving plan mode, re-arm one check-in about 4 h out (≈ 14:17 UTC). Tell no one.

#### Status (19 Nov, 09:35 UTC): PR #50 (notebook 12b record) fully green
- **Checks on `9120a4c`:** all 6 CI jobs and SonarCloud pass (0 new issues); Codex found nothing.
- **Waiting for Dhanush to merge.** Check-in `trig_01LvgL3FmVDD9tH1YgzXEUzY` is set for 10:16 UTC; cancel it on merge.
- **Then, waiting for Dhanush's go:**
  1. the CU-rate / T4-precision fix (CPU only, no CU);
  2. notebook 14 (CP5): about 2–2.5 CU on the L4, or free on a T4 after the fix.

#### 19 Nov, 09:23 UTC: PR #49 merged → next, PR S: record notebook 12b (docs only)
1. Cancel check-in `trig_01BVn7TT5pTxhUwpDRBCPvnh` (13:13 UTC), since the PR is merged.
2. Restart `claude/nice-curie-3tzxzr` from the latest `origin/main`.
3. **Docs:**
   - **`docs/TESTING.md`:** a "Notebook 12b run" entry with the numbers in the "Notebook 12b result" section below:
     - P6 / P6_mllm / P6_deletion counts and full SHA-256 from `p6_subsets_record.json`;
     - the BR-Gen files hash;
     - the Chameleon numbers;
     - 0 near-duplicates;
     - 0.182 h, 0.015 CU.
     - **State plainly:** the manifest has no unedited DiffSeg30k validation image (3,192 `unused_validation` rows, all with editors), so the 150 real images are GenImage 50, SID-Set validation real 50 (the approved top-up, recorded under the frozen key `diffseg_unedited`) and Chameleon 50.
   - **`docs/EXPERIMENT_LOG.md`:** a ledger row (CPU, 0.015 CU; balance unchanged at about 31–32), and P6 added to the run inventory.
   - **`docs/CHECKPOINTS.md`:** not needed; P6 is not a checkpoint.
4. **Checks and PR:**
   - run `repo_audit --history`;
   - commit, push, open PR S;
   - subscribe, and arm one check-in about 50 min out.
- **Not in this PR:** the CU-rate / T4 fix and notebook 14, which still wait for Dhanush's go.

#### Check-in 19 Nov, 00:05 UTC: PR #49 unchanged (open, clean, green on `0436d4d`; no new comments)
- **On leaving plan mode:** re-arm one check-in about 4 h out (≈ 04:05 UTC). This is empty check-in 1 of 3.
- **Still waiting for Dhanush:**
  - merge #49;
  - the go for the CU-rate / T4 fix;
  - the go for notebook 14 (CP5).

#### Notebook 12b result (18 Nov, 23:29 UTC; CPU; commit a843a74; 0.182 h, 0.015 CU at 0.08/h)
- **P6:** 1,500 images, SHA-256 `c12ba888637b…`.
  - Parts 400 / 400 / 400 / 150 / 150 (DiffSeg30k held-out / SID-Set tampered / BR-Gen / generated / real).
- **P6_mllm:** 500 images (134 / 133 / 133 / 50 / 50), `1aa9bb7e9096…`.
- **P6_deletion:** 300 images (100 / 100 / 100), `c42ed65cea11…`.
- **BR-Gen:** 400 images and masks extracted and decoded in 517 s; files hash `e58434f264fc…`.
- **Chameleon:** 26,033 unpacked; 12,363 real outside P4; 400 hashed in 116 s.
- **Near-duplicates of training skipped:** 0 in every real source.
- **Finding: DiffSeg30k has no unedited validation image in the manifest.**
  - The `diffseg_unedited` pool is empty, although there are 3,192 `unused_validation` rows; all of them carry editors.
  - So the 50 images labelled `diffseg_unedited` are all the SID-Set validation real top-up (`sidset_top_up: 50`).
  - The real mix is therefore **GenImage 50, SID-Set validation real 50, Chameleon 50**.
  - This is the approved fallback, but the record's label is misleading: state it plainly in the docs.
  - The SID-Set real images are `test_P3b` rows. They overlap the P3b evaluation set, which is allowed (different protocols).
- **Record in the next PR** (`TESTING.md`, the ledger row, the P6 hashes), with the real-source wording above. No code change is needed. The `real_sources` key name stays as frozen, and the docs explain it.

#### PR #49 (notebook 13 record): push the Codex doc fix (Dhanush: "Push it to #49 now", 18 Nov, 23:25 UTC)
- **State:** head `65026da`; all 6 CI jobs and SonarCloud green. The two Codex P2 doc findings are fixed locally in `0436d4d` on `local/pr-r`, on top of `65026da`:
  - the `TESTING.md` preamble now covers recorded Colab runs;
  - the `EXPERIMENT_LOG.md` run inventory now lists seeds 123 and 2026, and the stale "P2 is not scored" line is corrected.
- **Steps:**
  1. Run `repo_audit --history`.
  2. Push `0436d4d` to `claude/nice-curie-3tzxzr` (fast-forward).
  3. Resolve the two Codex threads (`4622180743`, `4622180749`), which are already answered.
  4. Update the PR body (head, the doc fix).
  5. Keep check-in `trig_01Pc4Xb59LwzbavAEDbvNkJW` (00:05 UTC).
- **Then:** Dhanush merges when CI is green, and runs notebook 12b (CPU). The CU-rate / T4 fix stays on hold until his go.

#### Notebook 13 result (18 Nov, 22:50 UTC; L4; commit 911e680)

| Seed | Best epoch | Selection | Macro AUC | Pooled edited IoU (crops) | Mask F1 | Real crops, any mark | Real crops, area (A2 ≤ 0.01) | Verdict |
|---|---|---|---|---|---|---|---|---|
| 42 (17 Nov) | 15 | 0.87808 | 0.997864 | 0.668879 | 0.758295 | 0.10532 | 0.010302 | A2 FAIL (recorded) |
| 123 | 18 (20 epochs) | 0.87056 | 0.997629 | 0.650245 | 0.743497 | 0.102074 | **0.008986** | **PASS** |
| 2026 | 12 (early stop at 17) | 0.87596 | 0.997456 | 0.666702 | 0.754473 | 0.102435 | **0.010192** | **FAIL, A2 only** |

- **Mean ± sd over 3 seeds:**
  - selection 0.8749 ± 0.0039;
  - IoU 0.6619 ± 0.0101;
  - macro AUC 0.99765 ± 0.00020.
- **Other notes:**
  - SID-Set generated crops with any mark: seed 2026 0.087 vs seed 42 0.064.
  - R1 gap 0.033 / 0.036; R2 binary mIoU 0.639 / 0.654.
- **A2:** two of three seeds miss the bar by 0.0002–0.0003. That is a property of the configuration, not of one seed.
- **Compute:**
  - session wall 5.768 h; the notebook's 1.7 CU/h rate gives 9.805 CU;
  - per-run training: 3.462 + 2.942 CU at 1.7/h;
  - at the ~2.2 CU/h rate inferred from Dhanush's balance this is about 12.7 CU;
  - **the real figure needs Dhanush's balance now.**

##### Decisions asked of Dhanush
1. **A2 on seed 2026 (0.010192):** recommended the same treatment as seed 42 on 17 Nov, recorded as FAIL by 0.0002 with the bar unchanged, and all three seeds kept. Report A2 per seed in the paper's training-health appendix.
2. **The Colab balance now**, for the ledger and the real rate.

##### Dhanush's answers (18 Nov)
- **A2 on seed 2026:** recorded as FAIL by 0.0002, bar unchanged; the seed is kept, as with seed 42.
- **Balance:** about 31–32 CU now.
  - Notebook 13 cost about 12.5–13 CU, from about 44.3.
  - That is about 2.2 CU/h over 5.77 h wall, which confirms the real rate.
  - The notebook recorded 9.805 CU at 1.7/h.

##### Then (CPU only, one PR, after #48 merges)
- `docs/TESTING.md` and the `EXPERIMENT_LOG.md` ledger: the notebook 13 run with the numbers above and the CU from the balances.
- `docs/CHECKPOINTS.md`: the CP3 health of the extra seeds, under the final configuration.
- The compute-rate and T4-precision fix waits for Dhanush's go ("let's wait", 18 Nov).

#### Compute recalibration (18 Nov, 20:25 UTC): the real L4 rate is about 2.2 CU/h, not 1.7

##### Context
- Dhanush's Colab balance fell about 7 CU during the notebook 13 session up to the end of seed 123: from about 44.3 to about 37 (his figure).
- That covers about 17:05–20:15 UTC: set-up and staging, then 181 min of training. The real rate is about **2.2 CU/h** for the whole session.
- Our compute records used `CU_PER_HOUR = 1.7` and counted training time only. They reported 3.46 CU for seed 123, about half the real cost.
- **Dhanush's decision (18 Nov):** let seed 2026 finish (about 7 CU more). The balance after the session is about **30 CU**.

##### Fix (next small PR, CPU only)
1. **Notebooks:** in every GPU notebook generator (06, 08, 09, 11, 13; later 14, 15), set `CU_PER_HOUR = 2.2` for L4. `session.preflight` prints the estimate as wall time × 2.2, plus about 15 min of set-up.
2. **Measured CU from the balance:** a new optional setting, `CU_BALANCE_START`: Dhanush types Colab's balance before Run all.
   - `session.finish(..., balance_start=..., balance_end=None)` records both balances. When the end balance is given in a later run of the cell, it records the difference as `measured_cu`.
   - The ledger uses `measured_cu` whenever it exists.
   - Tests cover the new fields.
3. **Ledger (`EXPERIMENT_LOG.md`):**
   - The notebook 13 rows are entered with Dhanush's balances (seed 123 ≈ 7 CU; seed 2026 from the next balance).
   - Earlier rows that used 1.7 get a note: "rate later found to be ~2.2 CU/h; CU here are under-stated by ~25–30%". No past numbers are rewritten.
4. **TESTING.md:** an entry for the fix.

##### Re-estimated budget at 2.2 CU/h (estimates; about 30 CU after notebook 13)
| Item | Old estimate | New estimate |
|---|---|---|
| Notebook 12b (CPU) | 0.05 | 0.05 |
| Evaluation, 3 seeds: P1 subset + P2 + P3 BR-Gen | 9–10 | 11–13 |
| P3b + P4 (seed 42) | 1.5–2 | 2–2.5 |
| P5 robustness (seed 42) | 2.5–3 | 3–4 |
| CP5 / P6 (notebook 14) | 1.5–2 | 2–2.5 |
| CP6 reports (Qwen 4-bit + Qwen2-VL baseline) | 3–4 | 4–5 |
| CP8 Claims-Edit | 2–3 | 2.5–4 |
| CP9, 2 ablations, short schedule | 4–5 | 5–6.5 |
| **Total** | **24–29** | **30–38** |

- **Gap:** about 0–8 CU over the balance, with no contingency. The detection seeds (about 9 CU now) are dropped.
- **Cuts to propose to Dhanush (his decision, after notebook 13):**
  - CP9: one ablation (trace-only or semantic-only) instead of two, saving about 2.5–3 CU;
  - P5: 2 severity levels instead of 3, saving about 1–1.3;
  - Qwen2-VL baseline on 300 images instead of 500, saving about 0.5–1;
  - P1 on 3 seeds for the unified-model row only if CU remain.

##### After notebook 13 ends (check-in at 23:40 UTC)
- Read the health files and `compute_unified_seeds.json`.
- Ask Dhanush for the Colab balance, and report CU used and left from the balances.
- Then open the fix PR above, together with the notebook 13 run record.

#### Status (18 Nov, 20:18 UTC): notebook 13, seed 123 done; seed 2026 training
- **Seed 123 (`summary.json`, `compute.json`):**
  - 20 epochs, 15,000 steps;
  - best validation selection score **0.87056 at epoch 18**;
  - not stopped early; plateau gain 0.0026;
  - 2.0364 GPU h, **3.462 CU**, 181.1 min.
- **Seed 42 for reference:** best 0.87808 at epoch 15; 178.2 min; 3.421 CU of training. Seed 123 is 0.0075 lower.
- **Seed 2026:** folder created 20:13, `steps.csv` started 20:14. Expected finish about 23:20 UTC (estimate), then the CP3 checks, the comparison with seed 42 and the compute record.
- **The health files are not written yet:**
  - `training_health_unified_ctx_seed{123,2026}.json` and `compute_unified_seeds.json` come from the cells after training, once seed 2026 ends.
  - Report CP3 health and CU then.
- **CU (measured so far):** 3.462 for seed 123 training. The session total and the balance come from `compute_unified_seeds.json`.
- **Check-in:** `trig_01Pc4Xb59LwzbavAEDbvNkJW` (22:00 UTC) fires before seed 2026 ends. On leaving plan mode, move it to about 23:40 UTC, or leave it and re-arm then.

#### Status (18 Nov, 18:00 UTC check-in): PR #48 ready to merge; notebook 13 training seed 123

##### PR #48 (PR Q), head `0942e62`
- **Checks:** all 6 CI jobs and SonarCloud green (0 new issues); `mergeable_state: clean`.
- **Review threads:** all 3 Codex threads answered and resolved. The SonarCloud fixes are in `511579f`, the Codex fixes in `0942e62`.
- **Waiting for:** Dhanush to merge. Nothing for me to fix.

##### Notebook 13 (Drive, read-only)
- **`eviground_ctx_unified_seed123/compute.json`:** epoch 5 of 20, step 3,750; 0.5085 GPU h; 0.864 CU at 1.7/h.
- **`metrics.csv`, validation, epoch 4 (best so far):**
  - selection 0.8509;
  - macro AUC 0.9939;
  - pooled edited IoU 0.6169;
  - mask F1 0.7079;
  - real any-mark 0.139, area 0.0169;
  - gate mean 0.695.
  - Healthy, still rising, no NaN.
- **Rate:** about 0.102 GPU h per epoch, so about 2.03 h and 3.46 CU per seed (seed 42 trained in 3.42 CU). The two seeds plus staging stay within the 7.5 CU estimate.
- **Expected finish (estimate):** seed 123 around 19:30 UTC; seed 2026 around 21:35 UTC. Early stopping would make it sooner.
- **CU left (estimate):** about 44.3 − 7.5 ≈ 36.8 after the session. The measured value comes from `compute_unified_seeds.json`.

##### On leaving plan mode
1. Re-arm one check-in about 4 h out (≈ 22:00 UTC), for both PR #48 and notebook 13's end.
2. When notebook 13 ends, read from Drive:
   - `training_health_unified_ctx_seed{123,2026}.json`;
   - `compute_unified_seeds.json`.
   Then report CP3 health per seed, the comparison with seed 42, and CU used and left. Record them in the next PR (`TESTING.md`, the `EXPERIMENT_LOG.md` ledger).
3. **After #48 merges:**
   - cancel the check-in if nothing else is pending;
   - Dhanush runs notebook 12b (CPU, about 0.05 CU);
   - I read `p6_subsets_record.json`.
4. **Then:** the notebook 14 plan (CP5 on GPU, about 1.5–2 CU), with the estimate first and Dhanush's go-ahead before it runs.

#### PR Q: CP5 explanation code on CPU (approved by Dhanush, 18 Nov)

##### Context
- **CP5 (spec §9.1):**
  - 20 evidence overlays;
  - the randomization sanity test (trained vs randomized-weight maps SSIM < 0.5);
  - EPG clearly above the mask's area fraction on edited images;
  - deletion AUC below random-order deletion;
  - if it fails, the mask-decoder output becomes the evidence map, with Grad-CAM++ secondary.
- **M5 (§8)** defines the evidence record. `src/eviground/explain/` is empty.
- **This PR:** code and tests only, on CPU with the tiny model, plus notebook 12b (CPU) to freeze the P6 subsets.
- **Later:** the GPU notebook 14, with its own pre-flight estimate (about 1.5–2 CU) and Dhanush's go-ahead.
- **CP5's go/no-go stays on validation images.**
- **The model gives** (`models/eviground.py`): `forward` returns `logits`, `mask_logits`, `alpha` (attention weights over 256 tokens), `gate` (B, 1) and `z` (B, 256, d, the fused tokens). `predict_tiled` stitches tile masks with `tiling.stitch`.
- **Dependency:** `scipy` is added (Colab has it; installed in the sandbox and CI) for `scipy.ndimage.label`.

##### New modules (`src/eviground/explain/`)
- **`gradcam.py`:**
  - `gradcam_pp(model, images, cls)`: Grad-CAM++ on the fused token grid Z (the gradient of `out["z"]` for the class logit; a = g² / (2g² + Σ A·g³), w = Σ relu(g)·a).
    - It returns the **raw relu map** (not normalized), upsampled to the tile.
  - `tiled_map(model, image, cls)`: raw tile maps stitched like the mask, then **normalized once per image by the image max**. No per-tile normalization.
  - `decoder_map(...)`: sigmoid(mask_logits), the CP5 fallback.
  - `alpha_map(...)`: α on 16×16, for ablation 4.
- **`regions.py`:**
  - `components(binary, min_frac=0.005)`: `scipy.ndimage.label` (4-connectivity); components under 0.5% of the image are dropped.
  - `region_stats(image, mask_prob, attr, comp)`: bbox [x, y, w, h], area %, mean mask confidence, attribution mass inside, freq anomaly, noise anomaly.
    - **Freq anomaly:** high-frequency 8×8 block-DCT energy inside vs the rest.
    - **Noise anomaly:** variance of the residual (image minus its 3×3 mean) inside vs the background.
  - `top_attribution_regions(attr, k=3, top=0.10)`: the A1–A3 regions of a fully generated verdict.
  - `rle_encode` / `rle_decode`: each region's pixel mask, keyed by region ID.
- **`evidence.py`:**
  - `evidence_record(probs, gate, mask_prob, attr, image)` → the §8 M5 JSON, the LLM input, which is unchanged:
    - `prediction`;
    - `global`: G1 branch reliance (semantic = g, trace = 1 − g), G2 image freq anomaly, G3 image noise anomaly;
    - `regions`: E1… from mask ≥ 0.5 when the verdict is edited, A1–A3 when it is fully generated, none when it is real;
    - an ID uniqueness check.
  - `save_bundle(dir, uid, record, region_rles, maps, probs, gate)` / `load_bundle(...)`: the evidence JSON, a side file of region RLEs keyed by region ID, float16 maps at 1/4 resolution (npz), the probabilities and the gate. CP6 reads only these files and never loads the detector.
- **`faithfulness.py`:**
  - `epg(attr, gt)` and `area_fraction(gt)`;
  - `remove_region(image, region_mask, baseline="blur")`: **one shared function** for deletion and for CC;
  - `deletion_insertion(score_fn, image, attr, steps=20)`: RISE protocol, AUC of the edited-class probability, using `remove_region` per step;
  - `random_order_auc(...)`, with a seed;
  - `best_tile(mask_gt, boxes)`: the single tile with the largest edited share, on which deletion/insertion runs;
  - `ssim(a, b)`: Gaussian-window SSIM in torch;
  - `randomization_check(model, image, cls, layers)`: cascading randomization (heads → fusion → decoder → trace → LoRA) on a deep copy, giving SSIM per step.
- **Where each measure runs (notebook 14, later):** EPG on all P6 images; deletion/insertion on the frozen 300-image subset (best tile); randomization on 50 images.

##### P6 subsets (`eval/subsets.py` + notebook 12b, CPU)
- **P6: 1,500 images, the spec's mix**, frozen by SHA-256:
  - **400 DiffSeg30k held-out** (Glide/Kolors as editor), outside the CP4 dev split (they may overlap the P1/P2 test subsets);
  - **400 SID-Set validation tampered** (masks binarized at > 127; the class was never trained on);
  - **400 BR-Gen** from the frozen subset, methods other than SDXL;
  - **150 real, about 50 from each of:**
    - GenImage P1 real (outside the dev split and the P1 subset);
    - DiffSeg30k validation unedited (topped up from SID-Set validation real if short);
    - Chameleon real (outside P4).
    - Each is checked against training by exact hash and pHash ≤ 6.
  - **150 fully generated** from P1 outside the dev split, spread evenly over the 8 generators.
- **Nested:**
  - **P6_mllm:** 500, stratified by part;
  - **P6_deletion:** 300, edited only, drawn from all three edited parts (DiffSeg30k held-out, SID-Set tampered, BR-Gen).
- **Notebook 12b `12b_p6_subsets.ipynb` (CPU, about 0.05 CU):**
  - Reads the manifest, the dev split, `eval_subsets.json` and `brgen_subset.json`.
  - Computes hashes and pHashes for images outside the manifest, reusing CP1's functions:
    - Chameleon, unpacked again locally;
    - the **400 BR-Gen** files, extracted with 7z.
  - Checks how CP1 recorded DiffSeg30k's unedited validation images.
  - Adds the keys P6, P6_mllm and P6_deletion to `eval_subsets.json`. Existing keys are left untouched, and the file is reused only if intact, as in notebook 12.

##### Tests
- **`tests/test_explain.py`, hand-made maps:**
  - components and the 0.5% filter;
  - bbox and area;
  - an RLE round trip;
  - EPG = 1 for an attribution inside the mask, and the area fraction for a uniform one;
  - deletion AUC lower for a perfect ranking than for a random order;
  - `remove_region` changes only the region;
  - SSIM(a, a) = 1 and SSIM(a, noise) < 0.5;
  - **a blank tile next to an edited tile stays near 0 after stitching and per-image normalization.**
- **`tests/test_explain.py`, tiny model:**
  - Grad-CAM++ shape and non-negativity;
  - the tiled map covers the image;
  - the randomization check changes the map (SSIM < 1).
- **`tests/test_explain.py`, evidence:**
  - the schema and IDs;
  - real → no regions; generated → ≤ 3 A regions; edited → E regions above 0.5%;
  - `json.dumps` works;
  - a bundle save/load round trip.
- **`tests/test_eval_subsets.py`:** the P6 composition and counts per part; the real-source split and top-up; the nested subsets inside P6; the deletion subset edited-only; deterministic hashes.
- **The notebook 12b dry run** on the fake world.

##### Checks
- ruff, pytest (452 + new), the repo audit, the dry runs.
- Push, open a PR, subscribe, arm a check-in.
- Report what ran in the sandbox and what could not.
- **Then:** plan notebook 14 (CP5 on GPU), with its estimate first.

#### Status: PR #47 merged; notebook 13 has not run yet (no seed-123/2026 files on Drive)
- **Waiting for Dhanush:**
  - the go-ahead and the L4 run of notebook 13 (≈ 7.5 CU estimated, ≈ 44.3 CU left);
  - the two spec cards.
- **Next for me (CPU, no GPU cost):** CP5 code: Grad-CAM++ on the fused tokens, region extraction, the evidence JSON, EPG, deletion/insertion, the randomization check. Tests use the tiny model. Detailed plan once Dhanush confirms.

#### Status (18 Nov, 16:38 UTC): PR #47 (PR P, notebook 13) green on `d0fcd9a`
- **Checks:** all 6 CI jobs (including the notebook 13 dry run) and SonarCloud passed (0 new issues, after the S1192/S3776/S117 fixes). Codex found nothing.
- **A Colab save of notebook 12 on the branch (`bbefed3`):** merged; the generated notebook was kept.
- **Waiting for Dhanush:**
  1. merge #47;
  2. the go-ahead for the L4 session (≈ 7.5 CU estimated, ≈ 44.3 left);
  3. the two spec cards.
- Check-in `trig_01GsZrxc9T2KtA2ZLZzaU85p` is set for 17:13; cancel it on merge.
- **Next on CPU while the seeds train (Dhanush's item 5):** CP5 code (Grad-CAM++, regions, evidence JSON, EPG, deletion/insertion, randomization). Plan it next.

#### Notebook 12 result (18 Nov, about 14:40 UTC; CPU, 0.0977 h, 0.008 CU) and the next PR
- **Chameleon.zip:**
  - 2,683,359,341 bytes; 26,033 members, all images;
  - real 14,863, generated 11,170;
  - unpacked, 0 unreadable, 0 unlabelled;
  - copy 60.6 s, unpack 47.6 s, open 135.6 s.
- **P4:** 2,500 + 2,500 (balanced), SHA-256 `50167dd2d6df9dc46ade467822f27449c9dcef46bd316810bffb7fe67b5a2cb3`.
- **P1:** 20,000 images, 1,250 per generator and label (16 strata; e.g. ADM 4,800 per label available), SHA-256 `881098bb04db866dc879478551f86c7bc57fcd643cad2bfb06d54c55b93d6dad`.
- **CU left:** about 44.3.

##### PR P: notebook 13, the unified seeds 123 and 2026 in one L4 session (built and tested; it runs only after Dhanush's go-ahead)
- **Generator `make_nb13.py`,** from `make_nb11.py`:
  - final configuration: `data.context_crop_share = 0.3333`, `experiment = eviground_ctx`;
  - `SEEDS = [123, 2026]`, trained back to back in one session.
- **Cells:**
  1. setup;
  2. settings (seeds, overrides);
  3. pre-flight:
     - est ≈ 7.5 CU (the ctx run measured 3.421 CU of training and 5.2 CU of session at 1.7/h, and the shards are staged once);
     - it checks that CP3's A1 record and the ctx seed-42 run exist;
  4. shards, staged once;
  5. per seed: train into `runs/eviground_ctx_unified_seed{seed}/`.
     - **Resume:** a seed already finished (its `summary.json` says stopped, or the full epochs ran) is skipped; a partial one resumes. The trainer's resume check covers the seed and context share.
     - Then the CP3 checks and the comparison with seed 42 (`fixcompare.compare_runs`). They write `cp4_fix_training_health_unified_seed{seed}.json`.
  6. curves per seed;
  7. one session record (`compute_session.json` per seed folder, plus a session total), then `release()`.
- **The A1 record:** CP3's record is reused, as in notebook 11. A1 tests the pipeline, not the seed; say so in the record.
- **Docs in the same PR:**
  - `TESTING.md` and `EXPERIMENT_LOG.md`: the notebook 12 run, with the hashes, counts and CU above;
  - `TESTING.md`: the PR P entry.
- **Checks:** ruff, pytest, the audit; the notebook 13 dry run (fake world, both seeds, tiny model, 1 epoch each); CI step.
- **Then:** ask Dhanush for the go-ahead on the L4 session (≈ 7.5 CU, estimated). The detection seeds run only if ≥ 10 CU remain afterwards.

#### Status (18 Nov, 14:17 UTC): PR #46 (PR O) green on `5670259`
- **Checks:** all 6 CI jobs (including the notebook 12 step) and SonarCloud passed (0 new issues).
- **Codex P2s, both fixed and resolved:**
  - the reuse check recomputes the hash (`intact`);
  - a missing P1 stratum and the generator count are refused.
- **Waiting for Dhanush to merge.** Check-in `trig_01G4Dw1dKY7W2vp82hJbZiP9` is set for 14:45; cancel it on merge.
- **Then:** Dhanush runs notebook 12 on a CPU runtime, and I report the counts and hashes.

#### Status (18 Nov, 13:40 UTC): PR #45 (the CP4 record) merged; PR O ready to push
- **PR O:** local `1e96c5a` on `local/pr-o`, not yet rebased or pushed (the worker restarted before that step). It holds:
  - notebook 12, the Chameleon zip check, full local unpack and frozen P4/P1 subsets;
  - `data/chameleon.py`, `eval/subsets.py`, 5 tests, a CI step.
- **On leaving plan mode:**
  1. Fetch main and rebase `local/pr-o` onto it.
  2. Run ruff, pytest (450), the audit and the notebook 12 dry run.
  3. Push, open the PR, subscribe, arm a check-in. Mark task #51 in progress.
- **Dhanush, after it merges:** run notebook 12 on a CPU runtime (≈ 0.1 CU, estimated). I report:
  - the zip check;
  - the counts per class (available and frozen);
  - both subset hashes;
  - the CU.
- **Still open:** spec cards `sg_5eazhjzxwa` and `sg_ibhksbg1ll`.

#### Status (18 Nov, 13:25 UTC)
- **CP4 closed:** FAIL on G1 and G2 (G2 0.5101, 0.72 CU); RF PASS. CP4 used 15.84 CU in all; about 44.3 CU are left.
- **PR #44 (PR N), head `0538d7d`: all green.**
  - All 6 CI jobs and SonarCloud passed (0 new issues).
  - The Codex P2 (CP1 inputs in the 09 pre-flight) is fixed and resolved.
  - Waiting for Dhanush to merge. The check-in is set for 14:01.
- **The CP4 record (PR M), local `903c5fd` on `local/pr-m`:** rebased on PR N. I push it and open the PR after #44 merges.
- **Spec cards waiting for Dhanush:**
  - `sg_5eazhjzxwa`: §13, the CP4 outcome;
  - `sg_ibhksbg1ll`: §10, the evaluation subsets. Needed before freezing the subsets.

#### Compute-limited plan to the end of the paper (Dhanush, 18 Nov 2026; 45 CU left)

##### Context
- **Budget:** compute is now the binding constraint; 45 CU are left.
- **Dhanush's priorities, in order:**
  1. close CP4 today;
  2. make every GPU session lean and accounted for;
  3. shrink the evaluation to frozen subsets;
  4. train the extra seeds of the unified model first;
  5. build CP5/CP6 on CPU while GPUs train;
  6. propose CP8/CP9 with costs before running anything.
- **Reporting:** after every run, I report the CU used and left, read from the run's own result file or `compute.json`. I say what ran in the sandbox and what could not.

##### Budget sketch (estimates; I state measured CU after each run)
| Step | GPU work | CU (estimate) | Basis |
|---|---|---|---|
| G2, P2-only (notebook 09) | 486 images | 0.3 | P2 pass took 100 s on 18 Nov |
| Unified seeds 123 + 2026, one session | 2 × 20 epochs | 7.5 | ctx run: 3.42 CU training at 1.7/h, plus staging |
| Evaluation, 3 seeds: P1 subset (20,000) + P2 full (2,434) + P3 BR-Gen (6,000) | tiled | 9–10 | 09 on 20,000 P1 images: 2.73 CU with probes; probes trained once |
| P3b SID-Set val + P4 Chameleon 5,000 (seed 42) | tiled | 1.5–2 | — |
| P5 robustness, seed 42 (9,000 images × severity levels) | tiled | 2.5–3 | — |
| CP5 + P6 (1,500 images): Grad-CAM++, deletion/insertion, randomization | many forwards | 1.5–2 | — |
| CP6 / P6 reports: Qwen2.5-7B 4-bit + Qwen2-VL baseline, batched | generation | 3–4 | — |
| CP8 Claims-Edit (~150 pairs: inpainting + scoring) | — | 2–3 | spec: 2–3 |
| CP9: 2 ablations, 1 seed, shortened schedule, + eval | 2 short retrains | 4–5 | — |
| **Subtotal** | | **≈ 32–37** | |
| Detection seeds 123 + 2026, only if ≥ 10 CU remain afterwards | 2 × 15 epochs | ≈ 5 | CP3: 3.00 CU each, session |
| Contingency | | 3–5 | |

##### Step 1: close CP4 today (G2 on `eviground_ctx`, then the record)
- **Now:** Dhanush runs notebook 09 with `RUN_EXPERIMENT = 'eviground_ctx'`, `P1_ENABLED = False`, `P2_ENABLED = True`. The guard already stopped one wrong attempt.
- **I read** `cp4_generalization_gate_seed42_ctx.json` and report G2 with exact numbers:
  - all images;
  - the real-base subset;
  - held-out pixels;
  - the probe;
  - CU.
- **PR M, the CP4 record:**
  - **`docs/CHECKPOINTS.md`, CP4 entry:**
    - G1 FAIL: detection 0.7846 / 0.7771 vs probe 0.8136 / 0.8015. Claim narrowed: above the 0.721 bar, below the probe on accuracy, above it on AP (0.948 vs 0.919).
    - RF PASS.
    - G2 as measured on the fixed model.
    - The one fix (context crops), with its validation effects and costs.
    - The mistaken CP3 P2 run, labelled.
    - No further fixes. Every run's CU.
  - **`EXPERIMENT_LOG.md`:** the G2 row.
- **Spec card, §13 "Added 18 Nov 2026, CP4 outcome"** (a suggestion in the Claude Docs spec, body node `9bf55a78-0eb1`). The final configuration is the context-crop unified model. It records G1/RF/G2 and the narrowed claims, and says that P2 was scored once on CP3 by mistake.

##### Step 2: lean GPU sessions (PR N, CPU-tested)
- **New `src/eviground/utils/session.py`:**
  - `preflight(expected: dict, est_cu: float, cu_left: float | None)` prints the run's model/experiment, result file, the estimated CU and the CU left after it. It asserts each expected path exists (checkpoint, input files) and that the experiment matches. It refuses when `est_cu` exceeds `cu_left`, if given.
  - `finish(run_folder, t0, cu_per_hour, extra)` writes `compute.json` (wall hours, CU, git commit, GPU) for the session.
  - `release()` calls `google.colab.runtime.unassign()`. It is a no-op outside Colab and in the dry run, and the dry run asserts that it was reached.
- **Notebooks 06, 08, 09 and 11 (via their generators), and every new GPU notebook:**
  - a pre-flight cell before any staging;
  - a final cell that calls `finish` then `release`, after the outputs are saved.
- **CU ledger:** I update `EXPERIMENT_LOG.md` from `compute.json` after each run, in the next PR.
- **Tests** for `preflight` (refusal, the printout) and for `finish` (the `compute.json` fields).

##### Dhanush's answers (18 Nov)
- **P1 test subset:** 1,250 real + 1,250 generated per generator, 20,000 in all.
- **On all 3 seeds:** P1 (the detection model, plus the unified model's row), P2 and P3.
- **Seed 42 only:** P3b, P4, P5.
- **Probes:** trained once.

##### Step 3: frozen evaluation subsets (spec card first; Dhanush pre-approves; then PR O)
- **P1 test subset:** seeded (42, salt `p1_test_v1`), 1,250 real + 1,250 generated per generator, from the 80% that is not in the dev split: 20,000 images. It is used for all 3 seeds (both models) and the probes.
- **P4:** a seeded 5,000-image Chameleon subset (salt `chameleon_v1`), stratified real/fake by Chameleon's own proportions.
- **P5:** seed 42 only, on the spec's fixed subset.
- **CLIP probes:** trained once (seed 42) and reused for every seed.
- **Freezing:** each subset by the SHA-256 of its sorted uid list, in `runs/checkpoints/eval_subsets.json`, before any scoring.
- **Notebook 12 (CPU):** builds and freezes the subsets from the manifest and the Chameleon listing (no image read, apart from counting).
- **Code:** `eval/devsplit` style `build_subset` (reuses `devsplit.build_dev_split`'s duplicate-group logic), with tests.

##### Step 4: seeds 123 and 2026 of the unified model (PR P, notebook 13, L4, one session)
- **What it trains:** the final configuration (`data.context_crop_share = 0.3333`, `experiment = eviground_ctx`), seeds 123 then 2026, back to back in one session.
- **Session:** pre-flight, shared staging, the CP3 checks per seed, `compute.json` per seed and per session, `release()` at the end.
- **Resume:** if the session drops, it resumes per seed (the trainer resume already checks seed and context share).
- **Detection seeds:** they run later, only if ≥ 10 CU remain after the unified seeds.

##### Step 5: CP5 and CP6 in the sandbox while seeds train (PRs Q, R)
- **CP5, `explain/`:**
  - `gradcam.py`: Grad-CAM++ on the 16×16 fused tokens, with the mask-decoder map as fallback.
  - `regions.py`: threshold 0.5, components of at least 0.5%, box, area, mask confidence, attribution mass, DCT high-frequency and residual-variance anomalies.
  - `evidence.py`: the §8 M5 JSON, with ids E/G/A.
  - `faithfulness.py`: EPG, deletion/insertion AUC (RISE), and a layer-wise randomization check with SSIM.
  - Tested on the tiny model and hand-made maps.
  - Notebook 14 (L4): CP5 on 20 overlays plus P6 faithfulness on 1,500 images.
- **CP6:**
  - `llm.py`: an interface with `MockLLM` (deterministic, with injectable faults) and a Qwen2.5-7B-Instruct 4-bit backend with batched generation.
  - `verifier.py`: rules (a)–(c), at most 2 retries, then a template fallback; logs GR, HR-E and HR-GT.
  - The ungrounded Qwen2-VL-7B baseline in the same schema.
  - A test that the LLM input holds no pixels or paths.
  - Notebook 15 (L4): reports for P6, batched.
- **Sandbox limits, said up front:** real CLIP and Qwen weights are not loaded in the sandbox, which has no GPU; MockLLM and the tiny models cover the logic.

##### Step 6: proposals only (no runs)
- **CP8 Claims-Edit (~150 images):**
  - the inpainting model (Kolors, else BrushNet/PowerPaint);
  - sources;
  - masks;
  - an estimate of ≈ 2–3 CU.
- **CP9:** 2 ablations (proposed: semantic-only and trace-only), 1 seed, a shortened schedule (e.g. 10 epochs), labelled as shortened, with a matched shortened full model, or the seed-42 full model with the difference stated. Estimate ≈ 4–5 CU.

#### Notebook 09 result (17 Nov, 17:38 UTC; `cp4_generalization_gate_seed42.json`; commit 616bec5; 2.73 CU measured, wall 1.405 h)
- **Verdict: FAIL on G1.** RF passed; G2 was not run (P2 held).
- **G1, mean accuracy over 8 generators, P1 dev (20,000 images):**

| | detection model | detection probe | unified model | unified probe |
|---|---|---|---|---|
| raw | 0.7846 | 0.8136 | 0.8810 | 0.8953 |
| harmonized | 0.7771 | 0.8015 | 0.8642 | 0.8777 |
| mean AP, raw | **0.9479** | 0.9194 | 0.9692 | 0.9563 |

  - The detection model clears 0.721 but falls below its probe, by −0.029 raw and −0.024 harmonized. So G1 fails.
- **RF passed:** only sd15 (0.9969) and wukong (0.9813) reach 0.98; adm 0.559, glide 0.622, vqdm 0.676, biggan 0.709, midjourney 0.734.
- **Why the detection model misses: the threshold, not the ranking.**
  - Real accuracy is 0.994–0.998 everywhere.
  - Generated recall on raw files is low: adm 0.12, glide 0.25, vqdm 0.35, biggan 0.42, midjourney 0.47.
  - Yet its mean AP (0.948) beats the probe's (0.919). It ranks images well but is under-confident at 0.5 on unseen generators.
  - Harmonized ≈ raw (−0.008), so compression does not explain it. Stronger JPEG/resize augmentation (the spec's G1 fix) does not target this.
- **The unified model, on the same P1 test:** 0.881 / 0.864. That is above the detection probe and the published NPR (0.886) / FatFormer (0.889) context, roughly; it is reported only.
- **False "edited" on P1 real images (unified):** 3.85% overall. By tile count: 1 tile 0.7%; 2–4: 3.0%; 5–9: 9.1%; 10–16: 15.6%; 17+: 21.6% (268 images, up to 204 tiles).
- **Probes:**
  - class token L2 0.001; validation AUC 0.9965 (detection) and 0.9784 (unified);
  - patch probe validation mask F1 0.247.
- **Cost:** 2.73 CU measured (estimate was 4–5). Staging took 19.1 min.

##### Dhanush's decision (17 Nov): gate G2 once on the FIXED unified model
- The fix is adopted. Its costs go into the CP4 record with exact numbers:
  - A2 failed by 0.0003;
  - misses +3.7 points;
  - real images called edited +1.6 points;
  - crop IoU −0.008.

##### PR #43 merged (18 Nov, 12:03 UTC); the gate run is next
- No `_ctx` gate file is on Drive yet. Dhanush asked for notebook 09.
- **On leaving plan mode:** cancel check-in `trig_013Qi9bK399YQW4FgUFsSRrQ`; mark task #48 completed.
- **Give Dhanush the link and the three settings:**
  - `RUN_EXPERIMENT = 'eviground_ctx'`
  - `P1_ENABLED = False`
  - `P2_ENABLED = True`
- **Then:** read `cp4_generalization_gate_seed42_ctx.json` and report G2 on the fixed model.
- **After that:** the CP4 record PR (`docs/CHECKPOINTS.md`), with Dhanush's PASS / narrowed-claims decision.

##### PR #43 (PR L) status (18 Nov, 11:12 UTC)
- **Head `eccc5ad`, all green:**
  - all 6 CI jobs and SonarCloud passed (0 new issues);
  - the Codex P2 (the guard needed exactly `eviground_ctx`) is fixed, answered and resolved.
- **Waiting for Dhanush to merge.** Check-in `trig_01HAgn78NPQeaLSBqJC3i4cN` fired at 11:43 and found nothing changed: still open, clean, green.
  - On leaving plan mode, re-arm one check-in about 4 h out.
- **Then:** Dhanush runs notebook 09 with `RUN_EXPERIMENT = 'eviground_ctx'`, `P1_ENABLED = False`, `P2_ENABLED = True`.

##### Dhanush's decision (18 Nov): a P2-only run on the fixed model → PR L
- **Notebook 09 changes** (via `make_nb0809.py`, cell 2 settings):
  - `P1_ENABLED = True` (default). With `False`:
    - cell 4 skips the P1 staging;
    - cell 5 loads only the unified model and its probe (needed for the patch probe on P2);
    - cell 6 reads the P1 table, `probes` and `false_edited_unified_p1_real` from the saved CP3 gate file `cp4_generalization_gate_seed42.json`;
    - cell 8 records `p1_source` (file name, its `utc`, its `session.git_commit`) and `p1_rerun: False`.
  - **Guard against a repeat of the mistake** (not in the dry run): if `P2_ENABLED` and `RUN_EXPERIMENT is None`, stop with a message. P2 on the CP3 model was already run once by mistake (18 Nov), and G2 is gated on the fix.
  - **Header line:** print which unified checkpoint is used and the result-file name before anything runs.
- **`eval/cp4.py`:** `p1_from_report(report)` returns `(table, probes, false_edited)`. It checks that the detection and detection-probe rows exist for both raw and harmonized; otherwise it raises.
  - `evaluate` is unchanged: G1/RF are recomputed from the reused table, so they match.
- **Tests:**
  - `p1_from_report` on a hand-made report: it round-trips, and `evaluate` on it gives the same G1/RF as the saved checks; a missing harmonized row raises;
  - the guard logic, as a small pure function `cp4.check_run_settings(p2_enabled, run_experiment, dry)`.
- **Docs:**
  - `TESTING.md`: the mistaken run, with exact numbers (above): G2 0.4904 on CP3, real base 0.7518, held-out pixels 0.4162, probe 0.1392, 4.33 CU. Also that it overwrote the 17 Nov file with identical G1 values.
  - `EXPERIMENT_LOG.md`: a ledger row.
- **Checks:**
  - ruff, pytest, the audit;
  - the dry runs of 08 and 09 (P1 on);
  - a one-off sandbox dry run of 09 with `P1_ENABLED = False` and `RUN_EXPERIMENT = 'eviground_ctx'`, logged in TESTING (it needs a dry `_ctx` run directory; reuse the dry unified model copied under that name).
- Then push, open the PR, subscribe, arm a check-in.
- **Dhanush:**
  1. Merge.
  2. Run notebook 09 with `RUN_EXPERIMENT = 'eviground_ctx'`, `P1_ENABLED = False`, `P2_ENABLED = True` (≈ 0.3 CU, estimated).
  3. Don't save to GitHub.
- **Then:** I report G2 on the fixed model, and write the CP4 record PR (`CHECKPOINTS.md`). It includes both P2 results, labelled: the gated fixed model, and the mistaken CP3 run.

##### Notebook 09 with P2 on (18 Nov, 10:37 UTC): it ran on the CP3 unified model, not the fixed one
- **What happened:**
  - The file is `cp4_generalization_gate_seed42.json`, without the `_ctx` suffix, written at commit `33707a3` (#42 merged). It overwrote the 17 Nov CP3 file. The G1 numbers in it are identical, so nothing is lost.
  - The unified model's P1 raw score is 0.8809895833, identical to the CP3 run.
  - So cell 2 kept `RUN_EXPERIMENT = None`, and only `P2_ENABLED = True` was set.
  - Cost: 2.232 h, **4.33 CU** (1.94 CU/h).
- **G2 on the CP3 unified model (P2 dev, 486 images; seen now, so it must be disclosed):**
  - Edited IoU **0.4904 → FAIL** (bar 0.80); two-class 0.5362.
  - Over-marking 19.5% of pixels; misses 26.5%; pixel AUC 0.794; boundary F1 0.231.
  - Edited images detected as edited: 0.979.
  - Held-out pixels only (Glide/Kolors): IoU 0.4162.
  - Real base (257 images): IoU 0.7518; held-out pixels 0.6779. The paper's SegFormer reference is 0.951 on all Glide + Kolors images.
  - Patch probe: 0.1392.
  - G1 FAIL and RF PASS, unchanged.
- **The integrity point:** Dhanush chose the gated model (the fixed one) on 17 Nov, from validation only, before any P2 number was seen. Gating the fixed model now follows that choice. Report the CP3 P2 numbers too, and state that they were run by mistake. The choice must not be revisited because of them.
- **Cost of the second run:** a full rerun repeats P1 for both models (≈ 2.2 h, ≈ 4.3 CU). P2 alone took 100.6 s (4,130 tiles).
- **Option:** a small PR adding `P1_ENABLED` to notebook 09. With it off, P1 is skipped, and G1/RF are copied from the saved CP3 gate file (the detection model is unchanged). That costs ≈ 0.3 CU, mostly set-up and staging.
  - The fixed model's P1 row would then be missing. It is a reported row only, and full-set reporting covers it later.

##### PR #42 merged (18 Nov, 08:17 UTC)
- **Notebooks 08 and 09 on main** are equal to `d41bba6` again, with no outputs.
- **On leaving plan mode:**
  - cancel check-in `trig_016r2MyeHvN3SxN6HvDjsTc4`;
  - mark task #47 completed.
- **Next:** Dhanush runs notebook 09 with `RUN_EXPERIMENT = 'eviground_ctx'` and `P2_ENABLED = True` (L4, ≈ 2.8 CU, estimated). I then read `cp4_generalization_gate_seed42_ctx.json` and report G2.

##### PR #42 (PR K) status (22:16 UTC)
- **Head `bb4152a`, all green:** all 6 CI jobs and SonarCloud passed (0 new issues), and Codex found nothing.
- **Waiting for Dhanush to merge.** Check-in `trig_014ABBsgmnutpU22SwVYyp8y` is set for 22:57; cancel it on merge.

##### PR K (small, CPU): restore notebook 09 and record the runs
- **Branch `claude/nice-curie-3tzxzr`,** restarted from main `ff36b71` (PR #41 is merged).
- **Notebook 09:** regenerate it with `make_nb0809.py` (the J version: RUN_EXPERIMENT / RUN_TAG, no outputs). This undoes the Colab save `ff36b71`.
  - Check that notebook 08 regenerates byte-identical to main.
  - Diff notebook 09 against `d41bba6` (the version PR #41 merged): only identical cell sources are expected.
- **`docs/TESTING.md`:** one entry with the exact numbers of the four real runs.
  - Notebook 10: the sampler check (above).
  - Notebook 09 on CP3: G1 FAIL / RF PASS, per-generator, probes, false-edited by tiles, 2.73 CU.
  - Notebook 11: health (A2 FAIL 0.010302), the comparison with CP3, 3.421 CU training / 5.2 CU session.
  - Notebook 08 `_ctx`: the table above, interior tiles, 1.26 CU.
  - Plus the Colab-save note.
- **`docs/EXPERIMENT_LOG.md`:** a short entry for the fix run (`eviground_ctx_unified_seed42`): config override, best epoch 15, CU.
- **`docs/CHECKPOINTS.md`:** not yet. CP4 is recorded after G2.
- **Checks:** ruff, pytest, the audit, the dry runs of 08 and 09.
- Push, open the PR, subscribe, arm a check-in. Dhanush merges.

##### Then
1. **Notebook 09 with the fixed model and P2 on** (L4, ≈ 2.8 CU, estimated):
   - Dhanush sets `RUN_EXPERIMENT = 'eviground_ctx'` and `P2_ENABLED = True`.
   - It writes `cp4_generalization_gate_seed42_ctx.json`.
   - G1 is re-reported for the detection model, which is unchanged. G2 is gated once.
2. I report:
   - G2: pooled edited IoU on 486 P2 dev images, the real-base subset, Glide/Kolors pixels;
   - the unified fixed model's P1 row;
   - the verdict.
3. **CP4 record PR** (`docs/CHECKPOINTS.md`): exact numbers and CU from every `compute.json`. Dhanush decides between PASS and narrowed claims. There is no second fix.

##### Notebook 08 on the fixed model (17 Nov, 21:57 UTC; `localization_diagnosis_seed42_ctx.json`; 1.26 CU, 0.652 h; validation only)
| whole image, 1,177 edited images | CP3 | fix | change |
|---|---|---|---|
| edited IoU, all | 0.3946 | **0.4335** | +0.0389 |
| over-marking (share of pixels), all | 0.2886 | 0.2148 | −0.0739 |
| misses (share of edited pixels), all | 0.1908 | 0.2276 | +0.0368 |
| AI base: IoU | 0.3303 | 0.3689 | +0.0386 |
| AI base: over-marking | **0.3589** | **0.2628** | −0.0961 |
| AI base: misses | 0.1945 | 0.2425 | +0.0480 |
| real base: IoU | 0.7209 | 0.7082 | −0.0127 |
| real base: over-marking | 0.0486 | 0.0507 | +0.0021 |
| real base: misses | 0.1821 | 0.1923 | +0.0102 |

- **Dhanush's five numbers:**
  1. AI-base over-marking: 35.9% → 26.3%. Clearly lower, but still a quarter of pixels.
  2. False "edited" on generated crops (validation crops, from notebook 11): GenImage 0.45% → 0.68%; SID-Set 0.81% → 1.32%.
  3. Misses: 19.1% → 22.8%. +3.7 points, a little above "should not rise much".
  4. Pooled edited IoU: whole image 0.395 → 0.434; crops 0.677 → 0.669.
  5. Macro AUC: 0.9982 → 0.9979.
- **Real images called edited, whole images (5,545):**
  - 10.5% (CP3 8.9%).
  - By tiles: 2–4: 4.3%; 5–9: 14.3%; 10–16: 22.7%; 17+: 19.1%.
  - By source: SID-Set 28.3%, DiffSeg30k 19.0%, COCO 7.9%, GenImage 4.9%.
- **Interior tiles** (model; 1,065 tiles ≥ 90% edited, holding 30.3% of edited pixels):
  - Only 10.7% are called fully generated; mean P(generated) is 0.147.
  - Misses inside them are 33.4%, against 18.1% elsewhere. In the 40–100% bin: 35.6% inside vs 17.1% elsewhere.
  - So the interior misses come from the mask decoder, not from the class head calling these tiles generated.
- **Threshold sweep:** the best is 0.4458 at 0.70, against 0.4335 at 0.5. The gate stays at 0.5.
- **Edit size and editor (IoU):**
  - by edit size: 0–1% 0.017; 1–5% 0.089; 5–15% 0.233; 15–40% 0.429; 40–100% 0.577;
  - by editor: 0.399–0.483.
- **Patch probe:** IoU 0.153 (unchanged).
- **G2 outlook:** the bar is 0.80 on P2 dev (held-out editors), and validation whole-image IoU is 0.434. G2 will almost certainly fail with either model.

##### Notebook 11 result (17 Nov, 21:01 UTC; `cp4_fix_training_health_unified_seed42.json`)
- **Cost:** training 3.421 CU (2.0126 GPU h at 1.7/h); the whole session 5.2 CU (3.056 h wall). 15,000 steps, 20 epochs, best epoch 15 (CP3: 19).
- **Health verdict FAIL, on A2 only.**
  - Real validation crops: predicted area **0.010302** against the bar of ≤ 0.01. Any-mark 0.10532 (bar ≤ 0.2) passes.
  - Passed: S1, S2a (macro AUC 0.9979), S2b, A1 (reached at step 25 / 50), A3 (generated: any 0.0345, area 0.0067), A4 (mask F1 0.758).
  - Reported:
    - S3: GenImage 3-class accuracy 0.981;
    - R1: the gap in "called edited" 0.025 (DiffSeg30k real 0.040 vs COCO real 0.014);
    - R2: binary mIoU 0.658.
- **Against CP3 `best.pt` (validation crops, each at its best epoch):**
  - macro AUC 0.9982 → 0.9979;
  - pooled edited IoU 0.6766 → 0.6689;
  - mask F1 0.7620 → 0.7583;
  - generated crops called edited: GenImage 0.0045 → 0.0068, SID-Set 0.0081 → 0.0132;
  - generated crops with any mark: GenImage 0.0153 → 0.0273, SID-Set 0.0283 → 0.0638;
  - real crops with any mark: 0.0815 → 0.1053.
  - On crops, the fix is slightly worse everywhere.
  - These crops always contain part of the edit, so they cannot show the AI-base over-marking the fix is aimed at (35.9% of pixels). Only notebook 08 measures that.
- **Main again has a Colab save:** `ff36b71` "Created using Colab", 17:55.
  - It touched only `notebooks/09_cp4_gate.ipynb` (+3,213 / −341 lines). That was the notebook 09 run, opened at 616bec5, before #41, then saved with its outputs.
  - **It probably reverted PR J's notebook 09 changes** (RUN_EXPERIMENT / RUN_TAG). Notebooks 08 and 11 are not touched, so notebook 08 is safe to run now.
- **Dhanush's decision (17 Nov): run notebook 08 anyway.** A2 is recorded as failed by 0.0003 (0.010302 vs ≤ 0.01), with the bar unchanged.
- **Next:**
  1. Dhanush runs notebook 08 with `RUN_EXPERIMENT = 'eviground_ctx'` (L4, ≈ 1.6 CU).
  2. **Before notebook 09 with P2: a small PR.**
     - Restore notebook 09 from `make_nb0809.py` (no outputs).
     - Record notebooks 10, 09 and 11 in `docs/TESTING.md` / `EXPERIMENT_LOG.md`.
     - Run the checks and the dry runs; Dhanush merges.
     - Remind Dhanush not to save from Colab to GitHub.

##### Remaining CP4 steps and time (answer to "when will CP4 complete"; estimates, not measurements)
| Step | Who | Runtime | Time | CU |
|---|---|---|---|---|
| Notebook 11: retrain unified with the fix | Dhanush runs | L4 | ≈ 3 h | ≈ 6 (CP3 unified run: 5.85) |
| I read the training health and the CP3 comparison | me | — | ≈ 15 min | 0 |
| Notebook 08 on the fixed model | Dhanush runs | L4 | ≈ 50 min | ≈ 1.6 (CP3 run measured 1.6) |
| I report the five numbers and the interior tiles; Dhanush says yes to P2 | both | — | ≈ 15 min | 0 |
| Notebook 09 with P2 on: G2 gated once | Dhanush runs | L4 | ≈ 1.5 h | ≈ 2.8 (09 measured 2.73 without P2) |
| CP4 record: a small docs PR, CI, merge; Dhanush decides PASS or narrowed claims | both | — | ≈ 1 h | 0 |
| **Total** | | | **≈ 6.5–7 h of work** | **≈ 10.4 CU** |

- **Expected finish:** if notebook 11 starts soon and each next run starts when the previous one ends, CP4 can be recorded about 7 h from the start. That is late on 17 Nov or on 18 Nov UTC, depending on when the runs are started.
- **G2 may still fail** (the bar is 0.80; whole-image IoU on validation was 0.395). There is no second fix: CP4 then closes with narrowed claims, with no extra time.

##### Status (17 Nov, 17:49 UTC)
- **PR #41 is merged,** so notebook 11 is on main. I'm unsubscribed, and check-in `trig_01CPLeNcfUH6cbVD3F5dEpMf` is cancelled.
- **No PR is open.**
- **Next:** Dhanush runs notebook 11 on an L4. When it is done, I read its JSON from Drive.
- **Housekeeping on leaving plan mode:** mark task #46 completed; sync `local/main` with `origin/main`.

##### Dhanush's decision (17 Nov): keep the one fix for the unified model, and run the retrain
- **G1 is recorded as failed,** with exact numbers. The detection claim is narrowed:
  - above the 0.721 ResNet-50 bar;
  - below the CLIP probe on accuracy (−0.029 raw, −0.024 harmonized);
  - above the probe on AP (0.948 vs 0.919).
  - There is no fix for G1.
- **This answer is the go-ahead for notebook 11** (its option text: "Run the context-crop retrain as planned, about 6 CU").
- **Steps:**
  1. Dhanush merges PR #41, so notebook 11 is on main.
  2. Dhanush runs notebook 11 on an L4: fresh from GitHub, Restart session, Run all.
  3. I read `cp4_fix_training_health_unified_seed42.json` (the CP3 comparison) and `compute.json`.
  4. Notebook 08 with `RUN_EXPERIMENT = 'eviground_ctx'` (≈ 1.6 CU). I report the five numbers and the interior tiles.
  5. Notebook 09 with `RUN_EXPERIMENT = 'eviground_ctx'` and `P2_ENABLED = True`: G2, gated once. Ask Dhanush before turning P2 on.
  6. Record CP4 in `docs/CHECKPOINTS.md`, with the notebook 10 and 09 numbers in `docs/TESTING.md` / `EXPERIMENT_LOG.md`. This goes in a small docs PR after the gate, so PR #41's green CI is not restarted now.

##### The decision this raised (answered above)
- **The spec allows one fix.** The fix chosen (context crops, unified) has not been run. G1 failed on the detection model; G2 is not scored yet.
- **Rules that hold:**
  - no threshold from P1 dev;
  - no second fix;
  - any change to which model G1 judges is a spec change.

##### Notebook 10 (CPU, 294 s): `cp4_fix_sampler_check.json`; epochs 0–2, 72,000 draws per sampler
| | CP3 sampler | fix sampler | change | CP1 run 5 |
|---|---|---|---|---|
| real vs not real (criterion ≤ 0.60) | 0.5122 | 0.5120 | −0.0002 | 0.5071 |
| 3-class balanced accuracy | 0.3443 | 0.3434 | −0.0009 | 0.3469 |
| stored size, real vs not real (diagnostic) | 0.7832 | 0.7833 | +0.0001 | — |
| q75_any, real | 0.3727 | 0.3727 | 0 | 0.3667 |
| q75_any, generated | 0.3700 | 0.3716 | +0.0016 | 0.3710 |
| q75_any, edited | 0.3679 | 0.3659 | −0.0020 | 0.3773 |

- **Classes:**
  - CP3: 24,000 / 24,000 / 24,000.
  - Fix: edited 22,802, generated 25,198, real 24,000.
- **Context draws:** 3,806 in all, i.e. 1/3 of about 11,400 AI-base edited draws.
  - 2,608 stay edited (share 1–90%).
  - 1,198 are edit-free and relabelled generated, which is 31% of the context draws.
- **Generated sources** (designed move):
  - genimage 0.6666 → 0.6349; sidset 0.3334 → 0.3175; diffseg30k 0 → 0.0475.
  - About 400 edit-free DiffSeg30k crops per epoch, out of 8,000 generated.
- **Without the context-generated crops:** the source mix is unchanged.
- **Unchanged from CP3:** 126 edited images have no valid crop, in both samplers.
- **Verdict:** `material changes: none`. Every change is ≤ 0.002, far under the 0.02 / 0.03 thresholds.
- **Stored-size diagnostic:** 0.78 in both samplers. It is not a criterion: the model sees 256 crops only, and CP1 reported the same effect. Mention it once.

##### PR #41 (PR J)
- Head `dba81ec`: all 6 CI jobs green; SonarCloud 0 new issues (the S1192 fix); Codex no findings; mergeable.
- **Check-in `trig_01YZBhA8yQGVbsMp159PgFTE`, 16:42:** fired with nothing changed. The PR is still open, clean and green, with no new comments.
  - On leaving plan mode, re-arm one check-in about 4 h out, in case the merge event is missed.

##### Dhanush's decision (17 Nov): run notebook 09 first, then decide the retrain
- **Now:** Dhanush runs notebook 09 (L4, CP3 G1/RF on P1 dev; P2 off).
  - I read `cp4_generalization_gate_seed42.json` and `compute.json` from Drive.
  - I report:
    - G1, raw and harmonized: the P1 mean against 0.721 and against the probe;
    - RF;
    - per-generator accuracy and AP;
    - both probes;
    - the unified model's P1 row;
    - the false-"edited" rate by tile bin;
    - the measured CU.
- **Then:** ask again about the retrain (notebook 11, about 6 CU, estimated), with 09's real cost and the CU balance.
- **Meanwhile:** no code change and no GPU run from me. PR #41 can merge whenever Dhanush likes; that does not start anything.

##### Next (after the go-ahead)
1. Dhanush merges #41. Notebook 11 is on main only after that.
2. With the go-ahead, Dhanush runs notebook 11 on an L4 (≈ 6 CU, estimated): fresh from GitHub, Restart session, then Run all.
   - I read `cp4_fix_training_health_unified_seed42.json` and the comparison with CP3.
3. Notebook 08 with `RUN_EXPERIMENT = 'eviground_ctx'` (≈ 1.6 CU). I then report the five numbers Dhanush asked for:
   - AI-base over-marking against 35.9%;
   - false "edited" on SID-Set and GenImage generated crops;
   - misses against 19.1%;
   - pooled edited IoU;
   - macro AUC.
   - Plus the interior tiles.
4. Notebook 09 (CP3 G1/RF) runs independently. I report it when it is done.

#### Status (17 Nov, 12:00 UTC): PR #40 (PR I) green on `92598af`
- **Checks:** all 6 CI jobs and SonarCloud passed, with 0 new issues. Both Codex P2 threads (the share on resume; quality 75 by source) are fixed, answered and resolved. Mergeable (clean).
- **On leaving plan mode:** update the PR #40 body (431 tests; the review fixes; the designed source move judged apart). That is a description edit only, with no push. Re-arm the check-in.
- **Then:** Dhanush merges #40 and runs notebook 10 (CPU). I report `cp4_fix_sampler_check.json`, and stop if anything is material. The L4 retrain waits for Dhanush's go-ahead. Meanwhile, prepare PR J locally.

#### Plan after Dhanush's CP4 prompt (`claude_code_prompt_cp4.md`, 17 Nov, ~11:40 UTC)

##### Context
- The prompt was written before today's runs; parts are already done:
  - notebook 08 ran after the memory fix (`localization_diagnosis_seed42.json`, 1.6 CU from wall time × rate);
  - spec revision 175 is merged (PR #39);
  - PR #38 (seaborn) is open and green, waiting to merge.
- **Dhanush's decisions (17 Nov):**
  - **Fix:** context crops on **AI bases only**, at 1/3 of their edited draws, placed anywhere. A draw is kept only when its edited share is **exactly 0** (labelled `generated`, all-zero mask, asserted) or **1–90%** (`edited`, true mask). Shares in (0, 1%) or above 90% are redrawn, up to 10 tries. Every other edited crop keeps the 1–90% rule.
  - **Interior hypothesis:** not supported by notebook 08 (misses 19.1%; 21.1% in the 40–100% bin). Interior metrics are measured on the **fixed model only**.
  - **Gate threshold:** stays at **0.5** (spec rev 175, §13 item 6).
  - **Before any GPU time,** rerun the CP1 shortcut checks on the new sampler, and stop and ask if anything moves materially. Ask before the L4 retrain (≈ 6 CU).

##### Diagnosis → fix (notebook 08, validation only, CP3 unified seed 42)
| What the diagnosis shows | Fix that addresses it | Cost |
|---|---|---|
| Over-marking: 28.9% of pixels; on AI bases 35.9% (IoU 0.330 vs 0.721 on real bases); 19% of AI-base images marked whole | **Context crops on AI bases** (chosen) | retrain ≈ 6 CU (estimate; CP3 unified run 5.85 CU incl. A1); 08 rerun ≈ 1.6 CU; 09 with P2 ≈ 4–5 CU (estimate) |
| Misses 19.1% (40–100% bin 21.1%): not dominant | none (the interior-tile cap stays at 90%) | — |
| Threshold: best 0.75 gives 0.413 vs 0.395 | none (the gate stays at 0.5) | — |
| Resolution ceilings 0.946 / 0.985 | none needed | — |
| Stronger JPEG/resize, LoRA 16–23, higher λ_seg (the spec's menu) | do not target over-marking of AI bases | — |

##### PR I: the fix and its shortcut check (CPU; the local work is reshaped into this)
- **`data/crops.py`:** `context_crop` (already written locally). Its share band is 0 or 1–90%; it rejects (0, 1%) and > 90%.
- **`data/datasets.py`:**
  - `context_share` (written);
  - only `base_type == "ai"` edited rows, at 1/3;
  - the `generated` relabel and an all-zero mask;
  - **an assertion in `__getitem__` that a `context_generated` crop has no edited pixel** (on the resized mask window, before augmentation).
- **`configs/base.yaml`:** `data.context_crop_share: 0.0` (CP3 unchanged).
- **Trainer:** passes the share through and logs the per-epoch context counts (written).
- **Sampler shortcut check:** new `data/sampler_check.py`.
  - `plan_records(ds, epochs)`: the drawn rows of epoch plans, each with its label after the relabel, source, `img_format`, `h_quality`, `h_subsampling`, `width`, `height` and `img_size`.
  - `check(records)`:
    - the CP1 lookup-table classifier (`shortcut.feature_report` on format, quality, width, height), real vs not real and 3-class, 5-fold balanced accuracy;
    - `cp1.quality_75_share`;
    - the source mix per class.
  - `compare(cp3, fix)`: differences, with **"material" = real vs not real > 0.60, or a change of more than 0.02 in any balanced accuracy, of more than 0.03 in any quality-75 share, or of more than 0.03 in any class/source share**. This flags only; Dhanush decides.
- **Notebook 10 `10_cp4_fix_sampler_check.ipynb` (CPU runtime):**
  1. Stage the shards locally.
  2. Build epochs 0–2 of the training plan twice, with `context_share` 0 (CP3) and 1/3 (fix): 72,000 draws each.
  3. Run `check` on both and on CP1 run 5's recorded numbers (from `cp1_data_integrity.json`, shown for reference).
  4. Write `cp4_fix_sampler_check.json`, and stop with a message if anything is material.
  - No GPU.
- **Tests:**
  - the share band (0 kept, (0, 1%) and > 90% rejected, 1–90% kept);
  - `context_generated` crops have label `generated`, `has_mask` False and a zero mask, with the loader assertion;
  - only AI-base edited rows get context crops;
  - seeded determinism;
  - `context_share = 0` gives an identical plan;
  - per-class counts: the edited class loses about the edit-free share, and generated gains it;
  - `sampler_check` on the fake world (CP3 vs fix gives the same real-vs-not-real feature set);
  - the notebook 10 dry run.
- **Spec suggestion** (Claude Docs, in the CP4 row's fix list), dated 17 Nov 2026: add "context crops on AI-generated bases: for 1/3 of the edited training draws with an AI-generated base, a crop anywhere in the image, kept only if its edited share is exactly 0 (labelled fully generated, empty mask) or 1–90% (edited); chosen from the localization diagnosis (whole-image IoU 0.330 on AI bases with 35.9% of pixels over-marked, against 0.721 on real bases)".
- Run the checks (ruff, pytest, the audit, the dry runs), log in TESTING.md, then push, open the PR, subscribe and arm a check-in. This waits for PR #38 to merge (same branch).

##### PR J: the retrain notebook and evaluating the fixed model (CPU code; prepared while PR I waits)
- **Notebook 11 `11_cp4_fix_unified.ipynb` (L4):** the notebook 10 draft written locally, renumbered.
  - Trains unified seed 42 with `context_crop_share = 0.3333` into `runs/eviground_ctx_unified_seed42/`; CP3's A1 record is reused.
  - Runs the CP3 checks on it.
  - **Compares it with CP3's `best.pt` on validation**, from both runs' `metrics.csv` at their best epochs: macro AUC, pooled edited IoU (crops), SID-Set and GenImage generated crops called edited and with any mark, and the miss share.
  - Writes `cp4_fix_training_health_unified_seed42.json`.
- **Notebooks 08 and 09:** `RUN_EXPERIMENT = 'eviground_ctx'` selects the fixed unified model, and result files get the suffix `_ctx` (written locally). In 09, detection stays CP3's.
- **Interior-tile metrics in notebook 08** (`tiled.py` keeps per-tile probabilities and boxes when maps are on; `runner._edited_record` and `locdiag` summaries; for both heads):
  1. tiles with true edited share ≥ 0.9: their count, the share called "fully generated" by the tile's argmax, and the mean P(generated);
  2. per image, missed pixels split into interior (covered by a tile ≥ 90% edited) and the rest, by edit-size bin.
  - Tests use hand-made maps.
- **Notebook 08 also reports the over-marking split by base** (already there) and the miss share, against the CP3 numbers.

##### Order
1. #38 merges.
2. PR I.
3. Dhanush runs notebook 10 (CPU) and I report. **Stop if anything is material.**
4. Ask before the L4 retrain.
5. PR J (it can be open before the retrain).
6. Notebook 11 (L4, ≈ 6 CU, after the go-ahead).
7. Notebook 08 with `_ctx` (≈ 1.6 CU).
8. Notebook 09 with `_ctx`, P2 on (after Dhanush says so).
9. Record CP4 in CHECKPOINTS.md (with CU from `compute.json`). There is no second fix.
- **Notebook 09 on CP3 (G1/RF) can run any time.** Its result does not depend on the fix.

##### M5/M6 (plan only, CPU, against seed-42 `best.pt`; detailed plan after approval)
- `explain/evidence.py`: the evidence schema (§8 M5 JSON), with region extraction (threshold 0.5, connected components, ≥ 0.5% of the image; bbox, area %, mask conf, attribution mass, DCT high-frequency and residual-variance anomalies) and global items (class probabilities, gate g, image frequency/noise).
- `explain/gradcam.py`: Grad-CAM++ on the fused 16×16 tokens. The mask-decoder output is the fallback map (the CP5 rule).
- `explain/llm.py`: a `MockLLM` (deterministic, schema-valid, with injectable faults) behind the same interface as the 7–8B model.
- `explain/verifier.py`: the rules (a) the cited ID exists, (b) numbers within tolerance, (c) a region claim needs mask_conf ≥ τ; at most 2 retries, then drop; every rejection logged; GR, HR-E and HR-GT counters.
- Tests for each part.

##### To raise once (no change by me)
- **§10 P2 row vs the CP4 row:** §10 compares only the real-base subset with the DiffSeg30k paper, while the CP4 row compares 0.951 with all Glide + Kolors images, as the paper's Table 4 does.
- **CP9:** it asks for 6 ablations, each with a paired test. The budget covers about 3 retrains (semantic only, trace only, no L_att). The ablations without retraining (Grad-CAM++ vs α, the LLM variants, M7) are nearly free.

#### Localization diagnosis result and the CP4 fix (17 Nov, 11:10 UTC)
##### Notebook 08 (real run, L4, 1.6 CU; `localization_diagnosis_seed42.json` on Drive)
- **Whole-image edited IoU** (DiffSeg30k mIoU): 0.395, against 0.677 on CP3 crops. Over-marking: 28.9% of all pixels; misses: 19.1% of edited pixels. CLIP patch probe: 0.153.
- **By base:** real-photo bases 0.721 (4.9% of pixels over-marked); AI-generated bases 0.330 (35.9% over-marked). On 19% of AI-base images the whole image is marked.
- **The confound:** AI bases are 1024² (16 tiles); real bases are ≤ 640 (median 6 tiles).
- **Ruled out:**
  - resolution: ceilings 0.946 (16×16) and 0.985 (64×64);
  - threshold: best 0.413 at 0.75;
  - editor: 0.37–0.45 for every editor;
  - edit size: real bases score 0.72–0.76 in every bin except the smallest.
- **Real images:** 8.9% called edited, rising with tile count (3% at 2–4 tiles, 20% at 10–16). SID-Set real is worst (25%).
- **Cause (most likely):**
  - `crops.edited_crop` forces every edited training crop to contain part of the edit, so the model never saw DiffSeg30k AI-base areas far from an edit.
  - The "generated" negatives are from GenImage and SID-Set, other generators.

##### Dhanush's decisions (17 Nov)
- **CP4 fix = "context crops on AI bases":** for edited images with `base_type == "ai"`, 1/3 of training crops are drawn anywhere in the image.
- **An edit-free context crop is labelled `generated`,** with an all-zero mask. A crop with 0 < edited share < 1% is redrawn. A crop with a share of 1–90% stays `edited`.
- **Run notebook 09 now** (G1 and RF on P1; P2 off).

##### PR I (after PR #38 merges; same branch)
- **`data/crops.py`:** `context_crop(mask, rng, size, share=(0.01, 0.90), tries)`: a uniform random window, accepted when its edited share is 0 or within `share`. Returns `(box, edited_share)`, or None after `tries` failures.
- **`data/datasets.py`:**
  - `ForensicDataset(..., context_share=0.0)`.
  - In `_train_crop`, for edited AI-base rows only, a seeded `rng.random() < context_share` picks `context_crop` on the resized mask. If it fails, `edited_crop` is used.
  - The draw is drawn only when `context_share > 0`, so with 0 the CP3 epoch plans stay identical, byte for byte.
  - `Spec` gains an optional 6th element, the tag `context` or `context_generated`.
  - `__getitem__` relabels `context_generated` to `generated`, with `has_mask` False and a zero mask.
  - `context_counts()` for the log.
  - Validation crops are unchanged (comparable with CP3).
- **Config:** `data.context_crop_share: 0.0` in `base.yaml`, so CP3 is unchanged. The fix run sets 0.3333 and its own experiment name (`eviground_ctx`), so the CP3 run folder is never overwritten.
- **Trainer:** passes `context_share`; logs the context counts per epoch.
- **Notebook 10** (L4), `10_cp4_fix_unified.ipynb`:
  - trains unified seed 42 with the fix (A1 reused when its record matches);
  - then the CP3 checks on the new run;
  - estimate ≈ 4–6 CU (the CP3 unified run was 5.85 CU with A1).
  - Then rerun 08, and 09 with P2 on, against the fix run (an `EXPERIMENT` setting in 08 and 09).
- **Tests:**
  - `context_crop` acceptance;
  - context crops occur only on AI-base edited rows, at about the share;
  - an edit-free crop is labelled `generated` with a zero mask;
  - `context_share = 0` leaves the epoch plan identical to before (CP3 reproducibility);
  - determinism.
- **Spec suggestion:** the CP4 row's fix for a G2 failure becomes "context crops on AI-generated bases", with the diagnosis numbers as the reason. I'll lay it for Dhanush.

#### PR #38 (PR H, seaborn figures): resolve the merge conflict with the Colab save on main (17 Nov, 10:31 UTC)
##### Context
- **PR #38, head `332aeee`:** green. All 3 CI test jobs and SonarCloud passed, with 0 new issues after the S3776 fix. The Codex P2 thread (CPU redraw) is fixed, answered and resolved.
- **The conflict:** GitHub reports the PR as `dirty`. Dhanush saved notebook 07 from Colab straight to main: `e281e79` "Created using Colab", 10:06 UTC, which only touches `notebooks/07_cp4_prep.ipynb`. PR #38 changes one line of the same notebook (the writable-copy fix for the NumPy warning), so Git cannot merge them.
- **What the Colab commit changed:** checked against `c8ed936`, every cell source is identical. It adds the 12 outputs of the BR-Gen freeze run and Colab's `metadata.colab`. There is no secret in it: no token, key or email; "userdata" appears only in cell 1's import line.
- **Repo convention:** notebooks are committed without outputs and come from the generator scripts, so diffs show code only and no Drive paths are committed. The outputs' numbers are already on Drive (`cp4_prep.json`, `brgen_subset.json`, `brgen_sample_check.json`) and in my last report.
- **Notebook 08 is running now** in Colab. A save of it to GitHub would conflict in the same way.

##### Plan
1. Merge `origin/main` into `claude/nice-curie-3tzxzr` (a merge commit, no rebase or force push).
2. Resolve notebook 07 with the generated version: main's cell sources plus PR #38's one-line fix, no outputs, no Colab metadata. This drops the outputs the Colab save added.
3. **Record the freeze run's numbers in `docs/TESTING.md`** (a new "BR-Gen subset frozen" entry), so nothing from those outputs is lost:
   - subset `bebb86c5c9d2…`: 6,000 forged images, 1,200 source images, 200 per group;
   - ImageNet overlap 168, excluded; COCO and Places 0;
   - id coverage: DiffSeg30k 0 of 16,682 rows, SID-Set 50 of 19,868;
   - the sample check passed: 20 images, 4–12 tiles, edited share 4.9–99.85% (median 46.6%);
   - 0.003 CU.
4. Run `ruff`, `pytest`, the audit and the 07/08/09 dry runs. Push, and update the PR body (the conflict and how it was resolved). Re-arm the check-in.
5. **Tell Dhanush:** saving a notebook from Colab with "Save a copy in GitHub" commits to main and conflicts with open PRs. Please don't save notebook 08 that way; its results go to Drive anyway.

##### Not doing
- Keeping the outputs in the repo. If Dhanush wants run outputs in git, that is a separate decision: a runs log, not notebook outputs.

#### Status (17 Nov, ~09:55 UTC): PR #37 merged (`c8ed936`); waiting on the notebook runs
- **Background work:** no scheduled check-ins (`list_triggers` is empty: the PR #37 check-in was cancelled on merge). No jobs are running in the sandbox, only the harness's own MCP servers. No PR is open, so nothing is subscribed.
- **Held locally:** `20e0258` on `local/cp4-h` (the S9073 test split), carried to the next PR.
- **Notebook 07 rerun at 09:46** used stale cells from an open Colab tab (`FREEZE_BRGEN = False`), so no subset was frozen. Dhanush reopens it fresh from GitHub and runs all.
- **Notebook 08:** Dhanush opens it fresh from GitHub on an L4, does Runtime → Restart session, then Run all. I then read `localization_diagnosis_seed42.json`.
- **Nothing to implement until those results arrive.**

#### Status (17 Nov, 09:40 UTC): PR #37 green on `3e59cd1`; ready for Dhanush to merge
- **Pushed `3e59cd1`:** the paired BR-Gen subset, the SonarCloud S1515 fix, the Codex P2 reuse guard (thread answered and resolved), and the fix for notebook 08's out-of-memory error.
  - **The memory bug:** `clip_probe._features` kept the class token as a view of the whole `(B, 257, D)` token tensor, about 67 MB per batch in `train_probes`. The fix copies it out. A regression test covers it; 417 tests pass.
- **CI on `3e59cd1`:** all 6 test jobs and SonarCloud passed; the one review thread is resolved; Codex reviewed only the first commit, with no new review since.
- **Held locally:** `10f12e9`, which splits a composite assertion in `tests/test_shared_trunk.py` (SonarCloud S9073, minor, quality gate passed). It is not pushed, so the green CI is not restarted.
  - **Recommended:** Dhanush merges #37 now, because notebook 08 needs the memory fix on main. `10f12e9` goes in the next PR.
  - On merge: cancel check-in `trig_01BKEMWUBwZwwQ4D4PGARMH3`, sync `local/main`, and rebase `10f12e9` onto the new main for the next PR. Task #43 is then complete.
- **Dhanush, after the merge:**
  1. Notebook 08 (L4): Runtime → Restart session (frees the 21.5 GB still held), then Run all. Cell 1 pulls main.
  2. Notebook 07 (CPU): from the top, to freeze the BR-Gen subset.

#### Status (17 Nov, 09:22 UTC): PR #37 green on `49f5c29`; two minor fixes held locally
- **CI on `49f5c29`:** all 6 test jobs and SonarCloud passed; GitHub reports it cleanly mergeable.
- **Two findings, both minor, fixed in local commits only (not pushed, since a minor finding doesn't start a push by itself):**
  - `b0d8eed`: SonarCloud S1515 (a lambda in a loop in `brgen.paired_subset`). Ranks now come from a dict; same order, same subset hash; 17 BR-Gen tests pass.
  - `433b385`: Codex P2 on notebook 07, cell 7. The reuse branch accepted any `brgen_subset.json` whose hash matched, even an older unpaired one. It now reuses only the approved design (paired, `per_group == PER_GROUP`, overlap recorded), otherwise it stops and asks. Drive has no `brgen_subset.json` today (searched), so the coming run is safe either way. The guard is checked on an old-style file (rejected), a correct one (accepted) and a wrong size (rejected); the 07 dry run passes.
- **On approval (recommended: push now):**
  1. Run `ruff check src tests`, `pytest`, the repo audit and the 07 dry run again.
  2. Push `b0d8eed` and `433b385` to `claude/nice-curie-3tzxzr`.
  3. Reply on the Codex thread (comment 4597164980) with the fix and the Drive finding, then resolve it.
  4. Update the PR body (head, the two fixes).
  5. Keep check-in `trig_01Jj4BpgXgZLMw6adbz9jUxB`, or re-arm it about 50 min after the push.
- **Alternative:** merge #37 as it is and carry both fixes into the next PR. The guard then is not on main for the freeze run; harmless today, since no old file exists.

#### Status (17 Nov, 08:40 UTC): PR #36 merged; notebook 07 rerun OK (150,000 pairs); PR #37 (PR G) open
- **Dhanush's BR-Gen decisions:** paired, 200 per region×source group (6,000 forged); pixel metrics only; exclude training overlap by id; keep COCO, report per source and on ImageNet+Places alone (DiffSeg30k names carry no COCO id).
- **PR #37, head `49f5c29`:** 416 tests pass; 07/08/09 dry runs pass. Subscribed; check-in `trig_01Jj4BpgXgZLMw6adbz9jUxB` at 09:23.
- **Spec suggestions:** `sg_s7kp2ep9e5` (P3 data cell), `sg_u2apzen4ag` (P3 metrics cell); waiting for Dhanush.
- **After the merge:** Dhanush reruns notebook 07 (CPU) → freezes `brgen_subset.json`; I read the overlap and coverage counts.

#### Status (17 Nov, 08:11 UTC): PR #36 (PR F) green; waiting on Dhanush to merge
- **PR #36, head `91a3ab6`:** all 6 CI jobs green, SonarCloud 0 new issues, Codex no findings, no review threads.
- **Check-in:** `trig_01Uiq4HXnKWkffWgvyyBSWQs` at 08:52. Cancel it on merge.
- **After the merge:** Dhanush reruns notebook 07 (CPU); expect 150,000 pairs. I then read `brgen_listing.json` and propose the subset with its three open decisions (real negatives, training overlap, paired design).

#### PR F (17 Nov): parse BR-Gen's real layout (notebook 07 listing: 0 pairs)
##### Context
- **Notebook 07 re-ran** after PR #35: all 13 volumes are present; 180,003 files, 68,555,453,840 bytes; listed in 21.5 s; 0.015 CU.
- **The bug: 0 image–mask pairs, and "methods" keyed by source-image names.** The parser assumed the README layout (`Au/`, `Tp/`, `Gt/` with `<stem>_mask.png`). The real archive uses a different one, read from `brgen_listing.json` and `brgen_members.txt.gz` (file names only; no image read):
  - `BR-Gen/Forged/<Method>/<Region>/<Source>/<stem>_<region>.png`:
    - methods BrushNet, LaMa, MAT, PowerPaint, SDXL;
    - regions Background and Stuff;
    - sources COCO, ImageNet and Places;
    - **5,000 per method × region × source, 150,000 in all.**
  - `BR-Gen/Mask/<Region>/<Source>/<stem>_<region>.png`: **30,000 masks, one per source image and region, shared by all 5 methods.** Every forged file has a mask with the same name (checked: 0 missing).
  - The same 15,000 source images (5,000 per source) are used for both regions. Each source stem appears 10 times (5 methods × 2 regions).
  - `BR-Gen/RealImage/{COCO,ImageNet,Places}/*_image_list.txt`: **no authentic image is in the archive**, only lists of the source images.
- **Everything else is fine:** the download step (PR E) worked, and the dev split stayed frozen.

##### Fix (`src/eviground/data/brgen.py`, notebook 07, tests)
- `parse_member(path)` returns `{kind: forged|mask|real_list|other, method, region, source, name}` for the real layout. The README layout (`Au/Tp/Gt`) is kept as a fallback, so the existing tests and the Codex fix still hold.
- `pair_masks`: a forged file pairs with `BR-Gen/Mask/<Region>/<Source>/<name>`.
- `summarize`: counts per method × region × source, masks per region × source, and the real-image lists.
- `method_of` returns the method folder; `stratum_key` becomes method/region/source (30 strata). `subset` samples within those strata, and the masks follow their forged images.
- **Notebook 07:** the dry-run fake archive copies the real layout. The listing records the strata table and `pairs` (expected 150,000).
- **Tests:** the parser and pairing on a fake listing of the real layout; strata counts; subset determinism.
- **Rerun:** notebook 07 from the top on a CPU runtime. The volumes are kept and only the listing is redone (about 1 min, under 0.02 CU). I then read `brgen_listing.json` and propose the subset.

##### For the subset proposal (decisions for Dhanush then, not now)
- **Real images:** BR-Gen ships none. P3's image-level ACC/AUC needs negatives. Options:
  - pixel metrics on forged images only;
  - real negatives fetched from the source lists (COCO, ImageNet, Places);
  - our in-distribution real validation images.
- **Overlap with our training data:**
  - COCO source ids may be in our training pool (COCO, and DiffSeg30k, which is COCO-based).
  - ImageNet names look like ImageNet **train** (`n0…`), the GenImage real pool. Check the ids against the CP1 manifest before freezing.
  - SDXL is also one of our training editors (already known).
- **Paired design:** sample the same source stems across all 5 methods, so methods are compared on the same images.

##### Verification
- `ruff check src tests`, `pytest`, `repo_audit --history`, and the `EVIGROUND_DRY_RUN=1` notebook 07 dry run. The dry run must report pairs equal to the number of forged images.
- Then a small PR; Dhanush merges and reruns notebook 07.

#### PR E (17 Nov): complete the BR-Gen split archive on Drive, then list it (Dhanush: "Fetch missing 5 files")
##### Context
- **The error:** notebook 07, cell 5 stopped with `BR-Gen_split.zip (the last volume) is missing`. Drive `04_BR-Gen` holds only `BR-Gen_split.z01–z08`.
- **The Hugging Face repo `clpbc/BR-Gen`** (public; the tree API answers without a token) has `z01–z12`, 5,368,709,120 bytes each, plus `BR-Gen_split.zip` (4,081,350,779 bytes), which holds the central directory.
  - Missing on Drive: `z09–z12` and `.zip`, about 25.5 GB.
  - My earlier plan text said "z01–z08 plus .zip"; that was wrong.
- **Already done:** cell 4 froze the dev split. `cp4_dev_split.json` is on Drive (06:31 UTC, 1.5 MB), so notebooks 08 and 09 are not blocked.
- **Decision:** a small PR adds a step to notebook 07 that downloads only the missing parts, verifies them, and then reruns the listing.

##### Design (reuses `download.py`'s machinery)
- **`download.make_context(paths, sources, reserve_gb, drive_free="auto")`:** the context set-up now inside `ensure_data`, factored out (Drive-quota check, upload-cache wait, lazy `NetworkSources`). `ensure_data` calls it; its behaviour is unchanged.
- **`brgen.complete_split(ctx, folder, repo="clpbc/BR-Gen", prefix="BR-Gen_split.")`:**
  1. Expected parts = `ctx.sources.hf_list_files(repo)` filtered by prefix, as `{name: size}`. None found raises an error.
  2. A part already on Drive at exactly the expected size is **kept** and size-checked only. Re-hashing 40 GB through the Drive mount costs too much; the report says which parts were size-checked only.
  3. A part that is missing or the wrong size: `ctx.drive_space(size)`, `ctx.wait_for_cache(...)`, `ctx.sources.hf_download(repo, name, folder)`.
     - Then the size and SHA-256 are checked against `hf_file_info`'s LFS sha256. A mismatch deletes the file and raises `VerificationError`.
     - A good part gets a `<name>.verified.json` stamp, the same pattern as `step_hf_files`.
  4. Files on Drive with the prefix that are not in the repo are reported, never deleted.
  5. Returns `{repo, expected: {name: size}, kept, downloaded, size_only, extra, bytes_downloaded, seconds}`.
- **Notebook 07,** through the generator script `make_nb07.py`:
  - **New cell before the listing:** "complete the BR-Gen archive". It runs `complete_split(download.make_context(paths))` and writes the result into `RESULT['brgen_parts']`.
  - **The dry run** serves the fake BR-Gen zip through `FakeSources` from a temp "remote" folder, so CI exercises the download path.
  - **The listing cell** now asserts that every expected part is present before calling 7z, and names any that are missing.
  - Cell 4 keeps reusing the frozen split. Rerunning the notebook from the top is safe.
- **Cost:** a CPU runtime, about 25.5 GB from Hugging Face to Drive. Roughly 30–60 min at 0.08 CU/h (an estimate), so under 0.1 CU. The Drive quota must hold 25.5 GB plus the reserve; the step refuses up front otherwise.

##### Files
- `src/eviground/data/download.py` (`make_context`), `src/eviground/data/brgen.py` (`complete_split`), `notebooks/07_cp4_prep.ipynb` via the generator, `tests/test_cp4_prep.py`, `docs/TESTING.md`.

##### Tests (`FakeSources` with a fake HF repo of 3 parts + `.zip`)
- Only the missing parts are downloaded; a right-size part is kept with no download call.
- A truncated part is downloaded again.
- A SHA mismatch after download removes the file and raises.
- Too little Drive space: refused before any write.
- A local part not in the repo is reported as extra and kept.
- The repo returning no prefix match raises.

##### Verification
- `ruff check src tests`, `pytest`, `repo_audit --history`.
- `EVIGROUND_DRY_RUN=1 pytest --nbmake notebooks/07_cp4_prep.ipynb`, plus 08 and 09, which are unchanged.
- Push to `claude/nice-curie-3tzxzr` (fast-forward from main), open PR E, subscribe, arm a check-in.
- **After the merge:** Dhanush reruns notebook 07 on a CPU runtime. I read `brgen_listing.json` and propose the subset.

#### Earlier (17 Nov): accept the six 16 Nov spec suggestions (Dhanush: "all six")
- **Done:** `sg_dw0p71umqb` was accepted at rev 144.
- **Check:** searching rev 144 for mIoU, background IoU, real-base, 0.951 and boundary F1 finds them only in accepted text and in `sg_8d8c4m3bfk` (P1 wording and the false-edited rate). None of the six conflicts with today's metric decision.
- **Calls:** one `decide` accept each, in a single `batch` of 6 updates on body `9bf55a78-0eb1`, with the `asOf` values from the rev-144 suggestions read:
  - `sg_h8f0jjas1r`: 37b5eb018baa6cb68559b1785f20715b
  - `sg_8d8c4m3bfk`: 4b11fc6f53beb34703817a54d81e38e9
  - `sg_ezpdkfwb7t`: f3caf484588ba195b474c6707884d0bd
  - `sg_f1g44vqnj5`: 9f83ffa41510ce925327243b865362e1
  - `sg_9xxbl98rnt`: 153eb8ec8c7d7730d8743ac0479cbe32
  - `sg_2w6ebe43ma`: 9feb9c97e8c3c512f1c71a84f785b508
- **Then:** a `suggestions` read should list none open. Report what each changed.
- **Noted, not changed:** the accepted §10 P2 row compares only the real-base subset with the paper, because both mask readings agree there. That is an earlier decision and stays as it is.

#### Earlier (17 Nov): accept spec suggestion `sg_dw0p71umqb` (Dhanush: "accept the suggestion")
- **PR #34:** merged at 05:20; its check-in is cancelled.
- **The suggestion meant:** `sg_dw0p71umqb` (laid 05:05 UTC), the only one named in the last reply. In the CP4 row, "binary mIoU" becomes "mIoU with the DiffSeg30k paper's definition (edited-class IoU, background excluded, pooled over all P2 dev pixels; arXiv 2511.19111v2 §4.1, decided 17 Nov 2026)".
- **Call:** `update(ref = body 9bf55a78-0eb1, engine prose, container project a4c451f3-…, payload {"ops":[{"op":"decide","suggestId":"sg_dw0p71umqb","verdict":"accept","asOf":"18fb6a3e340788be86632eafecf13c1c"}]})`. Then a `sinceRev: 142` read confirms the row's new text.
- **Not touched:** the 6 cards laid on 16 Nov (`sg_h8f0jjas1r`, `sg_8d8c4m3bfk`, `sg_ezpdkfwb7t`, `sg_f1g44vqnj5`, `sg_9xxbl98rnt`, `sg_2w6ebe43ma`) stay open for Dhanush; mention them once.

#### Status (17 Nov, 05:07 UTC): PR #33 merged; PR #34 (PR D, DiffSeg30k definitions) open
- **arXiv reachable:** curl works through the proxy; WebFetch does not resolve.
- **DiffSeg30k paper** (arXiv 2511.19111v2, §4.1): the background class is excluded from mIoU and bF1, so its binary mIoU is the edited-class IoU. SegFormer's 0.951 (Table 4) is for the unseen Glide + Kolors pair, over all of its validation images, not the real-base subset; the "real-base" note in the gate table below was wrong.
- **Dhanush's decisions (17 Nov):**
  - G2 is the pooled edited-class IoU (`miou_diffseg30k`) ≥ 0.80; the two-class mean stays reported as `miou_two_class`.
  - The paper's 1% predicted-area image rule is reported alongside, outside the gate.
- **PR #34** (head `7828642`): the code, notebook 08 and the tests (407 pass), plus the published GenImage numbers checked against arXiv 2511.01293 Table 7 (all four match). It is subscribed, with a check-in `trig_0142yAADrd74txSix3ASZFeY` at 05:56.
- **Spec suggestion `sg_dw0p71umqb`:** in the CP4 row, "binary mIoU" → the DiffSeg30k definition. It waits for Dhanush to accept.
- **Next:**
  1. #34 goes green and Dhanush merges.
  2. Dhanush runs notebook 08.

#### Status (17 Nov, 04:47 UTC): PR #32 merged; PR #33 (PR C) green
- **PR #32:** merged at 04:30. Its check-in is cancelled.
- **PR #33** (threshold sweep), head `4cdc95e`, rebased on the merged main:
  - The first push failed the SonarCloud gate on 2 issues: a float `==` in notebook 08's dry-run check, and `diagnosis_pass` cognitive complexity of 17. Both are fixed in `4cdc95e`: the record building moved into helpers, and the check uses a tolerance.
  - Now SonarCloud passes with 0 new issues, and all 6 CI jobs (3.10, 3.12 and 3.13, in both workflows) are green.
  - Codex completed on `909d955` with no findings. There are no review threads.
  - Sandbox, before the push: 406 passed; ruff clean; audit ok; 08/09 dry runs passed.
- **On leaving plan mode:** update the PR #33 body to name the SonarCloud fixes and head `4cdc95e`. That is a description edit only, with no push.
- **Check-in:** `trig_0178LsDMEQxUEh2cNd9eBVut` at 05:27 UTC. Keep it; cancel it on merge.
- **Next, for Dhanush:**
  1. Merge #33.
  2. Run notebook 08 (L4, about 1–1.5 CU) and send `localization_diagnosis_seed42.json`.
  3. Allow arxiv.org, so the DiffSeg30k definitions can be checked first.

#### Status (17 Nov, 01:19 UTC): check-in `trig_01HW7BNrMJU48vy8CCPffDV5`
- **PR #32:** unchanged since 18:05 on 16 Nov.
  - Open, not merged; head `47024a3`; `mergeable_state: clean`.
  - CI and SonarCloud are green, and its one review thread is resolved.
  - Nothing is actionable; it waits on Dhanush to merge.
- **PR C:** committed locally as `fc18d6f` on `local/cp4-c`.
  - 406 tests pass; the notebook 08/09 dry runs pass; the audit is ok.
  - It is pushed and opened only after #32 merges.
- **Empty check-ins in a row:** 2 (19:04 and 01:18). On leaving plan mode, arm one more, about 4 h out. If that one is also empty, stop the check-ins and say so once; the merge event wakes the session anyway.
- **Still waiting on Dhanush:**
  - merge #32;
  - allow arxiv.org (the DiffSeg30k definitions are still unchecked).

#### Status (16 Nov, 20:42 UTC): resume after the usage-limit pause
- **PR #32, head `47024a3`:** CI green on every job, SonarCloud green, no open threads, `mergeable_state: clean`, not merged yet. The check-in `trig_0178HKFaeB2eo85m9TYe7hiV` has fired; nothing in it needs action.
- **PR C:** in progress on the local branch `local/cp4-c`, on top of `47024a3`. Uncommitted, but survived the restart.
  - Done:
    - `src/eviground/eval/thresholds.py`: `confusion_at`, `pixel_sweep`, `boundary_grid`, `image_sweep`, `best`, `diagnosis_sweeps`;
    - `tiled.py`: `boundary_counts` and `boundary_f1` split out of `mask_record` and `per_image`. Ruff is clean and `test_cp4_eval.py` passes (12).
  - Left to do:
    1. `runner.diagnosis_pass`: store `p_edited` per head on edited and real records, and `boundary_grid` per head on edited records.
    2. Notebook 08 via the scratchpad generator `make_nb0809.py`:
       - cell 6 calls `thresholds.diagnosis_sweeps(..., tile_bin=locdiag.tile_bin)` and draws the two sweep plots;
       - cell 7 writes `threshold_sweep`;
       - the dry run asserts the block exists.
    3. `tests/test_thresholds.py` with the 4 test groups above, and `docs/TESTING.md`.
    4. Full checks, then commit on `local/cp4-c`.
    5. Push only after #32 merges: rebase onto main, push to `claude/nice-curie-3tzxzr`, open PR C, subscribe, and arm a check-in.
- **arxiv.org:** still waiting on Dhanush to allow it; the definitions are not checked. PR C goes out without the check if it is still blocked, flagged in the PR. Any definition fix found later goes in a separate PR before notebook 08 runs.

#### Follow-up PR C (before notebook 08): validation-only threshold sweep (Dhanush, 16 Nov, 18:10)
##### Context
- **Dhanush's two asks before running notebook 08:**
  - Is a validation-only threshold sweep in the diagnosis? If not, add it in a small PR first.
  - Were binary mIoU and boundary F1 checked against the DiffSeg30k paper?
- **Answer 1: the sweep is not in the diagnosis.** Every metric uses a fixed 0.5: `mask_record(threshold=0.5)`, `TiledEvaluator(edit_threshold=0.5)`. There is no sweep in the repository.
- **Answer 2: the definitions are not checked.** arxiv.org was blocked at every earlier try. A re-test now was refused by this session's permission check before it reached the network, so its current state is unknown. Dhanush adds arxiv.org to the allowed domains, and I then read the paper and fold any correction into the same PR.

##### Design (no extra GPU pass for the pixel metrics)
- **Pixel threshold, from data already recorded:**
  - `mask_record` already keeps per-image 1,000-bin histograms of the scores of edited (`hist_pos`) and unedited (`hist_neg`) pixels.
  - For a threshold t = k/1000, the confusion counts are exact from them (up to float rounding at bin edges): tp = Σ hist_pos[k:], fn = Σ hist_pos[:k], fp = Σ hist_neg[k:], tn = Σ hist_neg[:k].
  - So pooled edited IoU, background IoU, binary mIoU and pixel F1, and per-image mean F1, come out at any grid threshold without re-running the model.
- **Boundary F1:** this needs the binary map, so on the CPU in `on_image` it is recomputed at a coarse grid of 0.1–0.9, step 0.1: `boundary_counts(prob, gt, t)` split out of `mask_record`. Cost is a few CPU minutes; it overlaps the GPU pass.
- **Image threshold (P(edited) ≥ τ):**
  - The diagnosis records gain `p_edited` per image and head; today only the label is kept.
  - Sweep τ over 0.05–0.95, step 0.05, for:
    - the edited-image accuracy on edited validation images;
    - the false-"edited" rate on real validation images, overall and by tile-count bin (the max-over-tiles effect).
- **New `src/eviground/eval/thresholds.py`:**
  - `confusion_at(hist_pos, hist_neg, k)`;
  - `pixel_sweep(records, head, grid)`: per threshold, IoU_e, IoU_b, mIoU, pooled F1, mean per-image F1, FP share, FN share;
  - `image_sweep(edited, real, head, grid)`;
  - `best(sweep, key="miou")`: the argmax with its value, beside the value at 0.5.
- **Both heads:** the model and the patch probe are swept on the same validation images. Each one's best threshold is reported beside its 0.5 value, so the comparison stays fair.
- **Reporting rule:**
  - The sweep is **diagnostic only**. All headline numbers and the gate stay at 0.5.
  - The validation-chosen thresholds are recorded as candidates. Whether the gate uses them is Dhanush's decision after the diagnosis; if yes, it becomes a spec suggestion.
  - The thresholds are chosen on validation (training editors) only, and no test image is read.
- **Notebook 08:**
  - Cell 5 keeps `p_edited` and the boundary grid.
  - Cell 6 adds the sweep summaries and two plots: mIoU and F1 against the pixel threshold; false-edited rate and edited accuracy against τ.
  - Cell 7 writes them into `localization_diagnosis_seed42.json` under `threshold_sweep`.
- **Cost:** the GPU time is unchanged. CPU boundary work adds about 2–5 min, so the estimate stays at about 1–1.5 CU.

##### Files
- New: `src/eviground/eval/thresholds.py` and `tests/test_thresholds.py`.
- Edited: `src/eviground/eval/tiled.py` (split out `boundary_counts`), `src/eviground/eval/runner.py` (`diagnosis_pass` keeps `p_edited` and the boundary grid), `src/eviground/eval/locdiag.py` (if summaries are shared), and `notebooks/08_localization_diagnosis.ipynb` via the generator `make_nb0809.py`.
- `docs/TESTING.md`: a new entry.
- If the DiffSeg30k paper's definitions differ (mIoU pooling, boundary tolerance or the boundary rule), the correction goes in the same PR, with a test.

##### Tests
- The histogram sweep equals direct thresholding of the probability map, on random maps at several thresholds; mIoU at k = 500 equals the existing `pooled` result.
- `boundary_counts` at 0.5 equals the boundary counts in `mask_record`.
- Image sweep on hand-made p_edited values: rates and bins worked out by hand.
- `best` picks the argmax and reports the value at 0.5.

##### Verification
- `ruff check src tests`, `pytest`, `repo_audit --history`, `EVIGROUND_DRY_RUN=1 pytest --nbmake` on notebooks 08 and 09.
- The `threshold_sweep` block is checked in the dry-run JSON.

##### Order
1. Dhanush merges #32 when CI is green.
2. Restart the branch from main.
3. Build PR C; check the definitions once arxiv.org is allowed.
4. Open PR C, watch it, and Dhanush merges.
5. Dhanush runs notebook 08.
6. Arm one safety-net check-in on #32 about 50 min out; the one at 18:09 has fired.

#### Status (16 Nov, 18:10 UTC): check-in on PR #32, head `47024a3`
- **Pushed:** `47024a3` (the Codex P2 boundary fix), on Dhanush's "push it". The Codex thread is resolved, and the PR body is updated (394 tests).
- **SonarCloud:** passed, 0 new issues.
- **CI:** 4 of 6 jobs green; 3.12 and 3.13 in the second workflow still running. There is nothing to fix.
- **Open review threads:** none.
- **Check-in:** `trig_01JJctajEX1yZHNNhFT8ayjG` has fired, which ends it. On leaving plan mode, arm one new safety-net check-in about 50 min out, in case the last CI jobs do not report.
- **Next:**
  1. When CI is green, Dhanush merges.
  2. Restart the branch from main.
  3. Dhanush runs notebook 08, and I report the diagnosis. P2 stays unscored.

#### Status (16 Nov, 17:53 UTC): PR #32 (PR B) green; one Codex P2 fix held locally
- **PR #32, head `784d8af`:** everything passes.
  - CI passes on 3.10, 3.12 and 3.13, in both workflows.
  - SonarCloud passes with 0 new issues; the 15 earlier issues are fixed in `784d8af`.
  - GitHub reports it as cleanly mergeable.
- **Codex P2, on `tiled.py:136`:** boundary F1 used 8 neighbours where the docstring says 4.
  - Fixed locally in `47024a3`, with a test (12 pass in `test_cp4_eval.py`; ruff clean). Not pushed, because a P2 does not start a push.
  - Replied on the thread. The image frame is kept as non-boundary, with the reason given.
- **Next step, either way:**
  - **(a) Push `47024a3` now (recommended):**
    1. Run the full checks again (ruff on src and tests, `pytest`, the repo audit, the 08/09 dry runs).
    2. Push to `claude/nice-curie-3tzxzr`.
    3. Resolve the Codex thread.
    4. Wait for green CI, then Dhanush merges. The localization diagnosis then runs with the corrected boundary F1.
  - **(b) Merge #32 as it is:** carry `47024a3` into the next PR. Notebook 08's boundary F1 would then use 8 neighbours. It is a reported metric only, not a gate.
- **Check-in:** `trig_01JJctajEX1yZHNNhFT8ayjG` fires at 18:09 UTC. Cancel it once the PR merges.
- **After the merge:** Dhanush runs notebook 08, and I report the diagnosis. P2 stays unscored.

#### Status (16 Nov, 17:03 UTC): PR #31 merged; next: open PR B
- **Done:** the check-in `trig_017qPc6jy8BDnUbqAgvfyCDj` is cancelled.
- **Not done:** the rebase did not run (the worker restarted). `local/cp4-b` is still at `db5b862`, on top of `004d14b`, with a clean tree.
- **Steps:**
  1. (done) Cancel the check-in.
  2. Fetch `origin/main` and rebase `local/cp4-b` (`db5b862`) onto it; #31's commits are already in main.
  3. Run ruff, `pytest`, the repo audit, and the dry runs of notebooks 08 and 09.
  4. Push to `claude/nice-curie-3tzxzr`, a fast-forward from merged history.
  5. Open PR B ("CP4 PR B: shared-trunk CLIP probes, tiled evaluator, localization diagnosis, P1 gate") and subscribe to it.
- **Dhanush can run notebook 07 now** (CPU), from the merged main.

#### Earlier status (16 Nov, 16:46 UTC)
- **PR #31 (PR A), head `004d14b`:** green on every check.
  - CI passes on 3.10, 3.12 and 3.13, both workflows.
  - SonarCloud passes with 0 new issues.
  - The Codex P1 finding (BR-Gen's `Au/Tp/Gt` layout) is fixed and resolved; no thread is open.
  - Waiting on Dhanush to merge.
- **PR B:** committed locally on `local/cp4-b` (`db5b862`, rebased on `004d14b`); tests and dry runs pass. Push and open it once #31 merges.
- **Check-ins:** `trig_017qPc6jy8BDnUbqAgvfyCDj` fires at 17:31 UTC. Cancel it on merge.
- **Waiting on Dhanush:**
  - accept or reject the 6 spec suggestions in the spec doc;
  - run notebook 07 after #31 merges;
  - allow arxiv.org, or paste the DiffSeg30k paper's metric definitions.

#### Context
- **CP3 passed** for both seed-42 models.
  - The record is in `docs/CHECKPOINTS.md` (PRs #29 and #30). Dhanush verified it on main (`1e42509`).
  - Best checkpoints: `runs/eviground_{unified,detection}_seed42/best.pt`.
- **Spec §9.1, CP4 row:**
  - Seed 42 of both models, each next to a CLIP linear probe trained on the same data:
    - P1 for the detection model;
    - P2 and P3 for the unified model.
  - Gate:
    - P1 mean accuracy over the 8 generators must be above the probe and above the GenImage ResNet-50 average of 72.1%;
    - P2 binary mIoU must be ≥ 0.80 on the held-out editors;
    - red flag: ≥ 98% on every unseen generator suggests leakage.
  - One fix only, run once; if CP4 still fails, narrow the claims.
- **Decided earlier (15 Nov):**
  - The gate is judged only on a frozen 20% development hold-out of P1 (per generator) and P2 (stratified by base).
  - If no fix is needed, the paper reports the full sets.
  - If the fix is used, the paper reports the remaining 80%, with baselines on the same 80%.
  - "Unseen" then means unseen in training.
- **Decided today (16 Nov):**
  1. **Tiling: full coverage.**
     - Stride 256, last tile aligned to the border, no 3-per-axis cap. A 1024² image takes 16 tiles.
     - Overlapping pixels take the mean of the tile probabilities, as `tiles.stitch` already does.
     - The image score is unchanged: P(real) and P(generated) are means over tiles, P(edited) is the maximum.
     - Tiles run in fixed-size batches, and the largest tile count is logged.
  2. **P3 (BR-Gen) only after the fix decision.**
     - Freeze the subset now, with its seed and file-list hash.
     - Check the loading and tiling path on a small sample without scoring a trained model.
     - In the CP4 row, "final model" means the model after the decision. It is evaluated on BR-Gen once per seed.
  3. **CLIP probe:**
     - the same pinned CLIP, frozen, no LoRA;
     - several crops per image with the same crop rule and augmentations as our models;
     - regularisation picked on in-distribution validation only;
     - a class-token probe, plus a patch probe trained on all three classes, with zero masks for real and generated images.
  4. **Harmonized P1:** compression only, with the GenImage training rule applied to the test files. No resizing and nothing skipped.

#### Definitions (spec card for Dhanush to accept)
- **Development hold-out:**
  - **P1:** a seeded 20% of each of the 16 GenImage validation folders (8 generators × real/generated).
  - **P2:** a seeded 20% of `test_P2`, stratified by `base_type` (real / AI). That is about 20,000 P1 images and about 487 P2 images.
  - **Seed:** 42 with the salt `cp4_dev_v1`.
  - **Duplicates:** images with identical pixel SHA-256 always land on the same side. GenImage repeats some ImageNet real images across folders.
  - **Freezing:** the sorted uid list and its SHA-256 go to Drive `runs/checkpoints/cp4_dev_split.json`; the seed, counts and hash go into the card.
- **P1 score:**
  - 1 − P(real), with P(real) the mean over tiles, called generated at ≥ 0.5.
  - Accuracy per generator is over its real and generated dev images, which are balanced by construction. The P1 mean is over the 8 generators.
  - AP per generator is reported too.
  - The same rule applies to the unified model's second row.
- **Harmonized P1:**
  - `harmonize.plan_image` is applied to the test rows with `min_side=None`.
  - Generated PNGs are compressed with the GenImage-real quality distribution measured in CP1, seeded by uid. The distribution is read from `cp1_data_integrity.json` via `QualityDistribution.from_dict`.
  - Real JPEGs are left alone.
- **P2 masks and metrics:**
  - Each mask is read with `diffseg_mask.edit_mask`, with the AI base read as 0, the same rule as in training.
  - **Binary mIoU:** (IoU of edited + IoU of background) / 2, from a confusion matrix pooled over all dev pixels. This is the DiffSeg30k paper's definition; I'll check it against the paper before coding.
  - **Also reported:**
    - pixel F1 and IoU, pooled and per image;
    - pixel AUC from a 1,000-bin histogram;
    - image accuracy and boundary F1 as the DiffSeg30k paper defines them (I'll check those definitions too);
    - the real-base subset;
    - Glide/Kolors pixels only, from the per-editor mask values.
- **CLIP probe:**
  - **Model and inputs:** the pinned `openai/clip-vit-large-patch14` (`32bd6428…`), no LoRA. Its input is M2's view: the 256 crop resized to 224 and CLIP-normalised.
  - **Training images:** the same shards and the same `ForensicDataset` epoch plans, crop rule and augmentation as the models, over 3 epochs:
    - detection: 3 × 16,000 crops;
    - unified: 3 × 24,000 crops.
  - **Class token:** `pooler_output`, the last layer's class token after the post-layernorm, 1,024 dimensions.
    - Probe: L2 logistic regression, binary for detection and 3-class for unified.
    - L2 strength from {1e-4 … 1e1}, chosen by validation AUC (binary for detection, macro for unified) on the fixed validation crops.
  - **Patch probe:**
    - **Input:** the last layer's 256 patch tokens after the post-layernorm.
    - **Label:** a patch is positive if ≥ 50% of its 16 × 16 pixels in the 256 crop are edited. Real and generated crops are all negative.
    - **Training:** one linear layer, trained online in a single pass. Six weight decays are trained in parallel and chosen by validation per-image mask F1.
    - **At test time:** patch probabilities are upsampled bilinearly to the tile, then go through the same stitching and the same 0.5 threshold as the model.
- **"Final model" (CP4 row):** the training **configuration** after the CP4 decision: the CP3 configuration if no fix was used, otherwise the fixed one. It is trained per seed (42, 123, 2026), and each seed's model is scored once on BR-Gen.

#### Gate (judged on the dev splits only) — with Dhanush's changes of 16 Nov
| # | Criterion | Measured on | Model |
|---|---|---|---|
| G1 | P1 mean accuracy over 8 generators > 0.721 (the go/no-go bar) **and** > the detection probe's, on raw **and** on harmonized files | P1 dev, both versions | detection model vs. detection probe |
| G2 | P2 binary mIoU ≥ 0.80 | **all** P2 dev images. P2 is defined in §10 as every held-out-editor image, and the 0.80 bar is ours, set for that population. Real-base subset (where the 0.951 SegFormer comparison applies) and Glide/Kolors-only pixels reported | unified model (unified patch probe reported) |
| RF | Red flag: accuracy ≥ 0.98 on **every** unseen generator (the 7 other than SD v1.4), raw | P1 dev | detection model → stop and ask |
| — | Reported: unified model's P1 row, AP, both probes on both versions, P2 extra metrics, gap to SegFormer's 0.951 | | |
| — | **Published context:** the P1 mean shown beside current published GenImage SD v1.4-trained results, each number checked against its source before entry: ResNet-50 72.1 (GenImage repo, Table 3); NPR 88.6, FatFormer 88.9, Ojha et al. 73.3 (arXiv 2511.01293, Table 7). Context only: they are full-set numbers, ours is the dev split | | |
| — | **False "edited" calls** (P(edited) is a max over up to 16 tiles now): the unified model's false-edited rate on real images, by tile-count bin (1, 2–4, 5–9, 10–16). Measured on P1 dev real images, and on full-size in-distribution validation real images (COCO, DiffSeg30k real, SID-Set real, from the training pool's val split, not test sets) | | unified model |

- **Verdict:**
  - PASS if G1 and G2 hold and RF is not raised.
  - FAIL otherwise. Dhanush then chooses the one fix:
    - G1 failed: stronger JPEG and resize augmentation;
    - G2 failed: higher λ_seg, or LoRA on layers 16–23.
  - With the fix, only the affected model is retrained, seed 42 only, then gated again on the same dev split.
  - **There is no second fix.** A second failure is recorded with its numbers, and Dhanush decides how to report it (narrowed claims).

#### BR-Gen (P3): freeze now, score later
1. **Notebook 07, CPU runtime:**
   - Install `p7zip` and list the split archive `04_BR-Gen/BR-Gen_split.z01–z08` plus its `.zip`, without extracting any image.
   - Write `runs/checkpoints/brgen_listing.json`: folder structure, counts per category, image–mask pairing, file sizes. In the same session it also freezes the dev split (above).
2. **The subset:**
   - I read the listing and propose the subset: its size, its stratification by BR-Gen's own categories, and which editors overlap our training editors (that overlap is reported in the paper).
   - Dhanush approves.
   - The subset is frozen by seed and the SHA-256 of its sorted file list, in `runs/checkpoints/brgen_subset.json` and in the card.
3. **Sample check, no trained model scored:**
   - Extract about 20 subset images and masks to the local disk with 7z.
   - Check:
     - image and mask decoding;
     - mask-to-image alignment;
     - tile boxes and full coverage;
     - that stitching gives back an identity map;
     - timing per tile with an untrained model.
   - Write `brgen_sample_check.json`.

#### Code (two PRs, CPU-tested; GPU/data runs in notebooks)
**PR A — tiling, dev split, BR-Gen tools:**
- `src/eviground/data/tiles.py`: `tile_positions` with no cap (`max_per_axis=None` by default), plus a coverage assertion. `predict_tiled` runs fixed-size batches and returns the tile count.
- New `src/eviground/eval/devsplit.py`: `build_dev_split(manifest_rows, seed, salt, fraction)` with stratification, duplicate groups, a sorted list and SHA-256. Also `load_dev_split` and verification.
- New `src/eviground/data/brgen.py`: 7z listing parser, per-category counts, seeded stratified subset with hash, and extraction of named members.
- `notebooks/07_cp4_prep.ipynb`: dev split, BR-Gen listing, and later the subset freeze and sample check, behind a cell flag.
- Tests:
  - tiles: full coverage on 1024, 1000, 300, 256 and 128; overlap mean; batch size.
  - dev split: determinism, 20% per stratum, duplicates kept together, hash stable.
  - BR-Gen: parser on a fake listing; subset determinism.
- CI dry run of notebook 07 on the fake world, with a fake 7z listing.
- The spec card: CP4 row, §8 test-time rule, §10 P1 harmonized definition, the CLIP probe definition, the dev hold-out.

**PR B — evaluator, probes, CP4 notebook:**
- New `src/eviground/eval/testsets.py`:
  - P1 and P2 rows from the CP1 manifest, filtered to the dev split;
  - readers of raw and harmonized bytes;
  - P2 masks with per-editor values;
  - staging of the dev files to the local disk with parallel reads, reusing `download`'s staging pattern.
- New `src/eviground/eval/tiled.py`: tiled inference over a DataLoader for any model with the `forward` contract. It writes:
  - per-image probabilities;
  - streamed P2 metrics: pooled confusion matrix, per-image F1, AUC histogram, boundary F1, Glide/Kolors-pixel confusion;
  - per-image CSV rows.
- New `src/eviground/baselines/clip_probe.py`:
  - feature extraction over the shard datasets;
  - class-token logistic regression fitted with L-BFGS and an L2 grid;
  - the online patch probe with 6 parallel heads;
  - a `forward` wrapper that gives the same contract as `EviGround`, so it shares the tiled path.
- New `src/eviground/eval/cp4.py`: G1, G2, RF, the reported metrics and the verdict. Writes `runs/checkpoints/cp4_generalization_gate_seed42.json`.
- **Shared-trunk pass:**
  - **How it works:** model and probe run together. CLIP layers 0–19 run once, without LoRA and under no-grad. Layers 20–23 then run twice: once with LoRA for the model, and once with the adapters disabled for the probe.
  - **Test:** the probe's features from the shared pass (class token and patch tokens) must equal a plain frozen `CLIPVisionModel` forward on the same input. Exact equality is required in fp32 on the tiny CLIP, and the test also runs on the real CLIP in the CPU smoke run.
  - **Boundary:** the shared boundary is the first LoRA layer (`SemanticBranch.first_trainable`), read from the config, not hard-coded. If the "LoRA on layers 16–23" fix is used, the shared part shrinks to layers 0–15 and the saving falls. The test runs for both boundaries.
- `notebooks/08_cp4_gate.ipynb` (L4):
  1. set-up;
  2. stage the dev files;
  3. train or load the probes, cached on Drive;
  4. P1 dev: 4 rows (detection model, unified model, both probes) × raw and harmonized; real images are scored once, since they are the same in both;
  5. P2 dev: unified model and patch probe;
  6. the CP4 evaluation and its JSON;
  7. per-image CSVs in `runs/cp4/`.
- Tests:
  - harmonized test plans: small images not skipped, real images untouched;
  - P2 metrics on hand-made masks, including the Glide/Kolors-pixel split and boundary F1;
  - both probes reach high accuracy on separable synthetic features, and the L2 is chosen on validation;
  - `cp4.py` gives PASS, FAIL and red-flag cases from hand-made results;
  - the probe wrapper goes through the tiled path.
- CI dry run of notebook 08 on the fake world with the tiny CLIP. A real-CLIP CPU smoke run, not in CI.

#### Compute (estimates; notebook 08 measures them)
- **Tiles in P1 dev, per model and version:**
  - real about 500×375 → 4 tiles each: 10,000 images → 40,000 tiles;
  - generated: ADM, GLIDE, VQDM, BigGAN → 1 tile each; SD v1.4, SD v1.5, Wukong → 4; Midjourney 1024² → 16; about 40,000 tiles in all.
  - Raw: 80,000 tiles. Harmonized adds 40,000 (generated only).
  - Four rows: about 480,000 tile forwards. At about 110 tiles/s (CP2/CP3 validation speed): about **75 min**.
- **P2 dev:** about 487 images, ≤ 16 tiles each, × 2 → about **3 min**.
- **Probe features:** about 120,000 training crops plus validation, CLIP forward only → about **15 min**.
- **Staging the dev files from Drive:** about **10–20 min**. Not measured yet: this is the riskiest number.
- **Notebook 08 total:** about 2–2.5 h on an L4 ≈ **4–5 CU** at 1.94/h.
- **Notebook 07 (CPU):** under 0.5 CU.
- **Later, after the decision:** full-set reporting (P1 80,000 or 100,000 images, all of P2, BR-Gen subset) ≈ 10–12 CU, planned separately.

#### Budget to the end of the paper (balance 69.18 CU, at 1.94 CU/h on an L4)
- **Basis:**
  - Measured: seed-42 training 8.85 CU (CP3); about 110 tiles/s for evaluation (CP2/CP3 validation).
  - 1 CU ≈ 31 L4-minutes ≈ 200,000 tiles.
  - Everything not measured is a rough estimate; each notebook records the real cost.
  - CP3 seed 42 is already done and not counted.

| Item | Without savings | With savings | Saving |
|---|---|---|---|
| CP4: notebooks 07 (CPU) and 08 | 4.5 | 3.5 | probes share the frozen CLIP layers 0–19 with the model (one pass, two heads) |
| One fix, if needed (retrain one model, gate again) | 0–8 | 0–8 | — |
| Full-set reporting, seed 42 (P1 2 models + 2 probes, P2, P3 BR-Gen, P3b, P4) | 12.5 | 8.5 | shared trunk again; dev-split predictions reused if no fix (only the other 80% scored) |
| Training seeds 123 and 2026 | 17.5 | 17.5 | none: same schedule as seed 42 |
| Full-set evaluation, seeds 123 and 2026 | 14 | 8 | headline protocols (P1, P2, P3) on 3 seeds; unified-model P1 row, P3b and P4 on seed 42 only |
| P5 robustness | 7 | 3 | seed 42 only; detection model on the GenImage part, unified model on the DiffSeg30k part; 3 levels per perturbation |
| CP9 ablations (no F, no R, semantic only, trace only, no L_att: 5 unified retrains) | 33 | 17–20 | 3 most informative (semantic only, trace only, no L_att) at full schedule, or all at a shorter schedule against a matched full model |
| CP5/CP6/P6 explanations (Grad-CAM++, deletion/insertion, frozen LLM reports, ungrounded MLLM baseline, CC) | 30+ | 7–9 | batched generation (e.g. vLLM) instead of one-by-one; MLLM baseline on a fixed 500-image subset if needed |
| P7 Claims-Edit (spec estimate) | 3 | 3 | — |
| Contingency (re-runs, debugging, ~10%) | 12 | 7 | — |
| **Total** | **≈ 130–140** | **≈ 75–88** | |

- **Conclusion:** even with every saving, the paper needs about 5–18 CU more than the 69.18 available (corrected sum: 3.5 + 0–8 + 8.5 + 17.5 + 8 + 3 + 17–20 + 7–9 + 3 + 7).
- **Decision timing:** Dhanush decides how to close the gap after the CP4 result, which settles the 0–8 CU fix.
- **G2 risk (CP3 seed 42, R2):** validation binary mIoU was 0.661394 at the best epoch, on crops from the training editors. That is already below 0.80 on easier data, so G2 on the held-out editors is likely to fail. Expect the fix and its cost (≈ 8 CU for a unified retrain plus a second gate).
- **Ways to close the gap, for Dhanush to choose later:**
  - fewer ablations (2 instead of 3–5);
  - robustness on fewer generators;
  - skip the optional M7;
  - buy more compute units before CP9.
- **Commitment:** nothing beyond CP4 runs without Dhanush's go-ahead on this table.
- **Cheap work stays cheap:** staging, listings and harmonization run on CPU runtimes (about 0.08 CU/h).

#### Localization diagnosis before any P2 scoring (Dhanush, 16 Nov)
- **Rule:** P2 is **not** scored on the dev split yet. G1 and RF on P1 can run when they are ready.
- **The diagnosis comes first, on validation data only.** Dhanush then decides whether to improve localization before the gate or to narrow the claim.
- **Data:**
  - **Edited images:** the training pool's DiffSeg30k **validation** images (training editors only, 1,177 edited images), whole images from the shards, tiled with the new full-coverage rule.
  - **Real images:** the validation real images, for background marks.
  - No test image is read.
- **Model:** unified seed 42, `best.pt`.
- **Content:**
  1. **IoU split:** edited-class IoU and background IoU, pooled and per image. Pixel error is split into over-marking (false positives) and missing (false negatives).
  2. **IoU by edit size:** bins of the edited share of the image: < 1%, 1–5%, 5–15%, 15–40%, > 40%. Also per editor (the 6 training editors) and per base type (real / AI).
  3. **Resolution ceilings** (from the ground-truth masks only):
     - Each true mask is reduced to the 16 × 16 patch grid of each tile, majority per 16 × 16-pixel cell, then upsampled back. The mIoU of that against the true mask is the best any patch-level predictor can reach.
     - The same at the decoder's 64 × 64 (1/4) grid.
  4. **Training curves:** from `metrics.csv`, for validation and training-subset mask F1, binary mIoU and pooled IoU, plus real-crop marks, across all 20 epochs.
  5. **Full image vs crop:** whole-image validation mIoU next to CP3's crop value (0.661394).
  6. **Model vs patch probe:** the same validation images, the same tiling and threshold.
- **Output:**
  - Written by notebook 08 `08_localization_diagnosis.ipynb` (L4) to `runs/checkpoints/localization_diagnosis_seed42.json`;
  - per-image CSV rows;
  - plots.
- **Cost estimate:**
  - validation edited and real images about 2,000 × ≤ 16 tiles, model plus probe ≈ 40,000 tiles ≈ 0.2 CU;
  - patch-probe training ≈ 0.5 CU (needed for CP4 anyway, cached on Drive);
  - set-up and shard copy ≈ 0.3 CU;
  - **total ≈ 1–1.5 CU.**
  - The ceilings need no GPU.
- **Notebook renumbering:** the CP4 gate becomes notebook 09. It runs G1 and RF on P1; P2 stays behind a flag until Dhanush decides.

#### Order
1. PR A → notebook 07: dev split frozen, BR-Gen listing. Then the subset proposal for Dhanush.
2. PR B (evaluator, probes, diagnosis and gate notebooks) → notebook 08, the localization diagnosis → Dhanush decides on localization.
3. Notebook 09: G1 and RF on P1 when ready. P2 only after Dhanush's decision. I record CP4 with exact numbers, and Dhanush decides PASS, or which fix.
3. After the decision: the full-set reporting plan, including BR-Gen once, then seeds 123 and 2026.

#### Verification before each PR
- `pytest`, ruff, the repo audit, the notebook dry runs in CI.
- The real-CLIP CPU smoke run of the probe and tiled paths.
- **Not testable here:** Drive staging speed, L4 throughput, the real metrics.
