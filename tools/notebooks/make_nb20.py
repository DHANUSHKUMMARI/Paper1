"""Generator for ``notebooks/20_report.ipynb`` (tables, figures and RESULTS; CPU).

Rebuilt on 14 Dec 2026 from the committed notebook (the earlier generator was lost with a
container); ``tests/test_notebook_generators.py`` checks that it writes that notebook byte for
byte. Change notebook 20 only here, then run ``python tools/notebooks/make_nb20.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbgen import code, main, md  # noqa: E402

TARGET = "notebooks/20_report.ipynb"

C00 = r"""# 20 · Tables, figures and RESULTS (CPU runtime, 0 GPU)

**CPU runtime**, about 0.01 CU (estimate). It implements `docs/ANALYSIS_PLAN.md` section 5 (frozen 2 Dec 2026):

- every number is read from a file named in the **input registry** (`reporting/inputs.py`); Phase C blocks only through `reporting.registry` (one code hash, one hardware label). Nothing is globbed and nothing is typed by hand;
- a missing input or key is written `\PENDING{file}`; every row carries `split`, `version` and `hardware`, plus its source file, key and SHA-256;
- the failed 1 Dec T4 gate appears only in its own table, **"T4 gate attempt (not used for results)"**.

Outputs on Drive `Paper 1/runs/report/`: `tables/*.csv|.tex`, `figures/*.png|.pdf`, `RESULTS.md`. The notebook never commits: `RESULTS.md` goes into the repo by a docs PR.

It also writes the **ablation5** table (ANALYSIS_PLAN, 15 Dec 2026 clarification: the Holm family of 3 HR-GT comparisons, the descriptive rows and each variant's level, from notebook 18c's `runs/cp6/ablation5_seed42.json`; PENDING until notebook 18c has run), the **verifier** table (first pass vs final HR-GT, verdict vs region claims, rejections per rule from the notebook 18 log), the **risk-coverage** diagnostic (amendment of 7 Dec 2026) and the **efficiency** table (parameters, FLOPs per tile counted here on the CPU from the config and per P1 image from the P1 blocks, throughput and peak memory from the Phase C `timings` block; baseline parameters and FLOPs from notebook 20b; per baseline block, images per second this session, "not measured (resumed run)" when its sessions cannot be told apart). Every figure also writes the exact rows it plots as a CSV beside it.

Tranche 1 baselines (ANALYSIS_PLAN amendment of 14 Dec 2026; reporting only, no gate): the **baselines** table (NPR and AIDE on P1 harmonized and P4, TruFor on P2, P3 and P3b, released weights, each with its 95% bootstrap CI, then ours − baseline on the same images with a paired 95% CI; pixel AUCs "not paired") and the **adapter_checks** table (fidelity checks, not results). Each baseline block counts only if its per-image CSV (and TruFor's per-image log) reproduces it; otherwise PENDING.

Our P4, P5 and CC (ANALYSIS_PLAN amendment of 16 Dec 2026): the **p4_ours**, **p5_robustness** (the 13 pre-registered conditions, descriptive) and **cc** tables, read from the Phase C main-run blocks `block_p4.json`, `block_p5_det.json`, `block_p5_uni.json` and `block_cc.json` and their CSVs, which must reproduce each block exactly (else PENDING). The **published** table lists SIDA's SID-Set numbers and both models' sizes as printed in their papers (table and page; never tested). In the claims matrix, the first Claims-Edit build's P7 metrics read NOT RUN (amendment of 15 Dec 2026); once the rebuild's tables below are written, that row is relabelled as the first build and the rebuild's rows follow it.

Ablations and post hoc baselines (17 Dec 2026): the **ablation2** table (notebook 26's blocks paired with the full model's seed 42; Holm family of 5), the **ablation4** table (notebook 27's L4 token-deletion rerun: mean AUC per order, paired 95% CIs alpha - Grad-CAM++ and alpha - decoder, alpha's EPG / randomization; descriptive) and the **p5_baselines** table (notebook 28, post hoc: NPR and AIDE accuracy and AP per P5 condition; a condition a model could not score is a gap with its reason; when a block raised, the P5 GenImage images' sizes are counted from the P1 test-set tar's headers, read-only). The efficiency table adds NPR and AIDE peak GPU memory from notebook 28, with the difference in method stated in its caption.

The Claims-Edit rebuild (C4; ANALYSIS_PLAN amendment of 23 Dec 2026): the **p7_generation** table (notebook 19b: the drop rule, the tar, the screen's sensitivity count), **p7_scoring** (notebook 33, L4: ACC, the confusion counts, pixel F1 and IoU, CC) and **p7_reports** (notebook 34, T4: the first pass's GR and HR-E, then HR-GT and verdict accuracy for the grounded report, the first pass and the template), all read from the result files as written. The claims matrix gains the rebuild's drop rule and its ACC, pixel F1, HR-GT and CC. The **multiregion** table (notebook 32, post hoc, descriptive) counts the masked P6 images with two or more edited regions and, on its seeded sample of 30, the regions the predicted edit regions cover.

**Result** (send to Claude): `Paper 1/runs/report/RESULTS.md`."""

C01 = r"""# Cell 1: mount Drive, get the code, install it and the reporting requirements
import os, subprocess, sys

DRY = os.environ.get('EVIGROUND_DRY_RUN') == '1'   # CI / local test: fake sources, temp folders
REPO_URL = 'github.com/DHANUSHKUMMARI/Paper1.git'
BRANCH = 'main'                                    # 'claude/nice-curie-3tzxzr' before the merge

if DRY:
    REPO = os.path.abspath('..' if os.path.basename(os.getcwd()) == 'notebooks' else '.')
else:
    from google.colab import drive, userdata
    drive.mount('/content/drive')
    REPO = '/content/Paper1'
    if not os.path.exists(REPO):
        try:
            tok = userdata.get('GITHUB_TOKEN')       # never printed
        except Exception:
            tok = None
        url = f'https://{tok}@{REPO_URL}' if tok else f'https://{REPO_URL}'
        r = subprocess.run(['git', 'clone', '--depth', '1', '--branch', BRANCH, url, REPO],
                           capture_output=True, text=True)
        if r.returncode != 0:                        # stderr is not shown: it can contain the URL
            raise RuntimeError('git clone failed: check GITHUB_TOKEN (Secrets panel) and BRANCH')
        subprocess.run(['git', '-C', REPO, 'remote', 'set-url', 'origin', f'https://{REPO_URL}'],
                       check=True)
    else:
        subprocess.run(['git', '-C', REPO, 'pull', '--ff-only'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', REPO], check=True)
    # reporting only: statsmodels and krippendorff (never installed by notebooks 17-19)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r',
                    os.path.join(REPO, 'reporting', 'requirements.txt')], check=True)
    # Colab ships torchao 0.10; peft refuses a torchao older than 0.16 with an ImportError when it
    # adds the LoRA layers, although EviGround never uses torchao: remove an old one.
    import importlib, importlib.metadata as _md
    from packaging.version import Version
    try:
        if Version(_md.version('torchao')) < Version('0.16.0'):
            subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=True)
            importlib.invalidate_caches()
    except _md.PackageNotFoundError:
        pass

sys.path.insert(0, os.path.join(REPO, 'src'))
# Re-running in a runtime that already imported eviground would keep the OLD code in memory
# although git pulled the new one: drop it so the next import reads the files on disk.
for _name in [m for m in sys.modules if m == 'eviground' or m.startswith('eviground.')]:
    del sys.modules[_name]
# the top-level reporting/ package lives at the repo root (outside the Phase C code hash)
sys.path.insert(0, REPO)
for _name in [m for m in sys.modules if m == 'reporting' or m.startswith('reporting.')]:
    del sys.modules[_name]
import reporting
assert os.path.realpath(os.path.dirname(reporting.__file__)) == os.path.realpath(os.path.join(REPO, 'reporting')), (
    f'reporting imported from {reporting.__file__}, not from {REPO}')
print('repo:', REPO, '| branch:', BRANCH, '| dry run:', DRY)"""

C02 = r"""# Cell 2: settings
import datetime, json, math, shutil, tempfile, time
from pathlib import Path
from eviground.env import get_paths, session_info
from eviground.utils import session
from reporting import ablation2, ablation2_trace, ablation4, baselines, baselines_raw, efficiency, errors, fake, figures, imagesize, inputs, locref, p2rest, phase_c_stats, published, r2, r3, registry, results_md, robustness, tables

T0 = time.time()
info = session_info(cu_per_hour=session.CU_RATES['cpu'])
paths = get_paths()
N_BOOT = 10_000
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_report_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    N_BOOT = 200
paths.ensure()
ROOT = paths.root                       # Drive "Paper 1/": the registry paths are relative to it
OUT = paths.runs / 'report'
TABLES, FIGURES = OUT / 'tables', OUT / 'figures'
for d in (TABLES, FIGURES):
    d.mkdir(parents=True, exist_ok=True)
print('inputs under', ROOT)
for name, rel in inputs.FILES.items():
    print(f'  {name:20s} {rel}')"""

C03 = r"""# Cell 3: in the dry run, a fake Drive with every registry input (one deleted: it must become PENDING)
if DRY:
    fake.write(ROOT, skip=('cp8_generation',))
    (paths.runs / 'phase_c').mkdir(parents=True, exist_ok=True)
    (paths.runs / 'phase_c' / 'block_s42_p1.json').write_text(json.dumps(        # never named: never read
        {'table': {'unified_s42': {'raw': {'mean_acc': 0.99}}}, '_provenance': {'code': {'src': 'x'}, 'hardware_label': 'T4 fp16, parity failed'}}))"""

C04 = r"""# Cell 4: FLOPs per 256 x 256 tile and parameters (CPU; the architecture only, so no checkpoint is loaded)
from eviground.config import load_config
from eviground.models.eviground import build_model
CONFIG = 'debug' if DRY else 'base'      # unified and detection models: the same network
# Hugging Face cache on the local disk, as in notebooks 05/06: Drive cannot hold HF's symlinks
HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')
_cfg = load_config(CONFIG, [f"model.semantic.cache_dir={HF_CACHE}"])
_rec = efficiency.count(build_model(_cfg.model))
FLOPS_FILE = efficiency.write(inputs.path(ROOT, 'efficiency_flops'), {m: dict(_rec) for m in tables.EFF_MODELS},
                              {'config': CONFIG, 'note': 'unified and detection models share one network', 'git_commit': info['git_commit']})
print(f"{_rec['gflops_per_tile']:.3f} GFLOPs per tile, {_rec['params_total']:,} parameters ({_rec['params_trainable']:,} trainable) ->", FLOPS_FILE)"""

C05 = r"""# Cell 5: read the inputs and build every table
SRCS = inputs.load_all(ROOT)
for name, s in SRCS.items():
    print(f'{name:20s}', 'PENDING (' + s['why'] + ')' if registry.is_pending(s) else f"{s['sha256'][:12]}  {s['hardware']}")
ALL = {name: build(SRCS) for name, build in tables.BUILDERS.items()}
PHASE_C = phase_c_stats.run(paths.runs / 'phase_c', n_boot=N_BOOT)
ALL['phase_c_test'] = tables.phase_c(PHASE_C)
ALL['risk_coverage'] = tables.risk_coverage(PHASE_C)
ALL['detection_seeds'] = tables.detection_seeds(PHASE_C)   # Tranche 1 seeds (amendment of 8 Dec 2026)
# Tranche 1 baselines (amendment of 14 Dec 2026): our rows only where PHASE_C accepted them
PHASE_C['baselines'] = baselines.run(paths.runs / 'phase_c', PHASE_C, n_boot=N_BOOT)
# our P4, P5 and CC from the Phase C main run (amendment of 16 Dec 2026: P5 as pre-registered, descriptive)
PHASE_C['robustness'] = robustness.run(paths.runs / 'phase_c', PHASE_C, n_boot=N_BOOT)
# ablation 2, semantic-only (Tranche 2 amendment of 15 Dec 2026): Holm family of 5, paired with seed 42
PHASE_C['ablation2'] = ablation2.run(paths.runs / 'phase_c', PHASE_C, n_boot=N_BOOT)
# P2 on the other 80% (ANALYSIS_PLAN amendment of 23 Dec 2026): the 1,948 images outside the frozen CP4 dev
# hold-out, from the same hashed per-image counts; the dev list's hash must be the tagged one
PHASE_C['p2_rest'] = p2rest.run(paths.runs / 'phase_c', PHASE_C, paths.runs / 'checkpoints', n_boot=N_BOOT)
# post-hoc runs of 23 Dec 2026 (ANALYSIS_PLAN amendment of that date): T3, ablation 2's trace-only arm (notebook 26b;
# its own Holm family, P2 on the 1,948), and R1, NPR / AIDE on raw P1 (notebook 24c; descriptive)
PHASE_C['ablation2_trace'] = ablation2_trace.run(paths.runs / 'phase_c', PHASE_C, paths.runs / 'checkpoints', n_boot=N_BOOT)
PHASE_C['baselines_raw'] = baselines_raw.run(paths.runs / 'phase_c', PHASE_C, n_boot=N_BOOT)
# R2 (post hoc, same amendment): DeepLab v3+ trained by us on our split (notebook 30); descriptive, like TruFor;
# P2 on the 1,948 (main) and all 2,434 (secondary), P3 all and unseen methods
_ours = PHASE_C['p2_rest']['ours']
_ours42 = _ours if registry.is_pending(_ours) else _ours.get(42)
PHASE_C['r2'] = r2.run(paths.runs / 'phase_c', PHASE_C, paths.runs / 'checkpoints', _ours42, n_boot=N_BOOT)
# R3 (post hoc, 25 Dec 2026): SIDA-7B on our images (notebooks 35 / 35b, runs/r3); descriptive; P3 all and unseen
# editors, P2 on the 1,948, gated (main) and mask always, paired with our seed-42 rows as the Phase C checks accepted them
PHASE_C['r3'] = r3.run(paths.runs / 'r3', baselines.ours_rescore(paths.runs / 'phase_c', PHASE_C, 'p2'),
                       baselines.ours_rescore(paths.runs / 'phase_c', PHASE_C, 'p3'), n_boot=N_BOOT)
# error breakdown, ours and DeepLab v3+ (descriptive; Dhanush, 24 Dec 2026): P2 by base type and edited share,
# P3 by method and region; stored pixel AUCs only (no new inference)
PHASE_C['errors'] = errors.run(paths.runs / 'phase_c', PHASE_C, paths.runs / 'checkpoints', n_boot=N_BOOT)
# localization references after the r14 review (post hoc, ANALYSIS_PLAN 29 Dec 2026): mark-every-pixel IoU, pooled MCC,
# BR-Gen region / source splits, DiffSeg30k held-out-editor pixels; saved counts only (descriptive, no tests)
PHASE_C['locref'] = locref.run(paths.runs / 'phase_c', PHASE_C, paths.runs / 'checkpoints', paths.runs / 'r3',
                               expected_dev=None if DRY else p2rest.DEV_SHA256,
                               sizes=None if DRY else (p2rest.P2_ALL, p2rest.P2_DEV, p2rest.P2_REST), n_boot=N_BOOT)
for name, build in tables.STATS_BUILDERS.items():
    ALL[name] = build(PHASE_C)
ALL['efficiency'] = tables.efficiency(SRCS, PHASE_C)
ALL['published'] = published.rows()   # FakeShield / SIDA as printed in their papers (no file; never tested)
# ablation 4 (notebook 27, L4; descriptive) and NPR / AIDE under P5 (notebook 28, post hoc)
ABL4 = ablation4.run(ROOT, SRCS['ablation4'], n_boot=N_BOOT)
ALL['ablation4'] = tables.ablation4(ABL4, SRCS['ablation4'])
ALL['p5_baselines'] = tables.p5_baselines(SRCS['p5_baselines'])
P5_SIZES = None   # a model's P5 block raised: count the P5 GenImage images' sizes (headers only, read-only)
if not registry.is_pending(SRCS['p5_baselines']) and any(
        b.get('status') == 'failed' for b in SRCS['p5_baselines']['data'].get('blocks', {}).values()):
    from eviground.data import testcache
    _sub = json.loads((paths.runs / 'checkpoints' / 'eval_subsets.json').read_text())['P5']['part_of']
    P5_SIZES = imagesize.small_images(*testcache.paths(paths.runs / 'cache' / 'tests', 'p1_subset'),
                                      sorted(u for u, p in _sub.items() if p == 'genimage'))
    print('P5 GenImage image sizes:', P5_SIZES)
RESUMED = tables.resumed_rows(PHASE_C)
print('efficiency rows from resumed runs:', ', '.join(RESUMED) or 'none')
tables.check_t4_isolated(ALL)          # the 1 Dec T4 gate and the P3b rerun never enter another table
for name, rows in ALL.items():
    print(f'{name:16s} {len(rows):4d} values, {len(tables.pending_rows(rows)):4d} PENDING')"""

C06 = r"""# Cell 6: write tables (CSV full precision + LaTeX), figures and RESULTS.md
CAPTIONS = {
    'data_integrity': 'CP1 data integrity: a metadata-only classifier (format, JPEG quality, crop size) on harmonized training crops; chance is 0.5.',
    'cp4_dev': 'CP4 gate on the dev split (L4): P1 20,000 images (per generator for the detection model), P2 486 images; validation diagnosis rows marked split val. Not test results.',
    'faithfulness': 'CP5 evidence faithfulness: validation and P6 (EPG ratio, token deletion, randomization rerun with Spearman).',
    'explanations': 'CP6 explanation quality on P6 and P6_mllm: first-pass GR and HR-E, HR-GT (all, verdict, region claims) and verdict accuracy.',
    'cp8_generation': 'Claims-Edit (P7) generation: kept pairs, drop rule, tar.',
    't4_gate_attempt': tables.T4_TITLE,
    'p3b_postfreeze': tables.P3B_TITLE + ': SID-Set validation (P3b), unified model seed 42, notebook 17d (4 Dec 2026); code hash differs from the main run.',
    'phase_c_test': 'Phase C test-set results (P1 with 95% bootstrap CI; seeds mean and std).',
    'ablation5': tables.ablation5_caption(SRCS['ablation5'], SRCS['cp6_analysis']),
    'verifier': 'CP6 verifier effect on the same images (flagged masks excluded): first pass vs final reports, HR-GT for all, verdict and region claims, verdict accuracy; first-pass rejections per rule and per rule and region kind (notebook 18 log).',
    'detection_seeds': 'Detection model, P1 test, seeds 42 / 123 / 2026 (ANALYSIS_PLAN amendment of 8 Dec 2026): per-seed 95% bootstrap CI (image unit) and mean +/- SD over seeds (training variance; never merged with the CIs). Seed 42 is from the Phase C main run (src 4030c72, notebook 17); seeds 123 and 2026 are from Tranche 1 (src 9dad736, notebook 23). The P1 scoring path, P1 tar and CLIP probe are the same in both. Reported, not gated: CP4 remains FAIL.',
    'risk_coverage': 'Diagnostic (amendment of 7 Dec 2026): P1 test selective accuracy vs coverage, ranked by confidence max(p, 1 - p), and AURC; model and its CLIP probe on the same images. The reported operating point stays full coverage at threshold 0.5.',
    'efficiency': 'Efficiency: parameters, FLOPs per 256 x 256 tile (2 FLOPs per multiply-add, torch FlopCounterMode) and per P1 image (FLOPs per tile x the P1 block\'s tiles / its images, per version), throughput and peak GPU memory (Phase C timings block, L4 bf16, batch 32). Baselines (released weights, whole image, L4 fp32): parameters and FLOPs of one forward pass counted on the CPU by notebook 20b with the same counter, on the input each adapter feeds the model (NPR: one 224 x 224 crop per image; AIDE: 5 views of 256 x 256 per image; TruFor runs on the whole image, so it is given at the stated inputs 512 x 512 and 1024 x 1024, not per P1 image); not counted: ' + efficiency.NOT_COUNTED + '. Images per second over the images finished in that session and its wall time; "not measured (resumed run)" when a resumed run\'s sessions cannot be told apart; Peak GPU memory: ' + tables.EFF_MEM_HOW + '. Rows from resumed runs: ' + (', '.join(RESUMED) or 'none') + '.',
    'baselines': 'Tranche 1 baselines (ANALYSIS_PLAN amendment of 14 Dec 2026), reporting only, no gate. NPR and AIDE: released SD v1.4 weights, not retrained (notebook 24, src ba53c62); TruFor: released weights, zero-shot (notebook 24b; P3 and P3b from runs 4 and 5, src 31e00a5; P2 rerun with per-image pixel counts on src 367964a, the same scoring code as P3 and P3b). Each baseline value has a 95% bootstrap CI (10,000 resamples, seed 42; P1 the image stratified by generator x label, P3 the BR-Gen source image, otherwise the image). Ours - baseline uses the same images for both (n scored / N shown; TruFor scored only images within its pixel limit) and our seed 42 models, the only seed with P1 harmonized and P4 for both: the detection model rows are like-for-like (trained on GenImage SD v1.4, as the baseline weights). Paired CIs are descriptive: no multiplicity correction, no tests. TruFor P2 is paired on image-level edited accuracy and pooled IoU and F1. Our P3b rows are the post-freeze rerun (notebook 17d). Pixel AUCs are not paired and not compared. Adapter fidelity checks are in the separate table adapter_checks.',
    'adapter_checks': tables.ADAPTER_TITLE + ': NPR (reference: the README at 781ced3) and AIDE (reference: ICLR 2025, Table 4, p. 8), released weights on a 1,000-image GenImage sample; reference mean and ours over the generators compared, difference in points, tolerance 5 points, pass, and the SHA-256 of the sorted sample uids. A check of the adapters, not a result.',
    'published': 'Published numbers of the large explainable models (RESEARCH_SPEC section 10), never tested: SIDA on its own SID-Set test split (arXiv:2412.04292v3, Tables 2-3, p. 7; percentages as printed) and the model sizes as stated (no parameter count is printed in either paper). FakeShield (arXiv:2410.02761v4) publishes no SID-Set result. Our SID-Set rows (P3b) use the validation split, so this is not a same-images comparison.',
    'p4_ours': 'Our models on P4 (Chameleon, 5,000 images; Phase C main run, seed 42, L4): accuracy with its 95% bootstrap CI (image unit, 10,000 resamples, seed 42), real and fake recall and AP as point values. Baselines on the same images: the baselines table.',
    'p5_robustness': 'P5 robustness as pre-registered (ANALYSIS_PLAN amendment of 16 Dec 2026; Phase C main run, 3 Dec 2026, seed 42, L4): the frozen P5 subset (detection model: 4,000 GenImage images; unified model: 500 DiffSeg30k held-out images) under JPEG quality 95 / 75 / 50, resize 0.5 / 0.75 / 1.5, Gaussian blur sigma 1 / 2 / 3 px and Gaussian noise sigma 5 / 10 / 20 (0-255 scale), one perturbation at a time. Descriptive: no tests. Accuracy and edited accuracy with 95% bootstrap CIs (image unit); AP and the pooled pixel metrics are point values (the main-run CSV keeps no per-image TP / FP / FN, so no pixel CI).',
    'ablation2': tables.ablation2_caption(PHASE_C.get('ablation2')),
    'p2_rest': 'P2 on the other 80% (ANALYSIS_PLAN amendment of 23 Dec 2026; RESEARCH_SPEC CP4 rule: once a fix is used, the paper reports the other 80%, with baselines on the same 80%): the 1,948 of the 2,434 P2 images outside the frozen CP4 dev hold-out (cp4_dev_split.json, dev SHA-256 as recorded in the tagged CP4 gate file), from the same hashed per-image counts and code as phase_c_test and baselines. Ours: pooled edited IoU and F1 per seed with 95% image bootstrap CIs (10,000 resamples, seed 42) and the mean and sample SD over seeds 42 / 123 / 2026; TruFor (released weights, zero-shot) and ours - TruFor paired on the same images. The full-set rows in phase_c_test and baselines are secondary.',
    'ablation2_rest': tables.ablation2_rest_caption(PHASE_C.get('p2_rest')),
    'ablation2_trace': tables.ablation2_trace_caption(PHASE_C.get('ablation2_trace')),
    'r2_deeplab': tables.r2_deeplab_caption(PHASE_C.get('r2')),
    'errors': tables.errors_caption(PHASE_C.get('errors')),
    'locref': tables.locref_caption(PHASE_C.get('locref')),
    'r3_sida': tables.r3_sida_caption(PHASE_C.get('r3')),
    'baselines_raw': 'R1, post hoc (ANALYSIS_PLAN amendment of 23 Dec 2026; notebook 24c, run 23 Dec 2026): NPR and AIDE with their released GenImage SD v1.4 weights, not retrained, on the raw files of the same 20,000 P1 images as the harmonized comparison. Mean accuracy over the eight generators with a 95% bootstrap CI (10,000 resamples, seed 42, image unit stratified by generator x label); ours - baseline paired on the same images for the detection-protocol model (like-for-like: trained on GenImage SD v1.4, on a 40,000 + 40,000 subset) and the unified model (seed 42; trained on more data). Descriptive: no tests. The rerun adapter checks passed (in the result file).',
    'ablation4': tables.ablation4_caption(ABL4),
    'p5_baselines': tables.p5_baselines_caption(SRCS['p5_baselines'], P5_SIZES),
    'p7_generation': 'Claims-Edit rebuild (C4; pre-registered 23 Dec 2026; notebook 19b): 150 photos from COCO train2017, edited with the pinned inpainting model; the drop rule (at most 15 of 150 pairs dropped), the frozen tar and the screen. The sensitivity count is reported, not a rule.',
    'p7_scoring': 'P7 on the Claims-Edit rebuild, part 1 (notebook 33, L4, bf16): the frozen unified model (seed 42) on 296 images (150 real photos, 146 edited copies). ACC and the confusion counts over all images; pixel F1, IoU and AUC pooled over the edited copies; CC on the cited regions (delta = 0.2), all and edited copies only. Point values as pre-registered; no tuning on the set.',
    'p7_reports': "P7 on the Claims-Edit rebuild, part 2 (notebook 34, T4): notebook 18's report pipeline unchanged (Qwen2.5-7B AWQ, the verifier with at most 2 retries, the template) on notebook 33's evidence. First pass: GR and HR-E against the evidence. HR-GT: claims contradicted by the real edit masks, for the grounded final report, the first pass without the verifier and the template; all images, the real photos and the edited copies. A report's verdict follows the detector, so verdict errors are the detector's. The image baseline was not run.",
    'multiregion': 'Multi-region check (post hoc, descriptive; notebook 32, CPU): masked P6 images with two or more edited regions (each at least 0.5% of the image), then a seeded sample of 30 (seed 42): a region counts as found when the predicted edit regions (E) cover at least half of it. No test, no interval.',
    'cc': 'Counterfactual consistency of the unified model (seed 42, Phase C main run): a cited region passes when blanking it lowers P(edited) by at least delta = 0.2; CC = passed / scored regions. The pre-registered row excludes the flagged SID-Set masks; the row with them is a sensitivity check. Point values and counts.',
}
OUTPUTS = {}
for name, rows in ALL.items():
    c = tables.write_csv(rows, TABLES / f'{name}.csv')
    t = tables.write_tex(rows, TABLES / f'{name}.tex', CAPTIONS[name])
    OUTPUTS[name] = f'`tables/{c.name}`, `tables/{t.name}`'
FIGS = {
    'explanations_hr_gt': figures.bars([r for r in ALL['explanations'] if r['row'].startswith('P6_mllm ') and r['version'] == 'flagged masks excluded'],
                                       ('hr_gt_verdict', 'hr_gt_region'), FIGURES, 'explanations_hr_gt', title='HR-GT on P6_mllm: verdict vs region claims'),
    'verifier_hr_gt': figures.bars([r for r in ALL['verifier'] if 'first pass' in r['row'] or 'final' in r['row']],
                                   ('hr_gt_verdict', 'hr_gt_region'), FIGURES, 'verifier_hr_gt', title='HR-GT, first pass vs final: verdict vs region claims'),
    'risk_coverage_p1': figures.risk_coverage([r for r in ALL['risk_coverage'] if r['version'] == 'raw'],
                                              FIGURES, 'risk_coverage_p1', title='P1 test, raw: selective accuracy vs coverage (diagnostic)'),
    'faithfulness_epg': figures.bars([r for r in ALL['faithfulness'] if r['row'].startswith('P6 ')],
                                     ('epg_ratio',), FIGURES, 'faithfulness_epg', title='EPG ratio (attribution in mask / mask area), P6'),
}
for k, v in FIGS.items():
    print(k, '->', v)
GENERATED = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds') + ', commit ' + str(info['git_commit'])
RESULTS = OUT / 'RESULTS.md'
RESULTS.write_text(results_md.render(ALL, OUTPUTS, GENERATED))
print('saved', RESULTS)"""

C07 = r"""# Cell 7: the compute record
COMPUTE = session.finish(OUT, T0, gpu='cpu', name='compute_report.json', extra={'git_commit': info['git_commit']})
if DRY:
    text = RESULTS.read_text()
    assert '\\PENDING{cp8\\_generation\\_seed42.json}' in (TABLES / 'cp8_generation.tex').read_text()
    assert all(r['source'] != 'runs/phase_c/block_s42_p1.json' for rows in ALL.values() for r in rows)
    assert SRCS['cp4_dev']['sha256'] in text
    assert {r['hardware'] for r in ALL['t4_gate_attempt']} == {'T4 fp16, parity failed'}
    assert {r['table'] for r in ALL['p3b_postfreeze']} == {tables.P3B_TITLE} and not tables.pending_rows(ALL['p3b_postfreeze'])
    assert tables.P3B_TITLE in text
    assert all(registry.is_pending(r['value']) for r in ALL['phase_c_test'])
    assert all(registry.is_pending(r['value']) for r in ALL['risk_coverage'])
    assert ALL['detection_seeds'] and all(registry.is_pending(r['value']) for r in ALL['detection_seeds'])
    assert not tables.pending_rows(ALL['verifier'])
    # the Claims-Edit rebuild and the multi-region check: every value read from the fake files
    for t, n in (('p7_generation', 10), ('p7_scoring', 24), ('p7_reports', 85), ('multiregion', 39)):
        assert len(ALL[t]) == n and not tables.pending_rows(ALL[t]), t
    assert 'CP8 Claims-Edit generation, first build' in text and 'P7 HR-GT, grounded reports on the Claims-Edit rebuild' in text
    assert 'P7 metrics on the first Claims-Edit build (not run' in text and '| C4 | P7 metrics on Claims-Edit (Phase C' not in text
    assert '## Notes for v2 (fixed wording' in text and 'never "lightweight"' in text   # fixed v2 notes
    assert ALL['ablation5'] and not tables.pending_rows(ALL['ablation5'])   # the fake notebook 18c file
    assert 'PENDING' not in CAPTIONS['ablation5'] and 'images per comparison: no_verifier' in CAPTIONS['ablation5']
    eff = {(r['row'], r['metric']): r['value'] for r in ALL['efficiency']}
    assert eff[('unified', 'flops_per_tile')] == _rec['flops_per_tile'] > 0
    assert registry.is_pending(eff[('NPR (P4)', 'images_per_s')]) and eff[('NPR (P4)', 'peak_gpu_memory_gb')] == tables.EFF_NOT_RECORDED
    assert eff[('NPR (per image: one 3 x 224 x 224 crop)', 'gflops_per_image')] > 0   # the fake notebook 20b file
    assert registry.is_pending(eff[('unified', 'gflops_per_image_p1')])                 # no Phase C P1 block in the dry run
    assert all('pending' in r for r in PHASE_C['baselines']['results'].values())   # no baseline blocks in the dry run
    assert all(registry.is_pending(r) for r in PHASE_C['robustness']['results'].values())   # no Phase C blocks in the dry run
    assert all(ALL[t] and all(registry.is_pending(r['value']) for r in ALL[t]) for t in ('p4_ours', 'p5_robustness', 'cc', 'ablation2'))
    assert registry.is_pending(PHASE_C['ablation2']['result']) and 'PENDING' in CAPTIONS['ablation2']
    # T3 and R1 (post hoc): no notebook 26b / 24c blocks in the dry run, so both stay PENDING
    assert registry.is_pending(PHASE_C['ablation2_trace']['result'])
    assert all('pending' in r for r in PHASE_C['baselines_raw']['results'].values())
    assert all(registry.is_pending(r['value']) for t in ('ablation2_trace', 'baselines_raw') for r in ALL[t])
    # R2 (post hoc): no notebook 30 blocks in the dry run, so every part stays PENDING
    assert all(registry.is_pending(r['value']) for r in ALL['r2_deeplab']) and '0.927' in CAPTIONS['r2_deeplab']
    assert all(registry.is_pending(r['value']) for r in ALL['errors']) and 'Missed = FN' in CAPTIONS['errors']
    # localization references (post hoc, 29 Dec 2026): PENDING in the dry run unless every input is in the fake world
    assert ALL['locref'] and 'mark_all_iou' in CAPTIONS['locref']
    # R3 (post hoc): no notebook 35 files in the dry run, so every part stays PENDING
    assert all(registry.is_pending(r['value']) for r in ALL['r3_sida']) and 'SDXL' in CAPTIONS['r3_sida']
    assert ALL['ablation4'] and not tables.pending_rows(ALL['ablation4'])   # the fake notebook 27 file and CSV
    assert 'PENDING' not in CAPTIONS['ablation4'] and 'mean L4 - T4' in CAPTIONS['ablation4']
    p5b = {(r['row'], r['metric']): r['value'] for r in ALL['p5_baselines']}
    assert math.isclose(p5b[('NPR resize_0.5', 'acc')], 0.75) and p5b[('AIDE resize_0.5', 'acc')] == tables.P5B_GAP
    assert P5_SIZES == {**P5_SIZES, 'images': 3, 'below': 1, 'smallest_hw': [48, 80]}, P5_SIZES
    assert 'AIDE resize_0.5: not computable (RuntimeError' in CAPTIONS['p5_baselines'] and '1 of 3 images' in CAPTIONS['p5_baselines']
    assert math.isclose(eff[('AIDE (notebook 28: 200 clean P1 images, batch 1, float32)', 'peak_gpu_memory_gb')], 3.804)
    assert registry.is_pending(eff[('TruFor (notebook 31: 200 P2 images, batch 1, float32)', 'peak_gpu_memory_gb')])   # no notebook 31 file
    assert 'batch 1, float32' in CAPTIONS['efficiency'] and 'notebook 31' in CAPTIONS['efficiency']
    assert ALL['published'] and not tables.pending_rows(ALL['published']) and 'published (no file)' in text
    assert ALL['baselines'] and all(registry.is_pending(r['value']) for r in ALL['adapter_checks'])
    assert tables.ADAPTER_TITLE in text and RESUMED == []
    for f in ('explanations_hr_gt', 'verifier_hr_gt', 'faithfulness_epg'):
        assert (FIGURES / f'{f}.csv').is_file(), f
RELEASED = session.release(DRY)"""

CELLS = [
    md("c00", C00),
    code("c01", C01),
    code("c02", C02),
    code("c03", C03),
    code("c04", C04),
    code("c05", C05),
    code("c06", C06),
    code("c07", C07),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS))
