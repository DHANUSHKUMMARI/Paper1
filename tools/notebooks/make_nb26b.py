"""Generator for ``notebooks/26b_ablation_trace_only.ipynb`` (Tranche 3: ablation 2's trace-only arm,
seed 42; L4 GPU).

Written on 23 Dec 2026 for the ANALYSIS_PLAN amendment of 23 Dec 2026, from notebook 26 (the
semantic-only arm) with only the arm, the file names and the caps changed.
``tests/test_notebook_generators.py`` checks that it writes the committed notebook byte for byte.
Change notebook 26b only here, then run ``python tools/notebooks/make_nb26b.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01  # noqa: E402  (the same clone / install cell)
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/26b_ablation_trace_only.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 26b · Tranche 3: ablation 2, trace-only (seed 42): training, then P1, P2 and P3, on an L4

**Run it only after Dhanush's go-ahead.** Tranche 3 was approved on 23 Dec 2026: **cap 11.4 CU by balance, counted from 62.33**, the same on every resume. It was marked "not run" on 16 Dec 2026 (budget) and approved after the ablation 2 (semantic-only) result was known: a post-hoc run, labelled so wherever it is reported. Defined, scored and decided in `docs/ANALYSIS_PLAN.md` (amendment of 23 Dec 2026), written before this notebook.

**The model.** `configs/ablation_trace_only.yaml` = `base.yaml` + `data.context_crop_share: 0.3333` + `model.branches: trace_only`: the full model's seed-42 configuration (`runs/eviground_ctx_unified_seed42`, notebook 11) with the semantic branch (CLIP and its LoRA), the RGB view and the fusion (and its gate) removed. Z = the trace tokens; the class head's class-token input is their mean; the decoder keeps its trace laterals. Seed 42, unified profile, the full schedule. The run folder is `runs/eviground_ablation_trace_only_unified_seed42`.

**What this session does:**
1. Checks the caps and the inputs: an L4, the balance typed in, the full model's Phase C blocks and per-image files (read only; their hashes are checked again at the end), the test tars equal to the main run's.
2. Trains (or resumes) the model with a **deadline**: training stops cleanly before this session's cap, saves `last.pt`, and the next session resumes from it.
3. Only when training has finished: the **P1, P2 and P3 blocks** with notebook 17's scoring code (`runner.p1_pass` raw and harmonized, `runner.diagnosis_pass`, `phasec.score`; tiling, threshold 0.5, L4 bf16, no probe). Each block checks the cap before it starts and scores in parts of 1,000 images; a part that would pass the deadline is not started, finished parts are kept on Drive, and the next session resumes. A block that has not finished writes nothing and stays PENDING.
4. Saves per-image rows: the P1 CSV, and integer TP / FP / FN / TN per image for P2 (all 2,434; the 1,948 outside the CP4 dev hold-out are selected later on the CPU, as for the full model) and P3. The paired comparison is made later on the CPU (the reporting PR), not here.

**Estimate** (by rate, 2.74 CU/h on an L4): training 8.4 at most (notebook 26's estimate; without CLIP the model is lighter, so it should be less), P1 1.2, P2 0.3, P3 0.45. If the blocks need a second session: + 0.7 setup, still inside the cap.

**If the session drops or stops, run all cells again** (type the balance first): training resumes from `last.pt`, finished blocks and parts are reused.

**Results** (send to Claude): `Paper 1/runs/phase_c/ablation_trace_only_s42.json`, the block files `block_ablation_trace_only_s42_p{1,2,3}.json`, the CSVs `p1_ablation_trace_only_s42.csv`, `counts_ablation_trace_only_s42_p2.csv`, `counts_ablation_trace_only_s42_p3.csv`, `training_health_ablation_trace_only_seed42.json`, `compute_ablation_trace_only.json`, and the balance Colab shows after the run."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
import csv, datetime, json, logging, shutil, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
import numpy as np, torch
from eviground.config import load_config
from eviground.data import harmonize, pack, testcache
from eviground.env import get_paths, session_info
from eviground.eval import cp3, cp4, phasec, rescore, runner, testsets
from eviground.utils import session

STEP = 'Tranche 3: ablation 2, trace-only, seed 42 (training, then P1, P2, P3)'
TRANCHE = 'Tranche 3 (23 Dec 2026)'
LABEL = 'ablation 2, trace-only (seed 42; post hoc, 23 Dec 2026)'
SEED, PROFILE = 42, 'unified'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
TRANCHE_BALANCE_START = 62.33  # Dhanush, 23 Dec 2026: the balance when Tranche 3 was approved; the same on every resume
TRANCHE_CAP = 11.4             # Dhanush, 23 Dec 2026
SESSION_CAP = 11.4             # Dhanush, 8 Dec 2026: per-session cap
GPU_CHOICE = 'L4'              # the full model's hardware (training and Phase C)
RATE = session.CU_RATES[GPU_CHOICE]   # 2.74 CU/h on an L4, measured (planning rate)
CU_PER_HOUR = 1.7              # notebook 11's compute.cu_per_hour (bookkeeping in the trainer's compute.json); kept
                               # so the run's config equals the full model's but for the switch
CONTEXT_SHARE = 0.3333         # in configs/ablation_trace_only.yaml; checked below
# by rate (2.74 CU/h): notebook 11's session (3.056 h, setup included); the main run's blocks on the L4
# (s42_p1 25.68 min, s42_p2 6.33 min, s42_p3 9.1 min), rounded up
EST = {'train': 8.4, 'ablation_trace_only_s42_p1': 1.2, 'ablation_trace_only_s42_p2': 0.3,
       'ablation_trace_only_s42_p3': 0.45}
RESERVE_CU = 0.3               # kept for the records and the release: training and the blocks stop before CAP - RESERVE_CU
CHUNK = 1000                   # images per saved part inside a block
PREFETCH = {'workers': 6, 'depth': 64}   # the main run's L4 setting
EST_CU = round(sum(EST.values()), 2)
T0 = time.time()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:   # fake world, fake shards, tiny CLIP, CPU
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_ablation_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = TRANCHE_BALANCE_START
    EST = dict.fromkeys(EST, 0.0)
    EST_CU, CHUNK = 0.0, 2
paths.ensure()
HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')
if DRY:   # the tiny debug model with the same two settings
    OVERRIDES = [f'model.semantic.cache_dir={HF_CACHE}', 'model.branches=trace_only',
                 f'data.context_crop_share={CONTEXT_SHARE}']
    cfg = load_config('debug', OVERRIDES)
else:     # notebook 11's overrides but the share, which the config holds
    OVERRIDES = [f'model.semantic.cache_dir={HF_CACHE}', f'compute.cu_per_hour={CU_PER_HOUR}']
    cfg = load_config('ablation_trace_only', OVERRIDES)
assert cfg.model.branches == 'trace_only', cfg.model.branches
assert abs(float(cfg.data.context_crop_share) - CONTEXT_SHARE) < 1e-9, cfg.data.context_crop_share
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
GPU_SETUP = phasec.gpu_setup(GPU_CHOICE, None)
AMP_DTYPE = runner.set_amp_dtype(GPU_SETUP['dtype'])
HARDWARE_LABEL = f'{GPU_CHOICE} {AMP_DTYPE}'   # the main run's label
RUN = paths.runs / f'eviground_ablation_trace_only_{PROFILE}_seed{SEED}'
BEST, SUMMARY, CONFIG_YAML = 'best.pt', 'summary.json', 'config.yaml'
CK = paths.runs / 'checkpoints'
QUALITY_FILE = CK / 'cp1_data_integrity.json'   # the harmonization table of P1 (notebook 17)
CACHE = paths.runs / 'cache' / 'tests'
OUT = paths.runs / 'phase_c'
PARTS = OUT / 'parts_ablation_trace_only'   # finished parts of a block, reused on resume
LOCAL = paths.local_data / 'ablation'
TARS = {'p1': 'p1_subset', 'p2': 'p2', 'p3': 'p3_brgen'}
TAG = f'ablation_trace_only_s{SEED}'
def block_name(kind):
    return f'{TAG}_{kind}'
CSV = {'p1': f'p1_{TAG}.csv', 'p2': f'counts_{TAG}_p2.csv', 'p3': f'counts_{TAG}_p3.csv'}
RESULT = OUT / f'{TAG}.json'
HEALTH = CK / f'training_health_ablation_trace_only_seed{SEED}.json'
COMPUTE_NAME = 'compute_ablation_trace_only.json'
CODE_PATHS = ('src', 'configs', 'notebooks/26b_ablation_trace_only.ipynb')
# the full model's seed 42 (ANALYSIS_PLAN correction of 15 Dec 2026): its Phase C blocks and per-image files, read only
FULL_CKPT_PREFIX = '48df4d47ee07'
FULL_CONFIG = paths.runs / f'eviground_ctx_unified_seed{SEED}' / CONFIG_YAML   # notebook 11's saved config
ALLOWED_DIFF = {'model.branches': ('<absent>', 'trace_only')}   # the only difference allowed (ANALYSIS_PLAN, 23 Dec 2026)
FULL_BLOCKS = {k: OUT / f'block_s{SEED}_{k}.json' for k in TARS}
FULL_ROWS = {'p1': OUT / f'p1_unified_s{SEED}_seed{SEED}.csv', 'p2': OUT / f'rescore_counts_s{SEED}_p2.csv',
             'p3': OUT / f'rescore_counts_s{SEED}_p3.csv'}
OUT.mkdir(parents=True, exist_ok=True); LOCAL.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| device', DEVICE, '|', HARDWARE_LABEL,
      '| run', RUN.name, '| estimate', EST_CU, 'CU by rate')"""

C03 = r"""# Cell 3: in the dry run, a fake world (shards, test tars, the full model's blocks); then the caps and the pre-flight
if DRY:
    from PIL import Image
    from eviground.data.cp1 import CP1Config, run_cp1
    from eviground.data.download import ensure_data
    from eviground.data.fake_cp1 import cp1_overrides, make_cp1_world
    sources = make_cp1_world(paths.datasets, paths.root.parent / 'fake_remote', coco_images=40)
    ensure_data('cp1', paths=paths, sources=sources, stage_local=True, overrides=cp1_overrides(40))
    _cp1 = CK / 'cp1'
    run_cp1(paths, CP1Config(workers=2, crops_per_class=60, blockiness_per_group=20,
                             base_unclear_max=0.2, diffseg_card_splits={'train': 18, 'validation': 12}),
            out_dir=_cp1, cache_dir=paths.cache / 'cp1', progress=None)
    pack.pack(_cp1 / 'manifest_cp1.csv.gz', paths.shards, free_bytes=10**12, margin=0,
              shard_bytes=200_000, sample_per_source=5, progress=None)
    rng = np.random.default_rng(0)
    SRC = paths.local_data / 'dry_src'
    def _png(name, arr):
        p = SRC / name; p.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(arr).save(p); return str(p)
    def _img(h=96, w=128):
        return (rng.random((h, w, 3)) * 255).astype(np.uint8)
    def _mask(h=96, w=128, v=255):
        m = np.zeros((h, w), np.uint8); m[h // 4:h // 2, w // 4:w // 2] = v; return m
    _rows = {t: [] for t in TARS.values()}
    for g in ('adm', 'midjourney'):   # notebook 17's fake P1 rows
        for lab in ('real', 'generated'):
            for i in range(2):
                uid = f'genimage_val/{g}/{lab}/{i}.png'
                _rows['p1_subset'].append({'uid': uid, 'source': 'genimage_val', 'label': lab, 'generator': g,
                                           'role': 'test_P1', 'path': _png(uid, _img())})
    for i in range(3):
        uid = f'diffseg30k/validation/{i}.png'
        _rows['p2'].append({'uid': uid, 'source': 'diffseg30k', 'label': 'edited', 'role': 'test_P2',
                            'base_type': 'real', 'mask_base': '', 'path': _png(uid, _img()),
                            'mask_path': _png(uid + '.mask.png', _mask(v=2))})
    uid = 'coco/val2017/000000000001.jpg'
    _rows['p2'].append({'uid': uid, 'source': 'coco', 'label': 'real', 'role': 'test_P2', 'path': _png(uid, _img())})
    for meth in ('LaMa', 'SDXL'):   # notebook 17e's fake P3 rows
        for i, srcset in enumerate(('ImageNet', 'COCO')):
            uid = f'BR-Gen/Forged/{meth}/Stuff/{srcset}/{i}_stuff.png'
            _rows['p3_brgen'].append({'uid': uid, 'source': 'brgen', 'label': 'edited', 'path': _png(uid, _img()),
                                      'mask_path': _png(f'BR-Gen/Mask/Stuff/{srcset}/{i}_stuff.png', _mask())})
    _build = paths.local_data / 'dry_build'
    for t, rs in _rows.items():
        testcache.publish(testcache.build(rs, t, _build), _build, CACHE, seed=SEED)
    QUALITY_FILE.parent.mkdir(parents=True, exist_ok=True)
    QUALITY_FILE.write_text(json.dumps({'result': {'quality_distribution_genimage_real': {'table': {'pairs': [[90, '4:2:0', 5]]}}}}))
    # stand-ins for the full model's Phase C files: the provenance the pre-flight checks, and the per-image files
    _tars = {t: json.loads(testcache.paths(CACHE, t)[1].read_text())['tar_sha256'] for t in TARS.values()}
    for k, f in FULL_BLOCKS.items():
        f.write_text(json.dumps({'_provenance': {'tars': _tars, 'hardware_label': HARDWARE_LABEL,
                                                 'checkpoints': {f'unified_s{SEED}': FULL_CKPT_PREFIX + '0' * 52}}}))
    for k, f in FULL_ROWS.items():
        f.write_text('uid\nx\n')
    # the full model's saved config: the ablation's resolved config without the switch
    from omegaconf import OmegaConf
    _full = OmegaConf.create(cfg)
    del _full.model['branches']
    FULL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(_full, FULL_CONFIG)
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == GPU_CHOICE, f'Tranche 3 runs on an L4 (the full model\'s hardware); the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
    assert cfg.model.semantic.revision and cfg.model.semantic.weights_sha256, 'the CLIP commit and weights hash are pinned in base.yaml'
# the caps: a block runs only if CU used in this session + its estimate <= CAP, i.e. both of
#   used + est <= SESSION_CAP,   (TRANCHE_BALANCE_START - CU_BALANCE_START) + used + est <= TRANCHE_CAP
TRANCHE_LEFT = phasec.session_cap(TRANCHE_CAP, TRANCHE_BALANCE_START, CU_BALANCE_START)   # refuses at 0
CAP = min(SESSION_CAP, TRANCHE_LEFT)
assert CAP <= CU_BALANCE_START, 'the cap is above the balance'
assert CAP > RESERVE_CU, f'cap {CAP} CU leaves nothing above the reserve {RESERVE_CU}: stop, nothing spent'
DEADLINE = T0 + (CAP - RESERVE_CU) / RATE * 3600   # training and the blocks stop cleanly before this
print(f'caps: session {SESSION_CAP} | tranche {TRANCHE_CAP} - spent ({TRANCHE_BALANCE_START} - {CU_BALANCE_START}) = '
      f'{TRANCHE_LEFT} | this session: {CAP} CU | stop by',
      datetime.datetime.fromtimestamp(DEADLINE, datetime.timezone.utc).strftime('%H:%M UTC'),
      f'(cap - reserve {RESERVE_CU} at {RATE} CU/h)')
NEEDED = {'shards (notebook 04)': paths.shards, 'P1 harmonization table (CP1)': QUALITY_FILE,
          'full model config (notebook 11)': FULL_CONFIG,
          **{f'full model block {k}': f for k, f in FULL_BLOCKS.items()},
          **{f'full model per-image rows {k}': f for k, f in FULL_ROWS.items()},
          **{f'tar {t}': testcache.paths(CACHE, t)[0] for t in TARS.values()}}
PREFLIGHT = session.preflight(
    {'notebook': '26b ablation 2, trace-only (Tranche 3)', 'gpu': GPU, 'label': LABEL, 'run folder': RUN,
     'config': 'ablation_trace_only', 'overrides': OVERRIDES, 'session cap (CU)': SESSION_CAP,
     'tranche cap (CU)': TRANCHE_CAP, 'tranche start balance': TRANCHE_BALANCE_START,
     'balance at start': CU_BALANCE_START, 'cap this session (CU)': CAP, 'blocks': list(EST), 'result file': RESULT},
    paths=NEEDED, est_cu=min(EST_CU, CAP), cu_left=CU_BALANCE_START)
for t in TARS.values():
    assert testcache.is_ready(CACHE, t), f'{t}: no verified tar on Drive (run notebook 16)'
TAR_SHA = {t: json.loads(testcache.paths(CACHE, t)[1].read_text())['tar_sha256'] for t in TARS.values()}
# paired with the full model's seed 42 on the same images: its blocks name the same tars and its checkpoint
FULL_PROV = {}
for k, f in FULL_BLOCKS.items():
    ref = json.loads(f.read_text())['_provenance']
    assert ref['tars'][TARS[k]] == TAR_SHA[TARS[k]], (f.name, 'the tar differs from the full model\'s')
    assert ref['checkpoints'][f'unified_s{SEED}'].startswith(FULL_CKPT_PREFIX), (f.name, 'not the full model\'s seed 42')
    assert ref.get('hardware_label') == HARDWARE_LABEL, (f.name, ref.get('hardware_label'))
    FULL_PROV[k] = {'checkpoint': ref['checkpoints'][f'unified_s{SEED}'], 'tar': ref['tars'][TARS[k]]}
FULL_FILES = [*FULL_BLOCKS.values(), *FULL_ROWS.values()]
FULL_SHA = {p.name: testcache.sha256_file(p) for p in FULL_FILES}   # checked again at the end: untouched
print('the full model\'s files (read only):', {k: v[:12] for k, v in FULL_SHA.items()})
print('tars = the full model\'s:', {k: v[:12] for k, v in TAR_SHA.items()})
# the config preflight, before any training (Dhanush, 15 Dec 2026): the full model's saved config against the
# ablation's resolved config (what the trainer saves); anything other than model.branches stops the notebook
import difflib
from omegaconf import OmegaConf
from eviground.config import flat_diff, require_only_diff
def config_check(full_path, ablation_cfg, what):
    full = OmegaConf.load(full_path)
    ours = OmegaConf.create(ablation_cfg)
    text = list(difflib.unified_diff(OmegaConf.to_yaml(full).splitlines(), OmegaConf.to_yaml(ours).splitlines(),
                                     'full model (seed 42)', what, lineterm='', n=1))
    print(f'config: full model vs {what}:'); print('\n'.join(text) or '  identical')
    print('differing keys:', flat_diff(full, ours))
    return require_only_diff(full, ours, ALLOWED_DIFF)   # ValueError: stop, nothing trained
if DRY:   # a config that differs in one more key stops
    _bad = OmegaConf.load(FULL_CONFIG)
    _bad.train.epochs = int(_bad.train.epochs) + 1
    try:
        require_only_diff(_bad, OmegaConf.create(cfg), ALLOWED_DIFF)
        raise AssertionError('the preflight did not stop on a second difference')
    except ValueError as e:
        print('dry run: a second difference stops the preflight:', str(e).splitlines()[-1])
CONFIG_DIFF = config_check(FULL_CONFIG, cfg, 'ablation (resolved)')
print('config preflight passed: only', list(CONFIG_DIFF), 'differs')"""

C04 = r"""# Cell 4: training (or its resume) with the deadline; skipped when the run has finished
from eviground.train.trainer import NonFiniteLoss, Trainer
SHARDS = paths.shards
done = pack.read_done(SHARDS)
assert done, f'no finished shards in {SHARDS}: run notebook 04 first'
TRAIN = {'status': None}
if (RUN / SUMMARY).is_file():
    TRAIN = {'status': 'finished earlier', 'summary': json.loads((RUN / SUMMARY).read_text())}
    print('training: finished earlier,', RUN.name)
else:
    _t = time.time()
    LOCAL_SHARDS = paths.local_data / 'shards'   # each read through the Drive mount costs ~0.25 s: train from a local copy
    print('staged:', pack.stage_shards(SHARDS, LOCAL_SHARDS, progress=print))
    INDEX_SHA256 = pack.file_sha256(LOCAL_SHARDS / 'index.parquet')
    if DRY:   # the deadline path first: a deadline already passed stops after one step, saves last.pt; then resumes
        _tr = Trainer(cfg, LOCAL_SHARDS, RUN, seed=SEED, profile=PROFILE, resume='auto')
        _tr.fit(deadline=time.time())
        assert _tr.stopped_at_deadline and (RUN / 'last.pt').is_file() and not (RUN / SUMMARY).exists()
        del _tr
    tr = Trainer(cfg, LOCAL_SHARDS, RUN, seed=SEED, profile=PROFILE, resume='auto', progress=True)
    print('training:', {'steps_per_epoch': tr.steps_per_epoch, 'epochs': tr.epochs,
                        'starting_at_global_step': tr.state['global_step'], 'epoch': tr.state['epoch']})
    try:
        summary = tr.fit(deadline=DEADLINE)
        TRAIN['status'] = 'stopped at the deadline' if tr.stopped_at_deadline else 'finished'
    except NonFiniteLoss as e:   # S1: last.pt and nonfinite.json are saved
        summary = tr.summary()
        TRAIN.update(status='stopped: non-finite loss', error=str(e))
    summary['session_training_minutes'] = round((time.time() - _t) / 60, 2)
    summary['index_sha256'] = INDEX_SHA256
    if TRAIN['status'] == 'finished':
        (RUN / SUMMARY).write_text(json.dumps(summary, indent=1, default=str))
    TRAIN['summary'] = summary
    del tr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
TRAINED = (RUN / SUMMARY).is_file()
print('training:', TRAIN['status'], {k: TRAIN['summary'].get(k) for k in ('best_epoch', 'best', 'stopped', 'stopped_at_deadline',
                                                                        'session_training_minutes')})
if not TRAINED:
    print('NOT FINISHED: no block runs in this session. Run cell 7 (records and release), then run the notebook again '
          'in a new session (type the balance first): training resumes from last.pt.')
# the run's own saved config, checked the same way
if (RUN / CONFIG_YAML).is_file():
    config_check(FULL_CONFIG, OmegaConf.load(RUN / CONFIG_YAML), 'ablation run (saved)')
# training health, descriptive: CP3's checks on this run; A1 (the overfit check) was not run for this variant
HEALTH_REPORT = None
if TRAINED:
    HEALTH_REPORT = cp3.evaluate_run(RUN, PROFILE, None)
    HEALTH_REPORT.setdefault('checks', {})['A1'] = {'status': 'not run', 'reason': 'not run for the ablation (descriptive report)'}
    HEALTH_REPORT.update({'step': f'training health, {LABEL}', 'descriptive': True, 'dry_run': DRY, 'run_folder': str(RUN),
                          'seed': SEED, 'config': 'ablation_trace_only', 'overrides': OVERRIDES, 'branch': BRANCH,
                          'summary': TRAIN.get('summary'),
                          'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')})
    cp3.write_report(HEALTH_REPORT, HEALTH)
    for name, c in HEALTH_REPORT.get('checks', {}).items():
        print(f'   {name:4} {c["status"]:13}', {k: v for k, v in c.items() if k != 'status'})"""

C05 = r"""# Cell 5: the scoring set-up (only after training): staged tars, the model, the provenance, the three blocks
STAGED, STAGE_MIN = {}, {}
def rows_of(name):
    if name not in STAGED:
        t = time.time()
        STAGED[name] = testcache.stage(CACHE, name, LOCAL)
        STAGE_MIN[name] = round((time.time() - t) / 60, 2)
        print(f'staged {name}: {len(STAGED[name])} rows in {STAGE_MIN[name]} min')
    return STAGED[name]

def fetched(tasks):   # items decoded (and harmonized) in background threads, in order
    return phasec.prefetch(tasks, **PREFETCH)

def write_csv(kind, rows, fields=None):
    with open(OUT / CSV[kind], 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields or sorted({k for r in rows for k in r}), extrasaction='raise')
        w.writeheader()
        w.writerows({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in rows)
    return CSV[kind]

FIELDS = {'p2': ['uid', 'base_type', 'label_pred', *rescore.COUNTS, *rescore.HELDOUT],   # notebook 17e's columns
          'p3': ['uid', 'method', 'region', 'source', 'source_id', 'cluster', 'label_pred', *rescore.COUNTS]}
LOG, RESULTS = {}, {}
if TRAINED:
    for t in TARS.values():
        rows_of(t)
    MODEL = runner.load_trained(cfg.model, RUN / BEST, DEVICE)
    assert not hasattr(MODEL, 'semantic') and not hasattr(MODEL, 'fusion'), 'not the trace-only model'
    MODEL_PARAMS = {'total': sum(p.numel() for p in MODEL.parameters()),
                    'trainable': sum(p.numel() for p in MODEL.parameters() if p.requires_grad)}   # Dhanush, 15 Dec 2026
    print('model parameters:', MODEL_PARAMS)
    PREDICT = runner.joint_predictor(MODEL, None, DEVICE)   # the model alone, no probe, as the main run's P2 / P3
    DIST = harmonize.QualityDistribution.from_dict(
        json.loads(QUALITY_FILE.read_text())['result']['quality_distribution_genimage_real']['table'])
    from eviground.data import tiles
    PROV = {
        'label': LABEL,
        'code': phasec.code_tree(REPO, CODE_PATHS),
        'checkpoint': testcache.sha256_file(RUN / BEST),
        'config': testcache.sha256_file(RUN / CONFIG_YAML),
        'full_model': FULL_PROV,
        'tars': TAR_SHA,
        'quality_table': testcache.sha256_file(QUALITY_FILE),
        'gpu': GPU_SETUP,
        'hardware_label': HARDWARE_LABEL,
        'prefetch': PREFETCH,
        'tile_batch': tiles.TILE_BATCH,
        'chunk': CHUNK,
    }
    print('provenance:', {k: (v if isinstance(v, str) else len(v) if hasattr(v, '__len__') else v) for k, v in PROV.items()})

def chunked(name, rows, score_chunk, clock=time.time):
    return phasec.chunked_score(name, rows, score_chunk, part_dir=PARTS, provenance=PROV, chunk=CHUNK,
                                deadline=DEADLINE, first_margin_s=0.0 if DRY else 600.0, clock=clock)

def p1_block(clock=time.time):
    # notebook 17's P1 path (raw: all images; harmonized: the generated ones, the raw real ones copied), no probe
    rows = rows_of(TARS['p1'])
    names = {'model': TAG}
    recs, stats = [], {}
    for version, rs in (('raw', rows), ('harmonized', [r for r in rows if r['label'] == 'generated'])):
        score = lambda part, v=version: runner.p1_pass(PREDICT, fetched(testsets.file_item_tasks(part, version=v, dist=DIST)),
                                                       DEVICE, names, v)
        r, stats[version] = chunked(f'p1_{version}', rs, score, clock)
        recs += r
    recs += [{**r, 'version': 'harmonized'} for r in recs if r['version'] == 'raw' and r['label'] == 'real']
    images = sum(s['images'] for s in stats.values())
    this = sum(s['images_this_session'] for s in stats.values())
    return {'label': LABEL, 'model_params': MODEL_PARAMS, 'table': cp4.p1_table(recs), 'false_edited_real': cp4.false_edited(recs, TAG),
            'stats': {'images': images, 'images_this_session': this, 'seconds': sum(s['seconds'] for s in stats.values()),
                      'tiles': sum(s['tiles'] for s in stats.values()), 'versions': stats},
            'csv': write_csv('p1', phasec.strip_hist(recs))}

def p2_block(clock=time.time):
    # notebook 17's P2 path (diagnosis_pass, no ceilings, no sweep); one row per edited image with its counts
    def score(part):
        d = runner.diagnosis_pass(PREDICT, fetched(testsets.file_item_tasks(part)), DEVICE, ceilings=False, sweep=False)
        return [{**r, '_set': 'edited'} for r in d['edited']] + [{**r, '_set': 'real'} for r in d['real']], d['stats']
    recs, stats = chunked('p2', rows_of(TARS['p2']), score, clock)
    edited = [r for r in recs if r['_set'] == 'edited']
    rows, summary = rescore.p2_rows(edited, 'model'), runner.p2_summary(edited, 'model')
    assert abs(rescore.pooled_iou(rows) - summary['all']['iou_edited']) <= rescore.TOLERANCE, 'the rows do not pool to the block'
    return {'label': LABEL, 'model_params': MODEL_PARAMS, 'p2': summary, 'real_images': sum(r['_set'] == 'real' for r in recs), 'stats': stats,
            'csv': write_csv('p2', rows, FIELDS['p2'])}

def p3_block(clock=time.time):
    # notebook 17's P3 path (phasec.score); one row per BR-Gen image with its counts and its source image
    recs, stats = chunked('p3', rows_of(TARS['p3']), lambda part: phasec.score(PREDICT, fetched(phasec.item_tasks(part)), DEVICE), clock)
    scored = [r for r in recs if 'mask' in r]
    rows, summary = rescore.p3_rows(scored), phasec.p3_summary(recs)
    assert abs(rescore.pooled_iou(rows) - summary['all']['iou_edited']) <= rescore.TOLERANCE, 'the rows do not pool to the block'
    return {'label': LABEL, 'model_params': MODEL_PARAMS, 'p3': summary, 'records_without_counts': len(recs) - len(scored), 'stats': stats,
            'csv': write_csv('p3', rows, FIELDS['p3'])}

BLOCKS = {'p1': p1_block, 'p2': p2_block, 'p3': p3_block}
def block(kind, fn=None):
    name = block_name(kind)
    try:
        RESULTS[name] = phasec.run_block(name, EST[name], fn or BLOCKS[kind], out_dir=OUT, log=LOG, t0=T0, cu_cap=CAP,
                                         rate=RATE, provenance=PROV)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    e = LOG['blocks'][name]
    print(name, e['status'], {x: e[x] for x in ('minutes', 'images_per_s', 'reason', 'error') if x in e})
    return RESULTS[name]"""

C06 = r"""# Cell 6: the blocks P1, P2, P3 (only after training has finished); each checks the cap and the deadline
if TRAINED:
    if DRY:   # the in-block deadline: P2 stops after one part (kept), writes nothing, then resumes in the "next session"
        _calls = {'n': 0}
        def _jumping_clock():   # after the first part the clock passes the deadline
            return time.time() + (10**7 if _calls['n'] else 0)
        _orig = runner.diagnosis_pass
        def _counted(*a, **k):
            _calls['n'] += 1
            return _orig(*a, **k)
        runner.diagnosis_pass = _counted
        try:
            assert block('p2', lambda: p2_block(_jumping_clock)) is None
        finally:
            runner.diagnosis_pass = _orig
        assert LOG['blocks'][block_name('p2')]['status'] == 'stopped', LOG
        assert len(list((PARTS / 'p2').glob('part_*.json'))) == 1
        assert not (OUT / f"block_{block_name('p2')}.json").exists() and not (OUT / CSV['p2']).exists()
        LOG.clear()   # as in the next session
    for kind in ('p1', 'p2', 'p3'):
        block(kind)
    for kind in ('p1', 'p2', 'p3'):
        r = RESULTS.get(block_name(kind))
        if not r:
            print(f'{block_name(kind)}: INCOMPLETE, its values stay PENDING; run the notebook again in a new session to resume')
        elif kind == 'p1':
            print('P1 mean accuracy (raw)', r['table'][TAG]['raw']['mean_acc'], '| harmonized', r['table'][TAG]['harmonized']['mean_acc'])
        elif kind == 'p2':
            print('P2 pooled edited IoU', r['p2']['all']['iou_edited'], '| F1', r['p2']['all'].get('f1_pooled'))
        else:
            print('P3 pooled edited IoU (unseen methods)', r['p3']['unseen_methods'].get('iou_edited'))
else:
    print('blocks: not run (training has not finished)')"""

C07 = r"""# Cell 7: the result file, the compute record (balance), then release the runtime
UNTOUCHED = {p.name: testcache.sha256_file(p) == FULL_SHA[p.name] for p in FULL_FILES}
assert all(UNTOUCHED.values()), f"the full model's files changed: {UNTOUCHED}"
DATA = {
    'step': STEP, 'label': LABEL, 'dry_run': DRY, 'branch': BRANCH, 'session': info, 'git_commit': info['git_commit'],
    'run_folder': str(RUN), 'config': 'ablation_trace_only', 'overrides': OVERRIDES, 'hardware_label': HARDWARE_LABEL,
    'caps': {'session_cap_cu': SESSION_CAP, 'tranche_cap_cu': TRANCHE_CAP, 'tranche_balance_start': TRANCHE_BALANCE_START,
             'balance_start': CU_BALANCE_START, 'cap_this_session_cu': CAP, 'reserve_cu': RESERVE_CU},
    'rate_cu_per_h': RATE, 'estimates': EST, 'training': {k: v for k, v in TRAIN.items() if k != 'summary'},
    'training_summary': TRAIN.get('summary'), 'trained': TRAINED,
    'health': {'file': HEALTH.name, 'checks': {k: v['status'] for k, v in HEALTH_REPORT.get('checks', {}).items()}} if HEALTH_REPORT else None,
    'config_preflight': {'full_config': FULL_CONFIG.name, 'full_config_sha256': testcache.sha256_file(FULL_CONFIG),
                         'differs_only_in': CONFIG_DIFF},
    'model_params': MODEL_PARAMS if TRAINED else None,
    'blocks': LOG.get('blocks', {}), 'stopped_at_cap': bool(LOG.get('stopped')),
    'full_model': {'files_sha256': FULL_SHA, 'untouched': UNTOUCHED, 'provenance': FULL_PROV},
    'staging_minutes': STAGE_MIN,
    'results': {k: {'csv': v.get('csv'), 'csv_sha256': v.get('csv_sha256'), 'block': f'block_{k}.json'}
                for k, v in RESULTS.items() if v},
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
}
RESULT.write_text(json.dumps(DATA, indent=1, default=phasec._json_default))
print('saved', RESULT.name, '| training', TRAIN['status'], '| blocks', {k: v['status'] for k, v in LOG.get('blocks', {}).items()})
COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'cap_cu_session': CAP, 'tranche': TRANCHE,
                                'tranche_cap_cu': TRANCHE_CAP, 'tranche_balance_start': TRANCHE_BALANCE_START,
                                'training': TRAIN['status'], 'blocks': {k: v['status'] for k, v in LOG.get('blocks', {}).items()}})
if DRY:
    assert TRAINED and TRAIN['status'] == 'finished', TRAIN
    assert HEALTH.is_file() and HEALTH_REPORT['checks']['A1']['status'] == 'not run'
    assert all(LOG['blocks'][block_name(k)]['status'] == 'done' for k in TARS), LOG
    assert RESULTS[block_name('p2')]['stats']['parts_reused'] == 1, RESULTS[block_name('p2')]['stats']   # kept from the stop
    p1 = RESULTS[block_name('p1')]
    assert p1['stats']['images'] == 8 + 4 and set(p1['table'][TAG]) == {'raw', 'harmonized'}, p1['stats']
    with open(OUT / CSV['p1'], newline='') as fh:
        _p1 = list(csv.DictReader(fh))
    assert len(_p1) == 8 + 4 + 4 and {r['head'] for r in _p1} == {TAG}, len(_p1)
    for kind in ('p2', 'p3'):
        with open(OUT / CSV[kind], newline='') as fh:
            _rows = list(csv.DictReader(fh))
        assert list(_rows[0]) == FIELDS[kind], list(_rows[0])
        assert all(str(int(r[k])) == r[k] for r in _rows for k in rescore.COUNTS), _rows
        assert len(_rows) == (3 if kind == 'p2' else 4), len(_rows)
    assert RESULTS[block_name('p2')]['real_images'] == 1
    from eviground.models.eviground import build_model
    _fresh = build_model(cfg.model)
    assert MODEL_PARAMS['trainable'] == MODEL_PARAMS['total'], MODEL_PARAMS   # no frozen CLIP: every parameter trains
    assert MODEL_PARAMS == {'total': sum(p.numel() for p in _fresh.parameters()),
                            'trainable': sum(p.numel() for p in _fresh.parameters() if p.requires_grad)}, MODEL_PARAMS
    assert all(RESULTS[block_name(k)]['model_params'] == MODEL_PARAMS for k in TARS)
    assert DATA['config_preflight']['differs_only_in'] == ALLOWED_DIFF
    _again = {}
    assert phasec.run_block(block_name('p3'), 0.0, lambda: {}, out_dir=OUT, log=_again, t0=T0, cu_cap=CAP, rate=RATE,
                            provenance=PROV)
    assert _again['blocks'][block_name('p3')]['status'] == 'reused', _again
RELEASED = session.release(DRY)
if DRY:
    assert RELEASED == 'dry', RELEASED"""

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
    sys.exit(main(TARGET, CELLS, metadata=META))
