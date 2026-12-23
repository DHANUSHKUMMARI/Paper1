"""Generator for ``notebooks/30_r2_deeplab.ipynb`` (post-hoc run R2, 23 Dec 2026: DeepLab v3+ trained
by us on our DiffSeg30k training split, then scored on P2 and P3; L4 GPU).

Defined in the ANALYSIS_PLAN amendment of 23 Dec 2026 (written before this notebook). The model,
the training rows, the recipe and the inference are in ``src/eviground/baselines/deeplab.py``; the
scoring reuses notebook 24b's per-image logs and count rows (``wholeimage.diagnosis_logged`` /
``score_logged``, ``rescore.p2_rows``). Change notebook 30 only here, then run
``python tools/notebooks/make_nb30.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01  # noqa: E402  (the same clone / install cell)
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/30_r2_deeplab.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 30 · Post-hoc run R2: DeepLab v3+ trained on our DiffSeg30k split, then P2 and P3, on an L4

**Run it only after Dhanush's go-ahead.** R2 was approved on 23 Dec 2026: **cap 15 CU by balance, counted from 62.33**, the same on every resume. Defined in `docs/ANALYSIS_PLAN.md` (amendment of 23 Dec 2026), written before this notebook. It is post hoc (decided after our localization results were known) and labelled so wherever it is reported.

**The baseline.** DeepLab v3+ with a ResNet-50 encoder (ImageNet weights at a pinned revision, hash checked), one logit: the DiffSeg30k paper's binary baseline (0.927 on the Glide + Kolors hold-out of its own split). Trained by us on **our** training split: the DiffSeg30k images our unified model trains on (edited by the six training editors, plus the unedited ones) and the COCO negatives, read from our shards. Recipe fixed before any run: 512 × 512 random crops with flip, BCE, SGD 0.01 (momentum 0.9, weight decay 5e-4, poly 0.9), batch 8, **20,000 iterations**, bf16, seed 42. The last iteration is the model: nothing is chosen on validation or test data.

**What this session does:**
1. Checks the caps and the inputs: an L4, the balance typed in, the shards (staged to the local disk), the P2 and P3 test tars (the main run's).
2. Trains (or resumes from `last.pt`) with a **deadline**: training stops cleanly before this session's cap and saves `last.pt` every 500 iterations and at the stop.
3. **Projection check** after the first 200 iterations of each session: the remaining iterations at the measured speed plus the scoring estimate, added to what R2 has already spent. **If that passes the 15 CU cap, training stops before going on, `last.pt` is kept, and nothing more runs until Dhanush decides.**
4. Only when training has finished: **P2** (all 2,434 images; the 1,948 outside the CP4 dev hold-out are selected later on the CPU, as for our model) and **P3** (6,000 BR-Gen images), with sliding 512 windows (stride 384) at full resolution, threshold 0.5. Each finished image is kept in a per-image log on Drive; a block stopped by the deadline resumes in the next session. One row per edited image with integer TP / FP / FN / TN (the columns of our `rescore_counts_s42_p2.csv`).

**Estimate** (2.74 CU/h on an L4): training is measured in the session (the projection check above); scoring P2 0.8 and P3 1.6; setup 0.5.

**If the session drops or stops, run all cells again** (type the balance first): training resumes from `last.pt`; finished images and blocks are reused.

**Results** (send to Claude): `Paper 1/runs/phase_c/r2_deeplab.json`, `block_r2_deeplab_p2.json`, `block_r2_deeplab_p3.json`, `r2_counts_deeplab_p2.csv`, `r2_deeplab_p3.csv`, `Paper 1/runs/r2_deeplab_seed42/training_log.json`, `compute_r2_deeplab.json`, and the balance Colab shows after the run."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
import csv, datetime, json, logging, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
if not DRY:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'segmentation-models-pytorch==0.5.0'], check=True)
import numpy as np, torch
from eviground.baselines import deeplab as dl, wholeimage
from eviground.data import pack, testcache
from eviground.data.datasets import ShardReader
from eviground.env import get_paths, session_info
from eviground.eval import phasec, rescore, runner, testsets
from eviground.utils import session

STEP = 'Post-hoc R2: DeepLab v3+ trained on our DiffSeg30k split, then P2 and P3'
LABEL = dl.LABEL
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
RUN_BALANCE_START = 62.33      # the balance when R2 was approved (Dhanush, 23 Dec 2026); the same on every resume
RUN_CAP = 15.0                 # Dhanush, 23 Dec 2026
SESSION_CAP = 11.4             # the per-session cap
RATE = 2.74                    # CU per hour on an L4, measured (planning rate)
EST = {'r2_deeplab_p2': 0.8, 'r2_deeplab_p3': 1.6}
SETUP_CU = 0.5
RESERVE_CU = 0.3               # kept for the records and the release
ITERATIONS, BATCH, CROP = dl.ITERATIONS, dl.BATCH, dl.CROP
CHECK_AFTER = 200              # the projection check, after this many iterations of a session
SAVE_EVERY = 500
WORKERS = 6
T0 = time.time()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:   # fake world, CPU, a few tiny iterations
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_r2_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = RUN_BALANCE_START
    EST = dict.fromkeys(EST, 0.0)
    SETUP_CU = 0.0
    ITERATIONS, BATCH, CROP, CHECK_AFTER, SAVE_EVERY, WORKERS = 6, 2, 64, 2, 2, 0
paths.ensure()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if not DRY:
    assert torch.cuda.is_available(), 'R2 needs a GPU runtime (L4)'
CACHE = paths.runs / 'cache' / 'tests'
OUT = paths.runs / 'phase_c'
RUN = paths.runs / 'r2_deeplab_seed42'
LAST, FINAL, TRAIN_LOG = RUN / 'last.pt', RUN / 'final.pt', RUN / 'training_log.json'
LOCAL = paths.local_data / 'r2'
TARS = {'p2': 'p2', 'p3': 'p3_brgen'}
RESULT = OUT / 'r2_deeplab.json'
COMPUTE_NAME = 'compute_r2_deeplab.json'
P2_CSV, P3_CSV = 'r2_counts_deeplab_p2.csv', 'r2_deeplab_p3.csv'
CODE_PATHS = ('src', 'configs', 'notebooks/30_r2_deeplab.ipynb')
RECIPE = {**dl.RECIPE, 'iterations': ITERATIONS, 'batch': BATCH, 'crop': CROP}
for d in (OUT, RUN, LOCAL):
    d.mkdir(parents=True, exist_ok=True)
HARDWARE = {'gpu': info.get('gpu_name'), 'dtype': 'bfloat16 autocast (training and inference)'}
print('R2 | commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| recipe', RECIPE)"""

C03 = r"""# Cell 3: in the dry run, a fake world (shards, P2 and P3 tars); then the caps and the pre-flight
if DRY:
    from PIL import Image
    from eviground.data.cp1 import CP1Config, run_cp1
    from eviground.data.download import ensure_data
    from eviground.data.fake_cp1 import cp1_overrides, make_cp1_world
    sources = make_cp1_world(paths.datasets, paths.root.parent / 'fake_remote', coco_images=40)
    ensure_data('cp1', paths=paths, sources=sources, stage_local=True, overrides=cp1_overrides(40))
    _cp1 = paths.runs / 'checkpoints' / 'cp1'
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
    for i in range(3):
        uid = f'diffseg30k/validation/{i}.png'
        _rows['p2'].append({'uid': uid, 'source': 'diffseg30k', 'label': 'edited', 'role': 'test_P2',
                            'base_type': 'real', 'mask_base': '', 'path': _png(uid, _img()),
                            'mask_path': _png(uid + '.mask.png', _mask(v=2))})
    uid = 'coco/val2017/000000000001.jpg'
    _rows['p2'].append({'uid': uid, 'source': 'coco', 'label': 'real', 'role': 'test_P2', 'path': _png(uid, _img())})
    for meth in ('LaMa', 'SDXL'):
        for i, srcset in enumerate(('ImageNet', 'COCO')):
            uid = f'BR-Gen/Forged/{meth}/Stuff/{srcset}/{i}_stuff.png'
            _rows['p3_brgen'].append({'uid': uid, 'source': 'brgen', 'label': 'edited', 'path': _png(uid, _img()),
                                      'mask_path': _png(f'BR-Gen/Mask/Stuff/{srcset}/{i}_stuff.png', _mask())})
    _build = paths.local_data / 'dry_build'
    for t, rs in _rows.items():
        testcache.publish(testcache.build(rs, t, _build), _build, CACHE, seed=42)
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'R2 runs on an L4; the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
# a block runs only if (RUN_BALANCE_START - CU_BALANCE_START) + used + est <= RUN_CAP and used + est <= SESSION_CAP
RUN_LEFT = phasec.session_cap(RUN_CAP, RUN_BALANCE_START, CU_BALANCE_START)   # refuses at 0
CAP = min(SESSION_CAP, RUN_LEFT)
SPENT_BEFORE = round(RUN_BALANCE_START - CU_BALANCE_START, 2)   # R2's earlier sessions
assert CAP <= CU_BALANCE_START, 'the cap is above the balance'
assert CAP > RESERVE_CU, f'cap {CAP} CU leaves nothing above the reserve {RESERVE_CU}: stop, nothing spent'
DEADLINE = T0 + (CAP - RESERVE_CU) / RATE * 3600
STOP = lambda: time.time() > DEADLINE
print(f'caps: run {RUN_CAP} (spent before {SPENT_BEFORE}) | session {SESSION_CAP} | this session {CAP} CU | stop by',
      datetime.datetime.fromtimestamp(DEADLINE).strftime('%H:%M'))
NEEDED = {'shards (notebook 04)': paths.shards, **{f'tar {t}': testcache.paths(CACHE, t)[0] for t in TARS.values()}}
PREFLIGHT = session.preflight(
    {'notebook': '30 R2 DeepLab v3+ (post hoc)', 'gpu': GPU, 'label': LABEL, 'run cap (CU)': RUN_CAP,
     'run start balance': RUN_BALANCE_START, 'balance at start': CU_BALANCE_START, 'session cap (CU)': SESSION_CAP,
     'cap this session (CU)': CAP, 'recipe': RECIPE, 'result file': RESULT},
    paths=NEEDED, est_cu=min(sum(EST.values()) + SETUP_CU, CAP), cu_left=CU_BALANCE_START)
for t in TARS.values():
    assert testcache.is_ready(CACHE, t), f'{t}: no verified tar on Drive (run notebook 16)'"""

C04 = r"""# Cell 4: the shards (local copy) and the test tars, before any GPU work
assert pack.read_done(paths.shards), f'no finished shards in {paths.shards}: run notebook 04 first'
SHARDS = paths.shards if DRY else paths.local_data / 'shards'
if not DRY:   # each read through the Drive mount costs ~0.25 s: train from a local copy (as notebook 26)
    print('staged:', pack.stage_shards(paths.shards, SHARDS, progress=print))
INDEX_SHA256 = pack.file_sha256(SHARDS / pack.INDEX_FILE)
READER = ShardReader(SHARDS)
TRAIN_ROWS = dl.train_rows(READER.rows)
_mix = {}
for r in TRAIN_ROWS:
    _mix[(r['source'], r['label'])] = _mix.get((r['source'], r['label']), 0) + 1
print(f'training rows: {len(TRAIN_ROWS)} | index sha256 {INDEX_SHA256[:12]} |', dict(sorted(_mix.items())))
assert any(r['label'] == 'edited' for r in TRAIN_ROWS), 'no edited training rows'
ROWS, TAR_SHA = {}, {}
for t in TARS.values():
    ROWS[t] = testcache.stage(CACHE, t, LOCAL)
    TAR_SHA[t] = json.loads(testcache.paths(CACHE, t)[1].read_text())['tar_sha256']
    print(f'staged {t}: {len(ROWS[t])} rows, tar sha256 {TAR_SHA[t][:12]} verified')"""

C05 = r"""# Cell 5: the model, then training (or resume) with the deadline, the checkpoints and the projection check
MODEL = dl.build(pretrained=not DRY, seed=dl.SEED).to(DEVICE)   # seeded: the same initial head in every fresh run
ENCODER_SHA256 = dl.encoder_sha256(MODEL)
OPT = dl.optimizer(MODEL)
STATE_KEY = {'recipe': RECIPE, 'index_sha256': INDEX_SHA256, 'train_rows': len(TRAIN_ROWS), 'encoder_sha256': ENCODER_SHA256}
START, HISTORY = 0, []
if FINAL.is_file():
    _s = torch.load(FINAL, map_location='cpu', weights_only=True)
    assert _s['key'] == STATE_KEY, 'final.pt was trained with other inputs: move it away to start over'
    MODEL.load_state_dict(_s['model']); START, HISTORY = _s['iteration'], _s['history']
elif LAST.is_file():
    _s = torch.load(LAST, map_location='cpu', weights_only=True)
    assert _s['key'] == STATE_KEY, 'last.pt was trained with other inputs: move it away to start over'
    MODEL.load_state_dict(_s['model']); OPT.load_state_dict(_s['opt']); START, HISTORY = _s['iteration'], _s['history']
print('training starts at iteration', START, 'of', ITERATIONS)

def save(path, it, with_opt=True):
    tmp = path.with_suffix('.tmp')
    torch.save({'key': STATE_KEY, 'iteration': it, 'history': HISTORY, 'model': MODEL.state_dict(),
                **({'opt': OPT.state_dict()} if with_opt else {})}, tmp)
    os.replace(tmp, path)

STOPPED = {}
_t_check = {}
def should_stop(it):
    done = it - START
    if SAVE_EVERY and done and done % SAVE_EVERY == 0:
        save(LAST, it)
    if done == 0:
        _t_check['t'] = time.time()
    if done == CHECK_AFTER:   # the projection check (ANALYSIS_PLAN, 23 Dec 2026)
        spi = (time.time() - _t_check['t']) / CHECK_AFTER
        used = phasec.cu_used(T0, RATE)
        proj = SPENT_BEFORE + used + dl.projected_cu(spi, ITERATIONS - it, sum(EST.values()), RATE)
        STOPPED['projection'] = {'seconds_per_iteration': round(spi, 4), 'projected_total_cu': round(proj, 2),
                                 'run_cap_cu': RUN_CAP, 'at_iteration': it}
        print('projection:', STOPPED['projection'])
        if proj > RUN_CAP:
            STOPPED['reason'] = 'projection over the run cap: stop and ask Dhanush'
            return True
    if time.time() > DEADLINE:
        STOPPED['reason'] = 'deadline (session cap)'
        return True
    return False

def on_iteration(it, loss):
    if it % 50 == 0 or it == ITERATIONS - 1:
        HISTORY.append({'iteration': it, 'loss': round(loss, 5), 'lr': dl.poly_lr(it, ITERATIONS),
                        'minutes': round((time.time() - T0) / 60, 2)})

if START < ITERATIONS:
    factory = lambda s: dl.CropDataset(READER, TRAIN_ROWS, n=ITERATIONS * BATCH, start=s * BATCH, crop=CROP)
    NEXT = dl.run_training(MODEL, OPT, factory, START, DEVICE, total=ITERATIONS, should_stop=should_stop,
                           on_iteration=on_iteration, batch=BATCH, workers=WORKERS)
    save(LAST, NEXT)
    if NEXT >= ITERATIONS:
        save(FINAL, NEXT, with_opt=False)
else:
    NEXT = START
TRAINED = NEXT >= ITERATIONS
MODEL_SHA256 = dl.state_sha256(MODEL) if TRAINED else None
TRAIN_LOG.write_text(json.dumps({'recipe': RECIPE, 'key': STATE_KEY, 'iteration': NEXT, 'trained': TRAINED,
                                 'stopped': STOPPED, 'history': HISTORY, 'model_sha256': MODEL_SHA256}, indent=1))
print('training:', 'finished' if TRAINED else f'stopped at {NEXT} ({STOPPED.get("reason")})', '| last loss',
      HISTORY[-1] if HISTORY else None)"""

C06 = r"""# Cell 6: only when training has finished: P2 and P3 (per-image logs; a block stopped by the deadline resumes)
LOG, RESULTS = {}, {}
CODE = phasec.code_tree(REPO, CODE_PATHS)

def write_rows(file_name, records):
    rows = phasec.strip_hist(records)
    if not rows:
        return None
    keys = sorted({k for r in rows for k in r})
    with open(OUT / file_name, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in rows)
    return file_name

def fetched(tasks):
    return phasec.prefetch(tasks, workers=6, depth=32)

def free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def prov(tar):
    return {'code': CODE, 'label': LABEL, 'recipe': RECIPE, 'model_sha256': MODEL_SHA256, 'hardware': HARDWARE,
            'tar': TAR_SHA[tar], 'protocol': f'sliding {dl.CROP} windows, stride {dl.STRIDE}, threshold {dl.THRESHOLD}'}

def pools_to(rows, ref):
    got = rescore.ratios(rescore.pooled_counts(rows))
    return len(rows) == ref['images'] and all(got[k] == ref[k] for k in rescore.RATIOS)

def p2_block():
    log = wholeimage.ImageLog(OUT / 'r2_p2_deeplab_images.jsonl', {'provenance': prov('p2')})
    todo = [r for r in ROWS['p2'] if str(r['uid']) not in log.done]
    print(f'p2: {len(log.records)} images already in the log, {len(todo)} to score')
    diag = wholeimage.diagnosis_logged(PRED, fetched(testsets.file_item_tasks(todo)), log, should_stop=STOP,
                                       oom_errors=(torch.OutOfMemoryError,), on_oom=free_gpu)
    rows = rescore.p2_rows(diag['edited'], 'model')
    summary = runner.p2_summary(diag['edited'], 'model')
    assert pools_to(rows, summary['all']), 'the P2 count rows do not pool to the block'
    return {'baseline': 'deeplab', 'label': LABEL, 'p2': summary, 'oom_skipped': log.oom,
            'rows_pool_to_block': True, 'csv': write_rows(P2_CSV, rows), 'stats': diag['stats']}

def p3_block():
    log = wholeimage.ImageLog(OUT / 'r2_p3_deeplab_images.jsonl', {'provenance': prov('p3_brgen')})
    todo = [r for r in ROWS['p3_brgen'] if str(r['uid']) not in log.done]
    print(f'p3: {len(log.records)} images already in the log, {len(todo)} to score')
    recs, stats = wholeimage.score_logged(PRED, fetched(phasec.item_tasks(todo)), 'deeplab', log, should_stop=STOP,
                                          oom_errors=(torch.OutOfMemoryError,), on_oom=free_gpu)
    return {'baseline': 'deeplab', 'label': LABEL, 'p3': phasec.p3_summary(recs), 'oom_skipped': log.oom,
            'stats': stats, 'csv': write_rows(P3_CSV, recs)}

if TRAINED:
    PRED = dl.predictor(MODEL, DEVICE)
    for name, fn, tar in (('r2_deeplab_p2', p2_block, 'p2'), ('r2_deeplab_p3', p3_block, 'p3_brgen')):
        RESULTS[name] = phasec.run_block(name, EST[name], fn, out_dir=OUT, log=LOG, t0=T0, cu_cap=CAP, rate=RATE,
                                         provenance=prov(tar))
        print(name, LOG['blocks'].get(name))
    r = RESULTS.get('r2_deeplab_p2')
    if r:
        print('P2 (all 2,434) pooled edited IoU', r['p2']['all']['iou_edited'], '| pixel F1', r['p2']['all'].get('f1_pooled'))
    r = RESULTS.get('r2_deeplab_p3')
    if r:
        print('P3 pooled edited IoU', r['p3']['all']['iou_edited'], '| unseen methods', r['p3']['unseen_methods']['iou_edited'])
else:
    print('scoring waits until training has finished (run all cells again in the next session)')"""

C07 = r"""# Cell 7: the result file, the compute record (balance), then release the runtime
def record():
    data = {'step': STEP, 'label': LABEL, 'dry_run': DRY, 'branch': BRANCH, 'session': info,
            'git_commit': info['git_commit'], 'recipe': RECIPE, 'key': STATE_KEY, 'trained': TRAINED,
            'iteration': NEXT, 'training_stopped': STOPPED, 'model_sha256': MODEL_SHA256, 'hardware': HARDWARE,
            'caps': {'run_cap_cu': RUN_CAP, 'run_balance_start': RUN_BALANCE_START, 'balance_start': CU_BALANCE_START,
                     'session_cap_cu': SESSION_CAP, 'cap_this_session_cu': CAP, 'spent_before': SPENT_BEFORE},
            'rate_cu_per_h': RATE, 'estimates': EST, 'blocks': LOG.get('blocks', {}),
            'staging': {'tar_sha256': TAR_SHA, 'index_sha256': INDEX_SHA256},
            'results': {k: v for k, v in RESULTS.items() if v is not None},
            'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
    RESULT.write_text(json.dumps(data, indent=1, default=phasec._json_default))
    print('saved', RESULT.name, '| blocks', {k: (v['status'], v.get('minutes')) for k, v in LOG.get('blocks', {}).items()})
    return session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                          extra={'git_commit': info['git_commit'], 'run': 'R2', 'run_cap_cu': RUN_CAP,
                                 'run_balance_start': RUN_BALANCE_START, 'cap_cu_session': CAP})
COMPUTE = record()
if DRY:
    assert TRAINED and NEXT == ITERATIONS and FINAL.is_file(), (NEXT, STOPPED)
    assert len(HISTORY) >= 1 and all(np.isfinite(h['loss']) for h in HISTORY), HISTORY
    for k in ('r2_deeplab_p2', 'r2_deeplab_p3'):
        assert LOG['blocks'][k]['status'] == 'done', LOG
        assert (OUT / f'block_{k}.json').is_file()
    assert RESULTS['r2_deeplab_p2']['p2']['all']['images'] == 3, RESULTS['r2_deeplab_p2']['p2']['all']
    assert (OUT / P2_CSV).is_file() and (OUT / P3_CSV).is_file()
    assert RESULTS['r2_deeplab_p3']['p3']['all']['images'] == 4
    # a rerun reuses the trained model (final.pt) and the finished blocks
    _again = {}
    assert phasec.run_block('r2_deeplab_p2', 0.0, lambda: {}, out_dir=OUT, log=_again, t0=T0, cu_cap=CAP, rate=RATE,
                            provenance=prov('p2'))
    assert _again['blocks']['r2_deeplab_p2']['status'] == 'reused', _again
    # the projection check stops training when it would pass the cap
    assert dl.projected_cu(10.0, 20_000, 2.4, RATE) > RUN_CAP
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
