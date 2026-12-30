"""Generator for ``notebooks/43_precision_cause.ipynb``: the cause test for the bf16/fp32 gap of the precision
check, then TruFor on the 5 BR-Gen images it skipped for size (ANALYSIS_PLAN, 30 Dec 2026 evening). One L4
session, combined cap 1.2 CU by balance, stopping with 0.4 to spare (Dhanush, 30 Dec 2026). Change notebook 43
only here, then run ``python tools/notebooks/make_nb43.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb39 import C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/43_precision_cause.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 43 · Precision cause test (bf16 views against fp32 network) and TruFor on the 5 skipped BR-Gen images (L4)

**Approved by Dhanush on 30 Dec 2026, with the plan written before the run** (ANALYSIS_PLAN, 30 Dec 2026 evening).
- One L4 session, **combined cap 1.5 CU by balance** (raised from 1.2 by Dhanush before the run).
- It stops itself with **0.4 CU to spare**: at 1.1 CU by balance.
- It cannot read the balance, so it estimates it as rate × 1.48, the ratio measured on notebook 39.

**1. Cause test.** The same 512 P1 images as notebook 39, both final models, four settings:

| | views (SRM conv, DCT) | network |
|---|---|---|
| 1 | bf16 | bf16 | ← notebook 39's bf16 record |
| 2 | fp32 | fp32 | ← notebook 39's fp32 record |
| 3 | fp32 | bf16 | new |
| 4 | **bf16** | **fp32** | **new, the key setting** |

- **The switch:** `ForensicViews.eval_precision`, evaluation-only. Unset, the code path is unchanged; `tests/test_views_precision.py` proves it is bit-identical.
- **Reproduction first:** setting 1 (bf16) is re-scored on all 512 images in list order, so the tiles batch as in notebook 39; setting 2 (fp32) on 8 images per model. Each must match the stored verdict, with class probabilities within 0.01. Otherwise the differences are saved, no new setting runs and the runtime is released.
- **Saving:** each model's finished settings go to Drive at once, and the full cause-test result is written before TruFor starts. A TruFor error is recorded as "failed: <reason>" and never blocks the saving or the release.
- **Reading (fixed before the run, per model):** "the views explain the drop" needs setting 4 within 0.01 of bf16 **and** setting 3 within 0.01 of fp32; one of the two is "partly explained"; neither is "cause not established".
- **PASS:** in setting 4, mean P1 accuracy is within 0.01 of the bf16 record for **both** models.

**2. TruFor on the 5 BR-Gen images it skipped for size.** It runs after the cause test, and only if the budget still allows it.
- Only these 5 images are read from the P3 tar.
- Each is downscaled to TruFor's measured pixel limit, and its map resized back. The results are labelled "downscaled".

**Results** (send to Claude):
- `Paper 1/runs/checkpoints/precision_cause_seed42.json`;
- `compute_precision_cause.json`;
- the balance, read after you **disconnect the runtime**."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
import datetime, json, logging, shutil, subprocess, sys, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
import numpy as np, torch
from eviground.config import load_config
from eviground.data import pack, testcache
from eviground.env import get_paths, session_info
from eviground.eval import phasec, precision, runner, testsets
from eviground.utils import session

SEED = 42
STEP = 'Precision cause test (views against network precision) and TruFor on 5 BR-Gen images (post hoc, 30 Dec 2026)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
CAP_CU = 1.5                   # Dhanush, 30 Dec 2026: the cause test and TruFor together, by balance (raised from 1.2)
SPARE_CU = 0.4                 # every new notebook stops with 0.4 CU to spare (Dhanush, 30 Dec 2026)
BALANCE_FACTOR = 1.48          # balance CU per rate CU, measured on notebook 39 (1.05 / 0.709)
RATE = session.CU_RATES['L4']
EST_CU = 0.7                   # cause test, by balance (rate x 1.48): setup about 0.45, reproduction (512 bf16) and settings 3-4 about 0.25
TF_EST_CU = 0.25               # TruFor (pip, clone, weights, 5 images) starts only if this much is left before the stop
CKPT_SHA = {'unified': '48df4d47ee07d6c32826824037eda040cacd311b69beb2ff5702c8065a202498',
            'detection': 'adb170e31f5f0d33594099aba188c75132229bc268b887af4a29b13016f80fd1'}
P1_TAR_SHA = 'b9d659ed5f4e6db0d62386d3be3597eb22f648bcd325fe59290dd11a65e5af61'
P3_TAR_SHA = '7521bef5e9b39f4c68a93b56188f63210a3038d47ec77116658b5aa93e73424b'
PRECISION_SHA = '054aa2e05efb432e73c575cba2c1fb68f1285f87fdba4fb4152a8af5a3c05514'   # notebook 39's result
BRGEN_SKIPPED = [f'BR-Gen/Forged/{m}/Stuff/ImageNet/n03666591_1674_stuff.png'
                 for m in ('BrushNet', 'LaMa', 'MAT', 'PowerPaint', 'SDXL')]
CALIBRATION = {'lo': 32, 'hi': 512, 'step': 4}   # dry run only: the real run reuses run 4's pixel limit (L4)


def runtime_start():
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


T0 = time.time() if DRY else runtime_start()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_cause_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START, EST_CU, TF_EST_CU = 33.59, 0.0, 0.0
paths.ensure()
CONFIG = 'debug' if DRY else 'base'
HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')
OVERRIDES = [f'model.semantic.cache_dir={HF_CACHE}', f'compute.cu_per_hour={RATE}']
cfg = load_config(CONFIG, OVERRIDES)
if not DRY:
    assert torch.cuda.is_available(), 'needs a GPU runtime (L4)'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CK = paths.runs / 'checkpoints'
CP1_MANIFEST = CK / 'cp1' / 'manifest_cp1.csv.gz'
RUNS = {'unified': paths.runs / f'eviground_ctx_unified_seed{SEED}', 'detection': paths.runs / f'eviground_detection_seed{SEED}'}
BEST = {k: v / 'best.pt' for k, v in RUNS.items()}
CACHE = paths.runs / 'cache' / 'tests'
PRECISION_FILE = CK / f'precision_check_seed{SEED}.json'
RESULT = CK / f'precision_cause_seed{SEED}.json'
COMPUTE_NAME = 'compute_precision_cause.json'
BASELINE_DIR = paths.runs / 'baselines'
LIMIT_FILE = paths.runs / 'phase_c' / 'trufor_pixel_limit.json'
LOCAL = paths.local_data / 'cause'
UPSTREAM_DIR = (LOCAL / 'upstream') if DRY else Path('/content/upstream')
LOCAL.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| device', DEVICE)"""

C03 = r"""# Cell 3: in the dry run, a fake world (tiny unified and detection models, a small P1 tar, a fake notebook 39
# result scored here, a small P3 tar with the 5 photos); then the cap and the pre-flight
if DRY:
    from PIL import Image
    from eviground.data.cp1 import CP1Config, run_cp1
    from eviground.data.download import ensure_data
    from eviground.data.fake_cp1 import cp1_overrides, make_cp1_world
    from eviground.train.trainer import Trainer
    sources = make_cp1_world(paths.datasets, paths.root.parent / 'fake_remote', coco_images=40)
    ensure_data('cp1', paths=paths, sources=sources, stage_local=True, overrides=cp1_overrides(40))
    run_cp1(paths, CP1Config(workers=2, crops_per_class=60, blockiness_per_group=20, base_unclear_max=0.2,
                             diffseg_card_splits={'train': 18, 'validation': 12}),
            out_dir=CK / 'cp1', cache_dir=paths.cache / 'cp1', progress=None)
    pack.pack(CP1_MANIFEST, paths.shards, free_bytes=10**12, margin=0, shard_bytes=200_000, sample_per_source=5,
              progress=None)
    for prof in ('unified', 'detection'):
        Trainer(load_config(CONFIG, OVERRIDES + ['train.epochs=1']), paths.shards, RUNS[prof], seed=SEED,
                profile=prof, resume=None, log=None).fit()
    CKPT_SHA = {k: testcache.sha256_file(v) for k, v in BEST.items()}
    rng = np.random.default_rng(0)
    _src = LOCAL / 'fake'
    _src.mkdir(parents=True, exist_ok=True)
    _rows = []
    for g in ('adm', 'sd14'):
        for lab in ('real', 'generated'):
            for k in range(3):
                p = _src / f'{g}_{lab}_{k}.png'
                Image.fromarray((rng.random((80, 96, 3)) * 255).astype(np.uint8)).save(p)
                _rows.append({'uid': f'genimage/{g}/{lab}/{k}.png', 'path': str(p), 'label': lab, 'generator': g,
                              'source': 'genimage_val', 'role': 'test_P1'})
    _b = LOCAL / 'build'
    P1_TAR_SHA = testcache.publish(testcache.build(_rows, 'p1_subset', _b), _b, CACHE, seed=SEED)['tar_sha256']
    precision.P1_PER_CLASS = 2
    precision.REPRO_PER_LABEL = 1
    _uids = precision.p1_sample(_rows, per_class=2, seed=SEED)
    _by = {r['uid']: r for r in _rows}
    _items = [testsets.file_item(_by[u], version='raw') for u in _uids]
    _recs = {}
    for _mk in ('unified', 'detection'):   # notebook 39's stored records, scored with the same code
        _m = runner.load_trained(cfg.model, BEST[_mk], DEVICE)
        _pr = runner.joint_predictor(_m, None, DEVICE)
        for _p in precision.PRECISIONS:
            runner.set_amp_dtype(_p)
            _recs[f'{_mk}/p1/{_p}'] = precision.score(_pr, _items, DEVICE)
    runner.set_amp_dtype('bf16')
    PRECISION_FILE.write_text(json.dumps({'inputs': {'p1_list_sha256': precision.list_sha256(_uids),
                                                     'p1_tar_sha256': P1_TAR_SHA}, 'records': _recs}))
    PRECISION_SHA = testcache.sha256_file(PRECISION_FILE)
    _p3 = []
    for i, u in enumerate(BRGEN_SKIPPED + ['BR-Gen/Forged/LaMa/Stuff/ImageNet/other_stuff.png']):
        a = rng.integers(0, 56, (150, 200, 3), dtype=np.uint8); a[40:80, 50:100] = 230   # fake TruFor marks bright
        m = np.zeros((150, 200), np.uint8); m[40:80, 50:100] = 255
        ip, mp = _src / f'b{i}.png', _src / f'b{i}_mask.png'
        Image.fromarray(a).save(ip); Image.fromarray(m, 'L').save(mp)
        _p3.append({'uid': u, 'source': 'brgen', 'label': 'edited', 'path': str(ip), 'mask_path': str(mp)})
    P3_TAR_SHA = testcache.publish(testcache.build(_p3, 'p3_brgen', _b), _b, CACHE, seed=SEED)['tar_sha256']
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'runs on an L4 (as notebook 39); the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
    assert not RESULT.exists(), f'{RESULT.name} exists: the test runs once (tell Claude)'
assert EST_CU <= CAP_CU - SPARE_CU, f'the estimate {EST_CU} CU does not fit the cap {CAP_CU} minus {SPARE_CU}: stop'
STOP_AT = round(CAP_CU - SPARE_CU, 2)                              # by balance
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600            # the same, as wall time from the runtime's start


def used_by_balance():
    return (time.time() - T0) / 3600 * RATE * BALANCE_FACTOR


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'stop: about {used_by_balance():.2f} CU used by balance, the stop is {STOP_AT} '
                           f'(cap {CAP_CU} minus {SPARE_CU}); tell Claude')


PREFLIGHT = session.preflight(
    {'notebook': '43 precision cause test + TruFor on 5 BR-Gen images', 'result file': RESULT,
     'cap (CU, by balance)': CAP_CU, 'stops at (CU, by balance)': STOP_AT},
    paths={'unified checkpoint': BEST['unified'], 'detection checkpoint': BEST['detection'],
           'notebook 39 result': PRECISION_FILE},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)"""

C04 = r"""# Cell 4: the input gate (checkpoints, notebook 39's result and its image list, the P1 tar), then the images
for k, p in BEST.items():
    got = testcache.sha256_file(p)
    assert got == CKPT_SHA[k], f'{k} checkpoint {got} is not the main run\'s ({CKPT_SHA[k]}): stop'
assert testcache.sha256_file(PRECISION_FILE) == PRECISION_SHA, 'notebook 39\'s result differs from the recorded one: stop'
PREC = json.loads(PRECISION_FILE.read_text())
assert testcache.is_ready(CACHE, 'p1_subset'), 'p1_subset: no verified tar on Drive'
assert json.loads(testcache.paths(CACHE, 'p1_subset')[1].read_text())['tar_sha256'] == P1_TAR_SHA, \
    'the P1 tar is not the main run\'s: stop'
check_cap()
P1_ROWS = testcache.stage(CACHE, 'p1_subset', LOCAL / 'tar')
P1_UIDS = precision.p1_sample(P1_ROWS, per_class=precision.P1_PER_CLASS, seed=SEED)
assert precision.list_sha256(P1_UIDS) == PREC['inputs']['p1_list_sha256'], 'not notebook 39\'s 512 images: stop'
_by = {r['uid']: r for r in P1_ROWS}
P1_ITEMS = [testsets.file_item(_by[u], version='raw') for u in P1_UIDS]
STORED = {mk: {s: PREC['records'][f'{mk}/p1/{p}'] for s, p in precision.STORED.items()} for mk in BEST}
for mk in BEST:
    for s, recs in STORED[mk].items():
        assert [r['uid'] for r in recs] == P1_UIDS, f'{mk} {s}: stored records are not the 512 in list order'
REPRO = {mk: precision.repro_uids(STORED[mk]['bf16_views_bf16_net']) for mk in BEST}
INPUTS = {'checkpoints': CKPT_SHA, 'p1_tar_sha256': P1_TAR_SHA, 'p1_images': len(P1_ITEMS),
          'p1_list_sha256': PREC['inputs']['p1_list_sha256'], 'precision_check_sha256': PRECISION_SHA}
print(f'inputs verified: {len(P1_ITEMS)} P1 images | notebook 39 records loaded | re-scored first: '
      f'{len(REPRO["unified"])} per model per stored setting')
check_cap()"""

C05 = r"""# Cell 5: per model, reproduction first (setting 1 on all 512 images in list order, as notebook 39 batched them;
# setting 2 on 8 images), then the two new settings on all 512. Each model's finished settings are saved to Drive at
# once; a failed reproduction is saved with its differences and no new setting runs (the runtime is still released).
RECS, CHECK, TIMES, STOPPED = {}, {}, {}, None
SUMMARY, CAUSE, READING = {}, None, None
TRUFOR = {'status': 'not started', 'records': []}


def save():
    # the whole state so far, rewritten after every step (a stop or an error loses nothing already done)
    RESULT.write_text(json.dumps({
        'step': STEP, 'dry_run': DRY, 'seed': SEED, 'hardware': {'gpu': GPU or 'cpu'}, 'main_record': 'bf16 (unchanged)',
        'inputs': INPUTS, 'settings': {k: {'network': v[0], 'views': v[1] or 'as the network'}
                                       for k, v in precision.CAUSE_SETTINGS.items()},
        'stopped': STOPPED, 'reproduction': CHECK, 'summary': SUMMARY, 'cause_test': CAUSE, 'reading': READING,
        'seconds': TIMES, 'records': {f'{mk}/{st}': r for (mk, st), r in RECS.items()}, 'trufor_brgen5': TRUFOR,
        'budget': {'cap_cu': CAP_CU, 'spare_cu': SPARE_CU, 'balance_factor': BALANCE_FACTOR,
                   'used_by_balance_estimate': round(used_by_balance(), 3)},
        'session': info, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')},
        indent=1, default=str))


def summarize(mk):
    SUMMARY[mk] = {st: precision.cause_summary(RECS[(mk, st)] if (mk, st) in RECS else STORED[mk][st],
                                               STORED[mk]['bf16_views_bf16_net'], mk)
                   for st in precision.CAUSE_SETTINGS}


try:
    for mk in ('unified', 'detection'):
        model = runner.load_trained(cfg.model, BEST[mk], DEVICE)
        predict = runner.joint_predictor(model, None, DEVICE)
        try:
            for setting, stored in STORED[mk].items():
                check_cap()
                amp, views = precision.CAUSE_SETTINGS[setting]
                runner.set_amp_dtype(amp); model.views.eval_precision = views
                items = P1_ITEMS if setting == 'bf16_views_bf16_net' else \
                    [it for it in P1_ITEMS if it.uid in set(REPRO[mk])]
                t = time.time()
                CHECK[f'{mk}/{setting}'] = precision.reproduces(precision.score(predict, items, DEVICE), stored)
                TIMES[f'{mk}/{setting}/reproduction'] = round(time.time() - t, 1)
                print(f'{mk} {setting} reproduction ({len(items)} images):',
                      {k: v for k, v in CHECK[f"{mk}/{setting}"].items() if k != 'differences'})
            if not all(c['pass'] for k, c in CHECK.items() if k.startswith(mk)):
                STOPPED = f'{mk}: this session does not reproduce notebook 39\'s records'
                save()
                break
            for setting in ('fp32_views_bf16_net', precision.KEY_SETTING):
                check_cap()
                amp, views = precision.CAUSE_SETTINGS[setting]
                runner.set_amp_dtype(amp); model.views.eval_precision = views
                t = time.time()
                RECS[(mk, setting)] = precision.score(predict, P1_ITEMS, DEVICE)
                TIMES[f'{mk}/{setting}'] = round(time.time() - t, 1)
                print(f'{mk} {setting}: {len(P1_ITEMS)} images in {TIMES[f"{mk}/{setting}"]} s')
                save()
            summarize(mk)
            save()
        finally:
            model.views.eval_precision = None
            runner.set_amp_dtype('bf16')
            del model, predict
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
except RuntimeError as e:   # the stop (check_cap) or a failure: what is done is saved, the runtime is released
    STOPPED = STOPPED or f'stopped: {e}'
if not STOPPED and len(SUMMARY) == len(BEST):
    CAUSE = precision.cause_verdict(SUMMARY)
    READING = precision.cause_reading(SUMMARY)
save()   # the full cause-test result is on Drive before TruFor starts
for mk, ss in SUMMARY.items():
    for st, v in ss.items():
        print(f"{mk:9} {st:21} acc {v['p1_mean_acc']:.4f} | generated recall {v['generated_recall']:.4f} | "
              f"changed vs bf16 {v['verdicts_changed_vs_bf16']:3d} | agreement {v['agreement_with_bf16']:.4f}")
if STOPPED:
    print('STOPPED:', STOPPED)
else:
    _word = 'PASS' if CAUSE['pass'] else 'FAIL'
    print('cause test:', _word, CAUSE['key_minus_bf16'], '| reading:', {m: r['reading'] for m, r in READING.items()})"""

C06 = r"""# Cell 6: TruFor on the 5 BR-Gen images it skipped for size (downscaled, labelled), only if the cause test finished
# and the budget allows. Any error is recorded as "failed: <reason>"; it never blocks the saving or the release.
left = (DEADLINE - time.time()) / 3600 * RATE * BALANCE_FACTOR
if STOPPED:
    TRUFOR = {'status': 'not run: the cause test stopped', 'records': []}
elif not DRY and left < TF_EST_CU:
    TRUFOR = {'status': f'not run: {left:.2f} CU left before the stop, {TF_EST_CU} needed', 'records': []}
else:
    try:
        from eviground.baselines import budget, fake, trufor, upstream, wholeimage
        if not DRY:   # TruFor's pinned config library (as notebook 24b); timm comes with Colab
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'yacs==0.1.8', 'timm'], check=True)
        if DRY:
            _root, _w, _commit = fake.trufor(UPSTREAM_DIR)
            (BASELINE_DIR / 'trufor').mkdir(parents=True, exist_ok=True)
            shutil.copy(_w, BASELINE_DIR / 'trufor' / _w.name)
            fake.pin('trufor', _commit, _w)
        else:
            _root = upstream.clone('trufor', UPSTREAM_DIR / 'trufor')
        upstream.check_commit('trufor', _root)
        _file = upstream.PINS['trufor']['weights']['file']
        _hits = sorted(p for p in BASELINE_DIR.rglob(_file) if p.is_file())
        if not _hits:
            raise FileNotFoundError(f'trufor: {_file} not found under {BASELINE_DIR}')
        _rec = upstream.check_weights('trufor', _hits[0])
        _wpath = _hits[0]
        if 'member' in upstream.PINS['trufor']['weights']:
            _wpath = upstream.extract_member('trufor', _wpath, LOCAL / 'weights')
        check_cap()
        TF = trufor.build(_root, _wpath, DEVICE)
        TF_PRED = trufor.predictor(TF, DEVICE)
        if LIMIT_FILE.is_file():
            CAL = json.loads(LIMIT_FILE.read_text())
            if CAL['gpu'] != GPU:
                raise RuntimeError(f"the pixel limit was measured on {CAL['gpu']}, this runtime has {GPU}")
        elif DRY:
            CAL = budget.calibrate(trufor.blank_fits(TF, DEVICE), **CALIBRATION)
        else:
            raise FileNotFoundError('TruFor\'s pixel limit file (run 4) is missing')
        PIXEL_LIMIT = CAL['pixel_limit']
        if json.loads(testcache.paths(CACHE, 'p3_brgen')[1].read_text())['tar_sha256'] != P3_TAR_SHA:
            raise RuntimeError('the P3 tar is not the main run\'s')
        BR5 = testcache.stage_members(CACHE, 'p3_brgen', BRGEN_SKIPPED, LOCAL / 'p3')   # only these 5, each checked
        check_cap()
        t = time.time()
        _recs, _ = wholeimage.score(budget.downscaled(TF_PRED, PIXEL_LIMIT),
                                    [phasec.item_from_row(r, None, None, phasec.KEEP) for r in BR5], 'trufor')
        _scale = budget.downscaled(lambda im: {'probs': {}, 'label': '', 'prob_map': None}, PIXEL_LIMIT)
        for r, row in zip(_recs, BR5):
            h, w = budget.header_size(row['path'])
            r['scale'] = _scale(np.zeros((h, w, 3), np.uint8))['scale']
            r['size'] = [h, w]
        TRUFOR = {'status': 'done', 'label': 'downscaled to fit TruFor\'s pixel limit; reported beside the 5,995, not merged',
                  'pixel_limit': PIXEL_LIMIT, 'upstream': upstream.provenance('trufor', _root, _rec),
                  'seconds': round(time.time() - t, 1), 'records': phasec.strip_hist(_recs)}
    except Exception as e:   # recorded, never raised: the result, the compute record and the release still happen
        TRUFOR = {'status': f'failed: {type(e).__name__}: {e}', 'records': []}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
save()
print('TruFor:', TRUFOR['status'])"""

C07 = r"""# Cell 7: the compute record and the release (always reached), then the dry-run checks
COMPUTE = session.finish(CK, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'cap_cu': CAP_CU,
                                'spare_cu': SPARE_CU, 'balance_factor': BALANCE_FACTOR, 'stopped': STOPPED,
                                'trufor': TRUFOR['status']})
if STOPPED:
    _outcome = 'STOPPED: ' + STOPPED
else:
    _outcome = 'cause test ' + ('PASS' if CAUSE['pass'] else 'FAIL')
print('saved', RESULT, '|', _outcome, '| TruFor', TRUFOR['status'])
if not DRY:
    from google.colab import drive as _drive
    _drive.flush_and_unmount()
RELEASED = session.release(DRY)
if DRY:
    _saved = json.loads(RESULT.read_text())
    assert _saved['stopped'] is None and _saved['cause_test'] is not None, _saved.get('stopped')
    assert all(c['pass'] for c in CHECK.values()), CHECK
    assert CHECK['unified/bf16_views_bf16_net']['images'] == len(P1_ITEMS)   # setting 1: every image
    assert CHECK['unified/fp32_views_fp32_net']['images'] == len(REPRO['unified'])
    assert set(READING['unified']) >= {'reading', 'setting4_minus_bf16', 'setting3_minus_fp32'}
    assert set(SUMMARY['unified']) == set(precision.CAUSE_SETTINGS)
    assert SUMMARY['detection']['bf16_views_bf16_net']['verdicts_changed_vs_bf16'] == 0
    assert all(r['tile_probs'] for rs in RECS.values() for r in rs)
    assert _saved['trufor_brgen5']['status'] == 'done' and len(_saved['trufor_brgen5']['records']) == 5
    assert all(0 < r['scale'] < 1 for r in TRUFOR['records'])
    assert len(list((LOCAL / 'p3' / 'p3_brgen').iterdir())) == 10   # 5 images + 5 masks only
print('Now disconnect the runtime, then read the balance.')"""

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
