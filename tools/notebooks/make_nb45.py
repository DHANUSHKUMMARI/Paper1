"""Generator for ``notebooks/45_fp32_detection.ipynb``: the full-fp32 detection run on P1 raw and harmonized, with
the CLIP probe in the same pass, then the confirmation of the view fix on 2,000 more P1 images (ANALYSIS_PLAN,
31 Dec 2026; post hoc). L4; one or more sessions: every part is saved and a restart resumes. It starts only after
notebook 45a's CPU gate has passed. Cap 5.5 CU by balance for notebooks 45a, 45 and 45b (Dhanush, 31 Dec 2026).
Change notebook 45 only here, then run ``python tools/notebooks/make_nb45.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01  # noqa: E402  (clone / install)
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/45_fp32_detection.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 45 · Full-fp32 detection run on P1 and the confirmation of the view fix (L4)

**Approved by Dhanush on 31 Dec 2026** (ANALYSIS_PLAN, 31 Dec 2026, written before the run; post hoc). The bf16 record stays the main record.
- **Cap: 5.5 CU by balance** for notebooks 45a, 45 and 45b together. Each session stops itself with **0.4 CU to spare**.
- It cannot read the balance, so it estimates its use as rate × 1.48. Between sessions it reads the real spend: the first balance (written by notebook 45a) minus the balance you type now.
- **It needs notebook 45a's PASS gate** (CPU runtime, run first).

**What it does, in this order:**
1. **Guard:** the detection model in full fp32 on notebook 39's 8 guard images must reproduce notebook 39's fp32 record within 0.01. Otherwise it saves, releases the runtime and stops.
2. **Main pass, full fp32** (network without autocast, `eval_precision="fp32"`, PyTorch's TF32 defaults as notebooks 39 and 43): the detection model with its CLIP probe in one pass, on P1 raw (20,000 images), then P1 harmonized (10,000 generated images; the raw real ones are copied, as the main run did).
3. **Confirmation, last and only if it fits:** bf16 views + fp32 network, both models, on 2,000 P1 images outside notebook 39's 512 (list `b311f0d34cb2…`), after a guard on notebook 43's records.
- **Saving:** every part (1,000 images; 500 in the confirmation) is written to Drive at once. A stopped session loses at most the part it was scoring; a new session resumes.

**Estimate (measured times):** the main pass takes about 74 minutes = **4.98 CU by balance** by the 1.48 rule. The first session stops at **5.1** (75.5 minutes after the runtime starts), so it may stop before the last part or two; a second session then finishes them and runs the confirmation if it fits (about 1.2 by the rule).

**Before connecting:** set the runtime type to **L4**, type `CU_BALANCE_START` (and, in a second session, `EXCLUDED_CU` if another notebook ran in between) in cell 2, then press Run all at once: the clock starts when the runtime starts.

**Results** (send to Claude): `Paper 1/runs/checkpoints/fp32_detection_seed42.json`, `compute_fp32_detection.json`, then the balance after you **disconnect the runtime**. Then run notebook 45b on a CPU runtime."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
import csv, datetime, json, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np, torch
from eviground.baselines import clip_probe
from eviground.config import load_config
from eviground.data import harmonize, testcache, tiles
from eviground.env import get_paths, session_info
from eviground.eval import cp4, fp32det, phasec, precision, runner, testsets
from eviground.utils import session

SEED = 42
STEP = 'Full-fp32 detection run on P1 and the confirmation of the view fix (post hoc; ANALYSIS_PLAN 31 Dec 2026)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
BALANCE_OVERRIDE = ''           # leave empty; only if the balance really is unchanged since the last session (display lag, units bought): write why
EXCLUDED_CU = 0.0              # CU used by other notebooks since notebook 45a ran (0 unless you ran one; tell Claude)
D_CAP = 5.5                    # notebooks 45a, 45 and 45b together, by balance (Dhanush, 31 Dec 2026)
SPARE_CU = 0.4                 # every session stops with 0.4 CU to spare
BALANCE_FACTOR = 1.48          # cautious balance CU per rate CU (notebook 39)
RATE = session.CU_RATES['L4']
PREFETCH = {'workers': 6, 'depth': 64}   # the main run's L4 setting
CHUNK_MAIN, CHUNK_CONFIRM = fp32det.CHUNK_MAIN, fp32det.CHUNK_CONFIRM
# the scoring code: a change to any of these paths rescoring finished parts (docs-only commits keep them)
CODE_PATHS = ('src/eviground/models', 'src/eviground/eval/runner.py', 'src/eviground/eval/tiled.py',
              'src/eviground/eval/precision.py', 'src/eviground/eval/testsets.py', 'src/eviground/data/tiles.py',
              'src/eviground/data/harmonize.py', 'src/eviground/baselines/clip_probe.py', 'configs')


def runtime_start():
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


def since_start():
    return f'[{(time.time() - T0) / 60:.1f} min since the runtime started]'


T0 = time.time() if DRY else runtime_start()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:   # notebook 45a's dry world, in the same folder (CI runs 45a first)
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_fp32det_dry'
    assert (_dry / 'dry_expected.json').is_file(), 'run notebook 45a\'s dry run first'
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 26.45
    CHUNK_MAIN, CHUNK_CONFIRM = 5, 4
    precision.P1_PER_CLASS = 2
    fp32det.P512_PER_CLASS, fp32det.CONFIRM_PER_CLASS = 2, 4
paths.ensure()
CONFIG = 'debug' if DRY else 'base'
HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')
OVERRIDES = [f'model.semantic.cache_dir={HF_CACHE}', f'compute.cu_per_hour={RATE}']
cfg = load_config(CONFIG, OVERRIDES)
if not DRY:
    assert torch.cuda.is_available(), 'needs a GPU runtime (L4)'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CK = paths.runs / 'checkpoints'
PHASE_C = paths.runs / 'phase_c'
CACHE = paths.runs / 'cache' / 'tests'
RUNS = {'detection': paths.runs / f'eviground_detection_seed{SEED}', 'unified': paths.runs / f'eviground_ctx_unified_seed{SEED}'}
BEST = {k: v / 'best.pt' for k, v in RUNS.items()}
PROBE_FILE = paths.runs / 'cp4' / 'probes' / 'probe_detection.pt'
QUALITY_FILE = CK / 'cp1_data_integrity.json'
PRECISION_FILE = CK / f'precision_check_seed{SEED}.json'
CAUSE_FILE = CK / f'precision_cause_seed{SEED}.json'
FILES = {'detection_checkpoint': BEST['detection'], 'unified_checkpoint': BEST['unified'], 'probe': PROBE_FILE,
         'quality_table': QUALITY_FILE, 'precision_check': PRECISION_FILE, 'precision_cause': CAUSE_FILE}
GATE = CK / f'fp32_detection_gate_seed{SEED}.json'      # notebook 45a's
LEDGER = CK / 'fp32_detection_sessions.json'
RESULT = CK / f'fp32_detection_seed{SEED}.json'
CONFIRM_FILE = CK / f'fp32_confirm_records_seed{SEED}.json'
CSV_OUT = PHASE_C / f'p1_detection_fp32_seed{SEED}.csv'
PARTS = PHASE_C / 'parts_fp32_detection'                # finished parts, reused by a later session
COMPUTE_NAME = 'compute_fp32_detection.json'
LOCAL = paths.local_data / 'fp32det'
LOCAL.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| device', DEVICE, since_start())"""

C03 = r"""# Cell 3: the budget (first balance from notebook 45a, this session's stop) and the pre-flight
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'runs on an L4 (as notebooks 39 and 43); the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
assert LEDGER.is_file() and GATE.is_file(), 'run notebook 45a (CPU gate) first'
LEDGER_IN = json.loads(LEDGER.read_text())
BALANCE_CHECK = session.check_balance(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_OVERRIDE)
FIRST_BALANCE = LEDGER_IN['sessions'][0]['balance_start']
SPEND = session.run_spent(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_CHECK['override'], EXCLUDED_CU)
SPENT = SPEND['spent']                                               # the run's use so far, by balance (by rate under an override)
STOP_AT = round(D_CAP - SPENT - SPARE_CU, 2)                         # this session stops here, by balance
SESSION = sum(s['notebook'] == '45' for s in LEDGER_IN['sessions']) + 1
_done = {v: len(list((PARTS / f'p1_{v}').glob('part_*.json'))) if (PARTS / f'p1_{v}').is_dir() else 0
         for v in ('raw', 'harmonized')}
LEFT = {'raw': max(0, 20_000 - _done['raw'] * CHUNK_MAIN), 'harmonized': max(0, 10_000 - _done['harmonized'] * CHUNK_MAIN)}
EST = {'main': fp32det.estimate(LEFT, RATE, BALANCE_FACTOR),
       'confirm': fp32det.estimate({'confirm': 4_000}, RATE, BALANCE_FACTOR, setup=False)}
EST_CU = 0.0 if DRY else EST['main']['by_balance']
assert EST_CU <= STOP_AT, (f"the main pass's estimate {EST_CU} CU does not fit: {STOP_AT} CU before this "
                           f"session's stop (cap {D_CAP}, {SPENT} spent, {SPARE_CU} spare); tell Claude")
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600


def used_by_balance():
    return (time.time() - T0) / 3600 * RATE * BALANCE_FACTOR


def left_by_balance():
    return (DEADLINE - time.time()) / 3600 * RATE * BALANCE_FACTOR


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise phasec.StopAtCap(f'about {used_by_balance():.2f} CU used by balance this session; the stop is {STOP_AT} '
                               f'(cap {D_CAP}, {SPENT} spent, {SPARE_CU} spare). Finished parts are kept; run again to resume')


MY_ENTRY = {'notebook': '45', 'session': SESSION, 'balance_start': CU_BALANCE_START, 'excluded_cu': EXCLUDED_CU,
            'balance_override': BALANCE_CHECK['override'], 'stop_at': STOP_AT, 'git_commit': info['git_commit'],
            'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
LEDGER_IN['sessions'].append(MY_ENTRY)
LEDGER.write_text(json.dumps(LEDGER_IN, indent=1))
PREFLIGHT = session.preflight(
    {'notebook': f'45 fp32 detection run, session {SESSION}', 'result file': RESULT, 'run spent (CU, by balance)': SPENT,
     'this session stops at (CU, by balance)': STOP_AT, 'images left (raw, harmonized)': LEFT,
     'estimate, main pass left (min, CU by balance)': (EST['main']['minutes'], EST['main']['by_balance']),
     'estimate, confirmation (min, CU by balance)': (EST['confirm']['minutes'], EST['confirm']['by_balance'])},
    paths={**FILES, 'notebook 45a gate': GATE}, est_cu=EST_CU, cu_left=CU_BALANCE_START)
print(since_start())"""

C04 = r"""# Cell 4: the input gate (notebook 45a's PASS, every file against it, the TF32 flags, the P1 tar), then the images
G = json.loads(GATE.read_text())
assert G['pass'] and G['dry_run'] == DRY, f'notebook 45a\'s gate did not pass: {G.get("problems")}'
SHA = {k: testcache.sha256_file(p) for k, p in FILES.items()}
for k, v in SHA.items():
    assert v == G['inputs_sha256'][k], f'{k} changed since notebook 45a checked it ({v[:12]}...): stop'
assert testcache.is_ready(CACHE, 'p1_subset'), 'p1_subset: no verified tar on Drive'
assert json.loads(testcache.paths(CACHE, 'p1_subset')[1].read_text())['tar_sha256'] == G['p1_tar_sha256'], \
    'the P1 tar is not the main run\'s: stop'
TF32 = fp32det.check_tf32()   # PyTorch's defaults, as notebooks 39 and 43
check_cap()
t = time.time()
P1_ROWS = testcache.stage(CACHE, 'p1_subset', LOCAL / 'tar')   # every member checked against the manifest
STAGE_MIN = round((time.time() - t) / 60, 2)
BY = {r['uid']: r for r in P1_ROWS}
P512 = precision.p1_sample(P1_ROWS, per_class=fp32det.P512_PER_CLASS, seed=SEED)
CONFIRM = fp32det.confirm_uids(P1_ROWS)
assert precision.list_sha256(P512) == G['lists']['p512'], 'not notebook 39\'s 512 images: stop'
assert precision.list_sha256(CONFIRM) == G['lists']['confirm'] and CONFIRM == G['confirm_uids'], \
    'not the fixed confirmation list: stop'
DIST = harmonize.QualityDistribution.from_dict(
    json.loads(QUALITY_FILE.read_text())['result']['quality_distribution_genimage_real']['table'])
PROBE = clip_probe.ProbeHead.from_state(torch.load(PROBE_FILE, weights_only=True)['head']).to(DEVICE)
PREC = json.loads(PRECISION_FILE.read_text())
CAUSE = json.loads(CAUSE_FILE.read_text())
INPUTS = {'gate_sha256': testcache.sha256_file(GATE), 'files_sha256': SHA, 'p1_tar_sha256': G['p1_tar_sha256'],
          'p1_images': len(P1_ROWS), 'p512_sha256': G['lists']['p512'], 'confirm_sha256': G['lists']['confirm']}
print(f'inputs verified: {len(P1_ROWS)} P1 images staged in {STAGE_MIN} min | TF32 {TF32} | confirmation '
      f'{len(CONFIRM)} images', since_start())"""

C05 = r"""# Cell 5: the state, saved after every step; then the guard (full fp32, notebook 39's 8 guard images)
STOPPED, GUARD, MAIN, CONF = None, None, {'status': 'not started'}, {'status': 'not started'}


def save():
    RESULT.write_text(json.dumps({
        'step': STEP, 'dry_run': DRY, 'seed': SEED, 'hardware': {'gpu': GPU or 'cpu'}, 'main_record': 'bf16 (unchanged)',
        'post_hoc': True, 'precision': {'network': 'fp32 (no autocast)', 'views': 'fp32 (eval_precision)',
                                        'probe': 'fp32 features from the same pass; its head always computes in fp32',
                                        'tf32': TF32},
        'inputs': INPUTS, 'stopped': STOPPED, 'guard': GUARD, 'main': MAIN, 'confirmation': CONF,
        'budget': {'d_cap_cu': D_CAP, 'spare_cu': SPARE_CU, 'balance_factor': BALANCE_FACTOR, 'first_balance': FIRST_BALANCE, 'spend': SPEND,
                   'spent_before_cu': SPENT, 'stop_at_cu': STOP_AT, 'session': SESSION, 'estimates': EST,
                   'used_by_balance_estimate': round(used_by_balance(), 3)},
        'session': info, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')},
        indent=1, default=str))


MODEL = runner.load_trained(cfg.model, BEST['detection'], DEVICE)
try:
    check_cap()
    amp, views = fp32det.FP32
    runner.set_amp_dtype(amp); MODEL.views.eval_precision = views
    _stored = PREC['records']['detection/p1/fp32']
    _g = precision.repro_uids(_stored)
    t = time.time()
    GUARD = precision.reproduces(precision.score(runner.joint_predictor(MODEL, None, DEVICE),
                                                 [testsets.file_item(BY[u], version='raw') for u in _g], DEVICE), _stored)
    GUARD['seconds'] = round(time.time() - t, 1)
    if not GUARD['pass']:
        STOPPED = 'the guard failed: this session does not reproduce notebook 39\'s fp32 record'
except phasec.StopAtCap as e:
    STOPPED = f'stopped: {e}'
except Exception as e:   # recorded: the compute record and the release still happen
    STOPPED = f'the guard failed: {type(e).__name__}: {e}'
save()
print('guard:', {k: v for k, v in (GUARD or {}).items() if k != 'differences'}, '|', STOPPED or 'passed', since_start())"""

C06 = r"""# Cell 6: the main pass in full fp32 (P1 raw, then harmonized), the model and its probe in one pass, in saved parts
PROV = {'label': 'full fp32 (network without autocast, eval_precision fp32); post hoc, ANALYSIS_PLAN 31 Dec 2026',
        'code': phasec.code_tree(REPO, CODE_PATHS), 'checkpoint': SHA['detection_checkpoint'], 'probe': SHA['probe'],
        'tar': G['p1_tar_sha256'], 'quality_table': SHA['quality_table'], 'precision': list(fp32det.FP32), 'tf32': TF32,
        'gpu': session.gpu_type(GPU), 'prefetch': PREFETCH, 'tile_batch': tiles.TILE_BATCH, 'chunk': CHUNK_MAIN}


def write_rows(path, rows):   # notebook 17's CSV writer: sorted columns, dict values as JSON
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}), extrasaction='raise')
        w.writeheader()
        w.writerows({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in rows)


def main_pass(clock=time.time):
    predict = runner.joint_predictor(MODEL, PROBE, DEVICE)
    recs, st = [], {}
    for version, rs in (('raw', P1_ROWS), ('harmonized', [r for r in P1_ROWS if r['label'] == 'generated'])):
        score = lambda part, v=version: runner.p1_pass(
            predict, phasec.prefetch(testsets.file_item_tasks(part, version=v, dist=DIST), **PREFETCH), DEVICE, fp32det.NAMES, v)
        r, st[version] = phasec.chunked_score(f'p1_{version}', rs, score, part_dir=PARTS, provenance=PROV, chunk=CHUNK_MAIN,
                                              deadline=DEADLINE, first_margin_s=0.0 if DRY else 600.0, clock=clock)
        recs += r
    recs += [{**r, 'version': 'harmonized'} for r in recs if r['version'] == 'raw' and r['label'] == 'real']
    return recs, st


if not STOPPED:
    if DRY:   # the in-block deadline: the raw block stops after one part (kept), then the session "resumes"
        _calls = {'n': 0}
        def _jump():
            _calls['n'] += 1
            return time.time() + (10**7 if _calls['n'] > 3 else 0)
        try:
            main_pass(_jump)
            raise AssertionError('the dry deadline did not stop the main pass')
        except phasec.StopAtCap as e:
            print('dry run: stopped as planned:', str(e)[:80])
    try:
        check_cap()
        MAIN = {'status': 'running'}
        RECS, MAIN_STATS = main_pass()
        write_rows(CSV_OUT, phasec.strip_hist(RECS))
        _tab = cp4.p1_table(RECS)
        MAIN = {'status': 'done', 'csv': CSV_OUT.name, 'csv_sha256': testcache.sha256_file(CSV_OUT), 'records': len(RECS),
                'stats': MAIN_STATS, 'provenance': PROV,
                'mean_acc': {h: {v: t['mean_acc'] for v, t in vs.items()} for h, vs in _tab.items()}}
    except phasec.StopAtCap as e:
        STOPPED = f'stopped in the main pass: {e}'
        MAIN = {'status': 'stopped', 'reason': str(e)}
    except Exception as e:   # recorded, never raised: the result, the compute record and the release still happen
        STOPPED = f'failed in the main pass: {type(e).__name__}: {e}'
        MAIN = {'status': 'failed', 'reason': f'{type(e).__name__}: {e}'}
    finally:
        MODEL.views.eval_precision = None
        runner.set_amp_dtype('bf16')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    save()
print('main pass:', MAIN['status'], {k: MAIN[k] for k in ('records', 'mean_acc') if k in MAIN}, '|', STOPPED or '', since_start())"""

C07 = r"""# Cell 7: the confirmation of the view fix (bf16 views + fp32 network, both models, 2,000 images), last and only if it fits
CONF_RECS = {}
if STOPPED:
    CONF = {'status': 'not run: the main pass has not finished'}
elif not DRY and left_by_balance() < EST['confirm']['by_balance']:
    CONF = {'status': f"not run: does not fit the cap ({left_by_balance():.2f} CU left before the stop, "
                      f"{EST['confirm']['by_balance']} needed)"}
else:
    CONF = {'status': 'running', 'setting': precision.KEY_SETTING, 'list_sha256': G['lists']['confirm'], 'guard': {}}
    del MODEL
    try:
        for mk in ('detection', 'unified'):
            check_cap()
            model = runner.load_trained(cfg.model, BEST[mk], DEVICE)
            predict = runner.joint_predictor(model, None, DEVICE)
            amp, views = fp32det.KEY
            runner.set_amp_dtype(amp); model.views.eval_precision = views
            try:
                _stored = CAUSE['records'][f'{mk}/{precision.KEY_SETTING}']
                _g = precision.repro_uids(_stored)
                CONF['guard'][mk] = precision.reproduces(
                    precision.score(predict, [testsets.file_item(BY[u], version='raw') for u in _g], DEVICE), _stored)
                if not CONF['guard'][mk]['pass']:
                    raise RuntimeError(f'{mk}: the guard failed (notebook 43\'s key-setting records are not reproduced)')
                prov = {'label': 'key setting (bf16 views, fp32 network); confirmation, ANALYSIS_PLAN 31 Dec 2026',
                        'code': PROV['code'], 'checkpoint': SHA[f'{mk}_checkpoint'], 'tar': G['p1_tar_sha256'],
                        'precision': list(fp32det.KEY), 'tf32': TF32, 'gpu': PROV['gpu'], 'chunk': CHUNK_CONFIRM}
                score = lambda part, p=predict: (precision.score(
                    p, phasec.prefetch(testsets.file_item_tasks(part, version='raw'), **PREFETCH), DEVICE), {})
                CONF_RECS[mk], CONF[f'{mk}_stats'] = phasec.chunked_score(
                    f'confirm_{mk}', [BY[u] for u in CONFIRM], score, part_dir=PARTS, provenance=prov, chunk=CHUNK_CONFIRM,
                    deadline=DEADLINE, first_margin_s=0.0 if DRY else 300.0)
            finally:
                model.views.eval_precision = None
                runner.set_amp_dtype('bf16')
                del model, predict
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        CONFIRM_FILE.write_text(json.dumps({'list_sha256': G['lists']['confirm'], 'setting': precision.KEY_SETTING,
                                            'records': CONF_RECS}))
        CONF.update(status='done', records_file=CONFIRM_FILE.name, records_sha256=testcache.sha256_file(CONFIRM_FILE))
    except phasec.StopAtCap as e:
        CONF['status'] = f'stopped: {e}'
    except Exception as e:   # a failed guard or an error: recorded; the compute record and the release still happen
        CONF['status'] = f'failed: {type(e).__name__}: {e}'
save()
print('confirmation:', CONF['status'], {k: {a: b for a, b in v.items() if a != 'differences'} for k, v in CONF.get('guard', {}).items()},
      since_start())"""

C08 = r"""# Cell 8: the compute record and the release (always reached), then the dry-run checks
COMPUTE = session.finish(CK, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'session': SESSION, 'est_cu': EST_CU, 'd_cap_cu': D_CAP,
                                'spare_cu': SPARE_CU, 'spent_before_cu': SPENT, 'stop_at_cu': STOP_AT,
                                'balance_factor': BALANCE_FACTOR, 'stopped': STOPPED, 'main': MAIN['status'],
                                'confirmation': CONF['status'], 'result_sha256': testcache.sha256_file(RESULT)})
session.close_entry(LEDGER, LEDGER_IN, MY_ENTRY, T0, RATE, BALANCE_FACTOR)
print('saved', RESULT.name, '| main', MAIN['status'], '| confirmation', CONF['status'], '|', STOPPED or 'not stopped')
if not DRY:
    from google.colab import drive as _drive
    _drive.flush_and_unmount()
RELEASED = session.release(DRY)
if DRY:
    _r = json.loads(RESULT.read_text())
    assert _r['stopped'] is None and _r['guard']['pass'], (_r['stopped'], _r['guard'])
    assert _r['main']['status'] == 'done' and _r['main']['records'] == 2 * (len(P1_ROWS) + len(P1_ROWS)), _r['main']
    assert _r['main']['stats']['raw']['parts_reused'] >= 1   # the stopped part was kept and reused
    assert _r['confirmation']['status'] == 'done' and all(g['pass'] for g in _r['confirmation']['guard'].values())
    assert all(len(v) == len(CONFIRM) for v in CONF_RECS.values())
    _rows = list(csv.DictReader(open(CSV_OUT)))
    assert {r['head'] for r in _rows} == set(fp32det.NAMES.values()) and {r['version'] for r in _rows} == {'raw', 'harmonized'}
    print('dry run: all checks passed')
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
    code("c08", C08),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=META))
