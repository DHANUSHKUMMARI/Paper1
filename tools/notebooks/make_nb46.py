"""Generator for ``notebooks/46_stage3b_scoring.ipynb``: Stage 3b's scoring session on an L4 (ANALYSIS_PLAN,
31 Dec 2026 and 1 Jan 2027, post hoc): RADAR, then Mesorch, on the 1,500 OpenSDID partial fakes, at 0.5
with per-image score histograms, under the RADAR authors' package versions. It reads notebook 46c's gate
under the amended rule of 1 Jan 2027 (Dhanush changed it after the gate FAILED in 46a and 46c: the mean
score inside the box above the mean outside on RADAR's example) and refuses any file whose hash differs.
Cap 4.5 CU by balance for notebooks 46a, 46c, 46 and 46b together, stopping with 0.4 to spare. The
paired intervals are computed on CPU by notebook 46b. Change notebook 46 only here, then run
``python tools/notebooks/make_nb46.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01, C04  # noqa: E402
from make_nb46c import C01B  # noqa: E402  (authors' versions, installed before torch)
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/46_stage3b_scoring.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 46 · Stage 3b scoring (L4): RADAR, then Mesorch, on the 1,500 OpenSDID partial fakes

**Plan:** ANALYSIS_PLAN, "31 Dec 2026 — Stage 3b plan" and "1 Jan 2027 — Stage 3b: RADAR scored with its failed check disclosed", both written before any OpenSDID image was scored by either system. **Post hoc.** Nothing here is tuned; every result is reported whichever way it goes.

**RADAR's gate was changed after it failed (Dhanush, 1 Jan 2027).** The pre-registered check failed twice (notebooks 46a and 46c): on its own example RADAR marks no pixel at 0.5. The plan said to drop RADAR; Dhanush changed the rule after seeing that result and the 5 fidelity images. The check now needs only the **mean score inside the box above the mean outside** (46c: 3.7e-7 against 4.3e-8). Both FAIL files are kept. Every RADAR number is reported as "released weights, as run by us" with the failed check beside it, and **no lead over RADAR is claimed**.

**Approved (Dhanush, 31 Dec 2026; unchanged on 1 Jan 2027):** **cap 4.5 CU by balance** for notebooks 46a, 46c, 46 and 46b together (0.05 used by 46a and 46c), **stop at 4.1** (0.4 spare). Estimate for this notebook: **3.93 CU by balance** (about 58 min on the L4). BR-Gen is not approved. **Run only after Dhanush confirms the GPU run.**

**Runtime: L4 GPU** (Runtime → Change runtime type → L4), **fresh**. It refuses another GPU. Cell 1b installs the RADAR authors' versions (torch 2.8.0, torchvision 0.23.0, transformers 4.57.1, about 3 GB) before torch is imported, as in notebook 46c, and stops if torch was already imported.

**It refuses to start unless:**
- notebook 46c's gate passes **under the 1 Jan 2027 rule** (only the RADAR polarity problem may be set aside, and only if the mean inside is above the mean outside; weights_only loads and fidelity must pass) and its installed versions are the ones installed here;
- notebook 46a's FAIL file is still there (it is kept and hashed);
- the frozen list and the `opensdid` tar are notebook 40's, image by image;
- every downloaded file (weights, Depth-Anything, the IMDL-BenCo wheel, DINOv2's file) has the SHA-256 notebook 46a recorded; the code is at the pinned commits;
- PyTorch's TF32 settings are the defaults (fp32 as the official scripts).

**Order:**
1. RADAR's direction on its own example, once more on this GPU (same rule; nothing is scored if the mean inside is not above the mean outside);
2. **RADAR** on the 1,500 partial fakes (896 × 896, fp32, threshold 0.5, never flipped);
3. **Mesorch** on the same images (512 × 512, fp32, threshold 0.5), **only if what it still needs (0.83 CU by balance: scoring and records; its downloads are done in cell 5) fits** before the stop.

**Timing:** each system's first 50 images are timed. If the rest would pass the stop at that pace, the system stops there; what is scored is kept and resumes in a new session.

**Saving:** each image's counts at 0.5 and its score histograms inside and outside the true mask go to Drive as they are made; a restart resumes. The compute record is always written and the runtime always released.

**Balance:** type the balance Colab shows now into `CU_BALANCE_START` (cell 2). If it is unchanged since the last session, write why in `BALANCE_OVERRIDE`; the earlier sessions' use is then counted by rate.

**How to run:** set the runtime to **L4** and type the balance in cell 2 **before connecting**, then **Run all** once.

**Results** (send to Claude):
- `Paper 1/runs/opensdid/stage3b_scoring.json` and `opensdid_radar.jsonl`, `opensdid_mesorch.jsonl` beside it;
- `compute_stage3b_scoring.json`;
- the balance, read after you **disconnect the runtime**. Then run notebook 46b (CPU) for the paired intervals."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first), then the download tools
import datetime, json, logging, os, pickle, shutil, subprocess, sys, tempfile, time
from pathlib import Path
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
logging.basicConfig(level=logging.INFO, force=True)
if not DRY:
    import importlib.util as _iu
    _need = [p for p in ('gdown', 'albumentations') if _iu.find_spec(p) is None]
    if _need:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *_need], check=True)
import numpy as np, torch
from eviground.baselines import fake, fake3b, stage3b, upstream
from eviground.data import opensdid, testcache
from eviground.env import get_paths, session_info
from eviground.eval import fp32det, phasec, stage3d
from eviground.utils import session
sys.path.insert(0, REPO)
from reporting import stage3b_outcomes

SEED = 42
STEP = ('Stage 3b scoring (L4): RADAR and Mesorch on the OpenSDID partial fakes under the authors\' versions '
        '(plans of 31 Dec 2026 and 1 Jan 2027; RADAR\'s gate changed after it failed)')
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
BALANCE_OVERRIDE = ''          # only if the balance really is unchanged since the last session: write why
D_CAP = 4.5                    # notebooks 46a, 46c, 46 and 46b together, by balance (Dhanush, 31 Dec 2026 and 1 Jan 2027)
SPARE_CU = 0.4                 # every notebook stops with 0.4 CU to spare
BALANCE_FACTOR = 1.48          # cautious balance CU per rate CU (notebook 39)
RATE = session.CU_RATES['L4']
EST_CU = 3.93                  # by balance (plan): setup 9, install 5, downloads 8, example 0.5, RADAR 22.5, Mesorch 11.2, records 2 min
MESORCH_EST_CU = 0.83          # by balance: scoring 11.2 + records 1 min; its downloads are done in cell 5 (1 Jan 2027)
CHUNK = 50                     # images per write to Drive; the first chunk of each system is timed
STAGE_TRIES = 3
BASELINES = []                 # notebook 24b's staging cell runs with no Tranche 1 baseline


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
    _dry = Path(tempfile.gettempdir()) / 'eviground_stage3b_dry'
    _g46a = _dry / 'drive' / 'Paper 1' / 'runs' / 'opensdid' / 'stage3b_gate.json'
    assert _g46a.is_file(), 'run notebook 46a\'s dry run first'
    _g46c = _g46a.with_name('stage3b_gate_authors_versions.json')   # the dry world's stand-in for notebook 46c's gate
    _g = json.loads(_g46a.read_text())
    _g46c.write_text(json.dumps({**_g, 'installed': INSTALLED, 'author_versions': AUTHOR_VERSIONS,
                                 'rerun_of': 'stage3b_gate.json (dry run)'}, indent=1))
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 22.70
    EST_CU, MESORCH_EST_CU = 0.0, 0.0
paths.ensure()
OUT = paths.runs / 'opensdid'
FROZEN_DRIVE = OUT / 'opensdid_frozen_list.json'
FROZEN_REPO = Path(REPO) / 'docs' / 'frozen' / 'opensdid_frozen_list.json'
CACHE = paths.runs / 'cache' / 'tests'
BASELINE_DIR = paths.runs / 'baselines'
W_DIR = {'radar': BASELINE_DIR / 'radar', 'mesorch': BASELINE_DIR / 'mesorch'}
HASHES = BASELINE_DIR / 'stage3b_files_sha256.json'
LEDGER = OUT / 'stage3b_sessions.json'
GATE = OUT / 'stage3b_gate_authors_versions.json'   # notebook 46c's gate, read under the 1 Jan 2027 rule
GATE_46A = OUT / 'stage3b_gate.json'                 # notebook 46a's FAIL file: kept and hashed, not used
RESULT = OUT / 'stage3b_scoring.json'
COMPUTE_NAME = 'compute_stage3b_scoring.json'
LOGS = {'radar': OUT / 'opensdid_radar.jsonl', 'mesorch': OUT / 'opensdid_mesorch.jsonl'}
LOCAL = paths.local_data / 'stage3b'
UPSTREAM_DIR = (LOCAL / 'upstream') if DRY else Path('/content/upstream')
TARS = ['opensdid']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DRY:
    FROZEN_REPO = LOCAL / 'repo_frozen_list.json'
for d in (OUT, LOCAL):
    d.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| device', DEVICE, '| dry run', DRY)"""

C03 = r"""# Cell 3: the budget (notebook 46a's session counts), the balance check and the pre-flight
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'runs on an L4; the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
assert LEDGER.is_file() and GATE.is_file() and GATE_46A.is_file(), 'notebooks 46a and 46c must have run (both gate files kept)'
GATE_IN = json.loads(GATE.read_text())
GATE_RULE = stage3b.amended_gate(GATE_IN)   # 1 Jan 2027: only the RADAR polarity problem may be set aside
assert GATE_RULE['pass'], f"notebook 46c's gate fails even under the 1 Jan 2027 rule: {GATE_RULE['problems']} (tell Claude)"
assert GATE_IN['author_versions'] == AUTHOR_VERSIONS and GATE_IN['installed'] == INSTALLED, \
    f"the versions installed here {INSTALLED} are not notebook 46c's {GATE_IN['installed']} (tell Claude)"
SEEN = stage3b.seen_uids(GATE_IN)           # the 5 fidelity images, seen before the rule was changed
assert DRY or len(SEEN) == 5, f'notebook 46c\'s gate lists {len(SEEN)} fidelity images, not 5 (tell Claude)'
GATES_KEPT = {'46a': {'file': GATE_46A.name, 'sha256': testcache.sha256_file(GATE_46A), 'pass': json.loads(GATE_46A.read_text())['pass']},
              '46c': {'file': GATE.name, 'sha256': testcache.sha256_file(GATE), 'pass': GATE_IN['pass']}}
LEDGER_IN = json.loads(LEDGER.read_text())
BALANCE_CHECK = session.check_balance(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_OVERRIDE)
SPEND = session.run_spent(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_CHECK['override'])
SPENT = SPEND['spent']                               # the run's use so far, by balance (by rate under an override)
STOP_AT = round(D_CAP - SPENT - SPARE_CU, 2)          # this session stops here, by balance
assert EST_CU <= STOP_AT, f'the estimate {EST_CU} CU does not fit: {STOP_AT} CU before the stop (tell Claude)'
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
SESSION = sum(s['notebook'] == '46' for s in LEDGER_IN['sessions']) + 1
MY_ENTRY = {'notebook': '46', 'session': SESSION, 'balance_start': CU_BALANCE_START,
            'balance_override': BALANCE_CHECK['override'], 'stop_at': STOP_AT, 'git_commit': info['git_commit'],
            'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
LEDGER_IN['sessions'].append(MY_ENTRY)
LEDGER.write_text(json.dumps(LEDGER_IN, indent=1))


def used_by_balance():
    return (time.time() - T0) / 3600 * RATE * BALANCE_FACTOR


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise phasec.StopAtCap(f'about {used_by_balance():.2f} CU used by balance this session; the stop is {STOP_AT} '
                               f'(cap {D_CAP}, {SPENT} spent, {SPARE_CU} spare). Scored images are kept; run again to resume')


def since_start():
    return f'{(time.time() - T0) / 60:.1f} min since the runtime started'


PREFLIGHT = session.preflight(
    {'notebook': f'46 Stage 3b scoring, session {SESSION}', 'result file': RESULT, 'run spent (CU, by balance)': SPENT,
     'spend counted by': SPEND['source'], 'this session stops at (CU, by balance)': STOP_AT},
    paths={'frozen list (committed)': FROZEN_REPO, 'gate (notebook 46c, 1 Jan 2027 rule)': GATE, 'gate (notebook 46a, FAIL, kept)': GATE_46A},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)"""

C05 = r"""# Cell 5: the inputs (frozen list, images, code, files, TF32); nothing is scored unless every check passes
FROZEN = json.loads(FROZEN_REPO.read_text())
assert json.loads(FROZEN_DRIVE.read_text())['list_sha256'] == FROZEN['list_sha256'] == GATE_IN['frozen_list_sha256'], \
    'the frozen list differs from the committed one or from the gate\'s: stop'
assert TAR_SHA['opensdid'] == FROZEN['tar']['tar_sha256'], 'the opensdid tar is not the one notebook 40 wrote: stop'
ROWS_OSD = stage3d.check_staged(ROWS['opensdid'], FROZEN)
_order = {it['key']: i for i, it in enumerate(FROZEN['items'])}
PARTIAL = sorted((r for r in ROWS_OSD if r['cell'] == opensdid.PARTIAL_FAKE), key=lambda r: _order[r['uid']])
META = {r['uid']: r for r in PARTIAL}
ROOTS, FILES = {}, {}
if DRY:   # notebook 46a's fake repositories, pinned again
    ROOTS, BENCO_TF = fake3b.reuse(UPSTREAM_DIR, W_DIR['radar'], W_DIR['mesorch'] / stage3b.PINS['mesorch']['weights'][0]['file'], 112)
    DINO_DIR = DEPTH_DIR = None
else:
    for _n in ('radar', 'mesorch'):
        ROOTS[_n] = stage3b.clone(stage3b.PINS[_n]['repo'], stage3b.PINS[_n]['commit'], UPSTREAM_DIR / _n)
    _d = stage3b.PINS['radar']['dinov2']
    DINO_DIR = stage3b.clone(_d['repo'], _d['commit'], UPSTREAM_DIR / 'dinov2')
    DEPTH_DIR, FILES['depth-anything/model.safetensors'] = stage3b.depth_snapshot(LOCAL / 'depth_anything')
    _b = stage3b.PINS['mesorch']['benco']
    subprocess.run([sys.executable, '-m', 'pip', 'download', '-q', '--no-deps', '--only-binary', ':all:',
                    f"imdlbenco=={_b['version']}", '-d', str(LOCAL / 'wheel')], check=True)
    FILES['imdlbenco wheel'] = stage3b.wheel_record(LOCAL / 'wheel' / _b['wheel'])
    BENCO_TF = stage3b.benco_transform(LOCAL / 'wheel' / _b['wheel'], stage3b.PINS['mesorch']['image_size'], LOCAL / 'benco')
SIZE = {n: stage3b.PINS[n]['image_size'] for n in ('radar', 'mesorch')}
assert SIZE == GATE_IN['image_size'], f"image sizes {SIZE} differ from the gate's {GATE_IN['image_size']}"
for _n in ('radar', 'mesorch'):
    assert upstream.head(ROOTS[_n]) == GATE_IN['code'][_n]['commit'] == stage3b.PINS[_n]['commit'], f'{_n}: not the gate\'s commit'
    for _w in stage3b.PINS[_n]['weights']:
        FILES[f"{_n}/{_w['file']}"] = stage3b.file_record(W_DIR[_n] / _w['file'], _w['bytes'])
assert HASHES.is_file(), 'no hash record from notebook 46a: run 46a first (tell Claude)'
RADAR_CKPT = W_DIR['radar']
MESORCH_CKPT = W_DIR['mesorch'] / stage3b.PINS['mesorch']['weights'][0]['file']
TF32 = fp32det.check_tf32()   # PyTorch's defaults (matmul off, cuDNN on), as the official scripts run
HEADER = lambda name: {'frozen_list_sha256': FROZEN['list_sha256'], 'system': name, 'precision': 'fp32, TF32 defaults',  # noqa: E731
                       'image_size': SIZE[name], 'threshold': stage3b.THRESHOLD, 'commit': stage3b.PINS[name]['commit']}
STATUS, STOPPED, TIMING, SECONDS, HASH_CHECK = dict.fromkeys(LOGS, 'not started'), None, {}, {}, None
POLARITY_HERE = None   # RADAR's example once more on this GPU (same 1 Jan 2027 rule)


def tidy(rec):
    m = META[rec['uid']]
    return {**rec, 'cell': m['cell'], 'cluster': m['cluster'], 'generator': m['generator'], 'label': m['label']}


def save(summaries=None):
    RESULT.write_text(json.dumps({
        'step': STEP, 'dry_run': DRY, 'seed': SEED, 'post_hoc': True, 'hardware': {'gpu': GPU or 'cpu'},
        'inputs': {'frozen_list_sha256': FROZEN['list_sha256'], 'opensdid_tar_sha256': TAR_SHA['opensdid'],
                   'gate_sha256': testcache.sha256_file(GATE), 'images': len(PARTIAL)},
        'gate': {'rule': GATE_RULE, 'gates_kept': GATES_KEPT, 'polarity_here': POLARITY_HERE},
        'seen_uids': SEEN, 'radar_disclosure': stage3b.RADAR_DISCLOSURE, 'installed': INSTALLED,
        'author_versions': AUTHOR_VERSIONS,
        'tf32': TF32, 'hash_check': HASH_CHECK, 'status': STATUS, 'stopped': STOPPED, 'timing_first_chunk': TIMING,
        'seconds': SECONDS, 'image_size': SIZE, 'threshold': stage3b.THRESHOLD,
        'files': {k: {'file': p.name, 'sha256': testcache.sha256_file(p)} for k, p in LOGS.items() if p.is_file()},
        'summaries_no_interval': summaries,
        'budget': {'d_cap_cu': D_CAP, 'spent_before_cu': SPENT, 'spend': SPEND, 'stop_at_cu': STOP_AT, 'spare_cu': SPARE_CU,
                   'balance_factor': BALANCE_FACTOR, 'used_by_balance_estimate': round(used_by_balance(), 3)},
        'session': info, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')},
        indent=1, default=str))


def score_system(name, predict):
    log = stage3d.ResumableLog(LOGS[name], HEADER(name))
    todo = [r for r in PARTIAL if r['uid'] not in log.done]
    t = time.time()
    for i in range(0, len(todo), CHUNK):
        check_cap()
        log.add(tidy(x) for x in stage3b.score_items(predict, [stage3d.opensdid_item(r) for r in todo[i:i + CHUNK]]))
        if i == 0:   # the first chunk is timed: stop now if the rest would pass the stop at this pace
            n = min(CHUNK, len(todo))
            TIMING[name] = stage3b.projection(time.time() - t, n, len(todo) - n, RATE, BALANCE_FACTOR)
            print(name, 'first', n, 'images:', TIMING[name])
            if not DRY and used_by_balance() + TIMING[name]['cu_by_balance_left'] > STOP_AT:
                raise phasec.StopAtCap(f"{name}: the remaining {len(todo) - n} images need about "
                                       f"{TIMING[name]['cu_by_balance_left']} CU by balance at the measured pace; "
                                       f'{used_by_balance():.2f} used, the stop is {STOP_AT}. Scored images are kept')
    SECONDS[name] = round(SECONDS.get(name, 0) + time.time() - t, 1)
    return log


save()
print(f'inputs verified: {len(PARTIAL)} partial fakes | code at the gate\'s commits | TF32 {TF32}', since_start())"""

C06 = r"""# Cell 6: RADAR (inside the pinned loaders: weights_only=True, DINOv2 and Depth-Anything at their pins); the file
# hashes are checked against notebook 46a's before the first image
try:
    with stage3b.pinned(DINO_DIR, DEPTH_DIR):
        RADAR = stage3b.radar_build(ROOTS['radar'], RADAR_CKPT, DEVICE)
    for _rec in stage3b.hub_checkpoints():
        FILES[f"torch.hub/{_rec['file']}"] = _rec
    HASH_CHECK = stage3b.fix_hashes(FILES, HASHES)
    if HASH_CHECK['recorded_now']:   # cannot happen after cell 5's check; never scored without 46a's record
        raise stage3b.Stage3bError('no hash record from notebook 46a: stop (tell Claude)')
    _pred = stage3b.radar_predictor(RADAR, DEVICE, SIZE['radar'])
    from PIL import Image
    with Image.open(ROOTS['radar'] / stage3b.PINS['radar']['example']) as _im:
        _map = _pred(np.asarray(_im.convert('RGB')))
    POLARITY_HERE = {**stage3b.polarity(_map), 'map_max': float(_map.max())}
    print('RADAR example on this runtime:', POLARITY_HERE)
    if not stage3b.direction_ok(POLARITY_HERE):   # the same 1 Jan 2027 rule; the map is never flipped
        raise stage3b.Stage3bError('RADAR direction on this runtime: the mean inside the box is not above the mean '
                                   'outside; nothing is scored (tell Claude)')
    score_system('radar', _pred)
    STATUS['radar'] = 'done'
except phasec.StopAtCap as e:
    STOPPED, STATUS['radar'] = f'RADAR: {e}', f'stopped: {e}'
except Exception as e:   # recorded: the compute record and the release still happen
    STOPPED, STATUS['radar'] = f'RADAR failed: {type(e).__name__}: {e}', f'failed: {type(e).__name__}: {e}'
finally:
    RADAR = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
save()
print('RADAR:', STATUS['radar'], since_start())"""

C07 = r"""# Cell 7: Mesorch, only if its estimate still fits before the stop
if STOPPED:
    STATUS['mesorch'] = f'not run: {STOPPED}'
elif not DRY and used_by_balance() + MESORCH_EST_CU > STOP_AT:
    STATUS['mesorch'] = f'not run: its estimate {MESORCH_EST_CU} CU does not fit ({used_by_balance():.2f} used, stop {STOP_AT})'
else:
    try:
        MESORCH, MESORCH_KEYS = stage3b.mesorch_build(ROOTS['mesorch'], MESORCH_CKPT, DEVICE, SIZE['mesorch'])
        score_system('mesorch', stage3b.mesorch_predictor(MESORCH, BENCO_TF, DEVICE))
        STATUS['mesorch'] = 'done'
    except phasec.StopAtCap as e:
        STOPPED, STATUS['mesorch'] = f'Mesorch: {e}', f'stopped: {e}'
    except Exception as e:
        STOPPED, STATUS['mesorch'] = f'Mesorch failed: {type(e).__name__}: {e}', f'failed: {type(e).__name__}: {e}'
    finally:
        MESORCH = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
save()
print('Mesorch:', STATUS['mesorch'], since_start())"""

C08 = r"""# Cell 8: point summaries without intervals (notebook 46b computes the paired intervals on CPU), the compute record
# and the release (always reached), then the dry-run checks
SUMMARIES = {}
for name, p in LOGS.items():   # one system's failure keeps the others (notebook 46b recomputes them all)
    try:
        recs = stage3d.ResumableLog(p, HEADER(name)).records if p.is_file() else []
        if recs:
            SUMMARIES[name] = {'at_0.5': stage3b_outcomes.system(recs), 'upper_bound': stage3b.upper_bound(recs)}
            s = SUMMARIES[name]['at_0.5']
            print(f"{name}: {s['images']} images | pooled MCC {s['pooled_mcc']:.4f} IoU {s['pooled_iou']:.4f} at 0.5 | "
                  f"{SUMMARIES[name]['upper_bound']['label']}: {SUMMARIES[name]['upper_bound']['pooled_mcc']:.4f} "
                  f"at {SUMMARIES[name]['upper_bound']['threshold']}")
    except Exception as e:
        SUMMARIES[name] = {'error': f'{type(e).__name__}: {e}'}
save(SUMMARIES)
try:   # the release below is reached even if the record or the Drive flush fails
    COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                             extra={'git_commit': info['git_commit'], 'session': SESSION, 'est_cu': EST_CU, 'd_cap_cu': D_CAP,
                                    'spent_before_cu': SPENT, 'spend': SPEND, 'stop_at_cu': STOP_AT,
                                    'balance_factor': BALANCE_FACTOR, 'stopped': STOPPED, 'status': STATUS,
                                    'result_sha256': testcache.sha256_file(RESULT)})
    session.close_entry(LEDGER, LEDGER_IN, MY_ENTRY, T0, RATE, BALANCE_FACTOR)
    print('saved', RESULT.name, '| status', STATUS, '|', STOPPED or 'not stopped')
    if not DRY:
        from google.colab import drive as _drive
        _drive.flush_and_unmount()
except Exception as e:
    COMPUTE = None
    print(f'compute record or Drive flush failed: {type(e).__name__}: {e} (tell Claude)')
RELEASED = session.release(DRY)
if DRY:
    _r = json.loads(RESULT.read_text())
    assert _r['stopped'] is None and set(_r['status'].values()) == {'done'}, _r['status']
    for name in LOGS:
        recs = stage3d.ResumableLog(LOGS[name], HEADER(name)).records
        assert len(recs) == len(PARTIAL) and all(len(x['hist_pos']) == 1000 and x['counts'] for x in recs), name
        assert _r['summaries_no_interval'][name]['upper_bound']['label'].startswith('upper bound')
    assert _r['hash_check']['recorded_now'] is False and set(TIMING) == set(LOGS)
    assert _r['gate']['rule']['pass'] and set(_r['gate']['gates_kept']) == {'46a', '46c'} and _r['seen_uids'] == SEEN and SEEN
    assert _r['gate']['polarity_here'] is not None and _r['radar_disclosure'].startswith('RADAR, released weights')
    assert stage3d.ResumableLog(LOGS['radar'], HEADER('radar')).done == set(META)   # a restart has nothing left to do
    print('dry run: all checks passed')
print('Now disconnect the runtime, then read the balance. Then run notebook 46b (CPU).')"""

CELLS = [
    md("c00", C00),
    code("c01", C01),
    code("c01b", C01B),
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
