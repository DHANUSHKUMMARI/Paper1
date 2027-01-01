"""Generator for ``notebooks/46a_stage3b_gate.ipynb``: Stage 3b's CPU gate (ANALYSIS_PLAN, 31 Dec 2026,
post hoc): RADAR's and Mesorch's code and weights at the pinned commits, downloaded and hashed; every
checkpoint loaded with weights_only=True; RADAR's polarity check on its own example; the fidelity check
on 5 OpenSDID partial fakes; a PASS or FAIL gate file for notebook 46 (L4). Cap 4.5 CU by balance for
notebooks 46a and 46 together, stopping with 0.4 to spare. Change notebook 46a only here, then run
``python tools/notebooks/make_nb46a.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# notebook 24b's cells: clone and install (C01); staging with retries (C04, with no Tranche 1 baseline)
from make_nb24b import C01, C04  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/46a_stage3b_gate.ipynb"
META = {**METADATA, "colab": {"provenance": []}}

C00 = r"""# 46a · Stage 3b gate (CPU): RADAR and Mesorch, code, weights, weights_only loads, polarity and fidelity

**Plan:** ANALYSIS_PLAN, "31 Dec 2026 — Stage 3b plan" with the changes of that day, written before any OpenSDID image was scored by either system. **Post hoc**: both systems were added after the main results were known.

**Approved (Dhanush, 31 Dec 2026):** RADAR and Mesorch on the 1,500 OpenSDID partial fakes, **cap 4.5 CU by balance** for notebooks 46a, 46 and 46b together, **stop at 4.1** (0.4 spare). This notebook stops at 0.3 at the latest; it is estimated under 0.1. BR-Gen is not approved.

**Runtime: CPU** (Runtime → Change runtime type → CPU). No GPU is used here.

**What it does, in order (nothing is scored on OpenSDID here except the 5 fidelity images):**
1. checks the frozen list and stages the `opensdid` tar;
2. clones RADAR, Mesorch and DINOv2 at the pinned commits; downloads Depth-Anything-V2-Base at the pinned revision (SHA-256 checked) and the IMDL-BenCo 0.1.46 wheel (SHA-256 checked);
3. downloads the official weights from the authors' public Google Drive folders to `Paper 1/runs/baselines/radar` and `.../mesorch` (byte counts checked) and records every file's SHA-256 in `stage3b_files_sha256.json` (a later session stops if any differs);
4. loads every checkpoint with **weights_only=True**, including the scripts' own calls and DINOv2's file. **If a load fails, the gate FAILS: tell Claude.** Nothing is loaded another way;
5. **polarity:** RADAR on its own example (`examples/example_tampered.png`): the mean score and the share at 0.5 inside the fixed box (the motorcycle) must both be above the outside. Otherwise the gate FAILS; the map is never flipped;
6. **fidelity:** the first 5 partial fakes of the frozen list, official path against ours, batch size 1 in both: largest difference ≤ 1e-3 **and** ≥ 99.99% of 0.5-threshold labels equal, for each image and each system.

**Balance:** type the balance Colab shows now into `CU_BALANCE_START` (cell 2). If it is unchanged since the last session (the display lags, or units were bought), write why in `BALANCE_OVERRIDE`; the earlier sessions' use is then counted by rate.

**How to run:** set the runtime to **CPU** and type the balance in cell 2 **before connecting**, then **Run all** once.

**Results** (send to Claude):
- `Paper 1/runs/opensdid/stage3b_gate.json` (PASS or FAIL, every number);
- `Paper 1/runs/baselines/stage3b_files_sha256.json`;
- `compute_stage3b_gate.json`;
- the balance, read after you **disconnect the runtime**."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first), then the download tools
import datetime, json, logging, os, pickle, shutil, subprocess, sys, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
if not DRY:   # Colab ships both; installed only if missing (the version is recorded)
    import importlib.util as _iu
    _need = [p for p in ('gdown', 'albumentations') if _iu.find_spec(p) is None]
    if _need:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *_need], check=True)
import numpy as np, torch
from eviground.baselines import fake, fake3b, stage3b, upstream
from eviground.data import opensdid, testcache
from eviground.env import get_paths, session_info
from eviground.eval import stage3d
from eviground.utils import session

SEED = 42
STEP = 'Stage 3b gate (CPU): RADAR and Mesorch code, weights, weights_only loads, polarity and fidelity (plan of 31 Dec 2026)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
BALANCE_OVERRIDE = ''          # only if the balance really is unchanged since the last session: write why
D_CAP = 4.5                    # notebooks 46a, 46 and 46b together, by balance (Dhanush, 31 Dec 2026)
SPARE_CU = 0.4                 # every notebook stops with 0.4 CU to spare
OWN_CAP = 0.3                  # this CPU notebook stops here at the latest, by balance
BALANCE_FACTOR = 1.48          # cautious balance CU per rate CU (notebook 39)
RATE = session.CU_RATES['cpu']
EST_CU = 0.1                   # by balance: about 50 min of CPU (1.5 GB of downloads; RADAR 11 times at 896 x 896)
FIDELITY_IMAGES = 5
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
    _dry = Path(tempfile.gettempdir()) / 'eviground_stage3b_dry'   # notebook 46 reuses this world
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 22.78
    EST_CU = 0.0
paths.ensure()
OUT = paths.runs / 'opensdid'
FROZEN_DRIVE = OUT / 'opensdid_frozen_list.json'
FROZEN_REPO = Path(REPO) / 'docs' / 'frozen' / 'opensdid_frozen_list.json'
CACHE = paths.runs / 'cache' / 'tests'
BASELINE_DIR = paths.runs / 'baselines'
W_DIR = {'radar': BASELINE_DIR / 'radar', 'mesorch': BASELINE_DIR / 'mesorch'}
HASHES = BASELINE_DIR / 'stage3b_files_sha256.json'
LEDGER = OUT / 'stage3b_sessions.json'
GATE = OUT / 'stage3b_gate.json'
COMPUTE_NAME = 'compute_stage3b_gate.json'
LOCAL = paths.local_data / 'stage3b'
UPSTREAM_DIR = (LOCAL / 'upstream') if DRY else Path('/content/upstream')
TARS = ['opensdid']
DEVICE = torch.device('cpu')
for d in (OUT, LOCAL, *W_DIR.values()):
    d.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| device', DEVICE, '| dry run', DRY)"""

C03 = r"""# Cell 3: in the dry run, a fake world (an opensdid tar with its frozen list); then the budget and the pre-flight
if DRY:
    fake3b.opensdid_world(LOCAL, CACHE, FROZEN_DRIVE, seed=SEED)
    FROZEN_REPO = LOCAL / 'repo_frozen_list.json'
    shutil.copy(FROZEN_DRIVE, FROZEN_REPO)
if not DRY:
    assert not torch.cuda.is_available(), 'run on a CPU runtime (Runtime -> Change runtime type -> CPU)'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
LEDGER_IN = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {'sessions': []}
BALANCE_CHECK = session.check_balance(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_OVERRIDE)
SPEND = session.run_spent(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_CHECK['override'])
SPENT = SPEND['spent']                                   # the run's use so far, by balance (by rate under an override)
STOP_AT = round(min(OWN_CAP, D_CAP - SPENT - SPARE_CU), 2)
assert EST_CU <= STOP_AT, f'the estimate {EST_CU} CU does not fit: {STOP_AT} CU before the stop (tell Claude)'
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
MY_ENTRY = {'notebook': '46a', 'balance_start': CU_BALANCE_START, 'balance_override': BALANCE_CHECK['override'],
            'stop_at': STOP_AT, 'git_commit': info['git_commit'],
            'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
LEDGER_IN['sessions'].append(MY_ENTRY)
LEDGER.write_text(json.dumps(LEDGER_IN, indent=1))


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'stop: this CPU notebook reached its stop of {STOP_AT} CU by balance (tell Claude)')


def since_start():
    return f'{(time.time() - T0) / 60:.1f} min since the runtime started'


PREFLIGHT = session.preflight(
    {'notebook': '46a Stage 3b gate (CPU)', 'gate file': GATE, 'run spent (CU, by balance)': SPENT,
     'spend counted by': SPEND['source'], 'this notebook stops at (CU, by balance)': STOP_AT},
    paths={'frozen list (committed)': FROZEN_REPO}, est_cu=EST_CU, cu_left=CU_BALANCE_START)"""

C05 = r"""# Cell 5: the frozen list and the staged images (the 5 fidelity images are the first partial fakes of the list)
PROBLEMS = []
FROZEN = json.loads(FROZEN_REPO.read_text())
assert json.loads(FROZEN_DRIVE.read_text())['list_sha256'] == FROZEN['list_sha256'], \
    'the frozen list on Drive differs from the committed one: stop'
assert TAR_SHA['opensdid'] == FROZEN['tar']['tar_sha256'], 'the opensdid tar is not the one notebook 40 wrote: stop'
ROWS_OSD = stage3d.check_staged(ROWS['opensdid'], FROZEN)
_order = {it['key']: i for i, it in enumerate(FROZEN['items'])}
PARTIAL = sorted((r for r in ROWS_OSD if r['cell'] == opensdid.PARTIAL_FAKE), key=lambda r: _order[r['uid']])
FID_ROWS = PARTIAL[:FIDELITY_IMAGES]
print(f"frozen list {FROZEN['list_sha256'][:12]} verified: {len(ROWS_OSD)} images, {len(PARTIAL)} partial fakes | "
      f"fidelity images: {[r['uid'] for r in FID_ROWS]}", since_start())"""

C06 = r"""# Cell 6: code at the pinned commits, Depth-Anything at the pinned revision, the IMDL-BenCo wheel, the official
# weights (byte counts checked); every file's SHA-256 is recorded
ROOTS, FILES = {}, {}
SIZE = {n: stage3b.PINS[n]['image_size'] for n in ('radar', 'mesorch')}
if DRY:   # tiny fake repositories (eviground.baselines.fake3b); the pins point at them
    ROOTS['radar'], _rck, _rc = fake3b.radar(UPSTREAM_DIR)
    ROOTS['mesorch'], _mck, _mc, BENCO_TF = fake3b.mesorch(UPSTREAM_DIR)
    for _w in stage3b.PINS['radar']['weights']:
        shutil.copy(_rck / _w['file'], W_DIR['radar'] / _w['file'])
    shutil.copy(_mck, W_DIR['mesorch'] / _mck.name)
    fake3b.pin(_rc, W_DIR['radar'], _mc, W_DIR['mesorch'] / _mck.name, size=112)
    SIZE = {n: stage3b.PINS[n]['image_size'] for n in ('radar', 'mesorch')}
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
    BENCO_TF = stage3b.benco_transform(LOCAL / 'wheel' / _b['wheel'], SIZE['mesorch'], LOCAL / 'benco')
for _n in ('radar', 'mesorch'):
    for _w in stage3b.PINS[_n]['weights']:
        _dest = W_DIR[_n] / _w['file']
        if not DRY:
            stage3b.gdrive_download(_w['gdrive_id'], _dest, _w['bytes'])
        FILES[f"{_n}/{_w['file']}"] = stage3b.file_record(_dest, _w['bytes'])
RADAR_CKPT = W_DIR['radar']
MESORCH_CKPT = W_DIR['mesorch'] / stage3b.PINS['mesorch']['weights'][0]['file']
CODE = {n: {'repo': stage3b.PINS[n]['repo'], 'commit': upstream.head(ROOTS[n]), 'licence': stage3b.PINS[n]['licence']}
        for n in ('radar', 'mesorch')}
if not DRY:
    CODE['dinov2'] = {'repo': stage3b.PINS['radar']['dinov2']['repo'], 'commit': upstream.head(DINO_DIR)}
    import albumentations, transformers
    CODE['versions'] = {'albumentations': albumentations.__version__, 'transformers': transformers.__version__,
                        'torch': torch.__version__}
for k, v in FILES.items():
    print(f"{k}: {v['bytes']} B sha256 {v['sha256'][:16]}")
print('code:', {k: v['commit'][:12] for k, v in CODE.items() if 'commit' in v}, since_start())"""

C07 = r"""# Cell 7: every checkpoint loaded with weights_only=True (the scripts' own torch.load calls and DINOv2's file too);
# a refused type fails the gate; then the hashes are fixed (a later session stops if any file differs)
RADAR = MESORCH = None
LOADS, MESORCH_KEYS = {}, None
try:
    with stage3b.pinned(DINO_DIR, DEPTH_DIR):
        RADAR = stage3b.radar_build(ROOTS['radar'], RADAR_CKPT, DEVICE)
    LOADS['radar'] = 'loaded, weights_only=True'
except Exception as e:   # any failed load fails the gate (recorded; nothing is loaded another way)
    LOADS['radar'] = f'failed: {type(e).__name__}: {e}'
    PROBLEMS.append(f'RADAR load: {e} (tell Claude)')
try:
    MESORCH, MESORCH_KEYS = stage3b.mesorch_build(ROOTS['mesorch'], MESORCH_CKPT, DEVICE, SIZE['mesorch'])
    LOADS['mesorch'] = 'loaded, weights_only=True'
except Exception as e:   # any failed load fails the gate (recorded; nothing is loaded another way)
    LOADS['mesorch'] = f'failed: {type(e).__name__}: {e}'
    PROBLEMS.append(f'Mesorch load: {e} (tell Claude)')
for _rec in stage3b.hub_checkpoints():
    FILES[f"torch.hub/{_rec['file']}"] = _rec
try:
    HASH_CHECK = stage3b.fix_hashes(FILES, HASHES)
except stage3b.Stage3bError as e:
    HASH_CHECK = {'error': str(e)}
    PROBLEMS.append(str(e))
print('loads:', LOADS, '| Mesorch keys:', MESORCH_KEYS, '| hashes:',
      'recorded now' if HASH_CHECK.get('recorded_now') else HASH_CHECK.get('error', 'equal to the recorded ones'), since_start())"""

C08 = r"""# Cell 8: RADAR's polarity on its own example (box fixed in the plan before any score); the map is never flipped
POLARITY = None
if RADAR is not None:
    from PIL import Image
    with Image.open(ROOTS['radar'] / stage3b.PINS['radar']['example']) as _im:
        EXAMPLE = np.asarray(_im.convert('RGB'))
    assert EXAMPLE.shape[:2] == (1366, 2048), f'the example is {EXAMPLE.shape[:2]}, the plan fixed the box on 1366 x 2048'
    RADAR_PRED = stage3b.radar_predictor(RADAR, DEVICE, SIZE['radar'])
    _t = time.time()
    POLARITY = stage3b.polarity(RADAR_PRED(EXAMPLE))
    POLARITY['seconds'] = round(time.time() - _t, 1)
    if not POLARITY['high_means_edited']:
        PROBLEMS.append('RADAR polarity: high scores do not mark the edited region of its own example; nothing is '
                        'scored and the map is not flipped (tell Claude)')
print('polarity:', POLARITY, since_start())"""

C09 = r"""# Cell 9: the fidelity check, official path against ours, batch size 1 in both, on the 5 images (CPU)
FIDELITY = {'radar': [], 'mesorch': []}
TRUE_MASK = {'radar': [], 'mesorch': []}   # information only: inside against outside the true mask
try:
    for r in FID_ROWS:
        check_cap()
        item = stage3d.opensdid_item(r)
        if RADAR is not None:
            _t = time.time()
            ours = RADAR_PRED(item.image)
            with stage3b.pinned(DINO_DIR, DEPTH_DIR):
                official = stage3b.radar_official(ROOTS['radar'], RADAR_CKPT, r['path'], SIZE['radar'])
            FIDELITY['radar'].append({'uid': r['uid'], **stage3b.fidelity(official, ours),
                                      'seconds_both': round(time.time() - _t, 1)})
            TRUE_MASK['radar'].append({'uid': r['uid'], **stage3b.polarity_mask(ours, item.mask)})
        if MESORCH is not None:
            # at 512 x 512: IMDL-BenCo's steps written out independently against ours before the resize
            ours_512 = stage3b.mesorch_predictor(MESORCH, BENCO_TF, DEVICE, raw=True)(item.image)
            official = stage3b.mesorch_official(MESORCH, BENCO_TF, DEVICE, r['path'])
            FIDELITY['mesorch'].append({'uid': r['uid'], 'compared_at': '512 x 512 (before the resize)',
                                        **stage3b.fidelity(official, ours_512)})
            ours = stage3b.mesorch_predictor(MESORCH, BENCO_TF, DEVICE)(item.image)
            TRUE_MASK['mesorch'].append({'uid': r['uid'], **stage3b.polarity_mask(ours, item.mask)})
except Exception as e:   # recorded: the gate fails, the compute record and the release still happen
    PROBLEMS.append(f'fidelity check: {type(e).__name__}: {e}')
for _n in ('radar', 'mesorch'):
    if len(FIDELITY[_n]) != len(FID_ROWS) or not all(x['pass'] for x in FIDELITY[_n]):
        PROBLEMS.append(f'{_n} fidelity: {len(FIDELITY[_n])} of {len(FID_ROWS)} images checked, '
                        f"{sum(x['pass'] for x in FIDELITY[_n])} pass (tell Claude)")
for _n, recs in FIDELITY.items():
    for x in recs:
        print(_n, x['uid'], {k: x.get(k) for k in ('max_abs_diff', 'share_equal_at_0.5', 'within_1e-5', 'pass')})
print(since_start())"""

C10 = r"""# Cell 10: the gate file, the compute record and the release (always reached), then the dry-run checks
PASS = not PROBLEMS
GATE.write_text(json.dumps({
    'step': STEP, 'dry_run': DRY, 'seed': SEED, 'post_hoc': True, 'pass': PASS, 'problems': PROBLEMS,
    'frozen_list_sha256': FROZEN['list_sha256'], 'opensdid_tar_sha256': TAR_SHA['opensdid'],
    'code': CODE, 'files': FILES, 'hash_record': {'file': HASHES.name, **{k: v for k, v in HASH_CHECK.items() if k != 'files'}},
    'loads': LOADS, 'mesorch_keys': MESORCH_KEYS, 'image_size': SIZE, 'polarity': POLARITY,
    'fidelity': FIDELITY, 'fidelity_rule': {'batch_size': 1, 'max_abs_diff': stage3b.FIDELITY_MAX_DIFF,
                                            'share_equal_at_0.5': stage3b.FIDELITY_SHARE_EQUAL},
    'true_mask_information': TRUE_MASK, 'session': info,
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}, indent=1, default=str))
print('gate:', 'PASS' if PASS else 'FAIL', PROBLEMS, '| saved', GATE.name, since_start())
try:   # the release below is reached even if the record or the Drive flush fails
    COMPUTE = session.finish(OUT, T0, gpu='cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                             extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'd_cap_cu': D_CAP, 'own_cap_cu': OWN_CAP,
                                    'spent_before_cu': SPENT, 'spend': SPEND, 'stop_at_cu': STOP_AT,
                                    'balance_factor': BALANCE_FACTOR, 'gate_pass': PASS,
                                    'gate_sha256': testcache.sha256_file(GATE)})
    session.close_entry(LEDGER, LEDGER_IN, MY_ENTRY, T0, RATE, BALANCE_FACTOR)
    if not DRY:
        from google.colab import drive as _drive
        _drive.flush_and_unmount()
except Exception as e:
    COMPUTE = None
    print(f'compute record or Drive flush failed: {type(e).__name__}: {e} (tell Claude)')
RELEASED = session.release(DRY)
if DRY:
    _g = json.loads(GATE.read_text())
    assert _g['pass'], _g['problems']
    assert _g['polarity']['high_means_edited'] and all(x['within_1e-5'] for v in _g['fidelity'].values() for x in v)
    assert len(_g['fidelity']['radar']) == len(_g['fidelity']['mesorch']) == len(FID_ROWS) >= 2
    assert HASH_CHECK['recorded_now'] and set(json.loads(HASHES.read_text())['files']) == set(FILES)
    _w = W_DIR['radar'] / stage3b.PINS['radar']['weights'][0]['file']   # a changed weight file is caught
    _good = _w.read_bytes()
    _w.write_bytes(_good + b'0')
    try:
        stage3b.fix_hashes({**FILES, f'radar/{_w.name}': stage3b.file_record(_w)}, HASHES)
        raise AssertionError('a changed weight file was not caught')
    except stage3b.Stage3bError:
        pass
    _w.write_bytes(_good)
    assert json.loads(LEDGER.read_text())['sessions'][-1]['cu_est_balance'] is not None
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
    code("c09", C09),
    code("c10", C10),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=META))
