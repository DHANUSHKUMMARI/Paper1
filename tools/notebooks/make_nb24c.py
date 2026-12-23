"""Generator for ``notebooks/24c_baselines_p1_raw.ipynb`` (post-hoc run R1, 23 Dec 2026: NPR and AIDE on
raw P1; L4 GPU).

Built from notebook 24 (T1-b, tag v1.0-results) with only these changes: raw P1 instead of harmonized P1
and P4, new file names (``r1_*``, so no notebook 24 file is overwritten), and R1's caps (2.5 CU from
62.33; ANALYSIS_PLAN amendment of 23 Dec 2026). Change notebook 24c only here, then run
``python tools/notebooks/make_nb24c.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbgen import code, main, md  # noqa: E402

TARGET = "notebooks/24c_baselines_p1_raw.ipynb"
META = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
    "colab": {"gpuType": "L4", "provenance": []},
}

C00 = r"""# 24c · Post-hoc run R1: NPR and AIDE on raw P1 (released GenImage SD v1.4 weights, not retrained), one L4 session

**L4. Run it only after Dhanush's go-ahead.** R1 was approved on 23 Dec 2026 with a cap of **2.5 CU** by balance, counted from 62.33 (ANALYSIS_PLAN amendment of 23 Dec 2026, written before this notebook).

**Why:** the paper compared NPR and AIDE with our models on harmonized P1 only. Both reproduce their published *raw* accuracy on the 1,000-image adapter sample (notebook 24). This session scores them on the **raw files of the whole frozen P1 test subset** (20,000 images, the same uids as the harmonized run), so the raw comparison is on the same images as ours.

**What this session does:**
1. Clones NPR and AIDE at their pinned commits (local disk only) and checks each weights file's size and SHA-256; a wrong commit or hash stops the notebook.
2. Reruns the adapter fidelity check on the same fixed 1,000-image raw sample (a check, not a result). If |ours − reference| > 5 points for either model, nothing is scored. Files: `r1_fidelity_npr.json`, `r1_fidelity_aide.json`.
3. Scores P1 **raw** (every image as it is on disk) with each model: per-image rows `r1_p1r_npr.csv`, `r1_p1r_aide.csv`, blocks `block_r1_*_p1r.json`.

Same preprocessing, batch size 1 and float32 as notebook 24. **Label of every row:** *released SD v1.4 weights, not retrained; post hoc (R1, 23 Dec 2026)*.

**No file of notebook 24 (tag v1.0-results) is read for scoring or overwritten:** every file here starts with `r1_` or `block_r1_`.

**Caps, checked before every block:** this notebook 2.5 CU; the run (62.33 − the balance now) + estimate ≤ 2.5.

**If the session drops, run all cells again:** a finished block is reused if its inputs are unchanged.

**Results** (send to Claude): `Paper 1/runs/phase_c/r1_baselines_raw.json`, `r1_fidelity_npr.json`, `r1_fidelity_aide.json`, the block files `block_r1_*.json`, the CSVs `r1_*.csv`, `compute_r1_baselines_raw.json`, and the balance Colab shows after the run.
"""

C01 = r"""# Cell 1: mount Drive, get the code, install it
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
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', REPO + '[train]'], check=True)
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
print('repo:', REPO, '| branch:', BRANCH, '| dry run:', DRY)"""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first), then the baselines' dependencies
import csv, datetime, json, logging, shutil, subprocess, sys, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
if not DRY:   # AIDE's pinned requirements (its requirements.txt at 6725b71)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'open-clip-torch==2.24.0', 'openai-clip==1.0.1',
                    'timm==0.9.6'], check=True)
import numpy as np, torch
from eviground.baselines import aide, fake, fidelity, npr, upstream, wholeimage
from eviground.data import harmonize, testcache
from eviground.env import get_paths, session_info
from eviground.eval import cp4, phasec, testsets
from eviground.utils import session

STEP = 'Post-hoc R1: NPR and AIDE on P1 raw'
TRANCHE = 'R1'
LABEL = 'released SD v1.4 weights, not retrained; post hoc (R1, 23 Dec 2026)'
BASELINES = ['npr', 'aide']
ADAPTERS = {'npr': npr, 'aide': aide}
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
TRANCHE_BALANCE_START = 62.33  # the balance when R1 was approved (23 Dec 2026); the same on every resume
TRANCHE_CAP = 2.5              # Dhanush, 23 Dec 2026: R1 cap
SESSION_CAP = 2.5              # one session
NOTEBOOK_CAP = 2.5             # R1 (Dhanush, 23 Dec 2026; docs/COMPUTE_PLAN.md)
RATE = 2.74                    # CU per hour on an L4, measured (planning rate)
EST = {'r1_npr_fidelity': 0.03, 'r1_aide_fidelity': 0.07,   # 2 x 1,000 images (under 0.1 CU)
       'r1_npr_p1r': 0.3, 'r1_aide_p1r': 0.85}   # as notebook 24's P1 harmonized blocks (same 20,000 images)
SETUP_CU = 0.7                 # pip, clones, the 3.6 GB AIDE checkpoint, staging (estimate)
EST_CU = round(sum(EST.values()) + SETUP_CU, 2)
FIDELITY_N = fidelity.SAMPLE_SIZE
STAGE_TRIES = 3
T0 = time.time()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:   # fake world, fake upstream repositories, CPU
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_r1_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = TRANCHE_BALANCE_START
    EST = dict.fromkeys(EST, 0.0)
    EST_CU = 0.0
    FIDELITY_N = 8
paths.ensure()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if not DRY:
    assert torch.cuda.is_available(), 'R1 needs a GPU runtime (L4)'
CK = paths.runs / 'checkpoints'
QUALITY_FILE = CK / 'cp1_data_integrity.json'
CACHE = paths.runs / 'cache' / 'tests'
BASELINE_DIR = paths.runs / 'baselines'
OUT = paths.runs / 'phase_c'
LOCAL = paths.local_data / 'r1'
UPSTREAM_DIR = (LOCAL / 'upstream') if DRY else Path('/content/upstream')
RESULT = OUT / 'r1_baselines_raw.json'
COMPUTE_NAME = 'compute_r1_baselines_raw.json'
TARS = ['p1_subset']
OUT.mkdir(parents=True, exist_ok=True); LOCAL.mkdir(parents=True, exist_ok=True)
HARDWARE = {'gpu': info.get('gpu_name'), 'dtype': 'float32 (the upstream test code; no autocast)'}
print('baselines', BASELINES, '| commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| estimate', EST_CU, 'CU')"""

C03 = r"""# Cell 3: in the dry run, a fake world (P1 and P4 tars); then the caps and the pre-flight
if DRY:
    from PIL import Image
    rng = np.random.default_rng(0)
    SRC = paths.local_data / 'dry_src'
    def _png(name, bright):   # generated images bright, real images dark: the fake models separate them
        lo = 200 if bright else 0
        p = SRC / name; p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(lo, lo + 56, (96, 128, 3), dtype=np.uint8)).save(p); return str(p)
    _rows = {'p1_subset': [], 'p4': []}
    for g in ('adm', 'midjourney'):
        for lab in ('real', 'generated'):
            for i in range(4):
                uid = f'genimage_val/{g}/{lab}/{i}.png'
                _rows['p1_subset'].append({'uid': uid, 'source': 'genimage_val', 'label': lab, 'generator': g,
                                           'role': 'test_P1', 'path': _png(uid, lab == 'generated')})
    for lab in ('real', 'generated'):
        for i in range(2):
            uid = f'Chameleon/test/{lab}/{i}.png'
            _rows['p4'].append({'uid': uid, 'source': 'chameleon', 'label': lab, 'path': _png(uid, lab != 'real')})
    _build = paths.local_data / 'dry_build'
    for t, rs in _rows.items():
        testcache.publish(testcache.build(rs, t, _build), _build, CACHE, seed=42)
    QUALITY_FILE.parent.mkdir(parents=True, exist_ok=True)
    QUALITY_FILE.write_text(json.dumps({'result': {'quality_distribution_genimage_real': {'table': {'pairs': [[90, '4:2:0', 5]]}}}}))
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'R1 runs on an L4; the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
# the caps (Dhanush, 8 Dec 2026): a block runs only if CU used in this session + its estimate <= CAP, i.e. all of
#   used + est <= NOTEBOOK_CAP,   used + est <= SESSION_CAP,   (TRANCHE_BALANCE_START - CU_BALANCE_START) + used + est <= TRANCHE_CAP
TRANCHE_LEFT = phasec.session_cap(TRANCHE_CAP, TRANCHE_BALANCE_START, CU_BALANCE_START)   # refuses at 0
CAP = min(NOTEBOOK_CAP, SESSION_CAP, TRANCHE_LEFT)
assert CAP <= CU_BALANCE_START, 'the cap is above the balance'
print(f'caps: notebook {NOTEBOOK_CAP} | session {SESSION_CAP} | tranche {TRANCHE_CAP} - spent '
      f'({TRANCHE_BALANCE_START} - {CU_BALANCE_START}) = {TRANCHE_LEFT} | this session: {CAP} CU')
NEEDED = {'CP1 quality distribution': QUALITY_FILE, 'baseline weights folder': BASELINE_DIR,
          **{f'tar {t}': testcache.paths(CACHE, t)[0] for t in TARS}}
PREFLIGHT = session.preflight(
    {'notebook': '24c baselines NPR + AIDE on P1 raw (R1, post hoc)', 'gpu': GPU, 'baselines': BASELINES, 'label': LABEL,
     'notebook cap (CU)': NOTEBOOK_CAP, 'session cap (CU)': SESSION_CAP, 'tranche cap (CU)': TRANCHE_CAP,
     'tranche start balance': TRANCHE_BALANCE_START, 'balance at start': CU_BALANCE_START,
     'cap this session (CU)': CAP, 'blocks': list(EST), 'result file': RESULT},
    paths=NEEDED if not DRY else {k: v for k, v in NEEDED.items() if k != 'baseline weights folder'},
    est_cu=min(EST_CU, CAP), cu_left=CU_BALANCE_START)
for t in TARS:
    assert testcache.is_ready(CACHE, t), f'{t}: no verified tar on Drive (run notebook 16)'"""

C04 = r"""# Cell 4: the upstream code and weights (pinned, checked), then staging; nothing touches the GPU before both
# the baselines' own code: cloned at the pinned commit on the local disk, never committed or copied to Drive;
# weights found by file name under runs/baselines and used only with the recorded size and SHA-256
UP, WEIGHTS, ROOTS = {}, {}, {}
def find_weights(name):
    file = upstream.PINS[name]['weights']['file']
    hits = sorted(p for p in BASELINE_DIR.rglob(file) if p.is_file())
    assert hits, f'{name}: {file} not found under {BASELINE_DIR}'
    for p in hits:   # the first copy with the recorded hash; any other copy is ignored
        try:
            return p, upstream.check_weights(name, p)
        except upstream.UpstreamError as e:
            print('weights:', e)
    raise upstream.UpstreamError(f'{name}: no copy of {file} has the recorded SHA-256; nothing is scored')
for name in BASELINES:
    if DRY:   # tiny fake repositories and weights (eviground.baselines.fake); the pins point at them
        ROOTS[name], _w, _commit = getattr(fake, name)(UPSTREAM_DIR)
        (BASELINE_DIR / name).mkdir(parents=True, exist_ok=True)
        shutil.copy(_w, BASELINE_DIR / name / _w.name)
        fake.pin(name, _commit, _w)
    else:
        ROOTS[name] = upstream.clone(name, UPSTREAM_DIR / name)
    upstream.check_commit(name, ROOTS[name])
    _path, _rec = find_weights(name)
    if 'member' in upstream.PINS[name]['weights']:   # TruFor: the checkpoint inside the checked zip
        _path = upstream.extract_member(name, _path, LOCAL / 'weights')
    WEIGHTS[name] = _path
    UP[name] = upstream.provenance(name, ROOTS[name], _rec)
    print(f"{name}: {UP[name]['repo']} @ {UP[name]['commit'][:12]} | licence: {UP[name]['licence']} | "
          f"weights {_rec['file']} {_rec['bytes']} B sha256 {_rec['sha256'][:12]} verified")
# staging before any GPU work: each tar is copied and checked (testcache.stage: tar SHA-256 and every member),
# retried up to STAGE_TRIES times with Drive re-mounted
def remount():
    if DRY:
        return
    from google.colab import drive
    drive.mount('/content/drive', force_remount=True)

ATTEMPTS, STAGE_MIN, _DRY_DROPPED = {}, {}, set()
def staged(what, drive_dir, copy, clean):
    for attempt in range(1, STAGE_TRIES + 1):
        ATTEMPTS[what] = attempt
        t = time.time()
        try:
            if not Path(drive_dir).is_dir():
                raise OSError(f'Drive mount dropped ({drive_dir} is gone)')
            if DRY and what not in _DRY_DROPPED:   # the dry run drops the mount once per copy
                _DRY_DROPPED.add(what)
                raise OSError('dry run: simulated Drive mount drop')
            out = copy()
        except (OSError, testcache.CacheError) as e:
            print(f'stage {what}: attempt {attempt} of {STAGE_TRIES} failed: {type(e).__name__}: {e}')
            clean()
            if attempt == STAGE_TRIES:
                raise RuntimeError(f'{what}: staging failed {STAGE_TRIES} times; no GPU work ran. '
                                   'Reconnect and Run all.') from e
            remount()
            time.sleep(0 if DRY else 30 * attempt)
            continue
        STAGE_MIN[what] = round((time.time() - t) / 60, 2)
        return out

ROWS, TAR_SHA = {}, {}
for t in TARS:
    ROWS[t] = staged(t, CACHE, lambda t=t: testcache.stage(CACHE, t, LOCAL),
                     lambda t=t: shutil.rmtree(LOCAL / t, ignore_errors=True))
    TAR_SHA[t] = json.loads(testcache.paths(CACHE, t)[1].read_text())['tar_sha256']
    print(f'staged {t}: {len(ROWS[t])} rows, tar sha256 {TAR_SHA[t][:12]} verified | '
          f'{ATTEMPTS[t]} attempt(s), {STAGE_MIN[t]} min')
print('staged: every input is on the local disk; GPU work starts in the next cells')"""

C05 = r"""# Cell 5: the models (built once, strict loads), the fixed fidelity sample, and the blocks
LOG, RESULTS = {}, {}
def block(name, fn, provenance):
    try:
        return phasec.run_block(name, EST[name], fn, out_dir=OUT, log=LOG, t0=T0, cu_cap=CAP, rate=RATE,
                                provenance=provenance)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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

def fetched(tasks):   # items decoded (and harmonized) in background threads, in order
    return phasec.prefetch(tasks, workers=6, depth=64)
DIST = harmonize.QualityDistribution.from_dict(
    json.loads(QUALITY_FILE.read_text())['result']['quality_distribution_genimage_real']['table'])
CODE = phasec.code_tree(REPO, ('src', 'configs', 'notebooks/24c_baselines_p1_raw.ipynb'))
MODELS, PRED = {}, {}
MODELS['npr'] = npr.build(ROOTS['npr'], WEIGHTS['npr'], DEVICE)
PRED['npr'] = npr.predictor(MODELS['npr'], DEVICE)
MODELS['aide'] = aide.build(ROOTS['aide'], WEIGHTS['aide'], DEVICE)   # pretrained=None, strict load of sd14_train.pth
PRED['aide'] = aide.predictor(*MODELS['aide'], DEVICE)
print('models built; strict loads passed:', BASELINES)

SAMPLE = fidelity.sample(ROWS['p1_subset'], n=FIDELITY_N, seed=fidelity.SAMPLE_SEED)   # test data: never used to choose anything
SAMPLE_SHA = fidelity.uids_sha256(SAMPLE)
REFS = None   # the published references (fidelity.REFERENCES); the dry run swaps in references its fake models meet
if DRY:
    REFS = {n: {**fidelity.REFERENCES[n], 'accuracy': {'adm': 100.0, 'midjourney': 100.0}} for n in BASELINES}
print(f'fidelity sample: {len(SAMPLE)} P1 raw images, seed {fidelity.SAMPLE_SEED}, uids sha256 {SAMPLE_SHA[:12]}')

def prov(name, what):
    p = {'code': CODE, 'upstream': UP[name], 'label': LABEL, 'protocol': wholeimage.PROTOCOL, 'hardware': HARDWARE}
    if what == 'fidelity':
        p.update({'tar': TAR_SHA['p1_subset'], 'sample_uids_sha256': SAMPLE_SHA,
                  'references': (REFS or fidelity.REFERENCES)[name], 'tolerance_points': fidelity.TOLERANCE_POINTS})
    else:   # P1 raw
        p['tar'] = TAR_SHA['p1_subset']
    return p

def fidelity_block(name):
    items = fetched(testsets.file_item_tasks(SAMPLE, version='raw'))
    recs, stats = wholeimage.p1_pass(PRED[name], items, name, 'raw')
    table = cp4.p1_table(recs)[name]['raw']
    check = fidelity.check(name, table['per_generator'], uids=SAMPLE_SHA, n=len(SAMPLE), references=REFS)
    return {'label': fidelity.LABEL, 'fidelity': {**check, 'sample_uids': [r['uid'] for r in SAMPLE]},
            'table': table, 'stats': stats, 'csv': write_rows(f'r1_fidelity_{name}.csv', recs)}

def p1r_block(name):   # every P1 image raw, as it is on disk (P1 raw; RESEARCH_SPEC section 10)
    recs, stats = wholeimage.p1_pass(PRED[name], fetched(testsets.file_item_tasks(ROWS['p1_subset'], version='raw')),
                                     name, 'raw')
    return {'baseline': name, 'label': LABEL, 'protocol': wholeimage.PROTOCOL, 'table': cp4.p1_table(recs),
            'stats': stats, 'csv': write_rows(f'r1_p1r_{name}.csv', recs)}

def fidelity_failures(results, references=None):
    '''{baseline: reason} for every check that did not pass; an empty dict lets scoring start.'''
    bad = {}
    for name in BASELINES:
        r = results.get(name)
        if r is None:
            bad[name] = f"the fidelity block did not finish: {LOG.get('blocks', {}).get(f'r1_{name}_fidelity')}"
            continue
        c = r['fidelity'] if references is None else fidelity.check(
            name, r['table']['per_generator'], uids=SAMPLE_SHA, n=len(SAMPLE), references=references)
        if c['passed'] is not True:
            bad[name] = (f"ours {c.get('ours_mean_points')} vs reference {c.get('reference_mean_points')} "
                         f"(difference {c.get('difference_points')}, tolerance {fidelity.TOLERANCE_POINTS}); "
                         f"{c.get('skipped', '')}").strip()
    return bad
def record(stop_reason=None):
    data = {
        'step': STEP, 'label': LABEL, 'protocol': wholeimage.PROTOCOL, 'dry_run': DRY, 'branch': BRANCH,
        'session': info, 'git_commit': info['git_commit'], 'upstream': UP, 'hardware': HARDWARE,
        'caps': {'notebook_cap_cu': NOTEBOOK_CAP, 'session_cap_cu': SESSION_CAP, 'tranche_cap_cu': TRANCHE_CAP,
                 'tranche_balance_start': TRANCHE_BALANCE_START, 'balance_start': CU_BALANCE_START,
                 'cap_this_session_cu': CAP},
        'rate_cu_per_h': RATE, 'estimates': EST, 'blocks': LOG.get('blocks', {}), 'stopped_at_cap': bool(LOG.get('stopped')),
        'stopped': stop_reason, 'staging': {'attempts': ATTEMPTS, 'minutes': STAGE_MIN, 'tar_sha256': TAR_SHA},
        'results': {k: v for k, v in RESULTS.items() if v is not None},
        'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    }
    RESULT.write_text(json.dumps(data, indent=1, default=phasec._json_default))
    print('saved', RESULT.name, '| blocks', {k: (v['status'], v.get('minutes')) for k, v in LOG.get('blocks', {}).items()})
    for k, v in LOG.get('blocks', {}).items():
        if v['status'] == 'failed':
            print(f'FAILED {k}:', v['error'])
    return session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                          extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'cap_cu_session': CAP,
                                 'tranche': TRANCHE, 'tranche_cap_cu': TRANCHE_CAP,
                                 'tranche_balance_start': TRANCHE_BALANCE_START, 'stopped': stop_reason})"""

C06 = r"""# Cell 6: the adapter fidelity check (a check, not a result). If either model is more than 5 points from its
# reference, the record is written, the runtime released, and the notebook stops: nothing is scored.
FID = {}
for name in BASELINES:
    FID[name] = block(f'r1_{name}_fidelity', lambda n=name: fidelity_block(n), prov(name, 'fidelity'))
    if FID[name] is not None:
        (OUT / f'r1_fidelity_{name}.json').write_text(json.dumps(FID[name]['fidelity'], indent=1, default=phasec._json_default))
        f = FID[name]['fidelity']
        print(f"{name}: {fidelity.LABEL} | generators {f['generators_compared']} | ours {f.get('ours_mean_points')} | "
              f"reference {f.get('reference_mean_points')} ({f['reference']['source']}; {f['reference']['where']}) | "
              f"difference {f.get('difference_points')} | passed {f['passed']}")
RESULTS.update({f'r1_{n}_fidelity': FID[n] for n in BASELINES})
if DRY:   # the stop path: against the published references the fake models (100%) are > 5 points away
    _bad = fidelity_failures(FID, references=fidelity.REFERENCES)
    assert set(_bad) == set(BASELINES), _bad
FAILED = fidelity_failures(FID)
if FAILED:
    record(stop_reason={'fidelity_check_failed': FAILED})
    session.release(DRY)
    raise RuntimeError(f'fidelity check failed, nothing scored: {FAILED}. Fix only clear adapter bugs, log every '
                       'attempt in docs/TESTING.md, and never tune toward the reference.')
print('fidelity checks passed for', BASELINES, '- scoring starts')"""

C07 = r"""# Cell 7: R1 scoring: each model on P1 raw (all 20,000 images). Each block passes the caps first.
for name in BASELINES:
    RESULTS[f'r1_{name}_p1r'] = block(f'r1_{name}_p1r', lambda n=name: p1r_block(n), prov(name, 'p1r'))
    print(f'r1_{name}_p1r', LOG['blocks'].get(f'r1_{name}_p1r'))
    r = RESULTS[f'r1_{name}_p1r']
    if r:
        t = r['table'][name]['raw']
        print(f"{name} P1 raw mean acc", t['mean_acc'], '| AP', t.get('mean_ap'))
"""

C08 = r"""# Cell 8: the result file, the compute record (balance), then release the runtime
COMPUTE = record()
if DRY:
    assert ATTEMPTS == {'p1_subset': 2}, ATTEMPTS   # one simulated mount drop, then staged
    for name in BASELINES:
        for k in ('fidelity', 'p1r'):
            assert LOG['blocks'][f'r1_{name}_{k}']['status'] == 'done', LOG
            assert (OUT / f'block_r1_{name}_{k}.json').is_file()
        f = json.loads((OUT / f'r1_fidelity_{name}.json').read_text())
        assert f['label'] == 'check, not a result' and f['passed'] is True, f
        assert f['sample']['uids_sha256'] == SAMPLE_SHA and len(f['sample_uids']) == FIDELITY_N
        assert RESULTS[f'r1_{name}_p1r']['label'] == LABEL
        t = RESULTS[f'r1_{name}_p1r']['table'][name]['raw']
        assert abs(t['mean_acc'] - 1.0) < 1e-12 and set(t['per_generator']) == {'adm', 'midjourney'}, t
        assert all(v['images'] == 8 for v in t['per_generator'].values()), t
        assert len(RESULTS[f'r1_{name}_p1r']['csv_sha256']) == 64
    # no notebook 24 (tag v1.0-results) file is written by this notebook
    assert not any(p.name.startswith(('t1b_', 'block_t1b_', 'fidelity_')) for p in OUT.iterdir()), sorted(OUT.iterdir())
    # NPR's reference: the README at 781ced3, 6 generators, sdv5 excluded, mean 89.35; AIDE's: Table 4, p. 8
    assert abs(fidelity.reference_mean('npr', ['adm', 'biggan', 'glide', 'midjourney', 'vqdm', 'wukong']) - 89.35) < 1e-9
    assert fidelity.REFERENCES['aide']['where'].startswith('Table 4, p. 8')
    # a rerun reuses a finished block with the same inputs
    _again = {}
    assert phasec.run_block('r1_npr_p1r', 0.0, lambda: {}, out_dir=OUT, log=_again, t0=T0, cu_cap=CAP, rate=RATE,
                            provenance=prov('npr', 'p1r'))
    assert _again['blocks']['r1_npr_p1r']['status'] == 'reused', _again
    # a wrong weights hash is refused
    _bad = LOCAL / 'bad.pth'
    _bad.write_bytes(b'0' * upstream.PINS['npr']['weights']['bytes'])
    try:
        upstream.check_weights('npr', _bad)
        raise AssertionError('a wrong weights hash must be refused')
    except upstream.UpstreamError:
        pass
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
    code("c08", C08),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=META))
