"""Generator for ``notebooks/28_baselines_p5.ipynb``: NPR and AIDE under P5 (post hoc) and their peak GPU
memory, one L4 session (ANALYSIS_PLAN, 16 Dec 2026 amendment and its update of the same day).

New on 16 Dec 2026. Cell 1 (clone and install) is notebook 24b's; staging, the upstream checks and the
adapters are notebook 24's (T1-b). Change notebook 28 only here, then run
``python tools/notebooks/make_nb28.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01  # noqa: E402  (the same clone / install cell)
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/28_baselines_p5.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 28 · NPR and AIDE under P5 (post hoc) and their peak GPU memory, one L4 session

**L4. Run it only after Dhanush's go-ahead,** in the GPU session order of 16 Dec 2026: notebook 27 (ablation 4) → **this notebook** (NPR under P5 → peak memory → AIDE under P5) → notebook 26 (ablation 2).

**Post hoc** (ANALYSIS_PLAN, 16 Dec 2026): added after our models' P5 results (3 Dec) existed. Descriptive only: no test, no Holm.

**What it does:**
1. Clones NPR and AIDE at their pinned commits (local disk only; nothing of theirs is committed or copied to Drive) and checks each weights file's size and SHA-256, as notebook 24 (T1-b). Label of every row: *released SD v1.4 weights, not retrained*.
2. **P5:** the 4,000 GenImage images of the frozen P5 subset (`eval_subsets.json`, checked intact), detection only, under the same 13 conditions and seeds as our detection model (`perturb.iter_conditions`, `perturb.seed_for`): clean; JPEG 95 / 75 / 50; resize 0.5 / 0.75 / 1.5; blur σ 1 / 2 / 3; noise σ 5 / 10 / 20. Accuracy and AP per condition (`phasec.p5_summary`, as for our model). Each model's own whole-image test protocol (no tiling, float32), as in T1-b.
3. **Check (not a result):** on the clean condition, the 2,000 real images are scored exactly as in T1-b's P1 harmonized block (real images are not harmonized). Each image's P(real) is compared with `t1b_p1h_<model>.csv`; the largest difference is printed and recorded.
4. **Peak GPU memory** of each model alone on the GPU (the other model is not loaded): `torch.cuda.max_memory_allocated` over 200 clean P1 images, batch 1, float32, as notebook 17 measured ours over 200 P1 images.

**Order:** NPR P5 (13 blocks) → peak memory (NPR, then AIDE) → AIDE P5 (13 blocks).

**Caps (Dhanush, 16 Dec 2026), by rate inside the notebook and by balance after it:**
- P5 (NPR + AIDE, with setup): **4.6 CU**. Estimate by rate from the T1-b speeds: NPR 0.0074 s per image, 52,000 images ≈ 6.4 min ≈ 0.29 CU; AIDE 0.095 s per image ≈ 82.6 min ≈ 3.77 CU; setup ≈ 0.3 CU. About 4.4 CU in all.
- Peak memory: **0.3 CU** (estimate 0.05).
- The GPU session (notebooks 27, 28, 26): **17.3 CU**, counted from the balance typed in `GPU_SESSION_BALANCE_START`.

**Inside every block** a deadline is checked before each image: the block stops cleanly before the cap, each finished image stays in its per-image log on Drive (`runs/phase_c/p5b_logs/`), and running all cells again resumes from it. **If AIDE reaches the cap** it stops: the conditions it finished are reported as **partial**, with the stop recorded; nothing is extrapolated.

**If the session drops, run all cells again:** a finished block is reused if its inputs are unchanged.

**Results** (send to Claude): `Paper 1/runs/phase_c/p5_baselines.json`, the block files `block_p5b_*.json`, the CSVs `p5b_*.csv`, and `compute_p5_baselines.json`. Also send the balance Colab shows after the run."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START and GPU_SESSION_BALANCE_START first), then the baselines' dependencies
import csv, datetime, json, logging, shutil, subprocess, sys, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
if not DRY:   # AIDE's pinned requirements (its requirements.txt at 6725b71), as notebook 24
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'open-clip-torch==2.24.0', 'openai-clip==1.0.1',
                    'timm==0.9.6'], check=True)
import numpy as np, torch
from eviground.baselines import aide, fake, npr, upstream, wholeimage
from eviground.data import testcache
from eviground.env import get_paths, session_info
from eviground.eval import perturb, phasec, subsets
from eviground.utils import session

STEP = 'NPR and AIDE under P5 (post hoc) and peak GPU memory'
LABEL = 'released SD v1.4 weights, not retrained'
POST_HOC = 'post hoc: added 16 Dec 2026, after our models\' P5 results (3 Dec 2026) existed'
BASELINES = ['npr', 'aide']
CU_BALANCE_START = None            # REQUIRED: the balance Colab shows now
GPU_SESSION_BALANCE_START = None   # REQUIRED: the balance before notebook 27 started (the GPU session's start)
GPU_SESSION_CAP = 17.3             # Dhanush, 16 Dec 2026: notebooks 27 + 28 + 26
P5_CAP = 4.6                       # Dhanush, 16 Dec 2026: NPR + AIDE under P5, setup included
MEM_CAP = 0.3                      # Dhanush, 16 Dec 2026: baseline peak memory
RESERVE_CU = 0.1                   # kept for the records: a block stops before its deadline minus this
RATE = 2.74                        # CU per hour on an L4, measured (planning rate)
SPEED_S = {'npr': 0.0074, 'aide': 0.095}   # s per image, T1-b (t1b_baselines.json, 9 Dec 2026)
P5_IMAGES = 4000                   # the GenImage part of the frozen P5 subset (24 Nov 2026)
CONDITIONS = [c for c, _, _ in perturb.iter_conditions()]
MEM_IMAGES = 200                   # as notebook 17's timings block
EST = {f'p5b_{n}_{c}': round(P5_IMAGES * SPEED_S[n] / 3600 * RATE, 3) for n in BASELINES for c in CONDITIONS}
EST.update({f'mem_{n}': 0.025 for n in BASELINES})
SETUP_CU = 0.3                     # pip, clones, the 3.6 GB AIDE checkpoint, staging (T1-b: about 5 min)
EST_CU = round(sum(EST.values()) + SETUP_CU, 2)
CHECK_TOL = 1e-4                   # the clean real-image check: largest |P(real) - T1-b| printed against this
STAGE_TRIES = 3
T0 = time.time()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:   # fake world, fake upstream repositories, CPU
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_p5b_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = GPU_SESSION_BALANCE_START = 60.0
    EST = dict.fromkeys(EST, 0.0)
    EST_CU = 0.0
    P5_IMAGES = 8
    MEM_IMAGES = 4
paths.ensure()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if not DRY:
    assert torch.cuda.is_available(), 'this notebook needs a GPU runtime (L4)'
CK = paths.runs / 'checkpoints'
SUBSETS_FILE = CK / 'eval_subsets.json'
CACHE = paths.runs / 'cache' / 'tests'
BASELINE_DIR = paths.runs / 'baselines'
OUT = paths.runs / 'phase_c'
LOGS = OUT / 'p5b_logs'
LOCAL = paths.local_data / 'p5b'
UPSTREAM_DIR = (LOCAL / 'upstream') if DRY else Path('/content/upstream')
RESULT = OUT / 'p5_baselines.json'
COMPUTE_NAME = 'compute_p5_baselines.json'
TAR = 'p1_subset'
OUT.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True); LOCAL.mkdir(parents=True, exist_ok=True)
HARDWARE = {'gpu': info.get('gpu_name'), 'dtype': 'float32 (the upstream test code; no autocast)'}
print('baselines', BASELINES, '| commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| estimate', EST_CU, 'CU')"""

C03 = r"""# Cell 3: in the dry run, a fake world (a P1 tar and its P5 subset); then the caps, the pre-flight and the P5 subset check
if DRY:
    from PIL import Image
    rng = np.random.default_rng(0)
    SRC = paths.local_data / 'dry_src'
    def _png(name, bright):   # generated images bright, real images dark: the fake models separate them
        lo = 200 if bright else 0
        p = SRC / name; p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(lo, lo + 56, (96, 128, 3), dtype=np.uint8)).save(p); return str(p)
    _p1 = []
    for g in ('adm', 'midjourney'):
        for lab in ('real', 'generated'):
            for i in range(3):
                uid = f'genimage_val/{g}/{lab}/{i}.png'
                _p1.append({'uid': uid, 'source': 'genimage_val', 'label': lab, 'generator': g, 'role': 'test_P1',
                            'path': _png(uid, lab == 'generated')})
    _build = paths.local_data / 'dry_build'
    testcache.publish(testcache.build(_p1, TAR, _build), _build, CACHE, seed=42)
    _p5 = subsets.p5_subset(_p1, [{'uid': 'diffseg/heldout/0.png'}], per_label=2, diffseg=1)
    subsets.save({'P5': _p5}, SUBSETS_FILE)
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'this notebook runs on an L4; the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
    assert isinstance(GPU_SESSION_BALANCE_START, (int, float)), 'type the GPU session start balance (cell 2)'
# the caps (Dhanush, 16 Dec 2026): what the GPU session spent before this notebook is read from the balance
SESSION_LEFT = phasec.session_cap(GPU_SESSION_CAP, GPU_SESSION_BALANCE_START, CU_BALANCE_START)   # refuses at 0
P5_LEFT = min(P5_CAP, SESSION_LEFT)
CAP = min(P5_CAP + MEM_CAP, SESSION_LEFT)
assert CAP <= CU_BALANCE_START, 'the cap is above the balance'
print(f'caps: P5 {P5_CAP} | memory {MEM_CAP} | GPU session {GPU_SESSION_CAP} - spent '
      f'({GPU_SESSION_BALANCE_START} - {CU_BALANCE_START}) = {SESSION_LEFT} | this notebook: {CAP} CU')
NEEDED = {'eval_subsets.json': SUBSETS_FILE, 'baseline weights folder': BASELINE_DIR,
          f'tar {TAR}': testcache.paths(CACHE, TAR)[0]}
PREFLIGHT = session.preflight(
    {'notebook': '28 NPR + AIDE under P5 (post hoc) + peak memory', 'gpu': GPU, 'baselines': BASELINES,
     'label': LABEL, 'P5 cap (CU)': P5_CAP, 'memory cap (CU)': MEM_CAP, 'GPU session cap (CU)': GPU_SESSION_CAP,
     'GPU session start balance': GPU_SESSION_BALANCE_START, 'balance at start': CU_BALANCE_START,
     'cap this notebook (CU)': CAP, 'conditions': CONDITIONS, 'result file': RESULT},
    paths=NEEDED if not DRY else {k: v for k, v in NEEDED.items() if k != 'baseline weights folder'},
    est_cu=min(EST_CU, CAP), cu_left=CU_BALANCE_START)
assert testcache.is_ready(CACHE, TAR), f'{TAR}: no verified tar on Drive (run notebook 16)'
STORED = json.loads(SUBSETS_FILE.read_text())
assert subsets.intact(STORED['P5']), 'P5 in eval_subsets.json was changed: stop and ask Dhanush'
P5_UIDS = sorted(u for u, part in STORED['P5']['part_of'].items() if part == 'genimage')
assert len(P5_UIDS) == P5_IMAGES, f'P5 GenImage part: {len(P5_UIDS)} images, expected {P5_IMAGES}'
assert perturb.LEVELS == {'jpeg': (95, 75, 50), 'resize': (0.5, 0.75, 1.5), 'blur': (1, 2, 3),
                          'noise': (5, 10, 20)}, perturb.LEVELS   # the pre-registered levels
assert len(CONDITIONS) == 13, CONDITIONS
print('P5', STORED['P5']['images'], 'images, sha256', STORED['P5']['sha256'][:12], '| GenImage part', len(P5_UIDS))"""

C04 = r"""# Cell 4: the upstream code and weights (pinned, checked), then staging; nothing touches the GPU before both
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
    WEIGHTS[name], _rec = find_weights(name)
    UP[name] = upstream.provenance(name, ROOTS[name], _rec)
    print(f"{name}: {UP[name]['repo']} @ {UP[name]['commit'][:12]} | licence: {UP[name]['licence']} | "
          f"weights {_rec['file']} {_rec['bytes']} B sha256 {_rec['sha256'][:12]} verified")

def remount():
    if DRY:
        return
    from google.colab import drive
    drive.mount('/content/drive', force_remount=True)

ATTEMPTS = {}
for attempt in range(1, STAGE_TRIES + 1):   # the tar copied and checked member by member, retried with Drive re-mounted
    ATTEMPTS[TAR] = attempt
    _t = time.time()
    try:
        if not CACHE.is_dir():
            raise OSError(f'Drive mount dropped ({CACHE} is gone)')
        ROWS = testcache.stage(CACHE, TAR, LOCAL)
        break
    except (OSError, testcache.CacheError) as e:
        print(f'stage {TAR}: attempt {attempt} of {STAGE_TRIES} failed: {type(e).__name__}: {e}')
        shutil.rmtree(LOCAL / TAR, ignore_errors=True)
        if attempt == STAGE_TRIES:
            raise RuntimeError(f'{TAR}: staging failed {STAGE_TRIES} times; no GPU work ran. Reconnect and Run all.') from e
        remount()
        time.sleep(30 * attempt)
STAGE_MIN = round((time.time() - _t) / 60, 2)
TAR_SHA = json.loads(testcache.paths(CACHE, TAR)[1].read_text())['tar_sha256']
_by_uid = {str(r['uid']): r for r in ROWS}
assert all(u in _by_uid for u in P5_UIDS), 'P5 GenImage images missing from the P1 tar'
P5_ROWS = [_by_uid[u] for u in P5_UIDS]
MEM_ROWS = ROWS[:MEM_IMAGES]   # as notebook 17: the first P1 rows, clean
print(f'staged {TAR}: {len(ROWS)} rows, tar sha256 {TAR_SHA[:12]} verified | {ATTEMPTS[TAR]} attempt(s), {STAGE_MIN} min'
      f' | P5 GenImage rows {len(P5_ROWS)} ({sum(r["label"] == "real" for r in P5_ROWS)} real)')"""

C05 = r"""# Cell 5: the blocks: one per (model, condition), each with a per-image log and a deadline checked before each image
LOG, RESULTS, MEM_SECONDS = {}, {}, [0.0]
MEM_DEADLINE = [None]   # one memory deadline for both models, set when the first memory block runs
CODE = phasec.code_tree(REPO, ('src', 'configs', 'notebooks/28_baselines_p5.ipynb'))

def free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def p5_deadline():   # P5's own cap; the time spent on peak memory does not count against it
    return T0 + (P5_LEFT - RESERVE_CU) / RATE * 3600 + MEM_SECONDS[0]

def p5_cap_now():    # run_block's pre-check for a P5 block, on the same accounting
    return P5_LEFT + MEM_SECONDS[0] / 3600 * RATE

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

def fetched(tasks):   # items decoded and perturbed in background threads, in order
    return phasec.prefetch(tasks, workers=6, depth=64)

def prov(name, cond):
    return {'code': CODE, 'upstream': UP[name], 'label': LABEL, 'post_hoc': POST_HOC,
            'protocol': wholeimage.PROTOCOL, 'hardware': HARDWARE, 'tar': TAR_SHA,
            'p5_subset_sha256': STORED['P5']['sha256'], 'condition': cond, 'levels': perturb.LEVELS}

def image_log(path, header):
    '''The block's per-image log. A log written for other inputs (another code version) is moved to
    LOGS/superseded, kept, and a new log is started; a log for the same inputs is resumed.'''
    try:
        return wholeimage.ImageLog(path, header)
    except ValueError as e:
        if 'written for other inputs' not in str(e):
            raise
        old = LOGS / 'superseded' / f'{path.stem}.{time.strftime("%Y%m%dT%H%M%S")}.jsonl'
        old.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(old))
        print(f'{path.name}: written for other inputs; moved to {old.relative_to(LOGS)}')
        return wholeimage.ImageLog(path, header)

def p5_block(name, pred, cond, kind, level):
    key = f'p5b_{name}_{cond}'
    log = image_log(LOGS / f'{key}.jsonl', {'provenance': prov(name, cond)})
    recs, stats = wholeimage.score_logged(pred, fetched(phasec.item_tasks(P5_ROWS, kind=kind, level=level)), name, log,
                                          should_stop=lambda: time.time() > p5_deadline(),
                                          oom_errors=(torch.OutOfMemoryError,), on_oom=free_gpu, masks=False)
    assert len(recs) == len(P5_ROWS) and not log.oom, f'{key}: {len(recs)} scored, {len(log.oom)} out of memory'
    summary = phasec.p5_summary(recs)[name][cond]['genimage']
    return {'baseline': name, 'label': LABEL, 'post_hoc': POST_HOC, 'protocol': wholeimage.PROTOCOL,
            'condition': cond, 'p5': summary, 'images': len(recs), 'stats': stats, 'csv': write_rows(f'{key}.csv', recs)}

def run_p5(name, pred):
    for cond, kind, level in perturb.iter_conditions():
        key = f'p5b_{name}_{cond}'
        RESULTS[key] = phasec.run_block(key, EST[key], lambda: p5_block(name, pred, cond, kind, level), out_dir=OUT,
                                        log=LOG, t0=T0, cu_cap=p5_cap_now(), rate=RATE, provenance=prov(name, cond))
        free_gpu()
        b = LOG['blocks'][key]
        r = RESULTS[key]
        print(key, b['status'], b.get('minutes'), '' if r is None else f"acc {r['p5']['acc']:.4f} AP {r['p5']['ap']:.4f}")
        if b['status'] in ('stopped', 'skipped', 'failed'):
            print(f'{key}: {b["status"]}:', b.get('reason') or b.get('error'))
            if b['status'] != 'failed':
                return False
    return True

def p_real(row):
    '''P(real) of a CSV row: T1-b's CSVs have a p_real column, this notebook's a probs JSON.'''
    return float(row['p_real']) if 'p_real' in row else json.loads(row['probs'])['real']

def t1b_check(name):
    # a check, not a result: on the clean condition, the real images must score as in T1-b's P1 harmonized block
    # (real images are not harmonized there). The largest |P(real) difference| is recorded against CHECK_TOL.
    r = RESULTS.get(f'p5b_{name}_clean')
    t1b = OUT / f't1b_p1h_{name}.csv'
    if r is None or not t1b.is_file():
        return {'compared': 0, 'note': 'clean block or T1-b CSV missing'}
    with open(t1b, newline='') as fh:
        old = {row['uid']: p_real(row) for row in csv.DictReader(fh) if row['label'] == 'real'}
    with open(OUT / r['csv'], newline='') as fh:
        new = {row['uid']: p_real(row) for row in csv.DictReader(fh) if row['label'] == 'real'}
    common = sorted(set(old) & set(new))
    diff = max((abs(old[u] - new[u]) for u in common), default=None)
    return {'compared': len(common), 'real_in_p5': len(new), 'max_abs_diff_p_real': diff, 'tolerance': CHECK_TOL,
            'within': None if diff is None else diff <= CHECK_TOL, 'label': 'check, not a result'}

def peak_memory(name, pred):
    if not torch.cuda.is_available():
        return {'peak_gpu_memory_gb': None, 'note': 'not measured (no GPU)'}
    free_gpu()
    torch.cuda.reset_peak_memory_stats()
    items = until(fetched(phasec.item_tasks(MEM_ROWS)), MEM_DEADLINE[0], f'mem_{name}')
    recs, stats = wholeimage.score(pred, items, name, masks=False)
    return {'peak_gpu_memory_gb': round(torch.cuda.max_memory_allocated() / 1e9, 3), 'images': len(recs),
            'images_per_s': round(len(recs) / max(stats['seconds'], 1e-6), 2), 'stats': stats,
            'how': 'max_memory_allocated, this model alone on the GPU, batch 1, float32, clean P1 rows'}

def until(items, deadline, key):
    '''The items, checked against the deadline before each image: past it the block stops (and saves nothing).'''
    for it in items:
        if deadline is not None and time.time() > deadline:
            raise phasec.StopAtCap(f'{key}: past the memory cap')
        yield it

def mem_block(name, pred):
    key = f'mem_{name}'
    t = time.time()
    p = {'code': CODE, 'upstream': UP[name], 'hardware': HARDWARE, 'tar': TAR_SHA, 'images': MEM_IMAGES}
    if MEM_DEADLINE[0] is None:   # shared: both models together stay within MEM_CAP
        MEM_DEADLINE[0] = time.time() + (MEM_CAP - RESERVE_CU) / RATE * 3600
    def fn():
        if time.time() > MEM_DEADLINE[0]:
            raise phasec.StopAtCap(f'{key}: past the memory cap')
        return peak_memory(name, pred)
    RESULTS[key] = phasec.run_block(key, EST[key], fn, out_dir=OUT, log=LOG, t0=T0, cu_cap=CAP, rate=RATE, provenance=p)
    MEM_SECONDS[0] += time.time() - t
    print(key, LOG['blocks'][key], RESULTS[key] and RESULTS[key]['peak_gpu_memory_gb'])

def record(stop_reason=None):
    done = {n: [c for c in CONDITIONS if RESULTS.get(f'p5b_{n}_{c}')] for n in BASELINES}
    data = {
        'step': STEP, 'label': LABEL, 'post_hoc': POST_HOC, 'protocol': wholeimage.PROTOCOL, 'dry_run': DRY,
        'branch': BRANCH, 'session': info, 'git_commit': info['git_commit'], 'upstream': UP, 'hardware': HARDWARE,
        'caps': {'p5_cap_cu': P5_CAP, 'mem_cap_cu': MEM_CAP, 'gpu_session_cap_cu': GPU_SESSION_CAP,
                 'gpu_session_balance_start': GPU_SESSION_BALANCE_START, 'balance_start': CU_BALANCE_START,
                 'session_left_cu': SESSION_LEFT, 'cap_this_notebook_cu': CAP},
        'rate_cu_per_h': RATE, 'speeds_s_per_image_t1b': SPEED_S, 'estimates': EST,
        'blocks': LOG.get('blocks', {}), 'stopped': stop_reason or bool(LOG.get('stopped')),
        'p5_subset': {'sha256': STORED['P5']['sha256'], 'genimage_images': len(P5_UIDS)}, 'levels': perturb.LEVELS,
        'conditions_done': done,
        'complete': {n: len(done[n]) == len(CONDITIONS) for n in BASELINES},   # False: partial, reported as such
        'p5': {n: {c: RESULTS[f'p5b_{n}_{c}']['p5'] for c in done[n]} for n in BASELINES},
        'peak_memory': {n: RESULTS.get(f'mem_{n}') for n in BASELINES},
        't1b_check': CHECKS,
        'staging': {'attempts': ATTEMPTS, 'minutes': STAGE_MIN, 'tar_sha256': TAR_SHA},
        'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    }
    RESULT.write_text(json.dumps(data, indent=1, default=phasec._json_default))
    print('saved', RESULT.name, '| conditions done', {n: len(v) for n, v in done.items()}, '| complete', data['complete'])
    return session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                          extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'cap_cu_notebook': CAP,
                                 'p5_cap_cu': P5_CAP, 'mem_cap_cu': MEM_CAP, 'gpu_session_cap_cu': GPU_SESSION_CAP,
                                 'gpu_session_balance_start': GPU_SESSION_BALANCE_START, 'stopped': data['stopped']})
CHECKS = {}
print('P5 deadline', datetime.datetime.fromtimestamp(p5_deadline(), datetime.timezone.utc).strftime('%H:%M UTC'),
      f'(P5 cap {P5_LEFT} CU - reserve {RESERVE_CU}, at {RATE} CU/h; memory time added when it runs)')"""

C06 = r"""# Cell 6: NPR under P5 (13 conditions), then its clean real-image check against T1-b
MODEL = npr.build(ROOTS['npr'], WEIGHTS['npr'], DEVICE)   # strict load
PRED = npr.predictor(MODEL, DEVICE)
NPR_DONE = run_p5('npr', PRED)
CHECKS['npr'] = t1b_check('npr')
print('npr check (not a result):', CHECKS['npr'])"""

C07 = r"""# Cell 7: peak GPU memory, NPR (still loaded) then AIDE, each alone on the GPU
mem_block('npr', PRED)
del PRED, MODEL
free_gpu()
MODEL = aide.build(ROOTS['aide'], WEIGHTS['aide'], DEVICE)   # pretrained=None, strict load of sd14_train.pth
PRED = aide.predictor(*MODEL, DEVICE)
mem_block('aide', PRED)"""

C08 = r"""# Cell 8: AIDE under P5 (13 conditions; stops cleanly at the cap, finished conditions reported as partial)
if LOG.get('stopped') and not NPR_DONE:
    print('AIDE P5 not started: NPR P5 stopped at the cap')
else:
    LOG.pop('stopped', None)   # a stop in the memory blocks does not stop AIDE's P5 (its own cap)
    AIDE_DONE = run_p5('aide', PRED)
CHECKS['aide'] = t1b_check('aide')
print('aide check (not a result):', CHECKS['aide'])"""

C09 = r"""# Cell 9: the result file, the compute record (balance), then release the runtime
COMPUTE = record()
if DRY:
    assert ATTEMPTS == {TAR: 1}, ATTEMPTS
    _res = json.loads(RESULT.read_text())
    for name in BASELINES:
        assert _res['complete'][name] is True and len(_res['p5'][name]) == 13, _res['conditions_done']
        for c in CONDITIONS:
            b = json.loads((OUT / f'block_p5b_{name}_{c}.json').read_text())
            assert b['images'] == P5_IMAGES and b['p5']['images'] == P5_IMAGES and len(b['csv_sha256']) == 64, b
            assert b['post_hoc'] == POST_HOC and b['label'] == LABEL
        assert _res['p5'][name]['clean']['acc'] >= 1.0, _res['p5'][name]['clean']   # the fake models separate them
        assert _res['peak_memory'][name]['peak_gpu_memory_gb'] is None   # CPU: not measured
        assert CHECKS[name] == {'compared': 0, 'note': 'clean block or T1-b CSV missing'}, CHECKS[name]
    # the check reads T1-b's own CSV format (p_real column, as t1b_p1h_<model>.csv on Drive)
    with open(OUT / RESULTS['p5b_npr_clean']['csv'], newline='') as fh:
        _real = [r for r in csv.DictReader(fh) if r['label'] == 'real']
    _t1b = OUT / 't1b_p1h_npr.csv'
    for _shifted in (False, True):
        with open(_t1b, 'w', newline='') as fh:
            _w = csv.DictWriter(fh, fieldnames=['generator', 'head', 'label', 'label_pred', 'p_edited', 'p_real',
                                                 'tiles', 'uid', 'version'])
            _w.writeheader()
            for i, r in enumerate(_real):
                _w.writerow({'generator': r['generator'], 'head': 'npr', 'label': 'real', 'label_pred': r['label_pred'],
                             'p_edited': 0.0, 'p_real': p_real(r) + (1e-3 if _shifted and i == 0 else 0.0), 'tiles': '',
                             'uid': r['uid'], 'version': 'harmonized'})
        _c = t1b_check('npr')
        assert _c['compared'] == len(_real) > 0 and _c['within'] is (not _shifted), _c
    _t1b.unlink()
    # a rerun reuses a finished block with the same inputs
    _again = {}
    assert phasec.run_block('p5b_npr_clean', 0.0, lambda: {}, out_dir=OUT, log=_again, t0=T0, cu_cap=CAP, rate=RATE,
                            provenance=prov('npr', 'clean'))
    assert _again['blocks']['p5b_npr_clean']['status'] == 'reused', _again
    # the in-block deadline: a block past it stops cleanly, keeps its finished images, and resumes from them
    _key = 'p5b_aide_jpeg_95'
    (OUT / f'block_{_key}.json').unlink()
    _n = [0]
    def _stop_after_3():
        _n[0] += 1
        return _n[0] > 3
    _log = wholeimage.ImageLog(LOGS / 'dry_stop.jsonl', {'provenance': prov('aide', 'jpeg_95')})
    try:
        wholeimage.score_logged(PRED, fetched(phasec.item_tasks(P5_ROWS, kind='jpeg', level=95)), 'aide', _log,
                                should_stop=_stop_after_3, masks=False)
        raise AssertionError('the deadline must stop the block')
    except phasec.StopAtCap:
        pass
    assert len(wholeimage.ImageLog(LOGS / 'dry_stop.jsonl', {'provenance': prov('aide', 'jpeg_95')}).records) == 3
    # a log written by another code version is moved aside (kept) and a new log starts
    _other = {'provenance': {**prov('aide', 'jpeg_95'), 'code': 'other'}}
    _fresh = image_log(LOGS / 'dry_stop.jsonl', _other)
    assert _fresh.records == [] and _fresh.header['provenance']['code'] == 'other', _fresh.header
    _kept = sorted((LOGS / 'superseded').glob('dry_stop.*.jsonl'))
    assert len(_kept) == 1 and len(wholeimage.ImageLog(_kept[0], {'provenance': prov('aide', 'jpeg_95')}).records) == 3
    shutil.rmtree(LOGS / 'superseded')
    # the memory deadline is one for both models and is checked before every image
    _past = False
    try:
        list(until(iter(range(3)), time.time() - 1, 'mem_dry'))
    except phasec.StopAtCap:
        _past = True
    assert _past, 'a past memory deadline must stop scoring'
    assert len(list(until(iter(range(3)), time.time() + 60, 'mem_dry'))) == 3
    assert MEM_DEADLINE[0] is not None and RESULTS.get('mem_npr') is not None, MEM_DEADLINE
    _stopped = {}
    def _stop_now():
        raise phasec.StopAtCap('dry')
    assert phasec.run_block(_key, 0.0, _stop_now, out_dir=OUT,
                            log=_stopped, t0=T0, cu_cap=CAP, rate=RATE, provenance=prov('aide', 'jpeg_95')) is None
    assert _stopped['blocks'][_key]['status'] == 'stopped' and not (OUT / f'block_{_key}.json').is_file()
    # a partial record: AIDE with one condition missing is reported as not complete
    RESULTS[_key] = None
    record()
    _part = json.loads(RESULT.read_text())
    assert _part['complete'] == {'npr': True, 'aide': False} and 'jpeg_95' not in _part['p5']['aide'], _part['complete']
    # a wrong weights hash is refused
    _bad = LOCAL / 'bad.pth'
    _bad.write_bytes(b'0' * upstream.PINS['npr']['weights']['bytes'])
    try:
        upstream.check_weights('npr', _bad)
        raise AssertionError('a wrong weights hash must be refused')
    except upstream.UpstreamError:
        pass
    # the caps: nothing left in the GPU session is refused before any work
    try:
        phasec.session_cap(GPU_SESSION_CAP, 80.0, 80.0 - GPU_SESSION_CAP)
        raise AssertionError('a spent GPU session cap must be refused')
    except ValueError:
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
    code("c09", C09),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=META))
