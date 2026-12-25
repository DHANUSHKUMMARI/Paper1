"""Generator for ``notebooks/35_r3_sida.ipynb`` (post-hoc run R3, 25 Dec 2026: SIDA-7B's released
weights on our images; L4 GPU). Defined in the ANALYSIS_PLAN amendments of 25 Dec 2026 (written
before this notebook). SIDA runs in the authors' Python 3.10 environment as a subprocess
(``baselines/sida_worker.py``); our own code scores its outputs (``baselines/sida.py``,
``sida_run.py``) with the per-image logs and summaries of notebooks 24b and 30. Change notebook 35
only here, then run ``python tools/notebooks/make_nb35.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# cell 1 (clone / install) is notebook 24b's
from make_nb24b import C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/35_r3_sida.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 35 · Post-hoc run R3: SIDA-7B on our images (fidelity check, then P3, P2, P3b), on an L4

**Run it only after Dhanush's go-ahead, and only after notebook 35a** (the fidelity subset tar). R3 was approved on 25 Dec 2026: **cap 15 CU by balance** for all of R3, counted from the balance at R3's first session (type it once into `RUN_BALANCE_START` and keep it on every resume). Defined in `docs/ANALYSIS_PLAN.md` (amendments of 25 Dec 2026), written before this notebook. Post hoc, and labelled so wherever it is reported: "SIDA's released 7B weights, not retrained".

**How SIDA runs.** Its code (commit `6b1c3aa`, run unmodified, never committed) needs torch 1.13.1, transformers 4.31.0 and peft 0.4.0, which do not install on Colab's Python 3.12. Cell 4 builds a separate **Python 3.10 environment** with the authors' versions and downloads the weights at their pinned revisions; every weight file's SHA-256 is checked before loading. SIDA runs there as a subprocess; our code scores what it writes.

**What SIDA is given.** Every image gets the same answer, "[CLS] The image is tampered [SEG]", so nothing in its input depends on the image's label. The class is read at `[CLS]`; the **primary mask** is from `[SEG]` on every image; the **secondary mask** is emptied when SIDA's class is not tampered.

**Blocks, in this order:**
1. **Fidelity check** on the 2,000-image SID-Set test subset: SIDA's own `test()` as released (which uses the true answer as input text), compared with its paper's Table 2 (class-mean accuracy 93.5) and Table 3 (IoU 43.8); and the fixed answer on the same images for our standard metrics. **If the IoU is more than 5 points or the class-mean accuracy more than 3 points away, Part A does not start: tell Claude.**
2. **P3 BR-Gen** (6,000), 3. **P2** (the 1,948 images outside the CP4 dev hold-out), 4. **P3b** (6,000 SID-Set validation).

**Projection.** After the first 50 images of each block, the rest of R3 is projected at the measured speed. If it passes the cap, the fallbacks apply in order, and the decision is saved (`r3_plan.json`): (a) P3b → a seeded 3,000; (b) P3 → a seeded 2,400 (480 sources × 5 methods); (c) Part B skipped. If it still passes the cap, the notebook stops: tell Claude.

**If the session drops or stops, run all cells again** (type the balance first): finished images are kept in per-image logs and finished blocks are reused.

**Results** (send to Claude): `Paper 1/runs/r3/r3_sida.json`, `block_r3_*.json`, `r3_fidelity_authors.json`, the `r3_*_counts.csv` files, `r3_plan.json`, `compute_r3_sida.json`, and the balance Colab shows after the run."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START, and RUN_BALANCE_START at R3's first session)
import csv, datetime, json, logging, os, shutil, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
import numpy as np
from eviground.baselines import budget, sida, sida_carry, sida_run, wholeimage
from eviground.data import testcache
from eviground.data.testcache import sha256_file
from eviground.env import get_paths, session_info
from eviground.eval import phasec, rescore, runner, testsets
from eviground.eval.tiled import hist_auc
from eviground.utils import session
if REPO not in sys.path:
    sys.path.insert(0, REPO)   # for reporting (the dev-split loader)
from reporting import p2rest

STEP = 'Post-hoc R3: SIDA-7B on our images (fidelity, then P3, P2, P3b)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
RUN_BALANCE_START = None       # REQUIRED: the balance at R3's FIRST session; the same on every resume
RUN_CAP = 15.0                 # Dhanush, 25 Dec 2026
RATE = 2.74                    # CU per hour on an L4 (notebook 30's planning rate; the projection measures speed)
RESERVE_CU = 0.3
SETUP_CU = 0.5                 # the environment, the weights (an estimate)
PART_B_CU = 1.5                # Part B's planning estimate, for the projection only
EST = {'r3_fidelity': 0.6, 'r3_p3': 2.5, 'r3_p2': 0.8, 'r3_p3b': 2.5}
CHECK_AFTER = 50               # the projection check, after this many images of each block
T0 = time.time()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:   # fake world, CPU, the worker's fake mode (no SIDA, no torch)
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_r3_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = RUN_BALANCE_START = 50.0
    EST = dict.fromkeys(EST, 0.0)
    SETUP_CU = PART_B_CU = 0.0
    CHECK_AFTER = 2
paths.ensure()
CACHE = paths.runs / 'cache' / 'tests'
OUT = paths.runs / 'r3'
LOCAL = paths.local_data / 'r3'
ENV_DIR, SIDA_DIR, MODEL_DIR, CLIP_DIR = LOCAL / 'sida_env', LOCAL / 'SIDA', LOCAL / 'SIDA-7B', LOCAL / 'clip'
FID_TAR, FID_MAN = OUT / 'sidset_test_fidelity.tar', OUT / 'sidset_test_fidelity.json'
FID_DIR = LOCAL / 'fidelity'
TARS = {'p3': 'p3_brgen', 'p2': 'p2', 'p3b': 'p3b'}
ORDER = ('p3', 'p2', 'p3b')
PLAN_FILE, RESULT = OUT / 'r3_plan.json', OUT / 'r3_sida.json'
WORKER_LOG = OUT / 'r3_worker.log'
CODE_PATHS = ('src', 'configs', 'notebooks/35_r3_sida.ipynb')
for d in (OUT, LOCAL):
    d.mkdir(parents=True, exist_ok=True)
print('R3 | commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| cap', RUN_CAP)"""

C03 = r"""# Cell 3: in the dry run, a fake world (test tars, the dev split, the fidelity tar); then the caps and the pre-flight
if DRY:
    from PIL import Image
    rng = np.random.default_rng(0)
    SRC = paths.local_data / 'dry_src'
    def _png(name, arr):
        p = SRC / name; p.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(arr).save(p); return str(p)
    def _img(h=48, w=64):
        return (rng.random((h, w, 3)) * 255).astype(np.uint8)
    def _mask(h=48, w=64, v=255):
        m = np.zeros((h, w), np.uint8); m[h // 4:h // 2, w // 4:w // 2] = v; return m
    _rows = {t: [] for t in TARS.values()}
    for i in range(4):
        uid = f'diffseg30k/validation/{i}.png'
        _rows['p2'].append({'uid': uid, 'source': 'diffseg30k', 'label': 'edited', 'role': 'test_P2', 'base_type': 'real',
                            'mask_base': '', 'path': _png(uid, _img()), 'mask_path': _png(uid + '.mask.png', _mask(v=2))})
    for meth in ('LaMa', 'SDXL'):
        for i, srcset in enumerate(('ImageNet', 'COCO')):
            uid = f'BR-Gen/Forged/{meth}/Stuff/{srcset}/{i}_stuff.png'
            _rows['p3_brgen'].append({'uid': uid, 'source': 'brgen', 'label': 'edited', 'path': _png(uid, _img()),
                                      'mask_path': _png(f'BR-Gen/Mask/Stuff/{srcset}/{i}_stuff.png', _mask())})
    for lab in ('real', 'generated', 'edited'):   # our labels, as the real P3b tar stores them
        for i in range(2):
            uid = f'sidset/validation/{lab}/{i}.png'
            r = {'uid': uid, 'source': 'sidset', 'label': lab, 'role': 'test_P3b', 'path': _png(uid, _img())}
            if lab == 'edited':
                r['mask_path'] = _png(uid + '.mask.png', _mask())
            _rows['p3b'].append(r)
    _build = paths.local_data / 'dry_build'
    for t, rs in _rows.items():
        testcache.publish(testcache.build(rs, t, _build), _build, CACHE, seed=42)
    from eviground.eval.devsplit import file_list_sha256
    _dev = ['diffseg30k/validation/0.png']
    (paths.runs / 'checkpoints').mkdir(parents=True, exist_ok=True)
    (paths.runs / 'checkpoints' / p2rest.DEV_FILE).write_text(json.dumps({'dev_uids': _dev, 'dev_sha256': file_list_sha256(_dev)}))
    _lay = paths.local_data / 'dry_fid'
    _files = {}
    for c, n in (('real', 2), ('full_synthetic', 2), ('tampered', 3)):
        for i in range(n):
            rel = f'test/{c}/{c[0]}{i}.' + ('jpg' if c == 'real' else 'png')
            (_lay / rel).parent.mkdir(parents=True, exist_ok=True); Image.fromarray(_img()).save(_lay / rel)
            _files[rel] = {}
            if c == 'tampered':
                mrel = f'test/masks/{c[0]}{i}_mask.png'
                (_lay / mrel).parent.mkdir(parents=True, exist_ok=True); Image.fromarray(_mask()).save(_lay / mrel)
                _files[mrel] = {}
    with tarfile.open(FID_TAR, 'w') as tf:
        for rel in sorted(_files):
            tf.add(_lay / rel, arcname=rel)
    FID_MAN.write_text(json.dumps({'tar': {'sha256': sha256_file(FID_TAR)}, 'files': _files, 'list_sha256': 'dry',
                                   'zip': {'sha256': sida.SIDSET_TEST_ZIP['sha256']}}))   # as 35a records it
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'R3 runs on an L4; the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
    assert isinstance(RUN_BALANCE_START, (int, float)), "type R3's first-session balance into RUN_BALANCE_START (cell 2)"
RUN_LEFT = phasec.session_cap(RUN_CAP, RUN_BALANCE_START, CU_BALANCE_START)   # refuses at 0
CAP = RUN_LEFT
SPENT_BEFORE = round(RUN_BALANCE_START - CU_BALANCE_START, 2)   # R3's earlier sessions, by balance
assert CAP <= CU_BALANCE_START, 'the cap is above the balance'
assert CAP > RESERVE_CU, f'cap {CAP} CU leaves nothing above the reserve {RESERVE_CU}: stop, nothing spent'
DEADLINE = T0 + (CAP - RESERVE_CU) / RATE * 3600
STOP = lambda: time.time() > DEADLINE
print(f'caps: run {RUN_CAP} (spent before {SPENT_BEFORE}) | this session {CAP} CU | stop by',
      datetime.datetime.fromtimestamp(DEADLINE).strftime('%H:%M'))
NEEDED = {'fidelity tar (notebook 35a)': FID_TAR, 'fidelity manifest': FID_MAN,
          **{f'tar {t}': testcache.paths(CACHE, t)[0] for t in TARS.values()}}
PREFLIGHT = session.preflight(
    {'notebook': '35 R3 SIDA-7B (post hoc)', 'gpu': GPU, 'label': sida.LABEL, 'run cap (CU)': RUN_CAP,
     'run start balance': RUN_BALANCE_START, 'balance at start': CU_BALANCE_START, 'cap this session (CU)': CAP,
     'mask': sida.MASK_LABEL, 'result file': RESULT},
    paths=NEEDED, est_cu=min(sum(EST.values()) + SETUP_CU, CAP), cu_left=CU_BALANCE_START)
for t in TARS.values():
    assert testcache.is_ready(CACHE, t), f'{t}: no verified tar on Drive (run notebook 16)'"""

C04 = r"""# Cell 4: the authors' Python 3.10 environment, SIDA's code at its commit, the weights at their revisions (hashes checked)
if DRY:
    PY, WORKER_MODE, FID_MODE = sys.executable, 'fake', 'fake'
    for d in (SIDA_DIR, MODEL_DIR, CLIP_DIR):
        d.mkdir(parents=True, exist_ok=True)
    ENV_REC = {'fake': True, 'python': sys.version.split()[0]}
    WEIGHTS_REC, CLIP_REC, SIDA_HEAD = {'fake': True}, {'fake': True}, 'dry'
else:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=True)
    if not sida_run.env_python(ENV_DIR).exists():
        for cmd in sida_run.env_commands(ENV_DIR):
            subprocess.run(cmd, check=True)
    PY = sida_run.env_python(ENV_DIR)
    ENV_REC = {'python': sida_run.python_ok(PY), 'freeze': sida_run.freeze(PY)}
    if not (SIDA_DIR / '.git').exists():
        subprocess.run(['git', 'clone', '--quiet', sida.CODE['repo'], str(SIDA_DIR)], check=True)
        subprocess.run(['git', '-C', str(SIDA_DIR), 'checkout', '--quiet', sida.CODE['commit']], check=True)
    SIDA_HEAD = subprocess.run(['git', '-C', str(SIDA_DIR), 'rev-parse', 'HEAD'], check=True, capture_output=True,
                               text=True).stdout.strip()
    assert SIDA_HEAD == sida.CODE['commit'], f'SIDA is at {SIDA_HEAD}, pinned {sida.CODE["commit"]}'
    from huggingface_hub import snapshot_download
    _w = sida.WEIGHTS['sida']
    snapshot_download(_w['repo'], revision=_w['revision'], local_dir=str(MODEL_DIR))
    WEIGHTS_REC = sida.check_weights('sida', MODEL_DIR)   # a wrong file stops here, before any loading
    snapshot_download(sida.CLIP['repo'], revision=sida.CLIP['revision'], local_dir=str(CLIP_DIR),
                      allow_patterns=['*.json', '*.txt', 'pytorch_model.bin'])
    CLIP_REC = {'repo': sida.CLIP['repo'], 'revision': sida.CLIP['revision'],
                'files': {p.name: sha256_file(p) for p in sorted(CLIP_DIR.iterdir()) if p.is_file()}}
    WORKER_MODE, FID_MODE = 'fixed', 'fidelity'
COMMON = ['--sida-dir', str(SIDA_DIR), '--model-dir', str(MODEL_DIR), '--clip-dir', str(CLIP_DIR), '--precision', 'bf16',
          '--root', str(LOCAL)]   # the worker refuses any path outside LOCAL
print('SIDA', SIDA_HEAD, '| env', {k: v for k, v in ENV_REC.items() if k != 'freeze'}, '| weights checked:', bool(WEIGHTS_REC))"""

C05 = r"""# Cell 5: the test tars (checked), the 1,948 P2 images, the fidelity tar (checked against notebook 35a's manifest)
ROWS, TAR_SHA = {}, {}
for k, t in TARS.items():
    ROWS[k] = testcache.stage(CACHE, t, LOCAL / 'tars')
    TAR_SHA[k] = json.loads(testcache.paths(CACHE, t)[1].read_text())['tar_sha256']
DEV = p2rest.load_dev(paths.runs / 'checkpoints', None if DRY else p2rest.DEV_SHA256)
assert isinstance(DEV, dict) and 'uids' in DEV, f'CP4 dev split: {DEV}'
ROWS['p2'] = [r for r in ROWS['p2'] if r.get('label') == 'edited' and str(r['uid']) not in DEV['uids']]
if not DRY:
    assert len(ROWS['p2']) == p2rest.P2_REST, f"P2 outside the dev hold-out: {len(ROWS['p2'])}, expected {p2rest.P2_REST}"
FID = json.loads(FID_MAN.read_text())
FID_SHA = sha256_file(FID_TAR)
assert FID_SHA == FID['tar']['sha256'], 'the fidelity tar does not match notebook 35a\'s manifest'
shutil.rmtree(FID_DIR, ignore_errors=True)
with tarfile.open(FID_TAR) as tf:
    tf.extractall(FID_DIR)
FID_ROWS = []
for rel in sorted(FID['files']):
    parts = Path(rel).parts
    if parts[1] == 'masks':
        continue
    row = {'uid': rel, 'label': parts[1], 'source': 'sidset_test', 'path': str(FID_DIR / rel)}
    if parts[1] == 'tampered':
        row['mask_path'] = str(FID_DIR / 'test' / 'masks' / (Path(rel).stem + '_mask.png'))
    FID_ROWS.append(row)
print({k: len(v) for k, v in ROWS.items()}, '| fidelity images', len(FID_ROWS), '| tar sha256', FID_SHA[:12])"""

C06 = r"""# Cell 6: blocks: the fidelity check, then Part A (P3, P2, P3b) with the projection and the fallbacks
LOG, RESULTS, SUPERSEDED = {}, {}, []
CODE = phasec.code_tree(REPO, CODE_PATHS)
PLAN = json.loads(PLAN_FILE.read_text()) if PLAN_FILE.is_file() else {'applied': [], 'checks': []}
TO_IDX = {c: i for i, c in enumerate(sida.CLASSES)}

def save_plan():
    PLAN_FILE.write_text(json.dumps(PLAN, indent=1))

def prov(block, extra=None):
    return {'code': CODE, 'label': sida.LABEL, 'mask': sida.MASK_LABEL, 'sida_commit': SIDA_HEAD,
            'weights': WEIGHTS_REC, 'clip': CLIP_REC, 'tar': TAR_SHA.get(block, FID_SHA), **(extra or {})}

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

def load_item(block, row):
    if block == 'p2':
        return testsets.file_item(row, version='raw')
    return phasec.item_from_row(row)

def spent():
    return SPENT_BEFORE + phasec.cu_used(T0, RATE)

def done_both(logs):
    # an image is finished only when both heads have its record (a stop between the two appends is redone)
    return logs['sida'].done & logs['sida_gated'].done

def score(block, rows, logs, stop):
    # one worker over the rows not yet in the logs; returns the images scored, the worker's seconds per
    # image, our wall-clock stamps per image, and the worker's startup (model load) seconds
    finished = done_both(logs)
    todo = [r for r in rows if str(r['uid']) not in finished]
    if not todo:
        return 0, [], [], 0.0
    q = sida_run.write_queue(LOCAL / f'queue_{block}.jsonl', sida_run.queue_rows(todo, budget.header_size))
    byuid = {str(r['uid']): r for r in todo}
    w = sida_run.Worker(PY, WORKER_MODE, LOCAL / f'out_{block}', COMMON, WORKER_LOG)
    t_start = time.time()
    w.start(q)
    secs, stamps = [], []
    stop_now = lambda: stop(len(secs))   # images scored so far in this call
    for e in w.entries(should_stop=stop_now, poll=0.2 if DRY else 1.0):
        if e['uid'] not in byuid or e['uid'] in finished:
            continue   # an earlier session's line, or an image left out by a fallback
        cls, mask = sida_run.load_output(w.out, e)
        for h, rec in sida_run.records(load_item(block, byuid[e['uid']]), cls, mask, p2=(block == 'p2')).items():
            if e['uid'] not in logs[h].done:   # only the head(s) still missing this image
                logs[h].add(rec)
        finished.add(e['uid'])
        sida_run.remove_output(w.out, e)
        secs.append(float(e['seconds']))
        stamps.append(time.time())
    startup = (stamps[0] - t_start - secs[0]) if stamps else 0.0
    return len(secs), secs, stamps, max(0.0, startup)

def block_rows(block):
    rows = ROWS[block]
    if block == 'p3b' and 'p3b_subset' in PLAN['applied']:
        keep = set(PLAN['p3b_subset']); rows = [r for r in rows if str(r['uid']) in keep]
    if block == 'p3' and 'p3_subset' in PLAN['applied']:
        keep = set(PLAN['p3_subset']); rows = [r for r in rows if str(r['uid']) in keep]
    return rows

def fallback_subsets():
    # the seeded fallback subsets (a: P3b 3,000; b: BR-Gen 2,400); the dry run's tiny sets are kept whole
    p3b = sida.p3b_subset(ROWS['p3b']) if len(ROWS['p3b']) >= 3000 else [r['uid'] for r in ROWS['p3b']]
    try:
        p3 = sida.p3_subset(ROWS['p3'])
    except sida.SidaError:
        if not DRY:
            raise
        p3 = [r['uid'] for r in ROWS['p3']]
    return p3b, p3

def check_projection(block, logs, spi, startup):
    # the compute rule: project the rest of R3; apply the fallbacks in order; save the decision
    todo, todo_sub = {}, {}
    for b in ORDER:
        done = len(done_both(open_logs(b))) if b != block else len(done_both(logs))
        todo[b] = max(0, len(block_rows(b)) - done)
    p3b_sub, p3_sub = fallback_subsets()
    todo_sub['p3b'] = max(0, len(p3b_sub) - len(done_both(open_logs('p3b')) & set(p3b_sub)))
    done_p3 = done_both(logs) if block == 'p3' else done_both(open_logs('p3'))
    todo_sub['p3'] = max(0, len(p3_sub) - len(done_p3 & set(p3_sub)))
    # every remaining block starts the worker twice (the first 50 images, then the rest): its load time counts
    starts = 1 + 2 * sum(1 for b in ORDER[ORDER.index(block) + 1:] if todo[b])
    plan = sida.plan(spent_cu=spent() + sida.projected_cu(startup, starts, RATE), cap_cu=RUN_CAP, rate=RATE,
                     seconds_per_image=spi, todo=todo,
                     todo_subset=todo_sub, part_b_cu=0.0 if 'skip_part_b' in PLAN['applied'] else PART_B_CU)
    for step in plan['applied']:
        if step not in PLAN['applied']:
            PLAN['applied'].append(step)
            if step == 'p3b_subset':
                PLAN['p3b_subset'] = list(p3b_sub); PLAN['p3b_subset_sha256'] = sida.list_sha256(p3b_sub)
            if step == 'p3_subset':
                PLAN['p3_subset'] = list(p3_sub); PLAN['p3_subset_sha256'] = sida.list_sha256(p3_sub)
    PLAN['checks'].append({'block': block, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                           **{k: plan[k] for k in ('projected_before_cu', 'projected_cu', 'applied', 'todo', 'stop',
                                                   'seconds_per_image')}, 'startup_seconds': startup,
                           'worker_starts_left': starts})
    PLAN[f'checked_{block}'] = True
    save_plan()
    print('projection:', PLAN['checks'][-1])
    if plan['stop']:
        PLAN['stopped'] = 'projection over the cap after every fallback: stop and ask Dhanush'
        save_plan()
        raise phasec.StopAtCap(PLAN['stopped'])

_LOGS = {}
def _image_log(block, h):
    path, header = OUT / f'r3_{block}_{h}_images.jsonl', {'provenance': prov(block, {'head': h})}
    try:
        return wholeimage.ImageLog(path, header)
    except ValueError:
        # a log written under other code or inputs (Dhanush, 25 Dec 2026): kept as *.superseded.jsonl, never used.
        # The fidelity logs reach here only when the block reruns (its carry-over was refused).
        k, dest = 0, path.with_name(path.stem + '.superseded.jsonl')
        while dest.exists():
            k += 1; dest = path.with_name(f'{path.stem}.superseded{k}.jsonl')
        path.rename(dest)
        SUPERSEDED.append(dest.name)
        print('set aside (written under other code):', dest.name)
        return wholeimage.ImageLog(path, header)

def open_logs(block):
    if block not in _LOGS:
        _LOGS[block] = {h: _image_log(block, h) for h in sida_run.HEADS}
    return _LOGS[block]

def part_a_block(block):
    def fn():
        logs = open_logs(block)
        if not PLAN.get(f'checked_{block}'):   # the first 50 images, then the projection and the fallbacks
            n, secs, stamps, startup = score(block, block_rows(block), logs, lambda n: n >= CHECK_AFTER or STOP())
            if secs:
                # the slower of the worker's speed and ours (our scoring runs beside it)
                wall = (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else secs[0]
                check_projection(block, logs, max(float(np.median(secs)), wall), startup)
        score(block, block_rows(block), logs, lambda n: STOP())
        if STOP():
            raise phasec.StopAtCap(f'{block}: stopped before the cap; {len(done_both(logs))} images kept in the logs')
        keep = {str(r['uid']) for r in block_rows(block)}
        out = {'block': block, 'label': sida.LABEL, 'mask': sida.MASK_LABEL, 'images': len(keep),
               'subset': block in ('p3', 'p3b') and f'{block}_subset' in PLAN['applied'], 'heads': {}}
        for h in sida_run.HEADS:
            recs = [r for r in logs[h].records if str(r['uid']) in keep]
            assert len(recs) == len(keep), f'{block}/{h}: {len(recs)} of {len(keep)} images scored'
            if block == 'p3':
                out['heads'][h] = {'p3': phasec.p3_summary(recs), 'csv': write_rows(f'r3_p3_{h}_counts.csv', recs)}
            elif block == 'p2':
                edited = [{k: v for k, v in r.items() if k != 'kind'} for r in recs if r.get('kind') == 'edited']
                rows = rescore.p2_rows(edited, 'model')
                out['heads'][h] = {'p2': runner.p2_summary(edited, 'model'), 'csv': write_rows(f'r3_p2_{h}_counts.csv', rows)}
            else:
                out['heads'][h] = {'p3b': phasec.p3b_summary(recs), 'csv': write_rows(f'r3_p3b_{h}_counts.csv', recs)}
        return out
    return fn

def fidelity_block():
    # 1. SIDA's own test() as released (it uses the true answer as input text)
    jf = LOCAL / 'r3_fidelity_authors.json'   # inside the worker's --root; copied to Drive below
    wf = sida_run.Worker(PY, FID_MODE, jf, COMMON + ['--dataset-dir', str(FID_DIR)] + (['--fake-fidelity'] if DRY else []),
                         WORKER_LOG, out_file=True)
    wf.start(LOCAL / 'unused_queue.jsonl')
    list(wf.entries(poll=0.2 if DRY else 5.0))
    shutil.copyfile(jf, OUT / jf.name)
    authors = json.loads(jf.read_text())
    pc = authors.get('per_class') or {}
    class_mean = float(np.mean([v['accuracy'] for v in pc.values()]) * 100) if pc else authors['accuracy']
    setup = sida.setup_check({'ciou': authors['ciou'], 'class_mean_accuracy': class_mean})
    # 2. the fixed answer on the same 2,000 images: our standard metrics, and the authors' formulas from our counts
    logs = open_logs('fidelity')
    score('fidelity', FID_ROWS, logs, lambda n: STOP())
    if STOP():
        raise phasec.StopAtCap('fidelity: stopped before the cap')
    recs = logs['sida'].records
    rows = [{'true': TO_IDX[r['label']], 'pred': TO_IDX[{v: k for k, v in sida.TO_OURS.items()}[r['label_pred']]],
             'intersection': r['mask']['tp'] if r.get('mask') else 0,
             'union': (r['mask']['tp'] + r['mask']['fp'] + r['mask']['fn']) if r.get('mask') else 0} for r in recs]
    tamp = [r['mask'] for r in recs if r.get('mask')]
    pooled = rescore.ratios(rescore.pooled_counts(tamp))
    pos = np.sum([np.asarray(m['hist_pos']) for m in tamp], axis=0)
    neg = np.sum([np.asarray(m['hist_neg']) for m in tamp], axis=0)
    return {'label': sida.FIDELITY_LABEL, 'authors_code': authors, 'authors_class_mean_accuracy': class_mean,
            'setup_check': setup, 'subset_list_sha256': FID.get('list_sha256'),
            'fixed_answer': {'images': len(recs), 'authors_formulas_from_our_counts': sida.authors_metrics(rows),
                             'pooled': pooled, 'pixel_auc': hist_auc(pos, neg), 'tampered_images': len(tamp)}}

TAR_SHA['fidelity'] = FID_SHA
CARRY_FILE = OUT / 'r3_fidelity_carry_over.json'

def carry_over_fidelity(current=None):
    # Dhanush, 25 Dec 2026: the finished fidelity block is carried over a code change only if everything but the
    # code hash matches, and a CPU re-check from its stored files gives identical metrics (else STOP); otherwise
    # it reruns. Returns the block with its carry-over record, or None (run_block reuses or reruns as usual).
    path = OUT / 'block_r3_fidelity.json'
    if not path.is_file():
        return None
    saved = json.loads(path.read_text())
    current = prov('fidelity') if current is None else current
    if saved.get('_provenance') == current:
        return None
    then = json.loads(CARRY_FILE.read_text()) if CARRY_FILE.is_file() else None
    if then is None:   # the record of the session that produced the block (written before this session's)
        rec = json.loads(RESULT.read_text()) if RESULT.is_file() else {}
        then = {'git_commit': rec.get('git_commit'), 'env': rec.get('env') or {}, 'code': saved['_provenance'].get('code')}
    ok = sida_carry.checks(saved, current, FID, then['env'], ENV_REC)
    print('fidelity carry-over checks:', ok)
    if not ok['ok']:
        print('the fidelity block is not carried over; it reruns')
        return None
    authors = json.loads((OUT / 'r3_fidelity_authors.json').read_text())
    recs = sida_carry.read_records(OUT / 'r3_fidelity_sida_images.jsonl')
    again = sida_carry.recheck(saved, authors, recs)   # raises CarryOverError (STOP) on any difference
    record = {'label': sida_carry.LABEL.format(commit=then['git_commit']), 'from_git_commit': then['git_commit'],
              'from_code': then['code'], 'to_code': current['code'], 'checks': ok, 'recheck': again}
    if not CARRY_FILE.is_file():
        CARRY_FILE.write_text(json.dumps({**then, 'first_carried': record}, indent=1))
    out = {k: v for k, v in saved.items() if k != '_provenance'}
    out['carried_over'] = record
    return out

RESULTS['r3_fidelity'] = carry_over_fidelity()
if RESULTS['r3_fidelity'] is not None:
    LOG.setdefault('blocks', {})['r3_fidelity'] = {'status': 'carried_over', 'label': RESULTS['r3_fidelity']['carried_over']['label']}
    print(RESULTS['r3_fidelity']['carried_over']['label'])
else:
    _old_block = OUT / 'block_r3_fidelity.json'
    if _old_block.is_file() and json.loads(_old_block.read_text()).get('_provenance') != prov('fidelity'):
        # the block reruns: its earlier result is kept beside it, never used (its logs are set aside on opening)
        shutil.copyfile(_old_block, OUT / 'block_r3_fidelity.superseded.json')
        SUPERSEDED.append('block_r3_fidelity.superseded.json')
    RESULTS['r3_fidelity'] = phasec.run_block('r3_fidelity', EST['r3_fidelity'], fidelity_block, out_dir=OUT, log=LOG,
                                              t0=T0, cu_cap=CAP, rate=RATE, provenance=prov('fidelity'))
FIDELITY_OK = bool(RESULTS['r3_fidelity'] and RESULTS['r3_fidelity']['setup_check']['pass'])
if RESULTS['r3_fidelity']:
    print('fidelity setup check:', RESULTS['r3_fidelity']['setup_check'])
if FIDELITY_OK and not PLAN.get('stopped'):
    for b in ORDER:
        RESULTS[f'r3_{b}'] = phasec.run_block(f'r3_{b}', EST[f'r3_{b}'], part_a_block(b), out_dir=OUT, log=LOG, t0=T0,
                                             cu_cap=CAP, rate=RATE, provenance=prov(b, {'plan': PLAN['applied']}))
        print(b, LOG['blocks'].get(b) or LOG['blocks'].get(f'r3_{b}'))
elif RESULTS['r3_fidelity']:
    print('Part A does not start: the fidelity setup check failed (', RESULTS['r3_fidelity']['setup_check']['reasons'],
          '). Tell Claude; nothing is changed to close the gap.')"""

C07 = r"""# Cell 7: the result file, the compute record (balance), then release the runtime
def record():
    data = {'step': STEP, 'label': sida.LABEL, 'mask': sida.MASK_LABEL, 'dry_run': DRY, 'branch': BRANCH,
            'session': info, 'git_commit': info['git_commit'], 'sida_commit': SIDA_HEAD, 'weights': WEIGHTS_REC,
            'clip': CLIP_REC, 'env': ENV_REC, 'licences': {'code': sida.CODE['licence'],
            'weights': sida.WEIGHTS['sida']['licence'], 'sidset': sida.SIDSET_LICENCE},
            'caps': {'run_cap_cu': RUN_CAP, 'run_balance_start': RUN_BALANCE_START, 'balance_start': CU_BALANCE_START,
                     'cap_this_session_cu': CAP, 'spent_before': SPENT_BEFORE},
            'rate_cu_per_h': RATE, 'estimates': EST, 'blocks': LOG.get('blocks', {}), 'plan': PLAN,
            'staging': {'tar_sha256': TAR_SHA, 'dev_sha256': DEV['dev_sha256']},
            'results': {k: v for k, v in RESULTS.items() if v is not None}, 'superseded_logs': SUPERSEDED,
            'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
    RESULT.write_text(json.dumps(data, indent=1, default=phasec._json_default))
    print('saved', RESULT.name, '| blocks', {k: (v['status'], v.get('minutes')) for k, v in LOG.get('blocks', {}).items()})
    return session.finish(OUT, T0, gpu=GPU or 'cpu', name='compute_r3_sida.json', balance_start=CU_BALANCE_START,
                          extra={'git_commit': info['git_commit'], 'run': 'R3', 'run_cap_cu': RUN_CAP,
                                 'run_balance_start': RUN_BALANCE_START, 'cap_cu_session': CAP})
COMPUTE = record()
if DRY:
    for k in ('r3_fidelity', 'r3_p3', 'r3_p2', 'r3_p3b'):
        assert LOG['blocks'][k]['status'] == 'done', LOG
    assert FIDELITY_OK and RESULTS['r3_fidelity']['fixed_answer']['images'] == 7
    assert RESULTS['r3_fidelity']['fixed_answer']['tampered_images'] == 3
    assert RESULTS['r3_p3']['heads']['sida']['p3']['all']['images'] == 4
    assert RESULTS['r3_p2']['heads']['sida']['p2']['all']['images'] == 3   # 4 edited, 1 in the dev hold-out
    assert RESULTS['r3_p3b']['heads']['sida_gated']['p3b'] is not None
    assert (OUT / 'r3_p2_sida_counts.csv').is_file() and (OUT / 'r3_p3_sida_gated_counts.csv').is_file()
    assert PLAN['checked_p3'] and PLAN['checks'] and PLAN['applied'] == [], PLAN
    # a rerun reuses the finished blocks; the logs keep every image
    _again = {}
    assert phasec.run_block('r3_p3', 0.0, lambda: {}, out_dir=OUT, log=_again, t0=T0, cu_cap=CAP, rate=RATE,
                            provenance=prov('p3', {'plan': PLAN['applied']}))
    assert _again['blocks']['r3_p3']['status'] == 'reused', _again
    # fallback a draws 1,000 per class from the P3b labels exactly as the tars store them (25 Dec 2026 fix)
    _labs = sorted({r['label'] for r in ROWS['p3b']})
    assert _labs == ['edited', 'generated', 'real'], _labs
    assert len(sida.p3b_subset([{'uid': f'x/{l}/{i}', 'label': l} for l in _labs for i in range(1000)])) == 3000
    # carry-over: a block that differs only in the code hash is carried over after an identical re-check ...
    _cur = dict(prov('fidelity')); _cur['code'] = dict(_cur['code'], src='0' * 40)
    _c = carry_over_fidelity(_cur)
    assert _c is not None and _c['carried_over']['recheck']['identical'] and CARRY_FILE.is_file(), _c
    assert _c['setup_check'] == RESULTS['r3_fidelity']['setup_check']
    # ... but not when anything else differs (it then reruns)
    assert carry_over_fidelity(dict(_cur, sida_commit='x')) is None
    # a fidelity log written under other inputs is set aside when the block reruns (Codex review of #200)
    _fl = OUT / 'r3_fidelity_sida_images.jsonl'
    _fkeep = _fl.read_text()
    _fl.write_text(json.dumps({'header': {'provenance': 'other inputs'}}) + '\n')
    _LOGS.pop('fidelity', None)
    assert len(open_logs('fidelity')['sida'].records) == 0 and 'superseded' in SUPERSEDED[-1]
    _fl.write_text(_fkeep); _LOGS.pop('fidelity', None)
    # a Part A log written under other code is set aside, never used
    _old = OUT / 'r3_p3_sida_images.jsonl'
    _keep = _old.read_text()
    _old.write_text(json.dumps({'header': {'provenance': 'other code'}}) + '\n')
    _LOGS.pop('p3', None)
    assert len(open_logs('p3')['sida'].records) == 0 and SUPERSEDED and (OUT / SUPERSEDED[-1]).is_file()
    _old.write_text(_keep); _LOGS.pop('p3', None)
    # the fallbacks apply in their fixed order when the projection passes the cap
    assert sida.plan(spent_cu=0, cap_cu=RUN_CAP, rate=RATE, seconds_per_image=20.0, todo={'p3': 6000, 'p2': 1948, 'p3b': 6000},
                     todo_subset={'p3': 2400, 'p3b': 3000}, part_b_cu=1.5)['applied'] == list(sida.FALLBACK_ORDER)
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
