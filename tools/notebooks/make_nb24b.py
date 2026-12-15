"""Generator for ``notebooks/24b_trufor.ipynb`` (Tranche 1, T1-c: TruFor on P2, P3 and P3b; L4 GPU).

Rebuilt on 15 Dec 2026 from the committed notebook at main ``c3b47b1``, with no cell changed, before
the approved TruFor P2 rerun (Dhanush, 15 Dec 2026). ``tests/test_notebook_generators.py`` checks
that it writes that notebook byte for byte. Change notebook 24b only here, then run
``python tools/notebooks/make_nb24b.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/24b_trufor.ipynb"
# The committed notebook asks Colab for an L4 GPU.
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 24b · Tranche 1, T1-c: TruFor (released weights, zero-shot) on P2, P3 and P3b, one L4 session

**P2 rerun with per-image pixel counts (Tranche 1 addendum, Dhanush, 15 Dec 2026). This version of the notebook runs only this.** Run 3 scored P2 but saved no per-image pixel counts, so the P2 pooled IoU and F1 have no CI and no paired difference. This session:
1. scores **P2 only**, with the same scoring code as P3 and P3b (`src` tree `31e00a5`; the diff is recorded in `docs/TESTING.md` before the run), and writes one row per edited image with integer **TP / FP / FN / TN**, pixels and mask pixels (`rescore.p2_rows`, the columns of our own `rescore_counts_s42_p2.csv`) to `t1c_p2_trufor_counts.csv`, in a new block `block_t1c_trufor_p2_counts.json`; run 3's P2 files are never overwritten;
2. applies the pixel limit (`trufor_pixel_limit.json`, measured on the L4 by run 4) to P2 too and reports the size skips as n / N (expected 0);
3. checks the **pre-registered stop rule**: if the pooled edited IoU differs from run 3's 0.31662559647909677 by more than 0.005, it prints STOP, and nothing is reported until Claude and Dhanush have looked at it;
4. loads the P3 and P3b blocks of runs 4 and 5 read-only (not rerun), and does not rewrite `t1c_trufor.json` or `t1c_trufor_paired.json`.

**Cap:** 1.5 CU by balance for this addendum (counted from 78.77, the balance when it was approved), and the session cap. Estimate 1.4 CU: the P2 block 1.0 (run 3's P2 block took 15.96 min = 0.73 CU at the L4 rate) plus 0.4 setup; the block starts only if CU used + 1.0 stays within the cap. **Inside the block** the deadline of P3 and P3b (run 4) is checked before each image: the block stops cleanly before the cap, every finished image is kept in `t1c_p2_trufor_images.jsonl`, and the next session resumes from it. A stopped P2 block is **incomplete**: no block file, no CSV, no stop-rule verdict, and its values stay PENDING until it finishes (Codex on #125, Dhanush, 15 Dec 2026). **Results** (send to Claude): `t1c_trufor_p2_counts.json`, `block_t1c_trufor_p2_counts.json`, `t1c_p2_trufor_counts.csv`, `compute_t1c_trufor_p2_counts.json`, and the balance Colab shows after the run.

The rest of this cell describes the earlier T1-c sessions (runs 3 to 5), whose P3 and P3b results stand.

**L4. Run it only after Dhanush's go-ahead.** Tranche 1 was approved on 8 Dec 2026 with a cap of 17.6 CU, raised to **21.1 CU** on 9 Dec 2026 for this rerun. This is its own session, so TruFor's dependencies stay apart from the detection environment.

**Rerun of P3 and P3b (Dhanush, 9 Dec 2026).** Run 3 scored P2 (it stands; its block file is kept and not rerun) and stopped on P3 and P3b with CUDA out-of-memory: TruFor runs the whole image at full resolution and its authors never resize, so some images do not fit on an L4. Resizing would destroy TruFor's noise traces, so this rerun:
1. measures, **before any image**, the largest blank square the model runs on (on this L4), and fixes the pixel limit at 0.9 times that pixel count (W x H, any aspect ratio), saved to `trufor_pixel_limit.json` and reused by any later session;
2. reads every image's size from its header and skips the images above the limit, listing each with its size; an image that still runs out of memory is skipped and listed apart ("skipped (OOM)");
3. writes each finished image to a per-image log on Drive, so a crash or a stop keeps them, and a later session resumes;
4. stops a block cleanly before this session's cap (a time limit inside the block);
5. reports **n scored / N**, and our model (unified, seed 42) on the **same** images, from its saved per-image files (no GPU), next to our full-set numbers;
6. runs P3 first, then P3b only if its estimate still fits under the cap.

**What this session does (T1-c):**
1. Clones TruFor at its pinned commit (on the local disk only; nothing of it is committed or copied to Drive) and checks `TruFor_weights.zip` (size and SHA-256 from `docs/COMPUTE_PLAN.md`); the checkpoint `weights/trufor.pth.tar` is taken from that zip and loaded strictly. A wrong commit or hash stops the notebook.
2. Scores, with the authors' `test.py` protocol (the whole image at full resolution, batch 1, cuDNN as in their config, float32):
   - **P2** (DiffSeg30k test): the localization map against each mask, pooled edited IoU at threshold 0.5, as for our model (`runner.p2_summary`); the image score on real images;
   - **P3** (BR-Gen paired subset): pixel metrics as for our model (`phasec.p3_summary`);
   - **P3b** (SID-Set validation): the SID-Set masks are audited first, then 3-class accuracy and the tampered pixels (`phasec.p3b_summary`). TruFor has no "generated" class: its image score says edited or real, so a fully synthetic image is never classed correctly; this is stated with its row.
3. The localization map is `softmax(pred)[1]`; the image score is `sigmoid(det)`, labelled edited at 0.5.

**Label of every row:** *released weights, zero-shot*. Licence: GRIP-UNINA, non-profit use only; the authors are cited with the results.

**Caps, checked before every block and inside it:** this notebook 3.5 CU; the session 11.4 CU; the tranche (99.14 − the balance now) + estimate ≤ 21.1.

**If the session drops, run all cells again:** a finished block is reused if its inputs are unchanged.

**Results** (send to Claude): `Paper 1/runs/phase_c/t1c_trufor.json`, `t1c_trufor_paired.json`, `trufor_pixel_limit.json`, the block files `block_t1c_trufor_*.json`, the CSVs `t1c_*.csv`, and `compute_t1c_trufor.json`. Also send the balance Colab shows after the run."""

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

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first), then TruFor's dependencies
import csv, datetime, json, logging, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # before the first CUDA allocation
logging.basicConfig(level=logging.INFO, force=True)
if not DRY:   # TruFor's pinned config library (trufor_conda.yaml at ae54475); timm comes with Colab
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'yacs==0.1.8', 'timm'], check=True)
import numpy as np, torch
from eviground.baselines import budget, fake, paired, trufor, upstream, wholeimage
from eviground.data import testcache
from eviground.env import get_paths, session_info
from eviground.eval import phasec, rescore, runner, testsets
from eviground.utils import session

STEP = 'Tranche 1 addendum, T1-c: TruFor P2 rerun with per-image pixel counts'
TRANCHE = 'T1-c (addendum, 15 Dec 2026)'
LABEL = 'released weights, zero-shot'
BASELINES = ['trufor']
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
# Tranche 1 closed at 78.86 (14 Dec 2026). This addendum (Dhanush, 15 Dec 2026) has its own cap, counted from the
# balance when it was approved; the same on every resume
TRANCHE_BALANCE_START = 78.77
TRANCHE_CAP = 1.5
SESSION_CAP = 11.4             # Dhanush, 8 Dec 2026: per-session cap
NOTEBOOK_CAP = 1.5             # Dhanush, 15 Dec 2026: the addendum cap
RATE = 2.74                    # CU per hour on an L4, measured (planning rate)
# run 3's P2 block: 15.96 min for 2,434 images = 0.73 CU at RATE; 1.0 so the block starts only if setup used
# at most 0.5 CU (Dhanush, 15 Dec 2026); inside it, the deadline below is checked before each image
EST = {'t1c_trufor_p2_counts': 1.0}
SETUP_CU = 0.4                 # pip, one tar staged, the model (the pixel limit is reused, not measured)
RESERVE_CU = 0.15              # kept for the paired cell and the records: a block stops before CAP - RESERVE_CU
CALIBRATION = {'lo': 256, 'hi': 16384, 'step': 64}   # square sides tried on a blank image (binary search)
EST_CU = round(sum(EST.values()) + SETUP_CU, 2)
STAGE_TRIES = 3
T0 = time.time()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:   # fake world, fake upstream repository, CPU
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_t1c_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = TRANCHE_BALANCE_START
    # the dry run first builds stand-ins for the P3 and P3b blocks of runs 4 and 5, with the same code
    EST = {'t1c_trufor_p3': 0.0, 't1c_trufor_p3b': 0.0, **dict.fromkeys(EST, 0.0)}
    EST_CU = 0.0
    CALIBRATION = {'lo': 32, 'hi': 512, 'step': 4}   # the fake TruFor runs out of memory above 20,000 pixels
paths.ensure()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if not DRY:
    assert torch.cuda.is_available(), 'T1-c needs a GPU runtime (L4)'
CACHE = paths.runs / 'cache' / 'tests'
BASELINE_DIR = paths.runs / 'baselines'
OUT = paths.runs / 'phase_c'
LOCAL = paths.local_data / 't1c'
UPSTREAM_DIR = (LOCAL / 'upstream') if DRY else Path('/content/upstream')
RESULT = OUT / 't1c_trufor_p2_counts.json'          # t1c_trufor.json (runs 3 to 5) is not rewritten
COMPUTE_NAME = 'compute_t1c_trufor_p2_counts.json'
TARS = ['p2'] + (['p3_brgen', 'p3b'] if DRY else [])   # P3 and P3b stand from runs 4 and 5; the dry run builds them first
P2_BLOCK = OUT / 'block_t1c_trufor_p2.json'   # run 3's P2 result: read only, the reference of the stop rule
P2_NAME = 't1c_trufor_p2_counts'              # this rerun's block (a new file; run 3's is never overwritten)
P2_CSV = 't1c_p2_trufor_counts.csv'
P2_LOG = 't1c_p2_trufor_images.jsonl'         # this rerun's per-image log: a stopped block resumes from it
KEPT = {'t1c_trufor_p3': OUT / 'block_t1c_trufor_p3.json', 't1c_trufor_p3b': OUT / 'block_t1c_trufor_p3b.json'}
# the pre-registered stop rule (Dhanush, 15 Dec 2026): |pooled edited IoU - run 3's| > 0.005 -> stop and report
RUN3_P2_IOU = 0.31662559647909677
STOP_TOLERANCE = 0.005
if DRY:   # the fake TruFor marks exactly the edited region, so the dry run's stop rule passes
    RUN3_P2_IOU = 1.0
LIMIT_FILE = OUT / 'trufor_pixel_limit.json'
PAIRED = OUT / 't1c_trufor_paired.json'
OURS = {'p3_rows': OUT / 'rescore_counts_s42_p3.csv', 'p3_block': OUT / 'block_s42_p3.json',      # notebook 17e / 17
        'p3b_rows': OUT / 'p3b_unified_postfreeze_seed42.csv', 'p3b_block': OUT / 'block_p3b_postfreeze.json'}   # 17d
OUT.mkdir(parents=True, exist_ok=True); LOCAL.mkdir(parents=True, exist_ok=True)
HARDWARE = {'gpu': info.get('gpu_name'), 'dtype': 'float32 (the upstream test code; no autocast)',
            'cudnn': 'as trufor_ph3.yaml sets it (enabled false)'}
print('baselines', BASELINES, '| commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| estimate', EST_CU, 'CU')"""

C03 = r"""# Cell 3: in the dry run, a fake world (P2, P3, P3b tars); then the caps and the pre-flight
if DRY:
    from PIL import Image
    rng = np.random.default_rng(0)
    SRC = paths.local_data / 'dry_src'
    def _png(name, arr):
        p = SRC / name; p.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(arr).save(p); return str(p)
    def _img(edited, h=96, w=128):   # the edited region bright, the rest dark: the fake TruFor marks bright pixels
        a = rng.integers(0, 56, (h, w, 3), dtype=np.uint8)
        if edited:
            a[h // 4:h // 2, w // 4:w // 2] = 230
        return a
    def _mask(h=96, w=128, v=255):
        m = np.zeros((h, w), np.uint8); m[h // 4:h // 2, w // 4:w // 2] = v; return m
    _rows = {'p2': [], 'p3_brgen': [], 'p3b': []}
    for i in range(3):
        uid = f'diffseg30k/validation/{i}.png'
        _rows['p2'].append({'uid': uid, 'source': 'diffseg30k', 'label': 'edited', 'role': 'test_P2',
                            'base_type': 'real', 'mask_base': '', 'path': _png(uid, _img(True)),
                            'mask_path': _png(uid + '.mask.png', _mask(v=2))})
    uid = 'coco/val2017/000000000001.jpg'
    _rows['p2'].append({'uid': uid, 'source': 'coco', 'label': 'real', 'role': 'test_P2', 'path': _png(uid, _img(False))})
    # P3: two that fit, one above the pixel limit (160 x 160: skipped by size), one that runs out of memory
    # under the limit (the fake TruFor fails on an odd height: skipped (OOM))
    for i, (meth, h, w) in enumerate((('LaMa', 96, 128), ('SDXL', 96, 128), ('MAT', 160, 160), ('LaMa', 97, 128))):
        uid = f'BR-Gen/Forged/{meth}/Stuff/ImageNet/{i}_stuff.png'
        _rows['p3_brgen'].append({'uid': uid, 'source': 'brgen', 'label': 'edited', 'path': _png(uid, _img(True, h, w)),
                                  'mask_path': _png(f'BR-Gen/Mask/Stuff/ImageNet/{i}_stuff.png', _mask(h, w))})
    for lab, h, w in (('real', 96, 128), ('full_synthetic', 96, 128), ('tampered', 96, 128), ('real', 200, 120)):
        uid = f'sidset/validation/{lab}/{h}.png'   # the 200 x 120 real image is above the limit
        r = {'uid': uid, 'source': 'sidset', 'label': lab, 'role': 'test_P3b', 'path': _png(uid, _img(lab == 'tampered', h, w))}
        if lab == 'tampered':
            r['mask_path'] = _png(uid + '.mask.png', _mask(h, w))
        _rows['p3b'].append(r)
    _build = paths.local_data / 'dry_build'
    for t, rs in _rows.items():
        testcache.publish(testcache.build(rs, t, _build), _build, CACHE, seed=42)
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'T1-c runs on an L4; the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
# the caps (Dhanush, 8 Dec 2026): a block runs only if CU used in this session + its estimate <= CAP, i.e. all of
#   used + est <= NOTEBOOK_CAP,   used + est <= SESSION_CAP,   (TRANCHE_BALANCE_START - CU_BALANCE_START) + used + est <= TRANCHE_CAP
TRANCHE_LEFT = phasec.session_cap(TRANCHE_CAP, TRANCHE_BALANCE_START, CU_BALANCE_START)   # refuses at 0
CAP = min(NOTEBOOK_CAP, SESSION_CAP, TRANCHE_LEFT)
assert CAP <= CU_BALANCE_START, 'the cap is above the balance'
print(f'caps: notebook {NOTEBOOK_CAP} | session {SESSION_CAP} | tranche {TRANCHE_CAP} - spent '
      f'({TRANCHE_BALANCE_START} - {CU_BALANCE_START}) = {TRANCHE_LEFT} | this session: {CAP} CU')
NEEDED = {'baseline weights folder': BASELINE_DIR, 'P2 block (run 3, the stop-rule reference)': P2_BLOCK,
          'pixel limit (run 4, L4)': LIMIT_FILE, **{f'{k} block (kept)': f for k, f in KEPT.items()},
          **{f'tar {t}': testcache.paths(CACHE, t)[0] for t in TARS}}
PREFLIGHT = session.preflight(
    {'notebook': '24b TruFor (T1-c)', 'gpu': GPU, 'baselines': BASELINES, 'label': LABEL,
     'notebook cap (CU)': NOTEBOOK_CAP, 'session cap (CU)': SESSION_CAP, 'tranche cap (CU)': TRANCHE_CAP,
     'tranche start balance': TRANCHE_BALANCE_START, 'balance at start': CU_BALANCE_START,
     'cap this session (CU)': CAP, 'blocks': list(EST), 'result file': RESULT},
    paths=NEEDED if not DRY else {k: v for k, v in NEEDED.items() if k.startswith('tar ')},
    est_cu=min(EST_CU, CAP), cu_left=CU_BALANCE_START)
for t in TARS:
    assert testcache.is_ready(CACHE, t), f'{t}: no verified tar on Drive (run notebook 16)'
if not DRY:   # the stop rule's reference is run 3's own block
    _ref = json.loads(P2_BLOCK.read_text())['p2']['all']['iou_edited']
    assert _ref == RUN3_P2_IOU, f'run 3 P2 IoU on Drive is {_ref}, expected {RUN3_P2_IOU}'"""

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

C05 = r"""# Cell 5: the model (strict load); the pixel limit (measured before any image); the size pre-filter; the blocks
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
CODE = phasec.code_tree(REPO, ('src', 'configs', 'notebooks/24b_trufor.ipynb'))
MODEL = trufor.build(ROOTS['trufor'], WEIGHTS['trufor'], DEVICE)
PRED = trufor.predictor(MODEL, DEVICE)
print('model built; strict load passed: trufor')

# the pixel limit, fixed before any image is scored (Dhanush, 9 Dec 2026): the largest blank square the model runs
# on, on this GPU, x 0.9; applied to W x H whatever the aspect ratio. Measured once and reused by later sessions.
if LIMIT_FILE.is_file():
    CAL = json.loads(LIMIT_FILE.read_text())
    assert CAL['gpu'] == GPU, f"the pixel limit was measured on {CAL['gpu']}, this runtime has {GPU}"
    print('pixel limit reused from', LIMIT_FILE.name)
else:
    _t = time.time()
    CAL = budget.calibrate(trufor.blank_fits(MODEL, DEVICE), **CALIBRATION)
    CAL.update(gpu=GPU, torch=torch.__version__, minutes=round((time.time() - _t) / 60, 2),
               utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    LIMIT_FILE.write_text(json.dumps(CAL, indent=1))
PIXEL_LIMIT = CAL['pixel_limit']
print(f"pixel limit {PIXEL_LIMIT:,} (0.9 x {CAL['side']} x {CAL['side']}, measured on {CAL['gpu']})")

# the size pre-filter: every image's (H, W) from its header, before any decoding or scoring
SPLIT, SIZES = {}, {}
for t in TARS:   # P2 too (15 Dec 2026): the same limit as P3 and P3b; expected to skip none
    keep, skipped, SIZES[t] = budget.split_by_size(ROWS[t], PIXEL_LIMIT)
    SPLIT[t] = {'keep': keep, 'skipped': skipped}
    print(f'{t}: N {len(ROWS[t])} | within the limit {len(keep)} | skipped (size) {len(skipped)}')
    for x in skipped:
        print(f"   skipped (size): {x['uid']}  {x['h']} x {x['w']} = {x['pixels']:,} pixels")

DEADLINE = T0 + (CAP - RESERVE_CU) / RATE * 3600   # a block stops cleanly before this (Dhanush, 9 Dec 2026)
STOP = lambda: time.time() > DEADLINE
print('blocks stop by', datetime.datetime.fromtimestamp(DEADLINE, datetime.timezone.utc).strftime('%H:%M UTC'),
      f'(cap {CAP} CU - reserve {RESERVE_CU} at {RATE} CU/h)')

def free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def prov(tar, limit=False):
    p = {'code': CODE, 'upstream': UP['trufor'], 'label': LABEL, 'protocol': wholeimage.PROTOCOL,
         'hardware': HARDWARE, 'tar': TAR_SHA[tar]}
    if limit:   # P3 / P3b: the pixel limit is an input of the block and of its per-image log
        p['pixel_limit'] = {k: CAL[k] for k in ('pixel_limit', 'side', 'margin', 'gpu')}
    return p

NOTE = 'TruFor has no "generated" class: its image label is edited or real'

def pools_to(rows, ref):   # the rows' summed integer counts give the block's pooled ratios exactly (same formulas)
    got = rescore.ratios(rescore.pooled_counts(rows))
    return len(rows) == ref['images'] and all(got[k] == ref[k] for k in rescore.RATIOS)

def p2_block(stop=None):
    # the addendum (15 Dec 2026): the images within the pixel limit; one row per edited image with its integer
    # TP / FP / FN / TN, pixels and mask pixels (rescore.p2_rows, as our rescore_counts_s42_p2.csv). Each finished
    # image is kept in a per-image log and the deadline is checked before each image, as for P3 and P3b (Codex on
    # #125): a stopped block writes no block file and no CSV, and the next session resumes from the log
    log = wholeimage.ImageLog(OUT / P2_LOG, {'provenance': prov('p2', True)})
    todo = [r for r in SPLIT['p2']['keep'] if str(r['uid']) not in log.done]
    print(f'p2: {len(log.records)} images already in the log, {len(log.oom)} skipped (OOM) earlier, {len(todo)} to score')
    diag = wholeimage.diagnosis_logged(PRED, fetched(testsets.file_item_tasks(todo)), log, should_stop=stop or STOP,
                                       oom_errors=(torch.OutOfMemoryError,), on_oom=free_gpu)
    cov = budget.coverage(len(ROWS['p2']), [r['uid'] for r in log.records], SPLIT['p2']['skipped'], log.oom, PIXEL_LIMIT)
    print(f"p2: scored {cov['scored']} / {cov['total']} | skipped (size) {len(cov['skipped_size'])} | skipped (OOM) {len(cov['skipped_oom'])}")
    rows = rescore.p2_rows(diag['edited'], 'model')
    summary = runner.p2_summary(diag['edited'], 'model')
    assert pools_to(rows, summary['all']), 'the P2 count rows do not pool to the block'
    real = diag['real']
    return {'baseline': 'trufor', 'label': LABEL, 'protocol': wholeimage.PROTOCOL, 'note': NOTE,
            'coverage': cov, 'size_filter': {'total': len(ROWS['p2']), 'kept': len(SPLIT['p2']['keep']),
                            'skipped': SPLIT['p2']['skipped'], 'pixel_limit': PIXEL_LIMIT},
            'p2': summary, 'rows_pool_to_block': True, 'csv': write_rows(P2_CSV, rows),
            'real': {'images': len(real),
                     'called_edited': (float(np.mean([r['heads']['model']['label'] == 'edited' for r in real]))
                                       if real else None),
                     'mean_marked_share': (float(np.mean([r['heads']['model']['marked_share'] for r in real]))
                                           if real else None)},
            'stats': diag['stats']}

def logged(t, stop):
    # TruFor on the images of t within the pixel limit, each finished image kept in a per-image log
    log = wholeimage.ImageLog(OUT / f't1c_{t}_trufor_images.jsonl', {'provenance': prov(t, True)})
    todo = [r for r in SPLIT[t]['keep'] if str(r['uid']) not in log.done]
    print(f'{t}: {len(log.records)} images already in the log, {len(log.oom)} skipped (OOM) earlier, {len(todo)} to score')
    recs, stats = wholeimage.score_logged(PRED, fetched(phasec.item_tasks(todo)), 'trufor', log, should_stop=stop,
                                          oom_errors=(torch.OutOfMemoryError,), on_oom=free_gpu)
    cov = budget.coverage(len(ROWS[t]), [r['uid'] for r in recs], SPLIT[t]['skipped'], log.oom, PIXEL_LIMIT)
    print(f"{t}: scored {cov['scored']} / {cov['total']} | skipped (size) {len(cov['skipped_size'])} | skipped (OOM) {len(cov['skipped_oom'])}")
    for x in cov['skipped_oom']:
        print(f"   skipped (OOM): {x['uid']}  {x['h']} x {x['w']} = {x['pixels']:,} pixels")
    return recs, stats, cov

def p3_block(stop=None):
    recs, stats, cov = logged('p3_brgen', stop or STOP)
    return {'baseline': 'trufor', 'label': LABEL, 'protocol': wholeimage.PROTOCOL, 'coverage': cov,
            'p3': phasec.p3_summary(recs), 'stats': stats, 'csv': write_rows('t1c_p3_trufor.csv', recs)}

def p3b_block(stop=None):
    audit = phasec.mask_audit(ROWS['p3b'])   # every SID-Set mask path, before any scoring (3 Dec 2026)
    print('P3b masks:', audit['masks'], '| same size', audit['same'], '| resized', len(audit['resized']),
          '| aspect > 2% (flagged)', len(audit['aspect_mismatch']), '| missing', audit['missing'], '| unreadable', audit['unreadable'])
    assert audit['ok'], audit
    recs, stats, cov = logged('p3b', stop or STOP)
    return {'baseline': 'trufor', 'label': LABEL, 'protocol': wholeimage.PROTOCOL, 'note': NOTE, 'coverage': cov,
            'p3b': phasec.p3b_summary(recs), 'mask_audit': audit, 'stats': stats,
            'csv': write_rows('t1c_p3b_trufor.csv', recs)}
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

C06 = r"""# Cell 6: the addendum (15 Dec 2026): P2 scored again with per-image pixel counts; P3 and P3b kept from runs 4
# and 5 (read only, not rerun); then the pre-registered stop rule
if DRY:   # stand-ins for the P3 and P3b blocks of runs 4 and 5, built with the same code, so there is something to
    # keep: P3 stops after one image, kept and resumed (as runs 4 and 5 did), then P3b
    _n = {'k': 0}
    def _stop_after_one():
        _n['k'] += 1
        return _n['k'] > 1
    assert block('t1c_trufor_p3', lambda: p3_block(_stop_after_one), prov('p3_brgen', True)) is None
    assert LOG['blocks']['t1c_trufor_p3']['status'] == 'stopped', LOG
    _kept = wholeimage.ImageLog(OUT / 't1c_p3_brgen_trufor_images.jsonl', {'provenance': prov('p3_brgen', True)})
    assert len(_kept.records) == 1, _kept.records
    LOG.pop('stopped')   # as in the next session
    block('t1c_trufor_p3', p3_block, prov('p3_brgen', True))
    block('t1c_trufor_p3b', p3b_block, prov('p3b', True))
    # P2 stops after one image (incomplete: no block file, no CSV, no verdict), then resumes in the next session
    _n['k'] = 0
    assert block(P2_NAME, lambda: p2_block(_stop_after_one), prov('p2', True)) is None
    assert LOG['blocks'][P2_NAME]['status'] == 'stopped', LOG
    assert len(wholeimage.ImageLog(OUT / P2_LOG, {'provenance': prov('p2', True)}).records) == 1
    assert not (OUT / f'block_{P2_NAME}.json').exists() and not (OUT / P2_CSV).exists()
    LOG.pop('stopped')   # as in the next session
    LOG['blocks'].clear()
for k, f in KEPT.items():   # read only: their code tree is older than this notebook's, so run_block would rerun them
    RESULTS[k] = json.loads(f.read_text())
    assert RESULTS[k]['label'] == LABEL, f'{f.name} is not the expected block'
    LOG.setdefault('blocks', {})[k] = {'status': 'kept from runs 4 and 5', 'file': f.name, 'sha256': phasec._sha256_file(f)}
RESULTS['pixel_limit'] = CAL
RESULTS[P2_NAME] = block(P2_NAME, p2_block, prov('p2', True))
R2 = RESULTS[P2_NAME]
if R2:
    sf = R2['size_filter']
    print(f"P2: scored {sf['kept']} / {sf['total']} | skipped (size) {len(sf['skipped'])}")
    for x in sf['skipped']:
        print(f"   skipped (size): {x['uid']}  {x['h']} x {x['w']} = {x['pixels']:,} pixels")
    iou = R2['p2']['all']['iou_edited']
    diff = abs(iou - RUN3_P2_IOU)
    STOP_RULE = {'run3_iou': RUN3_P2_IOU, 'iou': iou, 'abs_diff': diff, 'tolerance': STOP_TOLERANCE,
                 'within': diff <= STOP_TOLERANCE}
    print(f'P2 edited IoU (pooled) {iou} | run 3 {RUN3_P2_IOU} | |diff| {diff:.6g} (tolerance {STOP_TOLERANCE})')
    print('stop rule: within the tolerance' if STOP_RULE['within'] else
          'STOP: the rerun differs from run 3 by more than the tolerance. Send the result files to Claude; '
          'nothing is reported until it is looked at.')
else:   # incomplete: no verdict; the P2 values stay PENDING until the block finishes in a later session
    _p2log = OUT / P2_LOG
    _done = len(wholeimage.ImageLog(_p2log, {'provenance': prov('p2', True)}).records) if _p2log.is_file() else 0
    STOP_RULE = {'within': None, 'complete': False, 'scored': _done, 'total': len(SPLIT['p2']['keep']),
                 'status': LOG['blocks'].get(P2_NAME, {}).get('status'),
                 'reason': 'the P2 block did not finish: incomplete, its values stay PENDING; '
                           'run this notebook again in a new session to resume from the per-image log'}
    print(f"P2 block INCOMPLETE: {_done} / {STOP_RULE['total']} images scored and kept |",
          {a: b for a, b in LOG['blocks'].get(P2_NAME, {}).items() if a != 'traceback'})
RESULTS['stop_rule'] = STOP_RULE"""

C07 = r"""# Cell 7: P3 and P3b paired with our model (unified, seed 42): in this addendum session they stand from runs 4
# and 5 (t1c_trufor_paired.json is not rewritten); the dry run still runs this path on its stand-ins. The P2
# pairing is done by the report (notebook 20) from the counts CSV.
if DRY:
    # our model (unified, seed 42) on exactly the images TruFor scored, from our saved per-image files (CPU, no
    # rescoring), next to our full-set numbers; AUC is not paired (our histograms were not saved)
    def _csv(path):
        with open(path, newline='') as fh:
            return list(csv.DictReader(fh))

    def _trufor_records(t):   # TruFor's per-image records, from the log of the finished block
        return wholeimage.ImageLog(OUT / f't1c_{t}_trufor_images.jsonl', {'provenance': prov(t, True)}).records

    if DRY:   # stand-ins for our files, made from the fake TruFor's own records, so this path runs
        _r3, _r3b = _trufor_records('p3_brgen'), _trufor_records('p3b')
        with open(OURS['p3_rows'], 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=['uid', 'label_pred', 'tp', 'fp', 'fn', 'tn'])
            w.writeheader()
            w.writerows({'uid': r['uid'], 'label_pred': r['label_pred'], **{k: r['mask'][k] for k in ('tp', 'fp', 'fn', 'tn')}} for r in _r3)
        OURS['p3_block'].write_text(json.dumps({'p3': phasec.p3_summary(_r3)}, default=phasec._json_default))
        write_rows(OURS['p3b_rows'].name, _r3b)
        OURS['p3b_block'].write_text(json.dumps({'p3b': phasec.p3b_summary(_r3b)}, default=phasec._json_default))

    PAIR = {'label': LABEL, 'ours': 'unified model, seed 42 (Phase C)', 'auc': paired.AUC_LABEL,
            'files': {k: ({'file': f.name, 'sha256': phasec._sha256_file(f)} if f.is_file() else 'missing') for k, f in OURS.items()}}
    def _pending(why):
        return {'status': 'PENDING', 'reason': why}
    r3, r3b = RESULTS.get('t1c_trufor_p3'), RESULTS.get('t1c_trufor_p3b')
    if not r3:
        PAIR['p3'] = _pending('TruFor P3 not finished')
    elif not (OURS['p3_rows'].is_file() and OURS['p3_block'].is_file()):
        PAIR['p3'] = _pending('our P3 files missing')
    else:
        PAIR['p3'] = paired.p3(_trufor_records('p3_brgen'), _csv(OURS['p3_rows']), trufor_auc=r3['p3']['all'].get('auc_pixel'),
                               our_full=json.loads(OURS['p3_block'].read_text())['p3']['all'])
    if not r3b:
        PAIR['p3b'] = _pending('TruFor P3b not finished')
    elif not (OURS['p3b_rows'].is_file() and OURS['p3b_block'].is_file()):
        PAIR['p3b'] = _pending('our P3b files missing')
    else:
        PAIR['p3b'] = paired.p3b(_trufor_records('p3b'), _csv(OURS['p3b_rows']), SIZES['p3b'],
                                 our_full=json.loads(OURS['p3b_block'].read_text())['p3b'],
                                 trufor_auc=r3b['p3b']['tampered_pixels'].get('auc_pixel'))
    PAIRED.write_text(json.dumps(PAIR, indent=1, default=phasec._json_default))
    RESULTS['paired'] = {'file': PAIRED.name, 'sha256': phasec._sha256_file(PAIRED)}
    OURS_COL, OURS_FULL = '| ours', '| ours, full set'
    for t in ('p3', 'p3b'):
        x = PAIR[t]
        if x.get('status') == 'PENDING':
            print(t, 'paired: PENDING,', x['reason'])
            continue
        tru, ours = x['trufor'], x['ours']
        if t == 'p3':
            print(f"P3 on {x['subset_images']} images | edited IoU: TruFor", tru['all'].get('iou_edited'), OURS_COL,
                  ours.get('all', ours).get('iou_edited', ours.get('status')), OURS_FULL, x['ours_full_set'].get('iou_edited'))
        else:
            print(f"P3b on {x['subset_images']} images | acc: TruFor", tru['image']['acc'], OURS_COL, ours.get('image', {}).get('acc'),
                  '| tampered-pixel IoU: TruFor', tru['tampered_pixels'].get('iou_edited'), OURS_COL,
                  ours.get('tampered_pixels', {}).get('iou_edited', ours.get('tampered_pixels', {}).get('status')))
else:
    print('P3 / P3b paired: kept from runs 4 and 5 (t1c_trufor_paired.json, not rewritten)')"""

C08 = r"""# Cell 8: the result file, the compute record (balance), then release the runtime
COMPUTE = record()
if DRY:
    assert ATTEMPTS == dict.fromkeys(TARS, 2), ATTEMPTS   # one simulated mount drop each, then staged
    assert CAL['side'] == 140 and PIXEL_LIMIT == 17640, CAL   # the fake TruFor's 20,000-pixel budget, x 0.9
    for k in ('t1c_trufor_p3', 't1c_trufor_p3b'):
        assert LOG['blocks'][k]['status'] == 'kept from runs 4 and 5', LOG
        assert (OUT / f'block_{k}.json').is_file()
        assert RESULTS[k]['label'] == LABEL
    # the addendum's P2 block: done, the size filter skipped none, the counts CSV pools to the block exactly
    assert LOG['blocks'][P2_NAME]['status'] == 'done', LOG
    p2 = RESULTS[P2_NAME]
    assert p2['p2']['all']['images'] == 3 and abs(p2['p2']['all']['iou_edited'] - 1.0) < 1e-12, p2
    assert (p2['size_filter']['total'], p2['size_filter']['kept'], p2['size_filter']['skipped']) == (4, 4, []), p2
    assert (p2['coverage']['total'], p2['coverage']['scored'], p2['coverage']['skipped_oom']) == (4, 4, []), p2
    assert p2['stats']['images'] == 4 and p2['stats']['images_this_session'] == 3, p2   # 1 kept from the stop
    assert p2['csv'] == P2_CSV and p2['rows_pool_to_block'] is True, p2
    _rows = _csv(OUT / P2_CSV)
    assert set(rescore.COUNTS) <= set(_rows[0]) and all(str(int(r[k])) == r[k] for r in _rows for k in rescore.COUNTS), _rows
    assert pools_to(_rows, p2['p2']['all']), _rows   # read back from the CSV
    assert RESULTS['stop_rule']['within'] is True, RESULTS['stop_rule']
    assert not (OUT / 't1c_trufor.json').exists() and not (OUT / 'block_t1c_trufor_p2.json').exists()   # never written
    c3 = RESULTS['t1c_trufor_p3']['coverage']
    assert (c3['total'], c3['scored']) == (4, 2), c3
    assert [x['h'] for x in c3['skipped_size']] == [160] and [x['h'] for x in c3['skipped_oom']] == [97], c3
    assert RESULTS['t1c_trufor_p3']['p3']['all']['images'] == 2
    c3b = RESULTS['t1c_trufor_p3b']['coverage']
    assert (c3b['total'], c3b['scored'], len(c3b['skipped_size'])) == (4, 3, 1), c3b
    p3b = RESULTS['t1c_trufor_p3b']['p3b']
    assert p3b['images'] == 3 and abs(p3b['acc'] - 2 / 3) < 1e-9, p3b   # the fully synthetic image is called real
    assert p3b['confusion']['generated']['real'] == 1, p3b
    assert PAIR['p3']['ours']['all'] == PAIR['p3']['trufor']['all'], PAIR['p3']   # the stand-ins are TruFor itself
    assert PAIR['p3b']['ours']['recovery_check']['ok'], PAIR['p3b']
    assert PAIR['p3b']['ours']['tampered_pixels'] == PAIR['p3b']['trufor']['tampered_pixels'], PAIR['p3b']
    _again = {}
    assert phasec.run_block('t1c_trufor_p3', 0.0, lambda: {}, out_dir=OUT, log=_again, t0=T0, cu_cap=CAP, rate=RATE,
                            provenance=prov('p3_brgen', True))
    assert _again['blocks']['t1c_trufor_p3']['status'] == 'reused', _again
    torch.backends.cudnn.enabled = True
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
