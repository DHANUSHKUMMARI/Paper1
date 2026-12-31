"""Generator for ``notebooks/41_opensdid_scoring.ipynb``: Stage 3d, the OpenSDID confirmation's scoring
session on an L4 (Stage 2 plan, PR #230, and the 30 Dec 2026 night amendment): ours in bf16 (primary) and in
full fp32 (sensitivity), TruFor, the evidence bundles and DeepLab v3+ if it fits. Cap 7.0 CU by balance for
OpenSDID, stopping with 0.4 to spare. Change notebook 41 only here, then run
``python tools/notebooks/make_nb41.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# notebook 24b's cells: clone and install (C01); TruFor code, weights and staging (C04)
from make_nb24b import C01, C04  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/41_opensdid_scoring.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 41 · OpenSDID confirmation, scoring (Stage 3d), L4: ours in bf16 and in full fp32, TruFor, evidence bundles, DeepLab v3+

**Plan:** ANALYSIS_PLAN, the Stage 2 plan (PR #230) and the 30 Dec 2026 (night) amendment. Both were written before any OpenSDID image was scored. Nothing here is tuned, and every result is reported whichever way it goes.

**Cap:** **7.0 CU by balance** for OpenSDID (notebooks 40, 41 and 42 together; Dhanush raised it from 3.5 to 4.6 on 30 Dec and to 7.0 on 31 Dec to finish), stopping with **0.4 to spare**.
- **What counts:** notebook 40's 0.01 and this notebook's first session (2.73) count; notebook 43's 0.34 does not.
- **Restart (31 Dec):** the first session stopped at its cap during the bundles. Run the notebook again with the balance shown now: the gate and the view check run again; the scores already on Drive are kept and skipped; the remaining bundles are written; DeepLab v3+ runs if it fits. The first session's result and compute record are kept as `*.session1.json`, and nothing is overwritten.
- **Inside the notebook:** balance use is estimated cautiously as rate × 1.48.

**It refuses to start unless:**
- notebook 39's STOP is on record **and** notebook 43 says PASS;
- the committed frozen list equals notebook 40's, and the `opensdid` tar matches it image by image;
- the checkpoint is the main run's;
- **on the L4**, fixed bf16 views are bit-identical to views inherited under bf16 autocast. The CPU-to-L4 view difference is also recorded, for information only.

**Order:**
1. **ours in bf16** (network bf16, views bf16; this decides the primary outcome) on all 2,500 frozen images;
2. **TruFor** on the 1,500 partial fakes;
3. **ours in full fp32** (network fp32, views fp32, set explicitly) on all 2,500;
4. the **evidence bundles** (bf16) of all 2,500, for notebook 42's reports;
5. **DeepLab v3+** (our R2 checkpoint) on the partial fakes, **only if it fits**.

**Saving:**
- Every system writes its per-image records to Drive while it runs, and a restart resumes on the same frozen list.
- A DeepLab error affects nothing else.
- The compute record is always written, and the runtime always released.

**At the end, for bf16 and for fp32:**
- pooled MCC, ours − TruFor, with a paired 95% CI clustered by photo id ("confirmed" only if the lower bound is above 0);
- per-image MCC;
- verdict accuracy by class.

The reports (notebook 42) are not re-run in fp32.

**Results** (send to Claude):
- `Paper 1/runs/opensdid/opensdid_scoring_seed42.json` and the `.jsonl` files beside it;
- `compute_opensdid_scoring.json`;
- the balance, read after you **disconnect the runtime**."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first), then TruFor's and DeepLab's dependencies
import datetime, json, logging, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
logging.basicConfig(level=logging.INFO, force=True)
if not DRY:   # TruFor's config library (as notebook 24b) and DeepLab's library (as notebook 30)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'yacs==0.1.8', 'timm',
                    'segmentation-models-pytorch==0.5.0'], check=True)
import numpy as np, torch
from eviground.baselines import budget, deeplab as dl, fake, trufor, upstream, wholeimage
from eviground.config import load_config
from eviground.data import opensdid, pack, testcache
from eviground.env import get_paths, session_info
from eviground.eval import cp8, phasec, precision, runner, stage3d
from eviground.explain import evidence
from eviground.utils import session
sys.path.insert(0, REPO)
from reporting import opensdid_outcomes

SEED = 42
STEP = 'Stage 3d: OpenSDID scoring, bf16 (primary) and full fp32 (sensitivity) (plan of 30 Dec 2026)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
D_BALANCE_START = 33.59        # the balance before notebook 40 ran (Dhanush, 30 Dec 2026)
EXCLUDED_CU = 0.34             # notebook 43's use, which does not count against OpenSDID (Dhanush, 30 Dec 2026)
D_CAP = 7.0                    # OpenSDID, by balance (Dhanush: 3.5, raised to 4.6 on 30 Dec 2026, to 7.0 on 31 Dec to finish)
SPARE_CU = 0.4                 # every notebook stops with 0.4 CU to spare
BALANCE_FACTOR = 1.48          # cautious balance CU per rate CU (notebook 39)
RATE = session.CU_RATES['L4']
EST_CU = 1.8                   # by balance (rate x 1.48; about 1.2 by rate) for the restart of 31 Dec: setup 0.55, the rest of the bundles up to 1.1, DeepLab 0.15
                               # (the first session, 30 Dec: 3.5 estimated, 2.73 by balance)
DL_EST_CU = 0.3                # DeepLab starts only if this much (by balance) is left before the stop
CHUNK = 64                     # images per write to Drive
VIEW_CHECK_IMAGES = 4
PRECISION_SHA = '054aa2e05efb432e73c575cba2c1fb68f1285f87fdba4fb4152a8af5a3c05514'   # notebook 39 (STOP)
CAUSE_SHA = '353954a7379a177c86ad243d58e2fc75cd13a9598fd08e402cd8f459308bbc4a'       # notebook 43 (PASS)
BASELINES = ['trufor']
STAGE_TRIES = 3
CALIBRATION = {'lo': 32, 'hi': 512, 'step': 4}   # dry run only: the real run reuses run 4's pixel limit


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
    _dry = Path(tempfile.gettempdir()) / 'eviground_opensdid_scoring_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 33.24
    EST_CU, DL_EST_CU = 0.0, 0.0
paths.ensure()
CONFIG = 'debug' if DRY else 'base'
HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')
OVERRIDES = [f'model.semantic.cache_dir={HF_CACHE}', f'compute.cu_per_hour={RATE}']
cfg = load_config(CONFIG, OVERRIDES)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if not DRY:
    assert torch.cuda.is_available(), 'needs a GPU runtime (L4)'
AMP = lambda: runner.autocast(DEVICE)  # noqa: E731
CK = paths.runs / 'checkpoints'
CP1_MANIFEST = CK / 'cp1' / 'manifest_cp1.csv.gz'
RUN = paths.runs / f'eviground_ctx_unified_seed{SEED}'
BEST = RUN / 'best.pt'
CKPT_SHA = '48df4d47ee07d6c32826824037eda040cacd311b69beb2ff5702c8065a202498'
DL_FINAL = paths.runs / 'r2_deeplab_seed42' / 'final.pt'
CACHE = paths.runs / 'cache' / 'tests'
BASELINE_DIR = paths.runs / 'baselines'
LIMIT_FILE = paths.runs / 'phase_c' / 'trufor_pixel_limit.json'
PRECISION_FILE = CK / f'precision_check_seed{SEED}.json'
CAUSE_FILE = CK / f'precision_cause_seed{SEED}.json'
OUT = paths.runs / 'opensdid'
FROZEN_DRIVE = OUT / 'opensdid_frozen_list.json'
FROZEN_REPO = Path(REPO) / 'docs' / 'frozen' / 'opensdid_frozen_list.json'
BUNDLES = paths.runs / 'explain' / f'opensdid_unified_ctx_seed{SEED}'
RESULT = OUT / f'opensdid_scoring_seed{SEED}.json'
COMPUTE_NAME = 'compute_opensdid_scoring.json'
LOGS = {'ours_bf16': OUT / f'opensdid_ours_bf16_seed{SEED}.jsonl', 'trufor': OUT / 'opensdid_trufor.jsonl',
        'ours_fp32': OUT / f'opensdid_ours_fp32_seed{SEED}.jsonl', 'deeplab': OUT / 'opensdid_deeplab.jsonl'}
PREC = {'ours_bf16': {'network': 'bf16', 'views': 'bf16'}, 'ours_fp32': {'network': 'fp32', 'views': 'fp32'},
        'trufor': {'network': 'as Tranche 1', 'views': None}, 'deeplab': {'network': 'bf16 autocast (as R2)', 'views': None}}
LOCAL = paths.local_data / 'opensdid_scoring'
UPSTREAM_DIR = (LOCAL / 'upstream') if DRY else Path('/content/upstream')
TARS = ['opensdid']
for d in (OUT, LOCAL, BUNDLES):
    d.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| device', DEVICE)"""

C03 = r"""# Cell 3: in the dry run, a fake world (tiny unified model, tiny DeepLab, an opensdid tar with its frozen list,
# notebook 39's STOP and notebook 43's PASS); then the cap and the pre-flight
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
    Trainer(load_config(CONFIG, OVERRIDES + ['train.epochs=1']), paths.shards, RUN, seed=SEED, profile='unified',
            resume=None, log=None).fit()
    CKPT_SHA = testcache.sha256_file(BEST)
    DL_FINAL.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'key': {'dry': True}, 'iteration': 0, 'history': [], 'model': dl.build(pretrained=False).state_dict()},
               DL_FINAL)
    rng = np.random.default_rng(0)
    SRC = LOCAL / 'dry_src'
    SRC.mkdir(parents=True, exist_ok=True)
    def _img(edited, h=96, w=128):   # the fake TruFor marks bright pixels
        a = rng.integers(0, 56, (h, w, 3), dtype=np.uint8)
        if edited:
            a[h // 4:h // 2, w // 4:w // 2] = 230
        return a
    def _mask(h=96, w=128):
        m = np.zeros((h, w), np.uint8); m[h // 4:h // 2, w // 4:w // 2] = 255; return m
    _items, _rows = [], []
    for k, (cell, gen) in enumerate([(c, g) for g in ('sd15', 'flux') for c in opensdid.QUOTAS]):
        key = f"{cell.split('/')[0]}/{gen}/{cell.split('/')[1]}/{k:03d}.png"
        ip = SRC / f'{k}.png'; Image.fromarray(_img(cell == opensdid.PARTIAL_FAKE)).save(ip)
        row = {'uid': key, 'path': str(ip)}
        it = {'key': key, 'generator': gen, 'cell': cell, 'cluster': f'{k:03d}', 'image_sha256': testcache.sha256_file(ip)}
        if cell == opensdid.PARTIAL_FAKE:
            mp = SRC / f'{k}_mask.png'; Image.fromarray(_mask(), 'L').save(mp)
            row['mask_path'] = str(mp); it['mask_sha256'] = testcache.sha256_file(mp)
        _rows.append(row); _items.append(it)
    _build = LOCAL / 'dry_build'
    _tar = testcache.publish(testcache.build(_rows, 'opensdid', _build), _build, CACHE, seed=SEED)
    _frozen = {'items': _items, 'list_sha256': opensdid.list_sha256(_items),
               'tar': {'name': 'opensdid', 'tar_sha256': _tar['tar_sha256']}}
    FROZEN_DRIVE.write_text(json.dumps(_frozen)); FROZEN_REPO = LOCAL / 'repo_frozen_list.json'
    FROZEN_REPO.write_text(json.dumps(_frozen))
    PRECISION_FILE.parent.mkdir(parents=True, exist_ok=True)
    PRECISION_FILE.write_text(json.dumps({'verdict': {'stop': True, 'crossed': ['detection/p1']}}))
    CAUSE_FILE.write_text(json.dumps({'stopped': None, 'cause_test': {'pass': True}}))
    PRECISION_SHA, CAUSE_SHA = testcache.sha256_file(PRECISION_FILE), testcache.sha256_file(CAUSE_FILE)
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'runs on an L4 (bf16, as Phase C); the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type CU_BALANCE_START (cell 2)'
SPENT = round(D_BALANCE_START - CU_BALANCE_START - EXCLUDED_CU, 2)   # OpenSDID's use so far, by balance
STOP_AT = round(D_CAP - SPENT - SPARE_CU, 2)                            # this session stops here, by balance
assert EST_CU <= STOP_AT, f'the estimate {EST_CU} CU does not fit: {STOP_AT} CU left before the stop (tell Claude)'
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600


def used_by_balance():
    return (time.time() - T0) / 3600 * RATE * BALANCE_FACTOR


def left_by_balance():
    return (DEADLINE - time.time()) / 3600 * RATE * BALANCE_FACTOR


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'stop: about {used_by_balance():.2f} CU used by balance, the stop is {STOP_AT} '
                           f'(cap {D_CAP}, {SPENT} spent, {SPARE_CU} spare); what is done is saved and resumes')


PREFLIGHT = session.preflight(
    {'notebook': '41 OpenSDID scoring', 'result file': RESULT, 'OpenSDID spent (CU, by balance)': SPENT,
     'this session stops at (CU, by balance)': STOP_AT},
    paths={'unified checkpoint': BEST, 'notebook 39 result': PRECISION_FILE, 'notebook 43 result': CAUSE_FILE,
           'frozen list (committed)': FROZEN_REPO, 'DeepLab R2': DL_FINAL},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)"""

C05 = r"""# Cell 5: the input gate (nothing is scored unless every check passes)
assert testcache.sha256_file(PRECISION_FILE) == PRECISION_SHA, 'notebook 39\'s result is not the recorded one: stop'
assert json.loads(PRECISION_FILE.read_text())['verdict']['stop'] is True, 'notebook 39\'s STOP is not on record: stop'
assert testcache.sha256_file(CAUSE_FILE) == CAUSE_SHA, 'notebook 43\'s result is not the recorded one: stop'
_cause = json.loads(CAUSE_FILE.read_text())
assert _cause['stopped'] is None and _cause['cause_test']['pass'] is True, 'notebook 43 does not say PASS: stop'
FROZEN = json.loads(FROZEN_REPO.read_text())
assert json.loads(FROZEN_DRIVE.read_text())['list_sha256'] == FROZEN['list_sha256'], \
    'the frozen list on Drive differs from the committed one: stop'
assert TAR_SHA['opensdid'] == FROZEN['tar']['tar_sha256'], 'the opensdid tar is not the one notebook 40 wrote: stop'
ROWS_OSD = stage3d.check_staged(ROWS['opensdid'], FROZEN)   # every image and mask against the list
assert testcache.sha256_file(BEST) == CKPT_SHA, 'the unified checkpoint is not the main run\'s: stop'
DL_SHA = testcache.sha256_file(DL_FINAL)
PARTIAL = [r for r in ROWS_OSD if r['cell'] == opensdid.PARTIAL_FAKE]
META = {r['uid']: r for r in ROWS_OSD}
INPUTS = {'frozen_list_sha256': FROZEN['list_sha256'], 'opensdid_tar_sha256': TAR_SHA['opensdid'],
          'unified_sha256': CKPT_SHA, 'deeplab_sha256': DL_SHA, 'trufor': UP['trufor'],
          'precision_check_sha256': PRECISION_SHA, 'precision_cause_sha256': CAUSE_SHA, 'images': len(ROWS_OSD)}
NOT_RUN, HALTED = 'not run: ', 'stopped: '   # status prefixes


def keep_previous():
    # a restart keeps every earlier session's result and compute record under a numbered name; nothing is overwritten
    kept = []
    for p in (RESULT, OUT / COMPUTE_NAME):
        if p.is_file():
            k = 1
            while (q := p.with_name(f'{p.stem}.session{k}{p.suffix}')).exists():
                k += 1
            shutil.copy2(p, q)
            kept.append({'file': q.name, 'sha256': testcache.sha256_file(q)})
    return kept


_before = json.loads(RESULT.read_text()) if RESULT.is_file() else {}
PREVIOUS = keep_previous()
STATUS, STOPPED, CHECK_VIEWS = dict.fromkeys(LOGS, 'not started'), None, None
SECONDS = dict(_before.get('seconds') or {})   # seconds per step, added up over the sessions
STATUS['bundles'] = 'not started'
HEADER = lambda name: {'frozen_list_sha256': FROZEN['list_sha256'], 'system': name, **PREC[name]}  # noqa: E731


def counts_of(rec):
    c = rec.get('counts') or rec.get('mask') or {}
    return {k: int(c[k]) for k in ('tp', 'fp', 'fn', 'tn')} if c else None


def tidy(rec, name):
    # one record as written to Drive: the class scores, the counts at 0.5, the frozen-list fields, both precisions
    out = {k: v for k, v in rec.items() if k not in ('mask', 'counts')}
    out.update(counts=counts_of(rec), cell=META[rec['uid']]['cell'], cluster=META[rec['uid']]['cluster'],
               label=META[rec['uid']]['label'], generator=META[rec['uid']]['generator'], precision=PREC[name])
    return out


def save():
    RESULT.write_text(json.dumps({
        'step': STEP, 'dry_run': DRY, 'seed': SEED, 'hardware': {'gpu': GPU or 'cpu'}, 'inputs': INPUTS,
        'precisions': PREC, 'view_check': CHECK_VIEWS, 'status': STATUS, 'stopped': STOPPED, 'seconds': SECONDS,
        'previous_sessions': PREVIOUS,
        'files': {k: {'file': p.name, 'sha256': testcache.sha256_file(p)} for k, p in LOGS.items() if p.is_file()},
        'bundles': str(BUNDLES), 'outcomes': OUTCOMES, 'reports_in_fp32': 'not run (notebook 42 reports are bf16 only)',
        'budget': {'d_cap_cu': D_CAP, 'spent_before_cu': SPENT, 'stop_at_cu': STOP_AT, 'spare_cu': SPARE_CU,
                   'balance_factor': BALANCE_FACTOR, 'used_by_balance_estimate': round(used_by_balance(), 3)},
        'session': info, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')},
        indent=1, default=str))


OUTCOMES = None
save()
print(f"inputs verified: {len(ROWS_OSD)} images ({len(PARTIAL)} partial fakes) | list {FROZEN['list_sha256'][:12]} | "
      f"OpenSDID spent {SPENT} CU, this session stops at {STOP_AT}")"""

C06 = r"""# Cell 6: ours in bf16 (network bf16, views bf16): first the view check on the L4, then all frozen images, written
# to Drive as they are scored
def score_ours(name, amp, views):
    log = stage3d.ResumableLog(LOGS[name], HEADER(name))
    todo = [r for r in ROWS_OSD if r['uid'] not in log.done]
    runner.set_amp_dtype(amp); MODEL.views.eval_precision = views
    t = time.time()
    for i in range(0, len(todo), CHUNK):
        check_cap()
        recs = precision.score(PRED, [stage3d.opensdid_item(r) for r in todo[i:i + CHUNK]], DEVICE)
        log.add(tidy(r, name) for r in recs)
    SECONDS[name] = round(SECONDS.get(name, 0) + time.time() - t, 1)
    return log


MODEL = runner.load_trained(cfg.model, BEST, DEVICE)
PRED = runner.joint_predictor(MODEL, None, DEVICE)
_imgs = [torch.from_numpy(stage3d.opensdid_item(r).image).permute(2, 0, 1).float() / 255.0
         for r in ROWS_OSD[:VIEW_CHECK_IMAGES]]
CHECK_VIEWS = stage3d.view_check(MODEL.views, _imgs, DEVICE)
print('view check:', CHECK_VIEWS)
if not CHECK_VIEWS['identical']:
    STOPPED = 'view check failed: fixed bf16 views differ from inherited bf16 views on this GPU'
    STATUS['ours_bf16'] = NOT_RUN + STOPPED
else:
    try:
        OURS = score_ours('ours_bf16', 'bf16', 'bf16').records
        STATUS['ours_bf16'] = 'done'
    except RuntimeError as e:
        STOPPED = f'ours bf16: {e}'
        STATUS['ours_bf16'] = HALTED + str(e)
save()
print('ours bf16:', STATUS['ours_bf16'])"""

C07 = r"""# Cell 7: TruFor on the partial fakes (whole image, as Tranche 1), written to Drive as it goes
if STOPPED:
    STATUS['trufor'] = NOT_RUN + STOPPED
else:
    try:
        TF = trufor.build(ROOTS['trufor'], WEIGHTS['trufor'], DEVICE)
        TF_PRED = trufor.predictor(TF, DEVICE)
        CAL = json.loads(LIMIT_FILE.read_text()) if LIMIT_FILE.is_file() else \
            budget.calibrate(trufor.blank_fits(TF, DEVICE), **CALIBRATION)
        over = [r['uid'] for r in PARTIAL if np.prod(budget.header_size(r['path'])) > CAL['pixel_limit']]
        if over:
            raise RuntimeError(f'{len(over)} OpenSDID images above TruFor\'s pixel limit (none expected), e.g. {over[0]}')
        log = stage3d.ResumableLog(LOGS['trufor'], HEADER('trufor'))
        todo = [r for r in PARTIAL if r['uid'] not in log.done]
        t = time.time()
        for i in range(0, len(todo), CHUNK):
            check_cap()
            recs, _ = wholeimage.score(TF_PRED, [stage3d.opensdid_item(r) for r in todo[i:i + CHUNK]], 'trufor')
            log.add(tidy(r, 'trufor') for r in recs)
        SECONDS['trufor'] = round(SECONDS.get('trufor', 0) + time.time() - t, 1)
        TRUFOR = log.records
        STATUS['trufor'] = 'done'
        del TF, TF_PRED
    except RuntimeError as e:
        STOPPED = f'TruFor: {e}'
        STATUS['trufor'] = HALTED + str(e)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
save()
print('TruFor:', STATUS['trufor'])"""

C08 = r"""# Cell 8: ours in full fp32 (network fp32 AND views fp32, set explicitly), written to Drive as it goes
if STOPPED:
    STATUS['ours_fp32'] = NOT_RUN + STOPPED
else:
    try:
        OURS32 = score_ours('ours_fp32', 'fp32', 'fp32').records
        STATUS['ours_fp32'] = 'done'
    except RuntimeError as e:
        STOPPED = f'ours fp32: {e}'
        STATUS['ours_fp32'] = HALTED + str(e)
    finally:
        runner.set_amp_dtype('bf16'); MODEL.views.eval_precision = None
save()
print('ours fp32:', STATUS['ours_fp32'])"""

C09 = r"""# Cell 9: the evidence bundles (bf16, as the main record) of every frozen image, for notebook 42; a restart skips
# the bundles already written
if STOPPED:
    STATUS['bundles'] = NOT_RUN + STOPPED
else:
    try:
        runner.set_amp_dtype('bf16'); MODEL.views.eval_precision = 'bf16'
        t, n = time.time(), 0
        for r in ROWS_OSD:
            if (BUNDLES / f"{evidence._stem(r['uid'])}.json").is_file():   # the bundle's own file name
                continue
            check_cap()
            cp8.score_item(MODEL, stage3d.opensdid_item(r), DEVICE, AMP, BUNDLES)
            n += 1
        SECONDS['bundles'] = round(SECONDS.get('bundles', 0) + time.time() - t, 1)
        STATUS['bundles'] = f'done ({n} written in this session)'
    except RuntimeError as e:
        STOPPED = f'bundles: {e}'
        STATUS['bundles'] = HALTED + str(e)
    finally:
        MODEL.views.eval_precision = None
del MODEL, PRED
if torch.cuda.is_available():
    torch.cuda.empty_cache()
save()
print('bundles:', STATUS['bundles'])"""

C10 = r"""# Cell 10: DeepLab v3+ (our R2 checkpoint) on the partial fakes, only if it fits; any error is recorded and affects
# nothing else
if STOPPED:
    STATUS['deeplab'] = NOT_RUN + STOPPED
elif not DRY and left_by_balance() < DL_EST_CU:
    STATUS['deeplab'] = NOT_RUN + f'{left_by_balance():.2f} CU left before the stop, {DL_EST_CU} needed'
else:
    try:
        DLM = dl.build(pretrained=False).to(DEVICE)
        DLM.load_state_dict(torch.load(DL_FINAL, map_location='cpu', weights_only=True)['model'])
        DLM.eval()
        DL_PRED = dl.predictor(DLM, DEVICE)
        log = stage3d.ResumableLog(LOGS['deeplab'], HEADER('deeplab'))
        todo = [r for r in PARTIAL if r['uid'] not in log.done]
        t = time.time()
        for i in range(0, len(todo), CHUNK):
            check_cap()
            recs, _ = wholeimage.score(DL_PRED, [stage3d.opensdid_item(r) for r in todo[i:i + CHUNK]], 'deeplab')
            log.add(tidy(r, 'deeplab') for r in recs)
        SECONDS['deeplab'] = round(SECONDS.get('deeplab', 0) + time.time() - t, 1)
        STATUS['deeplab'] = 'done' if len(log.done) == len(PARTIAL) else f'partial: {len(log.done)} of {len(PARTIAL)}'
    except Exception as e:   # recorded, never raised: it does not affect the other systems or the release
        STATUS['deeplab'] = f'failed: {type(e).__name__}: {e}'
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
save()
print('DeepLab v3+:', STATUS['deeplab'])"""

C11 = r"""# Cell 11: the outcomes (bf16 decides the primary outcome; fp32 is a sensitivity pass), the result file, the compute
# record and the release (always reached)
def outcomes(ours_name):
    ours = stage3d.ResumableLog(LOGS[ours_name], HEADER(ours_name)).records
    out = {'precision': PREC[ours_name], 'verdict_accuracy': opensdid_outcomes.verdict_accuracy(ours)}
    if STATUS['trufor'] == 'done':
        out['vs_trufor'] = opensdid_outcomes.primary(ours, stage3d.ResumableLog(LOGS['trufor'], HEADER('trufor')).records)
    if ours_name == 'ours_bf16' and STATUS['deeplab'] == 'done':
        out['vs_deeplab'] = opensdid_outcomes.primary(ours, stage3d.ResumableLog(LOGS['deeplab'], HEADER('deeplab')).records)
    return out


try:
    OUTCOMES = {n: outcomes(n) for n in ('ours_bf16', 'ours_fp32') if STATUS[n] == 'done'}
    for n, o in OUTCOMES.items():
        if 'vs_trufor' in o:
            pm = o['vs_trufor']['pooled_mcc']
            print(f"{n}: pooled MCC ours {pm['ours']:.4f} TruFor {pm['other']:.4f} | difference "
                  f"{pm['difference']['estimate']:+.4f} [{pm['difference']['lo']:+.4f}, {pm['difference']['hi']:+.4f}] | "
                  f"confirmed {pm['confirmed']}")
except Exception as e:   # the outcomes can be recomputed on CPU from the saved records
    OUTCOMES = {'error': f'{type(e).__name__}: {e}'}
save()
print('saved', RESULT, '| status', STATUS, '| stopped', STOPPED)
COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'd_cap_cu': D_CAP,
                                'd_balance_start': D_BALANCE_START, 'excluded_cu': EXCLUDED_CU, 'spent_before_cu': SPENT,
                                'stop_at_cu': STOP_AT, 'balance_factor': BALANCE_FACTOR, 'stopped': STOPPED,
                                'status': STATUS})
if not DRY:
    from google.colab import drive as _drive
    _drive.flush_and_unmount()
RELEASED = session.release(DRY)
if DRY:
    _s = json.loads(RESULT.read_text())
    assert _s['stopped'] is None and CHECK_VIEWS['identical'], (_s['stopped'], CHECK_VIEWS)
    assert all(v == 'done' or v.startswith('done') for v in STATUS.values()), STATUS
    for name, want in (('ours_bf16', {'network': 'bf16', 'views': 'bf16'}), ('ours_fp32', {'network': 'fp32', 'views': 'fp32'})):
        recs = stage3d.ResumableLog(LOGS[name], HEADER(name)).records
        assert len(recs) == len(ROWS_OSD) and all(r['precision'] == want and r['tile_probs'] for r in recs), name
        assert _s['precisions'][name] == want
    assert sum(r['counts'] is not None for r in stage3d.ResumableLog(LOGS['ours_bf16'], HEADER('ours_bf16')).records) == len(PARTIAL)
    assert len(stage3d.ResumableLog(LOGS['trufor'], HEADER('trufor')).records) == len(PARTIAL)
    assert set(_s['outcomes']) == {'ours_bf16', 'ours_fp32'} and 'vs_trufor' in _s['outcomes']['ours_fp32']
    assert len([q for q in BUNDLES.glob('*.json') if not q.name.endswith('.regions.json')]) == len(ROWS_OSD)
    _again = stage3d.ResumableLog(LOGS['ours_bf16'], HEADER('ours_bf16'))   # a restart resumes: nothing left to do
    assert _again.done == {r['uid'] for r in ROWS_OSD}
    assert all((BUNDLES / f"{evidence._stem(r['uid'])}.json").is_file() for r in ROWS_OSD)   # a restart skips them
    _first = RESULT.read_bytes()   # a restart keeps this session's result and compute record under numbered names
    _kept = keep_previous()
    assert [k['file'] for k in _kept] == [f'{RESULT.stem}.session1.json', 'compute_opensdid_scoring.session1.json'], _kept
    assert (OUT / _kept[0]['file']).read_bytes() == _first and RESULT.read_bytes() == _first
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
    code("c11", C11),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=META))
