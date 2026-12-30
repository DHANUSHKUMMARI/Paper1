"""Generator for ``notebooks/41_opensdid_scoring.ipynb``: Stage 3d, the OpenSDID confirmation's scoring
session on an L4 (plan of 30 Dec 2026, PR #230, with A1-A6), together with Stage 3a (TruFor on the 5 BR-Gen
images it skipped for size, downscaled and labelled). Approved by Dhanush on 30 Dec 2026 (batch 1): d cap
3.5 CU (with notebook 40's freeze), a cap 0.6 CU. The language-model reports are a later notebook. Change
notebook 41 only here, then run ``python tools/notebooks/make_nb41.py``.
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

C00 = r"""# 41 · OpenSDID confirmation, scoring (Stage 3d) and TruFor on the 5 skipped BR-Gen images (Stage 3a), L4

**Approved by Dhanush, 30 Dec 2026 (batch 1):**
- **3d:** **cap 3.5 CU** by balance, counted from `D_BALANCE_START`, the balance before notebook 40 ran.
- **3a:** **cap 0.6 CU**, run in this session.

**It refuses to start unless:**
- the precision check (notebook 39) exists and did not say STOP;
- the frozen list committed in the repository equals the one notebook 40 wrote;
- the `opensdid` tar on Drive matches that list, image by image.

**The plan** (ANALYSIS_PLAN, Stage 2, PR #230) fixes every rule, threshold, template and the prompt. Nothing here is tuned. Every result is reported whichever way it goes.

**What it scores:**
1. **EviGround** (unified seed 42, L4 bf16, as Phase C), on all 2,500 frozen images:
   - verdict and probabilities;
   - pixel counts on the partial fakes, with the mask binarized at > 127;
   - **per-tile class scores** (A6; max over tiles stays the rule);
   - the evidence bundles of all 2,500 images, for the reports (HR-GT on the partial fakes; verdict accuracy on all 2,500, as the plan reports it).
2. **TruFor** (released weights, whole image, as Tranche 1) on the 1,500 partial fakes.
3. **3a:** TruFor on the 5 BR-Gen images it skipped for size (one ImageNet photo, five editors). Each is **downscaled** to fit TruFor's measured pixel limit, and its map resized back. These results are labelled "downscaled" and kept apart from the 5,995.
4. **DeepLab v3+** (our R2 checkpoint) on the 1,500 partial fakes, **only if it fits the cap**. Otherwise it is left out and the result says so.

**Results** (send to Claude):
- `Paper 1/runs/opensdid/opensdid_scoring_seed42.json`;
- the per-image files next to it;
- `compute_opensdid_scoring.json`;
- the balance after the run.

The language-model reports and the analysis come next."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START and D_BALANCE_START first), then TruFor's and DeepLab's dependencies
import csv, datetime, json, logging, os, shutil, subprocess, sys, tempfile, time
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
from eviground.utils import session

SEED = 42
STEP = 'Stage 3d: OpenSDID confirmation, scoring (plan of 30 Dec 2026, PR #230); Stage 3a: TruFor on 5 BR-Gen images'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
D_BALANCE_START = None         # REQUIRED: the balance before notebook 40 (the freeze) ran; 3d's cap counts from it
D_CAP = 3.5                    # Dhanush, 30 Dec 2026 (batch 1)
A_CAP = 0.6                    # Dhanush, 30 Dec 2026 (batch 1), run in this session
RESERVE_CU = 0.1
RATE = session.CU_RATES['L4']
EST_CU = 1.05                  # estimate by rate: setup and staging 0.35, ours and bundles 0.35, TruFor 0.15, DeepLab 0.2
DL_EST_CU = 0.3                # DeepLab starts only if this much is left before the deadline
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
    CU_BALANCE_START = D_BALANCE_START = 34.0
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
OUT = paths.runs / 'opensdid'
FROZEN_DRIVE = OUT / 'opensdid_frozen_list.json'
FROZEN_REPO = Path(REPO) / 'docs' / 'frozen' / 'opensdid_frozen_list.json'
BUNDLES = paths.runs / 'explain' / f'opensdid_unified_ctx_seed{SEED}'
RESULT = OUT / f'opensdid_scoring_seed{SEED}.json'
COMPUTE_NAME = 'compute_opensdid_scoring.json'
LOCAL = paths.local_data / 'opensdid_scoring'
UPSTREAM_DIR = (LOCAL / 'upstream') if DRY else Path('/content/upstream')
TARS = ['opensdid', 'p3_brgen']
BRGEN_SKIPPED = [f'BR-Gen/Forged/{m}/Stuff/ImageNet/n03666591_1674_stuff.png'
                 for m in ('BrushNet', 'LaMa', 'MAT', 'PowerPaint', 'SDXL')]
for d in (OUT, LOCAL, BUNDLES):
    d.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| device', DEVICE)"""

C03 = r"""# Cell 3: in the dry run, a fake world (tiny unified model, tiny DeepLab, an opensdid tar with its frozen list,
# a P3 tar with the five skipped photos, a precision-check result); then the caps and the pre-flight
if DRY:
    import io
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
    _p3 = []
    for i, u in enumerate(BRGEN_SKIPPED):   # 200 x 150 = 30,000 pixels: above the fake TruFor's limit
        ip = SRC / f'brgen{i}.png'; Image.fromarray(_img(True, 150, 200)).save(ip)
        mp = SRC / f'brgen{i}_mask.png'; Image.fromarray(_mask(150, 200), 'L').save(mp)
        _p3.append({'uid': u, 'source': 'brgen', 'label': 'edited', 'path': str(ip), 'mask_path': str(mp)})
    testcache.publish(testcache.build(_p3, 'p3_brgen', _build), _build, CACHE, seed=SEED)
    PRECISION_FILE.parent.mkdir(parents=True, exist_ok=True)
    PRECISION_FILE.write_text(json.dumps({'verdict': {'stop': False, 'crossed': []}}))
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'runs on an L4 (bf16, as Phase C); the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)) and isinstance(D_BALANCE_START, (int, float)), \
        'type CU_BALANCE_START and D_BALANCE_START (cell 2)'
    assert not RESULT.exists(), f'{RESULT.name} exists: the scoring runs once (tell Claude)'
CAP = phasec.session_cap(D_CAP, D_BALANCE_START, CU_BALANCE_START)
assert EST_CU <= CAP, f'the estimate {EST_CU} CU is above what is left of the cap ({CAP} CU): stop and ask'
DEADLINE = T0 + (CAP - RESERVE_CU) / RATE * 3600


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'cap: {CAP} CU (minus the reserve) reached: stop (tell Claude)')


PREFLIGHT = session.preflight(
    {'notebook': '41 OpenSDID scoring (3d) + TruFor on 5 BR-Gen images (3a)', 'result file': RESULT,
     'cap this session (CU)': CAP},
    paths={'unified checkpoint': BEST, 'precision check (notebook 39)': PRECISION_FILE,
           'frozen list (notebook 40)': FROZEN_DRIVE, 'frozen list (committed)': FROZEN_REPO, 'DeepLab R2': DL_FINAL},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)"""

C05 = r"""# Cell 5: the input gate (nothing is scored unless every check passes)
PREC = json.loads(PRECISION_FILE.read_text())
assert not PREC['verdict']['stop'], f"the precision check said STOP ({PREC['verdict']}): nothing runs; tell Claude"
FROZEN = json.loads(FROZEN_REPO.read_text())
assert json.loads(FROZEN_DRIVE.read_text())['list_sha256'] == FROZEN['list_sha256'], \
    'the frozen list on Drive differs from the committed one: stop'
assert TAR_SHA['opensdid'] == FROZEN['tar']['tar_sha256'], 'the opensdid tar is not the one notebook 40 wrote: stop'
ROWS_OSD = stage3d.check_staged(ROWS['opensdid'], FROZEN)   # every image and mask against the list
assert testcache.sha256_file(BEST) == CKPT_SHA, 'the unified checkpoint is not the main run\'s: stop'
DL_SHA = testcache.sha256_file(DL_FINAL)
BR5 = [r for r in ROWS['p3_brgen'] if r['uid'] in BRGEN_SKIPPED]
assert len(BR5) == 5, [r['uid'] for r in BR5]
INPUTS = {'frozen_list_sha256': FROZEN['list_sha256'], 'opensdid_tar_sha256': TAR_SHA['opensdid'],
          'p3_brgen_tar_sha256': TAR_SHA['p3_brgen'], 'unified_sha256': CKPT_SHA, 'deeplab_sha256': DL_SHA,
          'trufor': UP['trufor'], 'precision_check': PREC['verdict'], 'images': len(ROWS_OSD)}
PARTIAL = [r for r in ROWS_OSD if r['cell'] == opensdid.PARTIAL_FAKE]
print(f"inputs verified: {len(ROWS_OSD)} images ({len(PARTIAL)} partial fakes) | list {FROZEN['list_sha256'][:12]}")
check_cap()"""

C06 = r"""# Cell 6: EviGround on all frozen images (verdict, pixel counts, per-tile scores), then the evidence bundles of
# every frozen image, for the reports
model = runner.load_trained(cfg.model, BEST, DEVICE)
PRED = runner.joint_predictor(model, None, DEVICE)
runner.set_amp_dtype('bf16')
OURS, t = [], time.time()
for i in range(0, len(ROWS_OSD), 64):
    check_cap()
    OURS += precision.score(PRED, [stage3d.opensdid_item(r) for r in ROWS_OSD[i:i + 64]], DEVICE)
META = {r['uid']: r for r in ROWS_OSD}
for rec in OURS:
    rec.update(cell=META[rec['uid']]['cell'], cluster=META[rec['uid']]['cluster'])
SECONDS = {'ours': round(time.time() - t, 1)}
t = time.time()
for r in ROWS_OSD:   # all frozen images: the reports' verdict accuracy covers all 2,500
    check_cap()
    cp8.score_item(model, stage3d.opensdid_item(r), DEVICE, AMP, BUNDLES)
SECONDS['bundles'] = round(time.time() - t, 1)
print(f"ours: {len(OURS)} images in {SECONDS['ours']} s; bundles for {len(ROWS_OSD)} images in {SECONDS['bundles']} s")
del model, PRED
if torch.cuda.is_available():
    torch.cuda.empty_cache()"""

C07 = r"""# Cell 7: TruFor on the partial fakes (whole image, within its pixel limit), then 3a: the 5 skipped BR-Gen images,
# downscaled to fit and labelled
TF = trufor.build(ROOTS['trufor'], WEIGHTS['trufor'], DEVICE)
TF_PRED = trufor.predictor(TF, DEVICE)
if LIMIT_FILE.is_file():
    CAL = json.loads(LIMIT_FILE.read_text())
else:   # the dry run measures the fake model's limit; the real run reuses run 4's (L4)
    CAL = budget.calibrate(trufor.blank_fits(TF, DEVICE), **CALIBRATION)
PIXEL_LIMIT = CAL['pixel_limit']
over = [r['uid'] for r in PARTIAL if np.prod(budget.header_size(r['path'])) > PIXEL_LIMIT]
assert not over, f'{len(over)} OpenSDID images above TruFor\'s limit (the plan expected none): stop, e.g. {over[0]}'
t = time.time()
TRUFOR = []
for i in range(0, len(PARTIAL), 64):
    check_cap()
    recs, _ = wholeimage.score(TF_PRED, [stage3d.opensdid_item(r) for r in PARTIAL[i:i + 64]], 'trufor')
    TRUFOR += recs
SECONDS['trufor'] = round(time.time() - t, 1)
t_a = time.time()
A_RECS, _ = wholeimage.score(stage3d.downscaled(TF_PRED, PIXEL_LIMIT),
                             [phasec.item_from_row(r, None, None, phasec.KEEP) for r in BR5], 'trufor')
A_SCALES = {r['uid']: stage3d.downscaled(lambda im: {'probs': {}, 'label': '', 'prob_map': None}, PIXEL_LIMIT)(
    np.zeros(budget.header_size(r['path']) + (3,), np.uint8))['scale'] for r in BR5}
A_CU = (time.time() - t_a) / 3600 * RATE
assert A_CU <= A_CAP, f'3a used {A_CU:.3f} CU, above its cap {A_CAP}'
SECONDS['brgen5'] = round(time.time() - t_a, 1)
print(f"TruFor: {len(TRUFOR)} partial fakes in {SECONDS['trufor']} s | 3a: 5 BR-Gen images (downscaled, scales "
      f"{sorted(set(A_SCALES.values()))}) in {SECONDS['brgen5']} s")
del TF, TF_PRED
if torch.cuda.is_available():
    torch.cuda.empty_cache()"""

C08 = r"""# Cell 8: DeepLab v3+ (our R2 checkpoint) on the partial fakes, only if it fits the cap
DEEPLAB, DL_STATUS = [], 'not run: it did not fit the cap'
left = (DEADLINE - time.time()) / 3600 * RATE
if DRY or left >= DL_EST_CU:
    DLM = dl.build(pretrained=False).to(DEVICE)
    DLM.load_state_dict(torch.load(DL_FINAL, map_location='cpu', weights_only=True)['model'])
    DLM.eval()
    DL_PRED = dl.predictor(DLM, DEVICE)
    t = time.time()
    try:
        for i in range(0, len(PARTIAL), 64):
            check_cap()
            recs, _ = wholeimage.score(DL_PRED, [stage3d.opensdid_item(r) for r in PARTIAL[i:i + 64]], 'deeplab')
            DEEPLAB += recs
        DL_STATUS = 'done'
    except RuntimeError as e:   # the cap: what was scored is kept but reported as incomplete
        DL_STATUS = f'stopped by the cap after {len(DEEPLAB)} of {len(PARTIAL)} images ({e})'
    SECONDS['deeplab'] = round(time.time() - t, 1)
print('DeepLab v3+:', DL_STATUS, f'| {len(DEEPLAB)} images')"""

C09 = r"""# Cell 9: the per-image files, the result file, the compute record, release
def counts(rec):
    c = rec.get('counts') or rec.get('mask') or {}
    return {k: int(c[k]) for k in ('tp', 'fp', 'fn', 'tn')} if c else None


def write_jsonl(name, recs):
    path = OUT / name
    with open(path, 'w') as fh:
        for r in recs:
            fh.write(json.dumps({k: v for k, v in r.items() if k not in ('mask',)} | {'counts': counts(r)}, default=str) + '\n')
    return {'file': name, 'sha256': testcache.sha256_file(path), 'records': len(recs)}


FILES = {'ours': write_jsonl(f'opensdid_ours_seed{SEED}.jsonl', OURS),
         'trufor': write_jsonl('opensdid_trufor.jsonl', TRUFOR),
         'deeplab': write_jsonl('opensdid_deeplab.jsonl', DEEPLAB),
         'brgen5_trufor_downscaled': write_jsonl('brgen5_trufor_downscaled.jsonl',
                                                 [{**r, 'scale': A_SCALES[r['uid']]} for r in A_RECS])}
RESULT.write_text(json.dumps({
    'step': STEP, 'dry_run': DRY, 'seed': SEED, 'hardware': {'gpu': GPU or 'cpu', 'ours': 'bf16 autocast'},
    'inputs': INPUTS, 'files': FILES, 'bundles': str(BUNDLES), 'seconds': SECONDS,
    'trufor_pixel_limit': PIXEL_LIMIT, 'deeplab': DL_STATUS,
    'labels': {'brgen5': 'downscaled to fit TruFor\'s pixel limit; reported beside the 5,995, not merged',
               'deeplab': 'DeepLab v3+ (our R2 checkpoint), secondary system (A2)'},
    'session': info, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')},
    indent=1, default=str))
print('saved', RESULT)
COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'd_cap_cu': D_CAP,
                                'd_balance_start': D_BALANCE_START, 'a_cap_cu': A_CAP, 'a_cu_by_rate': round(A_CU, 4)})
if DRY:
    n_p = len(PARTIAL)   # the dry world: 2 generators x (partial fake, entire fake, partial real)
    assert n_p == 2 and len(OURS) == len(ROWS_OSD) == 6 and all(r['tile_probs'] for r in OURS)
    assert sum(counts(r) is not None for r in OURS) == n_p and len(TRUFOR) == n_p
    assert len(A_RECS) == 5 and all(s < 1 for s in A_SCALES.values()), A_SCALES
    assert DL_STATUS == 'done' and len(DEEPLAB) == n_p
    assert len([q for q in BUNDLES.glob('*.json') if not q.name.endswith('.regions.json')]) == len(ROWS_OSD)
if not DRY:
    from google.colab import drive as _drive
    _drive.flush_and_unmount()
RELEASED = session.release(DRY)"""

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
