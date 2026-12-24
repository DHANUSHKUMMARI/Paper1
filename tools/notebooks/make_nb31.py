"""Generator for ``notebooks/31_trufor_peak_memory.ipynb``: TruFor's peak GPU memory for the efficiency
table (Dhanush, 24 Dec 2026; cap 0.2 CU), measured as notebook 28 measured NPR and AIDE:
``torch.cuda.max_memory_allocated`` after a reset, TruFor alone on the GPU, batch 1, float32, whole
image, over the first 200 P2 images within its pixel limit. Cells 1 and 4 are notebook 24b's (the
clone / install, and the pinned upstream code, checked weights and staging). Change notebook 31 only
here, then run ``python tools/notebooks/make_nb31.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01, C04  # noqa: E402  (clone / install; upstream / staging)
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/31_trufor_peak_memory.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 31 · TruFor's peak GPU memory (efficiency table), one short L4 session

**Run it only after Dhanush's go-ahead.** Approved 24 Dec 2026: **cap 0.5 CU by balance** (first 0.2 CU; the first run stopped at its guard during setup, because the clock counts from the runtime's start and setup alone takes about 4-6 minutes on the L4; raised by Dhanush before the rerun). It closes the last PENDING cells of RESULTS.md (the efficiency table); no result of the paper changes.

**What it measures:** `torch.cuda.max_memory_allocated` after a reset, TruFor alone on the GPU (released weights, the pinned upstream commit and checked weights, as notebook 24b), batch 1, float32, whole image, over the **first 200 P2 images within TruFor's pixel limit** (the limit measured on the L4 in run 4, reused). This is the same measurement notebook 28 made for NPR and AIDE (there on 200 clean P1 images: TruFor is a localization model, so P2). The Tranche 1 blocks did not record peak memory; the efficiency table says so in their cells and points to this row.

**Results** (send to Claude): `Paper 1/runs/phase_c/trufor_peak_memory.json`, `compute_trufor_peak_memory.json`, and the balance Colab shows after the run."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first), then TruFor's dependencies
import csv, datetime, hashlib, json, logging, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

def runtime_start():
    # when this runtime started (Colab bills from then): now minus the VM's uptime, so cell 1's clone and
    # install and the pip below count against the cap (Codex review); the dry run counts from now
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()

T0 = time.time() if DRY else runtime_start()
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # before the first CUDA allocation
logging.basicConfig(level=logging.INFO, force=True)
if not DRY:   # TruFor's pinned config library (as notebook 24b); timm comes with Colab
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'yacs==0.1.8', 'timm'], check=True)
import numpy as np, torch
from eviground.baselines import budget, fake, trufor, upstream, wholeimage
from eviground.data import testcache
from eviground.env import get_paths, session_info
from eviground.eval import phasec, testsets
from eviground.utils import session

STEP = "TruFor's peak GPU memory (efficiency table)"
LABEL = 'released weights, zero-shot'
BASELINES = ['trufor']
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
CAP_CU = 0.5                   # Dhanush, 24 Dec 2026: 0.2, raised to 0.5 after the first run stopped in setup
RATE = 2.74                    # CU per hour on an L4 (planning rate)
RESERVE_CU = 0.03              # the measurement stops before CAP_CU - RESERVE_CU
MEM_IMAGES = 200               # as notebook 28 (and notebook 17's timings block)
EST_CU = 0.35                  # from the runtime's start: clone, installs, the P2 tar, the model, 200 images (estimate)
STAGE_TRIES = 3
CALIBRATION = {'lo': 32, 'hi': 512, 'step': 4}   # dry run only: the real run reuses run 4's pixel limit
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_t31_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START, EST_CU, MEM_IMAGES = 1.0, 0.0, 3
paths.ensure()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if not DRY:
    assert torch.cuda.is_available(), 'notebook 31 needs a GPU runtime (L4)'
CACHE = paths.runs / 'cache' / 'tests'
BASELINE_DIR = paths.runs / 'baselines'
OUT = paths.runs / 'phase_c'
LOCAL = paths.local_data / 't31'
UPSTREAM_DIR = (LOCAL / 'upstream') if DRY else Path('/content/upstream')
RESULT = OUT / 'trufor_peak_memory.json'
COMPUTE_NAME = 'compute_trufor_peak_memory.json'
TARS = ['p2']
LIMIT_FILE = OUT / 'trufor_pixel_limit.json'
OUT.mkdir(parents=True, exist_ok=True); LOCAL.mkdir(parents=True, exist_ok=True)
HARDWARE = {'gpu': info.get('gpu_name'), 'dtype': 'float32 (the upstream test code; no autocast)',
            'cudnn': 'as trufor_ph3.yaml sets it (enabled false)'}
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| estimate', EST_CU, 'CU',
      f'| {(time.time() - T0) / 60:.1f} min since the runtime started')"""

C03 = r"""# Cell 3: in the dry run, a fake P2 tar; then the cap and the pre-flight
if DRY:
    from PIL import Image
    rng = np.random.default_rng(0)
    SRC = paths.local_data / 'dry_src'
    def _png(name, arr):
        p = SRC / name; p.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(arr).save(p); return str(p)
    def _img(h=96, w=128):
        a = rng.integers(0, 56, (h, w, 3), dtype=np.uint8); a[h // 4:h // 2, w // 4:w // 2] = 230; return a
    def _mask(h=96, w=128):
        m = np.zeros((h, w), np.uint8); m[h // 4:h // 2, w // 4:w // 2] = 2; return m
    _rows = [{'uid': f'diffseg30k/validation/{i}.png', 'source': 'diffseg30k', 'label': 'edited', 'role': 'test_P2',
              'base_type': 'real', 'mask_base': '', 'path': _png(f'p2/{i}.png', _img()),
              'mask_path': _png(f'p2/{i}.mask.png', _mask())} for i in range(4)]
    _build = paths.local_data / 'dry_build'
    testcache.publish(testcache.build(_rows, 'p2', _build), _build, CACHE, seed=42)
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'notebook 31 runs on an L4 (as TruFor\'s runs and its pixel limit); found {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
    assert LIMIT_FILE.is_file(), f'{LIMIT_FILE.name} (run 4, L4) is needed: the pixel limit is reused, not measured'
CAP = min(CAP_CU, CU_BALANCE_START)
assert EST_CU <= CAP, f'the estimate {EST_CU} CU is above the cap {CAP} CU: stop and ask'
PREFLIGHT = session.preflight(
    {'notebook': "31 TruFor's peak GPU memory", 'gpu': GPU, 'label': LABEL, 'cap (CU)': CAP_CU,
     'images': MEM_IMAGES, 'result file': RESULT},
    paths={'tar p2': testcache.paths(CACHE, 'p2')[0],   # the dry run's fake weights are made in cell 4, as in 24b
           **({} if DRY else {'baseline weights folder': BASELINE_DIR, 'pixel limit (run 4, L4)': LIMIT_FILE})},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)
assert testcache.is_ready(CACHE, 'p2'), 'p2: no verified tar on Drive (run notebook 16)'"""

C05 = r"""# Cell 5: the model (strict load), the pixel limit (reused), then the peak memory over the first 200 P2 images
MODEL = trufor.build(ROOTS['trufor'], WEIGHTS['trufor'], DEVICE)
PRED = trufor.predictor(MODEL, DEVICE)
print('model built; strict load passed: trufor')
if LIMIT_FILE.is_file():
    CAL = json.loads(LIMIT_FILE.read_text())
    assert DRY or CAL['gpu'] == GPU, f"the pixel limit was measured on {CAL['gpu']}, this runtime has {GPU}"
else:   # the dry run only (the real run asserts the file in cell 3)
    CAL = budget.calibrate(trufor.blank_fits(MODEL, DEVICE), **CALIBRATION)
    CAL['gpu'] = GPU
PIXEL_LIMIT = CAL['pixel_limit']
keep, skipped, _sizes = budget.split_by_size(ROWS['p2'], PIXEL_LIMIT)
MEM_ROWS = keep[:MEM_IMAGES]
print(f"pixel limit {PIXEL_LIMIT:,} | P2 within it {len(keep)} of {len(ROWS['p2'])} | measured on the first {len(MEM_ROWS)}")
DEADLINE = T0 + (CAP - RESERVE_CU) / RATE * 3600

def until(items):
    for it in items:
        if not DRY and time.time() > DEADLINE:
            raise phasec.StopAtCap('past the cap: the measurement stops and nothing is saved')
        yield it

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
RECS, STATS = wholeimage.score(PRED, until(phasec.prefetch(testsets.file_item_tasks(MEM_ROWS), workers=6, depth=64)),
                               'trufor', masks=False)
PEAK = {
    'peak_gpu_memory_gb': round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None,
    'images': len(RECS), 'images_per_s': round(len(RECS) / max(STATS['seconds'], 1e-6), 2),
    'uids_sha256': hashlib.sha256('\n'.join(sorted(str(r['uid']) for r in MEM_ROWS)).encode()).hexdigest(),
    'pixel_limit': PIXEL_LIMIT,
    'how': 'max_memory_allocated after a reset, TruFor alone on the GPU, batch 1, float32, whole image, '
           'the first 200 P2 images within its pixel limit (as notebook 28 for NPR and AIDE)',
}
print('peak memory:', {k: v for k, v in PEAK.items() if k != 'how'})"""

C06 = r"""# Cell 6: the result file, the compute record (balance), then release the runtime
RESULT_DATA = {
    'step': STEP, 'label': LABEL, 'dry_run': DRY, 'branch': BRANCH, 'session': info, 'git_commit': info['git_commit'],
    'hardware': HARDWARE, 'upstream': UP['trufor'], 'tar_sha256': TAR_SHA['p2'], 'peak_memory': PEAK,
    'stats': {k: v for k, v in STATS.items() if k != 'per_image'},
    'caps': {'cap_cu': CAP_CU, 'balance_start': CU_BALANCE_START},
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
}
RESULT.write_text(json.dumps(RESULT_DATA, indent=1, default=str))
print('saved', RESULT)
COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'cap_cu': CAP_CU})
if DRY:
    assert PEAK['images'] == MEM_IMAGES == 3 and PEAK['images_per_s'] > 0, PEAK
    assert json.loads(RESULT.read_text())['peak_memory']['uids_sha256'] == PEAK['uids_sha256']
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
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=META))
