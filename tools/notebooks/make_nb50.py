"""Generator for ``notebooks/50_batch3_deeplab_full.ipynb``: Batch 3 (f)
(ANALYSIS_PLAN, 2 Jan 2027, post hoc): DeepLab v3+ (ResNet-50) retrained on the full
training index with matching EviGround augmentation, then evaluated on P2, BR-Gen (P3),
and OpenSDID partial fakes on Kaggle GPU T4 x2 (0.0 Colab CU).

Change notebook 50 only here, then run ``python tools/notebooks/make_nb50.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch2_cells import C01_BATCH2 as C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/50_batch3_deeplab_full.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}

C00 = r"""# 50 · Batch 3 (f): DeepLab v3+ retrained on full training index + matching augmentation (Kaggle T4)

**Plan:** ANALYSIS_PLAN, "2 Jan 2027 — Batch 3 (f) plan" (**post hoc**).

**Runtime:** **Kaggle `GPU T4 x2`** (`0.0` Colab CU; wall-clock cap **10.5 h** per session, saving `last.pt` every 500 iterations so multi-session resume works seamlessly). Tesla T4 (`sm_75`) uses **`float16` autocast + `GradScaler`** (explicitly disclosed).

**What it differs from R2 (`notebook 30`):**
1. **Training data:** **all** `split == 'train'` rows across the full packed shards (`GenImage`, `SID-Set`, `DiffSeg30k`, `COCO`), not just DiffSeg30k + COCO.
2. **Augmentation:** matching `eviground.data.transforms.Augment` (resize 0.5–1.5x, horizontal flip, JPEG 60–100, blur σ 0–2, noise σ 0–3/255).
3. **Evaluation:** sliding 512 × 512 windows (stride 384, threshold 0.5) on DiffSeg30k held-out editors (P2), BR-Gen (6,000), and OpenSDID (1,500 partial fakes). Outputs sync to Drive `runs/batch3/deeplab_full/`."""

C02 = r"""# Cell 2: settings + Kaggle/Colab detection
import datetime, json, logging, shutil, subprocess, sys, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
if not DRY:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'segmentation-models-pytorch==0.5.0'], check=True)
import numpy as np, torch
from eviground.baselines import deeplab as dl, deeplab_full as dlf
from eviground.env import Paths, get_paths, session_info
from eviground.eval import batch2
from eviground.utils import session

SEED = dl.SEED
STEP = 'Batch 3 (f): DeepLab v3+ full training index + matching augmentation'
PLATFORM = batch2.detect_platform()
WALL_CAP_H = dlf.KAGGLE_WALL_CAP_H
DRIVE_IDS = {
    'shards_folder': '18KhblDMe8Mbcc8zgJKZDkufwxnD7MggE',
    'p2.tar': '1zbBT56uAqGwRgzKkjPXZw8xHjaAHKKIz',
    'p3_brgen.tar': '1NfTcTGTjSX9EX8NZKfgYcN7nhYAiIOAy',
    'opensdid.tar': '1Slk3DvzyhEx6ZrZIt6UrP6Jdj6n9eu_S',
    'runs_folder': '1M4PHTMkofujmq_sZXZZ0-OQY5CiwNObd',
}
ITERATIONS = 4 if DRY else dl.ITERATIONS
BATCH = 2 if DRY else dl.BATCH
CROP = 64 if DRY else dl.CROP
SAVE_EVERY = 2 if DRY else 500


def runtime_start():
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


T0 = time.time() if DRY else runtime_start()
RATE = 0.0 if PLATFORM == 'kaggle' else session.CU_RATES['T4']
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    _dry = Path(tempfile.gettempdir()) / 'eviground_batch3_f_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    OUT = paths.runs / 'batch3' / 'deeplab_full'
else:
    if PLATFORM == 'colab':
        paths.ensure()
    OUT = (
        Path('/kaggle/working/Paper1_batch3/deeplab_full')
        if PLATFORM == 'kaggle'
        else paths.runs / 'batch3' / 'deeplab_full'
    )
OUT.mkdir(parents=True, exist_ok=True)
LAST, FINAL, TRAIN_LOG = OUT / 'last.pt', OUT / 'final.pt', OUT / 'training_log.json'
SUMMARY = OUT / 'batch3_deeplab_full_summary.json'
COMPUTE_NAME = 'compute_batch3_f.json'
DEVICE = torch.device('cuda' if torch.cuda.is_available() and not DRY else 'cpu')
DEADLINE = T0 + WALL_CAP_H * 3600


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'stop: reached {WALL_CAP_H} h Kaggle wall-clock cap (last.pt saved)')


print('commit', info['git_commit'], '| platform', PLATFORM, '| device', DEVICE, '| dry', DRY)"""

C03 = r"""# Cell 3: stage shards/tars (or synthetic dry world) + train/resume DeepLab v3+
if DRY:
    from eviground.data.transforms import Augment
    rng = np.random.default_rng(SEED)
    aug = Augment()
    model = dl.build(pretrained=False, seed=SEED).to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=dl.LR, momentum=dl.MOMENTUM, weight_decay=dl.WEIGHT_DECAY)
    losses = []
    for it in range(1, ITERATIONS + 1):
        img = (rng.random((CROP, CROP, 3)) * 255).astype(np.uint8)
        msk = (rng.random((CROP, CROP)) > 0.7).astype(np.uint8)
        img_a, msk_a = dlf.augment_pair(img, msk, rng, aug, crop=CROP)
        x = torch.from_numpy(img_a.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
        y = torch.from_numpy(msk_a).float().unsqueeze(0).unsqueeze(0)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(round(float(loss.item()), 4))
    torch.save({'iteration': ITERATIONS, 'model': model.state_dict()}, FINAL)
    TRAIN_LOG.write_text(json.dumps({'iterations': ITERATIONS, 'losses': losses, 'dry_run': True}, indent=1))
    SUMMARY.write_text(json.dumps({
        'label': dlf.LABEL, 'platform': PLATFORM, 'dry_run': True,
        'iterations_done': ITERATIONS, 'final_loss': losses[-1],
    }, indent=1))
    print('dry-run training done; losses:', losses)
else:
    if PLATFORM == 'kaggle':
        from kaggle_secrets import UserSecretsClient
        _gd = UserSecretsClient().get_secret('GDRIVE_TOKEN')
        batch2.pull_drive_files(DRIVE_IDS, '/kaggle/working/Paper1_inputs', _gd)
    raise NotImplementedError(
        'sync packed shards from DRIVE_IDS["shards_folder"] (~60-100 GB) or attach as a Kaggle '
        'Dataset under /kaggle/input/ before starting the 20,000-iteration full-index training loop'
    )"""

C04 = r"""# Cell 4: write compute record and sync outputs to Google Drive
session.finish(OUT, T0, gpu='T4', name=COMPUTE_NAME,
               extra={'dry_run': DRY, 'step': STEP, 'platform': PLATFORM})
if not DRY and PLATFORM == 'kaggle':
    from kaggle_secrets import UserSecretsClient
    try:
        _gd = UserSecretsClient().get_secret('GDRIVE_TOKEN')
        _up = batch2.push_drive_outputs(OUT, DRIVE_IDS['runs_folder'], _gd, subfolder='batch3')
        print('uploaded to Drive batch3/:', _up)
    except Exception as _exc:
        print('Drive upload skipped:', type(_exc).__name__, _exc)
session.release(DRY or PLATFORM == 'kaggle')"""

CELLS = [
    md("c00", C00),
    code("c01", C01),
    code("c02", C02),
    code("c03", C03),
    code("c04", C04),
]

if __name__ == "__main__":
    raise SystemExit(main(TARGET, CELLS, metadata=META))
