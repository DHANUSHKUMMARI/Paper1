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

**Inputs:** attach the private Kaggle Shard Datasets (`paper1-shards-index`, `paper1-shards-coco`, `paper1-shards-diffseg30k`, `paper1-shards-genimage`, `paper1-shards-sidset` created by notebook `50a`) via **+ Add Input**; `ShardReader` symlinks them with **0 GB** `/kaggle/working/` overhead. Test tars (`p2.tar`, `p3_brgen.tar`, `opensdid.tar`) are pulled via `GDRIVE_TOKEN`.

**What it differs from R2 (`notebook 30`):**
1. **Training data:** **all** `split == 'train'` rows across the full packed shards (`GenImage`, `SID-Set`, `DiffSeg30k`, `COCO`), not just DiffSeg30k + COCO.
2. **Augmentation:** matching `eviground.data.transforms.Augment` (resize 0.5–1.5x, horizontal flip, JPEG 60–100, blur σ 0–2, noise σ 0–3/255).
3. **Evaluation:** sliding 512 × 512 windows (stride 384, threshold 0.5) on DiffSeg30k held-out editors (P2), BR-Gen (6,000), and OpenSDID (1,500 partial fakes). Outputs sync to Drive `runs/batch3/deeplab_full/`."""

C02 = r"""# Cell 2: settings + Kaggle/Colab detection
import datetime, io, json, logging, os, shutil, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
if not DRY:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'segmentation-models-pytorch==0.5.0'], check=True)
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from eviground.baselines import deeplab as dl, deeplab_full as dlf
from eviground.data import pack
from eviground.data.transforms import Augment
from eviground.env import Paths, get_paths, session_info
from eviground.eval import batch2
from eviground.utils import session

SEED = dl.SEED
STEP = 'Batch 3 (f): DeepLab v3+ full training index + matching augmentation'
PLATFORM = batch2.detect_platform()
WALL_CAP_H = dlf.KAGGLE_WALL_CAP_H
DRIVE_IDS = {
    'p2.tar': '1zbBT56uAqGwRgzKkjPXZw8xHjaAHKKIz',
    'p2_manifest.json': '1j4Ze6LfWDUGIGpNqi79MN25JXGf0y2G-',
    'p3_brgen.tar': '1NfTcTGTjSX9EX8NZKfgYcN7nhYAiIOAy',
    'opensdid.tar': '1Slk3DvzyhEx6ZrZIt6UrP6Jdj6n9eu_S',
    'runs_folder': '1M4PHTMkofujmq_sZXZZ0-OQY5CiwNObd',
}
ITERATIONS = 4 if DRY else dl.ITERATIONS
BATCH = 2 if DRY else dl.BATCH
CROP = 64 if DRY else dl.CROP
SAVE_EVERY = 2 if DRY else 500
WORKERS = 0 if DRY else 4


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

C03 = r"""# Cell 3: mount/link shards and build FullAugCropDataset
if DRY:
    from eviground.data.cp1 import CP1Config, run_cp1
    from eviground.data.download import ensure_data
    from eviground.data.fake_cp1 import cp1_overrides, make_cp1_world
    sources = make_cp1_world(paths.datasets, paths.root.parent / 'fake_remote', coco_images=40)
    ensure_data('cp1', paths=paths, sources=sources, stage_local=True, overrides=cp1_overrides(40))
    _cp1 = paths.runs / 'checkpoints' / 'cp1'
    run_cp1(paths, CP1Config(workers=2, crops_per_class=60, blockiness_per_group=20,
                             base_unclear_max=0.2, diffseg_card_splits={'train': 18, 'validation': 12}),
            out_dir=_cp1, cache_dir=paths.cache / 'cp1', progress=None)
    pack.pack(_cp1 / 'manifest_cp1.csv.gz', paths.shards, free_bytes=10**12, margin=0,
              shard_bytes=200_000, sample_per_source=5, progress=None)
    SHARDS = paths.shards
elif PLATFORM == 'kaggle':
    SHARDS = dlf.link_kaggle_shards('/kaggle/input', '/kaggle/working/shards')
else:
    SHARDS = paths.local_data / 'shards'
    pack.stage_shards(paths.shards, SHARDS, progress=print)

assert pack.read_done(SHARDS), f'incomplete shards at {SHARDS}'
INDEX_SHA256 = pack.file_sha256(SHARDS / pack.INDEX_FILE)
READER = dlf.KaggleShardReader(SHARDS)
TRAIN_ROWS = dlf.full_train_rows(READER.rows)
assert len(TRAIN_ROWS) > 0, 'no training rows found'
_mix = {}
for _r in TRAIN_ROWS:
    _mix[_r.get('source', 'unknown')] = _mix.get(_r.get('source', 'unknown'), 0) + 1
print(f'full training rows: {len(TRAIN_ROWS)} | index {INDEX_SHA256[:12]} | sources:', dict(sorted(_mix.items())))


class FullAugCropDataset(torch.utils.data.Dataset):
    def __init__(self, reader, rows, n, seed=SEED, start=0, crop=CROP):
        self.reader, self.rows, self.n, self.seed, self.start, self.crop = (
            reader, list(rows), int(n), int(seed), int(start), int(crop)
        )
        self.aug = Augment()

    def __len__(self):
        return max(self.n - self.start, 0)

    def __getitem__(self, i):
        k = self.start + int(i)
        rng = np.random.default_rng([self.seed, k])
        e = self.rows[int(rng.integers(0, len(self.rows)))]
        with Image.open(io.BytesIO(self.reader.read(e))) as im:
            raw_img = np.asarray(im.convert('RGB'))
        raw_msk = self.reader.mask(e).astype(np.float32)
        img_a, msk_a = dlf.augment_pair(raw_img, raw_msk, rng, self.aug, crop=self.crop)
        h, w = msk_a.shape
        img = np.zeros((self.crop, self.crop, 3), np.uint8)
        msk = np.zeros((self.crop, self.crop), np.float32)
        valid = np.zeros((self.crop, self.crop), np.float32)
        ch, cw = min(self.crop, h), min(self.crop, w)
        img[:ch, :cw] = img_a[:ch, :cw]
        msk[:ch, :cw] = msk_a[:ch, :cw]
        valid[:ch, :cw] = 1.0
        return {
            'image': torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
            'mask': torch.from_numpy(msk)[None],
            'valid': torch.from_numpy(valid)[None],
        }"""

C04 = r"""# Cell 4: train / resume DeepLab v3+ (float16 autocast + GradScaler on T4)
MODEL = dl.build(pretrained=not DRY, seed=SEED).to(DEVICE)
ENCODER_SHA256 = None if DRY else dl.encoder_sha256(MODEL)
OPT = dl.optimizer(MODEL)
USE_AMP = (DEVICE.type == 'cuda')
SCALER = torch.amp.GradScaler('cuda', enabled=USE_AMP)
STATE_KEY = {
    'recipe': dlf.RECIPE, 'index_sha256': INDEX_SHA256,
    'train_rows': len(TRAIN_ROWS), 'encoder_sha256': ENCODER_SHA256,
}
START, HISTORY = 0, []
if FINAL.is_file():
    _s = torch.load(FINAL, map_location='cpu', weights_only=True)
    assert _s['key'] == STATE_KEY, 'final.pt key mismatch'
    MODEL.load_state_dict(_s['model']); START, HISTORY = _s['iteration'], _s['history']
elif LAST.is_file():
    _s = torch.load(LAST, map_location='cpu', weights_only=True)
    assert _s['key'] == STATE_KEY, 'last.pt key mismatch'
    MODEL.load_state_dict(_s['model']); OPT.load_state_dict(_s['opt'])
    START, HISTORY = _s['iteration'], _s['history']


def _save_ckpt(path, it, with_opt=True):
    tmp = path.with_suffix('.tmp')
    torch.save({
        'key': STATE_KEY, 'iteration': it, 'history': HISTORY, 'model': MODEL.state_dict(),
        **({'opt': OPT.state_dict()} if with_opt else {}),
    }, tmp)
    os.replace(tmp, path)


if START < ITERATIONS:
    MODEL.train()
    ds = FullAugCropDataset(READER, TRAIN_ROWS, n=ITERATIONS * BATCH, seed=SEED, start=START * BATCH, crop=CROP)
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=WORKERS)
    it = START
    for batch in loader:
        if it >= ITERATIONS:
            break
        if not DRY and time.time() > DEADLINE:
            print(f'hit {WALL_CAP_H}h deadline at iteration {it}; saving last.pt')
            break
        for g in OPT.param_groups:
            g['lr'] = dl.poly_lr(it, ITERATIONS)
        x = dl.normalize(batch['image'].to(DEVICE))
        y = batch['mask'].to(DEVICE)
        v = batch['valid'].to(DEVICE)
        OPT.zero_grad(set_to_none=True)
        with torch.amp.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            logits = MODEL(x)
        loss = dl.loss_fn(logits, y, v)
        SCALER.scale(loss).backward()
        SCALER.step(OPT)
        SCALER.update()
        lval = float(loss.detach())
        if it % 50 == 0 or it == ITERATIONS - 1:
            HISTORY.append({'iteration': it, 'loss': round(lval, 5), 'lr': dl.poly_lr(it, ITERATIONS)})
        it += 1
        if SAVE_EVERY and it % SAVE_EVERY == 0:
            _save_ckpt(LAST, it)
            print(f'  iter {it}/{ITERATIONS} | loss {lval:.4f}')
    _save_ckpt(LAST, it)
    if it >= ITERATIONS:
        _save_ckpt(FINAL, it, with_opt=False)
else:
    it = START

TRAINED = it >= ITERATIONS
MODEL_SHA256 = dl.state_sha256(MODEL) if TRAINED else None
TRAIN_LOG.write_text(json.dumps({
    'recipe': dlf.RECIPE, 'key': STATE_KEY, 'iteration': it, 'trained': TRAINED,
    'history': HISTORY, 'model_sha256': MODEL_SHA256, 'dry_run': DRY,
}, indent=1))
print('training:', 'FINISHED' if TRAINED else f'paused at {it}/{ITERATIONS}')"""

C05 = r"""# Cell 5: evaluate on P2, BR-Gen (P3), and OpenSDID partial fakes (sliding 512 windows, fp16)
@torch.no_grad()
def _slide_fp16(image):
    h, w = image.shape[:2]
    x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()[None] / 255.0
    ph, pw = max(h, CROP), max(w, CROP)
    x = F.pad(x, (0, pw - w, 0, ph - h))
    x = dl.normalize(x).to(DEVICE)
    acc = torch.zeros((1, 1, ph, pw), device=DEVICE)
    cnt = torch.zeros((1, 1, ph, pw), device=DEVICE)
    stride = CROP // 2 if DRY else dl.STRIDE
    for top in dl.windows(ph, CROP, stride):
        for left in dl.windows(pw, CROP, stride):
            tile = x[:, :, top : top + CROP, left : left + CROP]
            with torch.amp.autocast(DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == 'cuda')):
                logits = MODEL(tile)
            acc[:, :, top : top + CROP, left : left + CROP] += logits.float()
            cnt[:, :, top : top + CROP, left : left + CROP] += 1
    return torch.sigmoid(acc / cnt)[0, 0, :h, :w].cpu().numpy()


def _score_tar(tar_path, out_jsonl, *, limit=None):
    tp = fp = fn = tn = 0
    ious = []
    with tarfile.open(tar_path, 'r') as tf, open(out_jsonl, 'w') as fout:
        pairs = {}
        for m in tf.getmembers():
            if not m.isfile():
                continue
            fname = Path(m.name).name
            if '.mask.' in fname:
                pairs.setdefault(fname.split('.mask.')[0], {})['mask'] = m
            elif '.image.' in fname:
                pairs.setdefault(fname.split('.image.')[0], {})['image'] = m
        uids = sorted(u for u, d in pairs.items() if 'image' in d and 'mask' in d)
        if limit:
            uids = uids[:limit]
        assert uids, f'no .image.png/.mask.png pairs in {tar_path.name}'
        for idx, uid in enumerate(uids, start=1):
            check_cap()
            img = np.asarray(Image.open(io.BytesIO(tf.extractfile(pairs[uid]['image']).read())).convert('RGB'))
            msk = np.asarray(Image.open(io.BytesIO(tf.extractfile(pairs[uid]['mask']).read())).convert('L')) > 127
            if not msk.any():
                continue
            prob = _slide_fp16(img)
            pred = prob >= dl.THRESHOLD
            i_tp = int((pred & msk).sum()); i_fp = int((pred & ~msk).sum())
            i_fn = int((~pred & msk).sum()); i_tn = int((~pred & ~msk).sum())
            tp += i_tp; fp += i_fp; fn += i_fn; tn += i_tn
            den = i_tp + i_fp + i_fn
            iou = (i_tp / den) if den > 0 else 1.0
            ious.append(iou)
            fout.write(json.dumps({'uid': uid, 'tp': i_tp, 'fp': i_fp, 'fn': i_fn, 'tn': i_tn, 'iou': iou}) + '\n')
            if idx % 1000 == 0:
                print(f'  {tar_path.name}: {idx}/{len(uids)} (mean IoU {np.mean(ious):.4f})')
    p_iou = tp / max(tp + fp + fn, 1)
    p_den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    p_mcc = (tp * tn - fp * fn) / p_den if p_den > 0 else 0.0
    return {
        'images': len(ious), 'pooled_iou': round(p_iou, 4), 'pooled_mcc': round(p_mcc, 4),
        'per_image_iou': round(float(np.mean(ious)) if ious else 0.0, 4),
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
    }


EVAL_RESULTS = {}
if TRAINED:
    MODEL.eval()
    if DRY:
        dry_tar = OUT / 'dry_eval.tar'
        rng = np.random.default_rng(SEED)
        with tarfile.open(dry_tar, 'w') as tf:
            for i in range(3):
                for kind, arr in [
                    ('image', (rng.random((64, 64, 3)) * 255).astype(np.uint8)),
                    ('mask', np.pad(np.full((32, 32), 255, np.uint8), 16)),
                ]:
                    buf = io.BytesIO(); Image.fromarray(arr).save(buf, format='PNG'); data = buf.getvalue()
                    ti = tarfile.TarInfo(f'dry_{i}.{kind}.png'); ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
        EVAL_RESULTS['dry'] = _score_tar(dry_tar, OUT / 'dry_eval.jsonl')
    else:
        if PLATFORM == 'kaggle':
            from kaggle_secrets import UserSecretsClient
            _gd = UserSecretsClient().get_secret('GDRIVE_TOKEN')
            batch2.pull_drive_files(DRIVE_IDS, '/kaggle/working/Paper1_inputs', _gd)
        for name, tar_name in [('p2', 'p2.tar'), ('brgen', 'p3_brgen.tar'), ('opensdid', 'opensdid.tar')]:
            cand = None
            for root in (Path('/kaggle/working/Paper1_inputs'), Path('/kaggle/input'), paths.runs / 'cache' / 'tests'):
                hits = list(root.rglob(tar_name)) if root.is_dir() else []
                if hits:
                    cand = hits[0]; break
            if cand is not None:
                EVAL_RESULTS[name] = _score_tar(cand, OUT / f'deeplab_full_{name}.jsonl')
                print(name, EVAL_RESULTS[name])

SUMMARY.write_text(json.dumps({
    'label': dlf.LABEL, 'platform': PLATFORM, 'trained': TRAINED, 'iteration': it,
    'model_sha256': MODEL_SHA256, 'eval': EVAL_RESULTS, 'dry_run': DRY,
}, indent=1))
print('wrote:', SUMMARY.name)"""

C06 = r"""# Cell 6: write compute record and sync outputs to Google Drive
session.finish(OUT, T0, gpu='T4', name=COMPUTE_NAME,
               extra={'dry_run': DRY, 'step': STEP, 'platform': PLATFORM, 'trained': TRAINED})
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
    code("c05", C05),
    code("c06", C06),
]

if __name__ == "__main__":
    raise SystemExit(main(TARGET, CELLS, metadata=META))
