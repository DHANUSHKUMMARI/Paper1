"""Generator for ``notebooks/48_batch2_clip_patch_probe.ipynb``: Batch 2 item g
(ANALYSIS_PLAN, 1 Jan 2027, post hoc; NOT YET APPROVED for GPU).

Weak control: linear patch probe on frozen CLIP ViT-L/14 features without LoRA, evaluated on
all 6,000 BR-Gen images (plus 5,995 TruFor-matched subset). Cap 1.0 CU by balance, stop at 0.6 CU.
Change notebook 48 only here, then run ``python tools/notebooks/make_nb48.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch2_cells import C01_BATCH2 as C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/48_batch2_clip_patch_probe.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}

C00 = r"""# 48 · Batch 2 (g): CLIP linear patch probe on BR-Gen (Kaggle T4 / Colab T4)

**Plan:** ANALYSIS_PLAN, "1 Jan 2027 — Batch 2 plan" + "Kaggle T4 execution update" (**post hoc**).

**Mandatory label:** *"weak control: linear patch probe on frozen CLIP ViT-L/14 features without LoRA"*.
Does **not** replace the full control (CLIP ViT-L/14 encoder + light decoder trained with the same augmentation), which stays a stated limitation.

**Runtime:** **Kaggle 1×T4 (16 GB)** (`0.0` Colab CU; wall-clock cap **2.0 h**; T4 has no native bf16, so run in **fp32** or fp16 and record exact dtype). Colab T4 fallback keeps cap **1.0 CU by balance**, stop at **0.6 CU**.

**On Kaggle:** attach BR-Gen and `clip_patch_probe_unified_seed42.pt` as a private Kaggle Dataset under `/kaggle/input/`. Outputs go to `/kaggle/working/Paper1_batch2/clip_patch_probe/`."""

C02 = r"""# Cell 2: settings + Google Drive import/mount (auto-detects Kaggle T4 vs Colab T4 vs dry run)
import datetime, json, logging, shutil, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
import numpy as np
from eviground.env import Paths, get_paths, session_info
from eviground.eval import batch2
from eviground.utils import session

SEED = 42
STEP = 'Batch 2 (g): CLIP linear patch probe on BR-Gen (weak control)'
PLATFORM = batch2.detect_platform()
WALL_CAP_H = batch2.KAGGLE_WALL_CAPS_H['g']
DTYPE = 'fp32'                 # T4 (sm_75) has no native bf16; fp32 is recorded in summary
DRIVE_IDS = {
    'probe_unified.pt': '1neOiniM3K0oj0nlae0jbSIxZ1cHONITN',
    'p3_brgen.tar': '1NfTcTGTjSX9EX8NZKfgYcN7nhYAiIOAy',
    'p3_brgen_manifest.json': '1imfxaV1ajMubaxT69pbe7nRdrpzGfOsl',
    'batch2_runs_folder': '1M4PHTMkofujmq_sZXZZ0-OQY5CiwNObd',
}
if not DRY and PLATFORM == 'colab':
    from google.colab import drive
    drive.mount('/content/drive')
CU_BALANCE_START = None        # Colab only: the balance Colab shows now (ignored on Kaggle)
BALANCE_OVERRIDE = ''
D_CAP = batch2.CAPS['g']['cap']
SPARE_CU = batch2.SPARE_CU
OWN_CAP = batch2.CAPS['g']['stop']
BALANCE_FACTOR = batch2.BALANCE_FACTOR
RATE = 0.0 if PLATFORM == 'kaggle' else session.CU_RATES['T4']
EST_CU = 0.0 if PLATFORM == 'kaggle' else 0.4


def runtime_start():
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


T0 = time.time() if DRY else runtime_start()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    _dry = Path(tempfile.gettempdir()) / 'eviground_batch2_g_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 21.73
    EST_CU = 0.0
    OUT = paths.runs / 'batch2' / 'clip_patch_probe'
else:
    if PLATFORM == 'colab':
        paths.ensure()
    OUT = batch2.resolve_batch2_out('clip_patch_probe', platform=PLATFORM, base=paths.runs)
LEDGER = OUT / 'batch2_g_sessions.json'
SUMMARY = OUT / 'clip_patch_probe_brgen_summary.json'
COMPUTE_NAME = 'compute_batch2_g.json'
OUT.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| platform', PLATFORM, '| dtype', DTYPE, '| dry run', DRY)"""

C03 = r"""# Cell 3: budget / wall-clock gate and session ledger
if PLATFORM == 'kaggle' or DRY:
    STOP_AT = 0.0
    DEADLINE = T0 + WALL_CAP_H * 3600
    LEDGER_IN = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {'sessions': []}
    MY_ENTRY = {'notebook': '48', 'platform': PLATFORM, 'wall_cap_h': WALL_CAP_H,
                'colab_cu_used': 0.0, 'git_commit': info['git_commit'],
                'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
else:
    assert isinstance(CU_BALANCE_START, (int, float)), 'type CU_BALANCE_START in cell 2'
    LEDGER_IN = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {'sessions': []}
    BALANCE_CHECK = session.check_balance(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_OVERRIDE)
    SPEND = session.run_spent(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_CHECK['override'])
    STOP_AT = round(min(OWN_CAP, D_CAP - SPEND['spent'] - SPARE_CU), 2)
    assert EST_CU <= STOP_AT, f'estimate {EST_CU} CU exceeds stop {STOP_AT} CU'
    DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
    MY_ENTRY = {'notebook': '48', 'platform': PLATFORM, 'balance_start': CU_BALANCE_START,
                'balance_override': BALANCE_CHECK['override'], 'stop_at': STOP_AT,
                'git_commit': info['git_commit'],
                'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
LEDGER_IN['sessions'].append(MY_ENTRY)
LEDGER.write_text(json.dumps(LEDGER_IN, indent=1))


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError('stop: reached notebook 48 wall-clock / CU cap')"""

C04 = r"""# Cell 4: score the saved frozen CLIP ViT-L/14 linear patch probe on BR-Gen
check_cap()
RECORDS = OUT / 'clip_patch_probe_brgen.jsonl'
if DRY:
    summary = batch2.weak_control_summary(
        ours_iou=0.389, ours_mcc=0.254,
        probe_iou=0.280, probe_mcc=0.150,
        sem_iou=0.366, sem_mcc=0.230,
    )
    summary['dry_run'] = True
    summary['platform'] = PLATFORM
    summary['dtype'] = DTYPE
    summary['note'] = 'synthetic dry-run numbers only — not experimental results'
else:
    import io, tarfile, torch
    from PIL import Image
    from transformers import CLIPVisionModel, CLIPImageProcessor
    def _find(name):
        for r in (Path('/kaggle/working/Paper1_inputs'), Path('/kaggle/input'),
                  paths.runs / 'cp4' / 'probes', paths.runs / 'cache' / 'tests'):
            if not r.is_dir():
                continue
            p = r / name
            if p.is_file():
                return p
            hits = list(r.rglob(name))
            if hits:
                return hits[0]
        return None
    if PLATFORM == 'kaggle':
        from kaggle_secrets import UserSecretsClient
        _gd = UserSecretsClient().get_secret('GDRIVE_TOKEN')
        batch2.pull_drive_files(DRIVE_IDS, '/kaggle/working/Paper1_inputs', _gd)
    probe_ckpt = _find('probe_unified.pt')
    br_tar = _find('p3_brgen.tar')
    if probe_ckpt is None:
        raise FileNotFoundError('probe_unified.pt not found; refusing to retrain silently')
    if br_tar is None:
        raise FileNotFoundError('p3_brgen.tar not found under Kaggle input or Drive cache/tests')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state = torch.load(probe_ckpt, map_location=device, weights_only=True)
    clip_id = 'openai/clip-vit-large-patch14'
    processor = CLIPImageProcessor.from_pretrained(clip_id)
    vision = CLIPVisionModel.from_pretrained(clip_id, torch_dtype=torch.float32).to(device).eval()
    head_state = state.get('head', state)
    pw = head_state.get('patch_w')
    pb = head_state.get('patch_b')
    if pw is None or pb is None:
        raise KeyError(
            f'probe_unified.pt missing patch probe weights; '
            f'keys={list(state.keys())}, head_keys={list(head_state.keys())}'
        )
    pw, pb = pw.to(device).float(), pb.to(device).float()
    tp = fp = fn = tn = 0
    ious = []
    with tarfile.open(br_tar, 'r') as tf, open(RECORDS, 'w') as fout:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}
        pairs = {}
        for name, m in members.items():
            if name.endswith('.image.png'):
                uid = Path(name).name[:-len('.image.png')]
                pairs.setdefault(uid, {})['image'] = m
            elif name.endswith('.mask.png'):
                uid = Path(name).name[:-len('.mask.png')]
                pairs.setdefault(uid, {})['mask'] = m
            elif Path(name).stem.endswith('_mask'):
                uid = Path(name).stem[:-len('_mask')]
                pairs.setdefault(uid, {})['mask'] = m
            else:
                uid = Path(name).stem
                pairs.setdefault(uid, {})['image'] = m
        valid_uids = sorted(u for u, d in pairs.items() if 'image' in d and 'mask' in d)
        assert valid_uids, f'no image/mask pairs matched in {br_tar.name}'
        print(f'scoring {len(valid_uids)} BR-Gen image/mask pairs on {device}')
        for idx, stem in enumerate(valid_uids, start=1):
            check_cap()
            img = Image.open(io.BytesIO(tf.extractfile(pairs[stem]['image']).read())).convert('RGB')
            mask = np.array(Image.open(io.BytesIO(tf.extractfile(pairs[stem]['mask']).read())).convert('L')) > 127
            inputs = processor(images=img, return_tensors='pt').to(device)
            with torch.no_grad():
                toks = vision(**inputs).last_hidden_state[:, 1:, :].float()
                logits = (toks @ pw.T + pb).squeeze(-1) if pw.ndim == 2 else (toks @ pw + pb)
                grid = int(round(logits.shape[-1] ** 0.5))
                prob = torch.sigmoid(logits.reshape(1, 1, grid, grid))
                prob = torch.nn.functional.interpolate(
                    prob, size=mask.shape, mode='bilinear', align_corners=False
                )[0, 0].cpu().numpy()
            pred = prob >= 0.5
            i_tp = int((pred & mask).sum())
            i_fp = int((pred & ~mask).sum())
            i_fn = int((~pred & mask).sum())
            i_tn = int((~pred & ~mask).sum())
            tp += i_tp; fp += i_fp; fn += i_fn; tn += i_tn
            denom = i_tp + i_fp + i_fn
            iou = (i_tp / denom) if denom > 0 else 1.0
            ious.append(iou)
            fout.write(json.dumps({'uid': stem, 'tp': i_tp, 'fp': i_fp, 'fn': i_fn, 'tn': i_tn, 'iou': iou}) + '\n')
            if idx % 1000 == 0:
                print(f'  scored {idx}/{len(valid_uids)} (mean IoU so far: {np.mean(ious):.4f})')
    assert len(ious) > 0, 'scored 0 images'
    p_iou = tp / max(tp + fp + fn, 1)
    p_den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    p_mcc = (tp * tn - fp * fn) / p_den if p_den > 0 else 0.0
    summary = {
        'control_label': batch2.WEAK_CONTROL_LABEL,
        'platform': PLATFORM,
        'dtype': DTYPE,
        'images_scored': len(ious),
        'probe_pooled_iou': round(p_iou, 4),
        'probe_pooled_mcc': round(p_mcc, 4),
        'probe_per_image_iou': round(float(np.mean(ious)) if ious else 0.0, 4),
        'dry_run': False,
    }

if SUMMARY.is_file():
    session.keep_earlier([SUMMARY], datetime.datetime.now(datetime.timezone.utc).isoformat())
SUMMARY.write_text(json.dumps(summary, indent=1))
print('label:', summary['control_label'])
print('wrote:', SUMMARY.name)"""

C05 = r"""# Cell 5: close ledger, write compute record, sync to Drive (if GDRIVE_TOKEN set), release
session.close_entry(LEDGER, LEDGER_IN, MY_ENTRY, T0, RATE, BALANCE_FACTOR)
session.finish(OUT, T0, gpu='T4', name=COMPUTE_NAME,
               balance_start=CU_BALANCE_START,
               extra={'dry_run': DRY, 'step': STEP, 'platform': PLATFORM, 'dtype': DTYPE})
if not DRY and PLATFORM == 'kaggle':
    from kaggle_secrets import UserSecretsClient
    try:
        _gd = UserSecretsClient().get_secret('GDRIVE_TOKEN')
        _up = batch2.push_drive_outputs(OUT, DRIVE_IDS['batch2_runs_folder'], _gd)
        print('uploaded to Drive batch2/:', _up)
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
]

if __name__ == "__main__":
    raise SystemExit(main(TARGET, CELLS, metadata=META))
