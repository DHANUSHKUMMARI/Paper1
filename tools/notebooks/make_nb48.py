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
from make_nb24b import C01  # noqa: E402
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
    probe_ckpt = (Path('/kaggle/input') if PLATFORM == 'kaggle' else paths.runs / 'cp4' / 'probes') / 'probe_unified.pt'
    if not probe_ckpt.is_file():
        raise FileNotFoundError(
            f'saved patch probe weights not found: {probe_ckpt}; refusing to retrain silently'
        )
    # Run eviground.baselines.clip_probe.ProbeHead on the staged BR-Gen 6,000 images here.
    raise NotImplementedError('attach staged BR-Gen dataloader before running on T4')

if SUMMARY.is_file():
    session.keep_earlier([SUMMARY], datetime.datetime.now(datetime.timezone.utc).isoformat())
SUMMARY.write_text(json.dumps(summary, indent=1))
print('label:', summary['control_label'])
print('wrote:', SUMMARY.name)"""

C05 = r"""# Cell 5: close ledger, write compute record, release runtime
session.close_entry(LEDGER, LEDGER_IN, MY_ENTRY, T0, RATE, BALANCE_FACTOR)
session.finish(OUT, T0, gpu='T4', name=COMPUTE_NAME,
               balance_start=CU_BALANCE_START,
               extra={'dry_run': DRY, 'step': STEP, 'platform': PLATFORM, 'dtype': DTYPE})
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
