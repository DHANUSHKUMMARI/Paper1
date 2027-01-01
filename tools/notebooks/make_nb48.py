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
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 48 · Batch 2 (g): CLIP linear patch probe on BR-Gen (weak control)

**Plan:** ANALYSIS_PLAN, "1 Jan 2027 — Batch 2 plan" (**post hoc; NOT YET APPROVED for GPU**).

**Mandatory label:** *"weak control: linear patch probe on frozen CLIP ViT-L/14 features without LoRA"*.
Does **not** replace the full control (CLIP ViT-L/14 encoder + light decoder trained with the same augmentation), which stays a stated limitation.

**Proposed cap:** **1.0 CU by balance**, **stop at 0.6 CU** (0.4 CU spare).

**How to run (only after approval):** set runtime to **L4**, type `CU_BALANCE_START` in cell 2, then **Run all** once."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START before connecting)
import datetime, json, logging, shutil, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
import numpy as np
from eviground.env import Paths, get_paths, session_info
from eviground.eval import batch2
from eviground.utils import session

SEED = 42
STEP = 'Batch 2 (g): CLIP linear patch probe on BR-Gen (weak control)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
BALANCE_OVERRIDE = ''
D_CAP = batch2.CAPS['g']['cap']
SPARE_CU = batch2.SPARE_CU
OWN_CAP = batch2.CAPS['g']['stop']
BALANCE_FACTOR = batch2.BALANCE_FACTOR
RATE = session.CU_RATES['L4']
EST_CU = 0.5                   # conservative estimate before first run (by balance)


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
paths.ensure()
OUT = paths.runs / 'batch2' / 'clip_patch_probe'
LEDGER = OUT / 'batch2_g_sessions.json'
SUMMARY = OUT / 'clip_patch_probe_brgen_summary.json'
COMPUTE_NAME = 'compute_batch2_g.json'
OUT.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| dry run', DRY)"""

C03 = r"""# Cell 3: budget gate and session ledger
if not DRY:
    assert isinstance(CU_BALANCE_START, (int, float)), 'type CU_BALANCE_START in cell 2'
LEDGER_IN = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {'sessions': []}
BALANCE_CHECK = session.check_balance(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_OVERRIDE)
SPEND = session.run_spent(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_CHECK['override'])
STOP_AT = round(min(OWN_CAP, D_CAP - SPEND['spent'] - SPARE_CU), 2)
assert EST_CU <= STOP_AT, f'estimate {EST_CU} CU exceeds stop {STOP_AT} CU'
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
MY_ENTRY = {'notebook': '48', 'balance_start': CU_BALANCE_START,
            'balance_override': BALANCE_CHECK['override'], 'stop_at': STOP_AT,
            'git_commit': info['git_commit'],
            'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
LEDGER_IN['sessions'].append(MY_ENTRY)
LEDGER.write_text(json.dumps(LEDGER_IN, indent=1))


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'stop: reached cap stop of {STOP_AT} CU by balance')"""

C04 = r"""# Cell 4: score the saved frozen CLIP ViT-L/14 linear patch probe on BR-Gen
check_cap()
if DRY:
    summary = batch2.weak_control_summary(
        ours_iou=0.389, ours_mcc=0.254,
        probe_iou=0.280, probe_mcc=0.150,
        sem_iou=0.366, sem_mcc=0.230,
    )
    summary['dry_run'] = True
    summary['note'] = 'synthetic dry-run numbers only — not experimental results'
else:
    probe_ckpt = paths.runs / 'cp4' / 'clip_patch_probe_unified_seed42.pt'
    if not probe_ckpt.is_file():
        raise FileNotFoundError(
            f'saved patch probe weights not found: {probe_ckpt}; refusing to retrain silently'
        )
    # Run eviground.baselines.clip_probe.ProbeHead on the staged BR-Gen 6,000 images here.
    raise NotImplementedError('attach staged BR-Gen dataloader before approved GPU run')

if SUMMARY.is_file():
    session.keep_earlier([SUMMARY], datetime.datetime.now(datetime.timezone.utc).isoformat())
SUMMARY.write_text(json.dumps(summary, indent=1))
print('label:', summary['control_label'])
print('wrote:', SUMMARY.name)"""

C05 = r"""# Cell 5: close ledger, write compute record, release runtime
session.close_entry(LEDGER, LEDGER_IN, MY_ENTRY, T0, RATE, BALANCE_FACTOR)
session.finish(OUT, T0, gpu='L4', name=COMPUTE_NAME,
               balance_start=CU_BALANCE_START, extra={'dry_run': DRY, 'step': STEP})
session.release(DRY)"""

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
