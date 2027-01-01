"""Generator for ``notebooks/49_batch2_qwen3vl.ipynb``: Batch 2 item e
(ANALYSIS_PLAN, 1 Jan 2027, post hoc; NOT YET APPROVED for GPU).

Qwen3-VL-8B-Instruct on the frozen 486-image MLLM subset in all three conditions:
``image_only``, ``image_verdict``, ``image_full_record``. Times the first 20 images and
stops early if projected balance CU exceeds ``STOP_AT``. Executes image by image so any
partial run remains 100% paired. Cap 6.0 CU by balance, stop at 5.6 CU.
Change notebook 49 only here, then run ``python tools/notebooks/make_nb49.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/49_batch2_qwen3vl.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}

C00 = r"""# 49 · Batch 2 (e): Qwen3-VL-8B baseline (Kaggle 2×T4 / 1×T4 / Colab T4)

**Plan:** ANALYSIS_PLAN, "1 Jan 2027 — Batch 2 plan" + "Kaggle T4 execution update" (**post hoc**).

**Runtime:** **Kaggle 2×T4 (32 GB, `float16`, preferred)** or **1×T4 (16 GB, `bitsandbytes` 4-bit NF4 fallback)** (`0.0` Colab CU; wall-clock cap **8.0 h**). Tesla T4 (`sm_75`) has no native bf16, so exact dtype/quantization is recorded in every output JSON.

**Key guarantees:**
1. **Timing gate:** times all 3 conditions on the first **20 images** and stops immediately if projected time/CU exceeds `WALL_CAP_H` / `STOP_AT`.
2. **Image-by-image pairing:** runs `image_only`, `image_verdict` and `image_full_record` for image `i` before moving to `i + 1`, appending to `qwen3vl_records.jsonl` after every image. Any cap stop leaves a **100% paired** prefix.
3. **Exact box-filtering rule:** scores both the main-table rule (`edited_region` + untyped with valid box) and the all-boxes row.

**On Kaggle:** select Accelerator = **GPU T4 × 2** (recommended), enable Internet (for Hugging Face download) or attach weights, and download outputs from `/kaggle/working/Paper1_batch2/qwen3vl/`."""

C02 = r"""# Cell 2: settings + Google Drive import/mount (auto-detects Kaggle 2xT4 / 1xT4 vs Colab T4 vs dry run)
import datetime, json, logging, shutil, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
from eviground.env import Paths, get_paths, session_info
from eviground.eval import batch2
from eviground.utils import session

try:
    import torch
    N_GPUS = 0 if DRY else torch.cuda.device_count()
except Exception:
    N_GPUS = 0

SEED = 42
STEP = 'Batch 2 (e): Qwen3-VL-8B on the 486-image MLLM subset (3 paired conditions)'
PLATFORM = batch2.detect_platform()
WALL_CAP_H = batch2.KAGGLE_WALL_CAPS_H['e']
QWEN_CFG = batch2.kaggle_t4_qwen_config(N_GPUS)
DRIVE_IDS = {
    'p6_images.tar': '1TNfKNgoONU-_63dUOekwCtcngQBEPOeZ',
    'p6_images_manifest.json': '1oGE8-K-40V9yzLiF5NFhF1Y59nvDiAVU',
    'batch2_runs_folder': '1M4PHTMkofujmq_sZXZZ0-OQY5CiwNObd',
}
if not DRY and PLATFORM == 'colab':
    from google.colab import drive
    drive.mount('/content/drive')
CU_BALANCE_START = None        # Colab only: the balance Colab shows now (ignored on Kaggle)
BALANCE_OVERRIDE = ''
D_CAP = batch2.CAPS['e']['cap']
SPARE_CU = batch2.SPARE_CU
OWN_CAP = batch2.CAPS['e']['stop']
BALANCE_FACTOR = batch2.BALANCE_FACTOR
RATE = 0.0 if PLATFORM == 'kaggle' else session.CU_RATES['T4']
EST_CU = 0.0 if PLATFORM == 'kaggle' else 3.0
MODEL_ID = batch2.QWEN3VL_MODEL_ID
CONDITIONS = batch2.QWEN3VL_CONDITIONS
TIMING_N = batch2.QWEN3VL_TIMING_N


def runtime_start():
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


T0 = time.time() if DRY else runtime_start()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    _dry = Path(tempfile.gettempdir()) / 'eviground_batch2_e_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 21.73
    EST_CU = 0.0
    OUT = paths.runs / 'batch2' / 'qwen3vl'
else:
    if PLATFORM == 'colab':
        paths.ensure()
    OUT = batch2.resolve_batch2_out('qwen3vl', platform=PLATFORM, base=paths.runs)
LEDGER = OUT / 'batch2_e_sessions.json'
RECORDS = OUT / 'qwen3vl_records.jsonl'
TIMING = OUT / 'qwen3vl_timing.json'
SUMMARY = OUT / 'qwen3vl_summary.json'
COMPUTE_NAME = 'compute_batch2_e.json'
OUT.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| platform', PLATFORM, '| n_gpus', N_GPUS,
      '| cfg', QWEN_CFG['quantization'], '| dry run', DRY)"""

C03 = r"""# Cell 3: budget / wall-clock gate and session ledger
if PLATFORM == 'kaggle' or DRY:
    STOP_AT = 0.0
    DEADLINE = T0 + WALL_CAP_H * 3600
    LEDGER_IN = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {'sessions': []}
    MY_ENTRY = {'notebook': '49', 'platform': PLATFORM, 'wall_cap_h': WALL_CAP_H,
                'n_gpus': N_GPUS, 'qwen_cfg': QWEN_CFG, 'colab_cu_used': 0.0,
                'git_commit': info['git_commit'],
                'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
else:
    assert isinstance(CU_BALANCE_START, (int, float)), 'type CU_BALANCE_START in cell 2'
    LEDGER_IN = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {'sessions': []}
    BALANCE_CHECK = session.check_balance(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_OVERRIDE)
    SPEND = session.run_spent(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_CHECK['override'])
    STOP_AT = round(min(OWN_CAP, D_CAP - SPEND['spent'] - SPARE_CU), 2)
    assert EST_CU <= STOP_AT, f'estimate {EST_CU} CU exceeds stop {STOP_AT} CU'
    DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
    MY_ENTRY = {'notebook': '49', 'platform': PLATFORM, 'balance_start': CU_BALANCE_START,
                'balance_override': BALANCE_CHECK['override'], 'stop_at': STOP_AT,
                'n_gpus': N_GPUS, 'qwen_cfg': QWEN_CFG, 'git_commit': info['git_commit'],
                'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
LEDGER_IN['sessions'].append(MY_ENTRY)
LEDGER.write_text(json.dumps(LEDGER_IN, indent=1))


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError('stop: reached notebook 49 wall-clock / CU cap')"""

C04 = r"""# Cell 4: timing gate (first 20 images) + paired image-by-image execution
check_cap()
if DRY:
    uids = batch2.paired_order([f'mllm_{i:03d}' for i in range(6)])
    t_start = time.time()
    records = []
    for uid in uids:
        verdict = {'label_pred': 'edited', 'p_real': 0.1, 'p_generated': 0.05, 'p_edited': 0.85}
        ev = {'verdict': 'edited', 'items': [{'id': 'E1', 'score': 0.8}]}
        for cond in CONDITIONS:
            prompt = batch2.build_qwen3vl_prompt(cond, verdict=verdict, evidence_record=ev)
            rec = {
                'uid': uid,
                'condition': cond,
                'prompt_chars': len(prompt),
                'verdict': 'edited',
                'claims': [{'type': 'edited_region', 'text': 'dry', 'box': [0.1, 0.1, 0.5, 0.5]}],
            }
            records.append(rec)
    timing = batch2.cap_check_timing(
        max(time.time() - t_start, 0.01), len(uids), 486, max(RATE, 0.001),
        max(STOP_AT, 1.0)
    )
    RECORDS.write_text('\n'.join(json.dumps(r) for r in records) + '\n')
else:
    raise NotImplementedError(
        f'load {MODEL_ID} with config {QWEN_CFG} (record exact revision SHA) and run the '
        'frozen 486-image MLLM subset image-by-image'
    )

TIMING.write_text(json.dumps(timing, indent=1))
complete_uids, dropped = batch2.paired_prefix(records, CONDITIONS)
summary = {
    'model_id': MODEL_ID,
    'platform': PLATFORM,
    'n_gpus': N_GPUS,
    'qwen_cfg': QWEN_CFG,
    'conditions': list(CONDITIONS),
    'complete_paired_images': len(complete_uids),
    'partial_dropped': dropped,
    'timing_gate': timing,
    'dry_run': DRY,
}
SUMMARY.write_text(json.dumps(summary, indent=1))
print('paired complete:', len(complete_uids), '| partial dropped:', dropped)
print('timing fits cap:', timing['fits'])"""

C05 = r"""# Cell 5: close ledger, write compute record, release runtime
session.close_entry(LEDGER, LEDGER_IN, MY_ENTRY, T0, RATE, BALANCE_FACTOR)
session.finish(OUT, T0, gpu='T4', name=COMPUTE_NAME,
               balance_start=CU_BALANCE_START,
               extra={'dry_run': DRY, 'step': STEP, 'platform': PLATFORM, 'qwen_cfg': QWEN_CFG})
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
