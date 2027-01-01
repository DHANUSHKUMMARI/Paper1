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
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 49 · Batch 2 (e): Qwen3-VL-8B baseline (3 conditions, paired image by image)

**Plan:** ANALYSIS_PLAN, "1 Jan 2027 — Batch 2 plan" (**post hoc; NOT YET APPROVED for GPU**).

**Proposed cap:** **6.0 CU by balance**, **stop at 5.6 CU** (0.4 CU spare).

**Key guarantees:**
1. **Timing gate:** times all 3 conditions on the first **20 images** and stops immediately if projected balance CU exceeds `STOP_AT`.
2. **Image-by-image pairing:** runs `image_only`, `image_verdict` and `image_full_record` for image `i` before moving to `i + 1`, appending to `qwen3vl_records.jsonl` after every image. Any cap stop leaves a **100% paired** prefix.
3. **Exact box-filtering rule:** scores both the main-table rule (`edited_region` + untyped with valid box) and the all-boxes row.

**How to run (only after approval):** set runtime to **L4**, type `CU_BALANCE_START` in cell 2, then **Run all** once."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START before connecting)
import datetime, json, logging, shutil, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
from eviground.env import Paths, get_paths, session_info
from eviground.eval import batch2
from eviground.utils import session

SEED = 42
STEP = 'Batch 2 (e): Qwen3-VL-8B on the 486-image MLLM subset (3 paired conditions)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
BALANCE_OVERRIDE = ''
D_CAP = batch2.CAPS['e']['cap']
SPARE_CU = batch2.SPARE_CU
OWN_CAP = batch2.CAPS['e']['stop']
BALANCE_FACTOR = batch2.BALANCE_FACTOR
RATE = session.CU_RATES['L4']
EST_CU = 3.5                   # preliminary; timing gate on first 20 images decides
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
paths.ensure()
OUT = paths.runs / 'batch2' / 'qwen3vl'
LEDGER = OUT / 'batch2_e_sessions.json'
RECORDS = OUT / 'qwen3vl_records.jsonl'
TIMING = OUT / 'qwen3vl_timing.json'
SUMMARY = OUT / 'qwen3vl_summary.json'
COMPUTE_NAME = 'compute_batch2_e.json'
OUT.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| model', MODEL_ID, '| dry run', DRY)"""

C03 = r"""# Cell 3: budget gate and session ledger
if not DRY:
    assert isinstance(CU_BALANCE_START, (int, float)), 'type CU_BALANCE_START in cell 2'
LEDGER_IN = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {'sessions': []}
BALANCE_CHECK = session.check_balance(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_OVERRIDE)
SPEND = session.run_spent(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_CHECK['override'])
STOP_AT = round(min(OWN_CAP, D_CAP - SPEND['spent'] - SPARE_CU), 2)
assert EST_CU <= STOP_AT, f'estimate {EST_CU} CU exceeds stop {STOP_AT} CU'
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
MY_ENTRY = {'notebook': '49', 'balance_start': CU_BALANCE_START,
            'balance_override': BALANCE_CHECK['override'], 'stop_at': STOP_AT,
            'git_commit': info['git_commit'],
            'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
LEDGER_IN['sessions'].append(MY_ENTRY)
LEDGER.write_text(json.dumps(LEDGER_IN, indent=1))


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'stop: reached cap stop of {STOP_AT} CU by balance')"""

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
        max(time.time() - t_start, 0.01), len(uids), 486, RATE, STOP_AT
    )
    RECORDS.write_text('\n'.join(json.dumps(r) for r in records) + '\n')
else:
    raise NotImplementedError(
        'load Qwen/Qwen3-VL-8B-Instruct (record exact revision SHA) and run the frozen 486-image '
        'MLLM subset image-by-image after approval'
    )

TIMING.write_text(json.dumps(timing, indent=1))
complete_uids, dropped = batch2.paired_prefix(records, CONDITIONS)
summary = {
    'model_id': MODEL_ID,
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
