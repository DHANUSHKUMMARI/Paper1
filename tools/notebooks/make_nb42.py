"""Generator for ``notebooks/42_opensdid_reports.ipynb``: Stage 3d, part 2. On a T4, the language-model reports
for the OpenSDID frozen images, from notebook 41's evidence bundles, plus the region truth the report scores
need (each region box's share inside the binarized mask; notebook 37's true regions). Plan of 30 Dec 2026
(PR #230, A1). Same cap as notebook 41: 3.5 CU from the balance before notebook 40 (Dhanush, batch 1).
Since 31 Dec 2026 the input gate and the region truth run first on a CPU runtime (notebook 42a, which writes a gate
file); this notebook checks that file and writes the reports still missing. Change notebook 42 only here, then run ``python tools/notebooks/make_nb42.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb34 import C01  # noqa: E402
from make_nb42a import FIXTURES, GATE_CHECK, GATE_WRITE, TRUTH_CELL  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/42_opensdid_reports.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}

C00 = r"""# 42 · OpenSDID confirmation, part 2: language-model reports and region truth (T4)

**Approved by Dhanush, 30 Dec 2026 (batch 1); split into two notebooks on 31 Dec 2026 (plan amendment of that day).**

**Run notebook 42a first, on a CPU runtime.** It runs the input gate and the region truth (the slow part, which needs no GPU) and writes `opensdid_reports_gate_seed42.json`. This notebook (T4) only checks that file, loads the model and writes the reports still missing.
- **Cap:** OpenSDID's **8.0 CU by balance** for notebooks 40, 41, 42a and 42 together, with **0.4 to spare**. Notebook 43's 0.34 does not count. The estimate inside the notebook is rate × 1.48.
- **Before connecting:** type `CU_BALANCE_START` in cell 2 and set the T4 runtime type, then press Run all at once: the clock starts when the runtime starts.
- **First Run all:** cell 1 installs vLLM. If it prints **"Runtime -> Restart session, then Run all"**, do exactly that, keeping `CU_BALANCE_START`.

**It refuses to start unless:**
- notebook 42a's gate file is not a dry run, and notebook 41's result, the frozen list and the tar are the ones it checked;
- the report fingerprint (bundles, model, report code) recomputed here equals the gate file's;
- each image still to report has the bundle files and evidence record the gate file recorded, and the region-truth file is the one it wrote;
- the reports saved on Drive are the ones the gate file counted.

**It writes, per image still missing:** the language-model report (Qwen2.5-7B-Instruct AWQ, temperature 0, from the evidence record only, with verifier v1, exactly as notebooks 18 and 34). A stopped run resumes on the same inputs. Each cell prints the minutes since the runtime started.

Both templates (the largest-region template and the original one) are rebuilt from the same evidence records on CPU, so the analysis scores all three report systems with the same rules (plan A1).

**Results** (send to Claude): `Paper 1/runs/opensdid/opensdid_reports_seed42.json`, the two files beside it, and `compute_opensdid_reports.json`, then the balance. Notebook 42a's files are listed in its own header."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START and D_BALANCE_START first)
import collections, datetime, hashlib, json, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
from eviground.data import opensdid, testcache
from eviground.env import get_paths, session_info
from eviground.eval import phasec, stage3d
from eviground.explain import evidence, llm, prompts, verifier
from eviground.utils import session

SEED = 42
STEP = 'Stage 3d part 2: OpenSDID language-model reports and region truth (plan of 30 Dec 2026, PR #230, A1)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
D_BALANCE_START = 33.59        # the balance before notebook 40 ran (Dhanush, 30 Dec 2026)
EXCLUDED_CU = 0.34             # notebook 43's use, which does not count against OpenSDID
D_CAP = 8.0                    # OpenSDID, by balance: notebooks 40, 41 and 42 together (Dhanush: 3.5, 4.6 on 30 Dec, 7.0 then 8.0 on 31 Dec)
SPARE_CU = 0.4                 # every notebook stops with 0.4 CU to spare
BALANCE_FACTOR = 1.48          # cautious balance CU per rate CU (notebook 39)
RATE = session.CU_RATES['T4']
EST_CU = 0.8                   # by balance (rate x 1.48): 25 min on a T4 (vLLM install and restart not measured; model 5 min and
                               # 68 reports 1.5 min as timed in the first session). The gate runs in notebook 42a (CPU)
BATCH = 128                    # as notebooks 18 and 34


def runtime_start():
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


def since_start():
    return f'[{(time.time() - T0) / 60:.1f} min since the runtime started]'


T0 = time.time() if DRY else runtime_start()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_opensdid_reports_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 33.24
    EST_CU, BATCH = 0.0, 2
paths.ensure()
CACHE = paths.runs / 'cache' / 'tests'
OUT = paths.runs / 'opensdid'
SCORING = OUT / f'opensdid_scoring_seed{SEED}.json'                     # notebook 41's result
BUNDLES = paths.runs / 'explain' / f'opensdid_unified_ctx_seed{SEED}'  # notebook 41's bundles
FROZEN_REPO = Path(REPO) / 'docs' / 'frozen' / 'opensdid_frozen_list.json'
GROUNDED_JSONL = OUT / f'opensdid_grounded_reports_seed{SEED}.jsonl'
TRUTH = OUT / f'opensdid_region_truth_seed{SEED}.json'
GATE = OUT / f'opensdid_reports_gate_seed{SEED}.json'                   # notebook 42a's
RESULT = OUT / f'opensdid_reports_seed{SEED}.json'
COMPUTE_NAME = 'compute_opensdid_reports.json'
LOCAL = paths.local_data / 'opensdid_reports'
HF_CACHE = str(paths.cache / 'hf') if DRY else '/content/hf_cache'
for d in (OUT, LOCAL, BUNDLES):
    d.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| bundles', BUNDLES, since_start())"""

_GATE_NAMES = ("'ROWS', 'RECORDS', 'LABEL_OF', 'CELL_OF', 'BAD', 'TRUE', 'SCORE', 'FROZEN', 'TAR_MAN', 'BUNDLES_SHA', "
               "'RESUME_FP', 'INPUTS', 'UIDS', 'DONE', 'TODO', 'TODO_FILES', '_files', '_stems'")


def _indent(src: str) -> str:
    return "\n".join("    " + ln if ln else ln for ln in src.splitlines())


C03 = (
    r"""# Cell 3: the cap; in the dry run, a small opensdid tar, its frozen list, bundles, notebook 41's result and
# notebook 42a's gate file (its code run here)
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'T4', f'the reports run on a T4 (float16), as notebooks 18 and 34; the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type CU_BALANCE_START (cell 2)'
SPENT = round(D_BALANCE_START - CU_BALANCE_START - EXCLUDED_CU, 2)   # OpenSDID's use so far, by balance
CAP = STOP_AT = round(D_CAP - SPENT - SPARE_CU, 2)                     # this session stops here, by balance
assert EST_CU <= STOP_AT, f'the estimate {EST_CU} CU does not fit: {STOP_AT} CU left before the stop (tell Claude)'
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
print(f'OpenSDID cap {D_CAP} CU by balance, {SPENT} spent; this session stops at {STOP_AT} (estimate {EST_CU})')


def check_cap():
    used = (time.time() - T0) / 3600 * RATE * BALANCE_FACTOR
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'stop: about {used:.2f} CU used by balance, the stop is {STOP_AT}; '
                           'written reports are kept and resume (tell Claude)')
    return used


if DRY:
"""
    + _indent(FIXTURES) + "\n" + _indent(GATE_CHECK) + "\n" + _indent(TRUTH_CELL) + "\n" + _indent(GATE_WRITE)
    + "\n    for _n in (" + _GATE_NAMES + "):   # the T4 part reads only the gate file\n"
    + "        globals().pop(_n, None)\n"
    + r"""PREFLIGHT = session.preflight(
    {'notebook': '42 OpenSDID reports', 'model': llm.QWEN25_AWQ, 'result file': RESULT, 'cap this session (CU)': CAP},
    paths={'notebook 42a gate file': GATE, 'notebook 41 result': SCORING, 'notebook 41 bundles': BUNDLES,
           'frozen list (committed)': FROZEN_REPO},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)
print(since_start())"""
)

C04 = r"""# Cell 4: notebook 42a's gate file, checked against notebook 41's result, the committed list, the report code,
# the bundle files and evidence records of the images still to report, and the region-truth file
GATE_J = json.loads(GATE.read_text())
assert DRY or not GATE_J['dry_run'], 'notebook 42a gate file is a dry run: run notebook 42a (CPU) first'
SCORE = json.loads(SCORING.read_text())
FROZEN = json.loads(FROZEN_REPO.read_text())
INPUTS = dict(GATE_J['inputs'])
assert INPUTS['scoring_result_sha256'] == testcache.sha256_file(SCORING), "notebook 41's result changed after notebook 42a: rerun 42a"
assert INPUTS['frozen_list_sha256'] == FROZEN['list_sha256'] == SCORE['inputs']['frozen_list_sha256'], 'another frozen list: stop'
assert INPUTS['opensdid_tar_sha256'] == SCORE['inputs']['opensdid_tar_sha256'] == FROZEN['tar']['tar_sha256'], 'another tar: stop'
BUNDLES_SHA = INPUTS['bundles_sha256']
REPORT_CODE = ('src/eviground/explain/prompts.py', 'src/eviground/explain/verifier.py', 'src/eviground/explain/llm.py',
               'src/eviground/explain/variants.py')
RESUME_FP = hashlib.sha256(json.dumps({'bundles': BUNDLES_SHA, 'model': list(llm.QWEN25_AWQ),
                                       'code': phasec.code_tree(REPO, REPORT_CODE)}, sort_keys=True).encode()).hexdigest()
assert RESUME_FP == INPUTS['report_fingerprint'], 'the model or report code changed after notebook 42a: stop (tell Claude)'
UIDS, LABEL_OF, CELL_OF = GATE_J['uids'], GATE_J['label_of'], GATE_J['cell_of']
assert len(UIDS) == len(set(UIDS)) == INPUTS['images'] == SCORE['inputs']['images'] == len(LABEL_OF)
GATE_TODO, RECORDS = GATE_J['todo'], GATE_J['records']
assert set(RECORDS) == set(GATE_TODO) <= set(UIDS) and len(GATE_J['todo_bundle_files']) == 3 * len(GATE_TODO)
for _name, _sha in GATE_J['todo_bundle_files'].items():
    assert testcache.sha256_file(BUNDLES / _name) == _sha, f'{_name} changed after notebook 42a: stop'
for _u in GATE_TODO:
    _ev = evidence.load_bundle(BUNDLES, _u)['evidence']
    assert json.dumps(_ev, sort_keys=True, default=str) == json.dumps(RECORDS[_u], sort_keys=True, default=str), _u
assert testcache.sha256_file(TRUTH) == GATE_J['files']['region_truth']['sha256'], 'the region truth changed after notebook 42a: stop'
_truth = json.loads(TRUTH.read_text())
assert _truth['inputs']['bundles_sha256'] == BUNDLES_SHA
TRUE = _truth['images']
INPUTS['gate'] = {'file': GATE.name, 'sha256': testcache.sha256_file(GATE)}
print(f"gate file verified: {len(UIDS)} images, {GATE_J['reports_saved']} reports saved, {len(GATE_TODO)} to write:",
      GATE_J['todo_by_cell_generator'], since_start())"""

C06 = r"""# Cell 5: language-model reports (Qwen2.5-7B AWQ, evidence JSON only) with verifier v1; first pass and final kept.
# Resumes on the same inputs only; writes exactly the reports notebook 42a found missing.
def saved_reports():
    saved = [json.loads(l) for l in GROUNDED_JSONL.read_text().splitlines() if l.strip()] if GROUNDED_JSONL.is_file() else []
    other = sorted(r['uid'] for r in saved if r.get('fingerprint') != RESUME_FP)
    if other:
        raise RuntimeError(f'{len(other)} saved reports were made from other bundles, model or report code '
                           f'(e.g. {other[0]}): move {GROUNDED_JSONL.name} aside and rerun')
    return saved


done = {r['uid'] for r in saved_reports()}
todo = [u for u in UIDS if u not in done]
assert set(todo) <= set(GATE_TODO), 'reports are missing that notebook 42a counted as saved: stop (tell Claude)'
print(f'grounded: {len(done)} done earlier, {len(todo)} to go', since_start())
t = time.time()
if todo:
    check_cap()
    LM = llm.MockLLM({1: 'bad_number'}) if DRY else llm.VLLMBackend(llm.QWEN25_AWQ, download_dir=HF_CACHE)
    SMOKE = [prompts.parse_report(x)['verdict'] for x in LM.generate([prompts.grounded_prompt(RECORDS[u]) for u in todo[:4]])]
    print('smoke test (grounded):', SMOKE, since_start())
    if DRY:
        LM = llm.MockLLM({1: 'bad_number'})
    with open(GROUNDED_JSONL, 'a') as fh:
        for i in range(0, len(todo), BATCH):
            check_cap()
            chunk = [(u, RECORDS[u]) for u in todo[i:i + BATCH]]
            for r in verifier.run_grounded(LM, chunk):
                fh.write(json.dumps({**r, 'fingerprint': RESUME_FP}, default=str) + '\n')
            fh.flush()
            print(f'  {min(i + BATCH, len(todo))}/{len(todo)} | {(time.time() - t) / 60:.1f} min')
    if not DRY:
        LM.close()
GROUNDED = {r['uid']: r for r in (json.loads(l) for l in GROUNDED_JSONL.read_text().splitlines() if l.strip())}
assert set(GROUNDED) == set(UIDS), 'grounded reports are incomplete'
REPORTS_MIN = round((time.time() - t) / 60, 2)
FIRST = verifier.first_pass_metrics(GROUNDED.values())
VERDICTS = dict(collections.Counter((LABEL_OF[u], (GROUNDED[u]['final_report'] or {}).get('verdict')) for u in UIDS))
N_RETRIED = sum(1 for u in UIDS if GROUNDED[u].get('retries', 0))
print(f"first pass: {FIRST['claims']} claims | retried {N_RETRIED} | verdicts {VERDICTS}", since_start())"""

C07 = r"""# Cell 6: the result file, the compute record (balance), release. The scores are computed on CPU by the analysis.
RESULT.write_text(json.dumps({
    'step': STEP, 'dry_run': DRY, 'seed': SEED, 'model': list(llm.QWEN25_AWQ),
    'hardware': {'gpu': GPU or 'cpu', 'dtype': 'float16 (vLLM on the T4), as notebooks 18 and 34'},
    'inputs': INPUTS, 'first_pass': FIRST, 'verdicts_final': {f'{k[0]} -> {k[1]}': v for k, v in VERDICTS.items()},
    'reports_retried': N_RETRIED, 'minutes': REPORTS_MIN,
    'files': {'reports': {'file': GROUNDED_JSONL.name, 'sha256': testcache.sha256_file(GROUNDED_JSONL)},
              'region_truth': {'file': TRUTH.name, 'sha256': testcache.sha256_file(TRUTH)}},
    'session': info, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')},
    indent=1, default=str))
print('saved', RESULT)
COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'd_cap_cu': D_CAP,
                                'd_balance_start': D_BALANCE_START, 'excluded_cu': EXCLUDED_CU, 'spent_before_cu': SPENT,
                                'stop_at_cu': STOP_AT, 'balance_factor': BALANCE_FACTOR})
if DRY:
    assert len(GROUNDED) == 6 and len(TRUE) == 2 and N_RETRIED >= 1
    assert all(t['sizes'] == [24 * 32, 10 * 20] and t['small'] == 0 for t in TRUE.values()), TRUE
    assert all(r['fingerprint'] == RESUME_FP for r in GROUNDED.values())
    _lines = GROUNDED_JSONL.read_text()   # a report from another input must stop a resume
    GROUNDED_JSONL.write_text(_lines.replace(RESUME_FP, '0' * 64, 1))
    _caught = None
    try:
        saved_reports()
    except RuntimeError as e:
        _caught = str(e)
    GROUNDED_JSONL.write_text(_lines)
    if _caught is None:
        raise RuntimeError('a report from another input was not caught')
    print('dry run, a report from another input is caught:', _caught[:50])
if not DRY:
    from google.colab import drive as _drive
    _drive.flush_and_unmount()
print(since_start())
RELEASED = session.release(DRY)"""

CELLS = [
    md("c00", C00),
    code("c01", C01),
    code("c02", C02),
    code("c03", C03),
    code("c04", C04),
    code("c06", C06),
    code("c07", C07),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=META))
