"""Generator for ``notebooks/42a_opensdid_reports_gate.ipynb``: Stage 3d, part 2a, on a CPU runtime. The input
gate of notebook 42 (notebook 41's list and tar, each image against the frozen list, a bundle per image whose
regions are reproduced from its image) and the region truth, moved off the T4 (plan amendment of 31 Dec 2026):
this part needs no GPU, and on the T4 it took 51 minutes in one session and over 70 in the next. It writes a
gate file that notebook 42 (T4) checks before writing the reports still missing.
Change notebook 42a only here, then run ``python tools/notebooks/make_nb42a.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01  # noqa: E402  (clone / install, no vLLM)
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/42a_opensdid_reports_gate.ipynb"

C00 = r"""# 42a · OpenSDID reports, part 1 of 2: the input gate and the region truth (CPU runtime)

**Run on a CPU runtime** (0.08 CU/h): Runtime → Change runtime type → **CPU**. It refuses a GPU runtime.

**Why a separate notebook** (plan amendment of 31 Dec 2026): notebook 42's reports stopped twice at the cap. The slow part is this gate, which needs no GPU: it took 51 minutes on the T4 in one session and over 70 in the next. Here it costs about 0.1–0.2 CU. Notebook 42 (T4) then only loads the model and writes the reports still missing.

**What it checks and writes** (the same code as notebook 42's gate before the split):
1. Notebook 41's result, frozen list and tar; each image against the committed frozen list.
2. A bundle per image whose stored region values are reproduced from its image; the hash of all bundle files.
3. **The region truth** of every partial fake (numbers only, no pixel), as before.
4. **The reports already saved** in `opensdid_grounded_reports_seed42.jsonl`, each with this run's fingerprint (bundles, model, report code). A report with another fingerprint stops the notebook.
5. **The gate file** `opensdid_reports_gate_seed42.json`: the verified inputs, the fingerprint, each image's class, the evidence record and bundle-file hashes of each image still without a report, and the region-truth hash.

**Cap:** OpenSDID's 8.0 CU by balance (notebooks 40–42 together), 0.4 to spare; this notebook also stops itself at 0.4 CU by balance (rate × 1.48).

**Before connecting:** type `CU_BALANCE_START` in cell 2 and set the CPU runtime type, then press Run all at once: the clock starts when the runtime starts.

**Results** (send to Claude): `Paper 1/runs/opensdid/opensdid_reports_gate_seed42.json`, `compute_opensdid_reports_gate.json`, then the balance."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
import collections, datetime, hashlib, json, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
from eviground.data import opensdid, testcache
from eviground.env import get_paths, session_info
from eviground.eval import phasec, stage3d
from eviground.explain import evidence, llm
from eviground.utils import session

SEED = 42
STEP = ('Stage 3d part 2a: the input gate and region truth of the OpenSDID reports on a CPU runtime '
        '(plan of 30 Dec 2026, PR #230, A1; split from notebook 42 on 31 Dec 2026)')
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
D_BALANCE_START = 33.59        # the balance before notebook 40 ran (Dhanush, 30 Dec 2026)
EXCLUDED_CU = 0.34             # notebook 43's use, which does not count against OpenSDID
D_CAP = 8.0                    # OpenSDID, by balance: notebooks 40, 41, 42a and 42 together (Dhanush, 31 Dec 2026)
SPARE_CU = 0.4                 # every notebook stops with 0.4 CU to spare
GATE_CAP_CU = 0.4              # this notebook stops itself here as well, by balance (3.4 h on a CPU runtime)
BALANCE_FACTOR = 1.48          # cautious balance CU per rate CU (notebook 39)
RATE = session.CU_RATES['cpu']
EST_CU = 0.3                   # by balance (rate x 1.48): 2.5 h on a CPU runtime; the gate took 51 and over 70 min on a T4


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
    _dry = Path(tempfile.gettempdir()) / 'eviground_opensdid_gate_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 33.24
    EST_CU = 0.0
paths.ensure()
CACHE = paths.runs / 'cache' / 'tests'
OUT = paths.runs / 'opensdid'
SCORING = OUT / f'opensdid_scoring_seed{SEED}.json'                     # notebook 41's result
BUNDLES = paths.runs / 'explain' / f'opensdid_unified_ctx_seed{SEED}'  # notebook 41's bundles
FROZEN_REPO = Path(REPO) / 'docs' / 'frozen' / 'opensdid_frozen_list.json'
GROUNDED_JSONL = OUT / f'opensdid_grounded_reports_seed{SEED}.jsonl'
TRUTH = OUT / f'opensdid_region_truth_seed{SEED}.json'
GATE = OUT / f'opensdid_reports_gate_seed{SEED}.json'
COMPUTE_NAME = 'compute_opensdid_reports_gate.json'
LOCAL = paths.local_data / 'opensdid_reports'
for d in (OUT, LOCAL, BUNDLES):
    d.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| bundles', BUNDLES, since_start())"""

# the dry-run inputs: a small opensdid tar, its frozen list, bundles and notebook 41's result (shared with
# notebook 42, whose dry run builds the same inputs and runs this gate)
FIXTURES = r"""rng = np.random.default_rng(0)
src = LOCAL / 'fake'
src.mkdir(parents=True, exist_ok=True)
_items, _rows = [], []
for k, (cell, gen) in enumerate([(c, g) for g in ('sd15', 'flux') for c in opensdid.QUOTAS]):
    key = f"{cell.split('/')[0]}/{gen}/{cell.split('/')[1]}/{k:03d}.png"
    img = rng.integers(0, 56, (96, 128, 3), dtype=np.uint8)
    ip = src / f'{k}.png'; Image.fromarray(img).save(ip)
    row = {'uid': key, 'path': str(ip)}
    it = {'key': key, 'generator': gen, 'cell': cell, 'cluster': f'{k:03d}', 'image_sha256': testcache.sha256_file(ip)}
    prob = np.zeros(img.shape[:2], np.float32)
    probs = {'real': 0.9, 'generated': 0.05, 'edited': 0.05}
    if cell == opensdid.PARTIAL_FAKE:
        m = np.zeros(img.shape[:2], np.uint8); m[24:48, 32:64] = 255; m[80:90, 100:120] = 200
        mp = src / f'{k}_mask.png'; Image.fromarray(m, 'L').save(mp)
        row['mask_path'] = str(mp); it['mask_sha256'] = testcache.sha256_file(mp)
        prob[24:48, 32:64] = 0.9
        probs = {'real': 0.1, 'generated': 0.05, 'edited': 0.85}
    rec, rles = evidence.evidence_record(probs, 0.5, prob, prob, img)
    evidence.save_bundle(BUNDLES, key, rec, rles, {'decoder': prob}, probs, 0.5)
    _rows.append(row); _items.append(it)
_b = LOCAL / 'build'
_tar = testcache.publish(testcache.build(_rows, 'opensdid', _b), _b, CACHE, seed=SEED)
FROZEN_REPO = LOCAL / 'repo_frozen_list.json'
FROZEN_REPO.write_text(json.dumps({'items': _items, 'list_sha256': opensdid.list_sha256(_items),
                                   'tar': {'name': 'opensdid', 'tar_sha256': _tar['tar_sha256']}}))
SCORING.write_text(json.dumps({'dry_run': True, 'status': {'ours_bf16': 'done', 'bundles': 'done (6 written in this session)'},
                               'inputs': {'frozen_list_sha256': opensdid.list_sha256(_items),
                                          'opensdid_tar_sha256': _tar['tar_sha256'], 'images': len(_rows)}}))"""

C03 = (
    "# Cell 3: in the dry run, a small opensdid tar, its frozen list, bundles and notebook 41's result; then the cap\n"
    "if DRY:\n"
    + "\n".join("    " + ln if ln else ln for ln in FIXTURES.splitlines())
    + r"""
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'cpu', f'this part needs no GPU: Runtime -> Change runtime type -> CPU (the runtime has {GPU})'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type CU_BALANCE_START (cell 2)'
SPENT = round(D_BALANCE_START - CU_BALANCE_START - EXCLUDED_CU, 2)   # OpenSDID's use so far, by balance
STOP_AT = round(min(GATE_CAP_CU, D_CAP - SPENT - SPARE_CU), 2)        # this session stops here, by balance
CAP = STOP_AT
assert EST_CU <= STOP_AT, f'the estimate {EST_CU} CU does not fit: {STOP_AT} CU left before the stop (tell Claude)'
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
print(f'OpenSDID cap {D_CAP} CU by balance, {SPENT} spent; this session stops at {STOP_AT} (estimate {EST_CU})', since_start())


def check_cap():
    used = (time.time() - T0) / 3600 * RATE * BALANCE_FACTOR
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'stop: about {used:.2f} CU used by balance, the stop is {STOP_AT} (tell Claude)')
    return used


PREFLIGHT = session.preflight(
    {'notebook': '42a OpenSDID reports gate (CPU)', 'result file': GATE, 'cap this session (CU)': CAP},
    paths={'notebook 41 result': SCORING, 'notebook 41 bundles': BUNDLES, 'frozen list (committed)': FROZEN_REPO},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)"""
)

# the gate: unchanged from notebook 42's cell 4 before the split (shared with notebook 42's dry run)
GATE_CHECK = r"""SCORE = json.loads(SCORING.read_text())
assert DRY or not SCORE.get('dry_run'), 'notebook 41 result is a dry run: stop'
assert SCORE['status']['ours_bf16'] == 'done' and str(SCORE['status']['bundles']).startswith('done'), \
    f"notebook 41 did not finish its bf16 scores and bundles ({SCORE['status']}): stop"
FROZEN = json.loads(FROZEN_REPO.read_text())
assert SCORE['inputs']['frozen_list_sha256'] == FROZEN['list_sha256'], 'notebook 41 scored another frozen list: stop'
assert testcache.is_ready(CACHE, 'opensdid'), 'opensdid: no verified tar on Drive'
TAR_MAN = json.loads(testcache.paths(CACHE, 'opensdid')[1].read_text())
assert TAR_MAN['tar_sha256'] == SCORE['inputs']['opensdid_tar_sha256'] == FROZEN['tar']['tar_sha256'], \
    'the tar is not the one notebook 41 scored: stop'
ROWS = stage3d.check_staged(testcache.stage(CACHE, 'opensdid', LOCAL / 'tar'), FROZEN)
assert len(ROWS) == SCORE['inputs']['images'], (len(ROWS), SCORE['inputs']['images'])
sys.path.insert(0, REPO)   # reporting.claimflow: notebook 29's check that a bundle's regions match its image
from reporting import claimflow
RECORDS, LABEL_OF, CELL_OF, MASKS, BAD = {}, {}, {}, {}, []
for r in ROWS:
    check_cap()
    b = evidence.load_bundle(BUNDLES, r['uid'])
    item = stage3d.opensdid_item(r)   # the mask binarized at > 127
    BAD += claimflow.region_mismatches(r['uid'], b['evidence'], b['regions'], item.image)
    RECORDS[r['uid']], LABEL_OF[r['uid']], CELL_OF[r['uid']] = b['evidence'], r['label'], r['cell']
    assert (item.mask is None) == (r['label'] != 'edited'), r['uid']
    if item.mask is not None:
        MASKS[r['uid']] = item.mask
assert not BAD, f'{len(BAD)} stored region values not reproduced from their images: stop ({BAD[:2]})'
_stems = {evidence._stem(r['uid']) for r in ROWS}
_files = sorted((p for p in BUNDLES.iterdir() if p.name.split('.')[0] in _stems), key=lambda q: q.name)
assert len(_files) == 3 * len(ROWS), f'{len(_files)} bundle files for {len(ROWS)} images'
BUNDLES_SHA = hashlib.sha256(''.join(f'{p.name} {testcache.sha256_file(p)}\n' for p in _files).encode()).hexdigest()
REPORT_CODE = ('src/eviground/explain/prompts.py', 'src/eviground/explain/verifier.py', 'src/eviground/explain/llm.py',
               'src/eviground/explain/variants.py')
RESUME_FP = hashlib.sha256(json.dumps({'bundles': BUNDLES_SHA, 'model': list(llm.QWEN25_AWQ),
                                       'code': phasec.code_tree(REPO, REPORT_CODE)}, sort_keys=True).encode()).hexdigest()
INPUTS = {'frozen_list_sha256': FROZEN['list_sha256'], 'opensdid_tar_sha256': TAR_MAN['tar_sha256'], 'images': len(ROWS),
          'by_label': dict(collections.Counter(LABEL_OF.values())), 'bundles_sha256': BUNDLES_SHA,
          'bundle_files': len(_files), 'scoring_result_sha256': testcache.sha256_file(SCORING),
          'report_fingerprint': RESUME_FP}
print('inputs verified:', {k: (v[:16] if isinstance(v, str) and len(v) == 64 else v) for k, v in INPUTS.items()})"""

# the region truth: unchanged from notebook 42's cell 5 before the split
TRUTH_CELL = r"""TRUE = {}
for u, m in MASKS.items():
    TRUE[u] = stage3d.true_regions(m, RECORDS[u].get('regions', []))
del MASKS
TRUTH.write_text(json.dumps({'rule': {'mask': '> 127', 'min_share': stage3d.MIN_SHARE, 'connectivity': 8,
                                      'box_share': 'verifier.box_inside_fraction (whole box)'},
                             'inputs': {'bundles_sha256': BUNDLES_SHA, 'frozen_list_sha256': FROZEN['list_sha256']},
                             'images': TRUE}, indent=0))
print('partial fakes', len(TRUE), '| true regions', sum(len(t['sizes']) for t in TRUE.values()),
      '| small components', sum(t['small'] for t in TRUE.values()), '| saved', TRUTH.name)"""

# the gate file notebook 42 (T4) checks
GATE_WRITE = r"""def saved_reports():
    saved = [json.loads(l) for l in GROUNDED_JSONL.read_text().splitlines() if l.strip()] if GROUNDED_JSONL.is_file() else []
    other = sorted(r['uid'] for r in saved if r.get('fingerprint') != RESUME_FP)
    if other:
        raise RuntimeError(f'{len(other)} saved reports were made from other bundles, model or report code '
                           f'(e.g. {other[0]}): stop (tell Claude)')
    return saved


UIDS = [r['uid'] for r in ROWS]
DONE = {r['uid'] for r in saved_reports()}
assert DONE <= set(UIDS), f'{len(DONE - set(UIDS))} saved reports are for images outside the frozen list: stop'
TODO = [u for u in UIDS if u not in DONE]
_todo_stems = {evidence._stem(u) for u in TODO}
TODO_FILES = {p.name: testcache.sha256_file(p) for p in _files if p.name.split('.')[0] in _todo_stems}
assert len(TODO_FILES) == 3 * len(TODO), (len(TODO_FILES), len(TODO))
_gen = {r['uid']: r['generator'] for r in ROWS}
GATE.write_text(json.dumps({
    'step': STEP, 'dry_run': DRY, 'seed': SEED, 'inputs': INPUTS, 'uids': UIDS, 'label_of': LABEL_OF, 'cell_of': CELL_OF,
    'reports_saved': len(DONE), 'todo': TODO, 'todo_by_cell_generator': dict(collections.Counter(f'{CELL_OF[u]} {_gen[u]}' for u in TODO)),
    'records': {u: RECORDS[u] for u in TODO}, 'todo_bundle_files': TODO_FILES,
    'files': {'region_truth': {'file': TRUTH.name, 'sha256': testcache.sha256_file(TRUTH)}},
    'git_commit': info['git_commit'], 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')},
    indent=0, default=str))
print(f'reports saved {len(DONE)} | still to write {len(TODO)}:',
      dict(collections.Counter(f'{CELL_OF[u]} {_gen[u]}' for u in TODO)), '| saved', GATE.name)"""

C04 = (
    "# Cell 4: the input gate: notebook 41's list and tar, each image against the list, a bundle per image whose regions\n"
    "# are reproduced from its image (notebook 42's gate before the split, unchanged)\n"
    + GATE_CHECK
    + "\nprint(since_start())"
)
C05 = (
    "# Cell 5: the region truth of every partial fake (numbers only; notebook 37's definitions)\n"
    + TRUTH_CELL
    + "\nprint(since_start())"
)
C06 = r"""# Cell 6: in the dry run only, two reports already saved under this run's fingerprint (as a stopped session leaves them)
if DRY:
    with open(GROUNDED_JSONL, 'a') as fh:
        for u in [r['uid'] for r in ROWS][:2]:
            fh.write(json.dumps({'uid': u, 'fingerprint': RESUME_FP, 'final_report': None}) + '\n')"""
C07 = (
    "# Cell 7: the gate file for notebook 42 (T4): the verified inputs, the saved reports and the evidence records still to report\n"
    + GATE_WRITE
    + "\nprint(since_start())"
)
C08 = r"""# Cell 8: the compute record (balance), release
COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'd_cap_cu': D_CAP,
                                'd_balance_start': D_BALANCE_START, 'excluded_cu': EXCLUDED_CU, 'spent_before_cu': SPENT,
                                'stop_at_cu': STOP_AT, 'balance_factor': BALANCE_FACTOR,
                                'gate_sha256': testcache.sha256_file(GATE)})
if DRY:
    _g = json.loads(GATE.read_text())
    assert _g['reports_saved'] == 2 and len(_g['todo']) == 4 and len(_g['records']) == 4, _g['todo']
    assert len(_g['todo_bundle_files']) == 12 and len(TRUE) == 2
    assert all(t['sizes'] == [24 * 32, 10 * 20] and t['small'] == 0 for t in TRUE.values()), TRUE
    _lines = GROUNDED_JSONL.read_text()   # a saved report from another input must stop the gate
    GROUNDED_JSONL.write_text(_lines.replace(RESUME_FP, '0' * 64, 1))
    _caught = None
    try:
        saved_reports()
    except RuntimeError as e:
        _caught = str(e)
    GROUNDED_JSONL.write_text(_lines)
    if _caught is None:
        raise RuntimeError('a saved report from another input was not caught')
    print('dry run: 2 saved, 4 to write; a report from another input is caught:', _caught[:50])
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
    code("c05", C05),
    code("c06", C06),
    code("c07", C07),
    code("c08", C08),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=METADATA))
