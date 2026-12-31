"""Generator for ``notebooks/44_opensdid_a1_reports.ipynb``: A1 on OpenSDID on a CPU runtime. The three report
systems (the language model with verifier v1, the largest-region template, the original template) scored on the
2,500 frozen images with ``reporting.report_scores`` (through ``reporting.opensdid_a1``), as fixed in the plan of
30 Dec 2026 and its amendment of 31 Dec 2026 (items 1-10), written before this notebook runs. Cap 0.3 CU by balance,
inside OpenSDID's 8.0 (Dhanush, 31 Dec 2026).
Change notebook 44 only here, then run ``python tools/notebooks/make_nb44.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# C01: clone and install, no vLLM
from make_nb24b import C01  # noqa: E402
from make_nb42a import FIXTURES, GATE_CHECK, GATE_WRITE, TRUTH_CELL  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/44_opensdid_a1_reports.ipynb"

C00 = r"""# 44 · OpenSDID A1: the report comparison (CPU runtime)

**Run on a CPU runtime** (0.08 CU/h): Runtime → Change runtime type → **CPU**. It refuses a GPU runtime.

**What it does** (plan of 30 Dec 2026, A1; how it is computed: the amendment of 31 Dec 2026, items 1-10, written before this notebook runs). No language-model call; the scoring rules are `reporting.report_scores`'s, unchanged.
1. **Checks every input and stops on any mismatch:** notebook 42's result and the reports file, the region truth, notebook 42a's gate file, the committed frozen list, the 7,500 bundle files, the report fingerprint on all 2,500 reports, notebook 41's result and its bf16 scoring file.
2. **Saves the 2,500 evidence records** read from the bundles as one file on Drive, with its SHA-256.
3. **Checks the scoring:** on a seeded sample (100 partial fakes, 20 entire fakes, 20 partial reals) the counts from the region truth must equal `verifier.hr_gt_counts` on the masks, for all three systems.
4. **Checks the template verdicts** against the evidence records and counts any image where the record's verdict had to be used.
5. **Counts the images whose verdict differs** between notebook 41's scoring pass and its bundle pass, with the probabilities of both. The two passes stay in separate tables.
6. **Primary outcome:** region error at the 10% rule on the 1,500 partial fakes, largest-region template minus language model, paired bootstrap 95% CI clustered by photo. "Template advantage confirmed" only if the whole CI is below 0, otherwise "not confirmed".
7. **Beside it, for all three systems:** region claims, reports with no region claim, image recall, region recall and HR-GT; the 25% and 50% rules as secondary.
8. **Descriptive:** the whole-image-box reference, the scores per editor and the region claims on entire fakes and partial reals.
9. **Verdict accuracy** on all 2,500 images and without the 68 late reports (all partial reals).
10. **Per-image rows** for every system.

**Cap:** 0.3 CU by balance, inside OpenSDID's 8.0 (6.78 used before it), 0.4 to spare; the notebook stops itself at 0.3 by balance (rate × 1.48, 2.5 h). **Estimate:** 0.1 CU by balance (about 50 minutes). Notebook 42a took 40 minutes on the same runtime for more work.

**Before connecting:** type `CU_BALANCE_START` in cell 2 and set the CPU runtime type, then press Run all at once: the clock starts when the runtime starts.

**Results** (send to Claude): `Paper 1/runs/opensdid/opensdid_a1_seed42.json`, `opensdid_a1_per_image_seed42.jsonl`, `opensdid_evidence_records_seed42.jsonl`, `compute_opensdid_a1.json`, then the balance."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
import collections, datetime, hashlib, json, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
from eviground.data import opensdid, testcache
from eviground.env import get_paths, session_info
from eviground.eval import phasec, stage3d
from eviground.explain import evidence, llm, verifier
from eviground.utils import session

SEED = 42
STEP = ('A1 on OpenSDID: the three report systems scored on the frozen images '
        '(plan of 30 Dec 2026, PR #230; amendment of 31 Dec 2026, items 1-10)')
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
D_BALANCE_START = 33.59        # the balance before notebook 40 ran (Dhanush, 30 Dec 2026)
EXCLUDED_CU = 0.34             # notebook 43's use, which does not count against OpenSDID
D_CAP = 8.0                    # OpenSDID, by balance: notebooks 40, 41, 42a, 42 and 44 together (Dhanush, 31 Dec 2026)
SPARE_CU = 0.4                 # every notebook stops with 0.4 CU to spare
A1_CAP_CU = 0.3                # this notebook's own cap, by balance (Dhanush, 31 Dec 2026): 2.5 h on a CPU runtime
BALANCE_FACTOR = 1.48          # cautious balance CU per rate CU (notebook 39)
RATE = session.CU_RATES['cpu']
EST_CU = 0.1                   # by balance (rate x 1.48): about 50 min; notebook 42a did more in 40 min on a CPU runtime
SAMPLE = {'edited': 100, 'generated': 20, 'real': 20}   # item 3: the hr_gt_counts check (seed 42)
# item 1: every input as verified from the Drive copies (31 Dec 2026); any other file stops the notebook
EXPECTED = {
    'reports_result': '96cf4192b5ee8ad72b17f06e11ffb8970cc514d8e956b5f77d7a306ca74e0c73',   # notebook 42's result
    'reports': 'd78ade58426ad43e76c5927628a6e2353a42a6d222d83216c0c5d680154dacfc',
    'region_truth': '96607337566e22bff95d2af8ce79c6964a19d196a0f44f09dca84453639bab54',
    'gate': '1d8603dbf8bcae5eae8a2ba65b8a1e6a29f0097e603120dfaad400794283504a',           # notebook 42a's
    'frozen_list': 'edd1f1e709c71f52cfc44a4ee609d04a211dbbb1ae50a9086d51b50073b26abb',
    'tar': '8e96c5c920eaf6127920621c3a8b56ddf55e085bff42334b247c9abbc99b604a',
    'bundles': 'a8b7de012203a752f83b029eabc7b948824301327cea7d5764a2b3a0d36250db',
    'report_fingerprint': '4eaef73deef86f77a4b8464bf3e5e3951f7f394a1b9f0812004a735a06166b74',
    'scoring_result': '1a5fc5c509f5cc47e20e30032a8d1d70f51eb4f67a92bf5350e7d30625e8241f',   # notebook 41's
    'ours_bf16': '0da356f7ee35e13a01329fee1acb6f65568ba4433026911d0edc79fb64033ccb',        # its scoring pass
}
LATE_EXPECTED = 68             # notebook 42's second session: all partial reals from SDXL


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
    _dry = Path(tempfile.gettempdir()) / 'eviground_opensdid_a1_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 26.47
    EST_CU = 0.0
    SAMPLE = {'edited': 100, 'generated': 20, 'real': 20}   # more than the dry run has: all are taken
paths.ensure()
CACHE = paths.runs / 'cache' / 'tests'
OUT = paths.runs / 'opensdid'
SCORING = OUT / f'opensdid_scoring_seed{SEED}.json'                     # notebook 41's result
OURS_BF16 = OUT / f'opensdid_ours_bf16_seed{SEED}.jsonl'                # its scoring pass, per image
BUNDLES = paths.runs / 'explain' / f'opensdid_unified_ctx_seed{SEED}'  # notebook 41's bundles
FROZEN_REPO = Path(REPO) / 'docs' / 'frozen' / 'opensdid_frozen_list.json'
GROUNDED_JSONL = OUT / f'opensdid_grounded_reports_seed{SEED}.jsonl'   # notebook 42's reports
TRUTH = OUT / f'opensdid_region_truth_seed{SEED}.json'
GATE = OUT / f'opensdid_reports_gate_seed{SEED}.json'                   # notebook 42a's
REPORTS_RESULT = OUT / f'opensdid_reports_seed{SEED}.json'              # notebook 42's
EVIDENCE_JSONL = OUT / f'opensdid_evidence_records_seed{SEED}.jsonl'   # item 2
PER_IMAGE = OUT / f'opensdid_a1_per_image_seed{SEED}.jsonl'             # item 10
RESULT = OUT / f'opensdid_a1_seed{SEED}.json'
COMPUTE_NAME = 'compute_opensdid_a1.json'
LOCAL = paths.local_data / 'opensdid_a1'
for d in (OUT, LOCAL, BUNDLES):
    d.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| bundles', BUNDLES, since_start())"""

# the dry-run inputs: notebook 42a's fixtures, notebook 41's scoring pass (one image's verdict differs from its bundle's,
# item 5), notebook 42a's gate (its code), then notebook 42's reports and result, all made here
DRY_SCORING_PASS = r"""_score = json.loads(SCORING.read_text())
with open(OURS_BF16, 'w') as fh:
    fh.write(json.dumps({'header': {'frozen_list_sha256': opensdid.list_sha256(_items), 'system': 'ours_bf16'}}) + '\n')
    for k, it in enumerate(_items):
        p = dict(json.loads((BUNDLES / f"{evidence._stem(it['key'])}.json").read_text())['probs'])
        if k == 0:   # the scoring pass puts this image on the other side of 0.5
            p['edited'] = 0.49 if p['edited'] >= 0.5 else 0.51
        fh.write(json.dumps({'uid': it['key'], 'label': stage3d.LABELS[it['cell']], 'probs': p,
                             'label_pred': evidence.verdict(p)}) + '\n')
_score['files'] = {'ours_bf16': {'file': OURS_BF16.name, 'sha256': testcache.sha256_file(OURS_BF16)}}
SCORING.write_text(json.dumps(_score))"""

DRY_REPORTS = r"""from eviground.explain import llm as _llm
from eviground.explain import verifier as _verifier
_lm = _llm.MockLLM({1: 'bad_number'})
with open(GROUNDED_JSONL, 'w') as fh:
    for r in _verifier.run_grounded(_lm, [(u, RECORDS[u]) for u in UIDS]):
        fh.write(json.dumps({**r, 'fingerprint': RESUME_FP}, default=str) + '\n')
GATE_J = json.loads(GATE.read_text())
GATE_J['todo'] = [u for u in UIDS if LABEL_OF[u] == 'real'][:1]   # one late report, a partial real, as in the real run
GATE.write_text(json.dumps(GATE_J, indent=0, default=str))
REPORTS_RESULT.write_text(json.dumps({
    'dry_run': True, 'inputs': {**INPUTS, 'gate': {'file': GATE.name, 'sha256': testcache.sha256_file(GATE)}},
    'files': {'reports': {'file': GROUNDED_JSONL.name, 'sha256': testcache.sha256_file(GROUNDED_JSONL)},
              'region_truth': {'file': TRUTH.name, 'sha256': testcache.sha256_file(TRUTH)}}}))
EXPECTED = {'reports_result': testcache.sha256_file(REPORTS_RESULT), 'reports': testcache.sha256_file(GROUNDED_JSONL),
            'region_truth': testcache.sha256_file(TRUTH), 'gate': testcache.sha256_file(GATE),
            'frozen_list': FROZEN['list_sha256'], 'tar': FROZEN['tar']['tar_sha256'], 'bundles': BUNDLES_SHA,
            'report_fingerprint': RESUME_FP, 'scoring_result': testcache.sha256_file(SCORING),
            'ours_bf16': testcache.sha256_file(OURS_BF16)}
LATE_EXPECTED = 1"""

_FIXTURE_NAMES = ("'ROWS', 'RECORDS', 'LABEL_OF', 'CELL_OF', 'BAD', 'TRUE', 'MASKS', 'SCORE', 'FROZEN', 'TAR_MAN', "
                  "'BUNDLES_SHA', 'RESUME_FP', 'INPUTS', 'UIDS', 'DONE', 'TODO', 'TODO_FILES', 'GATE_J', 'REPORT_CODE', "
                  "'saved_reports', 'claimflow', '_files', '_stems', '_todo_stems', '_gen', '_score', '_lm', '_llm', "
                  "'_verifier', 'rng', 'src', '_items', '_rows', 'key', 'img', 'ip', 'row', 'it', 'prob', 'probs', 'm', "
                  "'mp', 'rec', 'rles', '_b', '_tar', 'item', 'r', 'b', 'u', 'p', 'k', 'fh', 'cell', 'gen'")


def _indent(src: str) -> str:
    return "\n".join("    " + ln if ln else ln for ln in src.splitlines())


C03 = (
    r"""# Cell 3: the cap; in the dry run, every input made here (notebook 42a's fixtures and gate code, then notebook 42's
# reports and notebook 41's scoring pass)
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'cpu', f'A1 needs no GPU: Runtime -> Change runtime type -> CPU (the runtime has {GPU})'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type CU_BALANCE_START (cell 2)'
SPENT = round(D_BALANCE_START - CU_BALANCE_START - EXCLUDED_CU, 2)   # OpenSDID's use so far, by balance
STOP_AT = round(min(A1_CAP_CU, D_CAP - SPENT - SPARE_CU), 2)          # this session stops here, by balance
CAP = STOP_AT
assert EST_CU <= STOP_AT, f'the estimate {EST_CU} CU does not fit: {STOP_AT} CU left before the stop (tell Claude)'
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
print(f'OpenSDID cap {D_CAP} CU by balance, {SPENT} spent; this session stops at {STOP_AT} (estimate {EST_CU})', since_start())


def check_cap():
    used = (time.time() - T0) / 3600 * RATE * BALANCE_FACTOR
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'stop: about {used:.2f} CU used by balance, the stop is {STOP_AT} (tell Claude)')
    return used


if DRY:
"""
    + _indent(FIXTURES) + "\n" + _indent(DRY_SCORING_PASS) + "\n" + _indent(GATE_CHECK) + "\n" + _indent(TRUTH_CELL)
    + "\n" + _indent(GATE_WRITE) + "\n" + _indent(DRY_REPORTS)
    + "\n    for _n in (" + _FIXTURE_NAMES + "):   # the cells below build everything they use\n"
    + "        globals().pop(_n, None)\n"
    + r"""PREFLIGHT = session.preflight(
    {'notebook': '44 OpenSDID A1 (CPU)', 'result file': RESULT, 'cap this session (CU)': CAP},
    paths={'notebook 42 result': REPORTS_RESULT, 'reports': GROUNDED_JSONL, 'region truth': TRUTH, 'notebook 42a gate': GATE,
           'notebook 41 result': SCORING, 'notebook 41 scoring pass': OURS_BF16, 'notebook 41 bundles': BUNDLES,
           'frozen list (committed)': FROZEN_REPO},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)
print(since_start())"""
)

C04 = r"""# Cell 4 (item 1): every input, checked before anything is scored; any mismatch stops the notebook
def _sha(p):
    return testcache.sha256_file(p)


def _same(name, got):
    if got != EXPECTED[name]:
        raise RuntimeError(f'{name}: {got[:12]} is not the verified {EXPECTED[name][:12]}: stop (tell Claude)')
    return got


R42 = json.loads(REPORTS_RESULT.read_text())
GATE_J = json.loads(GATE.read_text())
SCORE = json.loads(SCORING.read_text())
FROZEN = json.loads(FROZEN_REPO.read_text())
assert DRY or not (R42.get('dry_run') or GATE_J.get('dry_run') or SCORE.get('dry_run')), 'an input is a dry run: stop'
SHA = {'reports_result': _same('reports_result', _sha(REPORTS_RESULT)), 'reports': _same('reports', _sha(GROUNDED_JSONL)),
       'region_truth': _same('region_truth', _sha(TRUTH)), 'gate': _same('gate', _sha(GATE)),
       'scoring_result': _same('scoring_result', _sha(SCORING)), 'ours_bf16': _same('ours_bf16', _sha(OURS_BF16))}
assert R42['files']['reports']['sha256'] == SHA['reports'], "the reports are not notebook 42's: stop"
assert R42['files']['region_truth']['sha256'] == GATE_J['files']['region_truth']['sha256'] == SHA['region_truth']
assert R42['inputs']['gate']['sha256'] == SHA['gate'], "the gate file is not the one notebook 42 checked: stop"
assert SCORE['files']['ours_bf16']['sha256'] == SHA['ours_bf16'], "the scoring pass is not notebook 41's: stop"
SHA['frozen_list'] = _same('frozen_list', opensdid.list_sha256(FROZEN['items']))
assert FROZEN['list_sha256'] == SHA['frozen_list'] == GATE_J['inputs']['frozen_list_sha256'] == R42['inputs']['frozen_list_sha256']
SHA['tar'] = _same('tar', FROZEN['tar']['tar_sha256'])
assert GATE_J['inputs']['opensdid_tar_sha256'] == SHA['tar'] == SCORE['inputs']['opensdid_tar_sha256']
assert GATE_J['inputs']['scoring_result_sha256'] == R42['inputs']['scoring_result_sha256'] == SHA['scoring_result']
ITEMS = {it['key']: it for it in FROZEN['items']}
UIDS = list(GATE_J['uids'])
assert len(UIDS) == len(set(UIDS)) == len(ITEMS) == R42['inputs']['images'] and set(UIDS) == set(ITEMS), 'uids differ: stop'
LABEL_OF = dict(GATE_J['label_of'])
assert all(LABEL_OF[u] == stage3d.LABELS[ITEMS[u]['cell']] for u in UIDS), 'a class differs from the frozen list: stop'
GENERATOR_OF = {u: ITEMS[u]['generator'] for u in UIDS}
CLUSTER_OF = {u: ITEMS[u]['cluster'] for u in UIDS}
# the 7,500 bundle files, hashed again as notebook 42a did
_stems = {evidence._stem(u) for u in UIDS}
_files = sorted((p for p in BUNDLES.iterdir() if p.name.split('.')[0] in _stems), key=lambda q: q.name)
assert len(_files) == 3 * len(UIDS), f'{len(_files)} bundle files for {len(UIDS)} images: stop'
_lines = []
for i, p in enumerate(_files):
    if i % 500 == 0:
        check_cap()
    _lines.append(f'{p.name} {_sha(p)}\n')
SHA['bundles'] = _same('bundles', hashlib.sha256(''.join(_lines).encode()).hexdigest())
assert GATE_J['inputs']['bundles_sha256'] == R42['inputs']['bundles_sha256'] == SHA['bundles']
REPORT_CODE = ('src/eviground/explain/prompts.py', 'src/eviground/explain/verifier.py', 'src/eviground/explain/llm.py',
               'src/eviground/explain/variants.py')
FP = hashlib.sha256(json.dumps({'bundles': SHA['bundles'], 'model': list(llm.QWEN25_AWQ),
                                'code': phasec.code_tree(REPO, REPORT_CODE)}, sort_keys=True).encode()).hexdigest()
SHA['report_fingerprint'] = _same('report_fingerprint', FP)
assert GATE_J['inputs']['report_fingerprint'] == R42['inputs']['report_fingerprint'] == FP
REPORTS = {}
for line in GROUNDED_JSONL.read_text().splitlines():
    if line.strip():
        r = json.loads(line)
        assert r['uid'] not in REPORTS, f"two reports for {r['uid']}: stop"
        REPORTS[r['uid']] = r
assert set(REPORTS) == set(UIDS), f'{len(set(UIDS) ^ set(REPORTS))} images without exactly one report: stop'
_other = [u for u, r in REPORTS.items() if r.get('fingerprint') != FP]
assert not _other, f'{len(_other)} reports carry another fingerprint (e.g. {_other[0]}): stop'
_truth = json.loads(TRUTH.read_text())
assert _truth['inputs']['bundles_sha256'] == SHA['bundles'] and _truth['inputs']['frozen_list_sha256'] == SHA['frozen_list']
TRUE = _truth['images']
assert set(TRUE) == {u for u in UIDS if LABEL_OF[u] == 'edited'}, 'the region truth is not the partial fakes: stop'
LATE = list(GATE_J['todo'])
assert len(LATE) == LATE_EXPECTED and all(LABEL_OF[u] == 'real' for u in LATE), \
    f'the late reports are not the {LATE_EXPECTED} partial reals: stop'
print('inputs verified:', {k: v[:12] for k, v in SHA.items()}, '| images', len(UIDS),
      dict(collections.Counter(LABEL_OF.values())), '| late reports', len(LATE), since_start())"""

C05 = r"""# Cell 5 (item 2): the 2,500 evidence records read from the bundles, saved as one file with its SHA-256
RECORDS, BUNDLE_PROBS = {}, {}
for i, u in enumerate(UIDS):
    if i % 250 == 0:
        check_cap()
    b = json.loads((BUNDLES / f'{evidence._stem(u)}.json').read_text())
    assert b['uid'] == u, (b['uid'], u)
    RECORDS[u], BUNDLE_PROBS[u] = b['evidence'], b['probs']
for u, rec in GATE_J['records'].items():   # the late reports' records, as notebook 42 checked them
    assert json.dumps(rec, sort_keys=True, default=str) == json.dumps(RECORDS[u], sort_keys=True, default=str), u
_text = ''.join(json.dumps({'uid': u, 'label': LABEL_OF[u], 'cell': ITEMS[u]['cell'], 'generator': GENERATOR_OF[u],
                            'cluster': CLUSTER_OF[u], 'evidence': RECORDS[u], 'probs': BUNDLE_PROBS[u]},
                           sort_keys=True) + '\n' for u in UIDS)
if EVIDENCE_JSONL.is_file() and EVIDENCE_JSONL.read_text() != _text:
    raise RuntimeError(f'{EVIDENCE_JSONL.name} exists with other content: move it aside and rerun (tell Claude)')
EVIDENCE_JSONL.write_text(_text)
SHA['evidence_records'] = _sha(EVIDENCE_JSONL)
print('evidence records', len(RECORDS), '-> written to', EVIDENCE_JSONL.name, SHA['evidence_records'][:12], since_start())"""

C06 = r"""# Cell 6 (items 3-4): the three systems' rows, the template-verdict check and the hr_gt_counts check on a sample
sys.path.insert(0, REPO)
from reporting import opensdid_a1, report_scores
ROWS, VERDICT_CHECK = opensdid_a1.system_rows(REPORTS, RECORDS, LABEL_OF)
print('template verdicts (item 4):', VERDICT_CHECK)
_rng = np.random.default_rng(SEED)
SAMPLED = []
for lab, n in SAMPLE.items():
    pool = sorted(u for u in UIDS if LABEL_OF[u] == lab)
    SAMPLED += sorted(_rng.choice(pool, size=min(n, len(pool)), replace=False).tolist())
assert testcache.is_ready(CACHE, 'opensdid'), 'opensdid: no verified tar on Drive'
assert json.loads(testcache.paths(CACHE, 'opensdid')[1].read_text())['tar_sha256'] == SHA['tar'], 'another tar: stop'
check_cap()
_masks = {}
for r in testcache.stage_members(CACHE, 'opensdid', SAMPLED, LOCAL / 'sample'):
    assert testcache.sha256_file(Path(r['path'])) == ITEMS[r['uid']]['image_sha256'], r['uid']
    _masks[r['uid']] = stage3d.opensdid_item(r).mask   # binarized at > 127; None without a mask
    assert (_masks[r['uid']] is None) == (LABEL_OF[r['uid']] != 'edited'), r['uid']
SAMPLE_CHECK = opensdid_a1.sample_check(ROWS, REPORTS, RECORDS, LABEL_OF, {u: t['shares'] for u, t in TRUE.items()}, _masks)
SAMPLE_CHECK['sampled'] = dict(collections.Counter(LABEL_OF[u] for u in SAMPLED))
del _masks
print('hr_gt_counts check (item 3): equal for every sampled image and system', SAMPLE_CHECK['sampled'], since_start())"""

C07 = r"""# Cell 7 (item 5): verdicts of notebook 41's scoring pass against its bundle pass (the evidence records); two tables
_lines = [json.loads(l) for l in OURS_BF16.read_text().splitlines() if l.strip()]
assert _lines[0]['header']['frozen_list_sha256'] == SHA['frozen_list'] and _lines[0]['header']['system'] == 'ours_bf16'
SCORING_PASS = {r['uid']: r for r in _lines[1:]}
assert set(SCORING_PASS) == set(UIDS) and len(SCORING_PASS) == len(_lines) - 1, 'the scoring pass is incomplete: stop'
PASSES = opensdid_a1.verdict_passes(SCORING_PASS, BUNDLE_PROBS, RECORDS, LABEL_OF)
print(f"verdicts that differ between the two passes: {PASSES['differ']}", PASSES['differ_by_class'], since_start())"""

C08 = r"""# Cell 8 (items 6-10): the scores, the per-image rows and the result file
check_cap()
t = time.time()
SCORES = opensdid_a1.scores(ROWS, TRUE, GENERATOR_OF, CLUSTER_OF, LATE)
ROWS_OUT = opensdid_a1.per_image(ROWS, TRUE, GENERATOR_OF, CLUSTER_OF, LATE)
PER_IMAGE.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in ROWS_OUT))
SHA['per_image'] = _sha(PER_IMAGE)
SCORING_MIN = round((time.time() - t) / 60, 2)
RESULT.write_text(json.dumps({
    'step': STEP, 'dry_run': DRY, 'seed': SEED, 'n_boot': report_scores.N_BOOT, 'box_rules': list(report_scores.THRESHOLDS),
    'clusters': 'source-photo id (frozen list), every interval', 'inputs_sha256': SHA,
    'images': dict(collections.Counter(LABEL_OF.values())), 'template_verdicts': VERDICT_CHECK,
    'hr_gt_counts_sample_check': SAMPLE_CHECK, 'verdict_passes': PASSES, 'a1': SCORES,
    'files': {'evidence_records': {'file': EVIDENCE_JSONL.name, 'sha256': SHA['evidence_records']},
              'per_image': {'file': PER_IMAGE.name, 'sha256': SHA['per_image']}},
    'minutes_scoring': SCORING_MIN, 'session': info,
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}, indent=1, default=str))
_p = SCORES['primary']
print('A1 primary (item 6):', _p['comparison'], '|', round(_p['diff'], 4) if 'diff' in _p else None,
      [round(x, 4) for x in _p.get('ci', [])], '|', _p['decision'])
print('saved', RESULT.name, '|', PER_IMAGE.name, len(ROWS_OUT), 'rows |', SCORING_MIN, 'min', since_start())"""

C09 = r"""# Cell 9: the compute record (balance), release
COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'd_cap_cu': D_CAP, 'a1_cap_cu': A1_CAP_CU,
                                'd_balance_start': D_BALANCE_START, 'excluded_cu': EXCLUDED_CU, 'spent_before_cu': SPENT,
                                'stop_at_cu': STOP_AT, 'balance_factor': BALANCE_FACTOR,
                                'result_sha256': testcache.sha256_file(RESULT)})
if DRY:
    _r = json.loads(RESULT.read_text())
    assert _r['images'] == {'edited': 2, 'generated': 2, 'real': 2}, _r['images']
    assert _r['verdict_passes']['differ'] == 1 and len(_r['verdict_passes']['images']) == 1
    assert _r['hr_gt_counts_sample_check']['sampled'] == {'edited': 2, 'generated': 2, 'real': 2}
    assert set(_r['a1']['by_rule']) == {'0.1', '0.25', '0.5'} and 'decision' in _r['a1']['primary']
    assert _r['a1']['verdict_accuracy']['without_late_reports']['language_model']['all']['of'] == 5
    assert len(ROWS_OUT) == 3 * 6 and _r['template_verdicts']['templates_given_the_record_verdict'] >= 0
    _good = GROUNDED_JSONL.read_text()   # a changed input must stop cell 4
    GROUNDED_JSONL.write_text(_good.replace(FP, '0' * 64, 1))
    _caught = None
    try:
        _same('reports', _sha(GROUNDED_JSONL))
    except RuntimeError as e:
        _caught = str(e)
    GROUNDED_JSONL.write_text(_good)
    if _caught is None:
        raise RuntimeError('a changed reports file was not caught')
    print('dry run: all checks passed; a changed input is caught:', _caught[:40])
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
    code("c09", C09),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=METADATA))
