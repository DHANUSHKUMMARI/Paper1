"""Generator for ``notebooks/42_opensdid_reports.ipynb``: Stage 3d, part 2. On a T4, the language-model reports
for the OpenSDID frozen images, from notebook 41's evidence bundles, plus the region truth the report scores
need (each region box's share inside the binarized mask; notebook 37's true regions). Plan of 30 Dec 2026
(PR #230, A1). Same cap as notebook 41: 3.5 CU from the balance before notebook 40 (Dhanush, batch 1).
Change notebook 42 only here, then run ``python tools/notebooks/make_nb42.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb34 import C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/42_opensdid_reports.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}

C00 = r"""# 42 · OpenSDID confirmation, part 2: language-model reports and region truth (T4)

**Approved by Dhanush, 30 Dec 2026 (batch 1); runs after notebook 41's restart; Dhanush approved the scoring result on 31 Dec 2026.**
- **Cap:** it shares OpenSDID's **8.0 CU by balance** with notebooks 40 and 41 (Dhanush raised it from 7.0 on 31 Dec so the restart can finish), and stops with **0.4 to spare**. Notebook 43's 0.34 does not count.
- **Restart (31 Dec):** the first session stopped at its cap with 2,432 of the 2,500 reports written. Run the notebook again with the balance shown now: the gate runs again, the saved reports are kept and skipped, and the last 68 are written. Setup takes about 50 minutes on a T4.
- **Estimate inside the notebook:** rate × 1.48, the cautious factor.

**It refuses to start unless:**
- notebook 41's result exists, with its bf16 scores and all bundles done;
- the frozen list and tar it scored match the committed list;
- each image has an evidence bundle whose regions are reproduced from the image.

**It writes, per image:**
1. **The language-model report:** Qwen2.5-7B-Instruct AWQ, temperature 0, from the evidence record only, with verifier v1, exactly as notebooks 18 and 34. A stopped run resumes on the same inputs.
2. **For each partial fake, numbers only, no pixel:**
   - each region box's share inside the mask (binarized at > 127);
   - the true regions: 8-connected mask components with at least 0.1% of the image's pixels;
   - each box's share inside each true region.

Both templates (the largest-region template and the original one) are rebuilt from the same evidence records on CPU, so the analysis scores all three report systems with the same rules (plan A1).

**Results** (send to Claude): `Paper 1/runs/opensdid/opensdid_reports_seed42.json`, the two files beside it, and `compute_opensdid_reports.json`, then the balance."""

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
EST_CU = 1.9                   # by balance (rate x 1.48) for the restart: about 1 h on a T4 (setup 51 min, model 5 min, 68 reports 1.5 min,
                               # as timed in the first session); the first session (2,432 reports) used 1.97 by balance
BATCH = 128                    # as notebooks 18 and 34


def runtime_start():
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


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
RESULT = OUT / f'opensdid_reports_seed{SEED}.json'
COMPUTE_NAME = 'compute_opensdid_reports.json'
LOCAL = paths.local_data / 'opensdid_reports'
HF_CACHE = str(paths.cache / 'hf') if DRY else '/content/hf_cache'
for d in (OUT, LOCAL, BUNDLES):
    d.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| bundles', BUNDLES)"""

C03 = r"""# Cell 3: in the dry run, a small opensdid tar, its frozen list, bundles and notebook 41's result; then the cap
if DRY:
    rng = np.random.default_rng(0)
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
                                              'opensdid_tar_sha256': _tar['tar_sha256'], 'images': len(_rows)}}))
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


PREFLIGHT = session.preflight(
    {'notebook': '42 OpenSDID reports', 'model': llm.QWEN25_AWQ, 'result file': RESULT, 'cap this session (CU)': CAP},
    paths={'notebook 41 result': SCORING, 'notebook 41 bundles': BUNDLES, 'frozen list (committed)': FROZEN_REPO},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)"""

C04 = r"""# Cell 4: the input gate: notebook 41's list and tar, each image against the list, a bundle per image whose regions
# are reproduced from its image
SCORE = json.loads(SCORING.read_text())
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

C05 = r"""# Cell 5: the region truth of every partial fake (numbers only; notebook 37's definitions)
TRUE = {}
for u, m in MASKS.items():
    TRUE[u] = stage3d.true_regions(m, RECORDS[u].get('regions', []))
del MASKS
TRUTH.write_text(json.dumps({'rule': {'mask': '> 127', 'min_share': stage3d.MIN_SHARE, 'connectivity': 8,
                                      'box_share': 'verifier.box_inside_fraction (whole box)'},
                             'inputs': {'bundles_sha256': BUNDLES_SHA, 'frozen_list_sha256': FROZEN['list_sha256']},
                             'images': TRUE}, indent=0))
print('partial fakes', len(TRUE), '| true regions', sum(len(t['sizes']) for t in TRUE.values()),
      '| small components', sum(t['small'] for t in TRUE.values()), '| saved', TRUTH.name)"""

C06 = r"""# Cell 6: language-model reports (Qwen2.5-7B AWQ, evidence JSON only) with verifier v1; first pass and final kept.
# Resumes on the same inputs only.
UIDS = [r['uid'] for r in ROWS]
def saved_reports():
    saved = [json.loads(l) for l in GROUNDED_JSONL.read_text().splitlines() if l.strip()] if GROUNDED_JSONL.is_file() else []
    other = sorted(r['uid'] for r in saved if r.get('fingerprint') != RESUME_FP)
    if other:
        raise RuntimeError(f'{len(other)} saved reports were made from other bundles, model or report code '
                           f'(e.g. {other[0]}): move {GROUNDED_JSONL.name} aside and rerun')
    return saved


done = {r['uid'] for r in saved_reports()}
todo = [u for u in UIDS if u not in done]
print(f'grounded: {len(done)} done earlier, {len(todo)} to go')
t = time.time()
if todo:
    check_cap()
    LM = llm.MockLLM({1: 'bad_number'}) if DRY else llm.VLLMBackend(llm.QWEN25_AWQ, download_dir=HF_CACHE)
    SMOKE = [prompts.parse_report(x)['verdict'] for x in LM.generate([prompts.grounded_prompt(RECORDS[u]) for u in UIDS[:4]])]
    print('smoke test (grounded):', SMOKE)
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
print(f"first pass: {FIRST['claims']} claims | retried {N_RETRIED} | verdicts {VERDICTS}")"""

C07 = r"""# Cell 7: the result file, the compute record (balance), release. The scores are computed on CPU by the analysis.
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
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=META))
