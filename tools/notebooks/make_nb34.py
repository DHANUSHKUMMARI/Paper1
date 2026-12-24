"""Generator for ``notebooks/34_p7_claims_edit_reports.ipynb``: the pre-registered P7 metrics on the
Claims-Edit rebuild (ANALYSIS_PLAN amendment of 23 Dec 2026), part 2 on a T4: the grounded reports from
notebook 33's evidence bundles and HR-GT against the saved edit masks. The report pipeline is notebook
18's unchanged (Qwen2.5-7B-Instruct AWQ pinned, vLLM 0.33.0, ``explain.verifier`` with at most 2
retries, the fixed template). Cell 1 is notebook 18's own cell 1, read from that notebook. Change notebook
34 only here, then run ``python tools/notebooks/make_nb34.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbgen import METADATA, REPO, code, main, md  # noqa: E402

TARGET = "notebooks/34_p7_claims_edit_reports.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}
# notebook 18's cell 1 (clone, install, vLLM 0.33.0 pinned before torch is imported), unchanged
C01 = "".join(json.loads((REPO / "notebooks" / "18_cp6_reports.ipynb").read_text())["cells"][1]["source"])

C00 = r"""# 34 · P7 on the Claims-Edit rebuild, part 2: grounded reports and HR-GT (T4)

**Pre-registered** (ANALYSIS_PLAN amendment of 23 Dec 2026, "If it passes"): the P7 metrics on the **frozen seed-42 unified model**, with **no tuning on the set**. Part 1 (notebook 33) scored ACC, pixel F1 and CC, and wrote the evidence bundles this notebook reads. **Label:** "post hoc rebuild (23 Dec 2026) after the first build failed its pre-registered drop rule (24/150)"; Kolors is also P2's editor.

**This notebook never loads the detector.** It runs notebook 18's report pipeline unchanged on the 296 Claims-Edit images:
1. **Grounded reports:** Qwen2.5-7B-Instruct (official AWQ, pinned revision) via vLLM 0.33.0, temperature 0, from the evidence JSON only. The rule-based verifier allows at most 2 retries. The first pass and the final report are both kept.
2. **No-verifier variant:** the first pass. **Fixed template:** no LLM.
3. **HR-GT and verdict accuracy** for all three, against the saved (dilated) edit masks; real photos have no edited region. **GR and HR-E** on the grounded first pass.
The image baseline (an LLM shown the image) is not run here.

**Checked before any report:** notebook 33's result (its tar hash), the tar against its manifest, a bundle for every image, and each bundle's region values reproduced from its image.

**Cap:** the rebuild's 4.5 CU by balance from 52.73 (generation 2.70, part 1 0.17: 1.63 CU left). Estimate about 0.4 CU (vLLM install, a 5 GB model, 296 reports). A guard stops before the cap, counted from the runtime's start. A dropped session resumes: reports already written are skipped.

**First Run all:** cell 1 installs vLLM before torch is imported. If it prints **"Runtime -> Restart session, then Run all"**, do exactly that; keep `CU_BALANCE_START` at the balance read before the first Run all.

**Results** (send to Claude): `Paper 1/runs/cp8_v2/p7_reports_seed42.json`, `p7_grounded_reports_seed42.jsonl`, `compute_p7_reports.json`, and the balance."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first; REBUILD_BALANCE_START is the rebuild's, 52.73)
import collections, datetime, hashlib, json, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
from eviground.data import testcache
from eviground.env import get_paths, session_info
from eviground.eval import phasec
from eviground.explain import evidence, llm, prompts, variants, verifier
from eviground.utils import session

SEED = 42
STEP = 'P7 on the Claims-Edit rebuild, part 2 (grounded reports, HR-GT; pre-registered 23 Dec 2026)'
LABEL = 'post hoc rebuild (23 Dec 2026) after the first build failed its pre-registered drop rule (24/150)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows before the first Run all
REBUILD_BALANCE_START = 52.73  # the rebuild's start balance (notebook 19b)
CAP_CU = 4.5                   # the C4 rebuild, by balance: 3.5, raised for P7 (Dhanush, 24 Dec 2026)
RESERVE_CU = 0.05
RATE = session.CU_RATES['T4']
EST_CU = 0.4                   # estimate by rate (header); not a measurement
BATCH = 128                    # as notebook 18
TAR_NAME = 'claims_edit_v2'


def runtime_start():
    # when this runtime started (Colab bills from then): now minus the VM's uptime, as notebooks 31-33
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


T0 = time.time() if DRY else runtime_start()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_p7r_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START, EST_CU, BATCH = 52.0, 0.0, 2
paths.ensure()
CACHE = paths.runs / 'cache' / 'tests'
OUT = paths.runs / 'cp8_v2'
BUNDLES = paths.runs / 'explain' / f'cp8_v2_unified_ctx_seed{SEED}'   # notebook 33's
SCORING = OUT / f'p7_scoring_seed{SEED}.json'                         # notebook 33's result
GROUNDED_JSONL = OUT / f'p7_grounded_reports_seed{SEED}.jsonl'
RESULT = OUT / f'p7_reports_seed{SEED}.json'
COMPUTE_NAME = 'compute_p7_reports.json'
LOCAL = paths.local_data / 'p7_reports'
HF_CACHE = str(paths.cache / 'hf') if DRY else '/content/hf_cache'
for d in (OUT, LOCAL):
    d.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| bundles', BUNDLES)"""

C03 = r"""# Cell 3: in the dry run, a small Claims-Edit tar, its bundles and notebook 33's result; then the cap and the pre-flight
if DRY:
    rng = np.random.default_rng(0)
    src = LOCAL / 'fake'
    src.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(3):
        uid = f'coco/train2017/{k:012d}.jpg'
        photo = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
        mask = np.zeros((96, 128), np.uint8)
        mask[20:60, 30:90] = 255
        edited = photo.copy()
        edited[mask > 0] = 255 - edited[mask > 0]
        p, e, m = src / f'{k}.png', src / f'{k}_edited.png', src / f'{k}_mask.png'
        Image.fromarray(photo).save(p); Image.fromarray(edited).save(e); Image.fromarray(mask).save(m)
        rows.append({'uid': uid, 'path': str(p), 'source': 'coco_train2017', 'label': 'real', 'pair': uid})
        if k < 2:
            rows.append({'uid': f'claims_edit/{k:012d}_edited.png', 'path': str(e), 'mask_path': str(m),
                         'source': 'claims_edit_v2', 'label': 'edited', 'pair': uid})
    _b = LOCAL / 'build'
    _man = testcache.publish(testcache.build(rows, TAR_NAME, _b), _b, CACHE, seed=SEED)
    for r in rows:   # bundles as notebook 33 writes them (an edit predicted where the mask is, on the edited copies)
        img = np.asarray(Image.open(r['path']).convert('RGB'))
        prob = np.zeros(img.shape[:2], np.float32)
        if r['label'] == 'edited':
            prob[20:60, 30:90] = 0.9
        probs = {'real': 0.1, 'generated': 0.05, 'edited': 0.85} if r['label'] == 'edited' else {'real': 0.9, 'generated': 0.05, 'edited': 0.05}
        rec, rles = evidence.evidence_record(probs, 0.5, prob, prob, img)
        evidence.save_bundle(BUNDLES, r['uid'], rec, rles, {'decoder': prob}, probs, 0.5)
    SCORING.write_text(json.dumps({'dry_run': True, 'inputs': {'tar_sha256': _man['tar_sha256'], 'images': len(rows)}}))
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'T4', f'the reports run on a T4 (float16), as notebook 18; the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
CAP = phasec.session_cap(CAP_CU, REBUILD_BALANCE_START, CU_BALANCE_START)   # refuses when nothing is left
assert EST_CU <= CAP, f'the estimate {EST_CU} CU is above what is left of the cap ({CAP} CU): stop and ask'
print(f'cap {CAP_CU} CU from {REBUILD_BALANCE_START}; this session at most {CAP} CU (estimate {EST_CU})')


def check_cap():
    # the cap enforced during the run: stop before CAP minus the reserve, by rate from the runtime's start
    used = (time.time() - T0) / 3600 * RATE
    if not DRY and used >= CAP - RESERVE_CU:
        raise RuntimeError(f'cap: {used:.3f} CU used of {CAP} CU: stop; written reports are kept and resume (tell Claude)')
    return used


PREFLIGHT = session.preflight(
    {'notebook': '34 P7 reports (Claims-Edit rebuild)', 'model': llm.QWEN25_AWQ, 'result file': RESULT,
     'cap this session (CU)': CAP},
    paths={'notebook 33 result': SCORING, 'notebook 33 bundles': BUNDLES}, est_cu=EST_CU, cu_left=CU_BALANCE_START)"""

C04 = r"""# Cell 4: the input gate: notebook 33's tar, a bundle per image, each bundle's regions reproduced from its image
SCORE = json.loads(SCORING.read_text())
assert DRY or not SCORE.get('dry_run'), 'notebook 33 result is a dry run: stop'
assert testcache.is_ready(CACHE, TAR_NAME), f'{TAR_NAME}: no verified tar on Drive'
TAR_MAN = json.loads(testcache.paths(CACHE, TAR_NAME)[1].read_text())
assert TAR_MAN['tar_sha256'] == SCORE['inputs']['tar_sha256'], 'the tar is not the one notebook 33 scored: stop'
ROWS = testcache.stage(CACHE, TAR_NAME, LOCAL / 'tar')   # every member checked against the manifest
assert len(ROWS) == SCORE['inputs']['images'], (len(ROWS), SCORE['inputs']['images'])
sys.path.insert(0, REPO)   # reporting.claimflow: notebook 29's check that a bundle's regions match its image
from reporting import claimflow
RECORDS, LABEL_OF, MASK_OF, BAD = {}, {}, {}, []
for r in ROWS:
    check_cap()
    b = evidence.load_bundle(BUNDLES, r['uid'])
    img = np.asarray(Image.open(r['path']).convert('RGB'))
    BAD += claimflow.region_mismatches(r['uid'], b['evidence'], b['regions'], img)
    RECORDS[r['uid']], LABEL_OF[r['uid']] = b['evidence'], r['label']
    MASK_OF[r['uid']] = (np.asarray(Image.open(r['mask_path']).convert('L')) > 0) if r.get('mask_path') else None
    assert (MASK_OF[r['uid']] is None) == (r['label'] == 'real'), r['uid']
assert not BAD, f'{len(BAD)} stored region values not reproduced from their images: stop ({BAD[:2]})'
_stems = {evidence._stem(r['uid']) for r in ROWS}
_files = sorted((p for p in BUNDLES.iterdir() if p.name.split('.')[0] in _stems), key=lambda q: q.name)
assert len(_files) == 3 * len(ROWS), f'{len(_files)} bundle files for {len(ROWS)} images'
BUNDLES_SHA = hashlib.sha256(''.join(f'{p.name} {testcache.sha256_file(p)}\n' for p in _files).encode()).hexdigest()
# what decides a report (Codex on #184): the bundles, the pinned model and the report code. A resumed report is
# reused only under the same fingerprint; any other stops the run (nothing is mixed)
REPORT_CODE = ('src/eviground/explain/prompts.py', 'src/eviground/explain/verifier.py', 'src/eviground/explain/llm.py',
               'src/eviground/explain/variants.py')
RESUME_FP = hashlib.sha256(json.dumps({'bundles': BUNDLES_SHA, 'model': list(llm.QWEN25_AWQ),
                                       'code': phasec.code_tree(REPO, REPORT_CODE)}, sort_keys=True).encode()).hexdigest()
INPUTS = {'tar_sha256': TAR_MAN['tar_sha256'], 'images': len(ROWS), 'by_label': dict(collections.Counter(LABEL_OF.values())),
          'bundles_sha256': BUNDLES_SHA, 'bundle_files': len(_files), 'scoring_result': SCORING.name,
          'report_fingerprint': RESUME_FP}
print('inputs verified:', {k: (v[:16] if isinstance(v, str) and len(v) == 64 else v) for k, v in INPUTS.items()})
"""

C05 = r"""# Cell 5: grounded reports (Qwen2.5-7B AWQ, evidence JSON only) with the verifier; first pass and final kept. Resumes.
UIDS = [r['uid'] for r in ROWS]
def saved_reports():
    # the reports written earlier; any made from other bundles, model or report code stops the run (nothing is mixed)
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
    # smoke test on this GPU: 4 grounded prompts must all parse before the loop starts (as notebook 18)
    SMOKE = [prompts.parse_report(x)['verdict'] for x in LM.generate([prompts.grounded_prompt(RECORDS[u]) for u in UIDS[:4]])]
    print('smoke test (grounded):', SMOKE)
    if DRY:
        LM = llm.MockLLM({1: 'bad_number'})   # a fresh mock, so the fault index counts from the loop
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
print(f"first pass: {FIRST['claims']} claims, GR {FIRST['gr']:.3f}, HR-E {FIRST['hr_e']:.3f} | rejections {FIRST['rejections_by_rule']}")"""

C06 = r"""# Cell 6: HR-GT and verdict accuracy for the grounded final report, the first pass (no verifier) and the fixed template
TEMPLATE = {u: variants.template_report(RECORDS[u]) for u in UIDS}
VARIANTS = {
    'grounded_final': {u: GROUNDED[u]['final_report'] for u in UIDS},
    'no_verifier': {u: GROUNDED[u]['first_report'] for u in UIDS},
    'template': TEMPLATE,
}


def gt_rows(reports, subset=None):
    for u in UIDS:
        if subset is None or LABEL_OF[u] == subset:
            yield reports[u], LABEL_OF[u], MASK_OF[u], RECORDS[u]


HRGT = {scope: {name: verifier.hr_gt_summary(gt_rows(reps, None if scope == 'all' else scope))
                for name, reps in VARIANTS.items()} for scope in ('all', 'real', 'edited')}
for name, s in HRGT['all'].items():
    print(f"{name:15} HR-GT {s['hr_gt']:.3f} ({s['wrong_claims']}/{s['checkable_claims']}) | "
          f"edited-region claims without a region {s['claims_without_region']} | verdict acc {s['verdict_accuracy']:.3f}")
VERDICTS = dict(collections.Counter((LABEL_OF[u], (GROUNDED[u]['final_report'] or {}).get('verdict')) for u in UIDS))
N_RETRIED = sum(1 for u in UIDS if GROUNDED[u].get('retries', 0))"""

C07 = r"""# Cell 7: the result file, the compute record (balance), release
RESULT.write_text(json.dumps({
    'step': STEP, 'label': LABEL, 'dry_run': DRY, 'seed': SEED, 'model': list(llm.QWEN25_AWQ),
    'hardware': {'gpu': GPU or 'cpu', 'dtype': 'float16 (vLLM on the T4), as notebook 18'},
    'inputs': INPUTS, 'first_pass': FIRST, 'hr_gt': HRGT, 'verdicts_final': {f'{k[0]} -> {k[1]}': v for k, v in VERDICTS.items()},
    'reports_retried': N_RETRIED, 'reports_jsonl': {'file': GROUNDED_JSONL.name, 'sha256': testcache.sha256_file(GROUNDED_JSONL)},
    'not_run': 'the image baseline (an LLM shown the image)', 'minutes': REPORTS_MIN, 'session': info,
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}, indent=1, default=str))
print('saved', RESULT)
COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'cap_cu': CAP_CU,
                                'rebuild_balance_start': REBUILD_BALANCE_START})
if DRY:
    assert len(GROUNDED) == 5 and set(HRGT['all']) == {'grounded_final', 'no_verifier', 'template'}
    assert HRGT['edited']['grounded_final']['images'] == 2 and HRGT['real']['grounded_final']['images'] == 3
    assert FIRST['claims'] > 0 and N_RETRIED >= 1   # the mock's bad number forces a retry
    assert all(r['fingerprint'] == RESUME_FP for r in GROUNDED.values())
    _lines = GROUNDED_JSONL.read_text()   # a report from another input must stop a resume (cell 5's own check)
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
