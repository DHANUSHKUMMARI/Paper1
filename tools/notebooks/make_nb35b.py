"""Generate notebooks/35b_r3_sida_description.ipynb: R3 Part B (post hoc, 25 Dec 2026).

SIDA-7B-description on the 486 scorable P6_mllm images through its own ``evaluate()`` (in the
authors' Python 3.10 environment, ``baselines/sida_worker.py``, mode ``describe``); then the claims
extracted from its text by the frozen Qwen2.5-7B with the pre-registered prompt
(``baselines/sida_partb.py``); then the seeded 30-item audit sheet for Dhanush. HR-GT is not computed
here: it waits for the audit (ANALYSIS_PLAN) and is scored in the reporting step.

    python tools/notebooks/make_nb35b.py            # write
    python tools/notebooks/make_nb35b.py --check    # verify
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/35b_r3_sida_description.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}
# cell 1 (clone / install, with vLLM installed before anything imports torch) is notebook 18's
C01 = "".join(json.loads((REPO / "notebooks" / "18_cp6_reports.ipynb").read_text())["cells"][1]["source"])

C00 = r"""# 35b · R3 Part B: SIDA-7B-description on P6_mllm (post hoc, L4)

**Run it only after Dhanush's go-ahead.** Part of R3 (approved 25 Dec 2026): **the 15 CU cap by balance covers all of R3**; type `RUN_BALANCE_START = 48.95` (R3's first session) and the balance Colab shows now. Defined in `docs/ANALYSIS_PLAN.md` (R3 amendment item 3, and the dated Part B clarification), written before this notebook runs. Labelled "SIDA-7B-description, released weights, not retrained; post hoc".

1. **Images:** the 486 scorable P6_mllm images (ablation 5's exclusion of the flagged SID-Set masks); the list's SHA-256 is written first.
2. **SIDA-7B-description** (weights at their pinned revision, every file hashed before loading) through its own `evaluate()`, set up as `chat_description.py`, asked the question it was trained on; greedy, 512 new tokens. Its class is read with a hook on its class head; its mask comes only when it says "tampered".
3. **Projection after the first 20 images:** if R3's total would pass 15 CU, Part B stops and is reported "not run (budget)".
4. **Extraction:** the frozen Qwen2.5-7B-Instruct-AWQ, greedy, at most 768 tokens, the pre-registered system and user prompt, text only.
5. **Audit sheet:** 30 extractions (seed 42, salt `r3_extract_v1`) for Dhanush to check against SIDA's text. More than 3 wrong: Part B is "not scorable". **No HR-GT is computed here.**
"""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START; RUN_BALANCE_START stays R3's first-session balance)
import csv, datetime, json, logging, shutil, statistics, subprocess, sys, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
import numpy as np
from eviground.baselines import sida, sida_partb, sida_run
from eviground.data.testcache import sha256_file
from eviground.env import get_paths, session_info
from eviground.eval import p6cache, phasec
from eviground.explain import llm, regions
from eviground.utils import session

STEP = 'Post-hoc R3 Part B: SIDA-7B-description on P6_mllm (descriptions, extraction, audit sheet)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
RUN_BALANCE_START = None       # REQUIRED: R3's first-session balance (48.95), the same as notebook 35
RUN_CAP = 15.0                 # Dhanush, 25 Dec 2026: all of R3
RATE = 2.74                    # CU per hour on an L4 (planning rate; the projection measures speed)
RESERVE_CU = 0.2
EXTRACT_CU = 0.4               # vLLM install + model load + 486 short prompts (an estimate)
CHECK_AFTER = 20               # the projection, after this many descriptions
SEED = 42
T0 = time.time()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:   # fake world, CPU, the worker's fake mode, the mock extractor
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_r3b_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = RUN_BALANCE_START = 50.0
    EXTRACT_CU, CHECK_AFTER = 0.0, 2
paths.ensure()
OUT = paths.runs / 'r3'
OUT.mkdir(parents=True, exist_ok=True)
LOCAL = paths.local_data / 'r3'
LOCAL.mkdir(parents=True, exist_ok=True)
ENV_DIR, SIDA_DIR, MODEL_DIR, CLIP_DIR = LOCAL / 'sida_env', LOCAL / 'SIDA', LOCAL / 'SIDA-7B-description', LOCAL / 'clip'
CK = paths.runs / 'checkpoints'
SUBSETS_FILE = CK / 'eval_subsets.json'
CACHE_TAR, CACHE_MAN = paths.runs / 'cache' / 'p6_images.tar', paths.runs / 'cache' / 'p6_images_manifest.json'
P6_DIR = LOCAL / 'p6_cache'
DESC_LOG = OUT / 'r3_partb_descriptions.jsonl'     # one line per image: SIDA's text, class, mask (RLE)
EXTRACT_LOG = OUT / 'r3_partb_extractions.jsonl'   # one line per image: the extraction, its claims or error
LIST_FILE, PLAN_FILE = OUT / 'r3_partb_list.json', OUT / 'r3_partb_plan.json'
AUDIT_CSV, REPORTS = OUT / 'r3_partb_audit.csv', OUT / 'r3_partb_reports.jsonl'
RESULT = OUT / 'r3_partb.json'
WORKER_LOG = OUT / 'r3_partb_worker.log'
HF_CACHE = str(paths.cache / 'hf') if DRY else '/content/hf_cache'"""

C03 = r"""# Cell 3: in the dry run, a fake P6 cache and subsets; then the caps and the pre-flight
if DRY:
    from eviground.eval import p6data, subsets
    from eviground.eval.tiled import Item
    rng = np.random.default_rng(0)
    items, chosen = [], []
    for i, part in enumerate(['sidset_tampered', 'real', 'generated', 'brgen', 'diffseg_heldout', 'sidset_tampered']):
        img = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
        edited = part in p6data.EDITED_PARTS
        mask = np.zeros((96, 128), bool); mask[20:60, 30:90] = True
        meta = {'part': part, 'label': 'edited' if edited else part}
        if i == 5:   # an aspect-mismatched SID-Set mask (flagged): left out of Part B, as ablation 5 leaves it out
            meta.update(mask_resized_from=[60, 128], mask_aspect_mismatch=True)
        uid = f'dry/{part}/{i}.png'
        items.append(Item(uid, img, mask if edited else None, None, meta)); chosen.append({'uid': uid})
    p6data.write_cache(items, CACHE_TAR, CACHE_MAN)
    subsets.save({'P6': subsets._record('P6', chosen, SEED, 'dry'),
                  'P6_mllm': subsets._record('P6_mllm', chosen, SEED, 'dry')}, SUBSETS_FILE)
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'R3 runs on an L4; the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
    assert abs(RUN_BALANCE_START - 48.95) < 1e-9, "RUN_BALANCE_START is R3's first-session balance, 48.95 (cell 2)"
CAP = phasec.session_cap(RUN_CAP, RUN_BALANCE_START, CU_BALANCE_START)   # refuses at 0
SPENT_BEFORE = round(RUN_BALANCE_START - CU_BALANCE_START, 2)
assert CAP > RESERVE_CU, f'R3 has {CAP} CU left: nothing above the reserve; Part B is not run (budget)'
DEADLINE = T0 + (CAP - RESERVE_CU) / RATE * 3600
STOP = lambda: time.time() > DEADLINE
print(f'R3 spent before {SPENT_BEFORE} CU | left {CAP} CU | stop by',
      datetime.datetime.fromtimestamp(DEADLINE).strftime('%H:%M'))
PREFLIGHT = session.preflight(
    {'notebook': '35b R3 Part B (post hoc)', 'gpu': GPU, 'label': sida_partb.LABEL, 'run cap (CU)': RUN_CAP,
     'run start balance': RUN_BALANCE_START, 'balance at start': CU_BALANCE_START, 'R3 left (CU)': CAP,
     'result file': RESULT},
    paths={'P6 image tar': CACHE_TAR, 'P6 tar manifest': CACHE_MAN, 'eval_subsets.json': SUBSETS_FILE},
    est_cu=min(1.5, CAP), cu_left=CU_BALANCE_START)"""

C04 = r"""# Cell 4: the authors' Python 3.10 environment, SIDA's code at its commit, SIDA-7B-description at its revision (hashes checked)
if DRY:
    PY, MODE = sys.executable, 'fake_describe'
    for d in (SIDA_DIR, MODEL_DIR, CLIP_DIR):
        d.mkdir(parents=True, exist_ok=True)
    ENV_REC, WEIGHTS_REC, CLIP_REC, SIDA_HEAD = {'fake': True}, {'fake': True}, {'fake': True}, 'dry'
else:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=True)
    if not sida_run.env_python(ENV_DIR).exists():
        for cmd in sida_run.env_commands(ENV_DIR):
            subprocess.run(cmd, check=True)
    PY = sida_run.env_python(ENV_DIR)
    ENV_REC = {'python': sida_run.python_ok(PY), 'freeze': sida_run.freeze(PY)}
    if not (SIDA_DIR / '.git').exists():
        subprocess.run(['git', 'clone', '--quiet', sida.CODE['repo'], str(SIDA_DIR)], check=True)
        subprocess.run(['git', '-C', str(SIDA_DIR), 'checkout', '--quiet', sida.CODE['commit']], check=True)
    SIDA_HEAD = subprocess.run(['git', '-C', str(SIDA_DIR), 'rev-parse', 'HEAD'], check=True, capture_output=True,
                               text=True).stdout.strip()
    assert SIDA_HEAD == sida.CODE['commit'], f'SIDA is at {SIDA_HEAD}, pinned {sida.CODE["commit"]}'
    from huggingface_hub import snapshot_download
    _w = sida.WEIGHTS['sida_description']
    snapshot_download(_w['repo'], revision=_w['revision'], local_dir=str(MODEL_DIR))
    WEIGHTS_REC = sida.check_weights('sida_description', MODEL_DIR)   # a wrong file stops here, before loading
    snapshot_download(sida.CLIP['repo'], revision=sida.CLIP['revision'], local_dir=str(CLIP_DIR),
                      allow_patterns=['*.json', '*.txt', 'pytorch_model.bin'])
    CLIP_REC = {'repo': sida.CLIP['repo'], 'revision': sida.CLIP['revision'],
                'files': {p.name: sha256_file(p) for p in sorted(CLIP_DIR.iterdir()) if p.is_file()}}
    MODE = 'describe'
COMMON = ['--sida-dir', str(SIDA_DIR), '--model-dir', str(MODEL_DIR), '--clip-dir', str(CLIP_DIR),
          '--precision', 'bf16', '--root', str(LOCAL)]   # the worker refuses any path outside LOCAL
print('SIDA', SIDA_HEAD, '| env', {k: v for k, v in ENV_REC.items() if k != 'freeze'}, '| weights checked:', bool(WEIGHTS_REC))"""

C05 = r"""# Cell 5: the P6 cache (checked), the 486 scorable P6_mllm images (list hash written first), the queue
STORED = json.loads(SUBSETS_FILE.read_text())
MANIFEST = p6cache.read_cache(CACHE_TAR, CACHE_MAN, P6_DIR)   # tar and every member checked against the manifest
MLLM = STORED['P6_mllm']['uids']
assert len(set(MLLM)) == len(MLLM), 'P6_mllm lists a uid twice'
SHAPE, FLAGGED = {}, set()
for x in p6cache.cached_arrays(MLLM, MANIFEST, P6_DIR):
    SHAPE[x['uid']] = x['image'].shape[:2]
    if p6cache.is_aspect_mismatched(x['meta'], x['image'].shape):   # ablation 5's rule
        FLAGGED.add(x['uid'])
UIDS = [u for u in MLLM if u not in FLAGGED]
if not DRY:
    assert len(UIDS) == sida_partb.IMAGES, f'{len(UIDS)} scorable P6_mllm images, expected {sida_partb.IMAGES}'
LIST = {'uids': UIDS, 'sha256': sida.list_sha256(UIDS), 'flagged_left_out': sorted(FLAGGED)}
if LIST_FILE.is_file():
    assert json.loads(LIST_FILE.read_text())['sha256'] == LIST['sha256'], 'the Part B list changed since it was written'
else:
    LIST_FILE.write_text(json.dumps(LIST, indent=1))
QUEUE_ROWS = [{'uid': u, 'path': str(P6_DIR / MANIFEST['entries'][u]['image']),
               'height': int(SHAPE[u][0]), 'width': int(SHAPE[u][1])} for u in UIDS]
print(f'{len(UIDS)} images (left out {len(FLAGGED)} flagged) | list {LIST["sha256"][:12]}')"""

C06 = r"""# Cell 6: SIDA-7B-description on every image, with the projection after the first CHECK_AFTER
def logged(path):
    out = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:   # a line cut by a crash: the image is described again
                    continue
                out[r['uid']] = r
    return out

def spent():
    return SPENT_BEFORE + phasec.cu_used(T0, RATE)

def describe(rows, stop):
    # one worker over the rows not yet in the log; returns the worker's seconds and our stamps per image
    done = logged(DESC_LOG)
    todo = [r for r in rows if r['uid'] not in done]
    if not todo:
        return [], [], 0.0
    q = sida_run.write_queue(LOCAL / 'queue_partb.jsonl', todo)
    w = sida_run.Worker(PY, MODE, LOCAL / 'out_partb', COMMON, WORKER_LOG)
    t_start = time.time()
    w.start(q)
    secs, stamps = [], []
    for e in w.entries(should_stop=lambda: stop(len(secs)), poll=0.2 if DRY else 2.0):
        if e['uid'] in done:
            continue   # an earlier session's line
        logits, mask = sida_run.load_description(w.out, e)
        line = {'uid': e['uid'], 'text': e['text'], 'text_raw': e['text_raw'], 'sida_class': e['sida_class'],
                'cls_logits': None if logits is None else [float(v) for v in logits], 'n_masks': e['n_masks'],
                'new_tokens': e['new_tokens'], 'seconds': e['seconds'],
                'mask_rle': None if mask is None else regions.rle_encode(mask)}
        with open(DESC_LOG, 'a') as fh:
            fh.write(json.dumps(line) + '\n')
        done[e['uid']] = line
        sida_run.remove_output(w.out, e)
        secs.append(float(e['seconds']))
        stamps.append(time.time())
    startup = max(0.0, (stamps[0] - t_start - secs[0])) if stamps else 0.0
    return secs, stamps, startup

PLAN = json.loads(PLAN_FILE.read_text()) if PLAN_FILE.is_file() else {}
STATUS = 'described'
if not PLAN.get('checked'):
    secs, stamps, startup = describe(QUEUE_ROWS, lambda n: n >= CHECK_AFTER or STOP())
    if secs:
        wall = (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else secs[0]
        spi = max(statistics.median(secs), wall)
        left = len(UIDS) - len(logged(DESC_LOG))
        projected = spent() + sida.projected_cu(spi, left, RATE) + sida.projected_cu(startup, 1, RATE) + EXTRACT_CU
        PLAN = {'checked': True, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                'seconds_per_image': spi, 'startup_seconds': startup, 'images_left': left,
                'projected_r3_total_cu': round(projected, 3), 'cap_cu': RUN_CAP, 'stop': projected > RUN_CAP}
        PLAN_FILE.write_text(json.dumps(PLAN, indent=1))
        print('projection:', PLAN)
if PLAN.get('stop'):
    STATUS = 'not run (budget)'
    print('Part B stops: R3 would pass its cap (', PLAN['projected_r3_total_cu'], 'CU ). Reported as "not run (budget)".')
else:
    describe(QUEUE_ROWS, lambda n: STOP())
    DESC = logged(DESC_LOG)
    if len(DESC) < len(UIDS):
        STATUS = 'stopped (session deadline): rerun to resume'
    print(f'{len(DESC)} of {len(UIDS)} described |', STATUS)"""

C07 = r"""# Cell 7: the extraction (frozen Qwen2.5-7B, the pre-registered prompt), the reports and the audit sheet
EXTRACTED = logged(EXTRACT_LOG)
if STATUS == 'described':
    DESC = logged(DESC_LOG)
    todo = [u for u in UIDS if u not in EXTRACTED]
    if todo:
        LM = sida_partb.MockExtractor() if DRY else llm.VLLMBackend(
            llm.QWEN25_AWQ, max_tokens=sida_partb.EXTRACT_MAX_TOKENS, download_dir=HF_CACHE)
        raws = LM.generate_with_system(sida_partb.SYSTEM, [sida_partb.user_prompt(DESC[u]['text']) for u in todo])
        if not DRY:
            LM.close()
        with open(EXTRACT_LOG, 'a') as fh:
            for u, raw in zip(todo, raws, strict=True):
                try:
                    rec = {'uid': u, 'raw': raw, 'claims': sida_partb.parse_claims(raw), 'error': None}
                except sida_partb.ExtractionError as e:
                    rec = {'uid': u, 'raw': raw, 'claims': None, 'error': str(e)}
                fh.write(json.dumps(rec) + '\n')
                EXTRACTED[u] = rec
    # the reports HR-GT will score after the audit (not scored here)
    with open(REPORTS, 'w') as fh:
        for u in UIDS:
            d = DESC[u]
            mask = None if d['mask_rle'] is None else regions.rle_decode(d['mask_rle'])
            fh.write(json.dumps({'uid': u, **sida_partb.report(EXTRACTED[u]['claims'], d['sida_class'], mask),
                                 'extraction_error': EXTRACTED[u]['error']}) + '\n')
    AUDIT = list(UIDS) if DRY else sida_partb.audit_draw(UIDS)   # the dry run has 5 images: all on the sheet
    with open(AUDIT_CSV, 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['n', 'uid', 'sida_text', 'extracted_claims', 'extraction_error', 'wrong (Dhanush: 1 = wrong)', 'note'])
        for i, u in enumerate(AUDIT, 1):
            wr.writerow([i, u, DESC[u]['text'], json.dumps(EXTRACTED[u]['claims']), EXTRACTED[u]['error'] or '', '', ''])
    print(f'extractions {len(EXTRACTED)} (errors {sum(r["error"] is not None for r in EXTRACTED.values())}) |',
          f'audit sheet {AUDIT_CSV.name}: {len(AUDIT)} rows for Dhanush')
else:
    AUDIT = []
    print('no extraction:', STATUS)"""

C08 = r"""# Cell 8: the result file, the compute record (balance), then release the runtime
DESC = logged(DESC_LOG)
def counts():
    cls = [d['sida_class'] for d in DESC.values()]
    return {'described': len(DESC), 'class': {str(k): cls.count(k) for k in (0, 1, 2, None)},
            'with_mask': sum(d['mask_rle'] is not None for d in DESC.values()),
            'new_tokens_median': statistics.median([d['new_tokens'] for d in DESC.values()]) if DESC else None,
            'hit_512_tokens': sum(d['new_tokens'] >= sida_partb.MAX_NEW_TOKENS for d in DESC.values()),
            'extractions': len(EXTRACTED), 'extraction_errors': sum(r['error'] is not None for r in EXTRACTED.values())}
RECORD = {'step': STEP, 'label': sida_partb.LABEL, 'status': STATUS, 'dry_run': DRY, 'branch': BRANCH,
          'session': info, 'git_commit': info['git_commit'], 'sida_commit': SIDA_HEAD, 'weights': WEIGHTS_REC,
          'clip': CLIP_REC, 'env': ENV_REC, 'question': sida_partb.QUESTION, 'max_new_tokens': sida_partb.MAX_NEW_TOKENS,
          'extraction': {'model': list(llm.QWEN25_AWQ), 'max_tokens': sida_partb.EXTRACT_MAX_TOKENS,
                         'system': sida_partb.SYSTEM, 'user_template': sida_partb.USER},
          'list': {'images': len(UIDS), 'sha256': LIST['sha256'], 'flagged_left_out': len(FLAGGED)},
          'plan': PLAN, 'counts': counts(), 'audit': {'n': len(AUDIT), 'salt': sida_partb.AUDIT_SALT, 'seed': SEED,
          'file': AUDIT_CSV.name if AUDIT else None},
          'caps': {'run_cap_cu': RUN_CAP, 'run_balance_start': RUN_BALANCE_START, 'balance_start': CU_BALANCE_START,
                   'r3_left_cu': CAP, 'spent_before': SPENT_BEFORE},
          'files_sha256': {p.name: sha256_file(p) for p in (LIST_FILE, DESC_LOG, EXTRACT_LOG, REPORTS, AUDIT_CSV) if p.is_file()},
          'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
RESULT.write_text(json.dumps(RECORD, indent=1, default=str))
print('saved', RESULT.name, '|', STATUS, '|', RECORD['counts'])
COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name='compute_r3_partb.json', balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'run': 'R3 Part B', 'run_cap_cu': RUN_CAP,
                                'run_balance_start': RUN_BALANCE_START})
if DRY:
    assert STATUS == 'described', STATUS
    assert len(UIDS) == 5 and len(FLAGGED) == 1   # the flagged SID-Set mask is left out
    assert RECORD['counts']['described'] == 5 and RECORD['counts']['extraction_errors'] == 0
    assert len(AUDIT) == 5 and AUDIT_CSV.is_file()
    _reps = [json.loads(l) for l in REPORTS.read_text().splitlines()]
    assert all(r['verdict'] in sida_partb.VERDICTS for r in _reps)
    assert any(r['claims'] for r in _reps)   # a fake "tampered" answer gives a boxed region claim
    # the audit draw needs 30 images: checked here on the real rule with 486 stand-in uids
    assert len(sida_partb.audit_draw([f'u{i}' for i in range(486)])) == 30
    # a rerun resumes: nothing is described or extracted twice
    _n = len(DESC_LOG.read_text().splitlines())
    describe(QUEUE_ROWS, lambda n: False)
    assert len(DESC_LOG.read_text().splitlines()) == _n
    # the budget stop: a projection over the cap stops Part B before any extraction
    assert sida.projected_cu(60.0, 486, RATE) + 14.0 > RUN_CAP
RELEASED = session.release(DRY)
if DRY:
    assert RELEASED == 'dry', RELEASED"""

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
    sys.exit(main(TARGET, CELLS, metadata=META))
