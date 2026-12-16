"""Generator for ``notebooks/18c_ablation5.ipynb`` (PR 1b, Dhanush, 15 Dec 2026; CPU runtime).

Ablation 5 statistics (docs/ANALYSIS_PLAN.md, 15 Dec 2026 clarification): per-image HR-GT counts
of every CP6 variant, rebuilt from notebook 18's outputs exactly as notebook 18b scored them, then
the paired bootstrap (Holm over 3 HR-GT comparisons) by ``reporting.ablation5``. Cells 1 and 3
(clone and the dry world) are notebook 18b's, word for word. Change notebook 18c only here, then
run ``python tools/notebooks/make_nb18c.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbgen import code, main, md  # noqa: E402

TARGET = "notebooks/18c_ablation5.ipynb"

C00 = r"""# 18c · Ablation 5 statistics (CPU runtime, 0 GPU)

**CPU runtime.** About **0.05 CU** at 0.08 CU/h (estimate). No model is loaded: like notebook 18b, this notebook reads what notebook 18 saved, the evidence bundles and the P6 image tar (ground truth), plus notebook 18b's result `cp6_analysis_seed42.json`.

What it does (`docs/ANALYSIS_PLAN.md`, 15 Dec 2026 clarification, written before any ablation 5 test):

1. **Per-image counts.** For every variant (grounded final, no verifier, fixed template, as-run template, LLM shown the image, and the image baseline with all boxes scored) it keeps `verifier.hr_gt_counts` per image: the same counts notebook 18b summed.
2. **Checks, else STOP:** P6_mllm is a subset of P6; each P6 image has exactly one grounded entry, and the P6_mllm images use those same entries; **every pooled value reproduces `cp6_analysis_seed42.json`** (all variants, P6 and P6_mllm, with and without the flagged SID-Set masks): counts exactly, rates within 1e-12. Any difference stops the notebook before a statistic is computed.
3. **Holm family of 3 (HR-GT):** grounded final minus no verifier (P6), minus fixed template (P6), minus LLM shown the image (P6_mllm). Flagged SID-Set masks are excluded; the n of each comparison is computed, printed and asserted here. Paired bootstrap, 10,000 resamples, seed 42, the image as unit; each draw pools the counts (sum of wrong / sum of checkable). p = (k + 1) / (B + 1); "< 1/10,000" when no draw crosses 0.
4. **Descriptive** (CIs, no tests): verdict accuracy, the verdict / region split, the as-run template, the image baseline with all boxes, the common-subset rows (no verifier and fixed template on the P6_mllm images), and every variant's level.

**Sign:** diff = grounded final minus variant. Lower HR-GT is better, so a negative diff means the grounded final report is better. The 2 x SD condition does not apply (one deterministic LLM run at temperature 0; the 3-seed SD is detector variance); LLM run-to-run variance is not measured.

**Results** (send to Claude): `Paper 1/runs/cp6/ablation5_seed42.json`, `ablation5_per_image_seed42.csv` and `compute_ablation5.json`. Then run notebook 20."""

C01 = r"""# Cell 1: mount Drive, get the code, install it
import os, subprocess, sys

DRY = os.environ.get('EVIGROUND_DRY_RUN') == '1'   # CI / local test: fake sources, temp folders
REPO_URL = 'github.com/DHANUSHKUMMARI/Paper1.git'
BRANCH = 'main'                                    # 'claude/nice-curie-3tzxzr' before the merge

if DRY:
    REPO = os.path.abspath('..' if os.path.basename(os.getcwd()) == 'notebooks' else '.')
else:
    from google.colab import drive, userdata
    drive.mount('/content/drive')
    REPO = '/content/Paper1'
    if not os.path.exists(REPO):
        try:
            tok = userdata.get('GITHUB_TOKEN')       # never printed
        except Exception:
            tok = None
        url = f'https://{tok}@{REPO_URL}' if tok else f'https://{REPO_URL}'
        r = subprocess.run(['git', 'clone', '--depth', '1', '--branch', BRANCH, url, REPO],
                           capture_output=True, text=True)
        if r.returncode != 0:                        # stderr is not shown: it can contain the URL
            raise RuntimeError('git clone failed: check GITHUB_TOKEN (Secrets panel) and BRANCH')
        subprocess.run(['git', '-C', REPO, 'remote', 'set-url', 'origin', f'https://{REPO_URL}'],
                       check=True)
    else:
        subprocess.run(['git', '-C', REPO, 'pull', '--ff-only'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', REPO], check=True)
    # Colab ships torchao 0.10; peft refuses a torchao older than 0.16 with an ImportError when it
    # adds the LoRA layers, although EviGround never uses torchao: remove an old one.
    import importlib, importlib.metadata as _md
    from packaging.version import Version
    try:
        if Version(_md.version('torchao')) < Version('0.16.0'):
            subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=True)
            importlib.invalidate_caches()
    except _md.PackageNotFoundError:
        pass

sys.path.insert(0, os.path.join(REPO, 'src'))
# Re-running in a runtime that already imported eviground would keep the OLD code in memory
# although git pulled the new one: drop it so the next import reads the files on disk.
for _name in [m for m in sys.modules if m == 'eviground' or m.startswith('eviground.')]:
    del sys.modules[_name]
print('repo:', REPO, '| branch:', BRANCH, '| dry run:', DRY)"""

C02 = r"""# Cell 2: settings (the same inputs as notebook 18b, plus its result file)
import csv, datetime, hashlib, io, json, shutil, tempfile, time
from pathlib import Path
from eviground.env import get_paths, session_info
from eviground.eval import p6cache, subsets
from eviground.explain import ablation5, evidence, llm, variants, verifier
from eviground.utils import session
sys.path.insert(0, REPO)   # the reporting package sits at the repository root (as notebook 20)
from reporting import ablation5 as stats5

SEED = 42
N_BOOT = 10_000
CU_BALANCE_START = None     # optional on this CPU runtime (about 0.05 CU, estimate)
EST_CU = 0.05
T0 = time.time()
info = session_info(cu_per_hour=session.CU_RATES['cpu'])
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_ablation5_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    N_BOOT, EST_CU = 200, 0.0
paths.ensure()
CK = paths.runs / 'checkpoints'
SUBSETS_FILE = CK / 'eval_subsets.json'
BUNDLES = paths.runs / 'explain' / f'p6_unified_ctx_seed{SEED}'
TAR_NAME = 'p6_images.tar'
CACHE_TAR, CACHE_MAN = paths.runs / 'cache' / TAR_NAME, paths.runs / 'cache' / 'p6_images_manifest.json'
OUT = paths.runs / 'cp6'
OUT.mkdir(parents=True, exist_ok=True)
GROUNDED_JSONL, IMAGE_JSONL = OUT / f'p6_grounded_reports_seed{SEED}.jsonl', OUT / f'p6_image_baseline_seed{SEED}.jsonl'
ANALYSIS = OUT / f'cp6_analysis_seed{SEED}.json'   # notebook 18b's result: what the counts must reproduce
RESULT = OUT / f'ablation5_seed{SEED}.json'
PER_IMAGE_CSV = OUT / f'ablation5_per_image_seed{SEED}.csv'"""

C03 = r"""# Cell 3: in the dry run, a fake P6 and notebook 18's outputs (MockLLM / MockVL); then the pre-flight
if DRY:
    import numpy as np
    from eviground.eval import p6data, subsets
    from eviground.eval.tiled import Item
    rng = np.random.default_rng(0)
    items, part_of = [], {}
    DRY_PROBS = {'edited': {'real': 0.05, 'generated': 0.05, 'edited': 0.9},
                 'real': {'real': 0.8, 'generated': 0.15, 'edited': 0.05},
                 'generated': {'real': 0.1, 'generated': 0.85, 'edited': 0.05}}
    for i in range(6):
        part = ['diffseg_heldout', 'sidset_tampered', 'brgen', 'real', 'generated', 'sidset_tampered'][i]
        img = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
        edited = part in p6data.EDITED_PARTS
        mask = np.zeros((96, 128), bool)
        mask[20:60, 30:90] = True
        meta = {'part': part, 'label': 'edited' if edited else part}
        if i == 5:   # an aspect-mismatched SID-Set mask (flagged, as notebook 15 found 26)
            meta.update(mask_resized_from=[60, 128], mask_aspect_mismatch=True)
        uid = f'dry/{part}/{i}.png'
        items.append(Item(uid, img, mask if edited else None, None, meta)); part_of[uid] = part
        probs = DRY_PROBS['edited' if edited else part]
        mp = np.zeros((96, 128)); mp[20:60, 30:90] = (0.55 if i == 2 else 0.9) * edited   # i == 2: below tau
        rec, rles = evidence.evidence_record(probs, 0.6, mp, mp + rng.random((96, 128)) * 0.1, img)
        evidence.save_bundle(BUNDLES, uid, rec, rles, {'decoder': mp}, probs, 0.6)
    p6data.write_cache(items, CACHE_TAR, CACHE_MAN)
    chosen = [{'uid': u} for u in part_of]
    subsets.save({'P6': subsets._record('P6', chosen, SEED, 'dry', part_of=part_of),
                  'P6_mllm': subsets._record('P6_mllm', chosen[:4], SEED, 'dry')}, SUBSETS_FILE)
    # notebook 18's outputs, written by its own code paths with the mocks (one injected wrong number)
    _recs = [(it.uid, evidence.load_bundle(BUNDLES, it.uid)['evidence']) for it in items]
    with open(GROUNDED_JSONL, 'w') as fh:
        for r in verifier.run_grounded(llm.MockLLM({1: 'bad_number'}), _recs):
            fh.write(json.dumps(r, default=str) + '\n')
    _mllm = items[:4]
    with open(IMAGE_JSONL, 'w') as fh:
        for it, r in zip(_mllm, variants.image_reports(llm.MockVL(), [it.image for it in _mllm])):
            fh.write(json.dumps({'uid': it.uid, **r}) + '\n')
GPU = info.get('gpu_name')
REQUIRED = {} if DRY else {'CP6 analysis (notebook 18b)': ANALYSIS}   # the reproduction check needs it
PREFLIGHT = session.preflight(
    {'notebook': '18c ablation 5 (CPU, no model)', 'runtime': GPU or 'cpu', 'bundles': BUNDLES, 'result file': RESULT},
    paths={'evidence bundles (notebook 14)': BUNDLES, 'P6 image tar': CACHE_TAR, 'P6 tar manifest': CACHE_MAN,
           'eval_subsets.json': SUBSETS_FILE, 'grounded reports (notebook 18)': GROUNDED_JSONL,
           'image-baseline reports (notebook 18)': IMAGE_JSONL, **REQUIRED},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)
STORED = json.loads(SUBSETS_FILE.read_text())
P6, P6_MLLM = STORED['P6'], STORED['P6_mllm']


def check_subset(name, s):   # one unit per image: no uid twice, stored count and hash match the list
    if len(set(s['uids'])) != len(s['uids']):
        raise AssertionError(f'STOP: {name} lists a uid more than once')
    if not subsets.intact(s):
        raise AssertionError(f'STOP: {name} stored count / sha256 do not match its uid list')


for _name, _s in (('P6', P6), ('P6_mllm', P6_MLLM)):
    check_subset(_name, _s)
if DRY:   # a repeated uid stops the run even with a count and hash recomputed over the repeat
    _dup = P6['uids'] + P6['uids'][:1]
    try:
        check_subset('P6 (injected repeat)', {**P6, 'uids': _dup, 'images': len(_dup), 'sha256': subsets.file_list_sha256(_dup)})
        raise RuntimeError('the repeated-uid check did not fire')
    except AssertionError as e:
        print('dry: repeated uid caught ->', e)
LOCAL = paths.local_data / 'p6_cache'
LOCAL_TAR = paths.local_data / TAR_NAME
shutil.copyfile(CACHE_TAR, LOCAL_TAR)
CACHE = p6cache.read_cache(LOCAL_TAR, CACHE_MAN, LOCAL)
RECORDS = {u: evidence.load_bundle(BUNDLES, u)['evidence'] for u in P6['uids']}
print(f"P6 {len(RECORDS)} evidence records, cache {CACHE['images']} images | P6_mllm {P6_MLLM['images']}")"""

C04 = r"""# Cell 4: notebook 18's reports and the ground truth (as notebook 18b), then the subset checks
GROUNDED = {r['uid']: r for r in (json.loads(l) for l in GROUNDED_JSONL.read_text().splitlines() if l.strip())}
IMAGE = {r['uid']: r for r in (json.loads(l) for l in IMAGE_JSONL.read_text().splitlines() if l.strip())}
assert set(GROUNDED) == set(P6['uids']), 'grounded reports are incomplete'
assert set(IMAGE) == set(P6_MLLM['uids']), 'image-baseline reports are incomplete'
GT = {}
for x in p6cache.cached_arrays(P6['uids'], CACHE, LOCAL):
    GT[x['uid']] = {'shape': x['image'].shape[:2], 'mask': x['mask'], 'meta': x['meta']}
    del x
FLAGGED = {u for u, x in GT.items() if p6cache.is_aspect_mismatched(x['meta'], x['shape'])}
LABEL = {u: GT[u]['meta']['label'] for u in P6['uids']}
MASK = {u: GT[u]['mask'] for u in P6['uids']}
print(f'{len(GROUNDED)} grounded, {len(IMAGE)} image-baseline reports | {len(FLAGGED)} flagged SID-Set masks')

# P6_mllm is a subset of P6; one grounded entry per P6 image, and P6_mllm uses those same entries
assert set(P6_MLLM['uids']) <= set(P6['uids']), 'STOP: P6_mllm is not a subset of P6'
_lines = [l for l in GROUNDED_JSONL.read_text().splitlines() if l.strip()]
assert len(_lines) == len(GROUNDED), 'STOP: an image has more than one grounded entry'
def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()
_entry_sha = {json.loads(l)['uid']: _sha(json.loads(l)) for l in _lines}
SUBSET_SAME = all(_sha(GROUNDED[u]) == _entry_sha[u] for u in P6_MLLM['uids'])
assert SUBSET_SAME, 'STOP: the P6_mllm grounded reports differ from the P6 entries'
print(f"P6_mllm ({len(P6_MLLM['uids'])}) is a subset of P6 ({len(P6['uids'])}); its grounded reports are the P6 entries")"""

C05 = r"""# Cell 5: per-image counts of every variant; they must reproduce notebook 18b exactly, else STOP
TEMPLATE_AS_RUN = {u: variants.template_report(RECORDS[u], min_mask_conf=None) for u in P6['uids']}
TEMPLATE_FIXED = {u: variants.template_report(RECORDS[u]) for u in P6['uids']}
VARIANTS = {
    'grounded_final': {u: GROUNDED[u]['final_report'] for u in P6['uids']},
    'no_verifier': {u: GROUNDED[u]['first_report'] for u in P6['uids']},
    'template_as_run': TEMPLATE_AS_RUN,
    'template_fixed': TEMPLATE_FIXED,
}
PIXEL = {u: IMAGE[u]['pixel_report'] for u in P6_MLLM['uids']}
ROWS = []
for name, reps in VARIANTS.items():
    ROWS += ablation5.per_image(reps, P6['uids'], LABEL, MASK, RECORDS, variant=name, flagged=FLAGGED)
for name, all_boxes in (('image_baseline', False), ('image_baseline_all_boxes', True)):
    ROWS += ablation5.per_image(PIXEL, P6_MLLM['uids'], LABEL, MASK, None, variant=name, flagged=FLAGGED,
                                score_all_boxes=all_boxes)
SETS = {'P6': P6['uids'], 'P6_mllm': P6_MLLM['uids']}

if DRY:   # notebook 18b's result in this dry world, written by notebook 18b's own sums (hr_gt_summary)
    def _rows(uids, reports, with_record=True, include_flagged=False):
        for u in uids:
            if u in FLAGGED and not include_flagged:
                continue
            yield reports[u], LABEL[u], GT[u]['mask'], (RECORDS[u] if with_record else None)
    _hrgt = {}
    for scope, uids in SETS.items():
        for inc in (False, True):
            key = f"{scope}{'_incl_mismatched' if inc else ''}"
            _hrgt[key] = {name: verifier.hr_gt_summary(_rows(uids, reps, include_flagged=inc)) for name, reps in VARIANTS.items()}
            if scope == 'P6_mllm':
                _hrgt[key]['image_baseline'] = verifier.hr_gt_summary(_rows(uids, PIXEL, with_record=False, include_flagged=inc))
                _hrgt[key]['image_baseline_all_boxes'] = verifier.hr_gt_summary(
                    _rows(uids, PIXEL, with_record=False, include_flagged=inc), score_all_boxes=True)
    ANALYSIS.write_text(json.dumps({'hr_gt': _hrgt}, indent=1))

def reproduce(rows, target):
    # every (set, variant) of notebook 18b's result, recomputed from the per-image rows
    diffs, checked = {}, 0
    for key, per_variant in target.items():
        scope, inc = key.removesuffix('_incl_mismatched'), key.endswith('_incl_mismatched')
        for name, want in per_variant.items():
            got = ablation5.pooled(ablation5.select([r for r in rows if r['variant'] == name], SETS[scope],
                                                    include_flagged=inc))
            d = ablation5.compare(got, want)
            if d:
                diffs[f'{key}/{name}'] = d
            checked += 1
    return diffs, checked

TARGET = json.loads(ANALYSIS.read_text())['hr_gt']
EXPECTED = {k: set(VARIANTS) | ({'image_baseline', 'image_baseline_all_boxes'} if k.startswith('P6_mllm') else set())
            for k in ('P6', 'P6_incl_mismatched', 'P6_mllm', 'P6_mllm_incl_mismatched')}
assert {k: set(v) for k, v in TARGET.items()} == EXPECTED, f'STOP: {ANALYSIS.name} has other sets or variants'
DIFFS, CHECKED = reproduce(ROWS, TARGET)
for k, d in DIFFS.items():
    print('DIFFERS', k, d)
if DIFFS:
    raise RuntimeError(f'STOP: {len(DIFFS)} of {CHECKED} pooled results differ from {ANALYSIS.name}; nothing computed')
print(f'reproduced {ANALYSIS.name}: {CHECKED} of {CHECKED} (set, variant) results, counts exact, rates within {ablation5.RATE_TOL}')
for key in ('P6', 'P6_mllm'):
    for name in TARGET[key]:
        print(f"  {key:8} {name:26} HR-GT {TARGET[key][name]['hr_gt']}")

if DRY:   # the STOP rule fires on one changed count
    _bad = [dict(r) for r in ROWS]
    _bad[0]['wrong'] += 1
    assert reproduce(_bad, TARGET)[0], 'the reproduction check missed a changed count'"""

C06 = r"""# Cell 6: the statistics, n per comparison, result files, compute record, release
STATS = stats5.analyse(ROWS, SETS, n_boot=N_BOOT, seed=SEED)
N_P6 = sum(u not in FLAGGED for u in P6['uids'])
N_MLLM = sum(u not in FLAGGED for u in P6_MLLM['uids'])
N_EXPECTED = {'no_verifier': N_P6, 'template_fixed': N_P6, 'image_shown': N_MLLM, 'template_as_run': N_P6,
              'image_shown_all_boxes': N_MLLM, 'common_no_verifier': N_MLLM, 'common_template_fixed': N_MLLM}
assert STATS['n'] == N_EXPECTED, (STATS['n'], N_EXPECTED)
print(f"n after excluding {len(FLAGGED)} flagged masks: P6 {N_P6} of {len(P6['uids'])}, P6_mllm {N_MLLM} of {len(P6_MLLM['uids'])}")
print('n per comparison:', STATS['n'])
print('Holm family (HR-GT; diff = grounded final - variant, negative = grounded final better):')
for f in STATS['family']:
    print(f"  {f['id']:16} {f['set']:8} n {f['n']}  diff {f['estimate']} [{f['lo']}, {f['hi']}]  "
          f"p {f['p_display']}  Holm p {f['p_holm']}")

buf = io.StringIO()
w = csv.DictWriter(buf, fieldnames=stats5.CSV_FIELDS, extrasaction='ignore', lineterminator='\n')
w.writeheader()
w.writerows(ROWS)
PER_IMAGE_CSV.write_text(buf.getvalue())
CSV_SHA = hashlib.sha256(PER_IMAGE_CSV.read_bytes()).hexdigest()
RESULT_DATA = {
    'step': 'ablation 5 (ANALYSIS_PLAN, 15 Dec 2026 clarification)', 'dry_run': DRY, 'branch': BRANCH, 'seed': SEED,
    'session': info,
    'inputs': {'grounded': GROUNDED_JSONL.name, 'image_baseline': IMAGE_JSONL.name, 'analysis': ANALYSIS.name,
               'analysis_sha256': hashlib.sha256(ANALYSIS.read_bytes()).hexdigest()},
    'checks': {'p6_mllm_subset_of_p6': True, 'p6_mllm_grounded_entries_identical': SUBSET_SAME,
               'reproduced': {'results': CHECKED, 'differences': 0, 'counts': 'exact', 'rate_tolerance': ablation5.RATE_TOL}},
    'flagged_sidset_masks': len(FLAGGED), 'images': {'P6': len(P6['uids']), 'P6_mllm': len(P6_MLLM['uids'])},
    'per_image_csv': {'name': PER_IMAGE_CSV.name, 'sha256': CSV_SHA, 'rows': len(ROWS)},
    **STATS,
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
}
RESULT.write_text(json.dumps(RESULT_DATA, indent=1, default=str))
print('saved', RESULT, 'and', PER_IMAGE_CSV, '| CSV SHA-256', CSV_SHA)
COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name='compute_ablation5.json', balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU})
if DRY:
    assert len(ROWS) == 4 * len(P6['uids']) + 2 * len(P6_MLLM['uids'])
    assert N_P6 == len(P6['uids']) - 1 and N_MLLM == len(P6_MLLM['uids'])   # the dry flagged mask is outside P6_mllm
    assert [f['id'] for f in STATS['family']] == ['no_verifier', 'template_fixed', 'image_shown']
    assert all(0 < f['p'] <= 1 and f['p_holm'] >= f['p'] for f in STATS['family'])
    _back = json.loads(RESULT.read_text())
    assert _back['per_image_csv']['sha256'] == hashlib.sha256(PER_IMAGE_CSV.read_bytes()).hexdigest()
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
]

if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS))
