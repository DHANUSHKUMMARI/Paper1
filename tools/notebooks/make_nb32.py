"""Generator for ``notebooks/32_multi_region_check.ipynb``: the multi-region check (post hoc,
descriptive; Dhanush, 24 Dec 2026). CPU only: it reads notebook 15's P6 image cache (ground-truth
masks) and notebook 14's evidence bundles (the predicted ``E`` regions the reports cite); no model
runs. The rules are in ``reporting/multiregion.py``. Change notebook 32 only here, then run
``python tools/notebooks/make_nb32.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# cell 1 (clone / install, CPU) is notebook 20's
from make_nb20 import C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/32_multi_region_check.ipynb"

C00 = r"""# 32 · Multi-region check on P6 (CPU runtime; post hoc, descriptive)

**Question (Dhanush, 24 Dec 2026):** when an image is edited in more than one place, do the predicted edit regions the reports cite (`E1`, `E2`, ...) cover each edited place? **Post hoc and descriptive:** not part of the pre-registered analysis, with no test and no tuning. Every output carries this label.

**Inputs, checked before anything is read:**
- notebook 15's P6 image cache (ground-truth masks): the tar is checked against its manifest, and its SHA-256 against the value notebook 29's manifest chains to tag `v1.0-results`;
- notebook 14's evidence bundles (the seed-42 unified model): all 4,500 files must give the folder SHA-256 notebook 29 recorded (verified there by reproduction). Each sampled bundle's region values must also be reproduced from its image.

**Rules (fixed in `reporting/multiregion.py` before the run):**
- a ground-truth region is a connected part of the mask covering at least 0.5% of the image, the same rule as the predicted regions;
- the sample is up to 30 P6 images with two or more such regions, ordered by a seeded hash (seed 42), drawn before any prediction is read;
- a region is *found* when the predicted `E` regions cover at least half of its pixels; each region's coverage is reported too.

**Outputs:** `Paper 1/runs/report/multi_region_check.json` (the counts, every sampled image's rows, the input hashes) and `multi_region_check.csv` (one row per ground-truth region). No image is shown or saved.

**Compute:** CPU only, cap 0.1 CU by balance."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
CU_BALANCE_START = None   # REQUIRED on a paid runtime: the balance Colab shows now
CAP_CU = 0.1              # CPU only
import collections, csv, datetime, hashlib, json, shutil, tempfile, time
from pathlib import Path
import numpy as np
from eviground.env import get_paths, session_info
from eviground.eval import p6cache
from eviground.explain import evidence, regions
from eviground.utils import session
from reporting import claimflow, multiregion as mr
from reporting.figinputs import sha256_file

def runtime_start():
    # when this runtime started (Colab bills from then): now minus the VM's uptime, as notebooks 19b and 31
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


T0 = time.time() if DRY else runtime_start()
RATE = session.CU_RATES['cpu']
info = session_info(cu_per_hour=RATE)


def check_cap():
    # the cap enforced during the run (Codex on #179): stop before CAP_CU, by rate from the runtime's start
    used = (time.time() - T0) / 3600 * RATE
    if used >= CAP_CU:
        raise RuntimeError(f'cap: {used:.3f} CU used of {CAP_CU} CU: stop (nothing is saved; tell Claude)')
    return used

paths = get_paths()
SEED, N_SAMPLE = mr.SEED, mr.N_SAMPLE
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_multiregion_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    N_SAMPLE = 3
    CU_BALANCE_START = 50.0
paths.ensure()
P6_TAR, P6_MAN = paths.runs / 'cache' / 'p6_images.tar', paths.runs / 'cache' / 'p6_images_manifest.json'
BUNDLES = paths.runs / 'explain' / f'p6_unified_ctx_seed{SEED}'
FIG_MANIFEST = paths.runs / 'figures' / 'figures_manifest.json'   # notebook 29's input record
OUT = paths.runs / 'report'
OUT.mkdir(parents=True, exist_ok=True)
assert CU_BALANCE_START is not None, 'type CU_BALANCE_START (cell 2)'
PREFLIGHT = session.preflight({'notebook': '32 multi-region check (post hoc, descriptive)', 'cap (CU)': CAP_CU},
                              paths={'P6 cache': P6_TAR, 'P6 cache manifest': P6_MAN, 'bundles': BUNDLES,
                                     'notebook 29 manifest': FIG_MANIFEST} if not DRY else {},
                              est_cu=0.05, cu_left=CU_BALANCE_START)
print('commit', info['git_commit'], '| sample', N_SAMPLE, '| seed', SEED)"""

C03 = r"""# Cell 3: in the dry run, a fake P6 cache, fake bundles and a fake notebook 29 manifest
if DRY:
    from eviground.eval import p6data
    from eviground.eval.tiled import Item
    rng = np.random.default_rng(0)
    items, preds = [], {}
    for k in range(6):
        img = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
        mask = np.zeros((64, 64), dtype=bool)
        mask[2:14, 2:14] = True
        if k % 2 == 0:
            mask[40:52, 40:52] = True                       # a second edited region
        items.append(Item(f'diffseg30k/fake{k}.png', img, mask))
        prob = np.zeros((64, 64), dtype=np.float32)
        prob[2:14, 2:14] = 0.9                               # the first region is always predicted
        preds[items[-1].uid] = (img, prob)
    items.append(Item('sidset/real0.png', (rng.random((64, 64, 3)) * 255).astype(np.uint8)))   # no mask
    p6data.write_cache(items, P6_TAR, P6_MAN)
    for uid, (img, prob) in preds.items():
        probs = {'real': 0.05, 'generated': 0.05, 'edited': 0.9}
        rec, rles = evidence.evidence_record(probs, 0.5, prob, prob, img)
        evidence.save_bundle(BUNDLES, uid, rec, rles, {'mask': prob, 'attr': prob}, probs, 0.5)
    evidence.save_bundle(BUNDLES, 'sidset/real0.png', *evidence.evidence_record(
        {'real': 0.9, 'generated': 0.05, 'edited': 0.05}, 0.5, np.zeros((64, 64)), np.zeros((64, 64)), items[-1].image),
        {'mask': np.zeros((64, 64))}, {'real': 0.9, 'generated': 0.05, 'edited': 0.05}, 0.5)
    _files = sorted(BUNDLES.iterdir(), key=lambda q: q.name)
    _lines = ''.join(f'{p.name} {sha256_file(p)}\n' for p in _files)
    FIG_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    FIG_MANIFEST.write_text(json.dumps({'inputs': {
        'p6_tar': {'sha256': json.loads(P6_MAN.read_text())['tar_sha256']},
        'evidence_bundles': {'sha256': hashlib.sha256(_lines.encode()).hexdigest(), 'files': len(_files)}}}))"""

C04 = r"""# Cell 4: the input gate (nothing is read for the analysis unless every check passes)
FIG = json.loads(FIG_MANIFEST.read_text())['inputs']
P6_LOCAL = paths.local_data / 'p6_images.tar'
shutil.copyfile(P6_TAR, P6_LOCAL)
CACHE_DIR = paths.local_data / 'p6_cache'
P6M = p6cache.read_cache(P6_LOCAL, P6_MAN, CACHE_DIR)           # the tar and every member against the manifest
assert P6M['tar_sha256'] == FIG['p6_tar']['sha256'], 'the P6 cache is not the one notebook 29 chained to the tag: stop'
def check_bundles(want):
    # notebook 29's rule (figinputs.post_hoc_files): one SHA-256 over each file's name and SHA-256, sorted
    stems = {evidence._stem(u) for u in P6M['entries']}
    files = sorted((p for p in BUNDLES.iterdir() if p.name.split('.')[0] in stems), key=lambda q: q.name)
    assert len(files) == want['files'], f"{len(files)} bundle files, notebook 29 had {want['files']}"
    sha = hashlib.sha256(''.join(f'{p.name} {sha256_file(p)}\n' for p in files).encode()).hexdigest()
    assert sha == want['sha256'], 'the bundles differ from the ones notebook 29 verified: stop'
    return sha, len(files)


check_cap()
BUNDLES_SHA, N_BUNDLE_FILES = check_bundles(FIG['evidence_bundles'])
check_cap()
INPUTS = {'p6_tar_sha256': P6M['tar_sha256'], 'bundles_sha256': BUNDLES_SHA, 'bundle_files': N_BUNDLE_FILES,
          'recorded_in': 'runs/figures/figures_manifest.json (notebook 29): p6_tar chained to v1.0-results; bundles post hoc, verified by reproduction'}
print('inputs verified:', {k: (v[:16] if isinstance(v, str) else v) for k, v in INPUTS.items() if k != 'recorded_in'})"""

C05 = r"""# Cell 5: ground-truth regions on every masked P6 image; the seeded sample; coverage by the predicted E regions
COUNTS = {'masked': 0, 'excluded_flagged_or_shape': 0, 'one_region': 0, 'no_region_over_min': 0, 'multi_region': 0}
MULTI = {}
_masked = [u for u, rec in P6M['entries'].items() if 'mask' in rec]
for a in p6cache.cached_arrays(_masked, P6M, CACHE_DIR):
    check_cap()
    COUNTS['masked'] += 1
    if p6cache.is_aspect_mismatched(a['meta'], a['image'].shape) or a['mask'].shape != a['image'].shape[:2]:
        COUNTS['excluded_flagged_or_shape'] += 1
        continue
    n = len(mr.gt_regions(a['mask']))
    if n >= 2:
        COUNTS['multi_region'] += 1
        MULTI[a['uid']] = mr.source_of(a['uid'])
    elif n == 1:
        COUNTS['one_region'] += 1
    else:
        COUNTS['no_region_over_min'] += 1
COUNTS['multi_region_by_source'] = dict(sorted(collections.Counter(MULTI.values()).items()))
CHOSEN = mr.sample(MULTI, N_SAMPLE, seed=SEED)                   # drawn before any prediction is read
print('masked P6 images:', COUNTS)
print(f'sample: {len(CHOSEN)} of {len(MULTI)} multi-region images (seed {SEED})')
ROWS, BAD = [], []
for a in p6cache.cached_arrays(CHOSEN, P6M, CACHE_DIR):
    check_cap()
    b = evidence.load_bundle(BUNDLES, a['uid'])
    BAD += claimflow.region_mismatches(a['uid'], b['evidence'], b['regions'], a['image'])   # the bundle matches its image
    ROWS.append(mr.image_row(a['uid'], mr.gt_regions(a['mask']), b['regions']))
assert not BAD, f'{len(BAD)} stored region values not reproduced from their images: stop ({BAD[:2]})'
SUMMARY = mr.summary(ROWS)
print(json.dumps(SUMMARY, indent=1))
for r in ROWS:
    print(f"  {r['uid']}: {r['found']} of {r['gt_regions']} found | E regions {r['pred_e_regions']} | coverage",
          [g['coverage'] for g in r['gt']])"""

C06 = r"""# Cell 6: outputs and the compute record
RESULT = OUT / 'multi_region_check.json'
RESULT.write_text(json.dumps({
    'step': 'multi-region check on P6', 'label': mr.LABEL, 'dry_run': DRY, 'seed': SEED, 'n_sample': N_SAMPLE,
    'rules': {'min_frac': regions.MIN_FRAC, 'found_at': mr.FOUND_AT, 'regions_counted': 'E (predicted edits) only'},
    'inputs': INPUTS, 'counts': COUNTS, 'chosen': CHOSEN, 'summary': SUMMARY, 'rows': ROWS, 'session': info,
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}, indent=1, default=str))
with open(OUT / 'multi_region_check.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['uid', 'source', 'region', 'area_frac', 'coverage', 'found', 'pred_e_regions'])
    for r in ROWS:
        for i, g in enumerate(r['gt'], start=1):
            w.writerow([r['uid'], r['source'], i, g['area_frac'], g['coverage'], g['found'], r['pred_e_regions']])
print('saved', RESULT)
COMPUTE = session.finish(OUT, T0, gpu='cpu', name='compute_multi_region_check.json', balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'cap_cu': CAP_CU})
if DRY:
    assert COUNTS['masked'] == 6 and COUNTS['multi_region'] == 3 and COUNTS['one_region'] == 3, COUNTS
    assert len(ROWS) == 3 and all(r['gt_regions'] == 2 and r['found'] == 1 for r in ROWS), ROWS
    assert SUMMARY['all']['gt_found'] == 3 and SUMMARY['all']['images_all_found'] == 0, SUMMARY
    _t0 = T0                                                         # the cap guard stops a run over the cap
    T0 = time.time() - 2 * 3600 * CAP_CU / RATE
    try:
        check_cap()
        raise RuntimeError('a run over the cap was not stopped')
    except RuntimeError as e:
        assert str(e).startswith('cap:'), e
        print('dry run, cap guard stops:', str(e)[:50])
    T0 = _t0
    try:                                                             # a changed bundle folder must stop the gate
        check_bundles({**FIG['evidence_bundles'], 'sha256': '0' * 64})
        raise RuntimeError('a changed bundle folder was not caught')
    except AssertionError as e:
        print('dry run, changed bundles caught:', str(e)[:60])
RELEASED = session.release(DRY)"""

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
    sys.exit(main(TARGET, CELLS, metadata={**METADATA}))
