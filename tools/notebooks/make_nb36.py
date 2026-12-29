"""Generator for ``notebooks/36_verifier_v2_inputs.ipynb``: the inputs of the verifier v2 study
(post hoc; ANALYSIS_PLAN amendment of 29 Dec 2026). CPU only, no model and no language model: it
exports notebook 14's evidence records as one JSONL and, per P6 image and record region, the share
of the region's box inside the true edit mask, so the study can run without the P6 image cache.
No pixel is written. Change notebook 36 only here, then run ``python tools/notebooks/make_nb36.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# cell 1 (clone / install, CPU) is notebook 20's
from make_nb20 import C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/36_verifier_v2_inputs.ipynb"

C00 = r"""# 36 · Verifier v2 inputs (CPU runtime; post hoc, no pixels written)

**Why (ANALYSIS_PLAN amendment, 29 Dec 2026):** the verifier v2 study runs on the saved P6 reports and needs, for each claim, the evidence record it cites and whether each cited region lies inside the true edit. Those live in 1,500 bundle files and in the P6 image cache. This notebook exports them as two small files. **It writes no image and no mask**, only numbers.

**Inputs, checked before anything is read:**
- notebook 15's P6 image cache: the tar against its manifest, and its SHA-256 against the value notebook 29's manifest chains to tag `v1.0-results`;
- notebook 14's evidence bundles: the folder SHA-256 notebook 29 recorded;
- `p6_grounded_reports_seed42.jsonl`: the SHA-256 notebook 29 recorded.

**Gate (STOP, no tolerance):** with the exported region shares, the v1 HR-GT of the grounded final reports and of the first pass (no verifier) must equal the hashed CP6 values: checkable and wrong claims, images, verdict and region parts.

**Outputs** (`Paper 1/runs/verifier_v2/`):
- `p6_evidence_records_seed42.jsonl`: uid, part, label, flagged and the evidence record;
- `p6_region_truth_seed42.csv`: uid, region, box, share of the box inside the true mask, whether a mask exists;
- `verifier_v2_inputs.json`: input hashes, counts and the gate's result.

**Compute:** CPU only, cap 0.3 CU by balance."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
CU_BALANCE_START = None   # REQUIRED on a paid runtime: the balance Colab shows now
CAP_CU = 0.3              # CPU only
import csv, datetime, hashlib, json, shutil, tempfile, time
from pathlib import Path
import numpy as np
from eviground.env import get_paths, session_info
from eviground.eval import p6cache, p6data
from eviground.explain import ablation5, evidence, verifier
from eviground.utils import session
from reporting import claimflow, registry
from reporting.figinputs import sha256_file


def runtime_start():
    # when this runtime started (Colab bills from then): now minus the VM's uptime, as notebook 32
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


T0 = time.time() if DRY else runtime_start()
RATE = session.CU_RATES['cpu']
info = session_info(cu_per_hour=RATE)


def check_cap():
    used = (time.time() - T0) / 3600 * RATE
    if used >= CAP_CU:
        raise RuntimeError(f'cap: {used:.3f} CU used of {CAP_CU} CU: stop (nothing is saved; tell Claude)')
    return used


SEED = 42
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_verifier_v2_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 50.0
paths.ensure()
P6_TAR, P6_MAN = paths.runs / 'cache' / 'p6_images.tar', paths.runs / 'cache' / 'p6_images_manifest.json'
BUNDLES = paths.runs / 'explain' / f'p6_unified_ctx_seed{SEED}'
GROUNDED = paths.runs / 'cp6' / f'p6_grounded_reports_seed{SEED}.jsonl'
RECORD_INDEX = 'p6_records.jsonl'   # notebook 14's index of the P6 images (uid, part)
ABL5_CSV = paths.runs / 'cp6' / f'ablation5_per_image_seed{SEED}.csv'
CP6_ANALYSIS = paths.runs / 'cp6' / f'cp6_analysis_seed{SEED}.json'
FIG_MANIFEST = paths.runs / 'figures' / 'figures_manifest.json'   # notebook 29's input record
OUT = paths.runs / 'verifier_v2'
OUT.mkdir(parents=True, exist_ok=True)
assert CU_BALANCE_START is not None, 'type CU_BALANCE_START (cell 2)'
PREFLIGHT = session.preflight({'notebook': '36 verifier v2 inputs (post hoc)', 'cap (CU)': CAP_CU},
                              paths={'P6 cache': P6_TAR, 'P6 cache manifest': P6_MAN, 'bundles': BUNDLES,
                                     'reports': GROUNDED, 'ablation 5 rows': ABL5_CSV, 'CP6 analysis': CP6_ANALYSIS,
                                     'notebook 29 manifest': FIG_MANIFEST} if not DRY else {},
                              est_cu=0.1, cu_left=CU_BALANCE_START)
print('commit', info['git_commit'], '| seed', SEED)"""

C03 = r"""# Cell 3: in the dry run, the fake CP6 world (reports, bundles, hashed counts), a fake P6 cache and manifests
if DRY:
    from eviground.eval.tiled import Item
    from reporting import figfake
    _, _parts = figfake.ablation5_per_image()
    _flagged = ['u7']
    W = figfake.cp6_world(paths.root, _parts, _flagged)
    p6data.write_cache([Item(u, W['images'][u], W['mask'][u]) for u in sorted(_parts)], P6_TAR, P6_MAN)
    (BUNDLES / RECORD_INDEX).write_text(''.join(json.dumps({'uid': u, 'part': p}) + '\n' for u, p in sorted(_parts.items())))
    with open(ABL5_CSV, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['uid', 'variant', 'flagged'])
        w.writerows([u, 'grounded_final', int(u in _flagged)] for u in sorted(_parts))
    _files = sorted((p for p in BUNDLES.iterdir() if p.name != RECORD_INDEX), key=lambda q: q.name)
    FIG_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    FIG_MANIFEST.write_text(json.dumps({'inputs': {
        'p6_tar': {'sha256': json.loads(P6_MAN.read_text())['tar_sha256']},
        'p6_grounded_reports': {'sha256': sha256_file(GROUNDED)},
        'ablation5_per_image': {'sha256': sha256_file(ABL5_CSV)},
        'cp6_analysis': {'sha256': sha256_file(CP6_ANALYSIS)},
        'evidence_bundles': {'sha256': hashlib.sha256(''.join(f'{p.name} {sha256_file(p)}\n' for p in _files).encode()).hexdigest(),
                             'files': len(_files)}}}))"""

C04 = r"""# Cell 4: the input gate (nothing is exported unless every check passes)
FIG = json.loads(FIG_MANIFEST.read_text())['inputs']
P6_LOCAL = paths.local_data / 'p6_images.tar'
shutil.copyfile(P6_TAR, P6_LOCAL)
CACHE_DIR = paths.local_data / 'p6_cache'
P6M = p6cache.read_cache(P6_LOCAL, P6_MAN, CACHE_DIR)           # the tar and every member against the manifest
assert P6M['tar_sha256'] == FIG['p6_tar']['sha256'], 'the P6 cache is not the one notebook 29 chained to the tag: stop'
REPORTS_SHA = sha256_file(GROUNDED)
assert REPORTS_SHA == FIG['p6_grounded_reports']['sha256'], 'the reports differ from the ones notebook 29 checked: stop'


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
RESULTS = claimflow.read_reports(GROUNDED.read_text())
PARTS = {json.loads(l)['uid']: json.loads(l)['part'] for l in (BUNDLES / RECORD_INDEX).read_text().splitlines() if l.strip()}
LABELS = {u: ('edited' if p in p6data.EDITED_PARTS else p) for u, p in PARTS.items()}
# the flagged list and the hashed CP6 summary must be the files notebook 29 chained to the tag (Codex on #223)
for _key, _path in (('ablation5_per_image', ABL5_CSV), ('cp6_analysis', CP6_ANALYSIS)):
    assert sha256_file(_path) == FIG[_key]['sha256'], f'{_path.name} is not the file notebook 29 recorded: stop'
FLAGGED = sorted({r['uid'] for r in registry.read_csv(ABL5_CSV) if r['flagged'] in ('1', 'True', 'true')})
UIDS = [r['uid'] for r in RESULTS]
assert set(UIDS) == set(PARTS) == set(P6M['entries']), 'reports, records and the P6 cache list other images: stop'
INPUTS = {'p6_tar_sha256': P6M['tar_sha256'], 'bundles_sha256': BUNDLES_SHA, 'bundle_files': N_BUNDLE_FILES,
          'reports_sha256': REPORTS_SHA, 'ablation5_csv_sha256': sha256_file(ABL5_CSV),
          'cp6_analysis_sha256': sha256_file(CP6_ANALYSIS), 'images': len(UIDS), 'flagged': len(FLAGGED),
          'recorded_in': 'runs/figures/figures_manifest.json (notebook 29)'}
print('inputs verified:', {k: (v[:16] if isinstance(v, str) else v) for k, v in INPUTS.items() if k != 'recorded_in'})"""

C05 = r"""# Cell 5: records and region shares; the v1 HR-GT must reproduce the hashed CP6 values (no tolerance)
RECORDS, TRUTH, ROWS = {}, {}, []
for a in p6cache.cached_arrays(sorted(UIDS), P6M, CACHE_DIR):
    check_cap()
    u = a['uid']
    RECORDS[u] = evidence.load_bundle(BUNDLES, u)['evidence']
    TRUTH[u] = a['mask']
    for e in RECORDS[u].get('regions', []):
        share = 0.0 if a['mask'] is None else verifier.box_inside_fraction(e['bbox'], a['mask'])
        ROWS.append({'uid': u, 'region': e['id'], 'bbox': json.dumps(e['bbox']), 'inside_share': repr(float(share)),
                     'mask_present': int(a['mask'] is not None)})
KEEP = [u for u in sorted(UIDS) if u not in set(FLAGGED)]
HASHED = json.loads(CP6_ANALYSIS.read_text())['hr_gt']['P6']
GATE = {}
for variant, key in (('grounded_final', 'final_report'), ('no_verifier', 'first_report')):
    reps = {r['uid']: r[key] for r in RESULTS}
    got = ablation5.pooled(ablation5.per_image(reps, KEEP, LABELS, TRUTH, RECORDS, variant=variant))
    want = HASHED[variant]
    keys = ('images', 'checkable_claims', 'wrong_claims')
    same = all(got[k] == want[k] for k in keys) and got['region_claims'] == want['region_claims'] \
        and got['verdict_claims'] == want['verdict_claims']
    GATE[variant] = {'reproduced': same, **{k: got[k] for k in keys}}
    assert same, f'v1 HR-GT ({variant}) not reproduced: {got} vs {want}: stop'
print('v1 HR-GT reproduced:', GATE)"""

C06 = r"""# Cell 6: outputs (numbers only) and the compute record
with open(OUT / f'p6_evidence_records_seed{SEED}.jsonl', 'w') as fh:
    for u in sorted(UIDS):
        fh.write(json.dumps({'uid': u, 'part': PARTS[u], 'label': LABELS[u], 'flagged': u in set(FLAGGED),
                             'evidence': RECORDS[u]}) + '\n')
with open(OUT / f'p6_region_truth_seed{SEED}.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['uid', 'region', 'bbox', 'inside_share', 'mask_present'])
    w.writeheader()
    w.writerows(ROWS)
OUTPUTS = {p.name: sha256_file(p) for p in (OUT / f'p6_evidence_records_seed{SEED}.jsonl', OUT / f'p6_region_truth_seed{SEED}.csv')}
(OUT / 'verifier_v2_inputs.json').write_text(json.dumps({
    'step': 'verifier v2 inputs (post hoc, 29 Dec 2026)', 'dry_run': DRY, 'seed': SEED, 'inputs': INPUTS,
    'gate': GATE, 'outputs': OUTPUTS, 'regions': len(ROWS), 'session': info,
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}, indent=1, default=str))
print('saved', {k: v[:16] for k, v in OUTPUTS.items()}, '| regions', len(ROWS))
COMPUTE = session.finish(OUT, T0, gpu='cpu', name='compute_verifier_v2_inputs.json', balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'cap_cu': CAP_CU})
if DRY:
    assert all(g['reproduced'] for g in GATE.values()) and len(RECORDS) == len(UIDS), GATE"""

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
