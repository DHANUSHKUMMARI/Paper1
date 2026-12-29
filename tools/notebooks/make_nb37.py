"""Generator for ``notebooks/37_true_regions.ipynb``: the true edited regions of the P6 images, for
the region-level recall of the report scores (post hoc; ANALYSIS_PLAN amendment of 29 Dec 2026,
item 2b). CPU only, no model and no language model. Per unflagged edited P6 image it exports the
pixel count of each connected component of the true mask and, per evidence-record region, the
share of the region's box inside each component. No pixel is written. Change notebook 37 only
here, then run ``python tools/notebooks/make_nb37.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# cell 1 (clone / install, CPU) is notebook 20's; cells 3 and 4 (dry-run world, input gate) are notebook 36's
from make_nb20 import C01  # noqa: E402
from make_nb36 import C02 as NB36_C02  # noqa: E402
from make_nb36 import C03, C04  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/37_true_regions.ipynb"

C00 = r"""# 37 · True edited regions for the recall of the report scores (CPU runtime; post hoc, no pixels written)

**Why (ANALYSIS_PLAN amendment, 29 Dec 2026, item 2b):** region-level recall needs the true edited regions, which only the masks hold. This notebook exports, per unflagged edited P6 image, the size of each true region and how much of each evidence-record box lies inside it. **It writes no image and no mask**, only numbers.

**Definitions (fixed in the amendment):**
- true edited regions: the 8-connected components of the true mask with at least 0.1% of the image's pixels; smaller ones are counted, not scored;
- for every region of the evidence record, the share of its box inside each true region (`verifier.box_inside_fraction`, per component).

**Inputs, checked before anything is read:** the same gate as notebook 36 (the P6 cache, the evidence bundles, the reports, the flagged list and the CP6 summary against notebook 29's recorded SHA-256), plus notebook 36's region shares against the SHA-256 notebook 36 recorded.

**Gate (STOP, no tolerance):** for every region, the per-component shares, summed over all components (small ones included), must equal notebook 36's share of the box inside the whole mask.

**Output** (`Paper 1/runs/verifier_v2/`): `p6_true_regions_seed42.json`, with the components and shares, the inputs and the gate's result.

**Compute:** CPU only, cap 0.3 CU by balance."""

C02 = (
    NB36_C02.replace("# Cell 2: settings", "# Cell 2: settings (notebook 37)")
    .replace("eviground_verifier_v2_dry", "eviground_true_regions_dry")
    .replace("'36 verifier v2 inputs (post hoc)'", "'37 true regions (post hoc)'")
    + r"""
NB36_TRUTH = OUT / f'p6_region_truth_seed{SEED}.csv'
NB36_RECORD = OUT / 'verifier_v2_inputs.json'
MIN_SHARE = 0.001        # a true region has at least 0.1% of the image's pixels (amendment, 29 Dec 2026)
from scipy import ndimage
EIGHT = np.ones((3, 3), dtype=int)"""
)

C04B = r"""# Cell 4b: in the dry run, notebook 36's outputs for the fake world (its region shares and their record)
if DRY:
    _rows = []
    for _a in p6cache.cached_arrays(sorted(UIDS), P6M, CACHE_DIR):
        for _e in evidence.load_bundle(BUNDLES, _a['uid'])['evidence'].get('regions', []):
            _s = 0.0 if _a['mask'] is None else verifier.box_inside_fraction(_e['bbox'], _a['mask'])
            _rows.append({'uid': _a['uid'], 'region': _e['id'], 'bbox': json.dumps(_e['bbox']),
                          'inside_share': repr(float(_s)), 'mask_present': int(_a['mask'] is not None)})
    with open(NB36_TRUTH, 'w', newline='') as fh:
        _w = csv.DictWriter(fh, fieldnames=['uid', 'region', 'bbox', 'inside_share', 'mask_present'])
        _w.writeheader()
        _w.writerows(_rows)
    NB36_RECORD.write_text(json.dumps({'outputs': {NB36_TRUTH.name: sha256_file(NB36_TRUTH)}}))"""

C05 = r"""# Cell 5: notebook 36's region shares (hash-checked), then the true regions of every unflagged edited image
assert sha256_file(NB36_TRUTH) == json.loads(NB36_RECORD.read_text())['outputs'][NB36_TRUTH.name], \
    "notebook 36's region shares differ from the file it recorded: stop"
NB36 = {(r['uid'], r['region']): r['inside_share'] for r in registry.read_csv(NB36_TRUTH)}
EDITED = [u for u in sorted(UIDS) if u not in set(FLAGGED) and LABELS[u] == 'edited']


def box_counts(box, lab, n):
    # mask pixels of each component inside the box, and the box area (verifier.box_inside_fraction's rule)
    h, w = lab.shape
    bx0, by0 = int(round(box[0])), int(round(box[1]))
    bx1, by1 = int(round(box[0] + box[2])), int(round(box[1] + box[3]))
    area = (bx1 - bx0) * (by1 - by0)
    x0, y0, x1, y1 = max(0, bx0), max(0, by0), min(w, bx1), min(h, by1)
    if area <= 0 or x1 <= x0 or y1 <= y0:
        return np.zeros(n + 1, dtype=np.int64), max(area, 0)
    return np.bincount(lab[y0:y1, x0:x1].ravel(), minlength=n + 1), area


TRUE, MISMATCH = {}, []
for a in p6cache.cached_arrays(EDITED, P6M, CACHE_DIR):
    check_cap()
    u, mask = a['uid'], np.asarray(a['mask'], dtype=bool)
    lab, n = ndimage.label(mask, structure=EIGHT)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    keep = [k for k in range(n) if sizes[k] >= MIN_SHARE * mask.size]
    inside = {}
    for e in evidence.load_bundle(BUNDLES, u)['evidence'].get('regions', []):
        cnt, area = box_counts(e['bbox'], lab, n)
        whole = 0.0 if area <= 0 else float(cnt[1:].sum()) / area
        if repr(float(verifier.box_inside_fraction(e['bbox'], mask))) != NB36[(u, e['id'])] or \
                repr(whole) != NB36[(u, e['id'])]:
            MISMATCH.append((u, e['id']))
        inside[e['id']] = [0.0 if area <= 0 else float(cnt[k + 1]) / area for k in keep]
    TRUE[u] = {'pixels': int(mask.size), 'sizes': [int(sizes[k]) for k in keep], 'small': n - len(keep), 'inside': inside}
assert not MISMATCH, f'{len(MISMATCH)} regions do not reproduce notebook 36 (first {MISMATCH[:3]}): stop'
print('edited images', len(TRUE), '| true regions', sum(len(t['sizes']) for t in TRUE.values()),
      '| small components', sum(t['small'] for t in TRUE.values()))"""

C06 = r"""# Cell 6: output (numbers only) and the compute record
OUT_FILE = OUT / f'p6_true_regions_seed{SEED}.json'
OUT_FILE.write_text(json.dumps({
    'step': 'true regions for the report scores (post hoc, 29 Dec 2026, item 2b)', 'dry_run': DRY, 'seed': SEED,
    'min_share': MIN_SHARE, 'connectivity': 8, 'inputs': {**INPUTS, 'nb36_region_truth_sha256': sha256_file(NB36_TRUTH)},
    'gate': {'regions_checked': sum(len(t['inside']) for t in TRUE.values()), 'mismatches': len(MISMATCH)},
    'images': TRUE, 'session': info,
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}, default=str))
print('saved', OUT_FILE.name, sha256_file(OUT_FILE)[:16])
COMPUTE = session.finish(OUT, T0, gpu='cpu', name='compute_true_regions.json', balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'cap_cu': CAP_CU})
if DRY:
    assert TRUE and not MISMATCH, (len(TRUE), MISMATCH)"""

CELLS = [
    md("c00", C00),
    code("c01", C01),
    code("c02", C02),
    code("c03", C03),
    code("c04", C04),
    code("c04b", C04B),
    code("c05", C05),
    code("c06", C06),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata={**METADATA}))
