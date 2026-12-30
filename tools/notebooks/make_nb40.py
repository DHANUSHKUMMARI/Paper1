"""Generator for ``notebooks/40_opensdid_freeze.ipynb``: the OpenSDID frozen sample on a CPU runtime
(Stage 2 plan, PR #230, with additions A3-A5; part of Stage 3d's cap of 3.5 CU). Nothing is scored here.
The rules live in ``eviground.data.opensdid``. Change notebook 40 only here, then run
``python tools/notebooks/make_nb40.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01  # noqa: E402  (clone / install)
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/40_opensdid_freeze.ipynb"

C00 = r"""# 40 · OpenSDID: freeze the sample (CPU runtime, nothing scored)

**Run only after PR #230 (the Stage 2 plan) is merged.** A **CPU** runtime (0.08 CU/h); it counts against Stage 3d's cap of 3.5 CU (Dhanush, 30 Dec 2026).

**What it does** (rules in `eviground.data.opensdid`, fixed in the plan before any scoring):
1. Downloads the OpenSDID test set (`nebula/OpenSDI_test`, pinned revision `7e233eaf98fc`, about 18 GB of parquet) to the runtime's disk.
2. Reads the training index's hashes from `manifest_cp1.csv.gz` (`train_pool` rows: SHA-256, pHash, prepared pHash).
3. **Selects**, per generator in the order of SHA-256(`"42:" + key`): 300 partial fakes, 100 entire fakes and 100 partial reals. It skips, and counts:
   - partial fakes whose binarized mask is empty or full;
   - exact or near duplicates (pHash ≤ 6) of a training image;
   - partial reals whose source photo is already taken.
4. **A3:** the pixel change between each sampled partial fake and its partial real (inside and outside the mask), per generator.
5. **A4:** file format, JPEG quality and sizes by class and generator.
6. **A5:** source photos that recur across generators.

It also writes the 2,500 frozen images and masks as a verified tar, `runs/cache/tests/opensdid.tar`, which stays on Drive and is never committed. Each member is checked against the list's SHA-256. The L4 session then stages about 1.5 GB instead of downloading the whole set.

**Result** (send to Claude): `Paper 1/runs/opensdid/opensdid_frozen_list.json` (keys and hashes only, no pixels), `compute_opensdid_freeze.json` and the balance. Claude commits the list; only then does any scoring start."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
import datetime, gzip, csv, json, logging, shutil, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
import numpy as np
from eviground.data import hashing, opensdid
from eviground.env import get_paths, session_info
from eviground.utils import session

STEP = 'OpenSDID frozen sample (Stage 2 plan, PR #230; nothing scored)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
RATE = session.CU_RATES['cpu']
EST_CU = 0.05
T0 = time.time()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_opensdid_freeze_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 34.0
paths.ensure()
MANIFEST = paths.runs / 'checkpoints' / 'cp1' / 'manifest_cp1.csv.gz'
OUT = paths.runs / 'opensdid'
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / 'opensdid_frozen_list.json'
CACHE = paths.runs / 'cache' / 'tests'
TAR_NAME = 'opensdid'
DATA = (paths.local_data / 'opensdi') if DRY else Path('/content/opensdi')
QUOTAS = dict(opensdid.QUOTAS)
if not DRY:
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
    assert not RESULT.exists(), f'{RESULT.name} exists: the sample is frozen once (tell Claude)'
PREFLIGHT = session.preflight({'notebook': '40 OpenSDID freeze (CPU)', 'result file': RESULT},
                              paths={'CP1 manifest (training hashes)': MANIFEST} if not DRY else {},
                              est_cu=EST_CU, cu_left=CU_BALANCE_START)"""

C03 = r"""# Cell 3: the data (the pinned revision on the runtime's disk; a small fake set in the dry run)
if DRY:
    import io
    from PIL import Image
    rng = np.random.default_rng(0)
    def _enc(a, fmt, mode='RGB'):
        b = io.BytesIO(); Image.fromarray(a.astype(np.uint8), mode).save(b, fmt); return b.getvalue()
    _rows = {}
    for g in opensdid.GENERATORS:
        for k in range(4):
            base = rng.integers(0, 255, (40, 48, 3)); m = np.zeros((40, 48), np.uint8); m[5:15, 5:20] = 255
            fake = base.copy(); fake[5:15, 5:20] = 255 - fake[5:15, 5:20]
            _rows[f'partial/{g}/real/{g}{k}.png'] = {'image': _enc(base, 'PNG'), 'mask': None}
            _rows[f'partial/{g}/fake/{g}{k}.jpg'] = {'image': _enc(fake, 'JPEG'), 'mask': _enc(m, 'PNG', 'L')}
            _rows[f'entire/{g}/fake/e{g}{k}.jpg'] = {'image': _enc(rng.integers(0, 255, (40, 48, 3)), 'JPEG'), 'mask': None}
    _rows['4085469.png'] = {'image': _enc(rng.integers(0, 255, (8, 8, 3)), 'PNG'), 'mask': None}
    FILES = opensdid.write_fake_parquet(DATA, _rows)
    QUOTAS = {opensdid.PARTIAL_FAKE: 2, opensdid.ENTIRE_FAKE: 1, opensdid.PARTIAL_REAL: 1}
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(MANIFEST, 'wt', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['uid', 'role', 'sha256', 'phash', 'phash_prepared'])
        w.writeheader()
        w.writerow({'uid': 'train/0', 'role': 'train_pool', 'sha256': 'f' * 64, 'phash': 12345, 'phash_prepared': ''})
        w.writerow({'uid': 'test/0', 'role': 'test_P1', 'sha256': 'e' * 64, 'phash': 1, 'phash_prepared': ''})
else:
    from huggingface_hub import snapshot_download
    t = time.time()
    snapshot_download(opensdid.REPO, repo_type='dataset', revision=opensdid.REVISION, local_dir=str(DATA),
                      allow_patterns=['data/*.parquet'])
    FILES = sorted((DATA / 'data').glob('*.parquet'))
    print(f'{len(FILES)} parquet files in {time.time() - t:.0f} s')
STORE = opensdid.ParquetStore(FILES)
print(len(STORE.keys), 'keys indexed')"""

C04 = r"""# Cell 4: the training index's hashes (train_pool rows of the CP1 manifest)
REF_SHA, REF_PH = set(), []
with gzip.open(MANIFEST, 'rt', newline='') as fh:
    for r in csv.DictReader(fh):
        if r['role'] != 'train_pool':
            continue
        if r.get('sha256'):
            REF_SHA.add(r['sha256'])
        for k in ('phash', 'phash_prepared'):
            if r.get(k) not in (None, ''):
                REF_PH.append(int(r[k]))
REF = hashing.as_uint64(REF_PH)
print(f'training index: {len(REF_SHA)} SHA-256, {REF.size} pHashes')"""

C05 = r"""# Cell 5: select, A3 (pixel change), A4 (file formats), A5 (photo repeats); the frozen images and masks as a
# verified tar on Drive (so the L4 session stages them instead of downloading the whole set); save the frozen list
t = time.time()
SEL = opensdid.select(STORE.keys, STORE, REF, REF_SHA, quotas=QUOTAS)
ITEMS = SEL['items']
A3 = opensdid.pixel_changes(ITEMS, STORE)
A4 = opensdid.formats(ITEMS)
A5 = opensdid.photo_repeats(ITEMS)
from eviground.data import testcache
_files = paths.local_data / 'opensdid_files'
_files.mkdir(parents=True, exist_ok=True)
_rows = []
LABEL_OF = {opensdid.PARTIAL_FAKE: 'edited', opensdid.ENTIRE_FAKE: 'generated', opensdid.PARTIAL_REAL: 'real'}
for k, (r, got) in enumerate(zip(ITEMS, (STORE([r['key']])[r['key']] for r in ITEMS), strict=True)):
    ext = r['key'].rsplit('.', 1)[-1].lower()
    img = _files / f'{k:05d}.image.{ext}'
    img.write_bytes(got['image'])
    row = {'uid': r['key'], 'path': str(img), 'generator': r['generator'], 'cell': r['cell'], 'cluster': r['cluster'],
           'label': LABEL_OF[r['cell']]}
    if got['mask'] is not None:
        m = _files / f'{k:05d}.mask.png'
        m.write_bytes(got['mask'])
        row['mask_path'] = str(m)
    _rows.append(row)
_build = paths.local_data / 'opensdid_build'
TAR = testcache.publish(testcache.build(_rows, TAR_NAME, _build), _build, CACHE, seed=opensdid.SEED)
_ent = TAR['entries']
assert all(_ent[r['key']]['image_sha256'] == r['image_sha256'] for r in ITEMS), 'tar member differs from the list'
assert all(_ent[r['key']].get('mask_sha256') == r.get('mask_sha256') for r in ITEMS), 'tar mask differs from the list'
FROZEN = {
    'step': STEP, 'dry_run': DRY, 'dataset': {'repo': opensdid.REPO, 'revision': opensdid.REVISION},
    'rules': {'seed': opensdid.SEED, 'quotas': QUOTAS, 'near_dup_hamming': opensdid.NEAR_DUP,
              'mask_threshold': opensdid.MASK_THRESHOLD, 'outside_diff': opensdid.OUTSIDE_DIFF,
              'regenerated_share': opensdid.REGENERATED_SHARE, 'quality_gap': opensdid.QUALITY_GAP},
    'training_index': {'sha256': len(REF_SHA), 'phashes': int(REF.size)},
    'excluded': SEL['excluded'], 'images': len(ITEMS), 'list_sha256': opensdid.list_sha256(ITEMS),
    'a3_pixel_change': A3, 'a4_formats': A4, 'a5_photo_repeats': A5,
    'tar': {'name': TAR_NAME, 'tar_sha256': TAR['tar_sha256'], 'images': TAR['images'], 'masks': TAR['masks']},
    'items': ITEMS,
    'session': info, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
RESULT.write_text(json.dumps(FROZEN, indent=1, default=str))
print(f'{len(ITEMS)} images frozen in {time.time() - t:.0f} s | list {FROZEN["list_sha256"][:12]}')
print('excluded:', SEL['excluded'])
print('A3 outside regenerated:', {g: v['outside_regenerated'] for g, v in A3.items()})
print('A4 differs from real:', A4['differs_from_real'])
print('A5:', A5)"""

C06 = r"""# Cell 6: the compute record, release
COMPUTE = session.finish(OUT, T0, gpu='cpu', name='compute_opensdid_freeze.json', balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU})
if DRY:
    assert len(ITEMS) == 5 * 4 and FROZEN['images'] == 20
    assert all(r['cell'] != opensdid.PARTIAL_FAKE or 'mask_sha256' in r for r in ITEMS)
    assert all(v['aligned'] == 2 for v in A3.values()), A3
    assert '4085469.png' not in {r['key'] for r in ITEMS}
    assert testcache.is_ready(CACHE, TAR_NAME) and TAR['images'] == 20 and TAR['masks'] == 10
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
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=METADATA))
