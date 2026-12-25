"""Generator for ``notebooks/35a_r3_sidset_fidelity_subset.ipynb`` (R3, post hoc; ANALYSIS_PLAN
amendments of 25 Dec 2026). CPU only: download SID-Set's test split (``test.zip``, 36.5 GB, the
authors' Google Drive link), record its SHA-256, draw the seeded fidelity subset (1,000 tampered,
500 real, 500 fully synthetic; ``baselines.sida``) and pack only those images and their masks, in
SIDA's own layout, into a small tar on Drive for notebook 35. Change notebook 35a only here, then
run ``python tools/notebooks/make_nb35a.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# cell 1 (clone / install, CPU) is notebook 20's
from make_nb20 import C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/35a_r3_sidset_fidelity_subset.ipynb"

C00 = r"""# 35a · R3 fidelity subset: SID-Set test split → seeded 2,000-image tar (CPU runtime)

**Run it only after Dhanush's go-ahead.** R3 (SIDA-7B on our images) is post hoc, defined in `docs/ANALYSIS_PLAN.md` (amendments of 25 Dec 2026), cap 15 CU by balance for all of R3. This notebook runs on a **CPU runtime** (cap 0.3 CU) so that the 36.5 GB download costs no GPU time.

**What it does:**
1. Downloads SID-Set's test split, `test.zip` (36,517,886,323 bytes; the authors' Google Drive link in their README), to the runtime's local disk, and records its SHA-256. If Google refuses the download (large public files are sometimes rate-limited), add a shortcut to the file in your Drive and set `ZIP_ON_DRIVE` in cell 2 to its path.
2. Lists its members and classifies them by SIDA's own layout rule (`real/*.jpg`, `full_synthetic/*.png`, `tampered/*.png` kept only with `masks/<name>_mask.png`).
3. Draws the fidelity subset in the seeded order (seed 42, salt `r3_fid_v1`): **1,000 tampered, 500 real, 500 fully synthetic**. The list's SHA-256 is written before anything else.
4. Extracts only those images and masks, in SIDA's layout (`test/real`, `test/full_synthetic`, `test/tampered`, `test/masks`), and writes them as one tar to Drive with a manifest (every file's SHA-256). The zip itself is never kept on Drive or committed.

**Results** (send to Claude): `Paper 1/runs/r3/sidset_test_fidelity.json` (the manifest), `compute_r3_fidelity_subset.json`, and the balance Colab shows after the run. The tar `sidset_test_fidelity.tar` stays on Drive for notebook 35."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
CU_BALANCE_START = None   # REQUIRED: the balance Colab shows now
ZIP_ON_DRIVE = None       # only if the download is refused: the path of your Drive shortcut to test.zip
CAP_CU = 0.3              # CPU only (Dhanush's R3 cap is 15 CU in all)
import datetime, hashlib, json, shutil, subprocess, sys, tarfile, tempfile, time, zipfile
from pathlib import Path
from eviground.baselines import sida
from eviground.data.testcache import sha256_file
from eviground.env import get_paths, session_info
from eviground.utils import session

def runtime_start():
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
        raise RuntimeError(f'cap: {used:.3f} CU used of {CAP_CU} CU: stop (finished files are kept; tell Claude)')
    return used

paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_r3a_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 50.0
paths.ensure()
OUT = paths.runs / 'r3'
LOCAL = paths.local_data / 'r3_sidset'
ZIP = LOCAL / 'test.zip'
LAYOUT = LOCAL / 'layout'
TAR, MANIFEST = OUT / 'sidset_test_fidelity.tar', OUT / 'sidset_test_fidelity.json'
for d in (OUT, LOCAL):
    d.mkdir(parents=True, exist_ok=True)
assert CU_BALANCE_START is not None, 'type CU_BALANCE_START (cell 2)'
PREFLIGHT = session.preflight({'notebook': '35a R3 fidelity subset (post hoc)', 'cap (CU)': CAP_CU,
                               'zip bytes': sida.SIDSET_TEST_ZIP['bytes'], 'subset': sida.FIDELITY_DRAW},
                              paths={}, est_cu=0.15, cu_left=CU_BALANCE_START)
print('commit', info['git_commit'], '| draw', sida.FIDELITY_DRAW, '| salt', sida.FIDELITY_SALT)"""

C03 = r"""# Cell 3: test.zip on the local disk (download, or the Drive shortcut), then its SHA-256
if DRY:   # a fake zip in SIDA's layout: 1,200 tampered (1,150 with masks), 700 real, 700 synthetic
    from PIL import Image
    import io, numpy as np
    rng = np.random.default_rng(0)
    def _png(fmt):
        b = io.BytesIO(); Image.fromarray((rng.random((8, 8, 3)) * 255).astype('uint8')).save(b, format=fmt); return b.getvalue()
    with zipfile.ZipFile(ZIP, 'w') as z:
        z.writestr('test/', b'')
        for i in range(700):
            z.writestr(f'test/real/r{i}.jpg', _png('JPEG')); z.writestr(f'test/full_synthetic/s{i}.png', _png('PNG'))
        for i in range(1200):
            z.writestr(f'test/tampered/t{i}.png', _png('PNG'))
            if i < 1150:
                z.writestr(f'test/masks/t{i}_mask.png', _png('PNG'))
elif not (ZIP.is_file() and ZIP.stat().st_size == sida.SIDSET_TEST_ZIP['bytes']):
    if ZIP_ON_DRIVE:
        shutil.copyfile(Path(str(ZIP_ON_DRIVE)), ZIP)
    else:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown==5.2.0'], check=True)
        r = subprocess.run(['gdown', '--id', sida.SIDSET_TEST_ZIP['drive_id'], '-O', str(ZIP)])
        assert r.returncode == 0 and ZIP.is_file(), ('the download was refused: add a shortcut to test.zip in your Drive, '
                                                     'set ZIP_ON_DRIVE in cell 2 and run again')
if not DRY:
    assert ZIP.stat().st_size == sida.SIDSET_TEST_ZIP['bytes'], f'test.zip has {ZIP.stat().st_size} B, expected {sida.SIDSET_TEST_ZIP["bytes"]}'
check_cap()
t = time.time()
ZIP_SHA256 = sha256_file(ZIP)
print(f'test.zip: {ZIP.stat().st_size} B, sha256 {ZIP_SHA256} ({time.time() - t:.0f} s)')
check_cap()"""

C04 = r"""# Cell 4: SIDA's layout rule, the seeded draw (its list hash first), then the tar in SIDA's layout
with zipfile.ZipFile(ZIP) as z:
    NAMES = z.namelist()
CLS = sida.classify_members(NAMES)
COUNTS = {c: len(v) for c, v in CLS['by_class'].items()}
print('members:', len(NAMES), '| by class:', COUNTS, '| tampered without a mask:', len(CLS['tampered_without_mask']),
      '| other:', len(CLS['other']))
CHOSEN = sida.fidelity_subset(CLS['by_class'])
UIDS = sorted(u for v in CHOSEN.values() for u in v)
LIST_SHA256 = sida.list_sha256(UIDS)
(OUT / 'sidset_test_fidelity_list.json').write_text(json.dumps({'list_sha256': LIST_SHA256, 'salt': sida.FIDELITY_SALT,
                                                                 'seed': sida.SEED, 'chosen': CHOSEN}, indent=1))
print('fidelity list sha256', LIST_SHA256, '(written before extraction)')
shutil.rmtree(LAYOUT, ignore_errors=True)
FILES = {}
with zipfile.ZipFile(ZIP) as z:
    for c, members in CHOSEN.items():
        for m in members:
            todo = [(m, f'test/{c}/{Path(m).name}')]
            if c == 'tampered':
                todo.append((CLS['mask_of'][m], f'test/masks/{Path(CLS["mask_of"][m]).name}'))
            for src, rel in todo:
                dest = LAYOUT / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(src) as fh, open(dest, 'wb') as out:
                    shutil.copyfileobj(fh, out)
                FILES[rel] = {'member': src, 'sha256': sha256_file(dest), 'bytes': dest.stat().st_size}
        check_cap()
tmp = TAR.with_suffix('.tmp')
with tarfile.open(tmp, 'w') as tf:
    for rel in sorted(FILES):
        tf.add(LAYOUT / rel, arcname=rel)
tmp.replace(TAR)
TAR_SHA256 = sha256_file(TAR)
print(f'tar: {len(FILES)} files, {TAR.stat().st_size} B, sha256 {TAR_SHA256}')"""

C05 = r"""# Cell 5: the manifest and the compute record
MANIFEST.write_text(json.dumps({
    'step': 'R3 fidelity subset (post hoc, 25 Dec 2026)', 'dry_run': DRY, 'licence': sida.SIDSET_LICENCE,
    'zip': {'drive_id': sida.SIDSET_TEST_ZIP['drive_id'], 'bytes': ZIP.stat().st_size, 'sha256': ZIP_SHA256},
    'members': len(NAMES), 'by_class': COUNTS, 'tampered_without_mask': len(CLS['tampered_without_mask']),
    'other_members': len(CLS['other']), 'draw': sida.FIDELITY_DRAW, 'salt': sida.FIDELITY_SALT, 'seed': sida.SEED,
    'list_sha256': LIST_SHA256, 'tar': {'file': TAR.name, 'sha256': TAR_SHA256, 'bytes': TAR.stat().st_size},
    'files': FILES, 'session': info,
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}, indent=1))
print('saved', MANIFEST)
COMPUTE = session.finish(OUT, T0, gpu='cpu', name='compute_r3_fidelity_subset.json', balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'cap_cu': CAP_CU, 'run': 'R3'})
if DRY:
    assert COUNTS == {'real': 700, 'full_synthetic': 700, 'tampered': 1150}, COUNTS
    assert {c: len(v) for c, v in CHOSEN.items()} == sida.FIDELITY_DRAW
    assert len(FILES) == 2000 + 1000, len(FILES)   # 2,000 images and the 1,000 tampered masks
    assert CHOSEN == sida.fidelity_subset(sida.classify_members(NAMES)['by_class'])   # the draw is reproducible
    with tarfile.open(TAR) as tf:
        names = tf.getnames()
    assert sum(n.startswith('test/masks/') for n in names) == 1000 and sum(n.startswith('test/real/') for n in names) == 500
RELEASED = session.release(DRY)"""

CELLS = [
    md("c00", C00),
    code("c01", C01),
    code("c02", C02),
    code("c03", C03),
    code("c04", C04),
    code("c05", C05),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=METADATA))
