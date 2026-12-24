"""Generator for ``notebooks/19b_claims_edit_v2.ipynb``: the Claims-Edit (C4) post-hoc rebuild from
COCO train2017, as pre-registered (ANALYSIS_PLAN amendment of 23 Dec 2026, "Claims-Edit (C4):
post-hoc rebuild from COCO train2017"). Two modes: ``screen`` (CPU runtime: references, licence,
seeded draw, frozen list) and ``generate`` (T4: Kolors as in the first build, the drop rule, the
tar). The rules are in ``src/eviground/data/claims_edit_v2.py``; generation reuses notebook 19's
code (``claims_edit``, ``inpaint``). Cell 1 is notebook 19's, with the Kolors pins only in generate
mode. Change notebook 19b only here, then run ``python tools/notebooks/make_nb19b.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/19b_claims_edit_v2.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}

C00 = r"""# 19b · Claims-Edit (C4), post-hoc rebuild from COCO train2017: screen (CPU), then generate (T4)

**Run it only after Dhanush's go-ahead, after R2.** Approved 23 Dec 2026: **cap 3.5 CU by balance**, counted from the balance when the rebuild's first session starts (type it into `REBUILD_BALANCE_START`; the same on every session). Pre-registered in `docs/ANALYSIS_PLAN.md` (amendment of 23 Dec 2026), written before this notebook. **Post hoc:** the first build failed its drop rule (24/150); every report labels this set "post hoc rebuild (23 Dec 2026) after the first build failed its pre-registered drop rule (24/150)", reports the first attempt beside it, and states that Kolors is also P2's held-out editor, so the set is not independent of P2.

**Session 1, `MODE = 'screen'` (cell 1), on a CPU runtime:**
1. **References:** the CP1 manifest (its SHA-256 must be the one the training runs record) and every cached test set: notebook 16's tars P1, P2, P3 BR-Gen, P3b, P4 (P5 is drawn from P1 and P2, so these tars hold it) and notebook 15's P6 image cache (checked against its manifest); each image's pHash computed here; the COCO ids of BR-Gen's COCO sources.
2. **Eligibility, before the draw:** (1) the largest non-crowd car / couch / chair / dining table / laptop instance with 2-40% area; (2) a licence that allows derivatives, then (3) the screen: no COCO-id match and no pHash within distance 6 of any reference, then a Flickr author from oEmbed. Every checked photo is logged with its nearest distance and reference.
3. **Seeded draw:** per category an order fixed by a seeded hash (seed 42, salt `claims_edit_v2`) before any check; the first 30 eligible photos are taken. The list of 150 is written with its SHA-256 (`claims_edit_v2_list.json`) before Kolors is loaded; the photos are saved with their SHA-256. A second screen session only verifies the frozen list.

**Every session: open the notebook in a new tab from the GitHub link** (a tab opened before a merge keeps its old cells; from notebook version `NB_REV` on, cell 2 stops such a tab).

**Session 2, `MODE = 'generate'`, on a T4 (as the first build, fp16):** Kolors-Inpainting pinned as in the first build; the list and each photo's SHA-256 are checked first. `SMOKE_ONLY = True` makes the first 2 planned pairs and stops; `False` (Dhanush's word only) makes all 150. **Each pair is generated once:** a pair whose generation fails is a drop and is not retried. Stops: one image over 120 s, 3 failures in a row, or the cap.

**Drop rule (pre-registered):** a pair is dropped if its edit is not visible (mean change < 10 inside the mask) or its generation failed. **Pass: at most 15 of 150.** If it fails: STOP; Claims-Edit is reported as failed with both attempts; no third build, no change of rule, editor or pool. If it passes: the tar `claims_edit_v2` and the 30-pair eye-check list; the P7 metrics come in a later notebook.

**Results** (send to Claude): `Paper 1/runs/cp8_v2/claims_edit_v2_screen_seed42.json`, `claims_edit_v2_list.json`, `claims_edit_v2_references.json`, `claims_edit_v2_screen_log.jsonl` (session 1); `claims_edit_v2_generate_seed42.json`, `pairs_records.jsonl`, `compute_claims_edit_v2_*.json` (session 2), and the balance Colab shows after each session."""

C01 = r"""# Cell 1: mount Drive, get the code, install it (the Kolors pins only in generate mode)
import os, subprocess, sys

MODE = 'screen'   # 'screen' first (CPU runtime): references, licence, draw, frozen list; then 'generate' (T4)
NB_REV = '@@NB_REV@@'   # this notebook's version: cell 2 stops if the repo's copy differs (a Colab tab opened before a merge)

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
sys.path.insert(0, REPO)   # reporting.figlicence (the licence and oEmbed helpers of notebook 29)
# Re-running in a runtime that already imported eviground would keep the OLD code in memory
# although git pulled the new one: drop it so the next import reads the files on disk.
for _name in [m for m in sys.modules if m == 'eviground' or m.startswith('eviground.')]:
    del sys.modules[_name]
print('repo:', REPO, '| branch:', BRANCH, '| dry run:', DRY, '| mode:', MODE)

# Kolors-Inpainting runs through the Kolors repository's own pipeline (its README), pinned, installed
# with --no-deps. Its requirements pin transformers 4.42.4, whose tokenizers 0.19 has no Python 3.13
# wheel and does not compile for 3.13 (28 Nov): transformers 4.45.2 + tokenizers 0.20.3 instead (the
# oldest pair that installs here), with inpaint.patch_chatglm_pad; token ids checked identical.
# Installed HERE, before anything imports torch: if torch changed, restart and Run all again.
KOLORS_PINS = ['diffusers==0.28.2', 'transformers==4.45.2', 'tokenizers==0.20.3', 'huggingface-hub==0.23.4',
               'accelerate==0.27.2', 'sentencepiece']
KOLORS_REPO_SPEC = 'git+https://github.com/Kwai-Kolors/Kolors@038818d244ed103056abd10f429729a26af4d239'
TORCH_BEFORE = TORCH_AFTER = None
if not DRY and MODE == 'generate':
    import importlib, importlib.metadata as _md
    def _version(pkg):
        try:
            return _md.version(pkg)
        except _md.PackageNotFoundError:
            return None
    def _run(cmd, what):
        # output captured, its last lines shown on failure (a bare -q hid the cause on 28 Nov)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print('\n'.join((r.stdout + r.stderr).strip().splitlines()[-30:]))
            raise RuntimeError(f'{what} failed (exit {r.returncode}); its last 30 lines are above')
    TORCH_BEFORE = _version('torch')
    # huggingface-hub too: eviground needs >= 0.24, so `pip install -e REPO` above upgrades it on every
    # Run all, and diffusers 0.28.2 needs cached_download (removed in hub 0.26); 28 Nov
    if (_version('kolors') is None or _version('diffusers') != '0.28.2' or _version('transformers') != '4.45.2'
            or _version('huggingface-hub') != '0.23.4'):
        _run([sys.executable, '-m', 'pip', 'install', *KOLORS_PINS], 'the Kolors library pins')
        _run([sys.executable, '-m', 'pip', 'install', '--no-deps', KOLORS_REPO_SPEC], 'the Kolors repository')
        importlib.invalidate_caches()
        if 'huggingface_hub' in sys.modules or 'diffusers' in sys.modules:   # a cached import keeps the old hub
            print('pins reinstalled after an import: Runtime -> Restart session, then Run all')
            raise RuntimeError('the Kolors pins were reinstalled in a session that had already imported them: Runtime -> Restart session, then Run all')
    # Colab ships peft 0.21, which needs accelerate >= 1.x (clear_device_cache); Kolors pins accelerate
    # 0.27.2, and diffusers 0.28.2 imports peft whenever it is installed (register_modules). Nothing
    # in this notebook uses peft, so remove it (28 Nov). diffusers caches the check at import, so a
    # session that already imported diffusers must restart.
    if _version('peft') is not None:
        _run([sys.executable, '-m', 'pip', 'uninstall', '-y', 'peft'], 'removing peft')
        importlib.invalidate_caches()
        if 'diffusers' in sys.modules:
            print('peft removed: Runtime -> Restart session, then Run all')
            raise RuntimeError('peft was removed after diffusers was imported: Runtime -> Restart session, then Run all')
    TORCH_AFTER = _version('torch')
    print('torch', TORCH_BEFORE, '->', TORCH_AFTER, '| diffusers', _version('diffusers'), '| kolors', _version('kolors'))
    if TORCH_AFTER != TORCH_BEFORE:
        print('Runtime -> Restart session, then Run all')
        raise RuntimeError('the install replaced torch: Runtime -> Restart session, then Run all (the install is skipped then)')"""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START and REBUILD_BALANCE_START first)
SMOKE_ONLY = True            # generate mode: True = the first 2 planned pairs; False = all 150 (Dhanush's word only)
CU_BALANCE_START = None      # REQUIRED on a paid runtime: the balance Colab shows now
REBUILD_BALANCE_START = None # REQUIRED: the balance when the rebuild's first session started (the same every session)
CAP_CU = 3.5                 # Dhanush, 23 Dec 2026: the C4 rebuild, by balance
SEED = 42
N_SMOKE = 2
MAX_S_PER_IMAGE = 120        # as notebook 19 (Dhanush, 27 Nov)
MAX_FAILS = 3                # failures in a row: stop and report (each failed pair stays a drop)
DOWNLOAD_TRIES = 8           # the Kolors weights (about 20 GB): a dropped connection is resumed, not restarted
# Generation fingerprints whose pairs are kept as made: the same generation code as this notebook, checked commit by
# commit (docs/TESTING.md, PR X). Only these; any other fingerprint still stops (claims_edit.check_resume).
EQUIVALENT_FPS = {
    'bd2f502222abf5b3198cf4f4214f4ffab0309fb6479ab3abd60f187b339d9fa4': 'main 5a577df (#175): claims_edit.py, claims_edit_v2.py and inpaint.py byte-identical to now; the notebook '
        'differs only in the version guard, the download retries and the Drive flush (#176). Its pairs were each made once '
        'and are kept, not regenerated.',
}
MIN_RAM_GB = 12
RESERVE_CU = 0.1             # a pair starts only if the cap minus this is not reached
CP1_MANIFEST_SHA256 = 'ef4f4f127b83510bc261ed3c57809746060fc8d5c954f6c7eecc324da031093f'  # as the training runs record
# the cached test sets (notebook 16's tars); P5 has no tar of its own: it is drawn from the P1 subset and the P2
# images, so these tars hold every P5 image. P6 is notebook 15's image cache (P6_TAR, its own manifest).
TEST_TARS = ('p1_subset', 'p2', 'p3_brgen', 'p3b', 'p4')
GEN_CODE_PATHS = ('src/eviground/data/claims_edit.py', 'src/eviground/data/claims_edit_v2.py',
                  'src/eviground/data/inpaint.py', 'notebooks/19b_claims_edit_v2.ipynb')
import collections, datetime, hashlib, json, os, re, shutil, tempfile, time, urllib.request, zipfile
from pathlib import Path

_repo_rev = re.search(r"NB_REV = '([0-9a-f]{12})'", (Path(REPO) / 'notebooks' / '19b_claims_edit_v2.ipynb').read_text())
assert _repo_rev and _repo_rev.group(1) == NB_REV, (
    f"this tab runs notebook version {NB_REV}, the repo has {_repo_rev and _repo_rev.group(1)}: the tab is an old copy. "
    'Runtime -> Disconnect and delete runtime, close this tab, open the notebook again from the GitHub link')

def runtime_start():
    # when this runtime started (Colab bills from then): now minus the VM's uptime, so cell 1's clone and the
    # Kolors install count against the cap (Codex review of notebook 31); the dry run counts from now
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()

T0 = time.time() if DRY else runtime_start()
import numpy as np
from PIL import Image
from eviground.data import claims_edit as ce, claims_edit_v2 as v2, hashing, inpaint, testcache
from eviground.data.cp1 import _read_csv_gz, _write_csv_gz
from eviground.data.registry import REGISTRY
from eviground.env import get_paths, session_info
from eviground.eval import p6cache, p6data, phasec
from eviground.utils import session
from reporting import figlicence

info = session_info(cu_per_hour=session.CU_RATES['T4' if MODE == 'generate' else 'cpu'])
paths = get_paths()
N_PER_CAT, N_PAIRS, MAX_DROPS = v2.PER_CATEGORY, v2.N_PAIRS, v2.MAX_DROPS
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_c4v2_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    N_PER_CAT, N_PAIRS, MAX_DROPS = 2, 10, 1    # the dry world only; the real run keeps 30 / 150 / 15
    SMOKE_ONLY = False
    CU_BALANCE_START = REBUILD_BALANCE_START = 52.73
paths.ensure()
CK = paths.runs / 'checkpoints'
CACHE = paths.runs / 'cache' / 'tests'
OUT = paths.runs / 'cp8_v2'
PHOTOS, PAIRS = OUT / 'photos', OUT / 'pairs'
LOCAL = paths.local_data / 'cp8_v2'
for d in (OUT, PHOTOS, PAIRS, LOCAL):
    d.mkdir(parents=True, exist_ok=True)
LIST_FILE = OUT / 'claims_edit_v2_list.json'
REFS_FILE = OUT / 'claims_edit_v2_references.json'
SCREEN_LOG = OUT / 'claims_edit_v2_screen_log.jsonl'
RECORDS_FILE = OUT / 'pairs_records.jsonl'
COCO_ZIP = paths.datasets / REGISTRY['coco_val2017'].folder / 'annotations_trainval2017.zip'
CP1_MANIFEST = CK / 'cp1' / 'manifest_cp1.csv.gz'
P6_TAR, P6_MAN = paths.runs / 'cache' / 'p6_images.tar', paths.runs / 'cache' / 'p6_images_manifest.json'
WEIGHTS = Path('/content/kolors_weights') if not DRY else None
GPU = info.get('gpu_name')
RATE = session.CU_RATES['T4' if MODE == 'generate' else 'cpu']
ID_REASON = 'COCO id'   # the start of the screen's reason for a COCO-id match (claims_edit_v2.screen)

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()

print('commit', info['git_commit'], '| gpu', GPU, '| mode', MODE, '| smoke only', SMOKE_ONLY)"""

C03 = r"""# Cell 3: in the dry run a fake world (train2017 annotations and photos, CP1 manifest, test tars); then caps and pre-flight
FAKE_PHOTOS = None
if DRY:
    rng = np.random.default_rng(0)
    FAKE_PHOTOS = paths.local_data / 'fake_train2017'
    FAKE_PHOTOS.mkdir(parents=True, exist_ok=True)
    cats = [{'id': 3, 'name': 'car'}, {'id': 62, 'name': 'chair'}, {'id': 63, 'name': 'couch'},
            {'id': 67, 'name': 'dining table'}, {'id': 73, 'name': 'laptop'}]
    lic = [{'id': 1, 'name': 'Attribution License'}, {'id': 3, 'name': 'Attribution-NonCommercial-NoDerivs License'}]
    images, anns = [], []
    for k in range(40):
        iid = 1000 + k
        w, h = 120, 96
        arr = (rng.random((8, 8, 3)) * 255).astype(np.uint8)
        Image.fromarray(arr).resize((w, h), Image.BILINEAR).save(FAKE_PHOTOS / f'{iid:012d}.jpg', quality=92)
        images.append({'id': iid, 'width': w, 'height': h, 'file_name': f'{iid:012d}.jpg',
                       'license': 3 if k % 9 == 4 else 1, 'flickr_url': f'https://farm1.static.flickr.com/1/{5000 + k}_abc123_z.jpg',
                       'coco_url': f'https://images.cocodataset.org/train2017/{iid:012d}.jpg'})
        s = 40
        anns.append({'id': 9000 + k, 'image_id': iid, 'category_id': cats[k % 5]['id'], 'area': s * s, 'iscrowd': 0,
                     'segmentation': [[5, 5, 5 + s, 5, 5 + s, 5 + s, 5, 5 + s]], 'bbox': [5, 5, s, s]})
    COCO_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(COCO_ZIP, 'w') as zf:
        zf.writestr('annotations/instances_train2017.json',
                    json.dumps({'images': images, 'annotations': anns, 'categories': cats, 'licenses': lic}))
    # a known DiffSeg30k photo (in the CP1 manifest) and a known BR-Gen COCO source (in the P3 tar): both must be screened out
    KNOWN_DIFFSEG, KNOWN_BRGEN = 1000, 1001
    _dif = Image.open(FAKE_PHOTOS / f'{KNOWN_DIFFSEG:012d}.jpg').convert('RGB')
    CP1_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    _write_csv_gz(CP1_MANIFEST, [{'uid': 'diffseg30k/train/known.png', 'source': 'diffseg30k', 'phash': hashing.phash(_dif)},
                                 {'uid': 'coco/val2017/000000000139.jpg', 'source': 'coco', 'phash': 12345}], ['uid', 'source', 'phash'])
    CP1_MANIFEST_SHA256 = testcache.sha256_file(CP1_MANIFEST)
    _src = paths.local_data / 'fake_tars'
    _src.mkdir(parents=True, exist_ok=True)
    for t in TEST_TARS:
        p = _src / f'{t}.png'
        Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8)).save(p)
        uid = (f'BR-Gen/Forged/BrushNet/Background/COCO/{KNOWN_BRGEN:012d}_background.png' if t == 'p3_brgen'
               else f'{t}/image0.png')
        _b = paths.local_data / 'build' / t
        testcache.publish(testcache.build([{'uid': uid, 'path': str(p), 'label': 'real', 'source': t}], t, _b), _b, CACHE, seed=SEED)
    from eviground.eval.tiled import Item
    p6data.write_cache([Item('sidset/p6/image0.png', (rng.random((48, 48, 3)) * 255).astype(np.uint8))], P6_TAR, P6_MAN)

def fetch_bytes(row):
    # the photo's bytes: COCO's own server (http, as the COCO download), three tries; the dry run reads its fake files
    if DRY:
        return (FAKE_PHOTOS / row['file_name']).read_bytes()
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(row['coco_url'], timeout=30) as r:   # noqa: S310 (COCO's image host)
                return r.read()
        except OSError as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not download {row['coco_url']}: {last}")

def oembed_fetch(url):
    if DRY:
        return 200, json.dumps({'author_name': 'Fake Author', 'author_url': 'https://www.flickr.com/photos/fake/'}).encode()
    return figlicence.oembed_fetch(url)

assert CU_BALANCE_START is not None and REBUILD_BALANCE_START is not None, 'type CU_BALANCE_START and REBUILD_BALANCE_START (cell 2)'
CAP = phasec.session_cap(CAP_CU, REBUILD_BALANCE_START, CU_BALANCE_START)   # refuses when nothing is left
SPENT_BEFORE = round(float(REBUILD_BALANCE_START) - float(CU_BALANCE_START), 4)
print(f'cap {CAP_CU} CU from {REBUILD_BALANCE_START}; spent before this session {SPENT_BEFORE}; this session at most {CAP} CU')
if MODE == 'generate' and not DRY:
    assert session.gpu_type(GPU) == 'T4', f'generation runs on a T4 (fp16), as the first build; found {GPU}'
    RAM_GB = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9
    print(f'system RAM {RAM_GB:.1f} GB')
    if RAM_GB < MIN_RAM_GB:
        print(f'WARNING: {RAM_GB:.1f} GB < {MIN_RAM_GB} GB: Kolors may run out of memory while loading')
EST = {'screen': 0.15, 'smoke': 0.3}   # planning estimates (CU); the full run's comes from the smoke test


def read_records(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.is_file() else []


SMOKE_ARCHIVE = OUT / 'smoke_archive'
SMOKE_RECORDS = read_records(RECORDS_FILE)[:N_SMOKE] or [r for f in sorted(SMOKE_ARCHIVE.glob('*/pairs_records.jsonl'))
                                                         for r in read_records(f)][-N_SMOKE:]
EST_CU = 0.0
if not DRY:
    if MODE == 'screen':
        EST_CU = EST['screen']
    elif SMOKE_ONLY:
        EST_CU = EST['smoke']
    else:   # measured: the pairs still to make (smoke records alone count as all), x 1.5, plus setup
        LEFT = v2.pairs_left(read_records(RECORDS_FILE), N_PAIRS, N_SMOKE)
        EST_CU = v2.generate_estimate(SMOKE_RECORDS, LEFT, RATE) if LEFT else 0.0   # 0: all made, nothing to run
        assert EST_CU is not None, 'no timed smoke record: run SMOKE_ONLY = True first'
        print(f'estimate from the smoke test: {EST_CU} CU ({LEFT} pairs to make)')
assert EST_CU <= CAP, f'the estimate {EST_CU} CU is above what is left of the cap ({CAP} CU): stop and ask'
MODEL_LOG = inpaint.assert_not_training_editor(inpaint.KolorsInpainter.name)
NEEDED = {'COCO annotations zip': COCO_ZIP}
if MODE == 'screen' or DRY:
    NEEDED.update({'CP1 manifest': CP1_MANIFEST, 'P6 image cache': P6_TAR, 'P6 cache manifest': P6_MAN,
                   **{f'tar {t}': testcache.paths(CACHE, t)[0] for t in TEST_TARS}})
PREFLIGHT = session.preflight(
    {'notebook': '19b Claims-Edit rebuild (post hoc)', 'mode': MODE, 'gpu': GPU, 'model': inpaint.KolorsInpainter.name,
     'smoke only': SMOKE_ONLY, 'cap this session (CU)': CAP, 'list file': LIST_FILE},
    paths=NEEDED, est_cu=EST_CU, cu_left=CU_BALANCE_START)"""

C04 = r"""# Cell 4 (screen): the references, each image's pHash; a frozen list already on Drive is only checked
FROZEN = json.loads(LIST_FILE.read_text()) if LIST_FILE.is_file() else None
if FROZEN is not None:
    assert v2.list_intact(FROZEN), 'the frozen list on Drive was changed: stop and ask Dhanush'
    print('frozen list found and intact:', FROZEN['sha256'], '| images', FROZEN['images'])
if (MODE == 'screen' or DRY) and FROZEN is None:
    got = testcache.sha256_file(CP1_MANIFEST)
    assert got == CP1_MANIFEST_SHA256, f'the CP1 manifest is not the one the training runs used ({got}): stop'
    REF_NAMES, REF_PH, COUNTS, COCO_IDS, UNREADABLE = [], [], {}, set(), []
    for r in _read_csv_gz(CP1_MANIFEST):
        if r.get('phash') not in (None, ''):
            REF_NAMES.append(f"cp1:{r['uid']}"); REF_PH.append(int(r['phash']))
    COUNTS['cp1_manifest'] = len(REF_NAMES)
    for t in TEST_TARS:
        assert testcache.is_ready(CACHE, t), f'{t}: no verified tar on Drive'
        where = LOCAL / 'tars' / t
        rows = testcache.stage(CACHE, t, where)
        n = 0
        for r in rows:
            cid = v2.brgen_coco_id(r['uid'])
            if cid is not None:
                COCO_IDS.add(cid)
            try:
                ph = hashing.phash(Image.open(r['path']))
            except Exception as e:   # noqa: BLE001 - counted and reported; an unreadable image cannot be compared
                UNREADABLE.append({'tar': t, 'uid': r['uid'], 'error': type(e).__name__})
                continue
            REF_NAMES.append(f"{t}:{r['uid']}"); REF_PH.append(ph); n += 1
        COUNTS[t] = n
        shutil.rmtree(where, ignore_errors=True)
        print(f'{t}: {n} images hashed')
    # P6: notebook 15's cache, the tar and every member checked against its manifest (p6cache.read_cache)
    where = LOCAL / 'p6'
    P6 = p6cache.read_cache(P6_TAR, P6_MAN, where)
    n = 0
    for uid, rec in P6['entries'].items():
        cid = v2.brgen_coco_id(uid)
        if cid is not None:
            COCO_IDS.add(cid)
        try:
            ph = hashing.phash(Image.open(where / rec['image']))
        except Exception as e:   # noqa: BLE001 - counted and reported
            UNREADABLE.append({'tar': 'p6', 'uid': uid, 'error': type(e).__name__})
            continue
        REF_NAMES.append(f'p6:{uid}'); REF_PH.append(ph); n += 1
    COUNTS['p6'] = n
    COUNTS['p5'] = 'in p1_subset and p2 (no tar of its own)'
    shutil.rmtree(where, ignore_errors=True)
    print(f'p6: {n} images hashed (cache tar {P6["tar_sha256"][:12]})')
    REF = hashing.as_uint64(REF_PH)
    _canon = json.dumps({'refs': sorted(zip(REF_NAMES, [int(x) for x in REF])), 'coco_ids': sorted(COCO_IDS)})
    REFS = {'counts': COUNTS, 'total': len(REF_NAMES), 'brgen_coco_ids': len(COCO_IDS), 'unreadable': UNREADABLE,
            'cp1_manifest_sha256': CP1_MANIFEST_SHA256, 'sha256': sha256_bytes(_canon.encode())}
    REFS_FILE.write_text(json.dumps(REFS, indent=1))
    print('references:', {k: v for k, v in REFS.items() if k != 'unreadable'}, '| unreadable', len(UNREADABLE))"""

C05 = r"""# Cell 5 (screen): eligibility (rules 1-3) and the seeded draw; the list of 150 frozen with its SHA-256
SCREEN = None
if (MODE == 'screen' or DRY) and FROZEN is None:
    with zipfile.ZipFile(COCO_ZIP) as zf:
        INST = json.loads(zf.read('annotations/instances_train2017.json'))
    LICENCES = {int(l['id']): l['name'] for l in INST['licenses']}
    POOL = v2.geometry_pool(INST, seed=SEED)
    TRAIN_IDS = {int(im['id']) for im in INST['images']}
    WANT = {p['ann_id'] for c in POOL for p in POOL[c]}
    ANNS = {a['id']: {k: a[k] for k in ('id', 'image_id', 'category_id', 'area', 'segmentation', 'bbox', 'iscrowd')}
            for a in INST['annotations'] if a['id'] in WANT}
    del INST
    print('geometry pool:', {c: len(v) for c, v in POOL.items()})
    LIMIT = figlicence.RateLimit()
    FETCHED = LOCAL / 'fetched'
    FETCHED.mkdir(parents=True, exist_ok=True)

    def fetch_phash(row):
        data = fetch_bytes(row)
        (FETCHED / row['file_name']).write_bytes(data)
        try:
            ph = hashing.phash(Image.open(FETCHED / row['file_name']))
        except Exception:   # noqa: BLE001 - an unreadable photo is excluded by the screen (no pHash)
            ph = None
        return ph, sha256_bytes(data)

    def author(row):
        pid = figlicence.photo_id(row.get('flickr_url') or '')
        if pid is None:
            return {'status': 'no_flickr_id'}
        return figlicence.oembed_author(pid, fetch=oembed_fetch, limit=None if DRY else LIMIT)

    CHECK = v2.make_check(LICENCES, figlicence.allows_derivatives, fetch_phash, REF, REF_NAMES, frozenset(COCO_IDS), author)
    # self-check of the wired screen on real references (the pre-registered test): a BR-Gen COCO source that is in
    # train2017 must be excluded by its id, and a DiffSeg30k reference image by its pHash
    _br = next((i for i in sorted(COCO_IDS) if i in TRAIN_IDS), None)
    _dif = next((i for i, n in enumerate(REF_NAMES) if n.startswith('cp1:diffseg30k')), None)
    _br_phash = None if _dif is None else REF_PH[_dif]
    SELF_CHECK = {
        'brgen_coco_id': _br,
        'brgen': None if _br is None else v2.screen(_br_phash, _br, REF, REF_NAMES, frozenset(COCO_IDS)),
        'diffseg_ref': None if _dif is None else REF_NAMES[_dif],
        'diffseg': None if _dif is None else v2.screen(REF_PH[_dif], -1, REF, REF_NAMES, frozenset(COCO_IDS)),
    }
    assert SELF_CHECK['diffseg'] is not None and SELF_CHECK['diffseg']['pass'] is False, 'the screen missed a DiffSeg30k image: stop'
    assert SELF_CHECK['brgen'] is None or (ID_REASON in SELF_CHECK['brgen']['reason']), 'the screen missed a BR-Gen COCO id: stop'
    print('self-check:', {k: (v if not isinstance(v, dict) else v['reason']) for k, v in SELF_CHECK.items()})
    if DRY:   # the known photos through the full check (download, licence, screen, author), whatever the draw order
        _rows = {r['uid']: r for c in POOL for r in POOL[c]}
        KNOWN = {u: CHECK(_rows[u]) for u in (v2.uid_of(KNOWN_DIFFSEG), v2.uid_of(KNOWN_BRGEN), v2.uid_of(1004))}
    TAKEN, LOGS = {}, []
    for c in ce.CATEGORIES:
        taken, log = v2.walk(v2.seeded_order(POOL[c], c, seed=SEED), CHECK, n=N_PER_CAT)
        LOGS += [{**r, 'category': c} for r in log]
        assert len(taken) == N_PER_CAT, f'{c}: only {len(taken)} eligible photos of {N_PER_CAT}: stop and ask Dhanush'
        TAKEN[c] = [{**t, 'ann': ANNS[t['ann_id']]} for t in taken]
        print(f'{c}: {N_PER_CAT} taken after {len(log)} checked')
    with open(SCREEN_LOG, 'w') as fh:
        for r in LOGS:
            fh.write(json.dumps(r) + '\n')
    drawn = [t for c in ce.CATEGORIES for t in TAKEN[c]]
    SCREEN = {'references': {k: REFS[k] for k in ('counts', 'total', 'brgen_coco_ids', 'cp1_manifest_sha256', 'sha256')},
              'pool_sizes': {c: len(POOL[c]) for c in ce.CATEGORIES}, 'checked': len(LOGS),
              'reasons': dict(collections.Counter(r['reason'] for r in LOGS)),
              'sensitivity_7_10': {'drawn': v2.sensitivity(drawn), 'screened': v2.sensitivity(LOGS)},
              'self_check': SELF_CHECK,
              'screen_log_sha256': testcache.sha256_file(SCREEN_LOG)}
    FROZEN = v2.freeze_list(TAKEN, SCREEN)
    for p in FROZEN['plans']:   # the photos on Drive, each checked against the SHA-256 recorded at download
        dst = PHOTOS / p['file_name']
        shutil.copyfile(FETCHED / p['file_name'], dst)
        assert sha256_bytes(dst.read_bytes()) == p['photo_sha256'], p['uid']
    LIST_FILE.write_text(json.dumps(FROZEN, indent=1))
    print('list frozen:', FROZEN['sha256'], '| images', FROZEN['images'], '| sensitivity 7-10', SCREEN['sensitivity_7_10'])"""

C06 = r"""# Cell 6 (generate): the list and the photos checked, Kolors (pinned, as the first build), each pair generated once
STOPPED, DONE, INP, GEN_FP, PLANS, ARCHIVED, KEPT_FROM = None, {}, None, None, [], None, {}
if MODE == 'generate' or DRY:
    assert FROZEN is not None and v2.list_intact(FROZEN), 'no intact frozen list: run the screen session first'
    PLANS = FROZEN['plans']
    assert len(PLANS) == N_PAIRS, f"{len(PLANS)} planned pairs, not {N_PAIRS}"
    for p in PLANS:
        assert sha256_bytes((PHOTOS / p['file_name']).read_bytes()) == p['photo_sha256'], f"{p['uid']}: photo changed"
    if DRY:
        INP = inpaint.MockInpainter()
    else:
        from huggingface_hub import snapshot_download
        # Hugging Face drops connections on long downloads (24 Dec: ChunkedEncodingError, IncompleteRead), and hub
        # 0.23.4 does not retry those: try again; finished files are kept (commit-pinned) and partial ones resumed
        for _attempt in range(1, DOWNLOAD_TRIES + 1):
            try:
                snapshot_download(inpaint.KOLORS_WEIGHTS, revision=inpaint.KOLORS_WEIGHTS_REV, local_dir=WEIGHTS,
                                  max_workers=4)
                break
            except Exception as e:   # noqa: BLE001 - a network drop; the last try raises
                if _attempt == DOWNLOAD_TRIES:
                    raise
                print(f'weights download try {_attempt} of {DOWNLOAD_TRIES} failed ({type(e).__name__}): resuming in {20 * _attempt} s')
                time.sleep(20 * _attempt)
        INP = inpaint.KolorsInpainter(WEIGHTS, prompts=[p['prompt'] for p in PLANS], negative=ce.NEGATIVE)
    GEN_FP = ce.generation_fingerprint(INP.name, FROZEN['sha256'], phasec.code_tree(REPO, GEN_CODE_PATHS))
    print('inpainter:', INP.name, '| fingerprint', GEN_FP[:12])

    def stop(why):
        print('STOP:', why)
        return why

    def pair_paths(p):
        stem = Path(p['uid']).stem
        return PAIRS / f'{stem}_edited.png', PAIRS / f'{stem}_mask.png'

    def run_one(p):
        orig = np.asarray(Image.open(PHOTOS / p['file_name']).convert('RGB'))
        mask = ce.dilate(ce.instance_mask(p['ann'], p['width'], p['height']))
        t = time.time()
        try:
            gen = INP.inpaint(orig, mask, p['prompt'], negative=ce.NEGATIVE, seed=p['gen_seed'],
                              steps=ce.STEPS, guidance=ce.GUIDANCE)
            edited, error = ce.composite(orig, gen, mask), None
        except Exception as e:   # noqa: BLE001 - a failed generation is a drop (pre-registered)
            print('  failed', p['uid'], type(e).__name__, e)
            edited, error = None, f'{type(e).__name__}: {e}'[:300]
        kept, reason = ce.keep_pair(orig, edited, mask)
        rec = {'uid': p['uid'], 'kept': kept, 'reason': reason, 'seconds': round(time.time() - t, 2),
               'fingerprint': GEN_FP, 'mean_change': None if edited is None else round(ce.visible_change(orig, edited, mask), 3)}
        if error:
            rec['error'] = error
        if kept:
            e_path, m_path = pair_paths(p)
            Image.fromarray(edited).save(e_path)
            Image.fromarray(mask.astype(np.uint8) * 255).save(m_path)
        return rec

    if DRY:   # the archive path: smoke records from an earlier notebook version are kept apart, never mixed
        RECORDS_FILE.write_text(''.join(json.dumps({'uid': p['uid'], 'kept': True, 'reason': 'kept', 'seconds': 1.0,
                                                    'fingerprint': 'an earlier notebook'}) + '\n' for p in PLANS[:N_SMOKE]))
    _saved = read_records(RECORDS_FILE)
    if v2.smoke_to_archive(_saved, GEN_FP, [p['uid'] for p in PLANS[:N_SMOKE]]):
        # only the smoke pairs, made before the notebook changed: kept apart and reported, never mixed;
        # the full run makes every pair once under this fingerprint
        _dest = SMOKE_ARCHIVE / _saved[0]['fingerprint'][:12]
        _dest.mkdir(parents=True, exist_ok=True)
        for _p in PLANS[:N_SMOKE]:
            for _f in pair_paths(_p):
                if _f.is_file():
                    shutil.move(str(_f), str(_dest / _f.name))
        shutil.move(str(RECORDS_FILE), str(_dest / RECORDS_FILE.name))
        ARCHIVED = {'folder': str(_dest), 'fingerprint': _saved[0]['fingerprint'], 'records': _saved}
        print(f'smoke records made under fingerprint {_saved[0]["fingerprint"][:12]} archived to {_dest}')
        _saved = []
    DONE = {r['uid']: r for r in _saved}
    ce.check_resume([r for r in DONE.values() if r['fingerprint'] not in EQUIVALENT_FPS], GEN_FP)   # never mixes others
    KEPT_FROM = dict(collections.Counter(r['fingerprint'][:12] for r in DONE.values()))
    print('saved pairs kept, by generation fingerprint:', KEPT_FROM or 'none')
    targets = PLANS[:N_SMOKE] if SMOKE_ONLY else PLANS
    todo = [p for p in targets if p['uid'] not in DONE]   # once each: a recorded failure is a drop, never retried
    print(f'{len(targets)} targets, {len(todo)} to generate')
    with open(RECORDS_FILE, 'a') as fh:
        for i, p in enumerate(todo):
            used = (time.time() - T0) / 3600 * RATE
            if not DRY and used >= CAP - RESERVE_CU:
                STOPPED = stop(f'cap: {used:.2f} CU used this session of {CAP} CU: stop; resume in a new session within the cap')
                break
            rec = run_one(p)
            DONE[p['uid']] = rec
            fh.write(json.dumps(rec) + '\n'); fh.flush()
            print(f"  {i + 1}/{len(todo)} {p['uid']} {rec['reason']} {rec['seconds']} s")
            if rec['seconds'] > MAX_S_PER_IMAGE and not DRY:
                STOPPED = stop(f"{rec['seconds']} s for one image > {MAX_S_PER_IMAGE} s: stop and ask Dhanush")
                break
            if ce.consecutive_failures([DONE[q['uid']] for q in todo[:i + 1]]) >= MAX_FAILS:
                STOPPED = stop(f"{MAX_FAILS} generation failures in a row (last: {rec.get('error')}): stop and report")
                break"""

C07 = r"""# Cell 7 (generate): the drop rule over all 150 pairs; if it passes, the tar and the eye-check list
FULL = None
if (MODE == 'generate' or DRY) and not SMOKE_ONLY and STOPPED is None:
    done = [DONE[p['uid']] for p in PLANS if p['uid'] in DONE]
    assert len(done) == len(PLANS), f'{len(done)} of {len(PLANS)} pairs recorded'
    RULE = v2.drop_rule([r['kept'] for r in done], N_PAIRS, MAX_DROPS)
    FULL = {'drop_rule': RULE, 'dropped': [{'uid': r['uid'], 'reason': r['reason']} for r in done if not r['kept']]}
    if RULE['pass']:
        rows = []
        for p in PLANS:   # the real photo and, if kept, its edited copy with the mask
            rows.append({'uid': p['uid'], 'path': str(PHOTOS / p['file_name']), 'source': 'coco_train2017',
                         'label': 'real', 'category': p['category'], 'pair': p['uid']})
            if DONE[p['uid']]['kept']:
                e_path, m_path = pair_paths(p)
                rows.append({'uid': ce.edited_uid(p['uid']), 'path': str(e_path), 'mask_path': str(m_path),
                             'source': 'claims_edit_v2', 'label': 'edited', 'category': p['category'],
                             'damage': p['damage'], 'pair': p['uid']})
        build = LOCAL / 'build'
        MAN = testcache.publish(testcache.build(rows, 'claims_edit_v2', build), build, CACHE, seed=SEED)
        FULL['tar'] = {'images': MAN['images'], 'masks': MAN['masks'], 'tar_sha256': MAN['tar_sha256']}
        FULL['eye_check_uids'] = ce.eye_check_sample({'plans': PLANS}, min(30, len(PLANS)), seed=SEED)
        print('PASS:', RULE)
    else:
        print('FAIL (STOP): Claims-Edit is reported as failed with both attempts; no third build:', RULE)"""

C08 = r"""# Cell 8: the result file, the compute record (balance), release
RESULT = OUT / f'claims_edit_v2_{MODE}_seed{SEED}.json'
RESULT_DATA = {
    'step': 'Claims-Edit (C4) post-hoc rebuild from COCO train2017', 'mode': MODE, 'dry_run': DRY, 'branch': BRANCH,
    'label': 'post hoc rebuild (23 Dec 2026) after the first build failed its pre-registered drop rule (24/150)',
    'seed': SEED, 'session': info, 'list_sha256': None if FROZEN is None else FROZEN['sha256'],
    'screen': None if FROZEN is None else FROZEN['screen'], 'model': None if INP is None else INP.name,
    'model_check': MODEL_LOG, 'pins': {'weights': inpaint.KOLORS_WEIGHTS_REV, 'repo': inpaint.KOLORS_REPO_REV},
    'generation_fingerprint': GEN_FP, 'smoke_only': SMOKE_ONLY, 'stopped': STOPPED,
    'smoke_archived': ARCHIVED, 'estimate_cu': EST_CU, 'equivalent_fingerprints': EQUIVALENT_FPS,
    'pairs_by_fingerprint': dict(collections.Counter(r['fingerprint'] for r in DONE.values())),
    'records': {'done': len(DONE), 'kept': sum(1 for r in DONE.values() if r['kept'])}, 'full': FULL,
    'caps': {'cap_cu': CAP_CU, 'rebuild_balance_start': REBUILD_BALANCE_START, 'balance_start': CU_BALANCE_START,
             'cap_this_session_cu': CAP},
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
}
RESULT.write_text(json.dumps(RESULT_DATA, indent=1, default=str))
print('saved', RESULT)
COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name=f'compute_claims_edit_v2_{MODE}.json', balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'mode': MODE, 'cap_cu': CAP_CU,
                                'rebuild_balance_start': REBUILD_BALANCE_START})
if DRY:
    known_dif, known_br = v2.uid_of(KNOWN_DIFFSEG), v2.uid_of(KNOWN_BRGEN)
    assert KNOWN[known_dif]['pass'] is False and KNOWN[known_dif]['nearest_ref'] == 'cp1:diffseg30k/train/known.png', KNOWN
    assert KNOWN[known_br]['pass'] is False and ID_REASON in KNOWN[known_br]['reason'], KNOWN
    assert KNOWN[v2.uid_of(1004)]['pass'] is False and 'licence' in KNOWN[v2.uid_of(1004)]['reason'], KNOWN   # -ND
    assert REFS['counts']['p6'] == 1 and all(REFS['counts'][t] == 1 for t in TEST_TARS), REFS['counts']   # P6 hashed too
    sc = FROZEN['screen']['self_check']
    assert ARCHIVED is not None and len(ARCHIVED['records']) == N_SMOKE, ARCHIVED   # archived, then all pairs regenerated
    assert all(r['fingerprint'] == GEN_FP for r in DONE.values()) and len(DONE) == N_PAIRS
    assert sc['brgen_coco_id'] == KNOWN_BRGEN and ID_REASON in sc['brgen']['reason'] and sc['diffseg']['pass'] is False, sc
    assert FROZEN['images'] == N_PAIRS and v2.list_intact(json.loads(LIST_FILE.read_text()))
    assert not {known_dif, known_br} & {p['uid'] for p in FROZEN['plans']}
    assert all(p['author'] == 'Fake Author' and p['photo_sha256'] for p in FROZEN['plans'])
    assert FULL['drop_rule']['pass'] and FULL['tar']['masks'] == N_PAIRS and INP.calls == N_PAIRS
    assert testcache.is_ready(CACHE, 'claims_edit_v2') and len(FULL['eye_check_uids']) == N_PAIRS
if not DRY:   # every Drive write (records, pairs, tar, result) uploaded before the runtime goes
    from google.colab import drive as _drive
    _drive.flush_and_unmount()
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


def _stamp(cells):
    import hashlib
    import json as _json

    rev = hashlib.sha256(_json.dumps([c["source"] for c in cells]).encode()).hexdigest()[:12]
    for c in cells:
        c["source"] = [line.replace("@@NB_REV@@", rev) for line in c["source"]]
    return cells


CELLS = _stamp(CELLS)

if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=META))
