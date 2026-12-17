"""Generator for ``notebooks/29_figures.ipynb`` (manuscript figures; CPU, L4 fallback only on a STOP).

Change notebook 29 only here, then run ``python tools/notebooks/make_nb29.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbgen import code, main, md  # noqa: E402

TARGET = "notebooks/29_figures.ipynb"

C00 = r"""# 29 · Manuscript figures (CPU runtime; L4 only for a fallback after a STOP)

**CPU runtime**, about 0.2-0.3 CU (estimate, not a measurement; cell 4's COCO download and matching is most of it). Local disk: about 25 GB free needed for COCO 2014 (deleted in cell 4). Plan approved by Dhanush on 17 Dec 2026 (PR E):

- **Inputs only from tag `v1.0-results`** (`fc70eed`). Cell 3 rebuilds every notebook 20 table with the same seeded code and checks that the render equals `docs/RESULTS.md` at the tag **line for line**; every other input is a file whose SHA-256 the tag records, directly or through a file it records. Each input and its hash go into `runs/figures/figures_manifest.json`. **Any failure stops before a figure is written.**
- **The shown images are fixed by a rule before any recompute** (`reporting/figselect.py`, seed 42): per base type and IoU tertile a seeded walk through the images for P2 (a failure is always shown), two edited, non-flagged P6 images for the randomization grid. A mismatch never swaps an image.
- **Licence clearance of real-base images (cell 4; Dhanush, 17 Dec 2026).** DiffSeg30k publishes no COCO ids, so each real-base P2 image is matched to its COCO 2014 photo by its unedited pixels (`reporting/cocomatch.py`: thresholds fixed in code; only a unique best match with a clear margin counts). COCO 2014 (about 19 GB of zips, official zips over https from the bucket's path-style address on s3.amazonaws.com) goes to **local Colab disk only**, is CRC-checked, counted and SHA-256-recorded, and is deleted at the end of the cell. In each real-base tertile the walk takes the first image with (1) a unique match, (2) a COCO licence that allows derivatives (no -ND), (3) a Flickr author from oEmbed (1 request/s; a failure is never retried). None of these reads IoU. A tertile with no such image becomes an extra AI-base draw (said in the caption). Every visited candidate, the pool sizes and the attribution of each shown photo go into the manifest and `runs/figures/p2_selection.json`; side-by-side match previews go to `previews/`. About 30-45 min of CPU in this cell (estimate).
- **Recompute (cell 5).** The 6 P2 masks on the CPU in bf16 (the main run's autocast dtype) through the main run's code; TP / FP / FN must equal `rescore_counts_s42_p2.csv` **exactly**, else STOP. Then, and only then, set `RERUN_ON_L4 = True` on an **L4** runtime: it reruns only the differing images in bf16 (hardware checked, cap 0.3 CU). The randomization grid is CP5's cascade (same order and seed), descriptive; CP5's record is unchanged.
- **Draw (cell 6):** vector PDFs to `Paper 1/runs/figures/`, PNG previews to `runs/figures/previews/`; every number a caption may print goes to `runs/report/tables/figures.csv` for notebook 25. The two image figures (dataset pixels) stay on Drive and are never committed.

Not drawn here (inputs without a hash in the tag; Dhanush decides): the claim-flow figure and the evidence-record example (`p6_grounded_reports_seed42.jsonl`), the deletion curves (`p6_token_deletion_records_seed42.jsonl`), unified seeds 123 / 2026 in the ranking figure.

**Result** (send to Claude): the printed manifest summary and the previews folder."""

C01 = r"""# Cell 1: mount Drive, get the code at main and the tag v1.0-results, install it
import os, subprocess, sys

DRY = os.environ.get('EVIGROUND_DRY_RUN') == '1'   # CI / local test: fake inputs, temp folders
REPO_URL = 'github.com/DHANUSHKUMMARI/Paper1.git'
BRANCH = 'main'                                    # 'claude/nice-curie-3tzxzr' before the merge
TAG = 'v1.0-results'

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
        r = subprocess.run(['git', '-C', REPO, 'fetch', '--depth', '1', 'origin', 'tag', TAG],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f'git fetch of tag {TAG} failed')
        subprocess.run(['git', '-C', REPO, 'remote', 'set-url', 'origin', f'https://{REPO_URL}'],
                       check=True)
    else:
        subprocess.run(['git', '-C', REPO, 'pull', '--ff-only'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', REPO], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r',
                    os.path.join(REPO, 'reporting', 'requirements.txt')], check=True)
    import importlib, importlib.metadata as _md
    from packaging.version import Version
    try:   # Colab's torchao 0.10 makes peft refuse to add LoRA layers (as notebook 20)
        if Version(_md.version('torchao')) < Version('0.16.0'):
            subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=True)
            importlib.invalidate_caches()
    except _md.PackageNotFoundError:
        pass

sys.path.insert(0, os.path.join(REPO, 'src'))
for _name in [m for m in sys.modules if m == 'eviground' or m.startswith('eviground.')]:
    del sys.modules[_name]
sys.path.insert(0, REPO)
for _name in [m for m in sys.modules if m == 'reporting' or m.startswith('reporting.')]:
    del sys.modules[_name]
import reporting
assert os.path.realpath(os.path.dirname(reporting.__file__)) == os.path.realpath(os.path.join(REPO, 'reporting')), (
    f'reporting imported from {reporting.__file__}, not from {REPO}')
print('repo:', REPO, '| branch:', BRANCH, '| dry run:', DRY)"""

C02 = r"""# Cell 2: settings
import csv, datetime, hashlib, json, shutil, tempfile, time
from pathlib import Path
import numpy as np
import torch
from eviground.config import load_config
from eviground.env import get_paths, session_info
from eviground.utils import session
from eviground import plot_style as style
from reporting import fake, figbuild, figfake, figinputs, figrecompute, figselect, registry, results_md, tables
from reporting import msfigures as mf
from reporting import phase_c_stats as pcs

SEED = 42
RERUN_ON_L4 = False        # set True ONLY after cell 5 stopped on a count mismatch, on an L4 runtime
L4_CAP_CU = 0.3            # Dhanush, 17 Dec 2026
CU_BALANCE_START = None    # REQUIRED for the L4 rerun only: the balance Colab shows now
N_BOOT = 10_000
T0 = time.time()
RATE = session.CU_RATES['L4' if RERUN_ON_L4 else 'cpu']
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_figures_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    N_BOOT = 200
paths.ensure()
ROOT = paths.root
PC = paths.runs / 'phase_c'
OUT = paths.runs / 'figures'
PREVIEWS = OUT / 'previews'
TABLES = paths.runs / 'report' / 'tables'
MANIFEST = OUT / 'figures_manifest.json'
STATE = OUT / 'recompute_state.json'      # the CPU pass's result, read by the L4 rerun
MASKS = OUT / 'p2_masks.npz'              # dataset pixels: Drive only, never committed
for d in (OUT, PREVIEWS, TABLES):
    d.mkdir(parents=True, exist_ok=True)
FIG_IN = paths.runs / 'figfake' if DRY else PC   # the dry run's figure inputs sit apart from its Phase C folder
FILES = {   # every figure input; its hash must be recorded by the tag (cell 3)
    'cp4_gate': paths.runs / 'checkpoints' / 'cp4_generalization_gate_seed42.json',
    'cp5_token': paths.runs / 'cp5' / 'cp5_token_deletion_seed42.json',
    'ablation5': paths.runs / 'cp6' / 'ablation5_seed42.json',
    'block_det_p1': FIG_IN / 'block_det_p1.json',
    'p1_detection_s42': FIG_IN / 'p1_detection_seed42.csv',
    'p1_detection_s123': FIG_IN / 'p1_detection_seed123.csv',
    'p1_detection_s2026': FIG_IN / 'p1_detection_seed2026.csv',
    'p1_unified_s42': FIG_IN / 'p1_unified_s42_seed42.csv',
    'rescore_p2_s42': FIG_IN / 'rescore_counts_s42_p2.csv',
}
ABL5_CSV = paths.runs / 'cp6' / 'ablation5_per_image_seed42.csv'
SUBSETS_FILE = paths.runs / 'checkpoints' / 'eval_subsets.json'
BEST = paths.runs / 'eviground_ctx_unified_seed42' / 'best.pt'
TEST_CACHE = paths.runs / 'cache' / 'tests'
P6_TAR = paths.runs / 'cache' / 'p6_images.tar'
P6_MAN = paths.runs / 'cache' / 'p6_images_manifest.json'
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| L4 rerun:', RERUN_ON_L4)"""

C03 = r"""# Cell 3: the pre-render gate. Nothing is drawn unless every check passes.
if DRY:   # notebook 20's fake world, plus the figure inputs (fake.write leaves the Phase C folder empty)
    fake.write(ROOT, skip=('cp8_generation',))
    FIG_IN.mkdir(parents=True, exist_ok=True)
    _g = json.loads(FILES['cp4_gate'].read_text())
    for _v, _d in figfake.gate()['p1']['detection'].items():
        _g['p1']['detection'][_v]['mean_acc'] = _d['mean_acc']
        for _k, _x in _d['per_generator'].items():
            _g['p1']['detection'][_v]['per_generator'][_k].update(acc=_x['acc'], acc_generated=_x['acc_generated'])
    FILES['cp4_gate'].write_text(json.dumps(_g))
    _rows, _parts = figfake.ablation5_per_image()
    def _csv(path, rows):
        with open(path, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    _csv(ABL5_CSV, _rows)
    _a5 = json.loads(FILES['ablation5'].read_text())
    _a5['per_image_csv'] = {'name': ABL5_CSV.name, 'sha256': figinputs.sha256_file(ABL5_CSV), 'rows': len(_rows)}
    FILES['ablation5'].write_text(json.dumps(_a5))
    _blk = {**figfake.det_block(), '_provenance': {'checkpoints': {'unified_s42': 'none (dry run)'},
            'tars': {'p2': 'none'}, 'p6_tar': 'none', 'subsets': {'P6': 'none'}}}
    FILES['block_det_p1'].write_text(json.dumps(_blk))
    for _s in (42, 123, 2026):
        _csv(FILES[f'p1_detection_s{_s}'], figfake.p1_csv(_s, ('detection', 'detection_probe')))
    _csv(FILES['p1_unified_s42'], figfake.p1_csv(4, ('unified_s42', 'unified_s42_probe')))
    _csv(FILES['rescore_p2_s42'], figfake.rescore_p2())

# 1. tables: rebuilt as notebook 20 builds them; the render must equal the tagged RESULTS.md
ALL, SRCS, PHASE_C = figbuild.build_all(ROOT, paths.runs, N_BOOT)
if DRY:   # the dry run's "tag" is its own render, plus the figure files' hashes; a changed line must STOP
    TEXT = results_md.render(ALL, {n: f'`tables/{n}.csv`' for n in ALL}, 'dry run, commit dry')
    try:
        figinputs.check_tables(ALL, TEXT.replace('| ', '|  ', 1))
        raise RuntimeError('a changed RESULTS.md line was not caught')
    except figinputs.Stop as e:
        print('dry run, changed line caught:', str(e).splitlines()[0])
    HASHED = TEXT + '\n' + ' '.join(figinputs.sha256_file(p) for p in FILES.values()) + '\n'
else:
    TEXT = HASHED = figinputs.tagged_results(Path(REPO))
figinputs.check_tables(ALL, TEXT)
print(f'tables: {len(ALL)} rebuilt; the render equals {figinputs.TAG}:docs/RESULTS.md line for line')

# 2. files: each hash recorded by the tag (directly, or inside a file the tag records)
MAN = figinputs.Manifest(ROOT, HASHED)
for name, p in FILES.items():
    MAN.direct_file(name, p)
MAN.chained_file('ablation5_per_image', ABL5_CSV, json.loads(FILES['ablation5'].read_text())['per_image_csv']['sha256'], 'ablation5')
if DRY:   # a tampered file must STOP
    _bad = paths.runs / 'figfake' / 'tampered.csv'
    _bad.write_text('x\n')
    try:
        MAN.direct_file('tampered', _bad)
        raise RuntimeError('a file without a tagged hash was not caught')
    except figinputs.Stop as e:
        print('dry run, untagged file caught:', e)
PROV = json.loads(FILES['block_det_p1'].read_text())['_provenance']   # block_det_p1 is hashed in the tag
if not DRY:
    STORED = json.loads(SUBSETS_FILE.read_text())
    from eviground.eval import subsets
    assert subsets.intact(STORED['P6']), 'eval_subsets.json P6 was changed: stop and ask Dhanush'
    MAN.chained_value('P6_subset', STORED['P6']['sha256'], PROV['subsets']['P6'], 'block_det_p1')
    MAN.chained_file('unified_s42_checkpoint', BEST, PROV['checkpoints']['unified_s42'], 'block_det_p1')
    from eviground.data import testcache
    MAN.chained_value('p2_tar', json.loads(testcache.paths(TEST_CACHE, 'p2')[1].read_text())['tar_sha256'],
                      PROV['tars']['p2'], 'block_det_p1')
    MAN.chained_value('p6_tar', json.loads(P6_MAN.read_text())['tar_sha256'], PROV['p6_tar'], 'block_det_p1')
    # the copied tars are checked against these manifests again when they are unpacked (cells 4 and 5)

# 3. the shown images, fixed by the rule before any recompute
def read(name):
    rows = registry.read_csv(FILES[name])
    assert not registry.is_pending(rows), name
    return rows
RESCORE = read('rescore_p2_s42')
ABL5_ROWS = registry.read_csv(ABL5_CSV)
FLAGGED = sorted({r['uid'] for r in ABL5_ROWS if r['flagged'] in ('1', 'True', 'true')})
if DRY:
    PART_OF = _parts
else:
    PART_OF = {u: STORED['P6']['part_of'][u] for u in STORED['P6']['uids']}
from eviground.eval import p6data
LABELS = {u: ('edited' if p in p6data.EDITED_PARTS else p) for u, p in PART_OF.items()}
RAND_CHOSEN = figselect.randomization_examples(PART_OF, LABELS, FLAGGED, seed=SEED)
print('randomization images (rule: seed 42, 2 of the edited non-flagged P6 images):', RAND_CHOSEN)
print('unified seed-42 checkpoint SHA-256:', PROV['checkpoints']['unified_s42'])
MAN.write(MANIFEST, chosen={'randomization': RAND_CHOSEN}, code_commit=info['git_commit'])
print('gate passed; manifest ->', MANIFEST)"""

C03B = r"""# Cell 4: licence clearance of the real-base images, then the P2 draw (seed 42). No IoU is read here.
from reporting import cocomatch as cm, figlicence as fl
import zipfile
SELECTION = OUT / 'p2_selection.json'   # made once; a rerun reads it back, so no image is ever swapped
COCO_DIR = paths.local_data / 'coco2014'   # local Colab disk only, never Drive; deleted at the end of this cell
RESCORE_SHA = MAN.inputs['rescore_p2_s42']['sha256']
if not DRY:
    from eviground.data import testcache
    from eviground.eval import phasec, testsets
    _rows = {r['uid']: r for r in testcache.stage(TEST_CACHE, 'p2', paths.local_data / 'figures')}   # tar checked
    P2_ITEMS = lambda uids: phasec.prefetch(testsets.file_item_tasks([_rows[u] for u in uids]), workers=2, depth=8)  # noqa: E731
if SELECTION.is_file():
    SEL = json.loads(SELECTION.read_text())
    assert SEL['rescore_sha256'] == RESCORE_SHA, 'p2_selection.json was made from other counts: stop and ask Dhanush'
    print('P2 selection read back from', SELECTION, '(not redone)')
else:
    _members = figselect.p2_examples(RESCORE)['tertiles']   # tertile membership only (uid lists)
    REAL_POOL = sorted({u for k, us in _members.items() if k.startswith(figselect.REAL + '/') for u in us})
    # 1. COCO 2014: download, CRC test, count, SHA-256
    if DRY:
        _world = figfake.coco_world(REAL_POOL, COCO_DIR)
        ZIPS = {k + '.zip': v for k, v in _world['zips'].items()}
        ANN = _world['annotations']
        FETCH, LIMIT = _world['fetch'], fl.RateLimit(0.0)
    else:
        COCO_DIR.mkdir(parents=True, exist_ok=True)
        for _name, _spec in cm.COCO2014.items():
            _r = subprocess.run(['wget', '-q', '-c', '-O', str(COCO_DIR / _name), _spec['url']])
            if _r.returncode != 0:   # a partial file is removed, so a rerun starts clean
                (COCO_DIR / _name).unlink(missing_ok=True)
                raise RuntimeError(f'STOP: the download of {_name} failed (wget exit {_r.returncode}); run cell 4 again')
        print('COCO 2014 downloaded (official zips, https; every zip is checked below)')
        ZIPS = {n: {'path': COCO_DIR / n, 'prefix': s['prefix'], 'count': s['count']} for n, s in cm.COCO2014.items() if 'prefix' in s}
        ANN = COCO_DIR / 'annotations_trainval2014.zip'
        FETCH, LIMIT = fl.oembed_fetch, fl.RateLimit(fl.MIN_INTERVAL_S)
    COCO_FILES = [cm.verify_zip(z['path'], z['prefix'], z['count']) for z in ZIPS.values()]
    COCO_FILES.append(cm.verify_zip(ANN, required=[f'annotations/captions_{s}.json' for s in ('train2014', 'val2014')]))
    with zipfile.ZipFile(ANN) as _z:
        IMAGES, LIC_NAMES = cm.coco_meta([json.loads(_z.read(f'annotations/captions_{s}.json')) for s in ('train2014', 'val2014')])
    print('COCO 2014:', [(f['name'], f['bytes']) for f in COCO_FILES], '|', len(IMAGES), 'images in the caption files')
    # 2. thumbnails of every COCO photo, then a match for every real-base P2 image (unedited pixels only)
    _by_name = {im['file_name']: i for i, im in IMAGES.items()}
    _t = time.time()
    BANK = cm.Bank.from_images(x for z in ZIPS.values() for x in cm.zip_images(z['path'], z['prefix'], _by_name))
    assert len(BANK.ids) == sum(z['count'] for z in ZIPS.values())
    print(f'bank: {len(BANK.ids)} COCO thumbnails in {time.time() - _t:.0f} s')
    if DRY:
        _arrays = _world['p2']
    else:
        _arrays = {it.uid: {'image': it.image, 'edited': it.mask} for it in P2_ITEMS(REAL_POOL)}
    MATCHES = {u: cm.match(_arrays[u]['image'], _arrays[u]['edited'], BANK) for u in REAL_POOL}
    MATCH_COUNTS = cm.counts(MATCHES)
    print('matches over', len(REAL_POOL), 'real-base images:', MATCH_COUNTS)
    LIC_OK = sorted(u for u in REAL_POOL if fl.licence_record(u, MATCHES, IMAGES, LIC_NAMES)['licence_ok'])
    POOLS = figselect.pool_sizes({k: v for k, v in _members.items() if k.startswith(figselect.REAL + '/')}, LIC_OK)
    print('real-base pools before / after the licence filter:', POOLS)
    # 3. the seeded walk (oEmbed only for candidates it reaches)
    CLEAR = fl.make_clear(MATCHES, IMAGES, LIC_NAMES, lambda pid: fl.oembed_author(pid, FETCH, LIMIT))
    _sel = figselect.p2_examples(RESCORE, seed=SEED, clear=CLEAR)
    ATTRIBUTION, SHOWN = {}, {}
    for v in _sel['visits']:
        if v['ok']:
            ATTRIBUTION[v['uid']] = fl.attribution(v)
            SHOWN[v['uid']] = {k: v[k] for k in ('coco_id', 'licence', 'licence_short', 'author', 'author_url', 'url', 'flickr_url', 'oembed_license')}
    # 4. side-by-side previews (COCO crop | DiffSeg30k image) for checking each match by eye
    for u, rec in SHOWN.items():
        _f = IMAGES[rec['coco_id']]['file_name']          # COCO_<split>_<id>.jpg
        _z = ZIPS[_f.split('_')[1] + '.zip']
        _pair = cm.side_by_side(cm.read_image(_z['path'], _z['prefix'] + _f), _arrays[u]['image'], _arrays[u]['edited'])
        from PIL import Image
        Image.fromarray(_pair).save(PREVIEWS / ('match_' + u.replace('/', '_') + '.png'))
    SEL = {'rescore_sha256': RESCORE_SHA, 'chosen': _sel['chosen'], 'fallbacks': _sel['fallbacks'],
           'visits': [{k: v.get(k) for k in ('tertile', 'rank', 'uid', 'match', 'coco_id', 'licence_id', 'licence', 'oembed', 'ok')} for v in _sel['visits']],
           'match_counts': MATCH_COUNTS, 'match_rule': {k: getattr(cm, k) for k in ('FINE', 'COARSE', 'TOP_K', 'MAX_MAD', 'MARGIN', 'MIN_CLEAN', 'MIN_CLEAN_COARSE')},
           'real_pool': len(REAL_POOL), 'pools': POOLS, 'shown': SHOWN, 'attribution': ATTRIBUTION, 'coco_files': COCO_FILES}
    SELECTION.write_text(json.dumps(SEL, indent=1, default=str))
    del BANK, _arrays
    shutil.rmtree(COCO_DIR, ignore_errors=True)   # the COCO images are not kept
    assert not COCO_DIR.exists()
P2_CHOSEN = SEL['chosen']
print('P2 images (rule: seed 42, per base type and IoU tertile; real-base cleared by licence):')
for c in P2_CHOSEN:
    print(f"  {c['uid']:40s} {c['base_type']:6s} {c['tertile']:8s} IoU {c['iou']:.4f}" + ('  (extra AI-base draw)' if c.get('fallback') else ''))
for v in SEL['visits']:
    print(f"    visited {v['tertile']:8s} #{v['rank']}: {v['uid']} match={v['match']} coco={v['coco_id']} licence={v['licence']} oEmbed={v['oembed']} -> {'shown' if v['ok'] else 'skipped'}")
LICENCE_CHECK = {k: SEL[k] for k in ('fallbacks', 'visits', 'match_counts', 'match_rule', 'real_pool', 'pools', 'shown', 'coco_files')}
MAN.write(MANIFEST, chosen={'p2': P2_CHOSEN, 'randomization': RAND_CHOSEN}, code_commit=info['git_commit'],
          licence_check=LICENCE_CHECK)
print('selection fixed; manifest ->', MANIFEST)"""

C04 = r"""# Cell 5: recompute the 6 P2 masks (exact counts required) and the randomization maps
from eviground.eval import runner
CONFIG = 'debug' if DRY else 'base'
HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')
cfg = load_config(CONFIG, [f'model.semantic.cache_dir={HF_CACHE}'])
if RERUN_ON_L4:
    DEVICE = torch.device('cuda')
    runner.set_amp_dtype('bf16')
    HW = figrecompute.check_l4(DEVICE, 'bf16')
    _balance = float(CU_BALANCE_START) if isinstance(CU_BALANCE_START, (int, float)) else 0.0
    assert _balance > 0, 'type the Colab balance into CU_BALANCE_START (cell 2)'
    assert L4_CAP_CU <= _balance, 'the cap is above the balance'
    AMP = lambda: runner.autocast(DEVICE)  # noqa: E731
else:
    DEVICE = torch.device('cpu')
    HW = figrecompute.hardware_label(DEVICE, 'bf16')
    AMP = figrecompute.cpu_bf16
DEADLINE = T0 + L4_CAP_CU / RATE * 3600 if RERUN_ON_L4 else None
if DRY:   # a tiny random model and made-up images: the code path, not the numbers
    from eviground.models.eviground import build_model
    from eviground.eval.tiled import Item
    torch.manual_seed(SEED)
    MODEL = build_model(cfg.model).to(DEVICE).eval()
    _rng = np.random.default_rng(1)
    def _item(uid):
        m = np.zeros((300, 280), bool); m[40:160, 60:200] = True
        return Item(uid, _rng.integers(0, 255, (300, 280, 3), dtype=np.uint8), m, None, {'base_type': 'real'})
    P2_ITEMS = lambda uids: [_item(u) for u in uids]  # noqa: E731   (made-up images for the recompute)
    P6_ARRAYS = {u: {'image': _rng.integers(0, 255, (300, 280, 3), dtype=np.uint8), 'mask': _item(u).mask} for u in RAND_CHOSEN}
else:
    MODEL = runner.load_trained(cfg.model, BEST, DEVICE)
    from eviground.eval import p6cache
    _local = paths.local_data / 'p6_images.tar'
    shutil.copyfile(P6_TAR, _local)
    _cache = p6cache.read_cache(_local, P6_MAN, paths.local_data / 'p6_cache')   # tar and members checked
    P6_ARRAYS = {a['uid']: a for a in p6cache.cached_arrays(RAND_CHOSEN, _cache, paths.local_data / 'p6_cache')}
PREDICT = runner.joint_predictor(MODEL, None, DEVICE)   # the model alone, as the main run's P2
from eviground.eval import rescore

SAVED = {r['uid']: r for r in RESCORE}
state = json.loads(STATE.read_text()) if (RERUN_ON_L4 and STATE.is_file()) else None
if RERUN_ON_L4:
    assert state and state['mismatch'], 'nothing to rerun: run cell 5 on the CPU first'
    todo = sorted(state['mismatch'])
else:
    todo = [c['uid'] for c in P2_CHOSEN]
GUARD = figrecompute.cu_guard(DEADLINE, L4_CAP_CU, time.time)   # checked per image and per randomization step
recs, arrays = figrecompute.p2_pass(PREDICT, figrecompute.guarded(P2_ITEMS(todo), GUARD), DEVICE, AMP)
GUARD()
counts = {r['uid']: r for r in rescore.p2_rows(recs, 'model')}
assert set(counts) == set(todo), f'images not scored: {sorted(set(todo) - set(counts))}'
if DRY:   # the made-up images have no saved counts: use these, then check a changed count is caught
    SAVED = {u: {**SAVED.get(u, {}), **{k: counts[u][k] for k in figrecompute.COUNT_KEYS}} for u in counts}
    _u = todo[0]
    assert figrecompute.count_mismatches([{**counts[_u], 'tp': int(counts[_u]['tp']) + 1}], SAVED) == {
        _u: {'tp': (int(counts[_u]['tp']) + 1, int(counts[_u]['tp']))}}
MISMATCH = figrecompute.count_mismatches(counts.values(), SAVED)
HARDWARE = dict(state['hardware']) if state else {}
HARDWARE.update({u: HW for u in counts if u not in MISMATCH})
if MASKS.is_file() and RERUN_ON_L4:
    with np.load(MASKS, allow_pickle=False) as z:
        kept = {k: z[k] for k in z.files}
else:
    kept = {}
for u in counts:
    if u not in MISMATCH:
        for k in ('image', 'mask', 'pred'):
            kept[f'{u}::{k}'] = arrays[u][k]
np.savez_compressed(MASKS, **kept)
STATE.write_text(json.dumps({'mismatch': sorted(MISMATCH), 'hardware': HARDWARE, 'details': {u: {k: list(v) for k, v in d.items()} for u, d in MISMATCH.items()}}, indent=1))
for u in todo:
    print(f"  {u:40s} {HW:14s} " + ('counts equal' if u not in MISMATCH else f'DIFFERS {MISMATCH[u]}'))
if MISMATCH:
    raise AssertionError(f'STOP: {len(MISMATCH)} image(s) differ from rescore_counts_s42_p2.csv on {HW}; '
                         'set RERUN_ON_L4 = True on an L4 runtime and run cells 1-5 again (only these are rerun; the P2 selection is read back, never redone)')

# randomization: CP5's cascade on the best tile of each chosen image (same steps, order and seed)
from eviground.data import tiles as tiling
from eviground.explain import cp5, faithfulness
_tiles = []
for u in RAND_CHOSEN:
    a = P6_ARRAYS[u]
    h, w = a['mask'].shape
    le, tp, ri, bo = faithfulness.best_tile(a['mask'], tiling.tile_boxes(h, w))
    _tiles.append(cp5.to_tensor(a['image'], DEVICE)[:, tp:bo, le:ri])
RAND_MAPS = figrecompute.randomization_maps(MODEL, torch.stack(_tiles), seed=SEED, amp=AMP, guard=GUARD)
GUARD()
RAND_HW = HW
print('randomization maps:', {k: [tuple(x.shape) for x in v] for k, v in RAND_MAPS.items()}, 'on', RAND_HW)"""

C05 = r"""# Cell 6: draw the figures (PDF + PNG preview) and write every caption number to figures.csv
if DRY:   # the fake world's Phase C tables are PENDING: the dry run draws from made-up rows with the same names
    _o, _b = figfake.p5_rows(); _a2, _a5, _a4 = figfake.ablation_rows()
    FIG_TABLES = {'p5_robustness': _o, 'p5_baselines': _b, 'ablation2': _a2, 'ablation5': _a5, 'ablation4': _a4,
                  'p3b_postfreeze': figfake.p3b_rows(), 'faithfulness': figfake.faith_rows(), 'cp4_dev': figfake.cp4_dev_rows()}
else:
    FIG_TABLES = ALL   # the rebuilt tables that rendered the tagged RESULTS.md
rows = FIG_TABLES.__getitem__
SHA = {n: v['sha256'] for n, v in MAN.inputs.items()}
SRC = {n: v['path'] for n, v in MAN.inputs.items()}
src = lambda n: (SRC[n], SHA[n])  # noqa: E731
GATE = json.loads(FILES['cp4_gate'].read_text())
DET_BLOCK = json.loads(FILES['block_det_p1'].read_text())
CAPS, DRAWN = [], {}
def draw(name, made):
    fig, caps = made
    DRAWN[name] = str(style.save(fig, OUT / f'{name}.pdf', PREVIEWS))
    CAPS.extend(caps)
    import matplotlib.pyplot as plt; plt.close(fig)
    print(f'{name:28s} {len(caps):4d} caption numbers -> {DRAWN[name]}')

_diff = mf.check_per_generator(mf.per_generator_values(GATE))
assert not _diff, f'STOP: the per-generator numbers differ from the 4 Dec figure: {_diff}'
draw('detection_per_generator', mf.fig_per_generator(GATE, *src('cp4_gate')))
draw('robustness', mf.fig_robustness(rows('p5_robustness'), rows('p5_baselines')))
draw('ablation', mf.fig_ablation(rows('ablation2'), rows('ablation5'), rows('ablation4')))
draw('hallucination', mf.fig_hallucination(rows('ablation5'), ABL5_ROWS, *src('ablation5_per_image'), PART_OF))
_det = read('p1_detection_s42'); _uni = read('p1_unified_s42')
_pairs = lambda rs, head: [(r['label'], r['label_pred']) for r in rs if r['head'] == head and r['version'] == 'raw']  # noqa: E731
_uni_pairs = _pairs(_uni, 'unified_s42') + [('edited', r['label_pred']) for r in RESCORE]
_p3b_src = next(((r['source'], r['sha256']) for r in rows('p3b_postfreeze') if r['row'] == 'confusion'), ('-', '-'))
draw('confusion', mf.fig_confusion(_pairs(_det, 'detection'), _uni_pairs, rows('p3b_postfreeze'),
                                   {'det': src('p1_detection_s42'), 'uni': src('p1_unified_s42'), 'p3b': _p3b_src}))
_probe = mf.Rows(rows('cp4_dev'), 'cp4_dev').row('P2 unified patch probe', 'iou_edited')
draw('localization', mf.fig_localization(RESCORE, None, _probe['value'], (_probe['source'], _probe['sha256']), src('rescore_p2_s42')))
MODELS = {'detection': [pcs.p1_rows(read(f'p1_detection_s{s}'), 'detection', 'raw') for s in (42, 123, 2026)],
          'unified': [pcs.p1_rows(_uni, 'unified_s42', 'raw')]}   # seeds 123 / 2026: their CSVs have no tagged hash
draw('ranking', mf.fig_ranking(MODELS, DET_BLOCK, src('block_det_p1')))
_tok = json.loads(FILES['cp5_token'].read_text())
draw('faithfulness', mf.fig_faithfulness(rows('faithfulness'), _tok, src('cp5_token'), RAND_MAPS,
                                         figrecompute.step_names(), RAND_HW))
with np.load(MASKS, allow_pickle=False) as z:
    EX = {c['uid']: {k: z[f"{c['uid']}::{k}"] for k in ('image', 'mask', 'pred')} for c in P2_CHOSEN}
ATTRIB = ('Images: DiffSeg30k held-out test split (dataset card: Apache-2.0; paper: the authors\' contributions CC BY 4.0, '
          'third-party content under its own licence). Real-base photos: COCO 2014 / Flickr, credited per image.')
draw('localization_examples', mf.fig_examples(P2_CHOSEN, EX, HARDWARE, ATTRIB, src('rescore_p2_s42'), per_image=SEL['attribution']))
FIG_CSV = tables.write_csv(CAPS, TABLES / 'figures.csv')
MAN.write(MANIFEST, chosen={'p2': P2_CHOSEN, 'randomization': RAND_CHOSEN}, code_commit=info['git_commit'],
          licence_check=LICENCE_CHECK, hardware={'p2_masks': HARDWARE, 'randomization': RAND_HW}, figures=DRAWN,
          figures_csv={'path': str(FIG_CSV), 'sha256': figinputs.sha256_file(FIG_CSV), 'rows': len(CAPS)})
print(f'{len(DRAWN)} figures, {len(CAPS)} caption numbers ->', FIG_CSV)"""

C06 = r"""# Cell 7: the compute record
COMPUTE = session.finish(OUT, T0, gpu='L4' if RERUN_ON_L4 else 'cpu', name='compute_figures.json',
                         extra={'git_commit': info['git_commit'], 'hardware': HW})
if DRY:
    assert len(DRAWN) == 9 and all(Path(p).is_file() for p in DRAWN.values())
    assert all((OUT / f'{n}.pdf').read_bytes()[:4] == b'%PDF' for n in DRAWN)
    assert {r['table'] for r in CAPS} == {'figures'} and FIG_CSV.is_file()
    _m = json.loads(MANIFEST.read_text())
    assert _m['tag'] == figinputs.TAG and 'ablation5_per_image' in _m['inputs'] and len(_m['chosen']['p2']) == 6
    assert any(c['tertile'] == 'failure' for c in _m['chosen']['p2'])
    _lc = _m['licence_check']
    assert _lc['match_counts']['ambiguous'] > 0 and any(v['oembed'] == 'not_found' for v in _lc['visits'])
    assert any(v['licence'] and 'NoDerivs' in v['licence'] and v['oembed'] == 'not queried' for v in _lc['visits'])
    assert all('NoDerivs' not in s['licence'] for s in _lc['shown'].values())
    assert {r['metric'] for r in CAPS if r['metric'].startswith('attribution_')}, 'no per-image attribution in the captions'
    assert not COCO_DIR.exists() and list(PREVIEWS.glob('match_*.png'))
RELEASED = session.release(DRY)"""

CELLS = [
    md("c00", C00),
    code("c01", C01),
    code("c02", C02),
    code("c03", C03),
    code("c03b", C03B),
    code("c04", C04),
    code("c05", C05),
    code("c06", C06),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS))
