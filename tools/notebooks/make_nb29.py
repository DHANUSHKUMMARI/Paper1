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
- **Recompute (cell 5).** The 6 P2 masks on the CPU in bf16 (the main run's autocast dtype) through the main run's code; TP / FP / FN must equal `rescore_counts_s42_p2.csv` **exactly**, else STOP. Then, and only then, the **light L4 path** (Dhanush, 18 Dec 2026): set `RERUN_ON_L4 = True` and `CU_BALANCE_START` on an **L4** runtime and run cells 1-5. Cell 3 skips only the table rebuild: the checkpoint, the P2 / P6 tars and the counts CSV are still checked against the tag and against the CPU gate's manifest (its SHA-256 is recorded); the images come from that manifest. Cell 5 reruns the differing images in bf16 (L4 and bf16 asserted) and computes the randomization maps; **cap 0.5 CU from cell 2** at the measured 2.74 CU/h (about 11 min), checked before each image and each randomization step. Masks and maps are saved with their SHA-256 in `runs/figures/l4_recompute.json` (also when the cap stops it). An L4 count that still differs STOPs (no tolerance); the pre-declared fallback then leaves the examples figure out (Dhanush, 22 Dec 2026: image and ground truth alone are not published; an earlier run's examples files are deleted). Then a **CPU** session runs cells 1-7: cell 5 reads the L4 outputs back (hashes checked, no recompute). The randomization grid is CP5's cascade (same order and seed), descriptive; CP5's record is unchanged.
- **Review of 22 Dec 2026 (PR E2a).**
  - The P2 walk skips images whose edited share (`gt_pixels / pixels`) is outside 1-90%, before any licence check; skips are recorded.
  - An existing `p2_selection.json` without this rule is redone **from its recorded clearances**: no download, no oEmbed. The 17 Dec file is kept as `p2_selection_17dec.json`, with its SHA-256 in the new file. Only if the walk reaches a real-base image that was never cleared does the full clearance run.
  - An image the L4 run did not score is shown as image and ground truth only, from the hash-checked P2 tar (the pre-declared no-prediction fallback). Each shown image's pixel SHA-256 and edited share are checked against the counts CSV and recorded in the manifest.
  - The per-generator figure is the P1 test split over the 3 detection seeds (mean ± SD).
  - The figures are drawn with seaborn. Every interval comes from the tagged inputs: seaborn never bootstraps.
  - Each figure passes an automatic **lint before it is saved** (`reporting/figlint.py`). It STOPs on any of these:
    - snake_case or lower-case AI / IoU / F1;
    - a missing axis label or panel letter;
    - text under 7 pt at the printed width;
    - overlapping text;
    - a model colour other than the fixed one.
- **Draw (cell 6):** vector PDFs to `Paper 1/runs/figures/`, PNG previews to `runs/figures/previews/`; every number a caption may print goes to `runs/report/tables/figures.csv` for notebook 25. The two image figures (dataset pixels) stay on Drive and are never committed.

**Post-hoc inputs (cell 5b; Dhanush, 22 Dec 2026).** The record example and the claim-flow table use `p6_grounded_reports_seed42.jsonl` and notebook 14's evidence bundles, which have no hash in the tag. Cell 5b STOPs unless (1) the reports reproduce every tagged CP6 count, (2) the claim-flow split sums to the tagged HR-GT totals and (3) the record example's panels equal its bundle and report, with ticks and crosses from a verifier rerun. Both SHA-256 go into the manifest marked post hoc. The record example shows no dataset image. Not drawn here (inputs without a hash in the tag): the deletion curves (`p6_token_deletion_records_seed42.jsonl`), unified seeds 123 / 2026 in the ranking figure.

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
from reporting import fake, figbuild, figfake, figinputs, figlint, figrecompute, figselect, p2rest, registry, results_md, tables
from reporting import msfigures as mf
from reporting import phase_c_stats as pcs

SEED = 42
RERUN_ON_L4 = False        # set True ONLY after cell 5 stopped on a count mismatch, on an L4 runtime
L4_CAP_CU = 0.5            # light L4 path, counted from this cell (Dhanush, 18 Dec 2026)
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
L4_FILE = OUT / 'l4_recompute.json'       # the light L4 path's record, read back by the CPU session
L4_OUT = {'p2_masks': OUT / 'p2_masks_l4.npz', 'randomization_maps': OUT / 'randomization_maps_l4.npz'}
L4_READ = {**L4_OUT, 'cpu_masks': MASKS}   # read back at these paths only (hashes from the L4 record)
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
    'cp6_reports': paths.runs / 'cp6' / 'cp6_reports_seed42.json',
    'cp6_analysis': paths.runs / 'cp6' / 'cp6_analysis_seed42.json',
}
# post hoc (Dhanush, 22 Dec 2026): no hash in the tag; used only if they reproduce the tagged CP6 counts (cell 5b)
GROUNDED_JSONL = paths.runs / 'cp6' / 'p6_grounded_reports_seed42.jsonl'
BUNDLES = paths.runs / 'explain' / f'p6_unified_ctx_seed{SEED}'
ABL5_CSV = paths.runs / 'cp6' / 'ablation5_per_image_seed42.csv'
SUBSETS_FILE = paths.runs / 'checkpoints' / 'eval_subsets.json'
BEST = paths.runs / 'eviground_ctx_unified_seed42' / 'best.pt'
TEST_CACHE = paths.runs / 'cache' / 'tests'
P6_TAR = paths.runs / 'cache' / 'p6_images.tar'
P6_LOCAL = paths.local_data / P6_TAR.name   # the copy on local disk (cells 5 and 5b)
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
    _dev = figfake.dev_split(figfake.rescore_p2())   # the P2 rows written below; every 5th is a dev image
    _g['dev_split'] = {**_g.get('dev_split', {}), 'dev_sha256': _dev['dev_sha256']}
    FILES['cp4_gate'].write_text(json.dumps(_g))
    (paths.runs / 'checkpoints').mkdir(parents=True, exist_ok=True)
    (paths.runs / 'checkpoints' / p2rest.DEV_FILE).write_text(json.dumps(_dev))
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
    CP6_WORLD = figfake.cp6_world(ROOT, _parts, [r['uid'] for r in _rows if r['flagged'] == '1'], seed=SEED)

# 1. tables: rebuilt as notebook 20 builds them; the render must equal the tagged RESULTS.md
if RERUN_ON_L4:   # light L4 path (Dhanush, 18 Dec 2026): only the table rebuild is skipped; every input is still checked
    TEXT = HASHED = figinputs.tagged_results(Path(REPO))
    TABLE_ALLOWLIST = []   # no rebuild, so no allowlisted difference applied
    print('L4 rerun: table rebuild skipped (cell 6 runs in the CPU session)')
else:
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
    # exact match, except the exact allowlisted blocks (figinputs.ALLOWED_DIFFS; Dhanush, 26 Dec 2026)
    TABLE_ALLOWLIST = figinputs.allowlist_record(figinputs.check_tables(ALL, TEXT))
    for _e in TABLE_ALLOWLIST:
        print(f"allowlisted difference ({_e['section']}, commit {_e['commit']}, {_e['date']}): {_e['reason']}")
        print('  tagged :', *_e['tagged'], sep='\n    ')
        print('  rebuilt:', *_e['rebuilt'], sep='\n    ')
    print(f'tables: {len(ALL)} rebuilt; the render equals {figinputs.TAG}:docs/RESULTS.md line for line '
          f'except {len(TABLE_ALLOWLIST)} allowlisted block(s)')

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
# P2 on the other 80% (ANALYSIS_PLAN amendment of 23 Dec 2026): the frozen CP4 dev list, whose sorted-list SHA-256 is
# recorded in the tag-hashed CP4 gate file; every P2 figure number comes from the images outside it
DEV = p2rest.load_dev(paths.runs / 'checkpoints', expected=None if DRY else p2rest.DEV_SHA256)
assert not registry.is_pending(DEV), DEV
MAN.chained_value('cp4_dev_split', DEV['dev_sha256'], json.loads(FILES['cp4_gate'].read_text())['dev_split']['dev_sha256'], 'cp4_gate')
RESCORE_REST = p2rest.split_rows(RESCORE, DEV['uids'], None if DRY else (p2rest.P2_ALL, p2rest.P2_DEV, p2rest.P2_REST))
assert not registry.is_pending(RESCORE_REST), RESCORE_REST
if DRY:   # 30 fake P2 rows, every 5th in the fake dev list
    assert len(RESCORE) - len(RESCORE_REST) == len(RESCORE[::5]), 'the dev images were not left out'
print(f'P2: {len(RESCORE)} images, {len(RESCORE) - len(RESCORE_REST)} in the CP4 dev list, {len(RESCORE_REST)} used for the figures')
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
if RERUN_ON_L4:   # the CPU gate's manifest is kept as it is; the inputs the L4 needs must match it
    L4_GATE = figrecompute.light_gate(MANIFEST, MAN.inputs)
    assert L4_GATE['chosen']['randomization'] == RAND_CHOSEN, 'the randomization images differ from the CPU gate: stop and ask Dhanush'
    print('light gate passed; CPU gate manifest SHA-256', L4_GATE['figures_manifest']['sha256'])
else:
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
assert SELECTION.is_file() or not RERUN_ON_L4, 'the L4 rerun needs the CPU session\'s p2_selection.json'
PREVIOUS = OUT / 'p2_selection_17dec.json'   # the selection made before the 1-90% edited-share rule (22 Dec 2026)
VISIT_KEYS = ('tertile', 'rank', 'uid', 'match', 'coco_id', 'licence_id', 'licence', 'oembed', 'ok', 'reason')
def rewalk(old):   # the walk under the share rule, from the clearances already recorded: no download, no oEmbed
    try:
        s = figselect.p2_examples(RESCORE, seed=SEED, clear=figselect.cached_clear(old['visits']))
    except figselect.NeedsClearance as e:
        print(f'the walk reached {e}, never licence-cleared: the full clearance runs (COCO download, about 45-60 min)')
        return None
    real = [c['uid'] for c in s['chosen'] if c['base_type'] == figselect.REAL]
    return {**old, 'chosen': s['chosen'], 'fallbacks': s['fallbacks'], 'share_rule': s['share_rule'],
            'visits': [{k: v.get(k) for k in VISIT_KEYS} for v in s['visits']],
            'shown': {u: old['shown'][u] for u in real}, 'attribution': {u: old['attribution'][u] for u in real}}
def keep_previous():   # the 17 Dec file is kept once, and its hash goes into the new one
    if not PREVIOUS.is_file():
        shutil.copyfile(SELECTION, PREVIOUS)
    return {'file': PREVIOUS.name, 'sha256': figinputs.sha256_file(PREVIOUS)}
SEL = OLD_SEL = json.loads(SELECTION.read_text()) if SELECTION.is_file() else None
if SEL is not None:
    assert SEL['rescore_sha256'] == RESCORE_SHA, 'p2_selection.json was made from other counts: stop and ask Dhanush'
    if SEL.get('share_rule') == list(figselect.SHARE_RANGE):
        print('P2 selection read back from', SELECTION, '(not redone)')
    else:
        assert not RERUN_ON_L4, 'the selection predates the edited-share rule: run cells 1-7 on a CPU runtime'
        SEL = rewalk(OLD_SEL)
        if SEL is not None:
            SEL['previous'] = keep_previous()
            SELECTION.write_text(json.dumps(SEL, indent=1, default=str))
            print('P2 selection redone under the 1-90% edited-share rule from the recorded clearances ->', SELECTION)
if SEL is None:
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
           'visits': [{k: v.get(k) for k in VISIT_KEYS} for v in _sel['visits']],
           'match_counts': MATCH_COUNTS, 'match_rule': {k: getattr(cm, k) for k in ('FINE', 'COARSE', 'TOP_K', 'MAX_MAD', 'MARGIN', 'MIN_CLEAN', 'MIN_CLEAN_COARSE')},
           'real_pool': len(REAL_POOL), 'pools': POOLS, 'shown': SHOWN, 'attribution': ATTRIBUTION, 'coco_files': COCO_FILES,
           'share_rule': _sel['share_rule']}
    if OLD_SEL is not None:
        SEL['previous'] = keep_previous()
    SELECTION.write_text(json.dumps(SEL, indent=1, default=str))
    if DRY:   # the re-walk from recorded clearances gives the same images; an uncleared image needs the full clearance
        assert rewalk({k: v for k, v in SEL.items() if k != 'share_rule'})['chosen'] == SEL['chosen']
        assert rewalk({**SEL, 'visits': []}) is None
        print('dry run, share-rule re-walk from recorded clearances checked')
    del BANK, _arrays
    shutil.rmtree(COCO_DIR, ignore_errors=True)   # the COCO images are not kept
    assert not COCO_DIR.exists()
P2_CHOSEN = SEL['chosen']
if RERUN_ON_L4:   # the images come from the CPU gate's manifest (no redraw)
    assert P2_CHOSEN == L4_GATE['chosen']['p2'], 'p2_selection.json differs from the CPU gate manifest: stop and ask Dhanush'
    P2_CHOSEN = L4_GATE['chosen']['p2']
print('P2 images (rule: seed 42, per base type and IoU tertile; real-base cleared by licence):')
for c in P2_CHOSEN:
    print(f"  {c['uid']:40s} {c['base_type']:6s} {c['tertile']:8s} IoU {c['iou']:.4f} edited {c['edited_share']:.1%}" + ('  (extra AI-base draw)' if c.get('fallback') else ''))
lo, hi = figselect.SHARE_RANGE
assert all(lo <= c['edited_share'] <= hi for c in P2_CHOSEN), 'a shown image is outside the edited-share rule'
for v in SEL['visits']:
    print(f"    visited {v['tertile']:8s} #{v['rank']}: {v['uid']} match={v['match']} coco={v['coco_id']} licence={v['licence']} oEmbed={v['oembed']} -> {'shown' if v['ok'] else 'skipped'}" + (f" ({v['reason']})" if v.get('reason') else ''))
LICENCE_CHECK = {k: SEL[k] for k in ('fallbacks', 'visits', 'match_counts', 'match_rule', 'real_pool', 'pools', 'shown', 'coco_files')}
if not RERUN_ON_L4:
    MAN.write(MANIFEST, chosen={'p2': P2_CHOSEN, 'randomization': RAND_CHOSEN}, code_commit=info['git_commit'],
              licence_check=LICENCE_CHECK)
print('selection fixed; manifest ->', MANIFEST)"""

C04 = r"""# Cell 5: recompute the 6 P2 masks (exact counts required) and the randomization maps
from eviground.eval import rescore, runner
SAVED = {r['uid']: r for r in RESCORE}
READ_BACK = (not RERUN_ON_L4) and L4_FILE.is_file()   # the light L4 path ran: use its outputs, no recompute
from eviground.data import tiles as tiling
from eviground.explain import cp5, faithfulness
def load_p6():   # the randomization images from the P6 tar (tar and members checked against its manifest)
    from eviground.eval import p6cache
    _local = P6_LOCAL
    shutil.copyfile(P6_TAR, _local)
    _cache = p6cache.read_cache(_local, P6_MAN, paths.local_data / 'p6_cache')
    return {a['uid']: a for a in p6cache.cached_arrays(RAND_CHOSEN, _cache, paths.local_data / 'p6_cache')}
def best_boxes():   # CP5's best tile of each randomization image (left, top, right, bottom)
    return [faithfulness.best_tile(P6_ARRAYS[u]['mask'], tiling.tile_boxes(*P6_ARRAYS[u]['mask'].shape)) for u in RAND_CHOSEN]
if READ_BACK:
    # an image chosen under the 22 Dec share rule that the L4 did not score: image and mask from the P2 tar, no prediction
    _load = lambda uids: {it.uid: {'image': it.image, 'mask': it.mask} for it in P2_ITEMS(uids)}  # noqa: E731
    L4_BACK = figrecompute.read_back(L4_FILE, MAN.inputs, {'p2': P2_CHOSEN, 'randomization': RAND_CHOSEN}, L4_READ, load=_load)
    P6_ARRAYS = load_p6()
    EX_ARRAYS, RAND_MAPS, HARDWARE = L4_BACK['arrays'], L4_BACK['maps'], L4_BACK['hardware']
    HW = RAND_HW = L4_BACK['randomization_hw']
    NO_PRED = L4_BACK['no_pred']
    print('L4 outputs read back, SHA-256 checked:', L4_FILE, L4_BACK['record']['sha256'])
    print('  hardware per mask:', HARDWARE, '| maps on', RAND_HW)
    print('  predicted masks shown:', not NO_PRED, '' if not NO_PRED else f"(pre-declared fallback; still differ: {L4_BACK['mismatch']})")
else:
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
    DEADLINE = T0 + L4_CAP_CU / RATE * 3600 if RERUN_ON_L4 else None   # from cell 2, at the measured L4 rate
    GUARD = figrecompute.cu_guard(DEADLINE, L4_CAP_CU, time.time)   # checked per image and per randomization step
    if DRY:   # a tiny random model and made-up images: the code path, not the numbers
        from eviground.models.eviground import build_model
        from eviground.eval.tiled import Item
        torch.manual_seed(SEED)
        MODEL = build_model(cfg.model).to(DEVICE).eval()
        _rng = np.random.default_rng(1)
        _GT = {r['uid']: int(r['gt_pixels']) for r in RESCORE}
        def _item(uid):   # 256 x 256 = the counts' pixels; the mask has the counts' edited pixels
            m = np.zeros(256 * 256, bool); m[:_GT[uid]] = True
            return Item(uid, _rng.integers(0, 255, (256, 256, 3), dtype=np.uint8), m.reshape(256, 256), None, {'base_type': 'real'})
        P2_ITEMS = lambda uids: [_item(u) for u in uids]  # noqa: E731   (made-up images for the recompute)
        _m6 = np.zeros((300, 280), bool); _m6[40:160, 60:200] = True
        P6_ARRAYS = {u: {'image': _rng.integers(0, 255, (300, 280, 3), dtype=np.uint8), 'mask': _m6} for u in RAND_CHOSEN}
    else:
        MODEL = runner.load_trained(cfg.model, BEST, DEVICE)
        P6_ARRAYS = load_p6()
    PREDICT = runner.joint_predictor(MODEL, None, DEVICE)   # the model alone, as the main run's P2

    # randomization: CP5's cascade on the best tile of each chosen image (same steps, order and seed)
    def rand_maps():
        _tiles = []
        for u, (le, tp, ri, bo) in zip(RAND_CHOSEN, best_boxes()):
            _tiles.append(cp5.to_tensor(P6_ARRAYS[u]['image'], DEVICE)[:, tp:bo, le:ri])
        out = figrecompute.randomization_maps(MODEL, torch.stack(_tiles), seed=SEED, amp=AMP, guard=GUARD)
        GUARD()
        return out

    state = json.loads(STATE.read_text()) if (RERUN_ON_L4 and STATE.is_file()) else None
    if RERUN_ON_L4:
        assert state and state['mismatch'], 'nothing to rerun: run cell 5 on the CPU first'
        todo = sorted(state['mismatch'])
    else:
        todo = [c['uid'] for c in P2_CHOSEN]
    recs, arrays, RAND_MAPS, STOPPED = [], {}, None, None
    try:
        for _r, _a in figrecompute.p2_each(PREDICT, P2_ITEMS(todo), DEVICE, AMP, GUARD):
            recs += _r
            arrays.update(_a)
        counts = {r['uid']: r for r in rescore.p2_rows(recs, 'model')}
        assert set(counts) == set(todo), f'images not scored: {sorted(set(todo) - set(counts))}'
        if DRY:   # the made-up images have no saved counts: use these, then check a changed count is caught
            SAVED = {u: {**SAVED.get(u, {}), **{k: counts[u][k] for k in figrecompute.COUNT_KEYS}} for u in counts}
            _u = todo[0]
            assert figrecompute.count_mismatches([{**counts[_u], 'tp': int(counts[_u]['tp']) + 1}], SAVED) == {
                _u: {'tp': (int(counts[_u]['tp']) + 1, int(counts[_u]['tp']))}}
        MISMATCH = figrecompute.count_mismatches(counts.values(), SAVED)
        if RERUN_ON_L4:   # the maps are computed in this session whatever the counts (Dhanush, 18 Dec 2026)
            RAND_MAPS = rand_maps()
    except BaseException as _e:
        STOPPED = f'{type(_e).__name__}: {_e}'
        raise
    finally:
        if RERUN_ON_L4:   # also when the cap stopped it: what was scored is kept, with its hashes
            L4_REC = figrecompute.write_l4_record(
                L4_FILE, L4_GATE, rescore.p2_rows(recs, 'model') if recs else [], arrays, RAND_MAPS, SAVED, todo,
                hw=HW, cpu_hardware=state['hardware'], cpu_files={'state': STATE, 'masks': MASKS}, out=L4_OUT,
                extra={'code_commit': info['git_commit'], 'cap_cu': L4_CAP_CU, 'balance_start': CU_BALANCE_START,
                       'rate_cu_per_hour': RATE, 'stopped': STOPPED})
            print('L4 record ->', L4_FILE, '| files:', {k: (v or {}).get('sha256') for k, v in L4_REC['files'].items()})
    for u in todo:
        print(f"  {u:40s} {HW:14s} " + ('counts equal' if u not in MISMATCH else f'DIFFERS {MISMATCH[u]}'))
    if RERUN_ON_L4:
        figrecompute.stop_on_mismatch(MISMATCH, HW, 'no tolerance; the pre-declared fallback applies: switch to a CPU runtime '
                                      'and run cells 1-7 (the examples figure is drawn without the prediction columns)')
        print('L4 rerun done: switch to a CPU runtime and run cells 1-7 (cell 5 reads these outputs back)')
    else:
        kept = {f'{u}::{k}': arrays[u][k] for u in counts if u not in MISMATCH for k in ('image', 'mask', 'pred')}
        np.savez_compressed(MASKS, **kept)
        STATE.write_text(json.dumps({'mismatch': sorted(MISMATCH), 'hardware': {u: HW for u in counts if u not in MISMATCH},
                                     'details': {u: {k: list(v) for k, v in d.items()} for u, d in MISMATCH.items()}}, indent=1))
        figrecompute.stop_on_mismatch(MISMATCH, HW, 'set RERUN_ON_L4 = True and CU_BALANCE_START on an L4 runtime and run cells 1-5 '
                                      '(light L4 path; only these images are rerun; the P2 selection is read back, never redone)')
        EX_ARRAYS, HARDWARE, NO_PRED = {u: arrays[u] for u in todo}, dict.fromkeys(todo, HW), False
        RAND_MAPS, RAND_HW = rand_maps(), HW
    print('randomization maps:', {k: [tuple(x.shape) for x in v] for k, v in RAND_MAPS.items()}, 'on', HW)
if not RERUN_ON_L4:
    # the grid's ground-truth column: the same tiles the maps are of (no dataset image: 22 Dec 2026)
    GRID_MASKS = [P6_ARRAYS[u]['mask'][tp:bo, le:ri] for u, (le, tp, ri, bo) in zip(RAND_CHOSEN, best_boxes())]
    # the shown P2 pixels are the counts' images: same shape, and the mask's edited share equals gt_pixels / pixels
    EX_RECORDS = figrecompute.example_records(P2_CHOSEN, EX_ARRAYS)
    for r in EX_RECORDS:
        print(f"  shown {r['uid']:40s} {tuple(r['image_shape'])} edited {r['edited_share']:.2%} image SHA-256 {r['image_sha256'][:16]}")

if DRY:   # the light L4 path's checks on the dry world (no GPU here: the same functions, a made-up L4 label)
    _names = [n for n in figrecompute.L4_INPUTS if n in MAN.inputs]   # the dry world has no checkpoint or tars
    _g = figrecompute.light_gate(MANIFEST, MAN.inputs, _names)
    _m = json.loads(MANIFEST.read_text()); _m['inputs']['rescore_p2_s42']['sha256'] = '0' * 64
    _bad = OUT / 'dry_tampered_manifest.json'; _bad.write_text(json.dumps(_m))
    try:
        figrecompute.light_gate(_bad, MAN.inputs, _names)
        raise RuntimeError('a tampered input was not caught by the light gate')
    except figinputs.Stop as e:
        print('dry run, light gate: tampered input caught:', e)
    try:
        figrecompute.stop_on_mismatch({todo[0]: {'tp': (1, 2)}}, 'NVIDIA L4 bf16 (dry)', 'dry run')
        raise RuntimeError('an L4 count mismatch was not caught')
    except AssertionError as e:
        print('dry run, L4 count mismatch caught:', str(e)[:60])
    _rows = list(counts.values())
    _out = {'p2_masks': OUT / 'dry_l4_masks.npz', 'randomization_maps': OUT / 'dry_l4_maps.npz'}
    _kw = {'hw': 'NVIDIA L4 bf16 (dry)', 'cpu_hardware': {}, 'cpu_files': {'state': STATE, 'masks': MASKS}, 'out': _out,
           'extra': {'stopped': None}}
    _f = OUT / 'dry_l4_recompute.json'
    figrecompute.write_l4_record(_f, _g, _rows, arrays, RAND_MAPS, SAVED, todo, **_kw)
    _back = figrecompute.read_back(_f, MAN.inputs, {'p2': P2_CHOSEN, 'randomization': RAND_CHOSEN}, {**_out, 'cpu_masks': MASKS}, _names)
    assert not _back['no_pred'] and set(_back['arrays']) == set(todo)
    _off = {**SAVED, todo[0]: {**SAVED[todo[0]], 'tp': int(SAVED[todo[0]]['tp']) + 1}}
    figrecompute.write_l4_record(_f, _g, _rows, arrays, RAND_MAPS, _off, todo, **_kw)
    DRY_FALLBACK = figrecompute.read_back(_f, MAN.inputs, {'p2': P2_CHOSEN, 'randomization': RAND_CHOSEN}, {**_out, 'cpu_masks': MASKS}, _names)
    assert DRY_FALLBACK['no_pred'] and 'pred' not in DRY_FALLBACK['arrays'][todo[0]]
    with open(_out['p2_masks'], 'ab') as fh:
        fh.write(b'x')
    try:
        figrecompute.read_back(_f, MAN.inputs, {'p2': P2_CHOSEN, 'randomization': RAND_CHOSEN}, {**_out, 'cpu_masks': MASKS}, _names)
        raise RuntimeError('a changed L4 file was not caught on read-back')
    except figinputs.Stop as e:
        print('dry run, read-back hash mismatch caught:', str(e)[:70])
    print('dry run, light L4 path: gate, mismatch STOP, record, read-back (and its fallback) checked')"""

C04B = r"""# Cell 5b: claim flow and the evidence-record example (post-hoc inputs; Dhanush, 22 Dec 2026)
# The reports file and notebook 14's evidence bundles have no hash in the tag. They are used only if
# (1) the reports reproduce every tagged CP6 count, (2) the claim-flow split sums to the tagged HR-GT
# totals, (3) the record example's panels equal its bundle and report and the verifier, rerun, gives
# its ticks and crosses (reporting/claimflow.py). Any difference STOPs. Their SHA-256 go into the manifest.
from eviground.explain import evidence
from reporting import claimflow
if not RERUN_ON_L4:
    CP6_RESULTS = claimflow.read_reports(GROUNDED_JSONL.read_text())
    assert {r['uid'] for r in CP6_RESULTS} == set(PART_OF), 'STOP: the reports file does not cover the P6 images'
    RECORDS6 = {u: evidence.load_bundle(BUNDLES, u)['evidence'] for u in sorted(PART_OF)}
    _cp6r, _cp6a = (json.loads(FILES[k].read_text()) for k in ('cp6_reports', 'cp6_analysis'))
    REPRO = claimflow.reproduce(CP6_RESULTS, _cp6r, _cp6a, RECORDS6)   # check 1
    print('reports reproduce the tagged CP6 counts:', REPRO)
    if DRY:   # a tampered count must STOP
        _bad = [dict(r) for r in CP6_RESULTS]
        _bad[0]['dropped_claims'] += 1
        try:
            claimflow.reproduce(_bad, _cp6r, _cp6a, RECORDS6)
            raise RuntimeError('a tampered reports file was not caught')
        except claimflow.Stop as e:
            print('dry run, tampered reports caught:', str(e)[:80])
        MASK6 = CP6_WORLD['mask']
        STAT_BAD = []
        for _u, _img in CP6_WORLD['images'].items():   # the E4 check on the dry world
            STAT_BAD += claimflow.region_mismatches(_u, RECORDS6[_u], evidence.load_bundle(BUNDLES, _u)['regions'], _img)
        _u = next(u for u in CP6_WORLD['images'] if RECORDS6[u]['regions'])
        _tampered = {**RECORDS6[_u], 'regions': [{**RECORDS6[_u]['regions'][0], 'freq_anomaly': -1.0}]}
        assert claimflow.region_mismatches(_u, _tampered, evidence.load_bundle(BUNDLES, _u)['regions'],
                                           CP6_WORLD['images'][_u]), 'a wrong stored freq_anomaly was not caught'
        print('dry run, wrong stored region value caught')
    else:   # every P6 mask from the hash-checked P6 tar (as notebook 18c)
        from eviground.eval import p6cache
        _local = P6_LOCAL
        if not _local.is_file():
            shutil.copyfile(P6_TAR, _local)
        _cache = p6cache.read_cache(_local, P6_MAN, paths.local_data / 'p6_cache')
        MASK6, STAT_BAD = {}, []
        for _x in p6cache.cached_arrays(sorted(PART_OF), _cache, paths.local_data / 'p6_cache'):
            MASK6[_x['uid']] = _x['mask']
            if RECORDS6[_x['uid']].get('regions'):   # E4 check: image-derived region values recomputed
                STAT_BAD += claimflow.region_mismatches(
                    _x['uid'], RECORDS6[_x['uid']], evidence.load_bundle(BUNDLES, _x['uid'])['regions'], _x['image'])
            del _x
    # E4 check (Dhanush, 22 Dec 2026): bbox, area_pct, freq_anomaly and noise_anomaly of every region of every
    # P6 record, recomputed from its image and region mask; any difference STOPs, with its impact on the counts
    _with = [u for u in RECORDS6 if RECORDS6[u].get('regions')]
    STAT_CHECK = {'records_with_regions': len(_with), 'regions_checked': sum(len(RECORDS6[u]['regions']) for u in _with),
                  'values_differing': len(STAT_BAD), 'records_affected': len({m['uid'] for m in STAT_BAD}),
                  'regions_affected': len({(m['uid'], m['id']) for m in STAT_BAD}), 'first_differences': STAT_BAD[:50]}
    if STAT_BAD:
        STAT_CHECK['impact'] = claimflow.stats_impact(CP6_RESULTS, RECORDS6, claimflow.corrected_records(RECORDS6, STAT_BAD))
    (OUT / 'region_stats_check.json').write_text(json.dumps(STAT_CHECK, indent=1, default=str))
    print('region values recomputed:', {k: v for k, v in STAT_CHECK.items() if k != 'first_differences'})
    assert not STAT_BAD, f"STOP: {len(STAT_BAD)} stored region values differ from their image (runs/figures/region_stats_check.json)"
    SPLIT = claimflow.claim_split(CP6_RESULTS, LABELS, MASK6, RECORDS6, set(FLAGGED), _cp6a['hr_gt']['P6'])   # check 2
    print('claim flow (unflagged images):', SPLIT['first'], SPLIT['final'], SPLIT['groups'])
    REC_POOL = claimflow.record_pool(CP6_RESULTS, set(FLAGGED))
    REC_UID = figselect.record_example(REC_POOL, seed=SEED)
    REC_ELIGIBLE = claimflow.eligible_before_narrowing(CP6_RESULTS, set(FLAGGED))
    REC_BUNDLE = evidence.load_bundle(BUNDLES, REC_UID)
    REC_RESULT = next(r for r in CP6_RESULTS if r['uid'] == REC_UID)
    _jt = '\n'.join(mf.json_panel_text(REC_BUNDLE['evidence']))
    REC_MARKS = claimflow.record_checks(REC_RESULT, REC_BUNDLE['evidence'], _jt, '')   # check 3 (verifier rerun)
    claimflow.record_checks(REC_RESULT, REC_BUNDLE['evidence'], _jt,
                            '\n'.join(t for t, _ in mf.report_panel_lines(REC_RESULT, REC_MARKS)))   # check 3 (panels)
    print(f'record example (seed {SEED}, {len(REC_POOL)} of {REC_ELIGIBLE} eligible cite an E region):', REC_UID)
    MAN.post_hoc_file('p6_grounded_reports', GROUNDED_JSONL, claimflow.POST_HOC)
    _stems = {evidence._stem(u) for u in PART_OF}
    MAN.post_hoc_files('evidence_bundles', BUNDLES, [p for p in sorted(BUNDLES.iterdir()) if p.name.split('.')[0] in _stems],
                       claimflow.POST_HOC)
    print('post-hoc inputs:', {k: MAN.inputs[k]['sha256'][:16] for k in ('p6_grounded_reports', 'evidence_bundles')})"""

C05 = r"""# Cell 6: draw the figures (PDF + PNG preview) and write every caption number to figures.csv
assert not RERUN_ON_L4, 'the L4 session stops after cell 5: switch to a CPU runtime and run cells 1-7'
if DRY:   # the fake world's Phase C tables are PENDING: the dry run draws from made-up rows with the same names
    _o, _b = figfake.p5_rows(); _a2, _a5, _a4 = figfake.ablation_rows()
    FIG_TABLES = {'p5_robustness': _o, 'p5_baselines': _b, 'ablation2': _a2, 'ablation2_rest': _a2, 'ablation5': _a5, 'ablation4': _a4,
                  'p3b_postfreeze': figfake.p3b_rows(), 'faithfulness': figfake.faith_rows(), 'cp4_dev': figfake.cp4_dev_rows()}
else:
    FIG_TABLES = ALL   # the rebuilt tables that rendered the tagged RESULTS.md
rows = FIG_TABLES.__getitem__
SHA = {n: v['sha256'] for n, v in MAN.inputs.items()}
SRC = {n: v['path'] for n, v in MAN.inputs.items()}
src = lambda n: (SRC[n], SHA[n])  # noqa: E731
GATE = json.loads(FILES['cp4_gate'].read_text())
DET_BLOCK = json.loads(FILES['block_det_p1'].read_text())
CAPS, DRAWN, FAILED = [], {}, {}
STAGE = Path(tempfile.mkdtemp(prefix='figures_'))   # local disk: nothing reaches Drive unless every figure draws
def draw(name, make, *args, **kw):   # every figure is tried; any STOP is reported together at the end
    try:
        fig, caps = make(*args, **kw)
    except Exception as e:   # noqa: BLE001  (reported with the others below; nothing final is written)
        FAILED[name] = f'{type(e).__name__}: {e}'
        print(f'{name:28s} STOP: {FAILED[name]}')
        return
    import matplotlib.pyplot as plt
    problems = figlint.lint(fig, mf.FIGURE_PANELS[name])   # wording, sizes at print width, labels, overlaps, colours, letters
    if problems:
        FAILED[name] = 'figure lint: ' + '; '.join(problems)
        print(f'{name:28s} STOP: {FAILED[name]}')
        plt.close(fig)
        return
    DRAWN[name] = str(style.save(fig, STAGE / f'{name}.pdf', STAGE / 'previews'))   # staged; moved only if all pass
    CAPS.extend(caps)
    plt.close(fig)
    print(f'{name:28s} {len(caps):4d} caption numbers -> {DRAWN[name]}')

# per generator: the P1 test split, three detection seeds (22 Dec 2026), mean and SD over the seeds
P1_DET = {s: read(f'p1_detection_s{s}') for s in mf.SEEDS}
P1_SRC = (' + '.join(SRC[f'p1_detection_s{s}'] for s in mf.SEEDS), '+'.join(SHA[f'p1_detection_s{s}'] for s in mf.SEEDS))
draw('detection_per_generator', mf.fig_per_generator, P1_DET, *P1_SRC)
draw('robustness', mf.fig_robustness, rows('p5_robustness'), rows('p5_baselines'))
draw('ablation', mf.fig_ablation, rows('ablation2_rest'), rows('ablation5'), rows('ablation4'))   # P2 on the other 80%
draw('hallucination', mf.fig_hallucination, rows('ablation5'), ABL5_ROWS, *src('ablation5_per_image'), PART_OF)
_det = read('p1_detection_s42'); _uni = read('p1_unified_s42')
_pairs = lambda rs, head: [(r['label'], r['label_pred']) for r in rs if r['head'] == head and r['version'] == 'raw']  # noqa: E731
_uni_pairs = _pairs(_uni, 'unified_s42') + [('edited', r['label_pred']) for r in RESCORE_REST]   # P2: the other 80%
_p3b_src = next(((r['source'], r['sha256']) for r in rows('p3b_postfreeze') if r['row'] == 'confusion'), ('-', '-'))
draw('confusion', mf.fig_confusion, _pairs(_det, 'detection'), _uni_pairs, rows('p3b_postfreeze'),
     {'det': src('p1_detection_s42'), 'uni': src('p1_unified_s42'), 'p3b': _p3b_src})
def _localization():   # the probe lookup is inside draw, so a missing row is reported with the others
    p = mf.Rows(rows('cp4_dev'), 'cp4_dev').row('P2 unified patch probe', 'iou_edited')
    return mf.fig_localization(RESCORE_REST, None, p['value'], (p['source'], p['sha256']), src('rescore_p2_s42'))   # the other 80%
draw('localization', _localization)
MODELS = {'detection': [pcs.p1_rows(P1_DET[s], 'detection', 'raw') for s in mf.SEEDS],
          'unified': [pcs.p1_rows(_uni, 'unified_s42', 'raw')]}   # seeds 123 / 2026: their CSVs have no tagged hash
draw('ranking', mf.fig_ranking, MODELS, DET_BLOCK, src('block_det_p1'),
     csv_src=(P1_SRC[0] + ' + ' + SRC['p1_unified_s42'], P1_SRC[1] + '+' + SHA['p1_unified_s42']))
_tok = json.loads(FILES['cp5_token'].read_text())
def _joined(*names):   # the inputs a caption number is computed from (post-hoc ones included)
    return ' + '.join(SRC[n] for n in names), '+'.join(SHA[n] for n in names)
draw('record_example', mf.fig_record_example, REC_UID, REC_BUNDLE['evidence'], REC_BUNDLE['regions'], REC_RESULT,
     REC_MARKS, _joined('p6_grounded_reports', 'evidence_bundles', *(() if DRY else ('p6_tar',))),
     (len(REC_POOL), REC_ELIGIBLE), truth=MASK6[REC_UID])
# qualitative examples (28 Dec 2026): one P6 image per row by a seeded rule fixed before drawing; masks and reports only
QUAL_POOLS = figselect.qualitative_pools(CP6_RESULTS, LABELS, RECORDS6, MASK6, set(FLAGGED) | {REC_UID})
QUAL = figselect.qualitative_examples(QUAL_POOLS, seed=SEED)
print('qualitative examples:', QUAL, {k: len(v) for k, v in QUAL_POOLS.items()})
assert DRY or all(QUAL.values()), f'STOP: an empty qualitative pool: { {k: len(v) for k, v in QUAL_POOLS.items()} }'
_qb = {u: evidence.load_bundle(BUNDLES, u)['regions'] for u in QUAL.values() if u}
draw('qualitative_examples', mf.fig_qualitative, QUAL, QUAL_POOLS, {r['uid']: r for r in CP6_RESULTS}, RECORDS6, _qb,
     MASK6, LABELS, _joined('p6_grounded_reports', 'evidence_bundles', *(() if DRY else ('p6_tar',))))
_flow_in = ('p6_grounded_reports', 'evidence_bundles', *(() if DRY else ('p6_tar',)), 'cp6_analysis')   # dry: fake masks
CAPS.extend(mf.claim_flow_rows(REPRO, SPLIT, _joined(*_flow_in)))
draw('faithfulness', mf.fig_faithfulness, rows('faithfulness'), _tok, src('cp5_token'), RAND_MAPS,
     figrecompute.step_names(), RAND_HW, masks=GRID_MASKS, uids=RAND_CHOSEN)
EX = {c['uid']: EX_ARRAYS[c['uid']] for c in P2_CHOSEN}
ATTRIB = ('Images: DiffSeg30k held-out test split (dataset card: Apache-2.0; paper: the authors\' contributions CC BY 4.0, '
          'third-party content under its own licence). Real-base photos: COCO 2014 / Flickr, credited per image.')
NOT_DRAWN = {}
if NO_PRED:   # pre-declared fallback: image + ground truth alone is not published (Dhanush, 22 Dec 2026)
    NOT_DRAWN['localization_examples'] = 'pre-declared fallback: recomputed masks differ from the saved counts'
    for _old in (OUT / 'localization_examples.pdf', PREVIEWS / 'localization_examples.png'):
        _old.unlink(missing_ok=True)   # an earlier run's image-only figure must not be used
    print(f"{'localization_examples':28s} not drawn: {NOT_DRAWN['localization_examples']}")
else:
    draw('localization_examples', mf.fig_examples, P2_CHOSEN, EX, HARDWARE, ATTRIB, src('rescore_p2_s42'),
         per_image=SEL['attribution'])
assert not FAILED, f'STOP: {len(FAILED)} figure(s) not drawn, nothing written: {FAILED}'
for name in DRAWN:   # every figure drew: move PDFs, SVGs and previews from the stage to Drive
    shutil.move(str(STAGE / f'{name}.pdf'), OUT / f'{name}.pdf')
    shutil.move(str(STAGE / f'{name}.svg'), OUT / f'{name}.svg')
    DRAWN[name] = str(shutil.move(str(STAGE / 'previews' / f'{name}.png'), PREVIEWS / f'{name}.png'))
FIG_CSV = tables.write_csv(CAPS, TABLES / 'figures.csv')
MAN.write(MANIFEST, chosen={'p2': P2_CHOSEN, 'randomization': RAND_CHOSEN, 'qualitative': QUAL}, code_commit=info['git_commit'],
          licence_check=LICENCE_CHECK, hardware={'p2_masks': HARDWARE, 'randomization': RAND_HW}, figures=DRAWN,
          examples=EX_RECORDS, selection={'file': SELECTION.name, 'sha256': figinputs.sha256_file(SELECTION)},
          l4_recompute=L4_BACK['record'] if READ_BACK else None, prediction_column=not NO_PRED, not_drawn=NOT_DRAWN,
          figures_csv={'path': str(FIG_CSV), 'sha256': figinputs.sha256_file(FIG_CSV), 'rows': len(CAPS)},
          tables_allowlist=TABLE_ALLOWLIST)
print(f'{len(DRAWN)} figures, {len(CAPS)} caption numbers ->', FIG_CSV)"""

C05B = r"""# Cell 6b: results/ for the reviewers (PR B, 25 Dec 2026; presentation only): the reviewer tables from
# notebook 20's table CSVs and the data figures above, with a manifest (SHA-256, colormaps, colour-vision check).
# Written to Drive runs/results; Claude compiles the LaTeX and commits results/ after checking it.
RESULTS = paths.runs / 'results'
assert TABLES == paths.runs / 'report' / 'tables' and OUT == paths.runs / 'figures'   # the folders it reads
_mk = subprocess.run([sys.executable, os.path.join(REPO, 'tools', 'make_results.py'), '--no-tex'],
                     capture_output=True, text=True, env={**os.environ, 'EVIGROUND_DRIVE_ROOT': str(paths.root)})
print(_mk.stdout[-3000:], _mk.stderr[-3000:])
assert _mk.returncode == 0, 'STOP: make_results failed (see above)'
assert (RESULTS / 'MANIFEST.md').is_file() and not any(RESULTS.glob('figures/localization_examples*'))
assert not any(RESULTS.glob('figures/record_example*'))   # figures with dataset pixels are never copied"""

C06 = r"""# Cell 7: the compute record
COMPUTE = session.finish(OUT, T0, gpu='L4' if RERUN_ON_L4 else 'cpu', name='compute_figures.json',
                         extra={'git_commit': info['git_commit'], 'hardware': HW})
if DRY:
    assert len(DRAWN) == 11 and all(Path(p).is_file() for p in DRAWN.values())
    assert {r['metric'] for r in CAPS if r['row'] == 'claim_flow'} >= {'first_checkable', 'final_wrong', 'dropped'}
    assert all((OUT / f'{n}.pdf').read_bytes()[:4] == b'%PDF' for n in DRAWN)
    assert all((OUT / f'{n}.svg').is_file() for n in DRAWN)   # SVG beside every PDF (PR B)
    assert {r['table'] for r in CAPS} == {'figures'} and FIG_CSV.is_file()
    _m = json.loads(MANIFEST.read_text())
    assert _m['tables_allowlist'] == []   # the dry run's "tag" is its own render: nothing allowlisted
    assert _m['inputs']['p6_grounded_reports']['recorded_in'] == claimflow.POST_HOC and 'evidence_bundles' in _m['inputs']
    assert _m['tag'] == figinputs.TAG and 'ablation5_per_image' in _m['inputs'] and len(_m['chosen']['p2']) == 6
    assert any(c['tertile'] == 'failure' for c in _m['chosen']['p2'])
    _lc = _m['licence_check']
    assert _lc['match_counts']['ambiguous'] > 0 and any(v['oembed'] == 'not_found' for v in _lc['visits'])
    assert any(v['licence'] and 'NoDerivs' in v['licence'] and v['oembed'] == 'not queried' for v in _lc['visits'])
    assert all('NoDerivs' not in s['licence'] for s in _lc['shown'].values())
    assert {r['metric'] for r in CAPS if r['metric'].startswith('attribution_')}, 'no per-image attribution in the captions'
    assert not COCO_DIR.exists() and list(PREVIEWS.glob('match_*.png'))
    assert not NO_PRED and _m['prediction_column'] and DRY_FALLBACK['no_pred']
    assert [r['uid'] for r in _m['examples']] == [c['uid'] for c in P2_CHOSEN]
    assert json.loads(SELECTION.read_text())['share_rule'] == list(figselect.SHARE_RANGE)
    assert len(GRID_MASKS) == 2 and all(m.ndim == 2 for m in GRID_MASKS)
RELEASED = session.release(DRY)"""

CELLS = [
    md("c00", C00),
    code("c01", C01),
    code("c02", C02),
    code("c03", C03),
    code("c03b", C03B),
    code("c04", C04),
    code("c04b", C04B),
    code("c05", C05),
    code("c05b", C05B),
    code("c06", C06),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS))
