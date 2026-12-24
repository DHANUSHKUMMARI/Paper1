"""Generator for ``notebooks/33_p7_claims_edit_scoring.ipynb``: the pre-registered P7 metrics on the
Claims-Edit rebuild (ANALYSIS_PLAN amendment of 23 Dec 2026, "If it passes"), part 1 on an L4: image
accuracy, pixel F1 / IoU on the edited copies, the seam-band IoU and CC, with the evidence bundles the
grounded reports (HR-GT, part 2) will read. The scoring is notebook 17's ``cp8`` block unchanged
(``eviground.eval.cp8``, ``eviground.explain.cc``) on the frozen seed-42 unified model. Change notebook
33 only here, then run ``python tools/notebooks/make_nb33.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# cell 1 (clone / install) is notebook 24b's
from make_nb24b import C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/33_p7_claims_edit_scoring.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 33 · P7 on the Claims-Edit rebuild, part 1: scoring on an L4 (ACC, pixel F1, seam band, CC)

**Pre-registered** (ANALYSIS_PLAN amendment of 23 Dec 2026, "If it passes"): the P7 metrics (ACC, pixel F1, HR-GT, CC) on the **frozen seed-42 unified model**, with **no tuning on the set**. The 30-pair eye check was read first (Dhanush, 24 Dec 2026: passed). **Label in every report:** "post hoc rebuild (23 Dec 2026) after the first build failed its pre-registered drop rule (24/150)"; Kolors is also P2's held-out editor, so the set is not independent of P2.

**This notebook (part 1):** notebook 17's `cp8` block unchanged, on the L4 in bf16 as Phase C:
- each of the 296 images (150 real photos, 146 edited copies): verdict and probabilities, pixel counts of the decoder map against the saved mask and against its 8 px seam band, and the evidence bundle;
- CC (the Phase C rule) on every predicted `E` region.

**Part 2** (a later notebook, T4) writes the grounded reports from these bundles and scores HR-GT.

**Checked before scoring:**
- the checkpoint against the SHA-256 notebook 29 chains to tag `v1.0-results`;
- the tar against its manifest and against notebook 19b's result (`21ab9a85…`), and the list SHA-256.

**Cap:** the rebuild's cap by balance, counted from `REBUILD_BALANCE_START` (52.73): 3.5 CU, raised to **4.5 CU** for the P7 metrics (Dhanush, 24 Dec 2026, recorded before any P7 run). Generation used 2.70, so 1.80 CU is left for parts 1 and 2. This part is estimated at 0.55–0.85 CU (setup 6–9 min, scoring 6–9 min on the L4). A guard stops before the cap, counted from the runtime's start.

**Results** (send to Claude): `Paper 1/runs/cp8_v2/p7_scoring_seed42.json`, `p7_records_seed42.csv`, `p7_cc_regions_seed42.csv`, `compute_p7_scoring.json`, and the balance."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first; REBUILD_BALANCE_START is the rebuild's, 52.73)
import collections, csv, datetime, json, logging, shutil, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
import numpy as np, torch
from eviground.config import load_config
from eviground.data import claims_edit_v2 as v2, pack, testcache
from eviground.env import get_paths, session_info
from eviground.eval import cp8, phasec, runner
from eviground.explain import cc, evidence
from eviground.utils import session

SEED = 42
STEP = 'P7 on the Claims-Edit rebuild, part 1 (scoring; pre-registered 23 Dec 2026)'
LABEL = 'post hoc rebuild (23 Dec 2026) after the first build failed its pre-registered drop rule (24/150)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
REBUILD_BALANCE_START = 52.73  # the rebuild's start balance (notebook 19b); its cap covers generation and scoring
CAP_CU = 4.5                   # the C4 rebuild, by balance: 3.5 (23 Dec 2026), raised for P7 (Dhanush, 24 Dec 2026)
RESERVE_CU = 0.05
RATE = session.CU_RATES['L4']
EST_CU = 0.7                   # estimate by rate (header: 0.55-0.85); not a measurement
TAR_NAME = 'claims_edit_v2'
EXPERIMENT = 'eviground_ctx'
INDEX = 'index.parquet'


def runtime_start():
    # when this runtime started (Colab bills from then): now minus the VM's uptime, as notebooks 19b, 31, 32
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


T0 = time.time() if DRY else runtime_start()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_p7_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START, EST_CU = 52.0, 0.0
paths.ensure()
CONFIG = 'debug' if DRY else 'base'
HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')
OVERRIDES = [f'model.semantic.cache_dir={HF_CACHE}', f'compute.cu_per_hour={RATE}']
cfg = load_config(CONFIG, OVERRIDES)
if not DRY:
    assert torch.cuda.is_available(), 'needs a GPU runtime (L4)'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# bf16 on the L4, as Phase C
AMP = lambda: runner.autocast(DEVICE)  # noqa: E731
CK = paths.runs / 'checkpoints'
CP1_MANIFEST = CK / 'cp1' / 'manifest_cp1.csv.gz'
RUN = paths.runs / f'{EXPERIMENT}_unified_seed{SEED}'
BEST = RUN / 'best.pt'
CACHE = paths.runs / 'cache' / 'tests'
OUT = paths.runs / 'cp8_v2'
BUNDLES = paths.runs / 'explain' / f'cp8_v2_unified_ctx_seed{SEED}'
GEN_RESULT = OUT / f'claims_edit_v2_generate_seed{SEED}.json'   # notebook 19b: the drop rule and the tar hash
LIST_FILE = OUT / 'claims_edit_v2_list.json'
FIG_MANIFEST = paths.runs / 'figures' / 'figures_manifest.json'  # notebook 29: the checkpoint hash chained to the tag
RESULT = OUT / f'p7_scoring_seed{SEED}.json'
COMPUTE_NAME = 'compute_p7_scoring.json'
LOCAL = paths.local_data / 'p7'
for d in (OUT, LOCAL):
    d.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| device', DEVICE, '| model', BEST)"""

C03 = r"""# Cell 3: in the dry run, notebook 27's fake world (CP1, shards, a tiny unified model) and a small Claims-Edit tar
# with notebook 19b's and notebook 29's records; then the cap, the pre-flight
if DRY:
    from PIL import Image
    from eviground.data.cp1 import CP1Config, run_cp1
    from eviground.data.download import ensure_data
    from eviground.data.fake_cp1 import cp1_overrides, make_cp1_world
    from eviground.train.trainer import Trainer
    sources = make_cp1_world(paths.datasets, paths.root.parent / 'fake_remote', coco_images=40)
    ensure_data('cp1', paths=paths, sources=sources, stage_local=True, overrides=cp1_overrides(40))
    run_cp1(paths, CP1Config(workers=2, crops_per_class=60, blockiness_per_group=20, base_unclear_max=0.2,
                             diffseg_card_splits={'train': 18, 'validation': 12}),
            out_dir=CK / 'cp1', cache_dir=paths.cache / 'cp1', progress=None)
    pack.pack(CP1_MANIFEST, paths.shards, free_bytes=10**12, margin=0, shard_bytes=200_000, sample_per_source=5,
              progress=None)
    Trainer(load_config(CONFIG, OVERRIDES + ['train.epochs=1', 'data.context_crop_share=0.3333']), paths.shards, RUN,
            seed=SEED, profile='unified', resume=None, log=None).fit()
    rng = np.random.default_rng(0)
    src = LOCAL / 'fake_pairs'
    src.mkdir(parents=True, exist_ok=True)
    rows, plans = [], []
    for k in range(3):
        uid = f'coco/train2017/{k:012d}.jpg'
        photo = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
        mask = np.zeros((96, 128), np.uint8)
        mask[20:60, 30:90] = 255
        edited = photo.copy()
        edited[mask > 0] = 255 - edited[mask > 0]
        p, e, m = src / f'{k}.png', src / f'{k}_edited.png', src / f'{k}_mask.png'
        Image.fromarray(photo).save(p); Image.fromarray(edited).save(e); Image.fromarray(mask).save(m)
        rows.append({'uid': uid, 'path': str(p), 'source': 'coco_train2017', 'label': 'real', 'category': 'car', 'pair': uid})
        if k < 2:   # one pair dropped, as in the real set: its real photo stays
            rows.append({'uid': f'claims_edit/{k:012d}_edited.png', 'path': str(e), 'mask_path': str(m),
                         'source': 'claims_edit_v2', 'label': 'edited', 'category': 'car', 'damage': 'dents', 'pair': uid})
    _b = LOCAL / 'build'
    _man = testcache.publish(testcache.build(rows, TAR_NAME, _b), _b, CACHE, seed=SEED)
    _frozen = v2.freeze_list({c: [] for c in v2.ce.CATEGORIES}, {'dry': True})   # a list with a real SHA-256
    LIST_FILE.write_text(json.dumps(_frozen))
    GEN_RESULT.write_text(json.dumps({'list_sha256': _frozen['sha256'], 'full': {'drop_rule': {'pass': True},
                                      'tar': {'images': _man['images'], 'masks': _man['masks'], 'tar_sha256': _man['tar_sha256']}}}))
    FIG_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    FIG_MANIFEST.write_text(json.dumps({'inputs': {'unified_s42_checkpoint': {'sha256': testcache.sha256_file(BEST)}}}))
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'P7 scoring runs on an L4 in bf16, as Phase C; the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
CAP = phasec.session_cap(CAP_CU, REBUILD_BALANCE_START, CU_BALANCE_START)   # refuses when nothing is left
assert EST_CU <= CAP, f'the estimate {EST_CU} CU is above what is left of the cap ({CAP} CU): stop and ask'
print(f'cap {CAP_CU} CU from {REBUILD_BALANCE_START}; this session at most {CAP} CU (estimate {EST_CU})')


def check_cap():
    # the cap enforced during the run: stop before CAP minus the reserve, by rate from the runtime's start
    used = (time.time() - T0) / 3600 * RATE
    if not DRY and used >= CAP - RESERVE_CU:
        raise RuntimeError(f'cap: {used:.3f} CU used of {CAP} CU: stop (nothing is reported; tell Claude)')
    return used


PREFLIGHT = session.preflight(
    {'notebook': '33 P7 scoring (Claims-Edit rebuild)', 'model': BEST, 'tar': TAR_NAME, 'result file': RESULT,
     'cap this session (CU)': CAP},
    paths={'unified checkpoint (seed 42)': BEST, 'notebook 19b result': GEN_RESULT, 'frozen list': LIST_FILE,
           'notebook 29 manifest': FIG_MANIFEST},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)"""

C04 = r"""# Cell 4: the input gate (nothing is scored unless every check passes)
GEN = json.loads(GEN_RESULT.read_text())
FROZEN = json.loads(LIST_FILE.read_text())
assert GEN['full'] and GEN['full']['drop_rule']['pass'], 'notebook 19b did not pass its drop rule: P7 is not run'
assert v2.list_intact(FROZEN), 'the frozen list on Drive was changed (its SHA-256 does not match its contents): stop'
assert GEN['list_sha256'] == FROZEN['sha256'], 'the frozen list differs from the one notebook 19b generated from: stop'
CKPT_SHA = testcache.sha256_file(BEST)
WANT = json.loads(FIG_MANIFEST.read_text())['inputs']['unified_s42_checkpoint']['sha256']
assert CKPT_SHA == WANT, f'checkpoint {CKPT_SHA[:12]} is not the one chained to the tag ({WANT[:12]}): stop'
assert testcache.is_ready(CACHE, TAR_NAME), f'{TAR_NAME}: no verified tar on Drive'
TAR_MAN = json.loads(testcache.paths(CACHE, TAR_NAME)[1].read_text())
assert TAR_MAN['tar_sha256'] == GEN['full']['tar']['tar_sha256'], 'the tar is not the one notebook 19b wrote: stop'
check_cap()
ROWS = testcache.stage(CACHE, TAR_NAME, LOCAL / 'tar')   # every member checked against the manifest
COUNT = collections.Counter(r['label'] for r in ROWS)
assert len(ROWS) == GEN['full']['tar']['images'], (len(ROWS), GEN['full']['tar'])
assert COUNT['edited'] == GEN['full']['tar']['masks'], COUNT
INPUTS = {'checkpoint_sha256': CKPT_SHA, 'tar_sha256': TAR_MAN['tar_sha256'], 'list_sha256': FROZEN['sha256'],
          'images': len(ROWS), 'by_label': dict(COUNT),
          'checkpoint_recorded_in': 'runs/figures/figures_manifest.json (notebook 29), chained to v1.0-results'}
print('inputs verified:', {k: (v[:16] if isinstance(v, str) and len(v) == 64 else v) for k, v in INPUTS.items()})"""

C05 = r"""# Cell 5: score the 296 images (notebook 17's cp8 block unchanged): verdict, pixel counts, seam band, bundle; CC on E regions
model = runner.load_trained(cfg.model, BEST, DEVICE)
print('model loaded | edit threshold', model.edit_threshold)
RECS, REGIONS = [], []
t = time.time()
for item in phasec.prefetch(phasec.item_tasks(ROWS, keep=phasec.KEEP + ('pair', 'category', 'damage'))):
    check_cap()
    RECS.append(cp8.score_item(model, item, DEVICE, AMP, BUNDLES))
    b = evidence.load_bundle(BUNDLES, item.uid)
    e_ids = [k for k in b['regions'] if k.startswith('E')]
    if e_ids:
        tokens = cc.image_tokens(model, item.image, AMP, DEVICE)
        for rid in e_ids:
            assert b['regions'][rid].shape == item.image.shape[:2], (
                f"{item.uid} {rid}: region mask {b['regions'][rid].shape} vs image {item.image.shape[:2]}")
            r = cc.region_cc(model, tokens, b['regions'][rid], seed=cc.seed_for(item.uid, rid, SEED), amp=AMP)
            REGIONS.append({'uid': item.uid, 'region': rid, 'label': item.meta.get('label'), **r})
SECONDS = round(time.time() - t, 1)
SUMMARY = cp8.cp8_summary(RECS, REGIONS)
CC_EDITED = cc.cc_summary([r for r in REGIONS if r['label'] == 'edited'])
print(f'{len(RECS)} images in {SECONDS} s | E regions with CC: {len(REGIONS)}')
print({k: SUMMARY[k] for k in ('images', 'acc', 'acc_real', 'acc_edited', 'band_iou_mean')})
print('confusion:', SUMMARY['confusion'])"""

C06 = r"""# Cell 6: the result file, the per-image CSVs, the compute record (balance), release
def write_rows(name, records):
    rows = phasec.strip_hist(records)
    if not rows:
        return None
    keys = sorted({k for r in rows for k in r})
    path = OUT / f'{name}_seed{SEED}.csv'
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in rows)
    return {'file': path.name, 'sha256': testcache.sha256_file(path)}


RECORDS_CSV = write_rows('p7_records', RECS)
CC_CSV = write_rows('p7_cc_regions', REGIONS)
RESULT.write_text(json.dumps({
    'step': STEP, 'label': LABEL, 'dry_run': DRY, 'seed': SEED, 'model': 'unified final configuration, seed 42',
    'hardware': {'gpu': GPU or 'cpu', 'dtype': 'bf16 autocast (runner.autocast), as Phase C'},
    'inputs': INPUTS, 'p7': SUMMARY, 'cc_edited_only': CC_EDITED, 'stats': {'images': len(RECS), 'seconds': SECONDS},
    'bundles': str(BUNDLES), 'records_csv': RECORDS_CSV, 'cc_csv': CC_CSV, 'session': info,
    'note': 'part 1 of P7; HR-GT comes from the grounded reports (part 2)',
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}, indent=1, default=str))
print('saved', RESULT)
COMPUTE = session.finish(OUT, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'cap_cu': CAP_CU,
                                'rebuild_balance_start': REBUILD_BALANCE_START})
if DRY:
    assert SUMMARY['images'] == 5 and SUMMARY['pixel'] is not None, SUMMARY
    assert {r['label'] for r in RECS} == {'real', 'edited'} and sum(r['label'] == 'edited' for r in RECS) == 2
    assert RECORDS_CSV and len([q for q in BUNDLES.glob('*.json') if not q.name.endswith('.regions.json')]) == 5
    _bad = dict(GEN, full={**GEN['full'], 'tar': {**GEN['full']['tar'], 'tar_sha256': '0' * 64}})
    assert TAR_MAN['tar_sha256'] != _bad['full']['tar']['tar_sha256']   # a changed tar would fail cell 4's check
    assert not v2.list_intact({**FROZEN, 'plans': [{'uid': 'changed'}]})   # an edited list fails, its stored hash unchanged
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
    sys.exit(main(TARGET, CELLS, metadata=META))
