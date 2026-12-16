"""Generator for ``notebooks/27_ablation4_alpha.ipynb``: ablation 4, Grad-CAM++ vs the attention-pooling map
alpha (inference only, one L4 session; ANALYSIS_PLAN, 16 Dec 2026 pre-registration and its clarification).

New on 16 Dec 2026. Cell 1 (clone and install) is notebook 24b's; the dry world and the P6 cache are notebook
15's. Change notebook 27 only here, then run ``python tools/notebooks/make_nb27.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01  # noqa: E402  (the same clone / install cell)
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/27_ablation4_alpha.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 27 · Ablation 4: Grad-CAM++ vs the attention-pooling map α (inference only, L4)

**L4. Run it only after Dhanush's go-ahead.** It is the first notebook of the GPU session of 16 Dec 2026: **this notebook** → notebook 28 (NPR / AIDE under P5, peak memory) → notebook 26 (ablation 2).

**Pre-registered** (ANALYSIS_PLAN, 16 Dec 2026, and its clarification of the same day, both filed before this notebook ran):
- **Model:** the unified final configuration, seed 42 (the CP5 model). **Map:** `explain.gradcam.alpha_map` (α on the token grid), brought to image size and normalised exactly as Grad-CAM++ is in notebooks 14 / 15 (`explain/ablation4.py`).
- **Sets, metrics and thresholds:** CP5's, unchanged:
  1. **Token deletion** on the 300 `P6_deletion` images (notebook 15's test). **Rerun on the L4** for the oracle, random, decoder, Grad-CAM++ and α orders. The decoder and Grad-CAM++ maps are notebook 14's saved L4 maps (not recomputed). Same images, deletion steps, random-order seed and AUC as notebook 15. Reason: notebook 15 ran on a T4, and 17b's T4 / L4 parity check failed.
     - **Stop rule:** the L4 oracle AUC must be below the L4 random AUC (notebook 15's validity test); otherwise the notebook **stops**.
     - These L4 values are used only for ablation 4's paired CIs (α − Grad-CAM++, α − decoder; computed by the report, descriptive, no Holm). CP5's notebook 15 numbers and its verdict stay the record. The L4 − T4 difference per order is recorded for a one-line note.
  2. **EPG** on the 200 edited validation images of CP5 (ratio to the mean mask area, one-sided paired Wilcoxon; pass at ≥ 1.5× and p < 0.01), with pixel deletion on the best tile as CP5 ran it.
  3. **Randomization** on CP5's 30 validation tiles (last-step SSIM < 0.5; Spearman beside it).
- **Comparison:** descriptive. CP5's FAIL and the decoder as primary map do not change, whatever α shows.

**Validation images** are read from the shards on Drive by offset (`ShardReader`, about 0.25 s per read): 400 reads, instead of staging 15.75 GB.

**Caps (Dhanush, 16 Dec 2026), by rate inside the notebook and by balance after it:**
- This notebook: **1.0 CU**. Estimate about 0.6 CU by rate (setup and the P6 cache copy about 0.15; token deletion about 0.25; EPG with pixel deletion about 0.15; randomization under 0.05). These are estimates, not measurements: no earlier L4 run did this mix.
- The GPU session (notebooks 27, 28, 26): **17.3 CU**, counted from the balance typed in `GPU_SESSION_BALANCE_START` (for this first notebook, the same as `CU_BALANCE_START`).

**Inside each part** a deadline is checked before each image. The part stops cleanly before the cap, each finished image stays in its per-image log on Drive (`runs/ablation4/`), and running all cells again resumes from it. A part that stopped is reported as incomplete.

**Results** (send to Claude): `Paper 1/runs/ablation4/ablation4_seed42.json`, `ablation4_token_l4_seed42.csv`, `ablation4_epg_val_seed42.csv`, and `compute_ablation4.json`. Also send the balance Colab shows after the run."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START and GPU_SESSION_BALANCE_START first)
import csv, datetime, hashlib, json, logging, shutil, subprocess, tempfile, time, zipfile
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
import numpy as np, torch
from eviground.config import load_config
from eviground.data import brgen, chameleon, pack
from eviground.data import tiles as tiling
from eviground.data.cp1 import _read_csv_gz
from eviground.env import get_paths, session_info
from eviground.eval import p6data, phasec, runner, subsets, testsets
from eviground.explain import ablation4, cp5, evidence, faithfulness
from eviground.utils import session

SEED = 42
STEP = 'Ablation 4: Grad-CAM++ vs the attention-pooling map alpha (pre-registered 16 Dec 2026)'
CU_BALANCE_START = None            # REQUIRED: the balance Colab shows now
GPU_SESSION_BALANCE_START = None   # REQUIRED: the balance at the start of the GPU session (here: the same)
GPU_SESSION_CAP = 17.3             # Dhanush, 16 Dec 2026: notebooks 27 + 28 + 26
NOTEBOOK_CAP = 1.0                 # Dhanush, 16 Dec 2026 (ANALYSIS_PLAN)
RESERVE_CU = 0.05                  # kept for the records: a part stops before its deadline minus this
RATE = 2.74                        # CU per hour on an L4, measured (planning rate)
EST_CU = 0.6                       # estimate by rate (header cell); not a measurement
EXPERIMENT = 'eviground_ctx'
N_VAL_EDITED, N_VAL_RAND = 200, 30   # CP5's sets (notebooks 14 / 15)
STEPS = faithfulness.STEPS
N_RANDOM = cp5.N_RANDOM
INDEX = 'index.parquet'
T0 = time.time()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_abl4_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    N_VAL_EDITED, N_VAL_RAND, STEPS, EST_CU = 3, 2, 4, 0.0
    CU_BALANCE_START = GPU_SESSION_BALANCE_START = 60.0
paths.ensure()
CONFIG = 'debug' if DRY else 'base'
HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')
OVERRIDES = [f'model.semantic.cache_dir={HF_CACHE}', f'compute.cu_per_hour={RATE}']
cfg = load_config(CONFIG, OVERRIDES)
if not DRY:
    assert torch.cuda.is_available(), 'needs a GPU runtime (L4)'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# bf16 on the L4, as notebooks 14 / 15
AMP = lambda: runner.autocast(DEVICE)  # noqa: E731
CK = paths.runs / 'checkpoints'
CP1_MANIFEST = CK / 'cp1' / 'manifest_cp1.csv.gz'
SUBSETS_FILE = CK / 'eval_subsets.json'
RUN = paths.runs / f'{EXPERIMENT}_unified_seed{SEED}'
BEST = RUN / 'best.pt'
CP5_DIR = paths.runs / 'cp5'
NB14_RESULT = CP5_DIR / f'cp5_evidence_faithfulness_seed{SEED}.json'
NB15_RESULT = CP5_DIR / f'cp5_token_deletion_seed{SEED}.json'
NB15_CSV = CP5_DIR / f'p6_token_deletion_seed{SEED}.csv'
BUNDLES = paths.runs / 'explain' / f'p6_unified_ctx_seed{SEED}'
BRGEN_ARCHIVE = paths.datasets / '04_BR-Gen' / brgen.LAST_VOLUME
CHAM_ZIP = paths.datasets / '05_Chameleon' / chameleon.ZIP_NAME
CACHE_TAR = paths.runs / 'cache' / 'p6_images.tar'
CACHE_MAN = paths.runs / 'cache' / 'p6_images_manifest.json'
OUT = paths.runs / 'ablation4'
RESULT = OUT / f'ablation4_seed{SEED}.json'
COMPUTE_NAME = 'compute_ablation4.json'
TOKEN_LOG = OUT / f'ablation4_token_l4_seed{SEED}.jsonl'
EPG_LOG = OUT / f'ablation4_epg_val_seed{SEED}.jsonl'
OUT.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| device', DEVICE, '| model', BEST)"""

C03 = r"""# Cell 3: in the dry run, notebook 15's fake world (CP1, shards, a tiny unified model, a small P6); then the caps,
# the pre-flight and the subset checks
SHARDS = paths.shards
if DRY:
    from eviground.data.cp1 import CP1Config, run_cp1
    from eviground.data.download import ensure_data
    from eviground.data.fake_cp1 import cp1_overrides, make_cp1_world
    from eviground.train.trainer import Trainer
    sources = make_cp1_world(paths.datasets, paths.root.parent / 'fake_remote', coco_images=40)
    ensure_data('cp1', paths=paths, sources=sources, stage_local=True, overrides=cp1_overrides(40))
    run_cp1(paths, CP1Config(workers=2, crops_per_class=60, blockiness_per_group=20, base_unclear_max=0.2,
                             diffseg_card_splits={'train': 18, 'validation': 12}),
            out_dir=CK / 'cp1', cache_dir=paths.cache / 'cp1', progress=None)
    pack.pack(CP1_MANIFEST, SHARDS, free_bytes=10**12, margin=0, shard_bytes=200_000, sample_per_source=5,
              progress=None)
    Trainer(load_config(CONFIG, OVERRIDES + ['train.epochs=1', 'data.context_crop_share=0.3333']), SHARDS, RUN,
            seed=SEED, profile='unified', resume=None, log=None).fit()
    import hashlib
    rows = _read_csv_gz(CP1_MANIFEST)
    pick = lambda f, n: sorted((r for r in rows if f(r)), key=lambda r: r['uid'])[:n]  # noqa: E731
    parts = {'diffseg_heldout': pick(lambda r: r['role'] == 'test_P2', 2),
             'sidset_tampered': pick(lambda r: r['role'] == 'test_P3b' and r['label'] == 'edited' and r['mask_path'], 2),
             'generated': pick(lambda r: r['role'] == 'test_P1' and r['label'] == 'generated', 1),
             'real': pick(lambda r: r['role'] == 'test_P1' and r['label'] == 'real', 1)}
    rgb = np.full((300, 280, 3), 90, np.uint8); m = np.zeros((300, 280), np.uint8); m[40:160, 60:200] = 255
    BRGEN_ARCHIVE.parent.mkdir(parents=True, exist_ok=True); CHAM_ZIP.parent.mkdir(parents=True, exist_ok=True)
    br_files = {}
    with zipfile.ZipFile(BRGEN_ARCHIVE, 'w') as zf:
        for i in range(2):
            f, mk = f'BR-Gen/Forged/LaMa/Stuff/COCO/{i}_stuff.png', f'BR-Gen/Mask/Stuff/COCO/{i}_stuff.png'
            fb, mb = p6data.png_bytes(rgb + i), p6data.png_bytes(m)
            zf.writestr(f, fb); zf.writestr(mk, mb)
            br_files[f] = {'sha256': hashlib.sha256(fb).hexdigest(), 'mask': mk, 'mask_sha256': hashlib.sha256(mb).hexdigest()}
    cham = 'Chameleon/test/0_real/r0.png'
    with zipfile.ZipFile(CHAM_ZIP, 'w') as zf:
        zf.writestr(cham, p6data.png_bytes(rgb))
    part_of = {r['uid']: k for k, rs in parts.items() for r in rs}
    part_of.update(dict.fromkeys(br_files, 'brgen')); part_of[cham] = 'real'
    chosen = [{'uid': u} for u in part_of]
    edited_uids = [u for u, k in part_of.items() if k in p6data.EDITED_PARTS]
    subsets.save({'P6': subsets._record('P6', chosen, SEED, 'dry', part_of=part_of),
                  'P6_mllm': subsets._record('P6_mllm', chosen, SEED, 'dry'),
                  'P6_deletion': subsets._record('P6_deletion', [{'uid': u} for u in edited_uids[:3]], SEED, 'dry'),
                  'P6_brgen_files': {'files': br_files}}, SUBSETS_FILE)
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'ablation 4 runs on an L4 (the clarification); the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
    assert isinstance(GPU_SESSION_BALANCE_START, (int, float)), 'type the GPU session start balance (cell 2)'
SESSION_LEFT = phasec.session_cap(GPU_SESSION_CAP, GPU_SESSION_BALANCE_START, CU_BALANCE_START)   # refuses at 0
CAP = min(NOTEBOOK_CAP, SESSION_LEFT)
assert CAP <= CU_BALANCE_START, 'the cap is above the balance'
DEADLINE = T0 + (CAP - RESERVE_CU) / RATE * 3600
print(f'caps: notebook {NOTEBOOK_CAP} | GPU session {GPU_SESSION_CAP} - spent ({GPU_SESSION_BALANCE_START} - '
      f'{CU_BALANCE_START}) = {SESSION_LEFT} | this notebook {CAP} CU | parts stop by '
      + datetime.datetime.fromtimestamp(DEADLINE, datetime.timezone.utc).strftime('%H:%M UTC'))
NEEDED = {'unified checkpoint (final configuration, seed 42)': BEST, 'shards index': SHARDS / INDEX,
          'eval_subsets.json': SUBSETS_FILE}
if not DRY:   # notebook 14's bundles and results, notebook 15's per-image file and results, the P6 cache
    NEEDED.update({'notebook 14 bundles': BUNDLES, 'notebook 14 result': NB14_RESULT, 'notebook 15 result': NB15_RESULT,
                   'notebook 15 per-image CSV': NB15_CSV, 'P6 cache tar': CACHE_TAR, 'P6 cache manifest': CACHE_MAN})
PREFLIGHT = session.preflight(
    {'notebook': '27 ablation 4 (alpha)', 'experiment': EXPERIMENT, 'model': BEST, 'result file': RESULT,
     'notebook cap (CU)': NOTEBOOK_CAP, 'GPU session cap (CU)': GPU_SESSION_CAP, 'cap this notebook (CU)': CAP,
     'GPU session start balance': GPU_SESSION_BALANCE_START, 'balance at start': CU_BALANCE_START},
    paths=NEEDED, expect={'experiment': 'eviground_ctx'}, est_cu=min(EST_CU, CAP), cu_left=CU_BALANCE_START)
STORED = json.loads(SUBSETS_FILE.read_text())
for k in ('P6', 'P6_deletion'):
    assert subsets.intact(STORED.get(k, {})), f'{SUBSETS_FILE}: {k} is missing or was changed: stop and ask Dhanush'
P6 = STORED['P6']
DELETION = sorted(STORED['P6_deletion']['uids'])
if not DRY:
    assert len(DELETION) == 300, len(DELETION)"""

C04 = r"""# Cell 4: the P6 images from notebook 15's Drive cache (checked against its SHA-256 manifest). The dry run builds
# the cache first, as notebook 15 did; the real run requires it.
t = time.time()
LOCAL_CACHE = paths.local_data / 'p6_cache'
LOCAL_TAR = paths.local_data / 'p6_images.tar'
if DRY and not (CACHE_TAR.is_file() and CACHE_MAN.is_file()):
    ROWS = p6data.manifest_rows(P6, _read_csv_gz(CP1_MANIFEST))
    gi = [r for r in ROWS.values() if r.get('source') == 'genimage']
    for r in testsets.stage_files(gi, paths.local_data / 'p6_genimage'):
        ROWS[r['uid']] = r
    CHAM_DIR = paths.local_data / 'p6_chameleon'
    with zipfile.ZipFile(CHAM_ZIP) as zf:
        for u in [u for u in P6['uids'] if u not in ROWS and P6['part_of'][u] == 'real']:
            zf.extract(u, CHAM_DIR)
    BR_FILES = STORED['P6_brgen_files']['files']
    BR_DIR = paths.local_data / 'p6_brgen'
    br_members = [u for u in P6['uids'] if P6['part_of'][u] == 'brgen']
    exe = brgen.seven_zip()
    assert exe, '7z is not available'
    brgen.extract(BRGEN_ARCHIVE, br_members + sorted({BR_FILES[u]['mask'] for u in br_members}), BR_DIR, exe)
    items = p6data.p6_items(P6['uids'], P6['part_of'], ROWS, brgen_dir=BR_DIR,
                            brgen_masks={u: BR_FILES[u]['mask'] for u in BR_FILES}, chameleon_dir=CHAM_DIR)
    local_man = paths.local_data / 'p6_images_manifest.json'
    p6data.write_cache(items, LOCAL_TAR, local_man)
    CACHE_TAR.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(LOCAL_TAR, CACHE_TAR); shutil.copyfile(local_man, CACHE_MAN)
shutil.copyfile(CACHE_TAR, LOCAL_TAR)
CACHE = p6data.read_cache(LOCAL_TAR, CACHE_MAN, LOCAL_CACHE)
assert set(CACHE['entries']) == set(P6['uids']), 'the P6 cache does not hold exactly the frozen P6 images'
CACHE_MIN = round((time.time() - t) / 60, 2)
print(f"P6 cache: {CACHE['images']} images, tar {CACHE['tar_sha256'][:12]} | {CACHE_MIN} min")"""

C05 = r"""# Cell 5: the model; in the dry run, the notebook 14 bundles and a notebook 15 per-image CSV (same code, CPU)
model = runner.load_trained(cfg.model, BEST, DEVICE)
print('model loaded:', BEST, '| edit threshold', model.edit_threshold)

def best_box(mask):
    h, w = mask.shape
    return faithfulness.best_tile(mask, tiling.tile_boxes(h, w))

if DRY:
    for item in p6data.cached_items(P6['uids'], CACHE, LOCAL_CACHE):
        out = cp5.explain_image(model, item.image, DEVICE, AMP)
        rec, rles = evidence.evidence_record(out['probs'], out['gate'], out['decoder'], out['gradcam_pred'], item.image)
        evidence.save_bundle(BUNDLES, item.uid, rec, rles, {'decoder': out['decoder'], 'gradcam': out['gradcam'],
                             'gradcam_pred': out['gradcam_pred']}, out['probs'], out['gate'])
    _t4 = []   # notebook 15's cell 6, on the CPU: the dry run's stand-in for the T4 values
    for item in p6data.cached_items(DELETION, CACHE, LOCAL_CACHE):
        maps = evidence.load_bundle(BUNDLES, item.uid)['maps']
        box = best_box(item.mask); le, tp, ri, bo = box
        scores = {'oracle': cp5.token_scores(item.mask[tp:bo, le:ri].astype(float)),
                  'decoder': cp5.token_scores(cp5.bundle_tile(maps['decoder'], box)),
                  'gradcam': cp5.token_scores(cp5.bundle_tile(maps['gradcam'], box))}
        tile = cp5.to_tensor(item.image, DEVICE)[:, tp:bo, le:ri]
        _t4.append({'uid': item.uid, **cp5.token_deletion(model, tile, scores, steps=STEPS, n_random=N_RANDOM,
                                                          seed=SEED, amp=AMP)})
    NB15_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(NB15_CSV, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['uid', 'token_oracle', 'token_decoder', 'token_gradcam', 'token_random'],
                           extrasaction='ignore')
        w.writeheader(); w.writerows(_t4)

def logged(path, header):
    '''Per-image log: the header line names the inputs; an existing log for other inputs is refused.'''
    done = []
    if path.is_file() and path.stat().st_size:
        lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        assert lines[0].get('header') == header, f'{path.name}: written for other inputs; move it away to start over'
        done = lines[1:]
    else:
        path.write_text(json.dumps({'header': header}) + '\n')
    return done

def append(path, rec):
    with open(path, 'a') as fh:
        fh.write(json.dumps(rec) + '\n'); fh.flush()

CODE = phasec.code_tree(REPO, ('src', 'configs', 'notebooks/27_ablation4_alpha.ipynb'))
def bundles_sha256(uids):
    '''One SHA-256 over notebook 14's saved bundle files (JSON, regions, maps) of these images, in uid order.'''
    h = hashlib.sha256()
    for u in sorted(uids):
        for ext in ('.json', '.regions.json', '.npz'):
            h.update(f'{u}{ext}:'.encode())
            h.update(phasec._sha256_file(BUNDLES / f'{evidence._stem(u)}{ext}').encode())
    return h.hexdigest()

# a replaced checkpoint or notebook 14 bundle at the same path changes the header, so an old log is refused
HEADER = {'code': CODE, 'model': str(BEST), 'model_sha256': phasec._sha256_file(BEST),
          'nb14_bundles_sha256': bundles_sha256(DELETION), 'seed': SEED, 'steps': STEPS,
          'random_orders': N_RANDOM, 'gpu': GPU or 'cpu', 'p6_cache_tar': CACHE['tar_sha256']}
STATUS = {}
print('per-image logs in', OUT)"""

C06 = r"""# Cell 6 (part 1): token deletion on the 300 P6_deletion images, rerun on the L4 for every order (the clarification).
# Decoder and Grad-CAM++: notebook 14's saved maps (not recomputed); alpha: this model, stored and read back as a
# bundle map. Same images, steps, random-order seed (42 per image) and AUC as notebook 15. Resumes.
TOKEN = logged(TOKEN_LOG, {**HEADER, 'part': 'token_deletion'})
done = {r['uid'] for r in TOKEN}
todo = [u for u in DELETION if u not in done]
print(f'token deletion: {len(done)} images done earlier, {len(todo)} to go')
t = time.time()
STATUS['token_deletion'] = 'complete'
for item in p6data.cached_items(todo, CACHE, LOCAL_CACHE):
    if time.time() > DEADLINE:
        STATUS['token_deletion'] = f'stopped before the cap: {len(TOKEN)} of {len(DELETION)} images'
        break
    maps = evidence.load_bundle(BUNDLES, item.uid)['maps']
    alpha_small = ablation4.bundle_like(ablation4.alpha_image(model, item.image, DEVICE, AMP))
    box = best_box(item.mask); le, tp, ri, bo = box
    orders = ablation4.token_orders(item.mask[tp:bo, le:ri],
                                    {'decoder': maps['decoder'], 'gradcam': maps['gradcam'], 'alpha': alpha_small}, box)
    tile = cp5.to_tensor(item.image, DEVICE)[:, tp:bo, le:ri]
    rec = cp5.token_deletion(model, tile, orders, steps=STEPS, n_random=N_RANDOM, seed=SEED, amp=AMP)
    rec = {'uid': item.uid, 'part': item.meta.get('part'), 'tile_edited_share': float(item.mask[tp:bo, le:ri].mean()),
           'mask_aspect_mismatch': p6data.is_aspect_mismatched(item.meta, item.image.shape[:2]), **rec}
    append(TOKEN_LOG, rec); TOKEN.append(rec)
TOKEN_MIN = round((time.time() - t) / 60, 2)
SANITY = TOKEN_VERDICT = VS_NB15 = None

def stop_run(sanity):
    '''The stop rule: save the stop record and the compute record, release the GPU runtime, then stop.'''
    reason = 'L4 oracle AUC not below random (the stop rule)'
    RESULT.write_text(json.dumps({'step': STEP, 'stopped': reason, 'sanity': sanity, 'session': info},
                                 indent=1, default=str))
    session.finish(OUT, T0, RATE, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                   extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'cap_cu_notebook': CAP,
                          'gpu_session_cap_cu': GPU_SESSION_CAP, 'stopped': reason,
                          'gpu_session_balance_start': GPU_SESSION_BALANCE_START})
    session.release(DRY)
    raise RuntimeError('STOP: the L4 oracle AUC is not below the L4 random AUC; nothing is reported. Ask Dhanush.')

if STATUS['token_deletion'] == 'complete':
    assert {r['uid'] for r in TOKEN} == set(DELETION), 'token deletion records are incomplete'
    SANITY = ablation4.sanity(TOKEN)
    print(f"L4 sanity: oracle {SANITY['mean_oracle_auc']:.3f} vs random {SANITY['mean_random_auc']:.3f} "
          f"(p {SANITY['wilcoxon_p']:.2g}) -> {'STOP' if SANITY['stop'] else 'ok'}")
    if DRY:   # 2-3 fake images cannot reach p < 0.01: the dry run sees the stop fire and goes on to test the rest
        assert SANITY['stop'] is True, SANITY
        _stopped = False
        try:
            stop_run(SANITY)   # on a dry run release keeps the runtime
        except RuntimeError as e:
            _stopped = str(e).startswith('STOP')
        assert _stopped, 'the stop rule must stop the run'
        assert json.loads(RESULT.read_text())['stopped'].startswith('L4 oracle')
        assert json.loads((OUT / COMPUTE_NAME).read_text())['stopped'].startswith('L4 oracle')
    elif SANITY['stop']:
        stop_run(SANITY)
    TOKEN_VERDICT = cp5.token_deletion_verdict(TOKEN, maps=ablation4.TOKEN_MAPS)
    with open(NB15_CSV, newline='') as fh:
        VS_NB15 = ablation4.versus_nb15(TOKEN, list(csv.DictReader(fh)))
    for name, m in TOKEN_VERDICT['maps'].items():
        print(f"  {name:8} AUC {m['mean_auc']:.3f} vs random {m['mean_random_auc']:.3f} (p {m['wilcoxon_p']:.2g})")
    print('L4 - T4 (notebook 15), mean per-image AUC difference:',
          {k: v['mean_diff'] for k, v in VS_NB15.items() if isinstance(v, dict)})
print('token deletion:', STATUS['token_deletion'], f'({TOKEN_MIN} min this session)')"""

C07 = r"""# Cell 7 (part 2): EPG (and pixel deletion on the best tile, as CP5) of alpha on CP5's 200 edited validation images,
# read from the Drive shards by offset (notebook 14's selection). Resumes.
from eviground.data.pack import read_index
val = [r for r in read_index(SHARDS / INDEX) if r['split'] == 'val']
by = [r for r in val if r['label'] == 'edited']
if DRY and not by:   # the fake world's validation split has no edited image (as in notebooks 14 / 15)
    by = [r for r in read_index(SHARDS / INDEX) if r['split'] == 'train' and r['label'] == 'edited']
V_EDITED = subsets.take(by, N_VAL_EDITED, SEED, 'cp5_val_v1/edited')   # the notebook 14 selection
EPG = logged(EPG_LOG, {**HEADER, 'part': 'epg_val', 'uids': [r['uid'] for r in V_EDITED]})
done = {r['uid'] for r in EPG}
t = time.time()
STATUS['epg_val'] = 'complete' if STATUS['token_deletion'] == 'complete' else 'not started: an earlier part stopped'
if STATUS['token_deletion'] == 'complete':
    for item in testsets.shard_items(SHARDS, [r for r in V_EDITED if r['uid'] not in done]):
        if item.mask is None or not item.mask.any():
            continue
        if time.time() > DEADLINE:
            STATUS['epg_val'] = f'stopped before the cap: {len(EPG)} images'
            break
        a = ablation4.alpha_image(model, item.image, DEVICE, AMP)
        rec = cp5.faithfulness_record(model, item.image, item.mask, {'alpha': a}, DEVICE, steps=STEPS, seed=SEED, amp=AMP)
        rec = {'uid': item.uid, 'source': item.meta.get('source'), **rec}
        append(EPG_LOG, rec); EPG.append(rec)
EPG_MIN = round((time.time() - t) / 60, 2)
print(f"EPG: {STATUS['epg_val']} | {len(EPG)} images ({EPG_MIN} min this session)")"""

C08 = r"""# Cell 8 (part 3): randomization on CP5's 30 validation tiles (the first edited images' best tiles, as notebook 15),
# then alpha's CP5 checks beside the notebook 14 / 15 values of Grad-CAM++ and the decoder (descriptive)
def best_tiles(items, n):
    out = []
    for item in items:
        if item.mask is None or not item.mask.any():
            continue
        le, tp, ri, bo = best_box(item.mask)
        out.append(cp5.to_tensor(item.image, DEVICE)[:, tp:bo, le:ri])
        if len(out) == n:
            break
    return torch.stack(out)

RAND = VERDICT = None
t = time.time()
STATUS['randomization'] = 'not started: an earlier part stopped'
if STATUS['epg_val'] == 'complete':
    if time.time() > DEADLINE:
        STATUS['randomization'] = 'stopped before the cap'
    else:
        RAND = ablation4.randomization(model, best_tiles(testsets.shard_items(SHARDS, V_EDITED), N_VAL_RAND),
                                       seed=SEED, amp=AMP)
        STATUS['randomization'] = 'complete'
        VERDICT = cp5.map_verdict(EPG, RAND, 'alpha')
RAND_MIN = round((time.time() - t) / 60, 2)
BESIDE = {}
if not DRY:   # the CP5 record: notebook 14 (EPG, pixel deletion, randomization) and notebook 15 (token deletion, T4)
    _n14 = json.loads(NB14_RESULT.read_text())['cp5_validation']['maps']
    _n15 = json.loads(NB15_RESULT.read_text())
    BESIDE = {'notebook_14_validation': _n14, 'notebook_15_token_deletion_t4': _n15['token_deletion']['all'],
              'notebook_15_randomization_validation': _n15['randomization']['validation']}
if VERDICT:
    e, r = VERDICT['epg'], VERDICT['randomization']
    print(f"alpha EPG {e['mean_epg']:.3f} vs area {e['mean_area_fraction']:.3f} (x{e['ratio']:.2f}, p {e['wilcoxon_p']:.2g}) "
          f"| SSIM last {r['ssim_last']:.3f} | Spearman last {RAND[-1]['spearman_mean']} | pass by CP5's rule {VERDICT['pass']}")
print('randomization:', STATUS['randomization'], f'({RAND_MIN} min)')"""

C09 = r"""# Cell 9: the result file, the per-image CSVs, the compute record (balance), then release the runtime
TOKEN_KEYS = ['uid', 'part', 'tile_edited_share', 'mask_aspect_mismatch', 'token_p_full', 'token_oracle',
              'token_decoder', 'token_gradcam', 'token_alpha', 'token_random', 'token_random_sd']
EPG_KEYS = ['uid', 'source', 'area_fraction', 'epg_alpha', 'tile_edited_share', 'deletion_alpha', 'insertion_alpha',
            'deletion_random', 'insertion_random']
def write_csv(name, keys, recs):
    with open(OUT / name, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(recs)
    return {'file': name, 'rows': len(recs), 'sha256': phasec._sha256_file(OUT / name)}
CSVS = {'token_deletion': write_csv(f'ablation4_token_l4_seed{SEED}.csv', TOKEN_KEYS, TOKEN),
        'epg_val': write_csv(f'ablation4_epg_val_seed{SEED}.csv', EPG_KEYS, EPG)}
RESULT_DATA = {
    'step': STEP, 'dry_run': DRY, 'branch': BRANCH, 'seed': SEED, 'experiment': EXPERIMENT, 'session': info,
    'hardware': {'gpu': GPU or 'cpu', 'dtype': 'bf16 autocast (runner.autocast), as notebooks 14 / 15'},
    'map': 'alpha: explain.gradcam.alpha_map per tile, stitched, normalised once by the image maximum (ablation4.py)',
    'status': STATUS, 'complete': all(v == 'complete' for v in STATUS.values()),
    'token_deletion_l4': {'verdict': TOKEN_VERDICT, 'sanity': SANITY, 'versus_notebook_15_t4': VS_NB15,
                          'images': len(TOKEN), 'use': 'ablation 4 paired CIs only; CP5 record unchanged'},
    'alpha_cp5_checks': VERDICT, 'randomization_steps': None if RAND is None else
        [{'step': s['step'], 'ssim_mean': s['ssim_mean'], 'spearman_mean': s['spearman_mean']} for s in RAND],
    'beside_cp5_record': BESIDE, 'csv': CSVS,
    'caps': {'notebook_cap_cu': NOTEBOOK_CAP, 'gpu_session_cap_cu': GPU_SESSION_CAP, 'cap_this_notebook_cu': CAP,
             'gpu_session_balance_start': GPU_SESSION_BALANCE_START, 'balance_start': CU_BALANCE_START},
    'minutes': {'p6_cache': CACHE_MIN, 'token_deletion': TOKEN_MIN, 'epg_val': EPG_MIN, 'randomization': RAND_MIN},
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
}
RESULT.write_text(json.dumps(RESULT_DATA, indent=1, default=str))
print('saved', RESULT.name, '| status', STATUS)
COMPUTE = session.finish(OUT, T0, RATE, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'cap_cu_notebook': CAP,
                                'gpu_session_cap_cu': GPU_SESSION_CAP,
                                'gpu_session_balance_start': GPU_SESSION_BALANCE_START})
if DRY:
    assert RESULT_DATA['complete'] is True, STATUS
    assert len(TOKEN) == len(DELETION) and CSVS['token_deletion']['rows'] == len(DELETION)
    assert set(TOKEN_VERDICT['maps']) == {'decoder', 'gradcam', 'alpha'}
    # the same code on the same hardware reproduces notebook 15's per-image values exactly (here: the CPU stand-in)
    assert VS_NB15['images'] == len(DELETION), VS_NB15
    assert all(VS_NB15[k]['max_abs_diff'] <= 0.0 for k in ('token_oracle', 'token_random', 'token_decoder',
                                                            'token_gradcam')), VS_NB15
    assert [s['step'] for s in RAND] == ['heads', 'fusion', 'trace', 'semantic_lora'] and len(RAND[0]['ssim']) == N_VAL_RAND
    assert VERDICT['epg']['images'] == len(EPG) > 0 and 'epg_alpha' in EPG[0]
    # a resumed part reuses its log; a log written for other inputs is refused
    assert len(logged(TOKEN_LOG, {**HEADER, 'part': 'token_deletion'})) == len(DELETION)
    for _change in ({'seed': 0}, {'model_sha256': '0' * 64}, {'nb14_bundles_sha256': '0' * 64}):
        _refused = False
        try:
            logged(TOKEN_LOG, {**HEADER, 'part': 'token_deletion', **_change})
        except AssertionError as e:
            _refused = 'written for other inputs' in str(e)
        assert _refused, f'a log for other inputs must be refused: {_change}'
    # the stop rule: an oracle that does not beat random stops
    assert ablation4.sanity([{**r, 'token_oracle': r['token_random'] + 0.1} for r in TOKEN])['stop'] is True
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
    code("c09", C09),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=META))
