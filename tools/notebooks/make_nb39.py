"""Generator for ``notebooks/39_precision_check.ipynb``: Stage 3P, float32 against bfloat16 on the final
models on an L4 (Dhanush, 30 Dec 2026; batch 1, cap 1.0 CU, run first). bfloat16 stays the main record.
The sample, what is reported and the stop rule are fixed in ``eviground.eval.precision`` before
the run. Change notebook 39 only here, then run ``python tools/notebooks/make_nb39.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01  # noqa: E402  (clone / install)
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/39_precision_check.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}

C00 = r"""# 39 · Precision check: float32 against bfloat16 on the final models (L4)

**Approved by Dhanush, 30 Dec 2026 (batch 1, run first): cap 1.0 CU by balance.** The notebook stops itself before the cap (by rate from the runtime's start). **bfloat16 stays the main record**; this run only measures how much the precision changes the results.

**Fixed before the run** (`eviground.eval.precision`):
- **Images:**
  - the frozen `T4_parity` sample (300 edited and 300 real validation images, notebook 17b), read from the shards on Drive, scored with the unified model;
  - a seeded P1 subset: per GenImage generator, the 32 real and 32 generated images of the frozen P1 test subset with the lowest SHA-256 of `"42:" + uid` (512 images), scored with the unified **and** the detection-protocol model.
- **Each image** is scored twice in this session, in bfloat16 (autocast, as Phase C) and in float32 (no autocast).
- **Reported:** verdict agreement; median and largest |ΔP(class)|; pooled edited IoU on the parity edited images; P1 mean accuracy (real against non-real, as Table 1); each for both precisions, with the differences.
- **Per-tile class scores** are saved for every image.
- **Stop rule:** if float32 and bfloat16 differ by more than **0.01** in P1 mean accuracy (either model) or in pooled edited IoU, the result says **STOP**. Then nothing else runs until Dhanush has seen it.

**Results** (send to Claude): `Paper 1/runs/checkpoints/precision_check_seed42.json`, `compute_precision_check.json`, and the balance Colab shows after the run."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
import datetime, json, logging, shutil, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
import numpy as np, torch
from eviground.config import load_config
from eviground.data import pack, testcache
from eviground.env import get_paths, session_info
from eviground.eval import parity, precision, runner, testsets
from eviground.utils import session

SEED = 42
STEP = 'Stage 3P: float32 against bfloat16 on the final models (post hoc check; bf16 stays the main record)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
CAP_CU = 1.0                   # Dhanush, 30 Dec 2026 (batch 1)
RESERVE_CU = 0.05
RATE = session.CU_RATES['L4']
EST_CU = 0.85                  # estimate by rate from the runtime's start (setup, P1 tar, 3 x 2 scoring passes)
# the checkpoints of the main run (block provenance, notebook 17 on the L4, 3 Dec 2026)
CKPT_SHA = {'unified': '48df4d47ee07d6c32826824037eda040cacd311b69beb2ff5702c8065a202498',
            'detection': 'adb170e31f5f0d33594099aba188c75132229bc268b887af4a29b13016f80fd1'}
P1_TAR_SHA = 'b9d659ed5f4e6db0d62386d3be3597eb22f648bcd325fe59290dd11a65e5af61'


def runtime_start():
    # when this runtime started (Colab bills from then): now minus the VM's uptime, as notebooks 31 and 33
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


T0 = time.time() if DRY else runtime_start()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_precision_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START, EST_CU = 34.0, 0.0
paths.ensure()
CONFIG = 'debug' if DRY else 'base'
HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')
OVERRIDES = [f'model.semantic.cache_dir={HF_CACHE}', f'compute.cu_per_hour={RATE}']
cfg = load_config(CONFIG, OVERRIDES)
if not DRY:
    assert torch.cuda.is_available(), 'needs a GPU runtime (L4)'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CK = paths.runs / 'checkpoints'
CP1_MANIFEST = CK / 'cp1' / 'manifest_cp1.csv.gz'
RUNS = {'unified': paths.runs / f'eviground_ctx_unified_seed{SEED}', 'detection': paths.runs / f'eviground_detection_seed{SEED}'}
BEST = {k: v / 'best.pt' for k, v in RUNS.items()}
SUBSETS_FILE = CK / 'eval_subsets.json'
CACHE = paths.runs / 'cache' / 'tests'
RESULT = CK / f'precision_check_seed{SEED}.json'
COMPUTE_NAME = 'compute_precision_check.json'
LOCAL = paths.local_data / 'precision'
LOCAL.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), '| device', DEVICE)"""

C03 = r"""# Cell 3: in the dry run, the fake world (CP1, shards, tiny unified and detection models, a small P1 tar
# and a T4_parity sample); then the cap and the pre-flight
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
    for prof in ('unified', 'detection'):
        Trainer(load_config(CONFIG, OVERRIDES + ['train.epochs=1']), paths.shards, RUNS[prof], seed=SEED,
                profile=prof, resume=None, log=None).fit()
    CKPT_SHA = {k: testcache.sha256_file(v) for k, v in BEST.items()}
    _val = [r for r in pack.read_index(paths.shards / 'index.parquet') if r['split'] == 'val']
    _par = parity.sample_parity([r['uid'] for r in _val if r['label'] == 'edited'],
                                [r['uid'] for r in _val if r['label'] == 'real'], n=3, seed=SEED)
    SUBSETS_FILE.write_text(json.dumps({'T4_parity': _par}, indent=1))
    rng = np.random.default_rng(0)
    _src = LOCAL / 'fake_p1'
    _src.mkdir(parents=True, exist_ok=True)
    _rows = []
    for g in ('adm', 'sd14'):
        for lab in ('real', 'generated'):
            for k in range(3):
                p = _src / f'{g}_{lab}_{k}.png'
                Image.fromarray((rng.random((80, 96, 3)) * 255).astype(np.uint8)).save(p)
                _rows.append({'uid': f'genimage/{g}/{lab}/{k}.png', 'path': str(p), 'label': lab, 'generator': g,
                              'source': 'genimage_val', 'role': 'test_P1'})
    _b = LOCAL / 'build'
    P1_TAR_SHA = testcache.publish(testcache.build(_rows, 'p1_subset', _b), _b, CACHE, seed=SEED)['tar_sha256']
    precision.P1_PER_CLASS = 2
GPU = info.get('gpu_name')
if not DRY:
    assert session.gpu_type(GPU) == 'L4', f'the precision check runs on an L4; the runtime has {GPU}'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
    assert not RESULT.exists(), f'{RESULT.name} exists: the check runs once (tell Claude)'
assert EST_CU <= CAP_CU, f'the estimate {EST_CU} CU is above the cap {CAP_CU} CU: stop and ask'


def check_cap():
    # the cap enforced during the run: stop before CAP_CU minus the reserve, by rate from the runtime's start
    used = (time.time() - T0) / 3600 * RATE
    if not DRY and used >= CAP_CU - RESERVE_CU:
        raise RuntimeError(f'cap: {used:.3f} CU used of {CAP_CU} CU: stop (nothing is reported; tell Claude)')
    return used


PREFLIGHT = session.preflight(
    {'notebook': '39 precision check (fp32 vs bf16)', 'result file': RESULT, 'cap (CU)': CAP_CU},
    paths={'unified checkpoint': BEST['unified'], 'detection checkpoint': BEST['detection'],
           'eval_subsets.json (T4_parity)': SUBSETS_FILE},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)"""

C04 = r"""# Cell 4: the input gate, then the images (parity sample from the shards on Drive; the P1 subset from its tar)
for k, p in BEST.items():
    got = testcache.sha256_file(p)
    assert got == CKPT_SHA[k], f'{k} checkpoint {got[:12]} is not the main run\'s ({CKPT_SHA[k][:12]}): stop'
STORED = json.loads(SUBSETS_FILE.read_text())
assert 'T4_parity' in STORED and parity.intact(STORED['T4_parity']), 'the frozen T4_parity sample is missing or changed: stop'
PAR = STORED['T4_parity']
assert testcache.is_ready(CACHE, 'p1_subset'), 'p1_subset: no verified tar on Drive'
_man = json.loads(testcache.paths(CACHE, 'p1_subset')[1].read_text())
assert _man['tar_sha256'] == P1_TAR_SHA, 'the P1 tar is not the main run\'s: stop'
INDEX = {r['uid']: r for r in pack.read_index(paths.shards / 'index.parquet')}
PAR_UIDS = PAR['edited']['uids'] + PAR['real']['uids']
missing = [u for u in PAR_UIDS if u not in INDEX]
assert not missing, f'{len(missing)} parity uids not in the shard index, e.g. {missing[:2]}'
t = time.time()
PAR_ITEMS = list(testsets.shard_items(paths.shards, [INDEX[u] for u in PAR_UIDS]))   # read once, scored twice
print(f'parity: {len(PAR_ITEMS)} images read in {time.time() - t:.0f} s')
check_cap()
P1_ROWS = testcache.stage(CACHE, 'p1_subset', LOCAL / 'tar')   # every member checked against the manifest
P1_UIDS = precision.p1_sample(P1_ROWS, per_class=precision.P1_PER_CLASS, seed=SEED)
_by = {r['uid']: r for r in P1_ROWS}
P1_ITEMS = [testsets.file_item(_by[u], version='raw') for u in P1_UIDS]
INPUTS = {'checkpoints': CKPT_SHA, 'p1_tar_sha256': P1_TAR_SHA, 'parity_sha256': PAR['sha256'],
          'parity_images': len(PAR_ITEMS), 'p1_images': len(P1_ITEMS), 'p1_list_sha256': precision.list_sha256(P1_UIDS)}
print('inputs verified:', {k: (v[:16] if isinstance(v, str) else v) for k, v in INPUTS.items() if k != 'checkpoints'})
check_cap()"""

C05 = r"""# Cell 5: score each set in bf16 and in fp32 (same session, same images); the parity sample and the unified
# P1 subset first, the detection model's P1 subset last
RECS, TIMES = {}, {}
JOBS = [('unified', 'parity', PAR_ITEMS), ('unified', 'p1', P1_ITEMS), ('detection', 'p1', P1_ITEMS)]
for model_key in ('unified', 'detection'):
    model = runner.load_trained(cfg.model, BEST[model_key], DEVICE)
    predict = runner.joint_predictor(model, None, DEVICE)
    for mk, set_name, items in JOBS:
        if mk != model_key:
            continue
        for prec in precision.PRECISIONS:
            check_cap()
            runner.set_amp_dtype(prec)
            t = time.time()
            RECS[(mk, set_name, prec)] = precision.score(predict, items, DEVICE)
            TIMES[f'{mk}/{set_name}/{prec}'] = round(time.time() - t, 1)
            print(f'{mk} {set_name} {prec}: {len(items)} images in {TIMES[f"{mk}/{set_name}/{prec}"]} s')
    runner.set_amp_dtype('bf16')
    del model, predict
    if torch.cuda.is_available():
        torch.cuda.empty_cache()"""

C06 = r"""# Cell 6: the comparisons, the stop rule, the result file (with per-tile scores), the compute record, release
CMP = {f'{mk}/{s}': precision.compare(RECS[(mk, s, 'bf16')], RECS[(mk, s, 'fp32')], mk, precision.METRICS[s])
       for mk, s, _ in JOBS}
VERDICT = precision.verdict(CMP)
RESULT.write_text(json.dumps({
    'step': STEP, 'dry_run': DRY, 'seed': SEED, 'hardware': {'gpu': GPU or 'cpu'},
    'main_record': 'bf16 (unchanged)', 'inputs': INPUTS, 'comparisons': CMP, 'verdict': VERDICT, 'seconds': TIMES,
    'records': {f'{mk}/{s}/{p}': r for (mk, s, p), r in RECS.items()},
    'session': info, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')},
    indent=1, default=str))
for name, c in CMP.items():
    print(name, '| verdict agreement', round(c['verdict_agreement'], 4),
          *(f"| {k} bf16 {c[k]['bf16']:.4f} fp32 {c[k]['fp32']:.4f}" for k in ('pooled_iou', 'p1_mean_acc') if k in c))
print('STOP: tell Claude before any other run' if VERDICT['stop'] else 'no difference above 0.01: batch 1 may go on')
COMPUTE = session.finish(CK, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'cap_cu': CAP_CU})
if DRY:
    _names = [f'{mk}/{s}' for mk, s, _ in JOBS]
    assert sorted(CMP) == sorted(_names), CMP
    assert all(r['tile_probs'] and r['boxes'] for rs in RECS.values() for r in rs)
    # the dry world's validation split has no edited image, so pooled IoU appears only on the real sample
    _par = CMP[_names[0]]
    assert ('pooled_iou' in _par) == any('counts' in r for r in RECS[('unified', 'parity', 'bf16')])
    _det = CMP[_names[-1]]
    assert 'p1_mean_acc' in _det, _det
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
