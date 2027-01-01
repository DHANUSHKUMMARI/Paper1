"""Generator for ``notebooks/45a_fp32_detection_gate.ipynb``: the CPU gate of the full-fp32 detection run
(ANALYSIS_PLAN, 31 Dec 2026; post hoc). It checks every input, the images and the two lists, runs the detection
model with its probe in fp32 on CPU on notebook 39's 8 guard images, writes the gate file and the first balance.
Notebooks 45 (L4) and 45b (CPU) follow. Cap 5.5 CU by balance for the three together (Dhanush, 31 Dec 2026).
Change notebook 45a only here, then run ``python tools/notebooks/make_nb45a.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01  # noqa: E402  (clone / install)
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/45a_fp32_detection_gate.ipynb"

C00 = r"""# 45a · Full-fp32 detection run: the CPU gate (before the GPU)

**Run on a CPU runtime** (0.08 CU/h): Runtime → Change runtime type → **CPU**. It refuses a GPU runtime.

**Approved by Dhanush on 31 Dec 2026** (ANALYSIS_PLAN, 31 Dec 2026, written before the run; post hoc). Cap **5.5 CU by balance** for notebooks 45a, 45 and 45b together, stopping with 0.4 to spare. This notebook's own cap is 0.1 CU by balance; estimate 0.04 (about 20 minutes).

**What it does:**
1. Checks the SHA-256 of every input against the values verified on 31 Dec 2026; it stops on any other file.
2. Checks that each NPR and AIDE CSV recomputes its block. Checks that the detection model, its probe, NPR and AIDE cover the same 20,000 raw and 20,000 harmonized P1 images with the same generator and label.
3. Reproduces notebook 39's 512-image list and the 2,000-image confirmation list from the bf16 record.
4. Runs the detection model with its probe in **fp32 on CPU** on notebook 39's 8 guard images and compares them with notebook 39's GPU fp32 record (informational: no TF32 on CPU).
5. Writes the gate file and the first balance of the run; notebook 45 refuses to start without a PASS gate.

**Before connecting:** type `CU_BALANCE_START` in cell 2 and set the CPU runtime type, then press Run all at once.

**Results** (send to Claude): `Paper 1/runs/checkpoints/fp32_detection_gate_seed42.json`, `compute_fp32_detection_gate.json`, then the balance."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
import csv, datetime, json, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np, torch
from eviground.baselines import clip_probe
from eviground.config import load_config
from eviground.data import testcache
from eviground.env import get_paths, session_info
from eviground.eval import cp4, fp32det, precision, runner, testsets
from eviground.utils import session
sys.path.insert(0, REPO)
from reporting import fp32_detection, phase_c_stats as pcs, registry

SEED = 42
STEP = 'Full-fp32 detection run: the CPU gate (post hoc; ANALYSIS_PLAN 31 Dec 2026)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
BALANCE_OVERRIDE = ''           # leave empty; only if the balance really is unchanged since the last session (display lag, units bought): write why
D_CAP = 5.5                    # notebooks 45a, 45 and 45b together, by balance (Dhanush, 31 Dec 2026)
SPARE_CU = 0.4                 # every notebook stops with 0.4 CU to spare
OWN_CAP = 0.1                  # this notebook, by balance
BALANCE_FACTOR = 1.48          # cautious balance CU per rate CU (notebook 39)
RATE = session.CU_RATES['cpu']
EST_CU = 0.04                  # by balance: about 20 min (the CLIP download and 8 images on CPU)
# every input as verified from the Drive copies (31 Dec 2026); any other file stops the notebook
EXPECTED = {
    'bf16_detection_csv': 'a186a6b8e8128ed7ca6feabffcfddb51c35ccb025c06e4d1dbb3f3a3c43933f8',
    'bf16_unified_csv': '85363a87ec48db6a2289f023d9acd1e657a5b600ab423ae4bc0e16f7d20458b0',
    'npr_raw_csv': 'e99f6b1fb0dc9275d73153c7d717cda504c005e5ece2ccf72c5722a834a1b822',
    'aide_raw_csv': '70a0c53531fd8714847419570142c94f9caec806b10f4a4d3c2748cffae3e70c',
    'npr_harmonized_csv': '3c67896a7874eea9de9d7d72b647e8d6a59ba51fe82ff86c4c9484c67c403af4',
    'aide_harmonized_csv': 'be3546ab356d3d97152c82ad03739e2438a2bbf3fe3db803eebd2f025b29217b',
    'npr_raw_block': '1589b583297eb67902a8fdce420cca3881540162523cab77fb1e45f29805cbd0',
    'aide_raw_block': 'd4ce08409cb4cfa3532f71f25a7ce256c3dbc0ec153b821ab140782ee6d2a684',
    'npr_harmonized_block': '9bd796968b107568591dd4241670f01bbd4ea431cdc4b61a96c7d344fcd1b0fb',
    'aide_harmonized_block': '43b7d830fce003fd9c907862ab6b7a46cc937d5d688f201664c6f11a359c11f5',
    'detection_checkpoint': 'adb170e31f5f0d33594099aba188c75132229bc268b887af4a29b13016f80fd1',
    'unified_checkpoint': '48df4d47ee07d6c32826824037eda040cacd311b69beb2ff5702c8065a202498',
    'probe': '54df62607cdf6679d9ce968d4dc15556acabd06c3f99f327a4c0f47ba08d1d89',
    'quality_table': '45e178a8c62620a7395bcd72f51fbf66dfecaf1c5131834e011ccb1bf1618a6e',
    'precision_check': '054aa2e05efb432e73c575cba2c1fb68f1285f87fdba4fb4152a8af5a3c05514',   # notebook 39
    'precision_cause': '353954a7379a177c86ad243d58e2fc75cd13a9598fd08e402cd8f459308bbc4a',   # notebook 43
}
P1_TAR_SHA = 'b9d659ed5f4e6db0d62386d3be3597eb22f648bcd325fe59290dd11a65e5af61'
P1_LIST_SHA = '881098bb04db866dc879478551f86c7bc57fcd643cad2bfb06d54c55b93d6dad'   # eval_subsets.json, key P1
LISTS = {'p512': fp32det.P512_SHA256, 'confirm': fp32det.CONFIRM_SHA256}
IMAGES = {'raw': 20_000, 'harmonized': 20_000}


def runtime_start():
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


def since_start():
    return f'[{(time.time() - T0) / 60:.1f} min since the runtime started]'


T0 = time.time() if DRY else runtime_start()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_fp32det_dry'   # notebooks 45 and 45b reuse this world
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START, EST_CU = 26.46, 0.0
paths.ensure()
CONFIG = 'debug' if DRY else 'base'
HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')
OVERRIDES = [f'model.semantic.cache_dir={HF_CACHE}', f'compute.cu_per_hour={RATE}']
cfg = load_config(CONFIG, OVERRIDES)
DEVICE = torch.device('cpu')
CK = paths.runs / 'checkpoints'
PHASE_C = paths.runs / 'phase_c'
CACHE = paths.runs / 'cache' / 'tests'
RUNS = {'detection': paths.runs / f'eviground_detection_seed{SEED}', 'unified': paths.runs / f'eviground_ctx_unified_seed{SEED}'}
BEST = {k: v / 'best.pt' for k, v in RUNS.items()}
PROBE_FILE = paths.runs / 'cp4' / 'probes' / 'probe_detection.pt'
QUALITY_FILE = CK / 'cp1_data_integrity.json'
SUBSETS = CK / 'eval_subsets.json'
PRECISION_FILE = CK / f'precision_check_seed{SEED}.json'
CAUSE_FILE = CK / f'precision_cause_seed{SEED}.json'
CSVS = {'bf16_detection_csv': PHASE_C / f'p1_detection_seed{SEED}.csv', 'bf16_unified_csv': PHASE_C / f'p1_unified_s{SEED}_seed{SEED}.csv',
        'npr_raw_csv': PHASE_C / 'r1_p1r_npr.csv', 'aide_raw_csv': PHASE_C / 'r1_p1r_aide.csv',
        'npr_harmonized_csv': PHASE_C / 't1b_p1h_npr.csv', 'aide_harmonized_csv': PHASE_C / 't1b_p1h_aide.csv'}
BLOCKS = {'npr_raw_block': PHASE_C / 'block_r1_npr_p1r.json', 'aide_raw_block': PHASE_C / 'block_r1_aide_p1r.json',
          'npr_harmonized_block': PHASE_C / 'block_t1b_npr_p1h.json', 'aide_harmonized_block': PHASE_C / 'block_t1b_aide_p1h.json'}
FILES = {**CSVS, **BLOCKS, 'detection_checkpoint': BEST['detection'], 'unified_checkpoint': BEST['unified'],
         'probe': PROBE_FILE, 'quality_table': QUALITY_FILE, 'precision_check': PRECISION_FILE, 'precision_cause': CAUSE_FILE}
GATE = CK / f'fp32_detection_gate_seed{SEED}.json'
LEDGER = CK / 'fp32_detection_sessions.json'
COMPUTE_NAME = 'compute_fp32_detection_gate.json'
LOCAL = paths.local_data / 'fp32det'
for _d in (LOCAL, CK, PHASE_C, CACHE):
    _d.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| gpu', info.get('gpu_name'), since_start())"""

# the dry world (CPU, tiny models): notebook 45 and 45b reuse it from the same folder
DRY_WORLD = r"""# Cell 3: in the dry run, a fake world (tiny detection and unified models, a fake probe, a small P1 tar, the bf16
# records scored here, fake NPR and AIDE scores with their blocks, notebook 39's and 43's records); then the cap
def write_rows(path, rows):   # notebook 17's CSV writer: sorted columns, dict values as JSON
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}), extrasaction='raise')
        w.writeheader()
        w.writerows({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in rows)

if DRY:
    from PIL import Image
    from eviground.data import harmonize, pack
    from eviground.data.cp1 import CP1Config, run_cp1
    from eviground.data.download import ensure_data
    from eviground.data.fake_cp1 import cp1_overrides, make_cp1_world
    from eviground.eval import phasec
    from eviground.train.trainer import Trainer
    sources = make_cp1_world(paths.datasets, paths.root.parent / 'fake_remote', coco_images=40)
    ensure_data('cp1', paths=paths, sources=sources, stage_local=True, overrides=cp1_overrides(40))
    run_cp1(paths, CP1Config(workers=2, crops_per_class=60, blockiness_per_group=20, base_unclear_max=0.2,
                             diffseg_card_splits={'train': 18, 'validation': 12}),
            out_dir=CK / 'cp1', cache_dir=paths.cache / 'cp1', progress=None)
    pack.pack(CK / 'cp1' / 'manifest_cp1.csv.gz', paths.shards, free_bytes=10**12, margin=0, shard_bytes=200_000,
              sample_per_source=5, progress=None)
    for prof in ('unified', 'detection'):
        Trainer(load_config(CONFIG, OVERRIDES + ['train.epochs=1']), paths.shards, RUNS[prof], seed=SEED,
                profile=prof, resume=None, log=None).fit()
    rng = np.random.default_rng(0)
    _m = runner.load_trained(cfg.model, BEST['detection'], DEVICE)
    with torch.no_grad():
        _d = _m(torch.zeros(1, 3, 256, 256), probe=True)['probe_cls'].shape[-1]
    PROBE_FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'head': clip_probe.ProbeHead(torch.randn(_d, 2) * 0.05, torch.zeros(2), [0, 1]).state()}, PROBE_FILE)
    QUALITY_FILE.write_text(json.dumps({'result': {'quality_distribution_genimage_real': {'table': {'pairs': [[90, '4:2:0', 5]]}}}}))
    _src = LOCAL / 'fake'
    _src.mkdir(parents=True, exist_ok=True)
    _rows = []
    for g in ('adm', 'sd14'):
        for lab in ('real', 'generated'):
            for k in range(6):
                p = _src / f'{g}_{lab}_{k}.png'
                Image.fromarray((rng.random((80 + 8 * k, 96, 3)) * 255).astype(np.uint8)).save(p)
                _rows.append({'uid': f'genimage/{g}/{lab}/{k}.png', 'path': str(p), 'label': lab, 'generator': g,
                              'source': 'genimage_val', 'role': 'test_P1'})
    _b = LOCAL / 'build'
    P1_TAR_SHA = testcache.publish(testcache.build(_rows, 'p1_subset', _b), _b, CACHE, seed=SEED)['tar_sha256']
    SUBSETS.write_text(json.dumps({'P1': {'uids': [r['uid'] for r in _rows], 'sha256': 'fake-p1-list'}}))
    P1_LIST_SHA = 'fake-p1-list'
    _dist = harmonize.QualityDistribution.from_dict(json.loads(QUALITY_FILE.read_text())['result']['quality_distribution_genimage_real']['table'])
    _probe = clip_probe.ProbeHead.from_state(torch.load(PROBE_FILE, weights_only=True)['head'])
    def _bf16_rows(mk, names, probe):
        model = runner.load_trained(cfg.model, BEST[mk], DEVICE)
        pred = runner.joint_predictor(model, probe, DEVICE)
        recs = []
        for version, rs in (('raw', _rows), ('harmonized', [r for r in _rows if r['label'] == 'generated'])):
            recs += runner.p1_pass(pred, [testsets.file_item(r, version=version, dist=_dist) for r in rs], DEVICE, names, version)[0]
        return recs + [{**r, 'version': 'harmonized'} for r in recs if r['version'] == 'raw' and r['label'] == 'real']
    runner.set_amp_dtype('bf16')
    write_rows(CSVS['bf16_detection_csv'], _bf16_rows('detection', fp32det.NAMES, _probe))
    write_rows(CSVS['bf16_unified_csv'], _bf16_rows('unified', {'model': 'unified_s42'}, None))
    for b in ('npr', 'aide'):   # fake baseline scores and their blocks (notebooks 24c and 24b's layout)
        for version, part in (('raw', 'r1_{}_p1r'), ('harmonized', 't1b_{}_p1h')):
            recs = [{'uid': r['uid'], 'head': b, 'version': version, 'generator': r['generator'], 'label': r['label'],
                     'p_real': float(rng.random())} for r in _rows]
            write_rows(CSVS[f'{b}_{version}_csv'], recs)
            BLOCKS[f'{b}_{version}_block'].write_text(json.dumps({
                'baseline': b, 'table': cp4.p1_table(recs), 'csv': CSVS[f'{b}_{version}_csv'].name,
                'csv_sha256': testcache.sha256_file(CSVS[f'{b}_{version}_csv'])}))
    precision.P1_PER_CLASS = 2   # the dry lists: ranks 1-2 (notebook 39's analogue) and 3-4 per cell
    fp32det.P512_PER_CLASS, fp32det.CONFIRM_PER_CLASS = 2, 4
    _p512 = precision.p1_sample(_rows, per_class=2, seed=SEED)
    _items = [testsets.file_item({r['uid']: r for r in _rows}[u], version='raw') for u in _p512]
    _prec, _cause = {}, {}
    for mk in ('unified', 'detection'):   # notebook 39's and 43's stored records, scored with the same code
        _mm = runner.load_trained(cfg.model, BEST[mk], DEVICE)
        _pr = runner.joint_predictor(_mm, None, DEVICE)
        for st, (amp, views) in precision.CAUSE_SETTINGS.items():
            runner.set_amp_dtype(amp); _mm.views.eval_precision = views
            if st in precision.STORED:
                _prec[f'{mk}/p1/{precision.STORED[st]}'] = precision.score(_pr, _items, DEVICE)
            else:
                _cause[f'{mk}/{st}'] = precision.score(_pr, _items, DEVICE)
        _mm.views.eval_precision = None
    runner.set_amp_dtype('bf16')
    PRECISION_FILE.write_text(json.dumps({'inputs': {'p1_list_sha256': precision.list_sha256(_p512)}, 'records': _prec}))
    CAUSE_FILE.write_text(json.dumps({'stopped': None, 'cause_test': {'pass': True}, 'records': _cause}))
    EXPECTED = {k: testcache.sha256_file(p) for k, p in FILES.items()}
    _gen = [r for r in _rows if r['label'] == 'generated']
    LISTS = {'p512': precision.list_sha256(_p512), 'confirm': precision.list_sha256(fp32det.confirm_uids(_rows))}
    IMAGES = {'raw': len(_rows), 'harmonized': len(_rows)}
    (paths.root.parent.parent / 'dry_expected.json').write_text(json.dumps(
        {'expected': EXPECTED, 'p1_tar': P1_TAR_SHA, 'p1_list': P1_LIST_SHA, 'lists': LISTS, 'images': IMAGES}))
GPU = info.get('gpu_name')
if not DRY:
    assert not torch.cuda.is_available(), 'run on a CPU runtime (Runtime -> Change runtime type -> CPU)'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
LEDGER_IN = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {'sessions': []}
BALANCE_CHECK = session.check_balance(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_OVERRIDE)
SPEND = session.run_spent(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_CHECK['override'])
SPENT = SPEND['spent']                                             # the run's use so far, by balance (by rate under an override)
STOP_AT = round(min(OWN_CAP, D_CAP - SPENT - SPARE_CU), 2)
assert EST_CU <= STOP_AT, f'the estimate {EST_CU} CU does not fit: {STOP_AT} CU before the stop (tell Claude)'
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'stop: the cap of this notebook ({STOP_AT} CU by balance) is reached; tell Claude')


PREFLIGHT = session.preflight(
    {'notebook': '45a fp32 detection gate (CPU)', 'gate file': GATE, 'run spent (CU, by balance)': SPENT,
     'stops at (CU, by balance)': STOP_AT},
    paths={k: v for k, v in FILES.items()}, est_cu=EST_CU, cu_left=CU_BALANCE_START)
print(since_start())"""

C04 = r"""# Cell 4: the input check (every SHA-256), then the images and the lists
GOT = {k: testcache.sha256_file(p) for k, p in FILES.items()}
PROBLEMS = [f'{k}: {GOT[k][:12]}... is not the verified {EXPECTED[k][:12]}...' for k in FILES if GOT[k] != EXPECTED[k]]
if not testcache.is_ready(CACHE, 'p1_subset'):
    PROBLEMS.append('p1_subset: no verified tar on Drive')
elif json.loads(testcache.paths(CACHE, 'p1_subset')[1].read_text())['tar_sha256'] != P1_TAR_SHA:
    PROBLEMS.append('the P1 tar is not the main run\'s')
_sub = json.loads(SUBSETS.read_text())['P1']
if _sub['sha256'] != P1_LIST_SHA:
    PROBLEMS.append('eval_subsets.json: the P1 list is not the frozen one')
ROWS = {k: registry.read_csv(p) for k, p in CSVS.items()}
for k, p in BLOCKS.items():
    blk = json.loads(p.read_text())
    csv_key = k.replace('_block', '_csv')
    if blk.get('csv_sha256') != GOT[csv_key] or blk.get('csv') != CSVS[csv_key].name:
        PROBLEMS.append(f'{k}: its CSV is not {CSVS[csv_key].name} with SHA-256 {GOT[csv_key][:12]}...')
    elif why := pcs._table_mismatch(ROWS[csv_key], blk):
        PROBLEMS.append(f'{k}: the CSV does not recompute the block ({why})')
check_cap()
COVER = {}
for version in ('raw', 'harmonized'):   # the four systems on the same images, generators and labels
    try:
        a = fp32_detection.aligned({'detection': (ROWS['bf16_detection_csv'], 'detection'),
                                     'probe': (ROWS['bf16_detection_csv'], 'detection_probe'),
                                     'npr': (ROWS[f'npr_{version}_csv'], 'npr'),
                                     'aide': (ROWS[f'aide_{version}_csv'], 'aide')}, version)
        COVER[version] = {'images': int(a['uid'].size), 'generated': int(a['fake'].sum()),
                          'generators': sorted(set(a['generator'].tolist()))}
        if a['uid'].size != IMAGES[version]:
            PROBLEMS.append(f'{version}: {a["uid"].size} images, not {IMAGES[version]}')
    except ValueError as e:
        PROBLEMS.append(str(e))
RAW = fp32det.csv_records(ROWS['bf16_detection_csv'], 'detection', 'raw')
if {r['uid'] for r in RAW} != set(_sub['uids']):
    PROBLEMS.append('the bf16 record\'s raw images are not the frozen P1 list')
UNIFIED_RAW = {r['uid'] for r in fp32det.csv_records(ROWS['bf16_unified_csv'], 'unified_s42', 'raw')}
P512 = precision.p1_sample(RAW, per_class=fp32det.P512_PER_CLASS, seed=SEED)
CONFIRM = fp32det.confirm_uids(RAW)
LISTS_GOT = {'p512': precision.list_sha256(P512), 'confirm': precision.list_sha256(CONFIRM)}
for k, v in LISTS.items():
    if LISTS_GOT[k] != v:
        PROBLEMS.append(f'list {k}: {LISTS_GOT[k][:12]}... is not the fixed {v[:12]}...')
if not set(CONFIRM) <= UNIFIED_RAW or set(CONFIRM) & set(P512):
    PROBLEMS.append('the confirmation images are not all in the unified bf16 record, or overlap the 512')
print('inputs:', 'all as verified' if not PROBLEMS else f'{len(PROBLEMS)} problem(s)')
for p in PROBLEMS:
    print('  -', p)
print('images:', COVER, '| lists:', {k: v[:12] for k, v in LISTS_GOT.items()}, '| confirmation:', len(CONFIRM), since_start())"""

C05 = r"""# Cell 5: the detection model with its probe in fp32 on CPU, on notebook 39's 8 guard images (informational)
CPU_CHECK = {'status': 'not run'}
if not PROBLEMS:
    check_cap()
    PREC = json.loads(PRECISION_FILE.read_text())
    STORED = PREC['records']['detection/p1/fp32']
    GUARD = precision.repro_uids(STORED)
    _rows8 = testcache.stage_members(CACHE, 'p1_subset', GUARD, LOCAL / 'p1')   # only these 8, each checked
    model = runner.load_trained(cfg.model, BEST['detection'], DEVICE)
    probe = clip_probe.ProbeHead.from_state(torch.load(PROBE_FILE, weights_only=True)['head'])
    runner.set_amp_dtype('fp32'); model.views.eval_precision = 'fp32'
    t = time.time()
    _recs, _ = runner.p1_pass(runner.joint_predictor(model, probe, DEVICE),
                              [testsets.file_item(r, version='raw') for r in _rows8], DEVICE, fp32det.NAMES, 'raw')
    model.views.eval_precision = None
    runner.set_amp_dtype('bf16')
    _model = [r for r in _recs if r['head'] == 'detection']
    CPU_CHECK = {'status': 'done', 'seconds': round(time.time() - t, 1), 'device': 'cpu', 'precision': 'fp32 (no TF32 on CPU)',
                 'against': 'notebook 39, detection/p1/fp32 (L4)', 'guard_uids': GUARD,
                 **fp32det.consistency(_model, [r for r in STORED if r['uid'] in set(GUARD)]),
                 'probe_ran': sum(r['head'] == 'detection_probe' for r in _recs) == len(GUARD)}
    CPU_CHECK['within_0.01'] = CPU_CHECK['verdicts_changed'] == 0 and \
        round(max(CPU_CHECK['max_abs_p_real_diff'], CPU_CHECK['max_abs_p_edited_diff']), 9) <= precision.REPRO_TOL
    print('CPU fp32 against notebook 39\'s L4 fp32:', {k: CPU_CHECK[k] for k in
          ('verdicts_changed', 'max_abs_p_real_diff', 'max_abs_p_edited_diff', 'within_0.01', 'probe_ran', 'seconds')})
print(since_start())"""

C06 = r"""# Cell 6: the gate file and the first balance of the run (notebook 45 refuses to start without a PASS gate)
PASS = not PROBLEMS and CPU_CHECK.get('probe_ran', False)
MY_ENTRY = {'notebook': '45a', 'balance_start': CU_BALANCE_START, 'balance_override': BALANCE_CHECK['override'],
            'stop_at': STOP_AT, 'git_commit': info['git_commit'],
            'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
LEDGER_IN['sessions'].append(MY_ENTRY)
LEDGER.write_text(json.dumps(LEDGER_IN, indent=1))
GATE.write_text(json.dumps({
    'step': STEP, 'dry_run': DRY, 'seed': SEED, 'pass': PASS, 'problems': PROBLEMS,
    'inputs_sha256': GOT, 'p1_tar_sha256': P1_TAR_SHA, 'p1_list_sha256': P1_LIST_SHA,
    'images': COVER, 'lists': {**LISTS_GOT, 'p512_images': len(P512), 'confirm_images': len(CONFIRM)},
    'confirm_uids': CONFIRM, 'cpu_fp32_check': CPU_CHECK, 'tf32_defaults': fp32det.TF32_DEFAULTS,
    'first_balance': LEDGER_IN['sessions'][0]['balance_start'], 'session': info,
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}, indent=1, default=str))
print('gate:', 'PASS' if PASS else 'FAIL', '| saved', GATE.name, since_start())
if DRY:   # a changed input must make the gate FAIL
    assert PASS, PROBLEMS
    _good = CSVS['npr_raw_csv'].read_bytes()
    CSVS['npr_raw_csv'].write_bytes(_good + b'\n')
    assert testcache.sha256_file(CSVS['npr_raw_csv']) != EXPECTED['npr_raw_csv'], 'a changed CSV was not caught'
    CSVS['npr_raw_csv'].write_bytes(_good)
    assert CPU_CHECK['verdicts_changed'] == 0 and CPU_CHECK['within_0.01'], CPU_CHECK   # CPU against CPU here
    print('dry run: the gate passes and a changed input is caught')"""

C07 = r"""# Cell 7: the compute record and the release
COMPUTE = session.finish(CK, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'd_cap_cu': D_CAP, 'own_cap_cu': OWN_CAP,
                                'spent_before_cu': SPENT, 'stop_at_cu': STOP_AT, 'balance_factor': BALANCE_FACTOR,
                                'gate_pass': PASS, 'gate_sha256': testcache.sha256_file(GATE)})
session.close_entry(LEDGER, LEDGER_IN, MY_ENTRY, T0, RATE, BALANCE_FACTOR)
if not DRY:
    from google.colab import drive as _drive
    _drive.flush_and_unmount()
print('Now disconnect the runtime, then read the balance.', since_start())
RELEASED = session.release(DRY)"""

CELLS = [
    md("c00", C00),
    code("c01", C01),
    code("c02", C02),
    code("c03", DRY_WORLD),
    code("c04", C04),
    code("c05", C05),
    code("c06", C06),
    code("c07", C07),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=METADATA))
