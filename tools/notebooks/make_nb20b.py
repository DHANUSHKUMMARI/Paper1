"""Generator for ``notebooks/20b_baseline_flops.ipynb`` (PR 4, Dhanush, 15 Dec 2026; CPU runtime).

Counts the parameters and the FLOPs of one forward pass of NPR, AIDE and TruFor with the counter our
own model uses (``reporting.efficiency``), on the input each adapter feeds the model, and writes
``runs/report/efficiency_baseline_flops.json`` for notebook 20's efficiency table. Change notebook
20b only here, then run ``python tools/notebooks/make_nb20b.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb20 import C01  # noqa: E402  (the same clone / install / import cell as notebook 20)
from nbgen import code, main, md  # noqa: E402

TARGET = "notebooks/20b_baseline_flops.ipynb"

C00 = r"""# 20b · Baseline FLOPs and parameters (CPU runtime, 0 GPU)

**CPU runtime**, about 0.05 CU (estimate: 0.08 CU per hour on a CPU runtime, under 40 min). No GPU and no test image.

For the efficiency table (decided 15 Dec 2026: FLOPs per image for every model), this notebook counts, for **NPR**, **AIDE** and **TruFor**:
- the **parameters** (total and trainable) of the network that was scored: each is built by its own adapter (`eviground.baselines.npr / aide / trufor.build`) from the upstream code cloned at its pinned commit, with the released weights checked against the size and SHA-256 recorded in `docs/COMPUTE_PLAN.md` and loaded strictly;
- the **FLOPs of one forward pass**, with the counter of our own model (`torch.utils.flop_counter.FlopCounterMode`, 2 FLOPs per multiply-add, no gradients), on the input that adapter feeds the model, made by the adapter's own preprocessing from a blank image:
  - **NPR:** one 3 x 224 x 224 crop per image (translate-and-duplicate, then center crop), so its FLOPs are **per image**;
  - **AIDE:** 5 views of 3 x 256 x 256 per image (4 DCT views and the image), so **per image**;
  - **TruFor:** the whole image at its own size (its authors never resize), so it is counted at two **stated inputs**, 512 x 512 and 1024 x 1024, not per P1 image.

**Not counted** (the counter's coverage): elementwise operations, normalisation, activations, pooling and resampling inside `forward`, and all work outside `forward` (NPR's crop, AIDE's DCT views, TruFor's scaling). Peak GPU memory of the baselines is not measured here (it needs a GPU).

The upstream code is cloned on the local disk only; nothing of it is committed or copied to Drive. Drive is only read, except for the result file below. A model that fails to build or run is listed under `errors` and its rows stay PENDING in notebook 20; the others are still written.

**Result** (send to Claude): `Paper 1/runs/report/efficiency_baseline_flops.json` and `compute_baseline_flops.json`. Then run notebook 20."""

C02 = r"""# Cell 2: settings, then the baselines' dependencies (AIDE's pins; TruFor's config library)
import gc, json, shutil, tempfile, time
from pathlib import Path
if not DRY:   # AIDE: its requirements.txt at 6725b71 (as notebook 24); TruFor: yacs (trufor_conda.yaml at ae54475)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'open-clip-torch==2.24.0', 'openai-clip==1.0.1',
                    'timm==0.9.6', 'yacs==0.1.8'], check=True)
import numpy as np, torch
from eviground.baselines import aide, fake, npr, trufor, upstream
from eviground.env import get_paths, session_info
from eviground.utils import session
from reporting import efficiency, inputs

T0 = time.time()
info = session_info(cu_per_hour=session.CU_RATES['cpu'])
paths = get_paths()
if DRY:   # fake upstream repositories and weights, temp folders
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_flops_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
paths.ensure()
ROOT = paths.root
BASELINES = ['npr', 'aide', 'trufor']
BASELINE_DIR = paths.runs / 'baselines'
OUT = paths.runs / 'report'
LOCAL = paths.local_data / 'flops'
UPSTREAM_DIR = (LOCAL / 'upstream') if DRY else Path('/content/upstream')
RESULT = inputs.path(ROOT, 'efficiency_baseline_flops')
TRUFOR_SIDES = {'TruFor_512': 512, 'TruFor_1024': 1024}   # row key -> stated input side
if DRY:   # the fake TruFor runs out of memory above 20,000 pixels (eviground.baselines.fake)
    TRUFOR_SIDES = {'TruFor_512': 96, 'TruFor_1024': 128}
CPU = torch.device('cpu')
torch.set_num_threads(max(1, os.cpu_count() or 1))
OUT.mkdir(parents=True, exist_ok=True); LOCAL.mkdir(parents=True, exist_ok=True)
assert not torch.cuda.is_available() or DRY, 'notebook 20b runs on a CPU runtime: no GPU is needed'
print('baselines', BASELINES, '| commit', info['git_commit'], '| result', RESULT)"""

C03 = r"""# Cell 3: the upstream code and weights (pinned, checked; as notebooks 24 and 24b)
UP, WEIGHTS, ROOTS = {}, {}, {}
def find_weights(name):
    file = upstream.PINS[name]['weights']['file']
    hits = sorted(p for p in BASELINE_DIR.rglob(file) if p.is_file())
    assert hits, f'{name}: {file} not found under {BASELINE_DIR}'
    for p in hits:   # the first copy with the recorded hash; any other copy is ignored
        try:
            return p, upstream.check_weights(name, p)
        except upstream.UpstreamError as e:
            print('weights:', e)
    raise upstream.UpstreamError(f'{name}: no copy of {file} has the recorded SHA-256; nothing is counted')
for name in BASELINES:
    if DRY:   # tiny fake repositories and weights (eviground.baselines.fake); the pins point at them
        ROOTS[name], _w, _commit = getattr(fake, name)(UPSTREAM_DIR)
        (BASELINE_DIR / name).mkdir(parents=True, exist_ok=True)
        shutil.copy(_w, BASELINE_DIR / name / _w.name)
        fake.pin(name, _commit, _w)
    else:
        ROOTS[name] = upstream.clone(name, UPSTREAM_DIR / name)
    upstream.check_commit(name, ROOTS[name])
    _path, _rec = find_weights(name)
    if 'member' in upstream.PINS[name]['weights']:   # TruFor: the checkpoint inside the checked zip
        _path = upstream.extract_member(name, _path, LOCAL / 'weights')
    WEIGHTS[name] = _path
    UP[name] = upstream.provenance(name, ROOTS[name], _rec)
    print(f"{name}: {UP[name]['repo']} @ {UP[name]['commit'][:12]} | weights {_rec['file']} sha256 {_rec['sha256'][:12]} verified")"""

C04 = r"""# Cell 4: count each model on its adapter's own input (one forward pass, CPU, no gradients)
BLANK = np.zeros((512, 512, 3), np.uint8)   # any image: NPR and AIDE give the same input shape for every image
MODELS, ERRORS = {}, {}
def shape(x):
    return ' x '.join(str(d) for d in x.shape)
def counted(key, build_and_count):
    t = time.time()
    try:
        MODELS[key] = build_and_count()
    except Exception as e:   # listed, and its rows stay PENDING in notebook 20; the others are still written
        ERRORS[key] = f'{type(e).__name__}: {e}'
        print(f'{key}: FAILED: {ERRORS[key]}')
        return
    finally:
        gc.collect()
    r = MODELS[key]
    print(f"{key:12s} {r['gflops']:.6f} GFLOPs on {r['inputs']} | {r['params_total']:,} parameters "
          f"({r['params_trainable']:,} trainable) | {time.time() - t:.0f} s")

def npr_count():
    model = npr.build(ROOTS['npr'], WEIGHTS['npr'], CPU)
    x = npr.preprocess(BLANK).unsqueeze(0)   # as npr.predictor
    assert tuple(x.shape) == (1, 3, npr.CROP, npr.CROP), x.shape
    return efficiency.count_call(lambda: model(x), model, shape(x) + ' (per image: one center crop)')

def aide_count():
    model, dct = aide.build(ROOTS['aide'], WEIGHTS['aide'], CPU)
    x = aide.preprocess(BLANK, dct).unsqueeze(0)   # as aide.predictor; the DCT views are made outside forward
    assert tuple(x.shape) == (1, 5, 3, aide.SIZE, aide.SIZE), x.shape
    return efficiency.count_call(lambda: model(x), model, shape(x) + ' (per image: 5 views)')

counted('NPR', npr_count)
counted('AIDE', aide_count)
TRUFOR = None
try:
    TRUFOR = trufor.build(ROOTS['trufor'], WEIGHTS['trufor'], CPU)
except Exception as e:
    for key in TRUFOR_SIDES:
        ERRORS[key] = f'{type(e).__name__}: {e}'
    print('TruFor: build FAILED:', e)

def trufor_count(side):
    x = trufor.preprocess(np.zeros((side, side, 3), np.uint8))   # as trufor.predictor
    assert tuple(x.shape) == (1, 3, side, side), x.shape
    def run():
        with upstream.restored(TRUFOR.upstream_modules):
            return TRUFOR(x, save_np=False)
    return efficiency.count_call(run, TRUFOR, shape(x) + ' (stated input; TruFor runs on the whole image)')

if TRUFOR is not None:
    if DRY:   # a model that fails is listed and skipped; the others are still counted
        counted('TruFor_oom', lambda: trufor_count(512))
        assert ERRORS.pop('TruFor_oom').startswith('OutOfMemoryError') and 'TruFor_oom' not in MODELS
    for key, side in TRUFOR_SIDES.items():
        counted(key, lambda side=side: trufor_count(side))
print('errors:', ERRORS or 'none')"""

C05 = r"""# Cell 5: the result file (kept byte for byte when only its time or commit would change), the compute record
import hashlib
NOTE = 'NPR and AIDE: per image (the same input for every image); TruFor: per stated input, not per P1 image'
FILE = efficiency.write_baselines(RESULT, MODELS, {'upstream': UP, 'errors': ERRORS, 'hardware_label': 'cpu',
                                                   'git_commit': info['git_commit'], 'note': NOTE})
FILE_SHA = hashlib.sha256(FILE.read_bytes()).hexdigest()
print('->', FILE, '| sha256', FILE_SHA)
COMPUTE = session.finish(OUT, T0, gpu='cpu', name='compute_baseline_flops.json',
                         extra={'git_commit': info['git_commit'], 'result_sha256': FILE_SHA})
if DRY:
    rec = json.loads(FILE.read_text())
    assert not ERRORS, ERRORS
    assert set(rec['models']) == {'NPR', 'AIDE', 'TruFor_512', 'TruFor_1024'}, rec['models'].keys()
    assert rec['not_counted'] == efficiency.NOT_COUNTED and rec['hardware_label'] == 'cpu'
    assert rec['models']['NPR']['inputs'].startswith('1 x 3 x 224 x 224')
    assert rec['models']['AIDE']['inputs'].startswith('1 x 5 x 3 x 256 x 256')
    _s = TRUFOR_SIDES['TruFor_1024']
    assert rec['models']['TruFor_1024']['inputs'].startswith(f'1 x 3 x {_s} x {_s}')
    for k, r in rec['models'].items():
        assert r['params_total'] > 0 and r['flops'] >= 0 and r['convention'] == efficiency.CONVENTION, (k, r)
    assert rec['upstream']['npr']['commit'] == upstream.PINS['npr']['commit']
    # notebook 20 reads it: every baseline FLOPs row is filled from this file
    from reporting import registry, tables
    _rows = tables.baseline_flops(inputs.load(ROOT, 'efficiency_baseline_flops'))
    _pend = [r for r in _rows if registry.is_pending(r['value'])]
    assert _rows and not _pend, _pend
    # a rerun with the same values keeps the file byte for byte
    _before = FILE.read_bytes()
    efficiency.write_baselines(RESULT, json.loads(json.dumps(MODELS)), {
        'upstream': UP, 'errors': ERRORS, 'hardware_label': 'cpu', 'git_commit': 'another', 'note': NOTE})
    assert FILE.read_bytes() == _before
    # a wrong weights hash is refused
    _bad = LOCAL / 'bad.pth'
    _bad.write_bytes(b'0' * upstream.PINS['npr']['weights']['bytes'])
    try:
        upstream.check_weights('npr', _bad)
        raise AssertionError('a wrong weights hash must be refused')
    except upstream.UpstreamError:
        pass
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
    raise SystemExit(main(TARGET, CELLS))
