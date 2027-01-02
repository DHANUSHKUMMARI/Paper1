"""Generator for ``notebooks/47_batch2_example_masks.ipynb``: Batch 2 item c
(ANALYSIS_PLAN, 1 Jan 2027, post hoc; NOT YET APPROVED for GPU).

Deterministic stratified qualitative example masks (12 images: 6 BR-Gen + 6 OpenSDID),
per-image licence manifest, zero dataset pixels committed to Git. Cap 2.5 CU by balance,
stop at 2.1 CU. Change notebook 47 only here, then run ``python tools/notebooks/make_nb47.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch2_cells import C01_BATCH2 as C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/47_batch2_example_masks.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}

C00 = r"""# 47 · Batch 2 (c): qualitative example masks (Kaggle T4 / Colab T4)

**Plan:** ANALYSIS_PLAN, "1 Jan 2027 — Batch 2 plan" + "Kaggle T4 execution update" (**post hoc**).

**Runtime:** **Kaggle CPU or 1×T4** (`0.0` Colab CU; wall-clock cap **2.0 h**). Colab T4 fallback keeps cap **2.5 CU by balance**, stop at **2.1 CU**.

**What it does (zero images selected by eye; zero dataset pixels leave Drive/Kaggle outputs):**
1. loads the saved per-image IoU records for BR-Gen (four unseen editors) and OpenSDID (1,500 partial fakes);
2. selects **12 images deterministically** (2 success, 2 median, 2 failure per dataset, SHA-256 tie-break; at least 1 `FLUX` failure on OpenSDID);
3. records each image's **licence metadata** in `example_masks_manifest.json` (incl. CC BY-SA 4.0 for OpenSDID and redistribution restrictions for ImageNet/Places);
4. renders the comparison grids (`example_masks_brgen.png`, `example_masks_opensdid.png`), with RADAR labelled as "released weights, as run by us; failed pre-registered check on its own example".

**On Kaggle:** attach your saved per-image JSON/JSONL records (and cached masks) as a private Kaggle Dataset under `/kaggle/input/`. Outputs go to `/kaggle/working/Paper1_batch2/examples/`."""

C02 = r"""# Cell 2: settings + Google Drive import/mount (auto-detects Kaggle T4 vs Colab T4 vs dry run)
import datetime, json, logging, shutil, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
import numpy as np
from eviground.env import Paths, get_paths, session_info
from eviground.eval import batch2
from eviground.utils import session

SEED = 42
STEP = 'Batch 2 (c): qualitative example masks (fixed selection + licence manifest)'
PLATFORM = batch2.detect_platform()
WALL_CAP_H = batch2.KAGGLE_WALL_CAPS_H['c']
DRIVE_IDS = {
    'opensdid_ours_bf16_seed42.jsonl': '1ErfIm1_GeFAHCQrBGUIQqJCdOdfYDqh6',
    'opensdid.tar': '1Slk3DvzyhEx6ZrZIt6UrP6Jdj6n9eu_S',
    'p3_brgen.tar': '1NfTcTGTjSX9EX8NZKfgYcN7nhYAiIOAy',
    'batch2_runs_folder': '1M4PHTMkofujmq_sZXZZ0-OQY5CiwNObd',
}
if not DRY and PLATFORM == 'colab':
    from google.colab import drive
    drive.mount('/content/drive')
CU_BALANCE_START = None        # Colab only: the balance Colab shows now (ignored on Kaggle)
BALANCE_OVERRIDE = ''
D_CAP = batch2.CAPS['c']['cap']
SPARE_CU = batch2.SPARE_CU
OWN_CAP = batch2.CAPS['c']['stop']
BALANCE_FACTOR = batch2.BALANCE_FACTOR
RATE = 0.0 if PLATFORM == 'kaggle' else session.CU_RATES['T4']
EST_CU = 0.0 if PLATFORM == 'kaggle' else 0.8


def runtime_start():
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


T0 = time.time() if DRY else runtime_start()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    _dry = Path(tempfile.gettempdir()) / 'eviground_batch2_c_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 21.73
    EST_CU = 0.0
    OUT = paths.runs / 'batch2' / 'examples'
else:
    if PLATFORM == 'colab':
        paths.ensure()
    OUT = batch2.resolve_batch2_out('examples', platform=PLATFORM, base=paths.runs)
LEDGER = OUT / 'batch2_c_sessions.json'
MANIFEST = OUT / 'example_masks_manifest.json'
COMPUTE_NAME = 'compute_batch2_c.json'
OUT.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| platform', PLATFORM, '| dry run', DRY)"""

C03 = r"""# Cell 3: budget / wall-clock gate and session ledger
if PLATFORM == 'kaggle' or DRY:
    STOP_AT = 0.0
    DEADLINE = T0 + WALL_CAP_H * 3600
    LEDGER_IN = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {'sessions': []}
    MY_ENTRY = {'notebook': '47', 'platform': PLATFORM, 'wall_cap_h': WALL_CAP_H,
                'colab_cu_used': 0.0, 'git_commit': info['git_commit'],
                'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
else:
    assert isinstance(CU_BALANCE_START, (int, float)), 'type CU_BALANCE_START in cell 2'
    LEDGER_IN = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {'sessions': []}
    BALANCE_CHECK = session.check_balance(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_OVERRIDE)
    SPEND = session.run_spent(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_CHECK['override'])
    STOP_AT = round(min(OWN_CAP, D_CAP - SPEND['spent'] - SPARE_CU), 2)
    assert EST_CU <= STOP_AT, f'estimate {EST_CU} CU exceeds stop {STOP_AT} CU'
    DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
    MY_ENTRY = {'notebook': '47', 'platform': PLATFORM, 'balance_start': CU_BALANCE_START,
                'balance_override': BALANCE_CHECK['override'], 'stop_at': STOP_AT,
                'git_commit': info['git_commit'],
                'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
LEDGER_IN['sessions'].append(MY_ENTRY)
LEDGER.write_text(json.dumps(LEDGER_IN, indent=1))


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError('stop: reached notebook 47 wall-clock / CU cap')"""

C04 = r"""# Cell 4: deterministic selection + licence manifest (dry run uses synthetic rows)
def _load_or_synthetic():
    if DRY:
        rng = np.random.default_rng(SEED)
        br = [{'uid': f'br_{i:04d}', 'dataset': 'BR-Gen',
               'source': ('COCO', 'ImageNet', 'Places')[i % 3],
               'editor': ('BrushNet', 'PowerPaint', 'SDXL', 'LaMa')[i % 4],
               'iou': float(rng.uniform(0.0, 0.9))} for i in range(30)]
        op = [{'uid': f'op_{i:04d}', 'dataset': 'OpenSDID',
               'source': 'megalith-10m',
               'editor': ('FLUX', 'SD1.5', 'SD2', 'SD3', 'SDXL')[i % 5],
               'iou': float(rng.uniform(0.0, 0.9))} for i in range(30)]
        return br, op
    roots = [Path('/kaggle/working/Paper1_inputs'), Path('/kaggle/input'),
             paths.runs / 'opensdid', paths.runs / 'phase_c']
    if PLATFORM == 'kaggle':
        from kaggle_secrets import UserSecretsClient
        _gd = UserSecretsClient().get_secret('GDRIVE_TOKEN')
        batch2.pull_drive_files(DRIVE_IDS, '/kaggle/working/Paper1_inputs', _gd)
    def _find(name):
        for r in roots:
            p = r / name
            if p.is_file():
                return p
            hits = list(r.rglob(name)) if r.is_dir() else []
            if hits:
                return hits[0]
        return None
    op_path = _find('opensdid_ours_bf16_seed42.jsonl')
    if op_path is None:
        raise FileNotFoundError('opensdid_ours_bf16_seed42.jsonl not found under Kaggle input or Drive runs')
    raw_op = [json.loads(line) for line in op_path.read_text().splitlines() if line.strip()]
    op = []
    for r in raw_op:
        if 'header' in r or r.get('cell') not in (None, 'partial/fake'):
            continue
        c = r.get('counts')
        if c and (c.get('tp', 0) + c.get('fp', 0) + c.get('fn', 0)) > 0:
            iou = c['tp'] / (c['tp'] + c['fp'] + c['fn'])
        elif r.get('mask_iou') is not None or r.get('iou') is not None:
            iou = float(r.get('mask_iou', r.get('iou', 0.0)))
        else:
            continue
        op.append({
            'uid': r['uid'],
            'dataset': 'OpenSDID',
            'source': 'megalith-10m',
            'editor': str(r.get('generator') or r.get('editor') or 'unknown').upper(),
            'iou': float(iou),
        })
    br_path = _find('brgen_per_image_bf16_seed42.json')
    if br_path is not None:
        br = json.loads(br_path.read_text())
    else:
        br = []
    return br, op


br_rows, op_rows = _load_or_synthetic()
sel_br = batch2.select_examples(br_rows, per_bucket=2, seed=SEED) if br_rows else []
sel_op = batch2.select_examples(op_rows, per_bucket=2, seed=SEED, require_flux_failure=True)
manifest = {
    'plan': 'ANALYSIS_PLAN 1 Jan 2027 — Batch 2 (c)',
    'post_hoc': True,
    'seed': SEED,
    'radar_disclosure': batch2.RADAR_DISCLOSURE,
    'brgen': sel_br,
    'opensdid': sel_op,
    'total_selected': len(sel_br) + len(sel_op),
}
if MANIFEST.is_file():
    session.keep_earlier([MANIFEST], datetime.datetime.now(datetime.timezone.utc).isoformat())
MANIFEST.write_text(json.dumps(manifest, indent=1))
print('selected:', manifest['total_selected'], 'images ->', MANIFEST.name)"""

C05 = r"""# Cell 5: render comparison grids (Drive/Kaggle output only; never committed to Git)
check_cap()
if DRY:
    def _mock_panels(rows, cols):
        rng = np.random.default_rng(SEED)
        return [{
            'row_label': f"{r['bucket']}\n{r['editor']}\nIoU={r['iou']:.2f}",
            'columns': cols,
            'images': {c: rng.uniform(0, 1, (32, 32)) if c != 'Input'
                       else rng.uniform(0, 1, (32, 32, 3)) for c in cols},
        } for r in rows]

    if sel_br:
        p_br = batch2.save_example_grid(
            _mock_panels(sel_br, ['Input', 'GT', 'EviGround', 'DeepLab v3+', 'TruFor', 'SIDA-7B']),
            OUT / 'example_masks_brgen.png',
            title='BR-Gen qualitative examples (dry run synthetic)',
        )
        print('dry-run grid saved:', p_br.name)
    p_op = batch2.save_example_grid(
        _mock_panels(sel_op, ['Input', 'GT', 'EviGround', 'DeepLab v3+', 'TruFor',
                              'RADAR (disclosed)', 'Mesorch']),
        OUT / 'example_masks_opensdid.png',
        title='OpenSDID qualitative examples (dry run synthetic)',
    )
    print('dry-run grid saved:', p_op.name)
else:
    import io, tarfile
    from PIL import Image
    def _extract_from_tar(tar_path, uids):
        found = {}
        wanted = set(str(u) for u in uids)
        with tarfile.open(tar_path, 'r') as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                fname = Path(m.name).name
                if fname.endswith('.image.png'):
                    base, key = fname[:-len('.image.png')], 'Input'
                elif fname.endswith('.mask.png'):
                    base, key = fname[:-len('.mask.png')], 'GT'
                else:
                    stem = Path(m.name).stem
                    key = 'GT' if stem.endswith('_mask') else 'Input'
                    base = stem[:-len('_mask')] if stem.endswith('_mask') else stem
                if base in wanted:
                    data = tf.extractfile(m).read()
                    arr = np.array(Image.open(io.BytesIO(data)))
                    found.setdefault(base, {})[key] = arr
        return found
    op_tar = None
    for root in (Path('/kaggle/working/Paper1_inputs'), Path('/kaggle/input'),
                 paths.runs / 'cache' / 'tests'):
        if root.is_dir():
            hits = list(root.rglob('opensdid.tar'))
            if hits:
                op_tar = hits[0]
                break
    op_imgs = _extract_from_tar(op_tar, [r['uid'] for r in sel_op]) if op_tar else {}
    op_cols = ['Input', 'GT', 'EviGround', 'DeepLab v3+', 'TruFor',
               'RADAR (disclosed)', 'Mesorch']
    op_panels = [{
        'row_label': f"{r['bucket']}\n{r.get('editor','')}\nIoU={r['iou']:.2f}",
        'columns': op_cols,
        'images': {c: op_imgs.get(str(r['uid']), {}).get(c) for c in op_cols},
    } for r in sel_op]
    p_op = batch2.save_example_grid(
        op_panels, OUT / 'example_masks_opensdid.png',
        title=f'OpenSDID qualitative examples ({batch2.RADAR_DISCLOSURE})',
    )
    print('saved grid:', p_op.name)"""

C06 = r"""# Cell 6: close ledger, write compute record, sync to Drive (if GDRIVE_TOKEN set), release
session.close_entry(LEDGER, LEDGER_IN, MY_ENTRY, T0, RATE, BALANCE_FACTOR)
session.finish(OUT, T0, gpu='T4', name=COMPUTE_NAME,
               balance_start=CU_BALANCE_START,
               extra={'dry_run': DRY, 'step': STEP, 'platform': PLATFORM})
if not DRY and PLATFORM == 'kaggle':
    from kaggle_secrets import UserSecretsClient
    try:
        _gd = UserSecretsClient().get_secret('GDRIVE_TOKEN')
        _up = batch2.push_drive_outputs(OUT, DRIVE_IDS['batch2_runs_folder'], _gd)
        print('uploaded to Drive batch2/:', _up)
    except Exception as _exc:
        print('Drive upload skipped:', type(_exc).__name__, _exc)
session.release(DRY or PLATFORM == 'kaggle')"""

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
    raise SystemExit(main(TARGET, CELLS, metadata=META))
