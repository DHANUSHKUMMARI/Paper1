"""Generator for ``notebooks/49_batch2_qwen3vl.ipynb``: Batch 2 item e
(ANALYSIS_PLAN, 1 Jan 2027, post hoc; NOT YET APPROVED for GPU).

Qwen3-VL-8B-Instruct on the frozen 486-image MLLM subset in all three conditions:
``image_only``, ``image_verdict``, ``image_full_record``. Times the first 20 images and
stops early if projected balance CU exceeds ``STOP_AT``. Executes image by image so any
partial run remains 100% paired. Cap 6.0 CU by balance, stop at 5.6 CU.
Change notebook 49 only here, then run ``python tools/notebooks/make_nb49.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch2_cells import C01_BATCH2 as C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/49_batch2_qwen3vl.ipynb"
META = {**METADATA, "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}

C00 = r"""# 49 · Batch 2 (e): Qwen3-VL-8B baseline (Kaggle 2×T4 / 1×T4 / Colab T4)

**Plan:** ANALYSIS_PLAN, "1 Jan 2027 — Batch 2 plan" + "Kaggle T4 execution update" (**post hoc**).

**Runtime:** **Kaggle 2×T4 (32 GB, `float16`, preferred)** or **1×T4 (16 GB, `bitsandbytes` 4-bit NF4 fallback)** (`0.0` Colab CU; wall-clock cap **8.0 h**). Tesla T4 (`sm_75`) has no native bf16, so exact dtype/quantization is recorded in every output JSON.

**Key guarantees:**
1. **Timing gate:** times all 3 conditions on the first **20 images** and stops immediately if projected time/CU exceeds `WALL_CAP_H` / `STOP_AT`.
2. **Image-by-image pairing:** runs `image_only`, `image_verdict` and `image_full_record` for image `i` before moving to `i + 1`, appending to `qwen3vl_records.jsonl` after every image. Any cap stop leaves a **100% paired** prefix.
3. **Exact box-filtering rule:** scores both the main-table rule (`edited_region` + untyped with valid box) and the all-boxes row.

**On Kaggle:** select Accelerator = **GPU T4 × 2** (recommended), enable Internet (for Hugging Face download) or attach weights, and download outputs from `/kaggle/working/Paper1_batch2/qwen3vl/`."""

C02 = r"""# Cell 2: settings + Google Drive import/mount (auto-detects Kaggle 2xT4 / 1xT4 vs Colab T4 vs dry run)
import datetime, json, logging, shutil, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
from eviground.env import Paths, get_paths, session_info
from eviground.eval import batch2
from eviground.utils import session

try:
    import torch
    N_GPUS = 0 if DRY else torch.cuda.device_count()
except Exception:
    N_GPUS = 0

SEED = 42
STEP = 'Batch 2 (e): Qwen3-VL-8B on the 486-image MLLM subset (3 paired conditions)'
PLATFORM = batch2.detect_platform()
WALL_CAP_H = batch2.KAGGLE_WALL_CAPS_H['e']
QWEN_CFG = batch2.kaggle_t4_qwen_config(N_GPUS)
DRIVE_IDS = {
    'p6_images.tar': '1TNfKNgoONU-_63dUOekwCtcngQBEPOeZ',
    'p6_images_manifest.json': '1oGE8-K-40V9yzLiF5NFhF1Y59nvDiAVU',
    'p6_evidence_folder': '11ivrbTMpzRVnHOtCmH1Ga0sfT9TfVgir',
    'batch2_runs_folder': '1M4PHTMkofujmq_sZXZZ0-OQY5CiwNObd',
}
if not DRY and PLATFORM == 'colab':
    from google.colab import drive
    drive.mount('/content/drive')
CU_BALANCE_START = None        # Colab only: the balance Colab shows now (ignored on Kaggle)
BALANCE_OVERRIDE = ''
D_CAP = batch2.CAPS['e']['cap']
SPARE_CU = batch2.SPARE_CU
OWN_CAP = batch2.CAPS['e']['stop']
BALANCE_FACTOR = batch2.BALANCE_FACTOR
RATE = 0.0 if PLATFORM == 'kaggle' else session.CU_RATES['T4']
EST_CU = 0.0 if PLATFORM == 'kaggle' else 3.0
MODEL_ID = batch2.QWEN3VL_MODEL_ID
CONDITIONS = batch2.QWEN3VL_CONDITIONS
TIMING_N = batch2.QWEN3VL_TIMING_N


def runtime_start():
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


T0 = time.time() if DRY else runtime_start()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    _dry = Path(tempfile.gettempdir()) / 'eviground_batch2_e_dry'
    shutil.rmtree(_dry, ignore_errors=True)
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 21.73
    EST_CU = 0.0
    OUT = paths.runs / 'batch2' / 'qwen3vl'
else:
    if PLATFORM == 'colab':
        paths.ensure()
    OUT = batch2.resolve_batch2_out('qwen3vl', platform=PLATFORM, base=paths.runs)
LEDGER = OUT / 'batch2_e_sessions.json'
RECORDS = OUT / 'qwen3vl_records.jsonl'
TIMING = OUT / 'qwen3vl_timing.json'
SUMMARY = OUT / 'qwen3vl_summary.json'
COMPUTE_NAME = 'compute_batch2_e.json'
OUT.mkdir(parents=True, exist_ok=True)
print('commit', info['git_commit'], '| platform', PLATFORM, '| n_gpus', N_GPUS,
      '| cfg', QWEN_CFG['quantization'], '| dry run', DRY)"""

C03 = r"""# Cell 3: budget / wall-clock gate and session ledger
if PLATFORM == 'kaggle' or DRY:
    STOP_AT = 0.0
    DEADLINE = T0 + WALL_CAP_H * 3600
    LEDGER_IN = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {'sessions': []}
    MY_ENTRY = {'notebook': '49', 'platform': PLATFORM, 'wall_cap_h': WALL_CAP_H,
                'n_gpus': N_GPUS, 'qwen_cfg': QWEN_CFG, 'colab_cu_used': 0.0,
                'git_commit': info['git_commit'],
                'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
else:
    assert isinstance(CU_BALANCE_START, (int, float)), 'type CU_BALANCE_START in cell 2'
    LEDGER_IN = json.loads(LEDGER.read_text()) if LEDGER.is_file() else {'sessions': []}
    BALANCE_CHECK = session.check_balance(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_OVERRIDE)
    SPEND = session.run_spent(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_CHECK['override'])
    STOP_AT = round(min(OWN_CAP, D_CAP - SPEND['spent'] - SPARE_CU), 2)
    assert EST_CU <= STOP_AT, f'estimate {EST_CU} CU exceeds stop {STOP_AT} CU'
    DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
    MY_ENTRY = {'notebook': '49', 'platform': PLATFORM, 'balance_start': CU_BALANCE_START,
                'balance_override': BALANCE_CHECK['override'], 'stop_at': STOP_AT,
                'n_gpus': N_GPUS, 'qwen_cfg': QWEN_CFG, 'git_commit': info['git_commit'],
                'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
LEDGER_IN['sessions'].append(MY_ENTRY)
LEDGER.write_text(json.dumps(LEDGER_IN, indent=1))


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError('stop: reached notebook 49 wall-clock / CU cap')"""

C04 = r"""# Cell 4: timing gate (first 20 images) + paired image-by-image execution
check_cap()
if DRY:
    uids = batch2.paired_order([f'mllm_{i:03d}' for i in range(6)])
    t_start = time.time()
    records = []
    for uid in uids:
        verdict = {'label_pred': 'edited', 'p_real': 0.1, 'p_generated': 0.05, 'p_edited': 0.85}
        ev = {'verdict': 'edited', 'items': [{'id': 'E1', 'score': 0.8}]}
        for cond in CONDITIONS:
            prompt = batch2.build_qwen3vl_prompt(cond, verdict=verdict, evidence_record=ev)
            rec = {
                'uid': uid,
                'condition': cond,
                'prompt_chars': len(prompt),
                'verdict': 'edited',
                'claims': [{'type': 'edited_region', 'text': 'dry', 'box': [0.1, 0.1, 0.5, 0.5]}],
            }
            records.append(rec)
    timing = batch2.cap_check_timing(
        max(time.time() - t_start, 0.01), len(uids), 486, max(RATE, 0.001),
        max(STOP_AT, 1.0)
    )
    RECORDS.write_text('\n'.join(json.dumps(r) for r in records) + '\n')
    model_revision = 'dry-run'
else:
    import io, tarfile, torch
    from huggingface_hub import model_info
    from PIL import Image
    from transformers import AutoProcessor, BitsAndBytesConfig
    try:
        from transformers import Qwen3VLForConditionalGeneration as VLM
    except ImportError:
        from transformers import AutoModelForImageTextToText as VLM
    def _find(name):
        for r in (Path('/kaggle/working/Paper1_inputs'), Path('/kaggle/input'),
                  paths.runs / 'cache'):
            if not r.is_dir():
                continue
            p = r / name
            if p.is_file():
                return p
            hits = list(r.rglob(name))
            if hits:
                return hits[0]
        return None
    if PLATFORM == 'kaggle':
        from kaggle_secrets import UserSecretsClient
        _gd = UserSecretsClient().get_secret('GDRIVE_TOKEN')
        batch2.pull_drive_files(DRIVE_IDS, '/kaggle/working/Paper1_inputs', _gd)
        _ev_dir = Path('/kaggle/working/Paper1_inputs/p6_evidence')
        _n_ev = batch2.pull_drive_folder_json(DRIVE_IDS['p6_evidence_folder'], _ev_dir, _gd)
        print(f'synced {_n_ev} P6 evidence JSON files')
    else:
        _ev_dir = paths.runs / 'explain' / 'p6_unified_ctx_seed42'
    p6_tar = _find('p6_images.tar')
    p6_man_path = _find('p6_images_manifest.json')
    if p6_tar is None:
        raise FileNotFoundError('p6_images.tar not found under Kaggle input or Drive runs/cache')
    flagged_stems = set()
    if p6_man_path is not None:
        man_data = json.loads(p6_man_path.read_text())
        entries = man_data.get('entries', {})
        if isinstance(entries, dict):
            for _uid, rec in entries.items():
                row = rec.get('row', {})
                if row.get('mask_aspect_mismatch') or row.get('meta', {}).get('mask_aspect_mismatch'):
                    img_mem = Path(str(rec.get('image', ''))).name
                    if '.image.' in img_mem:
                        flagged_stems.add(img_mem.split('.image.')[0])
        print(f'excluded {len(flagged_stems)} aspect-mismatched stems from manifest')

    def _parse_reply(raw_text):
        s = raw_text.strip()
        if s.startswith('```'):
            s = s.split('\n', 1)[1] if '\n' in s else ''
            s = s.rsplit('```', 1)[0].strip()
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj.get('verdict'), obj.get('claims', [])
        except Exception:
            pass
        return None, []

    model_revision = model_info(MODEL_ID).sha
    load_kw = {'device_map': QWEN_CFG['device_map'], 'revision': model_revision}
    if QWEN_CFG['load_in_4bit']:
        load_kw['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16
        )
    else:
        load_kw['torch_dtype'] = torch.float16
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=model_revision)
    model = VLM.from_pretrained(MODEL_ID, **load_kw).eval()
    records = []
    done_uids = set()
    if RECORDS.is_file():
        records = [json.loads(ln) for ln in RECORDS.read_text().splitlines() if ln.strip()]
        done_list, _ = batch2.paired_prefix(records, CONDITIONS)
        done_uids = set(done_list)
        if done_uids:
            print(f'resuming: {len(done_uids)} complete paired images already in {RECORDS.name}')
    timing = None
    t_gate = time.time()
    new_done = 0
    with tarfile.open(p6_tar, 'r') as tf, open(RECORDS, 'a') as fout:
        members = {}
        for m in tf.getmembers():
            if not m.isfile():
                continue
            fname = Path(m.name).name
            if '.image.' in fname:
                stem = fname.split('.image.')[0]
                if stem not in flagged_stems:
                    members[stem] = m
        assert members, f'no .image.* members found in {p6_tar.name}'
        ev_files = {p.stem: p for p in _ev_dir.glob('*.json') if not p.name.endswith('.regions.json')}
        uids = [u for u in batch2.paired_order(list(members.keys())) if u[:20] in ev_files][:486]
        assert len(uids) > 0, f'no image stems matched evidence JSONs in {_ev_dir}'
        todo = [u for u in uids if u not in done_uids]
        print(f'scoring {len(todo)} remaining of {len(uids)} paired P6 images across {len(CONDITIONS)} conditions')
        for idx, uid in enumerate(todo, start=1):
            check_cap()
            img = Image.open(io.BytesIO(tf.extractfile(members[uid]).read())).convert('RGB')
            ev_doc = json.loads(ev_files[uid[:20]].read_text())
            probs = ev_doc.get('probs', {})
            ev_body = ev_doc.get('evidence', {})
            verdict = {
                'label_pred': ev_body.get('verdict'),
                'p_real': probs.get('real'),
                'p_generated': probs.get('generated'),
                'p_edited': probs.get('edited'),
            }
            ev = ev_body
            for cond in CONDITIONS:
                prompt = batch2.build_qwen3vl_prompt(cond, verdict=verdict, evidence_record=ev)
                msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': prompt}]}]
                text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text], images=[img], return_tensors='pt').to(model.device)
                with torch.no_grad():
                    gen = model.generate(**inputs, max_new_tokens=512, do_sample=False)
                out_ids = gen[:, inputs['input_ids'].shape[1]:]
                raw = processor.batch_decode(out_ids, skip_special_tokens=True)[0]
                p_verdict, p_claims = _parse_reply(raw)
                rec = {
                    'uid': uid, 'condition': cond, 'model_revision': model_revision,
                    'verdict': p_verdict,
                    'claims_main_count': len(batch2.filter_region_claims(p_claims, all_boxes=False)),
                    'claims_all_count': len(batch2.filter_region_claims(p_claims, all_boxes=True)),
                    'claims': p_claims, 'raw': raw,
                }
                records.append(rec)
                fout.write(json.dumps(rec) + '\n')
            fout.flush()
            new_done += 1
            if idx % 50 == 0:
                print(f'  scored {idx}/{len(todo)} paired images')
            if new_done == TIMING_N and timing is None and not done_uids:
                elapsed = time.time() - t_gate
                rate_eff = max(RATE, 1e-6)
                stop_eff = max(STOP_AT, 1.0) if PLATFORM != 'kaggle' else WALL_CAP_H * rate_eff * BALANCE_FACTOR
                timing = batch2.cap_check_timing(elapsed, new_done, len(todo), rate_eff, stop_eff)
                TIMING.write_text(json.dumps(timing, indent=1))
                if PLATFORM == 'kaggle' and timing['projected_hours'] > WALL_CAP_H:
                    print('timing gate stopped run after', new_done, 'paired images:', timing)
                    break
                if PLATFORM != 'kaggle' and not timing['fits']:
                    print('timing gate stopped run after', new_done, 'paired images:', timing)
                    break
    if timing is None:
        timing = {'n_done': len(records) // max(len(CONDITIONS), 1), 'fits': True}

TIMING.write_text(json.dumps(timing, indent=1))
complete_uids, dropped = batch2.paired_prefix(records, CONDITIONS)
summary = {
    'model_id': MODEL_ID,
    'model_revision': model_revision,
    'platform': PLATFORM,
    'n_gpus': N_GPUS,
    'qwen_cfg': QWEN_CFG,
    'conditions': list(CONDITIONS),
    'complete_paired_images': len(complete_uids),
    'partial_dropped': dropped,
    'timing_gate': timing,
    'dry_run': DRY,
}
SUMMARY.write_text(json.dumps(summary, indent=1))
print('paired complete:', len(complete_uids), '| partial dropped:', dropped)
print('timing fits cap:', timing.get('fits'))"""

C05 = r"""# Cell 5: close ledger, write compute record, sync to Drive (if GDRIVE_TOKEN set), release
session.close_entry(LEDGER, LEDGER_IN, MY_ENTRY, T0, RATE, BALANCE_FACTOR)
session.finish(OUT, T0, gpu='T4', name=COMPUTE_NAME,
               balance_start=CU_BALANCE_START,
               extra={'dry_run': DRY, 'step': STEP, 'platform': PLATFORM, 'qwen_cfg': QWEN_CFG})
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
]

if __name__ == "__main__":
    raise SystemExit(main(TARGET, CELLS, metadata=META))
