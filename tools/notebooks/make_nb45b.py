"""Generator for ``notebooks/45b_fp32_detection_analysis.ipynb``: the analysis of the full-fp32 detection run on a
CPU runtime (ANALYSIS_PLAN, 31 Dec 2026; post hoc). The detection model and its probe in bf16 and fp32 against NPR
and AIDE on P1 raw and harmonized, with paired intervals and Dhanush's lead rule; the check against notebook 39's
fp32 record; the confirmation of the view fix. Inside the run's 5.5 CU by balance (Dhanush, 31 Dec 2026).
Change notebook 45b only here, then run ``python tools/notebooks/make_nb45b.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01  # noqa: E402  (clone / install)
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/45b_fp32_detection_analysis.ipynb"

C00 = r"""# 45b · Full-fp32 detection run: the analysis (CPU runtime)

**Run on a CPU runtime** (0.08 CU/h), after notebook 45 has finished its main pass. It refuses a GPU runtime.

**Fixed before the run** (ANALYSIS_PLAN, 31 Dec 2026; post hoc; the bf16 record stays the main record):
- **Systems:** the detection model and its CLIP probe in bf16 (the record) and in full fp32 (notebook 45), against NPR and AIDE (their saved scores).
- **Sets:** P1 raw (20,000 images) and P1 harmonized (10,000 harmonized generated images and the 10,000 raw real ones).
- **Metrics:** mean accuracy, each generator's accuracy, generated recall and real accuracy (descriptive). Each comes with a 95% percentile bootstrap interval (10,000 resamples, seed 42, stratified by generator × label); every difference is paired on the same draws.
- **Lead rule (Dhanush):** a detection lead over NPR or AIDE is claimed only if the paired interval is above 0 in **both** bf16 and fp32. Chameleon and the unified model are not covered, so no lead is claimed there.
- **Also:** notebook 45's fp32 records on notebook 39's 512 images against notebook 39's fp32 record; the confirmation of the view fix on 2,000 images (PASS if within 0.01 of the bf16 record for both models), if notebook 45 ran it.

**Cap:** inside the run's 5.5 CU by balance; own cap 0.1, estimate 0.03 (about 15 minutes).

**Before connecting:** type `CU_BALANCE_START` (and `EXCLUDED_CU` if another notebook ran since notebook 45a) in cell 2 and set the CPU runtime type, then press Run all at once.

**Results** (send to Claude): `Paper 1/runs/checkpoints/fp32_detection_analysis_seed42.json`, `compute_fp32_detection_analysis.json`, then the balance."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
import datetime, json, sys, tempfile, time
from pathlib import Path
import torch
from eviground.data import testcache
from eviground.env import get_paths, session_info
from eviground.eval import fp32det, precision
from eviground.utils import session
sys.path.insert(0, REPO)
from reporting import fp32_detection, registry, stats

SEED = 42
STEP = 'Full-fp32 detection run: the analysis (post hoc; ANALYSIS_PLAN 31 Dec 2026)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
BALANCE_OVERRIDE = ''           # leave empty; only if the balance really is unchanged since the last session (display lag, units bought): write why
EXCLUDED_CU = 0.0              # CU used by other notebooks since notebook 45a ran (tell Claude)
D_CAP = 5.5                    # notebooks 45a, 45 and 45b together, by balance (Dhanush, 31 Dec 2026)
SPARE_CU = 0.4
OWN_CAP = 0.1                  # this notebook, by balance
BALANCE_FACTOR = 1.48
RATE = session.CU_RATES['cpu']
EST_CU = 0.03                  # by balance: about 15 min
N_BOOT = stats.N_BOOT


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
if DRY:   # notebook 45's dry outputs, in the same folder (CI runs 45a and 45 first)
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_fp32det_dry'
    assert (_dry / 'dry_expected.json').is_file(), 'run notebooks 45a and 45 dry first'
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START, EST_CU, N_BOOT = 26.44, 0.0, 200
paths.ensure()
CK = paths.runs / 'checkpoints'
PHASE_C = paths.runs / 'phase_c'
GATE = CK / f'fp32_detection_gate_seed{SEED}.json'
LEDGER = CK / 'fp32_detection_sessions.json'
RESULT45 = CK / f'fp32_detection_seed{SEED}.json'
CONFIRM_FILE = CK / f'fp32_confirm_records_seed{SEED}.json'
PRECISION_FILE = CK / f'precision_check_seed{SEED}.json'
CSVS = {'bf16_detection_csv': PHASE_C / f'p1_detection_seed{SEED}.csv', 'bf16_unified_csv': PHASE_C / f'p1_unified_s{SEED}_seed{SEED}.csv',
        'npr_raw_csv': PHASE_C / 'r1_p1r_npr.csv', 'aide_raw_csv': PHASE_C / 'r1_p1r_aide.csv',
        'npr_harmonized_csv': PHASE_C / 't1b_p1h_npr.csv', 'aide_harmonized_csv': PHASE_C / 't1b_p1h_aide.csv'}
FP32_CSV = PHASE_C / f'p1_detection_fp32_seed{SEED}.csv'
ANALYSIS = CK / f'fp32_detection_analysis_seed{SEED}.json'
COMPUTE_NAME = 'compute_fp32_detection_analysis.json'
GPU = info.get('gpu_name')
if not DRY:
    assert not torch.cuda.is_available(), 'run on a CPU runtime (Runtime -> Change runtime type -> CPU)'
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
LEDGER_IN = json.loads(LEDGER.read_text())
BALANCE_CHECK = session.check_balance(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_OVERRIDE)
SPEND = session.run_spent(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_CHECK['override'], EXCLUDED_CU)
SPENT = SPEND['spent']   # by balance (by rate under an override)
STOP_AT = round(min(OWN_CAP, D_CAP - SPENT - SPARE_CU), 2)
assert EST_CU <= STOP_AT, f'the estimate {EST_CU} CU does not fit: {STOP_AT} CU before the stop (tell Claude)'
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
MY_ENTRY = {'notebook': '45b', 'balance_start': CU_BALANCE_START, 'excluded_cu': EXCLUDED_CU,
            'balance_override': BALANCE_CHECK['override'], 'stop_at': STOP_AT, 'git_commit': info['git_commit'],
            'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
LEDGER_IN['sessions'].append(MY_ENTRY)
LEDGER.write_text(json.dumps(LEDGER_IN, indent=1))


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'stop: the cap of this notebook ({STOP_AT} CU by balance) is reached; tell Claude')


print('commit', info['git_commit'], '| run spent', SPENT, '| stops at', STOP_AT, since_start())"""

C03 = r"""# Cell 3: the inputs (notebook 45a's gate, notebook 45's result and CSV, every file against them)
G = json.loads(GATE.read_text())
R = json.loads(RESULT45.read_text())
assert G['pass'] and G['dry_run'] == DRY and R['dry_run'] == DRY, 'notebook 45a\'s gate or notebook 45\'s result is missing or not this run\'s'
assert R['main']['status'] == 'done', f"notebook 45's main pass has not finished: {R['main']['status']} (run it again first)"
assert R['inputs']['gate_sha256'] == testcache.sha256_file(GATE), 'notebook 45 ran with another gate file: stop'
SHA = {k: testcache.sha256_file(p) for k, p in CSVS.items()}
for k, v in SHA.items():
    assert v == G['inputs_sha256'][k], f'{k} changed since notebook 45a checked it: stop'
assert testcache.sha256_file(PRECISION_FILE) == G['inputs_sha256']['precision_check'], 'notebook 39\'s result changed: stop'
SHA['fp32_detection_csv'] = testcache.sha256_file(FP32_CSV)
assert SHA['fp32_detection_csv'] == R['main']['csv_sha256'], 'the fp32 CSV is not notebook 45\'s: stop'
ROWS = {k: registry.read_csv(p) for k, p in CSVS.items()}
FP32_ROWS = registry.read_csv(FP32_CSV)
CONF_DONE = R['confirmation']['status'] == 'done'
if CONF_DONE:
    SHA['confirm_records'] = testcache.sha256_file(CONFIRM_FILE)
    assert SHA['confirm_records'] == R['confirmation']['records_sha256'], 'the confirmation records are not notebook 45\'s: stop'
print('inputs verified:', {k: v[:12] for k, v in SHA.items()}, '| confirmation', R['confirmation']['status'], since_start())"""

C04 = r"""# Cell 4: the detection model and its probe in bf16 and fp32 against NPR and AIDE (paired, the lead rule)
check_cap()
t = time.time()
RES = fp32_detection.analyse({v: {'bf16': ROWS['bf16_detection_csv'], 'fp32': FP32_ROWS,
                                  'npr': ROWS[f'npr_{v}_csv'], 'aide': ROWS[f'aide_{v}_csv']} for v in ('raw', 'harmonized')},
                             n_boot=N_BOOT, seed=SEED)
BOOT_MIN = round((time.time() - t) / 60, 2)


def _f(d):
    return f"{d['estimate']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"


for v, res in RES.items():
    print(f'\n== P1 {v} ({res["images"]} images) ==')
    for s in ('detection_bf16', 'detection_fp32', 'probe_bf16', 'probe_fp32', 'npr', 'aide'):
        m = res['systems'][s]
        print(f"{s:15} mean acc {m['mean_acc']['estimate']:.4f} | generated recall {m['generated_recall']['estimate']:.4f}"
              f" | real acc {m['real_acc']['estimate']:.4f}")
    for b in fp32_detection.BASELINES:
        for metric in ('mean_acc', 'generated_recall'):
            r = res['lead'][b][metric]
            print(f'detection - {b:4} {metric:16} bf16 {_f(r["bf16"])} | fp32 {_f(r["fp32"])} | {r["reading"]}')
    for b in fp32_detection.BASELINES:
        leads = [m for m, r in res['lead'][b].items() if r['reading'] and r['reading'].startswith('lead')]
        print(f'leads over {b} in both precisions:', leads or 'none')
print('\nbootstrap:', BOOT_MIN, 'min', since_start())"""

C05 = r"""# Cell 5: notebook 45's fp32 records on notebook 39's 512 images against notebook 39's fp32 record; the confirmation
PREC = json.loads(PRECISION_FILE.read_text())
CONSISTENCY = fp32det.consistency(fp32det.csv_records(FP32_ROWS, 'detection', 'raw'), PREC['records']['detection/p1/fp32'])
print('fp32 against notebook 39 (512):', {k: v for k, v in CONSISTENCY.items() if k != 'changed'})
if CONF_DONE:
    _new = json.loads(CONFIRM_FILE.read_text())['records']
    _bf16 = {mk: fp32det.csv_records(ROWS[f'bf16_{mk}_csv'], head, 'raw') for mk, head in fp32det.CONFIRM_HEADS.items()}
    CONFIRMATION = fp32det.confirmation(_new, _bf16)
    for mk, s in CONFIRMATION['summary'].items():
        k, b = s[precision.KEY_SETTING], s['bf16_views_bf16_net']
        print(f"{mk:9} key setting {k['p1_mean_acc']:.4f} against bf16 {b['p1_mean_acc']:.4f} | generated recall "
              f"{k['generated_recall']:.4f} against {b['generated_recall']:.4f} | changed {k['verdicts_changed_vs_bf16']}")
    print('confirmation of the view fix:', 'PASS' if CONFIRMATION['verdict']['pass'] else 'FAIL',
          CONFIRMATION['verdict']['key_minus_bf16'])
else:
    CONFIRMATION = {'status': R['confirmation']['status']}
    print('confirmation:', CONFIRMATION['status'])
print(since_start())"""

C06 = r"""# Cell 6: the analysis file, the compute record and the release; then the dry-run checks
ANALYSIS.write_text(json.dumps({
    'step': STEP, 'dry_run': DRY, 'seed': SEED, 'post_hoc': True, 'main_record': 'bf16 (unchanged)',
    'inputs_sha256': SHA, 'gate_sha256': R['inputs']['gate_sha256'], 'result45_sha256': testcache.sha256_file(RESULT45),
    'precision': R['precision'], 'lead_rule': ('a lead of the detection model over NPR or AIDE is claimed only if the paired '
                                               '95% interval is above 0 in both bf16 and fp32 (Dhanush, 31 Dec 2026)'),
    'not_covered': 'Chameleon and the unified model: no fp32 detection pass, no lead claimed',
    'p1': RES, 'table_mean_acc': fp32_detection.table(RES), 'consistency_512': CONSISTENCY, 'confirmation': CONFIRMATION,
    'minutes_bootstrap': BOOT_MIN, 'session': info,
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}, indent=1, default=str))
COMPUTE = session.finish(CK, T0, gpu=GPU or 'cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                         extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'd_cap_cu': D_CAP, 'own_cap_cu': OWN_CAP,
                                'spent_before_cu': SPENT, 'stop_at_cu': STOP_AT, 'balance_factor': BALANCE_FACTOR,
                                'analysis_sha256': testcache.sha256_file(ANALYSIS)})
session.close_entry(LEDGER, LEDGER_IN, MY_ENTRY, T0, RATE, BALANCE_FACTOR)
print('saved', ANALYSIS.name, since_start())
if DRY:
    _a = json.loads(ANALYSIS.read_text())
    assert set(_a['p1']) == {'raw', 'harmonized'} and len(_a['table_mean_acc']) == 4
    assert _a['consistency_512']['images'] == len(PREC['records']['detection/p1/fp32'])
    assert _a['confirmation']['verdict']['rule'].startswith('|key - bf16|')
    _r = _a['p1']['raw']['differences']['detection_fp32-detection_bf16']['mean_acc']
    assert _r['lo'] <= _r['estimate'] <= _r['hi'], _r
    print('dry run: all checks passed')
if not DRY:
    from google.colab import drive as _drive
    _drive.flush_and_unmount()
print('Now disconnect the runtime, then read the balance.')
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
    sys.exit(main(TARGET, CELLS, metadata=METADATA))
