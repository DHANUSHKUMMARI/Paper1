"""Generator for ``notebooks/46b_stage3b_outcomes.ipynb``: Stage 3b's outcomes on CPU (ANALYSIS_PLAN, 31 Dec 2026,
post hoc): RADAR's and Mesorch's saved records from notebook 46 against ours from notebook 41 (bf16 the main
record, fp32 beside it), pooled and per-image MCC and IoU with paired cluster-bootstrap intervals, per editor,
and the labelled upper bounds. No model is loaded. Change notebook 46b only here, then run
``python tools/notebooks/make_nb46b.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_nb24b import C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/46b_stage3b_outcomes.ipynb"
META = {**METADATA, "colab": {"provenance": []}}

C00 = r"""# 46b · Stage 3b outcomes (CPU): RADAR and Mesorch against ours on the OpenSDID partial fakes

**Plan:** ANALYSIS_PLAN, "31 Dec 2026 — Stage 3b plan" and "1 Jan 2027 — Stage 3b: RADAR scored with its failed check disclosed". **Post hoc.** No model is loaded; it reads notebook 46's records and notebook 41's.

**Budget:** counts against the same **4.5 CU** cap as notebooks 46a, 46c and 46, stopping with 0.4 to spare; it stops at 0.3 at the latest and is estimated at 0.20 CU by balance (about 100 min of CPU: the first run, on 1 Jan 2027, took about 50 min for RADAR's comparisons alone and stopped at its old stop of 0.1 before Mesorch). The files of an earlier run are kept under a new name, not overwritten.

**Runtime: CPU.**

**What it reports, for each system (all at threshold 0.5 unless marked):**
- pooled and per-image MCC and IoU, with ours minus the system and its paired 95% interval (cluster bootstrap, 10,000 resamples, seed 42), against **ours bf16 (the main record)** and **ours fp32**;
- the plan's reading of each comparison (a lead only when the interval is above 0; a system above us with the interval below 0 is reported as beating us). **RADAR (1 Jan 2027):** its gate was changed after it failed, so **no lead over RADAR is claimed** whatever the interval; if it beats us the paper says so. Each RADAR result carries the label "released weights, as run by us" and the failed check;
- the same **without the 5 fidelity images** the gate scored (seen before the rule was changed), and how many images each system leaves with **no pixel at 0.5**;
- the same per editor (descriptive) and the editors where the system is above us;
- the **upper bound**: the best single threshold on the pooled histograms, chosen on these same images. It is labelled as such and never replaces the result at 0.5.

**Balance:** type the balance Colab shows now into `CU_BALANCE_START` (cell 2), or write why in `BALANCE_OVERRIDE` if it is unchanged since the last session.

**How to run:** set the runtime to **CPU** and type the balance in cell 2 **before connecting**, then **Run all** once.

**Results** (send to Claude): `Paper 1/runs/opensdid/stage3b_outcomes.json`, `compute_stage3b_outcomes.json` and the balance after you **disconnect the runtime**."""

C02 = r"""# Cell 2: settings (type CU_BALANCE_START first)
import datetime, json, logging, shutil, sys, tempfile, time
from pathlib import Path
logging.basicConfig(level=logging.INFO, force=True)
from eviground.baselines import fake3b, stage3b
from eviground.data import opensdid, testcache
from eviground.env import get_paths, session_info
from eviground.eval import stage3d
from eviground.utils import session
sys.path.insert(0, REPO)
from reporting import stage3b_outcomes

SEED = 42
STEP = 'Stage 3b outcomes (CPU): RADAR and Mesorch against ours on the OpenSDID partial fakes (plan of 31 Dec 2026)'
CU_BALANCE_START = None        # REQUIRED: the balance Colab shows now
BALANCE_OVERRIDE = ''          # only if the balance really is unchanged since the last session: write why
D_CAP = 4.5                    # notebooks 46a, 46c, 46 and 46b together, by balance (Dhanush, 31 Dec 2026 and 1 Jan 2027)
SPARE_CU = 0.4
OWN_CAP = 0.3                  # this CPU notebook stops here at the latest, by balance (raised from 0.1 by Dhanush, 1 Jan 2027)
BALANCE_FACTOR = 1.48
RATE = session.CU_RATES['cpu']
EST_CU = 0.20                  # by balance: measured 1 Jan 2027, about 50 min of CPU per system (6 paired comparisons, 10,000 resamples each), 2 systems
N_BOOT = 10_000
EXPECTED = {   # notebook 41's files, as notebook 44 verified them
    'scoring_result': '1a5fc5c509f5cc47e20e30032a8d1d70f51eb4f67a92bf5350e7d30625e8241f',
    'ours_bf16': '0da356f7ee35e13a01329fee1acb6f65568ba4433026911d0edc79fb64033ccb',
}


def runtime_start():
    try:
        return time.time() - float(Path('/proc/uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return time.time()


T0 = time.time() if DRY else runtime_start()
info = session_info(cu_per_hour=RATE)
paths = get_paths()
if DRY:
    from eviground.env import Paths
    _dry = Path(tempfile.gettempdir()) / 'eviground_stage3b_dry'
    assert (_dry / 'drive' / 'Paper 1' / 'runs' / 'opensdid' / 'stage3b_scoring.json').is_file(), 'run notebook 46\'s dry run first'
    paths = Paths(root=_dry / 'drive' / 'Paper 1', local_data=_dry / 'data')
    CU_BALANCE_START = 22.60
    EST_CU, N_BOOT = 0.0, 200
paths.ensure()
OUT = paths.runs / 'opensdid'
FROZEN_REPO = Path(REPO) / 'docs' / 'frozen' / 'opensdid_frozen_list.json'
LEDGER = OUT / 'stage3b_sessions.json'
SCORING_46 = OUT / 'stage3b_scoring.json'
SCORING_41 = OUT / f'opensdid_scoring_seed{SEED}.json'
LOGS = {'radar': OUT / 'opensdid_radar.jsonl', 'mesorch': OUT / 'opensdid_mesorch.jsonl'}
OURS = {'ours_bf16': OUT / f'opensdid_ours_bf16_seed{SEED}.jsonl', 'ours_fp32': OUT / f'opensdid_ours_fp32_seed{SEED}.jsonl'}
RESULT = OUT / 'stage3b_outcomes.json'
COMPUTE_NAME = 'compute_stage3b_outcomes.json'
if DRY:   # notebook 41's files for the dry world's partial fakes
    FROZEN_REPO = paths.local_data / 'stage3b' / 'repo_frozen_list.json'
    _sha = fake3b.nb41_world(json.loads(FROZEN_REPO.read_text()), SCORING_41, OURS)
    EXPECTED = {'scoring_result': _sha['result'], 'ours_bf16': _sha['ours_bf16']}
print('commit', info['git_commit'], '| dry run', DRY)"""

C03 = r"""# Cell 3: the budget and the pre-flight
if not DRY:
    assert isinstance(CU_BALANCE_START, (int, float)), 'type the Colab balance into CU_BALANCE_START (cell 2)'
LEDGER_IN = json.loads(LEDGER.read_text())
BALANCE_CHECK = session.check_balance(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_OVERRIDE)
SPEND = session.run_spent(LEDGER_IN['sessions'], CU_BALANCE_START, BALANCE_CHECK['override'])
SPENT = SPEND['spent']
STOP_AT = round(min(OWN_CAP, D_CAP - SPENT - SPARE_CU), 2)
assert EST_CU <= STOP_AT, f'the estimate {EST_CU} CU does not fit: {STOP_AT} CU before the stop (tell Claude)'
DEADLINE = T0 + STOP_AT / (RATE * BALANCE_FACTOR) * 3600
MY_ENTRY = {'notebook': '46b', 'balance_start': CU_BALANCE_START, 'balance_override': BALANCE_CHECK['override'],
            'stop_at': STOP_AT, 'git_commit': info['git_commit'],
            'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
LEDGER_IN['sessions'].append(MY_ENTRY)
LEDGER.write_text(json.dumps(LEDGER_IN, indent=1))
KEPT = []   # an earlier run's result and compute record are renamed, never overwritten
for _f in (RESULT, OUT / COMPUTE_NAME):
    if not DRY and _f.is_file():
        _new = _f.with_name(f"{_f.stem}_before_{MY_ENTRY['utc'][:19].replace(':', '')}.json")
        _f.rename(_new)
        KEPT.append(_new.name)
print('earlier files kept as:', KEPT or 'none')


def check_cap():
    if not DRY and time.time() > DEADLINE:
        raise RuntimeError(f'stop: this CPU notebook reached its stop of {STOP_AT} CU by balance (tell Claude)')


PREFLIGHT = session.preflight(
    {'notebook': '46b Stage 3b outcomes (CPU)', 'result file': RESULT, 'run spent (CU, by balance)': SPENT,
     'spend counted by': SPEND['source'], 'this notebook stops at (CU, by balance)': STOP_AT},
    paths={'notebook 46 result': SCORING_46, 'notebook 41 result': SCORING_41, **LOGS, **OURS},
    est_cu=EST_CU, cu_left=CU_BALANCE_START)"""

C04 = r"""# Cell 4: the inputs, every file checked against the hash its notebook recorded
FROZEN = json.loads(FROZEN_REPO.read_text())
PARTIAL_KEYS = {it['key'] for it in FROZEN['items'] if it['cell'] == opensdid.PARTIAL_FAKE}
S46, S41 = json.loads(SCORING_46.read_text()), json.loads(SCORING_41.read_text())
assert testcache.sha256_file(SCORING_41) == EXPECTED['scoring_result'], 'notebook 41\'s result is not the verified one: stop'
assert S46['inputs']['frozen_list_sha256'] == FROZEN['list_sha256'], 'notebook 46 scored another frozen list: stop'
SEEN = S46['seen_uids']   # the gate's 5 fidelity images (1 Jan 2027: also reported without them)
assert (DRY or len(SEEN) == 5) and SEEN and set(SEEN) <= PARTIAL_KEYS, f'notebook 46 recorded {len(SEEN)} seen images (tell Claude)'
LEAD_ALLOWED = {'radar': False, 'mesorch': True}   # 1 Jan 2027: no lead over RADAR is ever claimed
UNSEEN = len(PARTIAL_KEYS - set(SEEN))             # 1,495 on the real run; the dry world's 2 are both seen
NONE_LEFT = {'images': 0, 'status': 'no partial fake left without the seen images'}


def load(path, recorded, header):
    assert testcache.sha256_file(path) == recorded, f'{path.name} is not the file its notebook recorded: stop'
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    head = lines[0]['header']
    assert all(head[k] == v for k, v in header.items()), f'{path.name}: header {head} (tell Claude)'
    recs = [r for r in lines[1:] if r['uid'] in PARTIAL_KEYS]
    assert len({r['uid'] for r in recs}) == len(recs), f'{path.name}: a partial fake appears twice'
    return recs


RECS = {}
for name, p in OURS.items():
    RECS[name] = load(p, S41['files'][name]['sha256'], {'frozen_list_sha256': FROZEN['list_sha256'], 'system': name})
assert S41['files']['ours_bf16']['sha256'] == EXPECTED['ours_bf16']
for name, p in LOGS.items():
    if name in S46['files']:
        RECS[name] = load(p, S46['files'][name]['sha256'], {'frozen_list_sha256': FROZEN['list_sha256'], 'system': name,
                                                             'threshold': stage3b.THRESHOLD})
COMPLETE = {n: len(RECS.get(n, [])) == len(PARTIAL_KEYS) for n in (*OURS, *LOGS)}
assert COMPLETE['ours_bf16'] and COMPLETE['ours_fp32'], f'ours is not complete: {COMPLETE}'
print({n: len(r) for n, r in RECS.items()}, '| complete:', COMPLETE, '| notebook 46 status:', S46['status'])"""

C05 = r"""# Cell 5: the outcomes (a system with fewer than all partial fakes is reported as incomplete; nothing is scored here)
OUTCOMES, PROBLEMS = {}, []
try:
    for name in LOGS:
        if name not in RECS:
            OUTCOMES[name] = {'status': f"not scored: {S46['status'][name]}"}
            continue
        recs = RECS[name]
        check_cap()
        lead = LEAD_ALLOWED[name]
        out = {'status': 'complete' if COMPLETE[name] else f'incomplete: {len(recs)} of {len(PARTIAL_KEYS)} partial fakes',
               'label': stage3b.RADAR_DISCLOSURE if name == 'radar' else 'Mesorch, released weights, as run by us',
               'lead_claimable': lead, 'at_0.5': stage3b_outcomes.system(recs),
               'at_0.5_without_seen': stage3b_outcomes.system(stage3b_outcomes.without(recs, SEEN)) if UNSEEN else NONE_LEFT,
               'upper_bound': stage3b.upper_bound(recs)}
        for ours in OURS:
            check_cap()
            out[f'vs_{ours}'] = stage3b_outcomes.paired(RECS[ours], recs, n_boot=N_BOOT, seed=SEED, lead_allowed=lead)
            check_cap()
            out[f'without_seen_vs_{ours}'] = stage3b_outcomes.paired(
                stage3b_outcomes.without(RECS[ours], SEEN), stage3b_outcomes.without(recs, SEEN),
                n_boot=N_BOOT, seed=SEED, lead_allowed=lead) if UNSEEN else NONE_LEFT
            check_cap()
            out[f'per_editor_vs_{ours}'] = by = stage3b_outcomes.per_editor(RECS[ours], recs, n_boot=N_BOOT, seed=SEED,
                                                                            lead_allowed=lead)
            out[f'editors_above_us_vs_{ours}'] = stage3b_outcomes.editors_above_us(by)
        OUTCOMES[name] = out
        d = out['vs_ours_bf16']['pooled_mcc']
        print(f"{name}: pooled MCC {d['other']:.4f} (ours bf16 {d['ours']:.4f}); ours minus {name} "
              f"{d['difference']['estimate']:+.4f} [{d['difference']['lo']:+.4f}, {d['difference']['hi']:+.4f}] -> "
              f"{out['vs_ours_bf16']['verdict']} | {out['upper_bound']['label']}: {out['upper_bound']['pooled_mcc']:.4f} | "
              f"no pixel at 0.5: {out['at_0.5']['images_no_pixel_at_0.5']} images | without the 5 seen: "
              f"{out['without_seen_vs_ours_bf16']['pooled_mcc']['difference']['estimate'] if UNSEEN else 'none left'}")
except Exception as e:   # recorded: the compute record and the release still happen
    PROBLEMS.append(f'{type(e).__name__}: {e}')
OURS_ALONE = {n: stage3b_outcomes.system(RECS[n]) for n in OURS}"""

C06 = r"""# Cell 6: the result, the compute record and the release (always reached), then the dry-run checks
RESULT.write_text(json.dumps({
    'step': STEP, 'dry_run': DRY, 'seed': SEED, 'n_boot': N_BOOT, 'post_hoc': True, 'problems': PROBLEMS, 'earlier_files_kept': KEPT,
    'main_record': 'ours_bf16', 'threshold': stage3b.THRESHOLD, 'upper_bound_rule': stage3b.UPPER_BOUND_LABEL,
    'seen_uids': SEEN, 'radar_gate': S46.get('gate'),
    'inputs': {'frozen_list_sha256': FROZEN['list_sha256'], 'scoring_46_sha256': testcache.sha256_file(SCORING_46),
               'scoring_41_sha256': testcache.sha256_file(SCORING_41),
               'files': {n: {'file': p.name, 'sha256': testcache.sha256_file(p)} for n, p in {**OURS, **LOGS}.items() if p.is_file()}},
    'complete': COMPLETE, 'ours': OURS_ALONE, 'outcomes': OUTCOMES, 'session': info,
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}, indent=1, default=str))
print('saved', RESULT.name, '| problems:', PROBLEMS or 'none')
try:   # the release below is reached even if the record or the Drive flush fails
    COMPUTE = session.finish(OUT, T0, gpu='cpu', name=COMPUTE_NAME, balance_start=CU_BALANCE_START,
                             extra={'git_commit': info['git_commit'], 'est_cu': EST_CU, 'd_cap_cu': D_CAP, 'own_cap_cu': OWN_CAP,
                                    'spent_before_cu': SPENT, 'spend': SPEND, 'stop_at_cu': STOP_AT,
                                    'balance_factor': BALANCE_FACTOR, 'result_sha256': testcache.sha256_file(RESULT)})
    session.close_entry(LEDGER, LEDGER_IN, MY_ENTRY, T0, RATE, BALANCE_FACTOR)
    if not DRY:
        from google.colab import drive as _drive
        _drive.flush_and_unmount()
except Exception as e:
    COMPUTE = None
    print(f'compute record or Drive flush failed: {type(e).__name__}: {e} (tell Claude)')
RELEASED = session.release(DRY)
if DRY:
    _r = json.loads(RESULT.read_text())
    assert not _r['problems'], _r['problems']
    for name in LOGS:
        o = _r['outcomes'][name]
        assert o['status'] == 'complete' and o['upper_bound']['label'].startswith('upper bound')
        assert {'vs_ours_bf16', 'vs_ours_fp32', 'per_editor_vs_ours_bf16', 'without_seen_vs_ours_bf16'} <= set(o)
        assert o['without_seen_vs_ours_bf16']['images'] == o['vs_ours_bf16']['images'] - len(SEEN) == UNSEEN
        assert 'images_no_pixel_at_0.5' in o['at_0.5'] and o['lead_claimable'] is (name != 'radar')
        assert set(o['per_editor_vs_ours_bf16']) == {'flux', 'sd15'}
    assert not _r['outcomes']['radar']['vs_ours_bf16']['verdict'].startswith('our lead')
    print('dry run: all checks passed')
print('Now disconnect the runtime, then read the balance.')"""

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
