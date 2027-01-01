"""The full-fp32 detection run (ANALYSIS_PLAN, 31 Dec 2026): lists, estimates, guard helpers and the
paired analysis with the lead rule (notebooks 45a, 45 and 45b)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from eviground.eval import fp32det, precision
from reporting import baselines as bl
from reporting import fp32_detection as fd
from reporting import stats

GENS = ("adm", "sd14", "wukong")


def _rows(n_per_cell=20, seed=0, head="detection", version="raw", acc=0.7, drop=()):
    """CSV-like rows: n_per_cell real and generated images per generator."""
    rng = np.random.default_rng(seed)
    out = []
    for g in GENS:
        for lab in ("real", "generated"):
            for k in range(n_per_cell):
                uid = f"genimage/{g}/{lab}/{k}.png"
                if uid in drop:
                    continue
                right = rng.random() < acc
                fake = lab == "generated"
                p_real = 0.2 if right == fake else 0.8
                out.append(
                    {
                        "uid": uid,
                        "head": head,
                        "version": version,
                        "generator": g,
                        "label": lab,
                        "p_real": str(p_real),
                        "p_edited": "0.1",
                        "label_pred": "real" if p_real >= 0.5 else "generated",
                    }
                )
    return out


def _data(seed=0):
    a = fd.aligned(
        {"a": (_rows(seed=seed), "detection"), "b": (_rows(seed=seed + 1, acc=0.6), "detection")},
        "raw",
    )
    return a


def test_draws_are_the_stats_module_draws():
    strata = [f"{g}|{i % 2}" for i, g in enumerate(np.repeat(GENS, 10))]
    rng = np.random.default_rng(42)
    ours = list(fd.draws(strata, n_boot=5, seed=42))
    for d in ours:
        assert np.array_equal(d, stats.resample_indices(len(strata), rng, strata))


def test_paired_mean_accuracy_equals_paired_bootstrap_diff():
    d = _data()
    res = fd.bootstrap(d, {"a-b": ("a", "b")}, n_boot=300)
    strata = [f"{g}|{f}" for g, f in zip(d["generator"], d["fake"], strict=True)]
    n = d["uid"].size
    ref = stats.paired_bootstrap_diff(
        bl.group_mean_stat(d["correct"]["a"], d["generator"]),
        bl.group_mean_stat(d["correct"]["b"], d["generator"]),
        n,
        strata=strata,
        n_boot=300,
    )
    got = res["differences"]["a-b"]["mean_acc"]
    for k in ("estimate", "lo", "hi"):
        assert got[k] == pytest.approx(ref[k], abs=1e-12)
    ci = stats.bootstrap_ci(
        bl.group_mean_stat(d["correct"]["a"], d["generator"]), n, strata=strata, n_boot=300
    )
    assert res["systems"]["a"]["mean_acc"]["lo"] == pytest.approx(ci["lo"], abs=1e-12)


def test_generated_recall_and_per_generator_match_their_own_statistics():
    d = _data(3)
    res = fd.bootstrap(d, {"a-b": ("a", "b")}, n_boot=200)
    strata = [f"{g}|{f}" for g, f in zip(d["generator"], d["fake"], strict=True)]
    fake, gen = d["fake"], d["generator"]

    def recall(c):
        return lambda idx: float(c[idx][fake[idx]].mean())

    def acc_of(c, g):
        return lambda idx: float(c[idx][gen[idx] == g].mean())

    ca, cb = d["correct"]["a"], d["correct"]["b"]
    n = d["uid"].size
    r = stats.paired_bootstrap_diff(recall(ca), recall(cb), n, strata=strata, n_boot=200)
    assert res["differences"]["a-b"]["generated_recall"]["lo"] == pytest.approx(r["lo"], abs=1e-12)
    r = stats.paired_bootstrap_diff(
        acc_of(ca, "sd14"), acc_of(cb, "sd14"), n, strata=strata, n_boot=200
    )
    assert res["differences"]["a-b"]["acc/sd14"]["hi"] == pytest.approx(r["hi"], abs=1e-12)


def test_reading_follows_the_rule_in_both_precisions():
    up, down, zero = {"lo": 0.01, "hi": 0.05}, {"lo": -0.05, "hi": -0.01}, {"lo": -0.01, "hi": 0.02}
    assert fd.reading(up, up).startswith("lead")
    assert fd.reading(down, down).startswith("deficit")
    assert fd.reading(up, zero) == "no lead claimed: depends on the precision"
    assert fd.reading(zero, down) == "no lead claimed: depends on the precision"
    assert fd.reading(up, down) == "no lead claimed: depends on the precision"
    assert fd.reading(zero, zero).endswith("includes 0 in both precisions")


def test_aligned_refuses_other_images_or_labels():
    with pytest.raises(ValueError, match="not the same images"):
        fd.aligned(
            {
                "a": (_rows(), "detection"),
                "b": (_rows(drop={"genimage/adm/real/0.png"}), "detection"),
            },
            "raw",
        )
    other = [
        {**r, "label": "real"} if r["uid"] == "genimage/adm/generated/0.png" else r for r in _rows()
    ]
    with pytest.raises(ValueError, match="generator or label"):
        fd.aligned({"a": (_rows(), "detection"), "b": (other, "detection")}, "raw")


def test_analyse_gives_both_precisions_side_by_side():
    def src(seed):
        det = _rows(seed=seed) + _rows(seed=seed + 1, head="detection_probe")
        return det + [{**r, "version": "harmonized"} for r in det]

    def base(name, seed):
        rows = _rows(seed=seed, head=name, acc=0.5)
        return rows + [{**r, "version": "harmonized"} for r in rows]

    rows = {
        v: {"bf16": src(0), "fp32": src(5), "npr": base("npr", 9), "aide": base("aide", 11)}
        for v in ("raw", "harmonized")
    }
    res = fd.analyse(rows, n_boot=100)
    assert set(res) == {"raw", "harmonized"}
    lead = res["raw"]["lead"]["npr"]
    assert (
        set(lead["mean_acc"]) == {"bf16", "fp32", "reading"} and lead["real_acc"]["reading"] is None
    )
    assert {"acc/adm", "generated_recall"} <= set(lead)
    assert "detection_fp32-detection_bf16" in res["raw"]["differences"]
    assert len(fd.table(res)) == 4


def test_confirmation_list_is_ranks_33_to_157_per_cell():
    rows = [
        {"uid": f"g{g}/{lab}/{k}", "generator": f"g{g}", "label": lab}
        for g in range(8)
        for lab in ("real", "generated")
        for k in range(200)
    ]
    conf = fp32det.confirm_uids(rows)
    first = set(precision.p1_sample(rows, 32))
    assert len(conf) == 16 * 125 and conf == sorted(conf) and not set(conf) & first
    assert set(precision.p1_sample(rows, 157)) == set(conf) | first


def test_estimate_is_the_plans():
    e = fp32det.estimate({"raw": 20_000, "harmonized": 10_000}, 2.74, 1.48)
    assert (e["minutes"], e["by_rate"], e["by_balance"]) == (73.7, 3.37, 4.98)
    c = fp32det.estimate({"confirm": 4_000}, 2.74, 1.48)
    assert (c["minutes"], c["by_rate"], c["by_balance"]) == (17.7, 0.81, 1.2)


def test_consistency_and_confirmation():
    stored = [
        {"uid": "a", "probs": {"real": 0.9, "edited": 0.05}, "label_pred": "real"},
        {"uid": "b", "probs": {"real": 0.2, "edited": 0.1}, "label_pred": "generated"},
    ]
    new = [
        {"uid": "a", "p_real": 0.905, "p_edited": 0.05, "label_pred": "real"},
        {"uid": "b", "p_real": 0.6, "p_edited": 0.1, "label_pred": "real"},
        {"uid": "c", "p_real": 0.1, "p_edited": 0.1, "label_pred": "generated"},
    ]
    c = fp32det.consistency(new, stored)
    assert c["verdicts_changed"] == 1 and c["max_abs_p_real_diff"] == pytest.approx(0.4)
    with pytest.raises(ValueError):
        fp32det.consistency(new[:1], stored)
    ref = [
        {"uid": u, "generator": "adm", "label": lab, "p_real": p, "label_pred": "x"}
        for u, lab, p in (("a", "real", 0.9), ("b", "generated", 0.2), ("c", "generated", 0.3))
    ]
    same = fp32det.confirmation({"detection": ref}, {"detection": ref})
    assert same["verdict"]["pass"]
    worse = [{**r, "p_real": 0.9} for r in ref]
    assert not fp32det.confirmation({"detection": worse}, {"detection": ref})["verdict"]["pass"]


def test_tf32_flags_are_the_defaults_or_refused(monkeypatch):
    assert fp32det.check_tf32() == fp32det.TF32_DEFAULTS
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    with pytest.raises(RuntimeError, match="TF32"):
        fp32det.check_tf32()


def test_notebooks_45_check_the_plans_hashes_and_runtimes(monkeypatch):
    import json
    import re
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo / "tools" / "notebooks"))
    import make_nb45
    import make_nb45a
    import make_nb45b

    plan = (repo / "docs" / "ANALYSIS_PLAN.md").read_text()
    block = make_nb45a.C02[make_nb45a.C02.index("EXPECTED = {") :]
    hashes = dict(re.findall(r"'(\w+)': '([0-9a-f]{64})'", block[: block.index("}")]))
    assert len(hashes) == 16
    extra = re.findall(r"(?:P1_TAR_SHA|P1_LIST_SHA) = '([0-9a-f]{64})'", make_nb45a.C02)
    for sha in [*hashes.values(), *extra, fp32det.CONFIRM_SHA256, fp32det.P512_SHA256]:
        assert sha[:12] in plan, sha  # each verified hash is cited in the plan
    assert fp32det.CONFIRM_SHA256 in plan
    for mod in (make_nb45a, make_nb45b):  # CPU runtimes
        meta = json.loads((repo / mod.TARGET).read_text())["metadata"]
        assert "accelerator" not in meta and "gpuType" not in json.dumps(meta)
    meta = json.loads((repo / make_nb45.TARGET).read_text())["metadata"]
    assert meta["colab"]["gpuType"] == "L4" and "session.gpu_type(GPU) == 'L4'" in make_nb45.C03
    for mod in (make_nb45, make_nb45a, make_nb45b):
        cell = mod.C02
        assert (
            "D_CAP = 5.5 " in cell and "SPARE_CU = 0.4" in cell and "BALANCE_FACTOR = 1.48" in cell
        )


def test_check_balance_stops_a_repeated_balance_unless_overridden():
    from eviground.utils import session

    assert session.check_balance([], 26.46)["previous_balance"] is None
    led = [{"notebook": "45a", "balance_start": 26.46}, {"notebook": "45", "balance_start": 26.0}]
    assert session.check_balance(led, 25.1) == {"previous_balance": 26.0, "override": None}
    for typed in (26.0, 26.46):
        with pytest.raises(RuntimeError, match="BALANCE_OVERRIDE"):
            session.check_balance(led, typed)
        with pytest.raises(RuntimeError):
            session.check_balance(led, typed, "   ")
    ok = session.check_balance(led, 26.0, "display had not updated")
    assert ok["override"] == "display had not updated"


def test_run_spent_counts_by_rate_under_an_override(tmp_path):
    import json

    from eviground.utils import session

    assert session.run_spent([], 26.0)["spent"] == 0.0
    led = [{"notebook": "45a", "balance_start": 26.46, "cu_est_balance": 0.05},
           {"notebook": "45", "balance_start": 26.40, "stop_at": 4.9}]  # fmt: skip
    assert session.run_spent(led, 25.0, excluded=0.1) == {
        "spent": 1.36, "by_balance": 1.36, "by_rate": None, "source": "balance"}  # fmt: skip
    # the display had not moved: by balance 0.06 looks spent; by rate the unfinished
    # session counts its whole allowance
    r = session.run_spent(led, 26.40, "display had not updated")
    assert (r["spent"], r["by_balance"], r["by_rate"]) == (4.95, 0.06, 4.95)
    # units bought: the balance went up; the rate count still holds the stop
    assert session.run_spent(led, 126.4, "bought 100 units")["spent"] == 4.95
    with pytest.raises(RuntimeError, match="cannot be counted by rate"):
        session.run_spent([{"notebook": "old", "balance_start": 26.0}], 26.0, "lag")
    data = {"sessions": [dict(led[0])]}
    ledger = tmp_path / "led.json"
    t0 = __import__("time").time() - 3600
    entry = session.close_entry(ledger, data, data["sessions"][0], t0, 2.74, 1.48)
    assert entry["cu_est_balance"] == pytest.approx(4.055, abs=0.01)
    saved = json.loads(ledger.read_text())["sessions"][0]
    assert saved["cu_est_balance"] == entry["cu_est_balance"]
