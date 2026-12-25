"""R3: carrying the fidelity block over the fallback fix, and its CPU re-check (25 Dec 2026)."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from eviground.baselines import sida, sida_carry, wholeimage

AUTHORS = {
    "accuracy": 92.9, "ciou": 0.42693784832954407, "giou": 0.3958,
    "per_class": {"Real": {"accuracy": 0.992}, "Full Synthetic": {"accuracy": 0.998},
                  "Tampered": {"accuracy": 0.863}},
}  # fmt: skip


def _recs():
    rng = np.random.default_rng(0)
    out = []
    for i, (lab, pred) in enumerate([("real", "real"), ("full_synthetic", "generated"),
                                     ("tampered", "edited"), ("tampered", "real")]):  # fmt: skip
        r = {"uid": f"u{i}", "label": lab, "label_pred": pred}
        if lab == "tampered":
            r["mask"] = {"tp": int(rng.integers(10, 50)), "fp": 5, "fn": 7, "tn": 100,
                         "hist_pos": rng.integers(0, 9, 20).tolist(),
                         "hist_neg": rng.integers(0, 9, 20).tolist()}  # fmt: skip
        out.append(r)
    return out


def _saved(recs):
    s = sida_carry.plain(sida_carry.recompute(AUTHORS, recs))
    s["_provenance"] = {
        "code": {"src": "a"},
        "weights": {"sha": "w"},
        "sida_commit": "c",
        "tar": "t",
    }
    s["subset_list_sha256"] = "L"
    return s


def test_the_recheck_is_identical_on_the_blocks_own_inputs():
    recs = _recs()
    out = sida_carry.recheck(_saved(recs), AUTHORS, recs)
    assert out["identical"]
    assert out["setup_pass"] is True


def test_the_recheck_stops_on_any_difference():
    recs = _recs()
    saved = _saved(recs)
    bad = copy.deepcopy(recs)
    bad[2]["mask"]["tp"] += 1
    with pytest.raises(sida_carry.CarryOverError, match="differs"):
        sida_carry.recheck(saved, AUTHORS, bad)
    other = dict(AUTHORS, ciou=0.5)
    with pytest.raises(sida_carry.CarryOverError):
        sida_carry.recheck(saved, other, recs)


def test_carry_over_only_when_everything_but_the_code_hash_matches():
    saved = _saved(_recs())
    man = {"list_sha256": "L", "zip": {"sha256": sida.SIDSET_TEST_ZIP["sha256"]}}
    env = {"python": "3.10.22", "freeze": ["torch==1.13.1", "transformers==4.31.0", "certifi==1"]}
    cur = dict(saved["_provenance"], code={"src": "b"})
    ok = sida_carry.checks(saved, cur, man, env, env)
    assert ok["ok"]
    assert ok["provenance_differs_in"] == ["code"]
    # an unpinned package may differ; a pinned one, python, the weights, the list or the zip may not
    assert sida_carry.checks(saved, cur, man, env, dict(env, freeze=["torch==1.13.1",
                             "transformers==4.31.0", "certifi==2"]))["ok"]  # fmt: skip
    assert not sida_carry.checks(saved, cur, man, env, dict(env, freeze=["torch==2.0.0",
                                 "transformers==4.31.0"]))["ok"]  # fmt: skip
    assert not sida_carry.checks(saved, cur, man, env, dict(env, python="3.10.23"))["ok"]
    assert not sida_carry.checks(saved, dict(cur, weights={"sha": "x"}), man, env, env)["ok"]
    assert not sida_carry.checks(saved, cur, dict(man, list_sha256="M"), env, env)["ok"]
    assert not sida_carry.checks(saved, cur, dict(man, zip={"sha256": "0"}), env, env)["ok"]


def test_read_records_reads_a_log_whatever_its_header(tmp_path):
    log = wholeimage.ImageLog(tmp_path / "x.jsonl", {"provenance": {"code": "old"}})
    log.add({"uid": "a", "label": "real", "label_pred": "real"})
    assert [r["uid"] for r in sida_carry.read_records(tmp_path / "x.jsonl")] == ["a"]
    assert json.loads((tmp_path / "x.jsonl").read_text().splitlines()[0])["header"]
