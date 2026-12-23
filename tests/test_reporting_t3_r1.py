"""Post-hoc runs of 23 Dec 2026: T3 (reporting/ablation2_trace.py) and R1
(reporting/baselines_raw.py) on fake Phase C folders."""

import hashlib
import json

import numpy as np
import pytest

from reporting import ablation2 as a2
from reporting import ablation2_trace as a2t
from reporting import baselines as bl
from reporting import baselines_raw as br
from reporting import phase_c_stats as pcs
from reporting import registry, stats, tables
from tests.test_reporting_ablation2 import BOOT, _csv, _headline, _p1, _pix
from tests.test_reporting_ablation2 import world as world  # noqa: F401
from tests.test_reporting_p2rest import SIZES, _dev_file


# ---- T3: the trace-only arm ----------------------------------------------------------------
def _write_trace(folder, kind, rows):
    fname = f"{a2t.ARM.blocks[kind]}_seed42.csv"
    _csv(folder / fname, rows)
    prov = {"code": {"src": "b" * 40}, "hardware_label": "L4 bf16", "tars": {"p1_subset": "t1",
            "p2": "t2", "p3_brgen": "t3"}, "checkpoint": "t" * 64, "config": "c" * 64,
            "full_model": {kind: {"checkpoint": "ck" * 32,
                                  "tar": {"p1": "t1", "p2": "t2", "p3": "t3"}[kind]}}}  # fmt: skip
    if kind == "p1":  # the block's table is keyed by the arm's own tag
        d = pcs.p1_rows(rows, a2t.TAG, "raw")
        acc = stats.mean_over_groups(d["correct"], d["generator"])(np.arange(d["uid"].size))
        head = {"table": {a2t.TAG: {"raw": {"mean_acc": acc}}}}
    else:
        head = _headline(kind, rows)
    block = {"_provenance": prov, "csv": fname, "csv_sha256": registry.sha256(folder / fname),
             **head}  # fmt: skip
    (folder / f"block_{a2t.ARM.blocks[kind]}.json").write_text(json.dumps(block))


@pytest.fixture
def t3world(world):
    folder, main = world
    rng = np.random.default_rng(1)
    rows = {"p1": _p1(a2t.TAG, rng, 0.1), "p2": _pix("p2", rng, 25), "p3": _pix("p3", rng, 5)}
    for k, r in rows.items():
        _write_trace(folder, k, r)
    return folder, main, _dev_file(folder)


def test_t3_family_on_the_rest(t3world):
    folder, main, ck = t3world
    out = a2t.run(folder, main, ck, expected=None, sizes=SIZES, **BOOT)
    fam = out["result"]["family"]
    assert [c["id"] for c in fam] == [c[0] for c in a2.FAMILY]
    assert [c["n"] for c in fam] == [60, 32, 32, 26, 26]  # P2: the 32 outside the dev list
    assert [c["two_sd"] for c in fam] == [a2t.TWO_SD[c[0]] for c in a2.FAMILY]
    holm = stats.holm([c["p"] for c in fam])
    assert [c["p_holm"] for c in fam] == holm
    assert fam[1]["verdict"] == a2.REAL


def test_t3_secondary_is_all_p2_without_verdict(t3world):
    folder, main, ck = t3world
    sec = a2t.run(folder, main, ck, expected=None, sizes=SIZES, **BOOT)["secondary"]
    assert [c["n"] for c in sec["comparisons"]] == [40, 40]
    assert all("verdict" not in c for c in sec["comparisons"])
    assert all("two_sd" not in c for c in sec["comparisons"])


def test_t3_p2_rest_differs_from_all(t3world):
    folder, main, ck = t3world
    out = a2t.run(folder, main, ck, expected=None, sizes=SIZES, **BOOT)
    rest = out["result"]["family"][1]["full"]
    every = out["secondary"]["comparisons"][0]["full"]
    assert rest != every


def test_t3_two_sd_values():
    assert a2t.TWO_SD["p2_iou"] == pytest.approx(0.00450314567)
    assert a2t.TWO_SD["p2_f1"] == pytest.approx(0.00389320784)
    assert a2t.TWO_SD["p1_mean_acc"] == a2.TWO_SD["p1_mean_acc"]


def test_t3_pending_without_a_block(t3world):
    folder, main, ck = t3world
    (folder / f"block_{a2t.ARM.blocks['p3']}.json").unlink()
    out = a2t.run(folder, main, ck, expected=None, sizes=SIZES, **BOOT)
    assert registry.is_pending(out["result"])
    assert registry.is_pending(out["secondary"])


def test_t3_pending_on_wrong_dev_hash(t3world):
    folder, main, ck = t3world
    out = a2t.run(folder, main, ck, expected="0" * 64, sizes=SIZES, **BOOT)
    assert registry.is_pending(out["result"])


def test_t3_ignores_semantic_only_blocks(t3world):
    """The semantic-only arm's blocks (also in the folder) do not feed the trace-only family."""
    folder, main, ck = t3world
    out = a2t.run(folder, main, ck, expected=None, sizes=SIZES, **BOOT)
    assert {b["file"] for b in out["blocks"].values()} == {
        f"block_{n}.json" for n in a2t.ARM.blocks.values()
    }


def test_semantic_arm_unchanged(world):
    folder, main = world
    fam = a2.run(folder, main, **BOOT)["result"]["family"]
    assert [c["two_sd"] for c in fam] == [a2.TWO_SD[c[0]] for c in a2.FAMILY]


def test_t3_table_rows(t3world):
    folder, main, ck = t3world
    res = a2t.run(folder, main, ck, expected=None, sizes=SIZES, **BOOT)
    rows = tables.ablation2_trace({"ablation2_trace": res})
    assert not tables.pending_rows(rows)
    labels = {r["row"] for r in rows}
    assert "P2 iou (all 2,434; secondary)" in labels
    sec = [r for r in rows if "secondary" in r["row"]]
    assert not any(r["metric"] == "verdict" for r in sec)
    assert "post hoc" in tables.ablation2_trace_caption(res)


def test_t3_table_pending_when_not_run():
    rows = tables.ablation2_trace({})
    assert len(rows) == 1
    assert registry.is_pending(rows[0]["value"])


def test_t3_caption_states_n_or_pending(t3world):
    folder, main, ck = t3world
    res = a2t.run(folder, main, ck, expected=None, sizes=SIZES, **BOOT)
    assert "P2 iou n = 32" in tables.ablation2_trace_caption(res)
    assert "PENDING" not in tables.ablation2_trace_caption(res)
    assert "PENDING: " + tables.ABL2T_NOT_RUN in tables.ablation2_trace_caption(None)
    (folder / f"block_{a2t.ARM.blocks['p1']}.json").unlink()
    gone = a2t.run(folder, main, ck, expected=None, sizes=SIZES, **BOOT)
    assert "PENDING: " in tables.ablation2_trace_caption(gone)


# ---- R1: NPR / AIDE on raw P1 ---------------------------------------------------------------
def _ours_p1(folder, main, rng):
    """Both of our P1 CSVs, accepted the way phase_c_stats accepts them."""
    for spec in bl.OURS.values():
        head = spec["p1_head"]
        rows = _p1(head, rng, 0.0)
        name = pcs.P1_FILES[head]
        _csv(folder / name, rows)
        main["inputs"][name] = {"sha256": registry.sha256(folder / name)}
        main["p1"][head] = {"ok": 1}
    return main


def _r1_block(folder, low, rows, gpu="NVIDIA L4"):
    fname = f"r1_{low}_p1r.csv"
    _csv(folder / fname, rows)
    from eviground.eval import cp4

    table = cp4.p1_table([{**r, "p_real": float(r["p_real"])} for r in rows])
    block = {"_provenance": {"code": {"src": "e" * 40}, "hardware": {"gpu": gpu}},
             "label": "released SD v1.4 weights", "csv": fname,
             "csv_sha256": registry.sha256(folder / fname),
             "table": {low: {"raw": table[low]["raw"]}}}  # fmt: skip
    (folder / f"block_{br.block_name(low)}.json").write_text(json.dumps(block))


@pytest.fixture
def r1world(tmp_path, monkeypatch):
    """Both adapter checks pass (their recomputation is tested with notebook 24's blocks)."""
    monkeypatch.setattr(bl, "adapter_check", lambda *a: {"pass": True})
    rng = np.random.default_rng(3)
    main = _ours_p1(tmp_path, {"hardware": {"hardware": "L4 bf16"}, "p1": {}, "inputs": {}}, rng)
    for low in bl.T1B.values():
        _r1_block(tmp_path, low, _p1(low, rng, 0.05))
        prov = {"_provenance": {"code": {"src": "e" * 40}, "hardware": {"gpu": "NVIDIA L4"}}}
        (tmp_path / f"block_{br.block_name(low, 'fidelity')}.json").write_text(json.dumps(prov))
    return tmp_path, main


def test_r1_ci_and_paired(r1world, monkeypatch):
    folder, main = r1world
    monkeypatch.setattr(bl, "ours_p1", lambda pc, m, model: registry.read_csv(
        folder / pcs.P1_FILES[bl.OURS[model]["p1_head"]]))  # fmt: skip
    out = br.run(folder, main, **BOOT)
    for b, low in bl.T1B.items():
        r = out["results"][b]
        assert "pending" not in r
        m = r["metrics"]["mean_acc"]
        assert m["ci"]["lo"] <= m["value"] <= m["ci"]["hi"]
        d = pcs.p1_rows(registry.read_csv(folder / f"r1_{low}_p1r.csv"), low, "raw")
        assert m["value"] == pytest.approx(
            stats.mean_over_groups(d["correct"], d["generator"])(np.arange(d["uid"].size))
        )
        assert set(r["paired"]) == set(bl.OURS)
        for diffs in r["paired"].values():
            assert (
                diffs["mean_acc"]["lo"] <= diffs["mean_acc"]["estimate"] <= diffs["mean_acc"]["hi"]
            )


def test_r1_paired_sign(r1world, monkeypatch):
    """ours - baseline: positive when ours is right more often."""
    folder, main = r1world
    monkeypatch.setattr(bl, "ours_p1", lambda pc, m, model: registry.read_csv(
        folder / pcs.P1_FILES[bl.OURS[model]["p1_head"]]))  # fmt: skip
    out = br.run(folder, main, **BOOT)
    r = out["results"]["NPR"]
    model = next(iter(bl.OURS))
    o = pcs.p1_rows(registry.read_csv(folder / pcs.P1_FILES[bl.OURS[model]["p1_head"]]),
                    bl.OURS[model]["p1_head"], "raw")  # fmt: skip
    ours = stats.mean_over_groups(o["correct"], o["generator"])(np.arange(o["uid"].size))
    want = ours - r["metrics"]["mean_acc"]["value"]
    assert r["paired"][model]["mean_acc"]["estimate"] == pytest.approx(want)


def test_r1_pending_on_csv_hash(r1world, monkeypatch):
    folder, main = r1world
    monkeypatch.setattr(bl, "ours_p1", lambda *a: registry.pending("x"))
    p = folder / "r1_npr_p1r.csv"
    p.write_text(p.read_text() + "\n")
    out = br.run(folder, main, **BOOT)
    assert "pending" in out["results"]["NPR"]
    assert "pending" not in out["results"]["AIDE"]


def test_r1_pending_when_csv_does_not_recompute(r1world, monkeypatch):
    folder, main = r1world
    monkeypatch.setattr(bl, "ours_p1", lambda *a: registry.pending("x"))
    f = folder / f"block_{br.block_name('aide')}.json"
    blk = json.loads(f.read_text())
    blk["table"]["aide"]["raw"]["mean_acc"] += 0.01
    f.write_text(json.dumps(blk))
    assert "pending" in br.run(folder, main, **BOOT)["results"]["AIDE"]


def test_r1_ours_pending_stays_pending(r1world, monkeypatch):
    folder, main = r1world
    monkeypatch.setattr(bl, "ours_p1", lambda *a: registry.pending("ours"))
    r = br.run(folder, main, **BOOT)["results"]["NPR"]
    assert all(registry.is_pending(d["mean_acc"]) for d in r["paired"].values())


def test_r1_table_rows(r1world, monkeypatch):
    folder, main = r1world
    monkeypatch.setattr(bl, "ours_p1", lambda pc, m, model: registry.read_csv(
        folder / pcs.P1_FILES[bl.OURS[model]["p1_head"]]))  # fmt: skip
    rows = tables.baselines_raw({"baselines_raw": br.run(folder, main, **BOOT)})
    assert not tables.pending_rows(rows)
    assert {r["table"] for r in rows} == {tables.RAW_TABLE}
    assert any(r["row"] == "NPR P1 raw" and r["metric"] == "mean_acc_ci_lo" for r in rows)
    assert all(r["sha256"] for r in rows)


def test_r1_table_pending_when_not_run():
    rows = tables.baselines_raw({})
    assert len(rows) == 2
    assert all(registry.is_pending(r["value"]) for r in rows)


def test_r1_names_never_clash_with_t1b():
    assert all(br.block_name(low).startswith("r1_") for low in bl.T1B.values())
    assert hashlib.sha256(b"").hexdigest() not in br.LABEL


@pytest.mark.parametrize(
    "check", [registry.pending("block_r1_npr_fidelity.json"), {"pass": False}, {"pass": None}]
)
def test_r1_pending_unless_check_passed(r1world, monkeypatch, check):
    """notebook 24c scores P1 raw only after both checks pass: a missing or failed check (here
    NPR's) leaves that baseline's results PENDING; AIDE's passing check keeps its results."""
    folder, main = r1world
    monkeypatch.setattr(bl, "ours_p1", lambda *a: registry.pending("x"))
    monkeypatch.setattr(
        bl,
        "adapter_check",
        lambda pc, blk, res: check if "npr" in blk["_file"] else {"pass": True},
    )
    out = br.run(folder, main, **BOOT)
    assert "pending" in out["results"]["NPR"]
    assert "adapter check" in out["results"]["NPR"]["pending"]["why"]
    assert "pending" not in out["results"]["AIDE"]
