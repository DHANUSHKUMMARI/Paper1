"""reporting.registry and reporting.phase_c_stats on a fake runs/phase_c folder."""

import csv
import json

import numpy as np
import pytest

from eviground.eval import cp4
from reporting import phase_c_stats, registry

L4 = {"code": {"src": "abc"}, "gpu": {"gpu": "L4"}, "hardware_label": "L4 bf16"}
T4 = {"code": {"src": "abc"}, "gpu": {"gpu": "T4"}, "hardware_label": "T4 fp16, parity failed"}


def _block(folder, name, prov, **body):
    (folder / f"block_{name}.json").write_text(json.dumps({**body, "_provenance": prov}))


def _p1_csv(folder, fname, heads, rng):
    rows = []
    for head in heads:
        for version in ("raw", "harmonized"):
            for i in range(40):
                gen = ("adm", "sd14")[i % 2]
                label = "generated" if i % 4 < 2 else "real"
                p = rng.random()
                rows.append({"uid": f"u{i}", "head": head, "version": version, "generator": gen,
                             "label": label, "p_real": p, "label_pred": "real"})  # fmt: skip
    with open(folder / fname, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return cp4.p1_table(rows)  # what the block that wrote this CSV records


def test_missing_and_excluded_blocks_are_pending(tmp_path):
    _block(tmp_path, "s42_p1", T4, table={})
    out = registry.phase_c_blocks(tmp_path, ["s42_p1", "s42_p2"])
    assert out["s42_p1"]["why"] == "excluded hardware: T4 fp16, parity failed"
    assert out["s42_p2"] == {"PENDING": "block_s42_p2.json", "why": "missing"}


def test_mixed_code_or_hardware_is_refused(tmp_path):
    _block(tmp_path, "a", L4)
    _block(tmp_path, "b", {**L4, "code": {"src": "other"}})
    with pytest.raises(registry.RegistryError, match="code versions"):
        registry.phase_c_blocks(tmp_path, ["a", "b"])
    _block(tmp_path, "b", {**L4, "hardware_label": "A100 bf16"})
    with pytest.raises(registry.RegistryError, match="hardware labels"):
        registry.phase_c_blocks(tmp_path, ["a", "b"])


def test_blocks_carry_their_file_hash(tmp_path):
    _block(tmp_path, "a", L4)
    b = registry.phase_c_blocks(tmp_path, ["a"])["a"]
    assert b["_sha256"] == registry.sha256(tmp_path / "block_a.json")


def test_phase_c_stats_today_is_pending_for_the_t4_attempt(tmp_path):
    rng = np.random.default_rng(0)
    for name in phase_c_stats.STAGE:
        _block(tmp_path, name, T4)
    _p1_csv(tmp_path, "p1_detection_seed42.csv", ["detection", "detection_probe"], rng)
    out = phase_c_stats.run(tmp_path, n_boot=50)
    assert registry.is_pending(out["p1"]["detection"])
    assert registry.is_pending(out["seeds"]["p1_raw_mean_acc"])
    assert out["hardware"] is None


def test_phase_c_stats_on_l4_blocks(tmp_path):
    rng = np.random.default_rng(1)
    _l4_world(tmp_path, rng)
    out = phase_c_stats.run(tmp_path, n_boot=50)
    assert out["hardware"]["hardware"] == "L4 bf16"
    det = out["p1"]["detection"]["raw"]
    assert det["images"] == 40
    assert det["mean_acc"]["lo"] <= det["mean_acc"]["estimate"] <= det["mean_acc"]["hi"]
    assert "p_holm" in det["vs_probe"]
    assert out["seeds"]["p2_iou_edited"]["std"] == 0.0
    assert registry.is_pending(out["p2_ci"])
    assert registry.is_pending(out["p3_ci"])


def _l4_world(folder, rng):
    det = _p1_csv(folder, "p1_detection_seed42.csv", ["detection", "detection_probe"], rng)
    uni = _p1_csv(folder, "p1_unified_s42_seed42.csv", ["unified_s42", "unified_s42_probe"], rng)
    _block(folder, "det_p1", L4, table=det, csv="p1_detection_seed42.csv")
    for s in phase_c_stats.SEEDS:
        table = uni if s == 42 else {f"unified_s{s}": {"raw": {"mean_acc": 0.85 + s / 1e5}}}
        csv_name = "p1_unified_s42_seed42.csv" if s == 42 else None
        _block(folder, f"s{s}_p1", L4, table=table, csv=csv_name)
        _block(folder, f"s{s}_p2", L4, p2={"all": {"iou_edited": 0.5}})
        _block(folder, f"s{s}_p3", L4, p3={"unseen_methods": {"iou_edited": 0.3}})


def test_blocks_without_code_or_hardware_are_pending(tmp_path):
    _block(tmp_path, "a", {"gpu": {"gpu": "L4"}})
    _block(tmp_path, "b", {"code": {"src": "abc"}})
    out = registry.phase_c_blocks(tmp_path, ["a", "b"])
    assert out["a"]["why"].startswith("incomplete provenance")
    assert out["b"]["why"].startswith("incomplete provenance")


def test_csv_hash_is_recorded(tmp_path):
    _l4_world(tmp_path, np.random.default_rng(2))
    out = phase_c_stats.run(tmp_path, n_boot=20)
    rec = out["inputs"]["p1_detection_seed42.csv"]
    assert rec["sha256"] == registry.sha256(tmp_path / "p1_detection_seed42.csv")


def test_a_stale_or_renamed_csv_is_pending(tmp_path):
    _l4_world(tmp_path, np.random.default_rng(3))
    _p1_csv(
        tmp_path,
        "p1_detection_seed42.csv",
        ["detection", "detection_probe"],
        np.random.default_rng(99),
    )  # rewritten: no longer what det_p1 recorded
    out = phase_c_stats.run(tmp_path, n_boot=20)
    assert out["p1"]["detection"]["why"].startswith("CSV does not reproduce its block")
    assert not registry.is_pending(out["p1"]["unified_s42"])
    block = json.loads((tmp_path / "block_det_p1.json").read_text())
    _block(tmp_path, "det_p1", L4, **{**block, "csv": "other.csv"})
    out = phase_c_stats.run(tmp_path, n_boot=20)
    assert "names 'other.csv'" in out["p1"]["detection"]["why"]


def test_model_vs_probe_needs_the_same_images(tmp_path):
    base = {"version": "raw", "generator": "g", "label": "real", "p_real": 0.9}
    rows = [{"uid": "a", "head": "m", **base}, {"uid": "b", "head": "m_probe", **base}]
    with pytest.raises(registry.RegistryError, match="same images"):
        phase_c_stats.model_vs_probe(rows, "m", "raw")


def test_probe_accuracy_and_mcnemar_reach_the_phase_c_table(tmp_path):
    from reporting import tables

    _l4_world(tmp_path, np.random.default_rng(4))
    out = phase_c_stats.run(tmp_path, n_boot=50)
    probe = out["p1"]["detection"]["raw"]["probe"]
    assert probe["images"] == 40
    assert probe["mean_acc"]["lo"] <= probe["mean_acc"]["estimate"] <= probe["mean_acc"]["hi"]
    rows = {(r["row"], r["version"], r["metric"]): r["value"] for r in tables.phase_c(out)}
    key = ("P1 detection", "raw")
    assert rows[(*key, "probe_mean_acc_estimate")] == probe["mean_acc"]["estimate"]
    assert rows[(*key, "vs_probe_p_holm")] == out["p1"]["detection"]["raw"]["vs_probe"]["p_holm"]
    assert rows[(*key, "mean_acc_estimate")] != rows[(*key, "probe_mean_acc_estimate")]


def test_pending_p1_gives_pending_probe_rows(tmp_path):
    from reporting import tables

    rows = tables.phase_c({"p1": {"detection": registry.pending("p1_detection_seed42.csv")}})
    metrics = {r["metric"] for r in rows if r["row"] == "P1 detection"}
    assert {"probe_mean_acc_estimate", "vs_probe_p", "vs_probe_p_holm"} <= metrics
    assert all(registry.is_pending(r["value"]) for r in rows if r["row"] == "P1 detection")


def test_a_csv_whose_sha256_differs_from_its_block_is_refused():
    block = {"csv": "p1.csv", "csv_sha256": "a" * 64, "table": {}}
    assert "SHA-256" in phase_c_stats.csv_mismatch([], block, "p1.csv", "b" * 64)
    assert phase_c_stats.csv_mismatch([], block, "p1.csv", "a" * 64) is None
    older = {"csv": "p1.csv", "table": {}}  # Phase C blocks (before 4 Dec 2026) store no hash
    assert phase_c_stats.csv_mismatch([], older, "p1.csv", "b" * 64) is None


def test_phase_c_stats_adds_risk_coverage_and_reads_the_timings_block(tmp_path):
    _l4_world(tmp_path, np.random.default_rng(5))
    out = phase_c_stats.run(tmp_path, n_boot=20)
    rc = out["p1"]["detection"]["raw"]["risk_coverage"]
    assert rc["rows"][-1]["coverage"] == 1.0
    assert rc["images"] == 40
    assert out["p1"]["detection"]["raw"]["probe"]["risk_coverage"]["diagnostic"] is True
    assert registry.is_pending(out["timings"])
    _block(tmp_path, "timings", L4, unified={"total": 1})
    out = phase_c_stats.run(tmp_path, n_boot=20)
    assert out["timings"]["unified"]["total"] == 1
