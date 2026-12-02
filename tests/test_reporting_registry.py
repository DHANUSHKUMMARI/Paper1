"""reporting.registry and reporting.phase_c_stats on a fake runs/phase_c folder."""

import csv
import json

import numpy as np
import pytest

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
    for s in phase_c_stats.SEEDS:
        table = {f"unified_s{s}": {"raw": {"mean_acc": 0.85 + s / 1e5}}}
        _block(tmp_path, f"s{s}_p1", L4, table=table)
        _block(tmp_path, f"s{s}_p2", L4, p2={"all": {"iou_edited": 0.5}})
        _block(tmp_path, f"s{s}_p3", L4, p3={"unseen_methods": {"iou_edited": 0.3}})
    _block(tmp_path, "det_p1", L4)
    _p1_csv(tmp_path, "p1_detection_seed42.csv", ["detection", "detection_probe"], rng)
    _p1_csv(tmp_path, "p1_unified_s42_seed42.csv", ["unified_s42", "unified_s42_probe"], rng)
    out = phase_c_stats.run(tmp_path, n_boot=50)
    assert out["hardware"]["hardware"] == "L4 bf16"
    det = out["p1"]["detection"]["raw"]
    assert det["images"] == 40
    assert det["mean_acc"]["lo"] <= det["mean_acc"]["estimate"] <= det["mean_acc"]["hi"]
    assert "p_holm" in det["vs_probe"]
    assert out["seeds"]["p2_iou_edited"]["std"] == 0.0
    assert registry.is_pending(out["p2_ci"])
    assert registry.is_pending(out["p3_ci"])


def test_model_vs_probe_needs_the_same_images(tmp_path):
    base = {"version": "raw", "generator": "g", "label": "real", "p_real": 0.9}
    rows = [{"uid": "a", "head": "m", **base}, {"uid": "b", "head": "m_probe", **base}]
    with pytest.raises(registry.RegistryError, match="same images"):
        phase_c_stats.model_vs_probe(rows, "m", "raw")
