"""reporting.efficiency: FLOPs per tile and parameter counts on the tiny debug model."""

import json

from eviground.config import load_config
from eviground.models.eviground import build_model
from reporting import efficiency


def test_flops_and_params_of_the_tiny_model(tmp_path):
    model = build_model(load_config("debug", []).model)
    rec = efficiency.count(model)
    assert rec["flops_per_tile"] > 0
    assert rec["gflops_per_tile"] == rec["flops_per_tile"] / 1e9
    assert rec["params_total"] == sum(p.numel() for p in model.parameters())
    assert 0 < rec["params_trainable"] <= rec["params_total"]
    assert sum(rec["by_module"].values()) <= rec["flops_per_tile"]
    assert efficiency.count(model)["flops_per_tile"] == rec["flops_per_tile"]  # deterministic
    p = efficiency.write(tmp_path / "e.json", {"unified": rec}, {"config": "debug"})
    assert json.loads(p.read_text())["models"]["unified"]["tile"] == efficiency.TILE


# ---- efficiency_flops.json is rewritten only when its values change (Dhanush, 15 Dec 2026) ----

REC = {"flops_per_tile": 165511734272, "gflops_per_tile": 165.511734272, "params_total": 322706209,
       "params_trainable": 19526433, "by_module": {"a": 1}, "tile": 256,
       "convention": efficiency.CONVENTION}  # fmt: skip
EXTRA = {"config": "base", "note": "unified and detection models share one network"}


def _write(path, rec, commit):
    return efficiency.write(path, {"unified": dict(rec), "detection": dict(rec)},
                            {**EXTRA, "git_commit": commit})  # fmt: skip


def test_identical_values_keep_the_file_byte_for_byte(tmp_path):
    p = _write(tmp_path / "e.json", REC, "aaaaaaa")
    before = p.read_bytes()
    _write(p, REC, "bbbbbbb")
    assert p.read_bytes() == before
    assert json.loads(p.read_text())["git_commit"] == "aaaaaaa"


def test_a_value_changed_in_its_last_digit_rewrites_the_file(tmp_path):
    p = _write(tmp_path / "e.json", REC, "aaaaaaa")
    before = p.read_bytes()
    _write(p, {**REC, "gflops_per_tile": 165.511734273}, "bbbbbbb")
    assert p.read_bytes() != before
    rec = json.loads(p.read_text())
    assert rec["git_commit"] == "bbbbbbb"
    assert rec["models"]["unified"]["gflops_per_tile"] == 165.511734273


def test_a_missing_file_is_written(tmp_path):
    p = _write(tmp_path / "sub" / "e.json", REC, "aaaaaaa")
    assert json.loads(p.read_text())["models"]["detection"]["params_total"] == 322706209


def test_a_corrupt_file_is_rewritten(tmp_path):
    p = tmp_path / "e.json"
    p.write_text("{not json")
    _write(p, REC, "aaaaaaa")
    assert json.loads(p.read_text())["git_commit"] == "aaaaaaa"
