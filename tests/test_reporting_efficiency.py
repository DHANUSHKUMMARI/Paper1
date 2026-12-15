"""reporting.efficiency: FLOPs per tile and parameter counts on the tiny debug model."""

import json

import pytest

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


# ---- baselines (notebook 20b): count_call, per_image, write_baselines -----------------------


def test_count_call_on_a_conv_with_known_flops():
    import torch

    conv = torch.nn.Conv2d(3, 4, 3, padding=1, bias=False)
    x = torch.zeros(1, 3, 8, 8)
    rec = efficiency.count_call(lambda: conv(x), conv, "1 x 3 x 8 x 8")
    assert rec["flops"] == 2 * 8 * 8 * 4 * 3 * 9  # 2 FLOPs per multiply-add
    assert rec["gflops"] == rec["flops"] / 1e9
    assert rec["inputs"] == "1 x 3 x 8 x 8"
    assert rec["params_total"] == rec["params_trainable"] == 4 * 3 * 9
    assert rec["convention"] == efficiency.CONVENTION
    conv.weight.requires_grad_(False)
    assert efficiency.count_call(lambda: conv(x), conv, "")["params_trainable"] == 0
    json.dumps(rec)  # a plain record


def test_count_call_counts_a_multi_view_call_once_per_view():
    import torch

    lin = torch.nn.Linear(10, 5, bias=False)
    one = efficiency.count_call(lambda: lin(torch.zeros(1, 10)), lin, "1")["flops"]
    five = efficiency.count_call(lambda: lin(torch.zeros(5, 10)), lin, "5")["flops"]
    assert (one, five) == (100, 500)


def test_per_image_is_the_set_total_over_its_images():
    assert efficiency.per_image(2.0, 9, 4) == 4.5
    assert efficiency.per_image(165.5, 0, 3) == 0.0
    with pytest.raises(ValueError):
        efficiency.per_image(1.0, 5, 0)


def test_write_baselines_states_what_is_not_counted_and_keeps_identical_values(tmp_path):
    rec = {"flops": 1, "gflops": 1e-9, "inputs": "1 x 3 x 224 x 224", "params_total": 2,
           "params_trainable": 2, "convention": efficiency.CONVENTION}  # fmt: skip
    p = efficiency.write_baselines(tmp_path / "b.json", {"NPR": rec}, {"git_commit": "a"})
    before = p.read_bytes()
    got = json.loads(before)
    assert got["not_counted"] == efficiency.NOT_COUNTED
    assert got["models"]["NPR"] == rec
    efficiency.write_baselines(p, {"NPR": dict(rec)}, {"git_commit": "b"})
    assert p.read_bytes() == before
    efficiency.write_baselines(p, {"NPR": {**rec, "flops": 2}}, {"git_commit": "b"})
    assert json.loads(p.read_text())["git_commit"] == "b"
