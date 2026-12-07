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
