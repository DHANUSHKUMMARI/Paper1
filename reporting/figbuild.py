"""Notebook 29: rebuild every notebook 20 table, as notebook 20's cell 5 does (same order, seeds and
code), so that ``reporting.figinputs.check_tables`` can compare the render with the tagged
RESULTS.md. Any drift from notebook 20 shows up there as a STOP, never as a silent difference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from reporting import (
    ablation2,
    ablation4,
    baselines,
    inputs,
    p2rest,
    phase_c_stats,
    published,
    robustness,
    tables,
)


def build_all(root: Path, runs: Path, n_boot: int) -> tuple[dict[str, Any], dict[str, Any], dict]:
    """``(ALL, SRCS, PHASE_C)`` exactly as notebook 20 builds them (``root``: Drive "Paper 1/")."""
    srcs = inputs.load_all(root)
    all_rows: dict[str, Any] = {name: build(srcs) for name, build in tables.BUILDERS.items()}
    pc = phase_c_stats.run(runs / "phase_c", n_boot=n_boot)
    all_rows["phase_c_test"] = tables.phase_c(pc)
    all_rows["risk_coverage"] = tables.risk_coverage(pc)
    all_rows["detection_seeds"] = tables.detection_seeds(pc)
    pc["baselines"] = baselines.run(runs / "phase_c", pc, n_boot=n_boot)
    pc["robustness"] = robustness.run(runs / "phase_c", pc, n_boot=n_boot)
    pc["ablation2"] = ablation2.run(runs / "phase_c", pc, n_boot=n_boot)
    pc["p2_rest"] = p2rest.run(runs / "phase_c", pc, runs / "checkpoints", n_boot=n_boot)
    for name, build in tables.STATS_BUILDERS.items():
        all_rows[name] = build(pc)
    all_rows["efficiency"] = tables.efficiency(srcs, pc)
    all_rows["published"] = published.rows()
    abl4 = ablation4.run(root, srcs["ablation4"], n_boot=n_boot)
    all_rows["ablation4"] = tables.ablation4(abl4, srcs["ablation4"])
    all_rows["p5_baselines"] = tables.p5_baselines(srcs["p5_baselines"])
    return all_rows, srcs, pc
