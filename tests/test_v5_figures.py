"""The v5 charts (tools/make_v5_figures.py) plot only values that their source tables hold."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"


def _tool():
    spec = importlib.util.spec_from_file_location("v5", ROOT / "tools" / "make_v5_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(name: str) -> list[dict[str, str]]:
    with open(FIG / f"{name}_values.csv", newline="") as fh:
        return list(csv.DictReader(fh))


def test_every_chart_and_its_values_exist():
    for name in _tool().FIGURES:
        for suffix in (".pdf", ".svg", ".png", "_values.csv"):
            assert (FIG / f"{name}{suffix}").is_file(), f"{name}{suffix}"


def test_table_driven_values_are_in_their_tables():
    table_driven = (
        "transfer_slope", "robustness_radar", "p3_source_heatmap", "label_dumbbell",
        "ablation_forest", "efficiency_bubble", "seed_dots", "perclass_isof1",
    )  # fmt: skip
    for name in table_driven:
        rows = _rows(name)
        assert rows, name
        for r in rows:
            if r["value"] == "":  # AIDE at half size: n/c in the table, a gap in the radar
                continue
            src = ROOT / r["source"]
            text = src.read_text(encoding="utf-8")
            v = float(r["value"])
            shown = {f"{v:.3f}", f"{v:.2f}", f"{v:.1f}", f"{v:+.3f}".replace("-", "\u2212")}
            assert any(t in text for t in shown), (name, r["label"])
            for bound in (r["ci_lo"], r["ci_hi"]):
                if bound:
                    b = float(bound)
                    assert f"{b:.3f}" in text or f"{b:+.3f}".replace("-", "\u2212") in text, name
            assert r["sha256"] == hashlib.sha256(src.read_bytes()).hexdigest(), name


def test_violin_pooled_values_equal_the_source_table():
    pooled = {r["label"]: float(r["value"]) for r in _rows("iou_violin") if "pooled" in r["label"]}
    table = (ROOT / "results" / "tables" / "t12_review_checks.md").read_text(encoding="utf-8")
    assert len(pooled) == 4
    for label, v in pooled.items():
        assert f"{v:.3f}" in table, label


def test_slope_labels_never_overlap():
    tool = _tool()
    spread = tool.spread([(0.183, "a"), (0.186, "b"), (0.134, "c")], gap=0.028)
    ys = [y for y, _ in spread]
    assert all(b - a >= 0.028 - 1e-12 for a, b in zip(ys, ys[1:], strict=False))
