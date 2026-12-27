"""Manuscript v3 figure tools: known-answer checks for the ROC/PR summaries and source checks
for the values behind the committed figures (27 Dec 2026)."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rp = _load("make_roc_pr")
vf = _load("make_v3_figures")


def test_roc_perfect_and_random_separation():
    score = np.array([0.9, 0.8, 0.3, 0.1])
    pos = np.array([True, True, False, False])
    fpr, tpr, _ = rp.roc(score, pos)
    assert rp.auc(fpr, tpr) == pytest.approx(1.0)
    assert rp.eer(fpr, tpr) == pytest.approx(0.0)
    fpr, tpr, _ = rp.roc(np.full(4, 0.5), pos)  # one tie: the diagonal
    assert rp.auc(fpr, tpr) == pytest.approx(0.5)
    assert rp.eer(fpr, tpr) == pytest.approx(0.5)


def test_auc_equals_mann_whitney_probability():
    rng = np.random.default_rng(0)
    pos = rng.random(400) < 0.5
    score = rng.normal(pos.astype(float), 1.0)
    fpr, tpr, _ = rp.roc(score, pos)
    sp, sn = score[pos], score[~pos]
    mw = (sp[:, None] > sn[None, :]).mean() + 0.5 * (sp[:, None] == sn[None, :]).mean()
    assert rp.auc(fpr, tpr) == pytest.approx(mw, abs=1e-12)


def test_average_precision_known_value():
    # ranking: P, N, P -> precision at the two positives 1 and 2/3, recall steps 1/2 each
    ap, rec, prec = rp.average_precision(np.array([0.9, 0.8, 0.7]), np.array([1, 0, 1], bool))
    assert ap == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    assert rec[-1] == pytest.approx(1.0)


def test_roc_needs_both_classes():
    with pytest.raises(ValueError):
        rp.roc(np.array([0.1, 0.2]), np.array([True, True]))


def test_md_table_reader_and_cells():
    rows = vf.read_md_table(ROOT / "results/tables/t2_localization.md")
    gated = vf.pick(rows, "SIDA-7B", "Gated")
    assert vf.num(gated["P2, 1,948 · IoU"]) == pytest.approx(0.098)
    assert vf.ci("[0.510, 0.537]") == (0.510, 0.537)
    assert vf.num("**0.523**") == pytest.approx(0.523)
    with pytest.raises(KeyError):
        vf.pick(rows, "SIDA-7B")  # two blocks: ambiguous without a block name


@pytest.mark.parametrize("fig", ["sota_bars", "efficiency_bars"])
def test_committed_bar_values_match_their_tables(fig):
    """Every value behind a committed bar chart is a cell of the generated table it cites."""
    path = ROOT / "results" / "figures" / f"{fig}_values.csv"
    rows = list(csv.DictReader(open(path, newline="")))
    assert rows
    for r in rows:
        table = (ROOT / r["source"]).read_text()
        assert f"{float(r['value']):.3f}".rstrip("0").rstrip(".") in table or r["value"] in table, r
        assert r["sha256"] == vf.sha256(ROOT / r["source"]), f"{r['source']} changed since {fig}"


def test_training_curve_values_are_from_two_logs():
    rows = list(csv.DictReader(open(ROOT / "results/figures/training_curves_values.csv")))
    assert {r["source"] for r in rows} == {"runs/metrics_unified_s42.csv",
                                           "runs/metrics_detection_s42.csv"}  # fmt: skip
    best = {r["label"]: float(r["value"]) for r in rows if r["label"].endswith("best_epoch")}
    assert best == {"detection_best_epoch": 15.0, "unified_best_epoch": 16.0}


def test_roc_files_use_the_phase_c_head_names():
    """The head column of each P1 file is the key of reporting/phase_c_stats.P1_FILES."""
    from reporting import phase_c_stats

    heads = {f: h for f, h in rp.FILES.values()}
    assert heads == {f: h for h, f in phase_c_stats.P1_FILES.items()}
