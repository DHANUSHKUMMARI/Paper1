"""reporting.stats against scipy / statsmodels, analytic results and property tests."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from statsmodels.stats.multitest import multipletests

from reporting import stats as st

REPO = Path(__file__).resolve().parents[1]


def test_reporting_imports_from_another_working_directory(tmp_path):
    code = "import reporting, pathlib; print(pathlib.Path(reporting.__file__).resolve())"
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
                         env={"PYTHONPATH": str(REPO), "PATH": ""}, check=True)  # fmt: skip
    assert Path(out.stdout.strip()) == REPO / "reporting" / "__init__.py"


def test_seed_summary_uses_the_sample_std():
    s = st.seed_summary([0.87808, 0.87056, 0.87596])
    assert s["mean"] == pytest.approx(np.mean([0.87808, 0.87056, 0.87596]))
    assert s["std"] == pytest.approx(np.std([0.87808, 0.87056, 0.87596], ddof=1))
    assert st.seed_summary([0.5])["std"] is None


def test_mcnemar_matches_statsmodels_exact():
    rng = np.random.default_rng(1)
    a = rng.random(400) < 0.8
    b = rng.random(400) < 0.7
    ours = st.mcnemar_exact(a, b)
    table = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]
    assert ours["p"] == pytest.approx(sm_mcnemar(table, exact=True).pvalue)
    assert ours["discordant"] == ours["a_only_correct"] + ours["b_only_correct"]


def test_mcnemar_no_discordant_pairs_and_mismatched_sets():
    assert st.mcnemar_exact([True, False], [True, False])["p"] == 1.0
    with pytest.raises(ValueError, match="same images"):
        st.mcnemar_exact([True], [True, False])


def test_holm_matches_statsmodels():
    p = [0.01, 0.04, 0.03, 0.2, 0.001]
    assert st.holm(p) == pytest.approx(list(multipletests(p, method="holm")[1]))


def test_bootstrap_ci_of_a_proportion_matches_the_analytic_interval():
    rng = np.random.default_rng(0)
    x = (rng.random(2000) < 0.3).astype(float)
    ci = st.bootstrap_ci(lambda idx: float(x[idx].mean()), x.size, n_boot=4000)
    se = np.sqrt(x.mean() * (1 - x.mean()) / x.size)
    assert ci["lo"] == pytest.approx(x.mean() - 1.96 * se, abs=0.004)
    assert ci["hi"] == pytest.approx(x.mean() + 1.96 * se, abs=0.004)
    assert ci["method"] == "percentile"
    assert ci["seed"] == 42


def test_bootstrap_is_deterministic_and_permutation_invariant():
    rng = np.random.default_rng(3)
    x = rng.normal(size=300)
    a = st.bootstrap_ci(lambda idx: float(x[idx].mean()), x.size, n_boot=500)
    b = st.bootstrap_ci(lambda idx: float(x[idx].mean()), x.size, n_boot=500)
    assert (a["lo"], a["hi"]) == (b["lo"], b["hi"])
    y = x[rng.permutation(x.size)]
    c = st.bootstrap_ci(lambda idx: float(y[idx].mean()), y.size, n_boot=500)
    assert c["estimate"] == pytest.approx(a["estimate"])
    assert c["hi"] - c["lo"] == pytest.approx(a["hi"] - a["lo"], rel=0.15)


def test_bootstrap_coverage_simulation():
    rng = np.random.default_rng(7)
    hits = 0
    for _ in range(60):
        x = rng.normal(loc=1.0, size=200)
        ci = st.bootstrap_ci(lambda idx, x=x: float(x[idx].mean()), x.size, n_boot=400,
                             seed=int(rng.integers(1_000_000)))  # fmt: skip
        hits += ci["lo"] <= 1.0 <= ci["hi"]
    assert 0.85 <= hits / 60 <= 1.0


def test_stratified_resampling_keeps_every_stratum_size():
    strata = ["a"] * 5 + ["b"] * 3
    idx = st.resample_indices(8, np.random.default_rng(0), strata=strata)
    assert sorted(strata[i] for i in idx) == sorted(strata)


def test_cluster_resampling_takes_whole_clusters():
    clusters = ["s1", "s1", "s2", "s2", "s2", "s3"]
    idx = st.resample_indices(6, np.random.default_rng(0), clusters=clusters)
    picked = [clusters[i] for i in idx]
    for c in set(picked):
        assert picked.count(c) % clusters.count(c) == 0
    with pytest.raises(ValueError):
        st.resample_indices(6, np.random.default_rng(0), strata=clusters, clusters=clusters)


def test_mean_over_groups_is_the_cp4_mean_over_generators():
    correct = [1, 1, 0, 0, 1, 1, 1, 1]
    gen = ["adm"] * 4 + ["sd14"] * 4
    assert st.mean_over_groups(correct, gen)(np.arange(8)) == pytest.approx((0.5 + 1.0) / 2)


def test_pooled_pixel_recomputes_from_counts():
    tp, fp, fn = [10, 0, 5], [5, 5, 0], [5, 5, 5]
    iou = st.pooled_pixel(tp, fp, fn)(np.arange(3))
    assert iou == pytest.approx(15 / (15 + 10 + 15))
    f1 = st.pooled_pixel(tp, fp, fn, "f1")(np.arange(3))
    assert f1 == pytest.approx(30 / (30 + 10 + 15))
    assert st.pooled_pixel([0], [0], [0])(np.arange(1)) is None


def test_paired_bootstrap_detects_a_real_difference_only():
    rng = np.random.default_rng(5)
    a = (rng.random(1000) < 0.8).astype(float)
    b = np.where(rng.random(1000) < 0.15, 0.0, a)  # b loses ~12% of a's hits
    d = st.paired_bootstrap_diff(lambda i: a[i].mean(), lambda i: b[i].mean(), 1000, n_boot=1000)
    assert d["excludes_zero"] is True
    same = st.paired_bootstrap_diff(lambda i: a[i].mean(), lambda i: a[i].mean(), 1000, n_boot=200)
    assert same["estimate"] == 0.0


def test_ece_is_zero_when_calibrated_and_positive_when_not():
    p = np.array([0.9] * 10 + [0.1] * 10)
    y = np.array([True] * 9 + [False] + [False] * 9 + [True])
    assert st.ece(p, y)["ece"] == pytest.approx(0.0, abs=1e-12)
    over = st.ece(np.full(10, 0.99), np.array([True] * 5 + [False] * 5))
    assert over["ece"] == pytest.approx(0.99 - 0.5)
    assert over["diagnostic"] is True


def test_threshold_sensitivity_keeps_0_5_as_reported():
    out = st.threshold_sensitivity([0.2, 0.6, 0.8], [False, True, True], thresholds=[0.5, 0.7])
    assert [r["accuracy"] for r in out["rows"]] == [1.0, pytest.approx(2 / 3)]
    assert out["reported_threshold"] == 0.5


def test_binomial_test_used_for_mcnemar_is_scipys():
    ours = st.mcnemar_exact([True] * 8 + [False] * 2, [False] * 8 + [True] * 2)
    assert ours["p"] == pytest.approx(sps.binomtest(8, 10, 0.5).pvalue)


def test_ci_installs_exactly_the_reporting_pins():
    pins = [ln.strip() for ln in (REPO / "reporting" / "requirements.txt").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]  # fmt: skip
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    line = next(ln for ln in ci.splitlines() if "statsmodels==" in ln)
    assert "--only-binary :all:" in line
    assert all(pin in line.split() for pin in pins)


def test_risk_coverage_by_hand():
    # confidences 0.9, 0.8, 0.7, 0.6 (in that order); correct: yes, no, yes, yes
    p = [0.9, 0.2, 0.7, 0.4]
    y = [True, True, True, False]  # 0.2 -> predicted real, label generated: the one error
    out = st.risk_coverage(p, y, coverages=(0.25, 0.5, 1.0))
    accs = [r["accuracy"] for r in out["rows"]]
    assert [r["images"] for r in out["rows"]] == [1, 2, 4]
    assert accs == [1.0, 0.5, 0.75]
    # risks at k = 1..4: 0, 0.5, 1/3, 0.25 -> mean
    assert out["aurc"] == pytest.approx((0 + 0.5 + 1 / 3 + 0.25) / 4)
    assert out["diagnostic"] is True


def test_risk_coverage_full_coverage_is_plain_accuracy_and_ties_keep_order():
    rng = np.random.default_rng(0)
    p = rng.random(101)
    y = rng.random(101) < 0.5
    out = st.risk_coverage(p, y)
    assert out["rows"][-1]["coverage"] == 1.0
    assert out["rows"][-1]["images"] == 101
    assert out["rows"][-1]["accuracy"] == pytest.approx(((p >= 0.5) == y).mean())
    tie = st.risk_coverage([0.9, 0.1, 0.9], [True, True, False], coverages=(1 / 3,))
    assert tie["rows"][0]["accuracy"] == 1.0  # first of the three equally confident images
    with pytest.raises(ValueError):
        st.risk_coverage([], [])


# ---- bootstrap p (ANALYSIS_PLAN, 15 Dec 2026: ablation 5) ---------------------------------


def test_bootstrap_p_symmetric_draws_give_p_near_one():
    draws = np.linspace(-1.0, 1.0, 1000)  # 500 below 0, 500 above, none equal
    out = st.bootstrap_p(draws)
    assert out["k"] == 1000
    assert out["b_defined"] == 1000
    assert out["p"] == 1.0
    assert out["no_draw_crosses_0"] is False


def test_bootstrap_p_all_positive_draws_give_the_floor():
    out = st.bootstrap_p(np.full(10_000, 0.3))
    assert out["k"] == 0
    assert out["no_draw_crosses_0"] is True
    assert out["p"] == 1 / 10_001


def test_bootstrap_p_ties_at_zero_count_on_both_sides():
    # 6 draws at 0, 94 above: #<=0 = 6, #>=0 = 100, so k = 2 * 6 = 12
    out = st.bootstrap_p(np.r_[np.zeros(6), np.full(94, 0.2)])
    assert out["k"] == 12
    assert out["p"] == 13 / 101
    # all draws at 0: k = 2 * 100 capped at B = 100, p = 1
    assert st.bootstrap_p(np.zeros(100))["p"] == 1.0


def test_paired_bootstrap_p_value_is_opt_in_and_keeps_the_interval():
    rng = np.random.default_rng(7)
    a, b = rng.random(200), rng.random(200)
    plain = st.paired_bootstrap_diff(lambda i: a[i].mean(), lambda i: b[i].mean(), 200, n_boot=300)
    with_p = st.paired_bootstrap_diff(
        lambda i: a[i].mean(), lambda i: b[i].mean(), 200, n_boot=300, p_value=True
    )
    assert "p" not in plain
    assert {k: with_p[k] for k in plain} == plain
    assert with_p["b_defined"] == 300
    assert 0 < with_p["p"] <= 1
