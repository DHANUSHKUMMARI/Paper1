"""Statistics of docs/ANALYSIS_PLAN.md (frozen 2 Dec 2026), sections 1-4.

Every resampling function takes a statistic of an index array, so one bootstrap serves every
metric: ``stat(idx) -> float`` where ``idx`` selects rows (images) of the caller's data.

- seeds: mean and sample std (n - 1); training variance, never merged with a CI.
- bootstrap: 10,000 resamples, seed 42, percentile 95% intervals; plain (image), stratified
  (P1: generator x label) or clustered (P3: BR-Gen source id).
- McNemar exact two-sided on discordant pairs; paired bootstrap of a difference; Holm.
- diagnostics: expected calibration error with reliability bins, threshold sensitivity,
  risk-coverage (selective accuracy; amendment of 7 Dec 2026).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from typing import Any

import numpy as np
from scipy import stats as sps

N_BOOT = 10_000
SEED = 42
ALPHA = 0.05
ECE_BINS = 15
THRESHOLD = 0.5

Stat = Callable[[np.ndarray], float]


# ---- section 1: seeds ----------------------------------------------------------------------


def seed_summary(values: Sequence[float]) -> dict[str, Any]:
    """Mean and sample standard deviation (n - 1) over seeds."""
    v = np.asarray(values, dtype=float)
    return {
        "n_seeds": int(v.size),
        "mean": float(v.mean()) if v.size else None,
        "std": float(v.std(ddof=1)) if v.size > 1 else None,
        "values": [float(x) for x in v],
    }


# ---- section 2: bootstrap ------------------------------------------------------------------


def _groups(keys: Sequence[Hashable]) -> list[np.ndarray]:
    order: dict[Hashable, list[int]] = {}
    for i, k in enumerate(keys):
        order.setdefault(k, []).append(i)
    return [np.asarray(ix, dtype=int) for ix in order.values()]


def resample_indices(
    n: int,
    rng: np.random.Generator,
    strata: Sequence[Hashable] | None = None,
    clusters: Sequence[Hashable] | None = None,
) -> np.ndarray:
    """One bootstrap resample of row indices: plain, within strata, or of whole clusters."""
    if strata is not None and clusters is not None:
        raise ValueError("give strata or clusters, not both")
    if clusters is not None:
        groups = _groups(clusters)
        pick = rng.integers(0, len(groups), size=len(groups))
        return np.concatenate([groups[g] for g in pick])
    if strata is not None:
        return np.concatenate([g[rng.integers(0, g.size, size=g.size)] for g in _groups(strata)])
    return rng.integers(0, n, size=n)


def bootstrap_ci(
    stat: Stat,
    n: int,
    *,
    strata: Sequence[Hashable] | None = None,
    clusters: Sequence[Hashable] | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Percentile bootstrap interval of ``stat`` over ``n`` rows. Resamples where the statistic
    is undefined (None / NaN) are dropped and counted."""
    return _bootstrap(stat, n, strata, clusters, n_boot, seed, alpha)[0]


def _bootstrap(
    stat: Stat,
    n: int,
    strata: Sequence[Hashable] | None,
    clusters: Sequence[Hashable] | None,
    n_boot: int,
    seed: int,
    alpha: float,
) -> tuple[dict[str, Any], list[float]]:
    """``bootstrap_ci``'s result together with its defined draws."""
    rng = np.random.default_rng(seed)
    point = stat(np.arange(n))
    draws, undefined = [], 0
    for _ in range(n_boot):
        v = stat(resample_indices(n, rng, strata, clusters))
        if v is None or not np.isfinite(v):
            undefined += 1
        else:
            draws.append(v)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2]) if draws else (np.nan, np.nan)
    out = {
        "estimate": None if point is None else float(point),
        "lo": float(lo), "hi": float(hi), "level": 1 - alpha,
        "n": n, "n_boot": n_boot, "seed": seed, "undefined_resamples": undefined,
        "method": "percentile",
        "unit": _unit(strata, clusters),
    }  # fmt: skip
    return out, draws


def _unit(strata: Sequence[Hashable] | None, clusters: Sequence[Hashable] | None) -> str:
    if clusters is not None:
        return "cluster"
    return "stratified" if strata is not None else "row"


def paired_bootstrap_diff(
    stat_a: Stat,
    stat_b: Stat,
    n: int,
    *,
    p_value: bool = False,
    strata: Sequence[Hashable] | None = None,
    clusters: Sequence[Hashable] | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Bootstrap of ``stat_a - stat_b`` on the same resampled rows (ablations: control minus
    variant).

    With ``p_value=True`` it adds a two-sided bootstrap p from the same draws (ANALYSIS_PLAN,
    15 Dec 2026, ablation 5): ``p = (k + 1) / (B + 1)`` with ``B`` the defined draws and
    ``k = min(B, 2 * min(#draws <= 0, #draws >= 0))``; a draw equal to 0 counts on both sides.
    ``no_draw_crosses_0`` marks the floor ``1 / (B + 1)`` (shown as "< 1/B")."""
    out, draws = paired_bootstrap_draws(
        stat_a, stat_b, n, strata=strata, clusters=clusters, n_boot=n_boot, seed=seed, alpha=alpha
    )
    if p_value:
        out.update(bootstrap_p(draws))
    return out


def paired_bootstrap_draws(
    stat_a: Stat,
    stat_b: Stat,
    n: int,
    *,
    strata: Sequence[Hashable] | None = None,
    clusters: Sequence[Hashable] | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    alpha: float = ALPHA,
) -> tuple[dict[str, Any], list[float]]:
    """``paired_bootstrap_diff`` without a p, together with its defined draws (for a p rule of
    the caller's own pre-registration, e.g. ``share_p``)."""
    out, draws = _bootstrap(
        lambda idx: _diff(stat_a(idx), stat_b(idx)), n, strata, clusters, n_boot, seed, alpha
    )
    out["excludes_zero"] = bool(out["lo"] > 0 or out["hi"] < 0)
    return out, draws


def bootstrap_p(draws: Sequence[float]) -> dict[str, Any]:
    """Two-sided bootstrap p of a difference: ``(k + 1) / (B + 1)``, ``k`` as in
    ``paired_bootstrap_diff``."""
    d = np.asarray(draws, dtype=float)
    b = int(d.size)
    if b == 0:
        raise ValueError("no defined bootstrap draws")
    k = min(b, 2 * min(int(np.sum(d <= 0)), int(np.sum(d >= 0))))
    return {
        "p": (k + 1) / (b + 1), "k": k, "b_defined": b, "no_draw_crosses_0": k == 0,
        "p_rule": "(k+1)/(B+1), k = min(B, 2*min(#<=0, #>=0))",
    }  # fmt: skip


def share_p(draws: Sequence[float]) -> dict[str, Any]:
    """Two-sided bootstrap p of ablation 2 (ANALYSIS_PLAN, 15 Dec 2026, Tranche 2):
    ``p = min(1, 2 * min(share of draws <= 0, share of draws >= 0))`` over the defined draws."""
    d = np.asarray(draws, dtype=float)
    b = int(d.size)
    if b == 0:
        raise ValueError("no defined bootstrap draws")
    le, ge = float(np.mean(d <= 0)), float(np.mean(d >= 0))
    return {"p": min(1.0, 2 * min(le, ge)), "share_le_0": le, "share_ge_0": ge, "b_defined": b,
            "p_rule": "min(1, 2*min(share<=0, share>=0))"}  # fmt: skip


def share_p_holm_floor(m: int, n_boot: int = N_BOOT) -> float:
    """Upper bound on a Holm-adjusted share-rule p when no draw crosses 0: the smallest
    non-zero two-sided p is 2 / B, and Holm multiplies it by at most ``m``."""
    return m * 2 / n_boot


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


# ---- metrics as statistics of an index -----------------------------------------------------


def mean_over_groups(correct: Sequence[bool], groups: Sequence[Hashable]) -> Stat:
    """Accuracy per group, then their mean (P1: the mean over generators, the CP4 definition)."""
    c = np.asarray(correct, dtype=float)
    g = np.asarray(groups, dtype=object)

    def stat(idx: np.ndarray) -> float | None:
        gi = g[idx]
        accs = [c[idx][gi == k].mean() for k in dict.fromkeys(gi)]
        return float(np.mean(accs)) if accs else None

    return stat


def pooled_pixel(
    tp: Sequence[int], fp: Sequence[int], fn: Sequence[int], metric: str = "iou"
) -> Stat:
    """Pooled edited-class IoU or F1 from the summed counts of the selected images; pixels are
    never resampled (section 2)."""
    tp_, fp_, fn_ = (np.asarray(x, dtype=float) for x in (tp, fp, fn))
    if metric not in ("iou", "f1"):
        raise ValueError(metric)

    def stat(idx: np.ndarray) -> float | None:
        t, f, n = tp_[idx].sum(), fp_[idx].sum(), fn_[idx].sum()
        num, den = (t, t + f + n) if metric == "iou" else (2 * t, 2 * t + f + n)
        if den == 0:
            return None
        return float(num / den)

    return stat


# ---- section 3: tests ----------------------------------------------------------------------


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on the same images: a binomial test of the discordant pairs."""
    a, b = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("the two systems must be scored on the same images")
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = only_a + only_b
    p = 1.0 if n == 0 else float(sps.binomtest(only_a, n, 0.5, alternative="two-sided").pvalue)
    return {"n": int(a.size), "a_only_correct": only_a, "b_only_correct": only_b,
            "discordant": n, "p": p, "test": "McNemar exact, two-sided"}  # fmt: skip


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order (one family per table)."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return [float(x) for x in adj]


# ---- section 4: diagnostics ----------------------------------------------------------------


def ece(
    p_positive: Sequence[float], label: Sequence[bool], n_bins: int = ECE_BINS
) -> dict[str, Any]:
    """Expected calibration error of a binary score (diagnostic): confidence = max(p, 1 - p),
    correct = (p >= 0.5) == label, equal-width confidence bins over [0.5, 1]."""
    p = np.asarray(p_positive, dtype=float)
    y = np.asarray(label, dtype=bool)
    conf = np.maximum(p, 1 - p)
    correct = (p >= THRESHOLD) == y
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    bins, total = [], 0.0
    for k in range(n_bins):
        last = k == n_bins - 1
        m = (conf >= edges[k]) & ((conf <= edges[k + 1]) if last else (conf < edges[k + 1]))
        if m.any():
            gap = abs(correct[m].mean() - conf[m].mean())
            total += gap * m.sum() / p.size
            bins.append({
                "lo": float(edges[k]), "hi": float(edges[k + 1]), "n": int(m.sum()),
                "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean()),
            })  # fmt: skip
    return {"ece": float(total), "n_bins": n_bins, "bins": bins, "diagnostic": True}


def threshold_sensitivity(
    p_positive: Sequence[float],
    label: Sequence[bool],
    thresholds: Sequence[float] = tuple(np.round(np.arange(0.1, 0.91, 0.05), 2)),
) -> dict[str, Any]:
    """Accuracy at other thresholds (diagnostic); 0.5 stays the reported operating point."""
    p = np.asarray(p_positive, dtype=float)
    y = np.asarray(label, dtype=bool)
    rows = [{"threshold": float(t), "accuracy": float(((p >= t) == y).mean())} for t in thresholds]
    return {"rows": rows, "reported_threshold": THRESHOLD, "diagnostic": True}


COVERAGES = tuple(np.round(np.arange(0.1, 1.01, 0.1), 2))


def risk_coverage(
    p_positive: Sequence[float],
    label: Sequence[bool],
    coverages: Sequence[float] = COVERAGES,
) -> dict[str, Any]:
    """Selective accuracy vs coverage (diagnostic; amendment of 7 Dec 2026). Images are ranked by
    confidence max(p, 1 - p), most confident first (ties keep their input order); at coverage c the
    ceil(c * n) most confident images are kept and their accuracy at the 0.5 threshold is
    reported.
    AURC is the mean selective risk (1 - accuracy) over every k = 1..n. Images are pooled; on
    the frozen P1 subset every generator and label has the same count, so pooling weighs them
    equally."""
    p = np.asarray(p_positive, dtype=float)
    y = np.asarray(label, dtype=bool)
    n = p.size
    if n == 0:
        raise ValueError("risk_coverage needs at least one image")
    order = np.argsort(-np.maximum(p, 1 - p), kind="stable")
    correct = ((p >= THRESHOLD) == y)[order]
    cum_acc = np.cumsum(correct) / np.arange(1, n + 1)
    rows = []
    for c in coverages:
        k = max(1, int(np.ceil(float(c) * n - 1e-9)))
        rows.append({"coverage": float(c), "images": k, "accuracy": float(cum_acc[k - 1]),
                     "risk": float(1 - cum_acc[k - 1])})  # fmt: skip
    return {"rows": rows, "aurc": float((1 - cum_acc).mean()), "images": n,
            "confidence": "max(p, 1 - p)", "diagnostic": True}  # fmt: skip
