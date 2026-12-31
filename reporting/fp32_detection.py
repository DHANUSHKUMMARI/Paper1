"""The full-fp32 detection run against NPR and AIDE on P1 (ANALYSIS_PLAN, 31 Dec 2026; post hoc;
notebook 45b). Fixed before the run:

- **Systems:** the detection model and its CLIP probe in bf16 (the record) and fp32 (notebook
  45), NPR and AIDE (their saved scores; they do not change with our precision).
- **Metrics per set (raw, harmonized):** mean accuracy (mean over generators of per-generator
  accuracy, 1 - P(real) >= 0.5), each generator's accuracy, generated recall and real accuracy
  (descriptive).
- **Intervals:** percentile bootstrap, 10,000 resamples, seed 42, stratified by generator x
  label. Every system and every difference uses the same draws, so each difference is paired;
  the draws are ``stats.resample_indices``'s (a test checks they are identical).
- **Lead rule (Dhanush):** a lead of the detection model over NPR or AIDE is claimed only if the
  paired 95% interval lies above 0 in both bf16 and fp32 (:func:`reading`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from reporting import phase_c_stats as pcs
from reporting import stats

PRECISIONS = ("bf16", "fp32")
BASELINES = ("npr", "aide")
LEAD_METRIC = "mean_acc"
DESCRIPTIVE = ("real_acc",)  # reported, never read for a lead


def aligned(
    sources: Mapping[str, tuple[Sequence[Mapping[str, str]], str]], version: str
) -> dict[str, Any]:
    """``sources[system] = (csv rows, head)``: the rows of ``version`` aligned on the first
    system's image order. Raises unless every system has the same images, generators and labels."""
    names = list(sources)
    first = pcs.p1_rows(*sources[names[0]], version)
    order = first["uid"]
    if len(set(order)) != order.size or not order.size:
        raise ValueError(f"{names[0]} {version}: duplicate or no images")
    correct = {}
    for s in names:
        d = pcs.p1_rows(*sources[s], version)
        by = {u: i for i, u in enumerate(d["uid"])}
        if set(by) != set(order) or len(by) != d["uid"].size:
            raise ValueError(f"{s} {version}: not the same images as {names[0]}")
        ix = np.array([by[u] for u in order])
        if not (np.array_equal(d["generator"][ix], first["generator"])
                and np.array_equal(d["fake"][ix], first["fake"])):  # fmt: skip
            raise ValueError(f"{s} {version}: generator or label differs on a shared image")
        correct[s] = d["correct"][ix].astype(float)
    return {
        "uid": order,
        "generator": first["generator"],
        "fake": first["fake"],
        "correct": correct,
    }


def draws(
    strata: Sequence[Any], n_boot: int = stats.N_BOOT, seed: int = stats.SEED
) -> Iterator[np.ndarray]:
    """The index draws of ``stats._bootstrap`` with these strata (groups built once)."""
    groups = stats._groups(strata)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([g[rng.integers(0, g.size, size=g.size)] for g in groups])


def _cells(gen: np.ndarray, fake: np.ndarray) -> tuple[np.ndarray, list[str]]:
    gens = sorted(set(gen.tolist()))
    code = np.array([gens.index(g) for g in gen]) * 2 + fake.astype(int)
    return code, gens


def _metrics(sums: np.ndarray, counts: np.ndarray, gens: list[str]) -> dict[str, float]:
    """From per-cell correct sums and image counts (cell = generator * 2 + fake)."""
    s, n = sums.reshape(-1, 2), counts.reshape(-1, 2)
    per = s.sum(1) / n.sum(1)
    out = {f"acc/{g}": float(per[i]) for i, g in enumerate(gens)}
    out["mean_acc"] = float(per.mean())
    out["generated_recall"] = float(s[:, 1].sum() / n[:, 1].sum())
    out["real_acc"] = float(s[:, 0].sum() / n[:, 0].sum())
    return out


def bootstrap(
    data: Mapping[str, Any],
    pairs: Mapping[str, tuple[str, str]],
    n_boot: int = stats.N_BOOT,
    seed: int = stats.SEED,
    alpha: float = stats.ALPHA,
) -> dict[str, Any]:
    """Every system's metrics and every ``pairs[name] = (a, b)`` difference ``a - b``, with
    percentile intervals from one set of stratified draws."""
    code, gens = _cells(data["generator"], data["fake"])
    k = 2 * len(gens)
    counts = np.bincount(code, minlength=k).astype(float)
    if (counts == 0).any():
        raise ValueError("a generator x label cell is empty")
    systems = list(data["correct"])
    point = {
        s: _metrics(np.bincount(code, weights=c, minlength=k), counts, gens)
        for s, c in data["correct"].items()
    }
    metrics = list(point[systems[0]])
    acc = {s: {m: np.empty(n_boot) for m in metrics} for s in systems}
    strata = [f"{g}|{f}" for g, f in zip(data["generator"], data["fake"], strict=True)]
    for b, idx in enumerate(draws(strata, n_boot, seed)):
        cnt = np.bincount(code[idx], minlength=k).astype(float)  # constant: within-strata draws
        for s in systems:
            v = _metrics(
                np.bincount(code[idx], weights=data["correct"][s][idx], minlength=k), cnt, gens
            )
            for m in metrics:
                acc[s][m][b] = v[m]
    q = [alpha / 2, 1 - alpha / 2]

    def ci(est: float, d: np.ndarray) -> dict[str, Any]:
        lo, hi = np.quantile(d, q)
        return {"estimate": est, "lo": float(lo), "hi": float(hi),
                "excludes_zero": bool(lo > 0 or hi < 0)}  # fmt: skip

    out_s = {s: {m: ci(point[s][m], acc[s][m]) for m in metrics} for s in systems}
    for v in out_s.values():
        for d in v.values():
            d.pop("excludes_zero")
    out_p = {
        name: {m: ci(point[a][m] - point[b][m], acc[a][m] - acc[b][m]) for m in metrics}
        for name, (a, b) in pairs.items()
    }
    return {
        "images": int(len(code)), "generators": gens, "systems": out_s, "differences": out_p,
        "n_boot": n_boot, "seed": seed, "level": 1 - alpha, "method": "percentile",
        "unit": "stratified (generator x label)", "paired": "the same draws for every system",
    }  # fmt: skip


def reading(bf16: Mapping[str, Any], fp32: Mapping[str, Any]) -> str:
    """Dhanush's rule: a lead only if the interval is above 0 in both precisions."""
    above = [d["lo"] > 0 for d in (bf16, fp32)]
    below = [d["hi"] < 0 for d in (bf16, fp32)]
    if all(above):
        return "lead (above 0 in both precisions)"
    if all(below):
        return "deficit (below 0 in both precisions)"
    if any(above) or any(below):
        return "no lead claimed: depends on the precision"
    return "no lead claimed: the interval includes 0 in both precisions"


def pairs() -> dict[str, tuple[str, str]]:
    out = {}
    for p in PRECISIONS:
        for b in BASELINES:
            out[f"detection_{p}-{b}"] = (f"detection_{p}", b)
        out[f"detection_{p}-probe_{p}"] = (f"detection_{p}", f"probe_{p}")
    out["detection_fp32-detection_bf16"] = ("detection_fp32", "detection_bf16")
    out["probe_fp32-probe_bf16"] = ("probe_fp32", "probe_bf16")
    return out


def analyse(
    rows: Mapping[str, Mapping[str, Sequence[Mapping[str, str]]]],
    *,
    heads: Mapping[str, str] | None = None,
    n_boot: int = stats.N_BOOT,
    seed: int = stats.SEED,
) -> dict[str, Any]:
    """``rows[version][source]``: CSV rows, sources ``bf16``, ``fp32`` (our P1 CSVs, heads
    ``detection`` and ``detection_probe``), ``npr`` and ``aide``. Per version: every system with
    its interval, the differences and the lead reading per metric."""
    heads = dict(
        heads or {"model": "detection", "probe": "detection_probe", "npr": "npr", "aide": "aide"}
    )
    out: dict[str, Any] = {}
    for version, src in rows.items():
        sources = {}
        for p in PRECISIONS:
            sources[f"detection_{p}"] = (src[p], heads["model"])
            sources[f"probe_{p}"] = (src[p], heads["probe"])
        for b in BASELINES:
            sources[b] = (src[b], heads[b])
        res = bootstrap(aligned(sources, version), pairs(), n_boot, seed)
        lead = {}
        for b in BASELINES:
            lead[b] = {}
            for m in res["differences"][f"detection_bf16-{b}"]:
                d16, d32 = (res["differences"][f"detection_{p}-{b}"][m] for p in PRECISIONS)
                lead[b][m] = {
                    "bf16": d16,
                    "fp32": d32,
                    "reading": None if m in DESCRIPTIVE else reading(d16, d32),
                }
        res["lead"] = lead
        out[version] = res
    return out


def table(result: Mapping[str, Any], metric: str = LEAD_METRIC) -> list[dict[str, Any]]:
    """Side-by-side rows (set, comparison, bf16 [CI], fp32 [CI], reading) for one metric."""
    out = []
    for version, res in result.items():
        for b, by_m in res["lead"].items():
            r = by_m[metric]
            out.append({
                "set": version, "comparison": f"detection - {b}",
                "bf16": [r["bf16"]["estimate"], r["bf16"]["lo"], r["bf16"]["hi"]],
                "fp32": [r["fp32"]["estimate"], r["fp32"]["lo"], r["fp32"]["hi"]],
                "reading": r["reading"],
            })  # fmt: skip
    return out
