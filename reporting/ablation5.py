"""Ablation 5 statistics (docs/ANALYSIS_PLAN.md, 15 Dec 2026 clarification), from notebook 18c's
per-image rows (``eviground.explain.ablation5.per_image``).

- **Primary metric:** HR-GT. **Holm family of 3**, each grounded final - variant on its own set:
  no verifier (P6), fixed template (P6), LLM shown the image (P6_mllm).
- **Flagged SID-Set masks** are excluded from every comparison; ``n`` is counted after exclusion
  and is the same on both sides (the same images).
- **Paired bootstrap**, 10,000 resamples, seed 42, the image as unit. Each draw pools the counts
  of the resampled images (sum of wrong / sum of checkable), never a mean of per-image rates;
  images with 0 checkable claims of a kind stay in. ``p = (k + 1) / (B + 1)``
  (``stats.bootstrap_p``), Holm over the 3.
- **Sign:** diff = grounded final - variant. Lower HR-GT is better, so a negative HR-GT diff
  means the grounded final report is better. (For verdict accuracy, higher is better.)
- **Descriptive** (CIs, no tests): verdict accuracy and the verdict / region split for the
  family comparisons; the as-run template; the image baseline with all boxes scored; the
  common-subset sensitivity (no verifier and fixed template on the P6_mllm images); the level of
  every metric per variant.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from reporting import stats

CONTROL = "grounded_final"
# metric -> (numerator column, denominator column); "one" counts images
METRICS = {
    "hr_gt": ("wrong", "checkable"),
    "verdict_accuracy": ("verdict_right", "one"),
    "verdict_claims": ("verdict_wrong", "one"),
    "region_claims": ("region_wrong", "region_checkable"),
}
PRIMARY = "hr_gt"
SPLIT = ("verdict_accuracy", "verdict_claims", "region_claims")
FAMILY = (
    {"id": "no_verifier", "variant": "no_verifier", "set": "P6"},
    {"id": "template_fixed", "variant": "template_fixed", "set": "P6"},
    {"id": "image_shown", "variant": "image_baseline", "set": "P6_mllm"},
)
EXTRA = (
    {"id": "template_as_run", "variant": "template_as_run", "set": "P6",
     "note": "as run in Phase D: broke rule (c); descriptive only"},
    {"id": "image_shown_all_boxes", "variant": "image_baseline_all_boxes", "set": "P6_mllm",
     "note": "every boxed claim scored (sensitivity); descriptive only"},
    {"id": "common_no_verifier", "variant": "no_verifier", "set": "P6_mllm",
     "note": "common-subset sensitivity; descriptive only"},
    {"id": "common_template_fixed", "variant": "template_fixed", "set": "P6_mllm",
     "note": "common-subset sensitivity; descriptive only"},
)  # fmt: skip
LEVELS = {
    "P6": ("grounded_final", "no_verifier", "template_fixed", "template_as_run"),
    "P6_mllm": ("grounded_final", "no_verifier", "template_fixed", "template_as_run",
                "image_baseline", "image_baseline_all_boxes"),
}  # fmt: skip
SIGN = ("diff = grounded final - variant; HR-GT and claim rates: lower is better, so negative "
        "= grounded final better; verdict accuracy: higher is better")  # fmt: skip
CSV_FIELDS = ("uid", "variant", "flagged", "checkable", "wrong", "no_region", "verdict_wrong",
              "region_checkable", "region_wrong", "verdict_right")  # fmt: skip


def _rows_on(rows: Sequence[Mapping[str, Any]], variant: str, uids: Sequence[str]) -> list:
    by_uid = {r["uid"]: r for r in rows if r["variant"] == variant}
    missing = [u for u in uids if u not in by_uid]
    if missing:
        raise ValueError(f"{variant}: no row for {len(missing)} images, e.g. {missing[0]}")
    return [by_uid[u] for u in uids if not by_uid[u]["flagged"]]


def _ratio(rows: Sequence[Mapping[str, Any]], metric: str) -> stats.Stat:
    num_k, den_k = METRICS[metric]
    num = np.asarray([r[num_k] for r in rows], dtype=float)
    den = np.ones(len(rows)) if den_k == "one" else np.asarray([r[den_k] for r in rows], float)

    def stat(idx: np.ndarray) -> float | None:
        d = den[idx].sum()
        return float(num[idx].sum() / d) if d else None

    return stat


def _paired(rows, comp, metric, *, n_boot, seed, p_value) -> dict[str, Any]:
    uids = comp["uids"]
    ctrl, var = _rows_on(rows, CONTROL, uids), _rows_on(rows, comp["variant"], uids)
    if [r["uid"] for r in ctrl] != [r["uid"] for r in var]:
        raise ValueError(f"{comp['id']}: control and variant are not on the same images")
    n = len(ctrl)
    a, b = _ratio(ctrl, metric), _ratio(var, metric)
    out = stats.paired_bootstrap_diff(a, b, n, n_boot=n_boot, seed=seed, p_value=p_value)
    full = np.arange(n)
    return {"id": comp["id"], "variant": comp["variant"], "set": comp["set"], "metric": metric,
            "n": n, "control_value": a(full), "variant_value": b(full), **out,
            **({"note": comp["note"]} if "note" in comp else {})}  # fmt: skip


def analyse(
    rows: Sequence[Mapping[str, Any]],
    sets: Mapping[str, Sequence[str]],
    *,
    n_boot: int = stats.N_BOOT,
    seed: int = stats.SEED,
) -> dict[str, Any]:
    """The family (Holm over 3), the descriptive comparisons and the levels. ``sets`` maps
    "P6" and "P6_mllm" to their image ids (flagged ones included; they are dropped here)."""
    kw = {"n_boot": n_boot, "seed": seed}
    family = [_paired(rows, {**c, "uids": sets[c["set"]]}, PRIMARY, p_value=True, **kw)
              for c in FAMILY]  # fmt: skip
    for f, adj in zip(family, stats.holm([f["p"] for f in family]), strict=True):
        f["p_holm"] = adj
        f["p_display"] = f"< 1/{f['b_defined']:,}" if f["no_draw_crosses_0"] else f["p"]
    descriptive = [_paired(rows, {**c, "uids": sets[c["set"]]}, m, p_value=False, **kw)
                   for c in FAMILY for m in SPLIT]  # fmt: skip
    descriptive += [_paired(rows, {**c, "uids": sets[c["set"]]}, m, p_value=False, **kw)
                    for c in EXTRA for m in (PRIMARY, *SPLIT)]  # fmt: skip
    levels = []
    for s, variants in LEVELS.items():
        for v in variants:
            vr = _rows_on(rows, v, sets[s])
            for m in (PRIMARY, *SPLIT):
                ci = stats.bootstrap_ci(_ratio(vr, m), len(vr), **kw)
                levels.append({"variant": v, "set": s, "metric": m, **ci})
    n = {c["id"]: c["n"] for c in family}
    n.update({c["id"]: c["n"] for c in descriptive if c["metric"] == PRIMARY})
    return {
        "primary_metric": PRIMARY, "sign": SIGN, "control": CONTROL,
        "family": family, "holm": {"family": [c["id"] for c in FAMILY], "size": len(FAMILY)},
        "descriptive": descriptive, "levels": levels, "n": n,
        "unit": "image", "excluded": "flagged SID-Set masks (p6cache.is_aspect_mismatched)",
        "n_boot": n_boot, "seed": seed,
        "two_sd_condition": "does not apply: one deterministic LLM run (temperature 0); the "
                            "3-seed SD is detector variance",
        "limitation": "LLM run-to-run variance not measured",
    }  # fmt: skip
