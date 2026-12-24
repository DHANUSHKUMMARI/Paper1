"""Notebook 20: ``RESULTS.md`` — every output's sources (file, key, SHA-256) and the claims–evidence
matrix for contributions C1–C4 (docs/ANALYSIS_PLAN.md §5; research spec §11: C1 by P1–P5, C2 and
C3 by P6 and ablation 5, C4 by the full experiment set including P7).

A status is read from the result files: a recorded verdict ("PASS"/"FAIL"), a recorded boolean,
or PENDING when the input does not exist yet. Nothing is decided here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from reporting import registry, tables

# ablation 5 criteria (ANALYSIS_PLAN, 15 Dec 2026 clarification)
A5_DIFF_RULE = (
    "paired bootstrap over images, 95% CI; negative = grounded final better (ANALYSIS_PLAN "
    "15 Dec 2026)"
)
A5_HOLM_RULE = "Holm over the 3 HR-GT comparisons; p = (k + 1) / (B + 1), B = 10,000"

# (contribution, experiment, table, row, metric, pre-registered criterion)
C4_P7 = "P7 metrics on Claims-Edit (Phase C cp8 block)"
C4_P7_RULE = (
    "reported, no threshold; ACC, pixel F1, HR-GT, CC as pre-registered, no tuning on the set"
)
P4_RULE = "reported, no threshold (spec P4); image bootstrap 95% CI"

MATRIX: tuple[tuple[str, str, str, str, str, str], ...] = (
    (
        "C1",
        "P1 cross-generator detection, test subset (Phase C)",
        "phase_c_test",
        "P1 detection",
        "mean_acc_estimate",
        "mean accuracy > 0.721 and > the CLIP probe (CP4 G1)",
    ),
    (
        "C1",
        "P1 detection model vs its CLIP probe, test (McNemar, Holm)",
        "phase_c_test",
        "P1 detection",
        "vs_probe_p_holm",
        "same images, threshold 0.5; reported with both mean accuracies and CIs",
    ),
    (
        "C1",
        "P2 edit localization, unseen editors, test (Phase C)",
        "phase_c_test",
        "P2 unified_s42 all",
        "iou_estimate",
        "pooled edited IoU, reported with CI (CP4 G2 bar 0.80 on dev); counts checked against the "
        "main run pooled, per image id and label, not per image (ANALYSIS_PLAN 7 Dec 2026)",
    ),
    (
        "C1",
        "CP4 gate on the dev split (L4)",
        "cp4_dev",
        "CP4 gate",
        "verdict",
        "G1: P1 dev mean accuracy > 0.721 and > probe; G2: P2 dev edited IoU ≥ 0.80; RF",
    ),
    (
        "C2",
        "CP6 criterion 1: every final claim passes the verifier (P6)",
        "explanations",
        "P6 final reports",
        "criterion_1_passes",
        "0 failing claims in 1,500 final reports",
    ),
    (
        "C2",
        "CP6 criterion 2: 30 reports read beside the image",
        "explanations",
        "P6 30 reports read",
        "criterion_2_passes",
        "0 unsupported reports among the 30 read (Dhanush's read)",
    ),
    (
        "C2",
        "Ablation 5 (CP9): HR-GT, grounded final − no verifier, P6",
        "ablation5",
        "no_verifier on P6 (Holm family)",
        "diff_hr_gt",
        A5_DIFF_RULE,
    ),
    (
        "C2",
        "Ablation 5 (CP9): Holm p, grounded final − no verifier, P6",
        "ablation5",
        "no_verifier on P6 (Holm family)",
        "p_holm",
        A5_HOLM_RULE,
    ),
    (
        "C2",
        "Ablation 5 (CP9): HR-GT, grounded final − fixed template, P6",
        "ablation5",
        "template_fixed on P6 (Holm family)",
        "diff_hr_gt",
        A5_DIFF_RULE,
    ),
    (
        "C2",
        "Ablation 5 (CP9): Holm p, grounded final − fixed template, P6",
        "ablation5",
        "template_fixed on P6 (Holm family)",
        "p_holm",
        A5_HOLM_RULE,
    ),
    (
        "C2",
        "Ablation 5 (CP9): HR-GT, grounded final − LLM shown the image, P6_mllm",
        "ablation5",
        "image_shown on P6_mllm (Holm family)",
        "diff_hr_gt",
        A5_DIFF_RULE,
    ),
    (
        "C2",
        "Ablation 5 (CP9): Holm p, grounded final − LLM shown the image, P6_mllm",
        "ablation5",
        "image_shown on P6_mllm (Holm family)",
        "p_holm",
        A5_HOLM_RULE,
    ),
    (
        "C3",
        "CP5 on validation (EPG, randomization, pixel deletion)",
        "faithfulness",
        "validation",
        "cp5_verdict",
        "EPG ratio ≥ 1.5 (p < 0.01), SSIM < 0.5, deletion < random",
    ),
    (
        "C3",
        "CP5 token deletion, decoder map, P6 all",
        "faithfulness",
        "P6 all decoder",
        "token_deletion_verdict",
        "map AUC below random, one-sided Wilcoxon p < 0.01",
    ),
    (
        "C3",
        "CP5 token deletion, Grad-CAM++, P6 all",
        "faithfulness",
        "P6 all gradcam",
        "token_deletion_verdict",
        "map AUC below random, one-sided Wilcoxon p < 0.01",
    ),
    (
        "C1",
        "P4 Chameleon, unified model accuracy (Phase C)",
        "p4_ours",
        "unified model, seed 42",
        "acc",
        P4_RULE,
    ),  # fmt: skip
    (
        "C1",
        "P4 Chameleon, detection model accuracy (Phase C)",
        "p4_ours",
        "detection model, seed 42",
        "acc",
        P4_RULE,
    ),  # fmt: skip
    (
        "C4",
        "CP8 Claims-Edit generation (P7 set)",
        "cp8_generation",
        "Claims-Edit",
        "drop_rule_pass",
        "≤ 10% of the 150 pairs dropped",
    ),
    (
        "C4",
        C4_P7,
        "",
        "",
        "",
        "ACC, pixel F1, HR-GT, CC; no tuning on the set",
    ),
)

# experiments decided "not run" in a dated ANALYSIS_PLAN amendment: shown as NOT RUN with the reason
NOT_RUN: dict[str, str] = {
    C4_P7: (
        "not run: CP8 failed its pre-registered drop rule (ANALYSIS_PLAN amendment of 15 Dec 2026)"
    ),
}


def status(value: Any) -> str:
    if value is None or registry.is_pending(value):
        return "PENDING"
    if isinstance(value, bool):
        return "PASS" if value else "FAIL"
    if isinstance(value, str) and value.upper() in ("PASS", "FAIL"):
        return value.upper()
    return "REPORTED"


def _find(
    all_rows: Mapping[str, Sequence[Mapping[str, Any]]], table: str, label: str, metric: str
) -> Mapping[str, Any] | None:
    for r in all_rows.get(table, ()):
        if r["row"] == label and r["metric"] == metric:
            return r
    return None


CI_SUFFIX = "_estimate"
CI_PENDING = "CI PENDING"
# metrics whose CI ends are named rows of their own table, not ``<stem>_lo`` / ``<stem>_hi``
CI_ENDS: dict[tuple[str, str], tuple[str, str]] = {
    ("ablation5", "diff_hr_gt"): ("ci_lo", "ci_hi"),
    ("p4_ours", "acc"): ("acc_ci_lo", "acc_ci_hi"),
}


def _ci(
    all_rows: Mapping[str, Sequence[Mapping[str, Any]]], table: str, label: str, metric: str
) -> tuple[Any, Any] | str | None:
    """For an ``*_estimate`` metric (ANALYSIS_PLAN §5: the matrix gives the value with its CI): the
    95% CI from the table's own ``_lo`` / ``_hi`` rows (or its ``CI_ENDS`` rows), or ``CI_PENDING``
    when either is missing or PENDING. Never computed here. ``None`` for a metric with no CI (a
    verdict, a p-value)."""
    if (table, metric) in CI_ENDS:
        names = CI_ENDS[(table, metric)]
    elif metric.endswith(CI_SUFFIX):
        stem = metric[: -len(CI_SUFFIX)]
        names = (f"{stem}_lo", f"{stem}_hi")
    else:
        return None
    ends = [_find(all_rows, table, label, n) for n in names]
    vals = [r["value"] if r else None for r in ends]
    if any(v is None or registry.is_pending(v) for v in vals):
        return CI_PENDING
    return vals[0], vals[1]


# rows added after the results tag (v1.0-results), rendered only when their table is among the
# written outputs, so a rebuild against the tagged RESULTS.md (notebook 29) stays line-for-line
MATRIX_POST_TAG: tuple[tuple[str, str, str, str, str, str], ...] = (
    (
        "C1",
        "P2 edit localization, unseen editors, test, other 80% (main P2 result)",
        "p2_rest",
        "P2 unified_s42 rest",
        "iou_estimate",
        "pooled edited IoU with CI on the 1,948 P2 images outside the CP4 dev hold-out, as the "
        "RESEARCH_SPEC CP4 rule requires once a fix is used (ANALYSIS_PLAN 23 Dec 2026); the "
        "full-set row above is secondary",
    ),
    # the Claims-Edit rebuild (C4; ANALYSIS_PLAN 23 Dec 2026), after the first build failed
    (
        "C4",
        "CP8 Claims-Edit rebuild generation (P7 set; pre-registered 23 Dec 2026)",
        "p7_generation",
        "Claims-Edit rebuild",
        "drop_rule_pass",
        "≤ 15 of the 150 pairs dropped (≤ 10%)",
    ),
    *(
        (
            "C4",
            f"P7 {what} on the Claims-Edit rebuild (unified model, seed 42)",
            table,
            row,
            metric,
            C4_P7_RULE,
        )
        for what, table, row, metric in (
            ("ACC", "p7_scoring", tables.P7_ROW, "acc"),
            ("pixel F1 (pooled)", "p7_scoring", tables.P7_ROW, "f1_pooled"),
            ("HR-GT, grounded reports", "p7_reports", "grounded_final, all", "hr_gt"),
            ("CC", "p7_scoring", tables.P7_ROW, "cc"),
        )
    ),  # fmt: skip
)


# the tagged rows a post-tag row supersedes: relabelled (never removed), and only when every table
# the new label refers to is among the written outputs
SECONDARY_WHEN_POST_TAG: dict[str, tuple[str, tuple[str, ...]]] = {
    "P2 edit localization, unseen editors, test (Phase C)": (
        "P2 edit localization, unseen editors, test, all 2,434 images including the CP4 dev "
        "hold-out (secondary; the main P2 result is the other-80% row below)",
        ("p2_rest",),
    ),
    "CP8 Claims-Edit generation (P7 set)": (
        "CP8 Claims-Edit generation, first build (P7 set; failed, 15 Dec 2026)",
        ("p7_generation",),
    ),
    C4_P7: (
        "P7 metrics on the first Claims-Edit build (not run; the rebuild's rows are below)",
        ("p7_scoring", "p7_reports"),
    ),
}


def matrix(
    all_rows: Mapping[str, Sequence[Mapping[str, Any]]], outputs: Mapping[str, str] | None = None
) -> list[dict[str, Any]]:
    shown = set(outputs or ())
    extra = tuple(m for m in MATRIX_POST_TAG if m[2] in shown)
    rows = []
    for c, experiment, table, label, metric, criterion in (*MATRIX, *extra):
        r = _matrix_row(all_rows, c, experiment, table, label, metric, criterion)
        new, needs = SECONDARY_WHEN_POST_TAG.get(experiment, (experiment, ()))
        if needs and shown.issuperset(needs):
            r["experiment"] = new
        rows.append(r)
    return rows


def _matrix_row(
    all_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    c: str,
    experiment: str,
    table: str,
    label: str,
    metric: str,
    criterion: str,
) -> dict[str, Any]:
    """One claims-matrix row: NOT RUN, the table value with its CI, or PENDING."""
    if experiment in NOT_RUN:
        return _not_run(c, experiment, criterion)
    r = _find(all_rows, table, label, metric) if table else None
    value = r["value"] if r else registry.pending(experiment, "no result file yet")
    return {
        "contribution": c,
        "experiment": experiment,
        "criterion": criterion,
        "value": value,
        "ci": _ci(all_rows, table, label, metric) if r else None,
        "status": status(value),
        "source": r["source"] if r else "",
        "sha256": r["sha256"] if r else "",
    }


def _not_run(c: str, experiment: str, criterion: str) -> dict[str, Any]:
    return {
        "contribution": c,
        "experiment": experiment,
        "criterion": criterion,
        "value": NOT_RUN[experiment],
        "ci": None,
        "status": "NOT RUN",
        "source": "docs/ANALYSIS_PLAN.md",
        "sha256": "",
    }


def _value_text(v: Any, ci: tuple[Any, Any] | str | None = None) -> str:
    if registry.is_pending(v):
        return f"PENDING ({v['why']})"
    text = tables.fmt_float(v) if isinstance(v, float) else str(v)
    if ci == CI_PENDING:
        return f"{text} [{CI_PENDING}]"
    if ci is not None:
        lo, hi = (tables.fmt_float(x) if isinstance(x, float) else str(x) for x in ci)
        return f"{text} [{lo}, {hi}]"
    return text


def render(
    all_rows: Mapping[str, Sequence[Mapping[str, Any]]], outputs: Mapping[str, str], generated: str
) -> str:
    """``outputs``: table name -> the CSV/TeX files written for it."""
    lines = [
        "# EviGround results",
        "",
        f"Generated by notebook 20 ({generated}) from the input registry "
        "(`reporting/inputs.py`, `reporting/phase_c_stats.py`). Do not edit by hand.",
        "",
        "## Claims–evidence matrix (C1–C4)",
        "",
        "| C | Experiment | Value [95% CI] | Pre-registered criterion | Status "
        "| Source (SHA-256) |",
        "|---|---|---|---|---|---|",
    ]
    for m in matrix(all_rows, outputs):
        src = f"`{m['source']}` ({m['sha256'][:12]})" if m["sha256"] else (m["source"] or "—")
        lines.append(
            f"| {m['contribution']} | {m['experiment']} | {_value_text(m['value'], m['ci'])} | "
            f"{m['criterion']} | **{m['status']}** | {src} |"
        )
    lines += _outputs_section(all_rows, outputs)
    return "\n".join(lines)


def _outputs_section(
    all_rows: Mapping[str, Sequence[Mapping[str, Any]]], outputs: Mapping[str, str]
) -> list[str]:
    """The per-table source lists of RESULTS.md."""
    lines = ["", "## Outputs and their sources", ""]
    for name, files in outputs.items():
        rows = all_rows.get(name, ())
        titles = {"t4_gate_attempt": tables.T4_TITLE, "p3b_postfreeze": tables.P3B_TITLE,
                  "adapter_checks": tables.ADAPTER_TITLE}  # fmt: skip
        title = titles.get(name, name)
        lines += [
            f"### {title}",
            "",
            f"Files: {files}",
            "",
            "| Source | Key paths | SHA-256 |",
            "|---|---|---|",
        ]
        by_src: dict[tuple[str, str], list[str]] = {}
        for r in rows:
            by_src.setdefault((r["source"], r["sha256"]), []).append(r["key"])
        for (src, sha), keys in by_src.items():
            if not sha:
                sha = "published (no file)" if src.startswith("arXiv:") else "PENDING"
            lines.append(f"| `{src}` | {len(keys)} values | {sha} |")
        pend = tables.pending_rows(rows)
        if pend:
            lines.append("")
            lines.append(f"PENDING values: {len(pend)} of {len(rows)}.")
        lines.append("")
    return lines
