"""Notebook 20: ``RESULTS.md`` — every output's sources (file, key, SHA-256) and the claims–evidence
matrix for contributions C1–C4 (docs/ANALYSIS_PLAN.md §5; research spec §11: C1 by P1–P5, C2 and
C3 by P6 and ablation 5, C4 by the full experiment set including P7).

A status is read from the result files: a recorded verdict ("PASS"/"FAIL"), a recorded boolean,
or PENDING when the input does not exist yet. Nothing is decided here.
"""

from __future__ import annotations

import re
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
    all_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    table: str,
    label: str,
    metric: str,
    version: str | None = None,
) -> Mapping[str, Any] | None:
    """The first row with this label and metric (and a version starting with ``version``)."""
    for r in all_rows.get(table, ()):
        if (
            r["row"] == label
            and r["metric"] == metric
            and (version is None or str(r.get("version", "")).startswith(version))
        ):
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


# Notes for v2 (Dhanush, 24 Dec 2026): the wording is fixed here; every number is read from the
# table row named in its placeholder, {{table::row::metric::format}} (a 5th part ::version picks
# the row whose version starts with it), or PENDING if that row is
# missing. {{ci0::table::row::lo::hi}} prints whether that interval includes 0. Shown only once the
# Claims-Edit rebuild's report table is written, so the tagged RESULTS.md rebuild is unchanged.
V2_NOTES_NEEDS = "p7_reports"
_A5 = "ablation5::grounded_final on P6_mllm (level)"
_A5B = "ablation5::image_baseline on P6_mllm (level)"
_A5D = "ablation5::image_shown on P6_mllm (descriptive)"
_A5V = "ablation5::no_verifier on P6 (Holm family)"
_R2P2 = "r2_deeplab::ours: unified model, seed 42 - DeepLab v3+, P2 rest"
_LFL = " [like-for-like (trained on GenImage SD v1.4, as the baseline weights)]"
_RAWN = "baselines_raw::ours: detection model, seed 42 - NPR, P1 raw" + _LFL
_RAWA = "baselines_raw::ours: detection model, seed 42 - AIDE, P1 raw" + _LFL
_R2P3 = "r2_deeplab::ours: unified model, seed 42 - DeepLab v3+, P3"
_R3G = "r3_sida::P3 BR-Gen, all 6,000: gated"
_R3A = "r3_sida::P3 BR-Gen, all 6,000: mask always"
_R3P2 = "r3_sida::P2 rest, 1,948: gated"
_R3C = "r3_sida::P3 BR-Gen, all 6,000: share called edited"


def _diff_ci(row: str) -> str:
    """The placeholders "estimate [lo, hi]" of a row's paired IoU difference."""
    est, lo, hi = (f"{{{{{row}::diff_iou_edited_{c}::+.3f}}}}" for c in ("estimate", "lo", "hi"))
    return f"{est} [{lo}, {hi}]"


V2_NOTES: tuple[str, ...] = (
    "## Notes for v2 (fixed wording, Dhanush, 24 Dec 2026)",
    "",
    "Wording rules and readings for manuscript v2. The wording is fixed in "
    "`reporting/results_md.py`; every number below is read from the table row it names. Notes "
    "j–m and the n.s. in c were added on 26 Dec 2026 (Dhanush).",
    "",
    '- **a. Wording.** Write "parameter-efficient ({{efficiency::unified::params_trainable::M}} M '
    "trainable parameters on a frozen CLIP encoder; {{efficiency::unified::params_total::M}} M in "
    'all)", never "lightweight".',
    "- **b. P2 against DeepLab v3+ (R2, post hoc).** At the 0.5 threshold our pooled P2 IoU leads "
    "on the 1,948 images by {{" + _R2P2 + "::diff_iou_edited_estimate::+.3f}} "
    "[{{" + _R2P2 + "::diff_iou_edited_lo::+.3f}}, {{" + _R2P2 + "::diff_iou_edited_hi::+.3f}}], "
    "but the threshold-free pixel AUC favours DeepLab v3+ "
    "({{errors::P2 pixel AUC all::deeplab_auc_pixel::.3f}} against "
    "{{errors::P2 pixel AUC all::ours_auc_pixel::.3f}}, all 2,434 images). State the P2 lead as "
    "threshold-dependent. The robust localization claim is P3 (BR-Gen): IoU lead "
    "{{" + _R2P3 + "::diff_iou_edited_all_estimate::+.3f}} "
    "[{{"
    + _R2P3
    + "::diff_iou_edited_all_lo::+.3f}}, {{"
    + _R2P3
    + "::diff_iou_edited_all_hi::+.3f}}] "
    "and pixel AUC {{errors::P3 pixel AUC all::ours_auc_pixel::.3f}} against "
    "{{errors::P3 pixel AUC all::deeplab_auc_pixel::.3f}}. By base type (error breakdown, "
    "descriptive), DeepLab v3+ is ahead on real-photo bases: IoU "
    "{{errors::P2 base type real::deeplab_iou::.3f}} against "
    "{{errors::P2 base type real::ours_iou::.3f}}, ours minus DeepLab "
    "{{errors::P2 base type real::diff_iou_estimate::+.3f}} "
    "[{{errors::P2 base type real::diff_iou_lo::+.3f}}, "
    "{{errors::P2 base type real::diff_iou_hi::+.3f}}]; our P2 lead comes from AI-generated "
    "bases ({{errors::P2 base type ai::diff_iou_estimate::+.3f}} "
    "[{{errors::P2 base type ai::diff_iou_lo::+.3f}}, "
    "{{errors::P2 base type ai::diff_iou_hi::+.3f}}]). Say so.",
    "- **c. Grounded reports against the image-seeing MLLM (P6_mllm, the same 486 images).** Lead "
    "with the region claims, the like-for-like part: error {{" + _A5 + "::region_claims::.3f}} for "
    "the grounded reports and {{" + _A5B + "::region_claims::.3f}} for the baseline (53 of 405 "
    "against 21 of 115 region claims; counts from `docs/CHECKPOINTS.md`, CP6). The paired "
    "difference is {{" + _A5D + "::diff_region_claims::+.3f}} "
    "[{{"
    + _A5D
    + "::ci_lo_region_claims::+.3f}}, {{"
    + _A5D
    + "::ci_hi_region_claims::+.3f}}]; its "
    "interval {{ci0::" + _A5D + "::ci_lo_region_claims::ci_hi_region_claims}} (n.s.), so it is "
    "reported as a smaller error with no significance claim. The total HR-GT gap "
    "({{"
    + _A5
    + "::hr_gt::.3f}} against {{"
    + _A5B
    + "::hr_gt::.3f}}) is largely verdict accuracy "
    "({{" + _A5 + "::verdict_accuracy::.3f}} against {{" + _A5B + "::verdict_accuracy::.3f}}); "
    "verdict claims are wrong {{" + _A5 + "::verdict_claims::.3f}} against "
    "{{" + _A5B + "::verdict_claims::.3f}}. On all 1,474 scorable images the grounded verdict "
    "accuracy is {{ablation5::grounded_final on P6 (level)::verdict_accuracy::.3f}}; quote the "
    "486-image value beside the baseline.",
    "- **d. Ablation 5, the verifier arm.** HR-GT, grounded final minus no verifier "
    "{{"
    + _A5V
    + "::diff_hr_gt::+.4f}} [{{"
    + _A5V
    + "::ci_lo::+.4f}}, {{"
    + _A5V
    + "::ci_hi::+.4f}}], "
    "Holm p {{"
    + _A5V
    + "::p_holm::.4f}} (family of 3): statistically detectable but negligible in "
    "size. Say so whichever way it is read; the verifier is not the source of the "
    "hallucination gain.",
    "- **e. P7, grounded report against the template.** HR-GT {{p7_reports::grounded_final, "
    "all::hr_gt::.3f}} against {{p7_reports::template, all::hr_gt::.3f}}. No comparison test was "
    "pre-registered for P7 (RESEARCH_SPEC, P7 row; ANALYSIS_PLAN, 23 Dec 2026), so the two are "
    'reported side by side with no "better" claim. The six example reports the spec lists are '
    "in `docs/P7_EXAMPLES.md`, drawn by a fixed seeded rule.",
    "- **f. Claims-Edit compute cap, 3.5 to 4.5 CU.** Approved before any P7 run by the dated "
    "amendment (ANALYSIS_PLAN, 24 Dec 2026; commit `3dd4234`, on main with #180 at 14:15 UTC, "
    "before notebook 33's result at 14:22 UTC). No deviation. The rebuild used 3.39 CU by balance "
    "(`docs/EXPERIMENT_LOG.md`), within the original 3.5.",
    "- **g. Detection on raw files (R1, post hoc).** On the raw P1 files NPR reaches "
    "{{baselines_raw::NPR P1 raw::mean_acc::.3f}} and AIDE "
    "{{baselines_raw::AIDE P1 raw::mean_acc::.3f}} mean accuracy; the like-for-like "
    "detection-protocol model (RESULTS.md, C1 row) is "
    "{{" + _RAWN + "::diff_mean_acc_estimate::+.3f}} [{{" + _RAWN + "::diff_mean_acc_lo::+.3f}}, "
    "{{" + _RAWN + "::diff_mean_acc_hi::+.3f}}] against NPR and "
    "{{" + _RAWA + "::diff_mean_acc_estimate::+.3f}} [{{" + _RAWA + "::diff_mean_acc_lo::+.3f}}, "
    "{{" + _RAWA + "::diff_mean_acc_hi::+.3f}}] against AIDE. Never claim state-of-the-art "
    "detection; the contribution is localization and grounded explanations.",
    "- **h. Over-marking** is always FP / all pixels (`docs/EQUATIONS_REVIEW.md`, E14). The error "
    'table\'s "false marks" (FP / edited pixels) is a different measure and is never called '
    "over-marking.",
    "- **i. Localization against SIDA-7B (R3, post hoc).** Main reading, both models gated by "
    "their own verdict: pooled IoU on BR-Gen {{" + _R3G + "::ours_iou_edited::.3f}} against "
    "{{" + _R3G + "::sida_iou_edited::.3f}}, ours - SIDA " + _diff_ci(_R3G) + "; on P2 (the "
    "1,948) " + _diff_ci(_R3P2) + ". Part of the gap is the verdict: on BR-Gen "
    "SIDA calls {{" + _R3C + "::sida::.1%}} of these edited images edited, ours "
    "{{" + _R3C + "::ours::.1%}}. SIDA's mask read as if it were told the image is tampered is "
    "an upper bound, always labelled so: BR-Gen {{" + _R3A + "::sida_iou_edited::.3f}}, ours - "
    "SIDA " + _diff_ci(_R3A) + ". On SID-Set, its own training "
    "distribution, SIDA leads (accuracy {{r3_sida::P3b SID-Set, SIDA-7B::acc::.3f}}); say so in "
    "the same paragraph. SIDA's explanations (Part B) were not run (budget): never compare "
    "explanation quality with SIDA. Descriptive: CIs only, no tests.",
    "- **j. Detection against a linear probe.** On the raw P1 files the CLIP linear probe on the "
    "unified model's features reaches {{phase_c_test::P1 unified_s42::probe_mean_acc_estimate::"
    ".3f::raw}} mean accuracy and the unified detector {{phase_c_test::P1 unified_s42::"
    "mean_acc_estimate::.3f::raw}} (McNemar, Holm p {{phase_c_test::P1 unified_s42::"
    "vs_probe_p_holm::.2f::raw}}, pre-registered). Report the detector as on par with a linear "
    "probe on the same features, never as a gain over it.",
    "- **k. Inference cost.** EviGround needs "
    "{{efficiency::unified::gflops_per_image_p1::.0f::harmonized}} "
    "GFLOPs per harmonized P1 image, the highest of the compared models (AIDE "
    "{{efficiency::AIDE (per image: 5 views of 3 x 256 x 256)::gflops_per_image::.0f}}, TruFor "
    "{{efficiency::TruFor (stated input 3 x 512 x 512)::gflops_at_input::.0f}} at 512 x 512, NPR "
    "{{efficiency::NPR (per image: one 3 x 224 x 224 crop)::gflops_per_image::.1f}}). "
    '"Parameter-efficient" (note a) refers to trainable parameters only, and is stated against '
    "fine-tuned MLLM forensic systems: TruFor has fewer trainable parameters "
    "({{efficiency::TruFor (stated input 3 x 512 x 512)::params_trainable::M}} M).",
    "- **l. SIDA-7B in and out of its domain (R3, post hoc).** Strong in-domain: SID-Set accuracy "
    "{{r3_sida::P3b SID-Set, SIDA-7B::acc::.3f}}. It fails across datasets: gated pooled IoU "
    "{{" + _R3P2 + "::sida_iou_edited::.3f}} on P2 (the 1,948) and "
    "{{" + _R3G + "::sida_iou_edited::.3f}} on BR-Gen. Write both in the same paragraph.",
    "- **m. Ablation 2, P3 IoU: quote 4 decimals.** On the unseen-editor set (4,800) the trace "
    "branch adds {{ablation2_rest::P3 iou::diff::+.4f}} IoU "
    "[{{ablation2_rest::P3 iou::diff_ci_lo::+.4f}}, {{ablation2_rest::P3 iou::diff_ci_hi::+.4f}}] "
    "against a 2 x SD threshold of {{ablation2_rest::P3 iou::two_sd::.4f}}: the three-part rule "
    "reads it as real, by a margin that 3-decimal rounding can hide. Label the rows "
    '"P3 unseen editors (4,800)", never "P3" (all 6,000 is a different set).',
)
_PLACEHOLDER = re.compile(r"\{\{(.+?)\}\}")


def _note_value(all_rows: Mapping[str, Sequence[Mapping[str, Any]]], spec: str) -> str:
    parts = spec.split("::")
    if parts[0] == "ci0":
        _, table, label, lo_m, hi_m = parts
        lo, hi = (_find(all_rows, table, label, m) for m in (lo_m, hi_m))
        if not lo or not hi or registry.is_pending(lo["value"]) or registry.is_pending(hi["value"]):
            return f"PENDING ({table} / {label})"
        return "includes 0" if float(lo["value"]) <= 0 <= float(hi["value"]) else "excludes 0"
    table, label, metric, fmt, *ver = parts  # an optional 5th part: the row's version prefix
    r = _find(all_rows, table, label, metric, ver[0] if ver else None)
    if r is None or registry.is_pending(r["value"]):
        return f"PENDING ({table} / {label} / {metric})"
    v = float(r["value"])
    return f"{v / 1e6:.1f}" if fmt == "M" else format(v, fmt)


def v2_notes(all_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    """The fixed v2 notes, each placeholder filled from its table row (or PENDING)."""
    return [
        _PLACEHOLDER.sub(lambda m: _note_value(all_rows, m.group(1)), line) for line in V2_NOTES
    ]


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
    if V2_NOTES_NEEDS in outputs:
        lines += ["", *v2_notes(all_rows)]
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
