"""Notebook 20: the paper's tables, built only from the input registry (docs/ANALYSIS_PLAN.md §5).

Each builder returns long-format rows, one number per row, and every row carries ``table``,
``row``, ``metric``, ``value``, ``split``, ``version``, ``hardware``, ``source``, ``key`` and
``sha256``. A missing input or key gives a PENDING value naming the file; writers print it as
``\\PENDING{file}``. Phase C test-set tables come from ``reporting.phase_c_stats`` (one code hash,
one hardware label; the 1 Dec T4 attempt is excluded there). The T4 gate attempt has its own
labelled table and never enters another one; so does the labelled post-freeze P3b rerun.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from reporting import ablation5 as a5
from reporting import inputs, registry

T4_TITLE = "T4 gate attempt (not used for results)"
P3B_TITLE = "P3b post-freeze rerun (labelled; not part of the main run)"
FLAGGED_EXCLUDED = "flagged masks excluded"
FLAGGED_INCLUDED = "flagged masks included"
P3B_PIXELS = (
    "images",
    "iou_edited",
    "miou_two_class",
    "f1_pooled",
    "fn_share_of_edited",
    "fp_share_of_pixels",
    "auc_pixel",
    "mean_boundary_f1",
    "image_acc_edited",
)
PHASE_C_TABLE = "phase_c_test"
BLOCKS_SOURCE = "runs/phase_c (blocks)"  # a row read from several block files
CI = ("estimate", "lo", "hi")
HLINE = "\\hline"
P1_HEADS = {
    "detection": "detection model",
    "detection_probe": "detection CLIP probe",
    "unified": "unified model (CP3)",
    "unified_probe": "unified CLIP probe",
}
FIELDS = (
    "table",
    "row",
    "metric",
    "value",
    "split",
    "version",
    "hardware",
    "source",
    "key",
    "sha256",
)


def row(
    table: str,
    label: str,
    metric: str,
    src: Mapping[str, Any],
    key: str,
    *,
    split: str,
    version: str = "-",
) -> dict[str, Any]:
    """One number read from ``src`` at ``key``; PENDING when the file or key is missing."""
    value = inputs.get(src, key)
    pending = registry.is_pending(src)
    return {
        "table": table,
        "row": label,
        "metric": metric,
        "value": value,
        "split": split,
        "version": version,
        "hardware": registry.PENDING_TEXT if pending else src["hardware"],
        "source": src["PENDING"] if pending else src["file"],
        "key": key,
        "sha256": "" if pending else src["sha256"],
    }


# ---------------------------------------------------------------------------- dev split (CP4)
def cp4_dev(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """P1 dev split (20,000 images) for both models and probes, and P2 dev (486 images) for the
    final context-crop unified model and its patch probe. ``split = dev``: the gate data only."""
    t = "cp4_dev"
    out = [row(t, "CP4 gate", "verdict", srcs["cp4_dev_ctx"], "verdict", split="dev")]
    out += [
        row(t, "CP4 gate", f"{g}_status", srcs["cp4_dev_ctx"], f"checks.{g}.status", split="dev")
        for g in ("G1", "RF", "G2")
    ]
    for head, label in P1_HEADS.items():
        for version in ("raw", "harmonized"):
            for metric in ("mean_acc", "mean_ap"):
                out.append(
                    row(
                        t,
                        f"P1 {label}",
                        metric,
                        srcs["cp4_dev"],
                        f"p1.{head}.{version}.{metric}",
                        split="dev",
                        version=version,
                    )
                )
    out += _per_generator_rows(t, srcs["cp4_dev"])
    for label, key in (
        ("P2 unified model (final), real bases", "p2.model.real_base.iou_edited"),
        ("P2 unified model (final), held-out pixels", "p2.model.all.heldout_pixels.iou_edited"),
        ("P2 unified model (final), over-marking", "p2.model.all.fp_share_of_pixels"),
        ("P2 unified model (final), misses", "p2.model.all.fn_share_of_edited"),
    ):
        out.append(row(t, label, key.rsplit(".", 1)[1], srcs["cp4_dev_ctx"], key, split="dev"))
    out += _locdiag_rows(t, srcs)
    for head, label in (("model", "unified model (final)"), ("probe", "unified patch probe")):
        for metric in ("iou_edited", "f1_pooled", "mean_boundary_f1", "image_acc_edited"):
            if head == "probe" and metric == "image_acc_edited":
                continue
            out.append(
                row(
                    t,
                    f"P2 {label}",
                    metric,
                    srcs["cp4_dev_ctx"],
                    f"p2.{head}.all.{metric}",
                    split="dev",
                    version="raw",
                )
            )
    return out


GENERATORS = ("adm", "biggan", "glide", "midjourney", "sd14", "sd15", "vqdm", "wukong")


def _per_generator_rows(t: str, src: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The detection model per generator on the P1 dev split (raw and harmonized files)."""
    return [
        row(
            t,
            f"P1 detection model, {g}",
            metric,
            src,
            f"p1.detection.{version}.per_generator.{g}.{metric}",
            split="dev",
            version=version,
        )
        for version in ("raw", "harmonized")
        for g in GENERATORS
        for metric in ("acc", "acc_real", "acc_generated", "ap")
    ]


def _locdiag_rows(t: str, srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Notebook 08 on validation images: over-marking and misses on AI-generated and real bases,
    for the CP3 unified model and the context-crop model."""
    out = []
    for name, model in (("cp4_locdiag", "CP3 unified model"), ("cp4_locdiag_ctx", "fixed model")):
        for base in ("ai", "real"):
            for metric in ("fp_share_of_pixels", "fn_share_of_edited", "iou_edited"):
                out.append(
                    row(
                        t,
                        f"validation diagnosis, {model}, {base} bases",
                        metric,
                        srcs[name],
                        f"edited.model.by_base_type.{base}.{metric}",
                        split="val",
                    )
                )
    return out


# ---------------------------------------------------------------------------- CP1 (training)
def data_integrity(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """CP1: the metadata-only classifier (format, JPEG quality, crop size) on the harmonized
    training crops; chance is 0.5."""
    t, src = "data_integrity", srcs["cp1_integrity"]
    return [
        row(t, "CP1 metadata classifier", m, src, f"result.metadata_classifier.{k}", split="dev")
        for m, k in (
            ("real_vs_not_real_balanced_accuracy", "criterion_score"),
            ("criterion_pass", "criterion_pass"),
        )
    ]


# ------------------------------------------------------------------------------- CP5 (P6)
PARTS = ("all", "diffseg_heldout", "sidset_tampered", "brgen")
MAPS = ("gradcam", "decoder")


def faithfulness(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    t, ef, td, out = "faithfulness", srcs["cp5_faithfulness"], srcs["cp5_token_deletion"], []
    for m in MAPS:
        base = f"cp5_validation.maps.{m}"
        out += [
            row(t, f"validation {m}", "epg_ratio", ef, f"{base}.epg.ratio", split="val"),
            row(t, f"validation {m}", "epg_wilcoxon_p", ef, f"{base}.epg.wilcoxon_p", split="val"),
            row(
                t,
                f"validation {m}",
                "randomization_ssim_last",
                ef,
                f"{base}.randomization.ssim_last",
                split="val",
            ),
        ]
    out.append(row(t, "validation", "cp5_verdict", ef, "cp5_validation.verdict", split="val"))
    for part in PARTS:
        for m in MAPS:
            out.append(
                row(
                    t,
                    f"P6 {part} {m}",
                    "epg_ratio",
                    ef,
                    f"p6.faithfulness_by_part.{part}.{m}.epg.ratio",
                    split="test",
                )
            )
            out.append(
                row(
                    t,
                    f"P6 {part} {m}",
                    "token_deletion_auc",
                    td,
                    f"token_deletion.{part}.maps.{m}.mean_auc",
                    split="test",
                )
            )
            out.append(
                row(
                    t,
                    f"P6 {part} {m}",
                    "token_deletion_verdict",
                    td,
                    f"token_deletion.{part}.maps.{m}.verdict",
                    split="test",
                )
            )
        out.append(
            row(
                t,
                f"P6 {part} random",
                "token_deletion_auc",
                td,
                f"token_deletion.{part}.validity.mean_random_auc",
                split="test",
            )
        )
        out.append(
            row(
                t,
                f"P6 {part}",
                "token_deletion_valid",
                td,
                f"token_deletion.{part}.validity.valid",
                split="test",
            )
        )
    for m in MAPS:
        # notebook 15 reran randomization on the same tiles, with Spearman beside SSIM;
        # the last cumulative step (all layers randomized)
        for metric in ("ssim_mean", "spearman_mean"):
            out.append(
                row(
                    t,
                    f"validation {m} (randomization rerun)",
                    f"randomization_{metric}_last",
                    td,
                    f"randomization.validation.{m}.-1.{metric}",
                    split="val",
                )
            )
    out.append(row(t, "P6", "primary_map", td, "primary_map", split="test"))
    return out


# ------------------------------------------------------------------------------- CP6 (P6)
VARIANTS = (
    "grounded_final",
    "no_verifier",
    "template_as_run",
    "template_fixed",
    "image_baseline",
    "image_baseline_all_boxes",
)
SETS = {
    "P6": FLAGGED_EXCLUDED,
    "P6_mllm": FLAGGED_EXCLUDED,
    "P6_incl_mismatched": "sensitivity: flagged masks included",
    "P6_mllm_incl_mismatched": "sensitivity: flagged masks included",
}


def explanations(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """HR-GT (all, verdict claims, region claims) and verdict accuracy per variant; the image
    baseline exists on P6_mllm only. CP6 criterion 1 (final reports pass every rule)."""
    t, src, out = "explanations", srcs["cp6_analysis"], []
    for s, version in SETS.items():
        for v in VARIANTS:
            if v.startswith("image_baseline") and "mllm" not in s:
                continue
            base = f"hr_gt.{s}.{v}"
            for metric, key in (
                ("hr_gt", "hr_gt"),
                ("hr_gt_verdict", "verdict_claims.rate"),
                ("hr_gt_region", "region_claims.rate"),
                ("verdict_accuracy", "verdict_accuracy"),
                ("images", "images"),
            ):
                out.append(
                    row(t, f"{s} {v}", metric, src, f"{base}.{key}", split="test", version=version)
                )
    out.append(
        row(
            t,
            "P6 final reports",
            "criterion_1_passes",
            src,
            "criterion_1_final_reports.passes",
            split="test",
        )
    )
    for s_name, key in (("P6", "first_pass_p6"), ("P6_mllm", "first_pass_p6_mllm")):
        out += [
            row(t, f"{s_name} first pass", m, srcs["cp6_reports"], f"{key}.{m}", split="test")
            for m in ("gr", "hr_e")
        ]
    read = srcs["cp6_read30"]
    out += [
        row(t, "P6 30 reports read", m, read, k, split="test")
        for m, k in (
            ("criterion_2_passes", "passes"),
            ("unsupported_reports", "unsupported"),
            ("reports_read", "reports"),
        )
    ]
    return out


VERIFIER_SETS = {"P6": "first_pass_p6", "P6_mllm": "first_pass_p6_mllm"}
FIRST_FINAL = (("first pass (no verifier)", "no_verifier"), ("final (grounded)", "grounded_final"))


def verifier(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The verifier's effect: HR-GT (all, verdict, region claims) and verdict accuracy of the first
    pass vs the final reports on the same images (flagged masks excluded), and the first pass's
    rejections per rule (and per rule and region kind) from the notebook 18 verifier log."""
    t, an, rep, out = "verifier", srcs["cp6_analysis"], srcs["cp6_reports"], []
    for s, log in VERIFIER_SETS.items():
        for label, v in FIRST_FINAL:
            base = f"hr_gt.{s}.{v}"
            for metric, key in (
                ("images", "images"),
                ("checkable_claims", "checkable_claims"),
                ("wrong_claims", "wrong_claims"),
                ("hr_gt", "hr_gt"),
                ("verdict_claims_checkable", "verdict_claims.checkable"),
                ("hr_gt_verdict", "verdict_claims.rate"),
                ("region_claims_checkable", "region_claims.checkable"),
                ("hr_gt_region", "region_claims.rate"),
                ("verdict_accuracy", "verdict_accuracy"),
            ):
                out.append(row(t, f"{s} {label}", metric, an, f"{base}.{key}", split="test",
                               version=FLAGGED_EXCLUDED))  # fmt: skip
        for m in ("claims", "passed", "gr", "hr_e", "limitation_claims.failed",
                  "limitation_claims.passed"):  # fmt: skip
            out.append(row(t, f"{s} first-pass log", m, rep, f"{log}.{m}", split="test"))
        for group in ("rejections_by_rule", "rejections_by_rule_and_region"):
            counts = inputs.get(rep, f"{log}.{group}")
            if registry.is_pending(counts) or not isinstance(counts, Mapping):
                out.append(
                    row(t, f"{s} first-pass log", group, rep, f"{log}.{group}", split="test")
                )
                continue
            out += [
                row(t, f"{s} {group}", k, rep, f"{log}.{group}.{k}", split="test")
                for k in sorted(counts)
            ]
    return out


# ------------------------------------------------------------------------------- CP8 (P7)
# ------------------------------------------------------------------------- ablation 5 (P6)
A5_FILE = "ablation5_seed42.json"
A5_FAMILY_METRICS = (
    ("n", "n"),
    ("grounded_final_hr_gt", "control_value"),
    ("variant_hr_gt", "variant_value"),
    ("diff_hr_gt", "estimate"),
    ("ci_lo", "lo"),
    ("ci_hi", "hi"),
    ("p_reported", "p_display"),
    ("p", "p"),
    ("p_holm", "p_holm"),
    ("no_draw_crosses_0", "no_draw_crosses_0"),
)
A5_DIFF_METRICS = (("n", "n"), ("diff", "estimate"), ("ci_lo", "lo"), ("ci_hi", "hi"))
A5_LEVEL_METRICS = (("", "estimate"), ("_ci_lo", "lo"), ("_ci_hi", "hi"))
A5_TEMPLATES = ("template_as_run", "template_fixed")


def _a5_checked(src: Mapping[str, Any], key: str, want: Mapping[str, str]) -> Mapping[str, Any]:
    """``src`` when the entry at ``key`` is the one expected (same id / variant, set, metric), else
    PENDING: rows are read by position, so a reordered file never mislabels a number."""
    if registry.is_pending(src):
        return src
    got = inputs.get(src, key)
    if registry.is_pending(got) or any(got.get(k) != v for k, v in want.items()):
        return registry.pending(A5_FILE, f"{key} is not {dict(want)}")
    return src


def ablation5(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Ablation 5 (ANALYSIS_PLAN, 15 Dec 2026 clarification; notebook 18c): the Holm family of 3
    HR-GT comparisons (grounded final - variant), the descriptive paired differences and every
    variant's level, each with its 95% CI; flagged masks excluded."""
    t, src, out = "ablation5", srcs["ablation5"], []
    for i, c in enumerate(a5.FAMILY):
        key = f"family.{i}"
        s = _a5_checked(src, key, {"id": c["id"], "set": c["set"], "metric": a5.PRIMARY})
        out += [row(t, f"{c['id']} on {c['set']} (Holm family)", m, s, f"{key}.{k}", split="test",
                    version=FLAGGED_EXCLUDED) for m, k in A5_FAMILY_METRICS]  # fmt: skip
    desc = [(c, m) for c in a5.FAMILY for m in a5.SPLIT]
    desc += [(c, m) for c in a5.EXTRA for m in (a5.PRIMARY, *a5.SPLIT)]
    for i, (c, metric) in enumerate(desc):
        key = f"descriptive.{i}"
        s = _a5_checked(src, key, {"id": c["id"], "set": c["set"], "metric": metric})
        label = f"{c['id']} on {c['set']} (descriptive)"
        out += [
            row(t, label, f"{m}_{metric}", s, f"{key}.{k}", split="test", version=FLAGGED_EXCLUDED)
            for m, k in A5_DIFF_METRICS
        ]
    i = 0
    for set_name, variants in a5.LEVELS.items():
        for v in variants:
            for metric in (a5.PRIMARY, *a5.SPLIT):
                key = f"levels.{i}"
                s = _a5_checked(src, key, {"variant": v, "set": set_name, "metric": metric})
                label = f"{v} on {set_name} (level)"
                out += [
                    row(t, label, f"{metric}{sfx}", s, f"{key}.{k}", split="test",
                        version=FLAGGED_EXCLUDED)
                    for sfx, k in A5_LEVEL_METRICS
                ]  # fmt: skip
                i += 1
    return out


def _cap(value: Any) -> str:
    if registry.is_pending(value):
        return "PENDING"
    return fmt_float(value) if isinstance(value, float) else f"{value:,}"


def ablation5_caption(src: Mapping[str, Any], cp6: Mapping[str, Any]) -> str:
    """The caption of the ablation 5 table. Every number in it is read: each n from notebook
    18c's file, the template bug and its HR-GT from notebook 18b's (``cp6_analysis``)."""
    n = inputs.get(src, "n")
    if registry.is_pending(n):
        sizes = "n PENDING (notebook 18c not run)"
    else:
        sizes = ", ".join(f"{k} {v:,}" for k, v in n.items())
    bug = {k: _cap(inputs.get(cp6, f"template.as_run.{k}"))
           for k in ("failing_claims", "reports_with_a_failing_claim", "reports")}  # fmt: skip
    rate = {v: _cap(inputs.get(cp6, f"hr_gt.P6.{v}.hr_gt")) for v in A5_TEMPLATES}
    return (
        "Ablation 5 (ANALYSIS_PLAN, 15 Dec 2026 clarification; notebook 18c), seed 42 detector "
        "evidence, one LLM run. Primary metric HR-GT; Holm family of 3: grounded final report "
        "minus no verifier and minus the fixed template on P6, minus the LLM shown the image on "
        "the P6_mllm subset. Flagged SID-Set masks excluded; images per comparison: " + sizes + ". "
        "Paired bootstrap, 10,000 resamples, seed 42, the image as unit; each draw pools the "
        "counts (sum of wrong / sum of checkable claims); p = (k + 1) / (B + 1), shown as "
        "'< 1/10,000' when no draw crosses 0. Sign: diff = grounded final - variant; lower "
        "HR-GT is better, so a negative diff means the grounded final report is better (verdict "
        "accuracy: higher is better). Descriptive only, with CIs and no tests: verdict accuracy, "
        "the verdict / region split, the as-run template, the image baseline with every boxed "
        "claim scored, the common-subset rows (no verifier and fixed template on the P6_mllm "
        "images) and each variant's level. Template: as run in Phase D it broke the verifier's "
        f"rule (c) with {bug['failing_claims']} claims in {bug['reports_with_a_failing_claim']} "
        f"of {bug['reports']} reports; the fixed template skips an E region with mask confidence "
        "below 0.6, as the spec rule requires the LLM to. The bug inflated the template's HR-GT "
        f"(P6: {rate['template_as_run']} as run, {rate['template_fixed']} fixed), which favoured "
        "our method; the fixed template is the one tested. The verdict claims are the same "
        "across the EviGround "
        "variants (one detector verdict). The 2 x SD condition does not apply: one deterministic "
        "LLM run at temperature 0, and the 3-seed SD measures detector variance. Limitation: LLM "
        "run-to-run variance is not measured."
    )


def cp8_generation(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    t, src = "cp8_generation", srcs["cp8_generation"]
    return [
        row(t, "Claims-Edit", m, src, k, split="test")
        for m, k in (
            ("plan_images", "plan_images"),
            ("kept_pairs", "full.kept_pairs"),
            ("photos_without_instance", "full.photos_without_instance"),
            ("drop_share", "full.drop_share"),
            ("drop_rule_pass", "full.drop_rule_pass"),
            ("tar_images", "full.tar.images"),
            ("tar_masks", "full.tar.masks"),
            ("tar_sha256", "full.tar.tar_sha256"),
        )
    ]


# ------------------------------------- the Claims-Edit rebuild (C4; ANALYSIS_PLAN 23 Dec 2026)
P7_ROW = "unified, seed 42"
P7_VARIANTS = ("grounded_final", "no_verifier", "template")
P7_SCOPES = ("all", "real", "edited")
P7_CLASSES = ("real", "generated", "edited")


def p7_generation(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Notebook 19b: the rebuild's drop rule, its tar and the screen's sensitivity count."""
    t, src = "p7_generation", srcs["cp8_v2_generation"]
    return [
        row(t, "Claims-Edit rebuild", m, src, k, split="test")
        for m, k in (
            ("pairs", "full.drop_rule.pairs"),
            ("dropped", "full.drop_rule.dropped"),
            ("max_drops", "full.drop_rule.max_drops"),
            ("drop_rule_pass", "full.drop_rule.pass"),
            ("tar_images", "full.tar.images"),
            ("tar_masks", "full.tar.masks"),
            ("tar_sha256", "full.tar.tar_sha256"),
            ("photos_screened", "screen.checked"),
            ("sensitivity_drawn", "screen.sensitivity_7_10.drawn"),
            ("sensitivity_screened", "screen.sensitivity_7_10.screened"),
        )
    ]


P7_PIXEL = (
    "f1_pooled",
    "iou_edited",
    "auc_pixel",
    "mean_f1_per_image",
    "fp_share_of_pixels",
    "fn_share_of_edited",
)
P7_CC = (("cc", "p7.cc"), ("cc_edited_only", "cc_edited_only"))
P7_HRGT = ("images", "hr_gt", "wrong_claims", "checkable_claims", "verdict_accuracy")


def p7_scoring(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Notebook 33: P7 part 1 (ACC, the confusion counts, pixel F1 and IoU, CC) as computed."""
    t, src = "p7_scoring", srcs["p7_scoring"]
    keys = [(m, f"p7.{m}") for m in ("images", "acc", "acc_real", "acc_edited")]
    keys += [
        (f"{a}_called_{b}", f"p7.confusion.{a}.{b}") for a in ("real", "edited") for b in P7_CLASSES
    ]
    keys += [("pixel_images", "p7.pixel.images")] + [(m, f"p7.pixel.{m}") for m in P7_PIXEL]
    keys.append(("band_iou_mean", "p7.band_iou_mean"))
    for name, k in P7_CC:
        keys += [
            (name, f"{k}.cc"),
            (f"{name}_regions", f"{k}.scored"),
            (f"{name}_passed", f"{k}.passed"),
        ]
    return [row(t, P7_ROW, m, src, k, split="test") for m, k in keys]


def p7_reports(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Notebook 34: P7 part 2. The first pass (GR, HR-E), then HR-GT and verdict accuracy for the
    grounded final report, the first pass without the verifier and the template, on all images,
    the real photos and the edited copies."""
    t, src = "p7_reports", srcs["p7_reports"]
    out = [
        row(t, "first pass", m, src, f"first_pass.{m}", split="test")
        for m in ("claims", "gr", "hr_e")
    ]
    out.append(
        row(t, "grounded_final, all", "reports_retried", src, "reports_retried", split="test")
    )
    for v in P7_VARIANTS:
        for s in P7_SCOPES:
            label, k = f"{v}, {s}", f"hr_gt.{s}.{v}"
            out += [row(t, label, m, src, f"{k}.{m}", split="test") for m in P7_HRGT]
            for c in ("verdict", "region"):
                out += [
                    row(t, label, f"{c}_{m}", src, f"{k}.{c}_claims.{m}", split="test")
                    for m in ("wrong", "checkable")
                ]
    return out


MR_SOURCES = ("br-gen", "diffseg30k", "sidset")
MR_COUNTS = ("masked", "excluded_flagged_or_shape", "one_region", "multi_region")
MR_METRICS = (
    "images",
    "gt_regions",
    "gt_found",
    "images_all_found",
    "images_none_found",
    "mean_coverage",
    "pred_e_regions",
    "pred_on_edit",
)


def multiregion(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Notebook 32 (post hoc, descriptive): how many masked P6 images have two or more edited
    regions, then, on the seeded sample, how many regions the predicted edit regions cover."""
    t, src = "multiregion", srcs["multiregion"]
    out = [row(t, "P6 masked images", m, src, f"counts.{m}", split="test") for m in MR_COUNTS]
    for s in MR_SOURCES:
        k = f"counts.multi_region_by_source.{s}"
        out.append(row(t, f"P6 masked images, {s}", "multi_region", src, k, split="test"))
    parts = [("sample, all", "summary.all")]
    parts += [(f"sample, {s}", f"summary.by_source.{s}") for s in MR_SOURCES]
    for label, key in parts:
        out += [row(t, label, m, src, f"{key}.{m}", split="test") for m in MR_METRICS]
    return out


# --------------------------------------------------------------------- the failed T4 attempt
def t4_gate_attempt(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The 1 Dec seed-42 gate on the T4 (FAIL on G3), in its own table only."""
    src, out = srcs["t4_gate"], []
    for g in ("G2", "G3", "G4"):
        for metric in ("value", "threshold", "pass"):
            out.append(row(T4_TITLE, g, metric, src, f"checks.{g}.{metric}", split="test"))
    out.append(row(T4_TITLE, "gate", "pass", src, "pass", split="test"))
    return out


# ------------------------------------------------------- the labelled post-freeze P3b rerun
def p3b_postfreeze(srcs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Notebook 17d's block (SID-Set validation, unified seed 42), in its own table only. Its code
    hash differs from the main run's, so it never joins a Phase C main table. A block whose own
    consistency checks did not all pass is PENDING. Pixel rows: the pre-registered rule (aspect-
    flagged masks excluded), then the flagged masks included as a sensitivity row."""
    src = srcs["p3b_postfreeze"]
    if not registry.is_pending(src) and inputs.get(src, "checks.all_pass") is not True:
        src = registry.pending(Path(src["file"]).name, "the block's checks did not all pass")
    t, out = P3B_TITLE, []
    out.append(row(t, "label", "label", src, "label", split="test"))
    out.append(row(t, "checks", "all_pass", src, "checks.all_pass", split="test"))
    for m in ("images", "acc", "macro_f1"):
        out.append(row(t, "3-class", m, src, f"p3b.{m}", split="test"))
    for c in ("real", "generated", "edited"):
        out.append(row(t, "3-class", f"f1_{c}", src, f"p3b.f1.{c}", split="test"))
        for p in ("real", "generated", "edited"):
            key = f"p3b.confusion.{c}.{p}"
            out.append(row(t, "confusion", f"{c}->{p}", src, key, split="test"))
    for key, version in (
        ("tampered_pixels", FLAGGED_EXCLUDED),
        ("tampered_pixels_incl_flagged", FLAGGED_INCLUDED),
    ):
        out += [
            row(t, "tampered pixels", m, src, f"p3b.{key}.{m}", split="test", version=version)
            for m in P3B_PIXELS
        ]
    for m in ("masks_resized", "masks_aspect_flagged"):
        out.append(row(t, "mask audit", m, src, f"p3b.{m}", split="test"))
    return out


# --------------------------------------------------------------------------- Phase C (test)
def phase_c(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Rows from ``phase_c_stats.run``: P1 mean accuracy with its CI per head and version, the
    seed summaries, and the P2 / P3 pooled-pixel CIs (notebook 17e counts; PENDING until they
    reproduce the main run)."""
    hw = stats.get("hardware") or {}
    label = hw.get("hardware", registry.PENDING_TEXT) if hw else registry.PENDING_TEXT
    out: list[dict[str, Any]] = []
    for head, by_version in (stats.get("p1") or {}).items():
        out += _p1_rows(head, by_version, label, stats)
    for name, s in (stats.get("seeds") or {}).items():
        if name != "note":
            src = _seed_sources(name, stats)
            out += [
                {**_stat_row(f"seeds {name}", m, _pick(s, m), "raw", label, stats, None), **src}
                for m in ("mean", "std")
            ]
    out += _pixel_rows(stats, label)
    return out


def _seed_sources(name: str, stats: Mapping[str, Any]) -> dict[str, str]:
    """A seed summary (``p1_…``, ``p2_…``, ``p3_…``) reads one block per seed: its source names
    each block file (Drive-relative) and its SHA-256 lists their hashes in the same order. Any
    block missing leaves the hash empty, so the row shows PENDING."""
    from reporting import phase_c_stats

    kind = name.split("_", 1)[0]
    recs = [(stats.get("inputs") or {}).get(f"s{seed}_{kind}") for seed in phase_c_stats.SEEDS]
    if any(r is None or registry.is_pending(r) for r in recs):
        return {"source": BLOCKS_SOURCE, "sha256": ""}
    return {
        "source": ", ".join(drive_relative(r["file"]) for r in recs),
        "sha256": ", ".join(r["sha256"] for r in recs),
    }


PIXEL_PARTS = {"p2": ("all",), "p3": ("unseen_methods", "all")}
PIXEL_CHECK = {"P2": "pooled-checked", "P3": "per-image-checked"}


def _pixel_rows(stats: Mapping[str, Any], label: str) -> list[dict[str, Any]]:
    """Pooled edited IoU and F1 with 95% CI per seed and part (notebook 17e counts; P2 unit the
    image, P3 the BR-Gen source image), or PENDING."""
    from reporting import phase_c_stats

    out: list[dict[str, Any]] = []
    pix = stats.get("pixel_ci") or {}
    for seed in phase_c_stats.SEEDS:
        for kind, parts in PIXEL_PARTS.items():
            entry = pix.get(f"s{seed}_{kind}", registry.pending(f"rescore_s{seed}_{kind}"))
            out += _pixel_entry_rows(entry, f"{kind.upper()} unified_s{seed}", parts, label, stats)
    return out


def _pixel_entry_rows(entry: Any, name: str, parts: Sequence[str], label: str,
                      stats: Mapping[str, Any]) -> list[dict[str, Any]]:  # fmt: skip
    """The rows of one (seed, kind) entry: per part, IoU and F1 estimate / lo / hi."""
    pending = registry.is_pending(entry)
    # P2: pooled counts, ids, labels and totals checked; each image's split could not be (no
    # per-image counts in the main run's files); P3: each image's counts checked exactly
    version = PIXEL_CHECK[name.split()[0]]
    src = "runs/phase_c (rescore)" if pending else entry["csv"]
    sha = "" if pending else stats["inputs"][src]["sha256"]
    out: list[dict[str, Any]] = []
    for part in parts:
        for m in ("iou", "f1"):
            ci = entry if pending else entry["parts"][part][m]
            out += [{**_stat_row(f"{name} {part}", f"{m}_{c}", _pick(ci, c), version, label,
                                 stats, None), "source": src, "sha256": sha}
                    for c in CI]  # fmt: skip
    return out


RISK_TABLE = "risk_coverage"


def risk_coverage(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Diagnostic (ANALYSIS_PLAN amendment of 7 Dec 2026): P1 selective accuracy at each coverage
    and AURC, per head and version, for the model and its CLIP probe on the same images."""
    hw = stats.get("hardware") or {}
    label = hw.get("hardware", registry.PENDING_TEXT) if hw else registry.PENDING_TEXT
    out: list[dict[str, Any]] = []
    for head, by_version in (stats.get("p1") or {}).items():
        for v in ("raw", "harmonized"):
            for who in ("model", "probe"):
                name = f"P1 {head}" + (" probe" if who == "probe" else "")
                rc = _risk_source(by_version, v, who, name)
                out += _risk_rows(name, rc, v, label, stats, head)
    return out


def _risk_source(by_version: Any, version: str, who: str, name: str) -> Any:
    """The risk-coverage record of the model or its probe, or PENDING."""
    if registry.is_pending(by_version):
        return by_version
    r = by_version[version]
    rec = (r.get("probe") or {}) if who == "probe" else r
    return rec.get("risk_coverage") or registry.pending(f"{name} risk_coverage")


def _risk_rows(
    name: str, rc: Any, version: str, label: str, stats: Mapping[str, Any], head: str
) -> list[dict[str, Any]]:
    if registry.is_pending(rc):
        return [_stat_row(name, "aurc", rc, version, label, stats, head, RISK_TABLE)]
    rows = [
        _stat_row(
            name,
            f"accuracy_at_{p['coverage']:.1f}",
            p["accuracy"],
            version,
            label,
            stats,
            head,
            RISK_TABLE,
        )  # fmt: skip
        for p in rc["rows"]
    ]
    return rows + [_stat_row(name, "aurc", rc["aurc"], version, label, stats, head, RISK_TABLE)]


EFF_TABLE = "efficiency"
EFF_MODELS = ("unified", "detection")
EFF_TIMINGS = (("batch", "batch"), ("tiles_per_s", "tiles_per_s_batch"),
               ("images_per_s_p1", "images_per_s_p1"),
               ("peak_gpu_memory_gb", "peak_gpu_memory_gb"))  # fmt: skip
EFF_FLOPS = ("params_total", "params_trainable", "gflops_per_tile", "flops_per_tile")
EFF_BASELINES = ("NPR", "AIDE", "TruFor")
EFF_BASELINE_METRICS = ("images_per_s", "peak_gpu_memory_gb")
# notebook 20b (CPU): key in efficiency_baseline_flops.json -> row label, FLOPs metric name
EFF_BASELINE_FLOPS = (
    ("NPR", "NPR (per image: one 3 x 224 x 224 crop)", "gflops_per_image"),
    ("AIDE", "AIDE (per image: 5 views of 3 x 256 x 256)", "gflops_per_image"),
    ("TruFor_512", "TruFor (stated input 3 x 512 x 512)", "gflops_at_input"),
    ("TruFor_1024", "TruFor (stated input 3 x 1024 x 1024)", "gflops_at_input"),
)
EFF_P1_BLOCK = {"unified": "unified_s42", "detection": "detection"}  # P1 head of each model


def efficiency(srcs: Mapping[str, Any], stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Parameters, FLOPs per 256 x 256 tile and per P1 image, throughput and peak GPU memory. Our
    models: parameters and FLOPs per tile from notebook 20's CPU count (no GPU needed, so they never
    wait for Phase C); FLOPs per image = FLOPs per tile x the P1 block's tiles / its images;
    throughput and peak memory from the Phase C ``timings`` block (L4). Baselines: parameters and
    FLOPs from notebook 20b's CPU count (:func:`baseline_flops`), throughput per block from
    Tranche 1; peak memory from notebooks 28 and 31 (the Tranche 1 blocks did not record it)."""
    out: list[dict[str, Any]] = []
    block = stats.get("timings") or registry.pending("block_timings.json")
    p1 = stats.get("p1_blocks") or {}
    for m in EFF_MODELS:
        for metric, k in EFF_TIMINGS:
            out.append(_block_row(EFF_TABLE, m, metric, block, f"{m}.{k}"))
        for k in EFF_FLOPS:
            out.append(row(EFF_TABLE, m, k, srcs["efficiency_flops"], f"models.{m}.{k}",
                           split="-"))  # fmt: skip
        out += _per_image_rows(m, srcs["efficiency_flops"], p1.get(EFF_P1_BLOCK[m]))
    out += baseline_flops(srcs["efficiency_baseline_flops"])
    out += baseline_efficiency(stats.get("baselines"))
    out += baseline_peak_memory(
        srcs.get("p5_baselines") or registry.pending("p5_baselines.json"),
        srcs.get("trufor_memory") or registry.pending(TRUFOR_MEM_FILE),
    )
    return out


EFF_MEM_HOW = (
    "baselines (notebook 28, L4): torch.cuda.max_memory_allocated after a reset, the model alone "
    "on the GPU, the first 200 clean P1 images, batch 1, float32, whole image; ours (Phase C "
    "timings block, L4): reset per model, then a throughput run on a batch of 32 tiles of 256 x "
    "256 under bf16 autocast and tiled scoring of the first 200 P1 images. Batch size and "
    "precision differ, so the two are not like for like. TruFor (notebook 31, L4): the same "
    "measurement as notebook 28 on the first 200 P2 images within its pixel limit, batch 1, "
    "float32, whole image. The Tranche 1 baseline blocks did not record peak memory; their cells "
    "say so and point to these rows"
)
EFF_NOT_RECORDED = "not recorded in this run (see the separate peak-memory row)"


EFF_MEM_METRICS = ("peak_gpu_memory_gb", "images", "images_per_s")
TRUFOR_MEM_FILE = "trufor_peak_memory.json"


def baseline_peak_memory(src: Any, trufor: Any = None) -> list[dict[str, Any]]:
    """NPR and AIDE peak GPU memory from notebook 28, TruFor's from notebook 31 (method:
    ``EFF_MEM_HOW``); each PENDING until its file exists."""
    out = []
    for n, name in P5B_MODELS.items():
        rec = src if registry.is_pending(src) else (src["data"].get("peak_memory") or {}).get(n)
        label = f"{name} (notebook 28: 200 clean P1 images, batch 1, float32)"
        out += _mem_rows(label, name, rec, src, "p5_baselines.json")
    trufor = trufor if trufor is not None else registry.pending(TRUFOR_MEM_FILE)
    rec = trufor if registry.is_pending(trufor) else (trufor["data"].get("peak_memory") or {})
    label = "TruFor (notebook 31: 200 P2 images, batch 1, float32)"
    return out + _mem_rows(label, "TruFor", rec, trufor, TRUFOR_MEM_FILE)


def _mem_rows(label: str, name: str, rec: Any, src: Any, file: str) -> list[dict[str, Any]]:
    """One model's peak-memory rows: PENDING (the file's), a metric not measured, or the value."""
    out = []
    for m in EFF_MEM_METRICS:
        if registry.is_pending(rec):
            v = rec
        elif not rec or rec.get(m) is None:
            v = registry.pending(file, f"{name} {m} not measured")
        else:
            v = rec[m]
        out.append(_row(EFF_TABLE, label, m, v, src, "-", "test"))
    return out


def _per_image_rows(m: str, flops: Mapping[str, Any], block: Any) -> list[dict[str, Any]]:
    """Our GFLOPs per P1 image, per version: ``efficiency.per_image`` of the counted GFLOPs per tile
    and the P1 block's ``stats.<version>.tiles`` / ``images``. Source and SHA-256 are the block's
    (the tile count is what differs between models and versions)."""
    from reporting import efficiency as eff

    block = block or registry.pending("block_p1.json", "P1 block not loaded")
    gpt = row(EFF_TABLE, m, "gflops_per_tile", flops, f"models.{m}.gflops_per_tile", split="-")
    out = []
    for v in ("raw", "harmonized"):
        r = _block_row(EFF_TABLE, m, "gflops_per_image_p1", block, f"stats.{v}")
        st = r["value"]
        if registry.is_pending(gpt["value"]):
            r["value"] = gpt["value"]
        elif not registry.is_pending(st):
            r["value"] = eff.per_image(gpt["value"], int(st["tiles"]), int(st["images"]))
        r["version"] = v
        r["key"] = f"models.{m}.gflops_per_tile x stats.{v}.tiles / stats.{v}.images"
        out.append(r)
    return out


def baseline_flops(src: Mapping[str, Any]) -> list[dict[str, Any]]:
    """NPR, AIDE and TruFor: parameters and GFLOPs of one forward pass on the input each adapter
    feeds it (notebook 20b, CPU, ``FlopCounterMode``); PENDING until that file exists. NPR and
    AIDE take the same input for every image, so theirs is per image; TruFor runs on the whole
    image, so it is given at two stated input sizes, not per P1 image."""
    out = []
    for key, label, metric in EFF_BASELINE_FLOPS:
        for k, name in (("params_total", "params_total"), ("params_trainable", "params_trainable"),
                        ("gflops", metric), ("inputs", "inputs")):  # fmt: skip
            out.append(row(EFF_TABLE, label, name, src, f"models.{key}.{k}", split="-"))
    return out


NOT_COMPUTED = "not computed"


def baseline_efficiency(bl: Any) -> list[dict[str, Any]]:
    """Per baseline block: images, seconds and images per second this session
    (``phasec.throughput``; "not measured (resumed run)" when its sessions cannot be told apart);
    peak memory not recorded in those runs (``EFF_NOT_RECORDED``; the measurements are in
    :func:`baseline_peak_memory`). Parameters and FLOPs: :func:`baseline_flops`."""
    from reporting import baselines as bmod

    out: list[dict[str, Any]] = []
    for b in EFF_BASELINES:
        parts = ("fidelity", *bmod.T1B_PARTS) if b in bmod.T1B else bmod.T1C_PARTS
        for part in parts:
            out += _baseline_eff_rows(b, part, bl)
    return out


def _baseline_eff_rows(b: str, part: str, bl: Any) -> list[dict[str, Any]]:
    """The efficiency rows of one baseline block."""
    from reporting import baselines as bmod

    name = bmod.block_name(b, part)
    label = f"{b} ({BASELINE_PARTS[part]})"
    thr = registry.pending(f"block_{name}.json", "baselines not computed") \
        if bl is None else bl["throughput"][name]  # fmt: skip
    info = {} if bl is None else bl["blocks"][name]
    out = []
    for k in ("images", "seconds", "images_per_s", "resumed"):
        v = thr if registry.is_pending(thr) else thr[k]
        out.append(_baseline_row(EFF_TABLE, label, k, v, info, "-", "test"))
    out.append(_baseline_row(EFF_TABLE, label, "peak_gpu_memory_gb", EFF_NOT_RECORDED, info, "-",
                             "test"))  # fmt: skip
    return out


def resumed_rows(stats: Mapping[str, Any]) -> list[str]:
    """The efficiency rows that come from resumed runs (for the caption)."""
    return sorted({r["row"] for r in baseline_efficiency(stats.get("baselines"))
                   if r["metric"] == "resumed" and r["value"] is True})  # fmt: skip


def _block_row(table: str, label: str, metric: str, block: Any, key: str) -> dict[str, Any]:
    """One number from a Phase C block (read through the registry), or PENDING."""
    pending = registry.is_pending(block)
    value: Any = block
    if not pending:
        for part in key.split("."):
            value = value.get(part) if isinstance(value, Mapping) else None
        if value is None:
            value = registry.pending(Path(block["_file"]).name, f"missing key {key}")
    return {
        "table": table, "row": label, "metric": metric, "value": value, "split": "test",
        "version": "-",
        "hardware": registry.PENDING_TEXT if pending else (registry.hardware(block) or ""),
        "source": block["PENDING"] if pending else drive_relative(block["_file"]),
        "key": key, "sha256": "" if pending else block["_sha256"],
    }  # fmt: skip


def drive_relative(path: str | Path) -> str:
    """A block file's path from the Drive project root (``runs/phase_c/block_x.json``), as every
    other row's source is written; the Colab mount prefix is dropped."""
    parts = Path(path).parts
    if "runs" in parts:
        i = len(parts) - 1 - parts[::-1].index("runs")
        return Path(*parts[i:]).as_posix()
    return Path(path).name


def _pick(value: Any, key: str) -> Any:
    """``value[key]``, or ``value`` itself when it is PENDING."""
    return value if registry.is_pending(value) else value.get(key)


def _p1_rows(head: str, by_version: Any, label: str, stats: Mapping[str, Any]) -> list[dict]:
    """Per version: the model's and its CLIP probe's mean accuracy with 95% CI (same images, same
    stratified bootstrap), and McNemar model vs probe (raw and Holm-adjusted p)."""
    names = [f"mean_acc_{m}" for m in CI] + [f"probe_mean_acc_{m}" for m in CI]
    names += ["vs_probe_p", "vs_probe_p_holm"]
    if registry.is_pending(by_version):
        return [_stat_row(f"P1 {head}", n, by_version, "-", label, stats, head) for n in names]
    out = []
    for v in ("raw", "harmonized"):
        r = by_version[v]
        probe = (r.get("probe") or {}).get("mean_acc") or registry.pending(f"{head}_probe")
        test = r.get("vs_probe") or {}
        values = [_pick(r["mean_acc"], m) for m in CI] + [_pick(probe, m) for m in CI]
        values += [test.get("p"), test.get("p_holm")]
        out += [
            _stat_row(f"P1 {head}", n, x, v, label, stats, head)
            for n, x in zip(names, values, strict=True)
        ]
    return out


def _stat_row(
    label: str,
    metric: str,
    value: Any,
    version: str,
    hw: str,
    stats: Mapping[str, Any],
    head: str | None,
    table: str = PHASE_C_TABLE,
) -> dict[str, Any]:
    from reporting import phase_c_stats

    fname = phase_c_stats.P1_FILES.get(head or "", "")
    rec = (stats.get("inputs") or {}).get(fname) or {}
    return {
        "table": table,
        "row": label,
        "metric": metric,
        "value": value,
        "split": "test",
        "version": version,
        "hardware": hw,
        "source": fname or BLOCKS_SOURCE,
        "key": metric,
        "sha256": rec.get("sha256", ""),
    }


# ------------------------------------------------- detection seeds (Tranche 1, notebook 23)
DETECTION_SEEDS_TABLE = "detection_seeds"


def detection_seeds(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Rows from ``phase_c_stats.run()['detection_seeds']`` (ANALYSIS_PLAN amendment of 8 Dec
    2026): per seed and version the detection model's P1 mean accuracy with its 95% CI and image
    count (source: that seed's CSV); per version the mean and sample std over the three seeds
    (source: the three block files). Reported, not gated."""
    from reporting import phase_c_stats as pcs

    det = stats.get("detection_seeds") or registry.pending("detection seeds", NOT_COMPUTED)
    hw = (det.get("hardware") or registry.PENDING_TEXT) if not registry.is_pending(det) else \
        registry.PENDING_TEXT  # fmt: skip
    out: list[dict[str, Any]] = []
    for seed in (42, *pcs.DET_SEEDS):
        entry = det if registry.is_pending(det) else det["per_seed"].get(seed)
        src = _det_seed_source(seed, stats, det)
        for v in pcs.VERSIONS:
            r = entry if registry.is_pending(entry) else entry[v]
            values = [("images", _pick(r, "images"))]
            values += [(f"mean_acc_{c}", _pick(_pick(r, "mean_acc"), c)) for c in CI]
            out += [_det_row(f"P1 detection seed {seed}", m, x, v, hw, src) for m, x in values]
    for v in pcs.VERSIONS:
        s = det if registry.is_pending(det) else det["seeds"][v]
        src = _det_mean_source(stats, det)
        out += [_det_row("P1 detection seeds 42/123/2026", f"mean_acc_{m}", _pick(s, m), v, hw,
                         src) for m in ("mean", "std")]  # fmt: skip
    return out


def _det_row(label: str, metric: str, value: Any, version: str, hw: str,
             src: tuple[str, str]) -> dict[str, Any]:  # fmt: skip
    return {"table": DETECTION_SEEDS_TABLE, "row": label, "metric": metric, "value": value,
            "split": "test", "version": version, "hardware": hw, "source": src[0],
            "key": metric, "sha256": src[1]}  # fmt: skip


def _det_seed_source(seed: int, stats: Mapping[str, Any], det: Any) -> tuple[str, str]:
    """A seed's per-image CSV and its SHA-256 (seed 42: the same record as ``phase_c_test``)."""
    from reporting import phase_c_stats as pcs

    if seed == 42:
        fname = pcs.P1_FILES["detection"]
        return fname, ((stats.get("inputs") or {}).get(fname) or {}).get("sha256", "")
    fname = pcs.DET_SEED_CSV[seed]
    rec = {} if registry.is_pending(det) else det["inputs"].get(fname) or {}
    return fname, rec.get("sha256", "")


def _det_mean_source(stats: Mapping[str, Any], det: Any) -> tuple[str, str]:
    """The three block files the mean and std read, with their hashes in the same order; empty
    hash (shown PENDING) when any is missing."""
    from reporting import phase_c_stats as pcs

    recs = [(stats.get("inputs") or {}).get("det_p1")]
    if not registry.is_pending(det):
        recs += [det["inputs"].get(pcs.DET_SEED_BLOCK[s]) for s in pcs.DET_SEEDS]
    if len(recs) < 3 or any(r is None or registry.is_pending(r) for r in recs):
        return BLOCKS_SOURCE, ""
    return (", ".join(drive_relative(r["file"]) for r in recs),
            ", ".join(r["sha256"] for r in recs))  # fmt: skip


# ------------------------------------------- Tranche 1 baselines (notebooks 24 and 24b)
BASELINES_TABLE = "baselines"
ADAPTER_TABLE = "adapter_checks"
ADAPTER_TITLE = "Adapter fidelity checks, not results"
BASELINE_PARTS = {"fidelity": "fidelity check", "p1h": "P1 harmonized", "p4": "P4",
                  "p2": "P2", "p3": "P3", "p3b": "P3b", "p1r": "P1 raw",
                  "p2_all": "P2, all 2,434 images (secondary)"}  # fmt: skip
ADAPTER_METRICS = ("reference_source", "generators_compared", "reference_mean", "ours",
                   "difference", "tolerance", "pass", "sample_hash")  # fmt: skip


def _baseline_row(table: str, label: str, metric: str, value: Any, info: Any, version: str,
                  split: str, source: str | None = None,
                  sha: str | None = None) -> dict[str, Any]:  # fmt: skip
    """One baseline number; source and SHA-256 default to the block file's."""
    pend = registry.is_pending(info) or not info
    if sha is None:
        sha = "" if pend else info["sha256"]
    return {"table": table, "row": label, "metric": metric, "value": value, "split": split,
            "version": version,
            "hardware": registry.PENDING_TEXT if pend else info["hardware"],
            "source": source or ("" if pend else f"runs/phase_c/{info['file']}"),
            "key": metric,
            "sha256": sha}  # fmt: skip


def baselines(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Rows from ``baselines.run()`` (``stats['baselines']``; ANALYSIS_PLAN amendment of 14 Dec
    2026): per baseline and test set the block's value with its 95% CI, then ours - baseline on
    the same images with its paired 95% CI (descriptive; no tests), then the pixel AUCs, labelled
    "not paired". Each row's version names the label and code hash of its block."""
    from reporting import baselines as bmod

    bl = stats.get("baselines")
    out: list[dict[str, Any]] = []
    for b in EFF_BASELINES:
        for part in bmod.T1B_PARTS if b in bmod.T1B else bmod.T1C_PARTS:
            name = bmod.block_name(b, part)
            if bl is None:
                out.append(_baseline_row(BASELINES_TABLE, f"{b} {BASELINE_PARTS[part]}", "value",
                                         registry.pending(f"block_{name}.json", NOT_COMPUTED),
                                         {}, "-", "test"))  # fmt: skip
                continue
            out += _baseline_rows(b, part, bl["results"][(b, part)], bl["blocks"][name], bl)
    out += _auc_rows(bl)
    return out


def _baseline_rows(b: str, part: str, r: Mapping[str, Any], info: Any,
                   bl: Mapping[str, Any],
                   table: str = BASELINES_TABLE) -> list[dict[str, Any]]:  # fmt: skip
    from reporting import baselines as bmod

    label = f"{b} {BASELINE_PARTS[part]}"
    if "pending" in r:
        return [_baseline_row(table, label, "value", r["pending"], info, "-", "test")]
    version = f"{r['label']}; src {r['code'][:7]}"
    split = "test" if r["images"] == r["n_total"] else \
        f"test, scored {r['images']} / {r['n_total']}"  # fmt: skip
    csv_rec = bl["inputs"].get(r["csv"]) or {}
    src = (f"runs/phase_c/{r['csv']}", csv_rec.get("sha256", ""))
    out = [_baseline_row(table, label, "images", r["images"], info, version, split,
                         *src)]  # fmt: skip
    px_split = split
    if "pixel_images" in r:
        px_split = f"test, tampered pixel images {r['pixel_images']} / {r['images']} scored"
        out.append(_baseline_row(table, label, "pixel_images", r["pixel_images"], info,
                                 version, px_split, *src))  # fmt: skip
    for m, v in r["metrics"].items():
        ms = px_split if m.startswith("tampered_") else split
        out.append(_baseline_row(table, label, m, v["value"], info, version, ms))
        ci = v["ci"]
        out += [_baseline_row(table, label, f"{m}_ci_{c}",
                              ci if registry.is_pending(ci) else ci[c], info, version, ms,
                              *src) for c in ("lo", "hi")]  # fmt: skip
    for model, diffs in r["paired"].items():
        spec = bmod.OURS[model]
        plabel = _paired_label(spec, b, part)
        pversion = f"ours trained on {spec['training']}; {b}: {version}"
        out += [_baseline_row(table, plabel, f"diff_{m}_{c}",
                              d if registry.is_pending(d) else d[c], info, pversion,
                              px_split if m.startswith("tampered_") else split, *src)
                for m, d in diffs.items() for c in CI]  # fmt: skip
    return out


def _paired_label(spec: Mapping[str, Any], b: str, part: str) -> str:
    """The row label of ours - baseline: our model, the test set and, where it applies, which
    of our runs the rows come from and the like-for-like note."""
    plabel = f"{spec['name']} - {b}, {BASELINE_PARTS[part]}"
    if part == "p3b":
        plabel += " (our rows: post-freeze P3b rerun, notebook 17d)"
    if spec.get("like_for_like"):
        plabel += f" [{spec['like_for_like']}]"
    return plabel


def _auc_rows(bl: Any) -> list[dict[str, Any]]:
    from reporting import baselines as bmod

    out: list[dict[str, Any]] = []
    for part in bmod.T1C_PARTS:
        name = bmod.block_name(bmod.TRUFOR, part)
        info = {} if bl is None else bl["blocks"][name]
        auc = {} if bl is None else bl["auc"][part]
        label = "not paired" if bl is None else bl["auc"]["labels"][part]
        missing = registry.pending(f"block_{name}.json", "baselines not computed")
        row_label = f"pixel AUC {BASELINE_PARTS[part]}"
        out.append(_baseline_row(BASELINES_TABLE, row_label, "auc_pixel_trufor",
                                 auc.get("trufor", missing), info, label, "test"))  # fmt: skip
        if part == "p3b":
            row_label += " (ours: post-freeze P3b rerun, notebook 17d)"
        out.append(_ours_auc_row(row_label, auc.get("ours", missing), info, label,
                                 auc.get("ours_source")))  # fmt: skip
    return out


def _ours_auc_row(row_label: str, v: Any, info: Any, label: str, src: Any) -> dict[str, Any]:
    """Our pixel AUC; its source, hash and hardware are our block's, not TruFor's."""
    r = _baseline_row(BASELINES_TABLE, row_label, "auc_pixel_ours", v, info, label, "test")
    if src:
        r.update(source=src["file"], sha256=src["sha256"], hardware=src["hardware"])
    else:
        r.update(source=registry.PENDING_TEXT, sha256="", hardware=registry.PENDING_TEXT)
    return r


def adapter_checks(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The adapter fidelity checks (a check, not a result; ANALYSIS_PLAN amendment of 14 Dec
    2026): reference source, generators compared, reference mean, ours, difference, tolerance
    (points), pass and sample hash, recomputed from each fidelity block's CSV."""
    from reporting import baselines as bmod

    bl = stats.get("baselines")
    out: list[dict[str, Any]] = []
    for b in bmod.T1B:
        name = bmod.block_name(b, "fidelity")
        info = {} if bl is None else bl["blocks"][name]
        chk = registry.pending(f"block_{name}.json", NOT_COMPUTED) if bl is None else \
            bl["adapter_checks"][b]  # fmt: skip
        if registry.is_pending(chk):
            out += [_baseline_row(ADAPTER_TABLE, b, m, chk, info, "check, not a result",
                                  "GenImage sample (- images)")
                    for m in ADAPTER_METRICS]  # fmt: skip
            continue
        src = _adapter_source(chk, info, bl)
        split = f"GenImage sample ({chk['images']} images)"
        version = f"{chk['label']}; src {chk['code'][:7]}"
        for m in ADAPTER_METRICS:
            v = chk[m]
            out.append(_baseline_row(ADAPTER_TABLE, b, m, ", ".join(v) if isinstance(v, list)
                                     else v, info, version, split, *src))  # fmt: skip
    return out


def _adapter_source(chk: Mapping[str, Any], info: Any,
                    bl: Mapping[str, Any]) -> tuple[str, str]:  # fmt: skip
    """Both inputs of a check row: its CSV (ours, difference, pass, sample hash are recomputed
    from it) and its fidelity block (reference source, reference mean, tolerance), as
    "csv, block" with their SHA-256 in the same order; empty hash when either is unknown."""
    csv_sha = (bl["inputs"].get(chk["csv"]) or {}).get("sha256", "")
    files = f"runs/phase_c/{chk['csv']}, runs/phase_c/{info['file']}"
    if not csv_sha or not info.get("sha256"):
        return files, ""
    return files, f"{csv_sha}, {info['sha256']}"


# ------------------------------------------------------------------------------- writers
def pending_rows(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in rows if registry.is_pending(r["value"])]


def fmt_float(value: float, digits: int = 4) -> str:
    """Fixed point, or scientific notation when a non-zero value would round to zero."""
    if value != 0 and abs(value) < 0.5 * 10**-digits:
        return f"{value:.2e}"
    return f"{value:.{digits}f}"


def cell(value: Any, digits: int = 4) -> str:
    if registry.is_pending(value):
        return "\\PENDING{" + _tex_escape(str(value["PENDING"])) + "}"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return fmt_float(value, digits)
    return _tex_escape(str(value))


def _tex_escape(s: str) -> str:
    for a, b in (
        ("\\", "\\textbackslash{}"),
        ("_", "\\_"),
        ("%", "\\%"),
        ("&", "\\&"),
        ("#", "\\#"),
    ):
        s = s.replace(a, b)
    return s


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Full precision; PENDING written as ``PENDING:<file> (<why>)``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            v = r["value"]
            text = f"PENDING:{v['PENDING']} ({v['why']})" if registry.is_pending(v) else v
            w.writerow({**{k: r[k] for k in FIELDS}, "value": text})
    return path


def write_tex(rows: Sequence[Mapping[str, Any]], path: Path, caption: str) -> Path:
    """A long-format LaTeX table (row, metric, split, version, hardware, value)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% generated by reporting.tables (notebook 20); do not edit by hand",
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{{_tex_escape(caption)}}}",
        "\\begin{tabular}{llllll}",
        HLINE,
        "Row & Metric & Split & Version & Hardware & Value \\\\",
        HLINE,
    ]
    for r in rows:
        lines.append(
            " & ".join(
                [_tex_escape(str(r[k])) for k in ("row", "metric", "split", "version", "hardware")]
                + [cell(r["value"])]
            )
            + " \\\\"
        )
    lines += [HLINE, "\\end{tabular}", "\\end{table}", ""]
    path.write_text("\n".join(lines))
    return path


# ----------------------------------- P4, P5 and CC of the Phase C main run (amendment 16 Dec 2026)
P4_TABLE, P5_TABLE, CC_TABLE = "p4_ours", "p5_robustness", "cc"
ROBUST_NOT_RUN = "robustness.run() not computed"
P4_LABEL = {"unified": "unified model, seed 42", "detection": "detection model, seed 42"}
P5_LABEL = {"p5_det": "detection model, GenImage part", "p5_uni": "unified model, DiffSeg30k part"}


def _robust(stats: Mapping[str, Any], name: str) -> tuple[Any, Any]:
    rb = stats.get("robustness")
    if rb is None:
        missing = registry.pending(f"block_{name}.json", ROBUST_NOT_RUN)
        return missing, missing
    return rb["blocks"][name], rb["results"][name]


def _robust_version(info: Any) -> str:
    if registry.is_pending(info):
        return "-"
    return f"Phase C main run, seed 42; src {info['code'][:7]}"


def _ci_rows(table: str, label: str, metric: str, v: Mapping[str, Any], info: Any, version: str,
             split: str, src: tuple[str, str]) -> list[dict[str, Any]]:  # fmt: skip
    out = [_baseline_row(table, label, metric, v["value"], info, version, split)]
    out += [_baseline_row(table, label, f"{metric}_ci_{c}", v["ci"][c], info, version, split, *src)
            for c in ("lo", "hi")]  # fmt: skip
    return out


def _csv_src(rb: Mapping[str, Any], r: Mapping[str, Any]) -> tuple[str, str]:
    rec = rb["inputs"].get(r["csv"]) or {}
    return f"runs/phase_c/{r['csv']}", rec.get("sha256", "")


def p4_ours(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Our models on P4 (Chameleon, 5,000 images): accuracy with its 95% CI (image bootstrap),
    real / fake recall and AP as point values, from block_p4.json and its CSV."""
    from reporting import robustness as rmod

    info, r = _robust(stats, "p4")
    if registry.is_pending(r):
        return [_baseline_row(P4_TABLE, "P4", "value", r, info, "-", "test")]
    version, src = _robust_version(info), _csv_src(stats["robustness"], r)
    out: list[dict[str, Any]] = []
    for head in rmod.P4_HEADS:
        h, label = r["heads"][head], P4_LABEL[head]
        out.append(_baseline_row(P4_TABLE, label, "images", h["images"], info, version, "test",
                                 *src))  # fmt: skip
        out += _ci_rows(P4_TABLE, label, "acc", h["acc"], info, version, "test", src)
        out += [_baseline_row(P4_TABLE, label, k, h[k], info, version, "test")
                for k in rmod.P4_POINT]  # fmt: skip
    return out


def p5_robustness(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """P5 as pre-registered (13 conditions; descriptive, no tests): per condition the detection
    model's accuracy (CI) and AP on the GenImage part, and the unified model's edited accuracy (CI)
    and pooled pixel metrics (point values: the main-run CSV keeps no TP / FP / FN) on the
    DiffSeg30k part."""
    from reporting import robustness as rmod

    out: list[dict[str, Any]] = []
    for name in rmod.P5:
        info, r = _robust(stats, name)
        if registry.is_pending(r):
            out.append(_baseline_row(P5_TABLE, P5_LABEL[name], "value", r, info, "-", "test"))
            continue
        version, src = _robust_version(info), _csv_src(stats["robustness"], r)
        for cond in rmod.CONDITIONS:
            c, label = r["conditions"][cond], f"{P5_LABEL[name]}, {cond}"
            out.append(_baseline_row(P5_TABLE, label, "images", c["images"], info, version,
                                     "test", *src))  # fmt: skip
            if name == "p5_det":
                out += _ci_rows(P5_TABLE, label, "acc", c["acc"], info, version, "test", src)
                points = rmod.P5_DET_POINT
            else:
                out += _ci_rows(P5_TABLE, label, "image_acc_edited", c["image_acc_edited"], info,
                                version, "test", src)  # fmt: skip
                points = rmod.P5_UNI_POINT
            out += [_baseline_row(P5_TABLE, label, k, c[k], info, version, "test")
                    for k in points]  # fmt: skip
    return out


def cc(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Counterfactual consistency of the unified model (seed 42): passed / scored regions and
    their share, all regions (flagged SID-Set masks excluded), edited images only, with the
    flagged masks (sensitivity) and per part; values recomputed from cc_regions_seed42.csv
    (hash checked)."""
    from reporting import robustness as rmod

    info, r = _robust(stats, "cc")
    if registry.is_pending(r):
        return [_baseline_row(CC_TABLE, "CC", "value", r, info, "-", "test")]
    version = _robust_version(info)
    rule = r["rule"]
    version += f"; delta {rule['delta']}, min token share {rule['min_token_share']}"
    out = [_baseline_row(CC_TABLE, "images with regions", "images", r["images_with_regions"],
                         info, version, "test")]  # fmt: skip
    groups = [(g, r[g]) for g in rmod.CC_GROUPS]
    groups += [(f"part {p}", v) for p, v in r["by_part"].items()]
    for label, g in groups:
        out += [_baseline_row(CC_TABLE, label, k, g[k], info, version, "test")
                for k in rmod.CC_KEYS]  # fmt: skip
    return out


# ---------------------------------------------------------------- ablation 2 (Tranche 2)
ABL2_TABLE = "ablation2"
ABL2_NOT_RUN = "ablation 2 not computed (notebook 20 did not run reporting.ablation2)"
ABL2_POINTS = ("full", "ablation", "p", "p_holm", "two_sd", "verdict")


def ablation2(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Ablation 2, semantic-only (Holm family of 5, the three-part decision rule): per comparison
    the images, both models' values, the paired difference (full - semantic-only) with its plain
    95% CI, the raw and Holm p and 2 x the full model's 3-seed SD; PENDING as one row until all
    five can be computed."""
    return _ablation2_rows(stats.get("ablation2"), ABL2_TABLE)


def _ablation2_rows(
    a2: Any,
    table: str,
    extra: tuple[str, ...] = (),
    first_block: str = "block_ablation_semantic_only_s42_p1.json",
    not_run: str = ABL2_NOT_RUN,
) -> list[dict[str, Any]]:
    """The rows of one ablation 2 family (``ablation2``, ``ablation2_rest`` or
    ``ablation2_trace``)."""
    if a2 is None:
        missing = registry.pending(first_block, not_run)
        return [_baseline_row(table, "family", "value", missing, missing, "-", "test")]
    r = a2["result"]
    if registry.is_pending(r):
        return [_baseline_row(table, "family", "value", r, r, "-", "test")]
    out: list[dict[str, Any]] = []
    for c in r["family"]:
        info = a2["blocks"][c["protocol"].lower()]
        version = f"seed 42 vs full model seed 42; src {info['code'][:7]}; unit: {c['unit']}"
        if table != ABL2_TABLE and c["protocol"] == "P2":
            version += "; the 1,948 images outside the CP4 dev hold-out"
        label = f"{c['protocol']} {c['metric']}"
        out.append(_baseline_row(table, label, "images", c["n"], info, version, "test"))
        out += [
            _baseline_row(table, label, k, c[k], info, version, "test") for k in ABL2_POINTS[:2]
        ]
        out.append(
            _baseline_row(table, label, "diff", c["diff"]["estimate"], info, version, "test")
        )
        out += [
            _baseline_row(table, label, f"diff_ci_{k}", c["diff"][k], info, version, "test")
            for k in ("lo", "hi")
        ]
        out += [
            _baseline_row(table, label, k, c[k], info, version, "test")
            for k in (*ABL2_POINTS[2:], *(e for e in extra if e in c))
        ]
    return out


# ---------------------------------------------------------------- P2 on the other 80% (23 Dec 2026)
P2R_TABLE, ABL2R_TABLE = "p2_rest", "ablation2_rest"
TRUFOR_REST = "TruFor P2 rest"
P2R_NOT_RUN = "P2 other 80% not computed (notebook 20 did not run reporting.p2rest)"


def ablation2_rest(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Ablation 2 with its P2 comparisons on the 1,948 images outside the CP4 dev hold-out
    (ANALYSIS_PLAN amendment of 23 Dec 2026); Holm and the three-part rule rerun on the family;
    ``two_sd`` from the three seeds on the same images, ``two_sd_fixed`` the amendment's value."""
    pr = stats.get("p2_rest")
    a2 = None if pr is None else pr["ablation2"]
    if a2 is not None and registry.is_pending(a2):
        a2 = {"result": a2}
    return _ablation2_rows(a2, ABL2R_TABLE, ("two_sd_fixed", "verdict_fixed_two_sd"))


def ablation2_rest_caption(pr: Any) -> str:
    """Ablation 2's caption, plus what changes when its P2 comparisons use the other 80%."""
    a2 = None if pr is None else pr["ablation2"]
    if a2 is not None and registry.is_pending(a2):
        a2 = {"result": a2}
    return ablation2_caption(a2) + (
        " P2 comparisons on the 1,948 images outside the CP4 dev hold-out (ANALYSIS_PLAN amendment"
        " of 23 Dec 2026); P1 and P3 unchanged; Holm and the rule rerun on this family. two_sd for"
        " P2 is 2 x the SD of the three seeds on the same 1,948 images; two_sd_fixed is the"
        " amendment's full-set value and verdict_fixed_two_sd the verdict with it."
    )


def p2_rest(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Ours (three seeds, mean and SD) and TruFor on the 1,948 images outside the CP4 dev
    hold-out, from the hashed per-image counts (ANALYSIS_PLAN amendment of 23 Dec 2026)."""
    pr = stats.get("p2_rest")
    if pr is None or registry.is_pending(pr.get("dev")):
        why = registry.pending("cp4_dev_split.json", P2R_NOT_RUN) if pr is None else pr["dev"]
        return [_baseline_row(P2R_TABLE, "P2 other 80%", "value", why, why, "-", "test")]
    hw = (stats.get("hardware") or {}).get("hardware", registry.PENDING_TEXT)
    dev = pr["dev"]
    ver = f"1,948 of 2,434 P2 images; dev list {dev['dev_sha256'][:12]} (cp4_dev_split.json)"
    out: list[dict[str, Any]] = []
    srcs, shas = [], []
    for seed in (42, 123, 2026):
        e = pr["ours"][seed]
        name = f"P2 unified_s{seed} rest"
        if registry.is_pending(e):
            out.append(_baseline_row(P2R_TABLE, name, "value", e, e, ver, "test"))
            continue
        sha = stats["inputs"][e["csv"]]["sha256"]
        info = {"sha256": sha, "hardware": hw, "file": e["csv"]}
        srcs.append(e["csv"]), shas.append(sha)
        out.append(_baseline_row(P2R_TABLE, name, "images", e["images"], info, ver, "test"))
        out += [
            _baseline_row(P2R_TABLE, name, f"{m}_{c}", e[m][c], info, ver, "test")
            for m in ("iou", "f1")
            for c in CI
        ]
    seeds = pr["seeds"]
    if registry.is_pending(seeds):
        out.append(_baseline_row(P2R_TABLE, "seeds p2 rest", "value", seeds, seeds, ver, "test"))
    else:
        info = {"sha256": ", ".join(shas), "hardware": hw, "file": ", ".join(srcs)}
        out += [
            _baseline_row(P2R_TABLE, f"seeds p2_{m}_rest", k, seeds[m][k], info, ver, "test")
            for m in ("iou", "f1")
            for k in ("mean", "std")
        ]
    t = pr["trufor"]
    if registry.is_pending(t):
        out.append(_baseline_row(P2R_TABLE, TRUFOR_REST, "value", t, t, ver, "test"))
        return out
    tver = f"released weights, zero-shot; {ver}"
    return out + _rest_rows(P2R_TABLE, TRUFOR_REST, "TruFor", t, tver)


def _rest_rows(table: str, name: str, base: str, t: Mapping[str, Any],
               ver: str) -> list[dict[str, Any]]:  # fmt: skip
    """A baseline on the 1,948 images (``p2rest._trufor``'s result): images, each P2 metric with
    its CI, and ours (unified, seed 42) - baseline paired on the same images."""
    info = {"sha256": t["block"]["csv_sha256"], "hardware": t["block"]["hardware"],
            "file": t["csv"]}  # fmt: skip
    out = [_baseline_row(table, name, "images", t["images"], info, ver, "test")]
    for m in ("image_acc_edited", "iou_edited", "f1_pooled"):
        out += [
            _baseline_row(
                table, name, f"{m}{'' if c == 'estimate' else '_ci_' + c}", t["metrics"][m][c],
                info, ver, "test",
            )
            for c in CI
        ]  # fmt: skip
        out += [
            _baseline_row(
                table, f"ours: unified model, seed 42 - {base}, P2 rest", f"diff_{m}_{c}",
                t["paired"][m][c], info, ver, "test",
            )
            for c in CI
        ]  # fmt: skip
    return out


def ablation2_caption(a2: Any) -> str:
    """The caption: the family, the rule, the sign, single seed; n per comparison from the data."""
    from reporting import ablation2 as amod

    head = (
        "Ablation 2, semantic-only (ANALYSIS_PLAN, Tranche 2 amendment of 15 Dec 2026 and its "
        "correction): the full model's seed 42 vs the same configuration without the trace "
        "branch, the fusion and the decoder's trace laterals (seed 42, notebook 26, L4 bf16), "
        "on the same images. Paired bootstrap, 10,000 resamples, seed 42; plain 95% percentile "
        "CI; p = min(1, 2 x min(share <= 0, share >= 0)) from the same draws; Holm over the "
        f"family of 5. {amod.SIGN}. A difference is real only if its CI excludes 0, its Holm p "
        "< 0.05 and |difference| > 2 x the full model's 3-seed SD (seeds 42 / 123 / 2026, "
        "fixed in the amendment); otherwise no detectable difference. One seed: the ablation's "
        "own training variance is not measured; the 2 x SD clause stands in for it."
    )
    r = None if a2 is None else a2["result"]
    if r is None or registry.is_pending(r):
        return head + " PENDING: " + (r["why"] if r else ABL2_NOT_RUN) + "."
    ns = "; ".join(
        f"{c['protocol']} {c['metric']} n = {c['n']:,} ({c['unit']})" for c in r["family"]
    )
    return f"{head} Images per comparison: {ns}."


ABL4_TABLE = "ablation4"


def _row(table: str, label: str, metric: str, value: Any, src: Any, version: str = "-",
         split: str = "-", source: str | None = None,
         sha: str | None = None) -> dict[str, Any]:  # fmt: skip
    """One row from a registry input ``src`` (or PENDING); source / SHA-256 default to its own."""
    pend = registry.is_pending(src)
    if sha is None:
        sha = "" if pend else src["sha256"]
    if source is None:
        source = src["PENDING"] if pend else src["file"]
    return {"table": table, "row": label, "metric": metric, "value": value, "split": split,
            "version": version, "hardware": registry.PENDING_TEXT if pend else src["hardware"],
            "source": source, "key": metric, "sha256": sha}  # fmt: skip


def ablation4(a4: Mapping[str, Any], src: Any) -> list[dict[str, Any]]:
    """Ablation 4 (descriptive): per order the L4 mean token-deletion AUC and its verdict against
    random, the paired differences alpha - Grad-CAM++ and alpha - decoder with their 95% CIs, and
    alpha's EPG / randomization checks. One PENDING row until notebook 27's result reproduces."""
    from reporting import ablation4 as amod

    r = a4["result"]
    if registry.is_pending(r):
        return [_row(ABL4_TABLE, "token deletion", "value", r, src)]
    csv_src, csv_sha = a4["csv"]["file"], a4["csv"]["sha256"]
    version = f"L4 rerun ({r['hardware']}); {r['images']} P6 images"
    out = []
    for o in amod.ORDERS:
        out.append(_row(ABL4_TABLE, f"token deletion: {o}", "mean_auc", r["means"][o], src,
                        version, "test", csv_src, csv_sha))  # fmt: skip
        if o in r["verdicts"]:
            out.append(_row(ABL4_TABLE, f"token deletion: {o}", "verdict_vs_random",
                            r["verdicts"][o], src, version, "test"))  # fmt: skip
    for k, d in r["diffs"].items():
        for m, v in (("diff", d["estimate"]), ("diff_ci_lo", d["lo"]), ("diff_ci_hi", d["hi"])):
            out.append(_row(ABL4_TABLE, f"token deletion: {k}", m, v, src, version, "test",
                            csv_src, csv_sha))  # fmt: skip
    chk = r.get("alpha_cp5") or {}
    epg, rnd = chk.get("epg") or {}, chk.get("randomization") or {}
    for m, v in (
        ("epg_mean", epg.get("mean_epg")),
        ("epg_ratio_to_area", epg.get("ratio")),
        ("epg_wilcoxon_p", epg.get("wilcoxon_p")),
        ("epg_pass", epg.get("pass")),
        ("ssim_last", rnd.get("ssim_last")),
        ("randomization_pass", rnd.get("pass")),
        ("cp5_pass", chk.get("pass")),
    ):  # fmt: skip
        val = registry.pending(src["file"], f"missing alpha_cp5_checks {m}") if v is None else v
        out.append(_row(ABL4_TABLE, "alpha: CP5 checks (validation)", m, val, src, "L4", "val"))
    return out


def ablation4_caption(a4: Mapping[str, Any]) -> str:
    """The caption, with the hardware label and the one-line note against notebook 15 (T4)."""
    from reporting import ablation4 as amod

    head = (
        "Ablation 4, Grad-CAM++ vs the attention-pooling map alpha (ANALYSIS_PLAN, 16 Dec 2026 "
        "pre-registration and clarification), unified model seed 42. Descriptive: no Holm, no "
        "decision rule; CP5's verdicts and its as-run notebook 15 (T4) record are unchanged. Token "
        "deletion rerun on the L4 for all five orders on notebook 15's 300 P6 images (same steps, "
        "random-order seed and AUC); the decoder and Grad-CAM++ maps are notebook 14's saved maps. "
        f"Paired 95% bootstrap CIs (10,000 resamples, seed 42, image as unit); {amod.SIGN}. "
        "Verdict vs random: notebook 15's rule (mean AUC below random, one-sided paired Wilcoxon "
        "p < 0.01, valid only if the oracle beats random). alpha's EPG (200 edited validation "
        "images) and randomization (30 tiles) use CP5's thresholds; Grad-CAM++ and the decoder are "
        "in the faithfulness table (summaries only, so no paired CI)."
    )
    r = a4["result"]
    if registry.is_pending(r):
        return f"{head} PENDING: {r['why']}."
    vs = r["versus_nb15"]
    parts = [
        (k, v) for k, v in vs.items() if isinstance(v, dict) and v.get("mean_diff") is not None
    ]
    note = "; ".join(f"{k.removeprefix('token_')} {fmt_float(v['mean_diff'])}" for k, v in parts)
    return (
        f"{head} Hardware: {r['hardware']}. Versus notebook 15 (T4 fp16), mean L4 - T4 "
        f"per-image AUC over {vs.get('images', 0)} images: {note or 'not available'}."
    )


P5B_TABLE = "p5_baselines"
P5B_MODELS = {"npr": "NPR", "aide": "AIDE"}
P5B_CONDITIONS = (
    "clean",
    "jpeg_95",
    "jpeg_75",
    "jpeg_50",
    "resize_0.5",
    "resize_0.75",
    "resize_1.5",
    "blur_1",
    "blur_2",
    "blur_3",
    "noise_5",
    "noise_10",
    "noise_20",
)  # robustness.CONDITIONS


P5B_GAP = "--"  # a block that raised: a gap (caption gives the reason), never PENDING or filled


def _p5b_missing(d: Mapping[str, Any], fname: str, n: str, c: str) -> Any:
    blk = (d.get("blocks") or {}).get(f"p5b_{n}_{c}") or {}
    if blk.get("status") == "failed":
        return P5B_GAP
    return registry.pending(fname, f"not computed ({blk.get('status', 'no block')})")


def p5_baselines(src: Any) -> list[dict[str, Any]]:
    """NPR and AIDE under P5 (post hoc, notebook 28): per model and condition the GenImage images,
    accuracy and AP (point values, descriptive). A block that raised is a gap (``P5B_GAP``; the
    caption gives the exception); a condition not yet run is PENDING. Never extrapolated."""
    if registry.is_pending(src):
        return [_row(P5B_TABLE, "NPR / AIDE", "value", src, src)]
    d, fname = src["data"], Path(src["file"]).name
    version = "post hoc; released weights; " + ", ".join(
        f"{P5B_MODELS[n]} {'complete' if d['complete'].get(n) else 'partial'}" for n in P5B_MODELS
    )
    out = []
    for n, name in P5B_MODELS.items():
        got = (d.get("p5") or {}).get(n) or {}
        for c in P5B_CONDITIONS:
            g = got.get(c)  # notebook 28: phasec.p5_summary(...)[model][condition]["genimage"]
            for m in ("images", "acc", "ap"):
                v = g[m] if g else _p5b_missing(d, fname, n, c)
                out.append(_row(P5B_TABLE, f"{name} {c}", m, v, src, version, "P5 GenImage"))
    return out


def p5_baselines_caption(src: Any, sizes: Any) -> str:
    """The caption: post hoc, the conditions, partial runs and the AIDE resize-0.5 gap explained
    with the image sizes counted from the P5 images (``sizes``: imagesize.small_images)."""
    head = (
        "NPR and AIDE under P5, post hoc (ANALYSIS_PLAN, 16 Dec 2026: added after our models' P5 "
        "results existed): released weights, the 4,000 GenImage images of the frozen P5 subset, "
        "the same 13 conditions and seeds as our detection model; accuracy (1 - P(real) >= 0.5) "
        "and AP, point values, descriptive only (no tests)."
    )
    if registry.is_pending(src):
        return f"{head} PENDING: {src['why']}."
    d = src["data"]
    gaps = []
    for n, name in P5B_MODELS.items():
        failed = [k.split("_", 2)[2] for k, b in (d.get("blocks") or {}).items()
                  if k.startswith(f"p5b_{n}_") and b.get("status") == "failed"]  # fmt: skip
        for c in failed:
            exc = str(d["blocks"][f"p5b_{n}_{c}"].get("error", "")).split(":", 1)[0]
            gaps.append(f"{name} {c}: not computable ({exc} in the model's forward pass)")
    text = head + (" Partial: " + "; ".join(gaps) + "." if gaps else "")
    if gaps and sizes is not None and not registry.is_pending(sizes):
        h, w = sizes["smallest_hw"]
        text += (
            f" AIDE needs at least 32 px per side after scaling; {sizes['below']:,} of "
            f"{sizes['images']:,} images {'has' if sizes['below'] == 1 else 'have'} a side below "
            f"{sizes['side']} px (smallest {h} x {w}), so resize 0.5 cannot be scored for every "
            f"image; its cells show {P5B_GAP} (a gap, not filled)."
        )
    elif gaps:
        text += f" Image sizes PENDING: {(sizes or {}).get('why', 'not counted')}."
    return text


BUILDERS = {
    "data_integrity": data_integrity,
    "cp4_dev": cp4_dev,
    "faithfulness": faithfulness,
    "explanations": explanations,
    "verifier": verifier,
    "ablation5": ablation5,
    "cp8_generation": cp8_generation,
    "p7_generation": p7_generation,
    "p7_scoring": p7_scoring,
    "p7_reports": p7_reports,
    "multiregion": multiregion,
    "t4_gate_attempt": t4_gate_attempt,
    "p3b_postfreeze": p3b_postfreeze,
}
# built from phase_c_stats.run() (+ baselines.run()), as phase_c_test: notebook 20 calls them
# ------------------------------------------- post-hoc runs of 23 Dec 2026: T3 (trace-only), R1
ABL2T_TABLE, RAW_TABLE = "ablation2_trace", "baselines_raw"
ABL2T_NOT_RUN = (
    "ablation 2 trace-only not computed (notebook 20 did not run reporting.ablation2_trace)"
)
RAW_NOT_RUN = "R1 not computed (notebook 20 did not run reporting.baselines_raw)"


def ablation2_trace(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Ablation 2's trace-only arm (Tranche 3, post hoc; ANALYSIS_PLAN amendment of 23 Dec 2026):
    its own Holm family of 5 with P2 on the 1,948 images, the three-part rule, then the P2
    comparisons on all 2,434 images as secondary rows (paired CIs; outside the family, no
    verdict)."""
    a2t = stats.get("ablation2_trace")
    first = "block_ablation_trace_only_s42_p1.json"
    out = _ablation2_rows(a2t, ABL2T_TABLE, (), first, ABL2T_NOT_RUN)
    sec = None if a2t is None else a2t.get("secondary")
    if sec is None or registry.is_pending(sec):
        return out
    info = a2t["blocks"]["p2"]
    for c in sec["comparisons"]:
        label = f"P2 {c['metric']} (all 2,434; secondary)"
        version = (
            f"seed 42 vs full model seed 42; src {info['code'][:7]}; unit: {c['unit']}; "
            "outside the Holm family, no verdict"
        )
        out.append(_baseline_row(ABL2T_TABLE, label, "images", c["n"], info, version, "test"))
        out += [
            _baseline_row(ABL2T_TABLE, label, k, c[k], info, version, "test")
            for k in ("full", "ablation")
        ]
        diff = c["diff"]
        out.append(
            _baseline_row(ABL2T_TABLE, label, "diff", diff["estimate"], info, version, "test")
        )
        out += [
            _baseline_row(ABL2T_TABLE, label, f"diff_ci_{k}", diff[k], info, version, "test")
            for k in ("lo", "hi")
        ]
    return out


def ablation2_trace_caption(a2t: Any) -> str:
    """The caption of ``ablation2_trace``; PENDING with its reason, or n per comparison."""
    head = (
        "Ablation 2, trace-only arm (seed 42; post hoc: run after the semantic-only result, "
        "ANALYSIS_PLAN amendment of 23 Dec 2026). diff = full model - trace-only; positive "
        "means the full model (with the semantic branch) is better. Paired bootstrap, 10,000 "
        "resamples, seed 42; Holm over this family of five, separate from the semantic-only "
        "arm's. P2 on the 1,948 images outside the CP4 dev hold-out; the rows marked secondary "
        "are all 2,434 images, outside the family. Verdict: real only if the CI excludes 0, the "
        "Holm p < 0.05 and |diff| > two_sd (2 x the full model's 3-seed SD; for P2 on the same "
        "1,948 images). A single seed: the arm's own training variance is not measured."
    )
    r = None if a2t is None else a2t["result"]
    if r is None or registry.is_pending(r):
        return head + " PENDING: " + (r.get("why") or r["PENDING"] if r else ABL2T_NOT_RUN) + "."
    ns = "; ".join(
        f"{c['protocol']} {c['metric']} n = {c['n']:,} ({c['unit']})" for c in r["family"]
    )
    return f"{head} Images per comparison: {ns}."


def baselines_raw(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """R1 (post hoc; ANALYSIS_PLAN amendment of 23 Dec 2026): NPR and AIDE on raw P1, the same
    20,000 images: mean accuracy with its 95% CI, then ours - baseline (detection-protocol model,
    like-for-like, and unified model) with paired 95% CIs; descriptive, no tests."""
    from reporting import baselines as bmod
    from reporting import baselines_raw as rmod

    br = stats.get("baselines_raw")
    out: list[dict[str, Any]] = []
    for b, low in bmod.T1B.items():
        name = rmod.block_name(low)
        if br is None:
            miss = registry.pending(f"block_{name}.json", RAW_NOT_RUN)
            out.append(_baseline_row(RAW_TABLE, f"{b} P1 raw", "value", miss, {}, "-", "test"))
            continue
        out += _baseline_rows(b, "p1r", br["results"][b], br["blocks"][name], br, RAW_TABLE)
    return out


# ------------------------------------------- R2: DeepLab v3+ trained on our split (post hoc)
R2_TABLE = "r2_deeplab"
R2_NOT_RUN = "R2 not computed (notebook 20 did not run reporting.r2)"


def r2_deeplab(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """R2 (post hoc; ANALYSIS_PLAN amendment of 23 Dec 2026): DeepLab v3+ trained by us on our
    split. P2 on the 1,948 images (main), P2 on all 2,434 (secondary) and P3 (all, unseen
    methods): each value with its 95% CI and ours (unified, seed 42) - DeepLab v3+ paired on the
    same images. Descriptive. Each part is PENDING on its own."""
    from reporting import r2 as rmod

    r = stats.get("r2")
    if r is None:
        miss = registry.pending(f"block_{rmod.BLOCKS['p2']}.json", R2_NOT_RUN)
        return [_baseline_row(R2_TABLE, rmod.NAME, "value", miss, {}, "-", "test")]
    out: list[dict[str, Any]] = []
    rest, info2 = r["results"]["p2_rest"], r["blocks"]["p2"]
    ver = f"{rmod.LABEL}; 1,948 of 2,434 P2 images (outside the CP4 dev hold-out)"
    if registry.is_pending(rest):
        out.append(_baseline_row(R2_TABLE, f"{rmod.NAME} P2 rest", "value", rest, info2, ver,
                                 "test"))  # fmt: skip
    else:
        out += _rest_rows(R2_TABLE, f"{rmod.NAME} P2 rest", rmod.NAME, rest, ver)
    for part, key in (("p2_all", "p2"), ("p3", "p3")):
        res = r["results"][key]
        if registry.is_pending(res):  # one PENDING for the whole run (e.g. blocks from two runs)
            res = {"pending": res}
        res = {**res, "label": rmod.LABEL} if "pending" not in res else res
        out += _baseline_rows(rmod.NAME, part, res, r["blocks"][key], r, R2_TABLE)
    return out


def r2_deeplab_caption(r: Any) -> str:
    """The caption of ``r2_deeplab``: the recipe, the protocol and the published numbers."""
    from reporting import r2 as rmod

    pub = "; ".join(
        f"{p['model']}: {p['metric']} {p['value']} on {p['split']} ({p['source']})"
        for p in rmod.PUBLISHED
    )
    proto = ""
    if r is not None and not registry.is_pending(r["blocks"]["p2"]):
        b = r["blocks"]["p2"]
        proto = f" Inference: {b['protocol']}; model SHA-256 {b['model_sha256'][:12]}."
    return (
        "R2, post hoc (ANALYSIS_PLAN amendment of 23 Dec 2026; notebook 30): DeepLab v3+ "
        "(ResNet-50, ImageNet encoder) trained by us on our DiffSeg30k training split (the six "
        "training editors, DiffSeg30k unedited images and COCO negatives), 20,000 iterations, "
        "seed 42; the last iteration is the model, with no selection on any validation or test "
        f"set. Not the DiffSeg30k paper's checkpoint.{proto} Scored with the same per-image "
        "counts and pooled metrics as our P2 / P3 rescore. 95% bootstrap CIs (10,000 resamples, "
        "seed 42; P2 the image, P3 the BR-Gen source image); ours (unified, seed 42) - DeepLab "
        "v3+ paired on the same images. Descriptive: no tests. P2 main = the 1,948 images "
        "outside the CP4 dev hold-out; all 2,434 is secondary. Published numbers, on the "
        f"paper's own split and never compared on the same images: {pub}."
    )


# ------------------------------------------- R3: SIDA-7B on our images (post hoc, 25 Dec 2026)
R3_TABLE = "r3_sida"
R3_NOT_RUN = "R3 not computed (notebook 20 did not run reporting.r3)"
R3_COMPARISONS = {
    "gated": "gated (main: SIDA's mask counts only when it answers tampered; ours only when it "
    "answers edited)",
    "mask always": "mask always (SIDA upper bound: told the image is tampered; ours as "
    "pre-registered, the mask whatever the verdict)",
}


def _r3_info(r: Mapping[str, Any], name: str) -> dict[str, Any]:
    """A source record (file, SHA-256, hardware) for a file of ``runs/r3``, or {} if not loaded."""
    rec = r["inputs"].get(name)
    if rec is None:
        return {}
    return {"file": name, "sha256": rec["sha256"], "hardware": r["hardware"]}


def _r3_row(label: str, metric: str, value: Any, info: Mapping[str, Any], ver: str) -> dict:
    src = f"runs/r3/{info['file']}" if info else None
    return _baseline_row(R3_TABLE, label, metric, value, info, ver, "test", source=src)


def r3_sida(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """R3 (post hoc; ANALYSIS_PLAN amendments of 25 Dec 2026): SIDA-7B, released weights, on our
    images. The fidelity check, P3 (all, unseen editors) and P2 (the 1,948) pooled IoU of both
    models with ours - SIDA paired, gated (main) and mask always; the share of edited images each
    model calls edited; SIDA on P3b; Part B's status. Descriptive. Each part is PENDING on its
    own; a budget-fallback subset is labelled as such (``r3.part_label``)."""
    from reporting import r3 as rmod

    r = stats.get("r3")
    if r is None:
        miss = registry.pending(rmod.RESULT, R3_NOT_RUN)
        return [_baseline_row(R3_TABLE, rmod.NAME, "value", miss, {}, "-", "test")]
    out = _r3_fidelity_rows(r)
    for kind in ("p3", "p2"):
        out += _r3_localization_rows(r, kind)
    return out + _r3_p3b_rows(r) + _r3_partb_rows(r)


def _r3_fidelity_rows(r: Mapping[str, Any]) -> list[dict[str, Any]]:
    from reporting import r3 as rmod

    fid, info = r["fidelity"], _r3_info(r, rmod.RESULT)
    if registry.is_pending(fid):
        return [_r3_row("fidelity", "value", fid, info, "-")]
    ver = f"{rmod.LABEL}; SID-Set test subset, {fid['images']:,} images"
    if fid["carried_over"]:
        ver += f"; {fid['carried_over']}"
    label = "fidelity: the authors' test code against the SIDA paper"
    metrics = (
        "ciou",
        "ciou_published",
        "ciou_diff",
        "ciou_tolerance",
        "class_mean_accuracy",
        "accuracy_published",
        "accuracy_diff",
        "accuracy_tolerance",
        "pass",
    )
    return [_r3_row(label, m, fid[m], info, ver) for m in metrics]


def _r3_localization_rows(r: Mapping[str, Any], kind: str) -> list[dict[str, Any]]:
    from reporting import r3 as rmod

    res = r["results"][kind]
    info = _r3_info(r, f"block_{rmod.BLOCKS[kind]}.json")
    if registry.is_pending(res):
        return [_r3_row(f"{rmod.NAME} {kind.upper()}", "value", res, info, "-")]
    out: list[dict[str, Any]] = []
    for part, comps in res["parts"].items():
        for comp, v in comps.items():
            label = f"{res['labels'][part]}: {comp}"
            ver = f"{rmod.LABEL}; {R3_COMPARISONS[comp]}; unit: {v['unit']}; descriptive"
            vals = {
                "images": v["images"],
                "ours_iou_edited": v["ours"],
                "sida_iou_edited": v["sida"],
                **{f"diff_iou_edited_{c}": v["diff"][c] for c in CI},
            }
            out += [_r3_row(label, m, x, info, ver) for m, x in vals.items()]
    label = f"{res['labels'][kind]}: share called edited"
    ver = f"{rmod.LABEL}; every image in this set is edited; descriptive"
    return out + [
        _r3_row(label, m, res["called"][m], info, ver) for m in ("images", "ours", "sida")
    ]


def _r3_p3b_rows(r: Mapping[str, Any]) -> list[dict[str, Any]]:
    from reporting import r3 as rmod

    p3b, info = r["p3b"], _r3_info(r, rmod.RESULT)
    if registry.is_pending(p3b):
        return [_r3_row("P3b SID-Set", "value", p3b, info, "-")]
    ver = f"{rmod.LABEL}; SIDA's own training distribution; ours is not paired here"
    metrics = (
        "images",
        "acc",
        "macro_f1",
        "tampered_images",
        "tampered_iou_gated",
        "tampered_iou_mask_always",
    )
    return [_r3_row("P3b SID-Set, SIDA-7B", m, p3b[m], info, ver) for m in metrics]


def _r3_partb_rows(r: Mapping[str, Any]) -> list[dict[str, Any]]:
    from reporting import r3 as rmod

    pb, info = r["partb"], _r3_info(r, rmod.PARTB)
    if registry.is_pending(pb):
        return [_r3_row("Part B (explanations)", "status", pb, info, "-")]
    ver = f"{rmod.LABEL}; stopped by its pre-registered projection rule"
    metrics = (
        "status",
        "images",
        "described",
        "seconds_per_image",
        "projected_r3_total_cu",
        "cap_cu",
    )
    return [_r3_row("Part B (explanations)", m, pb[m], info, ver) for m in metrics]


def r3_sida_caption(r: Any) -> str:
    """The caption of ``r3_sida``."""
    hw = "" if r is None else f" Hardware: {r['hardware']}."
    return (
        "R3, post hoc (ANALYSIS_PLAN amendments of 25 Dec 2026; notebooks 35 and 35b): SIDA-7B "
        "with its released weights, not retrained. SIDA's mask is read with a fixed 'tampered' "
        "answer for every image. Gated (main): SIDA's mask counts only when its verdict is "
        "tampered, ours only when our verdict is edited. Mask always: SIDA's upper bound (as if "
        "told the image is tampered) against ours as pre-registered (the mask whatever the "
        "verdict). Pooled edited IoU on the same images; ours (unified, seed 42) - SIDA paired, "
        "95% bootstrap CIs (10,000 resamples, seed 42; P2 the image, P3 the BR-Gen source "
        "image). P3 unseen editors leaves out SDXL, one of our training editors. The P3 CSVs "
        "store per-image IoU and area shares, not counts: counts are rebuilt with our image "
        "sizes and must reproduce the block's pooled IoU within "
        f"{_r3_tol()}. Descriptive: no tests. P3b is SIDA's own training distribution; our "
        "P3b numbers are in p3b_postfreeze and are not paired with SIDA's. Part B (SIDA's "
        "explanations) was not run: its projected cost passed the 15 CU cap after 20 images, as "
        f"pre-registered.{hw}"
    )


def _r3_tol() -> str:
    from reporting import r3 as rmod

    return f"{rmod.REBUILD_TOL:g}"


# ------------------------------------------- error breakdown, ours and DeepLab v3+ (24 Dec 2026)
ERR_TABLE = "errors"
ERR_NOT_RUN = "error breakdown not computed (notebook 20 did not run reporting.errors)"
ERR_SETS = {
    "p2": "P2, 1,948 images outside the CP4 dev hold-out",
    "p3": "P3, all 6,000 BR-Gen images",
}


def errors(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Localization error breakdown (descriptive; Dhanush, 24 Dec 2026): per subset the images,
    each model's pooled IoU, missed share and false-mark ratio, and ours - DeepLab v3+ pooled IoU
    paired with its 95% CI; then the pixel AUCs the blocks already store."""
    e = stats.get("errors")
    if e is None:
        miss = registry.pending("reporting.errors", ERR_NOT_RUN)
        return [_baseline_row(ERR_TABLE, "errors", "value", miss, {}, "-", "test")]
    out: list[dict[str, Any]] = []
    for kind, label in ERR_SETS.items():
        part = e[kind]
        if registry.is_pending(part):
            out.append(_baseline_row(ERR_TABLE, label, "value", part, part, "-", "test"))
            continue
        ours_rec, dl_rec = _err_sources(e, kind)
        for s in part:
            row = f"{kind.upper()} {s['subset']}"
            ver = f"{label}; unit: {s['unit']}; descriptive"
            out.append(_baseline_row(ERR_TABLE, row, "images", s["n"], ours_rec, ver, "test"))
            out += [
                _baseline_row(ERR_TABLE, row, f"{who}_{m}", s[key][m], rec, ver, "test")
                for who, key, rec in (("ours", "ours", ours_rec), ("deeplab", "deeplab", dl_rec))
                for m in ("iou", "missed", "false_marks")
            ]
            diff = s["diff_iou"]
            out += [
                _baseline_row(ERR_TABLE, row, f"diff_iou_{c}", diff[c], dl_rec, ver, "test")
                for c in CI
            ]
    for a in e["auc"]:
        row = f"{a['set']} pixel AUC {a['part']}"
        ver = "stored in the blocks; threshold-free; P2 parts are all 2,434 images"
        for who in ("ours", "deeplab"):
            rec = {"sha256": a[f"{who}_sha256"], "hardware": e["hardware"][who],
                   "file": a[f"{who}_file"]}  # fmt: skip
            out.append(_baseline_row(ERR_TABLE, row, f"{who}_auc_pixel", a[who], rec, ver, "test"))
    return out


def _err_sources(e: Mapping[str, Any], kind: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The input records of a set: our rescore CSV and DeepLab v3+'s CSV (P2) or log (P3)."""
    from reporting import r2 as rmod

    ours_name = e["ours_csv"].get(kind, f"rescore_counts_s42_{kind}.csv")
    dl_name = "r2_counts_deeplab_p2.csv" if kind == "p2" else rmod.P3_LOG
    rec, hw = e["inputs"], e["hardware"]
    return (
        {"sha256": (rec.get(ours_name) or {}).get("sha256", ""), "hardware": hw["ours"],
         "file": ours_name},
        {"sha256": (rec.get(dl_name) or {}).get("sha256", ""), "hardware": hw["deeplab"],
         "file": dl_name},
    )  # fmt: skip


def errors_caption(e: Any) -> str:
    """The caption of ``errors``, naming any part that is PENDING and why."""
    pending = "" if e is not None else f" PENDING: {ERR_NOT_RUN}."
    for kind, label in ERR_SETS.items():
        part = None if e is None else e.get(kind)
        if part is not None and registry.is_pending(part):
            pending += f" {label}: PENDING ({part['why']})."
    return (
        "Localization error breakdown, ours (unified, seed 42) and DeepLab v3+ (R2, post hoc; "
        "trained by us on our split), descriptive (Dhanush, 24 Dec 2026); no new inference, no "
        "threshold or recipe change. Missed = FN / edited pixels; false marks = FP / edited "
        "pixels (can exceed 1). P2: the 1,948 images outside the CP4 dev hold-out, by base type "
        "and edited share (bins of phasec.SHARE_BINS, fixed for P3 before any result). P3: all "
        "6,000 BR-Gen images, the unseen methods, by method and region. diff_iou = ours - "
        "DeepLab v3+ pooled IoU on the same images, bootstrap 95% CI (10,000 resamples, seed 42; "
        "P3 with the BR-Gen source image as the unit); no tests. Pixel AUC: only the values the "
        "blocks already store, for parts stored for both models (P2 parts are all 2,434 images). "
        "The P2 all and P3 all rows repeat estimates of the r2_deeplab table; their CIs can differ "
        "in the last digit (another resampling order), and r2_deeplab is quoted for them."
    ) + pending


# ------------------------------- localization references after the r14 review (29 Dec 2026)
LOCREF_TABLE = "locref"
LOCREF_NOT_RUN = "localization references not computed (notebook 20 did not run reporting.locref)"
LOCREF_SETS = {"p2": "P2 DiffSeg30k, 1,948", "p3": "P3 BR-Gen, 6,000"}


def _locref_model_rows(x: Mapping[str, Any], m: str, add: Any, ver: str) -> None:
    e = x["models"][m]
    if registry.is_pending(e):
        add(f"{m}_iou", e)
        return
    mv = ver + ("; counts rebuilt from rounded per-image shares" if e["rebuilt"] else "")
    add(f"{m}_images", e["images"], v=mv)
    add(f"{m}_iou", e["model"]["iou"], v=mv)
    add(f"{m}_mcc", e["model"]["mcc"], v=mv)
    add(f"{m}_mcc_defined", e["model"]["mcc_defined"], v=mv)
    add(f"{m}_mark_all_iou", e["mark_all"]["iou"], v=mv)
    for metric in ("iou", "mcc"):
        for c in CI:
            add(f"{m}_diff_{metric}_{c}", e[f"diff_{metric}"][c], v=mv)


def _locref_subset_rows(x: Mapping[str, Any], name: str, info: Any) -> list[dict[str, Any]]:
    """The rows of one set, pixel scope and subset."""
    from reporting import locref as lmod

    ver = "post hoc (29 Dec 2026); descriptive; pooled over images"
    out: list[dict[str, Any]] = []

    def add(metric: str, value: Any, v: str = ver) -> None:
        out.append(_baseline_row(LOCREF_TABLE, name, metric, value, info, v, "test"))

    add("images", x["images"])
    add("mark_all_iou", x["mark_all"]["iou"])
    add("mark_all_mcc_defined", x["mark_all"]["mcc_defined"])
    for s, v in x["seeds"].items():
        for m in ("iou", "mcc", "mcc_defined"):
            add(f"ours_s{s}_{m}", v if registry.is_pending(v) else v[m])
    for m, ss in (x.get("seed_summary") or {}).items():
        add(f"ours_mean_{m}", ss["mean"])
        add(f"ours_sd_{m}", ss["std"])
    for m, _lab in lmod.MODELS:
        _locref_model_rows(x, m, add, ver)
    return out


def locref(stats: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Post-hoc localization references (ANALYSIS_PLAN, 29 Dec 2026): per set, pixel scope and
    subset the mark-every-pixel IoU, our three seeds (IoU, MCC), each baseline's IoU and MCC on
    the images it scored and ours - baseline (IoU, MCC) with paired 95% CIs. Descriptive."""
    r = stats.get("locref")
    if r is None or "pending" in r:
        miss = registry.pending("reporting.locref", LOCREF_NOT_RUN) if r is None else r["pending"]
        return [_baseline_row(LOCREF_TABLE, "locref", "value", miss, {}, "-", "test")]
    inputs = r.get("inputs") or {}
    hw = (stats.get("hardware") or {}).get("hardware", registry.PENDING_TEXT)
    out: list[dict[str, Any]] = []
    for kind, label in LOCREF_SETS.items():
        out += _locref_set_rows(kind, label, r[kind], inputs, hw)
    return out


def _locref_set_rows(
    kind: str, label: str, part: Mapping[str, Any], inputs: Mapping[str, Any], hw: str
) -> list[dict[str, Any]]:
    """The rows of one set, every pixel scope and subset."""
    src = f"rescore_counts_s42_{kind}.csv"
    info = {"file": src, "sha256": (inputs.get(src) or {}).get("sha256", ""), "hardware": hw}
    out: list[dict[str, Any]] = []
    for scope, rows in part.items():
        for x in rows:
            name = f"{label}, {scope.replace('_', ' ')}, {x['subset']}"
            if "pending" in x:
                miss = registry.pending(src, x["pending"])
                ver = "post hoc (29 Dec 2026)"
                out.append(_baseline_row(LOCREF_TABLE, name, "value", miss, {}, ver, "test"))
            else:
                out += _locref_subset_rows(x, name, info)
    return out


def locref_caption(r: Any) -> str:
    pending = f" PENDING: {LOCREF_NOT_RUN}." if r is None else ""
    if isinstance(r, dict) and "pending" in r:
        pending = f" PENDING: {r['pending'].get('why', '')}."
    return (
        "Localization references, post hoc (ANALYSIS_PLAN amendment of 29 Dec 2026, after the r14 "
        "review); descriptive, no tests; no new inference (saved per-image TP / FP / FN / TN "
        "at 0.5). "
        "mark_all_iou: every pixel marked edited, i.e. the edited share of the pixels of the same "
        "images; its MCC is undefined (0 by convention). MCC pooled from summed counts; every MCC "
        "has a *_mcc_defined row, False where it is undefined and shown as 0. P2: the "
        "1,948 images outside the CP4 dev hold-out, all edited pixels and held-out-editor pixels "
        "(Glide, Kolors; training-editor pixels ignored). P3: all 6,000 BR-Gen images, unseen "
        "editors, clean (ImageNet + Places, unseen) and region / source within the unseen editors. "
        "Each baseline on the images it scored (TruFor 5,995 of 6,000 on P3); ours - baseline on "
        "the same images, bootstrap 95% CI (10,000 resamples, seed 42; P3 with the BR-Gen source "
        "image as cluster). SIDA-7B gated is paired with ours gated. DeepLab v3+ and SIDA-7B on P3 "
        "(and TruFor when read from its CSV) use counts rebuilt from rounded per-image shares."
    ) + pending


STATS_BUILDERS = {
    "baselines": baselines,
    "adapter_checks": adapter_checks,
    "p4_ours": p4_ours,
    "p5_robustness": p5_robustness,
    "cc": cc,
    "ablation2": ablation2,
    "p2_rest": p2_rest,
    "ablation2_rest": ablation2_rest,
    "ablation2_trace": ablation2_trace,
    "baselines_raw": baselines_raw,
    "r2_deeplab": r2_deeplab,
    "errors": errors,
    "r3_sida": r3_sida,
    "locref": locref,
}

# input name -> (the only tables its rows may appear in, its name in errors). The post-freeze
# P3b rerun may also feed the baselines table: TruFor is compared on P3b with our 17d rows
# (Dhanush, 9 and 14 Dec 2026), each such row labelled "post-freeze P3b rerun, notebook 17d".
ISOLATED = {
    "t4_gate": (("t4_gate_attempt",), "T4 gate"),
    "p3b_postfreeze": (("p3b_postfreeze", "baselines"), "P3b post-freeze"),
}


def check_t4_isolated(tables: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    """The 1 Dec T4 gate file and the post-freeze P3b rerun may each feed only their own table."""
    for src_name, (own, what) in ISOLATED.items():
        f = inputs.FILES[src_name]
        for name, rows in tables.items():
            if name not in own and any(r["source"] == f for r in rows):
                raise registry.RegistryError(f"{what} rows in table {name}")
    for name, rows in tables.items():
        if (
            any(r["hardware"] in registry.EXCLUDED_LABELS for r in rows)
            and name != "t4_gate_attempt"
        ):
            raise registry.RegistryError(f"excluded hardware in table {name}")
