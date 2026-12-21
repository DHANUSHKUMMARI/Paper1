"""Notebook 29: the manuscript figures (PR E, 17 Dec 2026), drawn only from hash-checked inputs.

Each ``fig_*`` function takes loaded data (table rows rebuilt and checked against tag
``v1.0-results`` by ``reporting.figinputs``, or per-image files bound to it), draws one figure in
the shared style (``eviground.plot_style``) and returns ``(figure, caption rows)``. The
caption rows (``table = "figures"``) carry every number a caption may print, with its source file
and SHA-256, so notebook 25 can trace them (``runs/report/tables/figures.csv``).

Fixed before the run (Dhanush, 17 Dec 2026, change 5): the reliability bins, the IoU-by-area bin
edges and the five weak generators' rule are constants here; figures built on them are labelled
descriptive / exploratory.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import numpy as np

from eviground import plot_style as style
from reporting import registry, stats

GENERATORS = ("adm", "biggan", "glide", "midjourney", "sd14", "sd15", "vqdm", "wukong")
GEN_NAMES = {
    "adm": "ADM",
    "biggan": "BigGAN",
    "glide": "GLIDE",
    "midjourney": "Midjourney",
    "sd14": "SD v1.4",
    "sd15": "SD v1.5",
    "vqdm": "VQDM",
    "wukong": "Wukong",
}
TRAIN_GENERATOR = "sd14"
N_WEAK = 5  # the five lowest raw accuracies of the detection model (seed 42)
RELIABILITY_EDGES = tuple(np.round(np.linspace(0, 1, 11), 1))  # 10 bins (exploratory)
SHARE_EDGES = (0.0, 0.05, 0.10, 0.20, 0.40, 1.0)  # edited share of the image (exploratory)
DEGRADATIONS = ("jpeg", "blur", "resize", "noise")
DEG_TITLES = {
    "jpeg": "JPEG quality",
    "blur": "Gaussian blur σ",
    "resize": "resize factor",
    "noise": "Gaussian noise σ",
}
GAP = "--"  # tables.P5B_GAP: a block that raised (AIDE resize 0.5): no point, the line breaks
FOUR_DEC = {  # fig_detection_per_generator as built on 4 Dec 2026 (manuscript v2), printed values
    "raw": {
        "adm": 0.5592,
        "biggan": 0.7087,
        "glide": 0.6221,
        "midjourney": 0.7342,
        "sd14": 0.9988,
        "sd15": 0.9969,
        "vqdm": 0.6758,
        "wukong": 0.9812,
    },
    "harmonized": {
        "adm": 0.5500,
        "biggan": 0.6825,
        "glide": 0.6438,
        "midjourney": 0.7317,
        "sd14": 0.9975,
        "sd15": 0.9966,
        "vqdm": 0.6521,
        "wukong": 0.9625,
    },
    "generated_called_generated": {
        "midjourney": 0.473,
        "biggan": 0.423,
        "vqdm": 0.354,
        "glide": 0.248,
        "adm": 0.122,
    },
}


class Stop(AssertionError):
    """A missing or PENDING input: the figure is not drawn."""


def half_up(x: float, digits: int) -> float:
    """``x`` at ``digits`` decimals, halves rounded up (0.4725 -> 0.473), as notebook 25 reads."""
    q = Decimal(1).scaleb(-digits)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def cap(fig: str, label: str, value: Any, source: str, sha: str) -> dict[str, Any]:
    """One caption number (``tables.FIELDS`` order) for ``figures.csv``."""
    return {
        "table": "figures",
        "row": fig,
        "metric": label,
        "value": value,
        "split": "-",
        "version": "-",
        "hardware": "-",
        "source": source,
        "key": label,
        "sha256": sha,
    }


class Rows:
    """Lookup of table rows by (row, metric); a missing or PENDING value STOPs."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], name: str):
        self.name = name
        self.by = {(r["row"], r["metric"]): r for r in rows}

    def row(self, row: str, metric: str) -> Mapping[str, Any]:
        r = self.by.get((row, metric))
        if r is None or registry.is_pending(r["value"]):
            raise Stop(f"STOP: {self.name}: ({row!r}, {metric!r}) is missing or PENDING")
        return r

    def get(self, row: str, metric: str) -> Any:
        return self.row(row, metric)["value"]

    def has(self, row: str, metric: str) -> bool:
        r = self.by.get((row, metric))
        return r is not None and not registry.is_pending(r["value"])

    def cap(self, fig: str, label: str, row: str, metric: str) -> dict[str, Any]:
        r = self.row(row, metric)
        return cap(fig, label, r["value"], r["source"], r["sha256"])


BELOW = "upper center"  # legend placement under an axis


def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style.apply_style()
    return plt


# --------------------------------------------------------------------------------------
# 0. Detection by generator (regenerated in the shared style; numbers unchanged since 4 Dec)
# --------------------------------------------------------------------------------------


def per_generator_values(gate: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """From the tagged CP4 gate file (P1 development split): accuracy per generator, raw and
    harmonized, and the raw share of generated images called generated."""
    det = gate["p1"]["detection"]
    return {
        "raw": {g: det["raw"]["per_generator"][g]["acc"] for g in GENERATORS},
        "harmonized": {g: det["harmonized"]["per_generator"][g]["acc"] for g in GENERATORS},
        "generated_called_generated": {
            g: det["raw"]["per_generator"][g]["acc_generated"] for g in GENERATORS
        },
        "mean": {v: det[v]["mean_acc"] for v in ("raw", "harmonized")},
    }


def check_per_generator(values: Mapping[str, Mapping[str, float]]) -> list[str]:
    """Values the 4 Dec figure's printed numbers cannot come from (empty: numbers unchanged).

    The 4 Dec figure printed binary floats with Python's formatting, so an exact half such as
    0.70875 (567/800) printed as 0.7087 there and is 0.7088 by the half-up rule: a value
    matches when it lies within half a unit of the printed digit (21 Dec 2026)."""
    out = []
    for part, want in FOUR_DEC.items():
        digits = 3 if part == "generated_called_generated" else 4
        half = Decimal(5).scaleb(-digits - 1)
        for g, w in want.items():
            x = Decimal(repr(float(values[part][g])))
            if abs(x - Decimal(repr(w))) > half:
                out.append(f"{part} {g}: {half_up(values[part][g], digits)} != {w}")
    return out


def fig_per_generator(gate: Mapping[str, Any], source: str, sha: str) -> tuple[Any, list]:
    plt = _plt()
    v = per_generator_values(gate)
    raw, har = v["raw"], v["harmonized"]
    order = sorted(GENERATORS, key=lambda g: raw[g])  # weakest at the bottom
    weak = order[:N_WEAK]
    y = np.arange(len(order)) + 1  # y = 0 is the mean row
    fig, (a, b) = plt.subplots(
        1, 2, figsize=style.figsize("double", 74), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    pc = style.PALETTE
    for yi, g in zip(y, order, strict=True):
        a.plot([raw[g], har[g]], [yi, yi], color=pc["grey"], lw=1.0, zorder=1)
    a.scatter(
        [raw[g] for g in order], y, s=26, color=pc["blue"], marker="o", label="raw files", zorder=3
    )
    a.scatter(
        [har[g] for g in order],
        y,
        s=30,
        color=pc["vermillion"],
        marker="D",
        facecolors="white",
        linewidths=1.1,
        label="harmonized files",
        zorder=3,
    )
    mr, mh = v["mean"]["raw"], v["mean"]["harmonized"]
    a.plot([mr, mh], [0, 0], color=pc["grey"], lw=1.0, zorder=1)
    a.scatter([mr], [0], s=26, color=pc["blue"], marker="o", zorder=3)
    a.scatter(
        [mh],
        [0],
        s=30,
        color=pc["vermillion"],
        marker="D",
        facecolors="white",
        linewidths=1.1,
        zorder=3,
    )
    a.axvline(0.5, color="black", lw=0.7, ls=":")
    a.text(0.505, len(order) + 0.55, "chance", fontsize=7, va="bottom")
    a.set_yticks([0, *y])
    a.set_yticklabels(
        ["Mean"] + [GEN_NAMES[g] + (" †" if g == TRAIN_GENERATOR else "") for g in order]
    )
    a.get_yticklabels()[0].set_fontweight("bold")
    a.set_xlim(0.48, 1.02)
    a.set_ylim(-0.7, len(order) + 0.9)
    a.set_xlabel("Accuracy at threshold 0.5")
    a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), frameon=False)
    style.panel_label(a, "a", dx=-0.30)
    tpr = v["generated_called_generated"]
    names = sorted(weak, key=lambda g: -tpr[g])
    yy = np.arange(len(names))
    b.barh(yy, [tpr[g] for g in names], color=pc["orange"], height=0.55)
    b.axvline(0.5, color="black", lw=0.7, ls=":")
    for yi, g in zip(yy, names, strict=True):
        b.text(tpr[g] + 0.015, yi, f"{half_up(tpr[g], 3):.3f}", va="center", fontsize=7.5)
    b.set_yticks(yy)
    b.set_yticklabels([GEN_NAMES[g] for g in names])
    b.invert_yaxis()
    b.set_xlim(0, 0.7)
    b.set_xlabel("Share of generated images\ncalled generated")
    style.panel_label(b, "b", dx=-0.38)
    fig.tight_layout(w_pad=1.6)
    caps = [
        cap("detection_per_generator", f"acc_{ver}_{g}", v[ver][g], source, sha)
        for ver in ("raw", "harmonized")
        for g in GENERATORS
    ]
    caps += [
        cap("detection_per_generator", f"mean_acc_{ver}", v["mean"][ver], source, sha)
        for ver in ("raw", "harmonized")
    ]
    caps += [
        cap("detection_per_generator", f"generated_called_generated_{g}", tpr[g], source, sha)
        for g in weak
    ]
    return fig, caps


# --------------------------------------------------------------------------------------
# 1. Robustness (P5, descriptive)
# --------------------------------------------------------------------------------------


def _levels(deg: str, rows: Rows, prefix: str, metric: str) -> list[tuple[str, str]]:
    """``[(level label, row label)]`` for one degradation, clean first, in the table's order."""
    found = sorted(
        {r for (r, m) in rows.by if r.startswith(prefix + deg + "_") and m == metric},
        key=lambda r: float(r.rsplit("_", 1)[1]),
    )
    if deg == "jpeg":
        found = found[::-1]  # quality 95 -> 50: stronger to the right
    return [("clean", prefix + "clean")] + [(r.rsplit("_", 1)[1], r) for r in found]


def fig_robustness(p5: Sequence[Mapping[str, Any]], p5b: Sequence[Mapping[str, Any]]) -> tuple:
    plt = _plt()
    ours, base = Rows(p5, "p5_robustness"), Rows(p5b, "p5_baselines")
    det, uni = "detection model, GenImage part, ", "unified model, DiffSeg30k part, "
    fig, ax = plt.subplots(2, 4, figsize=style.figsize("double", 92), sharey="row")
    caps, fname = [], "robustness"
    for j, deg in enumerate(DEGRADATIONS):
        a = ax[0, j]
        lv = _levels(deg, ours, det, "acc")
        x = np.arange(len(lv))
        acc = [ours.get(r, "acc") for _, r in lv]
        lo = [ours.get(r, "acc_ci_lo") for _, r in lv]
        hi = [ours.get(r, "acc_ci_hi") for _, r in lv]
        a.errorbar(
            x,
            acc,
            yerr=[np.subtract(acc, lo), np.subtract(hi, acc)],
            marker="o",
            color=style.MODEL_COLOURS["detection"],
            capsize=2,
            label="detection",
        )
        for name in ("NPR", "AIDE"):
            ys = [base.get(f"{name} {r[len(det) :]}", "acc") for _, r in lv]
            ys = [np.nan if v == GAP else float(v) for v in ys]  # the gap: no point
            a.plot(x, ys, marker="s", ls="--", color=style.MODEL_COLOURS[name], label=name)
        a.set_xticks(x, [lab for lab, _ in lv])
        a.set_title(DEG_TITLES[deg])
        a.axhline(0.5, color="black", lw=0.6, ls=":")
        b = ax[1, j]
        lv2 = _levels(deg, ours, uni, "iou_edited")
        iou = [ours.get(r, "iou_edited") for _, r in lv2]
        ia = [ours.get(r, "image_acc_edited") for _, r in lv2]
        ia_lo = [ours.get(r, "image_acc_edited_ci_lo") for _, r in lv2]
        ia_hi = [ours.get(r, "image_acc_edited_ci_hi") for _, r in lv2]
        x2 = np.arange(len(lv2))
        b.plot(x2, iou, marker="o", color=style.MODEL_COLOURS["unified"], label="edited IoU")
        b.errorbar(
            x2,
            ia,
            yerr=[np.subtract(ia, ia_lo), np.subtract(ia_hi, ia)],
            marker="^",
            ls="--",
            color=style.PALETTE["sky"],
            capsize=2,
            label="edited images called edited",
        )
        b.set_xticks(x2, [lab for lab, _ in lv2])
        caps += [ours.cap(fname, f"det_acc_{deg}_{lab}", r, "acc") for lab, r in lv]
        caps += [ours.cap(fname, f"uni_iou_{deg}_{lab}", r, "iou_edited") for lab, r in lv2]
    ax[0, 0].set_ylabel("accuracy (GenImage part)")
    ax[1, 0].set_ylabel("unified model (DiffSeg30k part)")
    style.panel_label(ax[0, 0], "a", dx=-0.45)
    style.panel_label(ax[1, 0], "b", dx=-0.45)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=3.5)
    for row in (0, 1):
        h, lab = ax[row, 0].get_legend_handles_labels()
        y = ax[row, 0].get_position().y0 - 0.075
        fig.legend(
            h,
            lab,
            loc=BELOW,
            bbox_to_anchor=(0.5, y),
            ncol=len(lab),
            frameon=False,
            fontsize=6.5,
        )
    return fig, caps


# --------------------------------------------------------------------------------------
# 2. Ablations: one axis per metric
# --------------------------------------------------------------------------------------

AB2_METRICS = ("P1 mean_acc", "P2 iou", "P2 f1", "P3 iou", "P3 f1")
AB5_IDS = ("no_verifier", "template_fixed", "image_shown")
AB4_NAMES = {"gradcam": "Grad-CAM++", "decoder": "decoder"}
AB5_SETS = {"no_verifier": "P6", "template_fixed": "P6", "image_shown": "P6_mllm"}


def _p_text(p: float, n_boot: int = stats.N_BOOT) -> str:
    return f"Holm p < {1 / n_boot:g}" if p < 1 / n_boot else f"Holm p = {half_up(p, 4):g}"


def _diff_axis(a: Any, d: float, lo: float, hi: float, title: str, colour: str) -> None:
    a.errorbar([d], [0], xerr=[[d - lo], [hi - d]], fmt="o", color=colour, capsize=3)
    a.axvline(0, color="black", lw=0.6)
    a.set_yticks([])
    a.set_title(title, fontsize=7.5)
    a.grid(axis="y", visible=False)


def fig_ablation(
    ab2: Sequence[Mapping[str, Any]],
    ab5: Sequence[Mapping[str, Any]],
    ab4: Sequence[Mapping[str, Any]],
) -> tuple:
    plt = _plt()
    r2, r5, r4 = Rows(ab2, "ablation2"), Rows(ab5, "ablation5"), Rows(ab4, "ablation4")
    fig = plt.figure(figsize=style.figsize("double", 125))
    gs = fig.add_gridspec(3, 5, hspace=1.35, wspace=0.45)
    caps, fname = [], "ablation"
    for j, m in enumerate(AB2_METRICS):  # ablation 2: full - semantic-only, Holm family of 5
        a = fig.add_subplot(gs[0, j])
        d, lo, hi = (r2.get(m, k) for k in ("diff", "diff_ci_lo", "diff_ci_hi"))
        two_sd, verdict = r2.get(m, "two_sd"), r2.get(m, "verdict")
        a.axvspan(-two_sd, two_sd, color=style.PALETTE["grey"], alpha=0.2, lw=0)
        _diff_axis(a, d, lo, hi, m.replace("_", " "), style.MODEL_COLOURS["unified"])
        a.set_xlabel(f"{_p_text(r2.get(m, 'p_holm'))}\n{verdict}", fontsize=6.5)
        caps += [
            r2.cap(fname, f"ab2_{m}_{k}", m, k)
            for k in ("diff", "diff_ci_lo", "diff_ci_hi", "p_holm", "two_sd")
        ]
    fig.axes[0].set_ylabel("ablation 2\nfull − semantic-only", fontsize=7)
    for j, cid in enumerate(AB5_IDS):  # ablation 5: grounded final - variant, Holm family of 3
        a = fig.add_subplot(gs[1, j])
        row = f"{cid} on {AB5_SETS[cid]} (Holm family)"
        d, lo, hi = (r5.get(row, k) for k in ("diff_hr_gt", "ci_lo", "ci_hi"))
        _diff_axis(
            a,
            d,
            lo,
            hi,
            f"vs {cid.replace('_', ' ')}\n(n = {r5.get(row, 'n'):,} images)",
            style.PALETTE["green"],
        )
        a.set_xlabel(_p_text(r5.get(row, "p_holm")), fontsize=6.5)
        caps += [
            r5.cap(fname, f"ab5_{cid}_{k}", row, k)
            for k in ("n", "diff_hr_gt", "ci_lo", "ci_hi", "p_holm")
        ]
    fig.axes[5].set_ylabel("ablation 5: HR-GT\ngrounded − variant", fontsize=7)
    for j, other in enumerate(("gradcam", "decoder")):  # ablation 4: descriptive, no test
        a = fig.add_subplot(gs[2, j])
        row = f"token deletion: alpha-{other}"
        d, lo, hi = (r4.get(row, k) for k in ("diff", "diff_ci_lo", "diff_ci_hi"))
        _diff_axis(a, d, lo, hi, f"α − {AB4_NAMES[other]}", style.PALETTE["orange"])
        a.set_xlabel("descriptive (no test)", fontsize=6.5)
        caps += [
            r4.cap(fname, f"ab4_alpha_{other}_{k}", row, k)
            for k in ("diff", "diff_ci_lo", "diff_ci_hi")
        ]
    fig.axes[8].set_ylabel("ablation 4: deletion\nAUC (descriptive)", fontsize=7)
    for a, letter in zip((fig.axes[0], fig.axes[5], fig.axes[8]), "abc", strict=True):
        style.panel_label(a, letter, dx=-0.55, dy=1.25)
    return fig, caps


# --------------------------------------------------------------------------------------
# 3. Hallucination (HR-GT): bars on the Holm-test sets
# --------------------------------------------------------------------------------------

HALL_MAIN = (
    ("grounded_final", "P6"),
    ("no_verifier", "P6"),
    ("template_fixed", "P6"),
    ("grounded_final", "P6_mllm"),
    ("image_baseline", "P6_mllm"),
)
HALL_COMMON = ("grounded_final", "no_verifier", "template_fixed", "image_baseline")
VARIANT_NAMES = {
    "grounded_final": "grounded (final)",
    "no_verifier": "no verifier",
    "template_fixed": "fixed template",
    "image_baseline": "image shown",
}


def _level_bars(
    a: Any,
    r5: Rows,
    pairs: Sequence[tuple[str, str]],
    fname: str,
    tag: str,
    n_of: Mapping[str, int],
) -> list:
    caps = []
    for i, (v, s) in enumerate(pairs):
        row = f"{v} on {s} (level)"
        h, lo, hi = (r5.get(row, f"hr_gt{k}") for k in ("", "_ci_lo", "_ci_hi"))
        a.barh(i, h, color=style.PALETTE["blue" if v == "grounded_final" else "sky"], height=0.6)
        a.errorbar(h, i, xerr=[[h - lo], [hi - h]], color="black", capsize=2, lw=0.8)
        caps += [
            r5.cap(fname, f"{tag}_{v}_{s}_hr_gt{k}", row, f"hr_gt{k}")
            for k in ("", "_ci_lo", "_ci_hi")
        ]
    a.set_yticks(
        range(len(pairs)), [f"{VARIANT_NAMES[v]}, {s} (n = {n_of[s]:,})" for v, s in pairs]
    )
    a.invert_yaxis()
    a.set_xlabel("HR-GT (wrong / checkable claims)")
    return caps


def per_image_sets(per_image: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """The Holm-test image sets from the ablation 5 per-image CSV: P6 (every grounded image) and
    P6_mllm (the image-baseline images), flagged masks excluded."""
    ok = [r for r in per_image if str(r["flagged"]).lower() not in ("true", "1")]
    return {
        "P6": sorted({r["uid"] for r in ok if r["variant"] == "grounded_final"}),
        "P6_mllm": sorted({r["uid"] for r in ok if r["variant"] == "image_baseline"}),
    }


PART_NAMES = {
    "diffseg_heldout": "DiffSeg30k",
    "sidset_tampered": "SID-Set",
    "brgen": "BR-Gen",
    "real": "real",
    "generated": "generated",
}


def claim_split(
    per_image: Sequence[Mapping[str, Any]], variant: str, uids: Sequence[str]
) -> dict[str, dict[str, float | int]]:
    """Verdict and region claims of one variant on one image set: checkable, wrong, rate."""
    keep, out = set(uids), {}
    rows = [r for r in per_image if r["variant"] == variant and r["uid"] in keep]
    for kind, (chk, wr) in {
        "verdict": (None, "verdict_wrong"),
        "region": ("region_checkable", "region_wrong"),
    }.items():
        n = len(rows) if chk is None else sum(int(r[chk]) for r in rows)
        w = sum(int(r[wr]) for r in rows)
        out[kind] = {"checkable": n, "wrong": w, "rate": w / n if n else float("nan")}
    return out


def by_source(
    per_image: Sequence[Mapping[str, Any]],
    uids: Sequence[str],
    part_of: Mapping[str, str],
    variant: str = "grounded_final",
) -> dict[str, dict[str, Any]]:
    """HR-GT of ``variant`` per P6 part (from the hashed P6 tar's meta) with an image-level 95%
    bootstrap CI (descriptive)."""
    keep = set(uids)
    rows = [r for r in per_image if r["variant"] == variant and r["uid"] in keep]
    out = {}
    for src in sorted({PART_NAMES.get(part_of[r["uid"]], part_of[r["uid"]]) for r in rows}):
        sel = [r for r in rows if PART_NAMES.get(part_of[r["uid"]], part_of[r["uid"]]) == src]
        chk = np.array([int(r["checkable"]) for r in sel], dtype=float)
        wr = np.array([int(r["wrong"]) for r in sel], dtype=float)

        def stat(idx: np.ndarray, c: np.ndarray = chk, w: np.ndarray = wr) -> float | None:
            den = c[idx].sum()
            return None if den == 0 else float(w[idx].sum() / den)

        out[src] = {**stats.bootstrap_ci(stat, len(sel)), "images": len(sel)}
    return out


def _check_holm_n(r5: Rows, n_of: Mapping[str, int]) -> None:
    """STOP unless every bar's image count is its Holm test's n."""
    for v, s in HALL_MAIN:
        if v == "grounded_final":
            continue
        cid = {"image_baseline": "image_shown"}.get(v, v)
        want = r5.get(f"{cid} on {s} (Holm family)", "n")
        if int(want) != n_of[s]:
            raise Stop(f"STOP: {v} on {s}: per-image n {n_of[s]} != Holm n {want}")


def _split_panel(a: Any, per_image, sets, fname: str, src: tuple[str, str]) -> list:
    """(b) verdict vs region claims per variant, with their counts as caption rows."""
    caps, width = [], 0.38
    for i, (v, s) in enumerate(HALL_MAIN):
        sp = claim_split(per_image, v, sets[s])
        for kind, off in (("verdict", -width / 2), ("region", width / 2)):
            colour = style.PALETTE["vermillion" if kind == "verdict" else "orange"]
            a.barh(
                i + off,
                sp[kind]["rate"],
                height=width,
                color=colour,
                label=f"{kind} claims" if i == 0 else None,
            )
            caps += [
                cap(fname, f"split_{v}_{s}_{kind}_{x}", sp[kind][x], *src)
                for x in ("checkable", "wrong", "rate")
            ]
    a.set_yticks(range(len(HALL_MAIN)), [f"{VARIANT_NAMES[v]}, {s}" for v, s in HALL_MAIN])
    a.invert_yaxis()
    a.set_xlabel("wrong / checkable claims")
    a.legend(frameon=False, fontsize=6.5, loc=BELOW, bbox_to_anchor=(0.5, -0.22), ncol=2)
    a.set_title("(b) verdict vs region claims", fontsize=7.5)
    return caps


def _source_panel(a: Any, by_src: Mapping[str, Mapping[str, Any]], fname: str, src) -> list:
    """(c) HR-GT per P6 part with its bootstrap CI (descriptive)."""
    names = list(by_src)
    est = [by_src[n]["estimate"] for n in names]
    lo = [e - by_src[n]["lo"] for e, n in zip(est, names, strict=True)]
    hi = [by_src[n]["hi"] - e for e, n in zip(est, names, strict=True)]
    a.barh(range(len(names)), est, color=style.PALETTE["blue"], height=0.55)
    a.errorbar(est, range(len(names)), xerr=[lo, hi], fmt="none", color="black", capsize=2, lw=0.8)
    a.set_yticks(range(len(names)), [f"{n} (n = {by_src[n]['images']})" for n in names])
    a.set_xlabel("HR-GT, grounded final (P6)")
    a.set_title("(c) by source (descriptive)", fontsize=7.5)
    return [
        cap(fname, f"source_{n}_{k}", by_src[n][k], *src)
        for n in names
        for k in ("estimate", "lo", "hi", "images")
    ]


def fig_hallucination(
    ab5: Sequence[Mapping[str, Any]],
    per_image: Sequence[Mapping[str, Any]],
    csv_source: str,
    csv_sha: str,
    part_of: Mapping[str, str],
) -> tuple:
    plt = _plt()
    r5, fname, src = Rows(ab5, "ablation5"), "hallucination", (csv_source, csv_sha)
    sets = per_image_sets(per_image)
    n_of = {s: len(u) for s, u in sets.items()}
    _check_holm_n(r5, n_of)
    fig, axs = plt.subplots(2, 2, figsize=style.figsize("double", 110))
    ax = axs.flat
    caps = _level_bars(ax[0], r5, HALL_MAIN, fname, "main", n_of)
    ax[0].axhline(2.5, color=style.PALETTE["grey"], lw=0.6, ls=":")
    ax[0].set_title("(a) Holm-test sets", fontsize=7.5)
    caps += _level_bars(ax[1], r5, [(v, "P6_mllm") for v in HALL_COMMON], fname, "common", n_of)
    ax[1].set_title(f"sensitivity: common {n_of['P6_mllm']:,}-image subset", fontsize=7.5)
    caps += _split_panel(ax[2], per_image, sets, fname, src)
    caps += _source_panel(ax[3], by_source(per_image, sets["P6"], part_of), fname, src)
    caps += [cap(fname, f"n_{s}", n_of[s], *src) for s in n_of]
    fig.tight_layout()
    return fig, caps


# --------------------------------------------------------------------------------------
# 4. Confusion: detection 2 x 2 (P1); unified 3 x 3 (P1 + P2, and P3b saved)
# --------------------------------------------------------------------------------------

TRUTH = {
    "real": "real",
    "generated": "generated",
    "fake": "generated",
    "edited": "edited",
    "locally_edited": "edited",
    "full_synthetic": "generated",
    "tampered": "edited",
}


def confusion(pairs: Sequence[tuple[str, str]], classes: Sequence[str]) -> np.ndarray:
    """Counts [true, predicted]; a label outside ``classes`` STOPs."""
    idx = {c: i for i, c in enumerate(classes)}
    m = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in pairs:
        t = TRUTH.get(t, t)
        if t not in idx or p not in idx:
            raise Stop(f"STOP: label pair ({t!r}, {p!r}) outside {tuple(classes)}")
        m[idx[t], idx[p]] += 1
    return m


def per_class_f1(m: np.ndarray) -> list[float | None]:
    out = []
    for i in range(m.shape[0]):
        tp, fp, fn = m[i, i], m[:, i].sum() - m[i, i], m[i, :].sum() - m[i, i]
        out.append(None if 2 * tp + fp + fn == 0 else float(2 * tp / (2 * tp + fp + fn)))
    return out


def _matrix(a: Any, m: np.ndarray, classes: Sequence[str], title: str) -> None:
    rows = m.sum(axis=1, keepdims=True)
    norm = np.divide(m, rows, out=np.zeros_like(m, dtype=float), where=rows > 0)
    a.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if rows[i, 0]:
                a.text(
                    j,
                    i,
                    f"{norm[i, j]:.2f}\n({m[i, j]:,})",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if norm[i, j] > 0.6 else "black",
                )
    f1 = per_class_f1(m)
    a.set_xticks(range(len(classes)), classes)
    a.set_yticks(
        range(len(classes)),
        [f"{c}\nF1 {'—' if f is None else f'{f:.3f}'}" for c, f in zip(classes, f1, strict=True)],
    )
    a.set_xlabel("predicted")
    a.set_title(title, fontsize=7.5)
    a.grid(False)


def fig_confusion(
    det_pairs: Sequence[tuple[str, str]],
    uni_pairs: Sequence[tuple[str, str]],
    p3b: Sequence[Mapping[str, Any]],
    sources: Mapping[str, tuple[str, str]],
) -> tuple:
    plt = _plt()
    classes3 = ("real", "generated", "edited")
    md = confusion(det_pairs, ("real", "generated"))
    mu = confusion(uni_pairs, classes3)
    rb = Rows(p3b, "p3b_postfreeze")
    mb = np.array([[int(rb.get("confusion", f"{t}->{p}")) for p in classes3] for t in classes3])
    fig, ax = plt.subplots(
        1, 3, figsize=style.figsize("double", 62), gridspec_kw={"width_ratios": [2, 3, 3]}
    )
    _matrix(ax[0], md, ("real", "generated"), "detection model, P1")
    _matrix(ax[1], mu, classes3, "unified model, P1 + P2")
    _matrix(ax[2], mb, classes3, "unified model, SID-Set (P3b)")
    ax[0].set_ylabel("true")
    for a, letter in zip(ax, "abc", strict=True):
        style.panel_label(a, letter, dx=-0.35)
    fig.tight_layout()
    caps = []
    for name, m, cls in (
        ("det", md, ("real", "generated")),
        ("uni", mu, classes3),
        ("p3b", mb, classes3),
    ):
        src, sha = sources[name]
        caps += [
            cap("confusion", f"{name}_{t}->{p}", int(m[i, j]), src, sha)
            for i, t in enumerate(cls)
            for j, p in enumerate(cls)
        ]
        caps += [
            cap("confusion", f"{name}_f1_{c}", f, src, sha)
            for c, f in zip(cls, per_class_f1(m), strict=True)
            if f is not None
        ]
    return fig, caps


# --------------------------------------------------------------------------------------
# 5. Localization breakdown (P2, unified seed 42)
# --------------------------------------------------------------------------------------


def pooled_ci(rows: Sequence[Mapping[str, Any]], metric: str = "iou") -> dict[str, Any]:
    """Pooled edited IoU (or F1) with the image-level 95% bootstrap CI (``stats.pooled_pixel``)."""
    tp, fp, fn = ([int(r[k]) for r in rows] for k in ("tp", "fp", "fn"))
    return stats.bootstrap_ci(stats.pooled_pixel(tp, fp, fn, metric), len(rows))


def share_bin(share: float) -> str:
    for lo, hi in zip(SHARE_EDGES, SHARE_EDGES[1:], strict=False):
        if lo <= share < hi or (hi == SHARE_EDGES[-1] and share == hi):
            return f"{lo:g}–{hi:g}"
    raise Stop(f"STOP: share {share} outside {SHARE_EDGES}")


def fig_localization(
    p2: Sequence[Mapping[str, Any]],
    editors: Mapping[str, Sequence[str]] | None,
    probe_iou: float,
    probe_src: tuple[str, str],
    csv_src: tuple[str, str],
) -> tuple:
    plt = _plt()
    rows = [r for r in p2 if int(r["gt_pixels"]) > 0]
    fname, caps = "localization", []
    groups: dict[str, list] = {"all": rows}
    for b in sorted({r["base_type"] for r in rows}):
        groups[f"{b} base"] = [r for r in rows if r["base_type"] == b]
    if editors:
        for e in sorted({e for es in editors.values() for e in es}):
            groups[f"editor {e}"] = [r for r in rows if e in editors.get(r["uid"], ())]
    ci = {k: pooled_ci(v) for k, v in groups.items()}
    fig, ax = plt.subplots(
        1, 3, figsize=style.figsize("double", 66), gridspec_kw={"width_ratios": [4, 2, 3]}
    )
    names = list(groups)
    est = [ci[n]["estimate"] for n in names]
    ax[0].bar(range(len(names)), est, color=style.MODEL_COLOURS["unified"], width=0.6)
    ax[0].errorbar(
        range(len(names)),
        est,
        yerr=[
            [e - ci[n]["lo"] for e, n in zip(est, names, strict=True)],
            [ci[n]["hi"] - e for e, n in zip(est, names, strict=True)],
        ],
        fmt="none",
        color="black",
        capsize=2,
        lw=0.8,
    )
    ax[0].axhline(
        probe_iou,
        color=style.MODEL_COLOURS["probe"],
        ls="--",
        lw=0.9,
        label="CLIP patch probe (CP4, dev split)",
    )
    ax[0].set_xticks(
        range(len(names)),
        [f"{n}\nn = {len(groups[n])}" for n in names],
        fontsize=6,
        rotation=30,
        ha="right",
    )
    ax[0].set_ylabel("pooled edited IoU")
    ax[0].legend(frameon=False, fontsize=6.5)
    for n in names:
        caps += [cap(fname, f"iou_{n}_{k}", ci[n][k], *csv_src) for k in ("estimate", "lo", "hi")]
        caps.append(cap(fname, f"images_{n}", len(groups[n]), *csv_src))
    caps.append(cap(fname, "probe_iou_dev", probe_iou, *probe_src))
    bases = [n for n in names if n.endswith(" base")]
    for i, n in enumerate(bases):  # (b) over-marking and misses, pooled
        g = groups[n]
        fp_share = sum(int(r["fp"]) for r in g) / sum(int(r["pixels"]) for r in g)
        miss = sum(int(r["fn"]) for r in g) / sum(int(r["gt_pixels"]) for r in g)
        ax[1].bar(
            i - 0.2,
            fp_share,
            0.4,
            color=style.PALETTE["orange"],
            label="over-marked pixels" if i == 0 else None,
        )
        ax[1].bar(
            i + 0.2,
            miss,
            0.4,
            color=style.PALETTE["sky"],
            label="missed edited pixels" if i == 0 else None,
        )
        caps += [
            cap(fname, f"fp_share_{n}", fp_share, *csv_src),
            cap(fname, f"miss_share_{n}", miss, *csv_src),
        ]
    ax[1].set_xticks(range(len(bases)), bases, fontsize=6.5)
    ax[1].legend(frameon=False, fontsize=6)
    bins: dict[str, list] = {}
    for r in rows:
        bins.setdefault(share_bin(int(r["gt_pixels"]) / int(r["pixels"])), []).append(r)
    order = [b for b in (share_bin(e) for e in SHARE_EDGES[:-1]) if b in bins]
    bci = {b: pooled_ci(bins[b]) for b in order}
    e2 = [bci[b]["estimate"] for b in order]
    ax[2].errorbar(
        range(len(order)),
        e2,
        yerr=[
            [e - bci[b]["lo"] for e, b in zip(e2, order, strict=True)],
            [bci[b]["hi"] - e for e, b in zip(e2, order, strict=True)],
        ],
        marker="o",
        color=style.MODEL_COLOURS["unified"],
        capsize=2,
    )
    ax[2].set_xticks(range(len(order)), [f"{b}\nn = {len(bins[b])}" for b in order], fontsize=6)
    ax[2].set_xlabel("edited share of the image (exploratory bins)")
    for b in order:
        caps += [
            cap(fname, f"iou_share_{b}_{k}", bci[b][k], *csv_src) for k in ("estimate", "lo", "hi")
        ]
    for a, letter in zip(ax, "abc", strict=True):
        style.panel_label(a, letter, dx=-0.25)
    fig.tight_layout()
    return fig, caps


# --------------------------------------------------------------------------------------
# 6. Ranking vs threshold (P1, raw files)
# --------------------------------------------------------------------------------------


def roc(score: np.ndarray, fake: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ROC points (FPR, TPR) over every distinct score."""
    order = np.argsort(-score, kind="mergesort")
    s, f = score[order], fake[order]
    keep = np.r_[np.diff(s) != 0, True]
    tp, fp = np.cumsum(f)[keep], np.cumsum(~f)[keep]
    return np.r_[0, fp / max((~f).sum(), 1)], np.r_[0, tp / max(f.sum(), 1)]


def reliability(score: np.ndarray, fake: np.ndarray) -> list[tuple[float, float, int]]:
    """(mean predicted P(generated), observed share generated, n) per fixed bin."""
    edges = np.asarray(RELIABILITY_EDGES)
    idx = np.clip(np.digitize(score, edges[1:-1]), 0, len(edges) - 2)
    return [
        (float(score[idx == b].mean()), float(fake[idx == b].mean()), int((idx == b).sum()))
        for b in range(len(edges) - 1)
        if (idx == b).any()
    ]


def weak_generators(det_block: Mapping[str, Any]) -> list[str]:
    """The ``N_WEAK`` lowest raw accuracies of the detection model, seed 42 (tagged block)."""
    pg = det_block["table"]["detection"]["raw"]["per_generator"]
    return sorted(GENERATORS, key=lambda g: (pg[g]["acc"], g))[:N_WEAK]


def _roc_panel(a: Any, models, g: str, first: bool) -> None:
    """ROC curves of every model and seed on one generator (line style = seed)."""
    for model, seeds in models.items():
        for si, d in enumerate(seeds):
            sel = d["generator"] == g
            fpr, tpr = roc(d["score"][sel], d["fake"][sel])
            a.plot(
                fpr,
                tpr,
                ls=("-", "--", ":")[si % 3],
                lw=0.9,
                color=style.MODEL_COLOURS[model],
                label=model if si == 0 and first else None,
            )
    a.plot([0, 1], [0, 1], color="black", lw=0.4, ls=":")
    a.set_title(GEN_NAMES[g], fontsize=7)


def _reliability_panel(b: Any, models, weak: Sequence[str]) -> None:
    for model, seeds in models.items():
        d = seeds[0]
        sel = np.isin(d["generator"], weak)
        pts = reliability(d["score"][sel], d["fake"][sel])
        b.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            marker="o",
            color=style.MODEL_COLOURS[model],
            label=f"{model}, seed 42",
        )
    b.plot([0, 1], [0, 1], color="black", lw=0.5, ls=":")
    b.axvline(0.5, color=style.PALETTE["grey"], lw=0.6, ls="--")
    b.set_xlabel("predicted P(generated), 10 fixed bins")
    b.set_ylabel("observed share generated")
    title = "weak generators: " + ", ".join(GEN_NAMES[g] for g in weak) + "\n(exploratory)"
    b.set_title(title, fontsize=6.5)
    b.legend(frameon=False, fontsize=6.5)


def _threshold_panel(c: Any, d: Mapping[str, np.ndarray], probe, weak: Sequence[str]) -> None:
    thr = np.round(np.linspace(0.05, 0.95, 19), 2)
    for i, g in enumerate(GENERATORS):
        sel = d["generator"] == g
        acc = [float(((d["score"][sel] >= t) == d["fake"][sel]).mean()) for t in thr]
        colour = style.SERIES[i % len(style.SERIES)]
        c.plot(thr, acc, color=colour, lw=0.9, ls="-" if g in weak else "--", label=GEN_NAMES[g])
        c.scatter([0.5], [probe[g]["acc"]], marker="x", color=colour, s=14, zorder=4)
    c.axvline(0.5, color=style.PALETTE["grey"], lw=0.6, ls="--")
    c.set_xlabel("threshold on P(generated)")
    c.set_ylabel("accuracy (detection, seed 42)")
    c.legend(
        frameon=False,
        fontsize=5.5,
        ncol=4,
        title="× = CLIP probe at 0.5 (frozen accuracy)",
        title_fontsize=6,
        loc=BELOW,
        bbox_to_anchor=(0.5, -0.14),
    )


def fig_ranking(
    models: Mapping[str, Sequence[Mapping[str, np.ndarray]]],
    det_block: Mapping[str, Any],
    block_src: tuple[str, str],
) -> tuple:
    """``models``: {"detection": [one dict per seed], "unified": [...]}, each dict the arrays of
    ``phase_c_stats.p1_rows`` (generator, fake, score) on raw files."""
    plt = _plt()
    probe = det_block["table"]["detection_probe"]["raw"]["per_generator"]
    weak = weak_generators(det_block)
    fig = plt.figure(figsize=style.figsize("double", 150))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1.1, 1.1], hspace=0.65, wspace=0.35)
    fname = "ranking"
    for k, g in enumerate(GENERATORS):  # (a) ROC per generator, 3 seeds per model
        a = fig.add_subplot(gs[k // 4, k % 4])
        _roc_panel(a, models, g, k == 0)
        a.text(
            0.97,
            0.05,
            f"probe AP {half_up(probe[g]['ap'], 3):.3f}",
            ha="right",
            fontsize=6,
            transform=a.transAxes,
            color=style.MODEL_COLOURS["probe"],
        )
        if k % 4:
            a.set_yticklabels([])
        if k < 4:
            a.set_xticklabels([])
    fig.axes[0].legend(frameon=False, fontsize=6, loc="center right")
    style.panel_label(fig.axes[0], "a", dx=-0.4)
    b = fig.add_subplot(gs[2:, :2])  # (b) reliability, the five weak generators pooled
    _reliability_panel(b, models, weak)
    style.panel_label(b, "b", dx=-0.15, dy=1.1)
    c = fig.add_subplot(gs[2:, 2:])  # (c) accuracy vs threshold, detection seed 42
    _threshold_panel(c, models["detection"][0], probe, weak)
    style.panel_label(c, "c", dx=-0.15, dy=1.1)
    caps = [cap(fname, f"probe_ap_{g}", probe[g]["ap"], *block_src) for g in GENERATORS]
    caps += [cap(fname, f"probe_acc_{g}", probe[g]["acc"], *block_src) for g in GENERATORS]
    caps += [cap(fname, f"weak_{i}", g, *block_src) for i, g in enumerate(weak)]
    return fig, caps


# --------------------------------------------------------------------------------------
# 7. Faithfulness (CP5): deletion AUC per part, randomization SSIM per step, the recomputed grid
# --------------------------------------------------------------------------------------

PARTS = ("all", "diffseg_heldout", "brgen", "sidset_tampered")


MAP_COLOURS = {
    "decoder": style.MODEL_COLOURS["unified"],
    "gradcam": style.PALETTE["orange"],
    "random": style.MODEL_COLOURS["probe"],
}


def _auc_panel(a: Any, rf: Rows, fname: str) -> list:
    caps, width = [], 0.27
    for k, m in enumerate(("decoder", "gradcam", "random")):
        vals = [rf.get(f"P6 {p} {m}", "token_deletion_auc") for p in PARTS]
        a.bar(np.arange(len(PARTS)) + (k - 1) * width, vals, width, color=MAP_COLOURS[m], label=m)
        caps += [rf.cap(fname, f"auc_{p}_{m}", f"P6 {p} {m}", "token_deletion_auc") for p in PARTS]
    verdicts = [rf.get(f"P6 {p} decoder", "token_deletion_verdict") for p in PARTS]
    labels = [f"{p}\n{v}" for p, v in zip(PARTS, verdicts, strict=True)]
    a.set_xticks(range(len(PARTS)), labels, fontsize=6)
    a.set_ylabel("token-deletion AUC\n(lower = more faithful)")
    a.legend(frameon=False, fontsize=6.5, ncol=3, loc=BELOW, bbox_to_anchor=(0.5, 1.14))
    return caps


def _ssim_panel(b: Any, randomization: Mapping[str, Any], fname: str, src) -> list:
    caps = []
    for split, ls in zip(sorted(randomization), ("-", "--", ":"), strict=False):
        for m in ("decoder", "gradcam"):
            steps = randomization[split][m]
            b.plot(
                [s["step"] for s in steps],
                [s["ssim_mean"] for s in steps],
                marker="o",
                ls=ls,
                color=MAP_COLOURS[m],
                label=f"{m}, {split}",
            )
            caps += [
                cap(fname, f"ssim_{split}_{m}_{s['step']}", s["ssim_mean"], *src) for s in steps
            ]
    b.axhline(0.5, color="black", lw=0.6, ls=":")
    b.set_ylabel("mean SSIM to the trained map")
    b.set_xlabel("cumulative randomization step")
    b.legend(frameon=False, fontsize=6)
    return caps


def _grid_panel(fig: Any, cell: Any, maps: Sequence[Sequence[np.ndarray]], names, hw: str) -> None:
    """Decoder maps: one row per image, one column per cumulative step."""
    n_tiles = len(maps[0])
    sub = cell.subgridspec(n_tiles, len(names), wspace=0.05)
    for i in range(n_tiles):
        for j, name in enumerate(names):
            c = fig.add_subplot(sub[i, j])
            c.imshow(maps[j][i], cmap="magma", vmin=0, vmax=1)
            c.set_xticks([])
            c.set_yticks([])
            c.grid(False)
            c.set_title(name if i == 0 else "", fontsize=6.5)
    fig.text(
        0.5,
        0.02,
        f"(c) decoder map under cascading randomization; recomputed for "
        f"illustration on {hw}; descriptive; CP5's record unchanged",
        ha="center",
        fontsize=6.5,
    )


def fig_faithfulness(
    faith: Sequence[Mapping[str, Any]],
    cp5_token: Mapping[str, Any],
    token_src: tuple[str, str],
    grid: Mapping[str, Sequence[np.ndarray]] | None,
    step_names: Sequence[str],
    hardware: str,
) -> tuple:
    plt = _plt()
    rf, fname = Rows(faith, "faithfulness"), "faithfulness"
    fig = plt.figure(figsize=style.figsize("double", 130 if grid else 62))
    gs = fig.add_gridspec(2 if grid else 1, 2, height_ratios=[1, 1.2] if grid else [1], hspace=0.5)
    a = fig.add_subplot(gs[0, 0])
    caps = _auc_panel(a, rf, fname)
    style.panel_label(a, "a", dx=-0.22, dy=1.12)
    b = fig.add_subplot(gs[0, 1])
    caps += _ssim_panel(b, cp5_token["randomization"], fname, token_src)
    style.panel_label(b, "b", dx=-0.2, dy=1.12)
    if grid:
        _grid_panel(fig, gs[1, :], grid["decoder"], step_names, hardware)
    return fig, caps


# --------------------------------------------------------------------------------------
# 8. Localization examples (recomputed masks; image figure, never committed)
# --------------------------------------------------------------------------------------


NO_PRED_NOTE = (
    "predicted masks not shown: the recomputed TP / FP / FN did not equal the saved counts on the "
    "CPU or the L4 (pre-declared fallback); IoU from the saved counts"
)


def _pred_panels(row: Any, arr: Mapping[str, Any], diff_cmap: Any) -> None:
    """The prediction overlay and the TP / FP / FN map of one examples row."""
    from matplotlib.colors import ListedColormap

    img, gt, pred = arr["image"], arr["mask"], arr["pred"]
    diff = np.zeros(gt.shape, dtype=int)
    diff[pred & gt], diff[pred & ~gt], diff[~pred & gt] = 1, 2, 3  # TP, FP, FN
    row[2].imshow(img)
    row[2].imshow(
        np.ma.masked_where(~pred, pred),
        cmap=ListedColormap([style.PALETTE["vermillion"]]),
        alpha=0.5,
    )
    row[3].imshow(diff, cmap=diff_cmap, vmin=0, vmax=3, interpolation="nearest")


def _example_caps(
    i: int,
    c: Mapping[str, Any],
    per_image: Mapping[str, str],
    hw: str | None,
    csv_src: tuple[str, str],
) -> list[dict[str, Any]]:
    """Caption rows of examples row ``i``: attribution (a real-base image without one STOPs), the
    extra-draw note, IoU, uid and, when the prediction is drawn, its hardware."""
    caps = []
    if c["uid"] in per_image:
        caps.append(cap("localization_examples", f"attribution_{i}", per_image[c["uid"]], *csv_src))
    elif c.get("base_type") == "real":
        raise AssertionError(f"STOP: real-base image {c['uid']} has no attribution")
    if c.get("fallback"):
        note = f"extra AI-base draw: no real-base {c['tertile']} image cleared"
        caps.append(cap("localization_examples", f"fallback_{i}", note, *csv_src))
    caps += [
        cap("localization_examples", f"iou_{i}", c["iou"], *csv_src),
        cap("localization_examples", f"uid_{i}", c["uid"], *csv_src),
    ]
    if hw is not None:
        caps.append(cap("localization_examples", f"hardware_{i}", hw, *csv_src))
    return caps


def fig_examples(
    chosen: Sequence[Mapping[str, Any]],
    arrays: Mapping[str, Mapping[str, Any]],
    hardware: Mapping[str, str],
    attribution: str,
    csv_src: tuple[str, str],
    per_image: Mapping[str, str] | None = None,
    no_pred: bool = False,
) -> tuple:
    """Six rows (image, ground truth, prediction overlay, TP / FP / FN). ``no_pred`` is the
    pre-declared fallback (Dhanush, 18 Dec 2026) when a recomputed count still differs on the L4:
    image and ground truth only, the saved IoU in the label, and a caption row. The dataset
    attribution and each real-base photo's attribution (``per_image``: uid -> author, licence, URL)
    go into the caption (caption rows), not onto the figure. A row marked ``fallback`` is an extra
    AI-base draw (no real-base image of its tertile cleared); its label and a caption row say so."""
    per_image = per_image or {}
    plt = _plt()
    from matplotlib.colors import ListedColormap

    n = len(chosen)
    cols = 2 if no_pred else 4
    width = "single" if no_pred else "double"
    fig, ax = plt.subplots(n, cols, figsize=style.figsize(width, 31 * n), squeeze=False)
    diff_cmap = ListedColormap(
        ["#FFFFFF", style.PALETTE["blue"], style.PALETTE["orange"], style.PALETTE["vermillion"]]
    )
    caps = []
    for i, c in enumerate(chosen):
        arr = arrays[c["uid"]]
        ax[i, 0].imshow(arr["image"])
        ax[i, 1].imshow(arr["mask"], cmap="gray", vmin=0, vmax=1)
        if not no_pred:
            _pred_panels(ax[i], arr, diff_cmap)
        extra = " (extra)" if c.get("fallback") else ""
        ax[i, 0].set_ylabel(
            f"{c['base_type']} base{extra}, {c['tertile']}\nIoU {c['iou']:.3f}", fontsize=6.5
        )
        caps += _example_caps(i, c, per_image, None if no_pred else hardware[c["uid"]], csv_src)
    if no_pred:
        caps.append(cap("localization_examples", "no_prediction", NO_PRED_NOTE, *csv_src))
    titles = ("image", "ground truth", "prediction", "TP / FP / FN")[:cols]
    for j, t in enumerate(titles):
        ax[0, j].set_title(t, fontsize=7)
    for a in ax.flat:
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
    caps.append(cap("localization_examples", "attribution", attribution, *csv_src))
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    return fig, caps
