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

import re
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


def _sns() -> Any:
    """seaborn, after the shared style (every graph is drawn with it; 22 Dec 2026)."""
    _plt()
    import seaborn as sns

    return sns


def _line(
    a: Any,
    x,
    y,
    *,
    colour: str,
    marker: str | None,
    ls: str = "-",
    label: str | None = None,
    hollow: bool = False,
) -> None:
    """A seaborn line through the given points exactly (no aggregation, no sorting); a missing
    value (NaN, e.g. a not-computable condition) breaks the line instead of being bridged."""
    sns = _sns()
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    first = True
    for seg in np.split(np.arange(len(y)), np.flatnonzero(~ok)):
        seg = seg[ok[seg]]
        if not len(seg):
            continue
        sns.lineplot(
            x=x[seg],
            y=y[seg],
            ax=a,
            color=colour,
            marker=marker,
            linestyle=ls,
            label=label if first else None,
            estimator=None,
            sort=False,
            errorbar=None,
            legend=False,
            markerfacecolor="white" if hollow else colour,
            markeredgecolor=colour,
        )
        first = False


def _band(a: Any, x, lo, hi, colour: str) -> None:
    """A 95% CI band from frozen interval ends (never recomputed)."""
    a.fill_between(np.asarray(x, dtype=float), lo, hi, color=colour, alpha=0.18, lw=0)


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


SEEDS = (42, 123, 2026)  # the detection model's three seeds (P1 test CSVs, all hashed in the tag)
BASE_NAMES = {"ai": "AI", "real": "Real"}
TERTILES_ORDER = ("failure", "middle", "good")
THIRDS = {"failure": "Lowest third of IoU", "middle": "Middle third", "good": "Highest third"}
DAGGER = " †"  # the training generator (SD v1.4)
FS = 7.3  # the smallest text size used (lint: >= 7 pt at the printed width, with a margin)
LOWER_CENTER = "lower center"  # legend locations
UPPER_LEFT = "upper left"
BACKED = {"fc": "white", "ec": "none", "pad": 0.4}  # a label a reference line may pass behind


def gen_name(g: str) -> str:
    return GEN_NAMES[g] + (DAGGER if g == TRAIN_GENERATOR else "")


def per_generator_seeds(seed_rows: Mapping[int, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """The detection model on the P1 test split, three seeds (22 Dec 2026): per seed, version and
    generator the accuracy at 0.5, per version the mean over generators, and (raw files) the share
    of generated images called generated; then the mean and sample SD (ddof 1) over the seeds."""
    from reporting import phase_c_stats as pcs

    per: dict[str, dict[str, list[float]]] = {}

    def add(part: str, key: str, value: float) -> None:
        per.setdefault(part, {}).setdefault(key, []).append(float(value))

    for s in SEEDS:
        for v in ("raw", "harmonized"):
            d = pcs.p1_rows(seed_rows[s], "detection", v)
            accs = []
            for g in GENERATORS:
                sel = d["generator"] == g
                if not sel.any():
                    raise Stop(f"STOP: seed {s} {v}: no {g} images")
                accs.append(float(d["correct"][sel].mean()))
                add(v, g, accs[-1])
                if v == "raw":
                    add("generated_called_generated", g, d["correct"][sel & d["fake"]].mean())
            add("mean", v, float(np.mean(accs)))
    return {
        "seeds": per,
        "mean": {p: {k: float(np.mean(x)) for k, x in d.items()} for p, d in per.items()},
        "sd": {p: {k: float(np.std(x, ddof=1)) for k, x in d.items()} for p, d in per.items()},
    }


def fig_per_generator(
    seed_rows: Mapping[int, Sequence[Mapping[str, Any]]], source: str, sha: str
) -> tuple[Any, list]:
    """(a) accuracy per generator, raw and harmonized files, mean ± SD over the three detection
    seeds; (b) the share of generated images called generated for the five weakest generators."""
    plt = _plt()
    v = per_generator_seeds(seed_rows)
    mu, sd = v["mean"], v["sd"]
    raw, har = mu["raw"], mu["harmonized"]
    order = sorted(GENERATORS, key=lambda g: raw[g])  # weakest at the bottom
    weak = order[:N_WEAK]
    y = np.arange(len(order)) + 1  # y = 0 is the mean row
    fig, (a, b) = plt.subplots(
        1, 2, figsize=style.figsize("double", 74), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    pc = style.PALETTE
    ys = [0, *y]
    keys = [None, *order]
    for part, colour, marker, lab in (
        ("raw", pc["blue"], "o", "Raw files"),
        ("harmonized", pc["vermillion"], "D", "Harmonized files"),
    ):
        xs = [mu["mean"][part] if k is None else mu[part][k] for k in keys]
        es = [sd["mean"][part] if k is None else sd[part][k] for k in keys]
        a.errorbar(
            xs,
            ys,
            xerr=es,
            fmt=marker,
            color=colour,
            mfc="white" if part != "raw" else colour,
            capsize=2,
            lw=0.9,
            ms=4.5,
            label=lab,
            zorder=3,
        )
    for yi, k in zip(ys, keys, strict=True):
        r, h = (mu["mean"]["raw"], mu["mean"]["harmonized"]) if k is None else (raw[k], har[k])
        a.plot([r, h], [yi, yi], color=pc["grey"], lw=1.0, zorder=1)
    a.axvline(0.5, color="black", lw=0.7, ls=":")
    a.text(0.505, -0.62, "chance", fontsize=FS, va="bottom")
    a.set_yticks(ys)
    a.set_yticklabels(["Mean"] + [gen_name(g) for g in order])
    a.get_yticklabels()[0].set_fontweight("bold")
    a.set_xlim(0.48, 1.02)
    a.set_ylim(-0.7, len(order) + 0.7)
    a.set_xlabel("Accuracy at threshold 0.5 (mean ± SD over 3 seeds)")
    a.legend(loc=LOWER_CENTER, bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=FS)
    style.panel_label(a, "a", dx=-0.30)
    tpr, tsd = mu["generated_called_generated"], sd["generated_called_generated"]
    names = sorted(weak, key=lambda g: -tpr[g])
    yy = np.arange(len(names))
    _sns().barplot(
        saturation=1,
        x=[tpr[g] for g in names],
        y=[gen_name(g) for g in names],
        ax=b,
        orient="h",
        color=pc["orange"],
        width=0.55,
        errorbar=None,
    )
    b.errorbar(
        [tpr[g] for g in names],
        yy,
        xerr=[tsd[g] for g in names],
        fmt="none",
        color="black",
        capsize=2,
        lw=0.8,
    )
    b.axvline(0.5, color="black", lw=0.7, ls=":")
    for yi, g in zip(yy, names, strict=True):
        b.text(
            tpr[g] + tsd[g] + 0.015,
            yi,
            f"{half_up(tpr[g], 3):.3f}",
            va="center",
            fontsize=FS,
            bbox=BACKED,
            zorder=3,
        )
    b.set_ylabel("")
    b.set_xlim(0, max(0.8, max(tpr[g] + tsd[g] for g in names) + 0.2))
    b.set_xlabel("Share of generated images called\ngenerated at threshold 0.5")
    style.panel_label(b, "b", dx=-0.38)
    fig.tight_layout(w_pad=1.6)
    name = "detection_per_generator"
    caps = []
    for part in ("raw", "harmonized", "generated_called_generated", "mean"):
        for k in v["seeds"][part]:
            caps += [
                cap(name, f"{part}_{k}_mean", mu[part][k], source, sha),
                cap(name, f"{part}_{k}_sd", sd[part][k], source, sha),
            ]
            caps += [
                cap(name, f"{part}_{k}_s{s}", x, source, sha)
                for s, x in zip(SEEDS, v["seeds"][part][k], strict=True)
            ]
    caps.append(
        cap(
            name,
            "note_split",
            "P1 test split; detection model, seeds 42, 123 and 2026; "
            "mean ± SD over seeds; † training generator",
            source,
            sha,
        )
    )
    return fig, caps


# --------------------------------------------------------------------------------------
# 1. Robustness (P5, descriptive)
# --------------------------------------------------------------------------------------

DEG_LABELS = {
    "jpeg": "JPEG quality",
    "blur": "Gaussian blur σ (pixels)",
    "resize": "Resize factor",
    "noise": "Gaussian noise σ (0–255 scale)",
}
CLEAN_AT = {"resize": 1.0}  # clean sits at its own level on this axis, first on the others


def _levels(deg: str, rows: Rows, prefix: str, metric: str) -> list[tuple[str, str, str]]:
    """``[(caption key, tick label, row label)]`` of one degradation in axis order: JPEG quality
    95 -> 50 after clean; blur and noise clean first; resize by factor with clean at 1.0."""
    found = sorted(
        {r for (r, m) in rows.by if r.startswith(prefix + deg + "_") and m == metric},
        key=lambda r: float(r.rsplit("_", 1)[1]),
    )
    if deg == "jpeg":
        found = found[::-1]  # quality 95 -> 50: stronger to the right
    out = [(r.rsplit("_", 1)[1], r.rsplit("_", 1)[1], r) for r in found]
    clean = ("clean", "clean", prefix + "clean")
    if deg in CLEAN_AT:
        at = CLEAN_AT[deg]
        clean = ("clean", f"{at:g}\n(clean)", prefix + "clean")
        i = sum(float(k) < at for k, _, _ in out)
        return out[:i] + [clean] + out[i:]
    return [clean, *out]


def fig_robustness(p5: Sequence[Mapping[str, Any]], p5b: Sequence[Mapping[str, Any]]) -> tuple:
    """(a) accuracy on the GenImage part: our detection model (95% CI band) and NPR / AIDE (point
    values); (b) the unified model on the DiffSeg30k part (the part it was scored on in P5)."""
    plt = _plt()
    ours, base = Rows(p5, "p5_robustness"), Rows(p5b, "p5_baselines")
    det, uni = "detection model, GenImage part, ", "unified model, DiffSeg30k part, "
    uni_gen = "unified model, GenImage part, "  # drawn in (a) only if P5 scored it (22 Dec review)
    has_uni_gen = any(r.startswith(uni_gen) and m == "acc" for (r, m) in ours.by)
    fig, ax = plt.subplots(2, 4, figsize=style.figsize("double", 104), sharey="row")
    caps, fname = [], "robustness"
    c_det, c_uni = style.MODEL_COLOURS["detection"], style.MODEL_COLOURS["unified"]
    for j, deg in enumerate(DEGRADATIONS):
        a = ax[0, j]
        lv = _levels(deg, ours, det, "acc")
        x = np.arange(len(lv))
        acc = [ours.get(r, "acc") for _, _, r in lv]
        _band(
            a,
            x,
            [ours.get(r, "acc_ci_lo") for _, _, r in lv],
            [ours.get(r, "acc_ci_hi") for _, _, r in lv],
            c_det,
        )
        _line(a, x, acc, colour=c_det, marker="o", label="EviGround (detection), 95% CI band")
        if has_uni_gen:
            caps += _uni_genimage(a, x, lv, ours, det, uni_gen, f"{fname}|{deg}")
        for name in ("NPR", "AIDE"):
            ys = [base.get(f"{name} {r[len(det) :]}", "acc") for _, _, r in lv]
            ys = [np.nan if v == GAP else float(v) for v in ys]  # the gap: no point, line breaks
            marker, ls, filled = style.MODEL_MARKS[name]  # own marker and dash: grayscale-safe
            _line(
                a,
                x,
                ys,
                colour=style.MODEL_COLOURS[name],
                marker=marker,
                ls=ls,
                hollow=not filled,
                label=f"{name} (point values)",
            )
            for xi, yv in zip(x, ys, strict=True):
                if np.isnan(yv):
                    a.text(
                        xi,
                        0.04,
                        "n/c",
                        transform=a.get_xaxis_transform(),
                        ha="center",
                        fontsize=FS,
                        color=style.MODEL_COLOURS[name],
                        bbox=BACKED,
                        zorder=3,
                    )
                    caps.append(cap(fname, f"gap_{name}_{deg}_{lv[xi][0]}", "n/c", "-", "-"))
        a.set_xticks(x, [lab for _, lab, _ in lv])
        a.set_xlim(-0.5, len(lv) - 0.5)
        a.set_xlabel(DEG_LABELS[deg])
        a.axhline(0.5, color="black", lw=0.6, ls=":")
        b = ax[1, j]
        lv2 = _levels(deg, ours, uni, "iou_edited")
        x2 = np.arange(len(lv2))
        _band(
            b,
            x2,
            [ours.get(r, "image_acc_edited_ci_lo") for _, _, r in lv2],
            [ours.get(r, "image_acc_edited_ci_hi") for _, _, r in lv2],
            c_uni,
        )
        _line(
            b,
            x2,
            [ours.get(r, "image_acc_edited") for _, _, r in lv2],
            colour=c_uni,
            marker="^",
            ls="--",
            hollow=True,
            label="EviGround (unified): edited-image recall, 95% CI band",
        )
        _line(
            b,
            x2,
            [ours.get(r, "iou_edited") for _, _, r in lv2],
            colour=c_uni,
            marker="o",
            label="EviGround (unified): edited IoU (point values)",
        )
        b.set_xticks(x2, [lab for _, lab, _ in lv2])
        b.set_xlim(-0.5, len(lv2) - 0.5)
        b.set_xlabel(DEG_LABELS[deg])
        caps += [ours.cap(fname, f"det_acc_{deg}_{k}", r, "acc") for k, _, r in lv]
        caps += [ours.cap(fname, f"uni_iou_{deg}_{k}", r, "iou_edited") for k, _, r in lv2]
        caps += [ours.cap(fname, f"uni_recall_{deg}_{k}", r, "image_acc_edited") for k, _, r in lv2]
    ax[0, 0].set_ylabel("Accuracy (GenImage part)")
    ax[1, 0].set_ylabel("Score (DiffSeg30k part)")
    style.panel_label(ax[0, 0], "a", dx=-0.45)
    style.panel_label(ax[1, 0], "b", dx=-0.45)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=4.6)
    renderer = fig.canvas.get_renderer()
    for row in (0, 1):
        h, lab = ax[row, 0].get_legend_handles_labels()
        y = min(a.get_tightbbox(renderer).y0 for a in ax[row]) / fig.bbox.height - 0.005
        fig.legend(
            h, lab, loc=BELOW, bbox_to_anchor=(0.5, y), ncol=len(lab), frameon=False, fontsize=FS
        )
    caps += [
        *(
            []
            if has_uni_gen
            else [
                cap(
                    fname,
                    "note_unified",
                    "the unified model was scored in P5 on the DiffSeg30k part only (its P5 block "
                    "holds no GenImage part; pre-registered P5 design), so it appears in (b), "
                    "not in (a)",
                    *_p5_src(ours, uni),
                )
            ]
        ),
        cap(
            fname,
            "note_ci",
            "NPR and AIDE: point values only (the tagged P5 baselines file "
            "holds per-condition accuracy and AP); edited IoU: pooled point values",
            "-",
            "-",
        ),
        *_gap_notes(base, fname),
    ]
    return fig, caps


def _uni_genimage(a: Any, x, lv, ours: Rows, det: str, uni_gen: str, key: str) -> list:
    """The unified model's GenImage accuracy in (a), drawn like the detection model (CI band);
    ``key`` is ``"<figure>|<degradation>"`` for the caption labels."""
    fname, deg = key.split("|")
    ug = [uni_gen + r[len(det) :] for _, _, r in lv]
    c_uni = style.MODEL_COLOURS["unified"]
    _band(
        a, x, [ours.get(r, "acc_ci_lo") for r in ug], [ours.get(r, "acc_ci_hi") for r in ug], c_uni
    )
    _line(
        a, x, [ours.get(r, "acc") for r in ug], colour=c_uni, marker="D",
        label="EviGround (unified), 95% CI band",
    )  # fmt: skip
    return [
        ours.cap(fname, f"uni_acc_{deg}_{k}", r, "acc") for (k, _, _), r in zip(lv, ug, strict=True)
    ]


def _p5_src(rows: Rows, prefix: str) -> tuple[str, str]:
    """Source and SHA-256 of a P5 row with this prefix (the block the note is about)."""
    r = next(v for (row, _m), v in rows.by.items() if row.startswith(prefix))
    return r["source"], r["sha256"]


def _gap_notes(base: Rows, fname: str) -> list[dict[str, Any]]:
    """One caption row per baseline condition drawn as "n/c": the reason and the number of images
    the condition has no value for (the images of that baseline's clean condition)."""
    out = []
    for (row, m), r in sorted(base.by.items()):
        if m == "acc" and r["value"] == GAP:
            name, cond = row.split(" ", 1)
            n = int(base.get(f"{name} clean", "images"))
            out.append(
                cap(
                    fname,
                    f"note_gap_{name}_{cond}",
                    f"n/c: {name} {cond.replace('_', ' ')} not computable, so no value for any of "
                    f"its {n:,} images: {GAP_REASON.get(name, 'see Table P5 baselines')}",
                    r["source"],
                    r["sha256"],
                )
            )
    return out


GAP_REASON = {  # the logged cause (EXPERIMENT_LOG, 16 Dec 2026, notebook 28)
    "AIDE": "its 32 × 32 patch unfold failed on an image of 28 × 37 px after halving, which "
    "stopped that condition's run",
}


# --------------------------------------------------------------------------------------
# 2. Ablations: one axis per metric
# --------------------------------------------------------------------------------------

AB2_METRICS = ("P1 mean_acc", "P2 iou", "P2 f1", "P3 iou", "P3 f1")
AB2_TITLES = {
    "P1 mean_acc": "P1 mean accuracy",
    "P2 iou": "P2 IoU",
    "P2 f1": "P2 F1",
    "P3 iou": "P3 IoU",
    "P3 f1": "P3 F1",
}
AB5_IDS = ("no_verifier", "template_fixed", "image_shown")
AB5_TITLES = {
    "no_verifier": "no verifier",
    "template_fixed": "fixed template",
    "image_shown": "image shown",
}
AB4_NAMES = {"gradcam": "Grad-CAM++", "decoder": "decoder"}
AB5_SETS = {"no_verifier": "P6", "template_fixed": "P6", "image_shown": "P6_mllm"}
DIRECTIONS = (  # under each row: what a negative and a positive difference mean
    "← semantic-only better   |   full model better →",
    "← grounded report better   |   variant better →",
    "← α more faithful   |   other map more faithful →",
)


def _p_text(p: float, n_boot: int = stats.N_BOOT, m: int = 5) -> str:
    """Holm p; 0 (no draw crossed 0, ablation 2's share rule) is shown as its bound m * 2 / B."""
    if p == 0:
        return f"Holm p < {stats.share_p_holm_floor(m, n_boot):g}"
    return f"Holm p = {half_up(p, 4):g}"


def ab2_reading(d: float, lo: float, hi: float, p: float, two_sd: float, verdict: str) -> str:
    """The pre-registered three-part rule in words: real (CI excludes 0, Holm p < 0.05 and
    |diff| >= 2 SD of the seeds), significant but within seed variation, or no detectable
    difference (the table's verdict is unchanged; this is its reading on the figure)."""
    from reporting import ablation2

    if verdict == ablation2.REAL:
        return "real (|Δ| ≥ 2 SD)"
    if (lo > 0 or hi < 0) and p < 0.05 and abs(d) < two_sd:
        return "significant, within seed\nvariation (|Δ| < 2 SD)"
    return "no detectable difference"


def _diff_axis(a: Any, d: float, lo: float, hi: float, title: str, colour: str) -> None:
    from matplotlib.ticker import MaxNLocator

    a.errorbar([d], [0], xerr=[[d - lo], [hi - d]], fmt="o", color=colour, capsize=3)
    a.axvline(0, color="black", lw=0.6)
    a.set_yticks([])
    a.set_title(title, fontsize=7.5)
    a.grid(axis="y", visible=False)
    a.xaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
    span = max(abs(lo), abs(hi), 1e-9)
    a.set_xlim(-1.35 * span, 1.35 * span)


def fig_ablation(
    ab2: Sequence[Mapping[str, Any]],
    ab5: Sequence[Mapping[str, Any]],
    ab4: Sequence[Mapping[str, Any]],
) -> tuple:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt = _plt()
    r2, r5, r4 = Rows(ab2, "ablation2"), Rows(ab5, "ablation5"), Rows(ab4, "ablation4")
    fig = plt.figure(figsize=style.figsize("double", 150))
    gs = fig.add_gridspec(3, 30, hspace=2.0, wspace=6.0)
    caps, fname = [], "ablation"
    for j, m in enumerate(AB2_METRICS):  # ablation 2: full - semantic-only, Holm family of 5
        a = fig.add_subplot(gs[0, 6 * j : 6 * j + 6])
        d, lo, hi = (r2.get(m, k) for k in ("diff", "diff_ci_lo", "diff_ci_hi"))
        two_sd, p = r2.get(m, "two_sd"), r2.get(m, "p_holm")
        _diff_axis(a, d, lo, hi, AB2_TITLES[m], style.MODEL_COLOURS["unified"])
        a.axvspan(-two_sd, two_sd, color=style.PALETTE["grey"], alpha=0.2, lw=0)
        span = max(abs(lo), abs(hi), two_sd)
        a.set_xlim(-1.35 * span, 1.35 * span)
        reading = ab2_reading(d, lo, hi, p, two_sd, r2.get(m, "verdict"))
        a.set_xlabel(f"Δ; {_p_text(p)}\n{reading}", fontsize=FS)
        caps += [
            r2.cap(fname, f"ab2_{m}_{k}", m, k)
            for k in ("diff", "diff_ci_lo", "diff_ci_hi", "p_holm", "two_sd")
        ]
        caps.append(
            cap(
                fname,
                f"ab2_{m}_reading",
                reading.replace("\n", " "),
                *(r2.row(m, "diff")[k] for k in ("source", "sha256")),
            )
        )
    fig.axes[0].set_ylabel("Ablation 2\nfull − semantic-only", fontsize=FS)
    for j, cid in enumerate(AB5_IDS):  # ablation 5: grounded final - variant, Holm family of 3
        a = fig.add_subplot(gs[1, 10 * j : 10 * j + 8])
        row = f"{cid} on {AB5_SETS[cid]} (Holm family)"
        d, lo, hi = (r5.get(row, k) for k in ("diff_hr_gt", "ci_lo", "ci_hi"))
        title = f"vs {AB5_TITLES[cid]}\n(n = {r5.get(row, 'n'):,} images)"  # 2 lines: fits real n
        _diff_axis(a, d, lo, hi, title, style.PALETTE["green"])
        a.set_xlabel(f"Δ HR-GT; {_p_text(r5.get(row, 'p_holm'))}", fontsize=FS)
        caps += [
            r5.cap(fname, f"ab5_{cid}_{k}", row, k)
            for k in ("n", "diff_hr_gt", "ci_lo", "ci_hi", "p_holm")
        ]
    fig.axes[5].set_ylabel("Ablation 5: HR-GT\ngrounded − variant", fontsize=FS)
    for j, other in enumerate(("gradcam", "decoder")):  # ablation 4: descriptive, no test
        a = fig.add_subplot(gs[2, 15 * j : 15 * j + 12])
        row = f"token deletion: alpha-{other}"
        d, lo, hi = (r4.get(row, k) for k in ("diff", "diff_ci_lo", "diff_ci_hi"))
        _diff_axis(a, d, lo, hi, f"α − {AB4_NAMES[other]}", style.PALETTE["orange"])
        a.set_xlabel("Δ deletion AUC; descriptive (no test)", fontsize=FS)
        caps += [
            r4.cap(fname, f"ab4_alpha_{other}_{k}", row, k)
            for k in ("diff", "diff_ci_lo", "diff_ci_hi")
        ]
    fig.axes[8].set_ylabel("Ablation 4: deletion\nAUC (descriptive)", fontsize=FS)
    firsts = (fig.axes[0], fig.axes[5], fig.axes[8])
    for a, letter in zip(firsts, "abc", strict=True):
        style.panel_label(a, letter, dx=-0.55, dy=1.25)
    fig.canvas.draw()
    for a, text in zip(firsts, DIRECTIONS, strict=True):
        y = a.get_position().y0 - 0.085
        fig.text(0.5, y, text, ha="center", va="top", fontsize=FS, color=style.PALETTE["grey"])
    handles = [
        Line2D([], [], marker="o", color="black", lw=0.9, label="Δ with 95% CI (paired bootstrap)"),
        Patch(color=style.PALETTE["grey"], alpha=0.2, lw=0, label="±2 SD of the three seeds"),
    ]
    fig.legend(
        handles=handles,
        loc=LOWER_CENTER,
        bbox_to_anchor=(0.5, 0.955),
        ncol=2,
        frameon=False,
        fontsize=FS,
    )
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
    "grounded_final": "Grounded (final)",
    "no_verifier": "No verifier",
    "template_fixed": "Fixed template",
    "image_baseline": "Image shown",
}
SET_NAMES = {"P6": "P6", "P6_mllm": "P6 image subset"}


def _level_bars(
    a: Any,
    r5: Rows,
    pairs: Sequence[tuple[str, str]],
    fname: str,
    tag: str,
    n_of: Mapping[str, int],
) -> list:
    sns = _sns()
    caps, vals, lo, hi = [], [], [], []
    labels = [f"{VARIANT_NAMES[v]}, {SET_NAMES[s]}\n(n = {n_of[s]:,} images)" for v, s in pairs]
    for v, s in pairs:
        row = f"{v} on {s} (level)"
        h, l_, h_ = (r5.get(row, f"hr_gt{k}") for k in ("", "_ci_lo", "_ci_hi"))
        vals.append(h), lo.append(l_), hi.append(h_)
        caps += [
            r5.cap(fname, f"{tag}_{v}_{s}_hr_gt{k}", row, f"hr_gt{k}")
            for k in ("", "_ci_lo", "_ci_hi")
        ]
    kind = ["grounded" if v == "grounded_final" else "variant" for v, _ in pairs]
    sns.barplot(
        saturation=1,
        x=vals,
        y=labels,
        hue=kind,
        ax=a,
        orient="h",
        width=0.6,
        errorbar=None,
        legend=False,
        dodge=False,
        palette={"grounded": style.PALETTE["blue"], "variant": style.PALETTE["sky"]},
    )
    a.errorbar(
        vals,
        range(len(pairs)),
        xerr=[np.subtract(vals, lo), np.subtract(hi, vals)],
        fmt="none",
        color="black",
        capsize=2,
        lw=0.8,
    )
    a.set_ylabel("")
    a.set_xlabel("HR-GT (wrong / checkable claims), 95% CI")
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
    "diffseg_heldout": "DiffSeg30k held-out",
    "sidset_tampered": "SID-Set tampered",
    "brgen": "BR-Gen",
    "real": "Real",
    "generated": "Generated",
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
    bootstrap CI (descriptive), and the part's verdict-error rate (wrong verdicts / images)."""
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

        verdict = sum(int(r["verdict_wrong"]) for r in sel) / len(sel)
        on_wrong_verdict = sum(int(r["wrong"]) for r in sel if int(r["verdict_wrong"]))
        out[src] = {
            **stats.bootstrap_ci(stat, len(sel)),
            "images": len(sel),
            "verdict_wrong_rate": verdict,
            "wrong_claims": int(wr.sum()),
            "wrong_on_wrong_verdict": on_wrong_verdict,
        }
    return out


def verdict_note(by_src: Mapping[str, Mapping[str, Any]]) -> str:
    """The caption sentence on the real and generated sources, worded from the counts: their
    images have no edit mask, so HR-GT there is driven by verdict errors exactly when every wrong
    claim sits on an image whose verdict is wrong."""
    parts = [n for n in ("Real", "Generated") if n in by_src and by_src[n]["wrong_claims"]]
    counts = "; ".join(
        f"{n}: {by_src[n]['wrong_on_wrong_verdict']:,} of {by_src[n]['wrong_claims']:,}"
        for n in parts
    )
    if parts and all(
        by_src[n]["wrong_on_wrong_verdict"] == by_src[n]["wrong_claims"] for n in parts
    ):
        return (
            "On the real and generated sources every wrong claim is on an image whose verdict is "
            f"wrong ({counts} wrong claims), so HR-GT there is driven by verdict errors"
        )
    return f"Wrong claims on images with a wrong verdict, real and generated sources: {counts}"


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
    """(c) verdict vs region claims per variant, with the claim count beside each bar."""
    sns = _sns()
    caps, ys, rates, kinds, ns = [], [], [], [], []
    for v, s in HALL_MAIN:
        sp = claim_split(per_image, v, sets[s])
        for kind in ("verdict", "region"):
            ys.append(f"{VARIANT_NAMES[v]}, {SET_NAMES[s]}")
            rates.append(sp[kind]["rate"])
            kinds.append(f"{kind.capitalize()} claims")
            ns.append(sp[kind]["checkable"])
            caps += [
                cap(fname, f"split_{v}_{s}_{kind}_{x}", sp[kind][x], *src)
                for x in ("checkable", "wrong", "rate")
            ]
    pal = {"Verdict claims": style.PALETTE["vermillion"], "Region claims": style.PALETTE["orange"]}
    sns.barplot(
        saturation=1,
        x=rates,
        y=ys,
        hue=kinds,
        ax=a,
        orient="h",
        errorbar=None,
        palette=pal,
        width=0.76,
    )
    width = 0.76 / 2
    for i, (r, n) in enumerate(zip(rates, ns, strict=True)):
        y = i // 2 + (-width / 2 if i % 2 == 0 else width / 2)
        a.text((0 if np.isnan(r) else r) + 0.01, y, f"n = {n:,}", va="center", fontsize=FS)
    a.set_ylabel("")
    a.set_xlim(0, max(1.0, max(r for r in rates if not np.isnan(r))) * 1.3)
    a.set_xlabel("Wrong / checkable claims (n = checkable claims)")
    a.legend(
        frameon=False,
        fontsize=FS,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=2,
        title=None,
    )
    a.set_title("Verdict vs region claims (descriptive)", fontsize=7.5)
    return caps


def _source_panel(a: Any, by_src: Mapping[str, Mapping[str, Any]], fname: str, src) -> list:
    """(d) HR-GT per P6 part with its bootstrap CI (descriptive)."""
    sns = _sns()
    names = list(by_src)
    est = [by_src[n]["estimate"] for n in names]
    lo = [e - by_src[n]["lo"] for e, n in zip(est, names, strict=True)]
    hi = [by_src[n]["hi"] - e for e, n in zip(est, names, strict=True)]
    sns.barplot(
        saturation=1,
        x=est,
        y=[f"{n}\n(n = {by_src[n]['images']:,})" for n in names],
        ax=a,
        orient="h",
        color=style.PALETTE["blue"],
        width=0.55,
        errorbar=None,
    )
    a.errorbar(est, range(len(names)), xerr=[lo, hi], fmt="none", color="black", capsize=2, lw=0.8)
    a.set_ylabel("")
    a.set_xlabel("HR-GT, grounded final on P6, 95% CI")
    a.set_title("By source (descriptive)", fontsize=7.5)
    return [
        cap(fname, f"source_{n}_{k}", by_src[n][k], *src)
        for n in names
        for k in (
            "estimate", "lo", "hi", "images", "verdict_wrong_rate", "wrong_claims",
            "wrong_on_wrong_verdict",
        )
    ]  # fmt: skip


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
    fig, axs = plt.subplots(2, 2, figsize=style.figsize("double", 130))
    ax = axs.flat
    caps = _level_bars(ax[0], r5, HALL_MAIN, fname, "main", n_of)
    ax[0].axhline(2.5, color=style.PALETTE["grey"], lw=0.6, ls=":")
    ax[0].set_title("Holm-test sets", fontsize=7.5)
    caps += _level_bars(ax[1], r5, [(v, "P6_mllm") for v in HALL_COMMON], fname, "common", n_of)
    ax[1].set_title(f"Sensitivity: common {n_of['P6_mllm']:,}-image subset", fontsize=7.5)
    caps += _split_panel(ax[2], per_image, sets, fname, src)
    by_src = by_source(per_image, sets["P6"], part_of)
    caps += _source_panel(ax[3], by_src, fname, src)
    caps += [cap(fname, f"n_{s}", n_of[s], *src) for s in n_of]
    caps.append(cap(fname, "note_source", verdict_note(by_src), *src))
    for a, letter in zip(ax, "abcd", strict=True):
        style.panel_label(a, letter, dx=-0.62, dy=1.04)
    fig.tight_layout(h_pad=2.0, w_pad=2.0)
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


def _matrix(a: Any, m: np.ndarray, classes: Sequence[str], title: str) -> Any:
    """A seaborn heatmap of the row-normalised shares (one 0-1 scale), with the counts."""
    sns = _sns()
    rows = m.sum(axis=1, keepdims=True)
    norm = np.divide(m, rows, out=np.zeros_like(m, dtype=float), where=rows > 0)
    annot = np.array(
        [
            [f"{norm[i, j]:.2f}\n({m[i, j]:,})" if rows[i, 0] else "" for j in range(m.shape[1])]
            for i in range(m.shape[0])
        ]
    )
    f1 = per_class_f1(m)
    names = [c.capitalize() for c in classes]
    ylabels = [
        f"{c}\nF1 {'—' if f is None else f'{f:.3f}'}" for c, f in zip(names, f1, strict=True)
    ]
    sns.heatmap(
        norm,
        ax=a,
        cmap=style.cmap("row_share"),
        vmin=0,
        vmax=1,
        annot=annot,
        fmt="",
        cbar=False,
        square=True,
        linewidths=0.6,
        linecolor="white",
        xticklabels=names,
        yticklabels=ylabels,
        annot_kws={"fontsize": FS},
    )
    mesh = a.collections[0]
    for text, rgba in zip(a.texts, mesh.cmap(mesh.norm(norm.ravel())), strict=True):
        text.set_color(style.text_on(rgba))  # white on dark cells
    a.tick_params(axis="y", rotation=0)
    a.set_xlabel("Predicted")
    a.set_ylabel("True")
    a.set_title(title, fontsize=7.5)
    return a.collections[0]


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
        1, 3, figsize=style.figsize("double", 68), gridspec_kw={"width_ratios": [2, 3, 3]}
    )
    _matrix(ax[0], md, ("real", "generated"), "Detection model, P1")
    _matrix(ax[1], mu, classes3, "Unified model, P1 + P2")
    im = _matrix(ax[2], mb, classes3, "Unified model, SID-Set (P3b)")
    for a, letter in zip(ax, "abc", strict=True):
        style.panel_label(a, letter, dx=-0.42)
    fig.tight_layout(w_pad=1.2)
    cb = fig.colorbar(im, ax=list(ax), fraction=0.025, pad=0.02)
    cb.set_label("Row share (one scale)", fontsize=FS)
    cb.ax.tick_params(labelsize=FS)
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
    caps.append(
        cap(
            "confusion",
            "note_colour",
            "colour: row-normalised share on one 0-1 scale "
            "shared by the three panels; counts in brackets",
            "-",
            "-",
        )
    )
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


def share_pct(b: str) -> str:
    """A share bin as compact percent for a tick label: '0.05–0.1' -> '5–10%'."""
    lo, hi = (float(x) for x in b.split("–"))
    return f"{100 * lo:g}–{100 * hi:g}%"


OVER_MARKED = "Over-marked:\nFP / all pixels"  # rescore.fp_share_of_pixels; one definition
MISSED = "Missed:\nFN / edited pixels"  # rescore.fn_share_of_edited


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
    groups: dict[str, list] = {"All": rows}
    for b in sorted({r["base_type"] for r in rows}):
        groups[f"{BASE_NAMES.get(b, b)} base"] = [r for r in rows if r["base_type"] == b]
    if editors:
        for e in sorted({e for es in editors.values() for e in es}):
            groups[f"Editor {e}"] = [r for r in rows if e in editors.get(r["uid"], ())]
    ci = {k: pooled_ci(v) for k, v in groups.items()}
    fig = plt.figure(figsize=style.figsize("double", 125))  # (c) full width: real bin counts
    gs = fig.add_gridspec(2, 5)
    ax = [fig.add_subplot(gs[0, :3]), fig.add_subplot(gs[0, 3:]), fig.add_subplot(gs[1, :])]
    names = list(groups)
    est = [ci[n]["estimate"] for n in names]
    sns = _sns()
    sns.barplot(
        saturation=1,
        x=[f"{n.replace(' ', chr(10))}\nn = {len(groups[n]):,}" for n in names],  # a word a line
        y=est,
        ax=ax[0],
        color=style.MODEL_COLOURS["unified"],
        width=0.6,
        errorbar=None,
        label="EviGround (unified), 95% CI",
    )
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
    ax[0].set_ylabel("Pooled edited IoU")
    ax[0].set_ylim(0, max(max(est), probe_iou, max(ci[n]["hi"] for n in names)) * 1.45)
    ax[0].legend(frameon=False, fontsize=FS, loc=UPPER_LEFT)
    for n in names:
        key = n.lower().replace(" ", "_")
        caps += [cap(fname, f"iou_{key}_{k}", ci[n][k], *csv_src) for k in ("estimate", "lo", "hi")]
        caps.append(cap(fname, f"images_{key}", len(groups[n]), *csv_src))
    caps.append(cap(fname, "probe_iou_dev", probe_iou, *probe_src))
    bases = [n for n in names if n.endswith(" base")]
    xs, ys, hue = [], [], []
    for n in bases:  # (b) over-marking and misses, pooled
        g = groups[n]
        fp_share = sum(int(r["fp"]) for r in g) / sum(int(r["pixels"]) for r in g)
        miss = sum(int(r["fn"]) for r in g) / sum(int(r["gt_pixels"]) for r in g)
        xs += [n, n]
        ys += [fp_share, miss]
        hue += [OVER_MARKED, MISSED]
        key = n.lower().replace(" ", "_")
        caps += [
            cap(fname, f"fp_share_{key}", fp_share, *csv_src),
            cap(fname, f"miss_share_{key}", miss, *csv_src),
        ]
    sns.barplot(
        saturation=1,
        x=xs,
        y=ys,
        hue=hue,
        ax=ax[1],
        errorbar=None,
        width=0.8,
        palette={OVER_MARKED: style.PALETTE["orange"], MISSED: style.PALETTE["sky"]},
    )
    ax[1].set_ylabel("Share (pooled over images)")
    top = ax[1].get_ylim()[1]
    ax[1].set_ylim(0, top * 1.7)
    ax[1].legend(frameon=False, fontsize=FS, loc=UPPER_LEFT, title=None)
    bins: dict[str, list] = {}
    for r in rows:
        bins.setdefault(share_bin(int(r["gt_pixels"]) / int(r["pixels"])), []).append(r)
    order = [b for b in (share_bin(e) for e in SHARE_EDGES[:-1]) if b in bins]
    bci = {b: pooled_ci(bins[b]) for b in order}
    e2 = [bci[b]["estimate"] for b in order]
    xo = np.arange(len(order))
    _band(
        ax[2],
        xo,
        [bci[b]["lo"] for b in order],
        [bci[b]["hi"] for b in order],
        style.MODEL_COLOURS["unified"],
    )
    _line(ax[2], xo, e2, colour=style.MODEL_COLOURS["unified"], marker="o")
    ax[2].set_xticks(range(len(order)), [f"{share_pct(b)}\nn = {len(bins[b]):,}" for b in order])
    ax[2].set_xlim(-0.5, len(order) - 0.5)
    ax[2].set_xlabel("Edited share of the image, %\n(exploratory bins)")
    ax[2].set_ylabel("Pooled edited IoU, 95% CI band")
    for b in order:
        caps += [
            cap(fname, f"iou_share_{b}_{k}", bci[b][k], *csv_src) for k in ("estimate", "lo", "hi")
        ]
    for a, letter in zip(ax, "abc", strict=True):
        style.panel_label(a, letter, dx=-0.3)
    caps.append(
        cap(
            fname,
            "note_split",
            "bars: P2 test set; dashed line: the CLIP patch probe "
            "on the CP4 development split (another split)",
            "-",
            "-",
        )
    )
    fig.tight_layout(w_pad=1.5)
    return fig, caps


# --------------------------------------------------------------------------------------
# 6. Ranking vs threshold (P1, raw files)
# --------------------------------------------------------------------------------------

GEN_STYLE = {  # (c): 8 distinct colour / line-style pairs (Okabe-Ito colours)
    "adm": ("blue", "-"),
    "biggan": ("vermillion", "--"),
    "glide": ("green", "-"),
    "midjourney": ("orange", "--"),
    "sd14": ("sky", "-"),
    "sd15": ("pink", "--"),
    "vqdm": ("black", "-"),
    "wukong": ("grey", "-."),
}
SEED_STYLES = ("-", "--", ":")
MODEL_NAMES = {"detection": "Detection model", "unified": "Unified model"}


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


def model_ap(models: Mapping[str, Sequence[Mapping[str, np.ndarray]]]) -> dict[str, dict]:
    """AP per model and generator (``cp4.average_precision``, the rule of the tagged blocks),
    the mean over the model's seeds."""
    from eviground.eval import cp4

    out: dict[str, dict] = {}
    for model, seeds in models.items():
        for g in GENERATORS:
            aps = []
            for d in seeds:
                sel = d["generator"] == g
                aps.append(cp4.average_precision(d["fake"][sel], d["score"][sel]))
            out.setdefault(model, {})[g] = float(np.mean(aps))
    return out


def _roc_panel(a: Any, models, g: str) -> None:
    """ROC curves of every model and seed on one generator (line style = seed)."""
    for model, seeds in models.items():
        for si, d in enumerate(seeds):
            sel = d["generator"] == g
            fpr, tpr = roc(d["score"][sel], d["fake"][sel])
            _line(
                a, fpr, tpr, colour=style.MODEL_COLOURS[model], marker=None, ls=SEED_STYLES[si % 3]
            )
    a.plot([0, 1], [0, 1], color="black", lw=0.4, ls=":")
    a.set_title(gen_name(g), fontsize=7.5)


def _reliability_panel(b: Any, models, weak: Sequence[str]) -> None:
    for model, seeds in models.items():
        d = seeds[0]
        sel = np.isin(d["generator"], weak)
        pts = reliability(d["score"][sel], d["fake"][sel])
        _line(
            b,
            [p[0] for p in pts],
            [p[1] for p in pts],
            colour=style.MODEL_COLOURS[model],
            marker="o",
            label=f"{MODEL_NAMES[model]}, seed 42",
        )
    b.plot([0, 1], [0, 1], color="black", lw=0.5, ls=":")
    b.axvline(0.5, color=style.PALETTE["grey"], lw=0.6, ls="--")
    b.set_xlabel("Predicted P(generated), 10 fixed bins")
    b.set_ylabel("Observed share generated")
    weak_names = ", ".join(GEN_NAMES[g] for g in weak)
    b.set_title(f"Reliability, the five weakest generators:\n{weak_names}", fontsize=7.5)
    # "best": where it covers the least data (22 Dec run: upper left covered the detection curve);
    # the figure lint STOPs if it still covers a series
    leg = b.legend(fontsize=FS, loc="best", framealpha=1, borderpad=0.3)
    leg.get_frame().set(facecolor="white", edgecolor="none")  # the 0.5 line passes behind it


def _threshold_panel(c: Any, d: Mapping[str, np.ndarray], probe) -> None:
    thr = np.round(np.linspace(0.05, 0.95, 19), 2)
    for g in GENERATORS:
        sel = d["generator"] == g
        acc = [float(((d["score"][sel] >= t) == d["fake"][sel]).mean()) for t in thr]
        colour, ls = style.PALETTE[GEN_STYLE[g][0]], GEN_STYLE[g][1]
        _line(c, thr, acc, colour=colour, marker=None, ls=ls, label=gen_name(g))
        _sns().scatterplot(
            x=[0.5],
            y=[probe[g]["acc"]],
            ax=c,
            marker="X",
            color=colour,
            s=22,
            zorder=4,
            legend=False,
        )
    c.axvline(0.5, color=style.PALETTE["grey"], lw=0.6, ls="--")
    c.set_xlabel("Threshold on P(generated)")
    c.set_ylabel("Accuracy (detection model, seed 42)")
    c.set_title("Accuracy against threshold\n(× = CLIP probe at 0.5)", fontsize=7.5)
    c.legend(frameon=False, fontsize=FS, ncol=4, loc=BELOW, bbox_to_anchor=(0.5, -0.17))


def fig_ranking(
    models: Mapping[str, Sequence[Mapping[str, np.ndarray]]],
    det_block: Mapping[str, Any],
    block_src: tuple[str, str],
    csv_src: tuple[str, str] = ("-", "-"),
) -> tuple:
    """``models``: {"detection": [one dict per seed], "unified": [...]}, each dict the arrays of
    ``phase_c_stats.p1_rows`` (generator, fake, score) on raw files."""
    from matplotlib.lines import Line2D

    plt = _plt()
    probe = det_block["table"]["detection_probe"]["raw"]["per_generator"]
    weak = weak_generators(det_block)
    ours = model_ap(models)
    fig = plt.figure(figsize=style.figsize("double", 172))
    gs = fig.add_gridspec(5, 4, height_ratios=[1, 1, 0.25, 1.25, 1.25], hspace=0.6, wspace=0.42)
    fname = "ranking"
    for k, g in enumerate(GENERATORS):  # (a) ROC per generator, every seed per model
        a = fig.add_subplot(gs[k // 4, k % 4])
        _roc_panel(a, models, g)
        lines = [f"AP det. {ours['detection'][g]:.3f}"]
        if "unified" in ours:
            lines.append(f"AP uni. {ours['unified'][g]:.3f}")
        lines.append(f"AP probe {half_up(probe[g]['ap'], 3):.3f}")
        a.text(
            0.97,
            0.04,
            "\n".join(lines),
            ha="right",
            va="bottom",
            fontsize=FS,
            transform=a.transAxes,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.0},
        )
        a.set_xticks([0, 0.5, 1])
        a.set_yticks([0, 0.5, 1])
        if k % 4:
            a.set_yticklabels([])
        else:
            a.set_ylabel("TPR")
        if k < 4:
            a.set_xticklabels([])
        else:
            a.set_xlabel("FPR")
    handles = [
        Line2D(
            [],
            [],
            color=style.MODEL_COLOURS[m],
            lw=1.2,
            label=f"{MODEL_NAMES[m]} ({len(models[m])} seed{'s' if len(models[m]) > 1 else ''})",
        )
        for m in models
    ]
    handles += [
        Line2D([], [], color="black", ls=ls, lw=0.9, label=f"seed {s}")
        for s, ls in zip(SEEDS, SEED_STYLES, strict=True)
    ]
    fig.legend(
        handles=handles,
        loc=LOWER_CENTER,
        bbox_to_anchor=(0.5, 0.92),
        ncol=5,
        frameon=False,
        fontsize=FS,
    )
    style.panel_label(fig.axes[0], "a", dx=-0.42, dy=1.12)
    b = fig.add_subplot(gs[3:, :2])  # (b) reliability, the five weak generators pooled
    _reliability_panel(b, models, weak)
    style.panel_label(b, "b", dx=-0.17, dy=1.1)
    c = fig.add_subplot(gs[3:, 2:])  # (c) accuracy vs threshold, detection seed 42
    _threshold_panel(c, models["detection"][0], probe)
    style.panel_label(c, "c", dx=-0.17, dy=1.1)
    caps = [cap(fname, f"probe_ap_{g}", probe[g]["ap"], *block_src) for g in GENERATORS]
    caps += [cap(fname, f"probe_acc_{g}", probe[g]["acc"], *block_src) for g in GENERATORS]
    caps += [cap(fname, f"ap_{m}_{g}", ours[m][g], *csv_src) for m in ours for g in GENERATORS]
    caps += [cap(fname, f"weak_{i}", g, *block_src) for i, g in enumerate(weak)]
    caps.append(
        cap(
            fname,
            "note",
            "† training generator; reliability bins exploratory; unified "
            "model seed 42 only (its other seeds' CSVs have no SHA-256 in the tag)",
            "-",
            "-",
        )
    )
    return fig, caps


# --------------------------------------------------------------------------------------
# 7. Faithfulness (CP5): deletion AUC per part, randomization SSIM per step, the recomputed grid
# --------------------------------------------------------------------------------------

PARTS = ("all", "diffseg_heldout", "brgen", "sidset_tampered")
PART_TICKS = {"all": "All P6", **{k: PART_NAMES[k] for k in PARTS[1:]}}
MAP_NAMES = {"decoder": "Mask decoder", "gradcam": "Grad-CAM++", "random": "Random order"}
STEP_NAMES = {
    "trained": "Trained",
    "heads": "Heads",
    "fusion": "Fusion",
    "trace": "Trace",
    "semantic_lora": "Semantic\nLoRA",
}
UNINFORMATIVE_NOTE = (
    "UNINFORMATIVE: on that part the oracle deletion order (by the ground-truth mask) did not "
    "beat random order (it needs a lower mean AUC with Wilcoxon p < 0.01), so the test cannot "
    "judge a map there"
)


MAP_COLOURS = {
    "decoder": style.MODEL_COLOURS["unified"],
    "gradcam": style.PALETTE["orange"],
    "random": style.MODEL_COLOURS["probe"],
}


def split_name(s: str) -> str:
    return s.upper() if s.lower() in {f"p{i}" for i in range(1, 7)} else s.capitalize()


def _auc_panel(a: Any, rf: Rows, fname: str) -> list:
    caps, xs, ys, hue = [], [], [], []
    for m in ("decoder", "gradcam", "random"):
        vals = [rf.get(f"P6 {p} {m}", "token_deletion_auc") for p in PARTS]
        xs += list(PARTS)
        ys += vals
        hue += [MAP_NAMES[m]] * len(PARTS)
        caps += [rf.cap(fname, f"auc_{p}_{m}", f"P6 {p} {m}", "token_deletion_auc") for p in PARTS]
    _sns().barplot(
        saturation=1,
        x=xs,
        y=ys,
        hue=hue,
        ax=a,
        errorbar=None,
        width=0.8,
        palette={MAP_NAMES[m]: MAP_COLOURS[m] for m in MAP_COLOURS},
    )
    verdicts = [rf.get(f"P6 {p} decoder", "token_deletion_verdict") for p in PARTS]
    labels = [
        f"{PART_TICKS[p]}\n{v}".replace(" held-out", "\nheld-out").replace(
            " tampered", "\ntampered"
        )
        for p, v in zip(PARTS, verdicts, strict=True)
    ]
    a.set_xticks(range(len(PARTS)), labels)
    a.set_ylabel("Token-deletion AUC\n(lower = more faithful)")
    a.set_xlabel("P6 part (decoder verdict below the name)")
    a.legend(frameon=False, fontsize=FS, ncol=3, loc=BELOW, bbox_to_anchor=(0.5, 1.17))
    return caps


def _ssim_panel(b: Any, randomization: Mapping[str, Any], fname: str, src) -> list:
    caps = []
    for split, ls in zip(sorted(randomization), ("-", "--", ":"), strict=False):
        for m in ("decoder", "gradcam"):
            steps = randomization[split][m]
            names = ["trained"] + [s["step"] for s in steps]
            _line(
                b,
                range(len(names)),
                [1.0] + [s["ssim_mean"] for s in steps],
                colour=MAP_COLOURS[m],
                marker="o",
                ls=ls,
                label=f"{MAP_NAMES[m]}, {split_name(split)}",
            )
            caps += [
                cap(fname, f"ssim_{split}_{m}_{s['step']}", s["ssim_mean"], *src) for s in steps
            ]
    b.set_xticks(range(len(names)), [STEP_NAMES.get(n, n) for n in names])
    b.axhline(0.5, color="black", lw=0.6, ls=":")
    b.set_ylabel("Mean SSIM to the trained map")
    b.set_xlabel("Cumulative randomization (top layer first)")
    b.legend(frameon=False, fontsize=FS)
    return caps


def _bare(a: Any, spines: bool = True) -> None:
    """An image panel: no ticks, no grid (and no frame unless ``spines``)."""
    a.set_xticks([])
    a.set_yticks([])
    a.grid(False)
    if not spines:
        for sp in a.spines.values():
            sp.set_visible(False)


def grid_row_name(uid: str) -> str:
    """The row label of a randomization-grid image, from its P6 uid."""
    parts = uid.split("/")
    if parts[0] == "BR-Gen":
        region = next((p for p in parts if p in ("Background", "Stuff")), "")
        return f"BR-Gen ({region.lower()} regenerated)" if region else "BR-Gen"
    if parts[0] == "sidset":
        return "SID-Set tampered" if "tampered" in parts else "SID-Set"
    return PART_NAMES.get(parts[0], parts[0])


def grid_image_id(uid: str) -> str:
    """The image's dataset and id for the caption: a BR-Gen image by its source photo's id."""
    parts, stem = uid.split("/"), uid.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    if parts[0] == "BR-Gen":
        source = parts[-2]
        photo = stem.split("_")[0]
        if source == "COCO" and photo.isdigit():
            return f"BR-Gen, COCO 2017 id {int(photo)}"
        return f"BR-Gen, {source} {photo}"
    if parts[0] == "sidset":
        return f"SID-Set {stem}"
    return f"{grid_row_name(uid)} {stem}"


GRID_SCALE_NOTE = (  # Dhanush, 22 Dec 2026, verbatim
    "each map is scaled to its own maximum; a near-uniform map therefore appears uniformly "
    "bright, which shows that the randomized map has lost its structure."
)


def _grid_head(c: Any, mask: np.ndarray | None, name: str | None) -> None:
    """A grid row's first cell: the ground-truth tile in a full frame (an all-white tile stays
    visible), and the row's name to its left."""
    if mask is not None:
        c.imshow(mask, cmap="gray", vmin=0, vmax=1)
        for sp in c.spines.values():
            sp.set(visible=True, linewidth=0.6, color="black")
    if name:
        c.text(
            -0.08, 0.5, name.replace(" ", "\n"), transform=c.transAxes, ha="right", va="center",
            fontsize=FS,
        )  # fmt: skip


def _grid_panel(
    fig: Any,
    cell: Any,
    maps: Sequence[Sequence[np.ndarray]],
    names,
    masks: Sequence[np.ndarray] | None,
    row_names: Sequence[str] | None = None,
) -> list[Any]:
    """One row per image: the ground-truth tile (when given), then the decoder map after each
    cumulative step. The dataset image itself is not drawn (22 Dec 2026: BR-Gen's licence is
    unknown; no dataset photo is printed without clearance in docs/FIGURE_LICENCES.md). The maps
    are CP5's (``cp5._batch_maps``): the sigmoid output divided
    by its own maximum (``cp5._norm_each``), so every map runs 0-1 and one fixed 0-1 scale is used;
    a weak, flat map after randomization therefore shows bright everywhere."""
    n_tiles = len(maps[0])
    extra = 1 if masks is not None else 0
    sub = cell.subgridspec(
        n_tiles,
        extra + len(names) + 1,
        wspace=0.06,
        hspace=0.12,
        width_ratios=[1] * (extra + len(names)) + [0.08],
    )
    titles = (["Ground truth\n(white = edited)"] if extra else []) + [
        STEP_NAMES.get(n, n) for n in names
    ]
    first = []
    for i in range(n_tiles):
        cells = [fig.add_subplot(sub[i, j]) for j in range(extra + len(names))]
        _grid_head(cells[0], masks[i] if extra else None, row_names[i] if row_names else None)
        for j, c in enumerate(cells[extra:]):
            im = c.imshow(maps[j][i], cmap=style.cmap("attribution"), vmin=0, vmax=1)
        for j, c in enumerate(cells):
            _bare(c)
            c.set_title(titles[j] if i == 0 else "", fontsize=FS)
        first.append(cells[0])
        cb = fig.colorbar(im, cax=fig.add_subplot(sub[i, -1]))
        cb.ax.tick_params(labelsize=FS)
        cb.set_label("Map ÷ its\nmaximum", fontsize=FS)
    return first


def fig_faithfulness(
    faith: Sequence[Mapping[str, Any]],
    cp5_token: Mapping[str, Any],
    token_src: tuple[str, str],
    grid: Mapping[str, Sequence[np.ndarray]] | None,
    step_names: Sequence[str],
    hardware: str,
    masks: Sequence[np.ndarray] | None = None,
    uids: Sequence[str] | None = None,
) -> tuple:
    """(a) token-deletion AUC per part, (b) SSIM under cascading randomization, (c) the grid: per
    image (``uids``) its ground-truth tile (``masks``) and the decoder maps; no dataset image."""
    plt = _plt()
    rf, fname = Rows(faith, "faithfulness"), "faithfulness"
    fig = plt.figure(figsize=style.figsize("double", 150 if grid else 70))
    gs = fig.add_gridspec(
        2 if grid else 1,
        2,
        height_ratios=[1, 1.05] if grid else [1],
        width_ratios=[1.5, 1],  # (a) needs room for the verdict under each part
        hspace=0.75,
    )
    a = fig.add_subplot(gs[0, 0])
    caps = _auc_panel(a, rf, fname)
    style.panel_label(a, "a", dx=-0.24, dy=1.16)
    b = fig.add_subplot(gs[0, 1])
    caps += _ssim_panel(b, cp5_token["randomization"], fname, token_src)
    style.panel_label(b, "b", dx=-0.22, dy=1.16)
    if grid:
        names = [grid_row_name(u) for u in uids] if uids else None
        first = _grid_panel(fig, gs[1, :], grid["decoder"], step_names, masks, names)
        style.panel_label(first[0], "c", dx=-0.45 if names else -0.25, dy=1.3)
        caps += [
            cap(
                fname,
                "grid_note",
                "(c) mask-decoder map as CP5 computes it (the sigmoid output divided by its own "
                "maximum), on the image tile with the largest edited share, under cascading "
                f"randomization; recomputed for illustration on {hardware}; descriptive; CP5's "
                "record unchanged; the dataset images themselves are not shown",
                *token_src,
            ),
            cap(fname, "grid_scale", GRID_SCALE_NOTE, *token_src),
            *(
                cap(
                    fname,
                    f"grid_row_{i + 1}",
                    f"{grid_row_name(u)}: {grid_image_id(u)}",
                    *token_src,
                )
                for i, u in enumerate(uids or ())
            ),  # fmt: skip
        ]
    caps += [
        cap(fname, "note_uninformative", UNINFORMATIVE_NOTE, *token_src),
        cap(
            fname,
            "note_descriptive",
            "(a) point values per part (descriptive; the CP5 "
            "test is the Wilcoxon test behind each verdict)",
            *token_src,
        ),
    ]
    return fig, caps


# --------------------------------------------------------------------------------------
# 8. Localization examples (recomputed masks; image figure, never committed)
# --------------------------------------------------------------------------------------


UNSCORED_NOTE = (
    "not rescored: chosen under the 1-90% edited-share rule after the L4 run; image and ground "
    "truth from the hash-checked P2 tar; IoU from the saved counts"
)


def _pred_panels(row: Any, arr: Mapping[str, Any], diff_cmap: Any) -> None:
    """The prediction overlay and the TP / FP / FN map of one examples row."""
    from matplotlib.colors import ListedColormap

    img, gt, pred = arr["image"], arr["mask"], arr["pred"]
    diff = np.zeros(gt.shape, dtype=int)
    diff[pred & gt], diff[pred & ~gt], diff[~pred & gt] = 1, 2, 3  # TP, FP, FN
    row[2].imshow(img).set_gid(style.PIXEL_TAG + "diffseg30k")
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
    if "edited_share" in c:
        caps.append(cap("localization_examples", f"edited_share_{i}", c["edited_share"], *csv_src))
    if hw is not None:
        caps.append(cap("localization_examples", f"hardware_{i}", hw, *csv_src))
    return caps


def _unscored_caps(i: int, hw: str | None, csv_src: tuple[str, str]) -> list[dict[str, Any]]:
    """The row note of an image loaded image-only (not rescored), else nothing."""
    from reporting.figrecompute import IMAGE_ONLY

    if hw != IMAGE_ONLY:
        return []
    return [cap("localization_examples", f"not_rescored_{i}", UNSCORED_NOTE, *csv_src)]


def _example_labels(row: Sequence[Any], c: Mapping[str, Any], titles, first_group: bool) -> None:
    """The IoU-third name left of the first column group; column titles on the top row."""
    if first_group:
        row[0].set_ylabel(THIRDS.get(c["tertile"], c["tertile"]), fontsize=FS)
    base = BASE_NAMES.get(c["base_type"], c["base_type"])
    for j, t in enumerate(titles):
        row[j].set_title(f"{base} base\n{t}" if j == 0 else t, fontsize=FS)


def _example_row(
    row: Sequence[Any], c: Mapping[str, Any], arr: Mapping[str, Any], diff_cmap
) -> None:
    """Image, ground truth and the prediction panels; IoU below."""
    row[0].imshow(arr["image"]).set_gid(style.PIXEL_TAG + "diffseg30k")  # P2: DiffSeg30k test split
    row[1].imshow(arr["mask"], cmap="gray", vmin=0, vmax=1)
    _pred_panels(row, arr, diff_cmap)
    extra = " (extra AI-base draw)" if c.get("fallback") else ""
    row[0].set_xlabel(f"IoU {c['iou']:.3f}{extra}", fontsize=FS)


def fig_examples(
    chosen: Sequence[Mapping[str, Any]],
    arrays: Mapping[str, Mapping[str, Any]],
    hardware: Mapping[str, str],
    attribution: str,
    csv_src: tuple[str, str],
    per_image: Mapping[str, str] | None = None,
) -> tuple:
    """Six rows (image, ground truth, prediction overlay, TP / FP / FN). Under the pre-declared
    fallback (a recomputed count still differs on the L4) this figure is not drawn at all
    (Dhanush, 22 Dec 2026: image and ground truth alone are not published). The dataset
    attribution and each real-base photo's attribution (``per_image``: uid -> author, licence, URL)
    go into the caption (caption rows), not onto the figure. A row marked ``fallback`` is an extra
    AI-base draw (no real-base image of its tertile cleared); its label and a caption row say so.
    Layout: one row per IoU third, one column group per base type (the rows of ``chosen`` in
    order, three per group); every image sits letterboxed in a square panel, so a landscape image
    keeps the grid aligned."""
    per_image = per_image or {}
    plt = _plt()
    from matplotlib.colors import ListedColormap

    n = len(chosen)
    n_rows = min(len(TERTILES_ORDER), n)
    groups = -(-n // n_rows)
    cols, side = 4, 22  # side: mm per panel at 174 mm
    fig, ax = plt.subplots(
        n_rows, groups * cols, squeeze=False, figsize=style.figsize("double", side * n_rows + 14)
    )
    diff_cmap = ListedColormap(
        ["#FFFFFF", style.PALETTE["blue"], style.PALETTE["orange"], style.PALETTE["vermillion"]]
    )
    titles = ("Image", "Ground truth\n(white = edited)", "Prediction", "TP / FP / FN")[:cols]
    caps = []
    for i, c in enumerate(chosen):
        r, g = i % n_rows, i // n_rows
        row = ax[r, g * cols : (g + 1) * cols]
        _example_row(row, c, arrays[c["uid"]], diff_cmap)
        _example_labels(row, c, titles if r == 0 else (), g == 0)
        caps += _example_caps(i, c, per_image, hardware[c["uid"]], csv_src)
        caps += _unscored_caps(i, hardware.get(c["uid"]), csv_src)
    for a in ax.flat:
        a.set_box_aspect(1)
        _bare(a, spines=False)
    caps.append(cap("localization_examples", "attribution", attribution, *csv_src))
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    return fig, caps


# --------------------------------------------------------------------------------------
# 9. Evidence-record example and claim flow (post-hoc inputs, verified by reproduction;
#    Dhanush, 22 Dec 2026; reporting/claimflow.py)
# --------------------------------------------------------------------------------------

MONO_FS = 7.3  # monospace text of the record example (lint: >= 7 pt at print width)
MONO_EM = 0.6021  # advance of a DejaVu Sans Mono glyph, in em
LEAD = 1.3  # line pitch, in font sizes
# layout of the record example at 174 mm, in mm: panel (a) is 48 mm wide; (b) starts at 60 mm
REC_LEFT, REC_A_W, REC_B_X = 6.0, 48.0, 60.0
JSON_WRAP = int((174 - REC_B_X - 2) / 25.4 * 72 / (MONO_EM * MONO_FS))  # characters per line
REPORT_WRAP = int((174 - REC_LEFT - 2) / 25.4 * 72 / (MONO_EM * MONO_FS))
TICK, CROSS = "\u2713", "\u2717"


def json_panel_text(record: Mapping[str, Any], width: int = JSON_WRAP) -> list[str]:
    """The evidence record as valid JSON (``json.loads`` of the joined lines gives ``record``
    back): one entry per line, wrapped at ``width`` between tokens, no trailing commas."""
    import json
    import textwrap

    def dump(x: Any) -> str:
        return json.dumps(x, separators=(", ", ": "))

    def wrap(text: str, first: str, rest: str) -> list[str]:
        return textwrap.wrap(text, width, initial_indent=first, subsequent_indent=rest,
                             break_long_words=False, break_on_hyphens=False)  # fmt: skip

    keys = [k for k in record if k not in ("global", "regions")]
    lines = []
    for k in keys:
        lines += wrap(f"{json.dumps(k)}: {dump(record[k])},", " ", "    ")
    for n, key in enumerate(("global", "regions")):
        items = record.get(key, [])
        lines.append(f' "{key}": [' + ("]" if not items else ""))
        for i, e in enumerate(items):
            lines += wrap(dump(e) + ("," if i < len(items) - 1 else ""), "  ", "    ")
        if items:
            lines.append("  ]")
        if n == 0:
            lines[-1] += ","
    lines[0] = "{" + lines[0][1:]
    lines[-1] += "}"
    return lines


NO_ID_NUMBER = re.compile(r"^the number .+ matches no value of \[\]$")
NO_ID_TEXT = "cites no identifier, so its numbers cannot be checked"


def _shown_errors(errors: Sequence[Sequence[str]]) -> list[tuple[str, str]]:
    """The verifier's errors as the report panel shows them: a rule (b) error on a claim that
    cites no identifier reads as one plain sentence (Dhanush, 22 Dec 2026), once per rule."""
    out: list[tuple[str, str]] = []
    for rule, msg in errors:
        shown = (rule, NO_ID_TEXT if rule == "b" and NO_ID_NUMBER.match(msg) else msg)
        if shown not in out:
            out.append(shown)
    return out


def report_panel_lines(
    result: Mapping[str, Any], marks: Sequence[Mapping[str, Any]], width: int = REPORT_WRAP
) -> list[tuple[str, str]]:
    """(text, colour key) lines of the report panel: the first-pass claims with the verifier's
    tick or cross (recomputed) and the rule it broke, the retries and dropped claims, then the
    final report. Colour keys: "ok", "bad", "plain"."""
    import textwrap

    def claim_lines(mark: str, c: Mapping[str, Any], key: str) -> list[tuple[str, str]]:
        ids = ", ".join(c.get("evidence_ids") or []) or "no ID"
        head = f"{mark} [{c.get('claim_type')}; {ids}] "
        body = textwrap.wrap(head + c["text"], width, subsequent_indent="    ")
        return [(t, key) for t in body]

    first, final = result["first_report"], result["final_report"]
    out = [(f"First pass: verdict {first['verdict']}, confidence {first['confidence']}", "plain")]
    for m in marks:
        bad = bool(m["errors"])
        out += claim_lines(CROSS if bad else TICK, m["claim"], "bad" if bad else "ok")
        for rule, msg in _shown_errors(m["errors"]):
            out += [
                (t, "bad")
                for t in textwrap.wrap(
                    f"rule ({rule}): {msg}", width, initial_indent="    ", subsequent_indent="    "
                )
            ]
    n = int(result["dropped_claims"])
    out.append(
        (
            f"Retries: {result['retries']}; dropped after the last retry: "
            f"{n} claim{'s' * (n != 1)}",
            "plain",
        )
    )
    out.append(
        (f"Final report: verdict {final['verdict']}, confidence {final['confidence']}", "plain")
    )
    for c in final["claims"]:
        out += claim_lines(TICK, c, "ok")
    return out


def _text_block(ax: Any, lines: Sequence[tuple[str, str]], fontsize: float = MONO_FS) -> None:
    """One text artist per line, stacked from the top at a fixed leading (no overlap)."""
    from matplotlib.transforms import offset_copy

    colours = {"ok": style.PALETTE["green"], "bad": style.PALETTE["vermillion"], "plain": "black"}
    step = LEAD * fontsize
    for i, (text, key) in enumerate(lines):
        tr = offset_copy(ax.transAxes, fig=ax.figure, x=0, y=-i * step, units="points")
        t = ax.text(
            0,
            1,
            text,
            transform=tr,
            ha="left",
            va="top",
            family="monospace",
            fontsize=fontsize,
            color=colours[key],
        )
        t.set_gid(style.VERBATIM_GID)
    ax.set_axis_off()


def _record_legend(a: Any, with_truth: bool) -> None:
    """Panel (a)'s key, below the panel."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Patch(fc=plt_grey(), ec="none", label="grey = predicted edited")]
    if with_truth:
        handles.append(
            Line2D([], [], color=style.PALETTE["blue"], lw=0.8, label="true edit (outline)")
        )
    handles += [
        Patch(fill=False, ec=style.PALETTE["vermillion"], lw=1.2, label="E region cited"),
        Patch(fill=False, ec=style.PALETTE["grey"], lw=0.8, ls="--", label="E region not cited"),
    ]
    a.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=1,
             frameon=False, fontsize=FS, handlelength=1.4, borderaxespad=0.0)  # fmt: skip


def plt_grey() -> tuple:
    """The grey that ``imshow(..., cmap="Greys", vmin=0, vmax=1.6)`` gives a predicted pixel."""
    import matplotlib

    return matplotlib.colormaps["Greys"](1 / 1.6)


def region_claim_outcomes(
    result: Mapping[str, Any], record: Mapping[str, Any], truth: np.ndarray | None
) -> list[dict[str, Any]]:
    """HR-GT of the final report's checkable region boxes: per cited E region, the share of its
    box inside the true edit mask and whether that makes the claim right (``verifier``'s rule:
    wrong below ``BOX_INSIDE_MIN``)."""
    from eviground.explain import verifier

    known, out = verifier.entries(record), []
    for c in result["final_report"]["claims"]:
        boxes, _ = verifier._claim_boxes(c, known)
        ids = [i for i in c.get("evidence_ids") or [] if str(i).startswith("E")]
        for rid, b in zip(ids, boxes, strict=False):
            inside = 0.0 if truth is None else verifier.box_inside_fraction(b, truth)
            out.append({"id": rid, "inside": inside, "right": inside >= verifier.BOX_INSIDE_MIN})
    return out


def _mask_panel(a, record, regions, result, truth, shape) -> None:
    """Panel (a) of the record example: the predicted mask, the E boxes, the true-mask outline."""
    from matplotlib.patches import Rectangle

    union = np.zeros(shape, bool)
    for m in regions.values():
        union |= m
    a.imshow(union, cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest")
    cited = {
        str(e)
        for c in [*result["first_report"]["claims"], *result["final_report"]["claims"]]
        for e in c.get("evidence_ids") or []
    }
    for e in record.get("regions", []):
        x, y, w, h = e["bbox"]
        on = e["id"] in cited
        colour = style.PALETTE["vermillion"] if on else style.PALETTE["grey"]
        a.add_patch(
            Rectangle(
                (x, y), w, h, fill=False, lw=1.2 if on else 0.8, ls="-" if on else "--", ec=colour
            )
        )
        a.text(
            x + 4,
            y + 4,
            e["id"],
            color=colour,
            fontsize=FS,
            va="top",
            bbox=BACKED,
            fontweight="bold" if on else "normal",
        )
    if truth is not None and np.asarray(truth).any():
        a.contour(np.asarray(truth, float), levels=[0.5], colors=[style.PALETTE["blue"]],
                  linewidths=0.8)  # fmt: skip
    _bare(a)
    for sp in a.spines.values():
        sp.set(visible=True, linewidth=0.6, color="black")
    a.set_title("Predicted edit mask and E regions", fontsize=FS, pad=3)
    _record_legend(a, truth is not None)


def fig_record_example(
    uid: str,
    record: Mapping[str, Any],
    regions: Mapping[str, np.ndarray],
    result: Mapping[str, Any],
    marks: Sequence[Mapping[str, Any]],
    src: tuple[str, str],
    pool: tuple[int, int],
    truth: np.ndarray | None = None,
) -> tuple:
    """(a) the predicted edit mask (union of the E regions, grey) with every E region's box,
    the cited ones in colour, and the true edit mask as a thin outline (``truth``: the mask only,
    no image); (b) the evidence record (JSON); (c) the report: first-pass claims with the
    verifier's ticks and crosses (recomputed), retries and dropped claims, and the final report.
    No dataset image is drawn. ``pool``: (eligible images citing an E region, eligible before
    the 22 Dec 2026 narrowing)."""
    plt = _plt()

    json_lines = json_panel_text(record)
    rep_lines = report_panel_lines(result, marks)
    shape = next(iter(regions.values())).shape if regions else (1, 1)
    line_mm = LEAD * MONO_FS / 72 * 25.4
    a_h = REC_A_W * shape[0] / shape[1]
    top, title, gap = 3.0, 7.0, 7.0
    legend_h = 16.0
    row1 = max(a_h + legend_h, len(json_lines) * line_mm) + title
    row2 = len(rep_lines) * line_mm + title
    h_mm = top + row1 + gap + row2 + 2.0
    fig = plt.figure(figsize=style.figsize("double", h_mm))

    def box(x_mm: float, y_top_mm: float, w_mm: float, h: float) -> list[float]:
        return [x_mm / 174, 1 - (y_top_mm + h) / h_mm, w_mm / 174, h / h_mm]

    a = fig.add_axes(box(REC_LEFT, top + title, REC_A_W, a_h))
    _mask_panel(a, record, regions, result, truth, shape)
    fig.text(1 / 174, 1 - top / h_mm, "(a)", fontsize=9, fontweight="bold", va="top")
    b = fig.add_axes(box(REC_B_X, top + title, 174 - REC_B_X - 2, len(json_lines) * line_mm))
    _text_block(b, [(t, "plain") for t in json_lines])
    fig.text(REC_B_X / 174, 1 - (top + 3.5) / h_mm, "Evidence record (JSON)", fontsize=FS, va="top")
    fig.text((REC_B_X - 5) / 174, 1 - top / h_mm, "(b)", fontsize=9, fontweight="bold", va="top")
    y2 = top + row1 + gap
    c = fig.add_axes(box(REC_LEFT, y2 + title, 174 - REC_LEFT - 2, len(rep_lines) * line_mm))
    _text_block(c, rep_lines)
    fig.text(
        REC_LEFT / 174,
        1 - (y2 + 3.5) / h_mm,
        "Report: the verifier rerun on each first-pass claim, then the final report",
        fontsize=FS,
        va="top",
    )
    fig.text(1 / 174, 1 - y2 / h_mm, "(c)", fontsize=9, fontweight="bold", va="top")
    fname = "record_example"
    caps = [
        cap(fname, "uid", uid, *src),
        cap(fname, "pool_e_region", pool[0], *src),
        cap(fname, "pool_eligible", pool[1], *src),
        cap(fname, "pool_no_region", pool[1] - pool[0], *src),
        cap(fname, "retries", result["retries"], *src),
        cap(fname, "dropped", result["dropped_claims"], *src),
        cap(fname, "first_claims", len(marks), *src),
        cap(fname, "first_failed", sum(bool(m["errors"]) for m in marks), *src),
        cap(fname, "final_claims", len(result["final_report"]["claims"]), *src),
        cap(fname, "regions", len(record.get("regions", [])), *src),
        *(
            cap(
                fname,
                f"hrgt_{o['id']}",
                f"{o['inside']:.2f} of its box inside the true edit "
                f"mask: {'right' if o['right'] else 'wrong'} (wrong below 0.1)",
                *src,
            )
            for o in region_claim_outcomes(result, record, truth)
        ),
        cap(
            fname,
            "note_rule",
            "drawn by a seeded rule (seed 42) from the eligible P6 images whose "
            "report cites an E region; the rule was narrowed after the first draw had no E region "
            "(22 Dec 2026)",
            *src,
        ),
        cap(
            fname,
            "note_inputs",
            "reports file and evidence bundle: post hoc, verified by "
            "reproduction, not in the tag; no dataset image is shown",
            *src,
        ),
    ]
    return fig, caps


# row headings of the qualitative-examples figure (figselect.QUALITATIVE_ROWS order)
QUAL_TITLES = {
    "real": "Real image, verdict right",
    "generated": "Fully generated image, verdict right",
    "edited_right": "Locally edited image, region claim right",
    "wrong_verdict": "Wrong verdict, restated faithfully by the report",
}
QUAL_A_W = 34.0  # mask panel width (mm)
QUAL_TEXT_X = 44.0  # text panel left edge (mm)
QUAL_WRAP = int((174 - QUAL_TEXT_X - 2) / 25.4 * 72 / (MONO_EM * MONO_FS))
QUAL_MAX_CLAIMS = 4


def qualitative_claim_marks(
    result: Mapping[str, Any], record: Mapping[str, Any], truth: np.ndarray | None
) -> list[dict[str, Any]]:
    """The final report's claims with their HR-GT reading: an edited-region claim is right when
    every box it cites has at least 10% inside the true edit (and it cites one); other claims are
    not checkable against the masks (``verifier.hr_gt_counts``'s rule, claim by claim)."""
    from eviground.explain import verifier
    from reporting import figselect

    known = verifier.entries(record)
    return [
        {"claim": c, "checkable": True, "right": figselect.region_claim_right(c, known, truth)}
        if c.get("claim_type") == "edited_region"
        else {"claim": c, "checkable": False, "right": None}
        for c in result["final_report"]["claims"]
    ]


def _qual_sign(mark: Mapping[str, Any]) -> tuple[str, str]:
    """A claim's mark and colour key: a dot when not checkable, else a tick or a cross."""
    if not mark["checkable"]:
        return "\u00b7", "plain"
    if mark["right"]:
        return TICK, "ok"
    return CROSS, "bad"


def qualitative_lines(
    label: str,
    result: Mapping[str, Any],
    marks: Sequence[Mapping[str, Any]],
    width: int = QUAL_WRAP,
) -> list[tuple[str, str]]:
    """(text, colour key) lines of one row: the true class, the final verdict with its HR-GT
    reading, then up to four final claims (tick or cross when checkable, a dot otherwise)."""
    import textwrap

    from eviground.explain import verifier

    final = result["final_report"]
    ok = final["verdict"] == verifier.TRUE_VERDICT[label]
    out = [
        (
            f"True class: {label}. Final verdict: {final['verdict']} "
            f"(confidence {final['confidence']}).",
            "plain",
        ),
        (
            f"{TICK if ok else CROSS} Verdict claim {'right' if ok else 'wrong'} "
            "against the true class.",
            "ok" if ok else "bad",
        ),
    ]
    for m in marks[:QUAL_MAX_CLAIMS]:
        c = m["claim"]
        ids = ", ".join(c.get("evidence_ids") or []) or "no ID"
        sign, key = _qual_sign(m)
        body = textwrap.wrap(
            f"{sign} [{c.get('claim_type')}; {ids}] {c['text']}", width, subsequent_indent="    "
        )
        if len(body) > 2:
            body = [*body[:1], body[1][: max(0, width - 3)] + "..."]
        out += [(t, key) for t in body]
    rest = len(marks) - QUAL_MAX_CLAIMS
    if rest > 0:
        out.append((f"... {rest} more claim{'s' * (rest != 1)} in the final report", "plain"))
    return out


def _qual_region_style(rid: str, cited: set[str]) -> tuple[str, str, bool]:
    """(edge colour, line style, cited) of one record region: A attribution regions dotted blue,
    cited E regions solid vermillion, other E regions dashed grey."""
    on = rid in cited
    if rid.startswith("A"):
        return style.PALETTE["blue"], ":", on
    if on:
        return style.PALETTE["vermillion"], "-", True
    return style.PALETTE["grey"], "--", False


def _qual_mask_panel(a, record, regions, result, truth, shape) -> None:
    """One row's mask panel: predicted mask (grey), E boxes (cited in colour), A attribution boxes
    (dotted) and the true-mask outline; no dataset image."""
    from matplotlib.patches import Rectangle

    union = np.zeros(shape, bool)
    for m in regions.values():
        union |= m
    a.imshow(union, cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest")
    cited = {str(e) for c in result["final_report"]["claims"] for e in c.get("evidence_ids") or []}
    for e in record.get("regions", []):
        x, y, w, h = e["bbox"]
        colour, ls, on = _qual_region_style(str(e["id"]), cited)
        a.add_patch(Rectangle((x, y), w, h, fill=False, lw=1.2 if on else 0.8, ls=ls, ec=colour))
        a.text(
            x + 3,
            y + 3,
            e["id"],
            color=colour,
            fontsize=FS,
            va="top",
            bbox=BACKED,
            fontweight="bold" if on else "normal",
        )
    if truth is not None and np.asarray(truth).any():
        a.contour(
            np.asarray(truth, float), levels=[0.5], colors=[style.PALETTE["green"]], linewidths=0.9
        )
    _bare(a)
    for sp in a.spines.values():
        sp.set(visible=True, linewidth=0.6, color="black")


def _qual_shape(regions_u: Mapping[str, np.ndarray], truth: np.ndarray | None) -> tuple:
    """The mask shape of one row: from its regions, else its true mask, else a 64 x 64 frame."""
    if regions_u:
        return next(iter(regions_u.values())).shape
    if truth is not None:
        return np.asarray(truth).shape
    return (64, 64)


def _qual_row(k, u, results, records, regions, truths, labels, line_mm) -> tuple:
    """(row key, uid, text lines, mask shape, row height in mm) of one row."""
    if u is None:
        return (k, None, [("No eligible image in this run.", "plain")], (1, 1), 6.0)
    marks = qualitative_claim_marks(results[u], records[u], truths.get(u))
    lines = qualitative_lines(labels[u], results[u], marks)
    shape = _qual_shape(regions[u], truths.get(u))
    return (k, u, lines, shape, max(QUAL_A_W * shape[0] / shape[1], len(lines) * line_mm))


def _qual_legend(fig: Any, h_mm: float) -> None:
    """The shared key below the rows."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Patch(fc=plt_grey(), ec="none", label="predicted edited"),
        Line2D([], [], color=style.PALETTE["green"], lw=0.9, label="true edit (outline)"),
        Patch(fill=False, ec=style.PALETTE["vermillion"], lw=1.2, label="E region cited"),
        Patch(fill=False, ec=style.PALETTE["grey"], lw=0.8, ls="--", label="E region not cited"),
        Patch(fill=False, ec=style.PALETTE["blue"], lw=0.8, ls=":", label="A attribution region"),
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(6 / 174, 1.5 / h_mm),
        ncol=5,
        frameon=False,
        fontsize=FS,
        handlelength=1.4,
    )


def _qual_caps(rows, pools, results, labels, src) -> list[dict[str, Any]]:
    """The caption numbers of the qualitative-examples figure."""
    from reporting import figselect

    fname = "qualitative_examples"
    caps = [
        cap(fname, f"pool_{k}", len(pools.get(k, ())), *src) for k in figselect.QUALITATIVE_ROWS
    ]
    for k, u, *_ in rows:
        caps.append(cap(fname, f"uid_{k}", u or "none", *src))
        if u is not None:
            caps.append(cap(fname, f"verdict_{k}", results[u]["final_report"]["verdict"], *src))
            caps.append(cap(fname, f"label_{k}", labels[u], *src))
    note = (
        "one seeded draw (seed 42) per pool of unflagged P6 images, fixed before drawing "
        "(28 Dec 2026); the record example and flagged images are excluded; no dataset "
        "image is shown"
    )
    caps.append(cap(fname, "note_rule", note, *src))
    return caps


def fig_qualitative(
    chosen: Mapping[str, str | None],
    pools: Mapping[str, Sequence[str]],
    results: Mapping[str, Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
    regions: Mapping[str, Mapping[str, np.ndarray]],
    truths: Mapping[str, np.ndarray | None],
    labels: Mapping[str, str],
    src: tuple[str, str],
) -> tuple:
    """Qualitative examples (28 Dec 2026): one explanation-set image per row, drawn by the seeded
    rule of ``figselect.qualitative_examples``: (a) real, (b) fully generated, (c) locally
    edited with a right region claim, (d) a wrong verdict. Left: the predicted mask with the
    record's regions and the true edit outline; right: the final report read against the ground
    truth. A row whose pool is empty says so. No dataset image is drawn."""
    from reporting import figselect

    plt = _plt()
    line_mm = LEAD * MONO_FS / 72 * 25.4
    rows, top, title, gap = [], 3.0, 6.0, 4.0
    for k in figselect.QUALITATIVE_ROWS:
        rows.append(_qual_row(k, chosen.get(k), results, records, regions, truths, labels, line_mm))
    h_mm = top + sum(title + h + gap for *_, h in rows) + 10.0
    fig = plt.figure(figsize=style.figsize("double", h_mm))

    def box(x_mm: float, y_top_mm: float, w_mm: float, h: float) -> list[float]:
        return [x_mm / 174, 1 - (y_top_mm + h) / h_mm, w_mm / 174, h / h_mm]

    y = top
    for i, (k, u, lines, shape, h) in enumerate(rows):
        letter = "abcd"[i]
        fig.text(1 / 174, 1 - y / h_mm, f"({letter})", fontsize=9, fontweight="bold", va="top")
        head = QUAL_TITLES[k] + (f" ({len(pools.get(k, ()))} eligible)" if u else "")
        fig.text(8 / 174, 1 - (y + 0.4) / h_mm, head, fontsize=FS, fontweight="bold", va="top")
        if u is not None:
            a = fig.add_axes(box(6.0, y + title, QUAL_A_W, QUAL_A_W * shape[0] / shape[1]))
            _qual_mask_panel(a, records[u], regions[u], results[u], truths.get(u), shape)
        t = fig.add_axes(box(QUAL_TEXT_X, y + title, 174 - QUAL_TEXT_X - 2, len(lines) * line_mm))
        _text_block(t, lines)
        y += title + h + gap
    _qual_legend(fig, h_mm)
    caps = _qual_caps(rows, pools, results, labels, src)
    return fig, caps


def claim_flow_rows(
    repro: Mapping[str, Any], split: Mapping[str, Any], src: tuple[str, str]
) -> list:
    """The claim-flow numbers for the manuscript table (``figures.csv``, row ``claim_flow``)."""
    fname, out = "claim_flow", []
    for k in (
        "reports",
        "first_pass_claims",
        "accepted",
        "rejected",
        "dropped",
        "final_claims",
        "final_failing",
    ):
        out.append(cap(fname, k, repro[k], *src))
    out.append(cap(fname, "images", split["images"], *src))
    for g, v in split["groups"].items():
        out += [
            cap(fname, f"{g}_{k}", v[k], *src)
            for k in ("claims", "claims_no_limitation", "checkable", "wrong")
        ]
    for s in ("first", "final"):
        out += [
            cap(fname, f"verdict_{s}_{k}", split["verdict"][s][k], *src)
            for k in ("checkable", "wrong")
        ]
        out += [cap(fname, f"{s}_{k}", split[s][k], *src) for k in ("checkable", "wrong")]
    out.append(cap(fname, "dropped_unflagged", split["dropped"], *src))
    return out


FIGURE_PANELS = {  # the panel letters each figure must carry (figlint)
    "detection_per_generator": "ab",
    "robustness": "ab",
    "ablation": "abc",
    "hallucination": "abcd",
    "confusion": "abc",
    "localization": "abc",
    "ranking": "abc",
    "faithfulness": "abc",
    "localization_examples": "",
    "record_example": "abc",
    "qualitative_examples": "abcd",
}
