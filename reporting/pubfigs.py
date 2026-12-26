"""Two figures drawn from notebook 20's table rows for ``results/figures`` (PR B, 25 Dec 2026).

- ``forest``: ours - each baseline on the same images, with the paired 95% CI, one panel per
  metric (IoU, F1, accuracy: no mixed units on one axis); post-hoc rows marked †.
- ``r3_summary``: pooled IoU of EviGround and SIDA-7B per set, gated (main) and mask always
  (SIDA's upper bound), the paired difference written beside each pair.
Values only in the callouts (no judgement words). Every number is read through
``pubtables.Source`` (exact keys); the caption rows returned carry file and SHA-256.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from eviground import plot_style as style
from reporting.pubtables import POST_HOC, Source, is_num

LFL = " [like-for-like (trained on GenImage SD v1.4, as the baseline weights)]"
P3_ALL, P3_UNSEEN = "P3 all", "P3 unseen"


def minus(text: str) -> str:
    """A typographic minus for printed negative numbers."""
    return text.replace("-", "\u2212")


def _row(src: Source, table: str, row: str, metric: str, label: str, model: str):
    est, lo, hi = (src.get(table, row, f"{metric}_{c}") for c in ("estimate", "lo", "hi"))
    return {
        "label": label,
        "model": model,
        "est": est,
        "lo": lo,
        "hi": hi,
        "source": f"{table}.csv",
        "sha256": src.sha256.get(f"{table}.csv", ""),
    }


def forest_rows(src: Source) -> dict[str, list[dict[str, Any]]]:
    """Per metric panel, the paired differences (ours - baseline) to draw."""
    iou, f1, acc = [], [], []
    for b, tab2, tab3, ph in (
        ("TruFor", "p2_rest", "baselines", ""),
        ("DeepLab v3+", "r2_deeplab", "r2_deeplab", POST_HOC),
    ):
        d2 = f"ours: unified model, seed 42 - {b}, P2 rest"
        d3 = f"ours: unified model, seed 42 - {b}, P3"
        iou.append(_row(src, tab2, d2, "diff_iou_edited", f"P2 · {b}{ph}", b))
        f1.append(_row(src, tab2, d2, "diff_f1_pooled", f"P2 · {b}{ph}", b))
        for part, name in (("all", P3_ALL), ("unseen_methods", P3_UNSEEN)):
            iou.append(_row(src, tab3, d3, f"diff_iou_edited_{part}", f"{name} · {b}{ph}", b))
            f1.append(_row(src, tab3, d3, f"diff_f1_pooled_{part}", f"{name} · {b}{ph}", b))
    if src.has("r3_sida"):
        try:
            iou += _sida_forest_rows(src)
        except LookupError:  # an R3 part notebook 20 wrote as PENDING: left out of the plot
            pass
    for b in ("NPR", "AIDE"):
        acc.append(
            _row(
                src,
                "baselines",
                f"ours: detection model, seed 42 - {b}, P1 harmonized" + LFL,
                "diff_mean_acc",
                f"P1 harmonized · {b} (ours: detection)",
                b,
            )
        )
        acc.append(
            _row(
                src,
                "baselines_raw",
                f"ours: detection model, seed 42 - {b}, P1 raw" + LFL,
                "diff_mean_acc",
                f"P1 raw · {b}{POST_HOC} (ours: detection)",
                b,
            )
        )
    acc.append(
        _row(
            src,
            "baselines",
            "ours: unified model, seed 42 - TruFor, P3b (our rows: "
            "post-freeze P3b rerun, notebook 17d)",
            "diff_acc",
            "P3b · TruFor (ours: unified)",
            "TruFor",
        )
    )
    return {"IoU": iou, "F1": f1, "Accuracy": acc}


def _sida_forest_rows(src: Source) -> list[dict[str, Any]]:
    parts = (
        ("P2 rest, 1,948", "P2"),
        ("P3 BR-Gen, all 6,000", P3_ALL),
        ("P3 BR-Gen, unseen editors (4,800)", P3_UNSEEN),
    )
    return [
        _row(
            src,
            "r3_sida",
            f"{part}: {reading}",
            "diff_iou_edited",
            f"{name} · SIDA-7B{POST_HOC} ({tag})",
            "SIDA-7B",
        )
        for part, name in parts
        for reading, tag in (("gated", "gated"), ("mask always", "upper bound"))
    ]


def forest(src: Source) -> tuple[Any, list[dict[str, Any]]]:
    import matplotlib.pyplot as plt
    import seaborn as sns

    style.apply_style()
    panels = {k: v for k, v in forest_rows(src).items() if v}
    heights = [len(v) + 1.2 for v in panels.values()]
    fig, axes = plt.subplots(
        len(panels),
        1,
        figsize=style.figsize("double", 8 * sum(heights)),
        gridspec_kw={"height_ratios": heights},
        squeeze=False,
    )
    caps: list[dict[str, Any]] = []
    for letter, (ax, (metric, rows)) in zip(
        "abc", zip(axes[:, 0], panels.items(), strict=True), strict=False
    ):
        y = np.arange(len(rows))[::-1]
        for yi, r in zip(y, rows, strict=True):
            if not all(is_num(r[k]) for k in ("est", "lo", "hi")):
                ax.text(0, yi, "pending", va="center", fontsize=7)
                continue
            kw = style.mark_kw(r["model"], line=False)
            ax.hlines(yi, r["lo"], r["hi"], color=kw["color"], lw=1.4, zorder=2)
            sns.scatterplot(
                x=[r["est"]],
                y=[yi],
                ax=ax,
                marker=kw["marker"],
                s=34,
                color=kw["markerfacecolor"],
                edgecolor=kw["markeredgecolor"],
                linewidth=1.0,
                zorder=3,
                legend=False,
            )
            ax.annotate(
                minus(f"{r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"),
                (r["hi"], yi),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=7,
                bbox={"fc": "white", "ec": "none", "pad": 0.6},
                zorder=4,
            )
            caps.append(
                {
                    "figure": "fig_forest",
                    "label": f"{metric} · {r['label']}",
                    "value": r["est"],
                    "ci_lo": r["lo"],
                    "ci_hi": r["hi"],
                    "source": r["source"],
                    "sha256": r["sha256"],
                }
            )
        ax.axvline(0, color="#555555", lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_yticks(y, [r["label"] for r in rows])
        ax.set_ylim(-0.7, len(rows) - 0.3)
        lo = min([r["lo"] for r in rows if is_num(r["lo"])] + [0])
        hi = max([r["hi"] for r in rows if is_num(r["hi"])] + [0])
        span = hi - lo
        ax.set_xlim(lo - 0.05 * span, hi + 0.42 * span)  # room for the value labels
        ax.set_xlabel(f"Ours − baseline, {metric} (paired 95% CI)")
        ax.grid(axis="y", visible=False)
        style.panel_label(ax, letter, dx=-0.32)
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(h_pad=1.2)
    return fig, caps


R3_PARTS = (
    ("P3 BR-Gen, all 6,000", "BR-Gen, 6,000"),
    ("P3 BR-Gen, unseen editors (4,800)", "BR-Gen unseen, 4,800"),
    ("P2 rest, 1,948", "P2, 1,948"),
)
R3_PANELS = (
    ("gated", "Gated by each model's own verdict (main)"),
    ("mask always", "Mask always (SIDA: upper bound)"),
)
R3_WHO = (("EviGround", "ours_iou_edited"), ("SIDA-7B", "sida_iou_edited"))
HATCH = "////"


def _r3_records(src: Source, reading: str, caps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    recs = []
    for row, name in R3_PARTS:
        for who, metric in R3_WHO:
            v = src.get("r3_sida", f"{row}: {reading}", metric)
            recs.append({"set": name, "model": who, "iou": v})
            caps.append(
                {
                    "figure": "fig_r3_summary",
                    "label": f"{reading} · {name} · {who}",
                    "value": v,
                    "source": "r3_sida.csv",
                    "sha256": src.sha256.get("r3_sida.csv", ""),
                }
            )
    return recs


def _r3_panel(ax: Any, src: Source, reading: str, recs: list[dict[str, Any]], pal: dict) -> None:
    import pandas as pd
    import seaborn as sns

    sns.barplot(
        data=pd.DataFrame(recs),
        y="set",
        x="iou",
        hue="model",
        ax=ax,
        palette=pal,
        errorbar=None,
        orient="h",
        width=0.72,
        edgecolor="white",
        linewidth=1.5,
        hue_order=[w for w, _ in R3_WHO],
        saturation=1.0,
        legend=False,
    )
    n = len(R3_PARTS)
    for bar in ax.patches[n : 2 * n]:  # the second hue: SIDA-7B, hatched (a baseline)
        bar.set_hatch(HATCH)
        bar.set_edgecolor("white")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", padding=2, fontsize=7)
    for i, (row, _) in enumerate(R3_PARTS):
        d, lo, hi = (
            src.get("r3_sida", f"{row}: {reading}", f"diff_iou_edited_{k}")
            for k in ("estimate", "lo", "hi")
        )
        ax.text(
            0.98,
            i,
            minus(f"Δ {d:+.3f}\n[{lo:+.3f}, {hi:+.3f}]"),
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7,
            color="#333333",
        )
    ax.set_xlim(0, 1.0)  # the right quarter holds the differences
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Pooled edited IoU (Δ: ours − SIDA, paired 95% CI)")
    ax.set_ylabel("")
    ax.grid(axis="y", visible=False)


def r3_summary(src: Source) -> tuple[Any, list[dict[str, Any]]]:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    style.apply_style()
    pal = {"EviGround": style.MODEL_COLOURS["unified"], "SIDA-7B": style.MODEL_COLOURS["SIDA-7B"]}
    fig, axes = plt.subplots(1, 2, figsize=style.figsize("double", 62), sharey=True)
    caps: list[dict[str, Any]] = []
    for letter, ax, (reading, title) in zip("ab", axes, R3_PANELS, strict=True):
        _r3_panel(ax, src, reading, _r3_records(src, reading, caps), pal)
        ax.set_title(title, fontsize=8)
        style.panel_label(ax, letter, dx=-0.05 if letter == "b" else -0.34)
    handles = [
        Patch(facecolor=pal["EviGround"], edgecolor="white", label="EviGround (unified, seed 42)"),
        Patch(
            facecolor=pal["SIDA-7B"],
            edgecolor="white",
            hatch=HATCH,
            label=f"SIDA-7B{POST_HOC} (released weights)",
        ),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06)
    )
    fig.tight_layout(w_pad=1.5)
    return fig, caps


FIGURES = {"fig_forest": forest, "fig_r3_summary": r3_summary}
LETTERS = {"fig_forest": "abc", "fig_r3_summary": "ab"}  # the panel letters figlint expects
NEEDS = {
    "fig_forest": ("p2_rest", "baselines", "baselines_raw", "r2_deeplab"),
    "fig_r3_summary": ("r3_sida",),
}
SERIES = {  # the models each figure draws (for the colour-vision check)
    "fig_forest": ("TruFor", "DeepLab v3+", "SIDA-7B", "NPR", "AIDE"),
    "fig_r3_summary": ("unified", "SIDA-7B"),
}
