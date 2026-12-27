"""Five further chart types for manuscript v5 (27 Dec 2026), built only from run records.

* ``transfer_slope`` (slope chart): pooled edited IoU of each localizer on the held-out DiffSeg30k
  editors (P2) and on the BR-Gen editors absent from training (P3), from
  ``results/tables/t2_localization.md``.
* ``robustness_radar`` (radar chart): accuracy of the detection-protocol model, NPR and AIDE under
  the 13 P5 conditions, from ``results/tables/t4_robustness.md``.
* ``p3_source_heatmap`` (heatmap): P3 pooled IoU per localizer and BR-Gen source, from
  ``results/tables/t12_review_checks.md``.
* ``iou_violin`` (violin and box plot): per-image IoU on the 3,200 ImageNet + Places images edited
  by the unseen editors, from the saved per-image files read by ``tools/review_checks.py``; the
  pooled IoU of each model is checked against the table before drawing.
* ``label_dumbbell`` (dumbbell chart): P2 IoU under our label, under the DiffSeg30k label and in
  the what-if, from ``results/tables/t12_review_checks.md``, with the paper's published value.

Every plotted value is written to ``<figure>_values.csv`` with its source and SHA-256.
Presentation only: no number is recomputed except the per-image IoU of the violin plot, whose
pooled value must equal the table's.

    python <repo>/tools/make_v5_figures.py --inputs <folder of tools/review_checks.py inputs>
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools"), str(ROOT)]

import make_v3_figures as v3  # noqa: E402
import review_checks as rc  # noqa: E402

from eviground import plot_style as style  # noqa: E402
from reporting.plainnames import plain  # noqa: E402

FIGURES = (
    "transfer_slope",
    "robustness_radar",
    "p3_source_heatmap",
    "iou_violin",
    "label_dumbbell",
    "ablation_forest",
    "efficiency_bubble",
    "seed_dots",
    "perclass_isof1",
)  # repo_audit.RESULTS_FIGURES
TABLES = ROOT / "results" / "tables"
REVIEW_MD = TABLES / "t12_review_checks.md"
EVI_UNIFIED = "EviGround (unified)"
DEEPLAB = "DeepLab v3+"
DEEPLAB_POSTHOC = "DeepLab v3+\u2020"
UPPER_CENTER = "upper center"
DIFFSEG_LABEL = "DiffSeg30k label"
OURS = "EviGround (unified, seed 42)"
LOCALIZERS = (  # table row prefix, plot label, colour key
    (OURS, EVI_UNIFIED, "unified"),
    (DEEPLAB, DEEPLAB_POSTHOC, DEEPLAB),
    ("TruFor", "TruFor", "TruFor"),
    ("SIDA-7B\u2020, upper bound", "SIDA-7B\u2020 (upper bound)", "SIDA-7B"),
)


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return Path(p).name


# ----------------------------------------------------------------------------- slope chart
def spread(items: list[tuple[float, str]], gap: float) -> list[tuple[float, str]]:
    """Label positions with at least ``gap`` between neighbours (values keep their order)."""
    out = sorted(items)
    ys = [y for y, _ in out]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    return list(zip(ys, (t for _, t in out), strict=True))


def transfer_slope(out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    src = TABLES / "t2_localization.md"
    rows = v3.read_md_table(src)
    vals = v3.Values("transfer_slope")
    fig, ax = plt.subplots(figsize=style.figsize("single", 62))
    xs = (0, 1)
    left, right = [], []
    for prefix, label, key in LOCALIZERS:
        r = v3.pick(rows, prefix, "Pre-registered")
        p2, p3 = v3.num(r["P2, 1,948 · IoU"]), v3.num(r["P3 unseen editors, 4,800 · IoU"])
        ax.plot(xs, (p2, p3), **style.mark_kw(key), lw=1.4)
        left.append((p2, f"{p2:.3f}"))
        right.append((p3, f"{p3:.3f}  {label}"))
        vals.add(f"{label} | P2 (1,948)", p2, source=_rel(src), sha=v3.sha256(src))
        vals.add(f"{label} | P3 unseen (4,800)", p3, source=_rel(src), sha=v3.sha256(src))
    for x, ha, items in ((-0.04, "right", left), (1.04, "left", right)):
        for y, text in spread(items, gap=0.028):
            ax.text(x, y, text, ha=ha, va="center", fontsize=6.5)
    ax.set_xticks(xs, ["DiffSeg30k:\nheld-out editors", "BR-Gen:\nunseen editors"])
    ax.set_xlim(-0.35, 1.9)
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("Pooled edited IoU")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    png = style.save(fig, Path(out) / "transfer_slope.pdf")
    plt.close(fig)
    return [png, vals.write(out)]


# ----------------------------------------------------------------------------- radar chart
def robustness_radar(out: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    import numpy as np

    src = TABLES / "t4_robustness.md"
    rows = v3.read_md_table(src)
    conds = [r["Condition"] for r in rows]
    series = (
        ("EviGround detection · Accuracy", "EviGround (detection)", "detection"),
        ("NPR\u2020 · Accuracy", "NPR\u2020", "NPR"),
        ("AIDE\u2020 · Accuracy", "AIDE\u2020", "AIDE"),
    )
    angles = np.linspace(0, 2 * np.pi, len(conds), endpoint=False)
    vals = v3.Values("robustness_radar")
    fig = plt.figure(figsize=style.figsize("single", 92))
    ax = fig.add_subplot(projection="polar")
    for column, label, key in series:
        ys = []
        for r, c in zip(rows, conds, strict=True):
            cell = r[column]
            y = float("nan") if cell.strip() == "n/c" else v3.num(cell)
            ys.append(y)
            vals.add(
                f"{label} | {c}", "" if math.isnan(y) else y, source=_rel(src), sha=v3.sha256(src)
            )
        loop_a, loop_y = np.append(angles, angles[0]), np.append(ys, ys[0])
        ax.plot(loop_a, loop_y, **style.mark_kw(key), lw=1.2, ms=3.5, label=label)
    short = [
        c.replace("JPEG quality ", "JPEG ")
        .replace("Resize × ", "resize ×")
        .replace("Blur σ (px) ", "blur ")
        .replace("Noise σ (0–255) ", "noise ")
        for c in conds
    ]
    ax.set_xticks(angles, short, fontsize=6.5)
    ax.set_ylim(0.45, 0.9)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_yticklabels(["0.5", "0.6", "0.7", "0.8", "0.9"], fontsize=6)
    ax.set_rlabel_position(-14)  # between Clean and noise 20
    for t in ax.get_yticklabels():
        t.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.9})
    ax.legend(loc=UPPER_CENTER, bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    png = style.save(fig, Path(out) / "robustness_radar.pdf")
    plt.close(fig)
    return [png, vals.write(out)]


# ----------------------------------------------------------------------------- heatmap
def _section_rows(path: Path, title: str) -> list[dict[str, str]]:
    """The Markdown table that follows the heading ``title`` in ``path``."""
    text = Path(path).read_text().split(title, 1)[1]
    tmp = Path(out_tmp()) / "section.md"
    tmp.write_text(text)
    return v3.read_md_table(tmp)


def out_tmp() -> Path:
    import tempfile

    return Path(tempfile.mkdtemp())


def p3_source_heatmap(out: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    import numpy as np

    src = REVIEW_MD
    rows = _section_rows(src, "### P3 BR-Gen by source")
    parts = list(rc.PART_LABEL.values())
    models = [
        OURS,
        rc.DEEPLAB,
        "TruFor",
        "SIDA-7B, upper bound (told the image is tampered)",
        "SIDA-7B, gated by its verdict",
    ]
    labels = [
        EVI_UNIFIED,
        DEEPLAB_POSTHOC,
        "TruFor",
        "SIDA-7B\u2020 upper",
        "SIDA-7B\u2020 gated",
    ]
    mat = np.zeros((len(models), len(parts)))
    vals = v3.Values("p3_source_heatmap")
    for i, m in enumerate(models):
        for j, p in enumerate(parts):
            hit = [r for r in rows if r["Part"] == p and r["Model"] == m]
            if len(hit) != 1:
                raise KeyError(f"{m} / {p}")
            mat[i, j] = v3.num(hit[0]["IoU"])
            vals.add(
                f"{labels[i]} | {p}",
                mat[i, j],
                *v3.ci(hit[0]["95% CI"]),
                source=_rel(src),
                sha=v3.sha256(src),
            )
    fig, ax = plt.subplots(figsize=style.figsize("single", 58))
    cm = style.colormap("iou")
    im = ax.imshow(mat, cmap=cm, vmin=0, vmax=0.5, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                f"{mat[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color=style.text_on(cm(mat[i, j] / 0.5)),
            )
    ax.set_xticks(range(len(parts)), ["COCO", "ImageNet", "Places", "ImageNet +\nPlaces"])
    ax.set_yticks(range(len(models)), labels)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Pooled edited IoU")
    png = style.save(fig, Path(out) / "p3_source_heatmap.pdf")
    plt.close(fig)
    return [png, vals.write(out)]


# ----------------------------------------------------------------------------- violin plot
def iou_violin(inputs: Path, out: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    import numpy as np

    heads, ours, _blocks = rc.p3_heads(inputs)
    uids = rc.p3_parts(ours)["imagenet_places_unseen"]
    table = _section_rows(REVIEW_MD, "### P3 BR-Gen by source")
    part = rc.PART_LABEL["imagenet_places_unseen"]
    order = (
        (OURS, "EviGround\n(unified)", "unified"),
        (rc.DEEPLAB, DEEPLAB_POSTHOC, DEEPLAB),
        ("TruFor", "TruFor", "TruFor"),
        (
            "SIDA-7B, upper bound (told the image is tampered)",
            "SIDA-7B\u2020\n(upper bound)",
            "SIDA-7B",
        ),
    )
    vals = v3.Values("iou_violin")
    data, labels, colours = [], [], []
    for model, label, key in order:
        c = heads[model]
        us = [u for u in uids if u in c]
        per = np.array([c[u][0] / max(1, c[u][0] + c[u][1] + c[u][2]) for u in us])
        pooled = rc.pooled([c[u] for u in us])
        ref = v3.num([r for r in table if r["Part"] == part and r["Model"] == model][0]["IoU"])
        if abs(pooled - ref) > 5e-4:
            raise SystemExit(f"STOP: {model} pooled IoU {pooled:.4f} differs from the table {ref}")
        q1, med, q3 = np.percentile(per, [25, 50, 75])
        files = ", ".join(sorted(p.name for p in Path(inputs).iterdir() if p.suffix == ".csv"))
        for name, v in (
            ("median", med),
            ("q1", q1),
            ("q3", q3),
            ("pooled", pooled),
            ("share IoU = 0", float(np.mean(per == 0))),
        ):
            vals.add(
                f"{label.replace(chr(10), ' ')} | {name}",
                round(float(v), 6),
                source=f"per-image files ({files})",
                sha="see t12_review_checks.md",
            )
        data.append(per)
        labels.append(label)
        colours.append(style.MODEL_COLOURS[key])
    fig, ax = plt.subplots(figsize=style.figsize("single", 62))
    parts = ax.violinplot(data, showextrema=False, widths=0.8)
    for body, col in zip(parts["bodies"], colours, strict=True):
        body.set_facecolor(col)
        body.set_edgecolor(col)
        body.set_alpha(0.35)
    ax.boxplot(
        data,
        widths=0.18,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "white", "linewidth": 0.7},
        medianprops={"color": "black", "linewidth": 1.0},
        whiskerprops={"linewidth": 0.7},
        capprops={"linewidth": 0.7},
    )
    for i, per in enumerate(data, start=1):
        ax.text(i, 1.03, f"median {np.median(per):.3f}", ha="center", fontsize=6)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=6.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Per-image edited IoU")
    png = style.save(fig, Path(out) / "iou_violin.pdf")
    plt.close(fig)
    return [png, vals.write(out)]


# ----------------------------------------------------------------------------- dumbbell chart
def label_dumbbell(out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    src = REVIEW_MD
    rows = v3.read_md_table(src)  # the first table: P2 under two label definitions
    vals = v3.Values("label_dumbbell")
    fig, ax = plt.subplots(figsize=style.figsize("single", 46))
    for y, (prefix, label, key) in enumerate(LOCALIZERS[:2]):
        r = v3.pick(rows, prefix)
        ours = v3.num(r["Our label · IoU"])
        theirs = v3.num(r["DiffSeg30k label · IoU"])
        what_if = v3.num(r["What-if: all AI-base pixels marked"])
        col = style.MODEL_COLOURS[key]
        ax.plot([theirs, what_if], [y, y], color=col, lw=1.0, alpha=0.6)
        for x, mk, name in (
            (ours, "o", "our label"),
            (theirs, "s", DIFFSEG_LABEL),
            (what_if, "D", "what-if"),
        ):
            ax.plot(x, y, marker=mk, color=col, ms=5, mfc=col if mk == "o" else "white", ls="")
            dy = -0.34 if name == DIFFSEG_LABEL else 0.22
            ax.text(x, y + dy, f"{x:.3f}", ha="center", fontsize=6)
            vals.add(f"{label} | {name}", x, source=_rel(src), sha=v3.sha256(src))
    ax.axvline(0.927, color=style.PALETTE["grey"], ls="--", lw=0.8)
    ax.text(
        0.927,
        1.55,
        "published DeepLab v3+\n(own split and label): 0.927",
        ha="right",
        fontsize=6,
        color=style.PALETTE["grey"],
    )
    vals.add(
        "DiffSeg30k paper, DeepLab v3+ (published)", 0.927, source=_rel(src), sha=v3.sha256(src)
    )
    ax.set_yticks([0, 1], [LOCALIZERS[0][1], LOCALIZERS[1][1]])
    ax.set_ylim(-0.7, 1.9)
    ax.set_xlim(0.2, 1.02)
    ax.set_xlabel("Pooled IoU, DiffSeg30k held-out editors (1,948 images)")
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker=m, color="black", mfc=f, ls="", ms=4.5, label=t)
        for m, f, t in (
            ("o", "black", "our label"),
            ("s", "white", DIFFSEG_LABEL),
            ("D", "white", "what-if: all AI-base pixels marked"),
        )
    ]
    ax.legend(
        handles=handles,
        loc=UPPER_CENTER,
        bbox_to_anchor=(0.5, -0.32),
        ncol=3,
        frameon=False,
        fontsize=6,
    )
    png = style.save(fig, Path(out) / "label_dumbbell.pdf")
    plt.close(fig)
    return [png, vals.write(out)]


# ----------------------------------------------------------------------------- forest plot
def ablation_forest(out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    src = TABLES / "t5_ablation2.md"
    rows = [r for r in v3.read_md_table(src) if r["_block"].startswith("Main")]
    vals = v3.Values("ablation_forest")
    fig, ax = plt.subplots(figsize=style.figsize("single", 52))
    col = style.MODEL_COLOURS["unified"]
    for y, r in enumerate(reversed(rows)):
        d = v3.num(r["Δ full − ablation"])
        lo, hi = v3.ci(r["95% CI"])
        ax.errorbar(
            d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ms=4, capsize=2, elinewidth=1.0
        )
        ax.text(hi + 0.004, y, f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", va="center", fontsize=6)
        vals.add(r["Metric"], d, lo, hi, source=_rel(src), sha=v3.sha256(src))
    ax.axvline(0, color=style.PALETTE["grey"], lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)), [plain(r["Metric"]) for r in reversed(rows)], fontsize=6.5)
    ax.set_xlim(-0.02, 0.13)
    ax.set_xlabel("Full model − semantic-only ablation (paired, 95% CI)")
    ax.grid(axis="y", visible=False)
    png = style.save(fig, Path(out) / "ablation_forest.pdf")
    plt.close(fig)
    return [png, vals.write(out)]


# ----------------------------------------------------------------------------- bubble chart
def efficiency_bubble(out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    src = TABLES / "t7_efficiency.md"
    rows = v3.read_md_table(src)
    models = (  # the two EviGround protocols share one architecture and one row of costs
        (EVI_UNIFIED, "EviGround (both protocols)", "unified"),
        ("NPR", "NPR", "NPR"),
        ("AIDE", "AIDE", "AIDE"),
        ("TruFor", "TruFor (512 × 512)", "TruFor"),
    )
    vals = v3.Values("efficiency_bubble")
    fig, ax = plt.subplots(figsize=style.figsize("single", 62))
    for prefix, label, key in models:
        r = v3.pick(rows, prefix)
        g = v3.num(r["GFLOPs per image"])
        ips = v3.num(r["Images / s"])
        mem = v3.num(r["Peak GPU memory (GB)"])
        col = style.MODEL_COLOURS[key]
        ax.scatter(g, ips, s=40 + 120 * mem, color=col, alpha=0.45, edgecolor=col, lw=1.0)
        ax.annotate(
            f"{label}\n{mem:.2f} GB",
            (g, ips),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=6,
        )
        for name, v in (("GFLOPs", g), ("images/s", ips), ("peak GB", mem)):
            vals.add(f"{label} | {name}", v, source=_rel(src), sha=v3.sha256(src))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.5, 4000)
    ax.set_ylim(3, 400)
    ax.set_xlabel("GFLOPs per image (log scale)")
    ax.set_ylabel("Images per second (log scale)")
    png = style.save(fig, Path(out) / "efficiency_bubble.pdf")
    plt.close(fig)
    return [png, vals.write(out)]


# ----------------------------------------------------------------------------- dot plot
def seed_dots(out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    src = TABLES / "t10b_seeds.md"
    rows = [r for r in v3.read_md_table(src) if r["Seed"].isdigit()]
    vals = v3.Values("seed_dots")
    fig, ax = plt.subplots(figsize=style.figsize("single", 44))
    col = style.MODEL_COLOURS["detection"]
    for name, off, filled in (("P1 raw", -0.12, True), ("P1 harmonized", 0.12, False)):
        for y, r in enumerate(rows):
            m = v3.num(r[f"{name} · Mean acc."])
            lo, hi = v3.ci(r[f"{name} · 95% CI"])
            ax.errorbar(
                m,
                y + off,
                xerr=[[m - lo], [hi - m]],
                fmt="o",
                color=col,
                mfc=col if filled else "white",
                ms=4,
                capsize=2,
                elinewidth=0.9,
                label=plain(name) if y == 0 else None,
            )
            vals.add(f"seed {r['Seed']} | {name}", m, lo, hi, source=_rel(src), sha=v3.sha256(src))
    ax.set_yticks(range(len(rows)), [f"seed {r['Seed']}" for r in rows])
    ax.set_xlim(0.75, 0.80)
    ax.set_xlabel("GenImage mean accuracy, detection protocol (95% bootstrap CI)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=6)
    png = style.save(fig, Path(out) / "seed_dots.pdf")
    plt.close(fig)
    return [png, vals.write(out)]


# ----------------------------------------------------------------------------- PR scatter
def perclass_isof1(out: Path) -> list[Path]:
    import matplotlib.pyplot as plt
    import numpy as np

    src = TABLES / "t10_per_class.md"
    rows = v3.read_md_table(src)
    blocks = (  # block prefix, label, colour key, filled
        ("Detection-protocol model, P1", "Detection model, GenImage", "detection", True),
        ("Unified model, P1", "Unified model, GenImage + DiffSeg30k", "unified", True),
        ("Unified model, SID-Set", "Unified model, SID-Set", "unified", False),
    )
    marks = {"real": "o", "generated": "^", "edited": "s"}
    vals = v3.Values("perclass_isof1")
    fig, ax = plt.subplots(figsize=style.figsize("single", 70))
    rr = np.linspace(0.01, 1, 200)
    for f1 in (0.4, 0.6, 0.8):
        pp = f1 * rr / (2 * rr - f1)
        ok = (pp > 0) & (pp <= 1.0)
        ax.plot(rr[ok], pp[ok], color="#BBBBBB", lw=0.6, ls=":")
        ax.text(
            f1,
            f1,
            f"F1 = {f1}",
            fontsize=5.5,
            color="#777777",
            ha="center",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
    for prefix, label, key, filled in blocks:
        col = style.MODEL_COLOURS[key]
        for r in rows:
            if not r["_block"].startswith(prefix) or r["Class"] not in marks:
                continue
            p_, r_ = v3.num(r["Precision"]), v3.num(r["Recall"])
            ax.plot(
                r_,
                p_,
                marker=marks[r["Class"]],
                color=col,
                mfc=col if filled else "white",
                ms=5,
                ls="",
            )
            vals.add(
                f"{label} | {r['Class']} | precision", p_, source=_rel(src), sha=v3.sha256(src)
            )
            vals.add(f"{label} | {r['Class']} | recall", r_, source=_rel(src), sha=v3.sha256(src))
    from matplotlib.lines import Line2D

    h = [
        Line2D([], [], marker=m, color="black", ls="", ms=4.5, mfc="white", label=c)
        for c, m in marks.items()
    ]
    h += [
        Line2D(
            [],
            [],
            marker="o",
            color=style.MODEL_COLOURS[k],
            ls="",
            ms=4.5,
            mfc=style.MODEL_COLOURS[k] if f else "white",
            label=lab,
        )
        for _p, lab, k, f in blocks
    ]
    ax.legend(
        handles=h,
        loc=UPPER_CENTER,
        bbox_to_anchor=(0.5, -0.14),
        frameon=False,
        fontsize=5.8,
        ncol=3,
    )
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(0.3, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    png = style.save(fig, Path(out) / "perclass_isof1.pdf")
    plt.close(fig)
    return [png, vals.write(out)]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "figures")
    a = ap.parse_args(argv)
    inputs = v3.checked_path(a.inputs, [Path.cwd(), ROOT])
    out = v3.checked_path(a.out, [ROOT])
    style.apply_style()
    made = transfer_slope(out) + robustness_radar(out) + p3_source_heatmap(out)
    made += iou_violin(inputs, out) + label_dumbbell(out)
    made += ablation_forest(out) + efficiency_bubble(out) + seed_dots(out) + perclass_isof1(out)
    for p in made:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
