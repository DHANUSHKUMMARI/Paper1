"""Data figures added for manuscript v3 (27 Dec 2026), built only from run records.

* ``training_curves``: per-epoch training loss and validation / training-subset metrics of the two
  seed-42 runs, read from each run folder's ``metrics.csv`` (Drive ``Paper 1/runs/<run>/``). The
  trainer logs no validation loss, so none is drawn.
* ``sota_bars``: grouped bars with 95% bootstrap intervals, read from the generated tables
  ``results/tables/t1_detection.md``, ``t1b_chameleon.md`` and ``t2_localization.md``.
* ``efficiency_bars``: compute, throughput and trained parameters from ``t7_efficiency.md``.

Every plotted value is written to ``<figure>_values.csv`` with its source file and SHA-256, like
the figures of ``tools/make_results.py``. Presentation only: no number is recomputed.

Usage (paths must lie inside the repository or the current folder; run from the folder that
holds the Drive copies)::

    python <repo>/tools/make_v3_figures.py --logs <folder with metrics_unified_s42.csv and
        metrics_detection_s42.csv> --seeds <runs/report/tables/detection_seeds.csv>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eviground import plot_style as style  # noqa: E402

LOGS = {"unified": "metrics_unified_s42.csv", "detection": "metrics_detection_s42.csv"}
FIGURES = ("training_curves", "sota_bars", "efficiency_bars")  # repo_audit.RESULTS_FIGURES
DAGGER = "\u2020"
UPPER_RIGHT = "upper right"
UNIFIED = "EviGround (unified)"
MIDRULE = r"\midrule"
TABLE_BEGIN = r"\begin{table}"  # placement set by the manuscript
CENTERING = r"\centering"
SMALL = r"\small"
TOPRULE = r"\toprule"
BOTTOMRULE = r"\bottomrule"
TABULAR_END = r"\end{tabular}"
TABLE_END = r"\end{table}"


def checked_path(path: Path, roots: Sequence[Path]) -> Path:
    """``path`` resolved (symlinks and ``..`` removed); refused unless it lies inside one of
    ``roots``, so a command-line argument cannot make the tool read or write elsewhere."""
    real = os.path.realpath(path)
    for root in roots:
        top = os.path.realpath(root)
        if real == top or real.startswith(top + os.sep):
            return Path(real)
    raise SystemExit(f"{path}: outside the allowed folders {[str(r) for r in roots]}")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_md_table(path: Path) -> list[dict[str, str]]:
    """Rows of the first Markdown table in ``path`` as header -> cell; italic block rows
    (``| *Block* | | ...``) set the key ``_block`` of the rows below them."""
    rows, header, block = [], None, ""
    for line in Path(path).read_text().splitlines():
        if not line.startswith("|"):
            if header is not None and rows:
                break
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if set("".join(cells)) <= set(":- "):
            continue
        if cells[0].startswith("*") and not cells[0].startswith("**") and not any(cells[1:]):
            block = cells[0].strip("*")
            continue
        rows.append({**dict(zip(header, cells, strict=False)), "_block": block})
    if header is None:
        raise ValueError(f"{path}: no Markdown table")
    return rows


def num(cell: str) -> float:
    """A table cell as a number: bold, daggers and signs are removed; an empty cell raises."""
    s = cell.replace("**", "").replace(DAGGER, "").replace("\u2212", "-").strip()
    m = re.search(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", s)
    if not m:
        raise ValueError(f"not a number: {cell!r}")
    return float(m.group(0))


def ci(cell: str) -> tuple[float, float]:
    """``[lo, hi]`` as two numbers."""
    m = re.findall(r"[-+\u2212]?\d+(?:\.\d+)?", cell.replace(DAGGER, ""))
    if len(m) != 2:
        raise ValueError(f"not an interval: {cell!r}")
    return num(m[0]), num(m[1])


def pick(rows: Sequence[Mapping[str, str]], model: str, block: str | None = None) -> dict:
    """The one row whose Model cell starts with ``model`` (optionally in a named block)."""
    hit = [
        r
        for r in rows
        if r["Model"].replace("**", "").startswith(model)
        and (block is None or r["_block"].startswith(block))
    ]
    if len(hit) != 1:
        raise KeyError(f"{model!r} (block {block!r}): {len(hit)} rows")
    return dict(hit[0])


def read_log(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def col(rows: Sequence[Mapping[str, str]], key: str) -> list[float]:
    return [float(r[key]) for r in rows]


class Values:
    """Collects the ``<figure>_values.csv`` rows."""

    def __init__(self, figure: str) -> None:
        self.figure, self.rows = figure, []

    def add(self, label: str, value, lo="", hi="", source="", sha="") -> None:
        self.rows.append([self.figure, label, value, lo, hi, source, sha])

    def write(self, out: Path) -> Path:
        path = Path(out) / f"{self.figure}_values.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["figure", "label", "value", "ci_lo", "ci_hi", "source", "sha256"])
            w.writerows(self.rows)
        return path


# ----------------------------------------------------------------------------- training curves
def training_curves(logs: Path, out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    v = Values("training_curves")
    data, src = {}, {}
    for model, name in LOGS.items():
        p = Path(logs) / name
        data[model], src[model] = read_log(p), (f"runs/{name}", sha256(p))
    fig, axs = plt.subplots(2, 2, figsize=style.figsize("double", 104))
    ax = axs.ravel()
    for model in ("detection", "unified"):
        rows = data[model]
        ep = [int(r["epoch"]) + 1 for r in rows]
        loss = col(rows, "train_total")
        name = "detection protocol" if model == "detection" else "unified"
        ax[0].plot(ep, loss, **style.mark_kw(model), label=f"EviGround ({name})")
        for e, x in zip(ep, loss, strict=True):
            v.add(f"{model}_train_loss_epoch{e}", x, source=src[model][0], sha=src[model][1])
    ax[0].set(xlabel="Epoch", ylabel="Training loss (total)")
    ax[0].legend(frameon=False, loc=UPPER_RIGHT)

    det = data["detection"]
    ep = [int(r["epoch"]) + 1 for r in det]
    for key, lab, ls in (
        ("val_det_acc", "validation accuracy", "-"),
        ("train_eval_det_acc", "training-subset accuracy", "--"),
    ):
        y = col(det, key)
        ax[1].plot(
            ep,
            y,
            ls=ls,
            color=style.MODEL_COLOURS["detection"],
            marker="o",
            mfc="white" if ls == "--" else None,
            label=lab,
        )
        for e, x in zip(ep, y, strict=True):
            v.add(f"detection_{key}_epoch{e}", x, *("", ""), *src["detection"])
    best = int(det[-1]["best_epoch"]) + 1
    ax[1].axvline(best, color=style.PALETTE["grey"], lw=0.8, ls=":")
    v.add("detection_best_epoch", best, source=src["detection"][0], sha=src["detection"][1])
    ax[1].set(xlabel="Epoch", ylabel="Accuracy (GenImage SD v1.4 split)")
    ax[1].legend(frameon=False, loc="lower right")

    uni = data["unified"]
    ep = [int(r["epoch"]) + 1 for r in uni]
    best = int(uni[-1]["best_epoch"]) + 1
    v.add("unified_best_epoch", best, source=src["unified"][0], sha=src["unified"][1])
    for a, pair, ylab in (
        (ax[2], ("val_mask_f1", "train_eval_mask_f1"), "Mask F1 (unified)"),
        (ax[3], ("val_macro_auc", "train_eval_macro_auc"), "Macro AUC, 3 classes (unified)"),
    ):
        for key, ls in zip(pair, ("-", "--"), strict=True):
            y = col(uni, key)
            lab = "validation" if key.startswith("val") else "training subset"
            a.plot(
                ep,
                y,
                ls=ls,
                color=style.MODEL_COLOURS["unified"],
                marker="s",
                mfc="white" if ls == "--" else None,
                label=lab,
            )
            for e, x in zip(ep, y, strict=True):
                v.add(f"unified_{key}_epoch{e}", x, *("", ""), *src["unified"])
        a.axvline(best, color=style.PALETTE["grey"], lw=0.8, ls=":")
        a.set(xlabel="Epoch", ylabel=ylab)
        a.legend(frameon=False, loc="lower right")
    for a, letter in zip(ax, "abcd", strict=True):
        style.panel_label(a, letter)
        a.set_xticks(range(0, 21, 5))
    fig.tight_layout(w_pad=1.5, h_pad=1.2)
    png = style.save(fig, Path(out) / "training_curves.pdf")
    plt.close(fig)
    return [png, v.write(out)]


# ----------------------------------------------------------------------------- benchmark bars
DET_MODELS = (
    ("EviGround (unified", "unified", UNIFIED),
    ("EviGround (detection", "detection", "EviGround (detection)"),
    ("NPR", "NPR", "NPR"),
    ("AIDE", "AIDE", "AIDE"),
)
LOC_MODELS = (
    ("EviGround (unified", "Pre-registered", "unified", UNIFIED),
    ("TruFor", "Pre-registered", "TruFor", "TruFor"),
    ("DeepLab", "Pre-registered", "DeepLab v3+", "DeepLab v3+" + DAGGER),
    ("SIDA-7B", "Pre-registered", "SIDA-7B", "SIDA-7B" + DAGGER + " upper bound"),
    ("SIDA-7B", "Gated", "SIDA-7B", "SIDA-7B" + DAGGER + " gated"),
)


def _bars(ax, groups, series, values, cis, colours, hatches, labels) -> None:
    import numpy as np

    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for i in range(n):
        y = [values[g][i] for g in range(len(groups))]
        lo = [y[g] - cis[g][i][0] for g in range(len(groups))]
        hi = [cis[g][i][1] - y[g] for g in range(len(groups))]
        ax.bar(
            x - 0.4 + w * (i + 0.5),
            y,
            w * 0.92,
            color=colours[i],
            hatch=hatches[i],
            edgecolor="white" if not hatches[i] else "black",
            linewidth=0.3,
            label=labels[i],
            yerr=[lo, hi],
            error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": "#333333"},
        )
    ax.set_xticks(x, groups)


def sota_bars(tables: Path, out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    v = Values("sota_bars")
    t1p, t4p, t2p = (
        Path(tables) / f for f in ("t1_detection.md", "t1b_chameleon.md", "t2_localization.md")
    )
    t1, t4, t2 = read_md_table(t1p), read_md_table(t4p), read_md_table(t2p)
    fig, ax = plt.subplots(
        1, 2, figsize=style.figsize("double", 62), gridspec_kw={"width_ratios": [4, 5]}
    )
    groups = ["P1 raw", "P1 harmonized", "P4 Chameleon"]
    vals, cis = [[], [], []], [[], [], []]
    for key, _, lab in DET_MODELS:
        r1, r4 = pick(t1, key), pick(t4, key)
        cells = (
            (r1["P1 raw files · Mean acc."], r1["P1 raw files · 95% CI"], t1p),
            (r1["P1 harmonized · Mean acc."], r1["P1 harmonized · 95% CI"], t1p),
            (r4["Accuracy"], r4["95% CI"], t4p),
        )
        for g, (val, c, p) in enumerate(cells):
            vals[g].append(num(val))
            cis[g].append(ci(c))
            v.add(
                f"{lab} | {groups[g]}",
                num(val),
                *ci(c),
                source=f"results/tables/{p.name}",
                sha=sha256(p),
            )
    _bars(
        ax[0],
        groups,
        DET_MODELS,
        vals,
        cis,
        [style.MODEL_COLOURS[m] for _, m, _ in DET_MODELS],
        [None, None, "////", "\\\\\\\\"],
        [lab for *_, lab in DET_MODELS],
    )
    ax[0].set(ylabel="Accuracy (P1: mean over 8 generators)", ylim=(0.5, 1.0))
    ax[0].axhline(0.5, color=style.PALETTE["grey"], lw=0.6)
    ax[0].legend(frameon=False, fontsize=6.5, loc=UPPER_RIGHT, ncol=2)

    groups = ["P2 (1,948)", "P3 BR-Gen (6,000)", "P3 unseen (4,800)"]
    keys = (
        ("P2, 1,948 · IoU", "P2, 1,948 · 95% CI"),
        ("P3 BR-Gen, 6,000 · IoU", "P3 BR-Gen, 6,000 · 95% CI"),
        ("P3 unseen editors, 4,800 · IoU", "P3 unseen editors, 4,800 · 95% CI"),
    )
    vals, cis = [[], [], []], [[], [], []]
    for key, block, _, lab in LOC_MODELS:
        r = pick(t2, key, block)
        for g, (kv, kc) in enumerate(keys):
            val = num(r[kv])
            lo, hi = ci(r[kc]) if r[kc] else (val, val)
            vals[g].append(val)
            cis[g].append((lo, hi))
            v.add(
                f"{lab} | {groups[g]}",
                val,
                lo if r[kc] else "",
                hi if r[kc] else "",
                source="results/tables/t2_localization.md",
                sha=sha256(t2p),
            )
    _bars(
        ax[1],
        groups,
        LOC_MODELS,
        vals,
        cis,
        [style.MODEL_COLOURS[m] for *_, m, _ in LOC_MODELS],
        [None, "....", "xxxx", None, "////"],
        [lab for *_, lab in LOC_MODELS],
    )
    ax[1].set(ylabel="Pooled edited-pixel IoU", ylim=(0, 0.6))
    ax[1].legend(frameon=False, fontsize=6.5, loc=UPPER_RIGHT, ncol=2)
    for a, letter in zip(ax, "ab", strict=True):
        style.panel_label(a, letter)
        a.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.5)
    png = style.save(fig, Path(out) / "sota_bars.pdf")
    plt.close(fig)
    return [png, v.write(out)]


# ----------------------------------------------------------------------------- efficiency
EFF_ROWS = (
    (UNIFIED, "unified", "EviGround"),
    ("NPR", "NPR", "NPR"),
    ("AIDE", "AIDE", "AIDE"),
    ("TruFor", "TruFor", "TruFor (512 x 512)"),
)
EFF_COLS = (
    ("GFLOPs per image", "GFLOPs per image (log scale)"),
    ("Images / s", "Images per second, L4 (log scale)"),
    ("Trainable (M)", "Trained parameters, M (log scale)"),
)


def efficiency_bars(tables: Path, out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    v = Values("efficiency_bars")
    p = Path(tables) / "t7_efficiency.md"
    rows = read_md_table(p)
    fig, ax = plt.subplots(1, 3, figsize=style.figsize("double", 40), sharey=True)
    labels = [lab for *_, lab in EFF_ROWS]
    for a, (colname, xlabel) in zip(ax, EFF_COLS, strict=True):
        vals = [num(pick(rows, key)[colname]) for key, _, _ in EFF_ROWS]
        a.barh(
            range(len(vals)),
            vals,
            color=[style.MODEL_COLOURS[m] for _, m, _ in EFF_ROWS],
            height=0.62,
        )
        for i, x in enumerate(vals):
            a.text(x * 1.08, i, f"{x:g}", va="center", fontsize=6.5)
            v.add(
                f"{labels[i]} | {colname}",
                x,
                source="results/tables/t7_efficiency.md",
                sha=sha256(p),
            )
        a.set_xscale("log")
        a.set_xlim(min(vals) / 2, max(vals) * 6)
        a.set_xlabel(xlabel)
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(range(len(labels)), labels)
    ax[0].invert_yaxis()
    for a, letter in zip(ax, "abc", strict=True):
        style.panel_label(a, letter, dx=-0.08)
    fig.tight_layout(w_pad=1.0)
    png = style.save(fig, Path(out) / "efficiency_bars.pdf")
    plt.close(fig)
    return [png, v.write(out)]


# ----------------------------------------------------------------------------- per-class tables
CM_BLOCKS = (
    ("det", ("real", "generated"), "Detection-protocol model, P1 (two classes)"),
    ("uni", ("real", "generated", "edited"), "Unified model, P1 real/generated + P2 edited"),
    ("p3b", ("real", "generated", "edited"), "Unified model, SID-Set P3b"),
)


def per_class(counts: Mapping[tuple[str, str], int], classes: Sequence[str]) -> dict:
    """Precision, recall and F1 per true class from confusion counts (true -> predicted), with
    pooled accuracy and the macro means. A class never predicted has no precision (raises)."""
    out = {}
    for c in classes:
        tp = counts[(c, c)]
        pred = sum(counts[(t, c)] for t in classes)
        true = sum(counts[(c, q)] for q in classes)
        prec, rec = tp / pred, tp / true
        out[c] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec), "n": true}
    n = sum(v["n"] for v in out.values())
    out["_accuracy"] = sum(counts[(c, c)] for c in classes) / n
    out["_n"] = n
    for k in ("precision", "recall", "f1"):
        out[f"_macro_{k}"] = sum(out[c][k] for c in classes) / len(classes)
    return out


def _tex_escape(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def per_class_tables(confusion_csv: Path, seeds_csv: Path, logs: Path, out: Path) -> list[Path]:
    """``t10_per_class`` (per-class precision, recall and F1 from the committed confusion counts,
    with the validation AUC of the selected epoch) and ``t10b_seeds`` (P1 mean accuracy of the
    three detection-protocol seeds, mean and sample SD). Markdown and LaTeX, like pubrender."""
    rows = list(csv.DictReader(open(confusion_csv, newline="")))
    cm_sha = sha256(confusion_csv)
    counts: dict[str, dict[tuple[str, str], int]] = {}
    for r in rows:
        name, _, rest = r["label"].partition("_")
        if "->" in rest:
            t, q = rest.split("->")
            counts.setdefault(name, {})[(t, q)] = int(float(r["value"]))
    md = [
        "### Per-class precision, recall and F1 (seed 42)",
        "",
        "From the confusion counts behind the confusion-matrix figure "
        f"(results/figures/confusion_values.csv, sha256 {cm_sha[:12]}): the final three-class "
        "decision rule at threshold 0.5 (P1: the raw files). Pooled over images under the "
        "three-class rule, so the P1 accuracy here is not the detection table's, which thresholds "
        "1 − p_real at 0.5 per image and averages over the eight generators. Validation AUC: the "
        "in-domain validation "
        "split at the selected epoch (training logs). Descriptive; no tests.",
        "",
        "| Model / set | Class | Precision | Recall | F1 | Images |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    tex = [
        r"% generated by tools/make_v3_figures.py from results/figures/confusion_values.csv; "
        "do not edit",
        TABLE_BEGIN,
        CENTERING,
        r"\caption{Per-class precision, recall and F1 of EviGround (seed 42), computed from the "
        r"confusion counts of Fig.~\ref{fig:confusion} under the final decision rule at "
        r"threshold 0.5 (P1: the raw files). Accuracy is pooled over images under the three-class "
        r"rule, so on P1 it differs from the main text's detection table, which thresholds "
        r"$1-p_{\mathrm{real}}$ at 0.5 per image and averages over the eight generators. "
        r"Validation AUC: in-domain "
        r"validation split at the selected epoch (training log). Descriptive.}",
        r"\label{tab:t10_per_class}",
        SMALL,
        r"\begin{tabular}{@{}llrrrr@{}}",
        TOPRULE,
        r"Model / set & Class & {Precision} & {Recall} & {F1} & {Images} \\",
        MIDRULE,
    ]
    for name, classes, title in CM_BLOCKS:
        m = per_class(counts[name], classes)
        md.append(f"| *{title}* | | | | | |")
        tex.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{_tex_escape(title)}}}}} \\")
        for c in classes:
            v = m[c]
            md.append(
                f"| | {c} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['n']:,} |"
            )
            tex.append(
                rf" & {c} & {v['precision']:.3f} & {v['recall']:.3f} & {v['f1']:.3f} "
                rf"& {v['n']:,} \\"
            )
        md.append(
            f"| | macro mean | {m['_macro_precision']:.3f} | {m['_macro_recall']:.3f} "
            f"| {m['_macro_f1']:.3f} | {m['_n']:,} |"
        )
        md.append(f"| | accuracy (pooled) | | | {m['_accuracy']:.3f} | {m['_n']:,} |")
        tex.append(
            rf" & macro mean & {m['_macro_precision']:.3f} & {m['_macro_recall']:.3f} "
            rf"& {m['_macro_f1']:.3f} & {m['_n']:,} \\"
        )
        tex.append(rf" & accuracy (pooled) & & & {m['_accuracy']:.3f} & {m['_n']:,} \\")
    logrows = {k: read_log(Path(logs) / f) for k, f in LOGS.items()}
    auc = {}
    for k, key in (("detection", "val_det_auc"), ("unified", "val_macro_auc")):
        r = logrows[k]
        best = int(r[-1]["best_epoch"])
        auc[k] = (float(r[best][key]), best + 1)
    md.extend(
        [
            "| *Validation AUC at the selected epoch (in-domain)* | | | | | |",
            f"| Detection-protocol model | real vs generated, epoch {auc['detection'][1]} | | | "
            f"{auc['detection'][0]:.4f} | |",
            f"| Unified model | macro over 3 classes, epoch {auc['unified'][1]} | | | "
            f"{auc['unified'][0]:.4f} | |",
        ]
    )
    tex += [
        MIDRULE,
        r"\multicolumn{6}{@{}l}{\emph{Validation AUC at the selected epoch (in-domain)}} \\",
        rf"Detection-protocol & real vs generated, epoch {auc['detection'][1]} & & & "
        rf"{auc['detection'][0]:.4f} & \\",
        rf"Unified & macro, 3 classes, epoch {auc['unified'][1]} & & & "
        rf"{auc['unified'][0]:.4f} & \\",
        BOTTOMRULE,
        TABULAR_END,
        TABLE_END,
    ]
    (Path(out) / "t10_per_class.md").write_text("\n".join(md) + "\n")
    (Path(out) / "t10_per_class.tex").write_text("\n".join(tex) + "\n")

    seeds = list(csv.DictReader(open(seeds_csv, newline="")))
    s_sha = sha256(seeds_csv)
    val: dict[tuple[str, str, str], float] = {}
    for r in seeds:
        val[(r["row"], r["version"], r["metric"])] = float(r["value"])
    md = [
        "### P1 mean accuracy over three seeds (detection-protocol model)",
        "",
        f"From runs/report/tables/detection_seeds.csv (sha256 {s_sha[:12]}): mean accuracy over "
        "the eight generators with its 95% bootstrap CI per seed; mean and sample SD over the "
        "seeds. Descriptive.",
        "",
        "| Seed | P1 raw · Mean acc. | P1 raw · 95% CI | P1 harmonized · Mean acc. "
        "| P1 harmonized · 95% CI |",
        "| :--- | ---: | :---: | ---: | :---: |",
    ]
    tex = [
        r"% generated by tools/make_v3_figures.py from runs/report/tables/detection_seeds.csv; "
        "do not edit",
        TABLE_BEGIN,
        CENTERING,
        r"\caption{P1 mean accuracy of the detection-protocol model for each training seed, "
        r"with 95\% bootstrap intervals (10,000 resamples), and the mean $\pm$ sample standard "
        r"deviation over the three seeds. Descriptive.}",
        r"\label{tab:t10b_seeds}",
        SMALL,
        r"\begin{tabular}{@{}lcccc@{}}",
        TOPRULE,
        r"Seed & P1 raw & 95\% CI & P1 harmonized & 95\% CI \\",
        MIDRULE,
    ]
    for seed in (42, 123, 2026):
        row = f"P1 detection seed {seed}"
        cells = []
        for ver in ("raw", "harmonized"):
            e = val[(row, ver, "mean_acc_estimate")]
            lo, hi = val[(row, ver, "mean_acc_lo")], val[(row, ver, "mean_acc_hi")]
            cells.append((e, lo, hi))
        md.append(
            f"| {seed} | "
            + " | ".join(f"{e:.3f} | [{lo:.3f}, {hi:.3f}]" for e, lo, hi in cells)
            + " |"
        )
        tex.append(
            f"{seed} & "
            + " & ".join(f"{e:.3f} & [{lo:.3f}, {hi:.3f}]" for e, lo, hi in cells)
            + r" \\"
        )
    agg = "P1 detection seeds 42/123/2026"
    ms = [
        (val[(agg, v, "mean_acc_mean")], val[(agg, v, "mean_acc_std")])
        for v in ("raw", "harmonized")
    ]
    md.append(
        "| Mean ± SD | "
        + " | ".join(f"{m:.3f} ± {sd:.3f} | " for m, sd in ms).rstrip(" |")
        + " | |"
    )
    tex += [
        MIDRULE,
        "Mean $\\pm$ SD & "
        + " & ".join(f"{m:.3f} $\\pm$ {sd:.3f} & " for m, sd in ms).rstrip("& ")
        + r" & \\",
        BOTTOMRULE,
        TABULAR_END,
        TABLE_END,
    ]
    (Path(out) / "t10b_seeds.md").write_text("\n".join(md) + "\n")
    (Path(out) / "t10b_seeds.tex").write_text("\n".join(tex) + "\n")
    return [
        Path(out) / f
        for f in ("t10_per_class.md", "t10_per_class.tex", "t10b_seeds.md", "t10b_seeds.tex")
    ]


# ----------------------------------------------------------------------------- environment
ENV_FIELDS = (
    ("Run folder", lambda d: Path(d["run_dir"]).name),
    ("Code commit", lambda d: d["session"]["git_commit"]),
    ("GPU", lambda d: d["session"]["gpu_name"]),
    ("GPU memory (GB)", lambda d: d["session"]["gpu_mem_gb"]),
    ("Python", lambda d: d["session"]["python"]),
    ("PyTorch", lambda d: d["session"]["torch"]),
    ("Platform", lambda d: d["session"]["platform"]),
    ("Training steps", lambda d: d["summary"]["global_step"]),
    ("Training time (min)", lambda d: d["summary"]["session_training_minutes"]),
    ("GPU hours", lambda d: d["compute_run"]["gpu_hours"]),
    ("Session compute units (CU)", lambda d: d["this_session"]["compute_units"]),
)


def environment_table(unified_json: Path, detection_json: Path, out: Path) -> list[Path]:
    """``t11_environment``: the session records of the two seed-42 training runs (Drive
    ``runs/health/``), one column per model. The records hold no CPU model and no RAM."""
    import json

    cols = []
    for name, path in (("Unified", unified_json), ("Detection protocol", detection_json)):
        d = json.loads(Path(path).read_text())
        cols.append((name, [f(d) for _, f in ENV_FIELDS], Path(path).name, sha256(path)))
    md = [
        "### Computing environment of the seed-42 training runs",
        "",
        "From the session records "
        + "; ".join(f"{c[2]} (sha256 {c[3][:12]})" for c in cols)
        + ". The records hold no CPU model and no RAM figure.",
        "",
        "| Item | " + " | ".join(c[0] for c in cols) + " |",
        "| :--- | " + " | ".join(":---" for _ in cols) + " |",
    ]
    tex = [
        "% generated by tools/make_v3_figures.py from the seed-42 session records; do not edit",
        TABLE_BEGIN,
        CENTERING,
        r"\caption{Computing environment of the two seed-42 training runs, from their session "
        r"records. The records hold no CPU model and no RAM figure; session compute units cover "
        r"the whole notebook session, GPU hours the training run.}",
        r"\label{tab:t11_environment}",
        SMALL,
        r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{4.2cm}>{\raggedright\arraybackslash}p{4.2cm}@{}}",
        TOPRULE,
        "Item & " + " & ".join(c[0] for c in cols) + r" \\",
        MIDRULE,
    ]
    for i, (label, _) in enumerate(ENV_FIELDS):
        vals = [str(c[1][i]) for c in cols]
        md.append(f"| {label} | " + " | ".join(vals) + " |")
        tex.append(_tex_escape(label) + " & " + " & ".join(_tex_escape(v) for v in vals) + r" \\")
    tex += [BOTTOMRULE, TABULAR_END, r"\end{table}"]
    (Path(out) / "t11_environment.md").write_text("\n".join(md) + "\n")
    (Path(out) / "t11_environment.tex").write_text("\n".join(tex) + "\n")
    return [Path(out) / "t11_environment.md", Path(out) / "t11_environment.tex"]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--tables", type=Path, default=ROOT / "results" / "tables")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "figures")
    ap.add_argument(
        "--seeds", type=Path, required=True, help="runs/report/tables/detection_seeds.csv"
    )
    ap.add_argument("--health-unified", type=Path, help="cp4_fix_training_health_unified_seed42")
    ap.add_argument("--health-detection", type=Path, help="cp3_training_health_detection_seed42")
    a = ap.parse_args(argv)
    roots = (ROOT, Path.cwd())
    a.logs, a.seeds = checked_path(a.logs, roots), checked_path(a.seeds, roots)
    a.tables, a.out = checked_path(a.tables, (ROOT,)), checked_path(a.out, (ROOT,))
    style.apply_style()
    a.out.mkdir(parents=True, exist_ok=True)
    made = training_curves(a.logs, a.out) + sota_bars(a.tables, a.out)
    made += efficiency_bars(a.tables, a.out)
    made += per_class_tables(a.out / "confusion_values.csv", a.seeds, a.logs, a.tables)
    if a.health_unified and a.health_detection:
        hu = checked_path(a.health_unified, roots)
        hd = checked_path(a.health_detection, roots)
        made += environment_table(hu, hd, a.tables)
    for m in made:
        print(m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
