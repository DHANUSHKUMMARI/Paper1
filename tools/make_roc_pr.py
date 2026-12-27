"""ROC and precision-recall curves, AUC-ROC, average precision and EER on P1 (manuscript v3).

Post hoc and descriptive (27 Dec 2026): no test and no threshold change; accuracy stays at the
fixed 0.5 threshold. Reads the per-image P1 files written in Phase C (``runs/phase_c/
p1_detection_seed42.csv`` and ``p1_unified_s42_seed42.csv``; columns ``head``, ``version``,
``label``, ``p_real``), scores an image as ``1 - p_real`` like ``reporting/phase_c_stats.p1_rows``
and writes ``roc_pr.{pdf,svg,png}`` with ``roc_pr_values.csv`` (one row per summary number plus
the curve points, each with the input's SHA-256). CPU only: run it in Colab after mounting Drive
(the detection file is 11.5 MB, above the 10 MB limit of the Drive connector used for review).

Usage::

    python tools/make_roc_pr.py --phase-c "/content/drive/MyDrive/Paper 1/runs/phase_c" \
        --out "/content/drive/MyDrive/Paper 1/runs/figures/v3"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# model -> (per-image file, value of its "head" column), as reporting/phase_c_stats.P1_FILES
FILES = {
    "detection": ("p1_detection_seed42.csv", "detection"),
    "unified": ("p1_unified_s42_seed42.csv", "unified_s42"),
}
FIGURES = ("roc_pr",)  # repo_audit.RESULTS_FIGURES


def checked_path(path: Path, roots: Sequence[Path]) -> Path:
    """``path`` resolved (symlinks and ``..`` removed); refused unless it lies inside one of
    ``roots``, so a command-line argument cannot make the tool read or write elsewhere."""
    real = os.path.realpath(path)
    for root in roots:
        top = os.path.realpath(root)
        if real == top or real.startswith(top + os.sep):
            return Path(real)
    raise SystemExit(f"{path}: outside the allowed folders {[str(r) for r in roots]}")


LABELS = {"detection": "EviGround (detection protocol)", "unified": "EviGround (unified)"}


def roc(score: np.ndarray, positive: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """False- and true-positive rates over every distinct threshold (descending), starting at
    (0, 0); ties share one point. Returns ``fpr, tpr, thresholds``."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    order = np.argsort(-score, kind="mergesort")
    s, y = score[order], positive[order]
    last = np.r_[np.flatnonzero(np.diff(s)), s.size - 1]  # last index of each distinct score
    tp, fp = np.cumsum(y)[last], np.cumsum(~y)[last]
    p, n = int(y.sum()), int((~y).sum())
    if p == 0 or n == 0:
        raise ValueError("ROC needs both classes")
    return np.r_[0.0, fp / n], np.r_[0.0, tp / p], np.r_[np.inf, s[last]]


def auc(x: np.ndarray, y: np.ndarray) -> float:
    """Trapezoidal area under ``y(x)``."""
    return float(np.trapezoid(y, x))


def average_precision(
    score: np.ndarray, positive: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Step-wise average precision, sum over thresholds of (R_k - R_{k-1}) P_k, with the
    precision-recall points. Returns ``ap, recall, precision``."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    order = np.argsort(-score, kind="mergesort")
    s, y = score[order], positive[order]
    last = np.r_[np.flatnonzero(np.diff(s)), s.size - 1]
    tp = np.cumsum(y)[last]
    k = last + 1
    precision, recall = tp / k, tp / int(y.sum())
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    return ap, recall, precision


def eer(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Equal error rate: the point where FPR = 1 - TPR, linearly interpolated on the ROC."""
    fnr = 1 - tpr
    d = fpr - fnr  # rises from -1 to +1 along the curve
    i = int(np.flatnonzero(d >= 0)[0])
    if i == 0 or d[i] == 0:
        return float(fpr[i])
    t = -d[i - 1] / (d[i] - d[i - 1])
    return float(fpr[i - 1] + t * (fpr[i] - fpr[i - 1]))


def p1_scores(rows: Sequence[Mapping[str, str]], head: str, version: str):
    sel = [r for r in rows if r["head"] == head and r["version"] == version]
    if not sel:
        raise KeyError(f"no rows for head={head!r} version={version!r}")
    positive = np.array([r["label"] == "generated" for r in sel])
    score = 1 - np.array([float(r["p_real"]) for r in sel])
    return score, positive


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase-c", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    roots = (ROOT, Path.cwd(), Path("/content/drive"))
    a.phase_c, a.out = checked_path(a.phase_c, roots), checked_path(a.out, roots)
    from eviground import plot_style as style

    style.apply_style()
    import matplotlib.pyplot as plt

    a.out.mkdir(parents=True, exist_ok=True)
    out_rows = []
    fig, ax = plt.subplots(1, 2, figsize=style.figsize("double", 70))
    for model, (fname, head) in FILES.items():
        path = a.phase_c / fname
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        for version, ls in (("raw", "-"), ("harmonized", "--")):
            score, pos = p1_scores(rows, head, version)
            fpr, tpr, _ = roc(score, pos)
            a_roc, e = auc(fpr, tpr), eer(fpr, tpr)
            ap_, rec, prec = average_precision(score, pos)
            lab = f"{LABELS[model]}, {version}"
            src = f"runs/phase_c/{fname}"
            for k, val in (
                ("auc_roc", a_roc),
                ("average_precision", ap_),
                ("eer", e),
                ("images", score.size),
                ("generated", int(pos.sum())),
            ):
                out_rows.append(["roc_pr", f"{lab} | {k}", val, src, sha])
            idx = np.unique(np.linspace(0, fpr.size - 1, 400).astype(int))
            for i in idx:
                pt = f"{fpr[i]:.6f};{tpr[i]:.6f}"
                out_rows.append(["roc_pr", f"{lab} | roc_point", pt, src, sha])
            kw = {"color": style.MODEL_COLOURS[model], "ls": ls, "lw": 1.2}
            ax[0].plot(fpr, tpr, label=f"{lab} (AUC {a_roc:.3f}, EER {e:.3f})", **kw)
            ax[1].plot(rec, prec, label=f"{lab} (AP {ap_:.3f})", **kw)
    ax[0].plot([0, 1], [0, 1], color=style.PALETTE["grey"], lw=0.6, ls=":")
    ax[0].set(
        xlabel="False-positive rate (real called generated)",
        ylabel="True-positive rate (generated called generated)",
    )
    ax[1].set(xlabel="Recall (generated)", ylabel="Precision (generated)", ylim=(0.45, 1.01))
    for x, letter in zip(ax, "ab", strict=True):
        x.legend(frameon=False, fontsize=6, loc="lower right")
        style.panel_label(x, letter)
    fig.tight_layout(w_pad=1.5)
    print(style.save(fig, a.out / "roc_pr.pdf"))
    with open(a.out / "roc_pr_values.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "label", "value", "source", "sha256"])
        w.writerows(out_rows)
    for r in out_rows:
        if not r[1].endswith("roc_point"):
            print(r[1], r[2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
