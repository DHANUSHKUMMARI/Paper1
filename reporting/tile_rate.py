"""False-"edited" rate on SID-Set by tile count (post hoc; ANALYSIS_PLAN amendment of 30 Dec 2026,
item 6).

From the per-image records of the post-freeze P3b run (notebook 17d): true label, predicted
label and number of tiles. For real and fully synthetic images, the share called edited, by
tile-count bin and by exact tile count, with Wilson 95% intervals. No aggregation rule is chosen
here: per-tile scores were not saved, so an alternative to the maximum over tiles needs a
validation run.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

BINS = ((1, 1), (2, 4), (5, 8), (9, 16), (17, None))  # inclusive; None = no upper end
# the pre-specified bins of `eval.locdiag.tile_bin` (CP3 and notebook 17's `false_edited_real`)
PRESPECIFIED_BINS = ((1, 1), (2, 4), (5, 9), (10, 16), (17, None))
CLASSES = ("real", "generated")
Z = 1.959963984540054  # two-sided 95%


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float] | None:
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def bin_label(lo: int, hi: int | None) -> str:
    if hi == lo:
        return f"{lo}"
    return f"{lo} or more" if hi is None else f"{lo}-{hi}"


def _in_bin(t: int, lo: int, hi: int | None) -> bool:
    return t >= lo and (hi is None or t <= hi)


def _rate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    k = sum(r["label_pred"] == "edited" for r in rows)
    ci = wilson(k, n)
    return {"images": n, "called_edited": k, "rate": k / n if n else None,
            "ci": list(ci) if ci else None}  # fmt: skip


def table(
    rows: Sequence[Mapping[str, Any]], bins: Sequence[tuple[int, int | None]] = BINS
) -> dict[str, Any]:
    """Per class: all images, each bin and each exact tile count."""
    out: dict[str, Any] = {}
    for cls in CLASSES:
        rs = [r for r in rows if r["label"] == cls]
        tiles = sorted({int(r["tiles"]) for r in rs})
        out[cls] = {
            "all": _rate(rs),
            "bins": {
                bin_label(lo, hi): _rate([r for r in rs if _in_bin(int(r["tiles"]), lo, hi)])
                for lo, hi in bins
            },
            "exact": {str(t): _rate([r for r in rs if int(r["tiles"]) == t]) for t in tiles},
        }
    return out


def from_block(block: Mapping[str, Any]) -> dict[str, Any]:
    """GenImage real images from notebook 17's stored ``false_edited_real`` table (follow-up
    amendment of 30 Dec 2026, item 1). Notebook 17 appends a copy of every raw real record as a
    "harmonized" record with the same prediction and tile count, so the stored counts are twice the
    raw-real counts and the rates are the raw-real rates. Returns halved counts with Wilson CIs."""
    fe = block["false_edited_real"]
    out: dict[str, Any] = {}
    for name, b in [("all", fe), *fe["by_tiles"].items()]:
        n2, k2 = b["images"], round(b["rate"] * b["images"])
        if n2 % 2 or k2 % 2:
            raise ValueError(f"{name}: stored counts {k2}/{n2} are not doubled raw-real counts")
        n, k = n2 // 2, k2 // 2
        ci = wilson(k, n)
        out[name] = {"images": n, "called_edited": k, "rate": k / n if n else None,
                     "ci": list(ci) if ci else None}  # fmt: skip
    return out


def read_rows(path: Path) -> list[dict[str, Any]]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        if r.get("tiles") in ("", None):
            raise ValueError(f"{path.name}: a row has no tile count ({r.get('uid')})")
    return rows


def plot(res: Mapping[str, Any], out: Path) -> None:  # pragma: no cover - drawing only
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.69, 3.0))
    tiles = sorted({int(t) for cls in CLASSES for t in res[cls]["exact"]})
    marks = {
        "real": ("o", "#0072B2", "real", -0.12),
        "generated": ("s", "#D55E00", "fully synthetic", 0.12),
    }
    for cls, (mk, col, lab, off) in marks.items():
        ex = res[cls]["exact"]
        xs = [k for k, t in enumerate(tiles) if str(t) in ex]
        vals = [ex[str(tiles[k])] for k in xs]
        ys = [v["rate"] for v in vals]
        err = [[v["rate"] - v["ci"][0] for v in vals], [v["ci"][1] - v["rate"] for v in vals]]
        ax.errorbar(
            [x + off for x in xs], ys, yerr=err, fmt=mk, color=col, capsize=3, ms=6, label=lab
        )
        for x, v in zip(xs, vals, strict=True):
            ax.annotate(f"{v['called_edited']}/{v['images']:,}", (x + off, v["ci"][1]), fontsize=8,
                        xytext=(0, 3), ha="center", textcoords="offset points")  # fmt: skip
    ax.set_xticks(range(len(tiles)), [str(t) for t in tiles])
    ax.set_xlim(-0.6, len(tiles) - 0.4)
    ax.set_xlabel("Tiles per image (each observed count)", fontsize=8)
    ax.set_ylabel("Share called edited (95% Wilson CI)", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m reporting.tile_rate --runs "<Drive>/Paper 1/runs"`` writes
    ``review_stage1/tile_rate_seed42.json`` and its plot under the runs folder."""
    import argparse
    import hashlib
    import json

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    src = a.runs / "phase_c" / "p3b_unified_postfreeze_seed42.csv"
    rows = read_rows(src)
    res = table(rows)
    pre = table(rows, PRESPECIFIED_BINS)  # follow-up amendment: the pre-specified bins as well
    res["prespecified_bins"] = {cls: pre[cls]["bins"] for cls in CLASSES}
    res["input"] = {"file": src.name, "rows": len(rows),
                    "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}  # fmt: skip
    out = a.out or a.runs / "review_stage1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tile_rate_seed42.json").write_text(json.dumps(res, indent=1))
    plot(res, out / "tile_rate_seed42.png")
    print(f"wrote {out} | real called edited {res['real']['all']['called_edited']} / "
          f"{res['real']['all']['images']}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
