"""Bootstrap CIs the tables lacked, on CPU, from per-image run files (Dhanush, 26 Dec 2026).

No model is run. The statistics are reporting.stats.bootstrap_ci (percentile, 10,000 resamples,
seed 42): image unit, or BR-Gen source image for P3, as everywhere else. SIDA-7B's P2 / P3 pixel
counts come from reporting.r3._head_counts, which checks each CSV against its R3 block; every
point value must equal the tables' value, else this script stops. P3b pooled IoU is not here: its
per-image files store area shares without pixel counts.

    python tools/extra_cis.py <dir with the per-image files> <out csv> <dir with notebook 20 tables>
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from eviground.eval import phasec  # noqa: E402
from reporting import r3, registry, stats  # noqa: E402

VERSION = "CPU bootstrap from per-image files (tools/extra_cis.py); 10,000 resamples, seed 42"
HEADS = {"sida": "mask always", "sida_gated": "gated"}


def _rows(p: Path) -> list[dict[str, str]]:
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def _block(p: Path) -> dict:
    return {"file": p.name, "data": json.loads(p.read_text())}


def _iou_ci(counts, clusters):
    st = stats.pooled_pixel(*([c[i] for c in counts] for i in range(3)), "iou")
    return stats.bootstrap_ci(st, len(counts), clusters=clusters)


def _class_ci(recs, metric):
    def st(idx):
        return phasec.p3b_summary([recs[i] for i in idx])[metric]

    return stats.bootstrap_ci(st, len(recs))


def sida_localization(d: Path) -> list[tuple]:
    out = []
    for kind, ours_csv in (
        ("p2", "rescore_counts_s42_p2.csv"),
        ("p3", "rescore_counts_s42_p3.csv"),
    ):
        by = {r["uid"]: r for r in _rows(d / ours_csv)}
        heads = {h: _rows(d / f"r3_{kind}_{h}_counts.csv") for h in HEADS}
        uids = [r["uid"] for r in heads["sida"]]
        counts = r3._head_counts(kind, _block(d / f"block_r3_{kind}.json"), heads, by, uids)
        if registry.is_pending(counts):
            raise SystemExit(f"STOP: {counts['why']}")
        parts = (
            {"p2": uids}
            if kind == "p2"
            else {"p3": uids, "p3u": [u for u in uids if by[u]["method"] != r3.SEEN_EDITOR]}
        )
        for part, us in parts.items():
            label = r3.part_label(part, len(us), False)
            clusters = [by[u]["cluster"] for u in us] if kind == "p3" else None
            for head, reading in HEADS.items():
                ci = _iou_ci([counts[head][u] for u in us], clusters)
                src = f"r3_{kind}_{head}_counts.csv"
                out.append((f"{label}: {reading}", "sida_iou_edited", ci, d / src))
    return out


def p3b_classes(d: Path) -> list[tuple]:
    out = []
    for name, f in (
        ("ours", "p3b_unified_postfreeze_seed42.csv"),
        ("sida", "r3_p3b_sida_counts.csv"),
    ):
        recs = [{"label": r["label"], "label_pred": r["label_pred"]} for r in _rows(d / f)]
        for m in ("acc", "macro_f1"):
            out.append((f"P3b {name}", m, _class_ci(recs, m), d / f))
    return out


EXPECT = {  # (table, row, metric) each new point must equal
    ("P3b ours", "acc"): ("p3b_postfreeze", "3-class", "acc"),
    ("P3b ours", "macro_f1"): ("p3b_postfreeze", "3-class", "macro_f1"),
    ("P3b sida", "acc"): ("r3_sida", "P3b SID-Set, SIDA-7B", "acc"),
    ("P3b sida", "macro_f1"): ("r3_sida", "P3b SID-Set, SIDA-7B", "macro_f1"),
}


def _expected(tables: Path, row: str, metric: str) -> float:
    t, r, m = EXPECT.get((row, metric), ("r3_sida", row, metric))
    hits = [x for x in _rows(tables / f"{t}.csv") if x["row"] == r and x["metric"] == m]
    if len(hits) != 1:
        raise SystemExit(f"STOP: {t} / {r} / {m}: {len(hits)} rows")
    return float(hits[0]["value"])


def main(d: Path, out: Path, tables: Path) -> None:
    rows = []
    for row, metric, ci, src in sida_localization(d) + p3b_classes(d):
        ref = _expected(tables, row, metric)
        if abs(ci["estimate"] - ref) > r3.REBUILD_TOL:
            raise SystemExit(f"STOP: {row} {metric}: {ci['estimate']} vs the table's {ref}")
        sha = registry.sha256(src)
        for k, v in (("lo", ci["lo"]), ("hi", ci["hi"])):
            rows.append(
                {
                    "table": "extra_cis",
                    "row": row,
                    "metric": f"{metric}_ci_{k}",
                    "value": repr(v),
                    "split": "test",
                    "version": VERSION,
                    "hardware": "CPU",
                    "source": src.name,
                    "key": f"{metric} (unit: {ci['unit']})",
                    "sha256": sha,
                }
            )
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
