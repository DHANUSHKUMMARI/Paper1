"""Two CPU checks asked for by the v4 manuscript review of 27 Dec 2026 (no model is run).

1. Label definition (review item A0). The DiffSeg30k paper (arXiv 2511.19111v3, "Annotations")
   keeps the generator's label on every unedited pixel of an AI-generated base, so in its binary
   task such an image is positive everywhere. We read an AI base as background
   (``eviground.data.diffseg_mask``). From the saved per-image P2 counts this rescores ours and
   DeepLab v3+ on the 1,948 images under both labels, and a what-if: the measured real-base
   counts plus every AI-base pixel marked (what a model trained on the DiffSeg30k label is asked
   to do).
2. P3 by source (review item A5; RESEARCH_SPEC P3 row). DiffSeg30k's COCO bases carry no ids, so
   a COCO overlap with BR-Gen's COCO sources cannot be ruled out by id; P3 is reported per source
   and on ImageNet + Places alone (unseen editors), with the BR-Gen source image as bootstrap
   cluster, for every localizer whose per-image file exists.

Every point value is checked against its run record (block JSON) and the script stops on a
mismatch. Statistics: ``reporting.stats`` (percentile bootstrap, 10,000 resamples, seed 42).

    python tools/review_checks.py --inputs <folder with the files below> [--out results/tables]

Inputs (read-only copies from Drive, runs/phase_c, runs/r2, runs/r3; hashes in the output):
``rescore_counts_s42_p2.csv``, ``r2_counts_deeplab_p2.csv``, ``cp4_dev_split.json``,
``rescore_counts_s42_p3.csv``, ``block_s42_p3.json``, ``r2_deeplab_p3.csv``,
``block_r2_deeplab_p3.json``, ``t1c_p3_trufor.csv``, ``block_t1c_trufor_p3.json``,
``r3_p3_sida_counts.csv``, ``r3_p3_sida_gated_counts.csv``, ``block_r3_p3.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from reporting import r3, stats  # noqa: E402

TOL = 2e-4  # counts rebuilt from rounded per-image shares (reporting.r3.REBUILD_TOL)
P2_REST = 1948
SOURCES = ("COCO", "ImageNet", "Places")
SEEN = r3.SEEN_EDITOR
DEEPLAB = "DeepLab v3+ (trained on our split)"
P3_FILES = (  # model, per-image file, its run record, head inside the record
    (DEEPLAB, "r2_deeplab_p3.csv", "block_r2_deeplab_p3.json", None),
    ("TruFor", "t1c_p3_trufor.csv", "block_t1c_trufor_p3.json", None),
    (
        "SIDA-7B, upper bound (told the image is tampered)",
        "r3_p3_sida_counts.csv",
        "block_r3_p3.json",
        "sida",
    ),
    (
        "SIDA-7B, gated by its verdict",
        "r3_p3_sida_gated_counts.csv",
        "block_r3_p3.json",
        "sida_gated",
    ),
)
LABEL_HEAD = (
    "| Model | Our label · IoU | 95% CI | Real bases | AI bases "
    "| DiffSeg30k label · IoU | 95% CI | AI bases | What-if: all AI-base pixels marked |"
)


def checked_path(path: Path, roots: Sequence[Path]) -> Path:
    """``path`` resolved, if it lies inside one of ``roots`` (no traversal outside them)."""
    real = os.path.realpath(path)
    for root in roots:
        top = os.path.realpath(root)
        if real == top or real.startswith(top + os.sep):
            return Path(real)
    raise SystemExit(f"STOP: {path} is outside {', '.join(str(r) for r in roots)}")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p: Path) -> list[dict[str, str]]:
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def pooled(counts: Sequence[tuple[int, int, int]]) -> float:
    tp = sum(c[0] for c in counts)
    fp = sum(c[1] for c in counts)
    fn = sum(c[2] for c in counts)
    return tp / (tp + fp + fn)


def ci(counts: Sequence[tuple[int, int, int]], clusters: Sequence[str] | None) -> dict:
    st = stats.pooled_pixel(*([c[i] for c in counts] for i in range(3)), "iou")
    return stats.bootstrap_ci(st, len(counts), clusters=clusters)


def paired(a: Sequence[tuple], b: Sequence[tuple], clusters: Sequence[str] | None) -> dict:
    sa = stats.pooled_pixel(*([c[i] for c in a] for i in range(3)), "iou")
    sb = stats.pooled_pixel(*([c[i] for c in b] for i in range(3)), "iou")
    return stats.paired_bootstrap_diff(sa, sb, len(a), clusters=clusters)


def expect(name: str, got: float, ref: float, tol: float) -> None:
    if abs(got - ref) > tol:
        raise SystemExit(f"STOP: {name} gives {got:.6f}, its record {ref:.6f}")


# ---- 1. label definition (P2) ------------------------------------------------------------------
def diffseg_label(r: Mapping[str, str]) -> tuple[int, int, int]:
    """TP / FP / FN of one image under the DiffSeg30k label: an AI base is positive everywhere."""
    tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
    if r["base_type"] != "ai":
        return tp, fp, fn
    pred = tp + fp
    return pred, 0, int(r["pixels"]) - pred


def all_marked(r: Mapping[str, str]) -> tuple[int, int, int]:
    """The what-if: real bases as measured, every AI-base pixel marked."""
    if r["base_type"] != "ai":
        return int(r["tp"]), int(r["fp"]), int(r["fn"])
    return int(r["pixels"]), 0, 0


def label_rows(inp: Path) -> list[dict]:
    dev = set(json.loads((inp / "cp4_dev_split.json").read_text())["dev_uids"])
    out = []
    expected = {
        "EviGround (unified, seed 42)": 0.5231,
        "DeepLab v3+ (trained on our split)": 0.4974,
    }
    for model, f in (
        ("EviGround (unified, seed 42)", "rescore_counts_s42_p2.csv"),
        ("DeepLab v3+ (trained on our split)", "r2_counts_deeplab_p2.csv"),
    ):
        rs = [r for r in rows(inp / f) if r["uid"] not in dev]
        if len(rs) != P2_REST:
            raise SystemExit(f"STOP: {f} has {len(rs)} images outside the dev list, not {P2_REST}")
        ours_label = [(int(r["tp"]), int(r["fp"]), int(r["fn"])) for r in rs]
        expect(f, pooled(ours_label), expected[model], 5e-5)
        real = [c for c, r in zip(ours_label, rs, strict=True) if r["base_type"] == "real"]
        ai = [c for c, r in zip(ours_label, rs, strict=True) if r["base_type"] == "ai"]
        theirs = [diffseg_label(r) for r in rs]
        theirs_ai = [diffseg_label(r) for r in rs if r["base_type"] == "ai"]
        px_ai = sum(int(r["pixels"]) for r in rs if r["base_type"] == "ai")
        px = sum(int(r["pixels"]) for r in rs)
        out.append(
            {
                "model": model,
                "file": f,
                "sha256": sha(inp / f),
                "real_n": len(real),
                "ai_n": len(ai),
                "ours_all": ci(ours_label, None),
                "ours_real": pooled(real),
                "ours_ai": pooled(ai),
                "theirs_all": ci(theirs, None),
                "theirs_ai": pooled(theirs_ai),
                "all_marked": pooled([all_marked(r) for r in rs]),
                "ai_pixel_share": px_ai / px,
            }
        )
    return out


# ---- 2. P3 by source ---------------------------------------------------------------------------
def p3_block_iou(block: Mapping, part: str, head: str | None = None) -> float:
    p3 = block["heads"][head]["p3"] if head else block["p3"]
    node = p3["by_source"][part] if part in SOURCES else p3[part]
    return float(node["iou_edited"])


def p3_heads(inp: Path) -> tuple[dict, dict, dict]:
    """Per model, per uid counts; and our rows by uid (pixels, method, source, cluster)."""
    ours = {r["uid"]: r for r in rows(inp / "rescore_counts_s42_p3.csv")}
    pixels = {u: r["pixels"] for u, r in ours.items()}
    heads = {
        "EviGround (unified, seed 42)": {
            u: (int(r["tp"]), int(r["fp"]), int(r["fn"])) for u, r in ours.items()
        }
    }
    blocks = {
        "EviGround (unified, seed 42)": (json.loads((inp / "block_s42_p3.json").read_text()), None)
    }
    for model, f, b, head in P3_FILES:
        rs = rows(inp / f)
        heads[model] = r3.counts_rebuilt(rs, {r["uid"]: pixels[r["uid"]] for r in rs})
        blocks[model] = (json.loads((inp / b).read_text()), head)
    return heads, ours, blocks


def p3_parts(ours: Mapping[str, Mapping[str, str]]) -> dict[str, list[str]]:
    unseen = [u for u, r in ours.items() if r["method"] != SEEN]
    parts = {s: [u for u in unseen if ours[u]["source"] == s] for s in SOURCES}
    parts["imagenet_places_unseen"] = [u for u in unseen if ours[u]["source"] != "COCO"]
    return parts


def source_rows(inp: Path) -> list[dict]:
    heads, ours, blocks = p3_heads(inp)
    parts = p3_parts(ours)
    base = "EviGround (unified, seed 42)"
    out = []
    for part, uids in parts.items():
        for model, c in heads.items():
            us = [u for u in uids if u in c]
            counts = [c[u] for u in us]
            block, head = blocks[model]
            expect(f"{model} {part}", pooled(counts), p3_block_iou(block, part, head), TOL)
            clusters = [ours[u]["cluster"] for u in us]
            row = {"part": part, "model": model, "images": len(us), "iou": ci(counts, clusters)}
            if model != base:
                row["diff"] = paired([heads[base][u] for u in us], counts, clusters)
            out.append(row)
    return out


# ---- 3. three-class error shares (review item A6) ---------------------------------------------
CONFUSION = REPO / "results" / "figures" / "confusion_values.csv"
SHARES = (  # (label, matrix prefix, true class, predicted class)
    ("P1 generated images called generated (unified model)", "uni", "generated", "generated"),
    ("P1 generated images called edited (unified model)", "uni", "generated", "edited"),
    ("P1 real images called edited (unified model)", "uni", "real", "edited"),
    ("SID-Set real images called edited (unified model)", "p3b", "real", "edited"),
)


def share_rows(path: Path = CONFUSION) -> tuple[list[dict], float, str]:
    vals = {r["label"]: float(r["value"]) for r in rows(path) if "->" in r["label"]}

    def n(prefix: str, true: str, pred: str) -> float:
        return vals[f"{prefix}_{true}->{pred}"]

    out = []
    for label, prefix, true, pred in SHARES:
        total = sum(n(prefix, true, q) for q in ("real", "generated", "edited"))
        out.append({"label": label, "count": n(prefix, true, pred), "total": total,
                    "share": n(prefix, true, pred) / total})  # fmt: skip
    correct = sum(n("uni", c, c) for c in ("real", "generated", "edited"))
    total = sum(n("uni", t, q) for t in ("real", "generated", "edited")
                for q in ("real", "generated", "edited"))  # fmt: skip
    # P1 real vs not-real under the three-class rule (generated or edited both count as not real)
    p1_ok = n("uni", "real", "real") + sum(
        n("uni", "generated", q) for q in ("generated", "edited")
    )
    p1_n = sum(
        n("uni", t, q) for t in ("real", "generated") for q in ("real", "generated", "edited")
    )
    out.append({"label": "P1 real-vs-not-real accuracy under the three-class rule (pooled)",
                "count": p1_ok, "total": p1_n, "share": p1_ok / p1_n})  # fmt: skip
    return out, correct / total, sha(path)


# ---- output ------------------------------------------------------------------------------------
def f3(x: float) -> str:
    return f"{x:.3f}"


def fci(d: Mapping) -> str:
    return f"[{d['lo']:.3f}, {d['hi']:.3f}]"


def fdiff(d: Mapping) -> str:
    def s(v: float) -> str:
        return f"{v:+.3f}"

    return f"{s(d['estimate'])} [{s(d['lo'])}, {s(d['hi'])}]"


SHORT = {  # model names as printed in the LaTeX tables (the Markdown keeps the full names)
    "EviGround (unified, seed 42)": "EviGround (unified, seed 42)",
    DEEPLAB: r"DeepLab v3+\textsuperscript{\dag}",
    "TruFor": "TruFor",
    "SIDA-7B, upper bound (told the image is tampered)": (
        r"SIDA-7B, upper bound\textsuperscript{\dag}"
    ),
    "SIDA-7B, gated by its verdict": r"SIDA-7B, gated\textsuperscript{\dag}",
}
DAGGER = (
    r"\textsuperscript{\dag}DeepLab v3+ trained on our split and SIDA-7B (upper bound: told the "
    r"image is tampered; gated: its own verdict) were added after the main results; "
    r"descriptive.\par"
)
PART_LABEL = {
    "COCO": "COCO sources, unseen editors (1,600)",
    "ImageNet": "ImageNet sources, unseen editors (1,600)",
    "Places": "Places sources, unseen editors (1,600)",
    "imagenet_places_unseen": "ImageNet + Places, unseen editors (3,200)",
}


def write(
    out: Path, lab: list[dict], src: list[dict], hashes: Mapping[str, str], shares: tuple
) -> None:
    md = [
        "### P2 under two label definitions (seed 42, 1,948 images)",
        "",
        "Pooled edited IoU on the 1,948 P2 images. Our label: only edited pixels are positive "
        "(an AI-generated base is read as background). DiffSeg30k label (arXiv 2511.19111v3, "
        "Annotations): every pixel of an AI-generated base is positive. What-if: the measured "
        "real-base counts plus every AI-base pixel marked. 95% image bootstrap CIs (10,000 "
        "resamples, seed 42). Post hoc (review of 27 Dec 2026); descriptive.",
        "",
        LABEL_HEAD,
        "| :--- | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for r in lab:
        md.append(
            f"| {r['model']} | {f3(r['ours_all']['estimate'])} | {fci(r['ours_all'])} | "
            f"{f3(r['ours_real'])} | {f3(r['ours_ai'])} | {f3(r['theirs_all']['estimate'])} | "
            f"{fci(r['theirs_all'])} | {f3(r['theirs_ai'])} | {f3(r['all_marked'])} |"
        )
    r0 = lab[0]
    md += [
        "",
        f"- Images: {r0['real_n']:,} real bases, {r0['ai_n']:,} AI-generated bases; AI bases "
        f"hold {r0['ai_pixel_share']:.3f} of all P2 pixels.",
        "- Published (DiffSeg30k paper, Table 4, Glide + Kolors held out, its own split and "
        "label): DeepLab v3+ 0.927, SegFormer 0.951 (mIoU, binary). Not comparable with the "
        "rows above; quoted with their source.",
        "",
    ]
    md += [
        "### P3 BR-Gen by source (seed 42)",
        "",
        "Pooled edited IoU with 95% bootstrap CIs (10,000 resamples, seed 42; the BR-Gen source "
        "image as cluster). Δ: ours − row, paired on the same images; descriptive. DiffSeg30k's "
        "COCO bases carry no ids, so a COCO overlap with BR-Gen's COCO sources cannot be ruled "
        "out (RESEARCH_SPEC, P3); ImageNet + Places with the four unseen editors is free of "
        "both. TruFor scores only images within its pixel limit. Post hoc presentation of "
        "pre-registered rows (review of 27 Dec 2026).",
        "",
        "| Part | Model | Images | IoU | 95% CI | Δ ours − row [95% CI] |",
        "| :--- | :--- | ---: | ---: | :---: | :---: |",
    ]
    for r in src:
        d = fdiff(r["diff"]) if "diff" in r else ""
        md.append(
            f"| {PART_LABEL[r['part']]} | {r['model']} | {r['images']:,} | "
            f"{f3(r['iou']['estimate'])} | {fci(r['iou'])} | {d} |"
        )
    srows, pooled_acc, csha = shares
    md += [
        "",
        "### Three-class decisions of the unified model (seed 42)",
        "",
        "Shares from the confusion counts of the final three-class rule at threshold 0.5 "
        f"(`results/figures/confusion_values.csv`, sha256 {csha}). P1: the raw files.",
        "",
        "| Share | Count | Of | Share |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for r in srows:
        md.append(f"| {r['label']} | {r['count']:,.0f} | {r['total']:,.0f} | {r['share']:.4f} |")
    md += ["", f"- Pooled three-class accuracy (P1 real and generated + P2 edited): "
           f"{pooled_acc:.3f}."]  # fmt: skip
    md += ["", "Inputs (sha256):"] + [f"- `{k}` {v}" for k, v in sorted(hashes.items())] + [""]
    (out / "t12_review_checks.md").write_text("\n".join(md), encoding="utf-8")
    write_label_tex(out, lab)
    tex = [
        r"% generated by tools/review_checks.py from saved per-image files; do not edit",
        r"\begin{table}",  # placement set by the manuscript (float package: H)
        r"\centering",
        r"\caption{P3 BR-Gen by image source (seed 42). Pooled edited IoU with 95\% bootstrap "
        r"CIs (10,000 resamples, seed 42; source image as cluster); $\Delta$: ours $-$ row on the "
        r"same images, descriptive. ImageNet + Places with the four unseen editors excludes "
        r"both possible overlaps: COCO photos (DiffSeg30k's bases carry no ids) and SDXL (a "
        r"training editor). TruFor scores only images within its pixel limit.}",
        r"\label{tab:t12_p3_sources}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{lrrcc}",
        r"\toprule",
        r"Model & Images & IoU & 95\% CI & $\Delta$ ours $-$ row [95\% CI] \\",
        r"\midrule",
    ]
    last = None
    for r in src:
        if r["part"] != last:
            if last is not None:
                tex.append(r"\addlinespace")
            tex.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{PART_LABEL[r['part']]}}}}} \\")
            last = r["part"]
        d = fdiff(r["diff"]).replace("-", "$-$") if "diff" in r else ""
        tex.append(
            f"{SHORT[r['model']]} & {r['images']:,} & {f3(r['iou']['estimate'])} & "
            f"{fci(r['iou'])} & {d} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    tex += [r"\par\smallskip\begin{minipage}{\linewidth}\scriptsize", DAGGER, r"\end{minipage}"]
    tex += [r"\end{table}", ""]
    (out / "t12_p3_sources.tex").write_text("\n".join(tex), encoding="utf-8")


def write_label_tex(out: Path, lab: list[dict]) -> None:
    tex = [
        r"% generated by tools/review_checks.py from saved per-image files; do not edit",
        r"\begin{table}",  # placement set by the manuscript (float package: H)
        r"\centering",
        r"\caption{P2 under two label definitions (seed 42, 1,948 images). Pooled edited IoU with "
        r"95\% image bootstrap CIs (10,000 resamples, seed 42). Our label marks edited pixels "
        r"only; the DiffSeg30k label keeps every pixel of an AI-generated base positive. What-if: "
        r"the measured real-base counts with every AI-base pixel marked, as the DiffSeg30k label "
        r"asks. Descriptive.}",
        r"\label{tab:t13_label_check}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{lrcrrrcr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Our label} & \multicolumn{2}{c}{DiffSeg30k label} & \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-7}",
        r"Model & IoU & 95\% CI & Real bases & AI bases & IoU & 95\% CI & What-if \\",
        r"\midrule",
    ]
    for r in lab:
        tex.append(
            f"{SHORT[r['model']]} & {f3(r['ours_all']['estimate'])} & {fci(r['ours_all'])} & "
            f"{f3(r['ours_real'])} & {f3(r['ours_ai'])} & {f3(r['theirs_all']['estimate'])} & "
            f"{fci(r['theirs_all'])} & {f3(r['all_marked'])} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""]
    (out / "t13_label_check.tex").write_text("\n".join(tex), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "tables")
    a = ap.parse_args(argv)
    inp = checked_path(a.inputs, [Path.cwd(), REPO])
    out = checked_path(a.out, [REPO])
    lab = label_rows(inp)
    src = source_rows(inp)
    hashes = {p.name: sha(p) for p in sorted(inp.iterdir()) if p.suffix in (".csv", ".json")}
    write(out, lab, src, hashes, share_rows())
    print(out / "t12_review_checks.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
