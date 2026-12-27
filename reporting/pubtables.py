"""Reviewer tables for ``results/tables`` (PR B, 25 Dec 2026): presentation only.

Every number is read from notebook 20's table CSVs (``runs/report/tables/*.csv``, the rows
RESULTS.md is built from) by an exact key ``(table, row, metric[, version])``; a key that matches
no row or more than one raises, a PENDING value is printed as "—ᵖ" with its reason in a footnote.
The only other source is ``reporting.published`` (numbers as printed in other papers; shown in a
separate block, never bolded, never compared).

Rules (Dhanush, 25 Dec 2026):
- bold marks the best value of a column, using the metric's direction, only where a paired 95% CI
  between that row and every other row of its block exists and excludes 0; a best value with a
  paired CI that includes 0 is marked "n.s.", one without a paired comparison is left plain;
- Holm-adjusted p only for the pre-registered families (ablation 2, T3, ablation 5 and the CLIP
  probe); R1, R2, R3, TruFor and P7 are descriptive, with CIs only;
- 3 decimals for metrics, CIs in their own column as [lo, hi], p below 0.001 in scientific
  notation, CU to 2 decimals; post-hoc rows marked †.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reporting import published, registry, stats

PENDING_MARK = "—ᵖ"
POST_HOC = "†"
NS = "n.s."
OURS = "EviGround"
CI_HEAD = "95% CI"
R3_PENDING = "pending in notebook 20's r3_sida table"


# ---------------------------------------------------------------- the source rows
class Source:
    """notebook 20's table CSVs, looked up by exact key."""

    def __init__(self, tables_dir: Path, names: Sequence[str]):
        self.dir = Path(tables_dir)
        self.rows: dict[str, list[dict[str, str]]] = {}
        self.sha256: dict[str, str] = {}
        self.used: set[str] = set()
        for n in names:
            p = self.dir / f"{n}.csv"
            if not p.is_file():
                continue
            with open(p, newline="") as fh:
                self.rows[n] = list(csv.DictReader(fh))
            self.sha256[f"{n}.csv"] = registry.sha256(p)

    def has(self, table: str) -> bool:
        return table in self.rows

    def get(self, table: str, row: str, metric: str, version: str | None = None) -> Any:
        """The value of exactly one row (``version`` a prefix of the row's version, when the
        same row and metric appear more than once); a float, a string, or a PENDING record."""
        hits = [
            r
            for r in self.rows.get(table, ())
            if r["row"] == row
            and r["metric"] == metric
            and (version is None or r["version"].startswith(version))
        ]
        if len(hits) != 1:
            raise LookupError(f"{table} / {row} / {metric} / {version}: {len(hits)} rows")
        self.used.add(f"{table}.csv")
        return parse(hits[0]["value"])


def parse(text: str) -> Any:
    if text.startswith("PENDING:"):
        return {"PENDING": text[len("PENDING:") :].split(" (")[0], "why": text}
    if text in ("True", "False"):
        return text == "True"
    try:
        return float(text)
    except ValueError:
        return text


def is_num(v: Any) -> bool:
    return isinstance(v, float) and math.isfinite(v)


# ---------------------------------------------------------------- the table model
@dataclass
class Col:
    key: str
    header: str
    group: str = ""
    fmt: str = "f3"  # f3, f2, pct1, int, p, cu, text, ci
    better: str | None = None  # "higher", "lower" or None (never bolded)
    quantity: str | None = None  # the shading colormap's quantity (plot_style.QUANTITY_CMAPS)


@dataclass
class Cell:
    value: Any = None
    mark: str = ""  # appended after the value: n.s., footnote letters


@dataclass
class Row:
    label: str
    cells: dict[str, Cell]
    ours: bool = False


@dataclass
class Block:
    title: str
    rows: list[Row]
    compare: bool = True  # False: published numbers (never bolded, never compared)


@dataclass
class Table:
    id: str
    title: str
    caption: str
    cols: list[Col]
    blocks: list[Block]
    # paired CIs (lo, hi) of a - b per column: {col_key: {(row_a, row_b): (lo, hi)}}
    pairs: dict[str, dict[tuple[str, str], tuple[float, float]]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    stub: str = "Model"  # the header of the row-label column

    def pending(self) -> list[str]:
        return [
            f"{r.label} / {c.header}: {v.value['why']}"
            for b in self.blocks
            for r in b.rows
            for c in self.cols
            if (v := r.cells.get(c.key)) is not None and registry.is_pending(v.value)
        ]


def highlight(t: Table) -> None:
    """Bold and n.s. marks, per column and block (rules in the module docstring)."""
    for c in t.cols:
        if c.better is None:
            continue
        for b in t.blocks:
            if b.compare:
                _mark_best(t, c, b)


def _mark_best(t: Table, c: Col, b: Block) -> None:
    nums = [
        (r, r.cells[c.key]) for r in b.rows if c.key in r.cells and is_num(r.cells[c.key].value)
    ]
    if len(nums) < 2:
        return
    pick = max if c.better == "higher" else min
    best_row, best = pick(nums, key=lambda rc: rc[1].value)
    verdicts = [_pair_verdict(t, c, best_row.label, r.label) for r, _ in nums if r is not best_row]
    if all(v == "wins" for v in verdicts):
        best.mark = "bold" + best.mark
    elif "includes 0" in verdicts:
        best.mark = best.mark + " " + NS


def _pair_verdict(t: Table, c: Col, best: str, other: str) -> str:
    """ "wins" (the paired CI of best - other excludes 0 in best's favour), "includes 0", or
    "unpaired"."""
    pairs = t.pairs.get(c.key, {})
    if (best, other) in pairs:
        lo, hi = pairs[(best, other)]
    elif (other, best) in pairs:
        lo, hi = (-pairs[(other, best)][1], -pairs[(other, best)][0])
    else:
        return "unpaired"
    if lo <= 0 <= hi:
        return "includes 0"
    favour = lo > 0 if c.better == "higher" else hi < 0
    return "wins" if favour else "loses"


# ---------------------------------------------------------------- number formatting
NUMBER_FORMATS = {
    "f3": "{:.3f}",
    "d3": "{:+.3f}",
    "f2": "{:.2f}",
    "cu": "{:.2f}",
    "f1": "{:.1f}",
}


AB2_TESTS = 5  # the ablation-2 / T3 Holm family (ANALYSIS_PLAN, 15 Dec 2026)
PROBE_DATA = {
    "detection": "trained on the detection-protocol data",
    "unified": "trained on the unified model's data",
}


def _interval(v: Any, signed: bool) -> str:
    lo, hi = v
    if not (is_num(lo) and is_num(hi)):
        return "—"
    return f"[{lo:+.3f}, {hi:+.3f}]" if signed else f"[{lo:.3f}, {hi:.3f}]"


def _p_text(v: float) -> str:
    if v == 0:  # no bootstrap draw crossed 0 (ablation 2 / T3 share rule, Holm over five)
        return f"< {stats.share_p_holm_floor(AB2_TESTS):.1e}"
    return f"{v:.1e}" if v < 1e-3 else f"{v:.3f}"


def fmt(v: Any, how: str) -> str:
    """Plain-text formatting (Markdown / HTML); LaTeX starts from the same text."""
    if v is None:
        return "—"
    if registry.is_pending(v):
        return PENDING_MARK
    if isinstance(v, bool):
        return "yes" if v else "no"
    if how in ("ci", "dci"):
        return _interval(v, signed=how == "dci")
    if not isinstance(v, float):
        return str(v)
    if how in NUMBER_FORMATS:
        return NUMBER_FORMATS[how].format(v)
    if how == "pct1":
        return f"{100 * v:.1f}"
    if how == "int":
        return f"{round(v):,}"
    return _p_text(v) if how == "p" else str(v)


# ---------------------------------------------------------------- builders
def _ci(src: Source, table: str, row: str, lo: str, hi: str, version: str | None = None):
    return (src.get(table, row, lo, version), src.get(table, row, hi, version))


def _val(src: Source, table: str, row: str, metric: str, version: str | None = None) -> Cell:
    return Cell(src.get(table, row, metric, version))


LOC_SETS = (
    ("p2", "P2, 1,948"),
    ("p3", "P3 BR-Gen, 6,000"),
    ("p3u", "P3 unseen editors, 4,800"),
)  # T2, T2b, T2c


DIFFSEG_BLOCK = "Published: DiffSeg30k paper, Glide + Kolors held out; own split and label"


def localization(src: Source) -> Table:
    """T2: pooled edited IoU and F1 on P2 (the 1,948), P3 all and P3 unseen editors; ours and
    every baseline on the same images, with ours - baseline paired."""
    sets = LOC_SETS
    cols: list[Col] = []
    for k, name in sets:
        cols += [
            Col(f"{k}_iou", "IoU", name, "f3", "higher", "iou"),
            Col(f"{k}_ci", CI_HEAD, name, "ci"),
        ]
    pairs: dict[str, dict] = {f"{k}_iou": {} for k, _ in sets}
    ours: dict[str, Cell] = {}
    o = "P2 unified_s42 rest"
    ours["p2_iou"] = _val(src, "p2_rest", o, "iou_estimate")
    ours["p2_ci"] = Cell(_ci(src, "p2_rest", o, "iou_lo", "iou_hi"))
    for k, part in (("p3", "all"), ("p3u", "unseen_methods")):
        r = f"P3 unified_s42 {part}"
        ours[f"{k}_iou"] = _val(src, "phase_c_test", r, "iou_estimate")
        ours[f"{k}_ci"] = Cell(_ci(src, "phase_c_test", r, "iou_lo", "iou_hi"))
    rows = [Row(f"{OURS} (unified, seed 42)", ours, ours=True)]

    def baseline(name: str, tab_p2: str, tab_p3: str, base: str, post_hoc: bool) -> None:
        cells: dict[str, Cell] = {}
        label = f"{name}{POST_HOC if post_hoc else ''}"
        r2 = f"{base} P2 rest"
        cells["p2_iou"] = _val(src, tab_p2, r2, "iou_edited")
        cells["p2_ci"] = Cell(_ci(src, tab_p2, r2, "iou_edited_ci_lo", "iou_edited_ci_hi"))
        d = f"ours: unified model, seed 42 - {base}, P2 rest"
        _diff(
            cells,
            pairs,
            "p2",
            rows[0].label,
            label,
            *(src.get(tab_p2, d, f"diff_iou_edited_{c}") for c in ("estimate", "lo", "hi")),
        )
        r3 = f"{base} P3"
        d3 = f"ours: unified model, seed 42 - {base}, P3"
        for k, part in (("p3", "all"), ("p3u", "unseen_methods")):
            cells[f"{k}_iou"] = _val(src, tab_p3, r3, f"iou_edited_{part}")
            cells[f"{k}_ci"] = Cell(
                _ci(src, tab_p3, r3, f"iou_edited_{part}_ci_lo", f"iou_edited_{part}_ci_hi")
            )
            _diff(
                cells,
                pairs,
                k,
                rows[0].label,
                label,
                *(
                    src.get(tab_p3, d3, f"diff_iou_edited_{part}_{c}")
                    for c in ("estimate", "lo", "hi")
                ),
            )
        rows.append(Row(label, cells))

    baseline("TruFor", "p2_rest", "baselines", "TruFor", False)
    baseline("DeepLab v3+ (trained on our split)", "r2_deeplab", "r2_deeplab", "DeepLab v3+", True)
    blocks = [Block("Pre-registered protocol: each model's mask, whatever its verdict", rows)]
    notes = [
        "Pooled edited-pixel IoU; 95% bootstrap CIs (10,000 resamples, seed 42; P2 the image, P3 "
        "the BR-Gen source image). Paired differences: the forest plot. P3 unseen editors "
        "leaves out SDXL, one of our training editors. TruFor's P3 scores only images within its "
        "pixel limit; its paired difference uses those images.",
    ]
    if src.has("r3_sida"):
        try:
            _sida_rows(src, rows, blocks, pairs, notes)
        except LookupError as e:  # an R3 part notebook 20 wrote as PENDING: left out, said so
            notes.append(f"SIDA-7B (R3) rows not shown: {R3_PENDING} ({e}).")
    pub = [
        Row(f"{name} ({published.DIFFSEG30K}, {published.DIFFSEG30K_WHERE})", {"p2_iou": Cell(v)})
        for name, v in published.DIFFSEG30K_GLIDE_KOLORS.items()
    ]
    blocks.append(Block(DIFFSEG_BLOCK, pub, compare=False))
    notes.append(
        "Published: the DiffSeg30k paper's binary mIoU with Glide and Kolors held out, on its own "
        "split. Its label keeps every pixel of an AI-generated base positive; ours marks edited "
        "pixels only, so the rows are not comparable (the label check rescores P2 under both)."
    )
    t = Table(
        "t2_localization", "Localization of edited pixels", notes[0], cols, blocks, pairs, notes[1:]
    )
    highlight(t)
    return t


def _diff(cells, pairs, k, a, b, est, lo, hi) -> None:
    cells[f"{k}_d"] = Cell(_dtext(est, lo, hi))
    if all(is_num(x) for x in (lo, hi)):
        pairs[f"{k}_iou"][(a, b)] = (lo, hi)


def _dtext(est: Any, lo: Any, hi: Any) -> Any:
    for v in (est, lo, hi):
        if registry.is_pending(v):
            return v
    return f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]"


XCI = "extra_cis"
SIDA_CI = ("sida_iou_edited_ci_lo", "sida_iou_edited_ci_hi")


def _sida_rows(src: Source, rows, blocks, pairs, notes) -> None:
    """SIDA-7B (R3): mask always in the pre-registered block (labelled upper bound); the gated
    reading, SIDA's main row, in its own block with ours gated by our own verdict."""
    t = "r3_sida"
    parts = {
        "p2": "P2 rest, 1,948",
        "p3": "P3 BR-Gen, all 6,000",
        "p3u": "P3 BR-Gen, unseen editors (4,800)",
    }
    up = f"SIDA-7B{POST_HOC}, upper bound (told the image is tampered)"
    gated_sida, gated_ours = f"SIDA-7B{POST_HOC} (main reading)", f"{OURS}, gated{POST_HOC}"
    cells_up: dict[str, Cell] = {}
    cells_gs: dict[str, Cell] = {}
    cells_go: dict[str, Cell] = {}
    for k, part in parts.items():
        a, g = f"{part}: mask always", f"{part}: gated"
        cells_up[f"{k}_iou"] = _val(src, t, a, "sida_iou_edited")
        if src.has(XCI):  # SIDA's own CIs (tools/extra_cis.py, CPU, from the per-image files)
            cells_up[f"{k}_ci"] = Cell(_ci(src, XCI, a, *SIDA_CI))
        _diff(
            cells_up,
            pairs,
            k,
            rows[0].label,
            up,
            *(src.get(t, a, f"diff_iou_edited_{c}") for c in ("estimate", "lo", "hi")),
        )
        cells_gs[f"{k}_iou"] = _val(src, t, g, "sida_iou_edited")
        if src.has(XCI):
            cells_gs[f"{k}_ci"] = Cell(_ci(src, XCI, g, *SIDA_CI))
        _diff(
            cells_gs,
            pairs,
            k,
            gated_ours,
            gated_sida,
            *(src.get(t, g, f"diff_iou_edited_{c}") for c in ("estimate", "lo", "hi")),
        )
        cells_go[f"{k}_iou"] = _val(src, t, g, "ours_iou_edited")
    rows.append(Row(up, cells_up))
    blocks.append(
        Block(
            "Gated by each model's own verdict (R3, SIDA's main reading)",
            [Row(gated_ours, cells_go, ours=True), Row(gated_sida, cells_gs)],
        )
    )
    notes.append(
        "SIDA-7B (R3): released weights, not retrained; its mask is read with a fixed 'tampered' "
        "answer. Gated: a mask counts only when the model's own verdict is edited / tampered. "
        "SIDA's own CIs: the same bootstrap on CPU from its per-image files "
        "(tools/extra_cis.py); our gated row has no CI."
    )


def sid_set(src: Source) -> Table:
    """T3: SID-Set (P3b, the validation split). Ours (post-freeze rerun), TruFor and SIDA-7B on
    the same images; published numbers on SID-Set's own test split in a separate block."""
    cols = [
        Col("acc", "Accuracy", "Three-class", "f3", "higher", "accuracy"),
        Col("acc_ci", CI_HEAD, "Three-class", "ci"),
        Col("f1", "Macro F1", "Three-class", "f3", "higher", "f1"),
        Col("f1_ci", CI_HEAD, "Three-class", "ci"),
        Col("iou", "IoU", "Tampered pixels", "f3", "higher", "iou"),
        Col("iou_ci", CI_HEAD, "Tampered pixels", "ci"),
    ]
    ours = {
        "acc": _val(src, "p3b_postfreeze", "3-class", "acc"),
        "f1": _val(src, "p3b_postfreeze", "3-class", "macro_f1"),
        "iou": _val(src, "p3b_postfreeze", "tampered pixels", "iou_edited", "flagged masks excl"),
    }
    tb = "TruFor P3b"
    tru = {
        "acc": _val(src, "baselines", tb, "acc"),
        "acc_ci": Cell(_ci(src, "baselines", tb, "acc_ci_lo", "acc_ci_hi")),
        "f1": _val(src, "baselines", tb, "macro_f1"),
        "iou": _val(src, "baselines", tb, "tampered_iou_edited"),
        "iou_ci": Cell(
            _ci(src, "baselines", tb, "tampered_iou_edited_ci_lo", "tampered_iou_edited_ci_hi")
        ),
    }
    ours_l, tru_l = f"{OURS} (unified, seed 42; post-freeze rerun)", "TruFor"
    pairs: dict[str, dict] = {"acc": {}, "f1": {}, "iou": {}}
    d = "ours: unified model, seed 42 - TruFor, P3b (our rows: post-freeze P3b rerun, notebook 17d)"
    for key, m in (("acc", "acc"), ("f1", "macro_f1"), ("iou", "tampered_iou_edited")):
        lo, hi = src.get("baselines", d, f"diff_{m}_lo"), src.get("baselines", d, f"diff_{m}_hi")
        if is_num(lo) and is_num(hi):
            pairs[key][(ours_l, tru_l)] = (lo, hi)
    if src.has(XCI):  # tools/extra_cis.py: CPU bootstrap from the per-image files
        ours["acc_ci"] = Cell(_ci(src, XCI, "P3b ours", "acc_ci_lo", "acc_ci_hi"))
        ours["f1_ci"] = Cell(_ci(src, XCI, "P3b ours", "macro_f1_ci_lo", "macro_f1_ci_hi"))
    tru["f1_ci"] = Cell(_ci(src, "baselines", tb, "macro_f1_ci_lo", "macro_f1_ci_hi"))
    rows = [Row(ours_l, ours, ours=True), Row(tru_l, tru)]
    notes = [
        "Our accuracy and macro F1 CIs, and SIDA-7B's: the same bootstrap on CPU from the "
        "per-image files (tools/extra_cis.py). Tampered-pixel IoU of ours and SIDA-7B has no CI: "
        "those per-image files store area shares, not pixel counts.",
        "Published F1 is the paper's overall F1 as printed (SIDA: Table 2).",
    ]
    if src.has("r3_sida"):
        try:
            rows += _sida_p3b_rows(src)
        except LookupError as e:  # an R3 part notebook 20 wrote as PENDING: left out, said so
            notes.append(f"SIDA-7B (R3) rows not shown: {R3_PENDING} ({e}).")
    pub = [
        Row(
            f"SIDA-7B ({published.SIDA})",
            {
                "acc": Cell(_pub("SIDA-7B detection, overall", "acc_percent") / 100),
                "f1": Cell(_pub("SIDA-7B detection, overall", "f1_percent") / 100),
                "iou": Cell(_pub("SIDA-7B localization, tampered", "iou_percent") / 100),
            },
        ),
        Row(
            f"EviDet ({published.EVIDET})",
            {
                "acc": Cell(published.EVIDET_SIDSET["acc_percent"] / 100),
                "iou": Cell(published.EVIDET_SIDSET["iou_percent"] / 100),
            },
        ),
    ]
    t = Table(
        "t3_sid_set",
        "SID-Set (P3b)",
        "SID-Set validation split (6,000 images; tampered pixels on the 1,874 unflagged tampered "
        "masks). Ours and TruFor paired on the same images (descriptive); SIDA-7B is not paired "
        "with ours, so its values are never bolded against ours. SID-Set is SIDA's training "
        "distribution. Our row is the post-freeze rerun (notebook 17d, 4 Dec 2026): the main "
        "run's P3b failed on a code defect (a 1024×1018 SID-Set mask against its 1024×1024 image; "
        "the pre-registered SID-Set mask rule was not applied), and the fixed path was rerun as a "
        "labelled rerun (docs/CHECKPOINTS.md, Phase C, 3–4 Dec; ANALYSIS_PLAN, 9 Dec 2026). It is "
        "in the v1.0-results tag. TruFor has no fully generated class: its image score maps to "
        "tampered (score ≥ 0.5) or real, so every fully generated image is an error in its "
        "three-class accuracy and macro F1. Published numbers use SID-Set's own test split and "
        "protocol: shown for reference, never compared.",
        cols,
        [
            Block("Same images (validation split)", rows),
            Block("Published: own split and protocol (not compared)", pub, compare=False),
        ],
        pairs,
        notes=notes,
    )
    highlight(t)
    return t


def _sida_p3b_rows(src: Source) -> list[Row]:
    s = "P3b SID-Set, SIDA-7B"
    gated = {
        "acc": _val(src, "r3_sida", s, "acc"),
        "f1": _val(src, "r3_sida", s, "macro_f1"),
        "iou": _val(src, "r3_sida", s, "tampered_iou_gated"),
    }
    if src.has(XCI):
        gated["acc_ci"] = Cell(_ci(src, XCI, "P3b sida", "acc_ci_lo", "acc_ci_hi"))
        gated["f1_ci"] = Cell(_ci(src, XCI, "P3b sida", "macro_f1_ci_lo", "macro_f1_ci_hi"))
    upper = {"iou": _val(src, "r3_sida", s, "tampered_iou_mask_always")}
    return [
        Row(f"SIDA-7B{POST_HOC} (main reading: gated)", gated),
        Row(f"SIDA-7B{POST_HOC}, upper bound (told the image is tampered)", upper),
    ]


def _pub(row: str, metric: str) -> float:
    for r in published.rows():
        if r["row"] == row and r["metric"] == metric:
            return float(r["value"])
    raise LookupError(f"published / {row} / {metric}")


LFL = " [like-for-like (trained on GenImage SD v1.4, as the baseline weights)]"
P1_VERSIONS = (("raw", "raw"), ("har", "harmonized"))


def _ours_p1(src: Source, row: str) -> tuple[dict[str, Cell], dict[str, Cell]]:
    """Our P1 cells and the CLIP probe's on the same model's features, raw and harmonized."""
    t = "phase_c_test"
    cells: dict[str, Cell] = {}
    probe: dict[str, Cell] = {}
    for k, ver in P1_VERSIONS:
        cells[k] = _val(src, t, row, "mean_acc_estimate", ver)
        cells[f"{k}_ci"] = Cell(_ci(src, t, row, "mean_acc_lo", "mean_acc_hi", ver))
        cells[f"{k}_p"] = _val(src, t, row, "vs_probe_p_holm", ver)
        probe[k] = _val(src, t, row, "probe_mean_acc_estimate", ver)
        probe[f"{k}_ci"] = Cell(_ci(src, t, row, "probe_mean_acc_lo", "probe_mean_acc_hi", ver))
    return cells, probe


def _baseline_p1(src: Source, b: str) -> dict[str, Cell]:
    raw, har = f"{b} P1 raw", f"{b} P1 harmonized"
    return {
        "raw": _val(src, "baselines_raw", raw, "mean_acc"),
        "raw_ci": Cell(_ci(src, "baselines_raw", raw, "mean_acc_ci_lo", "mean_acc_ci_hi")),
        "har": _val(src, "baselines", har, "mean_acc"),
        "har_ci": Cell(_ci(src, "baselines", har, "mean_acc_ci_lo", "mean_acc_ci_hi")),
    }


def _p1_pairs(src: Source, b: str, label: str, ours: dict[str, str], pairs: dict) -> None:
    """ours - baseline paired CIs (both our models), raw files and harmonized."""
    for k, tab, part in (("raw", "baselines_raw", "P1 raw"), ("har", "baselines", "P1 harmonized")):
        for model, ours_l in ours.items():
            d = f"ours: {model} model, seed 42 - {b}, {part}" + (
                LFL if model == "detection" else ""
            )
            lo, hi = src.get(tab, d, "diff_mean_acc_lo"), src.get(tab, d, "diff_mean_acc_hi")
            if is_num(lo) and is_num(hi):
                pairs[k][(ours_l, label)] = (lo, hi)


def detection(src: Source) -> Table:
    """T1: mean accuracy over the eight P1 generators (raw files and harmonized), ours, the CLIP
    probe on our features (Holm-adjusted McNemar p, pre-registered) and NPR / AIDE (released
    weights; raw files post hoc, R1)."""
    cols = []
    for k, name in (("raw", "P1 raw files"), ("har", "P1 harmonized")):
        cols += [
            Col(f"{k}", "Mean acc.", name, "f3", "higher", "accuracy"),
            Col(f"{k}_ci", CI_HEAD, name, "ci"),
            Col(f"{k}_p", "Holm p vs probe", name, "p"),
        ]
    rows, pairs = [], {"raw": {}, "har": {}}
    ours = {"detection": f"{OURS} (detection protocol)", "unified": f"{OURS} (unified, seed 42)"}
    for model, row in (("detection", "P1 detection"), ("unified", "P1 unified_s42")):
        cells, probe = _ours_p1(src, row)
        rows += [
            Row(ours[model], cells, ours=True),
            Row(f"Linear probe on frozen CLIP, {PROBE_DATA[model]}", probe),
        ]
    for b in ("NPR", "AIDE"):
        label = f"{b} (released weights)"
        cells = _baseline_p1(src, b)
        for k in ("raw", "raw_ci"):  # raw files: post hoc (R1); harmonized: the tagged results
            cells[k].mark = POST_HOC
        rows.append(Row(label, cells))
        _p1_pairs(src, b, label, ours, pairs)
    t = Table(
        "t1_detection",
        "Detection on P1 (eight GenImage generators)",
        "Mean accuracy over the eight generators, 95% bootstrap CIs (10,000 resamples, seed 42; "
        "image unit stratified by generator × label). Holm p: McNemar against a linear probe on "
        "frozen CLIP ViT-L/14 features (no LoRA) trained on the same data as each model "
        "(pre-registered family). NPR and AIDE: released GenImage SD "
        "v1.4 weights; ours − baseline paired CIs are descriptive (no tests). The detection "
        "protocol is like-for-like with the baselines (trained on GenImage SD v1.4). "
        f"{POST_HOC} NPR and AIDE on raw files are post hoc (R1); their harmonized values are "
        "in the tagged results.",
        cols,
        [Block("P1 test (20,000 images)", rows)],
        pairs,
    )
    highlight(t)
    return t


P2_IOU, P2_F1, EDITED_PX = "P2 IoU", "P2 F1", "Edited pixels"

ABL_METRICS = {
    "P1 mean_acc": "P1 mean accuracy",
    "P2 iou": P2_IOU,
    "P2 f1": P2_F1,
    "P3 iou": "P3 unseen editors (4,800) IoU",
    "P3 f1": "P3 unseen editors (4,800) F1",
}
ALPHA = 0.05  # reporting.ablation2.ALPHA (the three-part rule)


def _reading(d: Any, lo: Any, hi: Any, p: Any, two_sd: Any, verdict: Any, arm: str) -> Any:
    """The pre-registered verdict, worded per its three parts (reporting.ablation2.decide): a
    difference that passes the CI and Holm parts but not the 2 x SD part is said to be so."""
    if not all(is_num(v) for v in (d, lo, hi, p, two_sd)) or verdict == "real":
        return verdict
    if (lo > 0 or hi < 0) and p < ALPHA and abs(d) <= two_sd:
        side = f"{arm} slightly higher" if d < 0 else "full model slightly higher"
        return f"{verdict} (CI excludes 0, Holm p < 0.05, |Δ| < 2 × SD; {side})"
    return verdict


def _ablation(src: Source, t: str, arm: str, secondary: tuple[str, dict[str, str]]) -> list[Block]:
    cells_of = lambda tab, key: {  # noqa: E731
        "full": _val(src, tab, key, "full"),
        "abl": _val(src, tab, key, "ablation"),
        "d": _val(src, tab, key, "diff"),
        "ci": Cell(_ci(src, tab, key, "diff_ci_lo", "diff_ci_hi")),
    }
    rows = []
    for key, label in ABL_METRICS.items():
        c = cells_of(t, key)
        c["p"] = _val(src, t, key, "p_holm")
        c["sd"] = _val(src, t, key, "two_sd")
        lo, hi = c["ci"].value
        c["verdict"] = Cell(
            _reading(
                c["d"].value,
                lo,
                hi,
                c["p"].value,
                c["sd"].value,
                src.get(t, key, "verdict"),
                arm,
            )
        )
        rows.append(Row(label, c))
    tab2, keys2 = secondary
    rows2 = [Row(label, cells_of(tab2, key)) for key, label in keys2.items()]
    return [
        Block("Main (P2: the 1,948 images left after the development hold-out)", rows),
        Block("Secondary: P2, all 2,434 images (descriptive)", rows2),
    ]


ABL_COLS = [
    Col("full", "Full model", "", "f3"),
    Col("abl", "Ablation", "", "f3"),
    Col("d", "Δ full − ablation", "", "d3"),
    Col("ci", CI_HEAD, "", "dci"),
    Col("p", "Holm p", "", "p"),
    Col("sd", "2 × SD", "", "f3"),
    Col("verdict", "Pre-registered reading", "", "text"),
]
ABL_CAPTION = (
    "Full model minus the {what} on the same images (seed 42); paired bootstrap 95% CI "
    "(10,000 resamples, seed 42) and Holm-adjusted p over the five pre-registered metrics. "
    "Three-part rule (pre-registered): a difference is real only if its CI excludes 0, its "
    "Holm p is below 0.05 and |Δ| exceeds 2 × SD (the seed spread of the full model); the "
    'rule\'s label for any other case is "no detectable difference". p < 1.0e-3: no '
    "bootstrap draw crossed 0; with B = 10,000 the smallest non-zero two-sided p of the share "
    "rule is 2/B = 2.0e-4, and Holm over five tests multiplies it by at most 5."
)


def ablation2(src: Source) -> Table:
    """T5a: ablation 2, semantic only (pre-registered, Holm family of 5)."""
    sec = ("ablation2", {"P2 iou": P2_IOU, "P2 f1": P2_F1})
    return Table(
        "t5_ablation2",
        "Ablation 2: semantic branch only (Holm family of 5)",
        ABL_CAPTION.format(what="semantic-only model") + " Δ is the trace branch's contribution.",
        ABL_COLS,
        _ablation(src, "ablation2_rest", "semantic-only", sec),
        stub="Metric",
    )


def trace_only(src: Source) -> Table:
    """T3: trace branch only (post hoc, Tranche 3; Holm family of 5, the three-part rule)."""
    sec = (
        "ablation2_trace",
        {"P2 iou (all 2,434; secondary)": P2_IOU, "P2 f1 (all 2,434; secondary)": P2_F1},
    )
    return Table(
        "t5d_trace_only",
        "Trace branch only (Holm family of 5; T3)",
        ABL_CAPTION.format(what="trace-only model")
        + " Δ is the semantic branch's contribution. T3 was added after the main run by a dated "
        "ANALYSIS_PLAN amendment, before it ran; its statistics are pre-registered there, exactly "
        "as for ablation 2. The trace-only model failed the training-health checks A2 (real "
        "crops: any mark 0.443, area 0.055) and A3 (generated crops: 0.184, 0.0255); it over-marks "
        "unedited images, so these Δ may overstate the semantic branch's contribution "
        "(docs/EXPERIMENT_LOG.md, 23 Dec 2026).",
        ABL_COLS,
        _ablation(src, "ablation2_trace", "trace-only", sec),
        stub="Metric",
    )


def robustness(src: Source) -> Table:
    """T4: P5, one perturbation at a time: detection accuracy [CI] (GenImage part), NPR / AIDE
    accuracy (point values), unified edited IoU (point values, DiffSeg30k part)."""
    conds = (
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
    )
    cols = [
        Col("det", "Accuracy", f"{OURS} detection", "f3", None, "accuracy"),
        Col("det_ci", CI_HEAD, f"{OURS} detection", "ci"),
        Col("npr", "Accuracy", f"NPR{POST_HOC}", "f3", None, "accuracy"),
        Col("aide", "Accuracy", f"AIDE{POST_HOC}", "f3", None, "accuracy"),
        Col("iou", "Edited IoU", f"{OURS} unified", "f3", None, "iou"),
    ]
    rows = []
    for c in conds:
        d, u = f"detection model, GenImage part, {c}", f"unified model, DiffSeg30k part, {c}"
        cells = {
            "det": _val(src, "p5_robustness", d, "acc"),
            "det_ci": Cell(_ci(src, "p5_robustness", d, "acc_ci_lo", "acc_ci_hi")),
            "iou": _val(src, "p5_robustness", u, "iou_edited"),
        }
        for b in ("NPR", "AIDE"):
            cells[b.lower()] = _p5b(src, b, c)
        rows.append(Row(_cond_name(c), cells))
    return Table(
        "t4_robustness",
        "Robustness (P5)",
        "One perturbation at a time on the frozen P5 subset (detection: 4,000 GenImage images; "
        "unified: 500 DiffSeg30k images). The 500 were drawn from all 2,434 P2 images, so 100 of "
        "them are CP4 development images; edited-image recall on the 400 others differs from all "
        "500 by at most 0.0105 (noise σ 20), below the 0.02 stop rule, and pooled IoU on the 400 "
        "cannot be computed (the P5 file keeps no pixel counts). Detection accuracy with its 95% "
        "bootstrap CI (image unit); NPR, AIDE and edited IoU are point values. Descriptive (no "
        "tests); no bold: the rows are conditions, not competitors. n/c: AIDE at resize ×0.5 "
        "raised a RuntimeError in its 32×32 patch unfold on a 28×37 input (a limit of the model, "
        f"not rerun). {POST_HOC} NPR and AIDE on P5 are post hoc (notebook 28, 16 Dec 2026).",
        cols,
        [Block("", rows)],
        stub="Condition",
    )


def _p5b(src: Source, b: str, cond: str) -> Cell:
    try:
        v = src.get("p5_baselines", f"{b} {cond}", "acc")
    except LookupError:
        return Cell(None)
    return Cell("n/c" if v == "--" else v)


def _cond_name(c: str) -> str:
    if c == "clean":
        return "Clean"
    kind, level = c.split("_")
    return {
        "jpeg": "JPEG quality",
        "resize": "Resize ×",
        "blur": "Blur σ (px)",
        "noise": "Noise σ (0–255)",
    }[kind] + f" {level}"


def r3_fidelity(src: Source) -> Table:
    """T8: R3 fidelity check (the authors' test code against the SIDA paper) and Part B."""
    t, f = "r3_sida", "fidelity: the authors' test code against the SIDA paper"
    cols = [
        Col("ours", "Our run", "", "f2"),
        Col("paper", "SIDA paper", "", "f1"),
        Col("diff", "Difference (points)", "", "f2"),
        Col("tol", "Limit (± points)", "", "f1"),
    ]
    rows = [
        Row(
            "Tampered-region cIoU (%)",
            {
                "ours": _val(src, t, f, "ciou"),
                "paper": _val(src, t, f, "ciou_published"),
                "diff": _val(src, t, f, "ciou_diff"),
                "tol": _val(src, t, f, "ciou_tolerance"),
            },
        ),
        Row(
            "Class-mean accuracy (%)",
            {
                "ours": _val(src, t, f, "class_mean_accuracy"),
                "paper": _val(src, t, f, "accuracy_published"),
                "diff": _val(src, t, f, "accuracy_diff"),
                "tol": _val(src, t, f, "accuracy_tolerance"),
            },
        ),
    ]
    pb = "Part B (explanations)"
    status = src.get(t, pb, "status")
    done = src.get(t, pb, "described")
    n = src.get(t, pb, "images")
    proj = src.get(t, pb, "projected_r3_total_cu")
    cap = src.get(t, pb, "cap_cu")
    ok = src.get(t, f, "pass")
    note = (
        f"Both checks within their pre-registered limits: {fmt(ok, 'text')}. Part B (SIDA's "
        f"explanations): {status}; {fmt(done, 'int')} of {fmt(n, 'int')} images described "
        f"before the projection rule stopped it (projected R3 total {fmt(proj, 'cu')} CU, cap "
        f"{fmt(cap, 'cu')} CU)."
    )
    return Table(
        "t8_r3_fidelity",
        f"R3{POST_HOC}: SIDA-7B fidelity check",
        "The authors' released test code on the 2,000-image SID-Set test subset, against the SIDA "
        "paper (Tables 2 and 3). " + note,
        cols,
        [Block("", rows)],
        stub="Check",
    )


def efficiency(src: Source) -> Table:
    """T7: parameters and compute of ours (L4 bf16) and of the baselines (L4 fp32)."""
    cols = [
        Col("params", "Parameters (M)", "", "f1", "lower", "cost"),
        Col("train", "Trainable (M)", "", "f1", "lower", "cost"),
        Col("gflops", "GFLOPs per image", "", "f1", "lower", "cost"),
        Col("mem", "Peak GPU memory (GB)", "", "f2", None, "cost"),
        Col("ips", "Images / s", "", "f1", None),
    ]
    rows = []
    for m, label in (("unified", f"{OURS} (unified)"), ("detection", f"{OURS} (detection)")):
        rows.append(
            Row(
                label,
                {
                    "params": Cell(_m(src.get("efficiency", m, "params_total", "-"))),
                    "train": Cell(_m(src.get("efficiency", m, "params_trainable", "-"))),
                    "gflops": _val(src, "efficiency", m, "gflops_per_image_p1", "harmonized"),
                    "mem": _val(src, "efficiency", m, "peak_gpu_memory_gb", "-"),
                    "ips": _val(src, "efficiency", m, "images_per_s_p1", "-"),
                },
                ours=True,
            )
        )
    for b, row, mem in (
        (
            "NPR",
            "NPR (per image: one 3 x 224 x 224 crop)",
            "NPR (notebook 28: 200 clean P1 images, batch 1, float32)",
        ),
        (
            "AIDE",
            "AIDE (per image: 5 views of 3 x 256 x 256)",
            "AIDE (notebook 28: 200 clean P1 images, batch 1, float32)",
        ),
    ):
        rows.append(
            Row(
                b,
                {
                    "params": Cell(_m(src.get("efficiency", row, "params_total"))),
                    "train": Cell(_m(src.get("efficiency", row, "params_trainable"))),
                    "gflops": _val(src, "efficiency", row, "gflops_per_image"),
                    "mem": _val(src, "efficiency", mem, "peak_gpu_memory_gb"),
                    "ips": _val(src, "efficiency", mem, "images_per_s"),
                },
            )
        )
    tf, tf_run = "TruFor (stated input 3 x 512 x 512)", TRUFOR_RUN
    rows.append(
        Row(
            "TruFor (at 512 × 512)",
            {
                "params": Cell(_m(src.get("efficiency", tf, "params_total"))),
                "train": Cell(_m(src.get("efficiency", tf, "params_trainable"))),
                "gflops": _val(src, "efficiency", tf, "gflops_at_input"),
                "mem": _val(src, "efficiency", tf_run, "peak_gpu_memory_gb"),
                "ips": _val(src, "efficiency", tf_run, "images_per_s"),
            },
        )
    )
    return Table(
        "t7_efficiency",
        "Model size and compute",
        "Parameters and FLOPs counted with torch FlopCounterMode (2 FLOPs per multiply-add). Ours: "
        "per harmonized P1 image, peak memory from the Phase C timings block (L4 bf16, batch 32). "
        "NPR / AIDE: one forward pass on the input each adapter feeds the model; peak memory at "
        "batch 1, float32 (notebook 28). TruFor runs on the whole image: GFLOPs at its stated "
        "512 × 512 input; memory and speed from notebook 31 (200 P2 images, "
        "batch 1, float32). Images / s: ours L4 bf16, batch 32, on P1 images as 256 × 256 tiles; "
        "baselines L4 float32, batch 1. The memory and speed settings differ (batch, precision), "
        "so those columns are not like-for-like and are never bolded.",
        cols,
        [Block("", rows)],
    )


TRUFOR_RUN = "TruFor (notebook 31: 200 P2 images, batch 1, float32)"


def _m(v: Any) -> Any:
    return v / 1e6 if is_num(v) else v


A5 = "ablation5"
VARIANTS = {  # notebook 29's names (msfigures.VARIANT_NAMES), plus the two descriptive variants
    "grounded_final": "Grounded (final)",
    "no_verifier": "No verifier",
    "template_fixed": "Fixed template",
    "template_as_run": "Template as run",
    "image_baseline": "Image shown",
    "image_baseline_all_boxes": "Image shown, all boxes",
}
A5_HOLM = (("no_verifier", "P6"), ("template_fixed", "P6"), ("image_shown", "P6_mllm"))
A5_SETS = {"P6": "P6, 1,474 images", "P6_mllm": "P6 image subset, 486 images"}


def ablation5(src: Source) -> Table:
    """T5b: ablation 5 (pre-registered, Holm family of 3): HR-GT of the grounded report minus each
    variant on the same images."""
    cols = [
        Col("n", "Images", "", "int"),
        Col("full", "Grounded (final)", "HR-GT", "f3"),
        Col("var", "Variant", "HR-GT", "f3"),
        Col("d", "Δ grounded − variant", "", "d3"),
        Col("ci", CI_HEAD, "", "dci"),
        Col("p", "Holm p", "", "p"),
    ]
    rows = []
    for v, part in A5_HOLM:
        r = f"{v} on {part} (Holm family)"
        name = VARIANTS["image_baseline" if v == "image_shown" else v]
        rows.append(
            Row(
                f"{name} ({A5_SETS[part]})",
                {
                    "n": _val(src, A5, r, "n"),
                    "full": _val(src, A5, r, "grounded_final_hr_gt"),
                    "var": _val(src, A5, r, "variant_hr_gt"),
                    "d": _val(src, A5, r, "diff_hr_gt"),
                    "ci": Cell(_ci(src, A5, r, "ci_lo", "ci_hi")),
                    "p": _val(src, A5, r, "p_holm"),
                },
            )
        )
    return Table(
        "t5b_ablation5",
        "Ablation 5 (Holm family of 3)",
        "HR-GT (wrong / checkable claims, lower is better) of the grounded final report minus each "
        "variant on the same images (flagged masks excluded); paired bootstrap 95% CI (10,000 "
        "resamples, seed 42) and Holm-adjusted p over the three pre-registered comparisons. A "
        "negative Δ means fewer contradicted claims in the grounded report. Ablation 5 "
        "pre-registered Δ, its CI and Holm p only: it has no practical threshold (the three-part "
        "rule with 2 × SD is ablation 2's), so no reading label is given.",
        cols,
        [Block("", rows)],
        stub="Comparison",
    )


def ablation4(src: Source) -> Table:
    """T5c: ablation 4 (descriptive): mean token-deletion AUC of each order and alpha's paired
    differences."""
    t = "ablation4"
    cols = [
        Col("auc", "Mean AUC", "", "f3"),
        Col("verdict", "Against random", "", "text"),
        Col("d", "Δ", "", "d3"),
        Col("ci", CI_HEAD, "", "dci"),
    ]
    names = {
        "oracle": "Oracle (reference)",
        "random": "Random order",
        "decoder": "Mask decoder",
        "gradcam": "Grad-CAM++",
        "alpha": "α (evidence weights)",
    }
    levels = []
    for k, label in names.items():
        r = f"token deletion: {k}"
        cells = {"auc": _val(src, t, r, "mean_auc")}
        if k in ("decoder", "gradcam", "alpha"):
            cells["verdict"] = _val(src, t, r, "verdict_vs_random")
        levels.append(Row(label, cells))
    diffs = []
    for k, label in (("alpha-gradcam", "α − Grad-CAM++"), ("alpha-decoder", "α − mask decoder")):
        r = f"token deletion: {k}"
        diffs.append(
            Row(
                label,
                {
                    "d": _val(src, t, r, "diff"),
                    "ci": Cell(_ci(src, t, r, "diff_ci_lo", "diff_ci_hi")),
                },
            )
        )
    return Table(
        "t5c_ablation4",
        "Ablation 4: token deletion (descriptive)",
        "Mean area under the token-deletion curve on the L4 rerun (lower = the order removes "
        "the evidence the model uses sooner, i.e. more faithful). Paired differences with "
        "bootstrap 95% CIs; descriptive, no tests. The oracle deletes tokens in order of their "
        "true edited share (from the ground-truth mask), not of any model's evidence: it is the "
        "validity check of the test (it must beat random), and a model map can beat it because "
        "the model's decision does not rest only on the edited pixels. Source: notebook 27 (L4, "
        "bf16) on the 300 P6 deletion images; the faithfulness (CP5) table gives notebook 15's "
        "run on the same images (T4), hence Grad-CAM++ 0.502 here and 0.503 there.",
        cols,
        [Block("Mean AUC per deletion order", levels), Block("Paired differences", diffs)],
        stub="Order",
    )


HR_CI = ("ci_lo_hr_gt", "ci_hi_hr_gt")
REG_CI = ("ci_lo_region_claims", "ci_hi_region_claims")


def _a5_pair(src: Source, row: str, lo: str, hi: str) -> tuple[float, float] | None:
    try:
        a, b = src.get(A5, row, lo), src.get(A5, row, hi)
    except LookupError:
        return None
    return (a, b) if is_num(a) and is_num(b) else None


# per set and variant, where ablation 5 holds grounded - variant: (row, metric pair) per column
EXPL_PAIRS = {
    "P6": {
        "no_verifier": {
            "hr": ("no_verifier on P6 (Holm family)", "ci_lo", "ci_hi"),
            "reg": ("no_verifier on P6 (descriptive)", *REG_CI),
        },
        "template_fixed": {
            "hr": ("template_fixed on P6 (Holm family)", "ci_lo", "ci_hi"),
            "reg": ("template_fixed on P6 (descriptive)", *REG_CI),
        },
        "template_as_run": {
            "hr": ("template_as_run on P6 (descriptive)", *HR_CI),
            "reg": ("template_as_run on P6 (descriptive)", *REG_CI),
        },
    },
    "P6_mllm": {
        "no_verifier": {
            "hr": ("common_no_verifier on P6_mllm (descriptive)", *HR_CI),
            "reg": ("common_no_verifier on P6_mllm (descriptive)", *REG_CI),
        },
        "template_fixed": {
            "hr": ("common_template_fixed on P6_mllm (descriptive)", *HR_CI),
            "reg": ("common_template_fixed on P6_mllm (descriptive)", *REG_CI),
        },
        "image_baseline": {
            "hr": ("image_shown on P6_mllm (Holm family)", "ci_lo", "ci_hi"),
            "reg": ("image_shown on P6_mllm (descriptive)", *REG_CI),
        },
        "image_baseline_all_boxes": {
            "hr": ("image_shown_all_boxes on P6_mllm (descriptive)", *HR_CI),
            "reg": ("image_shown_all_boxes on P6_mllm (descriptive)", *REG_CI),
        },
    },
}
EXPL_VARIANTS = {
    "P6": ("grounded_final", "no_verifier", "template_fixed", "template_as_run"),
    "P6_mllm": (
        "grounded_final",
        "no_verifier",
        "template_fixed",
        "template_as_run",
        "image_baseline",
        "image_baseline_all_boxes",
    ),
}
SUBSET = ", subset"  # row-label suffix in the 486-image block (labels are pair keys: unique)


def _expl_pairs(src: Source, part: str, v: str, label: str, ref: str, pairs: dict) -> None:
    for key, (row, lo, hi) in EXPL_PAIRS[part].get(v, {}).items():
        ci = _a5_pair(src, row, lo, hi)
        if ci is not None:
            pairs[key][(ref, label)] = ci


def explanations(src: Source) -> Table:
    """T6: HR-GT of the grounded report and its variants on P6 and on the 486-image subset (flagged
    masks excluded), with 95% CIs; bold only where ablation 5 recorded a paired CI against every
    other row of the block."""
    cols = [
        Col("hr", "HR-GT", "All claims", "f3", "lower", "error_rate"),
        Col("hr_ci", CI_HEAD, "All claims", "ci"),
        Col("reg", "HR-GT", "Region claims", "f3", "lower", "error_rate"),
        Col("reg_ci", CI_HEAD, "Region claims", "ci"),
        Col("acc", "Accuracy", "Verdict", "f3"),  # one value per detector: not shaded
        Col("acc_ci", CI_HEAD, "Verdict", "ci"),
    ]
    pairs: dict[str, dict] = {"hr": {}, "reg": {}}
    blocks = []
    for part, title in A5_SETS.items():
        rows = []
        sfx = SUBSET if part == "P6_mllm" else ""
        ref = f"{VARIANTS['grounded_final']}{sfx}"
        for v in EXPL_VARIANTS[part]:
            r = f"{v} on {part} (level)"
            label = f"{VARIANTS[v]}{sfx}"
            rows.append(
                Row(
                    label,
                    {
                        "hr": _val(src, A5, r, "hr_gt"),
                        "hr_ci": Cell(_ci(src, A5, r, "hr_gt_ci_lo", "hr_gt_ci_hi")),
                        "reg": _val(src, A5, r, "region_claims"),
                        "reg_ci": Cell(
                            _ci(src, A5, r, "region_claims_ci_lo", "region_claims_ci_hi")
                        ),
                        "acc": _val(src, A5, r, "verdict_accuracy"),
                        "acc_ci": Cell(
                            _ci(src, A5, r, "verdict_accuracy_ci_lo", "verdict_accuracy_ci_hi")
                        ),
                    },
                    ours=v == "grounded_final",
                )
            )
            if v != "grounded_final":
                _expl_pairs(src, part, v, label, ref, pairs)
        blocks.append(Block(title, rows))
    t = Table(
        "t6_explanations",
        "Hallucination against the real masks (HR-GT)",
        "HR-GT: share of checkable claims the ground-truth mask contradicts (lower is better), "
        "flagged masks excluded; 95% bootstrap CIs (image unit, 10,000 resamples, seed 42). "
        "Verdict accuracy follows our detector for every variant built on it; the image-shown "
        "baseline gives its own verdict. "
        "Paired comparisons come from ablation 5 (Holm family for no verifier, fixed template and "
        "image shown; descriptive for the others).",
        cols,
        blocks,
        pairs,
    )
    highlight(t)
    return t


def localization_diffs(src: Source) -> Table:
    """T2b: ours - each baseline on the same images (the paired 95% CIs of T2), one column per
    set; the Δ cells of ``localization``."""
    base = localization(src)
    sets = LOC_SETS
    cols = [Col(f"{k}_d", name, "Δ IoU, ours − row [95% CI]", "text") for k, name in sets]
    blocks = []
    for b in base.blocks:
        rows = [
            Row(r.label, {c.key: r.cells[c.key] for c in cols if c.key in r.cells})
            for r in b.rows
            if any(c.key in r.cells for c in cols)
        ]
        if rows:
            blocks.append(Block(b.title, rows))
    return Table(
        "t2b_localization_differences",
        "Localization: ours minus each baseline",
        "Pooled edited IoU, ours − row on the same images; paired bootstrap 95% CIs (10,000 "
        "resamples, seed 42; P2 the image, P3 the BR-Gen source image). Descriptive: no tests. "
        "In the gated block, ours is gated by its own verdict.",
        cols,
        blocks,
    )


# ---------------------------------------------------------------- v1 items restored (26 Dec 2026)
P4_OURS = (
    ("unified", f"{OURS} (unified, seed 42)", "unified model, seed 42"),
    ("detection", f"{OURS} (detection protocol)", "detection model, seed 42"),
)


def chameleon(src: Source) -> Table:
    """T1b: accuracy on P4 (Chameleon, 5,000 images): both our models, NPR and AIDE on the same
    images; ours - baseline paired (descriptive)."""
    cols = [
        Col("acc", "Accuracy", "", "f3", "higher", "accuracy"),
        Col("acc_ci", CI_HEAD, "", "ci"),
        Col("d_uni", "Δ unified − row [95% CI]", "", "text"),
        Col("d_det", "Δ detection − row [95% CI]", "", "text"),
    ]
    rows, pairs = [], {"acc": {}}
    for _, label, r in P4_OURS:
        rows.append(
            Row(
                label,
                {
                    "acc": _val(src, "p4_ours", r, "acc"),
                    "acc_ci": Cell(_ci(src, "p4_ours", r, "acc_ci_lo", "acc_ci_hi")),
                },
                ours=True,
            )
        )
    for b in ("NPR", "AIDE"):
        r = f"{b} P4"
        cells = {
            "acc": _val(src, "baselines", r, "acc"),
            "acc_ci": Cell(_ci(src, "baselines", r, "acc_ci_lo", "acc_ci_hi")),
        }
        for (model, ours_l, _), k in zip(P4_OURS, ("d_uni", "d_det"), strict=True):
            d = f"ours: {model} model, seed 42 - {b}, P4" + (LFL if model == "detection" else "")
            est, lo, hi = (
                src.get("baselines", d, f"diff_acc_{c}") for c in ("estimate", "lo", "hi")
            )
            cells[k] = Cell(_dtext(est, lo, hi))
            if is_num(lo) and is_num(hi):
                pairs["acc"][(ours_l, f"{b} (released weights)")] = (lo, hi)
        rows.append(Row(f"{b} (released weights)", cells))
    t = Table(
        "t1b_chameleon",
        "Detection on P4 (Chameleon, 5,000 images)",
        "Accuracy at threshold 0.5 on Chameleon (never used in training), with 95% image "
        "bootstrap CIs (10,000 resamples, seed 42). NPR and AIDE: released GenImage SD v1.4 "
        "weights on the same images. Δ: ours − baseline, paired on the same images; descriptive "
        "(no tests). The detection protocol is like-for-like with the baselines (trained on "
        "GenImage SD v1.4). Our two models ran on the same images but are not compared: there is "
        "no pre-registered test between them, so neither is bolded over the other.",
        cols,
        [Block("", rows)],
        pairs,
    )
    highlight(t)
    return t


F1_SETS = LOC_SETS


def _f1_pair(src, pairs, cells, k, tab, d, metric, ours_l, label) -> None:
    est, lo, hi = (src.get(tab, d, f"diff_{metric}_{c}") for c in ("estimate", "lo", "hi"))
    cells[f"{k}_d"] = Cell(_dtext(est, lo, hi))
    if is_num(lo) and is_num(hi):
        pairs[f"{k}_f1"][(ours_l, label)] = (lo, hi)


def localization_f1(src: Source) -> Table:
    """T2c: pooled edited-pixel F1 (same images and protocol as T2) and pixel AUC (not paired)."""
    cols: list[Col] = []
    for k, name in F1_SETS:
        cols += [
            Col(f"{k}_f1", "F1", name, "f3", "higher", "f1"),
            Col(f"{k}_ci", CI_HEAD, name, "ci"),
        ]
    cols += [
        Col("auc_p2", "P2, all 2,434", "Pixel AUC (not paired)", "f3"),
        Col("auc_p3", "P3 BR-Gen", "Pixel AUC (not paired)", "f3"),
    ]
    pairs: dict[str, dict] = {f"{k}_f1": {} for k, _ in F1_SETS}
    o = "P2 unified_s42 rest"
    ours = {
        "p2_f1": _val(src, "p2_rest", o, "f1_estimate"),
        "p2_ci": Cell(_ci(src, "p2_rest", o, "f1_lo", "f1_hi")),
        "auc_p2": _val(src, "baselines", "pixel AUC P2", "auc_pixel_ours"),
        "auc_p3": _val(src, "baselines", "pixel AUC P3", "auc_pixel_ours"),
    }
    for k, part in (("p3", "all"), ("p3u", "unseen_methods")):
        r = f"P3 unified_s42 {part}"
        ours[f"{k}_f1"] = _val(src, "phase_c_test", r, "f1_estimate")
        ours[f"{k}_ci"] = Cell(_ci(src, "phase_c_test", r, "f1_lo", "f1_hi"))
    ours_l = f"{OURS} (unified, seed 42)"
    rows = [Row(ours_l, ours, ours=True)]
    for name, tab_p2, tab_p3, base, post_hoc in (
        ("TruFor", "p2_rest", "baselines", "TruFor", False),
        ("DeepLab v3+ (trained on our split)", "r2_deeplab", "r2_deeplab", "DeepLab v3+", True),
    ):
        label = f"{name}{POST_HOC if post_hoc else ''}"
        r2, r3 = f"{base} P2 rest", f"{base} P3"
        cells = {
            "p2_f1": _val(src, tab_p2, r2, "f1_pooled"),
            "p2_ci": Cell(_ci(src, tab_p2, r2, "f1_pooled_ci_lo", "f1_pooled_ci_hi")),
        }
        _f1_pair(
            src,
            pairs,
            cells,
            "p2",
            tab_p2,
            f"ours: unified model, seed 42 - {base}, P2 rest",
            "f1_pooled",
            ours_l,
            label,
        )
        for k, part in (("p3", "all"), ("p3u", "unseen_methods")):
            m = f"f1_pooled_{part}"
            cells[f"{k}_f1"] = _val(src, tab_p3, r3, m)
            cells[f"{k}_ci"] = Cell(_ci(src, tab_p3, r3, f"{m}_ci_lo", f"{m}_ci_hi"))
            _f1_pair(
                src,
                pairs,
                cells,
                k,
                tab_p3,
                f"ours: unified model, seed 42 - {base}, P3",
                m,
                ours_l,
                label,
            )
        if base == "TruFor":
            cells["auc_p2"] = _val(src, "baselines", "pixel AUC P2", "auc_pixel_trufor")
            cells["auc_p3"] = _val(src, "baselines", "pixel AUC P3", "auc_pixel_trufor")
        else:  # the error breakdown (table errors) scores DeepLab's pixel AUC on the same sets
            cells["auc_p2"] = _val(src, "errors", "P2 pixel AUC all", "deeplab_auc_pixel")
            cells["auc_p3"] = _val(src, "errors", "P3 pixel AUC all", "deeplab_auc_pixel")
        rows.append(Row(label, cells))
    t = Table(
        "t2c_localization_f1",
        "Localization: pixel F1 and pixel AUC",
        "Pooled edited-pixel F1 on the images and protocol of the IoU table, with 95% bootstrap "
        "CIs; bold only where every paired CI of ours − row excludes 0. Pixel AUC is a point value "
        "on the sets notebook 20 scored it on (P2: all 2,434 images; P3: our full set, TruFor "
        "within its pixel limit; DeepLab v3+ from the error breakdown on the same sets as ours), "
        "not paired, never bolded. "
        "† post hoc (R2).",
        cols,
        [Block("", rows)],
        pairs,
    )
    highlight(t)
    return t


CF = "claim_flow"
FIRST, FINAL = "First pass", "Final reports"
CLAIM_FLOW = (  # (block, row label, number key, checkable key, wrong key); keys in figures.csv
    (
        FIRST,
        "Accepted at once",
        "accepted_claims_no_limitation",
        "accepted_checkable",
        "accepted_wrong",
    ),
    (FIRST, "– kept unchanged", "kept_claims_no_limitation", "kept_checkable", "kept_wrong"),
    (
        FIRST,
        "– not in the final report",
        "accepted_rewritten_claims_no_limitation",
        "accepted_rewritten_checkable",
        "accepted_rewritten_wrong",
    ),
    (
        FIRST,
        "Rejected",
        "rejected_claims_no_limitation",
        "rejected_checkable",
        "rejected_wrong",
    ),
    (
        FIRST,
        "Verdict (one per report)",
        "images",
        "verdict_first_checkable",
        "verdict_first_wrong",
    ),
    (FIRST, "Total", None, "first_checkable", "first_wrong"),
    (
        FINAL,
        "Kept unchanged",
        "kept_claims_no_limitation",
        "kept_checkable",
        "kept_wrong",
    ),
    (
        FINAL,
        "Written in a retry",
        "rewritten_claims_no_limitation",
        "rewritten_checkable",
        "rewritten_wrong",
    ),
    (
        FINAL,
        "Verdict (one per report)",
        "images",
        "verdict_final_checkable",
        "verdict_final_wrong",
    ),
    (FINAL, "Total", None, "final_checkable", "final_wrong"),
    (FINAL, "Dropped after the last retry", "dropped_unflagged", None, None),
)


def claim_flow(src: Source) -> Table:
    """T6b: claims through the verifier on P6 (notebook 29's claim flow, post hoc)."""
    cols = [
        Col("n", "Claims", "", "int"),
        Col("chk", "Checkable", "", "int"),
        Col("wrong", "Wrong", "", "int"),
    ]
    blocks: dict[str, list[Row]] = {}
    for block, label, *keys in CLAIM_FLOW:
        cells = {
            c: (_val(src, "figures", CF, k) if k else Cell(None))
            for c, k in zip(("n", "chk", "wrong"), keys, strict=True)
        }
        blocks.setdefault(block, []).append(Row(label, cells))
    return Table(
        "t6b_claim_flow",
        "Claims through the verifier (P6)",
        f"Claims of the 1,474 P6 reports with unflagged masks, limitation statements left out; "
        f"checkable and wrong claims are scored against the ground truth as in HR-GT, the verdict "
        f"once per report. A retry rewrites the whole report, so a rejected claim cannot be "
        f"matched to a claim of the final report: first pass = accepted at once + rejected; final "
        f"= kept unchanged + written in a retry; an accepted claim not in the final report was "
        f"lost when a retry rewrote its report (its fate is not tracked). Dropped: claims still "
        f"failing after the last "
        f"retry (a subset of the rejected). {POST_HOC} Post hoc: notebook 29's claim flow from "
        f"CP6's per-report file, used only after it reproduced every hashed CP6 count "
        f"(reporting/claimflow.py).",
        cols,
        [Block(f"{k}{POST_HOC}", v, compare=False) for k, v in blocks.items()],
        stub="Stage",
    )


def grounding(src: Source) -> Table:
    """T6c: first-pass grounding rate and evidence hallucination rate (all reports)."""
    cols = [Col("gr", "GR", "", "f3"), Col("hr_e", "HR-E", "", "f3")]
    rows = [
        Row(label, {m: _val(src, "explanations", r, m) for m in ("gr", "hr_e")}, ours=True)
        for label, r in (
            ("P6, 1,500 reports", "P6 first pass"),
            ("P6 image subset, 500 reports", "P6_mllm first pass"),
        )
    ]
    return Table(
        "t6c_grounding",
        "First-pass grounding against the evidence",
        "GR: share of first-pass claims that pass every verifier rule; HR-E = 1 − GR (spec). "
        "Limitation statements left out. All reports, before the verifier (flagged masks are "
        "irrelevant here: no ground truth is used).",
        cols,
        [Block("", rows, compare=False)],
        stub="Reports",
    )


# ---------------------------------------------------------------- more tables (26 Dec 2026)
def _cc_text() -> str:
    from eviground.explain import cc as ccmod

    return (
        "CC: share of cited regions where replacing the region's tokens (those with at least "
        f"{ccmod.MIN_TOKEN_SHARE:.0%} of their pixels in it) by their tile's mean token lowers the "
        f"predicted class's probability by at least {ccmod.DELTA} and by more than the mean fall "
        f"for {ccmod.N_RANDOM} random token sets of the same size"
    )


CC_TEXT = _cc_text()
P7_SUBSETS = (("all", "All 296 images"), ("real", "Real (150)"), ("edited", "Edited (146)"))


def claims_edit(src: Source) -> Table:
    """T9: Claims-Edit (P7): detection, localization, CC and HR-GT (grounded vs template)."""
    cols = [
        Col("acc", "Accuracy", "Detection", "f3"),
        Col("f1", "F1", EDITED_PX, "f3"),
        Col("iou", "IoU", EDITED_PX, "f3"),
        Col("auc", "Pixel AUC", EDITED_PX, "f3"),
        Col("cc", "CC", "Evidence", "f3"),
        Col("hr_g", "Grounded", "HR-GT", "f3", None, "error_rate"),
        Col("hr_t", "Template", "HR-GT", "f3", None, "error_rate"),
    ]
    u = "unified, seed 42"
    rows = []
    for k, label in P7_SUBSETS:
        cells = {
            "acc": _val(src, "p7_reports", f"grounded_final, {k}", "verdict_accuracy"),
            "hr_g": _val(src, "p7_reports", f"grounded_final, {k}", "hr_gt"),
            "hr_t": _val(src, "p7_reports", f"template, {k}", "hr_gt"),
        }
        if k == "edited":
            for c, m in (("f1", "f1_pooled"), ("iou", "iou_edited"), ("auc", "auc_pixel")):
                cells[c] = _val(src, "p7_scoring", u, m)
            cells["cc"] = _val(src, "p7_scoring", u, "cc_edited_only")
        elif k == "all":
            cells["cc"] = _val(src, "p7_scoring", u, "cc")
        rows.append(Row(label, cells, ours=True))
    return Table(
        "t9_claims_edit",
        "Claims-Edit (P7)",
        "Our unified model (seed 42) on Claims-Edit: COCO photos with one object (a car, couch, "
        "chair, dining table or laptop) edited by diffusion inpainting, and real photos. "
        "Detection accuracy at threshold 0.5; edited-pixel F1, IoU and pixel AUC on the "
        "edited images; " + CC_TEXT + "; HR-GT of the grounded final reports and of the fixed "
        "template on the same images. Descriptive: no test.",
        cols,
        [Block("", rows, compare=False)],
        stub="Images",
    )


def faithfulness(src: Source) -> Table:
    """T6d: CP5 evidence-map checks (EPG, randomization, token deletion) and CC. The CP5 record is
    notebook 15, the pre-registered repair (docs/CHECKPOINTS.md, CP5, 24 Nov 2026)."""
    from eviground.explain import cp5

    rand, dele = "Randomization (nb 15, record)", "Token deletion (nb 15, 300 P6 images, T4)"
    cols = [
        Col("epg", "EPG ratio", "Validation (nb 14)", "f2"),
        Col("ssim", "SSIM", rand, "f3"),
        Col("rho", "Spearman", rand, "f3"),
        Col("ssim14", "SSIM, first run (nb 14)", "", "f3"),
        Col("del", "AUC", dele, "f3"),
        Col("del_r", "Random order", dele, "f3"),
        Col("del_v", "Verdict", dele, "text"),
        Col("cc", "CC", "P6 evidence", "f3"),
    ]
    rows = []
    for m, label in (("decoder", "Mask decoder (primary map)"), ("gradcam", "Grad-CAM++")):
        epg = _val(src, "faithfulness", f"validation {m}", "epg_ratio")
        p_epg = src.get("faithfulness", f"validation {m}", "epg_wilcoxon_p")
        ok = (
            is_num(epg.value) and is_num(p_epg) and epg.value >= cp5.EPG_RATIO and p_epg < cp5.P_MAX
        )
        epg.mark = " (pass)" if ok else " (fail)"  # cp5.epg_check: ratio AND Wilcoxon p
        rerun = f"validation {m} (randomization rerun)"
        ssim = _val(src, "faithfulness", rerun, "randomization_ssim_mean_last")
        ssim.mark = " (pass)" if is_num(ssim.value) and ssim.value < cp5.SSIM_MAX else " (FAIL)"
        rows.append(
            Row(
                label,
                {
                    "epg": epg,
                    "ssim": ssim,
                    "rho": _val(src, "faithfulness", rerun, "randomization_spearman_mean_last"),
                    "ssim14": _val(
                        src, "faithfulness", f"validation {m}", "randomization_ssim_last"
                    ),
                    "del": _val(src, "faithfulness", f"P6 all {m}", "token_deletion_auc"),
                    "del_r": _val(src, "faithfulness", "P6 all random", "token_deletion_auc"),
                    "del_v": _val(src, "faithfulness", f"P6 all {m}", "token_deletion_verdict"),
                },
            )
        )
    for part, label in (
        ("all", "Cited regions, all images"),
        ("edited_images_only", "Cited regions, edited images"),
    ):
        rows.append(Row(label, {"cc": _val(src, "cc", part, "cc")}))
    gate = src.get("faithfulness", "validation", "cp5_verdict")
    return Table(
        "t6d_faithfulness",
        "Evidence-map faithfulness (CP5) and counterfactual consistency",
        f"CP5 gate (pre-registered): {gate}; neither map passes all three checks, and the decoder "
        f"stays the primary map. EPG ratio: energy share inside the true region over the region's "
        f"area share; the bar is {cp5.EPG_RATIO} with a one-sided Wilcoxon p < {cp5.P_MAX}. "
        f"Randomization: SSIM between the trained map and the map after the last step of "
        f"top-down layer re-initialization, bar SSIM < {cp5.SSIM_MAX}, with Spearman beside it; "
        f"the record is notebook 15, the pre-registered repair, and notebook 14's first run is "
        f"shown for reference. Deletion: AUC of the prediction as tokens are deleted in the map's "
        f"order, against random order (lower is better); notebook 15 ran on a T4, not the "
        f"planned L4 (ablation 4 reruns it on the L4). {CC_TEXT}.",
        cols,
        [Block("", rows, compare=False)],
        stub="Map / check",
    )


ERR_DEEPLAB = "ours: unified model, seed 42 - DeepLab v3+"
ERR_SHARED = {  # rows the localization table and the forest plot also show: one bootstrap record
    "P2 all": ("r2_deeplab", f"{ERR_DEEPLAB}, P2 rest", "diff_iou_edited"),
    "P3 all": ("r2_deeplab", f"{ERR_DEEPLAB}, P3", "diff_iou_edited_all"),
    "P3 unseen methods": ("r2_deeplab", f"{ERR_DEEPLAB}, P3", "diff_iou_edited_unseen_methods"),
}
ERR_ROWS = (
    (
        "P2",
        (
            ("P2 all", "All (1,948)"),
            ("P2 base type ai", "AI-generated base"),
            ("P2 base type real", "Real-photo base"),
            ("P2 edited share <1%", "Edited share < 1%"),
            ("P2 edited share 1-5%", "1–5%"),
            ("P2 edited share 5-15%", "5–15%"),
            ("P2 edited share 15-40%", "15–40%"),
            ("P2 edited share >40%", "> 40%"),
        ),
    ),
    (
        "P3 BR-Gen",
        (
            ("P3 all", "All (6,000)"),
            ("P3 unseen methods", "Unseen editors"),
            ("P3 method BrushNet", "BrushNet"),
            ("P3 method LaMa", "LaMa"),
            ("P3 method MAT", "MAT"),
            ("P3 method PowerPaint", "PowerPaint"),
            ("P3 method SDXL", "SDXL (a training editor)"),
        ),
    ),
)


def errors(src: Source) -> Table:
    """T2d: error breakdown, ours vs DeepLab v3+ (descriptive)."""
    cols = [
        Col("n", "Images", "", "int"),
        Col("o_iou", "IoU", OURS, "f3", None, "iou"),
        Col("o_miss", "Missed", OURS, "f3"),
        Col("o_fm", "False marks", OURS, "f3"),
        Col("d_iou", "IoU", f"DeepLab v3+{POST_HOC}", "f3", None, "iou"),
        Col("d_miss", "Missed", f"DeepLab v3+{POST_HOC}", "f3"),
        Col("d_fm", "False marks", f"DeepLab v3+{POST_HOC}", "f3"),
        Col("d", "Δ IoU, ours − DeepLab [95% CI]", "", "text"),
    ]
    blocks = []
    for part, keys in ERR_ROWS:
        rows = []
        for r, label in keys:
            g = lambda m, r=r: _val(src, "errors", r, m)  # noqa: E731
            tab, key, metric = ERR_SHARED.get(r, ("errors", r, "diff_iou"))
            est, lo, hi = (src.get(tab, key, f"{metric}_{c}") for c in ("estimate", "lo", "hi"))
            rows.append(
                Row(
                    label,
                    {
                        "n": g("images"),
                        "o_iou": g("ours_iou"),
                        "o_miss": g("ours_missed"),
                        "o_fm": g("ours_false_marks"),
                        "d_iou": g("deeplab_iou"),
                        "d_miss": g("deeplab_missed"),
                        "d_fm": g("deeplab_false_marks"),
                        "d": Cell(_dtext(est, lo, hi)),
                    },
                )
            )
        blocks.append(Block(part, rows, compare=False))
    return Table(
        "t2d_errors",
        "Where the localization errors are: ours vs DeepLab v3+",
        "Pooled edited IoU by subset; missed: share of edited pixels not marked; false marks: "
        "falsely marked pixels as a share of the edited area (the error table's own measure, "
        "not over-marking). Δ: paired bootstrap 95% CI on the same images (10,000 resamples, "
        "seed 42); the rows All (1,948), All (6,000) and Unseen editors use the same bootstrap "
        "record as the localization table and the forest plot. Descriptive (no tests). "
        f"{POST_HOC} DeepLab v3+ post hoc (R2).",
        cols,
        blocks,
        stub="Subset",
    )


def r3_cost(src: Source) -> Table:
    """T8b: R3's compute by session (CU by balance, from the ledger) and Part B's status."""
    from reporting import ledger

    cols = [
        Col("nb", "Notebook", "", "text"),
        Col("gpu", "GPU", "", "text"),
        Col("h", "Hours", "", "f2"),
        Col("cu", "CU by balance", "", "cu"),
        Col("bal", "Balance", "", "text"),
    ]
    rows = [
        Row(
            label,
            {
                "nb": Cell(nb),
                "gpu": Cell(gpu),
                "h": Cell(h),
                "cu": Cell(cu),
                "bal": Cell(f"{b0:.2f} → {b1:.2f}"),
            },
        )
        for label, nb, gpu, h, cu, b0, b1 in ledger.R3_SESSIONS
    ]
    pb = "Part B (explanations)"
    status = src.get("r3_sida", pb, "status")
    proj = src.get("r3_sida", pb, "projected_r3_total_cu")
    cap = src.get("r3_sida", pb, "cap_cu")
    done, n = src.get("r3_sida", pb, "described"), src.get("r3_sida", pb, "images")
    return Table(
        "t8b_r3_cost",
        "R3 (SIDA-7B) compute and Part B",
        "CU by balance as read by Dhanush (docs/EXPERIMENT_LOG.md); runtime hours as recorded. "
        f"Part B (SIDA-7B-description on the 486-image P6 subset): {status}; the probe described "
        f"{done:.0f} of {n:.0f} images, and the projected R3 total was {proj:.2f} CU against "
        f"the pre-registered cap of {cap:.1f} CU.",
        cols,
        [Block("", rows, compare=False)],
        stub="Session",
    )


BUILDERS = {
    "t1_detection": detection,
    "t1b_chameleon": chameleon,
    "t2_localization": localization,
    "t2b_localization_differences": localization_diffs,
    "t2c_localization_f1": localization_f1,
    "t2d_errors": errors,
    "t3_sid_set": sid_set,
    "t4_robustness": robustness,
    "t5_ablation2": ablation2,
    "t5d_trace_only": trace_only,
    "t5b_ablation5": ablation5,
    "t5c_ablation4": ablation4,
    "t6_explanations": explanations,
    "t6b_claim_flow": claim_flow,
    "t6c_grounding": grounding,
    "t6d_faithfulness": faithfulness,
    "t7_efficiency": efficiency,
    "t8_r3_fidelity": r3_fidelity,
    "t8b_r3_cost": r3_cost,
    "t9_claims_edit": claims_edit,
}
NEEDS = {  # the notebook 20 tables each builder reads
    "t1_detection": ("phase_c_test", "baselines", "baselines_raw"),
    "t1b_chameleon": ("p4_ours", "baselines"),
    "t2_localization": ("p2_rest", "phase_c_test", "baselines", "r2_deeplab"),
    "t2b_localization_differences": ("p2_rest", "phase_c_test", "baselines", "r2_deeplab"),
    "t2c_localization_f1": ("p2_rest", "phase_c_test", "baselines", "r2_deeplab", "errors"),
    "t2d_errors": ("errors", "r2_deeplab"),
    "t3_sid_set": ("p3b_postfreeze", "baselines"),
    "t4_robustness": ("p5_robustness", "p5_baselines"),
    "t5_ablation2": ("ablation2_rest", "ablation2"),
    "t5d_trace_only": ("ablation2_trace",),
    "t5b_ablation5": ("ablation5",),
    "t5c_ablation4": ("ablation4",),
    "t6_explanations": ("ablation5",),
    "t6b_claim_flow": ("figures",),
    "t6c_grounding": ("explanations",),
    "t6d_faithfulness": ("faithfulness", "cc"),
    "t7_efficiency": ("efficiency",),
    "t8_r3_fidelity": ("r3_sida",),
    "t8b_r3_cost": ("r3_sida",),
    "t9_claims_edit": ("p7_scoring", "p7_reports"),
}
SOURCES = sorted({n for v in NEEDS.values() for n in v} | {"r3_sida", XCI})


def build_all(tables_dir: Path) -> tuple[dict[str, Table], Source, list[str]]:
    """Every table whose inputs exist; the warnings list names the ones skipped and why."""
    src = Source(tables_dir, SOURCES)
    out, warn = {}, []
    for name, fn in BUILDERS.items():
        missing = [n for n in NEEDS[name] if not src.has(n)]
        if missing:
            warn.append(f"{name}: not built, missing {', '.join(m + '.csv' for m in missing)}")
            continue
        try:
            out[name] = fn(src)
        except LookupError as e:  # a row notebook 20 did not write: reported, not built
            warn.append(f"{name}: not built, {e}")
    if not src.has("r3_sida"):
        warn.append("r3_sida.csv missing: SIDA-7B rows left out of t2 and t3 (rerun notebook 20)")
    return out, src, warn


def all_values(t: Table) -> Mapping[tuple[str, str], Any]:
    """(row label, column key) -> value, for the tests and the manifest."""
    return {(r.label, k): c.value for b in t.blocks for r in b.rows for k, c in r.cells.items()}
