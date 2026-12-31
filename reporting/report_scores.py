"""Report scores after the r14 review (ANALYSIS_PLAN amendment of 29 Dec 2026; post hoc,
descriptive, CPU only, no language-model call).

Everything is computed from saved files: the grounded reports, notebook 36's evidence records and
per-region box-inside shares, notebook 14's P6 index (source and mask share of each image), the
ablation-5 per-image CSV and, for region-level recall, notebook 37's per-component shares.

A report is reduced to **region-claim slots**: one slot per box that ``verifier.hr_gt_counts``
scores (each cited E box of an ``edited_region`` claim, or an empty box when it cites none). A
slot is right when the share of its box inside the true mask reaches the threshold (0.10, the
main rule). The verdict is one more checkable claim per report. Scoring slots with their region's
share reproduces ``hr_gt_counts`` exactly (tested, and checked against the hashed CP6 HR-GT).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from eviground.explain import variants
from eviground.explain import verifier as v1

MAIN_T = v1.BOX_INSIDE_MIN  # 0.10, the pre-registered rule
THRESHOLDS = (MAIN_T, 0.25, 0.5)
SOURCES = ("brgen", "diffseg_heldout", "sidset_tampered", "real", "generated")
EDITED_SOURCES = ("brgen", "diffseg_heldout", "sidset_tampered")
CONCENTRATES = re.compile(r"\bconcentrat\w*", re.IGNORECASE)
N_BOOT, SEED = 10_000, 42
COUNT_KEYS = ("checkable", "wrong", "verdict_wrong", "region_checkable", "region_wrong")


# ---------------------------------------------------------------- slots and scoring


def slots(claims: Sequence[Mapping[str, Any]], record: Mapping[str, Any]) -> list[str | None]:
    """The region ids a report's claims are scored on in HR-GT (None: a claim with no region)."""
    known = v1.entries(record)
    out: list[str | None] = []
    for c in claims:
        kind = c.get("claim_type")
        ids = [str(i) for i in c.get("evidence_ids") or []]
        if kind == "edited_region":
            got = [i for i in ids if i.startswith("E") and "bbox" in known.get(i, {})]
            out += got or [None]
        elif kind is None:
            out += [i for i in ids if "bbox" in known.get(i, {})]
    return out


def image_row(
    uid: str,
    report: Mapping[str, Any] | None,
    record: Mapping[str, Any],
    label: str,
    part: str,
) -> dict[str, Any]:
    """One image's verdict error and region slots for one report (an unparsed report counts as
    one wrong verdict and no region claim, as in ``hr_gt_counts``)."""
    if report is None:
        return {"uid": uid, "part": part, "verdict_wrong": 1, "slots": [], "claims": 0}
    claims = report.get("claims", [])
    return {
        "uid": uid,
        "part": part,
        "verdict_wrong": int(report.get("verdict") != v1.TRUE_VERDICT[label]),
        "slots": slots(claims, record),
        "claims": len(claims),
    }


Share = Callable[[Mapping[str, Any], str | None], float]


def region_share(shares: Mapping[str, Mapping[str, float]]) -> Share:
    """Each slot scored on its own box: the region's inside share (0 for a claim with no region)."""
    return lambda row, rid: 0.0 if rid is None else shares.get(row["uid"], {}).get(rid, 0.0)


def whole_image_share(area: Mapping[str, float | None]) -> Share:
    """Each slot scored on a whole-image box: the image's mask share (0 when there is no mask)."""
    return lambda row, _rid: area.get(row["uid"]) or 0.0


def counts(row: Mapping[str, Any], share: Share, t: float = MAIN_T) -> dict[str, int]:
    region_wrong = sum(share(row, rid) < t for rid in row["slots"])
    return {
        "checkable": 1 + len(row["slots"]),
        "wrong": row["verdict_wrong"] + region_wrong,
        "verdict_wrong": row["verdict_wrong"],
        "region_checkable": len(row["slots"]),
        "region_wrong": region_wrong,
    }


def one_whole_box(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Reference 3b: one whole-image region claim per image, with the same verdicts."""
    return [{**r, "slots": [None]} for r in rows]


# ---------------------------------------------------------------- bootstrap


def _boot_idx(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def cluster_sums(arrs, clusters=None) -> list[np.ndarray]:
    """Each array summed within its cluster, clusters in order of first appearance (OpenSDID A1:
    every interval is clustered by source photo). Resampling these sums is the clustered bootstrap
    of a ratio of sums; ``None``, or one image per cluster, leaves the image bootstrap unchanged."""
    arrs = [np.asarray(a, float) for a in arrs]
    if clusters is None:
        return arrs
    keys = list(dict.fromkeys(clusters))
    if len(keys) == len(arrs[0]) and keys == list(clusters):
        return arrs
    pos = {k: i for i, k in enumerate(keys)}
    idx = np.array([pos[c] for c in clusters], dtype=int)
    return [np.bincount(idx, weights=a, minlength=len(keys)) for a in arrs]


def ratio_ci(num, den, n_boot: int = N_BOOT, seed: int = SEED, clusters=None) -> list[float] | None:
    """Image (or, with ``clusters``, cluster) bootstrap 95% CI of sum(num) / sum(den)."""
    num, den = cluster_sums([num, den], clusters)
    if len(num) == 0 or den.sum() == 0:
        return None
    idx = _boot_idx(len(num), n_boot, seed)
    d = den[idx].sum(1)
    r = np.divide(num[idx].sum(1), d, out=np.full(len(d), np.nan), where=d > 0)
    return [float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5))]


def paired_diff_ci(
    num_a, den_a, num_b, den_b, n_boot: int = N_BOOT, seed: int = SEED, clusters=None
):
    """Point and image-paired (or, with ``clusters``, cluster-paired) bootstrap 95% CI of
    rate(a) - rate(b) on the same images."""
    arrs = cluster_sums((num_a, den_a, num_b, den_b), clusters)
    if len(arrs[0]) == 0 or arrs[1].sum() == 0 or arrs[3].sum() == 0:
        return None
    point = arrs[0].sum() / arrs[1].sum() - arrs[2].sum() / arrs[3].sum()
    idx = _boot_idx(len(arrs[0]), n_boot, seed)
    s = [a[idx].sum(1) for a in arrs]
    ok = (s[1] > 0) & (s[3] > 0)
    diff = s[0][ok] / s[1][ok] - s[2][ok] / s[3][ok]
    return {"diff": float(point), "ci": [float(np.percentile(diff, 2.5)),
                                         float(np.percentile(diff, 97.5))]}  # fmt: skip


def _rate(num, den, n_boot: int, seed: int, clusters=None) -> dict[str, Any]:
    n, d = int(np.sum(num)), int(np.sum(den))
    return {"n": n, "of": d, "rate": n / d if d else None,
            "ci": ratio_ci(num, den, n_boot, seed, clusters)}  # fmt: skip


def _clusters(rows: Sequence[Mapping[str, Any]], cluster_of: Mapping[str, Any] | None):
    return None if cluster_of is None else [cluster_of[r["uid"]] for r in rows]


# ---------------------------------------------------------------- summaries


def summary(
    rows: Sequence[Mapping[str, Any]],
    share: Share,
    t: float = MAIN_T,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    cluster_of: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """HR-GT, verdict errors and region errors of ``rows`` (one per image), with CIs (clustered
    when ``cluster_of`` maps each uid to its cluster)."""
    c = [counts(r, share, t) for r in rows]
    col = {k: [x[k] for x in c] for k in c[0]} if c else {}
    if not c:
        return {"images": 0}
    cl = _clusters(rows, cluster_of)
    return {
        "images": len(rows),
        "checkable": int(sum(col["checkable"])),
        "wrong": int(sum(col["wrong"])),
        "hr_gt": _rate(col["wrong"], col["checkable"], n_boot, seed, cl),
        "verdict_error": _rate(col["verdict_wrong"], [1] * len(rows), n_boot, seed, cl),
        "region_error": _rate(col["region_wrong"], col["region_checkable"], n_boot, seed, cl),
    }


def by_source(rows, share, t: float = MAIN_T, n_boot: int = N_BOOT, seed: int = SEED):
    out = {p: summary([r for r in rows if r["part"] == p], share, t, n_boot, seed)
           for p in SOURCES}  # fmt: skip
    out["all"] = summary(rows, share, t, n_boot, seed)
    return out


def claims_per_report(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out = {}
    for p in (*SOURCES, "all"):
        sel = [r for r in rows if p in ("all", r["part"])]
        if sel:
            out[p] = {
                "reports": len(sel),
                "claims_mean": float(np.mean([r["claims"] for r in sel])),
                "claims_median": float(median(r["claims"] for r in sel)),
                "region_claims_mean": float(np.mean([len(r["slots"]) for r in sel])),
                "region_claims_median": float(median(len(r["slots"]) for r in sel)),
            }
    return out


def image_recall(rows, share, t: float = MAIN_T, n_boot: int = N_BOOT, seed: int = SEED, *,
                 edited: Sequence[str] = EDITED_SOURCES, cluster_of=None):  # fmt: skip
    """2a: share of edited images whose report makes at least one right region claim (``edited``:
    the parts that have a mask)."""
    out = {}
    for p in (*edited, "all"):
        sel = [r for r in rows if r["part"] in edited and p in ("all", r["part"])]
        hit = [int(any(share(r, rid) >= t for rid in r["slots"])) for r in sel]
        out[p] = _rate(hit, [1] * len(sel), n_boot, seed, _clusters(sel, cluster_of))
    return out


def region_recall(
    rows: Sequence[Mapping[str, Any]],
    components: Mapping[str, Mapping[str, Any]],
    t: float = MAIN_T,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    *,
    edited: Sequence[str] = EDITED_SOURCES,
    cluster_of: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """2b: found true regions / true regions. ``components[uid]`` holds ``sizes`` (pixels of each
    scored component), ``small`` (components below the size floor) and ``inside`` (region id ->
    share of its box inside each scored component)."""
    out = {}
    for p in (*edited, "all"):
        found, true, small, sel = [], [], 0, []
        for r in rows:
            if r["part"] not in edited or p not in ("all", r["part"]):
                continue
            sel.append(r)
            comp = components.get(r["uid"], {"sizes": [], "small": 0, "inside": {}})
            small += int(comp["small"])
            k = len(comp["sizes"])
            hit = [any(rid is not None and comp["inside"].get(rid, [0.0] * k)[j] >= t
                       for rid in r["slots"]) for j in range(k)]  # fmt: skip
            found.append(sum(hit))
            true.append(k)
        out[p] = {**_rate(found, true, n_boot, seed, _clusters(sel, cluster_of)),
                  "small_components": small}  # fmt: skip
    return out


def mllm_rows(per_image: Sequence[Mapping[str, str]], flagged: set[str]) -> dict[str, Any]:
    """Item 5: ours, the image-shown MLLM (first box) and the MLLM with all boxes, on the same
    unflagged P6_mllm images, from the ablation-5 per-image CSV."""
    by: dict[str, dict[str, Mapping[str, str]]] = {}
    for r in per_image:
        by.setdefault(r["variant"], {})[r["uid"]] = r
    uids = sorted(u for u in by["image_baseline"] if u not in flagged)
    out: dict[str, Any] = {"images": len(uids)}
    for v in ("grounded_final", "image_baseline", "image_baseline_all_boxes"):
        col = {k: [int(by[v][u][k]) for u in uids] for k in COUNT_KEYS}
        out[v] = {
            "checkable": sum(col["checkable"]),
            "wrong": sum(col["wrong"]),
            "hr_gt": _rate(col["wrong"], col["checkable"], N_BOOT, SEED),
            "verdict_error": _rate(col["verdict_wrong"], [1] * len(uids), N_BOOT, SEED),
            "region_error": _rate(col["region_wrong"], col["region_checkable"], N_BOOT, SEED),
        }
    return out


def concentrates(
    reports: Mapping[str, Mapping[str, Any] | None],
    records: Mapping[str, Any],
    keep: Callable[[Mapping[str, Any], Mapping[str, Any]], bool] | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Item 6: claims saying the evidence 'concentrates' in cited E regions; the summed
    attribution mass of those regions against their summed area share."""
    per_image = []  # (claims, at or below the area share, mass 0.00)
    for u, rep in sorted(reports.items()):
        n = below = zero = 0
        known = v1.entries(records[u])
        for c in (rep or {}).get("claims", []):
            regs = [known[i] for i in (str(j) for j in c.get("evidence_ids") or [])
                    if i.startswith("E") and i in known]  # fmt: skip
            if not regs or not CONCENTRATES.search(str(c.get("text", ""))):
                continue
            if keep is not None and not keep(c, records[u]):
                continue
            mass = sum(float(e.get("attr_mass", 0.0)) for e in regs)
            area = sum(float(e.get("area_pct", 0.0)) for e in regs) / 100
            n, below, zero = n + 1, below + int(mass <= area), zero + int(mass == 0)
        per_image.append((n, below, zero))
    n, below, zero = (np.array([x[i] for x in per_image]) for i in range(3))
    return {
        "reports": len(per_image),
        "claims": int(n.sum()),
        "at_or_below_area": _rate(below, n, n_boot, seed),
        "mass_zero": _rate(zero, n, n_boot, seed),
    }


def template_rows(uids, records, labels, parts) -> list[dict[str, Any]]:
    """The fixed template (``variants.template_report``), rebuilt from each evidence record."""
    return [image_row(u, variants.template_report(records[u]), records[u], labels[u], parts[u])
            for u in uids]  # fmt: skip


def confident_regions(record: Mapping[str, Any]) -> list[str]:
    """E regions with ``mask_conf`` >= the verifier threshold, largest ``area_pct`` first (ties:
    record order)."""
    regs = [e for e in record.get("regions", [])
            if e["id"].startswith("E") and float(e.get("mask_conf", 0.0)) >= v1.TAU_E]  # fmt: skip
    return [e["id"] for e in sorted(regs, key=lambda e: -float(e.get("area_pct", 0.0)))]


def largest_rows(ours, records) -> list[dict[str, Any]]:
    """T-largest (later 29 Dec amendment): one region claim, for the largest confident E region;
    the verdict claims are the template's, which equal ours."""
    return [{**r, "slots": confident_regions(records[r["uid"]])[:1]} for r in ours]


def same_count_rows(ours, records) -> tuple[list[dict[str, Any]], int]:
    """T-same-count (a diagnostic, it uses our claim counts): the largest confident E regions, as
    many as our report has region claims; a missing one is an empty box (wrong). Returns the
    rows and the number of missing claims."""
    rows, short = [], 0
    for r in ours:
        k, top = len(r["slots"]), confident_regions(records[r["uid"]])
        short += max(0, k - len(top))
        rows.append({**r, "slots": top[:k] + [None] * max(0, k - len(top))})
    return rows, short


def paired_by_source(a, share_a, b, share_b, t=MAIN_T, n_boot=N_BOOT, seed=SEED):
    """Per source and in total: rows ``a`` minus rows ``b`` (same images, same order), in region
    error and HR-GT, with image-paired bootstrap intervals."""
    out = {}
    for p in (*SOURCES, "all"):
        idx = [i for i, r in enumerate(a) if p in ("all", r["part"])]
        ca = [counts(a[i], share_a, t) for i in idx]
        cb = [counts(b[i], share_b, t) for i in idx]
        col = lambda c, k: [x[k] for x in c]  # noqa: E731
        out[p] = {
            "region_error": paired_diff_ci(col(ca, "region_wrong"), col(ca, "region_checkable"),
                                           col(cb, "region_wrong"), col(cb, "region_checkable"),
                                           n_boot, seed),
            "hr_gt": paired_diff_ci(col(ca, "wrong"), col(ca, "checkable"),
                                    col(cb, "wrong"), col(cb, "checkable"), n_boot, seed),
        }  # fmt: skip
    return out


def post_hoc_templates(ours, tmpl, records, own, whole, components, n_boot=N_BOOT, seed=SEED):
    """The later 29 Dec 2026 amendment: T-largest and T-same-count at every threshold, by source,
    their recall, and ours minus each reference (template, both new ones, whole-image box 3a)."""
    largest = largest_rows(ours, records)
    same, short = same_count_rows(ours, records)
    refs = {"template": (tmpl, own), "largest": (largest, own), "same_count": (same, own),
            "whole_image_3a": (ours, whole)}  # fmt: skip
    return {
        "same_count_missing_claims": short,
        "scores": {str(t): {"largest": by_source(largest, own, t, n_boot, seed),
                            "same_count": by_source(same, own, t, n_boot, seed)}
                   for t in THRESHOLDS},
        "image_recall": {"largest": image_recall(largest, own, MAIN_T, n_boot, seed),
                         "same_count": image_recall(same, own, MAIN_T, n_boot, seed)},
        "region_recall": (
            {"largest": region_recall(largest, components, MAIN_T, n_boot, seed),
             "same_count": region_recall(same, components, MAIN_T, n_boot, seed)}
            if components is not None else "pending: notebook 37"),
        "ours_minus": {str(t): {name: paired_by_source(ours, own, rows, sh, t, n_boot, seed)
                                for name, (rows, sh) in refs.items()}
                       for t in THRESHOLDS},
    }  # fmt: skip


def reproduce(rows_ours, rows_template, shares, hashed) -> dict[str, Any]:
    """Local scoring against the hashed CP6 HR-GT (STOP on any difference)."""
    out = {}
    for name, rows, key in (("ours", rows_ours, "grounded_final"),
                            ("template", rows_template, "template_fixed")):  # fmt: skip
        c = [counts(r, region_share(shares)) for r in rows]
        got = (sum(x["checkable"] for x in c), sum(x["wrong"] for x in c))
        want = (hashed[key]["checkable_claims"], hashed[key]["wrong_claims"])
        if got != want:
            raise RuntimeError(f"{name}: local {got} != hashed {want}: stop")
        out[name] = {"checkable": got[0], "wrong": got[1]}
    return out


def run(
    results: Sequence[Mapping[str, Any]],
    records: Mapping[str, Any],
    labels: Mapping[str, str],
    index: Mapping[str, Mapping[str, Any]],
    flagged: set[str],
    shares: Mapping[str, Mapping[str, float]],
    hashed: Mapping[str, Any],
    per_image: Sequence[Mapping[str, str]],
    concentrates_sets: Mapping[str, tuple[Sequence[str], Callable | None]],
    components: Mapping[str, Mapping[str, Any]] | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Every item of the 29 Dec 2026 amendment; ``components`` (notebook 37) is optional, and
    item 2b is marked pending without it."""
    part = {u: r["part"] for u, r in index.items()}
    area = {u: r.get("area_fraction") for u, r in index.items()}
    uids = sorted(u for u in records if u not in flagged)
    by = {r["uid"]: r for r in results}
    ours = [image_row(u, by[u]["final_report"], records[u], labels[u], part[u]) for u in uids]
    tmpl = template_rows(uids, records, labels, part)
    own, whole = region_share(shares), whole_image_share(area)
    out: dict[str, Any] = {"reproduce": reproduce(ours, tmpl, shares, hashed), "images": len(uids)}
    out["by_source"] = {"ours": by_source(ours, own, MAIN_T, n_boot, seed),
                        "template": by_source(tmpl, own, MAIN_T, n_boot, seed)}  # fmt: skip
    out["claims_per_report"] = {
        "ours": claims_per_report(ours),
        "template": claims_per_report(tmpl),
    }
    out["image_recall"] = {"ours": image_recall(ours, own, MAIN_T, n_boot, seed),
                           "template": image_recall(tmpl, own, MAIN_T, n_boot, seed)}  # fmt: skip
    out["region_recall"] = (
        {
            "ours": region_recall(ours, components, MAIN_T, n_boot, seed),
            "template": region_recall(tmpl, components, MAIN_T, n_boot, seed),
        }  # fmt: skip
        if components is not None
        else "pending: notebook 37"
    )
    c_own = [counts(r, own) for r in ours]
    c_whole = [counts(r, whole) for r in ours]
    out["whole_image"] = {
        "same_claims": by_source(ours, whole, MAIN_T, n_boot, seed),
        "one_per_image": by_source(one_whole_box(ours), whole, MAIN_T, n_boot, seed),
        "ours_minus_same_claims_region_error": paired_diff_ci(
            [x["region_wrong"] for x in c_own],
            [x["region_checkable"] for x in c_own],
            [x["region_wrong"] for x in c_whole],
            [x["region_checkable"] for x in c_whole],
            n_boot,
            seed,
        ),
    }
    out["thresholds"] = {
        str(t): {"ours": summary(ours, own, t, n_boot, seed),
                 "template": summary(tmpl, own, t, n_boot, seed),
                 "whole_image_same_claims": summary(ours, whole, t, n_boot, seed)}
        for t in THRESHOLDS
    }  # fmt: skip
    out["post_hoc_templates"] = post_hoc_templates(ours, tmpl, records, own, whole, components,
                                                   n_boot, seed)  # fmt: skip
    out["mllm"] = mllm_rows(per_image, flagged)
    out["concentrates"] = {
        name: concentrates({u: by[u]["final_report"] for u in sel}, records, keep, n_boot, seed)
        for name, (sel, keep) in concentrates_sets.items()
    }
    return out


# ---------------------------------------------------------------- driver (Codex on #224)

INPUTS = {  # relative to the Drive runs folder; notebook 37's file is optional (item 2b)
    "records": "verifier_v2/p6_evidence_records_seed{seed}.jsonl",
    "region_truth": "verifier_v2/p6_region_truth_seed{seed}.csv",
    "true_regions": "verifier_v2/p6_true_regions_seed{seed}.json",
    "reports": "cp6/p6_grounded_reports_seed{seed}.jsonl",
    "cp6_analysis": "cp6/cp6_analysis_seed{seed}.json",
    "ablation5": "cp6/ablation5_per_image_seed{seed}.csv",
    "index": "explain/p6_unified_ctx_seed{seed}/p6_records.jsonl",
}


def load_inputs(runs: Path, seed: int = SEED) -> dict[str, Any]:
    """Every input of :func:`run` from the runs folder (notebook 36's export, the CP6 files,
    notebook 14's P6 index and, when present, notebook 37's true regions)."""
    from eviground.explain import verifier_v2
    from reporting import claimflow, verifier_eval  # local: verifier_eval pulls in v2

    p = {k: runs / v.format(seed=seed) for k, v in INPUTS.items()}
    ev = [json.loads(line) for line in p["records"].read_text().splitlines() if line.strip()]
    shares: dict[str, dict[str, float]] = {}
    with open(p["region_truth"], newline="") as fh:
        for r in csv.DictReader(fh):
            shares.setdefault(r["uid"], {})[r["region"]] = float(r["inside_share"])
    with open(p["ablation5"], newline="") as fh:
        per_image = list(csv.DictReader(fh))
    index = [json.loads(line) for line in p["index"].read_text().splitlines() if line.strip()]
    records = {e["uid"]: e["evidence"] for e in ev}
    _, eval_uids = verifier_eval.split(sorted(records))
    return {
        "results": claimflow.read_reports(p["reports"].read_text()),
        "records": records,
        "labels": {e["uid"]: e["label"] for e in ev},
        "index": {r["uid"]: r for r in index},
        "flagged": {e["uid"] for e in ev if e["flagged"]},
        "shares": shares,
        "hashed": json.loads(p["cp6_analysis"].read_text())["hr_gt"]["P6"],
        "per_image": per_image,
        "concentrates_sets": {
            "reviewer_eval_v2": (
                eval_uids,
                lambda c, rec: not verifier_v2.check_claim(c, rec)["errors"],
            ),
            "all_final_v1": (sorted(records), None),
        },  # fmt: skip
        "components": (
            json.loads(p["true_regions"].read_text())["images"]
            if p["true_regions"].exists()
            else None
        ),  # fmt: skip
        "sha256": {
            k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in p.items() if v.exists()
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m reporting.report_scores --runs "<Drive>/Paper 1/runs"`` writes every item of the
    29 Dec 2026 amendment to ``report_scores/report_scores_seed42.json`` under the runs folder."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    inp = load_inputs(a.runs)
    sha = inp.pop("sha256")
    out = run(**inp, n_boot=a.n_boot)
    out["inputs_sha256"] = sha
    dest = a.out or a.runs / "report_scores" / f"report_scores_seed{SEED}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"wrote {dest} | reproduced {out['reproduce']} | region recall "
          f"{'pending' if isinstance(out['region_recall'], str) else 'computed'}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
