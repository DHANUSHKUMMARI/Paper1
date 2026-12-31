"""A1 on OpenSDID (plan of 30 Dec 2026; how it is computed: amendment of 31 Dec 2026, written before
notebook 44 runs). The three report systems (the language model with verifier v1, the largest-region
template and the original template) are scored on the frozen images with ``reporting.report_scores``
only; nothing here is a new scoring rule. CPU only, no language-model call.

``part`` of a row is the image's class (``edited``, ``generated``, ``real``); only ``edited`` images
have a mask, so every region claim on the other two classes counts as wrong (``hr_gt_counts``: no
mask, nothing inside). Every interval is clustered by source-photo id.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from eviground.explain import evidence, variants
from eviground.explain import verifier as v1
from reporting import report_scores as rs

SYSTEMS = ("language_model", "largest", "template")
EDITED = ("edited",)
LABELS = ("edited", "generated", "real")
PRIMARY = "largest minus language_model, region error, partial fakes, 10% rule"


def _true_verdict(record: Mapping[str, Any], label: str) -> int:
    return int(record["verdict"] != v1.TRUE_VERDICT[label])


def system_rows(
    reports: Mapping[str, Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, str],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """The rows of the three systems (uid order) and the template-verdict check (item 4).

    ``largest_rows`` copies the language model's verdict; where a final report is missing or its
    verdict differs from the record's, the record's verdict is used for both templates instead."""
    uids = sorted(records)
    lm = [rs.image_row(u, reports[u].get("final_report"), records[u], labels[u], labels[u])
          for u in uids]  # fmt: skip
    missing = [u for u in uids if reports[u].get("final_report") is None]
    differ = [u for u in uids if u not in set(missing)
              and reports[u]["final_report"].get("verdict") != records[u]["verdict"]]  # fmt: skip
    fixed = set(missing) | set(differ)
    largest = [
        {**r, "verdict_wrong": _true_verdict(records[r["uid"]], labels[r["uid"]])}
        if r["uid"] in fixed else r
        for r in rs.largest_rows(lm, records)
    ]  # fmt: skip
    tmpl = rs.template_rows(uids, records, labels, labels)
    want = {u: _true_verdict(records[u], labels[u]) for u in uids}
    tmpl_off = [r["uid"] for r in tmpl if r["verdict_wrong"] != want[r["uid"]]]
    if tmpl_off:
        raise RuntimeError(f"{len(tmpl_off)} template verdicts differ from the record's: stop")
    check = {
        "final_reports_missing": len(missing),
        "final_verdict_differs_from_record": len(differ),
        "templates_given_the_record_verdict": len(fixed),
        "examples": sorted(fixed)[:5],
    }
    return {"language_model": lm, "largest": largest, "template": tmpl}, check


def template_report_largest(record: Mapping[str, Any]) -> dict[str, Any]:
    """The largest-region template as a report (for the ``hr_gt_counts`` sample check only): the
    record's verdict and one edited-region claim for the largest confident E region, if any."""
    top = rs.confident_regions(record)[:1]
    claims = [{"claim_type": "edited_region", "evidence_ids": top}] if top else []
    return {"verdict": record["verdict"], "claims": claims}


def sample_check(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    reports: Mapping[str, Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, str],
    shares: Mapping[str, Mapping[str, float]],
    masks: Mapping[str, np.ndarray | None],
) -> dict[str, Any]:
    """Item 3: on the sampled images (``masks``: uid -> boolean mask, None without one), the slot
    counts from the region-truth shares must equal ``verifier.hr_gt_counts`` for each system."""
    share = rs.region_share(shares)
    report_of = {
        "language_model": lambda u: reports[u].get("final_report"),
        "largest": lambda u: template_report_largest(records[u]),
        "template": lambda u: variants.template_report(records[u]),
    }
    keys = ("checkable", "wrong", "verdict_wrong", "region_checkable", "region_wrong")
    out: dict[str, Any] = {}
    for name, sys_rows in rows.items():
        by = {r["uid"]: r for r in sys_rows}
        diff = []
        for u, mask in masks.items():
            got = rs.counts(by[u], share, rs.MAIN_T)
            want = v1.hr_gt_counts(report_of[name](u), labels[u], mask, records[u])
            if any(got[k] != want[k] for k in keys):
                diff.append(u)
        if diff:
            raise RuntimeError(f"{name}: {len(diff)} sampled images differ from hr_gt_counts "
                               f"(e.g. {diff[0]}): stop")  # fmt: skip
        out[name] = {"images": len(masks), "equal": True}
    return out


def _counts_claims(sel: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {
        "reports": len(sel),
        "region_claims": int(sum(len(r["slots"]) for r in sel)),
        "reports_without_region_claim": int(sum(not r["slots"] for r in sel)),
        "reports_with_region_claim": int(sum(bool(r["slots"]) for r in sel)),
    }


def _block(sel, share, truth, t, cluster_of, n_boot, seed) -> dict[str, Any]:
    """The numbers given for one system on partial fakes at one box rule (items 6-7)."""
    return {
        **_counts_claims(sel),
        "scores": rs.summary(sel, share, t, n_boot, seed, cluster_of),
        "image_recall": rs.image_recall(sel, share, t, n_boot, seed, edited=EDITED,
                                        cluster_of=cluster_of)["all"],
        "region_recall": rs.region_recall(sel, truth, t, n_boot, seed, edited=EDITED,
                                          cluster_of=cluster_of)["all"],
    }  # fmt: skip


def _diff(a, b, share, t, cluster_of, n_boot, seed) -> dict[str, Any] | None:
    ca, cb = [rs.counts(r, share, t) for r in a], [rs.counts(r, share, t) for r in b]
    assert [r["uid"] for r in a] == [r["uid"] for r in b]
    col = lambda c, k: [x[k] for x in c]  # noqa: E731
    return rs.paired_diff_ci(col(ca, "region_wrong"), col(ca, "region_checkable"),
                             col(cb, "region_wrong"), col(cb, "region_checkable"),
                             n_boot, seed, [cluster_of[r["uid"]] for r in a])  # fmt: skip


def decision(diff: Mapping[str, Any] | None) -> str:
    """Item 6: confirmed only if the whole CI is below 0."""
    if diff is None:
        return "not confirmed (no checkable region claim)"
    return "Template advantage confirmed" if diff["ci"][1] < 0 else "not confirmed"


def verdict_accuracy(rows, cluster_of, n_boot, seed, exclude=()) -> dict[str, Any]:
    """Item 9: share of right verdicts by class and over all images (``exclude``: uids left out)."""
    out = {}
    for p in (*LABELS, "all"):
        sel = [r for r in rows if r["uid"] not in exclude and p in ("all", r["part"])]
        right = [1 - r["verdict_wrong"] for r in sel]
        out[p] = rs._rate(right, [1] * len(sel), n_boot, seed, rs._clusters(sel, cluster_of))
    return out


def scores(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    truth: Mapping[str, Mapping[str, Any]],
    generator_of: Mapping[str, str],
    cluster_of: Mapping[str, Any],
    late: Sequence[str],
    n_boot: int = rs.N_BOOT,
    seed: int = rs.SEED,
) -> dict[str, Any]:
    """Items 6-9 from the system rows and the region truth (``truth[uid]``: ``shares``, ``sizes``,
    ``small``, ``inside`` and ``mask_share`` of each partial fake)."""
    share = rs.region_share({u: t["shares"] for u, t in truth.items()})
    pf = {n: [r for r in rs_ if r["part"] == "edited"] for n, rs_ in rows.items()}
    late = set(late)
    late_labels = Counter(r["part"] for r in rows["language_model"] if r["uid"] in late)
    out: dict[str, Any] = {"partial_fakes": len(pf["language_model"]), "by_rule": {}}
    for t in rs.THRESHOLDS:
        diff = _diff(pf["largest"], pf["language_model"], share, t, cluster_of, n_boot, seed)
        out["by_rule"][str(t)] = {
            "role": "primary" if t == rs.MAIN_T else "secondary (no decision)",
            "largest_minus_language_model_region_error": diff,
            "systems": {n: _block(pf[n], share, truth, t, cluster_of, n_boot, seed)
                        for n in SYSTEMS},
        }  # fmt: skip
    main = out["by_rule"][str(rs.MAIN_T)]["largest_minus_language_model_region_error"]
    out["primary"] = {"comparison": PRIMARY, **(main or {}), "decision": decision(main)}
    out["verdict_accuracy"] = {
        "all_images": {n: verdict_accuracy(r, cluster_of, n_boot, seed) for n, r in rows.items()},
        "without_late_reports": {n: verdict_accuracy(r, cluster_of, n_boot, seed, late)
                                 for n, r in rows.items()},
        "late_reports": {"images": len(late), "by_class": dict(late_labels),
                         "on_partial_fakes": late_labels.get("edited", 0)},
    }  # fmt: skip
    area = {u: t["mask_share"] for u, t in truth.items()}
    whole = rs.one_whole_box(pf["language_model"])
    out["descriptive"] = {
        "whole_image_box": {
            str(t): {"scores": rs.summary(whole, rs.whole_image_share(area), t, n_boot, seed,
                                          cluster_of),
                     "image_recall": rs.image_recall(whole, rs.whole_image_share(area), t, n_boot,
                                                     seed, edited=EDITED,
                                                     cluster_of=cluster_of)["all"]}
            for t in rs.THRESHOLDS
        },
        "by_editor": {
            g: {n: _block([r for r in pf[n] if generator_of[r["uid"]] == g], share, truth,
                          rs.MAIN_T, cluster_of, n_boot, seed) for n in SYSTEMS}
            for g in sorted({generator_of[r["uid"]] for r in pf["language_model"]})
        },
        "region_claims_without_mask": {
            n: {p: _counts_claims([r for r in rows[n] if r["part"] == p])
                for p in ("generated", "real")}
            for n in SYSTEMS
        },
    }  # fmt: skip
    return out


def verdict_passes(
    scoring: Mapping[str, Mapping[str, Any]],
    probs: Mapping[str, Mapping[str, float]],
    records: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, str],
) -> dict[str, Any]:
    """Item 5: images whose verdict differs between notebook 41's scoring pass (``scoring[uid]``:
    ``label_pred`` and ``probs``) and its bundle pass (the evidence records; ``probs[uid]``: the
    bundle's unrounded class probabilities). The two confusions are given apart, never mixed."""
    pred_key = {v: k for k, v in evidence.PRED_KEYS.items()}
    rows, conf_s, conf_b = [], Counter(), Counter()
    for u in sorted(records):
        a, b = scoring[u]["label_pred"], pred_key[records[u]["verdict"]]
        conf_s[f"{labels[u]} -> {a}"] += 1
        conf_b[f"{labels[u]} -> {b}"] += 1
        if a != b:
            pa, pb = scoring[u]["probs"], probs[u]
            cut = evidence.MASK_THRESHOLD
            side = (pa["edited"] >= cut) != (pb["edited"] >= cut)
            rows.append({
                "uid": u, "label": labels[u], "scoring_pass": a, "bundle_pass": b,
                "scoring_probs": dict(pa), "bundle_probs": dict(pb),
                "reason": ("P(edited) on opposite sides of 0.5 in the two passes" if side else
                           "P(edited) below 0.5 in both; real and generated swap order"),
            })  # fmt: skip
    diffs = [max(abs(scoring[u]["probs"][k] - probs[u][k]) for k in ("real", "generated", "edited"))
             for u in sorted(records)]  # fmt: skip
    return {
        "differ": len(rows),
        "differ_by_class": dict(Counter(r["label"] for r in rows)),
        "images": rows,
        "max_abs_probability_difference": float(max(diffs)) if diffs else None,
        "median_abs_probability_difference": float(np.median(diffs)) if diffs else None,
        "confusion_scoring_pass": dict(conf_s),
        "confusion_bundle_pass": dict(conf_b),
    }


def per_image(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    truth: Mapping[str, Mapping[str, Any]],
    generator_of: Mapping[str, str],
    cluster_of: Mapping[str, Any],
    late: Sequence[str],
) -> list[dict[str, Any]]:
    """Item 10: one row per image and system, enough to recompute every number above."""
    shares = {u: t["shares"] for u, t in truth.items()}
    late, out = set(late), []
    for name, sys_rows in rows.items():
        for r in sys_rows:
            u = r["uid"]
            row = {"uid": u, "system": name, "label": r["part"], "generator": generator_of[u],
                   "cluster": cluster_of[u], "late_report": u in late,
                   "verdict_wrong": r["verdict_wrong"], "slots": r["slots"],
                   # the largest-region template's rows keep the language model's claim count
                   "claims": None if name == "largest" else r["claims"],
                   "slot_shares": [0.0 if s is None else shares.get(u, {}).get(s, 0.0)
                                   for s in r["slots"]]}  # fmt: skip
            if u in truth:
                row["mask_share"] = truth[u]["mask_share"]
                row["true_regions"] = len(truth[u]["sizes"])
                k = len(truth[u]["sizes"])
                row["component_inside"] = {s: truth[u]["inside"].get(s, [0.0] * k)
                                           for s in r["slots"] if s is not None}  # fmt: skip
            out.append(row)
    return out
