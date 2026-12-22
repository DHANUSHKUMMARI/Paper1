"""Claim flow and the evidence-record example from CP6's per-report file (post hoc, 22 Dec 2026).

Dhanush, 22 Dec 2026 (ANALYSIS_PLAN amendment): ``p6_grounded_reports_seed42.jsonl`` and notebook
14's evidence bundles have no SHA-256 in tag ``v1.0-results``. They are used for the claim flow
and the record example only after they reproduce what the tag does hash:

1. the reports reproduce every hashed CP6 count exactly (``reproduce``);
2. the claim-flow split of checkable claims sums exactly to the hashed HR-GT totals of the first
   pass (no verifier) and the final reports (``claim_split``);
3. the record example's JSON panel and report numbers equal its bundle and report, and its ticks
   and crosses are recomputed by running the verifier (``record_checks``).

Any difference STOPs. Their SHA-256 values go into the figures manifest marked ``POST_HOC``.

Claim identity across retries: a retry rewrites the whole report, so a rejected claim cannot be
matched one-to-one to a claim of the final report. The flow is therefore counted as: first pass
= accepted at once + rejected; final = kept unchanged (equal to a first-pass accepted claim) +
written in a retry; ``dropped`` = the verifier's count of claims still failing after the last
retry (a subset of the rejected claims).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from eviground.explain import cp6analysis, verifier

POST_HOC = "post hoc, verified by reproduction, not in the tag"
FIRST_PASS_KEYS = (
    "claims",
    "passed",
    "gr",
    "hr_e",
    "unparsed_first_answers",
    "verdict_mismatch_first_answers",
    "confidence_mismatch_first_answers",
    "limitation_claims",
    "rejections_by_rule",
    "rejections_by_rule_and_region",
)
GROUPS = ("accepted", "rejected", "kept", "rewritten", "accepted_rewritten")
STAT_KEYS = ("bbox", "area_pct", "freq_anomaly", "noise_anomaly")  # recomputable from image + mask
NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


class Stop(AssertionError):
    """A post-hoc input does not reproduce the tagged values: nothing is drawn."""


def _stop(msg: str) -> None:
    raise Stop(f"STOP: {msg}")


def read_reports(text: str) -> list[dict[str, Any]]:
    """The per-report entries of the JSONL text, one per image (a repeated uid STOPs)."""
    out = [json.loads(line) for line in text.splitlines() if line.strip()]
    if len({r["uid"] for r in out}) != len(out):
        _stop("an image has more than one grounded entry")
    return out


def reproduce(
    results: Sequence[Mapping[str, Any]],
    cp6_reports: Mapping[str, Any],
    cp6_analysis: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Recompute, from the reports, every CP6 count the tag hashes; STOP on any difference. Each
    report's stored first-pass checks must first equal a verifier rerun on its first report and
    evidence record, so the groups later read from them are the verifier's. Returns the
    recomputed counts (first pass, rejected, dropped, retries, final check)."""
    stale = [
        r["uid"]
        for r in results
        if _norm(r["first_checks"])
        != _norm(
            verifier.verify(r["first_report"], records[r["uid"]]) if r["first_report"] else None
        )
    ]
    if stale:
        _stop(
            f"{len(stale)} stored first-pass checks differ from a verifier rerun, e.g. {stale[:3]}"
        )
    fp = verifier.first_pass_metrics(results)
    want = cp6_reports["first_pass_p6"]
    bad = [k for k in FIRST_PASS_KEYS if fp[k] != want[k]]
    retries = {str(k): v for k, v in sorted(Counter(r["retries"] for r in results).items())}
    dropped = sum(int(r["dropped_claims"]) for r in results)
    final = cp6analysis.final_check(results, records)
    want_final = cp6_analysis["criterion_1_final_reports"]
    bad += [f"final.{k}" for k in want_final if final.get(k) != want_final[k]]
    if retries != {str(k): v for k, v in cp6_reports["retries"].items()}:
        bad.append("retries")
    if dropped != cp6_reports["dropped_claims"]:
        bad.append("dropped_claims")
    if bad:
        _stop(f"the reports file does not reproduce the tagged CP6 counts: {bad}")
    return {
        "first_pass_claims": fp["claims"],
        "accepted": fp["passed"],
        "rejected": fp["claims"] - fp["passed"],
        "dropped": dropped,
        "retries": retries,
        "final_claims": final["claims"],
        "final_failing": final["failing_claims"],
        "reports": len(results),
    }


def _norm(checks: Mapping[str, Any] | None) -> str:
    """A verifier result as comparable text (error tuples and lists alike)."""
    return json.dumps(checks, sort_keys=True, default=list)


def _key(claim: Mapping[str, Any]) -> str:
    return json.dumps(claim, sort_keys=True)


def _boxes(claim: Mapping[str, Any], known, gt_mask) -> tuple[int, int]:
    """(checkable boxes, wrong boxes) of one claim, exactly as ``verifier.hr_gt_counts``."""
    boxes, _ = verifier._claim_boxes(claim, known)
    inside = [0.0 if gt_mask is None else verifier.box_inside_fraction(b, gt_mask) for b in boxes]
    return len(boxes), sum(f < verifier.BOX_INSIDE_MIN for f in inside)


def _groups(r: Mapping[str, Any]) -> dict[str, list[Mapping[str, Any]]]:
    """The claims of one report in the flow groups (see the module docstring); accepted =
    kept + accepted_rewritten (accepted at once, then gone from the final report in a retry)."""
    checks = r["first_checks"]
    accepted = list(checks["passed"])
    left = Counter(_key(c) for c in accepted)
    kept, rewritten = [], []
    for c in r["final_report"]["claims"]:
        if left[_key(c)] > 0:
            left[_key(c)] -= 1
            kept.append(c)
        else:
            rewritten.append(c)
    gone = []
    for c in accepted:  # what ``left`` still holds was accepted but is not in the final report
        if left[_key(c)] > 0:
            left[_key(c)] -= 1
            gone.append(c)
    return {
        "accepted": accepted,
        "rejected": [f["claim"] for f in checks["failed"]],
        "kept": kept,
        "rewritten": rewritten,
        "accepted_rewritten": gone,  # accepted at once, then gone from the final report
    }


def _tally(groups, known, mask) -> dict[str, list[int]]:
    """Per group: [claims, claims without limitation, checkable boxes, wrong boxes]."""
    out = {}
    for name, claims in groups.items():
        boxes = [_boxes(c, known, mask) for c in claims]
        out[name] = [
            len(claims),
            sum(c.get("claim_type") != "limitation" for c in claims),
            sum(b[0] for b in boxes),
            sum(b[1] for b in boxes),
        ]
    return out


def _report_counts(r: Mapping[str, Any], label: str, mask, record) -> tuple[dict, dict[str, int]]:
    """One report's flow groups (``_tally``) and its wrong verdict per stage; STOPs unless the
    groups of each stage add up to that stage's ``hr_gt_counts``."""
    u = r["uid"]
    if r["first_report"] is None or r["final_report"] is None:
        _stop(f"{u}: a report is missing")
    t = _tally(_groups(r), verifier.entries(record), mask)
    wrong = {}
    for stage, rep, parts in (
        ("first", r["first_report"], ("accepted", "rejected")),
        ("final", r["final_report"], ("kept", "rewritten")),
    ):
        c = verifier.hr_gt_counts(rep, label, mask, record)
        groups = tuple(sum(t[p][i] for p in parts) for i in (2, 3))
        if (c["region_checkable"], c["region_wrong"]) != groups:
            _stop(f"{u}: the {stage} groups do not add up to its HR-GT counts")
        wrong[stage] = c["verdict_wrong"]
    return t, wrong


def claim_split(
    results: Sequence[Mapping[str, Any]],
    label: Mapping[str, str],
    mask: Mapping[str, np.ndarray | None],
    records: Mapping[str, Mapping[str, Any]],
    flagged: Collection[str],
    hashed_hr_gt: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """The flow groups on the images with unflagged masks, each with its checkable and wrong
    claims against the ground truth (the verdict counted once per report, as in HR-GT). STOPs
    unless each report's groups add up to its ``hr_gt_counts`` and the totals equal the hashed
    HR-GT of the first pass (``no_verifier``) and the final reports (``grounded_final``)."""
    tot = {g: [0, 0, 0, 0] for g in GROUPS}
    verdict = {"first": [0, 0], "final": [0, 0]}
    dropped = images = 0
    for r in results:
        u = r["uid"]
        if u in flagged:
            continue
        images += 1
        t, wrong_verdict = _report_counts(r, label[u], mask[u], records[u])
        for stage in ("first", "final"):
            verdict[stage][0] += 1
            verdict[stage][1] += wrong_verdict[stage]
        for g in GROUPS:
            tot[g] = [a + b for a, b in zip(tot[g], t[g], strict=True)]
        dropped += int(r["dropped_claims"])
    out = {
        "images": images,
        "groups": {
            g: dict(zip(("claims", "claims_no_limitation", "checkable", "wrong"), v, strict=True))
            for g, v in tot.items()
        },
        "verdict": {s: {"checkable": v[0], "wrong": v[1]} for s, v in verdict.items()},
        "dropped": dropped,
    }
    acc, kept, gone = (out["groups"][g] for g in ("accepted", "kept", "accepted_rewritten"))
    if any(acc[k] != kept[k] + gone[k] for k in acc):
        _stop("accepted claims are not kept + accepted-then-rewritten")
    for stage, parts, variant in (
        ("first", ("accepted", "rejected"), "no_verifier"),
        ("final", ("kept", "rewritten"), "grounded_final"),
    ):
        checkable = out["verdict"][stage]["checkable"] + sum(
            out["groups"][p]["checkable"] for p in parts
        )
        wrong = out["verdict"][stage]["wrong"] + sum(out["groups"][p]["wrong"] for p in parts)
        want = hashed_hr_gt[variant]
        if (checkable, wrong, images) != (
            want["checkable_claims"],
            want["wrong_claims"],
            want["images"],
        ):
            _stop(
                f"{stage}: {wrong} wrong of {checkable} checkable on {images} images, tagged "
                f"{want['wrong_claims']} of {want['checkable_claims']} on {want['images']}"
            )
        out[stage] = {"checkable": checkable, "wrong": wrong}
    return out


def numbers(text: str) -> list[float]:
    """Every number written in ``text`` (integers and decimals, signed)."""
    return [float(x) for x in NUM.findall(text)]


def _values(obj: Any) -> set[float]:
    """Every number inside a JSON-like object (keys excluded)."""
    if isinstance(obj, bool):
        return set()
    if isinstance(obj, (int, float)):
        return {float(obj)}
    if isinstance(obj, Mapping):
        return set().union(*(_values(v) for v in obj.values())) if obj else set()
    if isinstance(obj, (list, tuple)):
        return set().union(*(_values(v) for v in obj)) if obj else set()
    if isinstance(obj, str):
        return set(numbers(obj))
    return set()


def record_checks(
    result: Mapping[str, Any],
    record: Mapping[str, Any],
    json_text: str,
    report_text: str,
) -> list[dict[str, Any]]:
    """The record example's checks (STOP on any failure): the verifier, rerun on every first-pass
    claim, gives the stored pass/fail and errors; the final report passes; every number of the JSON
    panel is a value of the evidence record and every number of the report panel is in the report.
    Returns the first-pass claims with their recomputed errors (the ticks and crosses)."""
    stored_fail = {
        _key(f["claim"]): [list(e) for e in f["errors"]] for f in result["first_checks"]["failed"]
    }
    marks = []
    for c in result["first_report"]["claims"]:
        errors = [list(e) for e in verifier.check_claim(c, record)]
        if errors != stored_fail.get(_key(c), []):
            _stop(f"verifier rerun differs from the stored check: {c['text'][:60]!r}")
        marks.append({"claim": c, "errors": errors})
    final = verifier.verify(result["final_report"], record)
    if final["failed"] or final["verdict_error"] or final["confidence_error"]:
        _stop("the final report of the record example does not pass the verifier")
    rec_values = _values(record)
    extra = [x for x in numbers(json_text) if x not in rec_values]
    if extra:
        _stop(f"JSON panel numbers not in the evidence record: {extra[:5]}")
    rep_values = (
        _values(result["first_report"])
        | _values(result["final_report"])
        | _values({"retries": result["retries"], "dropped": result["dropped_claims"]})
    )
    extra = [x for x in numbers(report_text) if x not in rep_values]
    if extra:
        _stop(f"report panel numbers not in the report: {extra[:5]}")
    return marks


def record_pool(results: Iterable[Mapping[str, Any]], flagged: Collection[str]) -> list[str]:
    """The record-example pool (17 Dec 2026 rule, narrowed 22 Dec 2026): unflagged P6 images whose
    first pass has at least one claim accepted at once and at least one claim rejected and then
    dropped, and whose first-pass or final report cites an E region."""

    def cites_e(r: Mapping[str, Any]) -> bool:
        claims = [*r["first_report"]["claims"], *r["final_report"]["claims"]]
        return any(str(e).startswith("E") for c in claims for e in c.get("evidence_ids") or [])

    return sorted(
        r["uid"]
        for r in results
        if r["uid"] not in flagged
        and r["first_checks"]["passed"]
        and int(r["dropped_claims"]) >= 1
        and cites_e(r)
    )


def eligible_before_narrowing(
    results: Iterable[Mapping[str, Any]], flagged: Collection[str]
) -> int:
    """The pool size under the 17 Dec 2026 rule (no E-region condition), for the caption."""
    return sum(
        1
        for r in results
        if r["uid"] not in flagged and r["first_checks"]["passed"] and int(r["dropped_claims"]) >= 1
    )


def recompute_region_stats(image: np.ndarray, region_mask: np.ndarray) -> dict[str, Any]:
    """The image-derived numbers of one region (``STAT_KEYS``), as notebook 14 stored them:
    ``regions.region_stats`` on ``regions.image_maps(image)``, floats rounded to 2 decimals."""
    from eviground.explain import regions

    maps = regions.image_maps(image)
    shape = np.asarray(image).shape[:2]
    stats = regions.region_stats(region_mask, np.zeros(shape), np.zeros(shape), maps)
    return {k: (round(float(stats[k]), 2) if k != "bbox" else list(stats[k])) for k in STAT_KEYS}


def region_mismatches(
    uid: str, record: Mapping[str, Any], region_masks: Mapping[str, np.ndarray], image: np.ndarray
) -> list[dict[str, Any]]:
    """Every stored region value (``STAT_KEYS``) of one record that its image and region mask do
    not reproduce (E4 check, Dhanush 22 Dec 2026); a region mask whose shape is not the image's
    is a mismatch too."""
    out = []
    for e in record.get("regions", []):
        m = region_masks.get(e["id"])
        if m is None or m.shape != np.asarray(image).shape[:2]:
            out.append(
                {"uid": uid, "id": e["id"], "key": "mask", "stored": None, "recomputed": None}
            )
            continue
        got = recompute_region_stats(image, m)
        out += [
            {"uid": uid, "id": e["id"], "key": k, "stored": e[k], "recomputed": got[k]}
            for k in STAT_KEYS
            if (list(e[k]) if k == "bbox" else e[k]) != got[k]
        ]
    return out


def corrected_records(
    records: Mapping[str, Mapping[str, Any]], mismatches: Iterable[Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """The records with every mismatching value replaced by the recomputed one."""
    out = {u: json.loads(json.dumps(r)) for u, r in records.items()}
    for m in mismatches:
        if m["key"] == "mask":
            continue
        for e in out[m["uid"]]["regions"]:
            if e["id"] == m["id"]:
                e[m["key"]] = m["recomputed"]
    return out


def stats_impact(
    results: Sequence[Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
    fixed: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """What the corrected records would change: the first-pass metrics and the final check
    with the verifier rerun on both. HR-GT uses only the region boxes, so it changes exactly
    when a box changes (``boxes_changed``)."""

    def metrics(recs):
        rerun = [
            {**r, "first_checks": verifier.verify(r["first_report"], recs[r["uid"]])}
            for r in results
        ]
        return verifier.first_pass_metrics(rerun), cp6analysis.final_check(results, recs)

    (fp0, fc0), (fp1, fc1) = metrics(records), metrics(fixed)
    return {
        "first_pass_changed": {k: [fp0[k], fp1[k]] for k in FIRST_PASS_KEYS if fp0[k] != fp1[k]},
        "final_check_changed": {k: [fc0[k], fc1[k]] for k in fc0 if fc0[k] != fc1[k]},
        "boxes_changed": sum(
            e0["bbox"] != e1["bbox"]
            for u in records
            for e0, e1 in zip(
                records[u].get("regions", []), fixed[u].get("regions", []), strict=True
            )
        ),
    }
