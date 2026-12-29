"""The verifier v2 study (post hoc; ANALYSIS_PLAN amendment of 29 Dec 2026). CPU only, no language
model: v1 and v2 are run on the saved P6 reports.

- **Split:** 20% development (the lowest SHA-256 of ``"42:" + uid``), 80% evaluation; every result
  here is computed on the evaluation split only.
- **Mutation test:** five mutation types made on claims that pass both v1 and v2 unmodified; catch
  rate per type for v1 and v2, bootstrap 95% CI with the image as unit.
- **Newly rejected claims:** unmodified final claims that pass v1 and fail v2 (whether each is wrong
  is judged by reading); 30 drawn for reading.
- **Filtering:** v2 on the saved first pass and final reports (no rewrites).
- **HR-GT before and after filtering:** from the exported share of each region's box inside the true
  mask (notebook 36), with ``verifier.hr_gt_counts``'s rules; the hashed v1 values must reproduce.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from eviground.explain import prompts
from eviground.explain import verifier as v1
from eviground.explain import verifier_v2 as v2
from reporting import stats

SEED = 42
DEV_SHARE = 0.2
N_SHOW = 30
TYPES = (
    "M1 wrong number",
    "M2 right number, wrong field",
    "M3a non-existent identifier",
    "M3b uncited identifier",
    "M4 changed verdict",
    "M5 reversed direction",
)
DIRECTION = (
    ("high", "low"),
    ("higher", "lower"),
    ("strong", "weak"),
    ("stronger", "weaker"),
    ("increased", "decreased"),
    ("above", "below"),
)
VERDICT_WORD = {
    "real": "real",
    "fully_generated": "fully generated",
    "locally_edited": "locally edited",
}
VERDICT_PHRASE = {
    "real": "a real photograph",
    "fully_generated": "fully generated",
    "locally_edited": "locally edited",
}


# ------------------------------------------------------------------ split
def split(uids: Sequence[str], seed: int = SEED, share: float = DEV_SHARE) -> tuple[list, list]:
    """(development, evaluation) uids: the ``share`` with the lowest SHA-256 of ``seed:uid``."""
    order = sorted(uids, key=lambda u: hashlib.sha256(f"{seed}:{u}".encode()).hexdigest())
    k = round(share * len(order))
    return sorted(order[:k]), sorted(order[k:])


# ------------------------------------------------------------------ mutations
def _numbers(text: str) -> list[re.Match[str]]:
    scrubbed = re.sub(r"\b[PGEA]\w*\d+\b", lambda m: " " * len(m.group(0)), text)
    return list(v1.NUMBER.finditer(scrubbed))


def _decimals(token: str) -> int:
    return len(token.split(".")[1]) if "." in token else 0


def _fmt(x: float, dec: int) -> str:
    return f"{x:.{dec}f}"


def _all_values(record: Mapping[str, Any]) -> list[tuple[str, float]]:
    return [kv for e in v1.entries(record).values() for kv in v2._values_no_bbox(e)]


def _replace(text: str, m: re.Match[str], new: str, group: int = 1) -> str:
    return text[: m.start(group)] + new + text[m.end(group) :]


def _m1(text: str, ids: Sequence[str], record: Mapping[str, Any], rng: np.random.Generator):
    nums = _numbers(text)
    if not nums:
        return None
    m = nums[int(rng.integers(len(nums)))]
    q, pct, dec = float(m.group(1)), bool(m.group(2)), _decimals(m.group(1))
    step = 10.0**-dec if dec else 1.0
    x = round(q * 1.37 + 0.13, dec)
    vals = _all_values(record)
    while v1.number_matches(x, pct, vals) or v1.number_matches(x, pct, [("q", q)]):
        x = round(x + 7 * step, dec)
    return _replace(text, m, _fmt(x, dec))


def _m2(text: str, ids: Sequence[str], record: Mapping[str, Any], rng: np.random.Generator):
    nums = [m for m in _numbers(text) if not m.group(2)]
    if not nums:
        return None
    m = nums[int(rng.integers(len(nums)))]
    q, dec = float(m.group(1)), max(_decimals(m.group(1)), 2)
    known = v1.entries(record)
    vals = [kv for i in ids if i in known for kv in v2._values_no_bbox(known[i])]
    own = {k for k, v in vals if v1.number_matches(q, False, [(k, v)])}
    cands = sorted(
        {
            round(v, dec)
            for k, v in vals
            if k not in own and not v1.number_matches(round(v, dec), False, [("q", q)])
        }
    )
    return _replace(text, m, _fmt(cands[int(rng.integers(len(cands)))], dec)) if cands else None


def _ghost(tid: str, known: Mapping[str, Any]) -> str:
    prefix = "G" if tid == "PRED" else tid[0]
    return next(f"{prefix}{n}" for n in (9, 99, 999) if f"{prefix}{n}" not in known)


def _m3(text: str, ids: Sequence[str], record: Mapping[str, Any], rng: np.random.Generator,
        ghost: bool):  # fmt: skip
    named = list(v2.ID_IN_TEXT.finditer(text))
    if not named:
        return None
    m = named[int(rng.integers(len(named)))]
    tid, known = m.group(1), v1.entries(record)
    if ghost:
        return _replace(text, m, _ghost(tid, known))
    same = sorted(i for i in known if i[:1] == tid[:1] and i not in ids)
    other = same or sorted(i for i in known if i not in ids)
    return _replace(text, m, other[int(rng.integers(len(other)))]) if other else None


def _m4(text: str, ids: Sequence[str], record: Mapping[str, Any], rng: np.random.Generator):
    verdict = record.get("verdict")
    for p in v2.VERDICT_PHRASES.get(verdict, []):
        m = p.search(text)
        clause = v2.clause_at(text, m.start(), m.end()) if m else ""
        if m and v2.SUBJECT.search(clause) and not v2.NOT_ASSERTED.search(clause):
            others = [v for v in VERDICT_WORD if v != verdict]
            o = others[int(rng.integers(len(others)))]
            stated = re.match(v2.STATED, m.group(0), re.IGNORECASE)
            repl = f"{stated.group(0)} {VERDICT_WORD[o]}" if stated else VERDICT_PHRASE[o]
            return text[: m.start()] + repl + text[m.end() :]
    return None


def _m5(text: str, ids: Sequence[str], record: Mapping[str, Any], rng: np.random.Generator):
    pairs = [(w, z) for a, b in DIRECTION for w, z in ((a, b), (b, a))]
    hits = [(m, z) for w, z in pairs for m in re.finditer(rf"\b{w}\b", text, re.IGNORECASE)]
    if not hits:
        return None
    m, z = min(hits, key=lambda t: t[0].start())
    rep = z.capitalize() if m.group(0)[0].isupper() else z
    return text[: m.start()] + rep + text[m.end() :]


def mutate(
    claim: Mapping[str, Any], record: Mapping[str, Any], kind: str, rng: np.random.Generator
) -> dict[str, Any] | None:
    """One mutant of ``claim`` of type ``kind``, or None when the type does not apply."""
    text = str(claim.get("text", ""))
    ids = [str(i) for i in claim.get("evidence_ids") or []]
    if kind.startswith("M3"):
        new = _m3(text, ids, record, rng, ghost=kind.startswith("M3a"))
    else:
        make = {"M1": _m1, "M2": _m2, "M4": _m4, "M5": _m5}[kind[:2]]
        new = make(text, ids, record, rng)
    if new is None or new == text:
        return None
    return {**claim, "text": new}


def caught_v1(claim: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
    return bool(v1.check_claim(claim, record))


def caught_v2(claim: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
    return bool(v2.check_claim(claim, record)["errors"])


def _rate(flags: Sequence[bool], clusters: Sequence[str], **boot: Any) -> dict[str, Any]:
    x = np.asarray(flags, dtype=float)
    if not len(x):
        return {"n": 0, "caught": 0, "rate": None, "lo": None, "hi": None}
    ci = stats.bootstrap_ci(lambda idx: float(x[idx].mean()), len(x), clusters=clusters, **boot)
    return {
        "n": len(x),
        "caught": int(x.sum()),
        "rate": float(x.mean()),
        "lo": ci["lo"],
        "hi": ci["hi"],
    }


def mutation_test(
    base: Sequence[tuple[str, Mapping[str, Any]]],
    records: Mapping[str, Any],
    seed: int = SEED,
    **boot: Any,
) -> dict[str, Any]:
    """Per type: base claims, mutants made, caught by v1 and by v2 (rate and image-unit CI)."""
    rng = np.random.default_rng(seed)
    out = {}
    for kind in TYPES:
        made = [(u, m) for u, c in base if (m := mutate(c, records[u], kind, rng)) is not None]
        f1 = [caught_v1(m, records[u]) for u, m in made]
        f2 = [caught_v2(m, records[u]) for u, m in made]
        cl = [u for u, _ in made]
        out[kind] = {
            "base_claims": len(base),
            "mutants": len(made),
            "v1": _rate(f1, cl, **boot),
            "v2": _rate(f2, cl, **boot),
            "examples": [{"uid": u, "text": m["text"]} for u, m in made[:3]],
        }
    return out


# ------------------------------------------------------------------ filtering and HR-GT
def claims_of(report: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    return [] if report is None else list(report.get("claims", []))


def filter_stage(
    results: Sequence[Mapping[str, Any]], key: str, records: Mapping[str, Any], uids: set[str]
) -> dict[str, Any]:
    """v1 and v2 on one saved stage (``first_report`` / ``final_report``) of the ``uids``."""
    t: Counter[str] = Counter()
    for r in results:
        if r["uid"] not in uids:
            continue
        rep, rec = r[key], records[r["uid"]]
        if rep is None:
            t["unparsed_reports"] += 1
            continue
        t["reports"] += 1
        lim = v2.check_limitations(rep, rec)
        t["limitations_checked"] += int(bool(str(rep.get("limitations") or "").strip()))
        t["limitations_failing"] += int(bool(lim["errors"]))
        t["unclear_numbers_limitations"] += lim["unclear"]
        for c in rep.get("claims", []):
            e1 = v1.check_claim(c, rec)
            res = v2.check_claim(c, rec)
            t["claims"] += 1
            t["pass_v1"] += int(not e1)
            t["pass_v2"] += int(not res["errors"])
            t["pass_v1_fail_v2"] += int(not e1 and bool(res["errors"]))
            t["unclear_numbers"] += res["unclear"]
            t["claims_with_unclear"] += int(res["unclear"] > 0)
            for rule in sorted({x for x, _ in res["errors"]}):
                t["v2_rule:" + rule] += 1
    return dict(t)


def _shares_counts(
    claims: Sequence[Mapping[str, Any]],
    verdict: str | None,
    label: str,
    shares: Mapping[str, float],
    record: Mapping[str, Any],
) -> dict[str, int]:
    """``verifier.hr_gt_counts`` with each region's inside share in place of its box and mask."""
    known = v1.entries(record)
    inside: list[float] = []
    no_region = 0
    for c in claims:
        kind = c.get("claim_type")
        ids = [str(i) for i in c.get("evidence_ids") or []]
        if kind == "edited_region":
            got = [shares[i] for i in ids if i.startswith("E") and "bbox" in known.get(i, {})]
            if not got:
                got, no_region = [0.0], no_region + 1
            inside += got
        elif kind is None:
            inside += [shares[i] for i in ids if "bbox" in known.get(i, {})]
    region_wrong = sum(f < v1.BOX_INSIDE_MIN for f in inside)
    verdict_wrong = int(verdict != v1.TRUE_VERDICT[label])
    return {
        "checkable": 1 + len(inside),
        "wrong": verdict_wrong + region_wrong,
        "no_region": no_region,
        "verdict_wrong": verdict_wrong,
        "region_checkable": len(inside),
        "region_wrong": region_wrong,
    }


def hr_gt(
    results: Sequence[Mapping[str, Any]],
    key: str,
    uids: Sequence[str],
    labels: Mapping[str, str],
    shares: Mapping[str, Mapping[str, float]],
    records: Mapping[str, Any],
    keep: Callable[[Mapping[str, Any], Mapping[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Pooled HR-GT of one stage on ``uids``, with only the claims ``keep(claim, record)`` passes
    (all claims when None). An unparsed report counts as one wrong checkable claim (v1)."""
    by = {r["uid"]: r for r in results}
    tot: Counter[str] = Counter()
    for u in uids:
        rep = by[u][key]
        if rep is None:
            tot.update({"checkable": 1, "wrong": 1, "verdict_wrong": 1})
            continue
        cl = [c for c in rep.get("claims", []) if keep is None or keep(c, records[u])]
        tot.update(_shares_counts(cl, rep.get("verdict"), labels[u], shares.get(u, {}), records[u]))
    tot["images"] = len(uids)
    out = dict(tot)
    out["hr_gt"] = tot["wrong"] / tot["checkable"] if tot["checkable"] else None
    return out


def lost(
    results: Sequence[Mapping[str, Any]],
    key: str,
    uids: Sequence[str],
    labels: Mapping[str, str],
    shares: Mapping[str, Mapping[str, float]],
    records: Mapping[str, Any],
) -> dict[str, int]:
    """Checkable region claims v2 removes from a stage: right ones lost, wrong ones removed."""
    by = {r["uid"]: r for r in results}
    t: Counter[str] = Counter()
    for u in uids:
        rep = by[u][key]
        for c in claims_of(rep):
            if not v2.check_claim(c, records[u])["errors"]:
                continue
            cnt = _shares_counts([c], rep.get("verdict"), labels[u], shares.get(u, {}), records[u])
            t["removed_checkable"] += cnt["region_checkable"]
            t["removed_wrong"] += cnt["region_wrong"]
            t["removed_right"] += cnt["region_checkable"] - cnt["region_wrong"]
            t["removed_not_checkable"] += int(cnt["region_checkable"] == 0)
    return dict(t)


def newly_rejected(
    results: Sequence[Mapping[str, Any]],
    records: Mapping[str, Any],
    uids: set[str],
    seed: int = SEED,
    n_show: int = N_SHOW,
    **boot: Any,
) -> dict:
    """Final-report claims passing v1 that v2 rejects: count, share (image-unit CI), by rule, and
    ``n_show`` drawn at random for reading (with v2's reasons and the cited values)."""
    rows, flags, clusters = [], [], []
    for r in results:
        if r["uid"] not in uids:
            continue
        rec = records[r["uid"]]
        for c in claims_of(r["final_report"]):
            if v1.check_claim(c, rec):
                continue
            errs = v2.check_claim(c, rec)["errors"]
            flags.append(bool(errs))
            clusters.append(r["uid"])
            if errs:
                known = v1.entries(rec)
                cited = {
                    i: {k: v for k, v in known[i].items() if k != "id"}
                    for i in c.get("evidence_ids") or []
                    if i in known
                }
                rows.append(
                    {
                        "uid": r["uid"],
                        "claim_type": c.get("claim_type"),
                        "text": c.get("text"),
                        "evidence_ids": c.get("evidence_ids"),
                        "v2_errors": [m for _, m in errs],
                        "rules": sorted({x for x, _ in errs}),
                        "cited": cited,
                        "record_verdict": rec.get("verdict"),
                    }
                )
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(rows), size=min(n_show, len(rows)), replace=False)) if rows else []
    by_rule = Counter(x for row in rows for x in row["rules"])
    return {
        "claims_passing_v1": len(flags),
        "rejected_by_v2": int(sum(flags)),
        "share": _rate(flags, clusters, **boot),
        "by_rule": dict(by_rule),
        "shown": [rows[i] for i in pick],
    }


def reproduce_v1(
    results: Sequence[Mapping[str, Any]],
    uids: Sequence[str],
    labels: Mapping[str, str],
    shares: Mapping[str, Mapping[str, float]],
    records: Mapping[str, Any],
    hashed: Mapping[str, Any],
) -> dict[str, Any]:
    """The v1 HR-GT from the shares on all unflagged images against the hashed CP6 values."""
    out = {}
    for variant, key in (("grounded_final", "final_report"), ("no_verifier", "first_report")):
        got = hr_gt(results, key, uids, labels, shares, records)
        want = hashed[variant]
        same = (got["checkable"], got["wrong"], got["images"]) == (
            want["checkable_claims"],
            want["wrong_claims"],
            want["images"],
        )
        out[variant] = {
            "reproduced": same,
            "checkable": got["checkable"],
            "wrong": got["wrong"],
            "images": got["images"],
        }
    return out


def run(
    results: Sequence[Mapping[str, Any]],
    records: Mapping[str, Any],
    labels: Mapping[str, str],
    flagged: set[str],
    shares: Mapping[str, Mapping[str, float]],
    hashed: Mapping[str, Any],
    **boot: Any,
) -> dict[str, Any]:
    """The whole study. STOPs (ValueError) unless the shares reproduce the hashed v1 HR-GT."""
    uids = sorted(r["uid"] for r in results)
    unflagged = [u for u in uids if u not in flagged]
    rep = reproduce_v1(results, unflagged, labels, shares, records, hashed)
    if not all(v["reproduced"] for v in rep.values()):
        raise ValueError(f"the region shares do not reproduce the hashed v1 HR-GT: {rep}")
    dev, ev = split(uids)
    evs = set(ev)
    ev_unflagged = [u for u in ev if u not in flagged]
    base = [
        (r["uid"], c)
        for r in results
        if r["uid"] in evs
        for c in claims_of(r["final_report"])
        if not caught_v1(c, records[r["uid"]]) and not caught_v2(c, records[r["uid"]])
    ]
    keep_v1 = lambda c, rec: not caught_v1(c, rec)  # noqa: E731
    keep_v2 = lambda c, rec: not caught_v2(c, rec)  # noqa: E731
    hr = {
        "final, all claims": hr_gt(results, "final_report", ev_unflagged, labels, shares, records),
        "final, passing v2": hr_gt(
            results, "final_report", ev_unflagged, labels, shares, records, keep_v2
        ),
        "first pass, all claims": hr_gt(
            results, "first_report", ev_unflagged, labels, shares, records
        ),
        "first pass, passing v1": hr_gt(
            results, "first_report", ev_unflagged, labels, shares, records, keep_v1
        ),
        "first pass, passing v2": hr_gt(
            results, "first_report", ev_unflagged, labels, shares, records, keep_v2
        ),
    }
    return {
        "label": v2.LABEL,
        "split": {
            "development": len(dev),
            "evaluation": len(ev),
            "evaluation_unflagged": len(ev_unflagged),
            "seed": SEED,
            "rule": "lowest SHA-256 of '42:' + uid -> development",
        },
        "v1_reproduced_all_unflagged": rep,
        "filtering": {
            s: filter_stage(results, k, records, evs)
            for s, k in (("first pass", "first_report"), ("final", "final_report"))
        },
        "mutation": mutation_test(base, records, **boot),
        "newly_rejected": newly_rejected(results, records, evs, **boot),
        "hr_gt": hr,
        "removed_by_v2": {
            s: lost(results, k, ev_unflagged, labels, shares, records)
            for s, k in (("first pass", "first_report"), ("final", "final_report"))
        },
        "claim_types": prompts.CLAIM_TYPES,
    }
