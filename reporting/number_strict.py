"""Decimal-exact number check for the verifier (post hoc; ANALYSIS_PLAN amendment of 30 Dec 2026,
item 7). v1 stays the main record; this rule is a sensitivity analysis on saved reports.

**Rule.** A quoted number with d decimals matches a cited value v when v, rounded half-up to d
decimals, equals it. A percentage with d decimals matches when 100·v (for v in 0-1) or the stored
``area_pct`` of a cited region, rounded half-up to d decimals, equals it. Counts keep v1's rule
(an integer equal to the number of cited or recorded regions). Every other v1 rule is unchanged.

**Applied to:** the saved first-pass and final claims of the P6 reports (how many v1-accepted
claims the rule rejects), and to graded mutants q·(1 + r) of the verifier-v2 study's base claims,
for v1 and for this rule, by r.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import numpy as np

from eviground.explain import verifier as v1
from reporting import verifier_eval as ve

SIZES = (-0.5, -0.2, -0.1, -0.05, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
SEED = 42


def decimals(token: str) -> int:
    return len(token.split(".")[1]) if "." in token else 0


def rounded(v: float, d: int, scale: int = 1) -> Decimal:
    """``v * scale`` rounded half-up to ``d`` decimals, from v's shortest decimal form."""
    return (Decimal(repr(float(v))) * scale).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)


def strict_match(token: str, percent: bool, values: Iterable[tuple[str, float]]) -> bool:
    """Does the quoted ``token`` equal a cited value rounded to the token's decimals?"""
    d, q = decimals(token), Decimal(token)
    for key, v in values:
        if percent:
            if key == "area_pct" and rounded(v, d) == q:
                return True
            if 0.0 <= v <= 1.0 and rounded(v, d, 100) == q:
                return True
        elif rounded(v, d) == q:
            return True
    return False


def _check_numbers_strict(text: str, ids: Sequence[str], cited, record) -> list[tuple[str, str]]:
    scrubbed = re.sub(r"\b[PGEA]\w*\d+\b", " ", text)  # as v1: identifiers are not numbers
    values = [kv for e in cited for kv in v1._values(e)]
    errors = []
    for m in v1.NUMBER.finditer(scrubbed):
        token, pct = m.group(1), bool(m.group(2))
        if strict_match(token, pct, values) or (
            not pct and v1._count_matches(float(token), ids, record)
        ):
            continue
        errors.append(("b-strict", f"the number {m.group(0).strip()} matches no cited value"))
    return errors


def check_claim_strict(
    claim: Mapping[str, Any], record: Mapping[str, Any]
) -> list[tuple[str, str]]:
    """v1's checks with rule (b) replaced by the decimal-exact rule."""
    errors = [e for e in v1.check_claim(claim, record) if e[0] != "b"]
    known = v1.entries(record)
    ids = [str(i) for i in claim.get("evidence_ids") or []]
    cited = [known[i] for i in ids if i in known]
    return errors + _check_numbers_strict(str(claim.get("text", "")), ids, cited, record)


# ------------------------------------------------------------------ saved reports
def rescore(results: Sequence[Mapping[str, Any]], records: Mapping[str, Any]) -> dict[str, Any]:
    """Per stage: claims, accepted by v1, accepted by v1 and rejected by the strict rule."""
    out: dict[str, Any] = {}
    for stage, key in (("first pass", "first_report"), ("final", "final_report")):
        t: Counter[str] = Counter()
        examples: list[dict[str, Any]] = []
        for r in results:
            rep = r.get(key)
            if rep is not None:
                for c in rep.get("claims", []):
                    _rescore_claim(r["uid"], c, records[r["uid"]], t, examples)
        out[stage] = {**dict(t), "examples": examples}
    return out


def _rescore_claim(
    uid: str,
    claim: Mapping[str, Any],
    rec: Mapping[str, Any],
    t: Counter[str],
    examples: list[dict[str, Any]],
) -> None:
    t["claims"] += 1
    if v1.check_claim(claim, rec):
        return
    t["pass_v1"] += 1
    strict = check_claim_strict(claim, rec)
    if not strict:
        t["pass_strict"] += 1
        return
    t["pass_v1_fail_strict"] += 1
    t[f"type:{claim.get('claim_type')}"] += 1
    if len(examples) < 10:
        examples.append({"uid": uid, "text": claim.get("text"), "errors": [m for _, m in strict]})


# ------------------------------------------------------------------ graded mutants
def _candidates(text: str, ids: Sequence[str], record: Mapping[str, Any]) -> list[re.Match[str]]:
    """Quoted numbers that are not counts (as v1 reads counts)."""
    return [
        m
        for m in ve._numbers(text)
        if m.group(2) or not v1._count_matches(float(m.group(1)), ids, record)
    ]


def graded_mutants(
    base: Sequence[tuple[str, Mapping[str, Any]]], records: Mapping[str, Any], seed: int = SEED
) -> dict[float, dict[str, Any]]:
    """Per size r: (uid, mutant) pairs and the number skipped because rounding gave q back."""
    rng = np.random.default_rng(seed)
    picks = []
    for u, c in base:
        text, ids = str(c.get("text", "")), [str(i) for i in c.get("evidence_ids") or []]
        cands = _candidates(text, ids, records[u])
        if cands:
            picks.append((u, c, cands[int(rng.integers(len(cands)))]))
    out: dict[float, dict[str, Any]] = {}
    for r in SIZES:
        made, skipped = [], 0
        for u, c, m in picks:
            token, d = m.group(1), decimals(m.group(1))
            q = Decimal(token)
            new = (q * Decimal(repr(1 + r))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
            if new == q:
                skipped += 1
                continue
            text = str(c["text"])
            made.append((u, {**c, "text": text[: m.start(1)] + f"{new:f}" + text[m.end(1) :]}))
        out[r] = {"mutants": made, "skipped": skipped, "claims_with_numbers": len(picks)}
    return out


def graded_test(
    base: Sequence[tuple[str, Mapping[str, Any]]],
    records: Mapping[str, Any],
    seed: int = SEED,
    **boot: Any,
) -> dict[str, Any]:
    """Per size r: mutants, skipped, and the share caught by v1 and by the strict rule."""
    res: dict[str, Any] = {}
    for r, g in graded_mutants(base, records, seed).items():
        made = g["mutants"]
        cl = [u for u, _ in made]
        f1 = [bool(v1.check_claim(m, records[u])) for u, m in made]
        fs = [bool(check_claim_strict(m, records[u])) for u, m in made]
        res[f"{r:+.1%}"] = {
            "r": r,
            "claims_with_numbers": g["claims_with_numbers"],
            "mutants": len(made),
            "skipped_rounds_back": g["skipped"],
            "v1": ve._rate(f1, cl, **boot),
            "strict": ve._rate(fs, cl, **boot),
        }
    return res


def base_claims(
    results: Sequence[Mapping[str, Any]], records: Mapping[str, Any]
) -> list[tuple[str, Mapping[str, Any]]]:
    """The verifier-v2 study's mutation base: evaluation split, final claims passing v1 and v2."""
    _, ev = ve.split(sorted(r["uid"] for r in results))
    evs = set(ev)
    return [
        (r["uid"], c)
        for r in results
        if r["uid"] in evs
        for c in ve.claims_of(r["final_report"])
        if not ve.caught_v1(c, records[r["uid"]]) and not ve.caught_v2(c, records[r["uid"]])
    ]


def m1_sizes(
    base: Sequence[tuple[str, Mapping[str, Any]]], records: Mapping[str, Any], seed: int = ve.SEED
) -> dict[str, Any]:
    """The relative size |x' − x| / |x| of the study's M1 mutants (same generator and seed order
    as the study's first mutation type), by bin, with v1's and the strict rule's catch."""
    rng = np.random.default_rng(seed)
    bins = ((0, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, None))
    rows = []
    for u, c in base:
        m = ve.mutate(c, records[u], ve.TYPES[0], rng)
        if m is None:
            continue
        old = [x.group(1) for x in ve._numbers(str(c["text"]))]
        new = [x.group(1) for x in ve._numbers(str(m["text"]))]
        diff = [(a, b) for a, b in zip(old, new, strict=False) if a != b]
        if not diff:
            continue
        a, b = (float(x) for x in diff[0])
        rel = abs(b - a) / abs(a) if a else None
        rows.append(
            (rel, bool(v1.check_claim(m, records[u])), bool(check_claim_strict(m, records[u])))
        )
    out = {}
    for lo, hi in bins:
        sel = [x for x in rows if x[0] is not None and x[0] >= lo and (hi is None or x[0] < hi)]
        key = f"{lo:.0%}-{hi:.0%}" if hi is not None else f"{lo:.0%} or more"
        out[key] = {
            "mutants": len(sel),
            "v1": sum(x[1] for x in sel),
            "strict": sum(x[2] for x in sel),
        }
    out["relative_error_undefined"] = sum(x[0] is None for x in rows)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m reporting.number_strict --runs "<Drive>/Paper 1/runs"`` writes
    ``review_stage1/number_strict_seed42.json`` under the runs folder. The file holds claim
    texts (examples), so it is not committed."""
    import argparse
    import hashlib
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args(argv)
    rf = a.runs / "cp6" / f"p6_grounded_reports_seed{SEED}.jsonl"
    ef = a.runs / "verifier_v2" / f"p6_evidence_records_seed{SEED}.jsonl"
    results = [json.loads(line) for line in rf.read_text().splitlines() if line.strip()]
    records = {(d := json.loads(line))["uid"]: d["evidence"]
               for line in ef.read_text().splitlines() if line.strip()}  # fmt: skip
    base = base_claims(results, records)
    out = {
        "inputs": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (rf, ef)},
        "reports": len(results),
        "saved_reports": rescore(results, records),
        "base_claims": len(base),
        "m1_sizes": m1_sizes(base, records),
        "graded": graded_test(base, records, n_boot=a.n_boot, seed=SEED),
    }
    dest = a.out or a.runs / "review_stage1" / f"number_strict_seed{SEED}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1, default=str))
    print(f"wrote {dest} | base claims {len(base)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
