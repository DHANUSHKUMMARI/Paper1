"""Verifier v2 (post hoc; ANALYSIS_PLAN amendment of 29 Dec 2026). v1 (``verifier``) is unchanged
and stays the main record; v2 is a separate, stricter reading of the same claims.

v2 keeps v1's rules schema, (a), (c), (c') and the limitation-claim rule, replaces rule (b) and
adds:

- **(b2) field-aware numbers:** a number is tied to the field its clause names (``FIELDS``), and
  must match that field of a cited item (v1's tolerances). A field no cited item has fails.
- **field unclear:** with no cue, or cues of two fields, in the number's clause, v2 does not
  guess: the number is checked as in v1 (any field) and counted in ``unclear``.
- **(bbox)** box coordinates never match, in (b2) and in the fallback.
- **(ids)** every ``PRED`` / ``G<n>`` / ``E<n>`` / ``A<n>`` written in the text must be cited and
  exist.
- **(verdict)** a claim may not state a verdict other than the record's.
- **(limits)** the report's ``limitations`` text is checked with every record item as cited.

No language model is called: v2 filters saved reports; it shows filtering only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from eviground.explain import prompts
from eviground.explain import verifier as v1

LABEL = "post hoc (29 Dec 2026)"
ID_IN_TEXT = re.compile(r"\b(PRED|[GEA]\d+)\b")
# clause boundaries: sentence ends, semicolons and the connectors that join two statements
CLAUSE_SPLIT = re.compile(r";|,\s|\.\s|\.$|\s(?:and|while|whereas|but)\s", re.IGNORECASE)
JOINERS = re.compile(r",\s|\s(?:and|while|whereas|but)\s", re.IGNORECASE)  # within a sentence
RESPECTIVELY = re.compile(r"\brespectively\b", re.IGNORECASE)  # a list of values: field unclear
BRACKETED = re.compile(r"\[[^\]]*\]")  # "[x, y, w, h]": box coordinates
PROB_CONTEXT = re.compile(r"\b(probabilit\w*|confidence|score|likelihood|chance)\b", re.IGNORECASE)
COUNT_AFTER = re.compile(r"^\s*(?:edited\s+|attribution\s+|predicted\s+|separate\s+)?regions?\b",
                         re.IGNORECASE)  # fmt: skip

# field -> (cue pattern, [(entry selector, key)]). PRED fields need a probability word as well.
FIELDS: dict[str, tuple[re.Pattern[str], list[tuple[str, str]]]] = {
    "area": (
        re.compile(
            r"\barea\b|\bcover(?:s|ing|ed)?\b|\bof the (?:image|picture|photo)\b", re.IGNORECASE
        ),
        [("region", "area_pct")],
    ),  # fmt: skip
    "mask_conf": (
        re.compile(r"\bmask[_ ]conf\w*|\bconfidence of the (?:mask|region)\b", re.IGNORECASE),
        [("region", "mask_conf")],
    ),  # fmt: skip
    "freq": (
        re.compile(r"\bfreq\w*", re.IGNORECASE),
        [("region", "freq_anomaly"), ("image_freq_anomaly", "value")],
    ),  # fmt: skip
    "noise": (
        re.compile(r"\bnoise\b|\bresidual\w*", re.IGNORECASE),
        [("region", "noise_anomaly"), ("image_noise_anomaly", "value")],
    ),  # fmt: skip
    "attr": (
        re.compile(
            r"\battribution mass\b|\battr_mass\b|\bevidence mass\b|\bshare of the "
            r"(?:model'?s )?evidence\b",
            re.IGNORECASE,
        ),
        [("region", "attr_mass")],
    ),  # fmt: skip
    "reliance": (
        re.compile(r"\breliance\b", re.IGNORECASE),
        [("branch_reliance", "semantic"), ("branch_reliance", "trace")],
    ),
    "semantic": (re.compile(r"\bsemantic\b", re.IGNORECASE), [("branch_reliance", "semantic")]),
    "trace": (re.compile(r"\btrace\b", re.IGNORECASE), [("branch_reliance", "trace")]),
}
PRED_FIELDS = {
    "p_real": (re.compile(r"\breal\b|\bauthentic\b", re.IGNORECASE), "real"),
    "p_generated": (
        re.compile(r"\b(?:fully[- ])?generated\b|\bsynthetic\b", re.IGNORECASE),
        "fully_generated",
    ),  # fmt: skip
    "p_edited": (
        re.compile(r"\b(?:locally[- ]|local )?edit\w*|\bmanipulat\w*", re.IGNORECASE),
        "locally_edited",
    ),  # fmt: skip
}
# verdict statements (fixed on the development split before the evaluation split is read)
STATED = r"\b(?:is|was|appears to be|determined to be|classified as)"
VERDICT_PHRASES: dict[str, list[re.Pattern[str]]] = {
    "real": [re.compile(STATED + r" (?:a |an )?(?:real|authentic|genuine)\b", re.IGNORECASE)],
    "fully_generated": [
        re.compile(
            STATED + r" (?:a |an )?(?:fully |entirely |wholly )?(?:ai[- ])?"
            r"(?:generated|synthetic)\b",
            re.IGNORECASE,
        )
    ],
    "locally_edited": [
        re.compile(
            STATED + r" (?:locally |partly |partially )?(?:edited|manipulated)\b", re.IGNORECASE
        )
    ],
}
SUBJECT = re.compile(
    r"\b(?:image|photo\w*|picture)\b", re.IGNORECASE
)  # the verdict is about the image
NOT_ASSERTED = re.compile(
    r"\b(?:not|no|never|low|unlikely|probabilit\w*|confidence|score|chance|likelihood|than|rather|"
    r"instead|if|whether|could|might|may|most|mostly|largely|partly|majority|portion|part|parts|rest)\b",
    re.IGNORECASE,
)


# ------------------------------------------------------------------ clauses and fields
def clause_at(text: str, start: int, end: int) -> str:
    """The clause of ``text`` holding the span [start, end)."""
    lo, hi = 0, len(text)
    for m in CLAUSE_SPLIT.finditer(text):
        if m.end() <= start:
            lo = m.end()
        elif m.start() >= end:
            hi = m.start()
            break
    return text[lo:hi]


def fields_in(clause: str) -> set[str]:
    """The fields a clause names."""
    out = {f for f, (cue, _) in FIELDS.items() if cue.search(clause)}
    if PROB_CONTEXT.search(clause) and not FIELDS["mask_conf"][0].search(clause):
        out |= {f for f, (cue, _) in PRED_FIELDS.items() if cue.search(clause)}
    return out


def field_values(field: str, entry_id: str, entry: Mapping[str, Any]) -> list[tuple[str, float]]:
    """(key, value) of ``field`` in one record item; ``area`` keeps the key so a percentage is
    compared with ``area_pct`` directly."""
    if field in PRED_FIELDS:
        key = PRED_FIELDS[field][1]
        return [(key, float(entry[key]))] if entry_id == prompts.PRED_ID and key in entry else []
    out = []
    for sel, key in FIELDS[field][1]:
        is_region = entry_id[:1] in ("E", "A")
        if (sel == "region" and is_region) or entry.get("type") == sel:
            v = entry.get(key)
            if isinstance(v, int | float) and not isinstance(v, bool):
                out.append((key, float(v)))
    return out


def _values_no_bbox(entry: Mapping[str, Any]) -> list[tuple[str, float]]:
    return [(k, v) for k, v in v1._values(entry) if k != "bbox"]


def _named_field_error(f: str, q: float, pct: bool, token: str, cited) -> tuple[str, str] | None:
    """(b2) for a number tied to field ``f``: it must match that field of a cited item."""
    vals = [kv for i, e in cited.items() for kv in field_values(f, i, e)]
    if not vals:
        return ("b2", f"the number {token} names {f}, which no cited item has")
    if not v1.number_matches(q, pct, vals):
        return ("b2", f"the number {token} does not match {f} of {list(cited)}")
    return None


def _unclear_error(q, pct, token, ids, cited, record) -> tuple[str, str] | None:
    """The field-unclear fallback: v1's any-field rule, without box coordinates."""
    vals = [kv for e in cited.values() for kv in _values_no_bbox(e)]
    if v1.number_matches(q, pct, vals) or (not pct and v1._count_matches(q, ids, record)):
        return None
    return ("b", f"the number {token} matches no value of {list(cited)} (field unclear)")


def _number_error(m, scrubbed: str, joined: str, boxes, ids, cited, record):
    """(error or None, unclear 0 / 1) of one number in a text."""
    q, pct = float(m.group(1)), bool(m.group(2))
    token = m.group(0).strip()
    if any(a <= m.start() < b for a, b in boxes):
        return ("bbox", f"the number {token} is a box coordinate, not an evidence value"), 0
    if not pct and float(q).is_integer() and COUNT_AFTER.match(scrubbed[m.end() :]):
        ok = v1._count_matches(q, ids, record)
        return (None if ok else ("b2", f"the count {token} is not the number of regions")), 0
    sentence = clause_at(joined, m.start(), m.end())
    fields = (
        set()
        if RESPECTIVELY.search(sentence)
        else fields_in(clause_at(scrubbed, m.start(), m.end()))
    )
    if len(fields) == 1:
        return _named_field_error(next(iter(fields)), q, pct, token, cited), 0
    return _unclear_error(q, pct, token, ids, cited, record), 1


def check_numbers(
    text: str, ids: Sequence[str], cited: Mapping[str, Mapping[str, Any]], record: Mapping[str, Any]
) -> tuple[list[tuple[str, str]], int]:
    """(errors, numbers whose field is unclear) of one text against the ``cited`` items."""
    scrubbed = re.sub(r"\b[PGEA]\w*\d+\b", lambda m: " " * len(m.group(0)), text)
    joined = JOINERS.sub(lambda j: " " * len(j.group(0)), scrubbed)
    boxes = [(b.start(), b.end()) for b in BRACKETED.finditer(scrubbed)]
    errors, unclear = [], 0
    for m in v1.NUMBER.finditer(scrubbed):
        err, u = _number_error(m, scrubbed, joined, boxes, ids, cited, record)
        unclear += u
        if err:
            errors.append(err)
    return errors, unclear


def check_ids(text: str, ids: Sequence[str], known: Mapping[str, Any]) -> list[tuple[str, str]]:
    named = list(dict.fromkeys(ID_IN_TEXT.findall(text)))
    errors = []
    missing = [i for i in named if i not in known]
    uncited = [i for i in named if i in known and i not in ids]
    if missing:
        errors.append(("ids", f"the text names items not in the record: {missing}"))
    if uncited:
        errors.append(("ids", f"the text names items the claim does not cite: {uncited}"))
    return errors


def asserted_verdicts(text: str) -> set[str]:
    """The verdicts a text states outright (not in a negated or comparative clause)."""
    out = set()
    for verdict, pats in VERDICT_PHRASES.items():
        for p in pats:
            for m in p.finditer(text):
                clause = clause_at(text, m.start(), m.end())
                if SUBJECT.search(clause) and not NOT_ASSERTED.search(clause):
                    out.add(verdict)
    return out


def check_verdict(text: str, record: Mapping[str, Any]) -> list[tuple[str, str]]:
    other = asserted_verdicts(text) - {record.get("verdict")}
    return [("verdict", f"the text states the verdict {v!r}, the record's is "
                        f"{record.get('verdict')!r}") for v in sorted(other)]  # fmt: skip


# ------------------------------------------------------------------ claims and reports
def check_claim(claim: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """``{"errors": [(rule, message)], "unclear": n}`` for one claim: v1's rules without (b),
    then (b2) / (bbox), (ids) and (verdict)."""
    text = str(claim.get("text", ""))
    ids = [str(i) for i in claim.get("evidence_ids") or []]
    known = v1.entries(record)
    errors = [e for e in v1.check_claim(claim, record) if e[0] != "b"]
    cited = {i: known[i] for i in ids if i in known}
    num_errors, unclear = check_numbers(text, ids, cited, record)
    errors += num_errors + check_ids(text, ids, known) + check_verdict(text, record)
    return {"errors": errors, "unclear": unclear}


def check_limitations(report: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """The report's free-text ``limitations``: (b2) / (bbox) and (verdict) with every record
    item counted as cited, and (ids) with "cited" read as "exists in the record"."""
    text = str(report.get("limitations") or "")
    known = v1.entries(record)
    every = list(known)
    num_errors, unclear = check_numbers(text, every, known, record)
    return {
        "errors": num_errors + check_ids(text, every, known) + check_verdict(text, record),
        "unclear": unclear,
    }


def verify(report: Mapping[str, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """v2 reading of a parsed report: per-claim errors and unclear counts, the passing claims and
    the ``limitations`` check. The report-level verdict and confidence checks are v1's."""
    base = v1.verify(report, record)
    checked = []
    for c in report["claims"]:
        res = check_claim(c, record)
        checked.append({"claim": dict(c), **res})
    return {
        "checked": checked,
        "passed": [c["claim"] for c in checked if not c["errors"]],
        "failed": [c for c in checked if c["errors"]],
        "limitations": check_limitations(report, record),
        "verdict_error": base["verdict_error"],
        "confidence_error": base["confidence_error"],
    }
