"""R3 Part B: SIDA-7B-description on P6_mllm (ANALYSIS_PLAN, R3 amendment of 25 Dec 2026, item 3,
and the dated clarification written with notebook 35b).

What this module fixes in code, before any Part B output exists:

- ``QUESTION``: the question SIDA-7B-description was trained on (``utils/SID_Set_description.py``
  at the pinned commit), so the input is the authors' own;
- ``SYSTEM`` / ``USER``: the pre-registered extraction prompt, verbatim;
- ``parse_claims``: the extraction's JSON read into our claim schema, refused when malformed;
- ``report``: the claims HR-GT scores. The verdict stated in the text (the first verdict claim) or,
  if the text states none, SIDA's class; one region claim per connected component of SIDA's mask
  (our ``regions.components``, min share 0.005, boxed by ``regions.bbox``). Region statements in
  the text are counted, not scored;
- ``audit_draw``: the 30 extractions Dhanush checks (seed 42, salt ``r3_extract_v1``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from eviground.baselines import sida
from eviground.explain import regions

QUESTION = (
    "Can you identify if this image is real, full synthetic, or tampered image? Please mask the "
    "tampered regions if it is tampered and answer why."
)
MAX_NEW_TOKENS = 512  # chat_description.py's value; greedy (num_beams=1, no sampling)
SYSTEM = (
    "You convert a forensic image explanation into JSON claims. Copy the meaning only: never add, "
    "infer or correct anything. Reply with JSON only."
)
USER = (
    'Explanation: """{text}"""\n'
    'Return {{"claims": [{{"claim_type": "verdict" | "edited_region" | "global" | "limitation", '
    '"text": string, "verdict": "real" | "fully_generated" | "locally_edited" | null}}]}}.\n'
    "Rules: 1. One claim per statement, its text copied word for word. 2. A statement of what the "
    "image is (real; full synthetic or generated; tampered, object tampered or part tampered) is a "
    '"verdict" claim, with "verdict" set to "real", "fully_generated" or "locally_edited" '
    "(tampered of any kind). 3. A statement that a named object or place in the image was changed "
    'is an "edited_region" claim. 4. A statement about the whole image (lighting, texture, '
    'artefacts, consistency) is a "global" claim. 5. A statement of doubt is a "limitation" claim. '
    '6. Set "verdict" to null for every claim that is not a verdict claim.'
)
EXTRACT_MAX_TOKENS = 768
CLAIM_TYPES = ("verdict", "edited_region", "global", "limitation")
VERDICTS = ("real", "fully_generated", "locally_edited")
CLASS_VERDICT = {0: "real", 1: "fully_generated", 2: "locally_edited"}  # SIDA's class order
AUDIT_N = 30
AUDIT_SALT = "r3_extract_v1"
IMAGES = 486  # the scorable P6_mllm images (ablation 5's exclusion of the flagged SID-Set masks)
LABEL = (
    "SIDA-7B-description, released weights, not retrained; post hoc (R3 Part B, 25 Dec 2026); "
    "claims extracted from its text by the frozen Qwen2.5-7B with a fixed prompt"
)


class ExtractionError(ValueError):
    """The extraction is not the JSON the prompt asks for."""


def user_prompt(text: str) -> str:
    return USER.format(text=text)


def _unfence(raw: str) -> str:
    """A fenced reply's JSON (nothing else is changed)."""
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        s = s.rsplit("```", 1)[0]
    return s


def _claim(c: Any) -> dict[str, Any]:
    if not isinstance(c, dict) or c.get("claim_type") not in CLAIM_TYPES:
        raise ExtractionError(f"bad claim: {c!r}")
    v = c.get("verdict")
    if c["claim_type"] == "verdict" and v not in VERDICTS:
        raise ExtractionError(f"verdict claim without a verdict: {c!r}")
    if c["claim_type"] != "verdict" and v is not None:
        raise ExtractionError(f"non-verdict claim with a verdict: {c!r}")
    if not isinstance(c.get("text"), str) or not c["text"].strip():
        raise ExtractionError(f"claim without its text (the schema asks for a string): {c!r}")
    return {"claim_type": c["claim_type"], "text": c["text"], "verdict": v}


def parse_claims(raw: str) -> list[dict[str, Any]]:
    """The claims of one extraction. A reply that is not a JSON object with a ``claims`` list of
    well-formed claims raises :class:`ExtractionError` (counted as a failed extraction, never
    repaired)."""
    try:
        obj = json.loads(_unfence(raw))
    except json.JSONDecodeError as e:
        raise ExtractionError(f"not JSON: {e}") from e
    if not isinstance(obj, dict) or not isinstance(obj.get("claims"), list):
        raise ExtractionError("no 'claims' list")
    return [_claim(c) for c in obj["claims"]]


def region_claims(mask: np.ndarray | None) -> list[dict[str, Any]]:
    """One edited-region claim per connected component of SIDA's mask (min share 0.005), with
    its box, as our E regions are made."""
    if mask is None or not np.asarray(mask).any():
        return []
    return [
        {"claim_type": "edited_region", "box": regions.bbox(c), "source": "sida_mask"}
        for c in regions.components(np.asarray(mask, dtype=bool))
    ]


def report(claims: list[Mapping[str, Any]] | None, sida_class: int | None,
           mask: np.ndarray | None) -> dict[str, Any]:  # fmt: skip
    """The report HR-GT scores: the verdict stated in the text (the first verdict claim), else
    SIDA's class; and one boxed region claim per component of SIDA's mask. The text's own
    region statements are counted only."""
    claims = list(claims or [])
    verdicts = [c["verdict"] for c in claims if c["claim_type"] == "verdict"]
    from_class = CLASS_VERDICT.get(sida_class) if sida_class is not None else None
    verdict = verdicts[0] if verdicts else from_class
    return {
        "verdict": verdict,
        "verdict_source": "text" if verdicts else "class",
        "text_agrees_with_class": (verdicts[0] == from_class) if verdicts and from_class else None,
        "text_verdicts": verdicts,
        "text_region_statements": sum(c["claim_type"] == "edited_region" for c in claims),
        "claims": region_claims(mask),
    }


def audit_draw(uids: Iterable[str]) -> list[str]:
    """The 30 extractions Dhanush checks (seed 42, salt ``r3_extract_v1``)."""
    return sida.draw(uids, AUDIT_N, AUDIT_SALT)


def audit_verdict(wrong: int) -> str:
    """More than 3 of the 30 wrong: Part B is "not scorable" and no HR-GT is given."""
    return "not scorable" if wrong > 3 else "scorable"


class MockExtractor:
    """Dry run only: a deterministic stand-in for the extraction model. It reads the text between
    the triple quotes and returns one verdict claim (from the first class word it finds) and one
    global claim, in the prompt's JSON."""

    @staticmethod
    def _verdict(low: str) -> str | None:
        for word, verdict in (("tampered", "locally_edited"), ("synthetic", "fully_generated"),
                              ("real", "real")):  # fmt: skip
            if word in low:
                return verdict
        return None

    def generate_with_system(self, _system: str, prompts: list[str]) -> list[str]:
        out = []
        for p in prompts:
            text = p.split('"""')[1] if p.count('"""') >= 2 else ""
            v = self._verdict(text.lower())
            claims = (
                [{"claim_type": "verdict", "text": text.split(".")[0], "verdict": v}] if v else []
            )
            claims.append({"claim_type": "global", "text": text, "verdict": None})
            out.append(json.dumps({"claims": claims}))
        return out
