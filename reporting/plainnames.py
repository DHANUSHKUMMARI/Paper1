"""Plain names for the manuscript v5 copies (27 Dec 2026, Dhanush: "explain generally rather than
using P1, P2, P3b").

The repository, the run records and the v4 manuscript name each test set by a protocol code
(P1 ... P7) and each extra run by an internal code (R1-R3, T3, CP5, CP6, notebook numbers). v5
names everything by what it is. ``plain(text)`` applies, in order:

1. ``PHRASES``: whole phrases of generated captions that mention internal runs, files or people,
   replaced by a sentence that says the same thing in general terms;
2. ``CODES``: the protocol codes, longest pattern first, replaced by the dataset's own name.

Presentation only: no number changes (``tools/make_v5_assets.py`` checks that every table body
keeps its numbers in the same order).
"""

from __future__ import annotations

import re

# 1. phrases of generated captions (exact text, LaTeX source)
PHRASES: tuple[tuple[str, str], ...] = (
    (
        "Ablation 2: semantic branch only (Holm family of 5).",
        "Semantic branch only (Holm family of 5).",
    ),
    ("Ablation 5 (Holm family of 3).", "Report grounding (Holm family of 3)."),
    (
        "Ablation 5 pre-registered $\\Delta$, its CI and Holm p only: it has no practical "
        "threshold (the three-part rule with 2 $\\times$ SD is ablation 2's), so no reading "
        "label is given.",
        "Only $\\Delta$, its CI and Holm p were pre-registered for this comparison: it has no "
        "practical threshold (the three-part rule with 2 $\\times$ SD belongs to the branch "
        "ablations), so no reading label is given.",
    ),
    ("Ablation 4: token deletion (descriptive).", "Token deletion (descriptive)."),
    ("on the L4 rerun", "on the rerun with an L4 GPU"),
    (
        "Source: notebook 27 (L4, bf16) on the 300 P6 deletion images; the faithfulness (CP5) "
        "table gives notebook 15's run on the same images (T4), hence Grad-CAM++ 0.502 here and "
        "0.503 there.",
        "Run on an L4 GPU in bf16 on the 300 deletion images of the explanation set; the "
        "faithfulness table gives the earlier run on the same images (T4 GPU), hence Grad-CAM++ "
        "0.502 here and 0.503 there.",
    ),
    ("Trace branch only (Holm family of 5; T3).", "Trace branch only (Holm family of 5)."),
    (
        "T3 was added after the main run by a dated ANALYSIS\\_PLAN amendment, before it ran; its "
        "statistics are pre-registered there, exactly as for ablation 2.",
        "This comparison was added after the main run by a dated amendment to the analysis plan, "
        "written before it ran; its statistics were fixed there in advance, exactly as for the "
        "semantic-only ablation.",
    ),
    ("(docs/EXPERIMENT\\_LOG.md, 23 Dec 2026)", "(experiment log, 23 Dec 2026)"),
    (
        "post hoc (dated ANALYSIS\\_PLAN amendments)",
        "post hoc (dated amendments to the analysis plan)",
    ),
    (
        "Post hoc: notebook 29's claim flow from CP6's per-report file, used only after it "
        "reproduced every hashed CP6 count (reporting/claimflow.py).",
        "Post hoc: counted from the per-report records of the explanation run, and used only "
        "after it reproduced every count that run had published.",
    ),
    (
        "R3\\textsuperscript{\\dag}: SIDA-7B fidelity check.",
        "SIDA-7B\\textsuperscript{\\dag} fidelity check.",
    ),
    (
        "(projected R3 total 37.47 CU, cap 15.00 CU)",
        "(projected total 37.47 compute units against a pre-registered cap of 15.00)",
    ),
    ("(R3, SIDA's main reading)", "(SIDA's main reading)"),
    ("on the sets notebook 20 scored it on", "on the sets it was scored on"),
    (" post hoc (R2).", " post hoc."),
    ("Ablation 2", "The semantic-only ablation"),
    ("ablation 2", "the semantic-only ablation"),
    ("(CP4, dev split)", "(development split)"),
)

# 2. protocol codes -> dataset names (regex, replacement); order matters
CODES: tuple[tuple[str, str], ...] = (
    # SID-Set validation split
    (r"SID-Set validation split \(P3b, ", "SID-Set validation split ("),
    (r"SID-Set \(P3b\)", "SID-Set"),
    (r"SID-Set P3b", "SID-Set"),
    (r"\bP3b\b", "SID-Set"),
    # BR-Gen
    (r"\bP3 BR-Gen\b", "BR-Gen"),
    (r"\bP3 unseen editors\b", "BR-Gen, unseen editors"),
    (r"\bP3 unseen\b", "BR-Gen unseen"),
    (r"\bP3 all\b", "BR-Gen all"),
    (r"\bP3:", "BR-Gen:"),
    (r"\bP3\b", "BR-Gen"),
    # Chameleon
    (r"\bP4 \(Chameleon, ", "Chameleon ("),
    (r"\bP4 Chameleon\b", "Chameleon"),
    (r"\bP4\b", "Chameleon"),
    # GenImage test
    (r"\bP1 \(eight GenImage generators", "GenImage (eight generators"),
    (r"\bP1 real/generated \+ P2 edited\b", "GenImage real/generated + DiffSeg30k edited"),
    (r"\bP1 \+ P2\b", "GenImage + DiffSeg30k"),
    (r"\bP1 test\b", "GenImage test"),
    (r"\bP1\b", "GenImage"),
    # DiffSeg30k held-out editors
    (r"\bMain \(P2: ", "Main (DiffSeg30k held-out editors: "),
    (r"\bP2\b", "DiffSeg30k"),
    # perturbations, explanation set, Claims-Edit
    (r" \(P5\)", ""),
    (r"\bP5\b", "perturbation"),
    (r"\bP6 image subset\b", "MLLM image subset"),
    (r"\bP6\$_\{\\mathrm\{mllm\}\}\$", "MLLM image subset"),
    (r"\bthe 300 P6\b", "the 300"),
    (r"\b1,474 P6 reports\b", "1,474 reports of the explanation set"),
    (r" \(P6\)", " (explanation set)"),
    (r"\bP6, ", "explanation set, "),
    (r"\bP6 evidence\b", "explanation-set evidence"),
    (r"\bAll P6\b", "All explanation-set images"),
    (r"\bP6 part\b", "Explanation-set part"),
    (r"\bP6\b", "explanation set"),
    (r" \(P7\)", ""),
    (r"\bP7\b", "Claims-Edit"),
)

# shorter forms where a figure has little room (applied to figure labels before PHRASES)
FIGURE_PHRASES: tuple[tuple[str, str], ...] = (
    ("All P6", "All images"),
    ("P6 image subset", "MLLM subset"),
)

_CODES = tuple((re.compile(p), r) for p, r in CODES)
LEFTOVER = re.compile(
    r"(?<![-\w])(?:P[1-7]b?|R[123]|T3|CP\d)\b|notebook \d+|\bnb \d+|docs/|tools/|ANALYSIS\\?_PLAN"
    r"|Dhanush|\.py\b"
)


def plain(text: str, *, figure: bool = False) -> str:
    """``text`` with internal phrases and protocol codes replaced by plain names; ``figure``
    first applies the shorter forms of ``FIGURE_PHRASES``."""
    for old, new in FIGURE_PHRASES if figure else ():
        text = text.replace(old, new)
    for old, new in PHRASES:
        text = text.replace(old, new)
    for pat, new in _CODES:
        text = pat.sub(new, text)
    return text


def leftovers(text: str) -> list[str]:
    """Internal labels still in ``text`` (LaTeX comments ignored)."""
    body = re.sub(r"(?m)(?<!\\)%.*$", "", text)
    return LEFTOVER.findall(body)


_CODE_TOKEN = re.compile(r"(?<![-\w])(?:P[1-7]b?|R[123]|T3|CP\d)\b")


def table_numbers(tex: str) -> list[str]:
    """The numbers of every tabular body of ``tex`` in order, protocol codes removed first: the
    plain copy of a table must keep exactly this list."""
    out: list[str] = []
    for body in re.findall(r"\\begin\{tabular\}(.*?)\\end\{tabular\}", tex, flags=re.S):
        body = _CODE_TOKEN.sub("", body)
        out += re.findall(r"(?<![A-Za-z\d])\d+(?:[.,]\d+)*(?![A-Za-z\d])", body)
    return out
