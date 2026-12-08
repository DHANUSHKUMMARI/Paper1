"""reporting.integrity: text-only manuscript checks (no LaTeX build)."""

import csv
from pathlib import Path

from reporting import integrity

REPO = Path(__file__).resolve().parents[1]
VC_KEPT_IN_V2 = 3  # \VC tags the v2 port kept on purpose; resolving them may lower the count
RESULTS = """| C | Experiment | Value | Criterion | Status | Source |
|---|---|---|---|---|---|
| C1 | P1 test | PENDING | x | **PENDING** | — |
| C2 | CP6 criterion 1 | True | x | **PASS** | f |
"""
TEX = r"""\newcommand{\PENDING}[1]{x}
Accuracy was 0.785 and 97.5\% of images. % a comment with 0.123 and \PENDING{c}
Our model outperforms the probe. % claim: C2
It generalizes to new editors. % claim: C1
Robustness is reported, and the area is \PENDING{P2}. \CITE{ref}
SegFormer reaches 0.951 on unseen editors. % source: DiffSeg30k paper, Table 4
An untraced value 0.4242 here, and 20\% of 3 images in v1.4.
\bibitem{r1} A paper that generalizes, 2020, 0.999.
"""


def _csv(tmp_path, values):
    p = tmp_path / "t.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["value"])
        w.writeheader()
        w.writerows({"value": v} for v in values)
    return p


def test_tags_skip_definitions_and_comments():
    t = integrity.tags(TEX)
    assert t["PENDING"] == [5]
    assert t["CITE"] == [5]
    assert t["VC"] == []


def test_claim_words_need_a_mark_and_a_pass_row():
    bad = integrity.claim_words(TEX, integrity.matrix_status(RESULTS))
    assert [(b["line"], b["word"]) for b in bad] == [(4, "generalizes")]
    assert "C1 has no PASS row" in bad[0]["why"]
    unmarked = integrity.claim_words("We are state-of-the-art.", {})
    assert unmarked[0]["why"].startswith("no '% claim")


def test_robustness_and_the_bibliography_are_not_claims():
    assert integrity.claim_words("Robustness curves.\n\\bibitem{x} robust and SOTA", {}) == []


def test_numbers_trace_at_the_printed_precision(tmp_path):
    nums = integrity.numbers(TEX)
    assert [n["text"] for n in nums] == ["0.785", "97.5\\%", "0.951", "0.4242", "20\\%"]
    assert nums[4]["value"] == 0.2
    assert nums[4]["decimals"] == 2
    assert nums[1]["value"] == 0.975
    vals = integrity.table_values([_csv(tmp_path, [0.78460937, 0.9753, 0.2049, "PENDING:x"])])
    left = [n["text"] for n in integrity.untraced(nums, vals)]
    assert left == ["0.4242"]  # 0.951 is declared by its % source: mark
    bare = [n["text"] for n in integrity.untraced(nums, [0.785, 0.975, 0.4242])]
    assert bare == ["20\\%"]


def test_check_fails_until_everything_is_clean(tmp_path):
    rep = integrity.check(TEX, RESULTS, [_csv(tmp_path, [0.785, 0.975, 0.4242])])
    assert rep["pass"] is False
    assert rep["tags"]["PENDING"]["count"] == 1
    assert rep["secrets"] == []
    clean = "Accuracy 0.785. Our model outperforms the probe. % claim: C2\n"
    assert integrity.check(clean, RESULTS, [_csv(tmp_path, [0.785])])["pass"] is True
    assert integrity.check(clean, None, [_csv(tmp_path, [0.785])])["pass"] is False


def test_the_committed_manuscript_is_scanned_without_error():
    tex = (REPO / "paper" / "eviground_manuscript.tex").read_text()
    rep = integrity.check(tex, RESULTS, [])
    assert set(rep["tags"]) == set(integrity.TAGS)
    # v2 keeps 3 \VC tags (Dhanush, 8 Dec): a new one fails here; any tag left fails the verdict
    assert rep["tags"]["VC"]["count"] <= VC_KEPT_IN_V2
    if any(v["count"] for v in rep["tags"].values()):
        assert rep["pass"] is False
    assert rep["numbers"]["found"] > 0


def test_uv_is_counted_in_the_bibliography_and_figslot_in_the_body():
    tex = "\n".join(
        [
            r"\newcommand{\UV}{\textsuperscript{UV}}",
            r"\newcommand{\figslot}[3]{#1}",
            r"Body \figslot{a}{b}{c} and \figslot {d}{e}{f}; a \UV in the body is not an entry.",
            r"\begin{thebibliography}{9}",
            r"\bibitem{b1} A. Author, Title. \UV",
            r"\bibitem{b2} B. Author, Title.",
            r"\bibitem{b3} C. Author, Title.\UV{}",
            r"\bibitem{b4} \UVfoo not a tag",
            r"% \UV in a comment",
            r"\end{thebibliography}",
            r"Appendix text after the references, \UV here is not an entry.",
        ]
    )
    t = integrity.tags(tex)
    assert t["figslot"] == [3, 3]
    assert t["UV"] == [5, 7]


def test_a_bracketed_source_mark_declares_only_the_numbers_it_names():
    tex = "Edited share 1\\% to 90\\%, and IoU 0.510. % source[1\\%, 90\\%]: crop rule, spec M1\n"
    nums = integrity.numbers(tex)
    assert [n["declared"] for n in nums] == ["crop rule, spec M1", "crop rule, spec M1", None]
    assert [n["text"] for n in integrity.untraced(nums, [])] == ["0.510"]


def test_half_a_unit_of_the_last_digit_traces_a_number():
    nums = integrity.numbers("Recall 0.473 and 0.423, accuracy 0.475.\n")
    left = [n["text"] for n in integrity.untraced(nums, [0.4725, 0.4225, 0.4762])]
    assert left == ["0.475"]
