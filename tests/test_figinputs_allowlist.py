"""Notebook 29's table gate: exact match with the tagged RESULTS.md, except the exact allowlisted
blocks of ``figinputs.ALLOWED_DIFFS`` (Dhanush, 26 Dec 2026, fix A narrowed)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from reporting import figinputs as fi

ENTRY = fi.ALLOWED_DIFFS[0]
HEAD = ["# RESULTS", "", "### efficiency", "", "Files: `tables/efficiency.csv`", ""]
OTHER = ["| `runs/phase_c/block_timings.json` | 8 values | " + "a" * 64 + " |"]
TAIL = ["", "### published", "", "Files: `tables/published.csv`", "", "| `arXiv:x` | 24 values |"]


def tagged() -> list[str]:
    return [*HEAD, *OTHER, *ENTRY["tagged"], *TAIL]


def rebuilt() -> list[str]:
    return [*HEAD, *OTHER, *ENTRY["rebuilt"], *TAIL]


def test_allowlisted_difference_passes():
    applied = fi.compare(rebuilt(), tagged())
    assert applied == [ENTRY]
    rec = fi.allowlist_record(applied)[0]
    assert rec["commit"] == "4efaad8"
    assert rec["date"] == "2026-12-24"
    assert "no number changed" in rec["reason"]
    assert rec["tagged"] == list(ENTRY["tagged"])
    assert rec["rebuilt"] == list(ENTRY["rebuilt"])


def test_other_change_in_the_efficiency_section_stops():
    lines = rebuilt()
    lines[lines.index(OTHER[0])] = OTHER[0].replace("8 values", "9 values")
    tag = tagged()
    with pytest.raises(fi.Stop, match="differs from the tag"):
        fi.compare(lines, tag)


def test_extra_change_inside_the_allowlisted_lines_stops():
    lines = rebuilt()
    k = lines.index(ENTRY["rebuilt"][1])
    lines[k] = lines[k].replace("3 values", "4 values")
    tag = tagged()
    with pytest.raises(fi.Stop):
        fi.compare(lines, tag)


def test_change_elsewhere_stops():
    lines = rebuilt()
    lines[-1] = "| `arXiv:x` | 25 values |"
    tag = tagged()
    with pytest.raises(fi.Stop, match="differs from the tag"):
        fi.compare(lines, tag)


def test_a_rebuild_without_the_expected_change_stops():
    tag = tagged()
    with pytest.raises(fi.Stop):
        fi.compare(tag, tag)  # the allowlist is the exact expected difference


def test_the_block_outside_its_section_is_not_allowlisted():
    moved = [*HEAD, *OTHER, *TAIL, *ENTRY["tagged"]]  # the tagged block under "### published"
    expected, applied = fi.expected_render(moved)
    assert applied == []
    assert expected == moved
    rebuilt_moved = [*HEAD, *OTHER, *TAIL, *ENTRY["rebuilt"]]
    with pytest.raises(fi.Stop):
        fi.compare(rebuilt_moved, moved)


def test_the_real_tag_holds_the_block_once_in_its_section():
    repo = Path(__file__).resolve().parents[1]
    try:
        text = fi.tagged_results(repo)
    except (fi.Stop, subprocess.CalledProcessError):
        pytest.skip("tag v1.0-results not available in this checkout")
    lines = text.rstrip("\n").split("\n")
    expected, applied = fi.expected_render(lines)
    assert applied == [ENTRY]
    assert len(expected) == len(lines) - 1  # 3 tagged lines become 2
