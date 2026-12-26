"""R3's compute as recorded in docs/EXPERIMENT_LOG.md (CU by balance, read by Dhanush).

The balance readings exist only in the ledger, not in notebook 20's tables; the test
``tests/test_pub.py::test_r3_ledger_matches_experiment_log`` checks every value here against the
ledger rows, so this module cannot drift from it.
"""

from __future__ import annotations

R3_SESSIONS = (  # (label, notebook, GPU, GPU hours or None, CU by balance, balance before, after)
    ("Fidelity subset (CPU)", "35a", "none (CPU runtime)", 0.762, 0.01, 48.95, 48.94),
    ("Session 1: failed at the end of the fidelity block", "35", "L4", None, 2.21, 48.94, 46.73),
    (
        "Session 2: fidelity done; Part A stopped after 3 × 50 images",
        "35",
        "L4",
        0.864,
        2.20,
        46.73,
        44.53,
    ),
    ("Part A", "35", "L4 (bf16, batch 1)", 2.671, 7.18, 44.53, 37.35),
    ("Part B probe (stopped: over budget)", "35b", "L4 (bf16, batch 1)", 0.460, 1.37, 37.35, 35.98),
)
