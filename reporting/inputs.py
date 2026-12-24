"""The explicit input registry for notebook 20 (docs/ANALYSIS_PLAN.md, section 5).

Every non-Phase C result file that a table, figure or RESULTS.md reads is named here with its
path under the Drive root ``Paper 1/``. Nothing is globbed. A file that is missing, unreadable or
lacks a required key becomes ``PENDING``; a number is never typed by hand. Phase C blocks are read
only through ``reporting.registry.phase_c_blocks`` (one code hash, one hardware label).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reporting import registry

# name -> path relative to the Drive root ("Paper 1/")
FILES: dict[str, str] = {
    # CP1: the metadata-shortcut classifier on harmonized training crops
    "cp1_integrity": "runs/checkpoints/cp1_data_integrity.json",
    "cp4_dev": "runs/checkpoints/cp4_generalization_gate_seed42.json",
    "cp4_dev_ctx": "runs/checkpoints/cp4_generalization_gate_seed42_ctx.json",
    # notebook 08 on validation images (CP3 model, then the context-crop model)
    "cp4_locdiag": "runs/checkpoints/localization_diagnosis_seed42.json",
    "cp4_locdiag_ctx": "runs/checkpoints/localization_diagnosis_seed42_ctx.json",
    "cp5_faithfulness": "runs/cp5/cp5_evidence_faithfulness_seed42.json",
    "cp5_token_deletion": "runs/cp5/cp5_token_deletion_seed42.json",
    "cp6_analysis": "runs/cp6/cp6_analysis_seed42.json",
    # notebook 18 (Phase D): first-pass GR / HR-E
    "cp6_reports": "runs/cp6/cp6_reports_seed42.json",
    # CP6 criterion 2: the 30 marks of Dhanush's read (27 Nov), exported from the reading page
    "cp6_read30": "runs/cp6/cp6_read30_marks_seed42.json",
    "cp8_generation": "runs/cp8/cp8_generation_seed42.json",
    # the failed T4 attempt of 1 Dec: only ever in its own labelled table
    "t4_gate": "runs/phase_c/phase_c_gate_seed42.json",
    # notebook 17d (4 Dec): the labelled post-freeze P3b rerun; its code hash differs from the main
    # run, so it is never a Phase C main-table block: only ever in its own labelled table
    "p3b_postfreeze": "runs/phase_c/block_p3b_postfreeze.json",
    # notebook 20 (CPU): FLOPs per 256 x 256 tile and parameter counts, from the config only
    "efficiency_flops": "runs/report/efficiency_flops.json",
    # notebook 20b (CPU): NPR, AIDE and TruFor parameters and FLOPs on their adapters' inputs
    "efficiency_baseline_flops": "runs/report/efficiency_baseline_flops.json",
    # notebook 18c (CPU): ablation 5 statistics (ANALYSIS_PLAN, 15 Dec 2026 clarification)
    "ablation5": "runs/cp6/ablation5_seed42.json",
    # notebook 27 (L4): ablation 4, alpha vs Grad-CAM++ (16 Dec 2026 pre-registration)
    "ablation4": "runs/ablation4/ablation4_seed42.json",
    # notebook 28 (L4): NPR and AIDE under P5 (post hoc) and their peak GPU memory
    "p5_baselines": "runs/phase_c/p5_baselines.json",
    # notebook 31 (L4): TruFor's peak GPU memory, measured as notebook 28 measured NPR and AIDE
    "trufor_memory": "runs/phase_c/trufor_peak_memory.json",
    # the Claims-Edit rebuild (C4; ANALYSIS_PLAN 23 Dec 2026): notebook 19b's generation, then the
    # P7 metrics: notebook 33 (L4; ACC, pixel F1, CC) and notebook 34 (T4; reports, HR-GT)
    "cp8_v2_generation": "runs/cp8_v2/claims_edit_v2_generate_seed42.json",
    "p7_scoring": "runs/cp8_v2/p7_scoring_seed42.json",
    "p7_reports": "runs/cp8_v2/p7_reports_seed42.json",
    # notebook 32 (CPU): the multi-region check on P6 (post hoc, descriptive; 24 Dec 2026)
    "multiregion": "runs/report/multi_region_check.json",
}


def path(root: Path, name: str) -> Path:
    return Path(root) / FILES[name]


def load(root: Path, name: str) -> dict[str, Any]:
    """``{"name", "file", "sha256", "data", "hardware"}`` or PENDING (missing or not JSON)."""
    p = path(root, name)
    if not p.is_file():
        return registry.pending(p.name)
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError) as exc:
        return registry.pending(p.name, f"unreadable: {exc.__class__.__name__}")
    return {
        "name": name,
        "file": FILES[name],
        "sha256": registry.sha256(p),
        "data": data,
        "hardware": hardware_of(data),
    }


def load_all(root: Path, names: Sequence[str] | None = None) -> dict[str, Any]:
    return {n: load(root, n) for n in (names or FILES)}


def hardware_of(data: Mapping[str, Any]) -> str:
    """The GPU a record was made on: ``hardware_label`` (top level, else a Phase C block's
    ``_provenance``), else ``session.gpu_name``, else ``cpu``."""
    label = data.get("hardware_label") or (data.get("_provenance") or {}).get("hardware_label")
    if label:
        return str(label)
    gpu = (data.get("session") or {}).get("gpu_name")
    return str(gpu) if gpu else "cpu"


def get(src: Mapping[str, Any], key: str) -> Any:
    """The value at a dotted key path, or PENDING naming the file and the missing path. A part
    that is an integer (``-1`` included) indexes a list."""
    if registry.is_pending(src):
        return src
    node: Any = src["data"]
    for part in key.split("."):
        node = _step(node, part)
        if node is _MISSING:
            return registry.pending(Path(src["file"]).name, f"missing key {key}")
    return node


_MISSING = object()


def _step(node: Any, part: str) -> Any:
    if isinstance(node, Mapping):
        return node.get(part, _MISSING)
    if isinstance(node, list):
        try:
            return node[int(part)]
        except (ValueError, IndexError):
            return _MISSING
    return _MISSING
