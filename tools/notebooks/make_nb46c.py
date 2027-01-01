"""Generator for ``notebooks/46c_stage3b_rerun.ipynb``: the one-try rerun of notebook 46a's gate under the
RADAR authors' package versions (ANALYSIS_PLAN, 1 Jan 2027, written after 46a's FAIL and before any
OpenSDID image was scored). The cells are notebook 46a's, with three changes only: torch 2.8.0,
torchvision 0.23.0 and transformers 4.57.1 are installed first (RADAR's requirements.txt at the pinned
commit); the gate goes to its own file; the map's largest score and the official script's own map on the
example are recorded as information. The rule, the box, the threshold and the images are 46a's. Change
notebook 46c only here, then run ``python tools/notebooks/make_nb46c.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_nb46a as a  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/46c_stage3b_rerun.ipynb"
META = {**METADATA, "colab": {"provenance": []}}
# RADAR's requirements.txt at commit 06dba26e: the three packages its inference touches
AUTHOR_VERSIONS = {"torch": "2.8.0", "torchvision": "0.23.0", "transformers": "4.57.1"}


def _sub(text: str, old: str, new: str) -> str:
    """Replace exactly one occurrence, so a change in notebook 46a cannot slip through unnoticed."""
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence in notebook 46a's cell of: {old[:60]!r}")
    return text.replace(old, new)


C00 = r"""# 46c · Stage 3b rerun (CPU): notebook 46a's gate once more, under the RADAR authors' package versions

**Plan:** ANALYSIS_PLAN, "1 Jan 2027 — Stage 3b: one rerun of the gate under the authors' package versions", written after notebook 46a's gate FAILED on RADAR's polarity and **before any OpenSDID image was scored**. **Post hoc**, like all of Stage 3b.

**Why:** in notebook 46a RADAR scored under 0.5 everywhere on its own example (largest mean 3.7e-7 inside the box), although its map equalled the official script's exactly. Colab had torch 2.14 and transformers 5.24; RADAR's `requirements.txt` pins torch 2.8.0, torchvision 0.23.0 and transformers 4.57.1.

**What changes from 46a:** only those three package versions (installed first, then checked). The cells, the rule, the box, the 0.5 threshold, the 5 fidelity images and the weights (checked against the SHA-256 that 46a recorded) are 46a's. Also recorded, as information only: the largest score and the 99th percentile of RADAR's map on the example and the official script's own map on the example compared with ours.

**One try.** PASS: notebook 46 scores both systems under these versions (a separate PR). FAIL: RADAR is dropped and reported as such; Mesorch alone goes to notebook 46 under Colab's versions (its 46a gate passed). Either way 46a's FAIL is kept and reported. The map is never flipped.

**Approval:** Dhanush asked for this plan on 1 Jan 2027; run it only after he approves the run. It counts against the 4.5 CU Stage 3b cap (by balance, stop at 4.1). This notebook stops at 0.3 at the latest; estimated about 0.1.

**Runtime: CPU** (Runtime → Change runtime type → CPU). About 3 GB of packages are installed first (the torch 2.8.0 wheel from PyPI brings its CUDA libraries, unused here).

**How to run:** set the runtime to **CPU** and type the balance in cell 2 **before connecting**, then **Run all** once. Use a **fresh runtime**: cell 1b stops if torch was already imported.

**Results** (send to Claude):
- `Paper 1/runs/opensdid/stage3b_gate_authors_versions.json` (PASS or FAIL, every number);
- `compute_stage3b_gate_authors_versions.json`;
- the balance, read after you **disconnect the runtime**."""

C01B = r"""# Cell 1b: the RADAR authors' package versions (requirements.txt at 06dba26e), installed before torch is imported
AUTHOR_VERSIONS = __AUTHOR_VERSIONS__
if not DRY:
    assert 'torch' not in sys.modules, 'torch is already imported: restart the runtime and Run all once'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *(f'{k}=={v}' for k, v in AUTHOR_VERSIONS.items()),
                    'huggingface_hub<1.0'], check=True)   # transformers 4.57 needs huggingface_hub below 1.0
    import importlib.metadata as _md
    INSTALLED = {k: _md.version(k) for k in AUTHOR_VERSIONS}
    import torch, torchvision, transformers
    assert torch.__version__.split('+')[0] == AUTHOR_VERSIONS['torch'], f'torch {torch.__version__} (stop: tell Claude)'
    assert torchvision.__version__.split('+')[0] == AUTHOR_VERSIONS['torchvision'], f'torchvision {torchvision.__version__}'
    assert transformers.__version__ == AUTHOR_VERSIONS['transformers'], f'transformers {transformers.__version__}'
else:
    INSTALLED = {'dry_run': 'not installed'}
print('versions:', INSTALLED)""".replace("__AUTHOR_VERSIONS__", repr(AUTHOR_VERSIONS))

C02 = _sub(a.C02, "STEP = 'Stage 3b gate (CPU)", "STEP = 'Stage 3b rerun under the authors\\' versions (CPU, plan of 1 Jan 2027), else as 46a:")
C02 = _sub(C02, "GATE = OUT / 'stage3b_gate.json'", "GATE = OUT / 'stage3b_gate_authors_versions.json'   # 46a's FAIL file is kept")
C02 = _sub(C02, "COMPUTE_NAME = 'compute_stage3b_gate.json'", "COMPUTE_NAME = 'compute_stage3b_gate_authors_versions.json'")
C02 = _sub(C02, "'eviground_stage3b_dry'", "'eviground_stage3b_dry_46c'")
C03 = _sub(a.C03, "MY_ENTRY = {'notebook': '46a',", "MY_ENTRY = {'notebook': '46c',")
C08 = _sub(
    a.C08,
    "    POLARITY = stage3b.polarity(RADAR_PRED(EXAMPLE))\n",
    "    _map = RADAR_PRED(EXAMPLE)\n"
    "    POLARITY = stage3b.polarity(_map)\n"
    "    POLARITY['map_max'] = float(_map.max())                 # information only\n"
    "    POLARITY['map_p99'] = float(np.percentile(_map, 99))\n",
)
C08 = _sub(
    C08,
    "print('polarity:', POLARITY, since_start())",
    "    with stage3b.pinned(DINO_DIR, DEPTH_DIR):   # the official script on its own example (information only)\n"
    "        _official = stage3b.radar_official(ROOTS['radar'], RADAR_CKPT,\n"
    "                                           ROOTS['radar'] / stage3b.PINS['radar']['example'], SIZE['radar'])\n"
    "    POLARITY['official_on_example'] = {**stage3b.fidelity(_official, _map), 'map_max': float(_official.max())}\n"
    "print('polarity:', POLARITY, since_start())",
)
C10 = _sub(a.C10, "'true_mask_information': TRUE_MASK, 'session': info,",
           "'true_mask_information': TRUE_MASK, 'session': info, 'installed': INSTALLED,\n"
           "    'author_versions': AUTHOR_VERSIONS, 'rerun_of': 'stage3b_gate.json (notebook 46a, FAIL)',")
C10 = _sub(C10, "    assert HASH_CHECK['recorded_now'] and", "    assert 'official_on_example' in _g['polarity']\n    assert HASH_CHECK['recorded_now'] and")

CELLS = [
    md("c00", C00),
    code("c01", a.C01),
    code("c01b", C01B),
    code("c02", C02),
    code("c03", C03),
    code("c04", a.C04),
    code("c05", a.C05),
    code("c06", a.C06),
    code("c07", a.C07),
    code("c08", C08),
    code("c09", a.C09),
    code("c10", C10),
]


if __name__ == "__main__":
    sys.exit(main(TARGET, CELLS, metadata=META))
