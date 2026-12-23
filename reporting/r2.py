"""R2: DeepLab v3+ trained by us on our DiffSeg30k training split (post hoc; ANALYSIS_PLAN
amendment of 23 Dec 2026), from notebook 30's blocks, per-image counts and P3 log.

Descriptive, like TruFor (no tests, no decision rule):
- **P2** on the 1,948 images outside the CP4 dev hold-out (main) and on all 2,434 (secondary):
  image-level edited accuracy, pooled edited IoU and F1, each with its image-bootstrap 95% CI,
  and ours (unified, seed 42) - DeepLab v3+ paired on the same images;
- **P3** on all 6,000 images and the unseen methods: pooled IoU and F1 with the BR-Gen source image
  as the unit, and the paired differences.
The same code paths as TruFor (``baselines.trufor_p2`` / ``trufor_p3``, ``p2rest._trufor``): each
CSV and log must recompute its block, and our rows are read only as the Phase C checks accepted
them. Both blocks must come from one run (:func:`one_run`), or every result is PENDING. The
DiffSeg30k paper's numbers are quoted as published, on their own split (``PUBLISHED``), never
paired.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reporting import baselines as bl
from reporting import p2rest, registry

NAME = "DeepLab v3+"
BLOCKS = {"p2": "r2_deeplab_p2", "p3": "r2_deeplab_p3"}
P3_LOG = "r2_p3_deeplab_images.jsonl"
LABEL = (
    "post hoc (R2, 23 Dec 2026); trained by us on our training split; not the DiffSeg30k "
    "paper's checkpoint"
)
# as printed in the DiffSeg30k paper (arXiv 2511.19111, Table 4), on its own Glide + Kolors
# hold-out; never compared with our numbers on the same images
PUBLISHED = (
    {
        "model": "DeepLab v3+ (DiffSeg30k paper)",
        "metric": "edited IoU",
        "value": 0.927,
        "source": "arXiv 2511.19111v3, Table 4",
        "split": "the paper's Glide + Kolors hold-out",
    },
    {
        "model": "SegFormer (DiffSeg30k paper)",
        "metric": "edited IoU",
        "value": 0.951,
        "source": "arXiv 2511.19111v2, Table 4",
        "split": "the paper's Glide + Kolors hold-out",
    },
)


# provenance fields both blocks must share: one trained model, one code tree, one GPU / dtype
SAME_RUN = ("model_sha256", "code", "hardware", "recipe")


def one_run(blocks: Mapping[str, Any]) -> Any:
    """PENDING unless the loaded blocks share :data:`SAME_RUN` (a block left from an earlier run of
    notebook 30, e.g. after a code or model change, is never paired with a newer one); None when
    they match or fewer than two are loaded."""
    loaded = {k: b for k, b in blocks.items() if not registry.is_pending(b)}
    if len(loaded) < 2:
        return None
    for key in SAME_RUN:
        vals = [(b.get("_provenance") or {}).get(key) for b in loaded.values()]
        if any(v is None for v in vals) or any(v != vals[0] for v in vals):
            return registry.pending(
                f"block_{BLOCKS['p3']}.json",
                f"the R2 blocks are from different runs ({key} differs)",
            )
    return None


def _info(block: Any) -> Any:
    if registry.is_pending(block):
        return block
    prov = block.get("_provenance") or {}
    return {
        "file": Path(block["_file"]).name,
        "sha256": block["_sha256"],
        "code": bl.code_src(block),
        "label": block.get("label"),
        "hardware": bl.hardware_label(block),
        "protocol": prov.get("protocol"),
        "model_sha256": prov.get("model_sha256"),
    }


def run(
    phase_c: Path,
    main: Mapping[str, Any],
    checkpoints: Path,
    ours42: Any,
    *,
    expected: str | None = p2rest.DEV_SHA256,
    sizes: tuple[int, int, int] | None = (p2rest.P2_ALL, p2rest.P2_DEV, p2rest.P2_REST),
    **boot: Any,
) -> dict[str, Any]:
    """``{"inputs", "blocks", "results": {"p2_rest", "p2", "p3"}, "published"}``. ``ours42`` is
    ``p2rest``'s seed-42 entry (``PHASE_C['p2_rest']['ours'][42]``); each result is PENDING on
    its own."""
    phase_c = Path(phase_c)
    res: dict[str, Any] = {"inputs": {}, "blocks": {}, "results": {}, "published": PUBLISHED}
    blocks = {k: bl.load_block(phase_c, n, res) for k, n in BLOCKS.items()}
    if mixed := one_run(blocks):
        res["blocks"] = dict.fromkeys(blocks, mixed)
        res["results"] = dict.fromkeys(("p2_rest", "p2", "p3"), mixed)
        return res
    res["blocks"] = {k: _info(b) for k, b in blocks.items()}
    dev = p2rest.load_dev(checkpoints, expected)
    if registry.is_pending(dev):
        res["results"]["p2_rest"] = dev
    else:
        res["results"]["p2_rest"] = p2rest._trufor(
            phase_c, ours42, dev["uids"], sizes, res, block_name=BLOCKS["p2"], **boot
        )
    res["results"]["p2"] = bl.trufor_p2(
        phase_c, blocks["p2"], bl.ours_rescore(phase_c, main, "p2"), res, **boot
    )
    res["results"]["p3"] = bl.trufor_p3(
        phase_c, blocks["p3"], bl.ours_rescore(phase_c, main, "p3"), res, log=P3_LOG, **boot
    )
    return res
