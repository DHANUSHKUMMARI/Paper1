"""P2 on the other 80% (ANALYSIS_PLAN amendment of 23 Dec 2026).

RESEARCH_SPEC (CP4 row): "If no fix is used the paper reports the full test sets; if the fix is
used, the other 80%, with baselines on the same 80%." The context-crop fix was used, but the
Phase C P2 results were computed on all 2,434 P2 images, which include the 486 images of the
frozen CP4 development hold-out. This module re-scores P2 on the 1,948 images outside it, from the
per-image counts already hashed in the results tag, with the same metric and bootstrap code:

- ours, seeds 42 / 123 / 2026: pooled edited IoU and F1 with 95% image bootstrap CIs
  (``phase_c_stats._pixel_ci``), and the mean and sample SD over the seeds;
- TruFor (released weights, zero-shot): image-level edited accuracy, pooled IoU and F1 with CIs,
  and ours - TruFor paired on the same images (``baselines._p2_stats`` / ``_paired``);
- ablation 2: the P2 comparisons on the 1,948 images; P1 and P3 unchanged; Holm over the family
  of 5 and the three-part rule (``ablation2._compare`` / ``decide``) rerun on the new family.

The dev list is the frozen CP4 split (Drive ``runs/checkpoints/cp4_dev_split.json``, written
17 Nov 2026 06:31 UTC, before the fix was committed). Its sorted-list SHA-256 must recompute to
the value recorded in the tag-hashed CP4 gate file, else everything here is PENDING. Every count
is checked: 2,434 rows, 486 of them in the dev list, 1,948 left. The full-set results stay in
their own tables as the labelled secondary rows.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reporting import ablation2 as a2
from reporting import baselines as bl
from reporting import phase_c_stats as pcs
from reporting import registry, stats

DEV_FILE = "cp4_dev_split.json"
# recorded in the tag-hashed cp4_generalization_gate_seed42.json (dev_split.dev_sha256)
DEV_SHA256 = "1e0792a8f474b54d302e504b785049d6da49a80cc3cc60af6f72981ce2841cbb"
P2_ALL, P2_DEV, P2_REST = 2434, 486, 1948
LABEL = "P2, other 80% (1,948 images outside the CP4 dev hold-out; amendment of 23 Dec 2026)"


def load_dev(checkpoints: Path, expected: str | None = DEV_SHA256) -> Any:
    """The frozen CP4 dev uids with the file's SHA-256, or PENDING. The sorted-list hash must
    recompute to the stored one and, unless ``expected`` is None (dry run), to ``DEV_SHA256``."""
    from eviground.eval.devsplit import file_list_sha256

    path = Path(checkpoints) / DEV_FILE
    if not path.is_file():
        return registry.pending(DEV_FILE, "not found")
    data = json.loads(path.read_text())
    uids = data.get("dev_uids") or []
    got = file_list_sha256(uids)
    if got != data.get("dev_sha256"):
        return registry.pending(DEV_FILE, "its uid list does not recompute its dev_sha256")
    if expected is not None and got != expected:
        return registry.pending(
            DEV_FILE, f"dev_sha256 {got[:12]} is not the tagged {expected[:12]}"
        )
    return {
        "uids": frozenset(uids),
        "file": str(path),
        "sha256": registry.sha256(path),
        "dev_sha256": got,
    }


def split_rows(
    rows: Sequence[Mapping[str, Any]],
    dev: frozenset[str],
    sizes: tuple[int, int, int] | None = (P2_ALL, P2_DEV, P2_REST),
) -> Any:
    """The rows outside the dev list, or PENDING unless the counts are the expected ones
    (``sizes`` None: no count check; the dry runs' fake worlds only)."""
    uids = [r["uid"] for r in rows]
    rest = [r for r in rows if r["uid"] not in dev]
    if sizes is None:
        return rest
    n_all, n_dev, n_rest = sizes
    if len(uids) != n_all or len(set(uids)) != n_all:
        return registry.pending("P2 rows", f"{len(uids)} rows ({len(set(uids))} uids), not {n_all}")
    if len(rows) - len(rest) != n_dev or len(rest) != n_rest:
        return registry.pending("P2 rows", f"{len(rows) - len(rest)} in the dev list, not {n_dev}")
    return rest


def _ours(
    phase_c: Path,
    pc: Mapping[str, Any],
    dev: frozenset[str],
    sizes: tuple[int, int, int] | None,
    **boot: Any,
) -> dict[str, Any]:
    """Per seed: the pooled IoU / F1 CIs on the rest, with the source CSV; PENDING per seed."""
    out: dict[str, Any] = {}
    for seed in pcs.SEEDS:
        entry = (pc.get("pixel_ci") or {}).get(f"s{seed}_p2")
        if entry is None or registry.is_pending(entry):
            out[seed] = entry or registry.pending(
                f"rescore_s{seed}_p2", "not accepted by notebook 20"
            )
            continue
        rows = registry.read_csv(Path(phase_c) / entry["csv"])
        rest = rows if registry.is_pending(rows) else split_rows(rows, dev, sizes)
        if registry.is_pending(rest):
            out[seed] = rest
            continue
        out[seed] = {
            "csv": entry["csv"],
            "rows": rest,
            "images": len(rest),
            **pcs._pixel_ci(rest, None, **boot),
        }
    return out


def _seed_summaries(ours: Mapping[int, Any]) -> Any:
    if any(registry.is_pending(v) for v in ours.values()):
        return registry.pending("rescore_counts_s*_p2.csv", "a seed is PENDING")
    return {
        m: stats.seed_summary([ours[s][m]["estimate"] for s in pcs.SEEDS]) for m in ("iou", "f1")
    }


def _trufor(
    phase_c: Path,
    ours42: Any,
    dev: frozenset[str],
    sizes: tuple[int, int, int] | None,
    res: dict[str, Any],
    block_name: str = bl.P2_COUNTS_BLOCK,
    **boot: Any,
) -> Any:
    """A baseline on the rest (TruFor; R2's DeepLab v3+ with ``block_name``), and ours - baseline
    on the same images; the CSV must still recompute its block on the full set first (as
    ``baselines.trufor_p2`` requires)."""
    block = bl.load_block(phase_c, block_name, res)
    if registry.is_pending(block):
        return block
    rows = bl.block_csv(phase_c, block, res)
    if registry.is_pending(rows):
        return rows
    why = bl._p2_mismatch(rows, block["p2"]["all"])
    if why:
        return registry.pending(block["csv"], f"does not recompute its block: {why}")
    rest = split_rows(rows, dev, sizes)
    if registry.is_pending(rest) or registry.is_pending(ours42):
        return rest if registry.is_pending(rest) else ours42
    by = {r["uid"]: r for r in ours42["rows"]}
    if any(r["uid"] not in by for r in rest):
        return registry.pending(block["csv"], "baseline images missing from our rows")
    n = len(rest)
    base, ours = bl._p2_stats(rest), bl._p2_stats([by[r["uid"]] for r in rest])
    return {
        "block": {**bl._common(block), "csv_sha256": block["csv_sha256"]},
        "csv": block["csv"],
        "images": n,
        "metrics": {m: bl._ci(base[m], n, **boot) for m in bl.P2_METRICS},
        "paired": {m: bl._paired(ours[m], base[m], n, n, **boot) for m in bl.P2_METRICS},
    }


_DECISION_KEYS = ("p_holm", "ci_excludes_0", "holm_below_alpha", "exceeds_two_sd", "verdict")


def _first_pending(*items: Any) -> Any:
    """The first PENDING item, or None."""
    return next((x for x in items if registry.is_pending(x)), None)


def _rest_pair(
    phase_c: Path, pc: Mapping[str, Any], dev: frozenset[str], sizes: tuple[int, int, int] | None
) -> Any:
    """Both models' P2 rows on the rest, aligned by uid, or PENDING."""
    res: dict[str, Any] = {"blocks": {}, "inputs": {}}
    blk = registry.phase_c_blocks(phase_c, [a2.BLOCKS["p2"]])[a2.BLOCKS["p2"]]
    abl = a2._rows(phase_c, blk, res)
    full = a2._full_rows(phase_c, pc, "p2")
    bad = _first_pending(abl, full)
    if bad is not None:
        return bad
    f_rest, a_rest = split_rows(full, dev, sizes), split_rows(abl, dev, sizes)
    bad = _first_pending(f_rest, a_rest)
    return bad if bad is not None else a2._pixel_pair("p2", f_rest, a_rest)


def _family_entry(
    c: Mapping[str, Any], pair: Any, two_sd: Mapping[str, float], **boot: Any
) -> dict[str, Any]:
    """One comparison of the new family: P2 recomputed on the rest, P1 and P3 as they were."""
    if c["protocol"] != "P2":
        return {k: v for k, v in c.items() if k not in _DECISION_KEYS}
    cid = next(i for i, k, m in a2.FAMILY if k == "p2" and m == c["metric"])
    new = a2._compare(cid, "p2", c["metric"], pair, **boot)
    new["two_sd_fixed"], new["two_sd"] = new["two_sd"], two_sd[cid]
    return new


def _verdict_fixed(c: Mapping[str, Any]) -> str:
    """The verdict with the amendment's fixed full-set 2 x SD instead."""
    real = c["ci_excludes_0"] and c["holm_below_alpha"]
    return a2.REAL if real and abs(c["diff"]["estimate"]) > c["two_sd_fixed"] else a2.NOT_DETECTED


def _ablation2(
    phase_c: Path,
    pc: Mapping[str, Any],
    dev: frozenset[str],
    seeds: Any,
    sizes: tuple[int, int, int] | None,
    **boot: Any,
) -> Any:
    """The family of 5 with P2 on the rest; 2 x SD for P2 from the three seeds on the rest (the
    rule's own definition applied to the reported set; the fixed full-set value is kept too)."""
    base = pc.get("ablation2")
    if base is None or registry.is_pending(base.get("result")) or registry.is_pending(seeds):
        return registry.pending("ablation 2", "the full-set family or the seed summary is PENDING")
    pair = _rest_pair(phase_c, pc, dev, sizes)
    if registry.is_pending(pair):
        return pair
    two_sd = {"p2_iou": 2 * seeds["iou"]["std"], "p2_f1": 2 * seeds["f1"]["std"]}
    family = [_family_entry(c, pair, two_sd, **boot) for c in base["result"]["family"]]
    decided = a2.decide(family)
    for c in decided:
        if "two_sd_fixed" in c:
            c["verdict_fixed_two_sd"] = _verdict_fixed(c)
    result = {
        "label": f"{a2.LABEL}; P2 on the other 80%",
        "family": decided,
        "sign": a2.SIGN,
        "alpha": a2.ALPHA,
    }
    return {"blocks": base["blocks"], "result": result}


def run(
    phase_c: Path,
    pc: Mapping[str, Any],
    checkpoints: Path,
    *,
    expected: str | None = DEV_SHA256,
    sizes: tuple[int, int, int] | None = (P2_ALL, P2_DEV, P2_REST),
    **boot: Any,
) -> dict[str, Any]:
    """``{"dev", "ours", "seeds", "trufor", "ablation2"}``; any part PENDING on its own."""
    dev = load_dev(checkpoints, expected)
    if registry.is_pending(dev):
        return {"dev": dev, "ours": dev, "seeds": dev, "trufor": dev, "ablation2": dev}
    res: dict[str, Any] = {"inputs": {}}
    ours = _ours(phase_c, pc, dev["uids"], sizes, **boot)
    seeds = _seed_summaries(ours)
    return {
        "dev": {k: dev[k] for k in ("file", "sha256", "dev_sha256")},
        "ours": ours,
        "seeds": seeds,
        "trufor": _trufor(phase_c, ours.get(42), dev["uids"], sizes, res, **boot),
        "ablation2": _ablation2(phase_c, pc, dev["uids"], seeds, sizes, **boot),
    }
