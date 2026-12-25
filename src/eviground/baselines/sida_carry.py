"""R3: carrying the finished fidelity block over a code change (Dhanush, 25 Dec 2026).

Notebook 35's blocks record a hash of the code. The fix of the P3b fallback's label names
(``sida.p3b_subset``) changes that hash, so the finished fidelity block would rerun. Dhanush chose
to carry it over, under these conditions (dated note in ANALYSIS_PLAN):

1. everything in the block's provenance except the code hash matches (weights and their SHA-256,
   SIDA's commit, CLIP, the fidelity tar's SHA-256), and so do the subset list hash, the SHA-256 of
   SID-Set's ``test.zip`` and the versions of the pinned packages in SIDA's environment;
2. the code change does not touch the fidelity path (shown in the PR's diff);
3. a CPU re-check: the fidelity metrics are recomputed under the new code from the stored files
   (the authors' ``test()`` JSON and the per-image records) and must equal the recorded values
   exactly, or the notebook stops.

The recomputation uses the same formulas as notebook 35's ``fidelity_block``; that block's code
is not changed.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from eviground.baselines import sida, wholeimage
from eviground.eval import rescore
from eviground.eval.tiled import hist_auc

LABEL = (
    "fidelity block carried over from commit {commit} (code hash differs only by the fallback "
    "fix; metrics recomputed under the fixed code and identical)"
)
TO_IDX = {c: i for i, c in enumerate(sida.CLASSES)}
FROM_OURS = {v: k for k, v in sida.TO_OURS.items()}


class CarryOverError(RuntimeError):
    """The re-check differs from the recorded values: STOP (nothing is carried over)."""


def plain(x: Any) -> Any:
    """``x`` as it reads back from JSON, so recorded and recomputed values compare exactly."""
    return json.loads(json.dumps(x, default=float))


def _dict_differences(a: dict, b: dict, path: str) -> list[str]:
    out: list[str] = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append(f"{path}/{k}: only in {'recorded' if k in a else 'recomputed'}")
        else:
            out += differences(a[k], b[k], f"{path}/{k}")
    return out


def _list_differences(a: list, b: list, path: str) -> list[str]:
    if len(a) != len(b):
        return [f"{path}: length {len(a)} != {len(b)}"]
    out: list[str] = []
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        out += differences(x, y, f"{path}[{i}]")
    return out


def differences(a: Any, b: Any, path: str = "") -> list[str]:
    """Paths where two JSON-like values differ (empty: identical)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return _dict_differences(a, b, path)
    if isinstance(a, list) and isinstance(b, list):
        return _list_differences(a, b, path)
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def read_records(path: Path | str) -> list[dict[str, Any]]:
    """The per-image records of an ``ImageLog`` file, whatever its header (read only)."""
    p = Path(path)
    header = json.loads(p.read_text().splitlines()[0])["header"]
    return wholeimage.ImageLog(p, header).records


def pinned_versions(freeze: Iterable[str]) -> dict[str, str]:
    """The versions, from a ``pip freeze`` list, of the packages pinned for SIDA's environment."""
    from eviground.baselines import sida_run

    names = {p.split("==")[0].lower().replace("_", "-") for p in sida.ENV_PACKAGES}
    names |= {p.lower() for p in sida_run.EXTRA_PACKAGES}
    out = {}
    for line in freeze:
        if "==" in line:
            n, v = line.split("==", 1)
            if n.lower().replace("_", "-") in names:
                out[n.lower().replace("_", "-")] = v
    return out


def recompute(authors: Mapping[str, Any], recs: list[Mapping[str, Any]]) -> dict[str, Any]:
    """The fidelity block's metrics from its stored inputs, by the formulas of notebook 35's
    ``fidelity_block``: the setup check from the authors' ``test()`` output, and the fixed-answer
    metrics from the per-image records."""
    pc = authors.get("per_class") or {}
    class_mean = (
        float(np.mean([v["accuracy"] for v in pc.values()]) * 100) if pc else authors["accuracy"]
    )
    setup = sida.setup_check({"ciou": authors["ciou"], "class_mean_accuracy": class_mean})
    rows = [
        {
            "true": TO_IDX[r["label"]],
            "pred": TO_IDX[FROM_OURS[r["label_pred"]]],
            "intersection": r["mask"]["tp"] if r.get("mask") else 0,
            "union": (r["mask"]["tp"] + r["mask"]["fp"] + r["mask"]["fn"]) if r.get("mask") else 0,
        }
        for r in recs
    ]
    tamp = [r["mask"] for r in recs if r.get("mask")]
    pooled = rescore.ratios(rescore.pooled_counts(tamp))
    pos = np.sum([np.asarray(m["hist_pos"]) for m in tamp], axis=0)
    neg = np.sum([np.asarray(m["hist_neg"]) for m in tamp], axis=0)
    return {
        "authors_code": dict(authors),
        "authors_class_mean_accuracy": class_mean,
        "setup_check": setup,
        "fixed_answer": {
            "images": len(recs),
            "authors_formulas_from_our_counts": sida.authors_metrics(rows),
            "pooled": pooled,
            "pixel_auc": hist_auc(pos, neg),
            "tampered_images": len(tamp),
        },
    }


def recheck(
    saved: Mapping[str, Any], authors: Mapping[str, Any], recs: list[Mapping[str, Any]]
) -> dict[str, Any]:
    """Recompute and compare with the saved block; raises :class:`CarryOverError` on any
    difference. Returns the compared values."""
    new = plain(recompute(authors, recs))
    old = plain({k: saved.get(k) for k in new})
    diff = differences(old, new)
    if diff:
        raise CarryOverError(
            "fidelity re-check differs from the recorded block: " + "; ".join(diff[:10])
        )
    return {
        "compared": sorted(new),
        "ciou_authors": new["authors_code"]["ciou"],
        "class_mean_accuracy": new["authors_class_mean_accuracy"],
        "setup_pass": new["setup_check"]["pass"],
        "identical": True,
    }


def checks(
    saved: Mapping[str, Any],
    current_prov: Mapping[str, Any],
    manifest: Mapping[str, Any],
    env_then: Mapping[str, Any],
    env_now: Mapping[str, Any],
) -> dict[str, Any]:
    """Condition 1: which items match. ``ok`` is True only if all do and the provenance differs in
    the code hash alone."""
    old = saved.get("_provenance") or {}
    differ = sorted(k for k in set(old) | set(current_prov) if old.get(k) != current_prov.get(k))
    items = {
        "provenance differs only in the code hash": differ == ["code"],
        "subset list sha256": saved.get("subset_list_sha256") == manifest.get("list_sha256"),
        "test.zip sha256": (manifest.get("zip") or {}).get("sha256")
        == sida.SIDSET_TEST_ZIP["sha256"],
        "environment python": env_then.get("python") == env_now.get("python"),
        "environment pinned packages": pinned_versions(env_then.get("freeze") or [])
        == pinned_versions(env_now.get("freeze") or []),
    }
    return {"ok": all(items.values()), "items": items, "provenance_differs_in": differ}
