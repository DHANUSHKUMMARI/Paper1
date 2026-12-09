"""Adapter fidelity check for the released NPR and AIDE weights (Tranche 1, T1-b).

A **check, not a result**: before a baseline is scored, it runs on a fixed 1,000-image sample of the
frozen P1 subset (raw), and its mean accuracy over the generators it shares with a published
reference is compared with that reference. If they differ by more than :data:`TOLERANCE_POINTS`
the notebook stops before scoring (Dhanush, 8 and 9 Dec 2026).

The references are for the same checkpoint setting only: trained on GenImage SD v1.4, tested on
GenImage. ProGAN-trained results are never used.

- **AIDE:** Yan et al., "A Sanity Check for AI-generated Image Detection", ICLR 2025
  (arXiv 2406.19435v3), Table 4, p. 8, row "AIDE" (accuracy, %). The reference mean is recomputed
  over the generators that overlap with the sample.
- **NPR:** the paper (Tan et al., CVPR 2024, arXiv 2312.10461v2) reports ProGAN-trained results
  only. The reference is the authors' README at commit ``781ced3`` (the GenImage table for the
  released ``sdv4`` checkpoint, "Acc."), recorded as a README, not a paper. Its row ``sdv5`` is
  not explained there and is excluded (Dhanush, 9 Dec 2026): 6 generators, mean 89.35.

On a failed check only clear adapter bugs are fixed (normalisation, channel order, label polarity
against the upstream test code), every attempt is logged in ``docs/TESTING.md``, and nothing is
tuned toward the reference: the sample is test data and is never used to choose anything.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

LABEL = "check, not a result"
TOLERANCE_POINTS = 5.0
SAMPLE_SIZE = 1000
SAMPLE_SEED = 42

# keys: generator names of the P1 rows (``eviground.data.probe.GENIMAGE_GENERATORS``)
REFERENCES: dict[str, dict[str, Any]] = {
    "aide": {
        "kind": "paper",
        "source": (
            "Yan et al., A Sanity Check for AI-generated Image Detection, ICLR 2025, "
            "arXiv 2406.19435v3"
        ),
        "where": "Table 4, p. 8, row AIDE",
        "setting": (
            "trained on GenImage SD v1.4 (real ImageNet + SD v1.4 fakes), tested on GenImage"
        ),
        "metric": "accuracy (%), averaged over real and AI-generated images",
        "accuracy": {
            "midjourney": 79.38,
            "sd14": 99.74,
            "sd15": 99.76,
            "adm": 78.54,
            "glide": 91.82,
            "wukong": 98.65,
            "vqdm": 80.26,
            "biggan": 66.89,
        },
        "excluded": {},
    },
    "npr": {
        "kind": "README (not a paper)",
        "source": "chuangchuangtan/NPR-DeepfakeDetection README.md at commit 781ced3",
        "where": (
            "section GenImage: 'Train with sdv4 as the training set, using a random seed of 70.'"
        ),
        "setting": (
            "trained on GenImage SD v1.4 (sdv4), tested on GenImage; the released checkpoint"
        ),
        "metric": "Acc. (%)",
        "accuracy": {
            "adm": 87.8,
            "biggan": 80.7,
            "glide": 93.2,
            "midjourney": 91.7,
            "vqdm": 88.7,
            "wukong": 94.0,
        },
        "excluded": {
            "sdv5": "label not explained in the README; excluded (Dhanush, 9 Dec 2026)",
            "sd14": "no SD v1.4 row in the README table",
        },
    },
}


def reference_mean(
    baseline: str, generators: Iterable[str], references: Mapping[str, Any] | None = None
) -> float:
    """Mean published accuracy (points) over ``generators``, all of which must be in the table."""
    table = (references or REFERENCES)[baseline]["accuracy"]
    gens = sorted(set(generators))
    if not gens:
        raise ValueError("no generators to compare")
    missing = [g for g in gens if g not in table]
    if missing:
        raise KeyError(f"{baseline}: no reference for {missing}")
    return float(np.mean([table[g] for g in gens]))


def sample(
    rows: Sequence[Mapping[str, Any]], n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED
) -> list:
    """A fixed sample of ``n`` rows, stratified by generator x label (largest-remainder allocation,
    ties by stratum name), drawn with ``seed`` from rows sorted by uid. Returned sorted by uid."""
    strata: dict[tuple[str, str], list] = {}
    for r in sorted(rows, key=lambda r: r["uid"]):
        strata.setdefault((r["generator"], r["label"]), []).append(r)
    total = sum(len(v) for v in strata.values())
    if n > total:
        raise ValueError(f"sample of {n} from {total} rows")
    keys = sorted(strata)
    exact = {k: n * len(strata[k]) / total for k in keys}
    alloc = {k: int(exact[k]) for k in keys}
    order = sorted(keys, key=lambda k: (-(exact[k] - alloc[k]), k))
    for k in order[: n - sum(alloc.values())]:
        alloc[k] += 1
    rng = np.random.default_rng(seed)
    out = []
    for k in keys:
        idx = rng.choice(len(strata[k]), size=alloc[k], replace=False)
        out += [strata[k][i] for i in sorted(idx)]
    return sorted(out, key=lambda r: r["uid"])


def uids_sha256(rows: Iterable[Mapping[str, Any]]) -> str:
    """SHA-256 of the sorted uids, one per line: the index list recorded in the block."""
    return hashlib.sha256("\n".join(sorted(r["uid"] for r in rows)).encode()).hexdigest()


def balanced_accuracy(per_generator: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    """Per generator: the mean of the real and generated accuracies, in points (the papers average
    over real and AI-generated images)."""
    out = {}
    for g, v in per_generator.items():
        if v.get("acc_real") is None or v.get("acc_generated") is None:
            raise ValueError(f"{g}: both labels are needed")
        out[g] = 100.0 * (v["acc_real"] + v["acc_generated"]) / 2.0
    return out


def check(
    baseline: str,
    per_generator: Mapping[str, Mapping[str, Any]],
    *,
    uids: str,
    n: int,
    references: Mapping[str, Any] | None = None,
) -> dict:
    """Compare a baseline's sample accuracy with its reference. ``per_generator`` is
    ``cp4.p1_table(records)[head]["raw"]["per_generator"]``. ``passed`` is False when the two
    means differ by more than :data:`TOLERANCE_POINTS`; None when nothing can be compared.
    ``references`` replaces :data:`REFERENCES` in the notebook dry run only (fake models)."""
    ref = (references or REFERENCES)[baseline]
    ours = balanced_accuracy(per_generator)
    shared = sorted(set(ours) & set(ref["accuracy"]))
    out: dict[str, Any] = {
        "label": LABEL,
        "baseline": baseline,
        "reference": {k: ref[k] for k in ("kind", "source", "where", "setting", "metric")},
        "reference_accuracy": ref["accuracy"],
        "generators_in_sample": sorted(ours),
        "generators_compared": shared,
        "generators_excluded": {
            g: ref["excluded"].get(g, "not in the reference table")
            for g in sorted(set(ours) - set(shared))
        },
        "ours_per_generator_points": ours,
        "tolerance_points": TOLERANCE_POINTS,
        "sample": {"images": n, "seed": SAMPLE_SEED, "uids_sha256": uids},
    }
    if not shared:
        return {**out, "passed": None, "skipped": "no generator of the sample is in the reference"}
    ref_mean = reference_mean(baseline, shared, references)
    our_mean = float(np.mean([ours[g] for g in shared]))
    diff = our_mean - ref_mean
    return {
        **out,
        "reference_mean_points": ref_mean,
        "ours_mean_points": our_mean,
        "difference_points": diff,
        "passed": bool(abs(diff) <= TOLERANCE_POINTS),
    }
