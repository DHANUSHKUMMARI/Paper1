"""Whole-image scoring passes for the upstream baselines (Tranche 1, T1-b and T1-c).

The baselines are run with their authors' own whole-image test preprocessing, not our 256-pixel
tiles (Dhanush, 8 Dec 2026). These passes emit the same records as ``runner.p1_pass``,
``runner.diagnosis_pass`` and ``phasec.score``, so the existing summaries (``cp4.p1_table``,
``runner.p2_summary``, ``phasec.p3_summary`` / ``p3b_summary``) are reused unchanged. ``tiles`` is
None in every record: no tiling happened.

A predictor takes one H x W x 3 uint8 image and returns ``{"probs": {"real", "generated",
"edited"}, "label": ..., "prob_map": H x W float or None}``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np

from eviground.eval import runner
from eviground.eval.tiled import Item, mask_record

ImagePredictor = Callable[[np.ndarray], Mapping[str, Any]]
PROTOCOL = "whole image, authors' test preprocessing (no tiling)"


def detection_result(p_fake: float) -> dict[str, Any]:
    """A real-vs-generated detector (NPR, AIDE): P(generated) and its label at 0.5."""
    p = float(p_fake)
    return {
        "probs": {"real": 1.0 - p, "generated": p, "edited": 0.0},
        "label": "generated" if p >= 0.5 else "real",
        "prob_map": None,
    }


def localization_result(p_edited: float, prob_map: np.ndarray) -> dict[str, Any]:
    """A manipulation detector and localizer (TruFor): image score, its label at 0.5, the map.
    It has no "generated" class."""
    p = float(p_edited)
    return {
        "probs": {"real": 1.0 - p, "generated": 0.0, "edited": p},
        "label": "edited" if p >= 0.5 else "real",
        "prob_map": np.asarray(prob_map, dtype=np.float32),
    }


def _run(
    predict: ImagePredictor,
    items: Iterable[Item],
    on_image: Callable[[Item, dict[str, dict[str, Any]]], None],
    keep: Callable[[Item], bool] = lambda _: True,
) -> dict[str, Any]:
    n, t = 0, time.time()
    for item in items:
        if not keep(item):
            continue
        res = dict(predict(item.image))
        pm = res.get("prob_map")
        if pm is not None and pm.shape != item.image.shape[:2]:
            raise ValueError(f"{item.uid}: map {pm.shape} for image {item.image.shape[:2]}")
        on_image(item, {"model": {**res, "tiles": None}})
        n += 1
    return {"images": n, "tiles": None, "protocol": PROTOCOL, "seconds": round(time.time() - t, 1)}


def p1_pass(
    predict: ImagePredictor, items: Iterable[Item], head: str, version: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """P1 images -> one record per image, as ``runner.p1_pass`` writes them."""
    records: list[dict[str, Any]] = []

    def on_image(item: Item, res: Mapping[str, Mapping[str, Any]]) -> None:
        r = res["model"]
        records.append(
            {
                "uid": item.uid,
                "head": head,
                "version": version,
                "generator": item.meta.get("generator"),
                "label": item.meta.get("label"),
                "p_real": r["probs"]["real"],
                "p_edited": r["probs"]["edited"],
                "label_pred": r["label"],
                "tiles": None,
            }
        )

    return records, _run(predict, items, on_image)


def diagnosis_pass(predict: ImagePredictor, items: Iterable[Item]) -> dict[str, Any]:
    """Edited images -> mask records; real images -> labels and marked shares, with the record
    helpers of ``runner.diagnosis_pass`` (no ceilings, no threshold sweep, as notebook 17's P2)."""
    edited: list[dict[str, Any]] = []
    real: list[dict[str, Any]] = []

    def on_image(item: Item, res: Mapping[str, Mapping[str, Any]]) -> None:
        if item.mask is not None and item.mask.any():
            edited.append(runner._edited_record(item, res, ceilings=False, sweep=False))
        else:
            real.append(runner._real_record(item, res))

    def keep(item: Item) -> bool:
        return (item.mask is not None and item.mask.any()) or item.meta.get("label") == "real"

    return {"edited": edited, "real": real, "stats": _run(predict, items, on_image, keep)}


def score(
    predict: ImagePredictor, items: Iterable[Item], head: str, *, masks: bool = True
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One record per image, as ``phasec.score`` writes them."""
    records: list[dict[str, Any]] = []

    def on_image(item: Item, res: Mapping[str, Mapping[str, Any]]) -> None:
        r = res["model"]
        rec = {
            "uid": item.uid,
            "head": head,
            **item.meta,
            "probs": dict(r["probs"]),
            "label_pred": r["label"],
            "tiles": None,
        }
        if masks and item.mask is not None:
            if r["prob_map"] is None:
                raise ValueError(f"{head}: no map for masked image {item.uid}")
            rec["mask"] = mask_record(r["prob_map"], item.mask, editors=item.editors)
        records.append(rec)

    return records, _run(predict, items, on_image)
