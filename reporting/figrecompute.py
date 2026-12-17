"""Notebook 29: the two recomputes the image figures need (P2 masks and CP5 randomization maps
were never saved). Both go through the main run's code; only the maps are kept for drawing.

Rules (Dhanush, 17 Dec 2026):
- The six P2 images and the two randomization images are fixed by ``reporting.figselect``
  BEFORE any recompute; a mismatch never swaps an image.
- P2: TP / FP / FN per image must equal ``rescore_counts_s42_p2.csv`` exactly, else STOP (no
  tolerance). First try: CPU with the original autocast dtype (bf16). On a mismatch, only the
  differing images are rerun on an L4 in bf16 (same code path, hardware label checked, cap 0.3 CU).
  The hardware of every shown mask is recorded.
- Randomization: the CP5 cascade (``faithfulness.RANDOMIZATION``, same order and seed as notebook
  14); the caption says "recomputed for illustration on <hardware>; descriptive; CP5's record
  unchanged".
"""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np

COUNT_KEYS = ("tp", "fp", "fn")
THRESHOLD = 0.5  # tiled.mask_record's default, the main run's


def cpu_bf16() -> contextlib.AbstractContextManager:
    """CPU autocast in bf16 (the main run's dtype; ``runner.autocast`` is a no-op on the CPU)."""
    import torch

    return torch.autocast("cpu", dtype=torch.bfloat16)


def hardware_label(device: Any, dtype: str) -> str:
    import torch

    if getattr(device, "type", str(device)) == "cuda":
        return f"{torch.cuda.get_device_name(0)} {dtype}"
    return f"CPU {dtype}"


def check_l4(device: Any, dtype: str) -> str:
    """The L4 fallback's hardware check: STOP unless an L4 GPU runs bf16."""
    label = hardware_label(device, dtype)
    if "L4" not in label or dtype != "bf16":
        raise AssertionError(f"STOP: the fallback needs an L4 in bf16, got {label!r}")
    return label


def p2_pass(
    predict: Callable,
    items: Iterable[Any],
    device: Any,
    amp: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """``runner.diagnosis_pass``'s edited-image path (no ceilings, no sweep, as notebooks 17 / 17e)
    that also keeps, per image, the image, its mask and the thresholded prediction of head
    ``model``. Returns (records for ``rescore.p2_rows``, {uid: arrays})."""
    from eviground.eval import runner
    from eviground.eval.tiled import TiledEvaluator

    recs: list[dict[str, Any]] = []
    arrays: dict[str, dict[str, np.ndarray]] = {}

    def on_image(item: Any, res: Mapping[str, Mapping[str, Any]]) -> None:
        if item.mask is not None and item.mask.any():
            recs.append(runner._edited_record(item, res, ceilings=False, sweep=False))
            arrays[item.uid] = {
                "image": np.asarray(item.image),
                "mask": item.mask.astype(bool),
                "pred": res["model"]["prob_map"] >= THRESHOLD,
            }

    with amp():
        ev = TiledEvaluator(predict, on_image, device=device, want_maps=True)
        for item in items:
            if item.mask is not None:
                ev.add(item)
        ev.close()
    return recs, arrays


def count_mismatches(
    rows: Sequence[Mapping[str, Any]], saved: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, tuple[int, int]]]:
    """``{uid: {count: (recomputed, saved)}}`` for every TP / FP / FN that differs (exact)."""
    out: dict[str, dict[str, tuple[int, int]]] = {}
    for r in rows:
        ref = saved[r["uid"]]
        bad = {k: (int(r[k]), int(ref[k])) for k in COUNT_KEYS if int(r[k]) != int(ref[k])}
        if bad:
            out[r["uid"]] = bad
    return out


def randomization_maps(
    model: Any,
    tiles_x: Any,
    *,
    seed: int,
    amp: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext,
    batch: int = 32,
    guard: Callable[[], None] = lambda: None,
) -> dict[str, list[np.ndarray]]:
    """``cp5.randomization``'s cascade (same steps, order and generator seed) keeping the maps:
    ``{map name: [trained, after step 1, ...]}``, each an array (tiles, H, W). ``guard`` is called
    before each forward pass (the L4 CU cap, :func:`cu_guard`)."""
    import torch

    from eviground.explain import cp5, faithfulness

    def maps(m: Any) -> dict[str, np.ndarray]:
        got = cp5._batch_maps(m, tiles_x, amp, batch)
        return {n: np.stack([np.asarray(t.float().cpu()) for t in got[n]]) for n in cp5.MAPS}

    guard()
    out = {n: [v] for n, v in maps(model).items()}
    work = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    for _step, names in faithfulness.RANDOMIZATION:
        for n in names:
            faithfulness._randomize(getattr(work, n), only_lora=(n == "semantic"), gen=gen)
        guard()
        for n, v in maps(work).items():
            out[n].append(v)
    return out


def cu_guard(
    deadline: float | None, cap_cu: float, clock: Callable[[], float]
) -> Callable[[], None]:
    """A check to call before each unit of work: STOP once ``clock()`` passes ``deadline`` (the
    L4 rerun's CU cap turned into seconds). ``deadline`` None (the CPU pass) never stops."""

    def guard() -> None:
        if deadline is not None and clock() > deadline:
            raise AssertionError(f"STOP: the L4 rerun reached its {cap_cu} CU cap")

    return guard


def guarded(items: Iterable[Any], guard: Callable[[], None]) -> Iterator[Any]:
    """``items``, calling ``guard`` before each one is handed out."""
    for item in items:
        guard()
        yield item


def step_names() -> tuple[str, ...]:
    """Column titles of the randomization grid: the trained map, then each cumulative step."""
    from eviground.explain import faithfulness

    return ("trained",) + tuple(step for step, _ in faithfulness.RANDOMIZATION)
