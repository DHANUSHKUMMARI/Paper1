"""Notebook 29: the two recomputes the image figures need (P2 masks and CP5 randomization maps
were never saved). Both go through the main run's code; only the maps are kept for drawing.

Rules (Dhanush, 17 Dec 2026):
- The six P2 images and the two randomization images are fixed by ``reporting.figselect``
  BEFORE any recompute; a mismatch never swaps an image.
- P2: TP / FP / FN per image must equal ``rescore_counts_s42_p2.csv`` exactly, else STOP (no
  tolerance). First try: CPU with the original autocast dtype (bf16). On a mismatch, only the
  differing images are rerun on an L4 in bf16 (same code path, hardware label checked).
  The hardware of every shown mask is recorded.
- Light L4 path (Dhanush, 18 Dec 2026): the L4 session skips only the table rebuild; the inputs it
  needs are checked against the tag and against the CPU gate's manifest (whose SHA-256 is
  recorded), the images come from that manifest, the cap is 0.5 CU from cell 2 (checked before each
  image and each randomization step), and the masks and maps are saved with their SHA-256 in an L4
  record that the CPU session verifies on read-back. An L4 count that still differs STOPs (no
  tolerance); the pre-declared fallback then drops the prediction columns of the examples figure.
- Randomization: the CP5 cascade (``faithfulness.RANDOMIZATION``, same order and seed as notebook
  14); the caption says "recomputed for illustration on <hardware>; descriptive; CP5's record
  unchanged".
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from reporting.figinputs import TAG, TAG_COMMIT, Stop, sha256_file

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


# --- light L4 path -----------------------------------------------------------------------------

L4_INPUTS = ("unified_s42_checkpoint", "p2_tar", "p6_tar", "rescore_p2_s42")


def stop_on_mismatch(mismatch: Mapping[str, Any], hw: str, then: str) -> None:
    """STOP (no tolerance) when any recomputed count differs from the saved one."""
    if mismatch:
        raise AssertionError(
            f"STOP: {len(mismatch)} image(s) differ from rescore_counts_s42_p2.csv on {hw}; {then}"
        )


def p2_each(
    predict: Callable,
    items: Iterable[Any],
    device: Any,
    amp: Callable[[], contextlib.AbstractContextManager],
    guard: Callable[[], None],
) -> Iterator[tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]]:
    """:func:`p2_pass` one image at a time, ``guard`` before each, so a cap STOP keeps the images
    already scored."""
    for item in items:
        guard()
        yield p2_pass(predict, [item], device, amp)


def light_gate(
    cpu_manifest: Path, fresh: Mapping[str, Mapping[str, Any]], names: Sequence[str] = L4_INPUTS
) -> dict[str, Any]:
    """The L4 rerun's gate without the table rebuild: each input in ``names`` (freshly checked
    against the tag, ``fresh`` = ``Manifest.inputs``) must carry the same SHA-256 in the CPU gate's
    manifest; that manifest's own SHA-256 is returned for the L4 record. The images come from it."""
    raw = Path(cpu_manifest).read_bytes()
    m = json.loads(raw)
    if (m.get("tag"), m.get("tag_commit")) != (TAG, TAG_COMMIT):
        raise Stop(f"STOP: {cpu_manifest} is not from tag {TAG}")
    for n in names:
        want = m.get("inputs", {}).get(n, {}).get("sha256")
        got = fresh.get(n, {}).get("sha256")
        if not want or want != got:
            raise Stop(
                f"STOP: {n}: SHA-256 {str(got)[:12]} != {str(want)[:12]} in the CPU gate's manifest"
            )
    chosen = m.get("chosen", {})
    if not chosen.get("p2") or not chosen.get("randomization"):
        raise Stop(
            "STOP: the CPU gate's manifest has no P2 / randomization images (run cells 1-4 on CPU)"
        )
    return {
        "figures_manifest": file_record(Path(cpu_manifest)),
        "inputs": {n: fresh[n]["sha256"] for n in names},
        "chosen": chosen,
    }


IMAGE_ONLY = "- (image and mask from the P2 tar; not scored)"


def example_records(
    chosen: Sequence[Mapping[str, Any]], arrays: Mapping[str, Mapping[str, np.ndarray]]
) -> list[dict[str, Any]]:
    """Per shown row: the image's SHA-256 (of its pixel bytes) and shape, and the ground-truth
    mask's edited share. STOPs unless the mask has the image's height and width, its share equals
    the counts CSV's ``gt_pixels / pixels`` (the row's ``edited_share``) to the pixel, and lies in
    the selection rule's range: the drawn pixels are the DiffSeg30k test image the counts are of."""
    from reporting import figselect

    lo, hi = figselect.SHARE_RANGE
    out = []
    for c in chosen:
        img = np.ascontiguousarray(arrays[c["uid"]]["image"])
        m = np.asarray(arrays[c["uid"]]["mask"], dtype=bool)
        share = float(m.mean())
        if img.shape[:2] != m.shape:
            raise Stop(f"STOP: {c['uid']}: image {img.shape[:2]} and mask {m.shape} differ")
        if abs(share - c["edited_share"]) > 0.5 / m.size or not lo <= share <= hi:
            raise Stop(
                f"STOP: {c['uid']}: mask share {share:.6f} is not the counts' "
                f"{c['edited_share']:.6f} or is outside {lo:g}-{hi:g}"
            )
        out.append({
            "uid": c["uid"], "image_sha256": hashlib.sha256(img.tobytes()).hexdigest(),
            "image_shape": list(img.shape), "edited_share": share,
        })  # fmt: skip
    return out


def save_arrays(path: Path, arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """``np.savez_compressed`` and the file's SHA-256 (for the L4 record)."""
    np.savez_compressed(path, **arrays)
    return {"path": str(path), "sha256": sha256_file(Path(path)), "keys": len(arrays)}


def p2_arrays(
    arrays: Mapping[str, Mapping[str, np.ndarray]], equal: Iterable[str]
) -> dict[str, np.ndarray]:
    """npz keys ``uid::image`` / ``uid::mask`` for every scored image; ``uid::pred`` only where
    the counts are equal (a differing prediction is never drawn)."""
    keep = set(equal)
    out: dict[str, np.ndarray] = {}
    for u, a in arrays.items():
        for k in ("image", "mask") + (("pred",) if u in keep else ()):
            out[f"{u}::{k}"] = a[k]
    return out


def maps_arrays(maps: Mapping[str, Sequence[np.ndarray]]) -> dict[str, np.ndarray]:
    return {f"{n}::{i}": v for n, vs in maps.items() for i, v in enumerate(vs)}


def maps_from(z: Mapping[str, np.ndarray]) -> dict[str, list[np.ndarray]]:
    out: dict[str, dict[int, np.ndarray]] = {}
    for k in z:
        n, i = k.rsplit("::", 1)
        out.setdefault(n, {})[int(i)] = z[k]
    return {n: [d[i] for i in sorted(d)] for n, d in out.items()}


def file_record(path: Path) -> dict[str, str] | None:
    return {"path": str(path), "sha256": sha256_file(Path(path))} if Path(path).is_file() else None


def _check_file(rec: Mapping[str, Any] | None, path: Path, label: str) -> Path | None:
    """``path`` (the notebook's own location, never a path read from the record) must have the
    SHA-256 the L4 record lists for it; None when the record lists no such file."""
    if rec is None:
        return None
    p = Path(path)
    if not p.is_file() or sha256_file(p) != rec["sha256"]:
        raise Stop(f"STOP: {label} ({p.name}) is missing or its SHA-256 differs from the L4 record")
    return p


def _npz(path: Path | None) -> dict[str, np.ndarray]:
    if path is None:
        return {}
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _check_record(
    rec: Mapping[str, Any],
    current: Mapping[str, Mapping[str, Any]],
    chosen: Mapping[str, Any],
    names: Sequence[str],
    load: Callable[[list[str]], Mapping[str, Mapping[str, np.ndarray]]] | None = None,
) -> None:
    """A finished L4 run, on the same inputs (SHA-256) and images as now (with ``load``: the same
    randomization images; P2 images may differ)."""
    if rec.get("stopped") or rec.get("not_scored") or not rec["files"].get("randomization_maps"):
        raise Stop(
            f"STOP: the L4 rerun did not finish ({rec.get('stopped') or rec.get('not_scored')}): "
            "run it again before drawing"
        )
    bad = [n for n in names if rec["inputs"].get(n) != current.get(n, {}).get("sha256")]
    if bad:
        raise Stop(f"STOP: {', '.join(bad)} differs from the input the L4 rerun used")
    keys = ("p2", "randomization") if load is None else ("randomization",)
    now = json.loads(json.dumps({k: chosen[k] for k in keys}, default=str))
    if {k: rec["chosen"][k] for k in keys} != now:  # both as JSON (tuples are lists in the record)
        raise Stop("STOP: the images differ from those the L4 rerun used")


def read_back(
    l4_file: Path,
    current: Mapping[str, Mapping[str, Any]],
    chosen: Mapping[str, Any],
    files: Mapping[str, Path],
    names: Sequence[str] = L4_INPUTS,
    load: Callable[[list[str]], Mapping[str, Mapping[str, np.ndarray]]] | None = None,
) -> dict[str, Any]:
    """The CPU session's read-back of the L4 record: same inputs (SHA-256) and images as now, the
    run not stopped by its cap and every image scored, and each file at the notebook's own path
    (``files``: ``cpu_masks``, ``p2_masks``, ``randomization_maps``) with the SHA-256 the record
    lists. Returns the arrays per image (``pred`` only where the counts were equal on some
    hardware), the maps, the hardware per output and ``no_pred`` (the pre-declared fallback).

    ``load`` (22 Dec 2026, edited-share rule): a P2 image the L4 run did not score is read by
    ``load(uids)`` (image and ground truth from the hash-checked P2 tar, no model), so it has no
    prediction and ``no_pred`` holds; its hardware is ``IMAGE_ONLY``."""
    rec = json.loads(Path(l4_file).read_text())
    _check_record(rec, current, chosen, names, load)
    cpu = _npz(_check_file(rec.get("cpu_masks"), files["cpu_masks"], "the CPU pass's masks"))
    l4 = _npz(_check_file(rec["files"]["p2_masks"], files["p2_masks"], "the L4 masks"))
    mp = _check_file(rec["files"]["randomization_maps"], files["randomization_maps"], "the maps")
    arrays, hardware, todo = {}, {}, []
    scored = {c["uid"] for c in rec["chosen"]["p2"]}
    for c in (chosen if load is not None else rec["chosen"])["p2"]:
        u = c["uid"]
        if load is not None and u not in scored:
            todo.append(u)
            continue
        pool = l4 if u in rec["p2"] else cpu  # an image rerun on the L4: its L4 arrays only
        if f"{u}::image" not in pool:
            raise Stop(f"STOP: {u} was not scored on the CPU or the L4")
        arrays[u] = {k: pool[f"{u}::{k}"] for k in ("image", "mask", "pred") if f"{u}::{k}" in pool}
        hardware[u] = rec["hardware"].get(u, "-")
    if todo:
        got = load(todo)
        for u in todo:
            arrays[u] = {k: np.asarray(got[u][k]) for k in ("image", "mask")}
            hardware[u] = IMAGE_ONLY
    no_pred = bool(rec["mismatch"]) or any("pred" not in a for a in arrays.values())
    return {
        "arrays": arrays,
        "maps": maps_from(_npz(mp)),
        "hardware": hardware,
        "randomization_hw": rec["hardware_label"],
        "mismatch": rec["mismatch"],
        "no_pred": no_pred,
        "record": file_record(Path(l4_file)),
    }


def write_l4_record(
    path: Path,
    gate: Mapping[str, Any],
    rows: Iterable[Mapping[str, Any]],
    arrays: Mapping[str, Mapping[str, np.ndarray]],
    maps: Mapping[str, Sequence[np.ndarray]] | None,
    saved: Mapping[str, Mapping[str, Any]],
    todo: Sequence[str],
    *,
    hw: str,
    cpu_hardware: Mapping[str, str],
    cpu_files: Mapping[str, Path],
    out: Mapping[str, Path],
    extra: Mapping[str, Any],
) -> dict[str, Any]:
    """The L4 session's record (also written when the cap stops it, ``extra['stopped']``): the
    light gate's inputs and images, the counts per image, the hardware per output and the SHA-256
    of every file the CPU session reads back (``out``: ``p2_masks`` and ``randomization_maps``;
    ``cpu_files``: the CPU pass's ``state`` and ``masks``)."""
    by_uid = {r["uid"]: r for r in rows}
    mismatch = count_mismatches(list(by_uid.values()), saved)
    hardware = dict(cpu_hardware)
    hardware.update({u: hw for u in by_uid if u not in mismatch})
    p2 = {
        u: {
            "recomputed": {k: int(r[k]) for k in COUNT_KEYS},
            "saved": {k: int(saved[u][k]) for k in COUNT_KEYS},
            "equal": u not in mismatch,
        }
        for u, r in by_uid.items()
    }
    equal = [u for u in by_uid if u not in mismatch]
    files = {
        "p2_masks": save_arrays(out["p2_masks"], p2_arrays(arrays, equal)),
        "randomization_maps": save_arrays(out["randomization_maps"], maps_arrays(maps))
        if maps
        else None,
    }
    rec = {
        **gate,
        **extra,
        "hardware_label": hw,
        "cpu_state": file_record(cpu_files["state"]),
        "cpu_masks": file_record(cpu_files["masks"]),
        "hardware": hardware,
        "p2": p2,
        "mismatch": sorted(mismatch),
        "not_scored": sorted(set(todo) - set(by_uid)),
        "files": files,
    }
    Path(path).write_text(json.dumps(rec, indent=1, default=str))
    return rec
