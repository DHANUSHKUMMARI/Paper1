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

import json
import os
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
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


def _record(item: Item, r: Mapping[str, Any], head: str, masks: bool) -> dict[str, Any]:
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
    return rec


def score(
    predict: ImagePredictor, items: Iterable[Item], head: str, *, masks: bool = True
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One record per image, as ``phasec.score`` writes them."""
    records: list[dict[str, Any]] = []

    def on_image(item: Item, res: Mapping[str, Mapping[str, Any]]) -> None:
        records.append(_record(item, res["model"], head, masks))

    return records, _run(predict, items, on_image)


# ---- per-image log: scoring that survives a crash or a stop (T1-c rerun, Dhanush, 9 Dec 2026) ----

HISTS = ("hist_pos", "hist_neg")


def _plain(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def _entry(line: str) -> dict[str, Any] | None:
    """One log line, or None for a blank line or one cut by a crash (that image is scored again)."""
    if not line.strip():
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def _drop_cut_tail(path: Path) -> None:
    """Cut the file back to just after its last newline. Every entry is written with its newline
    in one write, so bytes after the last newline are a line cut by a crash; left in place, the
    next appended entry would be glued onto them and lost on the next load (Codex, #115). That
    image is scored again."""
    data = path.read_bytes()
    keep = data.rfind(b"\n") + 1  # 0 when even the header line was cut
    if keep == len(data):
        return
    with open(path, "r+b") as fh:
        fh.truncate(keep)
        fh.flush()
        os.fsync(fh.fileno())


def _restore_hists(rec: dict[str, Any]) -> dict[str, Any]:
    # P3 / P3b records keep their counts under "mask"; P2 diagnosis records under "heads" (24b P2
    # rerun, Codex on #125)
    heads = [h for h in (rec.get("heads") or {}).values() if isinstance(h, dict)]
    for c in [rec.get("mask"), *heads]:
        if c:
            for k in HISTS:
                if k in c:
                    c[k] = np.asarray(c[k], dtype=np.int64)
    return rec


class ImageLog:
    """One JSON line per finished image (and per image skipped on out-of-memory), appended and
    flushed to disk as each image ends, so a crash or a stop keeps every finished image. The first
    line is ``{"header": ...}`` (the block's provenance and the pixel limit); an existing log with
    another header is refused, so a resumed block never mixes inputs."""

    def __init__(self, path: Path | str, header: Mapping[str, Any]) -> None:
        self.path = Path(path)
        self.header = json.loads(json.dumps(dict(header), default=_plain))
        self.records: list[dict[str, Any]] = []
        self.oom: list[dict[str, Any]] = []
        if self.path.is_file():
            _drop_cut_tail(self.path)
        if self.path.is_file() and self.path.stat().st_size:
            self._load(self.path.read_text().splitlines())
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._append({"header": self.header})

    def _load(self, lines: list[str]) -> None:
        if json.loads(lines[0]).get("header") != self.header:
            raise ValueError(
                f"{self.path.name}: written for other inputs; move it away to start over"
            )
        for line in lines[1:]:
            entry = _entry(line)
            if entry is None:
                continue
            if "oom" in entry:
                self.oom.append(entry["oom"])
            else:
                self.records.append(_restore_hists(entry["record"]))

    @property
    def done(self) -> set[str]:
        return {r["uid"] for r in self.records} | {o["uid"] for o in self.oom}

    def _append(self, entry: Mapping[str, Any]) -> None:
        with open(self.path, "a") as fh:
            fh.write(json.dumps(entry, default=_plain) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def add(self, rec: dict[str, Any]) -> None:
        self._append({"record": rec})
        self.records.append(rec)

    def add_oom(self, entry: dict[str, Any]) -> None:
        self._append({"oom": entry})
        self.oom.append(entry)


def score_logged(
    predict: ImagePredictor,
    items: Iterable[Item],
    head: str,
    log: ImageLog,
    *,
    should_stop: Callable[[], bool],
    oom_errors: tuple[type[BaseException], ...] = (),
    on_oom: Callable[[], None] = lambda: None,
    masks: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """:func:`score` with every finished image written to ``log``; images already in it are not
    scored again. ``should_stop()`` is checked before each image: when it holds, the pass stops
    cleanly with :class:`phasec.StopAtCap` (the finished images stay in the log). An image whose
    forward pass raises one of ``oom_errors`` is logged as skipped (out of memory) with its size,
    ``on_oom()`` frees the GPU memory, and the pass goes on."""
    from eviground.eval.phasec import StopAtCap

    n, t = 0, time.time()
    for item in items:
        if item.uid in log.done:
            continue
        if should_stop():
            raise StopAtCap(
                f"{head}: stopped before the cap after {n} images this session; "
                f"{len(log.records)} scored in all, kept in {log.path.name}"
            )
        h, w = item.image.shape[:2]
        try:
            res = dict(predict(item.image))
        except oom_errors:
            on_oom()
            log.add_oom({"uid": item.uid, "h": int(h), "w": int(w), "pixels": int(h * w)})
            continue
        pm = res.get("prob_map")
        if pm is not None and pm.shape != (h, w):
            raise ValueError(f"{item.uid}: map {pm.shape} for image {(h, w)}")
        log.add(_record(item, res, head, masks))
        n += 1
    stats = {
        "images": len(log.records),
        "images_this_session": n,
        "tiles": None,
        "protocol": PROTOCOL,
        "seconds": round(time.time() - t, 1),
    }
    return list(log.records), stats


def _is_edited(item: Item) -> bool:
    return item.mask is not None and bool(item.mask.any())


def _diagnosis_record(item: Item, res: Mapping[str, Any]) -> dict[str, Any]:
    """One P2 record, as :func:`diagnosis_pass` makes it, tagged with its kind for the log."""
    h, w = item.image.shape[:2]
    pm = res.get("prob_map")
    if pm is not None and pm.shape != (h, w):
        raise ValueError(f"{item.uid}: map {pm.shape} for image {(h, w)}")
    heads = {"model": {**res, "tiles": None}}
    if _is_edited(item):
        return {"kind": "edited", **runner._edited_record(item, heads, ceilings=False, sweep=False)}
    return {"kind": "real", **runner._real_record(item, heads)}


def _split_kinds(records: Iterable[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"edited": [], "real": []}
    for r in records:
        out[r["kind"]].append({k: v for k, v in r.items() if k != "kind"})
    return out


def diagnosis_logged(
    predict: ImagePredictor,
    items: Iterable[Item],
    log: ImageLog,
    *,
    should_stop: Callable[[], bool],
    oom_errors: tuple[type[BaseException], ...] = (),
    on_oom: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """:func:`diagnosis_pass` with every finished image written to ``log`` (the P2 rerun of
    notebook 24b, Codex on #125, Dhanush 15 Dec 2026): the same images, the same record helpers;
    images already in the log are not scored again. ``should_stop()`` is checked before each image
    and stops the pass cleanly with :class:`phasec.StopAtCap` (the finished images stay in the log),
    as :func:`score_logged` does for P3 and P3b. Out-of-memory images are logged as skipped."""
    from eviground.eval.phasec import StopAtCap

    n, t = 0, time.time()
    for item in items:
        if not (_is_edited(item) or item.meta.get("label") == "real") or item.uid in log.done:
            continue
        if should_stop():
            raise StopAtCap(
                f"P2: stopped before the cap after {n} images this session; "
                f"{len(log.records)} scored in all, kept in {log.path.name}"
            )
        try:
            res = dict(predict(item.image))
        except oom_errors:
            on_oom()
            h, w = item.image.shape[:2]
            log.add_oom({"uid": item.uid, "h": int(h), "w": int(w), "pixels": int(h * w)})
            continue
        log.add(_diagnosis_record(item, res))
        n += 1
    out: dict[str, Any] = dict(_split_kinds(log.records))
    out["stats"] = {
        "images": len(log.records),
        "images_this_session": n,
        "tiles": None,
        "protocol": PROTOCOL,
        "seconds": round(time.time() - t, 1),
    }
    return out
