"""Phase C, notebook 17: the full test-set evaluation in one L4 session (Dhanush, 24 Nov 2026).

- :func:`run_block`: blocks run in priority order. Before each block, if the CU used so far (L4
  rate x wall time since the session start) plus the block's estimate exceeds ``CU_CAP``, the
  session stops cleanly: what is done is saved, the block and every later one are logged as
  skipped, and the notebook goes straight to the compute record and the release. A block whose
  result file is already on Drive is reused (a dropped session restarts where it stopped).
- :func:`items_from_rows`: whole images from staged test-set rows (test-set tars, notebook 16):
  DiffSeg30k masks as in training (AI base read as 0), BR-Gen and SID-Set masks at L > 127.
- :func:`score`: every image through one predictor (tiled, full coverage) into one record per head
  and image: probabilities, label, tiles, and the pixel counts when the image has a mask.
- Summaries per protocol: :func:`pixel_summary` (pooled edited-class IoU, F1, AUC, boundary F1),
  :func:`p3_summary` (BR-Gen per method, region, source and edited-share bin),
  :func:`p3b_summary` (3-class accuracy, per-class F1, pixels on tampered images),
  :func:`p4_summary` (Chameleon accuracy, real and fake recall), :func:`p5_summary` (per
  perturbation condition).
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
import traceback
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from eviground.data import diffseg_mask
from eviground.eval import p6data, perturb
from eviground.eval.cp4 import average_precision
from eviground.eval.p6cache import ASPECT_TOLERANCE, aspect_mismatch
from eviground.eval.tiled import Item, TiledEvaluator, mask_record, per_image, pooled
from eviground.models.heads import CLASSES

L4_RATE = 2.2
SHARE_BINS = ((0.0, 0.01), (0.01, 0.05), (0.05, 0.15), (0.15, 0.40), (0.40, 1.01))
BIN_NAMES = ("<1%", "1-5%", "5-15%", "15-40%", ">40%")
BINARY_SOURCES = ("brgen", "sidset", "sidset_val", "claims_edit")  # masks binarized at L > 127
# SID-Set masks whose aspect ratio differs from the image's by > 2% are resized and flagged, and
# left out of the mask metrics (sensitivity: included); pre-registered 24 Nov 2026, p6data.
SIDSET_SOURCES = ("sidset", "sidset_val")


# ---- blocks under a CU cap -------------------------------------------------------------------


CODE_PATHS = ("src", "configs", "notebooks/17_phase_c_evaluation.ipynb")


def code_tree(repo: Path | str, paths: Sequence[str] = CODE_PATHS) -> dict[str, str]:
    """The git object hash at HEAD of each path that decides how a block is computed: the code
    under ``src/``, the configs and notebook 17 itself. A docs-only commit keeps every hash, so
    finished blocks are reused; a change to any of these paths reruns them (block provenance,
    Dhanush and Codex review, 25 Nov 2026)."""
    out = {}
    for p in paths:
        res = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", f"HEAD:{p}"],
            capture_output=True,
            text=True,
            check=True,
        )
        out[p] = res.stdout.strip()
    return out


def cu_used(t0: float, rate: float = L4_RATE, now: float | None = None) -> float:
    return ((time.time() if now is None else now) - t0) / 3600 * rate


def session_cap(cu_cap: float, phase_balance_start: float, balance_start: float) -> float:
    """The cap for this session when Phase C is resumed (Dhanush, 25 Nov): ``cu_cap`` minus what
    earlier Phase C sessions spent, read from the balance (``phase_balance_start`` - this
    session's ``balance_start``; a balance that went up counts as nothing spent). Refuses when
    nothing is left."""
    spent = max(0.0, float(phase_balance_start) - float(balance_start))
    cap = round(float(cu_cap) - spent, 4)
    if cap <= 0:
        raise ValueError(
            f"Phase C cap reached: {spent:.2f} CU already spent since the Phase C start balance "
            f"{phase_balance_start} (cap {cu_cap})"
        )
    return cap


GPU_DTYPES = {"L4": "bf16", "T4": "fp16"}  # bf16 as in training; fp16 on a T4 (no bf16 there)


def gpu_setup(
    choice: str,
    parity: Mapping[str, Any] | None = None,
    deviation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The GPU Phase C runs on (Dhanush, 25 Nov): 'L4' (bf16, the default) or 'T4' (fp16), the
    latter only with a T4 parity result (notebook 17b) whose ``pass`` (the model head) is true.
    ``probes`` says which cached probes may score: both on an L4; on a T4 the unified probe only
    if its own parity criterion passed (``probe_pass``), and never the detection probe, which has
    no L4 per-image reference (its rows run later on an L4).

    ``deviation`` (Dhanush's research lead, 1 Dec 2026): a T4 whose parity check failed, as a
    labelled deviation. It needs the failed parity record and Test B's precision ('fp16' or
    'fp32', notebook 17c); everything then runs on the T4 in that precision, probes included
    (Phase C is never mixed across hardware), and the setup carries the label and the parity
    numbers into every block's provenance."""
    if choice not in GPU_DTYPES:
        raise ValueError(f"GPU must be one of {sorted(GPU_DTYPES)}, not {choice!r}")
    if choice == "L4":
        if deviation:
            raise ValueError("a T4 deviation does not apply on an L4")
        return {"gpu": "L4", "dtype": "bf16", "probes": {"unified": True, "detection": True}}
    if parity and parity.get("pass") is True:
        probes = {"unified": parity.get("probe_pass") is True, "detection": False}
        return {"gpu": "T4", "dtype": GPU_DTYPES["T4"], "probes": probes}
    if not deviation:
        raise ValueError(
            "Phase C on a T4 needs a passed T4 parity check (notebook 17b) first, "
            "or the labelled T4 deviation (T4_DEVIATION, decided 1 Dec 2026)"
        )
    if not parity or parity.get("pass") is not False:
        raise ValueError("the T4 deviation needs the 17b parity record with pass False")
    precision = deviation.get("precision")
    if precision not in ("fp16", "fp32"):
        raise ValueError(f"T4 deviation: precision must be fp16 or fp32, not {precision!r}")
    v = parity.get("verdict", {})
    failed = {
        "real_verdict_agreement": v.get("real_verdict_agreement", {}).get("agreement"),
        "edited_median_abs_iou_diff": v.get("edited_per_image_iou", {}).get("median_abs_diff"),
        "p2_pooled_iou": {k: v.get("p2_pooled_iou", {}).get(k) for k in ("t4", "l4")},
        "probe_verdict_agreement": v.get("real_probe_verdict_agreement", {}).get("agreement"),
    }
    if any(x is None for x in (*failed.values(), *failed["p2_pooled_iou"].values())):
        raise ValueError(f"the 17b parity record lacks numbers the label must carry: {failed}")
    return {
        "gpu": "T4", "dtype": precision, "probes": {"unified": True, "detection": True},
        "deviation": {"label": f"T4 {precision}, parity failed", "parity_pass": parity.get("pass"),
                      "parity_failed_numbers": failed, **dict(deviation)},
    }  # fmt: skip


DETECTION_REF_SEED = 42


def detection_seed_outputs(seed: int) -> dict[str, str]:
    """The names notebook 23 (Tranche 1, 8 Dec 2026) writes for one extra detection seed: run
    folder, training-health record, block names and the P1 CSV. Every name carries this seed
    only, so seed 42's files are never written or shadowed (Dhanush, 8 Dec: "seed42" must not
    appear in seed 123 or 2026 file names). Seed 42 itself is refused: it is the reference."""
    seed = int(seed)
    if seed == DETECTION_REF_SEED:
        raise ValueError("seed 42 is the reference detection run: notebook 23 never writes it")
    return {
        "run": f"eviground_detection_seed{seed}",
        "health": f"training_health_detection_seed{seed}.json",
        "train_block": f"t1a_train_s{seed}",
        "p1_block": f"t1a_det_p1_s{seed}",
        "csv": f"p1_detection_seed{seed}.csv",
    }


TRAIN_CODE_PATHS = ("src/eviground/train", "src/eviground/data", "src/eviground/models", "configs")
TRAIN_INPUTS_FILE = "train_inputs.json"


class TrainingInputsChanged(RuntimeError):
    """An existing run (finished or partial) was made from other inputs than the current ones."""


def training_inputs_check(run_dir: Path, current: Mapping[str, Any]) -> str:
    """Compare a run folder's recorded training inputs with ``current`` before it is reused or
    resumed (Dhanush, 8 Dec 2026, after Graphify's P2 on #107). ``current`` names the config, the
    shard hashes, the training-path code hash (:data:`TRAIN_CODE_PATHS`) and the seed.

    Returns ``'new'`` when the folder holds neither ``summary.json`` nor ``last.pt`` (``current``
    is then written to :data:`TRAIN_INPUTS_FILE`), ``'reuse'`` for a finished run and
    ``'resume'`` for a partial one whose recorded inputs equal ``current``. Raises
    :class:`TrainingInputsChanged`, naming the changed keys, when they differ or when an existing
    run has no record: nothing is retrained or resumed silently (that is a CU decision)."""
    run_dir = Path(run_dir)
    now = json.loads(json.dumps(dict(current), default=_json_default))
    path = run_dir / TRAIN_INPUTS_FILE
    finished, partial = (run_dir / "summary.json").is_file(), (run_dir / "last.pt").is_file()
    if not (finished or partial):
        run_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(now, indent=1, sort_keys=True))
        return "new"
    state = "reuse" if finished else "resume"
    if not path.is_file():
        raise TrainingInputsChanged(f"{run_dir.name}: cannot {state}: no {TRAIN_INPUTS_FILE}")
    saved = json.loads(path.read_text())
    changed = sorted(k for k in set(saved) | set(now) if saved.get(k) != now.get(k))
    if changed:
        raise TrainingInputsChanged(
            f"{run_dir.name}: cannot {state}: its training inputs differ in {changed}; "
            "stop and ask Dhanush"
        )
    return state


def scale_estimates(
    est: Mapping[str, float], time_ratio: float, rate_from: float, rate_to: float
) -> dict[str, float]:
    """CU estimates made at ``rate_from`` moved to another GPU: wall time x ``time_ratio`` (its
    seconds per tile over the measured ones), charged at ``rate_to``."""
    k = float(time_ratio) * float(rate_to) / float(rate_from)
    return {name: round(v * k, 3) for name, v in est.items()}


NOT_MEASURED_RESUMED = "not measured (resumed run)"


def _stats_dicts(result: Any) -> list[Mapping[str, Any]]:
    """Every stats dict (``images`` and ``seconds``) in a block's result, at any depth."""
    if isinstance(result, Mapping):
        if isinstance(result.get("images"), int) and isinstance(result.get("seconds"), int | float):
            return [result]
        return [s for v in result.values() for s in _stats_dicts(v)]
    return []


def throughput(result: Any) -> dict[str, Any]:
    """A block's images per second, counting only the images finished in this session over this
    session's wall time (Dhanush, 14 Dec 2026). A per-image-log stats dict
    (:func:`wholeimage.score_logged`) holds ``images`` = every image in the log, earlier sessions
    included, and ``images_this_session`` = the images it appended to the log in this session; its
    ``seconds`` cover this session only, so only the latter is divided by them. A stats dict with
    no ``images_this_session`` comes from a scorer that cannot resume: all its images are this
    session's.

    ``resumed`` is true when a log already held images from an earlier session. A resumed block
    whose session work cannot be told apart (``images_this_session`` not an int from 0 to
    ``images``, or no image finished this session) gets ``images_per_s`` =
    :data:`NOT_MEASURED_RESUMED`; it is never estimated. Works on a saved block file too, so the
    report recomputes speeds that older code saved from the whole log."""
    images, seconds, resumed, separable = 0, 0.0, False, True
    for s in _stats_dicts(result):
        total = s["images"]
        this = s.get("images_this_session", total)
        if not isinstance(this, int) or isinstance(this, bool) or not 0 <= this <= total:
            resumed = resumed or "images_this_session" in s
            separable = False
            continue
        if this < total:
            resumed = True
        images += this
        seconds += float(s["seconds"])
    if resumed and (not separable or images == 0):
        speed: float | str | None = NOT_MEASURED_RESUMED
    else:
        speed = round(images / seconds, 2) if seconds > 0 else None
    return {"images": images, "seconds": seconds, "images_per_s": speed, "resumed": resumed}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class StopAtCap(RuntimeError):
    """Raised inside a block that stops itself before the session cap (its finished work is kept
    elsewhere, e.g. a per-image log): :func:`run_block` logs it as ``stopped``, saves nothing for
    the block (so a later session resumes it) and skips the blocks after it."""


def run_block(
    name: str,
    est_cu: float,
    fn: Callable[[], Mapping[str, Any]],
    *,
    out_dir: Path,
    log: dict[str, Any],
    t0: float,
    cu_cap: float,
    rate: float = L4_RATE,
    clock: Callable[[], float] = time.time,
    provenance: Mapping[str, Any] | None = None,
) -> Mapping[str, Any] | None:
    """Run one block, or reuse its saved result, or skip it (and stop the session) when the cap
    would be passed. ``log`` collects a status per block; once one block is skipped for the cap,
    ``log['stopped']`` is set and every later block is skipped too.

    ``provenance`` names the block's inputs (code commit, checkpoint and tar hashes, rules). It is
    saved with the result, and a saved result is reused only when it was made from exactly the
    same inputs; otherwise the block runs again (logged as ``rerun``), so a report never mixes
    results of different code or inputs.

    An exception raised by ``fn`` does not end the session (Dhanush, 25 Nov): the block is logged
    as ``failed`` with the error, its traceback and its minutes, nothing is saved for it (so a
    later session runs it again), and the next block runs. ``images_per_s`` is logged from the
    block's own stats (:func:`throughput`: this session's images over this session's seconds),
    so a speed-up is measured."""
    path = Path(out_dir) / f"block_{name}.json"
    prov = json.loads(json.dumps(dict(provenance or {}), default=_json_default))
    rerun = None
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved.get("_provenance") == prov:
            log.setdefault("blocks", {})[name] = {"status": "reused"}
            return saved
        old = saved.get("_provenance") or {}
        rerun = sorted(k for k in set(old) | set(prov) if old.get(k) != prov.get(k))
    used = cu_used(t0, rate, clock())
    if log.get("stopped") or used + est_cu > cu_cap:
        log.setdefault("blocks", {})[name] = {
            "status": "skipped",
            "reason": "an earlier block hit the cap"
            if log.get("stopped")
            else f"CU used {used:.2f} + estimate {est_cu:.2f} > cap {cu_cap:.2f}",
        }
        log["stopped"] = True
        return None
    start = clock()
    try:
        result = dict(fn())
    except StopAtCap as e:  # stopped cleanly inside the block (T1-c rerun, 9 Dec 2026)
        log.setdefault("blocks", {})[name] = {
            "status": "stopped",
            "minutes": round((clock() - start) / 60, 2),
            "reason": str(e),
        }
        log["stopped"] = True
        return None
    except Exception as e:  # noqa: BLE001 - a failed block is logged and the session goes on
        log.setdefault("blocks", {})[name] = {
            "status": "failed",
            "minutes": round((clock() - start) / 60, 2),
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
        }
        return None
    minutes = round((clock() - start) / 60, 2)
    csv_name = result.get("csv")
    if isinstance(csv_name, str) and (Path(out_dir) / csv_name).is_file():
        # binds the per-image CSV to its block (post-Phase C, 4 Dec 2026): a later CSV of the
        # same name is caught by the reporting registry
        result["csv_sha256"] = _sha256_file(Path(out_dir) / csv_name)
    speed = throughput(result)
    result["_block"] = {"name": name, "minutes": minutes, "est_cu": est_cu, "cu_before": used,
                        "images": speed["images"], "images_per_s": speed["images_per_s"],
                        "resumed": speed["resumed"]}  # fmt: skip
    result["_provenance"] = prov
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=_json_default))
    entry: dict[str, Any] = {"status": "done", "minutes": minutes,
                             "images_per_s": speed["images_per_s"]}  # fmt: skip
    if speed["resumed"]:
        entry["resumed"] = True
    if rerun is not None:
        entry.update(status="rerun", changed_inputs=rerun)
    log.setdefault("blocks", {})[name] = entry
    return result


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ---- images from staged rows -----------------------------------------------------------------


def _read_rgb(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _read_mask(r: Mapping[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not r.get("mask_path"):
        return None, None
    with Image.open(r["mask_path"]) as m:
        raw = np.asarray(m.convert("L"))
    if str(r.get("source", "")) in BINARY_SOURCES:
        return raw > 127, None
    base = r.get("mask_base")
    base = None if base in (None, "") else int(float(base))
    mask = diffseg_mask.edit_mask(raw, base) > 0
    return mask, np.where(mask, raw, 0)


KEEP = ("source", "label", "generator", "base_type", "role", "split")


def _size(path: str) -> tuple[int, int]:
    """(H, W) of an image file, after a full integrity check of the file."""
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        w, h = im.size
    return h, w


def mask_audit(
    rows: Iterable[Mapping[str, Any]], *, tolerance: float = ASPECT_TOLERANCE
) -> dict[str, Any]:
    """Every row with a ``mask_path``, checked before scoring (P3b, 3 Dec 2026): the mask file
    exists and decodes, and its size against the image's: ``same``, ``resized`` (another size,
    aspect within ``tolerance``) or ``aspect_mismatch`` (resized and, in SID-Set, flagged; elsewhere
    the scoring stops). ``missing`` / ``unreadable`` list uids whose mask or image cannot be read;
    ``ok`` is False when there is any."""
    out: dict[str, Any] = {"masks": 0, "same": 0, "resized": [], "aspect_mismatch": [],
                           "missing": [], "unreadable": [], "sizes": {}}  # fmt: skip
    for r in rows:
        if not r.get("mask_path"):
            continue
        out["masks"] += 1
        uid = str(r["uid"])
        if not (Path(r["mask_path"]).is_file() and Path(r["path"]).is_file()):
            out["missing"].append(uid)
            continue
        try:
            mh, mw = _size(r["mask_path"])
            ih, iw = _size(r["path"])
        # any decode error is a finding of the audit, not a crash
        except Exception:  # noqa: BLE001
            out["unreadable"].append(uid)
            continue
        if (mh, mw) == (ih, iw):
            out["same"] += 1
            continue
        key = f"{mh}x{mw} on {ih}x{iw}"
        out["sizes"][key] = out["sizes"].get(key, 0) + 1
        bad = aspect_mismatch((mh, mw), (ih, iw), tolerance)
        out["aspect_mismatch" if bad else "resized"].append(uid)
    out["ok"] = not (out["missing"] or out["unreadable"])
    return out


def item_from_row(
    r: Mapping[str, Any], kind: str | None = None, level: Any = None, keep: Sequence[str] = KEEP
) -> Item:
    """One whole image of a staged row, optionally perturbed (P5); a mask is resized with it."""
    img = _read_rgb(r["path"])
    mask, editors = _read_mask(r)
    meta = {k: r.get(k) for k in keep}
    if mask is not None and mask.shape != img.shape[:2]:
        # a mask of another size is resized to its image (P3b found a SID-Set mask 1024x1018 on a
        # 1024x1024 image, 3 Dec 2026); the rule and its flag are p6data's
        a = p6data.align_item(
            Item(str(r["uid"]), img, mask, editors, meta),
            flag_aspect=str(r.get("source", "")) in SIDSET_SOURCES,
        )
        mask, editors, meta = a.mask, a.editors, dict(a.meta)
    img, mask2 = perturb.apply(img, kind, level, uid=str(r["uid"]), mask=mask)
    if mask2 is not None and mask is not None and mask2.shape != mask.shape:
        editors = None  # per-pixel editors are not resampled
    meta["condition"] = perturb.condition_name(kind, level)
    return Item(str(r["uid"]), img, mask2, editors, meta)


def items_from_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    kind: str | None = None,
    level: Any = None,
    keep: Sequence[str] = KEEP,
) -> Iterator[Item]:
    """Whole images of staged rows, optionally perturbed (P5); a mask is resized with the image."""
    for r in rows:
        yield item_from_row(r, kind, level, keep)


def item_tasks(
    rows: Iterable[Mapping[str, Any]],
    *,
    kind: str | None = None,
    level: Any = None,
    keep: Sequence[str] = KEEP,
) -> Iterator[Callable[[], Item]]:
    """The work of :func:`items_from_rows`, one zero-argument task per row, for :func:`prefetch`."""
    for r in rows:
        yield lambda r=r: item_from_row(r, kind, level, keep)


def prefetch(tasks: Iterable[Any], workers: int = 6, depth: int = 64) -> Iterator[Any]:
    """Order-preserving prefetch (Dhanush, 25 Nov): each callable in ``tasks`` (decode, harmonize,
    perturb one image) runs in a pool of ``workers`` background threads, at most ``depth`` ahead of
    the consumer; results come back in the order of ``tasks``. A non-callable element is passed
    through. An exception raised in a worker is raised here, at that element's turn; pending work
    is cancelled when the consumer stops or fails."""
    it = iter(tasks)
    pool = ThreadPoolExecutor(max_workers=workers)
    pending: deque[Future] = deque()

    def submit() -> bool:
        try:
            task = next(it)
        except StopIteration:
            return False
        if callable(task):
            pending.append(pool.submit(task))
        else:
            done: Future = Future()
            done.set_result(task)
            pending.append(done)
        return True

    try:
        for _ in range(max(1, depth)):
            if not submit():
                break
        while pending:
            result = pending.popleft().result()
            submit()
            yield result
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


# ---- scoring ---------------------------------------------------------------------------------


def score(
    predict: Callable,
    items: Iterable[Item],
    device: Any,
    *,
    heads: Mapping[str, str] | None = None,
    masks: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One record per (head, image): ``uid``, ``head`` (renamed by ``heads``), the meta fields,
    ``probs``, ``label_pred``, ``tiles`` and, when the image has a mask and ``masks``, the pixel
    counts (:func:`mask_record`)."""
    records: list[dict[str, Any]] = []

    def on_image(item: Item, res: Mapping[str, Mapping[str, Any]]) -> None:
        for h, r in res.items():
            rec = {
                "uid": item.uid,
                "head": (heads or {}).get(h, h),
                **item.meta,
                "probs": dict(r["probs"]),
                "label_pred": r["label"],
                "tiles": r["tiles"],
            }
            if masks and item.mask is not None:
                rec["mask"] = mask_record(r["prob_map"], item.mask, editors=item.editors)
            records.append(rec)

    ev = TiledEvaluator(predict, on_image, device=device, want_maps=masks)
    t = time.time()
    for item in items:
        ev.add(item)
    ev.close()
    stats = {
        "images": ev.images,
        "tiles": ev.tiles,
        "max_tiles": ev.max_tiles,
        "seconds": round(time.time() - t, 1),
    }
    return records, stats


# ---- lossless JSON for the resumable parts of chunked_score --------------------------------

_TAG = "__ev__"  # marks an encoded value; a record key of this name is refused
_NONFINITE = {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}


def _float_out(x: float) -> Any:
    if math.isfinite(x):
        return x  # json writes repr(x), which reads back as the same double
    if math.isnan(x):
        name = "nan"
    else:
        name = "inf" if x > 0 else "-inf"
    return {_TAG: "float", "v": name}


def _encode_numpy(x: np.ndarray | np.generic) -> dict[str, Any]:
    if x.dtype.kind not in "biuf":
        raise TypeError(f"cannot store a numpy value of dtype {x.dtype}")
    if isinstance(x, np.generic):
        return {_TAG: "scalar", "dtype": x.dtype.str, "v": encode_part(x.item())}
    data = [_float_out(v) if isinstance(v, float) else v for v in x.ravel().tolist()]
    return {_TAG: "ndarray", "dtype": x.dtype.str, "shape": list(x.shape), "data": data}


def encode_part(x: Any) -> Any:
    """``x`` as plain JSON values that :func:`decode_part` turns back into equal objects, bit for
    bit: numpy arrays keep dtype and shape, numpy scalars their dtype, tuples stay tuples, and NaN
    or infinity are written explicitly (the file is strict JSON). Anything else raises
    ``TypeError`` (Codex on #130: parts are JSON, not pickle, so reading one runs no code)."""
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, (np.ndarray, np.generic)):
        return _encode_numpy(x)
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return _float_out(x)
    if isinstance(x, tuple):
        return {_TAG: "tuple", "items": [encode_part(v) for v in x]}
    if isinstance(x, list):
        return [encode_part(v) for v in x]
    if isinstance(x, Mapping):
        if not all(isinstance(k, str) for k in x) or _TAG in x:
            raise TypeError(f"cannot store a mapping with keys {list(x)[:5]}")
        return {k: encode_part(v) for k, v in x.items()}
    raise TypeError(f"cannot store a value of type {type(x).__name__}")


def _float_in(v: Any) -> Any:
    return _NONFINITE[v["v"]] if isinstance(v, dict) else v


def decode_part(x: Any) -> Any:
    """The inverse of :func:`encode_part`."""
    if isinstance(x, list):
        return [decode_part(v) for v in x]
    if not isinstance(x, dict):
        return x
    kind = x.get(_TAG)
    if kind is None:
        return {k: decode_part(v) for k, v in x.items()}
    if kind == "float":
        return _float_in(x)
    if kind == "tuple":
        return tuple(decode_part(v) for v in x["items"])
    dtype = np.dtype(x["dtype"])
    if kind == "scalar":
        return dtype.type(decode_part(x["v"]))
    if kind == "ndarray":
        return np.array([_float_in(v) for v in x["data"]], dtype=dtype).reshape(x["shape"])
    raise ValueError(f"unknown encoded value {kind!r}")


def chunked_score(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    score_chunk: Callable[[Sequence[Mapping[str, Any]]], tuple[list[dict[str, Any]], Mapping]],
    *,
    part_dir: Path,
    provenance: Mapping[str, Any],
    chunk: int = 1000,
    deadline: float | None = None,
    first_margin_s: float = 600.0,
    clock: Callable[[], float] = time.time,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score ``rows`` in chunks of ``chunk`` images that survive a stopped session (Tranche 2,
    notebook 26; the in-block deadline of notebook 24b, ANALYSIS_PLAN amendment of 15 Dec 2026).

    ``score_chunk(rows)`` returns ``(records, stats)`` as :func:`score` or the ``runner`` passes.
    Each finished chunk is written as JSON (:func:`encode_part`, lossless) to
    ``part_dir/<name>/part_<k>.json`` with its uids and
    ``provenance``; a later session reuses a part only when both are unchanged, so finished work
    is kept and the rest resumes. Before a new chunk starts, if ``deadline`` is set and
    ``clock() + margin`` passes it, :class:`StopAtCap` is raised (``run_block`` logs the block as
    stopped and saves nothing for it); the margin is the longest chunk of this session so far
    (``first_margin_s`` before the first). Every image is scored on its own and harmonization is
    seeded per uid, so the records do not depend on the chunking; a chunk boundary only flushes
    the tile batch.

    Returns the records in row order and one stats dict: ``images`` (all parts), and
    ``images_this_session``, ``seconds``, ``tiles`` and ``max_tiles`` of the parts scored now
    (:func:`throughput` divides only those), plus ``parts`` and ``parts_reused``."""
    folder = Path(part_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    prov = json.loads(json.dumps(dict(provenance), default=_json_default))
    records: list[dict[str, Any]] = []
    images = this = tiles = max_tiles = reused = 0
    seconds, longest = 0.0, None
    n_parts = (len(rows) + chunk - 1) // chunk
    for k in range(n_parts):
        part = rows[k * chunk : (k + 1) * chunk]
        uids = [str(r["uid"]) for r in part]
        path = folder / f"part_{k:04d}.json"
        if path.is_file():
            saved = json.loads(path.read_text())  # plain JSON: reading a part runs no code
            if saved.get("provenance") == prov and saved.get("uids") == uids:
                records += decode_part(saved["records"])
                images += len(uids)
                reused += 1
                continue
        margin = first_margin_s if longest is None else longest
        if deadline is not None and clock() + margin >= deadline:
            raise StopAtCap(
                f"{name}: {k} of {n_parts} parts done; the next would pass the deadline "
                f"(margin {margin:.0f} s). Finished parts are kept; run again to resume."
            )
        t = clock()
        recs, stats = score_chunk(part)
        took = clock() - t
        longest = took if longest is None else max(longest, took)
        tmp = path.with_suffix(".tmp")
        body = {"provenance": prov, "uids": uids, "records": encode_part(recs)}
        tmp.write_text(json.dumps(body, allow_nan=False))
        tmp.replace(path)
        records += recs
        images += len(uids)
        this += len(uids)
        seconds += float(stats.get("seconds", took))
        tiles += int(stats.get("tiles", 0))
        max_tiles = max(max_tiles, int(stats.get("max_tiles", 0)))
    stats_out = {
        "images": images,
        "images_this_session": this,
        "seconds": round(seconds, 1),
        "tiles": tiles,
        "max_tiles": max_tiles,
        "parts": n_parts,
        "parts_reused": reused,
    }
    return records, stats_out


def strip_hist(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Records for a CSV / JSON line: the pixel histograms dropped, the per-image metrics kept."""
    out = []
    for r in records:
        rec = {k: v for k, v in r.items() if k != "mask"}
        if "mask" in r:
            rec.update({f"px_{k}": v for k, v in per_image(r["mask"]).items()})
        out.append(rec)
    return out


# ---- summaries -------------------------------------------------------------------------------


def _mean(v: Sequence[float]) -> float | None:
    return float(np.mean(v)) if len(v) else None


def pixel_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pooled pixel metrics (edited-class IoU = the DiffSeg30k mIoU, F1, AUC), mean per-image F1 and
    boundary F1, and the image-level edited accuracy, over records with pixel counts."""
    rs = [r for r in records if "mask" in r]
    if not rs:
        return {"images": 0}
    counts = [r["mask"] for r in rs]
    imgs = [per_image(c) for c in counts]
    out = {
        "images": len(rs),
        **pooled(counts),
        "mean_f1_per_image": _mean([i["f1"] for i in imgs if i["f1"] is not None]),
        "mean_boundary_f1": _mean([i["boundary_f1"] for i in imgs if i["boundary_f1"] is not None]),
        "image_acc_edited": _mean([r["label_pred"] == "edited" for r in rs]),
    }
    if all("ho_tp" in c for c in counts):
        out["heldout_pixels"] = pooled(counts, prefix="ho_")
    return out


def edited_share_bin(mask_counts: Mapping[str, Any]) -> str:
    share = mask_counts["gt_pixels"] / max(1, mask_counts["pixels"])
    for (lo, hi), name in zip(SHARE_BINS, BIN_NAMES, strict=True):
        if lo <= share < hi:
            return name
    return BIN_NAMES[-1]


def brgen_parts(uid: str) -> dict[str, str]:
    """Method, region and source of a BR-Gen forged file (``BR-Gen/Forged/<M>/<R>/<S>/...``)."""
    p = uid.split("/")
    i = p.index("Forged") if "Forged" in p else -1
    if i < 0 or len(p) < i + 4:
        return {"method": "?", "region": "?", "source": "?"}
    return {"method": p[i + 1], "region": p[i + 2], "source": p[i + 3]}


def _grouped(records: Sequence[Mapping[str, Any]], key: Callable) -> dict[str, Any]:
    groups: dict[str, list] = defaultdict(list)
    for r in records:
        groups[key(r)].append(r)
    return {k: pixel_summary(v) for k, v in sorted(groups.items())}


def p3_summary(records: Sequence[Mapping[str, Any]], seen_editor: str = "SDXL") -> dict[str, Any]:
    """BR-Gen pixel metrics: all, the four unseen methods, SDXL apart (a training editor), per
    method, region, source and edited-share bin, and ImageNet + Places alone."""
    parts = {r["uid"]: brgen_parts(r["uid"]) for r in records}
    unseen = [r for r in records if parts[r["uid"]]["method"] != seen_editor]
    return {
        "all": pixel_summary(records),
        "unseen_methods": pixel_summary(unseen),
        "sdxl": pixel_summary([r for r in records if parts[r["uid"]]["method"] == seen_editor]),
        "imagenet_places_unseen": pixel_summary(
            [r for r in unseen if parts[r["uid"]]["source"] in ("ImageNet", "Places")]
        ),
        "by_method": _grouped(records, lambda r: parts[r["uid"]]["method"]),
        "by_region": _grouped(unseen, lambda r: parts[r["uid"]]["region"]),
        "by_source": _grouped(unseen, lambda r: parts[r["uid"]]["source"]),
        "by_edited_share": _grouped(unseen, lambda r: edited_share_bin(r["mask"])),
    }


def _f1(tp: int, fp: int, fn: int) -> float | None:
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None


def p3b_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """SID-Set validation (P3b): 3-class accuracy, per-class F1 (tampered = edited), the confusion,
    and the pixel metrics on tampered images (the class was never trained on): without the
    aspect-flagged masks, and with them (sensitivity); how many masks were resized / flagged."""
    truth = {"real": "real", "full_synthetic": "generated", "generated": "generated",
             "tampered": "edited", "edited": "edited"}  # fmt: skip
    pairs = [(truth.get(str(r["label"]), str(r["label"])), r["label_pred"]) for r in records]
    conf = {t: dict.fromkeys(CLASSES, 0) for t in CLASSES}
    for t, p in pairs:
        if t in conf:
            conf[t][p] += 1
    f1 = {}
    for c in CLASSES:
        tp = conf[c][c]
        fp = sum(conf[t][c] for t in CLASSES if t != c)
        fn = sum(conf[c][p] for p in CLASSES if p != c)
        f1[c] = _f1(tp, fp, fn)
    return {
        "images": len(records),
        "acc": _mean([t == p for t, p in pairs]),
        "f1": f1,
        "macro_f1": _mean([v for v in f1.values() if v is not None]),
        "confusion": conf,
        "tampered_pixels": pixel_summary(
            [r for r in records if "mask" in r and not r.get("mask_aspect_mismatch")]
        ),
        "tampered_pixels_incl_flagged": pixel_summary([r for r in records if "mask" in r]),
        "masks_resized": sum(bool(r.get("mask_resized_from")) for r in records if "mask" in r),
        "masks_aspect_flagged": sum(bool(r.get("mask_aspect_mismatch")) for r in records),
    }


def p4_summary(records: Sequence[Mapping[str, Any]], head: str) -> dict[str, Any]:
    """Chameleon (P4): fake = not real. Accuracy, real recall, fake recall, AP of 1 - P(real)."""
    rs = [r for r in records if r["head"] == head]
    fake = [r["label"] != "real" for r in rs]
    called_fake = [r["probs"]["real"] < 0.5 for r in rs]
    return {
        "images": len(rs),
        "acc": _mean([a == b for a, b in zip(fake, called_fake, strict=True)]),
        "real_recall": _mean([not c for f, c in zip(fake, called_fake, strict=True) if not f]),
        "fake_recall": _mean([c for f, c in zip(fake, called_fake, strict=True) if f]),
        "ap": average_precision(fake, [1 - r["probs"]["real"] for r in rs]),
    }


def p5_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per head and condition: GenImage records -> accuracy (1 - P(real) >= 0.5 is generated) and
    AP; DiffSeg30k records -> image edited accuracy and pooled pixel metrics."""
    out: dict[str, Any] = {}
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for r in records:
        groups[(r["head"], r["condition"])].append(r)
    for (head, cond), rs in sorted(groups.items()):
        gen = [r for r in rs if str(r.get("source", "")).startswith("genimage")]
        dif = [r for r in rs if str(r.get("source", "")).startswith("diffseg")]
        row: dict[str, Any] = {}
        if gen:
            fake = [r["label"] == "generated" for r in gen]
            sc = [1 - r["probs"]["real"] for r in gen]
            row["genimage"] = {
                "images": len(gen),
                "acc": _mean([(s >= 0.5) == f for s, f in zip(sc, fake, strict=True)]),
                "ap": average_precision(fake, sc),
            }
        if dif:
            row["diffseg30k"] = pixel_summary(dif)
        out.setdefault(head, {})[cond] = row
    return out


def param_counts(model: Any) -> dict[str, int]:
    params = list(model.parameters())
    return {
        "total": int(sum(p.numel() for p in params)),
        "trainable": int(sum(p.numel() for p in params if p.requires_grad)),
    }
