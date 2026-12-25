"""R3 orchestration in the main environment: build the authors' Python 3.10 environment, start
``sida_worker.py`` in it as a subprocess, follow its ``done.jsonl``, stop it cleanly with the stop
file, and turn each output into the records our scoring already reads (ANALYSIS_PLAN amendments
of 25 Dec 2026). Nothing here imports SIDA's code.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eviground.baselines import sida, wholeimage
from eviground.eval.tiled import Item

WORKER = Path(__file__).with_name("sida_worker.py")
EXTRA_PACKAGES = ("torchviz",)  # imported by SIDA's model/SIDA.py; in their requirements.txt
HEADS = {"sida": False, "sida_gated": True}  # head -> gated (primary: the mask on every image)


# ------------------------------------------------------------------ the authors' environment
def env_commands(env_dir: Path | str, uv: str = "uv") -> list[list[str]]:
    """The commands that build the Python 3.10 environment with the authors' versions (torch
    1.13.1 from PyPI: its Linux wheel is the CUDA 11.7 build)."""
    py = str(Path(env_dir) / "bin" / "python")
    return [
        [uv, "venv", "--python", sida.ENV_PYTHON, str(env_dir)],
        [uv, "pip", "install", "--python", py, *sida.ENV_PACKAGES, *EXTRA_PACKAGES],
    ]


def env_python(env_dir: Path | str) -> Path:
    return Path(env_dir) / "bin" / "python"


def freeze(python: Path | str, uv: str = "uv") -> list[str]:
    """The environment's installed packages (recorded with the results)."""
    out = subprocess.run([uv, "pip", "freeze", "--python", str(python)], check=True,
                         capture_output=True, text=True).stdout  # fmt: skip
    return sorted(line for line in out.splitlines() if line.strip())


# --------------------------------------------------------------------------- the queue
def queue_rows(rows: Sequence[Mapping[str, Any]],
               size: Callable[[str], tuple[int, int]]) -> list[dict[str, Any]]:  # fmt: skip
    """``{uid, path, height, width}`` per row, in order; the size from the file header."""
    out = []
    for r in rows:
        h, w = size(str(r["path"]))
        out.append({"uid": str(r["uid"]), "path": str(r["path"]), "height": int(h),
                    "width": int(w)})  # fmt: skip
    return out


def write_queue(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


# --------------------------------------------------------------------------- the worker
WORKER_FLAGS = ("--cpu-test", "--fake-fidelity")  # settings without a value


def worker_settings(args: Sequence[str]) -> dict[str, Any]:
    """``["--sida-dir", d, "--cpu-test", ...]`` → ``{"sida_dir": d, "cpu_test": True, ...}``, the
    worker's ``worker.json`` settings (the worker checks names, types and choices)."""
    out: dict[str, Any] = {}
    items = list(args)
    i = 0
    while i < len(items):
        key = items[i]
        if not key.startswith("--"):
            raise ValueError(f"worker setting {key!r}: expected --name")
        name = key[2:].replace("-", "_")
        if key in WORKER_FLAGS:
            out[name] = True
            i += 1
        else:
            if i + 1 >= len(items):
                raise ValueError(f"worker setting {key}: no value")
            out[name] = items[i + 1]
            i += 2
    return out


class WorkerError(RuntimeError):
    """The worker exited with an error; its log tail is in the message."""


class Worker:
    """One ``sida_worker.py`` subprocess over one queue. ``entries()`` yields every line of
    ``done.jsonl`` as it appears, earlier sessions' lines included (a crash between the worker's
    write and our scoring loses nothing): the caller skips the uids its own log already holds.
    ``should_stop()`` is checked between images; when it holds, the stop file is written and the
    worker's exit is awaited. ``out_file``: ``out`` is a JSON file (fidelity), not a directory."""

    def __init__(self, python: Path | str, mode: str, out: Path | str, args: Sequence[str],
                 log: Path | str, *, out_file: bool = False) -> None:  # fmt: skip
        self.python, self.mode, self.out = str(python), mode, Path(out)
        self.args, self.log, self.out_file = list(args), Path(log), out_file
        self.stop_file = (self.out.parent / "STOP") if out_file else (self.out / "STOP")
        self.proc: subprocess.Popen | None = None
        self._seen = 0

    def start(self, queue: Path | str) -> None:
        (self.out.parent if self.out_file else self.out).mkdir(parents=True, exist_ok=True)
        self.stop_file.unlink(missing_ok=True)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        # the worker takes no command-line arguments: its settings go in worker.json, in the
        # directory it is started in
        run_dir = self.out.with_name(self.out.name + ".run") if self.out_file else self.out
        run_dir.mkdir(parents=True, exist_ok=True)
        config = {"mode": self.mode, "queue": str(Path(queue).resolve()),
                  "out": str(self.out.resolve()), "stop_file": str(self.stop_file.resolve()),
                  **worker_settings(self.args)}  # fmt: skip
        (run_dir / "worker.json").write_text(json.dumps(config, indent=1))
        self._fh = open(self.log, "a")  # noqa: SIM115  (closed in _finish)
        self.proc = subprocess.Popen([self.python, str(WORKER)], cwd=run_dir, stdout=self._fh,
                                     stderr=subprocess.STDOUT)  # fmt: skip

    def _lines(self) -> list[dict[str, Any]]:
        path = self.out / "done.jsonl"
        if self.out_file or not path.is_file():
            return []
        out = []
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:  # a line still being written
                    break
        return out

    def _finish(self) -> int:
        assert self.proc is not None
        code = self.proc.wait()
        self._fh.close()
        if code != 0:
            tail = self.log.read_text().splitlines()[-30:]
            raise WorkerError(f"worker exited with {code}:\n" + "\n".join(tail))
        return code

    def entries(self, should_stop: Callable[[], bool] = lambda: False,
                poll: float = 1.0) -> Iterator[dict[str, Any]]:  # fmt: skip
        assert self.proc is not None, "start() first"
        stopping = False
        while True:
            lines = self._lines()
            for e in lines[self._seen :]:
                self._seen += 1
                yield e
            if self.proc.poll() is not None:
                lines = self._lines()
                for e in lines[self._seen :]:
                    self._seen += 1
                    yield e
                self._finish()
                return
            if not stopping and should_stop():
                self.stop_file.write_text("stop")
                stopping = True
            time.sleep(poll)

    def stop(self) -> None:
        """Ask the worker to stop after its current image and wait for it."""
        if self.proc is not None and self.proc.poll() is None:
            self.stop_file.write_text("stop")
            self._finish()


# ------------------------------------------------------------------------ outputs -> records
def load_output(out: Path | str, entry: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    with np.load(Path(out) / entry["file"]) as d:
        return d["cls_logits"].astype(np.float32), d["mask_logits"].astype(np.float32)


def records(item: Item, cls_logits: np.ndarray, mask_logits: np.ndarray, *,
            p2: bool = False) -> dict[str, dict[str, Any]]:  # fmt: skip
    """One image's records for both heads (``sida``: the mask on every image; ``sida_gated``: the
    mask emptied when SIDA's class is not tampered). P3 / P3b records are ``wholeimage``'s score
    records; P2 records are its diagnosis records (as notebook 30's)."""
    h, w = item.image.shape[:2]
    if mask_logits.shape != (h, w):
        raise sida.SidaError(f"{item.uid}: SIDA mask {mask_logits.shape} for image {(h, w)}")
    out: dict[str, dict[str, Any]] = {}
    for head, gated in HEADS.items():
        res = sida.prediction(cls_logits, mask_logits, gated=gated)
        res = {"probs": res["probs"], "label": res["label"], "prob_map": res["prob_map"],
               "sida_class": res["sida_class"]}  # fmt: skip
        if p2:
            out[head] = wholeimage._diagnosis_record(item, res)
        else:
            out[head] = wholeimage._record(item, res, head, masks=item.mask is not None)
    return out


def load_description(
    out: Path | str, entry: Mapping[str, Any]
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The ``describe`` mode's class logits (None when SIDA wrote no [CLS] token) and mask (None
    when SIDA gave none) for one ``done.jsonl`` entry."""
    with np.load(Path(out) / entry["file"]) as z:
        logits = z["cls_logits"] if z["cls_logits"].size else None
        shape = tuple(int(x) for x in z["mask_shape"])
        mask = None
        if z["mask_bits"].size:
            n = shape[0] * shape[1]
            mask = np.unpackbits(z["mask_bits"])[:n].reshape(shape).astype(bool)
    return logits, mask


def remove_output(out: Path | str, entry: Mapping[str, Any]) -> None:
    with_suffix = Path(out) / entry["file"]
    if with_suffix.is_file():
        os.remove(with_suffix)


def python_ok(python: Path | str) -> str:
    """The environment's Python version, or raise if it is not the authors' 3.10."""
    v = subprocess.run([str(python), "-c", "import platform;print(platform.python_version())"],
                       check=True, capture_output=True, text=True).stdout.strip()  # fmt: skip
    if not v.startswith(sida.ENV_PYTHON + "."):
        raise sida.SidaError(f"the SIDA environment runs Python {v}, not {sida.ENV_PYTHON}")
    return v


def this_python() -> str:
    return sys.executable
