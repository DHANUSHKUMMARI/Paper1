"""Upstream baseline code and weights, pinned (Tranche 1, T1-b and T1-c).

The baselines' own code is cloned at a pinned commit in the Colab runtime and imported from there;
none of it is committed to this repository (NPR states no licence; TruFor's licence allows
non-profit use only). Weights are used only when their SHA-256 equals the value recorded in
``docs/COMPUTE_PLAN.md`` ("Weights confirmed"). A wrong commit or hash raises
:class:`UpstreamError` and nothing is scored.
"""

from __future__ import annotations

import argparse
import contextlib
import pickle
import subprocess
import sys
import zipfile
from collections.abc import Collection, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eviground.data.testcache import sha256_file

PINS: dict[str, dict[str, Any]] = {
    "npr": {
        "repo": "https://github.com/chuangchuangtan/NPR-DeepfakeDetection",
        "commit": "781ced3f7ca2cdc69ec9dd4ef27e8d0b3c07752a",
        "licence": "none stated (no licence file at the pinned commit); run, never redistributed",
        "subdir": "",
        "modules": ("networks",),
        "weights": {
            "file": "NPR_GenImage_sdv4.pth",
            "bytes": 5_842_385,
            "sha256": "9bc961e7d643581aa0ea879cbd322dcc2e543877568a43d2f6cdb92906379015",
        },
    },
    "aide": {
        "repo": "https://github.com/shilinyan99/AIDE",
        "commit": "6725b710d5c437ab2f59792908ce0377dfc907de",
        "licence": "MIT (LICENSE, (c) 2024 Shilin Yan)",
        "subdir": "",
        "modules": ("models", "data"),
        "weights": {
            "file": "sd14_train.pth",
            "bytes": 3_592_077_976,
            "sha256": "382a50d199541db79d4bb4f3b1647e69289dff3e88eb2d6907081f6f12f91989",
        },
    },
    "trufor": {
        "repo": "https://github.com/grip-unina/TruFor",
        "commit": "ae54475df6f41a491d7615100feb19263dec13f7",
        "licence": (
            "GRIP-UNINA licence (LICENSE.txt): non-profit and informational use only, notices "
            "kept, authors cited; the CMX part is MIT (LICENSE_CMX.txt)"
        ),
        "subdir": "TruFor_train_test",
        "modules": ("lib",),
        "weights": {
            "file": "TruFor_weights.zip",
            "bytes": 260_878_690,
            "sha256": "953f1f7eda0dd2c5ece322ae9c185ba1079c1265aa5fdf319ef5a20604d206d8",
            "member": "weights/trufor.pth.tar",
        },
    },
}


class UpstreamError(RuntimeError):
    """Upstream code at the wrong commit, or weights with the wrong hash."""


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def head(path: Path | str) -> str:
    """The commit checked out in ``path``."""
    try:
        return _git("-C", str(path), "rev-parse", "HEAD")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise UpstreamError(f"{path}: not a git checkout") from e


def check_commit(name: str, path: Path | str) -> str:
    """Raise unless ``path`` is checked out at the pinned commit of ``name``."""
    want = PINS[name]["commit"]
    got = head(path)
    if got != want:
        raise UpstreamError(f"{name}: {path} is at {got}, pinned {want}")
    return got


def clone(name: str, dest: Path | str) -> Path:
    """Clone ``name`` into ``dest`` at its pinned commit (reused when already there) and return
    the directory to import from."""
    pin, dest = PINS[name], Path(dest)
    if not (dest / ".git").exists():
        _git("clone", "--quiet", pin["repo"], str(dest))
        _git("-C", str(dest), "checkout", "--quiet", pin["commit"])
    check_commit(name, dest)
    return dest / pin["subdir"] if pin["subdir"] else dest


def check_weights(name: str, path: Path | str) -> dict[str, Any]:
    """Raise unless the weights file has the recorded size and SHA-256."""
    want, path = PINS[name]["weights"], Path(path)
    if not path.is_file():
        raise UpstreamError(f"{name}: weights {path} not found")
    size = path.stat().st_size
    if size != want["bytes"]:
        raise UpstreamError(f"{name}: {path} has {size} B, recorded {want['bytes']}")
    digest = sha256_file(path)
    if digest != want["sha256"]:
        raise UpstreamError(f"{name}: {path} SHA-256 {digest}, recorded {want['sha256']}")
    return {"file": path.name, "bytes": size, "sha256": digest}


def modules_of(prefixes: Collection[str]) -> dict[str, Any]:
    """The loaded modules under ``prefixes`` (taken inside :func:`isolated`)."""
    return {m: mod for m, mod in sys.modules.items() if m.split(".")[0] in prefixes}


@contextlib.contextmanager
def restored(modules: dict[str, Any]) -> Iterator[None]:
    """Put modules captured by :func:`modules_of` back into ``sys.modules`` for the block, for
    upstream code that imports at call time (TruFor's ``forward`` imports ``.layer_utils``).
    The same module objects are reused, nothing is re-imported, and they are dropped afterwards."""
    prefixes = {m.split(".")[0] for m in modules}
    before = modules_of(prefixes)
    _purge(prefixes)
    sys.modules.update(modules)
    try:
        yield
    finally:
        _purge(prefixes)
        sys.modules.update(before)


def extract_member(name: str, archive: Path | str, dest: Path | str) -> Path:
    """The checkpoint inside a checked weights archive (TruFor), extracted into ``dest``."""
    member = PINS[name]["weights"]["member"]
    with zipfile.ZipFile(archive) as z:
        return Path(z.extract(member, dest))


def _purge(prefixes: Collection[str]) -> None:
    for mod in [m for m in sys.modules if m.split(".")[0] in prefixes]:
        del sys.modules[mod]


@contextlib.contextmanager
def isolated(root: Path | str, prefixes: Sequence[str]) -> Iterator[None]:
    """Import upstream top-level packages (``data``, ``models``, ``lib``, ...) from ``root``:
    clashing modules are dropped from ``sys.modules`` before and after, and ``root`` is on
    ``sys.path`` only inside the block. Objects built inside keep working after it."""
    root = str(root)
    _purge(prefixes)
    sys.path.insert(0, root)
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(root)
        _purge(prefixes)


def _numpy_globals() -> list:
    core = getattr(np, "_core", None) or np.core
    dtypes = {type(np.dtype(t)) for t in ("f4", "f8", "i8", "b")}
    allowed = [core.multiarray.scalar, np.dtype, *dtypes]
    if core.__name__ != "numpy.core":
        # numpy 2 renamed numpy.core to numpy._core; checkpoints pickled under numpy 1 (TruFor's)
        # still name the old path, and torch matches allowed globals by name. Same type, old name.
        allowed.append((core.multiarray.scalar, "numpy.core.multiarray.scalar"))
    return allowed


# non-tensor objects that training scripts store next to the weights (``args``, numpy metrics)
SAFE_GLOBALS = [argparse.Namespace, *_numpy_globals()]


def load_checkpoint(path: Path | str) -> Any:
    """``torch.load`` with ``weights_only=True``: no arbitrary code runs from the file. Only the
    types in :data:`SAFE_GLOBALS` are allowed besides tensors; any other type raises, naming it."""
    with torch.serialization.safe_globals(SAFE_GLOBALS):
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as err:
            missing = [
                g
                for g in torch.serialization.get_unsafe_globals_in_checkpoint(path)
                if g not in _allowed_names()
            ]
            raise pickle.UnpicklingError(
                f"{Path(path).name}: not allowed (all of them, so one rerun shows every one): "
                f"{missing or 'none listed'}; nothing is scored"
            ) from err


def _allowed_names() -> set[str]:
    return {
        g[1] if isinstance(g, tuple) else f"{g.__module__}.{g.__qualname__}" for g in SAFE_GLOBALS
    }


def provenance(name: str, path: Path | str, weights: dict[str, Any]) -> dict[str, Any]:
    """What a block records about the baseline it scored."""
    pin = PINS[name]
    return {
        "baseline": name,
        "repo": pin["repo"],
        "commit": head(path),
        "licence": pin["licence"],
        "weights": weights,
    }
