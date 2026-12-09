"""Tiny fake upstream repositories for the tests and the notebook 24 / 24b dry runs (never used in a
real run). Each is a git repository with the module layout the adapters import; its models are
untrained but bright images score as generated (NPR, AIDE) and bright pixels as edited (TruFor).
:func:`pin` points :data:`upstream.PINS` at the fake commit and weights."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import textwrap
import zipfile
from pathlib import Path

import torch

from eviground.baselines import upstream

NPR_FILES = {
    "networks/__init__.py": "",
    "networks/resnet.py": """
        import torch, torch.nn as nn
        class _M(nn.Module):
            def __init__(self, num_classes):
                super().__init__()
                self.w = nn.Parameter(torch.full((num_classes,), 10.0))
            def forward(self, x):
                return x.mean(dim=(1, 2, 3))[:, None] * self.w
        def resnet50(pretrained=False, num_classes=1000):
            return _M(num_classes)
    """,
}

AIDE_FILES = {
    "models/__init__.py": "",
    "models/AIDE.py": """
        import torch, torch.nn as nn
        class _M(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.tensor([-10.0, 10.0]))
            def forward(self, x):
                return x[:, 4].mean(dim=(1, 2, 3))[:, None] * self.w
        def AIDE(resnet_path, convnext_path):
            assert resnet_path is None and convnext_path is None, 'no backbone download'
            return _M()
    """,
    "data/__init__.py": "",
    "data/dct.py": """
        import torch.nn as nn
        class DCT_base_Rec_Module(nn.Module):
            def forward(self, x):
                p = x[:, :32, :32]
                return p, p, p, p
    """,
}

TRUFOR_FILES = {
    "TruFor_train_test/lib/__init__.py": "",
    "TruFor_train_test/lib/config/__init__.py": """
        class _N(dict):
            __getattr__ = dict.__getitem__
        class _Cfg:
            def __init__(self):
                self.CUDNN = _N(BENCHMARK=False, DETERMINISTIC=False, ENABLED=True)
                self.TEST = _N(MODEL_FILE='')
            def defrost(self): pass
            def freeze(self): pass
            def merge_from_file(self, f):
                assert f.endswith('trufor_ph3.yaml'), f
            def merge_from_list(self, kv):
                self.TEST['MODEL_FILE'] = kv[1]
        config = _Cfg()
    """,
    "TruFor_train_test/lib/config/trufor_ph3.yaml": "MODEL: {}\n",
    "TruFor_train_test/lib/models/__init__.py": "",
    "TruFor_train_test/lib/models/cmx/__init__.py": "",
    "TruFor_train_test/lib/models/cmx/layer_utils.py": """
        def pool(g):
            return g.flatten(1).max(dim=1).values[:, None]
    """,
    "TruFor_train_test/lib/models/cmx/builder_np_conf.py": """
        import torch, torch.nn as nn
        class EncoderDecoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.tensor(20.0))
            MAX_PIXELS = 20000  # above this, out of GPU memory (the dry run's budget path)
            def forward(self, x, save_np=False):
                from .layer_utils import pool  # imported at call time, as the real TruFor does
                h, w = x.shape[-2:]
                if h * w > self.MAX_PIXELS or h % 2:  # an odd height: an OOM under the size limit
                    raise torch.OutOfMemoryError(f'fake TruFor: {h} x {w} does not fit')
                g = (x.mean(dim=1, keepdim=True) - 0.5) * self.w
                pred = torch.cat([-g, g], dim=1)
                return pred, None, pool(g), None
    """,
    "TruFor_train_test/lib/utils.py": """
        def get_model(config):
            from lib.models.cmx.builder_np_conf import EncoderDecoder
            assert config.TEST.MODEL_FILE
            return EncoderDecoder()
    """,
}


def _repo(path: Path, files: dict[str, str]) -> str:
    for rel, text in files.items():
        f = path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(textwrap.dedent(text))
    git = ["git", "-C", str(path)]
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    ident = ["-c", "user.name=fake", "-c", "user.email=fake@example.invalid"]
    subprocess.run([*git, *ident, "commit", "-qm", "fake upstream"], check=True)
    return upstream.head(path)


def pin(name: str, commit: str, weights: Path) -> None:
    """Point the pin of ``name`` at a fake commit and weights file (tests and dry runs only)."""
    data = Path(weights).read_bytes()
    p = {**upstream.PINS[name], "commit": commit}
    p["weights"] = {**p["weights"], "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    upstream.PINS[name] = p


def _state(root: Path, name: str, build) -> dict:
    with upstream.isolated(root, upstream.PINS[name]["modules"]):
        return build().state_dict()


def npr(folder: Path) -> tuple[Path, Path, str]:
    """(clone, weights, commit) of a fake NPR."""
    root = Path(folder) / "npr"
    commit = _repo(root, NPR_FILES)

    def build():
        from networks.resnet import resnet50

        return resnet50(num_classes=1)

    w = Path(folder) / upstream.PINS["npr"]["weights"]["file"]
    torch.save(_state(root, "npr", build), w)
    return root, w, commit


def aide(folder: Path) -> tuple[Path, Path, str]:
    """(clone, weights, commit) of a fake AIDE; like the real one, the checkpoint holds ``model``,
    the epoch and the training ``args``."""
    root = Path(folder) / "aide"
    commit = _repo(root, AIDE_FILES)

    def build():
        from models.AIDE import AIDE

        return AIDE(None, None)

    w = Path(folder) / upstream.PINS["aide"]["weights"]["file"]
    args = argparse.Namespace(lr=1e-4, model="AIDE")
    torch.save({"model": _state(root, "aide", build), "epoch": 3, "args": args}, w)
    return root, w, commit


def trufor(folder: Path) -> tuple[Path, Path, str]:
    """(import root ``TruFor_train_test``, weights zip, commit) of a fake TruFor."""
    repo = Path(folder) / "trufor"
    commit = _repo(repo, TRUFOR_FILES)
    root = repo / upstream.PINS["trufor"]["subdir"]

    def build():
        from lib.config import config
        from lib.utils import get_model

        config.merge_from_list(["TEST.MODEL_FILE", "fake"])
        return get_model(config)

    ckpt = Path(folder) / "trufor_ckpt.pth.tar"
    torch.save({"state_dict": _state(root, "trufor", build), "epoch": 1}, ckpt)
    archive = Path(folder) / upstream.PINS["trufor"]["weights"]["file"]
    with zipfile.ZipFile(archive, "w") as z:
        z.write(ckpt, upstream.PINS["trufor"]["weights"]["member"])
    ckpt.unlink()
    return root, archive, commit
