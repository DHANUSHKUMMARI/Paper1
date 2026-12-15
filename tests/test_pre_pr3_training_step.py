"""One fused training step is bit-identical to the trainer before the semantic-only switch
(Tranche 2; Dhanush, 15 Dec 2026).

The code before the switch is taken from git (main at the merge of #129, whose ``src`` and
``configs`` equal ``5b8b46d``) into a temporary folder. The same script runs one optimizer step of
the debug model (CPU, one thread, fp32, seed 42, unified profile, the fake-world shards) once on
that code and once on today's, each in its own process, and saves the loss terms, every gradient
just before the optimizer step and the trainable weights after it. All must be equal, bit for bit.
"""

import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_data_pipeline import packed  # noqa: E402, F401  (module fixture: fake-world shards)

REPO = Path(__file__).resolve().parents[1]
PRE_SWITCH = "1c3a32bd9db0cbe7258cd79bbf0ca9db613220e0"  # main after #129: src, configs = 5b8b46d

SCRIPT = r'''
import sys
import torch
torch.set_num_threads(1)
import eviground
from eviground.config import load_config
from eviground.train.trainer import Trainer

src, shards, run, out = sys.argv[1:5]
assert eviground.__file__.startswith(src), (eviground.__file__, src)
tr = Trainer(load_config("debug"), shards, run, seed=42, log=None)
losses, grads = [], {}
loss_fn, step_fn = tr._loss, tr.optimizer.step


def _loss(batch, train=True):
    o, terms = loss_fn(batch, train)
    if train:
        losses.append({k: v.detach().clone() for k, v in terms.items()})
    return o, terms


def _step(*a, **k):  # every gradient as the optimizer sees it (after unscaling and clipping)
    for n, p in tr.model.named_parameters():
        if p.grad is not None:
            grads[n] = p.grad.detach().clone()
    return step_fn(*a, **k)


tr._loss, tr.optimizer.step = _loss, _step
tr.fit(max_steps=1)
state = {n: p.detach().clone() for n, p in tr.model.named_parameters() if p.requires_grad}
torch.save({"losses": losses, "grads": grads, "state": state, "step": tr.state["global_step"]}, out)
'''


def _have_commit() -> bool:
    r = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{PRE_SWITCH}^{{commit}}"],
                       capture_output=True, check=False)  # fmt: skip
    return r.returncode == 0


def _extract_pre_switch(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    tar = dest / "pre.tar"
    with open(tar, "wb") as fh:
        subprocess.run(["git", "-C", str(REPO), "archive", PRE_SWITCH, "src", "configs"],
                       stdout=fh, check=True)  # fmt: skip
    with tarfile.open(tar) as t:
        t.extractall(dest, filter="data")
    return dest / "src"


def _one_step(src: Path, shards: Path, work: Path, name: str) -> dict:
    script = work / "one_step.py"
    script.write_text(SCRIPT)
    out = work / f"{name}.pt"
    env = {**os.environ, "PYTHONPATH": str(src), "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([sys.executable, str(script), str(src / "eviground"), str(shards),
                        str(work / f"run_{name}"), str(out)],
                       cwd=work, env=env, capture_output=True, text=True, check=False)  # fmt: skip
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return torch.load(out, weights_only=True)


def test_one_fused_step_is_bit_identical_to_the_pre_switch_trainer(packed, tmp_path):  # noqa: F811
    if not _have_commit():
        if os.environ.get("CI"):
            pytest.fail(f"{PRE_SWITCH} is not in the clone (CI checks out the full history)")
        pytest.skip(f"{PRE_SWITCH} is not in this clone (shallow?): run `git fetch --unshallow`")
    old_src = _extract_pre_switch(tmp_path / "pre")
    assert not (old_src.parent / "configs" / "ablation_semantic_only.yaml").exists()
    old = _one_step(old_src, packed["out"], tmp_path, "old")
    new = _one_step(REPO / "src", packed["out"], tmp_path, "new")
    assert old["step"] == new["step"] == 1
    assert len(old["losses"]) == len(new["losses"]) >= 1
    for lo, ln in zip(old["losses"], new["losses"], strict=True):
        assert lo.keys() == ln.keys()
        assert all(torch.equal(lo[k], ln[k]) for k in lo), {k: (lo[k], ln[k]) for k in lo}
    for part in ("grads", "state"):
        assert old[part], part
        assert old[part].keys() == new[part].keys(), part
        bad = [n for n in old[part] if not torch.equal(old[part][n], new[part][n])]
        assert not bad, (part, bad[:5])
