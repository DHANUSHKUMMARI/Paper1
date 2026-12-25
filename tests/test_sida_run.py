"""R3 orchestration (``eviground.baselines.sida_run``) with the worker's fake mode: the same
subprocess, files and stop protocol as SIDA's run, without SIDA or torch."""

from __future__ import annotations

import json

import numpy as np
import pytest

from eviground.baselines import sida, sida_run
from eviground.eval.tiled import Item


def _args(tmp_path):
    d = str(tmp_path)
    return ["--root", d, "--sida-dir", d, "--model-dir", d, "--clip-dir", d]


def _queue(tmp_path, n=4):
    rows = [{"uid": f"set/img{i}.png", "path": str(tmp_path / f"img{i}.png"),
             "height": 12 + i, "width": 20} for i in range(n)]  # fmt: skip
    return rows, sida_run.write_queue(tmp_path / "queue.jsonl", rows)


def _worker(tmp_path, extra=()):
    return sida_run.Worker(sida_run.this_python(), "fake", tmp_path / "out",
                           [*_args(tmp_path), *extra],
                           tmp_path / "worker.log")  # fmt: skip


def test_worker_yields_every_image_once_with_its_output(tmp_path):
    rows, q = _queue(tmp_path)
    w = _worker(tmp_path)
    w.start(q)
    got = list(w.entries(poll=0.05))
    assert [e["uid"] for e in got] == [r["uid"] for r in rows]
    cls, mask = sida_run.load_output(tmp_path / "out", got[1])
    assert cls.shape == (3,)
    assert mask.shape == (13, 20)
    again = sida_run.load_output(tmp_path / "out", got[1])
    assert (again[0] == cls).all()  # outputs come from the uid's hash


def test_a_restarted_worker_runs_no_finished_image_but_replays_the_log(tmp_path):
    rows, q = _queue(tmp_path)
    w = _worker(tmp_path)
    w.start(q)
    list(w.entries(poll=0.05))
    w2 = _worker(tmp_path)
    w2.start(q)
    replay = list(w2.entries(poll=0.05))  # earlier lines are replayed for the caller to skip
    assert [e["uid"] for e in replay] == [r["uid"] for r in rows]
    lines = (tmp_path / "out" / "done.jsonl").read_text().splitlines()
    assert len(lines) == len(rows)  # the second worker scored nothing again


def test_should_stop_writes_the_stop_file_and_the_worker_exits_cleanly(tmp_path):
    rows, q = _queue(tmp_path, n=40)
    w = _worker(tmp_path, ["--fake-delay", "0.05"])
    w.start(q)
    seen = []
    for e in w.entries(should_stop=lambda: len(seen) >= 3, poll=0.02):
        seen.append(e)
    assert 3 <= len(seen) < 40
    assert w.stop_file.exists()
    assert w.proc.returncode == 0
    # the rest is done by a later worker over the same queue; the caller skips the replayed lines
    w2 = _worker(tmp_path)
    w2.start(q)
    done = {e["uid"] for e in seen}
    rest = [e for e in w2.entries(poll=0.02) if e["uid"] not in done]
    assert len(seen) + len(rest) == 40


def test_a_failing_worker_raises_with_its_log(tmp_path):
    w = sida_run.Worker(sida_run.this_python(), "fake", tmp_path / "out",
                        _args(tmp_path),
                        tmp_path / "worker.log")  # fmt: skip
    w.start(tmp_path / "missing_queue.jsonl")
    with pytest.raises(sida_run.WorkerError, match="exited with"):
        list(w.entries(poll=0.02))


def test_fake_fidelity_writes_a_record(tmp_path):
    w = sida_run.Worker(sida_run.this_python(), "fake", tmp_path / "fid.json",
                        [*_args(tmp_path),
                         "--fake-fidelity"], tmp_path / "worker.log", out_file=True)  # fmt: skip
    w.start(tmp_path / "unused.jsonl")
    assert list(w.entries(poll=0.02)) == []
    assert json.loads((tmp_path / "fid.json").read_text())["label"].startswith("FAKE")


def test_records_give_both_heads_and_gate_the_secondary(tmp_path):
    rng = np.random.default_rng(0)
    img = (rng.random((10, 12, 3)) * 255).astype(np.uint8)
    gt = np.zeros((10, 12), bool)
    gt[2:6, 3:8] = True
    item = Item(uid="brgen/x.png", image=img, mask=gt, meta={"source": "brgen"})
    logits = np.full((10, 12), 2.0, np.float32)  # every pixel marked
    real = sida_run.records(item, np.array([3.0, 0.0, 0.0]), logits)
    assert set(real) == set(sida_run.HEADS)
    assert real["sida"]["mask"]["tp"] == gt.sum()
    assert real["sida"]["mask"]["fp"] == (~gt).sum()
    assert real["sida_gated"]["mask"]["tp"] == 0  # class real: the gated mask is empty
    assert real["sida"]["label_pred"] == "real"
    tamp = sida_run.records(item, np.array([0.0, 0.0, 3.0]), logits)
    assert tamp["sida_gated"]["mask"]["tp"] == gt.sum()
    with pytest.raises(sida.SidaError):
        sida_run.records(item, np.array([0.0, 0.0, 3.0]), logits[:5])


def test_p2_records_are_diagnosis_records():
    rng = np.random.default_rng(1)
    img = (rng.random((8, 8, 3)) * 255).astype(np.uint8)
    gt = np.zeros((8, 8), bool)
    gt[:4] = True
    item = Item(
        uid="diffseg30k/v/1.png",
        image=img,
        mask=gt,
        editors=gt.astype(np.int64) * 3,
        meta={"source": "diffseg30k", "label": "edited", "base_type": "real"},
    )
    rec = sida_run.records(item, np.array([0.0, 0.0, 1.0]), np.ones((8, 8), np.float32), p2=True)
    assert rec["sida"]["kind"] == "edited"


def test_env_commands_install_the_authors_versions(tmp_path):
    venv, pip = sida_run.env_commands(tmp_path / "env")
    assert venv[:4] == ["uv", "venv", "--python", "3.10"]
    assert "torch==1.13.1" in pip
    assert "transformers==4.31.0" in pip
    assert "torchviz" in pip


def test_the_worker_refuses_a_path_outside_its_root(tmp_path):
    rows, q = _queue(tmp_path)
    w = sida_run.Worker(sida_run.this_python(), "fake", tmp_path / "out",
                        ["--root", str(tmp_path / "elsewhere"), "--sida-dir", str(tmp_path),
                         "--model-dir", str(tmp_path), "--clip-dir", str(tmp_path)],
                        tmp_path / "worker.log")  # fmt: skip
    w.start(q)
    with pytest.raises(sida_run.WorkerError, match="outside --root"):
        list(w.entries(poll=0.02))


def test_worker_settings_become_the_workers_json_config():
    s = sida_run.worker_settings(["--sida-dir", "/a", "--cpu-test", "--workers", "3"])
    assert s == {"sida_dir": "/a", "cpu_test": True, "workers": "3"}
    with pytest.raises(ValueError, match="no value"):
        sida_run.worker_settings(["--sida-dir"])
    with pytest.raises(ValueError, match="expected --name"):
        sida_run.worker_settings(["sida-dir", "/a"])


def test_the_worker_takes_its_settings_from_worker_json_and_refuses_unknown_ones(tmp_path):
    rows, q = _queue(tmp_path)
    w = sida_run.Worker(sida_run.this_python(), "fake", tmp_path / "out",
                        [*_args(tmp_path), "--bogus", "1"], tmp_path / "worker.log")  # fmt: skip
    w.start(q)
    with pytest.raises(sida_run.WorkerError, match="unknown settings"):
        list(w.entries(poll=0.02))
    cfg = json.loads((tmp_path / "out" / "worker.json").read_text())
    assert cfg["mode"] == "fake"
    assert cfg["root"] == str(tmp_path)
