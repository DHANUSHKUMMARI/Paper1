"""Ablation 4, NPR / AIDE under P5, their peak memory and the P5 image sizes (reporting), on the
fake world of reporting/fake.py."""

import json

import numpy as np
import pytest

from eviground.data import testcache
from reporting import ablation4, fake, imagesize, inputs, registry, tables

BOOT = {"n_boot": 200}


@pytest.fixture
def root(tmp_path):
    return fake.write(tmp_path)


def _a4(root):
    return ablation4.run(root, inputs.load(root, "ablation4"), **BOOT)


def test_ablation4_values(root):
    out = _a4(root)
    r = out["result"]
    assert not registry.is_pending(r)
    for o in ablation4.ORDERS:
        assert r["means"][o] == float(np.mean([x[f"token_{o}"] for x in fake.ABL4_ROWS]))
    d = r["diffs"]["alpha-gradcam"]
    assert d["estimate"] == pytest.approx(r["means"]["alpha"] - r["means"]["gradcam"])
    assert d["lo"] <= d["estimate"] <= d["hi"]
    assert set(r["diffs"]) == {"alpha-gradcam", "alpha-decoder"}
    rows = tables.ablation4(out, inputs.load(root, "ablation4"))
    assert rows
    assert not tables.pending_rows(rows)
    cap = tables.ablation4_caption(out)
    assert "NVIDIA L4" in cap
    assert "oracle 0.0010" in cap


def _rewrite(root, change):
    p = inputs.path(root, "ablation4")
    d = json.loads(p.read_text())
    change(d)
    p.write_text(json.dumps(d))


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda d: d.update(complete=False), "incomplete"),
        (lambda d: d["csv"]["token_deletion"].update(sha256="0" * 64), "differs"),
        (
            lambda d: d["token_deletion_l4"]["verdict"]["maps"]["alpha"].update(mean_auc=0.1),
            "reproduce",
        ),
    ],
)
def test_ablation4_pending(root, change, why):
    _rewrite(root, change)
    r = _a4(root)["result"]
    assert registry.is_pending(r)
    assert why in r["why"]
    assert "PENDING" in tables.ablation4_caption(_a4(root))


def test_ablation4_missing_file(tmp_path):
    out = ablation4.run(tmp_path, inputs.load(tmp_path, "ablation4"))
    assert registry.is_pending(out["result"])
    assert len(tables.ablation4(out, inputs.load(tmp_path, "ablation4"))) == 1


def _uids(root):
    part = json.loads((root / "runs/checkpoints/eval_subsets.json").read_text())["P5"]["part_of"]
    return sorted(u for u, p in part.items() if p == "genimage")


def test_small_images(root):
    tar, man = testcache.paths(root / "runs/cache/tests", "p1_subset")
    got = imagesize.small_images(tar, man, _uids(root))
    assert (got["images"], got["below"], got["smallest_hw"]) == (3, 1, [48, 80])
    assert registry.is_pending(imagesize.small_images(tar, man, ["nope"]))
    d = json.loads(man.read_text())
    man.write_text(json.dumps({**d, "tar_bytes": 1}))
    assert "size differs" in imagesize.small_images(tar, man, _uids(root))["why"]


def test_p5_baselines(root):
    src = inputs.load(root, "p5_baselines")
    rows = {(r["row"], r["metric"]): r["value"] for r in tables.p5_baselines(src)}
    assert len(rows) == 2 * 13 * 3
    assert rows[("NPR clean", "ap")] == 0.9
    gap = rows[("AIDE resize_0.5", "acc")]
    assert gap == tables.P5B_GAP
    assert not tables.pending_rows(tables.p5_baselines(src))
    sizes = {"images": 3, "below": 1, "side": 64, "smallest_hw": [48, 80]}
    cap = tables.p5_baselines_caption(src, sizes)
    assert "AIDE resize_0.5: not computable (RuntimeError" in cap
    assert "1 of 3 images has a side below 64 px (smallest 48 x 80)" in cap
    two = tables.p5_baselines_caption(src, {**sizes, "below": 2})
    assert "2 of 3 images have a side" in two
    assert "Image sizes PENDING" in tables.p5_baselines_caption(src, registry.pending("x"))


def test_p5_baselines_pending(tmp_path):
    src = inputs.load(tmp_path, "p5_baselines")
    assert len(tables.p5_baselines(src)) == 1
    assert "PENDING" in tables.p5_baselines_caption(src, None)


def test_peak_memory_rows(root):
    rows = tables.baseline_peak_memory(inputs.load(root, "p5_baselines"))
    v = {(r["row"].split()[0], r["metric"]): r["value"] for r in rows}
    assert v[("NPR", "peak_gpu_memory_gb")] == 0.026
    assert v[("AIDE", "peak_gpu_memory_gb")] == 3.804
    assert registry.is_pending(v[("TruFor", "peak_gpu_memory_gb")])  # no notebook 31 file
    pend = tables.baseline_peak_memory(registry.pending("p5_baselines.json"))
    assert all(registry.is_pending(r["value"]) for r in pend)


def test_trufor_peak_memory_from_notebook_31(root, tmp_path):
    f = tmp_path / inputs.FILES["trufor_memory"]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(
        json.dumps(
            {
                "session": {"gpu_name": "NVIDIA L4"},
                "peak_memory": {"peak_gpu_memory_gb": 2.5, "images": 200, "images_per_s": 9.1},
            }
        )
    )
    rows = tables.baseline_peak_memory(
        inputs.load(root, "p5_baselines"), inputs.load(tmp_path, "trufor_memory")
    )
    v = {(r["row"].split()[0], r["metric"]): r for r in rows}
    assert v[("TruFor", "peak_gpu_memory_gb")]["value"] == 2.5
    assert v[("TruFor", "images")]["value"] == 200
    assert v[("TruFor", "peak_gpu_memory_gb")]["hardware"] == "NVIDIA L4"
    assert v[("TruFor", "peak_gpu_memory_gb")]["sha256"]


def test_block_cells_say_not_recorded():
    rows = tables.baseline_efficiency(None)
    mem = [r for r in rows if r["metric"] == "peak_gpu_memory_gb"]
    assert len(mem) == 9  # NPR x 3, AIDE x 3, TruFor x 3
    assert all(r["value"] == tables.EFF_NOT_RECORDED for r in mem)
    assert not any(registry.is_pending(r["value"]) for r in mem)
