"""Ablation 2 reporting (reporting/ablation2.py) on a fake Phase C folder."""

import csv
import json

import numpy as np
import pytest

from eviground.eval import rescore
from reporting import ablation2 as a2
from reporting import registry, stats, tables

BOOT = {"n_boot": 200}
HW = "L4 bf16"
CKPT, TARS = "ck" * 32, {"p1_subset": "t1", "p2": "t2", "p3_brgen": "t3"}
FULL_CSV = {"p1": "p1_unified_s42_seed42.csv", "p2": "p2_unified_s42_seed42.csv",
            "p3": "p3_unified_s42_seed42.csv"}  # fmt: skip
GENS = ("sd14", "midj", "wukong")
METHODS = ("SDXL", "m1", "m2")


def _csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _p1(head, rng, shift):
    out = []
    for i in range(60):
        fake = i % 2 == 1
        p_fake = float(np.clip(rng.random() * 0.6 + (0.4 if fake else 0.0) - shift, 0, 1))
        out.append({"uid": f"p1/{i}", "head": head, "version": "raw", "generator": GENS[i % 3],
                    "label": "generated" if fake else "real", "p_real": 1 - p_fake})  # fmt: skip
    return out


def _pix(kind, rng, worse):
    out = []
    for i in range(40):
        tp = int(rng.integers(50, 100)) - worse
        r = {"uid": f"{kind}/{i}", "tp": tp, "fp": int(rng.integers(0, 30)) + worse,
             "fn": int(rng.integers(0, 30)) + worse}  # fmt: skip
        if kind == "p3":
            r.update(method=METHODS[i % 3], cluster=f"src{i // 4}")
        out.append(r)
    return out


def _headline(kind, rows):
    if kind == "p1":
        from reporting import phase_c_stats as pcs

        d = pcs.p1_rows(rows, a2.TAG, "raw")
        acc = stats.mean_over_groups(d["correct"], d["generator"])(np.arange(d["uid"].size))
        return {"table": {a2.TAG: {"raw": {"mean_acc": acc}}}}
    part, sel = ("all", rows) if kind == "p2" else ("unseen_methods", rescore.unseen(rows))
    return {kind: {part: {"iou_edited": rescore.pooled_iou(sel)}}}


@pytest.fixture
def world(tmp_path):
    rng = np.random.default_rng(0)
    main = {"hardware": {"hardware": HW}, "p1": {"unified_s42": {"ok": 1}}, "inputs": {},
            "pixel_ci": {f"s42_{k}": {"csv": FULL_CSV[k]} for k in ("p2", "p3")}}  # fmt: skip
    full_rows = {"p1": _p1(a2.FULL_HEAD, rng, 0.0), "p2": _pix("p2", rng, 0),
                 "p3": _pix("p3", rng, 0)}  # fmt: skip
    for k, rows in full_rows.items():
        _csv(tmp_path / FULL_CSV[k], rows)
        main["inputs"][FULL_CSV[k]] = {"sha256": registry.sha256(tmp_path / FULL_CSV[k])}
        prov = {"code": {"src": "f" * 40}, "hardware_label": HW,
                "checkpoints": {a2.FULL_HEAD: CKPT}, "tars": TARS}  # fmt: skip
        (tmp_path / f"block_s42_{k}.json").write_text(json.dumps({"_provenance": prov}))
    abl_rows = {"p1": _p1(a2.TAG, rng, 0.1), "p2": _pix("p2", rng, 20), "p3": _pix("p3", rng, 5)}
    for k, rows in abl_rows.items():
        _write_abl(tmp_path, k, rows)
    return tmp_path, main


def _write_abl(folder, kind, rows, **override):
    fname = f"{a2.BLOCKS[kind]}_seed42.csv"
    _csv(folder / fname, rows)
    prov = {"code": {"src": "a" * 40}, "hardware_label": HW, "tars": TARS,
            "checkpoint": "s" * 64, "config": "c" * 64,
            "full_model": {kind: {"checkpoint": CKPT, "tar": TARS[a2.TARS[kind]]}}}  # fmt: skip
    block = {"_provenance": prov, "csv": fname, "csv_sha256": registry.sha256(folder / fname),
             **_headline(kind, rows), **override}  # fmt: skip
    (folder / f"block_{a2.BLOCKS[kind]}.json").write_text(json.dumps(block))


def _block(folder, kind):
    return json.loads((folder / f"block_{a2.BLOCKS[kind]}.json").read_text())


def _put(folder, kind, block):
    (folder / f"block_{a2.BLOCKS[kind]}.json").write_text(json.dumps(block))


def test_family_holm_and_rule(world):
    folder, main = world
    out = a2.run(folder, main, **BOOT)
    res = out["result"]
    assert not registry.is_pending(res)
    fam = res["family"]
    assert [c["id"] for c in fam] == [c[0] for c in a2.FAMILY]
    assert [c["n"] for c in fam] == [60, 40, 40, 26, 26]  # P3: the unseen methods only
    holm = stats.holm([c["p"] for c in fam])
    for c, h in zip(fam, holm, strict=True):
        assert c["p_holm"] == h >= c["p"]
        assert c["diff"]["estimate"] == pytest.approx(c["full"] - c["ablation"])
        real = (
            c["ci_excludes_0"] and c["p_holm"] < 0.05 and abs(c["diff"]["estimate"]) > c["two_sd"]
        )
        assert c["verdict"] == (a2.REAL if real else a2.NOT_DETECTED)
    assert fam[1]["verdict"] == a2.REAL  # P2 made clearly worse for the ablation
    assert set(out["blocks"]) == {"p1", "p2", "p3"}
    assert all(not registry.is_pending(b) for b in out["blocks"].values())


def test_decide_needs_all_three():
    def fam(est, lo, hi, p):
        return [{"diff": {"estimate": est, "lo": lo, "hi": hi}, "p": p, "two_sd": 0.01}]

    assert a2.decide(fam(0.05, 0.02, 0.08, 0.001))[0]["verdict"] == a2.REAL
    assert a2.decide(fam(0.005, 0.002, 0.008, 0.001))[0]["verdict"] == a2.NOT_DETECTED  # < 2 SD
    assert a2.decide(fam(0.05, -0.01, 0.08, 0.001))[0]["verdict"] == a2.NOT_DETECTED  # CI has 0
    assert a2.decide(fam(0.05, 0.02, 0.08, 0.2))[0]["verdict"] == a2.NOT_DETECTED  # Holm p


def test_share_p_cases():
    assert stats.share_p([1.0, 2.0, 3.0])["p"] == 0.0
    assert stats.share_p([-1.0, 1.0])["p"] == 1.0
    assert stats.share_p([0.0, 1.0, 2.0, 3.0])["p"] == 0.5  # ties count on both sides
    with pytest.raises(ValueError):
        stats.share_p([])


def test_paired_diff_unchanged():
    rng = np.random.default_rng(1)
    a, b = rng.random(30), rng.random(30)
    sa, sb = (
        (lambda x: lambda i: float(x[i].mean()))(a),
        (lambda x: lambda i: float(x[i].mean()))(b),
    )
    out, draws = stats.paired_bootstrap_draws(sa, sb, 30, n_boot=100)
    ref = stats.paired_bootstrap_diff(sa, sb, 30, n_boot=100)
    assert {k: v for k, v in out.items() if k != "excludes_zero"} == {
        k: v for k, v in ref.items() if k != "excludes_zero"
    }
    assert len(draws) == 100


def _pending_why(folder, main):
    res = a2.run(folder, main, **BOOT)["result"]
    assert registry.is_pending(res)
    return res["why"]


def test_missing_block(world):
    folder, main = world
    (folder / f"block_{a2.BLOCKS['p3']}.json").unlink()
    _pending_why(folder, main)


def test_csv_sha_mismatch(world):
    folder, main = world
    b = _block(folder, "p2")
    _put(folder, "p2", {**b, "csv_sha256": "0" * 64})
    assert "sha" in _pending_why(folder, main).lower()


def test_checkpoint_and_tar_mismatch(world):
    folder, main = world
    b = _block(folder, "p1")
    b["_provenance"]["full_model"]["p1"]["checkpoint"] = "other"
    _put(folder, "p1", b)
    assert "checkpoint" in _pending_why(folder, main)
    b["_provenance"]["full_model"]["p1"]["checkpoint"] = CKPT
    b["_provenance"]["tars"] = {**TARS, "p1_subset": "x"}
    _put(folder, "p1", b)
    assert "tar" in _pending_why(folder, main)


def test_hardware_mismatch(world):
    folder, main = world
    assert "hardware" in _pending_why(folder, {**main, "hardware": {"hardware": "A100 bf16"}})


def test_headline_mismatch(world):
    folder, main = world
    b = _block(folder, "p3")
    b["p3"]["unseen_methods"]["iou_edited"] += 1e-6
    _put(folder, "p3", b)
    assert "recompute" in _pending_why(folder, main)


def test_different_images(world):
    folder, main = world
    rows = registry.read_csv(folder / f"{a2.BLOCKS['p2']}_seed42.csv")[:-1]
    _write_abl(folder, "p2", rows)
    assert "images" in _pending_why(folder, main)


def test_table_and_caption(world):
    folder, main = world
    a2_out = a2.run(folder, main, **BOOT)
    rows = tables.ablation2({"ablation2": a2_out})
    assert rows
    assert "PENDING" not in json.dumps(rows, default=str)
    cap = tables.ablation2_caption(a2_out)
    assert "PENDING" not in cap
    assert "semantic-only" in cap
    pend = {"result": registry.pending("x"), "blocks": {}, "inputs": {}}
    assert "PENDING" in tables.ablation2_caption(pend)


@pytest.mark.parametrize("key", ["checkpoint", "config"])
def test_one_semantic_only_model(world, key):
    folder, main = world
    b = _block(folder, "p2")
    b["_provenance"][key] = "other"
    _put(folder, "p2", b)
    assert key in _pending_why(folder, main)
    del b["_provenance"][key]
    _put(folder, "p2", b)
    assert key in _pending_why(folder, main)
