"""PR Z: Phase C helpers (eval/phasec.py): the CU-capped blocks, items from staged rows, the
per-protocol summaries."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from eviground.eval import phasec
from eviground.eval.tiled import mask_record


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_blocks_run_reuse_and_stop_at_the_cap(tmp_path):
    clock, log = Clock(0.0), {}
    calls = []

    def work(name, hours):
        def fn():
            calls.append(name)
            clock.t += hours * 3600
            return {"name": name}

        return fn

    kw = dict(out_dir=tmp_path, log=log, t0=0.0, cu_cap=3.0, rate=2.2, clock=clock)
    assert phasec.run_block("a", 1.0, work("a", 0.5), **kw)["name"] == "a"  # 1.1 CU used after
    assert phasec.run_block("b", 1.5, work("b", 0.5), **kw)["name"] == "b"  # 1.1 + 1.5 <= 3
    assert phasec.run_block("c", 1.0, work("c", 0.1), **kw) is None  # 2.2 + 1.0 > 3: stop
    assert phasec.run_block("d", 0.1, work("d", 0.0), **kw) is None  # skipped after the stop
    assert calls == ["a", "b"]
    assert log["blocks"]["c"]["status"] == "skipped"
    assert "cap" in log["blocks"]["c"]["reason"]
    assert log["blocks"]["d"]["reason"] == "an earlier block hit the cap"
    saved = json.loads((tmp_path / "block_a.json").read_text())
    assert saved["_block"]["minutes"] == 30.0
    log2 = {}
    again = phasec.run_block("a", 9.0, work("a", 0), out_dir=tmp_path, log=log2, t0=0.0,
                             cu_cap=0.0, clock=clock)  # fmt: skip
    assert again["name"] == "a"
    assert log2["blocks"]["a"]["status"] == "reused"
    assert calls == ["a", "b"]


def test_a_saved_block_is_reused_only_with_the_same_inputs(tmp_path):
    clock, calls = Clock(0.0), []

    def fn():
        calls.append(1)
        return {"x": len(calls)}

    def run(prov, log):
        return phasec.run_block("a", 0.1, fn, out_dir=tmp_path, log=log, t0=0.0, cu_cap=9.0,
                                clock=clock, provenance=prov)  # fmt: skip

    prov = {"git_commit": "abc", "checkpoint": "s1", "tars": {"p2": "t1"}}
    assert run(prov, {})["x"] == 1
    log = {}
    assert run(dict(prov), log)["x"] == 1
    assert log["blocks"]["a"]["status"] == "reused"
    log = {}
    assert run({**prov, "checkpoint": "s2"}, log)["x"] == 2  # another checkpoint: run again
    assert log["blocks"]["a"]["status"] == "rerun"
    assert log["blocks"]["a"]["changed_inputs"] == ["checkpoint"]
    log = {}
    assert run({**prov, "checkpoint": "s2"}, log)["x"] == 2
    assert log["blocks"]["a"]["status"] == "reused"
    assert calls == [1, 1]


def test_a_docs_only_commit_keeps_the_code_hashes_and_reuses_blocks(tmp_path):
    repo = tmp_path / "repo"
    for d in ("src", "configs", "notebooks", "docs"):
        (repo / d).mkdir(parents=True)
    paths = ("src", "configs", "notebooks/17.ipynb")

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        )

    def commit(path, text, msg):
        (repo / path).write_text(text)
        git("add", "-A")
        git("commit", "-q", "-m", msg)

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    (repo / "configs" / "base.yaml").write_text("a: 1\n")
    (repo / "notebooks" / "17.ipynb").write_text("{}\n")
    commit("src/a.py", "x = 1\n", "code")
    code1, head1 = phasec.code_tree(repo, paths), git("rev-parse", "HEAD").stdout
    commit("docs/notes.md", "docs only\n", "docs")
    assert git("rev-parse", "HEAD").stdout != head1
    assert phasec.code_tree(repo, paths) == code1
    calls = []

    def fn():
        calls.append(1)
        return {}

    out = tmp_path / "out"
    kw = dict(out_dir=out, t0=0.0, cu_cap=9.0, clock=Clock(0.0))

    def run():
        log = {}
        phasec.run_block(
            "a", 0.1, fn, log=log, provenance={"code": phasec.code_tree(repo, paths)}, **kw
        )
        return log["blocks"]["a"]["status"]

    assert run() == "done"
    assert run() == "reused"  # after the docs-only commit
    for path, text in (
        ("src/a.py", "x = 2\n"),
        ("configs/base.yaml", "a: 2\n"),
        ("notebooks/17.ipynb", "{ }\n"),
    ):
        commit(path, text, f"change {path}")
        assert run() == "rerun", path
    assert len(calls) == 4


def _png(path, arr):
    Image.fromarray(arr).save(path)
    return str(path)


def test_items_from_rows_reads_masks_by_source(tmp_path):
    img = np.zeros((40, 60, 3), np.uint8)
    m = np.zeros((40, 60), np.uint8)
    m[:10, :10] = 200
    m[30:, 50:] = 100  # below 127: not edited in BR-Gen / SID-Set
    diff = m.copy()
    diff[20:25, 20:25] = 7  # an AI base value read as 0 for DiffSeg30k
    rows = [
        {"uid": "BR-Gen/Forged/LaMa/Stuff/COCO/1_stuff.png", "source": "brgen", "label": "edited",
         "path": _png(tmp_path / "a.png", img), "mask_path": _png(tmp_path / "am.png", m)},
        {"uid": "d1", "source": "diffseg30k", "label": "edited", "mask_base": "7",
         "path": _png(tmp_path / "b.png", img), "mask_path": _png(tmp_path / "bm.png", diff)},
        {"uid": "r1", "source": "genimage", "label": "real", "path": _png(tmp_path / "c.png", img)},
    ]  # fmt: skip
    a, b, c = phasec.items_from_rows(rows)
    assert a.mask.sum() == 100
    assert a.editors is None
    assert b.mask.sum() == 100 + 100
    assert not b.mask[20:25, 20:25].any()
    assert c.mask is None
    assert c.meta["condition"] == "clean"
    (small,) = phasec.items_from_rows(rows[:1], kind="resize", level=0.5)
    assert small.image.shape == (20, 30, 3)
    assert small.mask.shape == (20, 30)
    assert small.meta["condition"] == "resize_0.5"


def _rec(head, label, pred, p_real, **kw):
    return {"head": head, "label": label, "label_pred": pred,
            "probs": {"real": p_real, "generated": 1 - p_real, "edited": 0.0}, **kw}  # fmt: skip


def test_p4_summary():
    rs = [_rec("m", "real", "real", 0.9), _rec("m", "real", "generated", 0.2),
          _rec("m", "fake", "generated", 0.1), _rec("x", "fake", "real", 0.9)]  # fmt: skip
    s = phasec.p4_summary(rs, "m")
    assert s["images"] == 3
    assert s["real_recall"] == 0.5
    assert s["fake_recall"] == 1.0
    assert s["acc"] == pytest.approx(2 / 3)


def test_p3b_summary_maps_tampered_to_edited():
    gt = np.zeros((10, 10), bool)
    gt[:5] = True
    prob = gt.astype(float)
    rs = [
        _rec("m", "real", "real", 0.9),
        _rec("m", "full_synthetic", "generated", 0.1),
        _rec("m", "tampered", "edited", 0.1, mask=mask_record(prob, gt)),
        _rec("m", "tampered", "real", 0.9, mask=mask_record(np.zeros((10, 10)), gt)),
    ]
    s = phasec.p3b_summary(rs)
    assert s["acc"] == 0.75
    assert s["confusion"]["edited"] == {"real": 1, "generated": 0, "edited": 1}
    assert s["f1"]["generated"] == 1.0
    assert s["f1"]["edited"] == pytest.approx(2 / 3)
    assert s["tampered_pixels"]["images"] == 2


def test_brgen_parts_and_share_bins():
    assert phasec.brgen_parts("BR-Gen/Forged/SDXL/Background/Places/x.png") == {
        "method": "SDXL", "region": "Background", "source": "Places"}  # fmt: skip
    assert phasec.brgen_parts("odd")["method"] == "?"
    assert phasec.edited_share_bin({"gt_pixels": 0, "pixels": 100}) == "<1%"
    assert phasec.edited_share_bin({"gt_pixels": 3, "pixels": 100}) == "1-5%"
    assert phasec.edited_share_bin({"gt_pixels": 100, "pixels": 100}) == ">40%"


def test_p3_summary_keeps_sdxl_apart():
    gt = np.zeros((10, 10), bool)
    gt[:2] = True
    good = mask_record(gt.astype(float), gt)
    bad = mask_record(np.zeros((10, 10)), gt)
    rs = [
        {"uid": "BR-Gen/Forged/LaMa/Stuff/COCO/a.png", "label_pred": "edited", "mask": good},
        {"uid": "BR-Gen/Forged/SDXL/Stuff/ImageNet/b.png", "label_pred": "real", "mask": bad},
    ]
    s = phasec.p3_summary(rs)
    assert s["all"]["images"] == 2
    assert s["unseen_methods"]["images"] == 1
    assert s["unseen_methods"]["iou_edited"] == 1.0
    assert s["sdxl"]["iou_edited"] == 0.0
    assert set(s["by_method"]) == {"LaMa", "SDXL"}
    assert s["imagenet_places_unseen"]["images"] == 0


def test_p5_summary_per_condition():
    rs = [
        _rec("det", "generated", "generated", 0.1, source="genimage", condition="clean"),
        _rec("det", "real", "real", 0.9, source="genimage", condition="clean"),
        _rec("det", "generated", "real", 0.9, source="genimage", condition="jpeg_50"),
    ]
    s = phasec.p5_summary(rs)
    assert s["det"]["clean"]["genimage"]["acc"] == 1.0
    assert s["det"]["jpeg_50"]["genimage"]["acc"] == 0.0


def test_a_failing_block_is_logged_and_the_next_block_runs(tmp_path):
    clock, log = Clock(0.0), {}

    def boom():
        clock.t += 120
        raise RuntimeError("CUDA out of memory")

    kw = dict(out_dir=tmp_path, log=log, t0=0.0, cu_cap=9.0, clock=clock)
    assert phasec.run_block("a", 0.1, boom, **kw) is None
    entry = log["blocks"]["a"]
    assert entry["status"] == "failed"
    assert entry["minutes"] == 2.0
    assert entry["error"] == "RuntimeError: CUDA out of memory"
    assert "Traceback" in entry["traceback"]
    assert not (tmp_path / "block_a.json").exists()  # nothing saved: a later session reruns it
    assert not log.get("stopped")
    stats = {
        "stats": {
            "raw": {"images": 30, "seconds": 10.0},
            "harmonized": {"images": 10, "seconds": 10},
        }
    }
    assert phasec.run_block("b", 0.1, lambda: stats, **kw)["_block"]["images_per_s"] == 2.0
    assert log["blocks"]["b"] == {"status": "done", "minutes": 0.0, "images_per_s": 2.0}


def test_the_session_cap_subtracts_what_earlier_phase_c_sessions_spent():
    assert phasec.session_cap(9.7, 23.43, 23.43) == 9.7  # first session
    assert phasec.session_cap(9.7, 23.43, 19.0) == pytest.approx(5.27)  # resumed after 4.43 CU
    assert phasec.session_cap(9.7, 23.43, 24.0) == 9.7  # a balance that went up spends nothing
    with pytest.raises(ValueError, match="cap reached"):
        phasec.session_cap(9.7, 23.43, 13.73)
    clock, log = Clock(0.0), {}
    cap = phasec.session_cap(3.0, 10.0, 8.0)  # 1.0 left this session
    kw = dict(out_dir=Path("/nonexistent"), log=log, t0=0.0, cu_cap=cap, clock=clock)
    assert phasec.run_block("x", 1.5, lambda: {}, **kw) is None
    assert log["blocks"]["x"]["status"] == "skipped"


def test_prefetch_keeps_order_and_items_and_raises_worker_errors(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(25):
        arr = (rng.random((int(rng.integers(8, 40)), 16, 3)) * 255).astype(np.uint8)
        rows.append(
            {"uid": f"u{i}", "source": "genimage", "path": _png(tmp_path / f"{i}.png", arr)}
        )
    plain = list(phasec.items_from_rows(rows, kind="noise", level=5.0))
    fetched = list(
        phasec.prefetch(phasec.item_tasks(rows, kind="noise", level=5.0), workers=6, depth=4)
    )
    assert [x.uid for x in fetched] == [x.uid for x in plain]
    assert all(np.array_equal(a.image, b.image) for a, b in zip(fetched, plain, strict=True))
    assert list(phasec.prefetch([1, lambda: 2, 3], workers=2, depth=1)) == [1, 2, 3]

    def bad():
        raise ValueError("cannot decode u3")

    out = phasec.prefetch([lambda: 0, lambda: 1, bad, lambda: 3], workers=3, depth=8)
    assert next(out) == 0
    assert next(out) == 1
    with pytest.raises(ValueError, match="cannot decode u3"):
        next(out)


def test_gpu_setup_allows_a_t4_only_after_a_passed_parity_check():
    assert phasec.gpu_setup("L4") == {"gpu": "L4", "dtype": "bf16",
                                      "probes": {"unified": True, "detection": True}}  # fmt: skip
    t4 = phasec.gpu_setup("T4", {"pass": True, "probe_pass": True})
    assert t4["dtype"] == "fp16"
    assert t4["probes"] == {"unified": True, "detection": False}  # no L4 reference for detection
    assert phasec.gpu_setup("T4", {"pass": True, "probe_pass": False})["probes"]["unified"] is False
    for parity in (None, {"pass": False}, {}):
        with pytest.raises(ValueError, match="parity"):
            phasec.gpu_setup("T4", parity)
    with pytest.raises(ValueError, match="GPU must be"):
        phasec.gpu_setup("A100")


def test_estimates_scale_by_time_and_rate():
    est = phasec.scale_estimates({"a": 2.2, "b": 1.1}, time_ratio=2.0, rate_from=2.2, rate_to=1.28)
    assert est == {"a": 2.56, "b": 1.28}


_FAILED_PARITY = {
    "pass": False, "probe_pass": False,
    "verdict": {"real_verdict_agreement": {"agreement": 0.9567},
                "edited_per_image_iou": {"median_abs_diff": 0.016},
                "p2_pooled_iou": {"t4": 0.5083, "l4": 0.5101},
                "real_probe_verdict_agreement": {"agreement": 0.9867}},
}  # fmt: skip


def test_t4_deviation_runs_everything_on_the_t4_and_labels_it():
    """Research lead, 1 Dec 2026: Phase C on a T4 as a labelled deviation; 17b stays FAIL."""
    dev = phasec.gpu_setup("T4", _FAILED_PARITY, {"precision": "fp16", "decided": "2026-12-01"})
    assert dev["dtype"] == "fp16"
    assert dev["probes"] == {"unified": True, "detection": True}  # never mixed across hardware
    assert dev["deviation"]["label"] == "T4 fp16, parity failed"
    assert dev["deviation"]["parity_pass"] is False
    assert dev["deviation"]["parity_failed_numbers"]["real_verdict_agreement"] == 0.9567
    assert dev["deviation"]["decided"] == "2026-12-01"
    fp32 = phasec.gpu_setup("T4", _FAILED_PARITY, {"precision": "fp32"})
    assert fp32["deviation"]["label"] == "T4 fp32, parity failed"


def test_t4_deviation_needs_its_inputs():
    with pytest.raises(ValueError, match="precision"):
        phasec.gpu_setup("T4", _FAILED_PARITY, {"precision": "bf16"})
    with pytest.raises(ValueError, match="17b parity record"):
        phasec.gpu_setup("T4", None, {"precision": "fp16"})
    no_pass = {k: v for k, v in _FAILED_PARITY.items() if k != "pass"}
    with pytest.raises(ValueError, match="pass False"):
        phasec.gpu_setup("T4", no_pass, {"precision": "fp16"})
    partial = {**_FAILED_PARITY, "verdict": {k: v for k, v in _FAILED_PARITY["verdict"].items()
                                             if k != "edited_per_image_iou"}}  # fmt: skip
    with pytest.raises(ValueError, match="lacks numbers"):
        phasec.gpu_setup("T4", partial, {"precision": "fp16"})
    with pytest.raises(ValueError, match="does not apply on an L4"):
        phasec.gpu_setup("L4", None, {"precision": "fp16"})


# ---- post-Phase C fixes (4 Dec 2026) ----------------------------------------------------------


def _sid_row(tmp_path, name, img_hw, mask_hw, source="sidset"):
    img = np.full((*img_hw, 3), 90, np.uint8)
    m = np.zeros(mask_hw, np.uint8)
    m[: mask_hw[0] // 2] = 255
    return {"uid": f"sidset/validation/tampered/{name}.png", "source": source, "label": "tampered",
            "role": "test_P3b", "path": _png(tmp_path / f"{name}.png", img),
            "mask_path": _png(tmp_path / f"{name}.mask.png", m)}  # fmt: skip


def test_a_sidset_mask_6px_narrower_than_its_image_is_resized_not_a_crash(tmp_path):
    # the P3b failure of 3 Dec 2026: mask 1024x1018 on a 1024x1024 image (broadcast error before)
    row = _sid_row(tmp_path, "narrow", (1024, 1024), (1024, 1018))
    (it,) = phasec.items_from_rows([row])
    assert it.mask.shape == (1024, 1024)
    assert it.meta["mask_resized_from"] == [1024, 1018]
    assert not it.meta.get("mask_aspect_mismatch")  # 0.6% aspect difference: within 2%
    assert it.mask[:512].all()
    assert not it.mask[512:].any()
    rec = mask_record(it.mask.astype(float), it.mask)  # the step that failed now runs
    assert rec["gt_pixels"] == 512 * 1024


def test_same_size_masks_are_unchanged_and_carry_no_resize_flag(tmp_path):
    (it,) = phasec.items_from_rows([_sid_row(tmp_path, "same", (64, 64), (64, 64))])
    assert it.mask.shape == (64, 64)
    assert "mask_resized_from" not in it.meta


def test_a_sidset_aspect_mismatch_is_flagged_and_left_out_of_the_pixel_metrics(tmp_path):
    rows = [_sid_row(tmp_path, "ok", (64, 64), (64, 64)),
            _sid_row(tmp_path, "off", (64, 64), (48, 64), source="sidset_val")]  # fmt: skip
    ok, off = phasec.items_from_rows(rows)
    assert off.mask.shape == (64, 64)
    assert off.meta["mask_aspect_mismatch"] is True
    recs = [{**_rec("m", "tampered", "edited", 0.1,
                    mask=mask_record(it.mask.astype(float), it.mask)),
             **it.meta} for it in (ok, off)]  # fmt: skip
    s = phasec.p3b_summary(recs)
    assert s["tampered_pixels"]["images"] == 1
    assert s["tampered_pixels_incl_flagged"]["images"] == 2
    assert s["masks_resized"] == 1
    assert s["masks_aspect_flagged"] == 1


def test_an_aspect_mismatch_outside_sidset_stops(tmp_path):
    row = _sid_row(tmp_path, "brgen", (64, 64), (48, 64), source="brgen")
    with pytest.raises(Exception, match="aspect ratio"):
        list(phasec.items_from_rows([row]))


def test_mask_audit_reads_every_mask_path(tmp_path):
    rows = [_sid_row(tmp_path, "same", (64, 64), (64, 64)),
            _sid_row(tmp_path, "narrow", (1024, 1024), (1024, 1018)),
            _sid_row(tmp_path, "off", (64, 64), (48, 64)),
            {"uid": "gone", "path": str(tmp_path / "same.png"),
             "mask_path": str(tmp_path / "no.png")},
            {"uid": "real", "path": str(tmp_path / "same.png")}]  # fmt: skip
    (tmp_path / "bad.png").write_bytes(b"not an image")
    rows.append({"uid": "bad", "path": str(tmp_path / "same.png"),
                 "mask_path": str(tmp_path / "bad.png")})
    a = phasec.mask_audit(rows)
    assert a["masks"] == 5
    assert a["same"] == 1
    assert a["resized"] == ["sidset/validation/tampered/narrow.png"]
    assert a["aspect_mismatch"] == ["sidset/validation/tampered/off.png"]
    assert a["missing"] == ["gone"]
    assert a["unreadable"] == ["bad"]
    assert a["sizes"]["1024x1018 on 1024x1024"] == 1
    assert a["ok"] is False
    assert phasec.mask_audit(rows[:3])["ok"] is True


def test_a_block_stores_the_sha256_of_its_csv(tmp_path):
    import hashlib

    def fn():
        (tmp_path / "rows.csv").write_text("uid,x\na,1\n")
        return {"csv": "rows.csv"}

    out = phasec.run_block("a", 0.0, fn, out_dir=tmp_path, log={}, t0=0.0, cu_cap=1.0,
                           clock=Clock(0.0))  # fmt: skip
    assert out["csv_sha256"] == hashlib.sha256(b"uid,x\na,1\n").hexdigest()
    saved = json.loads((tmp_path / "block_a.json").read_text())
    assert saved["csv_sha256"] == out["csv_sha256"]
    nocsv = phasec.run_block("b", 0.0, lambda: {"csv": None}, out_dir=tmp_path, log={}, t0=0.0,
                             cu_cap=1.0, clock=Clock(0.0))  # fmt: skip
    assert "csv_sha256" not in nocsv


# ---- Tranche 1, notebook 23 (8 Dec 2026) ------------------------------------------------------


@pytest.mark.parametrize("seed", [123, 2026])
def test_detection_seed_outputs_never_name_seed_42(seed):
    out = phasec.detection_seed_outputs(seed)
    assert out["csv"] == f"p1_detection_seed{seed}.csv"
    assert out["p1_block"] == f"t1a_det_p1_s{seed}"
    assert out["train_block"] == f"t1a_train_s{seed}"
    for name in out.values():
        assert "seed42" not in name
        assert "s42" not in name
        assert str(seed) in name
    other = phasec.detection_seed_outputs(2026 if seed == 123 else 123)
    assert not set(out.values()) & set(other.values())


def test_detection_seed_outputs_refuse_the_reference_seed():
    with pytest.raises(ValueError, match="reference"):
        phasec.detection_seed_outputs(42)


def test_the_tranche_cap_and_the_session_cap_both_bound_a_session():
    # Dhanush, 8 Dec: stop when (99.14 - balance now) + next estimate > 17.6; and 11.4 per session
    def cap(balance):
        return min(11.4, phasec.session_cap(17.6, 99.14, balance))

    assert abs(cap(99.14) - 11.4) < 1e-9
    assert abs(cap(90.0) - 8.46) < 1e-9
    with pytest.raises(ValueError, match="cap reached"):
        cap(81.54)


def _inputs(**kw):
    base = {"config": {"name": "base", "sha256": "c" * 64}, "shards": {"index_sha256": "i" * 64,
            "sha256": {"shard_000.tar": "a" * 64}}, "train_code": {"src/eviground/train": "t1"},
            "seed": 123}  # fmt: skip
    return {**base, **kw}


def test_training_inputs_are_recorded_for_a_new_run(tmp_path):
    run = tmp_path / "eviground_detection_seed123"
    assert phasec.training_inputs_check(run, _inputs()) == "new"
    assert json.loads((run / phasec.TRAIN_INPUTS_FILE).read_text()) == _inputs()


@pytest.mark.parametrize(("marker", "state"), [("summary.json", "reuse"), ("last.pt", "resume")])
def test_a_finished_or_partial_run_is_used_only_with_the_same_inputs(tmp_path, marker, state):
    run = tmp_path / "eviground_detection_seed123"
    phasec.training_inputs_check(run, _inputs())
    (run / marker).write_text("x")
    assert phasec.training_inputs_check(run, _inputs()) == state
    changes = {
        "config": {"name": "base", "sha256": "d" * 64},
        "shards": {"index_sha256": "i" * 64, "sha256": {"shard_000.tar": "b" * 64}},
        "train_code": {"src/eviground/train": "t2"},
        "seed": 2026,
    }
    for key, value in changes.items():
        other = _inputs(**{key: value})
        with pytest.raises(phasec.TrainingInputsChanged, match=rf"cannot {state}.*'{key}'"):
            phasec.training_inputs_check(run, other)
    assert json.loads((run / phasec.TRAIN_INPUTS_FILE).read_text()) == _inputs()  # never rewritten


@pytest.mark.parametrize(("marker", "state"), [("summary.json", "reuse"), ("last.pt", "resume")])
def test_an_existing_run_without_recorded_inputs_is_refused(tmp_path, marker, state):
    run = tmp_path / "run"
    run.mkdir()
    (run / marker).write_text("x")
    current = _inputs()
    with pytest.raises(phasec.TrainingInputsChanged, match=f"cannot {state}: no train_inputs"):
        phasec.training_inputs_check(run, current)


# ---- chunked_score (Tranche 2, notebook 26) ------------------------------------------------


def _chunk_rows(n):
    return [{"uid": f"u{i}"} for i in range(n)]


def _scorer(calls):
    def score_chunk(rows):
        calls.append([r["uid"] for r in rows])
        recs = [{"uid": r["uid"], "v": int(r["uid"][1:]) * 2} for r in rows]
        return recs, {"images": len(rows), "tiles": 2 * len(rows), "max_tiles": 2, "seconds": 1.0}

    return score_chunk


def test_chunked_score_keeps_row_order_and_stats(tmp_path):
    calls = []
    recs, st = phasec.chunked_score("p", _chunk_rows(5), _scorer(calls), part_dir=tmp_path,
                                    provenance={"a": 1}, chunk=2)  # fmt: skip
    assert [r["uid"] for r in recs] == [f"u{i}" for i in range(5)]
    assert calls == [["u0", "u1"], ["u2", "u3"], ["u4"]]
    assert st == {"images": 5, "images_this_session": 5, "seconds": 3.0, "tiles": 10,
                  "max_tiles": 2, "parts": 3, "parts_reused": 0}  # fmt: skip
    assert phasec.throughput({"stats": st})["images_per_s"] == round(5 / 3.0, 2)


def test_chunked_score_stops_at_the_deadline_and_resumes(tmp_path):
    now = [0.0]

    def clock():
        return now[0]

    calls = []

    def slow(rows):
        now[0] += 100.0  # each chunk takes 100 s
        return _scorer(calls)(rows)

    rows = _chunk_rows(5)
    with pytest.raises(phasec.StopAtCap, match="1 of 3 parts done"):
        phasec.chunked_score("p", rows, slow, part_dir=tmp_path, provenance={"a": 1},
                             chunk=2, deadline=150.0, first_margin_s=10.0, clock=clock)  # fmt: skip
    assert calls == [["u0", "u1"]]
    recs, st = phasec.chunked_score("p", _chunk_rows(5), slow, part_dir=tmp_path,
                                    provenance={"a": 1}, chunk=2)  # fmt: skip
    assert calls == [["u0", "u1"], ["u2", "u3"], ["u4"]]  # the first part was reused
    assert [r["v"] for r in recs] == [0, 2, 4, 6, 8]
    assert st["parts_reused"] == 1
    assert st["images"] == 5
    assert st["images_this_session"] == 3
    assert phasec.throughput({"stats": st})["resumed"] is True


def test_chunked_score_rescores_a_part_with_other_inputs(tmp_path):
    calls = []
    phasec.chunked_score("p", _chunk_rows(2), _scorer(calls), part_dir=tmp_path,
                         provenance={"a": 1}, chunk=2)  # fmt: skip
    phasec.chunked_score("p", _chunk_rows(2), _scorer(calls), part_dir=tmp_path,
                         provenance={"a": 2}, chunk=2)  # fmt: skip
    rows = [{"uid": "u0"}, {"uid": "u9"}]
    phasec.chunked_score("p", rows, _scorer(calls), part_dir=tmp_path, provenance={"a": 2},
                         chunk=2)  # fmt: skip
    assert len(calls) == 3  # a changed provenance, then changed uids: scored again each time
