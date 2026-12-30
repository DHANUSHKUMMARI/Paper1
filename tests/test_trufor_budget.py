"""TruFor's size budget, per-image log, clean stop and paired subset (T1-c rerun, 9 Dec 2026)."""

import csv
import io
import json
import math

import numpy as np
import pytest
import torch
from PIL import Image

from eviground.baselines import budget, fake, paired, trufor, upstream, wholeimage
from eviground.eval import phasec
from eviground.eval.tiled import Item, mask_record


def _fits(limit):
    return lambda side: side * side <= limit


def test_calibrate_finds_largest_fitting_side_and_applies_margin():
    cal = budget.calibrate(_fits(20000), lo=32, hi=512, step=4)
    assert cal["side"] == 140
    assert cal["max_pixels"] == 19600  # 144^2 = 20736 > 20000
    assert cal["pixel_limit"] == math.floor(0.9 * 19600) == 17640
    assert cal["tried"][0] == {"side": 32, "pixels": 1024, "fits": True}
    assert budget.calibrate(_fits(10**9), lo=32, hi=512, step=4)["side"] == 512  # hi itself fits


def test_calibrate_refuses_when_nothing_fits_and_bad_grid():
    fits = _fits(10)
    with pytest.raises(RuntimeError, match="nothing can be scored"):
        budget.calibrate(fits, lo=32, hi=512, step=4)
    with pytest.raises(ValueError, match="multiples"):
        budget.calibrate(fits, lo=30, hi=512, step=4)


def test_header_size_and_split_by_size(tmp_path):
    p = tmp_path / "a.png"
    Image.fromarray(np.zeros((30, 50, 3), np.uint8)).save(p)
    assert budget.header_size(p) == (30, 50)
    sizes = {"a": (100, 100), "b": (90, 300), "c": (10, 10)}
    rows = [{"uid": u, "path": u} for u in ("a", "b", "c")]
    keep, skipped, got = budget.split_by_size(rows, 10000, size=lambda path: sizes[path])
    assert [r["uid"] for r in keep] == ["a", "c"]  # the limit is on W x H, any aspect ratio
    assert skipped == [{"uid": "b", "h": 90, "w": 300, "pixels": 27000}]
    assert got == sizes
    cov = budget.coverage(3, ["a", "c"], skipped, [], 10000)
    assert cov["scored"] == 2
    assert cov["total"] == 3
    assert cov["skipped_size"] == skipped


def _items(n, odd=()):
    out = []
    for i in range(n):
        h = 9 if i in odd else 8
        img = np.zeros((h, 8, 3), np.uint8)
        img[: h // 2] = 255
        mask = np.zeros((h, 8), bool)
        mask[: h // 2] = True
        out.append(Item(f"u{i}", img, mask, None, {"label": "edited"}))
    return out


def _predict(image):
    if image.shape[0] % 2:
        raise torch.OutOfMemoryError("too big")
    pm = (image[..., 0] > 127).astype(np.float32)
    return wholeimage.localization_result(0.9, pm)


def test_score_logged_resumes_keeps_oom_and_stops_cleanly(tmp_path):
    path = tmp_path / "log.jsonl"
    header = {"provenance": {"tar": "x"}, "pixel_limit": 100}
    log = wholeimage.ImageLog(path, header)
    calls = {"n": 0, "oom": 0}

    def stop_after_two():
        calls["n"] += 1
        return calls["n"] > 2

    items = _items(4, odd={1})
    with pytest.raises(phasec.StopAtCap, match="kept in log.jsonl"):
        wholeimage.score_logged(
            _predict,
            items,
            "trufor",
            log,
            should_stop=stop_after_two,
            oom_errors=(torch.OutOfMemoryError,),
            on_oom=lambda: calls.__setitem__("oom", calls["oom"] + 1),
        )
    assert [r["uid"] for r in log.records] == ["u0"]
    assert log.oom[0]["uid"] == "u1"
    assert log.oom[0] == {"uid": "u1", "h": 9, "w": 8, "pixels": 72}
    assert calls["oom"] == 1
    with open(path, "a") as fh:
        fh.write('{"record": {"uid": "u2", "cut')  # a line cut by a crash is scored again
    again = wholeimage.ImageLog(path, header)
    assert again.done == {"u0", "u1"}
    assert isinstance(again.records[0]["mask"]["hist_pos"], np.ndarray)
    recs, stats = wholeimage.score_logged(
        _predict,
        _items(4, odd={1}),
        "trufor",
        again,
        should_stop=lambda: False,
        oom_errors=(torch.OutOfMemoryError,),
    )
    assert [r["uid"] for r in recs] == ["u0", "u2", "u3"]
    assert stats["images"] == 3
    assert stats["images_this_session"] == 2
    assert phasec.pixel_summary(recs)["iou_edited"] == 1.0  # restored histograms pool as before
    with pytest.raises(ValueError, match="other inputs"):
        wholeimage.ImageLog(path, {**header, "pixel_limit": 99})


def test_run_block_logs_stop_and_skips_later_blocks(tmp_path):
    log = {}

    def stops():
        raise phasec.StopAtCap("stopped before the cap")

    assert (
        phasec.run_block(
            "a", 0.0, stops, out_dir=tmp_path, log=log, t0=0, cu_cap=1.0, clock=lambda: 0.0
        )
        is None
    )
    assert log["blocks"]["a"]["status"] == "stopped"
    assert log["stopped"]
    assert not (tmp_path / "block_a.json").exists()  # resumed by a later session
    assert (
        phasec.run_block(
            "b", 0.0, dict, out_dir=tmp_path, log=log, t0=0, cu_cap=1.0, clock=lambda: 0.0
        )
        is None
    )
    assert log["blocks"]["b"]["status"] == "skipped"


def test_blank_fits_on_fake_trufor(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "enabled", torch.backends.cudnn.enabled)
    monkeypatch.setitem(upstream.PINS, "trufor", upstream.PINS["trufor"])
    root, weights, commit = fake.trufor(tmp_path)
    fake.pin("trufor", commit, weights)
    ckpt = upstream.extract_member("trufor", weights, tmp_path / "x")
    model = trufor.build(root, ckpt, "cpu")
    cal = budget.calibrate(trufor.blank_fits(model, "cpu"), lo=32, hi=512, step=4)
    assert cal["side"] == 140
    assert cal["pixel_limit"] == 17640  # the fake's 20,000-pixel budget


def _rec(uid, gt, pred, label="edited", **meta):
    return {
        "uid": uid,
        "label": label,
        "label_pred": "edited" if pred.any() else "real",
        "mask": mask_record(pred.astype(np.float32), gt),
        **meta,
    }


def _masks(k, n=8):
    gt = np.zeros((n, n), bool)
    gt[:4, :4] = True
    pred = np.zeros((n, n), bool)
    pred[: 2 + k % 3, :4] = True
    return gt, pred


def test_paired_p3_uses_the_same_uids_and_counts():
    uids = [
        f"BR-Gen/Forged/{m}/Stuff/ImageNet/{i}_stuff.png"
        for i, m in enumerate(("LaMa", "SDXL", "MAT"))
    ]
    tru = [_rec(u, *_masks(i)) for i, u in enumerate(uids[:2])]  # TruFor scored two of three
    ours = [
        {
            "uid": u,
            "label_pred": "edited",
            **{
                k: str(v)
                for k, v in _rec(u, *_masks(i + 1))["mask"].items()
                if k in ("tp", "fp", "fn", "tn")
            },
        }
        for i, u in enumerate(uids)
    ]
    out = paired.p3(tru, ours, trufor_auc=0.7, our_full={"iou_edited": 0.5, "auc_pixel": 0.8})
    assert out["subset_images"] == 2
    assert out["ours"]["all"]["images"] == 2
    c = [_rec(u, *_masks(i + 1))["mask"] for i, u in enumerate(uids[:2])]
    tp, fp, fn = (sum(m[k] for m in c) for k in ("tp", "fp", "fn"))
    assert out["ours"]["all"]["iou_edited"] == tp / (tp + fp + fn)
    assert out["ours"]["sdxl"]["images"] == 1
    assert out["trufor"]["unseen_methods"]["images"] == 1
    assert out["auc"]["label"].startswith("not paired")
    assert out["ours_full_set"]["iou_edited"] == 0.5
    assert paired.p3(tru, ours[1:])["ours"]["status"] == "PENDING"


def _as_csv_rows(records):
    rows = phasec.strip_hist(records)
    keys = sorted({k for r in rows for k in r})
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys)
    w.writeheader()
    w.writerows(
        {k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in rows
    )
    return list(csv.DictReader(io.StringIO(buf.getvalue())))


def test_paired_p3b_recovers_counts_only_when_they_reproduce_the_block():
    recs = [_rec(f"t{i}", *_masks(i), label="tampered") for i in range(3)]
    recs.append({"uid": "r0", "label": "real", "label_pred": "real"})
    recs.append({"uid": "g0", "label": "full_synthetic", "label_pred": "real"})
    ours = _as_csv_rows(recs)
    sizes = {r["uid"]: (8, 8) for r in recs}
    full = {"tampered_pixels": phasec.pixel_summary(recs)}
    tru = [recs[0], recs[1], recs[3], recs[4]]  # TruFor scored 4 of 5
    out = paired.p3b(tru, ours, sizes, our_full=full)
    assert out["ours"]["recovery_check"]["ok"]
    assert out["ours"]["image"]["images"] == 4
    assert out["ours"]["image"]["acc"] == 0.75
    m = [r["mask"] for r in recs[:2]]
    tp, fp, fn = (sum(x[k] for x in m) for k in ("tp", "fp", "fn"))
    assert out["ours"]["tampered_pixels"]["iou_edited"] == tp / (tp + fp + fn)
    off = {"tampered_pixels": {**full["tampered_pixels"], "iou_edited": 0.123}}
    bad = paired.p3b(tru, ours, sizes, our_full=off)
    assert bad["ours"]["tampered_pixels"]["status"] == "PENDING"  # never estimated
    wrong_size = paired.p3b(tru, ours, {**sizes, "t0": (8, 9)}, our_full=full)
    assert wrong_size["ours"]["tampered_pixels"]["status"] == "PENDING"


def test_image_log_drops_a_line_cut_by_a_crash_before_appending(tmp_path):
    # Codex P2 on #115: a crash mid-line must not swallow the next appended record
    path = tmp_path / "log.jsonl"
    log = wholeimage.ImageLog(path, {"h": 1})
    log.add({"uid": "u0"})
    with open(path, "a") as fh:
        fh.write('{"record": {"uid": "u1", "x"')  # cut by a crash: no newline
    log = wholeimage.ImageLog(path, {"h": 1})
    assert sorted(log.done) == ["u0"]
    assert path.read_bytes().endswith(b"\n")
    log.add({"uid": "u1"})
    log.add({"uid": "u2"})
    assert sorted(wholeimage.ImageLog(path, {"h": 1}).done) == ["u0", "u1", "u2"]


def test_image_log_starts_over_when_the_header_line_was_cut(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text('{"header": {"h"')
    log = wholeimage.ImageLog(path, {"h": 1})
    log.add({"uid": "u0"})
    assert sorted(wholeimage.ImageLog(path, {"h": 1}).done) == ["u0"]


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t


def test_resumed_run_speed_counts_only_this_sessions_images(tmp_path, monkeypatch):
    """A fake run resumed across sessions: images_per_s divides only the images finished in the
    session by that session's seconds, never the whole log (Dhanush, 14 Dec 2026)."""
    clock = _Clock()
    monkeypatch.setattr(wholeimage, "time", clock)

    def predict(image):  # 2 s per image
        clock.t += 2.0
        return _predict(image)

    path, header = tmp_path / "log.jsonl", {"provenance": {"tar": "x"}, "pixel_limit": 100}

    def session(stop_after):
        log, done = wholeimage.ImageLog(path, header), {"n": 0}

        def should_stop():
            done["n"] += 1
            return done["n"] > stop_after

        def block():
            recs, stats = wholeimage.score_logged(predict, _items(5), "trufor", log,
                                                  should_stop=should_stop)  # fmt: skip
            return {"n": len(recs), "stats": stats}

        blog = {}
        kw = dict(out_dir=tmp_path, log=blog, t0=0, cu_cap=9.0, clock=clock.time)
        return phasec.run_block("p3b", 0.1, block, **kw), blog

    out, blog = session(3)  # session 1 stops by the time limit after 3 images
    assert out is None
    assert blog["blocks"]["p3b"]["status"] == "stopped"
    out, blog = session(99)  # session 2 resumes: 2 more images in 4 s
    assert out["stats"]["images"] == 5
    assert out["stats"]["images_this_session"] == 2
    assert out["stats"]["seconds"] == 4.0
    assert out["_block"]["images_per_s"] == 0.5  # 2 / 4 s, not 5 / 4 s = 1.25
    assert out["_block"]["images"] == 2
    assert out["_block"]["resumed"] is True
    assert blog["blocks"]["p3b"] == {"status": "done", "minutes": 0.07, "images_per_s": 0.5,
                                     "resumed": True}  # fmt: skip
    (tmp_path / "block_p3b.json").unlink()
    out, _ = session(99)  # session 3: every image already in the log, none scored now
    assert out["stats"]["images_this_session"] == 0
    assert out["_block"]["images_per_s"] == phasec.NOT_MEASURED_RESUMED


def test_throughput_recomputes_a_saved_resumed_block():
    # block_t1c_trufor_p3b.json (run 5): 5,999 in the log, 2,011 this session in 1413.4 s; the
    # older code saved 4.24 (5,999 / 1413.4)
    block = {"stats": {"images": 5999, "images_this_session": 2011, "seconds": 1413.4},
             "_block": {"images_per_s": 4.24}}  # fmt: skip
    assert phasec.throughput(block) == {
        "images": 2011,
        "seconds": 1413.4,
        "images_per_s": 1.42,
        "resumed": True,
    }
    fresh = {"stats": {"images": 6000, "images_this_session": 6000, "seconds": 1200.0}}
    assert phasec.throughput(fresh)["resumed"] is False
    assert phasec.throughput(fresh)["images_per_s"] == 5.0
    legacy = {"raw": {"images": 30, "seconds": 10.0}}  # a scorer that cannot resume
    assert phasec.throughput(legacy)["images_per_s"] == 3.0
    for bad in (None, 6000, -1, "2011", True):  # sessions cannot be told apart: never estimated
        stats = {"stats": {"images": 5999, "images_this_session": bad, "seconds": 1413.4}}
        assert phasec.throughput(stats) == {
            "images": 0,
            "seconds": 0.0,
            "images_per_s": phasec.NOT_MEASURED_RESUMED,
            "resumed": True,
        }


def test_downscaled_fits_the_limit_and_maps_back():
    import numpy as np

    from eviground.baselines import budget as B

    seen = {}

    def predict(img):
        seen["shape"] = img.shape
        return {"probs": {"real": 0.5, "generated": 0.0, "edited": 0.5}, "label": "edited",
                "prob_map": np.ones(img.shape[:2], np.float32)}  # fmt: skip

    run = B.downscaled(predict, max_pixels=100)
    out = run(np.zeros((40, 60, 3), np.uint8))
    assert seen["shape"][0] * seen["shape"][1] <= 100
    assert seen["shape"][0] % 2 == 0
    assert seen["shape"][1] % 2 == 0
    assert out["prob_map"].shape == (40, 60)
    assert 0 < out["scale"] < 1
    assert run(np.zeros((5, 5, 3), np.uint8))["scale"] == 1.0
