"""Notebook 29 (manuscript figures): style, gate, selection rules and every figure on fake data."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from eviground import plot_style as style
from reporting import figfake as ff
from reporting import figinputs, figrecompute, figselect, registry
from reporting import msfigures as mf
from reporting import phase_c_stats as pcs

matplotlib = pytest.importorskip("matplotlib")


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def test_style_widths_and_vector_fonts():
    style.apply_style()
    assert style.WIDTH_MM == {"single": 84, "double": 174}
    assert math.isclose(style.figsize("single", 50)[0], 84 / 25.4)
    assert matplotlib.rcParams["pdf.fonttype"] == 42
    assert set(style.MODEL_COLOURS) >= {"detection", "unified", "NPR", "AIDE", "probe"}


def test_save_writes_pdf_and_preview(tmp_path):
    import matplotlib.pyplot as plt

    fig, _ = plt.subplots()
    png = style.save(fig, tmp_path / "f.pdf", tmp_path / "previews")
    assert (tmp_path / "f.pdf").read_bytes()[:4] == b"%PDF"
    assert png == tmp_path / "previews/f.png"


def test_half_up_and_per_generator_unchanged():
    assert mf.half_up(0.4725, 3) == 0.473
    assert mf.half_up(0.55915, 4) == 0.5592
    values = mf.per_generator_values(ff.gate())
    assert mf.check_per_generator(values) == []
    values["raw"]["adm"] = 0.5601
    assert mf.check_per_generator(values) == ["raw adm: 0.5601 != 0.5592"]


def test_per_generator_check_accepts_exact_halves_printed_by_float_formatting():
    values = mf.per_generator_values(ff.gate())
    values["raw"].update(biggan=567 / 800, wukong=785 / 800)  # 0.70875, 0.98125: the 21 Dec STOP
    assert mf.check_per_generator(values) == []
    values["raw"]["biggan"] = 0.70876  # prints 0.7088 under any rule
    assert mf.check_per_generator(values) == ["raw biggan: 0.7088 != 0.7087"]


def test_per_generator_caption_numbers_are_the_gate_values():
    _, caps = mf.fig_per_generator(ff.gate(), "runs/x.json", "a" * 64)
    got = {c["metric"]: c["value"] for c in caps}
    assert got["acc_raw_adm"] == 0.5592
    assert got["generated_called_generated_adm"] == 0.122
    assert {c["sha256"] for c in caps} == {"a" * 64}
    assert {c["table"] for c in caps} == {"figures"}
    assert "generated_called_generated_sd14" not in got  # only the five weakest


def test_rows_stop_on_missing_or_pending():
    rows = mf.Rows([ff._r("t", "a", "m", registry.pending("x.json"))], "t")
    with pytest.raises(mf.Stop):
        rows.get("a", "m")
    with pytest.raises(mf.Stop):
        rows.get("b", "m")


def test_robustness_aide_gap_is_not_a_point():
    ours, base = ff.p5_rows()
    fig, caps = mf.fig_robustness(ours, base)
    resize = fig.axes[2]
    aide = [ln for ln in resize.get_lines() if ln.get_label() == "AIDE"][0]
    xs = [lab.get_text() for lab in resize.get_xticklabels()]
    assert math.isnan(aide.get_ydata()[xs.index("0.5")])
    assert sum(not math.isnan(y) for y in aide.get_ydata()) == len(xs) - 1
    assert any(c["metric"] == "det_acc_resize_clean" for c in caps)


def test_ablation_panels_and_holm_only_for_families():
    fig, caps = mf.fig_ablation(*ff.ablation_rows())
    assert len(fig.axes) == 5 + 3 + 2
    labels = [a.get_xlabel() for a in fig.axes]
    assert all("Holm" in x for x in labels[:8])
    assert all("descriptive" in x for x in labels[8:])
    assert "real" in labels[0]
    assert "< 0.0001" in labels[0]


def test_hallucination_uses_holm_sets_and_stops_on_other_n():
    ab2, ab5, ab4 = ff.ablation_rows()
    rows, parts = ff.ablation5_per_image()
    _, caps = mf.fig_hallucination(ab5, rows, "c.csv", "b" * 64, parts)
    got = {c["metric"]: c["value"] for c in caps}
    assert got["n_P6"] == 7
    assert got["n_P6_mllm"] == 4  # the flagged u7 is excluded
    bad = [r for r in ab5 if not (r["row"].startswith("no_verifier") and r["metric"] == "n")]
    bad.append(ff._r("ab5", "no_verifier on P6 (Holm family)", "n", 8))
    with pytest.raises(mf.Stop):
        mf.fig_hallucination(bad, rows, "c.csv", "b" * 64, parts)


def test_confusion_detection_is_two_by_two():
    det = [(r["label"], r["label_pred"]) for r in ff.p1_csv(1, ("detection",))]
    uni = [(r["label"], r["label_pred"]) for r in ff.p1_csv(2, ("unified",))]
    uni += [("edited", r["label_pred"]) for r in ff.rescore_p2()]
    src = {k: ("s", "h") for k in ("det", "uni", "p3b")}
    fig, caps = mf.fig_confusion(det, uni, ff.p3b_rows(), src)
    assert fig.axes[0].images[0].get_array().shape == (2, 2)
    assert fig.axes[1].images[0].get_array().shape == (3, 3)
    assert sum(
        c["value"] for c in caps if c["metric"].startswith("det_") and "->" in c["metric"]
    ) == len(det)
    with pytest.raises(mf.Stop):
        mf.confusion([("edited", "real")], ("real", "generated"))


def test_localization_pooled_ci_and_fixed_bins():
    rows = ff.rescore_p2()
    _, caps = mf.fig_localization(rows, None, 0.2, ("a", "b"), ("c", "d"))
    got = {c["metric"]: c["value"] for c in caps}
    tp, fp, fn = (sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn"))
    assert math.isclose(got["iou_all_estimate"], tp / (tp + fp + fn))
    assert mf.share_bin(0.05) == "0.05–0.1"
    assert mf.share_bin(1.0) == "0.4–1"


def test_ranking_and_faithfulness_draw():
    models = {
        "detection": [
            pcs.p1_rows(ff.p1_csv(s, ("detection",)), "detection", "raw") for s in (1, 2, 3)
        ],
        "unified": [pcs.p1_rows(ff.p1_csv(4, ("unified",)), "unified", "raw")],
    }
    _, caps = mf.fig_ranking(models, ff.det_block(), ("b.json", "c" * 64))
    assert [c["value"] for c in caps if c["metric"].startswith("weak_")] == list(mf.GENERATORS[:5])
    fpr, tpr = mf.roc(np.array([0.9, 0.1]), np.array([True, False]))
    assert list(fpr) == [0, 0, 1]
    assert list(tpr) == [0, 1, 1]
    grid = {"decoder": [[np.zeros((4, 4))] * 2 for _ in range(5)]}
    names = ("trained", "heads", "fusion", "trace", "semantic_lora")
    fig, _ = mf.fig_faithfulness(ff.faith_rows(), ff.token(), ("t", "h"), grid, names, "CPU bf16")
    assert any(
        "CPU bf16" in t.get_text() and "CP5's record unchanged" in t.get_text() for t in fig.texts
    )


def test_selection_is_seeded_and_shows_a_failure():
    rows = ff.rescore_p2()
    a, b = figselect.p2_examples(rows)["chosen"], figselect.p2_examples(rows)["chosen"]
    assert a == b
    assert len(a) == 6
    assert [x["tertile"] for x in a[:3]] == list(figselect.TERTILES)
    with pytest.raises(AssertionError, match="STOP"):
        figselect.p2_examples(rows[:2])
    labels = {"a": "edited", "b": "edited", "c": "real", "d": "edited"}
    pick = figselect.randomization_examples(labels, labels, flagged=["d"])
    assert pick == ["a", "b"]


def test_manifest_direct_and_chained(tmp_path):
    f, g = tmp_path / "f.json", tmp_path / "g.csv"
    f.write_text("{}")
    g.write_text("x\n")
    sha_f, sha_g = figinputs.sha256_file(f), figinputs.sha256_file(g)
    m = figinputs.Manifest(tmp_path, f"Files: f.json sha {sha_f}")
    m.direct_file("f", f)
    m.chained_file("g", g, sha_g, "f")
    with pytest.raises(figinputs.Stop):
        m.chained_file("g2", g, "0" * 64, "f")
    g.write_text("tampered\n")
    with pytest.raises(figinputs.Stop):
        m.direct_file("g3", g)
    with pytest.raises(figinputs.Stop):
        figinputs.render_args("no header")
    out = m.write(tmp_path / "manifest.json", chosen=["u1"])
    assert '"recorded_in": "f -> v1.0-results:docs/RESULTS.md"' in out.read_text()


def test_count_mismatches_is_exact():
    saved = {"u": {"tp": "5", "fp": "1", "fn": "0"}}
    assert figrecompute.count_mismatches([{"uid": "u", "tp": 5, "fp": 1, "fn": 0}], saved) == {}
    got = figrecompute.count_mismatches([{"uid": "u", "tp": 5, "fp": 2, "fn": 0}], saved)
    assert got == {"u": {"fp": (2, 1)}}


def test_cu_guard_stops_per_item():
    from reporting import figrecompute

    now = [0.0]
    guard = figrecompute.cu_guard(10.0, 0.3, lambda: now[0])
    items = figrecompute.guarded(range(5), guard)
    assert next(items) == 0
    now[0] = 6.0
    assert next(items) == 1
    now[0] = 12.0
    with pytest.raises(AssertionError, match="0.3 CU cap"):
        next(items)
    figrecompute.cu_guard(None, 0.3, lambda: 1e12)()  # the CPU pass never stops


def _walk_rows():
    rows = ff.rescore_p2()
    assert {r["base_type"] for r in rows} == {"ai", "real"}
    return rows


def test_walk_takes_first_cleared_real_image_and_records_visits():
    rows = _walk_rows()
    plain = figselect.p2_examples(rows)
    seen = []

    def clear(uid):
        seen.append(uid)
        return {"uid": uid, "ok": len(seen) % 2 == 0}  # every second candidate clears

    sel = figselect.p2_examples(rows, clear=clear)
    real = [c for c in sel["chosen"] if c["base_type"] == "real"]
    assert len(real) == 3
    assert not sel["fallbacks"]
    assert [v["uid"] for v in sel["visits"]] == seen  # every visit recorded, in order
    assert all(v["rank"] in (0, 1) for v in sel["visits"])
    ai = [c for c in sel["chosen"] if c["base_type"] == "ai"]
    assert ai == [c for c in plain["chosen"] if c["base_type"] == "ai"]  # AI-base never checked
    assert not any(u in {c["uid"] for c in ai} for u in seen)


def test_walk_is_iou_blind_inside_a_tertile():
    rows = _walk_rows()
    calls = []
    sel = figselect.p2_examples(rows, clear=lambda u: calls.append(u) or {"ok": False})
    calls_a = list(calls)
    calls.clear()
    # change IoU values without moving any image out of its tertile: same walk order
    moved = []
    for r in rows:
        x = figselect.iou(r)
        r2 = dict(r)
        if x is not None and r["base_type"] == "real":
            t = next(k for k, v in sel["tertiles"].items() if r["uid"] in v)
            lo, hi = {"failure": (1, 2), "middle": (3, 4), "good": (5, 6)}[t.split("/")[1]]
            r2.update(tp=lo + (hash(r["uid"]) % 2), fp=10 - lo, fn=0, gt_pixels=1)
        moved.append(r2)
    sel2 = figselect.p2_examples(moved, clear=lambda u: calls.append(u) or {"ok": False})
    assert sel2["tertiles"] == sel["tertiles"]
    assert calls == calls_a


def test_walk_falls_back_to_an_extra_ai_draw():
    rows = _walk_rows()
    sel = figselect.p2_examples(rows, clear=lambda u: {"uid": u, "ok": False})
    assert sel["fallbacks"] == list(figselect.TERTILES)
    assert all(c["base_type"] == "ai" for c in sel["chosen"])
    assert [c.get("fallback", False) for c in sel["chosen"]] == [False] * 3 + [True] * 3
    assert len({c["uid"] for c in sel["chosen"]}) == 6
    sizes = figselect.pool_sizes(sel["tertiles"], [])
    assert all(v["after"] == 0 and v["before"] > 0 for v in sizes.values())


def test_licence_allow_list_excludes_no_derivatives():
    from reporting import figlicence as fl

    assert fl.allows_derivatives("Attribution License")
    assert fl.allows_derivatives("No known copyright restrictions")
    assert not fl.allows_derivatives("Attribution-NoDerivs License")
    assert not fl.allows_derivatives("Attribution-NonCommercial-NoDerivs License")
    assert not fl.allows_derivatives("something else")
    assert (
        fl.photo_id("http://farm4.staticflickr.com/3153/2970773875_164f0c0b83_z.jpg")
        == "2970773875"
    )
    assert fl.short_url("2970773875").startswith("https://flic.kr/p/")
    assert fl.short_url("57") == "https://flic.kr/p/Z"
    assert fl.short_url("58") == "https://flic.kr/p/21"


def test_clear_order_and_oembed_statuses():
    from reporting import figlicence as fl

    names = {4: "Attribution License", 6: "Attribution-NoDerivs License"}
    url = "http://farm1.staticflickr.com/1/{}_ab_z.jpg"
    images = {
        1: {"license": 4, "flickr_url": url.format(11)},
        2: {"license": 6, "flickr_url": url.format(22)},
    }
    matches = {
        "a": {"verdict": "unique", "coco_id": 1},
        "b": {"verdict": "unique", "coco_id": 2},
        "c": {"verdict": "ambiguous", "coco_id": None},
    }
    asked = []

    def author(pid):
        asked.append(pid)
        return {"status": "ok", "author": "A. Person", "web_page": "https://flickr.com/x"}

    clear = fl.make_clear(matches, images, names, author)
    ra, rb, rc = clear("a"), clear("b"), clear("c")
    assert ra["ok"]
    assert ra["licence_short"] == "CC BY 2.0"
    assert not rb["ok"]
    assert rb["oembed"] == "not queried"
    assert not rc["ok"]
    assert rc["match"] == "ambiguous"
    assert asked == ["11"]  # oEmbed only for the candidate that passed (1) and (2)
    assert "A. Person" in fl.attribution(ra)

    def fetch(code, body=b"", exc=None):
        def f(_url):
            if exc:
                raise exc
            return code, body

        return f

    assert fl.oembed_author("1", fetch(404))["status"] == "not_found"
    assert fl.oembed_author("1", fetch(0, exc=TimeoutError()))["status"] == "timeout"
    assert fl.oembed_author("1", fetch(500))["status"] == "error"
    assert fl.oembed_author("1", fetch(200, b'{"author_name": ""}'))["status"] == "no_author"
    ok = fl.oembed_author("1", fetch(200, b'{"author_name": "B", "license": "x"}'))
    assert ok["status"] == "ok"
    assert ok["author"] == "B"
    slept, now = [], [0.0]
    lim = fl.RateLimit(1.0, clock=lambda: now[0], sleep=slept.append)
    lim.wait()
    now[0] = 0.25
    lim.wait()
    assert slept == [0.75]


def test_matcher_unique_ambiguous_and_too_few_unedited():
    from reporting import cocomatch as cm

    rng = np.random.default_rng(0)

    # smooth random "photos" of different shapes
    def photo(h, w):
        base = rng.integers(0, 255, (h // 16 + 1, w // 16 + 1, 3)).astype(np.uint8)
        return np.kron(base, np.ones((16, 16, 1), np.uint8))[:h, :w]

    photos = {i: photo(480 + 16 * (i % 3), 640) for i in range(1, 30)}
    bank = cm.Bank.from_images(photos.items())
    from PIL import Image

    def diffseg(img, size=256):  # the paper's crop + resize (smaller here), then an edit
        sq = cm.centre_square(img)
        out = np.asarray(Image.fromarray(sq).resize((size, size), Image.BICUBIC)).copy()
        edit = np.zeros((size, size), bool)
        edit[40:120, 60:160] = True
        out[edit] = rng.integers(0, 255, (int(edit.sum()), 3))
        return out, edit

    img, edit = diffseg(photos[7])
    got = cm.match(img, edit, bank)
    assert got["verdict"] == "unique", got
    assert got["coco_id"] == 7
    dup = cm.Bank(
        list(bank.ids) + [999],
        np.concatenate([bank.fine, bank.fine[6:7]]),
        np.concatenate([bank.coarse, bank.coarse[6:7]]),
    )
    assert cm.match(img, edit, dup)["verdict"] == "ambiguous"
    other, edit2 = diffseg(photo(480, 640))
    assert cm.match(other, edit2, bank)["verdict"] == "no_match"
    assert cm.match(img, np.ones_like(edit), bank)["verdict"] == "too_few_unedited"
    assert cm.counts({"x": got})["unique"] == 1
    pair = cm.side_by_side(photos[7], img, edit)
    assert pair.shape == (256, 520, 3)


def test_examples_need_attribution_for_real_base():
    img = np.zeros((8, 8, 3), np.uint8)
    m = np.zeros((8, 8), bool)
    m[2:5, 2:5] = True
    arrays = {"r": {"image": img, "mask": m, "pred": m}}
    chosen = [{"uid": "r", "base_type": "real", "tertile": "good", "iou": 1.0}]
    with pytest.raises(AssertionError, match="no attribution"):
        mf.fig_examples(chosen, arrays, {"r": "CPU"}, "x", ("s", "h"))
    _, caps = mf.fig_examples(
        chosen, arrays, {"r": "CPU"}, "x", ("s", "h"), per_image={"r": "Photo: A"}
    )
    assert any(c["metric"] == "attribution_0" and c["value"] == "Photo: A" for c in caps)


def test_examples_without_prediction_columns():
    img = np.zeros((8, 8, 3), np.uint8)
    m = np.zeros((8, 8), bool)
    m[2:5, 2:5] = True
    chosen = [{"uid": "a", "base_type": "ai", "tertile": "good", "iou": 0.5}]
    fig, caps = mf.fig_examples(
        chosen, {"a": {"image": img, "mask": m}}, {}, "x", ("s", "h"), no_pred=True
    )
    assert len(fig.axes) == 2
    metrics = {c["metric"] for c in caps}
    assert "no_prediction" in metrics
    assert not any(k.startswith("hardware_") for k in metrics)


def _l4_world(tmp_path):
    """A CPU gate manifest, saved counts and arrays for two images (the light L4 path's view)."""
    inputs = {
        n: {"path": "-", "sha256": n[0] * 64, "recorded_in": "t"} for n in figrecompute.L4_INPUTS
    }
    chosen = {"p2": [{"uid": "a", "iou": 0.5, "r": (0.0, 1.0)}, {"uid": "b", "iou": 0.7}],
              "randomization": ["p"]}  # fmt: skip
    man = tmp_path / "figures_manifest.json"
    man.write_text(json.dumps({"tag": figinputs.TAG, "tag_commit": figinputs.TAG_COMMIT,
                                         "inputs": inputs, "chosen": chosen}))  # fmt: skip
    m = np.zeros((6, 6), bool)
    m[1:3, 1:3] = True
    arrays = {u: {"image": np.zeros((6, 6, 3), np.uint8), "mask": m, "pred": m} for u in "ab"}
    saved = {u: {"tp": 4, "fp": 0, "fn": 0} for u in "ab"}
    rows = [{"uid": u, "tp": 4, "fp": 0, "fn": 0} for u in "ab"]
    maps = {"decoder": [np.zeros((1, 2, 2)), np.ones((1, 2, 2))]}
    state, cpu_masks = tmp_path / "state.json", tmp_path / "cpu.npz"
    state.write_text("{}")
    np.savez_compressed(cpu_masks, **{"a::image": arrays["a"]["image"], "a::mask": m, "a::pred": m})
    kw = {
        "hw": "NVIDIA L4 bf16",
        "cpu_hardware": {},
        "cpu_files": {"state": state, "masks": cpu_masks},
        "out": {"p2_masks": tmp_path / "l4.npz", "randomization_maps": tmp_path / "maps.npz"},
        "extra": {"stopped": None},
    }
    return man, inputs, chosen, arrays, saved, rows, maps, kw


def _files(kw):
    return {**kw["out"], "cpu_masks": kw["cpu_files"]["masks"]}


def test_light_gate_passes_and_stops_on_a_changed_input(tmp_path):
    man, inputs, chosen, *_ = _l4_world(tmp_path)
    gate = figrecompute.light_gate(man, inputs)
    assert gate["figures_manifest"]["sha256"] == figinputs.sha256_file(man)
    assert gate["chosen"] == json.loads(man.read_text())["chosen"]
    changed = {**inputs, "p2_tar": {"sha256": "f" * 64}}
    with pytest.raises(figinputs.Stop, match="p2_tar"):
        figrecompute.light_gate(man, changed)


def test_l4_record_read_back_and_fallback(tmp_path):
    man, inputs, chosen, arrays, saved, rows, maps, kw = _l4_world(tmp_path)
    gate = figrecompute.light_gate(man, inputs)
    rec_file = tmp_path / "l4.json"
    files = _files(kw)
    figrecompute.write_l4_record(rec_file, gate, rows, arrays, maps, saved, ["a", "b"], **kw)
    back = figrecompute.read_back(rec_file, inputs, chosen, files)
    assert not back["no_pred"]
    assert back["hardware"] == {"a": "NVIDIA L4 bf16", "b": "NVIDIA L4 bf16"}
    assert [x.tolist() for x in back["maps"]["decoder"]] == [x.tolist() for x in maps["decoder"]]
    # a count still differing on the L4: its CPU prediction is not used either (the fallback)
    off = {**saved, "a": {"tp": 5, "fp": 0, "fn": 0}}
    figrecompute.write_l4_record(rec_file, gate, rows, arrays, maps, off, ["a", "b"], **kw)
    back = figrecompute.read_back(rec_file, inputs, chosen, files)
    assert back["no_pred"]
    assert "pred" not in back["arrays"]["a"]
    with pytest.raises(AssertionError, match="STOP: 1 image"):
        figrecompute.stop_on_mismatch(back["mismatch"], "NVIDIA L4 bf16", "x")


def test_read_back_stops_on_changed_file_images_or_stopped_run(tmp_path):
    man, inputs, chosen, arrays, saved, rows, maps, kw = _l4_world(tmp_path)
    gate = figrecompute.light_gate(man, inputs)
    rec_file = tmp_path / "l4.json"
    files = _files(kw)
    figrecompute.write_l4_record(rec_file, gate, rows, arrays, maps, saved, ["a", "b"], **kw)
    with pytest.raises(figinputs.Stop, match="images differ"):
        figrecompute.read_back(rec_file, inputs, {**chosen, "randomization": ["q"]}, files)
    with pytest.raises(figinputs.Stop, match="rescore_p2_s42"):
        figrecompute.read_back(
            rec_file, {**inputs, "rescore_p2_s42": {"sha256": "0"}}, chosen, files
        )
    with (tmp_path / "maps.npz").open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(figinputs.Stop, match="SHA-256 differs"):
        figrecompute.read_back(rec_file, inputs, chosen, files)
    kw["extra"] = {"stopped": "AssertionError: STOP: the L4 rerun reached its 0.5 CU cap"}
    figrecompute.write_l4_record(rec_file, gate, rows[:1], arrays, None, saved, ["a", "b"], **kw)
    with pytest.raises(figinputs.Stop, match="did not finish"):
        figrecompute.read_back(rec_file, inputs, chosen, files)


def test_p2_each_keeps_images_scored_before_the_cap(monkeypatch):
    monkeypatch.setattr(
        figrecompute, "p2_pass", lambda _p, items, _d, _a: ([{"uid": items[0]}], {})
    )
    now = [0.0]
    guard = figrecompute.cu_guard(1.5, 0.5, lambda: now[0])
    got = []
    with pytest.raises(AssertionError, match="0.5 CU cap"):
        for recs, _ in figrecompute.p2_each(None, ["a", "b", "c"], None, None, guard):
            got += recs
            now[0] += 1.0
    assert got == [{"uid": "a"}, {"uid": "b"}]
