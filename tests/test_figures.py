"""Notebook 29 (manuscript figures): style, gate, selection rules and every figure on fake data."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from eviground import plot_style as style
from reporting import figfake as ff
from reporting import figinputs, figlint, figrecompute, figselect, registry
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


def test_per_generator_is_mean_and_sd_over_three_seeds():
    seed_rows = {s: ff.p1_csv(s, ("detection",)) for s in mf.SEEDS}
    _, caps = mf.fig_per_generator(seed_rows, "runs/x.csv", "a" * 64)
    got = {c["metric"]: c["value"] for c in caps}
    g = mf.GENERATORS[0]
    per = []
    for s in mf.SEEDS:
        d = pcs.p1_rows(seed_rows[s], "detection", "raw")
        per.append(float(d["correct"][d["generator"] == g].mean()))
    assert math.isclose(got[f"raw_{g}_mean"], float(np.mean(per)), abs_tol=1e-4)
    assert math.isclose(got[f"raw_{g}_sd"], float(np.std(per, ddof=1)), abs_tol=1e-4)
    assert {c["sha256"] for c in caps} == {"a" * 64}
    assert {c["table"] for c in caps} == {"figures"}
    with pytest.raises(mf.Stop):  # a seed without one generator STOPs
        mf.fig_per_generator({**seed_rows, 42: [r for r in seed_rows[42] if r["generator"] != g]},
                             "x", "a" * 64)  # fmt: skip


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
    assert resize.get_xlabel() == "Resize factor"
    xs = [lab.get_text() for lab in resize.get_xticklabels()]
    aide = [ln for ln in resize.get_lines() if ln.get_color() == style.MODEL_COLOURS["AIDE"]]
    drawn = {float(x) for ln in aide for x in ln.get_xdata()}
    assert aide
    assert resize.get_xticks()[xs.index("0.5")] not in drawn  # the gap: no point
    assert len(drawn) == len(xs) - 1
    assert any(t.get_text() == "n/c" for t in resize.texts)
    got = {c["metric"] for c in caps}
    assert {"det_acc_resize_clean", "gap_AIDE_resize_0.5"} <= got


def test_ablation_panels_and_holm_only_for_families():
    fig, caps = mf.fig_ablation(*ff.ablation_rows())
    assert len(fig.axes) == 5 + 3 + 2
    labels = [a.get_xlabel() for a in fig.axes]
    assert all("Holm" in x for x in labels[:8])
    assert all("descriptive" in x for x in labels[8:])
    assert "real" in labels[0]
    assert "Holm p < 0.001" in labels[0]  # no draw crossed 0: bound 5 x 2/B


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
    assert fig.axes[0].collections[0].get_array().shape == (2, 2)  # seaborn heatmap
    assert fig.axes[1].collections[0].get_array().shape == (3, 3)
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
    _, caps = mf.fig_faithfulness(ff.faith_rows(), ff.token(), ("t", "h"), grid, names, "CPU bf16")
    note = {c["metric"]: str(c["value"]) for c in caps}["grid_note"]
    assert "CPU bf16" in note
    assert "CP5's record unchanged" in note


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
            r2.update(tp=lo + (hash(r["uid"]) % 2), fp=10 - lo, fn=0)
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


def test_examples_have_no_image_only_mode():
    """22 Dec 2026: under the pre-declared fallback the figure is left out, never drawn as image +
    ground truth only."""
    import inspect

    assert "no_pred" not in inspect.signature(mf.fig_examples).parameters
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "tools" / "notebooks" / "make_nb29.py").read_text()
    assert "if NO_PRED:" in src
    assert "NOT_DRAWN['localization_examples']" in src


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


def test_walk_skips_images_outside_the_edited_share_range():
    rows = _walk_rows()
    tiny = next(r for r in rows if r["base_type"] == "real")
    tiny["gt_pixels"], tiny["fn"] = "10", str(10 - int(tiny["tp"]) if int(tiny["tp"]) < 10 else 0)
    tiny["tp"] = str(min(int(tiny["tp"]), 10))
    seen = []
    sel = figselect.p2_examples(rows, clear=lambda u: seen.append(u) or {"uid": u, "ok": True})
    assert tiny["uid"] not in seen  # never sent to the licence check
    assert tiny["uid"] not in {c["uid"] for c in sel["chosen"]}
    lo, hi = figselect.SHARE_RANGE
    assert all(lo <= c["edited_share"] <= hi for c in sel["chosen"])
    assert sel["share_rule"] == [lo, hi]
    skipped = [v for v in sel["visits"] if v.get("reason") == figselect.SHARE_SKIP]
    assert all(not v["ok"] for v in skipped)


def test_cached_clear_reuses_recorded_clearances_and_stops_on_new_ones():
    visits = [
        {"tertile": "real/good", "rank": 0, "uid": "a", "match": "unique", "ok": True},
        {"tertile": "real/good", "rank": 1, "uid": "b", "ok": False,
         "reason": figselect.SHARE_SKIP},
    ]  # fmt: skip
    clear = figselect.cached_clear(visits)
    assert clear("a") == {"uid": "a", "match": "unique", "ok": True}
    for u in ("b", "z"):  # a share skip is no clearance; an unknown image needs the full one
        with pytest.raises(figselect.NeedsClearance):
            clear(u)


def test_read_back_loads_unscored_images_without_prediction(tmp_path):
    man, inputs, chosen, arrays, saved, rows, maps, kw = _l4_world(tmp_path)
    gate = figrecompute.light_gate(man, inputs)
    rec_file = tmp_path / "l4.json"
    figrecompute.write_l4_record(rec_file, gate, rows, arrays, maps, saved, ["a", "b"], **kw)
    now = {**chosen, "p2": [*chosen["p2"], {"uid": "c", "iou": 0.2}]}
    asked = []

    def load(uids):
        asked.extend(uids)
        return {u: {"image": np.ones((6, 6, 3), np.uint8), "mask": np.ones((6, 6), bool)}
                for u in uids}  # fmt: skip

    back = figrecompute.read_back(rec_file, inputs, now, _files(kw), load=load)
    assert asked == ["c"]
    assert back["hardware"]["c"] == figrecompute.IMAGE_ONLY
    assert back["no_pred"]
    assert "pred" not in back["arrays"]["c"]
    files = _files(kw)
    with pytest.raises(figinputs.Stop):  # without load, other P2 images still STOP
        figrecompute.read_back(rec_file, inputs, now, files)


def test_example_records_check_mask_share_and_shape():
    m = np.zeros((10, 10), bool)
    m[:2, :5] = True  # share 0.1
    arrays = {"u": {"image": np.zeros((10, 10, 3), np.uint8), "mask": m}}
    rec = figrecompute.example_records([{"uid": "u", "edited_share": 0.1}], arrays)
    assert rec[0]["edited_share"] == 0.1
    assert rec[0]["image_shape"] == [10, 10, 3]
    assert len(rec[0]["image_sha256"]) == 64
    with pytest.raises(figinputs.Stop, match="not the counts"):
        figrecompute.example_records([{"uid": "u", "edited_share": 0.2}], arrays)
    bad = {"u": {"image": np.zeros((10, 9, 3), np.uint8), "mask": m}}
    with pytest.raises(figinputs.Stop, match="differ"):
        figrecompute.example_records([{"uid": "u", "edited_share": 0.1}], bad)


def _lint_fig(**kw):
    import matplotlib.pyplot as plt

    from reporting import figlint

    fig, a = plt.subplots(figsize=style.figsize("single", 50))
    a.plot([0, 1], [0, 1], color=kw.get("colour", style.MODEL_COLOURS["detection"]),
           label=kw.get("label", "EviGround (detection)"))  # fmt: skip
    a.set_xlabel(kw.get("xlabel", "Threshold"))
    a.set_ylabel("Accuracy")
    a.legend(fontsize=kw.get("size", 7.3))
    a.text(-0.2, 1.05, kw.get("letter", "(a)"), transform=a.transAxes)
    out = figlint.lint(fig, "a")
    plt.close(fig)
    return out


def test_figlint_passes_a_clean_figure_and_catches_each_problem():
    assert _lint_fig() == []
    assert any("snake" in p or "_" in p for p in _lint_fig(xlabel="edited_share"))
    assert any("iou" in p for p in _lint_fig(xlabel="pooled iou"))
    assert any("label" in p for p in _lint_fig(xlabel=""))
    assert any("pt" in p for p in _lint_fig(size=4))
    assert any("colour" in p for p in _lint_fig(colour="#ff00ff"))
    assert any("letter" in p or "(b)" in p for p in _lint_fig(letter="(b)"))


def test_grid_uses_cp5_max_normalised_maps_on_one_0_1_scale():
    grid = {"decoder": [[np.full((4, 4), 0.2 + 0.1 * k)] * 2 for k in range(5)]}
    names = ("trained", "heads", "fusion", "trace", "semantic_lora")
    fig, caps = mf.fig_faithfulness(ff.faith_rows(), ff.token(), ("t", "h"), grid, names, "CPU")
    clims = {im.get_clim() for a in fig.axes for im in a.images if im.get_cmap().name == "magma"}
    assert clims == {(0.0, 1.0)}
    note = {c["metric"]: str(c["value"]) for c in caps}["grid_note"]
    assert "divided by its own maximum" in note


def test_examples_mark_an_image_that_was_not_rescored():
    img = np.zeros((8, 8, 3), np.uint8)
    m = np.zeros((8, 8), bool)
    m[2:5, 2:5] = True
    chosen = [{"uid": "a", "base_type": "ai", "tertile": "good", "iou": 0.5},
              {"uid": "b", "base_type": "ai", "tertile": "failure", "iou": 0.1}]  # fmt: skip
    arrays = {u: {"image": img, "mask": m, "pred": m} for u in "ab"}
    hw = {"a": "NVIDIA L4 bf16", "b": figrecompute.IMAGE_ONLY}
    _, caps = mf.fig_examples(chosen, arrays, hw, "x", ("s", "h"))
    got = {c["metric"]: c["value"] for c in caps}
    assert got["not_rescored_1"] == mf.UNSCORED_NOTE
    assert "not_rescored_0" not in got


# --- 22 Dec nb29 run: three figures stopped on the lint with the real label lengths and counts.
# These inputs carry the real shapes (n = 1,474 / 486, five share bins with 2,434 images, two
# editors, an UNINFORMATIVE verdict), so the layout is checked at the size the run draws.


def _real_shaped_ablation():
    ab2, ab5, ab4 = ff.ablation_rows()
    for r in ab5:
        if r["metric"] == "n":
            r["value"] = 486 if "image_shown" in r["row"] else 1474
    return mf.fig_ablation(ab2, ab5, ab4)


def _real_shaped_localization():
    rows = []
    for count, share in zip((98, 159, 401, 851, 925), (0.03, 0.07, 0.15, 0.3, 0.6), strict=True):
        for _ in range(count):
            gt = int(65536 * share)
            i = len(rows)
            rows.append(
                {
                    "uid": f"p2/{i}",
                    "base_type": ("real", "ai")[i % 2],
                    "label_pred": "edited",
                    "tp": str(gt // 2),
                    "fp": "300",
                    "fn": str(gt - gt // 2),
                    "tn": "0",
                    "pixels": "65536",
                    "gt_pixels": str(gt),
                }
            )
    editors = {r["uid"]: (("Glide",), ("Kolors",))[k % 2] for k, r in enumerate(rows)}
    return mf.fig_localization(rows, editors, 0.2, ("a", "b"), ("c", "d"))


def _real_shaped_faithfulness():
    rows = ff.faith_rows()
    for r in rows:
        if r["metric"] == "token_deletion_verdict":
            r["value"] = "UNINFORMATIVE" if "sidset" in r["row"] else "PASS"
    grid = {"decoder": [[np.random.default_rng(i).random((32, 32))] * 2 for i in range(5)]}
    names = ("trained", "heads", "fusion", "trace", "semantic_lora")
    masks = [np.ones((32, 32)), np.random.default_rng(9).random((32, 32)) > 0.5]
    return mf.fig_faithfulness(
        rows, ff.token(), ("t", "h"), grid, names, "CPU bf16", masks=masks, uids=REAL_GRID_UIDS
    )


REAL_GRID_UIDS = (  # the 22 Dec run's two randomization images (manifest, chosen.randomization)
    "BR-Gen/Forged/LaMa/Background/COCO/000000392985_background.png",
    "sidset/validation/tampered/images/tampered_01660.jpg",
)


@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("ablation", _real_shaped_ablation),
        ("localization", _real_shaped_localization),
        ("faithfulness", _real_shaped_faithfulness),
    ],
)
def test_real_shaped_inputs_lint_clean(name, make):
    fig, _ = make()
    assert figlint.lint(fig, mf.FIGURE_PANELS[name]) == []


# Observed share generated per reliability bin as the 22 Dec run drew it (seed 42, five weakest
# generators): the detection curve is near 1 from the fourth bin on.
REAL_RELIABILITY = {
    "detection": (0.33, 0.81, 0.78, 0.94, 0.95, 0.97, 0.99, 0.99, 0.995, 0.995),
    "unified": (0.12, 0.51, 0.60, 0.72, 0.80, 0.86, 0.93, 0.96, 0.98, 0.995),
}


def _real_shaped_reliability():
    models = {}
    for model, shares in REAL_RELIABILITY.items():
        score, fake = [], []
        for b, share in enumerate(shares):
            k = round(200 * share)
            score += [0.05 + 0.1 * b] * 200
            fake += [True] * k + [False] * (200 - k)
        n = len(score)
        models[model] = [{"generator": np.array(["adm"] * n), "score": np.array(score),
                          "fake": np.array(fake)}]  # fmt: skip
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=style.figsize("single", 70))
    mf._reliability_panel(ax, models, ["adm"])
    fig.canvas.draw()
    return fig, ax


def test_reliability_legend_clear_of_the_curves():
    fig, ax = _real_shaped_reliability()
    renderer = fig.canvas.get_renderer()
    assert figlint._legend_over_data(fig, renderer) == []
    ax.legend(loc=mf.UPPER_LEFT)  # where the 22 Dec run had it: over the detection curve
    assert figlint._legend_over_data(fig, renderer)


def test_save_crop_holds_long_axis_labels(tmp_path, monkeypatch):
    """matplotlib 3.10.0 (Colab) left axis-label widths out of the tight crop and cut a long
    right-most x-label; emulated here by forcing that behaviour."""
    import matplotlib.axis as maxis
    from PIL import Image

    orig = maxis.Axis.get_tightbbox
    monkeypatch.setattr(
        maxis.Axis, "get_tightbbox", lambda self, r=None, **k: orig(self, r, for_layout_only=True)
    )
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=style.figsize("double", 50))
    axes[-1].set_xlabel("Gaussian noise σ (0–255 scale), a long right-most label")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    right = axes[-1].xaxis.label.get_window_extent(renderer).x1 / fig.dpi
    left = fig.get_tightbbox(renderer).x0
    assert fig.get_tightbbox(renderer).x1 < right  # the bug: the plain crop cuts the label
    png = style.save(fig, tmp_path / "f.pdf")
    width_in = Image.open(png).size[0] / style.PREVIEW_DPI
    assert width_in >= right - left


def test_share_bin_ticks_in_percent():
    assert [mf.share_pct(mf.share_bin(e)) for e in mf.SHARE_EDGES[:-1]] == [
        "0–5%",
        "5–10%",
        "10–20%",
        "20–40%",
        "40–100%",
    ]


# --- 22 Dec review: grid without dataset photos, pixel clearance, caption notes ----------------


def test_grid_rows_named_and_no_photo():
    fig, caps = _real_shaped_faithfulness()
    got = {c["metric"]: c["value"] for c in caps}
    assert got["grid_row_1"] == "BR-Gen (background regenerated): BR-Gen, COCO 2017 id 392985"
    assert got["grid_row_2"] == "SID-Set tampered: SID-Set tampered_01660"
    assert got["grid_scale"] == mf.GRID_SCALE_NOTE
    assert GRID_SCALE_TEXT == mf.GRID_SCALE_NOTE
    images = [im for ax in fig.axes for im in ax.get_images()]
    assert images
    assert all(np.ndim(im.get_array()) == 2 for im in images)  # masks and maps only
    texts = {t.get_text() for ax in fig.axes for t in ax.texts}
    assert {"BR-Gen\n(background\nregenerated)", "SID-Set\ntampered"} <= texts


GRID_SCALE_TEXT = (
    "each map is scaled to its own maximum; a near-uniform map therefore appears uniformly "
    "bright, which shows that the randomized map has lost its structure."
)


def _photo_fig(gid=None, rgb=True):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    im = ax.imshow(np.zeros((4, 4, 3) if rgb else (4, 4)))
    if gid:
        im.set_gid(gid)
    return fig


def test_pixel_clearance_read_from_the_licence_file():
    cleared = figlint.cleared_datasets()
    assert cleared["diffseg30k"] is True
    assert cleared["brgen"] is False
    assert cleared["sidset"] is False


@pytest.mark.parametrize(
    ("gid", "rgb", "stops"),
    [
        (None, True, True),  # a photo with no dataset tag
        ("pixels:brgen", True, True),  # BR-Gen: licence unknown, never printed
        ("pixels:sidset", True, True),
        ("pixels:nowhere", False, True),  # a dataset not in the table
        ("pixels:diffseg30k", True, False),
        (None, False, False),  # a 2-D mask or map
    ],
)
def test_pixel_lint(gid, rgb, stops):
    problems = figlint._pixels(_photo_fig(gid, rgb), figlint.cleared_datasets())
    assert bool(problems) is stops


def test_robustness_gap_note_has_reason_and_count():
    ours, base = ff.p5_rows()
    _, caps = mf.fig_robustness(ours, base)
    got = {c["metric"]: c["value"] for c in caps}
    note = got["note_gap_AIDE_resize_0.5"]
    assert "40 images" in note
    assert "28 × 37 px" in note
    assert "note_unified" in got
    assert not any(k.startswith("uni_acc_") for k in got)


def test_robustness_draws_unified_genimage_when_scored():
    ours, base = ff.p5_rows()
    det = "detection model, GenImage part, "
    ours = ours + [
        {**r, "row": "unified model, GenImage part, " + r["row"][len(det) :]}
        for r in ours
        if r["row"].startswith(det)
    ]
    fig, caps = mf.fig_robustness(ours, base)
    got = {c["metric"] for c in caps}
    assert "note_unified" not in got
    assert any(k.startswith("uni_acc_") for k in got)
    labels = fig.axes[0].get_legend_handles_labels()[1]
    assert "EviGround (unified), 95% CI band" in labels


def test_verdict_note_from_counts():
    src = {
        "Real": {"wrong_claims": 33, "wrong_on_wrong_verdict": 33},
        "Generated": {"wrong_claims": 172, "wrong_on_wrong_verdict": 172},
    }
    assert "driven by verdict errors" in mf.verdict_note(src)
    assert "Real: 33 of 33" in mf.verdict_note(src)
    src["Real"]["wrong_on_wrong_verdict"] = 30
    assert "driven" not in mf.verdict_note(src)


# --- 22 Dec review: claim flow and the record example (post-hoc inputs) --------------------------


def _cp6(tmp_path):
    from eviground.explain import evidence
    from reporting import claimflow as cf

    _, parts = ff.ablation5_per_image()
    w = ff.cp6_world(tmp_path, parts, ["u7"])
    res = cf.read_reports(w["jsonl"].read_text())
    cr = json.loads((tmp_path / "runs/cp6/cp6_reports_seed42.json").read_text())
    ca = json.loads((tmp_path / "runs/cp6/cp6_analysis_seed42.json").read_text())
    recs = {u: evidence.load_bundle(w["bundles"], u)["evidence"] for u in parts}
    return cf, w, res, cr, ca, recs


def test_reports_reproduce_and_tampering_stops(tmp_path):
    cf, _, res, cr, ca, recs = _cp6(tmp_path)
    got = cf.reproduce(res, cr, ca, recs)
    assert got["rejected"] == got["first_pass_claims"] - got["accepted"]
    assert got["final_failing"] == 0
    for field, delta in (("dropped_claims", 1), ("retries", 1)):
        bad = [dict(r) for r in res]
        bad[0][field] += delta
        with pytest.raises(cf.Stop):
            cf.reproduce(bad, cr, ca, recs)
    bad = [dict(r) for r in res]
    bad[0]["final_report"] = {**bad[0]["final_report"], "verdict": "real"}
    with pytest.raises(cf.Stop):
        cf.reproduce(bad, cr, ca, recs)
    # stored passed / failed lists that a verifier rerun does not give (aggregates unchanged)
    i = next(k for k, r in enumerate(res) if r["first_checks"]["failed"])
    bad = [dict(r) for r in res]
    fc = bad[i]["first_checks"]
    bad[i]["first_checks"] = {
        **fc,
        "passed": [*fc["passed"], fc["failed"][0]["claim"]],
        "failed": fc["failed"][1:],
    }
    with pytest.raises(cf.Stop, match="verifier rerun"):
        cf.reproduce(bad, cr, ca, recs)


def test_claim_split_sums_to_tagged_hr_gt_and_stops_otherwise(tmp_path):
    cf, w, res, _, ca, recs = _cp6(tmp_path)
    split = cf.claim_split(res, w["label"], w["mask"], recs, {"u7"}, ca["hr_gt"]["P6"])
    g = split["groups"]
    first = (
        split["verdict"]["first"]["checkable"]
        + g["accepted"]["checkable"]
        + g["rejected"]["checkable"]
    )
    assert first == ca["hr_gt"]["P6"]["no_verifier"]["checkable_claims"]
    assert (
        g["rejected"]["checkable"] > 0
    )  # the claim citing a missing region is checkable and wrong
    assert g["rejected"]["wrong"] == g["rejected"]["checkable"]
    wrong = {k: dict(v) for k, v in ca["hr_gt"]["P6"].items()}
    wrong["grounded_final"]["wrong_claims"] += 1
    with pytest.raises(cf.Stop):
        cf.claim_split(res, w["label"], w["mask"], recs, {"u7"}, wrong)


def test_record_example_checks_and_draws_lint_clean(tmp_path):
    from eviground.explain import evidence

    cf, w, res, _, _, recs = _cp6(tmp_path)
    pool = cf.record_pool(res, {"u7"})
    assert "u7" not in pool
    uid = figselect.record_example(pool)
    assert uid == figselect.record_example(
        list(reversed(pool))
    )  # the draw does not depend on order
    b = evidence.load_bundle(w["bundles"], uid)
    r = next(x for x in res if x["uid"] == uid)
    json_text = "\n".join(mf.json_panel_text(b["evidence"]))
    marks = cf.record_checks(r, b["evidence"], json_text, "")
    assert any(m["errors"] for m in marks)
    report_text = "\n".join(t for t, _ in mf.report_panel_lines(r, marks))
    cf.record_checks(r, b["evidence"], json_text, report_text)
    with pytest.raises(cf.Stop):  # a number in the JSON panel that the record does not hold
        cf.record_checks(r, b["evidence"], json_text + " 0.123456", "")
    with pytest.raises(cf.Stop):  # a stored check the verifier no longer gives
        bad = {**r, "first_checks": {**r["first_checks"], "failed": []}}
        cf.record_checks(bad, b["evidence"], json_text, "")
    fig, caps = mf.fig_record_example(
        uid, b["evidence"], b["regions"], r, marks, ("s", "h"), (len(pool), 7)
    )
    assert figlint.lint(fig, mf.FIGURE_PANELS["record_example"]) == []
    assert all(
        np.ndim(im.get_array()) == 2 for ax in fig.axes for im in ax.get_images()
    )  # no photo
    got = {c["metric"]: c["value"] for c in caps}
    assert got["pool_no_region"] == 7 - len(pool)


def test_verbatim_text_is_exempt_from_the_wording_check():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    t = ax.text(0, 0, '"locally_edited"')
    assert figlint._wording([t])
    t.set_gid(style.VERBATIM_GID)
    assert figlint._wording([t]) == []


def test_post_hoc_inputs_are_recorded_not_checked(tmp_path):
    from reporting import claimflow as cf

    f = tmp_path / "r.jsonl"
    f.write_text("{}\n")
    man = figinputs.Manifest(tmp_path, "no hashes here")
    with pytest.raises(figinputs.Stop):
        man.direct_file("r", f)
    man.post_hoc_file("r", f, cf.POST_HOC)
    assert man.inputs["r"]["recorded_in"] == cf.POST_HOC
    assert man.inputs["r"]["sha256"] == figinputs.sha256_file(f)
    with pytest.raises(figinputs.Stop):
        man.post_hoc_files("b", tmp_path, [], cf.POST_HOC)


# --- 22 Dec review of #158: E4 check, record display, table accounting ---------------------------


def test_region_anomalies_come_from_the_maps_not_the_area():
    """freq_anomaly and noise_anomaly are ratios of the frequency / noise map inside vs outside
    the region (regions.image_maps); area_pct is the mask's share. A constant frequency map gives
    1.0 at any area, so neither anomaly follows area_pct by construction."""
    from eviground.explain import regions

    rng = np.random.default_rng(0)
    maps = {"freq": np.full((64, 64), 0.5), "resid": np.ones((64, 64))}  # constant maps
    for side in (8, 16, 32):
        m = np.zeros((64, 64), bool)
        m[:side, :side] = True
        st = regions.region_stats(m, np.zeros((64, 64)), np.zeros((64, 64)), maps)
        assert st["area_pct"] == pytest.approx(100 * side * side / 64**2)
        assert st["freq_anomaly"] == pytest.approx(1.0)  # whatever the area
        assert st["noise_anomaly"] == pytest.approx(0.0, abs=1e-6)  # no variance anywhere
    img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    maps = regions.image_maps(img)
    m = np.zeros((64, 64), bool)
    m[8:40, 8:40] = True
    st = regions.region_stats(m, np.zeros((64, 64)), np.zeros((64, 64)), maps)
    assert st["freq_anomaly"] == pytest.approx(maps["freq"][m].mean() / maps["freq"][~m].mean())
    assert st["noise_anomaly"] == pytest.approx(maps["resid"][m].var() / maps["resid"][~m].var())


def test_region_check_recomputes_and_flags(tmp_path):
    from reporting import claimflow as cf

    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    m = np.zeros((64, 64), bool)
    m[8:30, 10:40] = True
    good = {"regions": [{"id": "E1", **cf.recompute_region_stats(img, m)}]}
    assert cf.region_mismatches("u", good, {"E1": m}, img) == []
    bad = {"regions": [{**good["regions"][0], "freq_anomaly": good["regions"][0]["area_pct"]}]}
    got = cf.region_mismatches("u", bad, {"E1": m}, img)
    assert [g["key"] for g in got] == ["freq_anomaly"]
    fixed = cf.corrected_records({"u": bad}, got)
    assert fixed["u"]["regions"][0]["freq_anomaly"] == good["regions"][0]["freq_anomaly"]
    assert cf.region_mismatches("u", good, {"E1": m[:32]}, img)[0]["key"] == "mask"


def test_json_panel_is_valid_json_and_no_id_message():
    rec = {"prediction": {"real": 0.1}, "verdict": "real",
           "global": [{"id": "G1", "type": "branch_reliance", "semantic": 0.5, "trace": 0.5}],
           "regions": [{"id": "E1", "bbox": [1, 2, 3, 4], "area_pct": 9.76}]}  # fmt: skip
    assert json.loads("\n".join(mf.json_panel_text(rec))) == rec
    errs = [
        ("b", "the number 0.019 matches no value of []"),
        ("b", "the number 0.97 matches no value of []"),
    ]
    assert mf._shown_errors(errs) == [("b", mf.NO_ID_TEXT)]
    assert mf._shown_errors([("b", "the number 2 matches no value of ['G1']")])[0][1].startswith(
        "the number"
    )


def test_claim_flow_accounts_for_accepted_then_rewritten(tmp_path):
    cf, w, res, _, ca, recs = _cp6(tmp_path)
    r = next(x for x in res if x["first_checks"]["passed"])
    gone_claim = r["first_checks"]["passed"][0]
    r2 = {**r, "final_report": {**r["final_report"],
          "claims": [c for c in r["final_report"]["claims"] if c != gone_claim]}}  # fmt: skip
    g = cf._groups(r2)
    assert g["accepted_rewritten"] == [gone_claim]
    assert len(g["accepted"]) == len(g["kept"]) + len(g["accepted_rewritten"])
    split = cf.claim_split(res, w["label"], w["mask"], recs, {"u7"}, ca["hr_gt"]["P6"])
    acc, kept, gone = (split["groups"][k] for k in ("accepted", "kept", "accepted_rewritten"))
    assert all(acc[k] == kept[k] + gone[k] for k in acc)


def test_record_example_shows_truth_outline_not_pixels(tmp_path):
    from eviground.explain import evidence

    cf, w, res, _, _, _ = _cp6(tmp_path)
    uid = figselect.record_example(cf.record_pool(res, {"u7"}))
    b = evidence.load_bundle(w["bundles"], uid)
    r = next(x for x in res if x["uid"] == uid)
    marks = cf.record_checks(r, b["evidence"], "\n".join(mf.json_panel_text(b["evidence"])), "")
    args = (uid, b["evidence"], b["regions"], r, marks, ("s", "h"), (1, 2))
    fig, caps = mf.fig_record_example(*args, truth=w["mask"][uid])
    assert figlint.lint(fig, mf.FIGURE_PANELS["record_example"]) == []
    assert fig.axes[0].collections  # the outline is a contour line
    assert all(np.ndim(im.get_array()) == 2 for ax in fig.axes for im in ax.get_images())
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert "grey = predicted edited" in labels
    assert "true edit (outline)" in labels
    assert any(c["metric"].startswith("hrgt_E") for c in caps)


# --- 28 Dec 2026: qualitative examples (one P6 image per row, masks and reports only) -------------


def test_qualitative_examples_rule_draws_lint_clean(tmp_path):
    from eviground.explain import evidence

    cf, w, res, _, _, recs = _cp6(tmp_path)
    rec_uid = figselect.record_example(cf.record_pool(res, {"u7"}))
    by_uid = {r["uid"]: r for r in res}
    # one wrong verdict, so that pool is not empty (the dry world's verdicts are all right)
    wrong = next(u for u in sorted(by_uid) if w["label"][u] == "real" and u not in (rec_uid, "u7"))
    by_uid[wrong] = {
        **by_uid[wrong],
        "final_report": {**by_uid[wrong]["final_report"], "verdict": "locally_edited"},
    }
    pools = figselect.qualitative_pools(
        by_uid.values(), w["label"], recs, w["mask"], {"u7", rec_uid}
    )
    assert "u7" not in sum(pools.values(), [])
    assert rec_uid not in sum(pools.values(), [])
    assert pools["generated"] == []
    assert pools["wrong_verdict"] == [wrong]
    assert all(w["label"][u] == "real" for u in pools["real"])
    flat = sum(pools.values(), [])
    assert len(flat) == len(set(flat))  # no image in two pools
    chosen = figselect.qualitative_examples(pools)
    assert chosen == figselect.qualitative_examples(
        {k: list(reversed(v)) for k, v in pools.items()}
    )
    assert chosen["generated"] is None
    assert chosen["wrong_verdict"] == wrong
    assert chosen["edited_right"] in pools["edited_right"]
    regions = {u: evidence.load_bundle(w["bundles"], u)["regions"] for u in by_uid}
    fig, caps = mf.fig_qualitative(
        chosen, pools, by_uid, recs, regions, w["mask"], w["label"], ("s", "h")
    )
    assert figlint.lint(fig, mf.FIGURE_PANELS["qualitative_examples"]) == []
    assert all(
        np.ndim(im.get_array()) == 2 for ax in fig.axes for im in ax.get_images()
    )  # masks only
    got = {r["metric"]: r["value"] for r in caps}
    assert got["uid_generated"] == "none"
    assert got["uid_wrong_verdict"] == wrong
    assert got["pool_edited_right"] == len(pools["edited_right"])
    marks = mf.qualitative_claim_marks(
        by_uid[chosen["edited_right"]],
        recs[chosen["edited_right"]],
        w["mask"][chosen["edited_right"]],
    )
    assert any(m["checkable"] and m["right"] for m in marks)
    text = " ".join(
        t
        for t, _ in mf.qualitative_lines(
            "real", by_uid[wrong], mf.qualitative_claim_marks(by_uid[wrong], recs[wrong], None)
        )
    )
    assert "Verdict claim wrong" in text
    # a claim citing one box inside and one box outside the edit is not right, in the pool or
    # in the figure (the same rule; Codex on #221)
    u = chosen["edited_right"]
    both = {
        "claim_type": "edited_region",
        "text": "E1 and E2 look edited.",
        "evidence_ids": ["E1", "E2"],
    }
    mixed = {**by_uid[u], "final_report": {**by_uid[u]["final_report"], "claims": [both]}}
    p2 = figselect.qualitative_pools([mixed], w["label"], recs, w["mask"])
    assert u not in p2["edited_right"]
    assert mf.qualitative_claim_marks(mixed, recs[u], w["mask"][u])[0]["right"] is False
