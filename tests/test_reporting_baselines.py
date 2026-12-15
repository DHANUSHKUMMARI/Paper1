"""Tranche 1 baselines in notebook 20 (ANALYSIS_PLAN amendment of 14 Dec 2026), on fake files."""

import csv
import hashlib
import json

import numpy as np
import pytest

from eviground.baselines import paired
from eviground.eval import cp4, phasec, rescore
from reporting import baselines, registry, stats, tables

BOOT = {"n_boot": 50}
GPU = {"gpu": "NVIDIA L4", "dtype": "float32 (the upstream test code; no autocast)"}
CODE_24 = {"src": "a" * 40, "configs": "c" * 40}
CODE_24B_P2 = {"src": "b" * 40, "configs": "c" * 40}
CODE_24B = {"src": "d" * 40, "configs": "c" * 40}
CODE_MAIN = {"src": "e" * 40, "configs": "c" * 40}
LABEL_B = "released SD v1.4 weights, not retrained"
LABEL_C = "released weights, zero-shot"
GENS = ("adm", "sd14", "glide")
METHODS = ("SDXL", "BrushNet", "MAT")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return _sha(path)


def _json(path, obj):
    path.write_text(json.dumps(obj))


def _stats(n, seconds=10.0, this=None):
    s = {"images": n, "tiles": None, "seconds": seconds}
    if this is not None:
        s["images_this_session"] = this
    return s


# ---- the fake world: every input as notebooks 17, 17d, 17e, 24 and 24b write it ----------


def _t1b(folder, low, rng):
    prov = {"code": CODE_24, "hardware": GPU, "label": LABEL_B}
    # P1 harmonized
    rows = []
    for i in range(48):
        gen, label = GENS[i % 3], ("generated", "real")[(i // 3) % 2]
        rows.append(
            {
                "generator": gen,
                "head": low,
                "label": label,
                "label_pred": "real",
                "p_real": rng.random(),
                "uid": f"p1/{i}",
                "version": "harmonized",
            }
        )
    fname = f"t1b_p1h_{low}.csv"
    sha = _csv(folder / fname, rows)
    _json(
        folder / f"block_t1b_{low}_p1h.json",
        {
            "baseline": low,
            "label": LABEL_B,
            "table": cp4.p1_table(rows),
            "stats": {"real_raw": _stats(24), "generated_harmonized": _stats(24)},
            "csv": fname,
            "csv_sha256": sha,
            "_provenance": prov,
        },
    )
    # P4
    rows4 = []
    for i in range(30):
        p = rng.random()
        rows4.append(
            {
                "head": low,
                "label": ("real", "generated")[i % 2],
                "uid": f"p4/{i}",
                "probs": json.dumps({"real": p, "generated": 1 - p, "edited": 0.0}),
            }
        )
    fname = f"t1b_p4_{low}.csv"
    sha = _csv(folder / fname, rows4)
    parsed = [{**r, "probs": json.loads(r["probs"])} for r in rows4]
    _json(
        folder / f"block_t1b_{low}_p4.json",
        {
            "baseline": low,
            "label": LABEL_B,
            "p4": phasec.p4_summary(parsed, low),
            "stats": _stats(30),
            "csv": fname,
            "csv_sha256": sha,
            "_provenance": prov,
        },
    )
    # fidelity
    rowsf = []
    for i in range(36):
        rowsf.append(
            {
                "generator": GENS[i % 3],
                "head": low,
                "label": ("generated", "real")[i % 2],
                "p_real": rng.random(),
                "uid": f"fid/{i}",
                "version": "raw",
            }
        )
    fname = f"t1b_fidelity_{low}.csv"
    sha = _csv(folder / fname, rowsf)
    per = cp4.p1_table(rowsf)[low]["raw"]["per_generator"]
    ours = {g: 100 * v["acc"] for g, v in per.items()}
    comp = ["adm", "glide"]
    ref = {g: ours[g] + 1.0 for g in comp}
    ref_mean, ours_mean = (
        float(np.mean(list(ref.values()))),
        float(np.mean([ours[g] for g in comp])),
    )
    uids = sorted(r["uid"] for r in rowsf)
    fid = {
        "label": "check, not a result",
        "baseline": low,
        "reference": {"source": f"{low} reference", "where": "Table 4, p. 8"},
        "reference_accuracy": ref,
        "generators_compared": comp,
        "ours_per_generator_points": ours,
        "tolerance_points": 5.0,
        "sample": {
            "images": 36,
            "seed": 42,
            "uids_sha256": hashlib.sha256("\n".join(uids).encode()).hexdigest(),
        },
        "reference_mean_points": ref_mean,
        "ours_mean_points": ours_mean,
        "difference_points": ours_mean - ref_mean,
        "passed": True,
    }
    _json(
        folder / f"block_t1b_{low}_fidelity.json",
        {
            "label": "check, not a result",
            "fidelity": fid,
            "table": {"per_generator": per},
            "stats": _stats(36),
            "csv": fname,
            "csv_sha256": sha,
            "_provenance": prov,
        },
    )
    return rows, rows4


def _ours_p1(folder, base_rows, rng, main):
    for head, fname in (
        ("unified_s42", "p1_unified_s42_seed42.csv"),
        ("detection", "p1_detection_seed42.csv"),
    ):
        rows = []
        for version in ("raw", "harmonized"):
            for r in base_rows:
                rows.append({**r, "head": head, "version": version, "p_real": rng.random()})
        main["inputs"][fname] = {"file": str(folder / fname), "sha256": _csv(folder / fname, rows)}
        main["p1"][head] = {"harmonized": {}}


def _ours_p4(folder, base_rows, rng):
    rows = []
    for head in ("unified", "detection"):
        for r in base_rows:
            p = rng.random()
            rows.append(
                {
                    **r,
                    "head": head,
                    "probs": json.dumps({"real": p, "generated": 1 - p, "edited": 0.0}),
                }
            )
    _csv(folder / "p4_seed42.csv", rows)
    parsed = [{**r, "probs": json.loads(r["probs"])} for r in rows]
    _json(
        folder / "block_p4.json",
        {
            "unified": phasec.p4_summary(parsed, "unified"),
            "detection": phasec.p4_summary(parsed, "detection"),
            "csv": "p4_seed42.csv",
            "_provenance": {"code": CODE_MAIN, "hardware_label": "L4 bf16"},
        },
    )


def _counts(rng, pixels=400):
    tp, fp, fn = (int(x) for x in rng.integers(1, 60, size=3))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": pixels - tp - fp - fn}


def _p2(folder, rng, main):
    # the 24b P2 rerun (Tranche 1 addendum, 15 Dec 2026): one count row per image (rescore.p2_rows)
    prov = {"code": CODE_24B_P2, "hardware": GPU, "label": LABEL_C}
    rows, ours = [], []
    for i in range(20):
        c = _counts(rng)
        rows.append(
            {
                "uid": f"p2/{i}",
                "base_type": "real",
                "label_pred": ("edited", "real")[i % 3 == 0],
                **c,
                "pixels": 400,
                "gt_pixels": c["tp"] + c["fn"],
            }
        )
        ours.append(
            {
                "uid": f"p2/{i}",
                "base_type": "real",
                **_counts(rng),
                "label_pred": ("edited", "real")[i % 5 == 0],
            }
        )
    sha = _csv(folder / "t1c_p2_trufor_counts.csv", rows)
    acc = float(np.mean([r["label_pred"] == "edited" for r in rows]))
    pooled = rescore.ratios(rescore.pooled_counts(rows))
    _json(
        folder / "block_t1c_trufor_p2_counts.json",
        {
            "baseline": "trufor",
            "label": LABEL_C,
            "coverage": {"total": 20, "scored": 20, "skipped_size": [], "skipped_oom": []},
            "p2": {
                "all": {
                    "images": 20,
                    "image_acc_edited": acc,
                    "iou_edited": pooled["iou_edited"],
                    "f1_pooled": pooled["f1_pooled"],
                    "auc_pixel": 0.7,
                }
            },
            "rows_pool_to_block": True,
            "stats": _stats(20, this=20),
            "csv": "t1c_p2_trufor_counts.csv",
            "csv_sha256": sha,
            "_provenance": prov,
        },
    )
    main["inputs"]["rescore_counts_s42_p2.csv"] = {
        "sha256": _csv(folder / "rescore_counts_s42_p2.csv", ours)
    }
    main["pixel_ci"]["s42_p2"] = {"csv": "rescore_counts_s42_p2.csv"}
    _json(
        folder / "block_s42_p2.json",
        {
            "p2": {"all": {"auc_pixel": 0.8}},
            "_provenance": {"code": CODE_MAIN, "hardware_label": "L4 bf16"},
        },
    )


def _log(folder, fname, prov, recs):
    lines = [json.dumps({"header": {"provenance": prov}})]
    lines += [json.dumps({"record": r}) for r in recs]
    (folder / fname).write_text("\n".join(lines) + "\n")


def _p3(folder, rng, main):
    prov = {"code": CODE_24B, "hardware": GPU, "label": LABEL_C, "pixel_limit": {"pixel_limit": 9}}
    recs, csv_rows, ours = [], [], []
    for i in range(24):
        m, src = METHODS[i % 3], f"src{i // 3}"
        uid = f"BR-Gen/Forged/{m}/Stuff/{src}/{i}.png"
        recs.append({"uid": uid, "label_pred": "edited", "mask": _counts(rng)})
        csv_rows.append({"uid": uid, "label_pred": "edited", "px_share": 0.1})
        ours.append(
            {"uid": uid, "method": m, "cluster": f"x/{src}", "label_pred": "edited", **_counts(rng)}
        )
    sha = _csv(folder / "t1c_p3_trufor.csv", csv_rows)
    tru = paired._record_counts(recs)
    allr = rescore.ratios(rescore.pooled_counts(tru))
    uns = rescore.ratios(rescore.pooled_counts([t for t in tru if "SDXL" not in t["uid"]]))
    _json(
        folder / "block_t1c_trufor_p3.json",
        {
            "baseline": "trufor",
            "label": LABEL_C,
            "coverage": {"total": 25, "scored": 24},
            "p3": {
                "all": {"images": 24, **allr, "auc_pixel": 0.55},
                "unseen_methods": {"images": 16, **uns},
            },
            "stats": _stats(24),
            "csv": "t1c_p3_trufor.csv",
            "csv_sha256": sha,
            "_provenance": prov,
        },
    )
    _log(folder, baselines.LOGS["p3"], prov, recs)
    main["inputs"]["rescore_counts_s42_p3.csv"] = {
        "sha256": _csv(folder / "rescore_counts_s42_p3.csv", ours)
    }
    main["pixel_ci"]["s42_p3"] = {"csv": "rescore_counts_s42_p3.csv"}
    _json(
        folder / "block_s42_p3.json",
        {
            "p3": {"all": {"auc_pixel": 0.7}},
            "_provenance": {"code": CODE_MAIN, "hardware_label": "L4 bf16"},
        },
    )


def _p3b(folder, rng):
    prov = {"code": CODE_24B, "hardware": GPU, "label": LABEL_C, "pixel_limit": {"pixel_limit": 9}}
    labels = ("real", "full_synthetic", "tampered")
    recs, csv_rows, ours = [], [], []
    for i in range(30):
        label, uid = labels[i % 3], f"sidset/{i}.png"
        rec = {
            "uid": uid,
            "label": label,
            "label_pred": ("real", "edited")[int(rng.random() < 0.5)],
        }
        o = {
            "uid": uid,
            "label": label,
            "label_pred": ("real", "generated", "edited")[i % 3 - 1],
            "px_iou": "",
            "px_share": "",
            "px_pred_share": "",
            "mask_aspect_mismatch": False,
        }
        if label == "tampered":
            rec["mask"] = _counts(rng)
            c = _counts(rng)
            pix = 400
            o.update(
                px_iou=c["tp"] / (c["tp"] + c["fp"] + c["fn"]),
                px_share=(c["tp"] + c["fn"]) / pix,
                px_pred_share=(c["tp"] + c["fp"]) / pix,
                _c=c,
            )
        recs.append(rec)
        csv_rows.append({k: v for k, v in rec.items() if k != "mask"})
        ours.append(o)
    sha = _csv(folder / "t1c_p3b_trufor.csv", csv_rows)
    s = phasec.p3b_summary([{"label": r["label"], "label_pred": r["label_pred"]} for r in recs])
    px = paired._record_counts([r for r in recs if "mask" in r])
    _json(
        folder / "block_t1c_trufor_p3b.json",
        {
            "baseline": "trufor",
            "label": LABEL_C,
            "coverage": {"total": 31, "scored": 30},
            "p3b": {
                "images": 30,
                "acc": s["acc"],
                "macro_f1": s["macro_f1"],
                "tampered_pixels": {
                    "images": len(px),
                    **rescore.ratios(rescore.pooled_counts(px)),
                    "auc_pixel": 0.74,
                },
            },
            "stats": _stats(30, 5.0, this=12),
            "csv": "t1c_p3b_trufor.csv",
            "csv_sha256": sha,
            "_provenance": prov,
        },
    )
    _log(folder, baselines.LOGS["p3b"], prov, recs)
    counts = [o.pop("_c") for o in ours if "_c" in o]
    fname = "p3b_unified_postfreeze_seed42.csv"
    sha = _csv(folder / fname, ours)
    so = phasec.p3b_summary([{"label": r["label"], "label_pred": r["label_pred"]} for r in ours])
    _json(
        folder / "block_p3b_postfreeze.json",
        {
            "p3b": {
                "images": 30,
                "acc": so["acc"],
                "macro_f1": so["macro_f1"],
                "tampered_pixels": {
                    **rescore.ratios(rescore.pooled_counts(counts)),
                    "auc_pixel": 0.81,
                },
            },
            "label": "post-freeze P3b rerun",
            "csv": fname,
            "csv_sha256": sha,
        },
    )


def _world(folder, seed=0):
    rng = np.random.default_rng(seed)
    main = {
        "inputs": {},
        "p1": {},
        "pixel_ci": {},
        "hardware": {"hardware": "L4 bf16", "code": CODE_MAIN},
    }
    for low in ("npr", "aide"):
        p1, p4 = _t1b(folder, low, rng)
    _ours_p1(folder, p1, rng, main)
    _ours_p4(folder, [{k: v for k, v in r.items() if k != "probs"} for r in p4], rng)
    _p2(folder, rng, main)
    _p3(folder, rng, main)
    _p3b(folder, rng)
    return main


def _run(folder, main):
    return baselines.run(folder, main, **BOOT)


# ---- tests ---------------------------------------------------------------------------------


def test_every_baseline_row_is_computed_and_reproduces_its_block(tmp_path):
    main = _world(tmp_path)
    res = _run(tmp_path, main)
    for key, r in res["results"].items():
        assert "pending" not in r, (key, r.get("pending"))
        for m, v in r["metrics"].items():
            if not registry.is_pending(v["ci"]):
                assert v["ci"]["estimate"] == pytest.approx(v["value"], abs=1e-12), (key, m)
    p3b = res["results"][("TruFor", "p3b")]
    assert (p3b["n_scored"], p3b["n_total"]) == (30, 31)
    assert p3b["recovery_check"]["ok"]
    assert p3b["recovery_check"]["not_reproduced"] == 0
    assert res["results"][("TruFor", "p3")]["metrics"]["iou_edited_all"]["ci"]["unit"] == "cluster"
    assert res["adapter_checks"]["NPR"]["pass"] is True
    assert res["adapter_checks"]["AIDE"]["difference"] == pytest.approx(-1.0)


def test_paired_differences_are_ours_minus_baseline_on_the_same_images(tmp_path):
    main = _world(tmp_path)
    res = _run(tmp_path, main)
    p4 = res["results"][("NPR", "p4")]
    rows = [
        {**r, "probs": json.loads(r["probs"])}
        for r in csv.DictReader(open(tmp_path / "p4_seed42.csv"))
    ]
    for model in ("unified", "detection"):
        d = p4["paired"][model]["acc"]
        assert d["direction"] == "ours - baseline"
        assert d["n_scored"] == 30
        assert d["n_total"] == 30
        assert d["estimate"] == pytest.approx(
            phasec.p4_summary(rows, model)["acc"] - p4["metrics"]["acc"]["value"]
        )
    for model in ("unified", "detection"):
        assert not registry.is_pending(res["results"][("AIDE", "p1h")]["paired"][model]["mean_acc"])
    p3 = res["results"][("TruFor", "p3")]["paired"]["unified"]
    assert p3["iou_edited_all"]["n_total"] == 25
    assert p3["iou_edited_all"]["n_scored"] == 24


def test_trufor_p2_has_cis_and_pairs_from_the_rerun_counts(tmp_path):
    """The 24b P2 rerun (Tranche 1 addendum, 15 Dec 2026) saved per-image counts: TruFor's P2
    pooled IoU and F1 get CIs and are paired with ours on the same images, as image accuracy."""
    main = _world(tmp_path)
    p2 = _run(tmp_path, main)["results"][("TruFor", "p2")]
    assert "pending" not in p2
    assert (p2["images"], p2["n_total"]) == (20, 20)
    tru = list(csv.DictReader(open(tmp_path / "t1c_p2_trufor_counts.csv")))
    ours = {r["uid"]: r for r in csv.DictReader(open(tmp_path / "rescore_counts_s42_p2.csv"))}
    o = [ours[r["uid"]] for r in tru]
    for m, metric in (("iou_edited", "iou"), ("f1_pooled", "f1")):
        v = p2["metrics"][m]
        assert v["ci"]["estimate"] == pytest.approx(v["value"], abs=1e-12)
        assert v["ci"]["lo"] <= v["value"] <= v["ci"]["hi"]
        d = p2["paired"]["unified"][m]
        assert d["direction"] == "ours - baseline"
        assert (d["n_scored"], d["n_total"]) == (20, 20)
        idx = np.arange(20)
        want = baselines.pixel_stat(o, metric)(idx) - baselines.pixel_stat(tru, metric)(idx)
        assert d["estimate"] == pytest.approx(want)
    d = p2["paired"]["unified"]["image_acc_edited"]
    assert d["estimate"] == pytest.approx(
        np.mean([r["label_pred"] == "edited" for r in o])
        - p2["metrics"]["image_acc_edited"]["value"]
    )


def test_trufor_p2_counts_that_do_not_pool_to_the_block_are_pending(tmp_path):
    main = _world(tmp_path)
    path = tmp_path / "block_t1c_trufor_p2_counts.json"
    b = json.loads(path.read_text())
    b["p2"]["all"]["iou_edited"] += 0.01
    path.write_text(json.dumps(b))
    why = _run(tmp_path, main)["results"][("TruFor", "p2")]["pending"]["why"]
    assert why == "does not recompute its block: iou_edited"


def test_trufor_p2_pairs_are_pending_when_a_scored_image_is_not_in_our_rows(tmp_path):
    main = _world(tmp_path)
    fname = tmp_path / "rescore_counts_s42_p2.csv"
    rows = list(csv.DictReader(open(fname)))
    rows[0]["uid"] = "elsewhere"
    main["inputs"]["rescore_counts_s42_p2.csv"]["sha256"] = _csv(fname, rows)
    p2 = _run(tmp_path, main)["results"][("TruFor", "p2")]
    assert not registry.is_pending(p2["metrics"]["iou_edited"]["ci"])
    for m in baselines.P2_METRICS:
        assert p2["paired"]["unified"][m]["why"] == "1 scored images not in our rows"


def test_run_3s_p2_block_is_not_read(tmp_path):
    main = _world(tmp_path)
    (tmp_path / "block_t1c_trufor_p2_counts.json").unlink()
    _json(tmp_path / "block_t1c_trufor_p2.json", {"label": LABEL_C})  # run 3: not the counts
    res = _run(tmp_path, main)
    assert res["results"][("TruFor", "p2")]["pending"]["PENDING"] == (
        "block_t1c_trufor_p2_counts.json"
    )


def test_a_csv_that_is_not_the_one_its_block_wrote_is_pending(tmp_path):
    main = _world(tmp_path)
    with open(tmp_path / "t1b_p4_npr.csv", "a") as fh:
        fh.write("\n")
    r = _run(tmp_path, main)["results"][("NPR", "p4")]
    assert "csv_sha256" in r["pending"]["why"]


def test_a_block_its_csv_does_not_recompute_is_pending(tmp_path):
    main = _world(tmp_path)
    path = tmp_path / "block_t1b_aide_p4.json"
    b = json.loads(path.read_text())
    b["p4"]["acc"] += 0.01
    path.write_text(json.dumps(b))
    assert "does not recompute" in _run(tmp_path, main)["results"][("AIDE", "p4")]["pending"]["why"]


def test_a_log_from_other_inputs_is_pending(tmp_path):
    main = _world(tmp_path)
    path = tmp_path / baselines.LOGS["p3"]
    lines = path.read_text().splitlines()
    lines[0] = json.dumps({"header": {"provenance": {"code": "other"}}})
    path.write_text("\n".join(lines) + "\n")
    r = _run(tmp_path, main)["results"][("TruFor", "p3")]
    assert "header" in r["pending"]["why"]


def test_p3b_pixel_pairs_are_pending_unless_the_recovery_is_exact(tmp_path):
    main = _world(tmp_path)
    fname = tmp_path / "p3b_unified_postfreeze_seed42.csv"
    rows = list(csv.DictReader(open(fname)))
    i = next(i for i, r in enumerate(rows) if r["px_iou"])
    rows[i]["px_iou"] = str(float(rows[i]["px_iou"]) + 0.01)
    sha = _csv(fname, rows)
    bpath = tmp_path / "block_p3b_postfreeze.json"
    b = json.loads(bpath.read_text())
    b["csv_sha256"] = sha
    bpath.write_text(json.dumps(b))
    pr = _run(tmp_path, main)["results"][("TruFor", "p3b")]["paired"]["unified"]
    assert not registry.is_pending(pr["acc"])
    assert not registry.is_pending(pr["macro_f1"])
    for m in ("tampered_iou_edited", "tampered_f1_pooled"):
        assert pr[m]["why"] == paired.NOT_REPRODUCED


def test_ours_on_other_images_gives_pending_pairs_not_estimates(tmp_path):
    main = _world(tmp_path)
    fname = tmp_path / "p1_detection_seed42.csv"
    rows = list(csv.DictReader(open(fname)))
    rows[-1]["uid"] = "elsewhere"
    main["inputs"]["p1_detection_seed42.csv"]["sha256"] = _csv(fname, rows)
    r = _run(tmp_path, main)["results"][("NPR", "p1h")]
    assert r["paired"]["detection"]["mean_acc"]["why"] == "not the same P1 harmonized images"
    assert not registry.is_pending(r["paired"]["unified"]["mean_acc"])


def test_ours_rows_not_accepted_by_phase_c_give_pending_pairs(tmp_path):
    main = _world(tmp_path)
    main["p1"]["unified_s42"] = registry.pending("p1_unified_s42_seed42.csv", "x")
    del main["pixel_ci"]["s42_p3"]
    res = _run(tmp_path, main)
    assert registry.is_pending(res["results"][("NPR", "p1h")]["paired"]["unified"]["mean_acc"])
    assert registry.is_pending(res["results"][("TruFor", "p3")]["metrics"]["iou_edited_all"]["ci"])


def test_nothing_on_drive_gives_pending_everywhere(tmp_path):
    res = baselines.run(tmp_path, {"inputs": {}, "p1": {}}, **BOOT)
    assert all("pending" in r for r in res["results"].values())
    assert all(registry.is_pending(v) for v in res["adapter_checks"].values())
    assert all(registry.is_pending(v) for v in res["throughput"].values())


def test_fast_statistics_equal_the_reference_definitions():
    rng = np.random.default_rng(1)
    correct = rng.random(60) < 0.6
    gens = [GENS[i % 3] for i in range(60)]
    idx = rng.integers(0, 60, size=60)
    assert baselines.group_mean_stat(correct, gens)(idx) == pytest.approx(
        stats.mean_over_groups(correct, gens)(idx)
    )
    labels = [("real", "full_synthetic", "tampered")[i % 3] for i in range(60)]
    preds = [("real", "edited")[int(x)] for x in rng.random(60) < 0.5]
    truth = [baselines.TRUTH[x] for x in labels]
    ref = phasec.p3b_summary([{"label": labels[i], "label_pred": preds[i]} for i in idx])
    assert baselines.macro_f1_stat(truth, preds)(idx) == pytest.approx(ref["macro_f1"])


def test_throughput_lists_the_resumed_run_and_keeps_the_others(tmp_path):
    main = _world(tmp_path)
    main["baselines"] = _run(tmp_path, main)
    thr = main["baselines"]["throughput"]
    assert thr["t1c_trufor_p3b"] == {
        "images": 12,
        "seconds": 5.0,
        "images_per_s": 2.4,
        "resumed": True,
    }
    assert thr["t1b_npr_p4"]["resumed"] is False
    assert tables.resumed_rows(main) == ["TruFor (P3b)"]
    eff = {
        (r["row"], r["metric"]): r["value"] for r in tables.baseline_efficiency(main["baselines"])
    }
    assert eff[("TruFor (P3b)", "images_per_s")] == 2.4
    assert eff[("NPR (P4)", "peak_gpu_memory_gb")]["why"] == "not measured (needs GPU)"
    assert ("NPR (P4)", "params_total") not in eff  # parameters and FLOPs: tables.baseline_flops


def test_tables_label_every_row_and_keep_the_post_freeze_rows_labelled(tmp_path):
    main = _world(tmp_path)
    main["baselines"] = _run(tmp_path, main)
    rows = tables.baselines(main)
    assert not tables.pending_rows(rows)  # TruFor P2 included (the 24b rerun's counts)
    det = [r for r in rows if r["row"].startswith("ours: detection")]
    assert det
    assert all("like-for-like" in r["row"] for r in det)
    assert all("GenImage SD v1.4 only" in r["version"] for r in det)
    p3b = [r for r in rows if "TruFor, P3b" in r["row"]]
    assert p3b
    assert all("notebook 17d" in r["row"] for r in p3b)
    px = "test, tampered pixel images "
    assert {r["split"] for r in p3b if "tampered_" not in r["metric"]} == {"test, scored 30 / 31"}
    assert all(r["split"].startswith(px) for r in p3b if "tampered_" in r["metric"])
    versions = {r["version"] for r in rows if r["row"].startswith("TruFor P")}
    assert {"src " + "b" * 7 in v for v in versions} == {True, False}  # both 24b trees named
    auc = [r for r in rows if r["metric"] == "auc_pixel_ours"]
    assert {r["source"] for r in auc} == {
        "runs/phase_c/block_s42_p2.json",
        "runs/phase_c/block_s42_p3.json",
        "runs/phase_c/block_p3b_postfreeze.json",
    }
    tables.check_t4_isolated({"baselines": rows})  # the 17d rows may feed this table
    with pytest.raises(registry.RegistryError):
        tables.check_t4_isolated({"phase_c_test": auc})
    chk = {r["metric"]: r["value"] for r in tables.adapter_checks(main) if r["row"] == "NPR"}
    assert set(chk) == set(tables.ADAPTER_METRICS)
    assert chk["pass"] is True
    assert chk["generators_compared"] == "adm, glide"


# ---- Codex review of #120 (P2 findings, fixed on the PR owner's OK) ---------------------------


def test_p4_pairs_are_pending_when_a_shared_image_has_another_label(tmp_path):
    main = _world(tmp_path)
    fname = tmp_path / "p4_seed42.csv"
    rows = list(csv.DictReader(open(fname)))
    uid = next(r["uid"] for r in rows if r["label"] == "generated")
    for r in rows:
        if r["uid"] == uid:
            r["label"] = "edited"  # still not real: our correctness and summaries are unchanged
    _csv(fname, rows)
    p4 = _run(tmp_path, main)["results"][("NPR", "p4")]
    for model in ("unified", "detection"):
        assert p4["paired"][model]["acc"]["why"] == "label differs on a shared image"
    assert not registry.is_pending(p4["metrics"]["acc"]["ci"])


def test_p3_is_pending_when_the_unseen_method_summary_is_not_the_log(tmp_path):
    main = _world(tmp_path)
    path = tmp_path / "block_t1c_trufor_p3.json"
    block = json.loads(path.read_text())
    block["p3"]["unseen_methods"]["iou_edited"] += 0.01
    _json(path, block)
    r = _run(tmp_path, main)["results"][("TruFor", "p3")]
    assert (
        r["pending"]["why"]
        == "unseen_methods: its counts do not recompute the block's pooled IoU / F1"
    )


def test_adapter_rows_cite_the_csv_and_the_fidelity_block(tmp_path):
    main = _world(tmp_path)
    main["baselines"] = _run(tmp_path, main)
    rows = [r for r in tables.adapter_checks(main) if r["row"] == "NPR"]
    block = tmp_path / "block_t1b_npr_fidelity.json"
    want_src = "runs/phase_c/t1b_fidelity_npr.csv, runs/phase_c/block_t1b_npr_fidelity.json"
    want_sha = f"{_sha(tmp_path / 't1b_fidelity_npr.csv')}, {_sha(block)}"
    assert {r["source"] for r in rows} == {want_src}
    assert {r["sha256"] for r in rows} == {want_sha}


def test_p3b_pixel_rows_show_the_tampered_pixel_image_count(tmp_path):
    main = _world(tmp_path)
    main["baselines"] = _run(tmp_path, main)
    r = main["baselines"]["results"][("TruFor", "p3b")]
    rows = [x for x in tables.baselines(main) if x["row"] == "TruFor P3b"]
    by = {x["metric"]: x for x in rows}
    px = f"test, tampered pixel images {r['pixel_images']} / {r['images']} scored"
    assert by["pixel_images"]["value"] == r["pixel_images"]
    assert r["pixel_images"] < r["images"]
    for m in ("tampered_iou_edited", "tampered_f1_pooled"):
        assert {by[k]["split"] for k in (m, f"{m}_ci_lo", f"{m}_ci_hi")} == {px}
    assert by["acc"]["split"] == "test, scored 30 / 31"
