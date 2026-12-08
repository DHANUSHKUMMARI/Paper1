"""reporting.registry and reporting.phase_c_stats on a fake runs/phase_c folder."""

import csv
import json

import numpy as np
import pytest

from eviground.eval import cp4, rescore
from reporting import phase_c_stats, registry

L4 = {"code": {"src": "abc"}, "gpu": {"gpu": "L4"}, "hardware_label": "L4 bf16"}
T4 = {"code": {"src": "abc"}, "gpu": {"gpu": "T4"}, "hardware_label": "T4 fp16, parity failed"}


def _block(folder, name, prov, **body):
    (folder / f"block_{name}.json").write_text(json.dumps({**body, "_provenance": prov}))


def _p1_csv(folder, fname, heads, rng):
    rows = []
    for head in heads:
        for version in ("raw", "harmonized"):
            for i in range(40):
                gen = ("adm", "sd14")[i % 2]
                label = "generated" if i % 4 < 2 else "real"
                p = rng.random()
                rows.append({"uid": f"u{i}", "head": head, "version": version, "generator": gen,
                             "label": label, "p_real": p, "label_pred": "real"})  # fmt: skip
    with open(folder / fname, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return cp4.p1_table(rows)  # what the block that wrote this CSV records


def test_missing_and_excluded_blocks_are_pending(tmp_path):
    _block(tmp_path, "s42_p1", T4, table={})
    out = registry.phase_c_blocks(tmp_path, ["s42_p1", "s42_p2"])
    assert out["s42_p1"]["why"] == "excluded hardware: T4 fp16, parity failed"
    assert out["s42_p2"] == {"PENDING": "block_s42_p2.json", "why": "missing"}


def test_mixed_code_or_hardware_is_refused(tmp_path):
    _block(tmp_path, "a", L4)
    _block(tmp_path, "b", {**L4, "code": {"src": "other"}})
    with pytest.raises(registry.RegistryError, match="code versions"):
        registry.phase_c_blocks(tmp_path, ["a", "b"])
    _block(tmp_path, "b", {**L4, "hardware_label": "A100 bf16"})
    with pytest.raises(registry.RegistryError, match="hardware labels"):
        registry.phase_c_blocks(tmp_path, ["a", "b"])


def test_blocks_carry_their_file_hash(tmp_path):
    _block(tmp_path, "a", L4)
    b = registry.phase_c_blocks(tmp_path, ["a"])["a"]
    assert b["_sha256"] == registry.sha256(tmp_path / "block_a.json")


def test_phase_c_stats_today_is_pending_for_the_t4_attempt(tmp_path):
    rng = np.random.default_rng(0)
    for name in phase_c_stats.STAGE:
        _block(tmp_path, name, T4)
    _p1_csv(tmp_path, "p1_detection_seed42.csv", ["detection", "detection_probe"], rng)
    out = phase_c_stats.run(tmp_path, n_boot=50)
    assert registry.is_pending(out["p1"]["detection"])
    assert registry.is_pending(out["seeds"]["p1_raw_mean_acc"])
    assert out["hardware"] is None


def test_phase_c_stats_on_l4_blocks(tmp_path):
    rng = np.random.default_rng(1)
    _l4_world(tmp_path, rng)
    out = phase_c_stats.run(tmp_path, n_boot=50)
    assert out["hardware"]["hardware"] == "L4 bf16"
    det = out["p1"]["detection"]["raw"]
    assert det["images"] == 40
    assert det["mean_acc"]["lo"] <= det["mean_acc"]["estimate"] <= det["mean_acc"]["hi"]
    assert "p_holm" in det["vs_probe"]
    assert out["seeds"]["p2_iou_edited"]["std"] == 0.0
    assert registry.is_pending(out["p2_ci"])
    assert registry.is_pending(out["p3_ci"])


def _l4_world(folder, rng):
    det = _p1_csv(folder, "p1_detection_seed42.csv", ["detection", "detection_probe"], rng)
    uni = _p1_csv(folder, "p1_unified_s42_seed42.csv", ["unified_s42", "unified_s42_probe"], rng)
    _block(folder, "det_p1", L4, table=det, csv="p1_detection_seed42.csv")
    for s in phase_c_stats.SEEDS:
        table = uni if s == 42 else {f"unified_s{s}": {"raw": {"mean_acc": 0.85 + s / 1e5}}}
        csv_name = "p1_unified_s42_seed42.csv" if s == 42 else None
        _block(folder, f"s{s}_p1", L4, table=table, csv=csv_name)
        _block(folder, f"s{s}_p2", L4, p2={"all": {"iou_edited": 0.5}})
        _block(folder, f"s{s}_p3", L4, p3={"unseen_methods": {"iou_edited": 0.3}})


def test_blocks_without_code_or_hardware_are_pending(tmp_path):
    _block(tmp_path, "a", {"gpu": {"gpu": "L4"}})
    _block(tmp_path, "b", {"code": {"src": "abc"}})
    out = registry.phase_c_blocks(tmp_path, ["a", "b"])
    assert out["a"]["why"].startswith("incomplete provenance")
    assert out["b"]["why"].startswith("incomplete provenance")


def test_csv_hash_is_recorded(tmp_path):
    _l4_world(tmp_path, np.random.default_rng(2))
    out = phase_c_stats.run(tmp_path, n_boot=20)
    rec = out["inputs"]["p1_detection_seed42.csv"]
    assert rec["sha256"] == registry.sha256(tmp_path / "p1_detection_seed42.csv")


def test_a_stale_or_renamed_csv_is_pending(tmp_path):
    _l4_world(tmp_path, np.random.default_rng(3))
    _p1_csv(
        tmp_path,
        "p1_detection_seed42.csv",
        ["detection", "detection_probe"],
        np.random.default_rng(99),
    )  # rewritten: no longer what det_p1 recorded
    out = phase_c_stats.run(tmp_path, n_boot=20)
    assert out["p1"]["detection"]["why"].startswith("CSV does not reproduce its block")
    assert not registry.is_pending(out["p1"]["unified_s42"])
    block = json.loads((tmp_path / "block_det_p1.json").read_text())
    _block(tmp_path, "det_p1", L4, **{**block, "csv": "other.csv"})
    out = phase_c_stats.run(tmp_path, n_boot=20)
    assert "names 'other.csv'" in out["p1"]["detection"]["why"]


def test_model_vs_probe_needs_the_same_images(tmp_path):
    base = {"version": "raw", "generator": "g", "label": "real", "p_real": 0.9}
    rows = [{"uid": "a", "head": "m", **base}, {"uid": "b", "head": "m_probe", **base}]
    with pytest.raises(registry.RegistryError, match="same images"):
        phase_c_stats.model_vs_probe(rows, "m", "raw")


def test_probe_accuracy_and_mcnemar_reach_the_phase_c_table(tmp_path):
    from reporting import tables

    _l4_world(tmp_path, np.random.default_rng(4))
    out = phase_c_stats.run(tmp_path, n_boot=50)
    probe = out["p1"]["detection"]["raw"]["probe"]
    assert probe["images"] == 40
    assert probe["mean_acc"]["lo"] <= probe["mean_acc"]["estimate"] <= probe["mean_acc"]["hi"]
    rows = {(r["row"], r["version"], r["metric"]): r["value"] for r in tables.phase_c(out)}
    key = ("P1 detection", "raw")
    assert rows[(*key, "probe_mean_acc_estimate")] == probe["mean_acc"]["estimate"]
    assert rows[(*key, "vs_probe_p_holm")] == out["p1"]["detection"]["raw"]["vs_probe"]["p_holm"]
    assert rows[(*key, "mean_acc_estimate")] != rows[(*key, "probe_mean_acc_estimate")]


def test_pending_p1_gives_pending_probe_rows(tmp_path):
    from reporting import tables

    rows = tables.phase_c({"p1": {"detection": registry.pending("p1_detection_seed42.csv")}})
    metrics = {r["metric"] for r in rows if r["row"] == "P1 detection"}
    assert {"probe_mean_acc_estimate", "vs_probe_p", "vs_probe_p_holm"} <= metrics
    assert all(registry.is_pending(r["value"]) for r in rows if r["row"] == "P1 detection")


def test_a_csv_whose_sha256_differs_from_its_block_is_refused():
    block = {"csv": "p1.csv", "csv_sha256": "a" * 64, "table": {}}
    assert "SHA-256" in phase_c_stats.csv_mismatch([], block, "p1.csv", "b" * 64)
    assert phase_c_stats.csv_mismatch([], block, "p1.csv", "a" * 64) is None
    older = {"csv": "p1.csv", "table": {}}  # Phase C blocks (before 4 Dec 2026) store no hash
    assert phase_c_stats.csv_mismatch([], older, "p1.csv", "b" * 64) is None


def test_phase_c_stats_adds_risk_coverage_and_reads_the_timings_block(tmp_path):
    _l4_world(tmp_path, np.random.default_rng(5))
    out = phase_c_stats.run(tmp_path, n_boot=20)
    rc = out["p1"]["detection"]["raw"]["risk_coverage"]
    assert rc["rows"][-1]["coverage"] == 1.0
    assert rc["images"] == 40
    assert out["p1"]["detection"]["raw"]["probe"]["risk_coverage"]["diagnostic"] is True
    assert registry.is_pending(out["timings"])
    _block(tmp_path, "timings", L4, unified={"total": 1})
    out = phase_c_stats.run(tmp_path, n_boot=20)
    assert out["timings"]["unified"]["total"] == 1


# ---- notebook 17e: P2 / P3 pooled-pixel CIs from the rescore count CSVs -------------------------
RES_PROV = {**L4, "code": {"src": "rescore"},
            "checkpoints": {f"unified_s{s}": f"ck{s}" for s in phase_c_stats.SEEDS},
            "tars": {"p2": "tar2", "p3_brgen": "tar3"}}  # fmt: skip
MAIN_PROV = {**L4, "checkpoints": RES_PROV["checkpoints"], "tars": RES_PROV["tars"]}
METHODS = ("LaMa", "MAT", "SDXL")


def _count_rows(kind, rng, n=12):
    rows = []
    for i in range(n):
        tp, fp, fn = (int(x) for x in rng.integers(1, 50, 3))
        r = {"uid": f"u{i}", "tp": tp, "fp": fp, "fn": fn, "tn": 100, "pixels": 100 + tp + fp + fn,
             "gt_pixels": tp + fn, "label_pred": "edited"}  # fmt: skip
        if kind == "p3":  # 4 source images, each under the three methods
            r.update(method=METHODS[i % 3], source_id=str(i // 3), cluster=f"COCO/{i // 3}")
        rows.append(r)
    return rows


def _summary(rows):
    return {**rescore.ratios(rescore.pooled_counts(rows)), "images": len(rows)}


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _main_csv_rows(kind, rows):
    """What notebook 17 wrote per image: P2 the labels (a JSON dict), P3 the per-image IoU."""
    if kind == "p2":
        return [{"uid": r["uid"], "labels": json.dumps({"model": r["label_pred"]})} for r in rows]
    out = []
    for r in rows:  # phasec.strip_hist's px_* (tiled.per_image)
        tp, fp, fn, n = r["tp"], r["fp"], r["fn"], r["pixels"]
        out.append({"uid": r["uid"], "px_iou": tp / (tp + fp + fn), "px_share": (tp + fn) / n,
                    "px_pred_share": (tp + fp) / n})  # fmt: skip
    return out


TOTALS_OK = {"pixel_totals_match_images": {"match": True}}


def _rescore_world(folder, rng):
    _l4_world(folder, rng)
    for s in phase_c_stats.SEEDS:
        r2, r3 = _count_rows("p2", rng), _count_rows("p3", rng)
        un = [r for r in r3 if r["method"] != "SDXL"]
        _block(folder, f"s{s}_p2", MAIN_PROV, p2={"all": _summary(r2)})
        p3 = {"all": _summary(r3), "unseen_methods": _summary(un)}
        _block(folder, f"s{s}_p3", MAIN_PROV, p3=p3)
        for kind, rows in (("p2", r2), ("p3", r3)):
            fname = f"rescore_counts_s{s}_{kind}.csv"
            _write(folder / fname, rows)
            _write(folder / rescore.main_csv_name(s, kind), _main_csv_rows(kind, rows))
            _block(folder, f"rescore_s{s}_{kind}", RES_PROV, csv=fname,
                   csv_sha256=registry.sha256(folder / fname), reproduce=TOTALS_OK)  # fmt: skip
    # the timings block shares the main run's provenance
    _block(folder, "timings", MAIN_PROV)


def test_pixel_cis_from_rescore_counts_that_reproduce_the_main_run(tmp_path):
    _rescore_world(tmp_path, np.random.default_rng(5))
    out = phase_c_stats.run(tmp_path, n_boot=200)
    for s in phase_c_stats.SEEDS:
        p2 = out["pixel_ci"][f"s{s}_p2"]
        assert not registry.is_pending(p2), p2
        iou = p2["parts"]["all"]["iou"]
        assert iou["lo"] <= iou["estimate"] <= iou["hi"]
        assert iou["unit"] == "row"
        p3 = out["pixel_ci"][f"s{s}_p3"]["parts"]
        assert p3["unseen_methods"]["iou"]["unit"] == "cluster"  # resampled by source image
        assert p3["unseen_methods"]["iou"]["n"] == 8
        assert p3["all"]["f1"]["n"] == 12
        assert f"rescore_counts_s{s}_p2.csv" in out["inputs"]
    main = json.loads((tmp_path / "block_s42_p2.json").read_text())
    assert out["p2_ci"]["estimate"] == main["p2"]["all"]["iou_edited"]
    assert out["p3_ci"] == out["pixel_ci"]["s42_p3"]["parts"]["unseen_methods"]["iou"]


def test_pixel_cis_stay_pending_unless_every_check_passes(tmp_path):
    _rescore_world(tmp_path, np.random.default_rng(6))
    # s42 P2: a CSV that is not the block's (one pixel changed after the block was written)
    path = tmp_path / "rescore_counts_s42_p2.csv"
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows[0]["fp"] = str(int(rows[0]["fp"]) + 1)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # s123 P2: the CSV is bound to its block, but its counts do not reproduce the main run
    _block(tmp_path, "s123_p2", MAIN_PROV, p2={"all": {"iou_edited": 0.123, "images": 12}})
    # s2026 P3: another checkpoint than the main run's
    blk = json.loads((tmp_path / "block_rescore_s2026_p3.json").read_text())
    blk["_provenance"]["checkpoints"] = {**RES_PROV["checkpoints"], "unified_s2026": "other"}
    (tmp_path / "block_rescore_s2026_p3.json").write_text(json.dumps(blk))
    out = phase_c_stats.run(tmp_path, n_boot=50)
    pix = out["pixel_ci"]
    assert "csv_sha256" in pix["s42_p2"]["why"]
    assert "do not reproduce" in pix["s123_p2"]["why"]
    assert "checkpoint differs" in pix["s2026_p3"]["why"]
    assert registry.is_pending(out["p2_ci"])
    assert not registry.is_pending(pix["s42_p3"])
    assert not registry.is_pending(pix["s2026_p2"])
    (tmp_path / "block_rescore_s123_p3.json").unlink()
    assert phase_c_stats.run(tmp_path, n_boot=50)["pixel_ci"]["s123_p3"]["why"] == "missing"
    # s42 P3: the block did not confirm the pixel totals against its images
    blk = json.loads((tmp_path / "block_rescore_s42_p3.json").read_text())
    blk["reproduce"] = {"pixel_totals_match_images": {"match": False}}
    (tmp_path / "block_rescore_s42_p3.json").write_text(json.dumps(blk))
    assert "pixel totals" in phase_c_stats.run(tmp_path, n_boot=50)["pixel_ci"]["s42_p3"]["why"]
    # s2026 P2: the main run's per-image CSV gone -> its image ids cannot be checked
    (tmp_path / rescore.main_csv_name(2026, "p2")).unlink()
    why = phase_c_stats.run(tmp_path, n_boot=50)["pixel_ci"]["s2026_p2"]["why"]
    assert "per-image CSV" in why


def test_headline_text_prints_an_interval_or_why_it_is_pending():
    # notebook 21 prints the P2 / P3 headlines whether or not the rescore reproduced (a reproduced
    # interval has no 'why'; Graphify, PR #100)
    ci = {"estimate": 0.5204, "lo": 0.51, "hi": 0.53, "unit": "row"}
    assert phase_c_stats.headline_text(ci) == "0.5204 [0.5100, 0.5300]"
    assert phase_c_stats.headline_text(registry.pending("x.csv", "missing")) == "PENDING (missing)"


def test_reproduced_pixel_cis_print_in_notebook_21(tmp_path):
    _rescore_world(tmp_path, np.random.default_rng(9))
    out = phase_c_stats.run(tmp_path, n_boot=50)
    assert not registry.is_pending(out["p2_ci"])
    assert phase_c_stats.headline_text(out["p2_ci"]).count("[") == 1
    assert "not checked" in out["pixel_ci"]["s42_p2"]["checked"]
    assert out["pixel_ci"]["s42_p3"]["checked"].startswith("pooled counts, image ids, each image")


def _matrix_rows(stats):
    from reporting import tables

    return {tables.PHASE_C_TABLE: tables.phase_c(stats)}


def test_matrix_rows_with_a_ci_rule_print_an_interval_never_a_bare_number(tmp_path):
    from reporting import results_md

    _rescore_world(tmp_path, np.random.default_rng(11))
    all_rows = _matrix_rows(phase_c_stats.run(tmp_path, n_boot=100))
    ci_rows = [m for m in results_md.matrix(all_rows) if m["ci"] is not None]
    assert {m["experiment"].split(",")[0] for m in ci_rows} == {
        "P1 cross-generator detection",
        "P2 edit localization",
    }
    text = results_md.render(all_rows, {}, "now")
    for m in results_md.matrix(all_rows):
        cell = results_md._value_text(m["value"], m["ci"])
        if m["ci"] is not None:
            lo, hi = m["ci"]
            assert lo <= m["value"] <= hi
            assert cell.endswith("]")
            assert "[" in cell
            assert cell in text
    # every *_estimate row in MATRIX is one with a CI rule
    for _, _, table, _, metric, _ in results_md.MATRIX:
        if metric.endswith("_estimate"):
            assert table == "phase_c_test"


def test_a_missing_or_pending_interval_prints_ci_pending():
    from reporting import results_md

    est = {"table": "phase_c_test", "row": "P2 unified_s42 all", "metric": "iou_estimate",
           "value": 0.52, "source": "x.csv", "sha256": "ab"}  # fmt: skip
    lo = {**est, "metric": "iou_lo", "value": registry.pending("x.csv", "not reproduced")}
    hi = {**est, "metric": "iou_hi", "value": 0.53}
    for rows in ([est], [est, lo, hi]):
        m = [r for r in results_md.matrix({"phase_c_test": rows}) if r["value"] == 0.52][0]
        assert m["ci"] == results_md.CI_PENDING
        assert results_md._value_text(m["value"], m["ci"]) == "0.5200 [CI PENDING]"
    # a verdict or p-value row carries no CI
    assert results_md._ci({}, "phase_c_test", "P1 detection", "vs_probe_p_holm") is None


def test_seed_summary_rows_list_each_block_file_and_its_hash(tmp_path):
    _rescore_world(tmp_path, np.random.default_rng(12))
    stats = phase_c_stats.run(tmp_path, n_boot=50)
    rows = [r for r in _matrix_rows(stats)["phase_c_test"] if r["row"].startswith("seeds ")]
    assert len(rows) == 6
    for r in rows:
        kind = r["row"].split()[1].split("_")[0]
        files = [f"block_s{s}_{kind}.json" for s in phase_c_stats.SEEDS]
        assert r["source"] == ", ".join(files)  # Drive-relative; tmp_path has no runs/ part
        assert r["sha256"] == ", ".join(registry.sha256(tmp_path / f) for f in files)
        assert "PENDING" not in r["sha256"]
    (tmp_path / "block_s123_p2.json").unlink()
    rows = _matrix_rows(phase_c_stats.run(tmp_path, n_boot=50))["phase_c_test"]
    p2 = [r for r in rows if r["row"] == "seeds p2_iou_edited"]
    assert all(r["sha256"] == "" for r in p2)  # a missing block leaves the row PENDING


# ------------------------------------------- detection seeds 123 and 2026 (amendment 8 Dec 2026)
L4_42 = {**L4, "checkpoints": {"detection": "ck42"}, "tars": {"p1_subset": "tar"},
         "probes": {"probe_detection.pt": "probe"}}  # fmt: skip
T1A = {"code": {"src": "t1a"}, "gpu": {"gpu": "L4"}, "hardware_label": "L4 bf16",
       "tar": "tar", "probe": "probe"}  # fmt: skip


def _det_world(folder, rng, prov_by_seed=None):
    """The L4 world with seed 42's detection block carrying its provenance, plus notebook 23's
    blocks and CSVs for seeds 123 and 2026 (another code tree, as in the real run)."""
    _l4_world(folder, rng)
    det42 = json.loads((folder / "block_det_p1.json").read_text())
    _block(folder, "det_p1", {**L4_42, **{k: v for k, v in det42["_provenance"].items()
                                          if k == "code"}}, **{k: v for k, v in det42.items()
                                                               if k != "_provenance"})  # fmt: skip
    for s in phase_c_stats.DET_SEEDS:
        fname = phase_c_stats.DET_SEED_CSV[s]
        table = _p1_csv(folder, fname, ["detection", "detection_probe"], rng)
        prov = {**T1A, "checkpoint": f"ck{s}", **(prov_by_seed or {}).get(s, {})}
        _block(folder, phase_c_stats.DET_SEED_BLOCK[s], prov, seed=s, table=table, csv=fname,
               csv_sha256=registry.sha256(folder / fname))  # fmt: skip


def test_detection_seeds_reported_with_cis_and_seed_summary(tmp_path):
    _det_world(tmp_path, np.random.default_rng(5))
    out = phase_c_stats.run(tmp_path, n_boot=50)
    det = out["detection_seeds"]
    assert det["hardware"] == "L4 bf16"
    for s in (42, *phase_c_stats.DET_SEEDS):
        for v in ("raw", "harmonized"):
            ci = det["per_seed"][s][v]["mean_acc"]
            assert ci["lo"] <= ci["estimate"] <= ci["hi"]
    assert det["per_seed"][42]["raw"]["mean_acc"] == out["p1"]["detection"]["raw"]["mean_acc"]
    for v in ("raw", "harmonized"):
        vals = [det["per_seed"][s][v]["block_mean_acc"] for s in (42, 123, 2026)]
        from reporting import stats

        assert det["seeds"][v] == stats.seed_summary(vals)
    for name in ("t1a_det_p1_s123", "p1_detection_seed2026.csv"):
        assert det["inputs"][name]["sha256"]


def test_seed_42_and_holm_are_unchanged_by_the_new_seeds(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _det_world(a, np.random.default_rng(6))
    _det_world(b, np.random.default_rng(6))
    for s in phase_c_stats.DET_SEEDS:  # b: no notebook 23 files at all
        (b / f"block_{phase_c_stats.DET_SEED_BLOCK[s]}.json").unlink()
        (b / phase_c_stats.DET_SEED_CSV[s]).unlink()
    oa, ob = phase_c_stats.run(a, n_boot=30), phase_c_stats.run(b, n_boot=30)
    assert json.dumps(oa["p1"], sort_keys=True, default=str) == \
        json.dumps(ob["p1"], sort_keys=True, default=str)  # fmt: skip
    assert oa["seeds"] == ob["seeds"]
    from reporting import tables

    pa, pb = tables.phase_c(oa), tables.phase_c(ob)
    assert [(r["row"], r["metric"], r["version"], r["value"]) for r in pa] == \
        [(r["row"], r["metric"], r["version"], r["value"]) for r in pb]  # fmt: skip
    assert [r["value"] for r in tables.risk_coverage(oa)] == \
        [r["value"] for r in tables.risk_coverage(ob)]  # fmt: skip
    assert registry.is_pending(ob["detection_seeds"]["per_seed"][123])
    assert registry.is_pending(ob["detection_seeds"]["seeds"]["raw"])


@pytest.mark.parametrize(
    ("prov", "why"),
    [
        ({"tar": "other"}, "P1 tar differs"),
        ({"probe": "other"}, "CLIP probe differs"),
        ({"checkpoint": "ck42"}, "checkpoint is seed 42's"),
    ],
)
def test_detection_seed_provenance_mismatch_is_pending(tmp_path, prov, why):
    _det_world(tmp_path, np.random.default_rng(7), {123: prov})
    det = phase_c_stats.run(tmp_path, n_boot=20)["detection_seeds"]
    assert why in det["per_seed"][123]["why"]
    assert not registry.is_pending(det["per_seed"][2026])
    assert registry.is_pending(det["seeds"]["raw"])


def test_detection_seed_csv_must_be_the_one_its_block_wrote(tmp_path):
    _det_world(tmp_path, np.random.default_rng(8))
    _p1_csv(tmp_path, "p1_detection_seed2026.csv", ["detection", "detection_probe"],
            np.random.default_rng(99))  # rewritten after the block  # fmt: skip
    det = phase_c_stats.run(tmp_path, n_boot=20)["detection_seeds"]
    assert "csv_sha256" in det["per_seed"][2026]["why"]
    (tmp_path / "p1_detection_seed123.csv").unlink()
    det = phase_c_stats.run(tmp_path, n_boot=20)["detection_seeds"]
    assert det["per_seed"][123]["PENDING"] == "p1_detection_seed123.csv"


def test_detection_seeds_table_rows_and_sources(tmp_path):
    from reporting import tables

    _det_world(tmp_path, np.random.default_rng(9))
    out = phase_c_stats.run(tmp_path, n_boot=20)
    rows = tables.detection_seeds(out)
    assert {r["table"] for r in rows} == {"detection_seeds"}
    assert len(rows) == 3 * 2 * 4 + 2 * 2
    s42 = next(r for r in rows if r["row"] == "P1 detection seed 42")
    p42 = next(r for r in tables.phase_c(out) if r["source"] == "p1_detection_seed42.csv")
    assert (s42["source"], s42["sha256"]) == (p42["source"], p42["sha256"])
    mean = [r for r in rows if r["metric"] == "mean_acc_mean"]
    assert all(len(r["sha256"].split(", ")) == 3 for r in mean)
    assert mean[0]["source"].endswith("block_t1a_det_p1_s2026.json")
    assert not any(registry.is_pending(r["value"]) for r in rows)
    assert all(registry.is_pending(r["value"]) for r in tables.detection_seeds({}))
