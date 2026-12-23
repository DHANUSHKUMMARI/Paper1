"""P2 on the other 80% (reporting/p2rest.py; ANALYSIS_PLAN amendment of 23 Dec 2026)."""

import json

import numpy as np
import pytest

from eviground.eval import rescore
from eviground.eval.devsplit import file_list_sha256
from reporting import ablation2 as a2
from reporting import baselines as bl
from reporting import p2rest, registry, results_md, stats, tables
from tests.test_reporting_ablation2 import BOOT, FULL_CSV, _csv, world  # noqa: F401

SIZES = (40, 8, 32)
DEV = [f"p2/{i}" for i in range(0, 40, 5)] + ["p1/x", "p1/y"]  # 8 P2 uids, two others


def _dev_file(folder, uids=DEV, sha=None):
    ck = folder / "checkpoints"
    ck.mkdir(exist_ok=True)
    (ck / p2rest.DEV_FILE).write_text(
        json.dumps({"dev_uids": uids, "dev_sha256": sha or file_list_sha256(uids)})
    )
    return ck


def _seed_csvs(folder, main):
    """Seeds 123 and 2026: the seed-42 rows, slightly shifted, as their own count CSVs."""
    rows42 = registry.read_csv(folder / FULL_CSV["p2"])
    for seed, d in ((123, 1), (2026, -1)):
        rows = [{**r, "tp": int(r["tp"]) + d} for r in rows42]
        name = f"p2_unified_s{seed}.csv"
        _csv(folder / name, rows)
        main["pixel_ci"][f"s{seed}_p2"] = {"csv": name}
        main["inputs"][name] = {"sha256": registry.sha256(folder / name)}


def _trufor(folder, worse=15):
    rows42 = registry.read_csv(folder / FULL_CSV["p2"])
    rows = [
        {
            "uid": r["uid"],
            "label_pred": "edited" if i % 3 else "real",
            "tp": int(r["tp"]) - worse,
            "fp": int(r["fp"]) + worse,
            "fn": int(r["fn"]) + worse,
            "tn": 1000,
        }
        for i, r in enumerate(rows42)
    ]
    name = "t1c_p2_trufor_counts.csv"
    _csv(folder / name, rows)
    got = rescore.ratios(rescore.pooled_counts(rows))
    block = {
        "_provenance": {
            "code": {"src": "t" * 40},
            "hardware": {"gpu": "NVIDIA L4", "dtype": "float32"},
        },
        "csv": name,
        "csv_sha256": registry.sha256(folder / name),
        "p2": {
            "all": {
                "images": len(rows),
                "image_acc_edited": float(np.mean([r["label_pred"] == "edited" for r in rows])),
                **{k: got[k] for k in ("iou_edited", "f1_pooled")},
            }
        },
    }
    (folder / f"block_{bl.P2_COUNTS_BLOCK}.json").write_text(json.dumps(block))


@pytest.fixture
def full(world):  # noqa: F811
    folder, main = world
    rows = registry.read_csv(folder / FULL_CSV["p2"])
    _csv(folder / FULL_CSV["p2"], [{**r, "label_pred": "edited"} for r in rows])
    main["inputs"][FULL_CSV["p2"]] = {"sha256": registry.sha256(folder / FULL_CSV["p2"])}
    _seed_csvs(folder, main)
    _trufor(folder)
    blk = json.loads((folder / f"block_{a2.BLOCKS['p2']}.json").read_text())
    blk["_provenance"]["full_model"]["p2"]["tar"] = blk["_provenance"]["tars"]["p2"]
    main["ablation2"] = a2.run(folder, main, **BOOT)
    assert not registry.is_pending(main["ablation2"]["result"])
    return folder, main


def test_load_dev_checks_hashes(tmp_path):
    ck = _dev_file(tmp_path)
    assert p2rest.load_dev(ck, expected=None)["uids"] == frozenset(DEV)
    assert registry.is_pending(p2rest.load_dev(ck))  # not the tagged list
    assert registry.is_pending(p2rest.load_dev(_dev_file(tmp_path, sha="0" * 64), expected=None))
    assert registry.is_pending(p2rest.load_dev(tmp_path / "missing", expected=None))


def test_split_rows_counts():
    rows = [{"uid": f"p2/{i}"} for i in range(40)]
    rest = p2rest.split_rows(rows, frozenset(DEV), SIZES)
    assert len(rest) == 32
    assert not {r["uid"] for r in rest} & set(DEV)
    assert registry.is_pending(p2rest.split_rows(rows, frozenset(DEV), (40, 9, 31)))
    assert registry.is_pending(p2rest.split_rows(rows + rows[:1], frozenset(DEV), SIZES))
    assert len(p2rest.split_rows(rows, frozenset(DEV), None)) == 32


def test_run_reproduces_the_same_code_on_the_rest(full):
    folder, main = full
    out = p2rest.run(folder, main, _dev_file(folder), expected=None, sizes=SIZES, **BOOT)
    rows = registry.read_csv(folder / FULL_CSV["p2"])
    rest = [r for r in rows if r["uid"] not in DEV]
    e = out["ours"][42]
    assert e["images"] == 32
    assert e["iou"]["estimate"] == pytest.approx(rescore.pooled_iou(rest))
    assert out["seeds"]["iou"]["n_seeds"] == 3
    t = out["trufor"]
    assert not registry.is_pending(t)
    assert t["images"] == 32
    assert t["paired"]["iou_edited"]["estimate"] > 0  # TruFor made worse
    fam = out["ablation2"]["result"]["family"]
    p2 = [c for c in fam if c["protocol"] == "P2"]
    assert [c["n"] for c in p2] == [32, 32]
    assert all(c["two_sd"] == pytest.approx(2 * out["seeds"][c["metric"]]["std"]) for c in p2)
    assert all("verdict_fixed_two_sd" in c for c in p2)
    holm = stats.holm([c["p"] for c in fam])
    assert [c["p_holm"] for c in fam] == holm
    others = {c["id"]: c for c in main["ablation2"]["result"]["family"] if c["protocol"] != "P2"}
    for c in fam:
        if c["protocol"] != "P2":
            assert c["diff"] == others[c["id"]]["diff"]  # P1 and P3 unchanged


def test_tables_and_matrix_row(full):
    folder, main = full
    main["p2_rest"] = p2rest.run(
        folder, main, _dev_file(folder), expected=None, sizes=SIZES, **BOOT
    )
    rows = tables.p2_rest(main)
    assert not tables.pending_rows(rows)
    names = {(r["row"], r["metric"]) for r in rows}
    assert ("P2 unified_s42 rest", "iou_estimate") in names
    assert ("seeds p2_iou_rest", "mean") in names
    assert ("TruFor P2 rest", "iou_edited") in names
    a2r = tables.ablation2_rest(main)
    assert {r["table"] for r in a2r} == {"ablation2_rest"}
    assert not tables.pending_rows(a2r)
    assert any(r["metric"] == "two_sd_fixed" for r in a2r)
    built = {"p2_rest": rows}
    extra = [
        m for m in results_md.matrix(built, {"p2_rest": "x"}) if "other 80%" in m["experiment"]
    ]
    assert len(extra) == 1
    assert extra[0]["value"] == main["p2_rest"]["ours"][42]["iou"]["estimate"]
    assert not any("other 80%" in m["experiment"] for m in results_md.matrix(built))
    shown = [m["experiment"] for m in results_md.matrix(built, {"p2_rest": "x"})]
    assert any("(secondary;" in e for e in shown)  # the full-set row is relabelled, not dropped
    assert "P2 edit localization, unseen editors, test (Phase C)" not in shown
    assert "P2 edit localization, unseen editors, test (Phase C)" in [
        m["experiment"] for m in results_md.matrix(built)
    ]  # the tag render is unchanged


def test_pending_without_dev_file(full):
    folder, main = full
    out = p2rest.run(folder, main, folder / "nowhere", expected=None, sizes=SIZES, **BOOT)
    assert registry.is_pending(out["dev"])
    main["p2_rest"] = out
    assert tables.pending_rows(tables.p2_rest(main))
    assert tables.pending_rows(tables.ablation2_rest(main))
