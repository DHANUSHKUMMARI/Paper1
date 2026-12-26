"""reporting.r3 and the r3_sida table (notebook 20; R3 post hoc, 25 Dec 2026), on fake files."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from reporting import r3, registry, tables

METHODS = ("SDXL", "BrushNet", "PowerPaint", "SDXL", "BrushNet", "PowerPaint")
OURS = [  # (tp, fp, fn, label) per image; pixels 100
    (30, 5, 10, "edited"), (0, 2, 40, "authentic"), (20, 0, 5, "edited"),
    (10, 10, 10, "edited"), (5, 1, 30, "authentic"), (25, 5, 5, "edited"),
]  # fmt: skip
SIDA = {  # per head: (tp, fp, fn, label)
    "sida": [(10, 20, 30, "edited"), (5, 5, 35, "authentic"), (2, 8, 23, "authentic"),
             (8, 2, 12, "edited"), (0, 10, 35, "authentic"), (20, 10, 10, "edited")],
    "sida_gated": [(10, 20, 30, "edited"), (0, 0, 40, "authentic"), (0, 0, 25, "authentic"),
                   (8, 2, 12, "edited"), (0, 0, 35, "authentic"), (20, 10, 10, "edited")],
}  # fmt: skip
PIXELS = 100


def _pooled(c):
    return sum(x[0] for x in c) / sum(x[0] + x[1] + x[2] for x in c)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _ours_rows(kind: str) -> list[dict]:
    return [
        {"uid": f"{kind}/{i}", "method": METHODS[i], "cluster": f"src{i // 2}",
         "label_pred": lab, "tp": tp, "fp": fp, "fn": fn, "pixels": PIXELS,
         "gt_pixels": tp + fn}
        for i, (tp, fp, fn, lab) in enumerate(OURS)
    ]  # fmt: skip


def _sida_row(kind: str, i: int, c) -> dict:
    tp, fp, fn, lab = c
    if kind == "p2":
        return {"uid": f"{kind}/{i}", "label_pred": lab, "tp": tp, "fp": fp, "fn": fn}
    den = tp + fp + fn
    return {"uid": f"{kind}/{i}", "label_pred": lab, "px_iou": tp / den if den else 0,
            "px_share": (tp + fn) / PIXELS, "px_pred_share": (tp + fp) / PIXELS}  # fmt: skip


def _world(root: Path, *, break_p3: bool = False, subset: bool = False) -> Path:
    d = root / "r3"
    d.mkdir(parents=True)
    for kind in ("p3", "p2"):
        heads = {}
        for head, counts in SIDA.items():
            _write_csv(d / f"r3_{kind}_{head}_counts.csv",
                       [_sida_row(kind, i, c) for i, c in enumerate(counts)])  # fmt: skip
            iou = _pooled(counts) + (0.01 if break_p3 and kind == "p3" else 0)
            heads[head] = {kind: {"all": {"iou_edited": iou}},
                           "csv": f"r3_{kind}_{head}_counts.csv"}  # fmt: skip
        block = {"heads": heads, "subset": subset and kind == "p3"}
        (d / f"block_r3_{kind}.json").write_text(json.dumps(block))
    result = {
        "session": {"gpu_name": "NVIDIA L4"},
        "results": {
            "r3_fidelity": {
                "authors_code": {"ciou": 0.4269, "images": 2000, "env": {"precision": "bf16"}},
                "authors_class_mean_accuracy": 95.1,
                "setup_check": {
                    "iou_difference_points": -1.11, "class_mean_accuracy_difference_points": 1.6,
                    "pass": True,
                    "published": {"table2_overall_accuracy": 93.5,
                                  "table3_tampered": {"iou": 43.8}},
                    "tolerance": {"iou_points": 5.0, "class_mean_accuracy_points": 3.0},
                },
                "carried_over": {"label": "fidelity block carried over from commit abc"},
            },
            "r3_p3b": {"heads": {
                "sida": {"p3b": {"images": 60, "acc": 0.9, "macro_f1": 0.88,
                                 "tampered_pixels": {"images": 20, "iou_edited": 0.52}}},
                "sida_gated": {"p3b": {"tampered_pixels": {"iou_edited": 0.50}}},
            }},
        },
    }  # fmt: skip
    (d / r3.RESULT).write_text(json.dumps(result))
    plan = {"seconds_per_image": 68.3, "projected_r3_total_cu": 37.5, "cap_cu": 15.0}
    partb = {"status": "not run (budget)", "counts": {"described": 21}, "list": {"images": 486},
             "plan": plan}  # fmt: skip
    (d / r3.PARTB).write_text(json.dumps(partb))
    return d


def _run(d: Path, **kw):
    return r3.run(d, _ours_rows("p2"), _ours_rows("p3"), n_boot=200, **kw)


def test_csv_name_follows_the_block(tmp_path):
    block = {"data": {"heads": {"sida": {"csv": "other.csv"}}}}
    assert r3.csv_name(block, "p3", "sida") == "other.csv"
    assert r3.csv_name(block, "p3", "sida_gated") == "r3_p3_sida_gated_counts.csv"
    assert r3.csv_name(registry.pending("x"), "p2", "sida") == "r3_p2_sida_counts.csv"


def test_rebuilt_counts_round_trip():
    rows = [_sida_row("p3", i, c) for i, c in enumerate(SIDA["sida"])]
    got = r3.counts_rebuilt(rows, dict.fromkeys((r["uid"] for r in rows), PIXELS))
    assert [got[r["uid"]] for r in rows] == [c[:3] for c in SIDA["sida"]]


def test_localization_values_and_pairing(tmp_path):
    res = _run(_world(tmp_path))
    p3 = res["results"]["p3"]["parts"]
    ours_gated = [(tp, fp, fn) if lab == "edited" else (0, 0, tp + fn) for tp, fp, fn, lab in OURS]
    g = p3["p3"]["gated"]
    assert g["ours"] == pytest.approx(_pooled(ours_gated))
    assert g["sida"] == pytest.approx(_pooled(SIDA["sida_gated"]))
    assert g["diff"]["estimate"] == pytest.approx(g["ours"] - g["sida"])
    assert g["diff"]["lo"] <= g["diff"]["estimate"] <= g["diff"]["hi"]
    assert g["unit"] == "BR-Gen source image"
    a = p3["p3"]["mask always"]
    assert a["ours"] == pytest.approx(_pooled(OURS))
    assert a["sida"] == pytest.approx(_pooled(SIDA["sida"]))
    # the unseen-editor part leaves out SDXL (a training editor)
    keep = [i for i, m in enumerate(METHODS) if m != r3.SEEN_EDITOR]
    assert p3["p3u"]["mask always"]["images"] == len(keep) == 4
    assert p3["p3u"]["mask always"]["ours"] == pytest.approx(_pooled([OURS[i] for i in keep]))
    p2 = res["results"]["p2"]
    assert set(p2["parts"]) == {"p2"}
    assert p2["parts"]["p2"]["gated"]["unit"] == "image"
    assert p2["called"] == {"images": 6, "ours": pytest.approx(4 / 6), "sida": pytest.approx(3 / 6)}


def test_records_fidelity_p3b_partb_and_hardware(tmp_path):
    res = _run(_world(tmp_path))
    f = res["fidelity"]
    assert f["ciou"] == pytest.approx(42.69)
    assert f["pass"] is True
    assert (f["ciou_published"], f["accuracy_published"]) == (43.8, 93.5)
    assert (f["ciou_tolerance"], f["accuracy_tolerance"]) == (5.0, 3.0)
    assert f["carried_over"].startswith("fidelity block carried over")
    assert res["hardware"] == "NVIDIA L4 bf16"
    assert res["p3b"]["tampered_iou_gated"] == 0.50
    assert res["p3b"]["acc"] == 0.9
    assert res["partb"]["status"] == "not run (budget)"
    assert res["partb"]["described"] == 21


def test_csv_that_does_not_reproduce_its_block_is_pending(tmp_path):
    res = _run(_world(tmp_path, break_p3=True))
    assert registry.is_pending(res["results"]["p3"])
    assert not registry.is_pending(res["results"]["p2"])


def test_missing_rows_and_files_are_pending(tmp_path):
    d = _world(tmp_path)
    res = r3.run(d, _ours_rows("p2"), _ours_rows("p3")[:-1], n_boot=200)
    assert registry.is_pending(res["results"]["p3"])
    res = r3.run(d, registry.pending("x.csv"), _ours_rows("p3"), n_boot=200)
    assert registry.is_pending(res["results"]["p2"])
    empty = r3.run(tmp_path / "none", _ours_rows("p2"), _ours_rows("p3"), n_boot=200)
    assert all(registry.is_pending(empty[k]) for k in ("fidelity", "p3b", "partb"))
    assert all(registry.is_pending(v) for v in empty["results"].values())


def test_table_rows(tmp_path):
    res = _run(_world(tmp_path))
    rows = tables.r3_sida({"r3": res})
    assert rows
    assert not tables.pending_rows(rows)
    assert {r["table"] for r in rows} == {tables.R3_TABLE}
    assert all(r["source"].startswith("runs/r3/") for r in rows)
    assert all(len(r["sha256"]) == 64 for r in rows)
    assert {r["hardware"] for r in rows} == {"NVIDIA L4 bf16"}
    by = {(r["row"], r["metric"]): r["value"] for r in rows}
    key = (f"{res['results']['p3']['labels']['p3']}: gated", "diff_iou_edited_estimate")
    assert by[key] == pytest.approx(
        res["results"]["p3"]["parts"]["p3"]["gated"]["diff"]["estimate"]
    )
    assert by[("Part B (explanations)", "status")] == "not run (budget)"
    caption = tables.r3_sida_caption(res)
    assert "SDXL" in caption
    assert "NVIDIA L4 bf16" in caption
    miss = tables.r3_sida({})
    assert len(miss) == 1
    assert registry.is_pending(miss[0]["value"])


def test_labels_follow_what_was_scored(tmp_path):
    full = _run(_world(tmp_path / "a"))
    assert full["results"]["p3"]["labels"] == {
        "p3": "P3 BR-Gen, all 6",
        "p3u": "P3 BR-Gen, unseen editors (4)",
    }
    assert full["results"]["p2"]["labels"] == {"p2": "P2 rest, 6"}
    sub = _run(_world(tmp_path / "b", subset=True))
    labels = sub["results"]["p3"]["labels"]
    assert labels["p3"] == "P3 BR-Gen, seeded subset of 6 (budget fallback)"
    assert labels["p3u"] == "P3 BR-Gen, unseen editors (4, subset)"
    rows = tables.r3_sida({"r3": sub})
    assert not any("BR-Gen, all" in r["row"] for r in rows)
    assert r3.part_label("p3", 6000, False) == r3.PARTS["p3"]
    assert r3.part_label("p3u", 4800, False) == r3.PARTS["p3u"]
    assert r3.part_label("p2", 1948, False) == r3.PARTS["p2"]


def test_v2_note_placeholder_version_picks_the_named_row():
    from reporting import results_md

    rows = {
        "efficiency": [
            {"row": "unified", "metric": "gflops_per_image_p1", "value": "732.9", "version": "raw"},
            {
                "row": "unified",
                "metric": "gflops_per_image_p1",
                "value": "662.0",
                "version": "harmonized",
            },
        ]
    }
    assert results_md._note_value(rows, "efficiency::unified::gflops_per_image_p1::.0f") == "733"
    spec = "efficiency::unified::gflops_per_image_p1::.0f::harmonized"
    assert results_md._note_value(rows, spec) == "662"
