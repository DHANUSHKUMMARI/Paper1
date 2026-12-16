"""Our P4, P5 and CC in notebook 20 (ANALYSIS_PLAN amendment of 16 Dec 2026), on fake blocks."""

import csv
import json

import numpy as np
import pytest

from eviground.eval import perturb, phasec
from reporting import registry, results_md, robustness, tables

BOOT = {"n_boot": 50}
CODE_MAIN = {"src": "e" * 40, "configs": "c" * 40}
PROV = {"code": CODE_MAIN, "hardware_label": "L4 bf16"}
MAIN = {"hardware": {"hardware": "L4 bf16", "code": CODE_MAIN}, "inputs": {}}
CONDS = robustness.CONDITIONS


def _csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _json(path, obj):
    path.write_text(json.dumps(obj))


def _probs(p):
    return json.dumps({"real": p, "generated": 1 - p, "edited": 0.0})


def _parsed(rows):
    return [{**r, "probs": json.loads(r["probs"])} for r in rows]


def _p4(folder, rng):
    rows = [
        {"uid": f"p4/{i}", "label": ("real", "generated")[i % 2], "head": h, "probs": _probs(p)}
        for h in robustness.P4_HEADS
        for i, p in enumerate(rng.random(40))
    ]
    _csv(folder / "p4_seed42.csv", rows)
    parsed = _parsed(rows)
    block = {h: phasec.p4_summary(parsed, h) for h in robustness.P4_HEADS}
    _json(folder / "block_p4.json", {**block, "csv": "p4_seed42.csv", "_provenance": PROV})


def _p5_det(folder, rng, levels=perturb.LEVELS):
    rows = [
        {
            "uid": f"g/{i}",
            "head": "detection",
            "condition": c,
            "source": "genimage/sd14",
            "label": ("real", "generated")[i % 2],
            "probs": _probs(float(rng.random())),
        }
        for c in CONDS
        for i in range(30)
    ]
    _csv(folder / "p5_detection_seed42.csv", rows)
    _json(
        folder / "block_p5_det.json",
        {
            "p5": phasec.p5_summary(_parsed(rows)),
            "levels": levels,
            "csv": "p5_detection_seed42.csv",
            "_provenance": PROV,
        },
    )


def _p5_uni(folder, rng):
    rows, summary = [], {}
    for c in CONDS:
        sel = []
        for i in range(20):
            f1 = "" if i == 0 else float(rng.random())
            sel.append(
                {
                    "uid": f"d/{i}",
                    "head": "unified",
                    "condition": c,
                    "source": "diffseg30k_heldout",
                    "label": "edited",
                    "label_pred": ("edited", "real")[int(rng.random() < 0.3)],
                    "px_f1": f1,
                    "px_iou": "" if f1 == "" else f1 / 2,
                }
            )
        rows += sel
        f1s = [r["px_f1"] for r in sel if r["px_f1"] != ""]
        summary[c] = {
            "diffseg30k": {
                "images": len(sel),
                "image_acc_edited": float(np.mean([r["label_pred"] == "edited" for r in sel])),
                "mean_f1_per_image": float(np.mean(f1s)),
                "iou_edited": 0.4,
                "f1_pooled": 0.55,
                "auc_pixel": 0.8,
            }
        }
    _csv(folder / "p5_unified_seed42.csv", rows)
    _json(
        folder / "block_p5_uni.json",
        {
            "p5": {"unified": summary},
            "levels": perturb.LEVELS,
            "csv": "p5_unified_seed42.csv",
            "_provenance": PROV,
        },
    )


def _cc_regions():
    """Region records as notebook 17 writes them: 2 parts, edited and real labels, one image
    with a flagged mask, unscored regions (no tokens) and a part-less row."""
    recs = []
    for n in range(60):
        part = ("brgen", "real", None)[n % 3]
        scored = n % 7 != 0
        recs.append({
            "uid": f"u{n // 2}", "region": f"E{n % 2}", "part": part,
            "label": "real" if part == "real" else "edited", "flagged_mask": n in (4, 5),
            "scored": scored, "passed": (n % 4 == 0) if scored else None,
            "drop": 0.3 if scored else None, "random_drop": 0.1 if scored else None,
        })  # fmt: skip
    return recs


def _cc(folder, code=CODE_MAIN, recs=None, block_recs=None):
    from eviground.explain import cc as ccmod

    recs = _cc_regions() if recs is None else recs
    block_recs = recs if block_recs is None else block_recs
    keep = [r for r in block_recs if not r["flagged_mask"]]
    parts = sorted({r["part"] for r in block_recs}, key=str)
    with open(folder / "cc_regions_seed42.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted(recs[0]))
        w.writeheader()
        w.writerows(recs)
    _json(
        folder / "block_cc.json",
        {
            "all": ccmod.cc_summary(keep),
            "edited_images_only": ccmod.cc_summary([r for r in keep if r["label"] == "edited"]),
            "all_incl_flagged": ccmod.cc_summary(block_recs),
            "by_part": {
                p: ccmod.cc_summary([r for r in keep if r["part"] == p]) for p in parts
            },
            "images_with_regions": len({r["uid"] for r in block_recs}),
            "rule": {"delta": 0.2, "min_token_share": 0.25, "n_random": 10},
            "csv": "cc_regions_seed42.csv",
            "_provenance": {**PROV, "code": code},
        },
    )


def _world(folder, seed=0):
    rng = np.random.default_rng(seed)
    _p4(folder, rng)
    _p5_det(folder, rng)
    _p5_uni(folder, rng)
    _cc(folder)


def test_every_block_is_read_and_reproduced(tmp_path):
    _world(tmp_path)
    res = robustness.run(tmp_path, MAIN, **BOOT)
    for name in robustness.BLOCKS:
        assert not registry.is_pending(res["results"][name]), (name, res["results"][name])
        assert res["blocks"][name]["file"] == f"block_{name}.json"
    det = res["results"]["p5_det"]["conditions"]
    assert list(det) == list(CONDS)
    assert CONDS[0] == "clean"
    assert len(CONDS) == 13
    for c in det.values():
        assert c["acc"]["ci"]["estimate"] == pytest.approx(c["acc"]["value"], abs=1e-12)
    uni = res["results"]["p5_uni"]["conditions"]["noise_20"]
    est = uni["image_acc_edited"]["ci"]["estimate"]
    assert est == pytest.approx(uni["image_acc_edited"]["value"], abs=1e-12)
    assert uni["iou_edited"] == 0.4
    assert "ci" not in str(uni["iou_edited"])
    p4 = res["results"]["p4"]["heads"]["unified"]
    assert p4["images"] == 40
    assert p4["acc"]["ci"]["estimate"] == pytest.approx(p4["acc"]["value"], abs=1e-12)
    from eviground.explain import cc as ccmod

    recs = _cc_regions()
    keep = [r for r in recs if not r["flagged_mask"]]
    got = res["results"]["cc"]
    want = ccmod.cc_summary(keep)
    for k in robustness.CC_KEYS:
        assert got["all"][k] == want[k], k
    assert set(got["by_part"]) == {"brgen", "real", "null"}
    assert got["all_incl_flagged"]["regions"] == 60


def test_cc_is_pending_when_its_csv_is_missing_or_differs(tmp_path):
    _world(tmp_path)
    (tmp_path / "cc_regions_seed42.csv").unlink()
    r = robustness.run(tmp_path, MAIN, **BOOT)["results"]["cc"]
    assert registry.is_pending(r)
    recs = _cc_regions()
    changed = [dict(x) for x in recs]
    changed[1]["passed"] = not changed[1]["passed"]
    _cc(tmp_path, recs=changed, block_recs=recs)
    r = robustness.run(tmp_path, MAIN, **BOOT)["results"]["cc"]
    assert registry.is_pending(r)
    assert robustness.CC_DIFFERS in r["why"]
    _cc(tmp_path, recs=recs[:-2], block_recs=recs)
    r = robustness.run(tmp_path, MAIN, **BOOT)["results"]["cc"]
    assert registry.is_pending(r)
    assert robustness.CC_DIFFERS in r["why"]


def test_a_csv_that_does_not_reproduce_its_block_is_pending(tmp_path):
    _world(tmp_path)
    path = tmp_path / "p5_detection_seed42.csv"
    rows = list(csv.DictReader(open(path, newline="")))
    rows[0]["probs"] = _probs(1.0 - json.loads(rows[0]["probs"])["real"])
    _csv(path, rows)
    r = robustness.run(tmp_path, MAIN, **BOOT)["results"]["p5_det"]
    assert registry.is_pending(r)
    assert "does not recompute its block (clean" in r["why"]


def test_other_levels_are_pending(tmp_path):
    _world(tmp_path)
    _p5_det(tmp_path, np.random.default_rng(1), levels={**perturb.LEVELS, "noise": (0.01, 0.03)})
    res = robustness.run(tmp_path, MAIN, **BOOT)["results"]
    assert "pre-registered" in res["p5_det"]["why"]
    assert not registry.is_pending(res["p5_uni"])


def test_blocks_not_from_the_main_run_are_pending_and_mixed_code_stops(tmp_path):
    _world(tmp_path)
    other = {**MAIN, "hardware": {"hardware": "L4 bf16", "code": {"src": "f" * 40}}}
    res = robustness.run(tmp_path, other, **BOOT)["results"]
    assert all(r["why"] == robustness.NOT_MAIN for r in res.values())
    _cc(tmp_path, code={"src": "f" * 40, "configs": "c" * 40})
    with pytest.raises(registry.RegistryError):
        robustness.run(tmp_path, MAIN, **BOOT)


def test_missing_blocks_are_pending(tmp_path):
    res = robustness.run(tmp_path, MAIN, **BOOT)
    assert all(registry.is_pending(r) for r in res["results"].values())


def test_tables_and_matrix_rows(tmp_path):
    _world(tmp_path)
    stats = {"robustness": robustness.run(tmp_path, MAIN, **BOOT)}
    built = {t: tables.STATS_BUILDERS[t](stats) for t in ("p4_ours", "p5_robustness", "cc")}
    for t, rows in built.items():
        assert rows, t
        assert not tables.pending_rows(rows), t
    p5 = built["p5_robustness"]
    assert len({r["row"] for r in p5}) == 26
    assert {r["source"] for r in p5 if r["metric"] == "acc_ci_lo"} == {
        "runs/phase_c/p5_detection_seed42.csv"
    }
    assert not [r for r in p5 if r["metric"].startswith(("iou_edited_ci", "f1_pooled_ci"))]
    matrix = {m["experiment"]: m for m in results_md.matrix(built)}
    p4 = matrix["P4 Chameleon, unified model accuracy (Phase C)"]
    assert p4["status"] == "REPORTED"
    assert isinstance(p4["ci"], tuple)
    c4 = matrix[results_md.C4_P7]
    assert c4["status"] == "NOT RUN"
    assert "15 Dec 2026" in c4["value"]
    text = results_md.render(built, {}, "test")
    assert "**NOT RUN**" in text
    assert "PENDING (" not in text.split("C4 | P7")[1].split("\n")[0]


def test_tables_without_robustness_are_pending():
    for t in ("p4_ours", "p5_robustness", "cc"):
        rows = tables.STATS_BUILDERS[t]({})
        assert rows, t
        assert all(registry.is_pending(r["value"]) for r in rows), t
    matrix = {m["experiment"]: m for m in results_md.matrix({})}
    assert matrix["P4 Chameleon, detection model accuracy (Phase C)"]["status"] == "PENDING"
    assert matrix[results_md.C4_P7]["status"] == "NOT RUN"


def test_published_rows_name_paper_table_and_page():
    from reporting import published

    rows = published.rows()
    assert rows
    assert all(r["source"].startswith("arXiv:") for r in rows)
    assert all(", Table" in r["source"] or ", section" in r["source"] or r["source"].endswith("-")
               or "Tables" in r["source"] for r in rows)  # fmt: skip
    v = {(r["row"], r["metric"]): r["value"] for r in rows}
    assert v[("SIDA-7B detection, overall", "acc_percent")] == 93.5
    assert v[("SIDA-7B localization, tampered", "iou_percent")] == 43.8
    assert v[("FakeShield SID-Set", "result")] == "not published"
    text = results_md.render({"published": rows}, {"published": "x"}, "test")
    assert "published (no file)" in text
