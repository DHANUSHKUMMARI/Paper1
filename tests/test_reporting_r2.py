"""R2 reporting (reporting/r2.py): DeepLab v3+ through the TruFor code paths, on a fake folder."""

import json

import pytest

from reporting import baselines as bl
from reporting import p2rest, r2, registry, tables
from tests.test_reporting_ablation2 import BOOT, FULL_CSV
from tests.test_reporting_ablation2 import world as world  # noqa: F401
from tests.test_reporting_p2rest import SIZES, _dev_file, _trufor
from tests.test_reporting_p2rest import full as full  # noqa: F401


@pytest.fixture
def r2world(full):  # noqa: F811
    """The TruFor P2 counts world, with the same files renamed as notebook 30's DeepLab block."""
    folder, main = full
    _trufor(folder, worse=10)
    blk = json.loads((folder / f"block_{bl.P2_COUNTS_BLOCK}.json").read_text())
    blk["_provenance"]["protocol"] = "sliding 512 windows, stride 384, threshold 0.5"
    blk["_provenance"]["model_sha256"] = "d" * 64
    blk["_provenance"]["recipe"] = {"iterations": 20000, "seed": 42}
    (folder / f"block_{r2.BLOCKS['p2']}.json").write_text(json.dumps(blk))
    pr = p2rest.run(folder, main, _dev_file(folder), expected=None, sizes=SIZES, **BOOT)
    return folder, main, pr["ours"][42]


def _run(folder, main, ours42, **kw):
    return r2.run(folder, main, folder / "checkpoints", ours42, expected=None, sizes=SIZES,
                  **{**BOOT, **kw})  # fmt: skip


def test_p2_main_is_the_rest_and_secondary_is_all(r2world):
    folder, main, ours42 = r2world
    out = _run(folder, main, ours42)
    rest, every = out["results"]["p2_rest"], out["results"]["p2"]
    assert rest["images"] == 32
    assert every["images"] == 40
    assert rest["paired"]["iou_edited"]["estimate"] > 0  # DeepLab made worse in the fake
    assert every["paired"]["unified"]["iou_edited"]["n_scored"] == 40


def test_p3_pending_names_its_own_log(r2world):
    folder, main, ours42 = r2world
    out = _run(folder, main, ours42)
    assert out["results"]["p3"]["pending"]["PENDING"] in (
        f"block_{r2.BLOCKS['p3']}.json",
        r2.P3_LOG,
    )


def test_p3_reads_its_log_not_trufors(r2world):
    folder, main, ours42 = r2world
    p3 = json.loads((folder / f"block_{r2.BLOCKS['p2']}.json").read_text())
    p3["csv"], p3["csv_sha256"] = FULL_CSV["p3"], registry.sha256(folder / FULL_CSV["p3"])
    (folder / f"block_{r2.BLOCKS['p3']}.json").write_text(json.dumps(p3))
    out = _run(folder, main, ours42)
    assert out["results"]["p3"]["pending"]["PENDING"] == r2.P3_LOG


def test_rest_pending_on_wrong_dev_hash(r2world):
    folder, main, ours42 = r2world
    out = r2.run(folder, main, folder / "checkpoints", ours42, expected="0" * 64, sizes=SIZES,
                 **BOOT)  # fmt: skip
    assert registry.is_pending(out["results"]["p2_rest"])
    assert "pending" not in out["results"]["p2"]


def test_pending_when_csv_does_not_recompute(r2world):
    folder, main, ours42 = r2world
    f = folder / f"block_{r2.BLOCKS['p2']}.json"
    blk = json.loads(f.read_text())
    blk["p2"]["all"]["iou_edited"] += 0.01
    f.write_text(json.dumps(blk))
    out = _run(folder, main, ours42)
    assert registry.is_pending(out["results"]["p2_rest"])
    assert "pending" in out["results"]["p2"]


def test_table_rows_and_caption(r2world):
    folder, main, ours42 = r2world
    out = _run(folder, main, ours42)
    rows = tables.r2_deeplab({"r2": out})
    assert {r["table"] for r in rows} == {tables.R2_TABLE}
    labels = {r["row"] for r in rows}
    assert "DeepLab v3+ P2 rest" in labels
    assert "DeepLab v3+ P2, all 2,434 images (secondary)" in labels
    assert all(r["sha256"] for r in rows if not registry.is_pending(r["value"]))
    cap = tables.r2_deeplab_caption(out)
    assert "0.927" in cap
    assert "0.951" in cap
    assert "sliding 512 windows" in cap
    assert "post hoc" in cap


def test_table_pending_when_not_run():
    rows = tables.r2_deeplab({})
    assert len(rows) == 1
    assert registry.is_pending(rows[0]["value"])
    assert "0.927" in tables.r2_deeplab_caption(None)


def test_trufor_paths_unchanged(full):  # noqa: F811
    """The TruFor rest still reads its own block by default."""
    folder, main = full
    out = p2rest.run(folder, main, _dev_file(folder), expected=None, sizes=SIZES, **BOOT)
    assert out["trufor"]["block"]["csv_sha256"] == registry.sha256(
        folder / "t1c_p2_trufor_counts.csv"
    )


@pytest.mark.parametrize("key", r2.SAME_RUN)
def test_blocks_from_different_runs_are_pending(r2world, key):
    """A P3 block left from another run of notebook 30 is never paired with the P2 block."""
    folder, main, ours42 = r2world
    p2 = json.loads((folder / f"block_{r2.BLOCKS['p2']}.json").read_text())
    other = {
        "hardware": {"gpu": "Tesla T4", "dtype": "float16"},
        "code": {"src": "e" * 40},
    }.get(key, "other")
    p3 = {**p2, "_provenance": {**p2["_provenance"], key: other}}
    (folder / f"block_{r2.BLOCKS['p3']}.json").write_text(json.dumps(p3))
    out = _run(folder, main, ours42)
    assert all(registry.is_pending(v) for v in out["results"].values())
    assert f"({key} differs)" in out["results"]["p2_rest"]["why"]
    rows = tables.r2_deeplab({"r2": out})
    assert all(registry.is_pending(r["value"]) for r in rows)


def test_one_run_accepts_matching_blocks(r2world):
    folder, _main, _ours42 = r2world
    p2 = json.loads((folder / f"block_{r2.BLOCKS['p2']}.json").read_text())
    assert r2.one_run({"p2": p2, "p3": {**p2, "csv": "other.csv"}}) is None
    assert r2.one_run({"p2": p2, "p3": registry.pending("x")}) is None
