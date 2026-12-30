"""reporting.tile_rate: false-"edited" rate on SID-Set by tile count (post hoc, 30 Dec 2026)."""

import pytest

from reporting import tile_rate as T


def test_wilson_known_values():
    lo, hi = T.wilson(573, 2000)
    assert lo == pytest.approx(0.2671, abs=1e-4)
    assert hi == pytest.approx(0.3067, abs=1e-4)
    assert T.wilson(0, 0) is None
    assert T.wilson(1, 1)[1] == 1.0


def test_bin_labels():
    assert [T.bin_label(lo, hi) for lo, hi in T.BINS] == ["1", "2-4", "5-8", "9-16", "17 or more"]


def test_table_bins_and_exact_counts():
    rows = [
        {"label": "real", "label_pred": "edited", "tiles": "12"},
        {"label": "real", "label_pred": "real", "tiles": "12"},
        {"label": "real", "label_pred": "edited", "tiles": "580"},
        {"label": "generated", "label_pred": "edited", "tiles": "16"},
        {"label": "generated", "label_pred": "generated", "tiles": "16"},
        {"label": "edited", "label_pred": "edited", "tiles": "16"},  # not a scored class
    ]
    res = T.table(rows)
    assert res["real"]["all"]["called_edited"] == 2
    assert res["real"]["all"]["images"] == 3
    assert res["real"]["bins"]["9-16"]["images"] == 2
    assert res["real"]["bins"]["17 or more"]["rate"] == 1.0
    assert res["real"]["bins"]["1"]["rate"] is None
    assert res["real"]["exact"].keys() == {"12", "580"}
    assert res["generated"]["all"]["rate"] == 0.5
    assert "edited" not in res


def test_read_rows_requires_tiles(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("uid,label,label_pred,tiles\na,real,real,\n")
    with pytest.raises(ValueError, match="no tile count"):
        T.read_rows(p)


def test_main_writes_json_and_plot(tmp_path):
    pc = tmp_path / "phase_c"
    pc.mkdir()
    rows = [
        "uid,label,label_pred,tiles",
        "a,real,edited,12",
        "b,real,real,16",
        "c,generated,edited,16",
    ]
    (pc / "p3b_unified_postfreeze_seed42.csv").write_text("\n".join(rows) + "\n")
    assert T.main(["--runs", str(tmp_path)]) == 0
    out = tmp_path / "review_stage1"
    assert (out / "tile_rate_seed42.png").stat().st_size > 0
    assert '"called_edited": 1' in (out / "tile_rate_seed42.json").read_text()


def test_from_block_halves_doubled_counts():
    block = {
        "false_edited_real": {
            "images": 20,
            "rate": 0.2,
            "by_tiles": {"1": {"images": 10, "rate": 0.0}, "17+": {"images": 10, "rate": 0.4}},
        }
    }
    g = T.from_block(block)
    assert g["all"]["images"] == 10
    assert g["all"]["called_edited"] == 2
    assert g["17+"]["called_edited"] == 2
    assert g["1"]["rate"] == 0.0


def test_from_block_rejects_odd_counts():
    block = {"false_edited_real": {"images": 9, "rate": 0.0, "by_tiles": {}}}
    with pytest.raises(ValueError, match="not doubled"):
        T.from_block(block)


def test_prespecified_bins():
    rows = [{"label": "real", "label_pred": "edited", "tiles": "9"}]
    res = T.table(rows, T.PRESPECIFIED_BINS)
    assert list(res["real"]["bins"]) == ["1", "2-4", "5-9", "10-16", "17 or more"]
    assert res["real"]["bins"]["5-9"]["called_edited"] == 1


def test_main_writes_prespecified_bins(tmp_path):
    pc = tmp_path / "phase_c"
    pc.mkdir()
    rows = ["uid,label,label_pred,tiles", "a,real,edited,9", "b,generated,edited,16"]
    (pc / "p3b_unified_postfreeze_seed42.csv").write_text("\n".join(rows) + "\n")
    assert T.main(["--runs", str(tmp_path)]) == 0
    import json

    res = json.loads((tmp_path / "review_stage1" / "tile_rate_seed42.json").read_text())
    assert res["prespecified_bins"]["real"]["5-9"]["called_edited"] == 1
    assert res["real"]["bins"]["9-16"]["called_edited"] == 1
