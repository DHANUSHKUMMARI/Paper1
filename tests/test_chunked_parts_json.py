"""The resumable parts of ``phasec.chunked_score`` are JSON, not pickle (Codex on #130; Dhanush,
15 Dec 2026): reading one runs no code, and a resumed part gives the same records and summaries
as a fresh score, bit for bit (exact equality, no tolerance)."""

import json
import struct

import numpy as np
import pytest
import torch
from PIL import Image

from eviground.eval import cp4, phasec, rescore, runner, testsets


def same(a, b, where="") -> None:
    """Bit-for-bit equality: types, numpy dtypes and shapes, every float's bits (NaN included)."""
    assert type(a) is type(b), (where, type(a), type(b))
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype, (where, a.dtype, b.dtype)
        assert a.shape == b.shape, (where, a.shape, b.shape)
        assert a.tobytes() == b.tobytes(), where
    elif isinstance(a, np.generic):
        assert a.dtype == b.dtype, (where, a, b)
        assert a.tobytes() == b.tobytes(), (where, a, b)
    elif isinstance(a, float):
        assert struct.pack("<d", a) == struct.pack("<d", b), (where, a, b)
    elif isinstance(a, dict):
        assert list(a) == list(b), (where, list(a), list(b))
        for k in a:
            same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), (where, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            same(x, y, f"{where}[{i}]")
    else:
        assert a == b, (where, a, b)


def _strict(text: str):
    def refuse(c):
        raise ValueError(f"non-standard JSON constant {c}")

    return json.loads(text, parse_constant=refuse)


# ---- the encoder ---------------------------------------------------------------------------


def test_every_value_type_comes_back_bit_identical():
    rec = {
        "uid": "a/b.png", "none": None, "flag": True, "n": 7, "big": 2**63 + 5,
        "f": 0.1, "neg0": -0.0, "nan": float("nan"), "inf": float("inf"), "ninf": float("-inf"),
        "tiny": 5e-324, "pair": (1, 2.5, "x"), "list": [1, [2.0, None]], "nested": {"h": {"k": 3}},
        "hist": np.array([0, 3, 9], dtype=np.int64),
        "f32": np.array([[0.1, np.nan], [np.inf, -0.0]], dtype=np.float32),
        "u8": np.zeros((0, 3), dtype=np.uint8), "mask": np.array([True, False]),
        "s_f32": np.float32(0.1), "s_f64": np.float64("nan"), "s_i64": np.int64(-3),
        "s_bool": np.bool_(True), "u64": np.array([2**64 - 1], dtype=np.uint64),
    }  # fmt: skip
    text = json.dumps(phasec.encode_part([rec]), allow_nan=False)
    back = phasec.decode_part(_strict(text))
    same([rec], back)


@pytest.mark.parametrize(
    "bad",
    [np.array(["a"], dtype=object), {1: "x"}, {"__ev__": 1}, {1, 2}, 1j, np.complex64(1)],
    ids=["object array", "int key", "tag key", "set", "complex", "numpy complex"],
)
def test_values_that_cannot_round_trip_are_refused(bad):
    with pytest.raises(TypeError):
        phasec.encode_part({"x": bad})


def test_a_part_file_is_strict_json_and_never_pickle(tmp_path):
    def score(rows):
        recs = [{"uid": r["uid"], "v": float("nan"), "h": np.arange(3)} for r in rows]
        return recs, {"images": len(rows)}

    phasec.chunked_score("p", [{"uid": "u0"}], score, part_dir=tmp_path, provenance={"a": 1})
    (part,) = (tmp_path / "p").iterdir()
    assert part.name == "part_0000.json"
    _strict(part.read_text())


# ---- the real scorers: fresh vs resumed ------------------------------------------------------


def _predict(x):
    """A deterministic stand-in for the model: class logits from the channel means, mask logits
    from the red channel (so some pixels are marked)."""
    m = x.mean(dim=(2, 3))
    logits = torch.stack([m[:, 0] * 3, m[:, 1] * 2, m[:, 2] * 4 - 1], dim=-1)
    return {"model": {"logits": logits, "mask_logits": (x[:, :1] - 0.5) * 8}}


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rows")
    rng = np.random.default_rng(0)

    def png(name, arr):
        p = tmp / name
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(p)
        return str(p)

    def img(h=96, w=128):
        return (rng.random((h, w, 3)) * 255).astype(np.uint8)

    def mask(h=96, w=128, v=255):
        m = np.zeros((h, w), np.uint8)
        m[h // 4 : h // 2, w // 4 : w // 2] = v
        return m

    out = {"p1": [], "p2": [], "p3": []}
    for g in ("adm", "midjourney"):  # notebook 17's dry-run rows
        for lab in ("real", "generated"):
            for i in range(2):
                uid = f"genimage_val/{g}/{lab}/{i}.png"
                row = {"uid": uid, "source": "genimage_val", "label": lab, "generator": g}
                out["p1"].append({**row, "role": "test_P1", "path": png(uid, img())})
    for i in range(3):
        uid = f"diffseg30k/validation/{i}.png"
        out["p2"].append({"uid": uid, "source": "diffseg30k", "label": "edited", "role": "test_P2",
                          "base_type": "real", "mask_base": "", "path": png(uid, img()),
                          "mask_path": png(uid + ".mask.png", mask(v=2))})  # fmt: skip
    uid = "coco/val2017/000000000001.jpg"
    out["p2"].append({"uid": uid, "source": "coco", "label": "real", "role": "test_P2",
                      "path": png(uid, img())})  # fmt: skip
    for meth in ("LaMa", "SDXL"):
        for i, src in enumerate(("ImageNet", "COCO")):
            uid = f"BR-Gen/Forged/{meth}/Stuff/{src}/{i}_stuff.png"
            out["p3"].append({"uid": uid, "source": "brgen", "label": "edited",
                              "path": png(uid, img(97 + i, 130)),
                              "mask_path": png(f"BR-Gen/Mask/Stuff/{src}/{i}_stuff.png",
                                               mask(97 + i, 130))})  # fmt: skip
    return out


DEV = torch.device("cpu")


def _p1(part):
    return runner.p1_pass(_predict, (t() for t in testsets.file_item_tasks(part)), DEV,
                          {"model": "m"}, "raw")  # fmt: skip


def _p2(part):
    d = runner.diagnosis_pass(_predict, (t() for t in testsets.file_item_tasks(part)), DEV,
                              ceilings=False, sweep=False)  # fmt: skip
    recs = [{**r, "_set": "edited"} for r in d["edited"]]
    return recs + [{**r, "_set": "real"} for r in d["real"]], d["stats"]


def _p3(part):
    return phasec.score(_predict, (t() for t in phasec.item_tasks(part)), DEV)


def _summaries(kind, recs):
    if kind == "p1":
        return {"table": cp4.p1_table(recs), "strip": phasec.strip_hist(recs)}
    if kind == "p2":
        edited = [r for r in recs if r["_set"] == "edited"]
        return {"rows": rescore.p2_rows(edited), "summary": runner.p2_summary(edited, "model")}
    scored = [r for r in recs if "mask" in r]
    return {"rows": rescore.p3_rows(scored), "summary": phasec.p3_summary(recs),
            "strip": phasec.strip_hist(recs)}  # fmt: skip


@pytest.mark.parametrize(("kind", "score"), [("p1", _p1), ("p2", _p2), ("p3", _p3)])
def test_a_resumed_part_is_bit_identical_to_a_fresh_score(rows, tmp_path, kind, score):
    prov = {"code": "x", "tars": {"t": "sha"}}
    fresh, _ = phasec.chunked_score(kind, rows[kind], score, part_dir=tmp_path, provenance=prov,
                                    chunk=2)  # fmt: skip
    if kind == "p3":
        assert any(isinstance(r["mask"]["hist_pos"], np.ndarray) for r in fresh)

    def refuse(_part):
        raise AssertionError("a saved part was scored again")

    resumed, st = phasec.chunked_score(kind, rows[kind], refuse, part_dir=tmp_path,
                                       provenance=prov, chunk=2)  # fmt: skip
    assert st["parts_reused"] == st["parts"] >= 2
    same(fresh, resumed)
    same(_summaries(kind, fresh), _summaries(kind, resumed))
    # and against a second, independent fresh score (no saved parts)
    again, _ = phasec.chunked_score(kind, rows[kind], score, part_dir=tmp_path / "again",
                                    provenance=prov, chunk=2)  # fmt: skip
    same(again, resumed)
