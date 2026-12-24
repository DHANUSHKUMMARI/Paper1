"""Claims-Edit (C4) post-hoc rebuild: eligibility, screen, draw, frozen list, drop rule."""

import io

import numpy as np
import pytest
from PIL import Image

from eviground.data import claims_edit as ce
from eviground.data import claims_edit_v2 as v2
from eviground.data import hashing


def _img(seed, size=128):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(base).resize((size, size), Image.BILINEAR)


def _jpeg(img, quality=80):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _refs(*imgs):
    return hashing.as_uint64([hashing.phash(i) for i in imgs])


# ---- the screen (rule 3) ---------------------------------------------------------------------
def test_screen_rejects_a_known_diffseg30k_photo():
    """A DiffSeg30k image in the references: the same photo, re-encoded, is a near duplicate."""
    diffseg = _img(1)
    refs, names = _refs(diffseg, _img(2)), ["diffseg30k/train/0001.png", "sidset/x.png"]
    got = v2.screen(hashing.phash(_jpeg(diffseg)), 123, refs, names, frozenset())
    assert got["pass"] is False
    assert got["nearest"] <= v2.NEAR_DUP
    assert got["nearest_ref"] == "diffseg30k/train/0001.png"
    assert "near duplicate" in got["reason"]


def test_screen_rejects_a_known_brgen_coco_photo():
    """BR-Gen keeps its COCO source ids: the same COCO id is excluded even with distant pixels."""
    refs, names = _refs(_img(3)), ["brgen/x.png"]
    got = v2.screen(hashing.phash(_img(4)), 1146, refs, names, frozenset({1146}))
    assert got["pass"] is False
    assert "COCO id" in got["reason"]


def test_screen_keeps_an_unrelated_photo_and_logs_nearest():
    refs, names = _refs(_img(5), _img(6)), ["a", "b"]
    got = v2.screen(hashing.phash(_img(7)), 99, refs, names, frozenset({1}))
    assert got["pass"] is True
    assert got["nearest"] > v2.NEAR_DUP
    assert got["nearest_ref"] in names


def test_screen_unreadable_photo_is_excluded():
    got = v2.screen(None, 1, _refs(_img(8)), ["a"], frozenset())
    assert got["pass"] is False


def test_sensitivity_counts_7_to_10():
    recs = [{"nearest": d} for d in (3, 6, 7, 8, 10, 11, None)]
    assert v2.sensitivity(recs) == 3


# ---- geometry (rule 1) and the draw ----------------------------------------------------------
def _instances():
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(ce.CATEGORIES)] + [
        {"id": 99, "name": "person"}
    ]
    images, anns = [], []
    for iid in range(1, 41):
        images.append(
            {
                "id": iid,
                "width": 100,
                "height": 100,
                "license": 4,
                "flickr_url": f"http://farm.example/{iid}.jpg",
            }
        )
        cat = (iid % 5) + 1
        area = 1000 if iid % 7 else 50  # every 7th: 0.5% (below 2%), not eligible
        anns.append(
            {
                "id": 1000 + iid,
                "image_id": iid,
                "category_id": cat,
                "area": area,
                "iscrowd": 0,
                "bbox": [0, 0, 10, 10],
            }
        )
        anns.append(
            {
                "id": 2000 + iid,
                "image_id": iid,
                "category_id": 99,
                "area": 5000,
                "iscrowd": 0,
                "bbox": [0, 0, 70, 70],
            }
        )
    return {"categories": cats, "images": images, "annotations": anns}


def test_geometry_pool_rule_and_categories():
    pool = v2.geometry_pool(_instances())
    rows = [r for c in ce.CATEGORIES for r in pool[c]]
    assert len(rows) == 40 - len([i for i in range(1, 41) if i % 7 == 0])
    assert all(ce.MIN_SHARE <= r["area_share"] <= ce.MAX_SHARE for r in rows)
    assert all(r["uid"].startswith(v2.UID_PREFIX) for r in rows)
    assert all(r["category"] == c for c in ce.CATEGORIES for r in pool[c])
    assert all(r["license"] == 4 for r in rows)


def test_seeded_order_is_fixed_and_independent_of_checks():
    pool = v2.geometry_pool(_instances())["car"]
    a, b = v2.seeded_order(pool, "car"), v2.seeded_order(list(reversed(pool)), "car")
    assert [r["uid"] for r in a] == [r["uid"] for r in b]
    assert [r["uid"] for r in v2.seeded_order(pool, "car", salt="other")] != [r["uid"] for r in a]


def test_walk_takes_the_first_n_eligible_in_order():
    order = [{"uid": f"u{i}"} for i in range(10)]
    taken, log = v2.walk(
        order, lambda r: {"pass": r["uid"] not in ("u1", "u2"), "nearest": 20}, n=3
    )
    assert [t["uid"] for t in taken] == ["u0", "u3", "u4"]
    assert [r["uid"] for r in log] == ["u0", "u1", "u2", "u3", "u4"]  # stops once 3 are taken


# ---- the frozen list and the drop rule --------------------------------------------------------
def test_freeze_list_hash_detects_changes():
    taken = {c: [{"uid": f"{c}/{i}", "damage": "dents"} for i in range(2)] for c in ce.CATEGORIES}
    frozen = v2.freeze_list(taken, {"references": 10})
    assert frozen["images"] == 10
    assert v2.list_intact(frozen)
    frozen["plans"][0]["damage"] = "cracks"
    assert not v2.list_intact(frozen)


@pytest.mark.parametrize(("drops", "ok"), [(0, True), (15, True), (16, False)])
def test_drop_rule_at_most_15_of_150(drops, ok):
    kept = [False] * drops + [True] * (v2.N_PAIRS - drops)
    assert v2.drop_rule(kept)["pass"] is ok


def test_drop_rule_needs_all_150_pairs():
    assert v2.drop_rule([True] * 149)["pass"] is False


def test_generation_error_counts_as_a_drop():
    """The stricter reading (pre-registered): a failed generation is a drop."""
    keep, why = ce.keep_pair(np.zeros((4, 4, 3), np.uint8), None, np.ones((4, 4), bool))
    assert keep is False
    assert why == "generation failed"


# ---- the eligibility check (rules 2 and 3, in order) -------------------------------------------
LICENCES = {1: "Attribution License", 3: "Attribution-NonCommercial-NoDerivs License"}


def _check(refs, names, coco_ids=frozenset(), author_status="ok", calls=None):
    calls = calls if calls is not None else []

    def fetch(row):
        calls.append(("fetch", row["uid"]))
        return hashing.phash(row["_img"]), "f" * 64

    def author(row):
        calls.append(("author", row["uid"]))
        return {"status": author_status, "author": "A. Person"}

    from reporting.figlicence import allows_derivatives

    return v2.make_check(LICENCES, allows_derivatives, fetch, refs, names, coco_ids, author)


def test_check_licence_first_no_download_for_nd():
    calls = []
    chk = _check(_refs(_img(9)), ["x"], calls=calls)
    got = chk({"uid": "u", "image_id": 5, "license": 3, "_img": _img(10)})
    assert got["pass"] is False
    assert "licence" in got["reason"]
    assert calls == []  # an -ND photo is never downloaded or looked up


def test_check_screen_before_author():
    calls, diffseg = [], _img(11)
    chk = _check(_refs(diffseg), ["diffseg30k/a.png"], calls=calls)
    got = chk({"uid": "u", "image_id": 5, "license": 1, "_img": _jpeg(diffseg)})
    assert got["pass"] is False
    assert got["nearest_ref"] == "diffseg30k/a.png"
    assert ("author", "u") not in calls  # no oEmbed query for a screened-out photo


def test_check_needs_an_author():
    got = _check(_refs(_img(12)), ["x"], author_status="no_author")(
        {"uid": "u", "image_id": 5, "license": 1, "_img": _img(13)}
    )
    assert got["pass"] is False
    assert "author" in got["reason"]


def test_check_pass_keeps_fields_for_the_list():
    chk = _check(_refs(_img(14)), ["x"])
    row = {"uid": "u", "image_id": 5, "license": 1, "_img": _img(15)}
    taken, _log = v2.walk([row], chk, n=1)
    assert taken[0]["author"] == "A. Person"
    assert taken[0]["photo_sha256"] == "f" * 64
    assert taken[0]["licence"] == "Attribution License"
    assert taken[0]["nearest"] > v2.NEAR_DUP


def test_brgen_coco_id():
    uid = "BR-Gen/Forged/BrushNet/Background/COCO/000000001146_background.png"
    assert v2.brgen_coco_id(uid) == 1146
    assert v2.brgen_coco_id("BR-Gen/Forged/LaMa/Stuff/ImageNet/n01_x.png") is None
    assert v2.brgen_coco_id("diffseg30k/train/0001.png") is None


def test_drop_rule_dry_world_sizes():
    assert v2.drop_rule([True, True, False], n_pairs=3, max_drops=1)["pass"] is True


def test_generate_estimate_from_the_smoke_test():
    smoke = [{"seconds": 22.57}, {"seconds": 22.55}]
    # 150 x 22.56 s x 1.5 / 3600 x 1.28 CU/h + 0.25 setup
    expected = round(150 * 22.56 * 1.5 / 3600 * 1.28 + 0.25, 3)
    assert v2.generate_estimate(smoke, 150, 1.28) == expected
    assert v2.generate_estimate(smoke, 150, 1.28) < 2.96  # fits what was left of the cap on 24 Dec


def test_generate_estimate_needs_a_timed_smoke_record():
    assert v2.generate_estimate([], 150, 1.28) is None
    assert v2.generate_estimate([{"seconds": None}], 150, 1.28) is None


def test_smoke_records_archived_only_when_they_are_the_smoke_pairs():
    smoke_uids = ["a", "b"]
    old = [{"uid": "a", "fingerprint": "old"}, {"uid": "b", "fingerprint": "old"}]
    assert v2.smoke_to_archive(old, "new", smoke_uids) is True
    # the same fingerprint: resumed as before
    assert v2.smoke_to_archive(old, "old", smoke_uids) is False
    assert v2.smoke_to_archive([], "new", smoke_uids) is False
    # more than the smoke pairs, or other pairs: never archived (check_resume stops instead)
    other = {"uid": "c", "fingerprint": "old"}
    assert v2.smoke_to_archive(old + [other], "new", smoke_uids) is False
    assert v2.smoke_to_archive([other], "new", smoke_uids) is False


def test_pairs_left_counts_only_unfinished_pairs_when_resuming():
    smoke = [{"uid": "a"}, {"uid": "b"}]
    assert v2.pairs_left([], 150, 2) == 150
    assert v2.pairs_left(smoke, 150, 2) == 150  # smoke records alone: they may be regenerated
    resumed = [{"uid": str(i)} for i in range(90)]
    assert v2.pairs_left(resumed, 150, 2) == 60
    assert v2.pairs_left([{"uid": str(i)} for i in range(150)], 150, 2) == 0
