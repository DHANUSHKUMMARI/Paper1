"""Claims-Edit (C4) post-hoc rebuild from COCO train2017: eligibility, screen and draw, as
pre-registered (ANALYSIS_PLAN amendment of 23 Dec 2026, "Claims-Edit (C4): post-hoc rebuild").

Eligibility is decided before the draw:
1. **geometry** (:func:`geometry_pool`): the largest non-crowd instance of the five categories
   with 2-40% area exists (``claims_edit.planned_instance``); the photo's category is that
   instance's category;
2. **licence**: the COCO licence allows derivatives and Flickr oEmbed returns an author (checked
   in the notebook with ``reporting.figlicence``; passed in as ``licence_ok``);
3. **screen** (:func:`screen`): no COCO-id match with a dataset that keeps one (BR-Gen's COCO
   sources) and no pHash within distance 6 of any reference image; the nearest distance and its
   reference are kept for every screened photo.

The draw (:func:`seeded_order`, :func:`walk`): per category, an order fixed by a seeded hash before
any licence or screen check; the first 30 eligible photos in that order are taken (the same as a
uniform draw of 30 from the eligible photos). The frozen list (:func:`freeze_list`) carries its
SHA-256 and is written before Kolors is loaded. Drop rule (:func:`drop_rule`): a pair is dropped
if its edit is not visible or its generation failed; pass at most 15 of 150.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from eviground.data import claims_edit as ce
from eviground.data import hashing

SALT = "claims_edit_v2"
SEED = 42
PER_CATEGORY = 30
N_PAIRS = PER_CATEGORY * len(ce.CATEGORIES)  # 150
MAX_DROPS = 15  # at most 10% of 150
NEAR_DUP = hashing.NEAR_DUP_PRIMARY  # 6, CP1's rule
SENSITIVITY = (7, 10)  # nearest distances reported as a sensitivity count, not a rule
UID_PREFIX = "coco/train2017/"
# the check's fields copied into the frozen list (nearest pHash, licence, author, photo bytes hash)
KEPT_FIELDS = ("nearest", "nearest_ref", "licence", "author", "author_url", "photo_sha256")


def uid_of(image_id: int) -> str:
    return f"{UID_PREFIX}{int(image_id):012d}.jpg"


def geometry_pool(
    instances: Mapping[str, Any], *, seed: int = SEED, salt: str = SALT
) -> dict[str, list[dict[str, Any]]]:
    """Rule 1: per category, the train2017 photos whose planned instance (largest non-crowd
    instance of the five categories with 2-40% area, ties by a seeded hash) is of that category,
    with the photo's planned edit, licence id and Flickr URL."""
    names = {c["id"]: c["name"] for c in instances["categories"]}
    images = {im["id"]: im for im in instances["images"]}
    by_image: dict[int, list[Mapping[str, Any]]] = {}
    for a in instances["annotations"]:
        if names.get(a["category_id"]) in ce.CATEGORIES and not a.get("iscrowd"):
            by_image.setdefault(a["image_id"], []).append(a)
    pool: dict[str, list[dict[str, Any]]] = {c: [] for c in ce.CATEGORIES}
    for iid in sorted(by_image):
        im = images[iid]
        w, h = im["width"], im["height"]
        ok = [a for a in by_image[iid] if ce.MIN_SHARE <= a["area"] / (w * h) <= ce.MAX_SHARE]
        if not ok:
            continue
        uid = uid_of(iid)
        ann = ce.planned_instance(ok, uid, seed, salt)
        cat = names[ann["category_id"]]
        row = ce.plan_row(uid, iid, ann, cat, w, h, seed, salt)
        row.update(
            license=im.get("license"),
            flickr_url=im.get("flickr_url"),
            coco_url=im.get("coco_url"),
            file_name=im.get("file_name"),
        )
        pool[cat].append(row)
    return pool


def seeded_order(
    rows: Iterable[Mapping[str, Any]], category: str, *, seed: int = SEED, salt: str = SALT
) -> list[Mapping[str, Any]]:
    """The draw order of one category, fixed by a seeded hash before any check is made."""
    return sorted(rows, key=lambda r: (ce._h(seed, salt, "order", category, r["uid"]), r["uid"]))


def screen(
    phash: int | None,
    coco_id: int,
    ref_hashes: np.ndarray,
    ref_names: Sequence[str],
    coco_ids: frozenset[int],
) -> dict[str, Any]:
    """Rule 3 for one photo: excluded on a COCO-id match or a pHash distance <= 6 to any reference.
    Returns ``{"pass", "reason", "nearest", "nearest_ref"}`` (nearest: the smallest distance)."""
    if phash is None:
        return {
            "pass": False,
            "reason": "no pHash (image unreadable)",
            "nearest": None,
            "nearest_ref": None,
        }
    dist, idx = hashing.min_hamming(hashing.as_uint64([phash]), ref_hashes)
    d, i = int(dist[0]), int(idx[0])
    out = {"nearest": d, "nearest_ref": ref_names[i] if i >= 0 else None}
    if int(coco_id) in coco_ids:
        return {"pass": False, "reason": "COCO id used by a dataset we use (BR-Gen)", **out}
    if d <= NEAR_DUP:
        return {
            "pass": False,
            "reason": f"near duplicate (pHash distance {d} <= {NEAR_DUP})",
            **out,
        }
    return {"pass": True, "reason": "eligible", **out}


def walk(
    order: Sequence[Mapping[str, Any]],
    check: Callable[[Mapping[str, Any]], dict[str, Any]],
    n: int = PER_CATEGORY,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The first ``n`` photos of ``order`` that pass ``check`` (licence, then screen), and the log
    of every photo checked (its record), in order. Stops once ``n`` are taken."""
    taken, log = [], []
    for row in order:
        rec = {"uid": row["uid"], **check(row)}
        log.append(rec)
        if rec["pass"]:
            taken.append(
                {
                    **row,
                    **{k: rec[k] for k in KEPT_FIELDS if k in rec},
                }
            )
            if len(taken) == n:
                break
    return taken, log


def sensitivity(records: Iterable[Mapping[str, Any]]) -> int:
    """How many records have a nearest distance of 7-10 (reported, not a rule)."""
    lo, hi = SENSITIVITY
    return sum(1 for r in records if r.get("nearest") is not None and lo <= r["nearest"] <= hi)


def freeze_list(
    taken: Mapping[str, Sequence[Mapping[str, Any]]], screen_info: Mapping[str, Any]
) -> dict[str, Any]:
    """The 150-photo list with its SHA-256, written before Kolors is loaded."""
    plans = [dict(r) for c in ce.CATEGORIES for r in taken[c]]
    body = {
        "seed": SEED,
        "salt": SALT,
        "settings": dict(ce.SETTINGS),
        "plans": plans,
        "screen": dict(screen_info),
    }
    sha = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return {**body, "images": len(plans), "sha256": sha}


def list_intact(frozen: Mapping[str, Any]) -> bool:
    body = {k: frozen[k] for k in ("seed", "salt", "settings", "plans", "screen")}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == frozen.get(
        "sha256"
    )


def drop_rule(
    kept: Sequence[bool], n_pairs: int = N_PAIRS, max_drops: int = MAX_DROPS
) -> dict[str, Any]:
    """The 10% rule on the generated pairs (``kept`` per pair from ``claims_edit.keep_pair``: a
    pair is dropped if its edit is not visible or its generation failed). The defaults are the
    pre-registered 150 pairs and 15 drops; only the dry run's tiny world passes others."""
    drops = sum(1 for k in kept if not k)
    return {
        "pairs": len(kept),
        "dropped": drops,
        "max_drops": max_drops,
        "pass": len(kept) == n_pairs and drops <= max_drops,
    }


def brgen_coco_id(uid: str) -> int | None:
    """The COCO image id of a BR-Gen image whose source is COCO
    (``BR-Gen/Forged/<method>/<region>/COCO/000000001146_background.png`` -> 1146), else None."""
    parts = uid.split("/")
    if "BR-Gen" not in parts or "COCO" not in parts:
        return None
    stem = parts[-1].split(".")[0].split("_")[0]
    return int(stem) if stem.isdigit() else None


def make_check(
    licences: Mapping[int, str],
    allows: Callable[[str], bool],
    fetch_phash: Callable[[Mapping[str, Any]], tuple[int | None, str | None]],
    ref_hashes: np.ndarray,
    ref_names: Sequence[str],
    coco_ids: frozenset[int],
    author: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """The eligibility check of one photo, rules 2 and 3 in a fixed order: the licence (no
    network), then the screen (``fetch_phash`` downloads the photo: its pHash and the SHA-256 of
    its bytes), then the Flickr author (``author``: an oEmbed answer with ``status``). The first
    failing rule gives the reason; every record keeps what was checked."""

    def check(row: Mapping[str, Any]) -> dict[str, Any]:
        name = licences.get(
            int(row.get("license") or -1), f"unknown licence id {row.get('license')}"
        )
        rec: dict[str, Any] = {"licence": name}
        if not allows(name):
            return {**rec, "pass": False, "reason": "licence does not allow derivatives"}
        phash, sha = fetch_phash(row)
        rec["photo_sha256"] = sha
        got = screen(phash, int(row["image_id"]), ref_hashes, ref_names, coco_ids)
        rec.update(nearest=got["nearest"], nearest_ref=got["nearest_ref"])
        if not got["pass"]:
            return {**rec, "pass": False, "reason": got["reason"]}
        who = author(row)
        if who.get("status") != "ok":
            return {**rec, "pass": False, "reason": f"no Flickr author ({who.get('status')})"}
        return {
            **rec,
            "pass": True,
            "reason": "eligible",
            "author": who["author"],
            "author_url": who.get("author_url", ""),
        }

    return check


ESTIMATE_MARGIN = 1.5  # the measured seconds per pair, times this, for the full-run estimate
SETUP_CU = 0.25  # clone, Kolors install and weights download, before the first pair


def generate_estimate(
    smoke: Iterable[Mapping[str, Any]],
    n_pairs: int,
    rate: float,
    margin: float = ESTIMATE_MARGIN,
    setup: float = SETUP_CU,
) -> float | None:
    """The full run's estimate (CU) from the smoke test's measured seconds per pair: n_pairs x
    mean seconds x margin, at ``rate`` CU/h, plus setup. None without a timed smoke record, so the
    full run cannot start before the smoke test has measured the rate."""
    secs = [float(r["seconds"]) for r in smoke if r.get("seconds") is not None]
    if not secs:
        return None
    return round(n_pairs * (sum(secs) / len(secs)) * margin / 3600 * rate + setup, 3)


def smoke_to_archive(
    records: Sequence[Mapping[str, Any]], fingerprint: str, smoke_uids: Sequence[str]
) -> bool:
    """True when the saved records are only the smoke test's pairs, made under another generation
    fingerprint (the notebook changed after the smoke test). They are then archived, not mixed, and
    the full run generates every pair once under one fingerprint. Anything else (more records than
    the smoke test, or other uids) is never archived: ``ce.check_resume`` stops as before."""
    if not records or all(r.get("fingerprint") == fingerprint for r in records):
        return False
    return len(records) <= len(smoke_uids) and {r["uid"] for r in records} <= set(smoke_uids)


def pairs_left(saved: Sequence[Mapping[str, Any]], n_pairs: int, n_smoke: int) -> int:
    """Pairs a generate session still has to make, for its estimate. Records beyond the smoke
    test's are a full run being resumed: only the unfinished pairs are counted (Codex review of
    PR V). Smoke records alone may be archived and regenerated, so all n_pairs are counted."""
    done = {r["uid"] for r in saved}
    return n_pairs if len(done) <= n_smoke else max(n_pairs - len(done), 0)
