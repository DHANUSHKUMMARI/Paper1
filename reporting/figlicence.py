"""Notebook 29: licence clearance of the COCO photos behind real-base example images.

Dhanush, 17 Dec 2026: keep only COCO licences that allow derivatives (CC BY, CC BY-SA, CC BY-NC,
CC BY-NC-SA, public domain / no known restriction); exclude every -ND licence. The decision reads
the COCO licence id of the matched photo only, never IoU. A candidate is shown only if, in this
order: (1) it has a unique pixel match (``cocomatch``), (2) its licence allows derivatives, (3)
Flickr oEmbed returns an author. oEmbed is queried only for candidates reached in the seeded walk,
at most one request per second, with a fixed timeout; a timeout or "not found" counts as
unavailable and is never retried later.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

# COCO 2014 licence names (``licenses`` in the caption files) that allow derivatives, with the
# short form used in captions. Anything else (both -ND licences, or an unknown name) is excluded.
ALLOWED = {
    "Attribution-NonCommercial-ShareAlike License": "CC BY-NC-SA 2.0",
    "Attribution-NonCommercial License": "CC BY-NC 2.0",
    "Attribution License": "CC BY 2.0",
    "Attribution-ShareAlike License": "CC BY-SA 2.0",
    "No known copyright restrictions": "no known copyright restrictions (Flickr Commons)",
    "United States Government Work": "United States Government Work (public domain)",
}
OEMBED = "https://www.flickr.com/services/oembed/"
TIMEOUT_S = 10.0
MIN_INTERVAL_S = 1.0
_B58 = "123456789abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ"


def allows_derivatives(name: str) -> bool:
    """True only for a listed licence name; every -ND or unknown licence is False."""
    return name in ALLOWED and "NoDerivs" not in name


def photo_id(flickr_url: str) -> str | None:
    """The Flickr photo id in a COCO ``flickr_url`` (``.../<id>_<secret>_z.jpg``)."""
    m = re.search(r"/(\d+)_[0-9a-f]+(?:_[a-z])?\.jpg$", flickr_url or "")
    return m.group(1) if m else None


def short_url(pid: str) -> str:
    """Flickr's short photo page URL (base-58 of the photo id)."""
    n, s = int(pid), ""
    while n:
        n, r = divmod(n, 58)
        s = _B58[r] + s
    return f"https://flic.kr/p/{s}"


class RateLimit:
    """At most one call per ``interval`` seconds."""

    def __init__(self, interval: float = MIN_INTERVAL_S, clock=time.monotonic, sleep=time.sleep):
        self.interval, self.clock, self.sleep, self.last = interval, clock, sleep, None

    def wait(self) -> None:
        if self.last is not None:
            gap = self.interval - (self.clock() - self.last)
            if gap > 0:
                self.sleep(gap)
        self.last = self.clock()


def oembed_fetch(url: str, timeout: float = TIMEOUT_S) -> tuple[int, bytes]:
    """HTTP GET -> (status, body); network errors raise ``TimeoutError`` / ``OSError``."""
    req = urllib.request.Request(url, headers={"User-Agent": "figure-licence-check/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (fixed https host)
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def oembed_author(
    pid: str,
    fetch: Callable[[str], tuple[int, bytes]] = oembed_fetch,
    limit: RateLimit | None = None,
) -> dict[str, Any]:
    """One oEmbed query: ``{status, author, author_url, web_page, oembed_license}``. ``status`` is
    ``ok``, ``not_found``, ``no_author``, ``timeout`` or ``error``; only ``ok`` clears."""
    if limit is not None:
        limit.wait()
    url = OEMBED + "?" + urllib.parse.urlencode({"format": "json", "url": short_url(pid)})
    try:
        code, body = fetch(url)
    except TimeoutError:
        return {"status": "timeout"}
    except OSError as e:
        return {"status": "timeout" if "timed out" in str(e) else "error"}
    if code == 404:
        return {"status": "not_found"}
    if code != 200:
        return {"status": "error", "http": code}
    try:
        js = json.loads(body)
    except ValueError:
        return {"status": "error"}
    author = (js.get("author_name") or "").strip()
    out = {
        "status": "ok" if author else "no_author",
        "author": author,
        "author_url": js.get("author_url", ""),
        "web_page": js.get("web_page", ""),
        "oembed_license": js.get("license", ""),
    }
    return out


def licence_record(
    uid: str,
    matches: Mapping[str, Mapping[str, Any]],
    images: Mapping[int, Mapping[str, Any]],
    names: Mapping[int, str],
) -> dict[str, Any]:
    """Steps (1) and (2) for one image (no network): match verdict, COCO id, licence, cleared."""
    m = matches.get(uid, {"verdict": "no_match", "coco_id": None})
    rec: dict[str, Any] = {"uid": uid, "match": m["verdict"], "coco_id": m.get("coco_id")}
    if m["verdict"] != "unique":
        return {**rec, "licence_ok": False}
    im = images[int(m["coco_id"])]
    name = names.get(int(im["license"]), f"unknown licence id {im['license']}")
    return {
        **rec,
        "licence_id": int(im["license"]),
        "licence": name,
        "flickr_url": im["flickr_url"],
        "licence_ok": allows_derivatives(name),
    }


def make_clear(
    matches: Mapping[str, Mapping[str, Any]],
    images: Mapping[int, Mapping[str, Any]],
    names: Mapping[int, str],
    author: Callable[[str], dict[str, Any]],
) -> Callable[[str], dict[str, Any]]:
    """The clearance used in the seeded walk: (1) match, (2) licence, (3) oEmbed author, stopping
    at the first failure (oEmbed is never queried for a candidate that failed (1) or (2))."""

    def clear(uid: str) -> dict[str, Any]:
        rec = licence_record(uid, matches, images, names)
        if not rec["licence_ok"]:
            return {**rec, "oembed": "not queried", "ok": False}
        pid = photo_id(rec["flickr_url"])
        if pid is None:
            return {**rec, "oembed": "no photo id", "ok": False}
        got = author(pid)
        rec = {**rec, "photo_id": pid, "oembed": got["status"]}
        if got["status"] != "ok":
            return {**rec, "ok": False}
        return {
            **rec,
            "author": got["author"],
            "author_url": got.get("author_url", ""),
            "url": got.get("web_page") or short_url(pid),
            "licence_short": ALLOWED[rec["licence"]],
            "oembed_license": got.get("oembed_license", ""),
            "ok": True,
        }

    return clear


def attribution(rec: Mapping[str, Any]) -> str:
    """Caption line for one shown real-base image (CC terms: author, licence, link, changes)."""
    return (
        f"Photo: {rec['author']} (Flickr, {rec['url']}), {rec['licence_short']}, "
        f"via COCO 2014 (id {rec['coco_id']}); cropped, resized and locally edited in DiffSeg30k."
    )
