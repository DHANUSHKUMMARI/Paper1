"""Made-up inputs for notebook 29's dry run and ``tests/test_figures.py``.

Same table row / metric names and per-image columns as the real inputs (``reporting.tables``,
``reporting.ablation5``, the P1 and rescore CSVs), small sizes, fixed seeds. Never used for a
real figure: notebook 29 reads these only when ``EVIGROUND_DRY_RUN=1``.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from reporting import msfigures as mf
from reporting import robustness as rmod
from reporting import tables

SRC, SHA = "fake/source.json", "0" * 64


def _r(table: str, row: str, metric: str, value: Any) -> dict[str, Any]:
    return {
        "table": table,
        "row": row,
        "metric": metric,
        "value": value,
        "split": "test",
        "version": "-",
        "hardware": "fake",
        "source": SRC,
        "key": metric,
        "sha256": SHA,
    }


def gate() -> dict[str, Any]:
    """A CP4 gate file whose detection numbers are the 4 Dec figure's."""
    gen = mf.FOUR_DEC["generated_called_generated"]
    det = {
        v: {
            "mean_acc": float(np.mean(list(mf.FOUR_DEC[v].values()))),
            "per_generator": {
                g: {"acc": mf.FOUR_DEC[v][g], "acc_generated": gen.get(g, 0.99), "ap": 0.9}
                for g in mf.GENERATORS
            },
        }
        for v in ("raw", "harmonized")
    }
    return {"p1": {"detection": det}}


def det_block() -> dict[str, Any]:
    pg = {g: {"acc": 0.5 + 0.05 * i, "ap": 0.6 + 0.04 * i} for i, g in enumerate(mf.GENERATORS)}
    return {
        "table": {
            "detection": {"raw": {"per_generator": pg}},
            "detection_probe": {"raw": {"per_generator": pg}},
        }
    }


def p5_rows() -> tuple[list, list]:
    ours, base = [], []
    for k, cond in enumerate(rmod.CONDITIONS):
        a = 0.9 - 0.02 * k
        d = f"detection model, GenImage part, {cond}"
        u = f"unified model, DiffSeg30k part, {cond}"
        ours += [
            _r("p5", d, "acc", a),
            _r("p5", d, "acc_ci_lo", a - 0.01),
            _r("p5", d, "acc_ci_hi", a + 0.01),
            _r("p5", u, "iou_edited", a - 0.4),
            _r("p5", u, "image_acc_edited", a - 0.1),
            _r("p5", u, "image_acc_edited_ci_lo", a - 0.12),
            _r("p5", u, "image_acc_edited_ci_hi", a - 0.08),
        ]
        for name in ("NPR", "AIDE"):
            v = tables.P5B_GAP if (name, cond) == ("AIDE", "resize_0.5") else a - 0.3
            base.append(_r("p5b", f"{name} {cond}", "acc", v))
            n = tables.P5B_GAP if v == tables.P5B_GAP else 40  # as the real table: "--" for the gap
            base.append(_r("p5b", f"{name} {cond}", "images", n))
    return ours, base


def ablation_rows() -> tuple[list, list, list]:
    ab2 = []
    for m in mf.AB2_METRICS:
        ab2 += [
            _r("ab2", m, k, v)
            for k, v in (
                ("diff", 0.02),
                ("diff_ci_lo", 0.01),
                ("diff_ci_hi", 0.03),
                ("p_holm", 0.0),
                ("two_sd", 0.015),
                ("verdict", "real"),
            )
        ]
    ab5 = []
    for cid in mf.AB5_IDS:
        row = f"{cid} on {mf.AB5_SETS[cid]} (Holm family)"
        n = 4 if cid == "image_shown" else 7
        ab5 += [
            _r("ab5", row, k, v)
            for k, v in (
                ("n", n),
                ("diff_hr_gt", -0.05),
                ("ci_lo", -0.08),
                ("ci_hi", -0.02),
                ("p_holm", 0.01),
            )
        ]
    for s, variants in (
        ("P6", ("grounded_final", "no_verifier", "template_fixed")),
        ("P6_mllm", mf.HALL_COMMON),
    ):
        for v in variants:
            row = f"{v} on {s} (level)"
            ab5 += [
                _r("ab5", row, "hr_gt", 0.2),
                _r("ab5", row, "hr_gt_ci_lo", 0.15),
                _r("ab5", row, "hr_gt_ci_hi", 0.25),
            ]
    ab4 = []
    for other in ("gradcam", "decoder"):
        row = f"token deletion: alpha-{other}"
        ab4 += [
            _r("ab4", row, "diff", -0.01),
            _r("ab4", row, "diff_ci_lo", -0.02),
            _r("ab4", row, "diff_ci_hi", 0.0),
        ]
    return ab2, ab5, ab4


def ablation5_per_image() -> tuple[list[dict[str, str]], dict[str, str]]:
    """8 P6 images (u7 flagged), the first 4 also in P6_mllm; and each image's part."""
    rows = []
    for i in range(8):
        variants = ["grounded_final", "no_verifier", "template_fixed"]
        if i < 4:
            variants += ["image_baseline"]
        for j, v in enumerate(variants):
            rc = (i + j) % 3
            rows.append(
                {
                    "uid": f"u{i}",
                    "variant": v,
                    "flagged": str(int(i == 7)),
                    "checkable": str(1 + rc),
                    "wrong": str((i * j) % (2 + rc)),
                    "no_region": "0",
                    "verdict_wrong": str(int(i % 2 == 0)),
                    "region_checkable": str(rc),
                    "region_wrong": str(min(rc, i % 2)),
                    "verdict_right": "1",
                }
            )
    parts = ("diffseg_heldout", "sidset_tampered", "brgen", "real")
    return rows, {f"u{i}": parts[i % 4] for i in range(8)}


def _p1_row(rng: np.random.Generator, head: str, g: str, i: int) -> dict[str, str]:
    label = "generated" if i % 2 else "real"
    p = float(np.clip(rng.normal(0.3 if label == "generated" else 0.7, 0.2), 0, 1))
    return {
        "uid": f"{g}/{i}",
        "head": head,
        "version": "raw",
        "generator": g,
        "label": label,
        "p_real": f"{p:.6f}",
        "label_pred": "real" if p >= 0.5 else "generated",
    }


def p1_csv(seed: int, heads: tuple[str, ...]) -> list[dict[str, str]]:
    """20 images per generator and head (alternating real / generated), in the raw files and
    again in the harmonized files (same labels, new draws), as the real P1 CSVs hold both."""
    rng = np.random.default_rng(seed)
    raw = [_p1_row(rng, h, g, i) for h in heads for g in mf.GENERATORS for i in range(20)]
    return raw + [{**_p1_row(rng, r["head"], r["generator"], i % 20), "version": "harmonized"}
                  for i, r in enumerate(raw)]  # fmt: skip


def rescore_p2(n: int = 30) -> list[dict[str, str]]:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n):
        gt = int(rng.integers(700, 4000))  # 1.1-6.1% of 65,536 pixels: inside SHARE_RANGE
        tp = int(rng.integers(0, gt))
        rows.append(
            {
                "uid": f"p2/{i}",
                "base_type": ("real", "ai")[i % 2],
                "label_pred": "edited",
                "tp": str(tp),
                "fp": str(int(rng.integers(0, 500))),
                "fn": str(gt - tp),
                "tn": "0",
                "pixels": "65536",
                "gt_pixels": str(gt),
            }
        )
    return rows


def dev_split(rescore: Sequence[Mapping[str, Any]], every: int = 5) -> dict[str, Any]:
    """A CP4 dev split for the dry run: every ``every``-th P2 uid plus two P1-like uids, with its
    sorted-list SHA-256 (``eviground.eval.devsplit.file_list_sha256``)."""
    from eviground.eval.devsplit import file_list_sha256

    uids = [r["uid"] for r in rescore][::every] + ["p1/dev-a", "p1/dev-b"]
    return {"dev_uids": uids, "dev_sha256": file_list_sha256(uids)}


def p3b_rows() -> list[dict[str, Any]]:
    c = ("real", "generated", "edited")
    return [_r("p3b", "confusion", f"{t}->{p}", 10 if t == p else 2) for t in c for p in c]


def faith_rows() -> list[dict[str, Any]]:
    out = []
    for part in mf.PARTS:
        for m in ("decoder", "gradcam", "random"):
            out.append(_r("faith", f"P6 {part} {m}", "token_deletion_auc", 0.3))
        out.append(_r("faith", f"P6 {part} decoder", "token_deletion_verdict", "faithful"))
    return out


def token() -> dict[str, Any]:
    steps = ("heads", "fusion", "trace", "semantic_lora")
    return {
        "randomization": {
            "validation": {
                m: [{"step": s, "ssim_mean": 0.6 - 0.1 * k} for k, s in enumerate(steps)]
                for m in ("decoder", "gradcam")
            }
        }
    }


def cp4_dev_rows() -> list[dict[str, Any]]:
    return [_r("cp4_dev", "P2 unified patch probe", "iou_edited", 0.2)]


COCO_LICENCES = [
    {"id": 1, "name": "Attribution-NonCommercial-ShareAlike License"},
    {"id": 2, "name": "Attribution-NonCommercial License"},
    {"id": 3, "name": "Attribution-NonCommercial-NoDerivs License"},
    {"id": 4, "name": "Attribution License"},
    {"id": 5, "name": "Attribution-ShareAlike License"},
    {"id": 6, "name": "Attribution-NoDerivs License"},
    {"id": 7, "name": "No known copyright restrictions"},
    {"id": 8, "name": "United States Government Work"},
]


def _smooth_photo(rng: np.random.Generator) -> np.ndarray:
    b = rng.integers(0, 255, (16, 21, 3)).astype(np.uint8)
    return np.kron(b, np.ones((16, 16, 1), np.uint8))[:240, :320]


def _diffseg_version(img: np.ndarray, size: int, rng: np.random.Generator) -> dict[str, Any]:
    """The paper's centre crop and resize, then one edited box."""
    from PIL import Image

    from reporting import cocomatch as cm

    sq = np.asarray(Image.fromarray(cm.centre_square(img)).resize((size, size), Image.BICUBIC))
    out, edit = sq.copy(), np.zeros((size, size), bool)
    edit[60:140, 70:180] = True
    out[edit] = rng.integers(0, 255, (int(edit.sum()), 3))
    return {"image": out, "edited": edit}


def _coco_zip(path: Any, split: str, part: list) -> dict[str, Any]:
    """One fake COCO image zip; returns its caption-file content."""
    import io
    import zipfile

    from PIL import Image

    images = []
    with zipfile.ZipFile(path, "w") as z:
        for cid, img, lic in part:
            name = f"COCO_{split}_{cid:012d}.jpg"
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, "JPEG", quality=95)
            z.writestr(f"{split}/{name}", buf.getvalue())
            url = f"https://farm1.staticflickr.com/1/{cid}_ab12cd_z.jpg"
            images.append({"id": cid, "file_name": name, "license": lic, "flickr_url": url})
    return {"licenses": COCO_LICENCES, "images": images}


def _oembed_stub(ids: list[int], gone: set[str]):
    from reporting import figlicence as fl

    by_url = {urllib_quote(fl.short_url(str(cid))): str(cid) for cid in ids}

    def fetch(url: str) -> tuple[int, bytes]:
        cid = next((c for u, c in by_url.items() if url.endswith(u)), None)
        if cid is None or cid in gone:
            return 404, b""
        body = {"author_name": f"Fake Author {cid}", "web_page": f"https://flickr.com/p/{cid}"}
        return 200, json.dumps({**body, "license": "fake"}).encode()

    return fetch


def coco_world(real_uids: list[str], folder: Any, size: int = 256) -> dict[str, Any]:
    """A tiny COCO 2014 for notebook 29's dry run: one smooth "photo" per real-base uid (plus
    distractors) in train/val zips with caption files, the DiffSeg30k version of each photo
    (paper's centre crop and resize, one edited box), and an oEmbed stub. Fixed by index: every
    4th photo has an -ND licence, every 5th is duplicated (ambiguous), every 7th is gone from
    Flickr (404)."""
    import zipfile
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    entries, p2 = [], {}
    for i, uid in enumerate(real_uids):
        img = _smooth_photo(rng)
        p2[uid] = _diffseg_version(img, size, rng)
        entries.append((1000 + i, img, 6 if i % 4 == 0 else (1, 2, 4, 5, 7, 8)[i % 6]))
        if i % 5 == 1:
            entries.append((5000 + i, img.copy(), 4))  # a duplicate photo: ambiguous
    entries += [(9000 + j, _smooth_photo(rng), 4) for j in range(10)]
    zips, caps = {}, []
    for k, split in enumerate(("train2014", "val2014")):
        part = entries[k::2]
        path = folder / f"{split}.zip"
        caps.append(_coco_zip(path, split, part))
        zips[split] = {"path": path, "prefix": f"{split}/", "count": len(part)}
    ann = folder / "annotations_trainval2014.zip"
    with zipfile.ZipFile(ann, "w") as z:
        for split, js in zip(("train2014", "val2014"), caps, strict=True):
            z.writestr(f"annotations/captions_{split}.json", json.dumps(js))
    gone = {str(1000 + i) for i in range(len(real_uids)) if i % 7 == 2}
    fetch = _oembed_stub([e[0] for e in entries], gone)
    return {"zips": zips, "annotations": ann, "p2": p2, "fetch": fetch}


def urllib_quote(s: str) -> str:
    import urllib.parse

    return urllib.parse.quote(s, safe="")


def _cp6_record(part: str, image: np.ndarray) -> tuple[dict, dict, np.ndarray | None]:
    """A fake evidence record, its region masks and the true edit mask of one P6 image; the
    region numbers that come from the image are computed from ``image`` as notebook 14 does."""
    from reporting import claimflow

    size = image.shape[0]
    edited = part in ("diffseg_heldout", "sidset_tampered", "brgen")
    pred = (
        {"real": 0.2, "fully_generated": 0.05, "locally_edited": 0.9}
        if edited
        else {"real": 0.8, "fully_generated": 0.1, "locally_edited": 0.2}
    )
    record = {
        "prediction": pred,
        "verdict": "locally_edited" if edited else "real",
        "global": [
            {"id": "G1", "type": "branch_reliance", "semantic": 0.6, "trace": 0.4},
            {"id": "G2", "type": "image_freq_anomaly", "value": 0.011},
            {"id": "G3", "type": "image_noise_anomaly", "value": 0.044},
        ],
        "regions": [],
    }
    masks, truth = {}, None
    if edited:
        truth = np.zeros((size, size), bool)
        truth[8:40, 8:40] = True
        for rid, (x, y, w, h) in (("E1", (8, 8, 24, 24)), ("E2", (40, 40, 16, 16))):
            m = np.zeros((size, size), bool)
            m[y : y + h, x : x + w] = True
            masks[rid] = m
            got = claimflow.recompute_region_stats(image, m)
            record["regions"].append({"id": rid, **got, "mask_conf": 0.85, "attr_mass": 0.1})
    return record, masks, truth


def _cp6_report(record: dict, i: int) -> dict:
    """A fake grounded result as the CP6 run stores it: the first report checked by the verifier,
    failing claims dropped after two retries."""
    from eviground.explain import verifier

    verdict = record["verdict"]
    conf = record["prediction"][verdict]
    claims = [
        {
            "claim_type": "global",
            "text": "The image shows a low frequency anomaly (0.011).",
            "evidence_ids": ["G2"],
        }
    ]
    if record["regions"]:
        claims.append(
            {
                "claim_type": "edited_region",
                "text": f"Region E{1 + i % 2} looks edited.",
                "evidence_ids": [f"E{1 + i % 2}"],
            }
        )
    if record["regions"] and i % 4 == 0:  # a region claim citing a region that does not exist
        claims.append(
            {
                "claim_type": "edited_region",
                "text": "Region E9 looks edited.",
                "evidence_ids": ["E9"],
            }
        )
    if i % 2 == 0:  # a limitation claim quoting numbers without citing evidence: rule (b) fails
        claims.append(
            {
                "claim_type": "limitation",
                "text": f"The edited score is high ({conf}).",
                "evidence_ids": [],
            }
        )
    first = {"verdict": verdict, "confidence": conf, "claims": claims, "limitations": "none"}
    checks = verifier.verify(first, record)
    failed = len(checks["failed"])
    final = {**first, "claims": list(checks["passed"])}
    return {
        "first_text": "{}",
        "first_report": first,
        "first_parse_error": None,
        "first_checks": checks,
        "retries": 2 if failed else 0,
        "rejections": [[e[1] for f in checks["failed"] for e in f["errors"]]]
        * (2 if failed else 0),
        "dropped_claims": failed,
        "verdict_replaced": False,
        "confidence_replaced": False,
        "final_report": final,
    }


def cp6_world(root: Any, parts: Mapping[str, str], flagged: Iterable[str], seed: int = 42) -> dict:
    """The dry run's post-hoc CP6 inputs: the reports file and the evidence bundles of the fake P6
    images, and the hashed CP6 counts written into the fake cp6 files by the same functions the
    reproduction check uses (so the dry run passes it; a tampered copy must STOP)."""
    from eviground.explain import ablation5, cp6analysis, evidence, regions, verifier

    root = Path(root)
    bundles = root / "runs" / "explain" / f"p6_unified_ctx_seed{seed}"
    results, records, truth, label, images = [], {}, {}, {}, {}
    rng = np.random.default_rng(seed)
    for i, (u, part) in enumerate(sorted(parts.items())):
        images[u] = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
        rec, masks, t = _cp6_record(part, images[u])
        records[u], truth[u] = rec, t
        label[u] = "edited" if t is not None else part
        evidence.save_bundle(
            bundles,
            u,
            rec,
            {k: regions.rle_encode(m) for k, m in masks.items()},
            {"decoder": np.zeros((16, 16))},
            {"real": 0.5, "generated": 0.1, "edited": 0.4},
            0.6,
        )
        results.append({"uid": u, **_cp6_report(rec, i)})
    jsonl = root / "runs" / "cp6" / f"p6_grounded_reports_seed{seed}.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in results))
    bad = set(flagged)
    keep = [u for u in sorted(parts) if u not in bad]
    hr = {}
    for variant, key in (("grounded_final", "final_report"), ("no_verifier", "first_report")):
        reps = {r["uid"]: r[key] for r in results}
        hr[variant] = ablation5.pooled(
            ablation5.per_image(reps, keep, label, truth, records, variant=variant)
        )
    for name, update in (
        (
            f"cp6_reports_seed{seed}.json",
            {
                "first_pass_p6": verifier.first_pass_metrics(results),
                "retries": {
                    str(k): v for k, v in sorted(Counter(r["retries"] for r in results).items())
                },
                "dropped_claims": sum(r["dropped_claims"] for r in results),
            },
        ),
        (
            f"cp6_analysis_seed{seed}.json",
            {"criterion_1_final_reports": cp6analysis.final_check(results, records)},
        ),
    ):
        p = root / "runs" / "cp6" / name
        data = json.loads(p.read_text()) if p.is_file() else {}
        data.update(update)
        if name.startswith("cp6_analysis"):
            for variant, v in hr.items():
                data.setdefault("hr_gt", {}).setdefault("P6", {}).setdefault(variant, {}).update(v)
        p.write_text(json.dumps(data))
    return {
        "jsonl": jsonl,
        "bundles": bundles,
        "label": label,
        "mask": truth,
        "records": records,
        "images": images,
    }
