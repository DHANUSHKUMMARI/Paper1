"""Batch 2 helpers (ANALYSIS_PLAN, 1 Jan 2027, post hoc; NOT YET APPROVED for GPU):

- **c** (notebook 47): deterministic stratified selection of qualitative example masks with
  per-image licence metadata (no dataset pixels ever leave Drive).
- **g** (notebook 48): weak-control summary helpers for the frozen CLIP ViT-L/14 linear patch
  probe on BR-Gen (explicitly labelled as a weak control, not the full light-decoder control).
- **e** (notebook 49): Qwen3-VL-8B timing gate, paired image-by-image execution checks, prompts
  for all three conditions (without ground truth) and the documented box-filtering rule.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

SEED = 42
BALANCE_FACTOR = 1.48
SPARE_CU = 0.4
CAPS: dict[str, dict[str, float]] = {
    "c": {"cap": 2.5, "stop": 2.1},
    "g": {"cap": 1.0, "stop": 0.6},
    "e": {"cap": 6.0, "stop": 5.6},
}
KAGGLE_WALL_CAPS_H: dict[str, float] = {
    "c": 2.0,
    "g": 2.0,
    "e": 8.0,
}

WEAK_CONTROL_LABEL = (
    "weak control: linear patch probe on frozen CLIP ViT-L/14 features without LoRA"
)
RADAR_DISCLOSURE = (
    "RADAR, released weights, as run by us; failed pre-registered check on its own example"
)

QWEN3VL_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3VL_CONDITIONS = ("image_only", "image_verdict", "image_full_record")
QWEN3VL_TIMING_N = 20

LICENCES: dict[str, dict[str, Any]] = {
    "opensdid": {
        "dataset": "OpenSDID",
        "licence": "CC BY-SA 4.0 (source photos: megalith-10m)",
        "redistribute_raw": True,
        "share_alike": True,
        "journal_figure_check_required": True,
        "note": "Requires attribution and share-alike notice; confirm publisher policy.",
    },
    "brgen_coco": {
        "dataset": "BR-Gen (COCO source)",
        "licence": "CC BY 4.0 (COCO 2017 annotations/images per Flickr licence)",
        "redistribute_raw": False,
        "share_alike": False,
        "journal_figure_check_required": True,
        "note": "Verify individual source photo licence before printing in a journal figure.",
    },
    "brgen_imagenet": {
        "dataset": "BR-Gen (ImageNet source)",
        "licence": "ImageNet Terms of Access (non-commercial research; no raw redistribution)",
        "redistribute_raw": False,
        "share_alike": False,
        "journal_figure_check_required": True,
        "note": "Raw redistribution restricted; confirm journal figure exception/policy.",
    },
    "brgen_places": {
        "dataset": "BR-Gen (Places source)",
        "licence": "Places365 research-only terms (no raw redistribution)",
        "redistribute_raw": False,
        "share_alike": False,
        "journal_figure_check_required": True,
        "note": "Raw redistribution restricted; confirm journal figure exception/policy.",
    },
}


def tie_hash(uid: str, seed: int = SEED) -> str:
    """Deterministic SHA-256 tie-breaker matching ``eval.precision.p1_sample``."""
    return hashlib.sha256(f"{seed}:{uid}".encode()).hexdigest()


def licence_info(dataset: str, source: str = "") -> dict[str, Any]:
    """Return licence metadata for a selected example image."""
    ds = (dataset or "").strip().lower()
    src = (source or "").strip().lower()
    if "opensdid" in ds:
        return dict(LICENCES["opensdid"])
    if "coco" in src:
        return dict(LICENCES["brgen_coco"])
    if "imagenet" in src:
        return dict(LICENCES["brgen_imagenet"])
    if "places" in src:
        return dict(LICENCES["brgen_places"])
    return {
        "dataset": dataset or "unknown",
        "licence": "UNVERIFIED — check before journal submission",
        "redistribute_raw": False,
        "share_alike": False,
        "journal_figure_check_required": True,
        "note": f"Unrecognized source {source!r}; manual licence review required.",
    }


def select_examples(
    rows: Sequence[Mapping[str, Any]],
    *,
    per_bucket: int = 2,
    seed: int = SEED,
    require_flux_failure: bool = False,
) -> list[dict[str, Any]]:
    """Deterministically select success, median and failure examples by per-image IoU.

    Each row needs ``uid``, ``iou`` and ``dataset`` (optional: ``source``, ``editor``).
    Tie-breaks use :func:`tie_hash`. Zero images are selected by eye.
    """
    if per_bucket <= 0:
        raise ValueError("per_bucket must be positive")
    clean: list[dict[str, Any]] = []
    for r in rows:
        iou = float(r["iou"])
        if not math.isfinite(iou):
            continue
        clean.append(dict(r, iou=iou, _tie=tie_hash(str(r["uid"]), seed)))
    if len(clean) < 3 * per_bucket:
        raise ValueError(f"need at least {3 * per_bucket} valid rows, got {len(clean)}")

    by_asc = sorted(clean, key=lambda r: (r["iou"], r["_tie"]))
    by_desc = sorted(clean, key=lambda r: (-r["iou"], r["_tie"]))

    picked: list[dict[str, Any]] = []
    used: set[str] = set()

    def _add(item: Mapping[str, Any], bucket: str) -> None:
        uid = str(item["uid"])
        used.add(uid)
        out = {k: v for k, v in item.items() if k != "_tie"}
        out["bucket"] = bucket
        out["licence"] = licence_info(str(item.get("dataset", "")), str(item.get("source", "")))
        picked.append(out)

    # 1. Successes: highest IoU
    for item in by_desc:
        if len([p for p in picked if p["bucket"] == "success"]) >= per_bucket:
            break
        if str(item["uid"]) not in used:
            _add(item, "success")

    # 2. Failures: lowest IoU (optionally reserve one slot for FLUX)
    failures_added = 0
    if require_flux_failure:
        for item in by_asc:
            ed = str(item.get("editor", "")).upper()
            if "FLUX" in ed and str(item["uid"]) not in used:
                _add(item, "failure")
                failures_added += 1
                break
    for item in by_asc:
        if failures_added >= per_bucket:
            break
        if str(item["uid"]) not in used:
            _add(item, "failure")
            failures_added += 1

    # 3. Medians: closest to the median IoU among remaining rows
    med_iou = float(np.median([r["iou"] for r in clean]))
    remaining = [r for r in clean if str(r["uid"]) not in used]
    by_med = sorted(remaining, key=lambda r: (abs(r["iou"] - med_iou), r["_tie"]))
    for item in by_med[:per_bucket]:
        _add(item, "median")

    return picked


def cap_check_timing(
    elapsed_s: float,
    n_done: int,
    n_total: int,
    rate_cu_h: float,
    stop_at: float,
    factor: float = BALANCE_FACTOR,
) -> dict[str, Any]:
    """Project total balance CU from the first ``n_done`` timed images."""
    if n_done <= 0 or n_total <= 0:
        raise ValueError("n_done and n_total must be positive")
    sec_per_img = float(elapsed_s) / n_done
    projected_s = sec_per_img * n_total
    projected_cu_rate = (projected_s / 3600.0) * rate_cu_h
    projected_cu = projected_cu_rate * factor
    return {
        "n_done": n_done,
        "n_total": n_total,
        "elapsed_s": round(float(elapsed_s), 2),
        "sec_per_image": round(sec_per_img, 3),
        "projected_hours": round(projected_s / 3600.0, 3),
        "projected_cu_rate": round(projected_cu_rate, 3),
        "projected_cu_balance": round(projected_cu, 3),
        "stop_at": round(float(stop_at), 3),
        "fits": projected_cu <= stop_at,
    }


def paired_order(uids: Sequence[str]) -> list[str]:
    """Deterministic sorted unique uids for image-by-image paired execution."""
    return sorted({str(u) for u in uids})


def paired_prefix(
    records: Iterable[Mapping[str, Any]],
    conditions: Sequence[str] = QWEN3VL_CONDITIONS,
) -> tuple[list[str], int]:
    """Return ``(complete_uids, n_partial_dropped)`` preserving only fully paired images."""
    needed = set(conditions)
    seen: dict[str, set[str]] = {}
    for rec in records:
        uid = str(rec["uid"])
        cond = str(rec["condition"])
        seen.setdefault(uid, set()).add(cond)
    complete = sorted(u for u, cs in seen.items() if needed <= cs)
    dropped = len(seen) - len(complete)
    return complete, dropped


def _valid_box(box: Any) -> bool:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return False
    return all(math.isfinite(v) for v in (x0, y0, x1, y1)) and x1 > x0 and y1 > y0


def filter_region_claims(
    claims: Iterable[Mapping[str, Any]], *, all_boxes: bool = False
) -> list[dict[str, Any]]:
    """Apply the documented MLLM box-filtering rule beside Eq. (19).

    - ``all_boxes=False`` (main-table rule): keep claims typed ``edited_region`` plus untyped
      claims that carry a valid ``[x0, y0, x1, y1]`` box.
    - ``all_boxes=True`` (all-boxes row): keep every claim that carries a valid box.
    """
    kept: list[dict[str, Any]] = []
    for c in claims:
        if not _valid_box(c.get("box")):
            continue
        ctype = str(c.get("type") or "").strip().lower()
        if all_boxes or ctype in ("", "edited_region"):
            kept.append(dict(c))
    return kept


_SCHEMA_INSTRUCTION = (
    "Return ONLY a JSON object with keys: "
    '"verdict" ("real", "generated", or "edited") and '
    '"claims" (list of objects with keys "type", "text", "box" [x0, y0, x1, y1] in normalized '
    '0..1 coordinates or null, and optional "evidence_id"). '
    'Use type "edited_region" for any localized edit claim.'
)


def build_qwen3vl_prompt(
    condition: str,
    *,
    verdict: Mapping[str, Any] | None = None,
    evidence_record: Mapping[str, Any] | None = None,
) -> str:
    """Build the condition-specific prompt for Qwen3-VL-8B (never includes ground truth)."""
    if condition == "image_only":
        return (
            "Inspect this image for AI generation or local AI editing. "
            + _SCHEMA_INSTRUCTION
        )
    if condition == "image_verdict":
        if verdict is None:
            raise ValueError("image_verdict requires verdict")
        v_text = json.dumps(
            {
                "label_pred": verdict.get("label_pred"),
                "p_real": verdict.get("p_real"),
                "p_generated": verdict.get("p_generated"),
                "p_edited": verdict.get("p_edited"),
            },
            sort_keys=True,
        )
        return (
            "Inspect this image for AI generation or local AI editing. "
            f"Detector verdict: {v_text}. "
            + _SCHEMA_INSTRUCTION
        )
    if condition == "image_full_record":
        if evidence_record is None:
            raise ValueError("image_full_record requires evidence_record")
        sanitized = {
            k: v
            for k, v in evidence_record.items()
            if k not in ("gt_mask", "ground_truth", "label", "true_regions")
        }
        rec_text = json.dumps(sanitized, sort_keys=True)
        return (
            "Inspect this image for AI generation or local AI editing. "
            f"Structured evidence record (cite evidence_id when referencing items): {rec_text}. "
            + _SCHEMA_INSTRUCTION
        )
    raise ValueError(f"unknown condition: {condition!r}")


def weak_control_summary(
    ours_iou: float,
    ours_mcc: float,
    probe_iou: float,
    probe_mcc: float,
    *,
    sem_iou: float | None = None,
    sem_mcc: float | None = None,
) -> dict[str, Any]:
    """Summarize the BR-Gen CLIP linear patch probe with its mandatory weak-control label."""
    out: dict[str, Any] = {
        "control_label": WEAK_CONTROL_LABEL,
        "full_control_limitation": (
            "Does not replace a CLIP ViT-L/14 encoder with a light decoder trained with the "
            "same augmentation; that full control remains a stated limitation."
        ),
        "ours_iou": round(float(ours_iou), 4),
        "ours_mcc": round(float(ours_mcc), 4),
        "probe_iou": round(float(probe_iou), 4),
        "probe_mcc": round(float(probe_mcc), 4),
        "ours_minus_probe_iou": round(float(ours_iou - probe_iou), 4),
        "ours_minus_probe_mcc": round(float(ours_mcc - probe_mcc), 4),
    }
    if sem_iou is not None and sem_mcc is not None:
        out["semantic_only_iou"] = round(float(sem_iou), 4)
        out["semantic_only_mcc"] = round(float(sem_mcc), 4)
        out["semantic_only_minus_probe_iou"] = round(float(sem_iou - probe_iou), 4)
        out["semantic_only_minus_probe_mcc"] = round(float(sem_mcc - probe_mcc), 4)
    return out


def save_example_grid(
    panels: Sequence[Mapping[str, Any]],
    out_path: Path | str,
    title: str = "Qualitative Localization Comparison",
) -> Path:
    """Render a Drive-only qualitative comparison grid (no pixels are ever committed)."""
    import matplotlib.pyplot as plt  # lazy import for headless CPU tests

    if not panels:
        raise ValueError("panels must not be empty")
    cols = list(panels[0]["columns"])
    n_rows, n_cols = len(panels), len(cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.6 * n_rows), squeeze=False)
    for i, row in enumerate(panels):
        for j, col in enumerate(cols):
            ax = axes[i][j]
            img = row["images"].get(col)
            if img is None:
                ax.text(0.5, 0.5, "not saved", ha="center", va="center", fontsize=8)
                ax.set_facecolor("#f0f0f0")
            else:
                cmap = "gray" if np.ndim(img) == 2 else None
                ax.imshow(img, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(col, fontsize=8)
            if j == 0:
                ax.set_ylabel(str(row.get("row_label", "")), fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def detect_platform() -> str:
    """Detect runtime platform: ``'kaggle'``, ``'colab'``, or ``'local'``."""
    if Path("/kaggle/working").is_dir():
        return "kaggle"
    if Path("/content").is_dir():
        return "colab"
    return "local"


def resolve_batch2_out(
    subdir: str, *, platform: str | None = None, base: Path | None = None
) -> Path:
    """Return the writable output folder for a Batch 2 notebook on Kaggle, Colab or local."""
    plat = platform or detect_platform()
    if plat == "kaggle":
        out = Path("/kaggle/working/Paper1_batch2") / subdir
    elif base is not None:
        out = Path(base) / "batch2" / subdir
    else:
        out = Path("runs/batch2") / subdir
    out.mkdir(parents=True, exist_ok=True)
    return out


def kaggle_t4_qwen_config(n_gpus: int) -> dict[str, Any]:
    """Choose safe dtype/quantization for ``Qwen/Qwen3-VL-8B-Instruct`` on Kaggle T4 GPUs.

    Tesla T4 (sm_75) has no native bfloat16:
    - 2+ T4 GPUs (32 GB VRAM total): full ``float16`` sharded with ``device_map='auto'``.
    - 1 T4 GPU (16 GB VRAM): 4-bit NF4 quantization via ``bitsandbytes``.
    - 0 GPUs (CPU/dry run): metadata only.
    """
    if n_gpus >= 2:
        return {
            "dtype": "float16",
            "load_in_4bit": False,
            "device_map": "auto",
            "quantization": "none",
            "disclosure": f"float16 sharded across {n_gpus}x T4 (no native bf16 on sm_75)",
        }
    if n_gpus == 1:
        return {
            "dtype": "float16",
            "load_in_4bit": True,
            "device_map": "auto",
            "quantization": "bitsandbytes-nf4-4bit",
            "disclosure": "4-bit NF4 quantization on single 16 GB T4 (no native bf16 on sm_75)",
        }
    return {
        "dtype": "none",
        "load_in_4bit": False,
        "device_map": "cpu",
        "quantization": "dry-run",
        "disclosure": "no GPU detected (dry run / CPU metadata only)",
    }


def _gdrive_service(secret_value: str) -> Any:
    """Build a Google Drive v3 client from a Kaggle Secret value (never logged).

    Accepts a service-account JSON string, an authorized-user OAuth JSON string,
    or a raw OAuth2 bearer access token.
    """
    from google.oauth2 import credentials as oauth_creds
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    raw = (secret_value or "").strip()
    if not raw:
        raise ValueError("GDRIVE_TOKEN secret is empty")
    if raw.startswith("{"):
        info = json.loads(raw)
        if info.get("type") == "service_account":
            creds = service_account.Credentials.from_service_account_info(
                info, scopes=["https://www.googleapis.com/auth/drive"]
            )
        else:
            creds = oauth_creds.Credentials.from_authorized_user_info(
                info, scopes=["https://www.googleapis.com/auth/drive"]
            )
    else:
        creds = oauth_creds.Credentials(token=raw)
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def pull_drive_files(
    file_ids: Mapping[str, str],
    dest_dir: Path | str,
    secret_value: str,
) -> dict[str, Path]:
    """Download required Google Drive files (skipping folder IDs and existing files)."""
    from googleapiclient.http import MediaIoBaseDownload

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    service = _gdrive_service(secret_value)
    out: dict[str, Path] = {}
    for name, fid in file_ids.items():
        if name.endswith("_folder"):
            continue
        target = dest / name
        if target.is_file() and target.stat().st_size > 0:
            out[name] = target
            continue
        req = service.files().get_media(fileId=fid)
        with open(target, "wb") as fh:
            downloader = MediaIoBaseDownload(fh, req)
            done = False
            while not done:
                _, done = downloader.next_chunk()
        out[name] = target
    return out


def pull_drive_folder_json(
    folder_id: str,
    dest_dir: Path | str,
    secret_value: str,
    *,
    exclude_suffix: str = ".regions.json",
) -> int:
    """Download all ``*.json`` evidence files from a Drive folder (skipping existing files)."""
    from googleapiclient.http import MediaIoBaseDownload

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    service = _gdrive_service(secret_value)
    downloaded = 0
    page_token: str | None = None
    while True:
        resp = (
            service.files()
            .list(
                q=f"'{folder_id}' in parents and trashed = false",
                fields="nextPageToken, files(id, name)",
                pageSize=200,
                pageToken=page_token,
            )
            .execute()
        )
        for item in resp.get("files", []):
            name = str(item["name"])
            if not name.endswith(".json") or (exclude_suffix and name.endswith(exclude_suffix)):
                continue
            target = dest / name
            if target.is_file() and target.stat().st_size > 0:
                downloaded += 1
                continue
            req = service.files().get_media(fileId=str(item["id"]))
            with open(target, "wb") as fh:
                downloader = MediaIoBaseDownload(fh, req)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            downloaded += 1
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return downloaded


def push_drive_outputs(
    out_dir: Path | str,
    runs_folder_id: str,
    secret_value: str,
    *,
    subfolder: str = "batch2",
) -> list[str]:
    """Upload every file in ``out_dir`` to ``runs/<subfolder>/<out_dir.name>/`` on Drive."""
    from googleapiclient.http import MediaFileUpload

    src = Path(out_dir)
    if not src.is_dir():
        return []
    service = _gdrive_service(secret_value)

    def _ensure_folder(parent_id: str, title: str) -> str:
        q = (
            f"'{parent_id}' in parents and name = '{title}' "
            "and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
        )
        items = service.files().list(q=q, fields="files(id, name)", pageSize=5).execute()
        files = items.get("files", [])
        if files:
            return str(files[0]["id"])
        meta = {
            "name": title,
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [parent_id],
        }
        return str(service.files().create(body=meta, fields="id").execute()["id"])

    batch_id = _ensure_folder(runs_folder_id, subfolder)
    target_id = _ensure_folder(batch_id, src.name)
    uploaded: list[str] = []
    for f in sorted(src.iterdir()):
        if not f.is_file():
            continue
        media = MediaFileUpload(str(f), resumable=True)
        meta = {"name": f.name, "parents": [target_id]}
        service.files().create(body=meta, media_body=media, fields="id").execute()
        uploaded.append(f.name)
    return uploaded
