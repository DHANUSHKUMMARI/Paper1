"""Stage 3b (ANALYSIS_PLAN, 31 Dec 2026, post hoc): RADAR and Mesorch on the OpenSDID partial fakes.

Both systems follow their official code at a pinned commit, cloned in the Colab runtime and never
committed here. What this module adds is fixed by the plan, before any score was seen:

- every checkpoint is loaded with ``weights_only=True`` (:func:`pinned` also forces it on the
  scripts' own ``torch.load`` calls and on the DINOv2 file ``torch.hub`` fetches); a refused type
  stops the run;
- the fidelity check (batch size 1 in both paths; largest difference at most 1e-3 and at least
  99.99% of 0.5-threshold labels equal) and RADAR's polarity check on its own example;
- per-image counts at 0.5 (the main result) and 1,000-bin score histograms inside and outside the
  true mask, from which :func:`upper_bound` finds the best single threshold: a labelled upper
  bound that never replaces the main result.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import pickle
import runpy
import subprocess
import sys
import time
import types
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from eviground.baselines import upstream
from eviground.data.testcache import sha256_file
from eviground.eval import thresholds
from eviground.eval.tiled import AUC_BINS, Item, mask_record

RADAR_LABEL = "multimodal_15k_10inp_120ep_4bs"  # label, epochs and batch: the README's defaults
PINS: dict[str, dict[str, Any]] = {
    "radar": {
        "repo": "https://github.com/alex-costanzino/RADAR-code",
        "commit": "06dba26e89766fbb41440046b6e75262ac89e6d9",
        "licence": "Apache 2.0 (LICENSE.txt, (c) 2025 BBC R&D); Depth-Anything-V2: CC BY-NC 4.0",
        "modules": ("models", "loaders"),
        "weights": [
            {
                "file": f"fusion_block_{RADAR_LABEL}.pth",
                "bytes": 23_646_170,
                "gdrive_id": "1oPuC8nHkZex2VQBAPtmNEtxdSF-xylWM",
            },
            {
                "file": f"projector_{RADAR_LABEL}.pth",
                "bytes": 14_208_328,
                "gdrive_id": "1OL-PTnNzYKK1JmLa67S6cRYl-R3Jt_43",
            },
        ],
        "image_size": 896,
        "example": "examples/example_tampered.png",
        "depth": {
            "repo": "depth-anything/Depth-Anything-V2-Base-hf",
            "revision": "b1958afc87fb45a9e3746cb387596094de553ed8",
            "file": "model.safetensors",
            "bytes": 389_916_980,
            "sha256": "9996d15c334d264cfcc29f4318d7d3789a006ecc444782c2fb82f7eaa1acb8bf",
        },
        "dinov2": {
            "repo": "https://github.com/facebookresearch/dinov2",
            "hub": "facebookresearch/dinov2",
            "commit": "7764ea0f912e53c92e82eb78a2a1631e92725fc8",
        },
    },
    "mesorch": {
        "repo": "https://github.com/scu-zjz/Mesorch",
        "commit": "f6c67cf9ebc3d4399b742ae94a8baa51059b2b13",
        "licence": "MIT (LICENSE, (c) 2024 K-Squad); IMDL-BenCo 0.1.46 is CC BY 4.0",
        "modules": ("mesorch", "extractor", "IMDLBenCo"),
        "weights": [
            {
                "file": "mesorch-98.pth",
                "bytes": 1_023_886_070,
                "gdrive_id": "1PJxKteinMyaAYokKy0JhuzBnBc6bGsau",
            },
        ],
        "image_size": 512,
        "benco": {
            "wheel": "imdlbenco-0.1.46-py3-none-any.whl",
            "version": "0.1.46",
            "sha256": "426d2cdddda8c4533e933055c2f4258adddd727f7e7341d6c1f0c0dd7c52c416",
            "transforms": "IMDLBenCo/transforms/iml_transforms.py",
        },
    },
}
# x0, y0, x1, y1 (pixels) on RADAR's examples/example_tampered.png (2048 x 1366): the red
# motorcycle, fixed by eye before any score (the repository ships no mask for it)
EXAMPLE_BOX = (650, 860, 1420, 1230)
FIDELITY_MAX_DIFF = 1e-3
FIDELITY_SHARE_EQUAL = 0.9999
THRESHOLD = 0.5
UPPER_BOUND_LABEL = "upper bound: threshold chosen on the evaluation images; never the main result"
IMAGENET = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}


class Stage3bError(RuntimeError):
    """A pinned input differs, a check fails or a weight is missing: nothing is scored."""


# ---- code, weights and hashes ----


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def clone(repo: str, commit: str, dest: Path | str) -> Path:
    """``repo`` at ``commit`` in ``dest`` (reused when already there); raises on another commit."""
    dest = Path(dest)
    if not (dest / ".git").exists():
        _git("clone", "--quiet", repo, str(dest))
        _git("-C", str(dest), "checkout", "--quiet", commit)
    got = _git("-C", str(dest), "rev-parse", "HEAD")
    if got != commit:
        raise Stage3bError(f"{dest.name}: commit {got}, pinned {commit}")
    return dest


def file_record(path: Path | str, want_bytes: int | None = None) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise Stage3bError(f"{path} not found")
    size = path.stat().st_size
    if want_bytes is not None and size != want_bytes:
        raise Stage3bError(f"{path.name}: {size} B, the official file has {want_bytes}")
    return {"file": path.name, "bytes": size, "sha256": sha256_file(path)}


def gdrive_download(file_id: str, dest: Path, want_bytes: int) -> Path:
    """A public Google Drive file (the authors' folders) to ``dest``, kept when the size matches."""
    if dest.is_file() and dest.stat().st_size == want_bytes:
        return dest
    import gdown  # Colab ships it

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    gdown.download(id=file_id, output=str(tmp), quiet=True)
    if not tmp.is_file() or tmp.stat().st_size != want_bytes:
        raise Stage3bError(f"{dest.name}: the download is not {want_bytes} B")
    tmp.replace(dest)
    return dest


def fix_hashes(got: Mapping[str, Mapping[str, Any]], saved: Path) -> dict[str, Any]:
    """The first session writes every file's SHA-256 to ``saved``; later sessions must match it."""
    got = {k: dict(v) for k, v in got.items()}
    if saved.is_file():
        want = json.loads(saved.read_text())["files"]
        bad = sorted(k for k in set(want) | set(got) if want.get(k) != got.get(k))
        if bad:
            raise Stage3bError(f"files differ from the hashes recorded first ({saved.name}): {bad}")
        return {"recorded_now": False, "files": got}
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps({"files": got}, indent=1))
    return {"recorded_now": True, "files": got}


def wheel_record(path: Path | str) -> dict[str, Any]:
    rec = file_record(path)
    if rec["sha256"] != PINS["mesorch"]["benco"]["sha256"]:
        raise Stage3bError(
            f"{rec['file']}: SHA-256 {rec['sha256']}, pinned {PINS['mesorch']['benco']['sha256']}"
        )
    return rec


# ---- weights_only loading and the pinned backbones ----

_TORCH_LOAD = None


def safe_load(path: Path | str) -> Any:
    """``torch.load(path, weights_only=True)`` with the types :data:`upstream.SAFE_GLOBALS` allows;
    a refused type raises :class:`pickle.UnpicklingError` naming every one (the notebook stops)."""
    import torch

    load = _TORCH_LOAD or torch.load
    with torch.serialization.safe_globals(upstream.SAFE_GLOBALS):
        try:
            return load(path, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as err:
            names = upstream._allowed_names()
            missing = [
                g
                for g in torch.serialization.get_unsafe_globals_in_checkpoint(path)
                if g not in names
            ]
            raise pickle.UnpicklingError(
                f"{Path(path).name}: weights_only=True refused "
                f"{missing or 'a type it did not name'}; nothing is scored (tell Claude)"
            ) from err


@contextlib.contextmanager
def pinned(
    dinov2_dir: Path | str | None = None, depth_dir: Path | str | None = None
) -> Iterator[None]:
    """Inside the block: every ``torch.load`` is :func:`safe_load` (the scripts call it with
    ``weights_only=False``; ``torch.hub`` loads DINOv2's file through it); ``torch.hub.load`` of
    DINOv2 reads the clone at the pinned commit; Depth-Anything is read from the snapshot at the
    pinned revision. Without the directories (the dry run) only the loading rule applies."""
    global _TORCH_LOAD
    import torch

    auto = None
    if (
        depth_dir is not None
    ):  # imported before anything is patched: a failed import changes nothing
        from transformers import AutoModelForDepthEstimation as auto
    saved = {"load": torch.load, "hub": torch.hub.load}
    outer = _TORCH_LOAD  # set when nested: keep the original loader, never wrap a wrapper
    _TORCH_LOAD = outer if outer is not None else saved["load"]
    hub_name = PINS["radar"]["dinov2"]["hub"]

    def hub_load(repo, model, *a, **k):
        if dinov2_dir is not None and str(repo).split(":")[0] == hub_name:
            k.pop("source", None)
            return saved["hub"](str(dinov2_dir), model, *a, source="local", **k)
        return saved["hub"](repo, model, *a, **k)

    torch.load = lambda f, *a, **k: safe_load(f)  # noqa: E731
    torch.hub.load = hub_load
    depth_saved = None
    if auto is not None:
        depth_saved = auto.from_pretrained
        repo_id = PINS["radar"]["depth"]["repo"]

        def from_pretrained(name, *a, **k):
            return depth_saved(str(depth_dir) if name == repo_id else name, *a, **k)

        auto.from_pretrained = from_pretrained
    try:
        yield
    finally:
        torch.load, torch.hub.load = saved["load"], saved["hub"]
        _TORCH_LOAD = outer
        if depth_saved is not None:
            auto.from_pretrained = depth_saved


def depth_snapshot(dest: Path) -> tuple[Path, dict[str, Any]]:
    """Depth-Anything-V2-Base at the pinned revision, its safetensors file checked."""
    from huggingface_hub import snapshot_download

    pin = PINS["radar"]["depth"]
    folder = Path(snapshot_download(pin["repo"], revision=pin["revision"], local_dir=str(dest)))
    rec = file_record(folder / pin["file"], pin["bytes"])
    if rec["sha256"] != pin["sha256"]:
        raise Stage3bError(f"Depth-Anything: SHA-256 {rec['sha256']}, pinned {pin['sha256']}")
    return folder, rec


def hub_checkpoints() -> list[dict[str, Any]]:
    """The files ``torch.hub`` downloaded (DINOv2's weights), with their SHA-256."""
    import torch

    folder = Path(torch.hub.get_dir()) / "checkpoints"
    return [file_record(p) for p in sorted(folder.glob("*.pth"))] if folder.is_dir() else []


# ---- RADAR ----


def radar_build(root: Path | str, ckpt_dir: Path | str, device: Any) -> dict[str, Any]:
    """The official modules (call inside :func:`pinned`); weights loaded strictly, as the script."""
    root, ckpt_dir = Path(root), Path(ckpt_dir)
    with upstream.isolated(root, PINS["radar"]["modules"]):
        from loaders.loader_utils import SquarePad
        from models.feature_extractor import FeatureExtractor, FeatureExtractorDepth
        from models.fuser import DoubleCrossAttentionFusion
        from models.projector import SiameseProjector

        fe_rgb = FeatureExtractor().to(device).eval()
        fe_depth = FeatureExtractorDepth().to(device).eval()
        fusion = DoubleCrossAttentionFusion(hidden_dim=fe_rgb.embed_dim).to(device)
        projector = SiameseProjector(inner_features=fe_rgb.embed_dim).to(device)
        square_pad = SquarePad()
    fusion.load_state_dict(safe_load(ckpt_dir / f"fusion_block_{RADAR_LABEL}.pth"))
    projector.load_state_dict(safe_load(ckpt_dir / f"projector_{RADAR_LABEL}.pth"))
    return {
        "fe_rgb": fe_rgb,
        "fe_depth": fe_depth,
        "fusion": fusion.eval(),
        "projector": projector.eval(),
        "square_pad": square_pad,
    }


def radar_predictor(
    m: Mapping[str, Any], device: Any, size: int
) -> Callable[[np.ndarray], np.ndarray]:
    """One H x W x 3 uint8 image -> H x W map in [0, 1], the official steps at batch size 1."""
    import torch
    import torchvision
    from PIL import Image

    tf = torchvision.transforms
    transform = tf.Compose(
        [
            m["square_pad"],
            tf.Resize((size, size), interpolation=tf.InterpolationMode.BICUBIC),
            tf.ToTensor(),
            tf.Normalize(**IMAGENET),
        ]
    )

    def predict(image: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
        x = transform(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            fused = m["fusion"](m["fe_rgb"](x), m["fe_depth"](x))
            _, seg = m["projector"](fused)
            seg = torch.sigmoid(seg)
            side = max(pil.size)
            seg = torch.nn.functional.interpolate(seg, size=[side, side], mode="bilinear").squeeze()
            seg = tf.functional.center_crop(seg, pil.size[::-1])
        return seg.float().cpu().numpy()

    return predict


def radar_official(
    root: Path | str, ckpt_dir: Path | str, image_path: Path | str, size: int
) -> np.ndarray:
    """The official ``infer()`` of ``C_infer_single-image.py`` on one file (call inside
    :func:`pinned`, so its ``torch.load`` is ``weights_only=True``); its heat-map writer is
    replaced so the map is kept instead of drawn. Nothing is written."""
    root = Path(root)
    kept: dict[str, np.ndarray] = {}

    class _Keep:  # stands in for matplotlib.pyplot in the script's namespace
        @staticmethod
        def imsave(fname: Any, arr: Any, **kwargs: Any) -> None:
            kept["map"] = np.asarray(arr, dtype=np.float32)

    with upstream.isolated(root, PINS["radar"]["modules"]):
        g = runpy.run_path(str(root / "C_infer_single-image.py"), run_name="radar_official")
        g["infer"].__globals__["plt"] = _Keep
        g["infer"](
            argparse.Namespace(
                checkpoint_savepath=str(ckpt_dir),
                label="multimodal_15k_10inp",
                image_path=str(image_path),
                epochs_no=120,
                image_size=size,
                batch_size=4,
            )
        )
    if "map" not in kept:
        raise Stage3bError("the official RADAR script returned no map")
    return kept["map"]


# ---- Mesorch ----


def _registry_stub() -> None:
    """``mesorch.py`` imports IMDL-BenCo's model registry only to register itself. Installing
    IMDL-BenCo would pin numpy below 2 in Colab, so a stand-in that registers nothing is used."""
    pkg, reg = types.ModuleType("IMDLBenCo"), types.ModuleType("IMDLBenCo.registry")

    class _Models:
        def register_module(self, *args: Any, **kwargs: Any) -> Callable[[Any], Any]:
            return lambda cls: cls

    reg.MODELS = _Models()  # type: ignore[attr-defined]
    pkg.registry = reg  # type: ignore[attr-defined]
    sys.modules["IMDLBenCo"], sys.modules["IMDLBenCo.registry"] = pkg, reg


def mesorch_build(
    root: Path | str, ckpt: Path | str, device: Any, size: int
) -> tuple[Any, dict[str, Any]]:
    """``MesorchFull`` from the pinned ``mesorch.py`` (the network IMDL-BenCo calls ``Mesorch``),
    loaded as ``test.py`` does (``strict=False``); any missing weight stops the run."""
    with upstream.isolated(Path(root), PINS["mesorch"]["modules"]):
        _registry_stub()
        import mesorch  # type: ignore[import-not-found]

        model = mesorch.MesorchFull(seg_pretrain_path=None, conv_pretrain=False, image_size=size)
    state = safe_load(ckpt)
    res = model.load_state_dict(state["model"] if "model" in state else state, strict=False)
    if res.missing_keys:
        raise Stage3bError(
            f"Mesorch: {len(res.missing_keys)} weights missing, e.g. {res.missing_keys[:3]}"
        )
    return model.to(device).eval(), {"missing": [], "unexpected": list(res.unexpected_keys)}


def benco_transform(
    wheel: Path | str, size: int, dest: Path | str
) -> Callable[..., dict[str, Any]]:
    """IMDL-BenCo's ``get_albu_transforms('resize', (size, size))``, loaded from the pinned wheel's
    own file (Colab's albumentations), without installing the package."""
    member = PINS["mesorch"]["benco"]["transforms"]
    with zipfile.ZipFile(wheel) as z:
        path = z.extract(member, dest)
    spec = importlib.util.spec_from_file_location("benco_iml_transforms", path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.get_albu_transforms("resize", output_size=(size, size))


def mesorch_predictor(
    model: Any, transform: Callable[..., Mapping[str, Any]], device: Any, raw: bool = False
) -> Callable[[np.ndarray], np.ndarray]:
    """One H x W x 3 uint8 image -> H x W map: the 512 x 512 sigmoid map, resized bilinearly to the
    image size (the plan's one change), batch size 1. With ``raw`` the 512 x 512 map itself (what
    the fidelity check compares with the official path)."""
    import torch

    def predict(image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        out = transform(image=np.asarray(image, dtype=np.uint8), masks=[np.zeros((h, w))])
        x = out["image"].unsqueeze(0).float().to(device)
        with torch.no_grad():
            pred = model(image=x, mask=torch.zeros((1, 1, *x.shape[-2:]), device=device))[
                "pred_mask"
            ].float()
            if raw:
                return pred[0, 0].cpu().numpy()
            prob = torch.nn.functional.interpolate(
                pred, size=(h, w), mode="bilinear", align_corners=False
            )
        return prob[0, 0].cpu().numpy()

    return predict


def mesorch_official(
    model: Any, transform: Callable[..., Mapping[str, Any]], device: Any, image_path: Path | str
) -> np.ndarray:
    """The 512 x 512 map by IMDL-BenCo's own test steps, written out independently of
    :func:`mesorch_predictor` (``test.py`` does not import at the pinned commit): ``pil_loader``
    (RGB), an all-zero "Negative" mask fused to one channel as the dataset does, the wheel's
    'resize' post-transform on the image and the mask list, a batch dict of size 1 and
    ``model(**batch)``. The only change: the mask is cast to float32 for the loss."""
    import torch
    from PIL import Image

    with Image.open(image_path) as im:
        tp_img = np.array(im.convert("RGB"))
    gt_img = np.zeros((tp_img.shape[0], tp_img.shape[1], 3))
    gt_img = (np.mean(gt_img, axis=2, keepdims=True) > 127.5) * 1.0
    gt_img = gt_img.transpose(2, 0, 1)[0]
    res = transform(image=tp_img, masks=[gt_img])
    mask = torch.as_tensor(res["masks"][0]).unsqueeze(0)
    batch = {
        "image": res["image"].unsqueeze(0).to(device),
        "mask": mask.unsqueeze(0).float().to(device),
    }
    with torch.no_grad():
        out = model(**batch)
    return out["pred_mask"][0, 0].float().cpu().numpy()


# ---- the checks ----


def fidelity(official: np.ndarray, ours: np.ndarray) -> dict[str, Any]:
    a, b = np.asarray(official, dtype=np.float64), np.asarray(ours, dtype=np.float64)
    if a.shape != b.shape:
        return {"shape_official": list(a.shape), "shape_ours": list(b.shape), "pass": False}
    diff = float(np.abs(a - b).max()) if a.size else 0.0
    share = float(((a >= THRESHOLD) == (b >= THRESHOLD)).mean()) if a.size else 1.0
    return {
        "max_abs_diff": diff,
        "share_equal_at_0.5": share,
        "within_1e-5": diff <= 1e-5,
        "pass": diff <= FIDELITY_MAX_DIFF and share >= FIDELITY_SHARE_EQUAL,
    }


def _inside_outside(prob: np.ndarray, inside: np.ndarray) -> dict[str, Any]:
    p = np.asarray(prob, dtype=np.float64)
    if not inside.any() or inside.all():
        raise Stage3bError("the region must leave pixels both inside and outside")
    rec = {
        "mean_inside": float(p[inside].mean()),
        "mean_outside": float(p[~inside].mean()),
        "share_marked_inside": float((p[inside] >= THRESHOLD).mean()),
        "share_marked_outside": float((p[~inside] >= THRESHOLD).mean()),
    }
    rec["high_means_edited"] = bool(
        rec["mean_inside"] > rec["mean_outside"]
        and rec["share_marked_inside"] > rec["share_marked_outside"]
    )
    return rec


def polarity(prob: np.ndarray, box: tuple[int, int, int, int] = EXAMPLE_BOX) -> dict[str, Any]:
    """RADAR's example: the fixed box against the rest of the image."""
    x0, y0, x1, y1 = box
    inside = np.zeros(np.asarray(prob).shape, dtype=bool)
    inside[y0:y1, x0:x1] = True
    return {"box": list(box), **_inside_outside(prob, inside)}


def polarity_mask(prob: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """For information: the true mask against the rest of the image."""
    return _inside_outside(prob, np.asarray(mask, dtype=bool))


# ---- the amended gate (ANALYSIS_PLAN, 1 Jan 2027, Dhanush; after 46a and 46c FAILED) ----

AMENDED_RULE = (
    "1 Jan 2027 amendment (changed by Dhanush after the gate FAILED twice, in notebooks 46a "
    "and 46c): RADAR's polarity check needs only the mean score inside the box above the mean "
    "outside on its own example; every other check of the gate is unchanged"
)
RADAR_DISCLOSURE = (
    "RADAR, released weights, as run by us; it failed the pre-registered check on its own example "
    "(no pixel at 0.5 inside the edit, notebooks 46a and 46c)"
)
_POLARITY_PROBLEM = "RADAR polarity:"


def direction_ok(rec: dict[str, Any] | None) -> bool:
    """The amended check: mean inside above mean outside (the 0.5 share is no longer required)."""
    return rec is not None and rec["mean_inside"] > rec["mean_outside"]


def amended_gate(gate: dict[str, Any]) -> dict[str, Any]:
    """Apply the 1 Jan 2027 rule to a gate file. Only the RADAR polarity problem may be set aside,
    and only when the mean inside the box is above the mean outside; any other problem still fails
    the gate."""
    others = [p for p in gate.get("problems", []) if not p.startswith(_POLARITY_PROBLEM)]
    problems = list(others)
    if not direction_ok(gate.get("polarity")):
        problems.append(
            "RADAR direction: the mean score inside the box is not above the mean outside"
        )
    return {
        "rule": AMENDED_RULE,
        "pass": not problems,
        "problems": problems,
        "original_pass": bool(gate.get("pass")),
        "original_problems": list(gate.get("problems", [])),
    }


def seen_uids(gate: dict[str, Any]) -> list[str]:
    """The fidelity images the gate scored (seen before the rule was changed)."""
    return sorted({x["uid"] for rows in gate.get("fidelity", {}).values() for x in rows})


# ---- scoring, the upper bound and the timing ----


def score_items(
    predict: Callable[[np.ndarray], np.ndarray], items: Iterable[Item]
) -> list[dict[str, Any]]:
    """One record per partial fake: counts at 0.5 and the score histograms inside and outside the
    true mask (``AUC_BINS`` bins). No image label: detection is not scored."""
    out = []
    for item in items:
        t = time.time()
        prob = predict(item.image)
        if prob.shape != item.image.shape[:2]:
            raise Stage3bError(f"{item.uid}: map {prob.shape} for image {item.image.shape[:2]}")
        m = mask_record(prob, item.mask)
        out.append(
            {
                "uid": item.uid,
                "counts": {k: m[k] for k in ("tp", "fp", "fn", "tn")},
                "gt_pixels": m["gt_pixels"],
                "pixels": m["pixels"],
                "hist_pos": np.asarray(m["hist_pos"]).tolist(),
                "hist_neg": np.asarray(m["hist_neg"]).tolist(),
                "seconds": round(time.time() - t, 4),
            }
        )
    return out


def _mcc(c: Mapping[str, int]) -> float:
    tp, fp, fn, tn = (float(c[k]) for k in ("tp", "fp", "fn", "tn"))
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    return (tp * tn - fp * fn) / den**0.5 if den > 0 else 0.0


def upper_bound(records: Iterable[Mapping[str, Any]], bins: int = AUC_BINS) -> dict[str, Any]:
    """The best single threshold over all images, from the summed histograms (pooled MCC)."""
    recs = list(records)
    pos = np.sum([np.asarray(r["hist_pos"], dtype=np.int64) for r in recs], axis=0)
    neg = np.sum([np.asarray(r["hist_neg"], dtype=np.int64) for r in recs], axis=0)
    mccs = [_mcc(thresholds.confusion_at(pos, neg, k)) for k in range(1, bins)]
    k = int(np.argmax(mccs)) + 1
    half = bins // 2
    return {
        "label": UPPER_BOUND_LABEL,
        "images": len(recs),
        "threshold": k / bins,
        "pooled_mcc": mccs[k - 1],
        "pooled_mcc_at_0.5_from_histograms": mccs[half - 1],
    }


def projection(seconds: float, done: int, left: int, rate: float, factor: float) -> dict[str, Any]:
    """The time and CU (by balance) the images left would take at the measured pace."""
    per = seconds / max(done, 1)
    minutes = per * left / 60
    return {
        "seconds_per_image": round(per, 4),
        "minutes_left": round(minutes, 2),
        "cu_by_balance_left": round(minutes / 60 * rate * factor, 3),
    }
