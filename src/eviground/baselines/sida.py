"""R3: SIDA-7B on our images (post hoc; ANALYSIS_PLAN amendments of 25 Dec 2026).

What this module holds (the main environment; it never imports SIDA's code):

- the pins: SIDA's code commit, both Hugging Face revisions with every weight file's SHA-256, the
  CLIP revision, the licences, and the authors' software versions for the Python 3.10 environment;
- the fixed input text: every image gets the same answer, "[CLS] The image is tampered [SEG]", so
  nothing in SIDA's input depends on the image's label (amendment "SIDA's mask without ground
  truth");
- the seeded subsets: the fidelity draw from SID-Set's test split and the two budget fallbacks;
- the conversion of SIDA's outputs (three class logits, one mask-logit map) into the predictor
  records our scoring already reads, with SIDA's own mask rule (logit > 0);
- the authors' metrics as their ``test.py`` computes them, and the setup check against their
  published numbers;
- the projection and the fallback order of the compute rule.

SIDA's code runs in a separate Python 3.10 environment with the authors' pinned versions (torch
1.13.1 has no wheels for Colab's Python 3.12); ``sida_worker.py`` is the script that runs there.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eviground.data.testcache import sha256_file

# ---------------------------------------------------------------- pins (recorded 25 Dec 2026)
CODE = {
    "repo": "https://github.com/hzlsaber/SIDA",
    "commit": "6b1c3aa9097a79849ea7aae95601854763014a9d",
    "licence": (
        "no licence file at the pinned commit, no terms in the README; run for research "
        "evaluation only, not redistributed (as for NPR)"
    ),
}
WEIGHTS: dict[str, dict[str, Any]] = {
    "sida": {
        "repo": "saberzl/SIDA-7B",
        "revision": "5caf72a8a535473ab1c12e57115cdf86e198bd61",
        "licence": "Llama 2 Community License (model card: license: llama2)",
        "readme_sha256": "8be5e46877a51c119ef9ebd9da3e778d88c3d44c64319053a8aaf3c1f37260a9",
        "files": {
            "pytorch_model-00001-of-00002.bin": (
                9_976_675_518,
                "4a9d554052a9e6eb902cd7d1ab59ffe0c9d1a53277da944799ed0220e7fd399f",
            ),
            "pytorch_model-00002-of-00002.bin": (
                6_179_301_583,
                "52c406c369a713c744bf0631b5c079957690ded28a646c10fa5281c007a00cc1",
            ),
            "tokenizer.model": (
                499_723,
                "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
            ),
        },
    },
    "sida_description": {
        "repo": "saberzl/SIDA-7B-description",
        "revision": "282cffe609bea1917d9d63138a4989aac7314e2a",
        "licence": "Llama 2 Community License (model card: license: llama2)",
        "readme_sha256": "05e2b26c5008b381adc412297cd23e0a3160bf73298daa163605570200cbc3bc",
        "files": {
            "pytorch_model-00001-of-00002.bin": (
                9_976_683_710,
                "41d2add40fb3bea116caa2f1d3068cf66312ed90aedacb3885ce41e5906a95fd",
            ),
            "pytorch_model-00002-of-00002.bin": (
                6_179_309_775,
                "b4bc7452867421a905253934b312be613f2bc6f0e1495e0838771f1a453263b0",
            ),
            "tokenizer.model": (
                499_723,
                "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
            ),
        },
    },
}
CLIP = {"repo": "openai/clip-vit-large-patch14",
        "revision": "32bd64288804d66eefd0ccbe215aa642df71cc41"}  # fmt: skip
SIDSET_LICENCE = "CC BY 4.0"
SIDSET_TEST_ZIP = {
    "drive_id": "1_ivsEV5e14efuv93tJgXjWOondYnEC2G",
    "bytes": 36_517_886_323,
    # recorded by notebook 35a's run (25 Dec 2026), from the file's bytes
    "sha256": "6d76403131364cb742fc52fc70061ca83f6c8f3427390accb13fb277601c66e5",
}

# The authors' versions (their requirements.txt at the pinned commit), installed in a separate
# Python 3.10 environment. Only what inference and their test() import is installed; gradio,
# fastapi, openai, ray and the other demo/training-server packages are left out.
ENV_PYTHON = "3.10"
ENV_PACKAGES = (
    "torch==1.13.1",
    "torchvision==0.14.1",
    "transformers==4.31.0",
    "peft==0.4.0",
    "sentencepiece",
    "einops==0.4.1",
    "numpy==1.24.2",
    "opencv_python==4.8.0.74",
    "Pillow==9.4.0",
    "pycocotools==2.0.6",
    "scipy==1.11.2",
    "tqdm==4.64.1",
    "deepspeed==0.14.0",
    "tensorboard",
    "packaging",
    # not in their requirements.txt: transformers 4.31 needs accelerate for the
    # low_cpu_mem_usage=True load their own chat.py and test.py use (recorded as an addition)
    "accelerate==0.21.0",
)

# --------------------------------------------------------------------------- the fixed input
# The question SIDA's own test dataset sends (utils/SID_Set.py, CustomDataset.__getitem__); the
# paper's figure shows a shorter wording. The worker builds every input with that dataset code, so
# on tampered images the input is exactly the authors' test.py input (clarification, 25 Dec 2026).
PROMPT = (
    "Can you identify if this image is real, full synthetic, or tampered image? "
    "Please mask the tampered regions if it is tampered."
)
PAPER_PROMPT = (
    "Can you identify if this image is real, full synthetic, or tampered? "
    "Please mask the tampered object/part if it is tampered."
)
FIXED_ANSWER = "[CLS] The image is tampered [SEG]"
CLASSES = ("real", "full_synthetic", "tampered")  # SIDA's class-head order (0, 1, 2)
TO_OURS = {"real": "real", "full_synthetic": "generated", "tampered": "edited"}
LABEL = "SIDA-7B, released weights, not retrained; post hoc (R3, 25 Dec 2026)"
MASK_LABEL = (
    "SIDA's mask is read with a fixed 'tampered' answer for every image (no ground truth in the "
    "input); on tampered images this is the authors' benchmark input"
)
FIDELITY_LABEL = "authors' benchmark code, which uses the true answer as input text"

# ----------------------------------------------------------------- published (SIDA paper, v3)
PUBLISHED = {
    "table2_overall_accuracy": 93.5,  # the mean of the three per-class accuracies (Table 2)
    "table3_tampered": {"auc": 87.3, "f1": 73.9, "iou": 43.8},
}
SETUP_TOLERANCE = {"iou_points": 5.0, "class_mean_accuracy_points": 3.0}

# ------------------------------------------------------------------------------- subsets
SEED = 42
FIDELITY_DRAW = {"tampered": 1000, "real": 500, "full_synthetic": 500}
FIDELITY_SALT = "r3_fid_v1"
P3B_FALLBACK = {"real": 1000, "full_synthetic": 1000, "tampered": 1000}
P3B_SALT = "r3_p3b_v1"
P3_FALLBACK_PER_GROUP = 80  # of the 200 sources in each region x source group
P3_SALT = "r3_p3_v1"
FALLBACK_ORDER = ("p3b_subset", "p3_subset", "skip_part_b")


class SidaError(RuntimeError):
    """A pin, hash, subset or setup rule is not met: nothing is scored past it."""


# ----------------------------------------------------------------------------- weights
def check_weights(which: str, model_dir: Path | str) -> dict[str, Any]:
    """Raise unless every pinned weight file of ``which`` is in ``model_dir`` with its recorded
    size and SHA-256; return the record."""
    pin, model_dir = WEIGHTS[which], Path(model_dir)
    files: dict[str, Any] = {}
    for name, (size, digest) in pin["files"].items():
        path = model_dir / name
        if not path.is_file():
            raise SidaError(f"{which}: {name} not found in {model_dir}")
        got_size = path.stat().st_size
        if got_size != size:
            raise SidaError(f"{which}: {name} has {got_size} B, recorded {size}")
        got = sha256_file(path)
        if got != digest:
            raise SidaError(f"{which}: {name} SHA-256 {got}, recorded {digest}")
        files[name] = {"bytes": got_size, "sha256": got}
    return {"repo": pin["repo"], "revision": pin["revision"], "licence": pin["licence"],
            "files": files}  # fmt: skip


# ----------------------------------------------------------------------------- subsets
def rank_key(salt: str, uid: str, seed: int = SEED) -> str:
    """The seeded order of every draw: SHA-256 of ``salt|seed|uid`` (as ``p7examples``)."""
    return hashlib.sha256(f"{salt}|{seed}|{uid}".encode()).hexdigest()


def draw(uids: Iterable[str], n: int, salt: str, seed: int = SEED) -> list[str]:
    """The first ``n`` of ``uids`` in the seeded order; raises if there are fewer than ``n``."""
    pool = sorted(set(uids), key=lambda u: rank_key(salt, u, seed))
    if len(pool) < n:
        raise SidaError(f"{salt}: {len(pool)} candidates, {n} needed")
    return pool[:n]


def list_sha256(uids: Iterable[str]) -> str:
    """The SHA-256 of a subset's sorted uid list, written before any image of it is scored."""
    return hashlib.sha256("\n".join(sorted(uids)).encode()).hexdigest()


# SIDA's CustomDataset scans <split>/real/*.jpg, full_synthetic/*.png and tampered/*.png, and keeps
# a tampered image only when masks/<name>_mask.png exists (utils/SID_Set.py at the pinned commit)
LAYOUT = {"real": ".jpg", "full_synthetic": ".png", "tampered": ".png"}


def classify_members(names: Iterable[str]) -> dict[str, Any]:
    """``test.zip``'s members by SIDA's own layout rule: images per class, the mask of each kept
    tampered image, the tampered images without a mask (left out, as SIDA's dataset does) and
    everything else."""
    from pathlib import PurePosixPath

    by: dict[str, list[str]] = {c: [] for c in LAYOUT}
    masks: dict[str, str] = {}
    other: list[str] = []
    for n in names:
        p = PurePosixPath(n)
        if n.endswith("/"):
            continue
        parent = p.parent.name
        if parent == "masks" and p.name.endswith("_mask.png"):
            masks[str(p.parent.parent / p.name[: -len("_mask.png")])] = n
        elif parent in LAYOUT and p.suffix.lower() == LAYOUT[parent]:
            by[parent].append(n)
        else:
            other.append(n)
    kept, no_mask, mask_of = [], [], {}
    for n in by["tampered"]:
        p = PurePosixPath(n)
        key = str(p.parent.parent / p.stem)
        if key in masks:
            kept.append(n)
            mask_of[n] = masks[key]
        else:
            no_mask.append(n)
    by["tampered"] = kept
    return {"by_class": by, "mask_of": mask_of, "tampered_without_mask": no_mask,
            "other": other}  # fmt: skip


def fidelity_subset(by_class: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    """The fidelity draw from SID-Set's test split: 1,000 tampered, 500 real and 500 fully
    synthetic images, each class drawn in the seeded order."""
    missing = set(FIDELITY_DRAW) - set(by_class)
    if missing:
        raise SidaError(f"fidelity: no {sorted(missing)} images in the test split")
    return {c: draw(by_class[c], n, f"{FIDELITY_SALT}|{c}") for c, n in FIDELITY_DRAW.items()}


def p3b_subset(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    """Fallback a: 1,000 images of each P3b class. The P3b rows carry our labels (real /
    generated / edited, as stored in the test tars); they are read as SIDA's classes (real /
    full_synthetic / tampered) through ``TO_OURS``. SIDA's own names are accepted too. The draw's
    salt keeps SIDA's class names, as pre-registered."""
    from_ours = {v: k for k, v in TO_OURS.items()}
    by: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        lab = str(r["label"])
        by[from_ours.get(lab, lab)].append(str(r["uid"]))
    out: list[str] = []
    for c, n in P3B_FALLBACK.items():
        out += draw(by.get(c, []), n, f"{P3B_SALT}|{c}")
    return out


def p3_subset(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    """Fallback b: 80 of the 200 source images in each of the six region x source groups, each
    with all five BR-Gen methods (2,400 images). Raises if a chosen source lacks a method."""
    from eviground.data import brgen

    by_source: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    methods: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for r in rows:
        uid = str(r["uid"])
        m = brgen.parse_member(uid)
        sid = brgen.source_id(uid)
        if not m or m["kind"] != "forged" or sid is None:
            raise SidaError(f"P3: {uid} is not a BR-Gen forged image")
        key = (m["region"], m["source"], sid)
        by_source[key].append(uid)
        methods[key].add(m["method"])
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for region, source, sid in by_source:
        groups[(region, source)].append(sid)
    out: list[str] = []
    for (region, source), sids in sorted(groups.items()):
        salt = f"{P3_SALT}|{region}|{source}"
        for sid in draw(sids, P3_FALLBACK_PER_GROUP, salt):
            key = (region, source, sid)
            if methods[key] != set(brgen.METHODS):  # the canonical five, not any five names
                raise SidaError(
                    f"P3: source {key} has {sorted(methods[key])}, not the 5 methods "
                    f"{list(brgen.METHODS)}"
                )
            out += sorted(by_source[key])
    return out


# ------------------------------------------------------------------ outputs -> predictions
def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


def mask_prob(mask_logits: np.ndarray) -> np.ndarray:
    """A probability map whose ``>= 0.5`` marks exactly SIDA's ``logit > 0`` pixels (our
    ``mask_record`` thresholds at ``prob >= 0.5``; sigmoid(0) = 0.5 is moved just below)."""
    logit = np.asarray(mask_logits, dtype=np.float64)
    prob = (1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0)))).astype(np.float32)
    half, below = np.float32(0.5), np.nextafter(np.float32(0.5), np.float32(0.0))
    neg, pos = logit <= 0, logit > 0
    prob[neg] = np.minimum(prob[neg], below)  # in float32: a float64 value would round to 0.5
    prob[pos] = np.maximum(prob[pos], half)
    return prob


def prediction(cls_logits: Sequence[float], mask_logits: np.ndarray | None, *,
               gated: bool) -> dict[str, Any]:  # fmt: skip
    """SIDA's outputs as a whole-image predictor record (``wholeimage``): our three classes from
    its softmax, the argmax label, and the mask map. ``gated``: the secondary mask, emptied when
    SIDA's class is not tampered (as its ``evaluate()`` returns it)."""
    p = _softmax(np.asarray(cls_logits, dtype=np.float64))
    if p.shape != (3,):
        raise SidaError(f"SIDA gave {p.shape[0]} class logits, expected 3")
    cls = CLASSES[int(np.argmax(p))]
    probs = {TO_OURS[c]: float(v) for c, v in zip(CLASSES, p, strict=True)}
    pm = None if mask_logits is None else mask_prob(mask_logits)
    if pm is not None and gated and cls != "tampered":
        pm = np.zeros_like(pm)
    return {"probs": probs, "label": TO_OURS[cls], "sida_class": cls, "prob_map": pm}


# --------------------------------------------------------- the authors' metrics (test.py)
def _tally(rows: Iterable[Mapping[str, Any]]) -> tuple[np.ndarray, float, float, list[float]]:
    """The confusion matrix, the pooled tampered intersection and union, and the per-image gIoU
    terms (test.py adds 1 when the union is 0)."""
    conf = np.zeros((3, 3), dtype=np.int64)
    inter = union = 0.0
    giou: list[float] = []
    for r in rows:
        t, p = int(r["true"]), int(r["pred"])
        conf[t, p] += 1
        if t == 2:
            i, u = float(r["intersection"]), float(r["union"])
            inter += i
            union += u
            giou.append(i / (u + 1e-5) + (1.0 if u == 0 else 0.0))
    return conf, inter, union, giou


def _class_metrics(conf: np.ndarray, k: int) -> dict[str, float]:
    """One class's accuracy (= recall), precision, recall and F1, as test.py computes them."""
    tp = conf[k, k]
    fp = conf[:, k].sum() - tp
    fn = conf[k, :].sum() - tp
    n = conf[k, :].sum()
    prec = float(tp / (tp + fp)) if tp + fp else 0.0
    rec = float(tp / (tp + fn)) if tp + fn else 0.0
    return {
        "accuracy": float(tp / n) if n else 0.0,
        "precision": prec,
        "recall": rec,
        "f1": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
        "n": int(n),
    }


def authors_metrics(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The metrics of SIDA's ``test()`` (``test.py`` at the pinned commit), from per-image rows:
    ``true`` and ``pred`` (class indices 0-2) and, for tampered images, the foreground
    ``intersection`` and ``union`` (tp and tp + fp + fn).

    - accuracy = correct / total x 100 (their printed "Classification Accuracy");
    - per class: accuracy (= recall), precision, recall and F1 from the confusion matrix;
    - cIoU = pooled intersection / pooled union over tampered images; gIoU = the mean of
      intersection / (union + 1e-5) over tampered images, with 1 added when the union is 0;
    - their "F1" = 2 cIoU acc / (cIoU + acc) with acc = accuracy / 100 (not a pixel F1);
    - their "AUC" = mean precision x mean recall over the three classes (not a ROC AUC).

    Also the class-mean accuracy (the mean of the per-class accuracies x 100), the value Table 2
    calls overall accuracy, used by the setup check."""
    conf, inter, union, giou = _tally(rows)
    total = int(conf.sum())
    if not total:
        raise SidaError("authors_metrics: no rows")
    per_class = {c: _class_metrics(conf, k) for k, c in enumerate(CLASSES)}
    accuracy = float(np.trace(conf) / total * 100.0)
    ciou = inter / (union + 1e-10)
    acc = accuracy / 100.0
    f1 = 2 * (ciou * acc) / (ciou + acc + 1e-10) if ciou + acc > 0 else 0.0
    mean_p = float(np.mean([m["precision"] for m in per_class.values()]))
    mean_r = float(np.mean([m["recall"] for m in per_class.values()]))
    return {
        "images": total,
        "confusion": conf.tolist(),
        "accuracy": accuracy,
        "class_mean_accuracy": float(np.mean([m["accuracy"] for m in per_class.values()]) * 100),
        "per_class": per_class,
        "ciou": ciou,
        "giou": float(np.mean(giou)) if giou else 0.0,
        "f1_authors": f1,
        "auc_authors": mean_p * mean_r,
        "tampered_images": len(giou),
    }


def setup_check(m: Mapping[str, Any]) -> dict[str, Any]:
    """The setup check of the R3 amendment (not a gate on results): the authors'-code cIoU
    within 5 points of 43.8 and the class-mean accuracy within 3 points of 93.5. The differences
    are reported whichever way it goes; nothing is changed to close a gap."""
    d_iou = m["ciou"] * 100.0 - PUBLISHED["table3_tampered"]["iou"]
    d_acc = m["class_mean_accuracy"] - PUBLISHED["table2_overall_accuracy"]
    reasons = []
    if abs(d_iou) > SETUP_TOLERANCE["iou_points"]:
        reasons.append(f"cIoU differs from 43.8 by {d_iou:+.2f} points (limit 5)")
    if abs(d_acc) > SETUP_TOLERANCE["class_mean_accuracy_points"]:
        reasons.append(f"class-mean accuracy differs from 93.5 by {d_acc:+.2f} points (limit 3)")
    return {
        "pass": not reasons,
        "iou_difference_points": d_iou,
        "class_mean_accuracy_difference_points": d_acc,
        "reasons": reasons,
        "published": PUBLISHED,
        "tolerance": SETUP_TOLERANCE,
    }


# ------------------------------------------------------------------- projection, fallbacks
def projected_cu(seconds_per_image: float, images: int, rate: float) -> float:
    """CU for ``images`` more images at the measured speed and ``rate`` CU per hour."""
    return max(0.0, seconds_per_image) * max(0, images) / 3600.0 * rate


def plan(
    *,
    spent_cu: float,
    cap_cu: float,
    rate: float,
    seconds_per_image: float,
    todo: Mapping[str, int],
    todo_subset: Mapping[str, int],
    part_b_cu: float,
) -> dict[str, Any]:
    """The compute rule's fallbacks, applied in their fixed order until the projection fits.

    ``todo``: images still to score per block (``p3``, ``p2``, ``p3b``); ``todo_subset``: the
    same if that block's fallback subset is taken (``p3b``, ``p3``). The projection is what R3
    has spent, plus the remaining images at the measured speed, plus Part B. Returns the
    fallbacks applied, the projection, and ``stop`` when it still passes the cap after all
    three."""
    todo = dict(todo)
    b_cu = part_b_cu

    def total() -> float:
        return spent_cu + projected_cu(seconds_per_image, sum(todo.values()), rate) + b_cu

    applied: list[str] = []
    first = total()
    for step in FALLBACK_ORDER:
        if total() <= cap_cu:
            break
        if step == "p3b_subset":
            todo["p3b"] = min(todo.get("p3b", 0), todo_subset["p3b"])
        elif step == "p3_subset":
            todo["p3"] = min(todo.get("p3", 0), todo_subset["p3"])
        else:
            b_cu = 0.0
        applied.append(step)
    final = total()
    return {
        "projected_before_cu": round(first, 3),
        "projected_cu": round(final, 3),
        "cap_cu": cap_cu,
        "applied": applied,
        "todo": todo,
        "part_b": b_cu > 0 or part_b_cu == 0,
        "stop": final > cap_cu,
        "seconds_per_image": seconds_per_image,
    }
