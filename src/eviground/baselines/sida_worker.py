"""R3 worker: runs SIDA in the authors' Python 3.10 environment (torch 1.13.1, transformers 4.31.0,
peft 0.4.0; ANALYSIS_PLAN amendments of 25 Dec 2026). It is started as a subprocess by notebook 35
and never imports ``eviground`` (it runs under another Python). SIDA's code is imported from its
clone at the pinned commit and used unmodified; everything here is our own wrapper.

Three modes (``fake`` is for the dry run only):

- ``fixed``: Part A. Every image gets the same answer, "[CLS] The image is tampered [SEG]", so
  nothing in the input depends on its label. Each image is built by SIDA's own
  ``CustomDataset.__getitem__`` (class 2 for every image, no mask file) and batched by its own
  ``collate_fn``, exactly as its ``test()`` does; only the label tensor is set to the image's
  original size, so the mask comes back at full resolution for our scoring. Per image it writes
  the three class logits and the mask logits (``<key>.npz``) and appends a line to
  ``done.jsonl``. A stop file is checked before each image.
- ``fidelity``: runs SIDA's own ``test()`` from ``test.py`` on a directory in SID-Set's layout, with
  the model and the test loader built as ``test.py``'s ``main()`` builds them. This code uses the
  true answer as input text, as released; its returned metrics and printed lines are saved.

- ``fake`` (dry run and tests only): no SIDA, no torch; the same files and protocol as ``fixed``
  (or ``fidelity`` with ``fake_fidelity``), with outputs drawn from each uid's hash.

Settings come from ``worker.json`` in the directory the worker is started in, written by
``sida_run.Worker``; the worker takes no command-line arguments, and every path it reads or writes
must lie inside the ``root`` setting.

The model is set up as ``test.py``'s ``main()`` sets it up: tokenizer tokens, ``from_pretrained``,
the vision modules, a fresh LoRA wrapper (its B matrices start at zero, so it does not change the
outputs) and the embedding resize. CLIP is passed as a local directory at the pinned revision.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import platform
import sys
import time
import types
from functools import partial
from pathlib import Path
from typing import Any


def _key(uid: str) -> str:
    return hashlib.sha256(uid.encode()).hexdigest()[:40]


ROOT: list[str] = []  # set by main(): every path read or written must lie inside it


def _safe(path: str) -> str:
    """``path`` resolved, refused unless it lies inside ``--root`` (all of R3's files live under
    one local directory; nothing outside it is read or written)."""
    real = Path(path).resolve()
    if not real.is_relative_to(Path(ROOT[0])):  # resolved first: no "..", no symlink escapes
        raise ValueError(f"path outside --root: {path}")
    return str(real)


def _patch_cpu(torch) -> None:
    """Test only (``--cpu-test``): SIDA's model_forward calls ``.cuda()`` unconditionally."""
    torch.Tensor.cuda = lambda self, *a, **k: self  # type: ignore[method-assign]


def setup(args):
    """The model, tokenizer and SIDA modules, set up as ``test.py``'s ``main()`` does."""
    sys.path.insert(0, args.sida_dir)
    import torch
    import transformers
    from model.llava import conversation as conversation_lib
    from model.SIDA import SIDAForCausalLM
    from peft import LoraConfig, get_peft_model
    from utils.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN

    if args.cpu_test:
        _patch_cpu(torch)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model_dir, cache_dir=None, model_max_length=512, padding_side="right", use_fast=False
    )
    tokenizer.pad_token = tokenizer.unk_token
    tokenizer.add_tokens("[CLS]")
    tokenizer.add_tokens("[SEG]")
    cls_idx = tokenizer("[CLS]", add_special_tokens=False).input_ids[0]
    seg_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.half, "fp32": torch.float32}[args.precision]
    model_args = {
        "train_mask_decoder": True, "out_dim": 256, "cls_loss_weight": 1.0,
        "mask_loss_weight": 1.0, "ce_loss_weight": 1.0, "dice_loss_weight": 1.0,
        "bce_loss_weight": 1.0, "cls_token_idx": cls_idx, "seg_token_idx": seg_idx,
        "vision_pretrained": None, "vision_tower": args.clip_dir, "use_mm_start_end": True,
    }  # fmt: skip
    model = SIDAForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=dtype, low_cpu_mem_usage=True, **model_args
    )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.get_model().initialize_vision_modules(model.get_model().config)
    device = "cpu" if args.cpu_test else "cuda"
    model.get_model().get_vision_tower().to(dtype=dtype, device=device)
    conversation_lib.default_conversation = conversation_lib.conv_templates["llava_v1"]
    # test.py wraps the model in a fresh LoRA (r 8, alpha 16, dropout 0.05, q_proj/v_proj outside
    # the vision and SIDA modules); B starts at zero, so the outputs do not change
    skip = ("visual_model", "vision_tower", "mm_projector", "text_hidden_fcs", "cls_head",
            "sida_fc1", "attention_layer")  # fmt: skip
    targets = sorted(
        n for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and all(s not in n for s in skip)
        and any(t in n for t in ("q_proj", "v_proj"))
    )  # fmt: skip
    if targets:
        cfg = LoraConfig(r=8, lora_alpha=16, target_modules=targets, lora_dropout=0.05,
                         bias="none", task_type="CAUSAL_LM")  # fmt: skip
        model = get_peft_model(model, cfg)
    model.resize_token_embeddings(len(tokenizer))
    model = model.to(dtype=dtype, device=device).eval()
    return types.SimpleNamespace(torch=torch, model=model, tokenizer=tokenizer, dtype=dtype,
                                 cls_idx=cls_idx, seg_idx=seg_idx, device=device)  # fmt: skip


def env_record(env, args) -> dict:
    torch = env.torch
    import peft
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "precision": args.precision,
        "cls_token_idx": env.cls_idx,
        "seg_token_idx": env.seg_idx,
        "vocab": len(env.tokenizer),
    }


def _dataset(env, args, base_dir: str):
    """SIDA's ``CustomDataset`` object without its directory scan: the images are set per call."""
    from model.segment_anything.utils.transforms import ResizeLongestSide
    from transformers import CLIPImageProcessor
    from utils.SID_Set import CustomDataset

    ds = CustomDataset.__new__(CustomDataset)
    ds.base_image_dir = base_dir  # an empty directory: no mask file is ever found
    ds.image_size = args.image_size
    ds.tokenizer = env.tokenizer
    ds.precision = args.precision
    ds.split = "none"
    ds.transform = ResizeLongestSide(args.image_size)
    ds.clip_image_processor = CLIPImageProcessor.from_pretrained(args.clip_dir)
    ds.images, ds.cls_labels, ds.invalid_samples = [], [], []
    return ds


def _batch(env, ds, path: str, height: int, width: int):
    """One image through SIDA's own ``__getitem__`` (class 2) and ``collate_fn``; the label
    tensor (ignored by inference) is set to the original size so the mask comes back full size."""
    from utils.SID_Set import collate_fn

    torch = env.torch
    ds.images, ds.cls_labels = [path], [2]
    item = list(ds[0])
    item[5] = torch.ones(height, width) * ds.ignore_label
    batch = collate_fn([tuple(item)], tokenizer=env.tokenizer, conv_type="llava_v1",
                       use_mm_start_end=True, local_rank=0)  # fmt: skip
    return batch


def _to_device(env, batch):
    torch = env.torch
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(env.device)
        elif isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
            out[k] = [t.to(env.device) for t in v]
        else:
            out[k] = v
    out["images"] = out["images"].to(env.dtype)
    out["images_clip"] = out["images_clip"].to(env.dtype)
    out["inference"] = True
    return out


def run_fixed(env, args) -> None:
    import numpy as np

    torch = env.torch
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done_path = out / "done.jsonl"
    done = set()
    if done_path.is_file():
        for line in done_path.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                done.add(json.loads(line)["uid"])
    (out / "env.json").write_text(json.dumps(env_record(env, args), indent=1))
    empty = out / "_no_masks"
    empty.mkdir(exist_ok=True)
    ds = _dataset(env, args, str(empty))
    stop = Path(args.stop_file) if args.stop_file else None
    with open(args.queue) as fh:
        queue = [json.loads(line) for line in fh if line.strip()]
    for q in queue:
        if q["uid"] in done:
            continue
        if stop is not None and stop.exists():
            print("stop file found: stopping before", q["uid"], flush=True)
            return
        t = time.time()
        batch = _to_device(
            env, _batch(env, ds, _safe(q["path"]), int(q["height"]), int(q["width"]))
        )
        with torch.no_grad():
            res = env.model(**batch)
        logits = res["logits"].float().cpu().numpy().reshape(-1)
        mask = res["pred_masks"][0].float().cpu().numpy()[0]
        if mask.shape != (int(q["height"]), int(q["width"])):
            raise RuntimeError(f"{q['uid']}: mask {mask.shape} for {(q['height'], q['width'])}")
        key = _key(q["uid"])
        tmp = out / f"{key}.tmp.npz"
        np.savez_compressed(tmp, cls_logits=logits.astype(np.float32),
                            mask_logits=mask.astype(np.float16))  # fmt: skip
        os.replace(tmp, out / f"{key}.npz")
        with open(done_path, "a") as fh:
            fh.write(json.dumps({"uid": q["uid"], "file": f"{key}.npz",
                                 "seconds": round(time.time() - t, 3)}) + "\n")  # fmt: skip
            fh.flush()
            os.fsync(fh.fileno())


def run_fake(args) -> None:
    """Dry run only: the ``fixed`` protocol (or a fidelity JSON) without SIDA or torch."""
    import numpy as np

    if args.fake_fidelity:
        Path(args.out).write_text(json.dumps({
            "label": "FAKE (dry run)", "images": 0, "accuracy": 93.0, "giou": 0.5, "ciou": 0.44,
            # the key names and scales SIDA's test() returns (accuracy as a fraction)
            "per_class": {
                "Real": {"accuracy": 0.95, "precision": 0.9, "recall": 0.95, "f1": 0.92},
                "Full Synthetic": {"accuracy": 0.94, "precision": 0.9, "recall": 0.94, "f1": 0.92},
                "Tampered": {"accuracy": 0.91, "precision": 0.9, "recall": 0.91, "f1": 0.9},
            },
            "printed": [], "seconds": 0.0, "env": {"fake": True},
        }, indent=1))  # fmt: skip
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done_path = out / "done.jsonl"
    done = set()
    if done_path.is_file():
        for line in done_path.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                done.add(json.loads(line)["uid"])
    (out / "env.json").write_text(json.dumps({"fake": True, "python": platform.python_version()}))
    stop = Path(args.stop_file) if args.stop_file else None
    with open(args.queue) as fh:
        queue = [json.loads(line) for line in fh if line.strip()]
    for q in queue:
        if q["uid"] in done:
            continue
        if stop is not None and stop.exists():
            print("stop file found: stopping before", q["uid"], flush=True)
            return
        seed = int(_key(q["uid"])[:8], 16)
        rng = np.random.default_rng(seed)
        logits = rng.normal(size=3).astype(np.float32)
        mask = rng.normal(size=(int(q["height"]), int(q["width"]))).astype(np.float16)
        key = _key(q["uid"])
        np.savez_compressed(out / f"{key}.tmp.npz", cls_logits=logits, mask_logits=mask)
        os.replace(out / f"{key}.tmp.npz", out / f"{key}.npz")
        with open(done_path, "a") as fh:
            fh.write(json.dumps({"uid": q["uid"], "file": f"{key}.npz", "seconds": 0.01}) + "\n")
        time.sleep(args.fake_delay)


class _Writer:
    def add_scalar(self, *_args, **_kwargs) -> None:
        # SIDA's test() logs to tensorboard; R3 keeps its returned metrics instead, so nothing here
        return None


def _init_distributed(cpu: bool) -> None:
    """What ``test.py``'s ``main()`` does first: ``deepspeed.init_distributed()``. SIDA's ``test()``
    sums its metric meters with ``torch.distributed.all_reduce``; under the deepspeed launcher the
    process group exists. Here it is one process (rank 0, world size 1), so the sum is the value
    itself and the metrics are those of a one-GPU run of ``test.py``."""
    import socket

    import deepspeed

    if env_torch_dist().is_initialized():
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))  # fmt: skip
    deepspeed.init_distributed(dist_backend="gloo" if cpu else "nccl")


def env_torch_dist():
    import torch.distributed

    return torch.distributed


def run_fidelity(env, args) -> None:
    """SIDA's ``test()`` as released, with the test loader built as ``test.py``'s ``main()``."""
    torch = env.torch
    _init_distributed(args.cpu_test)
    from test import test  # SIDA's test.py (its main() runs only under __main__)
    from utils.batch_sampler import BatchSampler
    from utils.SID_Set import CustomDataset, collate_fn

    ds = CustomDataset(base_image_dir=args.dataset_dir, tokenizer=env.tokenizer,
                       vision_tower=args.clip_dir, split="test", precision=args.precision,
                       image_size=args.image_size)  # fmt: skip
    sampler = BatchSampler(dataset=ds, batch_size=1, world_size=max(1, torch.cuda.device_count()),
                           rank=0)  # fmt: skip
    loader = torch.utils.data.DataLoader(
        ds, batch_sampler=sampler, num_workers=args.workers, pin_memory=True,
        collate_fn=partial(collate_fn, tokenizer=env.tokenizer, conv_type="llava_v1",
                           use_mm_start_end=True, local_rank=0),
    )  # fmt: skip
    targs = types.SimpleNamespace(precision=args.precision, local_rank=0)
    buf = io.StringIO()
    t = time.time()
    with contextlib.redirect_stdout(buf):
        accuracy, giou, ciou, per_class = test(loader, env.model, 0, _Writer(), targs)
    printed = buf.getvalue()
    sys.stdout.write(printed)
    rec = {
        "label": "authors' benchmark code (test.py test()), which uses the true answer as input",
        "images": len(ds),
        "accuracy": float(accuracy),
        "giou": float(giou),
        "ciou": float(ciou),
        "per_class": {
            str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in per_class.items()
        },
        "printed": printed.splitlines()[-40:],
        "seconds": round(time.time() - t, 1),
        "env": env_record(env, args),
    }
    Path(args.out).write_text(json.dumps(rec, indent=1))


CONFIG = "worker.json"  # read from the directory the worker is started in (sida_run writes it)
OPTIONS: dict[str, tuple[type, Any]] = {  # name: (type, default); None default = required or unset
    "mode": (str, None), "sida_dir": (str, None), "model_dir": (str, None),
    "clip_dir": (str, None), "precision": (str, "bf16"), "image_size": (int, 1024),
    "queue": (str, None), "out": (str, None), "stop_file": (str, None),
    "dataset_dir": (str, None), "workers": (int, 2), "root": (str, None),
    "cpu_test": (bool, False), "fake_fidelity": (bool, False), "fake_delay": (float, 0.0),
}  # fmt: skip
REQUIRED = ("mode", "sida_dir", "model_dir", "clip_dir", "out", "root")
CHOICES = {"mode": ("fixed", "fidelity", "fake"), "precision": ("bf16", "fp16", "fp32")}
FLAGS = ("cpu_test", "fake_fidelity")


def load_config(path: str = CONFIG) -> types.SimpleNamespace:
    """The worker's settings, from a JSON file written by ``sida_run.Worker`` (no command-line
    arguments: every path comes from our own notebook). Unknown, missing or out-of-range settings
    are refused."""
    raw = json.loads(Path(path).read_text())
    unknown = sorted(set(raw) - set(OPTIONS))
    missing = [k for k in REQUIRED if raw.get(k) in (None, "")]
    if unknown or missing:
        raise ValueError(f"{path}: unknown settings {unknown}, missing {missing}")
    args = types.SimpleNamespace()
    for k, (kind, default) in OPTIONS.items():
        v = raw.get(k)
        setattr(args, k, default if v is None else kind(v))
    for k, allowed in CHOICES.items():
        if getattr(args, k) not in allowed:
            raise ValueError(f"{path}: {k} must be one of {allowed}")
    return args


def main(config: str = CONFIG) -> None:
    args = load_config(config)
    ROOT[:] = [str(Path(args.root).resolve())]
    for name in ("sida_dir", "model_dir", "clip_dir", "queue", "out", "stop_file", "dataset_dir"):
        if getattr(args, name):  # resolved, inside --root, before the chdir below
            setattr(args, name, _safe(getattr(args, name)))
    if args.mode == "fake":
        run_fake(args)
        return
    os.chdir(args.sida_dir)  # SIDA's modules import each other relative to the repository root
    env = setup(args)
    if args.mode == "fixed":
        run_fixed(env, args)
    else:
        run_fidelity(env, args)


if __name__ == "__main__":
    main()
