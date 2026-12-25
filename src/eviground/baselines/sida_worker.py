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


CLS_TOKEN, SEG_TOKEN = "[CLS]", "[SEG]"
DONE_FILE, ENV_FILE = "done.jsonl", "env.json"
STOP_MSG = "stop file found: stopping before"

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
    tokenizer.add_tokens(CLS_TOKEN)
    tokenizer.add_tokens(SEG_TOKEN)
    cls_idx = tokenizer(CLS_TOKEN, add_special_tokens=False).input_ids[0]
    seg_idx = tokenizer(SEG_TOKEN, add_special_tokens=False).input_ids[0]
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
    done_path = out / DONE_FILE
    done = set()
    if done_path.is_file():
        for line in done_path.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                done.add(json.loads(line)["uid"])
    (out / ENV_FILE).write_text(json.dumps(env_record(env, args), indent=1))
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
            print(STOP_MSG, q["uid"], flush=True)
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


# the question SIDA-7B-description was trained on (utils/SID_Set_description.py at the pinned
# commit); a test keeps it equal to eviground.baselines.sida_partb.QUESTION (this file cannot import
# eviground)
DESCRIBE_QUESTION = (
    "Can you identify if this image is real, full synthetic, or tampered image? Please mask the "
    "tampered regions if it is tampered and answer why."
)
DESCRIBE_MAX_NEW_TOKENS = 512  # chat_description.py's value


def setup_describe(args):
    """SIDA-7B-description, set up as ``chat_description.py``'s ``main()`` sets it up (its
    tokenizer, ``from_pretrained``, the vision modules, the conversation and image transforms)."""
    sys.path.insert(0, args.sida_dir)
    import torch
    from chat_description import preprocess, remove_repeated_tags
    from model.llava import conversation as conversation_lib
    from model.llava.mm_utils import tokenizer_image_token
    from model.segment_anything.utils.transforms import ResizeLongestSide
    from model.SIDA_description import SIDAForCausalLM
    from transformers import AutoTokenizer, CLIPImageProcessor
    from utils.utils import (
        DEFAULT_IM_END_TOKEN,
        DEFAULT_IM_START_TOKEN,
        DEFAULT_IMAGE_TOKEN,
        IMAGE_TOKEN_INDEX,
    )

    if args.cpu_test:
        _patch_cpu(torch)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, cache_dir=None, model_max_length=1024, padding_side="right", use_fast=False
    )
    tokenizer.pad_token = tokenizer.unk_token
    tokenizer.add_tokens("[END]")
    seg_idx = tokenizer(SEG_TOKEN, add_special_tokens=False).input_ids[0]
    cls_idx = tokenizer(CLS_TOKEN, add_special_tokens=False).input_ids[0]
    dtype = {"bf16": torch.bfloat16, "fp16": torch.half, "fp32": torch.float32}[args.precision]
    model = SIDAForCausalLM.from_pretrained(
        args.model_dir, low_cpu_mem_usage=True, vision_tower=args.clip_dir,
        seg_token_idx=seg_idx, cls_token_idx=cls_idx, torch_dtype=dtype,
    )  # fmt: skip
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    device = "cpu" if args.cpu_test else "cuda"
    model = model.to(device)
    model.get_model().initialize_vision_modules(model.get_model().config)
    model.get_model().get_vision_tower().to(dtype=dtype, device=device)
    model = model.to(dtype=dtype, device=device).eval()
    clip_processor = CLIPImageProcessor.from_pretrained(model.config.vision_tower)
    conv = conversation_lib.conv_templates["llava_v1"].copy()
    conv.messages = []
    prompt = DEFAULT_IMAGE_TOKEN + "\n" + DESCRIBE_QUESTION
    prompt = prompt.replace(
        DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    )  # use_mm_start_end, as chat_description.py's default
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], "")
    return types.SimpleNamespace(
        torch=torch, model=model, tokenizer=tokenizer, dtype=dtype, device=device,
        cls_idx=cls_idx, seg_idx=seg_idx, clip=clip_processor, resize=ResizeLongestSide(1024),
        preprocess=preprocess, clean=remove_repeated_tags, prompt=conv.get_prompt(),
        image_token_index=IMAGE_TOKEN_INDEX, tokenize=tokenizer_image_token,
    )  # fmt: skip


def describe_one(env, path: str) -> dict:
    """One image through SIDA-7B-description's own ``evaluate()``, as ``chat_description.py``
    runs it. The class is read with a forward hook on ``cls_head[0]``, applying ``evaluate()``'s
    own [CLS]-position rule to the ids it returns; ``evaluate()`` is not changed."""
    import cv2
    import numpy as np

    torch, dev = env.torch, env.device
    image_np = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    original_size_list = [image_np.shape[:2]]
    image_clip = env.clip.preprocess(image_np, return_tensors="pt")["pixel_values"][0]
    image_clip = image_clip.unsqueeze(0).to(dev, dtype=env.dtype)
    image = env.resize.apply_image(image_np)
    resize_list = [image.shape[:2]]
    image = env.preprocess(torch.from_numpy(image).permute(2, 0, 1).contiguous())
    image = image.unsqueeze(0).to(dev, dtype=env.dtype)
    input_ids = env.tokenize(env.prompt, env.tokenizer, return_tensors="pt").unsqueeze(0).to(dev)
    captured: dict = {}
    hook = env.model.model.cls_head[0].register_forward_hook(
        lambda _m, _i, o: captured.__setitem__("cls", o)
    )
    try:
        output_ids, pred_masks = env.model.evaluate(
            image_clip, image, input_ids, resize_list, original_size_list,
            max_new_tokens=DESCRIBE_MAX_NEW_TOKENS, tokenizer=env.tokenizer,
        )  # fmt: skip
    finally:
        hook.remove()
    cls_mask = output_ids[:, 1:] == env.cls_idx  # evaluate()'s rule
    cls_mask = torch.cat([torch.zeros((cls_mask.shape[0], 255)).bool().to(dev), cls_mask], dim=1)
    cls_rows = captured["cls"][cls_mask] if "cls" in captured else captured.get("cls")
    logits = None if cls_rows is None or cls_rows.shape[0] == 0 else cls_rows[-1].float().cpu()
    ids = output_ids[0][output_ids[0] != env.image_token_index]
    raw = env.tokenizer.decode(ids, skip_special_tokens=False)  # chat_description.py's print
    # SIDA's answer: the tokens generated after the prompt (generate() returns prompt + answer),
    # cleaned as chat_description.py cleans its output; this is the text the extraction reads
    new = output_ids[0][input_ids.shape[1] :]
    answer = env.tokenizer.decode(new, skip_special_tokens=False)
    text = env.clean(answer.replace("\n", "").replace("  ", " ")).strip()
    masks = [m.detach().float().cpu().numpy()[0] > 0 for m in pred_masks if m.shape[0] > 0]
    mask = np.logical_or.reduce(masks) if masks else None
    if mask is not None and mask.shape != tuple(original_size_list[0]):
        raise RuntimeError(f"mask {mask.shape} for image {original_size_list[0]}")
    return {
        "text": text, "text_raw": raw,
        "cls_logits": None if logits is None else logits.numpy().astype("float32"),
        "sida_class": None if logits is None else int(logits.argmax()),
        "mask": mask, "n_masks": len(masks), "new_tokens": int(new.shape[0]),
    }  # fmt: skip


def _write_describe(out: Path, uid: str, res: dict, seconds: float) -> None:
    import numpy as np

    key = _key(uid)
    tmp = out / f"{key}.tmp.npz"
    mask = res["mask"]
    np.savez_compressed(
        tmp,
        cls_logits=np.asarray([] if res["cls_logits"] is None else res["cls_logits"], np.float32),
        mask_bits=np.packbits(mask) if mask is not None else np.zeros(0, np.uint8),
        mask_shape=np.asarray(mask.shape if mask is not None else (0, 0), np.int64),
    )
    os.replace(tmp, out / f"{key}.npz")
    line = {"uid": uid, "file": f"{key}.npz", "seconds": round(seconds, 3), "text": res["text"],
            "text_raw": res["text_raw"], "sida_class": res["sida_class"],
            "n_masks": res["n_masks"], "new_tokens": res["new_tokens"]}  # fmt: skip
    with open(out / DONE_FILE, "a") as fh:
        fh.write(json.dumps(line) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _queue_todo(args) -> tuple[Path, list, Path | None]:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    if (out / DONE_FILE).is_file():
        for line in (out / DONE_FILE).read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                done.add(json.loads(line)["uid"])
    with open(args.queue) as fh:
        queue = [json.loads(line) for line in fh if line.strip()]
    stop = Path(args.stop_file) if args.stop_file else None
    return out, [q for q in queue if q["uid"] not in done], stop


def run_describe(env, args) -> None:
    out, todo, stop = _queue_todo(args)
    (out / ENV_FILE).write_text(json.dumps(env_record(env, args), indent=1))
    for q in todo:
        if stop is not None and stop.exists():
            print(STOP_MSG, q["uid"], flush=True)
            return
        t = time.time()
        res = describe_one(env, _safe(q["path"]))
        _write_describe(out, q["uid"], res, time.time() - t)


def run_fake_describe(args) -> None:
    """Dry run only: the ``describe`` protocol with texts and masks drawn from each uid's hash."""
    import numpy as np

    out, todo, stop = _queue_todo(args)
    (out / ENV_FILE).write_text(json.dumps({"fake": True, "python": platform.python_version()}))
    words = ("The image is real.", "The image is full synthetic.", "The image is tampered.")
    for q in todo:
        if stop is not None and stop.exists():
            print(STOP_MSG, q["uid"], flush=True)
            return
        rng = np.random.default_rng(int(_key(q["uid"])[:8], 16))
        cls = int(rng.integers(0, 3))
        h, w = int(q["height"]), int(q["width"])
        mask = None
        if cls == 2:
            mask = np.zeros((h, w), bool)
            mask[h // 4 : h // 2, w // 4 : w // 2] = True
        text = f"{words[cls]} The lighting looks consistent."
        res = {"text": text, "text_raw": text, "cls_logits": np.eye(3, dtype=np.float32)[cls],
               "sida_class": cls, "mask": mask, "n_masks": int(mask is not None),
               "new_tokens": 12}  # fmt: skip
        _write_describe(out, q["uid"], res, 0.01)
        time.sleep(args.fake_delay)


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
    done_path = out / DONE_FILE
    done = set()
    if done_path.is_file():
        for line in done_path.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                done.add(json.loads(line)["uid"])
    (out / ENV_FILE).write_text(json.dumps({"fake": True, "python": platform.python_version()}))
    stop = Path(args.stop_file) if args.stop_file else None
    with open(args.queue) as fh:
        queue = [json.loads(line) for line in fh if line.strip()]
    for q in queue:
        if q["uid"] in done:
            continue
        if stop is not None and stop.exists():
            print(STOP_MSG, q["uid"], flush=True)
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
CHOICES = {
    "mode": ("fixed", "fidelity", "fake", "describe", "fake_describe"),
    "precision": ("bf16", "fp16", "fp32"),
}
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
    if args.mode == "fake_describe":
        run_fake_describe(args)
        return
    os.chdir(args.sida_dir)  # SIDA's modules import each other relative to the repository root
    if args.mode == "describe":
        run_describe(setup_describe(args), args)
        return
    env = setup(args)
    if args.mode == "fixed":
        run_fixed(env, args)
    else:
        run_fidelity(env, args)


if __name__ == "__main__":
    main()
