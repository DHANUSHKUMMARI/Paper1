"""Reader-facing captions for the generated tables the manuscript prints in its main text
(review of 27 Dec 2026, item C1: no internal project language in the paper).

The LaTeX output of these tables uses the caption and notes below; the Markdown and HTML outputs
keep the full audit captions (run names, notebooks, files), which stay in the repository and the
supplement. No number appears here: every value in a table still comes from notebook 20's CSVs.
Only words change.
"""

from __future__ import annotations

# The dagger note of a main-text table (the audit text names the ANALYSIS_PLAN amendments).
DAGGER = "†: added after the main results by a dated amendment to the analysis plan; descriptive."

# Block titles and row labels as printed in the paper (exact replacements; others unchanged).
TERMS = {
    "Gated by each model's own verdict (R3, SIDA's main reading)": (
        "Gated by each model's own verdict (SIDA-7B's main reading)"
    ),
    # faithfulness table: notebook numbers out of the group and column headers
    "Validation (nb 14)": "Validation",
    "Randomization (nb 15, record)": "Randomization (repair run)",
    "Token deletion (nb 15, 300 P6 images, T4)": "Token deletion (300 images)",
    "SSIM, first run (nb 14)": "SSIM, first run",
    "Mask decoder (primary map)": "Mask decoder",
    "Cited regions, all images": "Cited, all images",
    "Cited regions, edited images": "Cited, edited images",
}

# table id -> (title and caption, notes); the automatic Bold / n.s. / † notes are added after.
PAPER: dict[str, tuple[str, list[str]]] = {
    "t1_detection": (
        "Detection on P1 (eight GenImage generators). Mean accuracy over the eight generators "
        "with 95% bootstrap CIs (10,000 resamples, seed 42; images resampled within generator × "
        "label). Holm p: McNemar's exact test against a linear probe on frozen CLIP ViT-L/14 "
        "features (no LoRA) trained on the same data as each model (pre-registered). NPR and "
        "AIDE use their released GenImage SD v1.4 weights; the detection-protocol model is "
        "trained on the same generator.",
        [],
    ),
    "t2_localization": (
        "Localization of edited pixels. Pooled edited-pixel IoU with 95% bootstrap CIs (10,000 "
        "resamples, seed 42; P2 resamples images, P3 resamples BR-Gen source images). The "
        "paired differences are drawn in the forest plot. P3 unseen editors leaves out SDXL, "
        "one of our training editors. TruFor scores only the P3 images within its pixel limit.",
        [
            "SIDA-7B: released weights, not retrained. Upper bound: its mask read with the "
            "answer fixed to 'tampered'. Gated (its main reading): a mask counts only when its "
            "own verdict is tampered. Our gated row has no CI.",
            "Published: the DiffSeg30k paper's binary mIoU with Glide and Kolors held out, on "
            "its own split. Its label keeps every pixel of an AI-generated base positive, ours "
            "marks edited pixels only, so these rows are not comparable with ours.",
        ],
    ),
    "t3_sid_set": (
        "SID-Set validation split (P3b, 6,000 images). Three-class accuracy, macro F1 and "
        "tampered-pixel IoU (1,874 tampered images with unflagged masks). Ours and TruFor are "
        "paired on the same images (descriptive); SIDA-7B, trained on SID-Set, is not paired "
        "with ours and never bolded against it. Our row is a rerun after a defect in the first "
        "run's mask handling (a 1024 × 1018 mask against its 1024 × 1024 image), with the "
        "pre-registered mask rule applied. TruFor has no fully generated class, so every fully "
        "generated image counts as an error in its accuracy and macro F1.",
        [
            "Tampered-pixel IoU of ours and SIDA-7B has no CI: their per-image files store area "
            "shares, not pixel counts.",
            "Published: SID-Set's own test split and protocol, as printed (SIDA: Table 2); "
            "never compared.",
        ],
    ),
    "t4_robustness": (
        "Robustness (P5), one perturbation at a time (detection: 4,000 GenImage images; unified "
        "model: 500 DiffSeg30k images, 100 of them development images of the held-out-editor "
        "split; edited-image recall on the other 400 differs by at most 0.0105). Detection "
        "accuracy with its 95% bootstrap CI; NPR, AIDE and edited IoU are point values. "
        "Descriptive; not bolded. n/c: AIDE failed at half size (its 32 × 32 patch unfold on a "
        "28 × 37 input).",
        [],
    ),
    "t6d_faithfulness": (
        "Evidence-map faithfulness and counterfactual consistency (P6). The pre-registered gate "
        "fails: neither map passes all three checks, and the mask decoder stays the cited map. "
        "EPG ratio: energy share inside the true region over the region's area share (bar 1.5, "
        "one-sided Wilcoxon p < 0.01). Randomization: SSIM between the trained map and the map "
        "after top-down re-initialization (bar SSIM < 0.5), with Spearman correlation beside it; "
        "the pre-registered repair run is the record, the first run is shown for reference. "
        "Deletion: area under the prediction as tokens are deleted in the map's order, against a "
        "random order (lower is better; run on a T4 GPU, not the planned L4). CC: share of cited "
        "regions whose token replacement lowers the predicted class's probability by at least "
        "0.2 and by more than for random token sets of the same size.",
        [],
    ),
    "t6_explanations": (
        "Hallucination against the ground-truth masks (HR-GT). HR-GT: share of checkable claims "
        "that the ground truth contradicts (lower is better), flagged masks excluded; 95% "
        "bootstrap CIs (image unit, 10,000 resamples, seed 42). Every variant built on our "
        "detector inherits its verdict; the image-seeing baseline gives its own. Holm p for no "
        "verifier, fixed template and image shown are pre-registered; the rest is descriptive.",
        [],
    ),
    "t7_efficiency": (
        "Model size and compute. Parameters and FLOPs counted with PyTorch's FlopCounterMode "
        "(2 FLOPs per multiply-add). Ours: per harmonized P1 image as 256 × 256 tiles, NVIDIA L4, "
        "bfloat16, batch 32. NPR and AIDE: one forward pass on each model's own input; TruFor: "
        "GFLOPs at its stated 512 × 512 input, memory and speed on 200 P2 images. The baselines "
        "run in float32 at batch 1, so the memory and speed columns are not like-for-like and are "
        "never bolded. The language model's time per report is not included.",
        [],
    ),
}
