"""Published numbers of the large explainable models (RESEARCH_SPEC section 10: FakeShield and SIDA
are compared through their published SID-Set numbers and model sizes only; never tested).

Every value below was read from the paper's PDF on 16 Dec 2026, with its table and page. Values are
percentages as printed. Nothing here is derived, rounded or converted.

- SIDA (arXiv:2412.04292v3): SID-Set test split (7:1:2 split of the authors), Table 2 (detection;
  overall = mean of the three classes) and Table 3 (tampered localization), p. 7. Built on LISA-7B /
  13B, fine-tuned with LoRA (section 5, p. 6). No parameter count is printed.
- FakeShield (arXiv:2410.02761v4, ICLR 2025): no SID-Set result is published; its LLM is
  LLaVA-v1.5-13B with LoRA and its locator SAM with LoRA (section 4.1, p. 7). No parameter count is
  printed.

Our SID-Set numbers (P3b) are on the SID-Set validation split, not SIDA's test split, so the rows
are not a same-images comparison.
"""

from __future__ import annotations

from typing import Any

TABLE = "published"
SIDA = "arXiv:2412.04292v3"
FAKESHIELD = "arXiv:2410.02761v4"
# EviDet on SID-Set's own test split, as printed (docs/LITERATURE_NOTES.md, 24 Dec 2026): Table 1
# (three-class accuracy) and App. F.3 (tampered localization). Shown only in the reviewer tables'
# "published, own split and protocol" block (PR B, 25 Dec 2026); never compared with our numbers.
EVIDET = "arXiv:2611.41218"
EVIDET_SIDSET = {"acc_percent": 99.4, "auc_percent": 99.1, "f1_percent": 75.0, "iou_percent": 64.2}
EVIDET_WHERE = "Table 1 and App. F.3"
# DiffSeg30k paper (arXiv:2511.19111v3, read 27 Dec 2026): binary segmentation mIoU (background
# excluded) when Glide and Kolors are held out, Table 4, p. 5; DeepLab v3+ (ResNet-50) and
# SegFormer-B2. Its annotation keeps an AI-generated base's label on every unedited pixel
# ("Annotations", p. 4), so its positive class is not our edited class. Quoted with its source in
# the localization table's "published" block; never compared (ANALYSIS_PLAN, R2, Labels).
DIFFSEG30K = "arXiv:2511.19111v3"
DIFFSEG30K_GLIDE_KOLORS = {"DeepLab v3+": 0.927, "SegFormer-B2": 0.951}
DIFFSEG30K_WHERE = "Table 4, p. 5"
VERSION = "published; SID-Set test split of the SIDA paper (not our images); never tested"

# (row, metric, value, source, where)
ROWS: tuple[tuple[str, str, Any, str, str], ...] = (
    *(
        (f"SIDA-{size} detection, {cls}", m, v, SIDA, "Table 2, p. 7")
        for size, vals in (
            (
                "7B",
                {
                    "real": (89.1, 91.0),
                    "fully synthetic": (98.7, 98.6),
                    "tampered": (92.7, 91.0),
                    "overall": (93.5, 93.5),
                },
            ),
            (
                "13B",
                {
                    "real": (89.6, 91.1),
                    "fully synthetic": (98.5, 98.7),
                    "tampered": (92.9, 91.2),
                    "overall": (93.6, 93.5),
                },
            ),
        )  # fmt: skip
        for cls, (acc, f1) in vals.items()
        for m, v in (("acc_percent", acc), ("f1_percent", f1))
    ),
    *(
        ("SIDA-7B localization, tampered", m, v, SIDA, "Table 3, p. 7")
        for m, v in (("auc_percent", 87.3), ("f1_percent", 73.9), ("iou_percent", 43.8))
    ),
    ("SIDA model size", "base_model", "LISA-7B-v1 / LISA-13B-v1, LoRA", SIDA, "section 5, p. 6"),
    ("SIDA model size", "parameter_count", "not printed", SIDA, "-"),
    (
        "FakeShield model size",
        "base_model",
        "LLaVA-v1.5-13B (LoRA) + SAM (LoRA)",
        FAKESHIELD,
        "section 4.1, p. 7",
    ),  # fmt: skip
    ("FakeShield model size", "parameter_count", "not printed", FAKESHIELD, "-"),
    ("FakeShield SID-Set", "result", "not published", FAKESHIELD, "Tables 1-5"),
)


def rows(_srcs: Any = None) -> list[dict[str, Any]]:
    """The published values as table rows; the source names the paper, table and page."""
    return [
        {
            "table": TABLE,
            "row": row,
            "metric": metric,
            "value": value,
            "split": "SIDA test split" if src == SIDA and "percent" in metric else "-",
            "version": VERSION,
            "hardware": "-",
            "source": f"{src}, {where}",
            "key": metric,
            "sha256": "",
        }
        for row, metric, value, src, where in ROWS
    ]
