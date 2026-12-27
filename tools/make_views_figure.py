"""Fig. 2 of manuscript v3: the forensic views of one image, computed by the model's own code.

Runs ``eviground.models.views.ForensicViews`` (no trained weights, CPU) on one image and draws,
left to right: the input, the RGB view given to CLIP (resized to 224 x 224, shown before the
CLIP normalization), the grey-scale image, the three SRM noise-residual channels and the
block-DCT frequency view, with the 256 x 256 tiling of the input overlaid on the first panel.

The output prints dataset pixels, so it is written only to ``paper/v3/figs/`` (git-ignored) and
never committed; use a photo whose licence allows publication (docs/FIGURE_LICENCES.md) and put
its attribution in the caption. The manuscript draws a schematic instead while the file is absent.

Usage::

    python tools/make_views_figure.py --image <licence-cleared photo> \
        --out paper/v3/figs/views_example.pdf
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TILE = 256


def checked_path(path: Path, roots: Sequence[Path]) -> Path:
    """``path`` resolved (symlinks and ``..`` removed); refused unless it lies inside one of
    ``roots``, so a command-line argument cannot make the tool read or write elsewhere."""
    real = os.path.realpath(path)
    for root in roots:
        top = os.path.realpath(root)
        if real == top or real.startswith(top + os.sep):
            return Path(real)
    raise SystemExit(f"{path}: outside the allowed folders {[str(r) for r in roots]}")


def views(image: np.ndarray) -> dict[str, np.ndarray]:
    """``image``: H x W x 3 uint8 -> the views as H x W (or 224 x 224) float arrays."""
    import torch

    from eviground.models.views import ForensicViews

    x = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    fv = ForensicViews().eval()
    with torch.no_grad():
        out = fv(x)
        grey = fv.grey(x)
    rgb = (out["rgb"] * fv.std + fv.mean).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    return {
        "rgb224": rgb,
        "grey": grey[0, 0].numpy(),
        **{f"srm{k + 1}": out["noise"][0, k].numpy() for k in range(out["noise"].shape[1])},
        "dct": out["freq"][0, 0].numpy(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument(
        "--out", type=Path, default=ROOT / "paper" / "v3" / "figs" / "views_example.pdf"
    )
    a = ap.parse_args(argv)
    a.image = checked_path(a.image, (ROOT, Path.cwd()))
    a.out = checked_path(a.out, (ROOT / "paper" / "v3" / "figs",))
    from PIL import Image

    from eviground import plot_style as style

    style.apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    img = np.asarray(Image.open(a.image).convert("RGB"))
    v = views(img)
    panels = [
        ("Input (256 x 256 tiles)", img, None),
        ("RGB view to CLIP\n224 x 224", v["rgb224"], None),
        ("Grey scale\n(BT.601)", v["grey"], "gray"),
        ("SRM residual 1", v["srm1"], "RdBu_r"),
        ("SRM residual 2", v["srm2"], "RdBu_r"),
        ("SRM residual 3", v["srm3"], "RdBu_r"),
        ("Block-DCT view\nlog|DCT|, standardized", v["dct"], "magma"),
    ]
    fig, ax = plt.subplots(1, len(panels), figsize=style.figsize("double", 34))
    for i, (a_, (title, arr, cmap)) in enumerate(zip(ax, panels, strict=True)):
        kw = {"vmin": -1, "vmax": 1} if cmap == "RdBu_r" else {}
        im = a_.imshow(arr, cmap=cmap, interpolation="nearest", **kw)
        im.set_gid(f"{style.PIXEL_TAG}{a.image.name}")
        a_.set_title(title, fontsize=6.5)
        a_.set_xticks([])
        a_.set_yticks([])
        a_.grid(False)
        style.panel_label(a_, "abcdefg"[i], dx=-0.05)
    h, w = img.shape[:2]
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            x0, y0 = min(x, max(w - TILE, 0)), min(y, max(h - TILE, 0))
            ax[0].add_patch(Rectangle((x0, y0), TILE, TILE, fill=False, lw=0.5, ec="white"))
    fig.tight_layout(w_pad=0.4)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    print(style.save(fig, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
