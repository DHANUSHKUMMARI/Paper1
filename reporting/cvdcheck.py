"""Colour-vision checks for the results figures (PR B, 25 Dec 2026; Dhanush, change 7).

For the series colours of a figure: simulate protanopia and deuteranopia (Machado, Oliveira and
Fernandes 2009, severity 1.0) and grayscale (relative luminance), and report every pair whose
OKLab distance falls below ``MIN_DE`` (x 100) under any of them, saying whether a second code
(marker or line style) still tells the pair apart. ``simulate_png`` writes the three simulated
views of a PNG for a visual check.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

MIN_DE = 8.0  # OKLab x 100: the dataviz target for adjacent series under colour-vision deficiency
MACHADO = {  # severity 1.0, linear RGB
    "protan": np.array([[0.152286, 1.052583, -0.204868],
                        [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968],
                        [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]]),
}  # fmt: skip
VIEWS = ("normal", "protan", "deutan", "gray")


def _lin(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _gamma(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def to_rgb(colour: Any) -> np.ndarray:
    import matplotlib.colors as mc

    return np.array(mc.to_rgb(colour), dtype=float)


def view(rgb: np.ndarray, kind: str) -> np.ndarray:
    """sRGB (0-1, ``(..., 3)``) as seen under ``kind``."""
    lin = _lin(np.asarray(rgb, dtype=float))
    if kind == "normal":
        return np.asarray(rgb, dtype=float)
    if kind == "gray":
        y = lin @ np.array([0.2126, 0.7152, 0.0722])
        return _gamma(np.repeat(y[..., None], 3, axis=-1))
    return _gamma(lin @ MACHADO[kind].T)


def oklab(rgb: np.ndarray) -> np.ndarray:
    lin = _lin(np.asarray(rgb, dtype=float))
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                   [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])  # fmt: skip
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])  # fmt: skip
    return np.cbrt(lin @ m1.T) @ m2.T


def delta_e(a: Any, b: Any, kind: str = "normal") -> float:
    """OKLab distance x 100 between two colours as seen under ``kind``."""
    la, lb = oklab(view(to_rgb(a), kind)), oklab(view(to_rgb(b), kind))
    return float(np.linalg.norm(la - lb) * 100)


def check(series: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``series``: name -> {"colour", "marker", "linestyle"}. Every pair below ``MIN_DE`` under
    any view, with its distance and whether a marker or line style still separates it."""
    out = []
    for (na, a), (nb, b) in combinations(series.items(), 2):
        for kind in VIEWS:
            de = delta_e(a["colour"], b["colour"], kind)
            if de < MIN_DE:
                second = (a.get("marker"), a.get("linestyle")) != (b.get("marker"),
                                                                    b.get("linestyle"))  # fmt: skip
                out.append({"pair": (na, nb), "view": kind, "delta_e": round(de, 1),
                            "told_apart_by_marker_or_line": second})  # fmt: skip
    return out


def group_report(groups: Mapping[str, Sequence[str]]) -> dict[str, list[dict[str, Any]]]:
    """``check`` on each group of models drawn together, with their plot_style colours / marks."""
    from eviground import plot_style as style

    rep = {}
    for g, models in groups.items():
        rep[g] = check({
            m: {"colour": style.MODEL_COLOURS[m], "marker": style.MODEL_MARKS[m][0],
                "linestyle": str(style.MODEL_MARKS[m][1])}
            for m in models
        })  # fmt: skip
    return rep


def simulate_png(png: Path, out_dir: Path) -> list[Path]:
    """The protan, deutan and grayscale views of a PNG (for looking at, not for the paper)."""
    from PIL import Image

    img = np.asarray(Image.open(png).convert("RGB"), dtype=float) / 255
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for kind in ("protan", "deutan", "gray"):
        sim = (view(img, kind) * 255).round().astype(np.uint8)
        p = out_dir / f"{Path(png).stem}.{kind}.png"
        Image.fromarray(sim).save(p)
        paths.append(p)
    return paths
