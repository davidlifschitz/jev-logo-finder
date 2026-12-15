"""Glyph proposals: segment individual icons from a dense icon-field image.

This step is deliberately semantics-free. Classical image processing only
proposes *where* each icon is (bounding boxes); every judgment about *what*
an icon is belongs to Jev. No template matching, no shape classification.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree


def foreground_mask(im: Image.Image, threshold: float = 60.0) -> np.ndarray:
    """Pixels far from the background color (median of the image border)."""
    a = np.asarray(im.convert("RGB")).astype(float)
    border = np.concatenate([
        a[0, :, :], a[-1, :, :], a[:, 0, :], a[:, -1, :],
    ])
    bg = np.median(border, axis=0)
    dist = np.sqrt(((a - bg) ** 2).sum(axis=-1))
    return dist > threshold


def _groups(mask: np.ndarray, min_area: int = 4) -> list[dict]:
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        ys, xs = sl
        area = int((lab[sl] == i).sum())
        if area < min_area:
            continue
        out.append({"x0": int(xs.start), "y0": int(ys.start),
                    "x1": int(xs.stop), "y1": int(ys.stop), "area": area})
    return out


def segment_glyphs(im: Image.Image, max_glyph_px: int = 40, merge_center_px: float = 14.0) -> list[dict]:
    """Return glyph bounding boxes in reading order, each with an `id`.

    Method: threshold -> 1px dilation (joins parts of one icon that nearly
    touch) -> connected components -> split oversized blobs -> merge parts
    whose centers are much closer than the icon grid pitch.
    """
    mask = foreground_mask(im)
    glyphs = _groups(ndimage.binary_dilation(mask, iterations=1))

    # Split any blob too big to be one icon (two icons bridged by dilation).
    fixed: list[dict] = []
    for g in glyphs:
        if g["x1"] - g["x0"] <= max_glyph_px and g["y1"] - g["y0"] <= max_glyph_px:
            fixed.append(g)
            continue
        sub = mask[g["y0"]:g["y1"], g["x0"]:g["x1"]]
        for p in _groups(ndimage.binary_dilation(sub, iterations=1)):
            fixed.append({"x0": p["x0"] + g["x0"], "y0": p["y0"] + g["y0"],
                          "x1": p["x1"] + g["x0"], "y1": p["y1"] + g["y0"], "area": p["area"]})
    glyphs = fixed

    # Merge multi-part icons: parts whose centers are far closer than the
    # typical icon-to-icon pitch, capped so a merge can never swallow a neighbor.
    changed = True
    while changed and len(glyphs) > 1:
        changed = False
        cents = np.array([[(g["x0"] + g["x1"]) / 2, (g["y0"] + g["y1"]) / 2] for g in glyphs])
        dist, idx = cKDTree(cents).query(cents, k=2)
        for i in range(len(glyphs)):
            if dist[i, 1] > merge_center_px:
                continue
            j = int(idx[i, 1])
            g, h = glyphs[i], glyphs[j]
            x0, y0 = min(g["x0"], h["x0"]), min(g["y0"], h["y0"])
            x1, y1 = max(g["x1"], h["x1"]), max(g["y1"], h["y1"])
            if x1 - x0 <= max_glyph_px - 2 and y1 - y0 <= max_glyph_px - 2:
                glyphs[i] = {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "area": g["area"] + h["area"]}
                del glyphs[j]
                changed = True
                break

    glyphs.sort(key=lambda g: (round(((g["y0"] + g["y1"]) / 2) / 12), g["x0"]))
    for i, g in enumerate(glyphs):
        g["id"] = i
        g["cx"] = (g["x0"] + g["x1"]) / 2
        g["cy"] = (g["y0"] + g["y1"]) / 2
        g["w"] = g["x1"] - g["x0"]
        g["h"] = g["y1"] - g["y0"]
    return glyphs
