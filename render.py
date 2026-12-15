"""Style-normalized renders for Jev shape comparison.

Empirical finding that drives this module: Jev matches shapes reliably when
both images share a rendering style, and poorly across styles (a pixelated
pink glyph vs a clean white logo scored ~0.2 for a true match). So every
candidate glyph and the reference logo are rendered the same way: a white
silhouette mask on black, same canvas, similar scale and softness. The
reference is additionally degraded to roughly the glyphs' effective
resolution, so Jev compares shape, not rendering fidelity.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

CANVAS = 320  # Jev images must be 280..1568 px per side


def _mask_from_crop(crop: Image.Image) -> Image.Image:
    """Silhouette mask of a glyph crop: foreground vs the crop's background."""
    a = np.asarray(crop.convert("RGB")).astype(float)
    border = np.concatenate([a[0, :, :], a[-1, :, :], a[:, 0, :], a[:, -1, :]])
    bg = np.median(border, axis=0)
    dist = np.sqrt(((a - bg) ** 2).sum(axis=-1))
    return Image.fromarray((dist > 60).astype(np.uint8) * 255, "L")


def _place(mask: Image.Image, size: int = CANVAS, target: int = 240,
           blur: float = 1.4, degrade: int | None = None) -> Image.Image:
    scale = min(target / mask.width, target / mask.height)
    m = mask.resize((max(1, int(mask.width * scale)), max(1, int(mask.height * scale))), Image.LANCZOS)
    if degrade:  # round-trip through a small size: caps effective detail
        m = m.resize((degrade, degrade), Image.LANCZOS).resize(m.size, Image.LANCZOS)
    if blur:
        m = m.filter(ImageFilter.GaussianBlur(blur))
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(Image.merge("RGB", (m, m, m)), ((size - m.width) // 2, (size - m.height) // 2))
    return canvas


def render_glyph(im: Image.Image, glyph: dict, pad: int = 3,
                 target: int = 240, blur: float = 1.4) -> Image.Image:
    """Render one segmented glyph as a white-on-black mask (Jev-ready)."""
    x0 = max(0, glyph["x0"] - pad); y0 = max(0, glyph["y0"] - pad)
    x1 = min(im.width, glyph["x1"] + pad); y1 = min(im.height, glyph["y1"] + pad)
    return _place(_mask_from_crop(im.crop((x0, y0, x1, y1))), target=target, blur=blur)


def _logo_mask(logo: Image.Image) -> Image.Image:
    """Silhouette mask of a reference logo (alpha if present, else vs background)."""
    if logo.mode in ("RGBA", "LA") or (logo.mode == "P" and "transparency" in logo.info):
        alpha = logo.convert("RGBA").split()[3]
        if alpha.getextrema()[0] < 250:  # real transparency present
            return alpha
    return _mask_from_crop(logo.convert("RGB"))


def render_reference(logo: Image.Image, target: int = 240, blur: float = 1.4,
                     degrade: int | None = 48) -> Image.Image:
    """Render the reference logo in the same style as the glyph renders."""
    mask = _logo_mask(logo)
    bbox = mask.getbbox()
    if bbox:
        mask = mask.crop(bbox)
    return _place(mask, target=target, blur=blur, degrade=degrade)


# --------------------------------------------------------------------------- #
# Native pixel style: degrade the reference into the puzzle's own rendering
# (native icon resolution, puzzle palette, nearest-neighbor upscale) and show
# glyphs the same way. In calibration this was the single most decisive
# style: the true glyph scored Noul 0.60 / Score 3.0 vs <=0.23 / <=1.6 for
# decoys, where clean-mask matching gave 0.34 / 2.0.
# --------------------------------------------------------------------------- #
def sample_palette(im: Image.Image) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """(foreground, background) median colors of the puzzle image."""
    a = np.asarray(im.convert("RGB")).astype(float)
    border = np.concatenate([a[0, :, :], a[-1, :, :], a[:, 0, :], a[:, -1, :]])
    bg = np.median(border, axis=0)
    dist = np.sqrt(((a - bg) ** 2).sum(axis=-1))
    fg = np.median(a[dist > 60], axis=0)
    return tuple(int(v) for v in fg), tuple(int(v) for v in bg)


def _nearest_canvas(img: Image.Image, size: int = CANVAS, fit: int = 280,
                    bg: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    scale = max(1, int(min(fit / img.width, fit / img.height)))
    big = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    canvas = Image.new("RGB", (size, size), bg)
    canvas.paste(big, ((size - big.width) // 2, (size - big.height) // 2))
    return canvas


def render_glyph_pixel(im: Image.Image, glyph: dict, pad: int = 2) -> Image.Image:
    """Glyph crop upscaled with nearest-neighbor: the puzzle's native look."""
    x0 = max(0, glyph["x0"] - pad); y0 = max(0, glyph["y0"] - pad)
    x1 = min(im.width, glyph["x1"] + pad); y1 = min(im.height, glyph["y1"] + pad)
    _, bg = sample_palette(im)
    return _nearest_canvas(im.crop((x0, y0, x1, y1)), bg=bg)


def render_reference_pixel(logo: Image.Image, im: Image.Image,
                           glyphs: list[dict], height_scale: float = 1.3) -> Image.Image:
    """Reference logo degraded to native icon resolution in the puzzle palette."""
    fg, bg = sample_palette(im)
    mask = _logo_mask(logo)
    bbox = mask.getbbox()
    if bbox:
        mask = mask.crop(bbox)
    median_h = float(np.median([g["h"] for g in glyphs]))
    ref_h = max(8, int(round(median_h * height_scale)))
    ref_w = max(8, int(round(ref_h * mask.width / mask.height)))
    small = mask.resize((ref_w, ref_h), Image.LANCZOS)
    alpha = np.asarray(small).astype(float) / 255.0
    px = np.zeros((ref_h, ref_w, 3), dtype=np.uint8)
    for c in range(3):
        px[..., c] = (bg[c] * (1 - alpha) + fg[c] * alpha).astype(np.uint8)
    return _nearest_canvas(Image.fromarray(px, "RGB"), bg=bg)
