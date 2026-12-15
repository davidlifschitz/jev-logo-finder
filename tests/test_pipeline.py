"""Offline unit tests (no Jev calls): segmentation, rendering, box math."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from glyphs import segment_glyphs
from render import render_glyph, render_reference


def synthetic_field() -> Image.Image:
    """Black field with a grid of pink rings plus one pink square 'logo'."""
    im = Image.new("RGB", (480, 360), (0, 0, 0))
    d = ImageDraw.Draw(im)
    for r in range(6):
        for c in range(8):
            x, y = 30 + c * 56, 30 + r * 56
            if (r, c) == (2, 5):
                d.rectangle([x - 10, y - 10, x + 10, y + 10], outline=(255, 0, 128), width=3)
            else:
                d.ellipse([x - 10, y - 10, x + 10, y + 10], outline=(255, 0, 128), width=3)
    return im


def test_segmentation_finds_every_icon():
    glyphs = segment_glyphs(synthetic_field())
    assert len(glyphs) == 48
    square = [g for g in glyphs if abs(g["cx"] - (30 + 5 * 56)) < 3 and abs(g["cy"] - (30 + 2 * 56)) < 3]
    assert len(square) == 1


def test_renders_meet_jev_size_limits():
    im = synthetic_field()
    glyphs = segment_glyphs(im)
    for img in (render_glyph(im, glyphs[0]), render_reference(im)):
        assert 280 <= img.width <= 1568 and 280 <= img.height <= 1568


def test_reference_render_crops_to_logo():
    logo = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    d = ImageDraw.Draw(logo)
    d.rectangle([80, 80, 120, 120], fill=(0, 0, 0, 255))
    ref = render_reference(logo)
    arr = np.asarray(ref)
    # white silhouette present, roughly centered
    ys, xs = np.where(arr[..., 0] > 200)
    assert len(xs) > 1000
    assert abs(xs.mean() - 160) < 20 and abs(ys.mean() - 160) < 20
