#!/usr/bin/env python3
"""Restore binary assets for this repo.

The puzzle image and result images ship as base64 text (``*.b64``) so the
repository stays plain-text friendly; this script decodes them in place.
The TypeSafe reference logo is downloaded from the official site's favicon
and the symbol is extracted programmatically (no logo file is redistributed
beyond the derived reference the finder compares against).

Run once after cloning:  python fetch_assets.py
"""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent
FAVICON_URL = ("https://t0.gstatic.com/faviconV2?client=SOCIAL&type=FAVICON"
               "&fallback_opts=TYPE,SIZE,URL&url=https://typesafe.ai&size=256")


def decode_b64_files() -> None:
    # Plain *.b64 files, plus split parts (*.b64.1, *.b64.2, ...) for files
    # too large to ship in one piece.
    groups: dict[Path, list[Path]] = {}
    for p in ROOT.rglob("*.b64*"):
        if p.suffix == ".b64":
            groups.setdefault(p.with_suffix(""), []).append(p)
        elif p.suffix[1:].isdigit() and p.name.split(".")[-2] == "b64":
            groups.setdefault(p.with_suffix("").with_suffix(""), []).append(p)
    for target, parts in sorted(groups.items()):
        text = "".join(p.read_text() for p in sorted(parts))
        target.write_bytes(base64.b64decode(text))
        print(f"decoded {[p.name for p in sorted(parts)]} -> {target.relative_to(ROOT)}")


def build_reference() -> None:
    """Download typesafe.ai's favicon and extract the logo symbol as RGBA."""
    dest = ROOT / "assets" / "typesafe-logo.png"
    if dest.exists():
        print(f"reference already present: {dest.relative_to(ROOT)}")
        return
    resp = requests.get(FAVICON_URL, timeout=30)
    resp.raise_for_status()
    tmp = ROOT / "assets" / "_favicon.png"
    tmp.write_bytes(resp.content)
    im = Image.open(tmp).convert("RGB")
    a = np.asarray(im).astype(int)
    # Symbol strokes are near-black; the favicon disc is magenta-pink.
    mask = (a[..., 0] < 90) & (a[..., 1] < 90) & (a[..., 2] < 90)
    alpha = Image.fromarray((mask * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(0.6))
    out = np.zeros((*mask.shape, 4), dtype=np.uint8)
    out[..., 3] = np.asarray(alpha)
    img = Image.fromarray(out, "RGBA")
    img = img.crop(img.getbbox())
    pad = 12
    canvas = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad), (0, 0, 0, 0))
    canvas.paste(img, (pad, pad))
    canvas.save(dest)
    tmp.unlink()
    print(f"built reference logo -> {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    decode_b64_files()
    build_reference()
