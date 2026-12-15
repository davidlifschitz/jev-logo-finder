#!/usr/bin/env python3
"""Find the TypeSafe AI logo hidden in a field of ~1,500 decoy icons, using Jev.

Pipeline (code controls the search; Jev makes every semantic decision):

  1. Segment  - classical CV proposes one bounding box per icon. No semantics.
  2. Normalize- the reference logo is degraded into the puzzle's own rendering
                (native icon resolution, puzzle palette, nearest-neighbor
                upscale) and glyphs are shown the same way. Jev shape-matching
                is reliable same-style and poor cross-style; this step is what
                makes the rest work.
  3. Screen   - Jev fan-out: batches of named candidate images + the reference
                in one state, one Noul ("same shape as reference?") and one
                Score ("how close?") per candidate. ~1,500 glyphs -> top 40.
  4. Verify   - ensemble: single-pair Jev tests in two styles (native pixel +
                silhouette mask) plus atomic shape-feature questions asked of
                reference and finalists and matched in code. Top 40 -> top 8.
  5. Final    - Jev Choice among the finalists, options defined by their
                pictures, reference logo pictured in the instructions.
  6. Localize - Jev Box on a zoomed crop around the winner, checked against
                the segmentation box.

Usage:
  TYPESAFE_API_KEY=... python find_logo.py [--image assets/puzzle.jpg]
      [--reference assets/typesafe-logo.png] [--out out]

Outputs in --out: result.json, annotated.png, finalists.png, heatmap.png
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from glyphs import segment_glyphs
from jev_client import JevClient, image_asset
from render import render_glyph, render_glyph_pixel, render_reference, render_reference_pixel

# Atomic shape features: asked of the reference and of each finalist, then
# matched in code (Jev's "atomic questions, composed in code" pattern).
FEATURES = {
    "taller_than_wide": "Is the icon taller than it is wide?",
    "two_cubes": "Does the icon contain two cube-like shapes (isometric 3D boxes drawn with straight lines)?",
    "center_diamond": "Is there a small diamond or rhombus shape near the center of the icon?",
    "rotational_symmetry": "Does the icon look the same when rotated 180 degrees (upside down)?",
    "hexagon_outline": "Is the outer outline of the icon roughly a hexagon (six-sided)?",
    "diagonal_offset": "Are the icon's main shapes offset diagonally from each other (one upper-left, one lower-right)?",
    "pointed_top": "Does the icon come to a point or corner at the very top?",
    "line_art": "Is the icon drawn only with outline lines (no filled areas)?",
}

SAME_TRUE = "Same outline and same internal structure as the reference logo."
SAME_FALSE = "Different outline or different internal structure from the reference logo."
SCORE_LEVELS = [
    "Completely different shape",
    "Same general family but clearly different",
    "Similar outline but different internal structure",
    "Same outline and mostly the same internal structure, minor differences",
    "Identical shape: same outline and same internal structure",
]


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG")
    return buf.getvalue()


def _hash(*chunks: bytes) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


class Cache:
    def __init__(self, path: Path, enabled: bool = True):
        self.path = path
        self.enabled = enabled
        self.data: dict = {}
        if enabled and path.exists():
            self.data = json.loads(path.read_text())

    def get(self, key: str):
        return self.data.get(key) if self.enabled else None

    def put(self, key: str, value) -> None:
        if self.enabled:
            self.data[key] = value

    def save(self) -> None:
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data))


def composite(noul: float, score: float) -> float:
    """Rank score in [0,1]: Noul is the primary signal, Score breaks ties."""
    return 0.7 * noul + 0.3 * (score / 4.0)


# --------------------------------------------------------------------------- #
# Round 1: batched fan-out screen
# --------------------------------------------------------------------------- #
def screen_batch(client: JevClient, ref_img: Image.Image, batch: list[tuple[int, Image.Image]]) -> dict[int, dict]:
    rref, rasset = image_asset(ref_img)
    assets = {rref: rasset}
    state: dict = {"reference": rref}
    for gid, img in batch:
        ref, asset = image_asset(img)
        assets[ref] = asset
        state[f"cand_{gid}"] = ref  # named fields: list-index refs misaligned in testing
    questions = {}
    for gid, _ in batch:
        questions[f"same_{gid}"] = client.noul(
            f"Does the icon in `cand_{gid}` show the same logo shape as the reference logo in `reference`? "
            "Compare only the geometric shape: the outline and the internal lines/shapes.",
            SAME_TRUE, SAME_FALSE)
        questions[f"score_{gid}"] = client.score(
            f"How closely does the shape in `cand_{gid}` match the shape in `reference`?", SCORE_LEVELS)
    resp = client.system_one(state=state, assets=assets, questions=questions)
    out = {}
    for gid, _ in batch:
        a = resp["answers"]
        noul = float(a[f"same_{gid}"]["noul"])
        score = float(a[f"score_{gid}"]["score"])
        out[gid] = {"noul": noul, "score": score, "rank": composite(noul, score)}
    return out


def run_screen(ref_img, renders: dict[int, Image.Image], cache: Cache, ref_hash: str,
               batch_size: int, workers: int, model: str) -> tuple[dict[int, dict], dict]:
    results: dict[int, dict] = {}
    todo: list[tuple[int, Image.Image]] = []
    for gid, img in renders.items():
        key = _hash(b"screen-v1", ref_hash.encode(), _png_bytes(img))
        hit = cache.get(key)
        if hit is not None:
            results[gid] = hit
        else:
            todo.append((gid, img))
    print(f"screen: {len(results)} cached, {len(todo)} to ask Jev")
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0}

    def work(batch):
        client = JevClient(model=model)
        out = screen_batch(client, ref_img, batch)
        return out, client

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, b) for b in batches]
        for n, fut in enumerate(as_completed(futures), 1):
            out, client = fut.result()
            usage["input_tokens"] += client.usage_input_tokens
            usage["output_tokens"] += client.usage_output_tokens
            usage["requests"] += client.requests
            for gid, res in out.items():
                results[gid] = res
                cache.put(_hash(b"screen-v1", ref_hash.encode(), _png_bytes(renders[gid])), res)
            print(f"  screen batch {n}/{len(batches)} done")
    cache.save()
    return results, usage


# --------------------------------------------------------------------------- #
# Round 2: single-pair verification, two render variants
# --------------------------------------------------------------------------- #
def pair_test(client: JevClient, cand_img: Image.Image, ref_img: Image.Image) -> dict:
    cref, casset = image_asset(cand_img)
    rref, rasset = image_asset(ref_img)
    resp = client.system_one(
        state={"candidate": cref, "reference": rref},
        assets={cref: casset, rref: rasset},
        questions={
            "same": client.noul(
                "Does `candidate` show the same logo shape as `reference`? Compare only the geometric "
                "shape: the outline and the internal lines/shapes.", SAME_TRUE, SAME_FALSE),
            "match": client.score(
                "How closely does the shape in `candidate` match the shape in `reference`?", SCORE_LEVELS),
        })
    a = resp["answers"]
    noul = float(a["same"]["noul"]); score = float(a["match"]["score"])
    return {"noul": noul, "score": score, "rank": composite(noul, score),
            "p_identical": float(a["match"]["probabilities"].get("4", 0.0))}


def atomic_features(client: JevClient, img: Image.Image) -> dict:
    ref, asset = image_asset(img)
    qs = {k: client.noul(f"Look at the icon in `icon`. {q}",
                         "Yes, this is true of the icon.", "No, this is not true of the icon.")
          for k, q in FEATURES.items()}
    resp = client.system_one(state={"icon": ref}, assets={ref: asset}, questions=qs)
    return {k: float(resp["answers"][k]["noul"]) for k in FEATURES}


def run_verify(im, glyphs_by_id, ref_pixel, ref_pixel_alt, ref_mask, finalist_ids, cache, ref_hash, model):
    """Ensemble verification: pixel-style pairs + mask-style pair + atomic features."""
    usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0}
    ref_client = JevClient(model=model)
    ref_feats = atomic_features(ref_client, ref_pixel)
    usage["input_tokens"] += ref_client.usage_input_tokens
    usage["output_tokens"] += ref_client.usage_output_tokens
    usage["requests"] += ref_client.requests

    def cached_pair(vname, cand, ref):
        key = _hash(f"pair-{vname}".encode(), ref_hash.encode(), _png_bytes(cand))
        hit = cache.get(key)
        if hit is None:
            client = JevClient(model=model)
            hit = pair_test(client, cand, ref)
            usage["input_tokens"] += client.usage_input_tokens
            usage["output_tokens"] += client.usage_output_tokens
            usage["requests"] += client.requests
            cache.put(key, hit)
        return hit

    results = {}
    for gid in finalist_ids:
        g = glyphs_by_id[gid]
        pix = [cached_pair("pix1", render_glyph_pixel(im, g), ref_pixel),
               cached_pair("pix2", render_glyph_pixel(im, g), ref_pixel_alt)]
        msk = cached_pair("mask1", render_glyph(im, g), ref_mask)
        client = JevClient(model=model)
        feats = atomic_features(client, render_glyph_pixel(im, g))
        usage["input_tokens"] += client.usage_input_tokens
        usage["output_tokens"] += client.usage_output_tokens
        usage["requests"] += client.requests
        agreement = 1 - sum(abs(feats[k] - ref_feats[k]) for k in FEATURES) / len(FEATURES)
        pix_rank = sum(p["rank"] for p in pix) / len(pix)
        rank = 0.55 * pix_rank + 0.20 * msk["rank"] + 0.25 * agreement
        results[gid] = {
            "rank": rank,
            "noul": sum(p["noul"] for p in pix) / len(pix),
            "score": sum(p["score"] for p in pix) / len(pix),
            "pixel_rank": pix_rank, "mask_rank": msk["rank"],
            "atomic_agreement": agreement,
            "pixel_pairs": pix, "mask_pair": msk,
            "features": feats, "reference_features": ref_feats,
        }
        r = results[gid]
        print(f"  verify glyph {gid}: rank={rank:.3f} (pixel noul={r['noul']:.2f} score={r['score']:.2f}, "
              f"mask={msk['rank']:.2f}, atomic={agreement:.2f})")
    cache.save()
    return results, usage


# --------------------------------------------------------------------------- #
# Round 3: final Choice among finalists
# --------------------------------------------------------------------------- #
def run_final_choice(im, glyphs_by_id, ref_img, finalist_ids, model):
    client = JevClient(model=model)
    rref, rasset = image_asset(ref_img)
    assets = {rref: rasset}
    criteria = {}
    for gid in finalist_ids:
        ref, asset = image_asset(render_glyph_pixel(im, glyphs_by_id[gid]))
        assets[ref] = asset
        criteria[f"g{gid}"] = ref
    criteria["none"] = "None of the candidates matches the reference logo."
    resp = client.system_one(
        state={"note": "Each Choice option is defined by a picture of one candidate icon."},
        assets=assets,
        questions={"pick": client.choice(
            f"Which candidate icon matches this reference logo: {rref} ? "
            "Match the exact geometric shape: the outline and the internal lines/shapes.", criteria)})
    a = resp["answers"]["pick"]
    usage = {"input_tokens": client.usage_input_tokens, "output_tokens": client.usage_output_tokens,
             "requests": client.requests}
    return a, usage


# --------------------------------------------------------------------------- #
# Round 4: Box localization on a zoomed crop
# --------------------------------------------------------------------------- #
def run_box_verify(im, glyph, ref_img, model, half: int = 110):
    client = JevClient(model=model)
    cx, cy = int(glyph["cx"]), int(glyph["cy"])
    x0, y0 = max(0, cx - half), max(0, cy - half)
    x1, y1 = min(im.width, cx + half), min(im.height, cy + half)
    crop = im.crop((x0, y0, x1, y1))
    # Native-style zoom (original pixels, nearest-neighbor): the reference
    # passed in is the pixel-style render, so Jev compares same-style.
    zoom = crop.resize((640, 640), Image.NEAREST)
    pref, passet = image_asset(zoom)
    rref, rasset = image_asset(ref_img)
    resp = client.system_one(
        state={"photo": pref, "reference": rref},
        assets={pref: passet, rref: rasset},
        questions={
            "present": client.noul(
                "Is there an icon in `photo` that matches the reference logo in `reference`?",
                "An icon matching the reference logo is visible in the photo.",
                "No icon in the photo matches the reference logo."),
            "logo": client.box(
                "the icon in `photo` that matches the reference logo in `reference`"),
        })
    a = resp["answers"]
    b = a["logo"]["box"]
    # zoom was resized to 640x640 from the (x1-x0)x(y1-y0) crop: fractions map linearly
    box_px = {
        "x0": x0 + b["left"] * (x1 - x0), "y0": y0 + b["top"] * (y1 - y0),
        "x1": x0 + b["right"] * (x1 - x0), "y1": y0 + b["bottom"] * (y1 - y0),
    }
    center = ((box_px["x0"] + box_px["x1"]) / 2, (box_px["y0"] + box_px["y1"]) / 2)
    dist = ((center[0] - glyph["cx"]) ** 2 + (center[1] - glyph["cy"]) ** 2) ** 0.5
    usage = {"input_tokens": client.usage_input_tokens, "output_tokens": client.usage_output_tokens,
             "requests": client.requests}
    return {"present_noul": float(a["present"]["noul"]), "box": b,
            "confidence": a["logo"].get("confidence"), "box_px": box_px,
            "center_distance_px": dist, "zoom_region": [x0, y0, x1, y1]}, usage


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #
def _font(size=22):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except Exception:
        return ImageFont.load_default()


def write_annotated(im, glyph, box_px, out: Path):
    canvas = im.copy()
    d = ImageDraw.Draw(canvas)
    d.rectangle([glyph["x0"] - 3, glyph["y0"] - 3, glyph["x1"] + 3, glyph["y1"] + 3], outline=(0, 255, 120), width=3)
    d.rectangle([box_px["x0"], box_px["y0"], box_px["x1"], box_px["y1"]], outline=(255, 220, 0), width=2)
    cx, cy = glyph["cx"], glyph["cy"]
    d.line([cx - 14, cy, cx + 14, cy], fill=(0, 255, 120), width=2)
    d.line([cx, cy - 14, cx, cy + 14], fill=(0, 255, 120), width=2)
    # zoom inset, top-right
    half = 55
    zx0, zy0 = max(0, int(cx) - half), max(0, int(cy) - half)
    inset = im.crop((zx0, zy0, zx0 + 2 * half, zy0 + 2 * half)).resize((330, 330), Image.NEAREST)
    ix, iy = canvas.width - 340, 10
    canvas.paste(inset, (ix, iy))
    d.rectangle([ix, iy, ix + 330, iy + 330], outline=(0, 255, 120), width=3)
    d.text((ix + 6, iy + 304), f"glyph {glyph['id']}", fill=(0, 255, 120), font=_font(20))
    canvas.save(out)


def write_finalists(im, glyphs_by_id, ref_img, ranked, out: Path):
    cell = 256
    cols = 4
    rows = (len(ranked) + 1 + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell), (0, 0, 0))
    d = ImageDraw.Draw(sheet)
    sheet.paste(ref_img.resize((cell - 16, cell - 16)), (8, 8))
    d.text((8, 4), "REFERENCE", fill=(255, 255, 0), font=_font(20))
    for k, (gid, res) in enumerate(ranked, 1):
        r, c = divmod(k, cols)
        g = glyphs_by_id[gid]
        crop = im.crop((max(0, g["x0"] - 4), max(0, g["y0"] - 4), g["x1"] + 4, g["y1"] + 4))
        scale = min(200 / crop.width, 200 / crop.height)
        crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.NEAREST)
        x = c * cell + (cell - crop.width) // 2; y = r * cell + (cell - crop.height) // 2 + 10
        sheet.paste(crop, (x, y))
        d.text((c * cell + 6, r * cell + 4), f"#{k} glyph {gid}", fill=(255, 255, 0), font=_font(20))
        d.text((c * cell + 6, r * cell + cell - 28), f"noul {res['noul']:.2f} score {res['score']:.1f}",
               fill=(0, 255, 120), font=_font(18))
    sheet.save(out)


def write_heatmap(im, glyphs, screen, out: Path):
    base = ImageEnhance.Brightness(im).enhance(0.35)
    d = ImageDraw.Draw(base)
    for g in glyphs:
        rank = screen.get(g["id"], {}).get("rank", 0.0)
        # red (low) -> yellow -> green (high)
        r = int(255 * (1 - rank)); gg = int(255 * rank)
        d.ellipse([g["cx"] - 4, g["cy"] - 4, g["cx"] + 4, g["cy"] + 4], fill=(r, gg, 40))
    base.save(out)


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="assets/puzzle.jpg")
    ap.add_argument("--reference", default="assets/typesafe-logo.png")
    ap.add_argument("--out", default="out")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--keep-screen", type=int, default=40)
    ap.add_argument("--keep-pair", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default="jev-1.14.0")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    cache = Cache(Path(".cache/jev_cache.json"), enabled=not args.no_cache)

    im = Image.open(args.image).convert("RGB")
    logo = Image.open(args.reference)
    print(f"puzzle {args.image}: {im.size[0]}x{im.size[1]}")

    glyphs = segment_glyphs(im)
    glyphs_by_id = {g["id"]: g for g in glyphs}
    print(f"segmented {len(glyphs)} glyphs")

    ref_pixel = render_reference_pixel(logo, im, glyphs, height_scale=1.3)
    ref_pixel_alt = render_reference_pixel(logo, im, glyphs, height_scale=1.1)
    ref_mask = render_reference(logo)
    ref_hash = _hash(_png_bytes(ref_pixel), _png_bytes(ref_pixel_alt), _png_bytes(ref_mask))
    ref_pixel.save(out_dir / "reference_render.png")

    renders = {g["id"]: render_glyph_pixel(im, g) for g in glyphs}
    screen, usage1 = run_screen(ref_pixel, renders, cache, ref_hash, args.batch_size, args.workers, args.model)
    ranked_screen = sorted(screen.items(), key=lambda kv: -kv[1]["rank"])
    print("screen top 10:", [(gid, round(r["rank"], 3)) for gid, r in ranked_screen[:10]])

    finalist_ids = [gid for gid, _ in ranked_screen[:args.keep_screen]]
    verify, usage2 = run_verify(im, glyphs_by_id, ref_pixel, ref_pixel_alt, ref_mask, finalist_ids, cache, ref_hash, args.model)
    ranked_verify = sorted(verify.items(), key=lambda kv: -kv[1]["rank"])
    print("verify top 8:", [(gid, round(r["rank"], 3)) for gid, r in ranked_verify[:8]])

    top_ids = [gid for gid, _ in ranked_verify[:args.keep_pair]]
    choice_ans, usage3 = run_final_choice(im, glyphs_by_id, ref_pixel, top_ids, args.model)
    print(f"final Choice: {choice_ans.get('choice')} (confidence {choice_ans.get('confidence')})")

    # Winner: pair-verify rank is primary; Choice is a cross-check. If they
    # disagree, trust the pair tests (most reliable in calibration) and flag it.
    winner_id = ranked_verify[0][0]
    choice_pick = choice_ans.get("choice", "")
    choice_agrees = choice_pick == f"g{winner_id}"
    glyph = glyphs_by_id[winner_id]
    print(f"winner: glyph {winner_id} at x={glyph['x0']}..{glyph['x1']} y={glyph['y0']}..{glyph['y1']} "
          f"center=({glyph['cx']:.1f},{glyph['cy']:.1f}) choice_agrees={choice_agrees}")

    box_res, usage4 = run_box_verify(im, glyph, ref_pixel, args.model)
    print(f"box verify: present={box_res['present_noul']:.3f} confidence={box_res['confidence']} "
          f"center_distance={box_res['center_distance_px']:.1f}px")

    usage = {k: usage1[k] + usage2[k] + usage3[k] + usage4[k] for k in usage1}
    cost = usage["input_tokens"] / 1e9 * 42.0
    result = {
        "winner_glyph_id": winner_id,
        "bbox_px": {"x0": glyph["x0"], "y0": glyph["y0"], "x1": glyph["x1"], "y1": glyph["y1"]},
        "center_px": {"x": glyph["cx"], "y": glyph["cy"]},
        "center_normalized": {"x": glyph["cx"] / im.width, "y": glyph["cy"] / im.height},
        "image_size": [im.width, im.height],
        "glyph_count": len(glyphs),
        "verify": verify[winner_id],
        "screen": screen[winner_id],
        "final_choice": choice_ans,
        "choice_agrees_with_pair_tests": choice_agrees,
        "box_verify": box_res,
        "top_screen": [{"glyph": gid, **r} for gid, r in ranked_screen[:15]],
        "top_verify": [{"glyph": gid, **{k: v for k, v in r.items() if k != "variants"}} for gid, r in ranked_verify[:args.keep_pair]],
        "jev_usage": {**usage, "estimated_cost_usd": round(cost, 4)},
        "model": args.model,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=1))
    write_annotated(im, glyph, box_res["box_px"], out_dir / "annotated.png")
    write_finalists(im, glyphs_by_id, ref_pixel, ranked_verify[:args.keep_pair], out_dir / "finalists.png")
    write_heatmap(im, glyphs, screen, out_dir / "heatmap.png")
    print(f"done. Jev usage: {usage}  est. cost ${cost:.4f}")
    print(f"outputs in {out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
