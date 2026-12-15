# jev-logo-finder

Finds the TypeSafe AI logo hidden among ~1,460 decoy icons in a puzzle image,
using [Jev](https://docs.typesafe.ai) (TypeSafe's System One model) for every
semantic decision. Classical image processing only proposes *where* each icon
is; Jev decides *what* each icon is.

**Result:** the logo is glyph **964**, bounding box **x=847..865, y=431..455**
(center 856, 443) in the 1206×679 puzzle image. Full evidence in
[`out/result.json`](out/result.json); annotated image in `out/annotated.png`
(run `python fetch_assets.py` to restore the binary images).

## How it works

1. **Segment** (`glyphs.py`) — threshold, dilation, connected components, then
   split/merge heuristics produce one bounding box per icon (1,461 glyphs).
   No template matching, no shape classification in code.
2. **Style-normalize** (`render.py`) — the reference logo is degraded into the
   puzzle's own rendering: native icon resolution (~20×26 px), the puzzle's
   pink-on-black palette, nearest-neighbor upscale. Glyphs are shown the same
   way. This step mattered more than anything else (see findings below).
3. **Screen** — Jev fan-out: batches of 12 named candidate images plus the
   reference in one `state`, one **Noul** ("same shape as the reference?") and
   one **Score** ("how close?") per candidate, 122 requests in parallel.
   1,461 glyphs → top 40.
4. **Verify** — an ensemble per finalist: single-pair Noul+Score in native
   pixel style (two reference sizes), a silhouette-mask pair, and eight
   **atomic feature** Nouls (two cubes? center diamond? diagonal offset? …)
   asked of the reference and the candidate and matched in code.
5. **Final** — Jev **Choice** among the top 8, options defined by candidate
   pictures, the reference pictured in the instructions.
6. **Localize** — Jev **Box** on a zoomed crop around the winner, with a
   companion Noul (Box always returns a box, even when the target is absent),
   cross-checked against the segmentation box.

The winner separated cleanly at every stage: screen rank **0.65** vs 0.27 for
the runner-up; ensemble verify rank **0.61** vs 0.38; final Choice picked
glyph 964 (0.70 confidence); Box center landed **1.1 px** from the
segmentation center. Jev usage for the full run: 1,008,484 input tokens
across 285 requests, about **$0.042** at $42 per billion input tokens,
~4 minutes wall time.

## Findings from calibration (the interesting part)

- **Style matching beats model cleverness.** Comparing a pixelated pink glyph
  against a clean white reference logo, Jev scored a *true* match at Noul
  0.19. Rendering both sides in the same style raised true matches to
  0.78–0.99 while decoys stayed ≤0.26. Best of all was degrading the
  reference *into* the puzzle's native pixel style: true glyph Noul 0.60 /
  Score 3.0, decoys ≤0.23 / ≤1.6.
- **Whole-image Box can't find tiny targets.** On the full puzzle, Box
  returned a degenerate zero-width box (confidence 0.1). The docs' tiling
  pattern is the way; Box works well as a *verifier* on a zoomed crop
  (center within ~3 px of the segmentation box here).
- **Named state fields, not list indices.** With candidates as a list
  (`candidates[8]`) and the reference also in state, Jev's answers shifted by
  one image (the wrong glyph scored 0.95). Named fields (`cand_964`) aligned
  perfectly: reference-matching glyph 0.99, decoys ≤0.26.
- **Text-only description can't separate near-miss decoys.** Asking "is this
  the TypeSafe logo?" from a text description spread hexagon decoys from 0.50
  to 0.90. Comparing against a *pictured* reference is what discriminates.
- **Choice needs the reference pictured, in-style.** In clean-mask style the
  final Choice picked "none" (confidence 0.99); in native pixel style it
  picked the true glyph (0.72 probability).

## Video presentation

A 3-minute narrated slide presentation of the approach lives in
`video/jev-logo-finder-presentation.mp4` (run `python fetch_assets.py` to
restore it from its base64 form). It is a deadpan corporate keynote —
"LogoVision Industries" pitching the finder to stakeholders — with every
number taken from the real run. Build scripts and the narration text are in
`video/` (`build_slides.py`, `assemble.py`, `narration.md`).

## Run it

```bash
pip install -r requirements.txt
python fetch_assets.py          # restores images; builds the reference logo
export TYPESAFE_API_KEY=...     # your TypeSafe API key
python find_logo.py             # writes out/result.json + annotated images
```

Options: `--image`, `--reference`, `--out`, `--batch-size`, `--workers`,
`--keep-screen`, `--keep-pair`, `--model`, `--no-cache`. Jev answers are
cached in `.cache/` keyed by image content, so reruns are fast and free.

Outputs: `out/result.json` (winner, coordinates, every round's scores, Jev
usage/cost), `out/annotated.png`, `out/finalists.png`, `out/heatmap.png`
(screen score for every glyph).

## Notes

- The reference logo symbol is extracted from typesafe.ai's favicon by
  `fetch_assets.py`; the TypeSafe mark belongs to TypeSafe AI and is used
  here only to identify it in the puzzle.
- Images/Box are experimental in the Jev API (`TypeSafe-Danger-Zone-Images:
  true`, Jev 1.14). Image inputs must be 280–1568 px per side; every asset
  reference must appear in state/instructions/criteria.
- Tests (offline, no API calls): `python -m pytest tests/`
