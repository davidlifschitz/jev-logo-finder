#!/usr/bin/env python3
"""Render faux-corporate keynote slides (early-2000s PowerPoint aesthetic)
for the Jev logo finder video, in the spirit of a deadpan sales-pitch deck."""
import json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw, ImageFont, ImageEnhance

W, H = 1280, 720
ROOT = Path(__file__).resolve().parent
FRAMES = ROOT / "frames"; FRAMES.mkdir(parents=True, exist_ok=True)
PUZZLE = Image.open(ROOT.parent / "assets/puzzle.jpg").convert("RGB")
RESULT = json.loads((ROOT.parent / "out/result.json").read_text())
WIN = RESULT["bbox_px"]

FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FM = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
def f(path, size): return ImageFont.truetype(path, size)

NAVY = (16, 42, 92); BLUE = (38, 92, 168); SKY = (120, 180, 235)
INK = (24, 24, 28); GRAY = (90, 95, 105); PINK = (255, 46, 136); GREEN = (0, 170, 80)

def slide_base(num, title, subtitle=None):
    im = Image.new("RGB", (W, H), (252, 252, 250))
    d = ImageDraw.Draw(im)
    # gradient header bar
    for x in range(W):
        t = x / W
        c = tuple(int(NAVY[i] + (BLUE[i] - NAVY[i]) * t) for i in range(3))
        d.line([(x, 0), (x, 108)], fill=c)
    d.line([(0, 108), (W, 108)], fill=SKY, width=4)
    d.text((48, 26), title, fill=(255, 255, 255), font=f(FB, 40))
    if subtitle:
        d.text((50, 74), subtitle, fill=(190, 215, 245), font=f(FR, 21))
    # footer
    d.line([(0, H - 44), (W, H - 44)], fill=(200, 205, 212), width=2)
    d.text((48, H - 34), "LogoVision Industries  •  CONFIDENTIAL  •  Do Not Distribute", fill=GRAY, font=f(FR, 16))
    d.text((W - 150, H - 34), f"Slide {num}", fill=GRAY, font=f(FR, 16))
    return im, d

def bullets(d, items, x=70, y=170, gap=62, size=27, upto=None):
    items = items if upto is None else items[:upto]
    for i, it in enumerate(items):
        yy = y + i * gap
        d.ellipse([x, yy + 10, x + 14, yy + 24], fill=BLUE)
        d.text((x + 34, yy), it, fill=INK, font=f(FR, size))

def starburst(d, cx, cy, r, text):
    pts = []
    for i in range(24):
        ang = math.pi * i / 12
        rr = r if i % 2 == 0 else r * 0.72
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    d.polygon(pts, fill=(255, 196, 0), outline=(200, 140, 0))
    tw = d.textlength(text, font=f(FB, 26))
    d.text((cx - tw / 2, cy - 16), text, fill=(120, 70, 0), font=f(FB, 26))

def save(im, name):
    im.save(FRAMES / name); print(name)

def fit(img, box):
    bw, bh = box
    s = min(bw / img.width, bh / img.height)
    return img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)

# ---- S1 title -------------------------------------------------------------
im = Image.new("RGB", (W, H), NAVY)
bg = fit(PUZZLE, (W, H)); bg = ImageEnhance.Brightness(bg).enhance(0.35)
im.paste(bg, ((W - bg.width) // 2, (H - bg.height) // 2))
d = ImageDraw.Draw(im)
d.rectangle([0, 190, W, 470], fill=(10, 26, 60))
d.text((70, 225), "LogoVision Industries presents", fill=SKY, font=f(FR, 30))
d.text((66, 268), "JEV LOGO FINDER™", fill=(255, 255, 255), font=f(FB, 84))
d.text((70, 368), "Disrupting the Icon-Discovery Vertical", fill=(255, 255, 255), font=f(FR, 36))
d.text((70, 560), "D. Lifschitz, Chief Executive Officer (Prospective)", fill=(200, 215, 240), font=f(FR, 26))
d.text((70, 600), "Q4 Stakeholder Alignment Summit  •  Hillside, New Jersey", fill=(160, 185, 220), font=f(FR, 22))
starburst(d, 1120, 140, 95, "NEW!")
save(im, "s01.png")

# ---- S2 agenda ------------------------------------------------------------
items = ["The Problem: 1,461 icons. One logo.", "Our Solution: Jev, at scale.",
         "Key Insight: style normalization.", "Validation: numbers that speak.",
         "Pricing & the ask."]
for k in range(1, 4):
    im, d = slide_base(2, "Agenda", "What we will align on today")
    bullets(d, items, upto=[2, 4, 5][k - 1])
    save(im, f"s02_{k}.png")

# ---- S3 problem -----------------------------------------------------------
im, d = slide_base(3, "The Problem", "A $0 market, waiting to be disrupted")
pz = fit(PUZZLE, (760, 430)); im.paste(pz, (60, 170))
d.rectangle([58, 168, 62 + pz.width, 172 + pz.height], outline=BLUE, width=3)
bullets(d, ["1,461 pink icons.", "Exactly one is the", "TypeSafe AI logo.", "",
            "Humans: slow.", "Interns: expensive.", "Us: Jev."], x=870, y=190, gap=52, size=26)
save(im, "s03.png")

# ---- S4 solution pipeline ---------------------------------------------------
im, d = slide_base(4, "Our Solution", "A five-stage synergy pipeline")
stages = [("SEGMENT", "1,461 boxes\n(CV proposes)"), ("NORMALIZE", "reference ->\npixel style"),
          ("SCREEN", "122 Jev requests\nNoul + Score"), ("VERIFY", "ensemble +\natomic features"),
          ("LOCALIZE", "Choice + Box\n1.1 px")]
x = 55
for i, (t, s) in enumerate(stages):
    d.rounded_rectangle([x, 250, x + 210, 430], radius=18, fill=(232, 240, 252), outline=BLUE, width=3)
    d.rectangle([x, 250, x + 210, 300], fill=BLUE)
    tw = d.textlength(t, font=f(FB, 24)); d.text((x + (210 - tw) / 2, 262), t, fill=(255, 255, 255), font=f(FB, 24))
    for j, line in enumerate(s.split("\n")):
        tw = d.textlength(line, font=f(FR, 21)); d.text((x + (210 - tw) / 2, 330 + j * 30), line, fill=INK, font=f(FR, 21))
    if i < 4:
        d.polygon([(x + 216, 330), (x + 244, 340), (x + 216, 350)], fill=BLUE)
    x += 242
d.text((70, 520), "Code proposes. Jev decides. That is the moat.", fill=NAVY, font=f(FB, 30))
save(im, "s04.png")

# ---- S5 style insight -------------------------------------------------------
im, d = slide_base(5, "Key Insight: Style Normalization", "The breakthrough our competitors missed")
ref_clean = Image.open(ROOT.parent / "out/reference_render.png").convert("RGB")
from render import render_reference, render_glyph_pixel
logo = Image.open(ROOT.parent / "assets/typesafe-logo.png")
clean = render_reference(logo)
pix = ref_clean
from glyphs import segment_glyphs
glyphs = {g["id"]: g for g in segment_glyphs(PUZZLE)}
g964 = render_glyph_pixel(PUZZLE, glyphs[964])
for i, (img, cap) in enumerate([(clean, "Clean reference"), (pix, "Degraded to puzzle style"), (g964, "Glyph 964 (the logo)")]):
    x = 80 + i * 400
    im.paste(img.resize((320, 320)), (x, 180))
    d.rectangle([x - 2, 178, x + 322, 502], outline=BLUE, width=3)
    tw = d.textlength(cap, font=f(FB, 23)); d.text((x + (320 - tw) / 2, 516), cap, fill=INK, font=f(FB, 23))
d.polygon([(430, 320), (470, 335), (430, 350)], fill=PINK)
d.polygon([(830, 320), (870, 335), (830, 350)], fill=PINK)
d.text((70, 590), "Cross-style match: 0.19   →   Same-style match: 0.60", fill=NAVY, font=f(FB, 32))
save(im, "s05.png")

# ---- S6 screen --------------------------------------------------------------
im, d = slide_base(6, "Validation: The Screen", "122 batched Jev requests. One green dot.")
hm = fit(Image.open(ROOT.parent / "out/heatmap.png").convert("RGB"), (780, 440))
im.paste(hm, (50, 165)); d.rectangle([48, 163, 52 + hm.width, 167 + hm.height], outline=BLUE, width=3)
# bars
top = RESULT["top_screen"][:5]
bx, by = 880, 210
d.text((bx, by - 40), "Screen rank", fill=NAVY, font=f(FB, 24))
for i, t in enumerate(top):
    y = by + i * 62
    wbar = int(t["rank"] * 300)
    d.rectangle([bx, y, bx + wbar, y + 30], fill=GREEN if i == 0 else (170, 180, 195))
    d.text((bx, y + 34), f"glyph {t['glyph']}: {t['rank']:.2f}", fill=INK, font=f(FR, 19))
save(im, "s06.png")

# ---- S7 verify --------------------------------------------------------------
im, d = slide_base(7, "The Moat: Ensemble Verification", "Three signals. One winner. Zero doubt*")
fin = fit(Image.open(ROOT.parent / "out/finalists.png").convert("RGB"), (700, 470))
im.paste(fin, (50, 160)); d.rectangle([48, 158, 52 + fin.width, 162 + fin.height], outline=BLUE, width=3)
bullets(d, ["Pixel-style pair tests", "Silhouette-mask pair test", "8 atomic shape questions", "",
            "Verify rank: 0.61", "Runner-up: 0.38"], x=800, y=190, gap=54, size=25)
d.text((800, 600), "*doubt available upon request", fill=GRAY, font=f(FR, 16))
save(im, "s07.png")

# ---- S8 box -----------------------------------------------------------------
im, d = slide_base(8, "Precision Engineering", "Jev draws the box. We check the box.")
cx, cy = int((WIN["x0"] + WIN["x1"]) / 2), int((WIN["y0"] + WIN["y1"]) / 2)
crop = PUZZLE.crop((cx - 110, cy - 110, cx + 110, cy + 110)).resize((520, 520), Image.NEAREST)
im.paste(crop, (80, 150)); d.rectangle([78, 148, 602, 672], outline=BLUE, width=3)
# winner box in crop coords
sx = 520 / 220
d.rectangle([80 + (WIN["x0"] - (cx - 110)) * sx, 150 + (WIN["y0"] - (cy - 110)) * sx,
             80 + (WIN["x1"] - (cx - 110)) * sx, 150 + (WIN["y1"] - (cy - 110)) * sx], outline=(0, 220, 90), width=5)
d.text((680, 240), "Box center vs", fill=INK, font=f(FR, 30))
d.text((680, 285), "segmentation center:", fill=INK, font=f(FR, 30))
d.text((676, 340), "1.1 px", fill=GREEN, font=f(FB, 110))
d.text((680, 480), "That is not luck.", fill=NAVY, font=f(FB, 30))
d.text((680, 522), "That is engineering.", fill=NAVY, font=f(FB, 30))
save(im, "s08.png")

# ---- S9 pricing ---------------------------------------------------------------
im, d = slide_base(9, "Pricing", "Transparent. Disruptive. Four cents.")
rows = [("Jev requests", "285"), ("Input tokens", "1,008,484"), ("Total cost per logo found", "$0.042"),
        ("Intern (per hour, est.)", "$15.00"), ("Time to result", "~4 minutes")]
y = 200
for k, v in rows:
    d.text((120, y), k, fill=INK, font=f(FR, 30))
    tw = d.textlength(v, font=f(FB, 30)); d.text((1160 - tw, y), v, fill=NAVY, font=f(FB, 30))
    d.line([(120, y + 46), (1160, y + 46)], fill=(210, 215, 222), width=2)
    y += 78
starburst(d, 1080, 560, 85, "$0.04!")
save(im, "s09.png")

# ---- S10 close ----------------------------------------------------------------
im, d = slide_base(10, "The Ask", "Join us on the journey")
ann = fit(Image.open(ROOT.parent / "out/annotated.png").convert("RGB"), (720, 420))
im.paste(ann, (50, 165)); d.rectangle([48, 163, 52 + ann.width, 167 + ann.height], outline=BLUE, width=3)
bullets(d, ["Logo found:", "x 847–865, y 431–455", "", "Code is open:", "github.com/", "davidlifschitz/", "jev-logo-finder"], x=820, y=190, gap=50, size=25)
d.text((70, 615), "Thank you. Questions?", fill=NAVY, font=f(FB, 34))
save(im, "s10.png")

print("slides done")
