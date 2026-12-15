#!/usr/bin/env python3
"""Assemble slide segments with narration and crossfade transitions."""
import json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEG = ROOT / "segments"; SEG.mkdir(exist_ok=True)
FPS = 30

def dur(p: Path) -> float:
    out = subprocess.check_output(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                                   "-of", "json", str(p)])
    return float(json.loads(out)["format"]["duration"])

def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True, text=True)

# slide -> list of (frame, fraction_of_duration)
SLIDES = {
    1: [("s01.png", 1.0)],
    2: [("s02_1.png", 0.34), ("s02_2.png", 0.33), ("s02_3.png", 0.33)],
    3: [("s03.png", 1.0)], 4: [("s04.png", 1.0)], 5: [("s05.png", 1.0)],
    6: [("s06.png", 1.0)], 7: [("s07.png", 1.0)], 8: [("s08.png", 1.0)],
    9: [("s09.png", 1.0)], 10: [("s10.png", 1.0)],
}

seg_files, seg_durs = [], []
for n in range(1, 11):
    audio = ROOT / f"audio/s{n:02d}.mp3"
    total = dur(audio) + 0.9  # head/tail breathing room
    # padded audio
    paudio = SEG / f"a{n:02d}.wav"
    run(["ffmpeg", "-y", "-i", str(audio), "-af", f"adelay=300|300,apad=whole_dur={total}",
         "-ar", "48000", str(paudio)])
    # video from frames
    parts = []
    for i, (frame, frac) in enumerate(SLIDES[n]):
        part = SEG / f"v{n:02d}_{i}.mp4"
        run(["ffmpeg", "-y", "-loop", "1", "-i", str(ROOT / "frames" / frame),
             "-t", str(total * frac), "-r", str(FPS), "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-vf", "scale=1280:720", str(part)])
        parts.append(part)
    vcat = SEG / f"v{n:02d}.mp4"
    lst = SEG / f"list{n:02d}.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(vcat)])
    seg = SEG / f"seg{n:02d}.mp4"
    run(["ffmpeg", "-y", "-i", str(vcat), "-i", str(paudio), "-c:v", "copy", "-c:a", "aac",
         "-shortest", str(seg)])
    seg_files.append(seg); seg_durs.append(dur(seg))
    print(f"slide {n}: {seg_durs[-1]:.1f}s")

# xfade chain
X = 0.4
inputs = []
for s in seg_files: inputs += ["-i", str(s)]
fc, prev_v, prev_a, offset = [], "0:v", "0:a", 0.0
for i in range(1, len(seg_files)):
    offset += seg_durs[i - 1] - X
    fc.append(f"[{prev_v}][{i}:v]xfade=transition=fade:duration={X}:offset={offset:.3f}[vx{i}]")
    fc.append(f"[{prev_a}][{i}:a]acrossfade=d={X}[ax{i}]")
    prev_v, prev_a = f"vx{i}", f"ax{i}"
out = ROOT / "jev-logo-finder-presentation.mp4"
run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(fc),
     "-map", f"[{prev_v}]", "-map", f"[{prev_a}]", "-c:v", "libx264", "-pix_fmt", "yuv420p",
     "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)])
print("wrote", out, f"{dur(out):.1f}s")
