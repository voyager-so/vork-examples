#!/usr/bin/env python3
"""Encode `renders/frames/` + `generated/audio/rockfall_v4.wav` into `motion.mp4`
(1920x1080, 24 fps, H.264 high-quality, AAC stereo) and build a 4 fps contact sheet
(`renders/contact_sheet_4fps.jpg`) for full end-to-end visual inspection.

Usage (from project root):
  python3 scene/encode_film.py
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path
from PIL import Image, ImageDraw

FRAMES_DIR = Path("renders/frames")
AUDIO_WAV = Path("generated/audio/rockfall_v4.wav")
OUT_MP4 = Path("motion.mp4")
OUT_SHEET = Path("renders/contact_sheet_4fps.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-frame", type=int, default=10,
                    help="First simulation frame index rendered in renders/frames/ (used to align audio -ss)")
    args = ap.parse_args()

    pngs = sorted(FRAMES_DIR.glob("*.png"))
    if not pngs:
        sys.exit(f"No PNG frames found in {FRAMES_DIR}")
    print(f"Found {len(pngs)} frames ({pngs[0].name} .. {pngs[-1].name}), audio offset={args.start_frame/24.0:.4f}s")

    # Build ffmpeg concat list so any zero-padded naming works cleanly
    lst_p = Path("generated/frames_concat.txt")
    lines = []
    for p in pngs:
        lines.append(f"file '{p.resolve()}'")
        lines.append("duration 0.0416666667")
    lines.append(f"file '{pngs[-1].resolve()}'")
    lst_p.write_text("\n".join(lines) + "\n")

    cmd = [
        "ffmpeg", "-y", "-threads", "8",
        "-f", "concat", "-safe", "0", "-i", str(lst_p),
    ]
    if AUDIO_WAV.exists():
        if args.start_frame > 0:
            cmd += ["-ss", f"{args.start_frame / 24.0:.6f}"]
        cmd += ["-i", str(AUDIO_WAV), "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [
        "-r", "24", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("ffmpeg FAILED:\n", res.stderr[-1000:])
        sys.exit(res.returncode)
    print(f"OK encoded {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB)")

    # Build 4 fps contact sheet (every 6th frame at 24 fps)
    step = 6
    picks = pngs[::step]
    cols = 6
    rows = math.ceil(len(picks) / cols)
    tw, th = 320, 180
    sheet = Image.new("RGB", (cols * tw, rows * th), (12, 12, 14))
    draw = ImageDraw.Draw(sheet)
    for idx, p in enumerate(picks):
        r, c = divmod(idx, cols)
        im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(im, (c * tw, r * th))
        fnum = int(p.stem) if p.stem.isdigit() else (args.start_frame + idx * step)
        t_s = (idx * step) / 24.0
        draw.rectangle([c * tw + 4, r * th + 4, c * tw + 132, r * th + 22], fill=(0, 0, 0))
        draw.text((c * tw + 8, r * th + 7), f"f{fnum:03d}  t={t_s:4.2f}s", fill=(245, 245, 235))
    sheet.save(OUT_SHEET, quality=92)
    print(f"OK wrote 4 fps contact sheet {OUT_SHEET} ({len(picks)} tiles, {cols}x{rows})")


if __name__ == "__main__":
    main()
