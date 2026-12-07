"""Join the rendered frames with the sound into the film: H.264 CRF 16 with AAC 192 kb/s, no grade.

    python scene/encode.py FRAME_DIR [FRAME_DIR ...] OUT.mp4

Each FRAME_DIR holds 000000.png ... (one or more chunks of the 276 frames; where chunks overlap, the
later folder's frame is used). generated/mix.wav comes from sound.py. Needs FFmpeg with libx264.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
WAV = os.path.join(HERE, "..", "generated", "mix.wav")
FRAMES = 276

*dirs, out = sys.argv[1:] or [None]
if not dirs:
    sys.exit(__doc__)
with tempfile.TemporaryDirectory() as tmp:
    for d in dirs:
        for f in sorted(os.listdir(d)):
            if f.endswith(".png"):
                link = os.path.join(tmp, f)
                if os.path.lexists(link):
                    os.remove(link)
                os.symlink(os.path.abspath(os.path.join(d, f)), link)
    missing = [i for i in range(FRAMES) if not os.path.lexists(os.path.join(tmp, f"{i:06d}.png"))]
    if missing:
        sys.exit(f"missing {len(missing)} of {FRAMES} frames, first {missing[0]:06d}.png")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "24", "-start_number", "0",
                    "-i", os.path.join(tmp, "%06d.png"), "-i", WAV, "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out], check=True)
print("wrote", out)
