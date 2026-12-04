"""Join rendered frames and the sound into the film: python scene/encode.py FRAMES_DIR WAV OUT.mp4

FRAMES_DIR holds 000000.png to 000479.png (vork render --out FRAMES_DIR/). H.264 CRF 16 with AAC 192 kb/s,
no fade and no grade: the picture is what vork rendered.
"""
import subprocess
import sys
from pathlib import Path

frames, wav, out = (Path(a) for a in sys.argv[1:4])
count = len(list(frames.glob("[0-9]" * 6 + ".png")))
if count != 480:
    sys.exit(f"expected 480 frames in {frames}, found {count}")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-start_number", "0",
                "-i", str(frames / "%06d.png"), "-i", str(wav),
                "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)], check=True)
print(f"wrote {out}")
