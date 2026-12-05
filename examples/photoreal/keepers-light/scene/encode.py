"""Join the rendered frames with the sound into the film: H.264 CRF 15 with AAC 192 kb/s, no grade.

    python3 scene/encode.py FRAME_DIR [FRAME_DIR ...] OUT.mp4

Each FRAME_DIR holds 000000.png ... (one or more chunks of the 384 frames; where chunks overlap, the
later folder's frame is used); generated/mix.wav comes from sound.py.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
WAV = os.path.join(HERE, "..", "generated", "mix.wav")

*dirs, out = sys.argv[1:]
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
    print("frames:", len(os.listdir(tmp)))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "24", "-start_number", "0",
                    "-i", os.path.join(tmp, "%06d.png"), "-i", WAV, "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out], check=True)
print("wrote", out)
