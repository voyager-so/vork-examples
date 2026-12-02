"""Join the composited shots in story order, add the sound mix and encode the film with FFmpeg.

  python scene/encode.py renders/film generated/mix.wav renders/windup.mp4

FRAMES holds one folder per shot (s01 ... s10), each with the numbered PNGs of that shot's 2D pass. The fades, cards
and labels are already in those frames, so the encoder adds nothing: no fade, no grade.
"""
import os, subprocess, sys, tempfile

SHOTS = ["s01", "s02", "s03", "s04", "s05", "s06", "s07", "s08", "s09", "s10"]
FPS = 24


def main(frames, mix, out):
    paths = []
    for s in SHOTS:
        d = os.path.join(frames, s)
        paths += [os.path.abspath(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".png")]
    print(f"frames: {len(paths)} ({len(paths) / FPS:.2f} s)")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as lst:
        for p in paths:
            lst.write(f"file '{p}'\nduration {1 / FPS:.9f}\n")
    try:
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-r", str(FPS), "-i", lst.name, "-i", mix,
            "-vf", f"fps={FPS},format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-t", f"{len(paths) / FPS:.4f}", "-movflags", "+faststart", out], check=True)
    finally:
        os.unlink(lst.name)
    print(out)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
