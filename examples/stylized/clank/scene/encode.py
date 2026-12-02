"""Join the rendered shots in story order, add the sound mix and encode the film with FFmpeg.

  python scene/encode.py renders/frames generated/mix.wav renders/one-more-turn.mp4

FRAMES holds one folder per shot (s1 ... s9), each with the numbered PNGs vork wrote. The only finishing is a 0.4 s
fade in and a 0.8 s fade out; there is no grade.
"""
import os, subprocess, sys, tempfile

SHOTS = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9"]
FPS = 24


def main(frames, mix, out):
    paths = []
    for s in SHOTS:
        d = os.path.join(frames, s)
        paths += [os.path.abspath(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".png")]
    n = len(paths)
    dur = n / FPS
    print(f"frames: {n} ({dur:.2f} s)")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as lst:
        for p in paths:
            lst.write(f"file '{p}'\nduration {1 / FPS:.9f}\n")
    try:
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-r", str(FPS), "-i", lst.name, "-i", mix,
            "-vf", f"fps={FPS},format=yuv420p,fade=t=in:st=0:d=0.4,fade=t=out:st={dur - 0.8:.4f}:d=0.8",
            "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-tune", "film", "-x264-params", "keyint=48",
            "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-c:a", "aac", "-b:a", "320k", "-t", f"{dur:.4f}", "-movflags", "+faststart", out], check=True)
    finally:
        os.unlink(lst.name)
    print(out)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
