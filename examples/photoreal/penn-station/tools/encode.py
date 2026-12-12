"""Finish 16-bit frames directly into a bounded queue and stream to FFmpeg."""

from pathlib import Path
from collections import deque
import concurrent.futures as cf, subprocess, sys
from finish import cv, lens

import os
src = Path(os.environ.get("FRAME_DIR", "renders/frames"))
stills = Path("renders/stills")
stills.mkdir(exist_ok=True)
test = len(sys.argv) > 1
if test:
    src = Path(sys.argv[1])
frames = sorted(src.glob("*.png"))
if not test:
    assert [p.name for p in frames] == [f"{i:06}.png" for i in range(480)]


def frame(f):
    im = lens(f)
    if not test and int(f.stem) in [0, 96, 192, 288, 384, 479]:
        assert cv.imwrite(str(stills / f.name), im, [cv.IMWRITE_PNG_COMPRESSION, 3])
    return im


out = "generated/encoding-test.mp4" if test else "renders/film.mp4"
ff = [
    "ffmpeg",
    "-v",
    "error",
    "-y",
    "-f",
    "rawvideo",
    "-video_size",
    "1920x1080",
    "-pixel_format",
    "bgr48le",
    "-framerate",
    "24",
    "-i",
    "pipe:0",
    "-i",
    "generated/station.wav",
    "-af",
    "volume=0.8dB",
    "-ar",
    "48000",
    "-c:a",
    "aac",
    "-b:a",
    "192k",
    "-vf",
    "scale=out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-c:v",
    "libx264",
    "-preset",
    "fast",
    "-threads",
    "8",
    "-crf",
    "14",
    "-shortest",
    "-movflags",
    "+faststart",
    out,
]
with cf.ThreadPoolExecutor(4) as pool, subprocess.Popen(ff, stdin=subprocess.PIPE) as proc:
    queue = deque()
    for f in frames:
        queue.append(pool.submit(frame, f))
        if len(queue) >= 6:
            proc.stdin.write(queue.popleft().result().tobytes())
    for job in queue:
        proc.stdin.write(job.result().tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("encoder failed")
if not test:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        out,
        "-c:v",
        "libx264",
        "-b:v",
        "3800k",
        "-threads",
        "8",
        "-passlogfile",
        "generated/share",
    ]
    subprocess.run(cmd + ["-pass", "1", "-an", "-f", "null", "-"], check=True)
    subprocess.run(
        cmd + ["-pass", "2", "-c:a", "aac", "-b:a", "128k", "-t", "20", "-movflags", "+faststart", "renders/film-share.mp4"],
        check=True,
    )
