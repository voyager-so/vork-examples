"""Add the gallery captions and encode a numbered PNG sequence as BT.709 H.264."""

import argparse
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="directory containing 000000.png onward")
    parser.add_argument("output", type=Path, help="output MP4")
    args = parser.parse_args()
    frames = args.frames.resolve()
    output = args.output.resolve()

    filters = [
        "format=gbrp16le",
        "zscale=pin=709:tin=iec61966-2-1:min=gbr:rin=full:p=709:t=709:m=709:r=limited",
        "format=yuv444p",
    ]
    captions = [
        ("caption", "DejaVu Sans", 42, "(w-tw)/2", 68, "",
         "Not a reflection: real light bending through hot air, traced ray by ray."),
        ("hud", "DejaVu Sans Mono", 22, 48, 1014, ":borderw=1:bordercolor=black@0.55",
         "vork · rays integrated through n(height) · asphalt 64 °C → air 32 °C · heat ×1.8"),
    ]
    with tempfile.TemporaryDirectory() as temporary:
        for name, font, size, x, y, outline, content in captions:
            (Path(temporary) / name).write_text(content, encoding="utf-8")
            filters.append(
                f"drawtext=font={font}:textfile={name}:fontsize={size}:fontcolor=white"
                f"{outline}:shadowcolor=black@0.62:shadowx=1:shadowy=2:x={x}:y={y}"
            )
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-framerate", "30", "-start_number", "0",
                "-i", str(frames / "%06d.png"), "-vf", ",".join(filters),
                "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-movflags", "+faststart", str(output),
            ],
            cwd=temporary,
            check=True,
        )


if __name__ == "__main__":
    main()
