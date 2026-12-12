"""Lens response and grading of 16-bit scene-linear-to-display AgX output. Input PNGs are display encoded."""

from pathlib import Path
import cv2 as cv
import numpy as np
import argparse, concurrent.futures

cv.setNumThreads(1)
H, W = 1080, 1920
Y, X = np.mgrid[:H, :W].astype(np.float32)
y = (Y - (H - 1) / 2) / 960
x = (X - (W - 1) / 2) / 960
r = x * x + y * y


# Very mild barrel distortion and decenter at the edge.
def projection(c):
    f = 0.997 - 0.0048 * r + c * 0.00053 * r
    return (x * f * 960 + (W - 1) / 2, y * f * 960 + (H - 1) / 2)


maps = [projection(1), projection(0), projection(-1)]
shade = 1 - 0.089 * r - 0.04 * r * r


def lens(src):
    im = cv.imread(str(src), cv.IMREAD_UNCHANGED)
    assert im.dtype == np.uint16 and im.shape[:2] == (H, W), src
    b, g, r = cv.split(im[:, :, :3].astype(np.float32) / 65535)
    rgb = cv.merge(
        [
            cv.remap(channel, *maps[i], cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT)
            for i, channel in enumerate([b, g, r])
        ]
    )
    # Local veiling from bright skylights and bulbs, only positive energy.
    luma = cv.transform(rgb, np.array([[0.0722, 0.7152, 0.2126]], np.float32))
    light = np.maximum(0, (luma - 0.68) / 0.32) ** 2
    flare = cv.resize(
        cv.GaussianBlur(cv.resize(light, (240, 135), interpolation=cv.INTER_AREA), (0, 0), 4.4),
        (W, H),
        interpolation=cv.INTER_LINEAR,
    )
    rgb = cv.GaussianBlur(rgb, (3, 3), 0.475)
    rgb += flare[:, :, None] * np.array([0.054, 0.044, 0.031], np.float32)
    # Chromatic adaptation for the warm sun, keeping the gold strip of direct illumination.
    rgb = cv.transform(
        rgb,
        np.array(
            [[1.144, -0.022, -0.003], [-0.012, 1.068, -0.012], [-0.012, -0.009, 1.022]], np.float32
        ),
    )
    rgb = (rgb - 0.408) * 1.116 + 0.413
    rgb *= shade[:, :, None]
    rng = np.random.default_rng(int(src.stem) + 2010)
    grain = rng.standard_normal((H, W), dtype=np.float32)
    rgb += grain[:, :, None] * (0.0038 + 0.0019 * (1 - luma[:, :, None]))
    return np.clip(rgb * 65535 + 0.5, 0, 65535).astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    a.dest.mkdir(exist_ok=True, parents=True)

    def grade(f):
        if not cv.imwrite(str(a.dest / f.name), lens(f), [cv.IMWRITE_PNG_COMPRESSION, 2]):
            raise IOError(f)

    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(grade, sorted(a.source.glob("*.png"))[:: a.step]))


if __name__ == "__main__":
    main()
