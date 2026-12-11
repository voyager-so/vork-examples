"""Step 85: develop the rendered frames.

The renderer writes scene-linear EXR. This step is the camera body and the lab:
  exposure      a slow pull over the take, as an operator would ride it
  veiling glare the lens's own scatter around a bright source (sum of Gaussians, about 9 % of the light)
  tone curve    a long-shouldered film curve: the star's disc sits ten stops above a sunlit white card,
                and a cinema camera's latitude holds it without clipping the limb
  vignette, grain

Run:  python3 scene/85_grade.py renders/exr renders/graded          (whole take)
      python3 scene/85_grade.py IN OUT --frames 288 1008            (stills)
      python3 scene/85_grade.py IN OUT --ev 0.5 --wb 1 1 1.1        (look tests)
"""
import argparse
import os
import pathlib
import re
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

FPS = 24
# seconds -> exposure in stops. The opening is in shade; the lens stops down as the star comes into frame.
EXPOSURE_KEYS = [(0.0, 5.1), (5.0, 5.1), (10.0, 5.5), (16.0, 5.3), (23.5, 4.9), (28.0, 5.2), (34.0, 5.5), (46.0, 5.5), (51.0, 5.2), (57.0, 4.7), (62.0, 4.4), (72.0, 4.4)]
# White balance trim on top of the 2800 K the sky step assumes: cooler, as an eye adapted to this star would have it.
# Shade and frost go blue-violet; the star and what it lights stay red.
WB_TRIM = (0.92, 1.0, 1.30)
GLARE = [(2.0, 0.045), (9.0, 0.022), (40.0, 0.012), (160.0, 0.008)]      # sigma in pixels at 1080p, weight
X_MIN, X_MAX = -10.5, 13.5          # stops around mid grey that the curve holds
SLOPE, PIVOT_Y = 2.45, 0.44
TOE, SHOULDER = 1.6, 1.25


def read_exr(path):
    import OpenEXR
    f = OpenEXR.File(str(path))
    ch = f.channels()
    if 'RGBA' in ch:
        return np.asarray(ch['RGBA'].pixels[..., :3], dtype=np.float32)
    if 'RGB' in ch:
        return np.asarray(ch['RGB'].pixels, dtype=np.float32)
    return np.stack([ch[c].pixels for c in 'RGB'], -1).astype(np.float32)


def blur(img, sigma):
    if sigma < 6:
        return gaussian_filter(img, (sigma, sigma, 0), mode='nearest')
    f = int(max(2, sigma // 3))
    h, w = img.shape[:2]
    hh, ww = h // f * f, w // f * f
    small = img[:hh, :ww].reshape(hh // f, f, ww // f, f, 3).mean((1, 3))
    small = gaussian_filter(small, (sigma / f, sigma / f, 0), mode='nearest')
    up = zoom(small, (h / small.shape[0], w / small.shape[1], 1), order=1)
    return up[:h, :w]


def curve(v):
    """Scene-linear (mid grey 0.18) -> display code value, per channel."""
    x = np.log2(np.maximum(v, 1e-10) / 0.18)
    t = np.clip((x - X_MIN) / (X_MAX - X_MIN), 0.0, 1.0)
    p = (0.0 - X_MIN) / (X_MAX - X_MIN)
    s = SLOPE * (X_MAX - X_MIN) / 16.5                       # slope per unit t, comparable to AgX's 16.5 stop base
    d = t - p
    up = PIVOT_Y + s * d / (1.0 + (np.maximum(s * d, 0) / (1.0 - PIVOT_Y)) ** SHOULDER) ** (1.0 / SHOULDER)
    dn = PIVOT_Y + s * d / (1.0 + (np.maximum(-s * d, 0) / PIVOT_Y) ** TOE) ** (1.0 / TOE)
    return np.clip(np.where(d >= 0, up, dn), 0.0, 1.0)


def exposure_at(frame):
    t = frame / FPS
    k = np.array(EXPOSURE_KEYS)
    # smooth interpolation between keys
    u = np.interp(t, k[:, 0], np.arange(len(k)))
    i = int(np.clip(np.floor(u), 0, len(k) - 2)); f = u - i
    f = f * f * (3 - 2 * f)
    return k[i, 1] * (1 - f) + k[i + 1, 1] * f


def develop(img, frame, ev=None, wb=(1.0, 1.0, 1.0), grain=1.0, ev_offset=0.0):
    h, w = img.shape[:2]
    img = np.nan_to_num(img, nan=0.0, posinf=1e4, neginf=0.0) * np.asarray(wb, dtype=np.float32) * np.asarray(WB_TRIM, dtype=np.float32)
    scale = w / 1920.0
    g = img * (1.0 - sum(wt for _, wt in GLARE))
    for sigma, wt in GLARE:
        g += wt * blur(img, sigma * scale)
    e = (exposure_at(frame) if ev is None else ev) + ev_offset
    g *= 2.0 ** e
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    g *= (1.0 - 0.22 * r2 ** 1.2)[..., None]
    luma = g @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    g = g * 0.94 + luma[..., None] * 0.06                         # a little crosstalk so highlights roll toward white
    # half per channel (film-like roll toward yellow-white), half hue-preserving (the star stays red)
    peak = np.maximum(g.max(-1, keepdims=True), 1e-10)
    d = 0.28 * curve(g) + 0.72 * (g / peak) * curve(peak)
    dl = d @ np.array([0.2126, 0.7152, 0.0722])
    d = np.clip(dl[..., None] + (d - dl[..., None]) * 1.12, 0, 1)
    if grain > 0:
        rng = np.random.default_rng(1000 + frame)
        n = rng.normal(0, 1, (h, w)).astype(np.float32)
        n = gaussian_filter(n, 0.55) * 1.9
        amp = 0.011 * grain * (0.35 + 1.3 * np.sqrt(np.clip(dl, 0, 1)) * (1 - 0.6 * np.clip(dl, 0, 1)))
        chroma = rng.normal(0, 0.25, (h, w, 3)).astype(np.float32)
        d = d + amp[..., None] * (n[..., None] + gaussian_filter(chroma, (0.7, 0.7, 0)))
    return (np.clip(d, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def _job(a):
    src, dst, frame, kw = a
    out = develop(read_exr(src), frame, **kw)
    Image.fromarray(out).save(dst, quality=95) if str(dst).endswith('.jpg') else Image.fromarray(out).save(dst, compress_level=3)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('dst')
    ap.add_argument('--frames', nargs='*', type=int)
    ap.add_argument('--ev', type=float); ap.add_argument('--ev-offset', type=float, default=0.0)
    ap.add_argument('--wb', nargs=3, type=float, default=[1.0, 1.0, 1.0])
    ap.add_argument('--jpg', action='store_true'); ap.add_argument('--jobs', type=int, default=16)
    a = ap.parse_args()
    src = pathlib.Path(a.src); dst = pathlib.Path(a.dst); dst.mkdir(parents=True, exist_ok=True)
    jobs = []
    for f in sorted(src.glob('*.exr')):
        m = re.search(r'(\d+)\.exr$', f.name)
        frame = int(m.group(1))
        if a.frames and frame not in a.frames:
            continue
        out = dst / (f'{frame:06d}.jpg' if a.jpg else f'{frame:06d}.png')
        if out.exists() and out.stat().st_mtime > f.stat().st_mtime and not (a.ev is not None or a.frames):
            continue
        jobs.append((f, out, frame, {'ev': a.ev, 'wb': tuple(a.wb), 'ev_offset': a.ev_offset}))
    with Pool(min(a.jobs, max(1, len(jobs)))) as pool:
        for fr in pool.imap_unordered(_job, jobs):
            pass
    print('developed', len(jobs), 'frames ->', dst)


if __name__ == '__main__':
    sys.exit(main())
