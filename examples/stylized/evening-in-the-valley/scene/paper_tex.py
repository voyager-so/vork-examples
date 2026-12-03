"""Procedural, tileable paper textures (our own; no external images).

Writes into generated/tex/ (gen.py runs this the first time):
  paper_normal.png    tangent-space normal map (Non-Color): fibres + tooth
  paper_albedo.png    sRGB albedo with faint fibre flecks and formation clouds
  paper_formation.png Non-Color scalar: per-texel transmission split (look-through clouds)
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

N = 2048
rng = np.random.default_rng(7)
out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "generated" / "tex")
out.mkdir(parents=True, exist_ok=True)

fx = np.fft.fftfreq(N)[:, None]
fy = np.fft.fftfreq(N)[None, :]
fr = np.sqrt(fx * fx + fy * fy)


def band(lo_px, hi_px, seed):
    """Tileable noise with energy between wavelengths hi_px..lo_px (pixels)."""
    r = np.random.default_rng(seed)
    w = np.fft.fft2(r.standard_normal((N, N)))
    f_lo, f_hi = 1.0 / lo_px, 1.0 / hi_px
    m = np.exp(-((np.log(fr + 1e-9) - np.log(np.sqrt(f_lo * f_hi))) ** 2) / (2 * (np.log(f_hi / f_lo) / 2.5) ** 2))
    m[0, 0] = 0
    n = np.real(np.fft.ifft2(w * m))
    return (n - n.mean()) / n.std()


# Fibres: short curved strokes splatted into a height field (wrapped, so it tiles).
h = np.zeros((N, N), np.float32)
nf = 26000
for i in range(nf):
    x, y = rng.uniform(0, N, 2)
    ang = rng.uniform(0, np.pi)
    L = rng.uniform(14, 70)
    curv = rng.normal(0, 0.02)
    amp = rng.uniform(0.3, 1.0)
    steps = int(L)
    for s in range(steps):
        ang += curv
        x += np.cos(ang)
        y += np.sin(ang)
        h[int(y) % N, int(x) % N] += amp
# soften fibres to ~1.5 px width (wrap-around Gaussian via FFT)
g = np.exp(-(fr * N) ** 2 / (2 * (N / (2 * np.pi * 1.2)) ** 2))
h = np.real(np.fft.ifft2(np.fft.fft2(h) * g))
h = (h - h.mean()) / (h.std() + 1e-9)

tooth = band(3, 12, 11)          # fine surface tooth
cloud = band(40, 260, 12)        # formation clouds (look-through)
height = 0.55 * h + 0.45 * tooth + 0.06 * cloud

# Normal from height (wrapped central differences).
k = 1.1
dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5
dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5
nx, ny, nz = -k * dx * 0.08, k * dy * 0.08, np.ones_like(dx)
ln = np.sqrt(nx * nx + ny * ny + nz * nz)
nrm = np.stack([nx / ln, ny / ln, nz / ln], -1)
Image.fromarray(np.clip((nrm * 0.5 + 0.5) * 255 + 0.5, 0, 255).astype(np.uint8)).save(out / "paper_normal.png")

# Albedo: warm white with faint clouds and darker fibre flecks.
alb = 0.9 + 0.012 * cloud - 0.008 * np.clip(h, 0, None)
rgb = np.stack([alb * 1.0, alb * 0.975, alb * 0.93], -1)
Image.fromarray(np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)).save(out / "paper_albedo.png")

# Formation: where the sheet is thinner more light passes. Scalar in 0..1 (red).
form = np.clip(0.3 + 0.035 * cloud - 0.015 * np.clip(h, 0, None), 0, 1)   # subsurface_scatter_anisotropy
Image.fromarray(np.clip(form * 255 + 0.5, 0, 255).astype(np.uint8)).save(out / "paper_formation.png")
print("wrote", out)
