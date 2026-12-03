"""Procedural walnut desk top: seamless tiles (albedo sRGB, coat roughness, tangent-space normal), all periodic.

Flat-sawn planks run along U (= +X on the desk). Each plank's growth rings are the distance from a pith that lies
below the board, so they open into cathedral arches where the saw cut is shallow; pores are dark streaks stretched
along the grain; the lacquer coat carries fine scratches and a little wear. One tile = TILE metres square.
    python scene/woodtex.py [px]"""
import math, os, sys
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'generated', 'tex')
TILE = 0.42           # metres per tile
PLANKS = 3


def pnoise(n, sx, sy, seed, power=2.0):
    """Periodic noise: white noise filtered by an anisotropic Gaussian (sx, sy = correlation lengths in pixels)."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, n))
    fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.fftfreq(n)[None, :]
    g = np.exp(-((fx * sx) ** 2 + (fy * sy) ** 2) * (math.pi ** 2) * power / 2)
    f = np.real(np.fft.ifft2(np.fft.fft2(w) * g))
    return (f - f.mean()) / (f.std() + 1e-12)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def main(px=4096):
    os.makedirs(OUT, exist_ok=True)
    n = px; m_per_px = TILE / n
    x = (np.arange(n) + 0.5) * m_per_px             # along U (grain)
    X, Z = np.meshgrid(x, x)                         # rows = V = Z across the planks
    pw = TILE / PLANKS
    k = np.floor(Z / pw).astype(int)
    zl = Z - k * pw                                  # position across its plank
    rng = np.random.default_rng(3)
    # low-frequency periodic distortion shared by all planks, then per-plank parameters
    d1 = pnoise(n, 900, 120, 1) * 0.0022 + pnoise(n, 260, 40, 2) * 0.0006
    rings = np.zeros((n, n)); tone = np.zeros((n, n)); hue = np.zeros((n, n))
    for p in range(PLANKS):
        sel = k == p
        zc = rng.uniform(0.2, 0.8) * pw
        D = rng.uniform(0.03, 0.08)
        # growth: irregular ring widths (wet and dry years); the ring phase shifts by a whole number of rings across
        # the tile, so the cathedral arches all point one way and the tile still wraps
        widths = rng.lognormal(math.log(rng.uniform(0.0026, 0.0040)), 0.28, 400)
        radii = np.concatenate([[0.0], np.cumsum(widths)])
        shift = int(rng.integers(5, 11)) * (1 if rng.random() < 0.5 else -1)
        R = np.sqrt((zl - zc) ** 2 + (D + d1) ** 2)
        rings[sel] = (np.interp(R, radii, np.arange(len(radii))) + shift * X / TILE)[sel]
        tone[sel] = rng.uniform(-0.16, 0.12); hue[sel] = rng.uniform(-0.05, 0.05)
    fr = rings % 1.0
    # latewood: a sharpish dark band at the end of each ring
    late = smoothstep(0.45, 0.88, fr) * (1 - smoothstep(0.92, 1.0, fr))
    # pores: dark streaks stretched along the grain, denser in latewood
    pores = pnoise(n, 70, 1.3, 5)
    pore = smoothstep(1.5, 2.6, pores) * (0.55 + 0.45 * late)
    fine = pnoise(n, 25, 2.5, 6)                      # fibre shimmer
    blotch = pnoise(n, 500, 300, 7)                   # slow colour variation (figure)
    # walnut: warm mid-brown, darker latewood and pores (linear RGB)
    light = np.array([0.205, 0.112, 0.060]); dark = np.array([0.085, 0.043, 0.024])
    streak = smoothstep(1.2, 2.8, pnoise(n, 1400, 40, 11))      # dark mineral streaks along the grain
    t = np.clip(0.34 + 0.42 * late + 0.06 * fine + 0.12 * blotch + 0.35 * streak, 0, 1)
    col = light[None, None] * (1 - t[..., None]) + dark[None, None] * t[..., None]
    col *= (1 + tone[..., None] + 0.05 * blotch[..., None])
    col *= np.stack([1 + hue, 1 + 0.4 * hue, 1 - hue], -1)
    col *= (1 - 0.55 * pore[..., None])
    # plank joints: a narrow dark groove at each boundary
    edge = np.minimum(zl, pw - zl)
    joint = 1 - smoothstep(0.00025, 0.0007, edge)
    col *= (1 - 0.75 * joint[..., None])
    srgb = np.where(col <= 0.0031308, col * 12.92, 1.055 * np.power(np.clip(col, 0, 1), 1 / 2.4) - 0.055)
    Image.fromarray(np.clip(srgb * 255 + 0.5, 0, 255).astype(np.uint8)).save(os.path.join(OUT, 'walnut_col.png'))
    # height: pores sunk, latewood a touch proud (the oil raised it), joints V-grooved
    h = -0.9 * pore + 0.25 * late + 0.08 * fine - 3.0 * joint
    hm = h * 0.00002                                  # metres of relief
    gy, gx = np.gradient(hm, m_per_px)
    nrm = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    Image.fromarray(np.clip((nrm * 0.5 + 0.5) * 255 + 0.5, 0, 255).astype(np.uint8)).save(
        os.path.join(OUT, 'walnut_nrm.png'))
    # coat roughness: satin lacquer, wiped a little glossier where hands go, fine scratches, dust in the joints
    rough = 0.21 + 0.035 * pnoise(n, 400, 400, 8)
    sc = np.zeros((n, n))
    rs = np.random.default_rng(9)
    for _ in range(260):
        cx, cz = rs.uniform(0, n, 2); ang = rs.normal(0.0, 0.5) + (math.pi / 2 if rs.random() < 0.25 else 0.0)
        L = rs.uniform(40, 700); wdt = rs.uniform(0.6, 1.4)
        ux, uz = math.cos(ang), math.sin(ang)
        # rasterise a slightly curved line, periodic
        s = np.linspace(-L / 2, L / 2, int(L * 2))
        bend = rs.normal(0, 0.0006)
        px_ = (cx + s * ux - bend * s * s * uz) % n; pz_ = (cz + s * uz + bend * s * s * ux) % n
        ii = pz_.astype(int); jj = px_.astype(int)
        np.add.at(sc, (ii, jj), rs.uniform(0.4, 1.0) * wdt)
    from scipy.ndimage import gaussian_filter
    sc = gaussian_filter(sc, 0.8, mode='wrap')
    rough = rough + 0.22 * np.clip(sc, 0, 1) + 0.25 * joint
    Image.fromarray(np.clip(rough * 255 + 0.5, 0, 255).astype(np.uint8)).save(os.path.join(OUT, 'walnut_crough.png'))
    print('wood tiles', px, 'px over %.2f m (%.3f mm/px)' % (TILE, m_per_px * 1000))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4096)
