"""Procedural textures for the toy studies (numpy only). Every map is generated; nothing is downloaded."""
import math
import numpy as np
from noise import spectral, spectral_rect, normal_from_height


def wood(n=1024, seed=31, rings=22.0, base=(0.42, 0.24, 0.12), dark=(0.2, 0.1, 0.045)):
    """Polished table wood, grain along u. Returns (albedo rgb linear, normal, roughness)."""
    y, x = np.mgrid[0:n, 0:n] / n
    warp = spectral(n, 3.0, seed=seed, fmin=1, fmax=5, aniso=(4.0, 1.0))
    warp2 = spectral(n, 2.4, seed=seed + 4, fmin=2, fmax=14, aniso=(4.0, 1.0))
    phase = y * rings + warp * 0.9 + warp2 * 0.25
    lines = 0.5 + 0.5 * np.sin(phase * 2 * math.pi)
    late = lines ** 4
    pores = spectral(n, 0.6, seed=seed + 1, fmin=60, aniso=(12.0, 1.0))
    fig = spectral(n, 2.0, seed=seed + 2, fmin=3, aniso=(6.0, 1.0))
    t = np.clip(0.55 * late + 0.08 * pores + 0.12 * fig + 0.15, 0, 1)
    alb = np.asarray(base)[None, None] * (1 - t[..., None]) + np.asarray(dark)[None, None] * t[..., None]
    h = -0.4 * late + 0.15 * pores
    nrm = normal_from_height(h, 0.5)
    rough = np.clip(0.32 + 0.12 * late + 0.06 * pores, 0, 1)
    return np.clip(alb, 0, 1), nrm, rough


def wallpaper(n=1024, seed=7, a=(0.55, 0.5, 0.38), b=(0.42, 0.45, 0.36), stripes=6):
    """Faded striped wallpaper with a small printed sprig motif and paper grain (tiles)."""
    y, x = np.mgrid[0:n, 0:n] / n
    s = 0.5 + 0.5 * np.cos(x * stripes * 2 * math.pi)
    band = np.clip((s - 0.35) * 6, 0, 1)
    col = np.asarray(a)[None, None] * (1 - band[..., None]) + np.asarray(b)[None, None] * band[..., None]
    # sprigs: small dots in the light bands
    gx = (x * stripes) % 1.0; gy = (y * stripes * 1.5) % 1.0
    d = np.sqrt((gx - 0.5) ** 2 + ((gy - 0.5) * 1.2) ** 2)
    sprig = np.clip(1 - d / 0.07, 0, 1) * (1 - band)
    col = col * (1 - 0.25 * sprig[..., None]) + np.array([0.5, 0.3, 0.25]) * 0.25 * sprig[..., None]
    grain = spectral(n, 1.0, seed=seed, fmin=30) * 0.03 + spectral(n, 2.5, seed=seed + 1, fmin=1) * 0.06
    col = col * (1 + grain[..., None])
    return np.clip(col, 0, 1)


def plaster(n=512, seed=9, base=(0.6, 0.57, 0.52)):
    h = spectral(n, 2.0, seed=seed, fmin=2) * 0.6 + spectral(n, 1.0, seed=seed + 1, fmin=30) * 0.3
    alb = np.asarray(base)[None, None] * (1 + 0.05 * h[..., None])
    return np.clip(alb, 0, 1), normal_from_height(h, 0.8)


def disc_coords(n):
    y, x = np.mgrid[0:n, 0:n]
    u = (x + 0.5) / n * 2 - 1; v = (y + 0.5) / n * 2 - 1
    return u, -v   # v up


def smooth_step(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def aa(dist, w):
    """1 inside (dist<0), 0 outside, antialiased over w."""
    return np.clip(0.5 - dist / w, 0, 1)
