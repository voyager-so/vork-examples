"""Procedural texture maps for the set and Pip. Everything generated here; nothing downloaded.

write_all(outdir) writes the PNG/HDR files and returns the scene image table.
"""
import math, os
import numpy as np
from PIL import Image
from noise import spectral, spectral_rect, normal_from_height, to_u8, enc_normal, lin2srgb, Noise3


def save_rgb(path, lin, srgb=True):
    a = lin2srgb(lin) if srgb else lin
    Image.fromarray(to_u8(a)).save(path, optimize=False)


def save_gray(path, x):
    Image.fromarray(to_u8(x)).save(path)


def save_hdr(path, rgb):
    """Radiance RGBE writer (flat, no RLE)."""
    rgb = np.asarray(rgb, np.float32)
    h, w, _ = rgb.shape
    m = rgb.max(-1)
    e = np.ceil(np.log2(np.maximum(m, 1e-32)))
    sc = np.where(m > 1e-32, 256.0 / np.exp2(e), 0)
    rgbe = np.zeros((h, w, 4), np.uint8)
    rgbe[..., :3] = np.clip(rgb * sc[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(m > 1e-32, np.clip(e + 128, 0, 255), 0).astype(np.uint8)
    with open(path, 'wb') as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {h} +X {w}\n".encode())
        f.write(rgbe.tobytes())


def cached(out, names, make):
    """Generate a group of files as one cache entry. Skips only when every file is present; otherwise make(path)
    writes the whole group into a staging folder (path(name) gives each file's staging path) and the files move
    into out only after all of them are written, so an interrupted run leaves no half-written group behind."""
    if all(os.path.exists(os.path.join(out, nm)) for nm in names):
        return
    stage = os.path.join(out, ".staging")
    os.makedirs(stage, exist_ok=True)
    make(lambda nm: os.path.join(stage, nm))
    for nm in names:
        os.replace(os.path.join(stage, nm), os.path.join(out, nm))


def stone_micro(n=1024):
    """Granite micro-relief (tiling, applied per cobble with offset UVs): normal + roughness modulation."""
    h = spectral(n, 2.4, seed=1, fmin=2) * 0.6 + spectral(n, 1.2, seed=2, fmin=40) * 0.25
    pits = spectral(n, 0.6, seed=3, fmin=60)
    h -= np.clip(pits - 2.2, 0, 3) * 0.8
    nrm = normal_from_height(h, 2.5)
    speck = spectral(n, 0.3, seed=4, fmin=80)
    rough = np.clip(0.5 + 0.12 * spectral(n, 2.0, seed=5, fmin=3) + 0.1 * (speck > 1.5), 0, 1)
    alb = np.clip(1.0 + 0.18 * spectral(n, 1.6, seed=6, fmin=4) + 0.25 * (speck > 1.8) - 0.2 * (speck < -1.9), 0.4, 1.6) / 1.6
    return nrm, rough, alb


def brick_micro(n=1024):
    h = spectral(n, 2.0, seed=11, fmin=3) * 0.5 + spectral(n, 1.0, seed=12, fmin=50) * 0.35
    pores = spectral(n, 0.5, seed=13, fmin=80)
    h -= np.clip(pores - 1.8, 0, 3) * 1.0
    nrm = normal_from_height(h, 3.0)
    alb = np.clip(1.0 + 0.2 * spectral(n, 1.8, seed=14, fmin=2) + 0.12 * spectral(n, 0.8, seed=15, fmin=30), 0.5, 1.5) / 1.5
    return nrm, alb


def mortar(n=1024):
    h = spectral(n, 1.6, seed=21, fmin=8)
    nrm = normal_from_height(h, 2.0)
    alb = np.array([0.30, 0.29, 0.27]) * (1 + 0.15 * spectral(n, 2.0, seed=22, fmin=2))[..., None]
    return nrm, np.clip(alb, 0, 1)


def wood(n=1024):
    """Weathered crate wood, grain running along u (image x): long warped growth lines, a few knots, fine pores
    along the grain, soft grey weathering. Large-scale structure first so a plank reads as a board, not a rug."""
    y, x = np.mgrid[0:n, 0:n] / n
    warp = spectral(n, 3.0, seed=31, fmin=1, fmax=5, aniso=(4.0, 1.0))        # slow wander across the board
    warp2 = spectral(n, 2.4, seed=35, fmin=2, fmax=14, aniso=(4.0, 1.0))
    # knots: radial bumps that bend the lines around them
    rng = np.random.default_rng(36)
    kn = np.zeros((n, n))
    for _ in range(5):
        cx, cy, r = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.006, 0.012)
        dx = (x - cx + 0.5) % 1 - 0.5; dy = (y - cy + 0.5) % 1 - 0.5
        d2 = (dx / 2.2) ** 2 + dy ** 2
        kn += np.exp(-d2 / (2 * (r * 2.5) ** 2))
    phase = y * 26 + warp * 0.9 + warp2 * 0.2 + kn * 1.2
    lines = 0.5 + 0.5 * np.sin(phase * 2 * math.pi)
    late = lines ** 3                                           # darker latewood bands
    pores = spectral(n, 0.6, seed=32, fmin=60, aniso=(10.0, 1.0))
    knot_core = np.clip(kn * 2.0 - 1.2, 0, 1)
    h = -0.5 * late + 0.12 * pores - 0.8 * knot_core
    nrm = normal_from_height(h, 0.9)
    weather = spectral(n, 2.8, seed=33, fmin=1, aniso=(3.0, 1.0))
    tone = 0.92 - 0.36 * late - 0.07 * pores - 0.5 * knot_core + 0.05 * warp2
    alb = np.ones((n, n, 3)) * tone[..., None]
    grey = np.array([0.82, 0.8, 0.78])
    w = np.clip(0.35 + 0.25 * weather, 0, 1)[..., None]
    alb = alb * (1 - w * 0.45) + grey * tone[..., None] * w * 0.45
    rough = np.clip(0.78 + 0.08 * late - 0.05 * knot_core, 0, 1)
    return nrm, np.clip(alb, 0, 1), rough


def iron_paint(n=1024):
    """Lamp iron: green-black paint, worn to metal on edges is geometric; here: orange-peel and rust blooms."""
    h = spectral(n, 1.5, seed=41, fmin=10) * 0.4
    nrm = normal_from_height(h, 1.2)
    rust = spectral(n, 2.2, seed=42, fmin=2)
    base = np.array([0.025, 0.04, 0.035])
    alb = np.ones((n, n, 3)) * base * (1 + 0.15 * spectral(n, 1.5, seed=43, fmin=4)[..., None])
    rm = np.clip((rust - 1.0) * 1.5, 0, 1)[..., None]
    alb = alb * (1 - rm) + np.array([0.14, 0.06, 0.025]) * rm
    rough = np.clip(0.38 + 0.4 * rm[..., 0] + 0.05 * spectral(n, 1.0, seed=44, fmin=30), 0, 1)
    return nrm, np.clip(alb, 0, 1), rough


def sky(w=2048, h=1024):
    """Dusk sky equirect (linear radiance): deep blue zenith, cooler lavender toward the horizon, a faint warm
    afterglow low in one direction (down the alley, -Z). Below the horizon: dim ground bounce."""
    u = (np.arange(w) + 0.5) / w; v = (np.arange(h) + 0.5) / h
    U, V = np.meshgrid(u, v)
    el = (0.5 - V) * math.pi          # elevation
    az = (U - 0.5) * 2 * math.pi      # azimuth; u=0.5 is -Z in the usual equirect convention
    zen = np.array([0.018, 0.034, 0.085])
    hor = np.array([0.06, 0.075, 0.13])
    t = np.clip(np.sin(np.maximum(el, 0)), 0, 1) ** 0.5
    col = hor[None, None] * (1 - t[..., None]) + zen[None, None] * t[..., None]
    glow = np.exp(-(np.abs(np.angle(np.exp(1j * az))) / 0.9) ** 2) * np.exp(-np.maximum(el, 0) / 0.12)
    col += glow[..., None] * np.array([0.05, 0.03, 0.03])
    nz = spectral_rect(h, w, 2.6, seed=51, fmin=3)
    cloud = np.clip(nz * 0.5 - 0.1, 0, 1) * np.clip(el / 0.5, 0, 1)
    col *= (1 - 0.25 * cloud[..., None])
    ground = np.array([0.01, 0.012, 0.016])
    col = np.where((el < 0)[..., None], ground, col)
    return col.astype(np.float32)


def write_all(out):
    os.makedirs(out, exist_ok=True)
    imgs = {}

    def reg(name, f, nc=False):
        imgs[name] = {"file": f, "wrap_s": "repeat", "wrap_t": "repeat"}
        if nc:
            imgs[name]["color_space"] = "Non-Color"

    def set_maps(path):
        n, r, a = stone_micro()
        Image.fromarray(enc_normal(n)).save(path("stone_n.png")); save_gray(path("stone_r.png"), r); save_gray(path("stone_a.png"), a)
        n, a = brick_micro()
        Image.fromarray(enc_normal(n)).save(path("brick_n.png")); save_gray(path("brick_a.png"), a)
        n, a = mortar()
        Image.fromarray(enc_normal(n)).save(path("mortar_n.png")); save_rgb(path("mortar_a.png"), a)
        n, a, r = iron_paint()
        Image.fromarray(enc_normal(n)).save(path("iron_n.png")); save_rgb(path("iron_a.png"), a); save_gray(path("iron_r.png"), r)
        save_hdr(path("sky.hdr"), sky())
    cached(out, ["stone_n.png", "stone_r.png", "stone_a.png", "brick_n.png", "brick_a.png", "mortar_n.png", "mortar_a.png",
                 "iron_n.png", "iron_a.png", "iron_r.png", "sky.hdr"], set_maps)

    def wood_maps(path):
        n, a, r = wood()
        Image.fromarray(enc_normal(n)).save(path("wood_n.png")); save_rgb(path("wood_a.png"), a); save_gray(path("wood_r.png"), r)
    cached(out, ["wood_n.png", "wood_a.png", "wood_r.png"], wood_maps)
    for nm in ("stone_n", "brick_n", "mortar_n", "wood_n", "iron_n"):
        reg(nm, f"tex/{nm}.png", True)
    for nm in ("stone_r", "stone_a", "brick_a", "wood_r", "iron_r"):
        reg(nm, f"tex/{nm}.png", True)
    for nm in ("mortar_a", "wood_a", "iron_a"):
        reg(nm, f"tex/{nm}.png")
    imgs["sky"] = {"file": "tex/sky.hdr"}
    return imgs


def write_robot(out):
    import robot as RB
    import moth as MO

    def maps(path):
        a, r, m = RB.wear_texture(2048)
        save_rgb(path("pip_a.png"), a); save_gray(path("pip_r.png"), r); save_gray(path("pip_m.png"), m)
        save_rgb(path("moth_wing.png"), MO.wing_texture(512))
    os.makedirs(out, exist_ok=True)
    cached(out, ["pip_a.png", "pip_r.png", "pip_m.png", "moth_wing.png"], maps)
    imgs = {"pip_a": {"file": "tex/pip_a.png"}, "pip_r": {"file": "tex/pip_r.png", "color_space": "Non-Color"},
            "pip_m": {"file": "tex/pip_m.png", "color_space": "Non-Color"},
            "moth_wing": {"file": "tex/moth_wing.png"}}
    return imgs
