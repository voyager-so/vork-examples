"""Procedural watchmaking finishes as tangent-space normal maps (seamless tiles, 8-bit PNG, Non-Color).

perlage: overlapping circular graining (each spot of concentric grooves, laid row by row so later spots overlap).
cotes:   Cotes de Geneve, parallel bands each brushed by a large circular tool (arcs) and slightly crowned."""
import math, os
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'generated', 'tex')


def _save(name, n):
    os.makedirs(OUT, exist_ok=True)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    img = np.clip((n * 0.5 + 0.5) * 255 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(img).save(os.path.join(OUT, name))
    return 'tex/' + name


def perlage(px=2048, spots=13, groove=6.0, strength=0.03, crown=0.03):
    """Tile of spots x spots overlapping disks. Returns relative path."""
    u = (np.arange(px) + 0.5) / px
    U, V = np.meshgrid(u, u)        # V down the image (= +v in UV space)
    s = 1.0 / spots; r = 0.78 * s
    gx = np.zeros((px, px)); gy = np.zeros((px, px))
    rng = np.random.default_rng(7)
    rows = 16
    order = [(j, i) for j in range(rows) for i in range(spots)]   # periodic copies below handle the wrap
    order = [order[k] for k in np.random.default_rng(11).permutation(len(order))]   # hand-laid: no row banding
    for (j, i) in order:              # row by row: later spots overlap earlier ones
        cx = (i + 0.5 * (j % 2)) * s; cy = j / rows
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                dx = U - (cx + ox); dy = V - (cy + oy)
                rho = np.hypot(dx, dy)
                m = rho < r
                if not m.any():
                    continue
                ph = rng.uniform(0, 2 * math.pi)
                # height: concentric grooves plus a shallow crown; gradient along the radius
                k = 2 * math.pi * groove / r
                dh = -strength * np.sin(k * rho + ph) - crown * (rho / r)
                ux = dx / np.maximum(rho, 1e-6); uy = dy / np.maximum(rho, 1e-6)
                gx = np.where(m, dh * ux, gx); gy = np.where(m, dh * uy, gy)
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    return _save('perlage.png', n)


def cotes(px=1024, bands=4, arcs=26.0, strength=0.02, crown=0.16, tool=2.2):
    """Bands along U; arcs from a circular tool of radius `tool` band widths centred below each band."""
    u = (np.arange(px) + 0.5) / px
    U, V = np.meshgrid(u, u)
    w = 1.0 / bands
    k = np.floor(U / w); uc = (k + 0.5) * w
    # arc grooves: distance from a tool centre far along -V (periodic in V by construction of the tile)
    R = tool * w
    du = U - uc
    rho = np.hypot(du, (V % 1.0) + R)          # tool centred at v = -R below the tile
    g = -strength * np.sin(2 * math.pi * arcs * rho / (R + 1.0)) * 1.0
    gxa = g * du / rho; gya = g * ((V % 1.0) + R) / rho
    # crown across each band
    t = (U - k * w) / w
    gxc = crown * (2 * t - 1) * 0.5
    n = np.stack([-(gxa + gxc), -gya, np.ones_like(U)], -1)
    return _save('cotes.png', n)


def turned(px=2048, lines=160):
    """Lathe-turned brass as a roughness tile: tool marks run around the cylinder (constant along U), with
    irregular depth and spacing along V, plus a faint tarnish drift. Values are specular roughness (Non-Color)."""
    rng = np.random.default_rng(17)
    v = (np.arange(px) + 0.5) / px
    r = np.full(px, 0.15)
    for c in rng.uniform(0, 1, lines):
        w = rng.uniform(0.6, 2.2) / px
        a = rng.choice([-1, 1]) * rng.uniform(0.01, 0.06)
        d = (v - c + 0.5) % 1.0 - 0.5
        r += a * np.exp(-(d / w) ** 2)
    r += 0.02 * np.sin(2 * math.pi * (v * 3 + rng.uniform()))
    img = np.clip(np.tile(r[:, None], (1, 64)), 0.05, 0.4)
    os.makedirs(OUT, exist_ok=True)
    Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)).save(os.path.join(OUT, 'turned.png'))
    return 'tex/turned.png'


if __name__ == '__main__':
    print(perlage(), cotes(), turned())
