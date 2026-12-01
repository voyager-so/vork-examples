#!/usr/bin/env python3
"""Weather the truck paint and generate stucco tints and tyre tread."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from paths import ASSETS as A, FONTS, TEXTURES as TEX

ANTON = str(FONTS / 'Anton-Regular.ttf')
rng = np.random.default_rng(7)


def lin2srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def srgb8(c):
    return tuple(int(round(x * 255)) for x in lin2srgb(c))


def noise(h, w, scale, seed):
    r = np.random.default_rng(seed).random((max(2, h // scale), max(2, w // scale)))
    im = Image.fromarray((r * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(im, np.float32) / 255


def fbm(h, w, seed, octaves=(256, 64, 16, 4), amps=(0.5, 0.25, 0.15, 0.1)):
    return sum(a * noise(h, w, s, seed + i) for i, (s, a) in enumerate(zip(octaves, amps)))


def tiled(path, w, h, tile_px, mode='RGB'):
    src = Image.open(path).convert(mode).resize((tile_px, tile_px), Image.LANCZOS)
    out = Image.new(mode, (w, h))
    for y in range(0, h, tile_px):
        for x in range(0, w, tile_px):
            out.paste(src, (x, y))
    return out


BODY = (0.006, 0.034, 0.040)
STRIPE = (0.95, 0.30, 0.02)
CREAM = (0.80, 0.78, 0.72)


def weather(col, rough, h, w, seed, road=True):
    """Road spray low down, rain streaks from the roof, chips and scratches. col: float sRGB HxWx3, rough: HxW."""
    yy = np.linspace(0, 1, h)[:, None]
    n = fbm(h, w, seed)
    spray = (np.clip((yy - 0.62) / 0.38, 0, 1) ** 1.6) * (0.6 + 0.8 * n) if road else 0 * yy
    streak = noise(h // 6, w, 1, seed + 5)
    streak = np.asarray(Image.fromarray((streak * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32) / 255
    streak = np.clip((streak - 0.55) * 3, 0, 1) * np.clip(1.1 - yy * 1.3, 0, 1) * 0.35
    dirt = np.array([0.30, 0.26, 0.21])
    d = np.clip(spray * 0.75 + streak, 0, 1)[..., None]
    col = col * (1 - d) + dirt * d
    # fine scratches: short bright strokes
    sc = Image.new('L', (w, h), 0); dr = ImageDraw.Draw(sc)
    for _ in range(int(w * h / 9000)):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        a = rng.normal(0.1, 0.5); L = rng.uniform(6, 60)
        dr.line([x, y, x + L * np.cos(a), y + L * np.sin(a)], fill=int(rng.uniform(60, 200)), width=1)
    sc = np.asarray(sc.filter(ImageFilter.GaussianBlur(0.6)), np.float32)[..., None] / 255
    col = col * (1 - 0.35 * sc) + 0.55 * sc * 0.35
    rough = np.clip(rough + 0.35 * d[..., 0] + 0.2 * sc[..., 0], 0, 1)
    return col, rough


def side_panel(w=4096, h=1856, out='livery_body'):
    im = Image.new('RGB', (w, h), srgb8(BODY)); d = ImageDraw.Draw(im)
    f = lambda s: ImageFont.truetype(ANTON, int(s))
    d.rectangle([0, int(h * 0.71), w, int(h * 0.79)], fill=srgb8(STRIPE))
    d.rectangle([0, int(h * 0.80), w, int(h * 0.812)], fill=srgb8((0.0, 0.45, 0.55)))
    # logo: chip mark + word mark, centred in the rear two thirds of the panel (u=0 at the rear)
    x0, y0, s = int(w * 0.16), int(h * 0.17), int(h * 0.20)
    c = srgb8(CREAM); lw = max(4, s // 14)
    d.rectangle([x0, y0, x0 + s, y0 + s], outline=c, width=lw)
    d.rectangle([x0 + s * 0.3, y0 + s * 0.3, x0 + s * 0.7, y0 + s * 0.7], fill=c)
    for i in range(5):
        t = x0 + s * (0.15 + 0.175 * i)
        d.line([t, y0 - s * 0.18, t, y0], fill=c, width=lw); d.line([t, y0 + s, t, y0 + s * 1.18], fill=c, width=lw)
        t = y0 + s * (0.15 + 0.175 * i)
        d.line([x0 - s * 0.18, t, x0, t], fill=c, width=lw); d.line([x0 + s, t, x0 + s * 1.18, t], fill=c, width=lw)
    d.text((x0 + s * 1.45, int(h * 0.10)), 'RAMGUARD', font=f(h * 0.21), fill=c)
    d.text((x0 + s * 1.5, int(h * 0.385)), 'ARMORED MEMORY LOGISTICS', font=f(h * 0.066), fill=srgb8(STRIPE))
    d.text((int(w * 0.70), int(h * 0.10)), 'DDR5', font=f(h * 0.25), fill=srgb8(STRIPE))
    d.text((int(w * 0.705), int(h * 0.43)), 'SECURE TRANSPORT', font=f(h * 0.05), fill=c)
    d.text((int(w * 0.04), int(h * 0.725)), 'UNIT RG-064', font=f(h * 0.05), fill=srgb8((0.02, 0.02, 0.02)))
    d.text((int(w * 0.80), int(h * 0.725)), 'USDOT 6400 3200', font=f(h * 0.045), fill=srgb8((0.02, 0.02, 0.02)))
    d.text((int(w * 0.04), int(h * 0.86)), 'THIS VEHICLE IS ARMORED  -  CREW CANNOT OPEN THE VAULT', font=f(h * 0.03), fill=srgb8((0.5, 0.5, 0.48)))
    col = np.asarray(im, np.float32) / 255
    # panel seams every ~1.24 m (panel is 4.95 m long) and rivet columns either side
    for u in (0.25, 0.5, 0.75):
        x = int(w * u)
        col[:, x - 3:x + 3] *= 0.35
        col[:, x - 2:x + 2, :] = col[:, x - 2:x + 2, :] * 0.6
    for v in (0.025, 0.975):
        for i in range(0, w, 48):
            yy = int(h * v); col[yy - 5:yy + 5, i + 18:i + 28] *= 0.55
    rough = np.asarray(tiled(A / 'acg_PaintedMetal002/PaintedMetal002_2K-JPG_Roughness.jpg', w, h, 820, 'L'), np.float32) / 255
    rough = 0.22 + 0.25 * rough
    col, rough = weather(col, rough, h, w, 21)
    Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8)).save(TEX / f'{out}_side.jpg', quality=93)
    Image.fromarray((np.clip(rough, 0, 1) * 255).astype(np.uint8)).save(TEX / f'{out}_rough.jpg', quality=93)
    tiled(A / 'acg_PaintedMetal002/PaintedMetal002_2K-JPG_NormalGL.jpg', 2048, 928, 410).save(TEX / 'paint_nrm.jpg', quality=92)


def door_outer(w=1024, h=1792):
    im = Image.new('RGB', (w, h), srgb8(BODY)); d = ImageDraw.Draw(im)
    f = lambda s: ImageFont.truetype(ANTON, int(s))
    d.rectangle([0, int(h * 0.71), w, int(h * 0.79)], fill=srgb8(STRIPE))
    d.text((80, 240), 'RAMGUARD', font=f(150), fill=srgb8(CREAM))
    d.text((80, 420), 'ARMORED', font=f(80), fill=srgb8(STRIPE))
    d.text((80, 1500), 'STAY BACK 50 FT', font=f(70), fill=srgb8(CREAM))
    # reflective chevron tape at the bottom (red/white)
    for i in range(-4, 12):
        x = i * 110
        d.polygon([(x, h), (x + 55, h), (x + 255, h - 200), (x + 200, h - 200)], fill=srgb8((0.6, 0.02, 0.02)) if i % 2 else srgb8((0.85, 0.85, 0.82)))
    col = np.asarray(im, np.float32) / 255
    rough = np.full((h, w), 0.3, np.float32)
    col, rough = weather(col, rough, h, w, 31)
    Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8)).save(TEX / 'door_outer.jpg', quality=93)


def plain_paint(w=1024, h=1024):
    col = np.ones((h, w, 3), np.float32) * np.array(lin2srgb(BODY), np.float32)
    rough = np.full((h, w), 0.3, np.float32)
    col, rough = weather(col, rough, h, w, 41, road=False)
    Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8)).save(TEX / 'paint_diff.jpg', quality=93)
    Image.fromarray((np.clip(rough, 0, 1) * 255).astype(np.uint8)).save(TEX / 'paint_rough.jpg', quality=93)


def stucco():
    src = np.asarray(Image.open(A / 'white_stucco/white_stucco_diff_2k.jpg').convert('RGB').resize((1024, 1024), Image.LANCZOS), np.float32) / 255
    lum = src.mean(2, keepdims=True)
    tints = {'pink': (0.95, 0.68, 0.70), 'mint': (0.70, 0.90, 0.80), 'peach': (0.98, 0.78, 0.62), 'cream': (0.95, 0.90, 0.78),
             'lilac': (0.80, 0.74, 0.92), 'aqua': (0.62, 0.86, 0.90)}
    for k, t in tints.items():
        out = np.clip(lum / lum.mean() * 0.78, 0, 1.2) * np.array(t)
        # water staining under ledges and toward the ground
        n = fbm(1024, 1024, hash(k) % 1000)
        out *= (0.82 + 0.25 * n[..., None])
        Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)).save(TEX / f'stucco_{k}.jpg', quality=90)


def tyre_tread(w=2048, h=256):
    """Tread normal map along the tyre circumference (u) and across the tread (v)."""
    u = np.linspace(0, 1, w, endpoint=False)[None, :]; v = np.linspace(0, 1, h)[:, None]
    blocks = 96
    ph = (u * blocks + 0.18 * np.sign(v - 0.5) * (np.abs(v - 0.5) * 2)) % 1.0
    groove = (np.abs(v - 0.5) < 0.03) | (np.abs(np.abs(v - 0.5) - 0.24) < 0.025)
    hgt = np.where((ph < 0.12) | groove, 0.0, 1.0).astype(np.float32)
    hgt = np.asarray(Image.fromarray((hgt * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255
    gx = np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1); gy = np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)
    n = np.stack([-gx * 2, -gy * 2, np.ones_like(hgt)], 2); n /= np.linalg.norm(n, axis=2, keepdims=True)
    Image.fromarray(((n * 0.5 + 0.5) * 255).astype(np.uint8)).save(TEX / 'tread_nrm.png')
    r = 0.55 + 0.3 * (1 - hgt)
    Image.fromarray((np.clip(r, 0, 1) * 255).astype(np.uint8)).save(TEX / 'tread_rough.png')


if __name__ == '__main__':
    side_panel(); door_outer(); plain_paint(); stucco(); tyre_tread()
    print('ok')
