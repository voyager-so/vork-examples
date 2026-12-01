#!/usr/bin/env python3
"""Prepare wet asphalt and draw the labels, circuit boards, awnings and windows."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from paths import ASSETS as A, FONTS, TEXTURES as TEX

ANTON = str(FONTS / 'Anton-Regular.ttf')


def lin2srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def srgb8(c):
    return tuple(int(round(v * 255)) for v in lin2srgb(c))


def blur_noise(h, w, sigma, seed):
    r = np.random.default_rng(seed).random((h, w)).astype(np.float32)
    im = Image.fromarray((r * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
    a = np.asarray(im, np.float32) / 255
    return (a - a.min()) / (a.max() - a.min() + 1e-6)


# --- wet asphalt: darker albedo, glossier roughness -------------------------------------------
diff = np.asarray(Image.open(A / 'asphalt_02/asphalt_02_diff_2k.jpg'), np.float32) / 255
Image.fromarray((np.clip(diff * 0.62, 0, 1) * 255).astype(np.uint8)).save(TEX / 'asphalt_wet_diff.jpg', quality=92)
rough = np.asarray(Image.open(A / 'asphalt_02/asphalt_02_rough_2k.jpg'), np.float32) / 255
rough = 0.10 + 0.32 * rough ** 1.6
Image.fromarray((rough * 255).astype(np.uint8)).save(TEX / 'asphalt_wet_rough.png')

# --- puddle coverage mask (one non-tiling sheet over the near road) --------------------------
H, W = 3072, 1024
n = 0.55 * blur_noise(H // 4, W // 4, 18, 1) + 0.30 * blur_noise(H // 4, W // 4, 6, 2) + 0.15 * blur_noise(H // 4, W // 4, 2, 3)
n = np.asarray(Image.fromarray((n * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255
mask = np.clip((n - 0.50) / 0.07, 0, 1)
Image.fromarray((mask * 255).astype(np.uint8)).save(TEX / 'puddle_mask.png')

STRIPE = (0.95, 0.30, 0.02)


def font(path, size):
    return ImageFont.truetype(path, size)


def grime(im, strength=1.0):
    a = np.asarray(im, np.float32) / 255
    h, w = a.shape[:2]
    yy = np.linspace(0, 1, h)[:, None]
    dust = np.clip((yy - 0.55) / 0.45, 0, 1) ** 1.5
    n = blur_noise(h // 8, w // 8, 3, 11)
    n = np.asarray(Image.fromarray((n * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32) / 255
    streak = blur_noise(h // 16, w, 0.8, 12)
    streak = np.asarray(Image.fromarray((streak * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32) / 255
    d = strength * (0.55 * dust * (0.5 + n) + 0.10 * (streak > 0.62))
    dirt = np.array([0.36, 0.31, 0.26])
    a = a * (1 - 0.6 * d[..., None]) + dirt * 0.6 * d[..., None] * 0.5
    im.paste(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)))


def door_inner(path, w=1024, h=1792):
    im = Image.new('RGB', (w, h), srgb8((0.10, 0.11, 0.12)))
    d = ImageDraw.Draw(im)
    for y in range(80, h, 220):
        d.rectangle([60, y, w - 60, y + 150], outline=srgb8((0.05, 0.05, 0.06)), width=8)
    d.rectangle([140, 560, w - 140, 980], fill=srgb8((0.9, 0.7, 0.02)))
    d.text((180, 590), 'CAUTION', font=font(ANTON, 150), fill=srgb8((0.01, 0.01, 0.01)))
    d.text((180, 790), 'ESD SENSITIVE CARGO', font=font(ANTON, 72), fill=srgb8((0.01, 0.01, 0.01)))
    d.text((180, 1150), 'DO NOT DOWNLOAD MORE RAM', font=font(ANTON, 58), fill=srgb8((0.7, 0.7, 0.7)))
    grime(im)
    im.save(path, quality=93)


door_inner(TEX / 'door_inner.jpg')


def crate_label(path, w=1024, h=512):
    im = Image.new('RGB', (w, h), srgb8((0.012, 0.012, 0.014)))
    d = ImageDraw.Draw(im)
    d.rectangle([30, 30, w - 30, h - 30], outline=srgb8(STRIPE), width=10)
    d.text((70, 60), 'DDR5-6400', font=font(ANTON, 150), fill=srgb8((0.9, 0.9, 0.9)))
    d.text((70, 260), '32 x 64 GB  •  FRAGILE', font=font(ANTON, 80), fill=srgb8(STRIPE))
    d.text((70, 370), 'ANTI-STATIC  /  THIS SIDE UP', font=font(ANTON, 54), fill=srgb8((0.6, 0.6, 0.6)))
    im.save(path, quality=93)


crate_label(TEX / 'crate_label.jpg')


# window glow pattern for building interiors: warm cells with variation
def windows(path, w=512, h=512):
    # Keep the original sequence of lit windows.
    rng = np.random.default_rng(7)
    rng.bit_generator.advance(86)
    im = Image.new('RGB', (w, h), (0, 0, 0))
    d = ImageDraw.Draw(im)
    for i in range(4):
        for j in range(4):
            if rng.random() < 0.45:
                c = rng.choice([(255, 196, 120), (255, 170, 90), (220, 230, 255), (255, 120, 200)])
                k = 0.4 + 0.6 * rng.random()
                d.rectangle([i * 128 + 8, j * 128 + 8, i * 128 + 120, j * 128 + 120], fill=tuple(int(v * k) for v in c))
    im = im.filter(ImageFilter.GaussianBlur(6))
    im.save(path)


windows(TEX / 'windows_glow.png')

def awning(path, col, w=512, h=256):
    im = Image.new('RGB', (w, h), srgb8((0.85, 0.82, 0.76)))
    d = ImageDraw.Draw(im)
    for i in range(0, w, 64):
        d.rectangle([i, 0, i + 31, h], fill=srgb8(col))
    grime(im, 0.6)
    im.save(path, quality=92)


for nm, c in {'teal': (0.0, 0.35, 0.35), 'pink': (0.8, 0.12, 0.3), 'orange': (0.9, 0.35, 0.05)}.items():
    awning(TEX / f'awning_{nm}.jpg', c)
# ---------------------------------------------------------------- DDR5 DIMM maps (PCB face, metalness, roughness, chip tops)
DW_MM, DH_MM = 133.35, 31.25
PX = 16                                   # pixels per mm
W_, H_ = int(DW_MM * PX), int(DH_MM * PX)
NOTCH_MM = 62.0                           # key notch centre from the left edge (front view)


def mm(x): return int(round(x * PX))


def dimm_maps():
    col = Image.new('RGB', (W_, H_), srgb8((0.012, 0.11, 0.035)))
    met = Image.new('L', (W_, H_), 0)
    rgh = Image.new('L', (W_, H_), int(0.28 * 255))
    d, dm, dr = ImageDraw.Draw(col), ImageDraw.Draw(met), ImageDraw.Draw(rgh)
    r = np.random.default_rng(5)
    trace = srgb8((0.02, 0.17, 0.05))
    # copper traces under the solder mask: lighter green lines and vias
    for _ in range(420):
        x, y = r.uniform(2, DW_MM - 2), r.uniform(4.5, DH_MM - 2)
        L = r.uniform(2, 14)
        if r.random() < 0.5:
            d.line([mm(x), mm(y), mm(min(DW_MM - 1, x + L)), mm(y)], fill=trace, width=3)
        else:
            d.line([mm(x), mm(y), mm(x), mm(max(4.2, y - L))], fill=trace, width=3)
    for _ in range(260):
        x, y = r.uniform(2, DW_MM - 2), r.uniform(4.5, DH_MM - 2)
        d.ellipse([mm(x) - 4, mm(y) - 4, mm(x) + 4, mm(y) + 4], fill=srgb8((0.55, 0.42, 0.18)))
        dm.ellipse([mm(x) - 4, mm(y) - 4, mm(x) + 4, mm(y) + 4], fill=255)
        d.ellipse([mm(x) - 1, mm(y) - 1, mm(x) + 1, mm(y) + 1], fill=(10, 10, 10))
    # gold edge fingers along the bottom, skipping the key notch
    pitch, pw, ph = 0.85, 0.60, 3.0
    x = 3.0
    while x < DW_MM - 3.0:
        if abs(x - NOTCH_MM) > 1.4:
            box_ = [mm(x), H_ - mm(ph) - mm(0.6), mm(x + pw), H_ - 1]
            d.rectangle(box_, fill=srgb8((1.0, 0.70, 0.28))); dm.rectangle(box_, fill=255); dr.rectangle(box_, fill=int(0.18 * 255))
        x += pitch
    # silkscreen: white text, outlines for chips and parts, rating label
    silk = srgb8((0.92, 0.92, 0.88))
    f_small = ImageFont.truetype(ANTON, mm(1.6)); f_mid = ImageFont.truetype(ANTON, mm(2.2))
    for i in range(8):
        cx = 8.0 + i * 15.6 + (3.0 if i >= 4 else 0)
        d.rectangle([mm(cx - 0.6), mm(10.0), mm(cx + 11.1), mm(22.4)], outline=silk, width=2)
        d.text((mm(cx), mm(23.0)), f'U{i + 1}', font=f_small, fill=silk)
    d.text((mm(4.0), mm(4.6)), 'D5-6400  1Rx8  PC5-51200U', font=f_mid, fill=silk)
    d.text((mm(78.0), mm(4.6)), 'RAMGUARD  REV 1.1  ESD SAFE', font=f_mid, fill=silk)
    d.text((mm(100.0), mm(1.6)), 'MADE IN SOMEBODY ELSES FAB', font=f_small, fill=silk)
    # tiny passives as paint
    for _ in range(140):
        x, y = r.uniform(3, DW_MM - 3), r.choice([r.uniform(7.2, 9.2), r.uniform(24.6, 26.4)])
        d.rectangle([mm(x), mm(y), mm(x + 1.0), mm(y + 0.5)], fill=srgb8((0.12, 0.10, 0.08)))
        d.rectangle([mm(x), mm(y), mm(x + 0.22), mm(y + 0.5)], fill=srgb8((0.75, 0.75, 0.75)))
        d.rectangle([mm(x + 0.78), mm(y), mm(x + 1.0), mm(y + 0.5)], fill=srgb8((0.75, 0.75, 0.75)))
    col.save(TEX / 'dimm_pcb.png'); met.save(TEX / 'dimm_metal.png'); rgh.save(TEX / 'dimm_rough.png')
    # chip top: matte black package with laser-marked text
    c = Image.new('RGB', (512, 512), srgb8((0.018, 0.018, 0.02)))
    cd = ImageDraw.Draw(c)
    cd.ellipse([30, 30, 70, 70], outline=srgb8((0.09, 0.09, 0.1)), width=6)
    fm = ImageFont.truetype(ANTON, 70); fs = ImageFont.truetype(ANTON, 52)
    for k, (t, f) in enumerate([('RAMGRD', fm), ('D5 16Gb', fs), ('K4R8-XC', fs), ('2647 TW', fs)]):
        cd.text((60, 110 + k * 92), t, font=f, fill=srgb8((0.55, 0.55, 0.56)))
    c.save(TEX / 'chip_top.png')
    # heat-spreader sticker (used on a few modules)
    s = Image.new('RGB', (1024, 256), srgb8((0.9, 0.9, 0.88)))
    sd = ImageDraw.Draw(s)
    sd.text((24, 18), 'RAMGUARD  DDR5  32GB', font=ImageFont.truetype(ANTON, 72), fill=srgb8((0.02, 0.02, 0.02)))
    sd.text((24, 120), '6400 MT/s  CL32  1.35V   SN 0xDEADBEEF', font=ImageFont.truetype(ANTON, 44), fill=srgb8((0.2, 0.2, 0.2)))
    for i in range(70):
        w = int(r.integers(2, 7)); x = 640 + i * 5
        if x < 1000: sd.rectangle([x, 190, x + w // 2, 245], fill=(0, 0, 0))
    s.save(TEX / 'dimm_sticker.png')


dimm_maps()
print('dimm maps written')
