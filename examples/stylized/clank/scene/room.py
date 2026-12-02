"""The set: a child's desk under a window at night. Moonlight comes through the window bars from the back right,
falls as a patch on the desk and shows as shafts in the room's dust. Everything on the desk is generated here:
a crayon drawing (the ground the toys act on), crayons, alphabet blocks, marbles, a stack of books, a pencil cup.

Stage frame: desk top y=0, the action around the origin, the wall at z=-0.45, cameras on the +Z side.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from mesh import Mesh, merge, T, S, Rx, Ry, Rz, rounded_box, sphere, tube, torus, revolve, box, grid_surface
from common import save_rgb, save_gray, save_normal, save_hdr, plain, TEX
import textures as TX
from noise import spectral, normal_from_height

WALL_Z = -0.45
WIN = (0.10, 0.74, 0.10, 0.84)            # window opening x0, x1, y0, y1
MOON_DIR = np.array([-0.52, -0.64, 0.57]); MOON_DIR = MOON_DIR / np.linalg.norm(MOON_DIR)   # direction the light travels
PAPER_Y = 0.0004                          # top of the drawing paper: the ground under the toys
PAPER = dict(center=(0.02, 0.0), size=(0.50, 0.36), yaw=0.14)


# ------------------------------------------------------------------ textures
def crayon_drawing(w=2048, h=1462, seed=4):
    """A child's crayon drawing on cream paper: a red robot and a yellow chick holding hands under a moon."""
    rng = np.random.default_rng(seed)
    paper = np.ones((h, w, 3)) * np.array([0.86, 0.84, 0.78])
    fib = spectral(2048, 1.2, seed=21, fmin=6)[:h, :w]
    paper *= (1 + 0.025 * fib[..., None])

    def layer(draw_fn, colour, wax=0.85, hatch_seed=0, angle=0.6):
        m = Image.new("L", (w, h), 0); d = ImageDraw.Draw(m); draw_fn(d)
        m = np.asarray(m.filter(ImageFilter.GaussianBlur(1.6)), float) / 255
        # crayon tooth: strokes along one direction with gaps where the wax skips the paper grain
        n = spectral(2048, 0.6, seed=30 + hatch_seed, fmin=18, aniso=(1.0, 9.0))
        n = np.asarray(Image.fromarray(((n * 40 + 128).clip(0, 255)).astype(np.uint8)).rotate(math.degrees(angle), resample=Image.BILINEAR), float)
        n = (n[:h, :w] - 128) / 40
        tooth = np.clip(0.72 + 0.5 * n + 0.25 * fib, 0, 1)
        a = (m * tooth * wax)[..., None]
        nonlocal paper
        paper = paper * (1 - a) + np.asarray(colour) * a

    def wob(pts, amp=5):
        return [(x + rng.normal(0, amp), y + rng.normal(0, amp)) for x, y in pts]

    def scribble_poly(d, pts, width=9):
        pts = wob(pts, 3)
        d.polygon(pts, fill=255)

    def line(d, pts, width=10):
        for k in range(2):
            d.line(wob(pts, 3), fill=255, width=width, joint="curve")

    cx = w * 0.42; gy = h * 0.74
    # ground scribble (green)
    layer(lambda d: [line(d, [(w * 0.08 + i * 37, gy + 46 + 22 * math.sin(i * 1.3)), (w * 0.08 + i * 37 + 60, gy + 20 + 22 * math.cos(i))], 16) for i in range(46)],
          (0.16, 0.42, 0.14), 0.8, 1, 0.2)
    # robot (red): legs, body, head, arms, antenna
    R = (0.72, 0.07, 0.05)
    bx0, bx1, by0, by1 = cx - 150, cx + 70, gy - 330, gy - 60
    layer(lambda d: (scribble_poly(d, [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)]),
                     scribble_poly(d, [(bx0 + 20, by1), (bx0 + 80, by1), (bx0 + 80, gy + 30), (bx0 + 20, gy + 30)]),
                     scribble_poly(d, [(bx1 - 80, by1), (bx1 - 20, by1), (bx1 - 20, gy + 30), (bx1 - 80, gy + 30)]),
                     line(d, [(bx0, by0 + 70), (bx0 - 90, by0 + 150), (bx0 - 110, by0 + 60)], 22),
                     line(d, [(bx1, by0 + 80), (bx1 + 120, by0 + 170)], 22)), R, 0.9, 2, 0.7)
    layer(lambda d: scribble_poly(d, [(bx0 + 10, by0 - 190), (bx1 - 10, by0 - 190), (bx1 - 10, by0 - 25), (bx0 + 10, by0 - 25)]),
          (0.8, 0.72, 0.5), 0.85, 3, -0.4)
    layer(lambda d: (line(d, [(bx0 + 10, by0 - 190), (bx1 - 10, by0 - 190), (bx1 - 10, by0 - 25), (bx0 + 10, by0 - 25), (bx0 + 10, by0 - 190)], 9),
                     d.ellipse([bx0 + 40, by0 - 160, bx0 + 100, by0 - 100], outline=255, width=10),
                     d.ellipse([bx1 - 100, by0 - 160, bx1 - 40, by0 - 100], outline=255, width=10),
                     d.ellipse([bx0 + 62, by0 - 138, bx0 + 84, by0 - 116], fill=255),
                     d.ellipse([bx1 - 78, by0 - 138, bx1 - 56, by0 - 116], fill=255),
                     line(d, [(bx0 + 60, by0 - 62), (bx1 - 60, by0 - 62)], 9),
                     line(d, [(cx - 40, by0 - 190), (cx - 30, by0 - 270)], 8),
                     d.ellipse([bx0 + 55, by0 + 60, bx1 - 55, by0 + 170], outline=255, width=9)), (0.08, 0.07, 0.09), 0.9, 4, 0.3)
    layer(lambda d: d.ellipse([cx - 52, by0 - 300, cx - 8, by0 - 256], fill=255), (0.85, 0.2, 0.05), 0.95, 5, 0.9)
    # chick (yellow) with orange beak and feet
    kx = cx + 330; ky = gy - 70
    layer(lambda d: (d.ellipse([kx - 95, ky - 120, kx + 95, ky + 50], fill=255), d.ellipse([kx - 10, ky - 230, kx + 120, ky - 100], fill=255)),
          (0.9, 0.68, 0.06), 0.9, 6, 1.0)
    layer(lambda d: (d.polygon(wob([(kx + 112, ky - 175), (kx + 180, ky - 158), (kx + 112, ky - 138)], 3), fill=255),
                     line(d, [(kx - 30, ky + 48), (kx - 34, ky + 100), (kx - 5, ky + 104)], 10),
                     line(d, [(kx + 30, ky + 48), (kx + 28, ky + 100), (kx + 58, ky + 104)], 10)), (0.85, 0.32, 0.03), 0.9, 7, 0.1)
    layer(lambda d: (d.ellipse([kx + 60, ky - 190, kx + 82, ky - 168], fill=255),
                     line(d, [(kx - 60, ky - 60), (kx - 10, ky - 20), (kx + 30, ky - 62)], 8)), (0.08, 0.07, 0.09), 0.9, 8, 0.5)
    # a heart between them, a moon and stars, the child's wobbly letters
    hx, hy = cx + 150, by0 - 20

    def heart(d):
        pts = [(hx + 16 * math.sin(t) ** 3 * 4.2, hy - (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)) * 4.2)
               for t in np.linspace(0, 2 * math.pi, 40)]
        d.polygon(wob(pts, 2), fill=255)
    layer(heart, (0.85, 0.12, 0.22), 0.9, 9, 0.8)
    layer(lambda d: (d.ellipse([w * 0.8, h * 0.1, w * 0.8 + 190, h * 0.1 + 190], fill=255),), (0.92, 0.78, 0.2), 0.8, 10, 0.4)
    layer(lambda d: (d.ellipse([w * 0.8 + 60, h * 0.1 - 20, w * 0.8 + 240, h * 0.1 + 160], fill=255),), (0.86, 0.84, 0.78), 1.0, 11, 0.4)

    def stars(d):
        for sx_, sy_ in ((0.12, 0.14), (0.3, 0.09), (0.55, 0.16), (0.68, 0.07), (0.2, 0.3)):
            px_, py_ = w * sx_, h * sy_
            for a in range(4):
                an = a * math.pi / 4
                line(d, [(px_ - 34 * math.cos(an), py_ - 34 * math.sin(an)), (px_ + 34 * math.cos(an), py_ + 34 * math.sin(an))], 7)
    layer(stars, (0.15, 0.25, 0.7), 0.85, 12, 0.0)
    return np.clip(paper, 0, 1)


def letter_block(ch, colour, n=256):
    """Alphabet-block face: cream field, coloured border and a fat letter drawn from strokes."""
    im = Image.new("RGB", (n, n), (214, 190, 140)); d = ImageDraw.Draw(im)
    c = tuple(int(255 * (x ** (1 / 2.2))) for x in colour)
    d.rectangle([14, 14, n - 15, n - 15], outline=c, width=12)
    S_ = {"C": [[(176, 86), (150, 66), (112, 62), (80, 84), (70, 128), (80, 172), (112, 194), (150, 190), (176, 170)]],
          "P": [[(88, 196), (88, 62), (140, 62), (170, 78), (176, 104), (166, 128), (140, 140), (88, 140)]],
          "A": [[(70, 196), (128, 60), (186, 196)], [(92, 150), (164, 150)]],
          "star": [[(128 + 70 * math.sin(a * 4 * math.pi / 5), 132 - 70 * math.cos(a * 4 * math.pi / 5)) for a in range(6)]]}[ch]
    for st in S_:
        d.line(st, fill=c, width=24, joint="curve")
        for p in st:
            d.ellipse([p[0] - 12, p[1] - 12, p[0] + 12, p[1] + 12], fill=c)
    a = (np.asarray(im.filter(ImageFilter.GaussianBlur(0.8)), float) / 255) ** 2.2
    return a


def night_sky(name="nightsky", w=2048, h=1024):
    """Night sky: deep blue falling to a paler horizon glow, a soft moon halo round the moon's direction."""
    u = (np.arange(w) + 0.5) / w; v = (np.arange(h) + 0.5) / h
    U, V = np.meshgrid(u, v)
    el = (0.5 - V) * math.pi; az = (U - 0.5) * 2 * math.pi
    d = np.stack([np.cos(el) * np.sin(az), np.sin(el), -np.cos(el) * np.cos(az)], -1)
    t = np.clip(np.sin(np.maximum(el, 0)), 0, 1) ** 0.5
    col = np.array([0.05, 0.075, 0.13])[None, None] * (1 - t[..., None]) + np.array([0.012, 0.02, 0.05])[None, None] * t[..., None]
    col = np.where((el < 0)[..., None], np.array([0.006, 0.008, 0.012])[None, None] + 0 * col, col)
    c = np.clip(d @ (-MOON_DIR), -1, 1); ang = np.arccos(c)
    col = col + (np.exp(-(ang / 0.16) ** 2) * 0.25 + np.exp(-(ang / 0.5) ** 2) * 0.05)[..., None] * np.array([0.6, 0.72, 1.0])
    col = col + (ang < 0.03)[..., None] * np.array([9.0, 10.0, 12.0])
    return save_hdr(name, col.astype(np.float32))


# ------------------------------------------------------------------ set
def wall_with_window(sc):
    x0, x1, y0, y1 = WIN
    X0, X1, Y0, Y1 = -1.6, 1.6, -0.9, 1.7
    th = 0.06
    def slab(ax0, ax1, ay0, ay1):
        b = box((ax1 - ax0, ay1 - ay0, th)).xf(T((ax0 + ax1) / 2, (ay0 + ay1) / 2, WALL_Z - th / 2))
        b.uv = (np.c_[b.p[:, 0], -b.p[:, 1]] * 2.4).astype(np.float32)
        return b
    wall = merge([slab(X0, x0, Y0, Y1), slab(x1, X1, Y0, Y1), slab(x0, x1, Y0, y0), slab(x0, x1, y1, Y1)])
    wp = TX.wallpaper(1024, a=(0.3, 0.36, 0.42), b=(0.22, 0.3, 0.38)) * 0.8
    sc.image("wallpaper", save_rgb("wallpaper", wp), True)
    sc.mat("wall", {"base_color": {"image": "wallpaper"}, "specular_roughness": 0.85})
    sc.mesh("wall", wall, "wall")
    # painted wooden frame, sill and glazing bars
    sc.mat("framepaint", {"base_color": [0.72, 0.7, 0.64], "specular_roughness": 0.35, "coat_weight": 0.5, "coat_roughness": 0.15})
    fw, fd = 0.035, 0.05
    fr = []
    zc = WALL_Z - 0.01
    fr.append(rounded_box((x1 - x0 + 2 * fw, fw, fd), 0.004, seg=3).xf(T((x0 + x1) / 2, y1 + fw / 2 - 0.004, zc)))
    fr.append(rounded_box((x1 - x0 + 2 * fw, fw, fd), 0.004, seg=3).xf(T((x0 + x1) / 2, y0 - fw / 2 + 0.004, zc)))
    for x in (x0 - fw / 2 + 0.004, x1 + fw / 2 - 0.004):
        fr.append(rounded_box((fw, y1 - y0 + 2 * fw, fd), 0.004, seg=3).xf(T(x, (y0 + y1) / 2, zc)))
    bw = 0.02
    fr.append(rounded_box((bw, y1 - y0, 0.03), 0.004, seg=3).xf(T((x0 + x1) / 2, (y0 + y1) / 2, zc - 0.012)))
    for k in (1, 2):
        fr.append(rounded_box((x1 - x0, bw, 0.03), 0.004, seg=3).xf(T((x0 + x1) / 2, y0 + (y1 - y0) * k / 3, zc - 0.012)))
    fr.append(rounded_box((x1 - x0 + 0.14, 0.022, 0.1), 0.006, seg=4).xf(T((x0 + x1) / 2, y0 - 0.011, WALL_Z + 0.03)))
    sc.mesh("winframe", merge(fr), "framepaint")
    # a sheer curtain drawn to the left edge of the window, glowing where the moon comes through it
    wn = 1024
    weave = 0.5 + 0.5 * np.sin(np.arange(wn) * 2 * math.pi / 4)[None, :] * np.ones((wn, 1))
    cloth = np.clip(0.8 + 0.06 * weave + 0.03 * spectral(wn, 1.5, seed=17, fmin=3), 0, 1)
    sc.image("sheer", save_rgb("sheer", cloth[..., None] * np.array([0.8, 0.82, 0.84])), True)
    sc.mats["sheer"] = {"inputs": {"base_color": {"image": "sheer"}, "subsurface_color": {"image": "sheer"}, "subsurface_weight": 1.0,
                                   "geometry_thin_walled": True, "subsurface_scatter_anisotropy": 0.4, "specular_roughness": 0.6,
                                   "specular_weight": 0.4}}
    def curtain(xa, xb, seedph):
        def fn(U, V):
            x = xa + (xb - xa) * U
            gather = 0.55 + 0.45 * V                       # folds deepen toward the hem
            z = WALL_Z + 0.075 + 0.018 * gather * np.sin(U * 2 * math.pi * 7 + seedph + 1.5 * np.sin(V * 2.0)) + 0.006 * np.sin(U * 31 + V * 5)
            y = (y1 + 0.1) - (y1 + 0.1 - 0.03) * V
            return np.stack([x, y, z], -1)
        m = grid_surface(fn, 220, 120)
        m.uv = (m.uv * np.array([14.0, 30.0])).astype(np.float32)
        return m
    sc.mesh("curtainL", curtain(x0 - 0.2, x0 + 0.1, 0.3), "sheer")
    sc.mesh("curtainR", curtain(x1 - 0.05, x1 + 0.22, 2.1), "sheer")
    rod = tube([[x0 - 0.3, y1 + 0.1, WALL_Z + 0.075], [x1 + 0.3, y1 + 0.1, WALL_Z + 0.075]], 0.008, segs=24)
    sc.mat("rodbrass", {"base_color": [0.6, 0.45, 0.22], "base_metalness": 1.0, "specular_roughness": 0.3})
    sc.mesh("rod", rod, "rodbrass")


def desk(sc):
    wa, wn, wr = TX.wood(2048, rings=30.0)
    sc.image("wood_a", save_rgb("wood_a", wa), True); sc.image("wood_n", save_normal("wood_n", wn), True)
    sc.image("wood_r", save_gray("wood_r", wr), True)
    sc.mat("wood", {"base_color": {"image": "wood_a"}, "geometry_normal": {"image": "wood_n"},
                    "specular_roughness": {"image": "wood_r"}, "coat_weight": 0.6, "coat_roughness": 0.16})
    top = rounded_box((1.7, 0.04, 0.9), 0.004, seg=3).xf(T(0.1, -0.02, -0.02))
    top.uv = (np.c_[top.p[:, 0], top.p[:, 2]] * 1.1).astype(np.float32)
    sc.mesh("desk", top, "wood")
    # the drawing
    cx, cz = PAPER["center"]; sx_, sz_ = PAPER["size"]
    sc.image("drawing", save_rgb("drawing", crayon_drawing()))
    sc.mat("paper", {"base_color": {"image": "drawing"}, "specular_roughness": 0.75, "specular_weight": 0.3})
    pm = box((sx_, PAPER_Y, sz_))
    pm.uv = np.c_[pm.p[:, 0] / sx_ + 0.5, pm.p[:, 2] / sz_ + 0.5].astype(np.float32)
    sc.mesh("paper", pm.xf(T(cx, PAPER_Y / 2, cz) @ Ry(PAPER["yaw"])), "paper")


def crayon(colour, L=0.088, r=0.0042):
    """A wax crayon lying along +X from the origin, resting on y=0: body, cone tip, paper wrap."""
    prof = [(0.0, 0.0), (r * 0.92, 0.0), (r, 0.0012), (r, L - 0.012), (r * 0.42, L - 0.001), (r * 0.3, L), (0.0, L)]
    body = revolve(prof, segs=32).xf(T(0, r, 0) @ Rz(-math.pi / 2))
    wrap = revolve([(r + 0.00025, 0.012), (r + 0.00025, L - 0.022)], segs=32).xf(T(0, r, 0) @ Rz(-math.pi / 2))
    return body, wrap


def props(sc):
    from common import wear_grime
    # crayons scattered at the edge of the drawing
    sc.mat("wrap", {"base_color": [0.75, 0.72, 0.64], "specular_roughness": 0.7})
    for k, (col, x, z, yaw) in enumerate((((0.7, 0.05, 0.04), -0.2, 0.11, 0.5), ((0.9, 0.62, 0.05), -0.13, 0.165, -0.25),
                                          ((0.1, 0.2, 0.62), 0.17, 0.14, 2.6), ((0.12, 0.4, 0.14), 0.3, -0.03, 1.2))):
        b, wr_ = crayon(col)
        sc.mat(f"wax{k}", {"base_color": list(col), "specular_roughness": 0.42, "subsurface_weight": 0.35,
                           "subsurface_color": list(col), "subsurface_radius": 0.002})
        M = T(x, PAPER_Y if k != 3 else 0.0, z) @ Ry(yaw)
        sc.mesh(f"crayon{k}", b.xf(M), f"wax{k}"); sc.mesh(f"crwrap{k}", wr_.xf(M), "wrap")
    # alphabet blocks, back left
    for nm, ch, col in (("bC", "C", (0.08, 0.18, 0.5)), ("bP", "P", (0.62, 0.07, 0.04)), ("bS", "star", (0.75, 0.5, 0.05))):
        sc.image(nm, save_rgb("block_" + nm, letter_block(ch, col)))
        sc.paint_mat(nm, nm, metal=(0.5, 0.36, 0.22), paint_rough=0.5, coat=0.15, wear_amount=1.0, metal_rough=0.7, grime_amount=0.0)
    def block(name, mat, M):
        b = rounded_box((0.045, 0.045, 0.045), 0.004, seg=6)
        p = b.p; a = np.abs(b.n)
        ax = a.argmax(1)
        uu = np.where(ax == 0, p[:, 2], p[:, 0]) / 0.045 + 0.5
        vv = np.where(ax == 1, p[:, 2], -p[:, 1]) / 0.045 + 0.5
        b.uv = np.clip(np.c_[uu, vv], 0, 1).astype(np.float32)
        sc.mesh(name, b.xf(M), mat, wear=(0.004, 0.0))
    block("blockC", "bC", T(-0.27, 0.0225, -0.2) @ Ry(0.5))
    block("blockP", "bP", T(-0.215, 0.0225, -0.235) @ Ry(-0.2))
    block("blockS", "bS", T(-0.245, 0.0675, -0.215) @ Ry(0.15))
    # marbles
    sc.mat("marble", {"transmission_weight": 1.0, "transmission_color": [0.5, 0.8, 0.95], "transmission_depth": 0.02,
                      "specular_roughness": 0.0, "specular_ior": 1.5})
    sc.mat("marble2", {"transmission_weight": 1.0, "transmission_color": [0.95, 0.7, 0.3], "transmission_depth": 0.02,
                       "specular_roughness": 0.0, "specular_ior": 1.5})
    sc.mesh("marble", sphere(0.011, 96, 48).xf(T(0.215, PAPER_Y + 0.011, 0.14)), "marble")
    sc.mesh("marbleb", sphere(0.008, 96, 48).xf(T(0.3, 0.008, 0.1)), "marble2")
    # a stack of books, back right, under the window
    sc.mat("pages", {"base_color": [0.78, 0.74, 0.62], "specular_roughness": 0.8})
    y = 0.0
    for k, (col, sz, yaw, dx) in enumerate((((0.1, 0.16, 0.3), (0.2, 0.032, 0.145), 0.12, 0.0), ((0.4, 0.07, 0.05), (0.185, 0.024, 0.13), -0.1, 0.008),
                                            ((0.12, 0.28, 0.2), (0.165, 0.02, 0.12), 0.28, -0.006))):
        sc.mat(f"cover{k}", {"base_color": list(col), "specular_roughness": 0.55, "coat_weight": 0.2, "coat_roughness": 0.3})
        M = T(0.56 + dx, y + sz[1] / 2, -0.27) @ Ry(yaw)
        cov = rounded_box(sz, 0.003, seg=3)
        pg = box((sz[0] - 0.006, sz[1] - 0.007, sz[2] - 0.004)).xf(T(0.004, 0, 0.003))
        sc.mesh(f"book{k}", cov.xf(M @ T(-0.003, 0, 0) @ S(1, 1, 1)), f"cover{k}")
        sc.mesh(f"pages{k}", pg.xf(M @ T(0.0005, 0, 0.0015)), "pages")
        y += sz[1]
    # pencil cup, back left of centre
    sc.mat("cupglaze", {"base_color": [0.12, 0.3, 0.36], "specular_roughness": 0.18, "coat_weight": 0.8, "coat_roughness": 0.05})
    cup = revolve([(0.0, 0.0), (0.034, 0.0), (0.036, 0.004), (0.038, 0.09), (0.0365, 0.092), (0.035, 0.09), (0.033, 0.006), (0.0, 0.006)], segs=64, sub=1)
    sc.mesh("cup", cup.xf(T(-0.1, 0, -0.3)), "cupglaze")
    sc.mat("pencilwood", {"base_color": [0.7, 0.5, 0.3], "specular_roughness": 0.6})
    sc.mat("graphite", {"base_color": [0.05, 0.05, 0.055], "specular_roughness": 0.35})
    rng = np.random.default_rng(3)
    for k, col in enumerate(((0.8, 0.55, 0.05), (0.6, 0.08, 0.05), (0.08, 0.3, 0.5), (0.8, 0.55, 0.05), (0.1, 0.35, 0.15))):
        sc.mat(f"pencil{k}", {"base_color": list(col), "specular_roughness": 0.3, "coat_weight": 0.5})
        L = 0.15 + 0.02 * rng.random()
        an = k * 2 * math.pi / 5 + 0.4; tilt = 0.16 + 0.05 * rng.random()
        M = T(-0.1 + 0.018 * math.cos(an), 0.008, -0.3 + 0.018 * math.sin(an)) @ Ry(-an) @ Rz(-tilt)
        sc.mesh(f"pencil{k}", revolve([(0.0, 0.0), (0.0036, 0.0), (0.0036, L - 0.016)], segs=6).xf(M), f"pencil{k}")
        sc.mesh(f"pwood{k}", revolve([(0.0036, L - 0.016), (0.0012, L - 0.004)], segs=24).xf(M), "pencilwood")
        sc.mesh(f"plead{k}", revolve([(0.0012, L - 0.004), (0.0, L)], segs=24).xf(M), "graphite")


def star_prism(R=0.02, r=0.0085, th=0.0006):
    """Five-point star cut from card, in the XY plane, centred at the origin."""
    pts = [((R if k % 2 == 0 else r) * math.sin(k * math.pi / 5), (R if k % 2 == 0 else r) * math.cos(k * math.pi / 5)) for k in range(10)]
    P = []; N = []; I = []
    for sgn in (1, -1):
        base = len(P); P.append((0, 0, sgn * th)); N.append((0, 0, sgn))
        for x, y in pts:
            P.append((x, y, sgn * th)); N.append((0, 0, sgn))
        for k in range(10):
            a, b = base + 1 + k, base + 1 + (k + 1) % 10
            I += [base, a, b] if sgn < 0 else [base, b, a]
    for k in range(10):
        (x0, y0), (x1, y1) = pts[k], pts[(k + 1) % 10]
        nx, ny = (y1 - y0), -(x1 - x0); l = math.hypot(nx, ny); nx /= l; ny /= l
        base = len(P)
        P += [(x0, y0, th), (x1, y1, th), (x1, y1, -th), (x0, y0, -th)]; N += [(-nx, -ny, 0)] * 4
        I += [base, base + 1, base + 2, base, base + 2, base + 3]
    return Mesh(np.array(P), np.array(N), np.zeros((len(P), 2)), np.array(I))


def room_shell(sc):
    """The rest of the room, so every camera looks at a wall: side walls, the far wall, ceiling, floor."""
    sh = [box((0.06, 2.6, 3.2)).xf(T(-1.05, 0.4, 0.55)), box((0.06, 2.6, 3.2)).xf(T(1.45, 0.4, 0.55)),
          box((2.6, 2.6, 0.06)).xf(T(0.2, 0.4, 1.75)), box((2.6, 0.06, 3.2)).xf(T(0.2, 1.7, 0.55)), box((2.6, 0.06, 3.2)).xf(T(0.2, -0.78, 0.55))]
    for b in sh:
        ax = np.abs(b.n).argmax(1)
        b.uv = (np.c_[np.where(ax == 0, b.p[:, 2], b.p[:, 0]), -b.p[:, 1]] * 2.4).astype(np.float32)
    sc.mesh("roomshell", merge(sh), "wall")


def dressing(sc):
    """More of the child: paper stars strung across the window, glow stars on the wall, a wooden train, a ball,
    a row of books with a bookend, an eraser and a sharpener by the drawing."""
    x0, x1, y0, y1 = WIN
    sc.mats["starpaper"] = {"inputs": {"base_color": [0.85, 0.7, 0.3], "subsurface_color": [0.95, 0.75, 0.3], "subsurface_weight": 0.8,
                                       "geometry_thin_walled": True, "specular_roughness": 0.7}}
    zs = WALL_Z + 0.05
    n = 24; xs = np.linspace(x0 - 0.06, x1 + 0.06, n); sag = 0.045 * (1 - ((xs - (x0 + x1) / 2) / ((x1 - x0) / 2 + 0.06)) ** 2)
    path = np.c_[xs, y1 - 0.05 - sag, np.full(n, zs)]
    sc.mat("string", {"base_color": [0.6, 0.55, 0.45], "specular_roughness": 0.8})
    sc.mesh("garland", tube(path, 0.0008, segs=8), "string")
    stars = []; rng = np.random.default_rng(8)
    for k in range(3, n - 2, 3):
        stars.append(star_prism(0.021 + 0.004 * rng.random()).xf(T(path[k, 0], path[k, 1] - 0.028, zs) @ Ry(rng.normal(0, 0.5)) @ Rz(rng.normal(0, 0.3))))
        stars.append(tube([path[k], [path[k, 0], path[k, 1] - 0.012, zs]], 0.0005, segs=6))
    sc.mesh("paperstars", merge(stars), "starpaper")
    sc.mat("glowstar", {"base_color": [0.6, 0.75, 0.45], "emission_luminance": 0.35, "emission_color": [0.55, 1.0, 0.5], "specular_roughness": 0.5})
    gs = []
    for k in range(11):
        gx = -0.85 + 0.9 * rng.random(); gy = 0.25 + 0.85 * rng.random()
        if gx > x0 - 0.26:
            continue
        gs.append(star_prism(0.012 + 0.008 * rng.random(), th=0.0004).xf(T(gx, gy, WALL_Z + 0.0008) @ Rz(rng.random() * 1.2)))
    sc.mesh("glowstars", merge(gs), "glowstar")
    # wooden train, back left
    sc.image("tr_red", plain("tr_red", (0.55, 0.07, 0.05))); sc.image("tr_green", plain("tr_green", (0.1, 0.33, 0.16)))
    sc.image("tr_blue", plain("tr_blue", (0.08, 0.2, 0.5))); sc.image("tr_yel", plain("tr_yel", (0.8, 0.55, 0.06)))
    for nm in ("tr_red", "tr_green", "tr_blue", "tr_yel"):
        sc.paint_mat(nm, nm, metal=(0.5, 0.36, 0.22), paint_rough=0.45, coat=0.25, wear_amount=1.0, metal_rough=0.7, grime_amount=0.0)
    TR = T(-0.36, 0, -0.13) @ Ry(0.95)
    def wheels(zs_, x=0.021, r=0.012):
        return merge([revolve([(0, 0), (r, 0), (r, 0.006), (r * 0.5, 0.0075), (0, 0.0075)], segs=40).xf(T(sx * x, r, z) @ Rz(-sx * math.pi / 2)) for z in zs_ for sx in (-1, 1)])
    sc.mesh("tr_eng", merge([rounded_box((0.036, 0.016, 0.085), 0.004, seg=4).xf(T(0, 0.02, 0)),
                             rounded_box((0.034, 0.04, 0.03), 0.005, seg=4).xf(T(0, 0.048, -0.026))]).xf(TR), "tr_red", wear=(0.004, 0.0))
    sc.mesh("tr_boil", merge([tube([[0, 0.045, -0.012], [0, 0.045, 0.042]], 0.0165, segs=40),
                              revolve([(0.006, 0.0), (0.006, 0.018), (0.009, 0.024), (0.009, 0.027)], segs=24).xf(T(0, 0.058, 0.026))]).xf(TR), "tr_green", wear=(0.004, 0.0))
    sc.mesh("tr_wh", wheels((-0.026, 0.026)).xf(TR), "tr_yel", wear=(0.004, 0.0))
    TW = TR @ T(0, 0, -0.105) @ Ry(0.12)
    sc.mesh("tr_wag", merge([rounded_box((0.036, 0.016, 0.075), 0.004, seg=4).xf(T(0, 0.02, 0)),
                             rounded_box((0.034, 0.022, 0.07), 0.004, seg=4).xf(T(0, 0.036, 0))]).xf(TW), "tr_blue", wear=(0.004, 0.0))
    sc.mesh("tr_wh2", wheels((-0.022, 0.022)).xf(TW), "tr_yel", wear=(0.004, 0.0))
    sc.mesh("tr_link", tube([(TR @ np.array([0, 0.02, -0.04, 1]))[:3], (TW @ np.array([0, 0.02, 0.036, 1]))[:3]], 0.002, segs=8), "string")
    # rubber ball
    sc.mat("ball", {"base_color": [0.1, 0.25, 0.55], "specular_roughness": 0.35, "coat_weight": 0.3, "coat_roughness": 0.2})
    sc.mat("ballband", {"base_color": [0.8, 0.75, 0.6], "specular_roughness": 0.35})
    sc.mesh("ball", sphere(0.032, 96, 48).xf(T(0.36, 0.032, -0.15)), "ball")
    sc.mesh("ballband", torus(0.0318, 0.0012, 96, 8).xf(T(0.36, 0.032, -0.15) @ Rz(0.5) @ Rx(0.3)), "ballband")
    # standing books and a bookend, far left
    xb = -0.62
    for k, (col, w, h, d, lean) in enumerate((((0.5, 0.33, 0.08), 0.022, 0.19, 0.14, 0.0), ((0.1, 0.25, 0.3), 0.03, 0.21, 0.15, 0.0), ((0.4, 0.08, 0.1), 0.018, 0.17, 0.13, 0.0),
                                              ((0.15, 0.3, 0.14), 0.026, 0.2, 0.145, 0.0), ((0.5, 0.42, 0.3), 0.02, 0.18, 0.135, 0.16))):
        sc.mat(f"sbk{k}", {"base_color": list(col), "specular_roughness": 0.55, "coat_weight": 0.2, "coat_roughness": 0.3})
        M = T(xb + w / 2, 0, -0.34) @ Rz(-lean) @ T(0, h / 2, 0)
        sc.mesh(f"sbook{k}", rounded_box((w, h, d), 0.003, seg=3).xf(M), f"sbk{k}")
        sc.mesh(f"sbpages{k}", box((w - 0.005, h - 0.006, d - 0.004)).xf(M @ T(0, 0.0005, 0.003)), "pages")
        xb += w + 0.002 + (0.03 if lean else 0)
    sc.mesh("bookend", merge([box((0.004, 0.12, 0.1)).xf(T(xb + 0.004, 0.06, -0.34)), box((0.07, 0.003, 0.1)).xf(T(xb - 0.03, 0.0015, -0.34))]), "rodbrass")
    # eraser and sharpener
    sc.mat("eraser", {"base_color": [0.75, 0.35, 0.4], "specular_roughness": 0.6, "subsurface_weight": 0.3, "subsurface_color": [0.8, 0.4, 0.45], "subsurface_radius": 0.002})
    sc.mesh("eraser", rounded_box((0.04, 0.012, 0.018), 0.003, seg=4).xf(T(-0.16, PAPER_Y + 0.006, -0.1) @ Ry(0.6)), "eraser")
    sc.mesh("sharpener", rounded_box((0.024, 0.014, 0.016), 0.003, seg=4).xf(T(0.29, 0.007, 0.03) @ Ry(-0.4)), "rodbrass")


def lights(sc, moon=3.4, fill=6.0, haze=0.6, sky=1.0, exposure=0.4, look="punchy", rim=5.0, rim_from=(-0.75, 0.5, -0.35),
           fill_from=(0.9, 0.45, 0.9)):
    """Moon key through the window bars, a dim cool room fill, a cool kicker on the toys, night sky, dust haze. The fill
    and kicker are linked to surfaces only, so the dust is lit by the moon alone and its shafts stay dark between."""
    for nd in sc.nodes:
        if nd["type"] == "mesh" and "light_link_tags" not in nd:
            nd["light_link_tags"] = ["set"]
    sc.image("nightsky", night_sky())
    sc.env("nightsky", energy=sky)
    sc.light("moon", "sun", angle=0.035, energy=moon, color=[0.62, 0.74, 1.0],
             translation=list(-MOON_DIR * 3.0), target=[0.0, 0.0, 0.0])
    sc.light("fill", "rectangle", size=1.2, size_y=0.8, energy=fill, color=[0.45, 0.6, 1.0],
             translation=list(fill_from), target=[0, 0.05, 0], visible_camera=False, illuminates=["set", "clank", "peep"])
    sc.light("rim", "rectangle", size=0.35, size_y=0.35, energy=rim, color=[0.5, 0.66, 1.0], translation=list(rim_from),
             target=[0.03, 0.08, 0.03], visible_camera=False, illuminates=["clank", "peep"])
    # the lamp's light coming back up off the paper onto their faces (follows the lamp's level; off by default)
    sc.light("glow", "rectangle", size=0.1, size_y=0.1, energy=0.0, color=[1.0, 0.5, 0.24], translation=[0.03, 0.012, 0.09],
             target=[0.04, 0.12, 0.02], visible_camera=False, illuminates=["clank", "peep"])
    if haze > 0:
        sc.haze((2.4, 1.3, 1.6), (0.1, 0.64, WALL_Z + 0.012 + 0.8), scattering=[haze * 0.85, haze * 0.95, haze * 1.1],
                anisotropy=0.6, variation=0.3, freq=5.0)
    sc.mats["view"] = {"program": "std/agx", "inputs": {"look": look, "exposure": exposure}}
    sc.composition = {"space": "3d", "view": "view"}
