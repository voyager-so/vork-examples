"""Rule-built HO-scale (1:87) old town: perimeter blocks of terraced houses around courtyards, a market square
with a clock tower, a canal with quays and moored boats, trees, lamps, cars and people.

Everything is authored in real metres under one node scaled 1/87, so the camera's real optics at model scale
give the miniature depth of field.  Writes a dict of scene parts (buffers, geometry, materials, nodes) that
parts.py and timeline.py turn into scenes."""
import math
import numpy as np
from mesh import Mesh, Packer, icosphere

SCALE = 1 / 87.0
UP = np.array([0.0, 1.0, 0.0])


def srgb(h):
    h = h.lstrip("#")
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# One limited palette, pushed toward the saturated colours of a painted model kit in hard daylight.
FACADE = [("#F0DDB4", 5), ("#F4ECDD", 3), ("#EDB646", 4), ("#E8875E", 3), ("#C9553F", 2), ("#9ED0B4", 2), ("#8FBEDD", 2),
          ("#F3D37A", 3), ("#E9A0A0", 2), ("#B8C98A", 2), ("#E39A57", 2)]
ROOF = [("#B4553A", 6), ("#A2472F", 4), ("#C0653F", 3), ("#8A3D2A", 2), ("#4E5966", 2), ("#6E3B2A", 1)]
SHUTTER = ["#2F7A55", "#2F6496", "#8A3B2C", "#56676F", "#3F8A84"]
FRAMES = ["#2F5A3E", "#6B3A26", "#2E4A6E", "#7A7F80"]
AWNING = ["#C23A30", "#2F7056", "#E0A63A", "#24578A", "#D9603A"]
SIGN = ["#1F3A2E", "#5A1E1A", "#1D2C45", "#2B2B2B", "#6B4A1E", "#7A1F35"]
FLOWER = ["#D6243A", "#E8557A", "#F0F0F0", "#B03AA8", "#F09A1E", "#D6243A"]
LAUNDRY = ["#F4F4F0", "#3F7AC0", "#E04A3A", "#F2D24A", "#6AB06A", "#F4F4F0", "#E88AB0", "#2B2B3A"]
PAVING = ["#B9AE9E", "#A99C8A", "#C7B9A2", "#9E9488"]
GOODS = ["#E04A3A", "#F2D24A", "#6AB06A", "#3F7AC0"]
TRIM = "#F6F1E6"
DOOR = ["#5B3B2A", "#2E5A44", "#7A2A24", "#24406A", "#3A3A3A"]
ASPHALT, SIDEWALK, CURB, COBBLE = "#4E4D4B", "#B2A99C", "#CFC8BC", "#B8A58A"
GRASS = "#5E9A36"
TREE = ["#2F5A1E", "#3E6E24", "#2A4E1C", "#557A26", "#3A6222"]
TREE_ACCENT = ["#B8B23C", "#C98A2E"]
STONE = "#CDBE9F"
SLATE_SPIRE = "#5FA88E"
ICO2 = icosphere(2)


def disc_mesh(c, r, seg):
    ang = np.linspace(0, 2 * np.pi, seg + 1)[:-1]
    pts = np.concatenate([[c], c + np.stack([np.cos(ang) * r, np.zeros(seg), np.sin(ang) * r], 1)])
    nrm = np.tile([0, 1.0, 0], (seg + 1, 1))
    tris = [[0, 1 + (i + 1) % seg, 1 + i] for i in range(seg)]
    return pts, nrm, tris


class Town:
    def __init__(self, seed=7):
        self.rng = np.random.default_rng(seed)
        A = {"COLOR_0": 3, "rough": 1, "fuzz": 1, "pattern": 1}
        self.solid = Mesh(A)          # walls, roofs, trim, ground, everything opaque and painted
        self.win = Mesh({"on_at": 1, "glow": 3, "curtain": 1, "TEXCOORD_0": 2})   # window panes
        self.lampglass = Mesh({})     # lamp heads (emit at night)
        self.water = Mesh({})
        self.trees = []               # (x, z, scale, tint, variant)
        self.people = []              # (x, z, tint, group)
        self.lamps = []               # world positions of lamp heads (real metres)
        self.car_loops = []
        self.boats = []
        self.clock = None
        self.stats = {"houses": 0, "windows": 0}
        self.blocks = []
        self.parked = []

    # ---------- helpers
    def pick(self, table):
        cols, w = zip(*table)
        w = np.array(w, float)
        return srgb(cols[self.rng.choice(len(cols), p=w / w.sum())])

    def jitter(self, c, amt=0.04):
        return np.clip(c * (1 + self.rng.normal(0, amt, 3)), 0, 1)

    def paint(self, c, rough=0.75, fuzz=0.0, pat=0):
        return dict(COLOR_0=c, rough=rough, fuzz=fuzz, pattern=pat)

    def spaint(self, c, rough=0.8):
        return dict(COLOR_0=c, rough=rough, fuzz=0.0, pattern=6)

    # ---------- buildings
    # Pattern codes read by paint.slang:
    # 0 plaster, 1 roof tiles, 2 cobbles, 3 paving, 4 asphalt, 5 flock grass, 6 ashlar, 7 slats, 8 flowers,
    # 9 solar panel, 10 metal, 11 wood planks, 12 awning stripes, 13 brick, 14 hedge/leaves, 15 railing (cut-out),
    # 16 garden soil rows, 17 plain, 18 lettering-free sign board, 19 rubber/tyre, 20 car paint (plain glossy)

    def fq(self, fr, x0, y0, x1, y1, z, **paint):
        o, ex, ey, ez = fr
        p = lambda x, y: o + ex * x + ey * y + ez * z
        self.solid.quad_n(p(x0, y0), p(x1, y0), p(x1, y1), p(x0, y1), ez, **paint)

    def fbox(self, fr, x0, y0, z0, x1, y1, z1, **paint):
        self.solid.box((min(x0, x1), min(y0, y1), min(z0, z1)), (max(x0, x1), max(y0, y1), max(z0, z1)), fr, **paint)

    def wall(self, fr, x0, x1, y0, y1, holes, paint):
        """Facade plane z=0 over [x0,x1]x[y0,y1] with rectangular holes (hx0,hx1,hy0,hy1) left open."""
        cl = lambda v, a, b: min(max(v, a), b)
        xs = sorted({x0, x1, *[cl(h[0], x0, x1) for h in holes], *[cl(h[1], x0, x1) for h in holes]})
        ys = sorted({y0, y1, *[cl(h[2], y0, y1) for h in holes], *[cl(h[3], y0, y1) for h in holes]})
        for i in range(len(xs) - 1):
            if xs[i + 1] - xs[i] < 1e-6:
                continue
            cx = (xs[i] + xs[i + 1]) / 2
            hs = [h for h in holes if h[0] < cx < h[1]]
            start = None
            for j in range(len(ys) - 1):
                cy = (ys[j] + ys[j + 1]) / 2
                inh = any(h[2] < cy < h[3] for h in hs)
                if not inh and start is None:
                    start = ys[j]
                if inh and start is not None:
                    if ys[j] - start > 1e-6:
                        self.fq(fr, xs[i], start, xs[i + 1], ys[j], 0, **paint)
                    start = None
            if start is not None and ys[-1] - start > 1e-6:
                self.fq(fr, xs[i], start, xs[i + 1], ys[-1], 0, **paint)

    def opening(self, fr, x0, x1, y0, y1, dep, paint):
        """Reveal faces of a rectangular hole cut dep metres into a facade."""
        o, ex, ey, ez = fr
        p = lambda x, y, z: o + ex * x + ey * y + ez * z
        S = self.solid
        S.quad_n(p(x0, y0, 0), p(x0, y0, -dep), p(x0, y1, -dep), p(x0, y1, 0), ex, **paint)
        S.quad_n(p(x1, y0, 0), p(x1, y0, -dep), p(x1, y1, -dep), p(x1, y1, 0), -ex, **paint)
        S.quad_n(p(x0, y0, 0), p(x1, y0, 0), p(x1, y0, -dep), p(x0, y0, -dep), ey, **paint)
        S.quad_n(p(x0, y1, 0), p(x1, y1, 0), p(x1, y1, -dep), p(x0, y1, -dep), -ey, **paint)

    def pane(self, fr, x0, x1, y0, y1, z, on_at, glow, curtain):
        o, ex, ey, ez = fr
        p = lambda x, y: o + ex * x + ey * y + ez * z
        uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
        self.win.quad_n(p(x0, y0), p(x1, y0), p(x1, y1), p(x0, y1), ez, on_at=on_at, glow=glow, curtain=curtain, TEXCOORD_0=uv)
        self.stats["windows"] += 1

    def curtain(self):
        r = self.rng.random()
        if r < 0.3:
            return 0.0                                     # bare glass
        return float(np.round(self.rng.uniform(0.05, 0.95), 3)) + float(self.rng.integers(0, 3)) # frac: blind depth, int: curtain style

    def window(self, fr, x, y, w, h, H, on_at, glow, front=True, applied=False):
        """A recessed window with frame, glazing bars, sill and the house's dressing.  Returns the hole rect."""
        dep = 0.0 if applied else 0.2
        x0, x1, y0, y1 = x - w / 2, x + w / 2, y, y + h
        if not applied:
            self.opening(fr, x0, x1, y0, y1, dep, H["reveal"])
        z = -dep + 0.02 if not applied else 0.03
        self.pane(fr, x0, x1, y0, y1, z, on_at, glow, self.curtain())
        fp, f = H["frame"], 0.075
        zb, zt = z - 0.02, z + 0.06
        self.fbox(fr, x0, y0, zb, x0 + f, y1, zt, **fp)
        self.fbox(fr, x1 - f, y0, zb, x1, y1, zt, **fp)
        self.fbox(fr, x0, y1 - f, zb, x1, y1, zt, **fp)
        self.fbox(fr, x0, y0, zb, x1, y0 + f, zt, **fp)
        st = H["wstyle"]
        if st in ("sash", "casement") and w > 0.7:
            self.fbox(fr, x - 0.035, y0, zb, x + 0.035, y1, zt, **fp)
            ty = y0 + h * (0.5 if st == "sash" else 0.7)
            self.fbox(fr, x0, ty - 0.035, zb, x1, ty + 0.035, zt, **fp)
            if st == "sash":
                for k in (0.25, 0.75):
                    self.fbox(fr, x0, y0 + h * k - 0.02, zb, x1, y0 + h * k + 0.02, zt - 0.02, **fp)
        if applied:
            self.fbox(fr, x0 - 0.1, y0 - 0.1, 0, x1 + 0.1, y0, 0.12, **H["trim"])
            return None
        # sill
        self.fbox(fr, x0 - 0.13, y0 - 0.1, -0.02, x1 + 0.13, y0 + 0.01, 0.17, **H["sill"])
        if H["surround"]:
            s = 0.14
            self.fbox(fr, x0 - s, y0, 0, x0, y1 + s, 0.05, **H["trim"])
            self.fbox(fr, x1, y0, 0, x1 + s, y1 + s, 0.05, **H["trim"])
            self.fbox(fr, x0 - s, y1, 0, x1 + s, y1 + s, 0.05, **H["trim"])
            if H["hood"]:
                self.fbox(fr, x0 - s - 0.08, y1 + s, 0, x1 + s + 0.08, y1 + s + 0.12, 0.13, **H["trim"])
        if front and H["shutter"] is not None:
            g = 0.15 if H["surround"] else 0.02
            self.fbox(fr, x0 - g - w / 2, y0 - 0.02, 0.02, x0 - g, y1 + 0.02, 0.07, **H["shutter"])
            self.fbox(fr, x1 + g, y0 - 0.02, 0.02, x1 + g + w / 2, y1 + 0.02, 0.07, **H["shutter"])
        if front and self.rng.random() < H["flowers"]:
            fc = srgb(FLOWER[self.rng.integers(len(FLOWER))])
            self.fbox(fr, x0 - 0.04, y0 + 0.01, 0.04, x1 + 0.04, y0 + 0.24, 0.32, **self.paint(srgb("#9A4B2E") * self.rng.uniform(0.8, 1.1), 0.8, 0, 11))
            self.fbox(fr, x0, y0 + 0.24, 0.06, x1, y0 + 0.24 + self.rng.uniform(0.14, 0.26), 0.3, **self.paint(fc, 0.9, 0.3, 8))
        return (x0, x1, y0, y1)

    def door(self, fr, x, H, back=False):
        w, h, dep = 1.25, 2.5, 0.3
        x0, x1 = x - w / 2, x + w / 2
        self.opening(fr, x0, x1, 0.0, h, dep, H["reveal"])
        self.fq(fr, x0, 0.0, x1, 2.05, -dep + 0.03, **self.paint(H["doorc"], 0.55, 0, 11))
        self.fbox(fr, x0, 2.05, -dep + 0.01, x1, 2.13, -dep + 0.08, **H["frame"])
        self.pane(fr, x0, x1, 2.13, h, -dep + 0.03, H["on"] + 0.1, self.glow_colour(), 0.0)
        self.fbox(fr, x + 0.35, 1.0, -dep + 0.03, x + 0.45, 1.06, -dep + 0.1, **self.paint(srgb("#C9A24A"), 0.25, 0, 17))
        # step onto the pavement
        self.fbox(fr, x0 - 0.2, 0.0, 0, x1 + 0.2, 0.15, 0.45, **self.paint(srgb(STONE) * 0.95, 0.85, 0, 6))
        if not back and H["surround"]:
            self.fbox(fr, x0 - 0.18, 0, 0, x0, h + 0.18, 0.07, **H["trim"])
            self.fbox(fr, x1, 0, 0, x1 + 0.18, h + 0.18, 0.07, **H["trim"])
            self.fbox(fr, x0 - 0.3, h + 0.18, 0, x1 + 0.3, h + 0.34, 0.2, **H["trim"])
        return (x0, x1, 0.0, h)

    def shopfront(self, fr, x0, x1, H):
        """A shop window across one bay, set into a timber surround."""
        y0, y1, dep = 0.45, 2.55, 0.16
        self.opening(fr, x0, x1, y0, y1, dep, H["reveal"])
        self.pane(fr, x0, x1, y0, y1, -dep + 0.02, H["on"] * 0.4, self.glow_colour() * 1.5, 0.0)
        sc = H["signc"]
        for xx in (x0, x1):
            self.fbox(fr, xx - 0.1, 0.0, 0, xx + 0.1, y1 + 0.1, 0.09, **self.paint(sc, 0.5, 0, 17))
        self.fbox(fr, x0 - 0.1, y0 - 0.12, 0, x1 + 0.1, y0, 0.14, **self.paint(sc, 0.5, 0, 17))
        # mullions in the display window
        n = max(1, int((x1 - x0) / 1.0))
        for k in range(1, n):
            xx = x0 + (x1 - x0) * k / n
            self.fbox(fr, xx - 0.03, y0, -dep, xx + 0.03, y1, -dep + 0.07, **self.paint(sc, 0.5, 0, 17))
        return (x0, x1, y0, y1)

    def signboard(self, fr, x0, x1, y0, H):
        sc = H["signc"]
        self.fbox(fr, x0, y0, 0, x1, y0 + 0.45, 0.08, **self.paint(sc, 0.45, 0, 17))
        # lettering: words of small raised blocks in a light colour
        lc = self.paint(srgb(["#F4EFE4", "#E2C26A", "#F4EFE4"][self.rng.integers(3)]), 0.4, 0, 17)
        words = [int(self.rng.integers(3, 8)) for _ in range(int(self.rng.integers(1, 3)))]
        lw, gap, wg = 0.15, 0.05, 0.22
        total = sum(n * (lw + gap) for n in words) + wg * (len(words) - 1)
        if total > (x1 - x0) - 0.3:
            words = words[:1]
            total = words[0] * (lw + gap)
        x = (x0 + x1) / 2 - total / 2
        for n in words:
            for _ in range(n):
                ww = lw * self.rng.uniform(0.6, 1.0)
                self.fbox(fr, x, y0 + 0.11, 0.08, x + ww, y0 + 0.34 - self.rng.uniform(0, 0.05), 0.1, **lc)
                x += lw + gap
            x += wg

    def awning(self, fr, x0, x1, H):
        o, ex, ey, ez = fr
        c = H["awning"]
        yA, yB, dz = 3.05, 2.55, 1.5
        p = lambda u, v, w: o + ex * u + ey * v + ez * w
        nrm = np.cross(ex, p(0, yB, dz) - p(0, yA, 0.02))
        if np.dot(nrm, ey) < 0:
            nrm = -nrm
        S = self.solid
        S.quad_n(p(x0, yA, 0.02), p(x1, yA, 0.02), p(x1, yB, dz), p(x0, yB, dz), nrm, **self.paint(c, 0.85, 0.3, 12))
        S.quad_n(p(x0, yA, 0.02), p(x1, yA, 0.02), p(x1, yB, dz), p(x0, yB, dz), -nrm, **self.paint(c * 0.7, 0.85, 0, 12))
        S.quad_n(p(x0, yB - 0.3, dz), p(x1, yB - 0.3, dz), p(x1, yB, dz), p(x0, yB, dz), ez, **self.paint(c, 0.85, 0.3, 12))
        S.quad_n(p(x0, yB - 0.3, dz), p(x1, yB - 0.3, dz), p(x1, yB, dz), p(x0, yB, dz), -ez, **self.paint(c * 0.7, 0.85, 0, 12))

    def glow_colour(self):
        r = self.rng.random()
        if r < 0.55:
            c = np.array([1.0, 0.55, 0.24])      # tungsten
        elif r < 0.8:
            c = np.array([1.0, 0.70, 0.40])      # warm white
        elif r < 0.9:
            c = np.array([1.0, 0.42, 0.20])      # curtained, orange
        else:
            c = np.array([0.55, 0.72, 1.0])      # a television
        return c * self.rng.uniform(0.55, 1.15)

    def facade(self, fr, width, storeys, ground_h, top, kind, H, ends_ok=True):
        """Windows, doors, shop fronts and ornament on one wall; builds the wall itself with holes."""
        rng = self.rng
        nb = max(1, int((width - 0.8) / 2.3))
        xs = [width * (i + 0.5) / nb for i in range(nb)]
        holes = []
        for s in range(storeys):
            y = ground_h + 0.95 + 3.0 * (s - 1) if s > 0 else 0.95
            for bi, x in enumerate(xs):
                if s == 0 and kind in ("front", "back"):
                    if bi == H["door"] and (kind == "front" or rng.random() < 0.5):
                        holes.append(self.door(fr, x, H, back=kind == "back"))
                        continue
                    if H["shop"] and kind == "front":
                        hw = width / nb / 2 - 0.3
                        holes.append(self.shopfront(fr, x - hw, x + hw, H))
                        continue
                if kind == "end" and rng.random() < 0.45:
                    continue
                if kind == "back" and rng.random() < 0.12:
                    continue
                on_at = H["on"] + rng.normal(0, 0.12)
                if rng.random() < 0.16:
                    on_at = 2.0                   # stays dark tonight
                if s == 1 and kind == "front" and H["balcony"] == bi:
                    holes.append(self.window(fr, x, ground_h + 0.05, 1.1, 2.35, H, on_at, self.glow_colour()))
                    self.balcony(fr, x, ground_h, H)
                    continue
                h = 1.5 if s > 0 else 1.4
                ww = 1.0 if kind == "front" else 0.9
                holes.append(self.window(fr, x, y, ww, h, H, on_at, self.glow_colour(), front=kind == "front"))
        holes = [hh for hh in holes if hh is not None]
        self.wall(fr, 0, width, 0, top, holes, H["wall"])
        if kind in ("front", "back"):
            # plinth around the doors, string course over the ground floor, cornice under the eaves
            gaps = sorted([(hh[0], hh[1]) for hh in holes if hh[2] < 0.42])
            x = 0.0
            for g0, g1 in gaps + [(width, width)]:
                if g0 - x > 0.05:
                    self.fbox(fr, x, 0, 0, g0, 0.42, 0.06, **H["plinth"])
                x = g1
            if kind == "front" or H["fancy"]:
                self.fbox(fr, 0, ground_h - 0.14, 0, width, ground_h + 0.06, 0.09, **H["trim"])
            if H["roof"] == "eave":
                self.fbox(fr, 0, top - 0.48, 0, width, top - 0.32, 0.08, **H["trim"])
                self.fbox(fr, 0, top - 0.32, 0, width, top - 0.16, 0.17, **H["trim"])
                self.fbox(fr, 0, top - 0.16, 0, width, top, 0.27, **H["trim"])
            if kind == "front" and H["quoins"]:
                for xe in (0.0, width):
                    k = 0
                    for yq in np.arange(0.45, top - 0.6, 0.42):
                        wq = 0.62 if k % 2 == 0 else 0.36
                        a, b = (xe, xe + wq) if xe == 0 else (xe - wq, xe)
                        self.fbox(fr, a, yq, 0, b, yq + 0.36, 0.045, **H["quoin"])
                        k += 1
        return holes

    def balcony(self, fr, x, y, H):
        iron = self.paint(srgb("#26292B"), 0.45, 0, 15)
        stone = H["sill"]
        x0, x1, d = x - 1.25, x + 1.25, 0.95
        self.fbox(fr, x0, y - 0.12, 0, x1, y + 0.04, d, **stone)
        for xb in (x0 + 0.3, x1 - 0.4):
            self.fbox(fr, xb, y - 0.45, 0, xb + 0.1, y - 0.12, 0.6, **stone)
        o, ex, ey, ez = fr
        p = lambda u, v, w: o + ex * u + ey * v + ez * w
        S = self.solid
        for nn in (1, -1):
            S.quad_n(p(x0, y + 0.04, d), p(x1, y + 0.04, d), p(x1, y + 1.05, d), p(x0, y + 1.05, d), ez * nn, **iron)
            for xe in (x0, x1):
                S.quad_n(p(xe, y + 0.04, 0), p(xe, y + 0.04, d), p(xe, y + 1.05, d), p(xe, y + 1.05, 0), ex * nn, **iron)
        self.fbox(fr, x0, y + 1.0, 0, x1, y + 1.07, d + 0.02, **self.paint(srgb("#26292B"), 0.45, 0, 10))
        for _ in range(int(self.rng.integers(1, 4))):
            px = self.rng.uniform(x0 + 0.3, x1 - 0.3)
            self.solid.cylinder(p(px, y + 0.04, d - 0.3), ey, 0.17, 0.35, seg=8, r_top=0.21, **self.paint(srgb("#B0603C"), 0.8))
            self.foliage_ball(p(px, y + 0.55, d - 0.3), 0.3)

    def foliage_ball(self, c, r, col=None):
        """Small bush or potted plant: a squashed bumpy sphere in the leaf pattern."""
        col = srgb(TREE[self.rng.integers(len(TREE))]) if col is None else col
        v, f = ICO2
        pts = c + v * r * np.array([1.0, 0.85, 1.0])
        self.solid.add_indexed(pts, v, f, **self.paint(col, 0.8, 0.4, 14))

    def gutter_and_pipe(self, E0, E1, wall_pt, down_to, out):
        """Half-round gutter along an eave and a downpipe to the pavement."""
        metal = self.paint(srgb(self.house_metal), 0.35, 0, 10)
        L = np.linalg.norm(E1 - E0)
        self.solid.cylinder(E0 - UP * 0.1, (E1 - E0) / L, 0.09, L, seg=6, cap=False, **metal)
        top = wall_pt + UP * 0.0
        self.solid.cylinder(np.array([top[0], down_to, top[2]]) + out * 0.11, UP, 0.055, top[1] - down_to, seg=6, cap=False, **metal)
        g = E0 + (E1 - E0) * (np.dot(wall_pt - E0, (E1 - E0) / L) / L) - UP * 0.1
        stub = (g - (top + out * 0.11))
        ls = np.linalg.norm(stub)
        if ls > 1e-3:
            self.solid.cylinder(top + out * 0.11, stub / ls, 0.05, ls, seg=6, cap=False, **metal)

    def roof_courses(self, E0, E1, R0, R1, paint, lip=0.055, course=0.34):
        """One roof slope from eave line E0-E1 to ridge line R0-R1, laid as overlapping courses of tiles."""
        S = self.solid
        mid_e, mid_r = (E0 + E1) / 2, (R0 + R1) / 2
        L = np.linalg.norm(mid_r - mid_e)
        nc = max(3, int(round(L / course)))
        nrm = np.cross(E1 - E0, R0 - E0)
        nrm /= np.linalg.norm(nrm)
        if nrm[1] < 0:
            nrm = -nrm
        down = (mid_e - mid_r) / L
        for k in range(nc):
            s0, s1 = k / nc, (k + 1) / nc
            a0, a1 = E0 + (R0 - E0) * s0, E1 + (R1 - E1) * s0
            b0, b1 = E0 + (R0 - E0) * s1, E1 + (R1 - E1) * s1
            S.quad_n(a0 + nrm * lip, a1 + nrm * lip, b1, b0, nrm, **paint)
            S.quad_n(a0, a1, a1 + nrm * lip, a0 + nrm * lip, down, **paint)
        return nrm

    def chimney(self, base_pt, top_y, H):
        rng = self.rng
        kind = rng.choice(["brick", "brick", "plaster", "flue"])
        S = self.solid
        x, z = base_pt[0], base_pt[2]
        if kind == "flue":
            S.cylinder(np.array([x, base_pt[1], z]), UP, 0.12, top_y - base_pt[1] + 0.6, seg=8, **self.paint(srgb("#8E9496"), 0.3, 0, 10))
            S.cylinder(np.array([x, top_y + 0.6, z]), UP, 0.22, 0.12, seg=8, r_top=0.05, **self.paint(srgb("#8E9496"), 0.3, 0, 10))
            return
        a, b = rng.uniform(0.55, 0.8), rng.uniform(0.55, 1.2)
        cc = self.paint(self.jitter(srgb("#9C5A44"), 0.06), 0.85, 0, 13) if kind == "brick" else self.paint(H["wallc"] * 0.95, 0.85, 0, 0)
        S.box((x - a / 2, base_pt[1], z - b / 2), (x + a / 2, top_y, z + b / 2), **cc)
        S.box((x - a / 2 - 0.08, top_y, z - b / 2 - 0.08), (x + a / 2 + 0.08, top_y + 0.14, z + b / 2 + 0.08), **self.paint(srgb("#77736C"), 0.8, 0, 6))
        npots = int(rng.integers(0, 4)) if kind == "brick" else 0
        for k in range(npots):
            zz = z - b / 2 + b * (k + 0.5) / max(npots, 1)
            S.cylinder(np.array([x, top_y + 0.14, zz]), UP, 0.11, rng.uniform(0.25, 0.45), seg=8, r_top=0.09, **self.paint(srgb("#A65A3A"), 0.8))
        if kind == "plaster":
            S.box((x - a / 2 - 0.12, top_y + 0.45, z - b / 2 - 0.12), (x + a / 2 + 0.12, top_y + 0.55, z + b / 2 + 0.12), **self.paint(srgb("#77736C"), 0.8, 0, 6))
            for dx in (-1, 1):
                S.box((x + dx * a / 2 - 0.05, top_y + 0.14, z - 0.05), (x + dx * a / 2 + 0.05, top_y + 0.45, z + 0.05), **self.paint(srgb("#77736C"), 0.8))
        if rng.random() < 0.28:        # a TV aerial strapped to the stack
            m0 = np.array([x + a / 2 + 0.06, top_y - 0.4, z])
            S.cylinder(m0, UP, 0.045, 2.2, seg=5, **self.paint(srgb("#8E9496"), 0.35, 0, 10))
            yaw = rng.uniform(0, math.pi)
            d = np.array([math.cos(yaw), 0, math.sin(yaw)])
            for k, hh in enumerate((1.3, 1.65, 1.95)):
                ln = 1.4 - 0.3 * k
                S.cylinder(m0 + UP * hh - d * ln / 2, d, 0.03, ln, seg=4, cap=False, **self.paint(srgb("#8E9496"), 0.35, 0, 10))

    def dish(self, at, facing):
        f = facing / np.linalg.norm(facing)
        self.solid.cylinder(at, f, 0.38, 0.14, seg=12, r_top=0.06, **self.paint(srgb("#E4E2DC"), 0.5, 0, 17))
        self.solid.cylinder(at, f, 0.03, 0.5, seg=4, **self.paint(srgb("#6A6E70"), 0.4, 0, 10))

    def house(self, o, t, n, w, d, storeys, near_square=False, ends=(False, False)):
        rng = self.rng
        frame = (o, t, UP, n)
        ground_h = 3.4
        h = ground_h + 3.0 * (storeys - 1) + 0.45
        wallc = self.jitter(self.pick(FACADE), 0.035) * 0.86
        roofc = self.jitter(self.pick(ROOF), 0.06)
        pitch = math.radians(rng.uniform(38, 52))
        trimc = srgb(TRIM) * rng.uniform(0.8, 0.9)
        fancy = rng.random() < 0.45
        framec = srgb(TRIM) * 0.88 if rng.random() < 0.7 else srgb(FRAMES[rng.integers(len(FRAMES))])
        nb = max(1, int((w - 0.8) / 2.3))
        shop = near_square and rng.random() < 0.8
        H = dict(wallc=wallc, wall=self.paint(wallc, 0.85, 0, 0), reveal=self.paint(wallc * 0.82, 0.85, 0, 0),
                 trim=self.paint(trimc, 0.7, 0, 0), sill=self.paint(trimc * 0.95, 0.75, 0, 6), frame=self.paint(framec, 0.45, 0, 17),
                 plinth=self.paint(wallc * 0.62, 0.9, 0, 6 if rng.random() < 0.5 else 0),
                 quoin=self.paint(trimc * rng.uniform(0.85, 1.0), 0.8, 0, 6), quoins=fancy and rng.random() < 0.6,
                 surround=fancy or rng.random() < 0.3, hood=fancy and rng.random() < 0.5, fancy=fancy,
                 door=int(rng.integers(0, nb)), doorc=srgb(DOOR[rng.integers(len(DOOR))]),
                 wstyle=["sash", "casement", "plain"][int(rng.choice(3, p=[0.45, 0.4, 0.15]))],
                 shutter=self.paint(srgb(SHUTTER[rng.integers(len(SHUTTER))]), 0.6, 0, 7) if rng.random() < 0.4 else None,
                 flowers=rng.choice([0.0, 0.15, 0.5], p=[0.5, 0.3, 0.2]),
                 shop=shop, awning=srgb(AWNING[rng.integers(len(AWNING))]), signc=srgb(SIGN[rng.integers(len(SIGN))]),
                 on=rng.uniform(0.12, 0.85), roof="front" if (rng.random() < 0.28 and 5.0 < w < 8.0) else "eave",
                 balcony=int(rng.integers(0, nb)) if (storeys >= 3 and rng.random() < 0.22 and not shop) else -1)
        self.house_metal = "#8E9496" if rng.random() < 0.6 else "#A8693E"
        self.stats["houses"] += 1
        S = self.solid
        S.centre = None
        P = lambda u, v, z: o + t * u + UP * v + n * z
        # walls: front faces -n, back +n, ends -t / +t.  Frames are (origin, ex, ey, ez) with ez outward.
        front = (P(w, 0, 0), -t, UP, -n)
        back = (P(0, 0, d), t, UP, n)
        left = (P(0, 0, 0), n, UP, -t)
        right = (P(w, 0, d), -n, UP, t)
        top_front = h
        self.facade(front, w, storeys, ground_h, h, "front", H)
        self.facade(back, w, storeys, ground_h, h, "back", H)
        # ends: windows only where the row ends; plain plaster where a neighbour may stand against it
        self.facade(left, d, storeys if ends[0] else 0, ground_h, h, "end", H)
        self.facade(right, d, storeys if ends[1] else 0, ground_h, h, "end", H)
        ty = 0.06
        rc = self.paint(roofc, 0.62, 0, 1)
        edge = self.paint(roofc * 0.62, 0.75, 0, 17)
        board = self.paint(trimc * 0.9 if rng.random() < 0.5 else roofc * 0.55, 0.7, 0, 17)
        if H["roof"] == "eave":
            rh = (d / 2) * math.tan(pitch)
            ov = 0.5
            drop = ov * math.tan(pitch)
            for side in (0, 1):
                ze = -ov if side == 0 else d + ov
                E0, E1 = P(-0.12, h - drop + ty, ze), P(w + 0.12, h - drop + ty, ze)
                R0, R1 = P(-0.12, h + rh + ty, d / 2), P(w + 0.12, h + rh + ty, d / 2)
                nrm = self.roof_courses(E0, E1, R0, R1, rc)
                # fascia and soffit under the eave
                S.quad_n(E0 - UP * 0.2, E1 - UP * 0.2, E1, E0, -n if side == 0 else n, **edge)
                wz = 0 if side == 0 else d
                S.quad_n(E0 - UP * 0.2, E1 - UP * 0.2, P(w + 0.12, h - 0.05, wz), P(-0.12, h - 0.05, wz), -UP, **edge)
                # verge boards up both gables
                for uu, sgn in ((-0.12, -1), (w + 0.12, 1)):
                    a0, a1 = P(uu, h - drop + ty, ze), P(uu, h + rh + ty, d / 2)
                    S.quad_n(a0 - UP * 0.18, a1 - UP * 0.18, a1 + nrm * 0.12, a0 + nrm * 0.12, t * sgn, **board)
                out = -n if side == 0 else n
                if side == 0 or rng.random() < 0.5:
                    u_p = 0.3 if rng.random() < 0.5 else w - 0.3
                    self.gutter_and_pipe(E0, E1, P(u_p, h - drop, wz), 0.05, out)
            S.tri_n(P(0, h, d), P(0, h, 0), P(0, h + rh, d / 2), -t, **H["wall"])
            S.tri_n(P(w, h, 0), P(w, h, d), P(w, h + rh, d / 2), t, **H["wall"])
            S.box((-0.12, h + rh + ty - 0.02, d / 2 - 0.16), (w + 0.12, h + rh + ty + 0.16, d / 2 + 0.16), frame, **self.paint(roofc * 0.85, 0.6, 0, 1))
            ridge_pts = [P(u, h + rh, d / 2) for u in (0, w)]
            # dormers on the front slope
            if storeys >= 3 and w > 5.5 and rng.random() < 0.4:
                nd = 1 if w < 7.5 else int(rng.integers(1, 3))
                for k in range(nd):
                    du = w * (k + 0.5) / nd
                    self.dormer(P, du, h, d, pitch, H, roofc)
            # skylights and solar panels on the back slope, satellite dishes
            if rng.random() < 0.35:
                for k in range(int(rng.integers(1, 3))):
                    u = rng.uniform(1.0, w - 1.8)
                    self.skylight(P, u, h, d, pitch, rh, back=True)
            if rng.random() < 0.12 and w > 5:
                self.solar(P, h, d, w, pitch, rh, back=rng.random() < 0.5)
        else:
            # gable to the street: ridge runs back from the facade
            rh = (w / 2) * math.tan(pitch)
            ov = 0.14
            drop = ov * math.tan(pitch)
            for side in (0, 1):
                ue = -ov if side == 0 else w + ov
                E0, E1 = P(ue, h - drop + ty, -0.3), P(ue, h - drop + ty, d + 0.3)
                R0, R1 = P(w / 2, h + rh + ty, -0.3), P(w / 2, h + rh + ty, d + 0.3)
                nrm = self.roof_courses(E0, E1, R0, R1, rc)
                for zz, sgn in ((-0.3, -1), (d + 0.3, 1)):
                    a0, a1 = P(ue, h - drop + ty, zz), P(w / 2, h + rh + ty, zz)
                    S.quad_n(a0 - UP * 0.2, a1 - UP * 0.2, a1 + nrm * 0.12, a0 + nrm * 0.12, n * sgn, **board)
            # gable walls front and back with attic windows
            S.tri_n(P(0, h, 0), P(w, h, 0), P(w / 2, h + rh, 0), -n, **H["wall"])
            S.tri_n(P(0, h, d), P(w, h, d), P(w / 2, h + rh, d), n, **H["wall"])
            self.fbox(front, 0, h - 0.12, 0, w, h + 0.08, 0.12, **H["trim"])
            na = 1 if rh < 3.2 else 2
            for k in range(na):
                ax = w / 2 + (0 if na == 1 else (k - 0.5) * 1.6)
                self.window(front, ax, h + 0.5, 0.8, 1.15, H, H["on"] + 0.25, self.glow_colour(), applied=True)
            if rh > 3.6:
                self.window(front, w / 2, h + rh - 1.35, 0.5, 0.6, H, 2.0, self.glow_colour(), applied=True)
            S.box((w / 2 - 0.16, h + rh + ty - 0.02, -0.3), (w / 2 + 0.16, h + rh + ty + 0.16, d + 0.3), frame, **self.paint(roofc * 0.85, 0.6, 0, 1))
            ridge_pts = [P(w / 2, h + rh, z) for z in (0, d)]
            for side in (0, 1):
                if rng.random() < 0.5:
                    ue = -ov if side == 0 else w + ov
                    E0, E1 = P(ue, h - drop + ty, d + 0.3), P(ue, h - drop + ty, -0.3)
                    self.gutter_and_pipe(E0, E1, P(ue + (0.1 if side == 0 else -0.1), h - drop, -0.12), 0.05, -n)
        # chimneys break the ridge
        nch = int(rng.choice([0, 1, 1, 2]))
        for k in range(nch):
            f = rng.uniform(0.15, 0.85)
            rp = ridge_pts[0] + (ridge_pts[1] - ridge_pts[0]) * f
            self.chimney(rp - UP * 1.2, rp[1] + rng.uniform(0.6, 1.3), H)
        if rng.random() < 0.13:
            fr2 = back if rng.random() < 0.6 else front
            o2, ex2, ey2, ez2 = fr2
            self.dish(o2 + ex2 * rng.uniform(0.6, w - 0.6) + ey2 * (h - rng.uniform(1.0, 2.5)) + ez2 * 0.25, ez2 + UP * 0.5 + ex2 * rng.uniform(-0.4, 0.4))
        return h

    def dormer(self, P, du, h, d, pitch, H, roofc):
        """A small gabled dormer on the front slope with its own window."""
        S = self.solid
        z0 = 0.9
        yb = h + z0 * math.tan(pitch)
        hw, ht = 0.85, 1.55
        zb = z0 + ht / math.tan(pitch) + 0.3
        fr = (P(du + hw, 0, z0), -(P(1, 0, 0) - P(0, 0, 0)), UP, -(P(0, 0, 1) - P(0, 0, 0)))
        tdir = P(1, 0, 0) - P(0, 0, 0)
        ndir = P(0, 0, 1) - P(0, 0, 0)
        # cheeks and front
        for sgn, uu in ((-1, du - hw), (1, du + hw)):
            S.quad_n(P(uu, yb - 0.4, z0), P(uu, yb + ht, z0), P(uu, yb + ht, zb), P(uu, yb - 0.4, zb), tdir * sgn, **H["wall"])
        hole = self.window(fr, hw, yb + 0.2, 0.85, 1.05, H, H["on"] + 0.2, self.glow_colour(), front=False)
        self.wall(fr, 0, 2 * hw, yb - 0.4, yb + ht, [hole], H["wall"])
        rr = 0.75
        apex_y = yb + ht + rr
        rc = self.paint(roofc, 0.62, 0, 1)
        for sgn, uu in ((-1, du - hw - 0.15), (1, du + hw + 0.15)):
            a, b = P(uu, yb + ht - 0.1, z0 - 0.2), P(uu, yb + ht - 0.1, zb)
            c, dd = P(du, apex_y, zb), P(du, apex_y, z0 - 0.2)
            nrm = np.cross(b - a, dd - a)
            if nrm[1] < 0:
                nrm = -nrm
            S.quad_n(a, b, c, dd, nrm, **rc)
        S.tri_n(P(du - hw, yb + ht, z0), P(du + hw, yb + ht, z0), P(du, apex_y - 0.05, z0), -ndir, **H["wall"])

    def skylight(self, P, u, h, d, pitch, rh, back=True):
        s0, s1 = 0.3, 0.55
        zz = lambda s: (d - (d / 2) * s) if back else (d / 2) * s
        yy = lambda s: h + rh * s + 0.12
        a, b = P(u, yy(s0), zz(s0)), P(u + 0.8, yy(s0), zz(s0))
        c, e = P(u + 0.8, yy(s1), zz(s1)), P(u, yy(s1), zz(s1))
        nrm = np.cross(b - a, e - a)
        if nrm[1] < 0:
            nrm = -nrm
        lift = nrm * 0.1
        self.solid.quad_n(a + lift - nrm * 0.02, b + lift - nrm * 0.02, c + lift - nrm * 0.02, e + lift - nrm * 0.02, nrm, **self.paint(srgb("#4B4F52"), 0.4, 0, 10))
        k = 0.08
        uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
        shrink = lambda p, q: p + (q - p) * k
        self.win.quad_n(shrink(a, c) + lift, shrink(b, e) + lift, shrink(c, a) + lift, shrink(e, b) + lift, nrm,
                        on_at=2.0, glow=np.zeros(3), curtain=0.0, TEXCOORD_0=uv)

    def solar(self, P, h, d, w, pitch, rh, back=False):
        zz = lambda s: (d - (d / 2) * s) if back else (d / 2) * s
        yy = lambda s: h + rh * s + 0.13
        cols = max(1, int((w - 1.5) / 1.05))
        for r_ in range(2):
            s0, s1 = 0.15 + r_ * 0.36, 0.15 + r_ * 0.36 + 0.33
            for c_ in range(cols):
                u0 = 0.75 + c_ * 1.05
                a, b = P(u0, yy(s0), zz(s0)), P(u0 + 1.0, yy(s0), zz(s0))
                c, e = P(u0 + 1.0, yy(s1), zz(s1)), P(u0, yy(s1), zz(s1))
                nrm = np.cross(b - a, e - a)
                if nrm[1] < 0:
                    nrm = -nrm
                self.solid.quad_n(a, b, c, e, nrm, **self.paint(srgb("#1E2A44"), 0.15, 0, 9))

    def block(self, x0, x1, z0, z1, near_square=lambda p: False, tall=0, only=None):
        """Perimeter block inside the sidewalk rectangle."""
        rng = self.rng
        sw = 1.8
        S = self.solid
        S.box((x0 - sw, 0, z0 - sw), (x1 + sw, 0.16, z1 + sw), **self.paint(self.jitter(srgb(SIDEWALK), 0.02), 0.9, 0, 3))
        S.box((x0 - sw - 0.04, 0, z0 - sw - 0.04), (x1 + sw + 0.04, 0.13, z1 + sw + 0.04), **self.paint(srgb(CURB), 0.8))
        self.blocks.append((x0, x1, z0, z1))
        L = {"N": x1 - x0, "S": x1 - x0, "W": z1 - z0, "E": z1 - z0}
        depth_n = rng.uniform(9, 11)
        depth_s = rng.uniform(9, 11)
        if z1 - z0 < depth_n + depth_s + 4:
            depth_n = depth_s = (z1 - z0) / 2
        if only == "N":
            depth_n = z1 - z0
        edges = {
            "N": (np.array([x0, 0.16, z0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), 0, L["N"], depth_n),
            "S": (np.array([x1, 0.16, z1]), np.array([-1.0, 0, 0]), np.array([0, 0, -1.0]), 0, L["S"], depth_s),
            "W": (np.array([x0, 0.16, z1]), np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), depth_s, L["W"] - depth_n, None),
            "E": (np.array([x1, 0.16, z0]), np.array([0, 0, 1.0]), np.array([-1.0, 0, 0]), depth_n, L["E"] - depth_s, None),
        }
        for key, (o, t, n, u0, u1, dfix) in edges.items():
            if only and key != only:
                continue
            u = u0
            widths = []
            while u1 - u > 0.5:
                w = rng.uniform(5.2, 8.6)
                if u1 - (u + w) < 4.5:
                    w = u1 - u
                widths.append((u, w))
                u += w
            for i, (u, w) in enumerate(widths):
                if dfix is not None:
                    d = dfix
                else:
                    d = min(rng.uniform(8.5, 10.5), (x1 - x0) / 2 - 0.5)
                base = o + t * u
                st = int(rng.choice([2, 3, 4], p=[0.3, 0.45, 0.25])) + tall
                st = max(2, min(5, st))
                ends = (i == 0 and dfix is not None, i == len(widths) - 1 and dfix is not None)
                self.house(base, t, n, w, d, st, near_square=near_square(base + t * w / 2), ends=ends)
        # courtyard: walled back gardens in two rows, each with its own clutter
        cx0, cx1 = x0 + 8, x1 - 8
        cz0, cz1 = z0 + depth_n, z1 - depth_s
        if cx1 - cx0 > 2 and cz1 - cz0 > 2:
            S.box((x0 + 1, 0.16, z0 + 1), (x1 - 1, 0.2, z1 - 1), **self.paint(self.jitter(srgb(GRASS), 0.08), 0.95, 0.5, 5))
            gx0, gx1 = x0 + 10.6, x1 - 10.6
            zm = (cz0 + cz1) / 2
            if gx1 - gx0 > 4:
                for (za, zb, house_side) in ((cz0, zm, -1), (zm, cz1, 1)):
                    x = gx0
                    while gx1 - x > 3.5:
                        pw = rng.uniform(5.0, 8.0)
                        if gx1 - (x + pw) < 3.5:
                            pw = gx1 - x
                        self.garden(x, x + pw, za, zb, house_side)
                        x += pw
                    # wall down the middle
                    self.fence(np.array([gx0, 0.2, zm]), np.array([gx1, 0.2, zm]))
                self.fence(np.array([gx0, 0.2, cz0]), np.array([gx0, 0.2, cz1]))
                self.fence(np.array([gx1, 0.2, cz0]), np.array([gx1, 0.2, cz1]))

    def fence(self, a, b, kind=None):
        rng = self.rng
        kind = kind or rng.choice(["wall", "fence", "hedge", "fence"])
        d = b - a
        L = np.linalg.norm(d)
        if L < 0.3:
            return
        u = d / L
        side = np.cross(UP, u)
        if kind == "hedge":
            th, hh, pat, col, rough = 0.7, rng.uniform(1.0, 1.6), 14, srgb(TREE[rng.integers(len(TREE))]) * 0.9, 0.8
        elif kind == "wall":
            th, hh, pat, col, rough = 0.25, rng.uniform(1.4, 2.0), 0, self.jitter(srgb(["#D8C7A8", "#C9B9A0", "#B9A08A"][rng.integers(3)]), 0.04), 0.85
        else:
            th, hh, pat, col, rough = 0.06, rng.uniform(1.2, 1.7), 11, self.jitter(srgb(["#8C6F55", "#6E5640", "#9E8A6C", "#5E6E5A"][rng.integers(4)]), 0.05), 0.8
        p = [a - side * th / 2, a + side * th / 2, b + side * th / 2, b - side * th / 2]
        lo = [q + UP * 0.0 for q in p]
        hi = [q + UP * hh for q in p]
        pt = self.paint(col, rough, 0.4 if kind == "hedge" else 0, pat)
        S = self.solid
        for i in range(4):
            j = (i + 1) % 4
            mid = (lo[i] + lo[j]) / 2 - (a + b) / 2
            S.quad_n(lo[i], lo[j], hi[j], hi[i], mid, **pt)
        S.quad_n(hi[0], hi[1], hi[2], hi[3], UP, **pt)
        if kind == "fence":
            for s in np.arange(0, L, 2.2):
                q = a + u * s
                S.box((q[0] - 0.07, q[1], q[2] - 0.07), (q[0] + 0.07, q[1] + hh + 0.08, q[2] + 0.07), **self.paint(col * 0.8, 0.8, 0, 11))

    def garden(self, xa, xb, za, zb, house_side):
        """One back garden between x xa..xb, z za..zb; the house is on the house_side (-1 north, +1 south)."""
        rng = self.rng
        S = self.solid
        y = 0.2
        zh = za if house_side < 0 else zb          # the house end
        zf = zb if house_side < 0 else za          # the far end
        sgn = 1 if house_side < 0 else -1          # from house toward the far end
        self.fence(np.array([xb, y, za]), np.array([xb, y, zb]))
        lawn = self.jitter(srgb(GRASS) * rng.uniform(0.85, 1.15), 0.08)
        if rng.random() < 0.25:
            lawn = self.jitter(srgb("#8E9A4E"), 0.06)        # a dry lawn
        S.box((xa + 0.1, y, min(za, zb) + 0.1), (xb - 0.1, y + 0.03, max(za, zb) - 0.1), **self.paint(lawn, 0.95, 0.6, 5))
        y += 0.03
        # a paved terrace against the house
        if rng.random() < 0.7:
            td = rng.uniform(1.8, 3.0)
            z0_, z1_ = sorted((zh, zh + sgn * td))
            S.box((xa + 0.15, y, z0_), (xb - 0.15, y + 0.04, z1_), **self.paint(self.jitter(srgb(PAVING[rng.integers(len(PAVING))]), 0.04), 0.85, 0, 3))
            if rng.random() < 0.7:
                cx, cz = (xa + xb) / 2 + rng.uniform(-1, 1), (z0_ + z1_) / 2
                self.table(cx, y + 0.04, cz, rng.random() < 0.4)
        items = list(rng.choice(["shed", "washing", "veg", "tree", "flowers", "trampoline", "pool", "tree", "washing", "bench"],
                                size=int(rng.integers(1, 4)), replace=False))
        w = xb - xa
        for it in items:
            fz = zf - sgn * rng.uniform(1.2, 2.0)
            if it == "shed" and w > 4:
                sx = xa + 0.4 if rng.random() < 0.5 else xb - 2.9
                z0_ = min(fz, fz - sgn * 2.0)
                col = self.jitter(srgb(["#8C6F55", "#6B7F5A", "#9E5A44", "#5E6E7A", "#B8A27A"][rng.integers(5)]), 0.05)
                S.box((sx, y, z0_), (sx + 2.5, y + 2.1, z0_ + 2.0), **self.paint(col, 0.85, 0, 11))
                S.box((sx - 0.15, y + 2.1, z0_ - 0.15), (sx + 2.65, y + 2.22, z0_ + 2.15), **self.paint(srgb("#4A4744"), 0.8, 0, 10))
            elif it == "washing":
                za_, zb_ = zh + sgn * 3.2, zf - sgn * 1.2
                if (zb_ - za_) * sgn < 2:
                    continue
                xx = xa + w * rng.uniform(0.3, 0.7)
                for zz in (za_, zb_):
                    S.cylinder(np.array([xx, y, zz]), UP, 0.05, 1.9, seg=5, **self.paint(srgb("#B8B4AA"), 0.5, 0, 10))
                L = abs(zb_ - za_)
                S.cylinder(np.array([xx, y + 1.85, min(za_, zb_)]), np.array([0, 0, 1.0]), 0.022, L, seg=4, cap=False, **self.paint(srgb("#E8E4DA"), 0.6))
                z = min(za_, zb_) + 0.3
                while z < max(za_, zb_) - 0.6:
                    cw, ch = rng.uniform(0.35, 0.9), rng.uniform(0.35, 0.85)
                    col = srgb(LAUNDRY[rng.integers(len(LAUNDRY))])
                    S.box((xx - 0.025, y + 1.85 - ch, z), (xx + 0.025, y + 1.86, z + cw), **self.paint(col, 0.9, 0.5, 17))
                    z += cw + rng.uniform(0.08, 0.4)
            elif it == "veg":
                z0_, z1_ = sorted((fz, fz - sgn * rng.uniform(2.0, 3.5)))
                S.box((xa + 0.6, y, z0_), (xb - 0.6, y + 0.08, z1_), **self.paint(srgb("#5A3F2C"), 0.95, 0.2, 16))
            elif it == "flowers":
                S.box((xa + 0.2, y, min(za, zb) + 3.0), (xa + 0.9, y + 0.35, max(za, zb) - 1.0), **self.paint(srgb(FLOWER[rng.integers(len(FLOWER))]), 0.9, 0.3, 8))
            elif it == "tree":
                self.trees.append((rng.uniform(xa + 1.5, xb - 1.5), fz - sgn * 0.5, rng.uniform(0.55, 0.9), rng.choice(["fruit", "fruit", "birch", "round", "fir"])))
            elif it == "trampoline" and w > 4.5:
                cx, cz = (xa + xb) / 2, fz - sgn * 1.2
                S.cylinder(np.array([cx, y + 0.75, cz]), UP, 1.55, 0.05, seg=20, **self.paint(srgb("#2A6FB0"), 0.5, 0, 17))
                S.cylinder(np.array([cx, y + 0.77, cz]), UP, 1.35, 0.04, seg=20, **self.paint(srgb("#1C1C1E"), 0.7, 0, 17))
                for k in range(4):
                    a = k * math.pi / 2 + 0.4
                    S.cylinder(np.array([cx + 1.4 * math.cos(a), y, cz + 1.4 * math.sin(a)]), UP, 0.04, 0.75, seg=4, cap=False, **self.paint(srgb("#8E9496"), 0.4, 0, 10))
            elif it == "pool" and w > 4:
                cx, cz = (xa + xb) / 2, fz - sgn * 1.0
                S.cylinder(np.array([cx, y, cz]), UP, 1.1, 0.45, seg=16, **self.paint(srgb("#3C8FD0"), 0.4, 0, 17))
                self.water.add_indexed(*disc_mesh(np.array([cx, y + 0.42, cz]), 1.0, 16))
            elif it == "bench":
                self.bench(xa + 0.5, y, fz, along_x=False)

    def table(self, x, y, z, parasol=False):
        S = self.solid
        wood = self.paint(srgb(["#E9E3D6", "#8C6F55", "#3E4A3F"][self.rng.integers(3)]), 0.6, 0, 17)
        S.cylinder(np.array([x, y, z]), UP, 0.05, 0.72, seg=5, **wood)
        S.cylinder(np.array([x, y + 0.72, z]), UP, 0.48, 0.05, seg=12, **wood)
        for k in range(int(self.rng.integers(2, 5))):
            a = k * math.pi / 2 + self.rng.uniform(-0.3, 0.3)
            cx, cz = x + 0.8 * math.cos(a), z + 0.8 * math.sin(a)
            S.box((cx - 0.22, y + 0.42, cz - 0.22), (cx + 0.22, y + 0.47, cz + 0.22), **wood)
            S.box((cx - 0.2, y, cz - 0.2), (cx + 0.2, y + 0.42, cz + 0.2), **wood)
        if parasol:
            self.parasol(x, z, srgb(AWNING[self.rng.integers(len(AWNING))]), y0=y, R=1.2)

    def bench(self, x, y, z, along_x=True):
        S = self.solid
        wood = self.paint(srgb("#7A5A3C"), 0.7, 0, 11)
        iron = self.paint(srgb("#2C3230"), 0.45, 0, 10)
        L = 1.8
        if along_x:
            S.box((x, y + 0.42, z), (x + L, y + 0.48, z + 0.45), **wood)
            S.box((x, y + 0.5, z + 0.4), (x + L, y + 0.9, z + 0.46), **wood)
            for xx in (x + 0.1, x + L - 0.16):
                S.box((xx, y, z), (xx + 0.06, y + 0.48, z + 0.45), **iron)
        else:
            S.box((x, y + 0.42, z), (x + 0.45, y + 0.48, z + L), **wood)
            S.box((x - 0.04, y + 0.5, z), (x + 0.04, y + 0.9, z + L), **wood)
            for zz in (z + 0.1, z + L - 0.16):
                S.box((x, y, zz), (x + 0.45, y + 0.48, zz + 0.06), **iron)

    # ---------- landmarks
    def church(self, x0, x1, z0, z1):
        """Nave along Z with the tower at its north-west corner, facing the square to the north."""
        S = self.solid
        stone = srgb(STONE)
        sw = 1.8
        S.box((x0 - sw, 0, z0 - sw), (x1 + sw, 0.16, z1 + sw), **self.paint(srgb(SIDEWALK), 0.9, 0, 3))
        S.box((x0, 0.16, z0), (x1, 0.2, z1), **self.paint(srgb(GRASS) * 0.95, 0.95, 0.5, 5))
        cx = (x0 + x1) / 2 - 2
        nw, nl, nh = 12.0, 26.0, 13.0
        nz0, nz1 = z0 + 6, z0 + 6 + nl
        S.centre = np.array([cx, nh / 2, (nz0 + nz1) / 2])
        S.box((cx - nw / 2, 0.2, nz0), (cx + nw / 2, nh, nz1), **self.spaint(stone, 0.85))
        # nave roof (slate), ridge along Z
        rh = 7.0
        rc = self.paint(srgb("#4E5862"), 0.55, 0, 1)
        for s in (-1, 1):
            e0 = np.array([cx + s * (nw / 2 + 0.6), nh - 0.5, nz0 - 0.3])
            e1 = np.array([cx + s * (nw / 2 + 0.6), nh - 0.5, nz1 + 0.3])
            r0 = np.array([cx, nh + rh, nz0 - 0.3])
            r1 = np.array([cx, nh + rh, nz1 + 0.3])
            if s < 0:
                S.quad(e0, e1, r1, r0, **rc)
            else:
                S.quad(e1, e0, r0, r1, **rc)
        S.tri(np.array([cx - nw / 2, nh, nz1]), np.array([cx + nw / 2, nh, nz1]), np.array([cx, nh + rh, nz1]), **self.spaint(stone, 0.85))
        S.tri(np.array([cx + nw / 2, nh, nz0]), np.array([cx - nw / 2, nh, nz0]), np.array([cx, nh + rh, nz0]), **self.spaint(stone, 0.85))
        # buttresses between the nave windows, a door and a round window in the north gable
        for zz in np.arange(nz0 + 1.0, nz1, 4.2):
            for sd in (-1, 1):
                xa = cx + sd * nw / 2
                S.box((min(xa, xa + sd * 0.9), 0.2, zz - 0.35), (max(xa, xa + sd * 0.9), nh - 1.5, zz + 0.35), **self.spaint(stone * 0.96, 0.85))
                S.box((min(xa, xa + sd * 0.6), nh - 1.5, zz - 0.35), (max(xa, xa + sd * 0.6), nh - 0.8, zz + 0.35), **self.spaint(stone * 0.96, 0.85))
        S.box((cx - 1.3, 0.2, nz0 - 0.25), (cx + 1.3, 4.2, nz0 + 0.02), **self.paint(srgb("#4A3326"), 0.6))
        S.box((cx - 1.7, 4.2, nz0 - 0.35), (cx + 1.7, 4.6, nz0 + 0.02), **self.spaint(stone * 1.05, 0.7))
        rw_c = np.array([cx, nh + 2.6, nz0 - 0.03])
        ring = [rw_c + np.array([math.cos(2 * math.pi * k / 16), math.sin(2 * math.pi * k / 16), 0]) * 1.5 for k in range(16)]
        for k in range(16):
            self.win.tri(rw_c, ring[(k + 1) % 16], ring[k], on_at=0.5, glow=np.array([1.0, 0.55, 0.3]), curtain=0.0, TEXCOORD_0=np.array([0.5, 0.5]))
        # tall nave windows (lit late, warm)
        for zz in np.arange(nz0 + 3, nz1 - 2, 4.2):
            for s in (-1, 1):
                fr = (np.array([cx + s * nw / 2, 0, zz + (1.2 if s > 0 else -1.2) * 0]), np.array([0, 0, -s]), UP, np.array([s, 0, 0.0]))
                CH = dict(reveal=self.spaint(stone * 0.8, 0.85), frame=self.paint(srgb("#3A3A3C"), 0.5, 0, 17), wstyle="casement",
                          sill=self.spaint(stone * 1.05, 0.8), surround=True, hood=True, shutter=None, flowers=0.0, trim=self.spaint(stone * 1.08, 0.8))
                self.window(fr, 0, 4.0, 1.6, 6.0, CH, 0.55, np.array([1.0, 0.62, 0.3]) * 0.8, front=False, applied=True)
        # tower at south-east corner
        tw, th = 7.0, 30.0
        tx0, tz0 = cx - nw / 2 - 4.5, nz0 - 3
        S.centre = np.array([tx0 + tw / 2, th / 2, tz0 + tw / 2])
        S.box((tx0, 0.2, tz0), (tx0 + tw, th, tz0 + tw), **self.spaint(stone, 0.85))
        for yb in (8.0, 16.0, th - 0.6):
            S.box((tx0 - 0.25, yb, tz0 - 0.25), (tx0 + tw + 0.25, yb + 0.6, tz0 + tw + 0.25), **self.spaint(stone * 1.05, 0.7))
        # belfry openings (dark), clock faces on all four sides
        tc = np.array([tx0 + tw / 2, 0, tz0 + tw / 2])
        faces = [(np.array([0, 0, 1.0]), np.array([1.0, 0, 0])), (np.array([0, 0, -1.0]), np.array([-1.0, 0, 0])),
                 (np.array([1.0, 0, 0]), np.array([0, 0, -1.0])), (np.array([-1.0, 0, 0]), np.array([0, 0, 1.0]))]
        dark = self.paint(srgb("#2a2622"), 0.8)
        self.clock = []
        for nrm, ex in faces:
            base = tc + nrm * (tw / 2)
            for k in (-1, 1):
                a = base + ex * (k * 1.4 - 0.55) + UP * 23.5 + nrm * 0.01
                S.quad(a, a + ex * 1.1, a + ex * 1.1 + UP * 3.6, a + UP * 3.6, **dark) if True else None
            # clock dial
            c0 = base + UP * 19.0 + nrm * 0.03
            ring = []
            for i in range(48):
                ang = 2 * math.pi * i / 48
                ring.append(c0 + ex * math.cos(ang) * 2.0 + UP * math.sin(ang) * 2.0)
            for i in range(48):
                S.tri(c0, ring[i], ring[(i + 1) % 48], **self.paint(srgb("#F3EEDF"), 0.4))
            for i in range(48):
                a, b = ring[i], ring[(i + 1) % 48]
                S.quad(a, b, b + nrm * 0.18, a + nrm * 0.18, **self.paint(srgb("#B08A3A"), 0.3))
            for i in range(12):
                ang = 2 * math.pi * i / 12
                p = c0 + ex * math.cos(ang) * 1.65 + UP * math.sin(ang) * 1.65 + nrm * 0.02
                S.quad(p - ex * 0.09 - UP * 0.09, p + ex * 0.09 - UP * 0.09, p + ex * 0.09 + UP * 0.09, p - ex * 0.09 + UP * 0.09,
                       **self.paint(srgb("#2a2622"), 0.5))
            self.clock.append((c0 + nrm * 0.12, nrm, ex))
        # spire: tall pyramid in verdigris copper
        top = tc + UP * (th + 14.0)
        sp = self.paint(srgb(SLATE_SPIRE), 0.45, 0, 10)
        corners = [np.array([tx0 - 0.3, th + 0.6, tz0 - 0.3]), np.array([tx0 + tw + 0.3, th + 0.6, tz0 - 0.3]),
                   np.array([tx0 + tw + 0.3, th + 0.6, tz0 + tw + 0.3]), np.array([tx0 - 0.3, th + 0.6, tz0 + tw + 0.3])]
        for i in range(4):
            S.tri(corners[(i + 1) % 4], corners[i], top, **sp)
        S.box((tc[0] - 0.08, th + 14, tc[2] - 0.08), (tc[0] + 0.08, th + 16.5, tc[2] + 0.08), **self.paint(srgb("#C9A24A"), 0.25))
        S.box((tc[0] - 0.6, th + 15.6, tc[2] - 0.06), (tc[0] + 0.6, th + 15.75, tc[2] + 0.06), **self.paint(srgb("#C9A24A"), 0.25))
        S.centre = None
        self.tower_top = top
        self.tower_centre = tc

    def square(self, x0, x1, z0, z1):
        rng = self.rng
        S = self.solid
        S.box((x0, 0, z0), (x1, 0.14, z1), **self.paint(srgb(COBBLE), 0.85, 0, 2))
        # paving bands
        for xx in np.arange(x0 + 4, x1 - 2, 6.0):
            S.box((xx, 0.14, z0 + 1), (xx + 0.35, 0.16, z1 - 1), **self.paint(srgb("#9E8C74"), 0.8))
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        # fountain: stone basin with dark water, a column
        for i in range(36):
            a0, a1 = 2 * math.pi * i / 36, 2 * math.pi * (i + 1) / 36
            for r0, r1, y0, y1 in ((3.2, 3.6, 0.14, 0.9),):
                pa = np.array([cx + r1 * math.cos(a0), 0, cz + r1 * math.sin(a0)])
                pb = np.array([cx + r1 * math.cos(a1), 0, cz + r1 * math.sin(a1)])
                S.quad(pa + UP * y0, pa + UP * y1, pb + UP * y1, pb + UP * y0, **self.spaint(srgb(STONE), 0.7))
                qa = np.array([cx + r0 * math.cos(a0), 0, cz + r0 * math.sin(a0)])
                qb = np.array([cx + r0 * math.cos(a1), 0, cz + r0 * math.sin(a1)])
                S.quad(qa + UP * y1, qb + UP * y1, pb + UP * y1, pa + UP * y1, **self.spaint(srgb(STONE) * 1.05, 0.6))
                S.quad(qb + UP * y0, qb + UP * y1, qa + UP * y1, qa + UP * y0, **self.spaint(srgb(STONE) * 0.9, 0.7))
                c = np.array([cx, 0, cz])
                self.water.tri(c + UP * 0.7, qb + UP * 0.7, qa + UP * 0.7)
        S.box((cx - 0.4, 0.14, cz - 0.4), (cx + 0.4, 3.2, cz + 0.4), **self.spaint(srgb(STONE), 0.6))
        S.box((cx - 0.9, 3.2, cz - 0.9), (cx + 0.9, 3.5, cz + 0.9), **self.spaint(srgb(STONE), 0.6))
        # rows of plane trees and market stalls
        for xx in np.arange(x0 + 3, x1 - 1, 6.0):
            for zz in (z0 + 2.5, z1 - 2.5):
                self.trees.append((xx, zz, rng.uniform(1.05, 1.25), "plane"))
        # market: two rows of stalls along the long axis, a cafe with parasols by the shops
        self.stalls = []
        k = 0
        for sx in (cx - 9.5, cx - 5.5, cx + 5.5, cx + 9.5):
            for sz in np.arange(z0 + 6.5, z1 - 5.5, 3.4):
                if abs(sz - cz) < 4.6 or (abs(sx - cx) > 8 and abs(sz - cz) < 8):
                    continue
                self.stall(sx, sz, srgb(AWNING[k % len(AWNING)]), k, facing=1 if sx < cx else -1)
                k += 1
        for j_ in range(7):
            px, pz = x0 + 3.0, z0 + 9.0 + j_ * 3.2
            self.parasol(px, pz, srgb(AWNING[(j_ + 1) % len(AWNING)]) if j_ % 2 else srgb("#F2ECE0"))
        # people: knots by the stalls and the fountain, strollers along the paths
        for (sx, sz) in self.stalls:
            for _ in range(int(rng.integers(1, 4))):
                self.people.append((sx + rng.uniform(-3.0, -1.9) * (1 if sx > cx else -1), sz + rng.uniform(-1.4, 1.4), int(rng.integers(0, 4)), rng.uniform(0, 2 * math.pi)))
        for _ in range(26):
            a = rng.uniform(0, 2 * math.pi)
            rr = rng.uniform(4.2, 5.5)
            self.people.append((cx + rr * math.cos(a), cz + rr * math.sin(a), int(rng.integers(0, 4)), rng.uniform(0, 2 * math.pi)))
        for _ in range(70):
            if rng.random() < 0.5:
                px, pz = rng.uniform(cx - 3.5, cx + 3.5), rng.uniform(z0 + 1, z1 - 1)
            else:
                px, pz = rng.uniform(x0 + 1, x1 - 1), rng.choice([z0 + rng.uniform(1, 4), z1 - rng.uniform(1, 4)])
            if (px - cx) ** 2 + (pz - cz) ** 2 < 16:
                continue
            self.people.append((px, pz, int(rng.integers(0, 4)), rng.uniform(0, 2 * math.pi)))
        for j_ in range(7):
            for k_ in range(int(rng.integers(1, 4))):
                a = rng.uniform(0, 2 * math.pi)
                self.people.append((x0 + 3.0 + 1.1 * math.cos(a), z0 + 9.0 + j_ * 3.2 + 1.1 * math.sin(a), int(rng.integers(0, 4)), rng.uniform(0, 2 * math.pi)))

    def stall(self, sx, sz, c, i, facing=1):
        S = self.solid
        self.stalls.append((sx, sz))
        S.box((sx - 1.0, 0.14, sz - 1.4), (sx + 1.0, 0.95, sz + 1.4), **self.paint(srgb("#8A6A4E"), 0.8))
        for px in (-1.0, 0.9):
            for pz in (-1.4, 1.3):
                S.box((sx + px, 0.14, sz + pz), (sx + px + 0.1, 2.3, sz + pz + 0.1), **self.paint(srgb("#E9E3D6"), 0.6))
        # pitched canvas roof, ridge along Z, in stripes of colour and cream
        nstripe = 6
        for k in range(nstripe):
            z0_, z1_ = sz - 1.6 + 3.2 * k / nstripe, sz - 1.6 + 3.2 * (k + 1) / nstripe
            cc = c if k % 2 == 0 else srgb("#F2ECE0")
            for side in (-1, 1):
                e0 = np.array([sx + side * 1.35, 2.2, z0_]); e1 = np.array([sx + side * 1.35, 2.2, z1_])
                r0 = np.array([sx, 2.75, z0_]); r1 = np.array([sx, 2.75, z1_])
                self.solid.centre = np.array([sx, 0.0, sz])
                S.quad(e0, e1, r1, r0, **self.paint(cc, 0.85, 0.4))
                self.solid.centre = None
        for zz in (sz - 1.6, sz + 1.6):
            S.tri(np.array([sx - 1.35, 2.2, zz]), np.array([sx + 1.35, 2.2, zz]), np.array([sx, 2.75, zz]), **self.paint(c * 0.9, 0.85))
        for k in range(5):
            gc = srgb(["#D9A441", "#B8433A", "#7FA046", "#E6D3A3", "#C46E4A"][(i + k) % 5])
            S.box((sx - 0.75, 0.95, sz - 1.25 + k * 0.5), (sx + 0.75, 1.15, sz - 0.85 + k * 0.5), **self.paint(gc, 0.9, 0.5))

    def parasol(self, px, pz, c, y0=0.14, R=1.35, table=True):
        S = self.solid
        S.cylinder(np.array([px, y0, pz]), UP, 0.04, 2.35, seg=5, **self.paint(srgb("#E9E3D6"), 0.5, 0, 17))
        top, n = np.array([px, y0 + 2.6, pz]), 8
        ring = [np.array([px + R * math.cos(2 * math.pi * k / n), y0 + 2.1, pz + R * math.sin(2 * math.pi * k / n)]) for k in range(n)]
        for k in range(n):
            a, b = ring[k], ring[(k + 1) % n]
            nrm = np.cross(b - a, top - a)
            if nrm[1] < 0:
                nrm = -nrm
            cc = c if k % 2 == 0 else (srgb("#F2ECE0") if self.rng.random() < 0.0 else c * 0.93)
            S.tri_n(a, b, top, nrm, **self.paint(cc, 0.85, 0.3, 17))
            S.tri_n(a, b, top, -nrm, **self.paint(cc * 0.6, 0.85, 0.0, 17))
        if table:
            S.cylinder(np.array([px, y0, pz]), UP, 0.42, 0.75, seg=10, **self.paint(srgb("#E9E3D6"), 0.5, 0, 17))

    def canal(self, x0, x1, z0, z1, bridges):
        S = self.solid
        wl = -1.4
        stone = srgb("#A89B86")
        S.box((x0, -2.2, z0), (x1, wl - 0.4, z1), **self.paint(srgb("#3b3a2f"), 0.9))
        for z, s in ((z0, 1), (z1, -1)):
            S.box((x0, -2.2, z - 0.5 if s > 0 else z), (x1, 0.15, z if s > 0 else z + 0.5), **self.spaint(stone, 0.8))
            S.box((x0, 0.15, z - 0.6 if s > 0 else z - 0.1), (x1, 0.35, z + 0.1 if s > 0 else z + 0.6), **self.spaint(stone * 1.08, 0.75))
        self.water.quad(np.array([x0, wl, z1]), np.array([x1, wl, z1]), np.array([x1, wl, z0]), np.array([x0, wl, z0]))
        # promenades along both quays
        S.box((x0, 0.0, z0 - 2.6), (x1, 0.16, z0 - 0.5), **self.paint(srgb(SIDEWALK), 0.9, 0, 3))
        S.box((x0, 0.0, z1 + 0.5), (x1, 0.16, z1 + 2.6), **self.paint(srgb(SIDEWALK), 0.9, 0, 3))
        for bx in bridges:
            bw = 9.0
            S.box((bx - bw / 2, -0.25, z0 - 1), (bx + bw / 2, 0.25, z1 + 1), **self.spaint(stone * 1.02, 0.8))
            for s in (-1, 1):
                S.box((bx + s * bw / 2 - (0.5 if s > 0 else 0), 0.25, z0 - 1), (bx + s * bw / 2 + (0.5 if s < 0 else 0), 1.25, z1 + 1),
                      **self.spaint(stone * 1.06, 0.75))
            # arch pier faces (dark under-bridge)
            S.box((bx - bw / 2 + 0.3, -1.6, z0 + 1.2), (bx + bw / 2 - 0.3, -0.25, z1 - 1.2), **self.spaint(stone * 0.6, 0.9))
        rng = self.rng
        for i in range(12):
            bx = rng.uniform(x0 + 6, x1 - 6)
            if any(abs(bx - b) < 9 for b in bridges):
                continue
            side = z0 + 1.6 if i % 2 == 0 else z1 - 1.6
            self.boats.append((bx, wl, side, rng.uniform(5.5, 8.0), srgb(["#2F5373", "#B8433A", "#E9E3D6", "#3F6B5A", "#D9A441"][i % 5])))

    def boat_meshes(self):
        S = self.solid
        for bx, wl, bz, L, col in self.boats:
            B = 2.1
            pts = []
            # hull as a tapered box: bow is +X
            y0, y1 = wl - 0.25, wl + 0.65
            def ring(y, shrink):
                hb = B / 2 * shrink
                return [np.array([bx - L / 2, y, bz - hb]), np.array([bx + L / 2 - 1.5, y, bz - hb]), np.array([bx + L / 2, y, bz]),
                        np.array([bx + L / 2 - 1.5, y, bz + hb]), np.array([bx - L / 2, y, bz + hb])]
            lo, hi = ring(y0, 0.8), ring(y1, 1.0)
            for i in range(5):
                a, b = lo[i], lo[(i + 1) % 5]
                c, d = hi[(i + 1) % 5], hi[i]
                S.quad(a, b, c, d, **self.paint(col, 0.4))
            deck = self.paint(srgb("#9C7A55"), 0.7)
            S.tri(hi[0], hi[4], hi[1], **deck); S.tri(hi[1], hi[4], hi[3], **deck); S.tri(hi[1], hi[3], hi[2], **deck)
            S.box((bx - L / 2 + 0.8, y1, bz - 0.7), (bx - L / 2 + 2.8, y1 + 1.1, bz + 0.7), **self.paint(srgb("#F2ECE0"), 0.5))
            S.box((bx - L / 2 + 0.7, y1 + 1.1, bz - 0.8), (bx - L / 2 + 2.9, y1 + 1.2, bz + 0.8), **self.paint(col * 0.8, 0.5))

    def lamp(self, x, z, h=4.2):
        S = self.solid
        iron = self.paint(srgb("#2C3230"), 0.45)
        S.box((x - 0.09, 0.15, z - 0.09), (x + 0.09, h, z + 0.09), **iron)
        S.box((x - 0.2, 0.15, z - 0.2), (x + 0.2, 0.6, z + 0.2), **iron)
        S.box((x - 0.32, h + 0.75, z - 0.32), (x + 0.32, h + 0.9, z + 0.32), **iron)
        self.lampglass.box((-0.24, h, -0.24), (0.24, h + 0.75, 0.24), (np.array([x, 0, z]), np.array([1.0, 0, 0]), UP, np.array([0, 0, 1.0])), bottom=True)
        self.lamps.append(np.array([x, h + 0.4, z]))


def build(seed=7):
    T = Town(seed)
    rng = T.rng
    half, sw = 3.3, 1.8                       # half roadway, sidewalk (narrow old-town streets)
    mhalf = 4.5                               # the main street is wider
    # Street centre lines (real metres).  X lines run north-south, Z lines east-west.
    xs = [-122.0, -84.0, -46.0, -8.0, 30.0, 68.0, 106.0]
    for k in (0, 1, 4, 5, 6):
        xs[k] += rng.uniform(-2, 2)
    canal = (41.0, 49.0)
    qn, qs = canal[0] - 5.5, canal[1] + 5.5  # quay road centre lines
    zn = [-130.0, -88.0, -46.0, -8.0, qn]
    zsouth = [qs, 92.0, 134.0]
    sq = (xs[2], xs[3], zn[2], zn[3])         # the market square block
    sq_z1 = sq[3] - half
    ch = (xs[2], xs[3], zn[3], zn[4])         # the church block south of it: the tower's shadow crosses the square
    near = lambda p: (sq[0] - 12 < p[0] < sq[1] + 12 and sq[2] - 12 < p[2] < sq[3] + 2) or abs(p[0] - xs[3]) < 9
    for i in range(len(xs) - 1):
        for zl in (zn, zsouth):
            for k in range(len(zl) - 1):
                za, zb = zl[k], zl[k + 1]
                if (xs[i], za) == (ch[0], ch[2]):
                    continue
                bx0 = xs[i] + (mhalf if i == 3 else half) + sw
                bx1 = xs[i + 1] - (mhalf if i + 1 == 3 else half) - sw
                if (xs[i], za) == (sq[0], sq[2]):
                    continue
                bz0, bz1 = za + half + sw, zb - half - sw
                cxm, czm = (xs[i] + xs[i + 1]) / 2, (za + zb) / 2
                tall = 1 if abs(cxm - xs[3]) < 25 and -50 < czm < 20 and rng.random() < 0.5 else 0
                T.block(bx0, bx1, bz0, bz1, near_square=near, tall=tall)
    T.church(ch[0] + half + sw, ch[1] - mhalf - sw, ch[2] + half + sw, ch[3] - half - sw)
    T.square(sq[0] + half, sq[1] - mhalf, sq[2] + half, sq_z1)
    T.canal(-400, 400, canal[0], canal[1], bridges=[xs[3], xs[5]])
    T.boat_meshes()
    # quay trees and lamps
    for x in np.arange(-140, 145, 9.0):
        if abs(x - xs[3]) < 7 or abs(x - xs[5]) < 7:
            continue
        T.trees.append((x + rng.uniform(-1, 1), canal[0] - 1.6, rng.uniform(0.95, 1.2), "plane"))
        if abs(x + 4.5 - xs[3]) > 7 and abs(x + 4.5 - xs[5]) > 7:
            T.trees.append((x + 4.5 + rng.uniform(-1, 1), canal[1] + 1.6, rng.uniform(0.95, 1.2), "plane"))
    for x in np.arange(-135, 140, 18.0):
        T.lamp(x + 4.5, canal[0] - 1.0)
        T.lamp(x + 13.5, canal[1] + 1.0)
    for z in np.arange(-125, 130, 16.0):
        if canal[0] - 3 < z < canal[1] + 3 or sq[2] < z < sq[3]:
            continue
        T.lamp(xs[3] - mhalf - 0.7, z)
        T.lamp(xs[3] + mhalf + 0.7, z + 8)
    sqx0, sqx1, sqz0, sqz1 = sq[0] + half, sq[1] - mhalf, sq[2] + half, sq_z1
    for z in np.arange(sqz0 + 3, sqz1, 8.0):
        T.lamp(sqx0 + 0.8, z)
        T.lamp(sqx1 - 0.8, z + 4)

    def loop(xa, xb, za, zb):
        """Clockwise seen from above, lanes 1.3 m right of each centre line (right-hand traffic)."""
        o = 1.5
        return [(xa + o, za + o), (xb - o, za + o), (xb - o, zb - o), (xa + o, zb - o)]
    T.car_loops = [loop(xs[3], xs[5], zn[2], qn), loop(xs[1], xs[3], zn[1], zn[2]), loop(xs[3], xs[6], zn[0], zn[3]),
                   loop(xs[0], xs[2], zn[3], qn), loop(xs[2], xs[5], qs, zsouth[2]), loop(xs[4], xs[6], zn[3], qn),
                   loop(xs[0], xs[3], qs, zsouth[1])]
    S = T.solid
    # fields beyond the town and a belt of trees, so the board never ends in frame
    S.box((-900, -0.45, -900), (900, -0.3, 900), **T.paint(srgb("#5E7A36"), 0.95, 0.4, 5))
    for _ in range(900):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(165, 330)
        x, z = r * math.cos(a), r * math.sin(a)
        if max(abs(x), abs(z)) < 152 or canal[0] - 4 < z < canal[1] + 4:
            continue
        T.trees.append((x, z, rng.uniform(0.8, 1.25), ["round", "round", "fir", "poplar", "birch", "fir"][rng.integers(6)]))
    S.box((-150, -0.3, -150), (150, 0.0, canal[0]), **T.paint(srgb(ASPHALT), 0.85, 0, 4))
    S.box((-400, -0.3, canal[0] - 9), (400, -0.02, canal[0]), **T.paint(srgb(ASPHALT), 0.85, 0, 4))
    S.box((-400, -0.3, canal[1]), (400, -0.02, canal[1] + 9), **T.paint(srgb(ASPHALT), 0.85, 0, 4))
    S.box((-150, -0.3, canal[1]), (150, 0.0, 150), **T.paint(srgb(ASPHALT), 0.85, 0, 4))
    # centre dashes on the main street, zebra crossings at the square
    for z in np.arange(-148, 148, 4.0):
        if sq[2] - half < z < sq[3] + half:
            continue
        S.box((xs[3] - 0.08, 0.0, z), (xs[3] + 0.08, 0.02, z + 2.0), **T.paint(srgb("#E8E4DA"), 0.7))
    for (cx, cz, along) in ((xs[3], sq[2] - 8, "x"), (xs[3], sq_z1 - 4, "x"), (sq[0] + 12, zn[3], "z"), (sq[0] + 12, qn, "z")):
        for k in range(-3, 4):
            hw = mhalf if along == "x" else half
            if along == "x":
                S.box((cx - hw, 0.0, cz + k * 0.9), (cx + hw, 0.02, cz + k * 0.9 + 0.5), **T.paint(srgb("#ECE8DE"), 0.7))
            else:
                S.box((cx + k * 0.9, 0.0, cz - hw), (cx + k * 0.9 + 0.5, 0.02, cz + hw), **T.paint(srgb("#ECE8DE"), 0.7))
    T.xs, T.zn, T.zsouth, T.sq, T.canal_z = xs, zn, zsouth, sq, canal
    street_dressing(T, xs, zn, zsouth, half, mhalf, sw, sq, sq_z1, canal, rng)
    return T


def street_dressing(T, xs, zn, zsouth, half, mhalf, sw, sq, sq_z1, canal, rng):
    """Parked cars on kerb sides no traffic lane uses, manholes, bollards, benches, bins and signs."""
    S = T.solid
    hw_x = lambda k: mhalf if k == 3 else half
    zlines = zn + zsouth
    occ = []                       # (axis, line, side, lo, hi) taken by a moving-car lane
    for lp in T.car_loops:
        (xa, za), (xb, _), (_, zb), _ = lp
        xa -= 1.5; za -= 1.5; xb += 1.5; zb += 1.5
        occ += [("x", xa, 1, za, zb), ("x", xb, -1, za, zb), ("z", za, 1, xa, xb), ("z", zb, -1, xa, xb)]

    def taken(axis, line, side, lo, hi):
        return any(a == axis and abs(l - line) < 0.5 and s == side and lo < h_ and hi > l_ for a, l, s, l_, h_ in occ)
    T.parked = []
    kinds = ["hatch", "hatch", "sedan", "estate", "van", "hatch", "sedan"]

    def park_run(axis, line, side, lo, hi, hw):
        if taken(axis, line, side, lo, hi) and hw < 4:
            return
        off = line + side * (hw - 1.12)
        s = lo
        while s < hi - 4.5:
            k = kinds[rng.integers(len(kinds))]
            L = {"hatch": 3.9, "sedan": 4.6, "estate": 4.6, "van": 4.9}[k]
            if rng.random() < 0.22:
                s += rng.uniform(4, 9)
                continue
            c = s + L / 2
            yaw = (0.0 if axis == "z" else math.pi / 2) + (math.pi if rng.random() < 0.5 else 0.0)
            pos = (c, off) if axis == "z" else (off, c)
            T.parked.append((pos[0], pos[1], yaw + rng.normal(0, 0.015), k, int(rng.integers(0, 64))))
            s += L + rng.uniform(0.6, 1.6)
    for k, X in enumerate(xs):
        for zl in (zn, zsouth):
            for j in range(len(zl) - 1):
                za, zb = zl[j] + half + 6.0, zl[j + 1] - half - 6.0
                if k == 3 and (sq[2] - 10 < (za + zb) / 2 < sq[3] + 10):
                    continue                        # main street past the square: crossings and the market
                for side in (-1, 1):
                    park_run("x", X, side, za, zb, hw_x(k))
    for Z in zlines:
        for k in range(len(xs) - 1):
            xa, xb = xs[k] + hw_x(k) + 6.0, xs[k + 1] - hw_x(k + 1) - 6.0
            for side in (-1, 1):
                if (Z == zn[-1] and side == 1) or (Z == zsouth[0] and side == -1):
                    continue                        # the canal side of the quay roads
                park_run("z", Z, side, xa, xb, half)
    # manholes along the street centre lines
    dark = T.paint(srgb("#3A3A38"), 0.55, 0, 10)
    for X in xs:
        for z in np.arange(-140, 140, 23.0) + rng.uniform(0, 8):
            if not (canal[0] - 4 < z < canal[1] + 4):
                S.add_indexed(*disc_mesh(np.array([X + rng.uniform(-1.2, 1.2), 0.012, z]), 0.42, 12), **dark)
    for Z in zlines:
        for x in np.arange(-140, 140, 23.0) + rng.uniform(0, 8):
            S.add_indexed(*disc_mesh(np.array([x, 0.012, Z + rng.uniform(-1.0, 1.0)]), 0.42, 12), **dark)
    # the square: bollards round its edge, benches facing the fountain, bins by the lamps
    x0, x1, z0, z1 = sq[0] + half, sq[1] - mhalf, sq[2] + half, sq_z1
    iron = T.paint(srgb("#2C3230"), 0.45, 0, 10)
    for x in np.arange(x0 + 0.6, x1, 1.6):
        for z in (z0 + 0.35, z1 - 0.35):
            S.cylinder(np.array([x, 0.14, z]), UP, 0.09, 0.85, seg=6, **iron)
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    for a in np.arange(0, 2 * math.pi, math.pi / 3) + 0.3:
        bx, bz = cx + 6.2 * math.cos(a), cz + 6.2 * math.sin(a)
        T.bench(bx - 0.2, 0.14, bz - 0.9, along_x=False)
    for p in T.lamps:
        if rng.random() < 0.4:
            S.cylinder(np.array([p[0] + 0.5, 0.15, p[2] + 0.4]), UP, 0.25, 0.9, seg=8, **T.paint(srgb("#3E5E4A"), 0.5, 0, 10))
    # street signs at a few corners
    for X in xs:
        for Z in zlines:
            if rng.random() < 0.3:
                px, pz = X + hw_x(xs.index(X)) + 0.4, Z + half + 0.4
                S.cylinder(np.array([px, 0.15, pz]), UP, 0.04, 2.6, seg=5, **T.paint(srgb("#8E9496"), 0.4, 0, 10))
                col = srgb(["#1F57A6", "#C8242B", "#F2F2F2"][rng.integers(3)])
                S.cylinder(np.array([px, 2.3, pz - 0.03]), np.array([0, 0, 1.0]), 0.32, 0.03, seg=12, **T.paint(col, 0.4, 0, 17))
    T.walk_rects = []


def tree_meshes(rng):
    """Two foam-clump tree shapes (rounded garden tree, tall plane tree) plus a trunk, in metres."""
    v, f = icosphere(3)
    out = {}
    for name, blobs, height in (("round", 7, 1.0), ("plane", 9, 1.35)):
        P, N, I = [], [], []
        n = 0
        r = np.random.default_rng(11 if name == "round" else 12)
        centres = [np.array([0, 4.6 * height, 0])]
        for _ in range(blobs - 1):
            a = r.uniform(0, 2 * math.pi)
            e = r.uniform(-0.3, 0.9)
            centres.append(np.array([math.cos(a) * 1.5, 4.6 * height + e * 1.6 * height, math.sin(a) * 1.5]))
        for _ in range(blobs + 4):
            a = r.uniform(0, 2 * math.pi)
            centres.append(np.array([math.cos(a) * 2.2, 4.6 * height + r.uniform(-0.6, 1.2) * height, math.sin(a) * 2.2]))
        for ci, c in enumerate(centres):
            rad = r.uniform(1.2, 1.7) if ci < blobs else r.uniform(0.6, 0.95) * (1.0 if name == "round" else 1.1)
            ph = r.uniform(0, 6, 6)
            bump = (1 + 0.10 * np.sin(v[:, 0] * 9 + ph[0]) * np.sin(v[:, 1] * 8 + ph[1]) * np.sin(v[:, 2] * 10 + ph[2])
                    + 0.06 * np.sin(v[:, 0] * 19 + ph[3]) * np.sin(v[:, 1] * 17 + ph[4]) * np.sin(v[:, 2] * 21 + ph[5]))
            p = c + v * rad * bump[:, None]
            P.append(p); N.append(v); I.append(f + n); n += len(v)
        canopy_tris = sum(len(x) for x in I)
        # trunk: 6-sided prism
        tp, tn, ti = [], [], []
        k = 6
        for i in range(k):
            a0, a1 = 2 * math.pi * i / k, 2 * math.pi * (i + 1) / k
            d0 = np.array([math.cos(a0), 0, math.sin(a0)]); d1 = np.array([math.cos(a1), 0, math.sin(a1)])
            rr = 0.22
            quad = [d0 * rr, d1 * rr, d1 * rr * 0.7 + UP * 4.2 * height, d0 * rr * 0.7 + UP * 4.2 * height]
            nn = (d0 + d1) / np.linalg.norm(d0 + d1)
            tp += quad; tn += [nn] * 4
            ti += [[n, n + 1, n + 2], [n, n + 2, n + 3]]
            n += 4
        P.append(np.array(tp)); N.append(np.array(tn)); I.append(np.array(ti, np.uint32))
        out[name] = (np.concatenate(P), np.concatenate(N), np.concatenate(I).astype(np.uint32), canopy_tris)
    return out
