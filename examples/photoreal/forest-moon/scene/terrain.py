"""The ground as a function: height, standing water and surface masks at any (x, z).

Geology: the stalk forest stands on a pahoehoe lava floor, the lowest ground for
kilometres (y near 0), where the cool damp air and the mist collect. North of it (-Z) the
land climbs in stepped lava flows. Two hundred metres up that slope hot carbonate water
wells out and has built a travertine fan back down toward the forest: rimstone dams with
level pools, each dam lobate and convex downhill, each outer face stepped again in
miniature (the way Mammoth and Pamukkale are), tall and narrow on the steep front, low
and wide where the fan's toe runs out at the forest edge (the "spring line" of
layout.py, where the runoff enters the forest). The fan sits on the rock wherever it
would stand higher than the rock, so its outline is not drawn by hand. Other spring
mounds stand further up the country; far ridges and a shield volcano close the horizon.

`evaluate(x, z, spacing)` leaves out detail finer than the sample spacing can carry.
"""
import numpy as np
from PIL import Image

from common import ASSETS, fbm2, hash01, smoothstep, vnoise2, worley2
import layout as L

Image.MAX_IMAGE_PIXELS = None

SPRING_Y = 0.30            # the sinter mound at the vents stands this far above the bench


# ----------------------------------------------------------------------------- scanned relief
class HeightMap:
    """A tileable scanned displacement map sampled bilinearly in world metres."""

    def __init__(self, rel, tile_m, amplitude_m):
        im = Image.open(ASSETS / rel)
        a = np.asarray(im)
        if a.ndim == 3:
            a = a[..., 0]
        a = a.astype(np.float32)
        a = (a - a.mean()) / (a.max() - a.min() + 1e-9)
        self.a = a
        self.tile = tile_m
        self.amp = amplitude_m

    def sample(self, x, z, rot=0.0, ox=0.0, oz=0.0):
        c, s = np.cos(rot), np.sin(rot)
        u = ((x * c - z * s) + ox) / self.tile
        v = ((x * s + z * c) + oz) / self.tile
        h, w = self.a.shape
        fx = (u % 1.0) * w - 0.5
        fy = (v % 1.0) * h - 0.5
        x0 = np.floor(fx).astype(np.int64); y0 = np.floor(fy).astype(np.int64)
        tx = (fx - x0).astype(np.float32); ty = (fy - y0).astype(np.float32)
        x1 = (x0 + 1) % w; y1 = (y0 + 1) % h
        x0 %= w; y0 %= h
        a = self.a
        return ((a[y0, x0] * (1 - tx) + a[y0, x1] * tx) * (1 - ty)
                + (a[y1, x0] * (1 - tx) + a[y1, x1] * tx) * ty) * self.amp

    def patchwork(self, x, z, seed):
        """Three rotated, offset copies blended by low-frequency weights: no visible tiling."""
        w1 = 0.5 + 0.5 * vnoise2(x / 3.7, z / 3.7, seed)
        w2 = 0.5 + 0.5 * vnoise2(x / 3.1 + 40, z / 3.1, seed + 1)
        w1 = smoothstep(0.35, 0.65, w1); w2 = smoothstep(0.35, 0.65, w2)
        a = self.sample(x, z, 0.0, 0.0, 0.0)
        b = self.sample(x, z, 1.1, 0.83, 1.71)
        c = self.sample(x, z, 2.3, 1.37, 0.29)
        return (a * (1 - w1) + b * w1) * (1 - w2) + c * w2


_maps = {}


def height_map(name):
    if name not in _maps:
        spec = {
            "lava": ("textures/dark_rock/dark_rock_disp_2k.png", 2.42, 0.16),
            "pitted": ("textures/seaside_rock/seaside_rock_disp_2k.png", 2.0, 0.07),
            "sinter": ("textures/coral_mud_01/coral_mud_01_disp_2k.png", 2.0, 0.05),
            "moss": ("textures/Moss002/Moss002_2K-PNG_Displacement.png", 1.2, 0.035),
        }[name]
        _maps[name] = HeightMap(*spec)
    return _maps[name]


# ----------------------------------------------------------------------------- fan profile tables
SOURCE = (-16.0, -212.0)   # where the water comes out (x, z)
SOURCE_Y = 30.8            # height of the vent mound's top


def _fan_tables():
    """Profile of the fan against distance from the source: slope, drop below the source,
    rimstone step height, and the running count of pool levels."""
    d = np.linspace(0, 1500, 15001)
    slope = np.interp(d, [0, 8, 22, 36, 112, 150, 176, 200, 260, 1500],
                      [0.02, 0.04, 0.16, 0.235, 0.22, 0.10, 0.045, 0.02, 0.012, 0.01])
    drop = np.concatenate([[0], np.cumsum((slope[1:] + slope[:-1]) * 0.5 * np.diff(d))])
    # low wide pools on the vent apron and on the toe, tall narrow ones on the front
    # height of the big dams: low on the vent apron and on the toe, man-high on the front
    # mean height of the dams: low on the vent apron and on the toe, knee to waist high on the front
    step = np.interp(d, [0, 12, 30, 112, 150, 180, 1500], [0.2, 0.3, 0.75, 0.9, 0.5, 0.24, 0.2])
    levels = np.concatenate([[0], np.cumsum((slope[1:] / step[1:] + slope[:-1] / step[:-1]) * 0.5 * np.diff(d))])
    return d, slope, drop, levels


FAN_D, FAN_SLOPE, FAN_DROP_TABLE, FAN_LEVELS = _fan_tables()

# Other spring mounds up the country: (x, z, height above the rock there, distance scale).
MOUNDS = []


def fan_distance(x, z):
    """Distance from the spring line (a segment), and how far to the side we are (0 centre, 1 abeam)."""
    dx = np.abs(x) - L.SPRING_HALF_WIDTH
    dxp = np.maximum(dx, 0.0)
    dz = L.SPRING_Z - z                      # positive downslope
    d = np.hypot(dxp, dz)
    side = np.clip(dxp / np.maximum(d, 1e-6), 0, 1)
    side = np.where(dz < 0, 1.0, side)
    return d, side, dz


# ----------------------------------------------------------------------------- the world function
def bench_edge(x):
    return L.SPRING_Z + 5.0 * vnoise2(x / 63.0, 0.37, 71) + 2.0 * vnoise2(x / 19.0, 4.1, 72)


def evaluate(x, z, spacing=0.1, stalks=None, track=None):
    """Returns a dict of arrays shaped like x: h, water (level, nan where dry), and masks."""
    x = np.asarray(x, np.float64); z = np.asarray(z, np.float64)
    out = {}

    # ---- rock: the forest floor, the stepped rise north of it, the far country
    q = bench_edge(x) - z                                   # distance past the forest edge, up the rise
    rock, hills = _rock_base(x, z, q)
    out["rise"] = smoothstep(4.0, 30.0, q)

    # ---- lava surface relief (bench and escarpment)
    lava = np.zeros_like(rock)
    near = 1 - smoothstep(250.0, 500.0, np.hypot(x, z))     # no fine relief far away
    if spacing <= 1.5:
        wx = x + 2.2 * vnoise2(x / 7.0, z / 7.0, 21) + 0.6 * vnoise2(x / 1.9, z / 1.9, 121)
        wz = z + 2.2 * vnoise2(x / 7.0 + 31.0, z / 7.0, 20) + 0.6 * vnoise2(x / 1.9, z / 1.9 + 17.0, 122)
        f1, f2, cid = worley2(wx / 4.6, wz / 4.6, seed=22)
        size = 0.35 + 0.65 * cid                              # every toe its own height
        lava += 0.46 * size * (1 - np.minimum(f1, 1) ** 2)    # big toes and tumuli
        cleft = smoothstep(0.02, 0.5, vnoise2(x / 9.0, z / 9.0, 123) + 0.3)
        lava -= 0.30 * cleft * smoothstep(0.10, 0.0, f2 - f1) # clefts between some of them
    if spacing <= 0.4:
        wx = x + 0.5 * vnoise2(x / 1.7, z / 1.7, 23) + 0.15 * vnoise2(x / 0.45, z / 0.45, 124)
        wz = z + 0.5 * vnoise2(x / 1.7 + 9.0, z / 1.7, 19) + 0.15 * vnoise2(x / 0.45, z / 0.45 + 5.0, 125)
        f1, f2, cid = worley2(wx / 1.25, wz / 1.25, seed=24)
        patch = smoothstep(-0.35, 0.25, vnoise2(x / 6.0, z / 6.0, 126))
        lava += 0.17 * patch * (0.3 + 0.7 * cid) * (1 - np.minimum(f1, 1) ** 2)
        lava -= 0.09 * patch * smoothstep(0.07, 0.0, f2 - f1) * smoothstep(0.3, 0.6, cid)
        # ropy festoons: arcs bunched across the flow direction
        ph = z * 0.9 + 2.6 * vnoise2(x / 2.4, z / 2.4, 25)
        lava += 0.035 * np.sin(ph * 9.0 + 3.0 * vnoise2(x / 0.9, z / 0.9, 26)) * smoothstep(-0.2, 0.5, vnoise2(x / 5.0, z / 5.0, 27))
    if spacing <= 0.12:
        lava += 0.030 * fbm2(x / 0.33, z / 0.33, 3, seed=28)
    out["lobe"] = lava.copy()
    rock_detail = near * lava
    if spacing <= 0.06:
        rock_detail = rock_detail + near * height_map("lava").patchwork(x, z, 31)
    if spacing <= 0.03:
        rock_detail = rock_detail + near * height_map("pitted").patchwork(x * 1.9, z * 1.9, 33) * 0.5

    # ---- hot pools, runoff channels, puddles on the bench
    thermal = np.zeros_like(rock)
    mineral = np.zeros_like(rock)
    water = np.full(rock.shape, np.nan)
    carve = np.zeros_like(rock)
    relief_keep = np.ones_like(rock)
    for (px, pz, pr, pd) in L.POOLS:
        rr = np.hypot(x - px, z - pz) / pr
        rr = rr * (1 + 0.13 * vnoise2(x / 1.3 + px, z / 1.3, 41) + 0.05 * vnoise2(x / 0.37, z / 0.37, 42))
        m = rr < 3.2
        if not m.any():
            continue
        bowl = -pd * (1 - smoothstep(0.0, 1.0, rr)) ** 1.5 - 0.10 * (1 - smoothstep(0.75, 1.08, rr))
        rim = 0.13 * np.exp(-((rr - 1.18) / 0.22) ** 2)      # raised sinter lip
        carve += np.where(m, bowl + rim, 0)
        relief_keep *= np.where(m, smoothstep(0.7, 1.7, rr), 1)
        thermal = np.maximum(thermal, np.where(m, 1 - smoothstep(0.55, 2.3, rr), 0))
        mineral = np.maximum(mineral, np.where(m, 1 - smoothstep(1.2, 2.9, rr), 0))
    chan_water = np.zeros_like(rock)
    for pts, hw in L.CHANNELS:
        bb = (x > pts[:, 0].min() - 6) & (x < pts[:, 0].max() + 6) & (z > pts[:, 1].min() - 6) & (z < pts[:, 1].max() + 6)
        if not bb.any():
            continue
        d = np.full(rock.shape, 99.0); fr_ = np.zeros(rock.shape)
        dd, ff = L.polyline_distance(x[bb], z[bb], pts)
        d[bb] = dd; fr_[bb] = ff
        d = d + 0.18 * vnoise2(x / 0.9, z / 0.9, 51) + 0.07 * vnoise2(x / 0.23, z / 0.23, 52)
        trough = -0.16 * (1 - smoothstep(0.0, hw, d)) + 0.035 * np.exp(-((d - hw * 1.25) / (0.3 * hw)) ** 2)
        carve += trough
        relief_keep *= smoothstep(hw * 0.3, hw * 2.2, d)
        thermal = np.maximum(thermal, (1 - smoothstep(hw * 0.6, hw * 3.2, d)) * (1.0 - 0.45 * fr_))
        mineral = np.maximum(mineral, (1 - smoothstep(hw * 1.0, hw * 3.6, d)) * 0.9)
        chan_water = np.maximum(chan_water, 1 - smoothstep(hw * 0.75, hw * 0.95, d))
    puddle = np.zeros_like(rock)
    for (px, pz, pr) in L.PUDDLES:
        rr = np.hypot(x - px, z - pz) / pr
        m = rr < 2.0
        if not m.any():
            continue
        rr = rr * (1 + 0.22 * vnoise2(x / 0.5 + px, z / 0.5, 61) + 0.08 * vnoise2(x / 0.13, z / 0.13, 62))
        dip = -0.085 * (1 - smoothstep(0.1, 1.15, rr))
        carve += np.where(m, dip, 0)
        relief_keep *= np.where(m, 0.35 + 0.65 * smoothstep(0.5, 1.5, rr), 1)
        puddle = np.maximum(puddle, np.where(m, 1 - smoothstep(0.9, 1.3, rr), 0))

    h_rock = rock + rock_detail * relief_keep + carve

    # ---- travertine: the fan from the source down to the forest edge, and the other mounds
    d_raw = np.hypot(x - SOURCE[0], z - SOURCE[1])
    ang = np.arctan2(x - SOURCE[0], z - SOURCE[1])            # 0 = straight down the fan (+Z)
    side = np.clip(np.abs(ang) / 1.25, 0, 1)                  # 0 on the axis, 1 abeam of the source
    finger = fbm2(ang * 3.2, d_raw / 140.0, 3, seed=80)      # lobes along old flow paths
    wob = 1 + 0.12 * fbm2(x / 47.0, z / 47.0, 3, seed=81) + 0.20 * finger * smoothstep(30.0, 110.0, d_raw) + 0.55 * side ** 2.2
    d_fan = d_raw * wob
    # the toe runs out at the forest edge: south of it the surface falls away faster and
    # goes under the forest floor within a few metres
    south = z - (bench_edge(x) - 5.0) + 3.0 * fbm2(x / 15.0, z / 15.0, 3, seed=87)
    d_fan = d_fan + 9.0 * 0.5 * (south + np.sqrt(south * south + 4.0))
    # big tiers: broad pool fields between steeper cascades
    tier = d_fan / 41.0 + 0.6 * fbm2(x / 70.0, z / 70.0, 3, seed=84)
    tf = tier - np.floor(tier)
    fan = SOURCE_Y - np.interp(d_fan, FAN_D, FAN_DROP_TABLE) - 1.5 * (smoothstep(0.0, 0.3, tf) - tf) * smoothstep(20.0, 50.0, d_fan) * (1 - smoothstep(150.0, 185.0, d_fan))
    fan += 0.6 * fbm2(x / 31.0, z / 31.0, 3, seed=82) * smoothstep(8.0, 40.0, d_fan) * (1 - smoothstep(160.0, 200.0, d_fan))
    top = np.full(fan.shape, SOURCE_Y)
    for mi, (mx, mz, mh, mscale) in enumerate(MOUNDS):
        dm = np.hypot(x - mx, z - mz)
        near_m = dm < 700.0 / mscale
        if not near_m.any():
            continue
        qm = bench_edge(np.array([mx])) - mz
        mtop = float(_rock_base(np.array([mx]), np.array([mz]), qm)[0][0]) + mh
        dmw = dm * mscale * (1 + 0.16 * fbm2(x / 60.0 + mi, z / 60.0, 3, seed=85 + mi)) + 6.0
        rm = 430.0 / mscale
        fm = mtop - np.interp(dmw, FAN_D, FAN_DROP_TABLE) + 0.6 * fbm2(x / 37.0, z / 37.0, 3, seed=88 + mi) \
            - 60.0 * smoothstep(0.65 * rm, 1.25 * rm, dm)
        fm = np.where(near_m, fm, -1e6)
        top = np.where(fm > fan, mtop, top)
        fan = np.maximum(fan, fm)
    # the main fan fills the gully the water found: under it the rock lies a little lower
    sector = (1 - smoothstep(0.62, 0.95, side + 0.12 * fbm2(x / 19.0, z / 19.0, 3, seed=86))) * (1 - smoothstep(196.0, 214.0, d_fan)) \
        * (1 - smoothstep(-10.0, 0.0, south))
    fill = 1.2 + 2.6 * np.sin(np.pi * np.clip(d_fan / 200.0, 0, 1)) ** 0.7
    h_rock = h_rock - sector * np.maximum(h_rock - (fan - fill), 0.0) * main_fan(top)
    over = fan - h_rock + 0.7 * fbm2(x / 8.0, z / 8.0, 3, seed=83) * smoothstep(3.0, 20.0, d_raw)
    trav = smoothstep(-0.05, 0.25, over)
    out["fan_smooth"] = fan
    out["over"] = over

    # ---- rimstone. A dam is a level line of (height + lobes): lobes of every size bulge it
    # downhill, and the levels themselves are unevenly spaced, so a knee-high dam with a
    # wide pool sits next to a stack of ankle-high ones.
    d_eq = np.interp(top - fan, FAN_DROP_TABLE, FAN_D)        # where the unperturbed profile has this drop
    lev = np.interp(d_eq, FAN_D, FAN_LEVELS)                 # increases downhill
    steep = smoothstep(0.05, 0.12, np.interp(d_eq, FAN_D, FAN_SLOPE))
    size = 0.35 + 0.65 * smoothstep(-0.5, 0.5, fbm2(x / 23.0, z / 23.0, 3, seed=90))   # where the big lobes are
    bump = (_dome(x, z, 9.5, 91) * size + _dome(x, z, 3.4, 92) * (1.15 - size) * 0.6 + 0.25 * _dome(x, z, 1.3, 89) * steep)
    t = -lev + 1.45 * bump + 0.35 * fbm2(x / 7.0, z / 7.0, 3, seed=93)   # t increases uphill
    tw = _level_warp(t)
    k = np.floor(tw); f = tw - k
    lev_to_h = lambda kk: top - np.interp(np.interp(-_level_unwarp(kk), FAN_LEVELS, FAN_D), FAN_D, FAN_DROP_TABLE)
    w_k = lev_to_h(k)                                         # crest and water level of this dam
    w_below = lev_to_h(k - 1)
    step_h = np.maximum(w_k - w_below, 0.03)
    d_max = np.clip(0.5 * step_h, 0.05, 0.55) * (0.5 + 0.8 * hash01(k.astype(np.int64), 5))
    f_r = np.clip((0.13 + 0.09 * steep) * (1 + 0.5 * fbm2(x / 6.0, z / 6.0, 2, seed=94)), 0.06, 0.4)   # share of a level that is face
    pool_u = np.clip((f - f_r) / (1 - f_r), 0, 1)
    depth = d_max * smoothstep(0.0, 0.25, pool_u) * (1 - 0.6 * smoothstep(0.7, 1.0, pool_u))
    lip = 0.025 * np.exp(-((f - f_r) / 0.02) ** 2)
    pool_h = w_k + lip - depth
    uf = np.clip(f / f_r, 0, 1)
    d_back = 0.4 * np.clip(0.5 * np.maximum(w_below - lev_to_h(k - 2), 0.03), 0.05, 0.55) * (0.5 + 0.8 * hash01((k - 1).astype(np.int64), 5))
    foot = w_below - d_back
    # the face: flowstone bulging over the pool below, fluted where it dripped, with a few
    # uneven ledges of its own
    if spacing <= 0.16:
        uf = np.clip(uf + 0.22 * (_dome(x, z, 0.27, 95) - 0.45) * np.sin(np.pi * uf), 0, 1)
    shape = 1 - (1 - uf) ** 2.6
    if spacing <= 0.09:
        n_steps = 2.0 + np.floor(5.0 * hash01(k.astype(np.int64), 6))
        s2 = shape * n_steps + 0.7 * _dome(x, z, 0.4, 96)
        shape = np.clip(shape * 0.5 + 0.5 * (np.floor(s2) + smoothstep(0.45, 1.0, s2 - np.floor(s2))) / n_steps, 0, 1.03)
    face_h = foot + (w_k + 0.02 - foot) * shape
    on_face = f < f_r
    terr = np.where(on_face, face_h, pool_h)
    if spacing <= 0.06:
        terr = terr + height_map("sinter").patchwork(x, z, 96) * (0.3 + 0.5 * on_face)
    face = np.where(on_face, 1.0, 0.0) * (1 - smoothstep(0.85, 1.0, uf) * 0.5)
    # activity: where water still runs. Old lobes stand dry, grey and softened by weather.
    main = top == SOURCE_Y
    act = 0.26 + 0.85 * fbm2(x / 55.0, z / 55.0, 3, seed=97) + 0.3 * fbm2(x / 13.0, z / 13.0, 3, seed=98) \
        - 0.9 * side ** 1.5 * main + 0.3 * np.exp(-(ang / 0.35) ** 2) * main - 0.5 * np.maximum(finger, 0) * smoothstep(60.0, 150.0, d_raw)
    active = smoothstep(-0.10, 0.02, act)
    if spacing <= 0.5:
        soften = 0.3 * (1 - active)
        terr = terr * (1 - soften) + (fan + 0.25 * step_h) * soften
    # in places the staircase is buried under one sheet of flowstone: smooth bulging
    # drapery, fluted down the fall line, with no pools
    drape = smoothstep(0.18, 0.42, fbm2(x / 34.0, z / 34.0, 3, seed=102) - 0.25 * (1 - steep)) * active
    if spacing <= 0.5:
        flute = 0.10 * _dome(x * 1.0, z * 0.33, 0.55, 103) + 0.35 * fbm2(x / 5.0, z / 5.0, 3, seed=104)
        drape_h = fan + 0.55 * step_h * 0 + 0.45 + flute + 0.5 * _dome(x, z, 6.0, 105)
        terr = terr * (1 - drape) + drape_h * drape
    fan_water = np.where((active > 0.5) & ~on_face & (drape < 0.35), w_k - 0.012, np.nan)
    fan_water = np.where(fan_water > terr - 0.003, fan_water, np.nan)
    face = np.maximum(face, drape)

    # ---- combine rock and fan
    h = np.where(over > 0.25, terr, np.where(over < -0.05, h_rock, h_rock * (1 - trav) + terr * trav))
    # edge of the fan thins to a crust: never let the terraced surface dive under the rock
    h = np.maximum(h, np.where(trav > 0, h_rock - 0.02, -1e9))
    water = np.where(trav > 0.9, fan_water, water)
    mineral = np.maximum(mineral, trav)
    thermal = np.maximum(thermal * (1 - trav), trav * active * (0.25 + 0.75 * np.maximum(face, 1 - smoothstep(0.0, 0.25, pool_u))))

    # bench standing water
    for (px, pz, pr, pd) in L.POOLS:
        rr = np.hypot(x - px, z - pz)
        m = rr < pr * 1.6
        if m.any():
            lvl = _pool_level(px, pz, pr)
            water = np.where(m, lvl, water)
    for (px, pz, pr) in L.PUDDLES:
        m = np.hypot(x - px, z - pz) < pr * 1.45
        if m.any():
            water = np.where(m & np.isnan(water), puddle_level(px, pz), water)
    out["puddle"] = puddle
    out["chan_water"] = chan_water

    # ---- masks
    slope_hint = np.abs(out["lobe"])                        # cheap stand-in; real slope is taken from the mesh
    moss_n = 0.55 * fbm2(x / 9.0, z / 9.0, 4, seed=101) + 0.45 * fbm2(x / 1.7, z / 1.7, 3, seed=102)
    moss = smoothstep(-0.18, 0.22, moss_n + 0.25 * (out["lobe"] - 0.2))
    moss *= (1 - smoothstep(0.05, 0.5, mineral)) * (1 - smoothstep(0.1, 0.45, thermal)) * (1 - puddle)
    moss *= 1 - 0.55 * smoothstep(25.0, 120.0, q)           # thinner up the dry rise
    gravel = smoothstep(0.05, -0.2, out["lobe"] - 0.12 + 0.25 * fbm2(x / 2.9, z / 2.9, 3, seed=103)) * (1 - mineral)
    wet = np.clip(0.35 + 0.4 * gravel + puddle + chan_water + 0.5 * thermal + 0.25 * fbm2(x / 6.0, z / 6.0, 3, seed=104), 0, 1)
    out.update(h=h, water=water, moss=moss, mineral=mineral, thermal=thermal, wet=wet, gravel=gravel,
               face=np.where(trav > 0.5, face, 0.0), active=np.where(trav > 0.5, active, 0.0),
               pool_id=hash01(k.astype(np.int64), 7), trav=trav,
               q=q, d_fan=d_fan)

    # ---- stalk bases: holdfast mounds and litter aprons
    litter = np.zeros_like(h)
    if stalks is not None and spacing <= 0.5:
        litter, mound = _stalk_fields(x, z, stalks)
        dry = 1 - np.clip(puddle + chan_water + smoothstep(0.3, 0.8, mineral), 0, 1)
        out["h"] = h + mound * dry
        litter *= dry
    out["litter"] = litter
    return out


def main_fan(top):
    return (top == SOURCE_Y).astype(float)


def _rock_base(x, z, q):
    """Large-scale rock height (no surface relief) and the forest-floor hills on their own."""
    qs = 0.5 * (q + np.sqrt(q * q + 64.0))                  # soft foot of the rise
    u = np.clip(qs / 300.0, 0, 1)
    rise = 34.0 * (3 * u * u - 2 * u ** 3) ** 0.8 + 0.035 * np.maximum(qs - 300.0, 0)
    hills = 0.9 * fbm2(x / 75.0, z / 75.0, 3, seed=3) + 0.35 * fbm2(x / 17.0, z / 17.0, 3, seed=4)
    floor_w = 1 - smoothstep(0.0, 40.0, q)
    rock = hills * (0.4 + 0.6 * floor_w) + rise
    # flow-unit ledges: the rise is a stack of lava flows, each with a steep front
    on_rise = smoothstep(4.0, 26.0, q) * (1 - smoothstep(280.0, 420.0, q))
    led = rock / 3.1 + 0.5 * fbm2(x / 23.0, z / 23.0, 3, seed=9)
    fr = led - np.floor(led)
    rock = rock + on_rise * 1.4 * (smoothstep(0.0, 0.22, fr) - fr)
    # the ground also climbs away east, west and south of the forest floor
    rock = rock + 0.05 * np.maximum(np.abs(x) - 150.0, 0) ** 1.15 + 0.04 * np.maximum(z - 140.0, 0) ** 1.15
    # the far country
    r_far = np.hypot(x, z + 200.0)
    far = smoothstep(450.0, 2600.0, r_far)
    ridges = fbm2(x / 900.0, z / 900.0, 5, seed=12, ridged=True)
    rock = rock + far * (260.0 * np.maximum(ridges + 0.15, 0) ** 1.6 + 70.0 * fbm2(x / 260.0, z / 260.0, 4, seed=13))
    rock = rock + smoothstep(150.0, 600.0, r_far) * 5.0 * fbm2(x / 130.0, z / 130.0, 4, seed=16)
    # a shield volcano left of the giant and a long caldera wall to the right
    rock = rock + 700.0 * np.exp(-(((x + 2300.0) / 1500.0) ** 2 + ((z + 4600.0) / 1300.0) ** 2))
    wall = np.exp(-((z + 3900.0 + 0.35 * (x - 1500.0)) / 420.0) ** 2) * smoothstep(300.0, 1500.0, x) * (1 - smoothstep(4200.0, 5600.0, x))
    rock = rock + 360.0 * wall * (0.75 + 0.25 * fbm2(x / 160.0, z / 160.0, 3, seed=15))
    return rock, hills


# Uneven spacing of the dam levels: a monotone warp of the level coordinate.
_LW_T = np.linspace(-900.0, 60.0, 96001)
_LW_W = _LW_T + 0.22 * np.sin(1.7 * _LW_T + 1.0) + 0.05 * np.sin(4.3 * _LW_T + 2.0) + 0.55 * np.sin(0.47 * _LW_T + 0.4) + 1.6 * np.sin(0.11 * _LW_T + 2.2)


def _level_warp(t):
    return np.interp(t, _LW_T, _LW_W)


def _level_unwarp(w):
    return np.interp(w, _LW_W, _LW_T)


def _lobes(x, z, cell, seed):
    """Domes of every size: a cell pattern in which each cell has its own strength, so a
    few dams bulge far out and many barely show."""
    warp = 0.45 * vnoise2(x / (cell * 2.3), z / (cell * 2.3), seed + 50)
    warp2 = 0.45 * vnoise2(x / (cell * 2.3) + 19.0, z / (cell * 2.3), seed + 51)
    f1, f2, cid = worley2(x / cell + warp, z / cell + warp2, seed=seed)
    dome = np.sqrt(np.maximum(0.0, 1 - np.minimum(f1 * 1.1, 1) ** 2))
    # a cell's strength fades out at its border, so neighbours of different strength meet smoothly
    return dome * (0.15 + 0.85 * cid ** 1.5) * smoothstep(0.0, 0.2, f2 - f1)


def _dome(x, z, cell, seed):
    warp = 0.35 * vnoise2(x / (cell * 2.7), z / (cell * 2.7), seed + 50)
    f1, _, _ = worley2(x / cell + warp, z / cell - warp, seed=seed)
    return np.sqrt(np.maximum(0.0, 1 - np.minimum(f1 * 1.15, 1) ** 2))


def _hills(x, z):
    return 0.9 * fbm2(x / 75.0, z / 75.0, 3, seed=3) + 0.35 * fbm2(x / 17.0, z / 17.0, 3, seed=4)


def puddle_level(px, pz):
    """A rain puddle stands a few centimetres under the smooth bench at its centre."""
    return float(_hills(np.array([px]), np.array([pz]))[0]) - 0.035


def _pool_level(px, pz, pr):
    """Water level of a bench pool: just under its lip."""
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    # the lip stands on the bench hills; sample the smooth bench under it
    xs = px + pr * 1.18 * np.cos(ang); zs = pz + pr * 1.18 * np.sin(ang)
    base = _hills(xs, zs)
    return float(base.min()) + 0.02


def _stalk_fields(x, z, stalks, reach=2.2):
    """Litter weight and holdfast mound height from nearby stalk bases (grid-binned)."""
    sx, sz, sr = stalks["x"], stalks["z"], stalks["r"]
    litter = np.zeros(x.shape); mound = np.zeros(x.shape)
    fx = x.reshape(-1); fz = z.reshape(-1)
    lit = litter.reshape(-1); mnd = mound.reshape(-1)
    x0, x1, z0, z1 = fx.min() - reach, fx.max() + reach, fz.min() - reach, fz.max() + reach
    sel = (sx > x0) & (sx < x1) & (sz > z0) & (sz < z1)
    sx, sz, sr = sx[sel], sz[sel], sr[sel]
    if sx.size == 0:
        return litter, mound
    # sort query points into coarse cells so each stalk only touches a few of them
    cell = reach
    ci = np.floor((fx - x0) / cell).astype(np.int64); cj = np.floor((fz - z0) / cell).astype(np.int64)
    ncx = int(ci.max()) + 1
    key = cj * ncx + ci
    order = np.argsort(key, kind="stable")
    ks = key[order]
    starts = np.searchsorted(ks, np.arange(ks[-1] + 2))
    for bx, bz, br in zip(sx, sz, sr):
        i0 = int((bx - x0) // cell); j0 = int((bz - z0) // cell)
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                ii, jj = i0 + di, j0 + dj
                if ii < 0 or jj < 0 or ii >= ncx:
                    continue
                kk = jj * ncx + ii
                if kk + 1 >= len(starts):
                    continue
                idx = order[starts[kk]:starts[kk + 1]]
                if idx.size == 0:
                    continue
                r = np.hypot(fx[idx] - bx, fz[idx] - bz)
                s = br / 0.16                                  # scale with trunk radius
                mnd[idx] = np.maximum(mnd[idx], 0.20 * s * np.exp(-(r / (0.55 * s + 0.2)) ** 2))
                lit[idx] = np.maximum(lit[idx], np.exp(-(r / (1.1 * s + 0.4)) ** 2))
    return litter, mound


# ----------------------------------------------------------------------------- debug picture
if __name__ == "__main__":
    import sys
    from common import GEN
    for name, (x0, x1, z0, z1, sp) in {"bench": (-60, 60, -60, 70, 0.1), "fan": (-260, 260, -420, 40, 0.5),
                                        "head": (-32, 32, -64, -8, 0.05), "path": (-30, -6, 36, 62, 0.02),
                                        "slope": (-400, 400, -700, 100, 1.0), "front": (-70, 50, -130, -30, 0.08),
                                        "far": (-6000, 6000, -7000, 3000, 12.0)}.items():
        if len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue
        xs = np.arange(x0, x1, sp); zs = np.arange(z0, z1, sp)
        X, Z = np.meshgrid(xs, zs)
        e = evaluate(X, Z, sp)
        h = e["h"]
        gy, gx = np.gradient(h, sp)
        shade = np.clip(0.5 + 0.9 * (gx * 0.7 - gy * 0.5) / np.sqrt(1 + gx * gx + gy * gy), 0, 1)
        rgb = np.stack([shade] * 3, -1)
        rgb = rgb * (1 - 0.5 * e["moss"][..., None]) + 0.5 * e["moss"][..., None] * np.array([0.3, 0.6, 0.2]) * shade[..., None]
        rgb = rgb * (1 - 0.4 * e["thermal"][..., None]) + 0.4 * e["thermal"][..., None] * np.array([1.0, 0.5, 0.1])
        wet = ~np.isnan(e["water"]) & (e["water"] > h)
        rgb[wet] = rgb[wet] * 0.3 + np.array([0.1, 0.5, 0.8]) * 0.7
        GEN.mkdir(exist_ok=True)
        Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(GEN / f"debug_terrain_{name}.png")
        print(name, h.shape, "h range %.1f .. %.1f" % (h.min(), h.max()), "wet %.3f" % wet.mean())
