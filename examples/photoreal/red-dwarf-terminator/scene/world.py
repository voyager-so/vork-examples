"""The terminator world as functions of position.

x points at the star (sunward, +X); the night side is -X; y is up; z is across the valley.
A meltwater river leaves the night-side ice and braids down a basalt valley toward the light,
losing itself to evaporation and salt on the way. The film site is near the origin, where an
old lava ridge crosses the valley floor and the stream slips through a notch in it.

Every function takes numpy arrays of x and z in metres and is deterministic.
"""
import numpy as np

from common import fbm2, ridged2, value_noise2, smoothstep, PLANET_RADIUS

REGIONAL_SLOPE = 0.004        # the valley floor falls 4 m per km toward the star
WATER_DROP = 0.24             # water table below the smooth bar surface, metres

# ---------------------------------------------------------------- the valley
def valley_center(x):
    x = np.asarray(x, dtype=np.float64)
    return 170.0 * np.sin(x / 2300.0 + 0.35) + 60.0 * np.sin(x / 760.0 - 0.6) - (170.0 * np.sin(0.35) + 60.0 * np.sin(-0.6))


def base_slope(x):
    """Long profile of the valley floor."""
    x = np.asarray(x, dtype=np.float64)
    near = -REGIONAL_SLOPE * np.clip(x, -12000.0, 14000.0)
    far_day = -0.0012 * np.maximum(x - 14000.0, 0.0)                 # the salt pans beyond
    return near + far_day


def valley_half_width(x):
    return 430.0 + 0.045 * np.maximum(x, 0.0)                        # the valley widens toward the day side


def wall_mask(x, z):
    """0 on the valley floor, 1 on the plateau; ragged with side canyons."""
    d = np.abs(z - valley_center(x))
    rag = 300.0 * fbm2(x / 1900.0, z / 1900.0, 4, seed=41) + 110.0 * fbm2(x / 430.0, z / 430.0, 3, seed=42)
    half = valley_half_width(x)
    return smoothstep(half, half + 520.0, d + rag)


FLOW = 34.0                    # thickness of one basalt flow, metres: the step of every mesa


def mesa_profile(g, cap, tiers=True):
    """Height from an edge field g (0 at the foot of the talus, rising inward).
    A talus apron at the angle of repose, a cliffed caprock, then a set-back second tier."""
    h = cap * (0.52 * smoothstep(0.0, 0.040, g) + 0.48 * smoothstep(0.040, 0.046, g))
    if tiers:
        h = h + FLOW * (0.5 * smoothstep(0.105, 0.125, g) + 0.5 * smoothstep(0.125, 0.130, g))
        h = h + FLOW * (0.5 * smoothstep(0.22, 0.245, g) + 0.5 * smoothstep(0.245, 0.25, g))
    return h


def mesa_field(x, z):
    """Edge field of the dissected plateau: positive inside a mesa."""
    wx = x + 1500.0 * fbm2(x / 6500.0, z / 6500.0, 3, seed=46)
    wz = z + 1500.0 * fbm2(x / 6500.0 + 40.0, z / 6500.0, 3, seed=47)
    f = fbm2(wx / 7800.0, wz / 7800.0, 6, seed=43)
    canyons = 0.3 * smoothstep(0.6, 0.9, ridged2(wx / 6000.0, wz / 6000.0, 2, seed=44))
    w = wall_mask(x, z)
    g = f + 0.62 * (w - 0.55) - 1.6 * canyons
    # alcoves and buttresses: the cliff line is never straight
    g = g + 0.016 * fbm2(x / 260.0, z / 260.0, 3, seed=50) + 0.007 * fbm2(x / 70.0, z / 70.0, 3, seed=51)
    g = g - 0.55 * smoothstep(9000.0, 21000.0, x)                    # the plateau breaks up toward the day side
    return g


def plateau(x, z):
    g = mesa_field(x, z)
    level = FLOW * (2.0 + np.floor(2.99 * smoothstep(-0.35, 0.35, fbm2(x / 17000.0, z / 17000.0, 3, seed=48))))
    h = mesa_profile(g, level)
    # gullies down the talus, rubble on the benches
    talus = smoothstep(0.0, 0.02, g) * (1.0 - smoothstep(0.036, 0.046, g))
    h = h - talus * 7.0 * ridged2(x / 140.0, z / 140.0, 3, seed=49) + 1.6 * fbm2(x / 90.0, z / 90.0, 4, seed=45) * smoothstep(0.0, 0.05, g)
    return np.maximum(h, 0.0), g


BUTTES = [  # x, z, radius, cap height: outliers on the valley floor, placed to throw shadows across the reveal
    (1480.0, -330.0, 230.0, 2 * FLOW), (2550.0, 560.0, 360.0, 3 * FLOW), (930.0, 395.0, 120.0, FLOW),
    (4300.0, -1150.0, 520.0, 4 * FLOW), (-950.0, -440.0, 280.0, 2 * FLOW), (7200.0, 1650.0, 700.0, 5 * FLOW),
    (11500.0, -1500.0, 900.0, 4 * FLOW), (16500.0, 700.0, 1300.0, 5 * FLOW), (24000.0, -2600.0, 1800.0, 6 * FLOW),
    (31000.0, 1900.0, 2300.0, 6 * FLOW),
]


def buttes(x, z):
    h = np.zeros(np.broadcast(x, z).shape)
    for i, (bx, bz, r, top) in enumerate(BUTTES):
        d = np.hypot((x - bx) / 1.3, z - bz) / r + 0.30 * fbm2(x / (0.9 * r), z / (0.9 * r), 5, seed=300 + i) + 0.05 * fbm2(x / 40.0, z / 40.0, 3, seed=340 + i)
        g = (1.0 - d) * 0.12
        body = mesa_profile(g, top, tiers=False)
        talus = smoothstep(0.0, 0.02, g) * (1.0 - smoothstep(0.036, 0.046, g))
        body = body - talus * 0.07 * top * ridged2(x / (0.3 * r), z / (0.3 * r), 3, seed=320 + i)
        h = np.maximum(h, body)
    return h


ICE_EDGE = -9000.0


def ice_surface(x, z):
    """The night-side ice sheet: a Vialov dome rising from a ragged front."""
    front = ICE_EDGE + 900.0 * fbm2(z / 5200.0, x / 52000.0, 4, seed=81) + 220.0 * fbm2(z / 700.0, x / 7000.0, 3, seed=82)
    d = np.maximum(front - x, 0.0)
    return np.where(d > 0, 3.3 * np.sqrt(d) + 12.0 * smoothstep(0.0, 60.0, d), -1e6)


def regional(x, z, with_ice=False):
    x = np.asarray(x, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
    w = wall_mask(x, z)
    plat, g = plateau(x, z)
    rock = base_slope(x) + plat + buttes(x, z) * (1.0 - smoothstep(0.0, 0.03, g))
    ice = ice_surface(x, z) + base_slope(np.full_like(x, ICE_EDGE))
    h = np.maximum(rock, ice)
    if with_ice:
        return h, (ice > rock)
    return h


# ---------------------------------------------------------------- the valley floor
def belt(x, z):
    """Activity of the braid belt: 1 in the live channels' reach, 0 on the old terraces."""
    zc = z - valley_center(x)
    half = 150.0 + 55.0 * fbm2(x / 640.0, 0.0 * x, 3, seed=51)
    return smoothstep(1.0, 0.55, np.abs(zc + 25.0 * fbm2(x / 210.0, z / 210.0, 3, seed=52)) / half)


def bars(x, z):
    """Gravel bars: long low lozenges."""
    lo = 0.9 * fbm2(x / 150.0, z / 34.0, 3, seed=53)
    hi = 0.30 * fbm2(x / 38.0, z / 11.0, 3, seed=54)
    return lo, hi


def channel_fields(x, z):
    """Signed noise fields whose zero contours are the channel centre lines, at three scales."""
    wx = x + 34.0 * fbm2(x / 270.0, z / 270.0, 3, seed=61)
    wz = (z - valley_center(x)) + 15.0 * fbm2(x / 190.0, z / 190.0, 3, seed=62)
    n1 = fbm2(wx / 250.0, wz / 50.0, 3, seed=63)
    n2 = fbm2(wx / 84.0 + 0.4 * n1, wz / 17.0, 3, seed=64)
    n3 = fbm2(wx / 21.0 + 0.5 * n2, wz / 4.6, 2, seed=65)
    return n1, n2, n3


RIDGE_X = 16.0


def ridge_line(z):
    return RIDGE_X + 3.2 * np.sin(z / 23.0) + 4.5 * fbm2(z / 37.0, 0.0 * z, 3, seed=71)


def hero_stream_z(x):
    """The rivulet the film follows: from the frost flats, through the notch, into the garden."""
    x = np.asarray(x, dtype=np.float64)
    return 0.9 * np.sin(x / 6.3 + 0.4) + 1.7 * np.sin(x / 19.0 + 1.3) + 0.25 * np.sin(x / 2.1) - (0.9 * np.sin(0.4) + 1.7 * np.sin(1.3))


def ridge(x, z):
    """An old lava-flow front lying across the floor, breached where the stream found a way."""
    xr = ridge_line(z)
    u = (x - xr)
    crest = 3.7 * (0.62 + 0.38 * fbm2(z / 8.5, 0.0 * z + 3.0, 3, seed=72)) * smoothstep(118.0, 64.0, np.abs(z + 8.0))
    # steeper, blockier face toward the star (the flow front), longer ramp behind
    prof = np.where(u > 0, smoothstep(5.2, 0.6, u), smoothstep(-8.5, -0.8, u))
    rub = 0.55 * fbm2(x / 2.3, z / 2.3, 4, seed=73) + 0.25 * fbm2(x / 0.7, z / 0.7, 3, seed=74)
    h = crest * prof + rub * prof * np.minimum(crest, 1.5) * 0.6
    # the notch: follows the stream; a second, dry breach farther along
    gap = smoothstep(0.9, 3.4, np.abs(z - hero_stream_z(x)) + 0.5 * fbm2(x / 3.0, z / 3.0, 2, seed=75))
    gap2 = smoothstep(1.5, 5.5, np.abs(z - 47.0 - 0.3 * (x - RIDGE_X)))
    return np.maximum(h, 0.0) * gap * (0.25 + 0.75 * gap2)


def hero_carve(x, z):
    """Depth of the hero rivulet's own channel."""
    d = np.abs(z - hero_stream_z(x))
    reach = smoothstep(-95.0, -70.0, x) * smoothstep(78.0, 52.0, x)
    width = 0.55 + 0.25 * fbm2(x / 5.0, 0.0 * x, 2, seed=76) + 0.5 * smoothstep(-20.0, -45.0, x)
    return 0.34 * np.exp(-(d / width) ** 2) * reach


def hero_pool(x, z):
    """A shallow basin where the stream spreads out below the notch."""
    zc = z - hero_stream_z(x)
    d = np.hypot((x - 41.0) / 15.0, (zc + 1.5) / 6.5) + 0.35 * fbm2(x / 7.0, z / 7.0, 3, seed=78)
    return 0.30 * smoothstep(1.0, 0.55, d)


def floor_detail(x, z, fine=False):
    """Relief of the valley floor above (or below) its smooth long profile.

    Returns (height, smooth_surface, parts) where smooth_surface is the datum the water table
    hangs from and parts carries fields the materials and the scatter reuse.
    """
    x = np.asarray(x, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
    act = belt(x, z)
    lo, hi = bars(x, z)
    n1, n2, n3 = channel_fields(x, z)
    # the film site keeps its own small stream: the big braids pass to either side of it
    hz = smoothstep(46.0, 20.0, np.abs(z - hero_stream_z(x))) * smoothstep(-110.0, -80.0, x) * smoothstep(100.0, 64.0, x)
    c1 = np.exp(-(n1 / 0.060) ** 2) * (1.0 - 0.92 * hz)
    c2 = np.exp(-(n2 / 0.052) ** 2) * smoothstep(-0.12, 0.08, fbm2(x / 120.0, z / 60.0, 2, seed=66)) * (1.0 - 0.6 * hz)
    # terraces: the floor steps up away from the live belt
    zc = np.abs(z - valley_center(x)) + 22.0 * fbm2(x / 150.0, z / 150.0, 3, seed=55)
    terr = 1.15 * smoothstep(165.0, 172.0, zc) + 1.9 * smoothstep(262.0, 272.0, zc)
    h = lo + hi + terr - act * (0.95 * c1 + 0.36 * c2)
    parts = {'act': act, 'c1': c1, 'c2': c2, 'terr': terr, 'hz': hz}
    hc = hero_carve(x, z) + hero_pool(x, z)
    h = h - hc
    parts['hero'] = hc
    if fine:
        c3 = np.exp(-(n3 / 0.052) ** 2) * smoothstep(-0.1, 0.3, fbm2(x / 30.0, z / 30.0, 2, seed=67))
        rip = 0.012 * np.sin((x + 2.0 * fbm2(x / 3.0, z / 3.0, 2, seed=68)) * 9.0) * smoothstep(0.2, 0.6, fbm2(x / 9.0, z / 9.0, 2, seed=69))
        lumps = 0.035 * fbm2(x / 1.3, z / 1.3, 4, seed=70) + 0.012 * fbm2(x / 0.31, z / 0.31, 3, seed=77)
        h = h - act * 0.11 * c3 + lumps + rip * (1.0 - c1)
        parts['c3'] = c3
    r = ridge(x, z)
    parts['ridge'] = r
    smooth = lo + terr
    return h + r, smooth, parts


def floor_weight(x, z):
    """How much of the floor detail applies: all of it on the valley floor, none on the plateau."""
    return 1.0 - smoothstep(0.02, 0.35, wall_mask(x, z))


def height(x, z, fine=False):
    """Ground height before the planet's curvature (applied by the mesher).
    Returns (H, W, parts): ground, water table, and the fields the materials and scatter reuse."""
    x = np.asarray(x, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
    shape = np.broadcast(x, z).shape
    x = np.broadcast_to(x, shape).ravel(); z = np.broadcast_to(z, shape).ravel()
    reg, ice = regional(x, z, True)
    fw = floor_weight(x, z)
    H = reg.copy()
    W = np.full(x.shape, -1e6)
    keys = ['act', 'c1', 'c2', 'terr', 'hz', 'hero', 'ridge'] + (['c3'] if fine else [])
    parts = {k: np.zeros(x.shape) for k in keys}
    on = fw > 0
    if on.any():
        h, smooth, pp = floor_detail(x[on], z[on], fine)
        H[on] += fw[on] * h
        W[on] = base_slope(x[on]) + smooth - WATER_DROP - 3.0 * (1 - fw[on])
        for k in keys:
            parts[k][on] = pp[k]
    parts['fw'] = fw; parts['ice'] = ice.astype(np.float64)
    return H.reshape(shape), W.reshape(shape), {k: v.reshape(shape) for k, v in parts.items()}


def curvature_drop(x, z, cx=150.0, cz=0.0):
    """The planet falls away from the film site."""
    return ((x - cx) ** 2 + (z - cz) ** 2) / (2.0 * PLANET_RADIUS)
