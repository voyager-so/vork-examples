"""Shared road layout for the sprite generator (genpixel.py) and scene generator (genscene.py).

Pseudo-3D road on a 384x216 pixel grid shown at 5x. Road-relative coordinates: s = distance along the road
(metres), u = lateral offset from the road centre line (metres, + = right). The camera rides behind and to the right
of the car, looking along the road tangent; the road bends gently (Xc below), which the per-row projection bends with.
"""
import math

FPS = 24
DUR = 11.0
NFRAMES = int(round(DUR * FPS))
W_PX, H_PX = 1920, 1080
PIX = 5
PW, PH = W_PX // PIX, H_PX // PIX       # 384 x 216
HZ = 100                                 # horizon row: sky rows 0..99, ground rows 100..215
CX = 222.0                               # vanishing point column (right of centre; the car sits left)
FOC = 300.0                              # focal length in grid pixels (65 degree horizontal view)
CAM_H = 1.5                              # camera height, metres

V = 22.0                                 # m/s (about 80 km/h)
S_START = 40.0
CAR_U = -1.75                            # car in the left (fast) lane of our carriageway
CAR_YAW = 0.06                           # nose a little left (the road bends left): shows more of its right side
CAR_AHEAD = 6.0                          # car rear bumper ahead of the camera, metres


def s_cam(t):
    return S_START + V * t


def cam_u(t):
    """Slight lateral camera drift."""
    return 1.1 + 0.2 * math.sin(0.55 * t + 0.4)


# ---- the road's bend: centre line lateral position as a function of s (small-angle model)
CURVE_A, CURVE_L, CURVE_PH = 15.0, 760.0, 1.15


def xc(s):
    return CURVE_A * math.sin(2 * math.pi * s / CURVE_L + CURVE_PH)


def xc1(s):
    return CURVE_A * 2 * math.pi / CURVE_L * math.cos(2 * math.pi * s / CURVE_L + CURVE_PH)


def bend(z, s0):
    """Lateral offset of the road centre at depth z from the camera's tangent line."""
    return xc(s0 + z) - xc(s0) - z * xc1(s0)


def heading(s0):
    return xc1(s0)


def project(u, z, y, t):
    """Road point (u, depth z ahead of camera, height y) -> grid (x, y) floats."""
    s0 = s_cam(t)
    x = CX + (u + bend(z, s0) - cam_u(t)) * FOC / z
    yy = HZ + (CAM_H - y) * FOC / z
    return x, yy


# ---- cross-section (u, metres)
LANE_EDGE = 3.6        # our carriageway  u in [-3.6, 3.6], dashed centre at 0
SHOULDER_R = 4.0       # right shoulder to here, kerb, then sidewalk
SIDEWALK_R = (4.2, 6.7)
WALL_R = 6.8           # parapet + rail, water beyond
MEDIAN = (-6.4, -3.9)  # raised median with lamps
ONC = (-13.6, -6.4)    # oncoming carriageway
SIDEWALK_L = (-15.9, -13.6)
WALL_L = -16.0

PARAPET = 0.55         # concrete parapet height
RAIL = (0.86, 1.0)     # top rail band
POST = 2.4             # rail post spacing

# ---- the sun (direction relative to the road at s = 0), low over the water just right of the road
SUN_ALPHA = 0.085      # radians right of the road's initial heading
SUN_ROW = 77           # disc centre row in the sky image
SUN_R = 13

# ---- roadside instances: (kind, u, s, height_m, shape, mirror)
PALM_H = 8.0
LAMP_H = 8.6


def _rng(k, salt):
    x = math.sin(k * 12.9898 + salt * 78.233) * 43758.5453
    return x - math.floor(x)


def instances():
    out = []
    for k in range(0, 34):
        s = 18.0 + k * 21.0 + (_rng(k, 1) - 0.5) * 5.0
        out.append(('palm', 5.75 + (_rng(k, 2) - 0.5) * 0.3, s, 7.0 + 2.2 * _rng(k, 3), k % 3, int(_rng(k, 4) > 0.5)))
    for k in range(0, 34):
        s = 29.0 + k * 21.0 + (_rng(k, 5) - 0.5) * 5.0
        out.append(('palm', -14.75 + (_rng(k, 6) - 0.5) * 0.3, s, 7.0 + 2.2 * _rng(k, 7), k % 3, int(_rng(k, 8) > 0.5)))
    for k in range(0, 24):
        out.append(('lamp', -5.15, 8.0 + k * 33.0, LAMP_H, 0, 0))
    return out


# Oncoming cars on the left carriageway: (lane u, s at t=0, speed m/s towards us)
ONCOMING = [(-8.2, 300.0, 20.0), (-11.6, 430.0, 18.0), (-8.2, 700.0, 21.0)]
# A slower car ahead in the right lane that we gain on: (u, s at t=0, speed)
AHEAD = [(1.8, 190.0, 13.0)]

# ---- sprite size steps: every integer height to 40 px, 5 percent steps to ~340 px, then 10 percent steps (only the
# closest palms and lamps, which cross the frame edge in a frame or two, get that big)
N5 = 44
H5 = 40.0 * 1.05 ** N5


def size_steps(hmax=700):
    hs = list(range(2, 41)) + [int(round(40.0 * 1.05 ** n)) for n in range(1, N5 + 1)]
    m = 1
    while H5 * 1.1 ** m < hmax:
        hs.append(int(round(H5 * 1.1 ** m))); m += 1
    return hs


SIZES = size_steps()


def size_index(hpx):
    """Nearest size step for a projected height; the same formula is in the compositor program."""
    if hpx < 40.5:
        return max(0, int(math.floor(hpx + 0.5)) - 2)
    if hpx < H5 * 1.0488:
        return 38 + int(math.floor(math.log(hpx / 40.0) / math.log(1.05) + 0.5))
    return 38 + N5 + int(math.floor(math.log(hpx / H5) / math.log(1.1) + 0.5))


ZMIN, ZMAX = 2.0, 900.0

# fog levels (depth boundaries for the 4-step colour ramps)
FOG_B = (38.0, 110.0, 260.0)
