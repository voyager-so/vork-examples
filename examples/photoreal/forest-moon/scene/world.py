"""The world's fixed facts: where the giant and the sun stand, how big things are.
Everything else (terrain, flora, camera, sound) reads these."""
import math

import numpy as np

from common import dir_from_az_el

FPS = 24
DURATION = 60.0                    # seconds
RES = (1920, 1080)

GRAVITY = 0.2 * 9.81               # m/s2
AIR_DENSITY = 4.6                  # kg/m3 (about four bar of humid N2/CO2)

# --- sky --------------------------------------------------------------------------------
# The moon is tidally locked, so the giant never moves in this sky. Azimuth is measured
# from -Z (the direction of travel) toward +X.
GIANT_AZ, GIANT_EL = -9.0, 17.5
GIANT_ANGULAR_RADIUS = 16.5        # degrees: the moon orbits at 3.52 giant radii
GIANT_DISTANCE = 1.0 / math.sin(math.radians(GIANT_ANGULAR_RADIUS))
GIANT_OBLATENESS = 0.92
RING_OPENING = 6.0                 # degrees: the moon's orbit is inclined to the ring plane
RING_TILT = -14.0                 # degrees the pole leans from screen-up (we stand at mid latitude)
SUN_AZ, SUN_EL = 98.0, 33.0
SUN_ENERGY = 6.5                   # W/m2 above the haze (scene units: exposure 0 puts a sunlit white card near 1)
SUN_COLOR = (1.0, 0.955, 0.89)
SUN_ANGLE = math.radians(0.9)      # apparent disc plus its forward-scattered core

GIANT_DIR = dir_from_az_el(GIANT_AZ, GIANT_EL)
SUN_DIR = dir_from_az_el(SUN_AZ, SUN_EL)


def giant_pole():
    g = GIANT_DIR
    up = np.array([0.0, 1.0, 0.0])
    r = np.cross(g, up); r /= np.linalg.norm(r)        # screen right
    u = np.cross(r, g)                                 # screen up
    b = math.radians(RING_OPENING); phi = math.radians(RING_TILT)
    p = math.cos(b) * (math.cos(phi) * u + math.sin(phi) * r) - math.sin(b) * g
    return p / np.linalg.norm(p)


GIANT_POLE = giant_pole()


def sky_inputs():
    return {
        "sun_dir": [float(v) for v in SUN_DIR],
        "sun_color": list(SUN_COLOR),
        "sun_energy": SUN_ENERGY,
        "giant_dir": [float(v) for v in GIANT_DIR],
        "giant_distance": GIANT_DISTANCE,
        "giant_pole": [float(v) for v in GIANT_POLE],
        "giant_oblateness": GIANT_OBLATENESS,
    }


if __name__ == "__main__":
    sep = math.degrees(math.acos(float(np.dot(GIANT_DIR, SUN_DIR))))
    phase = 180 - sep
    print("sun-giant separation %.1f deg, phase angle %.1f, lit fraction %.2f" % (sep, phase, (1 + math.cos(math.radians(phase))) / 2))
    print("sun above ring plane %.1f deg, observer %.1f deg" % (
        math.degrees(math.asin(float(np.dot(SUN_DIR, GIANT_POLE)))),
        math.degrees(math.asin(float(np.dot(-GIANT_DIR, GIANT_POLE))))))
