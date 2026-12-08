"""Small geometry/maths kit shared by the build scripts. Metres, kilograms, seconds. Y up."""
import math
from math import sin, cos, pi, radians


def qaxis(axis, a):
    s = sin(a / 2)
    return [axis[0] * s, axis[1] * s, axis[2] * s, cos(a / 2)]


def qmul(p, q):
    x, y, z, w = p
    a, b, c, d = q
    return [w * a + x * d + y * c - z * b,
            w * b - x * c + y * d + z * a,
            w * c + x * b - y * a + z * d,
            w * d - x * a - y * b - z * c]


def qrot(q, v):
    x, y, z, w = q
    vx, vy, vz = v
    # v + 2w(u x v) + 2 u x (u x v)
    cx, cy, cz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    dx, dy, dz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return [vx + 2 * (w * cx + dx), vy + 2 * (w * cy + dy), vz + 2 * (w * cz + dz)]


def yaw(phi):
    """Quaternion taking local +x to heading (cos phi, 0, sin phi)."""
    return qaxis([0, 1, 0], -phi)


class Frame:
    """A heading on the floor plan: s runs along the heading, w to its right (seen from above
    with +z down the page this is the left), y is height."""

    def __init__(self, x, z, phi):
        self.x, self.z, self.phi = x, z, phi
        self.d = (cos(phi), sin(phi))
        self.n = (-sin(phi), cos(phi))

    def p(self, s, w, y):
        return [self.x + s * self.d[0] + w * self.n[0], y, self.z + s * self.d[1] + w * self.n[1]]

    def q(self, tilt=0.0, roll=0.0):
        """tilt>0 pitches local +x (the heading) downward; roll>0 drops the +w side."""
        q = yaw(self.phi)
        if tilt:
            q = qmul(q, qaxis([0, 0, 1], -tilt))
        if roll:
            q = qmul(q, qaxis([1, 0, 0], roll))
        return q

    def turned(self, s, w, dphi):
        px, _, pz = self.p(s, w, 0)
        return Frame(px, pz, self.phi + dphi)


def slab(frame, s0, y0, s1, y1, w0, w1, thick):
    """Box whose top face runs from (s0,y0) to (s1,y1) across w0..w1. Returns size, centre, quat."""
    length = math.hypot(s1 - s0, y1 - y0)
    tilt = math.atan2(y0 - y1, s1 - s0)
    q = frame.q(tilt)
    sm, ym, wm = (s0 + s1) / 2, (y0 + y1) / 2, (w0 + w1) / 2
    top = frame.p(sm, wm, ym)
    n = qrot(q, [0, 1, 0])
    c = [top[i] - n[i] * thick / 2 for i in range(3)]
    return [length, thick, abs(w1 - w0)], c, q
