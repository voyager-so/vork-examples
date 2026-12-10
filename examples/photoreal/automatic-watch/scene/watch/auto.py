"""The automatic winding module: lever kinematics, winding chain, rotor mass and dynamics."""
import ctypes as C
import pathlib
import subprocess

import numpy as np

from . import design as D, springs

TAU = 2 * np.pi
G = 9.80665


class LeverParams(C.Structure):
    _fields_ = [('Ce', C.c_double * 2), ('Cw', C.c_double * 2), ('e', C.c_double), ('r0', C.c_double),
                ('r1', C.c_double), ('land', C.c_double), ('teeth', C.c_int), ('sense', C.c_int),
                ('L', C.c_double * 2)]


class LeverState(C.Structure):
    _fields_ = [('psi', C.c_double), ('th', C.c_double * 2), ('k', C.c_long * 2)]


def lever_geometry():
    """Dimensions of the pawl lever that follow from the layout."""
    a = D.AUTO
    r1 = a['pawl_tip_radius']
    r0 = r1 - a['pawl_tooth_depth']
    dist = float(np.linalg.norm(D.PAWL - D.ECCENTRIC))
    length = float(np.sqrt(dist ** 2 - r0 ** 2))          # the claws meet the wheel on the tangents from the pin
    half = float(np.arcsin(r0 / dist))                    # angle of each arm from the line of centres
    base = float(np.arctan2(*(D.PAWL - D.ECCENTRIC)[::-1]))
    s = D.SENSE_AUTO['pawl']
    # claw 0 sits at base + half, claw 1 at base - half. The claw whose arm points along the
    # rim's motion pushes; the other pulls.
    roles = {}
    for c, sign in ((0, +1), (1, -1)):
        u = np.array([np.cos(base + sign * half), np.sin(base + sign * half)])
        k = D.ECCENTRIC + length * u - D.PAWL
        rim = s * np.array([-k[1], k[0]])
        roles['push' if np.dot(u, rim) > 0 else 'pull'] = c
    return dict(r0=r0, r1=r1, land=0.08, teeth=a['pawl_teeth'], sense=s, distance=dist, length=length,
                half_angle=half, base=base, roles=roles, pitch=TAU / a['pawl_teeth'])


class Lever:
    """Quasi-static solution of the lever and pawl wheel for a history of the eccentric angle."""

    def __init__(self, root):
        root = pathlib.Path(root)
        src = root / 'scene' / 'sim' / 'magic_lever.c'
        out = root / 'generated' / 'build' / 'libmagiclever.so'
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
            subprocess.run(['cc', '-O2', '-shared', '-fPIC', '-o', str(out), str(src), '-lm'], check=True)
        self.lib = C.CDLL(str(out))
        self.g = g = lever_geometry()
        p = LeverParams()
        p.Ce[:] = D.ECCENTRIC
        p.Cw[:] = D.PAWL
        p.e, p.r0, p.r1, p.land = D.AUTO['eccentricity'], g['r0'], g['r1'], g['land']
        p.teeth, p.sense = g['teeth'], g['sense']
        p.L[:] = [g['length'], g['length']]
        self.params = p

    def run(self, phi, max_step=np.radians(0.1)):
        """Pawl wheel angle (world, radians), arm directions and bearing flags at each phi.

        phi is resampled so that no step exceeds max_step; outputs are at the given samples.
        """
        phi = np.asarray(phi, float)
        steps = np.maximum(1, np.ceil(np.abs(np.diff(phi)) / max_step).astype(int))
        idx = np.concatenate([[0], np.cumsum(steps)])
        fine = np.empty(idx[-1] + 1)
        fine[idx] = phi
        for i in np.where(steps > 1)[0]:
            fine[idx[i]:idx[i + 1]] = phi[i] + (phi[i + 1] - phi[i]) * np.arange(steps[i]) / steps[i]
        n = len(fine)
        state = LeverState()
        self.lib.lever_init(C.byref(self.params), C.c_double(fine[0]), C.byref(state))
        psi, th0, th1 = np.empty(n), np.empty(n), np.empty(n)
        flags = np.empty(n, np.int32)
        dp = C.POINTER(C.c_double)
        self.lib.lever_run(C.byref(self.params), C.byref(state), C.c_long(n), fine.ctypes.data_as(dp),
                           psi.ctypes.data_as(dp), th0.ctypes.data_as(dp), th1.ctypes.data_as(dp),
                           flags.ctypes.data_as(C.POINTER(C.c_int)))
        g = self.g
        psi, th0, th1, flags = psi[idx], th0[idx], th1[idx], flags[idx]
        # body angle: the two arms are equal springs, so they share the opening equally
        nominal = (g['base'] + g['half_angle'], g['base'] - g['half_angle'])
        body = ((th0 - nominal[0]) + (th1 - nominal[1])) / 2
        bend = (th0 - nominal[0]) - body                      # arm 0 relative to the body; arm 1 is the opposite
        # pawl: the wheel's angle in the movement frame (a tooth face lies at this angle)
        return dict(pawl=g['sense'] * psi, advance=psi - psi[0], body=body, bend=bend, th=(th0, th1), bearing=flags)


def winding_chain():
    """Signed ratios from the pawl wheel's angle to the reduction wheel and the ratchet."""
    a, w = D.AUTO, D.WINDING
    red = -a['pawl_pinion'] / a['reduction_wheel']
    ratchet = -red * a['reduction_pinion'] / w['ratchet']
    return dict(reduction=red, ratchet=ratchet)


# ---------------------------------------------------------------------------- rotor
def rotor_shapes():
    """Plan shapes of the oscillating weight: heavy rim segment and plate, centred on +x."""
    from shapely.geometry import Polygon
    from .mesh import disc, fillet
    r = D.ROTOR
    half = np.radians(r['half_angle_deg'])

    def sector(r0, r1, a, n=160):
        t = np.linspace(-a, a, n)
        outer = np.stack([r1 * np.cos(t), r1 * np.sin(t)], -1)
        inner = np.stack([r0 * np.cos(t[::-1]), r0 * np.sin(t[::-1])], -1)
        return Polygon(np.concatenate([outer, inner]))

    rim = sector(r['rim_inner'], r['rim_outer'], half)
    plate = sector(0.3, r['plate_outer'], half - np.radians(0.6)).union(disc(0, 0, r['hub_radius'], 96))
    plate = fillet(plate, concave=1.6).intersection(disc(0, 0, r['plate_outer'], 400))
    return rim, plate


def rotor_properties():
    """Mass (g), unbalance (g mm), moment of inertia about the axis (g mm^2) from the shapes."""
    from shapely.geometry import Polygon
    r, Z = D.ROTOR, D.Z
    rim, plate = rotor_shapes()
    out = dict(mass=0.0, unbalance=0.0, inertia=0.0)
    for shape, (z0, z1), rho in ((rim, Z['rotor_rim'], r['rim_density']), (plate, Z['rotor_plate'], r['plate_density'])):
        # integrate over a triangulation of the shape
        import mapbox_earcut as earcut
        pts = np.asarray(shape.exterior.coords)[:-1]
        tris = earcut.triangulate_float64(pts, np.array([len(pts)], np.uint32)).reshape(-1, 3)
        a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        cen = (a + b + c) / 3
        m = area * (z1 - z0) * rho
        # second moment of a triangle about the origin: (area/6) * sum over vertex pairs
        r2 = (np.sum(a * a, 1) + np.sum(b * b, 1) + np.sum(c * c, 1) + np.sum(a * b, 1) + np.sum(b * c, 1) + np.sum(c * a, 1)) / 6
        out['mass'] += float(m.sum())
        out['unbalance'] += float((m * cen[:, 0]).sum())
        out['inertia'] += float((m * r2).sum())
    # hub: bearing outer ring, gear and screws (steel, balanced)
    hub = np.pi * (1.95 ** 2 - 1.55 ** 2) * 0.9 * 7.8e-3
    out['mass'] += hub
    out['inertia'] += hub * (1.95 ** 2 + 1.55 ** 2) / 2
    out['torque_uNm'] = out['unbalance'] * 1e-6 * G * 1e6        # g mm -> kg m, times g, in micro N m
    out['pendulum_hz'] = float(np.sqrt(out['unbalance'] * 1e-6 * G / (out['inertia'] * 1e-9)) / TAU)
    return out


def drive_gain(phi, direction):
    """|d(pawl angle)/d(eccentric angle)| for smooth teeth: the faster claw drives.

    phi: eccentric angle (world); direction: sign of its rate. Used for the rotor's load.
    """
    g = lever_geometry()
    e = D.AUTO['eccentricity']
    base, half = g['base'], g['half_angle']
    # claw speed along its arm per unit eccentric rate, over the rim radius
    v = []
    for c, sign in ((0, +1), (1, -1)):
        u = base + sign * half
        along = -np.sin(phi - u) * e                          # d(P . u)/dphi
        v.append(along if g['roles']['push'] == c else -along)
    v = np.maximum(v[0] * direction, v[1] * direction)        # forward speed of the leading claw
    return v / g['r0']


def simulate_rotor(t, gravity_angle, gravity_g=1.0, case_rate=None, theta0=None, wound_torque=4.5e-3,
                   efficiency=0.5, friction=3e-6, viscous=4e-9, phi0=0.0, substeps=8):
    """Rotor angle in the watch frame under a given apparent gravity.

    t: times (s). gravity_angle: direction of apparent gravity in the plane of the movement
    (radians, watch frame) at each t; gravity_g: its in-plane magnitude in g (scalar or array);
    case_rate: angular velocity of the watch about the rotor's axis (rad/s), whose derivative
    acts on the rotor as an inertial torque. wound_torque: mainspring torque at the barrel
    arbor (N m) that the winding has to overcome; efficiency: of the winding train.
    Returns theta (rotor angle, watch frame; its heavy side points along theta).
    """
    prop = rotor_properties()
    inertia = prop['inertia'] * 1e-9
    unb = prop['unbalance'] * 1e-6 * G
    chain = winding_chain()
    t = np.asarray(t, float)
    ga = np.asarray(gravity_angle, float) * np.ones_like(t)
    gm = np.asarray(gravity_g, float) * np.ones_like(t)
    rate = np.zeros_like(t) if case_rate is None else np.asarray(case_rate, float)
    alpha = np.gradient(rate, t)
    th = ga[0] if theta0 is None else theta0
    om = 0.0
    out = np.empty_like(t)
    out[0] = th
    for i in range(len(t) - 1):
        h = (t[i + 1] - t[i]) / substeps
        for k in range(substeps):
            f = k / substeps
            g_dir = ga[i] + (ga[i + 1] - ga[i]) * f
            g_mag = gm[i] + (gm[i + 1] - gm[i]) * f
            a_case = alpha[i] + (alpha[i + 1] - alpha[i]) * f
            torque = -unb * g_mag * np.sin(th - g_dir) - inertia * a_case
            # winding load: the mainspring's torque through the train at the instantaneous ratio
            direction = 1.0 if om >= 0 else -1.0
            gain = max(float(drive_gain(phi0 - th, -direction)), 0.0) * abs(chain['ratchet'])
            resist = wound_torque * gain / efficiency + friction
            drive = torque - viscous * om
            if abs(om) < 1e-3 and abs(drive) <= resist:
                om = 0.0
            else:
                om_new = om + h * (drive - direction * resist) / inertia
                if om != 0.0 and om_new * om < 0 and abs(drive) <= resist:
                    om_new = 0.0
                om = om_new
            th += h * om
        out[i + 1] = th
    return out


def summary(root):
    """Numbers quoted in REPORT.md: ratios, advance per rotor turn, winding and reserve."""
    lever = Lever(root)
    g = lever.g
    chain = winding_chain()
    res = {}
    for name, sgn in (('clockwise', -1.0), ('counter-clockwise', +1.0)):
        phi = sgn * np.linspace(0, 40 * TAU, 40 * 3600 + 1)
        r = lever.run(phi)
        teeth = r['advance'] / g['pitch']
        per_turn = (teeth[-1] - teeth[3600 * 4]) / 36.0
        back = np.minimum.accumulate(teeth[::-1])[::-1] - teeth          # how far it will fall back from here
        res[name] = dict(teeth_per_rotor_turn=float(per_turn), largest_recoil_teeth=float(-back.min()))
    per_turn = np.mean([v['teeth_per_rotor_turn'] for v in res.values()])
    pawl_per_rotor = per_turn / g['teeth']
    arbor_per_rotor = pawl_per_rotor * abs(chain['ratchet'])
    a, turns = springs.mainspring_table(200)
    develop = float(turns[-1] - turns[0])
    hours_per_turn = D.mainspring_design()['hours_per_barrel_turn']
    prop = rotor_properties()
    m = D.MAINSPRING
    torque_full = 2.2e9 * (m['height'] * 1e-3) * (m['thickness'] * 1e-3) ** 2 / 6          # N m at 2200 MPa
    out = dict(
        lever=dict(distance_mm=g['distance'], arm_length_mm=g['length'], half_angle_deg=float(np.degrees(g['half_angle'])),
                   stroke_mm=2 * D.AUTO['eccentricity'], ideal_teeth_per_turn=float(4 * D.AUTO['eccentricity'] * np.cos(g['half_angle']) / g['r0'] / g['pitch']),
                   roles=g['roles']),
        directions=res,
        rotor_turns_per_pawl_turn=float(1 / pawl_per_rotor),
        rotor_turns_per_arbor_turn=float(1 / arbor_per_rotor),
        mainspring_turns=develop, hours_per_barrel_turn=hours_per_turn, power_reserve_h=develop * hours_per_turn,
        rotor_turns_to_full=float(develop / arbor_per_rotor),
        rotor_turns_per_day_of_running=float(24 / hours_per_turn / arbor_per_rotor),
        rotor=prop,
        mainspring_torque_full_Nmm=torque_full * 1e3,
        mean_rotor_torque_needed_uNm=float(torque_full * arbor_per_rotor / 0.5 * 1e6),
    )
    return out
