"""ctypes front end for scene/sim/escapement.c."""
import ctypes as C
import pathlib
import subprocess

import numpy as np

MAXV, MAXSEG = 8, 64
MM = 1e-3


class Poly(C.Structure):
    _fields_ = [('n', C.c_int), ('v', (C.c_double * 2) * MAXV)]


class Params(C.Structure):
    _fields_ = [
        ('teeth', C.c_int), ('head', Poly), ('arm', Poly), ('stone', Poly * 2),
        ('P', C.c_double * 2), ('B', C.c_double * 2),
        ('nseg', C.c_int), ('seg', (C.c_double * 4) * MAXSEG),
        ('pin_r', C.c_double), ('pin_radius', C.c_double), ('bank', C.c_double),
        ('I_wheel', C.c_double), ('I_fork', C.c_double), ('I_bal', C.c_double),
        ('k_spring', C.c_double), ('c_bal', C.c_double), ('torque_wheel', C.c_double),
        ('c_wheel', C.c_double), ('c_fork', C.c_double),
        ('k_contact', C.c_double), ('c_contact', C.c_double), ('mu', C.c_double),
        ('v_stribeck', C.c_double), ('k_bank', C.c_double), ('c_bank', C.c_double),
        ('dt', C.c_double)]


class State(C.Structure):
    _fields_ = [(n, C.c_double) for n in ('th', 'om_b', 'psi', 'om_f', 'phi', 'om_w', 't')]


class Event(C.Structure):
    _fields_ = [('t', C.c_double), ('kind', C.c_int), ('value', C.c_double), ('extra', C.c_double)]


def build(root):
    """Compile the C core next to the generated data and load it."""
    root = pathlib.Path(root)
    src = root / 'scene' / 'sim' / 'escapement.c'
    out = root / 'generated' / 'build' / 'libescapement.so'
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(['cc', '-O3', '-shared', '-fPIC', '-o', str(out), str(src), '-lm'], check=True)
    lib = C.CDLL(str(out))
    lib.simulate.restype = C.c_int
    lib.simulate.argtypes = [C.POINTER(Params), C.POINTER(State), C.c_long, C.c_long,
                             C.POINTER(C.c_double), C.c_long, C.POINTER(Event), C.POINTER(C.c_int), C.c_int]
    return lib


def _poly(points_mm):
    p = Poly()
    pts = np.asarray(points_mm) * MM
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if area < 0:
        pts = pts[::-1]
    p.n = len(pts)
    for i, (x, y) in enumerate(pts):
        p.v[i][0], p.v[i][1] = x, y
    return p


def make_params(g, *, inertia_balance, frequency=4.0, quality=280.0, torque_wheel=1.0e-6,
                inertia_wheel=1.5e-11, inertia_fork=6e-12, mu=0.15, dt=1e-7):
    pr = Params()
    pr.teeth = g['teeth']
    pr.head, pr.arm = _poly(g['tooth_head']), _poly(g['tooth_arm'])
    pr.stone[0], pr.stone[1] = _poly(g['entry']['polygon']), _poly(g['exit']['polygon'])
    pr.P[0], pr.P[1] = g['P'] * MM
    pr.B[0], pr.B[1] = g['B'] * MM
    n = g['notch']
    hw, y0, y1 = n['half_width'], n['bottom'], n['top']
    segs = [(-hw, y0, -hw, y1), (hw, y0, hw, y1), (-hw, y0, hw, y0)]
    for sign in (-1, 1):
        pts = np.concatenate([[[hw, y1]], n['horn']]) * [sign, 1]
        segs += [(*a, *b) for a, b in zip(pts[:-1], pts[1:])]
    pr.nseg = len(segs)
    for i, sgm in enumerate(segs):
        for j in range(4):
            pr.seg[i][j] = sgm[j] * MM
    pr.pin_r, pr.pin_radius, pr.bank = g['pin_r'] * MM, g['pin_radius'] * MM, g['bank']
    pr.I_wheel, pr.I_fork, pr.I_bal = inertia_wheel, inertia_fork, inertia_balance
    w0 = 2 * np.pi * frequency
    pr.k_spring = inertia_balance * w0 ** 2
    pr.c_bal = inertia_balance * w0 / quality
    pr.torque_wheel = torque_wheel
    pr.c_wheel, pr.c_fork = 2e-12, 1e-12
    pr.k_contact, pr.c_contact, pr.mu, pr.v_stribeck = 3e4, 0.25, mu, 2e-3
    pr.k_bank, pr.c_bank = 0.108, 1.0e-6
    pr.dt = dt
    return pr


def run(lib, pr, state, duration, sample_dt=1e-5, max_events=400000):
    n = int(round(duration / pr.dt))
    stride = max(1, int(round(sample_dt / pr.dt)))
    rows = n // stride + 2
    out = np.zeros((rows, 10))
    ev = (Event * max_events)()
    nev = C.c_int(0)
    got = lib.simulate(C.byref(pr), C.byref(state), n, stride,
                       out.ctypes.data_as(C.POINTER(C.c_double)), rows, ev, C.byref(nev), max_events)
    events = np.array([(e.t, e.kind, e.value, e.extra) for e in ev[:nev.value]]).reshape(-1, 4)
    return out[:got], events


def initial_state(g, amplitude):
    s = State()
    s.th, s.psi = -amplitude, g['bank']
    s.phi = np.pi / 2 + g['gamma'] + np.radians(0.15)     # a toe just short of the entry locking face
    return s
