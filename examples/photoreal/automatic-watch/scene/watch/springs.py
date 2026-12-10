"""Hairspring (elastica solved per balance angle) and mainspring (barrel filling model)."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import design as D

TAU = 2 * np.pi


# ------------------------------------------------------------------ hairspring

def hairspring_rest(ds=0.05):
    """Centreline of the relaxed spring, balance-centred, from the collet to the stud."""
    h = D.HAIRSPRING
    total = D.HAIRSPRING_TURNS * TAU
    u = np.linspace(0, total, 60000)
    r = h['inner_radius'] + h['pitch'] * u / TAU
    rise_start, arc_start = total - D.HAIRSPRING_ARC - 0.9 * np.pi, total - D.HAIRSPRING_ARC
    x = np.clip((u - rise_start) / (arc_start - rise_start), 0, 1)
    r = r + D.HAIRSPRING_OUTER_OFFSET * x * x * (3 - 2 * x)
    r_arc = np.interp(arc_start, u, r)
    r = np.where(u > arc_start, r_arc, r)
    ang = D.COLLET_ANGLE + u
    pts = np.stack([r * np.cos(ang), r * np.sin(ang)], -1)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = int(round(s[-1] / ds))
    si = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(si, s, pts[:, 0]), np.interp(si, s, pts[:, 1])], -1), s[-1]


def solve_hairspring(rest, thetas):
    """Clamped-clamped planar elastica: inner end turns with the collet, outer end at the stud.

    Returns shapes[theta_index, station, 2] and the bending energy (EI = 1) per theta.
    """
    seg = np.diff(rest, axis=0)
    ds = np.linalg.norm(seg, axis=1).mean()
    psi0 = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
    n = len(psi0)
    d0 = np.diff(psi0)
    k = 1.0 / ds
    start0, end = rest[0], rest[-1]

    def solve(theta, psi, lam):
        c, s = np.cos(theta), np.sin(theta)
        start = np.array([c * start0[0] - s * start0[1], s * start0[0] + c * start0[1]])
        target = end - start
        psi = psi.copy()
        psi[0] = psi0[0] + theta
        psi[-1] = psi0[-1]
        for it in range(60):
            dpsi = np.diff(psi) - d0
            res = np.zeros(n)
            res[1:-1] = k * (dpsi[:-1] - dpsi[1:]) + ds * (-lam[0] * np.sin(psi[1:-1]) + lam[1] * np.cos(psi[1:-1]))
            con = ds * np.array([np.cos(psi).sum(), np.sin(psi).sum()]) - target
            m = n - 2
            diag = 2 * k + ds * (-lam[0] * np.cos(psi[1:-1]) - lam[1] * np.sin(psi[1:-1]))
            off = -k * np.ones(m - 1)
            gx, gy = -ds * np.sin(psi[1:-1]), ds * np.cos(psi[1:-1])
            T = sp.diags([off, diag, off], [-1, 0, 1], format='csc', shape=(m, m))
            G = sp.csc_matrix(np.stack([gx, gy], -1))
            A = sp.bmat([[T, G], [G.T, None]], format='csc')
            rhs = -np.concatenate([res[1:-1], con])
            step = spla.spsolve(A, rhs)
            psi[1:-1] += step[:m]
            lam = lam + step[m:]
            if np.abs(step[:m]).max() < 1e-11:
                break
        pts = start + np.concatenate([[[0, 0]], np.cumsum(ds * np.stack([np.cos(psi), np.sin(psi)], -1), axis=0)])
        energy = 0.5 * k * np.sum((np.diff(psi) - d0) ** 2)
        return psi, lam, pts, energy

    order = np.argsort(np.abs(thetas))
    shapes = np.zeros((len(thetas), len(rest), 2))
    energies = np.zeros(len(thetas))
    state = {+1: (psi0.copy(), np.zeros(2)), -1: (psi0.copy(), np.zeros(2))}
    for i in order:
        th = thetas[i]
        sign = 1 if th >= 0 else -1
        psi, lam = state[sign]
        psi, lam, pts, e = solve(th, psi, lam)
        state[sign] = (psi, lam)
        if th == 0:
            state[-sign] = (psi, lam)
        shapes[i], energies[i] = pts, e
    return shapes, energies


def fit_polar(tracks, thetas, theta_max, degree=7):
    """Per-vertex polynomial fit of radius and polar angle against theta/theta_max.

    tracks: [theta, vertex, 2]. Returns (r_coef[vertex, degree+1], phi_coef[...], max_error_mm).
    """
    x = thetas / theta_max
    r = np.hypot(tracks[..., 0], tracks[..., 1])
    phi = np.unwrap(np.arctan2(tracks[..., 1], tracks[..., 0]), axis=0)
    V = np.vander(x, degree + 1, increasing=True)
    rc = np.linalg.lstsq(V, r, rcond=None)[0].T
    pc = np.linalg.lstsq(V, phi, rcond=None)[0].T
    rr, pp = V @ rc.T, V @ pc.T
    err = np.hypot(rr * np.cos(pp) - tracks[..., 0], rr * np.sin(pp) - tracks[..., 1]).max()
    return rc, pc, err


# ------------------------------------------------------------------ mainspring

def mainspring_curve(s, a, bridge=None):
    """Radius and angle along the spring (arc length s from the arbor end) for wind state a.

    a is the length wound tight on the arbor; the rest lies against the barrel wall, with a
    loose bridge of length `bridge` crossing between the two packs. The shader in
    shaders/mainspring.slang evaluates the same expressions.
    """
    m = D.MAINSPRING
    L = D.mainspring_design()['length_mm']
    e, R, ra = m['thickness'], D.spring_radius(), m['arbor_radius']
    bridge = MAINSPRING_BRIDGE if bridge is None else bridge
    s = np.asarray(s, float)
    r_in = np.sqrt(ra ** 2 + e * np.minimum(s, a) / np.pi)
    b_end = a + bridge
    r_out = np.sqrt(R ** 2 - e * (L - np.maximum(s, b_end)) / np.pi)
    r_a = np.sqrt(ra ** 2 + e * a / np.pi)
    r_b = np.sqrt(R ** 2 - e * (L - b_end) / np.pi)
    x = np.clip((s - a) / bridge, 0, 1)
    blend = x * x * (3 - 2 * x)
    r = np.where(s <= a, r_in, np.where(s >= b_end, r_out, r_a + (r_b - r_a) * blend))
    return r


MAINSPRING_BRIDGE = 46.0
MAINSPRING_STEPS = 48


def mainspring_shape(a, n=3200):
    """Centreline (x, y), arc length samples and the total angle for wind state a."""
    L = D.mainspring_design()['length_mm']
    s = np.linspace(0, L, n + 1)
    fine = np.linspace(0, L, 40001)
    r = mainspring_curve(fine, a)
    dr = np.gradient(r, fine)
    dphi = np.sqrt(np.clip(1 - dr ** 2, 0, 1)) / r
    phi = np.concatenate([[0], np.cumsum((dphi[1:] + dphi[:-1]) / 2 * np.diff(fine))])
    total = phi[-1]
    ang = np.interp(s, fine, phi) - total            # outer end fixed at angle 0 on the barrel wall
    rr = np.interp(s, fine, r)
    return np.stack([rr * np.cos(ang), rr * np.sin(ang)], -1), s, total


def mainspring_table(samples=200):
    """Wind state a (mm on the arbor) against turns of the arbor relative to the barrel."""
    L = D.mainspring_design()['length_mm']
    a = np.linspace(0, L - MAINSPRING_BRIDGE, samples)
    turns = np.array([mainspring_shape(x, 400)[2] for x in a]) / TAU
    return a, turns
