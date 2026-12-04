"""Rigid-panel kinematics between flat-folded states.

Every final facet is a rigid panel; every crease is a revolute hinge with a fold angle (0 flat, +pi valley,
-pi mountain, seen from the paper's front). A spanning tree of facets gives forward kinematics; every crease off the
tree is a loop-closure constraint. A step from state k to state k+1 is solved at a series of progress values s: every
fold angle is a variable, pulled weakly towards the straight interpolation of its start and end angles, while loop
closure is enforced strongly. So simple folds rotate exactly, and multi-crease moves (the squash and petal folds)
follow a rigid path, opening neighbouring creases slightly where the paper must breathe.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from scipy.optimize import least_squares


def rot_axis(axis, ang):
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(ang), math.sin(ang)
    C = 1 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


def hinge(p0, p1, poly_child, ang):
    """4x4 rotation about the paper-space line p0-p1 (z=0) by ang, axis oriented so poly_child is on its left."""
    d = np.array([p1[0] - p0[0], p1[1] - p0[1], 0.0])
    c = poly_child.mean(axis=0)
    if d[0] * (c[1] - p0[1]) - d[1] * (c[0] - p0[0]) < 0:
        d = -d
    r = rot_axis(d, ang)
    p = np.array([p0[0], p0[1], 0.0])
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = p - r @ p
    return m, d / np.linalg.norm(d)


def embed2d(m2):
    """3x3 homogeneous 2D isometry -> 4x4 rigid motion of 3D (a reflection gets z -> -z so it stays proper)."""
    m = np.eye(4)
    m[:2, :2] = m2[:2, :2]
    m[:2, 3] = m2[:2, 2]
    if np.linalg.det(m2[:2, :2]) < 0:
        m[2, 2] = -1.0
    return m


class Model:
    def __init__(self, sheet, creases=None):
        from flatfold import fold_angles

        self.sheet = sheet
        self.facets = sheet.alive()
        self.index = {f.id: i for i, f in enumerate(self.facets)}
        self.polys = [f.poly for f in self.facets]
        creases, _ = fold_angles(sheet, sheet.states[0])
        self.creases = [(self.index[a], self.index[b], np.asarray(p0), np.asarray(p1)) for a, b, p0, p1 in creases]
        self.state_angles = []
        for st in sheet.states:
            _, ang = fold_angles(sheet, st)
            self.state_angles.append(np.array(ang))
        self.state_names = [s[0] for s in sheet.states]
        self.adj = [[] for _ in self.facets]
        for ci, (a, b, _, _) in enumerate(self.creases):
            self.adj[a].append((b, ci))
            self.adj[b].append((a, ci))
        self.areas = np.array([abs(_area(p)) for p in self.polys])

    def state(self, name):
        return self.state_names.index(name)

    def flat_transform(self, k, fi):
        label, st = self.sheet.states[k]
        anc = self.sheet.ancestor_in(self.facets[fi].id, st)
        return embed2d(st[anc][0])

    def tree(self, root):
        parent = [None] * len(self.facets)
        order = [root]
        seen = {root}
        q = deque([root])
        while q:
            u = q.popleft()
            # prefer long creases for the tree (better conditioned)
            for v, ci in sorted(self.adj[u], key=lambda t: -np.linalg.norm(self.creases[t[1]][3] - self.creases[t[1]][2])):
                if v not in seen:
                    seen.add(v)
                    parent[v] = (u, ci)
                    order.append(v)
                    q.append(v)
        assert len(order) == len(self.facets), "crease graph not connected"
        tree_edges = {parent[v][1] for v in order[1:]}
        loops = [ci for ci in range(len(self.creases)) if ci not in tree_edges]
        return parent, order, loops

    def fk(self, angles, root, root_tf, tree):
        parent, order, _ = tree
        T = [None] * len(self.facets)
        T[root] = root_tf
        for v in order[1:]:
            u, ci = parent[v]
            a, b, p0, p1 = self.creases[ci]
            h, _ = hinge(p0, p1, self.polys[v], angles[ci])
            T[v] = T[u] @ h
        return T


def _area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


class StepSolver:
    """Solves one step's fold angles over progress samples."""

    def __init__(self, model, root, w_close=200.0, w_active=0.4, w_still=2.0):
        self.m = model
        self.root = root
        self.tree = model.tree(root)
        self.w_close = w_close
        self.w_active = w_active
        self.w_still = w_still
        parent, order, loops = self.tree
        # descendants per tree crease (for the analytic Jacobian)
        n = len(model.facets)
        self.path = [[] for _ in range(n)]  # tree creases from root to facet
        for v in order[1:]:
            u, ci = parent[v]
            self.path[v] = self.path[u] + [ci]
        self.loops = loops

    def residual_and_jac(self, x, target, weights):
        m = self.m
        T = m.fk(x, self.root, np.eye(4), self.tree)
        nC = len(m.creases)
        # world axis and point of every crease (computed from the facet on the parent side)
        parent, order, loops = self.tree
        axes = np.zeros((nC, 3))
        pts = np.zeros((nC, 3))
        for ci, (a, b, p0, p1) in enumerate(m.creases):
            base = a
            if parent[b] is not None and parent[b][1] == ci:
                base = a  # child is b
            elif parent[a] is not None and parent[a][1] == ci:
                base = b  # child is a
            child = b if base == a else a
            _, d = hinge(p0, p1, m.polys[child], 0.0)
            axes[ci] = T[base][:3, :3] @ d
            pts[ci] = T[base][:3, :3] @ np.array([p0[0], p0[1], 0.0]) + T[base][:3, 3]
        rows = []
        J = []
        for ci in loops:
            a, b, p0, p1 = m.creases[ci]
            h, d = hinge(p0, p1, m.polys[b], x[ci])
            TA = T[a] @ h
            c = m.polys[b].mean(axis=0)
            for q in (p0, p1, c):
                ql = np.array([q[0], q[1], 0.0, 1.0])
                PA = (TA @ ql)[:3]
                PB = (T[b] @ ql)[:3]
                rows.append(self.w_close * (PA - PB))
                jr = np.zeros((3, nC))
                for e in self.path[a]:
                    jr[:, e] += np.cross(axes[e], PA - pts[e])
                for e in self.path[b]:
                    jr[:, e] -= np.cross(axes[e], PB - pts[e])
                # this loop crease's own angle, axis taken in world via facet a
                ax = T[a][:3, :3] @ d
                pa = T[a][:3, :3] @ np.array([p0[0], p0[1], 0.0]) + T[a][:3, 3]
                jr[:, ci] += np.cross(ax, PA - pa)
                J.append(self.w_close * jr)
        r = np.concatenate(rows + [weights * (x - target)])
        Jm = np.vstack(J + [np.diag(weights)])
        return r, Jm

    def solve(self, a0, a1, samples, x0=None, bump=None, init="previous"):
        """Return angles at each progress sample (list of arrays). bump: per-crease extra target offset at mid-step
        (sin(pi s) profile), used to let a closed flap breathe open while its tip passes inside."""
        active = np.abs(a1 - a0) > 1e-6
        if bump is not None:
            active = active | (np.abs(bump) > 0)
        weights = np.where(active, self.w_active, self.w_still)
        x = a0.copy() if x0 is None else x0.copy()
        out = []
        for s in samples:
            target = a0 + (a1 - a0) * s
            if bump is not None:
                target = target + bump * math.sin(math.pi * s)
            if init == "target":
                x = target.copy()
            elif init == "blend" and out:
                x = 0.5 * (x + target)
            res = least_squares(
                lambda v: self.residual_and_jac(v, target, weights)[0],
                x,
                jac=lambda v: self.residual_and_jac(v, target, weights)[1],
                method="lm",
                xtol=1e-10,
                ftol=1e-10,
                max_nfev=200,
            )
            x = res.x
            out.append(x.copy())
        return out

    def closure_error(self, x):
        r, _ = self.residual_and_jac(x, x, np.zeros(len(x)))
        return np.abs(r).max() / self.w_close


def crease_image(model, k, ci):
    a, b, p0, p1 = model.creases[ci]
    label, st = model.sheet.states[k]
    anc = model.sheet.ancestor_in(model.facets[a].id, st)
    m = st[anc][0]
    from flatfold import apply
    return apply(m, [p0, p1])


def state_layers(model):
    from flatfold import layers
    out = []
    for k, st in enumerate(model.sheet.states):
        lay = layers(model.sheet, st)
        dets = []
        L = []
        for i, f in enumerate(model.facets):
            label, s2 = st
            anc = model.sheet.ancestor_in(f.id, s2)
            dets.append(1.0 if np.linalg.det(s2[anc][0][:2, :2]) > 0 else -1.0)
            L.append(lay[f.id])
        out.append(np.array(L, float) * np.array(dets))
    return out  # signed layer: along the facet's own paper normal


def world_polys(model, T, signed_layer, thickness):
    polys = []
    for i, Tf in enumerate(T):
        P = np.c_[model.polys[i], np.zeros(len(model.polys[i])), np.ones(len(model.polys[i]))] @ Tf.T
        n = Tf[:3, :3] @ np.array([0.0, 0.0, 1.0])
        polys.append(P[:, :3] + n * signed_layer[i] * thickness)
    return polys
