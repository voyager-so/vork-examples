"""Fast grid-accelerated barycentric terrain height & normal sampler."""
from pathlib import Path
import numpy as np


class TerrainQuery:
    def __init__(self, npz_path: Path):
        d = np.load(npz_path)
        self.pos = d["pos"].astype(np.float64)
        self.nor = d["nor"].astype(np.float64)
        self.idx = d["idx"].astype(np.int64)

        v0 = self.pos[self.idx[:, 0]]
        v1 = self.pos[self.idx[:, 1]]
        v2 = self.pos[self.idx[:, 2]]
        self.v0 = v0
        self.v1 = v1
        self.v2 = v2
        self.tri_min_x = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
        self.tri_max_x = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
        self.tri_min_z = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2])
        self.tri_max_z = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2])

        self.x0 = float(self.pos[:, 0].min()) - 1e-3
        self.z0 = float(self.pos[:, 2].min()) - 1e-3
        self.x1 = float(self.pos[:, 0].max()) + 1e-3
        self.z1 = float(self.pos[:, 2].max()) + 1e-3
        self.cell = 2.0
        self.nx = int(np.ceil((self.x1 - self.x0) / self.cell))
        self.nz = int(np.ceil((self.z1 - self.z0) / self.cell))
        self.grid = [[] for _ in range(self.nx * self.nz)]

        ix0 = np.clip(((self.tri_min_x - self.x0) / self.cell).astype(np.int64), 0, self.nx - 1)
        ix1 = np.clip(((self.tri_max_x - self.x0) / self.cell).astype(np.int64), 0, self.nx - 1)
        iz0 = np.clip(((self.tri_min_z - self.z0) / self.cell).astype(np.int64), 0, self.nz - 1)
        iz1 = np.clip(((self.tri_max_z - self.z0) / self.cell).astype(np.int64), 0, self.nz - 1)

        for ti in range(len(self.idx)):
            for iz in range(iz0[ti], iz1[ti] + 1):
                row = iz * self.nx
                for ix in range(ix0[ti], ix1[ti] + 1):
                    self.grid[row + ix].append(ti)

        self.grid = [np.array(lst, dtype=np.int64) if lst else None for lst in self.grid]

    def sample(self, x: float, z: float):
        """Return (max_y, normal_vec3) at world (x, z)."""
        ix = int(np.clip((x - self.x0) / self.cell, 0, self.nx - 1))
        iz = int(np.clip((z - self.z0) / self.cell, 0, self.nz - 1))
        cands = self.grid[iz * self.nx + ix]
        best_y = None
        best_n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if cands is not None:
            v0 = self.v0[cands]
            v1 = self.v1[cands]
            v2 = self.v2[cands]
            ax, az = v0[:, 0], v0[:, 2]
            bx, bz = v1[:, 0], v1[:, 2]
            cx, cz = v2[:, 0], v2[:, 2]
            v0x, v0z = bx - ax, bz - az
            v1x, v1z = cx - ax, cz - az
            v2x, v2z = x - ax, z - az
            den = v0x * v1z - v1x * v0z
            ok = np.abs(den) > 1e-10
            if np.any(ok):
                u = np.where(ok, (v2x * v1z - v1x * v2z) / np.where(ok, den, 1.0), -1.0)
                v = np.where(ok, (v0x * v2z - v2x * v0z) / np.where(ok, den, 1.0), -1.0)
                w = 1.0 - u - v
                eps = -1e-4
                hits = ok & (u >= eps) & (v >= eps) & (w >= eps)
                if np.any(hits):
                    ys = w[hits] * v0[hits, 1] + u[hits] * v1[hits, 1] + v[hits] * v2[hits, 1]
                    k = int(np.argmax(ys))
                    best_y = float(ys[k])
                    hit_ti = cands[hits][k]
                    e1 = self.v1[hit_ti] - self.v0[hit_ti]
                    e2 = self.v2[hit_ti] - self.v0[hit_ti]
                    n = np.cross(e1, e2)
                    nl = float(np.linalg.norm(n))
                    if nl > 1e-10:
                        n /= nl
                        if n[1] < 0:
                            n = -n
                        best_n = n
        if best_y is None:
            d2 = (self.pos[:, 0] - x) ** 2 + (self.pos[:, 2] - z) ** 2
            j = int(np.argmin(d2))
            best_y = float(self.pos[j, 1])
            best_n = self.nor[j]
        return best_y, best_n

    def max_height_under_hull(self, cx: float, cz: float, hull_verts_rotated: np.ndarray) -> float:
        """Return minimum body-center Y so every rotated hull vertex clears the terrain."""
        req = -1e9
        for vx, vy, vz in hull_verts_rotated:
            ty, _ = self.sample(cx + vx, cz + vz)
            req = max(req, ty - vy)
        ty_c, _ = self.sample(cx, cz)
        min_vy = float(hull_verts_rotated[:, 1].min())
        req = max(req, ty_c - min_vy)
        return float(req)
