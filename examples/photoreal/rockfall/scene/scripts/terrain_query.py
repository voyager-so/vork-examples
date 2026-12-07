#!/usr/bin/env python3
"""Exact vertical ray-triangle height and normal query against the baked hero terrain mesh."""
import numpy as np
from pathlib import Path


class TerrainQuery:
    def __init__(self, npz_path: Path, cell_size: float = 1.5):
        data = np.load(npz_path)
        self.pos = data["pos"].astype(np.float64)
        self.idx = data["idx"].astype(np.int64)
        self.v0 = self.pos[self.idx[:, 0]]
        self.v1 = self.pos[self.idx[:, 1]]
        self.v2 = self.pos[self.idx[:, 2]]
        # Triangle normals (outward +Y)
        n = np.cross(self.v1 - self.v0, self.v2 - self.v0)
        nl = np.linalg.norm(n, axis=1, keepdims=True)
        self.fnor = n / np.maximum(nl, 1e-12)

        # Build 2D spatial hash over XZ bounding boxes
        self.cell = cell_size
        xmin = np.minimum(np.minimum(self.v0[:, 0], self.v1[:, 0]), self.v2[:, 0])
        xmax = np.maximum(np.maximum(self.v0[:, 0], self.v1[:, 0]), self.v2[:, 0])
        zmin = np.minimum(np.minimum(self.v0[:, 2], self.v1[:, 2]), self.v2[:, 2])
        zmax = np.maximum(np.maximum(self.v0[:, 2], self.v1[:, 2]), self.v2[:, 2])
        self.grid = {}
        ix0 = np.floor(xmin / cell_size).astype(int)
        ix1 = np.floor(xmax / cell_size).astype(int)
        iz0 = np.floor(zmin / cell_size).astype(int)
        iz1 = np.floor(zmax / cell_size).astype(int)
        for ti in range(len(self.idx)):
            for cx in range(ix0[ti], ix1[ti] + 1):
                for cz in range(iz0[ti], iz1[ti] + 1):
                    self.grid.setdefault((cx, cz), []).append(ti)

    def sample(self, x: float, z: float):
        """Return (y_max, normal_vec3) at (x, z) by exact vertical ray-triangle test."""
        cx = int(np.floor(x / self.cell))
        cz = int(np.floor(z / self.cell))
        tris = self.grid.get((cx, cz))
        best_y = None
        best_n = np.array([0.0, 1.0, 0.0])
        if tris:
            for ti in tris:
                a = self.v0[ti]
                b = self.v1[ti]
                c = self.v2[ti]
                # 2D barycentric in XZ
                v0x, v0z = c[0] - a[0], c[2] - a[2]
                v1x, v1z = b[0] - a[0], b[2] - a[2]
                v2x, v2z = x - a[0], z - a[2]
                denom = v0x * v1z - v1x * v0z
                if abs(denom) < 1e-12:
                    continue
                u = (v2x * v1z - v1x * v2z) / denom
                v = (v0x * v2z - v2x * v0z) / denom
                if u >= -1e-6 and v >= -1e-6 and (u + v) <= 1.0 + 1e-6:
                    y = a[1] + u * (c[1] - a[1]) + v * (b[1] - a[1])
                    if best_y is None or y > best_y:
                        best_y = y
                        best_n = self.fnor[ti]
        if best_y is None:
            # Fallback to nearest vertex
            d2 = (self.pos[:, 0] - x) ** 2 + (self.pos[:, 2] - z) ** 2
            k = int(np.argmin(d2))
            return float(self.pos[k, 1]), np.array([0.0, 1.0, 0.0])
        return float(best_y), best_n

    def max_height_under_hull(self, cx: float, cz: float, hull_world_xz: np.ndarray):
        """Return max (terrain_y - local_y_bottom) so a convex hull placed at (cx, cy, cz)
        clears every terrain triangle beneath its footprint."""
        # Sample all hull vertices' XZ + center + midpoints
        pts = np.vstack([hull_world_xz[:, [0, 2]], [[0.0, 0.0]]])
        max_req_cy = -1e9
        for i in range(len(hull_world_xz)):
            vx, vy, vz = hull_world_xz[i]
            ty, _ = self.sample(cx + vx, cz + vz)
            req_cy = ty - vy
            if req_cy > max_req_cy:
                max_req_cy = req_cy
        # Also sample center & 8 ring points on XZ projection with lowest hull y
        min_vy = float(hull_world_xz[:, 1].min())
        rad = float(np.max(np.hypot(hull_world_xz[:, 0], hull_world_xz[:, 2])))
        for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            for rfac in (0.0, 0.5, 0.9):
                tx = cx + np.cos(ang) * rad * rfac
                tz = cz + np.sin(ang) * rad * rfac
                ty, _ = self.sample(tx, tz)
                req_cy = ty - min_vy
                if req_cy > max_req_cy:
                    max_req_cy = req_cy
        return float(max_req_cy)
