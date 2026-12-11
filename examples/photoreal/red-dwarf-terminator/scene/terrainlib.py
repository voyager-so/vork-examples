"""Read back the ground from step 20/35: heights and fields at arbitrary points."""
import numpy as np

from common import WORK

ORDER = ['macro', 'near', 'mid', 'far']


class Terrain:
    def __init__(self, path=None):
        self.d = np.load(path or (WORK / 'terrain' / 'levels.npz'))
        self.ax = {n: (self.d[f'{n}_x'], self.d[f'{n}_z']) for n in ORDER}
        self._cache = {}
        self.extra = {}
        mp = WORK / 'terrain' / 'masks.npz'
        if path is None and mp.exists():
            self.extra = np.load(mp)

    def grid(self, level, key):
        k = (level, key)
        if k not in self._cache:
            name = f'{level}_{key}'
            self._cache[k] = self.extra[name] if name in self.extra else self.d[name]
        return self._cache[k]

    def has(self, level, key):
        return f'{level}_{key}' in self.extra or f'{level}_{key}' in self.d

    @staticmethod
    def _bilinear(xs, zs, G, X, Z):
        ix = np.clip(np.searchsorted(xs, X, side='right') - 1, 0, len(xs) - 2)
        iz = np.clip(np.searchsorted(zs, Z, side='right') - 1, 0, len(zs) - 2)
        fx = np.clip((X - xs[ix]) / (xs[ix + 1] - xs[ix]), 0, 1); fz = np.clip((Z - zs[iz]) / (zs[iz + 1] - zs[iz]), 0, 1)
        return (G[iz, ix] * (1 - fx) * (1 - fz) + G[iz, ix + 1] * fx * (1 - fz)
                + G[iz + 1, ix] * (1 - fx) * fz + G[iz + 1, ix + 1] * fx * fz)

    def level_of(self, x, z):
        """Index into ORDER of the finest grid containing each point."""
        x = np.asarray(x, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
        lv = np.full(x.shape, len(ORDER) - 1)
        for i in range(len(ORDER) - 2, -1, -1):
            xs, zs = self.ax[ORDER[i]]
            inside = (x >= xs[0]) & (x <= xs[-1]) & (z >= zs[0]) & (z <= zs[-1])
            lv[inside] = i
        return lv

    def sample(self, key, x, z, levels=None):
        """Field `key` at points, read from the finest grid that has them (and has the field)."""
        x = np.asarray(x, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
        out = np.zeros(x.shape)
        lv = self.level_of(x, z)
        for i, name in enumerate(ORDER):
            m = lv == i
            if not m.any():
                continue
            use = name
            j = i
            while not self.has(use, key) and j < len(ORDER) - 1:
                j += 1; use = ORDER[j]
            xs, zs = self.ax[use]
            out[m] = self._bilinear(xs, zs, self.grid(use, key), x[m], z[m])
        return out

    def height(self, x, z):
        return self.sample('H', x, z)
