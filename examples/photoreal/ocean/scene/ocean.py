#!/usr/bin/env python3
"""Ocean surface: a Tessendorf FFT wave field in several cascades, sampled onto a camera-projected grid.

Spectrum: JONSWAP wind sea (U10, fetch) with a cos^2s spreading function, plus an optional narrow long-period
swell. Each cascade is a periodic tile of size L with N^2 samples and owns one band of wavenumbers, so the
cascades add without double counting and the long tiles hide the short tiles' repetition.

Per vertex we evaluate height, horizontal (choppy) displacement and the displacement Jacobian; foam comes from
the Jacobian (folding crests) accumulated over the last few seconds so whitecaps leave trails. Cascades finer
than the local grid spacing are faded out (they would only alias); their slope variance goes into roughness.
"""
import math
import numpy as np

G = 9.81
import os
NPROC = int(os.environ.get('OCEAN_PROCS', os.cpu_count() or 1))
_JOB = None


def _work(rng_):
    a, b = rng_
    o, x, z, sp, keys, skip = _JOB
    out, un = o._sample(x[a:b], z[a:b], None if sp is None else sp[a:b], keys, skip)
    return out, np.asarray(un, float)


def jonswap(omega, U10, fetch, gamma=3.3):
    """JONSWAP frequency spectrum S(omega) [m^2 s] (Hasselmann et al. 1973)."""
    omega = np.maximum(omega, 1e-6)
    X = G * fetch / U10 ** 2
    alpha = 0.076 * X ** -0.22
    wp = 22.0 * (G * G / (U10 * fetch)) ** (1 / 3)
    sigma = np.where(omega <= wp, 0.07, 0.09)
    r = np.exp(-(omega - wp) ** 2 / (2 * sigma ** 2 * wp ** 2))
    return alpha * G * G / omega ** 5 * np.exp(-1.25 * (wp / omega) ** 4) * gamma ** r, wp


def spreading(theta, s):
    """Longuet-Higgins cos^2s(theta/2), normalised over theta in (-pi, pi]."""
    from math import gamma as Gm
    norm = 2 ** (2 * s - 1) / math.pi * Gm(s + 1) ** 2 / Gm(2 * s + 1)
    return norm * np.abs(np.cos(theta / 2)) ** (2 * s)


class Cascade:
    def __init__(self, L, N, klo, khi, spec, rng):
        self.L, self.N = L, N
        k1 = 2 * math.pi * np.fft.fftfreq(N, L / N)
        KX, KZ = np.meshgrid(k1, k1, indexing='xy')     # array [z, x]
        K = np.hypot(KX, KZ)
        band = (K >= klo) & (K < khi)
        Ks = np.where(K > 0, K, 1.0)
        dk = (2 * math.pi / L) ** 2
        S = np.where(band, spec(KX, KZ, Ks), 0.0)        # S(kx, kz) [m^4]
        amp = np.sqrt(S * dk) / 2.0                     # E|h0|^2 = S dk / 2, so var(h) = sum S dk
        xi = rng.normal(size=(2, N, N))
        self.h0 = amp * (xi[0] + 1j * xi[1])
        self.KX, self.KZ, self.K = KX, KZ, Ks
        self.band = band
        self.omega = np.sqrt(G * Ks)
        self.kmin_band = klo
        # shortest wavelength this cascade holds (for filtering against grid spacing)
        self.lam_min = 2 * math.pi / min(khi, math.pi * N / L)
        self.lam_max = 2 * math.pi / max(klo, 2 * math.pi / L)
        self.slope_var = float(np.sum(S * dk * Ks ** 2))  # mean square slope held here

    def fields(self, t, chop):
        N = self.N
        h0m = np.conj(np.roll(np.flip(self.h0, (0, 1)), 1, (0, 1)))   # conj(h0(-k))
        e = np.exp(1j * self.omega * t)
        hk = self.h0 * e + h0m * np.conj(e)
        sc = N * N
        ik = 1j
        kx, kz, k = self.KX, self.KZ, self.K
        out = {}
        out['h'] = np.fft.ifft2(hk).real * sc
        out['dx'] = np.fft.ifft2(-ik * kx / k * hk).real * sc * chop
        out['dz'] = np.fft.ifft2(-ik * kz / k * hk).real * sc * chop
        out['sx'] = np.fft.ifft2(ik * kx * hk).real * sc            # dh/dx
        out['sz'] = np.fft.ifft2(ik * kz * hk).real * sc            # dh/dz
        out['jxx'] = np.fft.ifft2(kx * kx / k * hk).real * sc * chop  # d(dx)/dx
        out['jzz'] = np.fft.ifft2(kz * kz / k * hk).real * sc * chop
        out['jxz'] = np.fft.ifft2(kx * kz / k * hk).real * sc * chop
        return out


def bilerp(F, L, x, z):
    """periodic bilinear sample of F[z, x] (tile size L) at world (x, z)"""
    N = F.shape[0]
    u = np.asarray(x) / L * N; v = np.asarray(z) / L * N
    i0 = np.floor(u).astype(np.int64); j0 = np.floor(v).astype(np.int64)
    fu = u - i0; fv = v - j0
    i0 %= N; j0 %= N; i1 = (i0 + 1) % N; j1 = (j0 + 1) % N
    return ((F[j0, i0] * (1 - fu) + F[j0, i1] * fu) * (1 - fv) + (F[j1, i0] * (1 - fu) + F[j1, i1] * fu) * fv)


class Ocean:
    def __init__(self, U10=9.0, wind_dir_deg=0.0, fetch=200e3, spread_s=6.0, swell=None, chop=0.85, seed=1,
                 cascades=((900.0, 512), (150.0, 512), (24.0, 512), (4.1, 512)), damp_short=0.0015, gamma=3.3,
                 amp_scale=1.0):
        """wind_dir_deg: direction the wind blows TOWARDS, measured from +X towards +Z (degrees).
        swell: dict(height=Hs metres, period=s, dir_deg, spread_s) or None."""
        self.chop = chop
        rng = np.random.default_rng(seed)
        wd = math.radians(wind_dir_deg)

        def spec(KX, KZ, K):
            om = np.sqrt(G * K)
            S_om, wp = jonswap(om, U10, fetch, gamma)
            dom_dk = 0.5 * np.sqrt(G / K)
            th = np.arctan2(KZ, KX) - wd
            th = (th + math.pi) % (2 * math.pi) - math.pi
            # wider spreading away from the peak (Donelan-like): s falls for short waves
            s_k = spread_s * np.clip((om / wp) ** -2.5, 0.25, 1.0) if spread_s > 0 else 0.0
            D = spreading(th, s_k) if np.isscalar(s_k) else _spread_arr(th, s_k)
            S = S_om * dom_dk * D / K
            if swell:
                Ts = swell['period']; wps = 2 * math.pi / Ts
                Hs = swell['height']
                # narrow-band swell (JONSWAP shape, gamma 7) scaled to significant height Hs
                sig = np.where(om <= wps, 0.07, 0.09)
                shape = wps ** 5 / np.maximum(om, 1e-6) ** 5 * np.exp(-1.25 * (wps / np.maximum(om, 1e-6)) ** 4) * 7.0 ** np.exp(-(om - wps) ** 2 / (2 * sig ** 2 * wps ** 2))
                omg = np.linspace(0.2 * wps, 4 * wps, 4000)
                sg = np.where(omg <= wps, 0.07, 0.09)
                ref = wps ** 5 / omg ** 5 * np.exp(-1.25 * (wps / omg) ** 4) * 7.0 ** np.exp(-(omg - wps) ** 2 / (2 * sg ** 2 * wps ** 2))
                m0 = np.trapezoid(ref, omg) if hasattr(np, 'trapezoid') else np.trapz(ref, omg)
                S_sw = shape * (Hs / 4) ** 2 / m0
                ths = np.arctan2(KZ, KX) - math.radians(swell['dir_deg'])
                ths = (ths + math.pi) % (2 * math.pi) - math.pi
                S = S + S_sw * dom_dk * spreading(ths, swell.get('spread_s', 40.0)) / K
            S = S * np.exp(-(K * damp_short) ** 2) * amp_scale
            return S

        cs = sorted(cascades, key=lambda c: -c[0])
        self.cascades = []
        for i, (L, N) in enumerate(cs):
            klo = 2 * math.pi / L if i == 0 else self.cascades[-1].khi
            # each cascade's band ends a bit below its own Nyquist, where the next cascade takes over
            khi = 2 * math.pi / cs[i + 1][0] * 6.0 if i + 1 < len(cs) else math.pi * N / L * 0.9
            khi = min(khi, math.pi * N / L * 0.9)
            c = Cascade(L, N, klo, khi, spec, rng)
            c.khi = khi
            self.cascades.append(c)
        self._t = None

    def at_time_copy(self, t):
        import copy
        c = copy.copy(self); c.F = [cc.fields(t, self.chop) for cc in self.cascades]; c._t = t
        return c

    def at_time(self, t):
        self._t = t
        self.F = [c.fields(t, self.chop) for c in self.cascades]
        return self

    def sample(self, x, z, spacing=None, keys=('h', 'dx', 'dz', 'sx', 'sz', 'jxx', 'jzz', 'jxz'), skip=()):
        """parallel over vertex chunks (fork workers) for big inputs"""
        x = np.asarray(x, float); z = np.asarray(z, float)
        if x.size < 400000 or NPROC < 2:
            return self._sample(x, z, spacing, keys, skip)
        global _JOB
        sp = None if spacing is None else np.broadcast_to(np.asarray(spacing, float), x.shape)
        _JOB = (self, x, z, sp, keys, skip)
        cuts = np.linspace(0, x.size, NPROC + 1).astype(int)
        import multiprocessing as mp
        with mp.get_context('fork').Pool(NPROC) as pool:
            parts = pool.map(_work, list(zip(cuts[:-1], cuts[1:])))
        _JOB = None
        out = {k: np.concatenate([p[0][k] for p in parts]) for k in keys}
        return out, np.concatenate([np.broadcast_to(p[1], (b - a,)) for p, a, b in zip(parts, cuts[:-1], cuts[1:])])

    def _sample(self, x, z, spacing=None, keys=('h', 'dx', 'dz', 'sx', 'sz', 'jxx', 'jzz', 'jxz'), skip=()):
        """sum the cascades at undisplaced (x, z); cascades with wavelengths below ~2 grid spacings fade out.
        Returns dict of arrays and the unresolved mean-square slope."""
        x = np.asarray(x, float); z = np.asarray(z, float)
        out = {k: np.zeros(x.shape) for k in keys}
        unres = np.zeros(x.shape)
        for ci, (c, F) in enumerate(zip(self.cascades, self.F)):
            if spacing is None:
                w = 1.0
            else:
                # full weight when the cascade's shortest wave spans >= 6 spacings; zero when its longest < 3
                lo = np.log(c.lam_min / (6 * spacing)); hi = np.log(c.lam_max / (3 * spacing))
                w = np.clip(hi / np.maximum(hi - lo, 1e-6), 0, 1)
                w = np.where(lo >= 0, 1.0, w)
            if np.all(np.asarray(w) == 0):
                unres += c.slope_var
                continue
            if ci not in skip:      # skipped cascades (e.g. the finest, carried by a normal map) only count as unresolved
                for k in keys:
                    out[k] += w * bilerp(F[k], c.L, x, z)
            unres += (1 - np.asarray(w) ** 2) * c.slope_var
        return out, unres

    def jacobian(self, s):
        return (1 + s['jxx']) * (1 + s['jzz']) - s['jxz'] ** 2


def _spread_arr(th, s):
    gammaln = np.vectorize(math.lgamma)
    lnorm = (2 * s - 1) * math.log(2) - math.log(math.pi) + 2 * gammaln(s + 1) - gammaln(2 * s + 1)
    return np.exp(lnorm + 2 * s * np.log(np.maximum(np.abs(np.cos(th / 2)), 1e-300)))


def fbm(x, z, octaves=5, base=1.0, seed=0):
    """cheap value-noise fbm in [0, 1] for foam breakup"""
    rng = np.random.default_rng(seed)
    acc = np.zeros(np.shape(x)); amp = 0.5; tot = 0
    for o in range(octaves):
        f = base * 2 ** o
        n = 256
        tab = rng.random((n, n))
        u = np.asarray(x) * f; v = np.asarray(z) * f
        i0 = np.floor(u).astype(np.int64); j0 = np.floor(v).astype(np.int64)
        fu = u - i0; fv = v - j0
        fu = fu * fu * (3 - 2 * fu); fv = fv * fv * (3 - 2 * fv)
        a = tab[j0 % n, i0 % n]; b = tab[j0 % n, (i0 + 1) % n]; c = tab[(j0 + 1) % n, i0 % n]; d = tab[(j0 + 1) % n, (i0 + 1) % n]
        acc += amp * ((a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv)
        tot += amp; amp *= 0.5
    return acc / tot


def normal_map(o, ci=-1):
    """tangent-space normal map (RGB uint8, rows = +z, cols = +x) of one cascade's slopes; tiles with period L"""
    c, F = o.cascades[ci], o.F[ci]
    n = np.stack([-F['sx'], -F['sz'], np.ones_like(F['sx'])], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return (np.clip(n * 0.5 + 0.5, 0, 1) * 255 + 0.5).astype(np.uint8), c.L
