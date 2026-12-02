"""Noise for textures: tileable spectral fields (2D) and lattice value noise (3D), numpy only."""
import numpy as np


def spectral(n, beta=2.0, seed=0, fmin=1.0, fmax=None, aniso=(1.0, 1.0)):
    """Tileable n x n field with power spectrum ~ 1/f^beta between fmin and fmax (cycles per tile). Zero mean, unit std."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, n))
    F = np.fft.fft2(w)
    fx = np.fft.fftfreq(n) * n * aniso[0]; fy = np.fft.fftfreq(n) * n * aniso[1]
    FX, FY = np.meshgrid(fx, fy)
    f = np.sqrt(FX ** 2 + FY ** 2)
    amp = np.where(f > 0, np.maximum(f, 1e-6) ** (-beta / 2), 0)
    amp[f < fmin] = 0
    if fmax is not None:
        amp *= np.exp(-(f / fmax) ** 4)
    out = np.real(np.fft.ifft2(F * amp))
    out -= out.mean(); out /= out.std() + 1e-12
    return out


def spectral_rect(h, w, beta=2.0, seed=0, fmin=1.0, fmax=None):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((h, w))
    F = np.fft.fft2(x)
    fy = np.fft.fftfreq(h) * h; fx = np.fft.fftfreq(w) * w
    FX, FY = np.meshgrid(fx, fy)
    f = np.sqrt(FX ** 2 + FY ** 2)
    amp = np.where(f > 0, np.maximum(f, 1e-6) ** (-beta / 2), 0)
    amp[f < fmin] = 0
    if fmax is not None:
        amp *= np.exp(-(f / fmax) ** 4)
    out = np.real(np.fft.ifft2(F * amp)); out -= out.mean(); out /= out.std() + 1e-12
    return out


def normal_from_height(h, strength, wrap=True):
    """Tangent-space normal map (+Y green = up in image = -v) from height in texel units * strength."""
    if wrap:
        dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
        dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    else:
        dy, dx = np.gradient(h)
    nx = -dx * strength; ny = dy * strength  # image row increases downward = -v... v=0 at image top so +v is down
    nz = np.ones_like(h)
    l = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.stack([nx / l, ny / l, nz / l], -1)


def to_u8(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def enc_normal(n):
    return to_u8(n * 0.5 + 0.5)


def lin2srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


# ---------- 3D value noise
class Noise3:
    def __init__(self, seed=0, size=64):
        rng = np.random.default_rng(seed)
        self.n = size
        self.g = rng.random((size, size, size)).astype(np.float32)

    def value(self, p):
        p = np.asarray(p, np.float64)
        n = self.n
        i = np.floor(p).astype(np.int64); f = p - i
        f = f * f * f * (f * (f * 6 - 15) + 10)
        x0, y0, z0 = (i[..., 0] % n), (i[..., 1] % n), (i[..., 2] % n)
        x1, y1, z1 = (x0 + 1) % n, (y0 + 1) % n, (z0 + 1) % n
        g = self.g
        c = lambda a, b, cc: g[a, b, cc]
        fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
        v00 = c(x0, y0, z0) * (1 - fx) + c(x1, y0, z0) * fx
        v10 = c(x0, y1, z0) * (1 - fx) + c(x1, y1, z0) * fx
        v01 = c(x0, y0, z1) * (1 - fx) + c(x1, y0, z1) * fx
        v11 = c(x0, y1, z1) * (1 - fx) + c(x1, y1, z1) * fx
        v0 = v00 * (1 - fy) + v10 * fy; v1 = v01 * (1 - fy) + v11 * fy
        return (v0 * (1 - fz) + v1 * fz) * 2 - 1

    def fbm(self, p, octaves=5, lac=2.03, gain=0.5):
        p = np.asarray(p, np.float64); s = 0; a = 1; tot = 0
        for k in range(octaves):
            s = s + a * self.value(p + k * 17.31); tot += a
            p = p * lac; a *= gain
        return s / tot
