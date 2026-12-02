"""The river at night: water (a wave program), stepping stones, the home bank with reeds and bamboo, the far bank
with its festival lights, floating lanterns, the moon, stars, mist. World: Y up, the river flows toward +X, the
home bank is at z > 0.8, the far bank at z = -28. The water surface is at y = WL."""
import math, os
import numpy as np
from mesh import Mesh, merge, T, S, Rx as MRx, Ry as MRy, Rz as MRz, sphere, tube, box, revolve, grid_surface, recompute_normals, torus
from common import Kit, closed_out, face_out, save_rgb, save_gray, save_hdr, ss, light, BUILD, TEX
from noise import spectral, spectral_rect, normal_from_height, enc_normal
from PIL import Image

WL = -0.05                    # water level
RAFT_TOP = 0.009              # raft deck above the water when unladen
RAFT_W = 0.19
FAR_Z = -28.0

# ------------------------------------------------------------------ water waves (shared by the shader and the rafts)
def _waves():
    rng = np.random.default_rng(12)
    W = []
    lams = [1.9, 1.2, 0.74, 0.47, 0.31, 0.21, 0.145, 0.10, 0.071, 0.052, 0.038, 0.027]
    for i, lam in enumerate(lams):
        k = 2 * math.pi / lam
        ang = rng.normal(0.0, 0.75) + (math.pi if i % 5 == 4 else 0)      # mostly downstream, a few against
        om = math.sqrt(9.81 * k + 7.3e-5 * k ** 3)
        slope = 0.021 * (lam / 0.3) ** 0.08                               # each component's peak slope
        W.append((k * math.cos(ang), k * math.sin(ang), om + 0.10 * k * math.cos(ang), slope / k, rng.uniform(0, 6.283)))
    return W
WAVES = _waves()


def water_h(x, z, t, lam_min=0.3):
    """Height of the water above WL from the waves longer than lam_min (what a raft feels)."""
    h = 0.0
    for kx, kz, om, a, ph in WAVES:
        if 2 * math.pi / math.hypot(kx, kz) >= lam_min:
            h = h + a * np.sin(kx * x + kz * z - om * t + ph)
    return h


def water_slope(x, z, t, lam_min=0.3):
    gx = gz = 0.0
    for kx, kz, om, a, ph in WAVES:
        if 2 * math.pi / math.hypot(kx, kz) >= lam_min:
            c = a * np.cos(kx * x + kz * z - om * t + ph); gx = gx + c * kx; gz = gz + c * kz
    return gx, gz


N_SRC = 6


def water_program():
    rows = ",\n    ".join(f"float4({kx:.5f}, {kz:.5f}, {om:.5f}, {a:.7f})" for kx, kz, om, a, ph in WAVES)
    phs = ", ".join(f"{ph:.5f}" for *_, ph in WAVES)
    srcs = "\n".join(f"    float3 src{i} = float3(0.0, 0.0, 0.0);" for i in range(N_SRC))
    srcsum = " + ".join(f"source(p, i.src{i}, ctx.time, {0.7 * i:.1f})" for i in range(N_SRC))
    src = f"""// River water at night: a mirror with small travelling waves. The normal comes from a sum of sine waves
// (the same table drives the rafts in gen/setpiece.py). Waves too small for the pixel become roughness.
// Things that touch the water disturb it: `src` inputs (x, amplitude, z; animated) radiate fine ripples from a
// raft or a stone, and `ring` inputs (x, start time, z) carry the rings from a splash or a knock.
import vork;
static const int NW = {len(WAVES)};
static const float4 WAVES[NW] = {{
    {rows}
}};
static const float PHASE[NW] = {{ {phs} }};
struct Inputs {{
    float3 deep = float3(0.0025, 0.006, 0.008);
    float roughness = 0.035;
    float calm = 1.0;                 // scales every wave
    float3 ring0 = float3(0.0, -100.0, 0.0);   // x, start time, z
    float ring0_amp = 0.0;
    float3 ring1 = float3(0.0, -100.0, 0.0);
    float ring1_amp = 0.0;
    float3 ring2 = float3(0.0, -100.0, 0.0);
    float ring2_amp = 0.0;
{srcs}
}};
float2 ring(float2 p, float3 r, float amp, float t) {{
    float tau = t - r.y;
    if (tau <= 0.0 || amp <= 0.0) return float2(0.0);
    float2 d = p - r.xz; float rr = max(length(d), 0.004);
    float c = 0.23; float k = 85.0;                      // ring speed (m/s) and wavenumber
    float s = rr - c * tau;
    float w = 0.05 + 0.10 * tau;
    float env = exp(-clamp(s * s / (w * w), 0.0, 30.0)) * exp(-tau * 1.1) / sqrt(1.0 + rr * 14.0);
    float dh = amp * env * (-k * sin(k * s) - cos(k * s) * 2.0 * s / (w * w));
    return d / rr * dh;
}}
float2 source(float2 p, float3 s, float t, float ph) {{
    if (s.y <= 0.0) return float2(0.0);
    float2 d = p - s.xz; float rr = max(length(d), 0.004);
    if (rr > 1.6) return float2(0.0);
    float k = 105.0; float w = 19.0;                     // 6 cm ripples leaving at 0.18 m/s
    float env = exp(-rr * 3.2) / sqrt(1.0 + rr * 12.0) * clamp((rr - 0.07) * 20.0, 0.0, 1.0);
    return d / rr * (s.y * env * k * cos(k * rr - w * t + ph));
}}
Closure surface(ShadingContext ctx, Inputs i) {{
    float2 p = ctx.POSITION.xz;
    float fp = max(length(ctx.position_dx), length(ctx.position_dy));
    float2 g = float2(0.0); float lost = 0.0;
    for (int j = 0; j < NW; j++) {{
        float4 w = WAVES[j];
        float kk = length(w.xy);
        float keep = exp(-clamp(kk * fp * 0.9, 0.0, 6.0) * clamp(kk * fp * 0.9, 0.0, 6.0));
        float sl = w.w * kk * i.calm;
        g += w.xy * (w.w * i.calm * keep * cos(w.x * p.x + w.y * p.y - w.z * ctx.time + PHASE[j]));
        lost += 0.5 * sl * sl * (1.0 - keep * keep);
    }}
    float near = exp(-clamp(fp * 95.0, 0.0, 6.0) * clamp(fp * 95.0, 0.0, 6.0));
    g += ring(p, i.ring0, i.ring0_amp, ctx.time) + ring(p, i.ring1, i.ring1_amp, ctx.time) + ring(p, i.ring2, i.ring2_amp, ctx.time);
    g += near * ({srcsum});
    Closure c = {{}};
    c.base_color = i.deep;
    c.specular_ior = 1.333;
    float alpha = i.roughness * i.roughness;
    c.specular_roughness = clamp(sqrt(sqrt(alpha * alpha + 2.0 * lost)), 0.02, 0.6);
    c.geometry_normal = normalize(float3(-g.x, 1.0, -g.y));
    return c;
}}
"""
    with open(os.path.join(BUILD, "water.slang"), "w") as f:
        f.write(src)


MIST = """// River mist in a closed box: thickest on the water, thinning with height, with a faint haze above.
import vork;
struct Inputs { float3 scattering = float3(0.11, 0.118, 0.13); float falloff = 3.2; float haze = 0.006; float anisotropy = 0.55; };
MediumCoefficients medium(MediumContext ctx, Inputs inputs) {
    float3 p = clamp(ctx.world_position, float3(-40.0, -0.2, -50.0), float3(40.0, 12.0, 10.0));
    float y = max(p.y + 0.05, 0.0);
    float n = clamp(1.0 + 0.35 * clamp(sin(p.x * 0.9 + p.z * 0.37), -1.0, 1.0) * clamp(cos(p.z * 0.61 - p.x * 0.23), -1.0, 1.0), 0.5, 1.5);
    MediumCoefficients m;
    m.scattering = inputs.scattering * (exp(-inputs.falloff * y) * n) + float3(inputs.haze);
    m.absorption = float3(0.002);
    m.anisotropy = inputs.anisotropy;
    return m;
}
"""


# ------------------------------------------------------------------ textures
def stone_tex(prefix, n=1024, seed=11, col=(0.20, 0.20, 0.21), moss=0.0):
    h = spectral(n, 2.2, seed, fmin=2, fmax=200) * 0.7 + spectral(n, 1.0, seed + 1, fmin=60, fmax=500) * 0.3
    speck = spectral(n, 0.4, seed + 2, fmin=100, fmax=512)
    a = np.asarray(col)[None, None] * (0.8 + 0.25 * np.clip(h, -2, 2)[..., None] * 0.4)
    a = a * (1 + 0.25 * (speck > 1.6)[..., None]) * (1 - 0.35 * (speck < -1.8)[..., None])
    if moss > 0:
        m = np.clip((-(h) - 0.2) * 1.5 + spectral(n, 2.0, seed + 3, fmin=2, fmax=40) * 0.6, 0, 1) * moss
        mc = np.array([0.06, 0.12, 0.03]) * (0.8 + 0.4 * (spectral(n, 1.0, seed + 4, fmin=80, fmax=500)[..., None] * 0.3 + 0.5))
        a = a * (1 - m[..., None]) + mc * m[..., None]
    save_rgb(prefix + "_a.png", a)
    Image.fromarray(enc_normal(normal_from_height(h, 6.0))).save(os.path.join(TEX, prefix + "_n.png"))
    save_gray(prefix + "_r.png", 0.62 + 0.1 * np.clip(h, -2, 2) * 0.3)


def wood_tex(prefix, n=1024, seed=3, base=(0.36, 0.24, 0.13), dark=(0.16, 0.09, 0.04), rings=22.0):
    warp = spectral(n, 2.6, seed, fmin=1, fmax=10, aniso=(0.25, 1.0)) * 0.05
    fine = spectral(n, 1.2, seed + 1, fmin=30, fmax=400, aniso=(0.08, 1.0))
    y = np.mgrid[0:n, 0:n][0] / n
    ring = (0.5 + 0.5 * np.sin(2 * math.pi * (y + warp) * rings)) ** 3
    t = np.clip(0.30 * ring + 0.10 * fine + 0.15 * spectral(n, 2.0, seed + 2, fmin=2, fmax=30), 0, 1)
    a = np.asarray(base)[None, None] * (1 - t[..., None]) + np.asarray(dark)[None, None] * t[..., None]
    a *= (0.92 + 0.08 * spectral(n, 2.4, seed + 5, fmin=1, fmax=6))[..., None]
    save_rgb(prefix + "_a.png", a)
    Image.fromarray(enc_normal(normal_from_height(-0.6 * ring - 0.08 * np.clip(fine, -2, 2), 0.5))).save(os.path.join(TEX, prefix + "_n.png"))
    save_gray(prefix + "_r.png", 0.45 + 0.18 * t + 0.05 * fine)


def shade_tex(name, motif, seed, tint=(0.96, 0.78, 0.50), w=2048, h=512):
    """Paper for a floating lantern's four sides (u runs round the four faces), with a painted motif on each face."""
    y, x = np.mgrid[0:h, 0:w]
    u = x / w; v = 1 - y / h                    # v up
    fib = spectral_rect(h, w, 1.0, seed, fmin=60, fmax=700); cl = spectral_rect(h, w, 2.4, seed + 1, fmin=2, fmax=40)
    a = np.asarray(tint) * (0.93 + 0.04 * np.clip(fib, -2, 2)[..., None] + 0.04 * np.clip(cl, -2, 2)[..., None])
    fu = (u * 4) % 1.0 - 0.5; fv = v - 0.5      # face-local coordinates, each face 1 x 1
    ink = np.zeros((h, w)); col = np.array([0.70, 0.07, 0.03])
    if motif == "sun":
        ink = ss(0.27, 0.25, np.hypot(fu, fv * 1.07))
    elif motif == "waves":
        col = np.array([0.05, 0.10, 0.30])
        for row in range(4):
            cy = -0.52 + row * 0.13
            for kx in range(-3, 4):
                cx = kx * 0.25 + (0.125 if row % 2 else 0)
                rr = np.hypot(fu - cx, (fv - cy))
                for rad in (0.12, 0.085, 0.05):
                    ink = np.maximum(ink, ss(0.012, 0.006, np.abs(rr - rad)) * (fv > cy) * (fv < -0.02 + 0.03 * row))
    elif motif == "maple":
        th = np.arctan2(fv + 0.02, fu); rr = np.hypot(fu, fv + 0.02)
        lob = 0.16 + 0.15 * np.abs(np.cos(3.5 * (th - math.pi / 2))) ** 0.7
        ink = ss(1.0, 0.93, rr / lob) * (np.abs(th + math.pi / 2) > 0.3) + ss(0.012, 0.006, np.abs(fu)) * (fv < -0.1) * (fv > -0.36)
    elif motif == "stripes":
        ink = ss(0.03, 0.02, np.abs(fv - 0.36)) + ss(0.03, 0.02, np.abs(fv + 0.36))
    ink = np.clip(ink, 0, 1) * (0.85 + 0.15 * np.clip(cl, -1, 1))
    a = a * (1 - ink[..., None]) + col * ink[..., None]
    save_rgb(name + ".png", a)


# ------------------------------------------------------------------ stones
class Stone:
    """A pillowy boulder whose top is y = top(x, z): a superellipsoid, lobed in plan, with slow lumps."""

    def __init__(self, cx, cz, r, rot=0.0, top=0.0, b=0.075, squash=0.82, seed=0):
        self.c = np.array([cx, cz]); self.r = r; self.rot = rot; self.y = top; self.b = b; self.sq = squash
        rng = np.random.default_rng(seed + 100)
        self.l3, self.l5, self.p3, self.p5 = rng.uniform(0.04, 0.09), rng.uniform(0.02, 0.05), rng.uniform(0, 6.28), rng.uniform(0, 6.28)
        self.lump = rng.uniform(0, 6.28, 2)

    def _rr(self, th):
        return self.r * (1 + self.l3 * np.sin(3 * th + self.p3) + self.l5 * np.sin(5 * th + self.p5))

    def _lump(self, lx, lz):
        return 0.0028 * np.sin(lx / self.r * 4.2 + self.lump[0]) * np.cos(lz / self.r * 3.7 + self.lump[1])

    def local(self, x, z):
        dx, dz = np.asarray(x, float) - self.c[0], np.asarray(z, float) - self.c[1]
        c, s = math.cos(self.rot), math.sin(self.rot)
        return c * dx - s * dz, s * dx + c * dz

    def top(self, x, z):
        """Height of the upper surface at world (x, z); -inf outside the outline."""
        lx, lz = self.local(x, z)
        rr = self._rr(np.arctan2(lz, lx))
        s = np.abs(lx / rr) ** 3.2 + np.abs(lz / (rr * self.sq)) ** 3.2
        y = self.y - self.b + self.b * np.clip(1 - s, 0, 1) ** (1 / 3.2) + self._lump(lx, lz) * np.clip(1 - s, 0, 1)
        return np.where(s < 1, y, -np.inf)

    def edge(self, th_world):
        """Distance from the centre to the outline (where the top has dropped 8 mm) along a world direction."""
        lo, hi = 0.0, self.r * 1.4
        for _ in range(40):
            m = (lo + hi) / 2
            y = float(self.top(self.c[0] + m * math.cos(th_world), self.c[1] + m * math.sin(th_world)))
            if y > self.y - 0.008: lo = m
            else: hi = m
        return lo

    def mesh(self, segs=224, rings=112):
        def fn(U, V):
            th = U * 2 * math.pi; ph = V * math.pi
            d = np.stack([np.sin(ph) * np.cos(th), -np.cos(ph), np.sin(ph) * np.sin(th)], -1).reshape(-1, 3)
            rr = self._rr(np.arctan2(d[:, 2], d[:, 0]))
            q = (np.abs(d[:, 0]) / rr) ** 3.2 + (np.abs(d[:, 1]) / self.b) ** 3.2 + (np.abs(d[:, 2]) / (rr * self.sq)) ** 3.2
            p = d / (q ** (1 / 3.2))[:, None]
            s = np.abs(p[:, 0] / rr) ** 3.2 + np.abs(p[:, 2] / (rr * self.sq)) ** 3.2
            up = p[:, 1] > 0
            p[:, 1] = np.where(up, self.b * np.clip(1 - s, 0, 1) ** (1 / 3.2) + self._lump(p[:, 0], p[:, 2]) * np.clip(1 - s, 0, 1), p[:, 1] * 2.2)
            p[:, 1] += self.y - self.b
            c, sn = math.cos(-self.rot), math.sin(-self.rot)
            x = c * p[:, 0] - sn * p[:, 2] + self.c[0]; z = sn * p[:, 0] + c * p[:, 2] + self.c[1]
            return np.stack([x, p[:, 1], z], -1).reshape(U.shape + (3,))
        m = closed_out(grid_surface(fn, segs, rings, wrap_u=True))
        m.uv = np.c_[m.p[:, 0] * 2.2 + m.p[:, 1] * 0.7, m.p[:, 2] * 2.2 + m.p[:, 1] * 0.7].astype(np.float32)
        return m


# The stepping stones, bank to mid-river. Toro starts on STONES[0] and runs out of stones on STONES[3].
STONES = [Stone(-0.98, 0.50, 0.21, 0.3, top=0.012, seed=1), Stone(-0.62, 0.27, 0.17, 1.1, top=0.0, seed=2),
          Stone(-0.27, 0.03, 0.18, 2.0, top=0.004, seed=3), Stone(0.08, -0.24, 0.19, 0.6, top=0.0, seed=4)]
ROCKS = [Stone(-1.55, 0.72, 0.30, 0.2, top=0.06, b=0.12, seed=7), Stone(0.85, 0.70, 0.26, 1.4, top=0.03, b=0.10, seed=8),
         Stone(-2.4, 0.55, 0.22, 2.2, top=0.01, b=0.08, seed=9), Stone(1.9, 0.62, 0.34, 0.9, top=0.05, b=0.12, seed=10),
         Stone(0.62, 0.25, 0.12, 0.4, top=-0.02, b=0.06, seed=11), Stone(-0.2, 0.78, 0.2, 2.9, top=0.03, b=0.09, seed=12),
         Stone(3.4, 0.5, 0.28, 0.1, top=0.03, b=0.1, seed=13), Stone(-3.6, 0.7, 0.33, 1.9, top=0.07, b=0.13, seed=14)]


def bank_y(x, z):
    """Height of the home bank's ground."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    shore = 0.78 + 0.10 * np.sin(x * 0.9 + 0.4) + 0.05 * np.sin(x * 2.3)
    d = z - shore
    return WL - 0.10 + 0.24 * ss(-0.3, 0.9, d) + 0.5 * ss(0.8, 6.0, d) + 0.012 * np.sin(x * 5.1 + z * 3.3) * ss(0, 0.5, d)


BARE = 0.36        # stepping stones stay bare of moss inside this superellipse level (where Toro's feet go)
_NT = spectral(256, 2.6, 71, fmin=2, fmax=40)


def _blob(x, z, scale):
    i = (np.asarray(x) * scale * 256).astype(int) % 256; j = (np.asarray(z) * scale * 256).astype(int) % 256
    return _NT[j, i]


def moss_on(stone, n, rng, s_lo, length=0.0075):
    """Cushion moss as short thick curves on a stone's shoulders: (P, widths, counts, colours)."""
    r = stone.r * 1.25
    x = stone.c[0] + rng.uniform(-r, r, n * 16); z = stone.c[1] + rng.uniform(-r, r, n * 16)
    lx, lz = stone.local(x, z); rr = stone._rr(np.arctan2(lz, lx))
    s = np.abs(lx / rr) ** 3.2 + np.abs(lz / (rr * stone.sq)) ** 3.2
    y = stone.top(x, z)
    dens = ss(s_lo, s_lo + 0.22, s) * (s < 0.995) * (y > WL + 0.004) * np.clip(0.75 + 0.9 * _blob(x, z, 2.3), 0, 1)
    keep = rng.random(len(x)) < dens
    x, z, y, s = x[keep][:n], z[keep][:n], y[keep][:n], s[keep][:n]
    e = 0.0015
    nx = -(stone.top(x + e, z) - stone.top(x - e, z)) / (2 * e); nz = -(stone.top(x, z + e) - stone.top(x, z - e)) / (2 * e)
    ok = np.isfinite(nx) & np.isfinite(nz)
    x, z, y, s, nx, nz = x[ok], z[ok], y[ok], s[ok], np.clip(nx[ok], -4, 4), np.clip(nz[ok], -4, 4)
    m = len(x)
    nrm = np.c_[nx, np.ones(m), nz]; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    d = nrm * 0.8 + np.array([0, 0.45, 0]) + rng.normal(0, 0.45, (m, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    cush = np.clip(0.8 + 0.7 * _blob(x, z, 5.1), 0.35, 1.6) * ss(s_lo, s_lo + 0.3, s)     # cushions swell away from the bare top
    L = length * cush * rng.uniform(0.6, 1.3, m)
    u = np.linspace(0, 1, 5)
    base = np.c_[x, y - 0.0006, z]
    P = base[:, None] + d[:, None] * (L[:, None, None] * u[None, :, None]) + np.array([0, -1.0, 0])[None, None] * (0.25 * L[:, None, None] * (u ** 2)[None, :, None])
    W = np.tile(np.array([0.0011, 0.0010, 0.0008, 0.0005, 0.00018]), (m, 1)) * rng.uniform(0.8, 1.2, (m, 1))
    dark, mid, tip = np.array([0.008, 0.024, 0.004]), np.array([0.09, 0.25, 0.013]), np.array([0.52, 0.67, 0.06])
    t = u[None, :, None]
    C = dark * (1 - t) ** 1.5 + mid * (1 - (1 - t) ** 1.5 - t ** 2.2) + tip * t ** 2.2
    C = C * (0.7 + 0.5 * rng.random((m, 1, 1))) * np.clip(0.8 + 0.4 * _blob(x, z, 9.0), 0.5, 1.3)[:, None, None]
    return P.reshape(-1, 3), W.reshape(-1), np.full(m, 5), C.reshape(-1, 3)


def blade(base, h, lean, width, rng, n=14, droop=0.0):
    """A reed blade: a folded ribbon rising from base, leaning along lean (x, z), tapering to a point."""
    t = np.linspace(0, 1, n)
    ax = np.array([lean[0], 0, lean[1]])
    sidev = np.cross([0, 1, 0], ax + np.array([1e-4, 0, 0])); sidev /= np.linalg.norm(sidev)
    c = base[None] + np.outer(t, [0, h, 0]) + np.outer(t ** 2, ax * h) + np.outer(-droop * h * ss(0.55, 1.0, t) ** 2, [0, 1, 0])
    w = width * (1 - t ** 1.6) + 0.0003
    fold = np.cross(sidev, [0, 1, 0]) * 0.25
    L = c - sidev * w[:, None] + fold * w[:, None]; Rr = c + sidev * w[:, None] + fold * w[:, None]
    P = np.empty((n * 3, 3)); P[0::3] = L; P[1::3] = c; P[2::3] = Rr
    i = np.arange(n * 3).reshape(n, 3)
    a, b_, c_, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    idx = np.stack([a, b_, c_, a, c_, d], -1).reshape(-1)
    uv = np.c_[np.tile([0, 0.5, 1], n), np.repeat(t, 3)]
    m = Mesh(P, None, uv, idx)
    m.sway = np.repeat(t ** 2 * abs(h), 3)          # how far each vertex swings in the wind (m at weight 1 = 12% of this)
    return m


def build(n_lanterns=44):
    k = Kit("set")
    rng = np.random.default_rng(77)
    water_program()
    with open(os.path.join(BUILD, "mist.slang"), "w") as f:
        f.write(MIST)
    k.progs["water"] = {"file": "water.slang"}; k.progs["mist"] = {"file": "mist.slang"}
    k.mats["water"] = {"program": "water", "inputs": {}}
    k.mats["mist"] = {"program": "mist", "inputs": {}}
    # water: one big sheet (the program gives it its waves)
    wq = grid_surface(lambda U, V: np.stack([-60 + 120 * U, np.full_like(U, WL), 8 - 70 * V], -1), 8, 8)
    wq.n[:] = (0, 1, 0)
    wq = face_out(wq, centre=(0, -1e6, 0), axis_y=False)
    k.mesh("water", wq, "water", tags=("water",))
    k.mesh("mist", box((80.0, 12.0, 60.0)).xf(T(0, WL + 6.0 - 0.02, -20.0)), "mist", tags=())
    # stones
    stone_tex("step", seed=31, col=(0.21, 0.21, 0.22), moss=0.75)
    stone_tex("soil", seed=33, col=(0.07, 0.06, 0.045), moss=0.9)
    wood_tex("cedar", seed=5); wood_tex("cedar2", seed=9, base=(0.30, 0.19, 0.10), dark=(0.12, 0.07, 0.03))
    for p in ("step", "soil", "cedar", "cedar2"):
        k.image(p + "_a", p + "_a.png", data=False); k.image(p + "_n", p + "_n.png"); k.image(p + "_r", p + "_r.png")
        k.mats[p] = {"inputs": {"base_color": {"image": p + "_a"}, "geometry_normal": {"image": p + "_n"},
                                "specular_roughness": {"image": p + "_r"}}}
    k.mats["step"]["inputs"].update(coat_weight=0.35, coat_roughness=0.25)      # damp river stone
    k.mesh("stones", merge([s.mesh() for s in STONES]), "step")
    k.mesh("rocks", merge([s.mesh(128, 64) for s in ROCKS]), "step")
    k.mats["moss"] = {"inputs": {"base_color": {"attribute": "COLOR_0"}, "specular_roughness": 0.5, "specular_weight": 0.35}}
    parts = [moss_on(s, 90000, rng, BARE) for s in STONES] + [moss_on(s, 26000, rng, 0.02, 0.009) for s in ROCKS]
    k.curves("moss", np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]),
             "moss", col=np.vstack([p[3] for p in parts]))
    # the home bank
    def bank(U, V):
        x = -14 + 28 * U; z = 0.35 + 9.0 * V ** 1.5
        return np.stack([x, bank_y(x, z), z], -1)
    bm = grid_surface(bank, 360, 160)
    bm = face_out(bm, centre=(0, -1e6, 0), axis_y=False)
    bm.uv = np.c_[bm.p[:, 0] * 1.3, bm.p[:, 2] * 1.3].astype(np.float32)
    k.mesh("bank", bm, "soil")
    # pebbles along the waterline
    peb = []
    for _ in range(420):
        x = rng.uniform(-6, 6); z = 0.72 + 0.10 * math.sin(x * 0.9 + 0.4) + 0.05 * math.sin(x * 2.3) + rng.normal(0.05, 0.12)
        r = rng.uniform(0.012, 0.04)
        peb.append(sphere(1.0, 16, 10, scale=(r, r * rng.uniform(0.4, 0.7), r * rng.uniform(0.7, 1.2))).xf(
            T(x, max(float(bank_y(x, z)), WL) + r * 0.2, z) @ MRy(rng.uniform(0, 6))))
    pm = merge(peb); pm.uv = np.c_[pm.p[:, 0] * 6, pm.p[:, 2] * 6].astype(np.float32)
    k.mesh("pebbles", pm, "step")
    # reeds: clumps along the shore and a few standing in the shallows
    k.mats["reed"] = {"inputs": {"base_color": [0.06, 0.13, 0.035], "geometry_thin_walled": True, "subsurface_weight": 0.55,
                                 "subsurface_color": [0.22, 0.48, 0.09], "specular_roughness": 0.38, "coat_weight": 0.2}}
    k.mats["reed2"] = {"inputs": {"base_color": [0.10, 0.12, 0.03], "geometry_thin_walled": True, "subsurface_weight": 0.55,
                                  "subsurface_color": [0.42, 0.44, 0.10], "specular_roughness": 0.42}}
    clumps = [(x, 0.8 + 0.10 * math.sin(x * 0.9 + 0.4) + rng.uniform(-0.05, 0.5)) for x in np.arange(-8, 8, 0.33) + rng.normal(0, 0.1, 49)]
    clumps += [(-1.45, 0.42), (-1.75, 0.3), (0.45, 0.62), (-2.9, 0.35), (0.2, 0.9), (-1.05, 0.95), (3.3, 0.45)]
    clumps = [c for c in clumps if not (0.9 < c[0] < 3.0 and c[1] < 1.25)]      # the wide shots' camera looks upstream from here
    clumps = [c for c in clumps if not (-0.3 < c[0] < 0.85 and 0.55 < c[1] < 1.7)]    # shot 3's camera looks out between the reeds here
    b1, b2, stalks, heads = [], [], [], []
    WIND = np.array([1.0, 0.0, 0.3]) / np.linalg.norm([1.0, 0.0, 0.3])
    def with_phase(m, sway, ph):
        m.sw = np.c_[sway, np.full(len(sway), ph)]; return m
    def sway_morphs(ms):
        sw = np.vstack([m.sw for m in ms]); d = 0.12 * sw[:, :1] * WIND[None]
        return {"a": d * np.cos(sw[:, 1:]), "b": d * np.sin(sw[:, 1:]), "lean": d}
    for (cx, cz) in clumps:
        cph = cx * 1.7 + cz * 0.9 + rng.uniform(0, 1.0)
        nb = rng.integers(14, 30); tall = rng.uniform(0.45, 1.05)
        for _ in range(nb):
            x0, z0 = cx + rng.normal(0, 0.045), cz + rng.normal(0, 0.045)
            base = np.array([x0, max(float(bank_y(x0, z0)), WL) - 0.02, z0])
            m = blade(base, tall * rng.uniform(0.45, 1.0), rng.normal(0, 0.16, 2), rng.uniform(0.004, 0.008), rng, droop=rng.uniform(0, 0.35))
            with_phase(m, m.sway, cph + rng.uniform(-0.3, 0.3))
            (b1 if rng.random() < 0.7 else b2).append(m)
        if rng.random() < 0.55:     # a cattail or two
            for _ in range(rng.integers(1, 3)):
                x0, z0 = cx + rng.normal(0, 0.03), cz + rng.normal(0, 0.03); hh = tall * rng.uniform(0.95, 1.25); ln = rng.normal(0, 0.05, 2)
                base = np.array([x0, max(float(bank_y(x0, z0)), WL) - 0.02, z0])
                tt = np.linspace(0, 1, 12); path = base[None] + np.outer(tt, [0, hh, 0]) + np.outer(tt ** 2, [ln[0] * hh, 0, ln[1] * hh])
                sph = cph + rng.uniform(-0.3, 0.3)
                for lst, mm in ((stalks, tube(path, 0.0022, 6)),
                                (heads, tube(np.vstack([path[8], (path[8] + path[9]) / 2, path[9], (path[9] + path[10]) / 2, path[10]]), 0.008, 12,
                                             radii=[0.004, 0.0085, 0.009, 0.0085, 0.004]))):
                    tt_ = np.clip((mm.p[:, 1] - base[1]) / hh, 0, 1)
                    lst.append(with_phase(mm, tt_ ** 2 * hh, sph))
    r1 = recompute_normals(merge(b1)); r2 = recompute_normals(merge(b2))
    W0 = {"a": 0.0, "b": 0.0, "lean": 0.0}
    for nm, mm, src_, mat in (("reeds1", r1, b1, "reed"), ("reeds2", r2, b2, "reed2")):
        k.geom(nm, mm, morphs=sway_morphs(src_)); k.nodes.append(k.node(nm, nm, mat, morph_weights=dict(W0)))
    k.mats["cattail"] = {"inputs": {"base_color": [0.10, 0.05, 0.025], "specular_roughness": 0.8, "fuzz_weight": 0.8, "fuzz_color": [0.35, 0.2, 0.1]}}
    for nm, src_, mat in (("stalks", stalks, "reed2"), ("cattails", heads, "cattail")):
        k.geom(nm, merge(src_), morphs=sway_morphs(src_)); k.nodes.append(k.node(nm, nm, mat, morph_weights=dict(W0)))
    # lily pads and fallen maple leaves on the quiet water by the bank and round the stones
    k.mats["pad"] = {"inputs": {"base_color": [0.035, 0.11, 0.03], "geometry_thin_walled": True, "subsurface_weight": 0.4,
                                "subsurface_color": [0.12, 0.3, 0.05], "specular_roughness": 0.25, "coat_weight": 0.5, "coat_roughness": 0.1}}
    k.mats["mleaf"] = {"inputs": {"base_color": [0.50, 0.07, 0.02], "geometry_thin_walled": True, "subsurface_weight": 0.5,
                                  "subsurface_color": [0.9, 0.22, 0.03], "specular_roughness": 0.4}}
    pads, mlv = [], []
    def flat_shape(rfn, n=72, cup=0.0):
        th = np.linspace(0, 2 * math.pi, n, endpoint=False); rr = rfn(th)
        P = [[0, 0, 0]]
        for kk in (0.5, 1.0):
            P += [[kk * r_ * math.cos(a), cup * kk * kk * r_, kk * r_ * math.sin(a)] for a, r_ in zip(th, rr)]
        P = np.array(P); f = [[0, 1 + (i + 1) % n, 1 + i] for i in range(n)]
        f += [[1 + i, 1 + (i + 1) % n, 1 + n + (i + 1) % n] for i in range(n)] + [[1 + i, 1 + n + (i + 1) % n, 1 + n + i] for i in range(n)]
        m = recompute_normals(Mesh(P, None, np.zeros((len(P), 2)), np.array(f).reshape(-1)))
        return face_out(m, centre=(0, -1e6, 0), axis_y=False)
    spots = [(rng.uniform(-5, 4.5), rng.uniform(0.30, 0.68)) for _ in range(70)] + [(-1.3, 0.2), (-1.45, 0.05), (-0.95, 0.12), (0.5, 0.2), (0.75, 0.05), (-2.0, 0.1)]
    for (x, z) in spots:
        if z > 0.74 + 0.10 * math.sin(x * 0.9 + 0.4) or any(np.hypot(x - s_.c[0], z - s_.c[1]) < s_.r * 1.25 + 0.07 for s_ in STONES + ROCKS):
            continue
        if 0.9 < x < 3.0:        # keep the wide camera's foreground clear
            continue
        r0 = rng.uniform(0.035, 0.075); notch = rng.uniform(0, 6.28)
        pads.append(flat_shape(lambda th: r0 * (1 - 0.92 * np.exp(-((np.angle(np.exp(1j * (th - notch)))) / 0.16) ** 2)) * (1 + 0.03 * np.sin(5 * th)), cup=0.05)
                    .xf(T(x, WL + 0.0012, z) @ MRy(rng.uniform(0, 6))))
    for _ in range(26):
        x, z = rng.uniform(-4, 4), rng.uniform(-0.6, 0.65)
        if any(np.hypot(x - s_.c[0], z - s_.c[1]) < s_.r * 1.3 + 0.04 for s_ in STONES + ROCKS) or (0.9 < x < 3.0) or (abs(x) < 0.9 and z < -0.2):
            continue
        r0 = rng.uniform(0.016, 0.026); ro = rng.uniform(0, 6.28)
        mlv.append(flat_shape(lambda th: r0 * (0.5 + 0.5 * np.abs(np.cos(2.5 * (th - ro))) ** 0.6) * (0.85 + 0.15 * np.abs(np.sin(th * 15)) ** 3), cup=0.12)
                   .xf(T(x, WL + 0.001, z)))
    k.mesh("pads", merge(pads), "pad"); k.mesh("mleaves", merge(mlv), "mleaf")
    # bamboo grove behind the bank: culms and leaf sprays, only ever seen soft or in silhouette
    k.mats["culm"] = {"inputs": {"base_color": [0.10, 0.17, 0.05], "specular_roughness": 0.3, "coat_weight": 0.5}}
    k.mats["bleaf"] = {"inputs": {"base_color": [0.05, 0.11, 0.03], "geometry_thin_walled": True, "subsurface_weight": 0.5,
                                  "subsurface_color": [0.18, 0.40, 0.08], "specular_roughness": 0.4}}
    culms, leaves = [], []
    for _ in range(46):
        x0 = rng.uniform(-11, 11); z0 = rng.uniform(2.4, 7.5); hh = rng.uniform(4.5, 8.0); ln = rng.normal(0, 0.05, 2)
        tt = np.linspace(0, 1, 16); y0 = float(bank_y(x0, z0)) - 0.05
        path = np.c_[x0 + ln[0] * hh * tt ** 2, y0 + hh * tt, z0 + ln[1] * hh * tt ** 2]
        culms.append(tube(path, 0.03, 10, radii=0.034 * (1 - 0.75 * tt)))
        for _ in range(70):
            u = rng.uniform(0.35, 1.0); p = path[int(u * 15)] + rng.normal(0, 0.28, 3) * [1, 0.5, 1]
            d = rng.normal(0, 1, 2)
            leaves.append(blade(p, -rng.uniform(0.10, 0.2), d * 0.9, rng.uniform(0.008, 0.014), rng, n=5))
    k.mesh("culms", merge(culms), "culm"); k.mesh("bleaves", recompute_normals(merge(leaves)), "bleaf")
    # ---- far bank: a dark strip, hills, and the festival: strings of lanterns between poles, lit stalls
    k.mats["dark"] = {"inputs": {"base_color": [0.012, 0.016, 0.014], "specular_roughness": 0.9}}
    fb = grid_surface(lambda U, V: np.stack([-70 + 140 * U, WL - 0.3 + 1.1 * ss(0, 0.25, V) + 0.25 * np.sin(U * 40) * V, FAR_Z + 2.0 - 14 * V], -1), 60, 8)
    k.mesh("farbank", face_out(fb, centre=(0, -1e6, 0), axis_y=False), "dark")
    hx = np.linspace(-110, 110, 240)
    hh = 5 + 3.5 * np.sin(hx * 0.05 + 1) + 2.0 * np.sin(hx * 0.13) + 1.2 * np.sin(hx * 0.31 + 2) + 0.5 * np.sin(hx * 0.9)
    hill = grid_surface(lambda U, V: np.stack([np.interp(U, np.linspace(0, 1, 240), hx), V * np.interp(U, np.linspace(0, 1, 240), hh) + WL, np.full_like(U, FAR_Z - 22)], -1), 239, 1)
    hill.n[:] = (0, 0, 1)
    k.mesh("hills", hill, "dark")
    k.mats["post"] = {"inputs": {"base_color": [0.03, 0.02, 0.015], "specular_roughness": 0.7}}
    k.mats["fest"] = {"inputs": {"base_color": [0.0, 0.0, 0.0], "specular_weight": 0.0, "emission_luminance": 5.0, "emission_color": [1.0, 0.50, 0.16]}}
    k.mats["fest2"] = {"inputs": {"base_color": [0.0, 0.0, 0.0], "specular_weight": 0.0, "emission_luminance": 4.0, "emission_color": [1.0, 0.20, 0.06]}}
    k.mats["stall"] = {"inputs": {"base_color": [0.0, 0.0, 0.0], "specular_weight": 0.0, "emission_luminance": 0.9, "emission_color": [1.0, 0.55, 0.22]}}
    posts, l1, l2, stalls, roofs = [], [], [], [], []
    px = np.arange(-87, 30.1, 3.0)
    for row, (z, hgt) in enumerate(((FAR_Z + 1.2, 2.5), (FAR_Z - 0.8, 3.2))):
        for i, x in enumerate(px + row * 1.4):
            posts.append(tube(np.array([[x, WL + 0.5, z], [x, WL + 0.5 + hgt / 2, z], [x, WL + 0.5 + hgt, z]]), 0.04, 6))
            if i + 1 < len(px):
                for u in np.linspace(0.08, 0.92, 7):
                    sag = 0.45 * 4 * u * (1 - u)
                    p = (x + 3.0 * u, WL + 0.5 + hgt - sag - 0.16, z)
                    m = sphere(1.0, 20, 12, scale=(0.105, 0.13, 0.105)).xf(T(*p))
                    (l2 if (i * 7 + int(u * 10) + row) % 5 == 0 else l1).append(m)
    for x in np.arange(-84, 28, 3.7):
        if rng.random() < 0.25:
            continue
        x += rng.uniform(-0.9, 0.9); z = FAR_Z - 2.2; w = rng.uniform(1.3, 2.3)
        stalls.append(box((w, rng.uniform(0.45, 0.7), 0.05)).xf(T(x, WL + 1.45, z)))
        roofs.append(box((w + 0.7, 0.12, 1.6)).xf(T(x, WL + 2.15, z + 0.5) @ MRx(0.25)))
        roofs.append(box((w + 0.2, 0.9, 0.1)).xf(T(x, WL + 0.75, z + 0.3)))
        for j in range(int(w / 0.33)):          # a split curtain hanging in front of the light
            roofs.append(box((0.26, rng.uniform(0.18, 0.3), 0.02)).xf(T(x - w / 2 + 0.17 + j * 0.33, WL + 1.68, z + 0.06)))
    for _ in range(150):         # festival-goers: dark figures against the stalls' light
        x = rng.uniform(-84, 28); z = FAR_Z + rng.uniform(-1.8, 0.6); hh = rng.uniform(1.45, 1.8)
        roofs.append(sphere(1.0, 10, 8, scale=(0.2, hh / 2 - 0.1, 0.14)).xf(T(x, WL + 0.5 + hh / 2 - 0.1, z)))
        roofs.append(sphere(0.11, 10, 8).xf(T(x, WL + 0.5 + hh - 0.02, z)))
    k.mesh("posts", merge(posts + roofs), "post")
    k.mesh("fest1", merge(l1), "fest", visible_shadow=False); k.mesh("fest2", merge(l2), "fest2", visible_shadow=False)
    k.mesh("stalls", merge(stalls), "stall", visible_shadow=False)
    # ---- moon and stars (far emitters, seen by the camera and by the water)
    k.mats["moon"] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0.0, "emission_luminance": 9.0, "emission_color": [0.80, 0.88, 1.0]}}
    k.mats["star"] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0.0, "emission_luminance": 14.0, "emission_color": [0.8, 0.88, 1.0]}}
    stars = []
    for _ in range(420):
        az = rng.uniform(0, 2 * math.pi); el = math.asin(rng.uniform(0.06, 1.0)); d = 420.0
        r = d * rng.uniform(0.00035, 0.0009) * (1.8 if rng.random() < 0.06 else 1.0)
        stars.append(sphere(r, 6, 4).xf(T(d * math.cos(el) * math.sin(az), d * math.sin(el), -d * math.cos(el) * math.cos(az))))
    k.mesh("stars", merge(stars), "star", tags=(), visible_shadow=False)
    # ---- floating lanterns
    lantern_parts(k, rng)
    return k


MOTIFS = ("plain", "sun", "waves", "maple", "stripes")
SHADE_W, SHADE_H = 0.14, 0.155


def lantern_parts(k, rng):
    """Geometry for a floating lantern, each part in the raft's frame (origin: centre of the deck's top face)."""
    for i, mo in enumerate(MOTIFS):
        tint = (0.96, 0.78, 0.50) if mo != "stripes" else (0.97, 0.70, 0.52)
        shade_tex("shade_" + mo, mo, 200 + i * 3, tint)
        k.image("shade_" + mo, "shade_" + mo + ".png", data=False)
        k.mats["shade_" + mo] = {"inputs": {"base_color": {"image": "shade_" + mo}, "subsurface_color": {"image": "shade_" + mo},
                                           "subsurface_weight": 1.0, "geometry_thin_walled": True,
                                           "subsurface_scatter_anisotropy": 0.35, "specular_roughness": 0.55, "specular_weight": 0.5}}
    hw = RAFT_W / 2
    planks = []
    for i in range(5):
        w = RAFT_W / 5
        b = box((w - 0.0025, 0.012, RAFT_W - rng.uniform(0, 0.006)))
        b.uv = np.c_[b.p[:, 0] * 3 + i * 0.37 + b.p[:, 1] * 2, b.p[:, 2] * 3 + b.p[:, 1]].astype(np.float32)
        planks.append(b.xf(T(-hw + w * (i + 0.5), -0.006, 0)))
    for z in (-0.06, 0.06):
        b = box((RAFT_W - 0.01, 0.008, 0.02)); b.uv = np.c_[b.p[:, 2] * 3, b.p[:, 0] * 3 + b.p[:, 1] * 2].astype(np.float32)
        planks.append(b.xf(T(0, -0.016, z)))
    k.geom("raft", merge(planks))
    pegs = []
    for sx in (-1, 1):
        for sz in (-1, 1):
            pegs.append(tube(np.array([[sx * 0.083, -0.002, sz * 0.083], [sx * 0.083, 0.008, sz * 0.083], [sx * 0.083, 0.018, sz * 0.083]]), 0.0045, 10))
    k.geom("pegs", merge(pegs))
    ropes = []
    for sx in (-1, 1):
        for sz in (-1, 1):
            for yy in (0.0015, 0.0042):
                ropes.append(torus(0.0056, 0.0014, 20, 8).xf(T(sx * 0.083, yy, sz * 0.083)))
        for z in (-0.06, 0.06):      # a turn of cord round each batten end
            ropes.append(torus(0.0125, 0.0013, 20, 8).xf(T(sx * 0.07, -0.012, z) @ MRz(math.pi / 2) @ S(1, 1, 0.9)))
    k.geom("ropes", merge(ropes))
    k.mats["rope"] = {"inputs": {"base_color": [0.42, 0.33, 0.20], "specular_roughness": 0.8, "fuzz_weight": 0.5, "fuzz_color": [0.6, 0.5, 0.35]}}
    # the shade: paper on four sides (open top and bottom), a stick frame
    s = SHADE_W / 2; y0, y1 = 0.012, 0.012 + SHADE_H
    def sh(U, V):
        q = U * 4; f = np.minimum(np.floor(q), 3); a = q - f
        cx = np.array([s, s, -s, -s, s]); cz = np.array([s, -s, -s, s, s])       # corners, counter-clockwise from +x+z
        fi = f.astype(int)
        x = cx[fi] * (1 - a) + cx[fi + 1] * a; z = cz[fi] * (1 - a) + cz[fi + 1] * a
        bulge = 0.004 * np.sin(math.pi * a) * np.sin(math.pi * V)                # the paper bellies out a touch
        nx = np.array([1, 0, -1, 0])[fi]; nz = np.array([0, -1, 0, 1])[fi]
        return np.stack([x + nx * bulge, y0 + (y1 - y0) * V, z + nz * bulge], -1)
    shade = grid_surface(sh, 96, 24)
    shade.uv[:, 1] = 1 - shade.uv[:, 1]
    k.geom("shade", face_out(shade, centre=(0, 0, 0)))
    fr = []
    st = 0.0032
    for sx in (-1, 1):
        for sz in (-1, 1):
            fr.append(box((st * 2, y1 - y0 + 0.012, st * 2)).xf(T(sx * (s + st * 0.4), (y0 + y1) / 2, sz * (s + st * 0.4))))
    for yy in (y0 - 0.002, y1 + 0.002):
        for sgn in (-1, 1):
            fr.append(box((SHADE_W + st * 3, st * 2, st * 2)).xf(T(0, yy, sgn * (s + st * 0.4))))
            fr.append(box((st * 2, st * 2, SHADE_W + st * 3)).xf(T(sgn * (s + st * 0.4), yy, 0)))
    fm = merge(fr); fm.uv = np.c_[(fm.p[:, 0] + fm.p[:, 2]) * 4, fm.p[:, 1] * 4].astype(np.float32)
    k.geom("frame", fm)
    k.geom("lcandle", closed_out(revolve([(0, 0), (0.013, 0), (0.013, 0.040), (0.011, 0.042), (0, 0.041)], 32)))
    k.geom("lflame", closed_out(revolve([(0, 0), (0.0045, 0.004), (0.0055, 0.009), (0.004, 0.016), (0.0016, 0.023), (0, 0.027)], 24, sub=4)))
    k.mats["lwax"] = {"inputs": {"base_color": [0.9, 0.85, 0.75], "subsurface_weight": 0.8, "subsurface_color": [1.0, 0.85, 0.6],
                                 "subsurface_radius": 0.004, "specular_roughness": 0.4}}
    k.mats["lflame"] = {"inputs": {"base_color": [0, 0, 0], "specular_weight": 0.0, "emission_luminance": 30.0, "emission_color": [1.0, 0.62, 0.22]}}


def lantern_node(k, name, motif, lit=True, watts=2.4):
    """A raft node (animate its translation and rotation) with a shade and candle, or bare when motif is None."""
    kids = [k.node(name + "_raft", "raft", "cedar"), k.node(name + "_pegs", "pegs", "cedar2"), k.node(name + "_ropes", "ropes", "rope")]
    if motif:
        kids.append(k.node(name + "_shade", "shade", "shade_" + motif, tags=("lantern",)))
        kids.append(k.node(name + "_frame", "frame", "cedar2", tags=("lantern",)))
        kids.append(k.node(name + "_candle", "lcandle", "lwax", tags=("lantern",)))
        if lit:
            kids.append(k.node(name + "_flame", "lflame", "lflame", tags=("lantern",), visible_shadow=False, translation=[0, 0.042, 0]))
            kids.append(light(name=name + "_light", shape="point", radius=0.005, energy=watts, color=[1.0, 0.60, 0.26], translation=[0, 0.062, 0]))
    return {"type": "node", "name": name, "children": kids}


def raft_pose(x, z, t, load=0.0, seed=0):
    """Where a raft floats: deck-top centre position and (pitch about x, roll about z) from the long waves."""
    h = float(water_h(x, z, t)); gx, gz = water_slope(x, z, t)
    # the drawn water is a flat sheet with wave normals, so a raft may only rise and fall a millimetre or two
    y = WL + RAFT_TOP - load + 0.15 * h
    return np.array([x, y, z]), (0.8 * float(gz), -0.8 * float(gx))
