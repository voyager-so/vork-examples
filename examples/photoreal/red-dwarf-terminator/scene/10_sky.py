"""Step 10: the sky of the terminator, computed from the star and the air.

A spectral (36 band) single-scattering march through a spherical Rayleigh + haze + ozone
atmosphere, with the planet's own shadow and a Hillaire-style multiple-scattering term.
The star is a 2700 K M7 dwarf whose centre sits 1.0 degree above the true horizon, for ever.

Writes
  generated/film/sky/sky.exr        2048x1024 lat-long sky radiance, linear Rec.709, no star disc, no stars
  generated/film/sky/sky.json       star irradiance at the ground, disc radiance, extinction fit, system numbers
  generated/film/sky/sky_preview.png  tone-mapped preview for a quick look

Units: the star's luminance-weighted irradiance above the atmosphere is 1. Everything else follows.
Run:  python3 scene/10_sky.py
"""
import json
import sys

import numpy as np

from common import FILM, PLANET_RADIUS

OUT = __import__('pathlib').Path(__import__('os').environ.get('TERMINATOR_SKY_OUT', FILM / 'sky'))
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- the system
STAR_T = 2700.0                 # K, M7V
STAR_R = 0.12 * 6.957e8         # m
ORBIT_A = 0.018 * 1.495979e11   # m
STAR_ANGLE = 2 * STAR_R / ORBIT_A          # full angular diameter, radians (3.56 degrees)
SUN_ELEV = np.radians(float(__import__('os').environ.get('TERMINATOR_SUN_ELEV', 1.0)))                 # true elevation of the disc centre at the film site
INSOLATION = (0.12 ** 2) * (STAR_T / 5772.0) ** 4 / 0.018 ** 2   # in Earth insolations

# ---------------------------------------------------------------- the air
R0 = PLANET_RADIUS
TOP = 100e3
PRESSURE = float(__import__('os').environ.get('TERMINATOR_PRESSURE', 1.2))   # bar at the film site
H_R = 9000.0                    # Rayleigh scale height (0.9 g, cool column)
H_M = 1500.0                    # background haze scale height
BETA_M0 = 3.0e-6                # background haze scattering at the ground, 550 nm, 1/m
MIE_G = 0.78
MIE_SSA = 0.94
OZONE_TAU = 0.012               # zenith Chappuis optical depth at 600 nm (thin: a red dwarf makes little ozone)
GROUND_ALBEDO = 0.12

LAM = np.arange(380.0, 731.0, 10.0)        # nm
NL = len(LAM)


def cmf(lam):
    def g(l, mu, s1, s2):
        s = np.where(l < mu, s1, s2)
        return np.exp(-0.5 * ((l - mu) / s) ** 2)
    x = 1.056 * g(lam, 599.8, 37.9, 31.0) + 0.362 * g(lam, 442.0, 16.0, 26.7) - 0.065 * g(lam, 501.1, 20.4, 26.2)
    y = 0.821 * g(lam, 568.8, 46.9, 40.5) + 0.286 * g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * g(lam, 437.0, 11.8, 36.0) + 0.681 * g(lam, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], 0)


XYZ2RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
CMF = cmf(LAM)


def planck(lam_nm, T):
    l = lam_nm * 1e-9
    return 1.0 / (l ** 5 * (np.exp(1.438777e-2 / (l * T)) - 1.0))


E0 = planck(LAM, STAR_T)
E0 = E0 / np.sum(E0 * CMF[1])              # luminance-weighted irradiance above the air = 1


# The camera's white balance. A camera set to daylight would record this world as a wash of
# orange with an empty blue channel; one balanced to the star itself would make it look like
# Earth. We balance to 2800 K, as a photographer would to keep the light red and the shade cool.
WB_KELVIN = float(__import__('os').environ.get('TERMINATOR_WB', 2800.0))
_BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


def _wb_matrix():
    src = CMF @ planck(LAM, WB_KELVIN); src = src / src[1]
    dst = np.array([0.95047, 1.0, 1.08883])                       # D65
    gain = (_BRADFORD @ dst) / (_BRADFORD @ src)
    return np.linalg.inv(_BRADFORD) @ np.diag(gain) @ _BRADFORD


WB = _wb_matrix()


def to_rgb(spec):
    """(..., NL) spectral -> (..., 3) linear Rec.709 through the camera white balance."""
    xyz = spec @ CMF.T
    return np.maximum(xyz @ WB.T @ XYZ2RGB.T, 0.0)


BETA_R = 13.558e-6 * (550.0 / LAM) ** 4.09 * PRESSURE            # 1/m at ground
BETA_MS = BETA_M0 * (550.0 / LAM) ** 0.8                         # haze scattering
BETA_ME = BETA_MS / MIE_SSA                                      # haze extinction
_oz = np.exp(-((LAM - 600.0) / 80.0) ** 2) + 0.35 * np.exp(-((LAM - 530.0) / 45.0) ** 2)
OZ_H0, OZ_W = 25e3, 15e3
BETA_O = OZONE_TAU * _oz / OZ_W                                   # tent profile peak value


def density(h):
    h = np.maximum(h, 0.0)
    return np.exp(-h / H_R), np.exp(-h / H_M), np.maximum(0.0, 1.0 - np.abs(h - OZ_H0) / OZ_W)


def extinction(h):
    dr, dm, do = density(h)
    return dr[..., None] * BETA_R + dm[..., None] * BETA_ME + do[..., None] * BETA_O


def scattering(h):
    dr, dm, _ = density(h)
    return dr[..., None] * BETA_R, dm[..., None] * BETA_MS


# ---------------------------------------------------------------- transmittance table
RT = R0 + TOP
NH, NMU = 96, 384


def ray_top_distance(r, mu):
    disc = r * r * (mu * mu - 1.0) + RT * RT
    return -r * mu + np.sqrt(np.maximum(disc, 0.0))


def hits_ground(r, mu):
    return (mu < 0) & (r * r * (mu * mu - 1.0) + R0 * R0 > 0)


def build_transmittance():
    xr = (np.arange(NH) + 0.0) / (NH - 1)
    xm = (np.arange(NMU) + 0.0) / (NMU - 1)
    Hh = np.sqrt(RT * RT - R0 * R0)
    rho = xr * Hh
    r = np.sqrt(rho * rho + R0 * R0)
    dmin = RT - r; dmax = rho + Hh
    d = dmin[:, None] + xm[None, :] * (dmax - dmin)[:, None]
    mu = np.where(d > 0, (Hh * Hh - rho[:, None] ** 2 - d * d) / (2 * r[:, None] * np.maximum(d, 1e-9)), 1.0)
    mu = np.clip(mu, -1.0, 1.0)
    S = 400
    t = (np.arange(S) + 0.5) / S
    tau = np.zeros((NH, NMU, NL))
    for i in range(S):
        dist = d * t[i]
        rr = np.sqrt(r[:, None] ** 2 + dist * dist + 2 * r[:, None] * dist * mu)
        tau += extinction(rr - R0) * (d / S)[..., None]
    return np.exp(-tau)


def lookup_T(Tlut, r, mu):
    """Transmittance from radius r toward cos-zenith mu to space; 0 where the ray hits the planet."""
    Hh = np.sqrt(RT * RT - R0 * R0)
    r = np.clip(r, R0, RT)
    rho = np.sqrt(np.maximum(r * r - R0 * R0, 0.0))
    d = ray_top_distance(r, mu)
    dmin = RT - r; dmax = rho + Hh
    xm = np.clip((d - dmin) / np.maximum(dmax - dmin, 1e-9), 0, 1) * (NMU - 1)
    xr = np.clip(rho / Hh, 0, 1) * (NH - 1)
    i0 = np.minimum(xr.astype(int), NH - 2); j0 = np.minimum(xm.astype(int), NMU - 2)
    fi = (xr - i0)[..., None]; fj = (xm - j0)[..., None]
    T = (Tlut[i0, j0] * (1 - fi) * (1 - fj) + Tlut[i0 + 1, j0] * fi * (1 - fj)
         + Tlut[i0, j0 + 1] * (1 - fi) * fj + Tlut[i0 + 1, j0 + 1] * fi * fj)
    return np.where(hits_ground(r, mu)[..., None], 0.0, T)


def phase_r(c):
    return 3.0 / (16 * np.pi) * (1 + c * c)


def phase_m(c, g=MIE_G):
    # Cornette-Shanks
    return 3.0 / (8 * np.pi) * (1 - g * g) * (1 + c * c) / ((2 + g * g) * (1 + g * g - 2 * g * c) ** 1.5)


# ---------------------------------------------------------------- multiple scattering table
NMH, NMS = 32, 48


def build_multiscatter(Tlut):
    hs = TOP * (np.arange(NMH) / (NMH - 1)) ** 2
    mus = np.linspace(-0.35, 1.0, NMS)
    # sphere directions (Fibonacci)
    ND = 96
    k = np.arange(ND) + 0.5
    cz = 1 - 2 * k / ND; sz = np.sqrt(1 - cz * cz); ph = k * np.pi * (3 - np.sqrt(5))
    dirs = np.stack([sz * np.cos(ph), cz, sz * np.sin(ph)], -1)          # y is local up
    psi = np.zeros((NMH, NMS, NL))
    S = 24
    for ih, h in enumerate(hs):
        r = R0 + h + 1.0
        sun = np.stack([np.sqrt(1 - mus ** 2), mus, np.zeros_like(mus)], -1)   # (NMS,3)
        mu_v = dirs[:, 1]
        ground = hits_ground(r, mu_v)
        d_top = ray_top_distance(r, mu_v)
        d_gr = -r * mu_v - np.sqrt(np.maximum(r * r * (mu_v * mu_v - 1) + R0 * R0, 0.0))
        dmax = np.where(ground, d_gr, d_top)                              # (ND,)
        L2 = np.zeros((NMS, ND, NL)); F = np.zeros((ND, NL)); tau = np.zeros((ND, NL))
        for s in range(S):
            t = dmax * (s + 0.5) / S
            p = np.array([0.0, r, 0.0])[None, :] + dirs * t[:, None]       # (ND,3)
            rr = np.linalg.norm(p, axis=-1); up = p / rr[:, None]
            hh = rr - R0
            ext = extinction(hh)
            sr, sm = scattering(hh)
            ss = sr + sm
            Tv = np.exp(-(tau + ext * (dmax / S)[:, None] * 0.5))
            tau += ext * (dmax / S)[:, None]
            mus_p = up @ sun.T                                            # (ND,NMS)
            Ts = lookup_T(Tlut, np.broadcast_to(rr[:, None], mus_p.shape), mus_p)   # (ND,NMS,NL)
            L2 += np.transpose(Ts, (1, 0, 2)) * (ss * Tv * (dmax / S)[:, None])[None] / (4 * np.pi)
            F += ss * Tv * (dmax / S)[:, None]
        # ground bounce for rays that reach the surface
        Tg = np.exp(-tau)
        pg = np.array([0.0, r, 0.0])[None, :] + dirs * dmax[:, None]
        upg = pg / np.linalg.norm(pg, axis=-1)[:, None]
        mug = np.maximum(upg @ sun.T, 0.0)                                # (ND,NMS)
        Tsg = lookup_T(Tlut, np.full(mug.shape, R0 + 1.0), mug)
        L2 += np.transpose(Tsg * mug[..., None], (1, 0, 2)) * (Tg * ground[:, None])[None] * GROUND_ALBEDO / np.pi
        psi[ih] = L2.mean(1) / (1.0 - np.minimum(F.mean(0), 0.95))[None, :]
    return hs, mus, psi


def lookup_psi(ms, h, mu):
    hs, mus, psi = ms
    x = np.sqrt(np.clip(h / TOP, 0, 1)) * (NMH - 1)
    y = np.clip((mu - mus[0]) / (mus[-1] - mus[0]), 0, 1) * (NMS - 1)
    i0 = np.minimum(x.astype(int), NMH - 2); j0 = np.minimum(y.astype(int), NMS - 2)
    fi = (x - i0)[..., None]; fj = (y - j0)[..., None]
    return (psi[i0, j0] * (1 - fi) * (1 - fj) + psi[i0 + 1, j0] * fi * (1 - fj)
            + psi[i0, j0 + 1] * (1 - fi) * fj + psi[i0 + 1, j0 + 1] * fi * fj)


# ---------------------------------------------------------------- sky radiance
def sky_radiance(Tlut, ms, az, el, h_obs=2.0, steps=72):
    """Spectral radiance for arrays of azimuth (from the star) and elevation, radians."""
    sun = np.array([np.cos(SUN_ELEV), np.sin(SUN_ELEV), 0.0])
    v = np.stack([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)], -1)
    r0 = R0 + h_obs
    mu = v[:, 1]
    ground = hits_ground(r0, mu)
    d_top = ray_top_distance(r0, mu)
    d_gr = -r0 * mu - np.sqrt(np.maximum(r0 * r0 * (mu * mu - 1) + R0 * R0, 0.0))
    dmax = np.where(ground, d_gr, d_top)
    cs = v @ sun
    pr = phase_r(cs)[:, None]; pm = phase_m(cs)[:, None]
    L = np.zeros((len(az), NL)); tau = np.zeros((len(az), NL))
    kk = 4.0
    edges = (np.exp(kk * np.arange(steps + 1) / steps) - 1) / (np.exp(kk) - 1)
    o = np.array([0.0, r0, 0.0])
    for s in range(steps):
        t0 = dmax * edges[s]; t1 = dmax * edges[s + 1]
        dt = (t1 - t0)[:, None]
        p = o[None, :] + v * (0.5 * (t0 + t1))[:, None]
        rr = np.linalg.norm(p, axis=-1); up = p / rr[:, None]
        hh = rr - R0
        ext = extinction(hh)
        sr, sm = scattering(hh)
        Tv = np.exp(-(tau + 0.5 * ext * dt))
        tau += ext * dt
        mus_p = up @ sun
        Ts = lookup_T(Tlut, rr, mus_p)
        L += Tv * dt * ((sr * pr + sm * pm) * Ts + (sr + sm) * lookup_psi(ms, hh, mus_p)) * E0
    # where the ray meets the far ground, add its sunlit (or dark) Lambert radiance
    pg = o[None, :] + v * dmax[:, None]
    upg = pg / np.linalg.norm(pg, axis=-1)[:, None]
    mug = np.maximum(upg @ sun, 0.0)
    Tsg = lookup_T(Tlut, np.full(mug.shape, R0 + 1.0), mug)
    Lg = (Tsg * mug[:, None] + np.pi * lookup_psi(ms, np.zeros_like(mug), upg @ sun)) * E0 * GROUND_ALBEDO / np.pi
    L += np.where(ground[:, None], np.exp(-tau) * Lg, 0.0)
    return L


def write_exr(path, rgb):
    import OpenEXR
    rgb = np.ascontiguousarray(rgb.astype(np.float32))
    hdr = {'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage}
    OpenEXR.File(hdr, {'RGB': rgb}).write(str(path))


def main():
    Tlut = build_transmittance()
    ms = build_multiscatter(Tlut)

    # --- direct star light at the ground: integrate the disc with per-elevation extinction
    half = STAR_ANGLE / 2
    ys = np.linspace(-1, 1, 41)[1:-1]
    elev = SUN_ELEV + ys * half
    w = np.sqrt(1 - ys ** 2); w = w / w.sum()                    # chord weights of a uniform disc
    Td = lookup_T(Tlut, np.full(elev.shape, R0 + 2.0), np.sin(elev))        # (n, NL)
    E_ground = (Td * w[:, None]).sum(0) * E0                      # spectral irradiance on a surface facing the star
    E_rgb = to_rgb(E_ground)
    omega = np.pi * half ** 2
    disc_rgb = to_rgb(E0) / omega                                 # disc radiance above the air (mean over disc)

    # mean disc radiance (before limb darkening) against true elevation, -1..7 degrees, for the camera
    el_tab = np.radians(-1.0 + 8.0 * (np.arange(256) + 0.5) / 256)
    Ttab = lookup_T(Tlut, np.full(el_tab.shape, R0 + 2.0), np.sin(el_tab))
    disc_tab = to_rgb(Ttab * E0) / omega
    write_exr(OUT / 'disc.exr', np.repeat(disc_tab[None], 2, 0))
    # the sun light is a uniform disc; give it the mean radiance of the part above the horizon
    vis = elev > 0
    L_u = to_rgb((Td * w[:, None])[vis].sum(0) * E0) / (omega * w[vis].sum())
    E_light = L_u * omega

    # per-channel effective optical depth: T_c(elev) ~ exp(-tau_c * airmass(elev))
    el_fit = np.radians(np.linspace(0.3, 8.0, 40))
    T_rgb = to_rgb(lookup_T(Tlut, np.full(el_fit.shape, R0 + 2.0), np.sin(el_fit)) * E0) / to_rgb(E0)
    def airmass(e):
        ed = np.degrees(e)
        return 1.0 / (np.sin(e) + 0.50572 * (ed + 6.07995) ** -1.6364)
    X = airmass(el_fit)
    tau_c = [float(np.sum(-np.log(np.maximum(T_rgb[:, c], 1e-12)) * X) / np.sum(X * X)) for c in range(3)]

    # --- sky dome
    n_az, n_el = 181, 150
    az = np.linspace(0, np.pi, n_az)
    u = np.linspace(0, 1, n_el)
    el = np.radians(-3.0 + 93.0 * u ** 2.2)                       # dense near the horizon
    A, E = np.meshgrid(az, el)
    L = sky_radiance(Tlut, ms, A.ravel(), E.ravel()).reshape(n_el, n_az, NL)
    rgb = to_rgb(L)

    # --- bake to lat-long (vork: u = atan2(z,x)/2pi + 0.5, v = acos(y)/pi). The star is at +X.
    W, Hh = 2048, 1024
    uu = (np.arange(W) + 0.5) / W; vv = (np.arange(Hh) + 0.5) / Hh
    phi = (uu - 0.5) * 2 * np.pi                                  # atan2(z, x)
    elev_px = np.pi / 2 - vv * np.pi
    a = np.abs(phi)                                               # azimuth from the star, 0..pi
    fa = a / np.pi * (n_az - 1)
    ue = np.clip((np.degrees(elev_px) + 3.0) / 93.0, 0, 1) ** (1 / 2.2) * (n_el - 1)
    i0 = np.minimum(ue.astype(int), n_el - 2); fi = (ue - i0)[:, None, None]
    j0 = np.minimum(fa.astype(int), n_az - 2); fj = (fa - j0)[None, :, None]
    img = (rgb[i0][:, j0] * (1 - fi) * (1 - fj) + rgb[i0 + 1][:, j0] * fi * (1 - fj)
           + rgb[i0][:, j0 + 1] * (1 - fi) * fj + rgb[i0 + 1][:, j0 + 1] * fi * fj)
    # below -3 degrees: the hazy far ground, fading darker
    below = np.clip((-3.0 - np.degrees(elev_px)) / 30.0, 0, 1)[:, None, None]
    img = img * (1 - 0.6 * below)
    write_exr(OUT / 'sky.exr', img)

    info = {
        'star': {'T_eff_K': STAR_T, 'radius_m': STAR_R, 'orbit_m': ORBIT_A, 'angular_diameter_rad': STAR_ANGLE,
                 'angular_diameter_deg': float(np.degrees(STAR_ANGLE)), 'insolation_earths': INSOLATION,
                 'white_balance_K': WB_KELVIN, 'year_days': float(365.25 * np.sqrt(0.018 ** 3 / 0.09)), 'elevation_rad': float(SUN_ELEV)},
        'sun_irradiance_rgb': [float(x) for x in E_rgb],
        'sun_light_rgb': [float(x) for x in E_light],
        'disc_radiance_toa_rgb': [float(x) for x in disc_rgb],
        'tau_rgb': tau_c,
        'zenith_rgb': [float(x) for x in rgb[-1, 0]],
        'horizon_sunward_rgb': [float(x) for x in rgb[np.argmin(np.abs(np.degrees(el) - 1.0)), 0]],
        'horizon_antisolar_rgb': [float(x) for x in rgb[np.argmin(np.abs(np.degrees(el) - 1.0)), -1]],
        'sky_samples': {f'az{int(a)}_el{int(e)}': [float(x) for x in rgb[np.argmin(np.abs(np.degrees(el) - e)), int(a)]] for a in (0, 90, 180) for e in (3, 10, 30, 60)},
        'sky_irradiance_up_rgb': [float(x) for x in (img * np.maximum(np.sin(elev_px), 0)[:, None, None]
                                                     * np.cos(elev_px)[:, None, None]).sum((0, 1)) * (2 * np.pi / W) * (np.pi / Hh)],
    }
    json.dump(info, open(OUT / 'sky.json', 'w'), indent=1)
    print(json.dumps(info, indent=1))

    # preview: simple exposure + gamma
    from PIL import Image
    k = 0.18 / np.percentile(img[: Hh // 2].mean(-1), 60)
    pv = np.clip(1 - np.exp(-img * k * 1.5), 0, 1) ** (1 / 2.2)
    Image.fromarray((pv * 255).astype(np.uint8)).save(OUT / 'sky_preview.png')


if __name__ == '__main__':
    sys.exit(main())
