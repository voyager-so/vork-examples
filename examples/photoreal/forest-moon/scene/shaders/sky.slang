// The sky of the moon: a thick hazy atmosphere lit by a small distant sun, and behind it
// the ringed giant the moon is locked to. The giant is an oblate spheroid traced
// analytically from the observer; bands follow its latitude, the rings lie in its
// equatorial plane, the rings shadow the globe and the globe shadows the rings, and the
// phase follows from the same sun direction the scene's sun light uses.
// Units: lengths in giant equatorial radii, radiance relative to the sun light's W/m2.
import vork;
import gm_noise;

struct Inputs {
    float3 sun_dir = float3(0.9, 0.3, -0.2);     // toward the sun
    float3 sun_color = float3(1.0, 0.96, 0.9);
    float sun_energy = 60.0;                     // the sun light's energy, W/m2, above the haze
    float3 giant_dir = float3(0.0, 0.4, -0.9);   // toward the giant's centre
    float giant_distance = 3.52;                 // in equatorial radii
    float3 giant_pole = float3(0.3, 0.95, 0.0);  // spin axis (ring plane normal)
    float giant_oblateness = 0.92;               // polar / equatorial radius
    float giant_spin = 0.0;                      // longitude offset, radians
    float haze = 1.0;                            // optical depth scale of the far atmosphere
    float cloud = 0.55;                          // high cloud cover 0..1
    float sky_gain = 1.0;
    float giant_gain = 1.0;
    float detail = 1.0;                          // 0 for a smooth lighting-only sky
};

static const float RING_IN = 1.30;
static const float RING_OUT = 2.30;

// Optical depth of the rings against radius. This giant keeps no broad ice sheet (it is too
// warm for one): its rings are rock dust, a thin sheet herded into a few narrow dense
// ringlets by small moons.
float ringlet(float r, float centre, float width, float tau) {
    float x = (r - centre) / width;
    return tau * exp(-x * x * x * x * 16.0);
}
float ring_tau(float r) {
    if (r < RING_IN || r > RING_OUT) return 0.0;
    float sheet = 0.030 * smoothstep(RING_IN, 1.36, r) * (1.0 - smoothstep(2.20, RING_OUT, r))
                * (0.6 + 0.4 * gm_noise2(float2(r * 23.0, 3.1), 11u));
    float t = sheet;
    t += ringlet(r, 1.470, 0.040, 1.1);
    t += ringlet(r, 1.618, 0.012, 0.55);
    t += ringlet(r, 1.905, 0.030, 1.5);
    t += ringlet(r, 1.965, 0.022, 0.9);
    t += ringlet(r, 2.085, 0.012, 0.7);
    t += ringlet(r, 2.205, 0.030, 0.35);
    return t * (0.8 + 0.2 * gm_noise2(float2(r * 160.0, 9.4), 5u));
}

// Cloud-top colour at a point p of the unit globe (y along the spin axis, +x toward the
// moon). A warm water-cloud giant: white water-ice cloud in the zones, and in the belts
// clear air down to deep vapour, blue from Rayleigh scattering and teal from methane.
float3 giant_albedo(float3 p, float detail, float storm_lon) {
    float lat = asin(clamp(p.y, -1.0, 1.0));
    float jet = sin(lat * 11.0) + 0.5 * sin(lat * 23.0 + 1.0);
    float ang = 0.35 * jet;
    float3 q = float3(p.x * cos(ang) - p.z * sin(ang), p.y, p.x * sin(ang) + p.z * cos(ang));
    float wob = 0.0, streak = 0.0;
    if (detail > 0.0) {
        wob = 0.085 * gm_fbm3(q * float3(3.0, 9.0, 3.0), 4, 3u) + 0.035 * gm_fbm3(q * float3(9.0, 30.0, 9.0), 4, 4u);
        streak = gm_fbm3(q * float3(5.0, 60.0, 5.0), 4, 8u);
    }
    float y = lat + wob;
    float b = 0.6 * gm_noise2(float2(y * 6.5, 0.5), 21u) + 0.3 * gm_noise2(float2(y * 15.0, 1.5), 22u)
            + 0.1 * gm_noise2(float2(y * 41.0, 2.5), 23u);
    float cloud = saturate(smoothstep(-0.22, 0.28, b + 0.25 * cos(lat * 2.0) - 0.1) + 0.22 * streak);
    float3 deep = float3(0.09, 0.27, 0.42);
    float3 mid = float3(0.40, 0.60, 0.68);
    float3 white = float3(0.93, 0.94, 0.93);
    float3 c = lerp(deep, mid, smoothstep(0.0, 0.5, cloud));
    c = lerp(c, white, smoothstep(0.45, 1.0, cloud));
    // photochemical haze warms the equatorial zone and hoods the poles
    c = lerp(c, c * float3(1.05, 0.98, 0.86), exp(-(lat / 0.16) * (lat / 0.16)) * 0.45);
    c = lerp(c, float3(0.50, 0.52, 0.50), smoothstep(0.9, 1.3, abs(lat)) * 0.7);
    if (detail > 0.0) {
        // convective complexes: white anvils with dark clear collars, riding the belts
        float3 w = gm_worley3(q * float3(4.0, 11.0, 4.0), 31u);
        float has = step(0.78, w.z);
        float core = smoothstep(0.16, 0.04, w.x) * has;
        float collar = smoothstep(0.30, 0.16, w.x) * has * (1.0 - core);
        c = lerp(c, deep * 0.8, collar * 0.6);
        c = lerp(c, white, core * 0.9);
        // the great storm: a dark clear-air oval with a bright rim, south of the equator
        float slat = -0.30;
        float dl = atan2(q.z, q.x) - storm_lon;
        dl = dl - 6.2832 * floor(dl / 6.2832 + 0.5);
        float2 e = float2(dl * cos(slat) / 0.40, (lat - slat) / 0.14);
        float r = length(e);
        float tw = r * 4.0;
        float swirl = gm_fbm3(float3(e.x * cos(tw) - e.y * sin(tw), e.x * sin(tw) + e.y * cos(tw), 0.3) * 2.2, 3, 33u);
        float oval = smoothstep(1.0, 0.72, r + 0.1 * swirl);
        c = lerp(c, lerp(float3(0.06, 0.18, 0.32), float3(0.30, 0.50, 0.60), 0.5 + 0.5 * swirl), oval * 0.92);
        c = lerp(c, white, smoothstep(0.22, 0.0, abs(r - 1.03)) * 0.7 * (0.55 + 0.45 * swirl));
    }
    return c;
}

struct GiantHit { float3 radiance; float alpha; };

// What lies along direction d outside the atmosphere: giant, rings, or space (alpha 0).
GiantHit giant(float3 d, Inputs i) {
    GiantHit h; h.radiance = float3(0.0); h.alpha = 0.0;
    float3 P = normalize(i.giant_pole);
    float3 C = normalize(i.giant_dir) * i.giant_distance;
    float3 S = normalize(i.sun_dir);
    float k = 1.0 / i.giant_oblateness - 1.0;
    // squash along the pole so the spheroid becomes a unit sphere
    float3 o2 = -C - k * dot(C, P) * P;           // observer relative to centre, squashed
    float3 d2 = d + k * dot(d, P) * P;
    float a = dot(d2, d2), b = dot(o2, d2), c = dot(o2, o2) - 1.0;
    float disc = b * b - a * c;
    float t_globe = 1e9;
    if (disc > 0.0) { float t = (-b - sqrt(disc)) / a; if (t > 0.0) t_globe = t; }
    // ring plane
    float dP = dot(d, P);
    float t_ring = 1e9; float ring_r = 0.0;
    if (abs(dP) > 1e-5) {
        float t = dot(C, P) / dP;
        if (t > 0.0) { float3 q = d * t - C; ring_r = length(q); if (ring_r > RING_IN && ring_r < RING_OUT) t_ring = t; }
    }
    if (t_globe > 1e8 && t_ring > 1e8) return h;
    float3 E = i.sun_energy * i.sun_color / PI;   // radiance of a white Lambert face under this sun

    float3 globe = float3(0.0);
    if (t_globe < 1e8) {
        float3 x = d * t_globe - C;               // point on the globe
        float3 x2 = o2 + d2 * t_globe;            // on the unit sphere
        float3 n = normalize(x2 + k * dot(x2, P) * P);
        float s = dot(x2, P);
        float3 e1 = normalize(-C - P * dot(-C, P));          // toward the moon: the seam of longitude is on the far side
        float3 e2 = cross(P, e1);
        float3 pg = float3(dot(x2, e1), s, dot(x2, e2));
        float storm_lon = 0.72 * atan2(dot(S, e2), dot(S, e1)) + i.giant_spin;
        float3 alb = giant_albedo(pg, i.detail, storm_lon);
        float mu0 = dot(n, S), mu = max(dot(n, -d), 0.0);
        // Minnaert limb darkening with a soft terminator (deep scattering atmosphere)
        float lit = pow(saturate(mu0), 0.92) * pow(max(mu, 1e-3), 0.12) * smoothstep(-0.02, 0.16, mu0);
        // shadow of the rings on the globe
        float sP = dot(S, P);
        float shadow = 1.0;
        if (abs(sP) > 1e-4) {
            float ts = -dot(x, P) / sP;
            if (ts > 0.0) { float r = length(x + S * ts); shadow = exp(-ring_tau(r) / abs(sP)); }
        }
        // Rayleigh haze over the limb; long air paths at the terminator redden the light
        float3 limb = float3(0.50, 0.66, 0.88) * pow(1.0 - mu, 3.5) * 0.30 * saturate(mu0 * 3.0 + 0.2);
        float3 sunset = lerp(float3(1.0, 0.72, 0.5), float3(1.0), smoothstep(0.0, 0.35, mu0));
        globe = E * (alb * lit * shadow * sunset + limb * shadow);
        // ringshine and scattered light keep the night side just above black
        globe += E * alb * 0.004;
    }
    float3 ring = float3(0.0); float ring_a = 0.0;
    if (t_ring < 1e8) {
        float tau = ring_tau(ring_r);
        float mu = abs(dP), mu0 = abs(dot(S, P));
        ring_a = 1.0 - exp(-tau / max(mu, 1e-3));
        float3 q = d * t_ring - C;
        // shadow of the globe on the rings
        float3 q2 = q + k * dot(q, P) * P, s2 = S + k * dot(S, P) * P;
        float bb = dot(q2, s2), aa = dot(s2, s2), cc = dot(q2, q2) - 1.0;
        float dd = bb * bb - aa * cc;
        float lit = bb < 0.0 ? smoothstep(-0.004, 0.004, -dd) : 1.0;
        bool same_side = dot(S, P) * dot(-C, P) > 0.0;
        float refl = same_side
            ? (mu0 / (mu0 + mu)) * (1.0 - exp(-tau * (1.0 / mu0 + 1.0 / mu)))
            : (mu0 / (mu0 + mu)) * (exp(-tau / mu0) - exp(-tau / mu)) * (mu0 > mu ? 1.0 : -1.0) * 0.6;
        float3 dust = lerp(float3(0.46, 0.38, 0.30), float3(0.52, 0.47, 0.42), smoothstep(1.4, 2.2, ring_r));
        // fine dust throws light forward: brighter the nearer the line of sight runs to the sun
        float fwd = 1.0 + 2.5 * pow(saturate(dot(d, S)), 6.0);
        ring = E * dust * abs(refl) * 1.3 * lit * fwd;
    }
    if (t_ring < t_globe) {            // ring in front
        h.radiance = ring + (1.0 - ring_a) * globe;
        h.alpha = t_globe < 1e8 ? 1.0 : ring_a;
    } else {                           // globe in front (it is opaque)
        h.radiance = globe;
        h.alpha = 1.0;
    }
    return h;
}

float hg(float c, float g) { return (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * c, 1.5)); }

float3 environment(EnvironmentContext ctx, Inputs i) {
    float3 d = normalize(ctx.direction);
    float3 S = normalize(i.sun_dir);
    float y = d.y;
    // relative air mass, finite at the horizon (dense, extended atmosphere)
    float m = 1.0 / (max(y, 0.0) + 0.09 * exp(-max(y, 0.0) * 9.0));
    float c = dot(d, S);
    float3 E = i.sun_energy * i.sun_color;
    // optical depths: Rayleigh-like gas and grey-warm aerosol haze
    float3 tau_r = float3(0.045, 0.095, 0.21) * i.haze;
    float3 tau_m = float3(0.105, 0.11, 0.118) * i.haze;
    float3 tau = tau_r + tau_m;
    float m_sun = 1.0 / (max(S.y, 0.0) + 0.09 * exp(-max(S.y, 0.0) * 9.0));
    float3 t_view = exp(-tau * m);
    // single scattering in a plane-parallel slab, sun and view air masses m_sun and m
    float dm = m - m_sun;
    if (abs(dm) < 1e-3) dm = 1e-3;
    float3 ss = (exp(-tau * m_sun) - exp(-tau * m)) / (tau * dm) * m;
    float3 phase = (tau_r * (3.0 / (16.0 * PI)) * (1.0 + c * c)
                  + tau_m * (0.55 * hg(c, 0.76) + 0.35 * hg(c, 0.35) + 0.10 * hg(c, -0.3))) / tau;
    float3 sky = E * ss * phase * tau;
    // multiple scattering: a soft whitish fill, brighter toward the horizon
    float3 ms = E * float3(0.070, 0.071, 0.070) * (1.0 - exp(-tau * m * 0.7)) * (0.55 + 0.45 * saturate(S.y * 3.0));
    sky += ms;
    if (y < 0.0) {
        // below the horizon the far haze continues, slightly darker
        sky *= lerp(1.0, 0.75, saturate(-y * 6.0));
    }
    sky *= i.sky_gain;

    float3 L = sky;
    GiantHit g = giant(d, i);
    if (y > -0.02) L += g.radiance * t_view * i.giant_gain * smoothstep(-0.02, 0.01, y);

    // high cloud: thin streaked sheets well above the haze, in front of the giant
    if (i.cloud > 0.0 && y > 0.015 && i.detail > 0.0) {
        float2 p = d.xz / (y + 0.12) * 1.6;
        p += float2(0.006, 0.003) * ctx.time;
        float n1 = gm_fbm2(float2(p.x * 0.55 + 0.35 * p.y, p.y * 1.9) + 3.0, 5, 41u);
        float n2 = gm_fbm2(p * float2(1.6, 6.5) + 9.0, 4, 42u);
        float cov = smoothstep(0.55 - i.cloud * 0.6, 0.90 - i.cloud * 0.4, 0.5 + 0.5 * n1 + 0.25 * n2);
        cov *= smoothstep(0.015, 0.10, y);
        // lit by the sun through the haze, strongly forward scattering
        float3 lit = E * exp(-tau * m_sun * 0.6) * (0.030 + 0.55 * hg(c, 0.6)) + ms * 1.3;
        float a = cov * 0.75;
        L = lerp(L, lit * i.sky_gain, a * (1.0 - 0.55 * exp(-m * 0.35)));
    }
    return max(L, float3(0.0));
}
