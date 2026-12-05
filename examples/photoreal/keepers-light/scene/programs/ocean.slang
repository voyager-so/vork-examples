// The sea surface: Gerstner displacement on a log-polar grid around the camera, analytic normals, filtered
// roughness, aged foam and light transmitted through thin crests. `rest` is the undisplaced (x, z) of each vertex.
import vork;
import common;
import waves;

struct Inputs
{
    Attribute<float2> rest;
    float lod_scale = 0.0184;        // grid spacing / radius (log-polar)
    float lod_min = 0.5;             // shortest displaced wavelength near the centre, metres
    float2 centre = float2(0.0, 0.0);
    float3 water = float3(0.006, 0.016, 0.019);
    float3 crest_tint = float3(0.010, 0.040, 0.036);
    float roughness = 0.08;          // capillaries and rain pocks below the shortest shaded wave
    float foam_gain = 1.0;
    float detail_gain = 1.0;
    float2 rock = float2(-60.0, -260.0);
    float rock_radius = 15.0;
    float3 boat = float3(0.0, 0.0, -1000.0);   // x, z, heading (radians)
    float2 boat_size = float2(4.6, 1.8);       // half length, half beam
    // Light behind the crests: the two lighthouse beams, the lightning and the boat's masthead lamp.
    float3 lamp = float3(-60.0, 33.4, -260.0);
    float3 beam_a = float3(0.0, -0.1, -1.0);   // unit directions (tracked)
    float3 beam_b = float3(0.0, -0.1, 1.0);
    float beam_power = 5.0e6;
    float beam_cos_outer = 0.99930;            // cos(spot_size / 2)
    float beam_cos_inner = 0.99982;            // cos(spot_size / 2 * (1 - spot_blend))
    float3 flash_pos = float3(235.0, 220.0, -540.0);
    float flash_power = 0.0;                   // tracked
    float3 mast = float3(0.0, -100.0, 0.0);    // masthead lamp, world (tracked)
    float mast_power = 60.0;
    float glow_gain = 0.22;
    float3 absorb = float3(0.5, 0.09, 0.22);   // sea water with a little particulate green, per metre
    float2 wind = float2(-0.95, -0.304);       // unit, the way the gale blows
    float foam_drift = 0.55;                   // foam speed downwind relative to the water, m/s
    float debug = 0.0;                         // 1: show foam as white emission, 2: glow only, 3: roughness
};

float lod_at(float2 x0, Inputs inputs)
{
    float r = length(x0 - inputs.centre);
    return max(inputs.lod_min, 3.0 * r * inputs.lod_scale);
}

float3 displace(DisplacementContext ctx, Inputs inputs)
{
    float2 x0 = read_attribute(inputs.rest, ctx);
    float3 p = ocean_point(x0, ctx.time, lod_at(x0, inputs));
    return p - float3(x0.x, 0.0, x0.y);
}

static const uint FOAM_TAPS = 6u;
static const float FOAM_TAU[6] = { 0.0, 0.35, 0.8, 1.4, 2.2, 3.2 };

// Foam pattern at foam-space position q (metres; x along the wind) for a foam amount and age (seconds):
// fresh foam is a solid, churned sheet; with age it tears into lace along cell edges and a scatter of bubbles,
// and thins out. `blur` (0..1) fades the pattern to its mean where the pixel cannot resolve it.
float foam_pattern(float2 q, float amount, float age, float blur)
{
    float a = saturate(amount);
    // Fresh foam: a churned sheet with holes and denser clots, not a flat white patch.
    float n = fbm2(q * float2(1.1, 2.2), 51u, 4) + 0.35 * (fbm2(q * float2(4.5, 7.0), 53u, 3) - 0.5);
    float solid = smoothstep(0.62, 0.40, n - 0.55 * a + 0.25 * age);
    solid *= 0.7 + 0.3 * fbm2(q * 9.0, 57u, 2);
    // Ageing foam tears into lace: warped cell walls of uneven width, many of them broken.
    float2 qw = q + 0.9 * float2(fbm2(q * 0.6, 63u, 3), fbm2(q * 0.6 + 7.7, 67u, 3));
    float2 w = worley2(qw * float2(2.2, 4.0), 61u);
    float2 w2 = worley2(qw * float2(5.5, 9.0) + 3.3, 62u);
    float width = lerp(0.45, 0.06, saturate(age / 3.0)) * (0.35 + 0.65 * a) * (0.4 + 1.2 * fbm2(qw * 1.7, 65u, 2));
    float broken = smoothstep(0.38, 0.62, fbm2(qw * 2.6 + 1.9, 69u, 3) + 0.25 * a);
    float lace = (1.0 - smoothstep(width * 0.35, width, w.y - w.x)) * broken;
    float fine = (1.0 - smoothstep(width * 0.2, width * 0.55, w2.y - w2.x)) * smoothstep(0.45, 0.7, fbm2(qw * 4.0, 73u, 2) + 0.3 * a);
    lace = max(lace * 0.85, fine * 0.55);
    lace *= smoothstep(0.15, 0.45, fbm2(q * 0.7 + 3.1, 71u, 3) + 0.3 * a);
    // Bubbles left behind.
    float2 bw = worley2(q * 7.0, 81u);
    float bub = (1.0 - smoothstep(0.06, 0.13 + 0.1 * a, bw.x)) * smoothstep(0.25, 0.6, a + 0.2) * step(0.45, u01(hash2(int2(floor(q * 7.0)), 83u)));
    float fresh = saturate(1.0 - age / 1.2);
    float p = max(solid * fresh, lace * (1.0 - 0.45 * saturate(age / 3.5)));
    p = max(p, 0.6 * bub * (0.4 + 0.6 * fresh));
    float mean = a * lerp(0.7, 0.15, saturate(age / 3.0));
    return lerp(p * a, mean, blur);
}

// Henyey-Greenstein phase for light travelling along `travel` seen from direction `to_eye`.
float hg(float c, float g)
{
    float g2 = g * g;
    return (1.0 - g2) / (12.566371 * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}

// Light from a point source reaching the eye through the water behind this point (single forward scatter).
// Returns the unshadowed potential; the caller traces the real thickness for the strongest one.
float glow_potential(float3 P, float3 N, float3 to_eye, float3 light, float power, out float3 travel)
{
    float3 d = P - light;
    float r2 = max(dot(d, d), 1.0);
    travel = d * rsqrt(r2);
    if (dot(N, travel) < 0.05)     // the light must reach this face from inside the wave
        return 0.0;
    return power / (12.566371 * r2) * hg(dot(travel, to_eye), 0.55);
}

float beam_mask(float3 P, float3 lamp, float3 dir, Inputs inputs)
{
    float c = dot(normalize(P - lamp), dir);
    return smoothstep(inputs.beam_cos_outer, inputs.beam_cos_inner, c);
}

Blend surface(ShadingContext ctx, Inputs inputs)
{
    AttributeSample<float2> rs = read_attribute(inputs.rest, ctx);
    float2 x0 = rs.value;
    float fp = max(max(length(rs.dx), length(rs.dy)), 0.002);
    float alpha0 = inputs.roughness * inputs.roughness;
    // Cat's paws: gust patches drifting downwind, where the short ripples are stronger or weaker.
    float2 xg = x0 - inputs.wind * 9.0 * ctx.time;
    float patch = 0.35 + 1.3 * smoothstep(0.3, 0.7, fbm2(float2(dot(xg, inputs.wind) * 0.03, dot(xg, float2(-inputs.wind.y, inputs.wind.x)) * 0.06), 91u, 4));
    SeaFrame f = ocean_frame(x0, rs.dx, rs.dy, ctx.time, lod_at(x0, inputs), inputs.detail_gain, patch, alpha0);
    float3 to_eye = normalize(ctx.incoming);

    // ---------------------------------------------------------------- foam
    // Foam floats on the water (rest coordinates are material coordinates of the Gerstner sea) and creeps
    // downwind. It is made where the surface folds and remembered: the breaking at earlier times on the water
    // now here, faded by age.
    float2 wind = inputs.wind;
    float2 side = float2(-wind.y, wind.x);
    float lod = lod_at(x0, inputs);
    float amount = 0.0, agew = 0.0, wsum = 0.0;
    for (uint j = 0u; j < FOAM_TAPS; j++)
    {
        float tau = FOAM_TAU[j];
        float2 xp = x0 - wind * inputs.foam_drift * tau;
        float J = (j == 0u) ? f.jacobian : ocean_jacobian(xp, ctx.time - tau, lod);
        float br = smoothstep(0.70, 0.20, J) * exp(-tau / 1.8);
        amount = max(amount, br);
        agew += br * tau;
        wsum += br;
    }
    float age = agew / max(wsum, 1e-4);
    float2 xf = x0 - wind * inputs.foam_drift * ctx.time;
    float2 q = float2(dot(xf, wind) * 0.55, dot(xf, side));
    // Long wind streaks: old foam drawn out along the wind over the whole sea (a gale's marbled surface).
    float streak = fbm2(float2(q.x * 0.045, q.y * 0.5), 11u, 5);
    float marble = smoothstep(0.58, 0.74, streak) * 0.4;
    float blur = smoothstep(0.04, 0.35, fp);
    float foam = foam_pattern(q, amount, age, blur);
    foam = max(foam, foam_pattern(q * 1.7 + 11.0, marble, 2.8, blur) * 0.8);

    // White water around the rock, heavier on the weather side and when a crest is there.
    float dr = length(x0 - inputs.rock) - inputs.rock_radius;
    float rockamt = exp(-max(dr, 0.0) / 7.0) * smoothstep(0.2, 0.7, fbm2(x0 * 0.6 + float2(ctx.time * 0.7, 0.0), 31u, 4) + 0.25 * f.crest);
    foam = max(foam, foam_pattern(q, rockamt, 0.6 * (1.0 - rockamt) + 0.2, blur));

    // Foam around the hull and a short wake.
    float2 bd = x0 - inputs.boat.xy;
    float ch = cos(inputs.boat.z), sh = sin(inputs.boat.z);
    float2 bl = float2(dot(bd, float2(ch, -sh)), dot(bd, float2(sh, ch)));   // x along the keel (bow +x)
    float2 e = bl / inputs.boat_size;
    float hull = length(e);
    float washamt = smoothstep(1.3, 0.97, hull) * smoothstep(0.35, 0.65, fbm2(x0 * 2.0 + ctx.time * 0.8, 41u, 3) + 0.1);
    foam = max(foam, foam_pattern(q * 1.3, washamt, 1.3 - 0.8 * washamt, blur));
    foam = saturate(foam * inputs.foam_gain);

    // ---------------------------------------------------------------- light through thin crests
    float3 P = ctx.POSITION;
    float3 Nw = f.normal;
    float3 tr_a, tr_b, tr_f, tr_m;
    float ga = glow_potential(P, Nw, to_eye, inputs.lamp, inputs.beam_power, tr_a) * beam_mask(P, inputs.lamp, inputs.beam_a, inputs);
    float gb = glow_potential(P, Nw, to_eye, inputs.lamp, inputs.beam_power, tr_b) * beam_mask(P, inputs.lamp, inputs.beam_b, inputs);
    float gf = glow_potential(P, Nw, to_eye, inputs.flash_pos, inputs.flash_power, tr_f);
    float gm = glow_potential(P, Nw, to_eye, inputs.mast, inputs.mast_power, tr_m);
    float best = ga;
    float3 travel = tr_a;
    if (gb > best) { best = gb; travel = tr_b; }
    if (gf > best) { best = gf; travel = tr_f; }
    if (gm > best) { best = gm; travel = tr_m; }
    float total = ga + gb + gf + gm;
    float3 glow = float3(0.0, 0.0, 0.0);
    float near_crest = smoothstep(0.55, 0.9, f.crest);
    float dbg_hit = 0.0;
    if (total * near_crest * inputs.glow_gain > 1e-4)
    {
        // How much water the light crosses: from this point back toward the light to where it entered the wave.
        // Skip rain, spray and the boat: only the sea's own far side counts.
        float3 o = P - ctx.true_normal * 0.02;
        float dist = 0.0;
        for (uint k = 0u; k < 4u; k++)
        {
            TraceHit h = trace(o, -travel, 0.01, 4.5 - dist);
            if (!h.hit)
                break;
            dist += h.distance;
            if (h.object_id == ctx.object_id)
            {
                dbg_hit = 1.0;
                float3 T = exp(-inputs.absorb * dist);
                float fade = 1.0 - smoothstep(0.6, 4.0, dist);    // no hard edge where the trace gives up
                glow = total * T * fade * near_crest * inputs.glow_gain * (1.0 - foam);
                break;
            }
            dbg_hit = 0.5;
            o = h.position - travel * 0.01;
        }
    }

    Closure water = {};
    water.base_color = inputs.water + inputs.crest_tint * f.crest * f.crest;
    water.specular_ior = 1.333;
    float ratio = f.alpha_b / max(f.alpha_t, 1e-6);
    water.specular_roughness = sqrt(saturate(f.alpha_t / sqrt(2.0 / (1.0 + ratio * ratio))));
    water.specular_roughness_anisotropy = saturate(1.0 - ratio);
    water.geometry_normal = Nw;
    water.geometry_tangent = f.tangent;
    water.coat_weight = 0.0;
    water.emission_luminance = 1.0;
    water.emission_color = glow;

    Closure white = {};
    white.base_color = float3(0.80, 0.83, 0.85);
    white.specular_ior = 1.333;
    white.specular_roughness = 0.55;
    white.geometry_normal = Nw;

    if (inputs.debug > 0.5)
    {
        Closure d = {};
        d.base_color = float3(0.0, 0.0, 0.0);
        d.specular_weight = 0.0;
        d.emission_luminance = 1.0;
        float rgh = water.specular_roughness;
        d.emission_color = inputs.debug < 1.5 ? float3(foam, foam, foam) : (inputs.debug < 2.5 ? glow * 50.0 : inputs.debug > 3.5 ? float3(ga + gb, near_crest, dbg_hit) : float3(rgh, fp, water.specular_roughness_anisotropy));
        return blend(d, d, 0.0);
    }
    return blend(water, white, foam);
}
