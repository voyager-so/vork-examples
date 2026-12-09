// Zero-tiling stochastic 5-material alpine mountainside & rock-cut shader (v4.2).
// - High-contrast weathered Alpine granite/gneiss (zero regular horizontal stripes!)
// - Real fracture crevices, dark snowmelt seepage streaks, crustose lichen, and micro-relief
// - Snow packed naturally into concave gullies, drainage chutes, and sheltered ledges
// - Deep fractured dark-granite highway rock-cut contrast behind the cars & falling boulders
import vork;
import std.texture;
import std.procedurals;

struct Inputs {
    Image bedrock_diff;
    Image bedrock_rough;
    Image bedrock_nor;
    Image scree_diff;
    Image scree_rough;
    Image scree_nor;
    Image dirt_diff;
    Image dirt_rough;
    Image dirt_nor;
    Image grass_diff;
    Image grass_rough;
    Image grass_nor;
    Image snow_diff;
    Image snow_rough;
    Image snow_nor;
    Attribute<float> _SLOPE;
    Attribute<float> _CURVATURE;
    Attribute<float> _FLOW;
    Attribute<float> _SOIL;
    Attribute<float> _TALUS;
    Attribute<float> _CLIFF;
    Attribute<float> _HEIGHT_MASK;
    float base_scale = 0.24;
    float cell_freq = 0.14;
    float snow_amount = 0.78;
    float snow_altitude = 18.0;
    float normal_strength = 1.22;
    float wetness = 0.90;
};

float3 hash32(int2 p) {
    uint x = uint(p.x * 1664525 + 1013904223);
    uint y = uint(p.y * 22695477 + 1);
    uint h = x ^ (y * 0x9e3779b9u);
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;
    uint h2 = h * 1664525u + 1013904223u;
    uint h3 = h2 * 1664525u + 1013904223u;
    return float3(float(h & 0xffffu), float(h2 & 0xffffu), float(h3 & 0xffffu)) / 65535.0;
}

float4 sample_stoch_2d(Image img, float2 p2, float2 dx2, float2 dy2, float uv_scale, float cell_freq, ShadingContext ctx) {
    float2 g = p2 * cell_freq;
    int2 i0 = int2(floor(g));
    float2 f = frac(g);
    int2 ca = i0 + int2(f.x > 0.5 ? 1 : 0, f.y > 0.5 ? 1 : 0);
    float dx_edge = abs(f.x - 0.5);
    float dy_edge = abs(f.y - 0.5);
    int2 cb = (dx_edge < dy_edge)
        ? int2(ca.x + (f.x > 0.5 ? -1 : 1), ca.y)
        : int2(ca.x, ca.y + (f.y > 0.5 ? -1 : 1));
    float edge_d = min(dx_edge, dy_edge);
    float wb = smoothstep(0.18, 0.0, edge_d) * 0.5;
    float wa = 1.0 - wb;

    float3 ha = hash32(ca);
    float ang_a = ha.x * TAU;
    float c_a = cos(ang_a), s_a = sin(ang_a);
    float sc_a = uv_scale * (0.82 + 0.36 * ha.z);
    float2 uv_a = float2(c_a * p2.x - s_a * p2.y, s_a * p2.x + c_a * p2.y) * sc_a + ha.yz;
    float2 dxa = float2(c_a * dx2.x - s_a * dx2.y, s_a * dx2.x + c_a * dx2.y) * sc_a;
    float2 dya = float2(c_a * dy2.x - s_a * dy2.y, s_a * dy2.x + c_a * dy2.y) * sc_a;
    float4 res = texture_sample(img, texture_footprint(uv_a, dxa, dya, ctx), ctx) * wa;

    if (wb > 0.005) {
        float3 hb = hash32(cb);
        float ang_b = hb.x * TAU;
        float c_b = cos(ang_b), s_b = sin(ang_b);
        float sc_b = uv_scale * (0.82 + 0.36 * hb.z);
        float2 uv_b = float2(c_b * p2.x - s_b * p2.y, s_b * p2.x + c_b * p2.y) * sc_b + hb.yz;
        float2 dxb = float2(c_b * dx2.x - s_b * dx2.y, s_b * dx2.x + c_b * dx2.y) * sc_b;
        float2 dyb = float2(c_b * dy2.x - s_b * dy2.y, s_b * dy2.x + c_b * dy2.y) * sc_b;
        res += texture_sample(img, texture_footprint(uv_b, dxb, dyb, ctx), ctx) * wb;
    }
    return res;
}

float4 tri_stoch(Image img, float3 p, float3 pdx, float3 pdy, float3 w, float uv_scale, float cf, ShadingContext ctx) {
    float4 c = float4(0.0);
    if (w.x > 0.05) c += sample_stoch_2d(img, p.zy, pdx.zy, pdy.zy, uv_scale, cf, ctx) * w.x;
    if (w.y > 0.05) c += sample_stoch_2d(img, p.xz, pdx.xz, pdy.xz, uv_scale, cf, ctx) * w.y;
    if (w.z > 0.05) c += sample_stoch_2d(img, p.xy, pdx.xy, pdy.xy, uv_scale, cf, ctx) * w.z;
    return c;
}

float3 tri_stoch_nor(Image img, float3 p, float3 pdx, float3 pdy, float3 n, float3 w, float uv_scale, float cf, float str, ShadingContext ctx) {
    float3 acc = float3(0.0);
    if (w.x > 0.05) {
        float3 t = sample_stoch_2d(img, p.zy, pdx.zy, pdy.zy, uv_scale, cf, ctx).xyz * 2.0 - 1.0;
        t.xy *= str;
        acc += float3(t.z * sign(n.x), t.y + n.y, t.x + n.z) * w.x;
    }
    if (w.y > 0.05) {
        float3 t = sample_stoch_2d(img, p.xz, pdx.xz, pdy.xz, uv_scale, cf, ctx).xyz * 2.0 - 1.0;
        t.xy *= str;
        acc += float3(t.x + n.x, t.z * sign(n.y), t.y + n.z) * w.y;
    }
    if (w.z > 0.05) {
        float3 t = sample_stoch_2d(img, p.xy, pdx.xy, pdy.xy, uv_scale, cf, ctx).xyz * 2.0 - 1.0;
        t.xy *= str;
        acc += float3(t.x + n.x, t.y + n.y, t.z * sign(n.z)) * w.z;
    }
    return (dot(acc, acc) > 1e-6) ? normalize(acc) : n;
}

Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 p = ctx.POSITION;
    float3 pdx = ctx.position_dx;
    float3 pdy = ctx.position_dy;
    float3 n = normalize(ctx.NORMAL);

    float3 an = abs(n);
    float3 w = pow(max(an, float3(1e-4)), float3(6.0));
    w /= max(w.x + w.y + w.z, 1e-6);
    w = select(w > 0.05, w, float3(0.0));
    w /= max(w.x + w.y + w.z, 1e-6);

    float slope = read_attribute(inputs._SLOPE, ctx).value;
    float curv = read_attribute(inputs._CURVATURE, ctx).value;
    float flow = read_attribute(inputs._FLOW, ctx).value;
    float soil = read_attribute(inputs._SOIL, ctx).value;
    float talus = read_attribute(inputs._TALUS, ctx).value;
    float cliff = read_attribute(inputs._CLIFF, ctx).value;

    NoiseOptions n_huge = NoiseOptions();
    n_huge.scale = 0.028; n_huge.detail = 3.0; n_huge.roughness = 0.60;
    float huge = noise(p, n_huge);

    NoiseOptions n_macro = NoiseOptions();
    n_macro.scale = 0.11; n_macro.detail = 3.0; n_macro.roughness = 0.64;
    float macro = noise(p + float3(31.7, -12.4, 19.8), n_macro);

    NoiseOptions n_med = NoiseOptions();
    n_med.scale = 0.48; n_med.detail = 3.0; n_med.roughness = 0.66;
    float med = noise(p + float3(-14.2, 8.9, -27.5), n_med);

    NoiseOptions n_fine = NoiseOptions();
    n_fine.scale = 1.85; n_fine.detail = 2.0; n_fine.roughness = 0.68;
    float fine = noise(p + float3(7.3, -19.1, 4.4), n_fine);

    // Anisotropic vertical fracture / snowmelt seepage noise down steep cliffs & road cut
    NoiseOptions n_streak = NoiseOptions();
    n_streak.scale = 0.34; n_streak.detail = 3.0; n_streak.roughness = 0.64;
    float streak_n = noise(float3(p.x * 0.55, p.y * 0.14, p.z * 1.25) + float3(11.0, 2.0, -7.0), n_streak);

    // Sharp irregular rock jointing / fracture crack lines (non-periodic, domain-warped)
    NoiseOptions n_crack = NoiseOptions();
    n_crack.scale = 0.38; n_crack.detail = 3.0; n_crack.roughness = 0.65;
    float crack_raw = noise(p * float3(0.85, 1.35, 0.95) + float3(macro, huge, med) * 2.4, n_crack);
    float crack_line = 1.0 - smoothstep(0.0, 0.095, abs(crack_raw - 0.50));

    float3 pw = p + float3(macro - 0.5, med - 0.5, huge - 0.5) * 1.6;

    // Layer weights
    float in_chute = (1.0 - smoothstep(5.5, 12.5, abs(p.z))) * (1.0 - smoothstep(12.0, 15.5, p.x));
    float dirt_w = saturate(
        smoothstep(0.30, 0.68, macro * 0.55 + med * 0.45) * 0.62
        + saturate(flow * 0.72) * 0.42
        + saturate(-curv * 1.8) * 0.28
        + in_chute * 0.22
    ) * (1.0 - smoothstep(0.60, 0.92, slope));

    float bedrock_w = saturate(
        smoothstep(0.34, 0.70, slope + (macro - 0.5) * 0.32)
        + cliff * 0.85
        + saturate(curv * 2.4) * 0.42
        - saturate(talus * 0.42) * 0.18
    );

    float grass_w = saturate(
        (1.0 - smoothstep(0.28, 0.58, slope))
        * (1.0 - in_chute * 0.86)
        * (1.0 - smoothstep(9.0, 21.0, p.y))
        * smoothstep(0.36, 0.70, huge * 0.48 + macro * 0.35 + med * 0.17 + soil * 0.28)
    ) * 0.76;

    // Real alpine snow: tucked INTO concave gullies, drainage chutes, and sheltered ledges
    // (NOT draped as smooth paint on rounded dune tops!)
    float alt_f = smoothstep(inputs.snow_altitude - 4.0, inputs.snow_altitude + 34.0, p.y);
    float flat_f = 1.0 - smoothstep(0.56, 0.86, slope);
    float gully_f = saturate(-curv * 3.8) * 0.72 + saturate(flow * 0.85) * 0.48;
    float shade_f = saturate(-n.z * 0.26 + 0.08);
    float ridge_strip = 1.0 - smoothstep(0.12, 0.48, curv); // wind scours snow OFF convex rock ribs!
    float chute_break = 1.0 - in_chute * smoothstep(-28.0, 14.0, p.x) * (0.68 + 0.28 * smoothstep(0.32, 0.68, macro));
    float road_clear = 1.0 - smoothstep(3.0, 10.5, p.x) * (1.0 - smoothstep(26.0, 34.0, p.x));
    float snow_noise = (huge - 0.50) * 0.52 + (macro - 0.50) * 0.55 + (med - 0.50) * 0.46 + (fine - 0.50) * 0.32;
    float snow_field = (alt_f * 0.46 + gully_f + shade_f + snow_noise) * flat_f * ridge_strip * chute_break * road_clear * inputs.snow_amount;
    float snow_mask = smoothstep(0.42, 0.60, snow_field);
    float snow_rim = smoothstep(0.32, 0.46, snow_field) * (1.0 - snow_mask);

    float w_snow = snow_mask;
    float rem = 1.0 - w_snow;
    float w_grass = rem * grass_w;
    rem *= (1.0 - grass_w);
    float w_bed = rem * bedrock_w;
    rem *= (1.0 - bedrock_w);
    float w_dirt = rem * dirt_w;
    float w_scree = rem * (1.0 - dirt_w);

    float cf = inputs.cell_freq;
    float3 col_acc = float3(0.0);
    float r_acc = 0.0;
    float3 n_acc = float3(0.0);

    if (w_scree > 0.01) {
        float s = inputs.base_scale * 1.45;
        float3 sc = tri_stoch(inputs.scree_diff, pw, pdx, pdy, w, s, cf * 1.15, ctx).rgb;
        float sr = tri_stoch(inputs.scree_rough, pw, pdx, pdy, w, s, cf * 1.15, ctx).r;
        float3 sn = tri_stoch_nor(inputs.scree_nor, pw, pdx, pdy, n, w, s, cf * 1.15, inputs.normal_strength * 1.05, ctx);
        float sl = dot(sc, float3(0.2126, 0.7152, 0.0722));
        // Cool weathered grey-slate alpine scree (never pale beige sand!)
        sc = lerp(float3(sl) * float3(0.62, 0.63, 0.65), sc * float3(0.60, 0.58, 0.56), 0.50);
        col_acc += sc * w_scree;
        r_acc += clamp(sr * 1.06, 0.74, 0.96) * w_scree;
        n_acc += sn * w_scree;
    }
    if (w_dirt > 0.01) {
        float s = inputs.base_scale * 1.25;
        float3 dc = tri_stoch(inputs.dirt_diff, pw, pdx, pdy, w, s, cf * 1.25, ctx).rgb * float3(0.56, 0.53, 0.50);
        float dr = tri_stoch(inputs.dirt_rough, pw, pdx, pdy, w, s, cf * 1.25, ctx).r;
        float3 dn = tri_stoch_nor(inputs.dirt_nor, pw, pdx, pdy, n, w, s, cf * 1.25, inputs.normal_strength * 1.02, ctx);
        col_acc += dc * w_dirt;
        r_acc += clamp(dr * 1.05, 0.76, 0.96) * w_dirt;
        n_acc += dn * w_dirt;
    }
    if (w_bed > 0.01) {
        float s = inputs.base_scale * 1.08;
        float3 bc = tri_stoch(inputs.bedrock_diff, pw, pdx, pdy, w, s, cf, ctx).rgb;
        float br = tri_stoch(inputs.bedrock_rough, pw, pdx, pdy, w, s, cf, ctx).r;
        float3 bn = tri_stoch_nor(inputs.bedrock_nor, pw, pdx, pdy, n, w, s, cf, inputs.normal_strength * 1.24, ctx);
        float bl = dot(bc, float3(0.2126, 0.7152, 0.0722));
        // Natural non-periodic Alpine granite & dark metamorphic gneiss patches (ZERO regular stripes!)
        float mineral = smoothstep(0.26, 0.78, huge * 0.50 + macro * 0.35 + med * 0.15);
        float iron_stain = smoothstep(0.62, 0.86, macro * 0.58 + streak_n * 0.42);
        float3 rock_tint = lerp(float3(0.36, 0.39, 0.44), float3(0.62, 0.59, 0.56), mineral);
        rock_tint = lerp(rock_tint, float3(0.52, 0.42, 0.33), iron_stain * 0.45);
        bc = lerp(float3(bl) * rock_tint, bc * rock_tint * 1.08, 0.55);
        col_acc += bc * w_bed;
        r_acc += clamp(br * 0.96, 0.56, 0.94) * w_bed;
        n_acc += bn * w_bed;
    }
    if (w_grass > 0.01) {
        float s = inputs.base_scale * 1.18;
        float3 gc = tri_stoch(inputs.grass_diff, pw, pdx, pdy, w, s, cf * 1.2, ctx).rgb * float3(0.46, 0.52, 0.38);
        float gr = tri_stoch(inputs.grass_rough, pw, pdx, pdy, w, s, cf * 1.2, ctx).r;
        float3 gn = tri_stoch_nor(inputs.grass_nor, pw, pdx, pdy, n, w, s, cf * 1.2, inputs.normal_strength * 0.88, ctx);
        col_acc += gc * w_grass;
        r_acc += clamp(gr * 1.05, 0.78, 0.96) * w_grass;
        n_acc += gn * w_grass;
    }

    // High-contrast geological weathering, deep crevice AO, and rock fracture joint darkening
    float macro_val = lerp(0.54, 1.24, huge * 0.48 + macro * 0.52);
    float crevice_ao = lerp(0.42, 1.08, saturate(curv * 2.2 + 0.52));
    col_acc *= macro_val * crevice_ao * lerp(0.80, 1.16, med);
    col_acc *= lerp(1.0, 0.48, crack_line * (w_bed * 0.85 + 0.20) * (1.0 - w_snow));

    // Alpine crustose lichen on exposed bedrock/flank ribs
    float lichen_m = saturate(w_bed * 0.85 + w_scree * 0.30)
                   * smoothstep(0.58, 0.80, med * 0.62 + fine * 0.38)
                   * smoothstep(0.10, 0.65, n.y + 0.22)
                   * (1.0 - w_snow);
    float3 lichen_col = lerp(float3(0.24, 0.28, 0.17), float3(0.40, 0.42, 0.21), fine);
    col_acc = lerp(col_acc, lichen_col * macro_val, lichen_m * 0.44);

    // Dark wet mineral seepage streaks down steep cliffs, rock-cut faces & drainage gullies
    float wet_streak = saturate(
        (saturate(flow * 1.05) * 0.75 + smoothstep(0.54, 0.80, streak_n) * smoothstep(0.38, 0.80, slope) * 0.85)
        * (1.0 - w_snow)
        * smoothstep(-6.0, 22.0, p.y)
        * inputs.wetness
    );
    float damp = saturate(wet_streak + snow_rim * 0.72);
    col_acc *= lerp(1.0, 0.48, damp);
    r_acc = lerp(r_acc, 0.52, wet_streak * 0.72);
    r_acc = lerp(r_acc, 0.58, snow_rim * 0.52);

    // Highway blasted granite rock-cut face (x in [2..15.5]): rich dark fractured Alpine gneiss
    // with deep mineral variation so it NEVER reads as a smooth pale concrete half-pipe!
    float road_cut = smoothstep(3.0, 9.5, p.x) * (1.0 - smoothstep(15.2, 17.5, p.x)) * (1.0 - w_snow);
    float cut_var = lerp(0.58, 1.15, med * 0.55 + fine * 0.45);
    col_acc *= lerp(1.0, 0.52 * cut_var, road_cut);
    r_acc = lerp(r_acc, 0.84, road_cut * 0.55);

    if (w_snow > 0.01) {
        float s = inputs.base_scale * 1.05;
        float3 sc = tri_stoch(inputs.snow_diff, pw, pdx, pdy, w, s, cf, ctx).rgb;
        float sr = tri_stoch(inputs.snow_rough, pw, pdx, pdy, w, s, cf, ctx).r;
        float3 sn = tri_stoch_nor(inputs.snow_nor, pw, pdx, pdy, n, w, s, cf, inputs.normal_strength * 0.45, ctx);
        float edge_grit = (1.0 - smoothstep(0.50, 0.68, snow_field)) * 0.42;
        sc = clamp(sc * float3(0.84, 0.89, 0.97), float3(0.54), float3(0.90));
        sc = lerp(sc, float3(0.34, 0.34, 0.35), edge_grit);
        col_acc += sc * w_snow;
        r_acc += clamp(sr * 0.82 + 0.24, 0.38, 0.78) * w_snow;
        n_acc += sn * w_snow;
    }

    // Never let perturbed normal flip below geometric surface normal
    float3 n_out = (dot(n_acc, n_acc) > 1e-6) ? normalize(n_acc) : n;
    if (dot(n_out, n) < 0.25) n_out = normalize(lerp(n, n_out, 0.25));

    Closure c = {};
    c.base_color = col_acc;
    c.specular_roughness = r_acc;
    c.specular_weight = lerp(lerp(0.16, 0.32, wet_streak), 0.46, w_snow);
    c.specular_ior = lerp(1.48, 1.33, w_snow);
    c.coat_weight = wet_streak * 0.05;
    c.coat_roughness = 0.28;
    c.subsurface_weight = w_snow * 0.20;
    c.subsurface_color = float3(0.70, 0.84, 0.96);
    c.subsurface_radius = 0.08;
    c.geometry_normal = n_out;
    return c;
}
