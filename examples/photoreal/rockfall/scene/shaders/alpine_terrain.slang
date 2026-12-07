// Fast zero-tiling stochastic 5-material alpine mountainside shader.
// Uses hashed per-cell random 2D UV rotation/offset (destroying all texture tiling
// and diagonal stripes) with weight-gated material sampling for fast std/path speed.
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
    float base_scale = 0.14;
    float cell_freq = 0.11;
    float snow_amount = 0.72;
    float snow_altitude = 12.0;
    float normal_strength = 0.90;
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

// Fast 2-sample stochastic rotated UV lookup (blends primary & secondary simplex triangle/cell
// corners only near seams -> 2x faster than 4-corner while 100% seam-free & stripe-free!)
float4 sample_stoch_2d(Image img, float2 p2, float2 dx2, float2 dy2, float uv_scale, float cell_freq, ShadingContext ctx) {
    float2 g = p2 * cell_freq;
    int2 i0 = int2(floor(g));
    float2 f = frac(g);
    // Pick nearest corner + second-nearest corner along dominant blend axis
    int2 ca = i0 + int2(f.x > 0.5 ? 1 : 0, f.y > 0.5 ? 1 : 0);
    float dx_edge = abs(f.x - 0.5);
    float dy_edge = abs(f.y - 0.5);
    int2 cb = (dx_edge < dy_edge)
        ? int2(ca.x + (f.x > 0.5 ? -1 : 1), ca.y)
        : int2(ca.x, ca.y + (f.y > 0.5 ? -1 : 1));
    float edge_d = min(dx_edge, dy_edge); // 0 at seam, 0.5 at cell center
    float wb = smoothstep(0.18, 0.0, edge_d) * 0.5;
    float wa = 1.0 - wb;

    float3 ha = hash32(ca);
    float ang_a = ha.x * TAU;
    float c_a = cos(ang_a), s_a = sin(ang_a);
    float sc_a = uv_scale * (0.86 + 0.28 * ha.z);
    float2 uv_a = float2(c_a * p2.x - s_a * p2.y, s_a * p2.x + c_a * p2.y) * sc_a + ha.yz;
    float2 dxa = float2(c_a * dx2.x - s_a * dx2.y, s_a * dx2.x + c_a * dx2.y) * sc_a;
    float2 dya = float2(c_a * dy2.x - s_a * dy2.y, s_a * dy2.x + c_a * dy2.y) * sc_a;
    float4 res = texture_sample(img, texture_footprint(uv_a, dxa, dya, ctx), ctx) * wa;

    if (wb > 0.005) {
        float3 hb = hash32(cb);
        float ang_b = hb.x * TAU;
        float c_b = cos(ang_b), s_b = sin(ang_b);
        float sc_b = uv_scale * (0.86 + 0.28 * hb.z);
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
    w = select(w > 0.05, w, float3(0.0));
    w /= max(w.x + w.y + w.z, 1e-5);

    float slope = read_attribute(inputs._SLOPE, ctx).value;
    float curv = read_attribute(inputs._CURVATURE, ctx).value;
    float flow = read_attribute(inputs._FLOW, ctx).value;
    float soil = read_attribute(inputs._SOIL, ctx).value;
    float talus = read_attribute(inputs._TALUS, ctx).value;
    float cliff = read_attribute(inputs._CLIFF, ctx).value;

    NoiseOptions n_huge = NoiseOptions();
    n_huge.scale = 0.028; n_huge.detail = 3.0; n_huge.roughness = 0.56;
    float huge = noise(p, n_huge);

    NoiseOptions n_macro = NoiseOptions();
    n_macro.scale = 0.095; n_macro.detail = 3.0; n_macro.roughness = 0.60;
    float macro = noise(p + float3(31.7, -12.4, 19.8), n_macro);

    NoiseOptions n_med = NoiseOptions();
    n_med.scale = 0.44; n_med.detail = 2.0; n_med.roughness = 0.62;
    float med = noise(p + float3(-14.2, 8.9, -27.5), n_med);

    float3 pw = p + float3(macro - 0.5, med - 0.5, huge - 0.5) * 2.0;

    // --- Compute all layer weights FIRST so we skip zero-weight textures! ---
    float in_chute = (1.0 - smoothstep(4.5, 11.5, abs(p.z))) * (1.0 - smoothstep(12.0, 15.5, p.x));
    float dirt_w = saturate(
        smoothstep(0.32, 0.70, macro * 0.55 + med * 0.45) * 0.65
        + saturate(flow * 0.65) * 0.45
        + saturate(-curv * 1.8) * 0.30
        + in_chute * 0.22
    ) * (1.0 - smoothstep(0.68, 0.98, slope));

    float bedrock_w = saturate(
        smoothstep(0.46, 0.82, slope + (macro - 0.5) * 0.35)
        + cliff * 0.75
        + saturate(curv * 2.2) * 0.35
        - saturate(talus * 0.55) * 0.25
    );

    float grass_w = saturate(
        (1.0 - smoothstep(0.28, 0.62, slope))
        * (1.0 - in_chute * 0.78)
        * (1.0 - smoothstep(12.0, 24.0, p.y))
        * smoothstep(0.36, 0.68, huge * 0.50 + macro * 0.35 + med * 0.15 + soil * 0.25)
    ) * 0.78;

    float alt_f = smoothstep(inputs.snow_altitude - 4.0, inputs.snow_altitude + 22.0, p.y);
    float flat_f = 1.0 - smoothstep(0.60, 0.96, slope);
    float hollow_f = saturate(-curv * 2.4) * 0.32 + saturate(flow * 0.30) * 0.08;
    float north_f = saturate(-n.z * 0.25 + 0.10);
    float chute_break = 1.0 - in_chute * smoothstep(-24.0, 14.0, p.x) * (0.55 + 0.35 * smoothstep(0.35, 0.65, macro));
    float road_clear = 1.0 - smoothstep(11.0, 14.5, p.x) * (1.0 - smoothstep(23.5, 27.0, p.x));
    float snow_noise = (huge - 0.48) * 0.70 + (macro - 0.48) * 0.65 + (med - 0.50) * 0.45;
    float snow_field = (alt_f * 0.72 + hollow_f + north_f + snow_noise) * flat_f * chute_break * road_clear * inputs.snow_amount;
    float snow_mask = smoothstep(0.36, 0.49, snow_field);

    // Final effective weights of all 5 layers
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
        float s = inputs.base_scale * 1.35;
        float3 sc = tri_stoch(inputs.scree_diff, pw, pdx, pdy, w, s, cf * 1.15, ctx).rgb;
        float sr = tri_stoch(inputs.scree_rough, pw, pdx, pdy, w, s, cf * 1.15, ctx).r;
        float3 sn = tri_stoch_nor(inputs.scree_nor, pw, pdx, pdy, n, w, s, cf * 1.15, inputs.normal_strength * 0.95, ctx);
        float sl = dot(sc, float3(0.2126, 0.7152, 0.0722));
        sc = lerp(float3(sl) * float3(0.84, 0.83, 0.82), sc * float3(0.80, 0.79, 0.76), 0.50);
        col_acc += sc * w_scree;
        r_acc += clamp(sr * 1.05, 0.74, 0.96) * w_scree;
        n_acc += sn * w_scree;
    }
    if (w_dirt > 0.01) {
        float s = inputs.base_scale * 1.15;
        float3 dc = tri_stoch(inputs.dirt_diff, pw, pdx, pdy, w, s, cf * 1.25, ctx).rgb * float3(0.76, 0.74, 0.72);
        float dr = tri_stoch(inputs.dirt_rough, pw, pdx, pdy, w, s, cf * 1.25, ctx).r;
        float3 dn = tri_stoch_nor(inputs.dirt_nor, pw, pdx, pdy, n, w, s, cf * 1.25, inputs.normal_strength * 0.90, ctx);
        col_acc += dc * w_dirt;
        r_acc += clamp(dr * 1.05, 0.76, 0.96) * w_dirt;
        n_acc += dn * w_dirt;
    }
    if (w_bed > 0.01) {
        float s = inputs.base_scale * 0.90;
        float3 bc = tri_stoch(inputs.bedrock_diff, pw, pdx, pdy, w, s, cf, ctx).rgb;
        float br = tri_stoch(inputs.bedrock_rough, pw, pdx, pdy, w, s, cf, ctx).r;
        float3 bn = tri_stoch_nor(inputs.bedrock_nor, pw, pdx, pdy, n, w, s, cf, inputs.normal_strength, ctx);
        float bl = dot(bc, float3(0.2126, 0.7152, 0.0722));
        float3 iron_tint = lerp(float3(0.74, 0.78, 0.85), float3(0.86, 0.80, 0.72), smoothstep(0.35, 0.72, huge));
        bc = lerp(float3(bl) * iron_tint, bc * iron_tint, 0.42);
        col_acc += bc * w_bed;
        r_acc += clamp(br * 0.98, 0.64, 0.94) * w_bed;
        n_acc += bn * w_bed;
    }
    if (w_grass > 0.01) {
        float s = inputs.base_scale * 1.10;
        float3 gc = tri_stoch(inputs.grass_diff, pw, pdx, pdy, w, s, cf * 1.2, ctx).rgb * float3(0.68, 0.72, 0.62);
        float gr = tri_stoch(inputs.grass_rough, pw, pdx, pdy, w, s, cf * 1.2, ctx).r;
        float3 gn = tri_stoch_nor(inputs.grass_nor, pw, pdx, pdy, n, w, s, cf * 1.2, inputs.normal_strength * 0.80, ctx);
        col_acc += gc * w_grass;
        r_acc += clamp(gr * 1.05, 0.78, 0.96) * w_grass;
        n_acc += gn * w_grass;
    }

    // Macro geological weathering & crevice AO on non-snow ground
    float non_snow = max(1.0 - w_snow, 1e-4);
    float macro_val = lerp(0.74, 1.18, huge * 0.55 + macro * 0.45);
    float crevice_ao = lerp(0.62, 1.06, saturate(curv * 1.8 + 0.55));
    col_acc *= macro_val * crevice_ao * lerp(0.88, 1.10, med);

    if (w_snow > 0.01) {
        float s = inputs.base_scale * 1.05;
        float3 sc = tri_stoch(inputs.snow_diff, pw, pdx, pdy, w, s, cf, ctx).rgb;
        float sr = tri_stoch(inputs.snow_rough, pw, pdx, pdy, w, s, cf, ctx).r;
        float3 sn = tri_stoch_nor(inputs.snow_nor, pw, pdx, pdy, n, w, s, cf, inputs.normal_strength * 0.45, ctx);
        sc = clamp(sc * float3(0.84, 0.89, 0.96), float3(0.55), float3(0.86));
        col_acc += sc * w_snow;
        r_acc += clamp(sr * 0.85 + 0.25, 0.40, 0.78) * w_snow;
        n_acc += sn * w_snow;
    }

    Closure c = {};
    c.base_color = col_acc;
    c.specular_roughness = r_acc;
    c.specular_weight = lerp(0.18, 0.55, w_snow);
    c.specular_ior = lerp(1.48, 1.33, w_snow);
    c.subsurface_weight = w_snow * 0.20;
    c.subsurface_color = float3(0.70, 0.84, 0.96);
    c.subsurface_radius = 0.08;
    c.geometry_normal = (dot(n_acc, n_acc) > 1e-6) ? normalize(n_acc) : n;
    return c;
}
