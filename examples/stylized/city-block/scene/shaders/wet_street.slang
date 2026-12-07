import vork;
import std.texture;

struct Inputs {
    Image diff_tex;
    Image rough_tex;
    Image norm_tex;
    float tile_scale = 2.0;
    float puddle_level = 0.46;
    float road_z_min = -0.16;
    float road_z_max = 0.58;
};

uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float hash21(int2 p) {
    uint h = hash_u32(uint(p.x) * 374761393u + uint(p.y) * 668265263u + 1442695041u);
    return float(h) * (1.0 / 4294967296.0);
}

float vnoise(float2 p) {
    int2 i = int2(floor(p));
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i + int2(0, 0));
    float b = hash21(i + int2(1, 0));
    float c = hash21(i + int2(0, 1));
    float d = hash21(i + int2(1, 1));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float fbm(float2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int k = 0; k < 4; ++k) {
        v += a * vnoise(p);
        p = float2(p.x * 1.97 - p.y * 0.43, p.x * 0.43 + p.y * 1.97) + float2(13.7, 7.3);
        a *= 0.5;
    }
    return v;
}

Closure surface(ShadingContext ctx, Inputs inputs) {
    float2 wp = ctx.POSITION.xz;
    float2 uv = wp * inputs.tile_scale;
    float2 dx = ctx.rest_position_dx.xz * inputs.tile_scale;
    float2 dy = ctx.rest_position_dy.xz * inputs.tile_scale;
    TextureFootprint fp = texture_footprint(uv, dx, dy, ctx);

    float3 albedo = texture_sample(inputs.diff_tex, fp, ctx).rgb;
    float rough_map = texture_sample(inputs.rough_tex, fp, ctx).r;
    float2 var_n;
    float3 n_asphalt = texture_normal(inputs.norm_tex, fp, ctx, float3(1.15, 1.15, 1.0), true, var_n);

    // Road markings: faded double yellow centerline + crosswalk stripes
    float road_mid = 0.5 * (inputs.road_z_min + inputs.road_z_max);
    float wear = fbm(wp * 14.0);
    float dz_mid = abs(wp.y - road_mid);
    float yellow_line = (dz_mid > 0.008 && dz_mid < 0.017) ? smoothstep(0.32, 0.62, wear) : 0.0;
    if (abs(wp.x) > 1.35) yellow_line = 0.0;

    // Crosswalk bars near X = -0.84 and X = +0.98
    float cw_x = max(smoothstep(0.065, 0.055, abs(wp.x + 0.84)),
                     smoothstep(0.065, 0.055, abs(wp.x - 0.98)));
    float cw_z_in = step(inputs.road_z_min + 0.04, wp.y) * step(wp.y, inputs.road_z_max - 0.04);
    float cw_bar = step(0.45, frac((wp.y - inputs.road_z_min) * 14.0));
    float white_paint = cw_x * cw_z_in * cw_bar * smoothstep(0.28, 0.65, wear);

    // Apply worn road paint to asphalt
    float3 paint_yellow = float3(0.42, 0.27, 0.03);
    float3 paint_white = float3(0.46, 0.45, 0.42);
    albedo = lerp(albedo * 0.45, paint_yellow, yellow_line * 0.68);
    albedo = lerp(albedo, paint_white, white_paint * 0.55);

    // Rainwater puddles: gutter pooling along curbs + organic mid-street puddles (with crisp damp asphalt islands)
    float gutter_n = exp(-abs(wp.y - inputs.road_z_min) * 20.0);
    float gutter_s = exp(-abs(wp.y - inputs.road_z_max) * 18.0);
    float n_macro = fbm(wp * float2(1.85, 2.8) + float2(2.4, -1.1));
    float n_detail = fbm(wp * 6.5 + float2(-3.1, 4.7));
    float puddle_h = n_macro * 0.70 + n_detail * 0.30 + 0.16 * max(gutter_n, gutter_s);
    float puddle = smoothstep(inputs.puddle_level - 0.055, inputs.puddle_level + 0.045, puddle_h);
    float damp = smoothstep(inputs.puddle_level - 0.24, inputs.puddle_level - 0.03, puddle_h);

    // Darken wet porous asphalt
    float wet_darken = lerp(0.72, 0.32, max(damp * 0.60, puddle));
    albedo *= wet_darken;

    // Micro-ripples on water surface so reflections shimmer slightly rather than looking CG-flat
    float r_x = fbm(wp * 13.0 + float2(0.0, 0.0)) - 0.5;
    float r_z = fbm(wp * 13.0 + float2(5.2, 1.3)) - 0.5;
    float3 n_water = normalize(ctx.NORMAL + float3(r_x, 0.0, r_z) * 0.022);

    Closure c = {};
    c.base_color = albedo;
    c.specular_ior = 1.5;
    c.specular_weight = lerp(0.50, 0.92, damp);
    c.specular_roughness = lerp(clamp(rough_map * 0.68 + 0.12, 0.24, 0.72), 0.032, puddle);
    c.coat_weight = lerp(0.12, 0.94, max(damp * 0.32, puddle));
    c.coat_ior = 1.333;
    c.coat_roughness = lerp(0.24, 0.014, puddle);
    c.coat_darkening = 0.85;
    c.geometry_normal = normalize(lerp(n_asphalt, n_water, puddle * 0.92));
    return c;
}
