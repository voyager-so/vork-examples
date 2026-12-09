// Heavily weathered precast Alpine mountain-pass concrete Jersey barrier (v4.3).
// Raw scarred grey-brown concrete with tarmac splash, vertical rainwater/soot streaks,
// aggregate pitting, and chipped bevels (no clean CG paint stripes).
import vork;
import std.texture;
import std.procedurals;

struct Inputs {
    Image conc_diff;
    Image conc_rough;
    Image conc_nor;
};

Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 p = ctx.rest_position;
    float3 wp = ctx.POSITION;
    float3 n = normalize(ctx.unperturbed_normal);
    float3 an = abs(n);
    float3 w = pow(max(an, float3(1e-4)), float3(4.0));
    w /= max(w.x + w.y + w.z, 1e-5);

    // Offset UV slightly per barrier instance using world position so adjacent blocks never repeat!
    float3 uvp = p + floor(wp * 0.33) * float3(1.37, 0.0, 2.11);
    float sc = 0.88;
    TextureFootprint fpx = texture_footprint(uvp.zy * sc, ctx.rest_position_dx.zy * sc, ctx.rest_position_dy.zy * sc, ctx);
    TextureFootprint fpy = texture_footprint(uvp.xz * sc, ctx.rest_position_dx.xz * sc, ctx.rest_position_dy.xz * sc, ctx);
    TextureFootprint fpz = texture_footprint(uvp.xy * sc, ctx.rest_position_dx.xy * sc, ctx.rest_position_dy.xy * sc, ctx);

    float3 raw = texture_sample(inputs.conc_diff, fpx, ctx).rgb * w.x
               + texture_sample(inputs.conc_diff, fpy, ctx).rgb * w.y
               + texture_sample(inputs.conc_diff, fpz, ctx).rgb * w.z;
    float luma = dot(raw, float3(0.2126, 0.7152, 0.0722));
    // Cool weathered alpine precast concrete (darker & more mineral than fresh cream cement)
    float3 col = lerp(float3(luma) * float3(0.46, 0.45, 0.43), raw * float3(0.48, 0.46, 0.44), 0.45);

    float rough = clamp((texture_sample(inputs.conc_rough, fpx, ctx).r * w.x
                       + texture_sample(inputs.conc_rough, fpy, ctx).r * w.y
                       + texture_sample(inputs.conc_rough, fpz, ctx).r * w.z) * 1.12, 0.68, 0.97);

    // Strong chipped/pitted concrete normal relief
    float3 nx = texture_sample(inputs.conc_nor, fpx, ctx).xyz * 2.0 - 1.0;
    float3 ny = texture_sample(inputs.conc_nor, fpy, ctx).xyz * 2.0 - 1.0;
    float3 nz = texture_sample(inputs.conc_nor, fpz, ctx).xyz * 2.0 - 1.0;
    float str = 1.35;
    float3 n_loc = normalize(
        float3(nx.z * sign(n.x), nx.y * str + n.y, nx.x * str + n.z) * w.x +
        float3(ny.x * str + n.x, ny.z * sign(n.y), ny.y * str + n.z) * w.y +
        float3(nz.x * str + n.x, nz.y * str + n.y, nz.z * sign(n.z)) * w.z
    );
    float3 n_world = object_normal_to_world(ctx, n_loc);

    // Multi-scale weathering: road-salt/tarmac grime splash at base, vertical rainwater soot streaks,
    // snowplow scrapes & dark mossy top ridge
    NoiseOptions n_mac = NoiseOptions();
    n_mac.scale = 0.65; n_mac.detail = 3.0; n_mac.roughness = 0.65;
    float mac = noise(wp + float3(4.2, -1.7, 8.9), n_mac);

    NoiseOptions n_strk = NoiseOptions();
    n_strk.scale = 1.6; n_strk.detail = 3.0; n_strk.roughness = 0.65;
    float streak = noise(float3(wp.x * 2.2, wp.y * 0.45, wp.z * 2.2) + float3(-3.1, 1.4, 5.7), n_strk);

    NoiseOptions n_fin = NoiseOptions();
    n_fin.scale = 5.5; n_fin.detail = 2.0; n_fin.roughness = 0.68;
    float fin = noise(wp + float3(1.1, 2.3, -4.5), n_fin);

    // Heavy road grime & mud splash along lower half
    float bottom_grime = (1.0 - smoothstep(-0.44, 0.08, p.y)) * lerp(0.55, 1.0, mac * 0.6 + fin * 0.4);
    col = lerp(col, col * float3(0.36, 0.35, 0.34), bottom_grime * 0.82);

    // Vertical dark rainwater / mineral runoff streaks down the sides from the top bevel
    float top_drip = smoothstep(0.05, 0.48, p.y) * smoothstep(0.46, 0.78, streak);
    col *= lerp(1.0, 0.56, top_drip * 0.75);

    // Subtle alpine moss / lichen darkening on upward-facing top bevel & foot ledge
    float moss_m = smoothstep(0.55, 0.90, n.y) * smoothstep(0.45, 0.78, mac * 0.5 + fin * 0.5);
    col = lerp(col, float3(0.14, 0.16, 0.11), moss_m * 0.55);

    // Macro concrete panel tone variation + pale chipped aggregate edges
    col *= lerp(0.76, 1.16, mac);
    float chip_edge = smoothstep(0.68, 0.88, fin) * smoothstep(0.30, 0.48, abs(p.y));
    col = lerp(col, col * 1.28 + float3(0.04, 0.038, 0.036), chip_edge * 0.35);

    Closure c = {};
    c.base_color = col;
    c.specular_roughness = rough;
    c.specular_weight = 0.24;
    c.geometry_normal = n_world;
    return c;
}
