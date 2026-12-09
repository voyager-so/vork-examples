// Photoreal alpine mountain pass highway tarmac (v4).
// Coarse aggregate asphalt_02 + gravel_road shoulders, tar-sealed cracks, worn glossy tire tracks,
// damp runoff gutter along cliff base, chipped lane markings, and fallen scree gravel.
import vork;
import std.texture;
import std.procedurals;

struct Inputs {
    Image asphalt_diff;
    Image asphalt_rough;
    Image asphalt_nor;
    Image gravel_diff;
    Image gravel_rough;
    Image gravel_nor;
    float road_x_min = 15.2;
    float road_x_max = 23.2;
    float uv_scale = 0.55;
};

Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 p = ctx.POSITION;
    float2 uv = float2(p.x, p.z) * inputs.uv_scale;
    float2 dx = float2(ctx.position_dx.x, ctx.position_dx.z) * inputs.uv_scale;
    float2 dy = float2(ctx.position_dy.x, ctx.position_dy.z) * inputs.uv_scale;
    TextureFootprint fp = texture_footprint(uv, dx, dy, ctx);

    float2 guv = float2(p.x, p.z) * (inputs.uv_scale * 0.95);
    TextureFootprint gfp = texture_footprint(guv, dx * 0.95, dy * 0.95, ctx);

    float3 raw_col = texture_sample(inputs.asphalt_diff, fp, ctx).rgb;
    float luma = dot(raw_col, float3(0.2126, 0.7152, 0.0722));
    // Cool dark weathered alpine asphalt with coarse mineral aggregate speckle
    float3 col = lerp(float3(luma) * float3(0.42, 0.44, 0.47), raw_col * float3(0.38, 0.40, 0.43), 0.35);
    float rough = clamp(texture_sample(inputs.asphalt_rough, fp, ctx).r * 0.92 + 0.08, 0.38, 0.92);

    float2 nvar;
    float3 nmap = texture_normal(inputs.asphalt_nor, fp, ctx, float3(1.15, 1.15, 1.0), true, nvar);

    // Macro tarmac patches, tar cracks, and scree spill noise
    NoiseOptions n_mac = NoiseOptions();
    n_mac.scale = 0.24; n_mac.detail = 3.0; n_mac.roughness = 0.60;
    float mac = noise(p, n_mac);

    NoiseOptions n_crk = NoiseOptions();
    n_crk.scale = 0.65; n_crk.detail = 3.0; n_crk.roughness = 0.65;
    float crk = noise(float3(p.x * 1.4, 0.0, p.z * 0.45) + float3(12.4, 0.0, -7.1), n_crk);

    NoiseOptions n_fin = NoiseOptions();
    n_fin.scale = 3.2; n_fin.detail = 3.0; n_fin.roughness = 0.65;
    float fin = noise(p + float3(5.2, 0.0, -3.1), n_fin);

    float road_u = saturate((p.x - inputs.road_x_min) / max(inputs.road_x_max - inputs.road_x_min, 0.1));

    // Subtle patched tarmac repairs
    float patch = smoothstep(0.62, 0.72, mac);
    col *= lerp(1.0, 0.78, patch * 0.55);

    // Dark tar-sealed longitudinal cracks (smooth, glossy black tar snakes)
    float tar_crack = 1.0 - smoothstep(0.012, 0.036, abs(crk - 0.5));
    col = lerp(col, float3(0.025, 0.026, 0.028), tar_crack * 0.78);
    rough = lerp(rough, 0.22, tar_crack * 0.75);

    // Worn polished wheel tracks in both lanes
    float t1 = exp(-pow((road_u - 0.25) / 0.055, 2.0)) + exp(-pow((road_u - 0.41) / 0.055, 2.0));
    float t2 = exp(-pow((road_u - 0.59) / 0.055, 2.0)) + exp(-pow((road_u - 0.75) / 0.055, 2.0));
    float tracks = saturate(t1 + t2);
    col *= lerp(1.0, 0.76, tracks * 0.65);
    rough = lerp(rough, rough * 0.68, tracks * 0.65);

    // Subtle damp snowmelt gutter ONLY along the far-left cliff drainage edge (road_u ~ 0.04..0.11)
    float damp = exp(-pow((road_u - 0.07) / 0.035, 2.0)) * smoothstep(0.38, 0.72, mac) * 0.55;
    col *= lerp(1.0, 0.62, damp);
    rough = lerp(rough, 0.34, damp);
    // Keep main road lanes realistic weathered matte-satin charcoal aggregate (not wet mirror!)
    rough = clamp(rough, 0.48, 0.94);

    // Crisp weathered European/Alpine white solid edge lines + muted worn centerline
    float edge_line = smoothstep(0.016, 0.008, abs(road_u - 0.11)) + smoothstep(0.016, 0.008, abs(road_u - 0.87));
    float dash = step(0.44, frac(p.z * 0.15));
    float center_line = smoothstep(0.015, 0.007, abs(road_u - 0.50)) * dash;
    float paint_wear = smoothstep(0.32, 0.72, fin * 0.60 + mac * 0.40);
    float3 white_paint = float3(0.52, 0.51, 0.49);
    float3 yellow_paint = float3(0.46, 0.35, 0.10);
    col = lerp(col, white_paint, saturate(edge_line) * paint_wear * 0.68);
    col = lerp(col, yellow_paint, saturate(center_line) * paint_wear * 0.68);

    // Coarse gravel & scree spillover on upslope verge (road_u < 0.18) and barrier gutter (road_u > 0.88)
    float verge = (1.0 - smoothstep(0.0, 0.22, road_u)) * 0.92 + smoothstep(0.86, 0.99, road_u) * 0.65;
    float gravel_w = saturate(verge * lerp(0.50, 1.18, mac * 0.6 + fin * 0.4));
    if (gravel_w > 0.02) {
        float3 gcol = texture_sample(inputs.gravel_diff, gfp, ctx).rgb * float3(0.58, 0.57, 0.55);
        float grgh = clamp(texture_sample(inputs.gravel_rough, gfp, ctx).r, 0.72, 0.96);
        float2 gnvar;
        float3 gnor = texture_normal(inputs.gravel_nor, gfp, ctx, float3(1.1, 1.1, 1.0), true, gnvar);
        col = lerp(col, gcol, gravel_w * 0.86);
        rough = lerp(rough, grgh, gravel_w * 0.85);
        nmap = normalize(lerp(nmap, gnor, gravel_w * 0.75));
    }

    Closure c = {};
    c.base_color = col;
    c.specular_roughness = rough;
    c.specular_weight = lerp(0.46, 0.72, damp);
    c.coat_weight = damp * 0.45;
    c.coat_roughness = 0.12;
    c.geometry_normal = nmap;
    return c;
}
