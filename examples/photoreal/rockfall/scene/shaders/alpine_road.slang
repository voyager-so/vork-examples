// Weathered cool-grey alpine mountain pass asphalt road with dusty gravel verges and faded paint lines.
import vork;
import std.texture;
import std.procedurals;

struct Inputs {
    Image asphalt_diff;
    Image asphalt_rough;
    Image asphalt_nor;
    float road_x_min = 15.2;
    float road_x_max = 23.0;
    float uv_scale = 0.68;
};

Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 p = ctx.POSITION;
    float2 uv = float2(p.x, p.z) * inputs.uv_scale;
    float2 dx = float2(ctx.position_dx.x, ctx.position_dx.z) * inputs.uv_scale;
    float2 dy = float2(ctx.position_dy.x, ctx.position_dy.z) * inputs.uv_scale;
    TextureFootprint fp = texture_footprint(uv, dx, dy, ctx);

    float3 raw_col = texture_sample(inputs.asphalt_diff, fp, ctx).rgb;
    float luma = dot(raw_col, float3(0.2126, 0.7152, 0.0722));
    // Cool dark weathered alpine tarmac (desaturated charcoal grey, NOT brown!)
    float3 col = lerp(float3(luma) * float3(0.46, 0.48, 0.52), raw_col * float3(0.38, 0.40, 0.44), 0.22);
    float rough = clamp(texture_sample(inputs.asphalt_rough, fp, ctx).r * 0.95 + 0.12, 0.45, 0.92);

    float2 nvar;
    float3 nmap = texture_normal(inputs.asphalt_nor, fp, ctx, float3(0.95, 0.95, 1.0), true, nvar);

    // Macro weathering, subtle asphalt patches, and scree dust blown onto upslope shoulder
    NoiseOptions n_opt = NoiseOptions();
    n_opt.scale = 0.35;
    n_opt.detail = 3.0;
    float dust_n = noise(p, n_opt);

    NoiseOptions n_fine = NoiseOptions();
    n_fine.scale = 2.6;
    n_fine.detail = 3.0;
    float wear_n = noise(p + float3(5.2, 0.0, -3.1), n_fine);

    // Subtle darker worn wheel tracks + tar seal variation
    float road_u = saturate((p.x - inputs.road_x_min) / max(inputs.road_x_max - inputs.road_x_min, 0.1));
    float track1 = exp(-pow((road_u - 0.30) / 0.09, 2.0));
    float track2 = exp(-pow((road_u - 0.70) / 0.09, 2.0));
    col *= lerp(1.0, 0.80, saturate(track1 + track2) * 0.7);
    rough = lerp(rough, rough * 0.82, saturate(track1 + track2) * 0.5);

    // Faded white shoulder lines (u ~ 0.11 and u ~ 0.87) and dashed yellow center line (u ~ 0.50)
    float edge_line = smoothstep(0.017, 0.008, abs(road_u - 0.11)) + smoothstep(0.017, 0.008, abs(road_u - 0.87));
    float dash = step(0.46, frac(p.z * 0.16));
    float center_line = smoothstep(0.015, 0.007, abs(road_u - 0.50)) * dash;
    float paint_wear = smoothstep(0.28, 0.65, wear_n * 0.62 + dust_n * 0.38);

    float3 white_paint = float3(0.56, 0.56, 0.54);
    float3 yellow_paint = float3(0.54, 0.40, 0.09);
    col = lerp(col, white_paint, saturate(edge_line) * paint_wear * 0.74);
    col = lerp(col, yellow_paint, saturate(center_line) * paint_wear * 0.78);

    // Cool grey alpine scree dust drifting onto the upslope verge (road_u near 0) and barrier gutter (road_u near 1)
    float edge_dust = (1.0 - smoothstep(0.0, 0.24, road_u)) * 0.82 + smoothstep(0.86, 1.0, road_u) * 0.40;
    float dust_w = saturate(edge_dust * lerp(0.55, 1.15, dust_n) + (dust_n - 0.4) * 0.12);
    float3 scree_dust = float3(0.22, 0.22, 0.23);
    col = lerp(col, scree_dust, dust_w * 0.78);
    rough = lerp(rough, 0.93, dust_w * 0.75);

    Closure c = {};
    c.base_color = col;
    c.specular_roughness = rough;
    c.specular_weight = 0.45;
    c.geometry_normal = nmap;
    return c;
}
