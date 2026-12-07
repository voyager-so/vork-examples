// Alpine mountainside shader combining geo/terrain baked erosion attributes
// with triplanar-sampled CC0 Poly Haven 2k rock, scree, and snow PBR diffuse/roughness/normal maps.
import vork;
import std.texture;
import std.procedurals;

struct Inputs {
    Image cliff_diff;
    Image cliff_rough;
    Image cliff_nor;
    Image scree_diff;
    Image scree_rough;
    Image scree_nor;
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
    float rock_scale = 0.16;
    float scree_scale = 0.26;
    float snow_scale = 0.20;
    float snow_amount = 0.72;
    float snow_altitude = 12.0;
    float normal_strength = 0.85;
};

float4 triplanar_sample(Image img, float3 p, float3 pdx, float3 pdy, float3 w, float scale, ShadingContext ctx) {
    float4 cx = texture_sample(img, texture_footprint(p.zy * scale, pdx.zy * scale, pdy.zy * scale, ctx), ctx);
    float4 cy = texture_sample(img, texture_footprint(p.xz * scale, pdx.xz * scale, pdy.xz * scale, ctx), ctx);
    float4 cz = texture_sample(img, texture_footprint(p.xy * scale, pdx.xy * scale, pdy.xy * scale, ctx), ctx);
    return cx * w.x + cy * w.y + cz * w.z;
}

float3 triplanar_world_normal(Image img, float3 p, float3 pdx, float3 pdy, float3 n, float3 w, float scale, float strength, ShadingContext ctx) {
    float3 tx = texture_sample(img, texture_footprint(p.zy * scale, pdx.zy * scale, pdy.zy * scale, ctx), ctx).xyz * 2.0 - 1.0;
    float3 ty = texture_sample(img, texture_footprint(p.xz * scale, pdx.xz * scale, pdy.xz * scale, ctx), ctx).xyz * 2.0 - 1.0;
    float3 tz = texture_sample(img, texture_footprint(p.xy * scale, pdx.xy * scale, pdy.xy * scale, ctx), ctx).xyz * 2.0 - 1.0;
    tx.xy *= strength;
    ty.xy *= strength;
    tz.xy *= strength;
    // Whiteout triplanar swizzle into world space
    float3 nx = float3(tx.z * sign(n.x), tx.y + n.y, tx.x + n.z);
    float3 ny = float3(ty.x + n.x, ty.z * sign(n.y), ty.y + n.z);
    float3 nz = float3(tz.x + n.x, tz.y + n.y, tz.z * sign(n.z));
    return normalize(nx * w.x + ny * w.y + nz * w.z);
}

Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 p = ctx.POSITION;
    float3 pdx = ctx.position_dx;
    float3 pdy = ctx.position_dy;
    float3 n = normalize(ctx.NORMAL);

    float3 an = abs(n);
    float3 w = pow(max(an, float3(1e-4)), float3(4.0));
    w /= (w.x + w.y + w.z);

    float slope = read_attribute(inputs._SLOPE, ctx).value;
    float curv = read_attribute(inputs._CURVATURE, ctx).value;
    float flow = read_attribute(inputs._FLOW, ctx).value;
    float soil = read_attribute(inputs._SOIL, ctx).value;
    float talus = read_attribute(inputs._TALUS, ctx).value;
    float cliff = read_attribute(inputs._CLIFF, ctx).value;

    // Multi-scale procedural breakup
    NoiseOptions n_broad = NoiseOptions();
    n_broad.scale = 0.055;
    n_broad.detail = 4.0;
    n_broad.roughness = 0.58;
    float macro = noise(p, n_broad);

    NoiseOptions n_med = NoiseOptions();
    n_med.scale = 0.32;
    n_med.detail = 4.0;
    n_med.roughness = 0.62;
    float med = noise(p + float3(17.3, -4.1, 9.2), n_med);

    NoiseOptions n_fine = NoiseOptions();
    n_fine.scale = 1.8;
    n_fine.detail = 3.0;
    n_fine.roughness = 0.6;
    float fine = noise(p * float3(1.0, 1.4, 1.0), n_fine);

    // Sample CC0 scanned textures
    float3 cliff_col = triplanar_sample(inputs.cliff_diff, p, pdx, pdy, w, inputs.rock_scale, ctx).rgb;
    float cliff_r = triplanar_sample(inputs.cliff_rough, p, pdx, pdy, w, inputs.rock_scale, ctx).r;
    float3 cliff_n = triplanar_world_normal(inputs.cliff_nor, p, pdx, pdy, n, w, inputs.rock_scale, inputs.normal_strength, ctx);

    float3 scree_col = triplanar_sample(inputs.scree_diff, p, pdx, pdy, w, inputs.scree_scale, ctx).rgb;
    float scree_r = triplanar_sample(inputs.scree_rough, p, pdx, pdy, w, inputs.scree_scale, ctx).r;
    float3 scree_n = triplanar_world_normal(inputs.scree_nor, p, pdx, pdy, n, w, inputs.scree_scale, inputs.normal_strength * 0.9, ctx);

    float3 snow_col = triplanar_sample(inputs.snow_diff, p, pdx, pdy, w, inputs.snow_scale, ctx).rgb;
    float snow_r = triplanar_sample(inputs.snow_rough, p, pdx, pdy, w, inputs.snow_scale, ctx).r;
    float3 snow_n = triplanar_world_normal(inputs.snow_nor, p, pdx, pdy, n, w, inputs.snow_scale, inputs.normal_strength * 0.45, ctx);

    // Cool alpine granite/gneiss bedrock palette
    float luma_c = dot(cliff_col, float3(0.2126, 0.7152, 0.0722));
    cliff_col = lerp(float3(luma_c) * float3(0.76, 0.80, 0.86), cliff_col * float3(0.68, 0.71, 0.76), 0.30);
    // Subtle dark alpine strata & iron staining
    float strata = sin(p.y * 0.85 + p.x * 0.16 - p.z * 0.11 + macro * 3.0) * 0.5 + 0.5;
    cliff_col *= lerp(0.68, 1.14, strata);

    // Dusty cool grey-taupe alpine scree
    float luma_s = dot(scree_col, float3(0.2126, 0.7152, 0.0722));
    scree_col = lerp(float3(luma_s) * float3(0.84, 0.83, 0.81), scree_col * float3(0.78, 0.77, 0.74), 0.45);

    // Blend scree vs exposed granite bedrock
    float cliff_mask = saturate(smoothstep(0.40, 0.78, slope) + cliff * 0.65 - saturate(talus * 0.65) * 0.35);
    float in_chute = (1.0 - smoothstep(5.5, 13.0, abs(p.z))) * (1.0 - smoothstep(12.0, 16.0, p.x));
    float bedrock_w = saturate(cliff_mask - in_chute * 0.28 + (macro - 0.5) * 0.28);

    float3 rock_base = lerp(scree_col, cliff_col, bedrock_w);
    float rock_rough = lerp(clamp(scree_r * 1.05, 0.72, 0.96), clamp(cliff_r * 0.95, 0.58, 0.92), bedrock_w);
    float3 rock_norm = normalize(lerp(scree_n, cliff_n, bedrock_w));

    // Muted olive/brown alpine tundra grass & lichen on lower gentler flanks away from chute
    float flank_soil = saturate(soil * 0.85) * (1.0 - smoothstep(0.22, 0.55, slope)) * (1.0 - in_chute * 0.90);
    float moss_mask = flank_soil * smoothstep(0.42, 0.72, macro * 0.55 + med * 0.45) * (1.0 - smoothstep(14.0, 26.0, p.y));
    float3 alpine_moss = float3(0.075, 0.092, 0.048) * lerp(0.72, 1.28, med);
    rock_base = lerp(rock_base, alpine_moss, moss_mask * 0.60);

    // Crevice / micro darkening
    float crevice_ao = lerp(0.66, 1.06, saturate(curv * 1.6 + 0.52));
    rock_base *= crevice_ao * lerp(0.84, 1.12, fine);

    // Natural wind-sculpted alpine snow patches (NO flat bands: rugged multi-octave noise + altitude + slope)
    float alt_factor = smoothstep(inputs.snow_altitude - 5.0, inputs.snow_altitude + 20.0, p.y);
    float flat_factor = 1.0 - smoothstep(0.62, 1.02, slope);
    float hollow_boost = saturate(-curv * 2.2) * 0.28 + saturate(flow * 0.30) * 0.08;
    float north_bias = saturate(-n.z * 0.28 + 0.14);
    // Keep the active central rockfall chute mostly scraped dark rocky scree with crisp snow along its shoulders & high pockets
    float chute_clear = 1.0 - in_chute * smoothstep(-22.0, 14.0, p.x) * 0.62;
    float road_clear = 1.0 - smoothstep(11.5, 14.5, p.x) * (1.0 - smoothstep(23.5, 27.0, p.x));

    // High-contrast organic snow breakup (macro + med + fine)
    float breakup = (macro - 0.44) * 0.95 + (med - 0.48) * 0.50 + (fine - 0.50) * 0.22;
    float snow_field = (alt_factor * 0.78 + hollow_boost + north_bias + breakup) * flat_factor * chute_clear * road_clear * inputs.snow_amount;
    float snow_mask = smoothstep(0.34, 0.46, snow_field);

    float3 snow_albedo = clamp(snow_col * float3(0.84, 0.89, 0.96), float3(0.54), float3(0.86));
    float snow_final_r = clamp(snow_r * 0.82 + 0.24, 0.36, 0.76);

    Closure c = {};
    c.base_color = lerp(rock_base, snow_albedo, snow_mask);
    c.specular_roughness = lerp(rock_rough, snow_final_r, snow_mask);
    c.specular_weight = lerp(0.32, 0.62, snow_mask);
    c.specular_ior = lerp(1.48, 1.33, snow_mask);
    c.subsurface_weight = snow_mask * 0.22;
    c.subsurface_color = float3(0.70, 0.84, 0.96);
    c.subsurface_radius = 0.08;
    c.geometry_normal = normalize(lerp(rock_norm, snow_n, snow_mask));
    return c;
}
