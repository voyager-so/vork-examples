// Custom scanned alpine boulder shader with per-instance geological diversity,
// crustose lichen, damp streaks, and slope-blended weathering mode for embedded flank rocks (v4.3).
import vork;
import std.texture;
import std.procedurals;

struct Inputs {
    Image diff;
    Image nor;
    Image mr;
    float is_arm = 1.0;        // 1.0 if roughness is in G channel (ARM map), 0.0 if R channel
    float3 base_tint = float3(0.92, 0.91, 0.90);
    float lichen_strength = 0.35;
    float wet_strength = 0.30;
    float dust_strength = 0.28;
    float slope_match = 0.0;   // 1.0 for static slope-embedded rocks: cools & darkens to match alpine_terrain.slang!
};

float3 hash_u32_3(uint h) {
    h ^= h >> 16u; h *= 0x7feb352du;
    h ^= h >> 15u; h *= 0x846ca68bu;
    h ^= h >> 16u;
    uint h2 = h * 1664525u + 1013904223u;
    uint h3 = h2 * 1664525u + 1013904223u;
    return float3(float(h & 0xffffu), float(h2 & 0xffffu), float(h3 & 0xffffu)) / 65535.0;
}

Closure surface(ShadingContext ctx, Inputs inputs) {
    TextureFootprint fp = texture_footprint(ctx.TEXCOORD_0, ctx.duv_dx[0], ctx.duv_dy[0], ctx);
    float3 raw_col = texture_sample(inputs.diff, fp, ctx).rgb;
    float4 mr_s = texture_sample(inputs.mr, fp, ctx);
    float ao = lerp(1.0, mr_s.r, inputs.is_arm);
    float rough = clamp(lerp(mr_s.r, mr_s.g, inputs.is_arm), 0.42, 0.96);

    float2 nvar;
    float3 nmap = texture_normal(inputs.nor, fp, ctx, float3(1.05, 1.05, 1.0), true, nvar);

    // Deterministic per-boulder geological diversity: authentic cool Swiss/Dolomite granite,
    // weathered grey limestone, dark slate, and subtle muted buff-grey (zero cartoonish orange!)
    float3 seed = hash_u32_3(ctx.instance_index * 2654435761u ^ ctx.object_id * 1597334677u);
    float raw_luma = dot(raw_col, float3(0.2126, 0.7152, 0.0722));
    // Desaturate overly warm orange/ochre scans toward authentic alpine grey-granite
    float desat = lerp(0.42, 0.78, inputs.slope_match);
    float3 rock_base = lerp(raw_col, float3(raw_luma), desat);

    float3 geo_tint = lerp(
        lerp(float3(0.84, 0.86, 0.90), float3(0.92, 0.88, 0.82), seed.x),
        float3(0.68, 0.68, 0.69),
        seed.y * 0.48
    );
    float val_var = lerp(0.82, 1.22, seed.z);

    // Local rest-position 3D noise so lichen, wet streaks, and fresh fracture lines stick to tumbling rocks!
    float3 rp = ctx.rest_position + seed * 13.7;
    NoiseOptions n_mac = NoiseOptions();
    n_mac.scale = 1.8; n_mac.detail = 3.0; n_mac.roughness = 0.62;
    float mac = noise(rp, n_mac);

    NoiseOptions n_fin = NoiseOptions();
    n_fin.scale = 7.5; n_fin.detail = 2.0; n_fin.roughness = 0.65;
    float fin = noise(rp + float3(4.1, -2.7, 8.3), n_fin);

    float3 col = rock_base * inputs.base_tint * geo_tint * val_var * lerp(0.68, 1.0, ao);

    // Embedded slope-rock weathering mode: matches alpine_terrain.slang cool charcoal-brown granite
    // so static scattered rocks read as emerging bedrock & scree, never pale orange pebbles pasted on top!
    if (inputs.slope_match > 0.01) {
        NoiseOptions n_w = NoiseOptions();
        n_w.scale = 0.11; n_w.detail = 3.0; n_w.roughness = 0.64;
        float w_mac = noise(ctx.POSITION + float3(31.7, -12.4, 19.8), n_w);
        float3 slope_col = float3(raw_luma) * lerp(float3(0.38, 0.39, 0.42), float3(0.54, 0.51, 0.48), w_mac) * lerp(0.62, 1.05, seed.z);
        col = lerp(col, slope_col * lerp(0.65, 1.0, ao), inputs.slope_match * 0.82);
        rough = lerp(rough, clamp(rough + 0.10, 0.68, 0.96), inputs.slope_match);
    }

    // Pale freshly-fractured angular mineral edges & quartzite planes (stronger on tumbling avalanche boulders!)
    float frac_chip = smoothstep(0.60, 0.86, mac * 0.55 + fin * 0.45) * lerp(0.24, 0.08, inputs.slope_match);
    col = lerp(col, col * 1.35 + float3(0.06, 0.06, 0.06), frac_chip);

    // Alpine crustose lichen patches (grey-green / muted olive)
    float3 rn = normalize(ctx.unperturbed_normal);
    float lichen_face = smoothstep(0.15, 0.72, dot(rn, normalize(float3(seed.x - 0.5, 0.75, seed.y - 0.5))));
    float lichen_m = lichen_face * smoothstep(0.56, 0.78, mac * 0.60 + fin * 0.40) * inputs.lichen_strength * step(0.28, seed.x);
    float3 lichen_col = lerp(float3(0.20, 0.23, 0.15), float3(0.32, 0.34, 0.19), fin);
    col = lerp(col, lichen_col, lichen_m);
    rough = lerp(rough, 0.92, lichen_m);

    // Damp/wet mineral patches on ~35% of rocks
    float wet_m = smoothstep(0.60, 0.82, mac) * inputs.wet_strength * smoothstep(0.48, 0.86, seed.y);
    col *= lerp(1.0, 0.56, wet_m);
    rough = lerp(rough, 0.42, wet_m);

    // Fine grey alpine rock dust settling in crevices / upward faces
    float up_dust = smoothstep(0.35, 0.85, ctx.NORMAL.y) * smoothstep(0.35, 0.72, fin) * inputs.dust_strength;
    col = lerp(col, float3(0.30, 0.30, 0.29), up_dust);
    rough = lerp(rough, 0.94, up_dust);

    Closure c = {};
    c.base_color = col;
    c.specular_roughness = rough;
    c.specular_weight = lerp(0.26, 0.48, wet_m);
    c.specular_ior = 1.50;
    c.coat_weight = wet_m * 0.12;
    c.coat_roughness = 0.24;
    c.geometry_normal = nmap;
    return c;
}
