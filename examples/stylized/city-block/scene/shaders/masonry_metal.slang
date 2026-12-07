import vork;
import std.texture;

struct Inputs {
    Image diff_tex;
    Image rough_tex;
    Image norm_tex;
    float3 base_tint = float3(0.5, 0.5, 0.5);
    float metalness = 0.0;
    float rough_scale = 0.85;
    float rough_bias = 0.08;
    float coat_weight = 0.10;
    float coat_roughness = 0.22;
    float tex_scale = 5.0;
    float normal_strength = 0.65;
    float variation = 0.16;
    float seed_offset = 0.0;
};

uint hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float hash11(uint n) {
    return float(hash_u32(n)) * (1.0 / 4294967296.0);
}

Closure surface(ShadingContext ctx, Inputs inputs) {
    float3 lp = ctx.rest_position;
    float3 ln = world_normal_to_object(ctx, ctx.true_normal);
    float3 aln = abs(ln);

    float2 uv;
    float2 dx;
    float2 dy;
    if (aln.z >= aln.x && aln.z >= aln.y) {
        uv = lp.xy * inputs.tex_scale;
        dx = ctx.rest_position_dx.xy * inputs.tex_scale;
        dy = ctx.rest_position_dy.xy * inputs.tex_scale;
    } else if (aln.x >= aln.y) {
        uv = lp.zy * inputs.tex_scale;
        dx = ctx.rest_position_dx.zy * inputs.tex_scale;
        dy = ctx.rest_position_dy.zy * inputs.tex_scale;
    } else {
        uv = lp.xz * inputs.tex_scale;
        dx = ctx.rest_position_dx.xz * inputs.tex_scale;
        dy = ctx.rest_position_dy.xz * inputs.tex_scale;
    }

    uint seed_base = ctx.instance_index * 2657u + uint(inputs.seed_offset * 131.0) + 7u;
    float2 uv_off = float2(hash11(seed_base + 1u), hash11(seed_base + 2u));

    TextureFootprint fp = texture_footprint(uv + uv_off, dx, dy, ctx);
    float3 tex_col = texture_sample(inputs.diff_tex, fp, ctx).rgb;
    float rgh = texture_sample(inputs.rough_tex, fp, ctx).r;
    float2 var_n;
    float3 n_map = texture_normal(inputs.norm_tex, fp, ctx,
                                  float3(inputs.normal_strength, inputs.normal_strength, 1.0),
                                  true, var_n);

    float v_lum = 1.0 + (hash11(seed_base + 3u) - 0.5) * 2.0 * inputs.variation;
    float v_hue = 1.0 + (hash11(seed_base + 4u) - 0.5) * inputs.variation;

    Closure c = {};
    c.base_color = saturate(tex_col * inputs.base_tint * float3(v_hue, 1.0, 2.0 - v_hue) * v_lum);
    c.base_metalness = inputs.metalness;
    c.specular_roughness = clamp(rgh * inputs.rough_scale + inputs.rough_bias, 0.08, 0.96);
    c.coat_weight = inputs.coat_weight;
    c.coat_roughness = inputs.coat_roughness;
    c.geometry_normal = n_map;
    return c;
}
