// Lamplighter's one authored surface: OpenPBR with an albedo tint from a vertex/instance attribute multiplied
// by a detail texture, a detail normal map and roughness from an attribute times a texture. UVs repeat as authored.
import vork;
import std.texture;

struct Inputs {
    Image albedo;          // detail albedo (grey multiplier or colour)
    Image normal;          // tangent-space detail normal (Non-Color)
    Image rough;           // roughness multiplier (Non-Color, red)
    Attribute<float3> tint;
    Attribute<float> roughness;
    float normal_strength = 1.0;
    float albedo_mix = 1.0;      // 0 = ignore detail albedo
    float specular_weight = 1.0;
    float wet = 0.0;             // darkens and smooths (rain-damp)
    float uv_scale = 1.0;
};

Closure surface(ShadingContext ctx, Inputs i) {
    let uv = ctx.TEXCOORD_0 * i.uv_scale;
    let fp = texture_footprint(uv, ctx.duv_dx[0] * i.uv_scale, ctx.duv_dy[0] * i.uv_scale, ctx);
    let a = texture_sample(i.albedo, fp, ctx).rgb;
    let r = texture_sample(i.rough, fp, ctx).r;
    float2 variance;
    Closure c = {};
    c.geometry_normal = texture_normal(i.normal, fp, ctx, float3(i.normal_strength, i.normal_strength, 1.), true, variance);
    let tint = read_attribute(i.tint, ctx).value;
    let rr = read_attribute(i.roughness, ctx).value;
    float3 alb = tint * lerp(float3(1.), a * 2.0, i.albedo_mix);
    float rough = clamp(rr * (0.6 + 0.8 * r), 0.03, 1.0);
    alb *= lerp(1.0, 0.6, i.wet);
    rough = lerp(rough, rough * 0.45, i.wet);
    c.base_color = saturate(alb);
    c.specular_roughness = filtered_ggx_roughness(rough, variance);
    c.specular_weight = i.specular_weight;
    return c;
}
