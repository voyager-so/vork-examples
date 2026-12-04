// Varnished wood from a Poly Haven texture set, box-mapped in world space so std builders
// (rounded boxes, cylinders) need no UV work. Grain (image v) runs along world X, or along Z
// with grain_along_z. The normal map frame is analytic (no ray differentials needed), so
// bounce rays see the same grain as camera rays.
import vork;
import std.texture;

struct Inputs {
    Image color;
    Image roughness;
    Image normal;
    float tile = 1.83;                       // metres covered by one texture repeat
    float2 offset = float2(0.0, 0.0);        // metres, shifts the pattern
    bool grain_along_z = false;
    float3 tint = float3(1.0, 1.0, 1.0);
    float roughness_scale = 0.8;
    float normal_strength = 1.0;
    float coat_weight = 0.55;                // varnish
    float coat_roughness = 0.14;
};

Closure surface(ShadingContext ctx, Inputs i) {
    float3 p = ctx.POSITION;
    float3 n = abs(ctx.true_normal);
    // Unit world directions of increasing u and v.
    float3 tu, tv;
    if (n.y >= n.x && n.y >= n.z) {
        tu = i.grain_along_z ? float3(1, 0, 0) : float3(0, 0, 1);
        tv = i.grain_along_z ? float3(0, 0, 1) : float3(1, 0, 0);
    } else if (n.z >= n.x) {
        tu = float3(0, 1, 0);
        tv = float3(1, 0, 0);
    } else {
        tu = float3(0, 1, 0);
        tv = float3(0, 0, 1);
    }
    float inv = 1.0 / i.tile;
    float2 uv = float2(dot(p, tu), dot(p, tv)) * inv + i.offset * inv;
    float2 dx = float2(dot(ctx.position_dx, tu), dot(ctx.position_dx, tv)) * inv;
    float2 dy = float2(dot(ctx.position_dy, tu), dot(ctx.position_dy, tv)) * inv;
    TextureFootprint f = texture_footprint(uv, dx, dy, ctx);

    float3 col = texture_sample(i.color, f, ctx).rgb * i.tint;
    float r = texture_sample(i.roughness, f, ctx).r;
    float3 l = texture_sample(i.normal, f, ctx).xyz * 2.0 - 1.0;
    l.xy *= i.normal_strength;
    float3 N = ctx.NORMAL;
    float3 T = tu - N * dot(N, tu);
    float3 B = tv - N * dot(N, tv);

    Closure c = {};
    c.base_color = col;
    c.specular_roughness = saturate(r * i.roughness_scale);
    c.coat_weight = i.coat_weight;
    c.coat_roughness = i.coat_roughness;
    c.coat_ior = 1.5;
    if (dot(T, T) > 1e-8 && dot(B, B) > 1e-8) {
        float3 wn = normalize(T) * l.x + normalize(B) * l.y + N * max(l.z, 0.05);
        float len2 = dot(wn, wn);
        if (len2 > 1e-12 && !any(isnan(wn)))
            c.geometry_normal = wn * rsqrt(len2);
    }
    return c;
}
