import vork;
// Foam-clump foliage of a model tree: per-tree tint, speckled light and dark fibres, a rough flocked surface.
struct Inputs {
    Attribute<float3> tint;
    float real_per_model = 87.0;
};
float hash2(float2 p) {
    float3 q = frac(float3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return frac((q.x + q.y) * q.z);
}
Closure surface(ShadingContext ctx, Inputs i) {
    float3 col = read_attribute(i.tint, ctx).value;
    float3 P = ctx.POSITION * i.real_per_model;
    float3 N = ctx.NORMAL;
    float2 c = floor(P.xz * 7.0) + floor(P.y * 7.0) * 13.0;
    float h = hash2(c);
    col *= 0.6 + 0.65 * h;
    col *= lerp(0.75, 1.15, saturate(N.y * 0.5 + 0.5));          // sun-bleached tops, darker undersides
    float3 bump = (float3(hash2(c + 1.0), hash2(c + 4.0), hash2(c + 2.0)) - 0.5) * 1.6;
    Closure cl = {};
    cl.base_color = saturate(col);
    cl.specular_roughness = 0.8;
    cl.specular_weight = 0.2;
    cl.fuzz_weight = 0.15;
    cl.fuzz_color = col * 1.25 + 0.05;
    cl.fuzz_roughness = 0.8;
    cl.geometry_normal = normalize(N + bump - N * dot(bump, N));
    return cl;
}
