// Matte painted plaster: low-frequency mottling and a fine trowel/roller bump in world space.
import vork;
import std.vector;

struct Inputs {
    float3 color = float3(0.74, 0.70, 0.64);
    float variation = 0.05;
    float roughness = 0.9;
    float bump_height = 2.5e-4;   // metres
};

uint pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
float h01(int3 k, uint salt) {
    return float(pcg(uint(k.x) ^ pcg(uint(k.y) ^ pcg(uint(k.z) ^ salt))) & 0xffffffu) / 16777216.0;
}
float vnoise3(float3 p, uint salt) {
    float3 c = floor(p);
    float3 f = p - c;
    int3 k = int3(c);
    float3 s = f * f * (3.0 - 2.0 * f);
    float a = lerp(lerp(h01(k, salt), h01(k + int3(1, 0, 0), salt), s.x),
                   lerp(h01(k + int3(0, 1, 0), salt), h01(k + int3(1, 1, 0), salt), s.x), s.y);
    float b = lerp(lerp(h01(k + int3(0, 0, 1), salt), h01(k + int3(1, 0, 1), salt), s.x),
                   lerp(h01(k + int3(0, 1, 1), salt), h01(k + int3(1, 1, 1), salt), s.x), s.y);
    return lerp(a, b, s.z);
}

struct PlasterHeight : BumpHeight {
    float3 p, px, py;
    float evaluate(float2 o) {
        float3 q = p + px * o.x + py * o.y;
        return 0.6 * vnoise3(q * 260.0, 7u) + 0.4 * vnoise3(q * 700.0, 9u);
    }
};

Closure surface(ShadingContext ctx, Inputs i) {
    float3 p = ctx.POSITION;
    float m = 0.6 * vnoise3(p * 3.0, 1u) + 0.4 * vnoise3(p * 11.0, 3u);
    Closure c = {};
    c.base_color = i.color * (1.0 + i.variation * (m - 0.5) * 2.0);
    c.specular_roughness = i.roughness;
    c.specular_weight = 0.4;
    PlasterHeight h;
    h.p = p;
    h.px = ctx.position_dx;
    h.py = ctx.position_dy;
    if (any(h.px != float3(0.0)) || any(h.py != float3(0.0)))
        c.geometry_normal = bump(h, ctx.NORMAL, ctx.position_dx, ctx.position_dy, 1.0, i.bump_height, 1.0);
    return c;
}
