// Meltwater: a thin sheet at the water table. Shallow water shows its bed; deeper water carries
// rock flour and goes milky. Ripples run with the current toward the star (+X).
import vork;
import tn_common;

struct Inputs {
    Attribute<float4> info;        // depth (m), spare
    float speed = 0.35;            // m/s at depth
    float3 flour = float3(0.085, 0.092, 0.095);
};

float2 ripple_slope(float2 p) {
    float2 cell = floor(p);
    float2 f = frac(p);
    float2 t = f * f * f * (f * (6 * f - 15) + 10);
    float2 d = 30 * f * f * (1 - f) * (1 - f);
    float a = tn_unit(tn_hash(uint(int(cell.x)), uint(int(cell.y)), 5u));
    float b = tn_unit(tn_hash(uint(int(cell.x) + 1), uint(int(cell.y)), 5u));
    float c = tn_unit(tn_hash(uint(int(cell.x)), uint(int(cell.y) + 1), 5u));
    float e = tn_unit(tn_hash(uint(int(cell.x) + 1), uint(int(cell.y) + 1), 5u));
    return float2(lerp(b - a, e - c, t.y) * d.x, lerp(c - a, e - b, t.x) * d.y);
}

float2 band(float2 p, float2 dx, float2 dy, float2 scale, float amplitude, inout float unresolved) {
    float footprint = max(length(dx * scale), length(dy * scale));
    float visible = 1.0 - smoothstep(0.3, 1.2, footprint);
    unresolved += (1.0 - visible) * amplitude * (scale.x + scale.y) * 0.5;
    return visible * amplitude * scale * ripple_slope(p * scale);
}

Closure surface(ShadingContext ctx, Inputs i) {
    float depth = read_attribute(i.info, ctx).value.x;
    float3 P = ctx.POSITION;
    float2 p = P.xz; float2 dx = ctx.position_dx.xz; float2 dy = ctx.position_dy.xz;
    float t = ctx.time;
    float flow = i.speed * saturate(depth / 0.25);
    float strength = smoothstep(0.0, 0.12, depth);
    float unresolved = 0.0;
    float2 g = band(p - float2(flow * t, 0.0), dx, dy, float2(3.0, 7.0), 0.0026, unresolved);
    g += band(p - float2(1.6 * flow * t, 0.05 * t), dx, dy, float2(11.0, 19.0), 0.0012, unresolved);
    g += band(p - float2(0.7 * flow * t, -0.03 * t), dx, dy, float2(37.0, 53.0), 0.0005, unresolved);
    g += band(p - float2(0.2 * t, 0.11 * t), dx, dy, float2(0.9, 1.7), 0.006, unresolved) * 0.6;   // wind cat's-paws
    g *= strength;

    Closure m = {};
    float turbid = 1.0 - exp(-max(depth, 0.0) / 0.22);
    m.base_color = i.flour;
    m.base_weight = 1.0;
    m.transmission_weight = 1.0 - 0.93 * turbid;
    m.transmission_color = float3(0.80, 0.86, 0.84);
    m.geometry_thin_walled = true;
    m.specular_ior = 1.333;
    m.specular_roughness = 0.02 + min(0.08, unresolved * 0.25 * strength);
    m.geometry_normal = normalize(float3(-g.x, 1.0, -g.y));
    return m;
}
