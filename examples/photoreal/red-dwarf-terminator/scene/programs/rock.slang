// Scanned rock, taken toward basalt and then lived on (see tn_stone_life).
import vork;
import std.texture;
import tn_common;

struct Inputs {
    Image diff; Image nor; Image arm;
    float3 tint = float3(0.5, 0.5, 0.52);
    float desaturate = 0.8;
    float crust = 1.0;
    float cold_from = 70.0;      // world x where rime ends
    float cold_to = 16.0;        // world x where rime is full
    float rime = 1.0;
};

Closure surface(ShadingContext ctx, Inputs i) {
    TextureFootprint f = texture_footprint(ctx.TEXCOORD_0, ctx.duv_dx[0], ctx.duv_dy[0], ctx);
    float3 c = texture_sample(i.diff, f, ctx).rgb;
    float r = texture_sample(i.arm, f, ctx).g;
    float2 variance;
    float3 N = texture_normal(i.nor, f, ctx, float3(1.3, 1.3, 1.0), false, variance);
    float3 G = normalize(ctx.NORMAL);
    float3 P = ctx.POSITION;

    // keep the scan's own light and dark (its fractures, its weathering rind), lose its hue
    float l = tn_luma(c);
    float3 color = tn_desaturate(c, i.desaturate) * i.tint * (0.55 + 1.6 * l);
    color *= 0.75 + 0.5 * tn_fbm(P * 0.6, 3);
    // iron in the rind: brown where the scan is pale
    color = lerp(color, color * float3(1.25, 0.95, 0.75), smoothstep(0.25, 0.6, l) * 0.6);

    StoneLife s = tn_stone_life(color, r, P, N, G, i.crust, i.cold_from, i.cold_to, i.rime);
    Closure m = {};
    m.base_color = saturate(s.color);
    m.specular_roughness = clamp(s.rough, 0.1, 1.0);
    m.geometry_normal = N;
    return m;
}
