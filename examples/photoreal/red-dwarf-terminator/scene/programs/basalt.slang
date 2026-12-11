// Columnar basalt (23_basalt.py). Each column and each drum has its own tone; faces carry the
// chisel bands of the cooling front, vesicle pits, a weathering rind, pale chipped arrises and
// salt streaks run down from the cross joints. Then tn_stone_life settles on it.
// Vertex attribute a = (column random, drum random, top 0/1 (0.5 on the chamfer), shelter).
import vork;
import std.vector;
import tn_common;

struct Inputs {
    Attribute<float4> a;
    float crust = 1.0;
    float cold_from = 70.0;
    float cold_to = 16.0;
    float rime = 0.6;
};

float relief(float2 uv, float rnd) {
    float bands = tn_noise(float3(uv.x * 2.0, uv.y * 37.0, rnd * 50.0));            // chisel marks across the column
    float coarse = tn_fbm(float3(uv * float2(9.0, 9.0), rnd * 50.0), 3);
    float2 pit = tn_cells(uv * 150.0 + rnd * 20.0);
    float pits = smoothstep(0.24, 0.08, pit.x) * step(0.72, pit.y);
    return 0.0035 * bands + 0.006 * coarse - 0.004 * pits;
}

Closure surface(ShadingContext ctx, Inputs i) {
    float4 A = read_attribute(i.a, ctx).value;
    float3 P = ctx.POSITION;
    float3 G = normalize(ctx.NORMAL);
    float2 uv = ctx.TEXCOORD_0;
    float top = A.z;
    float n1 = tn_fbm(P * 3.3, 3);
    float n2 = tn_fbm(P * 29.0, 3);

    float tone = 0.028 + 0.034 * A.x + 0.016 * (A.y - 0.5);
    float3 color = tone * lerp(float3(0.95, 0.97, 1.08), float3(1.15, 1.0, 0.86), frac(A.x * 7.7));
    // weathering rind: browner and paler where exposed, darkest in the joints
    float exposed = saturate(1.0 - A.w * 0.8) * smoothstep(0.35, 0.65, n1);
    color = lerp(color, float3(0.078, 0.066, 0.056) * (0.7 + 0.6 * n2), exposed * 0.6);
    // chipped arrises show fresher, greyer stone
    float chip = smoothstep(0.3, 0.5, top) * (1.0 - smoothstep(0.5, 0.95, top));
    color = lerp(color, float3(0.16, 0.16, 0.165) * (0.7 + 0.6 * n2), chip * smoothstep(0.35, 0.6, n2 + 0.2 * n1));
    // salt run down from the joints (faces only)
    float side = 1.0 - smoothstep(0.4, 0.6, top);
    float streak = smoothstep(0.62, 0.8, tn_noise(float3(uv.x * 34.0, uv.y * 0.9, A.x * 30.0)) * 0.7 + 0.3 * n2) * side;
    color = lerp(color, float3(0.46, 0.45, 0.43), streak * 0.45 * smoothstep(0.2, 0.7, n1));
    float2 pit = tn_cells(uv * 150.0 + A.x * 20.0);
    color *= 1.0 - 0.5 * smoothstep(0.24, 0.08, pit.x) * step(0.72, pit.y) * side;
    // cross joints: every half metre or so the column has a hairline ring where a drum will part
    float ring = smoothstep(0.012, 0.0, abs(frac(uv.y * (1.6 + A.x) + A.x * 5.0) - 0.5) * 0.4);
    color *= 1.0 - 0.45 * ring * side;

    float h0 = relief(uv, A.x);
    float3 N = bump(G, ctx.position_dx, ctx.position_dy, relief(uv + ctx.duv_dx[0], A.x) - h0,
                    relief(uv + ctx.duv_dy[0], A.x) - h0, 1.0, 1.0);

    StoneLife s = tn_stone_life(color, 0.62 + 0.25 * n2, P, N, G, i.crust * (0.6 + 0.8 * (1.0 - A.w)), i.cold_from, i.cold_to, i.rime);
    Closure m = {};
    m.base_color = saturate(s.color);
    m.specular_roughness = clamp(s.rough, 0.15, 1.0);
    m.geometry_normal = N;
    return m;
}
