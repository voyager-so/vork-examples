// Living tissue of the terminator flora. Under a star this red and this dim a leaf keeps
// everything it can catch: the faces are near-black with a waxy sheen, and what little leaks
// through a thin blade leaves deep red. Dead tissue bleaches to straw. The night-wind side
// carries rime wherever the star never warms it.
// Vertex attribute a = (dead, thick, edge, random); instance attribute inst = (health, hue, spare, random).
import vork;
import std.vector;
import tn_common;

struct Inputs {
    Attribute<float4> a;
    Attribute<float4> inst;
    float3 pigment = float3(0.012, 0.011, 0.040);
    float3 young = float3(0.055, 0.016, 0.10);
    float3 glow = float3(0.20, 0.010, 0.040);
    float3 dry = float3(0.095, 0.082, 0.072);
    float gloss = 0.30;
    float vein = 1.0;
    float cold_from = 70.0;
    float cold_to = 16.0;
    float rime = 1.0;
    float decay = 1.0;           // how far dead tissue is eaten into holes
};

float relief(float2 uv, float rnd, float vein) {
    float rib = pow(abs(cos(PI * uv.x)), 10.0);
    float cross_veins = tn_noise(float3(uv.x * 2.0, uv.y * 46.0, rnd * 9.0));
    float wrinkle = tn_fbm(float3(uv * float2(11.0, 23.0), rnd * 40.0), 3);
    return vein * (0.0009 * rib + 0.00025 * cross_veins) + 0.0006 * wrinkle;
}

Closure surface(ShadingContext ctx, Inputs i) {
    float4 A = read_attribute(i.a, ctx).value;
    float4 I = read_attribute(i.inst, ctx).value;
    float3 P = ctx.POSITION;
    float3 N = normalize(ctx.NORMAL);
    float2 uv = ctx.TEXCOORD_0;
    float rnd = frac(A.w * 7.31 + I.w * 3.17);
    float n1 = tn_fbm(float3(uv * float2(3.0, 9.0), rnd * 40.0), 3);
    float n2 = tn_fbm(P * 160.0, 3);
    float n3 = tn_fbm(P * 31.0 + rnd * 17.0, 3);

    // health: an ailing plant dies from the edges and in blotches
    float ail = 1.0 - saturate(I.x);
    float dead = saturate(A.x + ail * (0.35 + 1.3 * A.z + 1.2 * (n3 - 0.45)));
    dead = smoothstep(0.25, 0.75, dead + 0.25 * (n1 - 0.5));

    float rib = pow(abs(cos(PI * uv.x)), 24.0) * i.vein;
    float veinlets = smoothstep(0.62, 0.7, tn_noise(float3(uv.x * 9.0, uv.y * 3.0, rnd * 9.0)) * 0.5 + 0.5 * n1) * i.vein;

    float3 live = lerp(i.pigment, i.young, saturate(A.z * (0.35 + 0.9 * I.y) + 0.25 * (n1 - 0.5)));
    live *= 0.7 + 0.6 * n2;
    live = lerp(live, live * 0.45, rib * 0.7);
    float3 dry = i.dry * (0.55 + 0.7 * n1) * lerp(float3(1.0), float3(0.72, 0.62, 0.55), n3);
    dry = lerp(dry, float3(0.035, 0.028, 0.025), smoothstep(0.62, 0.74, n3 + 0.3 * n2) * 0.8);   // rot spots
    float3 base = lerp(live, dry, dead);

    // only rims and new growth are thin enough to pass light; the body of a blade keeps what it catches
    float thin = saturate((1.0 - A.y) * 1.7 - 0.72) * (1.0 - 0.75 * rib) * (1.0 - 0.3 * veinlets);
    thin = lerp(thin, saturate(1.0 - A.y), dead);
    float3 through = lerp(i.glow * (0.7 + 0.7 * A.z + 0.5 * I.y), float3(0.30, 0.24, 0.17), dead);

    // hoar on the night-wind side: a soft bloom on rims and ribs, never a coat
    float cold = smoothstep(i.cold_from, i.cold_to, P.x) * i.rime;
    float back = smoothstep(0.1, 0.8, -N.x);
    float rime = saturate((back * 0.5 + 0.7 * A.z + 0.5 * rib) * cold * (0.35 + 0.65 * n3)) * 0.55;
    base = lerp(base, float3(0.62, 0.68, 0.78), rime);

    // tissue relief: ribs, cross veins, wrinkles (metres), from the UV footprint
    float h0 = relief(uv, rnd, i.vein);
    float3 Nb = bump(N, ctx.position_dx, ctx.position_dy, relief(uv + ctx.duv_dx[0], rnd, i.vein) - h0,
                     relief(uv + ctx.duv_dy[0], rnd, i.vein) - h0, 1.0, 1.0 + 2.0 * dead);

    // decay eats holes and frays the rim of dead tissue
    float holes = smoothstep(0.66, 0.70, tn_noise(float3(uv * float2(5.0, 9.0), rnd * 31.0)) * 0.6 + 0.4 * n3);
    float fray = smoothstep(0.55, 0.9, A.z + 0.55 * (n1 - 0.5));
    float gone = saturate(dead * 1.2 - 0.25) * max(holes, fray * 0.9) * i.decay;

    Closure m = {};
    m.geometry_opacity = gone > 0.5 ? 0.0 : 1.0;
    m.geometry_normal = Nb;
    m.base_color = saturate(base);
    m.geometry_thin_walled = true;
    m.subsurface_weight = thin * lerp(0.7, 0.75, dead) * (1.0 - 0.7 * rime);
    m.subsurface_color = saturate(through);
    m.subsurface_scatter_anisotropy = lerp(0.94, 0.6, dead);
    m.specular_roughness = lerp(i.gloss * (0.8 + 0.5 * n2), 0.78, max(dead, rime * 0.6));
    m.specular_ior = 1.45;
    m.specular_weight = lerp(1.0, 0.4, dead);
    return m;
}
