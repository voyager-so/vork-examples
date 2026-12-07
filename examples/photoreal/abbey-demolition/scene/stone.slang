import vork;

public struct Inputs {
    public Image albedo;
    public Image albedo2;
    public Image rough;
    public Image normal;
    public float3 half;
    public float moss;
    public float seed;
};

uint hash(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
float rnd(uint h, uint s) { return float((h >> s) & 255u) / 255.0; }
float h3(int3 c) { return float(hash(uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u) & 65535u) / 65535.0; }
float vnoise(float3 p)
{
    float3 f = floor(p); float3 t = p - f; t = t * t * (3.0 - 2.0 * t);
    int3 c = int3(f);
    float a = lerp(lerp(lerp(h3(c), h3(c + int3(1, 0, 0)), t.x), lerp(h3(c + int3(0, 1, 0)), h3(c + int3(1, 1, 0)), t.x), t.y),
                   lerp(lerp(h3(c + int3(0, 0, 1)), h3(c + int3(1, 0, 1)), t.x), lerp(h3(c + int3(0, 1, 1)), h3(c + int3(1, 1, 1)), t.x), t.y), t.z);
    return a;
}
float fbm(float3 p) { return 0.55 * vnoise(p) + 0.28 * vnoise(p * 2.3 + 7.1) + 0.17 * vnoise(p * 5.1 + 3.3); }

public Closure surface(ShadingContext ctx, Inputs inputs)
{
    uint h = hash(ctx.instance_index * 2654435761u + 7919u * uint(inputs.seed) + 131u * ctx.object_id);
    float3 p = world_to_object(ctx, ctx.POSITION);
    float3 nl = world_normal_to_object(ctx, ctx.true_normal);
    float3 n = abs(nl);
    int axis = n.x > n.y && n.x > n.z ? 0 : (n.y > n.z ? 1 : 2);
    float2 uv = axis == 0 ? p.zy : (axis == 1 ? p.xz : p.xy);
    float2 off = float2(rnd(h, 0u), rnd(h, 8u)) * 7.0;
    float3 a = sample(inputs.albedo, uv * 0.55 + off, ctx).rgb;
    float3 b = sample(inputs.albedo2, uv * 0.42 + off.yx, ctx).rgb;
    float r = sample(inputs.rough, uv * 0.55 + off, ctx).r;

    // the quarried block: grey scan warmed toward buff limestone, a share of ochre beds
    float warm = rnd(h, 16u);
    float3 stone = lerp(a * float3(0.86, 0.80, 0.70), b * float3(0.56, 0.53, 0.50), 0.12 + 0.38 * warm * warm);
    float tone = 0.72 + 0.34 * rnd(h, 4u);
    if (rnd(h, 20u) < 0.04) tone *= 0.78;
    stone *= tone * lerp(float3(0.97, 0.99, 1.04), float3(1.06, 1.0, 0.91), rnd(h, 12u));
    float pore = saturate((0.50 - a.g) * 3.0);

    // where this point was while the wall stood
    // per-stone rows bound on the material: wall position (xyz) + bitmask of faces open to the air, rest orientation
    float4 wp = wpos_load(ctx.instance_index);
    float4 q = wrot_load(ctx.instance_index);
    float3 pw = wp.xyz + p + 2.0 * cross(q.xyz, cross(q.xyz, p) + q.w * p);
    int face = axis * 2 + ((axis == 0 ? p.x : (axis == 1 ? p.y : p.z)) < 0.0 ? 1 : 0);   // which side of the block we are on
    uint bits = uint(wp.w + 0.5);
    bool open_face = ((bits >> uint(face)) & 1u) != 0u;
    bool old_rubble = (bits & 64u) != 0u;        // lay in the grass before the film started

    float3 col;
    float rough = saturate(0.74 + 0.24 * r);
    if (open_face) {
        // centuries of weather, continuous across the joints: broad stains, rain streaks, damp at the foot
        float stain = fbm(pw * float3(0.33, 0.21, 0.33));
        float streak = fbm(float3(pw.x * 2.6 + pw.z * 2.6, pw.y * 0.16, 1.7));
        float grime = saturate(1.55 * stain + 1.0 * streak - 0.72);
        float damp = saturate(1.0 - pw.y / 2.2) * (0.45 + 0.55 * fbm(pw * float3(0.9, 0.5, 0.9) + 11.0));
        float high = saturate((pw.y - 9.0) / 14.0);                      // wind-scoured and sooty toward the top
        col = stone * (1.0 - 0.30 * pore);
        col *= lerp(1.0, 0.36, grime) * (1.0 - 0.30 * high);
        // black crust where water runs: thin dark streaks keyed to the wall, not the block
        float crust = saturate(fbm(float3(pw.x * 4.1 - pw.z * 4.1, pw.y * 0.09, 9.2)) * 3.0 - 1.75) * saturate(fbm(pw * 0.45 + 40.0) * 2.0 - 0.5);
        col *= 1.0 - 0.62 * crust;
        col = lerp(col, col * float3(0.70, 0.66, 0.60), saturate(grime * 1.4 - 0.3));
        float lich = saturate(fbm(pw * 1.7 + 31.0) * 2.4 - 1.25) * (0.35 + 0.65 * saturate(nl.y + 0.6));
        col = lerp(col, float3(0.42, 0.43, 0.30) * (0.5 + a.g), lich * 0.45);       // pale lichen
        float mossy = saturate(damp * 1.3 + inputs.moss * 0.25 - 0.35) * saturate(fbm(pw * 2.9 + 5.0) * 2.2 - 0.6);
        col = lerp(col, float3(0.105, 0.135, 0.055) * (0.6 + 0.9 * a.g), mossy * 0.75);
        col *= 1.0 - 0.35 * damp;
        // pointing: recessed lime mortar along the arrises of the face
        float3 d = max(inputs.half - abs(p), 0.0);
        float lo = min(d.x, min(d.y, d.z));
        float mid = d.x + d.y + d.z - lo - max(d.x, max(d.y, d.z));
        float ragged = 0.008 + 0.005 * sin(uv.x * 37.0 + off.x * 20.0) * sin(uv.y * 29.0 + off.y * 13.0) + 0.012 * (a.g - 0.45);
        float lime = 1.0 - smoothstep(ragged * 0.5, ragged * 1.5 + 0.003, mid);
        float3 mortar = float3(0.34, 0.325, 0.29) * (0.55 + 0.9 * a.g) * lerp(1.0, 0.6, grime);
        col = lerp(col, mortar, lime * 0.7);
    } else {
        // a bedded face: clean pale stone under a torn skin of lime mortar
        float skin = fbm(float3(uv * 9.0 + off * 3.0, 0.3)) + 0.5 * (a.g - 0.45);
        float lime = smoothstep(0.38, 0.55, skin);
        float3 mortar = float3(0.20, 0.19, 0.17) * (0.6 + 0.8 * a.g);
        col = lerp(stone * 0.44, mortar, lime * 0.6);
        col *= 0.82 + 0.3 * fbm(float3(uv * 2.3 + off, 1.9));          // uneven, dusty break
        rough = saturate(rough + 0.08 * lime);
    }
    if (old_rubble) {
        float g = fbm(float3(uv * 3.1 + off * 5.0, 4.4));
        col = lerp(col * 0.55, float3(0.085, 0.115, 0.045) * (0.6 + 0.9 * a.g), saturate(g * 2.2 - 0.55) * 0.85);
    }
    // scanned relief, triplanar: tangent frame from the block's own axes
    float3 tn = sample(inputs.normal, uv * 0.55 + off, ctx).rgb * 2.0 - 1.0;
    float3 T = axis == 0 ? float3(0, 0, 1) : float3(1, 0, 0);
    float3 B = axis == 1 ? float3(0, 0, 1) : float3(0, 1, 0);
    float3 ns = world_normal_to_object(ctx, ctx.NORMAL);
    float3 no = normalize(ns + 0.9 * (tn.x * T + tn.y * B));
    Closure c;
    c.geometry_normal = object_normal_to_world(ctx, no);
    c.base_color = col;
    c.specular_weight = 0.28;
    c.specular_roughness = rough;
    return c;
}
