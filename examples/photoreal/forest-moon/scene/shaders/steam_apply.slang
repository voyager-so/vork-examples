// Pass 2: lay the half-size steam over the path-traced picture. Each pixel takes the steam
// of the neighbouring half-size texels whose depth is like its own, so steam behind a
// stalk does not smear across the stalk's edge.
import vork;

struct Inputs {
    Image beauty;
    Image depth;
    Image steam;
};

float4 composite(CompositeContext ctx, Inputs i) {
    float4 base = compositor_sample(i.beauty, ctx.uv);
    float d = compositor_sample(i.depth, ctx.uv).x;
    float2 hs = compositor_size(i.steam);
    float2 fs = compositor_size(i.depth);
    float2 hp = ctx.uv * hs - 0.5;
    int2 h0 = int2(floor(hp));
    float2 fr = hp - floor(hp);
    float4 acc = float4(0.0);
    float wsum = 0.0;
    for (int j = -1; j <= 2; j++) for (int k = -1; k <= 2; k++) {
        int2 q = h0 + int2(k, j);
        float2 quv = (float2(q) + 0.5) / hs;
        float dq = compositor_load(i.depth, int2(quv * fs)).x;
        float2 off = float2(float(k), float(j)) - fr;
        float w = exp(-dot(off, off) * 0.9) * exp(-abs(dq - d) / (0.06 * d + 0.05));
        acc += compositor_load(i.steam, q) * w;
        wsum += w;
    }
    float4 st = wsum > 1e-5 ? acc / wsum : float4(0.0, 0.0, 0.0, 1.0);
    return float4(base.rgb * st.a + st.rgb, base.a);
}
