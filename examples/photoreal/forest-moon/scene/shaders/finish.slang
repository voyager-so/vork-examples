// What the camera body adds: a little corner fall-off, the grain of a small sensor pushed
// in dim light, and a trace of lateral colour toward the corners. Scene-linear, before the
// view transform.
import vork;
import gm_noise;

struct Inputs {
    Image source;
    float vignette = 0.28;
    float grain = 0.022;
    float fringe = 0.0006;
};

float4 composite(CompositeContext ctx, Inputs i) {
    float2 c = ctx.uv - 0.5;
    float aspect = ctx.size.x / ctx.size.y;
    float r2 = c.x * c.x + (c.y / aspect) * (c.y / aspect) * aspect * aspect;
    float2 shift = c * r2 * i.fringe * 4.0;
    float3 col;
    col.r = compositor_sample(i.source, ctx.uv + shift).r;
    col.g = compositor_sample(i.source, ctx.uv).g;
    col.b = compositor_sample(i.source, ctx.uv - shift).b;
    float fall = 1.0 / pow(1.0 + r2 * 1.6, 2.0);                 // cos^4-like
    col *= lerp(1.0, fall, i.vignette * 2.2);
    uint2 px = uint2(ctx.uv * ctx.size);
    float n1 = gm_rand3(int3(int(px.x), int(px.y), int(ctx.frame)), 11u);
    float n2 = gm_rand3(int3(int(px.x), int(px.y), int(ctx.frame)), 12u);
    float g = (n1 + n2 - 1.0);                                   // triangular, zero mean
    float lum = dot(col, float3(0.2126, 0.7152, 0.0722));
    col += g * i.grain * (0.04 + sqrt(max(lum, 0.0)) * 0.55);     // shot noise grows with the root of the signal
    return float4(max(col, float3(0.0)), 1.0);
}
