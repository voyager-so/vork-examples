import vork;
struct Inputs {
    Image source;
    float vignette = 0.32;
    float fringe = 0.6;
    float grain = 0.004;
};
float hash(float2 p) { return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453); }
float4 composite(CompositeContext c, Inputs i) {
    float2 d = c.uv - 0.5;
    float r = length(d * float2(1.0, 0.5625)) / 0.5737;
    float2 dir = normalize(d + 1e-6);
    float k = i.fringe * r * r;
    int2 px = int2(c.uv * c.size);
    float4 g = compositor_load(i.source, px);
    float rr = compositor_load(i.source, int2(c.uv * c.size + dir * k)).r;
    float bb = compositor_load(i.source, int2(c.uv * c.size - dir * k)).b;
    float3 rgb = float3(rr, g.g, bb);
    rgb *= 1.0 - i.vignette * smoothstep(0.35, 1.05, r);
    float l = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    float n = hash(float2(px) + c.time * 37.0) + hash(float2(px) + 17.0 + c.time * 11.0) - 1.0;
    rgb *= 1.0 + n * i.grain * 4.0 / (0.25 + sqrt(max(l, 1e-4)));
    return float4(max(rgb, 0.0), g.a);
}
