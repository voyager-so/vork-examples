import vork;
struct Inputs { Image source; Image depth; float saturation = 1.0; float vignette = 0.25; float grain = 0.012; float ca = 0.6; float haze = 0.3; float haze_dist = 110.0; float3 haze_col = float3(0.55, 0.30, 0.22); };
float hash(float2 p) { return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453); }
float4 composite(CompositeContext c, Inputs i) {
    int2 px = int2(c.uv * c.size);
    float2 d = (c.uv - 0.5);
    int2 off = int2(round(d * i.ca * 2.0));
    float4 col = compositor_load(i.source, px);
    col.r = compositor_load(i.source, clamp(px + off, int2(0, 0), int2(c.size) - 1)).r;
    col.b = compositor_load(i.source, clamp(px - off, int2(0, 0), int2(c.size) - 1)).b;
    float z = compositor_load(i.depth, px).x;
    if (z < 1e9) { float k = i.haze * (1.0 - exp(-z / i.haze_dist)); col.rgb = lerp(col.rgb, i.haze_col, k); }
    float l = dot(col.rgb, float3(0.2126, 0.7152, 0.0722));
    float3 rgb = max(lerp(float3(l), col.rgb, i.saturation), 0.0);
    rgb *= 1.0 - i.vignette * smoothstep(0.2, 0.8, length(d * float2(1.0, 0.75)));
    float g = hash(float2(px)) + hash(float2(px) + 17.0) - 1.0;
    rgb *= 1.0 + g * i.grain * 4.0 / (0.25 + sqrt(max(l, 1e-4)));
    return float4(rgb, col.a);
}
