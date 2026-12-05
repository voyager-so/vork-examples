// Spray thrown up when a wave bursts on the rock. Each point belongs to one burst (`launch.w` is its launch
// time); it flies from its rest position with velocity `launch.xyz` under gravity, air drag and the gale,
// then is hidden. A pure function of time.
import vork;
import common;

struct Inputs
{
    Attribute<float4> launch;
    float3 wind = float3(-9.0, 0.0, -2.5);   // m/s
    float drag = 0.9;                        // 1/s
    float life = 3.2;
    float sea = -1.0;                        // hide below this height (world, metres)
};

float3 displace(DisplacementContext ctx, Inputs inputs)
{
    float4 l = read_attribute(inputs.launch, ctx);
    float a = ctx.time - l.w;
    if (a < 0.0 || a > inputs.life)
        return float3(0.0, -500.0, 0.0);
    float k = inputs.drag;
    float e = (1.0 - exp(-k * a)) / k;
    // velocity relaxes toward the wind; gravity on top (terminal fall ~ g/k)
    float3 off = l.xyz * e + inputs.wind * (a - e);
    off.y -= 9.81 / k * (a - e);
    if (ctx.POSITION.y + off.y < inputs.sea)
        return float3(0.0, -500.0, 0.0);
    return off;
}

Closure surface(ShadingContext ctx, Inputs inputs)
{
    Closure c = {};
    c.base_color = float3(0.85, 0.88, 0.9);
    c.specular_ior = 1.333;
    c.specular_roughness = 0.4;
    c.subsurface_weight = 0.7;
    c.subsurface_color = float3(0.9, 0.93, 0.95);
    c.subsurface_scatter_anisotropy = 0.7;
    c.geometry_thin_walled = true;
    c.geometry_opacity = 0.35;
    return c;
}
