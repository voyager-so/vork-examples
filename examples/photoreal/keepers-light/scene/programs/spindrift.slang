// Spindrift: spray torn off the wave crests by the gale. Every point re-fires with its own period; at each
// firing it looks at the sea under its rest position (the same wave function as the surface) and only flies
// if a high crest is there, then streams downwind and falls. A pure function of time.
import vork;
import common;
import waves;

struct Inputs
{
    Attribute<float2> phase;          // (phase 0..1, period seconds)
    float3 wind = float3(-11.0, 0.0, -3.0);
    float lift = 2.2;                 // initial upward speed, m/s
    float life = 1.4;
    float crest = 3.8;                // minimum sea height to tear spray off, metres
};

float3 displace(DisplacementContext ctx, Inputs inputs)
{
    float2 ph = read_attribute(inputs.phase, ctx);
    float period = ph.y;
    float tt = ctx.time + ph.x * period;
    float k = floor(tt / period);
    float age = tt - k * period;
    float te = ctx.time - age;
    float2 x0 = ctx.POSITION.xz;
    float3 s = ocean_point(x0, te, 0.5);
    if (age > inputs.life || s.y < inputs.crest)
        return float3(0.0, -500.0, 0.0);
    float3 p = s - ctx.POSITION;
    float drag = 1.6;
    float e = (1.0 - exp(-drag * age)) / drag;
    p += inputs.wind * (age - e) * 0.9 + float3(0.0, inputs.lift * e - 3.0 * age * age, 0.0);
    return p;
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
    c.geometry_opacity = 0.3;
    return c;
}
