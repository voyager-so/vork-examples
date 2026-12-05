// Rain as streaks blown on the gale. Each drop is a thin crossed ribbon as long as its travel during the
// shutter (real geometry with full pixel coverage; a motion-blurred sphere would be denoised away). All
// vertices of a drop share its `seed`; the drop falls along `velocity`, wraps over `span` metres of fall and
// is re-placed by an integer hash of (seed, wrap). Time is held per output frame so the shutter does not
// stretch the streak again.
import vork;
import common;

struct Inputs
{
    Attribute<float> seed;
    float3 velocity = float3(-6.0, -9.5, -1.8);   // m/s
    float span = 36.0;                            // vertical fall before a wrap, metres
    float jitter = 3.0;                           // horizontal re-placement on wrap, metres
    float fps = 24.0;
    float opacity = 0.5;
};

float3 displace(DisplacementContext ctx, Inputs inputs)
{
    uint s = pcg(asuint(read_attribute(inputs.seed, ctx)));
    float t = floor(ctx.time * inputs.fps + 0.5) / inputs.fps;
    float vy = -inputs.velocity.y;
    float fall = vy * t + u01(s) * inputs.span;
    float k = floor(fall / inputs.span);
    float y = fall - k * inputs.span;                 // metres fallen in this wrap
    uint e = pcg(s ^ (uint(int(k)) * 2246822519u));
    float2 j = (float2(u01(e), u01(pcg(e))) - 0.5) * inputs.jitter;
    float tt = y / vy;
    return float3(j.x + inputs.velocity.x * tt, -y, j.y + inputs.velocity.z * tt);
}

Closure surface(ShadingContext ctx, Inputs inputs)
{
    Closure c = {};
    c.base_color = float3(0.25, 0.27, 0.3);
    c.specular_ior = 1.333;
    c.specular_roughness = 0.15;
    c.subsurface_weight = 0.9;
    c.subsurface_color = float3(0.9, 0.93, 0.97);
    c.subsurface_scatter_anisotropy = 0.9;
    c.geometry_thin_walled = true;
    float d = length(world_to_camera(ctx.POSITION));
    c.geometry_opacity = inputs.opacity * smoothstep(0.6, 2.5, d);
    return c;
}
