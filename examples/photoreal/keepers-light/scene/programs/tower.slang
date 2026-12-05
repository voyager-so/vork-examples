// The lighthouse tower: whitewash with two red bands, streaked by rain and salt.
import vork;
import common;

struct Inputs
{
    float3 white = float3(0.62, 0.61, 0.58);
    float3 red = float3(0.30, 0.025, 0.02);
    float4 bands = float4(14.0, 17.5, 22.5, 26.0);   // world-y ranges of the two red bands
};

Closure surface(ShadingContext ctx, Inputs inputs)
{
    float3 p = ctx.POSITION;
    float y = p.y;
    float red = (step(inputs.bands.x, y) - step(inputs.bands.y, y)) + (step(inputs.bands.z, y) - step(inputs.bands.w, y));
    float3 l = world_to_object(ctx, p);
    float streak = fbm2(float2(atan2(l.z, l.x) * 40.0, y * 0.25), 13u, 4);
    float dirt = smoothstep(0.45, 0.8, streak) * 0.45;
    Closure c = {};
    c.base_color = lerp(inputs.white, inputs.red, red) * (1.0 - dirt);
    c.specular_roughness = 0.35;
    c.coat_weight = 0.6;
    c.coat_roughness = 0.1;
    return c;
}
