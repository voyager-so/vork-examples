// Wet black rock: dark basalt, green-black weed near the waterline, a film of water everywhere.
import vork;
import common;

struct Inputs
{
    float3 stone = float3(0.045, 0.043, 0.040);
    float3 weed = float3(0.012, 0.018, 0.010);
    float weed_top = 2.2;            // world height of the weed line
    float wet = 1.0;
};

Closure surface(ShadingContext ctx, Inputs inputs)
{
    float3 p = ctx.POSITION;
    float grain = fbm3(p * 1.7, 3u, 5);
    float blot = fbm3(p * 0.25, 7u, 3);
    Closure c = {};
    float3 col = inputs.stone * (0.55 + 0.9 * grain) * (0.7 + 0.6 * blot);
    float weed = smoothstep(inputs.weed_top + 0.8 * (blot - 0.5) * 3.0, inputs.weed_top - 1.5, p.y);
    col = lerp(col, inputs.weed * (0.6 + 0.8 * grain), weed);
    c.base_color = col;
    c.specular_roughness = lerp(0.55, 0.18, inputs.wet * smoothstep(0.35, 0.6, grain + 0.2 * weed));
    c.coat_weight = inputs.wet * 0.8;
    c.coat_roughness = 0.05 + 0.25 * grain;
    c.coat_ior = 1.333;
    return c;
}
