import vork;

// Producer-scene stand-in for stone.slang (same inputs, no per-stone buffers). The playback scene swaps in the real one.
public struct Inputs {
    public Image albedo;
    public Image albedo2;
    public Image rough;
    public Image normal;
    public float3 half;
    public float moss;
    public float seed;
};

public Closure surface(ShadingContext ctx, Inputs inputs)
{
    float3 p = world_to_object(ctx, ctx.POSITION);
    Closure c;
    c.base_color = sample(inputs.albedo, p.xy * 0.55 + p.z, ctx).rgb * float3(0.86, 0.80, 0.70);
    c.specular_roughness = 0.85;
    return c;
}
