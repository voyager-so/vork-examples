import std.grid;

struct Inputs {
    FloatGrid density;
    float extinction = 0.14;       // per metre per unit density
    float cap = 3.0;
};

// Domain-warped sines: smooth, bounded, cheap; gives the cloud lobes and torn edges the 0.75 m grid cannot hold.
float billow(float3 p)
{
    float a = sin(p.x * 1.1 + 1.7 * sin(p.z * 0.7 + p.y * 0.9)) * cos(p.y * 1.3 + 1.3 * sin(p.x * 0.8 - p.z * 0.4));
    float b = sin(p.z * 1.2 + 1.5 * sin(p.y * 0.6 + p.x * 0.5)) * cos(p.x * 0.9 - p.y * 0.7 + 1.1 * sin(p.z * 0.9));
    return 0.5 + 0.25 * (a + b);
}

MediumCoefficients medium(MediumContext ctx, Inputs i)
{
    float d = max(sample_grid(i.density, ctx.position), 0.);
    float3 w = ctx.world_position;
    float t = ctx.time;
    float n = 0.50 * billow(w * 0.42 + float3(0.10 * t, -0.16 * t, 0.05 * t))
            + 0.32 * billow(w * 1.35 + float3(-0.21 * t, -0.3 * t, 0.17 * t) + 9.0)
            + 0.18 * billow(w * 3.7 + float3(0.4 * t, -0.5 * t, -0.3 * t) + 21.0);
    // thin cloud is eaten into wisps, thick cloud keeps its body
    d = max(d * (0.25 + 1.6 * n) - 0.16 * (1.0 - n), 0.);
    // no hard wall where the simulated box ends
    float3 e = 1.0 - abs(ctx.position);
    d *= smoothstep(0.0, 0.32, min(e.x, e.z)) * saturate(e.y * 3.0 + (ctx.position.y < 0.0 ? 1.0 : 0.0));
    d = min(d, i.cap);
    MediumCoefficients m = {};
    m.scattering = float3(0.87, 0.81, 0.71) * (i.extinction * d);
    m.absorption = float3(0.09, 0.12, 0.17) * (i.extinction * d);
    m.anisotropy = 0.35;
    return m;
}
