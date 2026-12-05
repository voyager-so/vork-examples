// Spindrift mist: spray torn off the crests and carried low over the sea in streaks along the wind. Densest
// just above the swell (the longest waves of the same wave set), thinning upward over a metre or two.
import vork;
import common;
import wavetable;

struct Inputs
{
    float density = 0.015;          // per metre, just above the water
    float height = 1.3;             // e-folding height above the swell, metres
    float2 wind = float2(-0.952, -0.305);
    float speed = 12.0;             // streak drift, m/s
    float anisotropy = 0.7;         // large droplets scatter forward
};

float swell(float2 x, float t)
{
    float h = 0.0;
    for (uint i = 0u; i < 6u; i++)
    {
        float4 w = WAVE_A[i];
        float th = w.z * (w.x * x.x + w.y * x.y) - sqrt(9.81 * w.z) * t + WAVE_B[i].x;
        h += w.w * cos(th);
    }
    return h;
}

MediumCoefficients medium(MediumContext ctx, Inputs inputs)
{
    MediumCoefficients m = {};
    float3 p = ctx.world_position;
    float above = p.y - swell(p.xz, ctx.time);
    if (above < -0.5)
        return m;
    float2 side = float2(-inputs.wind.y, inputs.wind.x);
    float2 q = p.xz - inputs.wind * inputs.speed * ctx.time;
    float streak = fbm2(float2(dot(q, inputs.wind) * 0.04, dot(q, side) * 0.22), 97u, 4);
    float gust = fbm2(q * 0.012 + 5.0, 99u, 2);
    float d = inputs.density * exp(-max(above, 0.0) / inputs.height) * (0.15 + 1.6 * smoothstep(0.4, 0.75, streak) * (0.5 + gust));
    m.scattering = float3(d, d, d);
    m.absorption = float3(d, d, d) * 0.03;
    m.anisotropy = inputs.anisotropy;
    return m;
}
