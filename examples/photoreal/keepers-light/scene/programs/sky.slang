// Storm sky: a low cloud deck, almost black, with a faint glow near the horizon. `flash` lights the cloud
// base from inside around the bolt's direction (sheet lightning) for the lightning frames.
import vork;
import common;

struct Inputs
{
    float3 base = float3(0.0045, 0.0075, 0.0150);
    float3 horizon = float3(0.0060, 0.0100, 0.0180);
    float flash = 0.0;
    float3 flash_color = float3(0.75, 0.82, 1.0);
    float3 bolt_dir = float3(0.55, 0.35, -0.76);
    float drift = 6.0;                 // cloud speed, metres per second at the deck
};

float3 environment(EnvironmentContext ctx, Inputs inputs)
{
    float3 d = normalize(ctx.direction);
    float up = max(d.y, 0.015);
    // Cloud deck at 600 m.
    float2 uv = d.xz / up * 600.0;
    uv += float2(-inputs.drift * ctx.time, 0.3 * inputs.drift * ctx.time);
    float n = fbm2(uv * 0.0018, 5u, 6);
    float bands = fbm2(uv * 0.0006 + float2(3.0, 9.0), 9u, 3);
    float cloud = smoothstep(0.3, 0.75, 0.65 * n + 0.45 * bands);
    float hor = exp(-max(d.y, 0.0) * 9.0);
    float3 c = lerp(inputs.base * 0.55, inputs.base * 1.4, cloud) + inputs.horizon * hor;
    if (d.y < 0.0)
        c = inputs.horizon * 0.6;
    if (inputs.flash > 0.0)
    {
        float3 b = normalize(inputs.bolt_dir);
        float near = pow(saturate(dot(d, b) * 0.5 + 0.5), 6.0);
        float lit = (0.25 + 0.75 * cloud) * (0.15 + 0.85 * near);
        c += inputs.flash * inputs.flash_color * lit * smoothstep(-0.05, 0.08, d.y);
    }
    return c;
}
