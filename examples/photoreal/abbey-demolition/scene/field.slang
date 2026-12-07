import vork;

public struct Inputs { public Image albedo; };

float wob(float2 p)
{
    return 0.5 + 0.25 * (sin(p.x * 1.3 + 1.9 * sin(p.y * 0.8)) * cos(p.y * 1.1 + 1.4 * sin(p.x * 0.6))
                       + sin(p.y * 0.7 - p.x * 0.5 + 1.2 * sin(p.x * 0.9 + p.y * 0.3)));
}

// A grazed meadow: three rotated scales of one grass scan, broken up by slow patches of dry and lush growth.
public Closure surface(ShadingContext ctx, Inputs inputs)
{
    float2 q = ctx.POSITION.xz;
    float2 w = q + 1.7 * float2(wob(q * 0.09), wob(q.yx * 0.11 + 3.0));          // warp so the scan never lines up
    float3 near = sample(inputs.albedo, w * 0.29, ctx).rgb;
    float3 mid = sample(inputs.albedo, float2(w.y * 0.83 + w.x * 0.55, w.y * 0.55 - w.x * 0.83) * 0.071 + 0.37, ctx).rgb;
    float3 far = sample(inputs.albedo, float2(w.x * 0.6 - w.y * 0.8, w.x * 0.8 + w.y * 0.6) * 0.0113 + 0.11, ctx).rgb;
    float3 g = near * (0.50 + 1.0 * mid.g) * (0.62 + 0.8 * far.g);
    float dry = saturate(wob(q * 0.031 + 5.0) * 1.6 - 0.45 + (mid.r - 0.3));
    float lush = saturate(wob(q * 0.017 - 2.0) * 1.8 - 0.7);
    g = lerp(g * float3(0.78, 1.0, 0.55), g * float3(1.30, 1.10, 0.62), dry * 0.6);
    g = lerp(g, g * float3(0.62, 0.92, 0.50), lush * 0.6);
    // trodden earth and stone chips close under the walls
    float2 dn = float2(max(abs(q.x + 9.0) - 19.0, 0.0), max(abs(q.y) - 4.6, 0.0));
    float worn = (1.0 - smoothstep(0.3, 3.5, length(dn))) * (0.35 + 0.65 * mid.r * 3.0);
    g = lerp(g, float3(0.20, 0.17, 0.12) * (0.5 + 1.6 * near.r), saturate(worn) * 0.75);
    float3 col = g * float3(3.9, 6.0, 2.5);
    // far pasture melts into the photographed meadow of the sky plate
    float away = smoothstep(90.0, 430.0, length(q - float2(-10.0, 0.0)));
    col = lerp(col, float3(0.150, 0.235, 0.070) * (0.8 + 0.5 * far.g * 3.0), away * 0.85);
    // the nave floor: worn pale flagstones, which is what throws the window light back up into the vault
    float inside = (1.0 - smoothstep(13.3, 13.6, abs(q.x + 13.5))) * (1.0 - smoothstep(3.75, 3.95, abs(q.y)));
    float2 fl = float2(q.x / 0.9, q.y / 0.6 + 0.5 * floor(q.x / 0.9));
    float2 fj = abs(fl - floor(fl) - 0.5);
    float joint = smoothstep(0.455, 0.49, max(fj.x, fj.y));
    float3 flag = float3(0.40, 0.37, 0.31) * (0.55 + 1.4 * near.r) * (0.8 + 0.4 * wob(floor(fl) * 3.7));
    flag = lerp(flag, float3(0.10, 0.11, 0.06), joint * 0.8);
    col = lerp(col, flag, inside);
    Closure c;
    c.base_color = col;
    c.specular_weight = 0.2;
    c.specular_roughness = 0.85;
    return c;
}
