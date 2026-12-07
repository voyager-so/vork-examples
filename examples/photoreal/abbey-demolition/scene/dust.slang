import sim;

public struct Inputs { public float count = 0.0; public float lift = 0.2; }

// Dust is born where the take says stone hit stone or ground: each pulse is a binned cluster of impacts
// (ppos: xyz + start time, ppar: radius, rate, duration, outward push).
float pulse(Cell c, float4 a, float4 b, out float3 away)
{
    away = float3(0.0);
    float age = c.time - a.w;
    if (age < 0.0 || age > b.z) return 0.0;
    float3 q = c.position - a.xyz;
    float r = b.x * (1.0 + 1.1 * age);
    float3 s = q / r; s.y *= 1.35;
    float w = saturate(1.0 - length(s));
    float grain = 0.75 + 0.25 * sin(7.1 * q.x + 3.0 * q.y + a.w * 9.0) * cos(6.3 * q.z - 2.0 * q.y);
    float env = smoothstep(0.0, 0.04, age) * (1.0 - smoothstep(b.z * 0.45, b.z, age));
    // push outward along the ground; nothing straight up over the centre (that made fountains)
    float hr = length(q.xz);
    away = float3(q.x, 0.18 * hr, q.z) / max(hr, 1e-3) * saturate(hr / (0.35 * r)) * w * env * b.w;
    return b.y * w * w * grain * env;
}

public SmokeRate source(Cell c, Inputs inputs)
{
    float d = 0.0;
    int n = int(inputs.count);
    for (int k = 0; k < n; k++) {
        float3 away;
        d += pulse(c, ppos_load(k), ppar_load(k), away);
    }
    return {d, 0.0, 0.0};
}

public SmokeValues modifier(Cell c, SmokeRate rate, Inputs inputs)
{
    // stone dust hangs: slow settling loss only
    float density = max(0.0, c.density + rate.density * c.dt) * exp(-0.38 * c.dt);     // the heavy fraction rains out
    return {min(density, 3.0), 0.0, 0.0};
}

public float3 force(Cell c, Inputs inputs)
{
    float3 f = float3(0.0);
    int n = int(inputs.count);
    for (int k = 0; k < n; k++) {
        float3 away;
        pulse(c, ppos_load(k), ppar_load(k), away);
        f += away;
    }
    float cloud = saturate(c.density * 1.5);
    float flutter = sin(0.9 * c.position.x + 1.3 * c.position.y + 0.7 * c.time) * cos(1.1 * c.position.z - 0.5 * c.time);
    // warm ground air lifts the cloud a little and the evening breeze leans it east
    // rolling turbulence at two scales so the cloud tumbles instead of rising as a sheet
    float3 q2 = c.position * 0.55 + float3(0.0, 0.0, 0.31 * c.time);
    float3 curl = float3(sin(q2.y * 1.7 + 1.3 * sin(q2.z)) - cos(q2.z * 1.3 + q2.x), sin(q2.z * 1.9 + 1.1 * sin(q2.x)) - cos(q2.x * 1.5 + q2.y) , sin(q2.x * 1.6 + 1.2 * sin(q2.y)) - cos(q2.y * 1.4 + q2.z));
    f += cloud * (float3(0.25 * flutter, inputs.lift * flutter, 0.25 * flutter) + float3(0.9, 0.35, 0.9) * curl);
    // air drag: dust is carried, then hangs; without it every push accelerates the cloud for good
    // air drag toward the evening breeze (about 3 m/s to the east, lifting a little): the cloud rises and drifts off
    f -= 1.1 * (c.velocity - float3(3.0, 0.0, -0.8));
    f.y += 0.9 * cloud;
    return f;
}
