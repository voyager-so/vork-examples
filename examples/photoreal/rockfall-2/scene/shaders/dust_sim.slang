// Impact-driven & bouncer-trail sim/smoke callbacks for rockfall-v4 (Abbey-demolition technique).
// Buffers bound on dust_source_0 / dust_modifier / dust_forces:
//   ppos: vec4(x, y, z, t_start) — impact puff or bouncer-trail emission point in world metres
//   ppar: vec4(radius, rate, duration, outward_push)
import sim;

public struct Inputs {
    public float count = 0.0;
    public float lift = 0.35;
    public float breeze_x = 1.4;   // gentle down-valley drift
    public float breeze_z = -2.8;  // cross-canyon alpine breeze carrying dust laterally through sun shafts
};

float pulse(Cell c, float4 a, float4 b, out float3 away) {
    away = float3(0.0);
    float age = c.time - a.w;
    if (age < 0.0 || age > b.z) return 0.0;
    float3 q = c.position - a.xyz;
    float r = b.x * (1.0 + 0.95 * age);
    float3 s = q / r;
    s.y *= 1.18;
    float w = saturate(1.0 - length(s));
    if (w <= 0.0) return 0.0;
    float grain = 0.72 + 0.28 * sin(5.9 * q.x + 2.8 * q.y + a.w * 8.3) * cos(5.3 * q.z - 2.4 * q.y);
    float env = smoothstep(0.0, 0.05, age) * (1.0 - smoothstep(b.z * 0.42, b.z, age));
    // Radial ground-splash burst + modest upward kick (avoids thin vertical fountains)
    float hr = length(q.xz);
    float3 dir = float3(q.x, 0.35 * hr + 0.22 * r, q.z) / max(length(float3(q.x, 0.35 * hr + 0.22 * r, q.z)), 1e-3);
    away = dir * saturate(hr / (0.30 * r) + 0.25) * w * env * b.w;
    return b.y * w * w * grain * env;
}

public SmokeRate source(Cell c, Inputs inputs) {
    float d = 0.0;
    int n = int(inputs.count);
    for (int k = 0; k < n; k++) {
        float3 away;
        d += pulse(c, ppos_load(k), ppar_load(k), away);
    }
    return {d, 0.0, 0.0};
}

public SmokeValues modifier(Cell c, SmokeRate rate, Inputs inputs) {
    // Rock dust billows strongly on impact, then heavy grit settles out (~0.31/s) while fine plume drifts across the pass
    float density = max(0.0, c.density + rate.density * c.dt) * exp(-0.31 * c.dt);
    return {min(density, 3.0), 0.0, 0.0};
}

public float3 force(Cell c, Inputs inputs) {
    float3 f = float3(0.0);
    int n = int(inputs.count);
    for (int k = 0; k < n; k++) {
        float3 away;
        pulse(c, ppos_load(k), ppar_load(k), away);
        f += away;
    }
    float cloud = saturate(c.density * 1.6);
    // Two-scale rolling curl turbulence so dust billows and shreds naturally across the couloir
    float3 q2 = c.position * 0.42 + float3(0.18 * c.time, -0.10 * c.time, 0.26 * c.time);
    float3 curl = float3(
        sin(q2.y * 1.7 + 1.3 * sin(q2.z)) - cos(q2.z * 1.3 + q2.x),
        sin(q2.z * 1.9 + 1.1 * sin(q2.x)) - cos(q2.x * 1.5 + q2.y),
        sin(q2.x * 1.6 + 1.2 * sin(q2.y)) - cos(q2.y * 1.4 + q2.z)
    );
    float flutter = sin(0.8 * c.position.x + 1.2 * c.position.y + 0.65 * c.time)
                  * cos(1.0 * c.position.z - 0.55 * c.time);
    f += cloud * (float3(0.35 * flutter, inputs.lift * flutter, 0.35 * flutter) + float3(1.15, 0.55, 1.15) * curl);
    // Air drag toward the alpine canyon breeze (carries billowing plumes across low raking sun rays)
    f -= 1.05 * (c.velocity - float3(inputs.breeze_x, 0.0, inputs.breeze_z));
    // Slight warm-air buoyancy lift so dust clouds billow above the chute and catch sunlight shafts
    f.y += 0.72 * cloud;
    return f;
}
