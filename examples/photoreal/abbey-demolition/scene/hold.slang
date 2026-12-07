import sim;

public struct Inputs {
    public float vthr = 0.3;
    public float hinge_x = 6.3;
    public float hinge_y = 0.45;
    public float inv_dt = 240.0;
    public float kp = 2500.0;         // tie to the leaning tower frame, 1/s^2
    public float kd = 90.0;           // 1/s
    public float cap = 45.0;          // m/s^2: a tie can hold a stone, not crush one
    public float turf = 3.0;          // 1/s
}

// Mortar, charges and the tower's lean (see build.py).
//  release: time until which a stone is carried by its bed joint (gravity cancelled while it is still)
//  kick:    a charge, as a velocity change over 50 ms
//  home:    the stone's place in the standing tower (xyz) and whether it belongs to the leaning mass
//  lean:    per solver tick: tower lean angle, angular velocity, angular acceleration, tie strength
public float3 force(Point p, Inputs i)
{
    float trel = release_load(p.id);
    float4 kk = kick_load(p.id);
    float3 a = float3(0.0);
    if (p.time < trel && length(p.velocity) < i.vthr) a.y += 9.81;
    if (p.time >= kk.w && p.time < kk.w + 0.05) a += kk.xyz / 0.05;
    float4 h = home_load(p.id);
    if (h.w > 0.5 && p.time >= trel) {
        float4 L = lean_load(uint(p.time * i.inv_dt + 0.5));
        if (L.w > 0.0) {
            float2 r0 = h.xy - float2(i.hinge_x, i.hinge_y);
            float c = cos(L.x); float s = sin(L.x);
            // lean is toward -x: rotate the rest offset by +theta about z
            float2 r = float2(r0.x * c - r0.y * s, r0.x * s + r0.y * c);
            float2 t = float2(-r.y, r.x);
            float3 X = float3(i.hinge_x + r.x, i.hinge_y + r.y, h.z);
            float3 V = float3(L.y * t, 0.0);
            float3 A = float3(L.z * t - L.y * L.y * r, 0.0);
            float3 e = X - p.position;
            if (length(e) < 0.6) {
                float3 pd = i.kp * e + i.kd * (V - p.velocity);
                float m = length(pd);
                if (m > i.cap) pd *= i.cap / m;
                a += L.w * (A + float3(0.0, 9.81, 0.0) + pd);
            }
        }
    }
    // soft ground: a stone ploughing across turf is braked harder than friction on a rigid plane allows
    if (p.position.y < 0.5) a.xz -= i.turf * p.velocity.xz;
    return a;
}
