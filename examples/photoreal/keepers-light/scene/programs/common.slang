// Integer hashes and gradient noise. Pure functions of position and time: any frame renders alone.

uint pcg(uint v)
{
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

uint hash2(int2 c, uint seed)
{
    return pcg(uint(c.x) * 1597334677u ^ pcg(uint(c.y) * 3812015801u ^ seed));
}

uint hash3(int3 c, uint seed)
{
    return pcg(uint(c.x) * 1597334677u ^ pcg(uint(c.y) * 3812015801u ^ pcg(uint(c.z) * 2654435761u ^ seed)));
}

float u01(uint h)
{
    return float(h >> 8u) * (1.0 / 16777216.0);
}

// Value noise in [0,1] on a 2D lattice.
float vnoise2(float2 p, uint seed)
{
    float2 fl = floor(p);
    int2 i = int2(fl);
    float2 f = p - fl;
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = u01(hash2(i, seed));
    float b = u01(hash2(i + int2(1, 0), seed));
    float c = u01(hash2(i + int2(0, 1), seed));
    float d = u01(hash2(i + int2(1, 1), seed));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float vnoise3(float3 p, uint seed)
{
    float3 fl = floor(p);
    int3 i = int3(fl);
    float3 f = p - fl;
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = u01(hash3(i, seed));
    float n100 = u01(hash3(i + int3(1, 0, 0), seed));
    float n010 = u01(hash3(i + int3(0, 1, 0), seed));
    float n110 = u01(hash3(i + int3(1, 1, 0), seed));
    float n001 = u01(hash3(i + int3(0, 0, 1), seed));
    float n101 = u01(hash3(i + int3(1, 0, 1), seed));
    float n011 = u01(hash3(i + int3(0, 1, 1), seed));
    float n111 = u01(hash3(i + int3(1, 1, 1), seed));
    float x00 = lerp(n000, n100, u.x);
    float x10 = lerp(n010, n110, u.x);
    float x01 = lerp(n001, n101, u.x);
    float x11 = lerp(n011, n111, u.x);
    return lerp(lerp(x00, x10, u.y), lerp(x01, x11, u.y), u.z);
}

float fbm2(float2 p, uint seed, int octaves)
{
    float s = 0.0;
    float a = 0.5;
    for (int o = 0; o < octaves; o++)
    {
        s += a * vnoise2(p, seed + uint(o) * 101u);
        p = p * 2.03 + float2(17.1, 3.7);
        a *= 0.5;
    }
    return s;
}

float fbm3(float3 p, uint seed, int octaves)
{
    float s = 0.0;
    float a = 0.5;
    for (int o = 0; o < octaves; o++)
    {
        s += a * vnoise3(p, seed + uint(o) * 101u);
        p = p * 2.03 + float3(17.1, 3.7, 9.2);
        a *= 0.5;
    }
    return s;
}

// Cellular (Worley) noise: distances to the nearest and second-nearest jittered feature points.
float2 worley2(float2 p, uint seed)
{
    float2 fl = floor(p);
    int2 i = int2(fl);
    float2 f = p - fl;
    float d1 = 9.0, d2 = 9.0;
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            int2 c = i + int2(x, y);
            uint h = hash2(c, seed);
            float2 o = float2(u01(h), u01(pcg(h)));
            float2 r = float2(float(x), float(y)) + o - f;
            float d = dot(r, r);
            if (d < d1) { d2 = d1; d1 = d; }
            else if (d < d2) { d2 = d; }
        }
    }
    return sqrt(float2(d1, d2));
}
