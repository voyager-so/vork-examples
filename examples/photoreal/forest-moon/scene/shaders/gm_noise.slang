// Integer-hash noise shared by the moon's programs. Integer hashes keep the pattern
// identical across GPUs (vork help programs).

public uint gm_hash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
public uint gm_hash3(int3 p, uint seed) {
    return gm_hash(uint(p.x) * 0x8da6b343u ^ gm_hash(uint(p.y) * 0xd8163841u ^ gm_hash(uint(p.z) * 0xcb1ab31fu ^ seed)));
}
public float gm_rand3(int3 p, uint seed) { return float(gm_hash3(p, seed) >> 8) * (1.0 / 16777216.0); }
public float gm_rand2(int2 p, uint seed) { return gm_rand3(int3(p, 0), seed); }
public float gm_rand1(float x, uint seed) { return gm_rand3(int3(int(floor(x)), 0, 0), seed); }

float3 gm_fade(float3 t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

// Value noise in [-1,1].
public float gm_noise3(float3 p, uint seed) {
    float3 f = floor(p);
    int3 i = int3(f);
    float3 u = gm_fade(p - f);
    float a = lerp(lerp(lerp(gm_rand3(i, seed), gm_rand3(i + int3(1, 0, 0), seed), u.x),
                        lerp(gm_rand3(i + int3(0, 1, 0), seed), gm_rand3(i + int3(1, 1, 0), seed), u.x), u.y),
                   lerp(lerp(gm_rand3(i + int3(0, 0, 1), seed), gm_rand3(i + int3(1, 0, 1), seed), u.x),
                        lerp(gm_rand3(i + int3(0, 1, 1), seed), gm_rand3(i + int3(1, 1, 1), seed), u.x), u.y), u.z);
    return a * 2.0 - 1.0;
}
public float gm_noise2(float2 p, uint seed) {
    float2 f = floor(p);
    int2 i = int2(f);
    float2 t = p - f;
    float2 u = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    float a = lerp(lerp(gm_rand2(i, seed), gm_rand2(i + int2(1, 0), seed), u.x),
                   lerp(gm_rand2(i + int2(0, 1), seed), gm_rand2(i + int2(1, 1), seed), u.x), u.y);
    return a * 2.0 - 1.0;
}
public float gm_fbm3(float3 p, int octaves, uint seed) {
    float s = 0.0, a = 0.5, n = 0.0;
    for (int o = 0; o < octaves; o++) {
        s += a * gm_noise3(p, seed + uint(o) * 131u);
        n += a; a *= 0.5; p = p * 2.03 + 11.7;
    }
    return s / n;
}
public float gm_fbm2(float2 p, int octaves, uint seed) {
    float s = 0.0, a = 0.5, n = 0.0;
    for (int o = 0; o < octaves; o++) {
        s += a * gm_noise2(p, seed + uint(o) * 131u);
        n += a; a *= 0.5; p = p * 2.03 + 11.7;
    }
    return s / n;
}
// Nearest feature distance (F1), second (F2) and the cell's random id.
public float3 gm_worley2(float2 p, uint seed) {
    int2 c = int2(floor(p));
    float f1 = 9.0, f2 = 9.0, id = 0.0;
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        int2 q = c + int2(i, j);
        float2 o = float2(gm_rand2(q, seed), gm_rand2(q, seed + 7u));
        float d = length(float2(q) + o - p);
        if (d < f1) { f2 = f1; f1 = d; id = gm_rand2(q, seed + 13u); }
        else if (d < f2) f2 = d;
    }
    return float3(f1, f2, id);
}
public float3 gm_worley3(float3 p, uint seed) {
    int3 c = int3(floor(p));
    float f1 = 9.0, f2 = 9.0, id = 0.0;
    for (int k = -1; k <= 1; k++) for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        int3 q = c + int3(i, j, k);
        float3 o = float3(gm_rand3(q, seed), gm_rand3(q, seed + 7u), gm_rand3(q, seed + 19u));
        float d = length(float3(q) + o - p);
        if (d < f1) { f2 = f1; f1 = d; id = gm_rand3(q, seed + 13u); }
        else if (d < f2) f2 = d;
    }
    return float3(f1, f2, id);
}
