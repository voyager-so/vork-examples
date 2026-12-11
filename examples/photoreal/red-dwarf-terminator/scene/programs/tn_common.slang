// Shared helpers for the terminator programs: integer-hash noise and small colour tools.
import vork;

public uint tn_hash(uint x, uint y, uint z) {
    uint h = x * 0x9E3779B1u ^ y * 0x85EBCA77u ^ z * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return h;
}
public float tn_unit(uint h) { return float(h >> 8) * (1.0 / 16777216.0); }

float tn_lattice(int3 c) { return tn_unit(tn_hash(uint(c.x), uint(c.y), uint(c.z))); }

// value noise in 0..1
public float tn_noise(float3 p) {
    float3 f = floor(p);
    int3 c = int3(f);
    float3 t = p - f;
    t = t * t * (3.0 - 2.0 * t);
    float a = lerp(lerp(tn_lattice(c), tn_lattice(c + int3(1, 0, 0)), t.x),
                   lerp(tn_lattice(c + int3(0, 1, 0)), tn_lattice(c + int3(1, 1, 0)), t.x), t.y);
    float b = lerp(lerp(tn_lattice(c + int3(0, 0, 1)), tn_lattice(c + int3(1, 0, 1)), t.x),
                   lerp(tn_lattice(c + int3(0, 1, 1)), tn_lattice(c + int3(1, 1, 1)), t.x), t.y);
    return lerp(a, b, t.z);
}

// fractal value noise in about 0..1
public float tn_fbm(float3 p, int octaves) {
    float s = 0.0, a = 0.5, n = 0.0;
    for (int i = 0; i < octaves; i++) {
        s += a * tn_noise(p);
        n += a; a *= 0.5;
        p = p * 2.03 + float3(17.1, 3.7, 9.2);
    }
    return s / n;
}

public float tn_luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
public float3 tn_desaturate(float3 c, float amount) { return lerp(c, float3(tn_luma(c)), amount); }

// cellular pattern: distance to nearest feature point and its id, for crusts and polygons
public float2 tn_cells(float2 p) {
    float2 f = floor(p);
    float best = 9.0; float id = 0.0;
    for (int j = -1; j <= 1; j++)
        for (int i = -1; i <= 1; i++) {
            float2 c = f + float2(i, j);
            uint h = tn_hash(uint(int(c.x)), uint(int(c.y)), 77u);
            float2 q = c + float2(tn_unit(h), tn_unit(tn_hash(h, 3u, 5u)));
            float d = length(p - q);
            if (d < best) { best = d; id = tn_unit(tn_hash(h, 9u, 1u)); }
        }
    return float2(best, id);
}

// distance to the nearest cell wall (0 on the wall), for cracked crusts and patterned ground
public float tn_cell_edge(float2 p) {
    float2 f = floor(p);
    float d1 = 9.0, d2 = 9.0;
    for (int j = -1; j <= 1; j++)
        for (int i = -1; i <= 1; i++) {
            float2 c = f + float2(i, j);
            uint h = tn_hash(uint(int(c.x)), uint(int(c.y)), 91u);
            float2 q = c + float2(tn_unit(h), tn_unit(tn_hash(h, 3u, 5u)));
            float d = length(p - q);
            if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
        }
    return d2 - d1;
}

// ---------------------------------------------------------------------------------------------
// What lives and settles on stone here. Three things are sorted by which way a face looks:
//   toward the star (+X)   a crust of slow thalli: rust, black, ochre and a grey-violet, with growth rings
//   toward the night (-X)  rime, where the cold wind's moisture freezes on and the star never melts it
//   upward                 salt and dust
public struct StoneLife { public float3 color; public float rough; };

public StoneLife tn_stone_life(float3 color, float rough, float3 P, float3 N, float3 G,
                               float crust, float cold_from, float cold_to, float rime_amount) {
    StoneLife o;
    float n1 = tn_fbm(P * 2.7, 4);
    float n2 = tn_fbm(P * 21.0, 3);
    float n3 = tn_fbm(P * 87.0, 2);

    // crust: only what sees the star
    float facing = smoothstep(0.05, 0.7, N.x) * crust;
    if (facing > 0.001) {
        float2 q = P.yz + float2(P.x * 0.37, P.x * 0.61);
        float2 big = tn_cells(q * 7.0 + float2(n1 * 2.0, 0.0));
        float2 small = tn_cells(q * 41.0 + 3.7);
        float patches = smoothstep(0.40, 0.58, n1 * 0.75 + n2 * 0.3) * facing;
        float ring = 0.75 + 0.25 * sin(big.x * 46.0);                        // growth rings
        float3 thallus = big.y < 0.34 ? float3(0.40, 0.115, 0.022)
                       : (big.y < 0.58 ? float3(0.016, 0.012, 0.016)
                       : (big.y < 0.80 ? float3(0.17, 0.10, 0.20) : float3(0.47, 0.30, 0.07)));
        float bw = patches * smoothstep(0.62, 0.42, big.x) * (0.7 + 0.3 * n3);
        color = lerp(color, thallus * ring * (0.75 + 0.5 * n2), bw * 0.93);
        float3 speck = small.y < 0.5 ? float3(0.33, 0.09, 0.02) : float3(0.02, 0.014, 0.02);
        float sw = facing * smoothstep(0.30, 0.18, small.x) * smoothstep(0.45, 0.7, n2 + 0.3 * n1) * (1.0 - bw);
        color = lerp(color, speck, sw * 0.85);
        rough = lerp(rough, 0.82, max(bw, sw));
    }

    // salt and dust on what faces up
    float up = smoothstep(0.6, 0.97, G.y) * smoothstep(0.42, 0.72, n1 * 0.55 + n2 * 0.55);
    color = lerp(color, float3(0.50, 0.48, 0.45), up * 0.5);

    // rime: feathers into the wind
    float cold = smoothstep(cold_from, cold_to, P.x) * rime_amount;
    if (cold > 0.001) {
        float lee = smoothstep(0.15, 0.8, -N.x) + 0.3 * smoothstep(0.75, 1.0, G.y) * smoothstep(0.2, -0.2, N.x);
        float feather = tn_fbm(float3(P.x * 9.0, P.y * 55.0, P.z * 55.0), 3);
        float rime = saturate((lee * cold * 1.0 + 0.9 * (feather - 0.5) + 0.6 * (n2 - 0.5) - 0.70) * 3.0);
        color = lerp(color, float3(0.62, 0.67, 0.75) * (0.8 + 0.3 * n3), rime * 0.85);
        rough = lerp(rough, 0.5, rime);
    }
    o.color = color; o.rough = rough;
    return o;
}
