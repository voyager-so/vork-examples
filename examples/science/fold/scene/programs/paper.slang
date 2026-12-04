// Washi paper for a thin folded sheet (single-sided triangles, geometry_thin_walled).
// TEXCOORD_0 spans the sheet: UV (0..1, 0..1) covers sheet_size metres. The front side
// (ctx.front_facing) is dyed, the back is the undyed cream; light that passes through the
// sheet takes the shared glow colour from either side, as it does through a real two-layer sheet.
// Formation (cloudy thickness) and long kozo fibres come from integer hashes of UV cells, so
// they stay glued to the paper as it folds.
import vork;
import std.vector;

struct Inputs {
    float3 front_color = float3(0.45, 0.022, 0.010);   // vermilion / coral washi, linear
    float3 back_color = float3(0.80, 0.70, 0.54);      // warm cream, linear
    float3 glow_color = float3(0.85, 0.16, 0.05);      // colour of light passing through
    [InputRange(0., 1., true, true)] float translucency = 0.6; // thin subsurface weight
    [InputRange(-0.95, 0.95, true, true)] float transmission_bias = 0.75; // + favours light through, keeps glow out of reflection
    [InputRange(0., 3., true, true)] float fibre_strength = 1.0;
    [InputRange(0.25, 4., true, true)] float fibre_size = 1.0;  // scales fibre length and width
    [InputRange(0., 1., true, true)] float roughness = 0.85;
    [InputRange(0., 1., true, true)] float sheen = 0.08;
    float sheet_size = 0.15;                           // metres covered by UV 0..1
    float bump_height = 1.4e-5;                        // metres; fibre ridge height
    uint seed = 0u;
};


static const float kPi = 3.14159265;

uint pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
uint hash3(int x, int y, uint z) { return pcg(uint(x) ^ pcg(uint(y) ^ pcg(z))); }
float u01(uint h) { return float(h & 0xffffffu) * (1.0 / 16777216.0); }

// Value noise on an integer lattice, smooth interpolation, in [0,1].
float vnoise(float2 p, uint salt) {
    float2 c = floor(p);
    float2 f = p - c;
    int2 k = int2(c);
    float a = u01(hash3(k.x, k.y, salt));
    float b = u01(hash3(k.x + 1, k.y, salt));
    float d = u01(hash3(k.x, k.y + 1, salt));
    float e = u01(hash3(k.x + 1, k.y + 1, salt));
    float2 s = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(a, b, s.x), lerp(d, e, s.x), s.y);
}

// Bent, tapered fibre segments scattered per cell; returns the strongest coverage in [0,1].
// p and all lengths are in millimetres. Segment half-length stays below the cell size so a
// 3x3 neighbourhood covers every segment that can reach p.
float fibres(float2 p, float cell, uint per_cell, float min_len, float max_len, float width, uint salt) {
    float2 c = floor(p / cell);
    int2 k0 = int2(c);
    float acc = 0.0;
    [unroll] for (int j = -1; j <= 1; j++) {
        [unroll] for (int i = -1; i <= 1; i++) {
            int2 k = k0 + int2(i, j);
            for (uint s = 0u; s < per_cell; s++) {
                uint h = hash3(k.x, k.y, salt + s * 7919u);
                float2 o = (float2(k) + float2(u01(h), u01(pcg(h + 1u)))) * cell;
                // Slight preferred direction (paper machine/screen direction): angles cluster.
                float ang = (u01(pcg(h + 2u)) - 0.5) * kPi * 0.9 + 0.35;
                float half_len = 0.5 * lerp(min_len, max_len, u01(pcg(h + 3u)));
                float w = width * lerp(0.55, 1.45, u01(pcg(h + 4u)));
                float bend = (u01(pcg(h + 5u)) - 0.5) * 0.45 * half_len;
                float2 dir = float2(cos(ang), sin(ang));
                float2 perp = float2(-dir.y, dir.x);
                float2 d = p - o;
                float along = dot(d, dir);
                float t = clamp(along, -half_len, half_len);
                float tt = t / half_len;
                float across = dot(d, perp) - bend * (1.0 - tt * tt);
                float dist = length(float2(along - t, across));
                float taper = 1.0 - 0.75 * tt * tt;
                float wt = max(w * taper, 1e-4);
                float f = 1.0 - smoothstep(0.15 * wt, wt, dist);
                acc = max(acc, f * lerp(0.45, 1.0, u01(pcg(h + 6u))));
            }
        }
    }
    return acc;
}

struct PaperField { float fibre; float cloud; };

PaperField paper_field(float2 uv, Inputs i) {
    float2 p = uv * (i.sheet_size * 1000.0);  // millimetres on the sheet
    float sz = i.fibre_size;
    uint salt = pcg(i.seed + 17u);
    // Formation: cloudy thickness at ~5 mm and ~1.5 mm.
    float cloud = 0.5 * vnoise(p / (7.0 * sz), salt + 1u) + 0.3 * vnoise(p / (2.6 * sz), salt + 2u)
                + 0.2 * vnoise(p / (1.0 * sz), salt + 3u);
    // Long kozo fibres, then short fine fibrils.
    float verylong = fibres(p, 8.0 * sz, 1u, 8.0 * sz, 15.5 * sz, 0.075 * sz, salt + 303u);
    float longf = fibres(p, 4.0 * sz, 3u, 3.0 * sz, 7.8 * sz, 0.085 * sz, salt + 101u);
    float shortf = fibres(p, 1.6 * sz, 1u, 0.8 * sz, 2.8 * sz, 0.045 * sz, salt + 202u);
    PaperField r;
    r.fibre = saturate(max(max(longf, 0.85 * verylong), 0.6 * shortf));
    r.cloud = cloud;
    return r;
}

struct PaperHeight : BumpHeight {
    float2 uv, dx, dy;
    Inputs i;
    float evaluate(float2 o) {
        PaperField f = paper_field(uv + dx * o.x + dy * o.y, i);
        return i.bump_height * (f.fibre + 0.25 * f.cloud);
    }
};

Closure surface(ShadingContext ctx, Inputs i) {
    PaperField f = paper_field(ctx.TEXCOORD_0, i);
    float k = i.fibre_strength;
    float3 side = ctx.front_facing ? i.front_color : i.back_color;
    // Fibres are undyed-looking, lighter and a little less saturated; thick formation is deeper.
    float3 fib = lerp(side, sqrt(max(side, 0.0)) * 0.95, 0.75);
    float3 base = lerp(side, fib, saturate(f.fibre * 0.6 * k));
    base *= lerp(1.0, 0.90 + 0.2 * (1.0 - f.cloud), saturate(0.6 * k));

    // Thickness: formation plus fibre bundles. Thin regions pass more light.
    float density = f.cloud + 0.8 * f.fibre;
    float g = clamp(i.transmission_bias - 0.3 * k * (density - 0.6), -0.95, 0.95);
    float pass = lerp(1.0, saturate(1.18 - 0.4 * density), saturate(k));

    Closure c = {};
    c.base_color = base;
    c.specular_weight = 0.3;
    c.specular_roughness = saturate(i.roughness - 0.12 * f.fibre * k);
    c.subsurface_weight = i.translucency;
    c.subsurface_color = saturate(i.glow_color * pass);
    c.subsurface_scatter_anisotropy = g;
    c.fuzz_weight = i.sheen;
    c.fuzz_color = side;
    c.fuzz_roughness = 0.6;
    c.geometry_thin_walled = true;

    PaperHeight h;
    h.uv = ctx.TEXCOORD_0;
    h.dx = ctx.duv_dx[0];
    h.dy = ctx.duv_dy[0];
    h.i = i;
    if (i.bump_height > 0.0 && (any(h.dx != float2(0.0)) || any(h.dy != float2(0.0))))
        c.geometry_normal = bump(h, ctx.NORMAL, ctx.position_dx, ctx.position_dy, 1.0, 1.0, 0.25);
    return c;
}
