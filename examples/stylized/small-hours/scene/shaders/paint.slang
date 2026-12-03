import vork;
// Painted model surfaces.  The pattern attribute picks the surface:
// 0 plaster, 1 roof tiles, 2 cobbles, 3 paving, 4 asphalt, 5 flock grass, 6 ashlar, 7 shutter slats, 8 flowers,
// 9 solar panel, 10 metal, 11 wood planks, 12 awning stripes, 13 brick, 14 hedge/leaves, 15 railing (cut-out),
// 16 garden soil rows, 17 plain.
// Patterns are laid out in real (1:1) metres from the world position, so a model at 1:87 gets overscaled
// model-kit detail: tiles, joints, dirt and weathering where a painter would put them.
struct Inputs {
    Attribute<float3> color;
    Attribute<float> rough;
    Attribute<float> fuzz;
    Attribute<float> pattern;
    float real_per_model = 87.0;
    float weathering = 1.0;
};

float hash2(float2 p) {
    float3 q = frac(float3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return frac((q.x + q.y) * q.z);
}

float vnoise(float2 p) {
    float2 i = floor(p), f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(hash2(i), hash2(i + float2(1, 0)), u.x), lerp(hash2(i + float2(0, 1)), hash2(i + float2(1, 1)), u.x), u.y);
}

float fbm(float2 p) {
    return 0.5 * vnoise(p) + 0.3 * vnoise(p * 2.03 + 17.1) + 0.2 * vnoise(p * 4.11 + 3.7);
}

// Brick bond on a plane given (u along, v up) in metres: returns (mortar factor 0..1, brick hash).
float2 bricks(float2 q, float2 size, float mortar) {
    float row = floor(q.y / size.y);
    float u = q.x / size.x + 0.5 * (row - 2.0 * floor(row * 0.5));
    float2 f = float2(frac(u) * size.x, frac(q.y / size.y) * size.y);
    float e = min(min(f.x, size.x - f.x), min(f.y, size.y - f.y));
    return float2(smoothstep(0.0, mortar, e), hash2(float2(floor(u), row)));
}

Closure surface(ShadingContext ctx, Inputs i) {
    float3 col = read_attribute(i.color, ctx).value;
    float r = read_attribute(i.rough, ctx).value;
    float fz = read_attribute(i.fuzz, ctx).value;
    int pat = int(read_attribute(i.pattern, ctx).value + 0.5);
    float3 P = ctx.POSITION * i.real_per_model;
    float3 N = ctx.NORMAL;
    float3 up = float3(0, 1, 0);
    bool vertical = abs(N.y) < 0.6;
    float3 hdir = vertical ? normalize(cross(up, N)) : float3(1, 0, 0);
    float3 vdir = vertical ? up : float3(0, 0, 1);
    float2 q = float2(dot(P, hdir), dot(P, vdir));       // surface coordinates in metres
    float3 bump = float3(0, 0, 0);
    float opacity = 1.0;
    float spec = 0.4;
    float W = i.weathering;
    if (pat == 0) {
        // limewashed plaster: soft mottling, a fine trowelled grain, dirt splashed up from the pavement,
        // rain streaks under ledges, and here and there a patch where the plaster has fallen off the brick
        col *= 0.92 + 0.1 * fbm(q * float2(0.9, 0.7));
        col *= 0.97 + 0.06 * hash2(floor(q * 18.0));
        float g = vnoise(q * 9.0);
        bump += (g - 0.5) * 0.12 * hdir + (vnoise(q * 9.0 + 7.3) - 0.5) * 0.12 * vdir;
        if (vertical) {
            float dirt = (1.0 - smoothstep(0.15, 1.1 + 0.5 * vnoise(q * float2(1.5, 0.5)), P.y)) * W;
            col = lerp(col, col * float3(0.62, 0.58, 0.52), 0.55 * dirt);
            float s = vnoise(float2(q.x * 3.1, q.y * 0.18));
            float streak = smoothstep(0.58, 0.9, s) * (0.5 + 0.5 * vnoise(q * float2(6.0, 0.3))) * W;
            col *= 1.0 - 0.16 * streak;
            float patch = fbm(q * float2(0.55, 0.8) + 41.0);
            if (patch > 0.79) {
                float2 b = bricks(q, float2(0.25, 0.075), 0.012);
                float3 brick = float3(0.46, 0.17, 0.10) * (0.8 + 0.4 * b.y);
                float3 mortar = float3(0.62, 0.58, 0.52);
                float edge = smoothstep(0.79, 0.81, patch);
                col = lerp(col, lerp(mortar, brick, b.x), edge);
                bump += (1.0 - b.x) * 0.35 * vdir * edge;
                r = lerp(r, 0.9, edge);
            }
        }
    } else if (pat == 1) {
        // clay pantiles: ridges run down the slope; every tile its own firing, moss and lichen low on the roof
        float3 upslope = normalize(up - N * dot(N, up) + 1e-5);
        float3 eave = normalize(cross(upslope, N) + 1e-5);
        float u = dot(P, eave) / 0.27;
        float s = dot(P, upslope) / 0.34;
        float col_id = floor(u);
        float h = hash2(float2(col_id, floor(s)));
        float hc = hash2(float2(col_id, 7.0));
        col *= 0.8 + 0.3 * h;
        col *= 0.93 + 0.12 * hc;
        if (h > 0.97) col *= float3(1.18, 1.05, 0.9);          // a newer replacement tile
        float wave = sin(6.2831853 * u);
        bump += eave * wave * 0.42;
        col *= 0.88 + 0.12 * (0.5 + 0.5 * wave);
        float moss = smoothstep(0.55, 0.85, fbm(P.xz * 0.45 + 3.0)) * W;
        col = lerp(col, float3(0.22, 0.22, 0.12), 0.28 * moss);
        float lichen = step(0.985, hash2(floor(P.xz * 11.0))) * W;
        col = lerp(col, float3(0.62, 0.6, 0.42), 0.3 * lichen);
        r = lerp(r, 0.85, h * 0.4 + moss * 0.3);
    } else if (pat == 2) {
        float2 c2 = P.xz / float2(0.24, 0.2);
        float row = floor(c2.y);
        c2.x += 0.5 * (row - 2.0 * floor(row * 0.5));
        float2 cell = floor(c2), f = frac(c2);
        float h = hash2(cell);
        float edge = min(min(f.x, 1.0 - f.x) * 0.24, min(f.y, 1.0 - f.y) * 0.2);
        col *= 0.75 + 0.4 * h;
        col *= lerp(0.5, 1.0, smoothstep(0.0, 0.03, edge));
        float2 d = (f - 0.5) * 2.0;
        bump += (d.x * float3(1, 0, 0) + d.y * float3(0, 0, 1)) * 0.45;
        r = lerp(0.95, r, smoothstep(0.0, 0.025, edge));
    } else if (pat == 3) {
        float2 c3 = P.xz / 0.6;
        float2 f = frac(c3);
        float h = hash2(floor(c3));
        float edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)) * 0.6;
        col *= 0.88 + 0.2 * h;
        col *= lerp(0.65, 1.0, smoothstep(0.0, 0.02, edge));
        col *= 0.93 + 0.1 * vnoise(P.xz * 1.7);
    } else if (pat == 4) {
        // asphalt: aggregate, tar repairs, and a cooler grey where it has been resurfaced
        col *= 0.86 + 0.18 * hash2(floor(P.xz * 14.0)) + 0.14 * vnoise(P.xz * 0.6);
        float2 cell = floor(P.xz / 3.5);
        float hp = hash2(cell + 5.0);
        float2 f = frac(P.xz / 3.5);
        if (hp > 0.86 && f.x > 0.15 && f.x < 0.15 + 0.5 * hp && f.y > 0.2 && f.y < 0.85) col *= 0.72;
        col *= 0.9 + 0.12 * fbm(P.xz * 0.12);
    } else if (pat == 5) {
        // flocked static grass: speckled light and dark fibres, clumps, a little bare earth
        float sp = hash2(floor(P.xz * 30.0));
        col *= 0.72 + 0.5 * sp;
        col *= 0.8 + 0.35 * fbm(P.xz * 0.7);
        float bare = smoothstep(0.7, 0.8, fbm(P.xz * 0.35 + 9.0));
        col = lerp(col, float3(0.30, 0.22, 0.12), 0.6 * bare);
        bump += (float3(hash2(floor(P.xz * 30.0) + 1.0), 0, hash2(floor(P.xz * 30.0) + 2.0)) - 0.5) * 0.9;
        spec = 0.15;
    } else if (pat == 6) {
        float2 b = bricks(q, float2(0.62, 0.31), 0.02);
        col *= (0.86 + 0.22 * b.y) * lerp(0.72, 1.0, b.x);
        col *= 0.94 + 0.1 * fbm(q * 2.0);
        bump += (1.0 - b.x) * 0.25 * vdir;
        if (vertical) col = lerp(col, col * float3(0.7, 0.67, 0.6), (1.0 - smoothstep(0.1, 1.4, P.y)) * 0.5 * W);
    } else if (pat == 7) {
        float sl = frac(q.y / 0.075);
        col *= lerp(0.62, 1.0, smoothstep(0.0, 0.25, sl));
        bump += vdir * (sl - 0.5) * 0.8;
    } else if (pat == 8) {
        float2 c8 = floor(P * 16.0).xz + floor(P.y * 16.0);
        float h = hash2(c8);
        float3 leaf = float3(0.10, 0.28, 0.06) * (0.6 + 0.6 * hash2(c8 + 3.0));
        col = h > 0.5 ? col * (0.8 + 0.3 * hash2(c8 + 9.0)) : leaf;
        bump += (float3(hash2(c8 + 1.0), hash2(c8 + 4.0), hash2(c8 + 2.0)) - 0.5) * 1.4;
        spec = 0.2;
    } else if (pat == 9) {
        float3 upslope = normalize(up - N * dot(N, up) + 1e-5);
        float3 eave = normalize(cross(upslope, N) + 1e-5);
        float2 c9 = frac(float2(dot(P, eave), dot(P, upslope)) / 0.165);
        float e = min(min(c9.x, 1.0 - c9.x), min(c9.y, 1.0 - c9.y));
        col = lerp(col * 2.6, col, smoothstep(0.0, 0.06, e));
        spec = 0.8;
    } else if (pat == 10) {
        col *= 0.92 + 0.12 * vnoise(q * 6.0);
        spec = 0.7;
    } else if (pat == 11) {
        float pl = frac(q.x / 0.14);
        float h = hash2(float2(floor(q.x / 0.14), 3.0));
        col *= (0.82 + 0.3 * h) * lerp(0.55, 1.0, smoothstep(0.0, 0.08, min(pl, 1.0 - pl)));
        col *= 0.9 + 0.15 * vnoise(float2(q.x * 30.0, q.y * 1.5));
    } else if (pat == 12) {
        float st = frac(dot(P, hdir) / 0.36);
        col = st < 0.5 ? col : float3(0.86, 0.83, 0.76);
        col *= 0.92 + 0.1 * vnoise(q * 3.0);
    } else if (pat == 13) {
        float2 b = bricks(q, float2(0.24, 0.075), 0.012);
        col *= (0.75 + 0.45 * b.y);
        col = lerp(float3(0.55, 0.52, 0.47), col, b.x);
        col = lerp(col, float3(0.08, 0.07, 0.06), smoothstep(0.6, 1.0, vnoise(q * float2(1.0, 0.3))) * 0.35);
        bump += (1.0 - b.x) * 0.35 * vdir;
    } else if (pat == 14) {
        float2 c14 = floor(P.xz * 9.0) + floor(P.y * 9.0) * 7.0;
        col *= 0.65 + 0.6 * hash2(c14);
        col *= 0.85 + 0.25 * fbm(P.xz * 1.3 + P.y);
        bump += (float3(hash2(c14 + 1.0), hash2(c14 + 4.0), hash2(c14 + 2.0)) - 0.5) * 1.5;
        spec = 0.2;
    } else if (pat == 15) {
        float bar = frac(q.x / 0.12);
        bool rail = frac(q.y / 1.0) < 0.06 || frac(q.y / 1.0) > 0.95;
        opacity = (bar < 0.25 || rail) ? 1.0 : 0.0;
    } else if (pat == 16) {
        float rr = frac(P.x / 0.5);
        bool plants = rr > 0.55;
        float h = hash2(floor(P.xz * 10.0));
        col = plants ? float3(0.12, 0.30, 0.07) * (0.6 + 0.7 * h) : col * (0.8 + 0.3 * h);
        bump += float3(1, 0, 0) * (plants ? (h - 0.5) * 1.2 : sin(rr * 6.2831853 / 0.55) * 0.3);
    }
    Closure c = {};
    c.base_color = saturate(col);
    c.specular_roughness = r;
    c.specular_weight = spec;
    c.fuzz_weight = fz;
    c.fuzz_color = float3(0.9, 0.9, 0.85);
    c.fuzz_roughness = 0.7;
    c.geometry_opacity = opacity;
    if (dot(bump, bump) > 0.0)
        c.geometry_normal = normalize(N + bump - N * dot(bump, N));
    return c;
}
