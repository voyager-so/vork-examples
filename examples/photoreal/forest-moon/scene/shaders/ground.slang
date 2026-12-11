// The ground: wet pahoehoe basalt, moss, pumice gravel, stalk litter, thermophile mats and
// travertine, blended from masks baked on the terrain mesh (scene/terrain.py) and CC0
// scanned textures projected in world metres. The basalt relief was displaced into the
// mesh from the same scans with the same patchwork, so cracks in the colour sit in the
// cracks of the geometry.
import vork;
import std.texture;
import gm_noise;

struct Inputs {
    Attribute<float4> m0;       // moss, mineral, thermal, wet
    Attribute<float4> m1;       // litter, gravel, rim face, pool id
    Attribute<float4> m2;       // water depth (m), active, lobe height, film (puddle or channel)
    Image lava_c;  Image lava_n;
    Image pit_c;   Image pit_n;
    Image gravel_c; Image gravel_n;
    Image moss_c;  Image moss_n;
    Image mossfine_c; Image mossfine_n;
    Image sinter_c; Image sinter_n;
    Image smooth_c;
    Image crust_c; Image crust_n;
    Image litter_c; Image litter_n;
    float detail = 1.0;         // 0 on the far tiles: no close-up layers
    float wet_gain = 1.0;
};

// ---- the generator's value noise, bit for bit (scene/common.py: hash_u32, vnoise2)
uint py_hash(int a, int b, int c) {
    uint h = 0x9E3779B9u;
    h = (h ^ uint(a)) * 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    h = (h ^ uint(b)) * 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    h = (h ^ uint(c)) * 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    return h;
}
float py_hash01(int a, int b, int c) { return float(py_hash(a, b, c) >> 8) * (1.0 / 16777216.0); }
float py_vnoise2(float2 p, int seed) {
    float2 f = floor(p);
    int2 i = int2(f);
    float2 t = p - f;
    float2 u = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    float a = py_hash01(i.x, i.y, seed), b = py_hash01(i.x + 1, i.y, seed);
    float c = py_hash01(i.x, i.y + 1, seed), d = py_hash01(i.x + 1, i.y + 1, seed);
    return (a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y) * 2.0 - 1.0;
}

struct Tex { float3 c; float3 bump; };   // colour and a world-space normal offset

// One planar projection onto the plane normal to `axis` (0 x, 1 y, 2 z), rotated by rot.
Tex planar(Image col, Image nor, float3 p, float3 dpx, float3 dpy, float3 N, int axis, float tile, float rot, float2 off, ShadingContext ctx) {
    float3 U, V;   // world directions of +u and +v
    float cr = cos(rot), sr = sin(rot);
    if (axis == 1) { U = float3(cr, 0, -sr); V = float3(sr, 0, cr); }
    else if (axis == 0) { U = float3(0, 0, 1); V = float3(0, -1, 0); }
    else { U = float3(1, 0, 0); V = float3(0, -1, 0); }
    float2 uv = (float2(dot(p, U), dot(p, V)) + off) / tile;
    float2 dx = float2(dot(dpx, U), dot(dpx, V)) / tile;
    float2 dy = float2(dot(dpy, U), dot(dpy, V)) / tile;
    TextureFootprint f = texture_footprint(uv, dx, dy, ctx);
    Tex t;
    t.c = texture_sample(col, f, ctx).rgb;
    float3 n = texture_sample(nor, f, ctx).rgb * 2.0 - 1.0;
    // green points up the image: against +v
    float3 Tx = U - N * dot(N, U);
    float3 Ty = -V - N * dot(N, -V);
    t.bump = n.x * Tx + n.y * Ty;
    return t;
}
float3 planar_c(Image col, float3 p, float3 dpx, float3 dpy, float tile, float rot, ShadingContext ctx) {
    float cr = cos(rot), sr = sin(rot);
    float3 U = float3(cr, 0, -sr), V = float3(sr, 0, cr);
    float2 uv = float2(dot(p, U), dot(p, V)) / tile;
    TextureFootprint f = texture_footprint(uv, float2(dot(dpx, U), dot(dpx, V)) / tile, float2(dot(dpy, U), dot(dpy, V)) / tile, ctx);
    return texture_sample(col, f, ctx).rgb;
}

// Top projection for flat ground, side projections where it is steep.
Tex triplanar(Image col, Image nor, float3 p, float3 dpx, float3 dpy, float3 N, float tile, float rot, ShadingContext ctx) {
    float3 w = pow(abs(N), float3(6.0));
    w /= (w.x + w.y + w.z);
    Tex t; t.c = float3(0.0); t.bump = float3(0.0);
    if (w.y > 0.03) { Tex a = planar(col, nor, p, dpx, dpy, N, 1, tile, rot, float2(0.0), ctx); t.c += a.c * w.y; t.bump += a.bump * w.y; }
    if (w.x > 0.03) { Tex a = planar(col, nor, p, dpx, dpy, N, 0, tile, 0.0, float2(0.0), ctx); t.c += a.c * w.x; t.bump += a.bump * w.x; }
    if (w.z > 0.03) { Tex a = planar(col, nor, p, dpx, dpy, N, 2, tile, 0.0, float2(0.0), ctx); t.c += a.c * w.z; t.bump += a.bump * w.z; }
    float s = (w.y > 0.03 ? w.y : 0.0) + (w.x > 0.03 ? w.x : 0.0) + (w.z > 0.03 ? w.z : 0.0);
    t.c /= s; t.bump /= s;
    return t;
}

// The basalt scan with the generator's three-copy patchwork (terrain.HeightMap.patchwork).
Tex lava_patchwork(Inputs i, float3 p, float3 dpx, float3 dpy, float3 N, ShadingContext ctx) {
    float w1 = smoothstep(0.35, 0.65, 0.5 + 0.5 * py_vnoise2(p.xz / 3.7, 31));
    float w2 = smoothstep(0.35, 0.65, 0.5 + 0.5 * py_vnoise2(float2(p.x / 3.1 + 40.0, p.z / 3.1), 32));
    Tex t; t.c = float3(0.0); t.bump = float3(0.0);
    float wa = (1.0 - w1) * (1.0 - w2), wb = w1 * (1.0 - w2), wc = w2;
    if (wa > 0.01) { Tex a = planar(i.lava_c, i.lava_n, p, dpx, dpy, N, 1, 2.42, 0.0, float2(0.0, 0.0), ctx); t.c += a.c * wa; t.bump += a.bump * wa; }
    if (wb > 0.01) { Tex a = planar(i.lava_c, i.lava_n, p, dpx, dpy, N, 1, 2.42, 1.1, float2(0.83, 1.71), ctx); t.c += a.c * wb; t.bump += a.bump * wb; }
    if (wc > 0.01) { Tex a = planar(i.lava_c, i.lava_n, p, dpx, dpy, N, 1, 2.42, 2.3, float2(1.37, 0.29), ctx); t.c += a.c * wc; t.bump += a.bump * wc; }
    return t;
}

float luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

Closure surface(ShadingContext ctx, Inputs i) {
    float4 m0 = read_attribute(i.m0, ctx).value;
    float4 m1 = read_attribute(i.m1, ctx).value;
    float4 m2 = read_attribute(i.m2, ctx).value;
    float moss = m0.x, mineral = m0.y, thermal = m0.z, wet = m0.w;
    float litter = m1.x, gravel = m1.y, face = m1.z, pool_id = m1.w;
    float wdepth = m2.x, active = m2.y, lobe = m2.z, film = m2.w;

    float3 p = ctx.POSITION;
    float3 dpx = ctx.position_dx, dpy = ctx.position_dy;
    float3 N = normalize(ctx.NORMAL);
    float steep = 1.0 - saturate((N.y - 0.45) / 0.4);
    bool close = i.detail > 0.5;

    float n_big = gm_fbm2(p.xz * 0.11, 3, 7u);
    float n_mid = gm_fbm2(p.xz * 0.9, 4, 8u);
    float n_fine = gm_fbm3(p * 9.0, 3, 9u);

    // ---------------- basalt
    float3 albedo; float3 bump = float3(0.0); float rough = 0.62;
    {
        Tex a;
        if (steep < 0.5 && close) a = lava_patchwork(i, p, dpx, dpy, N, ctx);
        else a = triplanar(i.lava_c, i.lava_n, p, dpx, dpy, N, 2.42, 0.0, ctx);
        float3 c = a.c * 1.25 + 0.004;
        float3 b = a.bump * 1.15;
        if (close) {
            Tex d = triplanar(i.pit_c, i.pit_n, p, dpx, dpy, N, 1.0526, 0.6, ctx);
            c = lerp(c, d.c * 0.45, 0.45 + 0.25 * n_mid);
            b += d.bump * 0.8;
        }
        // older, greyer flows and iron staining at large scale
        c *= lerp(float3(0.85, 0.9, 1.0), float3(1.25, 1.08, 0.92), saturate(0.5 + 0.8 * n_big));
        albedo = c; bump = b;
    }
    // ---------------- pumice gravel in the hollows
    if (gravel > 0.02) {
        Tex g = triplanar(i.gravel_c, i.gravel_n, p, dpx, dpy, N, 0.9, 0.9, ctx);
        float w = saturate(gravel * 1.5 - 0.25 + 0.5 * (luma(g.c) - 0.08) * 4.0) * (1.0 - steep);
        w = smoothstep(0.25, 0.6, w);
        albedo = lerp(albedo, g.c * float3(0.42, 0.40, 0.38), w);
        bump = lerp(bump, g.bump * 1.3, w);
        rough = lerp(rough, 0.75, w);
    }
    // ---------------- litter: shed sheaths and rotted stalk fibre around the bases
    if (litter > 0.03 && close) {
        Tex l = triplanar(i.litter_c, i.litter_n, p, dpx, dpy, N, 0.55, 0.3, ctx);
        float w = smoothstep(0.2, 0.75, litter * 1.3 + 0.35 * n_mid - 0.25 + 0.3 * n_fine);
        float3 fibre = l.c * lerp(float3(2.4, 2.0, 1.3), float3(1.3, 1.0, 0.75), saturate(0.5 + n_mid));
        albedo = lerp(albedo, fibre, w * 0.92);
        bump = lerp(bump, l.bump * 1.4, w);
        rough = lerp(rough, 0.8, w);
    }
    // ---------------- moss: cushions on the lobes, out of the clefts and off the heat
    float moss_w = 0.0;
    if (moss > 0.02) {
        float h = luma(albedo) * 6.0;                      // cracks are dark: moss leaves them bare last
        moss_w = smoothstep(0.42, 0.62, moss * 1.25 + 0.20 * n_mid + 0.10 * n_fine + 0.12 * (lobe - 0.5) + 0.05 * h);
        moss_w *= 1.0 - 0.7 * steep;
        if (moss_w > 0.0) {
            Tex a = triplanar(i.moss_c, i.moss_n, p, dpx, dpy, N, 1.3, 0.4, ctx);
            float3 c = a.c; float3 b = a.bump;
            if (close) {
                Tex f = triplanar(i.mossfine_c, i.mossfine_n, p, dpx, dpy, N, 0.38, 1.9, ctx);
                c = lerp(c, f.c * float3(0.45, 0.62, 0.32), 0.55);
                b = b * 0.6 + f.bump * 1.2;
            }
            // this moon's moss: olive to old gold, with dying brown patches
            float age = saturate(0.5 + 0.9 * gm_fbm2(p.xz * 0.35, 3, 12u));
            float3 tint = lerp(float3(0.75, 0.95, 0.42), float3(1.9, 1.35, 0.35), age * age);
            tint = lerp(tint, float3(1.5, 0.85, 0.4), smoothstep(0.55, 0.9, gm_fbm2(p.xz * 1.7, 3, 13u) * 0.5 + 0.5) * 0.6);
            c = luma(c) * lerp(float3(1.0), tint, 0.85) * 0.9 + c * 0.12;
            albedo = lerp(albedo, c, moss_w);
            bump = lerp(bump, b, moss_w);
            rough = lerp(rough, 0.85, moss_w);
        }
    }
    // ---------------- mineral: sinter and travertine
    float min_w = smoothstep(0.25, 0.7, mineral + 0.25 * n_mid * (1.0 - mineral) * 2.0);
    float glaze = 0.0;
    if (min_w > 0.0) {
        Tex s = triplanar(i.sinter_c, i.sinter_n, p, dpx, dpy, N, 2.0, 0.0, ctx);
        float3 smooth_c = planar_c(i.smooth_c, p, dpx, dpy, 1.7, 0.5, ctx);
        float3 c = lerp(s.c * 1.25, smooth_c * 1.1, 0.35 + 0.3 * (1.0 - face));
        c = lerp(float3(luma(c)), c, 0.45) * float3(1.25, 1.22, 1.14);       // bleach toward white
        float3 b = s.bump * (0.6 + 0.6 * face);
        // dead terraces: grey, crusted, pitted
        float dead = (1.0 - active) * smoothstep(0.6, 0.95, mineral);
        if (dead > 0.01) {
            Tex k = triplanar(i.crust_c, i.crust_n, p, dpx, dpy, N, 1.6, 0.2, ctx);
            float3 grey = k.c * float3(1.05, 1.03, 1.0) * (0.75 + 0.5 * n_mid);
            c = lerp(c, grey, dead * 0.8);
            b = lerp(b, k.bump * 1.3, dead * 0.8);
        }
        // living water stains: lanes of iron ochre and thermophile mat run down the faces
        // where the overflow goes now, darkest at the waterline; the rest stays white
        float lane = gm_fbm3(float3(p.x * 0.9, p.y * 0.1, p.z * 0.9), 4, 21u) * 0.5 + 0.5;
        float fine = gm_fbm3(float3(p.x * 7.0, p.y * 1.2, p.z * 7.0), 3, 25u) * 0.5 + 0.5;
        float region = smoothstep(0.42, 0.62, gm_fbm2(p.xz * 0.035, 3, 24u) * 0.5 + 0.5);
        float streak = smoothstep(0.50, 0.72, lane * 0.7 + fine * 0.3 + 0.12 * face) * thermal * active * (0.25 + 0.75 * region);
        float3 ochre = lerp(float3(0.80, 0.50, 0.16), float3(0.48, 0.20, 0.06), smoothstep(0.4, 0.9, gm_fbm3(p * float3(1.3, 0.2, 1.3), 3, 22u) * 0.5 + 0.5));
        ochre = lerp(ochre, float3(0.33, 0.36, 0.12), smoothstep(0.62, 0.85, gm_fbm2(p.xz * 0.21, 3, 23u) * 0.5 + 0.5));
        c = lerp(c, c * ochre * 1.5, streak * 0.9);
        // a brown manganese line and a pale crust at each pool's edge
        float edge = smoothstep(0.035, 0.0, abs(wdepth - 0.012)) * step(0.0005, wdepth) * active;
        c = lerp(c, float3(0.16, 0.10, 0.06), edge * 0.6);
        albedo = lerp(albedo, c, min_w);
        bump = lerp(bump, b, min_w);
        rough = lerp(rough, 0.55, min_w);
        glaze = min_w * active * saturate(face + thermal);
    }
    // ---------------- thermophile mats on the bench: hot centre pale, then yellow, orange, rust, olive
    float bench_thermal = thermal * (1.0 - smoothstep(0.85, 1.0, mineral) * active);
    if (bench_thermal > 0.02 && mineral < 0.999) {
        float t = saturate(bench_thermal + 0.18 * n_mid + 0.08 * n_fine);
        float3 mat = float3(0.16, 0.17, 0.06);                                   // olive edge
        mat = lerp(mat, float3(0.36, 0.13, 0.035), smoothstep(0.30, 0.46, t));   // rust
        mat = lerp(mat, float3(0.68, 0.32, 0.05), smoothstep(0.46, 0.62, t));    // orange
        mat = lerp(mat, float3(0.78, 0.62, 0.14), smoothstep(0.62, 0.76, t));    // sulphur yellow
        mat = lerp(mat, float3(0.80, 0.80, 0.74), smoothstep(0.78, 0.92, t));    // bare hot sinter
        float w = smoothstep(0.16, 0.34, t) * (0.75 + 0.25 * gm_noise3(p * 23.0, 31u));
        albedo = lerp(albedo, mat * (0.8 + 0.4 * luma(albedo) * 3.0), w * 0.9);
        rough = lerp(rough, 0.35, w);
        glaze = max(glaze, w);
    }

    // ---------------- water over the bed
    float submerged = smoothstep(0.0, 0.006, wdepth);
    if (wdepth > 0.0) {
        float3 absorb = float3(5.0, 1.0, 0.7) * lerp(0.35, 1.0, mineral);       // per metre
        float3 T = exp(-absorb * wdepth * 2.0);                                  // down and back
        float milk = (1.0 - exp(-wdepth * 2.6)) * mineral;
        albedo = lerp(albedo * T, float3(0.42, 0.66, 0.70) * T + float3(0.02, 0.07, 0.08), milk * 0.75);
        bump *= 0.5;
    }
    // ---------------- wetness: everything here is damp; hollows, films and glazes shine
    float wetness = saturate((wet * 0.9 + 0.25 * n_mid + film + glaze) * i.wet_gain) * (1.0 - 0.6 * moss_w);
    wetness = max(wetness, submerged);
    float shore = smoothstep(0.03, 0.0, abs(wdepth - 0.0)) * step(0.0001, wdepth);
    albedo *= lerp(1.0, 0.62, wetness * (1.0 - min_w * 0.6));

    Closure c = {};
    c.base_color = saturate(albedo);
    c.specular_roughness = saturate(rough);
    c.specular_ior = 1.5;
    c.coat_weight = saturate(wetness * 1.15 - 0.15) * (1.0 - submerged);
    c.coat_roughness = lerp(0.22, 0.04, saturate(film + glaze + wetness * 0.5));
    c.coat_ior = 1.33;
    float bump_gain = lerp(1.0, 0.7, wetness);
    c.geometry_normal = normalize(N + bump * bump_gain);
    // the coat is a water film: flatter than the stone under it
    c.geometry_coat_normal = normalize(N + bump * 0.25);
    return c;
}
