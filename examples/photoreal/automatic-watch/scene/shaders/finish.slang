// Machined metal finishes for watch parts, evaluated from the part's own coordinates
// (millimetres, z normal to the plates) so the pattern is cut into the part and turns
// with it. Each finish sets the anisotropy direction the tool left behind and adds the
// individual tool marks as normal detail; the marks fade into roughness when a pixel
// covers more than one of them.
import vork;

enum Finish { plain, geneva, perlage, circular, sunray, straight, snail, frosted, wall };

struct Inputs {
    float3 color = float3(0.8, 0.8, 0.8);      // reflectance at normal incidence
    float3 edge_color = float3(1.0, 1.0, 1.0);
    float roughness = 0.2;
    float anisotropy = 0.0;
    Finish finish = Finish.plain;
    float scale = 1.0;          // stripe width, spot diameter or band pitch (mm)
    float angle = 0.0;          // stripe or brushing direction in the part's xy plane (radians)
    float2 centre = float2(0.0, 0.0);
    float groove = 0.25;        // slope amplitude of the tool marks
    float pitch = 0.010;        // spacing of the tool marks (mm)
    float film = 0.0;           // oxide film (heat blueing): weight, thickness in micrometres, index
    float film_thickness = 0.06;
    float film_ior = 2.4;
    float seed = 0.0;
    float overlap = 0.45;       // perlage: fraction of a spot covered by the next one
    float extent = 16.0;        // perlage: radius of the outermost ring of spots (mm)
    float film_var = 0.0;       // oxide thickness variation across a part (micrometres, peak to peak)
    float scratch = 0.0;        // handling hairlines per square millimetre (about)
    float peel = 0.0;           // slope of the slow waviness left by buffing
    float smudge = 0.0;         // roughness added by skin grease, in patches with ridges
    float uneven = 0.0;         // variation of grain depth from stroke to stroke
};

uint hash_u(uint x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
float hash_i(int i, uint salt) { return float(hash_u(uint(i) * 0x9e3779b9U + salt) >> 8) * (1.0 / 16777216.0); }
float hash_2(int2 c, uint salt) { return float(hash_u(hash_u(uint(c.x) + salt) ^ (uint(c.y) * 0x85ebca6bU)) >> 8) * (1.0 / 16777216.0); }

// slope of a smooth 1D value noise at coordinate q (period 1 between lattice points)
float groove_slope(float q, uint salt) {
    float fq = floor(q);
    int i = int(fq);
    float f = q - fq;
    float a = hash_i(i, salt), b = hash_i(i + 1, salt);
    float c = hash_i(i * 3 + 7, salt ^ 0x5bd1e995U);
    // two octaves: the lattice term and a finer one
    float fine = frac(q * 3.7 + c);
    return (b - a) * 6.0 * f * (1.0 - f) + (hash_i(int(floor(q * 3.7)), salt + 17u) - 0.5) * 0.9 * 6.0 * fine * (1.0 - fine);
}

float value_2d(float2 p, uint salt) {
    float2 fp = floor(p);
    int2 i = int2(fp);
    float2 f = p - fp;
    f = f * f * (3.0 - 2.0 * f);
    float a = hash_2(i, salt), b = hash_2(i + int2(1, 0), salt), c = hash_2(i + int2(0, 1), salt), d = hash_2(i + int2(1, 1), salt);
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}


// Sparse hairline scratches: at most one short straight scratch per cell and layer. Returns the
// slope to add to the normal (part xy) and, in `haze`, how much of the pixel is scratched.
float2 hairlines(float2 p, float footprint, float density, uint salt, out float haze) {
    float2 slope = float2(0.0, 0.0);
    haze = 0.0;
    const float cell = 0.9;
    for (int layer = 0; layer < 3; layer++) {
        uint ls = salt + uint(layer) * 7919u;
        float2 g = p / cell + float2(hash_i(layer, ls), hash_i(layer + 5, ls)) * 7.0;
        float2 fg = floor(g);
        int2 c = int2(fg);
        if (hash_2(c, ls) > density * cell * cell / 3.0) continue;
        float ang = hash_2(c, ls + 1u) * 3.14159265;
        float2 d = float2(cos(ang), sin(ang));
        float2 n = float2(-d.y, d.x);
        float2 q = (g - fg - 0.5 - (float2(hash_2(c, ls + 2u), hash_2(c, ls + 3u)) - 0.5) * 0.3) * cell;
        float half_len = cell * (0.10 + 0.30 * hash_2(c, ls + 4u));
        float width = 0.0012 + 0.0035 * hash_2(c, ls + 5u) * hash_2(c, ls + 6u);
        float along = dot(q, d), across = dot(q, n);
        // a scratch narrower than the pixel is drawn one pixel wide and proportionally fainter
        float w = max(width, 0.6 * footprint);
        float taper = saturate((half_len - abs(along)) / (0.25 * half_len));
        if (abs(across) < w && taper > 0.0) {
            float x = across / w;
            float k = taper * width / w;
            slope += n * (x * (1.0 - abs(x)) * 4.0) * 0.35 * k;
            haze = max(haze, k * (1.0 - abs(x)));
        }
    }
    return slope;
}

// Everything that happens to a finished surface afterwards: buffing waviness, hairlines, skin grease.
void wear(inout float3 nl, inout float rough, float2 p, float footprint, Inputs inputs, uint salt) {
    if (inputs.peel > 0.0) {
        float2 fq = p / 0.22;
        float e = 0.3;
        float h0 = value_2d(fq, salt + 91u), hx = value_2d(fq + float2(e, 0.0), salt + 91u), hy = value_2d(fq + float2(0.0, e), salt + 91u);
        nl.xy += float2(h0 - hx, h0 - hy) / e * inputs.peel;
    }
    if (inputs.scratch > 0.0) {
        float haze;
        float2 s = hairlines(p, footprint, inputs.scratch, salt + 401u, haze);
        nl.xy += s;
        rough = lerp(rough, max(rough, 0.16), haze * 0.6);
    }
    if (inputs.smudge > 0.0) {
        float patch = smoothstep(0.52, 0.72, value_2d(p / 4.3 + 3.1, salt + 77u));
        float warp = value_2d(p / 1.9, salt + 78u) * 2.4 + value_2d(p / 0.7, salt + 79u) * 0.5;
        float ridge = smoothstep(0.25, 0.75, 0.5 + 0.5 * sin(6.2831853 * (length(p - float2(3.0, -2.0)) / 0.46 + warp)));
        float mottle = value_2d(p / 0.13, salt + 80u);
        rough += inputs.smudge * patch * (0.25 + 0.75 * ridge) * (0.6 + 0.4 * mottle);
    }
}

Closure surface(ShadingContext ctx, Inputs inputs) {
    Closure c = {};
    c.base_color = inputs.color;
    c.specular_color = inputs.edge_color;
    c.base_metalness = 1.0;
    c.specular_roughness = inputs.roughness;
    c.specular_roughness_anisotropy = inputs.anisotropy;
    c.thin_film_weight = inputs.film;
    c.thin_film_thickness = inputs.film_thickness;
    c.thin_film_ior = inputs.film_ior;
    float3 p3 = ctx.rest_position;
    float3 n_local = world_normal_to_object(ctx, ctx.unperturbed_normal);
    // pixel footprint in part units, to fade marks the pixel cannot resolve
    float footprint = max(length(ctx.rest_position_dx), length(ctx.rest_position_dy));
    uint salt = uint(inputs.seed * 977.0) + 11u;
    if (inputs.film_var > 0.0) {
        // the oxide grows unevenly: a slow drift over the part and a finer mottle
        float v = value_2d(p3.xy / 0.9 + p3.z * 3.0, salt + 55u) * 0.7 + value_2d(p3.xy / 0.17 + p3.z * 9.0, salt + 56u) * 0.3;
        c.thin_film_thickness = inputs.film_thickness + inputs.film_var * (v - 0.5);
    }
    if (inputs.finish == Finish.plain) {
        if (inputs.peel > 0.0 || inputs.scratch > 0.0 || inputs.smudge > 0.0) {
            // wear lives in the plane of the face: project onto the dominant axis
            float3 an = abs(n_local);
            float2 pw = an.z >= an.x && an.z >= an.y ? p3.xy : (an.x >= an.y ? p3.yz : p3.xz);
            float3 d = float3(0.0, 0.0, 1.0);
            float rough = inputs.roughness;
            wear(d, rough, pw, footprint, inputs, salt);
            float3 ax = an.z >= an.x && an.z >= an.y ? float3(1.0, 0.0, 0.0) : (an.x >= an.y ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0));
            float3 t1 = normalize(ax - n_local * dot(ax, n_local));
            float3 t2 = cross(n_local, t1);
            float3 nl = normalize(n_local + t1 * d.x + t2 * d.y);
            c.geometry_normal = object_normal_to_world(ctx, nl);
            c.specular_roughness = rough;
        }
        return c;
    }

    float3 tangent = float3(1.0, 0.0, 0.0);     // grain direction (part space)
    float q = 0.0;                              // coordinate across the grain, in marks
    float3 tilt = float3(0.0, 0.0, 0.0);        // large-scale form of the cut (part space)
    float pitch = inputs.pitch;
    float pressure = 1.0;                       // depth of this stroke relative to the average
    float coarse_gain = 0.22;                   // share of sparse deeper scratches among the fine ones
    float spot_rough = 0.0;

    if (inputs.finish == Finish.wall) {
        // flanks are drawn along their length: grain follows the contour
        float3 t = cross(float3(0.0, 0.0, 1.0), n_local);
        float lt = length(t);
        if (lt < 0.2) return c;
        tangent = t / lt;
        q = p3.z / pitch;
    } else {
        if (abs(n_local.z) < 0.7) return c;
        float2 p = p3.xy - inputs.centre;
        float r = max(length(p), 1e-5);
        float2 radial = p / r;
        float2 around = float2(-radial.y, radial.x);
        if (inputs.finish == Finish.geneva) {
            float ca = cos(inputs.angle), sa = sin(inputs.angle);
            float2 along = float2(ca, sa), across = float2(-sa, ca);
            float s = dot(p, along), u = dot(p, across);
            float w = inputs.scale;
            float k = floor(u / w);
            float uc = (u / w - k - 0.5) * w;
            float rt = w * 1.35;                           // radius of the rotating tool's trace
            float sn = uc / rt, cs = sqrt(1.0 - sn * sn);
            float2 t2 = -sn * along + cs * across;         // arc tangent
            tangent = float3(t2, 0.0);
            q = (s - rt * cs) / pitch + k * 131.7;
            salt += uint(int(k) * 7 + 1000);
            // each stripe is a very shallow trough, with a crisp edge where the next one overlaps
            tilt = float3(across * (uc / w) * 0.030, 0.0);
        } else if (inputs.finish == Finish.perlage) {
            // Spots are stepped round concentric rings from the edge of the part inward, as the
            // pegwood is walked round a plate; each spot cuts into the ones made before it.
            float a = inputs.scale * 0.5;                  // spot radius
            float step = inputs.scale * (1.0 - inputs.overlap);
            float kf = (inputs.extent - r) / step;
            int k0 = int(floor(kf));
            float th = atan2(p.y, p.x);
            int found = 0;
            float2 centre = p;
            int2 cell = int2(0, 0);
            float spot_r = a;
            for (int dk = 2; dk >= -2 && found == 0; dk--) {            // inner rings were made later
                int k = k0 + dk;
                float rho = inputs.extent - (float(k) + 0.5) * step;
                if (rho < 0.3 * step) continue;
                float n = max(3.0, floor(6.2831853 * rho / step + 0.5));
                float dth = 6.2831853 / n;
                float ph = hash_i(k, salt + 31u) * 6.2831853;
                float fi = (th - ph) / dth;
                int i0 = int(floor(fi));
                for (int di = 2; di >= -2 && found == 0; di--) {        // and each spot after its neighbour
                    int i = i0 + di;
                    int ni = int(n);
                    int iw = ((i % ni) + ni) % ni;
                    int2 id = int2(iw, k);
                    float2 jit = float2(hash_2(id, salt), hash_2(id, salt + 5u)) - 0.5;
                    float ang = ph + (float(i) + 0.5 + jit.x * 0.22) * dth;
                    float rr = rho + jit.y * 0.16 * step;
                    float2 cc = rr * float2(cos(ang), sin(ang));
                    float ai = a * (0.93 + 0.12 * hash_2(id, salt + 6u));
                    if (length(p - cc) < ai) { centre = cc; cell = id; spot_r = ai; found = 1; }
                }
            }
            float2 d = p - centre;
            float rd = max(length(d), 1e-5);
            tangent = float3(-d.y / rd, d.x / rd, 0.0);
            q = rd / pitch + hash_2(cell, salt + 9u) * 50.0;
            // the hand does not press the same every time
            pressure = 0.55 + 0.9 * hash_2(cell, salt + 12u);
            salt += hash_u(uint(cell.x * 73 + cell.y * 9176));
            // the rim of the abrasive leaves a slightly deeper last ring
            float rim = smoothstep(0.80, 0.97, rd / spot_r);
            tilt = float3(-d / rd * rim * 0.004 * pressure, 0.0);
            coarse_gain = 0.035;
            spot_rough = (hash_2(cell, salt + 13u) - 0.5) * 0.05;
        } else if (inputs.finish == Finish.circular) {
            tangent = float3(around, 0.0);
            q = r / pitch;
        } else if (inputs.finish == Finish.sunray) {
            tangent = float3(radial, 0.0);
            float ang = atan2(p.y, p.x);
            float rays = 6.2831853 * max(inputs.scale, 0.2) / pitch;
            q = ang * rays / 6.2831853;
            pitch = pitch * r / max(inputs.scale, 0.2);
        } else if (inputs.finish == Finish.straight) {
            float ca = cos(inputs.angle), sa = sin(inputs.angle);
            tangent = float3(ca, sa, 0.0);
            q = dot(p, float2(-sa, ca)) / pitch;
        } else if (inputs.finish == Finish.snail) {
            // curved rays from the centre: marks follow logarithmic spirals
            float beta = 1.02;                             // angle between ray and radius
            float2 t2 = cos(beta) * radial + sin(beta) * around;
            tangent = float3(t2, 0.0);
            float ang = atan2(p.y, p.x);
            float phase = ang - tan(beta) * log(r);
            float bands = inputs.scale;                    // broad passes of the tool per turn
            float lanes = 6.2831853 * r * cos(beta) / pitch;
            q = phase * lanes / 6.2831853;
            float b = frac(phase * bands / 6.2831853) - 0.5;
            float2 n2 = float2(-t2.y, t2.x);
            tilt = float3(n2 * b * 0.05, 0.0);
        } else if (inputs.finish == Finish.frosted) {
            float2 fq = p / pitch;
            float e = 0.35;
            float h0 = value_2d(fq, salt), hx = value_2d(fq + float2(e, 0.0), salt), hy = value_2d(fq + float2(0.0, e), salt);
            float w = saturate(pitch / max(2.5 * footprint, 1e-6));
            float3 nl = normalize(float3(-(hx - h0) / e * inputs.groove * w, -(hy - h0) / e * inputs.groove * w, 1.0));
            if (n_local.z < 0.0) nl.z = -nl.z;
            c.geometry_normal = object_normal_to_world(ctx, nl);
            c.specular_roughness = lerp(min(1.0, inputs.roughness + 0.45 * inputs.groove), inputs.roughness, w);
            return c;
        }
    }

    // tool marks: tilt the normal about the grain direction
    float3 across3 = normalize(cross(n_local, tangent));
    if (inputs.uneven > 0.0) {
        // strokes of the abrasive differ: slow variation across the grain, slower along it
        float along = dot(p3, tangent);
        pressure *= 1.0 + inputs.uneven * (value_2d(float2(q * pitch / 0.11, along / 1.7), salt + 21u) - 0.5) * 2.0;
    }
    float w = saturate(pitch / max(2.2 * footprint, 1e-6));
    // abrasive scratches come in all sizes: a fine set at the nominal pitch and sparse deeper ones
    float fine = groove_slope(q, salt);
    float coarse = groove_slope(q * 0.137 + 3.3, salt + 3u);
    float wc = saturate(pitch / 0.137 / max(2.2 * footprint, 1e-6));
    // Only part of the grain is drawn as marks even when a pixel could resolve the pitch: real
    // abrasive leaves scratches far finer than any nominal pitch, and those stay in the lobe.
    float slope = (fine * w * 0.34 + coarse * coarse_gain * wc * 0.6) * inputs.groove * pressure;
    float3 nl = n_local + across3 * slope + tilt;
    float rough = lerp(inputs.roughness, inputs.roughness * 0.86, w) + spot_rough;
    if (inputs.peel > 0.0 || inputs.scratch > 0.0 || inputs.smudge > 0.0) {
        float3 d = float3(0.0, 0.0, 1.0);
        float3 an = abs(n_local);
        float2 pw = an.z >= an.x && an.z >= an.y ? p3.xy : (an.x >= an.y ? p3.yz : p3.xz);
        wear(d, rough, pw, footprint, inputs, salt);
        nl += tangent * d.x * 0.5 + across3 * d.y;
    }
    nl = normalize(nl);
    c.geometry_normal = object_normal_to_world(ctx, nl);
    c.geometry_tangent = object_direction_to_world(ctx, normalize(tangent - nl * dot(tangent, nl)));
    // resolved marks carry their own slopes, so the lobe narrows across the grain
    c.specular_roughness = clamp(rough, 0.01, 1.0);
    c.specular_roughness_anisotropy = lerp(inputs.anisotropy, inputs.anisotropy * 0.85, w);
    return c;
}
