static const float TAU = 6.28318530718;
float xc(float s) { return CA * sin(TAU * s / CL + CPH); }
float xc1(float s) { return CA * TAU / CL * cos(TAU * s / CL + CPH); }
float camu(float t) { return 1.1 + 0.2 * sin(0.55 * t + 0.4); }
float fogl(float z, float b, float B) { return (saturate((z - b * 0.82) / (b * 0.18)) > B) ? 1.0 : 0.0; }
int fog_level(float z, float B) { return int(fogl(z, FB0, B) + fogl(z, FB1, B) + fogl(z, FB2, B)); }
float seam(float v, float B) { float i = floor(v); float f = v - i; return i + ((f > 0.8 && (f - 0.8) / 0.2 > B) ? 1.0 : 0.0); }
float3 ramp(int r, int l) { return RAMP(r * 4 + l); }
int b2(int a, int b) { return (a == 0) ? (b == 1 ? 3 : 0) : (b == 1 ? 1 : 2); }
float bayer(int x, int y) { return (float(4 * b2(x & 1, y & 1) + b2((x >> 1) & 1, (y >> 1) & 1)) + 0.5) / 16.0; }
float h32(int x, int y, int f) {
    uint h = (uint(x) * 1973u + uint(y) * 9277u + uint(f) * 26699u) | 1u;
    h = h ^ (h >> 13); h = h * 1274126177u; h = h ^ (h >> 16);
    return float(h & 0xffffu) / 65535.0;
}
int size_index(float hp) {
    if (hp < 40.5) return max(0, int(floor(hp + 0.5)) - 2);
    if (hp < H5 * 1.0488) return 38 + int(floor(log(hp / 40.0) / log(1.05) + 0.5));
    return 38 + N5 + int(floor(log(hp / H5) / log(1.1) + 0.5));
}

float4 composite(CompositeContext c, Inputs i) {
    int2 p = int2(floor(c.uv * c.size));
    int px = p.x; int py = p.y;
    float t = i.t;
    float B = bayer(px, py);
    float s0 = S0 + V * t;
    float uc = camu(t);
    float camh = CAMH;
    float cx = CX;
    float th = xc1(s0);
    float b0 = xc(s0);
    int skyoff = int(floor(FOC * th + 0.5)) + int(SKYCX) - int(cx);
    float3 col = float3(0.0, 0.0, 0.0);

    if (py < int(HZ)) {
        int sh = (py >= int(HZ) - 4) ? int(round(sin(float(py) * 2.7 + t * 6.0) * 0.8)) : 0;
        col = compositor_load(i.sky, int2(clamp(px + skyoff + sh, 0, SKYW - 1), py)).rgb;
    } else {
        float dy = float(py) + 0.5 - HZ;
        float z = camh * FOC / max(dy, 0.5);
        float u = (float(px) + 0.5 - cx) * z / FOC + uc - (xc(s0 + z) - b0 - z * th);
        float s = s0 + z;
        int lvl = fog_level(z, B);
        float fs = s / 12.0 - floor(s / 12.0);
        float mw = 0.5 * z / FOC;
        int surf = -1;
        bool asph = abs(u) <= 4.0 || (u >= -13.6 && u <= -6.4);
        if (asph) surf = 0;
        bool yellow = abs(u + 6.7) < max(0.08, mw);
        bool line = (abs(u) < max(0.075, mw) && fs < 0.42) || abs(abs(u) - 3.45) < max(0.075, mw) || yellow
                 || (abs(u + 10.0) < max(0.075, mw) && fs < 0.42) || abs(u + 13.4) < max(0.075, mw);
        if (asph && line) surf = 1;
        if (asph && yellow) surf = 2;
        bool kerb = (u > 4.0 && u < 4.2) || (u > -4.1 && u < -3.9) || (u > -6.4 && u < -6.2) || (u > -13.8 && u < -13.6);
        bool side = (u >= 4.2 && u <= WALLR) || (u >= WALLL && u <= -13.8);
        float fj = s / 3.0 - floor(s / 3.0);
        if (side) surf = (fj < 0.06) ? 3 : 4;
        if (u > -6.2 && u < -4.1) surf = 5;
        if (kerb) surf = 3;

        // shadows and pools
        float a = SUNA - th;
        float sa = sin(a); float ca = cos(a);
        bool shade = false;
        bool crown = false;
        float lit = 0.0;
        for (int k = 0; k < NINST; k++) {
            float4 I = INST(k);
            if (IVEL(k) != 0.0) continue;
            float ps = I.z;
            if (ps < s0 - 60.0 || ps > s0 + 420.0) continue;
            if (I.x < 2.5) {
                float L = I.w * 3.6;
                float ta = (ps - s) / ca;
                float ul = I.y - sa * ta;
                bool on = ta > 0.0 && ta < L && abs(u - ul) < max(0.17, mw);
                float ex = (ta - L) / 2.6; float ey = (u - ul) / 1.3;
                float lobe = abs(cos(2.5 * atan2(ey, ex)));
                bool cr = sqrt(ex * ex + ey * ey) < 0.3 + 0.7 * lobe * lobe * lobe;
                if (on && z < 220.0) shade = true;
                if (cr && !on && z < 220.0) crown = true;
            } else if (I.x < 3.5) {
                float lu = I.y + 0.3 * I.w;
                float rx = (u - lu) / 5.0; float ry = (s - ps) / 7.5;
                lit = max(lit, saturate(1.0 - sqrt(rx * rx + ry * ry)));
            }
        }
        bool roadish = surf == 0 || surf == 1 || surf == 2;
        bool sidew = surf == 4;
        float zc = s - s0 - CARZ;
        float tc = -zc / ca;
        float ucar = CARU - sa * tc;
        bool carsh = tc > 0.0 && tc < 7.0 + 2.0 * B && abs(u - ucar) < 0.85;
        bool under = zc > -0.2 && zc < 4.3 && abs(u - CARU) < 0.95;
        float sx = zc / 2.2; float sy = (u - CARU) / 1.2;
        float spill = (zc < 0.0) ? saturate(1.0 - sqrt(sx * sx + sy * sy)) : 0.0;
        int lq = int(clamp(seam(lit * 2.2, B), 0.0, 2.0));
        if (roadish && surf == 0 && lq == 1) surf = 7;
        else if (roadish && surf == 0 && lq == 2) surf = 8;
        if (roadish && surf == 1 && lq >= 1) surf = 9;
        if ((surf == 0 || surf == 7 || surf == 8) && (shade || carsh)) surf = 6;
        if ((surf == 0 || surf == 7 || surf == 8) && crown) surf = 18;
        if (sidew && (shade || crown)) surf = 10;
        {
            int kb = int(floor(s / 43.0));
            float hk = h32(kb, 7, 0); float hl = h32(kb, 11, 0); float hu = h32(kb, 13, 0);
            float ps0 = float(kb) * 43.0 + 6.0;
            bool patch = hk < 0.55 && s > ps0 && s < ps0 + 4.0 + 10.0 * hl && u > 0.3 + 1.2 * hu && u < 1.6 + 1.6 * hu;
            if (surf == 0 && patch) surf = 19;
        }
        int sq = int(clamp(seam(spill * 1.6, B), 0.0, 1.0));
        if (roadish && sq == 1) surf = 11;
        if (roadish && sq == 2) surf = 12;
        if (roadish && under) surf = 13;
        {
            float s_lo = s0 + camh * FOC / (dy + 0.5);
            float s_hi = s0 + camh * FOC / max(dy - 0.5, 0.05);
            bool stud_row = floor(s_hi / 12.0) != floor((s_lo - 0.3) / 12.0);
            bool on_line = abs(u - 3.45) < max(0.06, mw) || abs(u) < max(0.06, mw);
            if (stud_row && on_line && z > 6.0 && z < 70.0 && !under) surf = 20;
        }

        bool done = false;
        for (int w = 0; w < 2; w++) {
            float Uw = (w == 0) ? WALLR : WALLL;
            bool beyond = (w == 0) ? (u > Uw) : (u < Uw);
            float du = u - uc;
            float lam = (Uw - uc) / ((abs(du) < 1e-6) ? 1e-6 : du);
            float hgt = camh * (1.0 - lam);
            if (!(beyond && hgt < RAIL1 && lam > 0.0)) continue;
            float zw = lam * z;
            float sw = s0 + zw;
            float fp = sw / POST - floor(sw / POST);
            int face = (w == 0) ? 14 : 16; int rail = face + 1;
            int wl = fog_level(zw, B);
            if (hgt < PAR) { col = ramp((hgt >= PAR - 0.07) ? rail : face, wl); done = true; }
            else if (hgt >= RAIL0) { col = ramp(rail, wl); done = true; }
            else if (fp < 0.09) { col = ramp(face, wl); done = true; }
        }
        if (!done) {
            if (surf >= 0) col = ramp(surf, lvl);
            else {
                float amp = min(4.0, 1.0 + dy * 0.06);
                int wv = int(round(amp * sin(float(py) * 1.31 + t * 2.4 + sin(float(py) * 0.37) * 2.0)));
                col = compositor_load(i.refl, int2(clamp(px + skyoff + wv, 0, SKYW - 1), clamp(py - int(HZ), 0, REFLH - 1))).rgb;
                float xs = cx + FOC * SUNA - FOC * th;
                float d = abs(float(px) + 0.5 - xs) / (2.0 + dy * 0.55);
                float hv = h32(px, py, int(floor(t * 8.0)));
                float psun = 0.7 * exp(-d * d * 1.2);
                if (hv < psun) col = (d < 0.45) ? C_w13 : ((d < 1.0) ? C_w12 : C_w11);
                else if (hv > 0.985 && dy > 3.0) col = C_w7;
            }
        }
    }

    // roadside sprites: nearest opaque texel wins
    float zb = 1e9;
    for (int k = 0; k < NINST; k++) {
        float4 I = INST(k);
        float zz = I.z + IVEL(k) * t - s0;
        if (zz < ZMIN || zz > ZMAX || zz >= zb) continue;
        int ki = int(I.x + 0.5);
        int si = size_index(I.w * FOC / zz);
        if (si > TCOUNT(ki)) continue;
        si = min(si, TCOUNT(ki) - 1);
        int e = TBASE(ki) + si;
        int4 r = TB(e); int2 an = TA(e);
        float bx = cx + (I.y + (xc(s0 + zz) - b0 - zz * th) - uc) * FOC / zz;
        float by = HZ + camh * FOC / zz;
        int x0 = int(floor(bx + 0.5)) - an.x;
        int y0 = int(floor(by + 0.5)) - an.y;
        int lx = px - x0; int ly = py - y0;
        if (ki < 3) {   // wind: rows shear sideways, more towards the crown
            float sw = sin(1.1 * t + I.z * 0.37) * float(r.w) * 0.022;
            float q = 1.0 - float(ly) / float(r.w);
            lx -= int(round(sw * q * q));
        }
        if (lx < 0 || ly < 0 || lx >= r.z || ly >= r.w) continue;
        float4 tx = compositor_load(i.atlas, int2(r.x + lx, r.y + ly));
        if (tx.a > 0.5) { col = tx.rgb / tx.a; zb = zz; }
    }

    // the canvas (hero car), sampled at the centre of this pixel's 5x5 block
    float4 cv = compositor_load(i.canvas, int2(px * BLOCK + BLOCK / 2, py * BLOCK + BLOCK / 2));
    if (cv.a > 0.5) col = cv.rgb / cv.a;

    float f = min(1.0, min(t / 0.8, (DUR - t) / 0.9));
    if (B > f) col = float3(0.0, 0.0, 0.0);
    return float4(col, 1.0);
}
