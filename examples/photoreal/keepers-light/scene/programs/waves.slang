// The storm sea. ocean_point() is the displaced surface point for a rest position; scene/waves.py surface() is
// its Python twin (without the fade), used for the boat and the spray timing. Keep them identical.
import wavetable;

static const float GRAV = 9.81;

// lod: shortest wavelength the caller can resolve (metres); shorter waves fade out instead of aliasing.
float wave_weight(float k, float lod)
{
    float lam = 6.2831853 / k;
    return smoothstep(lod, 2.0 * lod, lam);
}

float3 ocean_point(float2 x0, float t, float lod)
{
    float3 p = float3(x0.x, 0.0, x0.y);
    for (uint i = 0u; i < WAVE_N; i++)
    {
        float4 w = WAVE_A[i];
        float2 b = WAVE_B[i];
        float a = w.w * wave_weight(w.z, lod);
        float th = w.z * (w.x * x0.x + w.y * x0.y) - sqrt(GRAV * w.z) * t + b.x;
        float s = sin(th);
        float c = cos(th);
        p.y += a * c;
        p.x -= b.y * a * w.x * s;
        p.z -= b.y * a * w.y * s;
    }
    return p;
}

// Jacobian of the horizontal displacement (< 1 squeezed toward a crest, < 0 folded) from the displacement waves.
float ocean_jacobian(float2 x0, float t, float lod)
{
    float jxx = 1.0, jzz = 1.0, jxz = 0.0;
    for (uint i = 0u; i < WAVE_N; i++)
    {
        float4 w = WAVE_A[i];
        float2 b = WAVE_B[i];
        float a = w.w * wave_weight(w.z, lod);
        float th = w.z * (w.x * x0.x + w.y * x0.y) - sqrt(GRAV * w.z) * t + b.x;
        float qak = b.y * a * w.z * cos(th);
        jxx -= qak * w.x * w.x;
        jzz -= qak * w.y * w.y;
        jxz -= qak * w.x * w.y;
    }
    return jxx * jzz - jxz * jxz;
}

struct SeaFrame
{
    float3 normal;
    float3 tangent;     // major axis of the unresolved slope spread, in the surface
    float alpha_t;      // GGX alpha along tangent / across it, from the base plus the filtered-out slope variance
    float alpha_b;
    float height;
    float jacobian;     // < 1 where the surface is squeezed toward a crest; < 0 folds (breaking)
    float crest;        // 0..1 how close to the top of the local crest
    float lost;         // filtered-out slope variance (both axes), for foam and glow filtering
};

// Fraction of a wave the pixel can show: footprint measured along the wave's own direction (rest-space metres).
float shade_weight(float2 d, float k, float2 rdx, float2 rdy)
{
    float lam = 6.2831853 / k;
    float fp = max(max(abs(dot(rdx, d)), abs(dot(rdy, d))), 1e-4);
    return smoothstep(0.3 * fp, 1.2 * fp, lam);
}

// Analytic tangent frame of the displaced surface plus normal-only detail waves. Every wave the pixel cannot
// resolve is removed from the normal and its slope variance (a k)^2 / 2 along its direction is added to a 2x2
// covariance (LEAN-style), which becomes anisotropic roughness: distant water turns rough, not mirror-smooth.
SeaFrame ocean_frame(float2 x0, float2 rdx, float2 rdy, float t, float lod, float detail_gain, float patch, float alpha0)
{
    float jxx = 1.0, jzz = 1.0, jxz = 0.0;
    float sx = 0.0, sz = 0.0;
    float h = 0.0;
    float amp = 0.0;
    float cxx = 0.0, czz = 0.0, cxz = 0.0;
    float gxx = 1.0, gzz = 1.0, gxz = 0.0;
    for (uint i = 0u; i < WAVE_N; i++)
    {
        float4 w = WAVE_A[i];
        float2 b = WAVE_B[i];
        float wg = wave_weight(w.z, lod);
        float ws = shade_weight(w.xy, w.z, rdx, rdy);
        float th = w.z * (w.x * x0.x + w.y * x0.y) - sqrt(GRAV * w.z) * t + b.x;
        float s = sin(th);
        float c = cos(th);
        float a = w.w * ws;
        float qak = b.y * a * w.z;
        jxx -= qak * w.x * w.x * c;
        jzz -= qak * w.y * w.y * c;
        jxz -= qak * w.x * w.y * c;
        sx -= a * w.z * w.x * s;
        sz -= a * w.z * w.y * s;
        float ag = w.w * wg;
        float qg = b.y * ag * w.z * c;
        gxx -= qg * w.x * w.x;
        gzz -= qg * w.y * w.y;
        gxz -= qg * w.x * w.y;
        h += ag * c;
        amp += ag;
        float v = (1.0 - ws * ws) * 0.5 * (w.w * w.z) * (w.w * w.z);
        cxx += v * w.x * w.x;
        czz += v * w.y * w.y;
        cxz += v * w.x * w.y;
    }
    float3 tx = float3(jxx, sx, jxz);
    float3 tz = float3(jxz, sz, jzz);
    float dsx = 0.0, dsz = 0.0;
    float djac = 0.0;
    for (uint i = 0u; i < DETAIL_N; i++)
    {
        float4 w = DETAIL_A[i];
        float2 b = DETAIL_B[i];
        float ws = shade_weight(w.xy, w.z, rdx, rdy);
        // Gusts and rain make the short ripples patchy: `patch` scales the waves shorter than a metre.
        float a = w.w * detail_gain * lerp(1.0, patch, smoothstep(1.5, 0.6, 6.2831853 / w.z));
        float th = w.z * (w.x * x0.x + w.y * x0.y) - sqrt(GRAV * w.z) * t + b.x;
        float s = sin(th);
        float c = cos(th);
        dsx -= ws * a * w.z * w.x * s;
        dsz -= ws * a * w.z * w.y * s;
        djac -= ws * b.y * a * w.z * c;
        float v = (1.0 - ws * ws) * 0.5 * (a * w.z) * (a * w.z);
        cxx += v * w.x * w.x;
        czz += v * w.y * w.y;
        cxz += v * w.x * w.y;
    }
    tx.y += dsx;
    tz.y += dsz;
    SeaFrame f;
    f.normal = normalize(cross(tz, tx));
    f.height = h;
    f.jacobian = gxx * gzz - gxz * gxz + djac;
    f.crest = saturate(0.5 + 0.5 * h / max(amp * 0.55, 1e-3));
    // Principal axes of the lost-slope covariance.
    float tr = cxx + czz;
    float det = cxx * czz - cxz * cxz;
    float disc = sqrt(max(0.25 * tr * tr - det, 0.0));
    float l1 = 0.5 * tr + disc;
    float l2 = max(0.5 * tr - disc, 0.0);
    float2 e1 = abs(cxz) > 1e-9 ? normalize(float2(l1 - czz, cxz)) : (cxx >= czz ? float2(1.0, 0.0) : float2(0.0, 1.0));
    f.alpha_t = sqrt(alpha0 * alpha0 + 2.0 * l1);
    f.alpha_b = sqrt(alpha0 * alpha0 + 2.0 * l2);
    float3 t3 = float3(e1.x, 0.0, e1.y);
    f.tangent = normalize(t3 - f.normal * dot(t3, f.normal));
    f.lost = tr;
    return f;
}
