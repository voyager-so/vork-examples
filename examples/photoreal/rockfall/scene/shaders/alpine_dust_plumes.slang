// Loop-free, provably bounded 24-impact alpine rockfall dust plumes + thin settling road wisps.
import vork;

struct Inputs {
    float density_scale = 0.50;
    float3 dust_albedo = float3(0.73, 0.70, 0.65);
    float anisotropy = 0.38;
};

// Punchy slope/fence/low-flyby impact plume
float slope_puff(float3 wp, float t, float4 pt, float4 pr) {
    float age = t - pt.w;
    float active = step(0.0, age) * step(age, pr.z);
    float a = max(age, 0.0);
    float expand = pr.x + min(a, 2.2) * 1.05;
    float3 drift = float3(a * 0.65, min(a * 0.72, 2.05) - 0.05 * a * a, a * pr.w);
    float3 dp = wp - (pt.xyz + drift);
    float u = saturate(length(dp) / expand);
    float radial = (1.0 - u * u);
    radial = radial * radial;
    float rise = smoothstep(0.0, 0.15, a);
    float fade = 1.0 - smoothstep(0.28 * pr.z, pr.z, a);
    return active * pr.y * radial * rise * fade;
}

// Compact road/barrier impact kick: rises briefly, stops growing, drifts & settles back to tarmac
float road_puff(float3 wp, float t, float4 pt, float4 pr) {
    float age = t - pt.w;
    float active = step(0.0, age) * step(age, pr.z);
    float a = max(age, 0.0);
    float expand = pr.x + min(a, 1.35) * 0.52;
    // Brief upward kick then gravitational settle downward + sideways valley breeze
    float y_arc = min(a * 0.55, 0.85) - 0.24 * max(a - 0.65, 0.0);
    float3 drift = float3(a * 0.35, y_arc, a * pr.w);
    float3 dp = wp - (pt.xyz + drift);
    // Flatten slightly vertically as dust settles onto road
    dp.y *= 1.25;
    float u = saturate(length(dp) / expand);
    float radial = (1.0 - u * u);
    radial = radial * radial;
    float rise = smoothstep(0.0, 0.14, a);
    float fade = 1.0 - smoothstep(0.18 * pr.z, pr.z, a);
    return active * pr.y * radial * rise * fade;
}

// Loop-free 3-octave billowing rock-dust turbulence drifting with valley breeze
float billow_turb(float3 p, float t) {
    float3 q = p - float3(t * 0.55, -t * 0.12, -t * 0.65);
    float o1 = sin(q.x * 0.82 + sin(q.z * 0.72)) * cos(q.y * 0.92 + cos(q.x * 0.60));
    float o2 = sin(q.z * 1.92 - q.y * 1.55 + o1 * 1.35) * cos(q.x * 1.78 + q.z * 1.22);
    float o3 = sin(q.x * 3.65 + q.y * 3.25 - q.z * 2.95 + o2 * 1.05);
    return 0.5 + 0.28 * o1 + 0.14 * o2 + 0.08 * o3;
}

MediumCoefficients medium(MediumContext c, Inputs i) {
    float3 wp = c.world_position;
    float t = c.time;

    float sum_slope = 0.0;
    sum_slope += slope_puff(wp, t, float4(-16.082, 20.820, -1.174, 2.383), float4(2.145, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(-14.160, 20.091, -3.235, 2.883), float4(2.150, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(-12.801, 18.508, -1.171, 2.958), float4(2.044, 0.340, 3.372, 0.280));
    sum_slope += slope_puff(wp, t, float4(-9.945, 16.200, -0.683, 3.233), float4(2.150, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(-13.156, 18.679, -0.052, 3.467), float4(1.938, 0.340, 3.247, 0.280));
    sum_slope += slope_puff(wp, t, float4(-4.394, 12.566, -2.068, 3.850), float4(2.150, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(-3.891, 11.895, -0.707, 4.150), float4(2.150, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(-9.954, 16.152, 0.715, 4.167), float4(2.150, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(1.222, 9.587, -2.043, 4.367), float4(2.150, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(-0.950, 10.337, -0.559, 4.475), float4(2.150, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(-0.920, 10.089, -1.306, 4.833), float4(2.150, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(14.697, 1.099, 3.977, 5.117), float4(2.138, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(13.769, 1.681, -0.898, 5.967), float4(2.150, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(10.662, 3.436, 0.897, 6.067), float4(2.150, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(14.187, 0.824, 3.838, 6.267), float4(2.150, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(17.589, 1.317, -0.650, 6.383), float4(2.150, 0.340, 3.400, 0.280));
    sum_slope += slope_puff(wp, t, float4(14.724, 1.089, 1.767, 6.558), float4(2.150, 0.340, 3.400, 0.280));

    float sum_road = 0.0;
    sum_road += road_puff(wp, t, float4(22.245, 0.866, -1.524, 6.833), float4(1.520, 0.072, 2.850, -0.450));
    sum_road += road_puff(wp, t, float4(16.165, 1.013, 1.736, 6.867), float4(1.550, 0.072, 2.850, -0.450));
    sum_road += road_puff(wp, t, float4(22.613, 0.858, -4.592, 6.942), float4(1.402, 0.072, 2.673, -0.450));
    sum_road += road_puff(wp, t, float4(15.274, 1.088, -5.980, 7.242), float4(1.518, 0.072, 2.850, -0.450));
    sum_road += road_puff(wp, t, float4(18.969, 1.078, 3.372, 7.325), float4(1.490, 0.072, 2.809, -0.450));
    sum_road += road_puff(wp, t, float4(18.436, 1.503, 1.117, 7.842), float4(1.550, 0.072, 2.850, -0.450));
    sum_road += road_puff(wp, t, float4(18.707, 1.225, 1.050, 8.908), float4(1.482, 0.072, 2.798, -0.450));

    // Thin, patchy sunlit road dust veil: peaks right after barrier crash (t=7.35s),
    // then visibly drifts sideways and settles lower & thinner through t=10.25s!
    float settle_u = smoothstep(7.55, 10.25, t);
    float road_env = smoothstep(6.75, 7.35, t) * lerp(1.0, 0.24, settle_u);
    float veil_top = lerp(2.65, 1.35, settle_u);
    float in_road_x = smoothstep(13.8, 16.2, wp.x) * (1.0 - smoothstep(22.2, 24.2, wp.x));
    float in_road_y = smoothstep(-0.15, 0.28, wp.y) * (1.0 - smoothstep(veil_top * 0.55, veil_top, wp.y));
    float in_road_z = smoothstep(-10.5, -5.5, wp.z) * (1.0 - smoothstep(2.5, 5.5, wp.z));
    float veil_d = road_env * in_road_x * in_road_y * in_road_z * 0.022;

    float turb = billow_turb(wp, t);
    float shaped_slope = smoothstep(0.28, 0.78, turb);
    float shaped_road  = smoothstep(0.38, 0.84, turb);

    // Keep immediate 8.5 m in front of cam_road ([18.9, 1.38, 11.4]) crystal clear so hero boulders stay crisp & dark!
    float cam_clear = smoothstep(6.5, 11.5, length(wp - float3(18.9, 1.38, 11.4)));

    // Also taper lingering upper-slope dust during road shot so background cliff & sign stay readable
    float road_shot_taper = lerp(1.0, 0.35, smoothstep(6.70, 7.80, t));
    float total_d = (sum_slope * shaped_slope * road_shot_taper
                     + (sum_road + veil_d) * shaped_road * lerp(0.05, 1.0, cam_clear)) * i.density_scale;
    float d = min(total_d, 0.21);

    MediumCoefficients m = {};
    m.scattering = d * i.dust_albedo;
    m.absorption = d * (float3(1.0) - i.dust_albedo) * 0.55;
    m.anisotropy = i.anisotropy;
    return m;
}
