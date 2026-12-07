import math
import numpy as np
from PIL import Image

def srgb_to_linear(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def generate_mural(cols=128, rows=94):
    """
    Generate sRGB (rows, cols, 3) artwork for the 12,032-domino mega-field:
    'Sunrise Over Alpine Peaks & Mirror Lake'.
    Row 0 = bottom (z=0, lake foreground, wave starts here!)
    Row rows-1 = top (z=max, twilight sky, wave finishes here!)
    """
    img = np.zeros((rows, cols, 3), dtype=np.float32)

    # Rich, high-saturation enamel domino palette (no muddy grey mixes!)
    c_zenith     = np.array([0.07, 0.11, 0.30])  # deep midnight indigo
    c_sky_violet = np.array([0.28, 0.17, 0.44])  # twilight plum-violet
    c_sky_coral  = np.array([0.86, 0.28, 0.25])  # rich vermilion-coral
    c_sky_amber  = np.array([0.97, 0.56, 0.16])  # vivid sunrise tangerine
    c_sky_gold   = np.array([1.00, 0.84, 0.38])  # radiant horizon gold
    c_sun_core   = np.array([1.00, 0.96, 0.72])  # bright pale gold sun core
    c_sun_mid    = np.array([1.00, 0.74, 0.20])  # golden sun mid
    c_sun_rim    = np.array([0.96, 0.32, 0.12])  # crisp vermilion sun rim
    c_cloud_lit  = np.array([1.00, 0.86, 0.62])  # warm peach cloud highlight
    c_cloud_shad = np.array([0.64, 0.25, 0.34])  # rose-plum cloud underside

    c_far_mtn_s  = np.array([0.24, 0.20, 0.42])  # distant purple-indigo range
    c_far_mtn_l  = np.array([0.74, 0.38, 0.34])  # sunlit distant ridge

    c_mtn_dark   = np.array([0.08, 0.12, 0.26])  # deep indigo mountain shadow
    c_mtn_mid    = np.array([0.16, 0.25, 0.46])  # crisp cobalt rock face
    c_mtn_warm   = np.array([0.82, 0.38, 0.24])  # alpenglow sunlit granite
    c_snow_lit   = np.array([0.99, 0.94, 0.84])  # warm sunlit snow cap
    c_snow_shad  = np.array([0.56, 0.72, 0.92])  # crisp glacier-blue snow shadow

    c_lake_deep  = np.array([0.05, 0.15, 0.26])  # deep alpine lake navy
    c_lake_mid   = np.array([0.08, 0.32, 0.42])  # vibrant cerulean-teal water
    c_lake_refl  = np.array([0.98, 0.58, 0.16])  # rich amber reflection
    c_lake_hi    = np.array([1.00, 0.90, 0.52])  # bright gold shimmer
    c_pine_dark  = np.array([0.05, 0.14, 0.13])  # deep forest pine
    c_pine_lit   = np.array([0.14, 0.34, 0.22])  # sunlit emerald pine crown
    c_border     = np.array([0.94, 0.89, 0.78])  # crisp warm cream frame border

    sun_u, sun_v = 0.48, 0.56
    sun_r = 0.145
    aspect = cols / float(rows)
    lake_v = 0.33

    def far_ridge(u):
        return (0.48
                + 0.08 * math.exp(-((u - 0.16) / 0.14) ** 2)
                + 0.09 * math.exp(-((u - 0.84) / 0.15) ** 2)
                + 0.03 * math.sin(u * 21.0))

    def left_peak(u):
        # Asymmetric jagged Matterhorn-style left massif (peak at u=0.22, secondary horn at u=0.35)
        p1 = 0.75 - abs(u - 0.21) * 1.42
        p2 = 0.58 - abs(u - 0.05) * 1.15
        p3 = 0.54 - abs(u - 0.35) * 1.35
        return max(p1, p2, p3, 0.20)

    def right_peak(u):
        # Taller grand right peak at u=0.75 with shoulder at u=0.91 and spur at u=0.61
        p1 = 0.82 - abs(u - 0.75) * 1.36
        p2 = 0.62 - abs(u - 0.92) * 1.18
        p3 = 0.57 - abs(u - 0.60) * 1.35
        return max(p1, p2, p3, 0.20)

    # Pine tree profile along left and right foreground banks
    def pine_height(u):
        h = 0.0
        # 5 distinct stylized pine silhouettes on left, 5 on right
        trees = [
            (0.04, 0.23, 0.055), (0.09, 0.20, 0.048), (0.14, 0.16, 0.045), (0.19, 0.12, 0.040), (0.24, 0.08, 0.035),
            (0.96, 0.24, 0.055), (0.91, 0.20, 0.048), (0.86, 0.16, 0.044), (0.81, 0.12, 0.040), (0.76, 0.08, 0.035),
        ]
        for tu, th, tw in trees:
            du = abs(u - tu)
            if du < tw:
                # Tiered pine shape
                tri = th * (1.0 - du / tw)
                h = max(h, tri)
        return h

    for r in range(rows):
        v = (r + 0.5) / rows
        for c in range(cols):
            u = (c + 0.5) / cols

            # Crisp 2-domino frame border around perimeter
            if r < 2 or r >= rows - 2 or c < 2 or c >= cols - 2:
                img[r, c] = c_border
                continue

            du = (u - sun_u) * aspect
            dv = (v - sun_v)
            dist_sun = math.hypot(du, dv)
            ang = math.atan2(dv, du)

            # 1. VIBRANT BANDED SUNRISE SKY (using radial distance + altitude, zero muddy greys!)
            sky_param = 0.65 * ((v - lake_v) / (1.0 - lake_v)) + 0.35 * min(1.0, dist_sun / 0.85)
            # Add subtle graphic sunbeam rays radiating outward
            ray = math.cos(ang * 12.0)
            if ray > 0.35 and dist_sun > sun_r + 0.02 and v > lake_v:
                sky_param = max(0.0, sky_param - 0.075 * math.exp(-dist_sun * 1.1))

            if sky_param > 0.72:
                t = min(1.0, (sky_param - 0.72) / 0.28)
                col = c_sky_violet * (1 - t) + c_zenith * t
            elif sky_param > 0.50:
                t = (sky_param - 0.50) / 0.22
                col = c_sky_coral * (1 - t) + c_sky_violet * t
            elif sky_param > 0.28:
                t = (sky_param - 0.28) / 0.22
                col = c_sky_amber * (1 - t) + c_sky_coral * t
            else:
                t = max(0.0, sky_param / 0.28)
                col = c_sky_gold * (1 - t) + c_sky_amber * t

            # Stylized horizontal sunrise clouds high left & high right
            for cu, cv, cw, ch in [(0.19, 0.85, 0.13, 0.026), (0.83, 0.88, 0.12, 0.024), (0.56, 0.83, 0.09, 0.020)]:
                dd = ((u - cu) / cw) ** 2 + ((v - cv) / ch) ** 2
                if dd < 1.0:
                    col = c_cloud_lit if (v < cv) else c_cloud_shad

            # 2. BLAZING SUN DISC
            if dist_sun < sun_r:
                frac = dist_sun / sun_r
                if frac < 0.55:
                    col = c_sun_core
                elif frac < 0.82:
                    t = (frac - 0.55) / 0.27
                    col = c_sun_core * (1 - t) + c_sun_mid * t
                else:
                    col = c_sun_rim
            elif dist_sun < sun_r + 0.020:
                col = c_sky_gold

            # 3. DISTANT RANGE
            vf = far_ridge(u)
            if v < vf and v >= lake_v:
                col = c_far_mtn_l if (v > vf - 0.026) else c_far_mtn_s

            # 4. MAIN ALPINE PEAKS
            vl = left_peak(u)
            vr = right_peak(u)

            if v < vl and v >= lake_v:
                ridge_u = 0.21 + (0.75 - v) * 0.11
                is_sunlit = (u > ridge_u) or (u > 0.35 and v < 0.54)
                snow_line = 0.55 + 0.035 * math.sin(u * 30.0)
                if v > snow_line:
                    col = c_snow_lit if is_sunlit else c_snow_shad
                else:
                    if is_sunlit:
                        t_hi = max(0.0, min(1.0, (v - lake_v) / (snow_line - lake_v)))
                        col = c_mtn_mid * (1 - 0.72 * t_hi) + c_mtn_warm * (0.72 * t_hi)
                    else:
                        col = c_mtn_dark if (u < ridge_u - 0.045) else c_mtn_mid

            if v < vr and v >= lake_v:
                ridge_u = 0.75 - (0.82 - v) * 0.11
                is_sunlit = (u < ridge_u) or (u < 0.60 and v < 0.57)
                snow_line = 0.58 + 0.035 * math.cos(u * 27.0)
                if v > snow_line:
                    col = c_snow_lit if is_sunlit else c_snow_shad
                else:
                    if is_sunlit:
                        t_hi = max(0.0, min(1.0, (v - lake_v) / (snow_line - lake_v)))
                        col = c_mtn_mid * (1 - 0.72 * t_hi) + c_mtn_warm * (0.72 * t_hi)
                    else:
                        col = c_mtn_dark if (u > ridge_u + 0.045) else c_mtn_mid

            # 5. MIRROR LAKE & GOLDEN RIPPLES
            if v < lake_v:
                t_depth = v / lake_v
                col = c_lake_deep * (1 - t_depth) + c_lake_mid * t_depth

                # Reflected dark peaks
                v_ref = lake_v + (lake_v - v) * 1.1
                if v_ref < max(vl, vr):
                    col = col * 0.65

                # Golden sun reflection path
                ripple_w = 0.048 + 0.13 * (1.0 - t_depth) + 0.024 * math.sin(v * 92.0)
                if abs(u - sun_u) < ripple_w:
                    bar = math.sin(v * 112.0 + 0.7 * math.sin(u * 22.0))
                    if bar > -0.25:
                        core = 1.0 - abs(u - sun_u) / ripple_w
                        col = c_lake_refl * (1 - 0.65 * core) + c_lake_hi * (0.65 * core)

                # Crisp shoreline glimmer
                if v > lake_v - 0.014:
                    col = c_sky_gold * 0.6 + col * 0.4

                # Layered pine silhouettes on bottom corners
                ph = pine_height(u)
                if v < ph:
                    col = c_pine_lit if (v > ph - 0.025) else c_pine_dark

            img[r, c] = np.clip(col, 0.0, 1.0)

    return img

if __name__ == "__main__":
    srgb = generate_mural(128, 94)
    tile_w, tile_h, gap_x = 8, 9, 2
    H_px = 94 * tile_h
    W_px = 128 * (tile_w + gap_x)
    canvas = np.full((H_px, W_px, 3), 38, dtype=np.uint8)
    for r in range(94):
        py = (93 - r) * tile_h
        for c in range(128):
            px = c * (tile_w + gap_x)
            rgb = (np.clip(srgb[r, c], 0, 1) * 255).astype(np.uint8)
            canvas[py:py+tile_h-1, px:px+tile_w] = rgb
    Image.fromarray(canvas).save("work/art/mural_preview_v2.png")
    print("Saved work/art/mural_preview_v2.png")
