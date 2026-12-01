"""The one palette for Miami v2 (dusk). Every pixel in the clip is one of these colours: the sprites and sky are
drawn with them, and the compositor program only ever returns them (or picks between two of them with a 4x4
ordered dither)."""
import numpy as np

HEX = {
    # sky, zenith to horizon
    'k0': '#17162e', 'k1': '#1e1c3c', 'k2': '#28234b', 'k3': '#342959', 'k4': '#432e64', 'k5': '#55336c',
    'k6': '#6a3870', 'k7': '#813d71', 'k8': '#99446f', 'k9': '#b04f6b', 'k10': '#c45d67', 'k11': '#d56f62',
    'k12': '#e3845e', 'k13': '#ee9c5f', 'k14': '#f5b566', 'k15': '#f9cb7a',
    'sun0': '#ffdf98', 'sun1': '#fff0c4', 'star': '#b8a8d8', 'star1': '#7c6ea8',
    # clouds and haze bands (lit from below)
    'cl0': '#3a2a5a', 'cl1': '#5a3466', 'cl2': '#7e3f6c', 'cl3': '#a8506a', 'cl4': '#d06a62', 'cl5': '#ec905e',
    # skyline (backlit) and its lights
    'bd0': '#231c3a', 'bd1': '#2c2246', 'bd2': '#382a52', 'bd3': '#4a3460', 'bd4': '#5e3c68',
    'win0': '#a8645e', 'win1': '#e8a868', 'win2': '#ffd890', 'neonp': '#ff6aa8', 'neonp1': '#b84a88',
    'neont': '#5ee8d6', 'neont1': '#3a9a9c', 'red': '#ff4a5a',
    # water
    'w0': '#1a1832', 'w1': '#221f40', 'w2': '#2c264c', 'w3': '#382c58', 'w4': '#48325f', 'w5': '#5c3866',
    'w6': '#76406a', 'w7': '#924a6a', 'w8': '#b05a68', 'w9': '#cc7064', 'w10': '#e48c60', 'w11': '#f6b268',
    'w12': '#ffd890', 'w13': '#fff0c4',
    # road surfaces: near / mid / far ramps converge on haze
    'a0': '#221c2e', 'a1': '#2a2236', 'a2': '#352a42', 'a3': '#45324e', 'a4': '#5c3c5c',
    'as0': '#1a1524', 'as1': '#201a2c', 'as2': '#251e31', 'ap0': '#211a2b',                     # asphalt in palm shadow
    'al0': '#342838', 'al1': '#40303e', 'al2': '#7a5250',   # asphalt under a street lamp
    'at0': '#3a1e2e', 'at1': '#4e2232',                     # tail-light spill
    'ln0': '#a898b0', 'ln1': '#8a7a98', 'ln2': '#6e5a80', 'lnl': '#d8c0b8',
    'ly0': '#c89a5a', 'ly1': '#a07a54',                     # yellow lines (oncoming side)
    'kb0': '#4c3c58', 'kb1': '#5c4866', 'kb2': '#6e5470',   # kerbs, sidewalk
    'sw0': '#3a2e48', 'sw1': '#443652', 'sw2': '#4e3c5a',
    'md0': '#1c1a28', 'md1': '#242234', 'md2': '#2e2a3e',   # median planting
    'pw0': '#2e2440', 'pw1': '#3a2e4c', 'pw2': '#4c3a5a', 'pw3': '#6a4e6a', 'pw4': '#8c6878',  # parapet, rail
    'hz0': '#8a4a6c', 'hz1': '#a8566a',                     # ground haze near the horizon
    # palms (backlit silhouettes with a warm rim)
    'p0': '#141420', 'p1': '#1c1c2c', 'p2': '#262638', 'p3': '#323246', 'pr0': '#8a4a5a', 'pr1': '#c86a5e',
    'pr2': '#f09a66',
    # lamps
    'lp0': '#1a1828', 'lp1': '#2e2a3e', 'lp2': '#4a4258', 'lh0': '#ffb860', 'lh1': '#ffe0a0', 'lh2': '#fff6dc',
    # cars
    'c0': '#3e3a56', 'c1': '#565072', 'c2': '#746a8e', 'c3': '#9488a8', 'c4': '#b6a4be', 'c5': '#d6b8c6',
    'c6': '#f0cec8', 'c7': '#ffe6d6',
    'cr0': '#3a0e1e', 'cr1': '#7a1428', 'cr2': '#d02438', 'cr3': '#ff4652', 'cr4': '#ff9a8a',
    'ch0': '#4a4460', 'ch1': '#8e86a4', 'ch2': '#d8d0e0', 'ty0': '#0e0c16', 'ty1': '#1c1826', 'ty2': '#2c2636',
    'in0': '#1e1620', 'in1': '#34222c', 'in2': '#58363c', 'hair': '#140e14', 'skin': '#8a5a58', 'shirt': '#3a6a78',
    'gl0': '#5a4a78', 'gl1': '#9a7aa0', 'gl2': '#e0a8a0', 'hl0': '#ffeec8', 'hl1': '#fff8ea', 'pl': '#c8bcc8',
    'black': '#000000',
}


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)


PAL = {k: np.concatenate([rgb(v), [255]]).astype(np.uint8) for k, v in HEX.items()}
NAMES = list(HEX)
ARR = np.array([rgb(HEX[k]) for k in NAMES], np.float64)


def nearest(c, allowed=None):
    """Name of the nearest palette colour to an RGB triple (optionally restricted)."""
    names = allowed or NAMES
    arr = ARR if allowed is None else np.array([rgb(HEX[k]) for k in names], np.float64)
    d = ((arr - np.asarray(c, np.float64)[None]) ** 2).sum(1)
    return names[int(d.argmin())]


def f3(name):
    """Slang float3 literal (sRGB code values, as the canvas works in code values)."""
    r, g, b = rgb(HEX[name]) / 255.0
    return f'float3({r:.6f},{g:.6f},{b:.6f})'
