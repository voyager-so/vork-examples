"""The 2D layer: a vork canvas that paints the rendered 3D frames and pins technical callouts to the parts while the
movement hangs apart. Anchors are projected per frame from the same camera path and part offsets as the 3D scene.

    python scene/overlay.py [FRAMES_DIR] [OUT_NAME] [--res WxH]   -> generated/OUT_NAME.json
FRAMES_DIR is relative to generated/ (default frames: generated/frames/000000.png ...); OUT_NAME defaults to labels."""
import os, sys, json, math, argparse, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import animate as an
import movement as mv
import camera as camspec
import score

VW, VH = 1920, 1080
FPS = an.FPS
FONT_B = "fonts/inter-latin-600-normal.ttf"
FONT_R = "fonts/inter-latin-400-normal.ttf"
INK = "#efe8dc"
DIM = "#b9b2a6"
ACC = "#d9b26a"
SHADOW = "drop-shadow(0px 1px 3px rgba(0, 0, 0, 0.65))"

T_IN, T_OUT = an.E_END - 0.35, an.R0 - 0.25        # callouts live while the parts hang

# (id, part, anchor in assembled world mm, title, subtitle, text block (x, y) px, side the text sits on)
CALLOUTS = [
    ('01', 'cylinder', (-2.0, mv.YC + 6.9, 2.0), 'PINNED CYLINDER',
     '%d pins  \u00b7  one turn plays 16 bars' % len(score.events()), (1470, 150), 'right'),
    ('02', 'comb', (-9.0, mv.YC + mv.TOOTH_H + mv.TOOTH_T, 17.0), 'TUNED STEEL COMB',
     '18 teeth, G3 to E6  \u00b7  length sets the pitch', (96, 800), 'left'),
    ('03', 'mainspring', (-2.0, mv.BARREL_C[0] + 9.6, mv.BARREL_C[1] + 2.0), 'MAINSPRING',
     'blued steel, nine turns', (96, 330), 'left'),
    ('04', 'fly', (18.5, mv.FLY_C[0] + 5.6, mv.FLY_C[1] + 1.2), 'AIR-BRAKE GOVERNOR',
     'turns 54\u00d7 for each turn of the cylinder', (1470, 770), 'right'),
    ('05', 'intermediate', (21.5, mv.INT_C[0] + 7.0, mv.INT_C[1]), 'GEAR TRAIN',
     '72 : 8, then 48 : 8', (1470, 440), 'right'),
]
TEXT_W = 430


def r(x):
    return round(float(x), 2)


def cam_at(t):
    c = camspec.camera('shot', np.array([t]))
    return c['tracks'][0][1][0][1], c['tracks'][1][1][0][1], c['lens']


def project(t, p_m):
    pos, tgt, lens = cam_at(t)
    C = np.array(pos); F = np.array(tgt) - C; F /= np.linalg.norm(F)
    R = np.cross(F, [0, 1, 0]); R /= np.linalg.norm(R); U = np.cross(R, F)
    d = np.asarray(p_m, float) - C
    x, y, z = d @ R, d @ U, d @ F
    k = lens / 36.0
    return [VW / 2 + x / z * k * VW, VH / 2 - y / z * k * VW]


def anchor_track(part, p_mm, t0, t1):
    keys = []
    names = [part]
    for f in range(int(t0 * FPS) - 1, int(math.ceil(t1 * FPS)) + 2):
        t = f / FPS
        off = an.offsets(t, names)[part]
        w = (np.array(p_mm) + off) * 0.001
        keys.append([round(t, 4), [r(v) for v in project(t, w)] + [0]])
    return keys


def fade(t_in, t_out, d_in=0.35, d_out=0.3):
    return {"path": ["opacity"], "keys": [[0, 0.0], [r(t_in), 0.0], [r(t_in + d_in), 1.0], [r(t_out), 1.0], [r(t_out + d_out), 0.0]]}


def callout(i, cid, part, p, title, sub, xy, side):
    """Text fixed in a margin column; a hairline leader redrawn every frame from the moving part to the text."""
    t_in = T_IN + 0.22 * i
    t_out = T_OUT + 0.1 * i
    tx, ty = xy
    align = 'left' if side == 'right' else 'right'
    bx = tx if side == 'right' else tx            # text box left edge
    # the leader ends just outside the text, level with the title's middle
    ex = tx - 18 if side == 'right' else tx + TEXT_W + 18
    ey = ty + 20
    keys_d, keys_dot = [], []
    anc = anchor_track(part, p, t_in - 0.1, t_out + 0.4)
    for t, (ax, ay, _) in anc:
        kx = ex - 70 if side == 'right' else ex + 70
        keys_d.append([t, "M%.1f %.1fL%.1f %.1fL%.1f %.1f" % (ax, ay, kx, ey, ex, ey)])
        keys_dot.append([t, [ax, ay, 0]])
    L = max(math.hypot(a[1][0] - ex, a[1][1] - ey) for a in anc) + 120
    fade_k = [[0, 0.0], [r(t_in - 0.01), 0.0], [r(t_in), 1.0], [r(t_out), 1.0], [r(t_out + 0.35), 0.0]]
    kids = [
        {"name": "c%s-lead" % cid, "type": "path", "d": keys_d[0][1], "fill": "none", "stroke": INK, "stroke-width": 1.5,
         "stroke-linecap": "round", "stroke-linejoin": "round", "stroke-dasharray": [r(L), r(L)],
         "animation": [{"tracks": [{"path": ["d"], "keys": keys_d},
                                   {"path": ["stroke-dashoffset"], "keys": [[0, r(L)], [r(t_in), r(L)], [r(t_in + 0.5), 0.0]]}]}]},
        {"name": "c%s-mark" % cid, "children": [
            {"name": "c%s-dot" % cid, "type": "path", "d": "M-3.5 0a3.5 3.5 0 1 0 7 0a3.5 3.5 0 1 0 -7 0Z", "fill": ACC},
            {"name": "c%s-ring" % cid, "type": "path", "d": "M-9 0a9 9 0 1 0 18 0a9 9 0 1 0 -18 0Z", "fill": "none",
             "stroke": ACC, "stroke-width": 1.4}],
         "animation": [{"tracks": [{"path": ["translation"], "keys": keys_dot}]}]},
        {"name": "c%s-num" % cid, "type": "text", "content": cid, "font": FONT_B, "font-size": 20, "letter-spacing": 2,
         "fill": ACC, "width": TEXT_W, "text-align": align, "translation": [bx, ty - 30, 0],
         "animation": [{"tracks": [fade(t_in + 0.3, t_out)]}]},
        {"name": "c%s-title" % cid, "type": "text", "content": title, "font": FONT_B, "font-size": 28, "letter-spacing": 4,
         "fill": INK, "width": TEXT_W, "text-align": align, "translation": [bx, ty, 0],
         "animation": [{"tracks": [fade(t_in + 0.35, t_out)]}]},
        {"name": "c%s-sub" % cid, "type": "text", "content": sub, "font": FONT_R, "font-size": 20, "letter-spacing": 1,
         "fill": DIM, "width": TEXT_W, "text-align": align, "translation": [bx, ty + 40, 0],
         "animation": [{"tracks": [fade(t_in + 0.5, t_out)]}]},
    ]
    return {"name": "c%s" % cid, "children": kids, "filter": SHADOW,
            "animation": [{"tracks": [{"path": ["opacity"], "keys": fade_k}]}]}


def title_card():
    """A quiet title in the corner while the movement hangs."""
    kids = [{"name": "tt", "type": "text", "content": "MOVEMENT No. 1", "font": FONT_B, "font-size": 26, "letter-spacing": 8,
             "fill": INK, "width": 900, "translation": [96, 90, 0]},
            {"name": "ts", "type": "text", "content": "cylinder music box  ·  18-note comb  ·  exploded view",
             "font": FONT_R, "font-size": 20, "letter-spacing": 2, "fill": DIM, "width": 900, "translation": [96, 128, 0]}]
    return {"name": "title", "children": kids, "animation": [{"tracks": [fade(T_IN - 0.3, T_OUT + 0.4, 0.5, 0.4)]}]}


def build(frames, name, res):
    nodes = [{"name": "bg", "type": "path", "d": "M0 0H%dV%dH0Z" % (VW, VH), "fill": {"image": "bg", "fit": "cover"}}]
    nodes += [callout(i, *c) for i, c in enumerate(CALLOUTS)]
    nodes.append(title_card())
    scene = {"version": 2,
             "render": {"resolution": list(res), "fps": FPS, "duration": an.DURATION, "background": "#000000"},
             "composition": {"space": "2d", "viewBox": [0, 0, VW, VH]},
             "images": {"bg": {"file": frames + "/%06d.png"}},
             "nodes": nodes}
    build_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'generated')
    # the canvas names its fonts relative to itself
    shutil.copytree(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts'), os.path.join(build_dir, 'fonts'), dirs_exist_ok=True)
    path = os.path.join(build_dir, '%s.json' % name)
    json.dump(scene, open(path, 'w'), indent=0)
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('frames', nargs='?', default='frames'); ap.add_argument('name', nargs='?', default='labels'); ap.add_argument('--res', default='1920x1080')
    a = ap.parse_args()
    print(build(a.frames, a.name, [int(v) for v in a.res.split('x')]))
