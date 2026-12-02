"""The 2D layer of the film, as a second vork pass: one canvas per shot that paints the shot's rendered 3D frames
(an image sequence) and animated Kurzgesagt-style vector art over them: callouts pinned to moving parts (from the
per-frame screen positions shots.py writes), arrows that draw on, cards, a counter, captions and fades.

    python3 overlay.py FRAMESDIR_PREFIX [WxH] [shots...]   # generated/o_<shot>.json reading generated/<prefix>_<shot>/%06d.png

Times are shot-local seconds; comments give the narration phrase and its film time.
"""
import json, math, os, shutil, sys
import numpy as np
from common import BUILD
import shots as SH

VW, VH = 1920, 1080
BOLD = "fonts/inter-latin-700-normal.ttf"
SEMI = "fonts/inter-latin-600-normal.ttf"
INK = "#fff6e6"
CYAN = "#5fe3ff"
GOLD = "#ffc94d"
RED = "#ff6b5a"
SHADOW = "drop-shadow(0px 3px 6px rgba(10, 6, 2, 0.8))"
FPS = 24


def r(x):
    return round(float(x), 2)


def fade(t_in, t_out=None, d_in=0.3, d_out=0.35, v=1.0):
    k = [[0, 0.0], [r(t_in), 0.0], [r(t_in + d_in), v]]
    if t_out is not None:
        k += [[r(t_out), v], [r(t_out + d_out), 0.0]]
    if k[1][0] <= 0:
        k = k[1:]
    return {"path": ["opacity"], "keys": dedupe(k)}


def dedupe(k):
    out = []
    for t, v in k:
        if out and t <= out[-1][0]:
            t = out[-1][0] + 0.001
        out.append([round(t, 4), v])
    return out


def circle_d(cx, cy, rad):
    return f"M{cx - rad:.1f} {cy:.1f}a{rad:.1f} {rad:.1f} 0 1 0 {2 * rad:.1f} 0a{rad:.1f} {rad:.1f} 0 1 0 {-2 * rad:.1f} 0Z"


class Shot:
    def __init__(self, shot, prefix):
        self.shot = shot
        self.a = json.load(open(os.path.join(BUILD, f"f_{shot}.anchors.json")))
        self.n = self.a["frames"]
        self.dur = self.n / FPS
        self.prefix = prefix
        self.nodes = []

    def track(self, name):
        return self.a["pts"][name]

    def project(self, f, p):
        pos, tgt, lens = self.a["cam"][min(f, self.n - 1)]
        C = np.array(pos); F = np.array(tgt) - C; F /= np.linalg.norm(F)
        R = np.cross(F, [0, 1, 0]); R /= np.linalg.norm(R); U = np.cross(R, F)
        d = np.asarray(p, float) - C
        x, y, z = d @ R, d @ U, d @ F
        k = lens / 36.0
        return [VW / 2 + x / z * k * VW, VH / 2 - y / z * k * VW]

    def pin_track(self, pts, t0=0.0, t1=None):
        """translation keys following a per-frame point list over [t0, t1]."""
        t1 = self.dur if t1 is None else t1
        f0 = max(0, int(t0 * FPS) - 1); f1 = min(self.n - 1, int(math.ceil(t1 * FPS)) + 1)
        keys = []
        last = None
        for f in range(f0, f1 + 1):
            p = pts[f]
            if last is not None and f < f1 and abs(p[0] - last[0]) < 0.05 and abs(p[1] - last[1]) < 0.05:
                continue
            keys.append([round(f / FPS, 4), [r(p[0]), r(p[1]), 0]]); last = p
        if len(keys) == 1:
            keys.append([keys[0][0] + 0.01, keys[0][1]])
        return {"path": ["translation"], "keys": keys}

    # ------------------------------------------------------------------ pieces
    def label(self, name, pts, off, title, sub=None, color=INK, t_in=0.0, t_out=None, align="left", size=42):
        """Callout pinned to a moving point: ring pops, leader line draws to the text, title and sub fade up."""
        dx, dy = off
        ex = dx - 22 if align == "left" else dx + 22
        ly = dy + size * 0.6
        L = math.hypot(ex, ly) + abs(dx - ex)
        w = 760
        ox = dx + 8 if align == "left" else dx - 8 - w
        kids = [
            {"name": name + "-ring", "type": "path", "d": circle_d(0, 0, 12), "fill": "none", "stroke": color, "stroke-width": 4,
             "animation": [{"tracks": [{"path": ["scale"], "keys": [[0, [0, 0, 1]], [r(t_in), [0, 0, 1]], [r(t_in + 0.12), [1.35, 1.35, 1]], [r(t_in + 0.25), [1, 1, 1]]]}]}]},
            {"name": name + "-dot", "type": "path", "d": circle_d(0, 0, 5), "fill": color},
            {"name": name + "-lead", "type": "path", "d": f"M0 0L{ex:.1f} {ly:.1f}L{dx:.1f} {ly:.1f}", "fill": "none", "stroke": color,
             "stroke-width": 3.5, "stroke-linecap": "round", "stroke-linejoin": "round", "stroke-dasharray": [r(L + 2), r(L + 2)],
             "animation": [{"tracks": [{"path": ["stroke-dashoffset"], "keys": dedupe([[0, r(L + 2)], [r(t_in + 0.1), r(L + 2)], [r(t_in + 0.45), 0.0]])}]}]},
            {"name": name + "-title", "type": "text", "content": title, "font": BOLD, "font-size": size, "letter-spacing": 3,
             "fill": color, "width": w, "text-align": align, "translation": [r(ox), r(dy), 0],
             "animation": [{"tracks": [fade(t_in + 0.3, None, 0.3),
                                       {"path": ["translation"], "keys": dedupe([[0, [r(ox), r(dy + 14), 0]], [r(t_in + 0.3), [r(ox), r(dy + 14), 0]], [r(t_in + 0.65), [r(ox), r(dy), 0]]])}]}]},
        ]
        if sub:
            kids.append({"name": name + "-sub", "type": "text", "content": sub, "font": SEMI, "font-size": round(size * 0.64), "fill": INK,
                         "width": w, "text-align": align, "translation": [r(ox), r(dy + size * 1.28), 0],
                         "animation": [{"tracks": [fade(t_in + 0.5, None, 0.35)]}]})
        g = {"name": name, "children": kids, "filter": SHADOW,
             "animation": [{"tracks": [self.pin_track(pts, t_in - 0.1, t_out + 0.5 if t_out else None)] +
                            ([fade(t_in - 0.01, t_out, 0.01, 0.4)] if t_out else [])}]}
        self.nodes.append(g)

    def caption(self, name, text, t_in, t_out=None, y=940, size=50, color=INK, sub=None):
        kids = [{"name": name + "-t", "type": "text", "content": text, "font": BOLD, "font-size": size, "letter-spacing": 2,
                 "fill": color, "width": VW, "text-align": "center", "translation": [0, y, 0]}]
        if sub:
            kids.append({"name": name + "-s", "type": "text", "content": sub, "font": SEMI, "font-size": round(size * 0.62), "fill": INK,
                         "width": VW, "text-align": "center", "translation": [0, r(y + size * 1.3), 0]})
        self.nodes.append({"name": name, "children": kids, "filter": SHADOW,
                           "animation": [{"tracks": [fade(t_in, t_out, 0.35, 0.4),
                                                     {"path": ["translation"], "keys": dedupe([[0, [0, 16, 0]], [r(t_in), [0, 16, 0]], [r(t_in + 0.45), [0, 0, 0]]])}]}]})

    def arc(self, name, cx, cy, rad, a0, a1, color=GOLD, width=7, head=26, t_in=0.0, t_out=None, draw=0.45, spin=None, centre=None):
        """Curved arrow (screen degrees, y down, clockwise +) that draws on; spin: deg/s keyed rotation about its centre;
        centre: per-frame point list to follow."""
        a0r, a1r = math.radians(a0), math.radians(a1)
        p0 = (rad * math.cos(a0r), rad * math.sin(a0r)); p1 = (rad * math.cos(a1r), rad * math.sin(a1r))
        large = 1 if abs(a1 - a0) > 180 else 0
        sweep = 1 if a1 > a0 else 0
        d = f"M{p0[0]:.1f} {p0[1]:.1f}A{rad:.1f} {rad:.1f} 0 {large} {sweep} {p1[0]:.1f} {p1[1]:.1f}"
        L = rad * abs(a1r - a0r)
        tdir = 1 if a1 > a0 else -1
        tx, ty = -math.sin(a1r) * tdir, math.cos(a1r) * tdir
        nx, ny = -ty, tx
        h = f"M{p1[0] + tx * head * 0.9:.1f} {p1[1] + ty * head * 0.9:.1f}L{p1[0] + nx * head * 0.55:.1f} {p1[1] + ny * head * 0.55:.1f}" \
            f"L{p1[0] - nx * head * 0.55:.1f} {p1[1] - ny * head * 0.55:.1f}Z"
        tr = [fade(t_in - 0.01, t_out, 0.01, 0.35)]
        if centre is not None:
            tr.append(self.pin_track(centre, t_in - 0.1, (t_out + 0.5) if t_out else None))
        if spin:
            tr.append({"path": ["rotation"], "keys": [[r(t), [0, 0, round(math.sin(math.radians(spin * (t - t_in)) / 2), 5), round(math.cos(math.radians(spin * (t - t_in)) / 2), 5)]]
                                                      for t in np.arange(t_in, (t_out or self.dur) + 0.5, 1 / 24)]})
        node = {"name": name, "filter": SHADOW, "translation": [r(cx), r(cy), 0], "animation": [{"tracks": tr}], "children": [
            {"name": name + "-arc", "type": "path", "d": d, "fill": "none", "stroke": color, "stroke-width": width,
             "stroke-linecap": "round", "stroke-dasharray": [r(L + 2), r(L + 2)],
             "animation": [{"tracks": [{"path": ["stroke-dashoffset"], "keys": dedupe([[0, r(L + 2)], [r(t_in), r(L + 2)], [r(t_in + draw), 0.0]])}]}]},
            {"name": name + "-head", "type": "path", "d": h, "fill": color, "animation": [{"tracks": [fade(t_in + draw - 0.05, None, 0.08)]}]}]}
        self.nodes.append(node)

    def card(self, name, x, y, w, h, title, lines, t_in, t_out=None, accent=GOLD, title_size=72):
        rr = 24
        d = f"M{x + rr} {y}H{x + w - rr}A{rr} {rr} 0 0 1 {x + w} {y + rr}V{y + h - rr}A{rr} {rr} 0 0 1 {x + w - rr} {y + h}H{x + rr}" \
            f"A{rr} {rr} 0 0 1 {x} {y + h - rr}V{y + rr}A{rr} {rr} 0 0 1 {x + rr} {y}Z"
        kids = [{"name": name + "-bg", "type": "path", "d": d, "fill": "rgba(18, 12, 30, 0.8)", "stroke": accent, "stroke-width": 3},
                {"name": name + "-title", "type": "text", "content": title, "font": BOLD, "font-size": title_size, "letter-spacing": 2,
                 "fill": accent, "width": w - 64, "translation": [x + 34, y + 26, 0]}]
        yy = y + 40 + title_size * 1.25
        for k, (text, tl, size, col) in enumerate(lines):
            kids.append({"name": f"{name}-l{k}", "type": "text", "content": text, "font": SEMI, "font-size": size, "fill": col,
                         "width": w - 68, "line-height": 1.2, "translation": [x + 34, r(yy), 0],
                         "animation": [{"tracks": [fade(tl, None, 0.35)]}]})
            yy += size * 1.25 * (text.count("\n") + 1) + 10
        self.nodes.append({"name": name, "children": kids, "filter": "drop-shadow(0px 6px 14px rgba(0, 0, 0, 0.6))",
                           "animation": [{"tracks": [fade(t_in, t_out, 0.3, 0.4),
                                                     {"path": ["translation"], "keys": dedupe([[0, [60, 0, 0]], [r(t_in), [60, 0, 0]], [r(t_in + 0.45), [0, 0, 0]]])}]}]})

    def word(self, name, text, pts, off, t_in, t_out, color=GOLD, size=86):
        """A big word that pops near a moving point (TICK, TOCK)."""
        dx, dy = off
        self.nodes.append({"name": name, "filter": SHADOW, "children": [
            {"name": name + "-t", "type": "text", "content": text, "font": BOLD, "font-size": size, "letter-spacing": 4,
             "fill": color, "width": 600, "text-align": "center", "translation": [r(dx - 300), r(dy - size / 2), 0]}],
            "animation": [{"tracks": [self.pin_track(pts, t_in - 0.1, t_out + 0.5), fade(t_in - 0.01, t_out, 0.06, 0.3),
                                      {"path": ["scale"], "keys": [[0, [0.6, 0.6, 1]], [r(t_in), [0.6, 0.6, 1]], [r(t_in + 0.08), [1.12, 1.12, 1]], [r(t_in + 0.2), [1, 1, 1]]]}]}]})

    def black(self, keys):
        self.nodes.append({"name": "black", "type": "path", "d": f"M-10 -10H{VW + 10}V{VH + 10}H-10Z", "fill": "#000000",
                           "animation": [{"tracks": [{"path": ["opacity"], "keys": keys}]}]})

    def write(self, res=None):
        scene = {"version": 2,
                 "render": {"resolution": list(res or (VW, VH)), "fps": FPS, "duration": f"{self.n}/{FPS}", "background": "#000000"},
                 "composition": {"space": "2d", "viewBox": [0, 0, VW, VH]},
                 "images": {"bg": {"file": f"{self.prefix}_{self.shot}/%06d.png"}},
                 "nodes": [{"name": "bg", "type": "path", "d": f"M0 0H{VW}V{VH}H0Z", "fill": {"image": "bg", "fit": "cover"}}] + self.nodes}
        p = os.path.join(BUILD, f"o_{self.shot}.json")
        with open(p, "w") as f:
            json.dump(scene, f, separators=(",", ":"))
        return p


def ring_r(o, f, centre3, rim3):
    c = o.project(f, centre3); e = o.project(f, rim3)
    return math.hypot(e[0] - c[0], e[1] - c[1])


# ============================================================================ the shots
def o_s01(o):
    o.black([[0, 1.0], [0.25, 1.0], [0.9, 0.0]])
    # "This is Clank." 1.12-1.79
    o.label("l-clank", o.track("head"), (240, -110), "CLANK", "a tin wind-up robot", color=GOLD, t_in=1.05, t_out=4.3)


def o_s02(o):
    pass


def o_s03(o):
    mv = SH.MV.Movement(); B = mv.C["barrel"]
    f = int(3.3 * FPS)
    c = o.track("barrel")
    rad = ring_r(o, f, SH.m3(B[0], B[1], 3.0), SH.m3(B[0] + 11.6, B[1], 3.0))
    # the arbor turning (13.81-16.60 "Every turn of the key coils a ribbon of steel tighter")
    o.arc("wind", 0, 0, rad * 0.32, -40, 230, color=GOLD, width=7, head=24, t_in=1.6, t_out=3.5, spin=260, centre=c)
    # "the mainspring" 17.02, "Clank's battery" 18.01
    o.label("l-spring", o.track("spring"), (-330, -300), "MAINSPRING", "a ribbon of steel, wound tight", color=CYAN, align="right",
            t_in=3.72, t_out=5.6)
    o.caption("c-battery", "Clank's battery", 4.72, 5.6, y=930)


def o_s04(o):
    mv = SH.MV.Movement(); B = mv.C["barrel"]; W2 = mv.C["wheel2"]
    # "Hook it straight to a wheel," 20.89
    o.label("l-wheel", o.track("wheel2"), (260, 120), "ONE WHEEL", "hooked straight to the spring", color=INK, t_in=1.8, t_out=3.4)
    # "and it spins out in a few frantic turns." 22.66-25.0: spin arrows round the barrel
    f = int(4.0 * FPS)
    rad = ring_r(o, f, SH.m3(B[0], B[1], 3.0), SH.m3(B[0] + 12.5, B[1], 3.0))
    c = o.track("barrel")
    o.arc("spin1", 0, 0, rad * 1.08, 200, 330, color=RED, width=9, head=32, t_in=3.6, t_out=5.15, draw=0.2, spin=640, centre=c)
    o.arc("spin2", 0, 0, rad * 1.08, 20, 150, color=RED, width=9, head=32, t_in=3.65, t_out=5.15, draw=0.2, spin=640, centre=c)
    o.caption("c-run", "a few frantic turns…", 3.75, 5.3, y=930)
    o.caption("c-run2", "…and it's spent", 5.45, 6.2, y=930)


def o_s05(o):
    mv = SH.MV.Movement()
    names = mv.names
    cols = [GOLD, "#ffd36e", "#d7e7b8", "#9fe9e0", CYAN]
    # "Each big wheel turns a smaller one faster" 28.21-30.25: one arrow per wheel, down the chain, getting thinner
    for k, nm in enumerate(names):
        c = mv.C[nm]; z = mv.Z[nm][1]
        tip = mv.esc_R if nm == "escape" else SH.MV.MOD * mv.wheelN[nm] / 2 + SH.MV.MOD
        f = int(5.0 * FPS)
        rad = ring_r(o, f, SH.m3(c[0], c[1], z), SH.m3(c[0] + tip, c[1], z)) + 16
        sgn = 1 if mv.ratio[nm] > 0 else -1     # the escape angle decreases (clockwise), so ratio > 0 turns clockwise on screen
        a0 = {0: 140, 4: -95}.get(k, -150 + 40 * k)       # barrel and escape arcs on the sides facing into frame
        a1 = a0 + sgn * 70 if sgn > 0 else a0 - 70
        if sgn < 0:
            a0, a1 = a0 + 70, a0
        o.arc(f"a{k}", 0, 0, rad, a0, a1, color=cols[k], width=11 - 1.6 * k, head=30 - 2.5 * k, t_in=2.6 + 0.42 * k,
              t_out=8.5, draw=0.35, centre=o.track(nm))
    # "until a strong, slow pull" 30.55 / "becomes a quick, gentle spin" 33.07
    o.label("l-slow", o.track("barrel"), (-300, -190), "SLOW, STRONG", "the spring's pull", color=GOLD, align="right", t_in=4.95, t_out=8.5)
    o.label("l-fast", o.track("escape"), (-380, -90), "FAST, GENTLE", "the last wheel", color=CYAN, align="right", t_in=7.5, t_out=8.5)
    # "But fast is exactly what we don't want…" 34.36-36.26
    o.label("l-bad", o.track("escape"), (-380, -90), "TOO FAST", "it would all be gone in seconds", color=RED, align="right", t_in=8.95, t_out=11.0)


def o_s06(o):
    drops = o.a["extra"]["drops"]
    # "This is the escapement:" 39.55 -> 2.6
    o.caption("c-esc", "THE ESCAPEMENT", 2.55, 6.6, y=950, size=58, color=GOLD)
    # "a wheel with hooked teeth," 41.05 -> 4.1
    o.label("l-wheel", o.track("wheel"), (-170, -60), "ESCAPE WHEEL", "hooked teeth, pushed by the spring", align="right", t_in=4.05, t_out=12.6)
    # "and an anchor rocking over it." 42.78 -> 5.82
    o.label("l-anchor", o.track("anchor"), (-300, 120), "ANCHOR", "rocks back and forth", align="right", t_in=5.8, t_out=12.6)
    # "It catches a tooth…" 44.73 -> 7.77
    o.label("l-pallet", o.track("pallet"), (250, 110), "PALLET", "catches one tooth at a time", color=RED, t_in=7.75, t_out=12.6)
    o.nodes.append({"name": "c-slow", "filter": SHADOW, "children": [
        {"name": "c-slow-t", "type": "text", "content": "SLOW MOTION", "font": BOLD, "font-size": 30, "letter-spacing": 4,
         "fill": INK, "width": 600, "translation": [70, 60, 0]}], "animation": [{"tracks": [fade(7.6, 12.6, 0.3, 0.4, 0.85)]}]})
    # "Tick." 50.43 -> 13.47, "Tock." 51.26 -> 14.30
    p = o.track("pallet")
    o.word("w-tick", "TICK", p, (330, -40), 13.47, 13.95)
    o.word("w-tock", "TOCK", p, (-560, -40), 14.3, 14.85)


def o_s07(o):
    # "Each escaping tooth gives the anchor a tiny shove to keep it rocking," 52.74-56.12
    o.label("l-shove", o.track("pallet"), (230, 170), "A TINY SHOVE", "the tooth pushes as it escapes", color=GOLD,
            t_in=0.9, t_out=4.2)
    # "and how fast it rocks sets the pace of the whole machine." 56.72-59.58
    o.caption("c-pace", "the rocking sets the pace", 5.4, 7.7, y=930)


def o_s08(o):
    mv = SH.MV.Movement()
    piv = o.track("pivot"); bob = o.track("bob")
    f = int(1.0 * FPS)
    L = math.hypot(bob[f][0] - piv[f][0], bob[f][1] - piv[f][1])
    # "Make that rocking steady," 60.70 -> 0.53
    o.arc("sw-r", 0, 0, L * 1.04, 70, 52, color=GOLD, width=7, head=26, t_in=0.6, t_out=10.6, centre=piv)
    o.arc("sw-l", 0, 0, L * 1.04, 110, 128, color=GOLD, width=7, head=26, t_in=0.75, t_out=10.6, centre=piv)
    # "In 1656, Christiaan Huygens let a pendulum keep the beat," 63.86 -> 3.69; "about fifteen seconds a day" 68.11 -> 7.94
    o.card("c-1656", 1080, 150, 720, 370, "1656", [("Christiaan Huygens hangs a\npendulum on the escapement", 3.9, 38, INK),
                                                   ("clocks become accurate to\nabout 15 seconds a day", 7.95, 38, GOLD)], t_in=3.65, t_out=10.7)


def o_s09(o):
    # "A good wristwatch does this eight times a second:" 71.95 -> 0.53
    x, y, w, h = 1110, 150, 690, 470
    o.card("c-watch", x, y, w, h, "8 a second", [("a good wristwatch's tick", 0.7, 36, INK)], t_in=0.5, t_out=6.0, accent=CYAN)
    # eight dots that light in turn, eight a second
    for k in range(8):
        cx = x + 70 + k * 78; cy = y + 250
        keys = [[0, 0.18]]
        for t in np.arange(1.0 + k / 8, 6.3, 1.0):
            keys += [[r(t), 0.18], [r(t + 0.005), 1.0], [r(t + 0.11), 1.0], [r(t + 0.115), 0.18]]
        o.nodes.append({"name": f"dot{k}", "type": "path", "d": circle_d(cx, cy, 22), "fill": CYAN,
                        "animation": [{"tracks": [{"path": ["opacity"], "keys": dedupe([[0, 0.0], [0.8, 0.0], [1.0, 0.18]] + keys[1:])}]}]})
    # "almost seven hundred thousand stops a day." 75.0 -> 3.58: count up to 691,200
    t0, t1 = 3.6, 5.2
    keys = [[0, ""]]
    for t in np.arange(t0, t1 + 1e-6, 1 / 24):
        u = min(1.0, (t - t0) / (t1 - t0)); u = 1 - (1 - u) ** 3
        keys.append([r(t), f"{int(round(691200 * u)):,}"])
    keys.append([r(t1 + 0.05), "691,200"])
    o.nodes.append({"name": "count", "filter": SHADOW, "children": [
        {"name": "count-t", "type": "text", "content": "", "font": BOLD, "font-size": 92, "letter-spacing": 2, "fill": GOLD,
         "width": w - 68, "translation": [x + 34, y + 300, 0],
         "animation": [{"tracks": [{"path": ["content"], "interpolation": "STEP", "keys": keys}]}]},
        {"name": "count-s", "type": "text", "content": "stops a day  (8 × 86,400)", "font": SEMI, "font-size": 34, "fill": INK,
         "width": w - 68, "translation": [x + 34, y + 410, 0], "animation": [{"tracks": [fade(3.7, None, 0.3)]}]}],
        "animation": [{"tracks": [fade(3.55, 6.0, 0.05, 0.3)]}]})


def o_s10(o):
    # "It keeps time by stopping." 80.66 -> 2.99
    o.nodes.append({"name": "c-stop", "filter": SHADOW, "children": [
        {"name": "c-stop-t", "type": "text", "content": "A clock keeps time\nby stopping.", "font": BOLD, "font-size": 64,
         "letter-spacing": 1, "fill": GOLD, "width": 760, "line-height": 1.15, "white-space": "pre-line",
         "translation": [90, 200, 0]}],
        "animation": [{"tracks": [fade(3.0, 7.6, 0.4, 0.5),
                                  {"path": ["translation"], "keys": [[0, [0, 16, 0]], [3.0, [0, 16, 0]], [3.45, [0, 0, 0]]]}]}]})
    # fade to black at the end
    o.black([[0, 0.0], [9.55, 0.0], [10.7, 1.0]])


ALL = {"s01": o_s01, "s02": o_s02, "s03": o_s03, "s04": o_s04, "s05": o_s05, "s06": o_s06, "s07": o_s07, "s08": o_s08,
       "s09": o_s09, "s10": o_s10}

if __name__ == "__main__":
    prefix = sys.argv[1]
    res = None
    args = sys.argv[2:]
    if args and "x" in args[0]:
        res = tuple(int(v) for v in args[0].split("x")); args = args[1:]
    # the canvases name their fonts relative to themselves
    shutil.copytree(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts"), os.path.join(BUILD, "fonts"),
                    dirs_exist_ok=True)
    for s in args or list(ALL):
        o = Shot(s, prefix)
        ALL[s](o)
        print(o.write(res), len(o.nodes), "overlay nodes")
