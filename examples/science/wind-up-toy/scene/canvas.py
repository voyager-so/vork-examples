"""The 2D explainer layer, composited in vork: wrap a written 3D scene as a closed world inside a 1920x1080 canvas and
paint labels, leader lines, arrows and title cards over it.

Labels are pinned to 3D points by projecting them through the scene's camera (pinhole, sensor width 36 mm fitted
horizontally, as vork's std/camera), so a label's dot sits on the part it names.
"""
import json, math, os
import numpy as np
from common import BUILD

VW, VH = 1920, 1080
BOLD = "fonts/inter-latin-700-normal.ttf"
SEMI = "fonts/inter-latin-600-normal.ttf"
REG = "fonts/inter-latin-400-normal.ttf"
INK = "#fff6e6"
CYAN = "#5fe3ff"
GOLD = "#ffc94d"
RED = "#ff6b5a"
SHADOW = "drop-shadow(0px 3px 6px rgba(10, 6, 2, 0.75))"


def load(name):
    return json.load(open(os.path.join(BUILD, name + ".json")))


def project(scene, p):
    """Pixel position (in the 1920x1080 view box) of world point p, from the scene's camera at t=0."""
    nodes = {n["name"]: n for n in scene["nodes"]}
    cam = nodes["cam"]; tgt = nodes["camtarget"]
    lens = scene["materials"]["lens"]["inputs"]
    C = np.array(cam["translation"], float); Tg = np.array(tgt["translation"], float)
    f = Tg - C; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    d = np.asarray(p, float) - C
    x, y, z = np.dot(d, r), np.dot(d, u), np.dot(d, f)
    k = lens["lens"] / lens.get("sensor_width", 36.0)
    return [VW / 2 + x / z * k * VW, VH / 2 - y / z * k * VW]


def circle_d(cx, cy, r):
    return f"M{cx - r:.1f} {cy:.1f}a{r:.1f} {r:.1f} 0 1 0 {2 * r:.1f} 0a{r:.1f} {r:.1f} 0 1 0 {-2 * r:.1f} 0Z"


def label(name, anchor, at, title, sub=None, color=INK, align="left", size=40):
    """A Kurzgesagt-style callout: a ring on the part, a thin leader line with an elbow, a bold caps title and an
    optional small line under it. anchor/at in view-box px; `at` is where the text starts."""
    ax, ay = anchor; tx, ty = at
    elbow_x = tx - 18 if align == "left" else tx + 18
    nodes = [
        {"name": name + "-ring", "type": "path", "d": circle_d(ax, ay, 11), "fill": "none", "stroke": color, "stroke-width": 4},
        {"name": name + "-dot", "type": "path", "d": circle_d(ax, ay, 4.5), "fill": color},
        {"name": name + "-lead", "type": "path", "d": f"M{ax:.1f} {ay:.1f}L{elbow_x:.1f} {ty + size * 0.6:.1f}"
                                                      f"L{tx + (0 if align == 'left' else 0):.1f} {ty + size * 0.6:.1f}",
         "fill": "none", "stroke": color, "stroke-width": 3, "stroke-linecap": "round", "stroke-linejoin": "round"},
    ]
    w = 760
    ox = tx + 8 if align == "left" else tx - 8 - w
    nodes.append({"name": name + "-title", "type": "text", "content": title, "font": BOLD, "font-size": size,
                  "letter-spacing": 3, "fill": color, "width": w, "text-align": align, "translation": [ox, ty, 0]})
    if sub:
        nodes.append({"name": name + "-sub", "type": "text", "content": sub, "font": SEMI, "font-size": size * 0.62,
                      "fill": INK, "width": w, "text-align": align, "translation": [ox, ty + size * 1.25, 0]})
    return {"name": name, "children": nodes, "filter": SHADOW}


def caption(name, text, y=930, size=46, color=INK, sub=None):
    """A centred caption line low in frame (the voiceover's key phrase)."""
    nodes = [{"name": name + "-t", "type": "text", "content": text, "font": BOLD, "font-size": size, "letter-spacing": 2,
              "fill": color, "width": VW, "text-align": "center", "translation": [0, y, 0]}]
    if sub:
        nodes.append({"name": name + "-s", "type": "text", "content": sub, "font": SEMI, "font-size": size * 0.6,
                      "fill": INK, "width": VW, "text-align": "center", "translation": [0, y + size * 1.3, 0]})
    return {"name": name, "children": nodes, "filter": SHADOW}


def arc_arrow(name, cx, cy, r, a0, a1, color=GOLD, width=6, head=22):
    """A curved arrow on a circle (screen px; angles in degrees, screen y down, clockwise positive)."""
    a0r, a1r = math.radians(a0), math.radians(a1)
    p0 = (cx + r * math.cos(a0r), cy + r * math.sin(a0r)); p1 = (cx + r * math.cos(a1r), cy + r * math.sin(a1r))
    large = 1 if abs(a1 - a0) > 180 else 0
    sweep = 1 if a1 > a0 else 0
    d = f"M{p0[0]:.1f} {p0[1]:.1f}A{r:.1f} {r:.1f} 0 {large} {sweep} {p1[0]:.1f} {p1[1]:.1f}"
    tdir = 1 if a1 > a0 else -1
    tx, ty = -math.sin(a1r) * tdir, math.cos(a1r) * tdir
    nx, ny = -ty, tx
    h = f"M{p1[0] + tx * head * 0.9:.1f} {p1[1] + ty * head * 0.9:.1f}L{p1[0] + nx * head * 0.55:.1f} {p1[1] + ny * head * 0.55:.1f}" \
        f"L{p1[0] - nx * head * 0.55:.1f} {p1[1] - ny * head * 0.55:.1f}Z"
    return {"name": name, "filter": SHADOW, "children": [
        {"name": name + "-arc", "type": "path", "d": d, "fill": "none", "stroke": color, "stroke-width": width, "stroke-linecap": "round"},
        {"name": name + "-head", "type": "path", "d": h, "fill": color}]}


def card(name, x, y, w, h, title, body=None, accent=GOLD):
    """A rounded dark card (a fact or a date)."""
    r = 22
    d = f"M{x + r} {y}H{x + w - r}A{r} {r} 0 0 1 {x + w} {y + r}V{y + h - r}A{r} {r} 0 0 1 {x + w - r} {y + h}H{x + r}" \
        f"A{r} {r} 0 0 1 {x} {y + h - r}V{y + r}A{r} {r} 0 0 1 {x + r} {y}Z"
    kids = [{"name": name + "-bg", "type": "path", "d": d, "fill": "rgba(18, 12, 30, 0.78)", "stroke": accent, "stroke-width": 3},
            {"name": name + "-title", "type": "text", "content": title, "font": BOLD, "font-size": 64, "letter-spacing": 2,
             "fill": accent, "width": w - 60, "translation": [x + 30, y + 26, 0]}]
    if body:
        kids.append({"name": name + "-body", "type": "text", "content": body, "font": SEMI, "font-size": 34, "fill": INK,
                     "width": w - 60, "line-height": 1.25, "translation": [x + 30, y + 112, 0]})
    return {"name": name, "children": kids, "filter": "drop-shadow(0px 6px 14px rgba(0, 0, 0, 0.6))"}


def wrap(src, dst, overlays, background="#120d0a"):
    """Write generated/<dst>.json: a 2D canvas whose first child is the 3D scene `src` as a closed world."""
    s = load(src)
    world = {"name": "world", "composition": {"space": "3d"}, "children": s["nodes"]}
    out = {k: v for k, v in s.items() if k not in ("nodes",)}
    out["composition"] = {"space": "2d", "viewBox": [0, 0, VW, VH]}
    out["render"] = dict(s["render"]); out["render"]["background"] = background
    out["render"].pop("motion_blur", None); out["render"].pop("camera", None)
    out["nodes"] = [world] + overlays
    with open(os.path.join(BUILD, dst + ".json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("canvas", dst, "over", src, len(overlays), "overlays")
    return out
