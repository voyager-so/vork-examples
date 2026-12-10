"""The light rig: soft cards, flags and the table, placed from the camera's point of view.

Watch macro photography is lit by what the metal reflects. A flat polished face shows the
one patch of the set that lies in its mirror direction, so that patch is a card with a ramp
across it (black at one side, full at the other) and black-polished steel comes out as a
gradient. The key is small and well off the mirror direction: only grained surfaces turned
the right way send it back, which separates the Geneva stripes and gives the hard, contrasty
modelling. A narrow strip rakes in low for the bevels, and everything else is black.
Coordinates are movement millimetres.
"""
import numpy as np

from .camera import to_world, dir_to_world

DEG = np.pi / 180
MM = 0.001


def direction(az, el):
    az, el = az * DEG, el * DEG
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def card(name, pos, target, size, luminance, edge=0.22, color=(1.0, 1.0, 1.0), ramp=None, **kw):
    """Emitting soft card facing `target`.

    ramp: (axis, origin, width_mm, floor[, gamma]) in movement coordinates: the card is dark on
    the side `axis` points away from and reaches full brightness `width_mm` further along it.
    """
    n = np.asarray(target, float) - np.asarray(pos, float)
    inputs = dict(luminance=luminance, edge=edge, color=list(color), **kw)
    if ramp is not None:
        axis, origin, width, floor = ramp[:4]
        inputs.update(ramp_axis=[float(x) for x in dir_to_world(np.asarray(axis, float))],
                      ramp_origin=[float(x) for x in to_world(origin)], ramp_width=float(width) * MM,
                      ramp_floor=float(floor), ramp_gamma=float(ramp[4]) if len(ramp) > 4 else 1.0)
    return dict(name=name, size=size, pos=pos, normal=tuple(n), material={'program': 'softcard', 'inputs': inputs})


def flag(name, pos, target, size):
    n = np.asarray(target, float) - np.asarray(pos, float)
    return dict(name=name, size=size, pos=pos, normal=tuple(n),
                material={'inputs': {'base_color': [0.004, 0.004, 0.004], 'specular_roughness': 0.9}})


def table(z, size=700, color=(0.010, 0.010, 0.012), rough=0.35, normal=(0, 0, 1)):
    return dict(name='table', size=(size, size), pos=(0, 0, z), normal=normal,
                material={'program': 'finish', 'inputs': dict(color=list(np.array(color) * 4), roughness=rough, finish='frosted',
                                                              groove=0.5, pitch=0.05)})


def rig(v, kind='card', s=1.0, fill=0.8, key=19.0, kicker=8.0, accent=0.0, key_turn=38.0, key_lift=8.0,
        table_z=-9.0, ambient=0.002, with_table=True, front=0.0, front_lift=14.0,
        key_size=(80, 120), ramp_width=95.0, ramp_floor=0.012, ramp_turn=0.0, ramp_shift=0.0, kick_size=(34, 300),
        rim=0.0, bounce=0.0, env=None, env_gain=0.06, env_turn=0.0):
    """Lights placed from the camera's point of view. Returns (lights, set pieces).

    Flat faces mirror the direction `m` opposite the camera. The mirror card sits on m with a
    ramp across it, running from black on the side away from the key to full on the key side,
    so mirror-polished parts show a gradient across the frame (ramp_turn rotates the ramp
    about m, ramp_shift slides its mid-point sideways in mm, ramp_width is its length on the
    card). The key is a small card key_turn degrees off m; the kicker is a strip low on the
    other side. `front` adds a card just above the lens for parts tucked under the balance,
    `rim` a strip behind the subject for edge light, `bounce` a broad dim card low on the key
    side that keeps the shadow side of flanks from going to nothing.
    env names an equirectangular HDR image (scene-relative) used as a dim surround in place of
    the flat ambient: a real studio in the flanks and bevels instead of plain black. The scene
    builder must declare it under `images` and bind it with std/environment_image.
    kind='rect' uses rectangle lights for the key, kicker and front card (direct light sampling;
    the mirror card stays an emitting card because its ramp is the point of it).
    s = -1 mirrors the rig for the dial side.
    """
    f = np.asarray(v['target'], float)
    d = np.asarray(v['eye'], float) - f
    d /= np.linalg.norm(d)
    m = np.array([-d[0], -d[1], d[2]])                       # mirror of the view in a z-facing plane
    az = np.degrees(np.arctan2(m[1], m[0]))
    el = np.degrees(np.arcsin(np.clip(m[2] * s, -1, 1)))
    flip = np.array([1.0, 1.0, s])

    def at(az_, el_, dist):
        return f + direction(az_, el_) * flip * dist

    # the key is a fixed angle away from the mirror direction, swung round sideways
    ms = m * flip
    side = np.cross([0.0, 0.0, 1.0], ms)
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0.0, 0.0])
    kd = np.cos(key_turn * DEG) * ms + np.sin(key_turn * DEG) * side
    kd = kd + np.array([0, 0, np.sin(key_lift * DEG)])
    kd[2] = max(kd[2], 0.25)
    kd /= np.linalg.norm(kd)
    key_pos = f + kd * flip * 300

    # mirror card: centred a little above m so it never drops below the horizon of the part
    mirror_el = max(el, 32)
    mirror_pos = at(az, mirror_el, 330)
    md = (mirror_pos - f) / 330
    up_c = np.cross(md, side * flip)
    up_c /= np.linalg.norm(up_c)
    side_c = np.cross(up_c, md)                              # sideways on the card, toward the key
    if np.dot(side_c, key_pos - mirror_pos) < 0:
        side_c = -side_c
    ca, sa = np.cos(ramp_turn * DEG), np.sin(ramp_turn * DEG)
    axis = ca * side_c + sa * up_c
    # the patch of the card that flat faces show is centred where m (not the lifted centre) meets it
    hit = f + ms * flip * 330
    origin = hit + axis * ramp_shift
    pieces = [card('fill_card', tuple(mirror_pos), tuple(f), (420, 380), fill, edge=0.30,
                   ramp=(axis, origin, ramp_width, ramp_floor, 1.6))]
    lights = [dict(name='ambient', shape='environment', energy=ambient)]
    if env:
        lights[0].update(energy=env_gain, image=env, turn=env_turn)

    specs = [('key_card', key_pos, key_size, key, 0.30),
             ('kick_card', at(az - 75, 22, 300), kick_size, kicker, 0.3)]
    if front > 0:
        caz = np.degrees(np.arctan2(d[1], d[0]))
        cel = np.degrees(np.arcsin(np.clip(d[2] * s, -1, 1)))
        specs.append(('front_card', at(caz + 16, cel + front_lift, 240), (200, 120), front, 0.3))
    if rim > 0:
        specs.append(('rim_card', at(az + 12, 12, 320), (300, 26), rim, 0.3))
    if bounce > 0:
        specs.append(('bounce_card', at(az + 105, 30, 320), (300, 300), bounce, 0.4))
    for name, pos, size, lum, edge in specs:
        if kind == 'card':
            pieces.append(card(name, tuple(pos), tuple(f), size, lum, edge=edge))
        else:
            area = size[0] * size[1] * 1e-6
            lights.append(dict(name=name, shape='rectangle', pos=tuple(pos), target=tuple(f), size=size,
                               energy=float(np.pi * area * lum)))
    if accent > 0:
        lights.append(dict(name='accent', shape='point', pos=tuple(at(az + 150, 60, 260)), energy=accent, radius=2.0))
    if with_table:
        pieces.append(table(table_z if s > 0 else -table_z, normal=(0, 0, s)))
    return lights, pieces
