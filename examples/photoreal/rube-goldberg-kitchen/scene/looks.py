"""Everything the camera sees: materials, the room, the machine's dressing, props and light."""
import json, math, random
from math import sin, cos, pi, radians
from pathlib import Path
import numpy as np
from kit import Frame, qaxis, qmul, qrot, yaw
from meshkit import (link, write_geometry, box_arrays, merge, transform, rot_x, rot_y, rot_z, quat_matrix,
                     sphere_arrays, gltf_arrays, SHARED)
from phys import COUNTER, TABLE, CX_FRONT

from phys import ROOM
PH = SHARED / 'polyhaven'


class Look:
    def __init__(self, m):
        self.m = m
        self.nodes, self.geometry, self.materials, self.images = [], {}, {}, {}
        self.rnd = random.Random(3)
        self.base_materials()

    # ---------------- materials ----------------
    def image(self, key, file, data=False):
        if key not in self.images:
            self.images[key] = {'file': file}
            if data:
                self.images[key]['color_space'] = 'Non-Color'
        return key

    def ph_tex(self, name, aid, tint=(1, 1, 1), rough=1.0, normal=1.0, **extra):
        d = PH / aid
        def find(*pats):
            for p in pats:
                hit = sorted(d.glob(p))
                if hit:
                    return link(f'polyhaven/{aid}/{hit[0].name}')
        inputs = {}
        f = find('*diff*_2k.jpg', '*Diffuse*_2k.jpg', '*diff*', '*Diffuse*', '*col*')
        inputs['base_color'] = {'image': self.image(name + '_d', f), 'factor': list(tint)}
        f = find('*rough*_2k.jpg', '*Rough*_2k.jpg', '*rough*', '*Rough*')
        if f:
            inputs['specular_roughness'] = {'image': self.image(name + '_r', f, True), 'factor': rough}
        f = find('*nor_gl*_2k.jpg', '*nor_gl*.jpg', '*nor_gl*')
        if f and normal:
            inputs['geometry_normal'] = {'image': self.image(name + '_n', f, True)}
        inputs.update(extra)
        self.materials[name] = {'inputs': inputs}
        return name

    def flat(self, name, color, rough=0.5, **extra):
        self.materials[name] = {'inputs': dict(base_color=list(color), specular_roughness=rough, **extra)}
        return name

    def label(self, name, file, rough=0.55, tint=(1, 1, 1), **extra):
        self.materials[name] = {'inputs': dict(base_color={'image': self.image(name + '_i', file), 'factor': list(tint)},
                                               specular_roughness=rough, **extra)}
        return name

    def base_materials(self):
        t = self.ph_tex
        t('terracotta', 'terracotta_floor_tiles', rough=0.9)
        t('plaster', 'white_plaster_02', tint=(0.93, 0.89, 0.80))
        self.materials['plaster']['inputs']['base_color'] = [0.80, 0.76, 0.66]
        self.materials['plaster']['inputs']['specular_roughness'] = 0.85
        t('tiles', 'long_white_tiles', tint=(0.92, 0.93, 0.88), rough=0.8)
        t('worktop', 'kitchen_wood', tint=(0.86, 0.76, 0.62))
        t('boardwood', 'kitchen_wood', tint=(1.0, 0.9, 0.74))
        t('plank', 'old_planks_02', tint=(0.9, 0.8, 0.66))
        t('ply', 'plywood', tint=(0.95, 0.86, 0.7))
        t('beam', 'dark_wood', tint=(0.75, 0.68, 0.6))
        t('tablewood', 'wood_table_worn', tint=(0.9, 0.8, 0.7))
        f = self.flat
        f('sage', (0.30, 0.36, 0.29), 0.45, coat_weight=0.15, coat_roughness=0.3)
        f('sage_dark', (0.20, 0.25, 0.20), 0.5)
        f('cream_paint', (0.82, 0.78, 0.66), 0.42)
        f('cream_enamel', (0.86, 0.83, 0.74), 0.22, coat_weight=0.6, coat_roughness=0.12)
        f('blue_enamel', (0.10, 0.18, 0.32), 0.25, coat_weight=0.6, coat_roughness=0.1)
        f('black_enamel', (0.03, 0.035, 0.04), 0.22, coat_weight=0.7, coat_roughness=0.1)
        f('iron', (0.045, 0.045, 0.048), 0.55, base_metalness=0.7)
        f('brass', (0.72, 0.52, 0.22), 0.35, base_metalness=1.0)
        f('steel', (0.62, 0.63, 0.64), 0.32, base_metalness=1.0)
        f('alu', (0.70, 0.71, 0.72), 0.48, base_metalness=1.0)
        f('pages', (0.85, 0.80, 0.68), 0.85)
        f('gilt', (0.80, 0.62, 0.25), 0.4, base_metalness=0.9)
        f('white_glaze', (0.88, 0.87, 0.82), 0.12, coat_weight=0.8, coat_roughness=0.05)
        f('blue_glaze', (0.12, 0.22, 0.42), 0.14, coat_weight=0.8, coat_roughness=0.05)
        f('cork', (0.50, 0.36, 0.22), 0.9)
        f('slate', (0.07, 0.075, 0.08), 0.75)
        f('foil', (0.80, 0.68, 0.36), 0.38, base_metalness=0.9)
        f('glass', (1, 1, 1), 0.02, transmission_weight=1.0, geometry_thin_walled=True)
        f('dark', (0.02, 0.02, 0.02), 0.8)
        f('linen', (0.80, 0.76, 0.66), 0.9, fuzz_weight=0.4)
        f('crust', (0.62, 0.36, 0.13), 0.7)
        f('stoneware', (0.55, 0.42, 0.28), 0.28, coat_weight=0.7, coat_roughness=0.12)
        self.materials['marble'] = {'inputs': dict(base_color={'image': self.image('marble_d', link('marble_01_diff_1k.jpg'))}, specular_roughness=0.18, coat_weight=0.3, coat_roughness=0.1)}
        f('linen_red', (0.62, 0.14, 0.12), 0.9, fuzz_weight=0.4)
        for i, c in enumerate([(0.62, 0.33, 0.07), (0.52, 0.25, 0.05), (0.70, 0.42, 0.11)]):
            f(f'puff{i}', c, 0.75)
        self.materials['orange'] = {'inputs': dict(base_color={'attribute': 'COLOR_0'}, specular_roughness=0.42,
                                                   coat_weight=0.25, coat_roughness=0.35)}
        self.materials['melon'] = {'inputs': dict(base_color={'attribute': 'COLOR_0'}, specular_roughness=0.36,
                                                  coat_weight=0.35, coat_roughness=0.25)}
        for n in ('cereal', 'crackers', 'tea', 'matchbox', 'butter', 'flour', 'tin_tomato', 'tin_beans', 'breadbin'):
            self.label(n, f'tex/{n}.png', 0.5 if n != 'butter' else 0.3)
        self.materials['butter']['inputs'].update(base_metalness=0.6)
        self.materials['breadbin']['inputs'].update(coat_weight=0.5, coat_roughness=0.15, specular_roughness=0.3)
        for i in range(7):
            self.label(f'cover{i}', f'tex/book{i}.png', 0.62)
            self.label(f'spine{i}', f'tex/book{i}_spine.png', 0.62)
        self.box_colors = {'cereal': (0.85, 0.62, 0.16), 'crackers': (0.42, 0.08, 0.10), 'tea': (0.10, 0.26, 0.18),
                           'matchbox': (0.25, 0.14, 0.08), 'butter': (0.80, 0.68, 0.36), 'flour': (0.84, 0.80, 0.70)}
        for k, c in self.box_colors.items():
            f(k + '_side', c, 0.55)

    # ---------------- node helpers ----------------
    def geo(self, key, part, colors=None):
        if key not in self.geometry:
            P, N, UV, groups = part
            self.geometry[key] = write_geometry(key, P, N, UV, groups, colors)
        return key

    def mesh(self, name, geometry, materials, t=(0, 0, 0), q=None, **kw):
        n = dict(type='mesh', name=name, geometry=geometry, materials=list(materials), translation=list(t), **kw)
        if q is not None:
            n['rotation'] = list(q)
        self.nodes.append(n)
        return n

    def box(self, name, size, c, mats, q=None, bevel=0.003, uv='fit', key=None, **kw):
        mats_list = [mats] if isinstance(mats, str) else list(mats)
        idx = 0 if isinstance(mats, str) else list(range(len(mats_list)))
        if not isinstance(mats, str) and len(mats_list) == 6:
            uniq = []
            idx = []
            for mm in mats_list:
                if mm not in uniq:
                    uniq.append(mm)
                idx.append(uniq.index(mm))
            mats_list = uniq
        key = key or ('bx_' + name.replace(' ', '_'))
        self.geo(key, box_arrays(size, bevel, idx, uv))
        return self.mesh(name, key, mats_list, c, q, **kw)

    def std(self, name, spec, mat, t, q=None, **kw):
        key = 'sd_' + name.replace(' ', '_')
        self.geometry[key] = spec
        return self.mesh(name, key, [mat], t, q, **kw)

    def asset(self, name, aid, t, yaw_deg=0.0, scale=1.0, res=None, **kw):
        d = PH / aid
        g = sorted(d.glob('*.gltf'))[0]
        j = json.loads(g.read_text())
        link(f'polyhaven/{aid}/{g.name}')
        for b in j['buffers']:
            link(f'polyhaven/{aid}/{b["uri"]}')
        for im in j.get('images', []):
            link(f'polyhaven/{aid}/{im["uri"]}')
        s = [scale] * 3 if isinstance(scale, (int, float)) else list(scale)
        n = dict(type='asset', name=name, file=f'assets/polyhaven/{aid}/{g.name}', translation=list(t),
                 rotation=qaxis([0, 1, 0], radians(yaw_deg)), scale=s, **kw)
        self.nodes.append(n)
        return n

    def ph_material(self, name, tex, **extra):
        inputs = {}
        if 'diff' in tex:
            inputs['base_color'] = {'image': self.image(name + '_d', link(tex['diff']))}
        if 'arm' in tex:
            inputs['specular_roughness'] = {'image': self.image(name + '_arm', link(tex['arm']), True), 'channel': 'g'}
        if 'nor' in tex:
            inputs['geometry_normal'] = {'image': self.image(name + '_n', link(tex['nor']), True)}
        inputs.update(extra)
        self.materials[name] = {'inputs': inputs}
        return name

    # ---------------- machine bodies ----------------
    def book_part(self, h, t, w, i):
        """Local frame of a standing domino: x thickness, y height, z depth. Spine faces +z (the camera side)."""
        c = 0.003
        cov = [0, 0, 3, 3, 1, 3]    # +x cover art, -x cover art, edges, spine on +z
        front = box_arrays([c, h, w], 0.0012, [0, 0, 0, 0, 0, 0], 'fit', (t / 2 - c / 2, 0, 0))
        back = box_arrays([c, h, w], 0.0012, [0, 0, 0, 0, 0, 0], 'fit', (-t / 2 + c / 2, 0, 0))
        spine = box_arrays([t, h, c], 0.0012, [1, 1, 1, 1, 1, 1], 'fit', (0, 0, w / 2 - c / 2))
        pages = box_arrays([t - 2 * c, h - 0.008, w - c - 0.004], 0.0005, 2, 0.05, (0, 0, -c / 2 - 0.002))
        return merge([front, back, spine, pages])

    def label_box_part(self, size, bevel=0.002):
        """Box whose two big faces (+x/-x) carry art (material 0) and the rest a plain colour (1)."""
        return box_arrays(size, bevel, [0, 0, 1, 1, 1, 1], 'fit')

    def body_look(self, b):
        """Returns (geometry key, materials) for a machine body."""
        look, kind = b['look'], b['kind']
        if look == 'apple':
            part, tex = gltf_arrays('food_apple_01', scale=b['radius'] / 0.0475)
            self.ph_material('apple_m', tex, coat_weight=0.3, coat_roughness=0.25)
            return self.geo('g_apple', part), ['apple_m']
        if look.startswith('book'):
            i = int(look[4:])
            h, t, w = b['size'][1], b['size'][0], b['size'][2]
            key = f"g_{b['label']}"
            return self.geo(key, self.book_part(h, t, w, i)), [f'cover{i}', f'spine{i}', 'pages']
        if look == 'orange':
            rnd = random.Random(hash(b['label']) % 1000)
            ax = np.array([rnd.uniform(-1, 1) for _ in range(3)]); ax /= np.linalg.norm(ax)
            def col(d):
                base = np.array([0.90, 0.36, 0.035])
                mott = 0.06 * math.sin(9 * d[0] + 3 * d[2]) * math.sin(7 * d[1] + 1.3) + 0.05 * math.sin(23 * d[0] * d[1] + 11 * d[2])
                c = base * (1 + mott)
                if d[1] > 0.985:
                    c = np.array([0.16, 0.22, 0.05])        # stem scar
                elif d @ ax > 0.93:
                    c = c * np.array([1.0, 1.25, 1.0]) * 0.92   # a paler patch so the roll reads
                return np.clip(c, 0, 1)
            P, N, UV, G, C = sphere_arrays(b['radius'], 40, 28, col, 0.97, 0.05)
            return self.geo(f"g_{b['label']}", (P, N, UV, G), C), ['orange']
        if look == 'melon':
            def col(d):
                # Real watermelon: about ten dark bands running pole to pole on lighter green, each with its own
                # width and ragged, feathered edges; fine dark veining between them; pale ground spot.
                ph = math.atan2(d[2], d[0])
                y = d[1]
                k = round((ph + math.pi) / (2 * math.pi) * 10) % 10
                centre = -math.pi + k * 2 * math.pi / 10 + 0.07 * math.sin(k * 2.7 + 1.0)
                dphi = (ph - centre + math.pi) % (2 * math.pi) - math.pi
                half = 0.105 + 0.03 * math.sin(k * 1.9) + 0.02 * math.sin(3.1 * y + k)
                rag = (0.035 * math.sin(37 * y + 5 * k) + 0.025 * math.sin(83 * y + 11 * k + 2 * math.sin(19 * y)) +
                       0.018 * math.sin(151 * y + 3 * k))
                wander = 0.05 * math.sin(2.3 * y + k * 1.3)
                dist = abs(dphi - wander) - half - rag
                band = min(1.0, max(0.0, 0.5 - dist / 0.035))
                vein = max(0.0, math.sin(64 * ph + 6 * math.sin(9 * y + k)) - 0.72) * 1.6 * (1 - band)
                pole = min(1.0, max(0.0, (abs(y) - 0.90) / 0.08))
                light = np.array([0.34, 0.50, 0.17]) * (0.93 + 0.07 * math.sin(23 * y + 7 * ph))
                dark = np.array([0.030, 0.115, 0.035])
                c = light * (1 - band) + dark * band
                c = c * (1 - 0.45 * vein)
                c = c * (1 - pole) + np.array([0.10, 0.20, 0.06]) * pole
                spot = max(0.0, d[0] * 0.5 - d[1] * 0.62 + d[2] * 0.6 - 0.80) / 0.20   # where it lay in the field
                c = c * (1 - min(1.0, spot) * 0.6) + np.array([0.62, 0.58, 0.28]) * min(1.0, spot) * 0.6
                if abs(y) > 0.9965:
                    c = np.array([0.30, 0.24, 0.12])
                return c
            P, N, UV, G, C = sphere_arrays(b['radius'], 320, 160, col, 1.0, 0.012)
            return self.geo('g_melon', (P, N, UV, G), C), ['melon']
        if look == 'pin':
            r, l = b['radius'], b['length']
            prof = [[0, -l / 2], [r - 0.004, -l / 2], [r, -l / 2 + 0.004], [r, l / 2 - 0.004], [r - 0.004, l / 2], [0, l / 2]]
            self.geometry['g_pin'] = {'std': 'revolve', 'profile': prof, 'segments': 64}
            return 'g_pin', ['marble']
        if look.startswith('puff'):
            self.geometry.setdefault('g_puff', {'std': 'sphere', 'radius': b['radius'], 'segments': 14, 'rings': 9})
            return 'g_puff', [look]
        size = b.get('size')
        key = f"g_{b['label']}"
        if look in ('matchbox', 'butter', 'crackers', 'cereal_a', 'teabox', 'flour'):
            art = {'cereal_a': 'cereal', 'teabox': 'tea'}.get(look, look)
            return self.geo(key, self.label_box_part(size)), [art, art + '_side']
        if look == 'paperback':
            return self.geo(key, self.book_part(size[1], size[0], size[2], 4)), ['cover4', 'spine4', 'pages']
        if look == 'cookbook':
            return self.geo(key, self.book_part(size[1], size[0], size[2], 0)), ['cover0', 'spine0', 'pages']
        if look in ('chopboard', 'breadboard', 'board1', 'board3'):
            part, tex = gltf_arrays('wooden_cutting_board', R=rot_z(pi / 2))
            P = part[0]
            ext = P.max(0) - P.min(0)
            sc = np.array(size) / ext
            part = (P * sc, part[1] / sc / np.linalg.norm(part[1] / sc, axis=1, keepdims=True), part[2], part[3])
            tint = {'chopboard': (1, 1, 1), 'breadboard': (0.8, 0.72, 0.62), 'board1': (1.0, 0.92, 0.8), 'board3': (0.72, 0.6, 0.5)}[look]
            mname = 'cutboard_' + look
            self.ph_material(mname, tex)
            self.materials[mname]['inputs']['base_color']['factor'] = list(tint)
            return self.geo(key, part), [mname]
        if look == 'tray':      # enamel tray: cream with a blue rim
            return self.geo(key, box_arrays(size, 0.004, [0, 0, 1, 1, 1, 1], 'fit')), ['cream_enamel', 'blue_enamel']
        if look == 'board2':    # slate cheese board
            return self.geo(key, box_arrays(size, 0.002, 0, 'fit')), ['slate']
        return self.geo(key, box_arrays(size, 0.003, 0, 'fit')), ['boardwood']

    # ---------------- machine fixed parts ----------------
    DECOR_ONLY = ('ramp prop', 'plank prop a', 'plank prop b', 'trough base')
    HIDDEN = ('etray floor', 'baguette', 'chair seat', 'step 1', 'step 2', 'step 3', 'table top', 'jar 0', 'jar 1', 'jar 2', 'sheet', 'crock')

    def fixed_look(self, f):
        """Adds the visible node(s) for a fixed part. Returns True if that node doubles as the collider node."""
        name, look, size, c, q = f['name'], f['look'], f['size'], f['translation'], f['rotation']
        R = quat_matrix(q)
        if name == 'bread box':
            self.box(name, size, c, ['cream_enamel', 'cream_enamel', 'cream_enamel', 'cream_enamel', 'breadbin', 'cream_enamel'], q, 0.008)
            return True
        if look == 'breadbox':
            self.box(name, size, c, 'cream_enamel', q, 0.002); return True
        if look in ('board', 'plank', 'trough'):
            mat = {'board': 'boardwood', 'plank': 'plank', 'trough': 'ply'}[look]
            self.box(name, size, c, mat, q, 0.0025, uv=0.5); return True
        if look == 'tinstack':
            r = min(size[0], size[2]) / 2 * 0.95
            self.std(name, {'std': 'cylinder', 'radius': r, 'height': size[1], 'segments': 48},
                     'tin_tomato' if 'ramp' in name else 'tin_beans', c)
            self.std(name + ' lid', {'std': 'cylinder', 'radius': r * 1.012, 'height': 0.004, 'segments': 48}, 'steel',
                     [c[0], c[1] + size[1] / 2, c[2]])
            return False
        if look == 'books_flat':
            n = max(1, round(size[1] / 0.035))
            th = size[1] / n
            for k in range(n):
                i = (k * 3 + len(name)) % 7
                part = self.book_part(min(size[0], 0.26) * 0.98, th * 0.98, min(size[2], 0.2) * 0.98, i)
                part = transform(part, rot_z(pi / 2) @ rot_x(0.0))
                key = self.geo(f"g_{name.replace(' ', '_')}_{k}", part)
                qq = qmul(q, qaxis([0, 1, 0], self.rnd.uniform(-0.12, 0.12)))
                self.mesh(f'{name} {k}', key, [f'cover{i}', f'spine{i}', 'pages'],
                          [c[0], c[1] - size[1] / 2 + th * (k + 0.5), c[2]], qq)
            return False
        if name == 'sheet':
            # thin aluminium sheet on top of the (hidden) thick collider slab
            up = R @ np.array([0, 1, 0])
            top = np.array(c) + up * (size[1] / 2 - 0.0015)
            self.box('sheet metal', [size[0] + 0.024, 0.003, size[2] + 0.024], top, 'alu', q, 0.001)
            self.box('sheet prop', [0.30, c[1] - COUNTER + 0.02, 0.05], [c[0] - 0.03, (c[1] + COUNTER) / 2 + 0.004, c[2] - 0.12], 'beam', bevel=0.004, uv=0.5)
            self.box('sheet prop 2', [0.05, c[1] - COUNTER - 0.02, 0.05], [c[0] - 0.15, (c[1] + COUNTER) / 2 - 0.012, c[2] + 0.10], 'beam', bevel=0.004, uv=0.5)
            return False
        if look == 'sheet':
            self.box(name, size, c, 'alu', q, 0.002); return True
        if look == 'etray':
            self.box(name + ' skin', [size[0], 0.004, size[2]], [c[0], c[1] + size[1] / 2 - 0.002, c[2]], 'cream_enamel', q, 0.001)
            return False
        if look == 'etray_rim':
            self.box(name, size, c, 'blue_enamel', q, 0.003); return True
        if look == 'crock':
            h, r = size[1], 0.062
            prof = [[0, 0], [r * 0.9, 0], [r, 0.015], [r * 1.04, h * 0.5], [r, h - 0.02], [r * 1.06, h - 0.012], [r * 1.06, h],
                    [r * 0.93, h], [r * 0.9, h - 0.03], [0, h - 0.03]]
            self.std(name + ' pot', {'std': 'revolve', 'profile': prof, 'segments': 64}, 'stoneware', [c[0], c[1] - h / 2, c[2]])
            return False
        if look == 'baguette':
            L_, r = size[0], 0.031
            prof = [[0, -L_ / 2], [r * 0.55, -L_ / 2 + 0.012], [r * 0.95, -L_ / 2 + 0.05], [r, 0], [r * 0.95, L_ / 2 - 0.05],
                    [r * 0.55, L_ / 2 - 0.012], [0, L_ / 2]]
            qq = qmul(q, qaxis([0, 0, 1], pi / 2))
            self.std(name + ' loaf', {'std': 'revolve', 'profile': prof, 'segments': 40}, 'crust',
                     [c[0], c[1] - size[1] / 2 + r * 0.9, c[2]], qq, scale=[1.0, 1.0, 0.9])
            return False
        if look == 'jar':
            h, r = size[1], 0.052
            prof = [[0, 0], [r * 0.85, 0], [r, 0.012], [r, h * 0.72], [r * 0.8, h * 0.84], [r * 0.8, h * 0.9], [0, h * 0.9]]
            base = [c[0], c[1] - h / 2, c[2]]
            self.std(name + ' pot', {'std': 'revolve', 'profile': prof, 'segments': 48},
                     ['white_glaze', 'blue_glaze', 'white_glaze'][int(name[-1]) % 3], base)
            self.std(name + ' cork', {'std': 'cylinder', 'radius': r * 0.78, 'height': 0.03, 'segments': 32}, 'cork',
                     [c[0], c[1] + h * 0.42, c[2]])
            return False
        if name == 'chair seat':
            self.asset('stool', 'wooden_stool_01', [c[0], 0, c[2]], 20, [0.95, (c[1] + size[1] / 2) / 0.437, 0.95])
            return False
        if name == 'table top':
            return False
        if look == 'stool':
            return False
        if look == 'room':
            return False
        self.box(name, size, c, 'boardwood', q, 0.003)
        return True

    def machine_extras(self):
        """Visible furniture that the hidden colliders stand in for."""
        m = self.m
        FD, TF = m.FD, m.TF
        s_t, L, W = m.table
        # table: Poly Haven model stretched to the collider's top
        self.asset('table', 'wooden_table_02', FD.p(s_t + L / 2, 0, 0), -math.degrees(FD.phi),
                   [L / 1.134, TABLE / 0.799, W / 0.706])
        # step stool: treads, risers left open, two stringers
        s_r1, s_end = m.stool
        q = FD.q()
        treads = [0.18, 0.18, 0.22]
        s_k = s_r1
        for k in range(1, 4):
            d = treads[k - 1]
            self.box(f'tread {k}', [d + 0.015, 0.028, 0.42], FD.p(s_k + d / 2 - 0.0075, 0, 0.21 * k - 0.014), 'sage', q, 0.004)
            self.box(f'riser {k}', [0.018, 0.21 - 0.028, 0.40], FD.p(s_k + 0.009, 0, 0.21 * k - 0.028 - (0.21 - 0.028) / 2),
                     'sage_dark', q, 0.002)
            for sg in (-1, 1):
                self.box(f'stringer {k} {sg}', [s_end - s_k, 0.21, 0.02],
                         FD.p((s_k + s_end) / 2, sg * 0.20, 0.21 * (k - 0.5) - 0.014), 'sage', q, 0.003)
            s_k += d
        # bowl
        b = m.bowl
        rim, h = b['rim'], b['h']
        prof = [[0, 0], [0.034, 0], [0.038, 0.004], [rim * 0.78, h * 0.55], [rim, h], [rim - 0.004, h + 0.001],
                [rim * 0.74, h * 0.56], [0.03, 0.009], [0, 0.008]]
        self.geometry['g_bowl'] = {'std': 'revolve', 'profile': prof, 'segments': 64}
        self.mesh('bowl', 'g_bowl', ['white_glaze'], TF.p(b['s'], 0, TABLE))
        return dict(node='bowl', shape=dict(type='triangle_mesh'), friction=0.4)

    # ---------------- room ----------------
    def room(self):
        R = ROOM
        x0, x1, z0, z1, H = R['x0'], R['x1'], R['z0'], R['z1'], R['h']
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        B = self.box
        B('floor tiles', [x1 - x0 + 0.4, 0.1, z1 - z0 + 0.4], [cx, -0.05, cz], 'terracotta', bevel=0, uv=1.5)
        B('ceiling', [x1 - x0 + 0.4, 0.1, z1 - z0 + 0.4], [cx, H + 0.05, cz], 'plaster', bevel=0, uv=2.0)
        for i, z in enumerate((-1.25, 0.45, 2.15)):
            B(f'beam {i}', [x1 - x0, 0.17, 0.15], [cx, H - 0.085, z], 'beam', bevel=0.008, uv=1.2)
        T = 0.2
        # windows: (wall, a0, a1, y0, y1)
        self.wall('north', 'z', z0, x0, x1, [(-0.85, 1.05, 1.10, 2.15)], -1)
        self.wall('east', 'x', x1, z0, z1, [(-1.80, -0.66, 1.08, 2.15)], 1)
        self.wall('south', 'z', z1, x0, x1, [], 1)
        self.wall('west', 'x', x0, z0, z1, [(1.55, 2.45, 0.0, 2.05)], -1)
        # skirting
        B('skirt s', [x1 - x0, 0.12, 0.018], [cx, 0.06, z1 - 0.009], 'cream_paint')
        B('skirt w', [0.018, 0.12, 1.55 + 2.3 - 0.62], [x0 + 0.009, 0.06, (z0 + 0.62 + 1.55) / 2 + 0.0], 'cream_paint')
        B('skirt e', [0.018, 0.12, z1 - 0.85], [x1 - 0.009, 0.06, (z1 + 0.85) / 2], 'cream_paint')
        # outside the garden door: a bright porch floor so the doorway glows
        self.counters()

    def wall(self, name, axis, at, a0, a1, openings, out):
        """Plaster wall on a plane; openings get a painted frame and glass. out=+1/-1 is the outward direction."""
        H, T = ROOM['h'], 0.22
        def put(nm, lo, hi, y0, y1, mat='plaster', thick=T, inset=0.0, bevel=0.0, uv=2.0):
            if hi - lo < 1e-4 or y1 - y0 < 1e-4:
                return
            mid, ln = (lo + hi) / 2, hi - lo
            pos = at + out * (thick / 2 + inset)
            if axis == 'z':
                self.box(nm, [ln, y1 - y0, thick], [mid, (y0 + y1) / 2, pos], mat, bevel=bevel, uv=uv)
            else:
                self.box(nm, [thick, y1 - y0, ln], [pos, (y0 + y1) / 2, mid], mat, bevel=bevel, uv=uv)
        edges = sorted(openings)
        cur = a0 - 0.2
        for k, (o0, o1, y0, y1) in enumerate(edges):
            put(f'{name} wall {k}', cur, o0, 0, H)
            put(f'{name} under {k}', o0, o1, 0, y0)
            put(f'{name} over {k}', o0, o1, y1, H)
            cur = o1
            # frame, set a little into the reveal
            fw = 0.055
            ins = 0.07
            for nm, lo, hi, ya, yb in ((f'{name} frame l{k}', o0, o0 + fw, y0, y1), (f'{name} frame r{k}', o1 - fw, o1, y0, y1),
                                       (f'{name} frame t{k}', o0, o1, y1 - fw, y1), (f'{name} frame b{k}', o0, o1, y0, y0 + fw)):
                put(nm, lo, hi, ya, yb, 'cream_paint', 0.07, ins, 0.004)
            if y0 > 0.5:      # a window: mullions, glass, sill
                mid = (o0 + o1) / 2
                put(f'{name} mullion v{k}', mid - 0.02, mid + 0.02, y0, y1, 'cream_paint', 0.05, ins + 0.01, 0.004)
                put(f'{name} mullion h{k}', o0, o1, y0 + (y1 - y0) * 0.62 - 0.02, y0 + (y1 - y0) * 0.62 + 0.02, 'cream_paint', 0.05, ins + 0.01, 0.004)
                put(f'{name} glass {k}', o0 + fw, o1 - fw, y0 + fw, y1 - fw, 'glass', 0.004, ins + 0.03)
                self.nodes[-1].update(visible_shadow=False)
                put(f'{name} sill {k}', o0 - 0.05, o1 + 0.05, y0 - 0.035, y0, 'cream_paint', 0.27, -0.05, 0.006)
            else:             # the garden door: glazed top half, standing ajar is beyond us; keep it shut
                put(f'{name} door {k}', o0 + fw, o1 - fw, 0.02, y1 - fw, 'sage', 0.045, ins + 0.01, 0.004)
                put(f'{name} door pane {k}', o0 + 0.2, o1 - 0.2, 1.1, y1 - 0.25, 'glass', 0.05, ins + 0.008)
                self.nodes[-1].update(visible_shadow=False)
        put(f'{name} wall end', cur, a1 + 0.2, 0, H)

    def cabinet_run(self, name, axis, lo, hi, front, back, face_dir):
        """Base cabinets under a worktop along x (axis 'x') or z. front/back are the depth coordinates."""
        top = COUNTER
        depth = abs(back - front)
        mid_d = (front + back) / 2
        ln = hi - lo
        def put(nm, a_mid, a_len, y_mid, y_len, d_mid, d_len, mat, bevel=0.003, uv='fit'):
            if axis == 'x':
                self.box(nm, [a_len, y_len, d_len], [a_mid, y_mid, d_mid], mat, bevel=bevel, uv=uv)
            else:
                self.box(nm, [d_len, y_len, a_len], [d_mid, y_mid, a_mid], mat, bevel=bevel, uv=uv)
        put(f'{name} carcass', (lo + hi) / 2, ln, (0.10 + top - 0.04) / 2, top - 0.04 - 0.10, mid_d + face_dir * -0.012, depth - 0.024, 'sage')
        put(f'{name} kick', (lo + hi) / 2, ln, 0.05, 0.10, mid_d - face_dir * 0.04, depth - 0.08, 'dark', 0)
        put(f'{name} worktop', (lo + hi) / 2, ln + 0.0, top - 0.02, 0.04, mid_d + face_dir * 0.01, depth + 0.02, 'worktop', 0.006, 1.1)
        n = max(1, round(ln / 0.52))
        w = ln / n
        for i in range(n):
            a = lo + w * (i + 0.5)
            fz = front + face_dir * 0.004
            put(f'{name} drawer {i}', a, w - 0.03, top - 0.04 - 0.02 - 0.075, 0.15, fz, 0.022, 'sage', 0.006)
            put(f'{name} door {i}', a, w - 0.03, 0.12 + (top - 0.04 - 0.19 - 0.12 - 0.02) / 2, top - 0.04 - 0.19 - 0.12 - 0.02, fz, 0.022, 'sage', 0.006)
            put(f'{name} panel {i}', a, w - 0.15, 0.12 + (top - 0.37) / 2, top - 0.37 - 0.12, fz + face_dir * 0.006, 0.016, 'sage_dark', 0.004)
            for j, yk in enumerate((top - 0.135, top - 0.30)):
                pos = [a, yk, fz + face_dir * 0.022] if axis == 'x' else [fz + face_dir * 0.022, yk, a]
                self.std(f'{name} knob {i} {j}', {'std': 'sphere', 'radius': 0.016, 'segments': 20, 'rings': 12}, 'brass', pos)

    def prism(self, name, pts, y0, y1, mat, tile=1.1):
        """Vertical prism over a convex polygon given as (x, z) points in counter-clockwise order seen from above."""
        P, N, UV, idx = [], [], [], []
        n = len(pts)
        def quad(a, b, c, d, nrm):
            k = len(P)
            for p in (a, b, c, d):
                P.append(p); N.append(nrm); UV.append(((p[0] + p[2]) / tile, p[1] / tile if abs(nrm[1]) < 0.5 else (p[2] - p[0]) / tile))
            idx.extend([k, k + 1, k + 2, k, k + 2, k + 3])
        for i in range(n):
            (xa, za), (xb, zb) = pts[i], pts[(i + 1) % n]
            e = np.array([xb - xa, 0, zb - za]); nrm = np.cross(e, [0, 1, 0]); nrm /= np.linalg.norm(nrm)
            cen = np.array([pts[:, 0].mean(), 0, pts[:, 1].mean()])
            if nrm @ (np.array([xa, 0, za]) - cen) < 0:
                nrm = -nrm
            quad([xa, y0, za], [xb, y0, zb], [xb, y1, zb], [xa, y1, za], nrm.tolist())
        for y, up in ((y1, 1.0), (y0, -1.0)):
            k = len(P)
            for x, z in pts:
                P.append([x, y, z]); N.append([0, up, 0]); UV.append((x / tile, z / tile))
            for i in range(1, n - 1):
                idx.extend([k, k + i, k + i + 1])
        P = np.array(P); N = np.array(N); idx = np.array(idx, '<u4').reshape(-1, 3)
        # make every triangle wind outward (match its stored normal)
        tri_n = np.cross(P[idx[:, 1]] - P[idx[:, 0]], P[idx[:, 2]] - P[idx[:, 0]])
        flip = np.einsum('ij,ij->i', tri_n, N[idx[:, 0]]) < 0
        idx[flip] = idx[flip][:, [0, 2, 1]]
        key = self.geo('pr_' + name.replace(' ', '_'), (P, N, np.array(UV), [(0, idx.reshape(-1))]))
        self.mesh(name, key, [mat])

    def counters(self):
        R = ROOM
        self.cabinet_run('ncab', 'x', R['x0'], R['x1'], -1.68, R['z0'], 1)
        z_a, z_b = self.m.corner
        self.cabinet_run('ecab', 'z', -1.68, z_a, CX_FRONT, R['x1'], -1)
        # the cut corner: worktop and carcass as extruded triangles
        for nm, y0, y1, mat, grow in (('ecorner top', COUNTER - 0.04, COUNTER, 'worktop', 0.014), ('ecorner carcass', 0.10, COUNTER - 0.04, 'sage', -0.012)):
            pts = np.array([[CX_FRONT, z_a - 0.001], [R['x1'], z_a - 0.001], [R['x1'], z_b]])
            cen = pts.mean(0)
            pts = cen + (pts - cen) * (1 + grow / 0.3)
            pts[:, 0] = np.minimum(pts[:, 0], R['x1']); pts[0, 1] = pts[1, 1] = z_a - 0.001
            self.prism(nm, pts, y0, y1, mat)
        # tiled splashbacks
        self.box('splash n', [R['x1'] - R['x0'], 0.5, 0.012], [0, COUNTER + 0.25, R['z0'] + 0.006], 'tiles', bevel=0, uv=0.9)
        self.box('splash e', [0.012, 0.5, z_b + 2.3], [R['x1'] - 0.006, COUNTER + 0.25, (z_b - 2.3) / 2], 'tiles', bevel=0, uv=0.9)

    # ---------------- props ----------------
    def decor(self):
        A = self.asset
        R = ROOM
        m = self.m
        C = COUNTER
        # north counter, away from the lane (lane is z=-1.99, x from -1.9 to 1.85)
        A('kettle', 'vintage_electric_kettle', [-2.12, C, -2.02], 200, 0.8)
        A('jug', 'jug_01', [-2.1, C, -1.82], 40, 1.0)
        for j, (jx, jz) in enumerate(((2.25, -0.33), (2.12, -0.42 + 0.9), (2.30, -0.20))):
            pass
        A('herb pot', 'potted_plant_02', [-0.55, 1.10, -2.38], 10, 0.3)
        A('herb pot 2', 'potted_plant_02', [0.75, 1.10, -2.40], 130, 0.26)
        A('vase sill', 'ceramic_vase_01', [0.15, 1.10, -2.40], 0, 0.45)
        # east counter clutter near the wall end and the corner
        A('pot enamel', 'pot_enamel_01', [2.24, C, -0.42], 70, 1.0)
        A('wine', 'wine_bottles_01', [2.33, C, -0.40], 90, 1.0, nodes={'wine_bottles_01_champagne': {'visible': False}})
        A('onion a', 'yellow_onion', [2.27, C, -0.18], 0, 1.0)
        A('onion b', 'yellow_onion', [2.33, C, -0.08], 140, 0.9)
        # range cooker on the east wall, south of the counter
        rz = m.corner[1] + 0.56
        self.range_cooker(2.07, rz)
        A('brass pot', 'brass_pot_01', [2.12, 0.92, rz - 0.23], 0, 0.8)
        A('brass pan', 'brass_pan_01', [2.05, 0.92, rz + 0.25], 200, 1.0)
        # shelf with pans over the range
        self.box('range shelf', [0.24, 0.035, 1.3], [2.28, 1.62, rz], 'beam', bevel=0.006, uv=1.0)
        A('brass pot shelf', 'brass_pot_02', [2.27, 1.64, rz - 0.35], 30, 0.8)
        A('metal jug', 'metal_jug', [2.28, 1.64, rz + 0.1], 0, 0.8)
        A('enamel pot shelf', 'pot_enamel_01', [2.27, 1.64, rz + 0.45], 10, 0.9)
        A('clock', 'wall_clock', [2.39, 2.05, rz + 1.2], -90, 1.0)
        # south wall: dresser, crate, boots
        A('dresser', 'vintage_cabinet_01', [1.0, 0, R['z1'] - 0.40], 180, 1.0)
        A('crate', 'wooden_crate_01', [2.0, 0, 2.2], 80, 0.9)
        A('basket', 'wicker_basket_01', [2.0, 0.31, 2.2], 80, 1.0)
        # west wall: tall cupboard, shelves, door, boots, broom
        A('cupboard', 'painted_wooden_cabinet_02', [R['x0'] + 0.36, 0, -0.75], 90, [1.0, 0.88, 1.0])
        A('wall shelves', 'painted_wooden_shelves', [R['x0'] + 0.0, 1.05, 0.55], 90, 1.0)
        A('boots', 'rubber_boots', [R['x0'] + 0.35, 0, 1.3], 80, 1.0,
          nodes={'rubber_boots_l': {'visible': False}, 'rubber_boots_r': {'visible': False}})
        A('broom', 'wooden_broom', [R['x0'] + 0.16, 0.12, 2.75], 0, 1.0)
        self.nodes[-1]['rotation'] = qmul(qaxis([0, 1, 0], radians(70)), qaxis([1, 0, 0], radians(-9)))
        # the table: second chair, breakfast things at the far end, off the trough's line
        FD = m.FD
        s_t, L, W = m.table
        A('chair a', 'painted_wooden_chair_01', FD.p(s_t + 0.95, -0.62, 0), -math.degrees(FD.phi) + 180, 1.0)
        A('chair b', 'painted_wooden_chair_01', FD.p(s_t + 1.30, 0.86, 0), -math.degrees(FD.phi) + 35, 1.0)
        A('teapot set', 'tea_set_01', FD.p(s_t + 1.08, 0.05, TABLE), -math.degrees(FD.phi) + 100, 1.0,
          nodes={'tea_set_01_plate_large_square_01': {'visible': False}})
        A('croissant', 'croissant', FD.p(s_t + 0.86, 0.22, TABLE + 0.012), 30, 1.0)
        A('plate', 'carved_wooden_plate', FD.p(s_t + 0.86, 0.22, TABLE), 0, 0.8)
        A('spoon', 'wooden_spoon', FD.p(s_t + 0.58, -0.30, TABLE + 0.015), -math.degrees(FD.phi) + 80, 1.0)
        A('lemon t', 'lemon', FD.p(s_t + 1.22, -0.28, TABLE + 0.04), 0, 1.0)
        # napkin under the bowl
        b = m.bowl
        self.box('napkin', [0.30, 0.004, 0.30], m.TF.p(b['s'] + 0.02, 0.0, TABLE + 0.002), 'linen_red',
                 qmul(FD.q(), qaxis([0, 1, 0], 0.2)), 0.0015)
        # pendant over the table (unlit by day) and one over the room
        A('pendant', 'hanging_industrial_lamp', [0.2, R['h'] - 0.01, 0.3], 0, [0.6, 0.5, 0.6])

    def range_cooker(self, x, z):
        B = self.box
        w, d, h = 1.0, 0.62, 0.90
        B('range body', [d, h - 0.1, w], [x + 0.02, 0.1 + (h - 0.1) / 2, z], 'blue_enamel', bevel=0.012)
        B('range plinth', [d - 0.06, 0.1, w - 0.04], [x + 0.03, 0.05, z], 'dark', bevel=0)
        B('range top', [d + 0.02, 0.03, w + 0.02], [x + 0.02, h + 0.005, z], 'black_enamel', bevel=0.008)
        B('range back', [0.03, 0.35, w], [x + 0.31, h + 0.18, z], 'blue_enamel', bevel=0.008)
        for i, dz in enumerate((-0.25, 0.25)):
            B(f'range door {i}', [0.025, 0.52, 0.44], [x - 0.295, 0.42, z + dz], 'blue_enamel', bevel=0.012)
            self.std(f'range rail {i}', {'std': 'cylinder', 'radius': 0.011, 'height': 0.36, 'segments': 20}, 'steel',
                     [x - 0.335, 0.62, z + dz], qaxis([1, 0, 0], pi / 2))
            self.std(f'range lid {i}', {'std': 'revolve', 'profile': [[0, 0.055], [0.10, 0.045], [0.16, 0.012], [0.165, 0], [0, 0]], 'segments': 48},
                     'steel', [x + 0.03, h + 0.02, z + dz * 1.05])
        self.std('range towel rail', {'std': 'cylinder', 'radius': 0.012, 'height': w - 0.08, 'segments': 20}, 'steel',
                 [x - 0.345, 0.80, z], qaxis([1, 0, 0], pi / 2))
        B('towel', [0.012, 0.34, 0.26], [x - 0.352, 0.64, z + 0.2], 'linen', bevel=0.005)

    # ---------------- light ----------------
    def lights(self, sun_energy=22.0, env_energy=2.2):
        self.images['environment_image'] = {'color_space': 'Linear Rec.709', 'file': link('polyhaven/meadow_2/meadow_2_4k.hdr'),
                                            'wrap_t': 'clamp_to_edge'}
        self.images['environment_lighting_weight'] = {'color_space': 'Non-Color', 'file': 'env/meadow.exr', 'wrap_t': 'clamp_to_edge'}
        self.materials['environment_radiance'] = {'program': 'std/environment_image', 'inputs': {
            'image': {'image': 'environment_image'}, 'lighting_weight': {'image': 'environment_lighting_weight'}}}
        self.nodes.append(dict(type='light', name='environment', shape='environment', material='environment_radiance',
                               energy=env_energy))
        # low morning sun through the east window, raking down the machine's diagonal
        d = np.array([-0.683, -0.27, 0.683]); d /= np.linalg.norm(d)
        tgt = np.array([0.0, 0.8, 1.2])
        self.nodes.append(dict(type='light', name='sun', shape='sun', angle=0.0142, color=[1.0, 0.86, 0.70],
                               energy=sun_energy, translation=(tgt - d * 12).tolist(), target=tgt.tolist()))
