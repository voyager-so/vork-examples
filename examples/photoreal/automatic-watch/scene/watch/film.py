"""Shot builder: turns a shot description into a vork scene that reuses the packed geometry."""
import json
import pathlib

import numpy as np

from . import design as D, materials, materials_auto, auto
from .anim import Cycle, Winding, ease
from .camera import to_world, look_quaternion, catmull, MM
from .scenegen import MOVEMENT_TO_WORLD, write_json

TAU = 2 * np.pi
FPS = 24


def rdp(t, v, tol):
    """Indices of a polyline (t, v) simplified to within tol (Ramer-Douglas-Peucker, iterative)."""
    n = len(t)
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        seg_t = t[a + 1:b]
        lin = v[a] + (v[b] - v[a]) * (seg_t - t[a]) / (t[b] - t[a])
        err = np.abs(v[a + 1:b] - lin)
        i = int(np.argmax(err))
        if err[i] > tol:
            k = a + 1 + i
            keep[k] = True
            stack += [(a, k), (k, b)]
    return np.where(keep)[0]


def quat_rotate(q, v):
    """Rotate vectors v (n, 3) by quaternions q (n, 4) given as x, y, z, w."""
    q = np.asarray(q, float)
    v = np.asarray(v, float)
    u, w = q[..., :3], q[..., 3:4]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def quat_mul(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


FORMATS = {'h': (1920, 1080), 'v': (1080, 1920)}


class Film:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.dir = self.root / 'generated' / 'film'
        self.meta = json.load(open(self.dir / 'parts.json'))
        self.cycle = Cycle(self.root / 'generated' / 'sim' / 'cycle.npz')
        c = self.meta['click']
        self.winding = Winding(np.array(c['phases']), np.array(c['lift']), c['tail_radius'])
        r = D.train_ratios()
        self.barrel_ratio = D.SENSE['barrel'] / D.SENSE['escape'] * r['barrel'] / r['escape']
        self.lever = auto.Lever(self.root)
        self.chain = auto.winding_chain()

    # ------------------------------------------------------------ time
    def physical_time(self, shot, t):
        """Physical seconds at film time t: integral of the shot's rate (seconds per second)."""
        if 'tau_keys' in shot:
            # explicit (film time, physical time) waypoints, joined by a monotone spline
            from scipy.interpolate import PchipInterpolator
            kt = np.array([k[0] for k in shot['tau_keys']], float)
            kv = np.array([k[1] for k in shot['tau_keys']], float)
            f = PchipInterpolator(kt, kv, extrapolate=True)
            out = f(np.clip(t, kt[0], None))
            # past the last key continue at the final rate
            end_rate = (kv[-1] - kv[-2]) / (kt[-1] - kt[-2])
            return np.where(t > kt[-1], kv[-1] + (t - kt[-1]) * end_rate, out)
        rate = shot.get('rate', [(0.0, 1.0)])
        rt = np.array([r[0] for r in rate], float)
        rv = np.array([r[1] for r in rate], float)
        fine = np.linspace(0, max(t[-1], rt[-1]) + 1e-9, 20001)
        # interpolate the rate in log space so ramps between very different speeds are smooth
        lr = np.interp(fine, rt, np.log(rv))
        integral = np.concatenate([[0], np.cumsum((np.exp(lr[1:]) + np.exp(lr[:-1])) / 2 * np.diff(fine))])
        return shot.get('tau0', 0.0) + np.interp(t, fine, integral)

    # ------------------------------------------------------------ channels
    def watch_pose(self, shot, s):
        """Position (mm) and orientation (x, y, z, w) of the watch on the stage.

        s is the shot's physical time (seconds since its start), which runs slower or faster
        than film time in slow motion and time-lapse.
        """
        fn = shot.get('watch')
        if fn is None:
            return np.zeros((len(s), 3)), np.tile([0.0, 0.0, 0.0, 1.0], (len(s), 1))
        pos, quat = fn(s)
        return np.asarray(pos, float), np.asarray(quat, float)

    def channels(self, shot, t):
        """Every moving part's angle at film times t, from the rotor through the real geometry."""
        tau = self.physical_time(shot, t)
        ch = self.cycle.channels(tau)
        barrel = self.barrel_ratio * ch['train']
        if 'barrel_at' in shot:
            # turn the barrel by whole teeth so that it stands near a wanted angle at a given film time
            when, deg = shot['barrel_at']
            tooth_b = TAU / D.TRAIN['barrel']['teeth']
            now = np.interp(when, t, barrel)
            want = np.radians(deg)
            barrel = barrel + np.round((((want - now + np.pi) % TAU) - np.pi) / tooth_b) * tooth_b
        w = self.winding
        # rotor (watch frame): given by the shot; everything in the winding train follows
        rotor_fn = shot.get('rotor')
        origin = float(self.physical_time(shot, np.array([0.0, 1e-9]))[0])        # physical time at the shot's first frame
        phys = tau - origin
        rotor = np.full_like(t, shot.get('rotor0', -np.pi / 2)) if rotor_fn is None else np.asarray(rotor_fn(phys), float)
        a = D.AUTO
        tooth = TAU / a['eccentric_wheel']
        phi0 = np.round(shot.get('phi0', 0.0) / tooth) * tooth          # keeps the 1:1 pair in mesh
        phi = phi0 - rotor * a['rotor_gear'] / a['eccentric_wheel']
        if rotor_fn is not None and np.max(np.diff(phys)) > 1 / 400.0:
            # time-lapse: the film's samples are too far apart in physical time to follow the
            # rotor, so the lever is solved on a fine grid and read off at the film's samples
            fine = np.arange(phys[0], phys[-1] + 1 / 480.0, 1 / 480.0)
            rf = np.asarray(rotor_fn(fine), float)
            lf = self.lever.run(phi0 - rf * a['rotor_gear'] / a['eccentric_wheel'])
            lev = {k: np.interp(phys, fine, lf[k]) for k in ('pawl', 'advance', 'body', 'bend')}
            lev['bearing'] = lf['bearing'][np.clip(np.searchsorted(fine, phys), 0, len(fine) - 1)]
        else:
            lev = self.lever.run(phi)
        pawl = lev['pawl']
        g = self.lever.g
        # mainspring: wound state at the start of the shot
        a0 = shot.get('wound', 0.55) * w.table_a[-1]
        total_max = w.table_total[-1]
        total0 = w.total_angle(a0)
        arbor0 = np.round((barrel[0] - total0) / w.pitch) * w.pitch
        arbor = arbor0 + self.chain['ratchet'] * pawl                  # ratchet tooth 0 stays in mesh with the pinion
        if 'slip_at' in shot:
            # full wind is reached at this film time: start a few ratchet teeth short of it. The
            # arbor can only be set by whole teeth, so the threshold moves by under half a tooth.
            want = np.interp(shot['slip_at'], t, barrel - self.chain['ratchet'] * pawl) - total_max
            arbor0 = np.round(want / w.pitch) * w.pitch
            arbor = arbor0 + self.chain['ratchet'] * pawl
            total_max = float(np.interp(shot['slip_at'], t, barrel - arbor))
        # slipping bridle: past full wind the outer end jumps on by one notch and the spring lets go a little
        notch = TAU / D.MAINSPRING['notches']
        excess = (barrel - arbor) - total_max
        jumps = np.maximum.accumulate(np.maximum(np.ceil(excess / notch), 0.0))
        slip_time = shot.get('slip_seconds', 0.030)                    # physical duration of one slip
        slip = np.zeros_like(t)
        for k in range(1, int(jumps.max()) + 1):
            i = int(np.argmax(jumps >= k))
            slip += ease((tau - tau[i]) / slip_time)
        slip_angle = -slip * notch
        frac = slip - np.floor(slip)
        nub = ease(np.minimum(frac, 1 - frac) / 0.08)                    # sprung in while sliding, out in a notch
        outer = barrel + slip_angle
        total = np.clip(outer - arbor, None, total_max)
        lift, deflection = w.click(arbor)
        gear = D.WINDING
        ch.update(phys=phys, rotor=rotor, ecc=phi, pawl=pawl, lever_rel=g['base'] + lev['body'] - phi, lever_bend=lev['bend'],
                  bearing=lev['bearing'], advance=lev['advance'],
                  wind=arbor, click=lift, click_deflection=deflection, stem=np.zeros_like(t),
                  winding_pinion=-(arbor - arbor0) * gear['ratchet'] / gear['winding_pinion'],
                  barrel=barrel, nub=nub, spring_outer=outer, slip=slip, wound=w.wound_length(total), total_turns=total / TAU, tau=tau)
        return ch

    def lever_points(self, ch):
        """Movement-frame positions of the lever's pin and its two claw corners (push, pull)."""
        g = self.lever.g
        e = D.AUTO['eccentricity']
        P = D.ECCENTRIC + e * np.stack([np.cos(ch['ecc']), np.sin(ch['ecc'])], -1)
        z = np.full(len(P), np.mean(D.Z['auto_lever']))
        out = {'pin': np.column_stack([P, z])}
        nominal = (g['base'] + g['half_angle'], g['base'] - g['half_angle'])
        body = ch['lever_rel'] + ch['ecc'] - g['base']
        for role, c in g['roles'].items():
            th = nominal[c] + body + (ch['lever_bend'] if c == 0 else -ch['lever_bend'])
            K = P + g['length'] * np.stack([np.cos(th), np.sin(th)], -1)
            out[role] = np.column_stack([K, z])
        return out

    # ------------------------------------------------------------ camera
    def camera_track(self, shot, fmt='h'):
        """Sampled camera path: times (two per frame), eye, target, up and focus point, stage mm."""
        frames = shot['frames']
        cam = shot['cameras'][fmt] if 'cameras' in shot else shot['camera']
        tc = np.arange(0, (frames + 2) * 2 + 1) / (FPS * 2)
        if 'fn' in cam:
            eye, target, up, focus = cam['fn'](tc)
            return tc, np.asarray(eye, float), np.asarray(target, float), np.asarray(up, float), np.asarray(focus, float)
        ckeys = cam['keys']
        kt = np.array([k[0] for k in ckeys], float)
        if len(ckeys) > 1:
            if cam.get('ease', True):
                x = ease((tc - kt[0]) / (kt[-1] - kt[0]))
                u = np.interp(kt[0] + x * (kt[-1] - kt[0]), kt, np.arange(len(kt)))
            else:
                u = np.interp(tc, kt, np.arange(len(kt)))
        else:
            u = np.zeros_like(tc)
        eye = catmull([k[1] for k in ckeys], u)
        target = catmull([k[2] for k in ckeys], u)
        up = catmull([k[3] if len(k) > 3 else (0, 0, 1) for k in ckeys], u)
        fkeys = cam.get('focus')
        if fkeys:
            fu = np.interp(tc, [k[0] for k in fkeys], np.arange(len(fkeys)))
            if len(fkeys) == 2:
                fu = ease(fu)
            focus = catmull([k[1] for k in fkeys], fu)
        else:
            focus = target
        return tc, eye, target, up, focus

    # ------------------------------------------------------------ scene
    def scene(self, shot, fmt='h', shader_dir='shaders', samples_per_frame=None):
        frames = shot['frames']
        n_sub = samples_per_frame or shot.get('substeps', 24)
        t = np.arange(0, (frames + 2) * n_sub + 1) / (FPS * n_sub)
        ch = self.channels(shot, t)
        hidden = set(shot.get('hide', ()))
        tracks = []
        mats = materials.table()
        mats.update(materials_auto.table())
        mats.update(json.loads(json.dumps(self.meta['spring_materials'])))
        cs = self.meta['part_materials']['click_spring']
        tol_scale = shot.get('track_tolerance', 1.0)

        def add_track(path, values, tol, wrap=None):
            v = np.asarray(values, float)
            if np.ptp(v) < tol * 0.5:
                return float(v[0]), False
            idx = rdp(t, v, tol * tol_scale)
            keys = [[round(float(t[i]), 6), wrap(float(v[i])) if wrap else float(v[i])] for i in idx]
            tracks.append({'path': path, 'keys': keys})
            return float(v[0]), True

        nodes, by_name = [], {}
        for p in self.meta['parts']:
            if p['name'] in hidden or p['group'] in hidden:
                continue
            node = {'type': 'mesh', 'name': p['name'], 'geometry': p['name'], 'translation': p['pivot'],
                    'materials': list(p['finishes'])}
            if p['name'] == 'click_spring':
                node['materials'] = ['click_spring:' + f for f in p['finishes']]
                for f in p['finishes']:
                    mats['click_spring:' + f] = json.loads(json.dumps(cs))
            if p['name'] == 'pawl_lever':
                # same finishes, through the program that also bends the arms
                node['materials'] = ['lever:' + f for f in p['finishes']]
                for f in p['finishes']:
                    m = json.loads(json.dumps(mats[f]))
                    m['program'] = 'finish_bend'
                    m['inputs'].update(bend=0.0, bend_data={'attribute': '_BEND'})
                    mats['lever:' + f] = m
            if p['drive']:
                channel, ratio, offset = p['drive']
                angle = offset + ratio * ch[channel]
                if p['axis'] == 'x':
                    wrap = lambda a: {'euler': [a, 0.0, 0.0]}
                else:
                    wrap = lambda a: {'euler': [0.0, 0.0, a]}
                first, animated = add_track(['nodes', p['name'], 'rotation'], angle, 2e-4, wrap)
                node['rotation'] = wrap(first)
            if p.get('slide'):
                channel, vec = p['slide']
                val = np.asarray(ch[channel], float)
                if np.ptp(val) > 1e-6:
                    idx = rdp(t, val, 2e-3)
                    tracks.append({'path': ['nodes', p['name'], 'translation'],
                                   'keys': [[round(float(t[i]), 6), [float(p['pivot'][k] + vec[k] * val[i]) for k in range(3)]] for i in idx]})
                node['translation'] = [float(p['pivot'][k] + vec[k] * val[0]) for k in range(3)]
            by_name[p['name']] = node
            parent = p.get('parent')
            if parent and parent in by_name:
                by_name[parent].setdefault('children', []).append(node)
            else:
                nodes.append(node)
        # deforming materials
        for name in ('blued_spring', 'blued_spring_edge'):
            first, _ = add_track(['materials', name, 'inputs', 'theta'], ch['balance'], 2e-4)
            mats[name]['inputs']['theta'] = first
        for name in ('mainspring', 'mainspring_edge'):
            first, _ = add_track(['materials', name, 'inputs', 'wound'], ch['wound'], 2e-3)
            mats[name]['inputs']['wound'] = first
        for name in [k for k in mats if k.startswith('click_spring:')]:
            first, _ = add_track(['materials', name, 'inputs', 'deflection'], ch['click_deflection'], 2e-4)
            mats[name]['inputs']['deflection'] = first
        for name in [k for k in mats if k.startswith('lever:')]:
            first, _ = add_track(['materials', name, 'inputs', 'bend'], ch['lever_bend'], 1e-4)
            mats[name]['inputs']['bend'] = first

        # the watch on the stage
        phys = ch['phys']
        wpos, wquat = self.watch_pose(shot, phys)
        watch = {'type': 'node', 'name': 'watch', 'translation': [float(v) for v in wpos[0]],
                 'rotation': [float(v) for v in wquat[0]], 'children': nodes}
        if np.ptp(wpos, axis=0).max() > 1e-6 or np.ptp(wquat, axis=0).max() > 1e-7:
            step = max(1, n_sub // shot.get('pose_keys_per_frame', 4))
            sel = np.arange(0, len(t), step)
            q = wquat[sel].copy()
            for i in range(1, len(q)):
                if np.dot(q[i], q[i - 1]) < 0:
                    q[i] = -q[i]
            tracks.append({'path': ['nodes', 'watch', 'translation'],
                           'keys': [[round(float(t[i]), 6), [float(x) for x in wpos[i]]] for i in sel]})
            tracks.append({'path': ['nodes', 'watch', 'rotation'],
                           'keys': [[round(float(t[i]), 6), [float(x) for x in qq]] for i, qq in zip(sel, q)]})
        root = {'type': 'node', 'name': 'stage', 'rotation': MOVEMENT_TO_WORLD, 'scale': [MM, MM, MM], 'children': [watch]}
        scene_nodes = [root]

        # ---- camera
        cam = shot['cameras'][fmt] if 'cameras' in shot else shot['camera']
        tc, eye, target, up, focus = self.camera_track(shot, fmt)
        quats = []
        for e, tg, upv in zip(eye, target, up):
            q = look_quaternion(e, tg, upv)
            if quats and np.dot(q, quats[-1]) < 0:
                q = [-x for x in q]
            quats.append(q)
        ew = to_world(eye)
        fw = to_world(focus)
        res = FORMATS[fmt]
        optics = {'lens': cam.get('lens', 105), 'sensor_width': 36, 'fit': 'horizontal', 'clip_start': 0.002, 'clip_end': 20,
                  'use_dof': True, 'aperture_fstop': cam.get('fstop', 16), 'aperture_blades': cam.get('blades', 9)}
        mats['camera_optics'] = {'program': 'std/camera', 'inputs': optics}
        scene_nodes.append({'type': 'node', 'name': 'focus', 'translation': fw[0].tolist()})
        scene_nodes.append({'type': 'camera', 'name': 'camera', 'translation': ew[0].tolist(), 'rotation': quats[0],
                            'focus_object': 'focus', 'material': 'camera_optics'})
        if np.ptp(ew, axis=0).max() > 1e-7 or np.ptp(np.array(quats), axis=0).max() > 1e-7:
            tracks.append({'path': ['nodes', 'camera', 'translation'],
                           'keys': [[round(float(a), 6), [float(x) for x in b]] for a, b in zip(tc, ew)]})
            tracks.append({'path': ['nodes', 'camera', 'rotation'],
                           'keys': [[round(float(a), 6), q] for a, q in zip(tc, quats)]})
        if np.ptp(fw, axis=0).max() > 1e-7:
            tracks.append({'path': ['nodes', 'focus', 'translation'],
                           'keys': [[round(float(a), 6), [float(x) for x in b]] for a, b in zip(tc, fw)]})
        for key in ('lens', 'fstop'):
            fn = cam.get(key + '_fn')
            if fn is not None:
                name = 'lens' if key == 'lens' else 'aperture_fstop'
                tracks.append({'path': ['materials', 'camera_optics', 'inputs', name],
                               'keys': [[round(float(a), 6), float(v)] for a, v in zip(tc, fn(tc))]})

        # ---- lights and set. The rig can turn about the watch's axis: that is the watch (and
        # the camera fixed to it) turning in a room that stays still.
        rig = shot['rigs'][fmt] if 'rigs' in shot else (shot['lights'], shot.get('set', []))
        rig_fn = shot.get('rig_angle')
        ra = np.zeros_like(tc) if rig_fn is None else np.asarray(rig_fn(np.interp(tc, t, phys)), float)
        turning = np.ptp(ra) > 1e-6
        images = {}

        def turned(v, k):
            c, s_ = np.cos(ra[k]), np.sin(ra[k])
            v = np.asarray(v, float)
            return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1], v[2]])

        key_idx = range(len(tc)) if turning else [0]
        for i, lt in enumerate(rig[0]):
            node = {'type': 'light', 'name': lt.get('name', f'light{i}'), 'shape': lt.get('shape', 'rectangle'), 'energy': lt['energy']}
            for key in ('temperature', 'color', 'spread', 'visible_camera', 'visible_glossy', 'visible_diffuse'):
                if key in lt:
                    node[key] = lt[key]
            if node['shape'] == 'environment':
                node['color'] = lt.get('color', [1, 1, 1])
                if 'image' in lt:
                    images['surround'] = {'file': lt['image']}
                    node['material'] = {'program': 'std/environment_image', 'inputs': {'image': {'image': 'surround'}}}
                    # the image's zenith along `zenith` (stage frame), then turned about it
                    zen = np.asarray(lt.get('zenith', (0, 0, 1)), float)
                    base = _env_quat(zen, lt.get('turn', 0.0))
                    node['rotation'] = [float(x) for x in base]
                    if turning:
                        # the stage's z axis is the world's y
                        qs = [quat_mul(np.array([0.0, np.sin(a / 2), 0.0, np.cos(a / 2)]), base) for a in ra]
                        tracks.append({'path': ['nodes', node['name'], 'rotation'],
                                       'keys': [[round(float(a), 6), [float(x) for x in q]] for a, q in zip(tc, qs)]})
                scene_nodes.append(node)
                continue
            if node['shape'] == 'sun':
                node['angle'] = lt.get('angle', 0.01)
            if node['shape'] in ('rectangle', 'ellipse'):
                w_, h_ = lt['size']
                node['size'], node['size_y'] = w_ * MM, h_ * MM
            elif 'radius' in lt:
                node['radius'] = lt['radius'] * MM
            pos = [turned(lt['pos'], k) for k in key_idx]
            tgt = [turned(lt.get('target', (0, 0, 0)), k) for k in key_idx]
            quat = [look_quaternion(p_, g_) for p_, g_ in zip(pos, tgt)]
            node['translation'] = to_world(pos[0]).tolist()
            node['rotation'] = quat[0]
            if turning:
                tracks.append({'path': ['nodes', node['name'], 'translation'],
                               'keys': [[round(float(a), 6), to_world(p_).tolist()] for a, p_ in zip(tc, pos)]})
                tracks.append({'path': ['nodes', node['name'], 'rotation'], 'keys': _quat_keys(tc, quat)})
            scene_nodes.append(node)
        for extra in rig[1]:
            node, mat = set_piece(extra)
            scene_nodes.append(node)
            mats.update(mat)
            if turning and extra['name'] != 'table':
                pos = [turned(extra['pos'], k) for k in key_idx]
                quat = [set_piece(dict(extra, pos=tuple(p_), normal=tuple(turned(extra.get('normal', (0, 0, 1)), k))))[0]['rotation']
                        for k, p_ in zip(key_idx, pos)]
                tracks.append({'path': ['nodes', extra['name'], 'translation'],
                               'keys': [[round(float(a), 6), to_world(p_).tolist()] for a, p_ in zip(tc, pos)]})
                tracks.append({'path': ['nodes', extra['name'], 'rotation'], 'keys': _quat_keys(tc, quat)})
                inp = mat[extra['name'] + '_mat'].get('inputs', {})
                if 'ramp_axis' in inp:
                    # the ramp is laid out in world space, so it has to turn with its card
                    ax = np.array(inp['ramp_axis'])
                    org = np.array(inp['ramp_origin'])
                    c, s_ = np.cos(ra), np.sin(ra)
                    # world y is the stage's z: a turn by `a` about it takes (x, z) to (x c + z s, -x s + z c)
                    rot = lambda v: np.stack([c * v[0] - s_ * (-v[2]), np.full_like(c, v[1]), -(s_ * v[0] + c * (-v[2]))], -1)
                    tracks.append({'path': ['materials', extra['name'] + '_mat', 'inputs', 'ramp_axis'],
                                   'keys': [[round(float(a), 6), [float(x) for x in v]] for a, v in zip(tc, rot(ax))]})
                    tracks.append({'path': ['materials', extra['name'] + '_mat', 'inputs', 'ramp_origin'],
                                   'keys': [[round(float(a), 6), [float(x) for x in v]] for a, v in zip(tc, rot(org))]})
        programs = {name: {'file': f'{shader_dir}/{name}.slang'}
                    for name in ('finish', 'finish_bend', 'hairspring', 'mainspring', 'bend', 'softcard', 'rubber')}
        for name in shot.get('programs', ()):
            programs[name] = {'file': f'{shader_dir}/{name}.slang'}
        view = {'program': 'std/agx', 'inputs': {'exposure': shot.get('exposure', 0.0)}}
        scene = {
            'version': 2,
            'render': {'resolution': list(res), 'fps': FPS, 'duration': (frames + 2) / FPS, 'camera': 'camera',
                       'motion_blur': {'shutter': shot.get('shutter', 0.5)}},
            'composition': {'view': view},
            'programs': programs, 'materials': mats,
            'buffers': self.meta['buffers'], 'geometry': self.meta['geometry'],
            'nodes': scene_nodes, 'animation': [{'tracks': tracks}],
        }
        if images:
            scene['images'] = images
        if not shot.get('show_surround'):
            scene['render']['background'] = shot.get('background', [0.0, 0.0, 0.0])      # the camera sees black, not the surround
        for name, inputs in shot.get('material_overrides', {}).items():
            scene['materials'][name]['inputs'].update(inputs)

        # ---- what the edit needs to attach labels: camera and tracked points at each frame
        tf = np.arange(0, frames + 2) / FPS
        pick = lambda arr, tt=t: np.stack([np.interp(tf, tt, arr[:, k]) for k in range(arr.shape[1])], -1)
        side = dict(t=tf, eye=pick(eye, tc), target=pick(target, tc), up=pick(up, tc), lens=np.full(len(tf), cam.get('lens', 105.0)),
                    aspect=res[0] / res[1], tau=np.interp(tf, t, ch['tau']), total_max=self.winding.table_total[-1] / TAU,
                    total_min=self.winding.table_total[0] / TAU, hours_per_turn=D.mainspring_design()['hours_per_barrel_turn'],
                    reserve_h=(self.winding.table_total[-1] - self.winding.table_total[0]) / TAU * D.mainspring_design()['hours_per_barrel_turn'])
        if cam.get('lens_fn') is not None:
            side['lens'] = np.asarray(cam['lens_fn'](tf), float)
        pts = self.lever_points(ch)
        pts['pawl_centre'] = np.tile([*D.PAWL, D.Z['auto_lever'][1]], (len(t), 1))
        pts['barrel'] = np.tile([*D.BARREL, 2.6], (len(t), 1))
        pts['rotor_com'] = np.column_stack([9.5 * np.cos(ch['rotor']), 9.5 * np.sin(ch['rotor']), np.full(len(t), 4.0)])
        pts['centre'] = np.tile([0.0, 0.0, 4.0], (len(t), 1))
        end = ch['spring_outer'] - D.MAINSPRING['bridle_turn'] * TAU
        rw = D.MAINSPRING['barrel_inner_radius']
        pts['bridle_end'] = np.column_stack([D.BARREL[0] + rw * np.cos(end), D.BARREL[1] + rw * np.sin(end), np.full(len(t), 1.0)])
        for name, fn in shot.get('points', {}).items():
            pts[name] = np.asarray(fn(ch, t), float)
        for name, pm in pts.items():
            side['pt_' + name] = pick(wpos + quat_rotate(wquat, pm))
        for name in ('rotor', 'pawl', 'advance', 'bearing', 'wound', 'slip', 'total_turns', 'wind', 'ecc'):
            side['ch_' + name] = np.interp(tf, t, np.asarray(ch[name], float))
        return scene, ch, t, side


def _quat_keys(tc, quats):
    out, prev = [], None
    for a, q in zip(tc, quats):
        q = [float(x) for x in q]
        if prev is not None and sum(x * y for x, y in zip(q, prev)) < 0:
            q = [-x for x in q]
        out.append([round(float(a), 6), q])
        prev = q
    return out


def _env_quat(zenith, turn):
    """World rotation of an environment image whose up axis should lie along `zenith` (stage)."""
    from .camera import dir_to_world
    z = dir_to_world(np.asarray(zenith, float) / np.linalg.norm(zenith))
    y = np.array([0.0, 1.0, 0.0])
    axis = np.cross(y, z)
    s_ = np.linalg.norm(axis)
    c = float(np.dot(y, z))
    if s_ < 1e-9:
        tilt = np.array([0.0, 0.0, 0.0, 1.0]) if c > 0 else np.array([1.0, 0.0, 0.0, 0.0])
    else:
        half = np.arctan2(s_, c) / 2
        tilt = np.array([*(axis / s_ * np.sin(half)), np.cos(half)])
    spin = np.array([0.0, np.sin(turn / 2), 0.0, np.cos(turn / 2)])
    return quat_mul(tilt, spin)


def light_node(lt, index):
    node = {'type': 'light', 'name': lt.get('name', f'light{index}'), 'shape': lt.get('shape', 'rectangle')}
    if node['shape'] == 'environment':
        node.update(energy=lt['energy'], color=lt.get('color', [1, 1, 1]))
        if 'image' in lt:
            node['material'] = {'program': 'std/environment_image', 'inputs': {'image': {'image': lt['image']}}}
        if 'rotation' in lt:
            node['rotation'] = lt['rotation']
        return node
    node['translation'] = to_world(lt['pos']).tolist()
    node['energy'] = lt['energy']
    if 'target' in lt:
        node['target'] = to_world(lt['target']).tolist()
    if node['shape'] in ('rectangle', 'ellipse'):
        w, h = lt['size']
        node['size'], node['size_y'] = w * MM, h * MM
        if 'spread' in lt:
            node['spread'] = lt['spread']
    elif 'radius' in lt:
        node['radius'] = lt['radius'] * MM
    if 'temperature' in lt:
        node['temperature'] = lt['temperature']
    if 'color' in lt:
        node['color'] = lt['color']
    for key in ('visible_camera', 'visible_glossy', 'visible_diffuse'):
        if key in lt:
            node[key] = lt[key]
    return node


def set_piece(spec):
    """Flat cards and the table: {'name', 'size': (w, h) mm, 'pos', 'normal', 'material': {...}}."""
    name = spec['name']
    n = np.asarray(spec.get('normal', (0, 0, 1)), float)
    n /= np.linalg.norm(n)
    # grid lies in XZ facing +Y (world); rotate world +Y to the wanted normal
    from .camera import dir_to_world
    nw = dir_to_world(n)
    y = np.array([0.0, 1.0, 0.0])
    axis = np.cross(y, nw)
    s = np.linalg.norm(axis)
    c = float(np.dot(y, nw))
    if s < 1e-9:
        quat = [0.0, 0.0, 0.0, 1.0] if c > 0 else [1.0, 0.0, 0.0, 0.0]
    else:
        axis /= s
        half = np.arctan2(s, c) / 2
        quat = [float(axis[0] * np.sin(half)), float(axis[1] * np.sin(half)), float(axis[2] * np.sin(half)), float(np.cos(half))]
    w, h = spec['size']
    node = {'type': 'mesh', 'name': name, 'geometry': {'std': 'grid', 'size': [w * MM, h * MM]},
            'translation': to_world(spec['pos']).tolist(), 'rotation': quat, 'materials': [name + '_mat']}
    for key in ('visible_camera', 'visible_shadow', 'visible_diffuse', 'visible_glossy'):
        if key in spec:
            node[key] = spec[key]
    return node, {name + '_mat': spec['material']}
