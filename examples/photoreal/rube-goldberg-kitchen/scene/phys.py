"""The machine: every active body and every collider, in room coordinates.
x east, z south, y up. Counter tops at 0.90, table top at 0.76, floor at 0.
The chain: tin rolls down a board -> 14 cookbooks -> oranges on a plank -> baking sheet turns
the corner -> six growing kitchen things curve off the east counter -> melon drops to a chair,
then the floor -> four growing boxes -> boards climb a step stool -> last board squeezes the
rolling pin, which sweeps the cereal over the end of its trough into the bowl."""
import math, random
from math import sin, cos, pi, radians
from kit import Frame, slab, qaxis, qmul, qrot, yaw

COUNTER = 0.90
TURN = 45.0
CX_FRONT = 1.70
ROOM = dict(x0=-2.4, x1=2.4, z0=-2.3, z1=3.2, h=2.6)
TABLE = 0.76
EPS = 0.0003


class Machine:
    def __init__(self, tests=()):
        self.tests = set(tests)
        self.bodies = []      # dicts: label, kind, size/shape info, translation, rotation, mass...
        self.fixed = []       # dicts: name, kind, size, translation, rotation, friction, look
        self.marks = {}       # named points for camera and dressing
        self.build()

    # ---- helpers -------------------------------------------------------
    def fix(self, name, size, c, q=None, friction=0.5, look='wood', bounce=0.0):
        self.fixed.append(dict(name=name, size=[round(v, 5) for v in size], translation=list(c),
                               rotation=q or [0, 0, 0, 1], friction=friction, look=look, bounce=bounce))

    def fix_slab(self, name, frame, s0, y0, s1, y1, w0, w1, thick=0.03, **kw):
        size, c, q = slab(frame, s0, y0, s1, y1, w0, w1, thick)
        self.fix(name, size, c, q, **kw)

    def fix_span(self, name, frame, s0, s1, w0, w1, y0, y1, **kw):
        """Axis-aligned-in-frame box from floor height y0 to y1."""
        c = frame.p((s0 + s1) / 2, (w0 + w1) / 2, (y0 + y1) / 2)
        self.fix(name, [abs(s1 - s0), y1 - y0, abs(w1 - w0)], c, frame.q(), **kw)

    def body(self, label, kind, c, q=None, mass=1.0, friction=0.5, bounce=0.0, velocity=None,
             spin=None, **shape):
        b = dict(label=label, kind=kind, translation=list(c), rotation=q or [0, 0, 0, 1], mass=mass,
                 friction=friction, bounce=bounce, **shape)
        if velocity:
            b['velocity'] = list(velocity)
        if spin:
            b['spin'] = list(spin)
        self.bodies.append(b)
        return b

    def domino(self, label, frame, s_face, base_y, h, t, w, mass, look, wofs=0.0, **kw):
        """Standing slab: thickness t along the heading, near face at s_face."""
        c = frame.p(s_face + t / 2, wofs, base_y + h / 2 + EPS)
        return self.body(label, 'box', c, frame.q(), mass, size=[t, h, w], look=look, **kw)

    # ---- the machine ---------------------------------------------------
    def build(self):
        T = self.tests
        rnd = random.Random(7)
        # ===== 1. north counter: tin, ramp, cookbooks =====
        FN = Frame(0, -1.99, 0)
        self.FN = FN
        P1_TOP = COUNTER + 0.12
        self.fix_span('bread box', FN, -1.36, -1.146, -0.14, 0.14, COUNTER, P1_TOP, look='breadbox')
        a = radians(7)
        s_low, y_low = -1.362, P1_TOP + 0.002
        L = 0.56
        s_hi, y_hi = s_low - L * cos(a), y_low + L * sin(a)
        self.fix_slab('ramp board', FN, s_hi, y_hi, s_low, y_low, -0.12, 0.12, 0.02, look='board')
        self.fix_span('ramp prop', FN, s_hi, s_hi + 0.16, -0.10, 0.10, COUNTER, y_hi - 0.045, look='tinstack')
        r_tin = 0.039
        up = 0.46
        ts, ty = s_low - up * cos(a), y_low + up * sin(a)
        c = FN.p(ts + sin(a) * (r_tin + EPS), 0, ty + cos(a) * (r_tin + EPS))
        self.body('apple', 'sphere', c, None, 0.19, friction=0.6, radius=r_tin, look='apple')
        self.marks['start'] = c
        # tray rims on the bread box keep the apple from wandering once it has done its job
        self.fix_span('apple lip', FN, -1.154, -1.146, -0.14, 0.14, P1_TOP, P1_TOP + 0.010, look='breadbox')
        for sg in (-1, 1):
            self.fix_span(f'apple rim {sg}', FN, -1.36, -1.15, sg * 0.125, sg * 0.14, P1_TOP, P1_TOP + 0.022,
                          look='breadbox')
        # cookbooks
        s = -1.145
        books = []
        n_books = 17
        for i in range(n_books):
            h = rnd.uniform(0.205, 0.265)
            t = rnd.uniform(0.026, 0.044)
            w = rnd.uniform(0.15, 0.19)
            if i == n_books - 1:
                h, t, w = 0.27, 0.045, 0.19
            m = 620 * h * t * w / 1.0 * 1.0  # ~paper density 620 kg/m3
            self.domino(f'book{i:02d}', FN, s, COUNTER, h, t, w, round(m, 3), f'book{i % 7}',
                        wofs=rnd.uniform(-0.008, 0.008), friction=0.55)
            books.append((s, h, t))
            s += t + min(0.125, 0.5 * h)
        s_last, h_last, t_last = books[-1]
        pivot = s_last + t_last
        self.marks['books'] = (FN.p(-1.145, 0, COUNTER + 0.12), FN.p(pivot, 0, COUNTER + 0.12))
        # ===== 2. orange plank =====
        LIFT = 0.02
        Y_PL = COUNTER + 0.105 + LIFT
        s_p0 = pivot + 0.06
        s_p1 = s_p0 + 0.22
        S_SHEET_W = 1.85
        y_end = COUNTER + 0.072 + LIFT
        self.fix_slab('orange plank level', FN, s_p0, Y_PL, s_p1 + 0.002, Y_PL, -0.13, 0.13, 0.03, look='plank')
        self.fix_slab('orange plank slope', FN, s_p1, Y_PL, S_SHEET_W, y_end, -0.13, 0.13, 0.03, look='plank')
        for sg in (-1, 1):  # low guide battens so the fruit keeps its lane
            self.fix_span(f'plank batten {sg}', FN, s_p0 + 0.12, S_SHEET_W - 0.01, sg * 0.075, sg * 0.09,
                          y_end - 0.02, Y_PL + 0.014, look='plank')
        self.fix_span('plank prop a', FN, s_p0 + 0.02, s_p0 + 0.20, -0.11, 0.11, COUNTER, Y_PL - 0.03, look='books_flat')
        self.fix_span('plank prop b', FN, S_SHEET_W - 0.2, S_SHEET_W - 0.06, -0.06, 0.06, COUNTER, y_end - 0.036, look='tinstack')
        r_o = 0.04
        o_s = [pivot + 0.10, s_p1 - 0.02, s_p1 + 0.0]
        self.body('orange0', 'sphere', FN.p(pivot + 0.105, 0, Y_PL + r_o + EPS), None, 0.2, 0.6, 0.35,
                  radius=r_o, look='orange',
                  velocity=[0.5, 0, 0] if 'orange' in T else None)
        self.body('orange1', 'sphere', FN.p(pivot + 0.105 + 2 * r_o + 0.004, 0.012, Y_PL + r_o + EPS), None, 0.2, 0.6, 0.35,
                  radius=r_o, look='orange')
        self.body('orange2', 'sphere', FN.p(pivot + 0.105 + 4 * r_o + 0.008, -0.01, Y_PL + r_o + EPS), None, 0.2, 0.6, 0.35,
                  radius=r_o, look='orange')
        self.marks['oranges'] = FN.p(pivot + 0.15, 0, Y_PL + 0.04)
        # ===== 3. corner baking sheet =====
        SX, SZ = 2.075, -2.035
        q_sheet = qmul(qaxis([1, 0, 0], radians(6)), qaxis([0, 0, 1], -radians(2.5)))
        n_sheet = qrot(q_sheet, [0, 1, 0])
        top_c = [SX, COUNTER + 0.055 + LIFT, SZ]

        def on_sheet(lx, lz, above=0.0):
            v = qrot(q_sheet, [lx, above, lz])
            return [top_c[i] + v[i] for i in range(3)]
        self.on_sheet = on_sheet
        self.q_sheet = q_sheet
        self.fix('sheet', [0.45, 0.03, 0.33], on_sheet(0, 0, -0.015), q_sheet, 0.5, 'sheet')
        self.fix('sheet rim east', [0.012, 0.035, 0.33], on_sheet(0.231, 0, 0.0025), q_sheet, 0.4, 'sheet')
        self.fix('sheet rim north', [0.45, 0.035, 0.012], on_sheet(0, -0.171, 0.0025), q_sheet, 0.4, 'sheet')
        self.marks['sheet'] = top_c
        ex = on_sheet(0.225 - r_o, 0.165)   # where fruit leaves, hugging the east rim
        # ===== 4. east counter: run-off board, growing things =====
        FE = Frame(ex[0], ex[2], pi / 2)
        self.FE = FE
        y_a, y_b = ex[1] - 0.004, ex[1] - 0.025
        RUN = 0.50
        self.fix_slab('run board', FE, 0.004, y_a, RUN, y_b, -0.075, 0.075, 0.012, look='board')
        for sg in (-1, 1):
            self.fix_span(f'run batten {sg}', FE, 0.004, RUN - 0.03, sg * 0.058, sg * 0.075, y_b - 0.01, y_a + 0.013,
                          look='board')
        if 'run' in T:
            self.body('orangeT', 'sphere', FE.p(0.03, 0, y_a + r_o + 0.001), None, 0.2, 0.6, 0.35, radius=r_o,
                      look='orange', velocity=[0, 0, 0.45])
        things = [  # h, t, w, mass, look
            (0.11, 0.022, 0.065, 0.05, 'matchbox'),
            (0.145, 0.028, 0.09, 0.15, 'butter'),
            (0.19, 0.03, 0.12, 0.32, 'paperback'),
            (0.27, 0.035, 0.19, 0.80, 'cookbook'),
            (0.38, 0.022, 0.25, 1.30, 'chopboard'),
            (0.48, 0.025, 0.30, 2.00, 'breadboard'),
        ]
        # a baguette along the counter keeps spent oranges from wandering off toward the floor
        self.fix_span('baguette', FE, RUN - 0.26, RUN + 0.22, 0.125, 0.185, COUNTER, COUNTER + 0.05, look='baguette')
        f = FE.turned(RUN + 0.006, 0, 0)
        turn = radians(TURN) / (len(things) - 1)
        self.things = []
        for i, (h, t, w, m, look) in enumerate(things):
            self.domino(f'thing{i}', f, 0, COUNTER, h, t, w, m, look, friction=0.55,
                        spin=None)
            self.things.append(f.p(t / 2, 0, COUNTER + h / 2))
            gap = 0.46 * h
            if i < len(things) - 1:
                f = f.turned(t + gap * 0.5, 0, turn)       # advance half the gap, turn, advance the rest
                f = f.turned(gap * 0.5, 0, 0)
            else:
                f = f.turned(t, 0, 0)
        # ===== 5. melon, chair, floor =====
        FD = f          # the long diagonal: s=0 at the last thing's far face
        self.FD = FD
        r_m = 0.09
        s_m = 0.115
        CROCK = 0.24
        self.fix_span('crock', FD, s_m - 0.06, s_m + 0.06, -0.06, 0.06, COUNTER, COUNTER + CROCK, look='crock', friction=0.5)
        self.body('melon', 'sphere', FD.p(s_m, 0, COUNTER + CROCK + r_m + EPS), None, 1.1, 0.4, 0.0, radius=r_m,
                  look='melon', velocity=[0.5 * FD.d[0], 0, 0.5 * FD.d[1]] if 'melon' in T else None)
        self.marks['melon'] = FD.p(s_m, 0, COUNTER + CROCK + r_m)
        # The east counter ends in a corner cut square to the melon's path, so its edge cannot steer the melon.
        s_edge = (CX_FRONT - FD.x) / FD.d[0] - 0.0005
        self.s_edge = s_edge
        pc_ = FD.p(s_edge, 0, 0)
        z_a = pc_[2] - (pc_[0] - CX_FRONT)
        z_b = pc_[2] + (ROOM['x1'] - pc_[0])
        self.corner = (z_a, z_b)
        R = ROOM
        self.fix('floor', [R['x1'] - R['x0'], 0.2, R['z1'] - R['z0']], [(R['x0'] + R['x1']) / 2, -0.1, (R['z0'] + R['z1']) / 2], None, 0.6, 'room')
        self.fix('ncounter', [R['x1'] - R['x0'], COUNTER, 0.62], [0, COUNTER / 2, R['z0'] + 0.31], None, 0.5, 'room')
        self.fix('ecounter', [R['x1'] - CX_FRONT, COUNTER, z_a + 1.68], [(R['x1'] + CX_FRONT) / 2, COUNTER / 2, (z_a - 1.68) / 2], None, 0.5, 'room')
        self.fixed.append(dict(name='ecounter corner', kind='hull', size=[0.7, COUNTER, 0.7], translation=[0, 0, 0],
                               rotation=[0, 0, 0, 1], friction=0.5, look='room', bounce=0.0,
                               vertices=[[x, y, z] for y in (0.0, COUNTER) for x, z in ((CX_FRONT, z_a), (R['x1'], z_a), (R['x1'], z_b))]))
        self.fix('nwall', [R['x1'] - R['x0'] + 0.4, R['h'], 0.2], [0, R['h'] / 2, R['z0'] - 0.1], None, 0.5, 'room')
        self.fix('ewall', [0.2, R['h'], R['z1'] - R['z0']], [R['x1'] + 0.1, R['h'] / 2, (R['z0'] + R['z1']) / 2], None, 0.5, 'room')
        self.fix('swall', [R['x1'] - R['x0'] + 0.4, R['h'], 0.2], [0, R['h'] / 2, R['z1'] + 0.1], None, 0.5, 'room')
        self.fix('wwall', [0.2, R['h'], R['z1'] - R['z0']], [R['x0'] - 0.1, R['h'] / 2, (R['z0'] + R['z1']) / 2], None, 0.5, 'room')
        self.fix('range', [0.66, 0.92, 1.02], [2.09, 0.46, z_b + 0.56], None, 0.5, 'room')
        SEAT = 0.437
        s_seat = s_edge + 0.28
        self.fixed.append(dict(name='chair seat', kind='disc', radius=0.20, size=[0.40, 0.04, 0.40],
                               translation=FD.p(s_seat, 0, SEAT - 0.02), rotation=[0, 0, 0, 1], friction=0.6,
                               look='seat', bounce=0.0))
        self.marks['chair'] = FD.p(s_seat, 0, SEAT)
        s_floor = s_seat + 0.20 + 0.25
        s_g = s_floor + 0.50
        if 'floor' in T:
            self.body('melonT', 'sphere', FD.p(s_g - 0.35, 0, r_m + EPS), None, 1.3, 0.6, 0.0, radius=r_m,
                      look='melon', velocity=[0.7 * FD.d[0], 0, 0.7 * FD.d[1]])
        boxes = [  # h, t, w, mass, look
            (0.14, 0.025, 0.10, 0.25, 'teabox'),
            (0.21, 0.03, 0.15, 0.45, 'crackers'),
            (0.30, 0.05, 0.20, 0.50, 'cereal_a'),
            (0.42, 0.022, 0.28, 1.00, 'tray'),
        ]
        s = s_g
        for i, (h, t, w, m, look) in enumerate(boxes):
            self.domino(f'floorbox{i}', FD, s, 0, h, t, w, m, look, friction=0.55)
            s_last_face = s + t
            s += t + 0.5 * h
        self.marks['floorbox'] = FD.p(s_g, 0, 0.1)
        # ===== 6. step stool =====
        RISE = 0.21
        TREADS = [0.18, 0.18, 0.22]
        s_r1 = s_last_face + 0.07          # first riser
        s_t = s_r1 + sum(TREADS)           # table edge
        s_k = s_r1
        for k in range(1, 4):
            self.fix_span(f'step {k}', FD, s_k, s_t, -0.21, 0.21, RISE * (k - 1), RISE * k, look='stool', friction=0.55)
            self.domino(f'stepboard{k}', FD, s_k + 0.03, RISE * k, 0.42, 0.022, 0.26, 0.9, f'board{k}', friction=0.55)
            s_k += TREADS[k - 1]
        self.marks['stool'] = FD.p(s_r1 + 0.27, 0, 0.5)
        self.stool = (s_r1, s_t)
        # ===== 7. table and trough =====
        self.s_t = s_t
        TAB_L, TAB_W = 1.40, 0.86
        self.fix_span('table top', FD, s_t, s_t + TAB_L, -TAB_W / 2, TAB_W / 2, TABLE - 0.04, TABLE, look='table',
                      friction=0.5)
        self.table = (s_t, TAB_L, TAB_W)
        H0 = TABLE + 0.125
        RAIL_IN, RAIL_OUT = 0.10, 0.15
        DEEP = 0.004
        prof = [(0.0, H0), (0.03, H0), (0.31, H0 - 0.0494), (0.43, H0 - 0.0464), (0.71, H0 - 0.0684)]
        self.trough = dict(prof=prof, rail_in=RAIL_IN, rail_out=RAIL_OUT, deep=DEEP, H0=H0)
        TF = Frame(*[FD.p(s_t, 0, 0)[i] for i in (0, 2)], FD.phi)
        self.TF = TF
        for i in range(len(prof) - 1):
            (s0, y0), (s1, y1) = prof[i], prof[i + 1]
            s0e = s0 - (0.004 if i else 0.0)
            for sg in (-1, 1):
                self.fix_slab(f'rail {i} {sg}', TF, s0e, y0 + (y0 - y1) / (s1 - s0) * (s0 - s0e), s1, y1,
                              sg * RAIL_IN, sg * RAIL_OUT, 0.01 if i == 3 else 0.03, look='trough', friction=0.6)
            if s1 <= 0.44:
                self.fix_slab(f'trough floor {i}', TF, s0e, y0 - DEEP + (y0 - y1) / (s1 - s0) * (s0 - s0e), s1,
                              y1 - DEEP, -RAIL_IN, RAIL_IN, 0.012 if i == 2 else 0.03, look='trough', friction=0.5)
        self.fix_span('trough base', TF, 0.0, 0.26, -RAIL_OUT, RAIL_OUT, TABLE, H0 - 0.075, look='books_flat')
        for sg in (-1, 1):
            self.fix_span(f'fence {sg}', TF, 0.0, 0.44, sg * RAIL_OUT, sg * (RAIL_OUT + 0.015), TABLE, H0 + 0.02,
                          look='trough')
            self.fix_slab(f'curb {sg}', TF, 0.44, H0 - 0.0464 + 0.009, 0.705, H0 - 0.0680 + 0.009, sg * RAIL_OUT,
                          sg * (RAIL_OUT + 0.015), 0.019, look='trough')
        self.fix_span('pin heel', TF, -0.006, 0.002, -RAIL_OUT, RAIL_OUT, H0 - 0.03, H0 + 0.006, look='trough')
        # the stop is a bar the pin meets at half height; loose cereal riding the rails passes underneath it
        y_end = H0 - 0.0684
        self.fix_span('stop', TF, 0.71, 0.735, -RAIL_OUT - 0.015, RAIL_OUT + 0.015, y_end + 0.017, y_end + 0.045, look='trough')
        for sg in (-1, 1):
            self.fix_span(f'stop post {sg}', TF, 0.705, 0.74, sg * RAIL_OUT, sg * (RAIL_OUT + 0.015), TABLE, y_end + 0.045, look='trough')
        # an enamel tray under the rail ends catches the cereal that rides the rails past the bowl
        t0, t1, tw = 0.685, 0.97, 0.19
        self.fix_span('etray floor', TF, t0, t1, -tw, tw, TABLE - 0.02, TABLE + 0.004, look='etray', friction=0.5)
        self.fix_span('etray rim a', TF, t0, t0 + 0.008, -tw, tw, TABLE, TABLE + 0.022, look='etray_rim')
        self.fix_span('etray rim b', TF, t1 - 0.008, t1, -tw, tw, TABLE, TABLE + 0.022, look='etray_rim')
        for sg in (-1, 1):
            self.fix_span(f'etray rim {sg}', TF, t0, t1, sg * (tw - 0.008), sg * tw, TABLE, TABLE + 0.022, look='etray_rim')
        if 'ladder' in T:
            for b in self.bodies:
                if b['label'] == 'floorbox3':
                    b['spin'] = [-2.5 * TF.n[0], 0, -2.5 * TF.n[1]]
        r_p, l_p = 0.0275, 0.28
        pc = TF.p(0.0205, 0, H0 + r_p * cos(radians(3.75)) + EPS)
        # cylinder local Y along the w axis
        q_pin = qmul(yaw(TF.phi), qaxis([1, 0, 0], pi / 2))
        self.body('pin', 'cyl', pc, q_pin, 2.0, friction=0.35, radius=r_p, length=l_p, look='pin')
        self.marks['pin'] = pc
        # bowl just past the trough floor end
        self.bowl = dict(s=0.51, rim=0.105, h=0.050)
        self.marks['bowl'] = TF.p(0.51, 0, TABLE + 0.05)
        # cereal: two loose layers in the valley
        r_c = 0.0065
        k = 0
        for layer in range(2):
            for i in range(11 if layer == 0 else 8):
                for j in range(13 if layer == 0 else 10):
                    sp = 0.0143
                    s_c = 0.31 + (i - (5 if layer == 0 else 3.5)) * sp * (1.0 if layer == 0 else 1.05) + rnd.uniform(-0.0004, 0.0004)
                    w_c = (j - (6 if layer == 0 else 4.5)) * sp + rnd.uniform(-0.0004, 0.0004)
                    # floor height under this s
                    yf = self.trough_floor(s_c)
                    y_c = yf + r_c + 0.0015 + layer * 0.016 + abs(s_c - 0.31) * 0.02
                    self.body(f'puff{k:03d}', 'sphere', TF.p(s_c, w_c, y_c), None, 0.0006, 0.12, 0.0, radius=r_c,
                              look=f'puff{k % 3}')
                    k += 1
        self.n_puffs = k

    def trough_floor(self, s):
        prof = self.trough['prof']
        for (s0, y0), (s1, y1) in zip(prof, prof[1:]):
            if s0 <= s <= s1:
                return y0 + (y1 - y0) * (s - s0) / (s1 - s0) - self.trough['deep']
        return prof[-1][1]


if __name__ == '__main__':
    m = Machine()
    print(len(m.bodies), 'bodies', len(m.fixed), 'fixed')
    for k, v in m.marks.items():
        print(k, [round(x, 3) for x in (v if isinstance(v[0], float) else v[0])])
    print('diagonal origin', round(m.FD.x, 3), round(m.FD.z, 3), math.degrees(m.FD.phi), 's_edge', round(m.s_edge, 3))
    print('table edge at', [round(x, 3) for x in m.FD.p(m.s_t, 0, 0)], 'far end', [round(x, 3) for x in m.FD.p(m.s_t + 1.7, 0, 0)])


def collider_shape(f):
    """Collision shape for a fixed part (box, the round stool seat, or an explicit hull)."""
    if f.get('kind') == 'hull':
        return dict(type='convex_hull', vertices=f['vertices'])
    if f.get('kind') == 'disc':
        r, h = f['radius'], f['size'][1]
        pts = [[r * cos(2 * pi * k / 24), y, r * sin(2 * pi * k / 24)] for y in (-h / 2, h / 2) for k in range(24)]
        return dict(type='convex_hull', vertices=pts)
    return dict(type='box', size=f['size'])
