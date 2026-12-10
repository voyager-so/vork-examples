/* Planar rigid-body simulation of a Swiss lever escapement.
 *
 * Three bodies, one rotational degree of freedom each: the escape wheel about O
 * (origin), the pallet fork about P and the balance about B. Contacts are
 * polygon-polygon (teeth against pallet stones), circle-segment (impulse pin
 * against the fork notch and horns) and an angular stop (banking pins). Contact
 * forces are a stiff spring-damper along the contact normal with regularised
 * Coulomb friction; integration is semi-implicit Euler at a fixed small step.
 *
 * Units: SI (metres, seconds, radians, newtons). Built by scene/02_simulate.py.
 */
#include <math.h>
#include <string.h>

#define MAXV 8
#define MAXSEG 64
#define MAXEV 400000

typedef struct { int n; double v[MAXV][2]; } Poly;

typedef struct {
    /* geometry */
    int teeth;
    Poly head, arm;          /* wheel frame, tooth 0 */
    Poly stone[2];           /* fork frame */
    double P[2], B[2];
    int nseg; double seg[MAXSEG][4];   /* fork frame segments x0 y0 x1 y1 */
    double pin_r, pin_radius;
    double bank;
    /* inertia and forces */
    double I_wheel, I_fork, I_bal;
    double k_spring, c_bal;            /* balance spring rate and viscous damping */
    double torque_wheel;               /* drive torque magnitude (clockwise) */
    double c_wheel, c_fork;            /* small viscous losses */
    double k_contact, c_contact, mu, v_stribeck;
    double k_bank, c_bank;
    double dt;
} Params;

typedef struct { double th, om_b, psi, om_f, phi, om_w, t; } State;

typedef struct { double t; int kind; double value, extra; } Event;
/* kinds: 0 pin-notch impact, 1 tooth-entry stone, 2 tooth-exit stone, 3 bank + , 4 bank - */

static void rot2(double a, const double in[2], double out[2]) {
    double c = cos(a), s = sin(a);
    out[0] = c * in[0] - s * in[1];
    out[1] = s * in[0] + c * in[1];
}

/* deepest penetration of point q into convex CCW polygon; returns depth>0 and outward normal */
static double point_in_poly(const double (*v)[2], int n, const double q[2], double nrm[2]) {
    double best = 1e30; int bi = -1;
    for (int i = 0; i < n; i++) {
        int j = (i + 1) % n;
        double ex = v[j][0] - v[i][0], ey = v[j][1] - v[i][1];
        double len = sqrt(ex * ex + ey * ey);
        double nx = ey / len, ny = -ex / len;           /* outward for CCW */
        double d = (q[0] - v[i][0]) * nx + (q[1] - v[i][1]) * ny;
        if (d > 0) return 0.0;
        if (-d < best) { best = -d; bi = i; nrm[0] = nx; nrm[1] = ny; }
    }
    (void)bi;
    return best;
}

typedef struct { double tau_w, tau_f, tau_b; double fn_stone[2]; double fn_pin; } Forces;

/* apply force F at world point p on body A (pivot ca), reaction on body B (pivot cb) */
static void couple(const double p[2], const double F[2], const double ca[2], const double cb[2],
                   double *ta, double *tb) {
    *ta += (p[0] - ca[0]) * F[1] - (p[1] - ca[1]) * F[0];
    *tb -= (p[0] - cb[0]) * F[1] - (p[1] - cb[1]) * F[0];
}

static void contact_force(const Params *pr, const double p[2], const double nrm[2], double depth,
                          const double va[2], const double vb[2], double F[2], double *fn_out) {
    /* force on body A at p; nrm points out of body B's surface toward A */
    double rvx = va[0] - vb[0], rvy = va[1] - vb[1];
    double vn = rvx * nrm[0] + rvy * nrm[1];
    double fn = pr->k_contact * depth - pr->c_contact * vn;
    if (fn < 0) fn = 0;
    double tx = -nrm[1], ty = nrm[0];
    double vt = rvx * tx + rvy * ty;
    double ft = -pr->mu * fn * tanh(vt / pr->v_stribeck);
    F[0] = fn * nrm[0] + ft * tx;
    F[1] = fn * nrm[1] + ft * ty;
    *fn_out = fn;
}

static void compute(const Params *pr, const State *s, Forces *f) {
    static const double O[2] = {0, 0};
    memset(f, 0, sizeof *f);
    /* stones in world */
    double sw[2][MAXV][2];
    for (int k = 0; k < 2; k++)
        for (int i = 0; i < pr->stone[k].n; i++) {
            rot2(s->psi, pr->stone[k].v[i], sw[k][i]);
            sw[k][i][0] += pr->P[0]; sw[k][i][1] += pr->P[1];
        }
    double pitch = 2 * M_PI / pr->teeth;
    for (int k = 0; k < 2; k++) {
        /* stone centre angle to select nearby teeth */
        double cx = 0, cy = 0;
        for (int i = 0; i < pr->stone[k].n; i++) { cx += sw[k][i][0]; cy += sw[k][i][1]; }
        double sa = atan2(cy, cx);
        long k0 = lround((sa - s->phi) / pitch);
        for (long t = k0 - 1; t <= k0 + 1; t++) {
            double ta = s->phi + t * pitch;
            for (int part = 0; part < 2; part++) {
                const Poly *tp = part ? &pr->arm : &pr->head;
                double tw[MAXV][2];
                for (int i = 0; i < tp->n; i++) rot2(ta, tp->v[i], tw[i]);
                /* tooth vertices inside the stone */
                for (int i = 0; i < tp->n; i++) {
                    double nrm[2];
                    double depth = point_in_poly(sw[k], pr->stone[k].n, tw[i], nrm);
                    if (depth <= 0) continue;
                    double va[2] = {-s->om_w * tw[i][1], s->om_w * tw[i][0]};
                    double vb[2] = {-s->om_f * (tw[i][1] - pr->P[1]), s->om_f * (tw[i][0] - pr->P[0])};
                    double F[2], fn;
                    contact_force(pr, tw[i], nrm, depth, va, vb, F, &fn);
                    couple(tw[i], F, O, pr->P, &f->tau_w, &f->tau_f);
                    f->fn_stone[k] += fn;
                }
                /* stone vertices inside the tooth */
                for (int i = 0; i < pr->stone[k].n; i++) {
                    double nrm[2];
                    double depth = point_in_poly(tw, tp->n, sw[k][i], nrm);
                    if (depth <= 0) continue;
                    double va[2] = {-s->om_f * (sw[k][i][1] - pr->P[1]), s->om_f * (sw[k][i][0] - pr->P[0])};
                    double vb[2] = {-s->om_w * sw[k][i][1], s->om_w * sw[k][i][0]};
                    double F[2], fn;
                    contact_force(pr, sw[k][i], nrm, depth, va, vb, F, &fn);
                    couple(sw[k][i], F, pr->P, O, &f->tau_f, &f->tau_w);
                    f->fn_stone[k] += fn;
                }
            }
        }
    }
    /* impulse pin against notch walls and horns (fork frame) */
    double pin_local[2] = {pr->pin_r * sin(s->th), -pr->pin_r * cos(s->th)};
    double pin[2] = {pr->B[0] + pin_local[0], pr->B[1] + pin_local[1]};
    double rel[2] = {pin[0] - pr->P[0], pin[1] - pr->P[1]};
    double q[2];
    rot2(-s->psi, rel, q);
    if (fabs(q[0]) < 1.2e-3) {
        for (int i = 0; i < pr->nseg; i++) {
            double ax = pr->seg[i][0], ay = pr->seg[i][1], bx = pr->seg[i][2], by = pr->seg[i][3];
            double ex = bx - ax, ey = by - ay;
            double u = ((q[0] - ax) * ex + (q[1] - ay) * ey) / (ex * ex + ey * ey);
            if (u < 0) u = 0; if (u > 1) u = 1;
            double cxl = ax + u * ex, cyl = ay + u * ey;
            double dx = q[0] - cxl, dy = q[1] - cyl;
            double dist = sqrt(dx * dx + dy * dy);
            if (dist >= pr->pin_radius || dist < 1e-12) continue;
            double nl[2] = {dx / dist, dy / dist}, nrm[2], cl[2] = {cxl, cyl}, cw[2];
            rot2(s->psi, nl, nrm);
            rot2(s->psi, cl, cw);
            cw[0] += pr->P[0]; cw[1] += pr->P[1];
            double va[2] = {-s->om_b * (cw[1] - pr->B[1]), s->om_b * (cw[0] - pr->B[0])};
            double vb[2] = {-s->om_f * (cw[1] - pr->P[1]), s->om_f * (cw[0] - pr->P[0])};
            double F[2], fn;
            contact_force(pr, cw, nrm, pr->pin_radius - dist, va, vb, F, &fn);
            couple(cw, F, pr->B, pr->P, &f->tau_b, &f->tau_f);
            f->fn_pin += fn;
        }
    }
}

/* Advance n steps; every `stride` steps store a sample row
 * (t, th, om_b, psi, om_f, phi, om_w, fn_entry, fn_exit, fn_pin). Returns samples written.
 * Events are appended to ev (count in *nev). */
int simulate(const Params *pr, State *s, long n, long stride, double *out, long max_rows,
             Event *ev, int *nev, int max_ev) {
    long rows = 0;
    int in_pin = 0, in_stone[2] = {0, 0}, in_bank = 0;
    for (long i = 0; i < n; i++) {
        Forces f;
        compute(pr, s, &f);
        double tau_b = f.tau_b - pr->k_spring * s->th - pr->c_bal * s->om_b;
        double tau_f = f.tau_f - pr->c_fork * s->om_f;
        double tau_w = f.tau_w - pr->torque_wheel - pr->c_wheel * s->om_w;
        int banked = 0;
        if (s->psi > pr->bank) { tau_f += -pr->k_bank * (s->psi - pr->bank) - pr->c_bank * s->om_f; banked = 1; }
        if (s->psi < -pr->bank) { tau_f += -pr->k_bank * (s->psi + pr->bank) - pr->c_bank * s->om_f; banked = -1; }
        /* events on contact onset */
        if (ev && *nev < max_ev) {
            if (f.fn_pin > 0 && !in_pin) { ev[*nev] = (Event){s->t, 0, fabs(s->om_b * pr->pin_r - 0), s->th}; (*nev)++; }
            for (int k = 0; k < 2 && *nev < max_ev; k++)
                if (f.fn_stone[k] > 0 && !in_stone[k]) { ev[*nev] = (Event){s->t, 1 + k, fabs(s->om_w), s->psi}; (*nev)++; }
            if (banked && !in_bank && *nev < max_ev) { ev[*nev] = (Event){s->t, banked > 0 ? 3 : 4, fabs(s->om_f), s->phi}; (*nev)++; }
        }
        in_pin = f.fn_pin > 0; in_stone[0] = f.fn_stone[0] > 0; in_stone[1] = f.fn_stone[1] > 0; in_bank = banked != 0;
        s->om_b += tau_b / pr->I_bal * pr->dt;
        s->om_f += tau_f / pr->I_fork * pr->dt;
        s->om_w += tau_w / pr->I_wheel * pr->dt;
        s->th += s->om_b * pr->dt;
        s->psi += s->om_f * pr->dt;
        s->phi += s->om_w * pr->dt;
        s->t += pr->dt;
        if (out && stride > 0 && i % stride == 0 && rows < max_rows) {
            double *r = out + rows * 10;
            r[0] = s->t; r[1] = s->th; r[2] = s->om_b; r[3] = s->psi; r[4] = s->om_f;
            r[5] = s->phi; r[6] = s->om_w; r[7] = f.fn_stone[0]; r[8] = f.fn_stone[1]; r[9] = f.fn_pin;
            rows++;
        }
    }
    return (int)rows;
}
