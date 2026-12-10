/* Two-claw pawl lever on an eccentric (the "Magic Lever" principle), solved quasi-statically.
 *
 * The lever turns freely on an eccentric pin P that orbits the centre Ce at radius e. Each of
 * its two arms ends in a claw whose working corner K lies at a fixed distance L from P. The
 * arms are sprung against a saw-toothed pawl wheel (centre Cw, N teeth, root radius r0, tip
 * radius r1). In the wheel's direction of drive every tooth has a radial face looking backward
 * and a back that slopes down forward to the foot of the next face. The mainspring, through
 * the reduction gearing, always presses the wheel backward, so it rests against whichever
 * claw is seated at the foot of a face. For each sample of the eccentric angle:
 *   1. a claw carried forward into the face ahead of it pushes the wheel forward by exactly
 *      that amount (the push claw moving away from the pivot, the pull claw toward it);
 *   2. the other claw rides up the back of its tooth and drops behind the next face;
 *   3. the wheel settles back until a face meets a claw.
 * Angles are radians; "drive" coordinates are s * world angle with s = +1 or -1 the sense
 * in which the wheel is driven.
 */
#include <math.h>

typedef struct {
    double Ce[2], Cw[2];
    double e, r0, r1, land;      /* land: fraction of the pitch that is flat crest */
    int teeth, sense;
    double L[2];                  /* pin centre to claw corner */
} LeverParams;

typedef struct {
    double psi;                   /* wheel angle, drive coordinate */
    double th[2];                 /* world direction pin -> claw corner */
    long k[2];                    /* tooth each claw sits on */
} LeverState;

static double profile(const LeverParams *p, double b, double pitch) {
    double flat = p->land * pitch;
    if (b <= flat) return p->r1;
    if (b >= pitch) return p->r0;
    return p->r1 - (p->r1 - p->r0) * (b - flat) / (pitch - flat);
}

static void tip(const LeverParams *p, const double P[2], int c, double th, double ref, double *rho, double *sig) {
    double x = P[0] + p->L[c] * cos(th) - p->Cw[0], y = P[1] + p->L[c] * sin(th) - p->Cw[1];
    double s = p->sense * atan2(y, x);
    s += 2 * M_PI * round((ref - s) / (2 * M_PI));
    *rho = hypot(x, y);
    *sig = s;
}

/* turn the arm until its corner rests on the tooth it is over */
static void settle(const LeverParams *p, const double P[2], LeverState *s, int c, double pitch, double *sig_ref) {
    for (int pass = 0; pass < 4; pass++) {
        double th = s->th[c];
        for (int it = 0; it < 12; it++) {
            double rho, sig, rho2, sig2, h = 1e-6;
            tip(p, P, c, th, sig_ref[c], &rho, &sig);
            tip(p, P, c, th + h, sig_ref[c], &rho2, &sig2);
            double b = sig - s->psi - s->k[c] * pitch, b2 = sig2 - s->psi - s->k[c] * pitch;
            double f = rho - profile(p, b < 0 ? 0 : b, pitch), f2 = rho2 - profile(p, b2 < 0 ? 0 : b2, pitch);
            double d = (f2 - f) / h;
            if (fabs(d) < 1e-9) break;
            double step = -f / d;
            if (step > 0.02) step = 0.02;
            if (step < -0.02) step = -0.02;
            th += step;
            if (fabs(f) < 1e-10) break;
        }
        s->th[c] = th;
        double rho, sig;
        tip(p, P, c, th, sig_ref[c], &rho, &sig);
        sig_ref[c] = sig;
        double b = sig - s->psi - s->k[c] * pitch;
        if (b < -1e-12) { s->k[c] -= 1; continue; }      /* over the crest: drop behind the face */
        break;
    }
}

void lever_init(const LeverParams *p, double phi, LeverState *s) {
    double pitch = 2 * M_PI / p->teeth;
    double P[2] = {p->Ce[0] + p->e * cos(phi), p->Ce[1] + p->e * sin(phi)};
    double dx = p->Cw[0] - P[0], dy = p->Cw[1] - P[1], d = hypot(dx, dy), base = atan2(dy, dx);
    double sig_ref[2];
    s->psi = 0;
    for (int c = 0; c < 2; c++) {
        /* corner on the root circle: triangle P, Cw, K */
        double a = acos((p->L[c] * p->L[c] + d * d - p->r0 * p->r0) / (2 * p->L[c] * d));
        s->th[c] = base + (c == 0 ? a : -a);
        double rho, sig;
        tip(p, P, c, s->th[c], 0.0, &rho, &sig);
        sig_ref[c] = sig;
        s->k[c] = (long)floor((sig - s->psi) / pitch - 1e-9);
        settle(p, P, s, c, pitch, sig_ref);
    }
    for (int it = 0; it < 8; it++) {
        double back = 1e9;
        for (int c = 0; c < 2; c++) {
            double rho, sig;
            tip(p, P, c, s->th[c], sig_ref[c], &rho, &sig);
            double room = (s->k[c] + 1) * pitch - (sig - s->psi);
            if (room < back) back = room;
        }
        if (back < 1e-12) break;
        s->psi -= back;
        for (int c = 0; c < 2; c++) settle(p, P, s, c, pitch, sig_ref);
    }
}

/* out: psi, th0, th1, seated flags (bit c set when claw c bears on a face) per sample */
void lever_run(const LeverParams *p, LeverState *s, long n, const double *phi, double *psi, double *th0, double *th1, int *bearing) {
    double pitch = 2 * M_PI / p->teeth;
    double sig_ref[2];
    {
        double P[2] = {p->Ce[0] + p->e * cos(phi[0]), p->Ce[1] + p->e * sin(phi[0])};
        for (int c = 0; c < 2; c++) {
            double rho, sig;
            tip(p, P, c, s->th[c], 0.0, &rho, &sig);
            /* bring the reference next to the tooth this claw is on */
            sig += 2 * M_PI * round((s->psi + (s->k[c] + 0.5) * pitch - sig) / (2 * M_PI));
            sig_ref[c] = sig;
        }
    }
    for (long i = 0; i < n; i++) {
        double P[2] = {p->Ce[0] + p->e * cos(phi[i]), p->Ce[1] + p->e * sin(phi[i])};
        double push = 0;
        for (int c = 0; c < 2; c++) {
            double rho, sig;
            tip(p, P, c, s->th[c], sig_ref[c], &rho, &sig);
            sig_ref[c] = sig;
            double over = (sig - s->psi) - (s->k[c] + 1) * pitch;
            if (over > push) push = over;
        }
        s->psi += push;
        for (int c = 0; c < 2; c++) settle(p, P, s, c, pitch, sig_ref);
        int flags = 0;
        for (int it = 0; it < 8; it++) {
            double back = 1e9;
            flags = 0;
            for (int c = 0; c < 2; c++) {
                double room = (s->k[c] + 1) * pitch - (sig_ref[c] - s->psi);
                if (room < back) back = room;
                if (room < 1e-9) flags |= 1 << c;
            }
            if (back < 1e-12) break;
            s->psi -= back;
            for (int c = 0; c < 2; c++) settle(p, P, s, c, pitch, sig_ref);
        }
        psi[i] = s->psi;
        th0[i] = s->th[0];
        th1[i] = s->th[1];
        bearing[i] = flags;
    }
}
