#pragma once
// IAS15 (Rein & Spiegel 2015, MNRAS 446, 1424): 15th-order Gauss-Radau
// integrator for x'' = f(t, x, x'). This header holds the step mathematics,
// shared by the CPU class (ias15.cpp) and the CUDA kernels.
#include "nea/vec3.hpp"

namespace nea {
namespace ias15 {

constexpr int NB = 7;  // number of b coefficients

// Gauss-Radau spacings on [0, 1].
NEA_HD inline double node(int i) {
    const double h[8] = {0.0, 0.0562625605369221464656521910318, 0.180240691736892364987579942780,
                         0.352624717113169637373907769648, 0.547153626330555383001448554766,
                         0.734210177215410531523210605558, 0.885320946839095768090359771030,
                         0.977520613561287501891174488626};
    return h[i];
}

// C[n][k]: coefficient of h^(k+1) in h * prod_{j=1..n} (h - h_j). This is the
// change of basis between the Newton coefficients g and the power series b.
struct Basis {
    double C[NB][NB];
    NEA_HD Basis() {
        for (int n = 0; n < NB; ++n)
            for (int k = 0; k < NB; ++k) C[n][k] = 0.0;
        C[0][0] = 1.0;
        for (int n = 1; n < NB; ++n)
            for (int k = 0; k <= n; ++k)
                C[n][k] = (k > 0 ? C[n - 1][k - 1] : 0.0) - node(n) * C[n - 1][k];
    }
};

// Pointers to caller-owned storage. Arrays b,g,e,br,er hold NB*n doubles laid
// out as [k*n + i]; the rest hold n doubles.
struct Work {
    int n;
    double *x0, *v0, *a0, *csx, *csv;
    double *x, *v, *a;
    double *b, *g, *e, *br, *er, *csb;
};

NEA_HD inline void kahan_add(double& sum, double& comp, double term) {
    const double y = term - comp;
    const double t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

// Position and velocity at fraction h of a step of length dt (dense output).
NEA_HD inline void interpolate(int n, const double* x0, const double* v0, const double* a0, const double* b,
                               double dt, double h, double* x, double* v, const double* csx = nullptr,
                               const double* csv = nullptr) {
    const double s = h * dt;
    for (int i = 0; i < n; ++i) {
        const double b0 = b[i], b1 = b[n + i], b2 = b[2 * n + i], b3 = b[3 * n + i], b4 = b[4 * n + i],
                     b5 = b[5 * n + i], b6 = b[6 * n + i];
        const double px =
            a0[i] / 2 +
            h * (b0 / 6 + h * (b1 / 12 + h * (b2 / 20 + h * (b3 / 30 + h * (b4 / 42 + h * (b5 / 56 + h * b6 / 72))))));
        const double pv =
            a0[i] +
            h * (b0 / 2 + h * (b1 / 3 + h * (b2 / 4 + h * (b3 / 5 + h * (b4 / 6 + h * (b5 / 7 + h * b6 / 8))))));
        x[i] = x0[i] + (s * (v0[i] + s * px) - (csx ? csx[i] : 0.0));
        v[i] = v0[i] + (s * pv - (csv ? csv[i] : 0.0));
    }
}

// Predict b for the next step, q = dt_next / dt_done, from the converged
// coefficients (br) and their prediction error (br - er).
NEA_HD inline void predict(Work& w, double q) {
    const int n = w.n;
    if (std::fabs(q) > 20.0) {
        for (int i = 0; i < NB * n; ++i) w.b[i] = w.e[i] = 0.0;
        return;
    }
    const double q1 = q, q2 = q1 * q1, q3 = q2 * q1, q4 = q2 * q2, q5 = q4 * q1, q6 = q3 * q3, q7 = q6 * q1;
    for (int i = 0; i < n; ++i) {
        const double b0 = w.br[i], b1 = w.br[n + i], b2 = w.br[2 * n + i], b3 = w.br[3 * n + i],
                     b4 = w.br[4 * n + i], b5 = w.br[5 * n + i], b6 = w.br[6 * n + i];
        double e[NB];
        e[0] = q1 * (b6 * 7 + b5 * 6 + b4 * 5 + b3 * 4 + b2 * 3 + b1 * 2 + b0);
        e[1] = q2 * (b6 * 21 + b5 * 15 + b4 * 10 + b3 * 6 + b2 * 3 + b1);
        e[2] = q3 * (b6 * 35 + b5 * 20 + b4 * 10 + b3 * 4 + b2);
        e[3] = q4 * (b6 * 35 + b5 * 15 + b4 * 5 + b3);
        e[4] = q5 * (b6 * 21 + b5 * 6 + b4);
        e[5] = q6 * (b6 * 7 + b5);
        e[6] = q7 * b6;
        for (int k = 0; k < NB; ++k) {
            const double err = w.br[k * n + i] - w.er[k * n + i];
            w.e[k * n + i] = e[k];
            w.b[k * n + i] = e[k] + err;
        }
    }
}

// One predictor-corrector solve of a step of length dt starting at t.
// Requires x0, v0, a0 and a predicted b. Leaves converged b and the last
// acceleration in w.a. Returns the number of iterations used.
template <class Force>
NEA_HD int solve(Work& w, const Basis& bs, Force& force, double t, double dt) {
    const int n = w.n;
    // g from the predicted b (back substitution on the unit upper triangle).
    for (int i = 0; i < n; ++i)
        for (int k = NB - 1; k >= 0; --k) {
            double s = w.b[k * n + i];
            for (int m = k + 1; m < NB; ++m) s -= bs.C[m][k] * w.g[m * n + i];
            w.g[k * n + i] = s;
        }
    for (int i = 0; i < NB * n; ++i) w.csb[i] = 0.0;
    double last_error = 1e300;
    int it = 1;
    for (; it <= 12; ++it) {
        double max_db6 = 0.0, max_a = 0.0;
        for (int s = 1; s <= 7; ++s) {
            const double hs = node(s);
            interpolate(n, w.x0, w.v0, w.a0, w.b, dt, hs, w.x, w.v, w.csx, w.csv);
            force(t + hs * dt, w.x, w.v, w.a);
            for (int i = 0; i < n; ++i) {
                double tmp = (w.a[i] - w.a0[i]) / hs;
                for (int j = 1; j < s; ++j) tmp = (tmp - w.g[(j - 1) * n + i]) / (hs - node(j));
                const double delta = tmp - w.g[(s - 1) * n + i];
                w.g[(s - 1) * n + i] = tmp;
                for (int k = 0; k < s; ++k)
                    kahan_add(w.b[k * n + i], w.csb[k * n + i], bs.C[s - 1][k] * delta);
                if (s == 7) {
                    const double ad = std::fabs(w.a[i]), bd = std::fabs(delta);
                    if (ad > max_a) max_a = ad;
                    if (bd > max_db6) max_db6 = bd;
                }
            }
        }
        const double err = max_a > 0.0 ? max_db6 / max_a : 0.0;
        if (err < 1e-16) break;
        if (it > 2 && err >= last_error) break;  // stalled at round-off
        last_error = err;
    }
    return it;
}

// Advance x0, v0 (compensated) across the converged step.
NEA_HD inline void advance(Work& w, double dt) {
    const int n = w.n;
    const double dt2 = dt * dt;
    for (int i = 0; i < n; ++i) {
        const double b0 = w.b[i], b1 = w.b[n + i], b2 = w.b[2 * n + i], b3 = w.b[3 * n + i], b4 = w.b[4 * n + i],
                     b5 = w.b[5 * n + i], b6 = w.b[6 * n + i];
        // Smallest terms first, each with Kahan compensation.
        const double xt[9] = {b6 / 72 * dt2, b5 / 56 * dt2, b4 / 42 * dt2, b3 / 30 * dt2, b2 / 20 * dt2,
                              b1 / 12 * dt2, b0 / 6 * dt2, w.a0[i] / 2 * dt2, w.v0[i] * dt};
        const double vt[8] = {b6 / 8 * dt, b5 / 7 * dt, b4 / 6 * dt, b3 / 5 * dt,
                              b2 / 4 * dt, b1 / 3 * dt, b0 / 2 * dt, w.a0[i] * dt};
        for (int k = 0; k < 9; ++k) kahan_add(w.x0[i], w.csx[i], xt[k]);
        for (int k = 0; k < 8; ++k) kahan_add(w.v0[i], w.csv[i], vt[k]);
    }
}

enum Criterion { REIN_SPIEGEL_2015 = 0, PHAM_REIN_SPIEGEL_2023 = 1 };

// Proposed next step size. `nerr` limits the components used for the estimate
// (variational equations are excluded).
NEA_HD inline double next_dt(const Work& w, double dt, double eps, int criterion, int nerr) {
    const int n = w.n;
    if (criterion == PHAM_REIN_SPIEGEL_2023) {
        double tmin = 1e300;
        for (int p = 0; p + 2 < nerr; p += 3) {
            double y2 = 0, y3 = 0, y4 = 0;
            for (int i = p; i < p + 3; ++i) {
                double a1 = w.a0[i], d1 = 0, d2 = 0;
                for (int k = 0; k < NB; ++k) {
                    const double b = w.b[k * n + i];
                    a1 += b;
                    d1 += (k + 1) * b;
                    d2 += (k + 1) * k * b;
                }
                y2 += a1 * a1;
                y3 += d1 * d1;
                y4 += d2 * d2;
            }
            const double ts2 = 2.0 * y2 / (y3 + std::sqrt(y4 * y2));
            if (ts2 > 0.0 && ts2 < tmin) tmin = ts2;
        }
        if (tmin < 1e299) return std::sqrt(tmin) * dt * std::pow(eps * 5040.0, 1.0 / 7.0);
        return dt * 4.0;
    }
    // Relative size of the last term of the series: max|b6| / max|a|.
    double max_b6 = 0.0, max_a = 0.0;
    for (int i = 0; i < nerr; ++i) {
        const double ad = std::fabs(w.a[i]), bd = std::fabs(w.b[6 * n + i]);
        if (ad > max_a) max_a = ad;
        if (bd > max_b6) max_b6 = bd;
    }
    const double err = max_a > 0.0 ? max_b6 / max_a : 0.0;
    if (err > 0.0 && std::isfinite(err)) return dt * std::pow(eps / err, 1.0 / 7.0);
    return dt * 4.0;
}

}  // namespace ias15
}  // namespace nea
