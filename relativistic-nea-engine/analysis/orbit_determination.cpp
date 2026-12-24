// Differential corrector.
//
// Optical astrometry is reduced against star catalogues, so it is compared with
// the light-time corrected direction plus differential solar deflection. No
// stellar aberration is applied, unlike what the original blueprint asked for.
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

#include "nea/od.hpp"

namespace nea {

namespace {

// Asteroid trajectory spanning both sides of the epoch.
struct Path {
    Trajectory fwd, bwd;
    double epoch;
    void eval(double t, double* x, double* v, int first, int count) const {
        const Trajectory& tr = (t >= epoch) ? (fwd.empty() ? bwd : fwd) : (bwd.empty() ? fwd : bwd);
        tr.eval(t, x, v, first, count);
    }
};

Path integrate(const Propagator& prop, double epoch, const std::vector<double>& state, const NonGrav& ng, double lo,
               double hi, bool variational) {
    Path p;
    p.epoch = epoch;
    RunOptions o;
    o.keep_trajectory = true;
    o.variational = variational;
    o.detect = false;
    p.fwd = prop.run(epoch, state, {ng}, std::max(hi, epoch + 1.0), o).trajectory;
    p.bwd = prop.run(epoch, state, {ng}, std::min(lo, epoch - 1.0), o).trajectory;
    return p;
}

struct Delta {
    Vec3 r, v;
    double t_ref = 0;
};

void asteroid_at(const Path& path, double t, const Delta& d, Vec3& r, Vec3& v) {
    double x[3], xv[3];
    path.eval(t, x, xv, 0, 3);
    r = Vec3(x[0], x[1], x[2]) + d.r + (t - d.t_ref) * d.v;
    v = Vec3(xv[0], xv[1], xv[2]) + d.v;
}

// Solar Shapiro delay (days) between two barycentric points.
double shapiro(const Vec3& a, const Vec3& b, const Vec3& sun) {
    const double ra = norm(a - sun), rb = norm(b - sun), rho = norm(a - b);
    return 2.0 * GM_SUN / (C_AUD * C_AUD * C_AUD) * std::log((ra + rb + rho) / std::max(ra + rb - rho, 1e-12));
}

// Solar light deflection of an astrometric position measured against catalogue
// stars (ERFA eraLd form): the asteroid's bending minus the bending of a star
// seen in the same direction. A few mas at 1 au; it vanishes at opposition.
Vec3 catalogue_direction(const Vec3& obs_to_ast, const Vec3& ast, const Vec3& obs, const Vec3& sun) {
    const Vec3 p = unit(obs_to_ast), q = unit(ast - sun), e = unit(obs - sun);
    const double srs = 2.0 * GM_SUN / (C_AUD * C_AUD), em = norm(obs - sun);
    auto bend = [&](const Vec3& s) {
        const double w = srs / em / std::max(dot(s, s + e), 1e-6);
        return w * cross(p, cross(e, s));
    };
    return unit(p + bend(q) - bend(p));
}

Predicted observe(const Propagator& prop, const EopTable& eop, const Path& path, const Observation& o,
                  const Delta& d) {
    const Ephemeris& eph = prop.ephemeris();
    const Vec3 sun = eph.position(10, o.t);
    Vec3 ra, va;
    double tau = 0.0;
    for (int it = 0; it < 12; ++it) {
        asteroid_at(path, o.t - tau, d, ra, va);
        const double next = norm(ra - o.obs_r) / C_AUD + shapiro(ra, o.obs_r, sun);
        const bool done = std::fabs(next - tau) * DAY_S < 1e-9;
        tau = next;
        if (done) break;
    }
    const double tb = o.t - tau;
    asteroid_at(path, tb, d, ra, va);
    const Vec3 u1 = ra - o.obs_r;
    if (o.type == OPTICAL) {
        const Vec3 n = catalogue_direction(u1, ra, o.obs_r, sun);
        double a = std::atan2(n.y, n.x);
        if (a < 0) a += 2 * PI;
        return {a, std::asin(n.z), tb, norm(u1)};
    }
    // Radar: up-leg from the transmitter position at the transmit time.
    double tau2 = tau;
    Vec3 rtx, vtx;
    for (int it = 0; it < 8; ++it) {
        const double tt = tb - tau2;
        const SiteState s = site_gcrs(o.jd_utc - (tau + tau2), o.tx_itrs_km, eop);
        Vec3 re, ve, ae;
        eph.state(399, tt, re, ve, ae);
        rtx = re + s.r;
        vtx = ve + s.v;
        const double next = norm(ra - rtx) / C_AUD + shapiro(ra, rtx, sun);
        const bool done = std::fabs(next - tau2) * DAY_S < 1e-9;
        tau2 = next;
        if (done) break;
    }
    if (o.type == RADAR_DELAY) return {(tau + tau2) * DAY_S, 0.0, tb, norm(u1)};
    // Doppler = -f_tx d(delay)/dt, differentiated analytically.
    const Vec3 n1 = unit(ra - o.obs_r), n2 = unit(ra - rtx);
    const double dtb = (C_AUD + dot(n1, o.obs_v)) / (C_AUD + dot(n1, va));
    const double dtt = dtb * (C_AUD - dot(n2, va)) / (C_AUD - dot(n2, vtx));
    return {-o.freq_hz * (1.0 - dtt), 0.0, tb, norm(u1)};
}

double wrap(double a) {
    while (a > PI) a -= 2 * PI;
    while (a < -PI) a += 2 * PI;
    return a;
}

// Cholesky solve / inverse with column scaling.
bool solve_spd(std::vector<double> N, const std::vector<double>& g, int n, std::vector<double>& x,
               std::vector<double>& cov) {
    std::vector<double> s(n);
    for (int i = 0; i < n; ++i) s[i] = N[i * n + i] > 0 ? 1.0 / std::sqrt(N[i * n + i]) : 1.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) N[i * n + j] *= s[i] * s[j];
    std::vector<double> L(n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            double sum = N[i * n + j];
            for (int k = 0; k < j; ++k) sum -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (sum <= 1e-15) return false;
                L[i * n + i] = std::sqrt(sum);
            } else {
                L[i * n + j] = sum / L[j * n + j];
            }
        }
    auto back = [&](std::vector<double>& b) {
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < i; ++k) b[i] -= L[i * n + k] * b[k];
            b[i] /= L[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            for (int k = i + 1; k < n; ++k) b[i] -= L[k * n + i] * b[k];
            b[i] /= L[i * n + i];
        }
    };
    x.assign(n, 0.0);
    for (int i = 0; i < n; ++i) x[i] = g[i] * s[i];
    back(x);
    for (int i = 0; i < n; ++i) x[i] *= s[i];
    cov.assign(n * n, 0.0);
    for (int c = 0; c < n; ++c) {
        std::vector<double> e(n, 0.0);
        e[c] = 1.0;
        back(e);
        for (int r = 0; r < n; ++r) cov[r * n + c] = e[r] * s[r] * s[c];
    }
    return true;
}

void span(const std::vector<Observation>& obs, double& lo, double& hi) {
    lo = 1e300;
    hi = -1e300;
    for (const auto& o : obs) {
        lo = std::min(lo, o.t);
        hi = std::max(hi, o.t);
    }
    lo -= 3.0;  // light time margin
    hi += 1.0;
}

}  // namespace

std::vector<Predicted> predict_observations(const Propagator& prop, const EopTable& eop, double epoch,
                                            const std::vector<double>& state, const NonGrav& ng,
                                            const std::vector<Observation>& obs) {
    if (obs.empty()) return {};
    double lo, hi;
    span(obs, lo, hi);
    const Path path = integrate(prop, epoch, state, ng, lo, hi, false);
    std::vector<Predicted> out(obs.size());
#pragma omp parallel for schedule(dynamic, 32)
    for (long i = 0; i < static_cast<long>(obs.size()); ++i) out[i] = observe(prop, eop, path, obs[i], {});
    return out;
}

OdResult determine_orbit(const Propagator& prop, const EopTable& eop, double epoch, const std::vector<double>& guess,
                         const NonGrav& ng0, const std::vector<Observation>& obs, const OdOptions& opt) {
    const int np = opt.estimate_A2 ? 7 : 6;
    const long nobs = static_cast<long>(obs.size());
    if (guess.size() != 6) throw std::runtime_error("guess must hold 6 numbers");
    if (nobs * 2 < np) throw std::runtime_error("not enough observations");
    double lo, hi;
    span(obs, lo, hi);

    OdResult res;
    res.state = guess;
    res.A2 = ng0.A2;
    res.used.assign(nobs, 1);
    res.residual1.assign(nobs, 0.0);
    res.residual2.assign(nobs, 0.0);
    double last_rms = 1e300;

    std::vector<double> H1(nobs * 7), H2(nobs * 7);
    for (int iter = 0; iter < opt.max_iterations; ++iter) {
        NonGrav ng = ng0;
        ng.A2 = res.A2;
        const Path path = integrate(prop, epoch, res.state, ng, lo, hi, true);

#pragma omp parallel for schedule(dynamic, 16)
        for (long i = 0; i < nobs; ++i) {
            const Observation& o = obs[i];
            const Predicted p = observe(prop, eop, path, o, {});
            const bool optical = o.type == OPTICAL;
            const double cd = optical ? std::cos(o.value2) : 1.0;
            res.residual1[i] = optical ? wrap(o.value1 - p.value1) * cd : o.value1 - p.value1;
            res.residual2[i] = optical ? o.value2 - p.value2 : 0.0;

            double grad1[6], grad2[6];
            for (int k = 0; k < 6; ++k) {
                const double h = k < 3 ? 1e-6 : 1e-8;
                Delta up, dn;
                up.t_ref = dn.t_ref = p.t_reference;
                if (k < 3) { up.r[k] = h; dn.r[k] = -h; }
                else { up.v[k - 3] = h; dn.v[k - 3] = -h; }
                const Predicted a = observe(prop, eop, path, o, up), b = observe(prop, eop, path, o, dn);
                grad1[k] = (optical ? wrap(a.value1 - b.value1) * cd : a.value1 - b.value1) / (2 * h);
                grad2[k] = optical ? (a.value2 - b.value2) / (2 * h) : 0.0;
            }
            // Chain with the state transition matrix at the reference time.
            double x[24], v[24];
            path.eval(p.t_reference, x, v, 0, 24);
            for (int col = 0; col < 7; ++col) {
                double a = 0, b = 0;
                for (int c = 0; c < 3; ++c) {
                    a += grad1[c] * x[3 * (1 + col) + c] + grad1[3 + c] * v[3 * (1 + col) + c];
                    b += grad2[c] * x[3 * (1 + col) + c] + grad2[3 + c] * v[3 * (1 + col) + c];
                }
                H1[i * 7 + col] = a;
                H2[i * 7 + col] = b;
            }
        }

        // Outlier rejection (with recovery) once the fit is roughly there.
        res.rejected = 0;
        double chi2 = 0;
        long ndata = 0;
        const double threshold = std::max(opt.reject_chi, iter == 0 ? 50.0 : (iter == 1 ? 10.0 : opt.reject_chi));
        // Tolerance for model error while converging. Without it, sub-mas data
        // (occultations) are rejected while the orbit is still tens of mas out
        // and never come back.
        const double arcsec = PI / 648000.0;
        const double floor = arcsec * (iter < 2 ? 1.0 : (iter == 2 ? 0.1 : (iter == 3 ? 0.02 : 0.0)));
        for (long i = 0; i < nobs; ++i) {
            const Observation& o = obs[i];
            const double w1 = res.residual1[i] / o.sigma1;
            const double w2 = o.type == OPTICAL ? res.residual2[i] / o.sigma2 : 0.0;
            double chi = std::sqrt(w1 * w1 + w2 * w2);
            if (o.type == OPTICAL)
                chi = std::hypot(res.residual1[i] / std::hypot(o.sigma1, floor),
                                 res.residual2[i] / std::hypot(o.sigma2, floor));
            // Radar astrometry is individually vetted before JPL publishes it, so
            // it is never rejected automatically.
            res.used[i] = o.type != OPTICAL || chi <= threshold;
            if (!res.used[i]) { ++res.rejected; continue; }
            chi2 += w1 * w1 + w2 * w2;
            ndata += o.type == OPTICAL ? 2 : 1;
        }
        if (ndata < np) throw std::runtime_error("all observations rejected; check the initial guess");
        res.rms = std::sqrt(chi2 / ndata);
        res.iterations = iter + 1;

        std::vector<double> N(np * np, 0.0), g(np, 0.0);
        for (long i = 0; i < nobs; ++i) {
            if (!res.used[i]) continue;
            const Observation& o = obs[i];
            for (int row = 0; row < (o.type == OPTICAL ? 2 : 1); ++row) {
                const double* H = (row ? H2.data() : H1.data()) + i * 7;
                const double sig = row ? o.sigma2 : o.sigma1;
                const double r = row ? res.residual2[i] : res.residual1[i];
                const double w = 1.0 / (sig * sig);
                for (int a = 0; a < np; ++a) {
                    g[a] += H[a] * w * r;
                    for (int b = 0; b < np; ++b) N[a * np + b] += H[a] * w * H[b];
                }
            }
        }
        if (opt.estimate_A2 && opt.prior_sigma_A2 > 0) {
            const double w = 1.0 / (opt.prior_sigma_A2 * opt.prior_sigma_A2);
            N[6 * np + 6] += w;
            g[6] += w * (ng0.A2 - res.A2);
        }
        std::vector<double> dx, cov;
        if (!solve_spd(N, g, np, dx, cov)) throw std::runtime_error("normal matrix is singular (arc too short?)");
        res.covariance.assign(49, 0.0);
        for (int a = 0; a < np; ++a)
            for (int b = 0; b < np; ++b) res.covariance[a * 7 + b] = cov[a * np + b];

        // Converged when the pending correction is small against the formal
        // uncertainty (dx' N dx = g . dx) and the residuals have stopped moving.
        double step2 = 0.0;
        for (int a = 0; a < np; ++a) step2 += g[a] * dx[a];
        if (std::fabs(last_rms - res.rms) < opt.convergence * std::max(1.0, res.rms) && std::sqrt(std::fabs(step2)) < 0.05 &&
            iter >= 5) {
            res.converged = true;
            break;
        }
        last_rms = res.rms;
        for (int k = 0; k < 6; ++k) res.state[k] += dx[k];
        if (opt.estimate_A2) res.A2 += dx[6];
    }
    return res;
}

}  // namespace nea
