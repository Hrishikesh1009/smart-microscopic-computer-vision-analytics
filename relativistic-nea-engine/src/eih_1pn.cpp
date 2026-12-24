// Propagation with the Einstein-Infeld-Hoffmann 1PN force model: massless
// asteroids in an ephemeris field, variational equations, and a full
// self-consistent N-body mode.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "nea/propagator.hpp"

namespace nea {

Propagator::Propagator(std::shared_ptr<Ephemeris> eph, ForceConfig force, Ias15Options ias)
    : eph_(std::move(eph)), force_(force), ias_(ias) {
    if (!eph_) throw std::runtime_error("Propagator: null ephemeris");
}

std::vector<ChainView> Propagator::chains(double t) const {
    std::vector<ChainView> c(n_bodies());
    for (int i = 0; i < n_bodies(); ++i) c[i] = eph_->chain(massive_naif_id(i), t);
    return c;
}

namespace {

// Perturber states cached per evaluation time (chains are re-resolved when the
// time leaves their coverage).
struct BodyCache {
    const Propagator* p;
    std::vector<ChainView> chains;
    BodyState b[N_MASSIVE];
    double t = 1e300;
    int n;

    explicit BodyCache(const Propagator& pr, double t0) : p(&pr), chains(pr.chains(t0)), n(pr.n_bodies()) {}

    const BodyState* at(double tt) {
        if (tt == t) return b;
        const double et = tt * DAY_S;
        for (const auto& c : chains)
            for (int s = 0; s < c.n; ++s)
                if (et < c.seg[s].et0 || et > c.seg[s].et1) {
                    chains = p->chains(tt);
                    goto done;
                }
    done:
        load_bodies(chains.data(), p->ephemeris().buffer().data(), n, tt, b, p->force().relativity,
                    p->force().relativity_sources);
        if (const int self = p->force().self_belt)
            for (int i = 0; i < n; ++i)
                if (massive_naif_id(i) == 2000000 + self) b[i].mu = 0.0;
        t = tt;
        return b;
    }
};

Vec3 get3(const double* a, int i) { return {a[3 * i], a[3 * i + 1], a[3 * i + 2]}; }
void put3(double* a, int i, const Vec3& v) { a[3 * i] = v.x; a[3 * i + 1] = v.y; a[3 * i + 2] = v.z; }

struct Geo {
    Vec3 r, v;
};

Geo geocentric(const Trajectory& step, int particle, double t, const Ephemeris& eph) {
    double x[3], v[3];
    step.eval(t, x, v, 3 * particle, 3);
    Vec3 re, ve, ae;
    eph.state(399, t, re, ve, ae);
    return {Vec3(x[0], x[1], x[2]) - re, Vec3(v[0], v[1], v[2]) - ve};
}

// Record the downward crossing of the atmosphere interface (the impact) and the
// distance minimum inside [ta, tb] (integration order). The crossing can fall in
// an earlier step than the minimum. Returns true once an impactor has passed its
// minimum, so the caller stops watching it.
bool detect_approach(const Trajectory& step, int particle, double ta, double tb, const Geo& ga, const Geo& gb,
                     const Ephemeris& eph, double limit, RunResult& out) {
    const double dir = tb > ta ? 1.0 : -1.0;
    const double r_entry = (R_EARTH_KM + ATMOSPHERE_KM) / AU_KM;
    const double early = std::min(ta, tb);                       // ends of the step in physical time
    const double r_early = norm(dir > 0 ? ga.r : gb.r), r_late = norm(dir > 0 ? gb.r : ga.r);
    auto record_entry = [&](double outside, double inside) {
        for (int it = 0; it < 80 && std::fabs(inside - outside) > 1e-10; ++it) {
            const double mid = 0.5 * (outside + inside);
            if (norm(geocentric(step, particle, mid, eph).r) > r_entry) outside = mid;
            else inside = mid;
        }
        const Geo e = geocentric(step, particle, outside, eph);
        out.impacts.push_back({particle, outside, norm(e.r), e.r, e.v});
    };
    if (r_early > r_entry && r_late <= r_entry) record_entry(early, std::max(ta, tb));

    const double fa = dot(ga.r, ga.v) * dir, fb = dot(gb.r, gb.v) * dir;
    const double reach = norm(ga.r - gb.r);
    const double near = std::min(norm(ga.r), norm(gb.r)) - reach;
    if (!(fa < 0.0 && fb >= 0.0) || near > limit) return false;
    double lo = ta, hi = tb;
    for (int it = 0; it < 80 && std::fabs(hi - lo) > 1e-10; ++it) {
        const double mid = 0.5 * (lo + hi);
        const Geo g = geocentric(step, particle, mid, eph);
        if (dot(g.r, g.v) * dir < 0.0) lo = mid;
        else hi = mid;
    }
    const double tc = 0.5 * (lo + hi);
    const Geo g = geocentric(step, particle, tc, eph);
    const double d = norm(g.r);
    if (d > limit) return false;
    out.approaches.push_back({particle, tc, d, g.r, g.v});
    if (d >= r_entry) return false;
    if (r_early > r_entry && r_late > r_entry) record_entry(early, tc);   // in and out within one step
    return true;
}

std::vector<double> breakpoints(double t0, double t1, const std::vector<NonGrav>& ng, const RunOptions& opt) {
    const double dir = t1 >= t0 ? 1.0 : -1.0;
    std::vector<double> bp;
    auto add = [&](double t) {
        if ((t - t0) * dir > 0 && (t1 - t) * dir > 0) bp.push_back(t);
    };
    for (const auto& k : opt.impulses) add(k.t);
    for (const auto& n : ng)
        if (n.tractor != 0.0) { add(n.tractor_t0); add(n.tractor_t1); }
    bp.push_back(t1);
    std::sort(bp.begin(), bp.end(), [&](double a, double b) { return a * dir < b * dir; });
    return bp;
}

// Shared stepping loop. `particle_offset` is the index of the first asteroid
// in the state vector (non-zero in N-body mode).
void drive(Ias15& ig, double t0, double t1, int npart, int offset, const std::vector<NonGrav>& ng,
           const RunOptions& opt, const Ephemeris& eph, std::vector<char>& dead, RunResult& out) {
    const double dir = t1 >= t0 ? 1.0 : -1.0;
    for (size_t i = 1; i < opt.outputs.size(); ++i)
        if ((opt.outputs[i] - opt.outputs[i - 1]) * dir < 0)
            throw std::runtime_error("output times must be monotonic toward the end time");
    if (!opt.outputs.empty() && ((opt.outputs.front() - t0) * dir < -1e-9 || (t1 - opt.outputs.back()) * dir < -1e-9))
        throw std::runtime_error("output times outside [t0, t1]");

    const size_t nout = opt.outputs.size();
    out.states.assign(nout * npart * 6, 0.0);
    if (opt.variational) out.partials.assign(nout * 6 * N_PARTIALS, 0.0);
    size_t next = 0;

    auto emit = [&](const Trajectory& step, double tb) {
        while (next < nout && (tb - opt.outputs[next]) * dir >= -1e-9) {
            std::vector<double> x(step.n), v(step.n);
            step.eval(opt.outputs[next], x.data(), v.data());
            for (int p = 0; p < npart; ++p)
                for (int c = 0; c < 3; ++c) {
                    out.states[(next * npart + p) * 6 + c] = x[3 * (offset + p) + c];
                    out.states[(next * npart + p) * 6 + 3 + c] = v[3 * (offset + p) + c];
                }
            if (opt.variational)
                for (int k = 0; k < N_PARTIALS; ++k)
                    for (int c = 0; c < 3; ++c) {
                        out.partials[(next * 6 + c) * N_PARTIALS + k] = x[3 * (offset + 1 + k) + c];
                        out.partials[(next * 6 + 3 + c) * N_PARTIALS + k] = v[3 * (offset + 1 + k) + c];
                    }
            ++next;
        }
    };
    while (next < nout && std::fabs(opt.outputs[next] - t0) <= 1e-9) {
        for (int p = 0; p < npart; ++p)
            for (int c = 0; c < 3; ++c) {
                out.states[(next * npart + p) * 6 + c] = ig.x()[3 * (offset + p) + c];
                out.states[(next * npart + p) * 6 + 3 + c] = ig.v()[3 * (offset + p) + c];
            }
        if (opt.variational)
            for (int k = 0; k < 6; ++k) out.partials[(next * 6 + k) * N_PARTIALS + k] = 1.0;
        ++next;
    }

    const bool need_step = opt.keep_trajectory || nout > 0 || opt.detect;
    const std::vector<double> bp = breakpoints(t0, t1, ng, opt);
    size_t ib = 0;
    std::vector<Geo> prev(npart);
    auto apply_impulses = [&](double t) {
        for (const auto& k : opt.impulses) {
            if (std::fabs(k.t - t) > 1e-9) continue;
            std::vector<double> dv(ig.x().size(), 0.0);
            Vec3 rs, vs, as;
            eph.state(10, t, rs, vs, as);
            for (int p = 0; p < npart; ++p) {
                if (k.particle >= 0 && k.particle != p) continue;
                Vec3 d = k.dv;
                if (k.along_velocity != 0.0) d += k.along_velocity * unit(get3(ig.v().data(), offset + p) - vs);
                put3(dv.data(), offset + p, d);
            }
            ig.kick(dv.data());
        }
    };
    apply_impulses(t0);
    if (opt.detect) {
        Vec3 re, ve, ae;
        eph.state(399, t0, re, ve, ae);
        for (int p = 0; p < npart; ++p)
            prev[p] = {get3(ig.x().data(), offset + p) - re, get3(ig.v().data(), offset + p) - ve};
    }

    while (ib < bp.size()) {
        const double stop = bp[ib];
        const double ta = ig.t();
        Trajectory step;
        if (!ig.step(stop, need_step ? &step : nullptr)) {
            apply_impulses(stop);
            ++ib;
            continue;
        }
        const double tb = ig.t();
        if (need_step) emit(step, tb);
        if (opt.detect) {
            Vec3 re, ve, ae;
            eph.state(399, tb, re, ve, ae);
            for (int p = 0; p < npart; ++p) {
                if (dead[p]) continue;
                const Geo g = {get3(ig.x().data(), offset + p) - re, get3(ig.v().data(), offset + p) - ve};
                if (detect_approach(step, p, ta, tb, prev[p], g, eph, opt.ca_limit_au, out)) dead[p] = 1;
                prev[p] = g;
            }
        }
        if (opt.keep_trajectory) out.trajectory.append(step);
    }

    out.final_state.assign(npart * 6, 0.0);
    for (int p = 0; p < npart; ++p)
        for (int c = 0; c < 3; ++c) {
            out.final_state[p * 6 + c] = ig.x()[3 * (offset + p) + c];
            out.final_state[p * 6 + 3 + c] = ig.v()[3 * (offset + p) + c];
        }
    out.steps = ig.steps();
    out.rejected = ig.rejected();
    out.evals = ig.evals();
    out.min_dt = ig.min_dt();
}

// Energy watchdog for one asteroid. `bodies` returns the perturber states at t,
// `slot` is the asteroid's index in the integrator arrays.
template <class Bodies>
Watchdog make_watchdog(Bodies bodies, int n_bodies, int slot, double eps_w) {
    auto energy = [=](double t, const double* x, const double* v) {
        const BodyState* b = bodies(t, x, v);
        const Vec3 r = get3(x, slot);
        double e = 0.5 * norm2(get3(v, slot));
        for (int j = 0; j < n_bodies; ++j) e -= b[j].mu / norm(r - b[j].r);
        return e;
    };
    auto power = [=](double t, const double* x, const double* v, const double* a) {
        const BodyState* b = bodies(t, x, v);
        const Vec3 r = get3(x, slot), u = get3(v, slot);
        double p = dot(u, get3(a, slot));
        for (int j = 0; j < n_bodies; ++j) {
            const Vec3 d = r - b[j].r;
            const double s = norm(d);
            p += b[j].mu * dot(d, u - b[j].v) / (s * s * s);
        }
        return p;
    };
    auto floor = [=](double t, const double* x, const double* v) {
        const BodyState* b = bodies(t, x, v);
        const Vec3 r = get3(x, slot);
        // One tick of the time argument moves perturber j by |v_j| * tick.
        const double tick = std::nextafter(std::fabs(t), 1e300) - std::fabs(t);  // days
        double rate = 0.0, size = 0.5 * norm2(get3(v, slot));
        for (int j = 0; j < n_bodies; ++j) {
            const double s = norm(r - b[j].r);
            rate += b[j].mu * norm(b[j].v) / (s * s);
            size += b[j].mu / s;
        }
        return tick * rate + 8.0 * 2.220446049250313e-16 * size;
    };
    return Watchdog(energy, power, floor, eps_w);
}

void collect(const Watchdog& wd, RunResult& out) {
    out.watchdog_events = wd.events();
    out.watchdog_faults = wd.faults();
    out.watchdog_error = wd.relative_error();
    out.watchdog_worst = wd.worst_ratio();
}

}  // namespace

Vec3 Propagator::acceleration(double t, const Vec3& r, const Vec3& v, const NonGrav& ng) const {
    BodyCache cache(*this, t);
    return asteroid_accel(r, v, cache.at(t), cache.n, t, force_, ng);
}

RunResult Propagator::run(double t0, const std::vector<double>& state, const std::vector<NonGrav>& ng, double t1,
                          const RunOptions& opt) const {
    const int npart = static_cast<int>(state.size() / 6);
    if (npart < 1 || state.size() % 6 != 0) throw std::runtime_error("state must be n x 6");
    if (ng.size() != 1 && static_cast<int>(ng.size()) != npart)
        throw std::runtime_error("need one NonGrav or one per particle");
    if (opt.variational && npart != 1) throw std::runtime_error("variational mode takes a single particle");
    const int nsys = opt.variational ? 1 + N_PARTIALS : npart;

    std::vector<double> x(3 * nsys, 0.0), v(3 * nsys, 0.0);
    for (int p = 0; p < npart; ++p)
        for (int c = 0; c < 3; ++c) {
            x[3 * p + c] = state[6 * p + c];
            v[3 * p + c] = state[6 * p + 3 + c];
        }
    if (opt.variational)
        for (int k = 0; k < 3; ++k) {
            x[3 * (1 + k) + k] = 1.0;   // d r / d r0
            v[3 * (4 + k) + k] = 1.0;   // d v / d v0
        }

    BodyCache cache(*this, t0);
    std::vector<char> dead(npart, 0);
    auto force = [&](double t, const double* xx, const double* vv, double* aa) {
        const BodyState* b = cache.at(t);
        for (int p = 0; p < npart; ++p) {
            const NonGrav& g = ng.size() == 1 ? ng[0] : ng[p];
            put3(aa, p, dead[p] ? Vec3() : asteroid_accel(get3(xx, p), get3(vv, p), b, cache.n, t, force_, g));
        }
        if (opt.variational) {
            const Vec3 r = get3(xx, 0);
            const Vec3 rh = r - b[IDX_SUN].r, vh = get3(vv, 0) - b[IDX_SUN].v;
            const Vec3 T = cross(unit(cross(rh, vh)), unit(rh));
            const Vec3 dA2 = marsden_g(ng[0], norm(rh)) * T;
            for (int k = 0; k < N_PARTIALS; ++k) {
                const Vec3 dr = get3(xx, 1 + k), dv = get3(vv, 1 + k);
                Vec3 da = gravity_gradient(r, dr, b, cache.n);
                const double size = std::max(norm(dr), norm(dv));
                if (size > 0.0) {
                    const double h = 1e-7 / size;  // a 15 km nudge
                    const Vec3 v0 = get3(vv, 0);
                    da += (minor_accel(r + dr * h, v0 + dv * h, b, cache.n, t, force_, ng[0]) +
                           minor_accel(r - dr * h, v0 - dv * h, b, cache.n, t, force_, ng[0]) * -1.0) *
                          (0.5 / h);
                }
                if (k == 6) da += dA2;
                put3(aa, 1 + k, da);
            }
        }
    };

    Ias15Options io = ias_;
    if (opt.variational) io.n_error = 3;
    Ias15 ig(3 * nsys, force, io);
    ig.set_state(t0, x.data(), v.data());
    RunResult out;
    Watchdog wd;
    if (opt.watchdog) {
        auto bodies = [&cache](double t, const double*, const double*) { return cache.at(t); };
        wd = make_watchdog(bodies, cache.n, 0, opt.watchdog_eps);
        ig.set_watchdog(&wd);
    }
    drive(ig, t0, t1, npart, 0, ng, opt, *eph_, dead, out);
    collect(wd, out);
    return out;
}

RunResult Propagator::run_nbody(double t0, const std::vector<double>& state, const std::vector<NonGrav>& ng,
                                double t1, const RunOptions& opt) const {
    const int npart = static_cast<int>(state.size() / 6);
    const int nb = n_bodies();
    if (npart < 1 || state.size() % 6 != 0) throw std::runtime_error("state must be n x 6");
    if (ng.size() != 1 && static_cast<int>(ng.size()) != npart)
        throw std::runtime_error("need one NonGrav or one per particle");
    if (opt.variational) throw std::runtime_error("variational mode is not available in N-body mode");

    const int n = nb + npart;
    std::vector<double> x(3 * n), v(3 * n);
    for (int i = 0; i < nb; ++i) {
        Vec3 r, vv, a;
        eph_->state(massive_naif_id(i), t0, r, vv, a);
        put3(x.data(), i, r);
        put3(v.data(), i, vv);
    }
    for (int p = 0; p < npart; ++p)
        for (int c = 0; c < 3; ++c) {
            x[3 * (nb + p) + c] = state[6 * p + c];
            v[3 * (nb + p) + c] = state[6 * p + 3 + c];
        }

    std::vector<char> dead(npart, 0);
    BodyState b[N_MASSIVE];
    auto force = [&](double t, const double* xx, const double* vv, double* aa) {
        for (int i = 0; i < nb; ++i) {
            b[i].r = get3(xx, i);
            b[i].v = get3(vv, i);
            b[i].mu = massive_gm(i);
            b[i].a = Vec3();
            b[i].pot = 0.0;
        }
        for (int i = 0; i < nb; ++i)
            for (int j = i + 1; j < nb; ++j) {
                const Vec3 d = b[j].r - b[i].r;
                const double r2 = norm2(d), r = std::sqrt(r2);
                b[i].pot += b[j].mu / r;
                b[j].pot += b[i].mu / r;
                const Vec3 u = d / (r2 * r);
                b[i].a += b[j].mu * u;
                b[j].a -= b[i].mu * u;
            }
        // Zonal terms on the massive bodies, with the reaction on the source.
        Vec3 extra[N_MASSIVE];
        for (int i = 0; i < nb; ++i) {
            for (int src : {IDX_SUN, IDX_EARTH, IDX_JUPITER, IDX_SATURN}) {
                if (i == src) continue;
                Vec3 z;
                const Vec3 d = b[i].r - b[src].r;
                if (src == IDX_SUN && force_.j2_sun)
                    z = zonal_accel(d, pole_sun(), b[src].mu, R_SUN_KM / AU_KM, J2_SUN, 0.0);
                else if (src == IDX_EARTH && force_.j2_earth && norm(d) < 0.05)
                    z = zonal_accel(d, pole_earth(t), b[src].mu, R_EARTH_KM / AU_KM, J2_EARTH, 0.0);
                else if (src == IDX_JUPITER && force_.j2_jupiter && norm(d) < 0.1)
                    z = zonal_accel(d, pole_jupiter(t), b[src].mu, R_JUPITER_KM / AU_KM, J2_JUPITER, 0.0);
                else if (src == IDX_SATURN && force_.j2_saturn && norm(d) < 0.1)
                    z = zonal_accel(d, pole_saturn(t), b[src].mu, R_SATURN_KM / AU_KM, J2_SATURN, 0.0);
                extra[i] += z;
                extra[src] -= (b[i].mu / b[src].mu) * z;
            }
        }
        // One fixed-point pass: Newtonian a_j feeds the 1PN terms.
        for (int i = 0; i < nb; ++i) {
            const Vec3 a1 = eih_accel(b[i].r, b[i].v, b, nb, i, force_.relativity, b[i].pot,
                                      force_.relativity_sources) + extra[i];
            put3(aa, i, a1);
        }
        for (int p = 0; p < npart; ++p) {
            const NonGrav& g = ng.size() == 1 ? ng[0] : ng[p];
            const int i = nb + p;
            put3(aa, i, dead[p] ? Vec3() : asteroid_accel(get3(xx, i), get3(vv, i), b, nb, t, force_, g));
        }
    };

    Ias15 ig(3 * n, force, ias_);
    ig.set_state(t0, x.data(), v.data());
    RunResult out;
    Watchdog wd;
    BodyState seen[N_MASSIVE];
    if (opt.watchdog) {
        // Perturber states are the integrated ones.
        auto bodies = [&seen, nb](double, const double* xx, const double* vv) {
            for (int i = 0; i < nb; ++i) {
                seen[i].r = get3(xx, i);
                seen[i].v = get3(vv, i);
                seen[i].mu = massive_gm(i);
            }
            return static_cast<const BodyState*>(seen);
        };
        wd = make_watchdog(bodies, nb, nb, opt.watchdog_eps);
        ig.set_watchdog(&wd);
    }
    drive(ig, t0, t1, npart, nb, ng, opt, *eph_, dead, out);
    collect(wd, out);
    return out;
}

BPlane opik_bplane(const Vec3& r, const Vec3& v, const Vec3& v_earth_helio) {
    BPlane bp{};
    const double mu = GM_EARTH;
    const Vec3 h = cross(r, v);
    const double v2 = norm2(v), dist = norm(r);
    const Vec3 evec = cross(v, h) / mu - r / dist;
    const double e = norm(evec);
    const double vinf2 = v2 - 2.0 * mu / dist;
    bp.hyperbolic = e > 1.0 && vinf2 > 0.0;
    if (!bp.hyperbolic) return bp;
    const Vec3 P = evec / e;
    const Vec3 H = unit(h);
    const Vec3 Q = cross(H, P);
    const Vec3 S = (1.0 / e) * P + std::sqrt(1.0 - 1.0 / (e * e)) * Q;  // incoming asymptote
    bp.v_inf = std::sqrt(vinf2);
    bp.b = norm(h) / bp.v_inf;
    const Vec3 B = bp.b * cross(S, H);
    // Opik frame: zeta opposes the Earth's velocity projected on the b-plane.
    const Vec3 vproj = v_earth_helio - dot(v_earth_helio, S) * S;
    const Vec3 zeta = -unit(vproj);
    const Vec3 xi = cross(S, zeta);
    bp.xi = dot(B, xi);
    bp.zeta = dot(B, zeta);
    const double rc = (R_EARTH_KM + ATMOSPHERE_KM) / AU_KM;
    bp.b_capture = rc * std::sqrt(1.0 + 2.0 * mu / (rc * vinf2));
    bp.s_hat = S;
    bp.xi_hat = xi;
    bp.zeta_hat = zeta;
    return bp;
}

}  // namespace nea
