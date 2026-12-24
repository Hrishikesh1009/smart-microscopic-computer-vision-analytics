// Multi-core LOV propagation (the CUDA twin is bplane_keyholes.cu).
#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "nea/keyholes.hpp"

namespace nea {

std::vector<CloneResult> propagate_lov(const Propagator& prop, const NonGrav& ng, const LovSpec& spec,
                                       const std::vector<double>& sigmas) {
    if (spec.state.size() != 6 || spec.direction.size() != 7) throw std::runtime_error("bad LOV specification");
    if (!(spec.encounter_hi > spec.encounter_lo) || spec.encounter_lo < spec.epoch)
        throw std::runtime_error("encounter window must follow the epoch");
    const long n = static_cast<long>(sigmas.size());
    const long batch = std::max(1, spec.batch);
    std::vector<CloneResult> out(n);
    std::exception_ptr error;
#ifdef _OPENMP
    const int threads = spec.threads > 0 ? spec.threads : omp_get_max_threads();
#endif

#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (long start = 0; start < n; start += batch) {
        try {
            const long m = std::min(batch, n - start);
            std::vector<double> x(6 * m);
            std::vector<NonGrav> g(m, ng);
            for (long i = 0; i < m; ++i) {
                const double s = sigmas[start + i];
                for (int k = 0; k < 6; ++k) x[6 * i + k] = spec.state[k] + s * spec.direction[k];
                g[i].A2 = ng.A2 + s * spec.direction[6];
                out[start + i].sigma = s;
            }
            RunOptions o;
            o.ca_limit_au = 0.05;
            const RunResult first = prop.run(spec.epoch, x, g, spec.encounter_hi, o);

            std::vector<char> hit(m, 0);
            for (const auto& e : first.approaches) {
                if (e.t < spec.encounter_lo) continue;
                CloneResult& c = out[start + e.particle];
                if (c.encountered && e.dist_au >= c.ca_dist) continue;
                Vec3 re, ve, ae, rs, vs, as;
                prop.ephemeris().state(399, e.t, re, ve, ae);
                prop.ephemeris().state(10, e.t, rs, vs, as);
                const BPlane bp = opik_bplane(e.r, e.v, ve - vs);
                c.encountered = true;
                c.t_ca = e.t;
                c.ca_dist = e.dist_au;
                c.xi = bp.xi;
                c.zeta = bp.zeta;
                c.b = bp.b;
                c.b_capture = bp.b_capture;
                c.v_inf = bp.v_inf;
            }
            for (const auto& e : first.impacts) {
                out[start + e.particle].impact_first = true;
                hit[e.particle] = 1;
            }

            // Post-encounter osculating heliocentric orbit.
            Vec3 rs, vs, as;
            prop.ephemeris().state(10, spec.encounter_hi, rs, vs, as);
            for (long i = 0; i < m; ++i) {
                const double* f = &first.final_state[6 * i];
                const Vec3 r = Vec3(f[0], f[1], f[2]) - rs, v = Vec3(f[3], f[4], f[5]) - vs;
                const double a = 1.0 / (2.0 / norm(r) - norm2(v) / GM_SUN);
                out[start + i].a_post = a;
                out[start + i].period_post_yr = a > 0 ? std::pow(a, 1.5) * 2.0 * PI / std::sqrt(GM_SUN) / 365.25 : 0;
            }

            if (spec.t_end > spec.encounter_hi) {
                std::vector<double> xs;
                std::vector<NonGrav> gs;
                std::vector<long> id;
                for (long i = 0; i < m; ++i) {
                    if (hit[i]) continue;
                    xs.insert(xs.end(), first.final_state.begin() + 6 * i, first.final_state.begin() + 6 * i + 6);
                    gs.push_back(g[i]);
                    id.push_back(start + i);
                }
                if (!id.empty()) {
                    RunOptions later;
                    later.ca_limit_au = spec.later_limit_au;
                    const RunResult second = prop.run(spec.encounter_hi, xs, gs, spec.t_end, later);
                    for (const auto& e : second.approaches) {
                        CloneResult& c = out[id[e.particle]];
                        if (e.dist_au < c.later_dist) {
                            c.later_dist = e.dist_au;
                            c.later_t = e.t;
                        }
                    }
                    for (const auto& e : second.impacts) {
                        CloneResult& c = out[id[e.particle]];
                        c.impact_later = true;
                        c.later_dist = e.dist_au;
                        c.later_t = e.t;
                    }
                }
            }
        } catch (...) {
#pragma omp critical
            if (!error) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
    return out;
}

}  // namespace nea
