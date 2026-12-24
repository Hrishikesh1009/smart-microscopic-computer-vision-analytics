#pragma once
// Line-of-Variations Monte Carlo through an Earth encounter, Opik b-plane
// projection and later-return (keyhole) detection.
#include <vector>

#include "nea/propagator.hpp"

namespace nea {

struct CloneResult {
    double sigma = 0;
    bool encountered = false, impact_first = false, impact_later = false;
    double t_ca = 0, ca_dist = 0;       // days, au
    double xi = 0, zeta = 0, b = 0, b_capture = 0, v_inf = 0;
    double a_post = 0, period_post_yr = 0;
    double later_dist = 1e9, later_t = 0;  // closest later approach
};

struct LovSpec {
    double epoch = 0;
    std::vector<double> state;       // 6, nominal
    std::vector<double> direction;   // 7: d(r, v, A2) per unit sigma
    double encounter_lo = 0, encounter_hi = 0;  // window of the first approach
    double t_end = 0;                // propagate past the encounter until here
    double later_limit_au = 0.05;    // record later approaches inside this
    int batch = 16;                  // clones sharing one integrator
    int threads = 0;                 // 0 = OpenMP default
};

std::vector<CloneResult> propagate_lov(const Propagator& prop, const NonGrav& ng, const LovSpec& spec,
                                       const std::vector<double>& sigmas);

#ifdef NEA_WITH_CUDA
// Same physics on the GPU: one thread per virtual asteroid, IAS15.
std::vector<CloneResult> propagate_lov_cuda(const Propagator& prop, const NonGrav& ng, const LovSpec& spec,
                                            const std::vector<double>& sigmas);
#endif

}  // namespace nea
