// CUDA Line-of-Variations propagator. Each thread integrates one virtual
// asteroid with IAS15, using the same ephemeris, force and integrator code as
// the CPU path (nea/forces.hpp, nea/ias15_core.hpp).
//
// Requires every perturber to be covered by a single SPK segment over the run.
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "nea/cuda_launch.hpp"
#include "nea/keyholes.hpp"

namespace nea {

namespace {

struct GpuParams {
    double epoch, encounter_lo, encounter_hi, t_end, eps, dt0, later_limit;
    int n_bodies;
    ForceConfig force;
    NonGrav ng;
    int criterion;
};

struct GpuOut {
    int encountered, impact_first, impact_later, failed;
    double t_ca, ca_dist, r[3], v[3];
    double post[6];
    double later_dist, later_t;
};

struct DeviceForce {
    const ChainView* chains;
    const double* buf;
    const GpuParams* p;
    const NonGrav* ng;
    __device__ void operator()(double t, const double* x, const double* v, double* a) const {
        BodyState b[N_MASSIVE];
        load_bodies(chains, buf, p->n_bodies, t, b, p->force.relativity, p->force.relativity_sources);
        const Vec3 acc = asteroid_accel(Vec3(x[0], x[1], x[2]), Vec3(v[0], v[1], v[2]), b, p->n_bodies, t,
                                        p->force, *ng);
        a[0] = acc.x; a[1] = acc.y; a[2] = acc.z;
    }
};

__device__ void earth_relative(const ChainView* chains, const double* buf, double t, const double* x,
                               const double* v, Vec3& r, Vec3& w) {
    Vec3 re, ve, ae;
    chain_state(chains[IDX_EARTH], buf, t, re, ve, ae);
    r = Vec3(x[0], x[1], x[2]) - re;
    w = Vec3(v[0], v[1], v[2]) - ve;
}

__global__ void lov_kernel(const ChainView* chains, const double* buf, const double* states, const double* a2,
                           GpuOut* out, int n, GpuParams p) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    NonGrav ng = p.ng;
    ng.A2 = a2[id];

    double x0[3], v0[3], a0[3], csx[3] = {0, 0, 0}, csv[3] = {0, 0, 0}, x[3], v[3], a[3];
    double b[21], g[21], e[21], br[21], er[21], csb[21];
    for (int i = 0; i < 21; ++i) b[i] = g[i] = e[i] = br[i] = er[i] = 0.0;
    for (int i = 0; i < 3; ++i) { x0[i] = states[6 * id + i]; v0[i] = states[6 * id + 3 + i]; }
    ias15::Work w{3, x0, v0, a0, csx, csv, x, v, a, b, g, e, br, er, csb};
    const ias15::Basis basis;
    const DeviceForce force{chains, buf, &p, &ng};

    GpuOut o = {};
    o.ca_dist = 1e9;
    o.later_dist = 1e9;
    const double r_entry = (R_EARTH_KM + ATMOSPHERE_KM) / AU_KM;
    const double r_later = p.later_limit;

    double t = p.epoch, dt = p.dt0, dt_done = 0.0, dt_prev = 0.0;
    Vec3 pr, pw;
    earth_relative(chains, buf, t, x0, v0, pr, pw);
    const double stops[2] = {p.encounter_hi, p.t_end};
    for (int phase = 0; phase < 2; ++phase) {
        const double stop = stops[phase];
        long guard = 0;
        while (stop - t > 1e-9 && !o.impact_first && !o.impact_later) {
            if (++guard > 2000000) { o.failed = 1; break; }
            force(t, x0, v0, a0);
            double h = dt;
            const bool clipped = h >= stop - t;
            if (clipped) h = stop - t;
            if (dt_done != 0.0 && h != dt_prev) { ias15::predict(w, h / dt_done); dt_prev = h; }
            DeviceForce f = force;
            ias15::solve(w, basis, f, t, h);
            double next = ias15::next_dt(w, h, p.eps, p.criterion, 3);
            if (next < 1e-7) next = 1e-7;
            if (next / h < 0.25 && h > 1e-7) {
                dt = next;
                if (dt_done == 0.0) for (int i = 0; i < 21; ++i) b[i] = 0.0;
                continue;
            }
            if (next > 4.0 * h) next = 4.0 * h;

            // Keep the step's start for dense output, then advance.
            double sx[3], sv[3], sa[3], sb[21];
            for (int i = 0; i < 3; ++i) { sx[i] = x0[i]; sv[i] = v0[i]; sa[i] = a0[i]; }
            for (int i = 0; i < 21; ++i) sb[i] = b[i];
            ias15::advance(w, h);
            const double ta = t, tb = clipped ? stop : t + h;
            t = tb;

            Vec3 r, rv;
            earth_relative(chains, buf, tb, x0, v0, r, rv);
            const double reach = norm(r - pr);
            const double limit = phase == 0 ? 0.05 : r_later;
            if (dot(pr, pw) < 0.0 && dot(r, rv) >= 0.0 && (norm(r) < norm(pr) ? norm(r) : norm(pr)) - reach < limit) {
                double lo = ta, hi = tb;
                Vec3 cr, cv;
                for (int it = 0; it < 60; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    double mx[3], mv[3];
                    ias15::interpolate(3, sx, sv, sa, sb, h, (mid - ta) / h, mx, mv);
                    earth_relative(chains, buf, mid, mx, mv, cr, cv);
                    if (dot(cr, cv) < 0.0) lo = mid; else hi = mid;
                }
                const double tc = 0.5 * (lo + hi), d = norm(cr);
                if (d < limit) {
                    if (phase == 0 && tc >= p.encounter_lo && d < o.ca_dist) {
                        o.encountered = 1;
                        o.t_ca = tc;
                        o.ca_dist = d;
                        for (int i = 0; i < 3; ++i) { o.r[i] = cr[i]; o.v[i] = cv[i]; }
                        if (d < r_entry) o.impact_first = 1;
                    } else if (phase == 1 && d < o.later_dist) {
                        o.later_dist = d;
                        o.later_t = tc;
                        if (d < r_entry) o.impact_later = 1;
                    }
                }
            }
            pr = r;
            pw = rv;
            for (int i = 0; i < 21; ++i) { br[i] = b[i]; er[i] = e[i]; }
            dt_done = h;
            dt = clipped ? (next > dt ? next : dt) : next;
            ias15::predict(w, dt / dt_done);
            dt_prev = dt;
        }
        if (phase == 0)
            for (int i = 0; i < 3; ++i) { o.post[i] = x0[i]; o.post[3 + i] = v0[i]; }
    }
    out[id] = o;
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T>
T* upload(const T* src, size_t n) {
    T* d = nullptr;
    check(cudaMalloc(&d, n * sizeof(T)), "cudaMalloc");
    check(cudaMemcpy(d, src, n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
    return d;
}

}  // namespace

std::vector<CloneResult> propagate_lov_cuda(const Propagator& prop, const NonGrav& ng, const LovSpec& spec,
                                            const std::vector<double>& sigmas) {
    const int n = static_cast<int>(sigmas.size());
    if (n == 0) return {};
    const std::vector<ChainView> chains = prop.chains(spec.epoch);
    const double t_last = std::max(spec.t_end, spec.encounter_hi);
    for (const auto& c : chains)
        for (int s = 0; s < c.n; ++s)
            if (t_last * DAY_S > c.seg[s].et1)
                throw std::runtime_error("GPU LOV: span crosses an SPK segment boundary");

    std::vector<double> states(6 * static_cast<size_t>(n)), a2(n);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < 6; ++k) states[6 * i + k] = spec.state[k] + sigmas[i] * spec.direction[k];
        a2[i] = ng.A2 + sigmas[i] * spec.direction[6];
    }
    GpuParams p{spec.epoch,    spec.encounter_lo,       spec.encounter_hi,   t_last,
                prop.ias().epsilon, prop.ias().dt_initial, spec.later_limit_au, prop.n_bodies(),
                prop.force(),  ng,                      prop.ias().criterion};

    ChainView* d_chains = upload(chains.data(), chains.size());
    double* d_buf = upload(prop.ephemeris().buffer().data(), prop.ephemeris().buffer().size());
    double* d_states = upload(states.data(), states.size());
    double* d_a2 = upload(a2.data(), a2.size());
    GpuOut* d_out = nullptr;
    check(cudaMalloc(&d_out, n * sizeof(GpuOut)), "cudaMalloc");

    // The kernel keeps perturber states and IAS15 storage on the stack.
    check(cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024), "stack size");
    const int block = 64;
    NEA_LAUNCH(lov_kernel, (n + block - 1) / block, block, d_chains, d_buf, d_states, d_a2, d_out, n, p);
    check(cudaGetLastError(), "lov_kernel launch");
    check(cudaDeviceSynchronize(), "lov_kernel");

    std::vector<GpuOut> raw(n);
    check(cudaMemcpy(raw.data(), d_out, n * sizeof(GpuOut), cudaMemcpyDeviceToHost), "download");
    cudaFree(d_chains); cudaFree(d_buf); cudaFree(d_states); cudaFree(d_a2); cudaFree(d_out);

    Vec3 rs, vs, as;
    prop.ephemeris().state(10, spec.encounter_hi, rs, vs, as);
    std::vector<CloneResult> out(n);
    for (int i = 0; i < n; ++i) {
        const GpuOut& g = raw[i];
        if (g.failed) throw std::runtime_error("GPU LOV: step limit exceeded");
        CloneResult& c = out[i];
        c.sigma = sigmas[i];
        c.encountered = g.encountered;
        c.impact_first = g.impact_first;
        c.impact_later = g.impact_later;
        c.later_dist = g.later_dist;
        c.later_t = g.later_t;
        const Vec3 r = Vec3(g.post[0], g.post[1], g.post[2]) - rs, v = Vec3(g.post[3], g.post[4], g.post[5]) - vs;
        c.a_post = 1.0 / (2.0 / norm(r) - norm2(v) / GM_SUN);
        c.period_post_yr = c.a_post > 0 ? std::pow(c.a_post, 1.5) * 2.0 * PI / std::sqrt(GM_SUN) / 365.25 : 0;
        if (!g.encountered) continue;
        Vec3 re, ve, ae, rs2, vs2, as2;
        prop.ephemeris().state(399, g.t_ca, re, ve, ae);
        prop.ephemeris().state(10, g.t_ca, rs2, vs2, as2);
        const BPlane bp = opik_bplane(Vec3(g.r[0], g.r[1], g.r[2]), Vec3(g.v[0], g.v[1], g.v[2]), ve - vs2);
        c.t_ca = g.t_ca;
        c.ca_dist = g.ca_dist;
        c.xi = bp.xi;
        c.zeta = bp.zeta;
        c.b = bp.b;
        c.b_capture = bp.b_capture;
        c.v_inf = bp.v_inf;
    }
    return out;
}

}  // namespace nea
