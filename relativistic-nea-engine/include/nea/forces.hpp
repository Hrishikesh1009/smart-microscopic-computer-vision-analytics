#pragma once
// Force model. All kernels are header-only so that the CPU propagator and the
// CUDA Monte Carlo kernels run exactly the same physics.
#include "nea/constants.hpp"
#include "nea/ephemeris.hpp"
#include "nea/vec3.hpp"

namespace nea {

struct ForceConfig {
    bool relativity = true;          // 1PN Einstein-Infeld-Hoffmann
    int relativity_sources = 27;     // leading perturbers in the 1PN sums (1 = Sun, 11 = through Pluto)
    bool j2_sun = true;
    bool j2_earth = true;
    bool j4_earth = false;           // JPL's small-body solutions use J2 only
    bool j2_jupiter = true;
    bool j2_saturn = true;
    bool belt = true;                // 16 main-belt perturbers
    int self_belt = 0;               // number of a belt asteroid being integrated: it must not pull itself
    double earth_oblate_limit_au = 1.0;   // Horizons EOBL_LIM
    double j4_limit_au = 0.02;            // J4 only during close flybys
};

// Non-gravitational model: Marsden A1/A2/A3 with g(r), plus cannonball SRP and
// an optional thermophysical (Yarkovsky) Fourier surrogate in the RTN frame.
constexpr int NG_HARM = 6;
struct NonGrav {
    double A1 = 0.0, A2 = 0.0, A3 = 0.0;                        // au/day^2
    double r0 = 1.0, m = 2.0, n = 5.093, k = 0.0, aln = 1.0;    // Horizons defaults for NEAs
    double amrat_cr = 0.0;                                      // C_R * A/m, m^2/kg
    // Surrogate: a_RTN(nu, r) = (1 au / r)^sur_power *
    //            [c0 + sum_k ck cos(k nu) + sk sin(k nu)]
    bool surrogate = false;
    double sur_power = 2.0;
    double sur[3][2 * NG_HARM + 1] = {};
    // Gravity tractor: constant along-velocity acceleration in a time window.
    double tractor = 0.0, tractor_t0 = 0.0, tractor_t1 = 0.0;
    // Comets: g(r) is evaluated at the distance the object had `dt` days earlier
    // (Yeomans & Chodas 1989; JPL's DT), by two-body motion about the Sun.
    double dt = 0.0;
};

// Zonal harmonics of a body with unit pole p; d = particle - body (au).
NEA_HD inline Vec3 zonal_accel(const Vec3& d, const Vec3& p, double mu, double R_au, double J2, double J4) {
    const double r2 = norm2(d), r = std::sqrt(r2);
    const Vec3 rh = d / r;
    const double s = dot(rh, p);
    Vec3 acc = (-1.5 * mu * J2 * R_au * R_au / (r2 * r2)) * ((1.0 - 5.0 * s * s) * rh + (2.0 * s) * p);
    if (J4 != 0.0) {
        const double s2 = s * s;
        const double dP4 = (140.0 * s2 * s - 60.0 * s) / 8.0;
        const double f = (315.0 * s2 * s2 - 210.0 * s2 + 15.0) / 8.0;  // s P4' + 5 P4
        const double R4 = R_au * R_au * R_au * R_au;
        acc += (-mu * J4 * R4 / (r2 * r2 * r2)) * (dP4 * p - f * rh);
    }
    return acc;
}

// 1PN EIH acceleration (beta = gamma = 1) of a particle at (r, v).
// `skip` excludes one body (used when the particle is itself in the list).
// The Newtonian term is included.
NEA_HD inline Vec3 eih_accel(const Vec3& r, const Vec3& v, const BodyState* b, int n, int skip, bool relativity,
                             double pot_i, int sources) {
    const double ic2 = 1.0 / (C_AUD * C_AUD);
    const double v2 = norm2(v);
    Vec3 newt_sum, rel_sum;
    for (int j = 0; j < n; ++j) {
        if (j == skip || b[j].mu == 0.0) continue;
        const Vec3 d = b[j].r - r;
        const double d2 = norm2(d), dist = std::sqrt(d2);
        const double inv3 = 1.0 / (d2 * dist);
        const Vec3 gn = (b[j].mu * inv3) * d;
        newt_sum += gn;
        if (!relativity || j >= sources) continue;
        const double rv = dot(d, b[j].v) / dist;
        const double factor = ic2 * (-4.0 * pot_i - b[j].pot + v2 + 2.0 * norm2(b[j].v) - 4.0 * dot(v, b[j].v) -
                                     1.5 * rv * rv + 0.5 * dot(d, b[j].a));
        rel_sum += factor * gn;
        const double proj = -dot(d, 4.0 * v - 3.0 * b[j].v);  // (r_i - r_j).(4 v_i - 3 v_j)
        rel_sum += (ic2 * b[j].mu * inv3 * proj) * (v - b[j].v);
        rel_sum += (3.5 * ic2 * b[j].mu / dist) * b[j].a;
    }
    return newt_sum + rel_sum;
}

NEA_HD inline double potential_at(const Vec3& r, const BodyState* b, int n, int skip) {
    double u = 0.0;
    for (int k = 0; k < n; ++k)
        if (k != skip && b[k].mu != 0.0) u += b[k].mu / norm(b[k].r - r);
    return u;
}

NEA_HD inline double marsden_g(const NonGrav& ng, double r) {
    const double x = r / ng.r0;
    double g = ng.aln * std::pow(x, -ng.m);
    if (ng.k != 0.0) g *= std::pow(1.0 + std::pow(x, ng.n), -ng.k);
    return g;
}

// Solar radiation pressure for a cannonball: directed AWAY from the Sun.
NEA_HD inline Vec3 srp_accel(const Vec3& r_helio, double amrat_cr) {
    const double r = norm(r_helio);
    const double p = SOLAR_CONSTANT / (CLIGHT_KM_S * 1000.0);        // N/m^2 at 1 au
    const double to_aud2 = DAY_S * DAY_S / (AU_KM * 1000.0);
    return (amrat_cr * p * to_aud2 / (r * r)) * (r_helio / r);
}

// Heliocentric distance `dt` days after the state (rh, vh), two-body motion in
// universal variables (valid for elliptic and hyperbolic orbits).
NEA_HD inline double kepler_distance(const Vec3& rh, const Vec3& vh, double dt) {
    const double r0 = norm(rh), sq = std::sqrt(GM_SUN);
    const double sigma = dot(rh, vh) / sq, alpha = 2.0 / r0 - norm2(vh) / GM_SUN;
    double chi = sq * dt / r0, r = r0;
    for (int i = 0; i < 40; ++i) {
        const double z = alpha * chi * chi;
        double c, s;
        if (z > 1e-4) {
            const double q = std::sqrt(z);
            c = (1.0 - std::cos(q)) / z;
            s = (q - std::sin(q)) / (q * z);
        } else if (z < -1e-4) {
            const double q = std::sqrt(-z);
            c = (std::cosh(q) - 1.0) / -z;
            s = (std::sinh(q) - q) / (q * -z);
        } else {
            c = 0.5 - z / 24.0 + z * z / 720.0;
            s = 1.0 / 6.0 - z / 120.0 + z * z / 5040.0;
        }
        const double f = sigma * chi * chi * c + (1.0 - alpha * r0) * chi * chi * chi * s + r0 * chi - sq * dt;
        r = sigma * chi * (1.0 - z * s) + (1.0 - alpha * r0) * chi * chi * c + r0;
        const double step = f / r;
        chi -= step;
        if (std::fabs(step) < 1e-12 * (1.0 + std::fabs(chi))) break;
    }
    return r;
}

// Heliocentric non-gravitational acceleration (au/day^2).
NEA_HD inline Vec3 nongrav_accel(const NonGrav& ng, const Vec3& rh, const Vec3& vh, double t) {
    Vec3 acc;
    const double r = norm(rh);
    const Vec3 R = rh / r;
    const Vec3 N = unit(cross(rh, vh));
    const Vec3 T = cross(N, R);
    if (ng.A1 != 0.0 || ng.A2 != 0.0 || ng.A3 != 0.0)
        acc += marsden_g(ng, ng.dt != 0.0 ? kepler_distance(rh, vh, -ng.dt) : r) * (ng.A1 * R + ng.A2 * T + ng.A3 * N);
    if (ng.amrat_cr != 0.0) acc += srp_accel(rh, ng.amrat_cr);
    if (ng.surrogate) {
        const Vec3 e = cross(vh, cross(rh, vh)) / GM_SUN - R;
        const double em = norm(e);
        const Vec3 P = em > 1e-12 ? e / em : R;
        const double nu = std::atan2(dot(cross(P, R), N), dot(P, R));
        double comp[3];
        for (int c = 0; c < 3; ++c) {
            comp[c] = ng.sur[c][0];
            for (int k = 1; k <= NG_HARM; ++k)
                comp[c] += ng.sur[c][2 * k - 1] * std::cos(k * nu) + ng.sur[c][2 * k] * std::sin(k * nu);
        }
        acc += std::pow(1.0 / r, ng.sur_power) * (comp[0] * R + comp[1] * T + comp[2] * N);
    }
    if (ng.tractor != 0.0 && t >= ng.tractor_t0 && t <= ng.tractor_t1) acc += ng.tractor * unit(vh);
    return acc;
}

// ---------------------------------------------------------------------------
// Perturber table: fixed ordering used by CPU and GPU.
// ---------------------------------------------------------------------------
enum { IDX_SUN = 0, IDX_MERCURY, IDX_VENUS, IDX_EARTH, IDX_MOON, IDX_MARS, IDX_JUPITER, IDX_SATURN, IDX_URANUS,
       IDX_NEPTUNE, IDX_PLUTO, IDX_BELT0 };
constexpr int N_PLANETARY = IDX_BELT0;
constexpr int N_MASSIVE = N_PLANETARY + N_BELT;

NEA_HD inline int massive_naif_id(int i) {
    const int planets[N_PLANETARY] = {10, 199, 299, 399, 301, 4, 5, 6, 7, 8, 9};
    const int belt[N_BELT] = NEA_BELT_NUMBERS;  // local copy: usable in device code
    return i < N_PLANETARY ? planets[i] : 2000000 + belt[i - N_PLANETARY];
}
NEA_HD inline double massive_gm(int i) {
    const double gm[N_PLANETARY] = {GM_SUN,    GM_MERCURY, GM_VENUS,  GM_EARTH,   GM_MOON,  GM_MARS,
                                    GM_JUPITER, GM_SATURN,  GM_URANUS, GM_NEPTUNE, GM_PLUTO};
    const double belt[N_BELT] = NEA_BELT_GMS;
    return i < N_PLANETARY ? gm[i] : belt[i - N_PLANETARY];
}

// Evaluate all perturbers from their ephemeris chains at time t.
NEA_HD inline void load_bodies(const ChainView* chains, const double* buf, int n, double t, BodyState* b,
                               bool relativity, int sources) {
    for (int i = 0; i < n; ++i) {
        chain_state(chains[i], buf, t, b[i].r, b[i].v, b[i].a);
        b[i].mu = massive_gm(i);
        b[i].pot = 0.0;
    }
    if (!relativity) return;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            const double inv = 1.0 / norm(b[i].r - b[j].r);
            if (j < sources) b[i].pot += b[j].mu * inv;
            if (i < sources) b[j].pot += b[i].mu * inv;
        }
}

// Zonal-harmonic contributions of Sun/Earth/Jupiter/Saturn on a particle.
NEA_HD inline Vec3 harmonics_accel(const Vec3& r, const BodyState* b, int n, double t, const ForceConfig& cfg) {
    Vec3 acc;
    if (cfg.j2_sun)
        acc += zonal_accel(r - b[IDX_SUN].r, pole_sun(), b[IDX_SUN].mu, R_SUN_KM / AU_KM, J2_SUN, 0.0);
    if ((cfg.j2_earth || cfg.j4_earth) && IDX_EARTH < n) {
        const Vec3 d = r - b[IDX_EARTH].r;
        const double dist = norm(d);
        if (dist < cfg.earth_oblate_limit_au) {
            const double j4 = (cfg.j4_earth && dist < cfg.j4_limit_au) ? J4_EARTH : 0.0;
            acc += zonal_accel(d, pole_earth(t), b[IDX_EARTH].mu, R_EARTH_KM / AU_KM, cfg.j2_earth ? J2_EARTH : 0.0, j4);
        }
    }
    if (cfg.j2_jupiter && IDX_JUPITER < n)
        acc += zonal_accel(r - b[IDX_JUPITER].r, pole_jupiter(t), b[IDX_JUPITER].mu, R_JUPITER_KM / AU_KM,
                           J2_JUPITER, 0.0);
    if (cfg.j2_saturn && IDX_SATURN < n)
        acc += zonal_accel(r - b[IDX_SATURN].r, pole_saturn(t), b[IDX_SATURN].mu, R_SATURN_KM / AU_KM, J2_SATURN, 0.0);
    return acc;
}

// Full acceleration of a massless asteroid given the perturber states.
NEA_HD inline Vec3 asteroid_accel(const Vec3& r, const Vec3& v, const BodyState* b, int n, double t,
                                  const ForceConfig& cfg, const NonGrav& ng) {
    const int src = cfg.relativity_sources < n ? cfg.relativity_sources : n;
    const double pot = cfg.relativity ? potential_at(r, b, src, -1) : 0.0;
    Vec3 acc = eih_accel(r, v, b, n, -1, cfg.relativity, pot, src);
    acc += harmonics_accel(r, b, n, t, cfg);
    acc += nongrav_accel(ng, r - b[IDX_SUN].r, v - b[IDX_SUN].v, t);
    return acc;
}

// The velocity-dependent and weak terms that gravity_gradient() leaves out: the
// Sun's 1PN acceleration, oblateness and the non-gravitational force. The
// variational equations difference this along each displacement. Without it the
// partials are wrong by parts in 10^4 over a decade, enough to fake information
// about a nearly degenerate parameter.
NEA_HD inline Vec3 minor_accel(const Vec3& r, const Vec3& v, const BodyState* b, int n, double t,
                               const ForceConfig& cfg, const NonGrav& ng) {
    Vec3 acc = harmonics_accel(r, b, n, t, cfg);
    acc += nongrav_accel(ng, r - b[IDX_SUN].r, v - b[IDX_SUN].v, t);
    if (cfg.relativity) {
        const BodyState* sun = b + IDX_SUN;
        acc += eih_accel(r, v, sun, 1, -1, true, potential_at(r, sun, 1, -1), 1);
        acc += eih_accel(r, v, sun, 1, -1, false, 0.0, 1) * -1.0;
    }
    return acc;
}

// Newtonian gravity gradient da/dr applied to a displacement (variational eqs).
NEA_HD inline Vec3 gravity_gradient(const Vec3& r, const Vec3& dr, const BodyState* b, int n) {
    Vec3 out;
    for (int j = 0; j < n; ++j) {
        if (b[j].mu == 0.0) continue;
        const Vec3 d = r - b[j].r;
        const double d2 = norm2(d), dist = std::sqrt(d2);
        out += (b[j].mu / (d2 * dist)) * ((3.0 * dot(d, dr) / d2) * d - dr);
    }
    return out;
}

}  // namespace nea
