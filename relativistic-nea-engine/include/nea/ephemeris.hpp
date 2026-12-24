#pragma once
// JPL SPK (DAF) reader and Chebyshev evaluator. The evaluator is shared with
// the CUDA kernels, which receive the same flat coefficient buffer.
#include <array>
#include <string>
#include <vector>

#include "nea/constants.hpp"
#include "nea/vec3.hpp"

namespace nea {

// One SPK type 2/3 segment, pointing into a flat coefficient buffer.
struct SegView {
    double et0, et1;   // coverage, seconds past J2000 TDB
    double init;       // start of first record
    double intlen;     // record length in seconds
    long offset;       // first double of the segment in the buffer
    int rsize;         // doubles per record
    int nrec;
    int ncoef;         // Chebyshev coefficients per component
};

// State (km, km/s, km/s^2) of a segment's target relative to its centre.
NEA_HD inline void seg_state(const SegView& s, const double* buf, double et, double* p, double* v, double* a) {
    int idx = static_cast<int>((et - s.init) / s.intlen);
    if (idx < 0) idx = 0;
    if (idx >= s.nrec) idx = s.nrec - 1;
    const double* rec = buf + s.offset + static_cast<long>(idx) * s.rsize;
    const double mid = rec[0], radius = rec[1];
    const double x = (et - mid) / radius, x2 = 2.0 * x;
    for (int c = 0; c < 3; ++c) {
        const double* k = rec + 2 + c * s.ncoef;
        double T0 = 1.0, T1 = x, D0 = 0.0, D1 = 1.0, S0 = 0.0, S1 = 0.0;
        double P = k[0] + k[1] * x, V = k[1], A = 0.0;
        for (int n = 2; n < s.ncoef; ++n) {
            const double T2 = x2 * T1 - T0;
            const double D2 = x2 * D1 - D0 + 2.0 * T1;
            const double S2 = x2 * S1 - S0 + 4.0 * D1;
            P += k[n] * T2;
            V += k[n] * D2;
            A += k[n] * S2;
            T0 = T1; T1 = T2; D0 = D1; D1 = D2; S0 = S1; S1 = S2;
        }
        p[c] = P;
        v[c] = V / radius;
        a[c] = A / (radius * radius);
    }
}

struct Segment {
    int target, center, frame, type;
    SegView view;
};

// State of a massive body relative to the solar-system barycentre, au and days.
struct BodyState {
    Vec3 r, v, a;
    double mu;
    double pot;  // sum_{k != j} mu_k / r_jk (needed by the EIH term)
};

// A body is the sum of at most three segments (e.g. SSB->EMB + EMB->Earth).
struct ChainView {
    int n = 0;
    SegView seg[3];
};

NEA_HD inline void chain_state(const ChainView& c, const double* buf, double t_days, Vec3& r, Vec3& v, Vec3& acc) {
    const double et = t_days * DAY_S;
    double p[3] = {0, 0, 0}, q[3] = {0, 0, 0}, s[3] = {0, 0, 0};
    for (int i = 0; i < c.n; ++i) {
        double pp[3], vv[3], aa[3];
        seg_state(c.seg[i], buf, et, pp, vv, aa);
        for (int k = 0; k < 3; ++k) { p[k] += pp[k]; q[k] += vv[k]; s[k] += aa[k]; }
    }
    const double iv = DAY_S / AU_KM, ia = DAY_S * DAY_S / AU_KM;
    r = {p[0] / AU_KM, p[1] / AU_KM, p[2] / AU_KM};
    v = {q[0] * iv, q[1] * iv, q[2] * iv};
    acc = {s[0] * ia, s[1] * ia, s[2] * ia};
}

class Ephemeris {
public:
    // Load one or more SPK kernels (DE441 planets, SB441-N16 asteroids, ...).
    void load(const std::string& path);

    bool has(int naif_id) const;
    // Coverage common to every body in `ids`, in days past J2000 TDB.
    std::array<double, 2> coverage(const std::vector<int>& ids) const;

    // Barycentric state, au / au day^-1 / au day^-2.
    void state(int naif_id, double t_days, Vec3& r, Vec3& v, Vec3& a) const;
    Vec3 position(int naif_id, double t_days) const;

    ChainView chain(int naif_id, double t_days) const;
    const std::vector<double>& buffer() const { return buf_; }
    const std::vector<Segment>& segments() const { return segs_; }

private:
    const Segment* find(int target, double et) const;
    std::vector<Segment> segs_;
    std::vector<double> buf_;
};

}  // namespace nea
