// Quaternion rigid-body integrator: Euler's equations with the gravity-gradient
// torque tau = (3 mu / r^5) r x (I r), r in body axes.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "nea/constants.hpp"
#include "nea/dynamics_ext.hpp"

namespace nea {

namespace {

struct Spin {
    double q[4];
    double w[3];
};

Vec3 to_body(const double* q, const Vec3& v) {  // R(q)^T v
    const double w = q[0];
    const Vec3 u(-q[1], -q[2], -q[3]);  // conjugate rotation
    const Vec3 t = 2.0 * cross(u, v);
    return v + w * t + cross(u, t);
}
Vec3 to_inertial(const double* q, const Vec3& v) {
    const double w = q[0];
    const Vec3 u(q[1], q[2], q[3]);
    const Vec3 t = 2.0 * cross(u, v);
    return v + w * t + cross(u, t);
}

struct Track {
    const std::vector<double>&t, &r, &v;
    Vec3 at(double tt) const {  // cubic Hermite, au
        size_t i = std::upper_bound(t.begin(), t.end(), tt) - t.begin();
        i = std::min(std::max<size_t>(i, 1), t.size() - 1);
        const double h = t[i] - t[i - 1], s = (tt - t[i - 1]) / h, s2 = s * s, s3 = s2 * s;
        Vec3 out;
        for (int c = 0; c < 3; ++c)
            out[c] = (2 * s3 - 3 * s2 + 1) * r[3 * (i - 1) + c] + (s3 - 2 * s2 + s) * h * v[3 * (i - 1) + c] +
                     (-2 * s3 + 3 * s2) * r[3 * i + c] + (s3 - s2) * h * v[3 * i + c];
        return out;
    }
};

}  // namespace

SpinResult integrate_spin(const std::array<double, 3>& I, const std::array<double, 4>& q0, const Vec3& w0, double t0,
                          double t1, double dt_s, int store_every, const std::vector<double>& rel_t,
                          const std::vector<double>& rel_r, const std::vector<double>& rel_v, double mu) {
    if (I[0] <= 0 || I[1] <= 0 || I[2] <= 0) throw std::runtime_error("inertia moments must be positive");
    if (dt_s <= 0 || store_every < 1) throw std::runtime_error("bad step settings");
    const bool torque = !rel_t.empty();
    if (torque && (rel_r.size() != 3 * rel_t.size() || rel_v.size() != 3 * rel_t.size() || rel_t.size() < 2))
        throw std::runtime_error("torque track arrays inconsistent");
    if (torque && (std::min(t0, t1) < rel_t.front() - 1e-9 || std::max(t0, t1) > rel_t.back() + 1e-9))
        throw std::runtime_error("torque track does not cover the integration span");
    const Track track{rel_t, rel_r, rel_v};
    const double mu_s = mu / (DAY_S * DAY_S);  // au^3/s^2

    auto rhs = [&](double t, const Spin& s, Spin& d) {
        const double* q = s.q;
        const double wx = s.w[0], wy = s.w[1], wz = s.w[2];
        d.q[0] = 0.5 * (-q[1] * wx - q[2] * wy - q[3] * wz);
        d.q[1] = 0.5 * (q[0] * wx + q[2] * wz - q[3] * wy);
        d.q[2] = 0.5 * (q[0] * wy - q[1] * wz + q[3] * wx);
        d.q[3] = 0.5 * (q[0] * wz + q[1] * wy - q[2] * wx);
        Vec3 tau;
        if (torque) {
            const Vec3 rb = to_body(q, track.at(t));
            const double r = norm(rb);
            const Vec3 Ir(I[0] * rb.x, I[1] * rb.y, I[2] * rb.z);
            tau = (3.0 * mu_s / (r * r * r * r * r)) * cross(rb, Ir);  // rad/s^2 x inertia
        }
        d.w[0] = ((I[1] - I[2]) * wy * wz + tau.x) / I[0];
        d.w[1] = ((I[2] - I[0]) * wz * wx + tau.y) / I[1];
        d.w[2] = ((I[0] - I[1]) * wx * wy + tau.z) / I[2];
    };

    Spin s{};
    double qn = 0;
    for (int i = 0; i < 4; ++i) { s.q[i] = q0[i]; qn += q0[i] * q0[i]; }
    for (int i = 0; i < 4; ++i) s.q[i] /= std::sqrt(qn);
    for (int i = 0; i < 3; ++i) s.w[i] = w0[i];

    const long nsteps = static_cast<long>(std::ceil(std::fabs(t1 - t0) * DAY_S / dt_s));
    const double h = nsteps ? (t1 - t0) * DAY_S / nsteps : 0.0;

    SpinResult out;
    auto store = [&](double t) {
        out.t.push_back(t);
        for (double q : s.q) out.q.push_back(q);
        for (double w : s.w) out.w.push_back(w);
        const Vec3 Lb(I[0] / I[2] * s.w[0], I[1] / I[2] * s.w[1], s.w[2]);
        const Vec3 Li = to_inertial(s.q, Lb);
        out.L.push_back(Li.x);
        out.L.push_back(Li.y);
        out.L.push_back(Li.z);
        out.energy.push_back(0.5 * (Lb.x * s.w[0] + Lb.y * s.w[1] + Lb.z * s.w[2]));
    };
    store(t0);

    auto combine = [](const Spin& a, const Spin& b, double f) {
        Spin r;
        for (int i = 0; i < 4; ++i) r.q[i] = a.q[i] + f * b.q[i];
        for (int i = 0; i < 3; ++i) r.w[i] = a.w[i] + f * b.w[i];
        return r;
    };
    for (long n = 0; n < nsteps; ++n) {
        const double t = t0 + n * h / DAY_S, th = t + 0.5 * h / DAY_S, te = t + h / DAY_S;
        Spin k1, k2, k3, k4;
        rhs(t, s, k1);
        rhs(th, combine(s, k1, h / 2), k2);
        rhs(th, combine(s, k2, h / 2), k3);
        rhs(te, combine(s, k3, h), k4);
        for (int i = 0; i < 4; ++i) s.q[i] += h / 6 * (k1.q[i] + 2 * k2.q[i] + 2 * k3.q[i] + k4.q[i]);
        for (int i = 0; i < 3; ++i) s.w[i] += h / 6 * (k1.w[i] + 2 * k2.w[i] + 2 * k3.w[i] + k4.w[i]);
        const double m = std::sqrt(s.q[0] * s.q[0] + s.q[1] * s.q[1] + s.q[2] * s.q[2] + s.q[3] * s.q[3]);
        for (double& q : s.q) q /= m;
        if ((n + 1) % store_every == 0 || n + 1 == nsteps) store(n + 1 == nsteps ? t1 : te);
    }
    return out;
}

}  // namespace nea
