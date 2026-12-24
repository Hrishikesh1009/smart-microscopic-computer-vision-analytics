// Multi-revolution Lambert solver after D. Izzo, "Revisiting Lambert's
// problem", Celest. Mech. Dyn. Astron. 121 (2015), plus deflection models.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "nea/constants.hpp"
#include "nea/dynamics_ext.hpp"

namespace nea {

namespace {

struct Izzo {
    double l;  // lambda

    double hyp2f1(double z) const {
        double S = 1.0, C = 1.0;
        for (int j = 0; j < 200; ++j) {
            C *= (3.0 + j) * (1.0 + j) / (2.5 + j) * z / (j + 1);
            S += C;
            if (std::fabs(C) < 1e-12) break;
        }
        return S;
    }
    double tof_lagrange(double x, int N) const {
        const double a = 1.0 / (1.0 - x * x);
        if (a > 0) {
            const double alfa = 2.0 * std::acos(x);
            double beta = 2.0 * std::asin(std::sqrt(l * l / a));
            if (l < 0) beta = -beta;
            return a * std::sqrt(a) * ((alfa - std::sin(alfa)) - (beta - std::sin(beta)) + 2.0 * PI * N) / 2.0;
        }
        const double alfa = 2.0 * std::acosh(x);
        double beta = 2.0 * std::asinh(std::sqrt(-l * l / a));
        if (l < 0) beta = -beta;
        return -a * std::sqrt(-a) * ((beta - std::sinh(beta)) - (alfa - std::sinh(alfa))) / 2.0;
    }
    double tof(double x, int N) const {
        const double dist = std::fabs(x - 1.0);
        if (dist < 0.2 && dist > 0.01) return tof_lagrange(x, N);
        const double K = l * l, E = x * x - 1.0, rho = std::fabs(E), z = std::sqrt(1.0 + K * E);
        if (dist < 0.01) {
            const double eta = z - l * x;
            const double S1 = 0.5 * (1.0 - l - x * eta);
            const double Q = 4.0 / 3.0 * hyp2f1(S1);
            return (eta * eta * eta * Q + 4.0 * l * eta) / 2.0 + N * PI / std::pow(rho, 1.5);
        }
        const double y = std::sqrt(rho), g = x * z - l * E;
        const double d = E < 0 ? N * PI + std::acos(std::max(-1.0, std::min(1.0, g))) : std::log(y * (z - l * x) + g);
        return (x - l * z - d / y) / E;
    }
    void deriv(double x, double T, double& d1, double& d2, double& d3) const {
        const double l2 = l * l, l3 = l2 * l, um = 1.0 - x * x;
        const double y = std::sqrt(1.0 - l2 * um), y3 = y * y * y;
        d1 = (3.0 * T * x - 2.0 + 2.0 * l3 * x / y) / um;
        d2 = (3.0 * T + 5.0 * x * d1 + 2.0 * (1.0 - l2) * l3 / y3) / um;
        d3 = (7.0 * x * d2 + 8.0 * d1 - 6.0 * (1.0 - l2) * l2 * l3 * x / (y3 * y * y)) / um;
    }
    double householder(double T, double x, int N) const {
        for (int it = 0; it < 30; ++it) {
            const double t = tof(x, N);
            double d1, d2, d3;
            deriv(x, t, d1, d2, d3);
            const double delta = t - T, d12 = d1 * d1;
            const double xn = x - delta * (d12 - delta * d2 / 2.0) / (d1 * (d12 - delta * d2) + d3 * delta * delta / 6.0);
            const bool done = std::fabs(xn - x) < 1e-13;
            x = xn;
            if (done) break;
        }
        return x;
    }
};

}  // namespace

std::vector<LambertSolution> lambert(const Vec3& r1, const Vec3& r2, double tof, double mu, bool retrograde,
                                     int max_revs) {
    if (tof <= 0 || mu <= 0) throw std::runtime_error("lambert: tof and mu must be positive");
    const double R1 = norm(r1), R2 = norm(r2), c = norm(r2 - r1), s = (c + R1 + R2) / 2.0;
    const Vec3 ir1 = r1 / R1, ir2 = r2 / R2;
    const Vec3 hv = cross(ir1, ir2);
    if (norm(hv) < 1e-10) throw std::runtime_error("lambert: transfer plane undefined (collinear positions)");
    const Vec3 ih = unit(hv);
    Izzo z{std::sqrt(std::max(0.0, 1.0 - c / s))};
    Vec3 it1, it2;
    if (ih.z < 0.0) {
        z.l = -z.l;
        it1 = cross(ir1, ih);
        it2 = cross(ir2, ih);
    } else {
        it1 = cross(ih, ir1);
        it2 = cross(ih, ir2);
    }
    if (retrograde) {
        z.l = -z.l;
        it1 = -it1;
        it2 = -it2;
    }
    const double T = std::sqrt(2.0 * mu / (s * s * s)) * tof;
    const double l = z.l, T00 = std::acos(l) + l * std::sqrt(1.0 - l * l), T1 = 2.0 / 3.0 * (1.0 - l * l * l);

    int Mmax = static_cast<int>(T / PI);
    if (Mmax > 0 && T < T00 + Mmax * PI) {  // Halley search for the minimum tof
        double x = 0.0, Tmin = T00 + Mmax * PI;
        for (int it = 0; it < 30; ++it) {
            double d1, d2, d3;
            z.deriv(x, Tmin, d1, d2, d3);
            if (d1 == 0.0) break;
            const double xn = x - d1 * d2 / (d2 * d2 - d1 * d3 / 2.0);
            const bool done = std::fabs(xn - x) < 1e-13;
            x = xn;
            Tmin = z.tof(x, Mmax);
            if (done) break;
        }
        if (Tmin > T) --Mmax;
    }
    Mmax = std::min(Mmax, max_revs);

    std::vector<std::pair<double, int>> roots;
    double x0;
    if (T >= T00) x0 = -(T - T00) / (T - T00 + 4.0);
    else if (T <= T1) x0 = T1 * (T1 - T) / (2.0 / 5.0 * (1.0 - std::pow(l, 5)) * T) + 1.0;
    else x0 = std::pow(T / T00, 0.69314718055994529 / std::log(T1 / T00)) - 1.0;
    roots.push_back({z.householder(T, x0, 0), 0});
    for (int M = 1; M <= Mmax; ++M) {
        double t = std::pow((M * PI + PI) / (8.0 * T), 2.0 / 3.0);
        roots.push_back({z.householder(T, (t - 1) / (t + 1), M), M});
        t = std::pow((8.0 * T) / (M * PI), 2.0 / 3.0);
        roots.push_back({z.householder(T, (t - 1) / (t + 1), M), M});
    }

    const double gamma = std::sqrt(mu * s / 2.0), rho = (R1 - R2) / c, sigma = std::sqrt(1.0 - rho * rho);
    std::vector<LambertSolution> out;
    for (const auto& [x, M] : roots) {
        if (!std::isfinite(x)) continue;
        const double y = std::sqrt(1.0 - l * l + l * l * x * x);
        const double vr1 = gamma * ((l * y - x) - rho * (l * y + x)) / R1;
        const double vr2 = -gamma * ((l * y - x) + rho * (l * y + x)) / R2;
        const double vt = gamma * sigma * (y + l * x);
        out.push_back({vr1 * ir1 + (vt / R1) * it1, vr2 * ir2 + (vt / R2) * it2, M, x});
    }
    return out;
}

double kinetic_impulse(double m_sc, double u, double m_ast, double beta) {
    if (m_ast <= 0) throw std::runtime_error("asteroid mass must be positive");
    return beta * m_sc * u / m_ast;
}

double tractor_accel(double m_sc, double standoff) {
    if (standoff <= 0) throw std::runtime_error("standoff must be positive");
    constexpr double G = 6.67430e-11;
    return G * m_sc / (standoff * standoff);
}

}  // namespace nea
