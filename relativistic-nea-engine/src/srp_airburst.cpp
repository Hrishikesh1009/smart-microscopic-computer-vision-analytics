// Atmospheric entry, pancake fragmentation, blast radii and strewn field.
// (Solar radiation pressure lives in forces.hpp so the GPU kernels share it.)
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "nea/constants.hpp"
#include "nea/dynamics_ext.hpp"

namespace nea {

namespace {
constexpr double MT_J = 4.184e15;
constexpr double G0 = 9.80665;
constexpr double ATMOSPHERE_ENTRY_M = 100000.0;  // 100 km interface
const double RE_M = R_EARTH_KM * 1000.0;

double gravity(double h) { return G0 * (RE_M / (RE_M + h)) * (RE_M / (RE_M + h)); }
}  // namespace

EntryResult simulate_entry(const EntryConfig& c) {
    if (c.diameter_m <= 0 || c.density <= 0 || c.velocity <= 0 || c.angle_deg <= 0)
        throw std::runtime_error("entry parameters must be positive");
    const double r0 = c.diameter_m / 2.0;
    const double m0 = c.density * 4.0 / 3.0 * PI * r0 * r0 * r0;

    // state: v, mass, gamma, h, downrange, radius, dr/dt
    struct S { double v, m, g, h, x, r, u; };
    S s{c.velocity, m0, c.angle_deg * DEG, ATMOSPHERE_ENTRY_M, 0.0, r0, 0.0};
    bool broken = false;
    auto rhs = [&](const S& a) {
        const double rho = c.rho0 * std::exp(-a.h / c.scale_height);
        const double A = PI * a.r * a.r;
        S d{};
        d.v = -0.5 * c.drag_cd * rho * A * a.v * a.v / a.m + gravity(a.h) * std::sin(a.g);
        d.m = -0.5 * c.heat_transfer * rho * A * a.v * a.v * a.v / c.ablation_Q;
        d.g = gravity(a.h) * std::cos(a.g) / a.v - a.v * std::cos(a.g) / (RE_M + a.h);
        d.h = -a.v * std::sin(a.g);
        d.x = a.v * std::cos(a.g) * RE_M / (RE_M + a.h);
        if (broken && a.r < c.pancake_limit * r0) {
            d.r = a.u;
            d.u = rho * a.v * a.v / (2.0 * c.density * a.r);
        }
        return d;
    };
    auto add = [](const S& a, const S& b, double f) {
        return S{a.v + f * b.v, a.m + f * b.m, a.g + f * b.g, a.h + f * b.h,
                 a.x + f * b.x, a.r + f * b.r, a.u + f * b.u};
    };

    EntryResult out;
    out.entry_energy_Mt = 0.5 * m0 * c.velocity * c.velocity / MT_J;
    double t = 0.0, peak = 0.0;
    const double dt = 0.002;
    auto kinetic = [](const S& a) { return 0.5 * a.m * a.v * a.v; };
    for (long n = 0; n < 2000000 && s.h > 0.0 && s.v > 50.0 && s.m > 1e-6 * m0; ++n) {
        const double rho = c.rho0 * std::exp(-s.h / c.scale_height);
        if (!broken && rho * s.v * s.v > c.strength_Pa) broken = true;
        const S k1 = rhs(s), k2 = rhs(add(s, k1, dt / 2)), k3 = rhs(add(s, k2, dt / 2)), k4 = rhs(add(s, k3, dt));
        S nx = s;
        nx = add(nx, k1, dt / 6);
        nx = add(nx, k2, dt / 3);
        nx = add(nx, k3, dt / 3);
        nx = add(nx, k4, dt / 6);
        if (nx.m < 0) nx.m = 1e-6 * m0;
        const double dh = s.h - nx.h;
        const double rate = dh > 1e-9 ? (kinetic(s) - kinetic(nx)) / dh : 0.0;  // J/m
        if (rate > peak) {
            peak = rate;
            out.airburst_alt_m = 0.5 * (s.h + nx.h);
            out.airburst_downrange_m = 0.5 * (s.x + nx.x);
        }
        if (n % 25 == 0) {
            out.t.push_back(t);
            out.h.push_back(s.h);
            out.v.push_back(s.v);
            out.mass.push_back(s.m);
            out.radius.push_back(s.r);
            out.angle.push_back(s.g / DEG);
            out.downrange.push_back(s.x);
            out.dEdh.push_back(rate);
        }
        s = nx;
        t += dt;
        if (s.g <= 0 && s.h > ATMOSPHERE_ENTRY_M) break;  // skipped back out
    }
    out.ground_velocity = s.h <= 0 ? s.v : 0.0;
    out.ground_mass = s.h <= 0 ? s.m : 0.0;
    out.deposited_Mt = (0.5 * m0 * c.velocity * c.velocity - kinetic(s)) / MT_J;
    out.airburst = broken && (s.h > 0 || kinetic(s) < 0.1 * 0.5 * m0 * c.velocity * c.velocity) &&
                   out.airburst_alt_m > 1000.0;
    return out;
}

double overpressure_collins(double energy_Mt, double zb, double r) {
    const double Ekt = energy_Mt * 1000.0;
    const double s = std::cbrt(Ekt);
    const double r1 = std::max(r, 1.0) / s, z1 = zb / s;
    const double px = 75000.0;
    auto mach = [&](double rx) { return px * rx / (4.0 * r1) * (1.0 + 3.0 * std::pow(rx / r1, 1.3)); };
    if (z1 < 1.0) return mach(290.0);
    const double rm1 = z1 < 550.0 ? 550.0 * z1 / (1.2 * (550.0 - z1)) : 1e300;
    if (r1 > rm1) return mach(289.0 + 0.65 * z1);
    const double p0 = 3.14e11 * std::pow(z1, -2.6), beta = 34.87 * std::pow(z1, -1.73);
    return p0 * std::exp(-beta * r1);
}

// Kinney & Graham (1985) free-air blast from a point charge at the burst
// altitude, doubled for reflection at the ground. Reproduces the few-kPa levels
// measured under the Chelyabinsk airburst, where the Collins et al. fit (made
// for low bursts) gives only ~0.2 kPa.
double overpressure(double energy_Mt, double zb, double r) {
    // A burst on the ground is the case the Collins fit was made for. Doubling
    // the free-air pressure there would overstate far-field radii almost threefold.
    if (zb <= 0.0) return overpressure_collins(energy_Mt, 0.0, r);
    const double w = energy_Mt * 1.0e9;  // kg TNT
    const double z = std::hypot(r, zb) / std::cbrt(w);
    const double sq = [](double x) { return 1.0 + x * x; }(z / 4.5);
    const double ratio = 808.0 * sq /
                         (std::sqrt(1.0 + std::pow(z / 0.048, 2)) * std::sqrt(1.0 + std::pow(z / 0.32, 2)) *
                          std::sqrt(1.0 + std::pow(z / 1.35, 2)));
    return 2.0 * ratio * 101325.0;
}

double overpressure_radius(double energy_Mt, double zb, double p) {
    if (energy_Mt <= 0 || p <= 0 || overpressure(energy_Mt, zb, 0.0) < p) return 0.0;
    double lo = 0.0, hi = 1.0e3;
    while (overpressure(energy_Mt, zb, hi) >= p && hi < 2.0e7) hi *= 2.0;
    for (int i = 0; i < 100; ++i) {
        const double m = 0.5 * (lo + hi);
        (overpressure(energy_Mt, zb, m) >= p ? lo : hi) = m;
    }
    return lo;
}

StrewnField strewn_field(const EntryConfig& c, const EntryResult& e, int n) {
    StrewnField f;
    if (n < 2 || e.h.empty()) return f;
    size_t k = 0;
    while (k + 1 < e.h.size() && e.h[k] > e.airburst_alt_m) ++k;
    const double h0 = e.h[k], v0 = e.v[k], g0 = e.angle[k] * DEG, x0 = e.downrange[k];
    const double rho_air = c.rho0 * std::exp(-h0 / c.scale_height);
    const double vsep = v0 * std::sqrt(1.5 * 0.37 * rho_air / c.density);  // Passey & Melosh 1980
    const double m_min = 0.1, m_max = std::max(1.0, std::min(1000.0, 0.02 * e.mass[k]));
    for (int i = 0; i < n; ++i) {
        const double m = m_min * std::pow(m_max / m_min, static_cast<double>(i) / (n - 1));
        const double r = std::cbrt(3.0 * m / (4.0 * PI * c.density));
        const double side = (i % 2 ? 1.0 : -1.0) * vsep * ((i % 5) + 1) / 5.0;
        double x = x0, y = 0, h = h0, vx = v0 * std::cos(g0), vy = side, vz = -v0 * std::sin(g0);
        const double dt = 0.02;
        for (int step = 0; step < 200000 && h > 0; ++step) {
            const double rho = c.rho0 * std::exp(-h / c.scale_height);
            const double v = std::sqrt(vx * vx + vy * vy + vz * vz);
            const double kd = 0.5 * c.drag_cd * rho * PI * r * r * v / m;
            const double damp = 1.0 / (1.0 + kd * dt);  // stable for tiny fragments
            vx *= damp;
            vy *= damp;
            vz = (vz - gravity(h) * dt) * damp;
            x += vx * dt;
            y += vy * dt;
            h += vz * dt;
        }
        f.mass_kg.push_back(m);
        f.downrange_m.push_back(x);
        f.cross_m.push_back(y);
    }
    const auto [lo, hi] = std::minmax_element(f.downrange_m.begin(), f.downrange_m.end());
    f.center_m = 0.5 * (*lo + *hi);
    f.semi_major_m = 0.5 * (*hi - *lo);
    for (double y : f.cross_m) f.semi_minor_m = std::max(f.semi_minor_m, std::fabs(y));
    return f;
}

}  // namespace nea
