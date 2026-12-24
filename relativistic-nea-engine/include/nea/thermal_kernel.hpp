#pragma once
// Crank-Nicolson step of the 1D heat equation under one surface facet with the
// nonlinear radiative boundary condition
//   eps sigma T^4 - kappa dT/dz = absorbed flux      (z positive downward)
// and zero heat flux at the deepest node. Shared by CPU and CUDA.
//
// Where the surface responds faster than the time step (low thermal inertia,
// 4 eps sigma T^3 > 2 C0) the explicit half of Crank-Nicolson overshoots and can
// drive the temperature negative, so the surface balance is then taken fully
// implicitly (backward Euler), which is stable and correct in that limit.
#include "nea/constants.hpp"

namespace nea {

struct HeatGrid {
    double kappa;   // W/m/K
    double rho_c;   // J/m^3/K
    double eps;
    double dz;      // m
    double dt;      // s
    int nz;
};

constexpr int MAX_DEPTH = 64;

// T[nz] is advanced in place. F_old/F_new are absorbed fluxes (W/m^2).
NEA_HD inline void cn_step(double* T, double F_old, double F_new, const HeatGrid& g) {
    const int n = g.nz;
    const double es = g.eps * STEFAN_BOLTZMANN;
    const double r = g.kappa * g.dt / (2.0 * g.rho_c * g.dz * g.dz);
    const double C0 = g.rho_c * g.dz / (2.0 * g.dt);  // surface half-cell
    const double K = g.kappa / (2.0 * g.dz);

    double rhs[MAX_DEPTH], cp[MAX_DEPTH], dp[MAX_DEPTH], out[MAX_DEPTH];
    for (int i = 1; i < n - 1; ++i) rhs[i] = r * T[i - 1] + (1.0 - 2.0 * r) * T[i] + r * T[i + 1];
    rhs[n - 1] = 2.0 * r * T[n - 2] + (1.0 - 2.0 * r) * T[n - 1];
    const double T0 = T[0];
    const double theta = 4.0 * es * T0 * T0 * T0 > 2.0 * C0 ? 1.0 : 0.5;  // implicit weight
    const double base = C0 * T0 + (1.0 - theta) * (g.kappa * (T[1] - T0) / g.dz + F_old - es * T0 * T0 * T0 * T0) +
                        theta * F_new;

    double Ts = T0 > 1.0 ? T0 : 1.0;  // Newton iterate for the new surface value
    for (int it = 0; it < 30; ++it) {
        const double T3 = Ts * Ts * Ts;
        const double d0 = C0 + 2.0 * theta * K + 4.0 * theta * es * T3;
        cp[0] = -2.0 * theta * K / d0;
        dp[0] = (base + 3.0 * theta * es * T3 * Ts) / d0;
        for (int i = 1; i < n; ++i) {
            const double a = (i == n - 1) ? -2.0 * r : -r;
            const double b = 1.0 + 2.0 * r;
            const double c = (i == n - 1) ? 0.0 : -r;
            const double m = b - a * cp[i - 1];
            cp[i] = c / m;
            dp[i] = (rhs[i] - a * dp[i - 1]) / m;
        }
        out[n - 1] = dp[n - 1];
        for (int i = n - 2; i >= 0; --i) out[i] = dp[i] - cp[i] * out[i + 1];
        const double diff = std::fabs(out[0] - Ts);
        Ts = out[0] > 0.0 ? out[0] : 0.5 * Ts;
        if (diff < 1e-6) break;
    }
    for (int i = 0; i < n; ++i) T[i] = out[i];
}

}  // namespace nea
