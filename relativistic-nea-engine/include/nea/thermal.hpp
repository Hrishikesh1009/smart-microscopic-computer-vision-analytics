#pragma once
#include <vector>

#include "nea/mesh.hpp"
#include "nea/thermal_kernel.hpp"

namespace nea {

struct ThermalConfig {
    double thermal_inertia = 200.0;  // J m^-2 K^-1 s^-1/2
    double surface_density = 1200.0; // kg/m^3 (conduction)
    double heat_capacity = 750.0;    // J/kg/K
    double bond_albedo = 0.017;
    double emissivity = 0.9;
    double period_s = 4.296 * 3600.0;
    int n_depth = 25;                // layers
    double depth_skins = 5.0;        // total depth in diurnal skin depths
    int n_time = 360;                // steps per rotation
    int max_rotations = 80;
    double tolerance_K = 0.05;
    bool shadowing = true;
    bool self_heating = true;
};

struct ThermalResult {
    int n_time = 0, n_faces = 0;
    std::vector<double> surface_T;    // [n_time][n_faces], K
    std::vector<double> force;        // [n_time][3], N, inertial
    std::vector<double> torque;       // [n_time][3], N m, body frame
    Vec3 mean_force;                  // N, inertial
    Vec3 mean_torque_body;            // N m
    double energy_balance = 0.0;      // (emitted - absorbed) / absorbed
    int rotations = 0;
    double skin_depth_m = 0.0;
};

// Absorbed solar flux per facet and rotation phase, including self-shadowing.
// `sun_body` receives the Sun direction in the body frame per phase.
std::vector<double> facet_flux(const Mesh& mesh, const ThermalConfig& cfg, double r_au, const Vec3& sun_inertial,
                               const Vec3& pole);

ThermalResult solve_thermal(const Mesh& mesh, const ThermalConfig& cfg, double r_au, const Vec3& sun_inertial,
                            const Vec3& pole);

// Recoil force/torque from surface temperatures (fills force, torque, means).
void integrate_recoil(const Mesh& mesh, const ThermalConfig& cfg, const Vec3& pole, const Vec3& sun_inertial,
                      ThermalResult& res);

HeatGrid make_grid(const ThermalConfig& cfg);

#ifdef NEA_WITH_CUDA
// One CUDA thread per facet; same physics as the CPU path (no self-heating).
std::vector<double> solve_thermal_cuda(const std::vector<double>& flux, int n_time, int n_faces,
                                       const HeatGrid& grid, int rotations);
#endif

}  // namespace nea
