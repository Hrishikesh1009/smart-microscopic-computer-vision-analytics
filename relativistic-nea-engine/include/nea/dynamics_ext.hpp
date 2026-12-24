#pragma once
// Rotation/tides, atmospheric entry, Lambert targeting and deflection.
#include <array>
#include <vector>

#include "nea/vec3.hpp"

namespace nea {

// ----- Rigid-body spin with Earth gravity-gradient torque ------------------
struct SpinResult {
    std::vector<double> t;       // days
    std::vector<double> q;       // [n][4] body->inertial, scalar first
    std::vector<double> w;       // [n][3] body rates, rad/s
    std::vector<double> L;       // [n][3] inertial angular momentum / I3
    std::vector<double> energy;  // [n] rotational energy / I3
};

// `rel_t` (days), `rel_r` (au), `rel_v` (au/day): asteroid position relative to
// the torquing body, Hermite-interpolated. Pass empty vectors for free spin.
SpinResult integrate_spin(const std::array<double, 3>& inertia, const std::array<double, 4>& q0,
                          const Vec3& w0, double t0, double t1, double dt_s, int store_every,
                          const std::vector<double>& rel_t, const std::vector<double>& rel_r,
                          const std::vector<double>& rel_v, double mu_au3_d2);

// ----- Atmospheric entry (Chyba-Thomas-Zahnle pancake model) ---------------
struct EntryConfig {
    double diameter_m = 20.0;
    double density = 3000.0;       // kg/m^3
    double velocity = 19000.0;     // m/s at 100 km
    double angle_deg = 20.0;       // below horizontal
    double strength_Pa = 2.0e6;
    double drag_cd = 1.0;
    double heat_transfer = 0.1;
    double ablation_Q = 8.0e6;     // J/kg
    double pancake_limit = 6.0;    // r_max / r0
    double scale_height = 8000.0;  // m
    double rho0 = 1.225;           // kg/m^3
};
struct EntryResult {
    std::vector<double> t, h, v, mass, radius, angle, downrange, dEdh;
    double entry_energy_Mt = 0.0;
    double airburst_alt_m = 0.0;   // altitude of peak energy deposition
    double airburst_downrange_m = 0.0;
    double deposited_Mt = 0.0;     // above 0 km
    double ground_velocity = 0.0, ground_mass = 0.0;
    bool airburst = false;         // disrupted before reaching the ground
};
EntryResult simulate_entry(const EntryConfig& cfg);
// Peak ground overpressure (Pa). Air bursts: Kinney-Graham with ground
// reflection. Surface bursts (altitude 0): Collins, Melosh & Marcus (2005).
double overpressure(double energy_Mt, double burst_alt_m, double distance_m);
double overpressure_collins(double energy_Mt, double burst_alt_m, double distance_m);
// Ground distance (m) at which `overpressure` falls to `pressure_Pa`.
double overpressure_radius(double energy_Mt, double burst_alt_m, double pressure_Pa);
struct StrewnField {
    std::vector<double> mass_kg, downrange_m, cross_m;
    double center_m = 0.0, semi_major_m = 0.0, semi_minor_m = 0.0;
};
StrewnField strewn_field(const EntryConfig& cfg, const EntryResult& entry, int n_fragments);

// ----- Lambert problem (Izzo 2015), multi-revolution -----------------------
struct LambertSolution {
    Vec3 v1, v2;
    int revs;
    double x;
};
std::vector<LambertSolution> lambert(const Vec3& r1, const Vec3& r2, double tof, double mu,
                                     bool retrograde = false, int max_revs = 0);

// ----- Deflection ----------------------------------------------------------
// Velocity change (m/s) from a kinetic impactor with momentum enhancement beta.
double kinetic_impulse(double spacecraft_kg, double relative_speed_ms, double asteroid_kg, double beta);
// Towing acceleration (m/s^2) of a gravity tractor hovering at `standoff_m`.
double tractor_accel(double spacecraft_kg, double standoff_m);

}  // namespace nea
