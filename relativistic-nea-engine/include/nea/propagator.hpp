#pragma once
#include <memory>
#include <vector>

#include "nea/ephemeris.hpp"
#include "nea/forces.hpp"
#include "nea/ias15.hpp"
#include "watchdog.hpp"

namespace nea {

constexpr double ATMOSPHERE_KM = 100.0;  // entry interface handed to airburst solver
constexpr int N_PARTIALS = 7;            // d/d(r0, v0, A2)

struct Impulse {
    double t = 0.0;
    int particle = -1;            // -1 = every particle
    Vec3 dv;                      // au/day, inertial
    double along_velocity = 0.0;  // au/day along heliocentric velocity
};

struct Event {
    int particle;
    double t;           // days TDB from J2000
    double dist_au;     // geocentric distance
    Vec3 r, v;          // geocentric state
};

struct RunOptions {
    std::vector<double> outputs;       // times, monotonic toward t1
    bool keep_trajectory = false;
    bool variational = false;          // single particle only
    bool detect = true;                // Earth close approaches and impacts
    double ca_limit_au = 0.05;
    std::vector<Impulse> impulses;
    bool watchdog = false;             // energy watchdog on the first asteroid
    double watchdog_eps = 1e-14;       // eps_w of Brouwer's law
};

struct RunResult {
    std::vector<double> states;        // [n_out][n_particles][6]
    std::vector<double> partials;      // [n_out][6][N_PARTIALS]
    std::vector<Event> approaches;
    std::vector<Event> impacts;        // state at the 100 km interface
    std::vector<double> final_state;   // [n_particles][6]
    Trajectory trajectory;
    long steps = 0, rejected = 0, evals = 0;
    double min_dt = 0.0;
    std::vector<WatchdogEvent> watchdog_events;   // NUMERICAL_ANOMALY log
    long watchdog_faults = 0;                     // violations that survived the retries
    double watchdog_error = 0.0, watchdog_worst = 0.0;
};

class Propagator {
public:
    Propagator(std::shared_ptr<Ephemeris> eph, ForceConfig force = {}, Ias15Options ias = {});

    // Massless asteroids in the field of the ephemeris bodies.
    RunResult run(double t0, const std::vector<double>& state, const std::vector<NonGrav>& ng, double t1,
                  const RunOptions& opt = {}) const;

    // Self-consistent N-body: Sun, planets, Moon, Pluto, 16 asteroids and the
    // particle(s) all integrated from their ephemeris states at t0.
    RunResult run_nbody(double t0, const std::vector<double>& state, const std::vector<NonGrav>& ng, double t1,
                        const RunOptions& opt = {}) const;

    // Acceleration of one asteroid and its parts, for diagnostics.
    Vec3 acceleration(double t, const Vec3& r, const Vec3& v, const NonGrav& ng) const;

    const Ephemeris& ephemeris() const { return *eph_; }
    const ForceConfig& force() const { return force_; }
    const Ias15Options& ias() const { return ias_; }
    int n_bodies() const { return force_.belt ? N_MASSIVE : N_PLANETARY; }
    // Perturber chains valid at time t (also uploaded to the GPU).
    std::vector<ChainView> chains(double t) const;

private:
    std::shared_ptr<Ephemeris> eph_;
    ForceConfig force_;
    Ias15Options ias_;
};

// Opik b-plane of a hyperbolic geocentric encounter.
struct BPlane {
    double xi, zeta;       // au
    double b;              // impact parameter, au
    double b_capture;      // gravitational-focusing impact radius, au
    double v_inf;          // au/day
    Vec3 s_hat, xi_hat, zeta_hat;
    bool hyperbolic;
};
BPlane opik_bplane(const Vec3& r_geo, const Vec3& v_geo, const Vec3& v_earth_helio);

}  // namespace nea
