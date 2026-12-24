#pragma once
// Weighted non-linear least squares (differential correction) for
// x0 = [r0, v0, A2] with light-time, Shapiro delay and radar modelling.
#include <vector>

#include "nea/propagator.hpp"
#include "nea/timescales.hpp"

namespace nea {

enum ObsType { OPTICAL = 0, RADAR_DELAY = 1, RADAR_DOPPLER = 2 };

struct Observation {
    int type = OPTICAL;
    double t = 0;             // receive time, days TDB from J2000
    double jd_utc = 0;        // receive time, Julian date UTC
    double value1 = 0;        // RA (rad) | delay (s) | Doppler (Hz)
    double value2 = 0;        // Dec (rad)
    double sigma1 = 0;        // RA*cos(Dec) (rad) | s | Hz
    double sigma2 = 0;        // Dec (rad)
    Vec3 obs_r, obs_v;        // barycentric receiver state, au, au/day
    Vec3 tx_itrs_km;          // radar transmitter, ITRS
    double freq_hz = 0;       // radar transmit frequency
};

struct OdOptions {
    bool estimate_A2 = true;
    bool estimate_A1 = false;       // radial non-gravitational term
    bool estimate_A3 = false;       // normal non-gravitational term
    int max_iterations = 25;
    double reject_chi = 3.0;        // outlier threshold (chi)
    double recover_chi = 0.0;       // rejected data return below this; 0 = reject_chi
    // Carpino et al. (2003): chi from the covariance of the post-fit residual,
    // Gamma - B C B' for data in the fit and Gamma + B C B' for rejected data,
    // i.e. studentized residuals that account for leverage.
    bool studentized = false;
    bool reject_radar = false;      // apply the same test to radar data
    std::vector<int> quarantine;    // 1 = zero weight, never recovered; empty = none
    double prior_sigma_A2 = 0.0;    // au/day^2, 0 = no prior
    double convergence = 1e-4;      // change in normalised RMS
};

struct OdResult {
    std::vector<double> state;       // 6
    double A2 = 0, A1 = 0, A3 = 0;
    std::vector<double> covariance;  // 7x7, state and A2
    std::vector<double> full_covariance;  // 9x9, order r, v, A2, A1, A3
    std::vector<double> chi;         // per observation, as tested
    std::vector<double> leverage;    // per observation, mean diagonal of the hat matrix
    std::vector<double> residual1;   // observed - computed (same units as sigma)
    std::vector<double> residual2;
    std::vector<int> used;
    double rms = 0;                  // normalised (weighted) RMS
    int iterations = 0, rejected = 0;
    bool converged = false;
};

struct Predicted {
    double value1, value2, t_reference;  // bounce/emission time
    double range_au;
};

// Predicted observables from an asteroid trajectory (nominal components 0-2).
std::vector<Predicted> predict_observations(const Propagator& prop, const EopTable& eop, double epoch,
                                            const std::vector<double>& state, const NonGrav& ng,
                                            const std::vector<Observation>& obs);

OdResult determine_orbit(const Propagator& prop, const EopTable& eop, double epoch, const std::vector<double>& guess,
                         const NonGrav& ng, const std::vector<Observation>& obs, const OdOptions& opt = {});

}  // namespace nea
