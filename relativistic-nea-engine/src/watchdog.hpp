#pragma once
// Runtime energy watchdog for IAS15 (blueprint section 4.5).
//
// An asteroid moving among bodies on prescribed ephemerides does not conserve
// its barycentric energy, because the potential depends on time. What must hold
// is the work-energy theorem over every step,
//
//   E(t+dt) - E(t) = integral of [ v . f(t,x,v) + dU/dt ] ,
//   E = v^2/2 - sum mu_j / |x - x_j(t)| ,
//
// with f the true force model (1PN, harmonics and non-gravitational terms
// included). The left side comes from the integrated state; the right side is
// evaluated with a Gauss-Legendre rule whose nodes differ from the Gauss-Radau
// collocation nodes, so it sees the error of the collocation polynomial between
// them. The accumulated defect is compared with Brouwer's law,
//
//   |sum of defects| / |E0|  <=  eps_w * sqrt(N) + sqrt(sum of floor_i^2).
//
// The defects are summed with their signs, so round-off in the energy at a step
// boundary cancels against the next step. "floor_i" is the resolution of the
// energy at step i in double precision: near a planet the rounding of the time
// argument (about 1e-7 s) moves the planet by millimetres. It is round-off, so
// like Brouwer's law it accumulates as a random walk.
//
// On a violation the step is rolled back and retried with a tighter tolerance.
#include <cmath>
#include <functional>
#include <string>
#include <vector>

namespace nea {

struct WatchdogEvent {
    double t = 0, dt = 0;    // start and length of the offending step, days
    double error = 0;        // |accumulated defect| / |E0| including that step
    double limit = 0;        // eps_w * sqrt(N)
    bool rolled_back = true; // false: already at the tight tolerance (a fault)
};

class Watchdog {
public:
    // Specific energy, and dE/dt for a given acceleration.
    using Energy = std::function<double(double t, const double* x, const double* v)>;
    using Power = std::function<double(double t, const double* x, const double* v, const double* a)>;

    // Absolute resolution of the energy at (t, x, v) in double precision.
    using Floor = std::function<double(double t, const double* x, const double* v)>;

    Watchdog() = default;
    Watchdog(Energy energy, Power power, Floor floor, double eps_w = 1e-14, double eps_tight = 1e-11)
        : energy_(std::move(energy)), power_(std::move(power)), floor_(std::move(floor)), eps_w_(eps_w),
          eps_tight_(eps_tight) {}

    bool active() const { return static_cast<bool>(energy_); }
    double eps_tight() const { return eps_tight_; }
    double energy(double t, const double* x, const double* v) const { return energy_(t, x, v); }
    double power(double t, const double* x, const double* v, const double* a) const { return power_(t, x, v, a); }

    double floor(double t, const double* x, const double* v) const { return floor_ ? floor_(t, x, v) / scale_ : 0.0; }

    void start(double e0) {
        scale_ = std::fabs(e0) > 0 ? std::fabs(e0) : 1.0;
        sum_ = 0.0;
        floor_sq_ = 0.0;
        steps_ = 0;
        started_ = true;
    }
    bool started() const { return started_; }
    // Relative accumulated error if a step with this defect were accepted.
    double trial(double defect) const { return std::fabs(sum_ + defect) / scale_; }
    double limit(double floor) const {
        return eps_w_ * std::sqrt(static_cast<double>(steps_ + 1)) + std::sqrt(floor_sq_ + floor * floor);
    }
    void accept(double defect, double floor) {
        const double ratio = trial(defect) / limit(floor);
        sum_ += defect;
        floor_sq_ += floor * floor;
        ++steps_;
        if (ratio > worst_) worst_ = ratio;
    }
    void log(const WatchdogEvent& e) {
        events_.push_back(e);
        if (!e.rolled_back) {
            ++faults_;
            // Restart the budget so that one fault is not reported at every later step.
            sum_ = 0.0;
            floor_sq_ = 0.0;
        }
    }

    double relative_error() const { return std::fabs(sum_) / scale_; }
    double worst_ratio() const { return worst_; }  // largest error / limit among accepted steps
    long steps() const { return steps_; }
    long faults() const { return faults_; }
    const std::vector<WatchdogEvent>& events() const { return events_; }

private:
    Energy energy_;
    Power power_;
    Floor floor_;
    std::vector<WatchdogEvent> events_;
    double eps_w_ = 1e-14, eps_tight_ = 1e-11;
    double sum_ = 0.0, floor_sq_ = 0.0, scale_ = 1.0, worst_ = 0.0;
    long steps_ = 0, faults_ = 0;
    bool started_ = false;
};

// 8-point Gauss-Legendre rule on [0, 1].
inline constexpr double GL8_NODE[8] = {0.019855071751231884, 0.10166676129318664, 0.2372337950418355,
                                       0.4082826787521751,   0.5917173212478249,  0.7627662049581645,
                                       0.8983332387068134,   0.9801449282487681};
inline constexpr double GL8_WEIGHT[8] = {0.05061426814518813, 0.11119051722668724, 0.15685332293894363,
                                         0.181341891689181,   0.181341891689181,   0.15685332293894363,
                                         0.11119051722668724, 0.05061426814518813};

}  // namespace nea
