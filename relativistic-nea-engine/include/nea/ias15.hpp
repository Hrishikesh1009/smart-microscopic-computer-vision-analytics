#pragma once
#include <functional>
#include <vector>

#include "nea/ias15_core.hpp"

namespace nea {

class Watchdog;

using ForceFn = std::function<void(double t, const double* x, const double* v, double* a)>;

struct Ias15Options {
    double epsilon = 1e-9;
    double dt_initial = 0.1;   // days
    double dt_min = 1e-7;      // days
    double dt_max = 0.0;       // 0 = unlimited
    // PRS23 by default: the 2015 b6 rule mistakes round-off for truncation error in
    // deep flybys (Apophis 2029) and collapses the step to dt_min.
    int criterion = ias15::PHAM_REIN_SPIEGEL_2023;
    int n_error = -1;          // components used for step control (-1 = all)
};

// Accepted steps retained for dense output.
class Trajectory {
public:
    int n = 0;                       // components per step
    std::vector<double> t0, dt;      // one per step, in integration order
    std::vector<double> data;        // per step: x0, v0, a0, b (10*n doubles)

    bool empty() const { return t0.empty(); }
    double t_begin() const;          // smallest covered time
    double t_end() const;            // largest covered time
    // Interpolate components [first, first+count) at time t.
    void eval(double t, double* x, double* v, int first = 0, int count = -1) const;
    void append(const Trajectory& o);

private:
    long locate(double t) const;
};

class Ias15 {
public:
    Ias15(int n, ForceFn force, Ias15Options opt = {});
    void set_state(double t, const double* x, const double* v);
    // Take one accepted step toward t_stop (never beyond it). Returns false
    // when already at t_stop. Appends to `traj` when given.
    bool step(double t_stop, Trajectory* traj = nullptr);
    void integrate(double t_stop, Trajectory* traj = nullptr);
    // Verify the work-energy theorem on every step (not owned; may be null).
    void set_watchdog(Watchdog* w) { watchdog_ = w; }
    double epsilon() const { return eps_; }  // tolerance in use (tightened on a violation)

    // Instantaneous velocity change (resets the coefficient predictor).
    void kick(const double* dv);

    double t() const { return t_; }
    double dt_last() const { return dt_done_; }
    const std::vector<double>& x() const { return x0_; }
    const std::vector<double>& v() const { return v0_; }
    long steps() const { return steps_; }
    long rejected() const { return rejected_; }
    long evals() const { return evals_; }
    double min_dt() const { return min_dt_; }

private:
    int n_;
    ForceFn force_;
    Ias15Options opt_;
    ias15::Basis basis_;
    ias15::Work w_{};
    Watchdog* watchdog_ = nullptr;
    double eps_ = 1e-9;
    double defect(double dt, double& floor);
    double t_ = 0.0, t_comp_ = 0.0, dt_ = 0.0, dt_done_ = 0.0, dt_prev_ = 0.0, min_dt_ = 1e300;
    bool have_a0_ = false;
    long steps_ = 0, rejected_ = 0, evals_ = 0, floor_run_ = 0;
    std::vector<double> x0_, v0_, a0_, csx_, csv_, x_, v_, a_, b_, g_, e_, br_, er_, csb_;
};

}  // namespace nea
