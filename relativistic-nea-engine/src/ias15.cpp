// CPU driver for IAS15 with adaptive stepping and dense output.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "nea/ias15.hpp"
#include "watchdog.hpp"

namespace nea {

double Trajectory::t_begin() const {
    if (empty()) return 0.0;
    double lo = 1e300;
    for (size_t i = 0; i < t0.size(); ++i) lo = std::min(lo, std::min(t0[i], t0[i] + dt[i]));
    return lo;
}
double Trajectory::t_end() const {
    if (empty()) return 0.0;
    double hi = -1e300;
    for (size_t i = 0; i < t0.size(); ++i) hi = std::max(hi, std::max(t0[i], t0[i] + dt[i]));
    return hi;
}

// Steps are stored monotonically in the integration direction.
long Trajectory::locate(double t) const {
    if (empty()) throw std::runtime_error("empty trajectory");
    const bool fwd = dt.front() > 0;
    long lo = 0, hi = static_cast<long>(t0.size()) - 1;
    while (lo < hi) {
        const long mid = (lo + hi + 1) / 2;
        if (fwd ? t0[mid] <= t : t0[mid] >= t) lo = mid;
        else hi = mid - 1;
    }
    const double h = (t - t0[lo]) / dt[lo];
    const double slack = 1e-6 / std::fabs(dt[lo]);
    if (h < -slack || h > 1.0 + slack)
        throw std::runtime_error("time " + std::to_string(t) + " outside integrated span");
    return lo;
}

void Trajectory::eval(double t, double* x, double* v, int first, int count) const {
    if (count < 0) count = n - first;
    const long s = locate(t);
    const double* d = data.data() + s * 10L * n;
    const double *x0 = d, *v0 = d + n, *a0 = d + 2 * n, *b = d + 3 * n;
    const double h = (t - t0[s]) / dt[s];
    for (int c = 0; c < count; ++c) {
        const int i = first + c;
        double bb[ias15::NB];
        for (int k = 0; k < ias15::NB; ++k) bb[k] = b[k * n + i];
        ias15::interpolate(1, x0 + i, v0 + i, a0 + i, bb, dt[s], h, x + c, v + c);
    }
}

void Trajectory::append(const Trajectory& o) {
    if (o.empty()) return;
    if (empty()) n = o.n;
    if (n != o.n) throw std::runtime_error("trajectory size mismatch");
    t0.insert(t0.end(), o.t0.begin(), o.t0.end());
    dt.insert(dt.end(), o.dt.begin(), o.dt.end());
    data.insert(data.end(), o.data.begin(), o.data.end());
}

Ias15::Ias15(int n, ForceFn force, Ias15Options opt) : n_(n), force_(std::move(force)), opt_(opt) {
    for (auto* v : {&x0_, &v0_, &a0_, &csx_, &csv_, &x_, &v_, &a_}) v->assign(n, 0.0);
    for (auto* v : {&b_, &g_, &e_, &br_, &er_, &csb_}) v->assign(static_cast<size_t>(ias15::NB) * n, 0.0);
    w_ = {n,         x0_.data(), v0_.data(), a0_.data(), csx_.data(), csv_.data(), x_.data(), v_.data(),
          a_.data(), b_.data(),  g_.data(),  e_.data(),  br_.data(),  er_.data(),  csb_.data()};
    if (opt_.n_error < 0) opt_.n_error = n;
    eps_ = opt_.epsilon;
}

void Ias15::set_state(double t, const double* x, const double* v) {
    std::copy(x, x + n_, x0_.begin());
    std::copy(v, v + n_, v0_.begin());
    for (auto* a : {&csx_, &csv_}) std::fill(a->begin(), a->end(), 0.0);
    for (auto* a : {&b_, &g_, &e_, &br_, &er_}) std::fill(a->begin(), a->end(), 0.0);
    t_ = t;
    t_comp_ = 0.0;
    dt_ = 0.0;
    dt_done_ = dt_prev_ = 0.0;
    floor_run_ = 0;
    have_a0_ = false;
}

void Ias15::kick(const double* dv) {
    for (int i = 0; i < n_; ++i) v0_[i] += dv[i];
    for (auto* a : {&b_, &g_, &e_, &br_, &er_}) std::fill(a->begin(), a->end(), 0.0);
    have_a0_ = false;
    dt_done_ = 0.0;
}

// E(t+dt) - E(t) - integral of dE/dt over the converged, not yet accepted step.
double Ias15::defect(double dt, double& floor) {
    std::vector<double> x(n_), v(n_), a(n_);
    const double e0 = watchdog_->energy(t_, x0_.data(), v0_.data());
    if (!watchdog_->started()) watchdog_->start(e0);
    double integral = 0.0;
    for (int k = 0; k < 8; ++k) {
        const double h = GL8_NODE[k], t = t_ + h * dt;
        ias15::interpolate(n_, x0_.data(), v0_.data(), a0_.data(), b_.data(), dt, h, x.data(), v.data(),
                           csx_.data(), csv_.data());
        force_(t, x.data(), v.data(), a.data());
        ++evals_;
        integral += GL8_WEIGHT[k] * watchdog_->power(t, x.data(), v.data(), a.data());
    }
    ias15::interpolate(n_, x0_.data(), v0_.data(), a0_.data(), b_.data(), dt, 1.0, x.data(), v.data(), csx_.data(),
                       csv_.data());
    double t1 = t_, comp = t_comp_;
    ias15::kahan_add(t1, comp, dt);
    floor = watchdog_->floor(t1, x.data(), v.data());
    return watchdog_->energy(t1, x.data(), v.data()) - e0 - integral * dt;
}

bool Ias15::step(double t_stop, Trajectory* traj) {
    const double remaining = t_stop - t_;
    if (std::fabs(remaining) <= 1e-11 * std::max(1.0, std::fabs(t_stop))) return false;
    const double dir = remaining > 0 ? 1.0 : -1.0;
    if (dt_ == 0.0 || dt_ * dir < 0) dt_ = dir * std::fabs(opt_.dt_initial);
    if (!have_a0_) {
        force_(t_, x0_.data(), v0_.data(), a0_.data());
        ++evals_;
        have_a0_ = true;
    }
    auto counted = [this](double t, const double* x, const double* v, double* a) {
        force_(t, x, v, a);
        ++evals_;
    };

    int retries = 0;
    for (;;) {
        double dt = dt_;
        const bool clipped = std::fabs(dt) >= std::fabs(remaining);
        if (clipped) dt = remaining;
        // The predictor was built for dt_ relative to dt_done_; rebuild it if
        // the step was clipped or rejected.
        if (dt_done_ != 0.0 && dt != dt_prev_) {
            ias15::predict(w_, dt / dt_done_);
            dt_prev_ = dt;
        }
        ias15::solve(w_, basis_, counted, t_, dt);
        double proposal = ias15::next_dt(w_, dt, eps_, opt_.criterion, opt_.n_error);
        if (std::fabs(proposal) < opt_.dt_min) proposal = dir * opt_.dt_min;
        if (std::fabs(proposal / dt) < 0.25 && std::fabs(dt) > opt_.dt_min) {
            ++rejected_;
            dt_ = proposal;
            if (dt_done_ == 0.0) std::fill(b_.begin(), b_.end(), 0.0);
            continue;
        }
        if (std::fabs(proposal / dt) > 4.0) proposal = dt * 4.0;
        if (opt_.dt_max > 0 && std::fabs(proposal) > opt_.dt_max) proposal = dir * opt_.dt_max;

        if (watchdog_ && watchdog_->active()) {
            double floor = 0.0;
            const double d = defect(dt, floor);
            const double error = watchdog_->trial(d), limit = watchdog_->limit(floor);
            if (error > limit) {
                if (retries < 4 && std::fabs(dt) > 2.0 * opt_.dt_min) {
                    // Roll back: nothing has been advanced yet.
                    watchdog_->log({t_, dt, error, limit, true});
                    eps_ = std::min(eps_, watchdog_->eps_tight());
                    ++retries;
                    ++rejected_;
                    dt_ = 0.5 * dt;
                    for (auto* q : {&b_, &g_, &e_, &br_, &er_}) std::fill(q->begin(), q->end(), 0.0);
                    dt_done_ = 0.0;
                    continue;
                }
                watchdog_->log({t_, dt, error, limit, false});
            } else {
                watchdog_->accept(d, floor);
            }
        }

        if (traj) {
            if (traj->empty()) traj->n = n_;
            traj->t0.push_back(t_);
            traj->dt.push_back(dt);
            traj->data.insert(traj->data.end(), x0_.begin(), x0_.end());
            traj->data.insert(traj->data.end(), v0_.begin(), v0_.end());
            traj->data.insert(traj->data.end(), a0_.begin(), a0_.end());
            traj->data.insert(traj->data.end(), b_.begin(), b_.end());
        }
        floor_run_ = (!clipped && std::fabs(dt) <= 1.01 * opt_.dt_min) ? floor_run_ + 1 : 0;
        if (floor_run_ > 10000)
            throw std::runtime_error("IAS15: step size collapsed to dt_min near t = " + std::to_string(t_));
        ias15::advance(w_, dt);
        ias15::kahan_add(t_, t_comp_, dt);
        if (clipped) t_ = t_stop;
        ++steps_;
        if (!clipped) min_dt_ = std::min(min_dt_, std::fabs(dt));
        br_ = b_;
        er_ = e_;
        dt_done_ = dt;
        // After a clipped step keep the previously planned size.
        const double next = clipped ? (std::fabs(proposal) > std::fabs(dt_) ? proposal : dt_) : proposal;
        dt_ = next;
        ias15::predict(w_, next / dt_done_);
        dt_prev_ = next;
        have_a0_ = false;
        return true;
    }
}

void Ias15::integrate(double t_stop, Trajectory* traj) {
    long guard = 0;
    while (step(t_stop, traj))
        if (++guard > 20000000L) throw std::runtime_error("IAS15: step limit exceeded");
}

}  // namespace nea
