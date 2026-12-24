// Time scales and terrestrial/celestial frame transformation using ERFA.
#include <erfa.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "nea/constants.hpp"
#include "nea/timescales.hpp"

namespace nea {

namespace {
constexpr double ARCSEC = PI / (180.0 * 3600.0);
}

double tai_minus_utc(double mjd_utc) {
    int iy, im, id;
    double fd, dat = 0.0;
    if (eraJd2cal(2400000.5, mjd_utc, &iy, &im, &id, &fd) != 0) throw std::runtime_error("bad UTC date");
    // eraDat returns +1 ("dubious year") beyond its table; the value is still
    // the latest announced leap-second count.
    if (eraDat(iy, im, id, fd, &dat) < 0) throw std::runtime_error("UTC date before 1960");
    return dat;
}

void EopTable::set(const std::vector<double>& mjd, const std::vector<double>& xp, const std::vector<double>& yp,
                   const std::vector<double>& dut1, const std::vector<double>& dX, const std::vector<double>& dY) {
    const size_t n = mjd.size();
    if (xp.size() != n || yp.size() != n || dut1.size() != n || dX.size() != n || dY.size() != n || n < 2)
        throw std::runtime_error("EOP arrays must have equal length >= 2");
    mjd_ = mjd;
    xp_ = xp;
    yp_ = yp;
    dX_ = dX;
    dY_ = dY;
    ut1tai_.resize(n);
    for (size_t i = 0; i < n; ++i) ut1tai_[i] = dut1[i] - tai_minus_utc(mjd[i]);
}

EopTable::Sample EopTable::at(double mjd) const {
    if (mjd_.empty()) return {0, 0, 0, 0, 0, false};
    const bool in = mjd >= mjd_.front() && mjd <= mjd_.back();
    size_t i = std::upper_bound(mjd_.begin(), mjd_.end(), mjd) - mjd_.begin();
    i = std::min(std::max<size_t>(i, 1), mjd_.size() - 1);
    double f = (mjd - mjd_[i - 1]) / (mjd_[i] - mjd_[i - 1]);
    f = std::min(std::max(f, 0.0), 1.0);  // hold the end values outside range
    auto lerp = [&](const std::vector<double>& a) { return a[i - 1] + f * (a[i] - a[i - 1]); };
    return {lerp(xp_) * ARCSEC,
            lerp(yp_) * ARCSEC,
            lerp(ut1tai_) + tai_minus_utc(mjd),
            lerp(dX_) * 1e-3 * ARCSEC,
            lerp(dY_) * 1e-3 * ARCSEC,
            in};
}

double utc_to_tdb(double jd1, double jd2) {
    double tai1, tai2, tt1, tt2, tdb1, tdb2;
    if (eraUtctai(jd1, jd2, &tai1, &tai2) < 0) throw std::runtime_error("eraUtctai failed");
    eraTaitt(tai1, tai2, &tt1, &tt2);
    const double dtr = eraDtdb(tt1, tt2, std::fmod(jd1 + jd2 + 0.5, 1.0), 0.0, 0.0, 0.0);
    eraTttdb(tt1, tt2, dtr, &tdb1, &tdb2);
    return (tdb1 - JD_J2000) + tdb2;
}

double tt_minus_tdb_seconds(double t_tdb) { return -eraDtdb(JD_J2000, t_tdb, 0.0, 0.0, 0.0, 0.0); }

double tdb_to_utc(double t) {
    double tt1, tt2, tai1, tai2, u1, u2;
    eraTdbtt(JD_J2000, t, eraDtdb(JD_J2000, t, 0.0, 0.0, 0.0, 0.0), &tt1, &tt2);
    eraTttai(tt1, tt2, &tai1, &tai2);
    if (eraTaiutc(tai1, tai2, &u1, &u2) < 0) throw std::runtime_error("eraTaiutc failed");
    return u1 + u2;
}

std::array<double, 9> itrs_to_gcrs_matrix(double jd_utc, const EopTable& eop) {
    const double mjd = jd_utc - 2400000.5;
    const EopTable::Sample e = eop.at(mjd);
    double tai1, tai2, tt1, tt2, ut1, ut2;
    if (eraUtctai(2400000.5, mjd, &tai1, &tai2) < 0) throw std::runtime_error("eraUtctai failed");
    eraTaitt(tai1, tai2, &tt1, &tt2);
    if (eraUtcut1(2400000.5, mjd, e.dut1, &ut1, &ut2) < 0) throw std::runtime_error("eraUtcut1 failed");

    double x, y, s, rc2i[3][3], rpom[3][3], rc2t[3][3];
    eraXys06a(tt1, tt2, &x, &y, &s);
    eraC2ixys(x + e.dX, y + e.dY, s, rc2i);
    eraPom00(e.xp, e.yp, eraSp00(tt1, tt2), rpom);
    eraC2tcio(rc2i, eraEra00(ut1, ut2), rpom, rc2t);
    std::array<double, 9> m{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) m[3 * r + c] = rc2t[c][r];  // transpose: ITRS -> GCRS
    return m;
}

SiteState site_gcrs(double jd_utc, const Vec3& itrs_km, const EopTable& eop) {
    const std::array<double, 9> m = itrs_to_gcrs_matrix(jd_utc, eop);
    auto apply = [&](const Vec3& a) {
        return Vec3(m[0] * a.x + m[1] * a.y + m[2] * a.z, m[3] * a.x + m[4] * a.y + m[5] * a.z,
                    m[6] * a.x + m[7] * a.y + m[8] * a.z);
    };
    // Earth rotation rate (rad per UT day); v = M (omega x r) in ITRS axes.
    const double omega = 2.0 * PI * 1.00273781191135448;
    const Vec3 w(0.0, 0.0, omega);
    return {apply(itrs_km) / AU_KM, apply(cross(w, itrs_km)) / AU_KM};
}

}  // namespace nea
