#pragma once
// UTC -> TAI -> TT -> TDB and ITRS <-> GCRS (IAU 2006/2000A, ERFA), with IERS
// Earth orientation parameters.
#include <array>
#include <vector>

#include "nea/vec3.hpp"

namespace nea {

// Daily EOP series (finals2000A). UT1 is interpolated as UT1-TAI so that leap
// seconds do not corrupt days on which they are inserted.
class EopTable {
public:
    // xp, yp in arcsec; dut1 = UT1-UTC in s; dX, dY in mas.
    void set(const std::vector<double>& mjd, const std::vector<double>& xp, const std::vector<double>& yp,
             const std::vector<double>& dut1, const std::vector<double>& dX, const std::vector<double>& dY);
    struct Sample {
        double xp, yp, dut1, dX, dY;  // radians, radians, seconds, radians, radians
        bool in_range;
    };
    Sample at(double mjd_utc) const;
    bool empty() const { return mjd_.empty(); }

private:
    std::vector<double> mjd_, xp_, yp_, ut1tai_, dX_, dY_;
};

double tai_minus_utc(double mjd_utc);
// Julian date (UTC) -> days TDB from J2000 (geocentric TDB-TT).
double utc_to_tdb(double jd_utc1, double jd_utc2 = 0.0);
double tdb_to_utc(double t_tdb);  // returns Julian date UTC
double tt_minus_tdb_seconds(double t_tdb);

// 3x3 row-major matrix M with r_gcrs = M * r_itrs at the given UTC.
std::array<double, 9> itrs_to_gcrs_matrix(double jd_utc, const EopTable& eop);

struct SiteState {
    Vec3 r, v;  // geocentric GCRS, au and au/day
};
// Geocentric GCRS state of a terrestrial site given in ITRS kilometres.
SiteState site_gcrs(double jd_utc, const Vec3& itrs_km, const EopTable& eop);

}  // namespace nea
