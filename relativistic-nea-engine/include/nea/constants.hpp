#pragma once
// Physical constants. Gravitational parameters are copied from the JPL DE441
// header (ssd.jpl.nasa.gov/ftp/eph/planets/ascii/de441/header.441), units
// au^3/day^2. tests/test_constants.py re-checks them against the header.
#include "nea/vec3.hpp"

namespace nea {

constexpr double AU_KM = 149597870.700;                 // IAU 2012, exact
constexpr double CLIGHT_KM_S = 299792.458;              // exact
constexpr double DAY_S = 86400.0;
constexpr double C_AUD = CLIGHT_KM_S * DAY_S / AU_KM;   // au/day
constexpr double JD_J2000 = 2451545.0;
constexpr double DEG = 3.14159265358979323846 / 180.0;
constexpr double PI = 3.14159265358979323846;

constexpr double GM_SUN = 2.9591220828411956e-04;
constexpr double GM_MERCURY = 4.912500194889318e-11;
constexpr double GM_VENUS = 7.243452332644119e-10;
constexpr double GM_EMB = 8.997011392947347e-10;
constexpr double EMRAT = 81.30056822149722;
constexpr double GM_EARTH = GM_EMB * EMRAT / (1.0 + EMRAT);
constexpr double GM_MOON = GM_EMB / (1.0 + EMRAT);
constexpr double GM_MARS = 9.549548829725812e-11;       // system
constexpr double GM_JUPITER = 2.825345825225792e-07;    // system
constexpr double GM_SATURN = 8.45970599337629e-08;      // system
constexpr double GM_URANUS = 1.29202656496824e-08;      // system
constexpr double GM_NEPTUNE = 1.524357347885194e-08;    // system
constexpr double GM_PLUTO = 2.175096464893358e-12;      // system

// The 16 perturbers of the SB441-N16 kernel (NAIF id = 2000000 + number) and
// their DE441 gravitational parameters. Macros so device code can hold copies.
#define NEA_BELT_NUMBERS {1, 2, 3, 4, 7, 10, 15, 16, 31, 52, 65, 87, 88, 107, 511, 704}
#define NEA_BELT_GMS                                                                        \
    {1.396451812308107e-13,  3.04711463300432e-14,   4.282343967799501e-15, 3.8548000225257904e-14, \
     2.5416014973471498e-15, 1.254253076164081e-14,  4.5107799051436795e-15, 3.5445002842488978e-15, \
     2.4067012218937576e-15, 5.982431526486984e-15,  2.0917175955133682e-15, 4.834560654610552e-15, \
     2.6529436610356353e-15, 3.219139207587859e-15,  8.683625349228654e-15, 6.311034342087889e-15}
constexpr int N_BELT = 16;
constexpr int BELT_NUMBER[N_BELT] = NEA_BELT_NUMBERS;
constexpr double BELT_GM[N_BELT] = NEA_BELT_GMS;

// Zonal harmonics. Sun/Earth from DE441; Jupiter (Iess et al. 2018) and
// Saturn (Iess et al. 2019) from Juno/Cassini.
constexpr double J2_SUN = 2.1961391516529825e-07;
constexpr double R_SUN_KM = 696000.0;
constexpr double J2_EARTH = 0.00108262539;
constexpr double J4_EARTH = -1.619898e-06;
constexpr double R_EARTH_KM = 6378.1366;
constexpr double F_EARTH = 1.0 / 298.257223563;         // WGS84 flattening
constexpr double R_WGS84_KM = 6378.137;
constexpr double J2_JUPITER = 14696.572e-6;
constexpr double R_JUPITER_KM = 71492.0;
constexpr double J2_SATURN = 16290.573e-6;
constexpr double R_SATURN_KM = 60330.0;

constexpr double SOLAR_CONSTANT = 1361.0;               // W/m^2 at 1 au (IAU 2015 TSI)
constexpr double STEFAN_BOLTZMANN = 5.670374419e-8;     // W/m^2/K^4

// IAU pole orientation (pck00011.tpc), T = Julian centuries TDB from J2000.
NEA_HD inline Vec3 pole_vector(double ra_deg, double dec_deg) {
    const double a = ra_deg * DEG, d = dec_deg * DEG;
    return {std::cos(d) * std::cos(a), std::cos(d) * std::sin(a), std::sin(d)};
}
NEA_HD inline Vec3 pole_sun() { return pole_vector(286.13, 63.87); }
NEA_HD inline Vec3 pole_earth(double t_days) {
    const double T = t_days / 36525.0;
    return pole_vector(0.0 - 0.641 * T, 90.0 - 0.557 * T);
}
NEA_HD inline Vec3 pole_jupiter(double t_days) {
    const double T = t_days / 36525.0;
    return pole_vector(268.056595 - 0.006499 * T, 64.495303 + 0.002413 * T);
}
NEA_HD inline Vec3 pole_saturn(double t_days) {
    const double T = t_days / 36525.0;
    return pole_vector(40.589 - 0.036 * T, 83.537 - 0.004 * T);
}

}  // namespace nea
