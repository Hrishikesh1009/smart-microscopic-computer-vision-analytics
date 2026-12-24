"""Events computed from the DE441 kernels: oppositions, conjunctions, apsides,
Moon phases and solar and lunar eclipses."""
from __future__ import annotations

import numpy as np

from nea_engine import engine

from . import jpl, solar

C_KM_DAY = 299792.458 * 86400.0
R_EARTH, R_MOON, R_SUN = 6378.137, 1737.4, 695700.0


def geo(eph_id: int, t: float, light_time: bool = True) -> np.ndarray:
    """Geocentric J2000-ecliptic position (km) as it is seen at time t."""
    eph = engine.ephemeris()
    earth = np.asarray(eph.state(399, t)[0])
    r = np.asarray(eph.state(eph_id, t)[0]) - earth
    if light_time:
        r = np.asarray(eph.state(eph_id, t - np.linalg.norm(r) * jpl.AU_KM / C_KM_DAY)[0]) - earth
    return solar.TO_ECLIPTIC @ r * jpl.AU_KM


def _lon(v) -> float:
    return float(np.arctan2(v[1], v[0]))


def _angle(a, b) -> float:
    return float(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _root(f, a: float, b: float, tol: float = 1e-4) -> float:
    fa = f(a)
    while b - a > tol:
        m = 0.5 * (a + b)
        fm = f(m)
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
    return 0.5 * (a + b)


def _minimise(f, a: float, b: float, tol: float = 1e-4) -> float:
    g = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


def _extrema(f, t0: float, t1: float, step: float, *, maximum: bool = False):
    sign = -1.0 if maximum else 1.0
    t = np.arange(t0, t1 + step, step)
    v = np.array([sign * f(x) for x in t])
    for i in range(1, len(t) - 1):
        if v[i] <= v[i - 1] and v[i] < v[i + 1]:
            x = _minimise(lambda y: sign * f(y), t[i - 1], t[i + 1], 1e-3)
            yield x, f(x)


def _crossings(f, t0: float, t1: float, step: float):
    """Times where a wrapped angle passes through zero going either way."""
    t = np.arange(t0, t1 + step, step)
    v = [f(x) for x in t]
    for i in range(len(t) - 1):
        if (v[i] > 0) != (v[i + 1] > 0) and abs(v[i] - v[i + 1]) < np.pi:
            yield _root(f, t[i], t[i + 1])


def planet_events(naif: int, t0: float, years: float = 3.0) -> list[dict]:
    eph_id = {p[1]: p[2] for p in solar.PLANETS}[naif]
    t1 = min(t0 + years * 365.25, engine.ephemeris().coverage([10, eph_id])[1] - 2)
    inner = naif in (199, 299)
    out: list[dict] = []

    def dlon(t):
        return _wrap(_lon(geo(eph_id, t)) - _lon(geo(10, t)))

    def elongation(t):
        return _angle(geo(eph_id, t), geo(10, t))

    def dist(t):
        return float(np.linalg.norm(geo(eph_id, t, False)))

    def helio(t):
        eph = engine.ephemeris()
        return float(np.linalg.norm(np.subtract(eph.state(eph_id, t)[0], eph.state(10, t)[0]))) * jpl.AU_KM

    step = 2.0 if inner else 5.0
    if inner:
        for t in _crossings(dlon, t0, t1, step):
            near = dist(t) < float(np.linalg.norm(geo(10, t)))
            out.append({"t": t, "name": f"{'Inferior' if near else 'Superior'} conjunction with the Sun"})
        for t, value in _extrema(elongation, t0, t1, step, maximum=True):
            side = "eastern (evening sky)" if dlon(t) > 0 else "western (morning sky)"
            out.append({"t": t, "name": f"Greatest elongation {np.degrees(value):.1f}°, {side}"})
    else:
        for t in _crossings(lambda t: _wrap(dlon(t) - np.pi), t0, t1, step):
            out.append({"t": t, "name": "Opposition (up all night, near its brightest)"})
        for t in _crossings(dlon, t0, t1, step):
            out.append({"t": t, "name": "Conjunction with the Sun (not observable)"})
    for t, value in _extrema(dist, t0, t1, step):
        out.append({"t": t, "name": f"Closest to Earth: {value / jpl.AU_KM:.4f} au"})
    if naif < 799:           # one revolution of the outer planets is longer than the window
        for t, value in _extrema(helio, t0, t1, step):
            out.append({"t": t, "name": f"Perihelion: {value / jpl.AU_KM:.4f} au from the Sun"})
        for t, value in _extrema(helio, t0, t1, step, maximum=True):
            out.append({"t": t, "name": f"Aphelion: {value / jpl.AU_KM:.4f} au from the Sun"})
    return sorted(out, key=lambda e: e["t"])


# ------------------------------------------------------------------- the Moon
def _phase_angle(t: float) -> float:
    return _wrap(_lon(geo(301, t)) - _lon(geo(10, t)))


def solar_eclipse(t_new: float) -> dict | None:
    """Geometry of the Moon's shadow near a new moon (spherical Earth and Moon)."""
    def shadow(t):
        sun, moon = geo(10, t), geo(301, t, False)
        axis = (moon - sun) / np.linalg.norm(moon - sun)
        z = -float(moon @ axis)                              # Moon to the plane through Earth's centre
        d = float(np.linalg.norm(moon + z * axis))
        return d, z, float(np.linalg.norm(moon - sun))

    t = _minimise(lambda x: shadow(x)[0], t_new - 0.4, t_new + 0.4, 2e-5)
    d, z, sm = shadow(t)
    penumbra = R_MOON + z * (R_SUN + R_MOON) / sm
    if d >= R_EARTH + penumbra:
        return None
    gamma = d / R_EARTH
    if gamma < 0.9972:
        def umbra(distance):
            return R_MOON - distance * (R_SUN - R_MOON) / sm   # positive: total

        near, far = umbra(z - np.sqrt(max(R_EARTH ** 2 - d ** 2, 0.0))), umbra(z)
        kind = "Total" if near > 0 and far > 0 else "Annular" if near <= 0 else "Hybrid"
    else:
        kind = "Partial"
    return {"t": t, "name": f"{kind} solar eclipse", "gamma": round(gamma, 4)}


def lunar_eclipse(t_full: float) -> dict | None:
    def shadow(t):
        sun, moon = geo(10, t), geo(301, t, False)
        axis = -sun / np.linalg.norm(sun)
        z = float(moon @ axis)
        return float(np.linalg.norm(moon - z * axis)), z, float(np.linalg.norm(sun))

    t = _minimise(lambda x: shadow(x)[0], t_full - 0.4, t_full + 0.4, 2e-5)
    d, z, se = shadow(t)
    # Earth's shadow enlarged by its atmosphere (Danjon): parallax x 1.01.
    enlarged = 1.01 * R_EARTH
    umbra = enlarged - z * (R_SUN - R_EARTH) / se
    penumbra = enlarged + z * (R_SUN + R_EARTH) / se
    magnitude = (umbra + R_MOON - d) / (2 * R_MOON)
    if d - R_MOON >= penumbra:
        return None
    kind = "Total" if magnitude >= 1 else "Partial" if magnitude > 0 else "Penumbral"
    mag = f", umbral magnitude {magnitude:.3f}" if magnitude > 0 else ""
    return {"t": t, "name": f"{kind} lunar eclipse{mag}", "magnitude": round(float(magnitude), 3)}


def moon_events(t0: float, years: float = 3.0) -> list[dict]:
    t1 = t0 + years * 365.25
    out: list[dict] = []
    for t in _crossings(_phase_angle, t0, t1, 1.0):
        eclipse = solar_eclipse(t)
        out.append({"t": t, "name": "New Moon", "phase": True})
        if eclipse:
            out.append(eclipse)
    for t in _crossings(lambda x: _wrap(_phase_angle(x) - np.pi), t0, t1, 1.0):
        eclipse = lunar_eclipse(t)
        out.append({"t": t, "name": "Full Moon", "phase": True})
        if eclipse:
            out.append(eclipse)

    def dist(t):
        return float(np.linalg.norm(geo(301, t, False)))

    for t, value in _extrema(dist, t0, min(t0 + 200, t1), 1.0):
        out.append({"t": t, "name": f"Perigee: {value:,.0f} km", "phase": True})
    for t, value in _extrema(dist, t0, min(t0 + 200, t1), 1.0, maximum=True):
        out.append({"t": t, "name": f"Apogee: {value:,.0f} km", "phase": True})
    return sorted(out, key=lambda e: e["t"])
