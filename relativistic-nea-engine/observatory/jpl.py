"""NASA/JPL services: Horizons (positions), SBDB, close approaches, Sentry and
fireballs. Vectors are ICRF positions expressed in the J2000 ecliptic frame."""
from __future__ import annotations

import csv
import io
import re

import erfa
import numpy as np

from . import net

HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
LOOKUP = "https://ssd.jpl.nasa.gov/api/horizons_lookup.api"
SBDB = "https://ssd-api.jpl.nasa.gov/sbdb.api"
CAD = "https://ssd-api.jpl.nasa.gov/cad.api"
SENTRY = "https://ssd-api.jpl.nasa.gov/sentry.api"
FIREBALL = "https://ssd-api.jpl.nasa.gov/fireball.api"

AU_KM = 149_597_870.7
JD_J2000 = 2451545.0


def _ok(blob: bytes) -> None:
    text = blob.decode("utf-8", "replace")
    if "$$SOE" not in text:
        raise net.UpstreamError(_horizons_message(text))


def _horizons_message(text: str) -> str:
    for line in text.splitlines():
        if re.search(r"no ephemeris|no matches|ambiguous|cannot|unknown|multiple major|error", line, re.I):
            return "JPL Horizons: " + line.strip()
    return "JPL Horizons returned no ephemeris for this request"


def horizons(params: dict, *, max_age_h: float = 1.0) -> str:
    q = {"format": "text", "CSV_FORMAT": "YES", **params}
    return net.fetch(HORIZONS, q, max_age_h=max_age_h, suffix="txt", check=_ok, timeout=180).decode()


def _table(text: str) -> list[list[str]]:
    body = text.split("$$SOE")[1].split("$$EOE")[0].strip()
    return [[c.strip() for c in row] for row in csv.reader(io.StringIO(body))]


def _limits(message: str) -> tuple[float | None, float | None]:
    """Parse 'No ephemeris ... prior to / after A.D. 1977-SEP-05 13:59' into JD."""
    out: list[float | None] = [None, None]
    m = re.search(r"(prior to|after) A\.D\. (\d{4})-([A-Z]{3})-(\d{2}) (\d{2}):(\d{2})", message)
    if m:
        month = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split().index(m[3]) + 1
        d0, d1 = erfa.cal2jd(int(m[2]), month, int(m[4]))
        jd = d0 + d1 + (int(m[5]) + int(m[6]) / 60.0) / 24.0
        out[0 if m[1] == "prior to" else 1] = float(jd)
    return out[0], out[1]


def _vector_query(command: str, center: str, extra: dict, plane: str = "ECLIPTIC") -> tuple[np.ndarray, np.ndarray]:
    text = horizons({"COMMAND": f"'{command}'", "EPHEM_TYPE": "VECTORS", "CENTER": f"'{center}'",
                     "OUT_UNITS": "KM-S", "REF_PLANE": plane, "REF_SYSTEM": "ICRF", "VEC_TABLE": "2",
                     "TIME_TYPE": "TDB", **extra}, max_age_h=6)
    rows = _table(text)
    t = np.array([float(r[0]) - JD_J2000 for r in rows])
    s = np.array([[float(x) for x in r[2:8]] for r in rows])
    return t, s


def vectors(command: str, center: str, t0: float, t1: float, intervals: int,
            plane: str = "ECLIPTIC") -> tuple[np.ndarray, np.ndarray]:
    """States (km, km/s) at evenly spaced TDB times (days from J2000). The span
    is clipped to what Horizons holds for the object (spacecraft, new objects).
    `plane` is ECLIPTIC (J2000) or FRAME (ICRF equator)."""
    for _ in range(3):
        try:
            return _vector_query(command, center, {"START_TIME": f"'JD{t0 + JD_J2000:.6f}'",
                                                   "STOP_TIME": f"'JD{t1 + JD_J2000:.6f}'",
                                                   "STEP_SIZE": f"'{intervals}'"}, plane)
        except net.UpstreamError as e:
            lo, hi = _limits(str(e))
            if lo is None and hi is None:
                raise
            if lo is not None:
                t0 = max(t0, lo - JD_J2000 + 0.01)
            if hi is not None:
                t1 = min(t1, hi - JD_J2000 - 0.01)
            if t1 <= t0:
                raise
    raise net.UpstreamError("JPL Horizons holds no ephemeris for this time span")


def vectors_at(command: str, center: str, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """States at chosen times, asked for in blocks of 40."""
    times = np.sort(np.asarray(times, float))
    parts = [_vector_query(command, center, {"TLIST": "'" + " ".join(f"{t + JD_J2000:.8f}" for t in chunk) + "'"})
             for chunk in (times[i:i + 40] for i in range(0, len(times), 40))]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def brightness_and_error(command: str, times) -> list[dict]:
    """Geocentric apparent magnitude and the 3-sigma sky-plane error ellipse at
    chosen TDB times. None where Horizons holds no value."""
    out = []
    for i in range(0, len(times), 40):
        chunk = " ".join(f"{t + JD_J2000:.6f}" for t in times[i:i + 40])
        text = horizons({"COMMAND": f"'{command}'", "EPHEM_TYPE": "OBSERVER", "CENTER": "'500@399'",
                         "TLIST": f"'{chunk}'", "TIME_TYPE": "TT", "QUANTITIES": "'9,37'"}, max_age_h=6)
        head = text.split("$$SOE")[0].rstrip().splitlines()
        names = next(line for line in reversed(head) if "Date__" in line)
        names = [c.strip() for c in next(csv.reader([names]))]
        for row in _table(text):
            value = {}
            for name, cell in zip(names, row):
                key = {"APmag": "mag", "T-mag": "mag", "SMAA_3sig": "major", "SMIA_3sig": "minor",
                       "Theta": "theta"}.get(name)
                if key:
                    try:
                        value[key] = float(cell)
                    except ValueError:
                        value[key] = None
            out.append({k: value.get(k) for k in ("mag", "major", "minor", "theta")})
    return out


ELEMENT_NAMES = ["eccentricity", "periapsis_km", "inclination_deg", "node_deg", "arg_periapsis_deg", "tp_jd",
                 "mean_motion_deg_s", "mean_anomaly_deg", "true_anomaly_deg", "semi_major_axis_km",
                 "apoapsis_km", "period_s"]


def elements(command: str, center: str, t: float) -> dict:
    """Osculating elements (J2000 ecliptic) about `center` at time t."""
    text = horizons({"COMMAND": f"'{command}'", "EPHEM_TYPE": "ELEMENTS", "CENTER": f"'{center}'",
                     "OUT_UNITS": "KM-S", "REF_PLANE": "ECLIPTIC", "START_TIME": f"'JD{t + JD_J2000:.4f}'",
                     "STOP_TIME": f"'JD{t + JD_J2000 + 0.01:.4f}'", "STEP_SIZE": "'1'"})
    row = _table(text)[0]
    return dict(zip(ELEMENT_NAMES, (float(x) for x in row[2:14])))


OBSERVE_COLUMNS = {"Date__(UT)__HR:MN": "utc", "R.A._(r-app)": "ra", "DEC_(r-app)": "dec", "Azi_(r-app)": "az",
                   "Elev_(r-app)": "el", "APmag": "mag", "T-mag": "mag", "r": "r_au", "delta": "delta_au",
                   "deldot": "range_rate_km_s", "1-way_down_LT": "light_min", "S-O-T": "elongation",
                   "S-T-O": "phase", "Cnst": "constellation", "R.A._(ICRF)": "ra_icrf", "DEC_(ICRF)": "dec_icrf"}


def observer(command: str, lon: float, lat: float, height_m: float, start: str, stop: str, step: str) -> list[dict]:
    """Topocentric apparent positions (with refraction) from JPL Horizons."""
    text = horizons({"COMMAND": f"'{command}'", "EPHEM_TYPE": "OBSERVER", "CENTER": "'coord@399'",
                     "SITE_COORD": f"'{lon:.4f},{lat:.4f},{height_m / 1000:.3f}'", "START_TIME": f"'{start}'",
                     "STOP_TIME": f"'{stop}'", "STEP_SIZE": f"'{step}'", "QUANTITIES": "'1,2,4,9,19,20,21,23,24,29'",
                     "ANG_FORMAT": "DEG", "APPARENT": "REFRACTED"}, max_age_h=1)
    head = text.split("$$SOE")[0].rstrip().splitlines()
    names = next(line for line in reversed(head) if "Date__(UT)" in line)
    names = [c.strip() for c in next(csv.reader([names]))]
    out = []
    for row in _table(text):
        item = {}
        for name, value in zip(names, row):
            key = OBSERVE_COLUMNS.get(name)
            if not key:
                continue
            if key in ("utc", "constellation"):
                item[key] = value
            else:
                try:
                    item[key] = float(value)
                except ValueError:
                    item[key] = None            # Horizons prints n.a. where a value is undefined
        out.append(item)
    return out


def lookup(text: str, group: str = "") -> list[dict]:
    params = {"sstr": text}
    if group:
        params["group"] = group
    return net.get_json(LOOKUP, params, max_age_h=24 * 30).get("result", [])


def sbdb(sstr: str, **extra) -> dict:
    return net.get_json(SBDB, {"sstr": sstr, **extra}, max_age_h=1)


def sbdb_full(designation: str) -> dict:
    return sbdb(designation, **{"phys-par": "1", "full-prec": "1", "discovery": "1", "cov": "mat"})


def close_approaches(**params) -> list[dict]:
    d = net.get_json(CAD, params, max_age_h=1)
    fields = d.get("fields", [])
    return [dict(zip(fields, row)) for row in d.get("data", [])]


def sentry(designation: str | None = None, **params) -> dict:
    if designation:
        params["des"] = designation
    return net.get_json(SENTRY, params, max_age_h=1)


def fireballs(limit: int = 30) -> list[dict]:
    d = net.get_json(FIREBALL, {"limit": limit, "req-loc": "true"}, max_age_h=1)
    return [dict(zip(d.get("fields", []), row)) for row in d.get("data", [])]
