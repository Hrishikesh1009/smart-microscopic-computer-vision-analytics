"""Newly spotted asteroids: JPL Scout for objects still awaiting confirmation,
and JPL's small-body database for near-Earth asteroids first seen recently.

An unconfirmed object has no single orbit. Scout samples many that fit the few
observations; this module keeps that spread, so the view can show it."""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone

import numpy as np

from nea_engine import core, engine

from . import jpl, net, solar

SCOUT = "https://ssd-api.jpl.nasa.gov/scout.api"
QUERY = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
MAX_AGE_H = 0.25                  # Scout recomputes as new observations arrive
LD_KM = 384_400.0
GAUSS_K = 0.01720209895           # rad/day for a = 1 au
ORBITS_DRAWN = 60


def _number(value) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _whole(value) -> int | None:
    x = _number(value)
    return None if x is None else int(x)


def size_range(h: float | None) -> tuple[float, float] | None:
    """Diameter in metres for albedo 0.25 (bright, small) to 0.05 (dark, large)."""
    if h is None:
        return None
    return tuple(1329.0 / math.sqrt(p) * 10 ** (-h / 5) * 1000 for p in (0.25, 0.05))


def summary(row: dict) -> dict:
    h = _number(row.get("H"))
    return {"name": row["objectName"], "rating": _whole(row.get("rating")), "neo": _whole(row.get("neoScore")),
            "pha": _whole(row.get("phaScore")), "earth_orbit": _whole(row.get("geocentricScore")),
            "observations": _whole(row.get("nObs")), "arc_days": _number(row.get("arc")), "h": h,
            "size_m": size_range(h), "mag": _number(row.get("Vmag")), "ld": _number(row.get("caDist")),
            "v_inf": _number(row.get("vInf")), "moid_au": _number(row.get("moid")),
            "unc_arcmin": _number(row.get("unc")), "unc_next_day_arcmin": _number(row.get("uncP1")),
            "ra": row.get("ra"), "dec": row.get("dec"), "elongation": _number(row.get("elong")),
            "rate": _number(row.get("rate")), "updated": row.get("lastRun")}


def _priority(s: dict):
    """Most worth looking at first: impact rating, then how close, then how recent."""
    return (-(s["rating"] if s["rating"] is not None else -1), s["ld"] if s["ld"] is not None else 1e9,
            "" if s["updated"] is None else "".join(chr(255 - ord(c)) for c in s["updated"]))


def objects() -> list[dict]:
    data = net.get_json(SCOUT, max_age_h=MAX_AGE_H)
    return sorted((summary(r) for r in data.get("data", [])), key=_priority)


def confirmed(days: int = 30, limit: int = 25) -> list[dict]:
    """Near-Earth asteroids whose first observation is within the last `days`."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    data = net.get_json(QUERY, {"fields": "pdes,full_name,first_obs,H,moid,pha", "sb-group": "neo",
                                "sb-cdata": '{"AND":["first_obs|GT|%s"]}' % since, "sort": "-first_obs",
                                "limit": limit}, max_age_h=6)
    fields = data.get("fields", [])
    out = []
    for row in data.get("data", []):
        r = dict(zip(fields, row))
        h = _number(r.get("H"))
        out.append({"des": r["pdes"], "name": r["full_name"].strip().strip("()"), "first_seen": r.get("first_obs"),
                    "size_m": size_range(h), "moid_au": _number(r.get("moid")), "pha": r.get("pha") == "Y"})
    return out


# ---------------------------------------------------------------- one object
def two_body(orbit: dict, jd: np.ndarray) -> np.ndarray:
    """Heliocentric ecliptic positions (au) on a Keplerian ellipse or hyperbola."""
    e, q = float(orbit["ec"]), float(orbit["qr"])
    node, peri, inc = (math.radians(float(orbit[k])) for k in ("om", "w", "inc"))
    a = q / (1.0 - e)
    m = GAUSS_K / abs(a) ** 1.5 * (np.asarray(jd, float) - float(orbit["tp"]))
    if e < 1:
        m = np.remainder(m + math.pi, 2 * math.pi) - math.pi
        x = m + e * np.sin(m) if e < 0.8 else np.full_like(m, math.pi) * np.sign(m + 1e-300)
        for _ in range(60):
            x = x - (x - e * np.sin(x) - m) / (1 - e * np.cos(x))
        px, py = a * (np.cos(x) - e), a * math.sqrt(1 - e * e) * np.sin(x)
    else:
        x = np.arcsinh(m / e)
        for _ in range(60):
            x = x - (e * np.sinh(x) - x - m) / (e * np.cosh(x) - 1)
        px, py = a * (np.cosh(x) - e), -a * math.sqrt(e * e - 1) * np.sinh(x)
    cn, sn, cw, sw, ci, si = (math.cos(node), math.sin(node), math.cos(peri), math.sin(peri), math.cos(inc),
                              math.sin(inc))
    p = np.array([cn * cw - sn * sw * ci, sn * cw + cn * sw * ci, sw * si])
    u = np.array([-cn * sw - sn * cw * ci, -sn * sw + cn * cw * ci, cw * si])
    return np.outer(px, p) + np.outer(py, u)


def elements_from_state(r: np.ndarray, v: np.ndarray, jd: float) -> dict:
    """Keplerian elements (Scout's names) of a heliocentric ecliptic state."""
    mu = GAUSS_K ** 2
    h = np.cross(r, v)
    node_vector = np.array([-h[1], h[0], 0.0])
    e_vector = np.cross(v, h) / mu - r / np.linalg.norm(r)
    e = float(np.linalg.norm(e_vector))
    q = float(h @ h / mu / (1.0 + e))
    node = math.atan2(node_vector[1], node_vector[0])
    along = node_vector / np.linalg.norm(node_vector)
    across = np.cross(h / np.linalg.norm(h), along)
    peri = math.atan2(e_vector @ across, e_vector @ along)
    true = math.atan2(np.cross(e_vector, r) @ h / np.linalg.norm(h), e_vector @ r)
    a = q / (1.0 - e)
    if e < 1:
        anomaly = 2 * math.atan2(math.sqrt(1 - e) * math.sin(true / 2), math.sqrt(1 + e) * math.cos(true / 2))
        mean = anomaly - e * math.sin(anomaly)
    else:
        anomaly = 2 * math.atanh(math.sqrt((e - 1) / (e + 1)) * math.tan(true / 2))
        mean = e * math.sinh(anomaly) - anomaly
    return {"ec": e, "qr": q, "om": math.degrees(node), "w": math.degrees(peri),
            "inc": math.degrees(math.acos(np.clip(h[2] / np.linalg.norm(h), -1, 1))),
            "tp": jd - mean * abs(a) ** 1.5 / GAUSS_K}


def states_now(samples: list[dict], t: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Sample orbits carried from their epoch to `t` by this project's
    integrator, as heliocentric ecliptic (au, au/day). A plain ellipse would be
    wrong for an object that has passed close to the Earth since its epoch."""
    to_ecliptic = solar.TO_ECLIPTIC
    eph = engine.ephemeris()
    out: list = [None] * len(samples)
    for epoch in {float(x["epoch"]) for x in samples}:
        members = [i for i, x in enumerate(samples) if float(x["epoch"]) == epoch]
        t0, h = epoch - jpl.JD_J2000, 2.0 ** -12        # exact next to a Julian date, so epoch ± h is too
        sun_r, sun_v, _ = eph.state(10, t0)
        states = []
        for i in members:
            before, here, after = two_body(samples[i], np.array([epoch - h, epoch, epoch + h]))
            states.append(np.concatenate([here @ to_ecliptic + sun_r, (after - before) / (2 * h) @ to_ecliptic + sun_v]))
        if abs(t - t0) > 1e-6:
            run = engine.propagator().run(t0, np.array(states), [core.NonGrav()] * len(states), t, outputs=[t],
                                          detect=False)
            states = run["states"][0]
        sun_r, sun_v, _ = eph.state(10, t)
        for i, state in zip(members, states):
            out[i] = (to_ecliptic @ (state[:3] - sun_r), to_ecliptic @ (state[3:] - sun_v))
    return out


def orbit_line(orbit: dict, jd_now: float, points: int = 121) -> np.ndarray:
    """An orbit as a polyline (au): the whole ellipse when the period is short,
    otherwise two years either side of now."""
    e, q = float(orbit["ec"]), float(orbit["qr"])
    if e < 0.98:
        period = 2 * math.pi / GAUSS_K * (q / (1 - e)) ** 1.5
        if period < 12 * 365.25:
            # even steps in eccentric anomaly: smooth at both ends of a long ellipse
            anomaly = np.linspace(-math.pi, math.pi, points)
            jd = float(orbit["tp"]) + (anomaly - e * np.sin(anomaly)) * period / (2 * math.pi)
            return two_body(orbit, jd)
    return two_body(orbit, jd_now + np.linspace(-730, 730, points))


def sky_to_space(ra_deg, dec_deg, range_au, earth_km: np.ndarray) -> np.ndarray:
    """Heliocentric ecliptic km from geocentric RA, Dec and distance."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    u = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)
    return earth_km + (u @ solar.TO_ECLIPTIC.T) * (np.asarray(range_au)[..., None] * jpl.AU_KM)


def _percentiles(x: np.ndarray, at=(5, 50, 95)) -> list[float] | None:
    return [float(v) for v in np.percentile(x, at)] if len(x) else None


def build_detail(eph: dict, orbits: dict, now: float | None = None) -> dict:
    """Turn Scout's ephemeris and orbit samples into positions and figures.
    A sample that would have hit the Earth before `now` is counted apart and is
    not drawn or marked as a danger."""
    block = eph["eph"][0]
    fields = eph["data-fields"]
    rows = block["data"]
    column = {name: np.array([float(r[i]) for r in rows]) for i, name in enumerate(fields)}
    when = datetime.strptime(block["time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    jd_utc = when.timestamp() / 86400.0 + 2440587.5
    t = float(core.utc_to_tdb(jd_utc))
    now = t if now is None else now
    earth = solar.heliocentric(399, np.array([t]))[0][0]
    cloud = sky_to_space(column["ra"], column["dec"], column["re"], earth)
    median = block["median"]
    nominal = sky_to_space(float(median["ra"]), float(median["dec"]), float(median["re"]), earth)

    samples = [dict(zip(orbits["fields"], r)) for r in orbits["data"]]
    hits = {}                                   # sample index -> when it would hit
    for s in samples:
        if int(s.get("impFlag") or 0):
            hits[int(s["idx"])] = float(s["tca"]) - jpl.JD_J2000
    ahead = {i for i, when_hit in hits.items() if when_hit > now}
    bound_to_sun = [s for s in samples if float(s["geoEcc"] or 1e99) >= 1.0]
    jd_now = t + jpl.JD_J2000
    # every orbit still heading for a hit (up to a dozen), then an even sample of the rest
    hitting = [s for s in bound_to_sun if int(s["idx"]) in ahead][:12]
    others = [s for s in bound_to_sun if int(s["idx"]) not in hits]
    step = max(1, len(others) // ORBITS_DRAWN)
    drawn = hitting + others[::step][:ORBITS_DRAWN - len(hitting)]
    lines = [np.round(orbit_line(elements_from_state(r, v, jd_now), jd_now) * jpl.AU_KM).tolist()
             for r, v in states_now(drawn, t)]

    passing = [s for s in samples if s.get("dca") not in (None, "") and s.get("tca") not in (None, "")]
    distance = np.array([float(s["dca"]) for s in passing]) * jpl.AU_KM
    date = np.array([float(s["tca"]) for s in passing]) - jpl.JD_J2000
    return {"t": t, "utc": block["time"],
            "cloud": {"p": np.round(cloud).tolist(), "impact": [int(int(i) in ahead) for i in column["idx"]]},
            "nominal": np.round(nominal).tolist(), "orbits": lines, "orbit_impact": [1] * len(hitting) + [0] * (len(lines) - len(hitting)),
            "samples": len(samples),
            "impactors": len(ahead), "past_impactors": len(hits) - len(ahead),
            "impact_t": [min(hits.values()), max(hits.values())] if hits else None,
            "earth_bound": len(samples) - len(bound_to_sun),
            "range_km": _percentiles(column["re"] * jpl.AU_KM),
            "vmag": _percentiles(column["vmag"]),
            "sky_spread_arcmin": _number(block.get("sigma-pos")),
            "approach": {"count": len(passing), "km": _percentiles(distance), "t": _percentiles(date)}}


def detail(name: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9]{1,12}", name):
        raise KeyError("that is not a Scout object name")
    eph = net.get_json(SCOUT, {"tdes": name, "eph-start": "now", "ranges": 1, "orbits": 1}, max_age_h=MAX_AGE_H)
    orbits = net.get_json(SCOUT, {"tdes": name, "orbits": 1}, max_age_h=MAX_AGE_H)
    if "eph" not in eph or "orbits" not in orbits:
        raise KeyError(f"Scout no longer lists {name!r}: it has been confirmed, identified or dropped")
    now = float(core.utc_to_tdb(datetime.now(timezone.utc).timestamp() / 86400.0 + 2440587.5))
    return {"summary": summary(orbits), **build_detail(eph, orbits["orbits"], now)}
