"""Stellar occultations for any body JPL has a trajectory for: JPL Horizons for
the object, Gaia DR4 for the stars, ../analysis/occultation_solver.py for the
geometry. The observing site is used only here, on this computer."""
from __future__ import annotations

import math
import re
import sys

import numpy as np

from nea_engine import engine

from . import ROOT, bodies, jpl, smallbody, solar

sys.path.insert(0, str(ROOT / "analysis"))
import occultation_solver as occ  # noqa: E402

AU_KM = jpl.AU_KM
MONTHS = (1, 3, 6, 12)
MAG_LIMITS = (10, 11, 12, 13, 14, 15)
TOO_CLOSE_AU = 0.002          # nearer than this the search would cover much of the sky
MAX_CONES = 2500
ARCSEC = math.pi / 648000.0


class Track:
    """JPL's trajectory as barycentric ICRF au and au/day (the solver's frame),
    with cubic Hermite interpolation and JPL's sky-plane uncertainty."""

    def __init__(self, t: np.ndarray, p: np.ndarray, v: np.ndarray):
        keep = np.concatenate([[True], np.diff(t) > 1e-7])
        self.t, self.p, self.v = t[keep], p[keep], v[keep]
        self.ellipses: dict[float, tuple[float, float, float]] = {}   # t -> 1-sigma (rad, rad), angle (rad)

    def __call__(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        i = np.clip(np.searchsorted(self.t, t) - 1, 0, len(self.t) - 2)
        h = self.t[i + 1] - self.t[i]
        s = (t - self.t[i]) / h
        s2, s3 = s * s, s * s * s
        a, b, c, d = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s, -2 * s3 + 3 * s2, s3 - s2
        r = (a[:, None] * self.p[i] + (b * h)[:, None] * self.v[i]
             + c[:, None] * self.p[i + 1] + (d * h)[:, None] * self.v[i + 1])
        v = (((6 * s2 - 6 * s) / h)[:, None] * self.p[i] + (3 * s2 - 4 * s + 1)[:, None] * self.v[i]
             + ((-6 * s2 + 6 * s) / h)[:, None] * self.p[i + 1] + (3 * s2 - 2 * s)[:, None] * self.v[i + 1])
        return r, v

    def position_covariance(self, t: float) -> np.ndarray | None:
        """The ellipse JPL gives for the event at t, as a 3x3 covariance (au^2)."""
        if not self.ellipses:
            return None
        near = min(self.ellipses, key=lambda x: abs(x - t))
        if abs(near - t) > 0.05:
            return None
        major, minor, theta = self.ellipses[near]
        earth = occ.earth_states([t])[0][0]
        away = self(t)[0][0] - earth
        dist = np.linalg.norm(away)
        east, north = occ.plane_axes(away / dist)
        # theta runs from increasing RA towards increasing Dec
        a = math.cos(theta) * east + math.sin(theta) * north
        b = -math.sin(theta) * east + math.cos(theta) * north
        return dist * dist * (major * major * np.outer(a, a) + minor * minor * np.outer(b, b))


def _states(command: str, t0: float, t1: float, step: float):
    n = max(2, int(math.ceil((t1 - t0) / step)))
    t, s = jpl.vectors(command, "500@0", t0, t1, n, plane="FRAME")
    return t, s[:, :3] / AU_KM, s[:, 3:] / AU_KM * 86400.0


def _distance(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.linalg.norm(p - occ.earth_states(t)[0], axis=1)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    return [(int(g[0]), int(g[-1])) for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)] if len(idx) else []


def trajectory(command: str, t0: float, t1: float) -> Track:
    """Six-hourly samples, finer wherever the object comes near the Earth."""
    t, p, v = _states(command, t0, t1, 0.25)
    for limit, step, pad in ((0.1, 1 / 24, 0.5), (0.02, 1 / 144, 0.1), (0.003, 1 / 1440, 0.02)):
        for first, last in _runs(_distance(t, p) < limit)[:6]:
            a, b = max(t[first] - pad, t[0]), min(t[last] + pad, t[-1])
            tt, pp, vv = _states(command, a, b, step)
            keep = (t < tt[0]) | (t > tt[-1])
            t = np.concatenate([t[keep], tt])
            order = np.argsort(t)
            p = np.concatenate([p[keep], pp])[order]
            v = np.concatenate([v[keep], vv])[order]
            t = t[order]
    return Track(t, p, v)


def time_grid(track: Track, t0: float, t1: float) -> np.ndarray:
    """Times for the sky track: 14 minutes apart, closer during near approaches."""
    grid = np.arange(t0, t1, 0.01)
    dist = _distance(grid, track(grid)[0])
    extra = [grid]
    for limit, step in ((0.03, 0.001), (0.005, 0.0002)):
        for first, last in _runs(dist < limit):
            extra.append(np.arange(grid[first] - 0.01, grid[last] + 0.01, step))
    out = np.unique(np.concatenate(extra + [[t1]]))
    return out[(out >= t0) & (out <= t1)]


def body(ident: str) -> dict:
    """Name, Horizons command and size of an occulting body."""
    kind, key = bodies.parse(ident)
    if kind == "sb":
        d = smallbody.fetch(key)
        phys = {p["name"]: p.get("value") for p in d.get("phys_par", [])}
        if phys.get("diameter"):
            size, source = float(phys["diameter"]), "measured (JPL)"
        elif smallbody.is_comet(d):
            raise ValueError("no nucleus size is known for this comet, so its shadow cannot be drawn")
        elif phys.get("H"):
            size = 1329.0 / math.sqrt(0.14) * 10 ** (-float(phys["H"]) / 5)
            source = "estimated from its brightness (albedo 0.14 assumed); it could be 0.75 to 1.7 times this"
        else:
            raise ValueError("neither a size nor a brightness is known for this object")
        return {"name": d["object"]["fullname"].strip(), "command": smallbody.command(d), "diameter_km": size,
                "diameter_source": source, "key": d["object"]["des"]}
    if ident == "planet:999" or (kind == "moon" and ident != "moon:301"):
        radii = solar.radii(int(key))
        if not radii:
            raise ValueError("no measured size is held for this body")
        sheet = bodies.data_sheet(key)
        m = re.search(r"Revised:.*?\s{2,}([A-Za-z][\w\- ]*?)\s*(?:/|\s{2,})", sheet)
        name = next((n for n, naif, *_ in solar.PLANETS if naif == int(key)), None) or (m[1].strip() if m else ident)
        return {"name": name, "command": key, "diameter_km": 2.0 * radii[0], "diameter_source": "measured (IAU)",
                "key": key}
    raise ValueError("occultations are computed for asteroids, comets, Pluto and the moons of other planets")


def chance(miss_km: float, radius_km: float, sigma_km: float | None) -> float | None:
    """Probability that the true path covers a site `miss_km` across from the
    predicted centre line, for a Gaussian cross-track error."""
    if sigma_km is None:
        return None
    if sigma_km <= 0:
        return 1.0 if miss_km <= radius_km else 0.0
    cdf = lambda x: 0.5 * (1.0 + math.erf(x / (sigma_km * math.sqrt(2.0))))
    return cdf(miss_km + radius_km) - cdf(miss_km - radius_km)


def ground_distance(lon_line, lat_line, lon: float, lat: float) -> float | None:
    """Great-circle km from a site to the nearest point of a line."""
    lo, la = np.radians(np.asarray(lon_line, float)), np.radians(np.asarray(lat_line, float))
    ok = np.isfinite(lo) & np.isfinite(la)
    if not ok.any():
        return None
    lo, la = lo[ok], la[ok]
    lo0, la0 = math.radians(lon), math.radians(lat)
    h = np.sin((la - la0) / 2) ** 2 + np.cos(la) * math.cos(la0) * np.sin((lo - lo0) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1))).min())


def _moon(t: float, star: np.ndarray) -> tuple[float, float]:
    """Angle from the Moon to the star (deg) and the Moon's lit fraction."""
    eph = engine.ephemeris()
    earth = np.asarray(eph.state(399, t)[0])
    moon, sun = np.asarray(eph.state(301, t)[0]) - earth, np.asarray(eph.state(10, t)[0]) - earth
    moon, sun = moon / np.linalg.norm(moon), sun / np.linalg.norm(sun)
    return float(np.degrees(np.arccos(np.clip(moon @ star, -1, 1)))), float((1 - moon @ sun) / 2)


def _paths(track: Track, event: dict, sil, lon: float, lat: float) -> tuple[dict, float | None]:
    """The shadow's centre, edges and 1-sigma edges as [lon, lat] points, and how
    far the centre line comes to the site."""
    # long enough to cross the Earth, however slowly the shadow moves
    half = min(7000.0 / event["speed_km_s"], 6 * 3600.0)
    ground = occ.ground_track(track, event, sil, step_s=max(0.5, half / 9000.0), half_span_s=half)
    out = {}
    for name, (lo, la, _) in ground["lines"].items():
        ok = np.flatnonzero(np.isfinite(lo))
        if len(ok):
            ok = ok[np.linspace(0, len(ok) - 1, min(len(ok), 160)).astype(int)]
            out[name] = [[round(float(lo[i]), 4), round(float(la[i]), 4)] for i in ok]
    return out, ground_distance(*ground["lines"]["centre"][:2], lon, lat)


def predict(ident: str, *, start: float, months: int, gmax: float, lat: float, lon: float, height: float = 0.0,
            near_km: float = 500.0, progress=lambda f, m: None) -> dict:
    if months not in MONTHS or gmax not in MAG_LIMITS:
        raise ValueError(f"months must be one of {MONTHS} and the star limit one of {MAG_LIMITS}")
    progress(0.02, "reading the orbit and size from JPL")
    b = body(ident)
    end = start + months * 30.4375
    progress(0.05, "downloading JPL's trajectory")
    track = trajectory(b["command"], start - 1.0, end + 1.0)
    grid = time_grid(track, max(start, track.t[0] + 0.5), min(end, track.t[-1] - 0.5))
    notes = []
    progress(0.1, "computing its path across the sky")
    u, dist = occ.astrometric_track(track, grid)
    far = dist > TOO_CLOSE_AU
    if not far.all():
        notes.append(f"Times when it is within {TOO_CLOSE_AU * AU_KM:,.0f} km of the Earth are left out: the search "
                     "would cover too much of the sky.")
    events, stars = [], []
    for first, last in _runs(far):
        piece = slice(first, last + 1)
        if last - first < 2:
            continue

        def log(message: str) -> None:
            found = re.search(r"queried (\d+)/(\d+) cones, (\d+) stars", message)
            if found:
                done, total, n = (int(x) for x in found.groups())
                progress(0.12 + 0.55 * done / total, f"searching Gaia DR4: {n:,} stars along the path so far")
            cones = re.search(r"(\d+) search cones", message)
            if cones and int(cones[1]) > MAX_CONES:
                raise ValueError("it crosses too much sky in this period: choose fewer months")

        progress(0.12, "searching the Gaia DR4 star catalogue")
        found = occ.query_stars(u[piece], dist[piece], gmax, log=log)
        stars += found
        progress(0.7, f"matching {len(found):,} stars against the path")
        # a shadow reaches the Earth if its axis passes within an Earth radius plus its own
        events += occ.find_events(track, found, grid[piece], u[piece], dist[piece], log=lambda *_: None,
                                  reach_km=6500.0 + b["diameter_km"] / 2.0)
    events = [e for e in events if start <= e["t"] <= end]
    events.sort(key=lambda e: e["t"])
    progress(0.75, f"checking which of {len(events)} shadows can be seen")
    sil = occ.Silhouette(b["key"], b["diameter_km"])
    radius = b["diameter_km"] / 2.0
    occ.add_visibility(track, events)

    # near the site: star up, sky dark, and the shadow passing close
    la, lo = math.radians(lat), math.radians(lon)
    zenith = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    near = []
    for e in events:
        matrix = occ.itrs_matrix(np.array([e["t"]]))[0]
        alt = math.degrees(math.asin(float(np.clip(zenith @ (matrix.T @ e["s"]), -1, 1))))
        sun = occ.sun_altitude(e["t"], lon, lat)
        if alt < 5.0 or sun > -6.0:
            continue
        contact = occ.observer_contact(track, e, sil, lon, lat, height)
        if contact["miss_km"] <= near_km + radius:
            near.append((e, contact, alt, sun))
    listed_near = near[:60]          # `miss` is measured square to the star, so it never exceeds the ground distance
    if len(near) > len(listed_near):
        notes.append(f"Only the first {len(listed_near)} of {len(near)} events near the site are listed.")
    observable = [e for e in events if e["observable"]]
    others = sorted(observable, key=lambda e: float(e["star"]["phot_g_mean_mag"]))[:25]
    others.sort(key=lambda e: e["t"])

    wanted = {id(e): e for e, *_ in listed_near} | {id(e): e for e in others}
    chosen = sorted(wanted.values(), key=lambda e: e["t"])
    progress(0.8, "asking JPL for its brightness and position uncertainty")
    extra = jpl.brightness_and_error(b["command"], [e["t"] for e in chosen]) if chosen else []
    for e, x in zip(chosen, extra):
        e["mag"] = x["mag"]
        if x["major"] is not None:
            track.ellipses[e["t"]] = (x["major"] / 3 * ARCSEC, x["minor"] / 3 * ARCSEC, math.radians(x["theta"]))

    done: dict[int, dict] = {}
    for i, e in enumerate(chosen):
        progress(0.82 + 0.17 * i / max(1, len(chosen)), f"drawing shadow path {i + 1} of {len(chosen)}")
        ends = e["t"] + np.array([-1.0, 1.0]) / 86400.0
        across = occ.shadow_motion(track, e, ends, occ.earth_states(ends)[0])[1]
        sigma = occ.cross_track_sigma_km(track, e, across)
        g = float(e["star"]["phot_g_mean_mag"])
        ruwe = float(e["star"].get("ruwe") or 0)
        angle, lit = _moon(e["t"], e["s"])
        ra, dec = occ.radec(e["s"])
        lines, ground_km = _paths(track, e, sil, lon, lat)
        out = {"t": e["t"], "utc": engine.utc_iso(e["t"], 0), "star": f"Gaia DR4 {e['star']['source_id']}",
               "g": round(g, 2), "star_ra": round(float(np.degrees(ra)), 5), "star_dec": round(float(np.degrees(dec)), 5),
               "duration_s": 2 * radius / e["speed_km_s"], "speed_km_s": e["speed_km_s"], "sigma_km": sigma,
               "drop_mag": None if e.get("mag") is None else 2.5 * math.log10(1 + 10 ** (0.4 * (e["mag"] - g))),
               "moon_deg": angle, "moon_lit": lit, "observable": e["observable"], "lines": lines, "ground_km": ground_km,
               "double": ruwe > 1.4}
        if "best_site" in e:
            out["best"] = e["best_site"]
        done[id(e)] = out

    near_out = []
    for e, contact, alt, sun in listed_near:
        item = dict(done[id(e)])
        km = item["ground_km"]
        if not contact["occulted"] and km is not None and km > near_km:
            continue
        item.update(at_site={"utc": contact["closest_utc"], "miss_km": contact["miss_km"], "ground_km": km,
                             "covered": contact["occulted"], "star_alt": alt, "sun_alt": sun,
                             "chance": chance(contact["miss_km"], radius, item["sigma_km"])})
        near_out.append(item)
    if done and all(x["duration_s"] < 0.1 for x in done.values()):
        notes.append("Each of these lasts under a tenth of a second: it takes a fast photometer to record one, and an "
                     "ordinary video camera would probably miss it.")
    if any(x["double"] for x in done.values()):
        notes.append("Stars marked as possibly double have a poor single-star fit in Gaia, so their position, and "
                     "with it the path, may be further off than stated.")
    return {"id": ident, "name": b["name"], "diameter_km": b["diameter_km"], "diameter_source": b["diameter_source"],
            "start": engine.utc_iso(start, 0), "end": engine.utc_iso(end, 0), "months": months, "gmax": gmax,
            "site": {"lat": lat, "lon": lon, "height": height}, "near_km": near_km, "stars": len(stars),
            "events": len(events), "observable": len(observable), "near": near_out,
            "elsewhere": [done[id(e)] for e in others], "notes": notes}
