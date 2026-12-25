#!/usr/bin/env python3
"""Stellar occultation predictor (blueprint section 10): asteroid sky track,
Gaia DR4 stars, Besselian fundamental plane, WGS84 ground track, 3-D shape
silhouette, 1-sigma limits and disappearance/reappearance times.

    python analysis/occultation_solver.py --target 99942 --start 2027-01-01 --months 6
    python analysis/occultation_solver.py --target 99942 --start 2021-03-05 --months 0.1 \
        --observer -142.6 37.3 100

Method notes
  * The star search radius follows from the horizontal parallax of the asteroid
    (8.794 arcsec per au of distance); a fixed 2 arcsec would miss almost every
    event of a near-Earth object.
  * Stellar aberration cancels between star and asteroid. The difference in
    solar light deflection does not, and is applied.
  * The shadow is evaluated at the observer's reception time t: the asteroid is
    taken at t - L/c, where L is its distance along the line to the star.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import erfa
import numpy as np
from shapely.geometry import LineString, MultiPoint, Polygon
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
from nea_engine import PROJECT_ROOT, core, engine, ingest, spin  # noqa: E402
from nea_engine import thermophysics as tp  # noqa: E402

AU_KM = core.AU_KM
C_AUD = core.C_AUD
MAS = np.pi / (180 * 3600 * 1000)
ARCSEC = np.pi / (180 * 3600)
PARALLAX_1AU = 8.794143 * ARCSEC
WGS84_A, WGS84_F = 6378.137, 1.0 / 298.257223563


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def radec(u):
    return np.arctan2(u[..., 1], u[..., 0]) % (2 * np.pi), np.arcsin(np.clip(u[..., 2], -1, 1))


@dataclass
class Orbit:
    """A trajectory with dense output and (optionally) its covariance."""
    traj: object
    epoch: float
    covariance: np.ndarray | None   # 7x7 at epoch (state, A2)
    ng: object
    state: np.ndarray
    label: str

    def __call__(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        r, v = self.traj.eval(t)
        return r, v

    def position_covariance(self, t: float) -> np.ndarray | None:
        if self.covariance is None:
            return None
        res = engine.propagator().run(self.epoch, self.state, [self.ng], t, outputs=[t], variational=True)
        phi = res["partials"][0][:3, :]
        return phi @ self.covariance @ phi.T


def make_orbit(state, epoch, ng, t0, t1, covariance=None, label="jpl") -> Orbit:
    prop = engine.propagator()
    start = prop.run(epoch, state, [ng], t0, outputs=[t0])["states"][0, 0, :]
    res = prop.run(t0, start, [ng], t1, keep_trajectory=True, detect=False)
    return Orbit(res["trajectory"], epoch, covariance, ng, np.asarray(state), label)


def earth_states(t):
    eph = engine.ephemeris()
    out = np.array([np.concatenate(eph.state(399, x)[:2]) for x in np.atleast_1d(t)])
    return out[:, :3], out[:, 3:]


def sun_positions(t):
    eph = engine.ephemeris()
    return np.array([eph.state(10, x)[0] for x in np.atleast_1d(t)])


def deflection_shift(ast, obs, sun):
    """catalogue direction minus geometric direction of the asteroid (solar
    deflection of a source at finite distance, relative to a distant star)."""
    p, q, e = unit(ast - obs), unit(ast - sun), unit(obs - sun)
    em = np.linalg.norm(obs - sun, axis=-1, keepdims=True)
    srs = 2.0 * core.GM_SUN / C_AUD ** 2

    def bend(s):
        w = srs / em / np.maximum(np.sum(s * (s + e), axis=-1, keepdims=True), 1e-6)
        return w * np.cross(p, np.cross(e, s))

    return unit(p + bend(q) - bend(p)) - p


def astrometric_track(orbit: Orbit, t):
    """Geocentric light-time corrected direction and distance, as catalogued."""
    re, _ = earth_states(t)
    lt = np.zeros(len(t))
    for _ in range(3):
        ra, _ = orbit(t - lt)
        d = np.linalg.norm(ra - re, axis=1)
        lt = d / C_AUD
    u = unit(ra - re)
    return unit(u + deflection_shift(ra, re, sun_positions(t))), d


# ---------------------------------------------------------------------- stars
def query_stars(u_track: np.ndarray, dist: np.ndarray, gmax: float, seg_deg: float = 0.2,
                per_job: int = 60, log=print) -> list[dict]:
    """Gaia DR4 stars within reach of the track: cones along it whose radius
    covers the Earth's parallax there, plus 60 arcsec for proper motion."""
    cones = []
    i = 0
    while i < len(u_track):
        j = i
        while j + 1 < len(u_track) and np.degrees(np.arccos(np.clip(u_track[i] @ u_track[j + 1], -1, 1))) < seg_deg:
            j += 1
        mid = unit(u_track[i:j + 1].mean(axis=0))
        half = np.max(np.arccos(np.clip(u_track[i:j + 1] @ mid, -1, 1)))
        pad = PARALLAX_1AU / dist[i:j + 1].min() + 60 * ARCSEC
        ra, dec = radec(mid)
        cones.append((np.degrees(ra), np.degrees(dec), float(np.degrees(half + pad))))
        i = j + 1
    log(f"  {len(cones)} search cones along the track")
    stars: dict[str, dict] = {}
    for k in range(0, len(cones), per_job):
        clause = " OR ".join(
            f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a:.6f},{b:.6f},{r:.6f}))" for a, b, r in cones[k:k + per_job])
        adql = ("SELECT source_id, ref_epoch, ra, dec, ra_error, dec_error, parallax, pmra, pmdec, "
                f"phot_g_mean_mag, ruwe FROM gaiadr4.gaia_source WHERE phot_g_mean_mag < {gmax} AND ({clause})")
        path = ingest.cached(f"gaia/{hashlib.sha1(adql.encode()).hexdigest()}.json",
                             lambda: json.dumps(ingest.gaia_tap(adql)).encode())
        for row in json.loads(path.read_text()):
            stars[row["source_id"]] = row
        log(f"  queried {min(k + per_job, len(cones))}/{len(cones)} cones, {len(stars)} stars")
    return list(stars.values())


def star_directions(stars: list[dict], t, earth_bary) -> np.ndarray:
    """Barycentric-to-observer directions at day(s) t, with proper motion and
    annual parallax. `t` and `earth_bary` broadcast against the star list."""
    def col(name):
        return np.array([float(s[name]) if s.get(name) not in (None, "", "null") else 0.0 for s in stars])

    ra, dec = np.radians(col("ra")), np.radians(col("dec"))
    pmra, pmdec = col("pmra") * MAS, col("pmdec") * MAS      # rad/yr, pmra includes cos(dec)
    plx = np.maximum(col("parallax"), 0.0) * MAS             # rad at 1 au
    years = (2000.0 + np.asarray(t) / 365.25) - col("ref_epoch")
    p = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)
    east = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], axis=-1)
    north = np.stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], axis=-1)
    u = p + (pmra * years)[:, None] * east + (pmdec * years)[:, None] * north - plx[:, None] * earth_bary
    return unit(u)


# ------------------------------------------------------------ fundamental plane
def plane_axes(s):
    east = unit(np.cross([0.0, 0.0, 1.0], s))
    north = np.cross(s, east)
    return east, north


def shadow_offset(orbit: Orbit, t: np.ndarray, obs: np.ndarray, s: np.ndarray):
    """Asteroid centre relative to the observer->star line (au), at reception
    times t for observer positions obs. Returns (offset, distance_along_line)."""
    sun = sun_positions(t)
    L = np.zeros(len(t))
    for _ in range(3):
        ra, _ = orbit(t - L / C_AUD)
        L = np.sum((ra - obs) * s, axis=1)
    s_eff = unit(s - deflection_shift(ra, obs, sun))  # geometric line that appears to hit the star
    rel = ra - obs
    L = np.sum(rel * s_eff, axis=1)
    return rel - L[:, None] * s_eff, L


def find_events(orbit: Orbit, stars: list[dict], t_grid: np.ndarray, u_track: np.ndarray, dist: np.ndarray,
                log=print, reach_km: float = 6500.0) -> list[dict]:
    """Geocentric closest approaches whose shadow axis can touch the Earth."""
    events = []
    if not stars:
        return events
    mid = 0.5 * (t_grid[0] + t_grid[-1])
    re_mid, _ = earth_states([mid])
    s_mid = star_directions(stars, mid, re_mid[0])
    reach = PARALLAX_1AU / dist + 3 * ARCSEC
    # coarse match: chord distance between each star and each track segment
    seg_a, seg_b = u_track[:-1], u_track[1:]
    d = seg_b - seg_a
    dd = np.maximum(np.sum(d * d, axis=1), 1e-30)
    seg_reach = np.maximum(reach[:-1], reach[1:])
    for k, s in enumerate(s_mid):
        frac = np.clip(np.sum((s - seg_a) * d, axis=1) / dd, 0, 1)
        miss = np.linalg.norm(seg_a + frac[:, None] * d - s, axis=1)
        inside = miss < seg_reach + 60 * ARCSEC
        if not inside.any():
            continue
        idx = np.flatnonzero(inside)
        for group in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            best = group[np.argmin(miss[group])]
            t = t_grid[best] + frac[best] * (t_grid[best + 1] - t_grid[best])
            events.extend(refine_event(orbit, stars[k], t, t_grid[1] - t_grid[0], reach_km))
    log(f"  {len(events)} events with the shadow axis within one Earth radius")
    return sorted(events, key=lambda e: e["t"])


def refine_event(orbit: Orbit, star: dict, t: float, window: float, reach_km: float = 6500.0) -> list[dict]:
    """Time of closest approach of the shadow axis to the geocentre."""
    for _ in range(6):
        ts = np.array([t - 1e-4, t, t + 1e-4])
        re, _ = earth_states(ts)
        s = star_directions([star] * 3, t, re[1])
        off, _ = shadow_offset(orbit, ts, re, s)
        rate = (off[2] - off[0]) / 2e-4
        step = -(off[1] @ rate) / (rate @ rate)
        t += float(np.clip(step, -window, window))
        if abs(step) < 1e-7:
            break
    re, _ = earth_states([t])
    s = star_directions([star], t, re[0])[0]
    off, L = shadow_offset(orbit, np.array([t]), re, s[None, :])
    miss_km = float(np.linalg.norm(off[0]) * AU_KM)
    if L[0] <= 0 or miss_km > reach_km or not np.isfinite(miss_km):
        return []
    return [{"t": float(t), "star": star, "s": s, "miss_km": miss_km, "distance_au": float(L[0]),
             "speed_km_s": float(np.linalg.norm(rate) * AU_KM / 86400.0)}]


# ---------------------------------------------------------------- Earth, shape
def itrs_matrix(t_days: np.ndarray):
    """GCRS<-ITRS matrices at TDB times (days from J2000), interpolated."""
    eop = engine.eop_table()
    knots = np.linspace(t_days.min() - 1e-3, t_days.max() + 1e-3,
                        max(3, int((t_days.max() - t_days.min()) * 8640) + 3))  # 10 s: error < 1 m
    mats = np.array([core.itrs_to_gcrs_matrix(float(core.tdb_to_utc(x)), eop) for x in knots])
    out = np.empty((len(t_days), 3, 3))
    for i in range(3):
        for j in range(3):
            out[:, i, j] = np.interp(t_days, knots, mats[:, i, j])
    return out


def ground_points(plane_km: np.ndarray, t: np.ndarray, s: np.ndarray, mats: np.ndarray, orbit=None):
    """Where the line {plane point + z s} meets the WGS84 ellipsoid on the star side.

    plane_km: (n,3) geocentric fundamental-plane point (km, GCRS vectors).
    With `orbit`, the point is corrected for light time: a site z km nearer the
    star sees the asteroid z/c later, when it has moved by v z/c.
    Returns lon, lat (deg; NaN where the line misses) and the star altitude."""
    if orbit is not None:
        first = _intersect(plane_km, s, mats)[1]
        _, v = orbit(t)
        v_km_s = v * AU_KM / 86400.0
        v_perp = v_km_s - (v_km_s @ s)[:, None] * s
        plane_km = plane_km + v_perp * (np.nan_to_num(first) / (C_AUD * AU_KM / 86400.0))[:, None]
    x, _ = _intersect(plane_km, s, mats)
    d = np.einsum("nji,j->ni", mats, s)
    lon = np.degrees(np.arctan2(x[:, 1], x[:, 0]))
    lat = np.degrees(np.arctan2(x[:, 2], (1 - WGS84_F) ** 2 * np.hypot(x[:, 0], x[:, 1])))
    la, lo = np.radians(lat), np.radians(lon)
    zen = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)
    alt = np.degrees(np.arcsin(np.clip(np.sum(zen * d, axis=1), -1, 1)))
    return lon, lat, alt


def _intersect(plane_km: np.ndarray, s: np.ndarray, mats: np.ndarray):
    """ITRS intersection points (NaN where missed) and distance z along s."""
    p = np.einsum("nji,nj->ni", mats, plane_km)          # to ITRS
    d = np.einsum("nji,j->ni", mats, s)
    k = np.array([1.0, 1.0, 1.0 / (1.0 - WGS84_F)])
    pk, dk = p * k, d * k
    a = np.sum(dk * dk, axis=1)
    b = np.sum(pk * dk, axis=1)
    c = np.sum(pk * pk, axis=1) - WGS84_A ** 2
    disc = b * b - a * c
    z = np.where(disc > 0, (-b + np.sqrt(np.maximum(disc, 0.0))) / a, np.nan)
    return p + z[:, None] * d, z


class Silhouette:
    """Projected outline of the shape model on the fundamental plane (km)."""

    def __init__(self, target: str, diameter_km: float | None = None):
        """With `diameter_km` the outline is a circle of that size, for any body."""
        self.body = None if diameter_km else {"99942": tp.APOPHIS, "101955": tp.BENNU}.get(target)
        if not (diameter_km or self.body):
            raise ValueError(f"no shape model for {target!r}: give its diameter")
        self.diameter_km = diameter_km or self.body.diameter_km
        self.mesh = self.body.mesh() if self.body else None
        self.oriented = bool(self.body) and target == "99942"
        self._spin0 = spin.initial_state(spin.APOPHIS_TUMBLER) if self.oriented else None

    def attitude(self, t: float) -> np.ndarray:
        t0, q0, w0, _ = self._spin0
        if abs(t - t0) < 1e-6:
            return spin.matrix(q0)
        res = spin.free_spin(spin.APOPHIS_TUMBLER, q0, w0, t0, t, 600.0, 10 ** 9)
        return spin.matrix(res["q"][-1])

    def polygon(self, t: float, s: np.ndarray):
        if not self.oriented:  # rotation phase unknown: circle of equal area
            return MultiPoint([(0.0, 0.0)]).buffer(self.diameter_km / 2, 128)
        east, north = plane_axes(s)
        v = self.mesh.vertices
        v = v @ self.attitude(t).T
        xy = np.stack([v @ east, v @ north], axis=1)
        tris = [Polygon(xy[f]) for f in self.mesh.faces]
        return unary_union([p for p in tris if p.area > 1e-12]).buffer(1e-7)


def cross_extent(poly, along: np.ndarray) -> tuple[float, float]:
    """Extent of the outline perpendicular to the shadow motion (km)."""
    across = np.array([-along[1], along[0]])
    pts = np.asarray(poly.exterior.coords if poly.geom_type == "Polygon" else poly.convex_hull.exterior.coords)
    p = pts @ across
    return float(p.min()), float(p.max())


def shadow_motion(orbit: Orbit, event: dict, t: np.ndarray, re: np.ndarray):
    """Unit vectors along and across the shadow's path in the fundamental plane."""
    s = event["s"]
    off, _ = shadow_offset(orbit, t, re, np.tile(s, (len(t), 1)))
    east, north = plane_axes(s)
    vel = np.array([(off[-1] - off[0]) @ east, (off[-1] - off[0]) @ north])
    along = vel / np.linalg.norm(vel)
    return along, -along[1] * east + along[0] * north


def cross_track_sigma_km(orbit: Orbit, event: dict, across: np.ndarray) -> float | None:
    """1-sigma across the path, from the orbit covariance and the star position."""
    cov = orbit.position_covariance(event["t"])
    if cov is None:
        return None
    star_err = np.hypot(float(event["star"].get("ra_error") or 0), float(event["star"].get("dec_error") or 0))
    star_km = star_err * MAS * event["distance_au"] * AU_KM
    return float(np.hypot(np.sqrt(across @ cov[:3, :3] @ across) * AU_KM, star_km))


# ------------------------------------------------------------------- products
def ground_track(orbit: Orbit, event: dict, sil: Silhouette, step_s: float = 0.05,
                 half_span_s: float | None = None) -> dict:
    """Centre line, shadow limits and 1-sigma limits on the ground."""
    t_mid, s = event["t"], event["s"]
    speed = event["speed_km_s"]
    span = half_span_s or min(7000.0 / speed, 1800.0)
    t = t_mid + np.arange(-span, span + step_s, step_s) / 86400.0
    re = earth_states(t[::200])[0] if len(t) > 200 else earth_states(t)[0]
    base = t[::200] if len(t) > 200 else t
    re = np.stack([np.interp(t, base, re[:, i]) for i in range(3)], axis=1) if len(t) > 200 else re
    # the Earth moves 6 km in 0.2 s: use exact ephemeris positions where it matters
    re = earth_states(t)[0] if len(t) <= 20000 else re
    off, _ = shadow_offset(orbit, t, re, np.tile(s, (len(t), 1)))
    off_km = off * AU_KM
    along, across_vec = shadow_motion(orbit, event, t[[0, -1]], re[[0, -1]])
    poly = sil.polygon(t_mid, s)
    lo_km, hi_km = cross_extent(poly, along)
    sigma_km = cross_track_sigma_km(orbit, event, across_vec)
    mats = itrs_matrix(t)
    lines = {"centre": 0.0, "limit_a": lo_km, "limit_b": hi_km}
    if sigma_km is not None:
        lines.update({"sigma_a": lo_km - sigma_km, "sigma_b": hi_km + sigma_km})
    outline = poly if poly.geom_type == "Polygon" else poly.convex_hull
    out = {"t": t, "half_width_km": (hi_km - lo_km) / 2, "width_km": hi_km - lo_km, "cross_sigma_km": sigma_km,
           "lines": {}, "motion_east_north": [float(along[0]), float(along[1])],
           "outline_km": [[round(float(x), 4), round(float(y), 4)] for x, y in outline.exterior.coords]}
    for name, shift in lines.items():
        lon, lat, alt = ground_points(off_km + shift * across_vec, t, s, mats, orbit)
        out["lines"][name] = (lon, lat, alt)
    return out


def observer_contact(orbit: Orbit, event: dict, sil: Silhouette, lon: float, lat: float, height_m: float) -> dict:
    """Disappearance / reappearance for one site, and the miss distance."""
    s = event["s"]
    itrs = erfa.gd2gc(1, np.radians(lon), np.radians(lat), height_m) / 1000.0
    eop = engine.eop_table()

    def offsets(ts):
        jd = np.array([float(core.tdb_to_utc(x)) for x in ts])
        site, _ = core.site_gcrs(jd, itrs, eop)
        obs = earth_states(ts)[0] + site
        off, L = shadow_offset(orbit, ts, obs, np.tile(s, (len(ts), 1)))
        return off * AU_KM, L

    t = event["t"]
    for _ in range(8):
        off, _ = offsets(np.array([t - 2e-5, t, t + 2e-5]))
        rate = (off[2] - off[0]) / 4e-5
        step = -(off[1] @ rate) / (rate @ rate)
        t += float(step)
        if abs(step) < 1e-9:
            break
    off, _ = offsets(np.array([t - 1.0 / 86400, t, t + 1.0 / 86400]))
    east, north = plane_axes(s)
    rel = np.stack([off @ east, off @ north], axis=1)     # asteroid relative to observer
    poly = sil.polygon(t, s)
    # the observer moves through the outline along -rel
    path = -rel
    vel = (path[2] - path[0]) / 2.0                        # km/s
    far = max(2.0 / np.linalg.norm(vel), 1e-3)
    line = LineString([path[1] - vel * far, path[1] + vel * far])
    hit = line.intersection(poly)
    result = {"t_closest": t, "closest_utc": engine.utc_iso(t, 3), "miss_km": float(np.linalg.norm(rel[1])),
              "speed_km_s": float(np.linalg.norm(vel)), "occulted": False}
    if not hit.is_empty:
        parts = getattr(hit, "geoms", [hit])
        secs = sorted(float((np.asarray(c) - path[1]) @ vel / (vel @ vel)) for p in parts for c in p.coords)
        result.update({"occulted": True, "duration_s": secs[-1] - secs[0],
                       "disappearance_utc": engine.utc_iso(t + secs[0] / 86400, 3),
                       "reappearance_utc": engine.utc_iso(t + secs[-1] / 86400, 3)})
    return result


def asteroid_magnitude(target: str, t: float, orbit: Orbit) -> float | None:
    """Apparent V magnitude from the IAU H, G system (H and G from JPL)."""
    phys = {p["name"]: p["value"] for p in ingest.fetch_sbdb(target).get("phys_par", [])}
    if "H" not in phys:
        return None
    g = float(phys.get("G", 0.15))
    r_ast = orbit([t])[0][0]
    earth, sun = earth_states([t])[0][0], sun_positions([t])[0]
    to_sun, to_earth = sun - r_ast, earth - r_ast
    r, delta = np.linalg.norm(to_sun), np.linalg.norm(to_earth)
    alpha = np.arccos(np.clip(to_sun @ to_earth / r / delta, -1, 1))
    phi = [np.exp(-a * np.tan(alpha / 2) ** b) for a, b in ((3.33, 0.63), (1.87, 1.22))]
    return float(float(phys["H"]) + 5 * np.log10(r * delta) - 2.5 * np.log10((1 - g) * phi[0] + g * phi[1]))


def sun_altitude(t: float, lon: float, lat: float) -> float:
    re, _ = earth_states([t])
    sun = sun_positions([t])[0] - re[0]
    m = itrs_matrix(np.array([t]))[0]
    d = unit(m.T @ sun)
    la, lo = np.radians(lat), np.radians(lon)
    zen = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    return float(np.degrees(np.arcsin(zen @ d)))


def add_visibility(orbit: Orbit, events: list[dict], samples: int = 41, sun_limit: float = -10.0,
                   star_limit: float = 10.0) -> None:
    """Mark events that somebody on the centre line can see: Sun below
    `sun_limit` and star above `star_limit` somewhere along the track."""
    for e in events:
        span = 6400.0 / e["speed_km_s"]
        t = e["t"] + np.linspace(-span, span, samples) / 86400.0
        re, _ = earth_states(t)
        off, _ = shadow_offset(orbit, t, re, np.tile(e["s"], (samples, 1)))
        mats = itrs_matrix(t)
        lon, lat, star_alt = ground_points(off * AU_KM, t, e["s"], mats, orbit)
        sun = unit(np.einsum("nji,nj->ni", mats, sun_positions(t) - re))
        la, lo = np.radians(lat), np.radians(lon)
        zen = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)
        sun_alt = np.degrees(np.arcsin(np.clip(np.sum(zen * sun, axis=1), -1, 1)))
        ok = np.isfinite(lon) & (sun_alt < sun_limit) & (star_alt > star_limit)
        e["observable"] = bool(ok.any())
        if ok.any():
            i = np.flatnonzero(ok)[np.argmax(star_alt[ok])]
            e["best_site"] = {"lon_deg": float(lon[i]), "lat_deg": float(lat[i]), "utc": engine.utc_iso(t[i]),
                              "star_altitude_deg": float(star_alt[i]), "sun_altitude_deg": float(sun_alt[i])}


def events_near(orbit: Orbit, events: list[dict], sil: "Silhouette", lon: float, lat: float, height_m: float,
                near_km: float, sun_limit: float = -6.0, star_limit: float = 5.0) -> list[dict]:
    """Every event whose predicted shadow passes within `near_km` of one site
    while the star is up and the sky is dark there."""
    la, lo = np.radians(lat), np.radians(lon)
    zen = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    out = []
    for e in events:
        t = e["t"]
        m = itrs_matrix(np.array([t]))[0]
        star_alt = np.degrees(np.arcsin(np.clip(zen @ (m.T @ e["s"]), -1, 1)))
        if star_alt < star_limit or sun_altitude(t, lon, lat) > sun_limit:
            continue
        contact = observer_contact(orbit, e, sil, lon, lat, height_m)
        if contact["miss_km"] > near_km:
            continue
        entry = {**describe(e), "observer": contact, "star_altitude_at_site_deg": float(star_alt)}
        ends = t + np.array([-1.0, 1.0]) / 86400.0
        sigma = cross_track_sigma_km(orbit, e, shadow_motion(orbit, e, ends, earth_states(ends)[0])[1])
        if sigma is not None:
            entry["cross_track_sigma_km"] = sigma
        entry["shadow_half_width_km"] = float(np.sqrt(sil.polygon(t, e["s"]).area / np.pi))
        out.append(entry)
    return out


def describe(event: dict) -> dict:
    s = event["star"]
    ra, dec = radec(event["s"])
    extra = {k: event[k] for k in ("observable", "best_site") if k in event}
    return {**extra, "utc": engine.utc_iso(event["t"]), "t_tdb_days": event["t"], "star_source_id": s["source_id"],
            "g_mag": float(s["phot_g_mean_mag"]), "ruwe": float(s["ruwe"]) if s.get("ruwe") else None,
            "star_ra_deg": float(np.degrees(ra)), "star_dec_deg": float(np.degrees(dec)),
            "distance_au": event["distance_au"], "shadow_speed_km_s": event["speed_km_s"],
            "geocentre_miss_km": event["miss_km"]}


def predict(orbit: Orbit, t0: float, t1: float, gmax: float, step_days: float = 0.01, log=print):
    t_grid = np.arange(t0, t1 + step_days, step_days)
    t_grid[-1] = t1
    log(f"Computing the sky track ({len(t_grid)} points)")
    u, dist = astrometric_track(orbit, t_grid)
    log(f"  distance {dist.min():.3f}-{dist.max():.3f} au; querying Gaia DR4 (G < {gmax})")
    stars = query_stars(u, dist, gmax, log=log)
    return find_events(orbit, stars, t_grid, u, dist, log=log)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="99942")
    ap.add_argument("--start", default="2027-01-01", help="TDB date")
    ap.add_argument("--months", type=float, default=6.0, help="window length (blueprint: 6)")
    ap.add_argument("--gmax", type=float, default=16.0)
    ap.add_argument("--orbit", choices=["fit", "jpl"], default="fit",
                    help="'fit' = this engine's own orbit (gives 1-sigma lines), 'jpl' = JPL's solution")
    ap.add_argument("--observer", nargs=3, type=float, metavar=("LON", "LAT", "HEIGHT_M"))
    ap.add_argument("--tracks", type=int, default=12, help="ground tracks for the best N events")
    ap.add_argument("--near-km", type=float, default=5.0,
                    help="with --observer: also list every event whose shadow passes this close")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = engine.tdb_days(args.start)
    t1 = t0 + args.months * 30.4375
    if args.orbit == "fit":
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from run_orbit_determination import fit  # noqa: E402

        f = fit(args.target, occultations_in_fit=True)
        ng = core.NonGrav(f["jpl"].nongrav.A1, f["res"]["A2"], 0.0)
        for attr in ("r0", "m", "n", "k", "aln", "amrat_cr", "dt"):
            setattr(ng, attr, getattr(f["jpl"].nongrav, attr))
        state, epoch = np.asarray(f["res"]["state"]), f["epoch"]
        cov = np.asarray(f["res"]["covariance"]).reshape(7, 7)
    else:
        jpl = engine.jpl_solution(args.target, t0)
        state, epoch, ng, cov = jpl.state, jpl.epoch, jpl.nongrav, None
    orbit = make_orbit(state, epoch, ng, t0 - 1.0, t1 + 1.0, cov, args.orbit)

    events = predict(orbit, t0, t1, args.gmax)
    add_visibility(orbit, events)
    print(f"  {sum(e['observable'] for e in events)} events are observable from somewhere on the centre line")
    sil = Silhouette(args.target)
    listed = [describe(e) for e in events]
    best = sorted(range(len(events)),
                  key=lambda i: (not events[i]["observable"], float(events[i]["star"]["phot_g_mean_mag"])))
    products = []
    for i in best:
        if len(products) >= args.tracks:
            break
        e = events[i]
        trk = ground_track(orbit, e, sil, step_s=0.05)
        lon, lat, alt = trk["lines"]["centre"]
        ok = np.isfinite(lon)
        if not ok.any():
            continue
        mid = np.flatnonzero(ok)[np.argmin(np.abs(trk["t"][ok] - e["t"]))]
        entry = describe(e)
        if "best_site" in e:
            entry["best_site_contact"] = observer_contact(orbit, e, sil, e["best_site"]["lon_deg"],
                                                          e["best_site"]["lat_deg"], 0.0)
        entry.update({"shadow_width_km": trk["width_km"], "cross_track_sigma_km": trk["cross_sigma_km"],
                      "asteroid_v_mag": asteroid_magnitude(args.target, e["t"], orbit),
                      "motion_east_north": trk["motion_east_north"], "outline_km": trk["outline_km"],
                      "max_duration_s": trk["width_km"] / e["speed_km_s"],
                      "star_altitude_deg_mid": float(alt[mid]),
                      "sun_altitude_deg_mid": sun_altitude(trk["t"][mid], lon[mid], lat[mid]),
                      "ground_track": {}})
        keep = np.flatnonzero(ok)
        keep = keep[np.linspace(0, len(keep) - 1, min(len(keep), 400)).astype(int)]
        for name, (lo, la, _) in trk["lines"].items():
            entry["ground_track"][name] = [
                [round(float(lo[k]), 5), round(float(la[k]), 5), engine.utc_iso(trk["t"][k], 2)]
                for k in keep if np.isfinite(lo[k])]
        if args.observer:
            entry["observer"] = observer_contact(orbit, e, sil, *args.observer)
        products.append(entry)

    extra = {}
    if args.observer:
        extra = {"observer_site": {"lon_deg": args.observer[0], "lat_deg": args.observer[1],
                                   "height_m": args.observer[2]}, "near_km": args.near_km,
                 "observer_events": events_near(orbit, events, sil, *args.observer, args.near_km)}
        print(f"  {len(extra['observer_events'])} events pass within {args.near_km} km of the site")
    out = args.out or PROJECT_ROOT / f"outputs/occultations_{args.target}_{args.start}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"target": args.target, "orbit": args.orbit, "window_start": args.start,
                               "window_months": args.months, "gmax": args.gmax, "catalogue": "Gaia DR4",
                               "event_count": len(listed), "events": listed, "tracks": products, **extra},
                              indent=1))
    print(f"{len(listed)} events, {len(products)} ground tracks -> {out}")


if __name__ == "__main__":
    main()
