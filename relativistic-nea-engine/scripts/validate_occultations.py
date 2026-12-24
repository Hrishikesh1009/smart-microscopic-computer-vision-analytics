#!/usr/bin/env python3
"""Check the occultation solver against the Apophis occultations that were
actually observed (MPC records, 2021-2022).

For each event the solver searches Gaia DR4 itself, finds the star, and predicts
the shadow's time and position at the observer. Two orbits are used:
  fit      : this engine's orbit fitted WITHOUT any occultation data;
  forecast : fitted with only the data taken before the event's date, earlier
             occultations included - what could have been predicted then;
  jpl      : JPL's solution (which used these events, so it is not independent).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "analysis"), str(HERE)]
import occultation_solver as occ  # noqa: E402
from nea_engine import PROJECT_ROOT, astrometry, core, engine, ingest  # noqa: E402
from run_orbit_determination import fit  # noqa: E402


def compare(orbit, event: dict, sil, t_obs: float, point_au: np.ndarray) -> dict:
    """Where the predicted shadow is, at the observed instant, relative to the
    observer's point. MPC gives that point projected into the geocentric plane
    perpendicular to the star direction (the along-star component is zero), so
    the comparison is made in that plane."""
    ts = t_obs + np.array([-0.5, 0.0, 0.5]) / 86400.0
    obs = occ.earth_states(ts)[0] + point_au
    off, _ = occ.shadow_offset(orbit, ts, obs, np.tile(event["s"], (3, 1)))
    off = off * core.AU_KM
    east, north = occ.plane_axes(event["s"])
    xy = np.stack([off @ east, off @ north], axis=1)       # asteroid minus observer
    vel = xy[2] - xy[0]                                     # km/s
    along = vel / np.linalg.norm(vel)
    poly = sil.polygon(event["t"], event["s"])
    far = 2.0 / np.linalg.norm(vel)
    path = occ.LineString([-xy[1] + vel * far, -xy[1] - vel * far])
    hit = path.intersection(poly)
    out = {"time_error_s": float(-(xy[1] @ vel) / (vel @ vel)),
           "cross_track_m": float(abs(xy[1] @ np.array([-along[1], along[0]])) * 1000),
           "total_offset_m": float(np.linalg.norm(xy[1]) * 1000),
           "shadow_speed_km_s": float(np.linalg.norm(vel)), "chord_crosses_shape": not hit.is_empty,
           "predicted_duration_s": float(hit.length / np.linalg.norm(vel)) if not hit.is_empty else None}
    return out


def fitted_orbit(label: str, **kwargs):
    f = fit("99942", **kwargs)
    ng = core.NonGrav(f["jpl"].nongrav.A1, f["res"]["A2"], 0.0)
    for attr in ("r0", "m", "n", "k", "aln", "amrat_cr", "dt"):
        setattr(ng, attr, getattr(f["jpl"].nongrav, attr))
    t0, t1 = engine.tdb_days("2021-03-01"), engine.tdb_days("2022-04-15")
    cov = np.asarray(f["res"]["covariance"]).reshape(7, 7)
    return occ.make_orbit(np.asarray(f["res"]["state"]), f["epoch"], ng, t0, t1, cov, label)


def orbits() -> dict:
    t0, t1 = engine.tdb_days("2021-03-01"), engine.tdb_days("2022-04-15")
    jpl = engine.jpl_solution("99942", "2021-03-01")
    return {"fit": fitted_orbit("fit"),  # occultations held out
            "jpl": occ.make_orbit(jpl.state, jpl.epoch, jpl.nongrav, t0, t1, None, "jpl")}


def main() -> None:
    rows = [r for r in ingest.fetch_observations("99942") if r.get("Obstype") == "occultation"]
    models = orbits()
    sil = occ.Silhouette("99942")
    report = []
    for row in rows:
        t_obs = float(core.utc_to_tdb(astrometry.parse_utc(row["obstime"])))
        point = np.array([float(row[f"pos{i}"]) for i in (1, 2, 3)]) / core.AU_KM
        entry = {"observed_utc": row["obstime"], "predictions": {}}
        grid = np.linspace(t_obs - 0.02, t_obs + 0.02, 9)
        u, dist = occ.astrometric_track(models["jpl"], grid)
        stars = occ.query_stars(u, dist, 16.0, log=lambda *_: None)
        forecast = fitted_orbit("forecast", occultations_in_fit=True, before=row["obstime"][:10])
        for name, orbit in (models | {"forecast": forecast}).items():
            events = occ.find_events(orbit, stars, grid, u, dist, log=lambda *_: None)
            target = np.array([float(row["rastar"]), float(row["decstar"])])

            def separation(e):
                ra, dec = occ.radec(e["s"])
                return np.hypot((np.degrees(ra) - target[0]) * np.cos(np.radians(target[1])),
                                np.degrees(dec) - target[1]) * 3600

            match = [e for e in events if separation(e) < 0.05]
            if not match:
                entry["predictions"][name] = {"found": False}
                continue
            e = min(match, key=separation)
            entry["star"] = {"source_id": e["star"]["source_id"], "g_mag": float(e["star"]["phot_g_mean_mag"]),
                             "ruwe": float(e["star"]["ruwe"] or 0)}
            pred = {"found": True, **compare(orbit, e, sil, t_obs, point)}
            cov = orbit.position_covariance(e["t"])
            if cov is not None:
                d = occ.unit(e["s"])
                proj = np.eye(3) - np.outer(d, d)
                pred["orbit_sigma_m"] = float(np.sqrt(np.trace(proj @ cov @ proj)) * core.AU_KM * 1000)
            entry["predictions"][name] = pred
        report.append(entry)
        print(json.dumps(entry, indent=1), flush=True)
    (PROJECT_ROOT / "outputs/validation_occultations.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
