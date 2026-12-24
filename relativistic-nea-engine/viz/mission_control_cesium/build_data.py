#!/usr/bin/env python3
"""Turn the engine's outputs into the JSON files the dashboard reads.

    python viz/mission_control_cesium/build_data.py              # everything
    python viz/mission_control_cesium/build_data.py --residuals  # new MPC data only

Writes viz/mission_control_cesium/data/{flyby.czml, solar_system.json,
keyholes.json, occultations.json, residuals.json}. Run run_keyholes.py and
occultation_solver.py first.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts")]
from nea_engine import core, engine, spin  # noqa: E402

DATA = HERE / "data"
AU_M = core.AU_KM * 1000.0


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def czml_flyby() -> list[dict]:
    """Apophis and the Moon around the 2029 encounter, inertial frame."""
    t0, t1 = engine.tdb_days("2029-04-06"), engine.tdb_days("2029-04-21")
    track = spin.earth_track(t0, t1, step_minutes=10.0)
    eph = engine.ephemeris()
    epoch = engine.utc_iso(t0, 0)
    start_s = datetime.fromisoformat(epoch.replace("Z", "+00:00"))

    def positions(times, vectors):
        out = []
        for t, v in zip(times, vectors):
            when = datetime.fromisoformat(engine.utc_iso(t, 3).replace("Z", "+00:00"))
            out += [round((when - start_s).total_seconds(), 3), *(round(float(x) * AU_M) for x in v)]
        return out

    ca = min(track["approaches"], key=lambda e: e["dist_au"])
    moon_t = np.arange(t0, t1 + 1e-9, 2.0 / 24.0)
    moon = [np.asarray(eph.state(301, t)[0]) - np.asarray(eph.state(399, t)[0]) for t in moon_t]
    interval = f"{epoch}/{engine.utc_iso(t1, 0)}"
    ca_iso = engine.utc_iso(ca["t"], 0)

    def body(ident, name, colour, times, vectors, size):
        return {"id": ident, "name": name, "availability": interval,
                "position": {"referenceFrame": "INERTIAL", "epoch": epoch, "interpolationAlgorithm": "LAGRANGE",
                             "interpolationDegree": 5, "cartesian": positions(times, vectors)},
                "point": {"pixelSize": size, "color": {"rgba": colour}},
                "label": {"text": name, "font": "13px system-ui", "pixelOffset": {"cartesian2": [12, -12]},
                          "fillColor": {"rgba": [239, 239, 239, 255]}, "horizontalOrigin": "LEFT"},
                "path": {"width": 2, "leadTime": 1.3e6, "trailTime": 1.3e6, "resolution": 600,
                         "material": {"solidColor": {"color": {"rgba": colour}}}}}

    closest = {"utc": ca_iso, "distance_km": ca["dist_au"] * core.AU_KM,
               "speed_km_s": float(np.linalg.norm(ca["v"]) * core.AU_KM / 86400)}
    return [{"id": "document", "version": "1.0", "name": "Apophis 2029",
             "clock": {"interval": interval, "currentTime": engine.utc_iso(ca["t"] - 0.25, 0), "multiplier": 1800},
             "description": json.dumps(closest)},
            body("apophis", "Apophis", [231, 102, 36, 255], track["t"], track["r"], 10),
            body("moon", "Moon", [156, 156, 156, 255], moon_t, moon, 7)]


def solar_system() -> dict:
    """Heliocentric ecliptic positions (au) of the inner planets, Apophis and
    Bennu from 2026 to 2032, plus one full orbit of each body for the outline."""
    eph = engine.ephemeris()
    eps = np.radians(84381.448 / 3600.0)
    to_ecliptic = np.array([[1, 0, 0], [0, np.cos(eps), np.sin(eps)], [0, -np.sin(eps), np.cos(eps)]])
    t0, t1 = engine.tdb_days("2026-01-01"), engine.tdb_days("2032-01-01")
    times = np.arange(t0, t1, 4.0)

    def helio(states, when):
        sun = np.array([np.asarray(eph.state(10, t)[0]) for t in when])
        return (states - sun) @ to_ecliptic.T

    def rounded(xyz):
        return [[round(float(c), 5) for c in row] for row in xyz]

    bodies = []
    for name, ident, period in (("Mercury", 199, 87.97), ("Venus", 299, 224.70),
                                ("Earth", 399, 365.26), ("Mars", 4, 686.98)):
        orbit_t = t0 + np.linspace(0.0, period, 181)
        track = lambda when: helio(np.array([np.asarray(eph.state(ident, t)[0]) for t in when]), when)
        bodies.append({"name": name, "kind": "planet", "orbit": rounded(track(orbit_t)), "track": rounded(track(times))})

    prop = engine.propagator()
    for name, desig in (("Apophis", "99942"), ("Bennu", "101955")):
        jpl = engine.jpl_solution(desig, "2026-01-01")
        run = prop.run(jpl.epoch, jpl.state, [jpl.nongrav], float(times[-1]), outputs=list(times), detect=False)
        states = run["states"][:, 0, :3]
        track = helio(states, times)
        first_orbit = rounded(track[times <= t0 + (443 if name == "Apophis" else 440)])
        bodies.append({"name": name, "kind": "asteroid", "orbit": first_orbit, "track": rounded(track)})
    return {"generated": stamp(), "frame": "heliocentric ecliptic J2000, au",
            "dates": [engine.utc_iso(t, 0)[:10] for t in times], "bodies": bodies}


def keyholes() -> dict:
    import h5py

    reports = [ROOT / "outputs/keyholes_apophis.json", ROOT / "outputs/keyholes_apophis_to2070.json"]
    holes, seen, base = [], set(), None
    for path in reports:
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        base = base or r
        for k in r["keyholes"]:
            year = k["return_utc"][:4]
            if k["impact"] and year not in seen:
                seen.add(year)
                holes.append({"year": int(year), "return_utc": k["return_utc"], "zeta_km": k["zeta_km"],
                              "width_m": k["width_m"], "sigmas": k["sigmas_from_nominal"]})
    if base is None:
        raise SystemExit("run scripts/run_keyholes.py first")
    with h5py.File(ROOT / "outputs/lov_apophis.h5") as f:
        c = f["clones"]
        step = max(1, len(c["zeta"]) // 4000)
        zeta, xi = c["zeta"][::step] * core.AU_KM, c["xi"][::step] * core.AU_KM        # stored in au
        sample = [[round(float(z), 1), round(float(x), 2)] for z, x in zip(zeta, xi)]
        capture = float(np.median(c["b_capture"][:][c["encountered"][:] > 0]) * core.AU_KM)
    return {"generated": stamp(), "nominal": base["nominal"], "keyholes": sorted(holes, key=lambda k: k["year"]),
            "clones": base["clones"], "sample": sample, "capture_radius_km": capture}


def occultations() -> dict:
    events = []
    for path in sorted((ROOT / "outputs").glob("occultations_*.json")):
        data = json.loads(path.read_text())
        for t in data.get("tracks", []):
            events.append({k: t.get(k) for k in (
                "utc", "star_source_id", "g_mag", "asteroid_v_mag", "shadow_width_km", "cross_track_sigma_km",
                "max_duration_s", "shadow_speed_km_s", "star_altitude_deg_mid", "sun_altitude_deg_mid",
                "best_site", "ground_track")} | {"target": data["target"], "orbit": data["orbit"]})
    events.sort(key=lambda e: e["utc"])
    return {"generated": stamp(), "events": events}


def residuals(target: str = "99942") -> dict:
    """Observed minus computed for every record, against a fresh orbit fit that
    includes whatever MPC has published by now."""
    from run_orbit_determination import fit  # noqa: E402

    f = fit(target)
    res, train = f["res"], f["train"]
    r1, r2 = np.asarray(res["residual1"]), np.asarray(res["residual2"])
    used = np.asarray(res["used"], bool)
    arcsec = np.degrees(1.0) * 3600.0
    optical, radar = [], []
    for o, kind, when, a, b, ok in zip(train.obs, train.kind, train.iso, r1, r2, used):
        if kind == "optical":
            optical.append([when[:19], round(float(a) * arcsec, 3), round(float(b) * arcsec, 3), int(ok)])
        elif kind in ("delay", "doppler"):
            radar.append([when[:19], kind, float(a * 1e6 if kind == "delay" else a), int(ok)])
    return {"generated": stamp(), "target": target, "optical_arcsec": optical, "radar": radar,
            "normalised_rms": float(res["rms"]), "rejected": int(res["rejected"])}


def write(name: str, payload) -> None:
    DATA.mkdir(exist_ok=True)
    tmp = DATA / (name + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")))
    tmp.replace(DATA / name)          # the page never sees a half-written file
    print(f"wrote data/{name} ({(DATA / name).stat().st_size / 1024:.0f} kB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--residuals", action="store_true", help="only refresh the O-C data")
    args = ap.parse_args()
    if not args.residuals:
        write("flyby.czml", czml_flyby())
        write("solar_system.json", solar_system())
        write("keyholes.json", keyholes())
        write("occultations.json", occultations())
    write("residuals.json", residuals())


if __name__ == "__main__":
    main()
