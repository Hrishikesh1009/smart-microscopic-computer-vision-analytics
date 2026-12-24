"""Asteroids and comets: JPL orbit and physical data, propagation with this
project's own integrator, and Monte Carlo from JPL's orbit covariance."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from nea_engine import core, engine

from . import jpl, net, solar

BELT = {1, 2, 3, 4, 7, 10, 15, 16, 31, 52, 65, 87, 88, 107, 511, 704}
NG_ATTRS = (("A1", "A1"), ("A2", "A2"), ("A3", "A3"), ("R0", "r0"), ("NM", "m"), ("NN", "n"), ("NK", "k"),
            ("ALN", "aln"), ("AMRAT", "amrat_cr"),
            ("DT", "dt"))
# Comets outgas by water-ice sublimation (Marsden, Sekanina & Yeomans 1973). JPL
# applies these constants unless a solution gives others, and SBDB omits them;
# the asteroid-like 1/r^2 law would wrongly push a comet far from the Sun.
WATER_ICE = {"ALN": 0.1112620426, "NK": 4.6142, "NM": 2.15, "NN": 5.093, "R0": 2.808}


def fetch(designation: str) -> dict:
    d = jpl.sbdb_full(designation)
    if "object" not in d:
        raise KeyError(f"JPL has no single small body called {designation!r}")
    return d


def is_comet(d: dict) -> bool:
    return d["object"].get("kind", "").startswith("c")


def command(d: dict) -> str:
    """The Horizons target string for an SBDB record."""
    if is_comet(d):
        return f"DES={d['object']['des']};CAP;NOFRAG"
    return f"DES={d['object']['spkid']};"


def belt_number(d: dict) -> int:
    """Number of the object if it is one of the engine's gravity sources."""
    des = d["object"].get("des", "")
    return int(des) if not is_comet(d) and des.isdigit() and int(des) in BELT else 0


def model_params(d: dict) -> dict:
    given = {p["name"]: float(p["value"]) for p in d["orbit"].get("model_pars", []) if p.get("value") is not None}
    if is_comet(d) and any(k in given for k in ("A1", "A2", "A3")):
        return WATER_ICE | given
    return given


def nongrav(params: dict):
    ng = core.NonGrav()
    for key, attr in NG_ATTRS:
        if key in params:
            setattr(ng, attr, params[key])
    return ng


def states_icrf(d: dict, times: np.ndarray) -> np.ndarray:
    """JPL's trajectory as barycentric ICRF au and au/day, this engine's frame."""
    t, s = jpl.vectors_at(command(d), "500@10", times)
    rot = solar.TO_ECLIPTIC                       # ecliptic -> ICRF is the transpose
    out = np.hstack([s[:, :3] @ rot / jpl.AU_KM, s[:, 3:] @ rot / jpl.AU_KM * 86400.0])
    sun = np.array([np.concatenate(engine.ephemeris().state(10, x)[:2]) for x in t])
    return out + sun


def check_propagation(d: dict, t0: float, years: float, progress=lambda f, m: None) -> dict:
    """Integrate JPL's state at t0 with this engine and difference with JPL."""
    lo, hi = engine.ephemeris().coverage([10, 399])
    t1 = min(t0 + years * 365.25, hi - 5)
    times = np.linspace(t0, t1, 61)
    progress(0.1, "asking JPL Horizons for the reference trajectory")
    ref = states_icrf(d, times)
    progress(0.6, "integrating with IAS15 and relativistic forces")
    params = model_params(d)
    prop = engine.propagator(self_belt=belt_number(d))
    r = prop.run(float(times[0]), ref[:1], [nongrav(params)], float(times[-1]), outputs=list(times))
    diff = np.linalg.norm(r["states"][:, 0, :3] - ref[:, :3], axis=1) * jpl.AU_KM
    notes = []
    if not r["states"].size or not np.isfinite(diff).all():
        raise RuntimeError("the integration did not finish")
    return {"years": float((t1 - t0) / 365.25), "t": times.tolist(), "difference_km": diff.tolist(),
            "max_km": float(diff.max()), "steps": int(r["steps"]), "notes": notes}


def clones(d: dict, n: int, seed: int = 1):
    """Draws from JPL's covariance of (e, q, tp, node, peri, i, and any
    non-gravitational terms) as barycentric ICRF states. Row 0 is nominal."""
    cov = d["orbit"].get("covariance")
    if not cov:
        raise net.UpstreamError("JPL publishes no orbit covariance for this object")
    labels = list(cov["labels"])
    values = {{"om": "node", "w": "peri"}.get(e["name"], e["name"]): float(e["value"]) for e in cov["elements"]}
    params = model_params(d)
    missing = [k for k in ("e", "q", "tp", "node", "peri", "i") if k not in labels]
    if missing:
        raise net.UpstreamError(f"JPL's covariance lacks {', '.join(missing)}")
    mean = np.array([values.get(k, params.get(k, 0.0)) for k in labels])
    matrix = np.array(cov["data"], dtype=float)
    scale = np.sqrt(np.diag(matrix))
    w, v = np.linalg.eigh(matrix / np.outer(scale, scale))
    root = scale[:, None] * v * np.sqrt(np.clip(w, 0, None))
    draws = mean + np.random.default_rng(seed).standard_normal((n, len(mean))) @ root.T
    draws = np.vstack([mean, draws])
    col = {k: draws[:, i] for i, k in enumerate(labels)}

    epoch = float(cov["epoch"])
    t0 = epoch - jpl.JD_J2000
    e, q = col["e"], col["q"]
    pos, vel = np.zeros((len(draws), 2)), np.zeros((len(draws), 2))
    for i in range(len(draws)):
        a = abs(q[i] / (1.0 - e[i]))
        motion = np.sqrt(core.GM_SUN / a ** 3)
        M = motion * (epoch - col["tp"][i])
        if e[i] < 1.0:
            M = (M + np.pi) % (2 * np.pi) - np.pi
            E = M if e[i] < 0.8 else np.pi * np.sign(M)
            for _ in range(60):
                E -= (E - e[i] * np.sin(E) - M) / (1.0 - e[i] * np.cos(E))
            b, rate = np.sqrt(1.0 - e[i] ** 2), motion / (1.0 - e[i] * np.cos(E))
            pos[i] = a * (np.cos(E) - e[i]), a * b * np.sin(E)
            vel[i] = -a * np.sin(E) * rate, a * b * np.cos(E) * rate
        else:                                       # hyperbolic (interstellar and some comets)
            H = np.arcsinh(M / e[i])
            for _ in range(60):
                H -= (e[i] * np.sinh(H) - H - M) / (e[i] * np.cosh(H) - 1.0)
            b, rate = np.sqrt(e[i] ** 2 - 1.0), motion / (e[i] * np.cosh(H) - 1.0)
            pos[i] = a * (e[i] - np.cosh(H)), a * b * np.sinh(H)
            vel[i] = -a * np.sinh(H) * rate, a * b * np.cosh(H) * rate

    node, peri, inc = (np.radians(col[k]) for k in ("node", "peri", "i"))
    cO, sO, cw, sw, ci, si = np.cos(node), np.sin(node), np.cos(peri), np.sin(peri), np.cos(inc), np.sin(inc)
    P = np.stack([cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si], axis=1)
    Q = np.stack([-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si], axis=1)
    r = (pos[:, :1] * P + pos[:, 1:] * Q) @ solar.TO_ECLIPTIC
    vv = (vel[:, :1] * P + vel[:, 1:] * Q) @ solar.TO_ECLIPTIC
    sun_r, sun_v, _ = engine.ephemeris().state(10, t0)
    states = np.hstack([r + sun_r, vv + sun_v])
    ng = [nongrav(params | {k: col[k][i] for k in ("A1", "A2", "A3") if k in col}) for i in range(len(draws))]
    notes = []
    return t0, states, ng, notes


def uncertainty(d: dict, years: float, n: int, progress=lambda f, m: None) -> dict:
    """Monte Carlo cloud: how the position uncertainty grows and how close the
    clones come to Earth."""
    progress(0.02, "drawing orbits from JPL's covariance")
    t0, states, ng, notes = clones(d, n)
    hi = engine.ephemeris().coverage([10, 399])[1] - 5
    now = engine.tdb_days(_today())
    t1 = min(now + years * 365.25, hi)
    if t1 <= t0:
        t1 = min(t0 + years * 365.25, hi)
    times = np.linspace(t0, t1, 121)
    self_belt = belt_number(d)
    batch = 50

    def run(lo: int):
        prop = engine.propagator(self_belt=self_belt)
        r = prop.run(t0, states[lo:lo + batch], ng[lo:lo + batch], float(t1), outputs=list(times), ca_limit_au=0.05)
        return lo, r

    results, done = [], 0
    with ThreadPoolExecutor(4) as pool:
        for lo, r in pool.map(run, range(0, len(states), batch)):
            results.append((lo, r))
            done += min(batch, len(states) - lo)
            progress(0.05 + 0.9 * done / len(states), f"integrated {done} of {len(states)} orbits")
    cloud = np.concatenate([r["states"][:, :, :3] for _, r in results], axis=1) * jpl.AU_KM
    spread = np.linalg.norm(cloud - cloud[:, :1, :], axis=2)[:, 1:]
    growth = {"t": times.tolist(), "median_km": np.median(spread, axis=1).tolist(),
              "p95_km": np.percentile(spread, 95, axis=1).tolist()}

    approaches = [dict(a, particle=lo + a["particle"]) for lo, r in results for a in r["approaches"]]
    events = []
    for a in sorted((a for a in approaches if a["particle"] == 0), key=lambda a: a["t"]):
        near = [b["dist_au"] for b in approaches if b["particle"] > 0 and abs(b["t"] - a["t"]) < 3.0]
        if len(near) < 10:
            continue
        p5, p50, p95 = np.percentile(near, [5, 50, 95]) * jpl.AU_KM
        events.append({"t": float(a["t"]), "nominal_km": float(a["dist_au"] * jpl.AU_KM), "p5_km": float(p5),
                       "median_km": float(p50), "p95_km": float(p95), "clones": len(near)})
    hits = [(lo + h["particle"], h["t"]) for lo, r in results for h in r["impacts"]]
    return {"clones": n, "epoch": float(t0), "until": float(t1), "growth": growth, "earth_approaches": events,
            "impacts": len({p for p, _ in hits if p > 0}), "impact_times": sorted(float(t) for _, t in hits)[:200],
            "notes": notes}


def _today() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def diameter(d: dict) -> tuple[float, str]:
    """Measured diameter in km, or an estimate from the absolute magnitude."""
    phys = {p["name"]: p for p in d.get("phys_par", [])}
    if "diameter" in phys:
        return float(phys["diameter"]["value"]), "measured (JPL)"
    if "H" not in phys:
        raise RuntimeError("no size or absolute magnitude is known for this object")
    h = float(phys["H"]["value"])
    return 1329.0 / np.sqrt(0.25) * 10 ** (-h / 5), "estimated from H assuming a bright surface (albedo 0.25)"


def yarkovsky_ceiling(d: dict) -> dict:
    """Largest transverse acceleration sunlight could plausibly produce: a
    sphere, the spin axis upright or upside down, a sweep of thermal inertia,
    and the smallest plausible size and density where they are unmeasured."""
    from nea_engine import thermophysics as tp

    phys = {p["name"]: p for p in d.get("phys_par", [])}
    size, size_source = diameter(d)
    albedo = float(phys["albedo"]["value"]) if "albedo" in phys else 0.25
    period = float(phys["rot_per"]["value"]) if "rot_per" in phys else 4.0
    density, density_source = 1200.0, "assumed low (a rubble pile like Bennu)"
    if "density" in phys:
        density, density_source = float(phys["density"]["value"]) * 1000.0, "measured (JPL)"
    values = {e["name"]: float(e["value"]) for e in d["orbit"]["elements"]}
    t0 = engine.tdb_days(_today())
    helio = engine.heliocentric(t0, states_icrf(d, np.array([t0]))[0])
    normal = engine.elements(helio)["h_hat"]
    mesh = core.Mesh.ellipsoid(1.0, 1.0, 1.0, 3)
    mesh.scale(0.5 * size / mesh.equivalent_radius)
    best = 0.0
    for inertia in (50.0, 200.0, 600.0):
        for sense in (1.0, -1.0):
            body = tp.Body("sphere", d["object"]["des"], "sphere", size, density, inertia, 0.4 * albedo, 0.9,
                           period, sense * normal)
            out = tp.orbit_yarkovsky(body, helio, n_anomaly=8, mesh=mesh, config=body.config(n_time=120))
            best = max(best, abs(out["A2_equivalent"]))
    return {"A2_max": float(best), "diameter_km": float(size), "diameter_source": size_source,
            "density_kg_m3": density, "density_source": density_source, "period_h": period,
            "eccentricity": values.get("e")}
