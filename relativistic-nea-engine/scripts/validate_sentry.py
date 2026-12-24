#!/usr/bin/env python3
"""Compare this engine's impact probability with JPL Sentry's for a listed object.

Apophis is no longer on Sentry, so the check uses 2010 RF12, in two ways:
  own : fit its orbit (with the three non-gravitational terms) from MPC
        astrometry and draw Monte Carlo clones from the 9x9 covariance;
  jpl : draw the clones from JPL's published orbit and covariance instead,
        which tests the propagation and impact counting alone.
Both sets are propagated past 2095 and the Earth impacts counted.

    python scripts/validate_sentry.py --clones 10000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from nea_engine import astrometry, core, engine, entry, ingest  # noqa: E402

AU_M = core.AU_KM * 1000.0


def nongrav(base, A1: float, A2: float, A3: float):
    ng = core.NonGrav(A1, A2, A3)
    for attr in ("r0", "m", "n", "k", "aln", "amrat_cr", "dt"):
        setattr(ng, attr, getattr(base, attr))
    return ng


def fit(desig: str, epoch: str):
    obs = astrometry.load_observations(desig, engine.eop_table(), engine.ephemeris())
    t0 = engine.tdb_days(epoch)
    jpl = engine.jpl_solution(desig, t0)
    opt = core.OdOptions()
    opt.estimate_A1 = opt.estimate_A2 = opt.estimate_A3 = True
    opt.reject_chi, opt.recover_chi = 3.2, 2.5
    opt.studentized = True
    opt.max_iterations = 60
    res = core.determine_orbit(engine.propagator(), engine.eop_table(), t0, jpl.state.copy(), jpl.nongrav, obs.obs, opt)
    return obs, jpl, t0, res


def clones(res, n: int, seed: int) -> np.ndarray:
    """Draws of (state, A2, A1, A3) from the fitted covariance."""
    mean = np.concatenate([res["state"], [res["A2"], res["A1"], res["A3"]]])
    cov = np.asarray(res["full_covariance"]).reshape(9, 9)
    scale = np.sqrt(np.diag(cov))
    w, v = np.linalg.eigh(cov / np.outer(scale, scale))  # well conditioned once scaled
    root = scale[:, None] * v * np.sqrt(np.clip(w, 0, None))
    return mean + np.random.default_rng(seed).standard_normal((n, 9)) @ root.T


def jpl_clones(desig: str, n: int, seed: int):
    """Clones from SBDB's orbit and covariance (heliocentric ecliptic elements
    e, q, tp, node, peri, i and A1, A2, A3) as barycentric ICRF states."""
    cov = ingest.fetch_sbdb(desig)["orbit"]["covariance"]
    labels = cov["labels"]
    values = {("node" if e["name"] == "om" else "peri" if e["name"] == "w" else e["name"]): float(e["value"])
              for e in cov["elements"]}
    params = {p["name"]: float(p["value"]) for p in ingest.fetch_sbdb(desig)["orbit"]["model_pars"]}
    mean = np.array([values.get(k, params.get(k, 0.0)) for k in labels])
    matrix = np.array(cov["data"], dtype=float)
    scale = np.sqrt(np.diag(matrix))
    w, v = np.linalg.eigh(matrix / np.outer(scale, scale))
    root = scale[:, None] * v * np.sqrt(np.clip(w, 0, None))
    draws = mean + np.random.default_rng(seed).standard_normal((n, len(mean))) @ root.T
    draws = np.vstack([mean, draws])          # row 0 is JPL's nominal
    col = {k: draws[:, i] for i, k in enumerate(labels)}

    t0 = float(cov["epoch"]) - 2451545.0
    e, q = col["e"], col["q"]
    a = q / (1.0 - e)
    motion = np.sqrt(core.GM_SUN / a ** 3)
    M = (motion * (float(cov["epoch"]) - col["tp"]) + np.pi) % (2 * np.pi) - np.pi
    E = M.copy()
    for _ in range(30):
        E -= (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    b = np.sqrt(1.0 - e * e)
    pos = np.stack([a * (np.cos(E) - e), a * b * np.sin(E)], axis=1)
    vel = np.stack([-np.sin(E), b * np.cos(E)], axis=1) * (a * motion / (1.0 - e * np.cos(E)))[:, None]

    node, peri, inc = (np.radians(col[k]) for k in ("node", "peri", "i"))
    cO, sO, cw, sw, ci, si = np.cos(node), np.sin(node), np.cos(peri), np.sin(peri), np.cos(inc), np.sin(inc)
    P = np.stack([cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si], axis=1)
    Q = np.stack([-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si], axis=1)
    eps = np.radians(84381.448 / 3600.0)      # J2000 obliquity used by JPL
    rot = np.array([[1, 0, 0], [0, np.cos(eps), -np.sin(eps)], [0, np.sin(eps), np.cos(eps)]])
    r = (pos[:, :1] * P + pos[:, 1:] * Q) @ rot.T
    v = (vel[:, :1] * P + vel[:, 1:] * Q) @ rot.T
    sun_r, sun_v, _ = engine.ephemeris().state(10, t0)
    states = np.hstack([r + sun_r, v + sun_v])
    ng = np.stack([col.get(k, np.zeros(len(draws))) for k in ("A1", "A2", "A3")], axis=1)
    return t0, states[1:], ng[1:], states[0]


def impacts(t0: float, states: np.ndarray, A: np.ndarray, base, args) -> dict:
    """Propagate the clones (A holds A1, A2, A3 per clone) and count impacts."""
    prop = engine.propagator()
    t_end = engine.tdb_days(args.until)
    n = len(states)

    def run(lo: int):
        ng = [nongrav(base, *a) for a in A[lo:lo + args.batch]]
        r = prop.run(t0, states[lo:lo + args.batch], ng, t_end, ca_limit_au=0.002)
        return [dict(e, particle=lo + e["particle"]) for e in r["impacts"]]

    start = time.time()
    hits: list[dict] = []
    with ThreadPoolExecutor(args.threads) as pool:
        for i, found in enumerate(pool.map(run, range(0, n, args.batch))):
            hits += found
            if i % 40 == 0:
                print(f"  {min((i + 1) * args.batch, n)}/{n} clones, {len(hits)} impacts, "
                      f"{time.time() - start:.0f} s", flush=True)
    years: dict[str, list[dict]] = {}
    for e in hits:
        years.setdefault(engine.utc_iso(e["t"])[:4], []).append(e)
    table = {}
    for year, found in sorted(years.items()):
        p = len(found) / n
        table[year] = {"ip": p, "ip_sigma": float(np.sqrt(p * (1 - p) / n)), "impacts": len(found),
                       "median_entry_utc": engine.utc_iso(float(np.median([e["t"] for e in found]))),
                       # every virtual impactor goes on to the atmospheric entry model
                       "atmospheric_entry": entry.hand_off(found, args.diameter, args.density, args.strength * 1e6)}
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="2010 RF12")
    ap.add_argument("--epoch", default="2022-08-20")
    ap.add_argument("--until", default="2095-09-12")
    ap.add_argument("--clones", type=int, default=10_000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--diameter", type=float, default=7.0, help="assumed impactor diameter, m")
    ap.add_argument("--density", type=float, default=2700.0, help="assumed density, kg/m^3")
    ap.add_argument("--strength", type=float, default=2.0, help="assumed breaking strength, MPa")
    args = ap.parse_args()

    obs, jpl, t0, res = fit(args.target, args.epoch)
    state = np.asarray(res["state"])
    sigma = np.sqrt(np.diag(np.asarray(res["full_covariance"]).reshape(9, 9)))
    orbit = {
        "observations": len(obs), "used": int(np.sum(res["used"])), "converged": bool(res["converged"]),
        "normalised_rms": float(res["rms"]),
        "position_vs_jpl_m": float(np.linalg.norm(state[:3] - jpl.state[:3]) * AU_M),
        "position_sigma_m": float(np.linalg.norm(sigma[:3]) * AU_M),
        **{k: [float(res[k]), float(sigma[i]), float(jpl.params.get(k, 0.0))] for k, i in (("A1", 7), ("A2", 6), ("A3", 8))},
    }
    print(json.dumps(orbit, indent=1), flush=True)

    draws = clones(res, args.clones, seed=1)
    start = time.time()
    own = impacts(t0, draws[:, :6], draws[:, [7, 6, 8]], jpl.nongrav, args)

    t_jpl, states, A, nominal = jpl_clones(args.target, args.clones, seed=1)
    horizons = engine.jpl_solution(args.target, t_jpl).state
    from_jpl = impacts(t_jpl, states, A, jpl.nongrav, args)

    sentry = ingest.fetch_sentry(args.target)
    listed = {e["date"][:4]: {"ip": float(e["ip"]), "date": e["date"], "sigma_vi": float(e["sigma_vi"])}
              for e in sentry["data"]}
    report = {"target": args.target, "clones": args.clones, "wall_s": time.time() - start, "orbit": orbit,
              "impact_interface_km_above_surface": 100,
              "own_orbit": own, "jpl_orbit_and_covariance": from_jpl,
              "jpl_elements_vs_horizons_state_m": float(np.linalg.norm(nominal[:3] - horizons[:3]) * AU_M),
              "sentry": {y: listed[y] for y in sorted(set(own) | set(from_jpl)) if y in listed},
              "sentry_summary": {k: sentry["summary"].get(k) for k in ("ip", "n_imp", "last_obs", "pdate", "cdate")}}
    out = ROOT / f"outputs/sentry_{args.target.replace(' ', '')}.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
