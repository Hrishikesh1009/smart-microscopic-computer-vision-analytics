"""Hand virtual impactors from the orbit propagation to the atmospheric entry
model (blueprint section 6).

The propagator stops a clone at the 100 km interface and returns its geocentric
state. That state gives the speed relative to the rotating atmosphere, the entry
angle and the ground point under it, which are the inputs of the pancake model.
"""
from __future__ import annotations

import erfa
import numpy as np

from . import core, engine

AU_M = core.AU_KM * 1000.0
OMEGA_EARTH = 7.2921150e-5        # rad/s
MIN_ANGLE_DEG = 0.5               # grazing entries below this are reported, not integrated


def conditions(events: list[dict]) -> list[dict]:
    """Entry speed, angle below horizontal and ground point for each impact event."""
    eop = engine.eop_table()
    out = []
    for e in events:
        t = float(e["t"])
        r = np.asarray(e["r"], float) * AU_M
        v = np.asarray(e["v"], float) * AU_M / 86400.0
        to_gcrs = np.asarray(core.itrs_to_gcrs_matrix(float(core.tdb_to_utc(t)), eop)).reshape(3, 3)
        v_air = v - OMEGA_EARTH * np.cross(to_gcrs[:, 2], r)
        speed = float(np.linalg.norm(v_air))
        angle = float(np.degrees(np.arcsin(np.clip(-v_air @ r / (speed * np.linalg.norm(r)), -1, 1))))
        lon, lat, _ = erfa.gc2gd(1, to_gcrs.T @ r)        # WGS84
        out.append({"t": t, "speed_m_s": speed, "angle_deg": angle,
                    "lat_deg": float(np.degrees(lat)), "lon_deg": float(np.degrees(lon))})
    return out


def simulate(cond: dict, diameter_m: float, density: float, strength_pa: float) -> dict:
    """One run of the Chyba-Thomas-Zahnle model for one impactor."""
    c = core.EntryConfig()
    c.diameter_m, c.density, c.strength_Pa = diameter_m, density, strength_pa
    c.velocity, c.angle_deg = cond["speed_m_s"], cond["angle_deg"]
    return core.simulate_entry(c, 0)


def hand_off(events: list[dict], diameter_m: float, density: float, strength_pa: float,
             max_runs: int = 1000, seed: int = 0) -> dict:
    """Run the entry model for the impactors (a random subset if there are many)
    and summarise the distribution of outcomes."""
    if not events:
        return {"impactors": 0}
    pick = np.arange(len(events))
    if len(events) > max_runs:
        pick = np.sort(np.random.default_rng(seed).choice(len(events), max_runs, replace=False))
    conds = conditions([events[i] for i in pick])

    rows, grazing = [], 0
    for c in conds:
        if c["angle_deg"] < MIN_ANGLE_DEG:
            grazing += 1
            continue
        r = simulate(c, diameter_m, density, strength_pa)
        if r["airburst"]:                                  # blast from the air burst
            blast, burst_alt = r["deposited_Mt"], r["airburst_alt_m"]
        else:                                              # ground hit, or nothing left to blast
            blast = r["entry_energy_Mt"] - r["deposited_Mt"] if r["ground_velocity"] > 0 else 0.0
            burst_alt = 0.0
        rows.append((c["speed_m_s"] / 1000.0, c["angle_deg"], r["entry_energy_Mt"] * 1000.0,
                     max(r["airburst_alt_m"], 0.0) / 1000.0, float(r["airburst"]),
                     core.overpressure_radius(blast, burst_alt, 1000.0) / 1000.0))

    def spread(col: int) -> list[float]:
        return [round(float(x), 3) for x in np.percentile([row[col] for row in rows], (5, 50, 95))]

    out = {"impactors": len(events), "simulated": len(rows), "grazing_not_simulated": grazing,
           "assumed": {"diameter_m": diameter_m, "density_kg_m3": density, "strength_MPa": strength_pa / 1e6},
           "percentiles": [5, 50, 95],
           "latitude_range_deg": [round(min(c["lat_deg"] for c in conds), 1), round(max(c["lat_deg"] for c in conds), 1)],
           "ground_points": [[round(c["lat_deg"], 2), round(c["lon_deg"], 2)]
                             for c in conds[::max(1, len(conds) // 100)]]}
    if rows:
        out |= {"speed_km_s": spread(0), "angle_deg": spread(1), "energy_kt": spread(2),
                "peak_deposition_alt_km": spread(3), "airburst_fraction": float(np.mean([row[4] for row in rows])),
                "radius_1kPa_km": spread(5)}
    return out


def from_lov(state0, direction, ng, epoch: float, sigma: float, until: float, diameter_m: float,
             density: float, strength_pa: float) -> dict:
    """Propagate one Line-of-Variations clone to its impact and hand it off.
    `direction` is the 1-sigma step in (position, velocity, A2) at `epoch`."""
    direction = np.asarray(direction, float)
    clone = core.NonGrav(ng.A1, ng.A2 + sigma * direction[6], ng.A3)
    for attr in ("r0", "m", "n", "k", "aln"):
        setattr(clone, attr, getattr(ng, attr))
    state = np.asarray(state0, float) + sigma * direction[:6]
    res = engine.propagator().run(epoch, state, [clone], until, ca_limit_au=0.002)
    return hand_off(list(res["impacts"]), diameter_m, density, strength_pa)
