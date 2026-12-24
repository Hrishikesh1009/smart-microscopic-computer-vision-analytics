#!/usr/bin/env python3
"""Blueprint section 8.1: tidal spin change in 2029, its feedback into the
Yarkovsky solver, and atmospheric entry (Chelyabinsk validation).
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from nea_engine import PROJECT_ROOT, core, engine, spin  # noqa: E402
from nea_engine import thermophysics as tp  # noqa: E402


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def flyby_ensemble(n: int = 200, seed: int = 1) -> dict:
    model = spin.APOPHIS_TUMBLER
    t0, q0, w0, _ = spin.initial_state(model)
    check = spin.free_spin(model, q0, w0, t0, t0 + 200)
    p_phi, p_psi = spin.mean_periods(model, check["w"], check["t"])

    start, stop = engine.tdb_days("2029-04-01"), engine.tdb_days("2029-05-01")
    track = spin.earth_track(start, stop)
    nominal = spin.free_spin(model, q0, w0, t0, start, 600.0, 1000)
    q_s, w_s = nominal["q"][-1], nominal["w"][-1]
    main_case = spin.flyby_response(model, track, q_s, w_s)

    # The tumble phase cannot be extrapolated 16 years: sample it.
    rng = np.random.default_rng(seed)
    cycle = model.p_psi_h / 24.0
    orbit = spin.free_spin(model, q_s, w_s, start, start + cycle, 600.0, 1)
    pole = orbit["L"][0] / np.linalg.norm(orbit["L"][0])
    rows = []
    for _ in range(n):
        k = rng.integers(len(orbit["t"]))
        half = 0.5 * rng.uniform(0, 2 * np.pi)
        about_pole = np.concatenate([[np.cos(half)], np.sin(half) * pole])
        r = spin.flyby_response(model, track, quat_mul(about_pole, orbit["q"][k]), orbit["w"][k],
                                dt_s=60.0, settle_days=25.0)
        rows.append((r["p_phi_after_h"], r["momentum_change_percent"], r["momentum_tilt_deg"]))
    rows = np.array(rows)

    def pct(col):
        return [float(v) for v in np.percentile(rows[:, col], [5, 50, 95])]

    dist = np.linalg.norm(track["r"], axis=1)
    return {
        "model_check": {"p_phi_h": p_phi, "published_p_phi_h": model.p_phi_h,
                        "p_psi_h": p_psi, "published_p_psi_h_not_fitted": model.p_psi_h},
        "closest_approach": {"utc": engine.utc_iso(track["t"][dist.argmin()]),
                             "geocentric_km": float(dist.min() * core.AU_KM)},
        "nominal_phase": {k: v for k, v in main_case.items() if k not in ("series", "q_after", "w_after")},
        "ensemble_5_50_95": {"samples": n, "p_phi_after_h": pct(0), "momentum_change_percent": pct(1),
                             "momentum_tilt_deg": pct(2)},
    }


def thermal_feedback(flyby: dict) -> dict:
    """Feed the post-flyby angular momentum and period into the thermal solver."""
    jpl = engine.jpl_solution("99942", "2030-06-01")
    helio = engine.heliocentric(jpl.epoch, jpl.state)
    nominal = flyby["nominal_phase"]
    before = tp.APOPHIS
    after = replace(before, period_h=nominal["p_phi_after_h"], pole=np.array(nominal["pole_after_icrf"]))
    mesh = before.mesh()
    out = {}
    for label, body in (("pre_flyby_spin", before), ("post_flyby_spin", after)):
        res = tp.orbit_yarkovsky(body, helio, n_anomaly=8, mesh=mesh, config=body.config(n_time=120))
        out[label] = {"A2_au_d2": res["A2_equivalent"], "dadt_m_per_yr": res["dadt_m_per_yr"],
                      "obliquity_deg": res["obliquity_deg"]}
    return out


def entry_cases() -> dict:
    def run(d, rho, v, angle, strength, fragments=0):
        c = core.EntryConfig()
        c.diameter_m, c.density, c.velocity, c.angle_deg, c.strength_Pa = d, rho, v, angle, strength
        r = core.simulate_entry(c, fragments)
        if r["airburst"]:  # blast from the energy left in the air, at burst height
            e, alt = r["deposited_Mt"], r["airburst_alt_m"]
        else:  # ground impact: the remaining kinetic energy as a surface burst
            e, alt = r["entry_energy_Mt"] - r["deposited_Mt"], 0.0
        out = {"entry_energy_Mt": r["entry_energy_Mt"], "deposited_in_air_Mt": r["deposited_Mt"],
               "airburst": bool(r["airburst"]), "peak_deposition_alt_km": max(r["airburst_alt_m"], 0.0) / 1000.0,
               "ground_velocity_km_s": r["ground_velocity"] / 1000.0, "blast_energy_Mt": e,
               "radius_km": {f"{p / 1000:g} kPa": core.overpressure_radius(e, alt, p) / 1000.0
                             for p in (1000, 4000, 20000)}}
        if fragments and "strewn" in r:
            s = r["strewn"]
            out["strewn_field_km"] = {"centre_downrange": s["center_m"] / 1000, "semi_major": s["semi_major_m"] / 1000,
                                      "semi_minor": s["semi_minor_m"] / 1000}
        return out

    cheb = run(19.8, 3300, 19160, 18.3, 4e6, fragments=200)
    cheb["observed"] = {"energy_Mt": "0.44-0.59", "peak_brightness_alt_km": 29.7,
                        "overpressure_40km_kPa": 3.2,
                        "model_overpressure_40km_kPa": core.overpressure(cheb["blast_energy_Mt"],
                                                                         cheb["peak_deposition_alt_km"] * 1000,
                                                                         40000) / 1000}
    # Hypothetical: an Apophis-sized body hitting at 45 degrees.
    v_hit = float(np.hypot(5.84e3, 11.19e3))
    return {"chelyabinsk_2013": cheb, "hypothetical_apophis_size_impact": run(340, 2400, v_hit, 45, 3e6)}


def main() -> None:
    flyby = flyby_ensemble()
    report = {"flyby_2029_spin": flyby, "yarkovsky_feedback": thermal_feedback(flyby), "entry": entry_cases()}
    (PROJECT_ROOT / "outputs/spin_and_entry.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
