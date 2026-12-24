#!/usr/bin/env python3
"""Thermophysical Yarkovsky/YORP for Bennu and Apophis, checked three ways:

  1. drift rate against published measurements;
  2. equivalent A2 against this engine's own orbit fits (outputs/od_*.json);
  3. the Fourier lookup table inside the propagator against the A2 model.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from nea_engine import PROJECT_ROOT, core, engine  # noqa: E402
from nea_engine import thermophysics as tp  # noqa: E402

PUBLISHED = {
    "Bennu": {"dadt_m_per_yr": -284.6, "source": "Farnocchia et al. 2021, Icarus 369, 114594",
              "yorp_deg_per_day2": 3.63e-6, "yorp_source": "Hergenrother et al. 2019, Nat. Commun. 10, 1291"},
    "Apophis": {"dadt_m_per_yr": -199.0, "source": "Perez-Hernandez & Benet 2022, Commun. Earth Environ. 3, 10"},
}


def surrogate_check(body: tp.Body, result: dict, orbits: int = 6) -> dict:
    """Semimajor-axis drift over whole orbits: Fourier table vs A2 vs theory.

    Position differences are not compared, because periodic terms shift the
    along-track position by an amount that depends on the starting phase (an
    initial-state fit absorbs it). The change in a over whole orbits is secular.
    """
    jpl = engine.jpl_solution(body.designation, "2021-01-01")
    prop = engine.propagator()
    period = engine.elements(engine.heliocentric(jpl.epoch, jpl.state))["period_days"]
    t1 = jpl.epoch + orbits * period

    def a_end(ng) -> float:
        state = prop.run(jpl.epoch, jpl.state, [ng], t1, outputs=[t1])["states"][0, 0, :]
        return engine.elements(engine.heliocentric(t1, state))["a"]

    base = a_end(core.NonGrav())
    scale = core.AU_KM * 1000.0 / ((t1 - jpl.epoch) / 365.25)
    return {"orbits": orbits,
            "dadt_m_per_yr_table": (a_end(tp.surrogate_nongrav(result["table"])) - base) * scale,
            "dadt_m_per_yr_A2": (a_end(core.NonGrav(0.0, result["A2_equivalent"], 0.0)) - base) * scale}


def inertia_sensitivity(values=(100.0, 300.0, 600.0)) -> list[dict]:
    """Apophis' thermal inertia is poorly known: 250-800 (best 600) from
    Herschel (Mueller et al. 2014) but 50-500 in a later re-analysis
    (Licandro et al. 2016)."""
    jpl = engine.jpl_solution("99942", "2021-01-01")
    helio = engine.heliocentric(jpl.epoch, jpl.state)
    mesh = tp.APOPHIS.mesh()
    rows = []
    for gamma in values:
        body = replace(tp.APOPHIS, thermal_inertia=gamma)
        res = tp.orbit_yarkovsky(body, helio, n_anomaly=8, mesh=mesh, config=body.config(n_time=120))
        rows.append({"thermal_inertia": gamma, "A2_au_d2": res["A2_equivalent"],
                     "dadt_m_per_yr": res["dadt_m_per_yr"]})
    return rows


def main() -> None:
    report = {}
    for body in (tp.BENNU, tp.APOPHIS):
        jpl = engine.jpl_solution(body.designation, "2021-01-01")
        helio = engine.heliocentric(jpl.epoch, jpl.state)
        mesh = body.mesh()
        cfg = body.config(n_time=180, self_heating=body.shape == "apophis")
        res = tp.orbit_yarkovsky(body, helio, n_anomaly=12, mesh=mesh, config=cfg)
        entry = {k: res[k] for k in ("A2_equivalent", "dadt_m_per_yr", "obliquity_deg", "yorp_deg_per_day2",
                                     "surface_T_range_K", "max_energy_imbalance", "facets")}
        entry["inputs"] = {"diameter_km": body.diameter_km, "density": body.density,
                           "thermal_inertia": body.thermal_inertia, "bond_albedo": body.bond_albedo,
                           "period_h": body.period_h, "self_heating": cfg.self_heating}
        entry["published"] = PUBLISHED[body.name]
        entry["drift_difference_percent"] = 100.0 * (res["dadt_m_per_yr"] / PUBLISHED[body.name]["dadt_m_per_yr"] - 1)
        od = PROJECT_ROOT / f"outputs/od_{body.designation}.json"
        if od.exists():
            entry["A2_from_orbit_fit"] = json.loads(od.read_text())["A2"]
        entry["surrogate"] = surrogate_check(body, res)
        report[body.name] = entry
        out = PROJECT_ROOT / f"outputs/yarkovsky_table_{body.designation}.npz"
        np.savez(out, table=res["table"], nu=res["nu"], r=res["r"], acc_rtn=res["acc_rtn"],
                 A2=res["A2_equivalent"])
    report["Apophis"]["thermal_inertia_sensitivity"] = inertia_sensitivity()
    (PROJECT_ROOT / "outputs/thermophysics.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
