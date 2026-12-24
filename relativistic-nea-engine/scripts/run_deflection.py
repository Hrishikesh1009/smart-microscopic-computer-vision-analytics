#!/usr/bin/env python3
"""Blueprint section 12.1: deflection before the 2029 flyby and intercept design.

Scenario: a VIRTUAL Apophis that sits in the middle of the 2036 keyhole (the real
orbit is nowhere near it). The script measures
  * how far a given change of speed moves the 2029 B-plane point, by date;
  * the change needed to clear the keyhole, and whether the deflected body still
    hits in 2036 (full propagation, not the linear estimate);
  * what a kinetic impactor or a gravity tractor can deliver;
  * Earth-to-Apophis Lambert transfers, porkchop plots and the latest launch date.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "python"), str(HERE)]
from nea_engine import PROJECT_ROOT, core, engine, keyholes  # noqa: E402
from nea_engine import thermophysics as tp  # noqa: E402
from run_keyholes import orbit_solution  # noqa: E402

AU_M = core.AU_KM * 1000.0
DAY = 86400.0
KM_S = core.AU_KM / DAY      # au/day -> km/s


class Scenario:
    def __init__(self) -> None:
        state, cov, epoch, ng = orbit_solution()
        report = json.loads((PROJECT_ROOT / "outputs/keyholes_apophis.json").read_text())
        hole = next(k for k in report["keyholes"] if k["impact"] and k["return_utc"].startswith("2036"))
        self.hole, self.ng = hole, ng
        self.lov = keyholes.build_lov(state, cov, epoch, ng)
        t_pre = self.lov.spec.epoch
        step = hole["sigma"] * np.asarray(self.lov.spec.direction)     # state (6) and A2
        self.virtual = np.asarray(self.lov.spec.state) + step[:6]
        ng.A2 = ng.A2 + float(step[6])
        self.prop = engine.propagator()
        self.t_first = engine.tdb_days("2027-01-01")
        back = self.prop.run(t_pre, self.virtual, [ng], self.t_first, keep_trajectory=True, detect=False)
        self.trajectory = back["trajectory"]
        self.mass_kg = tp.APOPHIS.mass_kg

    def state(self, t: float) -> np.ndarray:
        x, v = self.trajectory.eval(np.array([t]))
        return np.concatenate([x[0], v[0]])

    def bplane(self, t0: float, state: np.ndarray, ng=None, dv_m_s: float = 0.0) -> dict:
        """2029 B-plane point after an along-velocity change of speed at t0."""
        kicks = [core.Impulse(t0, np.zeros(3), dv_m_s * DAY / AU_M, 0)] if dv_m_s else []
        run = self.prop.run(t0, state, [ng or self.ng], engine.tdb_days("2029-05-01"), impulses=kicks,
                            ca_limit_au=0.01)
        ca = min(run["approaches"], key=lambda e: e["dist_au"])
        eph = engine.ephemeris()
        v_earth = np.asarray(eph.state(399, ca["t"])[1]) - np.asarray(eph.state(10, ca["t"])[1])
        b = core.opik_bplane(ca["r"], ca["v"], v_earth)
        return {"xi_km": b["xi"] * core.AU_KM, "zeta_km": b["zeta"] * core.AU_KM, "t_ca": ca["t"],
                "distance_km": ca["dist_au"] * core.AU_KM}

    def hits_2036(self, t0: float, state: np.ndarray, ng=None, dv_m_s: float = 0.0) -> dict:
        kicks = [core.Impulse(t0, np.zeros(3), dv_m_s * DAY / AU_M, 0)] if dv_m_s else []
        run = self.prop.run(t0, state, [ng or self.ng], engine.tdb_days("2036-06-01"), impulses=kicks,
                            ca_limit_au=0.05)
        later = [e for e in run["approaches"] + run["impacts"] if e["t"] > engine.tdb_days("2035-01-01")]
        if not later:
            return {"impact": False, "min_distance_km": None}
        best = min(later, key=lambda e: e["dist_au"])
        return {"impact": bool(run["impacts"]), "min_distance_km": best["dist_au"] * core.AU_KM,
                "utc": engine.utc_iso(best["t"], 0)}


def sensitivity(sc: Scenario, dates) -> list[dict]:
    """Shift of zeta per 1 mm/s along-velocity, by the date it is applied."""
    rows = []
    for date in dates:
        t = engine.tdb_days(date)
        s = sc.state(t)
        base = sc.bplane(t, s)
        moved = sc.bplane(t, s, dv_m_s=1e-3)
        per_mm = moved["zeta_km"] - base["zeta_km"]
        clear = sc.hole["width_m"] / 2000.0        # km from the middle to an edge
        rows.append({"date": date, "zeta_shift_km_per_mm_s": per_mm,
                     "dv_to_leave_keyhole_um_s": clear / abs(per_mm) * 1000.0,
                     "dv_for_10_widths_um_s": 10 * sc.hole["width_m"] / 1000.0 / abs(per_mm) * 1000.0})
    return rows


def verify(sc: Scenario, date: str, dv_m_s: float, predicted_per_mm: float) -> dict:
    t = engine.tdb_days(date)
    s = sc.state(t)
    base, moved = sc.bplane(t, s), sc.bplane(t, s, dv_m_s=dv_m_s)
    return {"date": date, "dv_mm_s": dv_m_s * 1000, "zeta_shift_km": moved["zeta_km"] - base["zeta_km"],
            "linear_prediction_km": predicted_per_mm * dv_m_s * 1000,
            "before_2036": sc.hits_2036(t, s), "after_2036": sc.hits_2036(t, s, dv_m_s=dv_m_s)}


def tractor(sc: Scenario, start: str, months: float, spacecraft_kg: float = 1000.0, standoff_m: float = 340.0) -> dict:
    """Gravity tractor hovering ahead of the asteroid for `months`."""
    t0 = engine.tdb_days(start)
    accel = core.tractor_accel(spacecraft_kg, standoff_m)        # m/s^2
    ng = core.NonGrav(sc.ng.A1, sc.ng.A2, sc.ng.A3)
    for attr in ("r0", "m", "n", "k", "aln", "amrat_cr", "dt"):
        setattr(ng, attr, getattr(sc.ng, attr))
    ng.tractor, ng.tractor_t0, ng.tractor_t1 = accel * DAY ** 2 / AU_M, t0, t0 + months * 30.4375
    s = sc.state(t0)
    base, moved = sc.bplane(t0, s), sc.bplane(t0, s, ng=ng)
    return {"start": start, "months": months, "spacecraft_kg": spacecraft_kg, "standoff_m": standoff_m,
            "acceleration_m_s2": accel, "total_dv_mm_s": accel * months * 30.4375 * DAY * 1000,
            "zeta_shift_km": moved["zeta_km"] - base["zeta_km"], "after_2036": sc.hits_2036(t0, s, ng=ng)}


def porkchop(sc: Scenario, sens: list[dict], spacecraft_kg: float, beta: float, c3_max: float,
             step_days: float = 5.0) -> dict:
    """Lambert grid Earth -> Apophis and the B-plane shift of an impact."""
    eph = engine.ephemeris()
    launch = np.arange(engine.tdb_days("2027-01-01"), engine.tdb_days("2029-01-01"), step_days)
    tof = np.arange(60.0, 601.0, step_days)
    s_t = np.array([engine.tdb_days(r["date"]) for r in sens])
    s_v = np.array([r["zeta_shift_km_per_mm_s"] for r in sens])
    c3 = np.full((len(tof), len(launch)), np.nan)
    v_arr = np.full_like(c3, np.nan)
    shift = np.full_like(c3, np.nan)
    last_arrival = engine.tdb_days("2029-03-01")
    for i, t_dep in enumerate(launch):
        re, ve, _ = eph.state(399, t_dep)
        rs, vs, _ = eph.state(10, t_dep)
        r1, v1e = np.asarray(re) - rs, np.asarray(ve) - vs
        for j, dt in enumerate(tof):
            t_arr = t_dep + dt
            if t_arr > last_arrival:
                break
            a = sc.state(t_arr)
            rs2, vs2, _ = eph.state(10, t_arr)
            r2, v2a = a[:3] - rs2, a[3:] - vs2
            best = None
            for sol in core.lambert(r1, r2, float(dt), core.GM_SUN, False, 2):
                c = float(np.sum((np.asarray(sol["v1"]) - v1e) ** 2)) * KM_S ** 2
                if best is None or c < best[0]:
                    best = (c, sol)
            if best is None:
                continue
            u = (np.asarray(best[1]["v2"]) - v2a) * KM_S * 1000.0      # spacecraft minus asteroid, m/s
            vhat = v2a / np.linalg.norm(v2a)
            dv_along = beta * spacecraft_kg * float(u @ vhat) / sc.mass_kg   # m/s
            c3[j, i], v_arr[j, i] = best[0], np.linalg.norm(u) / 1000.0
            shift[j, i] = dv_along * 1000.0 * np.interp(t_arr, s_t, s_v)
    return {"launch": launch, "tof": tof, "c3": c3, "v_arrival_km_s": v_arr, "zeta_shift_km": shift,
            "c3_max": c3_max}


def windows(grid: dict, required_km: float) -> dict:
    ok = (grid["c3"] <= grid["c3_max"]) & (np.abs(grid["zeta_shift_km"]) >= required_km)
    launch_ok = np.flatnonzero(ok.any(axis=0))
    out = {"required_shift_km": required_km, "c3_max_km2_s2": grid["c3_max"], "feasible_cells": int(ok.sum())}
    if len(launch_ok):
        last = launch_ok[-1]
        j = int(np.nanargmax(np.where(ok[:, last], np.abs(grid["zeta_shift_km"][:, last]), -1)))
        out.update({"first_launch": engine.utc_iso(grid["launch"][launch_ok[0]], 0)[:10],
                    "latest_launch": engine.utc_iso(grid["launch"][last], 0)[:10],
                    "latest_launch_tof_days": float(grid["tof"][j]), "latest_c3": float(grid["c3"][j, last]),
                    "latest_shift_km": float(grid["zeta_shift_km"][j, last])})
    j, i = np.unravel_index(np.nanargmin(grid["c3"]), grid["c3"].shape)
    out["minimum_energy"] = {"launch": engine.utc_iso(grid["launch"][i], 0)[:10], "tof_days": float(grid["tof"][j]),
                             "c3": float(grid["c3"][j, i]), "v_arrival_km_s": float(grid["v_arrival_km_s"][j, i]),
                             "zeta_shift_km": float(grid["zeta_shift_km"][j, i])}
    return out


def plot(grid: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    year = lambda t: 2000.0 + t / 365.25          # noqa: E731
    x, y = year(grid["launch"]), grid["tof"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=130, sharey=True)
    for ax, z, levels, label in (
            (axes[0], grid["c3"], np.linspace(0, 60, 13), "departure C3 (km$^2$/s$^2$)"),
            (axes[1], np.log10(np.abs(grid["zeta_shift_km"]) + 1e-3), np.linspace(-1, 4, 11),
             "log10 B-plane shift (km)")):
        im = ax.contourf(x, y, z, levels=levels, cmap="viridis", extend="both")
        ax.contour(x, y, grid["c3"], levels=[grid["c3_max"]], colors="white", linewidths=1.2)
        fig.colorbar(im, ax=ax, label=label)
        ax.set_xlabel("launch date (year)")
    axes[0].set_ylabel("time of flight (days)")
    axes[0].set_title("Energy needed (white: C3 limit)")
    axes[1].set_title("Effect of a kinetic impact on the 2029 B-plane")
    fig.suptitle("Earth to Apophis: kinetic-impactor porkchop plots")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spacecraft-kg", type=float, default=570.0, help="impactor mass (DART: about 570 kg)")
    ap.add_argument("--beta", type=float, default=1.0, help="momentum enhancement; DART measured about 3.6")
    ap.add_argument("--c3-max", type=float, default=30.0)
    args = ap.parse_args()

    sc = Scenario()
    dates = ["2027-01-01", "2027-07-01", "2028-01-01", "2028-07-01", "2028-10-01", "2029-01-01", "2029-02-01",
             "2029-03-01"]
    sens = sensitivity(sc, dates)
    check = verify(sc, "2028-01-01", 1e-4, sens[2]["zeta_shift_km_per_mm_s"])
    grid = porkchop(sc, sens, args.spacecraft_kg, args.beta, args.c3_max)
    report = {
        "scenario": "virtual impactor in the middle of the 2036 keyhole",
        "keyhole": {"width_m": sc.hole["width_m"], "sigmas_from_real_orbit": abs(sc.hole["sigma"])},
        "asteroid_mass_kg": sc.mass_kg, "sensitivity": sens, "nonlinear_check": check,
        "gravity_tractor": [tractor(sc, "2027-07-01", 1.0), tractor(sc, "2027-07-01", 6.0)],
        "impactor": {"mass_kg": args.spacecraft_kg, "c3_max_km2_s2": args.c3_max, "cases": []},
    }
    half_width, ten = sc.hole["width_m"] / 2000.0, 10 * sc.hole["width_m"] / 1000.0
    for beta in (args.beta, 3.6):        # 1 = no ejecta help; 3.6 = DART's measured value
        scaled = {**grid, "zeta_shift_km": grid["zeta_shift_km"] * beta / args.beta}
        report["impactor"]["cases"].append({"beta": beta, "leave_keyhole": windows(scaled, half_width),
                                            "clear_by_10_widths": windows(scaled, ten)})
    out = PROJECT_ROOT / "outputs"
    (out / "deflection.json").write_text(json.dumps(report, indent=1))
    np.savez_compressed(out / "porkchop.npz", **{k: v for k, v in grid.items() if k != "c3_max"})
    plot(grid, out / "porkchop.png")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
