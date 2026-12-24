#!/usr/bin/env python3
"""Verification gate: ten-year trajectory residuals against JPL Horizons.

Two figures are reported for every arc, and they answer different questions.

unfitted  Start from the Horizons state vector at the first epoch and integrate.
          Sensitive to the precision of that single starting vector.
fitted    Adjust only the initial state (and A2 where noted) by least squares to
          the Horizons positions; every force model stays fixed. Measures whether
          the dynamics agree with JPL's.

    python scripts/validate_horizons.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from nea_engine import PROJECT_ROOT, core, engine  # noqa: E402

AU_M = core.AU_KM * 1000.0
GATE_M = 50.0

# label, designation, start, stop, fit A2?, starting A2 guess (au/d^2)
CASES = [
    ("Apophis 2019-2029 (before flyby)", "99942", "2019-01-01", "2029-01-01", False, None),
    ("Apophis 2016-2026", "99942", "2016-01-01", "2026-01-01", False, None),
    ("Apophis 2024-2034 (through flyby)", "99942", "2024-01-01", "2034-01-01", False, None),
    ("Bennu 2005-2015", "101955", "2005-01-01", "2015-01-01", True, -4.6e-14),
]


def grid(start: str, stop: str, step_days: float) -> np.ndarray:
    return np.arange(engine.tdb_days(start), engine.tdb_days(stop) + 1e-9, step_days)


def rms_m(residual: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))) * AU_M)


def residuals(desig: str, start: str, stop: str, *, nbody: bool = False, epsilon: float = 1e-9,
              step_days: float = 20.0, nongrav: bool = True, **force) -> dict:
    """Unfitted propagation from the first Horizons state."""
    times = grid(start, stop, step_days)
    truth = engine.horizons_states(desig, times)
    ng = engine.jpl_solution(desig, times[0]).nongrav if nongrav else core.NonGrav()
    prop = engine.propagator(epsilon=epsilon, **force)
    wall = time.time()
    res = prop.run(times[0], truth[0], [ng], times[-1], outputs=list(times), nbody=nbody, watchdog=True)
    wall = time.time() - wall
    got = res["states"][:, 0, :]
    dr = np.linalg.norm(got[:, :3] - truth[:, :3], axis=1) * AU_M
    return {"rms_m": rms_m(got[:, :3] - truth[:, :3]), "max_m": float(dr.max()), "end_m": float(dr[-1]),
            "steps": int(res["steps"]), "min_dt_s": float(res["min_dt"]) * 86400.0, "wall_s": wall,
            "watchdog_faults": int(res["watchdog_faults"]), "watchdog_rollbacks": len(res["watchdog_events"]),
            "t": times, "dr_m": dr, "approaches": res["approaches"]}


def fitted_residuals(desig: str, start: str, stop: str, *, fit_a2: bool = False, a2_guess: float | None = None,
                     step_days: float = 20.0, iterations: int = 6, **force) -> dict:
    """Least-squares fit of the initial state (optionally A2) to Horizons positions."""
    times = grid(start, stop, step_days)
    truth = engine.horizons_states(desig, times)
    base = engine.jpl_solution(desig, times[0]).nongrav
    prop = engine.propagator(**force)
    x = truth[0].copy()
    a2 = base.A2 if a2_guess is None else a2_guess
    npar = 7 if fit_a2 else 6
    for _ in range(iterations):
        ng = core.NonGrav(base.A1, a2, base.A3)
        for attr in ("r0", "m", "n", "k", "aln", "amrat_cr", "dt"):
            setattr(ng, attr, getattr(base, attr))
        res = prop.run(times[0], x, [ng], times[-1], outputs=list(times), variational=True)
        resid = truth[:, :3] - res["states"][:, 0, :3]
        rms = rms_m(resid)
        H = res["partials"][:, :3, :npar].reshape(-1, npar)
        scale = np.linalg.norm(H, axis=0)
        dx = np.linalg.lstsq(H / scale, resid.ravel(), rcond=None)[0] / scale
        x_used, a2_used = x, a2
        x = x + dx[:6]
        a2 = a2 + dx[6] if fit_a2 else a2
    return {"rms_m": rms, "A2": float(a2_used),
            "dr0_m": float(np.linalg.norm(x_used[:3] - truth[0, :3]) * AU_M),
            "dv0_um_s": float(np.linalg.norm(x_used[3:] - truth[0, 3:]) * AU_M / 86400.0 * 1e6)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs/validation_horizons.json")
    args = ap.parse_args()
    report = []
    print(f"{'arc':36s} {'unfitted RMS m':>15s} {'fitted RMS m':>13s} {'n-body RMS m':>13s} {'gate <50 m':>11s}")
    for label, desig, start, stop, fit_a2, a2 in CASES:
        u = residuals(desig, start, stop)
        nb = residuals(desig, start, stop, nbody=True)
        f = fitted_residuals(desig, start, stop, fit_a2=fit_a2, a2_guess=a2)
        verdict = "pass" if u["rms_m"] < GATE_M else ("pass (fit)" if f["rms_m"] < GATE_M else "FAIL")
        print(f"{label:36s} {u['rms_m']:15.1f} {f['rms_m']:13.1f} {nb['rms_m']:13.1f} {verdict:>11s}")
        report.append({"arc": label, "unfitted": {k: u[k] for k in ("rms_m", "max_m", "steps", "min_dt_s", "wall_s",
                                                         "watchdog_faults", "watchdog_rollbacks")},
                       "n_body_rms_m": nb["rms_m"], "n_body_watchdog_faults": nb["watchdog_faults"],
                       "fitted": f, "verdict": verdict})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print("written", args.out)


if __name__ == "__main__":
    main()
