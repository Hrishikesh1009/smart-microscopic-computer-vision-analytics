#!/usr/bin/env python3
"""Fit an orbit (state + Yarkovsky A2) to real MPC optical and JPL radar data.

Checks, all against independent references:
  * state and A2 against JPL's published solution;
  * occultation astrometry held out of the fit, then predicted;
  * the effect of adding stellar aberration (as the original blueprint asked);
  * the effect of star-catalogue debiasing.

    python scripts/run_orbit_determination.py --target 99942
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from nea_engine import PROJECT_ROOT, astrometry, core, engine, ingest  # noqa: E402

ARCSEC = astrometry.ARCSEC
AU_M = core.AU_KM * 1000.0


def angular_rms(res1, res2, mask) -> tuple[float, float]:
    return (float(np.sqrt(np.mean((res1[mask] / ARCSEC) ** 2))),
            float(np.sqrt(np.mean((res2[mask] / ARCSEC) ** 2))))


def aberration_shift(obs: list, predicted: dict) -> tuple[np.ndarray, np.ndarray]:
    """Change in (RA*cos(dec), Dec) if annual+diurnal aberration were applied."""
    d_ra, d_dec = [], []
    for o, ra, dec in zip(obs, predicted["value1"], predicted["value2"]):
        u = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
        beta = np.asarray(o.obs_v) / core.C_AUD
        a = u + beta - (u @ beta) * u
        a /= np.linalg.norm(a)
        d_ra.append((np.arctan2(a[1], a[0]) - ra + np.pi) % (2 * np.pi) - np.pi)
        d_dec.append(np.arcsin(a[2]) - dec)
    dec = np.asarray(predicted["value2"])
    return np.array(d_ra) * np.cos(dec), np.array(d_dec)


def fit(target: str, epoch: str = "2021-01-01", use_debias: bool = True, radar: bool = True,
        offset_km: float = 1000.0, occultations_in_fit: bool = False, before: str | None = None) -> dict:
    eph, eop = engine.ephemeris(), engine.eop_table()
    obs = astrometry.load_observations(target, eop, eph, radar=radar, use_debias=use_debias)
    held_out = np.array([k == "occultation" for k in obs.kind])
    train = obs if occultations_in_fit else obs.select(~held_out)
    if before is not None:  # only what was known before this UTC date
        train = train.select(np.array([iso[:10] < before for iso in train.iso]))
    t0 = engine.tdb_days(epoch)
    jpl = engine.jpl_solution(target, t0)
    guess = jpl.state.copy()
    guess[:3] += offset_km / core.AU_KM * np.array([0.6, -0.64, 0.48])
    prop = engine.propagator()
    ng0 = core.NonGrav(jpl.nongrav.A1, 0.0, 0.0)  # start without any Yarkovsky knowledge
    for attr in ("r0", "m", "n", "k", "aln", "amrat_cr", "dt"):
        setattr(ng0, attr, getattr(jpl.nongrav, attr))
    opt = core.OdOptions()
    opt.estimate_A2 = True
    # Stage 2 of the anomaly engine: studentized rejection with hysteresis.
    opt.reject_chi, opt.recover_chi = 3.2, 2.5
    opt.studentized = opt.reject_radar = True
    opt.max_iterations = 40
    res = core.determine_orbit(prop, eop, t0, guess, ng0, train.obs, opt)
    return {"obs": obs, "train": train, "held_out": obs.select(held_out), "jpl": jpl, "epoch": t0,
            "prop": prop, "eop": eop, "res": res}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="99942")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    f = fit(args.target)
    res, train, jpl = f["res"], f["train"], f["jpl"]
    used = np.asarray(res["used"], bool)
    r1, r2 = np.asarray(res["residual1"]), np.asarray(res["residual2"])
    kind = np.array(train.kind)
    optical = (kind == "optical") & used
    state = np.asarray(res["state"])
    cov = np.asarray(res["covariance"]).reshape(7, 7)
    sig = np.sqrt(np.diag(cov))

    report = {
        "target": args.target,
        "jpl_orbit_id": jpl.orbit_id,
        "observations": {"optical": int((kind == "optical").sum()), "delay": int((kind == "delay").sum()),
                         "doppler": int((kind == "doppler").sum()), "rejected": int(res["rejected"])},
        "converged": bool(res["converged"]),
        "iterations": int(res["iterations"]),
        "normalised_rms": float(res["rms"]),
        "optical_rms_arcsec": angular_rms(r1, r2, optical),
        "position_vs_jpl_m": float(np.linalg.norm(state[:3] - jpl.state[:3]) * AU_M),
        "velocity_vs_jpl_mm_s": float(np.linalg.norm(state[3:] - jpl.state[3:]) * AU_M / 86400 * 1000),
        "position_sigma_m": float(np.linalg.norm(sig[:3]) * AU_M),
        "A2": float(res["A2"]), "A2_sigma": float(sig[6]), "A2_jpl": float(jpl.params.get("A2", 0.0)),
    }
    for name, mask in (("delay_us", kind == "delay"), ("doppler_hz", kind == "doppler")):
        if (mask & used).any():
            scale = 1e6 if name == "delay_us" else 1.0
            report["radar_rms_" + name] = float(np.sqrt(np.mean((r1[mask & used] * scale) ** 2)))

    # What the blueprint's extra stellar-aberration step would do.
    pred = core.predict_observations(f["prop"], f["eop"], f["epoch"], state, jpl.nongrav, train.obs)
    d_ra, d_dec = aberration_shift(train.obs, pred)
    report["optical_rms_arcsec_with_aberration"] = angular_rms(r1 - d_ra, r2 - d_dec, optical)

    # Held-out occultation astrometry (independent of the fit).
    occ = f["held_out"]
    if len(occ):
        ng = core.NonGrav(jpl.nongrav.A1, res["A2"], 0.0)
        for attr in ("r0", "m", "n", "k", "aln"):
            setattr(ng, attr, getattr(jpl.nongrav, attr))
        p = core.predict_observations(f["prop"], f["eop"], f["epoch"], state, ng, occ.obs)
        rows = []
        for o, ra, dec, when, rng in zip(occ.obs, p["value1"], p["value2"], occ.iso, p["range_au"]):
            dra = ((o.value1 - ra + np.pi) % (2 * np.pi) - np.pi) * np.cos(o.value2)
            ddec = o.value2 - dec
            sep = float(np.hypot(dra, ddec))
            rows.append({"time": when, "residual_mas": sep / ARCSEC * 1000,
                         "sky_plane_m": sep * rng * AU_M, "quoted_sigma_mas": o.sigma2 / ARCSEC * 1000})
        report["held_out_occultations"] = rows

    if len(f["held_out"]):
        full = fit(args.target, occultations_in_fit=True)
        fr, fs = full["res"], np.asarray(full["res"]["state"])
        fsig = np.sqrt(np.diag(np.asarray(fr["covariance"]).reshape(7, 7)))
        is_occ = np.array([k == "occultation" for k in full["train"].kind])
        resid = np.hypot(np.asarray(fr["residual1"])[is_occ], np.asarray(fr["residual2"])[is_occ]) / ARCSEC * 1000
        report["with_occultations_in_fit"] = {
            "position_vs_jpl_m": float(np.linalg.norm(fs[:3] - jpl.state[:3]) * AU_M),
            "position_sigma_m": float(np.linalg.norm(fsig[:3]) * AU_M),
            "A2": float(fr["A2"]), "A2_sigma": float(fsig[6]),
            "occultation_residuals_mas": [round(float(v), 2) for v in resid]}

    plain = fit(args.target, use_debias=False)
    pu = np.asarray(plain["res"]["used"], bool) & (np.array(plain["train"].kind) == "optical")
    report["without_debias"] = {
        "optical_rms_arcsec": angular_rms(np.asarray(plain["res"]["residual1"]),
                                          np.asarray(plain["res"]["residual2"]), pu),
        "position_vs_jpl_m": float(np.linalg.norm(np.asarray(plain["res"]["state"])[:3] - jpl.state[:3]) * AU_M),
        "A2": float(plain["res"]["A2"])}

    out = args.out or PROJECT_ROOT / f"outputs/od_{args.target}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
