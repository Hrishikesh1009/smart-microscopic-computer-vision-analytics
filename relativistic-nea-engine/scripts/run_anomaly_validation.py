#!/usr/bin/env python3
"""Synthetic signal-injection tests of the anomaly engine (blueprint section 8.5).

Signals are injected into the real Apophis astrometry and the whole pipeline is
run again:

  A  +2.5 s clock glitch on 5 positions of one station-night
     pass: all 5 quarantined and the state moves by < 10 m
  B  5 mas sinusoidal photocentre wobble, P = 4.2 d, on every optical datum
     pass: detected at P = 4.2 +- 0.05 d with nothing extra quarantined
  C  radial non-gravitational term A1 = 1e-11 au/d^2
     pass: outgassing alert

Each test is also repeated over a range of strengths or targets, to show what
the data can and cannot reveal.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "analysis")]
import anomaly_engine as ae  # noqa: E402
from nea_engine import core  # noqa: E402

AU_M = core.AU_KM * 1000.0
FIELDS = ("type", "t", "jd_utc", "value1", "value2", "sigma1", "sigma2", "obs_r", "obs_v", "tx_itrs_km", "freq_hz")
GLITCH_S, WOBBLE_MAS, WOBBLE_P, WOBBLE_PA, KICK_A1 = 2.5, 5.0, 4.2, 45.0, 1e-11


def clone(o):
    c = core.Observation()
    for name in FIELDS:
        setattr(c, name, getattr(o, name))
    return c


def with_obs(obs, observations):
    return replace(obs, obs=observations)


def inject_clock(obs, index, seconds: float):
    """The station's time stamps read `seconds` late; positions are unchanged."""
    out = list(obs.obs)
    for i in index:
        c = clone(out[i])
        c.t += seconds / 86400.0
        c.jd_utc += seconds / 86400.0
        c.obs_r = np.asarray(c.obs_r) + np.asarray(c.obs_v) * seconds / 86400.0
        out[i] = c
    return with_obs(obs, out)


def inject_wobble(obs, amplitude_mas: float, period_d: float, pa_deg: float):
    u = np.array([np.sin(np.radians(pa_deg)), np.cos(np.radians(pa_deg))])
    out = []
    for o, kind in zip(obs.obs, obs.kind):
        c = clone(o)
        if kind == "optical":
            s = amplitude_mas / 1000.0 * ae.ARCSEC * np.sin(2 * np.pi * o.t / period_d)
            c.value1 += s * u[0] / np.cos(o.value2)
            c.value2 += s * u[1]
        out.append(c)
    return with_obs(obs, out)


def inject_radial(obs, fit, a1: float):
    """Add the difference a radial acceleration makes to every observable."""
    ng = fit.nongrav()
    kicked = ae.nongrav_like(fit.jpl.nongrav, ng.A1 + a1, ng.A2, ng.A3)
    base = core.predict_observations(fit.prop, fit.eop, fit.epoch, fit.state, ng, obs.obs)
    pert = core.predict_observations(fit.prop, fit.eop, fit.epoch, fit.state, kicked, obs.obs)
    out = []
    for i, o in enumerate(obs.obs):
        c = clone(o)
        d1 = pert["value1"][i] - base["value1"][i]
        if o.type == 0:
            d1 = (d1 + np.pi) % (2 * np.pi) - np.pi
            c.value2 += pert["value2"][i] - base["value2"][i]
        c.value1 += d1
        out.append(c)
    return with_obs(obs, out), float(np.max(np.abs(np.asarray(pert["value1"]) - np.asarray(base["value1"]))
                                             [np.array(obs.kind) == "optical"]) / ae.ARCSEC)


def shifted_residuals(fit, shift_arcsec: np.ndarray):
    """A fit whose optical residuals carry an extra signal (no re-fit)."""
    res = dict(fit.result)
    res["residual1"] = np.asarray(res["residual1"]) + shift_arcsec[:, 0] * ae.ARCSEC
    res["residual2"] = np.asarray(res["residual2"]) + shift_arcsec[:, 1] * ae.ARCSEC
    return replace(fit, result=res)


def station_nights(obs, minimum: int = 5):
    nights = defaultdict(list)
    for i, kind in enumerate(obs.kind):
        if kind == "optical":
            nights[(obs.station[i], obs.iso[i][:10])].append(i)
    return {k: v[:minimum] for k, v in nights.items() if len(v) >= minimum}


def distance_m(a, b) -> float:
    return float(np.linalg.norm(a[:3] - b[:3]) * AU_M)


def test_clock(obs, base_first, base_routing, base_final) -> dict:
    rates = ae.sky_rates(base_final)
    sigma = np.array([[o.sigma1, o.sigma2] for o in obs.obs]) / ae.ARCSEC
    nights = station_nights(obs)
    # Sensitivity: how often is the glitch found, over every eligible station-night?
    found, snr = [], {}
    already = base_routing.quarantine
    for key, idx in nights.items():
        if already[idx].any():
            continue
        shift = np.zeros((len(obs), 2))
        shift[idx] = -rates[idx] * GLITCH_S
        routing = ae.route(shifted_residuals(base_final, shift), rates)
        found.append(bool(routing.quarantine[idx].all()))
        err = 1.0 / np.sqrt((1.0 / sigma[idx] ** 2).sum(axis=0))
        snr[key] = float(np.linalg.norm(rates[idx].mean(axis=0) * GLITCH_S / err))

    def full(key):
        idx = nights[key]
        _, routing, final = ae.run_pipeline("99942", inject_clock(obs, idx, GLITCH_S))
        hit = int(routing.quarantine[idx].sum())
        shift = distance_m(final.state, base_final.state)
        cause = [e for e in routing.events if (e["station"], e["night"]) == key]
        return {"station": key[0], "night": key[1], "expected_sigma": snr[key], "quarantined": f"{hit}/{len(idx)}",
                "state_shift_m": shift, "event": cause[0] if cause else None,
                "pass": hit == len(idx) and shift < 10.0}

    best = max(snr, key=snr.get)
    typical = sorted(snr, key=snr.get)[len(snr) // 2]
    out = {"eligible_station_nights": len(found), "detected_fraction": float(np.mean(found)),
           "median_expected_sigma": float(np.median(list(snr.values()))),
           "typical_station_night": full(typical), "most_sensitive_station_night": full(best)}

    # How large a clock error the gate does catch (linearised, all station-nights).
    sweep = {}
    for seconds in (2.5, 10.0, 30.0, 100.0, 300.0):
        hits = []
        for key, idx in nights.items():
            if already[idx].any():
                continue
            shift = np.zeros((len(obs), 2))
            shift[idx] = -rates[idx] * seconds
            hits.append(bool(ae.route(shifted_residuals(base_final, shift), rates).quarantine[idx].all()))
        sweep[f"{seconds:g}"] = float(np.mean(hits))
    out["detected_fraction_by_glitch_s"] = sweep
    # One large enough for the most sensitive night, run through the whole pipeline.
    needed = float(np.ceil(2.0 * ae.NIGHT_SIGNIFICANT / snr[best] * GLITCH_S))
    idx = nights[best]
    _, routing, final = ae.run_pipeline("99942", inject_clock(obs, idx, needed))
    cause = [e for e in routing.events if (e["station"], e["night"]) == best]
    shift = distance_m(final.state, base_final.state)
    hit = int(routing.quarantine[idx].sum())
    out["most_sensitive_night_at_detectable_size"] = {
        "glitch_s": needed, "quarantined": f"{hit}/{len(idx)}", "state_shift_m": shift,
        "event": cause[0] if cause else None, "pass": hit == len(idx) and shift < 10.0}
    out["pass"] = bool(out["detected_fraction"] == 1.0 and out["typical_station_night"]["pass"])
    return out


def test_wobble(obs, base_routing, base_final) -> dict:
    mask = ae.signal_points(base_final, base_routing)

    def full(amplitude):
        _, routing, final = ae.run_pipeline("99942", inject_wobble(obs, amplitude, WOBBLE_P, WOBBLE_PA))
        w = ae.wobble_search(final, routing)
        extra = int((routing.quarantine & ~base_routing.quarantine).sum())
        recovered = bool(w["detected"] and abs(w["period_d"] - WOBBLE_P) <= 0.05)
        return {"amplitude_mas": amplitude, "search": w, "newly_quarantined": extra, "recovered": recovered,
                "pass": bool(recovered and extra == 0)}

    # Linearised sweep for the smallest recoverable amplitude.
    u = np.array([np.sin(np.radians(WOBBLE_PA)), np.cos(np.radians(WOBBLE_PA))])
    smallest = None
    for amplitude in (5, 10, 20, 25, 30, 35, 40, 50, 60, 80):
        shift = np.outer(np.where(mask, np.sin(2 * np.pi * obs.t / WOBBLE_P), 0.0), u) * amplitude / 1000.0
        w = ae.wobble_search(shifted_residuals(base_final, shift), base_routing)
        if w["detected"] and abs(w["period_d"] - WOBBLE_P) <= 0.05:
            smallest = amplitude
            break
    # Cramer-Rao bound on the amplitude from the quoted night uncertainties.
    sigma = np.array([[o.sigma1, o.sigma2] for o in obs.obs]) / ae.ARCSEC * 1000.0
    nights = defaultdict(list)
    for i in np.flatnonzero(mask):
        nights[(obs.station[i], obs.iso[i][:10])].append(i)
    info = sum(1.0 / (1.0 / (1.0 / sigma[idx] ** 2).sum(axis=0) @ (u ** 2)) for idx in nights.values())
    out = {"as_specified": full(WOBBLE_MAS), "smallest_recoverable_linearised_mas": smallest,
           "amplitude_uncertainty_bound_mas": float(np.sqrt(2.0 / info))}
    # Confirm with full re-fits: the orbit absorbs part of the signal.
    for amplitude in (50.0, 80.0, 120.0, 200.0):
        trial = full(amplitude)
        out["smallest_passing_full_pipeline"] = trial
        if trial["recovered"]:
            break
    out["pass"] = out["as_specified"]["pass"]
    return out


def test_kick(obs, base_routing, base_final) -> dict:
    def run(data, routing0, final0):
        injected, largest = inject_radial(data, final0, KICK_A1)
        baseline = ae.outgassing_check("99942", data, routing0, final0.state)
        _, routing, final = ae.run_pipeline("99942", injected)
        result = ae.outgassing_check("99942", injected, routing, final.state)
        return {"largest_sky_effect_arcsec": largest, "baseline": baseline, "injected": result,
                "recovered_change_A1": result["A1"] - baseline["A1"],
                "detection_sigma": result["A1"] / result["sigma"][0],
                "pass": bool(result["alert"] and not baseline["alert"])}

    out = run(obs, base_routing, base_final)
    # For the record: the same test without occultation astrometry.
    less = ae.load("99942", use_occultations=False)
    _, routing, final = ae.run_pipeline("99942", less)
    out["without_occultations"] = run(less, routing, final)
    return out


def main() -> None:
    obs = ae.load("99942")
    first, routing, final = ae.run_pipeline("99942", obs)
    baseline = ae.summarise(final, routing)
    baseline["wobble_on_real_data"] = ae.wobble_search(final, routing)
    report = {"baseline": baseline}
    report["A_clock_glitch"] = test_clock(obs, first, routing, final)
    print("A done", flush=True)
    report["B_binary_wobble"] = test_wobble(obs, routing, final)
    print("B done", flush=True)
    report["C_radial_kick"] = test_kick(obs, routing, final)
    out = ROOT / "outputs/anomaly_injection.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
