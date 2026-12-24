"""Four-stage anomaly detection and physical signal discovery (blueprint section 8).

  1. Pre-fit      catalogue debiasing, Vereš weights, observer-flag de-weighting
                  (done while loading: nea_engine.astrometry / weighting).
  2. Inside OD    chi-square rejection on studentized residuals with hysteresis
                  (Carpino et al. 2003): reject above 3.2, recover below 2.5.
  3. Routing      station-night test against peer stations within +-3 days:
                  QUARANTINED_SENSOR_FAULT (zero weight, logged) or
                  ESCALATED_PHYSICAL (kept, passed to stage 4).
  4. Discovery    weighted Lomb-Scargle for photocentre wobble; A1/A2/A3 against
                  the Yarkovsky ceiling for outgassing. The integrator watchdog
                  (src/watchdog.hpp) is the numerical part of this stage.

    python analysis/anomaly_engine.py --target 99942
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from astropy.timeseries import LombScargle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from nea_engine import PROJECT_ROOT, astrometry, core, engine  # noqa: E402

ARCSEC = astrometry.ARCSEC
DAY_S = 86400.0

REJECT_CHI, RECOVER_CHI = 3.2, 2.5
PEER_WINDOW_D = 3.0
NIGHT_SIGNIFICANT = 4.0     # night-mean residual in sigma before it is routed
PEER_FALSE_ALARM = 0.05     # chance that any of the peers corroborates by accident
CROSS_QUIET = 2.0           # cross-track sigma below which an offset is purely along track
COHERENT_COSINE = 0.7       # same direction within 45 degrees
COHERENT_SIZE = 0.5         # a peer must show at least half the deviation
PERIOD_RANGE_D = (0.5, 100.0)
FAP_LIMIT = 1e-4
STATION_BIAS_NIGHTS = 3     # nights before a station gets its own offset removed
OUTGAS_SIGMA = 3.0
# Recoil scales as 1/density, which is unmeasured for Apophis: raise its ceiling
# from the assumed 2400 kg/m^3 to Itokawa's 1900 kg/m^3 (Fujiwara et al. 2006),
# the measured small S-type analogue. Bennu's density is measured.
DENSITY_ALLOWANCE = {"99942": 2400.0 / 1900.0, "101955": 1.0}

NOMINAL, DOWNWEIGHTED = "NOMINAL", "DOWNWEIGHTED"
REJECTED = "REJECTED_CHI2"
QUARANTINED, ESCALATED = "QUARANTINED_SENSOR_FAULT", "ESCALATED_PHYSICAL"


@dataclass
class Fit:
    result: dict
    obs: astrometry.ObservationSet
    epoch: float
    jpl: object
    prop: object
    eop: object

    @property
    def state(self) -> np.ndarray:
        return np.asarray(self.result["state"])

    def nongrav(self):
        return nongrav_like(self.jpl.nongrav, self.result["A1"], self.result["A2"], self.result["A3"])


def nongrav_like(base, a1: float, a2: float, a3: float):
    ng = core.NonGrav(float(a1), float(a2), float(a3))
    for attr in ("r0", "m", "n", "k", "aln", "amrat_cr", "dt"):
        setattr(ng, attr, getattr(base, attr))
    return ng


def load(target: str, *, use_occultations: bool = True) -> astrometry.ObservationSet:
    """Stage 1: debiased, weighted and flag de-weighted observations.

    Occultation astrometry is used by default: it is the most precise there is,
    and without it A1 cannot be measured well enough to test for outgassing.
    (run_orbit_determination.py holds it out to test the orbit instead.)
    """
    obs = astrometry.load_observations(target, engine.eop_table(), engine.ephemeris())
    if not use_occultations:  # kept out so that they can test the orbit
        obs = obs.select([k != "occultation" for k in obs.kind])
    return obs


def fit_orbit(target: str, obs: astrometry.ObservationSet, *, epoch: str = "2021-01-01", quarantine=None,
              estimate_a13: bool = False, guess: np.ndarray | None = None) -> Fit:
    """Stage 2: differential correction with studentized rejection and hysteresis."""
    eop, prop = engine.eop_table(), engine.propagator()
    t0 = engine.tdb_days(epoch)
    jpl = engine.jpl_solution(target, t0)
    if guess is None:
        guess = jpl.state.copy()
        guess[:3] += 1000.0 / core.AU_KM * np.array([0.6, -0.64, 0.48])
    opt = core.OdOptions()
    opt.reject_chi, opt.recover_chi = REJECT_CHI, RECOVER_CHI
    opt.studentized = True
    opt.reject_radar = True
    opt.estimate_A2 = True
    opt.estimate_A1 = opt.estimate_A3 = estimate_a13
    opt.max_iterations = 40
    if quarantine is not None:
        opt.quarantine = [int(q) for q in quarantine]
    res = core.determine_orbit(prop, eop, t0, guess, nongrav_like(jpl.nongrav, 0.0, 0.0, 0.0), obs.obs, opt)
    return Fit(res, obs, t0, jpl, prop, eop)


# ------------------------------------------------------------------- stage 3
def sky_rates(fit: Fit, step_s: float = 300.0) -> np.ndarray:
    """Apparent motion (dRA*cos(dec)/dt, dDec/dt) in arcsec/s of each optical datum."""
    step = step_s / DAY_S
    later = []
    for o in fit.obs.obs:
        c = core.Observation()
        c.type, c.value1, c.value2, c.sigma1, c.sigma2 = o.type, o.value1, o.value2, o.sigma1, o.sigma2
        c.freq_hz, c.tx_itrs_km = o.freq_hz, o.tx_itrs_km
        c.t, c.jd_utc = o.t + step, o.jd_utc + step
        c.obs_r = np.asarray(o.obs_r) + step * np.asarray(o.obs_v)
        c.obs_v = o.obs_v
        later.append(c)
    state, ng = fit.state, fit.nongrav()
    a = core.predict_observations(fit.prop, fit.eop, fit.epoch, state, ng, fit.obs.obs)
    b = core.predict_observations(fit.prop, fit.eop, fit.epoch, state, ng, later)
    ra = (np.asarray(b["value1"]) - np.asarray(a["value1"]) + np.pi) % (2 * np.pi) - np.pi
    dec = np.asarray(a["value2"])
    out = np.stack([ra * np.cos(dec), np.asarray(b["value2"]) - dec], axis=1) / ARCSEC / step_s
    out[np.array(fit.obs.kind) != "optical"] = 0.0
    return out


def _mean(res: np.ndarray, sig: np.ndarray, idx: np.ndarray):
    """Weighted mean 2-vector and its standard error."""
    w = 1.0 / sig[idx] ** 2
    total = w.sum(axis=0)
    return (w * res[idx]).sum(axis=0) / total, 1.0 / np.sqrt(total)


@dataclass
class Routing:
    tier: np.ndarray                              # one label per observation
    quarantine: np.ndarray                        # bool mask
    events: list = field(default_factory=list)    # observatory-health / clock-drift table


def route(fit: Fit, rates: np.ndarray) -> Routing:
    """Stage 3: two-tier gate on station-night mean residuals."""
    res, obs = fit.result, fit.obs
    kind = np.array(obs.kind)
    optical = kind == "optical"
    residual = np.stack([res["residual1"], res["residual2"]], axis=1) / ARCSEC
    sigma = np.stack([[o.sigma1 for o in obs.obs], [o.sigma2 for o in obs.obs]], axis=1) / ARCSEC
    used = np.asarray(res["used"], bool)
    t = obs.t

    tier = np.where(np.array(obs.flag) != "", DOWNWEIGHTED, NOMINAL).astype(object)
    tier[~used] = REJECTED
    nights = defaultdict(list)
    for i in np.flatnonzero(optical):
        nights[(obs.station[i], obs.iso[i][:10])].append(i)
    keys = list(nights)
    index = [np.array(nights[k]) for k in keys]
    centre = np.array([t[i].mean() for i in index])
    means = [_mean(residual, sigma, i) for i in index]
    z = np.array([np.linalg.norm(m / s) for m, s in means])
    order = np.argsort(centre)
    events = []
    for k, (station, date) in enumerate(keys):
        idx = index[k]
        outlier = z[k] > NIGHT_SIGNIFICANT
        single = not used[idx].all()
        if not (outlier or single):
            continue
        lo = np.searchsorted(centre[order], centre[k] - PEER_WINDOW_D)
        hi = np.searchsorted(centre[order], centre[k] + PEER_WINDOW_D, side="right")
        peers = [j for j in order[lo:hi] if keys[j][0] != station]
        mean, err = means[k]
        vector = mean if outlier else residual[idx[~used[idx]]].mean(axis=0)
        size = float(np.linalg.norm(vector))
        # Bonferroni: with many peers, one of them agreeing by chance is likely.
        needed = np.sqrt(-2.0 * np.log(PEER_FALSE_ALARM / max(len(peers), 1)))
        coherent = []
        for j in peers:
            other, _ = means[j]
            along_vector = float(vector @ other) / size if size > 0 else 0.0
            if (z[j] > needed and along_vector > COHERENT_SIZE * size
                    and along_vector > COHERENT_COSINE * np.linalg.norm(other)):
                coherent.append(keys[j][0])
        event = {"station": station, "night": date, "points": int(idx.size), "significance": float(z[k]),
                 "mean_residual_arcsec": [float(v) for v in mean], "peers": len(peers)}
        if coherent:
            if outlier:
                tier[idx] = ESCALATED
                events.append(event | {"tier": ESCALATED, "stations_agreeing": sorted(set(coherent))})
            else:
                tier[idx[~used[idx]]] = ESCALATED
            continue
        if not outlier:
            if peers:
                tier[idx[~used[idx]]] = QUARANTINED
            continue
        rate = rates[idx].mean(axis=0)
        speed = float(np.linalg.norm(rate))
        clock = None
        if speed > 0:
            along_hat = rate / speed
            cross_hat = np.array([-along_hat[1], along_hat[0]])
            along, cross = float(mean @ along_hat), float(mean @ cross_hat)
            sa = float(np.hypot(*(err * along_hat)))
            sc = float(np.hypot(*(err * cross_hat)))
            if abs(along) > NIGHT_SIGNIFICANT * sa and abs(cross) < CROSS_QUIET * sc:
                # Residual = observed - computed. A clock running fast stamps a
                # position with a later time, so the object appears to lag.
                clock = {"cause": "along-track clock offset", "clock_error_s": -along / speed,
                         "clock_error_sigma_s": sa / speed}
        if clock is None and not peers:
            continue  # nothing to compare with: the chi-square verdict stands
        tier[idx] = QUARANTINED
        events.append(event | {"tier": QUARANTINED} | (clock or {"cause": "single-station offset"}))
    return Routing(tier, tier == QUARANTINED, events)


def run_pipeline(target: str, obs: astrometry.ObservationSet, **kw) -> tuple[Fit, Routing, Fit]:
    """Stages 2 and 3, then a refit with the quarantined data given zero weight."""
    first = fit_orbit(target, obs, **kw)
    routing = route(first, sky_rates(first))
    final = fit_orbit(target, obs, quarantine=routing.quarantine, guess=first.state, **kw)
    return first, routing, final


# ------------------------------------------------------------------- stage 4
def signal_points(fit: Fit, routing: Routing) -> np.ndarray:
    """Optical data for the periodogram: in the fit, or escalated."""
    used = np.asarray(fit.result["used"], bool)
    return (np.array(fit.obs.kind) == "optical") & (used | (routing.tier == ESCALATED)) & ~routing.quarantine


def wobble_search(fit: Fit, routing: Routing, *, directions=(0.0, 45.0, 90.0, 135.0)) -> dict:
    """Weighted Lomb-Scargle of station-night mean residuals along several sky directions.

    Night means are used because positions within one night share their errors;
    treating them as independent manufactures significance. A constant offset per
    station is removed first: station biases sampled once a night alias into a
    false period near one day.
    """
    mask = signal_points(fit, routing)
    obs, res = fit.obs, fit.result
    residual = np.stack([res["residual1"], res["residual2"]], axis=1) / ARCSEC * 1000.0  # mas
    sigma = np.stack([[o.sigma1 for o in obs.obs], [o.sigma2 for o in obs.obs]], axis=1) / ARCSEC * 1000.0
    nights = defaultdict(list)
    for i in np.flatnonzero(mask):
        nights[(obs.station[i], obs.iso[i][:10])].append(i)
    t_all = obs.t
    t, y, e, who = [], [], [], []
    for (station, _), idx in nights.items():
        idx = np.array(idx)
        mean, err = _mean(residual, sigma, idx)
        t.append(t_all[idx].mean())
        y.append(mean)
        e.append(err)
        who.append(station)
    t, y, e, who = np.array(t), np.array(y), np.array(e), np.array(who)
    for station in np.unique(who):
        m = who == station
        if m.sum() >= STATION_BIAS_NIGHTS:
            w = 1.0 / e[m] ** 2
            y[m] -= (w * y[m]).sum(axis=0) / w.sum(axis=0)
    f_lo, f_hi = 1.0 / PERIOD_RANGE_D[1], 1.0 / PERIOD_RANGE_D[0]
    freq = np.arange(f_lo, f_hi, 0.2 / np.ptp(t))
    best = None
    for pa in directions:
        u = np.array([np.sin(np.radians(pa)), np.cos(np.radians(pa))])  # position angle: east of north
        value = y @ u
        err = np.sqrt((e ** 2) @ (u ** 2))
        ls = LombScargle(t, value, err)
        power = ls.power(freq, method="fast")
        k = int(np.argmax(power))
        fap = float(ls.false_alarm_probability(power[k], method="baluev", minimum_frequency=f_lo,
                                               maximum_frequency=f_hi))
        if best is None or power[k] > best["power"]:
            amp = float(np.hypot(*ls.model_parameters(freq[k])[1:3]))
            best = {"period_d": float(1.0 / freq[k]), "power": float(power[k]), "amplitude_mas": amp,
                    "position_angle_deg": pa, "fap_single": fap}
    best["fap"] = min(1.0, best.pop("fap_single") * len(directions))  # several directions were tried
    best["detected"] = best["fap"] < FAP_LIMIT
    best["nights"] = int(len(t))
    best["median_night_sigma_mas"] = float(np.median(e))
    return best


def yarkovsky_ceiling(target: str = "99942", *, refresh: bool = False) -> dict:
    """Largest |A2| the heat solver allows over thermal inertia and obliquity."""
    cache = PROJECT_ROOT / f"outputs/yarkovsky_ceiling_{target}.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    from nea_engine import thermophysics as tp

    body = {"99942": tp.APOPHIS, "101955": tp.BENNU}[target]
    jpl = engine.jpl_solution(target, "2021-01-01")
    helio = engine.heliocentric(jpl.epoch, jpl.state)
    normal = engine.elements(helio)["h_hat"]
    mesh = body.mesh()
    rows = []
    for inertia in (50.0, 100.0, 200.0, 300.0, 600.0):
        for sense, obliquity in ((1.0, 0), (-1.0, 180)):
            trial = replace(body, thermal_inertia=inertia, pole=sense * normal)
            out = tp.orbit_yarkovsky(trial, helio, n_anomaly=8, mesh=mesh, config=trial.config(n_time=120))
            rows.append({"thermal_inertia": inertia, "obliquity_deg": obliquity, "A2": out["A2_equivalent"]})
    report = {"A2_max": max(abs(r["A2"]) for r in rows), "diameter_km": body.diameter_km,
              "density": body.density, "cases": rows}
    cache.write_text(json.dumps(report, indent=1))
    return report


def outgassing_check(target: str, obs: astrometry.ObservationSet, routing: Routing, guess: np.ndarray,
                     ceiling: float | None = None, epoch: str = "2021-01-01") -> dict:
    """Fit A1, A2 and A3 together and compare them with what sunlight can do.

    ``guess`` is a state at ``epoch``.
    """
    fit = fit_orbit(target, obs, epoch=epoch, quarantine=routing.quarantine, estimate_a13=True, guess=guess)
    cov = np.asarray(fit.result["full_covariance"])
    sig = np.sqrt(np.diag(cov))[[7, 6, 8]]
    a = np.array([fit.result["A1"], fit.result["A2"], fit.result["A3"]])
    if ceiling is None:
        ceiling = yarkovsky_ceiling(target)["A2_max"] * DENSITY_ALLOWANCE[target]
    radial = bool(abs(a[0]) > OUTGAS_SIGMA * sig[0])
    transverse = bool(abs(a[1]) > ceiling + OUTGAS_SIGMA * sig[1])
    return {"A1": float(a[0]), "A2": float(a[1]), "A3": float(a[2]), "sigma": [float(v) for v in sig],
            "A2_yarkovsky_max": ceiling, "radial_flag": radial, "transverse_flag": transverse,
            "alert": radial or transverse}


def summarise(fit: Fit, routing: Routing) -> dict:
    res = fit.result
    used = np.asarray(res["used"], bool)
    state = fit.state
    sig = np.sqrt(np.diag(np.asarray(res["covariance"])))
    labels, counts = np.unique(routing.tier.astype(str), return_counts=True)
    optical = (np.array(fit.obs.kind) == "optical") & used
    r = np.stack([res["residual1"], res["residual2"]], axis=1)[optical] / ARCSEC
    return {"observations": len(fit.obs), "used": int(used.sum()), "converged": bool(res["converged"]),
            "normalised_rms": float(res["rms"]), "optical_rms_arcsec": [float(v) for v in np.sqrt((r ** 2).mean(axis=0))],
            "position_vs_jpl_m": float(np.linalg.norm(state[:3] - fit.jpl.state[:3]) * core.AU_KM * 1000),
            "position_sigma_m": float(np.linalg.norm(sig[:3]) * core.AU_KM * 1000),
            "A2": float(res["A2"]), "A2_sigma": float(sig[6]),
            "tiers": {str(k): int(v) for k, v in zip(labels, counts)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="99942")
    args = ap.parse_args()
    obs = load(args.target)
    first, routing, final = run_pipeline(args.target, obs)
    faults = [e for e in routing.events if e["tier"] == QUARANTINED]
    report = {
        "target": args.target,
        "stage1_downweighted": int(sum(f != "" for f in obs.flag)),
        "stage2": summarise(first, routing),
        "stage3": {"after_refit": summarise(final, routing), "station_nights_quarantined": len(faults),
                   "clock_offsets": [e for e in faults if e["cause"] == "along-track clock offset"],
                   "escalated_events": [e for e in routing.events if e["tier"] == ESCALATED],
                   "quarantined_events": faults},
        "stage4": {"wobble": wobble_search(final, routing),
                   "outgassing": outgassing_check(args.target, obs, routing, final.state)},
    }
    out = PROJECT_ROOT / f"outputs/anomaly_{args.target}.json"
    out.write_text(json.dumps(report, indent=1))
    brief = {k: v for k, v in report.items() if k != "stage3"}
    brief["stage3"] = {k: (len(v) if isinstance(v, list) else v) for k, v in report["stage3"].items()}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
