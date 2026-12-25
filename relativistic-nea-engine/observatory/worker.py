"""One heavy job in its own process: python -m observatory.worker KIND ID OUT.
Progress goes to stdout as JSON lines; the result is written to OUT."""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from nea_engine import astrometry, core, engine, ingest

from . import bodies, smallbody

MAX_OPTICAL = 12000
FIRST_DATE = "1990-01-02"          # the bundled DE441 excerpt starts in 1990


def progress(fraction: float, message: str) -> None:
    print(json.dumps({"progress": fraction, "message": message}), flush=True)


def jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    raise TypeError(type(x))


def observations(des: str) -> tuple[astrometry.ObservationSet, list[str]]:
    notes = []
    eop, eph = engine.eop_table(), engine.ephemeris()
    rows = ingest.fetch_observations(des, max_age_h=1.0)
    saved = (ingest.DATA / f"obs/{des}_ades.json").stat().st_mtime
    if time.time() - saved > 3700:
        notes.append("The Minor Planet Center could not be reached: these observations were downloaded on "
                     f"{time.strftime('%d %b %Y %H:%M UTC', time.gmtime(saved))}.")
    usable = sorted((r for r in rows if r.get("obstime") and r["obstime"] >= FIRST_DATE), key=lambda r: r["obstime"])
    older = sum(1 for r in rows if r.get("obstime") and r["obstime"] < FIRST_DATE)
    if older:
        notes.append(f"{older} observations before 1990 were left out (outside the bundled ephemeris).")
    if len(usable) > MAX_OPTICAL:
        notes.append(f"Only the most recent {MAX_OPTICAL:,} of {len(usable):,} observations were used.")
        usable = usable[-MAX_OPTICAL:]
    obs = astrometry.optical_observations(usable, ingest.fetch_obscodes(), eop, eph)
    radar = ingest.fetch_radar(des, max_age_h=1.0)
    if int(radar.get("count", 0)):
        i = radar["fields"].index("epoch")
        radar = radar | {"data": [r for r in radar["data"] if r[i] >= FIRST_DATE]}
        extra = astrometry.radar_observations(radar, eop, eph)
        for f in astrometry.ObservationSet.FIELDS:
            getattr(obs, f).extend(getattr(extra, f))
    return obs, notes


def anomaly_job(des: str) -> dict:
    import anomaly_engine as ae

    progress(0.02, "reading the orbit from JPL")
    d = smallbody.fetch(des)
    if smallbody.is_comet(d):
        raise RuntimeError("the pipeline is for asteroids; comets need outgassing terms in the main fit")
    des = d["object"]["des"]
    engine.DEFAULT_FORCE = {"self_belt": smallbody.belt_number(d)}
    progress(0.06, "downloading telescope observations from the Minor Planet Center")
    obs, notes = observations(des)
    if len(obs) < 30:
        raise RuntimeError(f"only {len(obs)} usable observations: too few to fit an orbit and test it")
    middle = float(np.median(obs.t))
    epoch = engine.utc_iso(middle, 0)[:10]
    progress(0.15, f"stages 1–2: fitting an orbit to {len(obs):,} observations")
    first = ae.fit_orbit(des, obs, epoch=epoch)
    if not first.result["converged"]:
        notes.append("The first orbit fit did not fully converge; treat every result below with caution.")
    progress(0.45, "stage 3: testing unusual nights against other observatories")
    routing = ae.route(first, ae.sky_rates(first))
    final = ae.fit_orbit(des, obs, epoch=epoch, quarantine=routing.quarantine, guess=first.state)
    progress(0.65, "stage 4: searching for a periodic wobble")
    try:
        wobble = ae.wobble_search(final, routing)
    except Exception:
        wobble = None
        notes.append("Too few observing nights for the periodicity search.")
    progress(0.75, "stage 4: computing how strong sunlight recoil could be")
    ceiling_info, ceiling = None, None
    if des not in ae.DENSITY_ALLOWANCE:
        ceiling_info = smallbody.yarkovsky_ceiling(d)
        ceiling = ceiling_info["A2_max"]
    progress(0.85, "stage 4: fitting radial, along-track and normal accelerations")
    try:
        outgas = ae.outgassing_check(des, obs, routing, final.state, ceiling=ceiling, epoch=epoch)
        if not np.all(np.isfinite(outgas["sigma"])):
            raise ValueError
    except Exception:
        outgas = None
        notes.append("The data cannot constrain the three acceleration terms together.")

    summary = ae.summarise(final, routing)
    faults = [e for e in routing.events if e["tier"] == ae.QUARANTINED]
    escalated = [e for e in routing.events if e["tier"] == ae.ESCALATED]
    res = final.result
    arc = np.stack([res["residual1"], res["residual2"]], axis=1) / ae.ARCSEC
    optical = np.flatnonzero(np.array(obs.kind) != "delay")
    optical = optical[np.array(obs.kind)[optical] != "doppler"]
    pick = optical[:: max(1, len(optical) // 3000)]
    flagged = np.flatnonzero(np.isin(routing.tier.astype(str), [ae.QUARANTINED, ae.ESCALATED]))
    pick = np.unique(np.concatenate([pick, np.intersect1d(flagged, optical)[:1500]]))
    pick = pick[np.argsort(obs.t[pick])]
    points = {"year": np.round(2000 + obs.t[pick] / 365.25, 4).tolist(), "ra": np.round(arc[pick, 0], 3).tolist(),
              "dec": np.round(arc[pick, 1], 3).tolist(), "tier": routing.tier.astype(str)[pick].tolist()}

    findings = []
    if escalated:
        findings.append(f"{len(escalated)} unusual station-night(s) confirmed by another observatory")
    if wobble and wobble["detected"]:
        findings.append(f"a periodic wobble of {wobble['period_d']:.3g} days, {wobble['amplitude_mas']:.0f} mas")
    if outgas and outgas["alert"]:
        findings.append("an acceleration larger than sunlight alone can explain")
    verdict = ("Candidate anomalies: " + "; ".join(findings) + ". These are leads to check, not discoveries."
               if findings else "No physical anomaly found: the observations are consistent with gravity, sunlight "
                                "recoil and ordinary measurement errors.")
    if not summary["converged"] or summary["normalised_rms"] > 1.5:
        verdict = "Inconclusive: the orbit does not fit the data well enough to judge anomalies. " + verdict
    if escalated:
        notes.append("Two observatories agreeing is not proof: a shared star-catalogue or timing error, or chance "
                     "among thousands of station-nights, can produce the same pattern.")
    return {"verdict": verdict, "epoch": epoch, "summary": summary, "quarantined": faults, "escalated": escalated,
            "clock_offsets": sum(1 for e in faults if e["cause"] == "along-track clock offset"),
            "wobble": wobble, "outgassing": outgas, "ceiling": ceiling_info, "points": points, "notes": notes}


def run(kind: str, ident: str, params: dict | None = None) -> dict:
    k, key = bodies.parse(ident)
    if kind == "occultation":
        from . import occult

        return occult.predict(ident, progress=progress, **(params or {}))
    if k != "sb":
        raise RuntimeError("this job is only for asteroids and comets")
    if kind == "anomaly":
        return anomaly_job(key)
    d = smallbody.fetch(key)
    if kind == "check":
        return smallbody.check_propagation(d, bodies.now_tdb(), 10.0, progress)
    if kind == "uncertainty":
        return smallbody.uncertainty(d, 30.0, 1000, progress)
    raise RuntimeError(f"unknown job {kind!r}")


def main() -> None:
    kind, ident, out = sys.argv[1:4]
    params = json.loads(sys.argv[4]) if len(sys.argv) > 4 else None
    warnings.filterwarnings("ignore", message=".*dubious year.*")
    result = run(kind, ident, params)
    tmp = Path(out).with_suffix(".part")
    tmp.write_text(json.dumps(result, default=jsonable).replace("NaN", "null").replace("Infinity", "null"))
    tmp.replace(out)
    progress(1.0, "done")


if __name__ == "__main__":
    main()
