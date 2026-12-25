"""Track, predict and (for stars and exoplanets) anomaly checks."""
from __future__ import annotations

import warnings
from datetime import datetime, timedelta, timezone

import erfa
import numpy as np

from nea_engine import core, engine

from . import bodies, events, exo, jpl, net, smallbody, solar, stars

DEFAULT_SITE = {"lat": 51.4769, "lon": 0.0, "height": 45.0, "name": "Greenwich (default)"}
LIMB = {"planet:10": -0.266, "moon:301": -0.26}       # the upper edge appears first


# ---------------------------------------------------------------------- track
def _iso_horizons(text: str) -> str:
    return datetime.strptime(text.strip(), "%Y-%b-%d %H:%M").strftime("%Y-%m-%dT%H:%MZ")


def _horizon_events(series: list[dict], threshold: float) -> list[dict]:
    out = []
    el = [s["el"] - threshold for s in series]
    stamp = [datetime.fromisoformat(s["utc"].replace("Z", "+00:00")) for s in series]
    for i in range(len(el) - 1):
        if (el[i] < 0) != (el[i + 1] < 0):
            when = stamp[i] + (stamp[i + 1] - stamp[i]) * (el[i] / (el[i] - el[i + 1]))
            out.append({"utc": when.strftime("%Y-%m-%dT%H:%MZ"), "name": "rises" if el[i] < 0 else "sets"})
    for i in range(1, len(el) - 1):
        if el[i] >= el[i - 1] and el[i] > el[i + 1] and el[i] > 0:
            out.append({"utc": series[i]["utc"], "name": f"highest ({series[i]['el']:.1f}°)"})
    return sorted(out, key=lambda e: e["utc"])


def track(ident: str, lat: float | None, lon: float | None, height: float = 0.0,
          unix: float | None = None) -> dict:
    kind, key = bodies.parse(ident)
    if ident == "planet:399":
        raise ValueError("You are standing on Earth: choose another body to track.")
    site = dict(DEFAULT_SITE)
    if lat is not None and lon is not None:
        if not (-90 <= lat <= 90 and -180 <= lon <= 360):
            raise ValueError("latitude or longitude out of range")
        # two decimals (about 1 km) is all the calculation needs
        site = {"lat": round(lat, 2), "lon": round(lon, 2), "height": round(height), "name": "your location"}
    now = datetime.now(timezone.utc) if unix is None else datetime.fromtimestamp(unix, timezone.utc)
    start = now.replace(second=0, microsecond=0, minute=now.minute // 10 * 10)
    stamps = [start + timedelta(minutes=10 * i) for i in range(145)]
    window = [start.strftime("%Y-%m-%d %H:%M"), stamps[-1].strftime("%Y-%m-%d %H:%M"), "10m"]
    # "now" is to the minute: the same ten minutes again in one-minute steps
    minute = now.minute % 10
    close = [window[0], stamps[1].strftime("%Y-%m-%d %H:%M"), "1m"]

    def horizons_series(command):
        rows = jpl.observer(command, site["lon"], site["lat"], site["height"], *window)
        for r in rows:
            r["utc"] = _iso_horizons(r["utc"])
        return rows

    def horizons_now(command):
        rows = jpl.observer(command, site["lon"], site["lat"], site["height"], *close)
        row = rows[min(minute, len(rows) - 1)]
        return row | {"utc": _iso_horizons(row["utc"])}

    note = None
    if kind in ("planet", "moon", "sb", "sc"):
        series = horizons_series(bodies.command_for(ident))
        current = horizons_now(bodies.command_for(ident))
        source = "JPL Horizons, apparent topocentric place with refraction"
    else:
        times = [s.strftime("%Y-%m-%d %H:%M:%S") for s in stamps]
        if kind == "star":
            a = stars.astrometry(stars.record(ident))
            source = f"{a['catalogue']} with proper motion, computed with astropy (refraction included)"
        else:
            p = exo.system(key)[0]
            a = {"ra": p["ra"], "dec": p["dec"], "plx": 1000.0 / p["sy_dist"] if p.get("sy_dist") else 0.01,
                 "pmra": 0.0, "pmdec": 0.0, "rv": 0.0, "epoch": 2015.5, "mag": p.get("sy_vmag")}
            source = "Host star position from the NASA Exoplanet Archive (proper motion not applied)"
            note = "The planets cannot be seen separately; this tracks their star."
        series = stars.observe(a, site["lon"], site["lat"], site["height"], times)
        for row, s in zip(series, stamps):
            row["utc"] = s.strftime("%Y-%m-%dT%H:%MZ")
        exact = start + timedelta(minutes=minute)
        current = stars.observe(a, site["lon"], site["lat"], site["height"], [exact.strftime("%Y-%m-%d %H:%M:%S")])[0]
        current["utc"] = exact.strftime("%Y-%m-%dT%H:%MZ")
    sun = series if ident == "planet:10" else horizons_series("10")
    if not series:
        raise net.UpstreamError("no positions were returned for this time")
    sun_el = [s["el"] for s in sun[:len(series)]]
    sun_now = current if ident == "planet:10" else horizons_now("10")
    return {"site": site, "source": source, "note": note,
            "series": [{"utc": s["utc"], "az": round(s["az"], 3), "el": round(s["el"], 3), "sun_el": round(e, 2)}
                       for s, e in zip(series, sun_el)],
            "now": current | {"sun_el": sun_now["el"]},
            "events": _horizon_events(series, LIMB.get(ident, 0.0))}


# --------------------------------------------------------------- occultations
def occultation_options(o: dict) -> dict:
    """Checked settings for an occultation search. The site stays on this computer."""
    lat, lon = o.get("lat"), o.get("lon")
    if lat is None or lon is None:
        lat, lon, height = DEFAULT_SITE["lat"], DEFAULT_SITE["lon"], DEFAULT_SITE["height"]
    else:
        lat, lon, height = float(lat), float(lon), float(o.get("height") or 0)
    if not (-90 <= lat <= 90 and -180 <= lon <= 360 and -500 <= height <= 9000):
        raise ValueError("latitude, longitude or height out of range")
    months, gmax = int(o.get("months", 3)), int(o.get("gmax", 12))
    near_km = float(o.get("near_km", 500))
    if months not in (1, 3, 6, 12) or gmax not in (10, 11, 12, 13, 14, 15) or not 0 <= near_km <= 5000:
        raise ValueError("choose 1, 3, 6 or 12 months, a star limit of 10 to 15 and a distance up to 5,000 km")
    midnight = float(np.floor(bodies.now_tdb() + 0.5) - 0.5)        # a day's searches share their downloads
    return {"start": midnight, "months": months, "gmax": gmax, "lat": round(lat, 4), "lon": round(lon, 4),
            "height": round(height), "near_km": near_km}


# -------------------------------------------------------------------- predict
def _section(title: str, columns: list[str], rows: list[list], note: str | None = None) -> dict:
    return {"title": title, "columns": columns, "rows": rows, "note": note}


def _event_rows(found: list[dict]) -> list[list]:
    return [[bodies.iso(e["t"])[:16].replace("T", " "), e["name"], {"t": e["t"]}] for e in found]


def earth_events(t0: float, years: float = 3.0) -> list[dict]:
    """Equinoxes, solstices, perihelion and aphelion."""
    eph = engine.ephemeris()

    def sun_longitude(t):
        """Apparent ecliptic longitude of date."""
        r_e, v_e, _ = eph.state(399, t)
        d = np.subtract(eph.state(10, t)[0], r_e)
        d = np.subtract(eph.state(10, t - np.linalg.norm(d) / 173.1446327)[0], r_e)
        u = d / np.linalg.norm(d) + np.asarray(v_e) / 173.1446327          # stellar aberration
        jd = 2451545.0
        true = erfa.pnm06a(jd, t) @ u
        _, deps = erfa.nut06a(jd, t)
        eps = erfa.obl06(jd, t) + deps
        return np.arctan2(true[1] * np.cos(eps) + true[2] * np.sin(eps), true[0])

    out = []
    for target, name in ((0.0, "March equinox"), (np.pi / 2, "June solstice"), (np.pi, "September equinox"),
                         (-np.pi / 2, "December solstice")):
        for t in events._crossings(lambda x: events._wrap(sun_longitude(x) - target), t0, t0 + years * 365.25, 5.0):
            out.append({"t": t, "name": name})

    def distance(t):
        return float(np.linalg.norm(np.subtract(eph.state(399, t)[0], eph.state(10, t)[0])))

    for maximum, name in ((False, "Perihelion"), (True, "Aphelion")):
        for t, value in events._extrema(distance, t0, t0 + years * 365.25, 5.0, maximum=maximum):
            out.append({"t": t, "name": f"{name}: {value:.6f} au from the Sun"})
    return sorted(out, key=lambda e: e["t"])


def _predict_major(naif: int, t: float) -> list[dict]:
    if naif == 301:
        found = events.moon_events(t)
        eclipses = [e for e in found if "eclipse" in e["name"]]
        other = [e for e in found if "eclipse" not in e["name"] and e["t"] < t + 100]
        return [_section("Eclipses, next three years", ["UTC", "Eclipse", ""], _event_rows(eclipses),
                         "Computed from DE441 with a spherical Earth. Times are of greatest eclipse; where an "
                         "eclipse is visible from depends on your location."),
                _section("Phases, perigee and apogee, next 100 days", ["UTC", "Event", ""], _event_rows(other))]
    if naif == 10:
        return [_section("The Sun", ["Note"], [["Solar activity cannot be predicted from orbital data."]])]
    if naif == 399:
        return [_section("Seasons and apsides, next three years", ["UTC", "Event", ""], _event_rows(earth_events(t)),
                         "Apparent solar longitude (IAU 2006/2000A precession and nutation).")]
    return [_section("Sky events, next three years", ["UTC", "Event", ""], _event_rows(events.planet_events(naif, t)),
                     "Computed from DE441 with light-time correction; good to better than an hour.")]


def _km(x: float) -> str:
    return f"{x:,.0f} km" if x < 7.5e6 else f"{x / jpl.AU_KM:.4f} au"


# JPL's close-approach service abbreviates body names
CAD_BODIES = {"Merc": "planet:199", "Venus": "planet:299", "Earth": "planet:399", "Moon": "moon:301",
              "Mars": "planet:499", "Juptr": "planet:599", "Satrn": "planet:699", "Urnus": "planet:799",
              "Neptn": "planet:899", "Pluto": "planet:999"}


def _approach_cell(a: dict) -> dict:
    """Lets the viewer jump to the moment and frame the two bodies."""
    return {"t": float(a["jd"]) - jpl.JD_J2000, "near": CAD_BODIES.get(a.get("body", "Earth")),
            "km": float(a["dist"]) * jpl.AU_KM}


def _predict_small(des: str, t: float) -> list[dict]:
    d = smallbody.fetch(des)
    out = []
    spk = d["object"]["spkid"]
    approaches = jpl.close_approaches(spk=spk, **{"date-min": "1900-01-01", "date-max": "2200-01-01",
                                                  "dist-max": "0.2", "body": "ALL"})
    now_jd = t + jpl.JD_J2000

    def row(a):
        return [a["cd"], a.get("body", "Earth"), _km(float(a["dist"]) * jpl.AU_KM),
                f"{_km(float(a['dist_min']) * jpl.AU_KM)} – {_km(float(a['dist_max']) * jpl.AU_KM)}",
                f"{float(a['v_rel']):.2f} km/s", _approach_cell(a)]

    columns = ["Date (TDB)", "Body", "Nominal distance", "3σ range", "Relative speed", ""]
    future = [a for a in approaches if float(a["jd"]) >= now_jd]
    past = [a for a in approaches if float(a["jd"]) < now_jd]
    out.append(_section("Coming close approaches within 0.2 au (JPL)", columns, [row(a) for a in future[:40]],
                        f"{len(future)} found before 2200." if future else "None found before 2200."))
    if past:
        closest = sorted(past, key=lambda a: float(a["dist"]))[:8]
        out.append(_section("Closest past approaches since 1900", columns, [row(a) for a in closest]))
    s = jpl.sentry(spk)
    if "summary" in s:
        m = s["summary"]
        out.append(_section("Impact monitoring (JPL Sentry)", ["Quantity", "Value"], [
            ["Possible impacts listed", m.get("n_imp")], ["Cumulative impact probability", m.get("ip")],
            ["Palermo scale (cumulative)", m.get("ps_cum")], ["Torino scale (maximum)", m.get("ts_max")],
            ["Date range", m.get("v_imp") and f"{s['data'][0]['date'][:10]} to {s['data'][-1]['date'][:10]}"]],
            "A probability is not a forecast of an impact; it usually falls to zero with more observations."))
    else:
        state = s.get("error", "not listed")
        out.append(_section("Impact monitoring (JPL Sentry)", ["Status"], [
            [f"Removed from the risk list on {s['removed'][:10]}" if "removed" in state else
             "Not on the risk list: JPL finds no possible Earth impact in the period it monitors."]]))
    el = {e["name"]: e for e in d["orbit"]["elements"]}
    if "tp" in el:
        tp, per = float(el["tp"]["value"]), float(el["per"]["value"]) if el.get("per", {}).get("value") else None
        if per:
            n = np.ceil((now_jd - tp) / per)
            upcoming = tp + n * per
            out.append(_section("Next perihelion", ["Date (TDB)", "Note", ""], [[
                bodies.iso(upcoming - jpl.JD_J2000)[:10], "from the current two-body orbit; planets shift it",
                {"t": upcoming - jpl.JD_J2000}]]))
    return out


def _predict_spacecraft(key: str, t: float) -> list[dict]:
    lo, hi = bodies.coverage(key)
    start = max(lo + 1, min(t, hi - 1))
    end = min(hi, start + 12 * 365.25)
    out, rows = [], []
    if end - start > 1:
        times, s = jpl.vectors(key, "500@10", start, end, min(4000, int(end - start) * 4 + 2))
        sun_au = np.linalg.norm(s[:, :3], axis=1) / jpl.AU_KM
        for name, naif, eph_id, *_ in solar.PLANETS:
            if naif == 10:
                continue
            p, _ = solar.heliocentric(eph_id, times)
            d = np.linalg.norm(s[:, :3] - p, axis=1)
            i = int(np.argmin(d))
            limit = 0.1 * jpl.AU_KM if naif < 500 else 0.5 * jpl.AU_KM
            if 0 < i < len(d) - 1 and d[i] < limit:
                # refine between the neighbouring samples
                tt, ss = jpl.vectors(key, "500@10", times[i - 1], times[i + 1], 200)
                pp, _ = solar.heliocentric(eph_id, tt)
                dd = np.linalg.norm(ss[:, :3] - pp, axis=1)
                j = int(np.argmin(dd))
                rows.append([bodies.iso(tt[j])[:16].replace("T", " "), f"Closest to {name}", _km(float(dd[j])),
                             {"t": float(tt[j])}])
        step = 10.0 if sun_au.max() > 30 else 1.0
        for mark in np.arange(np.ceil(sun_au[0] / step) * step, sun_au.max(), step)[:6]:
            above = np.flatnonzero(sun_au >= mark)
            if len(above) and above[0] > 0:
                i = above[0]
                x = float(np.interp(mark, sun_au[i - 1:i + 1], times[i - 1:i + 1]))
                rows.append([bodies.iso(x)[:10], f"Reaches {mark:.0f} au from the Sun", "", {"t": x}])
        earth, _ = solar.heliocentric(399, times)
        light = np.linalg.norm(s[:, :3] - earth, axis=1) / 299792.458 / 86400.0
        if light[0] < 1.0 and light.max() >= 1.0:
            i = int(np.argmax(light >= 1.0))
            x = float(np.interp(1.0, light[i - 1:i + 1], times[i - 1:i + 1]))
            rows.append([bodies.iso(x)[:10], "First passes one light-day from Earth", "", {"t": x}])
    out.append(_section("Milestones on JPL's planned or predicted trajectory", ["UTC", "Event", "Distance", ""],
                        sorted(rows, key=lambda r: r[3]["t"]),
                        f"JPL's trajectory runs from {bodies.iso(lo)[:10]} to {bodies.iso(hi)[:10]}; future manoeuvres "
                        "can change it. Flybys are flagged within 0.1 au (inner planets) or 0.5 au (outer)."))
    return out


def _predict_star(ident: str) -> list[dict]:
    a = stars.astrometry(stars.record(ident))
    rows = []
    for years in (100, 1000, 10000):
        dec = a["dec"] + a["pmdec"] * years / 3.6e6
        ra = a["ra"] + a["pmra"] * years / 3.6e6 / np.cos(np.radians(a["dec"]))
        moved = np.hypot(a["pmra"], a["pmdec"]) * years / 1000.0
        rows.append([f"+{years:,} years", f"{ra % 360:.3f}°, {dec:+.3f}°",
                     f"{moved / 60:.1f}′" if moved < 3600 else f"{moved / 3600:.2f}°"])
    out = [_section("Drift across the sky (straight-line estimate)", ["When", "RA, Dec", "Moved by"], rows)]
    c = stars.closest_approach(a)
    if c:
        t = [a["epoch"] + y for y in c["years_from_catalogue_epoch"]]
        d = [x * stars.LY_PER_PC for x in c["distance_pc"]]
        out.append(_section("Closest approach to the Sun", ["Quantity", "Median", "90% range"], [
            ["Year", f"{t[1]:,.0f}", f"{t[0]:,.0f} to {t[2]:,.0f}"],
            ["Distance", f"{d[1]:.3f} light years", f"{d[0]:.3f} to {d[2]:.3f}"],
            ["Distance today", f"{c['distance_now_pc'] * stars.LY_PER_PC:.3f} light years", ""]],
            "Straight-line motion from the measured errors; the Galaxy's gravity is ignored, so it is only "
            "reliable within a few million years."))
    else:
        out.append(_section("Closest approach to the Sun", ["Status"],
                            [["Unknown: no radial velocity for this star in Gaia DR3."]]))
    return out


def _predict_system(host: str, t: float) -> list[dict]:
    jd = t + jpl.JD_J2000
    rows = []
    for p in exo.system(host):
        found = exo.next_transits(p, jd, 3)
        for x in found or []:
            sigma = "not given" if x["sigma_d"] is None else f"± {x['sigma_d'] * 24 * 60:.0f} min"
            tt = x["bjd"] - jpl.JD_J2000
            rows.append([bodies.iso(tt)[:16].replace("T", " "), p["pl_name"], sigma, {"t": tt}])
    note = ("Times from the measured epoch and period (BJD, within 8 minutes of UTC as seen from Earth); "
            "transit-timing variations are not modelled." if rows else
            "No planet in this system has a measured transit epoch.")
    return [_section("Next transits", ["UTC (approx.)", "Planet", "Uncertainty", ""],
                     sorted(rows, key=lambda r: r[3]["t"]), note)]


def predict(ident: str, t: float | None = None) -> dict:
    kind, key = bodies.parse(ident)
    t = bodies.now_tdb() if t is None else float(t)
    jobs = []
    if kind == "planet":
        sections = _predict_major(int(key), t)
    elif kind == "moon" and key == "301":
        sections = _predict_major(301, t)
    elif kind == "moon":
        sections = [_section("Moon", ["Note"], [["Positions come from JPL's satellite ephemeris. Events for this "
                                                 "moon are not computed."]])]
    elif kind == "sb":
        sections = _predict_small(key, t)
        jobs = [{"kind": "check", "label": "Re-integrate the orbit with this engine (10 years)"},
                {"kind": "uncertainty", "label": "Monte Carlo: 1,000 orbits from JPL's covariance (30 years)"}]
    elif kind == "sc":
        sections = _predict_spacecraft(key, t)
    elif kind == "star":
        sections = _predict_star(ident)
    else:
        sections = _predict_system(key, t)
    return {"sections": sections, "jobs": jobs}


# -------------------------------------------------------------------- anomaly
def _star_anomaly(ident: str) -> dict:
    """Signs of an unseen companion: poor single-star fit, or a change of
    proper motion between Hipparcos (1991) and Gaia (2016)."""
    import astropy.units as u
    from astropy.coordinates import Distance, SkyCoord
    from astropy.time import Time

    rec = stars.record(ident)
    g, h = rec["gaia"], rec["hip"]
    findings, rows = [], []
    if not g:
        return {"sections": [_section("Companion tests", ["Status"],
                                      [["Gaia DR3 has no usable entry for this star, so no test is possible."]])],
                "flags": [], "jobs": []}
    bright = float(g["phot_g_mean_mag"] or 99) < 4.0
    if g.get("ruwe"):
        ruwe = float(g["ruwe"])
        bad = ruwe > 1.4
        rows.append(["Gaia RUWE (1.0 = fits a single star)", f"{ruwe:.2f}", "above 1.4: poor fit" if bad else "normal"])
        if bad:
            findings.append("Gaia's single-star fit is poor (RUWE above 1.4)"
                            + (", though very bright stars can also cause this" if bright else ""))
    if g.get("non_single_star"):
        nss = int(g["non_single_star"])
        rows.append(["Gaia non-single-star solution", "yes" if nss else "no", "listed as a binary" if nss else "none"])
        if nss:
            findings.append("Gaia DR3 lists it as a non-single star")
    if g.get("astrometric_excess_noise_sig"):
        rows.append(["Excess noise significance", f"{float(g['astrometric_excess_noise_sig']):.1f}",
                     "expected to be large for bright stars" if bright else
                     "significant" if float(g["astrometric_excess_noise_sig"]) > 2 else "not significant"])
    sections = [_section("Gaia DR3 quality indicators", ["Indicator", "Value", "Reading"], rows)]

    if h and g.get("parallax") and g.get("pmra"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            now = SkyCoord(ra=float(g["ra"]) * u.deg, dec=float(g["dec"]) * u.deg,
                           distance=Distance(parallax=float(g["parallax"]) * u.mas),
                           pm_ra_cosdec=float(g["pmra"]) * u.mas / u.yr, pm_dec=float(g["pmdec"]) * u.mas / u.yr,
                           radial_velocity=float(g["radial_velocity"] or 0) * u.km / u.s,
                           obstime=Time(2016.0, format="jyear"))
            then = now.apply_space_motion(new_obstime=Time(1991.25, format="jyear"))
        span = 2016.0 - 1991.25
        cos_dec = np.cos(np.radians(float(h["dec"])))
        offset = np.array([(then.ra.deg - float(h["ra"])) * cos_dec, then.dec.deg - float(h["dec"])]) * 3.6e6
        # position errors: Hipparcos; Gaia's proper-motion error carried back; 0.15 mas/yr for frame alignment
        err = np.array([np.hypot(float(h["e_ra_rad"]) / span, float(g["pmra_error"])),
                        np.hypot(float(h["e_de_rad"]) / span, float(g["pmdec_error"]))])
        err = np.hypot(err, 0.15)
        delta = -offset / span                    # long-baseline motion minus Gaia's motion
        significance = float(np.linalg.norm(delta / err))
        speed = 4.740470463 * np.linalg.norm(delta) / float(g["parallax"])
        sections.append(_section("Proper-motion change, Hipparcos 1991 to Gaia 2016", ["Quantity", "Value"], [
            ["Difference (RA·cos Dec, Dec)", f"{delta[0]:+.2f}, {delta[1]:+.2f} mas/yr"],
            ["Equivalent speed", f"{speed * 1000:.0f} m/s"], ["Significance", f"{significance:.1f} σ"]],
            "A star pulled by an unseen companion changes its motion. This is a simplified version of the "
            "Hipparcos–Gaia method (Brandt 2021) without its catalogue cross-calibration, so only large "
            "values mean something." + (" Perspective effects are uncorrected: no radial velocity."
                                         if not g.get("radial_velocity") else "")))
        if significance > 5 and not bright:
            findings.append(f"its motion changed by {significance:.0f} σ since Hipparcos: a companion is likely")
        elif significance > 5:
            findings.append(f"its motion changed by {significance:.0f} σ since Hipparcos; for a star this bright "
                            "Gaia's systematic errors may be responsible")
    verdict = ("Flagged: " + "; ".join(findings) + ".") if findings else \
        "No sign of an unseen companion in these catalogue indicators."
    return {"sections": sections, "flags": findings, "verdict": verdict, "jobs": []}


def _system_anomaly(host: str) -> dict:
    rows, findings = [], []
    for p in exo.system(host):
        notes = []
        if p.get("ttv_flag"):
            notes.append("transit timing varies (other bodies tugging)")
        if p.get("pl_controv_flag"):
            notes.append("existence disputed in the literature")
        if p.get("pl_bmassprov") == "M-R relationship":
            notes.append("mass never measured")
        rows.append([p["pl_name"], "; ".join(notes) or "nothing flagged"])
        findings += [f"{p['pl_name']}: {n}" for n in notes if "mass" not in n]
    return {"sections": [_section("Archive flags", ["Planet", "Flags"], rows)], "flags": findings, "jobs": [],
            "verdict": f"{len(findings)} flag(s) in the NASA Exoplanet Archive." if findings else
            "Nothing anomalous is flagged for this system."}


def anomaly(ident: str) -> dict:
    kind, key = bodies.parse(ident)
    if kind == "star":
        return _star_anomaly(ident)
    if kind == "exo":
        return _system_anomaly(key)
    if kind != "sb":
        return {"sections": [], "flags": [], "jobs": [],
                "verdict": "No anomaly test for this kind of body: its ephemeris is fitted to spacecraft ranging and "
                           "other data this app does not hold, so there is nothing independent to test it against."}
    d = smallbody.fetch(key)
    params = d["orbit"].get("model_pars", [])
    sections = []
    if params:
        sections.append(_section("Accelerations JPL already needs beyond gravity", ["Parameter", "Value", "σ"], [
            [p.get("title") or p["name"],
             f"{float(p['value']):.6g} {(p.get('units') or '').replace('au/d^2', 'au/day²')}".strip(),
             f"{float(p['sigma']):.2g}" if p.get("sigma") else "fixed"]
            for p in params], "Outgassing or sunlight recoil (Yarkovsky) that the orbit fit requires."))
    if smallbody.is_comet(d):
        return {"sections": sections, "flags": [], "jobs": [],
                "verdict": "Comets outgas, so the asteroid pipeline does not apply. The terms above are the "
                           "measured departure from pure gravity."}
    return {"sections": sections, "flags": [], "verdict": None,
            "jobs": [{"kind": "anomaly", "label": "Run the 4-stage anomaly pipeline on the telescope observations"}]}


# ------------------------------------------------------------------- upcoming
def upcoming() -> dict:
    out = []
    try:
        rows = jpl.close_approaches(**{"date-min": "now", "date-max": "+60", "dist-max": "0.02", "fullname": "true"})
        out.append(_section("Asteroids passing within 0.02 au, next 60 days",
                            ["Date (TDB)", "Object", "Distance", "Size from H", ""],
                            [[a["cd"], {"id": f"sb:{a['des']}", "text": a["fullname"].strip()},
                              f"{float(a['dist']) * jpl.AU_KM / 384400:.1f} lunar", _size(a.get("h")),
                              _approach_cell(a) | {"id": f"sb:{a['des']}"}] for a in rows[:30]],
                            "1 lunar distance = 384,400 km."))
    except net.UpstreamError:
        pass
    try:
        rows = sorted(jpl.sentry(**{"ps-min": "-4"}).get("data", []), key=lambda r: -float(r["ps_cum"]))
        out.append(_section("Highest-rated entries on JPL's impact risk list",
                            ["Object", "Years", "Probability", "Palermo", "Torino"],
                            [[{"id": f"sb:{r['des']}", "text": r["fullname"].strip()}, r["range"],
                              f"{float(r['ip']):.1e}", r["ps_cum"], r["ts_max"] or "0"] for r in rows[:12]],
                            "A Palermo value below 0 means less risk than the everyday background."))
    except net.UpstreamError:
        pass
    try:
        out.append(_section("Recent bright fireballs (US government sensors)", ["UTC", "Impact energy", "Location"],
                            [[f["date"], f"{float(f['impact-e']):g} kt",
                              f"{f['lat']}°{f['lat-dir']}, {f['lon']}°{f['lon-dir']}"] for f in jpl.fireballs(12)]))
    except net.UpstreamError:
        pass
    return {"sections": out}


def _size(h) -> str:
    """Diameter range for albedo 0.25 (small) to 0.05 (large)."""
    if h in (None, ""):
        return "unknown"
    lo, hi = (1329.0 / np.sqrt(p) * 10 ** (-float(h) / 5) * 1000 for p in (0.25, 0.05))
    return f"{lo:.0f}–{hi:.0f} m"
