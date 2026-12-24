"""One interface over every kind of body: search, describe and place in 3-D.

Identifiers: planet:499, moon:501, sb:99942, sc:-31, star:hip32349,
exo:TRAPPIST-1. Values that no catalogue holds are reported as unknown."""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from nea_engine import core, engine

from . import exo, jpl, net, smallbody, solar, stars

G = 6.67430e-11                      # CODATA 2018
ID_PATTERNS = {"planet": r"(10|199|299|399|499|599|699|799|899|999)", "moon": r"[1-9]\d{2}",
               "sb": r"[A-Za-z0-9 /\-.]{1,40}", "sc": r"-\d{1,9}", "star": r"(hip\d{1,6}|gaia\d{10,20})",
               "exo": r"[A-Za-z0-9 .+\-_']{1,40}"}


def parse(ident: str) -> tuple[str, str]:
    kind, _, key = ident.partition(":")
    if kind not in ID_PATTERNS or not re.fullmatch(ID_PATTERNS[kind], key):
        raise KeyError(f"unknown body identifier {ident!r}")
    return kind, key


def now_tdb(unix: float | None = None) -> float:
    jd = (time.time() if unix is None else unix) / 86400.0 + 2440587.5
    return float(core.utc_to_tdb(jd))


def iso(t: float, digits: int = 0) -> str:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # leap seconds beyond the next few years are unknown
        return engine.utc_iso(float(t), digits)


# --------------------------------------------------------------------- search
def _search_fixed(q: str) -> list[dict]:
    out = []
    for name, naif, *_ in solar.PLANETS:
        if name.lower().startswith(q):
            out.append({"id": solar.body_id(naif), "name": name,
                        "kind": "star" if naif == 10 else "moon" if naif == 301 else "planet"})
    for naif, name, parent, _ in solar.moon_list():
        if name.lower().startswith(q):
            out.append({"id": f"moon:{naif}", "name": name, "kind": "moon"})
    return out


def _search_small(q: str) -> list[dict]:
    # JPL matches names in any case but designations ("2024 YR4", "C/1995 O1") only in capitals
    first = q.upper() if any(c.isdigit() for c in q) else q
    for term in (first, first + "*"):
        d = jpl.sbdb(term)
        if "object" in d:
            obj = d["object"]
            kind = "comet" if obj.get("kind", "").startswith("c") else "asteroid"
            if obj["des"] == "134340":
                return []
            return [{"id": f"sb:{obj['des']}", "name": obj["fullname"].strip(), "kind": kind}]
        if d.get("list"):
            return [{"id": f"sb:{x['pdes']}", "name": x["name"].strip(),
                     "kind": "comet" if "/" in x["name"] else "asteroid"} for x in d["list"][:8]]
    return []


def _search_spacecraft(q: str) -> list[dict]:
    return [{"id": f"sc:{r['spkid']}", "name": r["name"], "kind": "spacecraft"}
            for r in jpl.lookup(q, "sct") if str(r.get("spkid", "")).startswith("-")][:6]


def _search_satellite(q: str) -> list[dict]:
    known = {naif for naif, *_ in solar.moon_list()} | {301}
    return [{"id": f"moon:{r['spkid']}", "name": r["name"], "kind": "moon"}
            for r in jpl.lookup(q, "sat")
            if re.fullmatch(r"[1-9]\d{2}", str(r.get("spkid", ""))) and int(r["spkid"]) % 100 != 99
            and int(r["spkid"]) not in known][:4]


def search(text: str) -> dict:
    q = re.sub(r"[^\w\s./\-+']", "", text).strip().lower()[:40]
    if not q:
        return {"results": [], "unavailable": []}
    jobs = {"planets and moons": _search_fixed}
    if len(q) >= 2:
        jobs |= {"star names": stars.search}
    if len(q) >= 3 or q.isdigit():
        jobs |= {"asteroids and comets (JPL)": _search_small}
    if len(q) >= 3:
        jobs |= {"spacecraft (JPL)": _search_spacecraft, "other moons (JPL)": _search_satellite,
                 "exoplanet systems (NASA)": exo.search}
    results, unavailable = [], []
    pool = ThreadPoolExecutor(len(jobs))
    futures = {name: pool.submit(f, q) for name, f in jobs.items()}
    deadline = time.time() + 25
    for name, future in futures.items():
        try:
            results += future.result(timeout=max(0.1, deadline - time.time()))
        except Exception:                                # one service down must not hide the others
            unavailable.append(name)
    pool.shutdown(wait=False, cancel_futures=True)
    seen, unique = set(), []
    for r in results:
        if r["id"] not in seen:
            seen.add(r["id"])
            unique.append(r)
    return {"results": unique[:20], "unavailable": unavailable}


# ----------------------------------------------------------------- describing
def num(x, unit: str = "", digits: int = 6, sigma=None) -> str:
    if x is None:
        return "not measured"
    x = float(x)
    if x != 0 and (abs(x) >= 1e10 or abs(x) < 1e-4):
        text = f"{x:.{max(digits - 1, 2)}e}"
    else:
        text = f"{x:,.{digits}g}" if abs(x) < 10 ** digits else f"{x:,.0f}"
    if sigma not in (None, ""):
        text += f" ± {float(sigma):.2g}"
    return f"{text} {unit}".strip()


def group(title: str, rows: list, note: str | None = None) -> dict:
    out = {"title": title, "rows": [list(r) for r in rows if r]}
    if note:
        out["note"] = note
    return out


def data_sheet(command: str) -> str:
    """JPL's own description of a major body or spacecraft."""
    q = {"format": "text", "COMMAND": f"'{command}'", "OBJ_DATA": "YES", "MAKE_EPHEM": "NO"}
    text = net.fetch(jpl.HORIZONS, q, max_age_h=24 * 30, suffix="txt").decode()
    return "\n".join(line.rstrip() for line in text.splitlines()
                     if not line.startswith(("API ", "*******"))).strip()


def sheet_gm(sheet: str) -> float | None:
    m = re.search(r"\bGM[ ,]*\(?\s*km\^3\s*(?:/\s*s\^2|s\^-2)\s*\)?\s*=\s*([0-9]+\.?[0-9]*)", sheet)
    return float(m[1]) if m else None


def _now_rows(helio_km: np.ndarray, vel_km_s: np.ndarray, t: float) -> list:
    earth = solar.heliocentric(399, np.array([t]))[0][0]
    from_earth = float(np.linalg.norm(helio_km - earth))
    return [("Distance from the Sun", num(np.linalg.norm(helio_km) / jpl.AU_KM, "au", 7)),
            ("Distance from Earth", f"{from_earth:,.0f} km" if from_earth < 3e6 else
             f"{num(from_earth / jpl.AU_KM, 'au', 7)}  ({num(from_earth, 'km', 9)})"),
            ("One-way light time", _duration(from_earth / 299792.458)),
            ("Speed relative to the Sun", num(np.linalg.norm(vel_km_s), "km/s", 5))]


def _duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    if seconds < 120:
        return f"{seconds:.1f} s"
    if seconds < 7200:
        return f"{seconds / 60:.2f} min"
    return f"{seconds / 3600:.3f} h"


def _elements_group(el: dict, about: str, km: bool) -> dict:
    a = el["semi_major_axis_km"]
    size = num(a, "km", 8) if km else num(a / jpl.AU_KM, "au", 8)
    peri = num(el["periapsis_km"], "km", 8) if km else num(el["periapsis_km"] / jpl.AU_KM, "au", 8)
    period = el["period_s"] / 86400.0
    return group(f"Orbit about {about} (osculating, J2000 ecliptic)", [
        ("Semi-major axis", size), ("Eccentricity", num(el["eccentricity"], "", 6)),
        ("Inclination", num(el["inclination_deg"], "°", 6)), ("Periapsis distance", peri),
        ("Longitude of ascending node", num(el["node_deg"], "°", 6)),
        ("Argument of periapsis", num(el["arg_periapsis_deg"], "°", 6)),
        ("Period", num(period, "days", 7) if period < 1000 else num(period / 365.25, "years", 6))],
        "Osculating elements describe the orbit at this instant; other bodies slowly change them.")


def moon_parent(naif: int) -> int:
    return naif // 100 * 100 + 99


def _major(naif: int, t: float, name: str | None) -> dict:
    is_moon = naif % 100 != 99 and naif != 10
    sheet = data_sheet(str(naif))
    if not name:
        m = re.search(r"Revised:.*?\s{2,}([A-Za-z][\w\- ]*?)\s*(?:/|\s{2,})", sheet)
        name = m[1].strip() if m else f"Body {naif}"
    radii = solar.radii(naif)
    gm = sheet_gm(sheet)
    out = {"name": name, "kind": "moon" if is_moon else "star" if naif == 10 else "planet", "sheet": sheet,
           "groups": [], "notes": []}
    size = []
    if radii:
        size += [("Equatorial radius", num(radii[0], "km", 7)), ("Polar radius", num(radii[2], "km", 7))]
    if gm:
        size += [("GM (gravitational parameter)", num(gm, "km³/s²", 9)), ("Mass", num(gm * 1e9 / G, "kg", 5))]
    if gm and radii:
        volume = 4.0 / 3.0 * np.pi * radii[0] * radii[1] * radii[2] * 1e9
        size += [("Mean density", num(gm * 1e9 / G / volume, "kg/m³", 4)),
                 ("Surface gravity (equator, without rotation)", num(gm / radii[0] ** 2 * 1000, "m/s²", 4)),
                 ("Escape velocity", num(np.sqrt(2 * gm / radii[0]), "km/s", 4))]
    out["groups"].append(group("Size and mass", size))
    spin = solar.orientation(naif)
    if spin:
        rate = spin["pm"][1]
        period = 360.0 / abs(rate)
        out["groups"].append(group("Rotation (IAU model)", [
            ("Sidereal rotation period", num(period * 24, "h", 7) if period < 3 else num(period, "days", 7)),
            ("Direction", "retrograde about the IAU north pole" if rate < 0 else "prograde"),
            ("North pole (J2000 RA, Dec)", "{:.2f}°, {:.2f}°".format(*solar.pole(naif, t)))]))
    if naif != 10:
        parent = moon_parent(naif) if is_moon else 10
        about = next((p[0] for p in solar.PLANETS if p[1] == parent), "its planet")
        el = jpl.elements(str(naif), f"500@{parent}", t)
        out["groups"].append(_elements_group(el, "the Sun" if parent == 10 else about, km=is_moon))
    eph = {p[1]: p[2] for p in solar.PLANETS}
    if naif in eph and naif not in (10, 399):
        p, v = solar.heliocentric(eph[naif], np.array([t]))
        out["groups"].append(group("Right now", _now_rows(p[0], v[0], t)))
    out["render"] = {"radius_km": radii[0] if radii else None}
    if naif != 10 and not next((p[4] for p in solar.PLANETS if p[1] == naif), None):
        out["notes"].append("No surface map is included for this body: it is drawn as a plain globe of its "
                            "typical colour, with its true size, shading and rotation axis.")
    return out


SBDB_UNITS = {"au": "au", "deg": "°", "d": "days", "deg/d": "°/day", "TDB": "JD (TDB)", None: ""}


def _small(des: str, t: float) -> dict:
    d = smallbody.fetch(des)
    obj, orbit = d["object"], d["orbit"]
    comet = smallbody.is_comet(d)
    elements = [(e.get("title", e["name"]).split(";")[0].capitalize(),
                 (f"{float(e['value']):.9g}" + (f" ± {float(e['sigma']):.2g}" if e.get("sigma") else "")
                  + f" {SBDB_UNITS.get(e.get('units'), e.get('units') or '')}").strip())
                for e in orbit.get("elements", []) if e.get("value") not in (None, "")]
    phys = []
    for p in d.get("phys_par", []):
        unit = p.get("units") or ""
        value = str(p.get("value"))
        if p.get("sigma"):
            value += f" ± {p['sigma']}"
        phys.append((p.get("title") or p["name"], f"{value} {unit}".strip()))
    quality = [("Condition code (0 best, 9 worst)", orbit.get("condition_code")),
               ("Observations used", orbit.get("n_obs_used")), ("Radar delays / Dopplers used",
               f"{orbit.get('n_del_obs_used') or 0} / {orbit.get('n_dop_obs_used') or 0}"),
               ("First observation", orbit.get("first_obs")), ("Last observation", orbit.get("last_obs")),
               ("Data arc", f"{orbit['data_arc']} days" if orbit.get("data_arc") else None),
               ("Normalised RMS", orbit.get("rms")), ("Solution date", orbit.get("soln_date")),
               ("Ephemeris and perturbers", f"{orbit.get('pe_used')}, {orbit.get('sb_used')}")]
    moid = orbit.get("moid")
    hazard = [("Orbit class", (obj.get("orbit_class") or {}).get("name")),
              ("Near-Earth object", "yes" if obj.get("neo") else "no"),
              ("Potentially hazardous (PHA)", None if obj.get("pha") is None else "yes" if obj["pha"] else "no"),
              ("Minimum orbit intersection with Earth", f"{moid} au" if moid else None)]
    out = {"name": obj["fullname"].strip(), "kind": "comet" if comet else "asteroid", "notes": [], "groups": [
        group(f"Orbit (JPL solution {orbit.get('orbit_id')}, epoch JD {orbit.get('epoch')})", elements),
        group("Classification and hazard", [r for r in hazard if r[1] is not None]),
        group("Physical properties (measured values only)", phys or [("Size, shape, mass", "not measured")]),
        group("How well the orbit is known", [r for r in quality if r[1] is not None])]}
    params = {p["name"]: p for p in orbit.get("model_pars", [])}
    if params:
        out["groups"].append(group("Non-gravitational forces in JPL's model", [
            (p.get("title") or p["name"], f"{p['value']}" + (f" ± {p['sigma']}" if p.get("sigma") else "")
             + f" {p.get('units') or ''}") for p in params.values()]))
    found = d.get("discovery") or {}
    if found:
        out["groups"].append(group("Discovery", [(k, found[f]) for k, f in
                                                 (("Date", "date"), ("By", "who"), ("Site", "location"))
                                                 if found.get(f)]))
    tt, s = jpl.vectors_at(smallbody.command(d), "500@10", np.array([t]))
    out["groups"].insert(0, group("Right now", _now_rows(s[0, :3], s[0, 3:], t)))
    phys_by_name = {p["name"]: p for p in d.get("phys_par", [])}
    radius = float(phys_by_name["diameter"]["value"]) / 2 if "diameter" in phys_by_name else None
    shape = {"99942": "apophis", "101955": "bennu"}.get(obj["des"])
    out["render"] = {"radius_km": radius, "shape": shape}
    if radius is None:
        out["notes"].append("No measured size: the 3-D marker does not show this object's true size.")
    if not shape:
        out["notes"].append("Shape not measured (or no model bundled): drawn as a plain sphere.")
    return out


def _spacecraft(key: str, t: float) -> dict:
    sheet = data_sheet(key)
    m = re.search(r"Target body name: (.*?)\s*\{", jpl.horizons({"COMMAND": f"'{key}'", "EPHEM_TYPE": "VECTORS",
                  "CENTER": "'500@10'", "TLIST": f"'{_covered(key, t) + jpl.JD_J2000:.6f}'"}, max_age_h=24))
    name = re.sub(r"\s*\((?:spacecraft|-?\d+)\)", "", m[1]).strip() if m else f"Spacecraft {key}"
    used = _covered(key, t)
    _, s = jpl.vectors_at(key, "500@10", np.array([used]))
    notes = []
    if abs(used - t) > 0.5:
        notes.append(f"JPL's trajectory does not cover the chosen time; values are for {iso(used)}.")
    return {"name": name, "kind": "spacecraft", "sheet": sheet, "notes": notes,
            "groups": [group("Right now" if not notes else f"At {iso(used)}", _now_rows(s[0, :3], s[0, 3:], used))],
            "render": {"radius_km": None}}


def _covered(command: str, t: float) -> float:
    """The time nearest to t for which Horizons has a trajectory."""
    tt, _ = jpl.vectors(command, "500@10", t - 0.01, t + 0.01, 1) if _inside(command, t) else (None, None)
    if tt is not None:
        return t
    lo, hi = coverage(command)
    return float(np.clip(t, lo, hi))


def _inside(command: str, t: float) -> bool:
    lo, hi = coverage(command)
    return lo <= t <= hi


def coverage(command: str) -> tuple[float, float]:
    """First and last TDB day (from J2000) of a Horizons trajectory, 1900-2100."""
    edges = []
    for probe in (-36524.0, 36524.0):
        try:
            jpl.vectors_at(command, "500@10", np.array([probe]))
            edges.append(probe)
        except net.UpstreamError as e:
            lo, hi = jpl._limits(str(e))
            edge = lo if probe < 0 else hi
            if edge is None:
                raise
            edges.append(edge - jpl.JD_J2000 + (0.01 if probe < 0 else -0.01))
    return edges[0], edges[1]


def _star(ident: str, t: float) -> dict:
    rec = stars.record(ident)
    a = stars.astrometry(rec)
    number = rec["hip_number"]
    name = (stars.iau_names().get(number) if number else None) or (
        f"HIP {number}" if number else f"Gaia DR3 {ident.split('gaia')[1]}")
    g, h = rec["gaia"], rec["hip"]
    d_pc = 1000.0 / a["plx"]
    d_err = d_pc * (a["plx_err"] or 0) / a["plx"]
    absolute = None if a["mag"] is None else a["mag"] - 5 * np.log10(d_pc / 10)
    position = group(f"Position and motion ({a['catalogue']}, epoch {a['epoch']})", [
        ("Right ascension, declination", f"{a['ra']:.6f}°, {a['dec']:+.6f}°"),
        ("Parallax", num(a["plx"], "mas", 7, a["plx_err"])),
        ("Distance", f"{num(d_pc * stars.LY_PER_PC, 'light years', 5, d_err * stars.LY_PER_PC)}  ({num(d_pc, 'pc', 5)})"),
        ("Proper motion (RA·cos Dec, Dec)", f"{a['pmra']:.3f}, {a['pmdec']:.3f} mas/yr"),
        ("Radial velocity", num(a["rv"], "km/s", 5, a["rv_err"]))])
    light = [(f"Apparent magnitude ({a['band']})", num(a["mag"], "", 4)), ("Absolute magnitude", num(absolute, "", 3))]
    teff = None
    if g and g.get("teff_gspphot"):
        teff = float(g["teff_gspphot"])
        light.append(("Effective temperature (Gaia estimate)", num(teff, "K", 4)))
    if h and h.get("b_v"):
        light.append(("Colour B−V (Hipparcos)", num(float(h["b_v"]), "", 3)))
    if g and g.get("bp_rp"):
        light.append(("Colour BP−RP (Gaia)", num(float(g["bp_rp"]), "", 3)))
    out = {"name": name, "kind": "star", "notes": [], "groups": [position, group("Light", light)],
           "render": {"radius_km": None, "teff": teff or stars._teff_from_colour(
               float(h["b_v"]) if h and h.get("b_v") else None, float(g["bp_rp"]) if g and g.get("bp_rp") else None),
               "position_pc": [round(float(x), 5) for x in stars.ecliptic_unit(a["ra"], a["dec"]) * d_pc]}}
    if a["rv"] is None:
        out["notes"].append("Radial velocity is not in Gaia DR3 for this star, so its 3-D motion is incomplete.")
    return out


def _system(host: str, t: float) -> dict:
    planets = exo.system(host)
    p0 = planets[0]
    hz = exo.habitable_zone(p0.get("st_teff"), p0.get("st_lum"))
    star = [("Distance", num(None if p0.get("sy_dist") is None else p0["sy_dist"] * stars.LY_PER_PC, "light years", 5)),
            ("Temperature", num(p0.get("st_teff"), "K", 4)), ("Radius", num(p0.get("st_rad"), "× Sun", 3)),
            ("Mass", num(p0.get("st_mass"), "× Sun", 3)),
            ("Luminosity", num(None if p0.get("st_lum") is None else 10 ** p0["st_lum"], "× Sun", 3)),
            ("Habitable zone (Kopparapu 2014)", f"{hz['inner']:.3g} to {hz['outer']:.3g} au" if hz else
             "not computed: the model needs the luminosity" if p0.get("st_lum") is None or p0.get("st_teff") is None else
             f"not computed: the model holds only from 2,600 to 7,200 K, and this star is {p0['st_teff']:,.0f} K")]
    groups = [group(f"Host star {host}", star)]
    for p in planets:
        mass_label = {"Mass": "Mass", "Msini": "Minimum mass (M sin i)", "M-R relationship":
                      "Mass (estimated from radius, not measured)"}.get(p.get("pl_bmassprov"), "Mass")
        rows = [("Orbital period", num(p.get("pl_orbper"), "days", 8, p.get("pl_orbpererr1"))),
                ("Distance from star (semi-major axis)", num(p.get("pl_orbsmax"), "au", 4)),
                ("Eccentricity", num(p.get("pl_orbeccen"), "", 3)), ("Inclination", num(p.get("pl_orbincl"), "°", 4)),
                ("Radius", num(p.get("pl_rade"), "× Earth", 3, p.get("pl_radeerr1"))),
                (mass_label, num(p.get("pl_bmasse"), "× Earth", 3)),
                ("Equilibrium temperature", num(p.get("pl_eqt"), "K", 3)),
                ("Discovered", f"{p.get('disc_year')} ({p.get('discoverymethod')})")]
        groups.append(group(p["pl_name"], rows))
    u = stars.ecliptic_unit(p0["ra"], p0["dec"])
    render = {"radius_km": None, "teff": p0.get("st_teff"), "star_radius_sun": p0.get("st_rad"), "habitable": hz,
              "position_pc": None if p0.get("sy_dist") is None else [round(float(x), 4) for x in u * p0["sy_dist"]],
              "planets": [{"name": p["pl_name"], "a_au": p.get("pl_orbsmax"), "e": p.get("pl_orbeccen"),
                           "period_d": p.get("pl_orbper"), "radius_earth": p.get("pl_rade"),
                           "tran_t": p.get("pl_tranmid"), "peri_arg": p.get("pl_orblper")} for p in planets]}
    return {"name": f"{host} system", "kind": "exoplanet system", "groups": groups, "render": render, "notes": [
        "Orbit sizes and periods are measured; the orientation of each orbit on the sky and the planets' "
        "appearance are not, so the view is a face-on diagram."]}


def capabilities(ident: str) -> dict:
    kind, key = parse(ident)
    anomaly = {"sb": True, "star": True, "exo": True}.get(kind, False)
    return {"track": ident != "planet:399", "analyse": True,
            "predict": kind != "moon" or key == "301", "anomaly": anomaly}


def describe(ident: str, t: float | None = None) -> dict:
    kind, key = parse(ident)
    t = now_tdb() if t is None else float(t)
    if kind == "planet":
        out = _major(int(key), t, next(p[0] for p in solar.PLANETS if p[1] == int(key)))
    elif kind == "moon":
        names = {naif: name for naif, name, *_ in solar.moon_list()} | {301: "Moon"}
        out = _major(int(key), t, names.get(int(key)))
        out["render"]["parent"] = f"planet:{moon_parent(int(key))}"
    elif kind == "sb":
        out = _small(key, t)
    elif kind == "sc":
        out = _spacecraft(key, t)
    elif kind == "star":
        out = _star(ident, t)
    else:
        out = _system(key, t)
    return out | {"id": ident, "t": t, "capabilities": capabilities(ident)}


# -------------------------------------------------------------------- 3-D path
def command_for(ident: str) -> str:
    kind, key = parse(ident)
    if kind in ("planet", "moon", "sc"):
        return key
    if kind == "sb":
        return smallbody.command(smallbody.fetch(key))
    raise KeyError(f"{ident} has no Horizons ephemeris")


def _segment(command: str, center: str, t0: float, t1: float, intervals: int) -> dict:
    t, s = jpl.vectors(command, center, t0, t1, intervals)
    return {"t": np.round(t, 6).tolist(), "p": np.round(s[:, :3], 1).tolist(), "v": np.round(s[:, 3:], 7).tolist()}


def hill_radius_km(naif: int, eph_id: int, t: float) -> float:
    """How far a planet's gravity dominates the Sun's."""
    p, _ = solar.heliocentric(eph_id, np.array([t]))
    return float(np.linalg.norm(p[0]) * (solar.GM_KM3_S2[naif] / (3.0 * solar.GM_KM3_S2[10])) ** (1.0 / 3.0))


def _planets() -> list[tuple[int, int]]:
    return [(naif, eph_id) for _, naif, eph_id, _, _ in solar.PLANETS if naif not in (10, 301)]


def _merge(base: dict, dense: dict) -> dict:
    """`dense` replaces whatever `base` holds over the same stretch of time."""
    lo, hi = max(dense["t"][0], base["t"][0]), min(dense["t"][-1], base["t"][-1])
    if hi <= lo:
        return base
    keep = [i for i, x in enumerate(base["t"]) if x < lo or x > hi]
    take = [i for i, x in enumerate(dense["t"]) if lo <= x <= hi]
    rows = sorted([(base["t"][i], base["p"][i], base["v"][i]) for i in keep]
                  + [(dense["t"][i], dense["p"][i], dense["v"][i]) for i in take], key=lambda r: r[0])
    return {"t": [r[0] for r in rows], "p": [r[1] for r in rows], "v": [r[2] for r in rows]}


def encounters(seg: dict) -> list[tuple[float, float, int]]:
    """Extra sampling needed where a path passes close to a planet, as
    (start, end, intervals). The cubic used between samples cannot follow a bend
    that takes an hour when the samples are six hours apart."""
    t, p = np.array(seg["t"]), np.array(seg["p"])
    lo, hi = engine.ephemeris().coverage([10, 1, 2, 4, 5, 6, 7, 8, 9])
    inside = (t > lo + 1) & (t < hi - 1)
    t, p = t[inside], p[inside]
    if len(t) < 2:
        return []
    usual = float(np.median(np.diff(t)))
    out = []
    for naif, eph_id in _planets():
        planet, _ = solar.heliocentric(eph_id, t)
        rel = p - planet
        step = np.diff(rel, axis=0)
        # closest distance to the straight line between neighbouring samples
        along = np.clip(-(rel[:-1] * step).sum(axis=1) / np.maximum((step ** 2).sum(axis=1), 1e-9), 0, 1)
        closest = np.linalg.norm(rel[:-1] + along[:, None] * step, axis=1)
        near = np.flatnonzero(closest < hill_radius_km(naif, eph_id, float(t[0])))
        if not len(near):
            continue
        for run in np.split(near, np.flatnonzero(np.diff(near) > 1) + 1):
            i = int(run[np.argmin(closest[run])])
            speed = np.linalg.norm(step[i]) / ((t[i + 1] - t[i]) * 86400.0)           # km/s
            scale = max(closest[i], 3000.0) / max(speed, 0.1) / 86400.0               # days
            centre = t[i] + along[i] * (t[i + 1] - t[i])
            for half, fine in ((None, scale / 3.0), (10.0 * scale, scale / 30.0)):
                if fine >= usual:                    # the path is already sampled finely enough
                    continue
                a = t[max(run[0] - 1, 0)] if half is None else max(centre - half, t[0])
                c = t[min(run[-1] + 2, len(t) - 1)] if half is None else min(centre + half, t[-1])
                n = int(np.clip(np.ceil((c - a) / max(fine, 30.0 / 86400.0)), 2, 900))
                out.append((float(a), float(c), n))
    return out[:12]


def _refine(command: str, orbit: dict, fine: dict) -> tuple[dict, dict]:
    for a, b, n in encounters(fine):
        dense = _segment(command, "500@10", a, b, n)
        fine, orbit = _merge(fine, dense), _merge(orbit, dense)
    return orbit, fine


def _bound_to(command: str, t: float) -> tuple[int, float] | None:
    """(planet, period in days) if the spacecraft is in orbit about a planet at t."""
    _, s = jpl.vectors_at(command, "500@10", np.array([t]))
    for naif, eph_id in _planets():
        planet, _ = solar.heliocentric(eph_id, np.array([t]))
        if np.linalg.norm(s[0, :3] - planet[0]) < 0.4 * hill_radius_km(naif, eph_id, t):
            el = jpl.elements(command, f"500@{naif}", t)
            if el["eccentricity"] < 0.99 and 0 < el["period_s"] < 1000 * 86400:
                return naif, el["period_s"] / 86400.0
    return None


def path(ident: str, t: float) -> dict:
    """Samples for drawing the orbit and placing the body near time t."""
    kind, key = parse(ident)
    command = command_for(ident)
    if kind == "moon":
        parent = moon_parent(int(key))
        period = jpl.elements(command, f"500@{parent}", t)["period_s"] / 86400.0
        period = float(np.clip(period, 0.05, 1000.0))
        return {"center": f"planet:{parent}", "period_d": period,
                "orbit": _segment(command, f"500@{parent}", t - period / 2, t + period / 2, 240),
                "fine": _segment(command, f"500@{parent}", t - 3 * period, t + 3 * period, 1200)}
    if kind == "sb":
        d = smallbody.fetch(key)
        per = next((float(e["value"]) for e in d["orbit"]["elements"] if e["name"] == "per" and e["value"]), None)
        span = float(np.clip(per, 365.0, 250 * 365.25)) if per else 8 * 365.25
        orbit, fine = _refine(command, _segment(command, "500@10", t - span / 2, t + span / 2, 900),
                              _segment(command, "500@10", t - 200, t + 200, 1600))
        return {"center": "planet:10", "period_d": per, "orbit": orbit, "fine": fine}
    if kind == "sc":
        lo, hi = coverage(command)
        end = min(hi, t + 8 * 365.25)
        here = float(np.clip(t, lo + 1, hi - 1))
        bound = _bound_to(command, here)
        if bound:                                                   # draw it about that planet
            naif, period = bound
            center = f"500@{naif}"
            return {"center": f"planet:{naif}", "period_d": period, "coverage": [lo, hi],
                    "orbit": _segment(command, center, max(here - period / 2, lo), min(here + period / 2, hi), 360),
                    "fine": _segment(command, center, max(here - 3 * period, lo), min(here + 3 * period, hi), 1200)}
        orbit, fine = _refine(command, _segment(command, "500@10", lo, max(end, lo + 1), 1500),
                              _segment(command, "500@10", here - 60, here + 60, 1920))
        return {"center": "planet:10", "period_d": None, "coverage": [lo, hi], "orbit": orbit, "fine": fine}
    raise KeyError(f"{ident} is drawn from the planetary ephemeris")
