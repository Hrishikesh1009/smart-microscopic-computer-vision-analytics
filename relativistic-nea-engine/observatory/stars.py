"""Stars from the Gaia archive (Gaia DR3 and the Hipparcos new reduction) with
IAU-approved proper names. Positions, motion, sky view and companion flags."""
from __future__ import annotations

import csv
import io
import re
import warnings
from functools import lru_cache

import numpy as np

from . import net, solar

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
IAU_NAMES = "https://www.pas.rochester.edu/~emamajek/WGSN/IAU-CSN.txt"
K = 4.740470463          # km/s for 1 au/yr
PC_KM = 3.0856775814913673e13
LY_PER_PC = 3.261563777


def tap(adql: str, *, max_age_h: float | None = 24 * 30) -> list[dict]:
    blob = net.fetch(TAP, method="POST", data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                     max_age_h=max_age_h, suffix="csv", timeout=300)
    return list(csv.DictReader(io.StringIO(blob.decode())))


def _f(value) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


@lru_cache(maxsize=1)
def iau_names() -> dict[int, str]:
    """HIP number -> approved name (IAU Working Group on Star Names)."""
    text = net.fetch(IAU_NAMES, max_age_h=None, suffix="txt").decode("utf-8", "replace")
    out: dict[int, str] = {}
    for line in text.splitlines():
        if not line.strip() or line[0] in "#$":
            continue
        # name (two 18-character columns), ..., then ... mag band HIP HD RA Dec date
        parts = line.split()
        m = re.search(r"\s([\d.+-]+|_)\s+(\w|_)\s+(\d+|_)\s+(\d+|_)\s+[\d.]+\s+[+-]?[\d.]+\s+\d{4}-\d\d-\d\d", line)
        if parts and m and m[3] != "_":
            out.setdefault(int(m[3]), line[:18].strip())
    return out


def ecliptic_unit(ra_deg, dec_deg) -> np.ndarray:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1) @ solar.TO_ECLIPTIC.T


@lru_cache(maxsize=1)
def sky() -> dict:
    """Every Hipparcos star to magnitude 6.5: the naked-eye sky."""
    rows = tap("SELECT hip, ra, dec, hp_mag, b_v FROM public.hipparcos_newreduction WHERE hp_mag < 6.5")
    ra = np.array([float(r["ra"]) for r in rows])
    dec = np.array([float(r["dec"]) for r in rows])
    u = ecliptic_unit(ra, dec)
    names = iau_names()
    stars = [[round(float(a), 5), round(float(b), 5), round(float(c), 5), round(float(r["hp_mag"]), 2),
              round(_f(r["b_v"]) or 0.6, 2)] for (a, b, c), r in zip(u, rows)]
    labels = [{"i": i, "name": names[int(r["hip"])], "id": f"star:hip{r['hip']}"}
              for i, r in enumerate(rows) if int(r["hip"]) in names and float(r["hp_mag"]) < 2.6]
    return {"stars": stars, "labels": labels, "source": "Hipparcos new reduction (van Leeuwen 2007), J1991.25"}


def _teff_from_colour(bv: float | None, bp_rp: float | None) -> float | None:
    if bv is not None:                              # Ballesteros (2012)
        return 4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62))
    if bp_rp is not None:                           # through an approximate B-V = 0.75 (BP-RP) - 0.1
        return _teff_from_colour(max(-0.3, min(0.75 * bp_rp - 0.1, 2.0)), None)
    return None


@lru_cache(maxsize=4)
def neighbourhood(radius_pc: float = 25.0) -> dict:
    """Stars within radius_pc: Gaia DR3 plus the bright Hipparcos stars Gaia
    cannot measure. Positions in parsecs, ecliptic axes, Sun at the origin."""
    plx = 1000.0 / radius_pc
    gaia = tap("SELECT g.source_id, g.ra, g.dec, g.parallax, g.phot_g_mean_mag, g.bp_rp, "
               "h.original_ext_source_id AS hip FROM gaiadr3.gaia_source AS g "
               "LEFT OUTER JOIN gaiadr3.hipparcos2_best_neighbour AS h ON g.source_id = h.source_id "
               f"WHERE g.parallax > {plx:.3f} AND g.parallax_over_error > 10")
    hip = tap("SELECT hip, ra, dec, plx, hp_mag, b_v FROM public.hipparcos_newreduction "
              f"WHERE plx > {plx:.3f} AND e_plx < 0.1 * plx")
    names, seen, stars = iau_names(), set(), []

    def add(ident, name, ra, dec, parallax, mag, teff):
        d = 1000.0 / parallax
        x, y, z = ecliptic_unit(ra, dec) * d
        absolute = None if mag is None else mag - 5 * np.log10(d / 10.0)
        stars.append({"id": ident, "name": name, "p": [round(float(x), 4), round(float(y), 4), round(float(z), 4)],
                      "mag": None if mag is None else round(mag, 2),
                      "absmag": None if absolute is None else round(float(absolute), 2),
                      "teff": None if teff is None else round(teff)})

    by_hip = {int(r["hip"]): r for r in hip}
    for r in gaia:
        number = int(r["hip"]) if r["hip"] else None
        ref = by_hip.get(number)
        if number:
            seen.add(number)
        name = names.get(number) if number else None
        add(f"star:hip{number}" if number else f"star:gaia{r['source_id']}",
            name or (f"HIP {number}" if number else f"Gaia DR3 {r['source_id']}"),
            float(r["ra"]), float(r["dec"]), float(r["parallax"]), _f(r["phot_g_mean_mag"]),
            _teff_from_colour(_f(ref["b_v"]) if ref else None, _f(r["bp_rp"])))
    for number, r in by_hip.items():
        if number not in seen:
            add(f"star:hip{number}", names.get(number, f"HIP {number}"), float(r["ra"]), float(r["dec"]),
                float(r["plx"]), _f(r["hp_mag"]), _teff_from_colour(_f(r["b_v"]), None))
    return {"radius_pc": radius_pc, "stars": stars,
            "source": "Gaia DR3 (parallax/error > 10) and Hipparcos for stars too bright for Gaia"}


def search(text: str, limit: int = 8) -> list[dict]:
    q = text.strip().lower()
    out = []
    m = re.fullmatch(r"(?:hip\s*)(\d{1,6})", q)
    if m:
        return [{"id": f"star:hip{m[1]}", "name": f"HIP {m[1]}", "kind": "star"}]
    m = re.fullmatch(r"(?:gaia(?:\s*dr3)?\s*)(\d{15,20})", q)
    if m:
        return [{"id": f"star:gaia{m[1]}", "name": f"Gaia DR3 {m[1]}", "kind": "star"}]
    for number, name in iau_names().items():
        if name.lower().startswith(q):
            out.append({"id": f"star:hip{number}", "name": name, "kind": "star"})
    return sorted(out, key=lambda s: len(s["name"]))[:limit]


GAIA_FIELDS = ("source_id, ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, "
               "radial_velocity, radial_velocity_error, phot_g_mean_mag, bp_rp, ruwe, non_single_star, "
               "astrometric_excess_noise, astrometric_excess_noise_sig, teff_gspphot")


def record(ident: str) -> dict:
    """Catalogue rows for one star: Gaia DR3 and, if it has one, Hipparcos."""
    m = re.fullmatch(r"star:(hip|gaia)(\d+)", ident)
    if not m:
        raise KeyError(ident)
    kind, number = m[1], int(m[2])
    hip = gaia = None
    if kind == "hip":
        rows = tap(f"SELECT * FROM public.hipparcos_newreduction WHERE hip = {number}")
        hip = rows[0] if rows else None
        if hip is None:
            raise KeyError(f"there is no Hipparcos star number {number}")
        near = tap(f"SELECT source_id FROM gaiadr3.hipparcos2_best_neighbour WHERE original_ext_source_id = {number}")
        if near:
            rows = tap(f"SELECT {GAIA_FIELDS} FROM gaiadr3.gaia_source WHERE source_id = {int(near[0]['source_id'])}")
            gaia = rows[0] if rows else None
        if gaia is None and hip:
            gaia = _gaia_near(hip)      # fast-moving bright stars are often missing from the cross-match
    else:
        rows = tap(f"SELECT {GAIA_FIELDS} FROM gaiadr3.gaia_source WHERE source_id = {number}")
        gaia = rows[0] if rows else None
    if not hip and not gaia:
        raise net.UpstreamError(f"no catalogue entry for {ident}")
    return {"hip": hip, "gaia": gaia, "hip_number": number if kind == "hip" else None}


def _gaia_near(h: dict) -> dict | None:
    """Gaia DR3 source where the Hipparcos star should be in 2016, at the same
    distance and roughly the same brightness."""
    years = 2016.0 - 1991.25
    dec = float(h["dec"]) + float(h["pm_de"]) * years / 3.6e6
    ra = float(h["ra"]) + float(h["pm_ra"]) * years / 3.6e6 / np.cos(np.radians(float(h["dec"])))
    plx = float(h["plx"])
    rows = tap(f"SELECT {GAIA_FIELDS} FROM gaiadr3.gaia_source WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), "
               f"CIRCLE('ICRS', {ra % 360:.7f}, {dec:.7f}, 0.0014)) AND parallax BETWEEN {0.9 * plx:.3f} "
               f"AND {1.1 * plx:.3f}")
    rows = [r for r in rows if abs(float(r["phot_g_mean_mag"] or 99) - float(h["hp_mag"])) < 1.5]
    return min(rows, key=lambda r: float(r["phot_g_mean_mag"])) if rows else None


def astrometry(rec: dict) -> dict:
    """Best five- or six-parameter solution: Gaia DR3 for faint stars with a good
    fit, otherwise Hipparcos (Gaia DR3 is unreliable for very bright stars)."""
    g, h = rec["gaia"], rec["hip"]
    good_gaia = g and _f(g["parallax"]) and _f(g["pmra"]) is not None and (
        h is None or ((_f(g["phot_g_mean_mag"]) or 0) > 6.0 and (_f(g["ruwe"]) or 9) < 1.4))
    rv = _f(g["radial_velocity"]) if g else None
    rv_err = _f(g["radial_velocity_error"]) if g else None
    if good_gaia:
        return {"catalogue": "Gaia DR3", "epoch": 2016.0, "ra": float(g["ra"]), "dec": float(g["dec"]),
                "plx": float(g["parallax"]), "plx_err": _f(g["parallax_error"]), "pmra": float(g["pmra"]),
                "pmra_err": _f(g["pmra_error"]), "pmdec": float(g["pmdec"]), "pmdec_err": _f(g["pmdec_error"]),
                "rv": rv, "rv_err": rv_err, "mag": _f(g["phot_g_mean_mag"]), "band": "G"}
    if h is None:
        raise net.UpstreamError("this star has no parallax or proper motion in the catalogues")
    return {"catalogue": "Hipparcos (new reduction)", "epoch": 1991.25, "ra": float(h["ra"]), "dec": float(h["dec"]),
            "plx": float(h["plx"]), "plx_err": _f(h["e_plx"]), "pmra": float(h["pm_ra"]),
            "pmra_err": _f(h.get("e_pm_ra")), "pmdec": float(h["pm_de"]), "pmdec_err": _f(h.get("e_pm_de")),
            "rv": rv, "rv_err": rv_err, "mag": _f(h["hp_mag"]), "band": "Hp"}


def closest_approach(a: dict, samples: int = 4000, seed: int = 1) -> dict | None:
    """Straight-line motion relative to the Sun (ignores the Galaxy's gravity,
    so it is only meaningful within a few million years)."""
    if a["rv"] is None or a["plx"] <= 0:
        return None
    rng = np.random.default_rng(seed)

    def draw(value, err):
        return value + (err or 0.0) * rng.standard_normal(samples)

    plx = np.clip(draw(a["plx"], a["plx_err"]), 1e-3, None)
    d = 1000.0 / plx                                                   # pc
    vt = K * np.stack([draw(a["pmra"], a["pmra_err"]), draw(a["pmdec"], a["pmdec_err"])], 1) / 1000.0 * d[:, None]
    vr = draw(a["rv"], a["rv_err"])
    kms_to_pc_per_yr = 3.15576e7 / PC_KM
    along, across = vr * kms_to_pc_per_yr, np.linalg.norm(vt, axis=1) * kms_to_pc_per_yr
    t = -d * along / (along ** 2 + across ** 2)
    dist = d * across / np.hypot(along, across)

    def band(x):
        return [float(v) for v in np.percentile(x, [5, 50, 95])]

    return {"years_from_catalogue_epoch": band(t), "distance_pc": band(dist), "distance_now_pc": float(1000.0 / a["plx"])}


def observe(a: dict, lon: float, lat: float, height_m: float, times_utc) -> list[dict]:
    """Apparent altitude and azimuth with proper motion, parallax and refraction."""
    import astropy.units as u
    from astropy.coordinates import AltAz, Distance, EarthLocation, SkyCoord, get_constellation
    from astropy.time import Time
    from astropy.utils import iers

    iers.conf.auto_download = False
    iers.conf.iers_degraded_accuracy = "ignore"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        times = Time(times_utc, scale="utc")
        star = SkyCoord(ra=a["ra"] * u.deg, dec=a["dec"] * u.deg, distance=Distance(parallax=a["plx"] * u.mas),
                        pm_ra_cosdec=a["pmra"] * u.mas / u.yr, pm_dec=a["pmdec"] * u.mas / u.yr,
                        radial_velocity=(a["rv"] or 0.0) * u.km / u.s, obstime=Time(a["epoch"], format="jyear"))
        now = star.apply_space_motion(new_obstime=times[0])
        site = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, height_m * u.m)
        frame = AltAz(obstime=times, location=site, pressure=1010 * u.hPa, temperature=10 * u.deg_C,
                      relative_humidity=0.5, obswl=0.55 * u.um)
        altaz = now.transform_to(frame)
        apparent = now.transform_to("icrs")
        constellation = get_constellation(apparent, short_name=True)
    return [{"utc": t, "ra": float(apparent.ra.deg), "dec": float(apparent.dec.deg), "az": float(az), "el": float(el),
             "mag": a["mag"], "constellation": str(constellation)}
            for t, az, el in zip(times.iso, altaz.az.deg, altaz.alt.deg)]
