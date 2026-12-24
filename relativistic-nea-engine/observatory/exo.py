"""Exoplanet systems from the NASA Exoplanet Archive (composite parameters)."""
from __future__ import annotations

import re

import numpy as np

from . import net

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
COLUMNS = ("pl_name,hostname,ra,dec,sy_dist,sy_disterr1,sy_vmag,st_teff,st_rad,st_mass,st_lum,pl_orbper,"
           "pl_orbpererr1,pl_orbsmax,pl_orbeccen,pl_orbincl,pl_orblper,pl_rade,pl_radeerr1,pl_bmasse,"
           "pl_bmassprov,pl_eqt,pl_tranmid,pl_tranmiderr1,pl_trandur,disc_year,discoverymethod,tran_flag,"
           "ttv_flag,pl_controv_flag")
# Kopparapu et al. (2014), Table 1, one Earth mass: S_eff = s + a T + b T^2 + c T^3 + d T^4, T = Teff - 5780 K
HABITABLE = {"inner": (1.107, 1.332e-4, 1.58e-8, -8.308e-12, -1.931e-15),     # runaway greenhouse
             "outer": (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16)}    # maximum greenhouse


def query(adql: str) -> list[dict]:
    return net.get_json(TAP, {"query": adql, "format": "json"}, max_age_h=24 * 7)


def _quote(text: str) -> str:
    return text.replace("'", "''")


def search(text: str, limit: int = 8) -> list[dict]:
    q = re.sub(r"[^\w\s.+-]", "", text.strip().lower())
    if len(q) < 3:
        return []
    rows = query("select distinct top 40 hostname from pscomppars "
                 f"where lower(hostname) like '{_quote(q)}%' or lower(pl_name) like '{_quote(q)}%'")
    names = sorted((r["hostname"] for r in rows), key=len)[:limit]
    return [{"id": f"exo:{n}", "name": f"{n} system", "kind": "exoplanet system"} for n in names]


def system(host: str) -> list[dict]:
    rows = query(f"select {COLUMNS} from pscomppars where hostname = '{_quote(host)}' order by pl_orbper")
    if not rows:
        raise net.UpstreamError(f"the Exoplanet Archive has no system called {host}")
    return rows


def nearby(radius_pc: float = 25.0) -> list[dict]:
    return query("select hostname, avg(ra) as ra, avg(dec) as dec, avg(sy_dist) as sy_dist, count(*) as planets "
                 f"from pscomppars where sy_dist < {radius_pc:.1f} group by hostname")


def habitable_zone(teff: float | None, log_lum: float | None) -> dict | None:
    if teff is None or log_lum is None or not 2600 <= teff <= 7200:
        return None
    t, lum = teff - 5780.0, 10.0 ** log_lum
    out = {}
    for edge, (s, a, b, c, d) in HABITABLE.items():
        flux = s + a * t + b * t ** 2 + c * t ** 3 + d * t ** 4
        out[edge] = float(np.sqrt(lum / flux))
    return out


def next_transits(planet: dict, jd_now: float, count: int = 5) -> list[dict] | None:
    """Times of the next transits. The archive quotes BJD; the barycentric
    correction (up to 8 minutes) applies when observing from Earth."""
    t0, period = planet.get("pl_tranmid"), planet.get("pl_orbper")
    if not planet.get("tran_flag") or t0 is None or not period:
        return None
    first = int(np.ceil((jd_now - t0) / period))
    out = []
    for n in range(first, first + count):
        err_t, err_p = planet.get("pl_tranmiderr1"), planet.get("pl_orbpererr1")
        sigma = None
        if err_t is not None and err_p is not None:
            sigma = float(np.hypot(err_t, n * err_p))      # ignores the unknown t0-period correlation
        out.append({"bjd": float(t0 + n * period), "sigma_d": sigma, "orbits_since_epoch": n})
    return out
