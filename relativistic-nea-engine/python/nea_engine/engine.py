"""Convenience layer: ephemeris, EOP, propagator and JPL reference solutions."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import erfa
import numpy as np

from . import core, ingest

JD_J2000 = 2451545.0


@lru_cache(maxsize=1)
def ephemeris():
    eph = core.Ephemeris()
    for path in ingest.fetch_kernels():
        eph.load(str(path))
    return eph


@lru_cache(maxsize=1)
def eop_table():
    e = ingest.fetch_eop()
    table = core.EopTable()
    table.set(e["mjd"], e["xp"], e["yp"], e["dut1"], e["dX"], e["dY"])
    return table


# Force options applied to every propagator unless overridden (used to set
# self_belt when the object being fitted is itself one of the belt perturbers).
DEFAULT_FORCE: dict = {}


def propagator(*, epsilon: float = 1e-9, dt_initial: float = 0.1, **force):
    cfg = core.ForceConfig()
    for k, v in {**DEFAULT_FORCE, **force}.items():
        if not hasattr(cfg, k):
            raise AttributeError(f"unknown force option {k!r}")
        setattr(cfg, k, v)
    opt = core.Ias15Options()
    opt.epsilon, opt.dt_initial = epsilon, dt_initial
    return core.Propagator(ephemeris(), cfg, opt)


# ------------------------------------------------------------------- time I/O
def tdb_days(text: str) -> float:
    """'YYYY-MM-DD[ HH:MM[:SS]]' interpreted as TDB -> days from J2000."""
    s = text.replace("T", " ").split()
    y, m, d = (int(x) for x in s[0].split("-"))
    hms = (s[1].split(":") if len(s) > 1 else []) + ["0", "0", "0"]
    djm0, djm = erfa.cal2jd(y, m, d)
    day = (int(hms[0]) * 3600 + int(hms[1]) * 60 + float(hms[2])) / 86400.0
    return float((djm0 - JD_J2000) + djm + day)


def utc_iso(t_tdb: float, digits: int = 2) -> str:
    """Days TDB from J2000 -> ISO UTC string."""
    jd = float(core.tdb_to_utc(t_tdb))
    d1 = np.floor(jd - 0.5) + 0.5
    y, mo, d, hmsf = erfa.d2dtf("UTC", digits, d1, jd - d1)
    h, mi, s, f = (int(hmsf[k]) for k in ("h", "m", "s", "f"))
    frac = f".{f:0{digits}d}" if digits else ""
    return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}T{h:02d}:{mi:02d}:{s:02d}{frac}Z"


# -------------------------------------------------------------- JPL solutions
@dataclass
class Solution:
    designation: str
    orbit_id: str
    epoch: float            # days TDB from J2000
    state: np.ndarray       # (6,) barycentric
    nongrav: object         # core.NonGrav
    params: dict            # raw non-gravitational parameters


def horizons_states(desig: str, times: np.ndarray) -> np.ndarray:
    """JPL's trajectory in this engine's frame: heliocentric + DE441 Sun.

    Horizons' own barycentric vectors are not used because some small-body
    solutions (Bennu, 2018-2021) are built on DE424, whose barycentre differs
    from DE441's by about 116 km.
    """
    helio = ingest.fetch_horizons(f"{desig};", times, center="500@10")
    sun = np.array([np.concatenate(ephemeris().state(10, t)[:2]) for t in np.atleast_1d(times)])
    return helio + sun


def jpl_solution(desig: str, epoch: float | str) -> Solution:
    """JPL's current orbit: Horizons state at `epoch` plus its non-grav model."""
    t = tdb_days(epoch) if isinstance(epoch, str) else float(epoch)
    info = ingest.fetch_sbdb(desig)
    ng = core.NonGrav()
    params = {}
    for p in info["orbit"].get("model_pars", []):
        params[p["name"]] = float(p["value"])
    for key, attr in (("A1", "A1"), ("A2", "A2"), ("A3", "A3"), ("R0", "r0"), ("NM", "m"), ("NN", "n"),
                      ("NK", "k"), ("ALN", "aln"), ("DT", "dt")):
        if key in params:
            setattr(ng, attr, params[key])
    if "AMRAT" in params:
        ng.amrat_cr = params["AMRAT"]
    state = horizons_states(desig, np.array([t]))[0]
    return Solution(desig, info["orbit"]["orbit_id"], t, state, ng, params)


def heliocentric(t: float, state: np.ndarray) -> np.ndarray:
    r, v, _ = ephemeris().state(10, t)
    return state - np.concatenate([r, v])


def elements(helio: np.ndarray) -> dict:
    """Osculating heliocentric elements (ICRF equatorial frame)."""
    r, v = helio[:3], helio[3:]
    mu = core.GM_SUN
    h = np.cross(r, v)
    e = np.cross(v, h) / mu - r / np.linalg.norm(r)
    a = 1.0 / (2.0 / np.linalg.norm(r) - v @ v / mu)
    return {"a": a, "e": float(np.linalg.norm(e)), "h_hat": h / np.linalg.norm(h),
            "period_days": 2 * np.pi * np.sqrt(a ** 3 / mu) if a > 0 else np.inf}
