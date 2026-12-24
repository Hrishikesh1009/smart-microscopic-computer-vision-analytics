"""Turn MPC ADES records and JPL radar astrometry into solver observations."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import erfa
import numpy as np

from . import core, debias, ingest, weighting

ARCSEC = np.pi / (180 * 3600)

SIGMA_FLOOR = 0.1  # arcsec, lower limit on quoted uncertainties


@dataclass
class ObservationSet:
    obs: list = field(default_factory=list)      # core.Observation
    kind: list = field(default_factory=list)     # "optical" | "occultation" | "delay" | "doppler"
    station: list = field(default_factory=list)
    iso: list = field(default_factory=list)
    flag: list = field(default_factory=list)     # de-weighting note codes ("" = none)

    FIELDS = ("obs", "kind", "station", "iso", "flag")

    def __len__(self):
        return len(self.obs)

    def select(self, mask) -> "ObservationSet":
        idx = [i for i, m in enumerate(mask) if m]
        return ObservationSet(*[[getattr(self, f)[i] for i in idx] for f in self.FIELDS])

    @property
    def t(self) -> np.ndarray:
        return np.array([o.t for o in self.obs])


def parse_utc(text: str) -> float:
    """ISO-8601 UTC string -> Julian date UTC (leap-second aware)."""
    s = text.strip().replace("Z", "").replace(" ", "T")
    date, _, clock = s.partition("T")
    y, mo, d = (int(x) for x in date.split("-"))
    parts = (clock or "0").split(":") + ["0", "0"]
    jd1, jd2 = erfa.dtf2d("UTC", y, mo, d, int(parts[0]), int(parts[1]), float(parts[2]))
    return float(jd1 + jd2)


def station_itrs(code: str, obscodes: dict) -> np.ndarray | None:
    rec = obscodes.get(code)
    if not rec or rec.get("rhocosphi") in (None, "") or rec.get("longitude") in (None, ""):
        return None
    lon = np.radians(float(rec["longitude"]))
    c, s = float(rec["rhocosphi"]), float(rec["rhosinphi"])
    return 6378.1366 * np.array([c * np.cos(lon), c * np.sin(lon), s])


def _receiver_offset(row: dict, jd: float, obscodes: dict, eop) -> tuple[np.ndarray, np.ndarray] | None:
    """Geocentric GCRS state (au, au/day) of the observer for one record."""
    sys = row.get("sys")
    if sys and row.get("pos1") not in (None, ""):
        p = np.array([float(row["pos1"]), float(row["pos2"]), float(row["pos3"])])
        if sys in ("ICRF_KM", "ICRF_AU"):  # spacecraft or explicit geocentric vector
            r = p / core.AU_KM if sys == "ICRF_KM" else p
            v = np.zeros(3)
            if row.get("vel1") not in (None, ""):
                v = np.array([float(row[f"vel{i}"]) for i in (1, 2, 3)])
                v = v * 86400 / core.AU_KM if sys == "ICRF_KM" else v
            return r, v
        if sys in ("WGS84", "ITRF"):  # roving observer: lon, lat (deg), height (m)
            xyz = erfa.gd2gc(1, np.radians(p[0]), np.radians(p[1]), p[2]) / 1000.0
            r, v = core.site_gcrs(np.array([jd]), xyz, eop)
            return r[0], v[0]
        return None
    xyz = station_itrs(row.get("stn", ""), obscodes)
    if xyz is None:
        return None
    r, v = core.site_gcrs(np.array([jd]), xyz, eop)
    return r[0], v[0]


def optical_observations(rows: list[dict], obscodes: dict, eop, eph, *, use_debias: bool = True,
                         include_occultations: bool = True) -> ObservationSet:
    out = ObservationSet()
    usable = [r for r in rows if r.get("ra") and r.get("dec") and r.get("obstime") and not r.get("deprecated")]
    per_night = Counter((r.get("stn"), r["obstime"][:10]) for r in usable)
    for row in usable:
        occ = row.get("Obstype") == "occultation"
        if occ and not include_occultations:
            continue
        jd = parse_utc(row["obstime"])
        off = _receiver_offset(row, jd, obscodes, eop)
        if off is None:
            continue
        t = float(core.utc_to_tdb(jd))
        ra, dec = np.radians(float(row["ra"])), np.radians(float(row["dec"]))
        if occ and row.get("rastar") and row.get("decstar"):
            # ra/dec are rounded to a few mas; star position plus offset is exact.
            dec = np.radians(float(row["decstar"]) + float(row.get("deltadec") or 0) / 3600.0)
            ra = np.radians(float(row["rastar"]) + float(row.get("deltara") or 0) / 3600.0 / np.cos(dec))
        if use_debias and not occ:
            d_ra, d_dec = debias.correction(row.get("astcat"), ra, dec, 2000.0 + t / 365.25)
            ra -= d_ra * ARCSEC / np.cos(dec)
            dec -= d_dec * ARCSEC
        default = weighting.veres_sigma(row.get("stn", ""), row.get("astcat"), row.get("mode"), 2000.0 + t / 365.25,
                                        spacecraft=row.get("sys") in ("ICRF_KM", "ICRF_AU"))
        s_ra = float(row["rmsra"]) if row.get("rmsra") else default
        s_dec = float(row["rmsdec"]) if row.get("rmsdec") else default
        if not occ:
            # Night-batch and observer-flag de-weighting.
            inflate = (weighting.night_inflation(per_night[(row.get("stn"), row["obstime"][:10])]) *
                       weighting.flag_inflation(row.get("notes")))
            s_ra, s_dec = max(s_ra, SIGMA_FLOOR) * inflate, max(s_dec, SIGMA_FLOOR) * inflate
        else:
            s_ra, s_dec = max(s_ra, 0.0002), max(s_dec, 0.0002)

        re, ve, _ = eph.state(399, t)
        o = core.Observation()
        o.type, o.t, o.jd_utc = 0, t, jd
        o.value1, o.value2 = float(ra % (2 * np.pi)), float(dec)
        o.sigma1, o.sigma2 = s_ra * ARCSEC, s_dec * ARCSEC
        o.obs_r, o.obs_v = re + off[0], ve + off[1]
        out.obs.append(o)
        out.kind.append("occultation" if occ else "optical")
        out.station.append(row.get("stn"))
        out.iso.append(row["obstime"])
        out.flag.append(weighting.flags(row.get("notes")))
    return out


def radar_observations(payload: dict, eop, eph) -> ObservationSet:
    out = ObservationSet()
    if not int(payload.get("count", 0)):
        return out
    names = payload["fields"]
    coords = payload["coords"]

    def itrs(code):
        c = coords[code]
        return erfa.gd2gc(1, np.radians(float(c["longitude"])), np.radians(float(c["latitude"])),
                          float(c["altitude"]) * 1000.0) / 1000.0

    for raw in payload["data"]:
        row = dict(zip(names, raw))
        jd = parse_utc(row["epoch"])
        t = float(core.utc_to_tdb(jd))
        r, v = core.site_gcrs(np.array([jd]), itrs(row["rcvr"]), eop)
        re, ve, _ = eph.state(399, t)
        o = core.Observation()
        o.type = 1 if row["units"] == "us" else 2
        o.t, o.jd_utc = t, jd
        scale = 1e-6 if o.type == 1 else 1.0
        o.value1, o.sigma1 = float(row["value"]) * scale, float(row["sigma"]) * scale
        o.sigma2 = 1.0
        o.freq_hz = float(row["freq"]) * 1e6
        o.obs_r, o.obs_v = re + r[0], ve + v[0]
        o.tx_itrs_km = itrs(row["xmit"])
        out.obs.append(o)
        out.kind.append("delay" if o.type == 1 else "doppler")
        out.station.append(f"{row['xmit']}>{row['rcvr']}")
        out.iso.append(row["epoch"])
        out.flag.append("")
    return out


def load_observations(desig: str, eop, eph, *, radar: bool = True, use_debias: bool = True,
                      include_occultations: bool = True) -> ObservationSet:
    obs = optical_observations(ingest.fetch_observations(desig), ingest.fetch_obscodes(), eop, eph,
                               use_debias=use_debias, include_occultations=include_occultations)
    if radar:
        r = radar_observations(ingest.fetch_radar(desig), eop, eph)
        for f in ObservationSet.FIELDS:
            getattr(obs, f).extend(getattr(r, f))
    return obs
