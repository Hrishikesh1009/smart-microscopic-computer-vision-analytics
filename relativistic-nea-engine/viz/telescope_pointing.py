#!/usr/bin/env python3
"""Topocentric pointing, tracking rates, schedules, ASCOM Alpaca and INDI
control and FITS export (blueprint section 12.5).

    # plan a night (prints a table, writes a FITS ephemeris)
    python viz/telescope_pointing.py --site -17.879 28.761 2396 --start 2027-01-10T20:00 --hours 12

    # point a mount NOW (without --send the commands are only printed)
    python viz/telescope_pointing.py --site LON LAT H --alpaca http://127.0.0.1:11111 --send
    python viz/telescope_pointing.py --site LON LAT H --indi 127.0.0.1:7624 --send

Coordinates sent to mounts are apparent place of date (JNow) without
refraction; Alt/Az in the table include refraction. A mount is never commanded
within --sun-avoid degrees of the Sun or below --min-alt, and not in daylight
unless --allow-daytime is given.
"""
from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from xml.sax.saxutils import quoteattr

import erfa
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from nea_engine import astrometry, core, engine, ingest  # noqa: E402

SIDEREAL_ARCSEC_S = 15.041067                 # INDI's sidereal rate
SI_PER_SIDEREAL_SECOND = 0.9972695677
C_AU_DAY = 299_792_458.0 * 86400.0 / (core.AU_KM * 1000.0)


class Target:
    """Apparent places of a small body as seen from one site."""

    def __init__(self, desig: str, lon: float, lat: float, height_m: float, jd_lo: float, jd_hi: float):
        self.lon, self.lat, self.height = lon, lat, height_m
        self.eop = engine.eop_table()
        self.eph = engine.ephemeris()
        self.itrs = erfa.gd2gc(1, np.radians(lon), np.radians(lat), height_m) / 1000.0
        t_lo, t_hi = float(core.utc_to_tdb(jd_lo)) - 0.1, float(core.utc_to_tdb(jd_hi)) + 0.1
        jpl = engine.jpl_solution(desig, t_lo)
        self.orbit_id = jpl.orbit_id
        run = engine.propagator().run(t_lo, jpl.state, [jpl.nongrav], t_hi, keep_trajectory=True, detect=False)
        self.trajectory = run["trajectory"]
        phys = {p["name"]: p["value"] for p in ingest.fetch_sbdb(desig).get("phys_par", [])}
        self.h = float(phys["H"]) if "H" in phys else None
        self.g = float(phys.get("G", 0.15))

    def place(self, jd_utc: np.ndarray, pressure_hpa: float = 1013.25) -> list[dict]:
        jd_utc = np.atleast_1d(jd_utc)
        site, _ = core.site_gcrs(jd_utc, self.itrs, self.eop)
        out = []
        for k, jd in enumerate(jd_utc):
            t = float(core.utc_to_tdb(jd))
            earth = np.asarray(self.eph.state(399, t)[0])
            observer = earth + site[k]
            delay = 0.0
            for _ in range(3):                                   # light time
                body = self.trajectory.eval(np.array([t - delay]))[0][0]
                delay = np.linalg.norm(body - observer) / C_AU_DAY
            line = body - observer
            dist = float(np.linalg.norm(line))
            u = line / dist
            ra, dec = np.arctan2(u[1], u[0]) % (2 * np.pi), np.arcsin(u[2])
            sample = self.eop.at(jd - 2400000.5)
            d1 = np.floor(jd - 0.5) + 0.5
            args = (ra, dec, 0.0, 0.0, 0.0, 0.0, d1, jd - d1, sample["dut1"], np.radians(self.lon),
                    np.radians(self.lat), self.height, sample["xp"], sample["yp"])
            az, zen, _, _, _, _ = erfa.atco13(*args, pressure_hpa, 10.0, 0.5, 0.55)
            _, _, _, dec_date, ra_cio, eo = erfa.atco13(*args, 0.0, 10.0, 0.5, 0.55)
            sun_line = np.asarray(self.eph.state(10, t)[0]) - observer
            moon_line = np.asarray(self.eph.state(301, t)[0]) - observer
            s, m = sun_line / np.linalg.norm(sun_line), moon_line / np.linalg.norm(moon_line)
            up = site[k] / np.linalg.norm(site[k])
            row = {"jd_utc": float(jd), "ra_j2000": float(np.degrees(ra)), "dec_j2000": float(np.degrees(dec)),
                   "ra_date": float(np.degrees((ra_cio - eo) % (2 * np.pi))), "dec_date": float(np.degrees(dec_date)),
                   "az": float(np.degrees(az)), "alt": float(90.0 - np.degrees(zen)), "range_au": dist,
                   "sun_alt": float(np.degrees(np.arcsin(up @ s))),
                   "sun_sep": float(np.degrees(np.arccos(np.clip(u @ s, -1, 1)))),
                   "moon_sep": float(np.degrees(np.arccos(np.clip(u @ m, -1, 1)))),
                   "eop_predicted": not bool(sample["in_range"]), "vmag": None}
            if self.h is not None:
                body_sun = np.asarray(self.eph.state(10, t - delay)[0]) - body
                r = float(np.linalg.norm(body_sun))
                alpha = np.arccos(np.clip(-u @ body_sun / r, -1, 1))
                tan = np.tan(alpha / 2)
                phi = ((1 - self.g) * np.exp(-3.33 * tan ** 0.63) + self.g * np.exp(-1.87 * tan ** 1.22))
                row["vmag"] = float(self.h + 5 * np.log10(r * dist) - 2.5 * np.log10(phi))
            out.append(row)
        return out

    def with_rates(self, jd_utc: np.ndarray, half_step_s: float = 30.0) -> list[dict]:
        jd_utc = np.atleast_1d(jd_utc)
        mid = self.place(jd_utc)
        before = self.place(jd_utc - half_step_s / 86400.0)
        after = self.place(jd_utc + half_step_s / 86400.0)
        for row, a, b in zip(mid, before, after):
            dra = ((b["ra_date"] - a["ra_date"] + 180.0) % 360.0 - 180.0) * 3600.0 / (2 * half_step_s)
            ddec = (b["dec_date"] - a["dec_date"]) * 3600.0 / (2 * half_step_s)
            row["ra_rate"], row["dec_rate"] = float(dra), float(ddec)   # arcsec of coordinate per SI second
            row["sky_rate"] = float(np.hypot(dra * np.cos(np.radians(row["dec_date"])), ddec))
        return mid


def alpaca_rates(row: dict) -> tuple[float, float]:
    """ASCOM offsets from sidereal: RA in seconds of RA per sidereal second
    (positive raises RA), Dec in arcsec per SI second."""
    return row["ra_rate"] / 15.0 * SI_PER_SIDEREAL_SECOND, row["dec_rate"]


def indi_rates(row: dict) -> tuple[float, float]:
    """INDI TRACK_RATE_RA is the total rate of the mount (sidereal = 15.041),
    so an object moving east (RA rising) needs a slower rate; DE is direct."""
    return SIDEREAL_ARCSEC_S - row["ra_rate"], row["dec_rate"]


def unsafe(row: dict, args) -> str | None:
    if row["sun_sep"] < args.sun_avoid:
        return f"target is {row['sun_sep']:.1f} deg from the Sun"
    if row["alt"] < args.min_alt:
        return f"target altitude {row['alt']:.1f} deg is below {args.min_alt}"
    if row["sun_alt"] > 0 and not args.allow_daytime:
        return "the Sun is up (use --allow-daytime only if you know the optics are safe)"
    return None


# ---------------------------------------------------------------------- Alpaca
class Alpaca:
    def __init__(self, base: str, device: int = 0):
        self.url = f"{base.rstrip('/')}/api/v1/telescope/{device}"
        self.transaction = 0

    def _call(self, method: str, name: str, **values):
        self.transaction += 1
        ids = {"ClientID": 4242, "ClientTransactionID": self.transaction}
        if method == "GET":
            r = requests.get(f"{self.url}/{name}", params=ids, timeout=30)
        else:
            r = requests.put(f"{self.url}/{name}", data={**values, **ids}, timeout=30)
        r.raise_for_status()
        body = r.json()
        if body.get("ErrorNumber"):
            raise RuntimeError(f"Alpaca {name}: {body.get('ErrorMessage')}")
        return body.get("Value")

    def get(self, name):
        return self._call("GET", name)

    def put(self, name, **values):
        return self._call("PUT", name, **values)

    def point(self, row: dict, wait_s: float = 180.0) -> dict:
        self.put("connected", Connected="True")
        system = self.get("equatorialsystem")
        if system == 2:                                        # J2000 mount
            ra, dec = row["ra_j2000"], row["dec_j2000"]
        else:
            ra, dec = row["ra_date"], row["dec_date"]
        self.put("tracking", Tracking="True")
        self.put("slewtocoordinatesasync", RightAscension=ra / 15.0, Declination=dec)
        end = time.time() + wait_s
        while self.get("slewing"):
            if time.time() > end:
                self.put("abortslew")
                raise RuntimeError("slew did not finish in time and was aborted")
            time.sleep(0.5)
        ra_rate, dec_rate = alpaca_rates(row)
        done = {"ra_hours": ra / 15.0, "dec_deg": dec, "ra_rate": None, "dec_rate": None}
        if self.get("cansetrightascensionrate"):
            self.put("rightascensionrate", RightAscensionRate=ra_rate)
            done["ra_rate"] = ra_rate
        if self.get("cansetdeclinationrate"):
            self.put("declinationrate", DeclinationRate=dec_rate)
            done["dec_rate"] = dec_rate
        return done


# ------------------------------------------------------------------------ INDI
class Indi:
    """Just enough of the INDI XML protocol to slew and set tracking rates."""

    def __init__(self, address: str, device: str):
        host, port = address.rsplit(":", 1)
        self.device = device
        self.sock = socket.create_connection((host, int(port)), timeout=20)
        self.send(f'<getProperties version="1.7" device={quoteattr(device)}/>')
        time.sleep(1.0)

    def send(self, xml: str) -> None:
        self.sock.sendall(xml.encode())

    def switch(self, name: str, element: str) -> None:
        self.send(f'<newSwitchVector device={quoteattr(self.device)} name="{name}">'
                  f'<oneSwitch name="{element}">On</oneSwitch></newSwitchVector>')
        time.sleep(0.5)

    def numbers(self, name: str, **values) -> None:
        body = "".join(f'<oneNumber name="{k}">{v:.10f}</oneNumber>' for k, v in values.items())
        self.send(f'<newNumberVector device={quoteattr(self.device)} name="{name}">{body}</newNumberVector>')
        time.sleep(0.5)

    def wait_slew(self, name: str, ra_hours: float, dec_deg: float, wait_s: float = 180.0,
                  tolerance_arcsec: float = 10.0, settle_s: float = 3.0) -> float:
        """Read until the mount is on target or has stopped moving, and return
        the distance to the target in arcsec. The property state alone is not
        enough: it can read "Ok" before a slew starts and while it finishes."""
        pattern = re.compile(rf'<setNumberVector[^>]*?name="{name}"[^>]*?state="(\w+)".*?</setNumberVector>', re.S)
        value = re.compile(r'<oneNumber name="(RA|DEC)">\s*([-+0-9.eE]+)\s*</oneNumber>')

        def offset(ra, dec):
            d_ra = ((ra - ra_hours + 12.0) % 24.0 - 12.0) * 15 * 3600
            return float(np.hypot(d_ra * np.cos(np.radians(dec_deg)), (dec - dec_deg) * 3600))

        buffer, end = "", time.time() + wait_s
        position, state, moved = None, None, time.time()
        self.sock.settimeout(0.5)
        while time.time() < end:
            try:
                chunk = self.sock.recv(65536).decode(errors="replace")
                if not chunk:
                    raise RuntimeError("INDI server closed the connection")
                buffer += chunk
            except socket.timeout:
                pass
            consumed = 0
            for message in pattern.finditer(buffer):
                consumed = message.end()
                state = message.group(1)
                got = dict(value.findall(message.group(0)))
                if {"RA", "DEC"} <= got.keys():
                    new = (float(got["RA"]), float(got["DEC"]))
                    if position is None or abs(new[0] - position[0]) > 2e-5 or abs(new[1] - position[1]) > 3e-4:
                        moved = time.time()
                    position = new
            buffer = buffer[consumed:][-200_000:]
            if state == "Alert":
                raise RuntimeError("the mount rejected the slew")
            if position is None or state == "Busy":
                continue
            error = offset(*position)
            if error < tolerance_arcsec or time.time() - moved > settle_s:
                return error
        raise RuntimeError("the mount did not stop in time")

    def drain(self) -> None:
        self.sock.settimeout(0.2)
        try:
            while self.sock.recv(65536):
                pass
        except socket.timeout:
            pass
        self.sock.settimeout(20.0)

    def point(self, row: dict, site: tuple[float, float, float] | None = None, j2000: bool = False) -> dict:
        self.switch("CONNECTION", "CONNECT")
        time.sleep(1.0)
        if site:
            lon, lat, height = site
            self.numbers("GEOGRAPHIC_COORD", LAT=lat, LONG=lon % 360.0, ELEV=height)
        name = "EQUATORIAL_COORD" if j2000 else "EQUATORIAL_EOD_COORD"
        ra = row["ra_j2000" if j2000 else "ra_date"] / 15.0
        dec = row["dec_j2000" if j2000 else "dec_date"]
        # Slew at the sidereal rate: a custom rate left from before would move
        # the target while the mount is on its way.
        self.switch("TELESCOPE_TRACK_MODE", "TRACK_SIDEREAL")
        self.switch("ON_COORD_SET", "TRACK")
        # A mount can stop short by the sidereal drift during a long slew, so
        # send the target again (a short second slew) until it is there.
        for _ in range(3):
            self.drain()
            self.numbers(name, RA=ra, DEC=dec)
            error = self.wait_slew(name, ra, dec)
            if error < 10.0:
                break
        else:
            raise RuntimeError(f"the mount stopped {error:.0f} arcsec from the target")
        ra_rate, dec_rate = indi_rates(row)
        self.switch("TELESCOPE_TRACK_MODE", "TRACK_CUSTOM")
        self.numbers("TELESCOPE_TRACK_RATE", TRACK_RATE_RA=ra_rate, TRACK_RATE_DE=dec_rate)
        return {"ra_hours": ra, "dec_deg": dec, "ra_rate": ra_rate, "dec_rate": dec_rate}

    def close(self) -> None:
        self.sock.close()


# ------------------------------------------------------------------- products
def windows(rows: list[dict]) -> list[dict]:
    """Continuous spans in which the target is observable."""
    out, current = [], []
    for row in rows + [{"observable": False}]:
        if row["observable"]:
            current.append(row)
        elif current:
            best = max(current, key=lambda r: r["alt"])
            out.append({"start": iso(current[0]["jd_utc"]), "end": iso(current[-1]["jd_utc"]),
                        "best": iso(best["jd_utc"]), "best_alt": best["alt"], "vmag": best["vmag"],
                        "sky_rate_arcsec_s": best["sky_rate"],
                        "max_sidereal_exposure_s": None, "moon_sep": best["moon_sep"]})
            current = []
    return out


def iso(jd: float) -> str:
    d1 = np.floor(jd - 0.5) + 0.5
    y, m, d, f = erfa.d2dtf("UTC", 0, d1, jd - d1)
    return f"{y:04d}-{m:02d}-{d:02d}T{int(f['h']):02d}:{int(f['m']):02d}:{int(f['s']):02d}Z"


def write_fits(path: Path, rows: list[dict], header: dict) -> None:
    from astropy.io import fits

    columns = [fits.Column(name="UTC", format="20A", array=[iso(r["jd_utc"]) for r in rows])]
    units = {"jd_utc": "d", "ra_j2000": "deg", "dec_j2000": "deg", "ra_date": "deg", "dec_date": "deg", "az": "deg",
             "alt": "deg", "ra_rate": "arcsec/s", "dec_rate": "arcsec/s", "sky_rate": "arcsec/s", "range_au": "AU",
             "vmag": "mag", "sun_alt": "deg", "sun_sep": "deg", "moon_sep": "deg"}
    for key, unit in units.items():
        columns.append(fits.Column(name=key.upper(), format="D", unit=unit,
                                   array=[np.nan if r[key] is None else r[key] for r in rows]))
    columns.append(fits.Column(name="OBSERVABLE", format="L", array=[r["observable"] for r in rows]))
    primary = fits.PrimaryHDU()
    for key, value in header.items():
        primary.header[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([primary, fits.BinTableHDU.from_columns(columns, name="EPHEMERIS")]).writeto(path, overwrite=True)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="99942")
    ap.add_argument("--site", nargs=3, type=float, required=True, metavar=("LON_E", "LAT", "HEIGHT_M"))
    ap.add_argument("--start", help="UTC, e.g. 2027-01-10T14:00 (default: now)")
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--step", type=float, default=10.0, help="minutes")
    ap.add_argument("--min-alt", type=float, default=20.0)
    ap.add_argument("--max-sun-alt", type=float, default=-12.0)
    ap.add_argument("--sun-avoid", type=float, default=30.0)
    ap.add_argument("--allow-daytime", action="store_true")
    ap.add_argument("--seeing", type=float, default=2.0, help="arcsec, for the exposure limit")
    ap.add_argument("--fits", type=Path, default=ROOT / "outputs/pointing.fits")
    ap.add_argument("--alpaca", help="Alpaca server, e.g. http://127.0.0.1:11111")
    ap.add_argument("--indi", help="INDI server host:port")
    ap.add_argument("--indi-device", default="Telescope Simulator")
    ap.add_argument("--indi-set-site", action="store_true", help="also write the site to the mount")
    ap.add_argument("--send", action="store_true", help="really move the mount")
    return ap


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    now = datetime.now(timezone.utc)
    start = args.start or now.strftime("%Y-%m-%dT%H:%M:%S")
    jd0 = astrometry.parse_utc(start)
    lon, lat, height = args.site
    moving = bool(args.alpaca or args.indi)
    if moving:
        jd_now = astrometry.parse_utc(now.strftime("%Y-%m-%dT%H:%M:%S"))
        if args.send and abs(jd0 - jd_now) * 1440 > 2:
            raise SystemExit("a mount can only be pointed for the present moment: omit --start")
    target = Target(args.target, lon, lat, height, jd0, jd0 + args.hours / 24.0)
    jd = jd0 + np.arange(0.0, args.hours * 60.0 + 1e-6, args.step) / 1440.0
    rows = target.with_rates(jd)
    for r in rows:
        r["observable"] = r["alt"] >= args.min_alt and r["sun_alt"] <= args.max_sun_alt
    print(f"{'UTC':20s} {'RA(date)':>10s} {'Dec(date)':>10s} {'Az':>7s} {'Alt':>6s} {'V':>5s} {'rate\"/s':>8s} ok")
    for r in rows[:: max(1, len(rows) // 24)]:
        v = "   - " if r["vmag"] is None else f"{r['vmag']:5.1f}"
        print(f"{iso(r['jd_utc']):20s} {r['ra_date']:10.5f} {r['dec_date']:10.5f} {r['az']:7.2f} {r['alt']:6.2f} "
              f"{v} {r['sky_rate']:8.4f} {'*' if r['observable'] else ''}")
    plan = windows(rows)
    for w in plan:
        w["max_sidereal_exposure_s"] = round(args.seeing / max(w["sky_rate_arcsec_s"], 1e-9), 1)
    print(json.dumps({"windows": plan}, indent=1))
    if rows[0]["eop_predicted"]:
        print("warning: no Earth-orientation data for this date; Alt/Az may be off by about 15 arcsec")
    write_fits(args.fits, rows, {"OBJECT": args.target, "SITELONG": lon, "SITELAT": lat, "SITEELEV": height,
                                 "ORBIT": f"JPL {target.orbit_id}", "RADECSYS": "ICRS", "TIMESYS": "UTC"})
    print(f"ephemeris -> {args.fits}")

    if not moving:
        return
    present = target.with_rates(np.array([jd0]))[0]
    reason = unsafe(present, args)
    print(f"mount command for {iso(present['jd_utc'])}: RA {present['ra_date'] / 15:.6f} h, "
          f"Dec {present['dec_date']:.6f} deg, ASCOM rates {alpaca_rates(present)}, INDI rates {indi_rates(present)}")
    if reason:
        raise SystemExit(f"not moving the mount: {reason}")
    if not args.send:
        print("dry run: add --send to move the mount")
        return
    if args.alpaca:
        print("Alpaca:", Alpaca(args.alpaca).point(present))
    if args.indi:
        mount = Indi(args.indi, args.indi_device)
        try:
            print("INDI:", mount.point(present, (lon, lat, height) if args.indi_set_site else None))
        finally:
            mount.close()


if __name__ == "__main__":
    main()
