"""Phase 1: live and programmatic data ingestion with on-disk caching.

Every fetcher caches under ``data/`` (override with NEA_DATA_DIR) and can be
refreshed by age. Network failures fall back to a cached copy when one exists.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np
import requests

from . import PROJECT_ROOT

try:
    import fcntl                        # not on native Windows
except ImportError:
    fcntl = None

log = logging.getLogger("nea.ingest")

DATA = Path(os.environ.get("NEA_DATA_DIR", PROJECT_ROOT / "data"))
# JPL asks automated clients for contact details; set NEA_CONTACT to send yours.
_CONTACT = os.environ.get("NEA_CONTACT", "").strip()
UA = {"User-Agent": "relativistic-nea-engine/1.0 (research client" + (f"; {_CONTACT}" if _CONTACT else "") + ")"}

URL = {
    "de441": "https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/de441.bsp",
    "sb441": "https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/asteroids_de441/sb441-n16.bsp",
    "header441": "https://ssd.jpl.nasa.gov/ftp/eph/planets/ascii/de441/header.441",
    "eop_all": ["https://maia.usno.navy.mil/ser7/finals2000A.all",
                "https://datacenter.iers.org/data/9/finals2000A.all"],
    "eop_daily": ["https://maia.usno.navy.mil/ser7/finals2000A.daily",
                  "https://datacenter.iers.org/data/9/finals2000A.daily"],
    "mpc_obs": "https://data.minorplanetcenter.net/api/get-obs",
    "mpc_codes": "https://data.minorplanetcenter.net/api/obscodes",
    "radar": "https://ssd-api.jpl.nasa.gov/sb_radar.api",
    "horizons": "https://ssd.jpl.nasa.gov/api/horizons.api",
    "sbdb": "https://ssd-api.jpl.nasa.gov/sbdb.api",
    "scout": "https://ssd-api.jpl.nasa.gov/scout.api",
    "sentry": "https://ssd-api.jpl.nasa.gov/sentry.api",
    "gaia_tap": "https://gea.esac.esa.int/tap-server/tap/async",
    "debias": "https://ssd.jpl.nasa.gov/ftp/ssd/debias/debias_2018.tgz",
    "damit_apophis": "https://damit.cuni.cz/projects/damit/stored_files/open/130626/shape.txt",
    "bennu_dsk": "https://naif.jpl.nasa.gov/pub/naif/pds/pds4/orex/orex_spice/spice_kernels/dsk/"
                 "bennu_g_12600mm_alt_obj_0000n00000_v021a.bds",
    "blue_marble": "https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-base/"
                   "august/world.200408.3x5400x2700.jpg",
}
JD_J2000 = 2451545.0


# ------------------------------------------------------------------ transport
JPL_API = ("https://ssd-api.jpl.nasa.gov/", "https://ssd.jpl.nasa.gov/api/")
_jpl_lock = threading.Lock()


@contextlib.contextmanager
def _turn(url: str):
    """JPL's fair-use policy allows one API request at a time, so take turns
    across threads and (where file locks exist) across processes."""
    if not url.startswith(JPL_API):
        yield
        return
    with _jpl_lock:
        DATA.mkdir(parents=True, exist_ok=True)
        with open(DATA / ".jpl.lock", "w") as handle:
            if fcntl:
                fcntl.flock(handle, fcntl.LOCK_EX)
            yield


def request(method: str, url: str, *, retries: int = 4, timeout: float = 120.0, **kw) -> requests.Response:
    headers = {**UA, **kw.pop("headers", {})}
    delay = 2.0
    for attempt in range(retries):
        try:
            with _turn(url):
                r = requests.request(method, url, headers=headers, timeout=timeout, **kw)
            if r.status_code < 500:
                r.raise_for_status()
                return r
            err: Exception = requests.HTTPError(f"HTTP {r.status_code} from {url}")
        except (requests.ConnectionError, requests.Timeout) as e:
            err = e
        if attempt == retries - 1:
            raise err
        log.warning("%s; retrying in %.0f s", err, delay)
        time.sleep(delay)
        delay *= 2
    raise RuntimeError("unreachable")


def cached(name: str, produce, max_age_h: float | None = None) -> Path:
    """Return data/<name>, calling produce() -> bytes when missing or stale."""
    path = DATA / name
    fresh = path.exists() and path.stat().st_size > 0 and (
        max_age_h is None or time.time() - path.stat().st_mtime < max_age_h * 3600)
    if fresh:
        return path
    try:
        blob = produce()
    except Exception as e:  # keep working offline from the last good copy
        if path.exists() and path.stat().st_size > 0:
            log.warning("refresh of %s failed (%s); using cached copy", name, e)
            return path
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}-{threading.get_ident()}.part")  # safe if two write at once
    tmp.write_bytes(blob)
    tmp.replace(path)
    return path


def _first(urls: list[str]) -> bytes:
    last: Exception | None = None
    for u in urls:
        try:
            return request("GET", u, retries=2).content
        except Exception as e:
            last = e
    raise RuntimeError(f"all mirrors failed: {urls}") from last


# -------------------------------------------------------------------- kernels
def fetch_kernels(start_year: int = 1990, end_year: int = 2100) -> list[Path]:
    """DE441 and SB441-N16 excerpts, pulled with HTTP range requests."""
    from jplephem.commandline import main as jplephem_main

    out = []
    for key, name in (("de441", "kernels/de441_excerpt.bsp"), ("sb441", "kernels/sb441-n16_excerpt.bsp")):
        path = DATA / name
        if not path.exists() or path.stat().st_size < 1024:
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            for attempt in range(5):
                try:
                    jplephem_main(["excerpt", f"{start_year}/1/1", f"{end_year}/1/1", URL[key], str(part)])
                    part.replace(path)
                    break
                except Exception as e:
                    part.unlink(missing_ok=True)
                    if attempt == 4:
                        raise
                    log.warning("kernel download interrupted (%s); retrying", e)
                    time.sleep(3 * (attempt + 1))
        out.append(path)
    return out


def fetch_header441() -> dict[str, float]:
    text = cached("constants/header.441", lambda: request("GET", URL["header441"]).content).read_text()

    def group(n):
        return text.split(f"GROUP   {n}")[1].split("GROUP")[0].split()[1:]

    return dict(zip(group(1040), (float(v.replace("D", "E")) for v in group(1041))))


# ------------------------------------------------------------------------ EOP
def parse_finals2000a(text: str) -> dict[str, np.ndarray]:
    """Fixed-column finals2000A. Bulletin B values win over Bulletin A."""
    cols = {k: [] for k in ("mjd", "xp", "yp", "dut1", "dX", "dY", "lod", "predicted")}

    def num(s):
        s = s.strip()
        return float(s) if s else None

    for line in text.splitlines():
        if len(line) < 68:
            continue
        mjd, xp, yp, dut1 = num(line[7:15]), num(line[18:27]), num(line[37:46]), num(line[58:68])
        if None in (mjd, xp, yp, dut1):
            continue
        lod = num(line[79:86]) if len(line) >= 86 else None
        dX = num(line[97:106]) if len(line) >= 106 else None
        dY = num(line[116:125]) if len(line) >= 125 else None
        if len(line) >= 165 and num(line[134:144]) is not None:
            xp, yp, dut1 = num(line[134:144]), num(line[144:154]), num(line[154:165])
            if len(line) >= 185 and num(line[165:175]) is not None:
                dX, dY = num(line[165:175]), num(line[175:185])
        for k, v in (("mjd", mjd), ("xp", xp), ("yp", yp), ("dut1", dut1), ("dX", dX or 0.0), ("dY", dY or 0.0),
                     ("lod", lod if lod is not None else np.nan), ("predicted", line[57] == "P")):
            cols[k].append(v)
    if len(cols["mjd"]) < 2:
        raise ValueError("no EOP records parsed")
    return {k: np.asarray(v) for k, v in cols.items()}


def fetch_eop(max_age_h: float = 24.0) -> dict[str, np.ndarray]:
    full = cached("eop/finals2000A.all", lambda: _first(URL["eop_all"]), max_age_h=24 * 7)
    eop = parse_finals2000a(full.read_text())
    try:
        daily = parse_finals2000a(
            cached("eop/finals2000A.daily", lambda: _first(URL["eop_daily"]), max_age_h=max_age_h).read_text())
        keep = eop["mjd"] < daily["mjd"][0]
        eop = {k: np.concatenate([eop[k][keep], daily[k]]) for k in eop}
    except Exception as e:
        log.warning("daily EOP unavailable: %s", e)
    return eop


# ---------------------------------------------------------------- astrometry
def fetch_observations(desig: str, max_age_h: float = 24.0) -> list[dict]:
    def produce():
        r = request("GET", URL["mpc_obs"], json={"desigs": [desig], "output_format": ["ADES_DF"]}, timeout=300)
        return json.dumps(r.json()[0]["ADES_DF"]).encode()

    return json.loads(cached(f"obs/{desig}_ades.json", produce, max_age_h).read_text())


def fetch_obscodes() -> dict[str, dict]:
    def produce():
        return request("GET", URL["mpc_codes"], json={}, timeout=200).content

    return json.loads(cached("obs/obscodes.json", produce, max_age_h=24 * 30).read_text())


def fetch_radar(desig: str, max_age_h: float = 24.0) -> dict:
    def produce():
        return request("GET", URL["radar"], params={"des": desig, "observer": "true", "coords": "true"}).content

    data = json.loads(cached(f"obs/{desig}_radar.json", produce, max_age_h).read_text())
    # With no measurements the API sends its JSON object wrapped in a string.
    return json.loads(data) if isinstance(data, str) else data


def fetch_debias() -> Path:
    import tarfile

    path = DATA / "debias/bias.dat"
    if not path.exists():
        blob = request("GET", URL["debias"], timeout=300).content
        path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            tar.extractall(path.parent, filter="data")
    return path


# ------------------------------------------------------------------------ JPL
def parse_horizons_vectors(text: str) -> tuple[np.ndarray, np.ndarray]:
    if "$$SOE" not in text:
        raise RuntimeError("Horizons returned no ephemeris:\n" + text[-1500:])
    body = text.split("$$SOE")[1].split("$$EOE")[0]
    t, s = [], []
    for row in csv.reader(io.StringIO(body.strip())):
        t.append(float(row[0]) - JD_J2000)
        s.append([float(x) for x in row[2:8]])
    return np.array(t), np.array(s)


def _horizons(command: str, extra: dict, center: str) -> str:
    params = {"format": "text", "COMMAND": f"'{command}'", "EPHEM_TYPE": "VECTORS", "CENTER": f"'{center}'",
              "OUT_UNITS": "'AU-D'", "REF_PLANE": "FRAME", "REF_SYSTEM": "ICRF", "VEC_TABLE": "'2'",
              "CSV_FORMAT": "YES", **extra}
    return request("GET", URL["horizons"], params=params, timeout=180).text


def fetch_horizons(command: str, times: np.ndarray, center: str = "500@0") -> np.ndarray:
    """ICRF states (au, au/day) relative to `center` at TDB times (days from J2000)."""
    times = np.atleast_1d(np.asarray(times, float))
    key = f"horizons/{command.strip(';')}_{center.replace('@', '-')}_{len(times)}_{times[0]:.5f}_{times[-1]:.5f}.npz"
    path = DATA / key
    if path.exists():
        z = np.load(path)
        if np.allclose(z["t"], times, rtol=0, atol=1e-8):
            return z["s"]
    # Horizons returns TLIST rows in ascending time order whatever the request
    # order, so ask for sorted times and restore the caller's order afterwards.
    order = np.argsort(times, kind="stable")
    ordered = times[order]
    out = []
    for i in range(0, len(ordered), 40):
        chunk = ordered[i:i + 40]
        tl = " ".join(f"{t + JD_J2000:.10f}" for t in chunk)
        text = _horizons(command, {"TLIST": f"'{tl}'", "TIME_TYPE": "TDB"}, center)
        got_t, s = parse_horizons_vectors(text)
        if len(s) != len(chunk) or not np.allclose(got_t, chunk, rtol=0, atol=1e-6):
            raise RuntimeError("Horizons rows do not match the requested times")
        out.append(s)
    s = np.empty((len(times), 6))
    s[order] = np.vstack(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, t=times, s=s)
    return s


def fetch_sbdb(desig: str) -> dict:
    def produce():
        return request("GET", URL["sbdb"], params={"sstr": desig, "phys-par": "1", "full-prec": "1", "cov": "mat",
                                                   "ca-data": "1", "ca-body": "Earth"}).content

    return json.loads(cached(f"sbdb/{desig}.json", produce, max_age_h=24 * 7).read_text())


def fetch_scout(params: dict | None = None) -> dict:
    return request("GET", URL["scout"], params=params or {}).json()


def fetch_sentry(desig: str | None = None) -> dict:
    return request("GET", URL["sentry"], params={"des": desig} if desig else {}).json()


# ----------------------------------------------------------------------- Gaia
def gaia_tap(adql: str, *, timeout_s: float = 600.0) -> list[dict]:
    """Run an ADQL query through the Gaia archive's asynchronous queue."""
    r = request("POST", URL["gaia_tap"], data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                                               "PHASE": "RUN", "QUERY": adql}, allow_redirects=False)
    job = r.headers.get("location")
    if not job:
        raise RuntimeError("Gaia TAP did not create a job")
    job = job.replace("http://", "https://")
    start, wait = time.time(), 1.0
    while True:
        phase = request("GET", job + "/phase").text.strip()
        if phase == "COMPLETED":
            break
        if phase in ("ERROR", "ABORTED"):
            raise RuntimeError("Gaia query failed: " + request("GET", job + "/error").text[:800])
        if time.time() - start > timeout_s:
            raise TimeoutError(f"Gaia job still {phase} after {timeout_s:.0f} s")
        time.sleep(wait)
        wait = min(wait * 1.5, 10.0)
    return list(csv.DictReader(io.StringIO(request("GET", job + "/results/result").text)))


# --------------------------------------------------------------------- shapes
def fetch_apophis_shape() -> Path:
    """DAMIT tumbler model (Durech & Kaasalainen database, CC BY 4.0)."""
    return cached("shapes/apophis_damit.txt", lambda: request("GET", URL["damit_apophis"]).content)


def fetch_bennu_shape() -> Path:
    """OSIRIS-REx OLA global shape (12,288 facets) converted from DSK to OBJ."""
    obj = DATA / "shapes/bennu_12k.obj"
    if not obj.exists():
        import spiceypy as sp

        dsk = cached("shapes/bennu_12k.bds", lambda: request("GET", URL["bennu_dsk"], timeout=300).content)
        handle = sp.dasopr(str(dsk))
        try:
            dla = sp.dlabfs(handle)
            nv, nf = sp.dskz02(handle, dla)
            v = sp.dskv02(handle, dla, 1, nv)
            f = sp.dskp02(handle, dla, 1, nf)
        finally:
            sp.dascls(handle)
        with open(obj, "w") as out:
            out.writelines(f"v {a:.9f} {b:.9f} {c:.9f}\n" for a, b, c in v)
            out.writelines(f"f {a} {b} {c}\n" for a, b, c in f)
    return obj


def fetch_blue_marble() -> Path:
    return cached("textures/blue_marble.jpg", lambda: request("GET", URL["blue_marble"], timeout=300).content)
