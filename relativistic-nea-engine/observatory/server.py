"""The local web server: a small JSON API and the static viewer."""
from __future__ import annotations

import json
import mimetypes
import re
import warnings
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from nea_engine import core, engine, ingest

from . import actions, alerts, bodies, dsn, jobs, net, scout, smallbody, solar, stars
from .worker import jsonable

WEB = Path(__file__).parent / "web"
CSP = ("default-src 'self'; script-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; "
       "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'")
# The DE441 excerpt covers 1990-2100.
T_MIN, T_MAX = -3600.0, 36500.0


def _finite(value: str) -> float:
    x = float(value)
    if not np.isfinite(x):
        raise ValueError("not a finite number")
    return x


def _time(q: dict) -> float:
    t = _finite(q["t"]) if "t" in q else bodies.now_tdb()
    return float(np.clip(t, T_MIN, T_MAX))


def solar_window(q: dict) -> dict:
    t = _time(q)
    t = float(np.clip(t, T_MIN + 210, T_MAX - 210))
    out = solar.positions(t - 200, t + 200, 401)
    return out | {"orbits": solar.orbit_paths(t)}


@lru_cache(maxsize=4)
def shape(name: str) -> dict:
    """A measured shape model, scaled to unit volume-equivalent radius."""
    loaders = {"apophis": ingest.fetch_apophis_shape, "bennu": ingest.fetch_bennu_shape}
    mesh = core.Mesh.load(str(loaders[name]()))
    mesh.scale(1.0 / mesh.equivalent_radius)
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    credit = {"apophis": "DAMIT light-curve model (approximate, tumbling rotator)",
              "bennu": "OSIRIS-REx laser altimeter model"}[name]
    return {"vertices": np.round(vertices, 4).ravel().tolist(), "faces": faces.ravel().tolist(), "credit": credit}


def new_objects() -> dict:
    """Unconfirmed and newly confirmed objects; one service failing does not hide the other."""
    out = {}
    for key, read in (("objects", scout.objects), ("confirmed", scout.confirmed)):
        try:
            out[key] = read()
        except (net.UpstreamError, OSError, ValueError) as e:
            out[key], out[f"{key}_error"] = [], f"not available just now ({type(e).__name__})"
    return out


def command(path: str, body: dict) -> dict:
    """Requests that change something. All but jobs are for this computer only."""
    if path == "/api/job":
        bodies.parse(body["id"])
        params = actions.occultation_options(body.get("options") or {}) if body["kind"] == "occultation" else None
        return {"key": jobs.submit(body["kind"], body["id"], params)}
    if path == "/api/alerts/settings":
        return alerts.change_settings(body)
    if path == "/api/alerts/read":
        alerts.mark_read(list(body["keys"])[:500])
    elif path == "/api/alerts/watch":
        alerts.watch(body["id"], body.get("options") or {})
    elif path == "/api/alerts/unwatch":
        alerts.unwatch(body["id"])
    elif path == "/api/alerts/test":
        return alerts.test_message()
    else:
        raise FileNotFoundError(path)
    return {"ok": True}


def api(path: str, q: dict):
    if path == "/api/scene":
        return solar.scene() | {"textures": {k: v["credit"] for k, v in solar.TEXTURES.items()},
                                "site": actions.DEFAULT_SITE}
    if path == "/api/solar":
        return solar_window(q)
    if path == "/api/search":
        return bodies.search(q.get("q", ""))
    if path == "/api/body":
        return bodies.describe(q["id"], _time(q))
    if path == "/api/path":
        return bodies.path(q["id"], _time(q))
    if path == "/api/track":
        lat = _finite(q["lat"]) if "lat" in q else None
        lon = _finite(q["lon"]) if "lon" in q else None
        unix = _finite(q["unix"]) if "unix" in q else None
        return actions.track(q["id"], lat, lon, _finite(q.get("h", "0")), unix)
    if path == "/api/predict":
        return actions.predict(q["id"], _time(q))
    if path == "/api/anomaly":
        return actions.anomaly(q["id"])
    if path == "/api/upcoming":
        return actions.upcoming()
    if path == "/api/alerts":
        return alerts.check()
    if path == "/api/new":
        return new_objects()
    if path == "/api/newobject":
        return scout.detail(q["name"])
    if path == "/api/contact":
        return dsn.now()
    if path == "/api/sky":
        return stars.sky()
    if path == "/api/neighbourhood":
        return stars.neighbourhood()
    if path == "/api/shape":
        return shape(q["name"])
    if path == "/api/job":
        return jobs.status(q["key"])
    raise FileNotFoundError(path)


class Handler(BaseHTTPRequestHandler):
    server_version = "observatory"

    def log_message(self, fmt, *args):
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def _local(self) -> bool:
        """Refuse requests addressed to any other host name (DNS rebinding)."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost", "[::1]") or self.server.open_to_network

    def _send(self, code: int, body: bytes, kind: str, cache: str = "no-store") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CSP)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, value) -> None:
        text = json.dumps(value, default=jsonable).replace("NaN", "null").replace("-Infinity", "null")
        self._send(code, text.replace("Infinity", "null").encode(), "application/json")

    def _guard(self, work) -> None:
        try:
            work()
        except FileNotFoundError:
            self._json(404, {"error": "not found"})
        except (KeyError, ValueError) as e:
            self._json(400, {"error": str(e.args[0]) if e.args else str(e)})
        except net.UpstreamError as e:
            self._json(502, {"error": str(e)})
        except OSError as e:          # network failures from the data services
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code:
                return self._json(502, {"error": f"the data service answered HTTP {code}"})
            self._json(502, {"error": f"a data service could not be reached ({type(e).__name__})"})
        except Exception as e:        # report, never crash the server
            import traceback

            traceback.print_exc()
            self._json(500, {"error": f"{type(e).__name__}: {e}"[:300]})

    def do_GET(self):
        if not self._local():
            return self._json(403, {"error": "forbidden"})
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}

        def work():
            if url.path.startswith("/api/"):
                with net.record() as seen:
                    out = api(url.path, q)
                if seen:                       # how old the changing data behind this answer is
                    out = out | {"as_of": min(got for got, _ in seen), "old_copy": any(late for _, late in seen)}
                return self._json(200, out)
            m = re.fullmatch(r"/textures/([a-z]+)\.jpg", url.path)
            if m:
                file = solar.texture(m[1])
                return self._send(200, file.read_bytes(), "image/jpeg", "max-age=86400")
            name = "index.html" if url.path == "/" else url.path.lstrip("/")
            file = (WEB / name).resolve()
            if WEB.resolve() not in file.parents or not file.is_file():
                raise FileNotFoundError(name)
            kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            if file.suffix == ".js":
                kind = "text/javascript"
            self._send(200, file.read_bytes(), kind)

        self._guard(work)

    def do_POST(self):
        # A JSON content type cannot be sent cross-site without permission, which
        # this server never grants.
        if not self._local() or not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._json(403, {"error": "forbidden"})

        # other devices may ask for calculations, but not change alerts or send messages
        if self.path != "/api/job" and self.client_address[0] not in ("127.0.0.1", "::1"):
            return self._json(403, {"error": "change this on the computer that runs the app"})

        def work():
            length = min(int(self.headers.get("Content-Length") or 0), 50_000)
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            self._json(200, command(self.path, body))

        self._guard(work)


def serve(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    warnings.filterwarnings("ignore", message=".*dubious year.*")
    engine.ephemeris()           # fail early, and download kernels on first run
    server = ThreadingHTTPServer((host, port), Handler)
    server.open_to_network = host not in ("127.0.0.1", "localhost", "::1")
    return server
