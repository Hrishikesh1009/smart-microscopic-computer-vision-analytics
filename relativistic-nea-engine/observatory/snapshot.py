"""Save a read-only copy of the observatory that any static web host can serve.

Start the app, then:

    python observatory/snapshot.py OUTPUT_DIR [--server http://127.0.0.1:8000]

The copy holds a fixed set of bodies at today's date and at Apophis's 2029 pass,
observed from Greenwich. Nothing in it is computed after it is saved.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

WEB = Path(__file__).parent / "web"
J2000_UNIX, TDB_MINUS_UTC = 10957.5 * 86400, 69.184
QUICK = [("planet:399", "Earth"), ("moon:301", "Moon"), ("planet:499", "Mars"), ("planet:599", "Jupiter"),
         ("planet:699", "Saturn"), ("sb:99942", "Apophis"), ("sb:1P", "Halley"), ("sc:-31", "Voyager 1"),
         ("sc:-170", "Webb"), ("star:hip32349", "Sirius"), ("star:hip70890", "Proxima"), ("exo:TRAPPIST-1", "TRAPPIST-1")]
ABOUT = ("A 3-D viewer of the Solar System, nearby stars and an exoplanet system, saved from the Observatory app. "
         "Pick a body to see its properties, position in the sky and predictions, and for an asteroid an orbit "
         "anomaly check. A dark space view with a side panel, like a planetarium or orrery.")


class Snapshot:
    def __init__(self, server: str, out: Path):
        self.server, self.out = server.rstrip("/"), out
        self.entries: dict = {}
        self.jobs: dict = {}
        self.files: dict = {}           # one per body, so a visitor loads only what is opened
        (out / "data").mkdir(parents=True)
        (out / "textures").mkdir()

    def request(self, path: str, body: dict | None = None) -> bytes:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.server + path, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.read()

    def keep(self, name: str, record: str, content: bytes) -> dict:
        """File one answer (already JSON) and say where it went."""
        name = re.sub(r"[^A-Za-z0-9._-]", "_", name) + ".json"
        self.files.setdefault(name, {})[record] = content.decode()
        return {"file": name, "record": record}

    def flush(self) -> None:
        for name, records in self.files.items():
            lines = ",\n".join(f"{json.dumps(key)}: {value}" for key, value in records.items())
            (self.out / "data" / name).write_text("{\n" + lines + "\n}\n")

    def save(self, path: str, key: str, t: float, params: dict) -> dict:
        """Save one answer, or the server's reason for refusing, under path/key at time t."""
        try:
            content = self.request(f"/api/{path}?{urllib.parse.urlencode(params)}")
        except urllib.error.HTTPError as e:
            if e.code != 400:                 # a refusal is part of the app; an outage is not
                raise
            content = e.read()
        times = self.entries.setdefault(path, {}).setdefault(key, [])
        record = f"{path}_{len(times)}"
        times.append({"t": t} | self.keep(key or record, record, content))
        return json.loads(content)

    def job(self, kind: str, ident: str) -> None:
        key = json.loads(self.request("/api/job", {"kind": kind, "id": ident}))["key"]
        while True:
            state = json.loads(self.request(f"/api/job?key={key}"))
            if state["status"] == "done":
                result = json.dumps(state["result"]).encode()
                self.jobs[f"{kind}|{ident}"] = self.keep(f"job_{kind}_{ident}", "result", result)
                return
            if state["status"] == "error":
                raise RuntimeError(f"{kind} {ident}: {state['message']}")
            time.sleep(1)


def flyby(predict: dict) -> dict:
    """The close 2029 pass, as the Predict tab's own table describes it."""
    for section in predict["sections"]:
        for row in section["rows"]:
            for cell in row:
                if isinstance(cell, dict) and cell.get("near") == "planet:399" and cell.get("km", 1e9) < 5e4:
                    return {"label": "Apophis passes Earth, 2029", "id": "sb:99942",
                            "t": cell["t"], "near": cell["near"], "km": cell["km"]}
    raise RuntimeError("the 2029 approach is not in the Apophis predictions")


def build(server: str, out: Path) -> None:
    snap = Snapshot(server, out)
    now = (time.time() + TDB_MINUS_UTC - J2000_UNIX) / 86400
    unix = lambda t: round(t * 86400 + J2000_UNIX - TDB_MINUS_UTC)

    moment = flyby(snap.save("predict", "sb:99942", now, {"id": "sb:99942", "t": now}))
    centres = [now, now + 360, now + 720]          # overlapping 400-day windows
    for t in centres:
        snap.save("solar", "", t, {"t": t})

    scene = snap.save("scene", "", now, {})
    for name in ("sky", "neighbourhood", "upcoming"):
        snap.save(name, "", now, {})
    snap.save("shape", "apophis", now, {"name": "apophis"})

    ids = list(scene["bodies"]) + [i for i, _ in QUICK if i not in scene["bodies"]]
    names = {}
    for ident in ids:
        print(f"  {ident}", flush=True)
        times = [now, moment["t"]] if ident in ("sb:99942", "planet:399") else [now]
        for t in times:
            info = snap.save("body", ident, t, {"id": ident, "t": t})
            snap.save("track", ident, t, {"id": ident, "unix": unix(t)})
        names[ident] = {"name": info["name"], "kind": info["kind"]}
        if ident != "sb:99942":
            snap.save("predict", ident, now, {"id": ident, "t": now})
        snap.save("anomaly", ident, now, {"id": ident})
        if ident.split(":")[0] in ("moon", "sb", "sc"):
            for t in (now, moment["t"]):
                snap.save("path", ident, t, {"id": ident, "t": t})

    for tab in ("predict", "anomaly"):
        entry = snap.entries[tab]["sb:99942"][0]
        answer = json.loads(snap.files[entry["file"]][entry["record"]])
        for job in answer.get("jobs", []):
            print(f"  computing {job['kind']} for Apophis", flush=True)
            snap.job(job["kind"], "sb:99942")

    for name in scene["textures"]:
        (out / "textures" / f"{name}.jpg").write_bytes(snap.request(f"/textures/{name}.jpg"))

    index = {"captured": time.strftime("%d %b %Y", time.gmtime()), "start": now,
             "range": [now - 170, centres[-1] + 180], "moments": [moment], "names": names,
             "quickPicks": QUICK, "entries": snap.entries, "jobs": snap.jobs}
    snap.flush()
    (out / "data" / "index.json").write_text(json.dumps(index))

    for name in ("style.css", "app.js", "scene.js", "charts.js"):
        shutil.copy(WEB / name, out / name)
    shutil.copy(WEB / "source.snapshot.js", out / "source.js")
    page = (WEB / "index.html").read_text()
    page = page.replace(", viewport-fit=cover", "")
    page = page.replace("</title>", f'</title>\n<meta name="claude:search" content="{ABOUT}">', 1)
    (out / "index.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="a directory that does not exist yet")
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    build(args.server, args.out)
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    print(f"Saved {size / 1e6:.1f} MB to {args.out}")
