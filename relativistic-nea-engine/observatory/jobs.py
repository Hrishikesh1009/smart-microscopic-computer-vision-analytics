"""Runs heavy work in subprocesses, two at a time, and caches the results."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import time

from . import ROOT, net

KINDS = ("anomaly", "check", "uncertainty")
MAX_AGE_S = 3600           # then recompute from newly downloaded observations
_slots = threading.Semaphore(2)
_lock = threading.Lock()
_jobs: dict[str, dict] = {}


def _path(key: str):
    return net.CACHE / "jobs" / f"{key}.json"


def key_for(kind: str, ident: str) -> str:
    return hashlib.sha1(f"{kind}|{ident}".encode()).hexdigest()[:16]


def submit(kind: str, ident: str) -> str:
    if kind not in KINDS:
        raise KeyError(f"unknown job {kind!r}")
    key = key_for(kind, ident)
    with _lock:
        job = _jobs.get(key)
        if job and job["status"] in ("queued", "running"):
            return key
        out = _path(key)
        if out.exists() and time.time() - out.stat().st_mtime < MAX_AGE_S:
            _jobs[key] = {"status": "done", "progress": 1.0, "message": "done"}
            return key
        _jobs[key] = {"status": "queued", "progress": 0.0, "message": "waiting for a free worker"}
    threading.Thread(target=_run, args=(key, kind, ident), daemon=True).start()
    return key


def _run(key: str, kind: str, ident: str) -> None:
    job = _jobs[key]
    with _slots:
        job.update(status="running", message="starting")
        out = _path(key)
        out.parent.mkdir(parents=True, exist_ok=True)
        log = out.with_suffix(".log")
        with log.open("w") as err:
            proc = subprocess.Popen([sys.executable, "-m", "observatory.worker", kind, ident, str(out)], cwd=ROOT,
                                    stdout=subprocess.PIPE, stderr=err, text=True)
            for line in proc.stdout:
                try:
                    update = json.loads(line)
                    job.update(progress=update["progress"], message=update["message"])
                except (ValueError, KeyError):
                    pass
            proc.wait()
        if proc.returncode == 0 and out.exists():
            job.update(status="done", progress=1.0)
        else:
            lines = [x for x in log.read_text().strip().splitlines() if x.strip()]
            reason = lines[-1].split(": ", 1)[-1] if lines else "the worker stopped"
            job.update(status="error", message=reason[:300])


def status(key: str) -> dict:
    job = _jobs.get(key)
    if not job:
        raise KeyError("no such job")
    out = dict(job)
    if job["status"] == "done":
        out["result"] = json.loads(_path(key).read_text()) | {"computed": _path(key).stat().st_mtime}
    return out
