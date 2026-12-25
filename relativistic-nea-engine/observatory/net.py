"""Cached access to the public data services. A stale copy is used when a
service is unreachable, and the age of the data is kept by the file time.
Requests can note what they read, so the page can say how old it is."""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import threading
import time
from collections import defaultdict
from pathlib import Path

from nea_engine import ingest

CACHE = ingest.DATA / "observatory"
_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
RETRY_AFTER_S = 300             # after a failed refresh, serve the saved copy this long
_failed: dict[str, float] = {}
_seen: contextvars.ContextVar[list | None] = contextvars.ContextVar("seen", default=None)


@contextlib.contextmanager
def record():
    """Collect (download time, is it overdue) for the changing data read inside the block."""
    seen: list[tuple[float, bool]] = []
    token = _seen.set(seen)
    try:
        yield seen
    finally:
        _seen.reset(token)


class UpstreamError(RuntimeError):
    """A data service refused the request or returned nothing usable."""


def fetch(url: str, params: dict | None = None, *, max_age_h: float | None = 24.0, method: str = "GET",
          data: dict | None = None, suffix: str = "json", timeout: float = 120.0, check=None) -> bytes:
    key = hashlib.sha1(json.dumps([method, url, params, data], sort_keys=True).encode()).hexdigest()

    name = f"observatory/{suffix}/{key}.{suffix}"

    def produce() -> bytes:
        if (ingest.DATA / name).exists() and time.time() - _failed.get(key, 0) < RETRY_AFTER_S:
            raise UpstreamError("this data service failed a moment ago")
        try:
            r = ingest.request(method, url, params=params, data=data, timeout=timeout, retries=3)
            if check:
                check(r.content)        # never cache an error message as if it were data
        except Exception:
            _failed[key] = time.time()
            raise
        _failed.pop(key, None)
        return r.content

    with _locks[key]:
        path: Path = ingest.cached(name, produce, max_age_h)
        seen = _seen.get()
        if seen is not None and max_age_h is not None and max_age_h <= 24:     # not the fixed catalogues
            got = path.stat().st_mtime
            seen.append((got, time.time() - got > max_age_h * 3600 + 5))
        return path.read_bytes()


def get_json(url: str, params: dict | None = None, **kw) -> dict:
    return json.loads(fetch(url, params, **kw))
