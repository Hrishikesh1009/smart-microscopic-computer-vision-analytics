"""Cached access to the public data services. A stale copy is used when a
service is unreachable, and the age of the data is kept by the file time."""
from __future__ import annotations

import hashlib
import json
import threading
from collections import defaultdict
from pathlib import Path

from nea_engine import ingest

CACHE = ingest.DATA / "observatory"
_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)


class UpstreamError(RuntimeError):
    """A data service refused the request or returned nothing usable."""


def fetch(url: str, params: dict | None = None, *, max_age_h: float | None = 24.0, method: str = "GET",
          data: dict | None = None, suffix: str = "json", timeout: float = 120.0, check=None) -> bytes:
    key = hashlib.sha1(json.dumps([method, url, params, data], sort_keys=True).encode()).hexdigest()

    def produce() -> bytes:
        r = ingest.request(method, url, params=params, data=data, timeout=timeout, retries=3)
        if check:
            check(r.content)        # never cache an error message as if it were data
        return r.content

    with _locks[key]:
        path: Path = ingest.cached(f"observatory/{suffix}/{key}.{suffix}", produce, max_age_h)
        return path.read_bytes()


def get_json(url: str, params: dict | None = None, **kw) -> dict:
    return json.loads(fetch(url, params, **kw))
