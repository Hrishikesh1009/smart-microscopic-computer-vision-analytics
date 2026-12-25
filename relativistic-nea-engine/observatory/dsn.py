"""Which spacecraft NASA's Deep Space Network is in contact with right now.

This is the feed behind NASA's "DSN Now" page. It reports what the antennas are
doing rather than a prediction, but NASA does not document it as an interface
for other programs, so it may change without notice.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

from . import net

FEED = "https://eyes.nasa.gov/dsn/data/dsn.xml"
NAMES = "https://eyes.nasa.gov/dsn/config.xml"
NOT_SPACECRAFT = {"DSN", "TEST"}


def _positive(text: str | None) -> float | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None          # the feed writes -1 for "not known"


def parse(feed: bytes, names: dict[str, str]) -> dict:
    """One row for each antenna and spacecraft with a signal between them."""
    root = ET.fromstring(feed)
    site, links = "", {}
    for node in root:
        if node.tag == "station":
            site = node.get("friendlyName", "")
        if node.tag != "dish":
            continue
        targets = {t.get("name"): t for t in node.findall("target")}
        for tag, way in (("downSignal", "receiving"), ("upSignal", "sending")):
            for signal in node.findall(tag):
                code, number = signal.get("spacecraft", ""), signal.get("spacecraftID", "")
                if signal.get("active") != "true" or code in NOT_SPACECRAFT or not number.startswith("-"):
                    continue
                target = targets.get(code)
                link = links.setdefault((code, node.get("name")), {
                    "id": f"sc:{int(number)}", "name": names.get(code.lower(), code),
                    "site": site, "dish": node.get("name"), "receiving": False, "sending": False,
                    "rate_bps": None, "range_km": _positive(target.get("downlegRange")) if target is not None else None})
                link[way] = True
                if way == "receiving":
                    link["rate_bps"] = max(filter(None, (link["rate_bps"], _positive(signal.get("dataRate")))),
                                           default=None)
    stamp = root.findtext("timestamp")
    return {"time": int(stamp) / 1000 if stamp else None,
            "links": sorted(links.values(), key=lambda x: (x["name"], x["dish"]))}


def now() -> dict:
    names = {}
    try:
        config = ET.fromstring(net.fetch(NAMES, max_age_h=24 * 7, suffix="xml", timeout=20))
        names = {s.get("name", "").lower(): s.get("friendlyName") or s.get("name")
                 for s in config.iter("spacecraft")}
    except (OSError, ET.ParseError, net.UpstreamError):
        pass                                      # the short codes are still usable
    return parse(net.fetch(FEED, max_age_h=10 / 3600, suffix="xml", timeout=20), names)
