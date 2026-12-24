"""Phase 1 ingestion daemon: refresh every feed on its own cadence.

    python -m nea_engine.daemon --once
    python -m nea_engine.daemon --targets 99942 101955 --interval 3600
"""
from __future__ import annotations

import argparse
import json
import logging
import time

from . import ingest

log = logging.getLogger("nea.daemon")


def refresh(targets: list[str]) -> dict[str, str]:
    """Refresh all feeds; one failure never stops the others."""
    jobs = {
        "kernels": lambda: f"{len(ingest.fetch_kernels())} SPK files",
        "eop": lambda: f"{len(ingest.fetch_eop()['mjd'])} daily EOP records",
        "obscodes": lambda: f"{len(ingest.fetch_obscodes())} observatory codes",
        "debias": lambda: ingest.fetch_debias().name,
        "shape_apophis": lambda: ingest.fetch_apophis_shape().name,
        "shape_bennu": lambda: ingest.fetch_bennu_shape().name,
    }
    for t in targets:
        jobs[f"astrometry_{t}"] = lambda t=t: f"{len(ingest.fetch_observations(t))} MPC observations"
        jobs[f"radar_{t}"] = lambda t=t: f"{ingest.fetch_radar(t)['count']} radar measurements"
        jobs[f"orbit_{t}"] = lambda t=t: "JPL solution " + ingest.fetch_sbdb(t)["orbit"]["orbit_id"]
    status = {}
    for name, job in jobs.items():
        try:
            status[name] = job()
            log.info("%-18s %s", name, status[name])
        except Exception as e:
            status[name] = f"FAILED: {e}"
            log.error("%-18s %s", name, status[name])
    (ingest.DATA / "status.json").write_text(json.dumps({"time": time.time(), "feeds": status}, indent=1))
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="+", default=["99942", "101955"])
    ap.add_argument("--interval", type=float, default=3600.0, help="seconds between passes")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ingest.DATA.mkdir(parents=True, exist_ok=True)
    while True:
        status = refresh(args.targets)
        if args.once:
            raise SystemExit(1 if any(v.startswith("FAILED") for v in status.values()) else 0)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
