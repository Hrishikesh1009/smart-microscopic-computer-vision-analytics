#!/usr/bin/env python3
"""Serve the dashboard locally and keep the O-C data current.

    python viz/mission_control_cesium/serve.py --port 8000 --refresh 3600

Listens on 127.0.0.1 only. With --refresh, build_data.py --residuals is re-run
on that period (MPC data are re-downloaded when older than a day).
"""
from __future__ import annotations

import argparse
import functools
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".czml": "application/json"}

    def log_message(self, *args) -> None:
        pass


def refresh(period: float) -> None:
    while True:
        time.sleep(period)
        done = subprocess.run([sys.executable, str(HERE / "build_data.py"), "--residuals"])
        if done.returncode:
            print("warning: residual refresh failed", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--refresh", type=float, default=0.0, help="seconds between O-C updates (0 = off)")
    args = ap.parse_args()
    if args.refresh:
        threading.Thread(target=refresh, args=(max(args.refresh, 600.0),), daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), functools.partial(Handler, directory=str(HERE)))
    print(f"dashboard: http://127.0.0.1:{server.server_port}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
