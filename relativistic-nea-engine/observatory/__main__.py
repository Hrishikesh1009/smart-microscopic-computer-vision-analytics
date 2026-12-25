"""python -m observatory [--port 8000]"""
import argparse
import webbrowser

from . import alerts
from .server import serve


def main() -> None:
    ap = argparse.ArgumentParser(description="Track, analyse, predict and check any body, in 3-D.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="keep the default unless others on your network should use it")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--send-alerts", action="store_true",
                    help="also send new alerts by Telegram, Discord or email, using the environment variables "
                         "listed in observatory/README.md")
    args = ap.parse_args()
    print("Preparing the ephemeris (the first run downloads about 20 MB and takes a minute or so)...", flush=True)
    server = serve(args.host, args.port)
    if args.send_alerts:
        print(f"New alerts will be sent by {', '.join(alerts.start_sender())} while this is running.", flush=True)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Observatory running at {url}   (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
