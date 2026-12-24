"""python -m observatory [--port 8000]"""
import argparse
import webbrowser

from .server import serve


def main() -> None:
    ap = argparse.ArgumentParser(description="Track, analyse, predict and check any body, in 3-D.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="keep the default unless others on your network should use it")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    print("Preparing the ephemeris (the first run downloads about 20 MB and takes a minute or so)...", flush=True)
    server = serve(args.host, args.port)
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
