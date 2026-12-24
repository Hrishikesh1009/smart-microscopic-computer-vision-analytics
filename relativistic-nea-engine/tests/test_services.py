"""Alert bot and telescope control against local stand-ins. Nothing leaves
this machine."""
import json
import socket
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import pytest

import alert_bot_daemon as bot
import telescope_pointing as scope


class Recorder(BaseHTTPRequestHandler):
    calls: list = []
    slewing = [True, False]

    def _reply(self, value=None):
        body = json.dumps({"ErrorNumber": 0, "ErrorMessage": "", "Value": value}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        name = self.path.split("?")[0].rsplit("/", 1)[-1]
        value = {"equatorialsystem": 1, "cansetrightascensionrate": True, "cansetdeclinationrate": True}.get(name)
        if name == "slewing":
            value = Recorder.slewing.pop(0) if Recorder.slewing else False
        self._reply(value)

    def do_PUT(self):
        raw = self.rfile.read(int(self.headers["Content-Length"])).decode()
        data = (json.loads(raw) if self.headers["Content-Type"].startswith("application/json")
                else {k: v[0] for k, v in parse_qs(raw).items()})
        Recorder.calls.append((self.path, data))
        self._reply()

    def do_POST(self):
        self.do_PUT()

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    Recorder.calls, Recorder.slewing = [], [True, False]
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


def test_thresholds():
    sentry = lambda: {"data": [{"des": "A", "fullname": "(A)", "ip": "2e-3", "range": "2050-2060", "ps_cum": "-3"},
                               {"des": "B", "fullname": "(B)", "ip": "1e-6", "range": "2070-2070", "ps_cum": "-8"}]}
    scout = lambda: {"data": [{"objectName": "X1", "rating": 3}, {"objectName": "X2", "rating": None},
                              {"objectName": "X3", "rating": 1}]}
    assert [a["key"] for a in bot.sentry_alerts(1e-3, sentry)] == ["sentry:A"]
    assert [a["key"] for a in bot.scout_alerts(2, scout)] == ["scout:X1"]


def test_only_new_or_doubled_alerts_are_repeated():
    alerts = [{"key": "a", "value": 1e-3}, {"key": "b", "value": 4e-3}, {"key": "c", "value": 1.0}]
    assert [a["key"] for a in bot.fresh(alerts, {"a": 1e-3, "b": 1e-3})] == ["b", "c"]


def test_occultation_alert_only_for_a_shadow_over_the_site(tmp_path):
    event = {"star_source_id": "42", "g_mag": 9.0, "shadow_half_width_km": 0.17, "cross_track_sigma_km": 0.1,
             "observer": {"closest_utc": "2027-01-10T01:00:00.000Z", "miss_km": 0.05, "occulted": True,
                          "speed_km_s": 20.0}}
    far = {**event, "star_source_id": "43", "observer": {**event["observer"], "miss_km": 3.0, "occulted": False}}
    path = tmp_path / "near.json"
    path.write_text(json.dumps({"target": "99942", "observer_site": {"lat_deg": 28.8, "lon_deg": -17.9},
                                "observer_events": [event, far]}))
    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    alerts = bot.occultation_alerts(path, now=now)
    assert len(alerts) == 1 and "Gaia DR4 42" in alerts[0]["text"]


def test_chat_channels_and_state(server, tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "sentry_alerts", lambda p: [{"key": "sentry:A", "value": 2e-3, "text": "A is listed"}])
    monkeypatch.setattr(bot, "scout_alerts", lambda r: [])
    env = {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "7", "TELEGRAM_API_BASE": server,
           "DISCORD_WEBHOOK_URL": server + "/hook"}
    args = bot.parser().parse_args(["--once", "--send", "--state", str(tmp_path / "state.json")])
    assert bot.run_once(args, env) == 1
    paths = [p for p, _ in Recorder.calls]
    assert "/bott/sendMessage" in paths and "/hook" in paths
    assert bot.run_once(args, env) == 0                      # remembered


def test_dry_run_sends_nothing(server, tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "sentry_alerts", lambda p: [{"key": "k", "value": 1.0, "text": "x"}])
    monkeypatch.setattr(bot, "scout_alerts", lambda r: [])
    args = bot.parser().parse_args(["--once", "--state", str(tmp_path / "s.json")])
    bot.run_once(args, {"DISCORD_WEBHOOK_URL": server + "/hook"})
    assert Recorder.calls == [] and not (tmp_path / "s.json").exists()


def test_email_is_delivered():
    received = []
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def smtp():
        conn, _ = listener.accept()
        with conn, conn.makefile("rwb") as f:
            def say(line):
                f.write(line + b"\r\n")
                f.flush()

            say(b"220 test")
            data = False
            for line in f:
                if data:
                    if line == b".\r\n":
                        data = False
                        say(b"250 stored")
                    else:
                        received.append(line)
                    continue
                verb = line[:4].upper()
                if verb == b"DATA":
                    data = True
                    say(b"354 go")
                elif verb == b"QUIT":
                    say(b"221 bye")
                    return
                else:
                    say(b"250 ok")

    thread = threading.Thread(target=smtp, daemon=True)
    thread.start()
    bot.send_email("shadow tonight", {"SMTP_HOST": "127.0.0.1", "SMTP_PORT": str(listener.getsockname()[1]),
                                      "SMTP_STARTTLS": "0", "ALERT_EMAIL_FROM": "bot@example.org",
                                      "ALERT_EMAIL_TO": "me@example.org"})
    thread.join(5)
    listener.close()
    assert b"shadow tonight" in b"".join(received)


ROW = {"ra_date": 30.0, "dec_date": 10.0, "ra_j2000": 29.7, "dec_j2000": 9.9, "ra_rate": 0.15, "dec_rate": -0.02,
       "alt": 45.0, "sun_alt": -30.0, "sun_sep": 120.0}


def test_rate_conventions():
    ra, dec = scope.alpaca_rates(ROW)
    assert ra == pytest.approx(0.15 / 15 * 0.9972695677) and dec == -0.02
    ra_total, _ = scope.indi_rates(ROW)
    assert ra_total == pytest.approx(15.041067 - 0.15)


@pytest.mark.parametrize("change,word", [({"sun_sep": 10.0}, "Sun"), ({"alt": 5.0}, "altitude"),
                                         ({"sun_alt": 20.0}, "Sun is up")])
def test_unsafe_pointing_is_refused(change, word):
    args = scope.parser().parse_args(["--site", "0", "0", "0"])
    assert word in scope.unsafe({**ROW, **change}, args)
    assert scope.unsafe(ROW, args) is None


def test_alpaca_slew_and_rates(server):
    done = scope.Alpaca(server).point(ROW)
    assert done["ra_hours"] == pytest.approx(2.0)
    names = [p.rsplit("/", 1)[-1] for p, _ in Recorder.calls]
    assert names == ["connected", "tracking", "slewtocoordinatesasync", "rightascensionrate", "declinationrate"]
    slew = Recorder.calls[2][1]
    assert float(slew["RightAscension"]) == pytest.approx(2.0) and float(slew["Declination"]) == 10.0


def test_indi_client_against_the_real_simulator():
    """Runs only where the INDI server and telescope simulator are installed."""
    import shutil
    import subprocess
    import time

    if not (shutil.which("indiserver") and shutil.which("indi_simulator_telescope")):
        pytest.skip("indi-bin is not installed")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    proc = subprocess.Popen(["indiserver", "-p", str(port), "indi_simulator_telescope"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.5)
        mount = scope.Indi(f"127.0.0.1:{port}", "Telescope Simulator")
        # Set the site so that the chosen coordinates are above the horizon.
        done = mount.point({**ROW, "ra_date": 120.0, "dec_date": 40.0}, site=(0.0, 45.0, 0.0))
        mount.close()
        assert done["ra_hours"] == pytest.approx(8.0)
        assert done["ra_rate"] == pytest.approx(15.041067 - 0.15)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
