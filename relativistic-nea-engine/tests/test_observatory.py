"""The observatory app. Tests marked `live` ask the public data services and are
skipped when those cannot be reached; the rest run from the downloaded kernels."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest


@pytest.fixture(scope="module")
def observatory(engine):
    pytest.importorskip("astropy")
    from observatory import bodies, events, jpl, net, server, solar

    class Module:
        pass

    m = Module()
    m.bodies, m.events, m.jpl, m.net, m.server, m.solar = bodies, events, jpl, net, server, solar
    return m


def live(call):
    import requests

    from observatory import net

    try:
        return call()
    except (requests.ConnectionError, requests.Timeout, net.UpstreamError, OSError) as e:
        pytest.skip(f"data service not reachable: {type(e).__name__}")


def test_pole_of_mars_includes_the_periodic_terms(observatory):
    live(observatory.solar.pck)
    ra, dec = observatory.solar.pole(499, 0.0)
    assert (ra, dec) == pytest.approx((317.681, 52.886), abs=0.002)      # IAU 2015 value at J2000


def test_eclipses_match_the_published_dates(observatory):
    start = (np.datetime64("2026-08-01") - np.datetime64("2000-01-01T12:00")) / np.timedelta64(1, "D")
    found = observatory.events.moon_events(float(start), 2.5)
    names = {observatory.bodies.iso(e["t"])[:10]: e["name"] for e in found if "eclipse" in e["name"].lower()}
    assert "Total solar" in names["2026-08-12"]
    assert "Total solar" in names["2027-08-02"]
    assert "Total lunar" in names["2028-12-31"]


def test_dense_sampling_is_asked_for_only_near_a_planet(observatory):
    solar, bodies = observatory.solar, observatory.bodies
    t = np.linspace(9800.0, 9900.0, 401)                                  # six-hour steps
    earth, _ = solar.heliocentric(399, t)
    offset = (t - 9850.0)[:, None] * np.array([0.0, 600_000.0, 0.0]) + [40_000.0, 0.0, 0.0]
    passing = {"t": t.tolist(), "p": (earth + offset).tolist()}
    windows = bodies.encounters(passing)
    assert windows and min((b - a) / n for a, b, n in windows) < 10 / 1440   # minutes near the closest point
    assert any(a < 9850.0 < b for a, b, _ in windows)
    far = {"t": t.tolist(), "p": (earth * 1.5).tolist()}
    assert bodies.encounters(far) == []


def test_dense_samples_replace_coarse_ones(observatory):
    def seg(times):
        return {"t": list(times), "p": [[x, 0, 0] for x in times], "v": [[1, 0, 0]] * len(times)}

    merged = observatory.bodies._merge(seg([0, 1, 2, 3, 4]), seg([1.5, 1.75, 2.0, 2.25, 2.5]))
    assert merged["t"] == [0, 1, 1.5, 1.75, 2.0, 2.25, 2.5, 3, 4]


def test_server_refuses_other_hosts_and_stray_paths(observatory):
    server = observatory.server.serve(port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def status(path, *, headers=None, data=None):
        request = urllib.request.Request(base + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    try:
        assert status("/") == 200
        assert status("/", headers={"Host": "example.com"}) == 403
        assert status("/..%2fserver.py") == 404
        assert status("/textures/../net.py") == 404
        assert status("/api/body?id=nonsense") == 400
        assert status("/api/job?key=../../x") == 400
        job = json.dumps({"kind": "check", "id": "sb:99942"}).encode()
        assert status("/api/job", data=job, headers={"Content-Type": "text/plain"}) == 403
    finally:
        server.shutdown()


def test_live_flyby_positions_are_accurate(observatory):
    """Apophis passes 38,011 km from the Earth's centre on 13 April 2029."""
    bodies, jpl = observatory.bodies, observatory.jpl
    flyby = 2462240.40704 - jpl.JD_J2000
    path = live(lambda: bodies.path("sb:99942", flyby - 60.0))
    times = flyby + np.linspace(-1.0, 1.0, 41) + 0.00137
    _, truth = live(lambda: jpl.vectors_at(bodies.command_for("sb:99942"), "500@10", times))
    seg = {k: np.array(v) for k, v in path["fine"].items()}
    i = np.searchsorted(seg["t"], times) - 1
    h = seg["t"][i + 1] - seg["t"][i]
    s = (times - seg["t"][i]) / h
    a, b, c, d = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    drawn = (a[:, None] * seg["p"][i] + (b * h * 86400)[:, None] * seg["v"][i]
             + c[:, None] * seg["p"][i + 1] + (d * h * 86400)[:, None] * seg["v"][i + 1])
    assert np.linalg.norm(drawn - truth[:, :3], axis=1).max() < 5.0       # km


def test_jpl_api_requests_take_turns(observatory, monkeypatch):
    """JPL's fair-use policy: one API request at a time."""
    import time

    from nea_engine import ingest

    running, most = [], []

    class Reply:
        status_code = 200

        def raise_for_status(self):
            pass

    def slow(*args, **kw):
        running.append(1)
        most.append(len(running))
        time.sleep(0.05)
        running.pop()
        return Reply()

    monkeypatch.setattr(ingest.requests, "request", slow)
    threads = [threading.Thread(target=ingest.request, args=("GET", ingest.JPL_API[0] + "sbdb.api"))
               for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max(most) == 1


def test_antenna_feed_keeps_only_live_spacecraft_signals():
    from observatory import dsn

    feed = b"""<dsn><station name="gdscc" friendlyName="Goldstone"/>
      <dish name="DSS24">
        <upSignal active="true" spacecraft="JWST" spacecraftID="-170" dataRate="0"/>
        <downSignal active="true" spacecraft="JWST" spacecraftID="-170" dataRate="28000000"/>
        <downSignal active="true" spacecraft="JWST" spacecraftID="-170" dataRate="40000"/>
        <downSignal active="false" spacecraft="MMX" spacecraftID="-239" dataRate="10"/>
        <downSignal active="true" spacecraft="DSN" spacecraftID="-99" dataRate="10"/>
        <target name="JWST" downlegRange="-1"/>
      </dish><timestamp>1798178095000</timestamp></dsn>"""
    out = dsn.parse(feed, {"jwst": "James Webb Space Telescope"})
    assert out["time"] == 1798178095.0
    assert out["links"] == [{"id": "sc:-170", "name": "James Webb Space Telescope", "site": "Goldstone",
                             "dish": "DSS24", "receiving": True, "sending": True, "rate_bps": 28000000.0,
                             "range_km": None}]


def test_saved_copy_is_reported_as_old_and_not_retried_at_once(tmp_path, monkeypatch):
    import os
    import time

    from nea_engine import ingest
    from observatory import net

    calls = []

    def answer(method, url, **kw):
        calls.append(url)
        if len(calls) > 1:
            raise OSError("service down")
        return type("R", (), {"content": b"{}"})()

    monkeypatch.setattr(ingest, "DATA", tmp_path)
    monkeypatch.setattr(ingest, "request", answer)
    url = "https://example.invalid/live"
    with net.record() as seen:
        net.fetch(url, max_age_h=1.0)
    assert [late for _, late in seen] == [False]

    saved = next(tmp_path.rglob("*.json"))
    os.utime(saved, (time.time() - 7200, time.time() - 7200))
    for _ in range(2):
        with net.record() as seen:
            assert net.fetch(url, max_age_h=1.0) == b"{}"
        assert [late for _, late in seen] == [True]
    assert len(calls) == 2          # one download, one failed refresh, then left alone
