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


# ------------------------------------------------------------------ occultations
def test_chance_of_being_in_the_shadow(observatory):
    from observatory import occult

    assert occult.chance(0.0, 1.0, 1.0) == pytest.approx(0.6827, abs=1e-4)   # within 1 sigma of the centre
    assert occult.chance(0.0, 5.0, 0.0) == 1.0 and occult.chance(6.0, 5.0, 0.0) == 0.0
    assert occult.chance(30.0, 1.0, 1.0) < 1e-12
    assert occult.chance(3.0, 1.0, None) is None
    # one degree of latitude is 111.2 km
    assert occult.ground_distance([0.0, 0.0], [1.0, 2.0], 0.0, 0.0) == pytest.approx(111.2, abs=0.1)


def test_occultation_trajectory_interpolates_jpl(observatory):
    """The path the shadows are computed from, checked between its samples at the 2029 flyby."""
    from observatory import occult

    flyby = 2462240.40704 - observatory.jpl.JD_J2000
    track = live(lambda: occult.trajectory(observatory.bodies.command_for("sb:99942"), flyby - 3.0, flyby + 3.0))
    times = flyby + np.linspace(-0.5, 0.5, 25) + 0.00031
    _, truth = live(lambda: observatory.jpl.vectors_at(observatory.bodies.command_for("sb:99942"), "500@0", times))
    there = observatory.solar.TO_ECLIPTIC @ track(times)[0].T * observatory.jpl.AU_KM
    assert np.linalg.norm(there.T - truth[:, :3], axis=1).max() < 1.0     # km


# -------------------------------------------------------------- newly spotted
def _state(scout, orbit, jd, h=2.0 ** -12):
    before, here, after = scout.two_body(orbit, np.array([jd - h, jd, jd + h]))
    return here, (after - before) / (2 * h)


@pytest.mark.parametrize("ec, qr", [(0.21, 0.75), (0.93, 0.05), (1.4, 0.9)])
def test_elements_survive_a_round_trip_through_a_state(observatory, ec, qr):
    from observatory import scout

    orbit = {"ec": ec, "qr": qr, "om": 250.0, "w": 40.0, "inc": 13.0, "tp": 2461400.5}
    jd = 2461395.0
    back = scout.elements_from_state(*_state(scout, orbit, jd), jd)
    for key, value in orbit.items():
        got = back[key] % 360 if key in ("om", "w") else back[key]
        assert got == pytest.approx(value, abs=1e-4 if key == "tp" else 1e-6), key


def _scout_reply(observatory, impact_in_days):
    """A two-sample Scout answer; the second sample hits `impact_in_days` from the ephemeris time."""
    now = observatory.bodies.now_tdb()
    when = observatory.bodies.iso(now).replace("T", " ")[:19]
    jd = now + observatory.jpl.JD_J2000
    eph = {"data-fields": ["ra", "dec", "re", "vmag", "idx"],
           "eph": [{"time": when, "sigma-pos": "30", "median": {"ra": "10", "dec": "5", "re": "0.02"},
                    "data": [["10", "5", "0.02", "20", 0], ["11", "6", "0.03", "21", 1]]}]}
    base = {"epoch": str(jd), "ec": "0.3", "qr": "0.8", "tp": str(jd + 40), "om": "10", "w": "20", "inc": "3",
            "geoEcc": "20", "dca": "0.0001"}
    rows = [base | {"idx": 0, "tca": str(jd + 5), "impFlag": 0},
            base | {"idx": 1, "tca": str(jd + impact_in_days), "impFlag": 1}]
    fields = list(rows[0])
    return eph, {"fields": fields, "data": [[r[k] for k in fields] for r in rows]}


def test_impacts_that_have_passed_are_not_shown_as_dangers(observatory):
    from observatory import scout

    ahead = scout.build_detail(*_scout_reply(observatory, +3.0))
    assert (ahead["impactors"], ahead["past_impactors"], ahead["cloud"]["impact"]) == (1, 0, [0, 1])
    assert ahead["orbit_impact"] == [1, 0]
    past = scout.build_detail(*_scout_reply(observatory, -3.0))
    assert (past["impactors"], past["past_impactors"], past["cloud"]["impact"]) == (0, 1, [0, 0])
    assert past["orbit_impact"] == [0]


def test_scout_names_are_checked_before_they_reach_the_service(observatory):
    from observatory import scout

    for bad in ("", "a b", "x&orbits=1", "../y", "A" * 20):
        with pytest.raises(KeyError):
            scout.detail(bad)


# ---------------------------------------------------------------------- alerts
@pytest.fixture
def alerts(observatory, tmp_path, monkeypatch):
    from observatory import alerts as module

    monkeypatch.setattr(module, "DIR", tmp_path)
    return module


def test_alert_limits_are_checked_and_kept(alerts):
    assert alerts.load()["settings"] == alerts.DEFAULTS
    assert alerts.change_settings({"approach_ld": 5, "scout_rating": "3"})["scout_rating"] == 3
    assert alerts.load()["settings"]["approach_ld"] == 5.0
    for bad in ({"approach_ld": 500}, {"scout_rating": -1}, {"nonsense": 1}, {"palermo": "nan"}):
        with pytest.raises(ValueError):
            alerts.change_settings(bad)


def test_watch_list_is_limited_and_settings_checked(alerts):
    for n in range(alerts.MAX_WATCHED):
        alerts.watch(f"sb:{n + 1}", {"gmax": 12, "near_km": 500, "lat": 10, "lon": 20})
    with pytest.raises(ValueError):
        alerts.watch("sb:704", {})
    alerts.watch("sb:1", {"gmax": 11})                     # changing one already watched is fine
    alerts.unwatch("sb:1")
    assert [w["id"] for w in alerts.load()["watch"]] == ["sb:2", "sb:3", "sb:4", "sb:5"]
    with pytest.raises(ValueError):
        alerts.watch("sb:704", {"gmax": 25})


def test_only_recent_and_highly_rated_new_objects_alert(alerts, monkeypatch):
    from datetime import datetime, timezone

    def one(name, rating, updated):
        return {"name": name, "rating": rating, "updated": updated, "ld": 0.5, "observations": 4}

    monkeypatch.setattr(alerts.scout, "objects", lambda: [
        one("fresh", 3, "2026-12-24 10:00"), one("faint", 1, "2026-12-24 10:00"),
        one("stale", 4, "2026-12-01 10:00"), one("unrated", None, "2026-12-24 10:00")])
    found = alerts.newly_spotted(alerts.DEFAULTS, datetime(2026, 12, 25, tzinfo=timezone.utc))
    assert [a["scout"] for a in found] == ["fresh"]


def test_impact_list_entries_are_chosen_by_scale(alerts, monkeypatch):
    def row(des, ps, torino):
        return {"des": des, "fullname": f"({des})", "ps_cum": ps, "ts_max": torino, "ip": "1e-4", "range": "2050-2050"}

    monkeypatch.setattr(alerts.jpl, "sentry", lambda: {"data": [row("a", "-1.4", None), row("b", "-4", "0"),
                                                               row("c", "-3", "1")]})
    found = alerts.sentry(alerts.DEFAULTS)
    assert [a["id"] for a in found] == ["sb:a", "sb:c"]
    assert "in 2050" in found[0]["text"]


def test_watched_shadows_alert_only_within_reach_in_time(alerts):
    def event(days, star):
        return {"t": 100.0 + days, "star": star, "g": 10.0,
                "at_site": {"utc": "2000-05-01T00:00:00", "covered": False, "ground_km": 120.0, "chance": 0.02}}

    result = {"name": "704 Interamnia", "near": [event(-3, "past"), event(10, "soon"), event(90, "later")]}
    found = alerts.occultation_events({"id": "sb:704"}, result, 100.0)
    assert [a["key"] for a in found] == ["occ:sb:704:soon:2000-05-01"]
    assert "120 km from your site" in found[0]["text"] and "2%" in found[0]["text"]


def test_alerts_stay_read_and_are_sent_once(alerts, monkeypatch):
    item = {"key": "scout:x", "value": 2.0, "kind": "new object", "text": "x"}
    monkeypatch.setattr(alerts, "newly_spotted", lambda settings: [dict(item)])
    monkeypatch.setattr(alerts, "approaches", lambda settings: [])

    def broken(settings):
        raise OSError("down")

    monkeypatch.setattr(alerts, "sentry", broken)
    first = alerts.check()
    assert first["unread"] == 1 and "impact risk list" in first["problems"][0]
    alerts.mark_read(["scout:x", "never-seen"])
    again = alerts.check()
    assert again["unread"] == 0 and not again["alerts"][0]["new"]

    said = []
    monkeypatch.setattr(alerts.bot, "CHANNELS", {"test": (("TEST_CHANNEL",), lambda text, env: said.append(text))})
    assert alerts.send_new(again["alerts"], env={}) == 0          # nothing set up, nothing remembered
    assert alerts.send_new(again["alerts"], env={"TEST_CHANNEL": "1"}) == 1
    assert alerts.send_new(again["alerts"], env={"TEST_CHANNEL": "1"}) == 0
    assert said == ["x"]
    with pytest.raises(ValueError):
        alerts.test_message()                                     # not started with --send-alerts


def test_changes_need_a_json_request(observatory, alerts):
    server = observatory.server.serve(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def status(path, body, kind="application/json", host=None):
        headers = {"Content-Type": kind} | ({"Host": host} if host else {})
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, data=body, headers=headers), timeout=30) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    try:
        good = json.dumps({"approach_ld": 2}).encode()
        assert status("/api/alerts/settings", good, "text/plain") == 403
        assert status("/api/alerts/settings", good, host="example.com") == 403
        assert status("/api/alerts/settings", b'{"approach_ld": 999}') == 400
        assert status("/api/alerts/settings", b"[1]") == 400
        assert status("/api/alerts/nothing", b"{}") == 404
        assert status("/api/alerts/settings", good) == 200
        assert alerts.load()["settings"]["approach_ld"] == 2.0
    finally:
        server.shutdown()
