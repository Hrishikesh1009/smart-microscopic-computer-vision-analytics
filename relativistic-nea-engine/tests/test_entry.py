"""Handoff of virtual impactors to the atmospheric entry model."""
import numpy as np
import pytest

from nea_engine import core, entry


def event(engine, angle_deg: float, speed_km_s: float = 12.0) -> dict:
    a = np.radians(angle_deg)
    r = np.array([6478.1, 0.0, 0.0]) / core.AU_KM
    v = np.array([-np.sin(a), np.cos(a), 0.0]) * speed_km_s * 86400.0 / core.AU_KM
    return {"t": engine.tdb_days("2029-04-13"), "r": r, "v": v}


def test_entry_conditions_follow_the_rotating_atmosphere(engine):
    c = entry.conditions([event(engine, 90.0)])[0]
    assert c["speed_m_s"] == pytest.approx(12009, abs=20)        # co-rotation adds at right angles
    assert c["angle_deg"] == pytest.approx(87.7, abs=0.5)
    assert abs(c["lat_deg"]) < 1.0


def test_small_impactor_bursts_and_grazers_are_counted_not_dropped(engine):
    out = entry.hand_off([event(engine, 45.0), event(engine, 0.1)], 7.0, 2700.0, 2e6)
    assert out["impactors"] == 2 and out["simulated"] == 1 and out["grazing_not_simulated"] == 1
    assert out["airburst_fraction"] == 1.0
    assert 20.0 < out["peak_deposition_alt_km"][1] < 45.0
    assert entry.hand_off([], 7.0, 2700.0, 2e6) == {"impactors": 0}


def test_impact_event_is_the_interface_crossing_not_a_point_near_perigee(engine):
    """A clone on a hyperbola with its perigee deep inside the Earth must be
    reported at 100 km altitude, with the speed and angle that orbit has there."""
    mu, rp, v_inf, r0, r_entry = 398600.4418, 2000.0, 6.0, 60000.0, 6478.137
    h = rp * np.sqrt(v_inf ** 2 + 2 * mu / rp)
    speed0 = np.sqrt(v_inf ** 2 + 2 * mu / r0)
    vt = h / r0
    vr = -np.sqrt(speed0 ** 2 - vt ** 2)                  # inbound, well outside the Earth
    t0 = engine.tdb_days("2029-04-13")
    earth_r, earth_v = (np.asarray(x) for x in engine.ephemeris().state(399, t0)[:2])
    per_day = 86400.0 / core.AU_KM
    state = np.concatenate([earth_r + np.array([r0, 0, 0]) / core.AU_KM,
                            earth_v + np.array([vr, vt, 0]) * per_day])
    res = engine.propagator().run(t0, state, [core.NonGrav(0.0, 0.0, 0.0)], t0 + 0.5, ca_limit_au=0.002)
    assert len(res["impacts"]) == 1
    r = np.asarray(res["impacts"][0]["r"]) * core.AU_KM
    v = np.asarray(res["impacts"][0]["v"]) / per_day
    assert np.linalg.norm(r) == pytest.approx(r_entry, abs=1.0)
    speed = np.linalg.norm(v)
    assert speed == pytest.approx(np.sqrt(v_inf ** 2 + 2 * mu / r_entry), abs=0.02)
    angle = np.degrees(np.arcsin(-v @ r / (speed * np.linalg.norm(r))))
    assert angle == pytest.approx(np.degrees(np.arccos(h / (r_entry * speed))), abs=0.5)
