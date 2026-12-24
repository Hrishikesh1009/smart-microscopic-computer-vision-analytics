"""Stage 1 weighting and the stage 3 gate of the anomaly engine (blueprint section 8).

The gate is tested on hand-made residuals, so no kernels are needed.
"""
import numpy as np
import pytest

import anomaly_engine as ae
from nea_engine import astrometry, core, weighting

ARCSEC = astrometry.ARCSEC


def test_veres_sigmas():
    s = weighting.veres_sigma
    assert s("G96", "Gaia2", "CCD", 2020.0) == 0.5
    assert s("F51", "Gaia2", "CCD", 2020.0) == 0.2
    assert s("703", "UCAC4", "CCD", 2013.0) == 1.0 and s("703", "Gaia2", "CCD", 2015.0) == 0.8
    assert s("568", "Gaia2", "CCD", 2020.0) == 0.1 and s("568", "USNOB1", "CCD", 2012.0) == 0.5
    assert s("XXX", "Gaia2", "CCD", 2020.0) == 1.0 and s("XXX", None, "CCD", 2020.0) == 1.5
    assert s("XXX", None, "PHO", 1900.0) == 5.0


def test_note_flags_downweight_and_are_case_sensitive():
    assert weighting.flag_inflation("") == 1.0
    assert weighting.flag_inflation("t p F K") == 1.0      # other codes, lower-case t and p included
    assert weighting.flag_inflation("T") == 3.0
    assert weighting.flag_inflation("P f") == 5.0
    assert weighting.night_inflation(3) == 1.0
    assert weighting.night_inflation(16) == 2.0


def _fit(rows):
    """rows: (station, day, dra_arcsec, ddec_arcsec, used)."""
    obs = astrometry.ObservationSet()
    for station, day, _, _, _ in rows:
        o = core.Observation()
        o.type, o.t = 0, float(day)
        o.sigma1 = o.sigma2 = 0.5 * ARCSEC
        obs.obs.append(o)
        obs.kind.append("optical")
        obs.station.append(station)
        obs.iso.append(f"2021-01-{int(day):02d}T00:00:00Z")
        obs.flag.append("")
    result = {"residual1": np.array([r[2] for r in rows]) * ARCSEC,
              "residual2": np.array([r[3] for r in rows]) * ARCSEC,
              "used": [r[4] for r in rows]}
    return ae.Fit(result, obs, 0.0, None, None, None)


def _rates(fit, ra_rate=0.05):
    return np.tile([ra_rate, 0.0], (len(fit.obs), 1))  # arcsec/s, due east


QUIET = [(s, d, 0.05, -0.03, True) for s in ("B", "C") for d in (4, 5, 6) for _ in range(4)]


def test_lone_along_track_offset_is_a_clock_fault():
    fit = _fit([("A", 5, -2.0, 0.0, True)] * 4 + QUIET)
    routing = ae.route(fit, _rates(fit))
    assert set(routing.tier[:4]) == {ae.QUARANTINED} and not routing.quarantine[4:].any()
    event = routing.events[0]
    assert event["cause"] == "along-track clock offset"
    assert event["clock_error_s"] == pytest.approx(40.0)


def test_lone_cross_track_offset_is_a_station_fault():
    fit = _fit([("A", 5, 0.0, 2.0, True)] * 4 + QUIET)
    routing = ae.route(fit, _rates(fit))
    assert routing.quarantine[:4].all()
    assert routing.events[0]["cause"] == "single-station offset"


def test_deviation_shared_by_two_stations_is_escalated_not_removed():
    rows = [("A", 5, 1.5, 1.0, True)] * 4 + [("D", 6, 1.4, 1.1, True)] * 4 + QUIET
    fit = _fit(rows)
    routing = ae.route(fit, _rates(fit))
    assert set(routing.tier[:8]) == {ae.ESCALATED} and not routing.quarantine.any()


def test_offset_with_nothing_to_compare_is_left_to_the_chi_square_test():
    fit = _fit([("A", 20, 0.0, 2.0, True)] * 4 + QUIET)
    routing = ae.route(fit, _rates(fit))
    assert not routing.quarantine.any() and routing.events == []


def test_wobble_search_ignores_station_offsets_and_finds_a_period():
    rng = np.random.default_rng(1)
    rows = []
    for night in range(200):
        for station, bias in (("A", 0.3), ("B", -0.3)):
            t = night + rng.uniform(0.0, 0.3) + (0.5 if station == "B" else 0.0)
            signal = 0.15 * np.sin(2 * np.pi * t / 4.2)
            rows.append((station, t, bias + signal + rng.normal(0, 0.05), rng.normal(0, 0.05), True))
    fit = _fit([(s, 1, a, b, u) for s, _, a, b, u in rows])
    for o, (_, t, _, _, _), k in zip(fit.obs.obs, rows, range(len(rows))):
        o.t = float(t)
        fit.obs.iso[k] = f"night{int(t):04d}"
    routing = ae.Routing(np.array([ae.NOMINAL] * len(rows), dtype=object), np.zeros(len(rows), bool))
    found = ae.wobble_search(fit, routing)
    assert found["detected"] and found["period_d"] == pytest.approx(4.2, abs=0.05)
    assert found["amplitude_mas"] == pytest.approx(150.0, rel=0.1)
