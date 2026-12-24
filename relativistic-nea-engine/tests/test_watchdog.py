"""Energy watchdog of the IAS15 integrator (blueprint section 4.5)."""
import numpy as np
import pytest

from nea_engine import core

AU_M = core.AU_KM * 1000.0


def _case(engine, start: str, stop: str):
    t0, t1 = engine.tdb_days(start), engine.tdb_days(stop)
    state = engine.horizons_states("99942", np.array([t0]))[0]
    return t0, t1, state, engine.jpl_solution("99942", t0).nongrav


def _end(engine, epsilon, case, **kw):
    t0, t1, state, ng = case
    return engine.propagator(epsilon=epsilon).run(t0, state, [ng], t1, **kw)


def test_quiet_arc_raises_nothing_and_changes_nothing(engine):
    case = _case(engine, "2019-01-01", "2023-01-01")
    plain = _end(engine, 1e-9, case)
    watched = _end(engine, 1e-9, case, watchdog=True)
    assert watched["watchdog_events"] == [] and watched["watchdog_faults"] == 0
    assert watched["steps"] == plain["steps"]
    np.testing.assert_array_equal(watched["final_state"], plain["final_state"])


def test_coarse_tolerance_is_caught_rolled_back_and_repaired(engine):
    case = _case(engine, "2019-01-01", "2023-01-01")
    reference = _end(engine, 1e-12, case)["final_state"][0, :3]
    error = lambda r: np.linalg.norm(r["final_state"][0, :3] - reference) * AU_M
    coarse = _end(engine, 1e-2, case)
    watched = _end(engine, 1e-2, case, watchdog=True)
    events = watched["watchdog_events"]
    assert events and events[0]["type"] == "NUMERICAL_ANOMALY" and events[0]["rolled_back"]
    assert events[0]["error"] > events[0]["limit"]
    assert watched["watchdog_faults"] == 0
    assert error(coarse) > 1000.0 and error(watched) < 1.0


@pytest.mark.parametrize("nbody", [False, True])
def test_no_fault_through_the_2029_flyby(engine, nbody):
    case = _case(engine, "2027-01-01", "2031-01-01")
    watched = _end(engine, 1e-9, case, watchdog=True, nbody=nbody)
    assert watched["watchdog_faults"] == 0
