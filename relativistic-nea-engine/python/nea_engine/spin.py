"""Tumbling-asteroid spin states and the Earth gravity-gradient torque.

Orientation follows the DAMIT (Kaasalainen 2001) tumbler convention:
    r_ecliptic = Rz(lambda) Ry(90 deg - beta) Rz(phi) Rx(theta) Rz(psi) r_body
with the body z axis along the largest moment of inertia.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import core, engine
from .thermophysics import OBLIQUITY_J2000

DAY = 86400.0


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quaternion(m: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (scalar first)."""
    k = np.array([[m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
                  [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
                  [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
                  [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m[0, 0] + m[1, 1] + m[2, 2]]]) / 3.0
    w, v = np.linalg.eigh(k)
    q = v[:, np.argmax(w)]
    q = np.array([q[3], q[0], q[1], q[2]])
    return q if q[0] >= 0 else -q


def matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclass(frozen=True)
class TumblerModel:
    lon_deg: float        # angular momentum direction, ecliptic
    lat_deg: float
    p_phi_h: float        # precession period
    p_psi_h: float        # rotation period (reported; not used to initialise)
    jd0: float
    phi0_deg: float
    psi0_deg: float
    theta0_deg: float
    i1: float             # I1/I3
    i2: float             # I2/I3


# DAMIT asteroid 2509 = (99942) Apophis, model 6 (2026-06-02), CC BY 4.0.
APOPHIS_TUMBLER = TumblerModel(246.8, -87.2, 27.3743, 262.168, 2456300.555, 133.0, 21.0, 19.9, 0.607, 0.9724)


def euler_angles(model: TumblerModel, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """theta, psi (rad) and the precession rate phi' (rad/s) from body rates."""
    lb = np.atleast_2d(w) * np.array([model.i1, model.i2, 1.0])
    mag = np.linalg.norm(lb, axis=1)
    theta = np.arccos(np.clip(lb[:, 2] / mag, -1, 1))
    psi = np.arctan2(lb[:, 0], lb[:, 1])
    phi_dot = mag * (np.sin(psi) ** 2 / model.i1 + np.cos(psi) ** 2 / model.i2)
    return theta, psi, phi_dot


def _body_rates(model: TumblerModel, momentum: float, theta: float, psi: float) -> np.ndarray:
    lb = momentum * np.array([np.sin(theta) * np.sin(psi), np.sin(theta) * np.cos(psi), np.cos(theta)])
    return lb / np.array([model.i1, model.i2, 1.0])


def free_spin(model: TumblerModel, q0, w0, t0: float, t1: float, dt_s: float = 300.0, store_every: int = 12) -> dict:
    return core.integrate_spin([model.i1, model.i2, 1.0], list(q0), w0, t0, t1, dt_s, store_every,
                               np.empty(0), np.empty(0), np.empty(0), 0.0)


def mean_periods(model: TumblerModel, w_series: np.ndarray, t_days: np.ndarray) -> tuple[float, float]:
    """(P_phi, P_psi) in hours from a torque-free series of body rates."""
    _, psi, phi_dot = euler_angles(model, w_series)
    span = (t_days[-1] - t_days[0]) * DAY
    p_phi = 2 * np.pi / np.trapezoid(phi_dot, t_days * DAY) * span / 3600.0
    dpsi = np.unwrap(psi)
    p_psi = 2 * np.pi * span / abs(dpsi[-1] - dpsi[0]) / 3600.0
    return float(p_phi), float(p_psi)


def initial_state(model: TumblerModel) -> tuple[float, np.ndarray, np.ndarray, float]:
    """(t0 days TDB, quaternion body->ICRF, body rates rad/s, |L|/I3 rad/s).

    |L| is calibrated so the mean precession period equals the published P_phi.
    """
    theta, psi = np.radians(model.theta0_deg), np.radians(model.psi0_deg)
    m = (rx(OBLIQUITY_J2000) @ rz(np.radians(model.lon_deg)) @ ry(np.radians(90.0 - model.lat_deg))
         @ rz(np.radians(model.phi0_deg)) @ rx(theta) @ rz(psi))
    q0 = quaternion(m)
    guess = 2 * np.pi / (model.p_phi_h * 3600.0)
    trial = free_spin(model, q0, _body_rates(model, guess, theta, psi), 0.0, 120.0)
    p_phi, _ = mean_periods(model, trial["w"], trial["t"])
    momentum = guess * p_phi / model.p_phi_h
    return model.jd0 - 2451545.0, q0, _body_rates(model, momentum, theta, psi), float(momentum)


def earth_track(t0: float, t1: float, step_minutes: float = 2.0) -> dict:
    """Apophis relative to the geocentre along JPL's orbit."""
    jpl = engine.jpl_solution("99942", t0)
    prop = engine.propagator()
    times = np.arange(t0, t1 + 1e-9, step_minutes / 1440.0)
    if times[-1] < t1:
        times = np.append(times, t1)
    res = prop.run(t0, jpl.state, [jpl.nongrav], float(times[-1]), outputs=list(times))
    states = res["states"][:, 0, :]
    earth = np.array([np.concatenate(engine.ephemeris().state(399, t)[:2]) for t in times])
    rel = states - earth
    return {"t": times, "r": rel[:, :3], "v": rel[:, 3:], "approaches": res["approaches"]}


def flyby_response(model: TumblerModel, track: dict, q, w, dt_s: float = 30.0, settle_days: float = 40.0) -> dict:
    """Integrate through the encounter with the torque on, then free spin before
    and after to measure the change in periods and angular momentum."""
    t0, t1 = track["t"][0], track["t"][-1]
    res = core.integrate_spin([model.i1, model.i2, 1.0], list(q), w, t0, t1, dt_s, 40,
                              track["t"], track["r"].ravel(), track["v"].ravel(), core.GM_EARTH)
    before = free_spin(model, q, w, t0, t0 + settle_days)
    after = free_spin(model, res["q"][-1], res["w"][-1], t1, t1 + settle_days)
    p0, s0 = mean_periods(model, before["w"], before["t"])
    p1, s1 = mean_periods(model, after["w"], after["t"])
    L0, L1 = before["L"][0], after["L"][0]
    tilt = np.degrees(np.arccos(np.clip(L0 @ L1 / np.linalg.norm(L0) / np.linalg.norm(L1), -1, 1)))
    return {"p_phi_before_h": p0, "p_phi_after_h": p1, "p_psi_before_h": s0, "p_psi_after_h": s1,
            "momentum_change_percent": float(100 * (np.linalg.norm(L1) / np.linalg.norm(L0) - 1)),
            "momentum_tilt_deg": float(tilt), "pole_after_icrf": (L1 / np.linalg.norm(L1)).tolist(),
            "series": res, "q_after": res["q"][-1], "w_after": res["w"][-1]}
