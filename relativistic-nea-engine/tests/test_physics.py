"""Shapes, thermal model, spin, atmospheric entry, B-plane, surrogate and
synthetic observations. None of these need downloaded data."""
import os
import subprocess
import sys

import numpy as np
import pytest

from nea_engine import core, spin

from conftest import ROOT


def sphere():
    return core.Mesh.ellipsoid(0.17, 0.17, 0.17, 3)


def test_ellipsoid_volume_and_inertia():
    a, b, c = 0.3, 0.2, 0.15
    mesh = core.Mesh.ellipsoid(a, b, c, 4)
    assert mesh.volume == pytest.approx(4 / 3 * np.pi * a * b * c, rel=0.01)
    inertia = np.asarray(mesh.inertia()).reshape(3, 3)
    expected = mesh.volume / 5 * np.array([b * b + c * c, a * a + c * c, a * a + b * b])
    assert np.diag(inertia) == pytest.approx(expected, rel=0.02)


def thermal_config():
    cfg = core.ThermalConfig()
    cfg.n_time, cfg.n_depth, cfg.self_heating = 60, 20, False
    cfg.thermal_inertia, cfg.period_s, cfg.bond_albedo, cfg.emissivity = 300.0, 36000.0, 0.1, 0.9
    return cfg


def test_thermal_solution_conserves_energy():
    out = core.solve_thermal(sphere(), thermal_config(), 1.0, np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))
    assert abs(out["energy_balance"]) < 0.01
    assert 100 < out["surface_T"].min() and out["surface_T"].max() < 400


def test_recoil_of_a_prograde_sphere_drives_it_outward():
    """Afternoon side hotter: thrust along the orbital motion (Sun at +x, spin
    +z, orbital velocity +y for a prograde spinner)."""
    out = core.solve_thermal(sphere(), thermal_config(), 1.0, np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))
    force = np.asarray(out["mean_force"])
    assert force[0] < 0 and force[1] < 0
    retro = core.solve_thermal(sphere(), thermal_config(), 1.0, np.array([1.0, 0, 0]), np.array([0, 0, -1.0]))
    assert retro["mean_force"][1] > 0
    # The body is at -x from the Sun (Sun direction +x); moving counter-clockwise
    # about it, its velocity is -y, so the prograde spinner is pushed forward.


def test_cuda_emulation_matches_the_cpu_solver():
    """The CUDA kernels compiled for the host must reproduce the CPU path."""
    code = """
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from nea_engine import core
mesh = core.Mesh.ellipsoid(0.17, 0.15, 0.13, 2)
c = core.ThermalConfig(); c.n_time, c.n_depth, c.self_heating = 60, 15, False
sun, pole = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
ref = core.solve_thermal(mesh, c, 1.0, sun, pole)
emu = core.solve_thermal_cuda(core.facet_flux(mesh, c, 1.0, sun, pole), c, ref["rotations"])
print(float(np.abs(emu - ref["surface_T"]).max()))
"""
    env = {**os.environ, "NEA_CORE_MODULE": "_core_emu"}
    if not list((ROOT / "python/nea_engine").glob("_core_emu*")):
        pytest.skip("build with -DNEA_CUDA_EMULATE=ON to run this check")
    out = subprocess.run([sys.executable, "-c", code, str(ROOT / "python")], env=env, capture_output=True, text=True,
                         check=True)
    assert float(out.stdout.split()[-1]) < 1e-9


def test_torque_free_tumbling_conserves_momentum_and_energy():
    model = spin.APOPHIS_TUMBLER
    t0, q0, w0, _ = spin.initial_state(model)
    res = spin.free_spin(model, q0, w0, t0, t0 + 100.0)
    momentum = np.asarray(res["L"])
    assert np.ptp(np.linalg.norm(momentum, axis=1)) / np.linalg.norm(momentum[0]) < 1e-8
    assert np.ptp(res["energy"]) / res["energy"][0] < 1e-8
    assert np.allclose(momentum, momentum[0], rtol=0, atol=1e-6 * np.linalg.norm(momentum[0]))
    p_phi, _ = spin.mean_periods(model, res["w"], res["t"])
    assert p_phi == pytest.approx(model.p_phi_h, rel=0.002)


def test_chelyabinsk_entry_and_blast():
    c = core.EntryConfig()
    c.diameter_m, c.density, c.velocity, c.angle_deg, c.strength_Pa = 19.8, 3300.0, 19160.0, 18.3, 4.0e6
    out = core.simulate_entry(c, 0)
    assert 0.4 < out["entry_energy_Mt"] < 0.65            # observed 0.44 to 0.59
    peak = out["h"][np.argmax(out["dEdh"])]
    assert 25_000 < peak < 36_000                          # observed about 29.7 km


def test_overpressure_falls_with_distance_and_radius_inverts_it():
    near, far = core.overpressure(0.5, 30_000.0, 5_000.0), core.overpressure(0.5, 30_000.0, 80_000.0)
    assert near > far > 0
    radius = core.overpressure_radius(0.5, 30_000.0, 1_000.0)
    assert core.overpressure(0.5, 30_000.0, radius) == pytest.approx(1_000.0, rel=0.02)


def test_ground_impact_blast_uses_the_surface_burst_fit():
    # Collins et al. (2005): 1 kPa at about 5.8 km for 1 kt, scaling as energy^(1/3).
    assert core.overpressure_radius(1.0, 0.0, 1_000.0) == pytest.approx(58_000.0, rel=0.02)
    assert core.overpressure(1.0, 0.0, 20_000.0) == core.overpressure_collins(1.0, 0.0, 20_000.0)


def test_opik_plane_of_a_straight_line_encounter():
    """With no gravity bending to speak of, |b| is the miss distance."""
    r = np.array([1e-3, 2e-4, 0.0])
    v = np.array([0.0, 0.0, 0.05])                        # perpendicular to r
    out = core.opik_bplane(r, v, np.array([0.0, 0.0172, 0.0]))
    b = np.hypot(out["xi"], out["zeta"])
    assert b == pytest.approx(np.linalg.norm(r), rel=0.01)


def test_surrogate_gradient_matches_finite_differences():
    import pinn_thermal_surrogate as pinn

    rng = np.random.default_rng(0)
    net = pinn.Surrogate(layers=(3, 6, 6, 4))
    x = np.stack([rng.uniform(-1.5, 1.5, 20), rng.uniform(*pinn.LOG_THETA, 20)], axis=1)
    target = rng.normal(size=(20, 4))
    f = pinn.features(x)

    def loss(p):
        return np.sum((net.forward(p, f)[-1] - target) ** 2)

    acts = net.forward(net.params, f)
    grad = net.backward(net.params, acts, 2 * (acts[-1] - target))
    for i in rng.choice(len(net.params), 12, replace=False):
        step = np.zeros_like(net.params)
        step[i] = 1e-6
        numeric = (loss(net.params + step) - loss(net.params - step)) / 2e-6
        assert grad[i] == pytest.approx(numeric, rel=1e-4, abs=1e-7)


def test_radar_bandwidth_of_a_spinning_sphere():
    import synthetic_obs_gen as syn

    mesh = sphere()
    period = 10 * 3600.0
    freq = 8.56e9
    _, _, f_edges = syn.delay_doppler(mesh, np.eye(3), np.array([0, 0, 2 * np.pi / period]), np.array([1.0, 0, 0]),
                                      freq_hz=freq, doppler_res_hz=0.02, subfacets=3, noise=0.0)
    half = 2 * freq / 299792458.0 * (2 * np.pi / period) * 170.0       # limb speed
    assert f_edges[-1] == pytest.approx(1.15 * half, abs=0.06)


def test_lightcurve_of_a_sphere_fades_with_phase():
    import synthetic_obs_gen as syn

    mesh = sphere()
    normals, centroids, areas = syn.mesh_geometry(mesh)
    flux = []
    for alpha in (0.05, 0.6, 1.4):
        sun, obs = np.array([1.0, 0, 0]), np.array([np.cos(alpha), np.sin(alpha), 0])
        idx, mu0, mu = syn.visible(mesh, normals, centroids, sun, obs, True)
        flux.append(np.sum(syn.hapke(mu0[idx], mu[idx], alpha) * areas[idx]))
    assert flux[0] > flux[1] > flux[2] > 0


def test_unscented_update_is_exact_for_a_linear_problem():
    """For a linear measurement the filter must reproduce the Kalman update,
    and it must refuse a gross outlier."""
    import ukf_orbit as ukf

    rng = np.random.default_rng(1)
    h = rng.normal(size=(30, ukf.N))
    truth = rng.normal(size=ukf.N)
    sigma = np.full(30, 0.1)
    z = h @ truth + rng.normal(scale=sigma)
    bad = z.copy()
    bad[3] += 1000.0
    mean, cov, keep = ukf.unscented_update(np.zeros(ukf.N), np.eye(ukf.N), lambda x: h @ x, bad, sigma,
                                           np.zeros(30, bool))
    assert not keep[3] and keep.sum() == 29
    info = np.eye(ukf.N) + h[keep].T @ h[keep] / 0.01
    assert cov == pytest.approx(np.linalg.inv(info), rel=1e-6, abs=1e-12)
    assert mean == pytest.approx(np.linalg.solve(info, h[keep].T @ z[keep] / 0.01), rel=1e-6, abs=1e-9)
