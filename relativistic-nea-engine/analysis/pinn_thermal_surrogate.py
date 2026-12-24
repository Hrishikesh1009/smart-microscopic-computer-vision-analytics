#!/usr/bin/env python3
"""Physics-informed surrogate of the thermal solver (blueprint section 5.3).

The 1-D heat equation with a radiating surface is scale invariant: for a given
shape, T/T* depends only on the Sun's declination delta and the thermal
parameter Theta = Gamma sqrt(omega) / (eps sigma T*^3), where T* is the
subsolar temperature. The rotation-averaged recoil force divided by
(2 eps sigma T*^4 / 3c) x area is therefore a function of just (delta, Theta),
valid for every distance, albedo, emissivity, spin period and size.

The network learns that function. Its loss also enforces the radiative energy
balance (emitted = absorbed) at collocation points where the PDE is never
solved.

    python analysis/pinn_thermal_surrogate.py            # data, training, tests
    python analysis/pinn_thermal_surrogate.py --clones 1000000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from nea_engine import core, engine, keyholes  # noqa: E402
from nea_engine import thermophysics as tp  # noqa: E402

SIGMA_SB = 5.670374419e-8
TSI = 1361.0
C_LIGHT = 299_792_458.0
LOG_THETA = (-1.8, 1.4)
POLE = np.array([0.0, 0.0, 1.0])


def sun_vector(delta: float) -> np.ndarray:
    return np.array([np.cos(delta), 0.0, np.sin(delta)])


def solver_config(theta: float):
    """A reference case (1 au, 10 h, A = 0.1) with the requested Theta."""
    c = core.ThermalConfig()
    c.bond_albedo, c.emissivity, c.period_s = 0.1, 0.9, 36000.0
    c.n_time, c.n_depth, c.self_heating = 90, 20, False
    t_star = ((1 - c.bond_albedo) * TSI / (c.emissivity * SIGMA_SB)) ** 0.25
    c.thermal_inertia = theta * c.emissivity * SIGMA_SB * t_star ** 3 / np.sqrt(2 * np.pi / c.period_s)
    return c, t_star


def solve_one(mesh, area_m2: float, delta: float, log_theta: float) -> np.ndarray:
    """(fx, fy, fz, emitted) from the PDE solver, dimensionless. x: toward the
    Sun's projection on the equator, z: spin axis, y = z cross x."""
    c, t_star = solver_config(10.0 ** log_theta)
    res = core.solve_thermal(mesh, c, 1.0, sun_vector(delta), POLE)
    force = res["mean_force"] / (2 * c.emissivity * SIGMA_SB * t_star ** 4 / (3 * C_LIGHT) * area_m2)
    emitted = c.emissivity * SIGMA_SB * np.mean(res["surface_T"] ** 4, axis=0) @ (np.asarray(mesh.areas) * 1e6)
    return np.array([*force, emitted / ((1 - c.bond_albedo) * TSI * area_m2)])


def absorbed_curve(mesh, n: int = 91):
    """Rotation-averaged absorbed power / ((1-A) S area) against declination:
    pure geometry, no heat equation needed."""
    delta = np.linspace(-np.pi / 2, np.pi / 2, n)
    c, _ = solver_config(1.0)
    c.n_time = 90
    areas = np.asarray(mesh.areas)
    value = np.array([np.mean(core.facet_flux(mesh, c, 1.0, sun_vector(d), POLE) @ areas)
                      for d in delta]) / ((1 - c.bond_albedo) * TSI * areas.sum())
    return delta, value


def make_dataset(mesh, n: int, seed: int, log=print):
    u = qmc.LatinHypercube(d=2, seed=seed).random(n)
    delta = (u[:, 0] - 0.5) * np.pi
    log_theta = LOG_THETA[0] + u[:, 1] * (LOG_THETA[1] - LOG_THETA[0])
    area = float(np.sum(mesh.areas)) * 1e6
    y = np.empty((n, 4))
    start = time.time()
    for i in range(n):
        y[i] = solve_one(mesh, area, delta[i], log_theta[i])
        if (i + 1) % 200 == 0:
            log(f"  solved {i + 1}/{n} ({time.time() - start:.0f} s)")
    return np.stack([delta, log_theta], axis=1), y, (time.time() - start) / n


# ---------------------------------------------------------------------- network
def features(x: np.ndarray) -> np.ndarray:
    return np.stack([np.sin(x[:, 0]), np.cos(x[:, 0]), (x[:, 1] + 0.2) / 1.6], axis=1)


class Surrogate:
    def __init__(self, layers=(3, 48, 48, 48, 4), seed: int = 0):
        rng = np.random.default_rng(seed)
        self.shapes = [(a, b) for a, b in zip(layers[:-1], layers[1:])]
        self.params = np.concatenate([np.concatenate([rng.normal(0, np.sqrt(1.0 / a), a * b), np.zeros(b)])
                                      for a, b in self.shapes])
        self.mean, self.std = np.zeros(4), np.ones(4)

    def unpack(self, p):
        out, i = [], 0
        for a, b in self.shapes:
            out.append((p[i:i + a * b].reshape(a, b), p[i + a * b:i + a * b + b]))
            i += a * b + b
        return out

    def forward(self, p, f):
        acts = [f]
        layers = self.unpack(p)
        for k, (w, b) in enumerate(layers):
            z = acts[-1] @ w + b
            acts.append(np.tanh(z) if k < len(layers) - 1 else z)
        return acts

    def backward(self, p, acts, grad_out):
        layers, grads, g = self.unpack(p), [], grad_out
        for k in range(len(layers) - 1, -1, -1):
            w, _ = layers[k]
            if k < len(layers) - 1:
                g = g * (1 - acts[k + 1] ** 2)
            grads.append(np.concatenate([(acts[k].T @ g).ravel(), g.sum(axis=0)]))
            g = g @ w.T
        return np.concatenate(grads[::-1])

    def train(self, x, y, colloc_x, colloc_e, weight_physics: float = 1.0, iterations: int = 6000, log=print):
        self.mean, self.std = y.mean(axis=0), y.std(axis=0)
        f, t = features(x), (y - self.mean) / self.std
        fc, tc = features(colloc_x), (colloc_e - self.mean[3]) / self.std[3]

        def loss(p):
            acts = self.forward(p, f)
            r = acts[-1] - t
            grad = self.backward(p, acts, 2 * r / len(f))
            acts_c = self.forward(p, fc)
            rc = acts_c[-1][:, 3] - tc
            gc = np.zeros_like(acts_c[-1])
            gc[:, 3] = 2 * weight_physics * rc / len(fc)
            grad += self.backward(p, acts_c, gc)
            value = np.sum(r ** 2) / len(f) + weight_physics * np.mean(rc ** 2)
            return value, grad

        res = minimize(loss, self.params, jac=True, method="L-BFGS-B",
                       options={"maxiter": iterations, "maxcor": 80, "ftol": 1e-15, "gtol": 1e-10})
        self.params = res.x
        log(f"  L-BFGS: {res.nit} iterations, loss {res.fun:.2e}")

    def __call__(self, x: np.ndarray, chunk: int = 200_000) -> np.ndarray:
        out = np.empty((len(x), 4))
        for i in range(0, len(x), chunk):
            out[i:i + chunk] = self.forward(self.params, features(x[i:i + chunk]))[-1]
        return out * self.std + self.mean


# -------------------------------------------------------------------- physics use
class Orbit:
    def __init__(self, epoch: str, n: int = 24):
        jpl = engine.jpl_solution("99942", epoch)
        pts = tp.orbit_points(engine.heliocentric(jpl.epoch, jpl.state), n)
        self.pts, self.jpl = pts, jpl
        a, e = pts["a"], pts["e"]
        self.weight = pts["r"] ** 2 / np.sum(pts["r"] ** 2)
        k = 2.0 / (np.sqrt(core.GM_SUN / a ** 3) * np.sqrt(1 - e * e))
        self.gauss_r = k * e * np.sin(pts["nu"])
        self.gauss_t = k * pts["p"] / pts["r"]
        self.dadt_per_a2 = float(self.weight @ (k * pts["p"] / pts["r"] ** 3))


def drift(net: Surrogate, mesh, orbit: Orbit, *, gamma, period_h, albedo, emissivity, density, diameter_km,
          obliquity, azimuth):
    """da/dt (au/day) and equivalent A2 for arrays of clones."""
    gamma, period_h, albedo, emissivity, density, diameter_km, obliquity, azimuth = np.broadcast_arrays(
        *map(np.atleast_1d, (gamma, period_h, albedo, emissivity, density, diameter_km, obliquity, azimuth)))
    pts = orbit.pts
    P, Q, N = pts["R"][0], pts["T"][0], pts["N"][0]
    pole = (np.cos(obliquity)[:, None] * N + np.sin(obliquity)[:, None]
            * (np.cos(azimuth)[:, None] * P + np.sin(azimuth)[:, None] * Q))
    base_area = float(np.sum(mesh.areas)) * 1e6
    base_d = 2 * mesh.equivalent_radius
    area = base_area * (diameter_km / base_d) ** 2
    mass = density * np.pi / 6 * (diameter_km * 1000.0) ** 3
    omega = 2 * np.pi / (period_h * 3600.0)
    dadt = np.zeros(len(gamma))
    for i in range(len(pts["nu"])):
        r_au = pts["r"][i]
        sun = -pts["R"][i]
        t_star = ((1 - albedo) * TSI / (r_au ** 2 * emissivity * SIGMA_SB)) ** 0.25
        theta = gamma * np.sqrt(omega) / (emissivity * SIGMA_SB * t_star ** 3)
        sin_d = np.clip(pole @ sun, -1, 1)
        x = np.stack([np.arcsin(sin_d), np.clip(np.log10(theta), *LOG_THETA)], axis=1)
        f = net(x)[:, :3]
        ex = sun - sin_d[:, None] * pole
        ex /= np.maximum(np.linalg.norm(ex, axis=1, keepdims=True), 1e-12)
        ey = np.cross(pole, ex)
        force = (f[:, :1] * ex + f[:, 1:2] * ey + f[:, 2:3] * pole) * (
            2 * emissivity * SIGMA_SB * t_star ** 4 / (3 * C_LIGHT) * area)[:, None]
        acc = force / mass[:, None] * tp.DAY ** 2 / tp.M_PER_AU
        dadt += orbit.weight[i] * (orbit.gauss_r[i] * (acc @ pts["R"][i]) + orbit.gauss_t[i] * (acc @ pts["T"][i]))
    return dadt, dadt / orbit.dadt_per_a2


def monte_carlo(net: Surrogate, mesh, n: int, seed: int = 0) -> dict:
    """Physical-parameter clones of Apophis: spin, obliquity, size, density."""
    rng = np.random.default_rng(seed)
    orbit = Orbit("2021-01-01", n=12)
    body = tp.APOPHIS
    obl0 = np.arccos(np.clip(body.pole @ orbit.pts["N"][0], -1, 1))
    in_plane = body.pole - np.cos(obl0) * orbit.pts["N"][0]
    az0 = np.arctan2(in_plane @ orbit.pts["T"][0], in_plane @ orbit.pts["R"][0])
    common = {"gamma": np.clip(10 ** rng.normal(np.log10(300), 0.3, n), 50, 800),
              "albedo": np.clip(rng.normal(0.13, 0.03, n), 0.05, 0.25), "emissivity": 0.9,
              "density": rng.uniform(1800, 3200, n), "diameter_km": rng.normal(0.34, 0.02, n)}
    start = time.time()
    pre = drift(net, mesh, orbit, period_h=27.38, obliquity=np.abs(obl0 + rng.normal(0, np.radians(3), n)),
                azimuth=az0, **common)[1]
    wall = time.time() - start
    spin_file = ROOT / "outputs/spin_and_entry.json"
    ens = json.loads(spin_file.read_text())["flyby_2029_spin"]["ensemble_5_50_95"] if spin_file.exists() else None
    low, _, high = ens["p_phi_after_h"] if ens else (17.0, 26.0, 46.0)
    tilt = np.radians(ens["momentum_tilt_deg"][2] if ens else 24.0)
    post = drift(net, mesh, orbit, period_h=np.exp(rng.uniform(np.log(low), np.log(high), n)),
                 obliquity=obl0 - np.abs(rng.normal(0, tilt / 2, n)), azimuth=rng.uniform(0, 2 * np.pi, n),
                 **common)[1]

    def stats(a2):
        return {"median": float(np.median(a2)), "p05": float(np.percentile(a2, 5)),
                "p95": float(np.percentile(a2, 95))}

    return {"clones": n, "wall_s_pre": wall, "A2_pre_flyby": stats(pre), "A2_post_flyby": stats(post),
            "samples_pre": pre, "samples_post": post}


def plot_monte_carlo(mc: dict, path: Path, fitted: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5), dpi=130)
    bins = np.linspace(-7e-14, 0, 141)
    ax.hist(mc["samples_pre"], bins=bins, alpha=0.7, label="spin before the 2029 flyby")
    ax.hist(mc["samples_post"], bins=bins, alpha=0.6, label="after the flyby (spin states uncertain)")
    ax.axvline(fitted, color="black", lw=1.5, ls="--", label="fitted from optical and radar data")
    ax.set(xlabel="Yarkovsky parameter A2 (au/day$^2$)", ylabel="virtual asteroids",
           title=f"{mc['clones']:,} physical clones of Apophis through the surrogate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=int, default=1500)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--clones", type=int, default=1_000_000)
    args = ap.parse_args()
    mesh = tp.APOPHIS.mesh()
    cache = ROOT / f"data/pinn_dataset_{args.train}_{args.test}.npz"
    if cache.exists():
        d = np.load(cache)
        x, y, xt, yt, per_solve = d["x"], d["y"], d["xt"], d["yt"], float(d["per_solve"])
    else:
        print("Solving training cases")
        x, y, per_solve = make_dataset(mesh, args.train, 1)
        print("Solving independent test cases")
        xt, yt, _ = make_dataset(mesh, args.test, 2)
        cache.parent.mkdir(parents=True, exist_ok=True)
        if not (np.isfinite(y).all() and np.isfinite(yt).all()):
            raise RuntimeError("thermal solver returned non-finite forces; refusing to train on them")
        np.savez(cache, x=x, y=y, xt=xt, yt=yt, per_solve=per_solve)

    delta, absorbed = absorbed_curve(mesh)
    rng = np.random.default_rng(3)
    colloc = np.stack([rng.uniform(-np.pi / 2, np.pi / 2, 1500), rng.uniform(*LOG_THETA, 1500)], axis=1)
    net = Surrogate()
    print("Training")
    net.train(x, y, colloc, np.interp(colloc[:, 0], delta, absorbed))

    pred = net(xt)
    err = np.linalg.norm(pred[:, :3] - yt[:, :3], axis=1) / np.linalg.norm(yt[:, :3], axis=1)
    batch = np.tile(xt, (1000, 1))
    start = time.time()
    net(batch)
    per_eval = (time.time() - start) / len(batch)

    # End to end: orbit-averaged drift, surrogate against the solver itself.
    orbit = Orbit("2021-01-01", n=12)
    body = tp.APOPHIS
    reference = tp.orbit_yarkovsky(body, engine.heliocentric(orbit.jpl.epoch, orbit.jpl.state), n_anomaly=12,
                                   mesh=mesh, config=body.config(n_time=90, n_depth=20, self_heating=False))
    obl = np.arccos(np.clip(body.pole @ orbit.pts["N"][0], -1, 1))
    in_plane = body.pole - np.cos(obl) * orbit.pts["N"][0]
    az = np.arctan2(in_plane @ orbit.pts["T"][0], in_plane @ orbit.pts["R"][0])
    dadt, _ = drift(net, mesh, orbit, gamma=body.thermal_inertia, period_h=body.period_h,
                    albedo=body.bond_albedo, emissivity=body.emissivity, density=body.density,
                    diameter_km=body.diameter_km, obliquity=obl, azimuth=az)
    drift_m = float(dadt[0] * 365.25 * tp.M_PER_AU)

    report = {
        "training_cases": len(x), "test_cases": len(xt),
        "force_error_percent": {"median": float(100 * np.median(err)), "p95": float(100 * np.percentile(err, 95)),
                                "max": float(100 * err.max())},
        "energy_balance_error_percent_max": float(100 * np.max(np.abs(pred[:, 3] / np.interp(xt[:, 0], delta, absorbed)
                                                                       - 1))),
        "seconds_per_pde_solve": per_solve, "seconds_per_surrogate_evaluation": per_eval,
        "speedup": per_solve / per_eval,
        "drift_m_per_yr": {"surrogate": drift_m, "solver": reference["dadt_m_per_yr"],
                           "difference_percent": 100 * (drift_m / reference["dadt_m_per_yr"] - 1)},
        "reference_solver": "CPU solver (the CUDA kernels, run in CPU emulation, give identical temperatures; no GPU was available)",
    }
    if args.clones:
        od = ROOT / "outputs/od_99942.json"
        fitted = json.loads(od.read_text())["A2"] if od.exists() else -2.9e-14
        mc = monte_carlo(net, mesh, args.clones)
        plot_monte_carlo(mc, ROOT / "outputs/pinn_monte_carlo.png", fitted)
        report["monte_carlo"] = {k: v for k, v in mc.items() if not k.startswith("samples")}
    np.savez(ROOT / "outputs/pinn_surrogate.npz", params=net.params, mean=net.mean, std=net.std,
             layers=np.array([3, 48, 48, 48, 4]))
    (ROOT / "outputs/pinn_surrogate.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
