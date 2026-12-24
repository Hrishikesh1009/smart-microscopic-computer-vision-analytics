"""Line-of-Variations sampling, Opik B-plane mapping and keyhole search.

The LOV direction is the principal axis of the orbit covariance after it has
been mapped to the encounter (position and velocity scaled by their typical
size, so the eigenvector does not depend on units). Because Apophis is now very
well determined, keyholes lie far outside its real uncertainty; the sample is
stretched to reach them and each result records how many sigma away it is.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import core, engine

KM = core.AU_KM
SCALES = np.array([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6, 1e-14])  # au, au/d, au/d^2


@dataclass
class Lov:
    spec: object          # core.LovSpec (direction = 1 sigma)
    ng: object
    prop: object
    sigma_zeta_km: float  # 1-sigma spread along the B-plane zeta axis
    zeta0_km: float
    xi0_km: float
    use_gpu: bool = False

    def run(self, sigmas) -> dict:
        fn = core.propagate_lov_cuda if self.use_gpu else core.propagate_lov
        return fn(self.prop, self.ng, self.spec, np.asarray(sigmas, float))

    def zeta_km(self, result: dict) -> np.ndarray:
        return result["zeta"] * KM


def build_lov(state0: np.ndarray, covariance7: np.ndarray, t_cov: float, ng, *, start: str = "2029-03-01",
              encounter: tuple[str, str] = ("2029-04-01", "2029-05-01"), t_end: str = "2037-01-01",
              later_limit_au: float = 0.05, batch: int = 8, threads: int = 0, use_gpu: bool = False) -> Lov:
    """state0/covariance7 at epoch t_cov (days TDB) -> LOV just before the encounter."""
    prop = engine.propagator()
    t0 = engine.tdb_days(start)
    res = prop.run(t_cov, state0, [ng], t0, outputs=[t0], variational=True)
    state = res["states"][0, 0, :].copy()
    phi = np.eye(7)
    phi[:6, :] = res["partials"][0]
    cov = phi @ covariance7 @ phi.T
    scaled = cov / np.outer(SCALES, SCALES)
    w, v = np.linalg.eigh(scaled)
    direction = v[:, -1] * np.sqrt(max(w[-1], 0.0)) * SCALES  # one sigma

    spec = core.LovSpec()
    spec.epoch, spec.state, spec.direction = t0, state, direction
    spec.encounter_lo, spec.encounter_hi = engine.tdb_days(encounter[0]), engine.tdb_days(encounter[1])
    spec.t_end = engine.tdb_days(t_end)
    spec.later_limit_au, spec.batch, spec.threads = later_limit_au, batch, threads

    lov = Lov(spec, ng, prop, 0.0, 0.0, 0.0, use_gpu)
    # zeta per sigma from a wide symmetric difference (the map is locally linear).
    probe = lov.run([-200.0, 0.0, 200.0])
    z = lov.zeta_km(probe)
    lov.sigma_zeta_km = float((z[2] - z[0]) / 400.0)
    lov.zeta0_km, lov.xi0_km = float(z[1]), float(probe["xi"][1] * KM)
    return lov


def scan(lov: Lov, n: int, half_width_km: float, centre_km: float = 0.0, chunk: int = 4000,
         progress=None) -> dict:
    """n clones spread evenly in zeta offset [centre +/- half_width] from nominal."""
    sig = (centre_km + np.linspace(-half_width_km, half_width_km, n)) / lov.sigma_zeta_km
    parts = []
    for i in range(0, n, chunk):
        parts.append(lov.run(sig[i:i + chunk]))
        if progress:
            progress(min(i + chunk, n), n)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def candidates(result: dict, limit_au: float = 0.01) -> list[int]:
    """Indices of local minima of the later-approach distance."""
    d = np.asarray(result["later_dist"])
    hit = np.asarray(result["impact_later"], bool)
    out = []
    for i in range(1, len(d) - 1):
        if d[i] < limit_au and d[i] <= d[i - 1] and d[i] < d[i + 1]:
            out.append(i)
        elif hit[i] and not hit[i - 1]:
            out.append(i)
    merged: list[int] = []
    for i in sorted(set(out)):
        if merged and i - merged[-1] <= 3:
            if d[i] < d[merged[-1]]:
                merged[-1] = i
        else:
            merged.append(i)
    return merged


def refine(lov: Lov, sigma_lo: float, sigma_hi: float, resolution_km: float = 0.005) -> dict | None:
    """Locate the minimum later distance in [sigma_lo, sigma_hi]; if it is an
    impact, find both keyhole edges to `resolution_km` in zeta."""
    tol = resolution_km / abs(lov.sigma_zeta_km)
    lo, hi = sigma_lo, sigma_hi
    best_s, best = None, None
    for _ in range(40):
        s = np.linspace(lo, hi, 17)
        r = lov.run(s)
        i = int(np.argmin(r["later_dist"]))
        best_s, best = float(s[i]), {k: r[k][i] for k in r}
        if best["impact_later"] or (hi - lo) / 16 <= tol:
            break
        lo, hi = s[max(i - 1, 0)], s[min(i + 1, 16)]
    if best is None:
        return None
    zeta = float(best["zeta"] * KM)
    out = {"sigma": best_s, "zeta_km": zeta, "zeta_offset_km": zeta - lov.zeta0_km,
           "sigmas_from_nominal": abs(best_s), "xi_km": float(best["xi"] * KM),
           "return_utc": engine.utc_iso(float(best["later_t"]), 0) if best["later_dist"] < 1e8 else None,
           "min_distance_km": float(best["later_dist"] * KM), "impact": bool(best["impact_later"]),
           "period_after_2029_yr": float(best["period_post_yr"]), "resolution_m": None, "width_m": None}
    if not best["impact_later"]:
        out["resolution_m"] = float((hi - lo) / 16 * abs(lov.sigma_zeta_km) * 1000)
        return out

    def edge(direction: int) -> float:
        step = tol * 8
        inside = best_s
        outside = best_s + direction * step
        for _ in range(60):
            if not lov.run([outside])["impact_later"][0]:
                break
            inside, step = outside, step * 2
            outside = best_s + direction * step
        while abs(outside - inside) > tol:
            mid = 0.5 * (inside + outside)
            if lov.run([mid])["impact_later"][0]:
                inside = mid
            else:
                outside = mid
        return 0.5 * (inside + outside)

    a, b = edge(-1), edge(+1)
    ends = lov.zeta_km(lov.run([a, b]))
    out["width_m"] = float(abs(ends[1] - ends[0]) * 1000)
    out["resolution_m"] = float(tol * abs(lov.sigma_zeta_km) * 1000)
    out["zeta_edges_km"] = [float(min(ends)), float(max(ends))]
    return out
