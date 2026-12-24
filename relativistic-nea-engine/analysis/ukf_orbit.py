#!/usr/bin/env python3
"""Sequential (unscented Kalman filter) orbit determination, the second
estimator named in Figure 1 of the blueprint, next to weighted least squares.

    python analysis/ukf_orbit.py --target 99942

The filter estimates the state and A2 at a fixed epoch and takes in the
observations one apparition at a time, nearest to the epoch first: each older
season is then only a short extrapolation of what is already known, which keeps
the update close to linear (in date order, the old data that fix A2 arrive
while the orbit is still very uncertain and part of their weight is lost).
Each sigma point is a
complete orbit that is integrated through the apparition's observation times,
so no variational equations or derivatives are used: an independent check on
the least-squares solver. There is no process noise (the dynamics are
deterministic). A second pass starts from the first pass's answer with the
same prior width, which removes the error of the first, very uncertain update.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from nea_engine import astrometry, core, engine  # noqa: E402

N = 7                                            # x, y, z, vx, vy, vz, A2


def sigma_points(mean: np.ndarray, cov: np.ndarray, alpha: float = 0.5, beta: float = 2.0, kappa: float = 0.0):
    """Scaled unscented transform: 2n+1 points and their mean / covariance weights."""
    n = len(mean)
    lam = alpha ** 2 * (n + kappa) - n
    root = np.linalg.cholesky((n + lam) * cov)
    points = np.vstack([mean, mean + root.T, mean - root.T])
    wm = np.full(2 * n + 1, 0.5 / (n + lam))
    wm[0] = lam / (n + lam)
    wc = wm.copy()
    wc[0] += 1 - alpha ** 2 + beta
    return points, wm, wc


def unscented_update(mean, cov, h, z, sigma, wrap_mask, gate: float = 5.0):
    """One measurement update for a static state. `h(x)` predicts the whole
    batch. Returns the new mean, covariance and the accepted-measurement mask."""
    points, wm, wc = sigma_points(mean, cov)
    predicted = np.array([h(p) for p in points])
    wrap = lambda d: np.where(wrap_mask, (d + np.pi) % (2 * np.pi) - np.pi, d)
    deviation = wrap(predicted - predicted[0])
    shift = wm @ deviation
    dz = deviation - shift
    innovation = wrap(z - predicted[0]) - shift
    spread = np.einsum("i,ij,ij->j", wc, dz, dz) + sigma ** 2
    keep = np.abs(innovation) < gate * np.sqrt(np.abs(spread))
    dz, innovation, r = dz[:, keep], innovation[keep], sigma[keep] ** 2
    s = (dz.T * wc) @ dz + np.diag(r)
    pxz = ((points - mean).T * wc) @ dz
    gain = np.linalg.solve(s, pxz.T).T
    new_mean = mean + gain @ innovation
    new_cov = cov - gain @ pxz.T
    new_cov = 0.5 * (new_cov + new_cov.T)
    # Round-off can push a tiny eigenvalue below zero after a huge gain in
    # information; keep the matrix positive definite.
    values, vectors = np.linalg.eigh(new_cov)
    new_cov = (vectors * np.maximum(values, values.max() * 1e-14)) @ vectors.T
    return new_mean, new_cov, keep


def apparitions(times: np.ndarray, gap_days: float = 60.0, max_size: int = 700) -> list[np.ndarray]:
    """Indices grouped by observing season, long seasons cut into pieces."""
    order = np.argsort(times, kind="stable")
    cuts = np.flatnonzero(np.diff(times[order]) > gap_days) + 1
    out = []
    for block in np.split(order, cuts):
        out += np.array_split(block, int(np.ceil(len(block) / max_size)))
    return out


def run(target: str, epoch: str = "2021-01-01", passes: int = 2, offset_km: float = 1000.0, log=print) -> dict:
    eph, eop = engine.ephemeris(), engine.eop_table()
    data = astrometry.load_observations(target, eop, eph)
    data = data.select([k != "occultation" for k in data.kind])        # held out, as in the least-squares run
    t0 = engine.tdb_days(epoch)
    jpl = engine.jpl_solution(target, t0)
    prop = engine.propagator()
    ng = core.NonGrav(jpl.nongrav.A1, 0.0, 0.0)
    for attr in ("r0", "m", "n", "k", "aln", "amrat_cr", "dt"):
        setattr(ng, attr, getattr(jpl.nongrav, attr))

    # The filter works in units of the prior standard deviations.
    scale = np.array([2000 / core.AU_KM] * 3 + [3e-7] * 3 + [1e-13])
    start = np.concatenate([jpl.state, [0.0]])
    start[:3] += offset_km / core.AU_KM * np.array([0.6, -0.64, 0.48])
    start[3:6] += 1e-7 * np.array([-0.48, 0.6, 0.64])

    optical = np.array([o.type == 0 for o in data.obs])
    batches = sorted(apparitions(data.t), key=lambda idx: abs(np.median(data.t[idx]) - t0))

    def measurements(idx):
        z, sigma, cosd, wrap = [], [], [], []
        for i in idx:
            o = data.obs[i]
            if o.type == 0:
                c = np.cos(o.value2)
                z += [o.value1, o.value2]
                sigma += [o.sigma1 / c, o.sigma2]
                wrap += [True, False]
            else:
                z += [o.value1]
                sigma += [o.sigma1]
                wrap += [False]
        return np.array(z), np.array(sigma), np.array(wrap)

    def predictor(idx):
        subset = [data.obs[i] for i in idx]

        def h(u):
            x = start + scale * u
            ng.A2 = float(x[6])
            p = core.predict_observations(prop, eop, t0, x[:6], ng, subset)
            out = []
            for k, o in enumerate(subset):
                out += [p["value1"][k], p["value2"][k]] if o.type == 0 else [p["value1"][k]]
            return np.array(out)

        return h

    mean, history = np.zeros(N), []
    for number in range(passes):
        cov, accepted, total, began = np.eye(N), 0, 0, time.time()
        for idx in batches:
            z, sigma, wrap = measurements(idx)
            mean, cov, keep = unscented_update(mean, cov, predictor(idx), z, sigma, wrap)
            accepted += int(keep.sum())
            total += len(keep)
            x = start + scale * mean
            off = float(np.linalg.norm(x[:3] - jpl.state[:3]) * core.AU_KM * 1000)
            spread = float(np.sqrt(np.trace((cov * np.outer(scale, scale))[:3, :3])) * core.AU_KM * 1000)
            history.append({"pass": number + 1, "batch_from": data.iso[idx[0]], "measurements": len(keep),
                            "accepted": int(keep.sum()), "position_vs_jpl_m": off, "position_sigma_m": spread})
            log(f"  pass {number + 1} batch of {data.iso[idx[0]][:10]}: {len(keep):5d} measurements, "
                f"offset from JPL {off:14.0f} m, sigma {spread:12.0f} m")
        log(f"  pass {number + 1}: {accepted}/{total} accepted in {time.time() - began:.0f} s")

    x = start + scale * mean
    full = cov * np.outer(scale, scale)
    ng.A2 = float(x[6])
    p = core.predict_observations(prop, eop, t0, x[:6], ng, data.obs)
    ra = (np.array([o.value1 for o in data.obs]) - p["value1"] + np.pi) % (2 * np.pi) - np.pi
    dec = np.array([o.value2 for o in data.obs]) - p["value2"]
    cosd = np.cos(np.array([o.value2 for o in data.obs]))
    arcsec = np.degrees(np.hypot(ra * cosd, dec)[optical]) * 3600
    out = {"target": target, "estimator": "unscented Kalman filter, epoch state", "epoch_tdb_days": t0,
           "observations": len(data.obs), "batches": len(batches), "passes": passes,
           "state": x[:6].tolist(), "A2": float(x[6]), "A2_sigma": float(np.sqrt(full[6, 6])), "A2_jpl": jpl.nongrav.A2,
           "position_vs_jpl_m": float(np.linalg.norm(x[:3] - jpl.state[:3]) * core.AU_KM * 1000),
           "position_sigma_m": float(np.sqrt(np.trace(full[:3, :3])) * core.AU_KM * 1000),
           "optical_rms_arcsec_inliers": float(np.sqrt(np.mean(arcsec[arcsec < 3] ** 2))),
           "optical_fraction_within_3_arcsec": float(np.mean(arcsec < 3)), "history": history}
    saved = ROOT / f"outputs/od_{target}.json"
    if saved.exists():
        ls = json.loads(saved.read_text())
        out["least_squares"] = {k: ls[k] for k in ("position_vs_jpl_m", "position_sigma_m", "A2", "A2_sigma")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="99942")
    ap.add_argument("--passes", type=int, default=2)
    args = ap.parse_args()
    out = run(args.target, passes=args.passes)
    path = ROOT / f"outputs/ukf_{args.target}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("history", "state")}, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
