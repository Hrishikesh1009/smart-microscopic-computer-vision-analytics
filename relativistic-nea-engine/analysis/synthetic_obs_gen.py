#!/usr/bin/env python3
"""Synthetic lightcurves and delay-Doppler images (blueprint section 12.2).

A facet model (DAMIT shape) is turned with the quaternion spin integrator and
  * lightcurves are computed with Hapke or Lommel-Seeliger scattering and
    ray-traced self-shadowing, then compared with the archival photometry on
    DAMIT (976 points, December 2012 to April 2013);
  * delay-Doppler images are formed for a radar looking at Apophis during the
    2029 flyby.

    python analysis/synthetic_obs_gen.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from nea_engine import core, engine, ingest, spin  # noqa: E402

DAY = 86400.0
C_LIGHT = 299_792_458.0
AU_KM = core.AU_KM
# Hapke parameters published with DAMIT tumbler model 6 (w, g, B0, h, roughness deg).
HAPKE = (0.372, -0.241, 1.1, 0.08, 33.0)
LIGHTCURVES = "https://damit.cuni.cz/projects/damit/light_curves/exportAllForAsteroid/2509/plaintext"


def fetch_lightcurves() -> list[dict]:
    """DAMIT lightcurve export (CC BY 4.0): JD, flux, Sun and Earth vectors
    (asteroid-centred ecliptic, au)."""
    path = ingest.cached("lightcurves/damit_99942.txt", lambda: ingest.request("GET", LIGHTCURVES).content)
    lines = path.read_text().split("\n")
    curves, i = [], 1
    for _ in range(int(lines[0])):
        n, calibrated = (int(v) for v in lines[i].split())
        rows = np.array([[float(v) for v in lines[i + 1 + k].split()] for k in range(n)])
        curves.append({"jd": rows[:, 0], "flux": rows[:, 1], "sun": rows[:, 2:5], "earth": rows[:, 5:8],
                       "calibrated": bool(calibrated)})
        i += n + 1
    return curves


class Attitude:
    """Body-to-ICRF rotation at any time: quaternion integration from the
    model's epoch, interpolated between stored steps."""

    def __init__(self, model: spin.TumblerModel, t_lo: float, t_hi: float, dt_s: float = 300.0, start=None):
        if start is None:
            t0, q0, w0, _ = spin.initial_state(model)
        else:
            t0, q0, w0 = start
        parts = []
        if t_lo < t0:
            back = spin.free_spin(model, q0, w0, t0, t_lo, dt_s, 1)
            parts.append((back["t"][::-1], back["q"][::-1]))
        forward = spin.free_spin(model, q0, w0, t0, max(t_hi, t0 + 1e-3), dt_s, 1)
        parts.append((forward["t"], forward["q"]))
        t = np.concatenate([p[0] for p in parts])
        q = np.concatenate([p[1] for p in parts])
        t, keep = np.unique(t, return_index=True)
        q = q[keep]
        sign = np.sign(np.sum(q[1:] * q[:-1], axis=1))      # q and -q are the same rotation
        q[1:] *= np.cumprod(np.where(sign == 0, 1, sign))[:, None]
        self.t, self.q = t, q

    def matrix(self, t: float) -> np.ndarray:
        q = np.array([np.interp(t, self.t, self.q[:, k]) for k in range(4)])
        return spin.matrix(q / np.linalg.norm(q))


# ------------------------------------------------------------------ scattering
def lommel_seeliger(mu0, mu, alpha, lambert_weight: float = 0.1):
    """Lommel-Seeliger plus a small Lambert term (Kaasalainen et al. 2001)."""
    return mu0 * mu / (mu0 + mu) + lambert_weight * mu0 * mu


def hapke(mu0, mu, alpha, params=HAPKE):
    """Hapke (1993) bidirectional reflectance with shadow-hiding opposition
    surge and macroscopic roughness (Hapke 1984). Returns radiance x mu."""
    w, g, b0, h, theta_deg = params
    tb = np.tan(np.radians(theta_deg))
    mu0, mu = np.clip(mu0, 1e-6, 1.0), np.clip(mu, 1e-6, 1.0)
    i, e = np.arccos(mu0), np.arccos(mu)
    cos_psi = np.clip((np.cos(alpha) - mu0 * mu) / np.maximum(np.sin(i) * np.sin(e), 1e-12), -1.0, 1.0)
    psi = np.arccos(cos_psi)
    f = np.exp(-2.0 * np.tan(np.minimum(psi, np.pi - 1e-9) / 2.0))

    chi = 1.0 / np.sqrt(1.0 + np.pi * tb * tb)
    cot = lambda x: 1.0 / np.maximum(np.tan(x), 1e-12)                  # noqa: E731
    e1 = lambda x: np.exp(-2.0 / np.pi * cot(x) / tb)                    # noqa: E731
    e2 = lambda x: np.exp(-1.0 / np.pi * (cot(x) / tb) ** 2)             # noqa: E731

    def eta(x):
        return chi * (np.cos(x) + np.sin(x) * tb * e2(x) / (2.0 - e1(x)))

    s2 = np.sin(psi / 2.0) ** 2
    small = i <= e
    den = np.where(small, 2.0 - e1(e) - (psi / np.pi) * e1(i), 2.0 - e1(i) - (psi / np.pi) * e1(e))
    mu0e = chi * (mu0 + np.sin(i) * tb * np.where(
        small, np.cos(psi) * e2(e) + s2 * e2(i), e2(i) - s2 * e2(e)) / den)
    mue = chi * (mu + np.sin(e) * tb * np.where(
        small, e2(e) - s2 * e2(i), np.cos(psi) * e2(i) + s2 * e2(e)) / den)
    shadow = (mue / eta(e)) * (mu0 / eta(i)) * chi / np.where(
        small, 1.0 - f + f * chi * (mu0 / eta(i)), 1.0 - f + f * chi * (mu / eta(e)))

    gamma = np.sqrt(1.0 - w)
    big_h = lambda x: (1.0 + 2.0 * x) / (1.0 + 2.0 * x * gamma)          # noqa: E731
    phase = (1.0 - g * g) / (1.0 + 2.0 * g * np.cos(alpha) + g * g) ** 1.5
    surge = 1.0 + b0 / (1.0 + np.tan(alpha / 2.0) / h)
    r = w / (4.0 * np.pi) * mu0e / (mu0e + mue) * (surge * phase + big_h(mu0e) * big_h(mue) - 1.0) * shadow
    return r * mu


def visible(mesh, normals, centroids, sun_b, obs_b, trace: bool):
    """Facets both lit and seen, with optional ray tracing for concave shapes."""
    mu0, mu = normals @ sun_b, normals @ obs_b
    idx = np.flatnonzero((mu0 > 0) & (mu > 0))
    if trace:
        idx = np.array([k for k in idx if not mesh.occluded(centroids[k], sun_b, k)
                        and not mesh.occluded(centroids[k], obs_b, k)], dtype=int)
    return idx, mu0, mu


def lightcurve(mesh, attitude: Attitude, curve: dict, law=hapke, trace: bool = False) -> np.ndarray:
    """Disk-integrated brightness reduced to 1 au from the Sun and the observer,
    which is how the DAMIT export is calibrated (the observed values do not
    follow the changing distances)."""
    normals, centroids, areas = mesh_geometry(mesh)
    ecl = spin.rx(spin.OBLIQUITY_J2000)          # ecliptic -> ICRF
    flux = np.empty(len(curve["jd"]))
    for n, jd in enumerate(curve["jd"]):
        m = attitude.matrix(jd - 2451545.0)
        sun, earth = ecl @ curve["sun"][n], ecl @ curve["earth"][n]
        sun_b, obs_b = m.T @ (sun / np.linalg.norm(sun)), m.T @ (earth / np.linalg.norm(earth))
        alpha = np.arccos(np.clip(sun_b @ obs_b, -1, 1))
        idx, mu0, mu = visible(mesh, normals, centroids, sun_b, obs_b, trace)
        flux[n] = np.sum(law(mu0[idx], mu[idx], alpha) * areas[idx])
    return flux


def mesh_geometry(mesh):
    """(unit outward normals, centroids in km, areas in km^2)."""
    return np.asarray(mesh.normals), np.asarray(mesh.centroids), np.asarray(mesh.areas)


def compare(model_flux: np.ndarray, curve: dict) -> dict:
    """Magnitude residuals after fitting one brightness scale to all points,
    and again with one zero point per night (usual for relative photometry)."""
    dm = -2.5 * np.log10(curve["flux"] / model_flux)
    offset = np.median(dm)
    res = dm - offset
    keep = np.abs(res) < 5 * 1.4826 * np.median(np.abs(res))
    offset += res[keep].mean()
    res = dm - offset
    jd = curve["jd"]
    nightly = res.copy()
    for night in np.split(np.arange(len(jd)), np.flatnonzero(np.diff(jd) > 0.3) + 1):
        nightly[night] -= np.median(res[night])
    obs_mag = -2.5 * np.log10(curve["flux"])
    return {"points": int(len(res)), "observed_rms_scatter_mag": float(obs_mag.std()),
            "one_scale": {"rms_mag": float(np.sqrt(np.mean(res[keep] ** 2))),
                          "median_abs_mag": float(np.median(np.abs(res))), "outliers": int((~keep).sum()),
                          "rms_all_points_mag": float(np.sqrt(np.mean(res ** 2)))},
            "zero_point_per_night": {"rms_all_points_mag": float(np.sqrt(np.mean(nightly ** 2))),
                                     "median_abs_mag": float(np.median(np.abs(nightly)))},
            "residuals": res, "scale_mag": float(offset)}


# ------------------------------------------------------------------------ radar
def delay_doppler(mesh, m_body_to_icrf, omega_body, toward_radar_icrf, *, freq_hz=8.56e9, delay_res_s=25e-9,
                  doppler_res_hz=0.025, scatter_c=1.0, looks: int = 40, noise: float = 0.01, seed: int = 0,
                  subfacets: int = 12):
    """Echo power in (delay, Doppler). Ostro's cosine law,
    sigma ~ R (C+1) cos^(2C) theta per unit area, with each facet split into
    sub-points so that large facets do not leave gaps in the image."""
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    normals, _, areas = mesh_geometry(mesh)
    obs_b = m_body_to_icrf.T @ toward_radar_icrf
    mu = normals @ obs_b
    idx = np.flatnonzero(mu > 0)
    n = subfacets * 4
    bary = np.array([((i + (1 / 3)) / n, (j + (1 / 3)) / n) for i in range(n) for j in range(n - i)]
                    + [((i + (2 / 3)) / n, (j + (2 / 3)) / n) for i in range(n) for j in range(n - i - 1)])
    a, b, c = v[f[idx, 0]], v[f[idx, 1]], v[f[idx, 2]]
    pts = (a[:, None, :] + bary[None, :, :1] * (b - a)[:, None, :] + bary[None, :, 1:] * (c - a)[:, None, :])
    power = np.repeat(areas[idx] * 1e6 * (scatter_c + 1) * mu[idx] ** (2 * scatter_c) * mu[idx] / len(bary), len(bary))
    pts = pts.reshape(-1, 3) * 1000.0                                      # m, body frame
    delay = -2.0 * (pts @ obs_b) / C_LIGHT                                 # relative to the centre of mass
    vel = np.cross(omega_body, pts)                                        # m/s, body axes
    doppler = 2.0 * freq_hz / C_LIGHT * (vel @ obs_b)                      # approaching = positive
    half_d = np.abs(delay).max() * 1.15
    half_f = np.abs(doppler).max() * 1.15
    d_edges = np.arange(-half_d, half_d + delay_res_s, delay_res_s)
    f_edges = np.arange(-half_f, half_f + doppler_res_hz, doppler_res_hz)
    image = np.histogram2d(delay, doppler, bins=[d_edges, f_edges], weights=power)[0]
    rng = np.random.default_rng(seed)
    speckle = rng.gamma(looks, 1.0 / looks, image.shape)
    image = image * speckle + noise * image.max() * (rng.gamma(looks, 1.0 / looks, image.shape) - 1.0)
    return image, d_edges, f_edges


def flyby_radar(mesh, times_utc, out: Path) -> list[dict]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_lo = engine.tdb_days("2029-04-01")
    track = spin.earth_track(t_lo, engine.tdb_days("2029-04-16"), step_minutes=10.0)
    t0, q0, w0, _ = spin.initial_state(spin.APOPHIS_TUMBLER)
    start = spin.free_spin(spin.APOPHIS_TUMBLER, q0, w0, t0, t_lo, 300.0, 1000)
    response = spin.flyby_response(spin.APOPHIS_TUMBLER, track, start["q"][-1], start["w"][-1])
    series = response["series"]
    fig, axes = plt.subplots(1, len(times_utc), figsize=(5 * len(times_utc), 5), dpi=140)
    info = []
    for ax, utc in zip(axes, times_utc):
        t = engine.tdb_days(utc)
        k = int(np.argmin(np.abs(series["t"] - t)))
        rel = np.array([np.interp(t, track["t"], track["r"][:, i]) for i in range(3)])
        m, omega = spin.matrix(series["q"][k]), series["w"][k]
        image, d_edges, f_edges = delay_doppler(mesh, m, omega, -rel / np.linalg.norm(rel))
        extent = [f_edges[0], f_edges[-1], d_edges[-1] * 1e6, d_edges[0] * 1e6]
        ax.imshow(np.clip(image, 0, None) ** 0.6, extent=extent, aspect="auto", cmap="gray")
        ax.set(title=f"{utc} UTC\n{np.linalg.norm(rel) * AU_KM:,.0f} km", xlabel="Doppler (Hz)")
        info.append({"utc": utc, "distance_km": float(np.linalg.norm(rel) * AU_KM),
                     "bandwidth_hz": float(f_edges[-1] - f_edges[0]),
                     "range_extent_m": float((d_edges[-1] - d_edges[0]) * C_LIGHT / 2)})
    axes[0].set_ylabel("delay from centre of mass (microseconds)")
    fig.suptitle("Synthetic delay-Doppler images of Apophis, X band (simulated, not observations)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return info


def plot_lightcurve(curve, model_flux, stats, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    jd = curve["jd"]
    nights = np.split(np.arange(len(jd)), np.flatnonzero(np.diff(jd) > 0.3) + 1)
    picks = sorted(nights, key=len, reverse=True)[:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), dpi=130)
    for ax, night in zip(axes.ravel(), sorted(picks, key=lambda n: jd[n[0]])):
        obs = -2.5 * np.log10(curve["flux"][night])
        mod = -2.5 * np.log10(model_flux[night]) + stats["scale_mag"]
        t = (jd[night] - np.floor(jd[night[0]])) * 24
        ax.plot(t, obs, "k.", ms=4, label="observed")
        ax.plot(t, mod, color="tab:red", lw=1.5, label="synthetic")
        ax.invert_yaxis()
        ax.set(title=f"JD {int(jd[night[0]])}", xlabel="hours", ylabel="magnitude")
    axes[0, 0].legend()
    fig.suptitle(f"Apophis 2012-13 photometry vs synthetic, one brightness scale (all {stats['points']} points: "
                 f"median residual {stats['one_scale']['median_abs_mag']:.3f} mag)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--radar-times", nargs="*", default=["2029-04-13T12:00:00", "2029-04-13T20:00:00",
                                                         "2029-04-14T06:00:00"])
    args = ap.parse_args()
    mesh = core.Mesh.load(str(ingest.fetch_apophis_shape()))
    curve = fetch_lightcurves()[0]
    attitude = Attitude(spin.APOPHIS_TUMBLER, curve["jd"].min() - 2451545.0 - 0.1,
                        curve["jd"].max() - 2451545.0 + 0.1)
    out = ROOT / "outputs"
    report = {"data": "DAMIT asteroid 2509 lightcurve export (CC BY 4.0)", "laws": {}}
    flux = {}
    for name, law in (("hapke", hapke), ("lommel_seeliger", lommel_seeliger)):
        flux[name] = lightcurve(mesh, attitude, curve, law)
        stats = compare(flux[name], curve)
        report["laws"][name] = {k: v for k, v in stats.items() if k not in ("residuals", "scale_mag")}
        if name == "hapke":
            plot_lightcurve(curve, flux[name], stats, out / "lightcurve_validation.png")
    traced = lightcurve(mesh, attitude, {k: (v[:60] if isinstance(v, np.ndarray) else v)
                                         for k, v in curve.items()}, hapke, trace=True)
    report["ray_tracing_changes_convex_model_by_percent"] = float(100 * np.max(np.abs(traced / flux["hapke"][:60] - 1)))
    report["radar"] = flyby_radar(mesh, args.radar_times, out / "delay_doppler_2029.png")
    (out / "synthetic_obs.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
