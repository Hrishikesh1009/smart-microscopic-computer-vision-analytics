"""Yarkovsky/YORP from the facet heat solver, orbit-averaged.

The thermal state is solved quasi-statically at points around the orbit (the
diurnal effect; seasonal conduction is not modelled). The recoil is turned into
  * a Fourier lookup table a(nu) * (r / 1 au)^2 in the RTN frame, used by the
    propagator and the GPU clones, and
  * an equivalent Marsden A2, directly comparable with orbit-fit values.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import core, engine, ingest

OBLIQUITY_J2000 = np.radians(23.439291111)
M_PER_AU = core.AU_KM * 1000.0
DAY = 86400.0


def ecliptic_to_icrf(lon_deg: float, lat_deg: float) -> np.ndarray:
    lon, lat = np.radians(lon_deg), np.radians(lat_deg)
    x, y, z = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    c, s = np.cos(OBLIQUITY_J2000), np.sin(OBLIQUITY_J2000)
    return np.array([x, c * y - s * z, s * y + c * z])


def radec_to_icrf(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


@dataclass
class Body:
    name: str
    designation: str
    shape: str              # "apophis" | "bennu"
    diameter_km: float      # volume-equivalent
    density: float          # bulk, kg/m^3
    thermal_inertia: float  # J m^-2 K^-1 s^-1/2
    bond_albedo: float
    emissivity: float
    period_h: float
    pole: np.ndarray        # spin (angular momentum) direction, ICRF

    def mesh(self):
        path = ingest.fetch_apophis_shape() if self.shape == "apophis" else ingest.fetch_bennu_shape()
        m = core.Mesh.load(str(path))
        m.scale(0.5 * self.diameter_km / m.equivalent_radius)
        return m

    @property
    def mass_kg(self) -> float:
        return self.density * np.pi / 6.0 * (self.diameter_km * 1000.0) ** 3

    def config(self, **kw):
        c = core.ThermalConfig()
        c.thermal_inertia, c.bond_albedo, c.emissivity = self.thermal_inertia, self.bond_albedo, self.emissivity
        c.period_s = self.period_h * 3600.0
        for k, v in kw.items():
            setattr(c, k, v)
        return c


# Physical parameters. Bennu: OSIRIS-REx (DellaGiustina et al. 2019, Barnouin
# et al. 2019, Farnocchia et al. 2021). Apophis: radar size (JPL SBDB), DAMIT
# tumbler angular-momentum direction; density and thermal inertia are NOT
# measured and are treated as free within published ranges.
BENNU = Body("Bennu", "101955", "bennu", 0.4848, 1191.5, 350.0, 0.017, 0.95, 4.296061,
             radec_to_icrf(85.4522, -60.3678))
APOPHIS = Body("Apophis", "99942", "apophis", 0.34, 2400.0, 600.0, 0.13, 0.9, 27.38,
               ecliptic_to_icrf(246.8, -87.2))


def orbit_points(helio_state: np.ndarray, n: int) -> dict:
    """Positions, RTN bases and elements at n equally spaced true anomalies."""
    el = engine.elements(helio_state)
    a, e, h = el["a"], el["e"], el["h_hat"]
    r, v = helio_state[:3], helio_state[3:]
    evec = np.cross(v, np.cross(r, v)) / core.GM_SUN - r / np.linalg.norm(r)
    P = evec / np.linalg.norm(evec)
    Q = np.cross(h, P)
    nu = 2 * np.pi * np.arange(n) / n
    p = a * (1 - e * e)
    rmag = p / (1 + e * np.cos(nu))
    R = np.cos(nu)[:, None] * P + np.sin(nu)[:, None] * Q
    T = -np.sin(nu)[:, None] * P + np.cos(nu)[:, None] * Q
    return {"nu": nu, "r": rmag, "R": R, "T": T, "N": np.tile(h, (n, 1)), "a": a, "e": e, "p": p}


def orbit_yarkovsky(body: Body, helio_state: np.ndarray, *, n_anomaly: int = 12, harmonics: int = 6,
                    mesh=None, config=None) -> dict:
    mesh = mesh or body.mesh()
    cfg = config or body.config(n_time=180)
    pts = orbit_points(helio_state, n_anomaly)
    # Mesh.inertia() is per unit density in km^5.
    inertia = np.asarray(mesh.inertia()).reshape(3, 3) * body.density * 1e15  # kg m^2
    spin_axis_inertia = float(inertia[2, 2])
    omega = 2 * np.pi / (body.period_h * 3600.0)
    acc = np.zeros((n_anomaly, 3))
    domega = np.zeros(n_anomaly)
    balance, peak, low = [], 0.0, 1e9
    for i in range(n_anomaly):
        sun_dir = -pts["R"][i]
        res = core.solve_thermal(mesh, cfg, float(pts["r"][i]), sun_dir, body.pole)
        a_si = np.asarray(res["mean_force"]) / body.mass_kg
        a_aud = a_si * DAY ** 2 / M_PER_AU
        acc[i] = [a_aud @ pts["R"][i], a_aud @ pts["T"][i], a_aud @ pts["N"][i]]
        domega[i] = res["mean_torque_body"][2] / spin_axis_inertia  # rad/s^2, along the spin axis
        balance.append(res["energy_balance"])
        peak = max(peak, float(np.max(res["surface_T"])))
        low = min(low, float(np.min(res["surface_T"])))

    # Time averages: dt ~ r^2 dnu.
    w = pts["r"] ** 2
    w = w / w.sum()
    a, e, p = pts["a"], pts["e"], pts["p"]
    n = np.sqrt(core.GM_SUN / a ** 3)
    k = 2.0 / (n * np.sqrt(1 - e * e))
    dadt = k * (acc[:, 0] * e * np.sin(pts["nu"]) + acc[:, 1] * p / pts["r"])
    dadt_mean = float(w @ dadt)
    dadt_per_a2 = float(w @ (k * p / pts["r"] ** 3))

    # Fourier table of r^2 * a(nu); n_anomaly samples resolve up to n/2-1 harmonics.
    order = min(harmonics, core.NG_HARM, n_anomaly // 2 - 1)
    table = np.zeros((3, 2 * core.NG_HARM + 1))
    scaled = acc * pts["r"][:, None] ** 2
    for c in range(3):
        table[c, 0] = scaled[:, c].mean()
        for h in range(1, order + 1):
            table[c, 2 * h - 1] = 2 * np.mean(scaled[:, c] * np.cos(h * pts["nu"]))
            table[c, 2 * h] = 2 * np.mean(scaled[:, c] * np.sin(h * pts["nu"]))

    obliquity = float(np.degrees(np.arccos(np.clip(body.pole @ pts["N"][0], -1, 1))))
    return {"A2_equivalent": dadt_mean / dadt_per_a2,
            "dadt_au_per_myr": dadt_mean * 365.25 * 1e6,
            "dadt_m_per_yr": dadt_mean * 365.25 * M_PER_AU,
            "obliquity_deg": obliquity,
            "yorp_domega_rad_s2": float(w @ domega),
            "yorp_deg_per_day2": float(np.degrees(w @ domega) * DAY ** 2),
            "spin_rate_rad_s": omega,
            "surface_T_range_K": [low, peak],
            "max_energy_imbalance": float(np.max(np.abs(balance))),
            "table": table, "nu": pts["nu"], "r": pts["r"], "acc_rtn": acc,
            "facets": len(mesh.faces)}


def surrogate_nongrav(table: np.ndarray):
    ng = core.NonGrav()
    ng.set_surrogate(table, 2.0)
    return ng
