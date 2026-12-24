#!/usr/bin/env python3
"""Blueprint section 11: export state tensors, thermal surface fields, B-plane
samples and occultation tracks to HDF5 and VTK.

    python viz/export_vtk_hdf5.py --what flyby thermal bplane occultation

Reads outputs/*.json|h5 written by the scripts; writes outputs/export/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import vtk
from vtk.util import numpy_support

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts")]
from nea_engine import core, engine, ingest, spin  # noqa: E402
from nea_engine import thermophysics as tp  # noqa: E402

OUT = ROOT / "outputs/export"
AU_KM = core.AU_KM


# ------------------------------------------------------------------ VTK helpers
def poly_data(points, triangles=None, lines=None, verts=False, point_data=None, cell_data=None):
    pd = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(points, float), deep=True))
    pd.SetPoints(pts)

    def cells(rows):
        arr = vtk.vtkCellArray()
        for row in rows:
            arr.InsertNextCell(len(row))
            for i in row:
                arr.InsertCellPoint(int(i))
        return arr

    if triangles is not None:
        pd.SetPolys(cells(triangles))
    if lines is not None:
        pd.SetLines(cells(lines))
    if verts:
        pd.SetVerts(cells([[i] for i in range(len(points))]))
    for target, data in ((pd.GetPointData(), point_data), (pd.GetCellData(), cell_data)):
        for name, value in (data or {}).items():
            a = numpy_support.numpy_to_vtk(np.ascontiguousarray(value, float), deep=True)
            a.SetName(name)
            target.AddArray(a)
    return pd


def write_vtp(path: Path, pd) -> None:
    w = vtk.vtkXMLPolyDataWriter()
    w.SetFileName(str(path))
    w.SetInputData(pd)
    w.SetDataModeToBinary()   # inline base64: also readable by older ParaView releases
    w.SetHeaderTypeToUInt32()
    if not w.Write():
        raise IOError(f"could not write {path}")


def write_pvd(path: Path, files, times) -> None:
    rows = "\n".join(f'    <DataSet timestep="{t:.6f}" file="{f}"/>' for f, t in zip(files, times))
    path.write_text(f'<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n  <Collection>\n{rows}\n'
                    "  </Collection>\n</VTKFile>\n")


# ----------------------------------------------------------------------- flyby
def export_flyby(start: str = "2029-04-12 00:00", stop: str = "2029-04-16 00:00", step_min: float = 5.0) -> Path:
    from run_keyholes import orbit_solution

    state, _, epoch, ng = orbit_solution()
    t = np.arange(engine.tdb_days(start), engine.tdb_days(stop) + 1e-9, step_min / 1440.0)
    prop = engine.propagator()
    states = prop.run(epoch, state, [ng], float(t[-1]), outputs=list(t))["states"][:, 0, :]
    no_yark = core.NonGrav(ng.A1, 0.0, ng.A3)
    for attr in ("r0", "m", "n", "k", "aln", "amrat_cr"):
        setattr(no_yark, attr, getattr(ng, attr))
    without = prop.run(epoch, state, [no_yark], float(t[-1]), outputs=list(t))["states"][:, 0, :]
    newtonian = engine.propagator(relativity=False)

    eph = engine.ephemeris()
    earth = np.array([np.concatenate(eph.state(399, x)[:2]) for x in t])
    moon = np.array([eph.state(301, x)[0] for x in t])
    sun = np.array([eph.state(10, x)[0] for x in t])
    rel = states - earth
    ratio = np.empty(len(t))
    for i, x in enumerate(t):
        a = np.asarray(prop.acceleration(x, states[i, :3], states[i, 3:], ng))
        b = np.asarray(newtonian.acceleration(x, states[i, :3], states[i, 3:], ng))
        ratio[i] = np.linalg.norm(a - b) / np.linalg.norm(b)

    # Attitude: DAMIT tumbler, carried through the encounter with the Earth torque.
    model = spin.APOPHIS_TUMBLER
    t0, q0, w0, _ = spin.initial_state(model)
    before = spin.free_spin(model, q0, w0, t0, float(t[0]), 600.0, 10 ** 9)
    track_t = np.arange(t[0], t[-1] + 1e-9, 2.0 / 1440.0)
    if track_t[-1] < t[-1]:
        track_t = np.append(track_t, t[-1])
    tr = prop.run(epoch, state, [ng], float(track_t[-1]), outputs=list(track_t))["states"][:, 0, :]
    tr = tr - np.array([np.concatenate(eph.state(399, x)[:2]) for x in track_t])
    every = int(round(step_min * 60 / 30.0))
    att = core.integrate_spin([model.i1, model.i2, 1.0], list(before["q"][-1]), before["w"][-1], float(t[0]),
                              float(t[-1]), 30.0, every, track_t, tr[:, :3].ravel(), tr[:, 3:].ravel(),
                              core.GM_EARTH)
    q = np.array([att["q"][np.argmin(np.abs(att["t"] - x))] for x in t])

    data = {"t_tdb_days_j2000": t, "jd_tdb": t + 2451545.0,
            "apophis_geocentric_km": rel[:, :3] * AU_KM, "apophis_geocentric_velocity_km_s": rel[:, 3:] * AU_KM / 86400,
            "moon_geocentric_km": (moon - earth[:, :3]) * AU_KM,
            "sun_direction": (sun - earth[:, :3]) / np.linalg.norm(sun - earth[:, :3], axis=1)[:, None],
            "range_km": np.linalg.norm(rel[:, :3], axis=1) * AU_KM,
            "speed_km_s": np.linalg.norm(rel[:, 3:], axis=1) * AU_KM / 86400,
            "acceleration_ratio_1pn": ratio,
            "yarkovsky_drift_m": np.linalg.norm(states[:, :3] - without[:, :3], axis=1) * AU_KM * 1000,
            "attitude_quaternion_body_to_icrf": q,
            "gmst_like_earth_matrix": np.array([core.itrs_to_gcrs_matrix(float(core.tdb_to_utc(x)),
                                                                         engine.eop_table()) for x in t])}
    ca = int(np.argmin(data["range_km"]))
    fine = np.linspace(t[ca] - step_min / 1440.0, t[ca] + step_min / 1440.0, 401)
    fs = prop.run(epoch, state, [ng], float(fine[-1]), outputs=list(fine))["states"][:, 0, :]
    fr = fs - np.array([np.concatenate(eph.state(399, x)[:2]) for x in fine])
    j = int(np.argmin(np.linalg.norm(fr[:, :3], axis=1)))
    v_earth = np.asarray(eph.state(399, fine[j])[1]) - np.asarray(eph.state(10, fine[j])[1])
    bp = core.opik_bplane(fr[j, :3], fr[j, 3:], v_earth)
    data.update({"bplane_s_hat": bp["s_hat"], "bplane_xi_hat": bp["xi_hat"], "bplane_zeta_hat": bp["zeta_hat"],
                 "bplane_xi_km": np.array(bp["xi"] * AU_KM), "bplane_zeta_km": np.array(bp["zeta"] * AU_KM),
                 "capture_radius_km": np.array(bp["b_capture"] * AU_KM)})
    ingest.fetch_blue_marble()
    np.savez_compressed(OUT / "flyby_2029.npz", **data)
    path = OUT / "flyby_2029.h5"
    with h5py.File(path, "w") as h:
        h.attrs["description"] = "Apophis 2029 encounter, geocentric ICRF; time in TDB"
        for name, value in data.items():
            h.create_dataset(name, data=value, compression="gzip" if np.ndim(value) else None)
    n = len(t)
    write_vtp(OUT / "flyby_trajectory.vtp", poly_data(
        data["apophis_geocentric_km"], lines=[list(range(n))],
        point_data={k: data[k] for k in ("jd_tdb", "range_km", "speed_km_s", "acceleration_ratio_1pn",
                                         "yarkovsky_drift_m")}))
    return path


# --------------------------------------------------------------------- thermal
def export_thermal(when: str = "2029-01-01", frames: int = 120, n_time: int = 120) -> Path:
    body = tp.APOPHIS
    jpl = engine.jpl_solution(body.designation, when)
    helio = engine.heliocentric(jpl.epoch, jpl.state)
    r_au = float(np.linalg.norm(helio[:3]))
    sun_dir = -helio[:3] / r_au
    mesh = body.mesh()
    cfg = body.config(n_time=n_time, self_heating=True)
    res = core.solve_thermal(mesh, cfg, r_au, sun_dir, body.pole)

    z = body.pole / np.linalg.norm(body.pole)
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    frame = np.stack([x, np.cross(z, x), z], axis=1)   # same spin frame as the solver
    verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    keep = np.linspace(0, n_time, frames, endpoint=False).astype(int)
    files, times = [], []
    rotated = np.empty((len(keep), len(verts), 3))
    for i, k in enumerate(keep):
        phi = 2 * np.pi * k / n_time
        rotated[i] = verts @ (frame @ spin.rz(phi)).T
        name = f"thermal_{i:04d}.vtp"
        hours = k / n_time * body.period_h
        write_vtp(OUT / name, poly_data(rotated[i] * 1000.0, triangles=faces,
                                        cell_data={"temperature_K": res["surface_T"][k]}))
        files.append(name)
        times.append(hours)
    write_pvd(OUT / "thermal.pvd", files, times)
    force = res["force"][keep]
    torque = np.array([frame @ spin.rz(2 * np.pi * k / n_time) @ res["torque"][k] for k in keep])
    path = OUT / "thermal.h5"
    with h5py.File(path, "w") as h:
        h.attrs.update({"r_au": r_au, "period_h": body.period_h, "skin_depth_m": res["skin_depth_m"],
                        "units": "vertices km (inertial ICRF), temperature K, force N, torque N m"})
        for name, value in (("faces", faces), ("vertices_km", rotated), ("temperature_K", res["surface_T"][keep]),
                            ("recoil_force_N", force), ("yorp_torque_Nm", torque), ("hours", np.array(times)),
                            ("sun_direction", sun_dir), ("pole", z), ("mean_recoil_force_N", res["mean_force"])):
            h.create_dataset(name, data=value)
    np.savez_compressed(OUT / "thermal.npz", faces=faces, vertices_km=rotated, temperature_K=res["surface_T"][keep],
                        recoil_force_N=force, yorp_torque_Nm=torque, hours=np.array(times), sun_direction=sun_dir,
                        pole=z, r_au=r_au, mean_recoil_force_N=res["mean_force"])
    return path


# ---------------------------------------------------------------------- B-plane
def export_bplane(tag: str = "apophis_to2070", max_points: int = 100_000) -> Path:
    report = json.loads((ROOT / f"outputs/keyholes_{tag}.json").read_text())
    with h5py.File(ROOT / f"outputs/lov_{tag}.h5") as h:
        xi, zeta = h["clones/xi"][:] * AU_KM, h["clones/zeta"][:] * AU_KM
        later = h["clones/later_dist"][:] * AU_KM
        sigma = h["clones/sigma"][:]
    step = max(1, len(xi) // max_points)
    pts = np.stack([xi, zeta, np.zeros_like(xi)], axis=1)[::step]
    write_vtp(OUT / "bplane_clones.vtp", poly_data(
        pts, verts=True, point_data={"later_distance_km": np.minimum(later, 1e8)[::step], "lov_sigma": sigma[::step]}))
    holes = [k for k in report["keyholes"] if k["impact"]]
    path = OUT / "bplane.h5"
    with h5py.File(path, "w") as h:
        h.attrs.update({"nominal_xi_km": report["nominal"]["xi_km"], "nominal_zeta_km": report["nominal"]["zeta_km"],
                        "sigma_zeta_m": report["nominal"]["sigma_zeta_m"]})
        h.create_dataset("xi_km", data=xi[::step])
        h.create_dataset("zeta_km", data=zeta[::step])
        h.create_dataset("later_distance_km", data=np.minimum(later, 1e8)[::step])
        h.create_dataset("keyholes", data=np.array(
            [[k["xi_km"], k["zeta_km"], k["width_m"], float(k["return_utc"][:4])] for k in holes]).reshape(-1, 4))
    np.savez_compressed(OUT / "bplane.npz", xi_km=xi[::step], zeta_km=zeta[::step],
                        later_distance_km=np.minimum(later, 1e8)[::step],
                        keyholes=np.array([[k["xi_km"], k["zeta_km"], k["width_m"], float(k["return_utc"][:4])]
                                           for k in holes]).reshape(-1, 4),
                        nominal=np.array([report["nominal"]["xi_km"], report["nominal"]["zeta_km"]]),
                        sigma_zeta_m=report["nominal"]["sigma_zeta_m"])
    return path


# ------------------------------------------------------------------ occultation
def export_occultation(source: Path | None = None) -> Path:
    source = source or max((ROOT / "outputs").glob("occultations_*.json"), key=lambda p: p.stat().st_mtime)
    report = json.loads(source.read_text())
    path = OUT / "occultation_tracks.h5"
    points, lines, ids = [], [], []
    with h5py.File(path, "w") as h:
        for n, ev in enumerate(report["tracks"]):
            g = h.create_group(f"event_{n:02d}")
            g.attrs.update({"utc": ev["utc"], "star_source_id": ev["star_source_id"], "g_mag": ev["g_mag"],
                            "shadow_width_km": ev["shadow_width_km"]})
            for name, rows in ev["ground_track"].items():
                if not rows:
                    continue
                ll = np.array([[r[0], r[1]] for r in rows], float)
                g.create_dataset(name, data=ll)
                la, lo = np.radians(ll[:, 1]), np.radians(ll[:, 0])
                xyz = 6378.137 * np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)
                lines.append(list(range(len(points), len(points) + len(xyz))))
                points.extend(xyz)
                ids.extend([n] * len(xyz))
    write_vtp(OUT / "occultation_tracks.vtp",
              poly_data(np.array(points), lines=lines, point_data={"event": np.array(ids, float)}))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", nargs="+", default=["flyby", "thermal", "bplane", "occultation"],
                    choices=["flyby", "thermal", "bplane", "occultation"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for what in args.what:
        path = {"flyby": export_flyby, "thermal": export_thermal, "bplane": export_bplane,
                "occultation": export_occultation}[what]()
        print(f"{what}: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
