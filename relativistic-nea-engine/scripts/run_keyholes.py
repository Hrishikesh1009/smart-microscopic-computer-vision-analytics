#!/usr/bin/env python3
"""Fit Apophis, build the LOV, sample 100k virtual asteroids through the 2029
encounter and map the resonant-return keyholes on the B-plane.

    python scripts/run_keyholes.py --clones 100000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE))
from nea_engine import PROJECT_ROOT, core, engine, entry, keyholes  # noqa: E402
from run_orbit_determination import fit  # noqa: E402


APOPHIS_BODY = (340.0, 2400.0, 3.0e6)      # diameter m, density kg/m^3, strength Pa (assumed)


def orbit_solution():
    """State, A2 and covariance from this engine's own fit of all data."""
    f = fit("99942", occultations_in_fit=True)
    res, jpl = f["res"], f["jpl"]
    ng = core.NonGrav(jpl.nongrav.A1, res["A2"], 0.0)
    for attr in ("r0", "m", "n", "k", "aln"):
        setattr(ng, attr, getattr(jpl.nongrav, attr))
    cov = np.asarray(res["covariance"]).reshape(7, 7)
    return np.asarray(res["state"]), cov, f["epoch"], ng


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clones", type=int, default=100_000)
    ap.add_argument("--half-width-km", type=float, default=4000.0, help="zeta range around nominal")
    ap.add_argument("--end", default="2037-01-01")
    ap.add_argument("--refine", type=int, default=12, help="keyhole candidates to refine")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--tag", default="apophis")
    args = ap.parse_args()

    state, cov, epoch, ng = orbit_solution()
    lov = keyholes.build_lov(state, cov, epoch, ng, t_end=args.end, use_gpu=args.gpu)
    print(f"nominal B-plane: xi {lov.xi0_km:.1f} km, zeta {lov.zeta0_km:.1f} km; "
          f"1 sigma in zeta = {abs(lov.sigma_zeta_km) * 1000:.1f} m", flush=True)

    start = time.time()

    def progress(done, total):
        if done % 20000 < 4000 or done == total:
            print(f"  {done}/{total} clones, {time.time() - start:.0f} s", flush=True)

    res = keyholes.scan(lov, args.clones, args.half_width_km, progress=progress)
    wall = time.time() - start

    order = np.argsort(res["zeta"])
    res = {k: v[order] for k, v in res.items()}
    found = []
    cand = keyholes.candidates(res)
    cand = sorted(cand, key=lambda i: res["later_dist"][i])[:args.refine]
    for i in cand:
        lo, hi = res["sigma"][max(i - 1, 0)], res["sigma"][min(i + 1, len(order) - 1)]
        k = keyholes.refine(lov, min(lo, hi), max(lo, hi))
        if k:
            found.append(k)
            print(f"  return {k['return_utc']}: min {k['min_distance_km']:.0f} km, zeta offset "
                  f"{k['zeta_offset_km']:+.1f} km, impact={k['impact']}, width={k['width_m']}", flush=True)
    found.sort(key=lambda k: k["zeta_km"])
    merged: list[dict] = []
    for k in found:  # several distance minima can fall inside one keyhole
        last = merged[-1] if merged else None
        if last and k["impact"] and last["impact"] and k["zeta_edges_km"][0] <= last["zeta_edges_km"][1]:
            if k["min_distance_km"] < last["min_distance_km"]:
                merged[-1] = k
        else:
            merged.append(k)
    found = merged
    for k in found:        # hand the virtual impactor in each keyhole to the entry model
        if k["impact"]:
            k["atmospheric_entry"] = entry.from_lov(lov.spec.state, lov.spec.direction, lov.ng, lov.spec.epoch,
                                                    k["sigma"], lov.spec.t_end, *APOPHIS_BODY)

    report = {
        "clones": args.clones, "half_width_km": args.half_width_km, "t_end": args.end,
        "wall_s": wall, "gpu": args.gpu,
        "nominal": {"xi_km": lov.xi0_km, "zeta_km": lov.zeta0_km,
                    "sigma_zeta_m": abs(lov.sigma_zeta_km) * 1000},
        "clone_spacing_m": 2 * args.half_width_km / (args.clones - 1) * 1000,
        "impacts_2029": int(np.sum(res["impact_first"])),
        "impact_keyhole_clones": int(np.sum(res["impact_later"])),
        "keyholes": found,
    }
    out = PROJECT_ROOT / "outputs"
    out.mkdir(exist_ok=True)
    (out / f"keyholes_{args.tag}.json").write_text(json.dumps(report, indent=1))
    with h5py.File(out / f"lov_{args.tag}.h5", "w") as h:
        h.attrs.update({"frame": "ICRF barycentric", "time": "days TDB from J2000", "length": "au",
                        "epoch": lov.spec.epoch})
        h.create_dataset("lov/state0", data=np.asarray(lov.spec.state))
        h.create_dataset("lov/direction_1sigma", data=np.asarray(lov.spec.direction))
        for k, v in res.items():
            h.create_dataset(f"clones/{k}", data=v, compression="gzip", shuffle=True)
    print(json.dumps({k: v for k, v in report.items() if k != "keyholes"}, indent=1))


if __name__ == "__main__":
    main()
