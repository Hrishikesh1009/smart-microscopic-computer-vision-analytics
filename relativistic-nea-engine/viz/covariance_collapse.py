#!/usr/bin/env python3
"""Animate the uncertainty of Apophis' 2029 encounter collapsing as real
observations arrive (blueprint section 11): the orbit is refitted at a series of
data cut-offs and its covariance carried to the encounter.

    python viz/covariance_collapse.py            # fit, save data, render 4K
    python viz/covariance_collapse.py --preview  # 1280x720
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from nea_engine import astrometry, core, engine, keyholes  # noqa: E402

CUTOFFS = ["2004-12-27", "2005-03-01", "2006-09-01", "2008-04-01", "2011-06-01", "2013-02-01",
           "2014-06-01", "2021-02-01", "2021-05-01", "2022-05-01"]
INK, DIM, BG = "#eef1f7", "#93a1bc", "#0a101c"
RE_KM = 6378.137


def solve(cutoffs=CUTOFFS, log=print) -> list[dict]:
    eph, eop = engine.ephemeris(), engine.eop_table()
    obs = astrometry.load_observations("99942", eop, eph, radar=True)
    epoch = engine.tdb_days("2006-01-01")
    jpl = engine.jpl_solution("99942", epoch)
    prop = engine.propagator()
    t_pre, t_enc = engine.tdb_days("2029-03-01"), engine.tdb_days("2029-04-13 21:46")
    out = []
    for cutoff in cutoffs:
        limit = engine.tdb_days(cutoff)
        subset = obs.select(obs.t <= limit)
        ng = core.NonGrav(jpl.nongrav.A1, 0.0, 0.0)
        for attr in ("r0", "m", "n", "k", "aln", "amrat_cr"):
            setattr(ng, attr, getattr(jpl.nongrav, attr))
        opt = core.OdOptions()
        opt.estimate_A2, opt.prior_sigma_A2 = True, 1.0e-13   # weak population prior
        res = core.determine_orbit(prop, eop, epoch, jpl.state, ng, subset.obs, opt)
        cov = np.asarray(res["covariance"]).reshape(7, 7)
        ng.A2 = res["A2"]
        state = np.asarray(res["state"])

        run = prop.run(epoch, state, [ng], t_pre, outputs=[t_pre], variational=True)
        phi = np.eye(7)
        phi[:6, :] = run["partials"][0]
        cov_pre = phi @ cov @ phi.T
        w, v = np.linalg.eigh(cov_pre / np.outer(keyholes.SCALES, keyholes.SCALES))
        roots = (v * np.sqrt(np.clip(w, 0, None))).T * keyholes.SCALES    # columns of a square root

        spec = core.LovSpec()
        spec.epoch, spec.state = t_pre, run["states"][0, 0, :]
        spec.encounter_lo, spec.encounter_hi = engine.tdb_days("2029-04-01"), engine.tdb_days("2029-05-01")
        spec.t_end, spec.later_limit_au, spec.batch, spec.threads = spec.encounter_hi, 0.0, 1, 0
        cov_b = np.zeros((2, 2))
        step = 0.02     # small multiple of sigma, then scaled back (linear map)
        for root in roots:
            spec.direction = root
            r = core.propagate_lov(prop, ng, spec, np.array([-step, 0.0, step]))
            d = np.array([r["xi"][2] - r["xi"][0], r["zeta"][2] - r["zeta"][0]]) / (2 * step) * core.AU_KM
            cov_b += np.outer(d, d)
            nominal = [float(r["xi"][1] * core.AU_KM), float(r["zeta"][1] * core.AU_KM)]

        enc = prop.run(epoch, state, [ng], t_enc, outputs=[t_enc], variational=True)
        p = enc["partials"][0][:3, :]
        cov_x = p @ cov @ p.T * core.AU_KM ** 2
        earth = np.asarray(eph.state(399, t_enc)[0])
        out.append({"cutoff": cutoff, "observations": len(subset), "radar": sum(k != "optical" and k != "occultation"
                                                                              for k in subset.kind),
                    "converged": bool(res["converged"]), "normalised_rms": float(res["rms"]),
                    "bplane_nominal_km": nominal, "bplane_cov_km2": cov_b.tolist(), "position_cov_km2": cov_x.tolist(),
                    "geocentric_km_at_encounter": ((enc["states"][0, 0, :3] - earth) * core.AU_KM).tolist()})
        major = np.sqrt(np.linalg.eigvalsh(cov_b)[-1])
        log(f"  up to {cutoff}: {len(subset):5d} obs, B-plane 1-sigma {major:12.3f} km, "
            f"rms {res['rms']:.2f}, converged {res['converged']}")
    return out


def ellipsoid(cov, k=3.0, n=40):
    w, v = np.linalg.eigh(cov)
    u, t = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, n // 2))
    sphere = np.stack([np.cos(u) * np.sin(t), np.sin(u) * np.sin(t), np.cos(t)], axis=-1)
    return sphere @ (v * (k * np.sqrt(np.clip(w, 0, None)))).T


def log_blend(a, b, f):
    """Interpolate covariances in matrix-logarithm space, so the ellipsoid
    shrinks smoothly instead of popping."""
    def fun(m, g):
        w, v = np.linalg.eigh(m)
        return (v * g(np.maximum(w, 1e-12))) @ v.T

    mix = (1 - f) * fun(np.asarray(a), np.log) + f * fun(np.asarray(b), np.log)
    w, v = np.linalg.eigh(mix)
    return (v * np.exp(w)) @ v.T


def animate(data: list[dict], target: Path, fps: int, per_step: int, dpi: int) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": DIM,
                         "xtick.color": DIM, "ytick.color": DIM})
    fig = plt.figure(figsize=(16, 9), dpi=dpi, facecolor=BG)
    ax3 = fig.add_axes([0.0, 0.06, 0.48, 0.78], projection="3d")
    axb = fig.add_axes([0.53, 0.42, 0.28, 0.44], facecolor=BG)
    inset = fig.add_axes([0.83, 0.42, 0.15, 0.44], facecolor=BG)
    axs = fig.add_axes([0.55, 0.08, 0.40, 0.22], facecolor=BG)
    fig.text(0.03, 0.945, "(99942) Apophis: how observations shrink the 2029 uncertainty", fontsize=19, weight="bold")
    info = fig.text(0.03, 0.89, "", fontsize=14, family="DejaVu Sans Mono")

    sig = [np.sqrt(np.linalg.eigvalsh(np.asarray(d["bplane_cov_km2"]))[-1]) for d in data]
    frames = []
    for i in range(len(data)):
        frames += [(i, i, 0.0)] * (per_step // 3)
        if i + 1 < len(data):
            frames += [(i, i + 1, f) for f in np.linspace(0, 1, per_step - per_step // 3)]

    writer = FFMpegWriter(fps=fps, codec="libx264",
                          extra_args=["-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    target.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(target), dpi):
        for n, (i, j, f) in enumerate(frames):
            a, b = data[i], data[j]
            cov_x = log_blend(a["position_cov_km2"], b["position_cov_km2"], f)
            cov_b = log_blend(a["bplane_cov_km2"], b["bplane_cov_km2"], f)
            nominal = (1 - f) * np.array(a["bplane_nominal_km"]) + f * np.array(b["bplane_nominal_km"])
            current = b if f > 0.5 else a

            ax3.clear()
            ax3.set_facecolor(BG)
            surf = ellipsoid(cov_x)
            span = 1.1 * np.abs(surf).max()
            ax3.plot_surface(surf[..., 0], surf[..., 1], surf[..., 2], color="#ff8a3d", alpha=0.35, linewidth=0)
            ax3.plot_wireframe(surf[..., 0], surf[..., 1], surf[..., 2], color="#ffb27a", linewidth=0.3, rstride=2,
                               cstride=4)
            ax3.set(xlim=(-span, span), ylim=(-span, span), zlim=(-span, span))
            ax3.set_box_aspect((1, 1, 1))
            for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
                axis.set_pane_color((0.07, 0.1, 0.17, 1.0))
            ax3.view_init(22, 30 + 0.25 * n)
            ax3.set_title(f"3-sigma position ellipsoid at closest approach (km)\nhalf-width of view: {span:,.1f} km",
                          color=DIM, fontsize=11)

            axb.clear()
            w, v = np.linalg.eigh(cov_b)
            t = np.linspace(0, 2 * np.pi, 361)
            ring = nominal + (np.stack([np.cos(t), np.sin(t)], axis=1) * 3 * np.sqrt(np.clip(w, 0, None))) @ v.T
            half = np.maximum(1.25 * np.abs(ring - nominal).max(axis=0), 0.05)
            axb.plot(ring[:, 0], ring[:, 1], color="#ff8a3d", lw=1.8)
            axb.plot(*nominal, marker="+", color="white", ms=12)
            axb.set(xlim=(nominal[0] - half[0], nominal[0] + half[0]),
                    ylim=(nominal[1] - half[1], nominal[1] + half[1]), xlabel="xi (km)", ylabel="zeta (km)")
            axb.ticklabel_format(useOffset=False, style="plain")
            axb.set_title("B-plane 3-sigma ellipse, zoomed (axes scaled independently)", color=DIM, fontsize=11)
            inset.clear()
            inset.set_facecolor("#101a2e")
            inset.fill(RE_KM * np.cos(t), RE_KM * np.sin(t), color="#3f7fd8")
            inset.plot(13904.0 * np.cos(t), 13904.0 * np.sin(t), color="#ff6e64", lw=1)
            inset.plot(ring[:, 0], ring[:, 1], color="#ff8a3d", lw=1.6)
            inset.plot(*nominal, marker="o", color="white", ms=3)
            inset.set(xlim=(-22000, 26000), ylim=(-18000, 66000), aspect="equal", xticks=[], yticks=[])
            inset.set_title("to scale: Earth (blue)", color=DIM, fontsize=9)

            axs.clear()
            axs.set_facecolor(BG)
            upto = i + 1 + (j > i and f > 0.5)
            axs.semilogy(range(len(data)), sig, color="#2a3a58", lw=1)
            axs.semilogy(range(upto), sig[:upto], color="#7dffb0", marker="o", lw=2)
            axs.set_xticks(range(len(data)), [d["cutoff"][:7] for d in data], rotation=45, fontsize=8)
            axs.set_title("1-sigma B-plane uncertainty (km) by data cut-off", color=DIM, fontsize=11)
            for axis in (axb, axs, inset):
                for spine in axis.spines.values():
                    spine.set_color("#2a3a58")

            info.set_text(f"data up to {current['cutoff']}   observations {current['observations']:5d}   "
                          f"radar points {current['radar']:3d}")
            writer.grab_frame()
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--per-step", type=int, default=60, help="frames per data cut-off")
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="animate the saved data without refitting")
    args = ap.parse_args()
    cache = ROOT / "outputs/covariance_collapse.json"
    if args.reuse and cache.exists():
        data = json.loads(cache.read_text())
    else:
        data = solve()
        cache.write_text(json.dumps(data, indent=1))
    if args.data_only:
        return
    target = ROOT / f"outputs/video/covariance_collapse{'_preview' if args.preview else '_4k'}.mp4"
    animate(data, target, args.fps, args.per_step, 80 if args.preview else 240)
    print(f"video -> {target}")


if __name__ == "__main__":
    main()
