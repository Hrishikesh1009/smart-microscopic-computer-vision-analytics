#!/usr/bin/env python3
"""Animate an occultation shadow sweeping the globe (blueprint section 11):
orthographic map, centre line, limits and 1-sigma corridor, the asteroid
silhouette, a UTC countdown and the light curve expected on the centre line.

    python viz/occultation_map_anim.py outputs/occultations_99942_2027-01-01.json --event 0
    python viz/occultation_map_anim.py ... --preview        # 1280x720
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from cartopy.feature.nightshade import Nightshade  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, DIM, BG = "#eef1f7", "#93a1bc", "#0a101c"


def parse(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))


def light_curve(event: dict, seconds: np.ndarray) -> tuple[np.ndarray, float]:
    """Flux of star + asteroid relative to unocculted, centred on mid-event."""
    star, ast = event["g_mag"], event.get("asteroid_v_mag") or 25.0
    fs, fa = 10 ** (-0.4 * star), 10 ** (-0.4 * ast)
    contact = event.get("best_site_contact") or {}
    duration = contact.get("duration_s") or event["max_duration_s"]
    blocked = np.abs(seconds) <= duration / 2
    return np.where(blocked, fa / (fa + fs), 1.0), duration


def render(event: dict, target: Path, frames: int, fps: int, dpi: int) -> None:
    track = event["ground_track"]
    centre = np.array([[p[0], p[1]] for p in track["centre"]])
    times = [parse(p[2]) for p in track["centre"]]
    t0 = times[0]
    seconds = np.array([(t - t0).total_seconds() for t in times])
    site = event.get("best_site")
    mid_lon, mid_lat = (site["lon_deg"], site["lat_deg"]) if site else centre[len(centre) // 2]
    t_site = (parse((event.get("best_site_contact") or {}).get("closest_utc", site["utc"] if site else event["utc"]))
              - t0).total_seconds()

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": DIM,
                         "xtick.color": DIM, "ytick.color": DIM})
    fig = plt.figure(figsize=(16, 9), dpi=dpi, facecolor=BG)
    proj = ccrs.Orthographic(float(mid_lon), float(np.clip(mid_lat, -70, 70)))
    globe = fig.add_axes([0.01, 0.02, 0.58, 0.86], projection=proj)
    globe.set_global()
    globe.set_facecolor("#14263d")
    globe.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#33475f", edgecolor="none")
    globe.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="#8aa0c0", linewidth=0.5)
    globe.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#5d7090", linewidth=0.3)
    globe.add_feature(Nightshade(times[len(times) // 2], alpha=0.45))
    globe.gridlines(color="#3c5277", linewidth=0.3)
    styles = {"centre": ("#ff4d4d", 2.0, "-", "centre line"), "limit_a": ("#ffa23a", 1.0, "-", "shadow limits"),
              "limit_b": ("#ffa23a", 1.0, "-", None), "sigma_a": ("#ffe66d", 0.9, "--", "1-sigma"),
              "sigma_b": ("#ffe66d", 0.9, "--", None)}
    for name, (colour, width, style, label) in styles.items():
        if track.get(name):
            ll = np.array([[p[0], p[1]] for p in track[name]])
            globe.plot(ll[:, 0], ll[:, 1], color=colour, lw=width, ls=style, transform=ccrs.Geodetic(), label=label)
    if site:
        globe.plot(mid_lon, mid_lat, marker="*", ms=14, color="#7dffb0", ls="none", transform=ccrs.Geodetic(),
                   label="best site (night, star high)")
    shadow, = globe.plot([], [], marker="o", ms=9, color="white", mec="#ff4d4d", mew=2, transform=ccrs.Geodetic())
    globe.legend(loc="lower left", facecolor=BG, edgecolor="#2a3a58", labelcolor=INK, fontsize=9)

    fig.text(0.02, 0.955, f"(99942) Apophis occults Gaia DR4 {event['star_source_id']}", fontsize=17, weight="bold")
    fig.text(0.02, 0.915, f"{event['utc'][:10]}   star G = {event['g_mag']:.1f}   asteroid V = "
             f"{event.get('asteroid_v_mag') or float('nan'):.1f}   shadow {event['shadow_width_km'] * 1000:.0f} m wide, "
             f"{event['shadow_speed_km_s']:.1f} km/s", fontsize=12, color=DIM)
    clock = fig.text(0.62, 0.93, "", fontsize=15, family="DejaVu Sans Mono")
    countdown = fig.text(0.62, 0.89, "", fontsize=15, family="DejaVu Sans Mono", color="#ffe66d")

    shape = fig.add_axes([0.65, 0.48, 0.30, 0.36], facecolor=BG)
    outline = np.array(event["outline_km"]) * 1000
    shape.fill(outline[:, 0], outline[:, 1], color="#c9b79c")
    e, n = event["motion_east_north"]
    reach = 1.35 * np.abs(outline).max()
    shape.annotate("", xy=(e * reach, n * reach), xytext=(e * reach * 0.55, n * reach * 0.55),
                   arrowprops={"arrowstyle": "->", "color": "#ff4d4d", "lw": 2})
    shape.set(xlim=(-1.5 * reach, 1.5 * reach), ylim=(-reach, reach), aspect="equal")
    shape.set_title("shadow outline on the sky plane (m; east right, north up)", color=DIM, fontsize=10)

    curve = fig.add_axes([0.65, 0.09, 0.30, 0.28], facecolor=BG)
    half = 0.04
    rel = np.linspace(-half, half, 2000)
    flux, duration = light_curve(event, rel)
    curve.plot(rel * 1000, flux, color="#7dffb0", lw=1.6)
    curve.set(xlim=(-half * 1000, half * 1000), ylim=(-0.08, 1.15), xlabel="ms from mid-event at the best site",
              ylabel="relative flux")
    curve.set_title(f"synthetic light curve, {duration * 1000:.0f} ms drop", color=DIM, fontsize=10)
    for axis in (shape, curve):
        for spine in axis.spines.values():
            spine.set_color("#2a3a58")

    writer = FFMpegWriter(fps=fps, codec="libx264",
                          extra_args=["-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    with writer.saving(fig, str(target), dpi):
        for s in np.linspace(seconds[0], seconds[-1], frames):
            lon = np.interp(s, seconds, np.unwrap(centre[:, 0], period=360))
            lat = np.interp(s, seconds, centre[:, 1])
            shadow.set_data([lon], [lat])
            now = t0 + dt.timedelta(seconds=float(s))
            clock.set_text(f"UTC {now:%H:%M:%S}.{now.microsecond // 100000}")
            delta = t_site - s
            countdown.set_text(f"best site: T{'-' if delta >= 0 else '+'}{abs(delta):6.1f} s")
            writer.grab_frame()
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, nargs="?")
    ap.add_argument("--event", type=int, default=0)
    ap.add_argument("--frames", type=int, default=480)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--preview", action="store_true", help="1280x720 instead of 3840x2160")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    source = args.source or max((ROOT / "outputs").glob("occultations_*.json"), key=lambda p: p.stat().st_mtime)
    event = json.loads(source.read_text())["tracks"][args.event]
    out = args.out or ROOT / f"outputs/video/occultation_{event['utc'][:10]}{'_preview' if args.preview else '_4k'}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    render(event, out, args.frames, args.fps, 80 if args.preview else 240)
    print(f"video -> {out}")


if __name__ == "__main__":
    main()
