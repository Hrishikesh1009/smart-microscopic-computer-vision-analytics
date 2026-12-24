#!/usr/bin/env python3
"""Assemble the 3840x2160, 60 fps demo reel from native 4K material only:
the two Matplotlib animations and the Blender 4K stills (with a slow zoom).
Nothing is upscaled from a preview render.

    python viz/occultation_map_anim.py outputs/occultations_99942_2027-01-01.json
    python viz/covariance_collapse.py --reuse
    python viz/export_vtk_hdf5.py
    blender -b --python viz/blender_thermal_scene.py -- --scene flyby --frames 300 --only 86,232,299 \
        --out outputs/render/flyby_4k
    blender -b --python viz/blender_thermal_scene.py -- --scene thermal --frames 1 --out outputs/render/thermal_4k
    python viz/hud_overlay.py outputs/render/flyby_4k
    python viz/hud_overlay.py outputs/render/thermal_4k
    python viz/demo_reel.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hud_overlay import font, overlay  # noqa: E402

W, H, FPS = 3840, 2160, 60
BG = (6, 10, 20)
INK, DIM = (235, 238, 245), (150, 165, 190)
CODEC = ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS)]


def writer(target: Path) -> subprocess.Popen:
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", *CODEC, str(target)], stdin=subprocess.PIPE)


def write(target: Path, frames) -> Path:
    proc = writer(target)
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed on {target.name}")
    return target


def fade(frame: Image.Image, n: int, total: int, length: int = 20) -> Image.Image:
    k = min(1.0, (n + 1) / length, (total - n) / length)
    return frame if k >= 1.0 else Image.blend(Image.new("RGB", frame.size, BG), frame, k)


def card(lines: list[tuple[str, int, tuple]], seconds: float):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    heights = [int(size * 1.7) for _, size, _ in lines]
    y = (H - sum(heights)) // 2
    for (text, size, colour), step in zip(lines, heights):
        f = font(size, bold=size > 70)
        draw.text(((W - draw.textlength(text, font=f)) / 2, y), text, font=f, fill=colour)
        y += step
    total = int(seconds * FPS)
    return (fade(image, n, total) for n in range(total))


def still(folder: Path, meta: dict, scene: str, seconds: float, zoom: float = 1.04):
    """Slow zoom on a 4K render; the data overlay stays fixed."""
    raw = Image.open(folder / f"frame_{meta['frame']:05d}.png").convert("RGB")
    total = int(seconds * FPS)
    for n in range(total):
        z = 1.0 + (zoom - 1.0) * n / max(total - 1, 1)
        w, h = W / z, H / z
        x0, y0 = (W - w) / 2, (H - h) / 2
        view = raw.resize((W, H), Image.BICUBIC, box=(x0, y0, x0 + w, y0 + h))
        yield fade(overlay(view, scene, meta), n, total)


def normalise(source: Path, target: Path) -> Path:
    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=width,height", "-of", "csv=p=0", str(source)],
                          check=True, capture_output=True, text=True).stdout.strip()
    if size != f"{W},{H}":
        raise SystemExit(f"{source.name} is {size}, not native {W}x{H}: render it without --preview")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(source), *CODEC, str(target)], check=True)
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/video/demo_reel_4k.mp4")
    args = ap.parse_args()

    occultation = max((ROOT / "outputs/video").glob("occultation_*_4k.mp4"), key=lambda p: p.stat().st_mtime,
                      default=None)
    collapse = ROOT / "outputs/video/covariance_collapse_4k.mp4"
    renders = ROOT / "outputs/render"
    missing = [str(p) for p in (occultation, collapse, renders / "flyby_4k/frames.json",
                                renders / "thermal_4k/frames.json") if p is None or not p.exists()]
    if missing:
        raise SystemExit("render these first: " + ", ".join(missing or ["occultation_*_4k.mp4"]))

    with tempfile.TemporaryDirectory() as tmp:
        parts: list[Path] = []

        def add(frames):
            parts.append(write(Path(tmp) / f"part{len(parts):02d}.mp4", frames))

        add(card([("(99942) Apophis", 150, INK), ("relativistic ephemeris and occultation engine", 72, DIM),
                  ("native 3840x2160 material, 60 frames per second", 52, DIM)], 2.5))
        flyby = json.loads((renders / "flyby_4k/frames.json").read_text())
        for meta in flyby:
            add(still(renders / "flyby_4k", meta, "flyby", 2.0))
        thermal = json.loads((renders / "thermal_4k/frames.json").read_text())
        add(still(renders / "thermal_4k", thermal[0], "thermal", 3.0))
        for source in (collapse, occultation):
            parts.append(normalise(source, Path(tmp) / f"part{len(parts):02d}.mp4"))
        add(card([("Sources", 90, INK), ("JPL DE441, Horizons, radar astrometry; Minor Planet Center; IERS", 52, DIM),
                  ("ESA Gaia DR4; DAMIT shape model (CC BY 4.0); NASA Blue Marble", 52, DIM),
                  ("Cloud layer is procedural; surface colours show temperature", 52, DIM)], 3.0))

        listing = Path(tmp) / "parts.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-c", "copy", "-movflags", "+faststart", str(args.out)], check=True)
    print(f"demo reel -> {args.out}")


if __name__ == "__main__":
    main()
