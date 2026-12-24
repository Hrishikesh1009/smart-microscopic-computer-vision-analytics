#!/usr/bin/env python3
"""Export -> Blender -> HUD -> FFmpeg (blueprint section 11).

    python viz/render_pipeline.py --scene flyby                    # 4K, 60 fps master
    python viz/render_pipeline.py --scene flyby --preview          # 1280x720, 16 spp

Set BLENDER to a blender executable to use it; otherwise the `bpy` module of
--python is used.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def encode(frames: Path, target: Path, fps: int = 60, loops: int = 0) -> None:
    """H.264 encode exactly as the blueprint specifies (CRF 16: visually
    lossless, not mathematically lossless)."""
    repeat = []
    if loops:  # a single rotation is short: repeat it
        repeat = ["-vf", f"loop=loop={loops}:size={len(list(frames.glob('frame_*.png')))}:start=0"]
    run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frames / "frame_%05d.png"),
         *repeat, "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=["flyby", "thermal"], default="flyby")
    ap.add_argument("--preview", action="store_true", help="1280x720, 16 samples")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--python", default=sys.executable, help="interpreter that has the bpy module")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    if not args.skip_export:
        what = ["flyby", "thermal", "bplane"] if args.scene == "flyby" else ["thermal"]
        run([sys.executable, str(ROOT / "viz/export_vtk_hdf5.py"), "--what", *what])
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    script = str(ROOT / "viz/blender_thermal_scene.py")
    cmd = [blender, "--background", "--python", script, "--"] if blender else [args.python, script]
    out = ROOT / f"outputs/render/{args.scene}{'_preview' if args.preview else ''}"
    cmd += ["--scene", args.scene, "--out", str(out)]
    if args.preview:
        cmd += ["--width", "1280", "--height", "720", "--samples", "16"]
    if args.frames:
        cmd += ["--frames", str(args.frames)]
    run(cmd)
    run([sys.executable, str(ROOT / "viz/hud_overlay.py"), str(out)])
    target = ROOT / f"outputs/video/{args.scene}{'_preview' if args.preview else '_4k_master'}.mp4"
    target.parent.mkdir(parents=True, exist_ok=True)
    encode(out / "hud", target, args.fps, loops=3 if args.scene == "thermal" else 0)
    print(f"video -> {target}")


if __name__ == "__main__":
    main()
