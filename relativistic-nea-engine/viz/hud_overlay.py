#!/usr/bin/env python3
"""Draw the telemetry HUD on rendered frames (blueprint section 11).

    python viz/hud_overlay.py outputs/render/flyby
Writes <dir>/hud/frame_%05d.png (8-bit, ready for video encoding).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import erfa
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/Library/Fonts", "C:/Windows/Fonts"]


def font(size: int, bold: bool = False):
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    for d in FONT_DIRS:
        if (Path(d) / name).exists():
            return ImageFont.truetype(str(Path(d) / name), size)
    return ImageFont.load_default(size)


def calendar(jd_tdb: float) -> str:
    y, m, d, frac = erfa.jd2cal(2400000.5, jd_tdb - 2400000.5)
    seconds = int(round(float(frac) * 86400))
    return f"{int(y):04d}-{int(m):02d}-{int(d):02d} {seconds // 3600 % 24:02d}:{seconds // 60 % 60:02d} TDB"


def panel(draw, xy, lines, f, pad: int, fill=(10, 16, 28, 180)):
    widths = [draw.textlength(t, font=f) for t, _ in lines]
    lh = int(f.size * 1.45)
    x, y = xy
    draw.rectangle([x, y, x + max(widths) + 2 * pad, y + lh * len(lines) + 2 * pad], fill=fill)
    for i, (text, colour) in enumerate(lines):
        draw.text((x + pad, y + pad + i * lh), text, font=f, fill=colour)


def colour_bar(draw, image_w, image_h, lo, hi, f):
    from blender_colours import INFERNO_SRGB

    x0, x1 = int(image_w * 0.93), int(image_w * 0.95)
    y0, y1 = int(image_h * 0.2), int(image_h * 0.8)
    n = len(INFERNO_SRGB) - 1
    for y in range(y0, y1):
        v = (1 - (y - y0) / (y1 - y0)) * n
        i = min(int(v), n - 1)
        c = tuple(int(255 * (INFERNO_SRGB[i][k] * (1 - (v - i)) + INFERNO_SRGB[i + 1][k] * (v - i))) for k in range(3))
        draw.line([(x0, y), (x1, y)], fill=c + (255,))
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = y1 - frac * (y1 - y0)
        label = f"{lo + frac * (hi - lo):.0f} K"
        draw.text((x0 - draw.textlength(label, font=f) - 8, y - f.size / 2), label, font=f, fill=(230, 230, 230, 255))


def overlay(image: Image.Image, scene: str, m: dict) -> Image.Image:
    w, h = image.size
    base = image.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    size = max(12, h // 46)
    f, big, pad = font(size), font(int(size * 1.35), bold=True), size // 2
    white, dim, amber, pink = (235, 238, 245, 255), (150, 165, 190, 255), (255, 200, 80, 255), (255, 120, 190, 255)
    margin = int(h * 0.03)
    if scene == "flyby":
        panel(draw, (margin, margin), [("(99942) Apophis - 2029 encounter", white)], big, pad)
        rows = [(f"{calendar(m['jd_tdb'])}", white), (f"JD TDB     {m['jd_tdb']:.5f}", dim),
                (f"range      {m['range_km']:12,.0f} km (geocentric)", amber),
                (f"rel. speed {m['speed_km_s']:12.3f} km/s", white),
                (f"a_1PN/a_N  {m['ratio_1pn']:12.2e}", white),
                (f"Yarkovsky  {m['yarkovsky_drift_m']:12,.0f} m drift since 2021", white)]
        panel(draw, (margin, margin + int(size * 3.2)), rows, f, pad)
        note = [(f"{m['phase']}", white), ("blue ring: geostationary radius", (90, 180, 255, 255)),
                (f"asteroid enlarged x{m['enlarge']:,.0f}; clouds are procedural", dim)]
        if m["phase"] != "encounter":
            note += [("red ring: Earth capture cross-section", (255, 110, 100, 255)),
                     ("white line: virtual asteroids (LOV); grid 10,000 km", white),
                     ("yellow: return within 0.02 au", amber), ("pink: impact keyholes (width not to scale)", pink)]
        panel(draw, (margin, h - margin - int(size * 1.45) * len(note) - 2 * pad), note, f, pad)
        placed: list[float] = []
        for lab in m.get("labels", []):
            y = lab["y"] * h - size / 2
            while any(abs(y - p) < size * 1.5 for p in placed):
                y -= size * 1.5
            placed.append(y)
            draw.text((lab["x"] * w + size, y), lab["text"], font=f, fill=pink)
    else:
        panel(draw, (margin, margin), [("(99942) Apophis - surface temperature and recoil", white)], big, pad)
        rows = [(f"rotation phase   {m['hours']:6.2f} h", white), (f"Sun distance     {m['r_au']:6.3f} au", white),
                (f"surface T        {m['T_min_K']:4.0f} - {m['T_max_K']:4.0f} K", amber),
                (f"recoil force     {m['recoil_N']:.3f} N", white), (f"YORP torque      {m['yorp_Nm']:.3f} N m", white)]
        panel(draw, (margin, margin + int(size * 3.2)), rows, f, pad)
        key = [("yellow: to the Sun   grey: spin axis", dim), ("white: recoil force  cyan: YORP torque (unvalidated)", dim),
               ("colour is false colour of temperature", dim)]
        panel(draw, (margin, h - margin - int(size * 1.45) * len(key) - 2 * pad), key, f, pad)
        colour_bar(draw, w, h, m["tmin"], m["tmax"], f)
    return Image.alpha_composite(base, layer).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    meta = json.loads((args.folder / "frames.json").read_text())
    scene = "flyby" if "range_km" in meta[0] else "thermal"
    out = args.folder / "hud"
    out.mkdir(exist_ok=True)
    for m in meta:
        name = f"frame_{m['frame']:05d}.png"
        overlay(Image.open(args.folder / name), scene, m).save(out / name)
    print(f"{len(meta)} frames with HUD -> {out}")


if __name__ == "__main__":
    main()
