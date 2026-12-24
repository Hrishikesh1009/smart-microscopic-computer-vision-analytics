"""Sun, planets and moons: positions from the DE441 kernels, orientation and
size from the IAU constants in NAIF's pck00011, and NASA surface maps."""
from __future__ import annotations

import io
import functools
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from nea_engine import engine, ingest

from . import jpl, net

PCK_URL = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc"
GM_KM3_S2 = {10: 132712440041.279, 199: 22031.868, 299: 324858.592, 399: 398600.435, 301: 4902.800,
             499: 42828.374, 599: 126686531.9, 699: 37931206.2, 799: 5793951.3, 899: 6835099.97, 999: 869.6}
OBLIQUITY = np.radians(84381.448 / 3600.0)
TO_ECLIPTIC = np.array([[1, 0, 0], [0, np.cos(OBLIQUITY), np.sin(OBLIQUITY)],
                        [0, -np.sin(OBLIQUITY), np.cos(OBLIQUITY)]])

# name, Horizons id, id in the DE441 excerpt, colour, default map
PLANETS = [
    ("Sun", 10, 10, "#ffd27a", None),
    ("Mercury", 199, 199, "#a39c91", "mercury"),
    ("Venus", 299, 299, "#e8d9a8", None),
    ("Earth", 399, 399, "#4f86d9", "earth"),
    ("Moon", 301, 301, "#b9b9b9", "moon"),
    ("Mars", 499, 4, "#c8673c", "mars"),
    ("Jupiter", 599, 5, "#c9a27c", "jupiter"),
    ("Saturn", 699, 6, "#d9c08b", None),
    ("Uranus", 799, 7, "#9fd6dc", None),
    ("Neptune", 899, 8, "#5b7fde", None),
    ("Pluto", 999, 9, "#cbb8a0", None),
]
# The main moons; any other body Horizons knows can still be found by search.
MOONS = {499: [(401, "Phobos", 11.1), (402, "Deimos", 6.2)],
         599: [(501, "Io", 1821.5), (502, "Europa", 1560.8), (503, "Ganymede", 2631.2), (504, "Callisto", 2410.3)],
         699: [(601, "Mimas", 198.2), (602, "Enceladus", 252.1), (603, "Tethys", 531.1), (604, "Dione", 561.4),
               (605, "Rhea", 763.5), (606, "Titan", 2574.8), (608, "Iapetus", 734.3)],
         799: [(701, "Ariel", 578.9), (702, "Umbriel", 584.7), (703, "Titania", 788.9), (704, "Oberon", 761.4),
               (705, "Miranda", 235.8)],
         899: [(801, "Triton", 1352.6)],
         999: [(901, "Charon", 606.0)]}


def body_id(naif: int) -> str:
    return "moon:301" if naif == 301 else f"planet:{naif}"


def moon_list() -> list[tuple[int, str, int, float]]:
    return [(nid, name, parent, radius) for parent, items in MOONS.items() for nid, name, radius in items]


@lru_cache(maxsize=1)
@functools.lru_cache(maxsize=1)
def pck() -> dict[str, list[float]]:
    """Variables from the \\begindata blocks of the planetary constants kernel."""
    text = net.fetch(PCK_URL, max_age_h=None, suffix="tpc").decode("latin-1")
    out: dict[str, list[float]] = {}
    for block in text.split("\\begindata")[1:]:
        block = block.split("\\begintext")[0]
        # lists are in brackets; single values such as BODY4_MAX_PHASE_DEGREE are not
        for name, listed, single in re.findall(r"(BODY\d+_\w+)\s*=\s*(?:\(([^)]*)\)|([-+.\dDE]+))", block):
            out[name] = [float(v.replace("D", "E")) for v in (listed or single).replace(",", " ").split()]
    return out


def orientation(naif: int) -> dict | None:
    """IAU rotation model: pole RA/Dec and prime meridian W, with periodic terms."""
    k = pck()
    if f"BODY{naif}_POLE_RA" not in k:
        return None
    out = {"ra": k[f"BODY{naif}_POLE_RA"], "dec": k[f"BODY{naif}_POLE_DEC"], "pm": k[f"BODY{naif}_PM"]}
    system = naif // 100
    angles = k.get(f"BODY{system}_NUT_PREC_ANGLES")
    if angles and any(f"BODY{naif}_NUT_PREC_{s}" in k for s in ("RA", "DEC", "PM")):
        size = int(k.get(f"BODY{system}_MAX_PHASE_DEGREE", [1])[0]) + 1
        out["angles"] = [angles[i:i + size] for i in range(0, len(angles), size)]
        for key, name in (("nra", "RA"), ("ndec", "DEC"), ("npm", "PM")):
            out[key] = k.get(f"BODY{naif}_NUT_PREC_{name}", [])
    return out


def pole(naif: int, t: float) -> tuple[float, float] | None:
    """North pole right ascension and declination (J2000, degrees) at time t."""
    model = orientation(naif)
    if not model:
        return None
    big_t = t / 36525.0
    ra = sum(c * big_t ** i for i, c in enumerate(model["ra"]))
    dec = sum(c * big_t ** i for i, c in enumerate(model["dec"]))
    for i, poly in enumerate(model.get("angles", [])):
        angle = np.radians(sum(c * big_t ** k for k, c in enumerate(poly)))
        if i < len(model.get("nra", [])):
            ra += model["nra"][i] * np.sin(angle)
        if i < len(model.get("ndec", [])):
            dec += model["ndec"][i] * np.cos(angle)
    return float(ra % 360.0), float(dec)


def radii(naif: int) -> list[float] | None:
    return pck().get(f"BODY{naif}_RADII")


def heliocentric(eph_id: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DE441 states relative to the Sun, J2000 ecliptic, km and km/s."""
    eph = engine.ephemeris()
    pos, vel = np.zeros((len(t), 3)), np.zeros((len(t), 3))
    for i, x in enumerate(t):
        r, v, _ = eph.state(eph_id, float(x))
        rs, vs, _ = eph.state(10, float(x))
        pos[i], vel[i] = np.subtract(r, rs), np.subtract(v, vs)
    return pos @ TO_ECLIPTIC.T * jpl.AU_KM, vel @ TO_ECLIPTIC.T * jpl.AU_KM / 86400.0


def positions(t0: float, t1: float, samples: int = 400) -> dict:
    """Planet positions over a window, for interpolation in the viewer."""
    t = np.linspace(t0, t1, samples)
    fine = np.linspace(t0, t1, max(samples, int((t1 - t0) * 2) + 2))   # the Moon needs half-day steps
    bodies = {}
    for name, naif, eph_id, _, _ in PLANETS:
        if naif == 10:
            continue
        times = fine if naif == 301 else t
        p, v = heliocentric(eph_id, times)
        bodies[body_id(naif)] = {"t": np.round(times, 6).tolist(), "p": np.round(p, 1).tolist(),
                                    "v": np.round(v, 6).tolist()}
    return {"t0": t0, "t1": t1, "frame": "heliocentric J2000 ecliptic, km, km/s",
            "source": "JPL DE441 (planet barycentres beyond Earth)", "bodies": bodies}


def orbit_paths(t: float) -> dict:
    """One revolution of each planet about the Sun, sampled from DE441."""
    lo, hi = engine.ephemeris().coverage([10, 1, 2, 4, 5, 6, 7, 8, 9])
    periods = {199: 87.97, 299: 224.7, 399: 365.26, 499: 686.98, 599: 4332.6, 699: 10759.2, 799: 30688.5,
               899: 60182.0, 999: 90560.0}
    out = {}
    for name, naif, eph_id, _, _ in PLANETS:
        if naif not in periods:
            continue
        span = periods[naif]
        a, b = t - span / 2, t + span / 2
        a, b = max(a, lo + 1), min(b, hi - 1)      # outer planets: the kernel covers part of an orbit
        p, _ = heliocentric(eph_id, np.linspace(a, b, 361))
        out[f"planet:{naif}"] = np.round(p, 0).tolist()
    return out


def scene() -> dict:
    """Constants the viewer needs: sizes, spin, colours and which maps exist."""
    bodies = {}
    for name, naif, _, colour, texture in PLANETS:
        bodies[body_id(naif)] = {"name": name, "naif": naif, "radii": radii(naif), "color": colour,
                                 "spin": orientation(naif), "texture": texture}
    bodies["moon:301"]["parent"] = "planet:399"
    for naif, name, parent, radius in moon_list():
        bodies[f"moon:{naif}"] = {"name": name, "naif": naif, "parent": f"planet:{parent}",
                                  "radii": radii(naif) or [radius] * 3, "color": "#b0aaa2",
                                  "spin": orientation(naif), "texture": None}
    return {"bodies": bodies, "obliquity_rad": float(OBLIQUITY),
            "constants_source": "NAIF pck00011 (IAU WGCCRE), JPL DE441"}


# ------------------------------------------------------------------- textures
TREK = "https://trek.nasa.gov/tiles/{}/EQ/{}/1.0.0//default/default028mm/2/{}/{}.jpg"
TEXTURES = {
    "earth": {"credit": "NASA Blue Marble"},
    "night": {"url": "https://images-assets.nasa.gov/image/PIA02991/PIA02991~orig.jpg",
              "credit": "NASA/GSFC city lights (PIA02991)"},
    "moon": {"url": "https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/lroc_color_poles_2k.tif",
             "credit": "NASA/SVS, LRO camera mosaic"},
    "jupiter": {"url": "https://images-assets.nasa.gov/image/PIA07782/PIA07782~orig.jpg",
                "credit": "NASA/JPL/SSI Cassini map (PIA07782), clouds as in December 2000"},
    "mars": {"trek": ("Mars", "Mars_Viking_MDIM21_ClrMosaic_global_232m"), "credit": "NASA/USGS Viking mosaic"},
    "mercury": {"trek": ("Mercury", "Mercury_MESSENGER_MDIS_Basemap_BDR_Mosaic_Global_166m"),
                "credit": "NASA/JHUAPL MESSENGER monochrome mosaic"},
}


def texture(name: str, width: int = 2048) -> Path:
    """data/textures/<name>_<width>.jpg, equirectangular, longitude -180..180."""
    from PIL import Image

    if name not in TEXTURES:
        raise KeyError(name)
    path = ingest.DATA / f"textures/{name}_{width}.jpg"
    if path.exists():
        return path
    spec = TEXTURES[name]
    Image.MAX_IMAGE_PIXELS = None
    if name == "earth":
        image = Image.open(ingest.fetch_blue_marble())
    elif "trek" in spec:
        world, layer = spec["trek"]
        image = Image.new("RGB", (8 * 256, 4 * 256))
        for row in range(4):
            for col in range(8):
                tile = net.fetch(TREK.format(world, layer, row, col), max_age_h=None, suffix="jpg")
                image.paste(Image.open(io.BytesIO(tile)).convert("RGB"), (col * 256, row * 256))
    else:
        image = Image.open(io.BytesIO(net.fetch(spec["url"], max_age_h=None, suffix="img")))
    image = image.convert("RGB")
    if image.width > width:
        image = image.resize((width, width // 2), Image.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=88)
    return path
