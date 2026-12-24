"""Blender / Cycles scenes (blueprint section 11).

    blender --background --python viz/blender_thermal_scene.py -- --scene thermal
    python viz/blender_thermal_scene.py --scene flyby        # with the bpy module

Scenes
  thermal : per-facet temperature of rotating Apophis, recoil and YORP vectors.
  flyby   : 2029 encounter past a textured Earth, then the B-plane with the
            Line-of-Variations clones and resonant-return keyholes.
Data comes from viz/export_vtk_hdf5.py (.npz files, so no h5py is needed here).
Defaults are the blueprint's 3840x2160, 16-bit PNG, 128 samples, denoised.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "outputs/export"
sys.path.insert(0, str(ROOT / "viz"))
from blender_colours import INFERNO_SRGB  # noqa: E402
INFERNO = np.array(INFERNO_SRGB)
EARTH_RADIUS_KM = 6378.137
THREADS = 0   # 0 = all cores


# ----------------------------------------------------------------------- basics
def reset(width: int, height: int, samples: int, percentage: int = 100):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = percentage
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "16"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "Standard"   # keep colour-map values true
    device = "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                device = kind
                break
        except TypeError:
            continue
    scene.cycles.denoiser = "OPTIX" if device == "OPTIX" else "OPENIMAGEDENOISE"
    if THREADS:
        scene.render.threads_mode, scene.render.threads = "FIXED", THREADS
    print(f"render device: {device}, {width}x{height} @ {percentage}%, {samples} spp")
    return scene


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_world(star_density: float = 0.72):
    world = bpy.data.worlds.new("space")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 420.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = star_density
    ramp.color_ramp.elements[1].position = star_density + 0.06
    ramp.color_ramp.elements[0].color = (0, 0, 0, 1)
    ramp.color_ramp.elements[1].color = (0.8, 0.82, 0.9, 1)
    bg = nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(coord.outputs["Generated"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def emission_material(name: str, color, strength: float = 1.0, alpha: float = 1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    shader = em.outputs["Emission"]
    if alpha < 1.0:
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = alpha
        nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
        nt.links.new(shader, mix.inputs[2])
        shader = mix.outputs["Shader"]
    nt.links.new(shader, out.inputs["Surface"])
    return mat


def mesh_object(name: str, verts, faces, material=None, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
    me.update()
    if material:
        me.materials.append(material)
    for p in me.polygons:
        p.use_smooth = smooth
    return link(bpy.data.objects.new(name, me))


def polyline(name: str, points, radius: float, material):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 2
    sp = cu.splines.new("POLY")
    sp.points.add(len(points) - 1)
    for i, p in enumerate(points):
        sp.points[i].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
    cu.materials.append(material)
    return link(bpy.data.objects.new(name, cu))


def arrow(name: str, direction, start: float, length: float, radius: float, material):
    """Shaft and cone pointing along `direction`, from `start` to start+length."""
    d = Vector(direction).normalized()
    shaft = polyline(name + "_shaft", [d * start, d * (start + 0.8 * length)], radius, material)
    bpy.ops.mesh.primitive_cone_add(radius1=3 * radius, depth=0.2 * length, location=d * (start + 0.9 * length))
    cone = bpy.context.object
    cone.rotation_mode = "QUATERNION"
    cone.rotation_quaternion = d.to_track_quat("Z", "Y")
    cone.data.materials.append(material)
    return shaft, cone


def camera(location, target=(0, 0, 0), lens: float = 50.0, ortho_scale: float | None = None):
    cam = bpy.data.cameras.new("cam")
    cam.lens = lens
    if ortho_scale:
        cam.type, cam.ortho_scale = "ORTHO", ortho_scale
    cam.clip_start, cam.clip_end = 0.01, 10000.0
    obj = link(bpy.data.objects.new("cam", cam))
    aim(obj, location, target)
    bpy.context.scene.camera = obj
    return obj


def aim(obj, location, target, up=(0, 0, 1)):
    loc, tgt = Vector(location), Vector(target)
    z = (loc - tgt).normalized()
    x = Vector(up).cross(z)
    if x.length < 1e-6:
        x = Vector((1, 0, 0)).cross(z)
    x.normalize()
    obj.matrix_world = Matrix.Translation(loc) @ Matrix((x, z.cross(x), z)).transposed().to_4x4()


def sun_lamp(direction, strength: float = 3.0):
    light = bpy.data.lights.new("sun", "SUN")
    light.energy = strength
    light.angle = math.radians(0.53)
    obj = link(bpy.data.objects.new("sun", light))
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector(direction).normalized().to_track_quat("Z", "Y")
    return obj


# ------------------------------------------------------------------ colour maps
def colormap(values, lo: float, hi: float) -> np.ndarray:
    x = np.clip((np.asarray(values) - lo) / (hi - lo), 0, 1) * (len(INFERNO) - 1)
    i = np.minimum(x.astype(int), len(INFERNO) - 2)
    f = (x - i)[:, None]
    srgb = INFERNO[i] * (1 - f) + INFERNO[i + 1] * f
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)   # to linear


def face_colour_material(attr: str):
    mat = bpy.data.materials.new("thermal")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = attr
    em = nt.nodes.new("ShaderNodeEmission")
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.88
    nt.links.new(at.outputs["Color"], em.inputs["Color"])
    nt.links.new(at.outputs["Color"], diff.inputs["Color"])
    nt.links.new(diff.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


# ----------------------------------------------------------------- thermal scene
def thermal_scene(args, out: Path) -> list[dict]:
    d = np.load(EXPORT / "thermal.npz")
    scale = 10.0   # Blender units per km
    verts, faces, temp = d["vertices_km"] * scale, d["faces"], d["temperature_K"]
    scene = reset(args.width, args.height, args.samples, args.percentage)
    make_world()
    obj = mesh_object("apophis", verts[0], faces, face_colour_material("temp_colour"))
    attr = obj.data.attributes.new("temp_colour", "FLOAT_COLOR", "FACE")

    sun = Vector(d["sun_direction"]).normalized()
    pole = Vector(d["pole"]).normalized()
    side = sun.cross(pole).normalized()
    view = (sun * 0.55 + side * 0.8 + pole * 0.25).normalized()
    camera(view * 17.0, (0, 0, 0), lens=60)
    sun_lamp(sun, 2.0)
    radius = float(np.linalg.norm(verts[0], axis=1).max())
    arrow("sunward", sun, radius * 1.15, 1.3, 0.025, emission_material("sun_m", (1.0, 0.75, 0.1)))
    arrow("spin", pole, radius * 1.05, 0.6, 0.018, emission_material("pole_m", (0.6, 0.6, 0.6)))
    recoil_mat = emission_material("recoil_m", (0.9, 0.95, 1.0))
    yorp_mat = emission_material("yorp_m", (0.05, 0.8, 0.9))
    force, torque = d["recoil_force_N"], d["yorp_torque_Nm"]
    fmax = np.linalg.norm(force, axis=1).max()
    tmax = np.linalg.norm(torque, axis=1).max()

    meta, arrows = [], []
    total = len(temp)
    frames = range(total) if args.frames is None else np.linspace(0, total - 1, args.frames).astype(int)
    for n, k in enumerate(frames):
        obj.data.vertices.foreach_set("co", verts[k].astype(np.float32).ravel())
        rgba = np.ones((len(faces), 4), np.float32)
        rgba[:, :3] = colormap(temp[k], args.tmin, args.tmax)
        attr = obj.data.attributes["temp_colour"]
        attr.data.foreach_set("color", rgba.ravel())
        obj.data.update()
        for a in arrows:
            bpy.data.objects.remove(a)
        arrows = [*arrow("recoil", force[k], radius * 1.15, 0.4 + 0.9 * np.linalg.norm(force[k]) / fmax, 0.03,
                         recoil_mat),
                  *arrow("yorp", torque[k], radius * 1.15, 0.4 + 0.9 * np.linalg.norm(torque[k]) / tmax, 0.018,
                         yorp_mat)]
        render(scene, out, n)
        meta.append({"frame": n, "hours": float(d["hours"][k]), "r_au": float(d["r_au"]),
                     "T_min_K": float(temp[k].min()), "T_max_K": float(temp[k].max()),
                     "recoil_N": float(np.linalg.norm(force[k])), "yorp_Nm": float(np.linalg.norm(torque[k])),
                     "tmin": args.tmin, "tmax": args.tmax})
    return meta


# ------------------------------------------------------------------ flyby scene
def uv_sphere(name: str, radius: float, material, nu: int = 160, nv: int = 80):
    """Sphere with equirectangular UVs: u = (lon+180)/360, v = (lat+90)/180."""
    lon = np.linspace(-np.pi, np.pi, nu + 1)
    lat = np.linspace(-np.pi / 2, np.pi / 2, nv + 1)
    lo, la = np.meshgrid(lon, lat)
    verts = radius * np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1).reshape(-1, 3)
    faces, uvs = [], []
    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i
            faces.append((a, a + 1, a + nu + 2, a + nu + 1))
            u0, u1, v0, v1 = i / nu, (i + 1) / nu, j / nv, (j + 1) / nv
            uvs.extend([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
    obj = mesh_object(name, verts, faces, material, smooth=True)
    layer = obj.data.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", np.array(uvs, np.float32).ravel())
    return obj


def earth_material():
    mat = bpy.data.materials.new("earth")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.85
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(ROOT / "data/textures/blue_marble.jpg"))
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 0.09
    return mat


def cloud_material():
    """Procedural cloud cover (no observed cloud map is bundled)."""
    mat = bpy.data.materials.new("clouds")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 9.0
    noise.inputs["Roughness"].default_value = 0.68
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.50
    ramp.color_ramp.elements[1].position = 0.72
    white = nt.nodes.new("ShaderNodeBsdfDiffuse")
    white.inputs["Color"].default_value = (0.85, 0.87, 0.9, 1)
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["Fac"])
    nt.links.new(clear.outputs["BSDF"], mix.inputs[1])
    nt.links.new(white.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def quat_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def flyby_scene(args, out: Path) -> list[dict]:
    d = np.load(EXPORT / "flyby_2029.npz")
    b = np.load(EXPORT / "bplane.npz")
    shape = np.load(EXPORT / "thermal.npz")
    re = EARTH_RADIUS_KM
    pos = d["apophis_geocentric_km"] / re
    t = d["t_tdb_days_j2000"]
    ca = int(np.argmin(d["range_km"]))
    s_hat, xi_hat, zeta_hat = d["bplane_s_hat"], d["bplane_xi_hat"], d["bplane_zeta_hat"]

    scene = reset(args.width, args.height, args.samples, args.percentage)
    make_world()
    earth = uv_sphere("earth", 1.0, earth_material())
    clouds = uv_sphere("clouds", 1.012, cloud_material(), 120, 60)
    sun = sun_lamp(d["sun_direction"][ca], 3.5)
    polyline("path", pos, 0.022, emission_material("path_m", (1.0, 0.45, 0.1), 1.6))
    ring = [(42164.0 / re * math.cos(a), 42164.0 / re * math.sin(a), 0.0) for a in np.linspace(0, 2 * math.pi, 361)]
    polyline("geo_ring", ring, 0.012, emission_material("geo_m", (0.15, 0.55, 0.9), 0.8))

    # Apophis, enlarged so that it can be seen at all
    base = shape["vertices_km"][0]
    enlarge = 0.28 / (0.17 / re)
    rock = bpy.data.materials.new("rock")
    rock.use_nodes = True
    rock.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.35, 0.3, 0.26, 1)
    rock.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    # body-frame vertices: undo the solver's orientation of frame 0
    body = base - base.mean(axis=0)
    apophis = mesh_object("apophis", body / re * enlarge, shape["faces"], rock)

    # B-plane: semi-transparent grid through the geocentre, normal = s_hat
    def bp(xi_km, zeta_km):
        return (xi_km * xi_hat + zeta_km * zeta_hat) / re

    size = 62000.0
    plane = mesh_object("bplane", [bp(-size, -size), bp(size, -size), bp(size, size), bp(-size, size)],
                        [(0, 1, 2, 3)], emission_material("plane_m", (0.1, 0.35, 0.75), 0.6, alpha=0.07))
    grid_m = emission_material("grid_m", (0.2, 0.5, 0.9), 0.7, alpha=0.5)
    grid = [polyline(f"g{i}a", [bp(v, -size), bp(v, size)], 0.006, grid_m) for i, v in
            enumerate(np.arange(-60000, 60001, 10000))]
    grid += [polyline(f"g{i}b", [bp(-size, v), bp(size, v)], 0.006, grid_m) for i, v in
             enumerate(np.arange(-60000, 60001, 10000))]
    rc = float(d["capture_radius_km"])
    grid.append(polyline("capture", [bp(rc * math.cos(a), rc * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 241)],
                         0.02, emission_material("capture_m", (1.0, 0.25, 0.2))))

    # Line-of-Variations clones, coloured by how close they come back
    order = np.argsort(b["zeta_km"])
    xi, zeta, later = b["xi_km"][order], b["zeta_km"][order], b["later_distance_km"][order]
    offset = 0.03   # drawn just off the grid
    pts = np.array([bp(x, z) for x, z in zip(xi, zeta)]) - offset * s_hat
    lov = [polyline("lov", pts[:: max(1, len(pts) // 600)], 0.028, emission_material("lov_m", (0.95, 0.95, 0.95)))]
    near = np.flatnonzero(later < 0.02 * 149_597_870.7)[::6]
    for j, i in enumerate(near[:120]):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.05, location=tuple(pts[i]))
        bpy.context.object.data.materials.append(emission_material(f"close{j}", (1.0, 0.8, 0.1)))
        lov.append(bpy.context.object)
    hole_m = emission_material("hole_m", (1.0, 0.05, 0.4), 3.0)
    for j, (hx, hz, width_m, year) in enumerate(b["keyholes"]):
        c = bp(hx, hz) - 2 * offset * s_hat
        half = xi_hat * 2200.0 / re
        lov.append(polyline(f"keyhole{j}", [c - half, c + half], 0.04, hole_m))

    frames = args.frames or 360
    n_fly = int(round(frames * 0.65))
    hour = 1.0 / 24.0
    # slow down near closest approach
    u = np.linspace(-1, 1, n_fly)
    times = t[ca] + 7.0 * hour * (0.35 * u + 0.65 * u ** 3)
    cam = camera((0, -40, 15), (0, 0, 0), lens=55)
    normal = Vector(-s_hat)
    zeta_v = Vector(zeta_hat)
    meta = []
    north = Vector((0, 0, 1))
    orbit_n = Vector(np.cross(pos[ca], d["apophis_geocentric_velocity_km_s"][ca])).normalized()
    if orbit_n.dot(north) < 0:
        orbit_n = -orbit_n
    start_dir = (orbit_n * 0.85 + Vector(d["sun_direction"][ca]) * 0.55).normalized()

    def interp(table, x):
        return np.array([np.interp(x, t, table[:, k]) for k in range(table.shape[1])])

    for n in range(frames):
        if n < n_fly:
            x = times[n]
            grid_alpha = False
        else:
            x = t[ca]
            grid_alpha = True
        p = interp(pos, x)
        i = int(np.argmin(np.abs(t - x)))
        apophis.location = tuple(p)
        apophis.rotation_mode = "QUATERNION"
        apophis.rotation_quaternion = tuple(d["attitude_quaternion_body_to_icrf"][i])
        m = d["gmst_like_earth_matrix"][i]           # r_icrf = M r_itrs
        for sphere in (earth, clouds):
            sphere.matrix_world = Matrix([[*row, 0.0] for row in m] + [[0, 0, 0, 1]])
        for obj in [plane, *grid, *lov]:
            obj.hide_render = not grid_alpha
        if n < n_fly:
            w = n / max(1, n_fly - 1)
            direction = (Matrix.Rotation(math.radians(-18 + 36 * w), 3, orbit_n) @ start_dir).normalized()
            aim(cam, direction * (28.0 - 7.0 * math.sin(math.pi * w)), (0, 0, 0), up=orbit_n)
            cam.data.lens = 55
        else:
            w = (n - n_fly) / max(1, frames - n_fly - 1)
            ease = w * w * (3 - 2 * w)
            target = Vector(bp(float(d["bplane_xi_km"]), float(d["bplane_zeta_km"]))) * min(1.0, 1.4 * ease)
            direction = (start_dir.lerp(normal, min(1.0, 2.0 * ease))).normalized()
            distance = 28.0 + (36.0 * min(ease * 2, 1.0)) - 57.0 * max(0.0, ease - 0.5) * 2
            aim(cam, target + direction * max(distance, 7.5), target, up=zeta_v)
            cam.data.lens = 55
        labels = []
        if n >= n_fly + 0.75 * (frames - n_fly):
            bpy.context.view_layer.update()
            for hx, hz, width_m, year in b["keyholes"]:
                c = Vector(bp(hx, hz) - 2 * offset * s_hat)
                v = world_to_camera_view(scene, cam, c - Vector(xi_hat * 2200.0 / re))
                w2 = world_to_camera_view(scene, cam, c + Vector(xi_hat * 2200.0 / re))
                far = v if v.x > w2.x else w2
                labels.append({"x": float(far.x), "y": float(1 - far.y),
                               "text": f"{int(year)} keyhole, {width_m:.0f} m wide"})
        if args.only and n not in args.only:        # stills: render chosen moments only
            continue
        render(scene, out, n)
        meta.append({"labels": labels, "frame": n, "jd_tdb": float(x + 2451545.0),
                     "range_km": float(np.linalg.norm(p) * re), "speed_km_s": float(np.interp(x, t, d["speed_km_s"])),
                     "ratio_1pn": float(np.interp(x, t, d["acceleration_ratio_1pn"])),
                     "yarkovsky_drift_m": float(np.interp(x, t, d["yarkovsky_drift_m"])),
                     "phase": "encounter" if n < n_fly else "B-plane and keyholes", "enlarge": enlarge})
    return meta


def render(scene, out: Path, index: int) -> None:
    scene.render.filepath = str(out / f"frame_{index:05d}.png")
    bpy.ops.render.render(write_still=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=["thermal", "flyby"], default="thermal")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--percentage", type=int, default=100, help="resolution percentage for previews")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--only", type=lambda text: {int(v) for v in text.split(",")}, default=None,
                    help="flyby: render just these frame numbers of the animation, e.g. 88,236,299")
    ap.add_argument("--tmin", type=float, default=150.0)
    ap.add_argument("--tmax", type=float, default=380.0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args(argv)
    global THREADS
    THREADS = args.threads
    out = args.out or ROOT / f"outputs/render/{args.scene}"
    out.mkdir(parents=True, exist_ok=True)
    meta = {"thermal": thermal_scene, "flyby": flyby_scene}[args.scene](args, out)
    (out / "frames.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(meta)} frames -> {out}")


if __name__ == "__main__":
    main()
