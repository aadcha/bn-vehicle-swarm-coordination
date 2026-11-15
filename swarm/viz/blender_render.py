"""Headless Blender 4.x/5.x Apple Silicon Metal photorealistic urban weaving renderer.

This module functions seamlessly in two Python runtimes:
1. Inside the project virtualenv (``from swarm.viz.blender_render import render_blender_scene``),
   where it validates configuration, invokes headless ``blender --background --factory-startup``,
   and returns a structured render manifest with MP4 + high-resolution PNG paths and timings.
2. Directly inside Blender's bundled ``bpy`` Python interpreter when invoked as a script:
   ``blender --background --factory-startup --python swarm/viz/blender_render.py -- ...``

All 3D vehicle rigs match simulation collider geometry (``length_m``, ``width_m``, ``wheelbase_m``)
1:1 so close-pass signal-free intersection weaving renders with exact physical clearances and zero
mesh clipping.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Literal, Mapping, Sequence

CameraPreset = Literal[
    "intersection_weave_corner",
    "intersection_overhead_angle",
    "street_chase_weave",
    "city_hero_orbit",
]

TimeOfDayPreset = Literal[
    "golden_afternoon",
    "crisp_daylight",
    "dusk_twilight",
]

VALID_RENDER_CAMERAS: tuple[str, ...] = (
    "intersection_weave_corner",
    "intersection_overhead_angle",
    "street_chase_weave",
    "city_hero_orbit",
)

VALID_TIME_OF_DAY: tuple[str, ...] = (
    "golden_afternoon",
    "crisp_daylight",
    "dusk_twilight",
)


@dataclass(frozen=True)
class BlenderRenderConfig:
    """Configuration for headless Blender Cycles rendering on Apple Silicon Metal."""

    camera_preset: CameraPreset = "intersection_weave_corner"
    resolution_x: int = 1920
    resolution_y: int = 1080
    samples: int = 48
    still_samples: int = 96
    render_video: bool = True
    render_stills: bool = True
    still_frames: tuple[int, ...] = ()
    motion_blur: bool = True
    motion_blur_shutter: float = 0.35
    use_dof: bool = True
    fstop: float = 4.0
    weather_override: Literal["dry", "wet"] | None = None
    time_of_day: TimeOfDayPreset = "golden_afternoon"
    show_dbn_arcs: bool = False
    max_bounces: int = 6
    prefer_gpu: bool = True
    save_blend_file: bool = False
    blender_executable: str | None = None
    timeout_s: float = 1800.0

    def __post_init__(self) -> None:
        if self.camera_preset not in VALID_RENDER_CAMERAS:
            raise ValueError(
                f"camera_preset must be one of {VALID_RENDER_CAMERAS}, got {self.camera_preset!r}."
            )
        if self.time_of_day not in VALID_TIME_OF_DAY:
            raise ValueError(
                f"time_of_day must be one of {VALID_TIME_OF_DAY}, got {self.time_of_day!r}."
            )
        if self.resolution_x < 64 or self.resolution_y < 64:
            raise ValueError(
                f"Resolution must be >= 64x64, got {self.resolution_x}x{self.resolution_y}."
            )
        if self.samples < 1 or self.still_samples < 1:
            raise ValueError("Cycles sample counts must be >= 1.")
        if self.weather_override is not None and self.weather_override not in ("dry", "wet"):
            raise ValueError(
                f"weather_override must be None, 'dry', or 'wet', got {self.weather_override!r}."
            )


def resolve_blender_executable(explicit_path: str | Path | None = None) -> Path:
    """Locate an installed macOS / POSIX Blender 4.x/5.x binary."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path).expanduser())
    env_bin = os.environ.get("BLENDER_BIN", "").strip()
    if env_bin:
        candidates.append(Path(env_bin).expanduser())

    candidates.extend(
        [
            Path.home() / "Applications" / "Blender.app" / "Contents" / "MacOS" / "Blender",
            Path("/Applications/Blender.app/Contents/MacOS/Blender"),
            Path("/opt/homebrew/bin/blender"),
            Path("/usr/local/bin/blender"),
        ]
    )
    which_hit = shutil.which("blender")
    if which_hit:
        candidates.append(Path(which_hit))

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    raise FileNotFoundError(
        "Blender executable not found. Install Blender 4.x/5.x to ~/Applications/Blender.app "
        "or set BLENDER_BIN=/path/to/Blender."
    )


def render_blender_scene(
    export_package_or_path: Mapping[str, Any] | Path | str,
    output_dir: Path | str,
    *,
    config: BlenderRenderConfig = BlenderRenderConfig(),
) -> dict[str, Any]:
    """Render an exported 60 fps Blender city + trajectory package via headless Metal Cycles.

    Parameters
    ----------
    export_package_or_path:
        Either an in-memory dictionary returned by ``export_blender_package(...)`` or a path
        to its serialized JSON file.
    output_dir:
        Destination directory where rendered PNG stills, 60 fps H.264 MP4 video, and
        ``render_manifest.json`` will be written.
    config:
        ``BlenderRenderConfig`` controlling resolution, samples, camera rig, lighting, and weather.
    """
    blender_bin = resolve_blender_executable(config.blender_executable)
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cleanup_pkg_path: Path | None = None
    if isinstance(export_package_or_path, (str, Path)):
        pkg_path = Path(export_package_or_path).expanduser().resolve()
        if not pkg_path.is_file():
            raise FileNotFoundError(f"Blender export package JSON does not exist: {pkg_path}")
    else:
        fd, tmp_name = tempfile.mkstemp(prefix="blender_pkg_", suffix=".json", dir=str(out_dir))
        os.close(fd)
        pkg_path = Path(tmp_name)
        pkg_path.write_text(
            json.dumps(dict(export_package_or_path), separators=(",", ":")),
            encoding="utf-8",
        )
        cleanup_pkg_path = pkg_path

    cfg_dict = asdict(config)
    cfg_dict["still_frames"] = list(config.still_frames)
    manifest_path = out_dir / f"render_manifest_{config.camera_preset}.json"

    script_path = Path(__file__).resolve()
    cmd = [
        str(blender_bin),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script_path),
        "--",
        "--package",
        str(pkg_path),
        "--output-dir",
        str(out_dir),
        "--manifest-path",
        str(manifest_path),
        "--config-json",
        json.dumps(cfg_dict, separators=(",", ":")),
    ]

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=float(config.timeout_s),
            check=False,
        )
    finally:
        if cleanup_pkg_path is not None and cleanup_pkg_path.exists():
            cleanup_pkg_path.unlink()

    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        tail_out = "\n".join((proc.stdout or "").splitlines()[-40:])
        tail_err = "\n".join((proc.stderr or "").splitlines()[-40:])
        raise RuntimeError(
            f"Headless Blender render failed (exit {proc.returncode}) after {wall_s:.2f}s.\n"
            f"STDOUT tail:\n{tail_out}\nSTDERR tail:\n{tail_err}"
        )

    if not manifest_path.is_file():
        raise RuntimeError(
            f"Blender exited 0 but did not write expected manifest at {manifest_path}."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["total_subprocess_wall_s"] = round(wall_s, 3)
    return manifest


# ==============================================================================
# Pure Geometry Helpers (Testable in both .venv and Blender bpy)
# ==============================================================================


def _hash01(key: str) -> float:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float((1 << 64) - 1)


def compute_ackermann_knuckle_angles(
    steer_center_rad: float,
    wheelbase_m: float,
    track_width_m: float,
) -> tuple[float, float]:
    """Compute exact (left_steer_rad, right_steer_rad) inner/outer Ackermann wheel angles."""
    if abs(steer_center_rad) < 1e-6 or wheelbase_m <= 1e-3:
        return 0.0, 0.0
    tan_d = math.tan(steer_center_rad)
    if abs(tan_d) < 1e-7:
        return 0.0, 0.0
    turn_radius = wheelbase_m / tan_d
    half_track = 0.5 * track_width_m
    denom_l = turn_radius - half_track
    denom_r = turn_radius + half_track
    if abs(denom_l) < 0.15:
        denom_l = math.copysign(0.15, denom_l if denom_l != 0.0 else 1.0)
    if abs(denom_r) < 0.15:
        denom_r = math.copysign(0.15, denom_r if denom_r != 0.0 else 1.0)
    ang_l = math.atan(wheelbase_m / denom_l)
    ang_r = math.atan(wheelbase_m / denom_r)
    return max(-0.72, min(0.72, ang_l)), max(-0.72, min(0.72, ang_r))


def _point_in_poly_2d(px: float, py: float, poly: Sequence[Sequence[float]]) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _signed_area_2d(poly: Sequence[tuple[float, float]]) -> float:
    acc = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def _triangulate_polygon_2d(pts_raw: Sequence[Sequence[float]]) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Robust concave 2D polygon triangulation using Blender's native libtess2 tessellator when available."""
    pts: list[tuple[float, float]] = []
    for p in pts_raw:
        xy = (float(p[0]), float(p[1]))
        if not pts or math.hypot(xy[0] - pts[-1][0], xy[1] - pts[-1][1]) > 1e-4:
            pts.append(xy)
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-4:
        pts.pop()
    if len(pts) < 3:
        return pts, []

    if _signed_area_2d(pts) < 0.0:
        pts.reverse()

    def _cross(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    if importlib.util.find_spec("mathutils") is not None:
        from mathutils import Vector
        from mathutils.geometry import tessellate_polygon

        raw_tris = tessellate_polygon([[Vector((px, py, 0.0)) for px, py in pts]])
        tris_out: list[tuple[int, int, int]] = []
        for i0, i1, i2 in raw_tris:
            ax, ay = pts[i0]
            bx, by = pts[i1]
            cx, cy = pts[i2]
            if _cross(ax, ay, bx, by, cx, cy) < 0.0:
                tris_out.append((int(i0), int(i2), int(i1)))
            else:
                tris_out.append((int(i0), int(i1), int(i2)))
        return pts, tris_out

    idxs = list(range(len(pts)))
    tris: list[tuple[int, int, int]] = []

    def _pt_in_tri(
        px: float,
        py: float,
        ax: float,
        ay: float,
        bx: float,
        by: float,
        cx: float,
        cy: float,
    ) -> bool:
        c1 = _cross(ax, ay, bx, by, px, py)
        c2 = _cross(bx, by, cx, cy, px, py)
        c3 = _cross(cx, cy, ax, ay, px, py)
        return (c1 >= -1e-7) and (c2 >= -1e-7) and (c3 >= -1e-7)

    guard = 0
    max_guard = len(idxs) * len(idxs) + 16
    while len(idxs) > 3 and guard < max_guard:
        guard += 1
        ear_found = False
        m = len(idxs)
        for k in range(m):
            i_prev = idxs[(k - 1) % m]
            i_curr = idxs[k]
            i_next = idxs[(k + 1) % m]
            ax, ay = pts[i_prev]
            bx, by = pts[i_curr]
            cx, cy = pts[i_next]
            if _cross(ax, ay, bx, by, cx, cy) <= 1e-7:
                continue
            has_intruder = False
            for idx_other in idxs:
                if idx_other in (i_prev, i_curr, i_next):
                    continue
                ox, oy = pts[idx_other]
                if _pt_in_tri(ox, oy, ax, ay, bx, by, cx, cy):
                    has_intruder = True
                    break
            if not has_intruder:
                tris.append((i_prev, i_curr, i_next))
                idxs.pop(k)
                ear_found = True
                break
        if not ear_found:
            # Fallback fan triangulation if self-touching OSM polygon edge occurs
            root = idxs[0]
            for k in range(1, len(idxs) - 1):
                tris.append((root, idxs[k], idxs[k + 1]))
            return pts, tris

    if len(idxs) == 3:
        tris.append((idxs[0], idxs[1], idxs[2]))
    return pts, tris


def _ribbon_quad_strip(
    centerline_xy: Sequence[Sequence[float]],
    width_m: float,
    z_m: float,
    origin_xy: tuple[float, float],
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int, int]], list[tuple[float, float]]]:
    """Generate smooth mitered 3D ribbon vertices, quads, and metric UVs (u_across, v_along)."""
    pts: list[tuple[float, float]] = []
    ox, oy = origin_xy
    for p in centerline_xy:
        xy = (float(p[0]) - ox, float(p[1]) - oy)
        if not pts or math.hypot(xy[0] - pts[-1][0], xy[1] - pts[-1][1]) > 1e-3:
            pts.append(xy)
    if len(pts) < 2 or width_m <= 1e-4:
        return [], [], []

    half_w = 0.5 * width_m
    seg_normals: list[tuple[float, float]] = []
    seg_lens: list[float] = []
    for i in range(len(pts) - 1):
        dx = pts[i + 1][0] - pts[i][0]
        dy = pts[i + 1][1] - pts[i][1]
        seg_l = max(1e-6, math.hypot(dx, dy))
        seg_lens.append(seg_l)
        seg_normals.append((-dy / seg_l, dx / seg_l))

    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    s_cum = 0.0
    for i, (px, py) in enumerate(pts):
        if i == 0:
            nx, ny = seg_normals[0]
        elif i == len(pts) - 1:
            nx, ny = seg_normals[-1]
        else:
            nx = seg_normals[i - 1][0] + seg_normals[i][0]
            ny = seg_normals[i - 1][1] + seg_normals[i][1]
            n_len = math.hypot(nx, ny)
            if n_len < 1e-4:
                nx, ny = seg_normals[i]
            else:
                nx /= n_len
                ny /= n_len
                dot = max(0.42, nx * seg_normals[i][0] + ny * seg_normals[i][1])
                nx /= dot
                ny /= dot

        verts.append((px - nx * half_w, py - ny * half_w, z_m))
        verts.append((px + nx * half_w, py + ny * half_w, z_m))
        uvs.append((0.0, s_cum))
        uvs.append((width_m, s_cum))
        if i < len(seg_lens):
            s_cum += seg_lens[i]

    faces: list[tuple[int, int, int, int]] = []
    for i in range(len(pts) - 1):
        v0 = 2 * i
        v1 = 2 * i + 1
        v2 = 2 * (i + 1) + 1
        v3 = 2 * (i + 1)
        # CCW upward normal: right_i -> right_{i+1} -> left_{i+1} -> left_i
        faces.append((v0, v3, v2, v1))
    return verts, faces, uvs


# ==============================================================================
# Automotive Paint Palette (Linear RGB for AgX Physically-Based Rendering)
# ==============================================================================

_AV_PAINT_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.024, 0.028, 0.036),  # Charcoal
    (0.018, 0.052, 0.148),  # Deep Midnight Navy
    (0.068, 0.078, 0.096),  # Graphite Metallic
    (0.036, 0.082, 0.138),  # Muted Slate Blue
    (0.115, 0.126, 0.142),  # Dark Slate Grey
    (0.215, 0.232, 0.255),  # Brushed Silver
    (0.045, 0.050, 0.058),  # Gunmetal Charcoal
    (0.475, 0.488, 0.505),  # Pearl White
)

_HUMAN_PAINT_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.028, 0.031, 0.036),  # Obsidian Charcoal
    (0.215, 0.024, 0.028),  # Deep Burgundy Metallic
    (0.024, 0.064, 0.148),  # Sapphire Navy
    (0.155, 0.162, 0.174),  # Titanium Slate Grey
    (0.275, 0.252, 0.215),  # Warm Champagne Quartz
    (0.028, 0.088, 0.056),  # British Racing Forest
    (0.455, 0.465, 0.480),  # Pearl White
)


def _select_vehicle_paint_rgb(veh_spec: Mapping[str, Any]) -> tuple[float, float, float]:
    if bool(veh_spec.get("is_emergency", False)):
        return (0.72, 0.74, 0.77)  # High-visibility emergency white-silver base
    v_cls = str(veh_spec.get("vehicle_class", "sedan"))
    vid_str = str(veh_spec.get("id", "veh"))
    raw_seed = veh_spec.get("paint_seed")
    seed = (
        (float(raw_seed) + 0.6180339887 * _hash01(f"paint_mix:{vid_str}")) % 1.0
        if raw_seed is not None
        else _hash01(f"paint_id:{vid_str}")
    )
    if v_cls == "transit_bus":
        return (0.045, 0.145, 0.285) if seed < 0.65 else (0.22, 0.25, 0.29)
    if v_cls == "delivery_van":
        if seed < 0.38:
            return (0.095, 0.110, 0.135)  # Fleet dark slate
        if seed < 0.72:
            return (0.210, 0.225, 0.245)  # Brushed fleet silver
        return (0.460, 0.472, 0.488)      # Commercial pearl white
    if bool(veh_spec.get("is_av", True)):
        idx = int(seed * len(_AV_PAINT_PALETTE)) % len(_AV_PAINT_PALETTE)
        return _AV_PAINT_PALETTE[idx]
    idx = int(seed * len(_HUMAN_PAINT_PALETTE)) % len(_HUMAN_PAINT_PALETTE)
    return _HUMAN_PAINT_PALETTE[idx]


# ==============================================================================
# Blender bpy Scene Construction & Metal Cycles Pipeline
# ==============================================================================


def _run_inside_blender(
    package_path: Path,
    output_dir: Path,
    manifest_path: Path,
    config: BlenderRenderConfig,
) -> None:
    """Execute full 3D urban scene build, C^2 animation baking, and Metal Cycles render inside bpy."""
    import addon_utils
    import bmesh
    import bpy
    from mathutils import Vector

    t_build_start = time.perf_counter()
    package = json.loads(package_path.read_text(encoding="utf-8"))

    # Keep Cycles add-on loaded (--factory-startup is already clean; remove default Cube/Light/Camera)
    addon_utils.enable("cycles", default_set=True)
    for obj_init in list(bpy.data.objects):
        bpy.data.objects.remove(obj_init, do_unlink=True)
    for mesh_init in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh_init, do_unlink=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    fps = int(package.get("fps", 60))
    frame_count = max(2, int(package.get("frame_count", 2)))
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = frame_count

    origin_raw = package.get("world_origin_xy") or [0.0, 0.0]
    origin_xy = (float(origin_raw[0]), float(origin_raw[1]))
    weather_surface = config.weather_override or str(package.get("weather_surface", "dry"))
    is_wet = weather_surface == "wet"
    is_signal_free = bool(package.get("is_signal_free", True))

    # 1. Configure Cycles + Apple Silicon Metal GPU + MetalRT + OIDN GPU + AgX
    gpu_info = _configure_cycles_metal(scene, config)

    # 2. Build physically-based PBR material library
    mats = _build_material_library(bpy, is_wet=is_wet, time_of_day=config.time_of_day)

    # 3. Configure physical Nishita sky, directional sun shadow lamp, and compositor glare
    _setup_world_sky_and_sun(bpy, scene, config.time_of_day, is_wet=is_wet)
    _setup_compositor(bpy, scene)

    # Create organized Blender collections
    root_col = scene.collection
    col_city = bpy.data.collections.new("CityEnvironment")
    col_props = bpy.data.collections.new("UrbanProps")
    col_vehicles = bpy.data.collections.new("Vehicles")
    col_peds = bpy.data.collections.new("Pedestrians")
    col_dbn = bpy.data.collections.new("CausalDBN")
    for c in (col_city, col_props, col_vehicles, col_peds, col_dbn):
        root_col.children.link(c)

    # 4. Build urban streetscape: roads, junctions, markings, curbs, sidewalks, trees, lamps, OSM buildings
    city_data = package["scene"]
    _build_city_environment(
        bpy=bpy,
        bmesh=bmesh,
        col_city=col_city,
        col_props=col_props,
        city_data=city_data,
        closed_lanes=list(package.get("closed_lanes") or ()),
        tls_by_frame=list(package.get("tls_by_frame") or ()),
        origin_xy=origin_xy,
        is_signal_free=is_signal_free,
        time_of_day=config.time_of_day,
        mats=mats,
        frame_count=frame_count,
    )

    # 5. Build shared wheel mesh cache + 1:1 collider-exact multi-class animated vehicles
    vehicles_list = list(package.get("vehicles") or ())
    _spawn_and_animate_vehicles(
        bpy=bpy,
        bmesh=bmesh,
        col_vehicles=col_vehicles,
        vehicles_list=vehicles_list,
        origin_xy=origin_xy,
        fps=fps,
        frame_count=frame_count,
        mats=mats,
    )

    # 6. Build and animate 3D walking pedestrians on sidewalks/crosswalks
    pedestrians_list = list(package.get("pedestrians") or ())
    _spawn_and_animate_pedestrians(
        bpy=bpy,
        bmesh=bmesh,
        col_peds=col_peds,
        pedestrians_list=pedestrians_list,
        origin_xy=origin_xy,
        frame_count=frame_count,
        mats=mats,
    )

    # 7. Optional toggleable 3D Bezier curves for active Neural DBN causal edges
    dbn_frames = list(package.get("dbn_arcs_by_frame") or ())
    if config.show_dbn_arcs and dbn_frames:
        _setup_animated_dbn_arcs(
            bpy=bpy,
            col_dbn=col_dbn,
            dbn_frames=dbn_frames,
            origin_xy=origin_xy,
            mats=mats,
        )

    # 8. Build automated intersection-weaving camera rig with building sightline safety check
    cam_obj = _setup_camera_rig(
        bpy=bpy,
        Vector=Vector,
        scene=scene,
        root_col=root_col,
        package=package,
        origin_xy=origin_xy,
        frame_count=frame_count,
        config=config,
    )
    scene.camera = cam_obj

    if config.save_blend_file:
        blend_out = output_dir / f"{package.get('scenario_id', 'scene')}_{config.camera_preset}.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    t_build_s = time.perf_counter() - t_build_start

    # 9. Render high-res PNG stills first (fast visual QA & crisp showcase frames)
    still_paths: list[str] = []
    still_timings_s: list[float] = []
    if config.render_stills:
        if config.still_frames:
            target_stills = sorted(
                {max(1, min(frame_count, int(f))) for f in config.still_frames}
            )
        elif frame_count <= 4:
            target_stills = [1, frame_count]
        else:
            hero_pk = int((package.get("hero_focus") or {}).get("peak_frame_1b", round(0.50 * frame_count)))
            target_stills = sorted(
                {
                    max(1, int(round(0.20 * frame_count))),
                    max(1, min(frame_count, hero_pk)),
                    max(1, int(round(0.80 * frame_count))),
                }
            )

        stills_dir = output_dir / "stills"
        stills_dir.mkdir(parents=True, exist_ok=True)
        scene.cycles.samples = int(config.still_samples)
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"

        for f_num in target_stills:
            scene.frame_set(f_num)
            png_path = stills_dir / f"{config.camera_preset}_frame_{f_num:04d}.png"
            scene.render.filepath = str(png_path)
            t_f0 = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            still_timings_s.append(round(time.perf_counter() - t_f0, 3))
            still_paths.append(str(png_path))

    # 10. Render smooth 60 fps H.264 MP4 animation
    video_path_str: str | None = None
    video_render_s = 0.0
    if config.render_video:
        scene.cycles.samples = int(config.samples)
        video_file = output_dir / f"{package.get('scenario_id', 'city')}_{config.camera_preset}_60fps.mp4"
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.ffmpeg.ffmpeg_preset = "GOOD"
        scene.render.ffmpeg.gopsize = max(12, fps // 2)
        scene.render.ffmpeg.use_max_b_frames = False
        scene.render.filepath = str(video_file)

        t_v0 = time.perf_counter()
        bpy.ops.render.render(animation=True)
        video_render_s = round(time.perf_counter() - t_v0, 3)

        # Blender appends frame range if filepath doesn't end cleanly on some versions; normalize if needed
        if video_file.is_file():
            video_path_str = str(video_file)
        else:
            mp4_matches = sorted(
                output_dir.glob(f"{package.get('scenario_id', 'city')}_{config.camera_preset}_60fps*.mp4"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if mp4_matches:
                os.replace(mp4_matches[0], video_file)
                video_path_str = str(video_file)
            else:
                raise RuntimeError(f"Expected rendered MP4 video at {video_file}, but none was found.")

    manifest = {
        "blender_version": bpy.app.version_string,
        "scenario_id": package.get("scenario_id"),
        "policy_name": package.get("policy_name"),
        "camera_preset": config.camera_preset,
        "weather_surface": weather_surface,
        "time_of_day": config.time_of_day,
        "is_signal_free": is_signal_free,
        "fps": fps,
        "frame_count": frame_count,
        "resolution": [int(config.resolution_x), int(config.resolution_y)],
        "samples_video": int(config.samples),
        "samples_still": int(config.still_samples),
        "vehicle_count": len(vehicles_list),
        "pedestrian_count": len(pedestrians_list),
        "building_count": len(city_data.get("buildings") or ()),
        "gpu_backend": gpu_info,
        "scene_build_s": round(t_build_s, 3),
        "still_paths": still_paths,
        "still_render_times_s": still_timings_s,
        "video_path": video_path_str,
        "video_render_s": video_render_s,
        "avg_sec_per_video_frame": (
            round(video_render_s / float(frame_count), 4) if video_render_s > 0 else None
        ),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _configure_cycles_metal(scene: Any, config: BlenderRenderConfig) -> dict[str, Any]:
    import bpy

    scene.render.engine = "CYCLES"
    scene.render.resolution_x = int(config.resolution_x)
    scene.render.resolution_y = int(config.resolution_y)
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True

    # AgX filmic photorealistic tone mapping
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.05 if config.time_of_day != "dusk_twilight" else 0.45

    # Motion blur for natural 60fps wheel spin & road flow
    scene.render.use_motion_blur = bool(config.motion_blur)
    scene.render.motion_blur_shutter = float(config.motion_blur_shutter)

    cycles = scene.cycles
    cycles.samples = int(config.samples)
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.025
    cycles.use_denoising = True
    cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(cycles, "denoising_use_gpu"):
        cycles.denoising_use_gpu = True
    if hasattr(cycles, "denoising_input_passes"):
        cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"

    cycles.max_bounces = int(config.max_bounces)
    cycles.diffuse_bounces = min(3, int(config.max_bounces))
    cycles.glossy_bounces = min(4, int(config.max_bounces))
    cycles.transmission_bounces = min(6, int(config.max_bounces))
    cycles.transparent_max_bounces = 6
    cycles.sample_clamp_indirect = 8.0

    active_devices: list[str] = []
    backend_used = "CPU"
    if config.prefer_gpu:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        # Populate dynamic device enum & device list first (enum_items is empty before get_devices()!)
        prefs.get_devices()
        avail_types = [e.identifier for e in prefs.bl_rna.properties["compute_device_type"].enum_items]
        if "METAL" in avail_types or sys.platform == "darwin":
            prefs.compute_device_type = "METAL"
            if hasattr(prefs, "metalrt"):
                prefs.metalrt = "ON"
            prefs.get_devices()
            metal_devs = [d for d in prefs.devices if d.type == "METAL"]
            if metal_devs:
                for d in prefs.devices:
                    d.use = d.type == "METAL"
                    if d.use:
                        active_devices.append(f"{d.name} ({d.type})")
                cycles.device = "GPU"
                backend_used = "METAL"

    if backend_used == "CPU":
        cycles.device = "CPU"

    return {
        "backend": backend_used,
        "metalrt": getattr(bpy.context.preferences.addons["cycles"].preferences, "metalrt", "N/A"),
        "denoiser": cycles.denoiser,
        "denoising_use_gpu": bool(getattr(cycles, "denoising_use_gpu", False)),
        "active_devices": active_devices,
        "view_transform": scene.view_settings.view_transform,
    }


def _set_input(node: Any, name: str, value: Any) -> None:
    if name in node.inputs and hasattr(node.inputs[name], "default_value"):
        node.inputs[name].default_value = value


def _build_material_library(bpy: Any, *, is_wet: bool, time_of_day: str) -> dict[str, Any]:
    """Construct procedural Cycles PBR shaders for roads, buildings, foliage, and vehicles."""
    mats: dict[str, Any] = {}
    is_dusk = time_of_day == "dusk_twilight"

    # 1. Ground Apron (warm urban plaza / architectural stone block base distinct from dark asphalt)
    m_ground = bpy.data.materials.new("Mat_UrbanGround")
    m_ground.use_nodes = True
    nt_g = m_ground.node_tree
    bsdf = nt_g.nodes.get("Principled BSDF")
    tc_g = nt_g.nodes.new("ShaderNodeTexCoord")
    ns_g = nt_g.nodes.new("ShaderNodeTexNoise")
    _set_input(ns_g, "Scale", 0.35)
    _set_input(ns_g, "Detail", 5.0)
    ramp_g = nt_g.nodes.new("ShaderNodeValToRGB")
    ramp_g.color_ramp.elements[0].position = 0.2
    ramp_g.color_ramp.elements[0].color = (0.155, 0.148, 0.134, 1.0) if not is_wet else (0.095, 0.092, 0.085, 1.0)
    ramp_g.color_ramp.elements[1].position = 0.85
    ramp_g.color_ramp.elements[1].color = (0.215, 0.205, 0.186, 1.0) if not is_wet else (0.135, 0.130, 0.120, 1.0)
    nt_g.links.new(tc_g.outputs["Object"], ns_g.inputs["Vector"])
    nt_g.links.new(ns_g.outputs["Fac"], ramp_g.inputs["Fac"])
    nt_g.links.new(ramp_g.outputs["Color"], bsdf.inputs["Base Color"])
    _set_input(bsdf, "Roughness", 0.90 if not is_wet else 0.48)
    _set_input(bsdf, "Specular IOR Level", 0.22)
    mats["ground"] = m_ground

    # 2. Procedural PBR Asphalt (Multi-Scale Mineral Aggregate Dry & Spatially Patchy Puddle Wet)
    m_asphalt = bpy.data.materials.new("Mat_Asphalt_PBR")
    m_asphalt.use_nodes = True
    nt = m_asphalt.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf_a = nodes.get("Principled BSDF")

    tex_coord = nodes.new("ShaderNodeTexCoord")
    # Crushed stone Voronoi aggregate resolved cleanly at 1080p street-camera distances
    vor_grit = nodes.new("ShaderNodeTexVoronoi")
    _set_input(vor_grit, "Scale", 16.5)
    _set_input(vor_grit, "Randomness", 0.92)
    links.new(tex_coord.outputs["Object"], vor_grit.inputs["Vector"])

    # Meso-scale bitumen & aggregate mottling (survives OIDN without blurring!)
    noise_fine = nodes.new("ShaderNodeTexNoise")
    _set_input(noise_fine, "Scale", 28.0)
    _set_input(noise_fine, "Detail", 9.0)
    _set_input(noise_fine, "Roughness", 0.74)
    links.new(tex_coord.outputs["Object"], noise_fine.inputs["Vector"])

    # Mix Voronoi crushed gravel + bitumen noise for realistic aggregate heightfield
    mix_grit = nodes.new("ShaderNodeMath")
    mix_grit.operation = "MULTIPLY_ADD"
    mix_grit.inputs[1].default_value = 0.56
    links.new(vor_grit.outputs["Distance"], mix_grit.inputs[0])
    mul_nf = nodes.new("ShaderNodeMath")
    mul_nf.operation = "MULTIPLY"
    mul_nf.inputs[1].default_value = 0.44
    links.new(noise_fine.outputs["Fac"], mul_nf.inputs[0])
    links.new(mul_nf.outputs["Value"], mix_grit.inputs[2])

    # Medium-scale road wear & patchy puddle basin noise (~3.5m organic rainwater basins)
    noise_macro = nodes.new("ShaderNodeTexNoise")
    _set_input(noise_macro, "Scale", 0.24)
    _set_input(noise_macro, "Detail", 6.0)
    _set_input(noise_macro, "Roughness", 0.58)
    _set_input(noise_macro, "Distortion", 0.42)
    links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])

    vor_puddle = nodes.new("ShaderNodeTexVoronoi")
    _set_input(vor_puddle, "Scale", 0.30)
    _set_input(vor_puddle, "Randomness", 0.88)
    links.new(tex_coord.outputs["Object"], vor_puddle.inputs["Vector"])

    puddle_blend = nodes.new("ShaderNodeMath")
    puddle_blend.operation = "MULTIPLY_ADD"
    puddle_blend.inputs[1].default_value = 0.72
    links.new(noise_macro.outputs["Fac"], puddle_blend.inputs[0])
    mul_vp = nodes.new("ShaderNodeMath")
    mul_vp.operation = "MULTIPLY"
    mul_vp.inputs[1].default_value = 0.28
    links.new(vor_puddle.outputs["Distance"], mul_vp.inputs[0])
    links.new(mul_vp.outputs["Value"], puddle_blend.inputs[2])

    if is_wet:
        # Sharp spatially patchy puddle mask (~38% mirror rainwater pools, ~62% rough damp tarmac!)
        puddle_mask = nodes.new("ShaderNodeValToRGB")
        puddle_mask.color_ramp.elements[0].position = 0.51
        puddle_mask.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        puddle_mask.color_ramp.elements[1].position = 0.61
        puddle_mask.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        links.new(puddle_blend.outputs["Value"], puddle_mask.inputs["Fac"])

        # Wet albedo: darker inside standing water pools, porous damp charcoal outside puddles
        ramp_col = nodes.new("ShaderNodeValToRGB")
        ramp_col.color_ramp.elements[0].position = 0.0
        ramp_col.color_ramp.elements[0].color = (0.026, 0.028, 0.032, 1.0)
        ramp_col.color_ramp.elements[1].position = 1.0
        ramp_col.color_ramp.elements[1].color = (0.008, 0.009, 0.012, 1.0)
        links.new(puddle_mask.outputs["Color"], ramp_col.inputs["Fac"])
        links.new(ramp_col.outputs["Color"], bsdf_a.inputs["Base Color"])

        # Roughness: 0.52 damp grainy asphalt -> 0.022 mirror puddle water!
        ramp_rough = nodes.new("ShaderNodeValToRGB")
        ramp_rough.color_ramp.elements[0].position = 0.0
        ramp_rough.color_ramp.elements[0].color = (0.52, 0.52, 0.52, 1.0)
        ramp_rough.color_ramp.elements[1].position = 1.0
        ramp_rough.color_ramp.elements[1].color = (0.022, 0.022, 0.022, 1.0)
        links.new(puddle_mask.outputs["Color"], ramp_rough.inputs["Fac"])
        links.new(ramp_rough.outputs["Color"], bsdf_a.inputs["Roughness"])

        # Clearcoat water film driven by puddle mask (1.0 in puddles, 0.14 on damp stone)
        ramp_coat = nodes.new("ShaderNodeValToRGB")
        ramp_coat.color_ramp.elements[0].position = 0.0
        ramp_coat.color_ramp.elements[0].color = (0.14, 0.14, 0.14, 1.0)
        ramp_coat.color_ramp.elements[1].position = 1.0
        ramp_coat.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        links.new(puddle_mask.outputs["Color"], ramp_coat.inputs["Fac"])
        links.new(ramp_coat.outputs["Color"], bsdf_a.inputs["Coat Weight"])
        _set_input(bsdf_a, "Coat Roughness", 0.018)
        _set_input(bsdf_a, "Specular IOR Level", 0.50)

        # Suppress stone bump inside standing water pools so puddles are mirror-flat!
        inv_puddle = nodes.new("ShaderNodeMath")
        inv_puddle.operation = "MULTIPLY_ADD"
        inv_puddle.inputs[1].default_value = -0.92
        inv_puddle.inputs[2].default_value = 1.0
        links.new(puddle_mask.outputs["Color"], inv_puddle.inputs[0])

        atten_bump = nodes.new("ShaderNodeMath")
        atten_bump.operation = "MULTIPLY"
        links.new(mix_grit.outputs["Value"], atten_bump.inputs[0])
        links.new(inv_puddle.outputs["Value"], atten_bump.inputs[1])

        bump_a = nodes.new("ShaderNodeBump")
        _set_input(bump_a, "Strength", 0.34)
        _set_input(bump_a, "Distance", 0.008)
        links.new(atten_bump.outputs["Value"], bump_a.inputs["Height"])
        links.new(bump_a.outputs["Normal"], bsdf_a.inputs["Normal"])
    else:
        # Dry asphalt: salt-and-pepper mineral aggregate + macro tire-track wear + crisp stone bump!
        wear_mix = nodes.new("ShaderNodeMath")
        wear_mix.operation = "MULTIPLY_ADD"
        wear_mix.inputs[1].default_value = 0.62
        links.new(mix_grit.outputs["Value"], wear_mix.inputs[0])
        mul_wm = nodes.new("ShaderNodeMath")
        mul_wm.operation = "MULTIPLY"
        mul_wm.inputs[1].default_value = 0.38
        links.new(puddle_blend.outputs["Value"], mul_wm.inputs[0])
        links.new(mul_wm.outputs["Value"], wear_mix.inputs[2])

        ramp_col = nodes.new("ShaderNodeValToRGB")
        ramp_col.color_ramp.elements[0].position = 0.22
        ramp_col.color_ramp.elements[0].color = (0.015, 0.016, 0.019, 1.0)
        ramp_col.color_ramp.elements[1].position = 0.78
        ramp_col.color_ramp.elements[1].color = (0.062, 0.065, 0.072, 1.0)
        links.new(wear_mix.outputs["Value"], ramp_col.inputs["Fac"])
        links.new(ramp_col.outputs["Color"], bsdf_a.inputs["Base Color"])

        ramp_rough = nodes.new("ShaderNodeValToRGB")
        ramp_rough.color_ramp.elements[0].position = 0.22
        ramp_rough.color_ramp.elements[0].color = (0.62, 0.62, 0.62, 1.0)
        ramp_rough.color_ramp.elements[1].position = 0.82
        ramp_rough.color_ramp.elements[1].color = (0.93, 0.93, 0.93, 1.0)
        links.new(puddle_blend.outputs["Value"], ramp_rough.inputs["Fac"])
        links.new(ramp_rough.outputs["Color"], bsdf_a.inputs["Roughness"])
        _set_input(bsdf_a, "Specular IOR Level", 0.22)

        bump_a = nodes.new("ShaderNodeBump")
        _set_input(bump_a, "Strength", 0.52)
        _set_input(bump_a, "Distance", 0.014)
        links.new(mix_grit.outputs["Value"], bump_a.inputs["Height"])
        links.new(bump_a.outputs["Normal"], bsdf_a.inputs["Normal"])

    mats["asphalt"] = m_asphalt

    # 3. Thermoplastic Road Paint (White & Yellow with subtle road grain bump)
    for key, col_rgba in (
        ("paint_white", (0.84, 0.85, 0.83, 1.0)),
        ("paint_yellow", (0.86, 0.56, 0.04, 1.0)),
        ("paint_cyan_v2x", (0.14, 0.62, 0.74, 1.0)),
    ):
        mp = bpy.data.materials.new(f"Mat_{key}")
        mp.use_nodes = True
        b_p = mp.node_tree.nodes.get("Principled BSDF")
        _set_input(b_p, "Base Color", col_rgba)
        _set_input(b_p, "Roughness", 0.46 if not is_wet else 0.18)
        if key == "paint_cyan_v2x":
            _set_input(b_p, "Emission Color", (0.12, 0.68, 0.85, 1.0))
            _set_input(b_p, "Emission Strength", 0.65 if not is_dusk else 1.8)
        mats[key] = mp

    # 4. Brushed Concrete Sidewalk Slabs (with Expansion Joints!) & Weathered Granite Curbs
    for key, base_lo, base_hi, rough_v, slab_w in (
        ("sidewalk", (0.34, 0.33, 0.30, 1.0), (0.46, 0.44, 0.41, 1.0), 0.84 if not is_wet else 0.38, 1.80),
        ("curb", (0.24, 0.23, 0.22, 1.0), (0.33, 0.32, 0.30, 1.0), 0.78 if not is_wet else 0.34, 2.40),
    ):
        mc = bpy.data.materials.new(f"Mat_{key}")
        mc.use_nodes = True
        nt_c = mc.node_tree
        b_c = nt_c.nodes.get("Principled BSDF")
        _set_input(b_c, "Roughness", rough_v)
        _set_input(b_c, "Specular IOR Level", 0.22)
        tc_c = nt_c.nodes.new("ShaderNodeTexCoord")
        ns_c = nt_c.nodes.new("ShaderNodeTexNoise")
        _set_input(ns_c, "Scale", 48.0)
        _set_input(ns_c, "Detail", 8.0)
        _set_input(ns_c, "Roughness", 0.68)
        nt_c.links.new(tc_c.outputs["Object"], ns_c.inputs["Vector"])

        # Concrete expansion-joint grid
        brk_c = nt_c.nodes.new("ShaderNodeTexBrick")
        brk_c.offset = 0.0
        _set_input(brk_c, "Scale", 1.0)
        _set_input(brk_c, "Brick Width", slab_w)
        _set_input(brk_c, "Row Height", slab_w)
        _set_input(brk_c, "Mortar Size", 0.022)
        _set_input(brk_c, "Mortar Smooth", 0.20)
        _set_input(brk_c, "Color1", base_hi)
        _set_input(brk_c, "Color2", base_lo)
        _set_input(brk_c, "Mortar", (0.14, 0.135, 0.125, 1.0))
        nt_c.links.new(tc_c.outputs["Object"], brk_c.inputs["Vector"])
        nt_c.links.new(brk_c.outputs["Color"], b_c.inputs["Base Color"])

        # Combine brushed sand grain + expansion groove into concrete bump
        comb_c = nt_c.nodes.new("ShaderNodeMath")
        comb_c.operation = "MULTIPLY_ADD"
        comb_c.inputs[1].default_value = -0.65
        nt_c.links.new(brk_c.outputs["Fac"], comb_c.inputs[0])
        nt_c.links.new(ns_c.outputs["Fac"], comb_c.inputs[2])

        bmp_c = nt_c.nodes.new("ShaderNodeBump")
        _set_input(bmp_c, "Strength", 0.30)
        _set_input(bmp_c, "Distance", 0.008)
        nt_c.links.new(comb_c.outputs["Value"], bmp_c.inputs["Height"])
        nt_c.links.new(bmp_c.outputs["Normal"], b_c.inputs["Normal"])
        mats[key] = mc

    # 5. Architectural OSM Building Facade Shaders + Ground-Floor Storefront Plinth!
    facade_specs = {
        "curtain_glass": ((0.08, 0.095, 0.115, 1.0), (0.035, 0.078, 0.125, 1.0), 0.055, 0.04),
        "limestone_classic": ((0.48, 0.43, 0.35, 1.0), (0.035, 0.062, 0.092, 1.0), 0.135, 0.06),
        "terracotta_midrise": ((0.38, 0.18, 0.11, 1.0), (0.035, 0.058, 0.085, 1.0), 0.140, 0.06),
        "modern_concrete": ((0.28, 0.29, 0.31, 1.0), (0.035, 0.065, 0.100, 1.0), 0.115, 0.05),
        "warm_brick": ((0.26, 0.10, 0.07, 1.0), (0.035, 0.055, 0.078, 1.0), 0.145, 0.06),
    }
    for style_name, (wall_rgba, glass_rgba, mortar_sz, glass_rough) in facade_specs.items():
        mf = bpy.data.materials.new(f"Mat_Facade_{style_name}")
        mf.use_nodes = True
        nt_f = mf.node_tree
        b_f = nt_f.nodes.get("Principled BSDF")

        uv_node = nt_f.nodes.new("ShaderNodeUVMap")
        brick = nt_f.nodes.new("ShaderNodeTexBrick")
        brick.offset = 0.0
        _set_input(brick, "Scale", 1.0)
        _set_input(brick, "Brick Width", 2.45)
        _set_input(brick, "Row Height", 3.55)
        _set_input(brick, "Mortar Size", mortar_sz)
        _set_input(brick, "Mortar Smooth", 0.02)
        lit_window = (0.58, 0.42, 0.22, 1.0) if is_dusk else (0.08, 0.125, 0.175, 1.0)
        _set_input(brick, "Color1", glass_rgba)
        _set_input(brick, "Color2", lit_window)
        _set_input(brick, "Mortar", wall_rgba)
        _set_input(brick, "Bias", -0.58 if not is_dusk else 0.12)
        nt_f.links.new(uv_node.outputs["UV"], brick.inputs["Vector"])
        nt_f.links.new(brick.outputs["Color"], b_f.inputs["Base Color"])

        # Mullion / masonry relief bump so window panes sit recessed behind architectural mullions!
        bmp_f = nt_f.nodes.new("ShaderNodeBump")
        _set_input(bmp_f, "Strength", 0.35)
        _set_input(bmp_f, "Distance", 0.035)
        nt_f.links.new(brick.outputs["Fac"], bmp_f.inputs["Height"])
        nt_f.links.new(bmp_f.outputs["Normal"], b_f.inputs["Normal"])

        ramp_r = nt_f.nodes.new("ShaderNodeValToRGB")
        ramp_r.color_ramp.elements[0].position = 0.1
        ramp_r.color_ramp.elements[0].color = (glass_rough, glass_rough, glass_rough, 1.0)
        ramp_r.color_ramp.elements[1].position = 0.9
        ramp_r.color_ramp.elements[1].color = (0.80, 0.80, 0.80, 1.0)
        nt_f.links.new(brick.outputs["Fac"], ramp_r.inputs["Fac"])
        nt_f.links.new(ramp_r.outputs["Color"], b_f.inputs["Roughness"])

        ramp_m = nt_f.nodes.new("ShaderNodeValToRGB")
        ramp_m.color_ramp.elements[0].position = 0.1
        m_glass = 0.40 if style_name == "curtain_glass" else 0.20
        ramp_m.color_ramp.elements[0].color = (m_glass, m_glass, m_glass, 1.0)
        ramp_m.color_ramp.elements[1].position = 0.9
        ramp_m.color_ramp.elements[1].color = (0.04, 0.04, 0.04, 1.0)
        nt_f.links.new(brick.outputs["Fac"], ramp_m.inputs["Fac"])
        nt_f.links.new(ramp_m.outputs["Color"], b_f.inputs["Metallic"])

        if is_dusk:
            _set_input(b_f, "Emission Strength", 0.45)
            nt_f.links.new(brick.outputs["Color"], b_f.inputs["Emission Color"])

        mats[f"facade_{style_name}"] = mf

    # Ground-Floor Architectural Storefront Plinth (tall 4.2m retail glass bays + dark stone pilasters)
    m_plinth = bpy.data.materials.new("Mat_StorefrontPlinth")
    m_plinth.use_nodes = True
    nt_pl = m_plinth.node_tree
    b_pl_sf = nt_pl.nodes.get("Principled BSDF")
    uv_pl = nt_pl.nodes.new("ShaderNodeUVMap")
    brk_pl = nt_pl.nodes.new("ShaderNodeTexBrick")
    brk_pl.offset = 0.0
    _set_input(brk_pl, "Scale", 1.0)
    _set_input(brk_pl, "Brick Width", 3.60)
    _set_input(brk_pl, "Row Height", 4.20)
    _set_input(brk_pl, "Mortar Size", 0.18)
    _set_input(brk_pl, "Mortar Smooth", 0.02)
    _set_input(brk_pl, "Color1", (0.03, 0.05, 0.07, 1.0) if not is_dusk else (0.65, 0.46, 0.24, 1.0))
    _set_input(brk_pl, "Color2", (0.06, 0.09, 0.12, 1.0) if not is_dusk else (0.78, 0.56, 0.30, 1.0))
    _set_input(brk_pl, "Mortar", (0.11, 0.105, 0.10, 1.0))  # Charcoal granite stone pilasters & cornice!
    nt_pl.links.new(uv_pl.outputs["UV"], brk_pl.inputs["Vector"])
    nt_pl.links.new(brk_pl.outputs["Color"], b_pl_sf.inputs["Base Color"])
    rmp_pl = nt_pl.nodes.new("ShaderNodeValToRGB")
    rmp_pl.color_ramp.elements[0].position = 0.1
    rmp_pl.color_ramp.elements[0].color = (0.05, 0.05, 0.05, 1.0)
    rmp_pl.color_ramp.elements[1].position = 0.9
    rmp_pl.color_ramp.elements[1].color = (0.76, 0.76, 0.76, 1.0)
    nt_pl.links.new(brk_pl.outputs["Fac"], rmp_pl.inputs["Fac"])
    nt_pl.links.new(rmp_pl.outputs["Color"], b_pl_sf.inputs["Roughness"])
    bmp_pl = nt_pl.nodes.new("ShaderNodeBump")
    _set_input(bmp_pl, "Strength", 0.45)
    _set_input(bmp_pl, "Distance", 0.05)
    nt_pl.links.new(brk_pl.outputs["Fac"], bmp_pl.inputs["Height"])
    nt_pl.links.new(bmp_pl.outputs["Normal"], b_pl_sf.inputs["Normal"])
    if is_dusk:
        _set_input(b_pl_sf, "Emission Strength", 0.65)
        nt_pl.links.new(brk_pl.outputs["Color"], b_pl_sf.inputs["Emission Color"])
    mats["storefront_plinth"] = m_plinth

    # Roof Membrane, Stone Parapet Coping, & Louvered Mechanical HVAC materials
    m_roof = bpy.data.materials.new("Mat_BuildingRoof")
    m_roof.use_nodes = True
    nt_rf = m_roof.node_tree
    b_rf = nt_rf.nodes.get("Principled BSDF")
    tc_rf = nt_rf.nodes.new("ShaderNodeTexCoord")
    ns_rf = nt_rf.nodes.new("ShaderNodeTexNoise")
    _set_input(ns_rf, "Scale", 18.0)
    _set_input(ns_rf, "Detail", 7.0)
    rmp_rf = nt_rf.nodes.new("ShaderNodeValToRGB")
    rmp_rf.color_ramp.elements[0].position = 0.2
    rmp_rf.color_ramp.elements[0].color = (0.12, 0.125, 0.135, 1.0)
    rmp_rf.color_ramp.elements[1].position = 0.8
    rmp_rf.color_ramp.elements[1].color = (0.19, 0.195, 0.205, 1.0)
    nt_rf.links.new(tc_rf.outputs["Object"], ns_rf.inputs["Vector"])
    nt_rf.links.new(ns_rf.outputs["Fac"], rmp_rf.inputs["Fac"])
    nt_rf.links.new(rmp_rf.outputs["Color"], b_rf.inputs["Base Color"])
    bmp_rf = nt_rf.nodes.new("ShaderNodeBump")
    _set_input(bmp_rf, "Strength", 0.25)
    _set_input(bmp_rf, "Distance", 0.012)
    nt_rf.links.new(ns_rf.outputs["Fac"], bmp_rf.inputs["Height"])
    nt_rf.links.new(bmp_rf.outputs["Normal"], b_rf.inputs["Normal"])
    _set_input(b_rf, "Roughness", 0.88 if not is_wet else 0.45)
    mats["roof"] = m_roof

    m_coping = bpy.data.materials.new("Mat_ParapetCoping")
    m_coping.use_nodes = True
    b_cop = m_coping.node_tree.nodes.get("Principled BSDF")
    _set_input(b_cop, "Base Color", (0.30, 0.29, 0.27, 1.0))
    _set_input(b_cop, "Roughness", 0.72)
    mats["parapet_coping"] = m_coping

    m_hvac = bpy.data.materials.new("Mat_RooftopHVAC")
    m_hvac.use_nodes = True
    nt_hv = m_hvac.node_tree
    b_hv = nt_hv.nodes.get("Principled BSDF")
    tc_hv = nt_hv.nodes.new("ShaderNodeTexCoord")
    wv_hv = nt_hv.nodes.new("ShaderNodeTexWave")
    wv_hv.wave_type = "BANDS"
    wv_hv.bands_direction = "Z"
    _set_input(wv_hv, "Scale", 14.0)
    nt_hv.links.new(tc_hv.outputs["Object"], wv_hv.inputs["Vector"])
    bmp_hv = nt_hv.nodes.new("ShaderNodeBump")
    _set_input(bmp_hv, "Strength", 0.35)
    _set_input(bmp_hv, "Distance", 0.015)
    nt_hv.links.new(wv_hv.outputs["Fac"], bmp_hv.inputs["Height"])
    nt_hv.links.new(bmp_hv.outputs["Normal"], b_hv.inputs["Normal"])
    _set_input(b_hv, "Base Color", (0.34, 0.36, 0.38, 1.0))
    _set_input(b_hv, "Metallic", 0.62)
    _set_input(b_hv, "Roughness", 0.44)
    mats["hvac"] = m_hvac

    # 6. Trees (Fissured Rough Bark & Botanical Leaf-Cluster Subsurface Foliage)
    m_bark = bpy.data.materials.new("Mat_TreeBark")
    m_bark.use_nodes = True
    nt_bk = m_bark.node_tree
    b_bk = nt_bk.nodes.get("Principled BSDF")
    tc_bk = nt_bk.nodes.new("ShaderNodeTexCoord")
    mp_bk = nt_bk.nodes.new("ShaderNodeMapping")
    _set_input(mp_bk, "Scale", (7.5, 7.5, 0.85))
    ns_bk = nt_bk.nodes.new("ShaderNodeTexNoise")
    _set_input(ns_bk, "Scale", 5.5)
    _set_input(ns_bk, "Detail", 10.0)
    _set_input(ns_bk, "Roughness", 0.74)
    rmp_bk = nt_bk.nodes.new("ShaderNodeValToRGB")
    rmp_bk.color_ramp.elements[0].position = 0.2
    rmp_bk.color_ramp.elements[0].color = (0.042, 0.029, 0.020, 1.0)
    rmp_bk.color_ramp.elements[1].position = 0.8
    rmp_bk.color_ramp.elements[1].color = (0.115, 0.082, 0.055, 1.0)
    bmp_bk = nt_bk.nodes.new("ShaderNodeBump")
    _set_input(bmp_bk, "Strength", 0.72)
    _set_input(bmp_bk, "Distance", 0.028)
    nt_bk.links.new(tc_bk.outputs["Object"], mp_bk.inputs["Vector"])
    nt_bk.links.new(mp_bk.outputs["Vector"], ns_bk.inputs["Vector"])
    nt_bk.links.new(ns_bk.outputs["Fac"], rmp_bk.inputs["Fac"])
    nt_bk.links.new(rmp_bk.outputs["Color"], b_bk.inputs["Base Color"])
    nt_bk.links.new(ns_bk.outputs["Fac"], bmp_bk.inputs["Height"])
    nt_bk.links.new(bmp_bk.outputs["Normal"], b_bk.inputs["Normal"])
    _set_input(b_bk, "Roughness", 0.94)
    _set_input(b_bk, "Specular IOR Level", 0.15)
    mats["bark"] = m_bark

    m_leaf = bpy.data.materials.new("Mat_TreeFoliage")
    m_leaf.use_nodes = True
    nt_l = m_leaf.node_tree
    b_lf = nt_l.nodes.get("Principled BSDF")
    tc_l = nt_l.nodes.new("ShaderNodeTexCoord")
    obj_info_l = nt_l.nodes.new("ShaderNodeObjectInfo")
    vor_l = nt_l.nodes.new("ShaderNodeTexVoronoi")
    _set_input(vor_l, "Scale", 28.0)
    _set_input(vor_l, "Randomness", 0.95)
    ns_l = nt_l.nodes.new("ShaderNodeTexNoise")
    _set_input(ns_l, "Scale", 9.5)
    _set_input(ns_l, "Detail", 8.0)
    _set_input(ns_l, "Roughness", 0.72)
    nt_l.links.new(tc_l.outputs["Object"], vor_l.inputs["Vector"])
    nt_l.links.new(tc_l.outputs["Object"], ns_l.inputs["Vector"])

    leaf_mix = nt_l.nodes.new("ShaderNodeMath")
    leaf_mix.operation = "MULTIPLY_ADD"
    leaf_mix.inputs[1].default_value = 0.65
    nt_l.links.new(ns_l.outputs["Fac"], leaf_mix.inputs[0])
    mul_rand = nt_l.nodes.new("ShaderNodeMath")
    mul_rand.operation = "MULTIPLY"
    mul_rand.inputs[1].default_value = 0.35
    nt_l.links.new(obj_info_l.outputs["Random"], mul_rand.inputs[0])
    nt_l.links.new(mul_rand.outputs["Value"], leaf_mix.inputs[2])

    ramp_l = nt_l.nodes.new("ShaderNodeValToRGB")
    ramp_l.color_ramp.elements[0].position = 0.18
    ramp_l.color_ramp.elements[0].color = (0.018, 0.052, 0.015, 1.0)  # Deep canopy shadow olive
    ramp_l.color_ramp.elements[1].position = 0.82
    ramp_l.color_ramp.elements[1].color = (0.088, 0.165, 0.036, 1.0)  # Sunlit natural botanical green
    nt_l.links.new(leaf_mix.outputs["Value"], ramp_l.inputs["Fac"])
    nt_l.links.new(ramp_l.outputs["Color"], b_lf.inputs["Base Color"])

    bmp_l = nt_l.nodes.new("ShaderNodeBump")
    _set_input(bmp_l, "Strength", 0.58)
    _set_input(bmp_l, "Distance", 0.022)
    nt_l.links.new(vor_l.outputs["Distance"], bmp_l.inputs["Height"])
    nt_l.links.new(bmp_l.outputs["Normal"], b_lf.inputs["Normal"])
    _set_input(b_lf, "Roughness", 0.66 if not is_wet else 0.38)
    _set_input(b_lf, "Specular IOR Level", 0.22)
    _set_input(b_lf, "Subsurface Weight", 0.26)
    _set_input(b_lf, "Subsurface Scale", 0.04)
    _set_input(b_lf, "Sheen Weight", 0.18)
    mats["foliage"] = m_leaf

    m_pole = bpy.data.materials.new("Mat_DarkSteel")
    m_pole.use_nodes = True
    b_pl = m_pole.node_tree.nodes.get("Principled BSDF")
    _set_input(b_pl, "Base Color", (0.08, 0.09, 0.10, 1.0))
    _set_input(b_pl, "Metallic", 0.82)
    _set_input(b_pl, "Roughness", 0.34)
    mats["dark_steel"] = m_pole

    m_lamp_led = bpy.data.materials.new("Mat_StreetlampLED")
    m_lamp_led.use_nodes = True
    b_ll = m_lamp_led.node_tree.nodes.get("Principled BSDF")
    _set_input(b_ll, "Base Color", (1.0, 0.90, 0.72, 1.0))
    _set_input(b_ll, "Emission Color", (1.0, 0.86, 0.62, 1.0))
    _set_input(b_ll, "Emission Strength", 18.0 if is_dusk else 3.5)
    mats["lamp_led"] = m_lamp_led

    # 7. Shared Automotive Multi-Class Vehicle Materials (Driven by ObjectInfo -> Color!)
    # 7a. Metallic Clearcoat Paint reading ObjectInfo.Color (balanced so dark urban paints stay rich!)
    m_car_paint = bpy.data.materials.new("Mat_AutomotiveClearcoat")
    m_car_paint.use_nodes = True
    nt_cp = m_car_paint.node_tree
    b_cp = nt_cp.nodes.get("Principled BSDF")
    oi_cp = nt_cp.nodes.new("ShaderNodeObjectInfo")
    nt_cp.links.new(oi_cp.outputs["Color"], b_cp.inputs["Base Color"])
    _set_input(b_cp, "Metallic", 0.24)
    _set_input(b_cp, "Roughness", 0.28)
    _set_input(b_cp, "Specular IOR Level", 0.45)
    _set_input(b_cp, "Coat Weight", 0.42)
    _set_input(b_cp, "Coat Roughness", 0.055)
    _set_input(b_cp, "Coat IOR", 1.46)
    mats["car_paint"] = m_car_paint

    # 7b. Tinted Automotive Safety Glass
    m_glass = bpy.data.materials.new("Mat_AutomotiveGlass")
    m_glass.use_nodes = True
    b_gl = m_glass.node_tree.nodes.get("Principled BSDF")
    _set_input(b_gl, "Base Color", (0.018, 0.026, 0.034, 1.0))
    _set_input(b_gl, "Metallic", 0.18)
    _set_input(b_gl, "Roughness", 0.025)
    _set_input(b_gl, "IOR", 1.52)
    _set_input(b_gl, "Coat Weight", 1.0)
    _set_input(b_gl, "Coat Roughness", 0.01)
    mats["cabin_glass"] = m_glass

    # 7c. Satin Carbon / Polymer Trim
    m_trim = bpy.data.materials.new("Mat_AutomotiveTrim")
    m_trim.use_nodes = True
    b_tr = m_trim.node_tree.nodes.get("Principled BSDF")
    _set_input(b_tr, "Base Color", (0.032, 0.034, 0.038, 1.0))
    _set_input(b_tr, "Metallic", 0.25)
    _set_input(b_tr, "Roughness", 0.42)
    mats["car_trim"] = m_trim

    # 7d. Tire Vulcanized Rubber & Machined Alloy Rim
    m_tire = bpy.data.materials.new("Mat_TireRubber")
    m_tire.use_nodes = True
    b_ti = m_tire.node_tree.nodes.get("Principled BSDF")
    _set_input(b_ti, "Base Color", (0.018, 0.019, 0.021, 1.0))
    _set_input(b_ti, "Roughness", 0.84)
    _set_input(b_ti, "Specular IOR Level", 0.16)
    mats["tire"] = m_tire

    m_rim = bpy.data.materials.new("Mat_AlloyRim")
    m_rim.use_nodes = True
    b_rm = m_rim.node_tree.nodes.get("Principled BSDF")
    _set_input(b_rm, "Base Color", (0.68, 0.70, 0.74, 1.0))
    _set_input(b_rm, "Metallic", 0.92)
    _set_input(b_rm, "Roughness", 0.18)
    mats["rim"] = m_rim

    # 7e. Emissive Headlight LED
    m_head = bpy.data.materials.new("Mat_HeadlightLED")
    m_head.use_nodes = True
    b_hd = m_head.node_tree.nodes.get("Principled BSDF")
    _set_input(b_hd, "Base Color", (1.0, 0.97, 0.92, 1.0))
    _set_input(b_hd, "Emission Color", (1.0, 0.95, 0.86, 1.0))
    _set_input(b_hd, "Emission Strength", 24.0 if is_dusk else 12.0)
    mats["headlight"] = m_head

    # 7f. Dynamic Rear Brake Light (ObjectInfo.Color[R] in [0, 1] -> 1.5 tail glow to 28.0 brake flare!)
    m_brake = bpy.data.materials.new("Mat_DynamicBrakeLight")
    m_brake.use_nodes = True
    nt_br = m_brake.node_tree
    b_br = nt_br.nodes.get("Principled BSDF")
    _set_input(b_br, "Base Color", (0.35, 0.01, 0.015, 1.0))
    _set_input(b_br, "Roughness", 0.12)
    _set_input(b_br, "Emission Color", (1.0, 0.025, 0.015, 1.0))
    oi_br = nt_br.nodes.new("ShaderNodeObjectInfo")
    sep_br = nt_br.nodes.new("ShaderNodeSeparateColor")
    mul_br = nt_br.nodes.new("ShaderNodeMath")
    mul_br.operation = "MULTIPLY_ADD"
    mul_br.inputs[1].default_value = 34.0
    mul_br.inputs[2].default_value = 8.5 if is_dusk else 4.8  # Crisp LED running tail lightbar
    nt_br.links.new(oi_br.outputs["Color"], sep_br.inputs["Color"])
    nt_br.links.new(sep_br.outputs["Red"], mul_br.inputs[0])
    nt_br.links.new(mul_br.outputs["Value"], b_br.inputs["Emission Strength"])
    mats["brake_light"] = m_brake

    # 7g. Dynamic Amber Turn Blinker (ObjectInfo.Color[R] in {0, 1})
    m_blink = bpy.data.materials.new("Mat_DynamicTurnBlinker")
    m_blink.use_nodes = True
    nt_bl = m_blink.node_tree
    b_bl = nt_bl.nodes.get("Principled BSDF")
    _set_input(b_bl, "Base Color", (0.55, 0.22, 0.01, 1.0))
    _set_input(b_bl, "Roughness", 0.14)
    _set_input(b_bl, "Emission Color", (1.0, 0.38, 0.01, 1.0))
    oi_bl = nt_bl.nodes.new("ShaderNodeObjectInfo")
    sep_bl = nt_bl.nodes.new("ShaderNodeSeparateColor")
    mul_bl = nt_bl.nodes.new("ShaderNodeMath")
    mul_bl.operation = "MULTIPLY"
    mul_bl.inputs[1].default_value = 28.0
    nt_bl.links.new(oi_bl.outputs["Color"], sep_bl.inputs["Color"])
    nt_bl.links.new(sep_bl.outputs["Red"], mul_bl.inputs[0])
    nt_bl.links.new(mul_bl.outputs["Value"], b_bl.inputs["Emission Strength"])
    mats["turn_blinker"] = m_blink

    # 7h. Dynamic Emergency Red & Blue Lightbar Pods + AV V2X Cyan Ring
    for key_em, em_rgb in (
        ("emerg_red", (1.0, 0.02, 0.02, 1.0)),
        ("emerg_blue", (0.03, 0.28, 1.0, 1.0)),
    ):
        m_em = bpy.data.materials.new(f"Mat_{key_em}")
        m_em.use_nodes = True
        nt_em = m_em.node_tree
        b_em = nt_em.nodes.get("Principled BSDF")
        _set_input(b_em, "Base Color", em_rgb)
        _set_input(b_em, "Roughness", 0.10)
        _set_input(b_em, "Emission Color", em_rgb)
        oi_em = nt_em.nodes.new("ShaderNodeObjectInfo")
        sep_em = nt_em.nodes.new("ShaderNodeSeparateColor")
        mul_em = nt_em.nodes.new("ShaderNodeMath")
        mul_em.operation = "MULTIPLY_ADD"
        mul_em.inputs[1].default_value = 38.0
        mul_em.inputs[2].default_value = 0.8
        nt_em.links.new(oi_em.outputs["Color"], sep_em.inputs["Color"])
        nt_em.links.new(sep_em.outputs["Red"], mul_em.inputs[0])
        nt_em.links.new(mul_em.outputs["Value"], b_em.inputs["Emission Strength"])
        mats[key_em] = m_em

    m_av_ring = bpy.data.materials.new("Mat_AV_LiDAR_Ring")
    m_av_ring.use_nodes = True
    b_avr = m_av_ring.node_tree.nodes.get("Principled BSDF")
    _set_input(b_avr, "Base Color", (0.05, 0.72, 0.88, 1.0))
    _set_input(b_avr, "Emission Color", (0.06, 0.78, 0.96, 1.0))
    _set_input(b_avr, "Emission Strength", 4.5)
    mats["av_ring"] = m_av_ring

    m_emerg_stripe = bpy.data.materials.new("Mat_EmergStripe")
    m_emerg_stripe.use_nodes = True
    b_es = m_emerg_stripe.node_tree.nodes.get("Principled BSDF")
    _set_input(b_es, "Base Color", (0.82, 0.04, 0.03, 1.0))
    _set_input(b_es, "Roughness", 0.22)
    _set_input(b_es, "Coat Weight", 0.8)
    mats["emerg_stripe"] = m_emerg_stripe

    # 8. Pedestrian Clothing & Skin + Traffic Cone + DBN Arc
    m_ped_cloth = bpy.data.materials.new("Mat_PedestrianApparel")
    m_ped_cloth.use_nodes = True
    nt_pc = m_ped_cloth.node_tree
    b_pc = nt_pc.nodes.get("Principled BSDF")
    oi_pc = nt_pc.nodes.new("ShaderNodeObjectInfo")
    nt_pc.links.new(oi_pc.outputs["Color"], b_pc.inputs["Base Color"])
    _set_input(b_pc, "Roughness", 0.78)
    mats["ped_cloth"] = m_ped_cloth

    m_ped_pants = bpy.data.materials.new("Mat_PedestrianTrousers")
    m_ped_pants.use_nodes = True
    b_pp = m_ped_pants.node_tree.nodes.get("Principled BSDF")
    _set_input(b_pp, "Base Color", (0.09, 0.11, 0.15, 1.0))
    _set_input(b_pp, "Roughness", 0.82)
    mats["ped_pants"] = m_ped_pants

    m_ped_skin = bpy.data.materials.new("Mat_PedestrianSkin")
    m_ped_skin.use_nodes = True
    b_ps = m_ped_skin.node_tree.nodes.get("Principled BSDF")
    _set_input(b_ps, "Base Color", (0.52, 0.34, 0.24, 1.0))
    _set_input(b_ps, "Roughness", 0.62)
    mats["ped_skin"] = m_ped_skin

    m_cone = bpy.data.materials.new("Mat_SafetyCone")
    m_cone.use_nodes = True
    b_cn = m_cone.node_tree.nodes.get("Principled BSDF")
    _set_input(b_cn, "Base Color", (0.92, 0.22, 0.02, 1.0))
    _set_input(b_cn, "Roughness", 0.38)
    mats["cone"] = m_cone

    m_dbn = bpy.data.materials.new("Mat_DBN_CausalArc")
    m_dbn.use_nodes = True
    nt_db = m_dbn.node_tree
    b_db = nt_db.nodes.get("Principled BSDF")
    oi_db = nt_db.nodes.new("ShaderNodeObjectInfo")
    nt_db.links.new(oi_db.outputs["Color"], b_db.inputs["Base Color"])
    nt_db.links.new(oi_db.outputs["Color"], b_db.inputs["Emission Color"])
    _set_input(b_db, "Emission Strength", 8.5)
    _set_input(b_db, "Alpha", 0.75)
    mats["dbn_arc"] = m_dbn

    return mats


def _setup_world_sky_and_sun(bpy: Any, scene: Any, time_of_day: str, *, is_wet: bool) -> None:
    """Configure physical Nishita atmospheric sky + directional Cycles sun lamp."""
    world = bpy.data.worlds.new("UrbanAtmosphere")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out_w = nodes.new("ShaderNodeOutputWorld")
    bg = nodes.new("ShaderNodeBackground")
    sky = nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = False  # Paired with explicit Cycles SUN light for clean MIS direct shadows

    if time_of_day == "crisp_daylight":
        elev_deg = 50.0
        azim_deg = 132.0
        sky_strength = 0.17 if not is_wet else 0.13
        sun_energy = 3.9 if not is_wet else 2.4
        sun_col = (1.0, 0.97, 0.93)
        sky.dust_density = 0.8
    elif time_of_day == "dusk_twilight":
        elev_deg = 5.5
        azim_deg = 248.0
        sky_strength = 0.14
        sun_energy = 1.25
        sun_col = (1.0, 0.58, 0.30)
        sky.dust_density = 1.6
    else:  # golden_afternoon (default hero lighting — calibrated Nishita radiance so sky stays azure & dark car paints stay rich!)
        elev_deg = 27.5
        azim_deg = 218.0
        sky_strength = 0.16 if not is_wet else 0.12
        sun_energy = 3.7 if not is_wet else 2.2
        sun_col = (1.0, 0.91, 0.78)
        sky.dust_density = 1.05

    sky.sun_elevation = math.radians(elev_deg)
    sky.sun_rotation = math.radians(azim_deg)
    sky.air_density = 1.05
    sky.ozone_density = 1.2
    _set_input(bg, "Strength", sky_strength)

    links.new(sky.outputs["Color"], bg.inputs["Color"])
    links.new(bg.outputs["Background"], out_w.inputs["Surface"])

    # Dedicated directional sun lamp matching sky azimuth & elevation
    sun_data = bpy.data.lights.new(name="SunKeyLight", type="SUN")
    sun_data.energy = sun_energy
    sun_data.color = sun_col
    sun_data.angle = math.radians(0.85 if not is_wet else 2.2)
    sun_obj = bpy.data.objects.new(name="SunKeyLight", object_data=sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.location = (0.0, 0.0, 80.0)
    sun_obj.rotation_euler = (math.radians(90.0 - elev_deg), 0.0, -math.radians(azim_deg))


def _setup_compositor(bpy: Any, scene: Any) -> None:
    """Add subtle physical Bloom glare on bright brake lights, headlights, and specular highlights."""
    scene.use_nodes = True
    nt = scene.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    rl = nodes.new("CompositorNodeRLayers")
    glare = nodes.new("CompositorNodeGlare")
    glare.glare_type = "BLOOM"
    glare.quality = "MEDIUM"
    glare.threshold = 2.4
    glare.size = 6
    glare.mix = -0.78  # Subtle realistic lens bloom (never hazy or washed out)

    comp = nodes.new("CompositorNodeComposite")
    links.new(rl.outputs["Image"], glare.inputs["Image"])
    links.new(glare.outputs["Image"], comp.inputs["Image"])


# ==============================================================================
# Fast Slotted-Action Keyframe Writer for Blender 4.4 / 4.5+
# ==============================================================================


def _bake_fcurve_channel(
    obj: Any,
    data_path: str,
    index: int,
    frames_1based: Sequence[int],
    values: Sequence[float],
    *,
    interpolation: str = "LINEAR",
) -> None:
    """Write an entire F-curve channel in C via foreach_set, compatible with Blender 4.5 slotted Actions."""
    n = len(frames_1based)
    if n == 0:
        return
    # Initialize Action + ActionSlot cleanly on Blender 4.4/4.5+
    obj.keyframe_insert(data_path=data_path, index=index, frame=int(frames_1based[0]))
    act = obj.animation_data.action
    fc = act.fcurves.find(data_path, index=index)
    fc.keyframe_points.clear()
    fc.keyframe_points.add(n)

    flat_co = [0.0] * (2 * n)
    flat_co[0::2] = [float(f) for f in frames_1based]
    flat_co[1::2] = [float(v) for v in values]
    fc.keyframe_points.foreach_set("co", flat_co)

    if interpolation == "CONSTANT":
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"
    else:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    fc.update()


def _bake_visibility_span(
    mesh_objs: Sequence[Any],
    first_frame: int,
    last_frame: int,
    total_frames: int,
) -> None:
    """Keyframe hide_render on renderable child meshes when an actor spawns/despawns mid-clip."""
    if first_frame <= 1 and last_frame >= total_frames:
        return
    vis_frames: list[int] = []
    vis_vals: list[float] = []
    if first_frame > 1:
        vis_frames.extend([1, first_frame])
        vis_vals.extend([1.0, 0.0])  # 1.0 = hidden, 0.0 = visible
    else:
        vis_frames.append(1)
        vis_vals.append(0.0)
    if last_frame < total_frames:
        vis_frames.append(last_frame + 1)
        vis_vals.append(1.0)

    for m_obj in mesh_objs:
        _bake_fcurve_channel(
            m_obj,
            "hide_render",
            -1,
            vis_frames,
            vis_vals,
            interpolation="CONSTANT",
        )


# ==============================================================================
# Urban Streetscape Geometry Builder
# ==============================================================================


def _create_mesh_object(
    bpy: Any,
    name: str,
    verts: Sequence[tuple[float, float, float]],
    faces: Sequence[Sequence[int]],
    col: Any,
    mat: Any,
    *,
    uvs_per_vert: Sequence[tuple[float, float]] | None = None,
    smooth: bool = False,
) -> Any | None:
    if not verts or not faces:
        return None
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(list(verts), [], list(faces))
    mesh.update()
    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True
    if uvs_per_vert is not None and len(uvs_per_vert) == len(verts):
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for poly in mesh.polygons:
            for loop_idx in poly.loop_indices:
                v_idx = mesh.loops[loop_idx].vertex_index
                uv_layer.data[loop_idx].uv = uvs_per_vert[v_idx]
    if mat is not None:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    return obj


def _build_city_environment(
    *,
    bpy: Any,
    bmesh: Any,
    col_city: Any,
    col_props: Any,
    city_data: Mapping[str, Any],
    closed_lanes: Sequence[str],
    tls_by_frame: Sequence[Mapping[str, str]],
    origin_xy: tuple[float, float],
    is_signal_free: bool,
    time_of_day: str,
    mats: Mapping[str, Any],
    frame_count: int,
) -> None:
    ox, oy = origin_xy
    bounds = city_data["bounds"]
    span = max(
        400.0,
        float(bounds["max_x"]) - float(bounds["min_x"]) + 360.0,
        float(bounds["max_y"]) - float(bounds["min_y"]) + 360.0,
    )
    cx = 0.5 * (float(bounds["min_x"]) + float(bounds["max_x"])) - ox
    cy = 0.5 * (float(bounds["min_y"]) + float(bounds["max_y"])) - oy

    # 1. Ground Apron Plane
    hs = 0.5 * span
    _create_mesh_object(
        bpy,
        "UrbanGroundApron",
        [
            (cx - hs, cy - hs, -0.04),
            (cx + hs, cy - hs, -0.04),
            (cx + hs, cy + hs, -0.04),
            (cx - hs, cy + hs, -0.04),
        ],
        [(0, 1, 2, 3)],
        col_city,
        mats["ground"],
    )

    # 2. Batched Asphalt Roadways + Internal Connectors + Junction Plazas
    asphalt_verts: list[tuple[float, float, float]] = []
    asphalt_faces: list[Sequence[int]] = []

    def _append_strip(pts_xy: Sequence[Sequence[float]], width_m: float, z_m: float) -> None:
        v_s, f_s, _ = _ribbon_quad_strip(pts_xy, width_m, z_m, origin_xy)
        if not v_s:
            return
        base = len(asphalt_verts)
        asphalt_verts.extend(v_s)
        for q in f_s:
            asphalt_faces.append((base + q[0], base + q[1], base + q[2], base + q[3]))

    lanes = list(city_data.get("lanes") or ())
    for ln in lanes:
        _append_strip(ln.get("shape") or (), float(ln.get("width_m", 3.2)) + 0.16, 0.000)

    juncs_list = list(city_data.get("junctions") or ())
    if not juncs_list:
        for iln in city_data.get("internal_lanes") or ():
            _append_strip(iln.get("shape") or (), float(iln.get("width_m", 3.2)) + 0.24, 0.002)

    for junc in juncs_list:
        poly_raw = junc.get("polygon") or ()
        shifted = [(float(p[0]) - ox, float(p[1]) - oy) for p in poly_raw]
        pts2d, tris = _triangulate_polygon_2d(shifted)
        if tris:
            base = len(asphalt_verts)
            for px, py in pts2d:
                asphalt_verts.append((px, py, 0.003))
            for t0, t1, t2 in tris:
                asphalt_faces.append((base + t0, base + t1, base + t2))

    road_obj = _create_mesh_object(
        bpy, "RoadwayAsphalt", asphalt_verts, asphalt_faces, col_city, mats["asphalt"]
    )
    if road_obj is not None and hasattr(road_obj, "visible_shadow"):
        road_obj.visible_shadow = False

    # 3. Crisp Lane Markings, Centerlines, & Zebra Crosswalks (Signal-free strips stop bars!)
    white_verts: list[tuple[float, float, float]] = []
    white_faces: list[Sequence[int]] = []
    yellow_verts: list[tuple[float, float, float]] = []
    yellow_faces: list[Sequence[int]] = []

    def _add_paint(
        target_v: list[tuple[float, float, float]],
        target_f: list[Sequence[int]],
        pts_xy: Sequence[Sequence[float]],
        width_m: float,
        z_m: float = 0.006,
    ) -> None:
        v_s, f_s, _ = _ribbon_quad_strip(pts_xy, width_m, z_m, origin_xy)
        if not v_s:
            return
        b_idx = len(target_v)
        target_v.extend(v_s)
        for q in f_s:
            target_f.append((b_idx + q[0], b_idx + q[1], b_idx + q[2], b_idx + q[3]))

    lanes_by_edge: dict[str, list[Mapping[str, Any]]] = {}
    for ln in lanes:
        lanes_by_edge.setdefault(str(ln["edge_id"]), []).append(ln)

    for edge_lanes in lanes_by_edge.values():
        sorted_l = sorted(edge_lanes, key=lambda x: int(x["lane_index"]))
        # Dashed white dividers between adjacent same-direction lanes
        for idx_l in range(len(sorted_l) - 1):
            ln_cur = sorted_l[idx_l]
            w_cur = float(ln_cur.get("width_m", 3.2))
            pts = ln_cur.get("shape") or ()
            if len(pts) < 2:
                continue
            # Offset +0.5 * w_cur to left boundary of lane idx_l
            div_pts = _offset_2d_raw(pts, +0.5 * w_cur)
            for dash_seg in _dash_segments(div_pts, dash_m=2.8, gap_m=5.2, trim_ends_m=2.0):
                _add_paint(white_verts, white_faces, dash_seg, 0.12, 0.009)

        # Left-most median boundary: double yellow centerline!
        inner_ln = sorted_l[-1]
        w_in = float(inner_ln.get("width_m", 3.2))
        in_pts = inner_ln.get("shape") or ()
        if len(in_pts) >= 2:
            trimmed = _trim_polyline_ends(in_pts, 2.2)
            if len(trimmed) >= 2:
                y_line_a = _offset_2d_raw(trimmed, +0.5 * w_in - 0.11)
                y_line_b = _offset_2d_raw(trimmed, +0.5 * w_in + 0.07)
                _add_paint(yellow_verts, yellow_faces, y_line_a, 0.10, 0.010)
                _add_paint(yellow_verts, yellow_faces, y_line_b, 0.10, 0.010)

        # Subtle outer white shoulder line
        outer_ln = sorted_l[0]
        w_out = float(outer_ln.get("width_m", 3.2))
        out_pts = _trim_polyline_ends(outer_ln.get("shape") or (), 2.2)
        if len(out_pts) >= 2:
            edge_line = _offset_2d_raw(out_pts, -0.5 * w_out + 0.12)
            _add_paint(white_verts, white_faces, edge_line, 0.10, 0.009)

    # Continental Zebra Crosswalks
    for cw in city_data.get("crosswalks") or ():
        cw_pts = cw.get("shape") or ()
        cw_w = float(cw.get("width_m", 3.0))
        if len(cw_pts) < 2:
            continue
        x0, y0 = float(cw_pts[0][0]), float(cw_pts[0][1])
        x1, y1 = float(cw_pts[-1][0]), float(cw_pts[-1][1])
        span_cw = math.hypot(x1 - x0, y1 - y0)
        if span_cw < 1.2:
            continue
        ux, uy = (x1 - x0) / span_cw, (y1 - y0) / span_cw
        # Traffic direction is perpendicular to crossing axis
        px, py = -uy, ux
        stripe_pitch = 0.96
        n_stripes = max(2, int((span_cw - 0.5) / stripe_pitch))
        start_s = 0.5 * (span_cw - (n_stripes - 1) * stripe_pitch)
        half_len = 0.44 * cw_w
        for s_i in range(n_stripes):
            d = start_s + s_i * stripe_pitch
            cx_s = x0 + ux * d
            cy_s = y0 + uy * d
            seg = [
                [cx_s - px * half_len, cy_s - py * half_len],
                [cx_s + px * half_len, cy_s + py * half_len],
            ]
            _add_paint(white_verts, white_faces, seg, 0.44, 0.0105)

    # Stop bars ONLY in regulated scenarios — NEVER in signal-free unregulated weaving!
    if not is_signal_free:
        for sb in city_data.get("stop_bars") or ():
            sb_pts = sb.get("shape") or ()
            if len(sb_pts) >= 2:
                _add_paint(white_verts, white_faces, sb_pts, 0.42, 0.011)

    white_obj = _create_mesh_object(
        bpy, "RoadMarkingsWhite", white_verts, white_faces, col_city, mats["paint_white"]
    )
    yellow_obj = _create_mesh_object(
        bpy, "RoadMarkingsYellow", yellow_verts, yellow_faces, col_city, mats["paint_yellow"]
    )
    for p_obj in (white_obj, yellow_obj):
        if p_obj is not None and hasattr(p_obj, "visible_shadow"):
            p_obj.visible_shadow = False

    # 4. Raised 3D Sidewalks & Curbs
    _build_extruded_ribbons(
        bpy=bpy,
        name="SidewalkSlabs",
        ribbons=list(city_data.get("sidewalks") or ()),
        z_bottom=-0.02,
        z_top=0.145,
        origin_xy=origin_xy,
        col=col_city,
        mat=mats["sidewalk"],
    )
    _build_extruded_ribbons(
        bpy=bpy,
        name="ConcreteCurbs",
        ribbons=list(city_data.get("curbs") or ()),
        z_bottom=-0.02,
        z_top=0.155,
        origin_xy=origin_xy,
        col=col_city,
        mat=mats["curb"],
    )

    # 5. Extruded 3D Real OSM Buildings with Metric Facade UVs & Parapets
    _build_osm_buildings(
        bpy=bpy,
        bmesh=bmesh,
        buildings=list(city_data.get("buildings") or ()),
        origin_xy=origin_xy,
        col=col_city,
        mats=mats,
    )

    # 6. Instanced Architectural Streetlamps & Organic Multi-Canopy Street Trees
    _spawn_trees_and_lamps(
        bpy=bpy,
        bmesh=bmesh,
        trees=list(city_data.get("trees") or ()),
        lamps=list(city_data.get("streetlamps") or ()),
        origin_xy=origin_xy,
        time_of_day=time_of_day,
        col_props=col_props,
        mats=mats,
    )

    # 7. Closed-Lane Safety Cones (if any lanes are blocked by roadblocks/incidents)
    if closed_lanes:
        closed_set = set(closed_lanes)
        cone_mesh = _build_traffic_cone_mesh(bpy, bmesh, mats)
        for ln in lanes:
            if str(ln["lane_id"]) in closed_set:
                pts = ln.get("shape") or ()
                if len(pts) >= 2:
                    x0, y0 = float(pts[0][0]) - ox, float(pts[0][1]) - oy
                    x1, y1 = float(pts[1][0]) - ox, float(pts[1][1]) - oy
                    yaw = math.atan2(y1 - y0, x1 - x0)
                    nx, ny = -math.sin(yaw), math.cos(yaw)
                    for k_c, lat in enumerate((-0.9, 0.0, 0.9)):
                        c_obj = bpy.data.objects.new(f"SafetyCone_{ln['lane_id']}_{k_c}", cone_mesh)
                        c_obj.location = (
                            x0 + math.cos(yaw) * 2.5 + nx * lat,
                            y0 + math.sin(yaw) * 2.5 + ny * lat,
                            0.0,
                        )
                        col_props.objects.link(c_obj)

    # 8. Regulated Traffic Signal Poles (strictly omitted when is_signal_free == True!)
    if not is_signal_free:
        _build_regulated_signals(
            bpy=bpy,
            bmesh=bmesh,
            signals=list(city_data.get("signals") or ()),
            tls_by_frame=tls_by_frame,
            origin_xy=origin_xy,
            col_props=col_props,
            mats=mats,
            frame_count=frame_count,
        )


def _offset_2d_raw(pts: Sequence[Sequence[float]], offset_left_m: float) -> list[list[float]]:
    n = len(pts)
    if n < 2:
        return [[float(p[0]), float(p[1])] for p in pts]
    norms: list[tuple[float, float]] = []
    for i in range(n - 1):
        dx = float(pts[i + 1][0]) - float(pts[i][0])
        dy = float(pts[i + 1][1]) - float(pts[i][1])
        d = max(1e-6, math.hypot(dx, dy))
        norms.append((-dy / d, dx / d))
    out: list[list[float]] = []
    for i in range(n):
        if i == 0:
            nx, ny = norms[0]
        elif i == n - 1:
            nx, ny = norms[-1]
        else:
            nx = norms[i - 1][0] + norms[i][0]
            ny = norms[i - 1][1] + norms[i][1]
            nl = max(1e-6, math.hypot(nx, ny))
            nx, ny = nx / nl, ny / nl
        out.append([float(pts[i][0]) + nx * offset_left_m, float(pts[i][1]) + ny * offset_left_m])
    return out


def _trim_polyline_ends(pts: Sequence[Sequence[float]], trim_m: float) -> list[list[float]]:
    if len(pts) < 2:
        return []
    cum = [0.0]
    for i in range(len(pts) - 1):
        cum.append(cum[-1] + math.hypot(float(pts[i + 1][0]) - float(pts[i][0]), float(pts[i + 1][1]) - float(pts[i][1])))
    total = cum[-1]
    if total <= 2.0 * trim_m + 0.8:
        return []

    def _sample_at(s_target: float) -> list[float]:
        for idx in range(len(cum) - 1):
            if cum[idx + 1] >= s_target - 1e-7:
                ds = max(1e-6, cum[idx + 1] - cum[idx])
                f = max(0.0, min(1.0, (s_target - cum[idx]) / ds))
                return [
                    float(pts[idx][0]) + f * (float(pts[idx + 1][0]) - float(pts[idx][0])),
                    float(pts[idx][1]) + f * (float(pts[idx + 1][1]) - float(pts[idx][1])),
                ]
        return [float(pts[-1][0]), float(pts[-1][1])]

    s_lo = trim_m
    s_hi = total - trim_m
    res = [_sample_at(s_lo)]
    for idx in range(1, len(pts) - 1):
        if s_lo < cum[idx] < s_hi:
            res.append([float(pts[idx][0]), float(pts[idx][1])])
    res.append(_sample_at(s_hi))
    return res


def _dash_segments(
    pts: Sequence[Sequence[float]],
    *,
    dash_m: float,
    gap_m: float,
    trim_ends_m: float,
) -> list[list[list[float]]]:
    trimmed = _trim_polyline_ends(pts, trim_ends_m)
    if len(trimmed) < 2:
        return []
    cum = [0.0]
    for i in range(len(trimmed) - 1):
        cum.append(
            cum[-1]
            + math.hypot(trimmed[i + 1][0] - trimmed[i][0], trimmed[i + 1][1] - trimmed[i][1])
        )
    total = cum[-1]
    if total < dash_m:
        return []

    def _pt_at(s_val: float) -> list[float]:
        for idx in range(len(cum) - 1):
            if cum[idx + 1] >= s_val - 1e-7:
                ds = max(1e-6, cum[idx + 1] - cum[idx])
                f = max(0.0, min(1.0, (s_val - cum[idx]) / ds))
                return [
                    trimmed[idx][0] + f * (trimmed[idx + 1][0] - trimmed[idx][0]),
                    trimmed[idx][1] + f * (trimmed[idx + 1][1] - trimmed[idx][1]),
                ]
        return [trimmed[-1][0], trimmed[-1][1]]

    dashes: list[list[list[float]]] = []
    s = 0.0
    period = dash_m + gap_m
    while s + dash_m <= total:
        s_end = s + dash_m
        seg = [_pt_at(s)]
        for idx in range(1, len(trimmed) - 1):
            if s < cum[idx] < s_end:
                seg.append(trimmed[idx])
        seg.append(_pt_at(s_end))
        dashes.append(seg)
        s += period
    return dashes


def _build_extruded_ribbons(
    *,
    bpy: Any,
    name: str,
    ribbons: Sequence[Mapping[str, Any]],
    z_bottom: float,
    z_top: float,
    origin_xy: tuple[float, float],
    col: Any,
    mat: Any,
) -> None:
    verts: list[tuple[float, float, float]] = []
    faces: list[Sequence[int]] = []
    for rb in ribbons:
        pts = rb.get("shape") or ()
        w = float(rb.get("width_m", 2.4))
        v_top, f_top, _ = _ribbon_quad_strip(pts, w, z_top, origin_xy)
        if not v_top:
            continue
        base_top = len(verts)
        verts.extend(v_top)
        base_bot = len(verts)
        verts.extend([(vx, vy, z_bottom) for vx, vy, _ in v_top])
        for q in f_top:
            faces.append((base_top + q[0], base_top + q[1], base_top + q[2], base_top + q[3]))
        n_pairs = len(v_top) // 2
        for i in range(n_pairs - 1):
            # Right side skirt (even indices)
            t0, t1 = base_top + 2 * i, base_top + 2 * (i + 1)
            b0, b1 = base_bot + 2 * i, base_bot + 2 * (i + 1)
            faces.append((b0, b1, t1, t0))
            # Left side skirt (odd indices)
            tl0, tl1 = base_top + 2 * i + 1, base_top + 2 * (i + 1) + 1
            bl0, bl1 = base_bot + 2 * i + 1, base_bot + 2 * (i + 1) + 1
            faces.append((tl0, tl1, bl1, bl0))
        # Start and end caps
        faces.append((base_bot + 1, base_bot + 0, base_top + 0, base_top + 1))
        last = 2 * (n_pairs - 1)
        faces.append((base_bot + last, base_bot + last + 1, base_top + last + 1, base_top + last))

    rib_obj = _create_mesh_object(bpy, name, verts, faces, col, mat, smooth=True)
    if rib_obj is not None:
        bev_r = rib_obj.modifiers.new(name="CurbBevel", type="BEVEL")
        bev_r.width = 0.026
        bev_r.segments = 2
        bev_r.limit_method = "ANGLE"
        bev_r.angle_limit = math.radians(42.0)
        wn_r = rib_obj.modifiers.new(name="CurbWeightedNormal", type="WEIGHTED_NORMAL")
        wn_r.mode = "FACE_AREA_WITH_ANGLE"
        wn_r.weight = 85


def _inset_ccw_polygon_2d(
    pts2d: Sequence[tuple[float, float]],
    inset_m: float,
) -> list[tuple[float, float]]:
    """Compute mitered inward-inset 2D vertices for a CCW footprint polygon."""
    n = len(pts2d)
    if n < 3:
        return list(pts2d)
    inward_norms: list[tuple[float, float]] = []
    for i in range(n):
        j = (i + 1) % n
        dx = pts2d[j][0] - pts2d[i][0]
        dy = pts2d[j][1] - pts2d[i][1]
        seg_l = max(1e-6, math.hypot(dx, dy))
        inward_norms.append((-dy / seg_l, dx / seg_l))
    out: list[tuple[float, float]] = []
    for i in range(n):
        n_prev = inward_norms[(i - 1) % n]
        n_curr = inward_norms[i]
        mx = n_prev[0] + n_curr[0]
        my = n_prev[1] + n_curr[1]
        ml = math.hypot(mx, my)
        if ml < 1e-4:
            ix, iy = n_curr[0] * inset_m, n_curr[1] * inset_m
        else:
            mx /= ml
            my /= ml
            denom = max(0.45, mx * n_curr[0] + my * n_curr[1])
            step = min(2.0 * inset_m, inset_m / denom)
            ix, iy = mx * step, my * step
        out.append((pts2d[i][0] + ix, pts2d[i][1] + iy))
    return out


def _build_osm_buildings(
    *,
    bpy: Any,
    bmesh: Any,
    buildings: Sequence[Mapping[str, Any]],
    origin_xy: tuple[float, float],
    col: Any,
    mats: Mapping[str, Any],
) -> None:
    """Batch real 3D OSM buildings with ground-floor storefront plinths, cornices, 3D parapet coping, & rooftop HVAC."""
    if not buildings:
        return
    ox, oy = origin_xy
    by_style: dict[str, list[Mapping[str, Any]]] = {}
    for b in buildings:
        style = str(b.get("arch_style", "modern_concrete"))
        by_style.setdefault(style, []).append(b)

    hvac_bm = bmesh.new()

    for style_name, b_group in sorted(by_style.items()):
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")
        mat_facade = mats.get(f"facade_{style_name}", mats["facade_modern_concrete"])
        mat_roof = mats["roof"]
        mat_plinth = mats["storefront_plinth"]
        mat_coping = mats["parapet_coping"]

        for bldg in b_group:
            fp_raw = bldg.get("footprint") or ()
            shifted = [(float(p[0]) - ox, float(p[1]) - oy) for p in fp_raw]
            pts2d, tris = _triangulate_polygon_2d(shifted)
            if len(pts2d) < 3 or not tris:
                continue

            h_m = max(3.5, float(bldg.get("height_m", 10.5)))
            parapet_h = max(0.42, float(bldg.get("parapet_height_m", 0.55)))
            z_top = h_m + parapet_h
            n_pts = len(pts2d)

            # Ground-floor architectural storefront plinth on multi-story urban buildings
            has_plinth = h_m >= 5.8
            plinth_h = min(4.20, 0.44 * h_m) if has_plinth else 0.0

            coping_w = 0.34
            inner_pts2d = _inset_ccw_polygon_2d(pts2d, coping_w)
            cornice_pts2d = _inset_ccw_polygon_2d(pts2d, -0.10) if has_plinth else pts2d

            bot_verts = [bm.verts.new((px, py, -0.05)) for px, py in pts2d]
            top_verts = [bm.verts.new((px, py, z_top)) for px, py in pts2d]
            top_in_verts = [bm.verts.new((px, py, z_top)) for px, py in inner_pts2d]
            roof_in_verts = [bm.verts.new((px, py, h_m)) for px, py in inner_pts2d]
            plinth_verts = [bm.verts.new((px, py, plinth_h)) for px, py in pts2d] if has_plinth else None

            # Exterior walls with exact metric (u_along_meters, z_height_meters) UV coordinates!
            u_cum = 0.0
            for i in range(n_pts):
                j = (i + 1) % n_pts
                seg_len = math.hypot(pts2d[j][0] - pts2d[i][0], pts2d[j][1] - pts2d[i][1])
                if seg_len < 1e-3:
                    continue
                if plinth_verts is not None:
                    # Ground-floor storefront plinth band (material_index = 2)
                    f_pl = bm.faces.new((bot_verts[i], bot_verts[j], plinth_verts[j], plinth_verts[i]))
                    f_pl.material_index = 2
                    lp = f_pl.loops
                    lp[0][uv_layer].uv = (u_cum, 0.0)
                    lp[1][uv_layer].uv = (u_cum + seg_len, 0.0)
                    lp[2][uv_layer].uv = (u_cum + seg_len, plinth_h)
                    lp[3][uv_layer].uv = (u_cum, plinth_h)

                    # Upper architectural window/masonry stories above plinth (material_index = 0)
                    upper_h = max(0.5, z_top - plinth_h)
                    f_up = bm.faces.new((plinth_verts[i], plinth_verts[j], top_verts[j], top_verts[i]))
                    f_up.material_index = 0
                    lu = f_up.loops
                    lu[0][uv_layer].uv = (u_cum, 0.0)
                    lu[1][uv_layer].uv = (u_cum + seg_len, 0.0)
                    lu[2][uv_layer].uv = (u_cum + seg_len, upper_h)
                    lu[3][uv_layer].uv = (u_cum, upper_h)
                else:
                    f_wall = bm.faces.new((bot_verts[i], bot_verts[j], top_verts[j], top_verts[i]))
                    f_wall.material_index = 0
                    loops = f_wall.loops
                    loops[0][uv_layer].uv = (u_cum, 0.0)
                    loops[1][uv_layer].uv = (u_cum + seg_len, 0.0)
                    loops[2][uv_layer].uv = (u_cum + seg_len, z_top)
                    loops[3][uv_layer].uv = (u_cum, z_top)

                # 3D Parapet stone coping cap + inner parapet return wall (material_index = 3)
                f_cap = bm.faces.new((top_verts[i], top_verts[j], top_in_verts[j], top_in_verts[i]))
                f_cap.material_index = 3
                f_ret = bm.faces.new((top_in_verts[i], top_in_verts[j], roof_in_verts[j], roof_in_verts[i]))
                f_ret.material_index = 3

                u_cum += seg_len

            # Subtle projecting stone cornice ledge between ground-floor storefront plinth and upper facade
            if has_plinth:
                c_bot_out = [bm.verts.new((px, py, plinth_h - 0.08)) for px, py in cornice_pts2d]
                c_top_out = [bm.verts.new((px, py, plinth_h + 0.09)) for px, py in cornice_pts2d]
                c_top_in = [bm.verts.new((px, py, plinth_h + 0.09)) for px, py in pts2d]
                c_bot_in = [bm.verts.new((px, py, plinth_h - 0.08)) for px, py in pts2d]
                for i in range(n_pts):
                    j = (i + 1) % n_pts
                    if math.hypot(pts2d[j][0] - pts2d[i][0], pts2d[j][1] - pts2d[i][1]) < 1e-3:
                        continue
                    for quad_vs in (
                        (c_bot_out[i], c_bot_out[j], c_top_out[j], c_top_out[i]),
                        (c_top_out[i], c_top_out[j], c_top_in[j], c_top_in[i]),
                        (c_bot_in[i], c_bot_in[j], c_bot_out[j], c_bot_out[i]),
                    ):
                        fc = bm.faces.new(quad_vs)
                        fc.material_index = 3

            # Recessed roof deck at z = h_m (material slot 1)
            for t0, t1, t2 in tris:
                if len({t0, t1, t2}) == 3:
                    f_rf = bm.faces.new((roof_in_verts[t0], roof_in_verts[t1], roof_in_verts[t2]))
                    f_rf.material_index = 1

            # Rooftop mechanical HVAC chillers & elevator bulkhead boxes
            poly_area = abs(_signed_area_2d(pts2d))
            if (bool(bldg.get("has_rooftop_hvac", False)) or h_m >= 8.2) and poly_area >= 55.0:
                cx_b = sum(p[0] for p in pts2d) / float(n_pts)
                cy_b = sum(p[1] for p in pts2d) / float(n_pts)
                if _point_in_poly_2d(cx_b, cy_b, inner_pts2d):
                    _bmesh_add_box(hvac_bm, cx_b, cy_b, h_m, 2.7, 1.9, 1.42)
                    if poly_area >= 135.0 and _point_in_poly_2d(cx_b + 2.6, cy_b - 1.4, inner_pts2d):
                        _bmesh_add_box(hvac_bm, cx_b + 2.6, cy_b - 1.4, h_m, 1.65, 1.45, 0.96)

        mesh_b = bpy.data.meshes.new(f"OSM_Buildings_{style_name}")
        bm.to_mesh(mesh_b)
        bm.free()
        mesh_b.materials.append(mat_facade)
        mesh_b.materials.append(mat_roof)
        mesh_b.materials.append(mat_plinth)
        mesh_b.materials.append(mat_coping)
        obj_b = bpy.data.objects.new(f"OSM_Buildings_{style_name}", mesh_b)
        col.objects.link(obj_b)

    if len(hvac_bm.verts) > 0:
        mesh_hv = bpy.data.meshes.new("OSM_Rooftop_HVAC")
        hvac_bm.to_mesh(mesh_hv)
        mesh_hv.materials.append(mats["hvac"])
        obj_hv = bpy.data.objects.new("OSM_Rooftop_HVAC", mesh_hv)
        col.objects.link(obj_hv)
    hvac_bm.free()


def _bmesh_add_box(
    bm: Any,
    cx: float,
    cy: float,
    z0: float,
    lx: float,
    wy: float,
    hz: float,
    *,
    mat_idx: int = 0,
    smooth: bool = False,
) -> list[Any]:
    hx, hy = 0.5 * lx, 0.5 * wy
    z1 = z0 + hz
    v = [
        bm.verts.new((cx - hx, cy - hy, z0)),
        bm.verts.new((cx + hx, cy - hy, z0)),
        bm.verts.new((cx + hx, cy + hy, z0)),
        bm.verts.new((cx - hx, cy + hy, z0)),
        bm.verts.new((cx - hx, cy - hy, z1)),
        bm.verts.new((cx + hx, cy - hy, z1)),
        bm.verts.new((cx + hx, cy + hy, z1)),
        bm.verts.new((cx - hx, cy + hy, z1)),
    ]
    quads = (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    )
    created: list[Any] = []
    for q in quads:
        f = bm.faces.new((v[q[0]], v[q[1]], v[q[2]], v[q[3]]))
        f.material_index = mat_idx
        f.smooth = smooth
        created.append(f)
    return created


def _spawn_trees_and_lamps(
    *,
    bpy: Any,
    bmesh: Any,
    trees: Sequence[Mapping[str, Any]],
    lamps: Sequence[Mapping[str, Any]],
    origin_xy: tuple[float, float],
    time_of_day: str,
    col_props: Any,
    mats: Mapping[str, Any],
) -> None:
    from mathutils import Matrix

    ox, oy = origin_xy
    # 3 distinct botanical multi-clump street tree mesh variants (scaffold branches + displaced leafy tufts)
    if trees:
        from mathutils import Vector

        variant_configs = (
            (0.0, 1.00, 1.00),
            (2.15, 1.06, 0.95),
            (4.35, 0.94, 1.05),
        )
        # 26 organic canopy tuft centers (bx, by, bz, radius, z_squash)
        base_tufts = (
            (0.00, 0.00, 4.65, 1.08, 0.78),
            (0.95, 0.35, 4.05, 0.92, 0.76),
            (-0.92, 0.42, 4.12, 0.94, 0.76),
            (0.32, -0.98, 3.98, 0.90, 0.75),
            (-0.42, -0.88, 4.08, 0.88, 0.76),
            (0.78, -0.62, 4.32, 0.84, 0.78),
            (-0.78, -0.45, 4.42, 0.86, 0.78),
            (0.45, 0.88, 4.22, 0.88, 0.75),
            (-0.35, 0.95, 4.18, 0.86, 0.75),
            (1.32, -0.10, 3.72, 0.74, 0.72),
            (-1.28, 0.08, 3.78, 0.76, 0.72),
            (0.08, 1.32, 3.75, 0.74, 0.72),
            (-0.12, -1.28, 3.70, 0.72, 0.72),
            (0.88, 0.82, 3.82, 0.70, 0.74),
            (-0.86, 0.80, 3.86, 0.72, 0.74),
            (0.82, -0.86, 3.80, 0.68, 0.74),
            (-0.84, -0.82, 3.84, 0.70, 0.74),
            (0.55, 0.25, 5.18, 0.88, 0.80),
            (-0.58, 0.28, 5.12, 0.86, 0.80),
            (0.18, -0.56, 5.15, 0.85, 0.80),
            (-0.22, 0.58, 5.22, 0.82, 0.80),
            (0.68, -0.35, 4.88, 0.74, 0.78),
            (-0.66, -0.38, 4.92, 0.75, 0.78),
            (0.16, 0.14, 5.76, 0.82, 0.76),
            (-0.24, -0.18, 5.68, 0.76, 0.76),
            (0.02, -0.04, 6.08, 0.64, 0.74),
        )
        tree_meshes: list[Any] = []
        for var_idx, (phase, xy_jit, z_jit) in enumerate(variant_configs):
            bm_t = bmesh.new()
            # Tapered fissured trunk
            bmesh.ops.create_cone(
                bm_t,
                cap_ends=True,
                cap_tris=False,
                segments=12,
                radius1=0.21,
                radius2=0.115,
                depth=2.85,
                matrix=Matrix.Translation((0.0, 0.0, 1.425)),
            )
            # 5 splayed woody scaffold branches visible beneath lower foliage crown
            for b_i in range(5):
                b_az = phase + b_i * (2.0 * math.pi / 5.0)
                b_tilt = 0.62 + 0.08 * math.sin(phase + 2.1 * b_i)
                b_len = 1.55 + 0.16 * math.cos(phase + 1.4 * b_i)
                m_br = (
                    Matrix.Translation((0.0, 0.0, 2.45 + 0.10 * (b_i % 3)))
                    @ Matrix.Rotation(b_az, 4, "Z")
                    @ Matrix.Rotation(b_tilt, 4, "Y")
                    @ Matrix.Translation((0.0, 0.0, 0.5 * b_len))
                )
                bmesh.ops.create_cone(
                    bm_t,
                    cap_ends=True,
                    cap_tris=False,
                    segments=8,
                    radius1=0.088,
                    radius2=0.036,
                    depth=b_len,
                    matrix=m_br,
                )
            for v_bk in bm_t.verts:
                # Subtle organic trunk/branch bark gnarl
                v_bk.co.x += 0.024 * math.sin(3.1 * v_bk.co.z + phase)
                v_bk.co.y += 0.024 * math.cos(2.7 * v_bk.co.z - phase)
            bark_faces = set(bm_t.faces)
            for f in bark_faces:
                f.material_index = 0
                f.smooth = True

            # 26 multi-scale subdivided foliage clumps with 3D botanical leaf-tuft displacement
            v_before = len(bm_t.verts)
            for t_i, (bx, by, bz, br, z_sq) in enumerate(base_tufts):
                ang_off = 0.18 * math.sin(phase + 1.9 * t_i)
                ca, sa = math.cos(ang_off), math.sin(ang_off)
                rx = (bx * ca - by * sa) * xy_jit
                ry = (bx * sa + by * ca) * xy_jit
                rz = bz * z_jit
                rr = br * (0.94 + 0.10 * math.cos(phase + 2.7 * t_i))
                m_clump = Matrix.Translation((rx, ry, rz)) @ Matrix.Diagonal((1.0, 1.0, z_sq, 1.0))
                bmesh.ops.create_icosphere(
                    bm_t,
                    subdivisions=3,
                    radius=rr,
                    matrix=m_clump,
                )

            bm_t.verts.index_update()
            crown_center = Vector((0.0, 0.0, 4.55 * z_jit))
            for v_lf in bm_t.verts:
                if v_lf.index < v_before:
                    continue
                px, py, pz = v_lf.co.x, v_lf.co.y, v_lf.co.z
                # Multi-frequency crinkled leaf-cluster displacement breaks any spherical contour!
                n1 = math.sin(4.8 * px + 5.2 * py + phase) * math.cos(4.6 * pz - 0.7 * phase)
                n2 = math.cos(9.6 * py - 8.4 * pz + 1.6 * phase) * math.sin(8.9 * px + phase)
                n3 = math.sin(15.7 * px + 13.9 * py - 11.3 * pz)
                disp = 0.21 * n1 + 0.13 * n2 + 0.075 * n3
                out_dir = v_lf.co - crown_center
                if out_dir.length > 1e-4:
                    out_dir.normalize()
                    v_lf.co += out_dir * disp
                    v_lf.co.z -= 0.05 * max(0.0, math.hypot(px, py) - 0.9)

            for f in bm_t.faces:
                if f not in bark_faces:
                    f.material_index = 1
                    f.smooth = True

            t_mesh = bpy.data.meshes.new(f"SharedStreetTreeMesh_{var_idx}")
            bm_t.to_mesh(t_mesh)
            bm_t.free()
            t_mesh.materials.append(mats["bark"])
            t_mesh.materials.append(mats["foliage"])
            tree_meshes.append(t_mesh)

        for idx_t, tr in enumerate(trees):
            tx = float(tr["xy"][0]) - ox
            ty = float(tr["xy"][1]) - oy
            h_scale = float(tr.get("height_m", 7.0)) / 6.5
            r_scale = float(tr.get("canopy_radius_m", 2.5)) / 2.25
            seed = float(tr.get("seed", 0.5))
            t_mesh_sel = tree_meshes[idx_t % len(tree_meshes)]
            t_obj = bpy.data.objects.new(f"StreetTree_{idx_t}", t_mesh_sel)
            t_obj.location = (tx, ty, 0.12)
            t_obj.scale = (r_scale * (0.95 + 0.10 * seed), r_scale * (1.03 - 0.08 * seed), h_scale)
            t_obj.rotation_euler = (0.0, 0.0, seed * 2.0 * math.pi + 1.1 * idx_t)
            col_props.objects.link(t_obj)

    # Shared architectural streetlamp mesh (+X arm overhangs roadway)
    if lamps:
        bm_l = bmesh.new()
        bmesh.ops.create_cone(
            bm_l,
            cap_ends=True,
            cap_tris=False,
            segments=10,
            radius1=0.095,
            radius2=0.055,
            depth=6.1,
            matrix=Matrix.Translation((0.0, 0.0, 3.05)),
        )
        # Cantilever luminaire arm extending +1.35m toward roadway
        _bmesh_add_box(bm_l, 0.68, 0.0, 5.98, 1.45, 0.09, 0.08, mat_idx=0, smooth=True)
        # Sleek LED head housing & downward emissive lens (mat_idx=1)
        _bmesh_add_box(bm_l, 1.32, 0.0, 5.95, 0.52, 0.24, 0.09, mat_idx=0, smooth=True)
        _bmesh_add_box(bm_l, 1.32, 0.0, 5.91, 0.44, 0.18, 0.03, mat_idx=1, smooth=False)

        lamp_mesh = bpy.data.meshes.new("SharedStreetlampMesh")
        bm_l.to_mesh(lamp_mesh)
        bm_l.free()
        lamp_mesh.materials.append(mats["dark_steel"])
        lamp_mesh.materials.append(mats["lamp_led"])

        is_dusk = time_of_day == "dusk_twilight"
        for idx_l, lp in enumerate(lamps):
            lx = float(lp["xy"][0]) - ox
            ly = float(lp["xy"][1]) - oy
            yaw = float(lp.get("yaw_ccw_rad", 0.0))
            l_obj = bpy.data.objects.new(f"Streetlamp_{idx_l}", lamp_mesh)
            l_obj.location = (lx, ly, 0.12)
            l_obj.rotation_euler = (0.0, 0.0, yaw)
            col_props.objects.link(l_obj)

            # At dusk/twilight, add warm pool-of-light point lamps on lamps near the hero intersection!
            if is_dusk and (lx * lx + ly * ly) <= 85.0 * 85.0:
                pt_light = bpy.data.lights.new(f"LampPool_{idx_l}", type="POINT")
                pt_light.energy = 240.0
                pt_light.color = (1.0, 0.82, 0.56)
                pt_light.shadow_soft_size = 0.35
                pt_obj = bpy.data.objects.new(f"LampPool_{idx_l}", pt_light)
                pt_obj.location = (
                    lx + 1.32 * math.cos(yaw),
                    ly + 1.32 * math.sin(yaw),
                    5.78,
                )
                col_props.objects.link(pt_obj)


def _build_traffic_cone_mesh(bpy: Any, bmesh: Any, mats: Mapping[str, Any]) -> Any:
    from mathutils import Matrix

    bm = bmesh.new()
    _bmesh_add_box(bm, 0.0, 0.0, 0.0, 0.38, 0.38, 0.04, mat_idx=0)
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=12,
        radius1=0.14,
        radius2=0.04,
        depth=0.72,
        matrix=Matrix.Translation((0.0, 0.0, 0.40)),
    )
    mesh = bpy.data.meshes.new("TrafficConeMesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats["cone"])
    return mesh


def _build_regulated_signals(
    *,
    bpy: Any,
    bmesh: Any,
    signals: Sequence[Mapping[str, Any]],
    tls_by_frame: Sequence[Mapping[str, str]],
    origin_xy: tuple[float, float],
    col_props: Any,
    mats: Mapping[str, Any],
    frame_count: int,
) -> None:
    """Render cantilevered traffic signals ONLY when is_signal_free == False."""
    if not signals:
        return
    from mathutils import Matrix

    ox, oy = origin_xy
    m_sig = bpy.data.materials.new("Mat_TrafficSignalLamp")
    m_sig.use_nodes = True
    nt_s = m_sig.node_tree
    b_s = nt_s.nodes.get("Principled BSDF")
    oi_s = nt_s.nodes.new("ShaderNodeObjectInfo")
    nt_s.links.new(oi_s.outputs["Color"], b_s.inputs["Base Color"])
    nt_s.links.new(oi_s.outputs["Color"], b_s.inputs["Emission Color"])
    _set_input(b_s, "Emission Strength", 18.0)

    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        segments=10,
        radius1=0.11,
        radius2=0.08,
        depth=5.4,
        matrix=Matrix.Translation((0.0, 0.0, 2.7)),
    )
    _bmesh_add_box(bm, 0.0, 0.0, 4.6, 0.32, 0.32, 0.92, mat_idx=0)
    pole_mesh = bpy.data.meshes.new("SignalPoleMesh")
    bm.to_mesh(pole_mesh)
    bm.free()
    pole_mesh.materials.append(mats["dark_steel"])

    bm_bulb = bmesh.new()
    bmesh.ops.create_icosphere(bm_bulb, subdivisions=2, radius=0.14)
    bulb_mesh = bpy.data.meshes.new("SignalBulbMesh")
    bm_bulb.to_mesh(bulb_mesh)
    bm_bulb.free()
    bulb_mesh.materials.append(m_sig)

    frames_1b = list(range(1, frame_count + 1))
    for idx_s, sig in enumerate(signals):
        sx = float(sig["stop_xy"][0]) - ox
        sy = float(sig["stop_xy"][1]) - oy
        tls_id = str(sig.get("tls_id", ""))
        link_idx = int(sig.get("link_index", 0))

        p_obj = bpy.data.objects.new(f"TLSPole_{idx_s}", pole_mesh)
        p_obj.location = (sx, sy, 0.0)
        col_props.objects.link(p_obj)

        b_obj = bpy.data.objects.new(f"TLSBulb_{idx_s}", bulb_mesh)
        b_obj.location = (sx, sy, 5.05)
        b_obj.color = (0.08, 0.85, 0.12, 1.0)
        col_props.objects.link(b_obj)

        if tls_by_frame and len(tls_by_frame) >= frame_count:
            r_vals, g_vals, bl_vals = [], [], []
            for f_i in range(frame_count):
                state_str = str(tls_by_frame[f_i].get(tls_id, "G"))
                ch = state_str[link_idx] if 0 <= link_idx < len(state_str) else "G"
                if ch in ("r", "R"):
                    rgb = (0.95, 0.04, 0.03)
                elif ch in ("y", "Y"):
                    rgb = (0.98, 0.58, 0.02)
                else:
                    rgb = (0.05, 0.90, 0.18)
                r_vals.append(rgb[0])
                g_vals.append(rgb[1])
                bl_vals.append(rgb[2])
            _bake_fcurve_channel(b_obj, "color", 0, frames_1b, r_vals, interpolation="CONSTANT")
            _bake_fcurve_channel(b_obj, "color", 1, frames_1b, g_vals, interpolation="CONSTANT")
            _bake_fcurve_channel(b_obj, "color", 2, frames_1b, bl_vals, interpolation="CONSTANT")


# ==============================================================================
# 1:1 Collider-Exact Procedural Multi-Class 3D Vehicle Rig Builder
# ==============================================================================


# Longitudinal station profiles (u in [-0.486, +0.486] for body skin so proud LED lamps sit inside [-0.5, +0.5]):
# Each station: (u_x, z_bot_frac_of_H, z_top_frac_of_H, y_bot_frac_of_W, y_top_frac_of_W, is_cabin_zone)
_VEHICLE_PROFILES: dict[str, tuple[tuple[float, float, float, float, float, bool], ...]] = {
    "compact_ev": (
        (-0.486, 0.21, 0.52, 0.84, 0.84, False),
        (-0.445, 0.19, 0.64, 0.92, 0.88, False),
        (-0.355, 0.19, 0.91, 0.92, 0.82, True),
        (-0.140, 0.19, 1.00, 0.92, 0.80, True),
        (0.110, 0.19, 0.97, 0.92, 0.81, True),
        (0.285, 0.19, 0.63, 0.92, 0.90, False),
        (0.445, 0.19, 0.51, 0.92, 0.88, False),
        (0.486, 0.21, 0.39, 0.84, 0.82, False),
    ),
    "sedan": (
        (-0.486, 0.21, 0.52, 0.84, 0.84, False),
        (-0.445, 0.19, 0.64, 0.92, 0.90, False),
        (-0.335, 0.19, 0.67, 0.92, 0.89, False),
        (-0.205, 0.19, 0.97, 0.92, 0.79, True),
        (0.070, 0.19, 1.00, 0.92, 0.79, True),
        (0.255, 0.19, 0.63, 0.92, 0.90, False),
        (0.445, 0.19, 0.51, 0.92, 0.88, False),
        (0.486, 0.21, 0.39, 0.84, 0.82, False),
    ),
    "suv": (
        (-0.486, 0.21, 0.56, 0.85, 0.86, False),
        (-0.445, 0.19, 0.68, 0.93, 0.88, False),
        (-0.365, 0.19, 0.96, 0.93, 0.83, True),
        (-0.160, 0.19, 1.00, 0.93, 0.83, True),
        (0.145, 0.19, 0.99, 0.93, 0.83, True),
        (0.295, 0.19, 0.64, 0.93, 0.92, False),
        (0.450, 0.19, 0.56, 0.93, 0.90, False),
        (0.486, 0.21, 0.44, 0.85, 0.84, False),
    ),
    "delivery_van": (
        (-0.486, 0.18, 0.94, 0.88, 0.91, False),
        (-0.455, 0.16, 1.00, 0.94, 0.94, False),
        (0.195, 0.16, 1.00, 0.94, 0.94, False),
        (0.285, 0.16, 0.97, 0.94, 0.90, True),
        (0.415, 0.17, 0.60, 0.94, 0.91, False),
        (0.486, 0.19, 0.42, 0.86, 0.85, False),
    ),
    "transit_bus": (
        (-0.490, 0.15, 0.96, 0.92, 0.95, False),
        (-0.470, 0.14, 1.00, 0.96, 0.97, True),
        (0.450, 0.14, 1.00, 0.96, 0.97, True),
        (0.490, 0.15, 0.56, 0.92, 0.93, True),
    ),
    "emergency": (
        (-0.486, 0.18, 0.93, 0.88, 0.90, False),
        (-0.455, 0.16, 0.98, 0.94, 0.93, False),
        (0.145, 0.16, 0.98, 0.94, 0.93, False),
        (0.235, 0.16, 0.95, 0.94, 0.89, True),
        (0.385, 0.17, 0.59, 0.94, 0.91, False),
        (0.486, 0.19, 0.42, 0.86, 0.84, False),
    ),
}


def _build_shared_wheel_mesh(
    bpy: Any,
    bmesh: Any,
    wheel_radius_m: float,
    tire_width_m: float,
    mats: Mapping[str, Any],
) -> Any:
    """Build a treaded automotive tire + 5-spoke machined alloy rim centered at (0,0,0), axis along Y."""
    from mathutils import Matrix

    bm = bmesh.new()
    # Outer vulcanized tire cylinder aligned with local Y axis (mat_idx=0)
    rot_x90 = Matrix.Rotation(0.5 * math.pi, 4, "X")
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=24,
        radius1=wheel_radius_m,
        radius2=wheel_radius_m,
        depth=tire_width_m,
        matrix=rot_x90,
    )
    for f in bm.faces:
        f.material_index = 0
        # Smooth cylindrical tread, flat-shaded +-Y rubber sidewalls so tires never catch mirror sky glare!
        f.smooth = abs(f.normal.y) < 0.5

    # 5-spoke alloy rim + hub on both outboard/inboard faces so both left & right wheels look sharp!
    rim_r = 0.62 * wheel_radius_m
    tire_faces = set(bm.faces)
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=18,
        radius1=0.22 * wheel_radius_m,
        radius2=0.22 * wheel_radius_m,
        depth=tire_width_m + 0.018,
        matrix=rot_x90,
    )
    # 5 radial alloy spokes so wheel_spin_rad rotation is unmistakably legible in video & stills!
    spoke_len = 0.88 * rim_r
    spoke_thick = 0.12 * wheel_radius_m
    for k_sp in range(5):
        ang = k_sp * (2.0 * math.pi / 5.0)
        rot_y = Matrix.Rotation(ang, 4, "Y")
        m_sp = rot_y @ Matrix.Translation((0.46 * spoke_len, 0.0, 0.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m_sp @ Matrix.Diagonal((spoke_len, tire_width_m + 0.014, spoke_thick, 1.0)))

    # Outer alloy rim lip ring
    for side_sign in (-1.0, 1.0):
        bmesh.ops.create_cone(
            bm,
            cap_ends=False,
            segments=24,
            radius1=rim_r,
            radius2=rim_r,
            depth=0.024,
            matrix=Matrix.Translation((0.0, side_sign * (0.5 * tire_width_m - 0.004), 0.0)) @ rot_x90,
        )

    for f in bm.faces:
        if f not in tire_faces:
            f.material_index = 1
            f.smooth = abs(f.normal.y) < 0.5

    mesh = bpy.data.meshes.new(f"WheelMesh_r{wheel_radius_m:.3f}")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats["tire"])
    mesh.materials.append(mats["rim"])
    return mesh


def _sample_profile_with_wheel_arches(
    profile: Sequence[tuple[float, float, float, float, float, bool]],
    *,
    length_m: float,
    wheelbase_m: float,
    wheel_radius_m: float,
) -> list[tuple[float, float, float, float, float, bool]]:
    """Insert crisp paired outer/inner wheelhouse stations over front & rear axles so door panels stay 100% planar."""
    u_min = float(profile[0][0])
    u_max = float(profile[-1][0])
    u_axle = min(0.40, 0.5 * wheelbase_m / max(1.0, length_m))
    du_outer = min(0.098, 1.15 * wheel_radius_m / max(1.0, length_m))
    du_inner = max(0.045, du_outer - max(0.008, 0.045 / max(1.0, length_m)))
    arch_knots = [
        uk
        for uk in (
            -u_axle - du_outer,
            -u_axle - du_inner,
            -u_axle + du_inner,
            -u_axle + du_outer,
            +u_axle - du_outer,
            +u_axle - du_inner,
            +u_axle + du_inner,
            +u_axle + du_outer,
        )
        if u_min + 0.008 < uk < u_max - 0.008
    ]
    knots: list[float] = list(arch_knots)
    for st in profile:
        u_base = float(st[0])
        if u_base in (u_min, u_max) or all(abs(u_base - ak) > 0.006 for ak in arch_knots):
            knots.append(u_base)
    knots.sort()

    sampled: list[tuple[float, float, float, float, float, bool]] = []
    for u in knots:
        matched = next((st for st in profile if abs(float(st[0]) - u) <= 1e-6), None)
        if matched is not None:
            sampled.append(matched)
            continue
        for i in range(len(profile) - 1):
            s0 = profile[i]
            s1 = profile[i + 1]
            if float(s0[0]) <= u <= float(s1[0]):
                span = max(1e-6, float(s1[0]) - float(s0[0]))
                t = (u - float(s0[0])) / span
                sampled.append(
                    (
                        u,
                        float(s0[1]) + t * (float(s1[1]) - float(s0[1])),
                        float(s0[2]) + t * (float(s1[2]) - float(s0[2])),
                        float(s0[3]) + t * (float(s1[3]) - float(s0[3])),
                        float(s0[4]) + t * (float(s1[4]) - float(s0[4])),
                        bool(s0[5] and s1[5]),
                    )
                )
                break
    return sampled


def _build_vehicle_chassis_meshes(
    *,
    bpy: Any,
    bmesh: Any,
    archetype: str,
    length_m: float,
    width_m: float,
    height_m: float,
    wheelbase_m: float,
    wheel_radius_m: float,
    tire_width_m: float,
    track_width_m: float,
    is_av: bool,
    is_emergency: bool,
    mats: Mapping[str, Any],
) -> dict[str, Any]:
    """Build 1:1 collider-exact sculpted body + dynamic lamp sub-meshes in suspension-local coords.

    Suspension-local origin is at ``(0, 0, wheel_radius_m)`` in vehicle frame, so ``z_local = z_world - wheel_radius_m``.
    Guaranteed bounding box: ``x in [-L/2, +L/2]``, ``y in [-W/2, +W/2]`` (zero collider overhang).
    Uses a 10-vertex cross-section with longitudinally planar door/fender panels and crisp recessed wheelhouses.
    """
    base_profile = _VEHICLE_PROFILES.get(archetype, _VEHICLE_PROFILES["sedan"])
    profile = _sample_profile_with_wheel_arches(
        base_profile,
        length_m=length_m,
        wheelbase_m=wheelbase_m,
        wheel_radius_m=wheel_radius_m,
    )
    bm = bmesh.new()

    # Material slots on BodyMesh:
    # 0: car_paint, 1: cabin_glass, 2: car_trim, 3: headlight, 4: av_ring, 5: emerg_stripe
    belt_frac = 0.53 if archetype not in ("transit_bus", "delivery_van") else 0.49
    u_axle = min(0.40, 0.5 * wheelbase_m / max(1.0, length_m))
    du_outer = min(0.098, 1.15 * wheel_radius_m / max(1.0, length_m))
    du_inner = max(0.045, du_outer - max(0.008, 0.045 / max(1.0, length_m)))
    inboard_wheel_hw = max(0.24 * width_m, 0.5 * track_width_m - 0.58 * tire_width_m)

    # Constant planar reference heights along the central body flank (zero quad twist across doors & fenders!)
    z_bot_nom = max(0.18 * height_m, 0.68 * wheel_radius_m) - wheel_radius_m
    z_rocker_nom = z_bot_nom + 0.052 * height_m
    z_arch_nom = max(1.09 * wheel_radius_m, z_rocker_nom + 0.075)
    z_belt_nom = max(belt_frac * height_m - wheel_radius_m, z_arch_nom + 0.065)

    rings: list[tuple[list[Any], bool, float, float]] = []
    for u_x, zb_f, zt_f, yb_f, yt_f, is_cab in profile:
        x = u_x * length_m
        in_arch_pocket = min(abs(u_x - u_axle), abs(u_x + u_axle)) <= du_inner + 1e-5
        arch_fac = 1.0 if in_arch_pocket else 0.0

        z_top = zt_f * height_m - wheel_radius_m
        taper = 1.0 if abs(u_x) <= 0.445 else min(1.0, yb_f / 0.92)

        if in_arch_pocket:
            z_bot = 0.84 * wheel_radius_m - wheel_radius_m + 0.85 * wheel_radius_m
            z_rocker = 1.07 * wheel_radius_m
            hw_rocker = inboard_wheel_hw
        else:
            z_bot = max(zb_f * height_m - wheel_radius_m, z_bot_nom)
            z_rocker = z_rocker_nom + (z_bot - z_bot_nom)
            hw_rocker = 0.462 * width_m * taper

        # Keep z_arch and z_belt 100% constant across the entire wheelbase & doors; compress only in nose/tail cone
        if z_top - 0.030 >= z_belt_nom:
            z_belt = z_belt_nom
            z_arch = z_arch_nom
        else:
            avail = max(0.08, z_top - 0.025 - z_rocker)
            z_arch = z_rocker + 0.48 * avail
            z_belt = z_rocker + 0.88 * avail

        hw_fender = 0.492 * width_m * taper
        hw_belt = 0.500 * width_m * taper
        hw_top = 0.500 * width_m * min(1.0, yt_f)

        # 10-vertex cross-section loop (CCW looking from +X toward -X):
        # 0: bot-R -> 1: rocker/wheelhouse-R -> 2: fender-arch-R -> 3: belt-R -> 4: roof-R ->
        # 5: roof-L -> 6: belt-L -> 7: fender-arch-L -> 8: rocker/wheelhouse-L -> 9: bot-L
        v_ring = [
            bm.verts.new((x, -0.74 * hw_rocker, z_bot)),
            bm.verts.new((x, -hw_rocker, z_rocker)),
            bm.verts.new((x, -hw_fender, z_arch)),
            bm.verts.new((x, -hw_belt, z_belt)),
            bm.verts.new((x, -hw_top, z_top)),
            bm.verts.new((x, +hw_top, z_top)),
            bm.verts.new((x, +hw_belt, z_belt)),
            bm.verts.new((x, +hw_fender, z_arch)),
            bm.verts.new((x, +hw_rocker, z_rocker)),
            bm.verts.new((x, +0.74 * hw_rocker, z_bot)),
        ]
        rings.append((v_ring, is_cab, u_x, arch_fac))

    # Stitch loft quads between consecutive longitudinal stations
    for idx_r in range(len(rings) - 1):
        r0, cab0, u0, arch0 = rings[idx_r]
        r1, cab1, u1, arch1 = rings[idx_r + 1]
        seg_is_glass_band = cab0 or cab1
        in_wheelhouse = max(arch0, arch1) > 0.5
        for k in range(10):
            kn = (k + 1) % 10
            f = bm.faces.new((r0[k], r1[k], r1[kn], r0[kn]))
            f.smooth = True
            # Assign materials cleanly by anatomical automotive zone:
            if k in (9, 0, 8) or (in_wheelhouse and k in (1, 7)):
                # Undercarriage, lower rocker skirt, & recessed wheelhouse arch/liner -> satin dark trim
                f.material_index = 2
            elif k in (3, 5) and seg_is_glass_band:
                # Side greenhouse windows -> tinted cabin glass
                f.material_index = 1
            elif k == 4 and ((cab0 != cab1) or (seg_is_glass_band and archetype in ("compact_ev", "sedan"))):
                # Sloped windshield, sloped SUV rear tailgate window, & panoramic EV/sedan glass roof!
                f.material_index = 1
            elif is_emergency and k in (2, 6) and -0.42 <= 0.5 * (u0 + u1) <= 0.22:
                # High-contrast crimson emergency livery beltline stripe!
                f.material_index = 5
            else:
                f.material_index = 0

    # Cap rear and front bumper skin endplates
    r_rear = rings[0][0]
    f_rear = bm.faces.new(tuple(reversed(r_rear)))
    f_rear.material_index = 2
    r_front = rings[-1][0]
    f_front = bm.faces.new(tuple(r_front))
    f_front.material_index = 2

    # Proud LED projector headlights & grille sitting cleanly outside body skin yet strictly <= +L/2!
    u_front_skin = abs(float(profile[-1][0]))
    u_rear_skin = abs(float(profile[0][0]))
    zt_front = float(profile[-1][2])
    zt_rear = float(profile[0][2])

    x_front_skin = u_front_skin * length_m
    lx_front = min(0.026, max(0.012, 0.5 * length_m - x_front_skin - 0.004))
    x_nose = x_front_skin + 0.5 * lx_front
    hl_h = 0.052 * height_m
    hl_w = 0.17 * width_m
    z_hl = min(0.32, zt_front - 0.055) * height_m - wheel_radius_m
    for sgn in (-1.0, 1.0):
        _bmesh_add_box(
            bm,
            x_nose,
            sgn * (0.31 * width_m),
            z_hl,
            lx_front,
            hl_w,
            hl_h,
            mat_idx=3,
            smooth=False,
        )
    # Front lower air intake grille
    _bmesh_add_box(
        bm,
        x_nose - 0.002,
        0.0,
        max(0.19, zt_front - 0.16) * height_m - wheel_radius_m,
        lx_front * 0.85,
        0.42 * width_m,
        0.065 * height_m,
        mat_idx=2,
    )

    # Side mirrors (kept strictly inside [-W/2, +W/2] collider width!)
    x_mir = 0.16 * length_m
    z_mir = (belt_frac + 0.03) * height_m - wheel_radius_m
    for sgn in (-1.0, 1.0):
        _bmesh_add_box(
            bm,
            x_mir,
            sgn * (0.5 * width_m - 0.045),
            z_mir,
            0.13,
            0.085,
            0.065,
            mat_idx=2,
            smooth=True,
        )

    # Autonomous V2X Roof Sensor Dome (for is_av == True and non-emergency)
    if is_av and not is_emergency:
        from mathutils import Matrix

        z_roof = height_m - wheel_radius_m
        x_dome = 0.02 * length_m if archetype != "transit_bus" else 0.36 * length_m
        # Aerodynamic base pod
        _bmesh_add_box(bm, x_dome, 0.0, z_roof - 0.01, 0.42, 0.34, 0.055, mat_idx=2, smooth=True)
        # Spinning-style solid-state LiDAR puck with glowing cyan V2X band
        v_pre = len(bm.verts)
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            segments=18,
            radius1=0.105,
            radius2=0.095,
            depth=0.075,
            matrix=Matrix.Translation((x_dome, 0.0, z_roof + 0.075)),
        )
        bm.verts.index_update()
        for f in bm.faces:
            if any(v.index >= v_pre for v in f.verts):
                # Side faces of LiDAR cylinder glow subtle V2X cyan, top cap dark trim
                f.material_index = 4 if abs(f.normal.z) < 0.6 else 2
                f.smooth = True

    body_mesh = bpy.data.meshes.new(f"VehBody_{archetype}_{length_m:.2f}_{width_m:.2f}")
    bm.to_mesh(body_mesh)
    bm.free()
    body_mesh.materials.append(mats["car_paint"])
    body_mesh.materials.append(mats["cabin_glass"])
    body_mesh.materials.append(mats["car_trim"])
    body_mesh.materials.append(mats["headlight"])
    body_mesh.materials.append(mats["av_ring"])
    body_mesh.materials.append(mats["emerg_stripe"])

    # Proud Dynamic Rear Brake Lightbar + Twin Corner Clusters (unobstructed outside rear skin, >= -L/2)
    bm_br = bmesh.new()
    x_rear_skin = -u_rear_skin * length_m
    lx_rear = min(0.026, max(0.012, 0.5 * length_m - abs(x_rear_skin) - 0.004))
    x_tail = x_rear_skin - 0.5 * lx_rear
    z_tail = min(0.41, zt_rear - 0.065) * height_m - wheel_radius_m
    # Full-width modern LED lightbar + twin corner brake clusters
    _bmesh_add_box(bm_br, x_tail, 0.0, z_tail + 0.022, lx_rear, 0.68 * width_m, 0.026, mat_idx=0)
    for sgn in (-1.0, 1.0):
        _bmesh_add_box(
            bm_br,
            x_tail,
            sgn * (0.31 * width_m),
            z_tail - 0.012,
            lx_rear,
            0.16 * width_m,
            0.052 * height_m,
            mat_idx=0,
        )
    brake_mesh = bpy.data.meshes.new(f"VehBrake_{archetype}_{length_m:.2f}")
    bm_br.to_mesh(brake_mesh)
    bm_br.free()
    brake_mesh.materials.append(mats["brake_light"])

    # Dynamic Left (+Y) and Right (-Y) Front+Rear Corner Amber Turn Blinker Meshes
    blinker_meshes: dict[str, Any] = {}
    for side_key, sgn in (("left", 1.0), ("right", -1.0)):
        bm_bl = bmesh.new()
        y_bl = sgn * (0.36 * width_m)
        _bmesh_add_box(bm_bl, x_nose, y_bl, z_hl - 0.036, lx_front, 0.095 * width_m, 0.028, mat_idx=0)
        _bmesh_add_box(bm_bl, x_tail, y_bl, z_tail - 0.046, lx_rear, 0.095 * width_m, 0.028, mat_idx=0)
        bl_m = bpy.data.meshes.new(f"VehBlinker_{side_key}_{archetype}_{length_m:.2f}")
        bm_bl.to_mesh(bl_m)
        bm_bl.free()
        bl_m.materials.append(mats["turn_blinker"])
        blinker_meshes[side_key] = bl_m

    out = {
        "body": body_mesh,
        "brake": brake_mesh,
        "blinker_left": blinker_meshes["left"],
        "blinker_right": blinker_meshes["right"],
    }

    # Optional Emergency Roof Lightbar (left red strobe, right blue strobe)
    if is_emergency:
        z_bar = height_m - wheel_radius_m
        x_bar = 0.14 * length_m
        bm_er = bmesh.new()
        _bmesh_add_box(bm_er, x_bar, 0.22 * width_m, z_bar, 0.22, 0.34 * width_m, 0.095, mat_idx=0)
        m_er = bpy.data.meshes.new(f"VehEmergRed_{length_m:.2f}")
        bm_er.to_mesh(m_er)
        bm_er.free()
        m_er.materials.append(mats["emerg_red"])

        bm_eb = bmesh.new()
        _bmesh_add_box(bm_eb, x_bar, -0.22 * width_m, z_bar, 0.22, 0.34 * width_m, 0.095, mat_idx=0)
        m_eb = bpy.data.meshes.new(f"VehEmergBlue_{length_m:.2f}")
        bm_eb.to_mesh(m_eb)
        bm_eb.free()
        m_eb.materials.append(mats["emerg_blue"])
        out["emerg_red"] = m_er
        out["emerg_blue"] = m_eb

    return out


def _spawn_and_animate_vehicles(
    *,
    bpy: Any,
    bmesh: Any,
    col_vehicles: Any,
    vehicles_list: Sequence[Mapping[str, Any]],
    origin_xy: tuple[float, float],
    fps: int,
    frame_count: int,
    mats: Mapping[str, Any],
) -> None:
    """Instantiate 1:1 collider-accurate vehicles and bake C^2 60 fps kinematics via foreach_set."""
    ox, oy = origin_xy
    chassis_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    wheel_cache: dict[tuple[float, float], Any] = {}

    for veh in vehicles_list:
        kfs = veh.get("frames") or ()
        if not kfs:
            continue
        vid = str(veh["id"])
        archetype = str(veh.get("vehicle_class", "sedan"))
        length_m = float(veh["length_m"])
        width_m = float(veh["width_m"])
        height_m = float(veh["height_m"])
        wheelbase_m = float(veh["wheelbase_m"])
        wheel_r = float(veh["wheel_radius_m"])
        is_av = bool(veh.get("is_av", True))
        is_emerg = bool(veh.get("is_emergency", False))

        tire_w = min(0.29, max(0.19, 0.135 * width_m))
        track_w = max(0.6, width_m - tire_w - 0.012)

        c_key = (
            archetype,
            round(length_m, 3),
            round(width_m, 3),
            round(height_m, 3),
            round(wheelbase_m, 3),
            round(wheel_r, 3),
            is_av,
            is_emerg,
        )
        if c_key not in chassis_cache:
            chassis_cache[c_key] = _build_vehicle_chassis_meshes(
                bpy=bpy,
                bmesh=bmesh,
                archetype=archetype,
                length_m=length_m,
                width_m=width_m,
                height_m=height_m,
                wheelbase_m=wheelbase_m,
                wheel_radius_m=wheel_r,
                tire_width_m=tire_w,
                track_width_m=track_w,
                is_av=is_av,
                is_emergency=is_emerg,
                mats=mats,
            )
        c_meshes = chassis_cache[c_key]

        w_key = (round(wheel_r, 3), round(tire_w, 3))
        if w_key not in wheel_cache:
            wheel_cache[w_key] = _build_shared_wheel_mesh(bpy, bmesh, wheel_r, tire_w, mats)
        w_mesh = wheel_cache[w_key]

        # Root Empty (world position & yaw)
        root_empty = bpy.data.objects.new(f"VehRoot_{vid}", None)
        root_empty.rotation_mode = "XYZ"
        col_vehicles.objects.link(root_empty)

        # Suspension Empty (child at z = wheel_r, animated by roll around X and pitch around Y)
        susp_empty = bpy.data.objects.new(f"VehSusp_{vid}", None)
        susp_empty.rotation_mode = "XYZ"
        susp_empty.location = (0.0, 0.0, wheel_r)
        susp_empty.parent = root_empty
        col_vehicles.objects.link(susp_empty)

        paint_rgb = _select_vehicle_paint_rgb(veh)
        renderable_children: list[Any] = []

        body_obj = bpy.data.objects.new(f"VehBody_{vid}", c_meshes["body"])
        body_obj.color = (paint_rgb[0], paint_rgb[1], paint_rgb[2], 1.0)
        body_obj.parent = susp_empty
        col_vehicles.objects.link(body_obj)
        renderable_children.append(body_obj)

        # Smooth shade + crisp 3-segment bevel + area-weighted normals so planar doors stay glass-flat!
        bev = body_obj.modifiers.new(name="Bevel", type="BEVEL")
        bev.width = 0.024
        bev.segments = 3
        bev.limit_method = "ANGLE"
        bev.angle_limit = math.radians(28.0)
        bev.use_clamp_overlap = True
        wn = body_obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
        wn.mode = "FACE_AREA_WITH_ANGLE"
        wn.weight = 100
        wn.keep_sharp = False

        brake_obj = bpy.data.objects.new(f"VehBrake_{vid}", c_meshes["brake"])
        brake_obj.color = (0.0, 0.0, 0.0, 1.0)
        brake_obj.parent = susp_empty
        col_vehicles.objects.link(brake_obj)
        renderable_children.append(brake_obj)

        blink_l_obj = bpy.data.objects.new(f"VehBlinkL_{vid}", c_meshes["blinker_left"])
        blink_l_obj.color = (0.0, 0.0, 0.0, 1.0)
        blink_l_obj.parent = susp_empty
        col_vehicles.objects.link(blink_l_obj)
        renderable_children.append(blink_l_obj)

        blink_r_obj = bpy.data.objects.new(f"VehBlinkR_{vid}", c_meshes["blinker_right"])
        blink_r_obj.color = (0.0, 0.0, 0.0, 1.0)
        blink_r_obj.parent = susp_empty
        col_vehicles.objects.link(blink_r_obj)
        renderable_children.append(blink_r_obj)

        emerg_r_obj = None
        emerg_b_obj = None
        if is_emerg and "emerg_red" in c_meshes:
            emerg_r_obj = bpy.data.objects.new(f"VehEmergR_{vid}", c_meshes["emerg_red"])
            emerg_r_obj.parent = susp_empty
            col_vehicles.objects.link(emerg_r_obj)
            renderable_children.append(emerg_r_obj)

            emerg_b_obj = bpy.data.objects.new(f"VehEmergB_{vid}", c_meshes["emerg_blue"])
            emerg_b_obj.parent = susp_empty
            col_vehicles.objects.link(emerg_b_obj)
            renderable_children.append(emerg_b_obj)

        # 4 Articulated Wheels (Front-Left & Front-Right via Ackermann Knuckle Empties; Rear direct)
        half_wb = 0.5 * wheelbase_m
        half_tr = 0.5 * track_w

        knuckle_fl = bpy.data.objects.new(f"KnuckleFL_{vid}", None)
        knuckle_fl.rotation_mode = "XYZ"
        knuckle_fl.location = (+half_wb, +half_tr, wheel_r)
        knuckle_fl.parent = root_empty
        col_vehicles.objects.link(knuckle_fl)

        knuckle_fr = bpy.data.objects.new(f"KnuckleFR_{vid}", None)
        knuckle_fr.rotation_mode = "XYZ"
        knuckle_fr.location = (+half_wb, -half_tr, wheel_r)
        knuckle_fr.parent = root_empty
        col_vehicles.objects.link(knuckle_fr)

        wheel_fl = bpy.data.objects.new(f"WheelFL_{vid}", w_mesh)
        wheel_fl.rotation_mode = "XYZ"
        wheel_fl.parent = knuckle_fl
        col_vehicles.objects.link(wheel_fl)

        wheel_fr = bpy.data.objects.new(f"WheelFR_{vid}", w_mesh)
        wheel_fr.rotation_mode = "XYZ"
        wheel_fr.parent = knuckle_fr
        col_vehicles.objects.link(wheel_fr)

        wheel_rl = bpy.data.objects.new(f"WheelRL_{vid}", w_mesh)
        wheel_rl.rotation_mode = "XYZ"
        wheel_rl.location = (-half_wb, +half_tr, wheel_r)
        wheel_rl.parent = root_empty
        col_vehicles.objects.link(wheel_rl)

        wheel_rr = bpy.data.objects.new(f"WheelRR_{vid}", w_mesh)
        wheel_rr.rotation_mode = "XYZ"
        wheel_rr.location = (-half_wb, -half_tr, wheel_r)
        wheel_rr.parent = root_empty
        col_vehicles.objects.link(wheel_rr)

        renderable_children.extend([wheel_fl, wheel_fr, wheel_rl, wheel_rr])

        # Extract 1-based Blender frame arrays and kinematic channels
        frames_1b: list[int] = []
        xs, ys, zs, yaws = [], [], [], []
        rolls, pitches = [], []
        steer_l, steer_r, spins = [], [], []
        brakes, blink_l, blink_r = [], [], []
        strobe_r, strobe_b = [], []

        blink_phase_offset = _hash01(f"blink_phi:{vid}")
        for kf in kfs:
            f1 = int(kf["frame_idx"]) + 1
            t_s = float(kf["t"])
            frames_1b.append(f1)
            xs.append(float(kf["x"]) - ox)
            ys.append(float(kf["y"]) - oy)
            zs.append(float(kf.get("z", 0.0)))
            yaws.append(float(kf["yaw"]))
            pitches.append(float(kf.get("pitch", 0.0)))
            rolls.append(float(kf.get("roll", 0.0)))

            ang_l, ang_r = compute_ackermann_knuckle_angles(
                float(kf.get("steer_angle_rad", 0.0)),
                wheelbase_m=wheelbase_m,
                track_width_m=track_w,
            )
            steer_l.append(ang_l)
            steer_r.append(ang_r)
            spins.append(float(kf.get("wheel_spin_rad", 0.0)))
            brakes.append(float(kf.get("brake_light", 0.0)))

            tsig = int(kf.get("turn_signal", 0))
            pulse = 1.0 if ((t_s * 1.8 + blink_phase_offset) % 1.0) < 0.52 else 0.0
            blink_l.append(pulse if tsig > 0 else 0.0)
            blink_r.append(pulse if tsig < 0 else 0.0)

            if is_emerg:
                st_phase = (t_s * 4.5 + blink_phase_offset) % 1.0
                strobe_r.append(1.0 if st_phase < 0.48 else 0.0)
                strobe_b.append(1.0 if st_phase >= 0.50 else 0.0)

        # Bake fast C-level F-curves
        _bake_fcurve_channel(root_empty, "location", 0, frames_1b, xs)
        _bake_fcurve_channel(root_empty, "location", 1, frames_1b, ys)
        _bake_fcurve_channel(root_empty, "location", 2, frames_1b, zs)
        _bake_fcurve_channel(root_empty, "rotation_euler", 2, frames_1b, yaws)

        _bake_fcurve_channel(susp_empty, "rotation_euler", 0, frames_1b, rolls)
        _bake_fcurve_channel(susp_empty, "rotation_euler", 1, frames_1b, pitches)

        _bake_fcurve_channel(knuckle_fl, "rotation_euler", 2, frames_1b, steer_l)
        _bake_fcurve_channel(knuckle_fr, "rotation_euler", 2, frames_1b, steer_r)

        for w_obj in (wheel_fl, wheel_fr, wheel_rl, wheel_rr):
            _bake_fcurve_channel(w_obj, "rotation_euler", 1, frames_1b, spins)

        _bake_fcurve_channel(brake_obj, "color", 0, frames_1b, brakes)
        _bake_fcurve_channel(blink_l_obj, "color", 0, frames_1b, blink_l, interpolation="CONSTANT")
        _bake_fcurve_channel(blink_r_obj, "color", 0, frames_1b, blink_r, interpolation="CONSTANT")

        if is_emerg and emerg_r_obj is not None and emerg_b_obj is not None:
            _bake_fcurve_channel(emerg_r_obj, "color", 0, frames_1b, strobe_r, interpolation="CONSTANT")
            _bake_fcurve_channel(emerg_b_obj, "color", 0, frames_1b, strobe_b, interpolation="CONSTANT")

        _bake_visibility_span(renderable_children, min(frames_1b), max(frames_1b), frame_count)


# ==============================================================================
# Articulated Walking 3D Pedestrians
# ==============================================================================


def _spawn_and_animate_pedestrians(
    *,
    bpy: Any,
    bmesh: Any,
    col_peds: Any,
    pedestrians_list: Sequence[Mapping[str, Any]],
    origin_xy: tuple[float, float],
    frame_count: int,
    mats: Mapping[str, Any],
) -> None:
    if not pedestrians_list:
        return
    from mathutils import Matrix

    ox, oy = origin_xy

    # Shared articulated human meshes normalized to height=1.72m
    bm_torso = bmesh.new()
    # Torso jacket (z = 0.84..1.42)
    _bmesh_add_box(bm_torso, 0.0, 0.0, 0.84, 0.24, 0.42, 0.56, mat_idx=0, smooth=True)
    # Head sphere (z = 1.56)
    v_h = len(bm_torso.verts)
    bmesh.ops.create_icosphere(
        bm_torso,
        subdivisions=2,
        radius=0.115,
        matrix=Matrix.Translation((0.0, 0.0, 1.56)),
    )
    bm_torso.verts.index_update()
    for f in bm_torso.faces:
        if any(v.index >= v_h for v in f.verts):
            f.material_index = 1
            f.smooth = True
    torso_mesh = bpy.data.meshes.new("SharedPedTorsoMesh")
    bm_torso.to_mesh(torso_mesh)
    bm_torso.free()
    torso_mesh.materials.append(mats["ped_cloth"])
    torso_mesh.materials.append(mats["ped_skin"])

    # Leg mesh pivoted at hip (origin at hip (0,0,0), extends down to z = -0.84)
    bm_leg = bmesh.new()
    _bmesh_add_box(bm_leg, 0.0, 0.0, -0.84, 0.14, 0.15, 0.84, mat_idx=0, smooth=True)
    leg_mesh = bpy.data.meshes.new("SharedPedLegMesh")
    bm_leg.to_mesh(leg_mesh)
    bm_leg.free()
    leg_mesh.materials.append(mats["ped_pants"])

    # Arm mesh pivoted at shoulder (origin at (0,0,0), extends down to z = -0.56)
    bm_arm = bmesh.new()
    _bmesh_add_box(bm_arm, 0.0, 0.0, -0.56, 0.11, 0.11, 0.56, mat_idx=0, smooth=True)
    arm_mesh = bpy.data.meshes.new("SharedPedArmMesh")
    bm_arm.to_mesh(arm_mesh)
    bm_arm.free()
    arm_mesh.materials.append(mats["ped_cloth"])

    apparel_palette = (
        (0.16, 0.32, 0.54),
        (0.62, 0.20, 0.16),
        (0.22, 0.42, 0.28),
        (0.58, 0.48, 0.22),
        (0.32, 0.28, 0.46),
        (0.68, 0.66, 0.62),
    )

    for ped in pedestrians_list:
        kfs = ped.get("frames") or ()
        if not kfs:
            continue
        pid = str(ped["id"])
        h_scale = float(ped.get("height_m", 1.72)) / 1.72
        seed = float(ped.get("outfit_seed", 0.5))
        c_rgb = apparel_palette[int(seed * len(apparel_palette)) % len(apparel_palette)]

        p_root = bpy.data.objects.new(f"PedRoot_{pid}", None)
        p_root.rotation_mode = "XYZ"
        p_root.scale = (h_scale, h_scale, h_scale)
        col_peds.objects.link(p_root)

        t_obj = bpy.data.objects.new(f"PedTorso_{pid}", torso_mesh)
        t_obj.color = (c_rgb[0], c_rgb[1], c_rgb[2], 1.0)
        t_obj.parent = p_root
        col_peds.objects.link(t_obj)

        leg_l = bpy.data.objects.new(f"PedLegL_{pid}", leg_mesh)
        leg_l.rotation_mode = "XYZ"
        leg_l.location = (0.0, +0.10, 0.84)
        leg_l.parent = p_root
        col_peds.objects.link(leg_l)

        leg_r = bpy.data.objects.new(f"PedLegR_{pid}", leg_mesh)
        leg_r.rotation_mode = "XYZ"
        leg_r.location = (0.0, -0.10, 0.84)
        leg_r.parent = p_root
        col_peds.objects.link(leg_r)

        arm_l = bpy.data.objects.new(f"PedArmL_{pid}", arm_mesh)
        arm_l.rotation_mode = "XYZ"
        arm_l.color = (c_rgb[0], c_rgb[1], c_rgb[2], 1.0)
        arm_l.location = (0.0, +0.26, 1.36)
        arm_l.parent = p_root
        col_peds.objects.link(arm_l)

        arm_r = bpy.data.objects.new(f"PedArmR_{pid}", arm_mesh)
        arm_r.rotation_mode = "XYZ"
        arm_r.color = (c_rgb[0], c_rgb[1], c_rgb[2], 1.0)
        arm_r.location = (0.0, -0.26, 1.36)
        arm_r.parent = p_root
        col_peds.objects.link(arm_r)

        frames_1b, xs, ys, zs, yaws = [], [], [], [], []
        swing_l, swing_r, arm_sw_l, arm_sw_r = [], [], [], []
        for kf in kfs:
            frames_1b.append(int(kf["frame_idx"]) + 1)
            xs.append(float(kf["x"]) - ox)
            ys.append(float(kf["y"]) - oy)
            # Raise by 0.14m when walking on raised sidewalk/curb
            zs.append(float(kf.get("z", 0.0)))
            yaws.append(float(kf["yaw"]))
            spd = float(kf.get("speed_mps", 0.0))
            phi = float(kf.get("stride_phase_rad", 0.0))
            amp = math.radians(26.0) * min(1.0, spd / 1.25)
            sw = amp * math.sin(phi)
            swing_l.append(+sw)
            swing_r.append(-sw)
            arm_sw_l.append(-0.75 * sw)
            arm_sw_r.append(+0.75 * sw)

        _bake_fcurve_channel(p_root, "location", 0, frames_1b, xs)
        _bake_fcurve_channel(p_root, "location", 1, frames_1b, ys)
        _bake_fcurve_channel(p_root, "location", 2, frames_1b, zs)
        _bake_fcurve_channel(p_root, "rotation_euler", 2, frames_1b, yaws)

        _bake_fcurve_channel(leg_l, "rotation_euler", 1, frames_1b, swing_l)
        _bake_fcurve_channel(leg_r, "rotation_euler", 1, frames_1b, swing_r)
        _bake_fcurve_channel(arm_l, "rotation_euler", 1, frames_1b, arm_sw_l)
        _bake_fcurve_channel(arm_r, "rotation_euler", 1, frames_1b, arm_sw_r)

        _bake_visibility_span([t_obj, leg_l, leg_r, arm_l, arm_r], min(frames_1b), max(frames_1b), frame_count)


# ==============================================================================
# Toggleable 3D Bezier Neural DBN Causal Edges
# ==============================================================================


def _setup_animated_dbn_arcs(
    *,
    bpy: Any,
    col_dbn: Any,
    dbn_frames: Sequence[Mapping[str, Any]],
    origin_xy: tuple[float, float],
    mats: Mapping[str, Any],
) -> None:
    ox, oy = origin_xy
    max_arcs = max((len(fr.get("arcs") or ()) for fr in dbn_frames), default=0)
    if max_arcs == 0:
        return

    curve_pool: list[Any] = []
    for i in range(max_arcs):
        cdata = bpy.data.curves.new(f"DBNArcCurve_{i}", type="CURVE")
        cdata.dimensions = "3D"
        cdata.bevel_depth = 0.045
        cdata.bevel_resolution = 3
        cdata.materials.append(mats["dbn_arc"])
        spl = cdata.splines.new("BEZIER")
        spl.bezier_points.add(1)  # 2 endpoints total
        cobj = bpy.data.objects.new(f"DBNArc_{i}", cdata)
        cobj.color = (0.10, 0.82, 0.96, 1.0)
        col_dbn.objects.link(cobj)
        curve_pool.append(cobj)

    arcs_lookup = {int(fr["frame_idx"]) + 1: list(fr.get("arcs") or ()) for fr in dbn_frames}

    def _update_dbn_on_frame(scn: Any) -> None:
        active_arcs = arcs_lookup.get(int(scn.frame_current), ())
        for idx_c, cobj in enumerate(curve_pool):
            if idx_c >= len(active_arcs):
                cobj.hide_render = True
                continue
            arc = active_arcs[idx_c]
            cobj.hide_render = False
            p0 = arc["p0"]
            p1 = arc["p1"]
            p2 = arc["p2"]
            p3 = arc["p3"]
            bp0 = cobj.data.splines[0].bezier_points[0]
            bp1 = cobj.data.splines[0].bezier_points[1]
            bp0.handle_left_type = "FREE"
            bp0.handle_right_type = "FREE"
            bp1.handle_left_type = "FREE"
            bp1.handle_right_type = "FREE"
            bp0.co = (float(p0[0]) - ox, float(p0[1]) - oy, float(p0[2]))
            bp0.handle_left = bp0.co
            bp0.handle_right = (float(p1[0]) - ox, float(p1[1]) - oy, float(p1[2]))
            bp1.co = (float(p3[0]) - ox, float(p3[1]) - oy, float(p3[2]))
            bp1.handle_left = (float(p2[0]) - ox, float(p2[1]) - oy, float(p2[2]))
            bp1.handle_right = bp1.co

            p_conf = float(arc.get("p_conflict", 0.0))
            # Cyan for cooperative pacing -> amber/coral for high conflict attention!
            cobj.color = (0.10 + 0.88 * p_conf, 0.82 - 0.52 * p_conf, 0.96 - 0.88 * p_conf, 1.0)

    bpy.app.handlers.frame_change_pre.clear()
    bpy.app.handlers.frame_change_pre.append(_update_dbn_on_frame)
    _update_dbn_on_frame(bpy.context.scene)


# ==============================================================================
# Automated Intersection-Weaving Camera Rigs with Sightline Guarantee
# ==============================================================================


def _ensure_camera_clear_of_buildings(
    cx: float,
    cy: float,
    cz: float,
    tx: float,
    ty: float,
    buildings: Sequence[Mapping[str, Any]],
    origin_xy: tuple[float, float],
) -> tuple[float, float, float]:
    """Ensure camera position and sightline to hero focus never sit inside an OSM building."""
    ox, oy = origin_xy
    for b in buildings:
        h_b = float(b.get("height_m", 10.0))
        if cz > h_b + 2.5:
            continue
        fp = [(float(p[0]) - ox, float(p[1]) - oy) for p in (b.get("footprint") or ())]
        if len(fp) < 3:
            continue
        # Check camera point and 35% midpoint toward intersection target
        mx, my = cx + 0.35 * (tx - cx), cy + 0.35 * (ty - cy)
        if _point_in_poly_2d(cx, cy, fp) or _point_in_poly_2d(mx, my, fp):
            # Pull camera slightly closer to the open intersection plaza or raise above roofline
            dx, dy = cx - tx, cy - ty
            dist = max(1e-3, math.hypot(dx, dy))
            pull_dist = min(dist, 19.5)
            cx_new = tx + (dx / dist) * pull_dist
            cy_new = ty + (dy / dist) * pull_dist
            if not _point_in_poly_2d(cx_new, cy_new, fp):
                cx, cy = cx_new, cy_new
            else:
                cz = max(cz, h_b + 3.5)
    return cx, cy, cz


def _setup_camera_rig(
    *,
    bpy: Any,
    Vector: Any,
    scene: Any,
    root_col: Any,
    package: Mapping[str, Any],
    origin_xy: tuple[float, float],
    frame_count: int,
    config: BlenderRenderConfig,
) -> Any:
    ox, oy = origin_xy
    hero = package.get("hero_focus") or {}
    focus_raw = hero.get("center_xy") or package.get("world_origin_xy") or [ox, oy]
    fx = float(focus_raw[0]) - ox
    fy = float(focus_raw[1]) - oy
    base_az = float(hero.get("best_corner_azimuth_rad", 0.7854))
    buildings = list((package.get("scene") or {}).get("buildings") or ())

    focus_empty = bpy.data.objects.new("CameraFocusTarget", None)
    focus_empty.location = (fx, fy, 1.15)
    root_col.objects.link(focus_empty)

    cam_data = bpy.data.cameras.new(name=f"Cam_{config.camera_preset}")
    cam_data.clip_start = 0.25
    cam_data.clip_end = 2500.0
    if config.use_dof:
        cam_data.dof.use_dof = True
        cam_data.dof.focus_object = focus_empty
        cam_data.dof.aperture_fstop = float(config.fstop)

    cam_obj = bpy.data.objects.new(name=f"Cam_{config.camera_preset}", object_data=cam_data)
    root_col.objects.link(cam_obj)

    track_con = cam_obj.constraints.new(type="TRACK_TO")
    track_con.target = focus_empty
    track_con.track_axis = "TRACK_NEGATIVE_Z"
    track_con.up_axis = "UP_Y"

    frames_1b = list(range(1, frame_count + 1))
    cam_xs, cam_ys, cam_zs = [], [], []
    tgt_xs, tgt_ys, tgt_zs = [], [], []

    preset = config.camera_preset

    # Find hero vehicle track if street_chase_weave is requested
    hero_vid = hero.get("hero_vehicle_id")
    chase_map: dict[int, Mapping[str, Any]] = {}
    if preset == "street_chase_weave":
        vehicles = list(package.get("vehicles") or ())
        chosen_veh = None
        for v in vehicles:
            if str(v["id"]) == str(hero_vid) and len(v.get("frames") or ()) >= max(2, frame_count // 3):
                chosen_veh = v
                break
        if chosen_veh is None and vehicles:
            chosen_veh = max(vehicles, key=lambda item: len(item.get("frames") or ()))
        if chosen_veh is not None:
            for kf in chosen_veh.get("frames") or ():
                chase_map[int(kf["frame_idx"]) + 1] = kf

    if preset == "street_chase_weave" and chase_map:
        cam_data.lens = 28.0
        if config.use_dof:
            cam_data.dof.aperture_fstop = max(4.5, float(config.fstop))
        sorted_f = sorted(chase_map)
        # Smooth spring-damped chase camera behind and slightly offset from hero vehicle
        first_kf = chase_map[sorted_f[0]]
        cur_yaw = float(first_kf["yaw"])
        cur_cx = (float(first_kf["x"]) - ox) - 10.5 * math.cos(cur_yaw)
        cur_cy = (float(first_kf["y"]) - oy) - 10.5 * math.sin(cur_yaw)
        cur_tx = (float(first_kf["x"]) - ox) + 6.5 * math.cos(cur_yaw)
        cur_ty = (float(first_kf["y"]) - oy) + 6.5 * math.sin(cur_yaw)

        for f1 in frames_1b:
            kf_c = chase_map.get(f1)
            if kf_c is None:
                nearest_f = min(sorted_f, key=lambda cand: abs(cand - f1))
                kf_c = chase_map[nearest_f]
            vx = float(kf_c["x"]) - ox
            vy = float(kf_c["y"]) - oy
            vyaw = float(kf_c["yaw"])
            # Smooth wrap-safe heading chase
            dyaw = math.atan2(math.sin(vyaw - cur_yaw), math.cos(vyaw - cur_yaw))
            cur_yaw += 0.08 * dyaw

            goal_cx = vx - 10.2 * math.cos(cur_yaw) - 1.4 * math.sin(cur_yaw)
            goal_cy = vy - 10.2 * math.sin(cur_yaw) + 1.4 * math.cos(cur_yaw)
            goal_tx = vx + 6.5 * math.cos(cur_yaw)
            goal_ty = vy + 6.5 * math.sin(cur_yaw)

            cur_cx += 0.12 * (goal_cx - cur_cx)
            cur_cy += 0.12 * (goal_cy - cur_cy)
            cur_tx += 0.16 * (goal_tx - cur_tx)
            cur_ty += 0.16 * (goal_ty - cur_ty)

            cx_c, cy_c, cz_c = _ensure_camera_clear_of_buildings(
                cur_cx,
                cur_cy,
                3.95,
                cur_tx,
                cur_ty,
                buildings,
                origin_xy,
            )
            cam_xs.append(cx_c)
            cam_ys.append(cy_c)
            cam_zs.append(cz_c)
            tgt_xs.append(cur_tx)
            tgt_ys.append(cur_ty)
            tgt_zs.append(1.25)

    elif preset == "intersection_overhead_angle":
        cam_data.lens = 40.0
        if config.use_dof:
            cam_data.dof.aperture_fstop = max(5.6, float(config.fstop))
        for i, _ in enumerate(frames_1b):
            u = i / float(max(1, frame_count - 1))
            az = base_az + math.radians(-8.0 + 16.0 * u)
            rad = 33.0 - 2.5 * math.sin(math.pi * u)
            cx_i, cy_i, cz_i = _ensure_camera_clear_of_buildings(
                fx + rad * math.cos(az),
                fy + rad * math.sin(az),
                35.5,
                fx,
                fy,
                buildings,
                origin_xy,
            )
            cam_xs.append(cx_i)
            cam_ys.append(cy_i)
            cam_zs.append(cz_i)
            tgt_xs.append(fx)
            tgt_ys.append(fy)
            tgt_zs.append(0.85)

    elif preset == "city_hero_orbit":
        cam_data.lens = 34.0
        if config.use_dof:
            cam_data.dof.aperture_fstop = max(5.6, float(config.fstop))
        for i, _ in enumerate(frames_1b):
            u = i / float(max(1, frame_count - 1))
            az = base_az + math.radians(-24.0 + 48.0 * u)
            rad = 52.0 - 6.0 * u
            cz_raw = 31.0 - 4.0 * u
            cx_i, cy_i, cz_i = _ensure_camera_clear_of_buildings(
                fx + rad * math.cos(az),
                fy + rad * math.sin(az),
                cz_raw,
                fx,
                fy,
                buildings,
                origin_xy,
            )
            cam_xs.append(cx_i)
            cam_ys.append(cy_i)
            cam_zs.append(cz_i)
            tgt_xs.append(fx)
            tgt_ys.append(fy)
            tgt_zs.append(1.4)

    else:
        # Default hero rig: intersection_weave_corner (elevated corner plaza dolly focused on close-pass weaving)
        cam_data.lens = 35.0
        for i, _ in enumerate(frames_1b):
            u = i / float(max(1, frame_count - 1))
            az = base_az + math.radians(-6.5 + 13.0 * u)
            rad = 25.5 - 2.2 * u
            cz_raw = 9.6 - 0.6 * u
            cx_i, cy_i, cz_i = _ensure_camera_clear_of_buildings(
                fx + rad * math.cos(az),
                fy + rad * math.sin(az),
                cz_raw,
                fx,
                fy,
                buildings,
                origin_xy,
            )
            cam_xs.append(cx_i)
            cam_ys.append(cy_i)
            cam_zs.append(cz_i)
            tgt_xs.append(fx)
            tgt_ys.append(fy)
            tgt_zs.append(1.05)

    _bake_fcurve_channel(cam_obj, "location", 0, frames_1b, cam_xs)
    _bake_fcurve_channel(cam_obj, "location", 1, frames_1b, cam_ys)
    _bake_fcurve_channel(cam_obj, "location", 2, frames_1b, cam_zs)

    _bake_fcurve_channel(focus_empty, "location", 0, frames_1b, tgt_xs)
    _bake_fcurve_channel(focus_empty, "location", 1, frames_1b, tgt_ys)
    _bake_fcurve_channel(focus_empty, "location", 2, frames_1b, tgt_zs)

    return cam_obj


# ==============================================================================
# Direct Headless Blender CLI Entrypoint
# ==============================================================================


def _parse_blender_cli_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Headless Blender 4.5 Metal urban weaving renderer")
    parser.add_argument("--package", required=True, type=Path, help="Path to exported Blender JSON package")
    parser.add_argument("--output-dir", required=True, type=Path, help="Destination render output directory")
    parser.add_argument("--manifest-path", required=True, type=Path, help="Destination render manifest JSON")
    parser.add_argument("--config-json", default="{}", type=str, help="Serialized BlenderRenderConfig JSON")
    return parser.parse_args(list(argv))


def _main() -> None:
    if importlib.util.find_spec("bpy") is None:
        raise RuntimeError(
            "swarm/viz/blender_render.py CLI entrypoint must be invoked via "
            "'blender --background --factory-startup --python ... -- ...', "
            "or call render_blender_scene(...) from Python."
        )
    raw_argv = sys.argv
    sep_idx = raw_argv.index("--") + 1 if "--" in raw_argv else len(raw_argv)
    args = _parse_blender_cli_args(raw_argv[sep_idx:])
    cfg_raw = json.loads(args.config_json)
    if "still_frames" in cfg_raw:
        cfg_raw["still_frames"] = tuple(int(x) for x in cfg_raw["still_frames"])
    config = BlenderRenderConfig(**cfg_raw)
    _run_inside_blender(
        package_path=args.package.resolve(),
        output_dir=args.output_dir.resolve(),
        manifest_path=args.manifest_path.resolve(),
        config=config,
    )


__all__ = [
    "BlenderRenderConfig",
    "CameraPreset",
    "TimeOfDayPreset",
    "VALID_RENDER_CAMERAS",
    "VALID_TIME_OF_DAY",
    "compute_ackermann_knuckle_angles",
    "render_blender_scene",
    "resolve_blender_executable",
]

if __name__ == "__main__":
    _main()
