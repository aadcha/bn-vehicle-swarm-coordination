"""Headless Blender 4.5 LTS Apple Silicon Metal photorealistic urban architecture & weaving renderer.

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
from collections.abc import Mapping, Sequence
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
from typing import Any, Literal

CameraPreset = Literal[
    "intersection_aerial_study",
    "intersection_weave_corner",
    "intersection_overhead_angle",
    "street_chase_weave",
    "city_hero_orbit",
    "cinematic_approach_weave",
    "city_corridor_overview",
    "split_screen_twin",
]

TimeOfDayPreset = Literal[
    "golden_afternoon",
    "crisp_daylight",
    "dusk_twilight",
]

VALID_RENDER_CAMERAS: tuple[str, ...] = (
    "intersection_aerial_study",
    "intersection_weave_corner",
    "intersection_overhead_angle",
    "street_chase_weave",
    "city_hero_orbit",
    "cinematic_approach_weave",
    "city_corridor_overview",
    "split_screen_twin",
)

VALID_TIME_OF_DAY: tuple[str, ...] = (
    "golden_afternoon",
    "crisp_daylight",
    "dusk_twilight",
)


@dataclass(frozen=True)
class BlenderRenderConfig:
    """Configuration for headless Blender Cycles rendering on Apple Silicon Metal."""

    camera_preset: CameraPreset = "intersection_aerial_study"
    resolution_x: int = 1920
    resolution_y: int = 1080
    samples: int = 36
    still_samples: int = 112
    render_video: bool = True
    render_stills: bool = True
    still_frames: tuple[int, ...] = ()
    motion_blur: bool = True
    motion_blur_shutter: float = 0.28
    use_dof: bool = True
    fstop: float = 8.0
    weather_override: Literal["dry", "wet"] | None = None
    time_of_day: TimeOfDayPreset = "golden_afternoon"
    show_dbn_arcs: bool = False
    max_bounces: int = 6
    prefer_gpu: bool = True
    save_blend_file: bool = False
    frames_png_dir: str | None = None
    vertical_fov_lock_16_9: bool = False
    blender_executable: str | None = None
    timeout_s: float = 7200.0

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
    """Render an exported C^2 Blender city + trajectory package via headless Metal Cycles."""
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
        tail_out = "\n".join((proc.stdout or "").splitlines()[-45:])
        tail_err = "\n".join((proc.stderr or "").splitlines()[-45:])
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


def encode_png_sequence_to_mp4(
    frames_dir: Path | str,
    output_mp4_path: Path | str,
    *,
    fps: int = 30,
    resolution_x: int = 1920,
    resolution_y: int = 1080,
    frame_pattern: str = "frame_*.png",
    blender_executable: str | Path | None = None,
) -> Path:
    """Encode pre-tonemapped sRGB PNG frames into a high-bitrate H.264 MP4 via Blender's native VSE."""
    blender_bin = resolve_blender_executable(blender_executable)
    f_dir = Path(frames_dir).expanduser().resolve()
    png_files = sorted(f_dir.glob(frame_pattern))
    if not png_files:
        raise FileNotFoundError(f"No PNG frames matching {frame_pattern!r} found in {f_dir}.")

    out_mp4 = Path(output_mp4_path).expanduser().resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    vse_expr = (
        "import bpy, glob, os, sys\n"
        "args = sys.argv[sys.argv.index('--') + 1:]\n"
        "f_dir, pat, out_p, fps, rx, ry = args[0], args[1], args[2], int(args[3]), int(args[4]), int(args[5])\n"
        "files = sorted(glob.glob(os.path.join(f_dir, pat)))\n"
        "scn = bpy.context.scene\n"
        "scn.render.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in [e.identifier for e in scn.render.bl_rna.properties['engine'].enum_items] else 'CYCLES'\n"
        "scn.view_settings.view_transform = 'Standard'\n"
        "scn.view_settings.look = 'None'\n"
        "scn.view_settings.exposure = 0.0\n"
        "scn.view_settings.gamma = 1.0\n"
        "scn.render.resolution_x = rx\n"
        "scn.render.resolution_y = ry\n"
        "scn.render.resolution_percentage = 100\n"
        "scn.render.fps = fps\n"
        "scn.render.fps_base = 1.0\n"
        "scn.frame_start = 1\n"
        "scn.frame_end = len(files)\n"
        "scn.render.use_sequencer = True\n"
        "if not scn.sequence_editor:\n"
        "    scn.sequence_editor_create()\n"
        "seq = scn.sequence_editor.strips.new_image(name='Frames', filepath=files[0], channel=1, frame_start=1)\n"
        "for fp in files[1:]:\n"
        "    seq.elements.append(os.path.basename(fp))\n"
        "scn.render.image_settings.file_format = 'FFMPEG'\n"
        "scn.render.ffmpeg.format = 'MPEG4'\n"
        "scn.render.ffmpeg.codec = 'H264'\n"
        "scn.render.ffmpeg.constant_rate_factor = 'PERC_LOSSLESS'\n"
        "scn.render.ffmpeg.ffmpeg_preset = 'GOOD'\n"
        "scn.render.ffmpeg.gopsize = max(12, fps // 2)\n"
        "scn.render.ffmpeg.use_max_b_frames = False\n"
        "scn.render.filepath = out_p\n"
        "bpy.ops.render.render(animation=True)\n"
    )
    cmd = [
        str(blender_bin),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python-expr",
        vse_expr,
        "--",
        str(f_dir),
        frame_pattern,
        str(out_mp4),
        str(int(fps)),
        str(int(resolution_x)),
        str(int(resolution_y)),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900.0, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blender VSE MP4 encode failed (exit {proc.returncode}):\n{proc.stderr[-1500:]}"
        )
    if not out_mp4.is_file():
        matches = sorted(out_mp4.parent.glob(f"{out_mp4.stem}*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        if matches:
            os.replace(matches[0], out_mp4)
        else:
            raise RuntimeError(f"Expected encoded MP4 at {out_mp4}, but file was not created.")
    return out_mp4


def extract_mp4_sample_frames(
    mp4_path: Path | str,
    output_dir: Path | str,
    frame_numbers_1based: Sequence[int],
    *,
    blender_executable: str | Path | None = None,
) -> list[Path]:
    """Decode specific 1-based frames from a rendered H.264 MP4 to PNGs via Blender VSE for QA."""
    blender_bin = resolve_blender_executable(blender_executable)
    vid_p = Path(mp4_path).expanduser().resolve()
    if not vid_p.is_file():
        raise FileNotFoundError(f"Video file does not exist: {vid_p}")
    out_d = Path(output_dir).expanduser().resolve()
    out_d.mkdir(parents=True, exist_ok=True)
    req_str = ",".join(str(max(1, int(f))) for f in frame_numbers_1based)

    expr = (
        "import bpy, os, sys\n"
        "args = sys.argv[sys.argv.index('--') + 1:]\n"
        "vid_p, out_d, f_csv = args[0], args[1], args[2]\n"
        "f_nums = [int(x) for x in f_csv.split(',') if x]\n"
        "scn = bpy.context.scene\n"
        "scn.view_settings.view_transform = 'Standard'\n"
        "scn.view_settings.look = 'None'\n"
        "scn.view_settings.exposure = 0.0\n"
        "scn.render.use_sequencer = True\n"
        "if not scn.sequence_editor:\n"
        "    scn.sequence_editor_create()\n"
        "strip = scn.sequence_editor.strips.new_movie(name='Vid', filepath=vid_p, channel=1, frame_start=1)\n"
        "scn.render.resolution_x = strip.elements[0].orig_width\n"
        "scn.render.resolution_y = strip.elements[0].orig_height\n"
        "scn.render.resolution_percentage = 100\n"
        "scn.render.image_settings.file_format = 'PNG'\n"
        "scn.render.image_settings.color_mode = 'RGB'\n"
        "max_f = max(1, int(strip.frame_final_duration))\n"
        "for fn in f_nums:\n"
        "    fc = max(1, min(max_f, fn))\n"
        "    scn.frame_set(fc)\n"
        "    scn.render.filepath = os.path.join(out_d, f'qa_frame_{fc:04d}.png')\n"
        "    bpy.ops.render.render(write_still=True)\n"
    )
    proc = subprocess.run(
        [
            str(blender_bin),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python-expr",
            expr,
            "--",
            str(vid_p),
            str(out_d),
            req_str,
        ],
        capture_output=True,
        text=True,
        timeout=180.0,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to extract QA frames from {vid_p}:\n{proc.stderr[-1200:]}")
    return sorted(out_d.glob("qa_frame_*.png"))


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


def _triangulate_polygon_2d(
    pts_raw: Sequence[Sequence[float]],
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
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
        faces.append((v0, v3, v2, v1))
    return verts, faces, uvs


# ==============================================================================
# Curated Automotive Paint Palette (Linear RGB for AgX Physically-Based Rendering)
# ==============================================================================

_AV_PAINT_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.720, 0.735, 0.760),  # Glacier Pearl White
    (0.022, 0.026, 0.036),  # Obsidian Black Metallic
    (0.390, 0.415, 0.455),  # Iridium Liquid Silver
    (0.028, 0.098, 0.275),  # Deep Electric Sapphire
    (0.135, 0.155, 0.185),  # Mineral Graphite Metallic
    (0.068, 0.185, 0.305),  # Coastal Slate Blue Metallic
    (0.355, 0.030, 0.036),  # Carmine Ruby Metallic
    (0.370, 0.335, 0.270),  # Warm Champagne Quartz
    (0.032, 0.145, 0.095),  # Emerald Pine Metallic
    (0.310, 0.115, 0.048),  # Sunset Copper Bronze
)

_HUMAN_PAINT_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.675, 0.688, 0.705),  # Alpine Pearl White
    (0.028, 0.032, 0.040),  # Jet Black Metallic
    (0.365, 0.032, 0.034),  # Crimson Burgundy Metallic
    (0.038, 0.105, 0.245),  # Atlantic Navy Metallic
    (0.265, 0.280, 0.305),  # Dolomite Liquid Silver
    (0.415, 0.365, 0.285),  # Champagne Sandstone
    (0.036, 0.148, 0.088),  # British Racing Green
    (0.295, 0.110, 0.045),  # Burnt Terracotta Metallic
)


def _select_vehicle_paint_rgb(veh_spec: Mapping[str, Any]) -> tuple[float, float, float]:
    if bool(veh_spec.get("is_emergency", False)):
        return (0.76, 0.78, 0.81)
    v_cls = str(veh_spec.get("vehicle_class", "sedan"))
    vid_str = str(veh_spec.get("id", "veh"))
    raw_seed = veh_spec.get("paint_seed")
    seed = (
        (float(raw_seed) + 0.6180339887 * _hash01(f"paint_mix:{vid_str}")) % 1.0
        if raw_seed is not None
        else _hash01(f"paint_id:{vid_str}")
    )
    if v_cls == "transit_bus":
        return (0.048, 0.165, 0.340) if seed < 0.62 else (0.34, 0.37, 0.41)
    if v_cls == "delivery_van":
        if seed < 0.34:
            return (0.085, 0.102, 0.130)  # Commercial fleet slate
        if seed < 0.66:
            return (0.285, 0.305, 0.330)  # Brushed aluminum van
        return (0.620, 0.635, 0.655)      # Clean commercial white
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

    addon_utils.enable("cycles", default_set=True)
    for obj_init in list(bpy.data.objects):
        bpy.data.objects.remove(obj_init, do_unlink=True)
    for mesh_init in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh_init, do_unlink=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    fps = int(package.get("fps", 30))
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

    # 1. Configure Cycles + Apple Silicon Metal GPU + MetalRT + OIDN ACCURATE + AgX
    gpu_info = _configure_cycles_metal(scene, config)

    # 2. Build physically-based procedural PBR material library
    mats = _build_material_library(bpy, is_wet=is_wet, time_of_day=config.time_of_day)

    # 3. Configure physical Nishita sky, golden-hour directional sun, mist aerial perspective, and FOG_GLOW glare
    _setup_world_sky_and_sun(bpy, scene, config.time_of_day, is_wet=is_wet)
    _setup_compositor(bpy, scene, time_of_day=config.time_of_day)

    root_col = scene.collection
    col_city = bpy.data.collections.new("CityEnvironment")
    col_props = bpy.data.collections.new("UrbanProps")
    col_vehicles = bpy.data.collections.new("Vehicles")
    col_peds = bpy.data.collections.new("Pedestrians")
    col_dbn = bpy.data.collections.new("CausalDBN")
    for c in (col_city, col_props, col_vehicles, col_peds, col_dbn):
        root_col.children.link(c)

    # 4. Build near-photorealistic 3D urban architecture, continuous blocks, rounded curbs, & streetscape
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

    # 5. Build sculpted 1:1 collider-exact multi-class vehicles with dual-layer clearcoat & interior cabins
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

    # 6. Build and animate articulated walking 3D pedestrians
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

    # 7. Optional 3D Bezier curves for active Neural DBN causal coordination filaments
    dbn_frames = list(package.get("dbn_arcs_by_frame") or ())
    if config.show_dbn_arcs and dbn_frames:
        _setup_animated_dbn_arcs(
            bpy=bpy,
            col_dbn=col_dbn,
            dbn_frames=dbn_frames,
            origin_xy=origin_xy,
            mats=mats,
        )

    # 8. Build camera rig (including stabilized 3D-raycast-verified intersection_aerial_study)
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

    # 9. Render high-sample PNG stills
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
                    max(1, int(round(0.18 * frame_count))),
                    max(1, min(frame_count, hero_pk)),
                    max(1, int(round(0.82 * frame_count))),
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

    # 10. Render animation (either to PNG frame sequence directory or directly to H.264 MP4)
    video_path_str: str | None = None
    frames_dir_out: str | None = None
    video_render_s = 0.0
    if config.frames_png_dir is not None or config.render_video:
        if config.frames_png_dir is not None:
            f_out = Path(config.frames_png_dir).expanduser().resolve()
        else:
            f_out = output_dir / f"frames_{config.camera_preset}"
        f_out.mkdir(parents=True, exist_ok=True)
        scene.cycles.samples = int(config.samples)
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        t_v0 = time.perf_counter()
        # Resumable per-frame loop: skips already-completed valid PNG frames on pause/resume!
        for f_anim in range(1, frame_count + 1):
            frame_png = f_out / f"frame_{f_anim:04d}.png"
            if frame_png.is_file() and frame_png.stat().st_size > 2048:
                continue
            scene.frame_set(f_anim)
            scene.render.filepath = str(frame_png)
            bpy.ops.render.render(write_still=True)
        video_render_s = round(time.perf_counter() - t_v0, 3)
        frames_dir_out = str(f_out)

    if config.render_video:
        video_file = output_dir / f"{package.get('scenario_id', 'city')}_{config.camera_preset}_{fps}fps.mp4"
        pngs = sorted(Path(str(frames_dir_out)).glob("frame_*.png"))
        if not pngs:
            raise RuntimeError(f"Expected rendered PNG frames in {frames_dir_out}, found none.")
        vse_scn = bpy.data.scenes.new("VSE_Encode")
        vse_scn.view_settings.view_transform = "Standard"
        vse_scn.view_settings.look = "None"
        vse_scn.view_settings.exposure = 0.0
        vse_scn.render.resolution_x = int(config.resolution_x)
        vse_scn.render.resolution_y = int(config.resolution_y)
        vse_scn.render.resolution_percentage = 100
        vse_scn.render.fps = fps
        vse_scn.render.fps_base = 1.0
        vse_scn.frame_start = 1
        vse_scn.frame_end = len(pngs)
        vse_scn.render.use_sequencer = True
        vse_scn.sequence_editor_create()
        strip = vse_scn.sequence_editor.strips.new_image(
            name="Seq", filepath=str(pngs[0]), channel=1, frame_start=1
        )
        for p_img in pngs[1:]:
            strip.elements.append(p_img.name)
        vse_scn.render.image_settings.file_format = "FFMPEG"
        vse_scn.render.ffmpeg.format = "MPEG4"
        vse_scn.render.ffmpeg.codec = "H264"
        vse_scn.render.ffmpeg.constant_rate_factor = "PERC_LOSSLESS"
        vse_scn.render.ffmpeg.ffmpeg_preset = "GOOD"
        vse_scn.render.ffmpeg.gopsize = max(12, fps // 2)
        vse_scn.render.ffmpeg.use_max_b_frames = False
        vse_scn.render.filepath = str(video_file)
        bpy.context.window.scene = vse_scn
        bpy.ops.render.render(animation=True, scene=vse_scn.name)
        bpy.context.window.scene = scene

        if video_file.is_file():
            video_path_str = str(video_file)
        else:
            mp4_matches = sorted(
                output_dir.glob(f"{package.get('scenario_id', 'city')}_{config.camera_preset}_{fps}fps*.mp4"),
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
        "fidelity_audit": package.get("fidelity_audit"),
        "gpu_backend": gpu_info,
        "scene_build_s": round(t_build_s, 3),
        "still_paths": still_paths,
        "still_render_times_s": still_timings_s,
        "frames_png_dir": frames_dir_out,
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
    # Cap host CPU helper threads so parallel CPU evaluations experience zero contention while Metal GPU renders!
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4

    # AgX filmic photorealistic tone mapping
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    if config.time_of_day == "dusk_twilight":
        scene.view_settings.exposure = 0.42
    elif config.time_of_day == "crisp_daylight":
        scene.view_settings.exposure = 0.08
    else:
        # Balanced golden-hour exposure: gleaming highlights + rich luminous shadow detail
        scene.view_settings.exposure = 0.05

    # Subtle Cycles motion blur (0.28 shutter) for cinematic temporal smoothness
    scene.render.use_motion_blur = bool(config.motion_blur)
    scene.render.motion_blur_shutter = float(config.motion_blur_shutter)

    cycles = scene.cycles
    cycles.samples = int(config.samples)
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.020
    cycles.use_denoising = True
    cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(cycles, "denoising_use_gpu"):
        cycles.denoising_use_gpu = True
    if hasattr(cycles, "denoising_input_passes"):
        cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(cycles, "denoising_prefilter"):
        cycles.denoising_prefilter = "ACCURATE"

    cycles.max_bounces = max(6, int(config.max_bounces))
    cycles.diffuse_bounces = min(4, int(cycles.max_bounces))
    cycles.glossy_bounces = min(4, int(cycles.max_bounces))
    cycles.transmission_bounces = min(6, int(cycles.max_bounces))
    cycles.transparent_max_bounces = 8
    cycles.sample_clamp_indirect = 10.0

    # Enable zero-overhead Cycles Mist Pass for subtle golden-hour atmospheric aerial perspective
    if scene.view_layers:
        scene.view_layers[0].use_pass_mist = True

    active_devices: list[str] = []
    backend_used = "CPU"
    if config.prefer_gpu:
        prefs = bpy.context.preferences.addons["cycles"].preferences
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
        "denoising_prefilter": getattr(cycles, "denoising_prefilter", "N/A"),
        "denoising_use_gpu": bool(getattr(cycles, "denoising_use_gpu", False)),
        "active_devices": active_devices,
        "view_transform": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
    }


def _set_input(node: Any, name: str, value: Any) -> None:
    if name in node.inputs and hasattr(node.inputs[name], "default_value"):
        node.inputs[name].default_value = value


def _build_material_library(bpy: Any, *, is_wet: bool, time_of_day: str) -> dict[str, Any]:
    """Construct near-photorealistic procedural Cycles PBR shaders for architecture, streetscape, & cars."""
    mats: dict[str, Any] = {}
    is_dusk = time_of_day == "dusk_twilight"

    # 1. Distant Ground Base
    m_ground = bpy.data.materials.new("Mat_UrbanGround")
    m_ground.use_nodes = True
    nt_g = m_ground.node_tree
    bsdf_g = nt_g.nodes.get("Principled BSDF")
    tc_g = nt_g.nodes.new("ShaderNodeTexCoord")
    ns_g = nt_g.nodes.new("ShaderNodeTexNoise")
    _set_input(ns_g, "Scale", 0.28)
    _set_input(ns_g, "Detail", 6.0)
    ramp_g = nt_g.nodes.new("ShaderNodeValToRGB")
    ramp_g.color_ramp.elements[0].position = 0.2
    ramp_g.color_ramp.elements[0].color = (0.175, 0.168, 0.155, 1.0) if not is_wet else (0.095, 0.092, 0.086, 1.0)
    ramp_g.color_ramp.elements[1].position = 0.85
    ramp_g.color_ramp.elements[1].color = (0.245, 0.234, 0.215, 1.0) if not is_wet else (0.145, 0.140, 0.132, 1.0)
    nt_g.links.new(tc_g.outputs["Object"], ns_g.inputs["Vector"])
    nt_g.links.new(ns_g.outputs["Fac"], ramp_g.inputs["Fac"])
    nt_g.links.new(ramp_g.outputs["Color"], bsdf_g.inputs["Base Color"])
    _set_input(bsdf_g, "Roughness", 0.88 if not is_wet else 0.44)
    _set_input(bsdf_g, "Specular IOR Level", 0.24)
    mats["ground"] = m_ground

    # 2. Photorealistic Multi-Scale Mineral Aggregate Asphalt + Organic Distorted Wear + Wet Puddles
    m_asphalt = bpy.data.materials.new("Mat_Asphalt_PBR")
    m_asphalt.use_nodes = True
    nt = m_asphalt.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf_a = nodes.get("Principled BSDF")

    tex_coord = nodes.new("ShaderNodeTexCoord")
    vor_grit = nodes.new("ShaderNodeTexVoronoi")
    _set_input(vor_grit, "Scale", 104.0)
    _set_input(vor_grit, "Randomness", 1.0)
    links.new(tex_coord.outputs["Object"], vor_grit.inputs["Vector"])

    noise_fine = nodes.new("ShaderNodeTexNoise")
    _set_input(noise_fine, "Scale", 165.0)
    _set_input(noise_fine, "Detail", 12.0)
    _set_input(noise_fine, "Roughness", 0.82)
    links.new(tex_coord.outputs["Object"], noise_fine.inputs["Vector"])

    # Medium crushed-stone aggregate & bitumen patch variation (Scale ~ 8.5m^-1) visible from elevated aerial drone!
    noise_med = nodes.new("ShaderNodeTexNoise")
    _set_input(noise_med, "Scale", 3.4)
    _set_input(noise_med, "Detail", 9.0)
    _set_input(noise_med, "Roughness", 0.72)
    _set_input(noise_med, "Distortion", 0.45)
    links.new(tex_coord.outputs["Object"], noise_med.inputs["Vector"])

    mix_grit = nodes.new("ShaderNodeMath")
    mix_grit.operation = "MULTIPLY_ADD"
    mix_grit.inputs[1].default_value = 0.48
    links.new(vor_grit.outputs["Distance"], mix_grit.inputs[0])
    mul_nf = nodes.new("ShaderNodeMath")
    mul_nf.operation = "MULTIPLY_ADD"
    mul_nf.inputs[1].default_value = 0.32
    links.new(noise_fine.outputs["Fac"], mul_nf.inputs[0])
    mul_nm = nodes.new("ShaderNodeMath")
    mul_nm.operation = "MULTIPLY"
    mul_nm.inputs[1].default_value = 0.20
    links.new(noise_med.outputs["Fac"], mul_nm.inputs[0])
    links.new(mul_nm.outputs["Value"], mul_nf.inputs[2])
    links.new(mul_nf.outputs["Value"], mix_grit.inputs[2])

    noise_macro = nodes.new("ShaderNodeTexNoise")
    _set_input(noise_macro, "Scale", 0.14)
    _set_input(noise_macro, "Detail", 8.0)
    _set_input(noise_macro, "Roughness", 0.66)
    _set_input(noise_macro, "Distortion", 1.55)
    links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])

    noise_patch = nodes.new("ShaderNodeTexNoise")
    _set_input(noise_patch, "Scale", 0.56)
    _set_input(noise_patch, "Detail", 6.0)
    _set_input(noise_patch, "Roughness", 0.62)
    _set_input(noise_patch, "Distortion", 0.92)
    links.new(tex_coord.outputs["Object"], noise_patch.inputs["Vector"])

    puddle_blend = nodes.new("ShaderNodeMath")
    puddle_blend.operation = "MULTIPLY_ADD"
    puddle_blend.inputs[1].default_value = 0.62
    links.new(noise_macro.outputs["Fac"], puddle_blend.inputs[0])
    mul_vp = nodes.new("ShaderNodeMath")
    mul_vp.operation = "MULTIPLY"
    mul_vp.inputs[1].default_value = 0.38
    links.new(noise_patch.outputs["Fac"], mul_vp.inputs[0])
    links.new(mul_vp.outputs["Value"], puddle_blend.inputs[2])

    if is_wet:
        puddle_mask = nodes.new("ShaderNodeValToRGB")
        puddle_mask.color_ramp.elements[0].position = 0.48
        puddle_mask.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        puddle_mask.color_ramp.elements[1].position = 0.59
        puddle_mask.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        links.new(puddle_blend.outputs["Value"], puddle_mask.inputs["Fac"])

        ramp_col = nodes.new("ShaderNodeValToRGB")
        ramp_col.color_ramp.elements[0].position = 0.0
        ramp_col.color_ramp.elements[0].color = (0.028, 0.030, 0.035, 1.0)
        ramp_col.color_ramp.elements[1].position = 1.0
        ramp_col.color_ramp.elements[1].color = (0.010, 0.012, 0.015, 1.0)
        links.new(puddle_mask.outputs["Color"], ramp_col.inputs["Fac"])
        links.new(ramp_col.outputs["Color"], bsdf_a.inputs["Base Color"])

        ramp_rough = nodes.new("ShaderNodeValToRGB")
        ramp_rough.color_ramp.elements[0].position = 0.0
        ramp_rough.color_ramp.elements[0].color = (0.42, 0.42, 0.42, 1.0)
        ramp_rough.color_ramp.elements[1].position = 1.0
        ramp_rough.color_ramp.elements[1].color = (0.018, 0.018, 0.018, 1.0)
        links.new(puddle_mask.outputs["Color"], ramp_rough.inputs["Fac"])
        links.new(ramp_rough.outputs["Color"], bsdf_a.inputs["Roughness"])

        ramp_coat = nodes.new("ShaderNodeValToRGB")
        ramp_coat.color_ramp.elements[0].position = 0.0
        ramp_coat.color_ramp.elements[0].color = (0.24, 0.24, 0.24, 1.0)
        ramp_coat.color_ramp.elements[1].position = 1.0
        ramp_coat.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        links.new(puddle_mask.outputs["Color"], ramp_coat.inputs["Fac"])
        links.new(ramp_coat.outputs["Color"], bsdf_a.inputs["Coat Weight"])
        _set_input(bsdf_a, "Coat Roughness", 0.015)
        _set_input(bsdf_a, "Specular IOR Level", 0.52)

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
        _set_input(bump_a, "Strength", 0.42)
        _set_input(bump_a, "Distance", 0.012)
        links.new(atten_bump.outputs["Value"], bump_a.inputs["Height"])
        links.new(bump_a.outputs["Normal"], bsdf_a.inputs["Normal"])
    else:
        # Multi-scale weathered urban asphalt: dark oil/bitumen patches + sun-bleached aggregate + 0.35-0.85 roughness!
        wear_mix = nodes.new("ShaderNodeMath")
        wear_mix.operation = "MULTIPLY_ADD"
        wear_mix.inputs[1].default_value = 0.44
        links.new(mix_grit.outputs["Value"], wear_mix.inputs[0])
        mul_wm = nodes.new("ShaderNodeMath")
        mul_wm.operation = "MULTIPLY"
        mul_wm.inputs[1].default_value = 0.56
        links.new(puddle_blend.outputs["Value"], mul_wm.inputs[0])
        links.new(mul_wm.outputs["Value"], wear_mix.inputs[2])

        ramp_col = nodes.new("ShaderNodeValToRGB")
        ramp_col.color_ramp.elements[0].position = 0.24
        ramp_col.color_ramp.elements[0].color = (0.022, 0.024, 0.028, 1.0)
        mid_asp = ramp_col.color_ramp.elements.new(0.52)
        mid_asp.color = (0.056, 0.058, 0.064, 1.0)
        ramp_col.color_ramp.elements[2].position = 0.78
        ramp_col.color_ramp.elements[2].color = (0.125, 0.128, 0.136, 1.0)
        links.new(wear_mix.outputs["Value"], ramp_col.inputs["Fac"])
        links.new(ramp_col.outputs["Color"], bsdf_a.inputs["Base Color"])

        ramp_rough = nodes.new("ShaderNodeValToRGB")
        ramp_rough.color_ramp.elements[0].position = 0.26
        ramp_rough.color_ramp.elements[0].color = (0.34, 0.34, 0.34, 1.0)
        mid_rgh = ramp_rough.color_ramp.elements.new(0.54)
        mid_rgh.color = (0.56, 0.56, 0.56, 1.0)
        ramp_rough.color_ramp.elements[2].position = 0.80
        ramp_rough.color_ramp.elements[2].color = (0.80, 0.80, 0.80, 1.0)
        links.new(puddle_blend.outputs["Value"], ramp_rough.inputs["Fac"])
        links.new(ramp_rough.outputs["Color"], bsdf_a.inputs["Roughness"])
        _set_input(bsdf_a, "Specular IOR Level", 0.48)

        bump_a = nodes.new("ShaderNodeBump")
        _set_input(bump_a, "Strength", 0.72)
        _set_input(bump_a, "Distance", 0.028)
        links.new(mix_grit.outputs["Value"], bump_a.inputs["Height"])
        links.new(bump_a.outputs["Normal"], bsdf_a.inputs["Normal"])

    mats["asphalt"] = m_asphalt

    # 2b. Curved Tire-Track Rubber Darkening & Specular Polish Ribbon Shader (feathered UV across [0, width_m])
    m_wear = bpy.data.materials.new("Mat_TireWearPolish")
    m_wear.use_nodes = True
    nt_w = m_wear.node_tree
    b_w = nt_w.nodes.get("Principled BSDF")
    uv_w = nt_w.nodes.new("ShaderNodeUVMap")
    sep_w = nt_w.nodes.new("ShaderNodeSeparateXYZ")
    nt_w.links.new(uv_w.outputs["UV"], sep_w.inputs["Vector"])
    grad_w = nt_w.nodes.new("ShaderNodeValToRGB")
    grad_w.color_ramp.interpolation = "EASE"
    grad_w.color_ramp.elements[0].position = 0.0
    grad_w.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    mid_el = grad_w.color_ramp.elements.new(0.31)
    mid_el.color = (0.40, 0.40, 0.40, 1.0)
    grad_w.color_ramp.elements[2].position = 0.62
    grad_w.color_ramp.elements[2].color = (0.0, 0.0, 0.0, 1.0)
    nt_w.links.new(sep_w.outputs["X"], grad_w.inputs["Fac"])
    _set_input(b_w, "Base Color", (0.015, 0.016, 0.020, 1.0))
    _set_input(b_w, "Roughness", 0.28 if not is_wet else 0.10)
    _set_input(b_w, "Specular IOR Level", 0.52)
    nt_w.links.new(grad_w.outputs["Color"], b_w.inputs["Alpha"])
    mats["tire_wear"] = m_wear

    # 2c. Curb-Gutter AO Dirt & Grime Ribbon + Cast-Iron Manhole / Storm-Drain Grate Metal
    m_gutter = bpy.data.materials.new("Mat_CurbGutterGrime")
    m_gutter.use_nodes = True
    nt_gt = m_gutter.node_tree
    b_gt = nt_gt.nodes.get("Principled BSDF")
    uv_gt = nt_gt.nodes.new("ShaderNodeUVMap")
    sep_gt = nt_gt.nodes.new("ShaderNodeSeparateXYZ")
    nt_gt.links.new(uv_gt.outputs["UV"], sep_gt.inputs["Vector"])
    grad_gt = nt_gt.nodes.new("ShaderNodeValToRGB")
    grad_gt.color_ramp.interpolation = "EASE"
    grad_gt.color_ramp.elements[0].position = 0.0
    grad_gt.color_ramp.elements[0].color = (0.48, 0.48, 0.48, 1.0)  # Dark AO grime right against curb base
    grad_gt.color_ramp.elements[1].position = 0.68
    grad_gt.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    nt_gt.links.new(sep_gt.outputs["X"], grad_gt.inputs["Fac"])
    _set_input(b_gt, "Base Color", (0.012, 0.012, 0.013, 1.0))
    _set_input(b_gt, "Roughness", 0.88 if not is_wet else 0.22)
    nt_gt.links.new(grad_gt.outputs["Color"], b_gt.inputs["Alpha"])
    mats["gutter_grime"] = m_gutter

    m_manhole = bpy.data.materials.new("Mat_CastIronManhole")
    m_manhole.use_nodes = True
    nt_mh = m_manhole.node_tree
    b_mh = nt_mh.nodes.get("Principled BSDF")
    tc_mh = nt_mh.nodes.new("ShaderNodeTexCoord")
    vor_mh = nt_mh.nodes.new("ShaderNodeTexVoronoi")
    _set_input(vor_mh, "Scale", 26.0)
    _set_input(vor_mh, "Randomness", 0.25)
    nt_mh.links.new(tc_mh.outputs["Object"], vor_mh.inputs["Vector"])
    bmp_mh = nt_mh.nodes.new("ShaderNodeBump")
    _set_input(bmp_mh, "Strength", 0.55)
    _set_input(bmp_mh, "Distance", 0.012)
    nt_mh.links.new(vor_mh.outputs["Distance"], bmp_mh.inputs["Height"])
    nt_mh.links.new(bmp_mh.outputs["Normal"], b_mh.inputs["Normal"])
    _set_input(b_mh, "Base Color", (0.048, 0.046, 0.044, 1.0))
    _set_input(b_mh, "Metallic", 0.82)
    _set_input(b_mh, "Roughness", 0.44 if not is_wet else 0.22)
    mats["manhole_iron"] = m_manhole

    # 3. High-Contrast Weathered Thermoplastic Road Markings (crisp crosswalks, arrows, centerlines)
    for key, col_lo, col_hi in (
        ("paint_white", (0.50, 0.51, 0.52, 1.0), (0.93, 0.93, 0.91, 1.0)),
        ("paint_yellow", (0.54, 0.34, 0.04, 1.0), (0.93, 0.62, 0.05, 1.0)),
        ("paint_tactile_ada", (0.72, 0.48, 0.04, 1.0), (0.90, 0.64, 0.06, 1.0)),
    ):
        mp = bpy.data.materials.new(f"Mat_{key}")
        mp.use_nodes = True
        nt_p = mp.node_tree
        b_p = nt_p.nodes.get("Principled BSDF")
        tc_p = nt_p.nodes.new("ShaderNodeTexCoord")
        ns_p = nt_p.nodes.new("ShaderNodeTexNoise")
        _set_input(ns_p, "Scale", 1.35)
        _set_input(ns_p, "Detail", 8.0)
        _set_input(ns_p, "Roughness", 0.72)
        _set_input(ns_p, "Distortion", 0.55)
        nt_p.links.new(tc_p.outputs["Object"], ns_p.inputs["Vector"])

        ns_p_grit = nt_p.nodes.new("ShaderNodeTexNoise")
        _set_input(ns_p_grit, "Scale", 38.0)
        _set_input(ns_p_grit, "Detail", 9.0)
        nt_p.links.new(tc_p.outputs["Object"], ns_p_grit.inputs["Vector"])

        comb_p = nt_p.nodes.new("ShaderNodeMath")
        comb_p.operation = "MULTIPLY_ADD"
        comb_p.inputs[1].default_value = 0.68
        nt_p.links.new(ns_p.outputs["Fac"], comb_p.inputs[0])
        mul_pg = nt_p.nodes.new("ShaderNodeMath")
        mul_pg.operation = "MULTIPLY"
        mul_pg.inputs[1].default_value = 0.32
        nt_p.links.new(ns_p_grit.outputs["Fac"], mul_pg.inputs[0])
        nt_p.links.new(mul_pg.outputs["Value"], comb_p.inputs[2])

        rmp_p = nt_p.nodes.new("ShaderNodeValToRGB")
        rmp_p.color_ramp.elements[0].position = 0.30
        rmp_p.color_ramp.elements[0].color = col_lo
        rmp_p.color_ramp.elements[1].position = 0.64
        rmp_p.color_ramp.elements[1].color = col_hi
        nt_p.links.new(comb_p.outputs["Value"], rmp_p.inputs["Fac"])
        nt_p.links.new(rmp_p.outputs["Color"], b_p.inputs["Base Color"])
        _set_input(b_p, "Roughness", 0.62 if not is_wet else 0.24)
        bmp_p = nt_p.nodes.new("ShaderNodeBump")
        _set_input(bmp_p, "Strength", 0.48)
        _set_input(bmp_p, "Distance", 0.016)
        nt_p.links.new(ns_p_grit.outputs["Fac"], bmp_p.inputs["Height"])
        nt_p.links.new(bmp_p.outputs["Normal"], b_p.inputs["Normal"])
        mats[key] = mp

    # 4. Brushed Concrete Sidewalks, Urban Courtyard Stone Pavers, Granite Curbs, & Lush Park Grass
    for key, base_lo, base_hi, rough_v, slab_w, mortar_col in (
        ("sidewalk", (0.31, 0.30, 0.28, 1.0), (0.49, 0.47, 0.44, 1.0), 0.80 if not is_wet else 0.36, 1.75, (0.13, 0.125, 0.12, 1.0)),
        ("urban_plaza", (0.25, 0.24, 0.225, 1.0), (0.41, 0.39, 0.365, 1.0), 0.84 if not is_wet else 0.40, 1.20, (0.13, 0.125, 0.12, 1.0)),
        ("curb", (0.22, 0.215, 0.205, 1.0), (0.35, 0.34, 0.32, 1.0), 0.72 if not is_wet else 0.32, 2.20, (0.11, 0.105, 0.10, 1.0)),
    ):
        mc = bpy.data.materials.new(f"Mat_{key}")
        mc.use_nodes = True
        nt_c = mc.node_tree
        b_c = nt_c.nodes.get("Principled BSDF")
        _set_input(b_c, "Roughness", rough_v)
        _set_input(b_c, "Specular IOR Level", 0.28)
        tc_c = nt_c.nodes.new("ShaderNodeTexCoord")
        ns_c = nt_c.nodes.new("ShaderNodeTexNoise")
        _set_input(ns_c, "Scale", 42.0)
        _set_input(ns_c, "Detail", 8.0)
        _set_input(ns_c, "Roughness", 0.70)
        nt_c.links.new(tc_c.outputs["Object"], ns_c.inputs["Vector"])

        ns_c_stain = nt_c.nodes.new("ShaderNodeTexNoise")
        _set_input(ns_c_stain, "Scale", 0.26)
        _set_input(ns_c_stain, "Detail", 6.0)
        _set_input(ns_c_stain, "Distortion", 0.65)
        nt_c.links.new(tc_c.outputs["Object"], ns_c_stain.inputs["Vector"])

        brk_c = nt_c.nodes.new("ShaderNodeTexBrick")
        brk_c.offset = 0.5 if key == "urban_plaza" else 0.0
        _set_input(brk_c, "Scale", 1.0)
        _set_input(brk_c, "Brick Width", slab_w)
        _set_input(brk_c, "Row Height", slab_w if key != "urban_plaza" else 0.60)
        _set_input(brk_c, "Mortar Size", 0.022)
        _set_input(brk_c, "Mortar Smooth", 0.18)
        _set_input(brk_c, "Color1", base_hi)
        _set_input(brk_c, "Color2", base_lo)
        _set_input(brk_c, "Mortar", mortar_col)
        nt_c.links.new(tc_c.outputs["Object"], brk_c.inputs["Vector"])

        rmp_c_st = nt_c.nodes.new("ShaderNodeValToRGB")
        rmp_c_st.color_ramp.elements[0].position = 0.20
        rmp_c_st.color_ramp.elements[0].color = (0.76, 0.75, 0.73, 1.0)
        rmp_c_st.color_ramp.elements[1].position = 0.82
        rmp_c_st.color_ramp.elements[1].color = (1.05, 1.04, 1.02, 1.0)
        nt_c.links.new(ns_c_stain.outputs["Fac"], rmp_c_st.inputs["Fac"])

        mix_c_st = nt_c.nodes.new("ShaderNodeMix")
        mix_c_st.data_type = "RGBA"
        mix_c_st.blend_type = "MULTIPLY"
        _set_input(mix_c_st, "Factor", 0.34)
        nt_c.links.new(brk_c.outputs["Color"], mix_c_st.inputs[6])
        nt_c.links.new(rmp_c_st.outputs["Color"], mix_c_st.inputs[7])
        nt_c.links.new(mix_c_st.outputs[2], b_c.inputs["Base Color"])

        comb_c = nt_c.nodes.new("ShaderNodeMath")
        comb_c.operation = "MULTIPLY_ADD"
        comb_c.inputs[1].default_value = -0.60
        nt_c.links.new(brk_c.outputs["Fac"], comb_c.inputs[0])
        nt_c.links.new(ns_c.outputs["Fac"], comb_c.inputs[2])

        bmp_c = nt_c.nodes.new("ShaderNodeBump")
        _set_input(bmp_c, "Strength", 0.36)
        _set_input(bmp_c, "Distance", 0.012)
        nt_c.links.new(comb_c.outputs["Value"], bmp_c.inputs["Height"])
        nt_c.links.new(bmp_c.outputs["Normal"], b_c.inputs["Normal"])
        mats[key] = mc

    # Lush Park / Planter Grass Turf
    m_grass = bpy.data.materials.new("Mat_ParkGrass")
    m_grass.use_nodes = True
    nt_gr = m_grass.node_tree
    b_gr = nt_gr.nodes.get("Principled BSDF")
    tc_gr = nt_gr.nodes.new("ShaderNodeTexCoord")
    ns_gr = nt_gr.nodes.new("ShaderNodeTexNoise")
    _set_input(ns_gr, "Scale", 3.2)
    _set_input(ns_gr, "Detail", 9.0)
    rmp_gr = nt_gr.nodes.new("ShaderNodeValToRGB")
    rmp_gr.color_ramp.elements[0].position = 0.22
    rmp_gr.color_ramp.elements[0].color = (0.045, 0.115, 0.032, 1.0)
    rmp_gr.color_ramp.elements[1].position = 0.78
    rmp_gr.color_ramp.elements[1].color = (0.115, 0.215, 0.055, 1.0)
    nt_gr.links.new(tc_gr.outputs["Object"], ns_gr.inputs["Vector"])
    nt_gr.links.new(ns_gr.outputs["Fac"], rmp_gr.inputs["Fac"])
    nt_gr.links.new(rmp_gr.outputs["Color"], b_gr.inputs["Base Color"])
    _set_input(b_gr, "Roughness", 0.88)
    _set_input(b_gr, "Sheen Weight", 0.25)
    bmp_gr = nt_gr.nodes.new("ShaderNodeBump")
    _set_input(bmp_gr, "Strength", 0.45)
    _set_input(bmp_gr, "Distance", 0.018)
    nt_gr.links.new(ns_gr.outputs["Fac"], bmp_gr.inputs["Height"])
    nt_gr.links.new(bmp_gr.outputs["Normal"], b_gr.inputs["Normal"])
    mats["park_grass"] = m_grass

    # 5. Architectural Solid Wall Cladding Materials (for 3D Mullions, Piers, Spandrels, & Podiums!)
    cladding_specs = {
        "curtain_glass": ((0.095, 0.115, 0.140, 1.0), (0.135, 0.155, 0.185, 1.0), 0.72, 0.26, 0.90, 1.80, 0.012),
        "anodized_bronze_tower": ((0.145, 0.110, 0.078, 1.0), (0.205, 0.160, 0.115, 1.0), 0.78, 0.28, 0.90, 1.80, 0.012),
        "limestone_classic": ((0.520, 0.468, 0.390, 1.0), (0.615, 0.562, 0.478, 1.0), 0.02, 0.78, 0.95, 0.48, 0.014),
        "terracotta_midrise": ((0.445, 0.235, 0.148, 1.0), (0.535, 0.295, 0.188, 1.0), 0.03, 0.76, 0.85, 0.42, 0.014),
        "modern_concrete": ((0.355, 0.365, 0.382, 1.0), (0.435, 0.445, 0.462, 1.0), 0.04, 0.74, 1.60, 1.20, 0.016),
        "warm_brick": ((0.275, 0.105, 0.072, 1.0), (0.365, 0.148, 0.098, 1.0), 0.02, 0.84, 0.24, 0.085, 0.010),
    }
    for st_name, (c_lo, c_hi, met_v, rgh_v, bw_m, bh_m, mrt_m) in cladding_specs.items():
        mw = bpy.data.materials.new(f"Mat_Wall_{st_name}")
        mw.use_nodes = True
        nt_mw = mw.node_tree
        b_mw = nt_mw.nodes.get("Principled BSDF")
        tc_mw = nt_mw.nodes.new("ShaderNodeTexCoord")
        uv_mw = nt_mw.nodes.new("ShaderNodeUVMap")

        brk_mw = nt_mw.nodes.new("ShaderNodeTexBrick")
        brk_mw.offset = 0.5 if st_name in ("warm_brick", "limestone_classic", "terracotta_midrise") else 0.0
        _set_input(brk_mw, "Scale", 1.0)
        _set_input(brk_mw, "Brick Width", bw_m)
        _set_input(brk_mw, "Row Height", bh_m)
        _set_input(brk_mw, "Mortar Size", mrt_m)
        _set_input(brk_mw, "Mortar Smooth", 0.15)
        _set_input(brk_mw, "Color1", c_hi)
        _set_input(brk_mw, "Color2", c_lo)
        mrt_col = (0.38, 0.36, 0.33, 1.0) if st_name == "warm_brick" else (c_lo[0] * 0.68, c_lo[1] * 0.68, c_lo[2] * 0.68, 1.0)
        _set_input(brk_mw, "Mortar", mrt_col)
        nt_mw.links.new(uv_mw.outputs["UV"], brk_mw.inputs["Vector"])

        # Subtle world-space weathering mottling so large walls never tile repetitively
        ns_mw = nt_mw.nodes.new("ShaderNodeTexNoise")
        _set_input(ns_mw, "Scale", 0.28)
        _set_input(ns_mw, "Detail", 6.0)
        nt_mw.links.new(tc_mw.outputs["Object"], ns_mw.inputs["Vector"])

        mix_mw = nt_mw.nodes.new("ShaderNodeMix")
        mix_mw.data_type = "RGBA"
        mix_mw.blend_type = "MULTIPLY"
        _set_input(mix_mw, "Factor", 0.18)
        links_mw = nt_mw.links
        links_mw.new(brk_mw.outputs["Color"], mix_mw.inputs[6])
        rmp_dirty = nt_mw.nodes.new("ShaderNodeValToRGB")
        rmp_dirty.color_ramp.elements[0].position = 0.15
        rmp_dirty.color_ramp.elements[0].color = (0.76, 0.75, 0.73, 1.0)
        rmp_dirty.color_ramp.elements[1].position = 0.85
        rmp_dirty.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        links_mw.new(ns_mw.outputs["Fac"], rmp_dirty.inputs["Fac"])
        links_mw.new(rmp_dirty.outputs["Color"], mix_mw.inputs[7])
        links_mw.new(mix_mw.outputs[2], b_mw.inputs["Base Color"])

        _set_input(b_mw, "Metallic", met_v)
        _set_input(b_mw, "Roughness", rgh_v if not is_wet else rgh_v * 0.62)

        bmp_mw = nt_mw.nodes.new("ShaderNodeBump")
        _set_input(bmp_mw, "Strength", 0.34 if st_name == "warm_brick" else 0.22)
        _set_input(bmp_mw, "Distance", 0.012)
        links_mw.new(brk_mw.outputs["Fac"], bmp_mw.inputs["Height"])
        links_mw.new(bmp_mw.outputs["Normal"], b_mw.inputs["Normal"])
        mats[f"wall_{st_name}"] = mw

    # 5b. Recessed Architectural Window Glazing Shader (Crisp Specular Float Glass + Organic Room Glow, Zero Shutter Stripes!)
    for gl_key, tint_col, met_gl in (
        ("window_glass_cool", (0.012, 0.024, 0.042, 1.0), 0.24),
        ("window_glass_bronze", (0.030, 0.024, 0.016, 1.0), 0.28),
        ("storefront_glass", (0.018, 0.028, 0.036, 1.0), 0.16),
    ):
        mg = bpy.data.materials.new(f"Mat_{gl_key}")
        mg.use_nodes = True
        nt_gl = mg.node_tree
        b_wg = nt_gl.nodes.get("Principled BSDF")
        tc_gl = nt_gl.nodes.new("ShaderNodeTexCoord")
        uv_gl = nt_gl.nodes.new("ShaderNodeUVMap")

        # Per-room architectural interior variation (large bay cells, zero horizontal Venetian-blind banding!)
        brk_rm = nt_gl.nodes.new("ShaderNodeTexBrick")
        brk_rm.offset = 0.0
        _set_input(brk_rm, "Scale", 1.0)
        _set_input(brk_rm, "Brick Width", 2.85)
        _set_input(brk_rm, "Row Height", 3.65)
        _set_input(brk_rm, "Mortar Size", 0.035)
        _set_input(brk_rm, "Mortar Smooth", 0.08)
        _set_input(brk_rm, "Color1", (0.08, 0.08, 0.08, 1.0))
        _set_input(brk_rm, "Color2", (0.95, 0.95, 0.95, 1.0))
        _set_input(brk_rm, "Mortar", (0.02, 0.02, 0.02, 1.0))
        _set_input(brk_rm, "Bias", -0.25 if gl_key != "storefront_glass" else 0.15)
        nt_gl.links.new(uv_gl.outputs["UV"], brk_rm.inputs["Vector"])

        ns_rm = nt_gl.nodes.new("ShaderNodeTexNoise")
        _set_input(ns_rm, "Scale", 0.22)
        _set_input(ns_rm, "Detail", 3.0)
        nt_gl.links.new(tc_gl.outputs["Object"], ns_rm.inputs["Vector"])

        mul_rm = nt_gl.nodes.new("ShaderNodeMath")
        mul_rm.operation = "MULTIPLY"
        nt_gl.links.new(brk_rm.outputs["Color"], mul_rm.inputs[0])
        nt_gl.links.new(ns_rm.outputs["Fac"], mul_rm.inputs[1])

        rmp_int = nt_gl.nodes.new("ShaderNodeValToRGB")
        rmp_int.color_ramp.elements[0].position = 0.34
        rmp_int.color_ramp.elements[0].color = tint_col
        rmp_int.color_ramp.elements[1].position = 0.72
        if gl_key == "storefront_glass":
            warm_room = (0.76, 0.48, 0.22, 1.0)
        else:
            warm_room = (0.28, 0.21, 0.13, 1.0) if not is_dusk else (0.78, 0.54, 0.26, 1.0)
        rmp_int.color_ramp.elements[1].color = warm_room
        nt_gl.links.new(mul_rm.outputs["Value"], rmp_int.inputs["Fac"])
        nt_gl.links.new(rmp_int.outputs["Color"], b_wg.inputs["Base Color"])

        _set_input(b_wg, "Metallic", met_gl)
        _set_input(b_wg, "Roughness", 0.015)
        _set_input(b_wg, "IOR", 1.52)
        _set_input(b_wg, "Specular IOR Level", 0.65)
        _set_input(b_wg, "Coat Weight", 1.0)
        _set_input(b_wg, "Coat Roughness", 0.006)
        if is_dusk:
            _set_input(b_wg, "Emission Strength", 0.65)
            nt_gl.links.new(rmp_int.outputs["Color"], b_wg.inputs["Emission Color"])
        else:
            _set_input(b_wg, "Emission Strength", 0.14 if gl_key != "storefront_glass" else 0.58)
            nt_gl.links.new(rmp_int.outputs["Color"], b_wg.inputs["Emission Color"])

        # Subtle real float-glass panel thermal wave (~0.1 deg realistic building sky reflection ripple)
        ns_bow = nt_gl.nodes.new("ShaderNodeTexNoise")
        _set_input(ns_bow, "Scale", 0.35)
        _set_input(ns_bow, "Detail", 2.0)
        nt_gl.links.new(tc_gl.outputs["Object"], ns_bow.inputs["Vector"])
        bmp_bow = nt_gl.nodes.new("ShaderNodeBump")
        _set_input(bmp_bow, "Strength", 0.014)
        _set_input(bmp_bow, "Distance", 0.012)
        nt_gl.links.new(ns_bow.outputs["Fac"], bmp_bow.inputs["Height"])
        nt_gl.links.new(bmp_bow.outputs["Normal"], b_wg.inputs["Normal"])
        mats[gl_key] = mg

    # 5c. Distant LOD1 Building Facade Shaders (> 220 m from camera)
    facade_lod1_specs = {
        "curtain_glass": ((0.09, 0.11, 0.135, 1.0), (0.04, 0.082, 0.13, 1.0), 0.06, 0.04),
        "anodized_bronze_tower": ((0.15, 0.115, 0.08, 1.0), (0.075, 0.068, 0.055, 1.0), 0.065, 0.04),
        "limestone_classic": ((0.52, 0.47, 0.39, 1.0), (0.045, 0.07, 0.10, 1.0), 0.15, 0.06),
        "terracotta_midrise": ((0.44, 0.23, 0.145, 1.0), (0.045, 0.068, 0.095, 1.0), 0.15, 0.06),
        "modern_concrete": ((0.35, 0.36, 0.38, 1.0), (0.045, 0.072, 0.105, 1.0), 0.12, 0.05),
        "warm_brick": ((0.28, 0.105, 0.075, 1.0), (0.045, 0.065, 0.088, 1.0), 0.16, 0.06),
    }
    for style_name, (wall_rgba, glass_rgba, mortar_sz, glass_rough) in facade_lod1_specs.items():
        mf = bpy.data.materials.new(f"Mat_FacadeLOD1_{style_name}")
        mf.use_nodes = True
        nt_f = mf.node_tree
        b_f = nt_f.nodes.get("Principled BSDF")
        uv_node = nt_f.nodes.new("ShaderNodeUVMap")
        brick = nt_f.nodes.new("ShaderNodeTexBrick")
        brick.offset = 0.0
        _set_input(brick, "Scale", 1.0)
        _set_input(brick, "Brick Width", 2.80)
        _set_input(brick, "Row Height", 3.65)
        _set_input(brick, "Mortar Size", mortar_sz)
        _set_input(brick, "Mortar Smooth", 0.02)
        lit_window = (0.58, 0.42, 0.22, 1.0) if is_dusk else (0.10, 0.14, 0.19, 1.0)
        _set_input(brick, "Color1", glass_rgba)
        _set_input(brick, "Color2", lit_window)
        _set_input(brick, "Mortar", wall_rgba)
        _set_input(brick, "Bias", -0.55 if not is_dusk else 0.12)
        nt_f.links.new(uv_node.outputs["UV"], brick.inputs["Vector"])
        nt_f.links.new(brick.outputs["Color"], b_f.inputs["Base Color"])
        ramp_r = nt_f.nodes.new("ShaderNodeValToRGB")
        ramp_r.color_ramp.elements[0].position = 0.1
        ramp_r.color_ramp.elements[0].color = (glass_rough, glass_rough, glass_rough, 1.0)
        ramp_r.color_ramp.elements[1].position = 0.9
        ramp_r.color_ramp.elements[1].color = (0.78, 0.78, 0.78, 1.0)
        nt_f.links.new(brick.outputs["Fac"], ramp_r.inputs["Fac"])
        nt_f.links.new(ramp_r.outputs["Color"], b_f.inputs["Roughness"])
        mats[f"facade_{style_name}"] = mf

    # Storefront Fabric Awning, Stone Trim/Sills, Roof Membrane, HVAC, & Solar PV
    m_awning = bpy.data.materials.new("Mat_StorefrontAwning")
    m_awning.use_nodes = True
    b_aw = m_awning.node_tree.nodes.get("Principled BSDF")
    _set_input(b_aw, "Base Color", (0.28, 0.075, 0.065, 1.0))
    _set_input(b_aw, "Roughness", 0.86)
    _set_input(b_aw, "Sheen Weight", 0.35)
    mats["awning"] = m_awning

    m_roof = bpy.data.materials.new("Mat_BuildingRoof")
    m_roof.use_nodes = True
    nt_rf = m_roof.node_tree
    b_rf = nt_rf.nodes.get("Principled BSDF")
    tc_rf = nt_rf.nodes.new("ShaderNodeTexCoord")
    brk_rf = nt_rf.nodes.new("ShaderNodeTexBrick")
    brk_rf.offset = 0.5
    _set_input(brk_rf, "Scale", 1.0)
    _set_input(brk_rf, "Brick Width", 3.8)
    _set_input(brk_rf, "Row Height", 1.45)
    _set_input(brk_rf, "Mortar Size", 0.035)
    _set_input(brk_rf, "Color1", (0.085, 0.088, 0.094, 1.0))
    _set_input(brk_rf, "Color2", (0.036, 0.038, 0.043, 1.0))
    _set_input(brk_rf, "Mortar", (0.014, 0.015, 0.018, 1.0))
    ns_rf = nt_rf.nodes.new("ShaderNodeTexNoise")
    _set_input(ns_rf, "Scale", 0.38)
    _set_input(ns_rf, "Detail", 8.0)
    _set_input(ns_rf, "Distortion", 0.85)
    nt_rf.links.new(tc_rf.outputs["Object"], brk_rf.inputs["Vector"])
    nt_rf.links.new(tc_rf.outputs["Object"], ns_rf.inputs["Vector"])
    rmp_rf = nt_rf.nodes.new("ShaderNodeValToRGB")
    rmp_rf.color_ramp.elements[0].position = 0.22
    rmp_rf.color_ramp.elements[0].color = (0.022, 0.023, 0.026, 1.0)
    rmp_rf.color_ramp.elements[1].position = 0.80
    rmp_rf.color_ramp.elements[1].color = (0.105, 0.100, 0.092, 1.0)
    nt_rf.links.new(ns_rf.outputs["Fac"], rmp_rf.inputs["Fac"])
    mix_rf = nt_rf.nodes.new("ShaderNodeMix")
    mix_rf.data_type = "RGBA"
    _set_input(mix_rf, "Factor", 0.52)
    nt_rf.links.new(brk_rf.outputs["Color"], mix_rf.inputs[6])
    nt_rf.links.new(rmp_rf.outputs["Color"], mix_rf.inputs[7])
    nt_rf.links.new(mix_rf.outputs[2], b_rf.inputs["Base Color"])
    ns_rf_grit = nt_rf.nodes.new("ShaderNodeTexNoise")
    _set_input(ns_rf_grit, "Scale", 56.0)
    _set_input(ns_rf_grit, "Detail", 10.0)
    nt_rf.links.new(tc_rf.outputs["Object"], ns_rf_grit.inputs["Vector"])
    bmp_rf = nt_rf.nodes.new("ShaderNodeBump")
    _set_input(bmp_rf, "Strength", 0.48)
    _set_input(bmp_rf, "Distance", 0.018)
    nt_rf.links.new(ns_rf_grit.outputs["Fac"], bmp_rf.inputs["Height"])
    nt_rf.links.new(bmp_rf.outputs["Normal"], b_rf.inputs["Normal"])
    _set_input(b_rf, "Roughness", 0.84 if not is_wet else 0.40)
    _set_input(b_rf, "Specular IOR Level", 0.26)
    mats["roof"] = m_roof

    m_coping = bpy.data.materials.new("Mat_ParapetCoping")
    m_coping.use_nodes = True
    nt_cp2 = m_coping.node_tree
    b_cop = nt_cp2.nodes.get("Principled BSDF")
    _set_input(b_cop, "Base Color", (0.135, 0.138, 0.142, 1.0))
    _set_input(b_cop, "Metallic", 0.42)
    _set_input(b_cop, "Roughness", 0.48)
    mats["parapet_coping"] = m_coping

    m_hvac = bpy.data.materials.new("Mat_RooftopHVAC")
    m_hvac.use_nodes = True
    nt_hv = m_hvac.node_tree
    b_hv = nt_hv.nodes.get("Principled BSDF")
    tc_hv = nt_hv.nodes.new("ShaderNodeTexCoord")
    wv_hv = nt_hv.nodes.new("ShaderNodeTexWave")
    wv_hv.wave_type = "BANDS"
    wv_hv.bands_direction = "Z"
    _set_input(wv_hv, "Scale", 16.0)
    nt_hv.links.new(tc_hv.outputs["Object"], wv_hv.inputs["Vector"])
    bmp_hv = nt_hv.nodes.new("ShaderNodeBump")
    _set_input(bmp_hv, "Strength", 0.34)
    _set_input(bmp_hv, "Distance", 0.012)
    nt_hv.links.new(wv_hv.outputs["Fac"], bmp_hv.inputs["Height"])
    nt_hv.links.new(bmp_hv.outputs["Normal"], b_hv.inputs["Normal"])
    _set_input(b_hv, "Base Color", (0.205, 0.215, 0.230, 1.0))
    _set_input(b_hv, "Metallic", 0.62)
    _set_input(b_hv, "Roughness", 0.42)
    mats["hvac"] = m_hvac

    m_solar = bpy.data.materials.new("Mat_SolarPV")
    m_solar.use_nodes = True
    b_sol = m_solar.node_tree.nodes.get("Principled BSDF")
    _set_input(b_sol, "Base Color", (0.016, 0.032, 0.075, 1.0))
    _set_input(b_sol, "Metallic", 0.45)
    _set_input(b_sol, "Roughness", 0.08)
    _set_input(b_sol, "Coat Weight", 1.0)
    _set_input(b_sol, "Coat Roughness", 0.02)
    mats["solar_pv"] = m_solar

    # 6. Botanical Street Trees (Fissured Bark + Subsurface-Transmitting Leaf Foliage)
    m_bark = bpy.data.materials.new("Mat_TreeBark")
    m_bark.use_nodes = True
    nt_bk = m_bark.node_tree
    b_bk = nt_bk.nodes.get("Principled BSDF")
    tc_bk = nt_bk.nodes.new("ShaderNodeTexCoord")
    mp_bk = nt_bk.nodes.new("ShaderNodeMapping")
    _set_input(mp_bk, "Scale", (7.5, 7.5, 0.85))
    ns_bk = nt_bk.nodes.new("ShaderNodeTexNoise")
    _set_input(ns_bk, "Scale", 6.0)
    _set_input(ns_bk, "Detail", 10.0)
    _set_input(ns_bk, "Roughness", 0.76)
    rmp_bk = nt_bk.nodes.new("ShaderNodeValToRGB")
    rmp_bk.color_ramp.elements[0].position = 0.2
    rmp_bk.color_ramp.elements[0].color = (0.055, 0.040, 0.028, 1.0)
    rmp_bk.color_ramp.elements[1].position = 0.8
    rmp_bk.color_ramp.elements[1].color = (0.145, 0.108, 0.075, 1.0)
    bmp_bk = nt_bk.nodes.new("ShaderNodeBump")
    _set_input(bmp_bk, "Strength", 0.68)
    _set_input(bmp_bk, "Distance", 0.024)
    nt_bk.links.new(tc_bk.outputs["Object"], mp_bk.inputs["Vector"])
    nt_bk.links.new(mp_bk.outputs["Vector"], ns_bk.inputs["Vector"])
    nt_bk.links.new(ns_bk.outputs["Fac"], rmp_bk.inputs["Fac"])
    nt_bk.links.new(rmp_bk.outputs["Color"], b_bk.inputs["Base Color"])
    nt_bk.links.new(ns_bk.outputs["Fac"], bmp_bk.inputs["Height"])
    nt_bk.links.new(bmp_bk.outputs["Normal"], b_bk.inputs["Normal"])
    _set_input(b_bk, "Roughness", 0.92)
    mats["bark"] = m_bark

    m_leaf = bpy.data.materials.new("Mat_TreeFoliage")
    m_leaf.use_nodes = True
    nt_l = m_leaf.node_tree
    b_lf = nt_l.nodes.get("Principled BSDF")
    tc_l = nt_l.nodes.new("ShaderNodeTexCoord")
    obj_info_l = nt_l.nodes.new("ShaderNodeObjectInfo")
    vor_l = nt_l.nodes.new("ShaderNodeTexVoronoi")
    _set_input(vor_l, "Scale", 34.0)
    _set_input(vor_l, "Randomness", 0.96)
    ns_l = nt_l.nodes.new("ShaderNodeTexNoise")
    _set_input(ns_l, "Scale", 8.5)
    _set_input(ns_l, "Detail", 8.0)
    _set_input(ns_l, "Roughness", 0.72)
    nt_l.links.new(tc_l.outputs["Object"], vor_l.inputs["Vector"])
    nt_l.links.new(tc_l.outputs["Object"], ns_l.inputs["Vector"])

    leaf_mix = nt_l.nodes.new("ShaderNodeMath")
    leaf_mix.operation = "MULTIPLY_ADD"
    leaf_mix.inputs[1].default_value = 0.58
    nt_l.links.new(ns_l.outputs["Fac"], leaf_mix.inputs[0])
    mul_rand = nt_l.nodes.new("ShaderNodeMath")
    mul_rand.operation = "MULTIPLY"
    mul_rand.inputs[1].default_value = 0.42
    nt_l.links.new(obj_info_l.outputs["Random"], mul_rand.inputs[0])
    nt_l.links.new(mul_rand.outputs["Value"], leaf_mix.inputs[2])

    ramp_l = nt_l.nodes.new("ShaderNodeValToRGB")
    ramp_l.color_ramp.elements[0].position = 0.14
    ramp_l.color_ramp.elements[0].color = (0.018, 0.062, 0.016, 1.0)
    mid_lf = ramp_l.color_ramp.elements.new(0.52)
    mid_lf.color = (0.056, 0.142, 0.028, 1.0)
    ramp_l.color_ramp.elements[2].position = 0.86
    ramp_l.color_ramp.elements[2].color = (0.145, 0.210, 0.036, 1.0)
    nt_l.links.new(leaf_mix.outputs["Value"], ramp_l.inputs["Fac"])
    nt_l.links.new(ramp_l.outputs["Color"], b_lf.inputs["Base Color"])

    bmp_l = nt_l.nodes.new("ShaderNodeBump")
    _set_input(bmp_l, "Strength", 0.52)
    _set_input(bmp_l, "Distance", 0.018)
    nt_l.links.new(vor_l.outputs["Distance"], bmp_l.inputs["Height"])
    nt_l.links.new(bmp_l.outputs["Normal"], b_lf.inputs["Normal"])
    _set_input(b_lf, "Roughness", 0.58 if not is_wet else 0.34)
    _set_input(b_lf, "Specular IOR Level", 0.28)
    _set_input(b_lf, "Subsurface Weight", 0.42)
    _set_input(b_lf, "Subsurface Scale", 0.055)
    _set_input(b_lf, "Subsurface Radius", (0.82, 1.0, 0.28))
    _set_input(b_lf, "Sheen Weight", 0.22)
    mats["foliage"] = m_leaf

    # Warm Teak Park Bench Slats
    m_bench_wood = bpy.data.materials.new("Mat_ParkBenchTeak")
    m_bench_wood.use_nodes = True
    b_bw = m_bench_wood.node_tree.nodes.get("Principled BSDF")
    _set_input(b_bw, "Base Color", (0.28, 0.14, 0.06, 1.0))
    _set_input(b_bw, "Roughness", 0.64)
    _set_input(b_bw, "Specular IOR Level", 0.30)
    mats["bench_wood"] = m_bench_wood

    m_pole = bpy.data.materials.new("Mat_DarkSteel")
    m_pole.use_nodes = True
    b_pl = m_pole.node_tree.nodes.get("Principled BSDF")
    _set_input(b_pl, "Base Color", (0.075, 0.082, 0.092, 1.0))
    _set_input(b_pl, "Metallic", 0.86)
    _set_input(b_pl, "Roughness", 0.30)
    mats["dark_steel"] = m_pole

    m_hydrant = bpy.data.materials.new("Mat_FireHydrantRed")
    m_hydrant.use_nodes = True
    b_hy = m_hydrant.node_tree.nodes.get("Principled BSDF")
    _set_input(b_hy, "Base Color", (0.58, 0.045, 0.032, 1.0))
    _set_input(b_hy, "Metallic", 0.18)
    _set_input(b_hy, "Roughness", 0.32)
    _set_input(b_hy, "Coat Weight", 0.75)
    mats["hydrant_red"] = m_hydrant

    m_lamp_led = bpy.data.materials.new("Mat_StreetlampLED")
    m_lamp_led.use_nodes = True
    b_ll = m_lamp_led.node_tree.nodes.get("Principled BSDF")
    _set_input(b_ll, "Base Color", (1.0, 0.90, 0.72, 1.0))
    _set_input(b_ll, "Emission Color", (1.0, 0.84, 0.56, 1.0))
    _set_input(b_ll, "Emission Strength", 22.0 if is_dusk else 8.5)
    mats["lamp_led"] = m_lamp_led

    # 7. Dual-Layer Metallic Flake Automotive Clearcoat Paint + Refractive Glass + Interior Cabin
    m_car_paint = bpy.data.materials.new("Mat_AutomotiveClearcoat")
    m_car_paint.use_nodes = True
    nt_cp = m_car_paint.node_tree
    b_cp = nt_cp.nodes.get("Principled BSDF")
    oi_cp = nt_cp.nodes.new("ShaderNodeObjectInfo")
    tc_cp = nt_cp.nodes.new("ShaderNodeTexCoord")
    vor_flk = nt_cp.nodes.new("ShaderNodeTexVoronoi")
    _set_input(vor_flk, "Scale", 560.0)
    _set_input(vor_flk, "Randomness", 1.0)
    nt_cp.links.new(tc_cp.outputs["Object"], vor_flk.inputs["Vector"])
    bmp_flk = nt_cp.nodes.new("ShaderNodeBump")
    _set_input(bmp_flk, "Strength", 0.042)
    _set_input(bmp_flk, "Distance", 0.002)
    nt_cp.links.new(vor_flk.outputs["Distance"], bmp_flk.inputs["Height"])
    nt_cp.links.new(bmp_flk.outputs["Normal"], b_cp.inputs["Normal"])
    nt_cp.links.new(oi_cp.outputs["Color"], b_cp.inputs["Base Color"])
    _set_input(b_cp, "Metallic", 0.72)
    _set_input(b_cp, "Roughness", 0.20)
    _set_input(b_cp, "Specular IOR Level", 0.55)
    _set_input(b_cp, "Coat Weight", 0.88)
    _set_input(b_cp, "Coat Roughness", 0.018)
    _set_input(b_cp, "Coat IOR", 1.52)
    mats["car_paint"] = m_car_paint

    # Refractive/Reflective Dark Smoked Automotive Windshield & Side Safety Glass
    m_glass = bpy.data.materials.new("Mat_AutomotiveGlass")
    m_glass.use_nodes = True
    b_gl = m_glass.node_tree.nodes.get("Principled BSDF")
    _set_input(b_gl, "Base Color", (0.008, 0.014, 0.022, 1.0))
    _set_input(b_gl, "Metallic", 0.10)
    _set_input(b_gl, "Roughness", 0.012)
    _set_input(b_gl, "Specular IOR Level", 0.64)
    _set_input(b_gl, "IOR", 1.52)
    _set_input(b_gl, "Transmission Weight", 0.0)
    _set_input(b_gl, "Coat Weight", 0.90)
    _set_input(b_gl, "Coat Roughness", 0.006)
    mats["cabin_glass"] = m_glass

    # Interior Automotive Cabin Upholstery (Deep Charcoal Dashboard + Seats visible subtly through glass)
    m_interior = bpy.data.materials.new("Mat_CabinInterior")
    m_interior.use_nodes = True
    b_in = m_interior.node_tree.nodes.get("Principled BSDF")
    _set_input(b_in, "Base Color", (0.018, 0.020, 0.024, 1.0))
    _set_input(b_in, "Roughness", 0.78)
    mats["cabin_interior"] = m_interior

    m_trim = bpy.data.materials.new("Mat_AutomotiveTrim")
    m_trim.use_nodes = True
    b_tr = m_trim.node_tree.nodes.get("Principled BSDF")
    _set_input(b_tr, "Base Color", (0.024, 0.026, 0.030, 1.0))
    _set_input(b_tr, "Metallic", 0.30)
    _set_input(b_tr, "Roughness", 0.36)
    mats["car_trim"] = m_trim

    m_tire = bpy.data.materials.new("Mat_TireRubber")
    m_tire.use_nodes = True
    nt_ti = m_tire.node_tree
    b_ti = nt_ti.nodes.get("Principled BSDF")
    tc_ti = nt_ti.nodes.new("ShaderNodeTexCoord")
    ns_ti = nt_ti.nodes.new("ShaderNodeTexNoise")
    _set_input(ns_ti, "Scale", 85.0)
    _set_input(ns_ti, "Detail", 6.0)
    nt_ti.links.new(tc_ti.outputs["Object"], ns_ti.inputs["Vector"])
    bmp_ti = nt_ti.nodes.new("ShaderNodeBump")
    _set_input(bmp_ti, "Strength", 0.22)
    _set_input(bmp_ti, "Distance", 0.004)
    nt_ti.links.new(ns_ti.outputs["Fac"], bmp_ti.inputs["Height"])
    nt_ti.links.new(bmp_ti.outputs["Normal"], b_ti.inputs["Normal"])
    _set_input(b_ti, "Base Color", (0.022, 0.023, 0.026, 1.0))
    _set_input(b_ti, "Roughness", 0.78)
    _set_input(b_ti, "Specular IOR Level", 0.18)
    mats["tire"] = m_tire

    m_rim = bpy.data.materials.new("Mat_AlloyRim")
    m_rim.use_nodes = True
    b_rm = m_rim.node_tree.nodes.get("Principled BSDF")
    _set_input(b_rm, "Base Color", (0.72, 0.74, 0.78, 1.0))
    _set_input(b_rm, "Metallic", 0.94)
    _set_input(b_rm, "Roughness", 0.16)
    mats["rim"] = m_rim

    m_rotor = bpy.data.materials.new("Mat_BrakeRotor")
    m_rotor.use_nodes = True
    b_rt = m_rotor.node_tree.nodes.get("Principled BSDF")
    _set_input(b_rt, "Base Color", (0.34, 0.35, 0.37, 1.0))
    _set_input(b_rt, "Metallic", 0.88)
    _set_input(b_rt, "Roughness", 0.34)
    mats["brake_rotor"] = m_rotor

    m_head = bpy.data.materials.new("Mat_HeadlightLED")
    m_head.use_nodes = True
    b_hd = m_head.node_tree.nodes.get("Principled BSDF")
    _set_input(b_hd, "Base Color", (0.96, 0.99, 1.0, 1.0))
    _set_input(b_hd, "Emission Color", (0.94, 0.98, 1.0, 1.0))
    _set_input(b_hd, "Emission Strength", 28.0 if is_dusk else 18.0)
    mats["headlight"] = m_head

    # Dynamic Rear Ruby Brake Light (distinct cruising tail strip + blazing flare on braking!)
    m_brake = bpy.data.materials.new("Mat_DynamicBrakeLight")
    m_brake.use_nodes = True
    nt_br = m_brake.node_tree
    b_br = nt_br.nodes.get("Principled BSDF")
    _set_input(b_br, "Base Color", (0.42, 0.010, 0.012, 1.0))
    _set_input(b_br, "Roughness", 0.08)
    _set_input(b_br, "Coat Weight", 1.0)
    _set_input(b_br, "Emission Color", (1.0, 0.018, 0.008, 1.0))
    oi_br = nt_br.nodes.new("ShaderNodeObjectInfo")
    sep_br = nt_br.nodes.new("ShaderNodeSeparateColor")
    mul_br = nt_br.nodes.new("ShaderNodeMath")
    mul_br.operation = "MULTIPLY_ADD"
    mul_br.inputs[1].default_value = 44.0
    mul_br.inputs[2].default_value = 6.5 if is_dusk else 2.4
    nt_br.links.new(oi_br.outputs["Color"], sep_br.inputs["Color"])
    nt_br.links.new(sep_br.outputs["Red"], mul_br.inputs[0])
    nt_br.links.new(mul_br.outputs["Value"], b_br.inputs["Emission Strength"])
    mats["brake_light"] = m_brake

    m_blink = bpy.data.materials.new("Mat_DynamicTurnBlinker")
    m_blink.use_nodes = True
    nt_bl = m_blink.node_tree
    b_bl = nt_bl.nodes.get("Principled BSDF")
    _set_input(b_bl, "Base Color", (0.55, 0.22, 0.01, 1.0))
    _set_input(b_bl, "Roughness", 0.12)
    _set_input(b_bl, "Emission Color", (1.0, 0.42, 0.008, 1.0))
    oi_bl = nt_bl.nodes.new("ShaderNodeObjectInfo")
    sep_bl = nt_bl.nodes.new("ShaderNodeSeparateColor")
    mul_bl = nt_bl.nodes.new("ShaderNodeMath")
    mul_bl.operation = "MULTIPLY"
    mul_bl.inputs[1].default_value = 38.0
    nt_bl.links.new(oi_bl.outputs["Color"], sep_bl.inputs["Color"])
    nt_bl.links.new(sep_bl.outputs["Red"], mul_bl.inputs[0])
    nt_bl.links.new(mul_bl.outputs["Value"], b_bl.inputs["Emission Strength"])
    mats["turn_blinker"] = m_blink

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
        mul_em.inputs[1].default_value = 36.0
        mul_em.inputs[2].default_value = 0.8
        nt_em.links.new(oi_em.outputs["Color"], sep_em.inputs["Color"])
        nt_em.links.new(sep_em.outputs["Red"], mul_em.inputs[0])
        nt_em.links.new(mul_em.outputs["Value"], b_em.inputs["Emission Strength"])
        mats[key_em] = m_em

    # Sleek Dark Tinted Optical LiDAR Glass Puck + Dark Anodized Base Ring (zero bright white roof tiles!)
    m_av_ring = bpy.data.materials.new("Mat_AV_LiDAR_Optic")
    m_av_ring.use_nodes = True
    b_avr = m_av_ring.node_tree.nodes.get("Principled BSDF")
    _set_input(b_avr, "Base Color", (0.008, 0.016, 0.026, 1.0))
    _set_input(b_avr, "Metallic", 0.38)
    _set_input(b_avr, "Roughness", 0.018)
    _set_input(b_avr, "Specular IOR Level", 0.62)
    _set_input(b_avr, "Coat Weight", 1.0)
    _set_input(b_avr, "Coat Roughness", 0.008)
    _set_input(b_avr, "Emission Color", (0.04, 0.42, 0.62, 1.0))
    _set_input(b_avr, "Emission Strength", 0.35)
    mats["av_ring"] = m_av_ring

    m_av_pod_housing = bpy.data.materials.new("Mat_AV_Pod_Fairing")
    m_av_pod_housing.use_nodes = True
    b_avp = m_av_pod_housing.node_tree.nodes.get("Principled BSDF")
    _set_input(b_avp, "Base Color", (0.048, 0.052, 0.060, 1.0))
    _set_input(b_avp, "Metallic", 0.78)
    _set_input(b_avp, "Roughness", 0.24)
    _set_input(b_avp, "Coat Weight", 0.85)
    _set_input(b_avp, "Coat Roughness", 0.025)
    mats["av_pod_fairing"] = m_av_pod_housing

    m_emerg_stripe = bpy.data.materials.new("Mat_EmergStripe")
    m_emerg_stripe.use_nodes = True
    b_es = m_emerg_stripe.node_tree.nodes.get("Principled BSDF")
    _set_input(b_es, "Base Color", (0.82, 0.04, 0.03, 1.0))
    _set_input(b_es, "Roughness", 0.22)
    _set_input(b_es, "Coat Weight", 0.8)
    mats["emerg_stripe"] = m_emerg_stripe

    # 8. Pedestrian Apparel + Safety Cone + Translucent DBN Arcs
    m_ped_cloth = bpy.data.materials.new("Mat_PedestrianApparel")
    m_ped_cloth.use_nodes = True
    nt_pc = m_ped_cloth.node_tree
    b_pc = nt_pc.nodes.get("Principled BSDF")
    oi_pc = nt_pc.nodes.new("ShaderNodeObjectInfo")
    nt_pc.links.new(oi_pc.outputs["Color"], b_pc.inputs["Base Color"])
    _set_input(b_pc, "Roughness", 0.80)
    _set_input(b_pc, "Sheen Weight", 0.28)
    mats["ped_cloth"] = m_ped_cloth

    m_ped_pants = bpy.data.materials.new("Mat_PedestrianTrousers")
    m_ped_pants.use_nodes = True
    b_pp = m_ped_pants.node_tree.nodes.get("Principled BSDF")
    _set_input(b_pp, "Base Color", (0.08, 0.10, 0.14, 1.0))
    _set_input(b_pp, "Roughness", 0.84)
    mats["ped_pants"] = m_ped_pants

    m_ped_skin = bpy.data.materials.new("Mat_PedestrianSkin")
    m_ped_skin.use_nodes = True
    b_ps = m_ped_skin.node_tree.nodes.get("Principled BSDF")
    _set_input(b_ps, "Base Color", (0.50, 0.33, 0.24, 1.0))
    _set_input(b_ps, "Roughness", 0.58)
    _set_input(b_ps, "Subsurface Weight", 0.25)
    mats["ped_skin"] = m_ped_skin

    m_ped_pack = bpy.data.materials.new("Mat_PedestrianBackpack")
    m_ped_pack.use_nodes = True
    b_pk = m_ped_pack.node_tree.nodes.get("Principled BSDF")
    _set_input(b_pk, "Base Color", (0.045, 0.055, 0.075, 1.0))
    _set_input(b_pk, "Roughness", 0.72)
    _set_input(b_pk, "Sheen Weight", 0.22)
    mats["ped_backpack"] = m_ped_pack

    m_ped_hair = bpy.data.materials.new("Mat_PedestrianHair")
    m_ped_hair.use_nodes = True
    b_ph = m_ped_hair.node_tree.nodes.get("Principled BSDF")
    _set_input(b_ph, "Base Color", (0.032, 0.024, 0.018, 1.0))
    _set_input(b_ph, "Roughness", 0.56)
    mats["ped_hair"] = m_ped_hair

    m_ped_shoe = bpy.data.materials.new("Mat_PedestrianShoe")
    m_ped_shoe.use_nodes = True
    b_sh = m_ped_shoe.node_tree.nodes.get("Principled BSDF")
    _set_input(b_sh, "Base Color", (0.025, 0.026, 0.030, 1.0))
    _set_input(b_sh, "Roughness", 0.45)
    mats["ped_shoe"] = m_ped_shoe

    m_cone = bpy.data.materials.new("Mat_SafetyCone")
    m_cone.use_nodes = True
    b_cn = m_cone.node_tree.nodes.get("Principled BSDF")
    _set_input(b_cn, "Base Color", (0.92, 0.22, 0.02, 1.0))
    _set_input(b_cn, "Roughness", 0.38)
    mats["cone"] = m_cone

    # Sleek Translucent Holographic Fresnel-Glowing DBN Precedence Arc Shader
    # ObjectInfo.Color = semantic RGB (electric cyan / warm coral-gold / ice-blue); Alpha = omega weight in [0.15..1.0]
    m_dbn = bpy.data.materials.new("Mat_DBN_CausalArc")
    m_dbn.use_nodes = True
    nt_db = m_dbn.node_tree
    nt_db.nodes.clear()
    out_db = nt_db.nodes.new("ShaderNodeOutputMaterial")
    oi_db = nt_db.nodes.new("ShaderNodeObjectInfo")
    lw_db = nt_db.nodes.new("ShaderNodeLayerWeight")
    _set_input(lw_db, "Blend", 0.38)
    tr_db = nt_db.nodes.new("ShaderNodeBsdfTransparent")
    em_db = nt_db.nodes.new("ShaderNodeEmission")
    mix_db = nt_db.nodes.new("ShaderNodeMixShader")

    # Emission strength scales smoothly with omega (ObjectInfo.Alpha) while preserving rich AgX neon chroma!
    em_str = nt_db.nodes.new("ShaderNodeMath")
    em_str.operation = "MULTIPLY_ADD"
    em_str.inputs[1].default_value = 3.0
    em_str.inputs[2].default_value = 1.3
    nt_db.links.new(oi_db.outputs["Alpha"], em_str.inputs[0])
    nt_db.links.new(oi_db.outputs["Color"], em_db.inputs["Color"])
    nt_db.links.new(em_str.outputs["Value"], em_db.inputs["Strength"])

    # Translucent core + crisp glowing holographic silhouette edges, modulated by omega
    edge_boost = nt_db.nodes.new("ShaderNodeMath")
    edge_boost.operation = "MULTIPLY_ADD"
    edge_boost.inputs[1].default_value = 0.55
    edge_boost.inputs[2].default_value = 0.36
    nt_db.links.new(lw_db.outputs["Facing"], edge_boost.inputs[0])

    opac_mul = nt_db.nodes.new("ShaderNodeMath")
    opac_mul.operation = "MULTIPLY"
    opac_mul.use_clamp = True
    nt_db.links.new(edge_boost.outputs["Value"], opac_mul.inputs[0])
    nt_db.links.new(oi_db.outputs["Alpha"], opac_mul.inputs[1])

    nt_db.links.new(opac_mul.outputs["Value"], mix_db.inputs["Fac"])
    nt_db.links.new(tr_db.outputs["BSDF"], mix_db.inputs[1])
    nt_db.links.new(em_db.outputs["Emission"], mix_db.inputs[2])
    nt_db.links.new(mix_db.outputs["Shader"], out_db.inputs["Surface"])
    mats["dbn_arc"] = m_dbn

    return mats


def _setup_world_sky_and_sun(bpy: Any, scene: Any, time_of_day: str, *, is_wet: bool) -> None:
    """Configure physical Nishita atmospheric sky + golden-hour raking directional sun + mist depth."""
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
    sky.sun_disc = False

    if time_of_day == "crisp_daylight":
        elev_deg = 46.0
        azim_deg = 152.0
        sky_strength = 0.52 if not is_wet else 0.38
        sun_energy = 5.0 if not is_wet else 3.2
        sun_col = (1.0, 0.97, 0.92)
        sky.dust_density = 0.85
    elif time_of_day == "dusk_twilight":
        elev_deg = 7.5
        azim_deg = 246.0
        sky_strength = 0.30
        sun_energy = 2.0
        sun_col = (1.0, 0.60, 0.32)
        sky.dust_density = 1.55
    else:  # golden_afternoon — warm low-angle golden hour (21 deg) raking down streets + luminous sky fill!
        elev_deg = 21.0
        azim_deg = 198.0
        sky_strength = 0.54 if not is_wet else 0.40
        sun_energy = 5.4 if not is_wet else 3.2
        sun_col = (1.0, 0.84, 0.62)
        sky.dust_density = 1.25

    sky.sun_elevation = math.radians(elev_deg)
    sky.sun_rotation = math.radians(azim_deg)
    sky.air_density = 1.12
    sky.ozone_density = 1.35
    _set_input(bg, "Strength", sky_strength)

    links.new(sky.outputs["Color"], bg.inputs["Color"])
    links.new(bg.outputs["Background"], out_w.inputs["Surface"])

    # Configure physical atmospheric Mist Pass depth range for aerial perspective
    if hasattr(world, "mist_settings"):
        world.mist_settings.start = 82.0
        world.mist_settings.depth = 420.0
        world.mist_settings.falloff = "QUADRATIC"

    sun_data = bpy.data.lights.new(name="SunKeyLight", type="SUN")
    sun_data.energy = sun_energy
    sun_data.color = sun_col
    # Physical solar angular diameter (~0.65 deg) for crisp architectural & pedestrian contact shadows!
    sun_data.angle = math.radians(0.65 if not is_wet else 1.55)
    sun_obj = bpy.data.objects.new(name="SunKeyLight", object_data=sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.location = (0.0, 0.0, 100.0)
    sun_obj.rotation_euler = (math.radians(90.0 - elev_deg), 0.0, -math.radians(azim_deg))


def _setup_compositor(bpy: Any, scene: Any, *, time_of_day: str = "golden_afternoon") -> None:
    """Configure subtle atmospheric aerial perspective (Mist pass) + cinema optical bloom (FOG_GLOW)."""
    scene.use_nodes = True
    nt = scene.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    rl = nodes.new("CompositorNodeRLayers")
    img_socket = rl.outputs["Image"]

    # Delicate zero-noise atmospheric haze over distant skyline buildings via Cycles Mist pass
    if "Mist" in rl.outputs:
        mist_scale = nodes.new("CompositorNodeMath")
        mist_scale.operation = "MULTIPLY"
        if time_of_day == "dusk_twilight":
            mist_scale.inputs[1].default_value = 0.16
            haze_rgba = (0.18, 0.22, 0.34, 1.0)
        elif time_of_day == "crisp_daylight":
            mist_scale.inputs[1].default_value = 0.09
            haze_rgba = (0.64, 0.74, 0.88, 1.0)
        else:
            mist_scale.inputs[1].default_value = 0.12
            haze_rgba = (0.78, 0.68, 0.56, 1.0)

        mist_mix = nodes.new("CompositorNodeMixRGB")
        mist_mix.blend_type = "MIX"
        mist_mix.inputs[2].default_value = haze_rgba
        links.new(rl.outputs["Mist"], mist_scale.inputs[0])
        links.new(mist_scale.outputs["Value"], mist_mix.inputs["Fac"])
        links.new(img_socket, mist_mix.inputs[1])
        img_socket = mist_mix.outputs["Image"]

    glare = nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    if hasattr(glare, "quality"):
        glare.quality = "HIGH"
    _set_input(glare, "Threshold", 2.0)
    _set_input(glare, "Smoothness", 0.28)
    _set_input(glare, "Strength", 0.22)
    _set_input(glare, "Size", 0.45)

    comp = nodes.new("CompositorNodeComposite")
    links.new(img_socket, glare.inputs["Image"])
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
        vis_vals.extend([1.0, 0.0])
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
# Continuous 2D SDF Marching-Squares Urban Blocks, Rounded Curbs, & Streetscape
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


def _separable_box_blur_2d(arr: Any, radius_cells: int, passes: int = 2) -> Any:
    """Fast pure-NumPy separable box-blur approximation to Gaussian smoothing."""
    import numpy as np

    if radius_cells < 1:
        return arr
    out = arr.astype(np.float32, copy=True)
    w = 2 * radius_cells + 1
    inv_w = 1.0 / float(w)
    for _ in range(passes):
        pad_y = np.pad(out, ((radius_cells, radius_cells), (0, 0)), mode="edge")
        csum_y = np.cumsum(pad_y, axis=0, dtype=np.float32)
        out = (csum_y[w - 1 :, :] - np.vstack([np.zeros((1, out.shape[1]), dtype=np.float32), csum_y[: -w, :]])) * inv_w

        pad_x = np.pad(out, ((0, 0), (radius_cells, radius_cells)), mode="edge")
        csum_x = np.cumsum(pad_x, axis=1, dtype=np.float32)
        out = (csum_x[:, w - 1 :] - np.hstack([np.zeros((out.shape[0], 1), dtype=np.float32), csum_x[:, : -w]])) * inv_w
    return out


def _extract_closed_contours_marching_squares(
    field: Any,
    xs_grid: Any,
    ys_grid: Any,
    level: float,
) -> list[list[tuple[float, float]]]:
    """Extract and stitch closed 2D iso-contour loops from ``field >= level`` via marching squares."""
    import numpy as np

    ny, nx = field.shape
    b = (field >= level).astype(np.uint8)
    code = (b[:-1, :-1] << 3) | (b[:-1, 1:] << 2) | (b[1:, 1:] << 1) | b[1:, :-1]
    active_ij = np.argwhere((code > 0) & (code < 15))
    if active_ij.size == 0:
        return []

    dx = float(xs_grid[1] - xs_grid[0])
    dy = float(ys_grid[1] - ys_grid[0])
    x0 = float(xs_grid[0])
    y0 = float(ys_grid[0])

    def _edge_pt(i: int, j: int, edge_id: int) -> tuple[int, int, float, float]:
        # Unique grid-edge integer key + linear-interpolated (x, y)
        if edge_id == 0:  # bottom: (i,j) - (i,j+1)
            v0, v1 = float(field[i, j]), float(field[i, j + 1])
            t = 0.5 if abs(v1 - v0) < 1e-6 else max(0.05, min(0.95, (level - v0) / (v1 - v0)))
            return (2 * i, 2 * j + 1, x0 + (j + t) * dx, y0 + i * dy)
        if edge_id == 1:  # right: (i,j+1) - (i+1,j+1)
            v0, v1 = float(field[i, j + 1]), float(field[i + 1, j + 1])
            t = 0.5 if abs(v1 - v0) < 1e-6 else max(0.05, min(0.95, (level - v0) / (v1 - v0)))
            return (2 * i + 1, 2 * (j + 1), x0 + (j + 1) * dx, y0 + (i + t) * dy)
        if edge_id == 2:  # top: (i+1,j) - (i+1,j+1)
            v0, v1 = float(field[i + 1, j]), float(field[i + 1, j + 1])
            t = 0.5 if abs(v1 - v0) < 1e-6 else max(0.05, min(0.95, (level - v0) / (v1 - v0)))
            return (2 * (i + 1), 2 * j + 1, x0 + (j + t) * dx, y0 + (i + 1) * dy)
        # left: (i,j) - (i+1,j)
        v0, v1 = float(field[i, j]), float(field[i + 1, j])
        t = 0.5 if abs(v1 - v0) < 1e-6 else max(0.05, min(0.95, (level - v0) / (v1 - v0)))
        return (2 * i + 1, 2 * j, x0 + j * dx, y0 + (i + t) * dy)

    # Directed segment table keeping field >= level on the LEFT (CCW around solid islands)
    ms_table: dict[int, tuple[tuple[int, int], ...]] = {
        1: ((3, 2),),
        2: ((2, 1),),
        3: ((3, 1),),
        4: ((1, 0),),
        5: ((3, 0), (1, 2)),
        6: ((2, 0),),
        7: ((3, 0),),
        8: ((0, 3),),
        9: ((0, 2),),
        10: ((0, 1), (2, 3)),
        11: ((0, 1),),
        12: ((1, 3),),
        13: ((1, 2),),
        14: ((2, 3),),
    }

    next_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    coord_map: dict[tuple[int, int], tuple[float, float]] = {}

    for row in active_ij:
        i_c, j_c = int(row[0]), int(row[1])
        c_val = int(code[i_c, j_c])
        for e_start, e_end in ms_table.get(c_val, ()):
            ks0, ks1, sx, sy = _edge_pt(i_c, j_c, e_start)
            ke0, ke1, ex, ey = _edge_pt(i_c, j_c, e_end)
            k_s = (ks0, ks1)
            k_e = (ke0, ke1)
            coord_map[k_s] = (sx, sy)
            coord_map[k_e] = (ex, ey)
            next_map.setdefault(k_s, []).append(k_e)

    loops: list[list[tuple[float, float]]] = []
    while next_map:
        start_k = next(iter(next_map))
        cur_k = start_k
        ring: list[tuple[float, float]] = []
        guard = 0
        while guard < nx * ny + 16:
            guard += 1
            ring.append(coord_map[cur_k])
            outs = next_map.get(cur_k)
            if not outs:
                break
            nxt_k = outs.pop()
            if not outs:
                del next_map[cur_k]
            if nxt_k == start_k:
                break
            cur_k = nxt_k
        if len(ring) >= 8:
            # Taubin non-shrinking smoothing + light decimation for crisp smooth rounded curbs
            pts = ring
            for _ in range(3):
                m = len(pts)
                p1 = [
                    (
                        pts[k][0] + 0.45 * (0.5 * (pts[(k - 1) % m][0] + pts[(k + 1) % m][0]) - pts[k][0]),
                        pts[k][1] + 0.45 * (0.5 * (pts[(k - 1) % m][1] + pts[(k + 1) % m][1]) - pts[k][1]),
                    )
                    for k in range(m)
                ]
                pts = [
                    (
                        p1[k][0] - 0.47 * (0.5 * (p1[(k - 1) % m][0] + p1[(k + 1) % m][0]) - p1[k][0]),
                        p1[k][1] - 0.47 * (0.5 * (p1[(k - 1) % m][1] + p1[(k + 1) % m][1]) - p1[k][1]),
                    )
                    for k in range(m)
                ]
            decim: list[tuple[float, float]] = [pts[0]]
            for p in pts[1:]:
                if math.hypot(p[0] - decim[-1][0], p[1] - decim[-1][1]) >= 0.65:
                    decim.append(p)
            if len(decim) >= 4 and abs(_signed_area_2d(decim)) >= 6.0:
                loops.append(decim)

    return loops


def _build_continuous_urban_blocks(
    *,
    bpy: Any,
    lanes: Sequence[Mapping[str, Any]],
    internal_lanes: Sequence[Mapping[str, Any]],
    junctions: Sequence[Mapping[str, Any]],
    crosswalks: Sequence[Mapping[str, Any]],
    parks: Sequence[Mapping[str, Any]],
    origin_xy: tuple[float, float],
    col_city: Any,
    mats: Mapping[str, Any],
) -> None:
    """Build watertight, rounded-corner city blocks, continuous sidewalks, granite curbs, & ADA ramps."""
    import numpy as np
    from mathutils import Vector
    from mathutils.geometry import tessellate_polygon

    ox, oy = origin_xy
    half_ext = 265.0
    cell = 0.60
    xs = np.arange(-half_ext, half_ext + cell, cell, dtype=np.float32)
    ys = np.arange(-half_ext, half_ext + cell, cell, dtype=np.float32)
    nx, ny = int(xs.size), int(ys.size)
    road_mask = np.zeros((ny, nx), dtype=np.float32)

    # Seal outer border as road=1 so every interior urban block closes cleanly inside [-half_ext, +half_ext]
    road_mask[0, :] = 1.0
    road_mask[-1, :] = 1.0
    road_mask[:, 0] = 1.0
    road_mask[:, -1] = 1.0

    def _rasterize_polyline(pts_raw: Sequence[Sequence[float]], half_w: float) -> None:
        if len(pts_raw) < 2:
            return
        r_sq = half_w * half_w
        for idx in range(len(pts_raw) - 1):
            ax = float(pts_raw[idx][0]) - ox
            ay = float(pts_raw[idx][1]) - oy
            bx = float(pts_raw[idx + 1][0]) - ox
            by = float(pts_raw[idx + 1][1]) - oy
            if max(ax, bx) + half_w < -half_ext or min(ax, bx) - half_w > half_ext:
                continue
            if max(ay, by) + half_w < -half_ext or min(ay, by) - half_w > half_ext:
                continue
            j0 = max(1, int(math.floor((min(ax, bx) - half_w + half_ext) / cell)))
            j1 = min(nx - 2, int(math.ceil((max(ax, bx) + half_w + half_ext) / cell)))
            i0 = max(1, int(math.floor((min(ay, by) - half_w + half_ext) / cell)))
            i1 = min(ny - 2, int(math.ceil((max(ay, by) + half_w + half_ext) / cell)))
            if j1 < j0 or i1 < i0:
                continue
            gx = xs[j0 : j1 + 1][None, :]
            gy = ys[i0 : i1 + 1][:, None]
            vx, vy = bx - ax, by - ay
            l2 = vx * vx + vy * vy
            if l2 <= 1e-6:
                d2 = (gx - ax) ** 2 + (gy - ay) ** 2
            else:
                t = np.clip(((gx - ax) * vx + (gy - ay) * vy) / l2, 0.0, 1.0)
                d2 = (gx - (ax + t * vx)) ** 2 + (gy - (ay + t * vy)) ** 2
            sub = road_mask[i0 : i1 + 1, j0 : j1 + 1]
            sub[d2 <= r_sq] = 1.0

    for ln in lanes:
        _rasterize_polyline(ln.get("shape") or (), 0.5 * float(ln.get("width_m", 3.2)) + 0.14)
    for iln in internal_lanes:
        _rasterize_polyline(iln.get("shape") or (), 0.5 * float(iln.get("width_m", 3.2)) + 0.18)

    for junc in junctions:
        poly = junc.get("polygon") or ()
        if len(poly) < 3:
            continue
        loc_p = [(float(p[0]) - ox, float(p[1]) - oy) for p in poly]
        pxs = [p[0] for p in loc_p]
        pys = [p[1] for p in loc_p]
        if max(pxs) < -half_ext or min(pxs) > half_ext or max(pys) < -half_ext or min(pys) > half_ext:
            continue
        j0 = max(1, int(math.floor((min(pxs) - 0.5 + half_ext) / cell)))
        j1 = min(nx - 2, int(math.ceil((max(pxs) + 0.5 + half_ext) / cell)))
        i0 = max(1, int(math.floor((min(pys) - 0.5 + half_ext) / cell)))
        i1 = min(ny - 2, int(math.ceil((max(pys) + 0.5 + half_ext) / cell)))
        if j1 < j0 or i1 < i0:
            continue
        gx = xs[j0 : j1 + 1][None, :]
        gy = ys[i0 : i1 + 1][:, None]
        inside = np.zeros((i1 - i0 + 1, j1 - j0 + 1), dtype=bool)
        m_p = len(loc_p)
        k_prev = m_p - 1
        for k_cur in range(m_p):
            x_i, y_i = loc_p[k_cur]
            x_j, y_j = loc_p[k_prev]
            cond = ((y_i > gy) != (y_j > gy)) & (gx < (x_j - x_i) * (gy - y_i) / ((y_j - y_i) + 1e-12) + x_i)
            inside ^= cond
            k_prev = k_cur
        sub = road_mask[i0 : i1 + 1, j0 : j1 + 1]
        sub[inside] = 1.0

    # Fill tiny sub-2m internal junction crevices surrounded by asphalt before smoothing
    pocket_fill = _separable_box_blur_2d(road_mask, radius_cells=4, passes=1)
    road_mask[pocket_fill >= 0.84] = 1.0

    # Smooth road indicator slightly so meeting street edges form realistic rounded curb radii (~2.0 m)
    smooth_road = _separable_box_blur_2d(road_mask, radius_cells=2, passes=2)
    block_field = 1.0 - smooth_road
    outer_loops = [
        lp
        for lp in _extract_closed_contours_marching_squares(block_field, xs, ys, level=0.52)
        if abs(_signed_area_2d(lp)) >= 8.0
    ]
    if not outer_loops:
        return

    # Inner urban courtyard / lot boundary (~3.6 m inside sidewalk perimeter)
    deep_road = _separable_box_blur_2d(road_mask, radius_cells=7, passes=2)
    inner_plaza_field = 1.0 - deep_road
    inner_loops = _extract_closed_contours_marching_squares(inner_plaza_field, xs, ys, level=0.88)

    # Collect crosswalk curb-landing endpoints for recessed ADA curb ramps
    cw_landings: list[tuple[float, float, float]] = []
    for cw in crosswalks:
        c_pts = cw.get("shape") or ()
        if len(c_pts) >= 2:
            x0_c, y0_c = float(c_pts[0][0]) - ox, float(c_pts[0][1]) - oy
            x1_c, y1_c = float(c_pts[-1][0]) - ox, float(c_pts[-1][1]) - oy
            yaw_c = math.atan2(y1_c - y0_c, x1_c - x0_c)
            cw_landings.append((x0_c, y0_c, yaw_c))
            cw_landings.append((x1_c, y1_c, yaw_c + math.pi))

    def _curb_height_at(px: float, py: float) -> float:
        min_d = 999.0
        for lx, ly, _ in cw_landings:
            d = math.hypot(px - lx, py - ly)
            if d < min_d:
                min_d = d
        if min_d <= 1.25:
            return 0.022
        if min_d < 2.25:
            u = (min_d - 1.25) / 1.00
            return 0.022 + (0.152 - 0.022) * (u * u * (3.0 - 2.0 * u))
        return 0.152

    def _build_marching_level_surface(
        field_arr: np.ndarray,
        level: float,
        z_const: float | None = None,
    ) -> tuple[list[tuple[float, float, float]], list[Sequence[int]]]:
        """Build a 100% watertight, zero-gap contour-clipped marching-squares surface for field_arr >= level."""
        f00 = field_arr[:-1, :-1]
        f10 = field_arr[:-1, 1:]
        f11 = field_arr[1:, 1:]
        f01 = field_arr[1:, :-1]

        verts_out: list[tuple[float, float, float]] = []
        faces_out: list[Sequence[int]] = []
        v_map: dict[tuple[int, int], int] = {}

        def _get_grid_v(gi: int, gj: int) -> int:
            key = (gi, gj)
            idx = v_map.get(key)
            if idx is None:
                px_v = float(xs[gj])
                py_v = float(ys[gi])
                pz_v = z_const if z_const is not None else min(0.142, _curb_height_at(px_v, py_v) - 0.008)
                idx = len(verts_out)
                verts_out.append((px_v, py_v, pz_v))
                v_map[key] = idx
            return idx

        # 1. Fast path for interior cells wholly >= level
        full_mask = (f00 >= level) & (f10 >= level) & (f11 >= level) & (f01 >= level)
        fi_arr, fj_arr = np.nonzero(full_mask)
        for gi, gj in zip(fi_arr.tolist(), fj_arr.tolist(), strict=True):
            faces_out.append(
                (
                    _get_grid_v(gi, gj),
                    _get_grid_v(gi, gj + 1),
                    _get_grid_v(gi + 1, gj + 1),
                    _get_grid_v(gi + 1, gj),
                )
            )

        # 2. Exact contour-clipped polygons for boundary cells straddling level
        part_mask = (~full_mask) & ((f00 >= level) | (f10 >= level) | (f11 >= level) | (f01 >= level))
        pi_arr, pj_arr = np.nonzero(part_mask)
        for gi, gj in zip(pi_arr.tolist(), pj_arr.tolist(), strict=True):
            x0, x1 = float(xs[gj]), float(xs[gj + 1])
            y0, y1 = float(ys[gi]), float(ys[gi + 1])
            corners = (
                (x0, y0, float(f00[gi, gj]), gi, gj),
                (x1, y0, float(f10[gi, gj]), gi, gj + 1),
                (x1, y1, float(f11[gi, gj]), gi + 1, gj + 1),
                (x0, y1, float(f01[gi, gj]), gi + 1, gj),
            )
            poly_v_ids: list[int] = []
            for c_idx in range(4):
                ax_c, ay_c, va, gai, gaj = corners[c_idx]
                bx_c, by_c, vb, _, _ = corners[(c_idx + 1) % 4]
                if va >= level:
                    poly_v_ids.append(_get_grid_v(gai, gaj))
                if (va >= level) != (vb >= level):
                    t_c = max(0.0, min(1.0, (level - va) / ((vb - va) if abs(vb - va) > 1e-9 else 1e-9)))
                    ix_c = ax_c + t_c * (bx_c - ax_c)
                    iy_c = ay_c + t_c * (by_c - ay_c)
                    iz_c = z_const if z_const is not None else min(0.142, _curb_height_at(ix_c, iy_c) - 0.008)
                    vid_new = len(verts_out)
                    verts_out.append((ix_c, iy_c, iz_c))
                    poly_v_ids.append(vid_new)
            if len(poly_v_ids) >= 3:
                faces_out.append(tuple(poly_v_ids))

        return verts_out, faces_out

    # 1. Continuous 100% Watertight Sidewalk Deck across all city blocks (exact match to level=0.52 curb contour!)
    sw_verts, sw_faces = _build_marching_level_surface(block_field, level=0.52, z_const=None)
    if sw_faces:
        _create_mesh_object(bpy, "ContinuousSidewalkBlocks", sw_verts, sw_faces, col_city, mats["sidewalk"])

    # 2. Inner Urban Block Courtyard Stone Pavers (slightly raised +4mm inside sidewalk perimeter)
    pl_verts, pl_faces = _build_marching_level_surface(inner_plaza_field, level=0.88, z_const=0.146)
    if pl_faces:
        _create_mesh_object(bpy, "UrbanCourtyardPlazas", pl_verts, pl_faces, col_city, mats["urban_plaza"])

    # 3. Continuous 3D Rounded Granite Curb Ring wrapping every urban block & traffic island!
    curb_verts: list[tuple[float, float, float]] = []
    curb_faces: list[tuple[int, int, int, int]] = []
    curb_w = 0.28
    for lp in outer_loops:
        m = len(lp)
        in_lp = _inset_ccw_polygon_2d(lp, curb_w if _signed_area_2d(lp) > 0.0 else -curb_w)
        base = len(curb_verts)
        for k in range(m):
            ox_p, oy_p = lp[k]
            ix_p, iy_p = in_lp[k]
            zc = _curb_height_at(ox_p, oy_p)
            curb_verts.append((ox_p, oy_p, -0.015))
            curb_verts.append((ox_p, oy_p, zc))
            curb_verts.append((ix_p, iy_p, zc))
            curb_verts.append((ix_p, iy_p, zc - 0.02))
        is_ccw = _signed_area_2d(lp) > 0.0
        for k in range(m):
            kn = (k + 1) % m
            # Never close an open grid-boundary contour chain across a roadway!
            if math.hypot(lp[kn][0] - lp[k][0], lp[kn][1] - lp[k][1]) > 2.0:
                continue
            b0, t0, ti0, bi0 = base + 4 * k, base + 4 * k + 1, base + 4 * k + 2, base + 4 * k + 3
            b1, t1, ti1, bi1 = base + 4 * kn, base + 4 * kn + 1, base + 4 * kn + 2, base + 4 * kn + 3
            if is_ccw:
                curb_faces.append((b0, b1, t1, t0))
                curb_faces.append((t0, t1, ti1, ti0))
                curb_faces.append((ti0, ti1, bi1, bi0))
            else:
                curb_faces.append((b1, b0, t0, t1))
                curb_faces.append((t1, t0, ti0, ti1))
                curb_faces.append((ti1, ti0, bi0, bi1))

    curb_obj = _create_mesh_object(
        bpy, "ContinuousGraniteCurbs", curb_verts, curb_faces, col_city, mats["curb"], smooth=True
    )
    if curb_obj is not None:
        bev_c = curb_obj.modifiers.new(name="CurbBevel", type="BEVEL")
        bev_c.width = 0.028
        bev_c.segments = 2
        bev_c.limit_method = "ANGLE"
        bev_c.angle_limit = math.radians(38.0)

    # 4. Tactile ADA Curb Ramp Warning Pads at Crosswalk Landings
    ada_v: list[tuple[float, float, float]] = []
    ada_f: list[tuple[int, int, int, int]] = []
    seen_ada: list[tuple[float, float]] = []
    for lx, ly, yaw_c in cw_landings:
        if abs(lx) > half_ext - 4.0 or abs(ly) > half_ext - 4.0:
            continue
        if any((lx - sx) ** 2 + (ly - sy) ** 2 < 2.25 for sx, sy in seen_ada):
            continue
        # Only place pad if landing sits on a raised block margin
        gi = int(round((ly + half_ext) / cell))
        gj = int(round((lx + half_ext) / cell))
        if 0 <= gi < ny and 0 <= gj < nx and float(block_field[gi, gj]) >= 0.25:
            seen_ada.append((lx, ly))
            ca, sa = math.cos(yaw_c), math.sin(yaw_c)
            px_d, py_d = -sa, ca
            b_idx = len(ada_v)
            hw_pad, hd_pad = 0.72, 0.32
            for sx_u, sy_u in ((-hd_pad, -hw_pad), (hd_pad, -hw_pad), (hd_pad, hw_pad), (-hd_pad, hw_pad)):
                wx = lx - ca * 0.45 + ca * sx_u + px_d * sy_u
                wy = ly - sa * 0.45 + sa * sx_u + py_d * sy_u
                ada_v.append((wx, wy, _curb_height_at(wx, wy) + 0.004))
            ada_f.append((b_idx, b_idx + 1, b_idx + 2, b_idx + 3))
    _create_mesh_object(bpy, "ADACurbRamps", ada_v, ada_f, col_city, mats["paint_tactile_ada"])

    # 5. Landscaped Urban Green Parks with Raised Granite Planter Curbs!
    if parks:
        pk_v: list[tuple[float, float, float]] = []
        pk_f: list[tuple[int, int, int]] = []
        pk_curb_v: list[tuple[float, float, float]] = []
        pk_curb_f: list[tuple[int, int, int, int]] = []
        for pk in parks:
            fp_pk = pk.get("footprint") or ()
            shifted_pk = [(float(p[0]) - ox, float(p[1]) - oy) for p in fp_pk]
            pts_pk, tris_pk = _triangulate_polygon_2d(shifted_pk)
            if tris_pk:
                b_p = len(pk_v)
                for x_p, y_p in pts_pk:
                    pk_v.append((x_p, y_p, 0.24))
                for t0, t1, t2 in tris_pk:
                    pk_f.append((b_p + t0, b_p + t1, b_p + t2))

                # Raised 0.34m granite planter wall rim around every pocket park
                if len(pts_pk) >= 3:
                    in_pk = _inset_ccw_polygon_2d(pts_pk, 0.34)
                    m_pk = len(pts_pk)
                    bc = len(pk_curb_v)
                    for k_p in range(m_pk):
                        ox_k, oy_k = pts_pk[k_p]
                        ix_k, iy_k = in_pk[k_p]
                        pk_curb_v.append((ox_k, oy_k, 0.135))
                        pk_curb_v.append((ox_k, oy_k, 0.34))
                        pk_curb_v.append((ix_k, iy_k, 0.34))
                        pk_curb_v.append((ix_k, iy_k, 0.22))
                    for k_p in range(m_pk):
                        kn_p = (k_p + 1) % m_pk
                        a0, a1, a2, a3 = bc + 4 * k_p, bc + 4 * k_p + 1, bc + 4 * k_p + 2, bc + 4 * k_p + 3
                        b0, b1, b2, b3 = bc + 4 * kn_p, bc + 4 * kn_p + 1, bc + 4 * kn_p + 2, bc + 4 * kn_p + 3
                        pk_curb_f.append((a0, b0, b1, a1))
                        pk_curb_f.append((a1, b1, b2, a2))
                        pk_curb_f.append((a2, b2, b3, a3))
        _create_mesh_object(bpy, "UrbanGreenParks", pk_v, pk_f, col_city, mats["park_grass"])
        pk_curb_obj = _create_mesh_object(
            bpy, "UrbanParkPlanterCurbs", pk_curb_v, pk_curb_f, col_city, mats["curb"], smooth=True
        )
        if pk_curb_obj is not None:
            bev_pk = pk_curb_obj.modifiers.new(name="ParkCurbBevel", type="BEVEL")
            bev_pk.width = 0.024
            bev_pk.segments = 2
            bev_pk.limit_method = "ANGLE"
            bev_pk.angle_limit = math.radians(38.0)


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
        600.0,
        float(bounds["max_x"]) - float(bounds["min_x"]) + 420.0,
        float(bounds["max_y"]) - float(bounds["min_y"]) + 420.0,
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
    internal_lanes = list(city_data.get("internal_lanes") or ())
    for ln in lanes:
        _append_strip(ln.get("shape") or (), float(ln.get("width_m", 3.2)) + 0.22, 0.000)

    juncs_list = list(city_data.get("junctions") or ())
    if not juncs_list:
        for iln in internal_lanes:
            _append_strip(iln.get("shape") or (), float(iln.get("width_m", 3.2)) + 0.28, 0.002)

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

    # 2b. Longitudinal & Curved Junction Tire-Wear Specular Tracks (within 180m of camera focus)
    wear_v: list[tuple[float, float, float]] = []
    wear_f: list[tuple[int, int, int, int]] = []
    wear_uv: list[tuple[float, float]] = []

    def _add_wheel_ruts(pts_xy: Sequence[Sequence[float]], z_rut: float) -> None:
        if len(pts_xy) < 2:
            return
        if math.hypot(float(pts_xy[0][0]) - ox, float(pts_xy[0][1]) - oy) > 275.0:
            return
        for lat_off in (-0.78, +0.78):
            rut_pts = _offset_2d_raw(pts_xy, lat_off)
            vs, fs, uvs = _ribbon_quad_strip(rut_pts, 0.62, z_rut, origin_xy)
            if vs:
                b_w = len(wear_v)
                wear_v.extend(vs)
                wear_uv.extend(uvs)
                for q in fs:
                    wear_f.append((b_w + q[0], b_w + q[1], b_w + q[2], b_w + q[3]))

    for ln in lanes:
        trimmed_rut = _trim_polyline_ends(ln.get("shape") or (), 2.2)
        if len(trimmed_rut) >= 2:
            _add_wheel_ruts(trimmed_rut, 0.0045)

    wear_obj = _create_mesh_object(
        bpy, "RoadTireWearTracks", wear_v, wear_f, col_city, mats["tire_wear"], uvs_per_vert=wear_uv
    )
    if wear_obj is not None and hasattr(wear_obj, "visible_shadow"):
        wear_obj.visible_shadow = False

    # 2c. Curb-Gutter AO Dirt Darkening Ribbons + 3D Cast-Iron Manhole Covers & Curbside Storm-Drain Grates!
    gutter_v: list[tuple[float, float, float]] = []
    gutter_f: list[tuple[int, int, int, int]] = []
    gutter_uv: list[tuple[float, float]] = []
    bm_iron = bmesh.new()
    from mathutils import Matrix as _IronMat

    placed_iron_xy: list[tuple[float, float]] = []
    for ln in lanes:
        if int(ln.get("lane_index", 0)) != 0:
            continue
        pts_g = _trim_polyline_ends(ln.get("shape") or (), 2.6)
        if len(pts_g) < 2:
            continue
        if math.hypot(float(pts_g[0][0]) - ox, float(pts_g[0][1]) - oy) > 195.0:
            continue
        w_ln = float(ln.get("width_m", 3.2))
        gut_center = _offset_2d_raw(pts_g, -0.5 * w_ln + 0.34)
        vs_g, fs_g, uvs_g = _ribbon_quad_strip(gut_center, 0.68, 0.0055, origin_xy)
        if vs_g:
            bg_i = len(gutter_v)
            gutter_v.extend(vs_g)
            gutter_uv.extend(uvs_g)
            for q in fs_g:
                gutter_f.append((bg_i + q[0], bg_i + q[1], bg_i + q[2], bg_i + q[3]))

        # Curbside storm-drain grate near intersection approach + cast-iron utility manhole cover in lane
        x0_m, y0_m = float(pts_g[-1][0]) - ox, float(pts_g[-1][1]) - oy
        x1_m, y1_m = float(pts_g[-2][0]) - ox, float(pts_g[-2][1]) - oy
        seg_d = math.hypot(x0_m - x1_m, y0_m - y1_m)
        if seg_d >= 6.0 and math.hypot(x0_m, y0_m) <= 135.0:
            ux_m, uy_m = (x0_m - x1_m) / seg_d, (y0_m - y1_m) / seg_d
            rx_m, ry_m = uy_m, -ux_m
            yaw_m = math.atan2(uy_m, ux_m)
            # Storm drain grate nestled against right curb
            gx_d = x0_m - ux_m * 3.8 + rx_m * (0.5 * w_ln - 0.24)
            gy_d = y0_m - uy_m * 3.8 + ry_m * (0.5 * w_ln - 0.24)
            if all((gx_d - px) ** 2 + (gy_d - py) ** 2 >= 25.0 for px, py in placed_iron_xy):
                placed_iron_xy.append((gx_d, gy_d))
                _bmesh_add_oriented_box(bm_iron, gx_d, gy_d, 0.006, 0.72, 0.42, 0.010, yaw_m, mat_idx=0)
            # Utility manhole cover in center of lane on ~45% of approaches
            if _hash01(f"mh:{ln.get('lane_id', '')}") < 0.48:
                mx_c = x0_m - ux_m * (9.5 + 8.0 * _hash01(f"mhd:{ln.get('lane_id', '')}"))
                my_c = y0_m - uy_m * (9.5 + 8.0 * _hash01(f"mhd:{ln.get('lane_id', '')}"))
                if all((mx_c - px) ** 2 + (my_c - py) ** 2 >= 49.0 for px, py in placed_iron_xy):
                    placed_iron_xy.append((mx_c, my_c))
                    bmesh.ops.create_cone(
                        bm_iron,
                        cap_ends=True,
                        segments=20,
                        radius1=0.40,
                        radius2=0.39,
                        depth=0.012,
                        matrix=_IronMat.Translation((mx_c, my_c, 0.008)),
                    )

    gut_obj = _create_mesh_object(
        bpy, "RoadCurbGutterGrime", gutter_v, gutter_f, col_city, mats["gutter_grime"], uvs_per_vert=gutter_uv
    )
    if gut_obj is not None and hasattr(gut_obj, "visible_shadow"):
        gut_obj.visible_shadow = False

    if len(bm_iron.verts) > 0:
        for f_ir in bm_iron.faces:
            f_ir.smooth = False
        iron_mesh = bpy.data.meshes.new("UrbanManholesAndDrains")
        bm_iron.to_mesh(iron_mesh)
        iron_mesh.materials.append(mats["manhole_iron"])
        iron_obj = bpy.data.objects.new("UrbanManholesAndDrains", iron_mesh)
        if hasattr(iron_obj, "visible_shadow"):
            iron_obj.visible_shadow = False
        col_city.objects.link(iron_obj)
    bm_iron.free()

    # 3. Crisp Weathered Lane Markings, Two-Way Centerlines, & Zebra Crosswalks
    white_verts: list[tuple[float, float, float]] = []
    white_faces: list[Sequence[int]] = []
    yellow_verts: list[tuple[float, float, float]] = []
    yellow_faces: list[Sequence[int]] = []

    def _add_paint(
        target_v: list[tuple[float, float, float]],
        target_f: list[Sequence[int]],
        pts_xy: Sequence[Sequence[float]],
        width_m: float,
        z_m: float = 0.008,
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
        for idx_l in range(len(sorted_l) - 1):
            ln_cur = sorted_l[idx_l]
            w_cur = float(ln_cur.get("width_m", 3.2))
            pts = ln_cur.get("shape") or ()
            if len(pts) < 2:
                continue
            div_pts = _offset_2d_raw(pts, +0.5 * w_cur)
            for dash_seg in _dash_segments(div_pts, dash_m=2.8, gap_m=5.2, trim_ends_m=2.2):
                _add_paint(white_verts, white_faces, dash_seg, 0.12, 0.009)

        inner_ln = sorted_l[-1]
        w_in = float(inner_ln.get("width_m", 3.2))
        in_pts = inner_ln.get("shape") or ()
        has_opposing = bool(inner_ln.get("has_opposing", True))
        if len(in_pts) >= 2:
            trimmed = _trim_polyline_ends(in_pts, 2.4)
            if len(trimmed) >= 2:
                if has_opposing:
                    y_line_a = _offset_2d_raw(trimmed, +0.5 * w_in - 0.11)
                    y_line_b = _offset_2d_raw(trimmed, +0.5 * w_in + 0.07)
                    _add_paint(yellow_verts, yellow_faces, y_line_a, 0.10, 0.010)
                    _add_paint(yellow_verts, yellow_faces, y_line_b, 0.10, 0.010)
                else:
                    left_edge_line = _offset_2d_raw(trimmed, +0.5 * w_in - 0.12)
                    _add_paint(white_verts, white_faces, left_edge_line, 0.10, 0.009)

        outer_ln = sorted_l[0]
        w_out = float(outer_ln.get("width_m", 3.2))
        out_pts = _trim_polyline_ends(outer_ln.get("shape") or (), 2.4)
        if len(out_pts) >= 2:
            edge_line = _offset_2d_raw(out_pts, -0.5 * w_out + 0.12)
            _add_paint(white_verts, white_faces, edge_line, 0.10, 0.009)

    crosswalks_list = list(city_data.get("crosswalks") or ())
    for cw in crosswalks_list:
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
        px, py = -uy, ux
        stripe_pitch = 0.98
        n_stripes = max(2, int((span_cw - 0.6) / stripe_pitch))
        start_s = 0.5 * (span_cw - (n_stripes - 1) * stripe_pitch)
        half_len = 0.43 * min(cw_w, 3.6)
        for s_i in range(n_stripes):
            d = start_s + s_i * stripe_pitch
            cx_s = x0 + ux * d
            cy_s = y0 + uy * d
            seg = [
                [cx_s - px * half_len, cy_s - py * half_len],
                [cx_s + px * half_len, cy_s + py * half_len],
            ]
            _add_paint(white_verts, white_faces, seg, 0.44, 0.0105)

    if not is_signal_free:
        for sb in city_data.get("stop_bars") or ():
            sb_pts = sb.get("shape") or ()
            if len(sb_pts) >= 2:
                _add_paint(white_verts, white_faces, sb_pts, 0.44, 0.011)

    # Painted Lane Directional Arrows (straight / left / right / combo) upstream of intersections
    def _add_arrow_quad(
        cx_a: float,
        cy_a: float,
        ca_a: float,
        sa_a: float,
        pts_local: Sequence[tuple[float, float]],
        z_a: float = 0.0108,
    ) -> None:
        b_i = len(white_verts)
        for lx_p, ly_p in pts_local:
            wx = cx_a + lx_p * ca_a - ly_p * sa_a - ox
            wy = cy_a + lx_p * sa_a + ly_p * ca_a - oy
            white_verts.append((wx, wy, z_a))
        white_faces.append(tuple(range(b_i, b_i + len(pts_local))))

    for arr in city_data.get("lane_arrows") or ():
        axy = arr.get("xy") or ()
        if len(axy) < 2:
            continue
        ax_w, ay_w = float(axy[0]), float(axy[1])
        if math.hypot(ax_w - ox, ay_w - oy) > 310.0:
            continue
        ayaw = float(arr.get("yaw_rad", 0.0))
        ca_a, sa_a = math.cos(ayaw), math.sin(ayaw)
        turns = set(arr.get("turns") or ("S",))
        # Clean MUTCD straight shaft (x=-1.55 to +0.55)
        _add_arrow_quad(ax_w, ay_w, ca_a, sa_a, [(-1.55, -0.13), (0.58, -0.13), (0.58, 0.13), (-1.55, 0.13)])
        if "S" in turns or turns == {"S", "L", "R"}:
            # Crisp symmetrical straight arrowhead
            _add_arrow_quad(ax_w, ay_w, ca_a, sa_a, [(0.54, -0.42), (1.62, 0.0), (0.54, 0.42)])
        # Draw clean perpendicular turn branches only on dedicated or 2-way turn lanes (keep shared 3-way lanes clean!)
        if "L" in turns and turns != {"S", "L", "R"}:
            _add_arrow_quad(ax_w, ay_w, ca_a, sa_a, [(-0.22, 0.10), (0.04, 0.10), (0.04, 0.62), (-0.22, 0.62)])
            _add_arrow_quad(ax_w, ay_w, ca_a, sa_a, [(-0.42, 0.56), (0.24, 0.56), (-0.09, 1.02)])
        if "R" in turns and turns != {"S", "L", "R"}:
            _add_arrow_quad(ax_w, ay_w, ca_a, sa_a, [(-0.22, -0.10), (0.04, -0.10), (0.04, -0.62), (-0.22, -0.62)])
            _add_arrow_quad(ax_w, ay_w, ca_a, sa_a, [(0.24, -0.56), (-0.42, -0.56), (-0.09, -1.02)])

    white_obj = _create_mesh_object(
        bpy, "RoadMarkingsWhite", white_verts, white_faces, col_city, mats["paint_white"]
    )
    yellow_obj = _create_mesh_object(
        bpy, "RoadMarkingsYellow", yellow_verts, yellow_faces, col_city, mats["paint_yellow"]
    )
    for p_obj in (white_obj, yellow_obj):
        if p_obj is not None and hasattr(p_obj, "visible_shadow"):
            p_obj.visible_shadow = False

    # 4. Continuous Rounded-Corner Urban Blocks, Sidewalks, Curbs, & Parks within 218m + Distant Ribbons
    _build_continuous_urban_blocks(
        bpy=bpy,
        lanes=lanes,
        internal_lanes=internal_lanes,
        junctions=juncs_list,
        crosswalks=crosswalks_list,
        parks=list(city_data.get("parks") or ()),
        origin_xy=origin_xy,
        col_city=col_city,
        mats=mats,
    )
    distant_sw = [
        rb
        for rb in (city_data.get("sidewalks") or ())
        if rb.get("shape")
        and max(abs(float(rb["shape"][0][0]) - ox), abs(float(rb["shape"][0][1]) - oy)) > 214.0
    ]
    if distant_sw:
        _build_extruded_ribbons(
            bpy=bpy,
            name="DistantSidewalkSlabs",
            ribbons=distant_sw,
            z_bottom=-0.02,
            z_top=0.142,
            origin_xy=origin_xy,
            col=col_city,
            mat=mats["sidewalk"],
        )

    # 5. Real 3D Architectural Building Facades + Detailed 3D Rooftops
    _build_osm_buildings(
        bpy=bpy,
        bmesh=bmesh,
        buildings=list(city_data.get("buildings") or ()),
        origin_xy=origin_xy,
        col=col_city,
        mats=mats,
    )

    # 6. Botanical Multi-Tier Street Trees, Tree-Pit Grates, Streetlamps, Bollards, Hydrants, Benches & Shrubs
    _spawn_trees_and_lamps(
        bpy=bpy,
        bmesh=bmesh,
        trees=list(city_data.get("trees") or ()),
        lamps=list(city_data.get("streetlamps") or ()),
        bollards=list(city_data.get("bollards") or ()),
        hydrants=list(city_data.get("hydrants") or ()),
        benches=list(city_data.get("benches") or ()),
        shrubs=list(city_data.get("shrubs") or ()),
        origin_xy=origin_xy,
        time_of_day=time_of_day,
        col_props=col_props,
        mats=mats,
    )

    # 7. Closed-Lane Safety Cones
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
                    nx_c, ny_c = -math.sin(yaw), math.cos(yaw)
                    for k_c, lat in enumerate((-0.9, 0.0, 0.9)):
                        c_obj = bpy.data.objects.new(f"SafetyCone_{ln['lane_id']}_{k_c}", cone_mesh)
                        c_obj.location = (
                            x0 + math.cos(yaw) * 2.5 + nx_c * lat,
                            y0 + math.sin(yaw) * 2.5 + ny_c * lat,
                            0.0,
                        )
                        col_props.objects.link(c_obj)

    # 8. Cantilevered 3-Aspect Regulated Traffic Signals (strictly omitted when is_signal_free == True!)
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
        cum.append(
            cum[-1]
            + math.hypot(float(pts[i + 1][0]) - float(pts[i][0]), float(pts[i + 1][1]) - float(pts[i][1]))
        )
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
            t0, t1 = base_top + 2 * i, base_top + 2 * (i + 1)
            b0, b1 = base_bot + 2 * i, base_bot + 2 * (i + 1)
            faces.append((b0, b1, t1, t0))
            tl0, tl1 = base_top + 2 * i + 1, base_top + 2 * (i + 1) + 1
            bl0, bl1 = base_bot + 2 * i + 1, base_bot + 2 * (i + 1) + 1
            faces.append((tl0, tl1, bl1, bl0))
        faces.append((base_bot + 1, base_bot + 0, base_top + 0, base_top + 1))
        last = 2 * (n_pairs - 1)
        faces.append((base_bot + last, base_bot + last + 1, base_top + last + 1, base_top + last))

    _create_mesh_object(bpy, name, verts, faces, col, mat, smooth=True)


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
            step = math.copysign(min(2.0 * abs(inset_m), abs(inset_m) / denom), inset_m)
            ix, iy = mx * step, my * step
        out.append((pts2d[i][0] + ix, pts2d[i][1] + iy))
    return out


# ==============================================================================
# Architectural 3D Building Facade & Detailed Rooftop Builder
# ==============================================================================


def _add_uv_quad(
    bm: Any,
    uv_layer: Any,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    uv0: tuple[float, float],
    uv1: tuple[float, float],
    uv2: tuple[float, float],
    uv3: tuple[float, float],
    mat_idx: int,
) -> None:
    v0 = bm.verts.new(p0)
    v1 = bm.verts.new(p1)
    v2 = bm.verts.new(p2)
    v3 = bm.verts.new(p3)
    f = bm.faces.new((v0, v1, v2, v3))
    f.material_index = mat_idx
    lp = f.loops
    lp[0][uv_layer].uv = uv0
    lp[1][uv_layer].uv = uv1
    lp[2][uv_layer].uv = uv2
    lp[3][uv_layer].uv = uv3


def _build_recessed_facade_wall_3d(
    bm: Any,
    uv_layer: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    u_start: float,
    seg_len: float,
    z_bot: float,
    h_m: float,
    z_top: float,
    plinth_h: float,
    floor_h: float,
    bay_w: float,
    is_glass_tower: bool,
    has_awnings: bool,
    wall_mat_idx: int,
    glass_mat_idx: int,
    store_glass_mat_idx: int,
    trim_mat_idx: int,
    awning_mat_idx: int,
) -> None:
    """Construct real 3D recessed window bays, projecting mullions/piers, spandrel ledges, & storefront arcades."""
    tx = (x1 - x0) / seg_len
    ty = (y1 - y0) / seg_len
    # CCW footprint -> outward normal is (+ty, -tx)
    nx_out = ty
    ny_out = -tx

    def _pt(s: float, out_d: float, z: float) -> tuple[float, float, float]:
        return (x0 + tx * s + nx_out * out_d, y0 + ty * s + ny_out * out_d, z)

    # 1. Ground-floor architectural storefront podium (z_bot .. plinth_h)
    if plinth_h > 1.2 and seg_len >= 2.6:
        n_store_bays = max(1, int(round(seg_len / max(2.8, 1.15 * bay_w))))
        sb_w = seg_len / float(n_store_bays)
        pil_w = min(0.52, 0.18 * sb_w)
        lintel_z = plinth_h - 0.55
        sill_z = 0.36
        rec_s = -0.22

        # Base stonekickband & upper transom band across entire segment
        _add_uv_quad(
            bm, uv_layer,
            _pt(0.0, 0.04, z_bot), _pt(seg_len, 0.04, z_bot),
            _pt(seg_len, 0.04, sill_z), _pt(0.0, 0.04, sill_z),
            (u_start, 0.0), (u_start + seg_len, 0.0), (u_start + seg_len, sill_z), (u_start, sill_z),
            trim_mat_idx,
        )
        _add_uv_quad(
            bm, uv_layer,
            _pt(0.0, 0.04, lintel_z), _pt(seg_len, 0.04, lintel_z),
            _pt(seg_len, 0.04, plinth_h), _pt(0.0, 0.04, plinth_h),
            (u_start, lintel_z), (u_start + seg_len, lintel_z), (u_start + seg_len, plinth_h), (u_start, plinth_h),
            wall_mat_idx,
        )
        for b_i in range(n_store_bays):
            s_a = b_i * sb_w
            s_b = (b_i + 1) * sb_w
            g_a = s_a + pil_w
            g_b = s_b - pil_w
            # Left & right projecting pilasters (+0.08m proud)
            for pa, pb in ((s_a, g_a), (g_b, s_b)):
                _add_uv_quad(
                    bm, uv_layer,
                    _pt(pa, 0.08, sill_z), _pt(pb, 0.08, sill_z),
                    _pt(pb, 0.08, lintel_z), _pt(pa, 0.08, lintel_z),
                    (u_start + pa, sill_z), (u_start + pb, sill_z), (u_start + pb, lintel_z), (u_start + pa, lintel_z),
                    trim_mat_idx if not is_glass_tower else wall_mat_idx,
                )
            # Recessed ground-floor storefront glass + 4-sided 3D stone/metal reveal!
            _add_uv_quad(
                bm, uv_layer,
                _pt(g_a, rec_s, sill_z), _pt(g_b, rec_s, sill_z),
                _pt(g_b, rec_s, lintel_z), _pt(g_a, rec_s, lintel_z),
                (u_start + g_a, sill_z), (u_start + g_b, sill_z), (u_start + g_b, lintel_z), (u_start + g_a, lintel_z),
                store_glass_mat_idx,
            )
            # Left jamb, right jamb, sill top, lintel soffit
            _add_uv_quad(
                bm, uv_layer,
                _pt(g_a, 0.08, sill_z), _pt(g_a, rec_s, sill_z),
                _pt(g_a, rec_s, lintel_z), _pt(g_a, 0.08, lintel_z),
                (0.0, sill_z), (0.3, sill_z), (0.3, lintel_z), (0.0, lintel_z), trim_mat_idx,
            )
            _add_uv_quad(
                bm, uv_layer,
                _pt(g_b, rec_s, sill_z), _pt(g_b, 0.08, sill_z),
                _pt(g_b, 0.08, lintel_z), _pt(g_b, rec_s, lintel_z),
                (0.0, sill_z), (0.3, sill_z), (0.3, lintel_z), (0.0, lintel_z), trim_mat_idx,
            )
            _add_uv_quad(
                bm, uv_layer,
                _pt(g_a, rec_s, sill_z), _pt(g_b, rec_s, sill_z),
                _pt(g_b, 0.08, sill_z), _pt(g_a, 0.08, sill_z),
                (g_a, 0.0), (g_b, 0.0), (g_b, 0.3), (g_a, 0.3), trim_mat_idx,
            )
            _add_uv_quad(
                bm, uv_layer,
                _pt(g_a, 0.08, lintel_z), _pt(g_b, 0.08, lintel_z),
                _pt(g_b, rec_s, lintel_z), _pt(g_a, rec_s, lintel_z),
                (g_a, 0.0), (g_b, 0.0), (g_b, 0.3), (g_a, 0.3), trim_mat_idx,
            )
            # Optional sloped commercial retail fabric awning
            if has_awnings and (g_b - g_a) >= 1.6 and seg_len >= 6.0:
                aw_top = lintel_z + 0.06
                aw_bot = lintel_z - 0.52
                _add_uv_quad(
                    bm, uv_layer,
                    _pt(g_a + 0.08, 0.92, aw_bot), _pt(g_b - 0.08, 0.92, aw_bot),
                    _pt(g_b - 0.08, 0.06, aw_top), _pt(g_a + 0.08, 0.06, aw_top),
                    (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), awning_mat_idx,
                )

        # Projecting podium cornice belt (+0.20m)
        c_lo, c_hi = plinth_h - 0.08, plinth_h + 0.12
        _add_uv_quad(
            bm, uv_layer,
            _pt(0.0, 0.20, c_lo), _pt(seg_len, 0.20, c_lo),
            _pt(seg_len, 0.20, c_hi), _pt(0.0, 0.20, c_hi),
            (u_start, 0.0), (u_start + seg_len, 0.0), (u_start + seg_len, 0.20), (u_start, 0.20), trim_mat_idx,
        )
        _add_uv_quad(
            bm, uv_layer,
            _pt(0.0, 0.20, c_hi), _pt(seg_len, 0.20, c_hi),
            _pt(seg_len, 0.0, c_hi), _pt(0.0, 0.0, c_hi),
            (u_start, 0.0), (u_start + seg_len, 0.0), (u_start + seg_len, 0.20), (u_start, 0.20), trim_mat_idx,
        )
        z_upper_start = c_hi
    else:
        z_upper_start = max(0.0, z_bot)

    # 2. Upper stories (z_upper_start .. z_top): 3D mullions/piers + spandrel bands + recessed 3D windows!
    upper_span_z = z_top - z_upper_start
    if upper_span_z <= 0.4:
        return
    parapet_band = max(0.55, z_top - h_m)
    stories_span = max(0.0, h_m - z_upper_start)
    n_floors = int(round(stories_span / max(3.1, floor_h)))
    n_bays = int(round(seg_len / max(2.2, bay_w)))

    if n_floors < 1 or n_bays < 1 or seg_len < 2.2:
        _add_uv_quad(
            bm, uv_layer,
            _pt(0.0, 0.0, z_upper_start), _pt(seg_len, 0.0, z_upper_start),
            _pt(seg_len, 0.0, z_top), _pt(0.0, 0.0, z_top),
            (u_start, z_upper_start), (u_start + seg_len, z_upper_start),
            (u_start + seg_len, z_top), (u_start, z_top), wall_mat_idx,
        )
        return

    act_fh = stories_span / float(n_floors)
    act_bw = seg_len / float(n_bays)
    pier_half = (0.095 if is_glass_tower else 0.28) * min(1.0, act_bw / 2.6)
    spandrel_bot = 0.22 * act_fh if not is_glass_tower else 0.14 * act_fh
    spandrel_top = 0.16 * act_fh if not is_glass_tower else 0.12 * act_fh
    rec_d = -0.11 if is_glass_tower else -0.18
    mull_proud = 0.045 if is_glass_tower else 0.0

    for fl_i in range(n_floors):
        fz0 = z_upper_start + fl_i * act_fh
        fz1 = fz0 + act_fh
        wz0 = fz0 + spandrel_bot
        wz1 = fz1 - spandrel_top

        # Lower & upper continuous horizontal spandrel bands across segment
        _add_uv_quad(
            bm, uv_layer,
            _pt(0.0, 0.0, fz0), _pt(seg_len, 0.0, fz0),
            _pt(seg_len, 0.0, wz0), _pt(0.0, 0.0, wz0),
            (u_start, fz0), (u_start + seg_len, fz0), (u_start + seg_len, wz0), (u_start, wz0), wall_mat_idx,
        )
        _add_uv_quad(
            bm, uv_layer,
            _pt(0.0, 0.0, wz1), _pt(seg_len, 0.0, wz1),
            _pt(seg_len, 0.0, fz1), _pt(0.0, 0.0, fz1),
            (u_start, wz1), (u_start + seg_len, wz1), (u_start + seg_len, fz1), (u_start, fz1), wall_mat_idx,
        )

        for by_i in range(n_bays):
            bs0 = by_i * act_bw
            bs1 = (by_i + 1) * act_bw
            ws0 = bs0 + pier_half
            ws1 = bs1 - pier_half

            # Left & right vertical pier / curtain-wall mullion strips
            for pa, pb in ((bs0, ws0), (ws1, bs1)):
                _add_uv_quad(
                    bm, uv_layer,
                    _pt(pa, mull_proud, wz0), _pt(pb, mull_proud, wz0),
                    _pt(pb, mull_proud, wz1), _pt(pa, mull_proud, wz1),
                    (u_start + pa, wz0), (u_start + pb, wz0), (u_start + pb, wz1), (u_start + pa, wz1), wall_mat_idx,
                )

            # Recessed 3D glazing pane
            _add_uv_quad(
                bm, uv_layer,
                _pt(ws0, rec_d, wz0), _pt(ws1, rec_d, wz0),
                _pt(ws1, rec_d, wz1), _pt(ws0, rec_d, wz1),
                (u_start + ws0, wz0), (u_start + ws1, wz0), (u_start + ws1, wz1), (u_start + ws0, wz1), glass_mat_idx,
            )
            # 4-sided 3D window reveal + projecting sill
            sill_out = 0.05 if not is_glass_tower else mull_proud
            _add_uv_quad(
                bm, uv_layer,
                _pt(ws0, mull_proud, wz0), _pt(ws0, rec_d, wz0),
                _pt(ws0, rec_d, wz1), _pt(ws0, mull_proud, wz1),
                (0.0, wz0), (0.2, wz0), (0.2, wz1), (0.0, wz1), trim_mat_idx if not is_glass_tower else wall_mat_idx,
            )
            _add_uv_quad(
                bm, uv_layer,
                _pt(ws1, rec_d, wz0), _pt(ws1, mull_proud, wz0),
                _pt(ws1, mull_proud, wz1), _pt(ws1, rec_d, wz1),
                (0.0, wz0), (0.2, wz0), (0.2, wz1), (0.0, wz1), trim_mat_idx if not is_glass_tower else wall_mat_idx,
            )
            _add_uv_quad(
                bm, uv_layer,
                _pt(ws0, rec_d, wz0), _pt(ws1, rec_d, wz0),
                _pt(ws1, sill_out, wz0), _pt(ws0, sill_out, wz0),
                (ws0, 0.0), (ws1, 0.0), (ws1, 0.2), (ws0, 0.2), trim_mat_idx,
            )
            _add_uv_quad(
                bm, uv_layer,
                _pt(ws0, mull_proud, wz1), _pt(ws1, mull_proud, wz1),
                _pt(ws1, rec_d, wz1), _pt(ws0, rec_d, wz1),
                (ws0, 0.0), (ws1, 0.0), (ws1, 0.2), (ws0, 0.2), trim_mat_idx if not is_glass_tower else wall_mat_idx,
            )

    # Solid upper parapet frieze band (h_m .. z_top) + subtle roof cornice lip
    if parapet_band > 0.05:
        _add_uv_quad(
            bm, uv_layer,
            _pt(0.0, 0.04, h_m), _pt(seg_len, 0.04, h_m),
            _pt(seg_len, 0.04, z_top), _pt(0.0, 0.04, z_top),
            (u_start, h_m), (u_start + seg_len, h_m), (u_start + seg_len, z_top), (u_start, z_top), wall_mat_idx,
        )


def _build_osm_buildings(
    *,
    bpy: Any,
    bmesh: Any,
    buildings: Sequence[Mapping[str, Any]],
    origin_xy: tuple[float, float],
    col: Any,
    mats: Mapping[str, Any],
) -> None:
    """Build 3D faceted architectural buildings (LOD0 <= 220m with 3D recessed windows & detailed rooftops)."""
    if not buildings:
        return
    from mathutils import Matrix

    ox, oy = origin_xy
    by_style: dict[str, list[Mapping[str, Any]]] = {}
    for b in buildings:
        fp0 = b.get("footprint") or ()
        if not fp0:
            continue
        # Cull far-away invisible buildings (> 520m) to keep BVH crisp and fast
        d_cam = math.hypot(float(fp0[0][0]) - ox, float(fp0[0][1]) - oy)
        if d_cam > 520.0:
            continue
        style = str(b.get("arch_style", "modern_concrete"))
        by_style.setdefault(style, []).append(b)

    rooftop_bm = bmesh.new()  # mat 0: hvac, mat 1: parapet_coping, mat 2: dark_steel, mat 3: solar_pv

    for style_name, b_group in sorted(by_style.items()):
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")
        mat_wall = mats.get(f"wall_{style_name}", mats["wall_modern_concrete"])
        mat_lod1 = mats.get(f"facade_{style_name}", mats["facade_modern_concrete"])
        is_glass_tower = style_name in ("curtain_glass", "anodized_bronze_tower")
        mat_win = (
            mats["window_glass_bronze"]
            if style_name == "anodized_bronze_tower"
            else mats["window_glass_cool"]
        )
        mat_store = mats["storefront_glass"]
        mat_roof = mats["roof"]
        mat_coping = mats["parapet_coping"]
        mat_awning = mats["awning"]

        # Slot table on each style mesh:
        # 0: wall_cladding, 1: roof, 2: upper_window_glass, 3: storefront_glass, 4: parapet_coping, 5: awning, 6: lod1_facade
        for bldg in b_group:
            fp_raw = bldg.get("footprint") or ()
            shifted = [(float(p[0]) - ox, float(p[1]) - oy) for p in fp_raw]
            pts2d, tris = _triangulate_polygon_2d(shifted)
            if len(pts2d) < 3 or not tris:
                continue

            cx_b = sum(p[0] for p in pts2d) / float(len(pts2d))
            cy_b = sum(p[1] for p in pts2d) / float(len(pts2d))
            dist_focus = math.hypot(cx_b, cy_b)
            is_hero_lod = dist_focus <= 295.0

            h_m = max(4.2, float(bldg.get("height_m", 11.0)))
            parapet_h = max(0.55, float(bldg.get("parapet_height_m", 0.72)))
            z_top = h_m + parapet_h
            floor_h = float(bldg.get("floor_height_m", 3.65))
            bay_w = float(bldg.get("bay_width_m", 3.0))
            has_plinth = h_m >= 6.5
            plinth_h = min(4.30, 0.42 * h_m) if has_plinth else 0.0
            has_awnings = bool(bldg.get("has_awnings", False))

            n_pts = len(pts2d)
            coping_w = 0.38
            inner_pts2d = _inset_ccw_polygon_2d(pts2d, coping_w)

            top_verts = [bm.verts.new((px, py, z_top)) for px, py in pts2d]
            top_in_verts = [bm.verts.new((px, py, z_top)) for px, py in inner_pts2d]
            roof_in_verts = [bm.verts.new((px, py, h_m)) for px, py in inner_pts2d]

            u_cum = 0.0
            if is_hero_lod:
                for i in range(n_pts):
                    j = (i + 1) % n_pts
                    seg_len = math.hypot(pts2d[j][0] - pts2d[i][0], pts2d[j][1] - pts2d[i][1])
                    if seg_len < 1e-3:
                        continue
                    _build_recessed_facade_wall_3d(
                        bm,
                        uv_layer,
                        pts2d[i][0],
                        pts2d[i][1],
                        pts2d[j][0],
                        pts2d[j][1],
                        u_start=u_cum,
                        seg_len=seg_len,
                        z_bot=-0.04,
                        h_m=h_m,
                        z_top=z_top,
                        plinth_h=plinth_h,
                        floor_h=floor_h,
                        bay_w=bay_w,
                        is_glass_tower=is_glass_tower,
                        has_awnings=has_awnings,
                        wall_mat_idx=0,
                        glass_mat_idx=2,
                        store_glass_mat_idx=3,
                        trim_mat_idx=4,
                        awning_mat_idx=5,
                    )
                    f_cap = bm.faces.new((top_verts[i], top_verts[j], top_in_verts[j], top_in_verts[i]))
                    f_cap.material_index = 4
                    f_ret = bm.faces.new((top_in_verts[i], top_in_verts[j], roof_in_verts[j], roof_in_verts[i]))
                    f_ret.material_index = 4
                    u_cum += seg_len
            else:
                bot_verts = [bm.verts.new((px, py, -0.05)) for px, py in pts2d]
                for i in range(n_pts):
                    j = (i + 1) % n_pts
                    seg_len = math.hypot(pts2d[j][0] - pts2d[i][0], pts2d[j][1] - pts2d[i][1])
                    if seg_len < 1e-3:
                        continue
                    f_wall = bm.faces.new((bot_verts[i], bot_verts[j], top_verts[j], top_verts[i]))
                    f_wall.material_index = 6
                    lp = f_wall.loops
                    lp[0][uv_layer].uv = (u_cum, 0.0)
                    lp[1][uv_layer].uv = (u_cum + seg_len, 0.0)
                    lp[2][uv_layer].uv = (u_cum + seg_len, z_top)
                    lp[3][uv_layer].uv = (u_cum, z_top)
                    f_cap = bm.faces.new((top_verts[i], top_verts[j], top_in_verts[j], top_in_verts[i]))
                    f_cap.material_index = 4
                    f_ret = bm.faces.new((top_in_verts[i], top_in_verts[j], roof_in_verts[j], roof_in_verts[i]))
                    f_ret.material_index = 4
                    u_cum += seg_len

            # Recessed roof deck
            for t0, t1, t2 in tris:
                if len({t0, t1, t2}) == 3:
                    f_rf = bm.faces.new((roof_in_verts[t0], roof_in_verts[t1], roof_in_verts[t2]))
                    f_rf.material_index = 1

            # Detailed 3D Rooftop Equipment across ALL visible roof bays (<= 285m) so large foreground buildings
            # in SF FiDi & Palo Alto never show empty flat slabs when their polygon centroid sits off-camera!
            poly_area = abs(_signed_area_2d(pts2d))
            if dist_focus <= 285.0 and poly_area >= 48.0:
                bid_str = str(bldg.get("id", "b"))
                ang_b = math.atan2(pts2d[1][1] - pts2d[0][1], pts2d[1][0] - pts2d[0][0])
                ca_b, sa_b = math.cos(ang_b), math.sin(ang_b)

                def _roof_ok(rx: float, ry: float, rad: float) -> bool:
                    return all(
                        _point_in_poly_2d(rx + dx_r, ry + dy_r, inner_pts2d)
                        for dx_r, dy_r in (
                            (0.0, 0.0),
                            (rad, 0.0),
                            (-rad, 0.0),
                            (0.0, rad),
                            (0.0, -rad),
                            (0.7 * rad, 0.7 * rad),
                            (-0.7 * rad, -0.7 * rad),
                        )
                    )

                # Project footprint onto building-aligned (u_b, v_b) axes to populate a 13.5m rooftop mechanical bay grid!
                us_b = [p[0] * ca_b + p[1] * sa_b for p in inner_pts2d]
                vs_b = [-p[0] * sa_b + p[1] * ca_b for p in inner_pts2d]
                u_lo, u_hi = min(us_b) + 2.4, max(us_b) - 2.4
                v_lo, v_hi = min(vs_b) + 2.4, max(vs_b) - 2.4

                bay_sites: list[tuple[float, float]] = []
                if u_hi >= u_lo and v_hi >= v_lo:
                    nu_r = max(1, min(5, int((u_hi - u_lo) // 13.5) + 1))
                    nv_r = max(1, min(5, int((v_hi - v_lo) // 13.5) + 1))
                    for iu in range(nu_r):
                        u_val = 0.5 * (u_lo + u_hi) if nu_r == 1 else (u_lo + (u_hi - u_lo) * (iu + 0.5) / float(nu_r))
                        for iv in range(nv_r):
                            v_val = 0.5 * (v_lo + v_hi) if nv_r == 1 else (v_lo + (v_hi - v_lo) * (iv + 0.5) / float(nv_r))
                            rx_cand = u_val * ca_b - v_val * sa_b
                            ry_cand = u_val * sa_b + v_val * ca_b
                            if math.hypot(rx_cand, ry_cand) <= 185.0 and _roof_ok(rx_cand, ry_cand, 2.05):
                                bay_sites.append((rx_cand, ry_cand))

                if not bay_sites and _roof_ok(cx_b, cy_b, 1.85):
                    bay_sites.append((cx_b, cy_b))

                for site_idx, (sx_r, sy_r) in enumerate(bay_sites):
                    h_site = _hash01(f"rt_site:{bid_str}:{site_idx}")
                    if site_idx == 0 and bool(bldg.get("has_penthouse", True)) and poly_area >= 85.0:
                        # Elevator / Stairwell Penthouse Bulkhead with overhanging metal cap & recessed access door
                        _bmesh_add_oriented_box(rooftop_bm, sx_r, sy_r, h_m, 3.4, 2.6, 2.55, ang_b, mat_idx=1)
                        _bmesh_add_oriented_box(rooftop_bm, sx_r, sy_r, h_m + 2.55, 3.7, 2.9, 0.16, ang_b, mat_idx=2)
                        _bmesh_add_oriented_box(
                            rooftop_bm,
                            sx_r + ca_b * 1.71,
                            sy_r + sa_b * 1.71,
                            h_m + 0.05,
                            0.06,
                            0.92,
                            1.98,
                            ang_b,
                            mat_idx=2,
                        )
                    elif h_site < 0.64:
                        # Twin-Fan Industrial HVAC Chiller Unit + Recessed Dark Fan Grilles + Galvanized Ductwork!
                        _bmesh_add_oriented_box(rooftop_bm, sx_r, sy_r, h_m, 2.85, 1.72, 1.26, ang_b, mat_idx=0)
                        for fan_s in (-0.70, +0.70):
                            fx_s = sx_r + ca_b * fan_s
                            fy_s = sy_r + sa_b * fan_s
                            v_pre = len(rooftop_bm.verts)
                            bmesh.ops.create_cone(
                                rooftop_bm,
                                cap_ends=True,
                                segments=16,
                                radius1=0.48,
                                radius2=0.46,
                                depth=0.24,
                                matrix=Matrix.Translation((fx_s, fy_s, h_m + 1.38)),
                            )
                            rooftop_bm.verts.index_update()
                            for f_fan in rooftop_bm.faces:
                                if any(v.index >= v_pre for v in f_fan.verts):
                                    f_fan.material_index = 2 if f_fan.normal.z > 0.7 else 0
                        dx_run = sx_r - sa_b * 1.48
                        dy_run = sy_r + ca_b * 1.48
                        if _roof_ok(dx_run, dy_run, 1.35):
                            _bmesh_add_oriented_box(rooftop_bm, dx_run, dy_run, h_m + 0.28, 2.9, 0.54, 0.44, ang_b, mat_idx=0)
                    elif h_site < 0.84:
                        # Architectural Skylight / Tilted Solar PV Module Pair + Plumbing Exhaust Stack
                        for row_k in (-0.95, 0.95):
                            px_s = sx_r - sa_b * row_k
                            py_s = sy_r + ca_b * row_k
                            if _roof_ok(px_s, py_s, 1.4):
                                m_pv = (
                                    Matrix.Translation((px_s, py_s, h_m + 0.38))
                                    @ Matrix.Rotation(ang_b, 4, "Z")
                                    @ Matrix.Rotation(math.radians(15.0), 4, "X")
                                    @ Matrix.Diagonal((2.8, 1.15, 0.06, 1.0))
                                )
                                v_p0 = len(rooftop_bm.verts)
                                bmesh.ops.create_cube(rooftop_bm, size=1.0, matrix=m_pv)
                                rooftop_bm.verts.index_update()
                                for f_pv in rooftop_bm.faces:
                                    if any(v.index >= v_p0 for v in f_pv.verts):
                                        f_pv.material_index = 3 if f_pv.normal.z > 0.5 else 2
                    else:
                        # Compact Rooftop Exhaust Vent Quartet + Electrical Disconnect Cabinet
                        _bmesh_add_oriented_box(rooftop_bm, sx_r, sy_r, h_m, 1.45, 1.15, 0.92, ang_b, mat_idx=0)
                        for vx_o, vy_o in ((-0.85, -0.55), (0.85, 0.55)):
                            vx_p = sx_r + ca_b * vx_o - sa_b * vy_o
                            vy_p = sy_r + sa_b * vx_o + ca_b * vy_o
                            v_v0 = len(rooftop_bm.verts)
                            bmesh.ops.create_cone(
                                rooftop_bm,
                                cap_ends=True,
                                segments=12,
                                radius1=0.22,
                                radius2=0.28,
                                depth=0.78,
                                matrix=Matrix.Translation((vx_p, vy_p, h_m + 0.39)),
                            )
                            rooftop_bm.verts.index_update()
                            for f_vt in rooftop_bm.faces:
                                if any(v.index >= v_v0 for v in f_vt.verts):
                                    f_vt.material_index = 2 if f_vt.normal.z > 0.6 else 0

        mesh_b = bpy.data.meshes.new(f"OSM_Buildings_{style_name}")
        bm.to_mesh(mesh_b)
        bm.free()
        mesh_b.materials.append(mat_wall)
        mesh_b.materials.append(mat_roof)
        mesh_b.materials.append(mat_win)
        mesh_b.materials.append(mat_store)
        mesh_b.materials.append(mat_coping)
        mesh_b.materials.append(mat_awning)
        mesh_b.materials.append(mat_lod1)
        obj_b = bpy.data.objects.new(f"OSM_Buildings_{style_name}", mesh_b)
        col.objects.link(obj_b)

    if len(rooftop_bm.verts) > 0:
        mesh_rt = bpy.data.meshes.new("OSM_Rooftop_Equipment")
        rooftop_bm.to_mesh(mesh_rt)
        mesh_rt.materials.append(mats["hvac"])
        mesh_rt.materials.append(mats["parapet_coping"])
        mesh_rt.materials.append(mats["dark_steel"])
        mesh_rt.materials.append(mats["solar_pv"])
        obj_rt = bpy.data.objects.new("OSM_Rooftop_Equipment", mesh_rt)
        col.objects.link(obj_rt)
    rooftop_bm.free()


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


def _bmesh_add_oriented_box(
    bm: Any,
    cx: float,
    cy: float,
    z0: float,
    lx: float,
    wy: float,
    hz: float,
    yaw_rad: float,
    *,
    mat_idx: int = 0,
    smooth: bool = False,
) -> list[Any]:
    hx, hy = 0.5 * lx, 0.5 * wy
    z1 = z0 + hz
    ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
    corners_xy = ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
    v = []
    for z_v in (z0, z1):
        for dx, dy in corners_xy:
            v.append(bm.verts.new((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca, z_v)))
    quads = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    created: list[Any] = []
    for q in quads:
        f = bm.faces.new((v[q[0]], v[q[1]], v[q[2]], v[q[3]]))
        f.material_index = mat_idx
        f.smooth = smooth
        created.append(f)
    return created


# ==============================================================================
# Botanical Street Trees, Streetlamps, Bollards, Hydrants, & Mast-Arm Signals
# ==============================================================================


def _spawn_trees_and_lamps(
    *,
    bpy: Any,
    bmesh: Any,
    trees: Sequence[Mapping[str, Any]],
    lamps: Sequence[Mapping[str, Any]],
    bollards: Sequence[Mapping[str, Any]],
    hydrants: Sequence[Mapping[str, Any]],
    origin_xy: tuple[float, float],
    time_of_day: str,
    col_props: Any,
    mats: Mapping[str, Any],
    benches: Sequence[Mapping[str, Any]] = (),
    shrubs: Sequence[Mapping[str, Any]] = (),
) -> None:
    from mathutils import Matrix

    ox, oy = origin_xy

    # 1. Airy Multi-Tier Botanical Deciduous Street Trees + Sidewalk Tree-Pit Grates
    if trees:
        variant_phases = (0.0, 1.85, 3.75, 5.10)
        tree_meshes: list[Any] = []
        for var_idx, phase in enumerate(variant_phases):
            bm_t = bmesh.new()
            # Cast-iron sidewalk tree pit grate at base (mat_idx=2)
            _bmesh_add_box(bm_t, 0.0, 0.0, 0.0, 1.28, 1.28, 0.025, mat_idx=2, smooth=False)

            # Organic tapered trunk (mat_idx=0)
            bmesh.ops.create_cone(
                bm_t,
                cap_ends=True,
                segments=12,
                radius1=0.19,
                radius2=0.105,
                depth=2.75,
                matrix=Matrix.Translation((0.0, 0.0, 1.375)),
            )

            # 6 Primary scaffold limbs + 18 secondary twigs reaching up into airy canopy
            branch_tips: list[tuple[float, float, float, float]] = []
            for b_i in range(6):
                az = phase + b_i * (2.0 * math.pi / 6.0) + 0.16 * math.sin(phase + b_i)
                tilt = 0.56 + 0.12 * math.cos(phase + 1.7 * b_i)
                b_len = 1.85 + 0.25 * math.sin(phase + 2.3 * b_i)
                z_base = 2.35 + 0.16 * (b_i % 3)
                dx_tip = math.sin(tilt) * math.cos(az) * b_len
                dy_tip = math.sin(tilt) * math.sin(az) * b_len
                dz_tip = z_base + math.cos(tilt) * b_len
                m_br = (
                    Matrix.Translation((0.0, 0.0, z_base))
                    @ Matrix.Rotation(az, 4, "Z")
                    @ Matrix.Rotation(tilt, 4, "Y")
                    @ Matrix.Translation((0.0, 0.0, 0.5 * b_len))
                )
                bmesh.ops.create_cone(
                    bm_t, cap_ends=True, segments=7, radius1=0.082, radius2=0.032, depth=b_len, matrix=m_br
                )
                branch_tips.append((dx_tip, dy_tip, dz_tip, 0.52))
                # 2 secondary sub-branches per scaffold limb
                for sub_s in (-1, 1):
                    s_az = az + sub_s * 0.58
                    s_tilt = tilt + 0.22 if sub_s > 0 else max(0.18, tilt - 0.28)
                    s_len = 1.05 + 0.15 * (b_i % 2)
                    sx0 = 0.62 * dx_tip
                    sy0 = 0.62 * dy_tip
                    sz0 = z_base + 0.62 * (dz_tip - z_base)
                    m_sb = (
                        Matrix.Translation((sx0, sy0, sz0))
                        @ Matrix.Rotation(s_az, 4, "Z")
                        @ Matrix.Rotation(s_tilt, 4, "Y")
                        @ Matrix.Translation((0.0, 0.0, 0.5 * s_len))
                    )
                    bmesh.ops.create_cone(
                        bm_t, cap_ends=True, segments=6, radius1=0.040, radius2=0.016, depth=s_len, matrix=m_sb
                    )
                    branch_tips.append(
                        (
                            sx0 + math.sin(s_tilt) * math.cos(s_az) * s_len,
                            sy0 + math.sin(s_tilt) * math.sin(s_az) * s_len,
                            sz0 + math.cos(s_tilt) * s_len,
                            0.44,
                        )
                    )

            # Upper crown leader branch
            branch_tips.append((0.08 * math.cos(phase), 0.08 * math.sin(phase), 5.35, 0.56))
            branch_tips.append((-0.32, 0.28, 4.95, 0.48))
            branch_tips.append((0.35, -0.26, 5.05, 0.48))

            bm_t.verts.index_update()
            wood_faces = set(bm_t.faces)
            for f_w in wood_faces:
                if f_w.material_index != 2:
                    f_w.material_index = 0
                    f_w.smooth = True

            # Populate 7 fine organic botanical leaf-sprig clusters around each branch tip!
            v_leaf_start = len(bm_t.verts)
            for tip_idx, (tx_b, ty_b, tz_b, r_base) in enumerate(branch_tips):
                for sp_k in range(7):
                    h1 = _hash01(f"lf1:{var_idx}:{tip_idx}:{sp_k}")
                    h2 = _hash01(f"lf2:{var_idx}:{tip_idx}:{sp_k}")
                    h3 = _hash01(f"lf3:{var_idx}:{tip_idx}:{sp_k}")
                    ang_s = 2.0 * math.pi * h1
                    rad_off = (0.12 + 0.48 * h2) * r_base * 1.72
                    lx_c = tx_b + rad_off * math.cos(ang_s)
                    ly_c = ty_b + rad_off * math.sin(ang_s)
                    lz_c = tz_b + (h3 - 0.45) * 0.62
                    rx_s = r_base * (0.36 + 0.24 * h2)
                    ry_s = r_base * (0.34 + 0.22 * h3)
                    rz_s = r_base * (0.24 + 0.14 * h1)
                    m_lf = (
                        Matrix.Translation((lx_c, ly_c, lz_c))
                        @ Matrix.Rotation(ang_s, 4, "Z")
                        @ Matrix.Rotation((h2 - 0.5) * 1.15, 4, "X")
                        @ Matrix.Diagonal((rx_s, ry_s, rz_s, 1.0))
                    )
                    bmesh.ops.create_icosphere(bm_t, subdivisions=1, radius=1.0, matrix=m_lf)

            bm_t.verts.index_update()
            for v_lf in bm_t.verts:
                if v_lf.index >= v_leaf_start:
                    # Crisp botanical serration jitter on individual leaf-cluster vertices
                    j_val = 0.065 * math.sin(14.3 * v_lf.co.x + 11.7 * v_lf.co.y + 9.1 * v_lf.co.z)
                    v_lf.co.x += j_val
                    v_lf.co.y -= 0.8 * j_val

            for f_all in bm_t.faces:
                if f_all not in wood_faces:
                    f_all.material_index = 1
                    f_all.smooth = True

            t_mesh = bpy.data.meshes.new(f"BotanicalTreeMesh_{var_idx}")
            bm_t.to_mesh(t_mesh)
            bm_t.free()
            t_mesh.materials.append(mats["bark"])
            t_mesh.materials.append(mats["foliage"])
            t_mesh.materials.append(mats["dark_steel"])
            tree_meshes.append(t_mesh)

        for idx_t, tr in enumerate(trees):
            tx = float(tr["xy"][0]) - ox
            ty = float(tr["xy"][1]) - oy
            if math.hypot(tx, ty) > 420.0:
                continue
            h_scale = float(tr.get("height_m", 7.2)) / 6.0
            r_scale = float(tr.get("canopy_radius_m", 2.6)) / 2.25
            seed = float(tr.get("seed", 0.5))
            z_base_t = float(tr.get("z_base_m", 0.145))
            t_obj = bpy.data.objects.new(f"StreetTree_{idx_t}", tree_meshes[idx_t % len(tree_meshes)])
            t_obj.location = (tx, ty, z_base_t)
            t_obj.scale = (r_scale * (0.94 + 0.12 * seed), r_scale * (1.04 - 0.09 * seed), h_scale)
            t_obj.rotation_euler = (0.0, 0.0, seed * 2.0 * math.pi + 1.3 * idx_t)
            col_props.objects.link(t_obj)

    # 2. Architectural Cast-Aluminum Streetlamps
    if lamps:
        bm_l = bmesh.new()
        # Octagonal cast base plinth + tapered shaft + curved luminaire arm
        bmesh.ops.create_cone(
            bm_l, cap_ends=True, segments=8, radius1=0.18, radius2=0.13, depth=0.75,
            matrix=Matrix.Translation((0.0, 0.0, 0.375)),
        )
        bmesh.ops.create_cone(
            bm_l, cap_ends=True, segments=12, radius1=0.095, radius2=0.052, depth=5.65,
            matrix=Matrix.Translation((0.0, 0.0, 3.55)),
        )
        _bmesh_add_box(bm_l, 0.72, 0.0, 6.26, 1.52, 0.08, 0.075, mat_idx=0, smooth=True)
        _bmesh_add_box(bm_l, 1.38, 0.0, 6.22, 0.54, 0.24, 0.085, mat_idx=0, smooth=True)
        _bmesh_add_box(bm_l, 1.38, 0.0, 6.18, 0.44, 0.18, 0.028, mat_idx=1, smooth=False)

        lamp_mesh = bpy.data.meshes.new("SharedStreetlampMesh")
        bm_l.to_mesh(lamp_mesh)
        bm_l.free()
        lamp_mesh.materials.append(mats["dark_steel"])
        lamp_mesh.materials.append(mats["lamp_led"])

        is_dusk = time_of_day == "dusk_twilight"
        is_golden = time_of_day == "golden_afternoon"
        for idx_l, lp in enumerate(lamps):
            lx = float(lp["xy"][0]) - ox
            ly = float(lp["xy"][1]) - oy
            if math.hypot(lx, ly) > 420.0:
                continue
            yaw = float(lp.get("yaw_ccw_rad", 0.0))
            l_obj = bpy.data.objects.new(f"Streetlamp_{idx_l}", lamp_mesh)
            l_obj.location = (lx, ly, 0.145)
            l_obj.rotation_euler = (0.0, 0.0, yaw)
            col_props.objects.link(l_obj)

            if (is_dusk or is_golden) and (lx * lx + ly * ly) <= 95.0 * 95.0:
                pt_light = bpy.data.lights.new(f"LampPool_{idx_l}", type="POINT")
                pt_light.energy = 260.0 if is_dusk else 95.0
                pt_light.color = (1.0, 0.80, 0.50)
                pt_light.shadow_soft_size = 0.45
                pt_obj = bpy.data.objects.new(f"LampPool_{idx_l}", pt_light)
                pt_obj.location = (lx + 1.38 * math.cos(yaw), ly + 1.38 * math.sin(yaw), 6.02)
                col_props.objects.link(pt_obj)

    # 3. Protective Corner Sidewalk Bollards & Municipal Fire Hydrants
    if bollards:
        bm_bol = bmesh.new()
        bmesh.ops.create_cone(
            bm_bol, cap_ends=True, segments=14, radius1=0.075, radius2=0.072, depth=0.92,
            matrix=Matrix.Translation((0.0, 0.0, 0.46)),
        )
        for f_b in bm_bol.faces:
            f_b.material_index = 1 if f_b.normal.z > 0.7 else 0
            f_b.smooth = True
        bol_mesh = bpy.data.meshes.new("SharedBollardMesh")
        bm_bol.to_mesh(bol_mesh)
        bm_bol.free()
        bol_mesh.materials.append(mats["dark_steel"])
        bol_mesh.materials.append(mats["rim"])
        for idx_b, bol in enumerate(bollards):
            bx_p, by_p = float(bol["xy"][0]) - ox, float(bol["xy"][1]) - oy
            if math.hypot(bx_p, by_p) <= 185.0:
                b_obj = bpy.data.objects.new(f"Bollard_{idx_b}", bol_mesh)
                b_obj.location = (bx_p, by_p, 0.145)
                col_props.objects.link(b_obj)

    if hydrants:
        bm_hy = bmesh.new()
        bmesh.ops.create_cone(
            bm_hy, cap_ends=True, segments=12, radius1=0.115, radius2=0.105, depth=0.68,
            matrix=Matrix.Translation((0.0, 0.0, 0.34)),
        )
        bmesh.ops.create_cone(
            bm_hy, cap_ends=True, segments=10, radius1=0.135, radius2=0.065, depth=0.16,
            matrix=Matrix.Translation((0.0, 0.0, 0.74)),
        )
        _bmesh_add_box(bm_hy, 0.0, 0.0, 0.44, 0.32, 0.11, 0.11, mat_idx=1)
        for f_h in bm_hy.faces:
            f_h.smooth = True
        hy_mesh = bpy.data.meshes.new("SharedFireHydrantMesh")
        bm_hy.to_mesh(hy_mesh)
        bm_hy.free()
        hy_mesh.materials.append(mats["hydrant_red"])
        hy_mesh.materials.append(mats["rim"])
        for idx_h, hy in enumerate(hydrants):
            hx_p, hy_p = float(hy["xy"][0]) - ox, float(hy["xy"][1]) - oy
            if math.hypot(hx_p, hy_p) <= 220.0:
                h_obj = bpy.data.objects.new(f"FireHydrant_{idx_h}", hy_mesh)
                h_obj.location = (hx_p, hy_p, 0.145)
                col_props.objects.link(h_obj)

    # 4. Modern Teak-and-Steel Urban Park Benches & Ornamental Shrubs
    if benches:
        bm_bn = bmesh.new()
        # Cast-steel side frames (mat 0) + warm teak seat & backrest slats (mat 1)
        for sx_b in (-0.72, +0.72):
            _bmesh_add_box(bm_bn, sx_b, 0.0, 0.0, 0.08, 0.56, 0.44, mat_idx=0)
            _bmesh_add_box(bm_bn, sx_b, -0.24, 0.44, 0.06, 0.06, 0.42, mat_idx=0)
        _bmesh_add_box(bm_bn, 0.0, 0.02, 0.43, 1.72, 0.46, 0.055, mat_idx=1)
        _bmesh_add_box(bm_bn, 0.0, -0.22, 0.64, 1.72, 0.055, 0.24, mat_idx=1)
        bn_mesh = bpy.data.meshes.new("SharedParkBenchMesh")
        bm_bn.to_mesh(bn_mesh)
        bm_bn.free()
        bn_mesh.materials.append(mats["dark_steel"])
        bn_mesh.materials.append(mats.get("bench_wood", mats["bark"]))
        for idx_bn, bn in enumerate(benches):
            bx_p, by_p = float(bn["xy"][0]) - ox, float(bn["xy"][1]) - oy
            if math.hypot(bx_p, by_p) <= 260.0:
                bn_obj = bpy.data.objects.new(f"ParkBench_{idx_bn}", bn_mesh)
                bn_obj.location = (bx_p, by_p, float(bn.get("z_base_m", 0.145)))
                bn_obj.rotation_euler = (0.0, 0.0, float(bn.get("yaw_rad", 0.0)))
                col_props.objects.link(bn_obj)

    if shrubs:
        bm_sh = bmesh.new()
        for cl_i in range(5):
            ang_c = cl_i * (2.0 * math.pi / 5.0)
            r_c = 0.24 if cl_i > 0 else 0.0
            m_sh = (
                Matrix.Translation((r_c * math.cos(ang_c), r_c * math.sin(ang_c), 0.36 + 0.08 * (cl_i % 2)))
                @ Matrix.Diagonal((0.42, 0.38, 0.34, 1.0))
            )
            bmesh.ops.create_icosphere(bm_sh, subdivisions=2, radius=1.0, matrix=m_sh)
        for f_sh in bm_sh.faces:
            f_sh.material_index = 0
            f_sh.smooth = True
        sh_mesh = bpy.data.meshes.new("SharedParkShrubMesh")
        bm_sh.to_mesh(sh_mesh)
        bm_sh.free()
        sh_mesh.materials.append(mats["foliage"])
        for idx_sh, sh in enumerate(shrubs):
            sx_p, sy_p = float(sh["xy"][0]) - ox, float(sh["xy"][1]) - oy
            if math.hypot(sx_p, sy_p) <= 280.0:
                sc = float(sh.get("radius_m", 0.85)) / 0.68
                sh_obj = bpy.data.objects.new(f"ParkShrub_{idx_sh}", sh_mesh)
                sh_obj.location = (sx_p, sy_p, float(sh.get("z_base_m", 0.23)))
                sh_obj.scale = (sc, sc * (0.92 + 0.16 * (idx_sh % 2)), sc * 0.82)
                sh_obj.rotation_euler = (0.0, 0.0, 1.15 * idx_sh)
                col_props.objects.link(sh_obj)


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


# Canonical 3-aspect cantilevered mast-arm signal geometry (pole-local meters; ~1.4x scaled for 720p legibility)
SIGNAL_HOUSING_Y: float = 3.65
SIGNAL_HOUSING_Z0: float = 4.30
SIGNAL_HOUSING_HZ: float = 1.50  # z in [4.30, 5.80], exact center = 5.05
SIGNAL_HOUSING_LX: float = 0.32
SIGNAL_HOUSING_WY: float = 0.50
SIGNAL_LENS_RADIUS: float = 0.165
SIGNAL_ASPECT_Z_LOCAL: dict[str, float] = {
    "Red": 5.51,     # [5.345, 5.675] strictly inside [4.30, 5.80]
    "Yellow": 5.05,  # [4.885, 5.215] exact center of housing
    "Green": 4.59,   # [4.425, 4.755] strictly inside [4.30, 5.80]
}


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
    """Render cantilevered 3-aspect R/Y/G mast-arm traffic signals ONLY when is_signal_free == False."""
    if not signals:
        return
    from mathutils import Matrix

    ox, oy = origin_xy
    m_sig = bpy.data.materials.new("Mat_TrafficSignalLens")
    m_sig.use_nodes = True
    nt_s = m_sig.node_tree
    b_s = nt_s.nodes.get("Principled BSDF")
    oi_s = nt_s.nodes.new("ShaderNodeObjectInfo")
    nt_s.links.new(oi_s.outputs["Color"], b_s.inputs["Base Color"])
    nt_s.links.new(oi_s.outputs["Color"], b_s.inputs["Emission Color"])
    nt_s.links.new(oi_s.outputs["Alpha"], b_s.inputs["Emission Strength"])
    _set_input(b_s, "Roughness", 0.12)

    m_housing = bpy.data.materials.new("Mat_SignalHousingBlack")
    m_housing.use_nodes = True
    b_h = m_housing.node_tree.nodes.get("Principled BSDF")
    _set_input(b_h, "Base Color", (0.014, 0.015, 0.018, 1.0))
    _set_input(b_h, "Metallic", 0.18)
    _set_input(b_h, "Roughness", 0.56)

    # Cantilevered mast-arm gantry mesh (+Y extends out over approach lanes when yaw=heading_rad)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, segments=12, radius1=0.15, radius2=0.10, depth=6.30,
        matrix=Matrix.Translation((0.0, 0.0, 3.15)),
    )
    # Horizontal cantilever mast arm cleanly ABOVE the signal housing (z in [6.02, 6.14])
    _bmesh_add_box(bm, 0.0, 2.15, 6.02, 0.12, 4.45, 0.12, mat_idx=0, smooth=True)
    # Hanger mount bracket connecting signal housing top (5.80) to mast arm (6.02)
    _bmesh_add_box(bm, 0.0, SIGNAL_HOUSING_Y, SIGNAL_HOUSING_Z0 + SIGNAL_HOUSING_HZ, 0.10, 0.14, 0.24, mat_idx=0)
    # ~1.4x scaled 3-aspect vertical signal housing box (z in [4.30, 5.80]) + high-contrast matte backplate
    _bmesh_add_box(
        bm,
        0.0,
        SIGNAL_HOUSING_Y,
        SIGNAL_HOUSING_Z0,
        SIGNAL_HOUSING_LX,
        SIGNAL_HOUSING_WY,
        SIGNAL_HOUSING_HZ,
        mat_idx=1,
    )
    _bmesh_add_box(
        bm,
        0.0,
        SIGNAL_HOUSING_Y,
        SIGNAL_HOUSING_Z0 - 0.10,
        0.04,
        SIGNAL_HOUSING_WY + 0.18,
        SIGNAL_HOUSING_HZ + 0.20,
        mat_idx=1,
    )
    # Crisp hooded visors above & beside each lens on both -X (oncoming) and +X (opposite) faces
    # Shallow 0.10m overhang frames each lens cleanly while staying unobstructed from 34-40 deg aerial angles
    for z_loc in SIGNAL_ASPECT_Z_LOCAL.values():
        for side in (-1.0, 1.0):
            _bmesh_add_box(bm, side * 0.21, SIGNAL_HOUSING_Y, z_loc + 0.172, 0.10, 0.38, 0.024, mat_idx=1)
            _bmesh_add_box(bm, side * 0.205, SIGNAL_HOUSING_Y - 0.19, z_loc - 0.01, 0.09, 0.022, 0.19, mat_idx=1)
            _bmesh_add_box(bm, side * 0.205, SIGNAL_HOUSING_Y + 0.19, z_loc - 0.01, 0.09, 0.022, 0.19, mat_idx=1)

    gantry_mesh = bpy.data.meshes.new("SignalMastArmGantryMesh")
    bm.to_mesh(gantry_mesh)
    bm.free()
    gantry_mesh.materials.append(mats["dark_steel"])
    gantry_mesh.materials.append(m_housing)

    # Double-sided lens dome mesh (-X primary approach face & +X opposite face) so R/Y/G read clearly at 640x720
    bm_bulb = bmesh.new()
    for side in (-1.0, 1.0):
        m_lens = (
            Matrix.Translation((side * 0.145, 0.0, 0.0))
            @ Matrix.Diagonal((0.68, 1.0, 1.0, 1.0))
        )
        bmesh.ops.create_icosphere(bm_bulb, subdivisions=2, radius=SIGNAL_LENS_RADIUS, matrix=m_lens)
    for f_b in bm_bulb.faces:
        f_b.smooth = True
    bulb_mesh = bpy.data.meshes.new("SignalAspectLensMesh")
    bm_bulb.to_mesh(bulb_mesh)
    bm_bulb.free()
    bulb_mesh.materials.append(m_sig)

    frames_1b = list(range(1, frame_count + 1))
    for idx_s, sig in enumerate(signals):
        sx = float(sig["stop_xy"][0]) - ox
        sy = float(sig["stop_xy"][1]) - oy
        if math.hypot(sx, sy) > 260.0:
            continue
        tls_id = str(sig.get("tls_id", ""))
        link_idx = int(sig.get("link_index", 0))
        # Approach heading points toward junction; +90 deg left (+Y local) extends mast arm out over lanes!
        heading = float(sig.get("heading_rad", math.atan2(-sy, -sx)))

        p_obj = bpy.data.objects.new(f"TLSMastArm_{idx_s}", gantry_mesh)
        p_obj.location = (sx, sy, 0.12)
        p_obj.rotation_euler = (0.0, 0.0, heading)
        col_props.objects.link(p_obj)

        # 3 distinct double-sided lenses centered strictly inside the housing box [4.30, 5.80]
        aspects = (
            ("Red", SIGNAL_ASPECT_Z_LOCAL["Red"], (1.00, 0.03, 0.015), (0.05, 0.012, 0.012)),
            ("Yellow", SIGNAL_ASPECT_Z_LOCAL["Yellow"], (1.00, 0.62, 0.015), (0.055, 0.035, 0.008)),
            ("Green", SIGNAL_ASPECT_Z_LOCAL["Green"], (0.03, 0.96, 0.24), (0.008, 0.05, 0.016)),
        )
        lens_objs: dict[str, Any] = {}
        for asp_name, z_local, on_rgb, _ in aspects:
            l_obj = bpy.data.objects.new(f"TLSLens_{asp_name}_{idx_s}", bulb_mesh)
            l_obj.parent = p_obj
            l_obj.location = (0.0, SIGNAL_HOUSING_Y, z_local)
            l_obj.color = (on_rgb[0], on_rgb[1], on_rgb[2], 26.0 if asp_name == "Green" else 0.0)
            if hasattr(l_obj, "visible_shadow"):
                l_obj.visible_shadow = False
            if hasattr(l_obj, "visible_diffuse"):
                l_obj.visible_diffuse = False
            col_props.objects.link(l_obj)
            lens_objs[asp_name] = l_obj

        if tls_by_frame and len(tls_by_frame) >= frame_count:
            for asp_name, _, on_rgb, off_rgb in aspects:
                r_v, g_v, b_v, em_v = [], [], [], []
                for f_i in range(frame_count):
                    state_str = str(tls_by_frame[f_i].get(tls_id, "G"))
                    ch = state_str[link_idx] if 0 <= link_idx < len(state_str) else "G"
                    is_on = (
                        (asp_name == "Red" and ch in ("r", "R"))
                        or (asp_name == "Yellow" and ch in ("y", "Y"))
                        or (asp_name == "Green" and ch not in ("r", "R", "y", "Y"))
                    )
                    rgb = on_rgb if is_on else off_rgb
                    r_v.append(rgb[0])
                    g_v.append(rgb[1])
                    b_v.append(rgb[2])
                    em_v.append(30.0 if is_on else 0.0)
                lo = lens_objs[asp_name]
                _bake_fcurve_channel(lo, "color", 0, frames_1b, r_v, interpolation="CONSTANT")
                _bake_fcurve_channel(lo, "color", 1, frames_1b, g_v, interpolation="CONSTANT")
                _bake_fcurve_channel(lo, "color", 2, frames_1b, b_v, interpolation="CONSTANT")
                _bake_fcurve_channel(lo, "color", 3, frames_1b, em_v, interpolation="CONSTANT")


# ==============================================================================
# Sculpted 1:1 Collider-Exact Multi-Class Automotive Vehicle Builder
# ==============================================================================


# High-fidelity automotive longitudinal anchor stations:
# (u_x in [-0.490, +0.490], z_bot_frac, z_belt_frac, z_top_frac, y_plan_taper, y_roof_taper, is_cabin_zone)
_SCULPTED_ARCHETYPES: dict[str, tuple[tuple[float, float, float, float, float, float, bool], ...]] = {
    "compact_ev": (
        (-0.490, 0.25, 0.56, 0.58, 0.78, 0.72, False),
        (-0.460, 0.21, 0.58, 0.65, 0.92, 0.82, False),
        (-0.395, 0.19, 0.58, 0.86, 0.98, 0.78, True),
        (-0.220, 0.19, 0.56, 0.99, 1.00, 0.76, True),
        (0.020, 0.19, 0.54, 1.00, 1.00, 0.76, True),
        (0.245, 0.19, 0.52, 0.66, 0.99, 0.84, False),
        (0.395, 0.19, 0.47, 0.55, 0.95, 0.84, False),
        (0.465, 0.21, 0.42, 0.46, 0.88, 0.80, False),
        (0.490, 0.24, 0.36, 0.38, 0.74, 0.70, False),
    ),
    "sedan": (
        (-0.490, 0.24, 0.55, 0.57, 0.78, 0.74, False),
        (-0.455, 0.20, 0.57, 0.64, 0.93, 0.84, False),
        (-0.350, 0.19, 0.57, 0.67, 0.99, 0.84, False),
        (-0.200, 0.19, 0.56, 0.97, 1.00, 0.76, True),
        (0.055, 0.19, 0.54, 1.00, 1.00, 0.76, True),
        (0.245, 0.19, 0.52, 0.64, 1.00, 0.86, False),
        (0.405, 0.19, 0.47, 0.54, 0.96, 0.85, False),
        (0.468, 0.21, 0.41, 0.45, 0.88, 0.80, False),
        (0.490, 0.24, 0.35, 0.37, 0.74, 0.70, False),
    ),
    "suv": (
        (-0.490, 0.24, 0.56, 0.62, 0.80, 0.76, False),
        (-0.458, 0.20, 0.58, 0.92, 0.94, 0.80, True),
        (-0.350, 0.19, 0.57, 0.99, 1.00, 0.80, True),
        (-0.080, 0.19, 0.56, 1.00, 1.00, 0.80, True),
        (0.145, 0.19, 0.55, 0.98, 1.00, 0.80, True),
        (0.285, 0.19, 0.54, 0.65, 1.00, 0.88, False),
        (0.420, 0.20, 0.50, 0.58, 0.96, 0.86, False),
        (0.470, 0.22, 0.45, 0.50, 0.88, 0.82, False),
        (0.490, 0.25, 0.39, 0.42, 0.76, 0.72, False),
    ),
    "delivery_van": (
        (-0.490, 0.18, 0.52, 0.95, 0.88, 0.88, False),
        (-0.460, 0.16, 0.52, 1.00, 0.98, 0.93, False),
        (0.165, 0.16, 0.52, 1.00, 0.99, 0.93, True),
        (0.290, 0.16, 0.51, 0.96, 0.98, 0.89, True),
        (0.420, 0.17, 0.46, 0.59, 0.95, 0.88, False),
        (0.472, 0.19, 0.41, 0.48, 0.88, 0.82, False),
        (0.490, 0.21, 0.37, 0.41, 0.78, 0.74, False),
    ),
    "transit_bus": (
        (-0.492, 0.15, 0.48, 0.96, 0.90, 0.92, False),
        (-0.468, 0.14, 0.48, 1.00, 0.98, 0.96, True),
        (0.450, 0.14, 0.48, 1.00, 0.98, 0.96, True),
        (0.482, 0.15, 0.46, 0.94, 0.94, 0.92, True),
        (0.492, 0.17, 0.42, 0.62, 0.86, 0.85, False),
    ),
    "emergency": (
        (-0.490, 0.18, 0.52, 0.94, 0.88, 0.88, False),
        (-0.458, 0.16, 0.52, 0.98, 0.98, 0.92, False),
        (0.135, 0.16, 0.52, 0.98, 0.99, 0.92, True),
        (0.255, 0.16, 0.51, 0.95, 0.98, 0.88, True),
        (0.395, 0.17, 0.46, 0.59, 0.95, 0.88, False),
        (0.470, 0.19, 0.41, 0.48, 0.88, 0.82, False),
        (0.490, 0.21, 0.37, 0.41, 0.78, 0.74, False),
    ),
}


def _build_shared_wheel_mesh(
    bpy: Any,
    bmesh: Any,
    wheel_radius_m: float,
    tire_width_m: float,
    mats: Mapping[str, Any],
) -> Any:
    """Build rounded-shoulder vulcanized tire + 5-split-spoke alloy rim + ventilated brake rotor."""
    from mathutils import Matrix

    bm = bmesh.new()
    rot_x90 = Matrix.Rotation(0.5 * math.pi, 4, "X")

    # 1. Rounded-shoulder vulcanized rubber tire (3-ring profile so tire shoulder catches realistic skylight!)
    rim_r = 0.64 * wheel_radius_m
    sh_r = 0.955 * wheel_radius_m
    hw_t = 0.5 * tire_width_m
    hw_trd = 0.38 * tire_width_m
    n_seg = 28
    # Profile loop around tire cross-section: (-hw_t, rim_r) -> (-hw_t, sh_r) -> (-hw_trd, R) -> (+hw_trd, R) -> (+hw_t, sh_r) -> (+hw_t, rim_r)
    sec_pts = (
        (-hw_t * 0.92, rim_r),
        (-hw_t, 0.80 * wheel_radius_m),
        (-hw_t, sh_r),
        (-hw_trd, wheel_radius_m),
        (+hw_trd, wheel_radius_m),
        (+hw_t, sh_r),
        (+hw_t, 0.80 * wheel_radius_m),
        (+hw_t * 0.92, rim_r),
    )
    rings_tire: list[list[Any]] = []
    for k_s in range(n_seg):
        th = k_s * (2.0 * math.pi / float(n_seg))
        ct, st = math.cos(th), math.sin(th)
        rings_tire.append([bm.verts.new((rad_p * ct, y_p, rad_p * st)) for (y_p, rad_p) in sec_pts])

    for k_s in range(n_seg):
        r0 = rings_tire[k_s]
        r1 = rings_tire[(k_s + 1) % n_seg]
        for j_p in range(len(sec_pts) - 1):
            f_t = bm.faces.new((r0[j_p], r0[j_p + 1], r1[j_p + 1], r1[j_p]))
            f_t.material_index = 0
            f_t.smooth = True

    tire_faces = set(bm.faces)

    # 2. Recessed ventilated steel brake disc rotor inside wheel barrel (mat_idx=2)
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        segments=20,
        radius1=0.46 * wheel_radius_m,
        radius2=0.46 * wheel_radius_m,
        depth=0.45 * tire_width_m,
        matrix=rot_x90,
    )
    rotor_faces = set(bm.faces) - tire_faces
    for f_rt in rotor_faces:
        f_rt.material_index = 2
        f_rt.smooth = True

    # 3. Recessed 5-split-spoke machined alloy rim on both +Y and -Y wheel faces (mat_idx=1)
    pre_rim_faces = set(bm.faces)
    # Center lug hub
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        segments=18,
        radius1=0.20 * wheel_radius_m,
        radius2=0.20 * wheel_radius_m,
        depth=0.88 * tire_width_m,
        matrix=rot_x90,
    )
    # Outer alloy rim barrel lip
    bmesh.ops.create_cone(
        bm,
        cap_ends=False,
        segments=28,
        radius1=rim_r,
        radius2=rim_r,
        depth=0.90 * tire_width_m,
        matrix=rot_x90,
    )
    spoke_len = 0.86 * rim_r
    for side_sgn in (-1.0, 1.0):
        y_sp = side_sgn * (0.37 * tire_width_m)
        for k_sp in range(5):
            for split_off in (-0.11, +0.11):
                ang = k_sp * (2.0 * math.pi / 5.0) + split_off
                rot_y = Matrix.Rotation(ang, 4, "Y")
                m_sp = (
                    Matrix.Translation((0.0, y_sp, 0.0))
                    @ rot_y
                    @ Matrix.Translation((0.50 * spoke_len, 0.0, 0.0))
                    @ Matrix.Diagonal((spoke_len, 0.022, 0.055 * wheel_radius_m, 1.0))
                )
                bmesh.ops.create_cube(bm, size=1.0, matrix=m_sp)

    for f_rm in bm.faces:
        if f_rm not in pre_rim_faces:
            f_rm.material_index = 1
            f_rm.smooth = True

    mesh = bpy.data.meshes.new(f"WheelMesh_r{wheel_radius_m:.3f}")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats["tire"])
    mesh.materials.append(mats["rim"])
    mesh.materials.append(mats["brake_rotor"])
    return mesh


def _sample_sculpted_stations(
    anchors: Sequence[tuple[float, float, float, float, float, float, bool]],
    *,
    length_m: float,
    wheelbase_m: float,
    wheel_radius_m: float,
) -> list[tuple[float, float, float, float, float, float, bool, float]]:
    """Sample dense smooth cosine-interpolated longitudinal body stations + crisp wheelhouse pockets."""
    u_min = float(anchors[0][0])
    u_max = float(anchors[-1][0])
    u_axle = min(0.40, 0.5 * wheelbase_m / max(1.0, length_m))
    du_outer = min(0.098, 1.15 * wheel_radius_m / max(1.0, length_m))
    du_inner = max(0.044, du_outer - max(0.008, 0.042 / max(1.0, length_m)))

    dense_u: set[float] = {round(u_min, 5), round(u_max, 5)}
    for a in anchors:
        dense_u.add(round(float(a[0]), 5))
    # Add dense intermediate longitudinal stations (0.026 step) so hood, fenders, windshield, & fastback are silky-smooth!
    for idx in range(len(anchors) - 1):
        ua, ub = float(anchors[idx][0]), float(anchors[idx + 1][0])
        n_sub = max(3, int(math.ceil((ub - ua) / 0.026)))
        for k in range(1, n_sub):
            dense_u.add(round(ua + (ub - ua) * (k / float(n_sub)), 5))
    for sgn in (-1.0, 1.0):
        for off in (-du_outer, -du_inner, 0.0, +du_inner, +du_outer):
            uk = round(sgn * u_axle + off, 5)
            if u_min + 0.008 < uk < u_max - 0.008:
                dense_u.add(uk)

    sorted_u = sorted(dense_u)
    filtered_u = [sorted_u[0]]
    for u_val in sorted_u[1:]:
        if u_val - filtered_u[-1] >= 0.0055 or abs(u_val - sorted_u[-1]) < 1e-6:
            filtered_u.append(u_val)

    out: list[tuple[float, float, float, float, float, float, bool, float]] = []
    for u in filtered_u:
        # Smooth Hermite/cosine lookup between enclosing anchors
        seg_idx = 0
        for i in range(len(anchors) - 1):
            if float(anchors[i][0]) <= u <= float(anchors[i + 1][0]) + 1e-7:
                seg_idx = i
                break
        a0 = anchors[seg_idx]
        a1 = anchors[min(len(anchors) - 1, seg_idx + 1)]
        span = max(1e-6, float(a1[0]) - float(a0[0]))
        t_lin = max(0.0, min(1.0, (u - float(a0[0])) / span))
        t_sm = t_lin * t_lin * (3.0 - 2.0 * t_lin)

        zb = float(a0[1]) + t_sm * (float(a1[1]) - float(a0[1]))
        zbl = float(a0[2]) + t_sm * (float(a1[2]) - float(a0[2]))
        zt = float(a0[3]) + t_sm * (float(a1[3]) - float(a0[3]))
        yp = float(a0[4]) + t_sm * (float(a1[4]) - float(a0[4]))
        yr = float(a0[5]) + t_sm * (float(a1[5]) - float(a0[5]))
        is_cab = bool(a0[6] and a1[6])

        d_ax = min(abs(u - u_axle), abs(u + u_axle))
        if d_ax <= du_inner + 1e-5:
            arch_f = 1.0
        elif d_ax < du_outer:
            q = 1.0 - (d_ax - du_inner) / max(1e-5, du_outer - du_inner)
            arch_f = q * q * (3.0 - 2.0 * q)
        else:
            arch_f = 0.0

        out.append((u, zb, zbl, zt, yp, yr, is_cab, arch_f))
    return out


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
    """Build sculpted, 1:1 collider-exact automotive chassis + framed glass cabin + interior seats."""
    from mathutils import Matrix

    anchors = _SCULPTED_ARCHETYPES.get(archetype, _SCULPTED_ARCHETYPES["sedan"])
    stations = _sample_sculpted_stations(
        anchors,
        length_m=length_m,
        wheelbase_m=wheelbase_m,
        wheel_radius_m=wheel_radius_m,
    )
    bm = bmesh.new()

    # Body material slots:
    # 0: car_paint, 1: cabin_glass, 2: car_trim, 3: headlight, 4: av_ring, 5: emerg_stripe,
    # 6: cabin_interior, 7: av_pod_fairing
    inboard_wheel_hw = max(0.24 * width_m, 0.5 * track_width_m - 0.58 * tire_width_m)

    # 14-vertex sculpted cross-section loop (CCW looking from +X toward -X):
    # 0: underbody-R, 1: rocker-R, 2: lower-door-R, 3: shoulder-belt-R, 4: cantrail-R, 5: roof-crown-R,
    # 6: roof-center, 7: roof-crown-L, 8: cantrail-L, 9: shoulder-belt-L, 10: lower-door-L, 11: rocker-L, 12: underbody-L, 13: belly-center
    rings: list[tuple[list[Any], bool, float, float]] = []
    cab_u_vals = [st[0] for st in stations if st[6]]
    cab_u_min = min(cab_u_vals) if cab_u_vals else -0.18
    cab_u_max = max(cab_u_vals) if cab_u_vals else 0.12

    for u_x, zb_f, zbl_f, zt_f, yp_f, yr_f, is_cab, arch_f in stations:
        x = u_x * length_m
        z_top_edge = zt_f * height_m - wheel_radius_m
        z_roof_crown = z_top_edge + (0.026 * height_m if is_cab else 0.016 * height_m) * yp_f
        # Clamp roof crown strictly <= height_m - wheel_radius_m + 0.01
        z_roof_crown = min(height_m - wheel_radius_m + 0.01, z_roof_crown)

        z_bot_base = max(zb_f * height_m, 0.66 * wheel_radius_m) - wheel_radius_m
        z_bot = z_bot_base + arch_f * (0.36 * wheel_radius_m)
        z_rocker = z_bot + 0.055 * height_m + arch_f * (0.28 * wheel_radius_m)

        raw_belt = zbl_f * height_m - wheel_radius_m
        z_belt = min(z_top_edge - 0.032, max(z_rocker + 0.08, raw_belt))
        z_door_mid = 0.46 * z_rocker + 0.54 * z_belt

        hw_rocker = (1.0 - arch_f) * (0.455 * width_m * yp_f) + arch_f * inboard_wheel_hw
        hw_door = 0.496 * width_m * yp_f
        hw_belt = 0.486 * width_m * yp_f
        hw_roof = 0.485 * width_m * min(yp_f, yr_f)

        v_ring = [
            bm.verts.new((x, -0.72 * hw_rocker, z_bot)),
            bm.verts.new((x, -hw_rocker, z_rocker)),
            bm.verts.new((x, -hw_door, z_door_mid)),
            bm.verts.new((x, -hw_belt, z_belt)),
            bm.verts.new((x, -hw_roof, z_top_edge)),
            bm.verts.new((x, -0.87 * hw_roof, z_top_edge + 0.35 * (z_roof_crown - z_top_edge))),
            bm.verts.new((x, -0.44 * hw_roof, z_roof_crown)),
            bm.verts.new((x, 0.0, z_roof_crown + 0.004)),
            bm.verts.new((x, +0.44 * hw_roof, z_roof_crown)),
            bm.verts.new((x, +0.87 * hw_roof, z_top_edge + 0.35 * (z_roof_crown - z_top_edge))),
            bm.verts.new((x, +hw_roof, z_top_edge)),
            bm.verts.new((x, +hw_belt, z_belt)),
            bm.verts.new((x, +hw_door, z_door_mid)),
            bm.verts.new((x, +hw_rocker, z_rocker)),
            bm.verts.new((x, +0.72 * hw_rocker, z_bot)),
            bm.verts.new((x, 0.0, z_bot - 0.01)),
        ]
        rings.append((v_ring, is_cab, u_x, arch_f))

    n_ring_v = 16
    b_pillar_u = 0.52 * cab_u_min + 0.48 * cab_u_max
    # Explicit longitudinal cowl & rear-deck glass bounds so 87% of the sloped windshield & backlight is dark glass!
    non_cab_front = [float(a[0]) for a in anchors if (not a[6]) and float(a[0]) > cab_u_max + 1e-4]
    non_cab_rear = [float(a[0]) for a in anchors if (not a[6]) and float(a[0]) < cab_u_min - 1e-4]
    windshield_cowl_u = min(non_cab_front) if non_cab_front else (cab_u_max + 0.16)
    backlight_deck_u = max(non_cab_rear) if non_cab_rear else (cab_u_min - 0.14)

    for idx_r in range(len(rings) - 1):
        r0, cab0, u0, arch0 = rings[idx_r]
        r1, cab1, u1, arch1 = rings[idx_r + 1]
        u_mid = 0.5 * (u0 + u1)
        in_wheelhouse = max(arch0, arch1) > 0.35
        in_side_cabin = (cab_u_min - 0.020) <= u_mid <= (cab_u_max + 0.055)
        in_windshield = (cab_u_max - 0.005) <= u_mid <= (windshield_cowl_u - 0.010)
        in_backlight = (
            archetype in ("compact_ev", "sedan", "suv")
            and (backlight_deck_u + 0.010) <= u_mid <= (cab_u_min + 0.005)
        )
        is_b_pillar = (
            archetype in ("compact_ev", "sedan", "suv")
            and in_side_cabin
            and abs(u_mid - b_pillar_u) <= 0.020
        )

        for k in range(n_ring_v):
            kn = (k + 1) % n_ring_v
            f = bm.faces.new((r0[k], r1[k], r1[kn], r0[kn]))
            f.smooth = True
            if k in (14, 15, 0) or (in_wheelhouse and k in (1, 13)):
                # Underbody pan, lower rocker skirt, & dark recessed wheelhouse liner
                f.material_index = 2
            elif k in (3, 10) and (in_side_cabin or (in_windshield and u_mid <= cab_u_max + 0.065)):
                # Side greenhouse windows + front quarter glass (framed cleanly by painted cantrails & B-pillar!)
                f.material_index = 2 if is_b_pillar else 1
            elif k in (4, 5, 6, 7, 8, 9) and (in_windshield or in_backlight):
                # Full-width (87%) sloped front windshield & rear glass framed by razor-thin painted A/C-pillars (k=4,9)!
                f.material_index = 0 if k in (4, 9) else 1
            elif k in (5, 6, 7, 8) and (cab0 and cab1) and archetype == "compact_ev":
                # Sleek panoramic tinted glass roof center panel on modern EVs
                f.material_index = 1
            elif is_emergency and k in (2, 11) and -0.40 <= u_mid <= 0.22:
                f.material_index = 5
            else:
                f.material_index = 0

    # Smooth rounded nose & tail bumper endcaps
    r_rear = rings[0][0]
    f_rear = bm.faces.new(tuple(reversed(r_rear)))
    f_rear.material_index = 2
    r_front = rings[-1][0]
    f_front = bm.faces.new(tuple(r_front))
    f_front.material_index = 2

    # Subtle Interior Cabin Silhouette (Dashboard cowl + Front & Rear Bucket Seats visible through refractive glass!)
    if archetype in ("compact_ev", "sedan", "suv"):
        z_seat_base = 0.26 * height_m - wheel_radius_m
        seat_h = 0.42 * height_m
        # Dashboard cowl inside windshield
        _bmesh_add_box(
            bm,
            (cab_u_max + 0.03) * length_m,
            0.0,
            z_seat_base + 0.14 * height_m,
            0.12 * length_m,
            0.66 * width_m,
            0.16 * height_m,
            mat_idx=6,
            smooth=True,
        )
        # Front left & right seats + headrests
        for s_y in (-0.20 * width_m, +0.20 * width_m):
            _bmesh_add_box(
                bm,
                (b_pillar_u + 0.03) * length_m,
                s_y,
                z_seat_base,
                0.09 * length_m,
                0.24 * width_m,
                seat_h,
                mat_idx=6,
                smooth=True,
            )

    # Crisp Wrap-Around Glowing LED DRL + Projector Headlamps & Lower Intake Grille (strictly inside [-L/2, +L/2])
    u_front_skin = abs(float(stations[-1][0]))
    u_rear_skin = abs(float(stations[0][0]))
    x_front_skin = u_front_skin * length_m
    lx_front = min(0.024, max(0.012, 0.5 * length_m - x_front_skin - 0.002))
    x_nose = x_front_skin + 0.5 * lx_front
    z_hl = 0.31 * height_m - wheel_radius_m
    for sgn in (-1.0, 1.0):
        # Dark headlamp housing bezel
        _bmesh_add_box(
            bm, x_nose - 0.002, sgn * (0.31 * width_m), z_hl - 0.006,
            lx_front * 0.9, 0.24 * width_m, 0.072 * height_m, mat_idx=2
        )
        # Bold crisp cool-white LED DRL signature bar + projector core (legible from drone height!)
        _bmesh_add_box(
            bm, x_nose + 0.002, sgn * (0.31 * width_m), z_hl + 0.014,
            lx_front * 1.05, 0.22 * width_m, 0.040 * height_m, mat_idx=3
        )
    # Recessed lower aerodynamic intake grille
    _bmesh_add_box(
        bm, x_nose - 0.002, 0.0, 0.20 * height_m - wheel_radius_m,
        lx_front * 0.85, 0.46 * width_m, 0.058 * height_m, mat_idx=2
    )

    # Sculpted Aerodynamic Wing Mirrors (strictly inside [-W/2, +W/2])
    x_mir = (cab_u_max + 0.015) * length_m if archetype != "transit_bus" else 0.44 * length_m
    z_mir = 0.55 * height_m - wheel_radius_m
    for sgn in (-1.0, 1.0):
        _bmesh_add_box(
            bm, x_mir, sgn * (0.5 * width_m - 0.042), z_mir,
            0.14, 0.080, 0.056, mat_idx=0, smooth=True
        )

    # Bake smooth automotive edge bevel ONCE on the shared body mesh (zero per-object modifier BVH overhead!)
    bm.normal_update()
    crease_edges = [
        e for e in bm.edges
        if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(26.0)
    ]
    if crease_edges:
        bmesh.ops.bevel(
            bm,
            geom=crease_edges,
            offset=0.020,
            offset_type="OFFSET",
            segments=2,
            profile=0.52,
            affect="EDGES",
            clamp_overlap=True,
        )
    for f_sm in bm.faces:
        f_sm.smooth = True

    # Clean In-World AV vs Human Roof Signature (sleek cylindrical dark-glass Waymo-style LiDAR puck, zero white tiles!):
    z_roof_top = height_m - wheel_radius_m
    if is_av and not is_emergency:
        x_dome = 0.04 * length_m if archetype != "transit_bus" else 0.36 * length_m
        # Thin dark-gunmetal aerodynamic base collar (mat_idx=7)
        v_collar = len(bm.verts)
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            segments=28,
            radius1=0.175,
            radius2=0.148,
            depth=0.020,
            matrix=Matrix.Translation((x_dome, 0.0, z_roof_top + 0.004)),
        )
        bm.verts.index_update()
        for f_col in bm.faces:
            if any(v.index >= v_collar for v in f_col.verts):
                f_col.material_index = 7
                f_col.smooth = True

        # Sleek dark-tinted cylindrical optical LiDAR puck + satin dark cap
        v_pre = len(bm.verts)
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            segments=28,
            radius1=0.142,
            radius2=0.128,
            depth=0.056,
            matrix=Matrix.Translation((x_dome, 0.0, z_roof_top + 0.040)),
        )
        bm.verts.index_update()
        for f_lid in bm.faces:
            if any(v.index >= v_pre for v in f_lid.verts):
                f_lid.material_index = 4 if abs(f_lid.normal.z) < 0.65 else 7
                f_lid.smooth = True
    elif not is_av and not is_emergency:
        # Human-driven car: clean roof with tiny rear shark-fin radio antenna
        _bmesh_add_box(
            bm, (cab_u_min + 0.04) * length_m, 0.0, z_roof_top - 0.01,
            0.13, 0.035, 0.055, mat_idx=0, smooth=True
        )

    body_mesh = bpy.data.meshes.new(f"VehBody_{archetype}_{length_m:.2f}_{width_m:.2f}")
    bm.to_mesh(body_mesh)
    bm.free()
    body_mesh.materials.append(mats["car_paint"])
    body_mesh.materials.append(mats["cabin_glass"])
    body_mesh.materials.append(mats["car_trim"])
    body_mesh.materials.append(mats["headlight"])
    body_mesh.materials.append(mats["av_ring"])
    body_mesh.materials.append(mats["emerg_stripe"])
    body_mesh.materials.append(mats["cabin_interior"])
    body_mesh.materials.append(mats["av_pod_fairing"])

    # Dynamic Rear Ruby Brake Lightbar + Sculpted Tail Clusters + High-Mount CHMSL 3rd Brake Light (strictly >= -L/2)
    bm_br = bmesh.new()
    x_rear_skin = -u_rear_skin * length_m
    lx_rear = min(0.024, max(0.012, 0.5 * length_m - abs(x_rear_skin) - 0.002))
    x_tail = x_rear_skin - 0.5 * lx_rear
    z_tail = 0.43 * height_m - wheel_radius_m
    _bmesh_add_box(bm_br, x_tail - 0.001, 0.0, z_tail + 0.022, lx_rear, 0.72 * width_m, 0.028, mat_idx=0)
    for sgn in (-1.0, 1.0):
        _bmesh_add_box(
            bm_br, x_tail - 0.001, sgn * (0.30 * width_m), z_tail - 0.006,
            lx_rear, 0.21 * width_m, 0.058 * height_m, mat_idx=0
        )
    # High-mount 3rd brake light strip (CHMSL) on rear roofline so braking reads effortlessly from elevated drone!
    if archetype in ("compact_ev", "sedan", "suv"):
        _bmesh_add_box(
            bm_br, (cab_u_min - 0.01) * length_m, 0.0, z_roof_top - 0.025,
            0.035, 0.28 * width_m, 0.028, mat_idx=0
        )
    brake_mesh = bpy.data.meshes.new(f"VehBrake_{archetype}_{length_m:.2f}")
    bm_br.to_mesh(brake_mesh)
    bm_br.free()
    brake_mesh.materials.append(mats["brake_light"])

    # Dynamic Left (+Y) & Right (-Y) Amber Turn Blinker Strips (front corner + rear corner + wing mirror repeater!)
    blinker_meshes: dict[str, Any] = {}
    for side_key, sgn in (("left", 1.0), ("right", -1.0)):
        bm_bl = bmesh.new()
        y_bl = sgn * (0.37 * width_m)
        _bmesh_add_box(bm_bl, x_nose + 0.002, y_bl, z_hl - 0.022, lx_front * 1.1, 0.14 * width_m, 0.036, mat_idx=0)
        _bmesh_add_box(bm_bl, x_tail - 0.002, y_bl, z_tail - 0.042, lx_rear * 1.1, 0.14 * width_m, 0.036, mat_idx=0)
        # Wing-mirror amber repeater LED visible from elevated drone angle
        _bmesh_add_box(bm_bl, x_mir + 0.02, sgn * (0.5 * width_m - 0.032), z_mir + 0.026, 0.09, 0.045, 0.022, mat_idx=0)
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

    if is_emergency:
        z_bar = height_m - wheel_radius_m
        x_bar = 0.14 * length_m
        bm_er = bmesh.new()
        _bmesh_add_box(bm_er, x_bar, 0.22 * width_m, z_bar, 0.22, 0.34 * width_m, 0.085, mat_idx=0)
        m_er = bpy.data.meshes.new(f"VehEmergRed_{length_m:.2f}")
        bm_er.to_mesh(m_er)
        bm_er.free()
        m_er.materials.append(mats["emerg_red"])

        bm_eb = bmesh.new()
        _bmesh_add_box(bm_eb, x_bar, -0.22 * width_m, z_bar, 0.22, 0.34 * width_m, 0.085, mat_idx=0)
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
    """Instantiate 1:1 collider-accurate vehicles and bake C^2 kinematics via foreach_set."""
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
        track_w = max(0.6, width_m - tire_w - 0.016)

        c_key = (
            archetype,
            round(length_m, 4),
            round(width_m, 4),
            round(height_m, 4),
            round(wheelbase_m, 4),
            round(wheel_r, 4),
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

        w_key = (round(wheel_r, 4), round(tire_w, 4))
        if w_key not in wheel_cache:
            wheel_cache[w_key] = _build_shared_wheel_mesh(bpy, bmesh, wheel_r, tire_w, mats)
        w_mesh = wheel_cache[w_key]

        root_empty = bpy.data.objects.new(f"VehRoot_{vid}", None)
        root_empty.rotation_mode = "XYZ"
        col_vehicles.objects.link(root_empty)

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

    bm_torso = bmesh.new()
    # Sculpted commuter jacket torso (mat 0) + neck + head (mat 1) + backpack (mat 2) + hair cap (mat 3)
    bmesh.ops.create_cone(
        bm_torso,
        cap_ends=True,
        segments=14,
        radius1=0.205,
        radius2=0.228,
        depth=0.60,
        matrix=Matrix.Translation((0.0, 0.0, 1.14)) @ Matrix.Diagonal((0.80, 1.18, 1.0, 1.0)),
    )
    v_h = len(bm_torso.verts)
    bmesh.ops.create_icosphere(
        bm_torso,
        subdivisions=2,
        radius=0.125,
        matrix=Matrix.Translation((0.0, 0.0, 1.58)),
    )
    v_pk = len(bm_torso.verts)
    # Sculpted commuter backpack on -X back of torso for crisp 3D depth & readability from drone height!
    _bmesh_add_box(bm_torso, -0.195, 0.0, 0.96, 0.16, 0.30, 0.42, mat_idx=2, smooth=True)
    v_hr = len(bm_torso.verts)
    # Realistic hair cap crown on upper-rear of head
    bmesh.ops.create_icosphere(
        bm_torso,
        subdivisions=2,
        radius=0.130,
        matrix=Matrix.Translation((-0.015, 0.0, 1.615)) @ Matrix.Diagonal((1.0, 0.98, 0.78, 1.0)),
    )
    bm_torso.verts.index_update()
    for f in bm_torso.faces:
        max_vi = max(v.index for v in f.verts)
        if max_vi >= v_hr:
            f.material_index = 3
        elif max_vi >= v_pk:
            f.material_index = 2
        elif max_vi >= v_h:
            f.material_index = 1
        else:
            f.material_index = 0
        f.smooth = True
    torso_mesh = bpy.data.meshes.new("SharedPedTorsoMesh")
    bm_torso.to_mesh(torso_mesh)
    bm_torso.free()
    torso_mesh.materials.append(mats["ped_cloth"])
    torso_mesh.materials.append(mats["ped_skin"])
    torso_mesh.materials.append(mats.get("ped_backpack", mats["ped_pants"]))
    torso_mesh.materials.append(mats.get("ped_hair", mats["ped_pants"]))

    bm_leg = bmesh.new()
    bmesh.ops.create_cone(
        bm_leg,
        cap_ends=True,
        segments=10,
        radius1=0.070,
        radius2=0.086,
        depth=0.78,
        matrix=Matrix.Translation((0.0, 0.0, -0.39)),
    )
    v_sh = len(bm_leg.verts)
    # Sculpted dark walking shoe at base of leg
    _bmesh_add_box(bm_leg, 0.045, 0.0, -0.84, 0.22, 0.10, 0.08, mat_idx=1, smooth=True)
    bm_leg.verts.index_update()
    for f_l in bm_leg.faces:
        f_l.material_index = 1 if any(v.index >= v_sh for v in f_l.verts) else 0
        f_l.smooth = True
    leg_mesh = bpy.data.meshes.new("SharedPedLegMesh")
    bm_leg.to_mesh(leg_mesh)
    bm_leg.free()
    leg_mesh.materials.append(mats["ped_pants"])
    leg_mesh.materials.append(mats.get("ped_shoe", mats["ped_pants"]))

    bm_arm = bmesh.new()
    bmesh.ops.create_cone(
        bm_arm,
        cap_ends=True,
        segments=10,
        radius1=0.050,
        radius2=0.062,
        depth=0.56,
        matrix=Matrix.Translation((0.0, 0.0, -0.28)),
    )
    for f_a in bm_arm.faces:
        f_a.smooth = True
    arm_mesh = bpy.data.meshes.new("SharedPedArmMesh")
    bm_arm.to_mesh(arm_mesh)
    bm_arm.free()
    arm_mesh.materials.append(mats["ped_cloth"])

    # Vivid, photographic urban outerwear palette so pedestrians read effortlessly on white crosswalks!
    apparel_palette = (
        (0.76, 0.10, 0.08),  # Crimson Coral Parka
        (0.06, 0.28, 0.72),  # Cobalt Blue Jacket
        (0.82, 0.56, 0.05),  # Mustard Gold Raincoat
        (0.05, 0.48, 0.44),  # Deep Teal Anorak
        (0.84, 0.30, 0.04),  # Tangerine Windbreaker
        (0.08, 0.46, 0.18),  # Emerald Puffer
        (0.56, 0.08, 0.26),  # Berry Burgundy Coat
        (0.32, 0.14, 0.62),  # Royal Indigo Jacket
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
        leg_l.location = (0.0, +0.098, 0.84)
        leg_l.parent = p_root
        col_peds.objects.link(leg_l)

        leg_r = bpy.data.objects.new(f"PedLegR_{pid}", leg_mesh)
        leg_r.rotation_mode = "XYZ"
        leg_r.location = (0.0, -0.098, 0.84)
        leg_r.parent = p_root
        col_peds.objects.link(leg_r)

        arm_l = bpy.data.objects.new(f"PedArmL_{pid}", arm_mesh)
        arm_l.rotation_mode = "XYZ"
        arm_l.color = (c_rgb[0], c_rgb[1], c_rgb[2], 1.0)
        arm_l.location = (0.0, +0.24, 1.36)
        arm_l.parent = p_root
        col_peds.objects.link(arm_l)

        arm_r = bpy.data.objects.new(f"PedArmR_{pid}", arm_mesh)
        arm_r.rotation_mode = "XYZ"
        arm_r.color = (c_rgb[0], c_rgb[1], c_rgb[2], 1.0)
        arm_r.location = (0.0, -0.24, 1.36)
        arm_r.parent = p_root
        col_peds.objects.link(arm_r)

        frames_1b, xs, ys, zs, yaws = [], [], [], [], []
        swing_l, swing_r, arm_sw_l, arm_sw_r = [], [], [], []
        torso_bobs, arm_zs = [], []
        for kf in kfs:
            frames_1b.append(int(kf["frame_idx"]) + 1)
            xs.append(float(kf["x"]) - ox)
            ys.append(float(kf["y"]) - oy)
            zs.append(float(kf.get("z", 0.0)))
            yaws.append(float(kf["yaw"]))
            spd = float(kf.get("speed_mps", 0.0))
            phi = float(kf.get("stride_phase_rad", 0.0))
            gait_s = min(1.0, spd / 1.15)
            amp = math.radians(30.0) * gait_s
            sw = amp * math.sin(phi)
            swing_l.append(+sw)
            swing_r.append(-sw)
            arm_sw_l.append(-0.80 * sw)
            arm_sw_r.append(+0.80 * sw)
            # Subtle local torso gait bob (keeps PedRoot at exact 0.00000000 m simulated XY!)
            bob = 0.032 * gait_s * abs(math.sin(phi))
            torso_bobs.append(bob)
            arm_zs.append(1.36 + bob)

        _bake_fcurve_channel(p_root, "location", 0, frames_1b, xs)
        _bake_fcurve_channel(p_root, "location", 1, frames_1b, ys)
        _bake_fcurve_channel(p_root, "location", 2, frames_1b, zs)
        _bake_fcurve_channel(p_root, "rotation_euler", 2, frames_1b, yaws)

        _bake_fcurve_channel(t_obj, "location", 2, frames_1b, torso_bobs)
        _bake_fcurve_channel(leg_l, "rotation_euler", 1, frames_1b, swing_l)
        _bake_fcurve_channel(leg_r, "rotation_euler", 1, frames_1b, swing_r)
        _bake_fcurve_channel(arm_l, "rotation_euler", 1, frames_1b, arm_sw_l)
        _bake_fcurve_channel(arm_r, "rotation_euler", 1, frames_1b, arm_sw_r)
        _bake_fcurve_channel(arm_l, "location", 2, frames_1b, arm_zs)
        _bake_fcurve_channel(arm_r, "location", 2, frames_1b, arm_zs)

        _bake_visibility_span([t_obj, leg_l, leg_r, arm_l, arm_r], min(frames_1b), max(frames_1b), frame_count)


# ==============================================================================
# Toggleable 3D Bezier Neural DBN Causal Filaments (Sleek Tapered Holographic Ribbons)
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

    # Shared aerodynamic directional taper profile (0.42 at src -> 1.00 mid-arch -> 0.22 pointed tip at dst!)
    taper_data = bpy.data.curves.new("DBNArcTaperProfile", type="CURVE")
    taper_data.dimensions = "2D"
    t_spl = taper_data.splines.new("POLY")
    taper_pts = (
        (0.00, 0.42, 0.0, 1.0),
        (0.18, 0.88, 0.0, 1.0),
        (0.50, 1.00, 0.0, 1.0),
        (0.82, 0.72, 0.0, 1.0),
        (1.00, 0.22, 0.0, 1.0),
    )
    t_spl.points.add(len(taper_pts) - 1)
    for idx_tp, co_tp in enumerate(taper_pts):
        t_spl.points[idx_tp].co = co_tp
    taper_obj = bpy.data.objects.new("DBNArcTaperProfile", taper_data)
    taper_obj.hide_render = True
    taper_obj.hide_viewport = True
    col_dbn.objects.link(taper_obj)

    curve_pool: list[Any] = []
    for i in range(max_arcs):
        cdata = bpy.data.curves.new(f"DBNArcCurve_{i}", type="CURVE")
        cdata.dimensions = "3D"
        cdata.resolution_u = 20
        cdata.bevel_depth = 0.042
        cdata.bevel_resolution = 4
        cdata.taper_object = taper_obj
        if hasattr(cdata, "use_fill_caps"):
            cdata.use_fill_caps = True
        cdata.materials.append(mats["dbn_arc"])
        spl = cdata.splines.new("BEZIER")
        spl.bezier_points.add(1)
        cobj = bpy.data.objects.new(f"DBNArc_{i}", cdata)
        cobj.color = (0.00, 0.78, 1.00, 0.85)
        # Holographic filaments NEVER cast shadows, asphalt glossy puddles, or window glare streaks!
        if hasattr(cobj, "visible_shadow"):
            cobj.visible_shadow = False
        if hasattr(cobj, "visible_diffuse"):
            cobj.visible_diffuse = False
        if hasattr(cobj, "visible_glossy"):
            cobj.visible_glossy = False
        if hasattr(cobj, "visible_transmission"):
            cobj.visible_transmission = False
        if hasattr(cobj, "visible_volume_scatter"):
            cobj.visible_volume_scatter = False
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

            omega = max(0.0, min(1.0, float(arc.get("omega", 0.75))))
            etype = str(arc.get("edge_type", "CONFLICT")).upper()
            if etype == "PEDESTRIAN":
                # Warm coral-gold for pedestrian-root yielding edge
                cobj.color = (1.00, 0.30, 0.04, 0.42 + 0.58 * omega)
                cobj.data.bevel_depth = 0.028 + 0.044 * omega
            elif etype == "FOLLOW":
                # Subtle delicate ice-blue for same-lane follow
                cobj.color = (0.24, 0.56, 0.94, 0.16 + 0.30 * omega)
                cobj.data.bevel_depth = 0.014 + 0.018 * omega
            else:
                # Vivid electric cyan for vehicle-to-vehicle crossing/merging precedence
                cobj.color = (0.00, 0.78, 1.00, 0.38 + 0.62 * omega)
                cobj.data.bevel_depth = 0.024 + 0.042 * omega

    bpy.app.handlers.frame_change_pre.clear()
    bpy.app.handlers.frame_change_pre.append(_update_dbn_on_frame)
    _update_dbn_on_frame(bpy.context.scene)


# ==============================================================================
# Stabilized Cinema Drone & Multi-Angle Camera Rigs with 3D Sightline Guarantee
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
    """Ensure camera position and sightline to hero focus never sit inside or behind an OSM building."""
    ox, oy = origin_xy
    for b in buildings:
        h_b = float(b.get("height_m", 10.0)) + float(b.get("parapet_height_m", 0.7))
        if cz > h_b + 3.0:
            continue
        fp = [(float(p[0]) - ox, float(p[1]) - oy) for p in (b.get("footprint") or ())]
        if len(fp) < 3:
            continue
        occluded = False
        for u_chk in (0.0, 0.18, 0.36, 0.54, 0.72):
            rz = cz + u_chk * (1.0 - cz)
            if rz <= h_b + 1.5:
                rx = cx + u_chk * (tx - cx)
                ry = cy + u_chk * (ty - cy)
                if _point_in_poly_2d(rx, ry, fp):
                    occluded = True
                    break
        if occluded:
            dx, dy = cx - tx, cy - ty
            dist = max(1e-3, math.hypot(dx, dy))
            if cz < 18.0:
                pull_dist = min(dist, 19.5)
                cx_new = tx + (dx / dist) * pull_dist
                cy_new = ty + (dy / dist) * pull_dist
                if not _point_in_poly_2d(cx_new, cy_new, fp):
                    cx, cy = cx_new, cy_new
                else:
                    cz = max(cz, h_b + 4.0)
            else:
                cz = max(cz, h_b + 4.5)
    return cx, cy, cz


def _compute_smooth_arc_z_lift(
    cam_pts: Sequence[tuple[float, float, float]],
    tgt_pts: Sequence[tuple[float, float, float]],
    buildings: Sequence[Mapping[str, Any]],
    origin_xy: tuple[float, float],
    *,
    lower_margin_deg: float = 9.0,
    clearance_m: float = 3.0,
    max_lift_m: float = 14.0,
) -> float:
    """Compute a uniform smooth vertical lift so NO building occludes the center or near-lower frustum."""
    if not cam_pts or not buildings:
        return 0.0
    ox, oy = origin_xy
    n_pts = len(cam_pts)
    sample_idxs = sorted({int(round(k * (n_pts - 1) / 8.0)) for k in range(9)}) if n_pts > 9 else list(range(n_pts))

    # Pre-convert building footprints & bounding boxes once
    b_entries: list[tuple[float, float, float, float, float, list[tuple[float, float]]]] = []
    for b in buildings:
        fp_raw = b.get("footprint") or ()
        if len(fp_raw) < 3:
            continue
        fp = [(float(p[0]) - ox, float(p[1]) - oy) for p in fp_raw]
        h_top = float(b.get("height_m", 10.0)) + float(b.get("parapet_height_m", 0.7)) + clearance_m
        xs_b = [p[0] for p in fp]
        ys_b = [p[1] for p in fp]
        b_entries.append((min(xs_b), max(xs_b), min(ys_b), max(ys_b), h_top, fp))

    req_lift = 0.0
    tan_lo = math.tan(math.radians(lower_margin_deg))
    for idx in sample_idxs:
        cx, cy, cz = cam_pts[idx]
        tx, ty, tz = tgt_pts[idx]
        horiz = max(1e-3, math.hypot(tx - cx, ty - cy))
        min_rx, max_rx = min(cx, tx) - 1.5, max(cx, tx) + 1.5
        min_ry, max_ry = min(cy, ty) - 1.5, max(cy, ty) + 1.5
        for bx0, bx1, by0, by1, h_top, fp in b_entries:
            if bx1 < min_rx or bx0 > max_rx or by1 < min_ry or by0 > max_ry:
                continue
            for u in (0.0, 0.12, 0.24, 0.36, 0.48, 0.62, 0.76):
                rx = cx + u * (tx - cx)
                ry = cy + u * (ty - cy)
                if not (bx0 <= rx <= bx1 and by0 <= ry <= by1):
                    continue
                if not _point_in_poly_2d(rx, ry, fp):
                    continue
                rz_center = cz + u * (tz - cz)
                # Also guard near-foreground lower frustum against rooftop intrusion (u <= 0.48)
                dz_frustum = (u * horiz * tan_lo) if u <= 0.48 else 0.0
                rz_eff = rz_center - dz_frustum
                if rz_eff < h_top:
                    # Lifting camera by dZ lifts ray at parameter u by (1 - u) * dZ
                    denom = max(0.25, 1.0 - u)
                    req_lift = max(req_lift, (h_top - rz_eff) / denom)
    return min(max_lift_m, max(0.0, req_lift))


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
    aerial_az = float(hero.get("aerial_azimuth_rad", base_az))
    aerial_rad = float(hero.get("aerial_standoff_m", 54.0))
    aerial_z = float(hero.get("aerial_height_m", 42.0))
    buildings = list((package.get("scene") or {}).get("buildings") or ())
    fps_val = max(1, int(package.get("fps", 24)))
    clip_dur_s = float(frame_count) / float(fps_val)

    focus_empty = bpy.data.objects.new("CameraFocusTarget", None)
    focus_empty.location = (fx, fy, 0.85)
    root_col.objects.link(focus_empty)

    cam_data = bpy.data.cameras.new(name=f"Cam_{config.camera_preset}")
    cam_data.clip_start = 0.25
    cam_data.clip_end = 2800.0
    if config.vertical_fov_lock_16_9:
        # Match exact vertical FOV of 16:9 36mm sensor (height = 20.25mm) on 960x1080 / 640x720 split-screen half-frames!
        cam_data.sensor_fit = "VERTICAL"
        cam_data.sensor_height = 20.25
    else:
        cam_data.sensor_fit = "HORIZONTAL"
        cam_data.sensor_width = 36.0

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

    if preset == "cinematic_approach_weave":
        # Lower, immersive 32-38 deg hero weaving preset showing 50-65m upstream corridor + full intersection box
        # with silky-smooth slow ~20 deg orbital/crane glide over 24-30 s!
        cam_data.lens = 24.0 if config.vertical_fov_lock_16_9 else 30.0
        if config.use_dof:
            cam_data.dof.aperture_fstop = max(9.0, float(config.fstop))
        app_tgt_raw = hero.get("approach_target_xy") or [fx + ox, fy + oy]
        tx0 = float(app_tgt_raw[0]) - ox
        ty0 = float(app_tgt_raw[1]) - oy
        app_az = float(hero.get("approach_azimuth_rad", aerial_az))
        app_rad = float(hero.get("approach_standoff_m", 50.0))
        app_z = float(hero.get("approach_height_m", 35.0))
        raw_sweep = float(hero.get("orbit_sweep_deg", 20.0))
        # Scale sweep gracefully on short test clips while preserving full ~20 deg glide on 24-30 s showcase clips
        eff_sweep_deg = raw_sweep if clip_dur_s >= 18.0 else max(9.0, raw_sweep * (clip_dur_s / 24.0))
        sweep_rad = math.radians(eff_sweep_deg)

        raw_cam_pts: list[tuple[float, float, float]] = []
        raw_tgt_pts: list[tuple[float, float, float]] = []
        for i, _ in enumerate(frames_1b):
            u = i / float(max(1, frame_count - 1))
            u_sm = u * u * (3.0 - 2.0 * u)
            az_i = app_az + (-0.5 * sweep_rad + sweep_rad * u_sm)
            rad_i = app_rad - 2.2 * math.sin(math.pi * u)
            z_i = app_z - 1.1 * math.sin(math.pi * u)
            # Subtle target breath gently favoring upstream approach -> junction core
            blend_t = 0.25 * math.sin(math.pi * u)
            tx_i = tx0 + blend_t * (fx - tx0)
            ty_i = ty0 + blend_t * (fy - ty0)
            raw_cam_pts.append((tx_i + rad_i * math.cos(az_i), ty_i + rad_i * math.sin(az_i), z_i))
            raw_tgt_pts.append((tx_i, ty_i, 1.05))

        dz_lift = _compute_smooth_arc_z_lift(
            raw_cam_pts, raw_tgt_pts, buildings, origin_xy, lower_margin_deg=8.0, clearance_m=2.8, max_lift_m=10.0
        )
        for (cx_i, cy_i, cz_i), (tx_i, ty_i, tz_i) in zip(raw_cam_pts, raw_tgt_pts, strict=True):
            cam_xs.append(cx_i)
            cam_ys.append(cy_i)
            cam_zs.append(cz_i + dz_lift)
            tgt_xs.append(tx_i)
            tgt_ys.append(ty_i)
            tgt_zs.append(tz_i)

    elif preset == "city_corridor_overview":
        # Wide architectural drone shot spanning 2-3+ adjacent intersections simultaneously with smooth slow pan/drift!
        cam_data.lens = 24.0
        if config.use_dof:
            cam_data.dof.aperture_fstop = max(11.0, float(config.fstop))
        cor_start = hero.get("corridor_pan_start_xy") or hero.get("corridor_center_xy") or [fx + ox, fy + oy]
        cor_end = hero.get("corridor_pan_end_xy") or hero.get("corridor_center_xy") or [fx + ox, fy + oy]
        sx_t, sy_t = float(cor_start[0]) - ox, float(cor_start[1]) - oy
        ex_t, ey_t = float(cor_end[0]) - ox, float(cor_end[1]) - oy
        cor_az = float(hero.get("corridor_azimuth_rad", aerial_az))
        cor_rad = float(hero.get("corridor_standoff_m", 118.0))
        cor_z = float(hero.get("corridor_height_m", 84.0))
        raw_sweep = float(hero.get("corridor_sweep_deg", 10.0))
        eff_sweep = math.radians(raw_sweep if clip_dur_s >= 18.0 else max(5.0, raw_sweep * (clip_dur_s / 24.0)))

        raw_cam_pts = []
        raw_tgt_pts = []
        for i, _ in enumerate(frames_1b):
            u = i / float(max(1, frame_count - 1))
            u_sm = u * u * (3.0 - 2.0 * u)
            tx_i = sx_t + u_sm * (ex_t - sx_t)
            ty_i = sy_t + u_sm * (ey_t - sy_t)
            az_i = cor_az + (-0.5 * eff_sweep + eff_sweep * u_sm)
            rad_i = cor_rad - 3.5 * math.sin(math.pi * u)
            z_i = cor_z - 1.8 * math.sin(math.pi * u)
            raw_cam_pts.append((tx_i + rad_i * math.cos(az_i), ty_i + rad_i * math.sin(az_i), z_i))
            raw_tgt_pts.append((tx_i, ty_i, 1.2))

        dz_lift = _compute_smooth_arc_z_lift(
            raw_cam_pts, raw_tgt_pts, buildings, origin_xy, lower_margin_deg=7.5, clearance_m=3.5, max_lift_m=14.0
        )
        for (cx_i, cy_i, cz_i), (tx_i, ty_i, tz_i) in zip(raw_cam_pts, raw_tgt_pts, strict=True):
            cam_xs.append(cx_i)
            cam_ys.append(cy_i)
            cam_zs.append(cz_i + dz_lift)
            tgt_xs.append(tx_i)
            tgt_ys.append(ty_i)
            tgt_zs.append(tz_i)

    elif preset == "split_screen_twin":
        # Lower, punchier 34-38 deg locked synchronized hero angle looking diagonally down the busiest queued arterial!
        cam_data.lens = 23.5 if config.vertical_fov_lock_16_9 else 30.0
        if config.use_dof:
            cam_data.dof.aperture_fstop = max(9.0, float(config.fstop))
        sp_tgt = hero.get("split_target_xy") or hero.get("approach_target_xy") or [fx + ox, fy + oy]
        tx_s = float(sp_tgt[0]) - ox
        ty_s = float(sp_tgt[1]) - oy
        sp_az = float(hero.get("split_azimuth_rad", aerial_az))
        sp_rad = float(hero.get("split_standoff_m", 48.0))
        sp_z = float(hero.get("split_height_m", 35.0))
        # Ultra-gentle locked synchronized drift (1.6 deg identical on Left & Right twins!)
        lock_arc_rad = math.radians(1.6)

        raw_cam_pts = []
        raw_tgt_pts = []
        for i, _ in enumerate(frames_1b):
            u = i / float(max(1, frame_count - 1))
            u_sm = u * u * (3.0 - 2.0 * u)
            az_i = sp_az + (-0.5 * lock_arc_rad + lock_arc_rad * u_sm)
            raw_cam_pts.append((tx_s + sp_rad * math.cos(az_i), ty_s + sp_rad * math.sin(az_i), sp_z))
            raw_tgt_pts.append((tx_s, ty_s, 1.0))

        dz_lift = _compute_smooth_arc_z_lift(
            raw_cam_pts, raw_tgt_pts, buildings, origin_xy, lower_margin_deg=7.5, clearance_m=2.8, max_lift_m=9.0
        )
        for (cx_i, cy_i, cz_i), (tx_i, ty_i, tz_i) in zip(raw_cam_pts, raw_tgt_pts, strict=True):
            cam_xs.append(cx_i)
            cam_ys.append(cy_i)
            cam_zs.append(cz_i + dz_lift)
            tgt_xs.append(tx_i)
            tgt_ys.append(ty_i)
            tgt_zs.append(tz_i)

    elif preset == "intersection_aerial_study":
        # Primary v0.4 Cinema Drone Rig: 32mm on 16:9 full-frame (~25% wider to reveal 55-80m of all 4 approaches
        # and 10-20 simultaneous cars!); 22.5mm on 960x1080 portrait split-screen halves!
        cam_data.lens = 22.5 if config.vertical_fov_lock_16_9 else 32.0
        if config.use_dof:
            cam_data.dof.aperture_fstop = max(8.0, float(config.fstop))
        # Verify anchor point once so camera height stays rock-steady without per-frame steps
        anchor_cx, anchor_cy, anchor_cz = _ensure_camera_clear_of_buildings(
            fx + aerial_rad * math.cos(aerial_az),
            fy + aerial_rad * math.sin(aerial_az),
            aerial_z,
            fx,
            fy,
            buildings,
            origin_xy,
        )
        eff_rad = max(36.0, math.hypot(anchor_cx - fx, anchor_cy - fy))
        eff_az = math.atan2(anchor_cy - fy, anchor_cx - fx)
        # Total lateral arc <= 2.35 m over the entire 35-second observation!
        max_arc_rad = min(math.radians(2.4), 2.35 / eff_rad)
        for i, _ in enumerate(frames_1b):
            u = i / float(max(1, frame_count - 1))
            u_sm = u * u * (3.0 - 2.0 * u)
            az_i = eff_az + (-0.5 * max_arc_rad + max_arc_rad * u_sm)
            rad_i = eff_rad - 0.85 * math.sin(math.pi * u)
            z_i = anchor_cz - 0.45 * math.sin(math.pi * u)
            cam_xs.append(fx + rad_i * math.cos(az_i))
            cam_ys.append(fy + rad_i * math.sin(az_i))
            cam_zs.append(z_i)
            tgt_xs.append(fx)
            tgt_ys.append(fy)
            tgt_zs.append(0.75)

    elif preset == "street_chase_weave" and chase_map:
        cam_data.lens = 28.0
        if config.use_dof:
            cam_data.dof.aperture_fstop = max(4.5, float(config.fstop))
        sorted_f = sorted(chase_map)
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
                cur_cx, cur_cy, 3.95, cur_tx, cur_ty, buildings, origin_xy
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
            cam_data.dof.aperture_fstop = max(6.4, float(config.fstop))
        for i, _ in enumerate(frames_1b):
            u = i / float(max(1, frame_count - 1))
            az = aerial_az + math.radians(-3.5 + 7.0 * u)
            rad = 38.0 - 1.5 * math.sin(math.pi * u)
            cx_i, cy_i, cz_i = _ensure_camera_clear_of_buildings(
                fx + rad * math.cos(az),
                fy + rad * math.sin(az),
                36.5,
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
        cam_data.lens = 36.0
        if config.use_dof:
            cam_data.dof.aperture_fstop = max(6.4, float(config.fstop))
        for i, _ in enumerate(frames_1b):
            u = i / float(max(1, frame_count - 1))
            az = aerial_az + math.radians(-12.0 + 24.0 * u)
            rad = 56.0 - 4.0 * u
            cz_raw = 38.0 - 2.5 * u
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
            tgt_zs.append(1.2)

    else:
        # Street-level corner plaza dolly (intersection_weave_corner)
        cam_data.lens = 34.0
        for i, _ in enumerate(frames_1b):
            u = i / float(max(1, frame_count - 1))
            az = base_az + math.radians(-4.5 + 9.0 * u)
            rad = 26.5 - 1.8 * u
            cz_raw = 11.2 - 0.6 * u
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
            tgt_zs.append(1.0)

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
    "encode_png_sequence_to_mp4",
    "extract_mp4_sample_frames",
    "render_blender_scene",
    "resolve_blender_executable",
]

if __name__ == "__main__":
    _main()
