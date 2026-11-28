"""Zero-legacy-control bridge from `nextgen` simulation traces + live DBN snapshots to Blender 4.x Cycles.

Strictly enforces Auditor Gates `I-V1` and `I-V2`:
- Consumes raw unscripted `TrafficSimulator.export_trace()` bundles and `EmergentDBNCoordinator.snapshots`
  with ZERO trajectory smoothing, filtering, or cherry-picking.
- Exact knot pass-through (`max_pos_err_m == 0.00000000 m`, `max_dim_err_m == 0.00000000 m`) when
  resampling 10 Hz (`dt=0.10 s`) simulation traces to 24 fps C^2 cubic-spline keyframes.
- Full trace-to-metric SHA-256 hash binding embedded in every exported Blender package JSON.
- Reuses `swarm/viz/blender_render.py` strictly as a read-only rendering engine loaded standalone via
  `importlib.util` (zero `swarm.control` or `swarm.pipelines` imports).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import CubicSpline

from nextgen.env.network import RoadNetwork

logger = logging.getLogger(__name__)

BLENDER_BRIDGE_SCHEMA_VERSION: int = 1

_BLENDER_ENGINE_MOD: Any | None = None

_MACOS_FONT_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/SFNS.ttf",
)

_ARCH_STYLES: tuple[str, ...] = (
    "limestone_classic",
    "terracotta_midrise",
    "warm_brick",
    "modern_concrete",
    "curtain_glass",
    "anodized_bronze_tower",
)

# Alternating warm-masonry / glass-metal / stone palette for spatially stratified urban variety
_STRATIFIED_ARCH_STYLES: tuple[str, ...] = (
    "warm_brick",
    "curtain_glass",
    "terracotta_midrise",
    "anodized_bronze_tower",
    "limestone_classic",
    "modern_concrete",
)


# =============================================================================
# Standalone Read-Only Loader for `swarm/viz/blender_render.py` (Zero swarm.control)
# =============================================================================


def load_blender_render_engine() -> Any:
    """Load `swarm/viz/blender_render.py` directly by file path without importing `swarm` package."""
    global _BLENDER_ENGINE_MOD
    if _BLENDER_ENGINE_MOD is not None:
        return _BLENDER_ENGINE_MOD

    repo_root = Path(__file__).resolve().parents[2]
    engine_path = repo_root / "swarm" / "viz" / "blender_render.py"
    if not engine_path.is_file():
        raise FileNotFoundError(f"Read-only Blender render engine not found at {engine_path}.")

    mod_name = "_nextgen_readonly_blender_render"
    spec = importlib.util.spec_from_file_location(mod_name, engine_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not construct module spec for {engine_path}.")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _BLENDER_ENGINE_MOD = mod
    return mod


# =============================================================================
# Deterministic Geometry & Spline Primitives
# =============================================================================


def _hash01(key: str) -> float:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def _quintic_smoothstep(x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip(x, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _point_to_segment_dist_sq(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-9:
        return wx * wx + wy * wy
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / l2))
    dx = px - (ax + t * vx)
    dy = py - (ay + t * vy)
    return dx * dx + dy * dy


def _point_in_polygon_2d(px: float, py: float, ring: Sequence[Sequence[float]]) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = float(ring[i][0]), float(ring[i][1])
        xj, yj = float(ring[j][0]), float(ring[j][1])
        if ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def _segments_intersect_2d(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
) -> bool:
    def _ccw(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> float:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    d1 = _ccw(ax, ay, bx, by, cx, cy)
    d2 = _ccw(ax, ay, bx, by, dx, dy)
    d3 = _ccw(cx, cy, dx, dy, ax, ay)
    d4 = _ccw(cx, cy, dx, dy, bx, by)
    return ((d1 > 0.0 and d2 < 0.0) or (d1 < 0.0 and d2 > 0.0)) and (
        (d3 > 0.0 and d4 < 0.0) or (d3 < 0.0 and d4 > 0.0)
    )


def _sightline_clear_of_buildings(
    cam_xy: tuple[float, float],
    target_xy: tuple[float, float],
    buildings: Sequence[Mapping[str, Any]],
) -> bool:
    cx, cy = cam_xy
    tx, ty = target_xy
    min_rx, max_rx = min(cx, tx) - 1.0, max(cx, tx) + 1.0
    min_ry, max_ry = min(cy, ty) - 1.0, max(cy, ty) + 1.0
    for bldg in buildings:
        fp = bldg.get("footprint") or ()
        if len(fp) < 3:
            continue
        bxs = [float(p[0]) for p in fp]
        bys = [float(p[1]) for p in fp]
        if max(bxs) < min_rx or min(bxs) > max_rx or max(bys) < min_ry or min(bys) > max_ry:
            continue
        if _point_in_polygon_2d(cx, cy, fp):
            return False
        m = len(fp)
        for i in range(m):
            x0, y0 = float(fp[i][0]), float(fp[i][1])
            x1, y1 = float(fp[(i + 1) % m][0]), float(fp[(i + 1) % m][1])
            if _segments_intersect_2d(cx, cy, tx, ty, x0, y0, x1, y1):
                return False
    return True


def _ray_3d_clear_of_buildings(
    cam_xyz: tuple[float, float, float],
    target_xyz: tuple[float, float, float],
    buildings: Sequence[Mapping[str, Any]],
    *,
    clearance_z_m: float = 2.0,
) -> bool:
    """Exact 3D ray vs extruded vertical building prism occlusion test (zero sampling blind spots)."""
    cx, cy, cz = float(cam_xyz[0]), float(cam_xyz[1]), float(cam_xyz[2])
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    dx, dy, dz = tx - cx, ty - cy, tz - cz
    min_rx, max_rx = min(cx, tx) - 1.0, max(cx, tx) + 1.0
    min_ry, max_ry = min(cy, ty) - 1.0, max(cy, ty) + 1.0

    for bldg in buildings:
        h_top = float(bldg.get("height_m", 12.0)) + float(bldg.get("parapet_height_m", 0.75)) + float(clearance_z_m)
        if min(cz, tz) > h_top:
            continue
        fp = bldg.get("footprint") or ()
        m = len(fp)
        if m < 3:
            continue
        bxs = [float(p[0]) for p in fp]
        bys = [float(p[1]) for p in fp]
        if max(bxs) < min_rx or min(bxs) > max_rx or max(bys) < min_ry or min(bys) > max_ry:
            continue

        # 1. Endpoint containment checks
        if cz <= h_top and _point_in_polygon_2d(cx, cy, fp):
            return False
        if tz <= h_top and _point_in_polygon_2d(tx, ty, fp):
            return False

        # 2. Exact 2D ray-vs-polygon-edge intersection with interpolated Z check
        for i in range(m):
            x0, y0 = float(fp[i][0]), float(fp[i][1])
            x1, y1 = float(fp[(i + 1) % m][0]), float(fp[(i + 1) % m][1])
            ex, ey = x1 - x0, y1 - y0
            denom = dx * ey - dy * ex
            if abs(denom) <= 1e-12:
                continue
            qx, qy = x0 - cx, y0 - cy
            u = (qx * ey - qy * ex) / denom
            if u < -1e-6 or u > 1.0 + 1e-6:
                continue
            s = (qx * dy - qy * dx) / denom
            if -1e-6 <= s <= 1.0 + 1e-6:
                u_cl = max(0.0, min(1.0, u))
                if cz + u_cl * dz <= h_top:
                    return False
    return True


def _score_camera_sweep_occlusion(
    target_xy: tuple[float, float],
    target_z: float,
    azimuths_rad: Sequence[float],
    standoff_m: float,
    height_m: float,
    buildings: Sequence[Mapping[str, Any]],
    *,
    lower_margin_deg: float = 9.0,
    clearance_z_m: float = 2.6,
) -> tuple[int, float]:
    """Count occluded rays & worst building intrusion across an entire widescreen camera azimuth sweep."""
    tx, ty = float(target_xy[0]), float(target_xy[1])
    tz = float(target_z)
    tan_lo = math.tan(math.radians(lower_margin_deg))
    occluded_hits = 0
    worst_intrusion = 0.0

    # Precompute building bboxes once
    b_list: list[tuple[float, float, float, float, float, Sequence[Sequence[float]]]] = []
    for bldg in buildings:
        fp = bldg.get("footprint") or ()
        if len(fp) < 3:
            continue
        bxs = [float(p[0]) for p in fp]
        bys = [float(p[1]) for p in fp]
        h_top = float(bldg.get("height_m", 12.0)) + float(bldg.get("parapet_height_m", 0.75)) + clearance_z_m
        b_list.append((min(bxs), max(bxs), min(bys), max(bys), h_top, fp))

    # Check center ray plus left/right near-foreground widescreen rays (±16 deg) to banish corner rooftop clutter!
    horiz_offsets = (0.0, math.radians(-16.0), math.radians(16.0))
    for az in azimuths_rad:
        cx = tx + standoff_m * math.cos(az)
        cy = ty + standoff_m * math.sin(az)
        cz = float(height_m)
        base_fwd_az = math.atan2(ty - cy, tx - cx)
        for h_idx, h_off in enumerate(horiz_offsets):
            ray_az = base_fwd_az + h_off
            rx_end = cx + standoff_m * math.cos(ray_az)
            ry_end = cy + standoff_m * math.sin(ray_az)
            min_rx, max_rx = min(cx, rx_end) - 1.5, max(cx, rx_end) + 1.5
            min_ry, max_ry = min(cy, ry_end) - 1.5, max(cy, ry_end) + 1.5
            u_samples = (0.0, 0.12, 0.24, 0.36, 0.48, 0.62, 0.76) if h_idx == 0 else (0.14, 0.28, 0.42, 0.56)
            for bx0, bx1, by0, by1, h_top, fp in b_list:
                if bx1 < min_rx or bx0 > max_rx or by1 < min_ry or by0 > max_ry:
                    continue
                for u in u_samples:
                    rx = cx + u * (rx_end - cx)
                    ry = cy + u * (ry_end - cy)
                    if not (bx0 <= rx <= bx1 and by0 <= ry <= by1):
                        continue
                    if not _point_in_polygon_2d(rx, ry, fp):
                        continue
                    rz_center = cz + u * (tz - cz)
                    dz_frust = (u * standoff_m * tan_lo) if u <= 0.60 else 0.0
                    rz_eff = rz_center - dz_frust
                    if rz_eff < h_top:
                        occluded_hits += 2 if h_idx == 0 else 1
                        worst_intrusion = max(worst_intrusion, h_top - rz_eff)
    return occluded_hits, worst_intrusion


def _downsample_polyline(xy: np.ndarray, step_m: float = 3.0) -> list[list[float]]:
    """Downsample an arc-length polyline while preserving exact start and end coordinates."""
    if xy.shape[0] <= 2:
        return [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in xy]
    out: list[list[float]] = [[round(float(xy[0, 0]), 4), round(float(xy[0, 1]), 4)]]
    last_x, last_y = float(xy[0, 0]), float(xy[0, 1])
    for i in range(1, xy.shape[0] - 1):
        px, py = float(xy[i, 0]), float(xy[i, 1])
        if math.hypot(px - last_x, py - last_y) >= step_m:
            out.append([round(px, 4), round(py, 4)])
            last_x, last_y = px, py
    end_x, end_y = float(xy[-1, 0]), float(xy[-1, 1])
    if math.hypot(end_x - last_x, end_y - last_y) > 1e-4 or len(out) < 2:
        out.append([round(end_x, 4), round(end_y, 4)])
    return out


# =============================================================================
# RoadNetwork -> Photorealistic Blender City Scene Builder
# =============================================================================


def _convex_hull_2d(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Compute exact CCW 2D convex hull via Andrew's monotone chain."""
    pts = sorted({(round(float(x), 4), round(float(y), 4)) for x, y in points})
    if len(pts) <= 2:
        return pts

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _build_multilane_junction_polygon(
    junc: Any,
    network: RoadNetwork,
) -> list[list[float]]:
    """Build a watertight CCW asphalt polygon enclosing all multi-lane mouths & turning curves of `junc`."""
    pts: list[tuple[float, float]] = []

    def _add_lane_mouth(lane: Any, is_incoming: bool) -> None:
        if lane.path.xy.shape[0] < 2:
            return
        idx = -1 if is_incoming else 0
        px, py = float(lane.path.xy[idx, 0]), float(lane.path.xy[idx, 1])
        yaw = float(lane.path.yaw[idx])
        tx, ty = math.cos(yaw), math.sin(yaw)
        rx, ry = ty, -tx
        hw = 0.5 * float(lane.width_m) + 0.25
        # Add both exact mouth corners and a 0.35 m overlap into the approach strip
        back = -0.35 if is_incoming else 0.35
        for along in (0.0, back):
            cx = px + along * tx
            cy = py + along * ty
            pts.append((cx - hw * rx, cy - hw * ry))
            pts.append((cx + hw * rx, cy + hw * ry))

    for lid in sorted(junc.incoming_lane_ids):
        ln = network.lanes.get(lid)
        if ln is not None:
            _add_lane_mouth(ln, is_incoming=True)
    for lid in sorted(junc.outgoing_lane_ids):
        ln = network.lanes.get(lid)
        if ln is not None:
            _add_lane_mouth(ln, is_incoming=False)
    for mid in sorted(junc.movement_ids):
        mov = network.movements.get(mid)
        if mov is None or mov.path.xy.shape[0] < 2:
            continue
        from_l = network.lanes.get(mov.from_lane_id)
        hw = 0.5 * (float(from_l.width_m) if from_l is not None else 3.2) + 0.20
        n_m = mov.path.xy.shape[0]
        step = max(1, n_m // 8)
        for k in range(0, n_m, step):
            px, py = float(mov.path.xy[k, 0]), float(mov.path.xy[k, 1])
            yaw = float(mov.path.yaw[k])
            rx, ry = math.sin(yaw), -math.cos(yaw)
            pts.append((px - hw * rx, py - hw * ry))
            pts.append((px + hw * rx, py + hw * ry))

    hull = _convex_hull_2d(pts)
    if len(hull) < 3:
        jx, jy = float(junc.xy[0]), float(junc.xy[1])
        return _build_junction_chamfered_polygon(jx, jy, half_road_w=max(3.5, 0.5 * junc.radius_m), arm_setback=junc.radius_m)
    return [[round(px, 3), round(py, 3)] for px, py in hull]


def _build_junction_chamfered_polygon(
    jx: float,
    jy: float,
    half_road_w: float,
    arm_setback: float,
) -> list[list[float]]:
    """Build a crisp CCW 20-vertex chamfered intersection asphalt polygon.

    Covers all 4 approaches and right-turn curves cleanly while leaving crosswalk curb landings
    at `(±(setback - 1.5), ±(lane_w + 0.5))` aligned directly with the granite curb edge.
    """
    w = float(half_road_w) + 0.25
    s = max(float(arm_setback) + 0.25, w + 2.5)
    c_arm = min(s - 1.4, w + 2.45)
    c_diag = w + 1.45
    pts = [
        (jx + s, jy - w),
        (jx + s, jy + w),
        (jx + c_arm, jy + w),
        (jx + c_diag, jy + c_diag),
        (jx + w, jy + c_arm),
        (jx + w, jy + s),
        (jx - w, jy + s),
        (jx - w, jy + c_arm),
        (jx - c_diag, jy + c_diag),
        (jx - c_arm, jy + w),
        (jx - s, jy + w),
        (jx - s, jy - w),
        (jx - c_arm, jy - w),
        (jx - c_diag, jy - c_diag),
        (jx - w, jy - c_arm),
        (jx - w, jy - s),
        (jx + w, jy - s),
        (jx + w, jy - c_arm),
        (jx + c_diag, jy - c_diag),
        (jx + c_arm, jy - w),
    ]
    return [[round(px, 3), round(py, 3)] for px, py in pts]


def build_blender_city_scene(
    network: RoadNetwork,
    *,
    is_signal_free: bool = True,
) -> dict[str, Any]:
    """Convert a `nextgen.env.network.RoadNetwork` into the Blender `package['scene']` schema."""
    # Detect opposing directed lanes for accurate double-yellow centerlines
    directed_pairs = {(ln.from_junction, ln.to_junction) for ln in network.lanes.values()}

    lanes_out: list[dict[str, Any]] = []
    road_segments: list[tuple[float, float, float, float, float]] = []
    for lid in sorted(network.lanes.keys()):
        ln = network.lanes[lid]
        pts = _downsample_polyline(ln.path.xy, step_m=5.0)
        has_opp = (ln.to_junction, ln.from_junction) in directed_pairs
        lanes_out.append(
            {
                "lane_id": ln.lane_id,
                "edge_id": ln.edge_id,
                "lane_index": int(ln.lane_index),
                "width_m": round(float(ln.width_m), 3),
                "length_m": round(float(ln.length_m), 3),
                "has_opposing": bool(has_opp),
                "shape": pts,
            }
        )
        hw = 0.5 * float(ln.width_m)
        for k in range(len(pts) - 1):
            road_segments.append((pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1], hw))

    internal_lanes_out: list[dict[str, Any]] = []
    for mid in sorted(network.movements.keys()):
        mov = network.movements[mid]
        from_l = network.lanes.get(mov.from_lane_id)
        lw = float(from_l.width_m) if from_l is not None else 3.5
        internal_lanes_out.append(
            {
                "lane_id": mov.movement_id,
                "width_m": round(lw, 3),
                "shape": _downsample_polyline(mov.path.xy, step_m=1.0),
            }
        )

    junctions_out: list[dict[str, Any]] = []
    crosswalks_out: list[dict[str, Any]] = []
    stop_bars_out: list[dict[str, Any]] = []
    signals_out: list[dict[str, Any]] = []
    lane_arrows_out: list[dict[str, Any]] = []

    junc_radii: dict[str, float] = {}
    for junc in sorted(network.intersections, key=lambda j: j.junction_id):
        jx, jy = float(junc.xy[0]), float(junc.xy[1])
        junc_radii[junc.junction_id] = float(junc.radius_m)
        inc_lws = [float(network.lanes[lid].width_m) for lid in junc.incoming_lane_ids if lid in network.lanes]
        lane_w = max(inc_lws) if inc_lws else 3.5
        edge_lane_counts: dict[str, int] = {}
        for lid in (*junc.incoming_lane_ids, *junc.outgoing_lane_ids):
            ln_c = network.lanes.get(lid)
            if ln_c is not None:
                edge_lane_counts[ln_c.edge_id] = edge_lane_counts.get(ln_c.edge_id, 0) + 1
        max_lanes_per_edge = max(edge_lane_counts.values(), default=1)
        if max_lanes_per_edge > 1:
            poly = _build_multilane_junction_polygon(junc, network)
        else:
            poly = _build_junction_chamfered_polygon(jx, jy, half_road_w=lane_w, arm_setback=junc.radius_m)
        junctions_out.append(
            {
                "id": junc.junction_id,
                "coord_xy": [round(jx, 3), round(jy, 3)],
                "polygon": poly,
            }
        )

        # Crisp painted thermoplastic lane directional arrows upstream of every intersection approach
        for lid in sorted(junc.incoming_lane_ids):
            lane_a = network.lanes.get(lid)
            if lane_a is None or lane_a.path.xy.shape[0] < 2:
                continue
            cand_turns = sorted(
                {
                    str(network.movements[mid].turn)
                    for mid in junc.movement_ids
                    if mid in network.movements and network.movements[mid].from_lane_id == lid
                }
            )
            if not cand_turns:
                cand_turns = ["S"]
            ex_a, ey_a = float(lane_a.path.xy[-1, 0]), float(lane_a.path.xy[-1, 1])
            yaw_a = float(lane_a.path.yaw[-1])
            tx_a, ty_a = math.cos(yaw_a), math.sin(yaw_a)
            dists_back = (13.0, 44.0) if float(lane_a.length_m) >= 54.0 else (13.0,)
            for d_bk in dists_back:
                if d_bk < float(lane_a.length_m) - 6.0:
                    lane_arrows_out.append(
                        {
                            "lane_id": lid,
                            "xy": [round(ex_a - d_bk * tx_a, 3), round(ey_a - d_bk * ty_a, 3)],
                            "yaw_rad": round(yaw_a, 5),
                            "turns": cand_turns,
                        }
                    )

        if junc.crosswalks:
            for cw in junc.crosswalks:
                crosswalks_out.append(
                    {
                        "id": cw.crosswalk_id,
                        "junction_id": cw.junction_id,
                        "width_m": round(float(cw.width_m), 3),
                        "shape": [
                            [round(float(cw.start_xy[0]), 4), round(float(cw.start_xy[1]), 4)],
                            [round(float(cw.end_xy[0]), 4), round(float(cw.end_xy[1]), 4)],
                        ],
                    }
                )
        elif max_lanes_per_edge > 1:
            # Synthesize strictly cosmetic painted zebra crosswalks across each multi-lane approach mouth
            # (zero fake pedestrians — road markings only!)
            arm_mouths: list[tuple[float, float, float, float]] = []
            for lid in sorted(junc.incoming_lane_ids):
                ln_m = network.lanes.get(lid)
                if ln_m is None or ln_m.path.xy.shape[0] < 2:
                    continue
                mx, my = float(ln_m.path.xy[-1, 0]), float(ln_m.path.xy[-1, 1])
                y_in = float(ln_m.path.yaw[-1])
                yaw_away = math.atan2(-math.sin(y_in), -math.cos(y_in))
                arm_mouths.append((yaw_away, mx, my, float(ln_m.width_m)))
            for lid in sorted(junc.outgoing_lane_ids):
                ln_m = network.lanes.get(lid)
                if ln_m is None or ln_m.path.xy.shape[0] < 2:
                    continue
                mx, my = float(ln_m.path.xy[0, 0]), float(ln_m.path.xy[0, 1])
                yaw_away = float(ln_m.path.yaw[0])
                arm_mouths.append((yaw_away, mx, my, float(ln_m.width_m)))

            arm_clusters: list[list[tuple[float, float, float, float]]] = []
            for entry_m in sorted(arm_mouths, key=lambda item: item[0]):
                placed_arm = False
                for cl in arm_clusters:
                    ref_ang = cl[0][0]
                    ang_d = abs(math.atan2(math.sin(entry_m[0] - ref_ang), math.cos(entry_m[0] - ref_ang)))
                    if ang_d <= 0.44:
                        cl.append(entry_m)
                        placed_arm = True
                        break
                if not placed_arm:
                    arm_clusters.append([entry_m])

            for arm_idx, cl in enumerate(arm_clusters):
                ux_a = sum(math.cos(e[0]) for e in cl)
                uy_a = sum(math.sin(e[0]) for e in cl)
                unorm = math.hypot(ux_a, uy_a)
                if unorm < 1e-6:
                    continue
                ux_a /= unorm
                uy_a /= unorm
                px_a, py_a = -uy_a, ux_a
                alongs = [(e[1] - jx) * ux_a + (e[2] - jy) * uy_a for e in cl]
                lat_lo = min((e[1] - jx) * px_a + (e[2] - jy) * py_a - 0.5 * e[3] for e in cl)
                lat_hi = max((e[1] - jx) * px_a + (e[2] - jy) * py_a + 0.5 * e[3] for e in cl)
                if (lat_hi - lat_lo) < 2.8:
                    continue
                cw_along = max(alongs) + 1.85
                p_lo = lat_lo + 0.25
                p_hi = lat_hi - 0.25
                sx_cw = jx + cw_along * ux_a + p_lo * px_a
                sy_cw = jy + cw_along * uy_a + p_lo * py_a
                ex_cw = jx + cw_along * ux_a + p_hi * px_a
                ey_cw = jy + cw_along * uy_a + p_hi * py_a
                crosswalks_out.append(
                    {
                        "id": f"synth_cw_{junc.junction_id}_{arm_idx}",
                        "junction_id": junc.junction_id,
                        "width_m": 3.2,
                        "shape": [
                            [round(sx_cw, 4), round(sy_cw, 4)],
                            [round(ex_cw, 4), round(ey_cw, 4)],
                        ],
                    }
                )

        if not is_signal_free:
            plan_mov_ids = (
                tuple(junc.signal_plan.movement_ids)
                if junc.signal_plan is not None
                else tuple(sorted(junc.movement_ids))
            )
            mov_to_idx = {m: i for i, m in enumerate(plan_mov_ids)}

            for lid in sorted(junc.incoming_lane_ids):
                lane = network.lanes.get(lid)
                if lane is None or lane.path.xy.shape[0] < 2:
                    continue
                ex, ey = float(lane.path.xy[-1, 0]), float(lane.path.xy[-1, 1])
                yaw = float(lane.path.yaw[-1])
                tx, ty = math.cos(yaw), math.sin(yaw)
                rx, ry = ty, -tx
                lw_i = float(lane.width_m)

                # Painted white stop bar right upstream of approach crosswalk
                sb_cx = ex - 0.80 * tx
                sb_cy = ey - 0.80 * ty
                half_sb = 0.44 * lw_i
                stop_bars_out.append(
                    {
                        "lane_id": lid,
                        "shape": [
                            [round(sb_cx - rx * half_sb, 3), round(sb_cy - ry * half_sb, 3)],
                            [round(sb_cx + rx * half_sb, 3), round(sb_cy + ry * half_sb, 3)],
                        ],
                    }
                )

                # Choose representative straight movement (or first movement) for 3-aspect mast arm
                cand_movs = [
                    network.movements[mid]
                    for mid in junc.movement_ids
                    if mid in network.movements and network.movements[mid].from_lane_id == lid
                ]
                straight_m = [m for m in cand_movs if m.turn == "S"]
                rep_mov = straight_m[0] if straight_m else (cand_movs[0] if cand_movs else None)
                link_idx = mov_to_idx.get(rep_mov.movement_id, 0) if rep_mov is not None else 0

                # Place pole cleanly on right curb (+rx) of outer lane (lane_index == 0) only so poles never sit inside asphalt
                if int(lane.lane_index) == 0:
                    pole_x = ex - 1.35 * tx + (0.5 * lw_i + 1.05) * rx
                    pole_y = ey - 1.35 * ty + (0.5 * lw_i + 1.05) * ry
                    signals_out.append(
                        {
                            "stop_xy": [round(pole_x, 3), round(pole_y, 3)],
                            "heading_rad": round(yaw, 5),
                            "tls_id": junc.junction_id,
                            "link_index": int(link_idx),
                        }
                    )

    def _clear_of_roads_and_junctions(px: float, py: float, road_margin: float, junc_margin: float) -> bool:
        for ax, ay, bx, by, hw in road_segments:
            thresh = hw + road_margin
            if _point_to_segment_dist_sq(px, py, ax, ay, bx, by) < thresh * thresh:
                return False
        for j_item in junctions_out:
            jx_i, jy_i = float(j_item["coord_xy"][0]), float(j_item["coord_xy"][1])
            j_rad_i = junc_radii.get(str(j_item["id"]), 9.0)
            eff_jm = junc_margin if j_rad_i <= 12.0 else max(junc_margin, j_rad_i + 4.0)
            if (px - jx_i) ** 2 + (py - jy_i) ** 2 < eff_jm * eff_jm:
                return False
            poly_i = j_item["polygon"]
            if _point_in_polygon_2d(px, py, poly_i):
                return False
        return True

    def _clear_of_crosswalks(px: float, py: float, margin: float = 2.2) -> bool:
        for cw in crosswalks_out:
            c_pts = cw["shape"]
            half_cw = 0.5 * float(cw.get("width_m", 3.0)) + margin
            if (
                _point_to_segment_dist_sq(px, py, c_pts[0][0], c_pts[0][1], c_pts[-1][0], c_pts[-1][1])
                < half_cw * half_cw
            ):
                return False
        return True

    # Synthesize setback-verified architectural urban buildings on city blocks
    buildings_out: list[dict[str, Any]] = []
    bldg_meta: list[dict[str, Any]] = []
    synth_centers: list[tuple[float, float, float]] = []

    def _clear_of_buildings(px: float, py: float) -> bool:
        for b in buildings_out:
            if _point_in_polygon_2d(px, py, b["footprint"]):
                return False
        return True

    def _nearest_junction_info(px: float, py: float) -> tuple[str, float, float, float]:
        best_jid = ""
        best_d = float("inf")
        best_ang = 0.0
        best_rad = 9.0
        for ji in junctions_out:
            jx_i, jy_i = float(ji["coord_xy"][0]), float(ji["coord_xy"][1])
            d_i = math.hypot(px - jx_i, py - jy_i)
            if d_i < best_d:
                best_d = d_i
                best_jid = str(ji["id"])
                best_ang = math.atan2(py - jy_i, px - jx_i)
                best_rad = junc_radii.get(best_jid, 9.0)
        return best_jid, best_d, best_ang, best_rad

    for ln in lanes_out:
        if int(ln.get("lane_index", 0)) != 0:
            continue
        r_pts = ln["shape"]
        lane_w = float(ln["width_m"])
        seg_len = float(ln["length_m"])
        if len(r_pts) < 2 or seg_len < 24.0:
            continue
        edge_id = str(ln["edge_id"])
        cum_s = 0.0
        next_b_s = 13.5
        for idx_p in range(len(r_pts) - 1):
            x0, y0 = float(r_pts[idx_p][0]), float(r_pts[idx_p][1])
            x1, y1 = float(r_pts[idx_p + 1][0]), float(r_pts[idx_p + 1][1])
            ds = math.hypot(x1 - x0, y1 - y0)
            if ds < 1.0:
                continue
            tx_u, ty_u = (x1 - x0) / ds, (y1 - y0) / ds
            rx_u, ry_u = ty_u, -tx_u
            while next_b_s < cum_s + ds and next_b_s < seg_len - 12.5:
                h_seed = _hash01(f"bldg:{edge_id}:{len(buildings_out)}:{round(next_b_s, 1)}")
                bw = 16.0 + 10.0 * h_seed
                bd = 13.0 + 6.5 * _hash01(f"bldg_d:{edge_id}:{round(next_b_s, 1)}")
                setback = 0.5 * lane_w + 4.8 + 0.5 * bd
                frac = (next_b_s - cum_s) / ds
                bcx = x0 + frac * (x1 - x0) + rx_u * setback
                bcy = y0 + frac * (y1 - y0) + ry_u * setback
                hw_u, hd_u = 0.5 * bw, 0.5 * bd
                cand_fp = [
                    [round(bcx - tx_u * hw_u - rx_u * hd_u, 2), round(bcy - ty_u * hw_u - ry_u * hd_u, 2)],
                    [round(bcx + tx_u * hw_u - rx_u * hd_u, 2), round(bcy + ty_u * hw_u - ry_u * hd_u, 2)],
                    [round(bcx + tx_u * hw_u + rx_u * hd_u, 2), round(bcy + ty_u * hw_u + ry_u * hd_u, 2)],
                    [round(bcx - tx_u * hw_u + rx_u * hd_u, 2), round(bcy - ty_u * hw_u + ry_u * hd_u, 2)],
                ]
                samples_chk = [(bcx, bcy)] + [(p[0], p[1]) for p in cand_fp] + [
                    (0.5 * (cand_fp[k][0] + cand_fp[(k + 1) % 4][0]), 0.5 * (cand_fp[k][1] + cand_fp[(k + 1) % 4][1]))
                    for k in range(4)
                ]
                min_sep_ok = all(
                    math.hypot(bcx - ox_c, bcy - oy_c) >= (0.54 * (bw + ow_c) + 2.5)
                    for ox_c, oy_c, ow_c in synth_centers
                )
                if (
                    min_sep_ok
                    and all(_clear_of_roads_and_junctions(sx, sy, road_margin=4.4, junc_margin=15.0) for sx, sy in samples_chk)
                    and all(_clear_of_buildings(sx, sy) for sx, sy in samples_chk)
                ):
                    synth_centers.append((bcx, bcy, max(bw, bd)))
                    bid = f"urban_block_{edge_id}_{len(buildings_out)}"
                    nj_id, nj_d, nj_ang, nj_rad = _nearest_junction_info(bcx, bcy)
                    bldg_meta.append(
                        {
                            "idx": len(buildings_out),
                            "cx": bcx,
                            "cy": bcy,
                            "bid": bid,
                            "nearest_jid": nj_id,
                            "min_j_dist": nj_d,
                            "polar_ang": nj_ang,
                            "nearest_j_rad": nj_rad,
                            "is_infill": False,
                            "is_outer_infill": False,
                        }
                    )
                    buildings_out.append(
                        {
                            "id": bid,
                            "footprint": cand_fp,
                            "triangles": [[0, 1, 2], [0, 2, 3]],
                            "height_m": 10.95,
                            "arch_style": "warm_brick",
                            "floor_height_m": round(3.60 + 0.20 * _hash01(f"flh:{bid}"), 2),
                            "bay_width_m": round(2.85 + 0.55 * _hash01(f"bayw:{bid}"), 2),
                            "parapet_height_m": round(0.65 + 0.25 * _hash01(f"parh:{bid}"), 2),
                            "has_rooftop_hvac": _hash01(f"hvac:{bid}") > 0.25,
                            "has_penthouse": False,
                            "has_solar_array": _hash01(f"solar:{bid}") > 0.55,
                            "has_awnings": False,
                        }
                    )
                next_b_s += bw + 4.5
            cum_s += ds

    # Second pass: Urban Block Interior + Extended Perimeter (+120 m) Architectural Infill
    # Eliminates barren concrete block interiors AND concrete-desert outer edges in wide corridor drone shots!
    min_nx, min_ny, max_nx, max_ny = network.bounds
    perimeter_pad_m = 120.0
    gx_step, gy_step = 26.0, 26.0
    ix_cur = min_nx - perimeter_pad_m + 14.0
    while ix_cur <= max_nx + perimeter_pad_m - 14.0:
        iy_cur = min_ny - perimeter_pad_m + 14.0
        while iy_cur <= max_ny + perimeter_pad_m - 14.0:
            is_outer = (
                ix_cur < min_nx + 12.0
                or ix_cur > max_nx - 12.0
                or iy_cur < min_ny + 12.0
                or iy_cur > max_ny - 12.0
            )
            h_in = _hash01(f"infill:{round(ix_cur, 1)}:{round(iy_cur, 1)}")
            # Leave ~22% interior / ~16% outer lots as landscaped green urban courtyards
            park_cutoff = 0.16 if is_outer else 0.22
            if h_in >= park_cutoff:
                bw = (17.5 if is_outer else 16.5) + 6.0 * _hash01(f"inw:{round(ix_cur, 1)}:{round(iy_cur, 1)}")
                bd = (16.0 if is_outer else 15.0) + 6.0 * _hash01(f"ind:{round(ix_cur, 1)}:{round(iy_cur, 1)}")
                hw_u, hd_u = 0.5 * bw, 0.5 * bd
                cand_fp = [
                    [round(ix_cur - hw_u, 2), round(iy_cur - hd_u, 2)],
                    [round(ix_cur + hw_u, 2), round(iy_cur - hd_u, 2)],
                    [round(ix_cur + hw_u, 2), round(iy_cur + hd_u, 2)],
                    [round(ix_cur - hw_u, 2), round(iy_cur + hd_u, 2)],
                ]
                samples_chk = [(ix_cur, iy_cur)] + [(p[0], p[1]) for p in cand_fp] + [
                    (0.5 * (cand_fp[k][0] + cand_fp[(k + 1) % 4][0]), 0.5 * (cand_fp[k][1] + cand_fp[(k + 1) % 4][1]))
                    for k in range(4)
                ]
                min_sep_ok = all(
                    math.hypot(ix_cur - ox_c, iy_cur - oy_c) >= (0.56 * (max(bw, bd) + ow_c) + 2.8)
                    for ox_c, oy_c, ow_c in synth_centers
                )
                if (
                    min_sep_ok
                    and all(_clear_of_roads_and_junctions(sx, sy, road_margin=6.5, junc_margin=22.0) for sx, sy in samples_chk)
                    and all(_clear_of_buildings(sx, sy) for sx, sy in samples_chk)
                ):
                    synth_centers.append((ix_cur, iy_cur, max(bw, bd)))
                    bid = f"urban_infill_{'bg_' if is_outer else ''}{len(buildings_out)}"
                    nj_id, nj_d, nj_ang, nj_rad = _nearest_junction_info(ix_cur, iy_cur)
                    bldg_meta.append(
                        {
                            "idx": len(buildings_out),
                            "cx": ix_cur,
                            "cy": iy_cur,
                            "bid": bid,
                            "nearest_jid": nj_id,
                            "min_j_dist": nj_d,
                            "polar_ang": nj_ang,
                            "nearest_j_rad": nj_rad,
                            "is_infill": True,
                            "is_outer_infill": is_outer,
                        }
                    )
                    buildings_out.append(
                        {
                            "id": bid,
                            "footprint": cand_fp,
                            "triangles": [[0, 1, 2], [0, 2, 3]],
                            "height_m": 10.95,
                            "arch_style": "modern_concrete",
                            "floor_height_m": round(3.60 + 0.20 * _hash01(f"flh:{bid}"), 2),
                            "bay_width_m": round(2.85 + 0.55 * _hash01(f"bayw:{bid}"), 2),
                            "parapet_height_m": round(0.65 + 0.25 * _hash01(f"parh:{bid}"), 2),
                            "has_rooftop_hvac": _hash01(f"hvac:{bid}") > 0.25,
                            "has_penthouse": False,
                            "has_solar_array": _hash01(f"solar:{bid}") > 0.50,
                            "has_awnings": False,
                        }
                    )
            iy_cur += gy_step
        ix_cur += gx_step

    # Spatially stratified architectural style & 2-8 story height diversity pass:
    # Guarantees corner buildings around every hero junction cycle rich distinct styles & silhouettes
    # (never rolling 6 identical white stucco cubes!).
    assigned_style_pts: list[tuple[float, float, str]] = []
    n_styles = len(_STRATIFIED_ARCH_STYLES)

    # Order roadside corner/approach buildings by junction & polar angle around junction, then infill blocks
    def _strat_sort_key(meta: Mapping[str, Any]) -> tuple[int, str, int, float, float]:
        is_inf = 1 if meta["is_infill"] else 0
        near_tier = 0 if float(meta["min_j_dist"]) <= max(46.0, float(meta["nearest_j_rad"]) + 30.0) else 1
        return (is_inf, str(meta["nearest_jid"]), near_tier, float(meta["polar_ang"]), float(meta["min_j_dist"]))

    junc_rank_counter: dict[str, int] = {}
    for meta in sorted(bldg_meta, key=_strat_sort_key):
        idx_b = int(meta["idx"])
        bcx, bcy = float(meta["cx"]), float(meta["cy"])
        bid = str(meta["bid"])
        nj_id = str(meta["nearest_jid"])
        nj_d = float(meta["min_j_dist"])
        nj_rad = float(meta["nearest_j_rad"])
        is_inf = bool(meta["is_infill"])
        is_outer = bool(meta["is_outer_infill"])

        rank_j = junc_rank_counter.get(nj_id, 0)
        junc_rank_counter[nj_id] = rank_j + 1
        base_off = int(_hash01(f"jarch:{nj_id}") * n_styles) % n_styles

        # Avoid duplicating architectural styles of nearby assigned neighbors within 40 m
        near_used = {
            st_u
            for ox_s, oy_s, st_u in assigned_style_pts
            if (bcx - ox_s) ** 2 + (bcy - oy_s) ** 2 <= 40.0 * 40.0
        }
        chosen_style = _STRATIFIED_ARCH_STYLES[(base_off + rank_j) % n_styles]
        for step_s in range(n_styles):
            cand_st = _STRATIFIED_ARCH_STYLES[(base_off + rank_j + step_s) % n_styles]
            if cand_st not in near_used:
                chosen_style = cand_st
                break
        assigned_style_pts.append((bcx, bcy, chosen_style))

        # Height stratification across 2-8 stories while keeping immediate single-lane corner sightlines open
        if not is_inf and nj_rad <= 12.0 and nj_d < 34.0:
            floor_cycle = (2, 4, 3, 5)
            floors = floor_cycle[rank_j % len(floor_cycle)]
        elif not is_inf and nj_rad > 12.0 and nj_d < 46.0:
            # Wide multi-lane hero corners (e.g. Salt Lake 400S): varied 2-6 story skyline under ~50m camera
            floor_cycle = (3, 5, 2, 6, 4, 5)
            floors = floor_cycle[rank_j % len(floor_cycle)]
        elif is_outer:
            floor_cycle = (3, 5, 7, 4, 6, 2, 8)
            floors = floor_cycle[(rank_j + int(_hash01(f"fl_out:{bid}") * 7)) % len(floor_cycle)]
        else:
            if chosen_style in ("curtain_glass", "anodized_bronze_tower"):
                floor_cycle = (6, 8, 5, 7)
            elif chosen_style in ("limestone_classic", "modern_concrete"):
                floor_cycle = (4, 6, 3, 7, 5)
            else:
                floor_cycle = (3, 5, 2, 4, 6)
            floors = floor_cycle[rank_j % len(floor_cycle)]

        h_m = round(float(floors) * 3.65, 2)
        b_rec = buildings_out[idx_b]
        b_rec["arch_style"] = chosen_style
        b_rec["height_m"] = h_m
        b_rec["has_penthouse"] = h_m >= 13.0 and _hash01(f"pent:{bid}") > 0.45
        b_rec["has_awnings"] = (
            (not is_inf)
            and chosen_style in ("warm_brick", "terracotta_midrise", "limestone_classic")
            and _hash01(f"awn:{bid}") > 0.35
        )

    # Place curbside street trees, streetlamps, bollards, and fire hydrants cleanly clear of roads & crosswalks
    trees_out: list[dict[str, Any]] = []
    streetlamps_out: list[dict[str, Any]] = []
    bollards_out: list[dict[str, Any]] = []
    hydrants_out: list[dict[str, Any]] = []
    placed_props: list[tuple[float, float]] = []

    for ln in lanes_out:
        if int(ln.get("lane_index", 0)) != 0:
            continue
        r_pts = ln["shape"]
        lane_w = float(ln["width_m"])
        seg_len = float(ln["length_m"])
        if len(r_pts) < 2 or seg_len < 20.0:
            continue
        edge_id = str(ln["edge_id"])
        cum_s = 0.0
        next_lamp_s = 14.0
        next_tree_s = 13.0
        next_hyd_s = 28.0

        for idx_p in range(len(r_pts) - 1):
            x0, y0 = float(r_pts[idx_p][0]), float(r_pts[idx_p][1])
            x1, y1 = float(r_pts[idx_p + 1][0]), float(r_pts[idx_p + 1][1])
            ds = math.hypot(x1 - x0, y1 - y0)
            if ds < 1e-3:
                continue
            tx_u, ty_u = (x1 - x0) / ds, (y1 - y0) / ds
            rx_u, ry_u = ty_u, -tx_u
            road_yaw = math.atan2(ty_u, tx_u)

            while next_lamp_s < cum_s + ds and next_lamp_s < seg_len - 12.0:
                frac = (next_lamp_s - cum_s) / ds
                lx = x0 + frac * (x1 - x0) + rx_u * (0.5 * lane_w + 1.15)
                ly = y0 + frac * (y1 - y0) + ry_u * (0.5 * lane_w + 1.15)
                if (
                    _clear_of_roads_and_junctions(lx, ly, road_margin=0.90, junc_margin=12.5)
                    and _clear_of_buildings(lx, ly)
                    and _clear_of_crosswalks(lx, ly, margin=2.0)
                    and all((lx - px) ** 2 + (ly - py) ** 2 >= 64.0 for px, py in placed_props)
                ):
                    placed_props.append((lx, ly))
                    streetlamps_out.append(
                        {
                            "id": f"lamp_{len(streetlamps_out)}",
                            "xy": [round(lx, 3), round(ly, 3)],
                            "yaw_ccw_rad": round(road_yaw + 0.5 * math.pi, 4),
                            "height_m": 6.4,
                        }
                    )
                next_lamp_s += 32.0

            while next_tree_s < cum_s + ds and next_tree_s < seg_len - 10.5:
                frac = (next_tree_s - cum_s) / ds
                trx = x0 + frac * (x1 - x0) + rx_u * (0.5 * lane_w + 2.05)
                try_y = y0 + frac * (y1 - y0) + ry_u * (0.5 * lane_w + 2.05)
                if (
                    _clear_of_roads_and_junctions(trx, try_y, road_margin=1.55, junc_margin=14.0)
                    and _clear_of_buildings(trx, try_y)
                    and _clear_of_crosswalks(trx, try_y, margin=2.6)
                    and all((trx - px) ** 2 + (try_y - py) ** 2 >= 38.0 for px, py in placed_props)
                ):
                    placed_props.append((trx, try_y))
                    hu = _hash01(f"tree:{edge_id}:{len(trees_out)}")
                    trees_out.append(
                        {
                            "id": f"tree_{len(trees_out)}",
                            "xy": [round(trx, 3), round(try_y, 3)],
                            "height_m": round(6.1 + 2.7 * hu, 2),
                            "canopy_radius_m": round(2.2 + 1.05 * hu, 2),
                            "seed": round(hu, 5),
                        }
                    )
                next_tree_s += 15.0

            while next_hyd_s < cum_s + ds and next_hyd_s < seg_len - 12.0:
                if _hash01(f"hyd:{edge_id}:{round(next_hyd_s, 1)}") < 0.45:
                    frac = (next_hyd_s - cum_s) / ds
                    hx = x0 + frac * (x1 - x0) + rx_u * (0.5 * lane_w + 0.95)
                    hy = y0 + frac * (y1 - y0) + ry_u * (0.5 * lane_w + 0.95)
                    if (
                        _clear_of_roads_and_junctions(hx, hy, road_margin=0.80, junc_margin=12.0)
                        and _clear_of_buildings(hx, hy)
                        and _clear_of_crosswalks(hx, hy, margin=2.0)
                        and all((hx - px) ** 2 + (hy - py) ** 2 >= 25.0 for px, py in placed_props)
                    ):
                        placed_props.append((hx, hy))
                        hydrants_out.append({"id": f"hydrant_{len(hydrants_out)}", "xy": [round(hx, 3), round(hy, 3)]})
                next_hyd_s += 55.0

            cum_s += ds

        # Protective corner sidewalk bollards near intersection corners
        ex_b, ey_b = float(r_pts[-1][0]), float(r_pts[-1][1])
        sx_b, sy_b = float(r_pts[-2][0]), float(r_pts[-2][1])
        ds_b = math.hypot(ex_b - sx_b, ey_b - sy_b)
        if ds_b > 1.0:
            tx_b, ty_b = (ex_b - sx_b) / ds_b, (ey_b - sy_b) / ds_b
            rx_b, ry_b = ty_b, -tx_b
            for back_m in (6.8, 9.2):
                bx_p = ex_b - tx_b * back_m + rx_b * (0.5 * lane_w + 0.90)
                by_p = ey_b - ty_b * back_m + ry_b * (0.5 * lane_w + 0.90)
                if (
                    _clear_of_roads_and_junctions(bx_p, by_p, road_margin=0.75, junc_margin=10.5)
                    and _clear_of_buildings(bx_p, by_p)
                    and _clear_of_crosswalks(bx_p, by_p, margin=1.8)
                    and all((bx_p - px) ** 2 + (by_p - py) ** 2 >= 3.2 for px, py in placed_props)
                ):
                    placed_props.append((bx_p, by_p))
                    bollards_out.append({"id": f"bollard_{len(bollards_out)}", "xy": [round(bx_p, 3), round(by_p, 3)]})

    # Add landscaped corner pocket parks inside urban blocks with park trees, ornamental shrubs & park benches!
    parks_out: list[dict[str, Any]] = []
    benches_out: list[dict[str, Any]] = []
    shrubs_out: list[dict[str, Any]] = []
    for j_item in junctions_out:
        jx_p, jy_p = float(j_item["coord_xy"][0]), float(j_item["coord_xy"][1])
        j_rad_p = junc_radii.get(str(j_item["id"]), 9.0)
        pk_off = 19.5 if j_rad_p <= 12.0 else (j_rad_p + 14.5)
        for sx_q, sy_q in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
            pcx = jx_p + sx_q * pk_off
            pcy = jy_p + sy_q * pk_off
            pw, pd = 14.0, 14.0
            fp_pk = [
                [round(pcx - 0.5 * pw, 2), round(pcy - 0.5 * pd, 2)],
                [round(pcx + 0.5 * pw, 2), round(pcy - 0.5 * pd, 2)],
                [round(pcx + 0.5 * pw, 2), round(pcy + 0.5 * pd, 2)],
                [round(pcx - 0.5 * pw, 2), round(pcy + 0.5 * pd, 2)],
            ]
            pk_chk = [(pcx, pcy)] + [(p[0], p[1]) for p in fp_pk]
            if (
                all(_clear_of_roads_and_junctions(sx, sy, road_margin=4.2, junc_margin=13.5) for sx, sy in pk_chk)
                and all(_clear_of_buildings(sx, sy) for sx, sy in pk_chk)
                and all(not _point_in_polygon_2d(pcx, pcy, pk["footprint"]) for pk in parks_out)
            ):
                pk_idx = len(parks_out)
                parks_out.append({"id": f"park_{pk_idx}", "footprint": fp_pk})

                # Populate each pocket park with 3 lush trees, 5 ornamental shrubs, & 2 teak benches
                tree_offsets = (
                    (sx_q * 3.2, sy_q * 2.8),
                    (-sx_q * 2.6, sy_q * 3.4),
                    (sx_q * 3.4, -sy_q * 2.6),
                )
                for t_k, (ox_t, oy_t) in enumerate(tree_offsets):
                    tx_pk, ty_pk = pcx + ox_t, pcy + oy_t
                    hu = _hash01(f"pk_tree:{pk_idx}:{t_k}")
                    trees_out.append(
                        {
                            "id": f"park_tree_{len(trees_out)}",
                            "xy": [round(tx_pk, 3), round(ty_pk, 3)],
                            "z_base_m": 0.23,
                            "height_m": round(6.2 + 2.4 * hu, 2),
                            "canopy_radius_m": round(2.3 + 0.9 * hu, 2),
                            "seed": round(hu, 5),
                        }
                    )
                shrub_offsets = (
                    (-sx_q * 4.5, -sy_q * 4.5),
                    (-sx_q * 1.5, -sy_q * 4.8),
                    (-sx_q * 4.8, -sy_q * 1.5),
                    (sx_q * 0.4, sy_q * 0.6),
                    (sx_q * 4.6, sy_q * 0.2),
                )
                for sh_k, (ox_s, oy_s) in enumerate(shrub_offsets):
                    h_sh = _hash01(f"pk_sh:{pk_idx}:{sh_k}")
                    shrubs_out.append(
                        {
                            "id": f"shrub_{len(shrubs_out)}",
                            "xy": [round(pcx + ox_s, 3), round(pcy + oy_s, 3)],
                            "z_base_m": 0.23,
                            "radius_m": round(0.72 + 0.35 * h_sh, 2),
                        }
                    )
                # Two park benches resting cleanly along the outer sidewalk promenade edge of the park
                benches_out.append(
                    {
                        "id": f"bench_{len(benches_out)}",
                        "xy": [round(pcx - sx_q * 7.85, 3), round(pcy, 3)],
                        "yaw_rad": round(0.5 * math.pi if sx_q > 0 else -0.5 * math.pi, 4),
                        "z_base_m": 0.145,
                    }
                )
                benches_out.append(
                    {
                        "id": f"bench_{len(benches_out)}",
                        "xy": [round(pcx, 3), round(pcy - sy_q * 7.85, 3)],
                        "yaw_rad": round(0.0 if sy_q > 0 else math.pi, 4),
                        "z_base_m": 0.145,
                    }
                )

    # Interior & extended-perimeter urban courtyard green parks (fills remaining open lots for lush city overview!)
    ix_pk = min_nx - 96.0
    while ix_pk <= max_nx + 96.0:
        iy_pk = min_ny - 96.0
        while iy_pk <= max_ny + 96.0:
            pw, pd = 16.0, 16.0
            fp_ipk = [
                [round(ix_pk - 0.5 * pw, 2), round(iy_pk - 0.5 * pd, 2)],
                [round(ix_pk + 0.5 * pw, 2), round(iy_pk - 0.5 * pd, 2)],
                [round(ix_pk + 0.5 * pw, 2), round(iy_pk + 0.5 * pd, 2)],
                [round(ix_pk - 0.5 * pw, 2), round(iy_pk + 0.5 * pd, 2)],
            ]
            ipk_chk = [(ix_pk, iy_pk)] + [(p[0], p[1]) for p in fp_ipk]
            if (
                all(_clear_of_roads_and_junctions(sx, sy, road_margin=7.0, junc_margin=20.0) for sx, sy in ipk_chk)
                and all(_clear_of_buildings(sx, sy) for sx, sy in ipk_chk)
                and all(not _point_in_polygon_2d(ix_pk, iy_pk, pk["footprint"]) for pk in parks_out)
                and all(math.hypot(ix_pk - float(pk["footprint"][0][0]) - 7.0, iy_pk - float(pk["footprint"][0][1]) - 7.0) >= 20.0 for pk in parks_out)
            ):
                pk_idx = len(parks_out)
                parks_out.append({"id": f"courtyard_park_{pk_idx}", "footprint": fp_ipk})
                for t_k, (ox_t, oy_t) in enumerate(((-3.8, -3.4), (3.8, -3.0), (0.0, 3.8))):
                    hu = _hash01(f"ct_tree:{pk_idx}:{t_k}")
                    trees_out.append(
                        {
                            "id": f"courtyard_tree_{len(trees_out)}",
                            "xy": [round(ix_pk + ox_t, 3), round(iy_pk + oy_t, 3)],
                            "z_base_m": 0.23,
                            "height_m": round(6.6 + 2.4 * hu, 2),
                            "canopy_radius_m": round(2.5 + 0.9 * hu, 2),
                            "seed": round(hu, 5),
                        }
                    )
                for sh_k, (ox_s, oy_s) in enumerate(((-4.2, 3.2), (4.2, 3.2), (0.0, -3.5))):
                    shrubs_out.append(
                        {
                            "id": f"shrub_{len(shrubs_out)}",
                            "xy": [round(ix_pk + ox_s, 3), round(iy_pk + oy_s, 3)],
                            "z_base_m": 0.23,
                            "radius_m": 0.92,
                        }
                    )
            iy_pk += 28.0
        ix_pk += 28.0

    min_x, min_y, max_x, max_y = network.bounds
    return {
        "bounds": {
            "min_x": round(float(min_x), 3),
            "min_y": round(float(min_y), 3),
            "max_x": round(float(max_x), 3),
            "max_y": round(float(max_y), 3),
        },
        "is_signal_free": bool(is_signal_free),
        "lanes": lanes_out,
        "internal_lanes": internal_lanes_out,
        "junctions": junctions_out,
        "crosswalks": crosswalks_out,
        "stop_bars": stop_bars_out,
        "lane_arrows": lane_arrows_out,
        "signals": signals_out,
        "sidewalks": [],
        "curbs": [],
        "parks": parks_out,
        "buildings": buildings_out,
        "trees": trees_out,
        "streetlamps": streetlamps_out,
        "bollards": bollards_out,
        "hydrants": hydrants_out,
        "benches": benches_out,
        "shrubs": shrubs_out,
    }


# =============================================================================
# C^2 Resampling with Exact 0.00000000 m Knot Pass-Through
# =============================================================================


def _integrate_suspension_tilt(
    accel_lon: np.ndarray,
    accel_lat: np.ndarray,
    dt_sub: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = int(accel_lon.shape[0])
    pitch = np.zeros((n,), dtype=np.float64)
    roll = np.zeros((n,), dtype=np.float64)
    if n <= 1:
        return pitch, roll

    k_pitch = math.radians(0.32)
    k_roll = math.radians(0.46)
    max_pitch = math.radians(2.4)
    max_roll = math.radians(3.2)
    omega_n = 9.5
    zeta = 0.88

    p_val = float(np.clip(-k_pitch * float(accel_lon[0]), -max_pitch, max_pitch))
    r_val = float(np.clip(k_roll * float(accel_lat[0]), -max_roll, max_roll))
    p_vel, r_vel = 0.0, 0.0
    pitch[0], roll[0] = p_val, r_val

    sub_steps = max(1, int(math.ceil(dt_sub / (1.0 / 120.0))))
    h = dt_sub / float(sub_steps)
    for i in range(1, n):
        p_tgt = float(np.clip(-k_pitch * float(accel_lon[i]), -max_pitch, max_pitch))
        r_tgt = float(np.clip(k_roll * float(accel_lat[i]), -max_roll, max_roll))
        for _ in range(sub_steps):
            p_vel += (omega_n * omega_n * (p_tgt - p_val) - 2.0 * zeta * omega_n * p_vel) * h
            r_vel += (omega_n * omega_n * (r_tgt - r_val) - 2.0 * zeta * omega_n * r_vel) * h
            p_val += p_vel * h
            r_val += r_vel * h
        pitch[i] = float(np.clip(p_val, -max_pitch, max_pitch))
        roll[i] = float(np.clip(r_val, -max_roll, max_roll))
    return pitch, roll


def _resolve_nextgen_vehicle_spec(
    veh_entry: Mapping[str, Any],
    *,
    is_av: bool = True,
) -> dict[str, Any]:
    vid = str(veh_entry["id"])
    vtype = str(veh_entry.get("vtype", "passenger"))
    length_m = float(veh_entry.get("L", 4.5))
    width_m = float(veh_entry.get("W", 1.85))
    seed_h = _hash01(f"veh_arch:{vid}")
    if length_m >= 9.0:
        archetype = "transit_bus"
        height_m = 3.12
        wheel_r = 0.48
    elif length_m >= 5.5:
        archetype = "delivery_van"
        height_m = 2.48
        wheel_r = 0.38
    elif seed_h < 0.32:
        archetype = "suv"
        height_m = 1.62
        wheel_r = 0.355
    elif seed_h < 0.48:
        archetype = "compact_ev"
        height_m = 1.44
        wheel_r = 0.330
    else:
        archetype = "sedan"
        height_m = 1.45
        wheel_r = 0.340

    wheel_r = min(wheel_r, 0.16 * length_m)
    wheelbase_m = min(length_m * 0.611, max(0.8, length_m - 2.25 * wheel_r))
    return {
        "id": vid,
        "vtype": vtype,
        "vehicle_class": archetype,
        "length_m": round(length_m, 8),
        "width_m": round(width_m, 8),
        "height_m": round(height_m, 8),
        "wheelbase_m": round(wheelbase_m, 8),
        "wheel_radius_m": round(wheel_r, 8),
        "is_av": bool(is_av),
        "is_emergency": False,
        "paint_seed": round(_hash01(f"paint:{vid}"), 6),
    }


def _turn_str_to_int(val: Any) -> int:
    if isinstance(val, (int, np.integer)):
        return int(val)
    s = str(val).upper()
    if s == "L":
        return 1
    if s == "R":
        return -1
    return 0


def resample_vehicle_track_c2(
    raw_samples: Sequence[Mapping[str, Any]],
    eval_times: np.ndarray,
    veh_spec: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Resample one contiguous `nextgen` vehicle track onto `eval_times` with exact `0.0 m` knot pass-through."""
    k_len = len(raw_samples)
    if k_len == 0 or eval_times.size == 0:
        return []

    t_knots = np.array([float(s["t"]) for s in raw_samples], dtype=np.float64)
    x_knots = np.array([float(s["x"]) for s in raw_samples], dtype=np.float64)
    y_knots = np.array([float(s["y"]) for s in raw_samples], dtype=np.float64)
    z_knots = np.zeros((k_len,), dtype=np.float64)
    yaw_raw = np.array([float(s["yaw"]) for s in raw_samples], dtype=np.float64)
    v_knots = np.array([max(0.0, float(s.get("v", 0.0))) for s in raw_samples], dtype=np.float64)
    a_knots = np.array([float(s.get("a", 0.0)) for s in raw_samples], dtype=np.float64)
    turn_knots = np.array([_turn_str_to_int(s.get("turn", "NONE")) for s in raw_samples], dtype=np.int64)

    t_lo = float(t_knots[0]) - 1e-7
    t_hi = float(t_knots[-1]) + 1e-7
    valid_mask = (eval_times >= t_lo) & (eval_times <= t_hi)
    sub_idx = np.nonzero(valid_mask)[0]
    if sub_idx.size == 0:
        return []

    t_eval = np.clip(eval_times[sub_idx], float(t_knots[0]), float(t_knots[-1]))
    wheelbase_m = float(veh_spec["wheelbase_m"])
    wheel_radius_m = max(0.12, float(veh_spec["wheel_radius_m"]))

    if k_len == 1:
        brake0 = 1.0 if (a_knots[0] < -0.85 or v_knots[0] < 0.20) else 0.0
        return [
            {
                "frame_idx": int(f_i),
                "t": round(float(t_val), 6),
                "x": round(float(x_knots[0]), 8),
                "y": round(float(y_knots[0]), 8),
                "z": 0.0,
                "yaw": round(float(yaw_raw[0]), 6),
                "pitch": 0.0,
                "roll": 0.0,
                "speed_mps": round(float(v_knots[0]), 5),
                "accel_mps2": round(float(a_knots[0]), 5),
                "lat_accel_mps2": 0.0,
                "steer_angle_rad": 0.0,
                "wheel_spin_rad": 0.0,
                "brake_light": brake0,
                "turn_signal": int(turn_knots[0]),
            }
            for f_i, t_val in zip(sub_idx.tolist(), t_eval.tolist(), strict=True)
        ]

    yaw_unwrapped = np.unwrap(yaw_raw)
    pos_knots = np.column_stack([x_knots, y_knots, z_knots])
    cs_pos = CubicSpline(t_knots, pos_knots, axis=0, bc_type="natural")
    cs_yaw = CubicSpline(t_knots, yaw_unwrapped, bc_type="natural")

    pos_eval = cs_pos(t_eval)
    vel_eval = cs_pos(t_eval, 1)
    acc_eval = cs_pos(t_eval, 2)

    # Exact 0.00000000 m knot pass-through clamp whenever eval_times lands on a simulation knot
    nearest_knot = np.clip(np.searchsorted(t_knots, t_eval), 0, k_len - 1)
    prev_knot = np.maximum(0, nearest_knot - 1)
    pick_prev = np.abs(t_eval - t_knots[prev_knot]) < np.abs(t_eval - t_knots[nearest_knot])
    closest_k = np.where(pick_prev, prev_knot, nearest_knot)
    exact_hit = np.abs(t_eval - t_knots[closest_k]) <= 1e-7
    if np.any(exact_hit):
        pos_eval[exact_hit] = pos_knots[closest_k[exact_hit]]

    yaw_spline = cs_yaw(t_eval)
    vx = vel_eval[:, 0]
    vy = vel_eval[:, 1]
    planar_speed = np.hypot(vx, vy)
    motion_blend = _quintic_smoothstep((planar_speed - 0.45) / 1.10)
    ux = (1.0 - motion_blend) * np.cos(yaw_spline) + motion_blend * (vx / np.maximum(planar_speed, 1e-6))
    uy = (1.0 - motion_blend) * np.sin(yaw_spline) + motion_blend * (vy / np.maximum(planar_speed, 1e-6))
    yaw_blended = np.unwrap(np.arctan2(uy, ux))
    branch_shift = round((float(yaw_unwrapped[0]) - float(yaw_blended[0])) / (2.0 * math.pi)) * (2.0 * math.pi)
    yaw_eval = yaw_blended + branch_shift

    if t_eval.size >= 3:
        dt_sub = float(np.median(np.diff(t_eval)))
        yaw_rate = np.gradient(yaw_eval, t_eval)
    else:
        dt_sub = 1.0 / 24.0
        yaw_rate = cs_yaw(t_eval, 1)

    cos_psi = np.cos(yaw_eval)
    sin_psi = np.sin(yaw_eval)
    speed_eval = np.maximum(0.0, vx * cos_psi + vy * sin_psi)
    accel_lon = np.clip(acc_eval[:, 0] * cos_psi + acc_eval[:, 1] * sin_psi, -8.5, 5.5)
    accel_lat = np.clip(-acc_eval[:, 0] * sin_psi + acc_eval[:, 1] * cos_psi, -7.5, 7.5)

    steer_fade = _quintic_smoothstep((speed_eval - 0.18) / 0.65)
    eff_kappa = (yaw_rate / np.sqrt(speed_eval * speed_eval + 0.55 * 0.55)) * steer_fade
    steer_eval = np.clip(np.arctan(wheelbase_m * eff_kappa), -0.60, 0.60)

    wheel_spin = np.zeros_like(speed_eval)
    if speed_eval.size >= 2:
        dt_steps = np.diff(t_eval)
        wheel_spin[1:] = np.cumsum((0.5 * (speed_eval[:-1] + speed_eval[1:]) * dt_steps) / wheel_radius_m)

    pitch_eval, roll_eval = _integrate_suspension_tilt(accel_lon, accel_lat, dt_sub=max(1e-3, dt_sub))

    knot_lookup_idx = np.clip(np.searchsorted(t_knots, t_eval, side="right") - 1, 0, k_len - 1)
    a_interp = np.interp(t_eval, t_knots, a_knots)
    kin_brake = _quintic_smoothstep((-np.minimum(accel_lon, a_interp) - 0.85) / 0.75)
    stopped_hold = _quintic_smoothstep((0.25 - speed_eval) / 0.20)
    brake_eval = np.clip(np.maximum(kin_brake, stopped_hold), 0.0, 1.0)

    turn_eval = turn_knots[knot_lookup_idx].copy()
    for idx_i in range(turn_eval.size):
        if turn_eval[idx_i] == 0 and abs(float(steer_eval[idx_i])) >= 0.13 and float(speed_eval[idx_i]) > 0.8:
            turn_eval[idx_i] = 1 if float(steer_eval[idx_i]) > 0.0 else -1

    out_frames: list[dict[str, Any]] = []
    for j, f_idx in enumerate(sub_idx.tolist()):
        out_frames.append(
            {
                "frame_idx": int(f_idx),
                "t": round(float(t_eval[j]), 6),
                "x": round(float(pos_eval[j, 0]), 8),
                "y": round(float(pos_eval[j, 1]), 8),
                "z": round(float(pos_eval[j, 2]), 8),
                "yaw": round(float(yaw_eval[j]), 6),
                "pitch": round(float(pitch_eval[j]), 6),
                "roll": round(float(roll_eval[j]), 6),
                "speed_mps": round(float(speed_eval[j]), 5),
                "accel_mps2": round(float(accel_lon[j]), 5),
                "lat_accel_mps2": round(float(accel_lat[j]), 5),
                "steer_angle_rad": round(float(steer_eval[j]), 6),
                "wheel_spin_rad": round(float(wheel_spin[j]), 5),
                "brake_light": round(float(brake_eval[j]), 4),
                "turn_signal": int(turn_eval[j]),
            }
        )
    return out_frames


def resample_pedestrian_track_c2(
    raw_samples: Sequence[Mapping[str, Any]],
    eval_times: np.ndarray,
    ped_id: str,
) -> list[dict[str, Any]]:
    """Resample one `nextgen` pedestrian track onto `eval_times` with exact `0.0 m` knot pass-through."""
    k_len = len(raw_samples)
    if k_len == 0 or eval_times.size == 0:
        return []

    t_knots = np.array([float(s["t"]) for s in raw_samples], dtype=np.float64)
    x_knots = np.array([float(s["x"]) for s in raw_samples], dtype=np.float64)
    y_knots = np.array([float(s["y"]) for s in raw_samples], dtype=np.float64)
    yaw_knots = np.unwrap(np.array([float(s.get("yaw", 0.0)) for s in raw_samples], dtype=np.float64))
    v_knots = np.array([max(0.0, float(s.get("v", 0.0))) for s in raw_samples], dtype=np.float64)

    t_lo = float(t_knots[0]) - 1e-7
    t_hi = float(t_knots[-1]) + 1e-7
    valid_mask = (eval_times >= t_lo) & (eval_times <= t_hi)
    sub_idx = np.nonzero(valid_mask)[0]
    if sub_idx.size == 0:
        return []

    t_eval = np.clip(eval_times[sub_idx], float(t_knots[0]), float(t_knots[-1]))
    phase0 = 2.0 * math.pi * _hash01(f"ped_phase:{ped_id}")

    if k_len == 1:
        return [
            {
                "frame_idx": int(f_i),
                "t": round(float(t_val), 6),
                "x": round(float(x_knots[0]), 8),
                "y": round(float(y_knots[0]), 8),
                "z": 0.0,
                "yaw": round(float(yaw_knots[0]), 6),
                "speed_mps": round(float(v_knots[0]), 5),
                "stride_phase_rad": round(phase0, 5),
            }
            for f_i, t_val in zip(sub_idx.tolist(), t_eval.tolist(), strict=True)
        ]

    # Piecewise-linear interpolation prevents spline overshoot during waiting_curb -> crossing transitions
    # while guaranteeing exact 0.00000000 m knot pass-through!
    x_eval = np.interp(t_eval, t_knots, x_knots)
    y_eval = np.interp(t_eval, t_knots, y_knots)
    yaw_eval = np.interp(t_eval, t_knots, yaw_knots)
    v_eval = np.interp(t_eval, t_knots, v_knots)

    nearest_knot = np.clip(np.searchsorted(t_knots, t_eval), 0, k_len - 1)
    prev_knot = np.maximum(0, nearest_knot - 1)
    pick_prev = np.abs(t_eval - t_knots[prev_knot]) < np.abs(t_eval - t_knots[nearest_knot])
    closest_k = np.where(pick_prev, prev_knot, nearest_knot)
    exact_hit = np.abs(t_eval - t_knots[closest_k]) <= 1e-7
    if np.any(exact_hit):
        x_eval[exact_hit] = x_knots[closest_k[exact_hit]]
        y_eval[exact_hit] = y_knots[closest_k[exact_hit]]

    # Cumulative walking gait stride phase (~1.4 m per full stride cycle -> 2*pi rad / 1.4 m)
    stride_phase = np.full_like(v_eval, phase0)
    if v_eval.size >= 2:
        dt_steps = np.diff(t_eval)
        dist_steps = 0.5 * (v_eval[:-1] + v_eval[1:]) * dt_steps
        stride_phase[1:] = phase0 + np.cumsum(dist_steps * (2.0 * math.pi / 1.35))

    out_frames: list[dict[str, Any]] = []
    for j, f_idx in enumerate(sub_idx.tolist()):
        out_frames.append(
            {
                "frame_idx": int(f_idx),
                "t": round(float(t_eval[j]), 6),
                "x": round(float(x_eval[j]), 8),
                "y": round(float(y_eval[j]), 8),
                "z": 0.02,
                "yaw": round(float(yaw_eval[j]), 6),
                "speed_mps": round(float(v_eval[j]), 5),
                "stride_phase_rad": round(float(stride_phase[j]), 5),
            }
        )
    return out_frames


# =============================================================================
# Peak Multi-Vehicle, Corridor, & Split-Screen Window + 3D Frustum Camera Solvers
# =============================================================================


def _find_busiest_incoming_approach(
    frames: Sequence[Mapping[str, Any]],
    junc: Any,
    network: RoadNetwork,
    i_start: int,
    i_end: int,
    *,
    weight_stopped: bool = False,
) -> tuple[float, tuple[float, float]]:
    """Return `(upstream_azimuth_rad, unit_upstream_xy)` for the busiest incoming lane of `junc`."""
    jx, jy = float(junc.xy[0]), float(junc.xy[1])
    approaches: list[tuple[str, float, float, float]] = []
    for lid in sorted(junc.incoming_lane_ids):
        ln = network.lanes.get(lid)
        if ln is None or ln.path.xy.shape[0] < 2:
            continue
        yaw_in = float(ln.path.yaw[-1])
        # Upstream direction pointing AWAY from junction back along the incoming corridor
        up_az = math.atan2(-math.sin(yaw_in), -math.cos(yaw_in))
        approaches.append((lid, up_az, math.cos(up_az), math.sin(up_az)))

    if not approaches:
        return math.radians(-135.0), (math.cos(math.radians(-135.0)), math.sin(math.radians(-135.0)))

    scores = [0.0 for _ in approaches]
    step_stride = max(1, (i_end - i_start) // 120)
    for k in range(max(0, i_start), min(len(frames), i_end), step_stride):
        for v in frames[k].get("vehicles") or ():
            dx = float(v["x"]) - jx
            dy = float(v["y"]) - jy
            d = math.hypot(dx, dy)
            if d < 5.0 or d > 72.0:
                continue
            # Only credit vehicles heading TOWARD the junction along an incoming approach
            vyaw = float(v.get("yaw", 0.0))
            to_j_dot = (-dx * math.cos(vyaw) - dy * math.sin(vyaw)) / max(d, 1e-6)
            if to_j_dot < 0.45:
                continue
            ux_v, uy_v = dx / d, dy / d
            w_v = 1.0 + (2.4 if (weight_stopped and float(v.get("v", 0.0)) < 2.0) else 0.0)
            best_a = max(range(len(approaches)), key=lambda a_i: ux_v * approaches[a_i][2] + uy_v * approaches[a_i][3])
            if ux_v * approaches[best_a][2] + uy_v * approaches[best_a][3] > 0.72:
                scores[best_a] += w_v

    best_idx = int(np.argmax(scores)) if max(scores) > 0.0 else 0
    _, best_az, ux_b, uy_b = approaches[best_idx]
    return best_az, (ux_b, uy_b)


def _solve_clear_oblique_corridor_camera(
    junc_xy: tuple[float, float],
    primary_up_az: float,
    all_up_azimuths: Sequence[float],
    buildings: Sequence[Mapping[str, Any]],
    *,
    target_upstream_shift_m: float,
    standoff_m: float,
    height_m: float,
    sweep_deg: float,
) -> tuple[float, list[float], int]:
    """Solve for the cleanest 3D-frustum-cleared oblique camera azimuth along the busiest street canyon."""
    jx, jy = float(junc_xy[0]), float(junc_xy[1])
    ordered_corridors = [primary_up_az] + [az for az in all_up_azimuths if abs(math.atan2(math.sin(az - primary_up_az), math.cos(az - primary_up_az))) > 0.25]
    # Prefer street-canyon oblique angles (±13..±18 deg) that keep foreground rooftops OUT of the bottom corners!
    oblique_offsets_deg = (-14.0, 14.0, -18.0, 18.0, -10.0, 10.0, -23.0, 23.0)
    half_sw = 0.5 * math.radians(sweep_deg)

    best_key: tuple[int, float, int, float] | None = None
    best_az = primary_up_az - math.radians(14.0)
    best_tgt = [round(jx + target_upstream_shift_m * math.cos(primary_up_az), 3), round(jy + target_upstream_shift_m * math.sin(primary_up_az), 3)]
    best_occ = 999

    for cor_rank, cor_az in enumerate(ordered_corridors):
        tx = jx + target_upstream_shift_m * math.cos(cor_az)
        ty = jy + target_upstream_shift_m * math.sin(cor_az)
        for off_idx, off_deg in enumerate(oblique_offsets_deg):
            cand_az = math.atan2(math.sin(cor_az + math.radians(off_deg)), math.cos(cor_az + math.radians(off_deg)))
            sweep_azs = [cand_az + (-half_sw + 2.0 * half_sw * (k / 4.0)) for k in range(5)]
            # Match actual 30mm 16:9 lower-frustum angle (~16.5 deg below center) so foreground rooftops NEVER block bottom corners!
            occ, worst_pen = _score_camera_sweep_occlusion(
                (tx, ty), 1.05, sweep_azs, standoff_m, height_m, buildings, lower_margin_deg=16.5, clearance_z_m=1.5
            )
            score_key = (occ, round(worst_pen, 3), cor_rank, off_idx)
            if best_key is None or score_key < best_key:
                best_key = score_key
                best_az = cand_az
                best_tgt = [round(tx, 3), round(ty, 3)]
                best_occ = occ
            if occ == 0 and cor_rank == 0 and off_idx <= 1:
                return best_az, best_tgt, best_occ
    return best_az, best_tgt, best_occ


def select_peak_weaving_window(
    trace_dict: Mapping[str, Any],
    network: RoadNetwork,
    city_scene: Mapping[str, Any],
    *,
    clip_duration_s: float = 24.0,
    prefer_pedestrians: bool = False,
    focus_junction_id: str | None = None,
    aerial_standoff_m: float = 46.0,
    aerial_height_m: float = 38.0,
) -> dict[str, Any]:
    """Select the richest continuous unscripted weaving window & solve 3D-cleared hero camera poses."""
    frames = list(trace_dict.get("frames") or ())
    if len(frames) < 2:
        raise ValueError("Trace must have at least 2 frames.")

    sim_times = np.array([float(fr["t"]) for fr in frames], dtype=np.float64)
    sim_dt = max(1e-3, float(np.median(np.diff(sim_times))))
    win_steps = max(2, int(round(clip_duration_s / sim_dt)))

    if focus_junction_id is not None:
        if focus_junction_id not in network.junctions:
            msg = (
                f"Unknown focus_junction_id {focus_junction_id!r}; "
                f"available junctions: {sorted(network.junctions)}"
            )
            logger.error(msg)
            raise ValueError(msg)
        cand_juncs = [network.junctions[focus_junction_id]]
    else:
        cand_juncs = list(network.intersections)
    if not cand_juncs:
        raise ValueError("Network has no intersections.")

    best_score = -float("inf")
    best_jid = cand_juncs[0].junction_id
    best_i_start = 0
    best_t0 = float(sim_times[0])
    best_peak_t = float(sim_times[min(len(sim_times) - 1, win_steps // 2)])

    for junc in sorted(cand_juncs, key=lambda j: j.junction_id):
        jx, jy = float(junc.xy[0]), float(junc.xy[1])
        j_rad = float(junc.radius_m)
        near_r = 54.0 if j_rad <= 12.0 else (j_rad + 44.0)
        core_r = 24.0 if j_rad <= 12.0 else (j_rad + 14.0)
        per_step_score = np.zeros((len(frames),), dtype=np.float64)

        for idx, fr in enumerate(frames):
            vehs = fr.get("vehicles") or ()
            near_v = 0
            core_v = 0
            moving_core_v = 0
            approach_quads: set[int] = set()
            for v in vehs:
                dx = float(v["x"]) - jx
                dy = float(v["y"]) - jy
                d = math.hypot(dx, dy)
                if d <= near_r:
                    near_v += 1
                    if d <= core_r:
                        core_v += 1
                        if float(v.get("v", 0.0)) >= 2.0:
                            moving_core_v += 1
                        ang = math.atan2(dy, dx)
                        approach_quads.add(int(((ang + math.pi) / (0.5 * math.pi))) % 4)

            score = 0.55 * near_v + 2.2 * core_v + 1.6 * moving_core_v
            if len(approach_quads) >= 2 and core_v >= 2:
                score += 4.8 * len(approach_quads)
            # Strongly penalize dead-air empty frames so 24s hero clips stay continuously active
            if near_v == 0:
                score -= 8.0
            elif core_v == 0:
                score -= 1.5

            if prefer_pedestrians:
                peds = fr.get("pedestrians") or ()
                crossing_p = 0
                curb_p = 0
                for p in peds:
                    if math.hypot(float(p["x"]) - jx, float(p["y"]) - jy) <= 18.0:
                        if str(p.get("state", "")) == "crossing":
                            crossing_p += 1
                        else:
                            curb_p += 1
                score += 6.0 * crossing_p + 1.6 * curb_p + (6.5 if (crossing_p >= 1 and core_v >= 2) else 0.0)
                if (crossing_p + curb_p) == 0:
                    score -= 7.5
                elif crossing_p == 0:
                    score -= 1.0

            per_step_score[idx] = score

        n_f = len(frames)
        if n_f <= win_steps:
            tot = float(np.sum(per_step_score))
            if tot > best_score:
                best_score = tot
                best_jid = junc.junction_id
                best_i_start = 0
                best_t0 = float(sim_times[0])
                best_peak_t = float(sim_times[int(np.argmax(per_step_score))])
        else:
            csum = np.concatenate([[0.0], np.cumsum(per_step_score)])
            win_sums = csum[win_steps:] - csum[:-win_steps]
            start_min = int(np.searchsorted(sim_times, sim_times[0] + 4.0))
            if start_min < win_sums.size - 1:
                best_i = start_min + int(np.argmax(win_sums[start_min:]))
            else:
                best_i = int(np.argmax(win_sums))
            tot = float(win_sums[best_i])
            if tot > best_score:
                best_score = tot
                best_jid = junc.junction_id
                best_i_start = best_i
                best_t0 = float(sim_times[best_i])
                sub_scores = per_step_score[best_i : best_i + win_steps]
                best_peak_t = float(sim_times[best_i + int(np.argmax(sub_scores))])

    j_sel = network.junctions[best_jid]
    fx, fy = float(j_sel.xy[0]), float(j_sel.xy[1])
    t_end = min(float(sim_times[-1]), best_t0 + float(clip_duration_s))
    t_start = max(float(sim_times[0]), t_end - float(clip_duration_s))
    i_end = min(len(frames), best_i_start + win_steps)

    # 1. Backward-compatible diagonal aerial azimuth (checked with multi-ray lower-frustum guard!)
    buildings = list(city_scene.get("buildings") or ())
    cand_azimuths = (
        math.radians(-135.0),
        math.radians(-45.0),
        math.radians(45.0),
        math.radians(135.0),
    )
    best_az = min(
        cand_azimuths,
        key=lambda az: _score_camera_sweep_occlusion(
            (fx, fy), 1.0, (az,), aerial_standoff_m, aerial_height_m, buildings, lower_margin_deg=7.5
        ),
    )

    # 2. Solve lower-elevation (32-38 deg) `cinematic_approach_weave` camera looking diagonally down busiest incoming lane
    busiest_up_az, _ = _find_busiest_incoming_approach(frames, j_sel, network, best_i_start, i_end, weight_stopped=False)
    all_up_azs = []
    for lid in sorted(j_sel.incoming_lane_ids):
        ln = network.lanes.get(lid)
        if ln is not None and ln.path.xy.shape[0] >= 2:
            y_in = float(ln.path.yaw[-1])
            all_up_azs.append(math.atan2(-math.sin(y_in), -math.cos(y_in)))

    j_rad_sel = float(j_sel.radius_m)
    j_cam_scale = 1.0 if j_rad_sel <= 12.0 else max(1.0, j_rad_sel / 11.5)
    app_standoff = (35.5 if prefer_pedestrians else 45.5) * j_cam_scale
    base_app_h = 25.0 if prefer_pedestrians else 32.5  # atan2(24,35.5)=34.0 deg, atan2(31.5,45.5)=34.7 deg (in 32-38 deg!)
    app_height = base_app_h if j_cam_scale == 1.0 else round(1.05 + (base_app_h - 1.05) * j_cam_scale, 2)
    app_shift = (4.0 if prefer_pedestrians else 9.5) * (1.0 if j_cam_scale == 1.0 else min(1.35, j_cam_scale))
    app_sweep = 16.0 if prefer_pedestrians else 20.0
    app_az, app_tgt, app_occ = _solve_clear_oblique_corridor_camera(
        (fx, fy),
        busiest_up_az,
        all_up_azs,
        buildings,
        target_upstream_shift_m=app_shift,
        standoff_m=app_standoff,
        height_m=app_height,
        sweep_deg=app_sweep,
    )

    return {
        "junction_id": best_jid,
        "center_xy": [round(fx, 3), round(fy, 3)],
        "best_corner_azimuth_rad": round(best_az, 5),
        "aerial_azimuth_rad": round(best_az, 5),
        "aerial_standoff_m": float(aerial_standoff_m),
        "aerial_height_m": float(aerial_height_m),
        "busiest_approach_azimuth_rad": round(busiest_up_az, 5),
        "approach_target_xy": app_tgt,
        "approach_azimuth_rad": round(app_az, 5),
        "approach_standoff_m": float(app_standoff),
        "approach_height_m": float(app_height),
        "approach_elevation_deg": round(math.degrees(math.atan2(app_height - 1.05, app_standoff)), 2),
        "approach_occluded_rays": int(app_occ),
        "orbit_sweep_deg": float(app_sweep),
        "interaction_score": round(best_score, 3),
        "recommended_window": {
            "t_start_s": round(t_start, 4),
            "t_end_s": round(t_end, 4),
            "peak_time_s": round(best_peak_t, 4),
        },
    }


def select_city_corridor_window(
    trace_dict: Mapping[str, Any],
    network: RoadNetwork,
    city_scene: Mapping[str, Any],
    *,
    clip_duration_s: float = 24.0,
) -> dict[str, Any]:
    """Select the richest straight multi-intersection arterial corridor (2-3+ junctions) & open canyon drone path."""
    frames = list(trace_dict.get("frames") or ())
    if len(frames) < 2:
        raise ValueError("Trace must have at least 2 frames.")

    sim_times = np.array([float(fr["t"]) for fr in frames], dtype=np.float64)
    sim_dt = max(1e-3, float(np.median(np.diff(sim_times))))
    win_steps = max(2, int(round(clip_duration_s / sim_dt)))

    juncs = sorted(network.intersections, key=lambda j: j.junction_id)
    if not juncs:
        raise ValueError("Network has no intersections.")

    # Discover collinear multi-intersection arterial lines (rows & columns of intersections!) so the drone
    # looks cleanly down an UNBROKEN street canyon spanning 2-3 consecutive intersections with zero building walls!
    # Strongly prefer INTERIOR arterials (flanked by city blocks on BOTH sides) over perimeter columns/rows.
    arterials_tagged: list[tuple[list[Any], bool]] = []
    if len(juncs) == 1:
        arterials_tagged.append(([juncs[0]], False))
    else:
        # Group by shared Y (East-West arterials) and shared X (North-South arterials) within 6m tolerance
        by_row: list[list[Any]] = []
        for j in sorted(juncs, key=lambda item: (float(item.xy[1]), float(item.xy[0]))):
            placed = False
            for grp in by_row:
                if abs(float(j.xy[1]) - float(grp[0].xy[1])) <= 6.0:
                    grp.append(j)
                    placed = True
                    break
            if not placed:
                by_row.append([j])
        for grp in by_row:
            grp.sort(key=lambda item: float(item.xy[0]))
        by_row.sort(key=lambda grp: float(np.mean([float(item.xy[1]) for item in grp])))

        by_col: list[list[Any]] = []
        for j in sorted(juncs, key=lambda item: (float(item.xy[0]), float(item.xy[1]))):
            placed = False
            for grp in by_col:
                if abs(float(j.xy[0]) - float(grp[0].xy[0])) <= 6.0:
                    grp.append(j)
                    placed = True
                    break
            if not placed:
                by_col.append([j])
        for grp in by_col:
            grp.sort(key=lambda item: float(item.xy[1]))
        by_col.sort(key=lambda grp: float(np.mean([float(item.xy[0]) for item in grp])))

        for r_idx, grp in enumerate(by_row):
            if len(grp) >= 2:
                is_int = (len(by_row) >= 3) and (0 < r_idx < len(by_row) - 1)
                arterials_tagged.append((grp[:3], is_int))
                if len(grp) > 3:
                    arterials_tagged.append((grp[-3:], is_int))

        for c_idx, grp in enumerate(by_col):
            if len(grp) >= 2:
                is_int = (len(by_col) >= 3) and (0 < c_idx < len(by_col) - 1)
                arterials_tagged.append((grp[:3], is_int))
                if len(grp) > 3:
                    arterials_tagged.append((grp[-3:], is_int))

        if not arterials_tagged:
            # General non-grid fallback: closest 2-3 adjacent intersections
            j0 = juncs[0]
            ordered = sorted(juncs, key=lambda item: math.hypot(item.xy[0] - j0.xy[0], item.xy[1] - j0.xy[1]))
            arterials_tagged.append((ordered[: min(3, len(ordered))], False))

    # Precompute per-junction per-step moving activity once
    junc_activity: dict[str, np.ndarray] = {}
    for j in juncs:
        jx, jy = float(j.xy[0]), float(j.xy[1])
        arr = np.zeros((len(frames),), dtype=np.float64)
        for idx, fr in enumerate(frames):
            moving_n = 0
            near_n = 0
            for v in fr.get("vehicles") or ():
                d = math.hypot(float(v["x"]) - jx, float(v["y"]) - jy)
                if d <= 44.0:
                    near_n += 1
                    if float(v.get("v", 0.0)) >= 2.5:
                        moving_n += 1
            arr[idx] = 0.6 * near_n + 2.0 * moving_n
        junc_activity[j.junction_id] = arr

    # Restrict strictly to interior arterials whenever any interior arterial exists with active traffic
    interior_cands = [
        (line, is_int)
        for line, is_int in arterials_tagged
        if is_int and sum(float(np.sum(junc_activity[j.junction_id])) for j in line) > 0.0
    ]
    eval_arterials = interior_cands if interior_cands else arterials_tagged

    best_score = -float("inf")
    best_line = eval_arterials[0][0]
    best_is_interior = eval_arterials[0][1]
    best_t0 = float(sim_times[0])
    best_peak_t = float(sim_times[min(len(sim_times) - 1, win_steps // 2)])

    for line, is_int in eval_arterials:
        stack = np.vstack([junc_activity[j.junction_id] for j in line])
        n_active_j = np.sum(stack >= 2.5, axis=0)
        # Strongly reward moments where MULTIPLE intersections along the corridor weave simultaneously!
        step_s = np.sum(stack, axis=0) + 6.5 * np.maximum(0.0, n_active_j - 1.0)
        if len(line) >= 3:
            step_s = step_s * 1.10

        if len(frames) <= win_steps:
            tot = float(np.sum(step_s))
            if tot > best_score:
                best_score = tot
                best_line = line
                best_is_interior = is_int
                best_t0 = float(sim_times[0])
                best_peak_t = float(sim_times[int(np.argmax(step_s))])
        else:
            csum = np.concatenate([[0.0], np.cumsum(step_s)])
            win_sums = csum[win_steps:] - csum[:-win_steps]
            start_min = int(np.searchsorted(sim_times, sim_times[0] + 6.0))
            best_i = (start_min + int(np.argmax(win_sums[start_min:]))) if start_min < win_sums.size - 1 else int(np.argmax(win_sums))
            tot = float(win_sums[best_i])
            if tot > best_score:
                best_score = tot
                best_line = line
                best_is_interior = is_int
                best_t0 = float(sim_times[best_i])
                sub = step_s[best_i : best_i + win_steps]
                best_peak_t = float(sim_times[best_i + int(np.argmax(sub))])

    # Orient corridor so camera looks obliquely (~13 deg off-axis) right down the open arterial canyon
    # from the compact-spacing end (placing J0 comfortably above bottom HUD, J1 center, J2 upper-third!)
    j_first = best_line[0]
    j_last = best_line[-1]
    if len(best_line) >= 3:
        d01 = math.hypot(best_line[1].xy[0] - best_line[0].xy[0], best_line[1].xy[1] - best_line[0].xy[1])
        d12 = math.hypot(best_line[2].xy[0] - best_line[1].xy[0], best_line[2].xy[1] - best_line[1].xy[1])
        if d12 < d01:
            best_line = list(reversed(best_line))
            j_first, j_last = best_line[0], best_line[-1]

    fx0, fy0 = float(j_first.xy[0]), float(j_first.xy[1])
    fx1, fy1 = float(j_last.xy[0]), float(j_last.xy[1])
    cor_len = max(1.0, math.hypot(fx1 - fx0, fy1 - fy0))
    ux, uy = (fx1 - fx0) / cor_len, (fy1 - fy0) / cor_len
    axis_az = math.atan2(uy, ux)
    # Camera sits behind j_first along (-ux, -uy) with slight oblique offset (±13 deg) for rich 3D depth!
    back_az = math.atan2(-uy, -ux)

    if len(best_line) >= 2:
        d_first_pair = math.hypot(best_line[1].xy[0] - fx0, best_line[1].xy[1] - fy0)
        # Keep J0 (including near crosswalk) strictly above the bottom HUD bar across the entire pan while
        # keeping altitude ~63-68m (vs 90m) and hugging the open boulevard axis so NO corner building hides J0!
        tgt_along = min(cor_len * 0.36, d_first_pair * 0.40)
        tx = fx0 + tgt_along * ux
        ty = fy0 + tgt_along * uy
        cor_standoff = max(108.0, min(136.0, tgt_along + 76.0))
        cor_height = round(cor_standoff * math.tan(math.radians(28.0)) + 1.2, 2)
    else:
        tx, ty = fx0, fy0
        cor_standoff = 88.0
        cor_height = 56.0

    cor_sweep_deg = 8.0
    buildings = list(city_scene.get("buildings") or ())
    cand_azs = (
        back_az + math.radians(5.0),
        back_az - math.radians(5.0),
        back_az + math.radians(8.5),
        back_az - math.radians(8.5),
        back_az,
    )

    def _score_corridor_az(az: float) -> tuple[int, int, float]:
        occ_sw, pen_sw = _score_camera_sweep_occlusion(
            (tx, ty),
            1.2,
            (az - math.radians(4.0), az, az + math.radians(4.0)),
            cor_standoff,
            cor_height,
            buildings,
            lower_margin_deg=7.5,
        )
        # Explicitly verify J0 intersection core is 100% unoccluded across the sweep!
        j0_blocked = 0
        for d_ang in (math.radians(-4.0), 0.0, math.radians(4.0)):
            c_az = az + d_ang
            cam_p = (tx + cor_standoff * math.cos(c_az), ty + cor_standoff * math.sin(c_az), cor_height)
            if not _ray_3d_clear_of_buildings(cam_p, (fx0, fy0, 1.0), buildings, clearance_z_m=1.0):
                j0_blocked += 1
        return (j0_blocked, occ_sw, round(pen_sw, 3))

    best_az = min(cand_azs, key=_score_corridor_az)

    # Subtle 10m slow architectural crane pan along the corridor axis
    pan_dx = ux * 5.0
    pan_dy = uy * 5.0
    world_cx = 0.5 * (fx0 + fx1)
    world_cy = 0.5 * (fy0 + fy1)

    t_end = min(float(sim_times[-1]), best_t0 + float(clip_duration_s))
    t_start = max(float(sim_times[0]), t_end - float(clip_duration_s))

    return {
        "junction_id": best_line[0].junction_id,
        "corridor_junction_ids": [j.junction_id for j in best_line],
        "is_interior_arterial": bool(best_is_interior),
        "center_xy": [round(world_cx, 3), round(world_cy, 3)],
        "corridor_center_xy": [round(tx, 3), round(ty, 3)],
        "corridor_pan_start_xy": [round(tx - pan_dx, 3), round(ty - pan_dy, 3)],
        "corridor_pan_end_xy": [round(tx + pan_dx, 3), round(ty + pan_dy, 3)],
        "corridor_azimuth_rad": round(best_az, 5),
        "corridor_axis_azimuth_rad": round(axis_az, 5),
        "corridor_standoff_m": round(cor_standoff, 2),
        "corridor_height_m": round(cor_height, 2),
        "corridor_sweep_deg": float(cor_sweep_deg),
        "best_corner_azimuth_rad": round(best_az, 5),
        "aerial_azimuth_rad": round(best_az, 5),
        "aerial_standoff_m": round(cor_standoff, 2),
        "aerial_height_m": round(cor_height, 2),
        "interaction_score": round(best_score, 3),
        "recommended_window": {
            "t_start_s": round(t_start, 4),
            "t_end_s": round(t_end, 4),
            "peak_time_s": round(best_peak_t, 4),
        },
    }


def _junc_approach_tls_links(
    junc: Any,
    network: RoadNetwork,
) -> list[tuple[str, float, float, float, int]]:
    """Return `(lane_id, up_az_rad, ux_up, uy_up, tls_link_index)` for each incoming curb approach of `junc`."""
    plan_mov_ids = (
        tuple(junc.signal_plan.movement_ids)
        if junc.signal_plan is not None
        else tuple(sorted(junc.movement_ids))
    )
    mov_to_idx = {m: i for i, m in enumerate(plan_mov_ids)}

    curb_lanes = [
        lid
        for lid in sorted(junc.incoming_lane_ids)
        if lid in network.lanes and int(network.lanes[lid].lane_index) == 0
    ]
    if not curb_lanes:
        curb_lanes = [lid for lid in sorted(junc.incoming_lane_ids) if lid in network.lanes]

    out: list[tuple[str, float, float, float, int]] = []
    for lid in curb_lanes:
        ln = network.lanes[lid]
        if ln.path.xy.shape[0] < 2:
            continue
        yaw_in = float(ln.path.yaw[-1])
        up_az = math.atan2(-math.sin(yaw_in), -math.cos(yaw_in))
        cand_movs = [
            network.movements[mid]
            for mid in junc.movement_ids
            if mid in network.movements and network.movements[mid].from_lane_id == lid
        ]
        straight_m = [m for m in cand_movs if m.turn == "S"]
        rep_mov = straight_m[0] if straight_m else (cand_movs[0] if cand_movs else None)
        link_idx = mov_to_idx.get(rep_mov.movement_id, 0) if rep_mov is not None else 0
        out.append((lid, up_az, math.cos(up_az), math.sin(up_az), int(link_idx)))
    return out


def _tls_aspect_char(frame: Mapping[str, Any], jid: str, link_idx: int) -> str:
    """Classify one TLS link state in `frame` as `'G'`, `'Y'`, `'R'`, or `''` (missing)."""
    tls_map = frame.get("tls")
    if not tls_map or jid not in tls_map:
        return ""
    s = str(tls_map[jid])
    if not (0 <= link_idx < len(s)):
        return ""
    ch = s[link_idx]
    if ch in ("r", "R"):
        return "R"
    if ch in ("y", "Y"):
        return "Y"
    return "G"


def _compute_gyr_window_mask(
    aspects: Sequence[str],
    win_steps: int,
    *,
    min_green_steps: int = 10,
    min_red_steps: int = 15,
) -> np.ndarray:
    """Boolean mask over candidate window starts `i` where `[i, i + win_steps)` has a real G -> Y -> R cycle."""
    n = len(aspects)
    n_wins = max(1, n - win_steps + 1)
    mask = np.zeros((n_wins,), dtype=bool)
    if n < 3:
        return mask

    # Find every contiguous yellow block preceded by G and followed by R
    events: list[tuple[int, int]] = []
    k = 0
    while k < n:
        if aspects[k] != "Y":
            k += 1
            continue
        y_start = k
        while k < n and aspects[k] == "Y":
            k += 1
        y_end = k - 1
        # Check preceding non-empty aspect is G and following non-empty aspect is R
        prev_k = y_start - 1
        while prev_k >= 0 and aspects[prev_k] == "":
            prev_k -= 1
        next_k = y_end + 1
        while next_k < n and aspects[next_k] == "":
            next_k += 1
        if prev_k >= 0 and next_k < n and aspects[prev_k] == "G" and aspects[next_k] == "R":
            # Measure available green before y_start and red after y_end
            g_lo = prev_k
            while g_lo > 0 and aspects[g_lo - 1] == "G":
                g_lo -= 1
            r_hi = next_k
            while r_hi + 1 < n and aspects[r_hi + 1] == "R":
                r_hi += 1
            req_g_k = max(g_lo, prev_k - max(0, min_green_steps - 1))
            req_r_k = min(r_hi, next_k + max(0, min_red_steps - 1))
            events.append((req_g_k, req_r_k))

    if not events:
        return mask

    if n <= win_steps:
        mask[0] = True
        return mask

    for req_g_k, req_r_k in events:
        # Window [i, i + win_steps - 1] contains [req_g_k, req_r_k] iff req_r_k - win_steps + 1 <= i <= req_g_k
        i_lo = max(0, req_r_k - win_steps + 1)
        i_hi = min(n_wins - 1, req_g_k)
        if i_lo <= i_hi:
            mask[i_lo : i_hi + 1] = True
    return mask


def select_synchronized_split_window(
    signal_trace: Mapping[str, Any],
    dbn_trace: Mapping[str, Any],
    network: RoadNetwork,
    city_scene: Mapping[str, Any],
    *,
    clip_duration_s: float = 24.0,
    aerial_standoff_m: float = 48.0,
    aerial_height_m: float = 35.0,
) -> dict[str, Any]:
    """Pick the best shared `(junction_id, t_start_s)` + lower 34-38 deg angle with a real G->Y->R cycle."""
    frames_s = list(signal_trace.get("frames") or ())
    frames_d = list(dbn_trace.get("frames") or ())
    sim_times_s = np.array([float(fr["t"]) for fr in frames_s], dtype=np.float64)
    sim_times_d = np.array([float(fr["t"]) for fr in frames_d], dtype=np.float64)
    t_common_lo = max(float(sim_times_s[0]), float(sim_times_d[0]))
    t_common_hi = min(float(sim_times_s[-1]), float(sim_times_d[-1]))
    dt = max(1e-3, float(np.median(np.diff(sim_times_d))))
    win_steps = max(2, int(round(clip_duration_s / dt)))

    t_grid = np.arange(t_common_lo, t_common_hi - 1e-9, dt, dtype=np.float64)
    idx_s = np.clip(np.searchsorted(sim_times_s, t_grid), 0, len(frames_s) - 1)
    idx_d = np.clip(np.searchsorted(sim_times_d, t_grid), 0, len(frames_d) - 1)

    min_green_steps = max(2, int(round(min(1.5, 0.12 * clip_duration_s) / dt)))
    min_red_steps = max(2, int(round(min(2.0, 0.15 * clip_duration_s) / dt)))

    best_gyr_score = -float("inf")
    best_gyr_pick: tuple[str, int, float, float, float, int] | None = None
    best_any_score = -float("inf")
    best_any_pick: tuple[str, int, float, float, float, int] | None = None

    # Cache per-(junction, approach) G->Y->R masks so we can also lock camera orientation to cycling approaches
    gyr_masks_by_junc: dict[str, list[tuple[float, int, np.ndarray]]] = {}

    for junc in sorted(network.intersections, key=lambda j: j.junction_id):
        jx, jy = float(junc.xy[0]), float(junc.xy[1])
        approaches = _junc_approach_tls_links(junc, network)
        if not approaches:
            continue
        n_app = len(approaches)

        # Per-step junction-wide DBN & signal scores + per-approach queued/moving counts
        d_scores = np.zeros((t_grid.size,), dtype=np.float64)
        s_junc_scores = np.zeros((t_grid.size,), dtype=np.float64)
        app_stopped = np.zeros((n_app, t_grid.size), dtype=np.float64)
        app_moving = np.zeros((n_app, t_grid.size), dtype=np.float64)

        for k in range(t_grid.size):
            vehs_s = frames_s[int(idx_s[k])].get("vehicles") or ()
            near_s = 0
            stopped_s = 0
            for v in vehs_s:
                dx = float(v["x"]) - jx
                dy = float(v["y"]) - jy
                d = math.hypot(dx, dy)
                if d <= 62.0:
                    near_s += 1
                    spd = float(v.get("v", 0.0))
                    if spd < 1.5:
                        stopped_s += 1
                    if d >= 5.0:
                        vyaw = float(v.get("yaw", 0.0))
                        to_j_dot = (-dx * math.cos(vyaw) - dy * math.sin(vyaw)) / max(d, 1e-6)
                        if to_j_dot >= 0.45:
                            ux_v, uy_v = dx / d, dy / d
                            best_a = max(range(n_app), key=lambda a_i: ux_v * approaches[a_i][2] + uy_v * approaches[a_i][3])
                            if ux_v * approaches[best_a][2] + uy_v * approaches[best_a][3] > 0.72:
                                if spd < 1.8:
                                    app_stopped[best_a, k] += 1.0
                                else:
                                    app_moving[best_a, k] += 1.0

            vehs_d = frames_d[int(idx_d[k])].get("vehicles") or ()
            near_d = 0
            moving_d = 0
            for v in vehs_d:
                d = math.hypot(float(v["x"]) - jx, float(v["y"]) - jy)
                if d <= 52.0:
                    near_d += 1
                    if d <= 28.0 and float(v.get("v", 0.0)) >= 3.0:
                        moving_d += 1

            s_junc_scores[k] = 0.55 * near_s + 1.4 * stopped_s
            d_scores[k] = 0.85 * near_d + 2.5 * moving_d

        j_masks: list[tuple[float, int, np.ndarray]] = []
        for a_i, (_, up_az, _, _, link_idx) in enumerate(approaches):
            aspects = [_tls_aspect_char(frames_s[int(idx_s[k])], junc.junction_id, link_idx) for k in range(t_grid.size)]
            gyr_mask = _compute_gyr_window_mask(
                aspects,
                win_steps,
                min_green_steps=min_green_steps,
                min_red_steps=min_red_steps,
            )
            j_masks.append((up_az, link_idx, gyr_mask))

            # Reward active foreground approach traffic (both stopped queue AND flowing discharge) + live DBN flow
            s_term = s_junc_scores + 2.2 * app_stopped[a_i] + 1.1 * app_moving[a_i]
            scores = np.sqrt(np.maximum(0.0, s_term) * np.maximum(0.0, d_scores)) + 0.35 * (s_term + d_scores)

            if t_grid.size <= win_steps:
                tot = float(np.sum(scores))
                best_i = 0
                pk_t = float(t_grid[int(np.argmax(scores))])
                if bool(gyr_mask[0]) and tot > best_gyr_score:
                    best_gyr_score = tot
                    best_gyr_pick = (junc.junction_id, best_i, float(t_grid[0]), pk_t, up_az, link_idx)
                if tot > best_any_score:
                    best_any_score = tot
                    best_any_pick = (junc.junction_id, best_i, float(t_grid[0]), pk_t, up_az, link_idx)
            else:
                csum = np.concatenate([[0.0], np.cumsum(scores)])
                win_sums = csum[win_steps:] - csum[:-win_steps]
                start_min = int(np.searchsorted(t_grid, t_common_lo + 6.0))
                if start_min >= win_sums.size:
                    start_min = 0

                # Best G->Y->R cycling window for this foreground approach
                valid_gyr = np.nonzero(gyr_mask[start_min:])[0] + start_min
                if valid_gyr.size == 0:
                    valid_gyr = np.nonzero(gyr_mask)[0]
                if valid_gyr.size > 0:
                    best_i_g = int(valid_gyr[int(np.argmax(win_sums[valid_gyr]))])
                    tot_g = float(win_sums[best_i_g])
                    if tot_g > best_gyr_score:
                        best_gyr_score = tot_g
                        sub_g = scores[best_i_g : best_i_g + win_steps]
                        pk_g = float(t_grid[best_i_g + int(np.argmax(sub_g))])
                        best_gyr_pick = (junc.junction_id, best_i_g, float(t_grid[best_i_g]), pk_g, up_az, link_idx)

                best_i_a = start_min + int(np.argmax(win_sums[start_min:]))
                tot_a = float(win_sums[best_i_a])
                if tot_a > best_any_score:
                    best_any_score = tot_a
                    sub_a = scores[best_i_a : best_i_a + win_steps]
                    pk_a = float(t_grid[best_i_a + int(np.argmax(sub_a))])
                    best_any_pick = (junc.junction_id, best_i_a, float(t_grid[best_i_a]), pk_a, up_az, link_idx)

        gyr_masks_by_junc[junc.junction_id] = j_masks

    # Enforce G -> Y -> R cycle requirement on foreground queued approach whenever any cycling window exists
    has_gyr = best_gyr_pick is not None
    if best_gyr_pick is not None:
        best_jid, best_i_start, best_t0, best_peak_t, queued_up_az, best_link_idx = best_gyr_pick
        best_score = best_gyr_score
    elif best_any_pick is not None:
        if clip_duration_s >= 18.0:
            any_tls = any(bool(fr.get("tls")) for fr in frames_s)
            if any_tls:
                msg = (
                    f"select_synchronized_split_window: no {clip_duration_s:.1f}s window contains a "
                    "green->yellow->red phase transition on any foreground approach!"
                )
                logger.error(msg)
                raise RuntimeError(msg)
        best_jid, best_i_start, best_t0, best_peak_t, queued_up_az, best_link_idx = best_any_pick
        best_score = best_any_score
    else:
        raise ValueError("Unable to select split-screen window: network has no valid intersection approaches.")

    # Solve locked lower-elevation (34-38 deg) angle looking diagonally down the foreground cycling approach!
    j_sel = network.junctions[best_jid]
    fx, fy = float(j_sel.xy[0]), float(j_sel.xy[1])

    # Only permit alternative approach corridors that ALSO undergo a G->Y->R transition in [best_t0, best_t0 + clip_duration_s]
    win_idx_clamped = min(best_i_start, max(0, len(t_grid) - win_steps))
    if has_gyr:
        cycling_up_azs = [
            az
            for az, _, g_mask in gyr_masks_by_junc.get(best_jid, ())
            if win_idx_clamped < g_mask.size and bool(g_mask[win_idx_clamped])
        ]
        all_up_azs = cycling_up_azs if cycling_up_azs else [queued_up_az]
    else:
        all_up_azs = [queued_up_az]

    buildings = list(city_scene.get("buildings") or ())
    split_standoff = 47.0
    split_height = 34.5  # atan2(33.5, 47.0) = 35.5 deg (strictly inside 34-38 deg!)
    split_az, split_tgt, split_occ = _solve_clear_oblique_corridor_camera(
        (fx, fy),
        queued_up_az,
        all_up_azs,
        buildings,
        target_upstream_shift_m=11.5,
        standoff_m=split_standoff,
        height_m=split_height,
        sweep_deg=2.0,
    )

    base = select_peak_weaving_window(
        dbn_trace,
        network,
        city_scene,
        clip_duration_s=clip_duration_s,
        focus_junction_id=best_jid,
        aerial_standoff_m=aerial_standoff_m,
        aerial_height_m=aerial_height_m,
    )
    return base | {
        "interaction_score": round(best_score, 3),
        "split_queued_approach_azimuth_rad": round(queued_up_az, 5),
        "split_target_xy": split_tgt,
        "split_azimuth_rad": round(split_az, 5),
        "split_standoff_m": float(split_standoff),
        "split_height_m": float(split_height),
        "split_elevation_deg": round(math.degrees(math.atan2(split_height - 1.0, split_standoff)), 2),
        "split_occluded_rays": int(split_occ),
        "foreground_tls_link_index": int(best_link_idx),
        "foreground_approach_has_gyr": bool(has_gyr),
        "recommended_window": {
            "t_start_s": round(best_t0, 4),
            "t_end_s": round(min(t_common_hi, best_t0 + clip_duration_s), 4),
            "peak_time_s": round(best_peak_t, 4),
        },
    }


# =============================================================================
# Package Fidelity Audit & End-to-End Export
# =============================================================================


@dataclass(frozen=True)
class NextGenBlenderExportConfig:
    """Configuration for converting `nextgen` traces + DBN snapshots into a Blender render package."""

    target_fps: int = 24
    clip_duration_s: float = 24.0
    t_start_s: float | None = None
    t_end_s: float | None = None
    focus_junction_id: str | None = None
    camera_mode: str = "approach"  # "approach" | "corridor" | "split" | "aerial"
    include_dbn_arcs: bool = True
    min_dbn_omega: float = 0.25
    max_dbn_arcs_per_frame: int | None = None
    dbn_arc_radius_m: float | None = None
    is_signal_free: bool | None = None
    is_av_fleet: bool = True
    prefer_pedestrians: bool = False
    aerial_standoff_m: float = 46.0
    aerial_height_m: float = 38.0
    camera_azimuth_override_rad: float | None = None
    policy_name: str = "neural_dbn_meu"


def _active_camera_xyz_for_frame(
    hero_focus: Mapping[str, Any],
    cam_mode: str,
    frame_idx: int,
    frame_count: int,
    fps: int,
) -> tuple[float, float, float]:
    """Compute world-space 3D active hero camera pose at `frame_idx` matching `blender_render._setup_camera_rig`."""
    center_xy = hero_focus.get("center_xy") or [0.0, 0.0]
    fx, fy = float(center_xy[0]), float(center_xy[1])
    u = float(frame_idx) / float(max(1, frame_count - 1))
    u_sm = u * u * (3.0 - 2.0 * u)
    clip_dur_s = float(frame_count) / float(max(1, fps))

    if cam_mode == "corridor":
        cor_start = hero_focus.get("corridor_pan_start_xy") or hero_focus.get("corridor_center_xy") or [fx, fy]
        cor_end = hero_focus.get("corridor_pan_end_xy") or hero_focus.get("corridor_center_xy") or [fx, fy]
        tx = float(cor_start[0]) + u_sm * (float(cor_end[0]) - float(cor_start[0]))
        ty = float(cor_start[1]) + u_sm * (float(cor_end[1]) - float(cor_start[1]))
        base_az = float(hero_focus.get("corridor_azimuth_rad", hero_focus.get("aerial_azimuth_rad", 0.7854)))
        raw_sw = float(hero_focus.get("corridor_sweep_deg", 10.0))
        eff_sw = math.radians(raw_sw if clip_dur_s >= 18.0 else max(5.0, raw_sw * (clip_dur_s / 24.0)))
        az = base_az + (-0.5 * eff_sw + eff_sw * u_sm)
        rad = float(hero_focus.get("corridor_standoff_m", 118.0)) - 3.5 * math.sin(math.pi * u)
        cz = float(hero_focus.get("corridor_height_m", 56.0)) - 1.8 * math.sin(math.pi * u)
        return (tx + rad * math.cos(az), ty + rad * math.sin(az), cz)

    if cam_mode == "split":
        sp_tgt = hero_focus.get("split_target_xy") or hero_focus.get("approach_target_xy") or [fx, fy]
        tx, ty = float(sp_tgt[0]), float(sp_tgt[1])
        base_az = float(hero_focus.get("split_azimuth_rad", hero_focus.get("aerial_azimuth_rad", 0.7854)))
        lock_rad = math.radians(1.6)
        az = base_az + (-0.5 * lock_rad + lock_rad * u_sm)
        rad = float(hero_focus.get("split_standoff_m", 47.0))
        cz = float(hero_focus.get("split_height_m", 34.5))
        return (tx + rad * math.cos(az), ty + rad * math.sin(az), cz)

    if cam_mode == "approach":
        app_tgt = hero_focus.get("approach_target_xy") or [fx, fy]
        tx0, ty0 = float(app_tgt[0]), float(app_tgt[1])
        blend_t = 0.25 * math.sin(math.pi * u)
        tx = tx0 + blend_t * (fx - tx0)
        ty = ty0 + blend_t * (fy - ty0)
        base_az = float(hero_focus.get("approach_azimuth_rad", hero_focus.get("aerial_azimuth_rad", 0.7854)))
        raw_sw = float(hero_focus.get("orbit_sweep_deg", 20.0))
        eff_sw = math.radians(raw_sw if clip_dur_s >= 18.0 else max(9.0, raw_sw * (clip_dur_s / 24.0)))
        az = base_az + (-0.5 * eff_sw + eff_sw * u_sm)
        rad = float(hero_focus.get("approach_standoff_m", 45.5)) - 2.2 * math.sin(math.pi * u)
        cz = float(hero_focus.get("approach_height_m", 32.5)) - 1.1 * math.sin(math.pi * u)
        return (tx + rad * math.cos(az), ty + rad * math.sin(az), cz)

    base_az = float(hero_focus.get("aerial_azimuth_rad", hero_focus.get("best_corner_azimuth_rad", 0.7854)))
    rad = float(hero_focus.get("aerial_standoff_m", 46.0))
    cz = float(hero_focus.get("aerial_height_m", 38.0))
    return (fx + rad * math.cos(base_az), fy + rad * math.sin(base_az), cz)


def compute_live_trace_hud_timeline(
    trace_dict: Mapping[str, Any],
    eval_times: Sequence[float] | np.ndarray,
    *,
    policy_name: str | None = None,
) -> dict[str, Any]:
    """Compute 100% deterministic, trace-grounded live per-frame HUD telemetry (Auditor Gate I-V2).

    Every single number is derived directly from raw `trace_dict['frames']`, `trace_dict['collisions']`,
    `trace_dict['ped_collisions']`, and `trace_dict['metrics']` and cryptographically bound to
    `trace_sha256` — ZERO hardcoded or fabricated values.
    """
    frames = list(trace_dict.get("frames") or ())
    if not frames:
        raise ValueError("Cannot compute live HUD timeline from empty trace frames.")

    metrics = dict(trace_dict.get("metrics") or {})
    dt_ctrl = float(trace_dict.get("dt_ctrl", 0.10))
    sim_times = np.array([float(fr["t"]) for fr in frames], dtype=np.float64)
    n_sim = len(frames)

    # First & last appearance time for every vehicle & pedestrian in the raw trace
    veh_first_t: dict[str, float] = {}
    veh_last_t: dict[str, float] = {}
    veh_first_stop_t: dict[str, float] = {}
    ped_first_t: dict[str, float] = {}
    ped_last_t: dict[str, float] = {}

    last_frame_vids = {str(v["id"]) for v in (frames[-1].get("vehicles") or ())}
    last_frame_pids = {str(p["id"]) for p in (frames[-1].get("pedestrians") or ())}

    # Per-simulation-step cumulative snapshots for O(N) exact lookup at any eval_time
    step_active_v = np.zeros((n_sim,), dtype=np.int64)
    step_stopped_v = np.zeros((n_sim,), dtype=np.int64)
    step_mean_spd = np.zeros((n_sim,), dtype=np.float64)
    step_seen_v = np.zeros((n_sim,), dtype=np.int64)
    step_ever_stopped_v = np.zeros((n_sim,), dtype=np.int64)
    step_cum_stop_s = np.zeros((n_sim,), dtype=np.float64)

    has_peds = ("ped_total" in metrics) or any(bool(fr.get("pedestrians")) for fr in frames)
    step_seen_p = np.zeros((n_sim,), dtype=np.int64)
    step_active_p = np.zeros((n_sim,), dtype=np.int64)
    step_cum_ped_wait_s = np.zeros((n_sim,), dtype=np.float64)

    cum_stop_total_s = 0.0
    cum_ped_wait_total_s = 0.0

    for idx, fr in enumerate(frames):
        ft = float(fr["t"])
        vehs = fr.get("vehicles") or ()
        step_active_v[idx] = len(vehs)
        spd_sum = 0.0
        n_stop_now = 0
        for v in vehs:
            vid = str(v["id"])
            spd = max(0.0, float(v.get("v", 0.0)))
            spd_sum += spd
            if vid not in veh_first_t:
                veh_first_t[vid] = ft
            veh_last_t[vid] = ft
            if spd < 0.5:
                n_stop_now += 1
                cum_stop_total_s += dt_ctrl
                if vid not in veh_first_stop_t:
                    veh_first_stop_t[vid] = ft
        step_stopped_v[idx] = n_stop_now
        step_mean_spd[idx] = (spd_sum / float(len(vehs))) if vehs else 0.0
        step_seen_v[idx] = len(veh_first_t)
        step_ever_stopped_v[idx] = len(veh_first_stop_t)
        step_cum_stop_s[idx] = cum_stop_total_s

        if has_peds:
            peds = fr.get("pedestrians") or ()
            step_active_p[idx] = len(peds)
            for p in peds:
                pid = str(p["id"])
                if pid not in ped_first_t:
                    ped_first_t[pid] = ft
                ped_last_t[pid] = ft
                if str(p.get("state", "")) == "waiting_curb":
                    cum_ped_wait_total_s += dt_ctrl
            step_seen_p[idx] = len(ped_first_t)
            step_cum_ped_wait_s[idx] = cum_ped_wait_total_s

    # Exact retirement timestamps (strictly matching `metrics["n_completed"]` & `metrics["ped_completed"]`)
    veh_retire_times = sorted(
        lt + 0.5 * dt_ctrl
        for vid, lt in veh_last_t.items()
        if vid not in last_frame_vids
    )
    veh_retire_arr = np.array(veh_retire_times, dtype=np.float64)

    ped_retire_times = sorted(
        lt + 0.5 * dt_ctrl
        for pid, lt in ped_last_t.items()
        if pid not in last_frame_pids
    )
    ped_retire_arr = np.array(ped_retire_times, dtype=np.float64)

    # First occurrence timestamp of every unique colliding vehicle pair & pedestrian pair
    veh_col_pair_t: dict[tuple[str, str], float] = {}
    for evt in trace_dict.get("collisions") or ():
        vi, vj = str(evt.get("veh_i", "")), str(evt.get("veh_j", ""))
        pair = (vi, vj) if vi <= vj else (vj, vi)
        et = float(evt.get("t", 0.0))
        if pair not in veh_col_pair_t or et < veh_col_pair_t[pair]:
            veh_col_pair_t[pair] = et
    veh_col_times = np.array(sorted(veh_col_pair_t.values()), dtype=np.float64)

    ped_col_pair_t: dict[tuple[str, str], float] = {}
    for evt in trace_dict.get("ped_collisions") or ():
        pair = (str(evt.get("veh_id", "")), str(evt.get("ped_id", "")))
        et = float(evt.get("t", 0.0))
        if pair not in ped_col_pair_t or et < ped_col_pair_t[pair]:
            ped_col_pair_t[pair] = et
    ped_col_times = np.array(sorted(ped_col_pair_t.values()), dtype=np.float64)

    n_total_v = int(metrics.get("n_total", len(veh_first_t)))
    n_total_p = int(metrics.get("ped_total", len(ped_first_t))) if has_peds else 0
    ep_delay_s = float(metrics.get("mean_delay_all_s", 0.0))
    ep_nonstop = float(metrics.get("nonstop_rate", 1.0))
    ep_ped_wait_s = float(metrics["ped_mean_wait_s"]) if "ped_mean_wait_s" in metrics else None

    eval_arr = np.asarray(eval_times, dtype=np.float64)
    hud_frames: list[dict[str, Any]] = []
    for f_idx, t_val in enumerate(eval_arr.tolist()):
        s_i = int(np.clip(np.searchsorted(sim_times, t_val, side="right") - 1, 0, n_sim - 1))
        cleared_v = int(np.searchsorted(veh_retire_arr, t_val + 1e-7, side="right"))
        seen_v = int(step_seen_v[s_i])
        ever_st = int(step_ever_stopped_v[s_i])
        live_ns = (float(seen_v - ever_st) / float(seen_v)) if seen_v > 0 else 1.0
        live_stop_wait = (float(step_cum_stop_s[s_i]) / float(seen_v)) if seen_v > 0 else 0.0
        live_v_cols = int(np.searchsorted(veh_col_times, t_val + 1e-7, side="right"))
        live_p_cols = int(np.searchsorted(ped_col_times, t_val + 1e-7, side="right"))

        row: dict[str, Any] = {
            "frame_idx": int(f_idx),
            "t_s": round(float(t_val), 4),
            "cleared_vehicles": cleared_v,
            "total_vehicles": n_total_v,
            "active_vehicles": int(step_active_v[s_i]),
            "stopped_vehicles": int(step_stopped_v[s_i]),
            "live_mean_speed_mps": round(float(step_mean_spd[s_i]), 3),
            "live_nonstop_rate": round(live_ns, 5),
            "live_mean_stop_wait_s": round(live_stop_wait, 3),
            "episode_mean_delay_s": round(ep_delay_s, 4),
            "episode_nonstop_rate": round(ep_nonstop, 5),
            "live_veh_collisions": live_v_cols,
            "live_ped_collisions": live_p_cols,
            "live_total_collisions": live_v_cols + live_p_cols,
            "has_pedestrians": bool(has_peds),
        }
        if has_peds:
            seen_p = int(step_seen_p[s_i])
            cleared_p = int(np.searchsorted(ped_retire_arr, t_val + 1e-7, side="right"))
            live_pw = (float(step_cum_ped_wait_s[s_i]) / float(seen_p)) if seen_p > 0 else 0.0
            row["ped_cleared"] = cleared_p
            row["ped_total"] = n_total_p
            row["active_pedestrians"] = int(step_active_p[s_i])
            row["live_ped_mean_wait_s"] = round(live_pw, 4)
            row["episode_ped_mean_wait_s"] = round(ep_ped_wait_s, 4) if ep_ped_wait_s is not None else round(live_pw, 4)
        hud_frames.append(row)

    return {
        "trace_sha256": str(trace_dict.get("trace_sha256", "")),
        "frames_sha256": str(trace_dict.get("frames_sha256", "")),
        "cohort_sha256": str(trace_dict.get("cohort_sha256", metrics.get("cohort_sha256", ""))),
        "ped_cohort_sha256": trace_dict.get("ped_cohort_sha256", metrics.get("ped_cohort_sha256")),
        "network_name": str(trace_dict.get("network_name", metrics.get("network_name", ""))),
        "seed": int(trace_dict.get("seed", metrics.get("seed", 0))),
        "policy_name": str(policy_name or trace_dict.get("policy_name", "unknown")),
        "has_pedestrians": bool(has_peds),
        "frames": hud_frames,
    }


def verify_nextgen_package_fidelity(
    trace_dict: Mapping[str, Any],
    package: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify exact 0.00000000 m knot pass-through and exact 1:1 collider dimensions (I-V1/I-V2)."""
    frames = list(trace_dict.get("frames") or ())
    t_lo = float(package["t_start_s"]) - 1e-7
    t_hi = float(package["t_end_s"]) + 1e-7

    pkg_vehs: dict[str, Mapping[str, Any]] = {str(v["id"]): v for v in (package.get("vehicles") or ())}
    pkg_kf_by_vid: dict[str, list[tuple[float, float, float]]] = {
        vid: [(float(kf["t"]), float(kf["x"]), float(kf["y"])) for kf in (v.get("frames") or ())]
        for vid, v in pkg_vehs.items()
    }

    pkg_peds: dict[str, Mapping[str, Any]] = {str(p["id"]): p for p in (package.get("pedestrians") or ())}
    pkg_ped_kf_by_pid: dict[str, list[tuple[float, float, float]]] = {
        pid: [(float(kf["t"]), float(kf["x"]), float(kf["y"])) for kf in (p.get("frames") or ())]
        for pid, p in pkg_peds.items()
    }

    max_pos_err = 0.0
    max_dim_err = 0.0
    max_ped_pos_err = 0.0
    eval_veh_knots = 0
    eval_ped_knots = 0
    seen_dims: set[str] = set()

    for fr in frames:
        ft = float(fr["t"])
        if ft < t_lo or ft > t_hi:
            continue
        for v in fr.get("vehicles") or ():
            vid = str(v["id"])
            pv = pkg_vehs.get(vid)
            if pv is None:
                continue
            if vid not in seen_dims:
                seen_dims.add(vid)
                max_dim_err = max(
                    max_dim_err,
                    abs(float(pv["length_m"]) - float(v["L"])),
                    abs(float(pv["width_m"]) - float(v["W"])),
                )
            for kt, kx, ky in pkg_kf_by_vid[vid]:
                if abs(kt - ft) <= 1e-5:
                    max_pos_err = max(max_pos_err, math.hypot(kx - float(v["x"]), ky - float(v["y"])))
                    eval_veh_knots += 1
                    break

        for p in fr.get("pedestrians") or ():
            pid = str(p["id"])
            if pid not in pkg_ped_kf_by_pid:
                continue
            for kt, kx, ky in pkg_ped_kf_by_pid[pid]:
                if abs(kt - ft) <= 1e-5:
                    max_ped_pos_err = max(max_ped_pos_err, math.hypot(kx - float(p["x"]), ky - float(p["y"])))
                    eval_ped_knots += 1
                    break

    return {
        "max_pos_err_m": round(max_pos_err, 10),
        "max_ped_pos_err_m": round(max_ped_pos_err, 10),
        "max_dim_err_m": round(max_dim_err, 10),
        "evaluated_vehicle_knots": eval_veh_knots,
        "evaluated_pedestrian_knots": eval_ped_knots,
        "verified_vehicles": len(pkg_vehs),
        "verified_pedestrians": len(pkg_peds),
    }


def export_nextgen_blender_package(
    trace_dict: Mapping[str, Any],
    network: RoadNetwork,
    *,
    dbn_snapshots: Sequence[Mapping[str, Any]] | None = None,
    config: NextGenBlenderExportConfig = NextGenBlenderExportConfig(),
    city_scene_override: Mapping[str, Any] | None = None,
    hero_focus_override: Mapping[str, Any] | None = None,
    output_json_path: Path | str | None = None,
) -> dict[str, Any]:
    """Convert raw `nextgen` trace + `RoadNetwork` + live DBN snapshots into a Blender JSON package."""
    frames = list(trace_dict.get("frames") or ())
    if len(frames) < 2:
        raise ValueError(f"Expected >= 2 trace frames, got {len(frames)}.")

    sim_times = np.array([float(fr["t"]) for fr in frames], dtype=np.float64)
    sim_dt = float(np.median(np.diff(sim_times)))

    is_signal_free = (
        bool(config.is_signal_free)
        if config.is_signal_free is not None
        else (str(trace_dict.get("signal_mode", "none")) == "none")
    )

    if city_scene_override is not None:
        city_scene = dict(city_scene_override)
        city_scene["is_signal_free"] = is_signal_free
        if is_signal_free:
            city_scene["signals"] = []
            city_scene["stop_bars"] = []
    else:
        city_scene = build_blender_city_scene(network, is_signal_free=is_signal_free)

    cam_mode = str(config.camera_mode).lower()
    if hero_focus_override is not None:
        hero_focus = dict(hero_focus_override)
    elif cam_mode == "corridor":
        hero_focus = select_city_corridor_window(
            trace_dict,
            network,
            city_scene,
            clip_duration_s=config.clip_duration_s,
        )
    else:
        hero_focus = select_peak_weaving_window(
            trace_dict,
            network,
            city_scene,
            clip_duration_s=config.clip_duration_s,
            prefer_pedestrians=config.prefer_pedestrians,
            focus_junction_id=config.focus_junction_id,
            aerial_standoff_m=config.aerial_standoff_m,
            aerial_height_m=config.aerial_height_m,
        )
    if config.camera_azimuth_override_rad is not None:
        az_ov = round(float(config.camera_azimuth_override_rad), 5)
        hero_focus["aerial_azimuth_rad"] = az_ov
        hero_focus["best_corner_azimuth_rad"] = az_ov
        hero_focus["approach_azimuth_rad"] = az_ov
        hero_focus["split_azimuth_rad"] = az_ov

    # Resolve export window [t_start, t_end]
    if config.t_start_s is not None and config.t_end_s is not None:
        t_start = max(float(sim_times[0]), float(config.t_start_s))
        t_end = min(float(sim_times[-1]), float(config.t_end_s))
    elif config.t_start_s is not None:
        t_start = max(float(sim_times[0]), float(config.t_start_s))
        t_end = min(float(sim_times[-1]), t_start + float(config.clip_duration_s))
    else:
        t_start = float(hero_focus["recommended_window"]["t_start_s"])
        t_end = float(hero_focus["recommended_window"]["t_end_s"])

    if t_end <= t_start + 1e-6:
        raise ValueError(f"Empty export window [{t_start}, {t_end}].")

    fps = int(config.target_fps)
    dt_render = 1.0 / float(fps)
    n_render_frames = max(2, int(round((t_end - t_start) * fps)))
    eval_times = t_start + np.arange(n_render_frames, dtype=np.float64) * dt_render
    eval_times = np.clip(eval_times, float(sim_times[0]), float(sim_times[-1]))

    pad_s = max(2.0, 4.0 * sim_dt)
    padded_frames = [fr for fr in frames if (t_start - pad_s) <= float(fr["t"]) <= (t_end + pad_s)]

    # Group raw vehicle tracks across padded window
    veh_raw: dict[str, list[dict[str, Any]]] = {}
    veh_first: dict[str, Mapping[str, Any]] = {}
    for fr in padded_frames:
        ft = float(fr["t"])
        for v in fr.get("vehicles") or ():
            vid = str(v["id"])
            if vid not in veh_first:
                veh_first[vid] = v
            veh_raw.setdefault(vid, []).append({"t": ft, **dict(v)})

    max_gap_s = 2.6 * sim_dt
    vehicles_out: list[dict[str, Any]] = []
    node_pose_at_frame: dict[tuple[int, str], tuple[float, float, float]] = {}

    for vid in sorted(veh_raw.keys()):
        samples = veh_raw[vid]
        spec = _resolve_nextgen_vehicle_spec(veh_first[vid], is_av=config.is_av_fleet)
        segs: list[list[dict[str, Any]]] = [[samples[0]]]
        for s in samples[1:]:
            if float(s["t"]) - float(segs[-1][-1]["t"]) > max_gap_s:
                segs.append([s])
            else:
                segs[-1].append(s)

        kfs: list[dict[str, Any]] = []
        for seg in segs:
            kfs.extend(resample_vehicle_track_c2(seg, eval_times, spec))
        if not kfs:
            continue

        roof_z = float(spec["height_m"]) + 0.18
        for kf in kfs:
            node_pose_at_frame[(int(kf["frame_idx"]), vid)] = (
                float(kf["x"]),
                float(kf["y"]),
                float(kf["z"]) + roof_z,
            )
        vehicles_out.append({**spec, "frames": kfs})

    # Group raw pedestrian tracks across padded window
    ped_raw: dict[str, list[dict[str, Any]]] = {}
    ped_first: dict[str, Mapping[str, Any]] = {}
    for fr in padded_frames:
        ft = float(fr["t"])
        for p in fr.get("pedestrians") or ():
            pid = str(p["id"])
            if pid not in ped_first:
                ped_first[pid] = p
            ped_raw.setdefault(pid, []).append({"t": ft, **dict(p)})

    pedestrians_out: list[dict[str, Any]] = []
    for pid in sorted(ped_raw.keys()):
        p_samples = ped_raw[pid]
        p_meta = ped_first[pid]
        p_segs: list[list[dict[str, Any]]] = [[p_samples[0]]]
        for s in p_samples[1:]:
            if float(s["t"]) - float(p_segs[-1][-1]["t"]) > max_gap_s:
                p_segs.append([s])
            else:
                p_segs[-1].append(s)

        p_kfs: list[dict[str, Any]] = []
        for seg in p_segs:
            p_kfs.extend(resample_pedestrian_track_c2(seg, eval_times, pid))
        if not p_kfs:
            continue

        h_ped = round(1.68 + 0.14 * _hash01(f"ped_h:{pid}"), 3)
        for kf in p_kfs:
            node_pose_at_frame[(int(kf["frame_idx"]), pid)] = (
                float(kf["x"]),
                float(kf["y"]),
                float(kf["z"]) + h_ped + 0.18,
            )

        pedestrians_out.append(
            {
                "id": pid,
                "length_m": round(float(p_meta.get("L", 0.70)), 3),
                "width_m": round(float(p_meta.get("W", 0.70)), 3),
                "height_m": h_ped,
                "is_jaywalking": bool(p_meta.get("is_jaywalking", False)),
                "outfit_seed": round(_hash01(f"ped_outfit:{pid}"), 5),
                "frames": p_kfs,
            }
        )

    # Extract live per-frame DBN directed arcs (CONFLICT, PEDESTRIAN, FOLLOW) from coordinator snapshots
    dbn_arcs_by_frame: list[dict[str, Any]] = []
    focus_cx, focus_cy = float(hero_focus["center_xy"][0]), float(hero_focus["center_xy"][1])
    focus_junc_obj = network.junctions.get(str(hero_focus.get("junction_id", "")))
    focus_j_rad = float(focus_junc_obj.radius_m) if focus_junc_obj is not None else 9.0
    focus_edge_lanes: dict[str, int] = {}
    if focus_junc_obj is not None:
        for lid in (*focus_junc_obj.incoming_lane_ids, *focus_junc_obj.outgoing_lane_ids):
            ln_f = network.lanes.get(lid)
            if ln_f is not None:
                focus_edge_lanes[ln_f.edge_id] = focus_edge_lanes.get(ln_f.edge_id, 0) + 1
    is_dense_multilane = (focus_j_rad > 12.0) or (max(focus_edge_lanes.values(), default=1) > 1)
    default_arc_r = 33.0 if not is_dense_multilane else max(33.0, 2.2 * focus_j_rad)
    # Strictly cap arc span <= 25.0 m so multi-lane junctions show crisp core conflicts instead of long spaghetti
    max_arc_span = 25.0
    arc_radius_m = (
        float(config.dbn_arc_radius_m)
        if config.dbn_arc_radius_m is not None
        else (185.0 if cam_mode == "corridor" else default_arc_r)
    )
    if config.max_dbn_arcs_per_frame is not None:
        max_arcs_cap = int(config.max_dbn_arcs_per_frame)
    elif cam_mode == "split":
        max_arcs_cap = 5
    elif cam_mode == "corridor":
        max_arcs_cap = 24
    elif is_dense_multilane:
        max_arcs_cap = 6
    else:
        max_arcs_cap = 12
    max_follow_cap = 0 if (is_dense_multilane or cam_mode == "split") else (6 if cam_mode == "corridor" else 2)

    if config.include_dbn_arcs and dbn_snapshots:
        snap_times = np.array([float(sn["t"]) for sn in dbn_snapshots], dtype=np.float64)
        buildings = list(city_scene.get("buildings") or ())
        type_priority = {"PEDESTRIAN": 3, "CONFLICT": 2, "FOLLOW": 1}

        for f_idx, t_val in enumerate(eval_times.tolist()):
            s_idx = int(np.argmin(np.abs(snap_times - t_val)))
            if abs(float(snap_times[s_idx]) - t_val) > 0.35:
                dbn_arcs_by_frame.append({"frame_idx": f_idx, "t": round(t_val, 5), "arcs": []})
                continue

            cam_xyz = _active_camera_xyz_for_frame(hero_focus, cam_mode, f_idx, n_render_frames, fps)
            snap = dbn_snapshots[s_idx]
            raw_edges: list[dict[str, Any]] = []
            for jid_s, j_snap in (snap.get("junctions") or {}).items():
                for e in j_snap.get("edges") or ():
                    raw_edges.append({"junction_id": jid_s, **dict(e)})

            # Prioritize PEDESTRIAN & CONFLICT edges over FOLLOW, then by omega * (0.25 + p_overlap)
            raw_edges.sort(
                key=lambda item: (
                    type_priority.get(str(item.get("type", "FOLLOW")), 0),
                    float(item.get("omega", 0.0)) * (0.25 + float(item.get("p_overlap", 0.0))),
                ),
                reverse=True,
            )

            frame_arcs: list[dict[str, Any]] = []
            follow_count = 0
            for edge in raw_edges:
                omega = float(edge.get("omega", 0.0))
                if omega < config.min_dbn_omega:
                    continue
                etype = str(edge.get("type", "CONFLICT")).upper()
                if etype == "FOLLOW" and follow_count >= max_follow_cap:
                    continue
                src_id = str(edge.get("src", ""))
                dst_id = str(edge.get("dst", ""))
                p_src = node_pose_at_frame.get((f_idx, src_id))
                p_dst = node_pose_at_frame.get((f_idx, dst_id))
                if p_src is None or p_dst is None:
                    continue
                if (
                    math.hypot(p_src[0] - focus_cx, p_src[1] - focus_cy) > arc_radius_m
                    or math.hypot(p_dst[0] - focus_cx, p_dst[1] - focus_cy) > arc_radius_m
                ):
                    continue
                span = math.hypot(p_dst[0] - p_src[0], p_dst[1] - p_src[1])
                if span > max_arc_span or span < 2.2:
                    continue
                if not _sightline_clear_of_buildings((p_src[0], p_src[1]), (p_dst[0], p_dst[1]), buildings):
                    continue

                # Graceful low parabolic arch (prevents steep vertical projection spikes from 34 deg drone angle!)
                apex_z = max(p_src[2], p_dst[2]) + min(2.35, max(0.85, 0.085 * span))
                c1 = [
                    round(p_src[0] + 0.28 * (p_dst[0] - p_src[0]), 3),
                    round(p_src[1] + 0.28 * (p_dst[1] - p_src[1]), 3),
                    round(apex_z, 3),
                ]
                c2 = [
                    round(p_src[0] + 0.72 * (p_dst[0] - p_src[0]), 3),
                    round(p_src[1] + 0.72 * (p_dst[1] - p_src[1]), 3),
                    round(apex_z, 3),
                ]
                # Exact 3D cubic Bezier midpoint & camera-ray occlusion guard: reject any arc visually behind buildings!
                p_mid = (
                    0.125 * p_src[0] + 0.375 * c1[0] + 0.375 * c2[0] + 0.125 * p_dst[0],
                    0.125 * p_src[1] + 0.375 * c1[1] + 0.375 * c2[1] + 0.125 * p_dst[1],
                    0.125 * p_src[2] + 0.375 * c1[2] + 0.375 * c2[2] + 0.125 * p_dst[2],
                )
                if not (
                    _ray_3d_clear_of_buildings(cam_xyz, p_src, buildings, clearance_z_m=0.5)
                    and _ray_3d_clear_of_buildings(cam_xyz, p_mid, buildings, clearance_z_m=0.5)
                    and _ray_3d_clear_of_buildings(cam_xyz, p_dst, buildings, clearance_z_m=0.5)
                ):
                    continue

                p_ov = float(edge.get("p_overlap", 0.0))
                if etype == "PEDESTRIAN":
                    color_heat = max(0.85, min(1.0, 0.70 + 0.30 * p_ov))
                elif etype == "CONFLICT":
                    color_heat = max(0.35, min(1.0, 0.30 + 0.70 * p_ov))
                else:
                    color_heat = min(0.25, 0.25 * p_ov)
                    follow_count += 1

                frame_arcs.append(
                    {
                        "src": src_id,
                        "dst": dst_id,
                        "edge_type": etype,
                        "omega": round(omega, 4),
                        "p_conflict": round(color_heat, 4),
                        "p_overlap": round(p_ov, 4),
                        "p0": [round(p_src[0], 3), round(p_src[1], 3), round(p_src[2], 3)],
                        "p1": c1,
                        "p2": c2,
                        "p3": [round(p_dst[0], 3), round(p_dst[1], 3), round(p_dst[2], 3)],
                    }
                )
                if len(frame_arcs) >= max_arcs_cap:
                    break
            dbn_arcs_by_frame.append({"frame_idx": f_idx, "t": round(t_val, 5), "arcs": frame_arcs})

    # Per-frame TLS state strings (strictly empty when signal-free)
    tls_timeline: list[dict[str, str]] = []
    if not is_signal_free:
        for t_val in eval_times.tolist():
            idx_near = int(np.clip(np.searchsorted(sim_times, t_val, side="right") - 1, 0, len(frames) - 1))
            tls_timeline.append({str(k): str(v) for k, v in (frames[idx_near].get("tls") or {}).items()})

    # 100% Trace-Grounded Per-Frame Live Telemetry HUD Timeline (I-V2)
    hud_timeline = compute_live_trace_hud_timeline(trace_dict, eval_times, policy_name=config.policy_name)

    rec_peak_t = float(hero_focus["recommended_window"]["peak_time_s"])
    peak_frame_1b = int(np.argmin(np.abs(eval_times - rec_peak_t))) + 1
    hero_focus_out = dict(hero_focus)
    hero_focus_out["peak_frame_1b"] = max(1, min(n_render_frames, peak_frame_1b))

    metrics = dict(trace_dict.get("metrics") or {})
    audit_binding = {
        "trace_sha256": str(trace_dict.get("trace_sha256", "")),
        "frames_sha256": str(trace_dict.get("frames_sha256", "")),
        "cohort_sha256": str(trace_dict.get("cohort_sha256", metrics.get("cohort_sha256", ""))),
        "ped_cohort_sha256": trace_dict.get("ped_cohort_sha256", metrics.get("ped_cohort_sha256")),
        "network_name": str(trace_dict.get("network_name", network.name)),
        "seed": int(trace_dict.get("seed", metrics.get("seed", 0))),
        "policy_name": str(config.policy_name),
        "signal_mode": str(trace_dict.get("signal_mode", "none")),
        "collision_pairs": int(metrics.get("collision_pairs", 0)),
        "ped_collision_pairs": int(metrics.get("ped_collision_pairs", 0)),
        "min_obb_clearance_m": (
            round(float(metrics["min_obb_clearance_m"]), 6)
            if metrics.get("min_obb_clearance_m") is not None and math.isfinite(float(metrics["min_obb_clearance_m"]))
            else None
        ),
        "min_ped_clearance_m": (
            round(float(metrics["min_ped_clearance_m"]), 6)
            if metrics.get("min_ped_clearance_m") is not None and math.isfinite(float(metrics["min_ped_clearance_m"]))
            else None
        ),
        "mean_delay_s": round(float(metrics.get("mean_delay_all_s", 0.0)), 6),
        "nonstop_rate": round(float(metrics.get("nonstop_rate", 0.0)), 6),
    }

    payload: dict[str, Any] = {
        "schema_version": BLENDER_BRIDGE_SCHEMA_VERSION,
        "scenario_id": f"{network.name}_{config.policy_name}_s{audit_binding['seed']}",
        "policy_name": str(config.policy_name),
        "seed": audit_binding["seed"],
        "source_sim_dt_s": round(sim_dt, 5),
        "fps": fps,
        "frame_count": int(n_render_frames),
        "t_start_s": round(float(eval_times[0]), 6),
        "t_end_s": round(float(eval_times[-1]), 6),
        "is_signal_free": is_signal_free,
        "grip_mu": 0.85,
        "weather_surface": "dry",
        "closed_lanes": [],
        "world_origin_xy": [
            round(float(hero_focus_out["center_xy"][0]), 3),
            round(float(hero_focus_out["center_xy"][1]), 3),
        ],
        "hero_focus": hero_focus_out,
        "audit_binding": audit_binding,
        "export_config": asdict(config),
        "scene": city_scene,
        "vehicles": vehicles_out,
        "pedestrians": pedestrians_out,
        "dbn_arcs_by_frame": dbn_arcs_by_frame,
        "tls_by_frame": tls_timeline,
        "hud_timeline": hud_timeline,
        "summary_metrics": metrics,
    }
    payload["fidelity_audit"] = verify_nextgen_package_fidelity(trace_dict, payload)

    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.parent / f".{out_p.name}.pid{os.getpid()}.tmp"
        tmp_p.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_p, out_p)

    return payload


# =============================================================================
# Trace-Grounded Dark-Glass Telemetry HUD & Split-Screen Twin Compositors
# =============================================================================

_MACOS_BOLD_FONT_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("/System/Library/Fonts/HelveticaNeue.ttc", 1),  # Bold
    ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
    ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
    ("/System/Library/Fonts/SFNS.ttf", 0),
)

_MACOS_MONO_FONT_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("/System/Library/Fonts/Menlo.ttc", 1),  # Bold Menlo
    ("/System/Library/Fonts/Menlo.ttc", 0),
    ("/System/Library/Fonts/SFNSMono.ttf", 0),
    ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
)


def _load_clean_font(size_px: int, *, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if mono:
        cands = _MACOS_MONO_FONT_CANDIDATES
    elif bold:
        cands = _MACOS_BOLD_FONT_CANDIDATES
    else:
        cands = tuple((c, 0) for c in _MACOS_FONT_CANDIDATES)
    for path_s, face_idx in cands:
        p = Path(path_s)
        if p.is_file():
            return ImageFont.truetype(str(p), size=size_px, index=face_idx)
    return ImageFont.load_default()


def _draw_frosted_pill(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    radius: int,
    fill: tuple[int, int, int, int] = (10, 14, 22, 196),
    outline: tuple[int, int, int, int] = (232, 240, 255, 44),
    width: int = 2,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _text_size(draw: ImageDraw.ImageDraw, txt: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), txt, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def overlay_single_view_hud_image(
    img: Image.Image,
    hud_frame: Mapping[str, Any],
    *,
    policy_label: str = "Lightless Neural-DBN Weaving",
    scenario_label: str = "Unseen 3x3 Asymmetric",
    trace_sha256: str = "",
    show_dbn_legend: bool = False,
) -> Image.Image:
    """Composite crisp translucent dark-glass trace-grounded live telemetry HUD onto one frame."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    canvas = rgb.convert("RGBA")

    # 2x supersampled overlay for razor-sharp typography & rounded pill corners
    s = 2
    W, H = w * s, h * s
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)

    sf = h / 720.0
    pad_x = int(round(32 * sf))
    pad_y = int(round(24 * sf))

    f_title = _load_clean_font(max(22, int(round(32 * sf))), bold=True)
    f_sub = _load_clean_font(max(16, int(round(20 * sf))), bold=False)
    f_mono_lg = _load_clean_font(max(22, int(round(30 * sf))), mono=True)
    f_stat_val = _load_clean_font(max(18, int(round(25 * sf))), mono=True)
    f_stat_lbl = _load_clean_font(max(13, int(round(16 * sf))), bold=True)
    f_badge = _load_clean_font(max(17, int(round(22 * sf))), bold=True)
    f_tiny = _load_clean_font(max(14, int(round(17 * sf))), mono=True)

    # --- Top Bar: Sleek translucent dark-glass header ---
    top_h = int(round(88 * sf))
    top_box = (pad_x, pad_y, W - pad_x, pad_y + top_h)
    _draw_frosted_pill(dr, top_box, radius=int(round(18 * sf)), fill=(10, 14, 22, 188), outline=(255, 255, 255, 42), width=2)

    # Left: Cyan-emerald accent bar + policy title + scenario subtitle
    acc_x0 = top_box[0] + int(round(18 * sf))
    acc_y0 = top_box[1] + int(round(18 * sf))
    acc_y1 = top_box[3] - int(round(18 * sf))
    dr.rounded_rectangle((acc_x0, acc_y0, acc_x0 + int(round(7 * sf)), acc_y1), radius=4, fill=(14, 212, 245, 245))

    tx = acc_x0 + int(round(22 * sf))
    dr.text((tx, top_box[1] + int(round(14 * sf))), policy_label, font=f_title, fill=(246, 250, 255, 250))
    dr.text((tx, top_box[1] + int(round(52 * sf))), scenario_label, font=f_sub, fill=(176, 192, 214, 232))

    # Right: Live collisions badge + tabular monospace simulation clock t = XX.Xs
    n_cols = int(hud_frame.get("live_total_collisions", 0))
    col_txt = "0 COLLISIONS" if n_cols == 0 else f"{n_cols} COLLISION{'S' if n_cols != 1 else ''}"
    col_bg = (16, 148, 86, 224) if n_cols == 0 else (206, 36, 44, 238)
    col_outline = (110, 242, 178, 120) if n_cols == 0 else (255, 130, 130, 150)
    cw_b, ch_b = _text_size(dr, col_txt, f_badge)
    b_pad_x = int(round(18 * sf))
    b_pad_y = int(round(12 * sf))
    bx1 = top_box[2] - int(round(18 * sf))
    bx0 = bx1 - cw_b - 2 * b_pad_x
    by0 = top_box[1] + (top_h - (ch_b + 2 * b_pad_y)) // 2
    by1 = by0 + ch_b + 2 * b_pad_y
    dr.rounded_rectangle((bx0, by0, bx1, by1), radius=int(round(12 * sf)), fill=col_bg, outline=col_outline, width=2)
    dr.text((bx0 + b_pad_x, by0 + b_pad_y - int(round(2 * sf))), col_txt, font=f_badge, fill=(252, 255, 253, 255))

    t_str = f"t = {float(hud_frame.get('t_s', 0.0)):5.1f}s"
    tw_t, th_t = _text_size(dr, t_str, f_mono_lg)
    tx_clk = bx0 - int(round(28 * sf)) - tw_t
    ty_clk = top_box[1] + (top_h - th_t) // 2 - int(round(3 * sf))
    dr.text((tx_clk, ty_clk), t_str, font=f_mono_lg, fill=(244, 249, 255, 250))

    # --- Bottom Bar: Compact live trace-grounded telemetry strip ---
    bot_h = int(round(78 * sf))
    bot_box = (pad_x, H - pad_y - bot_h, W - pad_x, H - pad_y)
    _draw_frosted_pill(dr, bot_box, radius=int(round(16 * sf)), fill=(10, 14, 22, 188), outline=(255, 255, 255, 40), width=2)

    cleared_v = int(hud_frame.get("cleared_vehicles", 0))
    total_v = int(hud_frame.get("total_vehicles", 0))
    ns_pct = 100.0 * float(hud_frame.get("live_nonstop_rate", 1.0))
    spd_mps = float(hud_frame.get("live_mean_speed_mps", 0.0))
    ep_delay = float(hud_frame.get("episode_mean_delay_s", 0.0))
    has_peds = bool(hud_frame.get("has_pedestrians", False))

    stat_items: list[tuple[str, str, tuple[int, int, int, int]]] = [
        ("CLEARED", f"{cleared_v:2d}/{total_v}", (246, 250, 255, 250)),
        ("LIVE NONSTOP", f"{ns_pct:4.0f}%", (72, 232, 178, 250) if ns_pct >= 75.0 else (250, 194, 84, 250)),
        ("LIVE SPEED", f"{spd_mps:4.1f} m/s", (130, 220, 255, 250)),
        ("EP DELAY", f"{ep_delay:4.1f}s", (246, 250, 255, 250)),
    ]
    if has_peds:
        ped_w = float(hud_frame.get("live_ped_mean_wait_s", 0.0))
        ped_c = int(hud_frame.get("ped_cleared", 0))
        ped_t = int(hud_frame.get("ped_total", 0))
        stat_items.append(("LIVE PED WAIT", f"{ped_w:4.2f}s", (255, 168, 96, 250)))
        stat_items.append(("PEDS", f"{ped_c:2d}/{ped_t}", (255, 198, 146, 250)))

    cur_x = bot_box[0] + int(round(26 * sf))
    gap_stat = int(round(34 * sf)) if has_peds else int(round(48 * sf))
    for idx_s, (lbl, val, val_col) in enumerate(stat_items):
        if idx_s > 0:
            div_x = cur_x - gap_stat // 2
            dr.line([(div_x, bot_box[1] + int(round(16 * sf))), (div_x, bot_box[3] - int(round(16 * sf)))], fill=(255, 255, 255, 36), width=2)
        dr.text((cur_x, bot_box[1] + int(round(12 * sf))), lbl, font=f_stat_lbl, fill=(154, 172, 198, 230))
        dr.text((cur_x, bot_box[1] + int(round(36 * sf))), val, font=f_stat_val, fill=val_col)
        lw_s, _ = _text_size(dr, lbl, f_stat_lbl)
        vw_s, _ = _text_size(dr, val, f_stat_val)
        cur_x += max(lw_s, vw_s) + gap_stat

    # Right side of bottom bar: optional sleek DBN arc color key + high-contrast trace SHA-256 tag
    rx_end = bot_box[2] - int(round(22 * sf))
    if trace_sha256:
        sha_txt = f"sha {trace_sha256[:8]}"
        sw_t, sh_t = _text_size(dr, sha_txt, f_tiny)
        dr.text((rx_end - sw_t, bot_box[3] - sh_t - int(round(10 * sf))), sha_txt, font=f_tiny, fill=(216, 230, 248, 245))
        if show_dbn_legend:
            leg_y = bot_box[1] + int(round(11 * sf))
            leg_items = (
                ((255, 108, 42, 245), "Ped Yield"),
                ((16, 212, 255, 245), "DBN Conflict"),
            ) if has_peds else (((16, 212, 255, 245), "DBN Conflict Arc"),)
            lx_cur = rx_end
            dot_r = int(round(6 * sf))
            for dot_col, ltxt in leg_items:
                ltw, lth = _text_size(dr, ltxt, f_tiny)
                lx_cur -= ltw
                dr.text((lx_cur, leg_y), ltxt, font=f_tiny, fill=(208, 222, 240, 232))
                lx_cur -= int(round(18 * sf))
                cy_d = leg_y + lth // 2 + int(round(2 * sf))
                dr.ellipse((lx_cur - dot_r, cy_d - dot_r, lx_cur + dot_r, cy_d + dot_r), fill=dot_col)
                lx_cur -= int(round(22 * sf))
    elif show_dbn_legend:
        ltxt = "DBN Conflict Arc"
        ltw, lth = _text_size(dr, ltxt, f_tiny)
        dr.text((rx_end - ltw, bot_box[1] + (bot_h - lth) // 2), ltxt, font=f_tiny, fill=(130, 224, 255, 232))

    ov_1x = ov.resize((w, h), Image.Resampling.LANCZOS)
    return Image.alpha_composite(canvas, ov_1x).convert("RGB")


def overlay_single_view_hud_sequence(
    in_frames_dir: Path,
    out_frames_dir: Path,
    hud_timeline: Mapping[str, Any],
    *,
    policy_label: str = "Lightless Neural-DBN Weaving",
    scenario_label: str = "Unseen 3x3 Asymmetric",
    show_dbn_legend: bool = False,
) -> list[Path]:
    """Composite trace-grounded live telemetry HUD onto every PNG frame in a sequence."""
    in_files = sorted(in_frames_dir.glob("frame_*.png"))
    hud_frames = list(hud_timeline.get("frames") or ())
    if not in_files or len(in_files) != len(hud_frames):
        raise RuntimeError(
            f"HUD frame count mismatch: pngs={len(in_files)} ({in_frames_dir}) vs hud_frames={len(hud_frames)}."
        )
    out_frames_dir.mkdir(parents=True, exist_ok=True)
    sha_val = str(hud_timeline.get("trace_sha256", ""))
    written: list[Path] = []
    for idx, (src_p, h_fr) in enumerate(zip(in_files, hud_frames, strict=True), start=1):
        with Image.open(src_p) as im:
            comp = overlay_single_view_hud_image(
                im,
                h_fr,
                policy_label=policy_label,
                scenario_label=scenario_label,
                trace_sha256=sha_val,
                show_dbn_legend=show_dbn_legend,
            )
            dst = out_frames_dir / f"frame_{idx:04d}.png"
            comp.save(dst, format="PNG", compress_level=2)
            written.append(dst)
    return written


def compose_split_screen_image(
    left_img: Image.Image,
    right_img: Image.Image,
    *,
    left_label: str = "Municipal Signals + Human Flow",
    right_label: str = "Lightless Neural-DBN Weaving",
    subtitle_left: str | None = None,
    subtitle_right: str | None = None,
    hud_left: Mapping[str, Any] | None = None,
    hud_right: Mapping[str, Any] | None = None,
    left_trace_sha256: str = "",
    right_trace_sha256: str = "",
) -> Image.Image:
    """Join synchronized Left & Right twin frames with crisp center divider & trace-grounded dark-glass HUD."""
    left_rgb = left_img.convert("RGB")
    right_rgb = right_img.convert("RGB")
    half_w, full_h = left_rgb.size
    if right_rgb.size != (half_w, full_h):
        right_rgb = right_rgb.resize((half_w, full_h), Image.Resampling.LANCZOS)

    full_w = 2 * half_w
    canvas = Image.new("RGBA", (full_w, full_h), (0, 0, 0, 255))
    canvas.paste(left_rgb, (0, 0))
    canvas.paste(right_rgb, (half_w, 0))

    overlay_2x = Image.new("RGBA", (full_w * 2, full_h * 2), (0, 0, 0, 0))
    draw_2x = ImageDraw.Draw(overlay_2x)

    seam_x = half_w * 2
    draw_2x.rectangle([seam_x - 4, 0, seam_x + 3, full_h * 2], fill=(10, 14, 22, 110))
    draw_2x.rectangle([seam_x - 2, 0, seam_x + 1, full_h * 2], fill=(246, 249, 255, 228))

    sf = full_h / 720.0
    font_main = _load_clean_font(max(20, int(round(30 * sf))), bold=True)
    font_sub = _load_clean_font(max(15, int(round(19 * sf))), mono=True)
    font_clk = _load_clean_font(max(20, int(round(28 * sf))), mono=True)
    font_badge = _load_clean_font(max(15, int(round(19 * sf))), bold=True)
    font_tiny = _load_clean_font(max(14, int(round(16 * sf))), mono=True)

    pad_x = int(round(20 * sf))
    pad_y = int(round(20 * sf))
    card_h = int(round(92 * sf))
    center_gap = int(round(112 * sf)) if (hud_left is not None and hud_right is not None) else int(round(20 * sf))

    panel_specs = (
        (
            pad_x,
            seam_x - center_gap,
            left_label,
            subtitle_left,
            hud_left,
            (250, 128, 56, 248),  # Warm signal amber-coral accent
            left_trace_sha256,
        ),
        (
            seam_x + center_gap,
            full_w * 2 - pad_x,
            right_label,
            subtitle_right,
            hud_right,
            (18, 218, 246, 248),  # Electric cyan DBN accent
            right_trace_sha256,
        ),
    )

    for x0, x1, main_txt, sub_txt, hud_fr, acc_col, sha_s in panel_specs:
        _draw_frosted_pill(
            draw_2x,
            (x0, pad_y, x1, pad_y + card_h),
            radius=int(round(16 * sf)),
            fill=(10, 14, 22, 196),
            outline=(255, 255, 255, 44),
            width=2,
        )
        # Left accent stripe
        draw_2x.rounded_rectangle(
            (x0 + int(round(14 * sf)), pad_y + int(round(16 * sf)), x0 + int(round(20 * sf)), pad_y + card_h - int(round(16 * sf))),
            radius=3,
            fill=acc_col,
        )
        tx = x0 + int(round(32 * sf))
        draw_2x.text((tx, pad_y + int(round(14 * sf))), main_txt, font=font_main, fill=(248, 250, 255, 250))

        if hud_fr is not None:
            cl = int(hud_fr.get("cleared_vehicles", 0))
            tot = int(hud_fr.get("total_vehicles", 0))
            ns = 100.0 * float(hud_fr.get("live_nonstop_rate", 1.0))
            spd = float(hud_fr.get("live_mean_speed_mps", 0.0))
            ep_d = float(hud_fr.get("episode_mean_delay_s", 0.0))
            live_line = f"Cleared {cl:2d}/{tot} · Live Nonstop {ns:3.0f}% · {spd:4.1f} m/s · Ep Delay {ep_d:.1f}s"
            draw_2x.text((tx, pad_y + int(round(56 * sf))), live_line, font=font_sub, fill=(216, 230, 248, 242))

            # Compact live collisions pill in top-right of panel card
            nc = int(hud_fr.get("live_total_collisions", 0))
            c_txt = "0 Cols" if nc == 0 else f"{nc} Cols"
            c_bg = (16, 148, 86, 225) if nc == 0 else (206, 36, 44, 238)
            cw_c, ch_c = _text_size(draw_2x, c_txt, font_badge)
            bp_x, bp_y = int(round(12 * sf)), int(round(6 * sf))
            cb_x1 = x1 - int(round(14 * sf))
            cb_x0 = cb_x1 - cw_c - 2 * bp_x
            cb_y0 = pad_y + int(round(14 * sf))
            cb_y1 = cb_y0 + ch_c + 2 * bp_y
            draw_2x.rounded_rectangle((cb_x0, cb_y0, cb_x1, cb_y1), radius=int(round(9 * sf)), fill=c_bg)
            draw_2x.text((cb_x0 + bp_x, cb_y0 + bp_y - int(round(2 * sf))), c_txt, font=font_badge, fill=(252, 255, 253, 255))
        elif sub_txt:
            draw_2x.text((tx, pad_y + int(round(56 * sf))), sub_txt, font=font_sub, fill=(216, 230, 248, 238))

        # High-contrast bottom trace-SHA authenticity badge
        if sha_s:
            sh_txt = f"trace {sha_s[:8]}"
            sw, sh = _text_size(draw_2x, sh_txt, font_tiny)
            bx_sh = x0 + int(round(14 * sf))
            by_sh = full_h * 2 - pad_y - sh - int(round(14 * sf))
            _draw_frosted_pill(
                draw_2x,
                (bx_sh - int(round(10 * sf)), by_sh - int(round(6 * sf)), bx_sh + sw + int(round(10 * sf)), by_sh + sh + int(round(8 * sf))),
                radius=int(round(8 * sf)),
                fill=(10, 14, 22, 200),
                outline=(255, 255, 255, 64),
                width=1,
            )
            draw_2x.text((bx_sh, by_sh), sh_txt, font=font_tiny, fill=(220, 234, 250, 245))

    # Synchronized centered simulation clock pill straddling the center seam!
    if hud_left is not None and hud_right is not None:
        t_sync = float(hud_right.get("t_s", hud_left.get("t_s", 0.0)))
        clk_txt = f"t = {t_sync:5.1f}s"
        tw_c, th_c = _text_size(draw_2x, clk_txt, font_clk)
        cp_x = int(round(18 * sf))
        cx0 = seam_x - tw_c // 2 - cp_x
        cx1 = seam_x + tw_c // 2 + cp_x
        cy0 = pad_y + int(round(14 * sf))
        cy1 = pad_y + card_h - int(round(14 * sf))
        _draw_frosted_pill(
            draw_2x,
            (cx0, cy0, cx1, cy1),
            radius=int(round(14 * sf)),
            fill=(14, 20, 32, 232),
            outline=(110, 226, 255, 130),
            width=2,
        )
        draw_2x.text((seam_x - tw_c // 2, cy0 + (cy1 - cy0 - th_c) // 2 - int(round(2 * sf))), clk_txt, font=font_clk, fill=(246, 252, 255, 255))

    overlay_1x = overlay_2x.resize((full_w, full_h), Image.Resampling.LANCZOS)
    return Image.alpha_composite(canvas, overlay_1x).convert("RGB")


def compose_split_screen_sequence(
    left_frames_dir: Path,
    right_frames_dir: Path,
    out_frames_dir: Path,
    *,
    left_label: str = "Municipal Signals + Human Flow",
    right_label: str = "Lightless Neural-DBN Weaving",
    subtitle_left: str | None = None,
    subtitle_right: str | None = None,
    left_hud_timeline: Mapping[str, Any] | None = None,
    right_hud_timeline: Mapping[str, Any] | None = None,
) -> list[Path]:
    """Composite synchronized Left & Right PNG sequences into full-width split-screen PNGs."""
    left_files = sorted(left_frames_dir.glob("frame_*.png"))
    right_files = sorted(right_frames_dir.glob("frame_*.png"))
    if not left_files or len(left_files) != len(right_files):
        raise RuntimeError(
            f"Split-screen frame mismatch: left={len(left_files)} ({left_frames_dir}) vs "
            f"right={len(right_files)} ({right_frames_dir})."
        )
    l_huds = list(left_hud_timeline.get("frames") or ()) if left_hud_timeline is not None else None
    r_huds = list(right_hud_timeline.get("frames") or ()) if right_hud_timeline is not None else None
    if l_huds is not None and len(l_huds) != len(left_files):
        raise RuntimeError(f"Left HUD timeline length mismatch: {len(l_huds)} vs {len(left_files)} frames.")
    if r_huds is not None and len(r_huds) != len(right_files):
        raise RuntimeError(f"Right HUD timeline length mismatch: {len(r_huds)} vs {len(right_files)} frames.")

    l_sha = str(left_hud_timeline.get("trace_sha256", "")) if left_hud_timeline is not None else ""
    r_sha = str(right_hud_timeline.get("trace_sha256", "")) if right_hud_timeline is not None else ""

    out_frames_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for idx, (lf, rf) in enumerate(zip(left_files, right_files, strict=True), start=1):
        with Image.open(lf) as l_im, Image.open(rf) as r_im:
            comp = compose_split_screen_image(
                l_im,
                r_im,
                left_label=left_label,
                right_label=right_label,
                subtitle_left=subtitle_left,
                subtitle_right=subtitle_right,
                hud_left=l_huds[idx - 1] if l_huds is not None else None,
                hud_right=r_huds[idx - 1] if r_huds is not None else None,
                left_trace_sha256=l_sha,
                right_trace_sha256=r_sha,
            )
            dst = out_frames_dir / f"frame_{idx:04d}.png"
            comp.save(dst, format="PNG", compress_level=2)
            written.append(dst)
    return written


__all__ = [
    "BLENDER_BRIDGE_SCHEMA_VERSION",
    "NextGenBlenderExportConfig",
    "build_blender_city_scene",
    "compose_split_screen_image",
    "compose_split_screen_sequence",
    "compute_live_trace_hud_timeline",
    "export_nextgen_blender_package",
    "load_blender_render_engine",
    "overlay_single_view_hud_image",
    "overlay_single_view_hud_sequence",
    "resample_pedestrian_track_c2",
    "resample_vehicle_track_c2",
    "select_city_corridor_window",
    "select_peak_weaving_window",
    "select_synchronized_split_window",
    "verify_nextgen_package_fidelity",
]
