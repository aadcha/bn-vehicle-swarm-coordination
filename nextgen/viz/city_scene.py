"""RoadNetwork-to-Blender city scene builder plus 2D/3D visibility & geometry primitives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import math
from typing import Any

import numpy as np

from nextgen.env.network import RoadNetwork

# Alternating masonry / glass / stone palette for spatially stratified neighborhood variety
_STRATIFIED_ARCH_STYLES: tuple[str, ...] = (
    "warm_brick",
    "curtain_glass",
    "terracotta_midrise",
    "anodized_bronze_tower",
    "limestone_classic",
    "modern_concrete",
)


# =============================================================================
# Deterministic Geometry & Occlusion Primitives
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
    """Exact 3D ray vs extruded vertical building prism occlusion test."""
    cx, cy, cz = float(cam_xyz[0]), float(cam_xyz[1]), float(cam_xyz[2])
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    dx, dy, dz = tx - cx, ty - cy, tz - cz
    min_rx, max_rx = min(cx, tx) - 1.0, max(cx, tx) + 1.0
    min_ry, max_ry = min(cy, ty) - 1.0, max(cy, ty) + 1.0

    for bldg in buildings:
        h_top = (
            float(bldg.get("height_m", 12.0))
            + float(bldg.get("parapet_height_m", 0.75))
            + float(clearance_z_m)
        )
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

        if cz <= h_top and _point_in_polygon_2d(cx, cy, fp):
            return False
        if tz <= h_top and _point_in_polygon_2d(tx, ty, fp):
            return False

        # Analytic 2D ray-vs-edge intersection so thin buildings can't be skipped by step sampling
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
    """Count occluded rays & worst rooftop intrusion across a widescreen camera sweep."""
    tx, ty = float(target_xy[0]), float(target_xy[1])
    tz = float(target_z)
    tan_lo = math.tan(math.radians(lower_margin_deg))
    occluded_hits = 0
    worst_intrusion = 0.0

    b_list: list[tuple[float, float, float, float, float, Sequence[Sequence[float]]]] = []
    for bldg in buildings:
        fp = bldg.get("footprint") or ()
        if len(fp) < 3:
            continue
        bxs = [float(p[0]) for p in fp]
        bys = [float(p[1]) for p in fp]
        h_top = float(bldg.get("height_m", 12.0)) + float(bldg.get("parapet_height_m", 0.75)) + clearance_z_m
        b_list.append((min(bxs), max(bxs), min(bys), max(bys), h_top, fp))

    # Sample ±16 deg horizontal rays alongside center ray to catch corner rooftops intruding in 16:9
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
    """Downsample an arc-length polyline while preserving exact endpoints."""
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


def _convex_hull_2d(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Compute CCW 2D convex hull via Andrew's monotone chain."""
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


def _quad_sample_points(cx: float, cy: float, fp: Sequence[Sequence[float]], *, include_midpoints: bool = True) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = [(cx, cy)] + [(float(p[0]), float(p[1])) for p in fp]
    if include_midpoints:
        n = len(fp)
        pts.extend(
            (0.5 * (float(fp[k][0]) + float(fp[(k + 1) % n][0])), 0.5 * (float(fp[k][1]) + float(fp[(k + 1) % n][1])))
            for k in range(n)
        )
    return pts


def _axis_aligned_rect(cx: float, cy: float, width: float, depth: float) -> list[list[float]]:
    hw, hd = 0.5 * width, 0.5 * depth
    return [
        [round(cx - hw, 2), round(cy - hd, 2)],
        [round(cx + hw, 2), round(cy - hd, 2)],
        [round(cx + hw, 2), round(cy + hd, 2)],
        [round(cx - hw, 2), round(cy + hd, 2)],
    ]


# =============================================================================
# Junction Polygons & Multi-Lane Cosmetic Crosswalks
# =============================================================================


def _build_junction_chamfered_polygon(
    jx: float,
    jy: float,
    half_road_w: float,
    arm_setback: float,
) -> list[list[float]]:
    """Build a 20-vertex chamfered asphalt box that aligns crosswalk landings with the curb."""
    w = float(half_road_w) + 0.25
    s = max(float(arm_setback) + 0.25, w + 2.5)
    c_arm = min(s - 1.4, w + 2.45)
    c_diag = w + 1.45
    pts = [
        (jx + s, jy - w), (jx + s, jy + w), (jx + c_arm, jy + w), (jx + c_diag, jy + c_diag),
        (jx + w, jy + c_arm), (jx + w, jy + s), (jx - w, jy + s), (jx - w, jy + c_arm),
        (jx - c_diag, jy + c_diag), (jx - c_arm, jy + w), (jx - s, jy + w), (jx - s, jy - w),
        (jx - c_arm, jy - w), (jx - c_diag, jy - c_diag), (jx - w, jy - c_arm), (jx - w, jy - s),
        (jx + w, jy - s), (jx + w, jy - c_arm), (jx + c_diag, jy - c_diag), (jx + c_arm, jy - w),
    ]
    return [[round(px, 3), round(py, 3)] for px, py in pts]


def _build_multilane_junction_polygon(junc: Any, network: RoadNetwork) -> list[list[float]]:
    """Build a convex CCW asphalt polygon enclosing all multi-lane mouths & turn arcs."""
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
        # Small 0.35 m overlap into the approach strip prevents hairline seams in Cycles
        back = -0.35 if is_incoming else 0.35
        for along in (0.0, back):
            cx, cy = px + along * tx, py + along * ty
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
        for k in range(0, n_m, max(1, n_m // 8)):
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


def _synthesize_multilane_crosswalks(junc: Any, network: RoadNetwork) -> list[dict[str, Any]]:
    """Synthesize cosmetic painted zebra stripes across multi-lane approach mouths lacking crosswalk metadata."""
    jx, jy = float(junc.xy[0]), float(junc.xy[1])
    arm_mouths: list[tuple[float, float, float, float]] = []
    for lid in sorted(junc.incoming_lane_ids):
        ln = network.lanes.get(lid)
        if ln is not None and ln.path.xy.shape[0] >= 2:
            y_in = float(ln.path.yaw[-1])
            yaw_away = math.atan2(-math.sin(y_in), -math.cos(y_in))
            arm_mouths.append((yaw_away, float(ln.path.xy[-1, 0]), float(ln.path.xy[-1, 1]), float(ln.width_m)))
    for lid in sorted(junc.outgoing_lane_ids):
        ln = network.lanes.get(lid)
        if ln is not None and ln.path.xy.shape[0] >= 2:
            arm_mouths.append((float(ln.path.yaw[0]), float(ln.path.xy[0, 0]), float(ln.path.xy[0, 1]), float(ln.width_m)))

    arm_clusters: list[list[tuple[float, float, float, float]]] = []
    for entry in sorted(arm_mouths, key=lambda item: item[0]):
        placed = False
        for cl in arm_clusters:
            ref_ang = cl[0][0]
            if abs(math.atan2(math.sin(entry[0] - ref_ang), math.cos(entry[0] - ref_ang))) <= 0.44:
                cl.append(entry)
                placed = True
                break
        if not placed:
            arm_clusters.append([entry])

    out: list[dict[str, Any]] = []
    for arm_idx, cl in enumerate(arm_clusters):
        ux_a = sum(math.cos(e[0]) for e in cl)
        uy_a = sum(math.sin(e[0]) for e in cl)
        unorm = math.hypot(ux_a, uy_a)
        if unorm < 1e-6:
            continue
        ux_a, uy_a = ux_a / unorm, uy_a / unorm
        px_a, py_a = -uy_a, ux_a
        alongs = [(e[1] - jx) * ux_a + (e[2] - jy) * uy_a for e in cl]
        lat_lo = min((e[1] - jx) * px_a + (e[2] - jy) * py_a - 0.5 * e[3] for e in cl)
        lat_hi = max((e[1] - jx) * px_a + (e[2] - jy) * py_a + 0.5 * e[3] for e in cl)
        if (lat_hi - lat_lo) < 2.8:
            continue
        cw_along = max(alongs) + 1.85
        p_lo, p_hi = lat_lo + 0.25, lat_hi - 0.25
        out.append(
            {
                "id": f"synth_cw_{junc.junction_id}_{arm_idx}",
                "junction_id": junc.junction_id,
                "width_m": 3.2,
                "shape": [
                    [round(jx + cw_along * ux_a + p_lo * px_a, 4), round(jy + cw_along * uy_a + p_lo * py_a, 4)],
                    [round(jx + cw_along * ux_a + p_hi * px_a, 4), round(jy + cw_along * uy_a + p_hi * py_a, 4)],
                ],
            }
        )
    return out


# =============================================================================
# Spatial Clearance Helper & Procedural Urban Block Generators
# =============================================================================


class _SceneSpatialChecker:
    """Fast clearance queries so buildings, trees, lamps, and parks never clip into roads or each other."""

    def __init__(
        self,
        road_segments: Sequence[tuple[float, float, float, float, float]],
        junctions: Sequence[Mapping[str, Any]],
        junc_radii: Mapping[str, float],
        crosswalks: Sequence[Mapping[str, Any]],
        buildings: list[dict[str, Any]],
    ) -> None:
        self.road_segments = road_segments
        self.junctions = junctions
        self.junc_radii = junc_radii
        self.crosswalks = crosswalks
        self.buildings = buildings

    def clear_of_roads_and_junctions(self, px: float, py: float, road_margin: float, junc_margin: float) -> bool:
        for ax, ay, bx, by, hw in self.road_segments:
            thresh = hw + road_margin
            if _point_to_segment_dist_sq(px, py, ax, ay, bx, by) < thresh * thresh:
                return False
        for j_item in self.junctions:
            jx_i, jy_i = float(j_item["coord_xy"][0]), float(j_item["coord_xy"][1])
            j_rad_i = self.junc_radii.get(str(j_item["id"]), 9.0)
            eff_jm = junc_margin if j_rad_i <= 12.0 else max(junc_margin, j_rad_i + 4.0)
            if (px - jx_i) ** 2 + (py - jy_i) ** 2 < eff_jm * eff_jm:
                return False
            if _point_in_polygon_2d(px, py, j_item["polygon"]):
                return False
        return True

    def clear_of_crosswalks(self, px: float, py: float, margin: float = 2.2) -> bool:
        for cw in self.crosswalks:
            c_pts = cw["shape"]
            half_cw = 0.5 * float(cw.get("width_m", 3.0)) + margin
            if _point_to_segment_dist_sq(px, py, c_pts[0][0], c_pts[0][1], c_pts[-1][0], c_pts[-1][1]) < half_cw * half_cw:
                return False
        return True

    def clear_of_buildings(self, px: float, py: float) -> bool:
        return all(not _point_in_polygon_2d(px, py, b["footprint"]) for b in self.buildings)

    def nearest_junction_info(self, px: float, py: float) -> tuple[str, float, float, float]:
        best_jid, best_d, best_ang, best_rad = "", float("inf"), 0.0, 9.0
        for ji in self.junctions:
            jx_i, jy_i = float(ji["coord_xy"][0]), float(ji["coord_xy"][1])
            d_i = math.hypot(px - jx_i, py - jy_i)
            if d_i < best_d:
                best_d = d_i
                best_jid = str(ji["id"])
                best_ang = math.atan2(py - jy_i, px - jx_i)
                best_rad = self.junc_radii.get(best_jid, 9.0)
        return best_jid, best_d, best_ang, best_rad


def _make_building_record(
    bid: str,
    footprint: list[list[float]],
    *,
    default_style: str,
    solar_cutoff: float,
) -> dict[str, Any]:
    return {
        "id": bid,
        "footprint": footprint,
        "triangles": [[0, 1, 2], [0, 2, 3]],
        "height_m": 10.95,
        "arch_style": default_style,
        "floor_height_m": round(3.60 + 0.20 * _hash01(f"flh:{bid}"), 2),
        "bay_width_m": round(2.85 + 0.55 * _hash01(f"bayw:{bid}"), 2),
        "parapet_height_m": round(0.65 + 0.25 * _hash01(f"parh:{bid}"), 2),
        "has_rooftop_hvac": _hash01(f"hvac:{bid}") > 0.25,
        "has_penthouse": False,
        "has_solar_array": _hash01(f"solar:{bid}") > solar_cutoff,
        "has_awnings": False,
    }


def _populate_buildings(
    lanes_out: Sequence[Mapping[str, Any]],
    bounds: tuple[float, float, float, float],
    checker: _SceneSpatialChecker,
) -> None:
    """Populate roadside blocks + interior/perimeter (+120 m) infill and stratify styles & heights."""
    buildings_out = checker.buildings
    bldg_meta: list[dict[str, Any]] = []
    synth_centers: list[tuple[float, float, float]] = []

    def _register_building(
        cx: float,
        cy: float,
        span: float,
        bid: str,
        fp: list[list[float]],
        *,
        is_infill: bool,
        is_outer_infill: bool,
        default_style: str,
        solar_cutoff: float,
    ) -> None:
        synth_centers.append((cx, cy, span))
        nj_id, nj_d, nj_ang, nj_rad = checker.nearest_junction_info(cx, cy)
        bldg_meta.append(
            {
                "idx": len(buildings_out),
                "cx": cx,
                "cy": cy,
                "bid": bid,
                "nearest_jid": nj_id,
                "min_j_dist": nj_d,
                "polar_ang": nj_ang,
                "nearest_j_rad": nj_rad,
                "is_infill": is_infill,
                "is_outer_infill": is_outer_infill,
            }
        )
        buildings_out.append(_make_building_record(bid, fp, default_style=default_style, solar_cutoff=solar_cutoff))

    # Pass 1: roadside street-facing facades along outer curb lanes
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
                samples = _quad_sample_points(bcx, bcy, cand_fp)
                min_sep_ok = all(
                    math.hypot(bcx - ox, bcy - oy) >= (0.54 * (bw + ow) + 2.5)
                    for ox, oy, ow in synth_centers
                )
                if (
                    min_sep_ok
                    and all(checker.clear_of_roads_and_junctions(sx, sy, 4.4, 15.0) for sx, sy in samples)
                    and all(checker.clear_of_buildings(sx, sy) for sx, sy in samples)
                ):
                    _register_building(
                        bcx, bcy, max(bw, bd), f"urban_block_{edge_id}_{len(buildings_out)}", cand_fp,
                        is_infill=False, is_outer_infill=False, default_style="warm_brick", solar_cutoff=0.55,
                    )
                next_b_s += bw + 4.5
            cum_s += ds

    # Pass 2: block-interior + +120 m perimeter infill so wide corridor drone shots have real skyline
    min_nx, min_ny, max_nx, max_ny = bounds
    perimeter_pad_m = 120.0
    ix_cur = min_nx - perimeter_pad_m + 14.0
    while ix_cur <= max_nx + perimeter_pad_m - 14.0:
        iy_cur = min_ny - perimeter_pad_m + 14.0
        while iy_cur <= max_ny + perimeter_pad_m - 14.0:
            is_outer = (
                ix_cur < min_nx + 12.0 or ix_cur > max_nx - 12.0
                or iy_cur < min_ny + 12.0 or iy_cur > max_ny - 12.0
            )
            h_in = _hash01(f"infill:{round(ix_cur, 1)}:{round(iy_cur, 1)}")
            # Leave ~16-22% of lots open for green courtyards
            if h_in >= (0.16 if is_outer else 0.22):
                bw = (17.5 if is_outer else 16.5) + 6.0 * _hash01(f"inw:{round(ix_cur, 1)}:{round(iy_cur, 1)}")
                bd = (16.0 if is_outer else 15.0) + 6.0 * _hash01(f"ind:{round(ix_cur, 1)}:{round(iy_cur, 1)}")
                cand_fp = _axis_aligned_rect(ix_cur, iy_cur, bw, bd)
                samples = _quad_sample_points(ix_cur, iy_cur, cand_fp)
                min_sep_ok = all(
                    math.hypot(ix_cur - ox, iy_cur - oy) >= (0.56 * (max(bw, bd) + ow) + 2.8)
                    for ox, oy, ow in synth_centers
                )
                if (
                    min_sep_ok
                    and all(checker.clear_of_roads_and_junctions(sx, sy, 6.5, 22.0) for sx, sy in samples)
                    and all(checker.clear_of_buildings(sx, sy) for sx, sy in samples)
                ):
                    bid = f"urban_infill_{'bg_' if is_outer else ''}{len(buildings_out)}"
                    _register_building(
                        ix_cur, iy_cur, max(bw, bd), bid, cand_fp,
                        is_infill=True, is_outer_infill=is_outer, default_style="modern_concrete", solar_cutoff=0.50,
                    )
            iy_cur += 26.0
        ix_cur += 26.0

    # Pass 3: spatially stratified style & 2-8 story height diversity so adjacent corners never clone each other
    assigned_style_pts: list[tuple[float, float, str]] = []
    n_styles = len(_STRATIFIED_ARCH_STYLES)

    def _strat_sort_key(meta: Mapping[str, Any]) -> tuple[int, str, int, float, float]:
        near_tier = 0 if float(meta["min_j_dist"]) <= max(46.0, float(meta["nearest_j_rad"]) + 30.0) else 1
        return (1 if meta["is_infill"] else 0, str(meta["nearest_jid"]), near_tier, float(meta["polar_ang"]), float(meta["min_j_dist"]))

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

        near_used = {
            st_u for ox_s, oy_s, st_u in assigned_style_pts
            if (bcx - ox_s) ** 2 + (bcy - oy_s) ** 2 <= 40.0 * 40.0
        }
        chosen_style = _STRATIFIED_ARCH_STYLES[(base_off + rank_j) % n_styles]
        for step_s in range(n_styles):
            cand_st = _STRATIFIED_ARCH_STYLES[(base_off + rank_j + step_s) % n_styles]
            if cand_st not in near_used:
                chosen_style = cand_st
                break
        assigned_style_pts.append((bcx, bcy, chosen_style))

        # Keep immediate single-lane junction corners lower so oblique camera sightlines stay open
        if not is_inf and nj_rad <= 12.0 and nj_d < 34.0:
            floors = (2, 4, 3, 5)[rank_j % 4]
        elif not is_inf and nj_rad > 12.0 and nj_d < 46.0:
            floors = (3, 5, 2, 6, 4, 5)[rank_j % 6]
        elif is_outer:
            fc = (3, 5, 7, 4, 6, 2, 8)
            floors = fc[(rank_j + int(_hash01(f"fl_out:{bid}") * 7)) % len(fc)]
        else:
            if chosen_style in ("curtain_glass", "anodized_bronze_tower"):
                fc = (6, 8, 5, 7)
            elif chosen_style in ("limestone_classic", "modern_concrete"):
                fc = (4, 6, 3, 7, 5)
            else:
                fc = (3, 5, 2, 4, 6)
            floors = fc[rank_j % len(fc)]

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


def _populate_street_props(
    lanes_out: Sequence[Mapping[str, Any]],
    checker: _SceneSpatialChecker,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Place curbside street trees, streetlamps, bollards, and fire hydrants clear of roads & crosswalks."""
    trees_out: list[dict[str, Any]] = []
    streetlamps_out: list[dict[str, Any]] = []
    bollards_out: list[dict[str, Any]] = []
    hydrants_out: list[dict[str, Any]] = []
    placed_props: list[tuple[float, float]] = []

    def _can_place(px: float, py: float, road_m: float, junc_m: float, cw_m: float, min_prop_d2: float) -> bool:
        return (
            checker.clear_of_roads_and_junctions(px, py, road_m, junc_m)
            and checker.clear_of_buildings(px, py)
            and checker.clear_of_crosswalks(px, py, margin=cw_m)
            and all((px - ox) ** 2 + (py - oy) ** 2 >= min_prop_d2 for ox, oy in placed_props)
        )

    for ln in lanes_out:
        if int(ln.get("lane_index", 0)) != 0:
            continue
        r_pts = ln["shape"]
        lane_w = float(ln["width_m"])
        seg_len = float(ln["length_m"])
        if len(r_pts) < 2 or seg_len < 20.0:
            continue
        edge_id = str(ln["edge_id"])
        cum_s, next_lamp_s, next_tree_s, next_hyd_s = 0.0, 14.0, 13.0, 28.0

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
                if _can_place(lx, ly, 0.90, 12.5, 2.0, 64.0):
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
                if _can_place(trx, try_y, 1.55, 14.0, 2.6, 38.0):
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
                    if _can_place(hx, hy, 0.80, 12.0, 2.0, 25.0):
                        placed_props.append((hx, hy))
                        hydrants_out.append({"id": f"hydrant_{len(hydrants_out)}", "xy": [round(hx, 3), round(hy, 3)]})
                next_hyd_s += 55.0

            cum_s += ds

        # Corner bollards near approach mouths
        ex_b, ey_b = float(r_pts[-1][0]), float(r_pts[-1][1])
        sx_b, sy_b = float(r_pts[-2][0]), float(r_pts[-2][1])
        ds_b = math.hypot(ex_b - sx_b, ey_b - sy_b)
        if ds_b > 1.0:
            tx_b, ty_b = (ex_b - sx_b) / ds_b, (ey_b - sy_b) / ds_b
            rx_b, ry_b = ty_b, -tx_b
            for back_m in (6.8, 9.2):
                bx_p = ex_b - tx_b * back_m + rx_b * (0.5 * lane_w + 0.90)
                by_p = ey_b - ty_b * back_m + ry_b * (0.5 * lane_w + 0.90)
                if _can_place(bx_p, by_p, 0.75, 10.5, 1.8, 3.2):
                    placed_props.append((bx_p, by_p))
                    bollards_out.append({"id": f"bollard_{len(bollards_out)}", "xy": [round(bx_p, 3), round(by_p, 3)]})

    return trees_out, streetlamps_out, bollards_out, hydrants_out


def _populate_parks(
    junctions_out: Sequence[Mapping[str, Any]],
    junc_radii: Mapping[str, float],
    bounds: tuple[float, float, float, float],
    checker: _SceneSpatialChecker,
    trees_out: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Populate corner pocket parks and courtyard green lots with trees, shrubs, and benches."""
    parks_out: list[dict[str, Any]] = []
    benches_out: list[dict[str, Any]] = []
    shrubs_out: list[dict[str, Any]] = []

    for j_item in junctions_out:
        jx_p, jy_p = float(j_item["coord_xy"][0]), float(j_item["coord_xy"][1])
        j_rad_p = junc_radii.get(str(j_item["id"]), 9.0)
        pk_off = 19.5 if j_rad_p <= 12.0 else (j_rad_p + 14.5)
        for sx_q, sy_q in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
            pcx, pcy = jx_p + sx_q * pk_off, jy_p + sy_q * pk_off
            fp_pk = _axis_aligned_rect(pcx, pcy, 14.0, 14.0)
            pk_chk = _quad_sample_points(pcx, pcy, fp_pk, include_midpoints=False)
            if (
                all(checker.clear_of_roads_and_junctions(sx, sy, 4.2, 13.5) for sx, sy in pk_chk)
                and all(checker.clear_of_buildings(sx, sy) for sx, sy in pk_chk)
                and all(not _point_in_polygon_2d(pcx, pcy, pk["footprint"]) for pk in parks_out)
            ):
                pk_idx = len(parks_out)
                parks_out.append({"id": f"park_{pk_idx}", "footprint": fp_pk})

                for t_k, (ox_t, oy_t) in enumerate(((sx_q * 3.2, sy_q * 2.8), (-sx_q * 2.6, sy_q * 3.4), (sx_q * 3.4, -sy_q * 2.6))):
                    hu = _hash01(f"pk_tree:{pk_idx}:{t_k}")
                    trees_out.append(
                        {
                            "id": f"park_tree_{len(trees_out)}",
                            "xy": [round(pcx + ox_t, 3), round(pcy + oy_t, 3)],
                            "z_base_m": 0.23,
                            "height_m": round(6.2 + 2.4 * hu, 2),
                            "canopy_radius_m": round(2.3 + 0.9 * hu, 2),
                            "seed": round(hu, 5),
                        }
                    )
                shrub_offs = ((-sx_q * 4.5, -sy_q * 4.5), (-sx_q * 1.5, -sy_q * 4.8), (-sx_q * 4.8, -sy_q * 1.5), (sx_q * 0.4, sy_q * 0.6), (sx_q * 4.6, sy_q * 0.2))
                for sh_k, (ox_s, oy_s) in enumerate(shrub_offs):
                    h_sh = _hash01(f"pk_sh:{pk_idx}:{sh_k}")
                    shrubs_out.append(
                        {
                            "id": f"shrub_{len(shrubs_out)}",
                            "xy": [round(pcx + ox_s, 3), round(pcy + oy_s, 3)],
                            "z_base_m": 0.23,
                            "radius_m": round(0.72 + 0.35 * h_sh, 2),
                        }
                    )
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

    min_nx, min_ny, max_nx, max_ny = bounds
    ix_pk = min_nx - 96.0
    while ix_pk <= max_nx + 96.0:
        iy_pk = min_ny - 96.0
        while iy_pk <= max_ny + 96.0:
            fp_ipk = _axis_aligned_rect(ix_pk, iy_pk, 16.0, 16.0)
            ipk_chk = _quad_sample_points(ix_pk, iy_pk, fp_ipk, include_midpoints=False)
            if (
                all(checker.clear_of_roads_and_junctions(sx, sy, 7.0, 20.0) for sx, sy in ipk_chk)
                and all(checker.clear_of_buildings(sx, sy) for sx, sy in ipk_chk)
                and all(not _point_in_polygon_2d(ix_pk, iy_pk, pk["footprint"]) for pk in parks_out)
                and all(
                    math.hypot(ix_pk - float(pk["footprint"][0][0]) - 7.0, iy_pk - float(pk["footprint"][0][1]) - 7.0) >= 20.0
                    for pk in parks_out
                )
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
                for ox_s, oy_s in ((-4.2, 3.2), (4.2, 3.2), (0.0, -3.5)):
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

    return parks_out, benches_out, shrubs_out


# =============================================================================
# Public Scene Builder Entrypoint
# =============================================================================


def build_blender_city_scene(
    network: RoadNetwork,
    *,
    is_signal_free: bool = True,
) -> dict[str, Any]:
    """Convert a `RoadNetwork` into the Blender `package['scene']` dictionary."""
    directed_pairs = {(ln.from_junction, ln.to_junction) for ln in network.lanes.values()}

    lanes_out: list[dict[str, Any]] = []
    road_segments: list[tuple[float, float, float, float, float]] = []
    for lid in sorted(network.lanes.keys()):
        ln = network.lanes[lid]
        pts = _downsample_polyline(ln.path.xy, step_m=5.0)
        lanes_out.append(
            {
                "lane_id": ln.lane_id,
                "edge_id": ln.edge_id,
                "lane_index": int(ln.lane_index),
                "width_m": round(float(ln.width_m), 3),
                "length_m": round(float(ln.length_m), 3),
                "has_opposing": bool((ln.to_junction, ln.from_junction) in directed_pairs),
                "shape": pts,
            }
        )
        hw = 0.5 * float(ln.width_m)
        for k in range(len(pts) - 1):
            road_segments.append((pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1], hw))

    internal_lanes_out = [
        {
            "lane_id": mov.movement_id,
            "width_m": round(float(network.lanes[mov.from_lane_id].width_m) if mov.from_lane_id in network.lanes else 3.5, 3),
            "shape": _downsample_polyline(mov.path.xy, step_m=1.0),
        }
        for mid in sorted(network.movements.keys())
        for mov in (network.movements[mid],)
    ]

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

        poly = (
            _build_multilane_junction_polygon(junc, network)
            if max_lanes_per_edge > 1
            else _build_junction_chamfered_polygon(jx, jy, half_road_w=lane_w, arm_setback=junc.radius_m)
        )
        junctions_out.append({"id": junc.junction_id, "coord_xy": [round(jx, 3), round(jy, 3)], "polygon": poly})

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
            ) or ["S"]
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
            crosswalks_out.extend(_synthesize_multilane_crosswalks(junc, network))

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

                sb_cx, sb_cy = ex - 0.80 * tx, ey - 0.80 * ty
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

                cand_movs = [
                    network.movements[mid]
                    for mid in junc.movement_ids
                    if mid in network.movements and network.movements[mid].from_lane_id == lid
                ]
                straight_m = [m for m in cand_movs if m.turn == "S"]
                rep_mov = straight_m[0] if straight_m else (cand_movs[0] if cand_movs else None)
                link_idx = mov_to_idx.get(rep_mov.movement_id, 0) if rep_mov is not None else 0

                # Mount poles on outer curb lanes (lane_index == 0) only so poles never sit in asphalt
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

    buildings_out: list[dict[str, Any]] = []
    checker = _SceneSpatialChecker(road_segments, junctions_out, junc_radii, crosswalks_out, buildings_out)
    bounds = tuple(float(v) for v in network.bounds)
    _populate_buildings(lanes_out, (bounds[0], bounds[1], bounds[2], bounds[3]), checker)
    trees_out, streetlamps_out, bollards_out, hydrants_out = _populate_street_props(lanes_out, checker)
    parks_out, benches_out, shrubs_out = _populate_parks(
        junctions_out, junc_radii, (bounds[0], bounds[1], bounds[2], bounds[3]), checker, trees_out
    )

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


__all__ = [
    "_hash01",
    "_quintic_smoothstep",
    "_ray_3d_clear_of_buildings",
    "_score_camera_sweep_occlusion",
    "_sightline_clear_of_buildings",
    "build_blender_city_scene",
]
