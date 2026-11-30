"""Unscripted weaving window selection & 3D-frustum-cleared camera pose solvers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
import math
from typing import Any

import numpy as np

from nextgen.env.network import RoadNetwork
from nextgen.viz.city_scene import _ray_3d_clear_of_buildings, _score_camera_sweep_occlusion

logger = logging.getLogger(__name__)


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
        up_az = math.atan2(-math.sin(yaw_in), -math.cos(yaw_in))
        approaches.append((lid, up_az, math.cos(up_az), math.sin(up_az)))

    if not approaches:
        ang = math.radians(-135.0)
        return ang, (math.cos(ang), math.sin(ang))

    scores = [0.0 for _ in approaches]
    step_stride = max(1, (i_end - i_start) // 120)
    for k in range(max(0, i_start), min(len(frames), i_end), step_stride):
        for v in frames[k].get("vehicles") or ():
            dx, dy = float(v["x"]) - jx, float(v["y"]) - jy
            d = math.hypot(dx, dy)
            if d < 5.0 or d > 72.0:
                continue
            vyaw = float(v.get("yaw", 0.0))
            if (-dx * math.cos(vyaw) - dy * math.sin(vyaw)) / max(d, 1e-6) < 0.45:
                continue
            ux_v, uy_v = dx / d, dy / d
            w_v = 1.0 + (2.4 if (weight_stopped and float(v.get("v", 0.0)) < 2.0) else 0.0)
            best_a = max(range(len(approaches)), key=lambda i: ux_v * approaches[i][2] + uy_v * approaches[i][3])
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
    """Find the cleanest 3D-frustum-cleared oblique camera azimuth along the busiest street canyon."""
    jx, jy = float(junc_xy[0]), float(junc_xy[1])
    ordered_corridors = [primary_up_az] + [
        az
        for az in all_up_azimuths
        if abs(math.atan2(math.sin(az - primary_up_az), math.cos(az - primary_up_az))) > 0.25
    ]
    # Small oblique offsets keep foreground corner roofs out of the bottom corners of the frame
    oblique_offsets_deg = (-14.0, 14.0, -18.0, 18.0, -10.0, 10.0, -23.0, 23.0)
    half_sw = 0.5 * math.radians(sweep_deg)

    best_key: tuple[int, float, int, int] | None = None
    best_az = primary_up_az - math.radians(14.0)
    best_tgt = [
        round(jx + target_upstream_shift_m * math.cos(primary_up_az), 3),
        round(jy + target_upstream_shift_m * math.sin(primary_up_az), 3),
    ]
    best_occ = 999

    for cor_rank, cor_az in enumerate(ordered_corridors):
        tx = jx + target_upstream_shift_m * math.cos(cor_az)
        ty = jy + target_upstream_shift_m * math.sin(cor_az)
        for off_idx, off_deg in enumerate(oblique_offsets_deg):
            cand_az = math.atan2(math.sin(cor_az + math.radians(off_deg)), math.cos(cor_az + math.radians(off_deg)))
            sweep_azs = [cand_az + (-half_sw + 2.0 * half_sw * (k / 4.0)) for k in range(5)]
            # 16.5 deg matches a 30mm 16:9 lens lower frustum edge
            occ, worst_pen = _score_camera_sweep_occlusion(
                (tx, ty), 1.05, sweep_azs, standoff_m, height_m, buildings, lower_margin_deg=16.5, clearance_z_m=1.5
            )
            score_key = (occ, round(worst_pen, 3), cor_rank, off_idx)
            if best_key is None or score_key < best_key:
                best_key, best_az, best_tgt, best_occ = score_key, cand_az, [round(tx, 3), round(ty, 3)], occ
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
    """Select the richest continuous weaving window & solve 3D-cleared hero camera poses."""
    frames = list(trace_dict.get("frames") or ())
    if len(frames) < 2:
        raise ValueError("Trace must have at least 2 frames.")

    sim_times = np.array([float(fr["t"]) for fr in frames], dtype=np.float64)
    sim_dt = max(1e-3, float(np.median(np.diff(sim_times))))
    win_steps = max(2, int(round(clip_duration_s / sim_dt)))

    if focus_junction_id is not None:
        if focus_junction_id not in network.junctions:
            msg = f"Unknown focus_junction_id {focus_junction_id!r}; available junctions: {sorted(network.junctions)}"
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
            near_v = core_v = moving_core_v = 0
            approach_quads: set[int] = set()
            for v in fr.get("vehicles") or ():
                dx, dy = float(v["x"]) - jx, float(v["y"]) - jy
                d = math.hypot(dx, dy)
                if d <= near_r:
                    near_v += 1
                    if d <= core_r:
                        core_v += 1
                        if float(v.get("v", 0.0)) >= 2.0:
                            moving_core_v += 1
                        approach_quads.add(int(((math.atan2(dy, dx) + math.pi) / (0.5 * math.pi))) % 4)

            score = 0.55 * near_v + 2.2 * core_v + 1.6 * moving_core_v
            if len(approach_quads) >= 2 and core_v >= 2:
                score += 4.8 * len(approach_quads)
            # Penalize empty frames so 24s clips don't pick brief bursts followed by dead air
            if near_v == 0:
                score -= 8.0
            elif core_v == 0:
                score -= 1.5

            if prefer_pedestrians:
                crossing_p = curb_p = 0
                for p in fr.get("pedestrians") or ():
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

        if len(frames) <= win_steps:
            tot = float(np.sum(per_step_score))
            if tot > best_score:
                best_score, best_jid, best_i_start = tot, junc.junction_id, 0
                best_t0 = float(sim_times[0])
                best_peak_t = float(sim_times[int(np.argmax(per_step_score))])
        else:
            csum = np.concatenate([[0.0], np.cumsum(per_step_score)])
            win_sums = csum[win_steps:] - csum[:-win_steps]
            start_min = int(np.searchsorted(sim_times, sim_times[0] + 4.0))
            best_i = (start_min + int(np.argmax(win_sums[start_min:]))) if start_min < win_sums.size - 1 else int(np.argmax(win_sums))
            tot = float(win_sums[best_i])
            if tot > best_score:
                best_score, best_jid, best_i_start = tot, junc.junction_id, best_i
                best_t0 = float(sim_times[best_i])
                sub_scores = per_step_score[best_i : best_i + win_steps]
                best_peak_t = float(sim_times[best_i + int(np.argmax(sub_scores))])

    j_sel = network.junctions[best_jid]
    fx, fy = float(j_sel.xy[0]), float(j_sel.xy[1])
    t_end = min(float(sim_times[-1]), best_t0 + float(clip_duration_s))
    t_start = max(float(sim_times[0]), t_end - float(clip_duration_s))
    i_end = min(len(frames), best_i_start + win_steps)

    buildings = list(city_scene.get("buildings") or ())
    cand_azimuths = (math.radians(-135.0), math.radians(-45.0), math.radians(45.0), math.radians(135.0))
    best_az = min(
        cand_azimuths,
        key=lambda az: _score_camera_sweep_occlusion(
            (fx, fy), 1.0, (az,), aerial_standoff_m, aerial_height_m, buildings, lower_margin_deg=7.5
        ),
    )

    busiest_up_az, _ = _find_busiest_incoming_approach(frames, j_sel, network, best_i_start, i_end)
    all_up_azs = [
        math.atan2(-math.sin(float(ln.path.yaw[-1])), -math.cos(float(ln.path.yaw[-1])))
        for lid in sorted(j_sel.incoming_lane_ids)
        if (ln := network.lanes.get(lid)) is not None and ln.path.xy.shape[0] >= 2
    ]

    # Scale standoff/height proportionally for wide multi-lane junctions while keeping elevation in 32-38 deg
    j_rad_sel = float(j_sel.radius_m)
    j_cam_scale = 1.0 if j_rad_sel <= 12.0 else max(1.0, j_rad_sel / 11.5)
    app_standoff = (35.5 if prefer_pedestrians else 45.5) * j_cam_scale
    base_app_h = 25.0 if prefer_pedestrians else 32.5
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


def _cluster_junctions_by_axis(juncs: Sequence[Any], *, group_axis: int, tol_m: float = 6.0) -> list[list[Any]]:
    """Group collinear intersections along shared Y (`group_axis=1`) or shared X (`group_axis=0`)."""
    other_axis = 1 - group_axis
    groups: list[list[Any]] = []
    for j in sorted(juncs, key=lambda item: (float(item.xy[group_axis]), float(item.xy[other_axis]))):
        placed = False
        for grp in groups:
            if abs(float(j.xy[group_axis]) - float(grp[0].xy[group_axis])) <= tol_m:
                grp.append(j)
                placed = True
                break
        if not placed:
            groups.append([j])
    for grp in groups:
        grp.sort(key=lambda item: float(item.xy[other_axis]))
    groups.sort(key=lambda grp: float(np.mean([float(item.xy[group_axis]) for item in grp])))
    return groups


def select_city_corridor_window(
    trace_dict: Mapping[str, Any],
    network: RoadNetwork,
    city_scene: Mapping[str, Any],
    *,
    clip_duration_s: float = 24.0,
) -> dict[str, Any]:
    """Select the richest straight multi-intersection arterial corridor & open-canyon drone path."""
    frames = list(trace_dict.get("frames") or ())
    if len(frames) < 2:
        raise ValueError("Trace must have at least 2 frames.")

    sim_times = np.array([float(fr["t"]) for fr in frames], dtype=np.float64)
    sim_dt = max(1e-3, float(np.median(np.diff(sim_times))))
    win_steps = max(2, int(round(clip_duration_s / sim_dt)))

    juncs = sorted(network.intersections, key=lambda j: j.junction_id)
    if not juncs:
        raise ValueError("Network has no intersections.")

    # Prefer interior arterials (flanked by blocks on both sides) so wide shots don't face the map edge
    arterials_tagged: list[tuple[list[Any], bool]] = []
    if len(juncs) == 1:
        arterials_tagged.append(([juncs[0]], False))
    else:
        for group_axis in (1, 0):
            groups = _cluster_junctions_by_axis(juncs, group_axis=group_axis)
            for idx_g, grp in enumerate(groups):
                if len(grp) >= 2:
                    is_int = (len(groups) >= 3) and (0 < idx_g < len(groups) - 1)
                    arterials_tagged.append((grp[:3], is_int))
                    if len(grp) > 3:
                        arterials_tagged.append((grp[-3:], is_int))
        if not arterials_tagged:
            j0 = juncs[0]
            ordered = sorted(juncs, key=lambda item: math.hypot(item.xy[0] - j0.xy[0], item.xy[1] - j0.xy[1]))
            arterials_tagged.append((ordered[: min(3, len(ordered))], False))

    junc_activity: dict[str, np.ndarray] = {}
    for j in juncs:
        jx, jy = float(j.xy[0]), float(j.xy[1])
        arr = np.zeros((len(frames),), dtype=np.float64)
        for idx, fr in enumerate(frames):
            moving_n = near_n = 0
            for v in fr.get("vehicles") or ():
                if math.hypot(float(v["x"]) - jx, float(v["y"]) - jy) <= 44.0:
                    near_n += 1
                    if float(v.get("v", 0.0)) >= 2.5:
                        moving_n += 1
            arr[idx] = 0.6 * near_n + 2.0 * moving_n
        junc_activity[j.junction_id] = arr

    interior_cands = [
        (line, is_int)
        for line, is_int in arterials_tagged
        if is_int and sum(float(np.sum(junc_activity[j.junction_id])) for j in line) > 0.0
    ]
    eval_arterials = interior_cands if interior_cands else arterials_tagged

    best_score = -float("inf")
    best_line, best_is_interior = eval_arterials[0]
    best_t0 = float(sim_times[0])
    best_peak_t = float(sim_times[min(len(sim_times) - 1, win_steps // 2)])

    for line, is_int in eval_arterials:
        stack = np.vstack([junc_activity[j.junction_id] for j in line])
        n_active_j = np.sum(stack >= 2.5, axis=0)
        step_s = np.sum(stack, axis=0) + 6.5 * np.maximum(0.0, n_active_j - 1.0)
        if len(line) >= 3:
            step_s = step_s * 1.10

        if len(frames) <= win_steps:
            tot = float(np.sum(step_s))
            if tot > best_score:
                best_score, best_line, best_is_interior = tot, line, is_int
                best_t0 = float(sim_times[0])
                best_peak_t = float(sim_times[int(np.argmax(step_s))])
        else:
            csum = np.concatenate([[0.0], np.cumsum(step_s)])
            win_sums = csum[win_steps:] - csum[:-win_steps]
            start_min = int(np.searchsorted(sim_times, sim_times[0] + 6.0))
            best_i = (start_min + int(np.argmax(win_sums[start_min:]))) if start_min < win_sums.size - 1 else int(np.argmax(win_sums))
            tot = float(win_sums[best_i])
            if tot > best_score:
                best_score, best_line, best_is_interior = tot, line, is_int
                best_t0 = float(sim_times[best_i])
                sub = step_s[best_i : best_i + win_steps]
                best_peak_t = float(sim_times[best_i + int(np.argmax(sub))])

    # Orient from the tighter-spaced end so J0 sits above the bottom HUD bar while J1/J2 fill upper thirds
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
    back_az = math.atan2(-uy, -ux)

    if len(best_line) >= 2:
        d_first_pair = math.hypot(best_line[1].xy[0] - fx0, best_line[1].xy[1] - fy0)
        tgt_along = min(cor_len * 0.36, d_first_pair * 0.40)
        tx, ty = fx0 + tgt_along * ux, fy0 + tgt_along * uy
        cor_standoff = max(108.0, min(136.0, tgt_along + 76.0))
        cor_height = round(cor_standoff * math.tan(math.radians(28.0)) + 1.2, 2)
    else:
        tx, ty, cor_standoff, cor_height = fx0, fy0, 88.0, 56.0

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
            (tx, ty), 1.2, (az - math.radians(4.0), az, az + math.radians(4.0)),
            cor_standoff, cor_height, buildings, lower_margin_deg=7.5,
        )
        j0_blocked = sum(
            1
            for d_ang in (math.radians(-4.0), 0.0, math.radians(4.0))
            if not _ray_3d_clear_of_buildings(
                (tx + cor_standoff * math.cos(az + d_ang), ty + cor_standoff * math.sin(az + d_ang), cor_height),
                (fx0, fy0, 1.0),
                buildings,
                clearance_z_m=1.0,
            )
        )
        return (j0_blocked, occ_sw, round(pen_sw, 3))

    best_az = min(cand_azs, key=_score_corridor_az)
    pan_dx, pan_dy = ux * 5.0, uy * 5.0
    t_end = min(float(sim_times[-1]), best_t0 + float(clip_duration_s))
    t_start = max(float(sim_times[0]), t_end - float(clip_duration_s))

    return {
        "junction_id": best_line[0].junction_id,
        "corridor_junction_ids": [j.junction_id for j in best_line],
        "is_interior_arterial": bool(best_is_interior),
        "center_xy": [round(0.5 * (fx0 + fx1), 3), round(0.5 * (fy0 + fy1), 3)],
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


def _junc_approach_tls_links(junc: Any, network: RoadNetwork) -> list[tuple[str, float, float, float, int]]:
    """Return `(lane_id, up_az_rad, ux_up, uy_up, tls_link_index)` for each incoming curb approach."""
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
    ] or [lid for lid in sorted(junc.incoming_lane_ids) if lid in network.lanes]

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
    """Boolean mask of window start indices `[i, i + win_steps)` containing a real G -> Y -> R transition."""
    n = len(aspects)
    n_wins = max(1, n - win_steps + 1)
    mask = np.zeros((n_wins,), dtype=bool)
    if n < 3:
        return mask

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
        prev_k = y_start - 1
        while prev_k >= 0 and aspects[prev_k] == "":
            prev_k -= 1
        next_k = y_end + 1
        while next_k < n and aspects[next_k] == "":
            next_k += 1
        if prev_k >= 0 and next_k < n and aspects[prev_k] == "G" and aspects[next_k] == "R":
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
    """Pick the best shared `(junction_id, t_start_s)` + locked 34-38 deg pose with a real G->Y->R cycle."""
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
    gyr_masks_by_junc: dict[str, list[tuple[float, int, np.ndarray]]] = {}

    for junc in sorted(network.intersections, key=lambda j: j.junction_id):
        jx, jy = float(junc.xy[0]), float(junc.xy[1])
        approaches = _junc_approach_tls_links(junc, network)
        if not approaches:
            continue
        n_app = len(approaches)

        d_scores = np.zeros((t_grid.size,), dtype=np.float64)
        s_junc_scores = np.zeros((t_grid.size,), dtype=np.float64)
        app_stopped = np.zeros((n_app, t_grid.size), dtype=np.float64)
        app_moving = np.zeros((n_app, t_grid.size), dtype=np.float64)

        for k in range(t_grid.size):
            near_s = stopped_s = 0
            for v in frames_s[int(idx_s[k])].get("vehicles") or ():
                dx, dy = float(v["x"]) - jx, float(v["y"]) - jy
                d = math.hypot(dx, dy)
                if d <= 62.0:
                    near_s += 1
                    spd = float(v.get("v", 0.0))
                    if spd < 1.5:
                        stopped_s += 1
                    if d >= 5.0:
                        vyaw = float(v.get("yaw", 0.0))
                        if (-dx * math.cos(vyaw) - dy * math.sin(vyaw)) / max(d, 1e-6) >= 0.45:
                            ux_v, uy_v = dx / d, dy / d
                            best_a = max(range(n_app), key=lambda i: ux_v * approaches[i][2] + uy_v * approaches[i][3])
                            if ux_v * approaches[best_a][2] + uy_v * approaches[best_a][3] > 0.72:
                                if spd < 1.8:
                                    app_stopped[best_a, k] += 1.0
                                else:
                                    app_moving[best_a, k] += 1.0

            near_d = moving_d = 0
            for v in frames_d[int(idx_d[k])].get("vehicles") or ():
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
                aspects, win_steps, min_green_steps=min_green_steps, min_red_steps=min_red_steps
            )
            j_masks.append((up_az, link_idx, gyr_mask))

            s_term = s_junc_scores + 2.2 * app_stopped[a_i] + 1.1 * app_moving[a_i]
            scores = np.sqrt(np.maximum(0.0, s_term) * np.maximum(0.0, d_scores)) + 0.35 * (s_term + d_scores)

            if t_grid.size <= win_steps:
                tot = float(np.sum(scores))
                pk_t = float(t_grid[int(np.argmax(scores))])
                if bool(gyr_mask[0]) and tot > best_gyr_score:
                    best_gyr_score = tot
                    best_gyr_pick = (junc.junction_id, 0, float(t_grid[0]), pk_t, up_az, link_idx)
                if tot > best_any_score:
                    best_any_score = tot
                    best_any_pick = (junc.junction_id, 0, float(t_grid[0]), pk_t, up_az, link_idx)
            else:
                csum = np.concatenate([[0.0], np.cumsum(scores)])
                win_sums = csum[win_steps:] - csum[:-win_steps]
                start_min = int(np.searchsorted(t_grid, t_common_lo + 6.0))
                if start_min >= win_sums.size:
                    start_min = 0

                valid_gyr = np.nonzero(gyr_mask[start_min:])[0] + start_min
                if valid_gyr.size == 0:
                    valid_gyr = np.nonzero(gyr_mask)[0]
                if valid_gyr.size > 0:
                    best_i_g = int(valid_gyr[int(np.argmax(win_sums[valid_gyr]))])
                    tot_g = float(win_sums[best_i_g])
                    if tot_g > best_gyr_score:
                        best_gyr_score = tot_g
                        pk_g = float(t_grid[best_i_g + int(np.argmax(scores[best_i_g : best_i_g + win_steps]))])
                        best_gyr_pick = (junc.junction_id, best_i_g, float(t_grid[best_i_g]), pk_g, up_az, link_idx)

                best_i_a = start_min + int(np.argmax(win_sums[start_min:]))
                tot_a = float(win_sums[best_i_a])
                if tot_a > best_any_score:
                    best_any_score = tot_a
                    pk_a = float(t_grid[best_i_a + int(np.argmax(scores[best_i_a : best_i_a + win_steps]))])
                    best_any_pick = (junc.junction_id, best_i_a, float(t_grid[best_i_a]), pk_a, up_az, link_idx)

        gyr_masks_by_junc[junc.junction_id] = j_masks

    has_gyr = best_gyr_pick is not None
    if best_gyr_pick is not None:
        best_jid, best_i_start, best_t0, best_peak_t, queued_up_az, best_link_idx = best_gyr_pick
        best_score = best_gyr_score
    elif best_any_pick is not None:
        # Refuse to silently show a frozen-red signal phase on full-length clips
        if clip_duration_s >= 18.0 and any(bool(fr.get("tls")) for fr in frames_s):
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

    j_sel = network.junctions[best_jid]
    fx, fy = float(j_sel.xy[0]), float(j_sel.xy[1])
    win_idx_clamped = min(best_i_start, max(0, len(t_grid) - win_steps))
    if has_gyr:
        cycling_up_azs = [
            az for az, _, g_mask in gyr_masks_by_junc.get(best_jid, ())
            if win_idx_clamped < g_mask.size and bool(g_mask[win_idx_clamped])
        ]
        all_up_azs = cycling_up_azs or [queued_up_az]
    else:
        all_up_azs = [queued_up_az]

    buildings = list(city_scene.get("buildings") or ())
    split_standoff, split_height = 47.0, 34.5  # atan2(33.5, 47.0) = 35.5 deg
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


def _active_camera_xyz_for_frame(
    hero_focus: Mapping[str, Any],
    cam_mode: str,
    frame_idx: int,
    frame_count: int,
    fps: int,
) -> tuple[float, float, float]:
    """Compute world-space 3D camera position at `frame_idx` matching `blender_render._setup_camera_rig`."""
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


__all__ = [
    "_active_camera_xyz_for_frame",
    "select_city_corridor_window",
    "select_peak_weaving_window",
    "select_synchronized_split_window",
]
