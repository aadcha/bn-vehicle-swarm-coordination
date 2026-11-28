"""Causal per-intersection V2V/V2X candidate graph & strict-DAG orientation for CS 238 DBN (v2.2).

Single unified candidate-graph extractor used identically at train and test time for:
- Vehicle-vehicle `CONFLICT` edges (crossing, merging, AND diverging 1-to-3 lane fans) using
  exact `±L/2` `from_lane`/`to_lane`-extended swept-OBB `ConflictZone` intervals.
- Vehicle-vehicle `FOLLOW` edges (same-approach, non-primary cross-stub chains, and corridor).
- Crosswalk `PEDESTRIAN` root nodes (`priority = +inf`) using exact `CrosswalkConflictTable`
  geometry with zero hard-coded curb-deletion overrides.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import logging
import math
from typing import Any
import weakref

import numpy as np
import torch

from nextgen.env.geometry import (
    ConflictType, ConflictZone, GRAVITY_MPS2,
    compute_movement_conflict_zone, compute_polyline_vcap_profile, jerk_stopping_distance,
)
from nextgen.env.network import Movement, RoadNetwork
from nextgen.env.pedestrians import CrosswalkConflictTable, PedestrianV2XState, get_crosswalk_conflict_table
from nextgen.env.simulator import VehicleV2VState

logger = logging.getLogger(__name__)

DBN_GRAPH_SCHEMA_VERSION: str = "v2.2"
R_COMM_DEFAULT_M: float = 90.0
NODE_TYPE_VEHICLE, NODE_TYPE_PEDESTRIAN = 0, 1
EDGE_TYPE_CONFLICT, EDGE_TYPE_FOLLOW, EDGE_TYPE_PEDESTRIAN = 0, 1, 2
EDGE_TYPE_NAMES: tuple[str, ...] = ("CONFLICT", "FOLLOW", "PEDESTRIAN")
CONFLICT_SUBTYPE_NONE, CONFLICT_SUBTYPE_CROSSING, CONFLICT_SUBTYPE_MERGING, CONFLICT_SUBTYPE_DIVERGING = 0, 1, 2, 3

N_TIME_BINS: int = 7
TIME_BIN_OFFSETS_S: tuple[float, ...] = (-1.2, -0.5, 0.0, 0.6, 1.4, 2.6, 4.5)
TIME_BIN_EDGES_S: tuple[float, ...] = (-0.85, -0.25, 0.30, 1.00, 2.00, 3.55)
_TIME_BIN_OFFSETS_NP: np.ndarray = np.asarray(TIME_BIN_OFFSETS_S, dtype=np.float32)

NODE_FEAT_DIM, EDGE_FEAT_DIM = 23, 22
PRIORITY_LANE_EPS: float = 1e-2
PRIORITY_IN_ZONE_BONUS, PRIORITY_WAIT_RATE_PER_S, PRIORITY_WAIT_MAX_S = 5.0, 0.20, 15.0


@dataclass(frozen=True)
class PedestrianV2VState:
    """Causal crosswalk pedestrian state (root node, `node_type == 1`)."""

    id: str
    x: float
    y: float
    yaw: float
    v: float
    junction_id: str
    crosswalk_id: str
    dist_to_conflict: float = 0.0
    free_eta: float = 0.0
    conflict_duration_s: float = 2.5
    a: float = 0.0
    L: float = 0.6
    W: float = 0.6
    v_max: float = 1.6
    node_type: int = NODE_TYPE_PEDESTRIAN


def _as_pedestrian_v2x(ped: PedestrianV2XState | PedestrianV2VState, cw_table: CrosswalkConflictTable) -> PedestrianV2XState:
    """Convert `PedestrianV2VState` to canonical `PedestrianV2XState`, failing loudly on unknown crosswalk."""
    if isinstance(ped, PedestrianV2XState):
        return ped
    cw = cw_table.crosswalks.get(ped.crosswalk_id)
    if cw is None:
        logger.error("Pedestrian %r references unknown crosswalk_id %r.", ped.id, ped.crosswalk_id)
        raise ValueError(f"Unknown crosswalk_id {ped.crosswalk_id!r} for pedestrian {ped.id!r}.")
    x0, y0, x1, y1 = float(cw.start_xy[0]), float(cw.start_xy[1]), float(cw.end_xy[0]), float(cw.end_xy[1])
    dx, dy = x1 - x0, y1 - y0
    cw_len = math.hypot(dx, dy)
    if cw_len <= 1e-6:
        raise ValueError(f"Degenerate zero-length crosswalk {ped.crosswalk_id!r}.")
    tx, ty = dx / cw_len, dy / cw_len
    direction = 1 if (math.cos(float(ped.yaw)) * tx + math.sin(float(ped.yaw)) * ty) >= 0.0 else -1
    u_proj = ((float(ped.x) - x0) * tx + (float(ped.y) - y0) * ty) if direction == 1 else ((x1 - float(ped.x)) * tx + (y1 - float(ped.y)) * ty)
    is_cross = float(ped.dist_to_conflict) <= 0.0 and float(ped.free_eta) <= 1e-6
    state_name = "crossing" if is_cross else ("waiting_curb" if float(ped.v) <= 0.1 else "approaching_curb")
    return PedestrianV2XState(
        id=ped.id, x=float(ped.x), y=float(ped.y), yaw=float(ped.yaw), v=float(ped.v),
        v_walk=max(0.5, float(ped.v_max)), crosswalk_id=ped.crosswalk_id, junction_id=ped.junction_id,
        state=state_name, direction=direction,  # type: ignore[arg-type]
        u_along_crosswalk=max(0.0, min(cw_len, u_proj)) if is_cross else -max(0.0, float(ped.dist_to_conflict)),
        crosswalk_len=cw_len, radius_m=0.5 * max(0.2, float(ped.L)), lat_offset_m=0.0,
        est_time_to_step_off_s=0.0 if is_cross else max(0.0, float(ped.free_eta)), wait_elapsed_s=0.0,
    )


_EXT_CONFLICT_CACHE: weakref.WeakKeyDictionary[RoadNetwork, dict[tuple[str, str], ConflictZone]] = weakref.WeakKeyDictionary()


def get_extended_conflict_table(
    network: RoadNetwork, *, vehicle_length_m: float = 4.5, vehicle_width_m: float = 1.85, sample_ds: float = 0.30
) -> dict[tuple[str, str], ConflictZone]:
    """Return cached exact `±L/2` adjacent-lane-extended `ConflictZone` lookup for `network`."""
    cached = _EXT_CONFLICT_CACHE.get(network)
    if cached is not None:
        return cached
    table: dict[tuple[str, str], ConflictZone] = {}
    for junc in network.junctions.values():
        if len(junc.movement_ids) < 2:
            continue
        j_movs = [network.movements[mid] for mid in junc.movement_ids]
        for i in range(len(j_movs) - 1):
            ma = j_movs[i]
            fl_a, tl_a = network.lanes.get(ma.from_lane_id), network.lanes.get(ma.to_lane_id)
            for k in range(i + 1, len(j_movs)):
                mb = j_movs[k]
                ctype: ConflictType = "diverging" if ma.from_lane_id == mb.from_lane_id else ("merging" if ma.to_lane_id == mb.to_lane_id else "crossing")
                fl_b, tl_b = network.lanes.get(mb.from_lane_id), network.lanes.get(mb.to_lane_id)
                cz = compute_movement_conflict_zone(
                    ma.movement_id, ma.path, mb.movement_id, mb.path, conflict_type=ctype,
                    length_m=vehicle_length_m, width_m=vehicle_width_m, sample_ds=sample_ds,
                    from_path_a=fl_a.path if fl_a is not None else None, to_path_a=tl_a.path if tl_a is not None else None,
                    from_path_b=fl_b.path if fl_b is not None else None, to_path_b=tl_b.path if tl_b is not None else None,
                )
                if cz is None:
                    continue
                table[(cz.movement_a, cz.movement_b)] = cz
                table[(cz.movement_b, cz.movement_a)] = ConflictZone(
                    cz.movement_b, cz.movement_a, cz.conflict_type,
                    cz.s_enter_b, cz.s_exit_b, cz.s_enter_a, cz.s_exit_a, cz.conflict_xy,
                )
    _EXT_CONFLICT_CACHE[network] = table
    return table


def movement_curve_speed_mps(
    mov: Movement | None, v_max_mps: float, *, mu_lat: float = 0.65, lat_mu_fraction: float = 0.80
) -> float:
    """Compute minimum physical lateral-friction curve speed ceiling inside a junction movement."""
    if mov is None:
        return max(1.0, float(v_max_mps))
    v_lim = max(0.5, min(float(v_max_mps), float(mov.speed_limit_mps)))
    profile = compute_polyline_vcap_profile(mov.path, v_lim, max(0.5, 0.55 * float(mu_lat) * GRAVITY_MPS2), mu_lat=mu_lat, lat_mu_fraction=lat_mu_fraction)
    return max(0.5, float(profile.min()))


def compute_route_curve_lookahead(
    st: VehicleV2VState, network: RoadNetwork, *, horizon_m: float = 45.0, mu_lat: float = 0.65, lat_mu_fraction: float = 0.80
) -> tuple[float, float, float]:
    """Compute ego-local static route curvature ceiling over `[0, horizon_m]` across current lane + upcoming movements."""
    h_m, v_max = max(1.0, float(horizon_m)), max(0.5, float(st.v_max))
    v_cur_lim = max(0.5, min(v_max, float(st.speed_limit)))
    a_brk = max(0.5, min(0.55 * abs(float(st.a_min)), 0.55 * float(mu_lat) * GRAVITY_MPS2))

    slices: list[tuple[Any, float, float, float, float]] = []
    d_cursor, next_lane_id, cur_mov_covered = 0.0, None, None
    if st.in_junction and st.current_movement_id is not None:
        if st.current_movement_id not in network.movements:
            raise ValueError(f"Unknown current_movement_id {st.current_movement_id!r} for {st.id!r}.")
        mov0 = network.movements[st.current_movement_id]
        s0 = max(0.0, min(mov0.length_m, -float(st.dist_to_junction) if math.isfinite(st.dist_to_junction) else 0.0))
        s1 = min(mov0.length_m, s0 + h_m)
        slices.append((mov0.path, min(v_max, float(mov0.speed_limit_mps)), s0, s1, -s0))
        d_cursor, next_lane_id, cur_mov_covered = s1 - s0, mov0.to_lane_id, mov0.movement_id
    elif st.current_lane_id is not None:
        if st.current_lane_id not in network.lanes:
            raise ValueError(f"Unknown current_lane_id {st.current_lane_id!r} for {st.id!r}.")
        lane0 = network.lanes[st.current_lane_id]
        s0 = max(0.0, min(lane0.length_m, lane0.length_m - float(st.dist_to_junction))) if (math.isfinite(st.dist_to_junction) and st.dist_to_junction >= 0.0) else lane0.path.project(float(st.x), float(st.y))[0]
        s1 = min(lane0.length_m, s0 + h_m)
        slices.append((lane0.path, min(v_max, float(lane0.speed_limit_mps)), s0, s1, -s0))
        d_cursor = s1 - s0

    up_movs = [(r.movement_id, float(r.dist_to_junction)) for r in st.upcoming_junctions] if st.upcoming_junctions else ([(st.upcoming_movement_id, float(st.dist_to_junction))] if st.upcoming_movement_id is not None and math.isfinite(st.dist_to_junction) else [])
    for mid, d_start in up_movs:
        if mid == cur_mov_covered:
            continue
        if d_start >= h_m:
            break
        if mid not in network.movements:
            raise ValueError(f"Unknown upcoming movement_id {mid!r} for {st.id!r}.")
        mov_k = network.movements[mid]
        if d_start > d_cursor + 1e-3:
            mid_lid = next_lane_id if next_lane_id is not None else mov_k.from_lane_id
            if mid_lid in network.lanes:
                ml = network.lanes[mid_lid]
                seg_l = min(ml.length_m, min(d_start, h_m) - d_cursor)
                if seg_l > 1e-3:
                    slices.append((ml.path, min(v_max, float(ml.speed_limit_mps)), 0.0, seg_l, d_cursor))
            d_cursor = min(d_start, h_m)
        s0, s1 = max(0.0, -d_start), min(mov_k.length_m, h_m - d_start)
        if s1 > s0 + 1e-6:
            slices.append((mov_k.path, min(v_max, float(mov_k.speed_limit_mps)), s0, s1, d_start))
        d_cursor, next_lane_id = max(d_cursor, d_start + mov_k.length_m), mov_k.to_lane_id
        if d_cursor >= h_m:
            break
    if d_cursor < h_m - 1e-3 and next_lane_id is not None and next_lane_id in network.lanes:
        el = network.lanes[next_lane_id]
        s1 = min(el.length_m, h_m - d_cursor)
        if s1 > 1e-6:
            slices.append((el.path, min(v_max, float(el.speed_limit_mps)), 0.0, s1, d_cursor))

    v_cap_now, v_cap_ahead_min, dist_sharpest = v_cur_lim, v_cur_lim, h_m
    for path, v_lim_seg, s0, s1, d_off in slices:
        vc_grid = compute_polyline_vcap_profile(path, max(0.5, v_lim_seg), a_brk, mu_lat=mu_lat, lat_mu_fraction=lat_mu_fraction)
        s_grid = path.s
        i0, i1 = int(np.searchsorted(s_grid, s0, side="left")), int(np.searchsorted(s_grid, s1, side="right"))
        s_eval, v_eval = s_grid[i0:i1], vc_grid[i0:i1]
        if s_eval.size > 0:
            d_knots = np.maximum(0.0, d_off + s_eval)
            v_cap_now = min(v_cap_now, float(np.sqrt(v_eval * v_eval + 2.0 * a_brk * d_knots).min()))
            k_min = int(np.argmin(v_eval))
            if float(v_eval[k_min]) < v_cap_ahead_min - 1e-6:
                v_cap_ahead_min, dist_sharpest = float(v_eval[k_min]), float(d_knots[k_min])
        for ds_pt, vs_pt in ((max(0.0, d_off + s0), float(np.interp(s0, s_grid, vc_grid))), (max(0.0, d_off + s1), float(np.interp(s1, s_grid, vc_grid)))):
            v_cap_now = min(v_cap_now, math.sqrt(vs_pt * vs_pt + 2.0 * a_brk * ds_pt))
            if vs_pt < v_cap_ahead_min - 1e-6:
                v_cap_ahead_min, dist_sharpest = vs_pt, ds_pt
    return max(0.5, min(v_max, v_cap_now)), max(0.5, min(v_max, v_cap_ahead_min)), max(0.0, min(h_m, dist_sharpest))


def movement_conflict_ref_s(network: RoadNetwork, movement_id: str | None) -> float:
    """Static canonical conflict-zone entry arc-length `s_ref` along `movement_id`."""
    if movement_id is None:
        return 0.0
    if movement_id not in network.movements:
        raise ValueError(f"Unknown movement_id {movement_id!r} for network {network.name!r}.")
    enters = [
        float(cz.s_enter_a) if cz.movement_a == movement_id else float(cz.s_enter_b)
        for cz in network.conflicts_for_movement(movement_id)
        if cz.conflict_type in ("crossing", "merging") and movement_id in (cz.movement_a, cz.movement_b)
    ]
    return float(sum(enters) / len(enters)) if enters else 0.0


def analytical_free_eta(distance_m: float, v_mps: float, v_max_mps: float, a_max_mps2: float) -> float:
    """Exact 1D free-flow arrival time (seconds) accelerating at `a_max` up to `v_max`."""
    v0, vmax, amax, d = max(0.0, float(v_mps)), max(0.5, float(v_max_mps)), max(0.5, float(a_max_mps2)), float(distance_m)
    if d <= 0.0:
        return max(-4.0, d / max(v0, 2.0))
    if v0 >= vmax - 1e-6:
        return d / vmax
    t_acc = (vmax - v0) / amax
    d_acc = 0.5 * (v0 + vmax) * t_acc
    return ((-v0 + math.sqrt(max(0.0, v0 * v0 + 2.0 * amax * d))) / amax) if d <= d_acc else (t_acc + (d - d_acc) / vmax)


def compute_movement_free_eta_to_s(st: VehicleV2VState, mov: Movement | None, s_in_mov: float) -> float:
    """Causal free-flow ETA (s) to signed arc-length `s_in_mov` relative to movement start `s=0`."""
    v_app = max(0.5, min(float(st.v_max), float(st.speed_limit)))
    v_mov = movement_curve_speed_mps(mov, float(st.v_max)) if mov is not None else v_app
    s_rel = float(s_in_mov)
    if not st.in_junction:
        d_stop = float(st.dist_to_junction)
        if not math.isfinite(d_stop):
            raise ValueError(f"Vehicle {st.id!r} outside junction has non-finite dist_to_junction.")
        if s_rel <= 0.0:
            return analytical_free_eta(d_stop + s_rel, st.v, v_app, st.a_max)
        s_inside = min(s_rel, float(mov.length_m)) if mov is not None else s_rel
        s_past = max(0.0, s_rel - s_inside)
        v0, a_acc = max(0.0, float(st.v)), max(0.5, float(st.a_max))
        a_brk = max(0.5, min(0.55 * abs(float(st.a_min)), 0.55 * 0.65 * GRAVITY_MPS2))
        if v_mov >= v_app - 0.1 or d_stop <= 0.0:
            t_stop = analytical_free_eta(d_stop, v0, v_app, a_acc)
        else:
            v_peak = min(v_app, math.sqrt((a_brk * v0 * v0 + a_acc * v_mov * v_mov + 2.0 * a_acc * a_brk * d_stop) / (a_acc + a_brk)))
            if v0 >= v_mov:
                d_brk_min = (v0 * v0 - v_mov * v_mov) / (2.0 * a_brk)
                if d_stop <= d_brk_min:
                    t_stop = (v0 - math.sqrt(max(0.0, v0 * v0 - 2.0 * a_brk * d_stop))) / a_brk
                else:
                    d_acc = max(0.0, (v_peak * v_peak - v0 * v0) / (2.0 * a_acc))
                    d_brk = max(0.0, (v_peak * v_peak - v_mov * v_mov) / (2.0 * a_brk))
                    t_stop = (v_peak - v0) / a_acc + max(0.0, d_stop - d_acc - d_brk) / max(0.5, v_peak) + (v_peak - v_mov) / a_brk
            else:
                d_to_peak = max(0.0, (v_peak * v_peak - v0 * v0) / (2.0 * a_acc))
                if d_stop <= d_to_peak:
                    t_stop = (math.sqrt(v0 * v0 + 2.0 * a_acc * d_stop) - v0) / a_acc
                else:
                    d_brk = max(0.0, (v_peak * v_peak - v_mov * v_mov) / (2.0 * a_brk))
                    t_stop = (v_peak - v0) / a_acc + max(0.0, d_stop - d_to_peak - d_brk) / max(0.5, v_peak) + max(0.0, v_peak - v_mov) / a_brk
        return t_stop + (s_inside + s_past) / max(1.5, v_mov)
    return analytical_free_eta(s_rel - max(0.0, -float(st.dist_to_junction)), st.v, v_mov, st.a_max)


def compute_vehicle_reference_eta(st: VehicleV2VState, network: RoadNetwork) -> float:
    if not math.isfinite(st.dist_to_junction):
        raise ValueError(f"Vehicle {st.id!r} has non-finite dist_to_junction={st.dist_to_junction!r}.")
    mov = network.movements[st.upcoming_movement_id] if st.upcoming_movement_id is not None else None
    return compute_movement_free_eta_to_s(st, mov, movement_conflict_ref_s(network, st.upcoming_movement_id))


def compute_vehicle_priority_anchor(st: VehicleV2VState, network: RoadNetwork, *, waiting_age_s: float = 0.0) -> float:
    """Monotonic static-geometry + waiting-age priority anchor (NEVER penalizes yielding!)."""
    if not math.isfinite(st.dist_to_junction):
        raise ValueError(f"Vehicle {st.id!r} has non-finite dist_to_junction={st.dist_to_junction!r}.")
    s_ref = movement_conflict_ref_s(network, st.upcoming_movement_id)
    mov = network.movements[st.upcoming_movement_id] if st.upcoming_movement_id is not None else None
    v_app = max(2.0, min(float(st.v_max), float(st.speed_limit)))
    v_mov = max(2.0, movement_curve_speed_mps(mov, float(st.v_max))) if mov is not None else v_app
    d_stop = float(st.dist_to_junction)
    t_prog = (d_stop / v_app + float(s_ref) / v_mov) if d_stop >= 0.0 else ((float(s_ref) + d_stop) / v_mov)
    t_prog = max(-3.0, min(20.0, t_prog))
    in_zone = PRIORITY_IN_ZONE_BONUS if (st.in_junction or (d_stop + float(s_ref)) <= 0.0) else 0.0
    return float(-t_prog + in_zone + PRIORITY_WAIT_RATE_PER_S * min(max(0.0, float(waiting_age_s)), PRIORITY_WAIT_MAX_S))


def compute_conflict_overlap_matrix(
    tau_in_src: float, tau_out_src: float, tau_in_dst: float, tau_out_dst: float, edge_type: int, *, safety_margin_s: float = 0.25
) -> np.ndarray:
    """Exact 2D overlap indicator `M[k_src, k_dst] in {0, 1}` over all 7x7 time-shift bins."""
    t_in_s = float(tau_in_src) + _TIME_BIN_OFFSETS_NP[:, None]
    t_out_s = float(tau_out_src) + _TIME_BIN_OFFSETS_NP[:, None]
    t_in_d = float(tau_in_dst) + _TIME_BIN_OFFSETS_NP[None, :]
    t_out_d = float(tau_out_dst) + _TIME_BIN_OFFSETS_NP[None, :]
    if edge_type == EDGE_TYPE_FOLLOW:
        ov = t_in_d <= (t_out_s + float(safety_margin_s))
    else:
        ov = np.maximum(t_in_s, t_in_d) <= (np.minimum(t_out_s, t_out_d) + float(safety_margin_s))
    return ov.astype(np.float32)


def vehicle_physical_stopping_distance(v_mps: float, a_mps2: float, a_min_mps2: float, j_max_mps3: float = 4.0, *, dt_ctrl: float = 0.10) -> float:
    return float(jerk_stopping_distance(float(v_mps), float(a_mps2), float(a_min_mps2), float(j_max_mps3), dt_ctrl=dt_ctrl))


def _encode_vehicle_node(
    st: VehicleV2VState, junc_xy: tuple[float, float], free_conflict_eta: float, r_comm_m: float, *, d_ref_enter_m: float | None = None, waiting_age_s: float = 0.0
) -> np.ndarray:
    jdx, jdy = junc_xy[0] - float(st.x), junc_xy[1] - float(st.y)
    cy, sy = math.cos(float(st.yaw)), math.sin(float(st.yaw))
    v_max = max(1.0, float(st.v_max))
    d_junc_m = float(st.dist_to_junction) if math.isfinite(st.dist_to_junction) else r_comm_m
    d_stop = jerk_stopping_distance(float(st.v), float(st.a), float(st.a_min), 4.0, dt_ctrl=0.10)
    d_enter_ref = float(d_ref_enter_m) if (d_ref_enter_m is not None and math.isfinite(d_ref_enter_m)) else d_junc_m
    turn = st.turn_intent
    return np.array([
        (jdx * cy + jdy * sy) / r_comm_m, (-jdx * sy + jdy * cy) / r_comm_m, math.hypot(jdx, jdy) / r_comm_m,
        float(st.v) / v_max, float(st.v) / 15.0, max(-6.0, min(4.0, float(st.a))) / 5.0,
        max(-20.0, min(r_comm_m, d_junc_m)) / r_comm_m, max(-2.0, min(15.0, float(free_conflict_eta))) / 10.0,
        1.0 if st.in_junction else 0.0, 1.0 if turn == "L" else 0.0, 1.0 if turn == "S" else 0.0, 1.0 if turn == "R" else 0.0,
        float(st.L) / 5.0, float(st.W) / 2.5, v_max / 15.0, float(st.speed_limit) / 15.0, 0.0,
        max(0.0, min(60.0, d_stop)) / 30.0, max(-30.0, min(60.0, d_enter_ref - d_stop)) / 30.0,
        max(0.0, min(30.0, float(waiting_age_s))) / 15.0, 0.0, 0.0, 0.0,
    ], dtype=np.float32)


def _encode_pedestrian_node(ped: PedestrianV2XState, junc_xy: tuple[float, float], r_comm_m: float) -> np.ndarray:
    jdx, jdy = junc_xy[0] - float(ped.x), junc_xy[1] - float(ped.y)
    cy, sy = math.cos(float(ped.yaw)), math.sin(float(ped.yaw))
    v_walk = max(0.5, float(ped.v_walk))
    is_cross = 1.0 if ped.state == "crossing" else 0.0
    is_wait = 1.0 if ped.state == "waiting_curb" else 0.0
    step_off_s, diam = max(0.0, float(ped.est_time_to_step_off_s)), 2.0 * float(ped.radius_m)
    return np.array([
        (jdx * cy + jdy * sy) / r_comm_m, (-jdx * sy + jdy * cy) / r_comm_m, math.hypot(jdx, jdy) / r_comm_m,
        float(ped.v) / v_walk, float(ped.v) / 15.0, 0.0,
        max(-10.0, min(r_comm_m, max(0.0, -float(ped.u_along_crosswalk)))) / r_comm_m,
        max(-2.0, min(15.0, step_off_s)) / 10.0, is_cross, 0.0, 1.0, 0.0,
        diam / 5.0, diam / 2.5, v_walk / 15.0, v_walk / 15.0, 1.0,
        0.0, 0.0, max(0.0, min(30.0, float(ped.wait_elapsed_s))) / 15.0,
        is_cross, is_wait, min(10.0, step_off_s) / 5.0,
    ], dtype=np.float32)


def _encode_directed_edge(
    x_src: float, y_src: float, yaw_src: float, v_src: float,
    x_dst: float, y_dst: float, yaw_dst: float, v_dst: float,
    edge_type: int, conflict_subtype: int,
    tau_in_src: float, tau_out_src: float, tau_in_dst: float, tau_out_dst: float, r_comm_m: float,
    *, d_enter_dst: float = 0.0, d_stop_dst: float = 0.0, is_exit_crosswalk: bool = False, ped_src_is_crossing: bool = False,
) -> np.ndarray:
    """SE(2)-invariant directed edge feature vector `g_{src -> dst}` in child `dst` heading frame."""
    dx, dy = float(x_src) - float(x_dst), float(y_src) - float(y_dst)
    cd, sd, dyaw = math.cos(float(yaw_dst)), math.sin(float(yaw_dst)), float(yaw_src) - float(yaw_dst)
    t_in_s = max(-2.0, min(15.0, float(tau_in_src)))
    t_out_s = max(t_in_s, min(20.0, float(tau_out_src)))
    t_in_d = max(-2.0, min(15.0, float(tau_in_dst)))
    t_out_d = max(t_in_d, min(20.0, float(tau_out_dst)))
    ov_free = (t_out_s - t_in_d) if edge_type == EDGE_TYPE_FOLLOW else (min(t_out_s, t_out_d) - max(t_in_s, t_in_d))
    d_ent = float(d_enter_dst) if math.isfinite(d_enter_dst) else 0.0
    d_stp = max(0.0, float(d_stop_dst)) if math.isfinite(d_stop_dst) else 0.0
    return np.array([
        1.0 if edge_type == EDGE_TYPE_CONFLICT else 0.0, 1.0 if edge_type == EDGE_TYPE_FOLLOW else 0.0,
        1.0 if edge_type == EDGE_TYPE_PEDESTRIAN else 0.0, 1.0 if conflict_subtype == CONFLICT_SUBTYPE_MERGING else 0.0,
        (dx * cd + dy * sd) / r_comm_m, (-dx * sd + dy * cd) / r_comm_m, math.hypot(dx, dy) / r_comm_m,
        math.cos(dyaw), math.sin(dyaw), (float(v_src) - float(v_dst)) / 15.0,
        t_in_s / 10.0, t_in_d / 10.0, max(-10.0, min(10.0, t_in_d - t_in_s)) / 5.0,
        max(-5.0, min(5.0, ov_free)) / 2.0, max(0.0, min(5.0, t_out_s - t_in_s)) / 2.0,
        max(0.0, min(5.0, t_out_d - t_in_d)) / 2.0, 1.0 if conflict_subtype == CONFLICT_SUBTYPE_DIVERGING else 0.0,
        max(-15.0, min(90.0, d_ent)) / 30.0, min(60.0, d_stp) / 30.0, max(-30.0, min(60.0, d_ent - d_stp)) / 15.0,
        1.0 if is_exit_crosswalk else 0.0, 1.0 if ped_src_is_crossing else 0.0,
    ], dtype=np.float32)


_CAND_ARRAY_FIELDS: tuple[tuple[str, Any], ...] = (
    ("node_types", np.int64), ("node_feats", np.float32), ("free_conflict_eta", np.float32),
    ("priority_anchor", np.float32), ("pair_u", np.int64), ("pair_v", np.int64),
    ("pair_edge_type", np.int64), ("pair_conflict_subtype", np.int64), ("pair_fixed_dir", bool),
    ("edge_feats_uv", np.float32), ("edge_feats_vu", np.float32), ("tau_in_u", np.float32),
    ("tau_out_u", np.float32), ("tau_in_v", np.float32), ("tau_out_v", np.float32),
    ("d_enter_u", np.float32), ("d_exit_u", np.float32), ("d_enter_v", np.float32),
    ("d_exit_v", np.float32), ("follow_gap_m", np.float32), ("overlap_uv", np.float32), ("overlap_vu", np.float32),
)


@dataclass(frozen=True)
class CandidateGraph:
    """Causal per-intersection candidate interaction graph BEFORE priority DAG orientation."""

    junction_id: str
    node_ids: tuple[str, ...]
    node_types: np.ndarray
    node_feats: np.ndarray
    free_conflict_eta: np.ndarray
    priority_anchor: np.ndarray
    pair_u: np.ndarray
    pair_v: np.ndarray
    pair_edge_type: np.ndarray
    pair_conflict_subtype: np.ndarray
    pair_fixed_dir: np.ndarray
    edge_feats_uv: np.ndarray
    edge_feats_vu: np.ndarray
    tau_in_u: np.ndarray
    tau_out_u: np.ndarray
    tau_in_v: np.ndarray
    tau_out_v: np.ndarray
    d_enter_u: np.ndarray
    d_exit_u: np.ndarray
    d_enter_v: np.ndarray
    d_exit_v: np.ndarray
    follow_gap_m: np.ndarray
    overlap_uv: np.ndarray
    overlap_vu: np.ndarray
    follow_pairs_ordered: tuple[tuple[int, int], ...]

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def num_pairs(self) -> int:
        return int(self.pair_u.shape[0])

    def to_tensor_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": DBN_GRAPH_SCHEMA_VERSION,
            "junction_id": self.junction_id,
            "node_ids": list(self.node_ids),
            "follow_pairs_ordered": [list(p) for p in self.follow_pairs_ordered],
        }
        for name, _ in _CAND_ARRAY_FIELDS:
            out[name] = torch.from_numpy(getattr(self, name).copy())
        return out

    @classmethod
    def from_tensor_dict(cls, d: Mapping[str, Any]) -> CandidateGraph:
        ver = d.get("schema_version")
        if ver != DBN_GRAPH_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible CandidateGraph schema_version={ver!r}; expected {DBN_GRAPH_SCHEMA_VERSION!r}. "
                "Regenerate dataset under v2.2 instead of silently padding legacy tensors."
            )
        kwargs: dict[str, Any] = {
            "junction_id": str(d["junction_id"]),
            "node_ids": tuple(str(x) for x in d["node_ids"]),
            "follow_pairs_ordered": tuple((int(p[0]), int(p[1])) for p in d["follow_pairs_ordered"]),
        }
        for name, dt in _CAND_ARRAY_FIELDS:
            kwargs[name] = d[name].cpu().numpy().astype(dt, copy=False)
        nf, ef_uv, ef_vu = kwargs["node_feats"], kwargs["edge_feats_uv"], kwargs["edge_feats_vu"]
        if nf.ndim != 2 or nf.shape[1] != NODE_FEAT_DIM:
            raise ValueError(f"Expected node_feats shape [N, {NODE_FEAT_DIM}], got {tuple(nf.shape)}.")
        if ef_uv.ndim != 2 or ef_uv.shape[1] != EDGE_FEAT_DIM or ef_vu.shape != ef_uv.shape:
            raise ValueError(f"Expected edge_feats shape [P, {EDGE_FEAT_DIM}], got uv={tuple(ef_uv.shape)}, vu={tuple(ef_vu.shape)}.")
        return cls(**kwargs)


@dataclass(frozen=True)
class DirectedDBNGraph:
    """Strictly acyclic directed intersection DBN graph `G_t = (V_J(t), E_t)`."""

    junction_id: str
    node_ids: tuple[str, ...]
    node_types: np.ndarray
    priority: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    edge_types: np.ndarray
    conflict_subtypes: np.ndarray
    edge_keys: tuple[tuple[str, str], ...]
    edge_feats: np.ndarray
    tau_in_src: np.ndarray
    tau_out_src: np.ndarray
    tau_in_dst: np.ndarray
    tau_out_dst: np.ndarray
    d_enter_dst: np.ndarray
    d_exit_dst: np.ndarray
    follow_gap_m: np.ndarray
    overlap_matrix: np.ndarray
    in_edges: tuple[tuple[int, ...], ...]
    pair_flipped: np.ndarray

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def num_edges(self) -> int:
        return int(self.src.shape[0])

    def topological_order(self) -> list[int]:
        n = self.num_nodes
        if n == 0:
            return []
        indeg, out_adj = [0] * n, [[] for _ in range(n)]
        for e in range(self.num_edges):
            u, v = int(self.src[e]), int(self.dst[e])
            if u == v:
                raise ValueError(f"Self-loop detected in DBN graph at node {self.node_ids[u]!r}.")
            out_adj[u].append(v)
            indeg[v] += 1
        key_fn = lambda i: (-float(self.priority[i]), self.node_ids[i])
        q: deque[int] = deque(sorted([i for i in range(n) if indeg[i] == 0], key=key_fn))
        order: list[int] = []
        while q:
            u = q.popleft()
            order.append(u)
            ready = []
            for v in out_adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
            if ready:
                ready.sort(key=key_fn)
                q.extend(ready)
        if len(order) != n:
            raise ValueError(f"Cycle detected in DirectedDBNGraph for junction {self.junction_id!r}: visited {len(order)}/{n} nodes.")
        return order

    def assert_is_dag(self) -> None:
        pos = {node: idx for idx, node in enumerate(self.topological_order())}
        for e in range(self.num_edges):
            j, i = int(self.src[e]), int(self.dst[e])
            if pos[j] >= pos[i]:
                raise ValueError(f"Topological violation on edge {j}->{i} in {self.junction_id!r}.")
            if int(self.edge_types[e]) == EDGE_TYPE_PEDESTRIAN:
                if int(self.node_types[j]) != NODE_TYPE_PEDESTRIAN or int(self.node_types[i]) != NODE_TYPE_VEHICLE:
                    raise ValueError(f"PEDESTRIAN edge {j}->{i} must orient pedestrian -> vehicle.")
                if not math.isinf(float(self.priority[j])) or float(self.priority[j]) <= 0.0:
                    raise ValueError(f"Pedestrian root node {self.node_ids[j]!r} must have +inf priority.")
            elif float(self.priority[j]) < float(self.priority[i]) - 1e-12:
                raise ValueError(f"Edge {self.node_ids[j]}->{self.node_ids[i]} violates priority ordering.")

    def to_inspectable_dict(self) -> dict[str, Any]:
        _sf = lambda v: ("inf" if v > 0.0 else "-inf") if math.isinf(v) else ("nan" if math.isnan(v) else round(float(v), 6))
        return {
            "junction_id": self.junction_id,
            "nodes": [{"idx": i, "id": self.node_ids[i], "node_type": "PEDESTRIAN" if int(self.node_types[i]) == NODE_TYPE_PEDESTRIAN else "VEHICLE", "priority": _sf(float(self.priority[i]))} for i in range(self.num_nodes)],
            "edges": [{"idx": e, "src_id": self.edge_keys[e][0], "dst_id": self.edge_keys[e][1], "src_idx": int(self.src[e]), "dst_idx": int(self.dst[e]), "edge_type": EDGE_TYPE_NAMES[int(self.edge_types[e])], "tau_in_src": round(float(self.tau_in_src[e]), 4), "tau_out_src": round(float(self.tau_out_src[e]), 4), "tau_in_dst": round(float(self.tau_in_dst[e]), 4), "tau_out_dst": round(float(self.tau_out_dst[e]), 4)} for e in range(self.num_edges)],
            "topological_order": [self.node_ids[i] for i in self.topological_order()],
        }


def project_vehicle_to_junction(st: VehicleV2VState, junction_id: str) -> VehicleV2VState | None:
    if st.current_junction == junction_id:
        return st
    for ref in st.upcoming_junctions:
        if ref.junction_id == junction_id:
            return replace(st, current_junction=ref.junction_id, upcoming_movement_id=ref.movement_id, dist_to_junction=ref.dist_to_junction, in_junction=ref.in_junction, turn_intent=ref.turn_intent, free_eta=ref.free_eta)
    return None


def _adj_can_reach(adj: list[list[int]], start: int, target: int) -> bool:
    if start == target:
        return True
    seen, stack = {start}, [start]
    while stack:
        cur = stack.pop()
        for nxt in adj[cur]:
            if nxt == target:
                return True
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return False


def _empty_candidate_graph(
    junction_id: str,
    node_ids: tuple[str, ...] = (),
    node_types: np.ndarray | None = None,
    node_feats: np.ndarray | None = None,
    free_etas: np.ndarray | None = None,
    priority_anchors: np.ndarray | None = None,
    follow_pairs_ordered: tuple[tuple[int, int], ...] = (),
) -> CandidateGraph:
    n = len(node_ids)
    z0i, z0f, z0b = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)
    return CandidateGraph(
        junction_id, node_ids,
        node_types if node_types is not None else np.zeros(n, dtype=np.int64),
        node_feats if node_feats is not None else np.zeros((n, NODE_FEAT_DIM), dtype=np.float32),
        free_etas if free_etas is not None else np.zeros(n, dtype=np.float32),
        priority_anchors if priority_anchors is not None else np.zeros(n, dtype=np.float32),
        z0i, z0i, z0i, z0i, z0b,
        np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32), np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32),
        z0f, z0f, z0f, z0f, z0f, z0f, z0f, z0f, z0f,
        np.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=np.float32), np.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=np.float32),
        follow_pairs_ordered,
    )


def extract_candidate_graph(
    junction_id: str,
    vehicle_states: Sequence[VehicleV2VState],
    network: RoadNetwork,
    *,
    pedestrians: Sequence[PedestrianV2XState | PedestrianV2VState] = (),
    r_comm_m: float = R_COMM_DEFAULT_M,
    waiting_age_by_vid: Mapping[str, float] | None = None,
) -> CandidateGraph:
    """Unified strictly causal candidate graph extractor for vehicles (`CONFLICT`, `FOLLOW`) & pedestrians."""
    if junction_id not in network.junctions:
        raise ValueError(f"Unknown junction_id {junction_id!r} for network {network.name!r}.")
    jx, jy = network.junctions[junction_id].xy
    radius, wait_map = float(r_comm_m), (waiting_age_by_vid or {})

    vehs_pairs: list[tuple[VehicleV2VState, VehicleV2VState]] = []
    seen_vids: set[str] = set()
    for orig_st in vehicle_states:
        if orig_st.id in seen_vids:
            continue
        proj_st = project_vehicle_to_junction(orig_st, junction_id)
        if proj_st is not None and math.hypot(float(proj_st.x) - jx, float(proj_st.y) - jy) <= radius + 1e-9:
            vehs_pairs.append((proj_st, orig_st))
            seen_vids.add(orig_st.id)
    vehs_pairs.sort(key=lambda pair: pair[0].id)
    vehs, orig_vehs = [p[0] for p in vehs_pairs], [p[1] for p in vehs_pairs]

    cw_table = get_crosswalk_conflict_table(network) if pedestrians else None
    peds_v2x: list[PedestrianV2XState] = []
    seen_pids: set[str] = set()
    for raw_ped in pedestrians:
        if raw_ped.id not in seen_pids and raw_ped.junction_id == junction_id and math.hypot(float(raw_ped.x) - jx, float(raw_ped.y) - jy) <= radius + 1e-9:
            assert cw_table is not None
            peds_v2x.append(_as_pedestrian_v2x(raw_ped, cw_table))
            seen_pids.add(raw_ped.id)
    peds_v2x.sort(key=lambda p: p.id)

    n_veh, n_ped = len(vehs), len(peds_v2x)
    n_tot = n_veh + n_ped
    if n_tot == 0:
        return _empty_candidate_graph(junction_id)

    node_ids: list[str] = []
    node_types = np.zeros(n_tot, dtype=np.int64)
    node_feats = np.zeros((n_tot, NODE_FEAT_DIM), dtype=np.float32)
    free_etas = np.zeros(n_tot, dtype=np.float32)
    priority_anchors = np.zeros(n_tot, dtype=np.float32)
    veh_from_lane: list[str | None] = []
    veh_mov_id: list[str | None] = []
    veh_mov_obj: list[Movement | None] = []
    veh_is_primary: list[bool] = []
    veh_d_stop: list[float] = []
    vid_to_idx: dict[str, int] = {}

    for idx, st in enumerate(vehs):
        if not math.isfinite(st.dist_to_junction):
            raise ValueError(f"Vehicle {st.id!r} projected onto junction {junction_id!r} has non-finite dist_to_junction.")
        mov_id = st.upcoming_movement_id
        if mov_id is not None and mov_id not in network.movements:
            raise ValueError(f"Vehicle {st.id!r} references unknown movement_id {mov_id!r}.")
        mov = network.movements[mov_id] if mov_id is not None else None
        s_ref = movement_conflict_ref_s(network, mov_id)
        ref_eta = compute_movement_free_eta_to_s(st, mov, s_ref)
        w_age = float(wait_map.get(st.id, 0.0))
        d_stop = jerk_stopping_distance(float(st.v), float(st.a), float(st.a_min), 4.0, dt_ctrl=0.10)

        node_ids.append(st.id)
        vid_to_idx[st.id] = idx
        node_types[idx] = NODE_TYPE_VEHICLE
        node_feats[idx] = _encode_vehicle_node(st, (jx, jy), ref_eta, radius, d_ref_enter_m=float(st.dist_to_junction) + float(s_ref), waiting_age_s=w_age)
        free_etas[idx] = float(max(-2.0, min(20.0, ref_eta)))
        priority_anchors[idx] = float(compute_vehicle_priority_anchor(st, network, waiting_age_s=w_age))
        veh_from_lane.append(mov.from_lane_id if mov is not None else st.current_lane_id)
        veh_mov_id.append(mov_id)
        veh_mov_obj.append(mov)
        veh_is_primary.append(orig_vehs[idx].current_junction == junction_id)
        veh_d_stop.append(float(d_stop))

    for k, ped in enumerate(peds_v2x):
        idx = n_veh + k
        node_ids.append(ped.id)
        node_types[idx] = NODE_TYPE_PEDESTRIAN
        node_feats[idx] = _encode_pedestrian_node(ped, (jx, jy), radius)
        free_etas[idx] = float(max(-2.0, min(20.0, ped.est_time_to_step_off_s)))

    p_u, p_v, p_etype, p_ctype, p_fixed = [], [], [], [], []
    ef_uv, ef_vu, ov_uv, ov_vu = [], [], [], []
    tin_u, tout_u, tin_v, tout_v, den_u, dex_u, den_v, dex_v, fgap_list = [], [], [], [], [], [], [], [], []
    follow_pairs_ordered: list[tuple[int, int]] = []
    follow_pair_set: set[tuple[int, int]] = set()
    follow_adj: list[list[int]] = [[] for _ in range(n_tot)]
    ext_conflicts = get_extended_conflict_table(network)

    def _add_pair(
        u: int, v: int, etype: int, ctype: int, fixed: bool,
        kin_u: tuple[float, float, float, float], kin_v: tuple[float, float, float, float],
        tw_u: tuple[float, float], tw_v: tuple[float, float],
        d_u: tuple[float, float, float], d_v: tuple[float, float, float],
        fgap: float = 0.0, is_exit_cw: bool = False, ped_crossing: bool = False,
    ) -> None:
        p_u.append(u); p_v.append(v); p_etype.append(etype); p_ctype.append(ctype); p_fixed.append(fixed)
        tin_u.append(float(tw_u[0])); tout_u.append(float(tw_u[1])); tin_v.append(float(tw_v[0])); tout_v.append(float(tw_v[1]))
        den_u.append(float(d_u[0])); dex_u.append(float(d_u[1])); den_v.append(float(d_v[0])); dex_v.append(float(d_v[1]))
        fgap_list.append(float(fgap))
        ef_uv.append(_encode_directed_edge(*kin_u, *kin_v, etype, ctype, *tw_u, *tw_v, radius, d_enter_dst=fgap if etype == EDGE_TYPE_FOLLOW else d_v[0], d_stop_dst=d_v[2], is_exit_crosswalk=is_exit_cw, ped_src_is_crossing=ped_crossing))
        ef_vu.append(_encode_directed_edge(*kin_v, *kin_u, etype, ctype, *tw_v, *tw_u, radius, d_enter_dst=fgap if etype == EDGE_TYPE_FOLLOW else d_u[0], d_stop_dst=d_u[2], is_exit_crosswalk=is_exit_cw, ped_src_is_crossing=False))
        ov_uv.append(compute_conflict_overlap_matrix(*tw_u, *tw_v, etype))
        ov_vu.append(compute_conflict_overlap_matrix(*tw_v, *tw_u, etype))

    def _add_follow_pair(lead_i: int, foll_i: int) -> None:
        if lead_i == foll_i or (lead_i, foll_i) in follow_pair_set or _adj_can_reach(follow_adj, foll_i, lead_i):
            return
        st_l, st_f = vehs[lead_i], vehs[foll_i]
        ml_id, mf_id = veh_mov_id[lead_i], veh_mov_id[foll_i]
        if st_l.in_junction and ml_id is not None and mf_id is not None and ml_id != mf_id and ((ml_id, mf_id) in ext_conflicts or network.conflict_between(ml_id, mf_id) is not None):
            return
        follow_pair_set.add((lead_i, foll_i))
        follow_pairs_ordered.append((lead_i, foll_i))
        follow_adj[lead_i].append(foll_i)
        tau_l = compute_movement_free_eta_to_s(st_l, veh_mov_obj[lead_i], 0.0)
        tau_f = compute_movement_free_eta_to_s(st_f, veh_mov_obj[foll_i], 0.0)
        v_ref = max(3.0, min(float(st_l.v_max), float(st_f.v_max), max(float(st_l.v), float(st_f.v), 4.0)))
        h_foll = (0.5 * (float(st_l.L) + float(st_f.L)) + 2.5) / v_ref
        orig_f = orig_vehs[foll_i]
        gap_m = max(0.0, float(orig_f.leader_gap_m)) if (orig_f.leader_id == st_l.id and math.isfinite(orig_f.leader_gap_m)) else max(0.0, float(st_f.dist_to_junction) - float(st_l.dist_to_junction) - 0.5 * (float(st_l.L) + float(st_f.L)))
        _add_pair(
            lead_i, foll_i, EDGE_TYPE_FOLLOW, CONFLICT_SUBTYPE_NONE, True,
            (st_l.x, st_l.y, st_l.yaw, st_l.v), (st_f.x, st_f.y, st_f.yaw, st_f.v),
            (tau_l, tau_l + h_foll), (tau_f, tau_f + h_foll),
            (0.0, 0.0, veh_d_stop[lead_i]), (gap_m, gap_m, veh_d_stop[foll_i]), fgap=gap_m,
        )

    # 1. Unified FOLLOW chains (primary approach, same-movement interior, & non-primary shared upstream segments)
    primary_on_approach: dict[str, list[int]] = {}
    in_same_movement: dict[str, list[int]] = {}
    upstream_by_phys_seg: dict[tuple[str, str], list[int]] = {}
    for idx in range(n_veh):
        st, orig, flid = vehs[idx], orig_vehs[idx], veh_from_lane[idx]
        if st.in_junction and st.current_movement_id is not None:
            in_same_movement.setdefault(st.current_movement_id, []).append(idx)
        elif flid is not None:
            if veh_is_primary[idx] or orig.current_lane_id == flid:
                primary_on_approach.setdefault(flid, []).append(idx)
            else:
                phys_seg = orig.current_lane_id or orig.current_movement_id
                if phys_seg is not None:
                    upstream_by_phys_seg.setdefault((flid, phys_seg), []).append(idx)

    for chain in in_same_movement.values():
        chain.sort(key=lambda idx: (float(vehs[idx].dist_to_junction), vehs[idx].id))
        for k in range(len(chain) - 1):
            _add_follow_pair(chain[k], chain[k + 1])

    for flid in sorted(primary_on_approach.keys()):
        chain = primary_on_approach[flid]
        chain.sort(key=lambda idx: (float(vehs[idx].dist_to_junction), vehs[idx].id))
        for k in range(len(chain) - 1):
            _add_follow_pair(chain[k], chain[k + 1])
        lid = orig_vehs[chain[0]].leader_id
        if lid is not None and lid in vid_to_idx and float(vehs[vid_to_idx[lid]].dist_to_junction) < float(vehs[chain[0]].dist_to_junction) - 1e-6:
            _add_follow_pair(vid_to_idx[lid], chain[0])

    for flid, _phys_seg in sorted(upstream_by_phys_seg.keys()):
        u_chain = upstream_by_phys_seg[(flid, _phys_seg)]
        u_chain.sort(key=lambda idx: (float(vehs[idx].dist_to_junction), vehs[idx].id))
        for k in range(len(u_chain) - 1):
            _add_follow_pair(u_chain[k], u_chain[k + 1])
        u_front = u_chain[0]
        orig_f = orig_vehs[u_front]
        linked = False
        if orig_f.leader_id is not None and math.isfinite(orig_f.leader_gap_m) and float(orig_f.leader_gap_m) <= radius and orig_f.leader_id in vid_to_idx:
            li = vid_to_idx[orig_f.leader_id]
            if float(vehs[li].dist_to_junction) < float(vehs[u_front].dist_to_junction) - 1e-6:
                _add_follow_pair(li, u_front)
                linked = True
        if not linked and flid in primary_on_approach:
            p_rear = primary_on_approach[flid][-1]
            if float(vehs[p_rear].dist_to_junction) < float(vehs[u_front].dist_to_junction) - 1e-6:
                _add_follow_pair(p_rear, u_front)

    for foll_i in range(n_veh):
        orig_f = orig_vehs[foll_i]
        lid = orig_f.leader_id
        if lid is not None and math.isfinite(orig_f.leader_gap_m) and float(orig_f.leader_gap_m) <= radius:
            li = vid_to_idx.get(lid)
            if li is not None and li != foll_i and float(vehs[li].dist_to_junction) < float(vehs[foll_i].dist_to_junction) - 1e-6:
                _add_follow_pair(li, foll_i)

    follow_pairs_ordered.sort(key=lambda p: (float(vehs[p[0]].dist_to_junction), float(vehs[p[1]].dist_to_junction), vehs[p[0]].id, vehs[p[1]].id))

    # 2. All vehicle-vehicle CONFLICT pairs (crossing, merging, AND diverging 1-to-3 lane fans)
    _ctype_map = {"crossing": CONFLICT_SUBTYPE_CROSSING, "merging": CONFLICT_SUBTYPE_MERGING, "diverging": CONFLICT_SUBTYPE_DIVERGING}
    for a in range(n_veh - 1):
        ma_id = veh_mov_id[a]
        if ma_id is None:
            continue
        st_a, mov_a, len_adj_a = vehs[a], veh_mov_obj[a], 0.5 * max(0.0, float(vehs[a].L) - 4.5)
        for b in range(a + 1, n_veh):
            if (a, b) in follow_pair_set or (b, a) in follow_pair_set:
                continue
            mb_id = veh_mov_id[b]
            if mb_id is None or ma_id == mb_id:
                continue
            cz = ext_conflicts.get((ma_id, mb_id)) or network.conflict_between(ma_id, mb_id)
            if cz is None:
                continue
            st_b, mov_b, len_adj_b = vehs[b], veh_mov_obj[b], 0.5 * max(0.0, float(vehs[b].L) - 4.5)
            d_en_a, d_ex_a = float(st_a.dist_to_junction) + float(cz.s_enter_a) - len_adj_a, float(st_a.dist_to_junction) + float(cz.s_exit_a) + len_adj_a
            d_en_b, d_ex_b = float(st_b.dist_to_junction) + float(cz.s_enter_b) - len_adj_b, float(st_b.dist_to_junction) + float(cz.s_exit_b) + len_adj_b
            if d_ex_a <= -0.25 or d_ex_b <= -0.25:
                continue
            ti_a = compute_movement_free_eta_to_s(st_a, mov_a, float(cz.s_enter_a) - len_adj_a)
            to_a = max(ti_a + 0.15, compute_movement_free_eta_to_s(st_a, mov_a, float(cz.s_exit_a) + len_adj_a))
            ti_b = compute_movement_free_eta_to_s(st_b, mov_b, float(cz.s_enter_b) - len_adj_b)
            to_b = max(ti_b + 0.15, compute_movement_free_eta_to_s(st_b, mov_b, float(cz.s_exit_b) + len_adj_b))
            if cz.conflict_type not in _ctype_map:
                raise ValueError(f"Unknown ConflictZone.conflict_type={cz.conflict_type!r}.")
            _add_pair(
                a, b, EDGE_TYPE_CONFLICT, _ctype_map[cz.conflict_type], False,
                (st_a.x, st_a.y, st_a.yaw, st_a.v), (st_b.x, st_b.y, st_b.yaw, st_b.v),
                (ti_a, to_a), (ti_b, to_b), (d_en_a, d_ex_a, veh_d_stop[a]), (d_en_b, d_ex_b, veh_d_stop[b]),
            )

    # 3. Unified crosswalk PEDESTRIAN -> VEHICLE root edges (zero 4-tier curb-deletion override)
    if peds_v2x:
        assert cw_table is not None
        for k, ped in enumerate(peds_v2x):
            p_idx, u_cur, v_w, t_step, ped_cross = n_veh + k, max(0.0, float(ped.u_along_crosswalk)), max(0.5, float(ped.v_walk)), float(ped.est_time_to_step_off_s), (ped.state == "crossing")
            for v_idx, st_v in enumerate(vehs):
                mov_v = veh_mov_obj[v_idx]
                if mov_v is None:
                    continue
                cc = cw_table.conflict_between(mov_v.movement_id, ped.crosswalk_id)
                if cc is None:
                    continue
                u_en, u_ex = (cc.u_enter_ped, cc.u_exit_ped) if ped.direction == 1 else (cc.crosswalk_len - cc.u_exit_ped, cc.crosswalk_len - cc.u_enter_ped)
                if ped_cross and float(ped.u_along_crosswalk) >= u_ex + 0.10:
                    continue
                len_adj_v = 0.5 * max(0.0, float(st_v.L) - 4.5)
                d_en_v, d_ex_v = float(st_v.dist_to_junction) + float(cc.s_enter_veh) - len_adj_v, float(st_v.dist_to_junction) + float(cc.s_exit_veh) + len_adj_v
                if d_ex_v <= -0.25:
                    continue
                ti_p, ti_v = t_step + (u_en - u_cur) / v_w, compute_movement_free_eta_to_s(st_v, mov_v, float(cc.s_enter_veh) - len_adj_v)
                to_p, to_v = max(ti_p + 0.20, t_step + (u_ex - u_cur) / v_w), max(ti_v + 0.20, compute_movement_free_eta_to_s(st_v, mov_v, float(cc.s_exit_veh) + len_adj_v))
                _add_pair(
                    p_idx, v_idx, EDGE_TYPE_PEDESTRIAN, CONFLICT_SUBTYPE_CROSSING, True,
                    (ped.x, ped.y, ped.yaw, ped.v), (st_v.x, st_v.y, st_v.yaw, st_v.v),
                    (ti_p, to_p), (ti_v, to_v), (0.0, 0.0, 0.0), (d_en_v, d_ex_v, veh_d_stop[v_idx]),
                    is_exit_cw=bool(cc.is_exit_crosswalk), ped_crossing=ped_cross,
                )

    if not p_u:
        return _empty_candidate_graph(junction_id, tuple(node_ids), node_types, node_feats, free_etas, priority_anchors, tuple(follow_pairs_ordered))
    return CandidateGraph(
        junction_id, tuple(node_ids), node_types, node_feats, free_etas, priority_anchors,
        np.asarray(p_u, dtype=np.int64), np.asarray(p_v, dtype=np.int64), np.asarray(p_etype, dtype=np.int64),
        np.asarray(p_ctype, dtype=np.int64), np.asarray(p_fixed, dtype=bool),
        np.stack(ef_uv, axis=0), np.stack(ef_vu, axis=0),
        np.asarray(tin_u, dtype=np.float32), np.asarray(tout_u, dtype=np.float32),
        np.asarray(tin_v, dtype=np.float32), np.asarray(tout_v, dtype=np.float32),
        np.asarray(den_u, dtype=np.float32), np.asarray(dex_u, dtype=np.float32),
        np.asarray(den_v, dtype=np.float32), np.asarray(dex_v, dtype=np.float32),
        np.asarray(fgap_list, dtype=np.float32), np.stack(ov_uv, axis=0), np.stack(ov_vu, axis=0),
        tuple(follow_pairs_ordered),
    )


def extract_corridor_follow_graph(
    v2v_states: Mapping[str, VehicleV2VState],
    junction_covered_follow: set[tuple[str, str]],
    in_any_junction: set[str],
    network: RoadNetwork,
    *,
    r_comm_m: float = R_COMM_DEFAULT_M,
    waiting_age_by_vid: Mapping[str, float] | None = None,
) -> CandidateGraph:
    """Unified causal corridor `FOLLOW` `CandidateGraph` for mid-block & cross-boundary leaders."""
    radius, wait_map = float(r_comm_m), (waiting_age_by_vid or {})
    needed_pairs: list[tuple[str, str]] = []
    needed_nodes: set[str] = set()
    for vid in sorted(v2v_states.keys()):
        st = v2v_states[vid]
        if vid not in in_any_junction:
            needed_nodes.add(vid)
        lid = st.leader_id
        if lid is not None and lid in v2v_states and math.isfinite(st.leader_gap_m) and float(st.leader_gap_m) <= radius and (lid, vid) not in junction_covered_follow:
            needed_pairs.append((lid, vid))
            needed_nodes.update((lid, vid))
    if not needed_nodes:
        return _empty_candidate_graph("__corridor__")

    node_ids = tuple(sorted(needed_nodes))
    id_to_idx = {vid: idx for idx, vid in enumerate(node_ids)}
    n = len(node_ids)
    node_types = np.full(n, NODE_TYPE_VEHICLE, dtype=np.int64)
    node_feats, free_etas, priority_anchors = np.zeros((n, NODE_FEAT_DIM), dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    d_stops = np.zeros(n, dtype=np.float64)

    for idx, vid in enumerate(node_ids):
        st, w_age = v2v_states[vid], float(wait_map.get(vid, 0.0))
        d_stops[idx] = jerk_stopping_distance(float(st.v), float(st.a), float(st.a_min), 4.0, dt_ctrl=0.10)
        if st.current_junction is not None and st.current_junction in network.junctions and math.isfinite(st.dist_to_junction):
            jxy = network.junctions[st.current_junction].xy
            eta_ref = float(st.free_eta) if math.isfinite(st.free_eta) else 10.0
            p_anch, d_ref = compute_vehicle_priority_anchor(st, network, waiting_age_s=w_age), float(st.dist_to_junction)
        else:
            jxy = (float(st.x) + 30.0 * math.cos(float(st.yaw)), float(st.y) + 30.0 * math.sin(float(st.yaw)))
            v_nom = max(2.0, min(float(st.v_max), float(st.speed_limit)))
            eta_ref, p_anch, d_ref = analytical_free_eta(30.0, st.v, v_nom, st.a_max), -float(st.route_remaining) / v_nom, 30.0
        node_feats[idx] = _encode_vehicle_node(st, jxy, eta_ref, radius, d_ref_enter_m=d_ref, waiting_age_s=w_age)
        free_etas[idx], priority_anchors[idx] = float(max(-2.0, min(20.0, eta_ref))), float(p_anch)

    needed_pairs.sort(key=lambda pair: (float(v2v_states[pair[1]].leader_gap_m), float(v2v_states[pair[0]].route_remaining), pair[0], pair[1]))
    corr_adj: list[list[int]] = [[] for _ in range(n)]
    p_u, p_v, ef_uv, ef_vu, tin_u, tout_u, tin_v, tout_v, fgap_l, ov_uv, ov_vu, follow_ordered = [], [], [], [], [], [], [], [], [], [], [], []
    for lid, fid in needed_pairs:
        u, v = id_to_idx[lid], id_to_idx[fid]
        if u == v or _adj_can_reach(corr_adj, v, u):
            continue
        corr_adj[u].append(v)
        st_l, st_f = v2v_states[lid], v2v_states[fid]
        gap = max(0.0, float(st_f.leader_gap_m))
        d_cc = gap + 0.5 * (float(st_l.L) + float(st_f.L))
        tau_l = analytical_free_eta(15.0, st_l.v, max(0.5, min(float(st_l.v_max), float(st_l.speed_limit))), st_l.a_max)
        tau_f = analytical_free_eta(15.0 + d_cc, st_f.v, max(0.5, min(float(st_f.v_max), float(st_f.speed_limit))), st_f.a_max)
        h_f = (0.5 * (float(st_l.L) + float(st_f.L)) + 2.5) / max(3.0, min(float(st_l.v_max), float(st_f.v_max), max(float(st_l.v), float(st_f.v), 4.0)))
        to_l, to_f = tau_l + h_f, tau_f + h_f
        p_u.append(u); p_v.append(v); follow_ordered.append((u, v)); fgap_l.append(gap)
        tin_u.append(float(tau_l)); tout_u.append(float(to_l)); tin_v.append(float(tau_f)); tout_v.append(float(to_f))
        ef_uv.append(_encode_directed_edge(st_l.x, st_l.y, st_l.yaw, st_l.v, st_f.x, st_f.y, st_f.yaw, st_f.v, EDGE_TYPE_FOLLOW, CONFLICT_SUBTYPE_NONE, tau_l, to_l, tau_f, to_f, radius, d_enter_dst=gap, d_stop_dst=float(d_stops[v])))
        ef_vu.append(_encode_directed_edge(st_f.x, st_f.y, st_f.yaw, st_f.v, st_l.x, st_l.y, st_l.yaw, st_l.v, EDGE_TYPE_FOLLOW, CONFLICT_SUBTYPE_NONE, tau_f, to_f, tau_l, to_l, radius, d_enter_dst=gap, d_stop_dst=float(d_stops[u])))
        ov_uv.append(compute_conflict_overlap_matrix(tau_l, to_l, tau_f, to_f, EDGE_TYPE_FOLLOW))
        ov_vu.append(compute_conflict_overlap_matrix(tau_f, to_f, tau_l, to_l, EDGE_TYPE_FOLLOW))

    p_cnt = len(p_u)
    if p_cnt == 0:
        return _empty_candidate_graph("__corridor__", node_ids, node_types, node_feats, free_etas, priority_anchors)
    fgap_arr, zeros_p = np.asarray(fgap_l, dtype=np.float32), np.zeros(p_cnt, dtype=np.float32)
    return CandidateGraph(
        "__corridor__", node_ids, node_types, node_feats, free_etas, priority_anchors,
        np.asarray(p_u, dtype=np.int64), np.asarray(p_v, dtype=np.int64), np.full(p_cnt, EDGE_TYPE_FOLLOW, dtype=np.int64),
        np.full(p_cnt, CONFLICT_SUBTYPE_NONE, dtype=np.int64), np.ones(p_cnt, dtype=bool),
        np.stack(ef_uv, axis=0), np.stack(ef_vu, axis=0),
        np.asarray(tin_u, dtype=np.float32), np.asarray(tout_u, dtype=np.float32),
        np.asarray(tin_v, dtype=np.float32), np.asarray(tout_v, dtype=np.float32),
        zeros_p, zeros_p, fgap_arr, fgap_arr, fgap_arr, np.stack(ov_uv, axis=0), np.stack(ov_vu, axis=0), tuple(follow_ordered),
    )


def _follow_dag_topological_order(cand: CandidateGraph) -> tuple[list[int], list[list[int]]]:
    n = cand.num_nodes
    out_adj: list[list[int]] = [[] for _ in range(n)]
    indeg, seen = [0] * n, set()
    for lead_idx, foll_idx in cand.follow_pairs_ordered:
        u, v = int(lead_idx), int(foll_idx)
        if u != v and (u, v) not in seen:
            seen.add((u, v)); out_adj[u].append(v); indeg[v] += 1
    q: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    topo: list[int] = []
    while q:
        u = q.popleft(); topo.append(u)
        for v in out_adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(topo) != n:
        raise ValueError(f"Cycle detected in physical FOLLOW chains at junction {cand.junction_id!r}: visited {len(topo)}/{n} nodes.")
    return topo, out_adj


def enforce_lane_monotone_priority(cand: CandidateGraph, raw_priority: torch.Tensor, *, lane_eps: float = PRIORITY_LANE_EPS) -> tuple[torch.Tensor, torch.Tensor]:
    """Project raw neural priorities onto physical same-lane `FOLLOW`-monotone cone (autograd-safe)."""
    n = cand.num_nodes
    if n == 0:
        empty = raw_priority.new_zeros((0,))
        return empty, empty
    topo, out_adj = _follow_dag_topological_order(cand)
    pi_list = [raw_priority[i] for i in range(n)]
    for u in topo:
        for v in out_adj[u]:
            pi_list[v] = torch.minimum(pi_list[v], pi_list[u] - lane_eps)
    eff_fin = torch.stack(pi_list, dim=0)
    is_ped = torch.as_tensor(cand.node_types == NODE_TYPE_PEDESTRIAN, device=raw_priority.device)
    eff_inf = torch.where(is_ped, torch.full_like(eff_fin, float("inf")), eff_fin) if bool(is_ped.any()) else eff_fin
    return eff_fin, eff_inf


def orient_candidate_graph(
    cand: CandidateGraph, raw_priority: torch.Tensor | np.ndarray, *, lane_eps: float = PRIORITY_LANE_EPS, verify_dag: bool = False
) -> tuple[DirectedDBNGraph, torch.Tensor, torch.Tensor]:
    """Orient all candidate pairs strictly into an acyclic `DirectedDBNGraph`."""
    raw_t = torch.as_tensor(raw_priority, dtype=torch.float32) if isinstance(raw_priority, np.ndarray) else raw_priority
    eff_fin, eff_inf = enforce_lane_monotone_priority(cand, raw_t, lane_eps=lane_eps)
    n, p = cand.num_nodes, cand.num_pairs
    pi_np = eff_inf.detach().cpu().numpy().astype(np.float64, copy=False)
    if p == 0:
        z0i, z0f = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        return (
            DirectedDBNGraph(
                cand.junction_id, cand.node_ids, cand.node_types, pi_np, z0i, z0i, z0i, z0i, (),
                np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32), z0f, z0f, z0f, z0f, z0f, z0f, z0f,
                np.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=np.float32), tuple(() for _ in range(n)), np.zeros(0, dtype=bool),
            ),
            eff_fin, eff_inf,
        )

    src, dst, flipped = np.empty(p, dtype=np.int64), np.empty(p, dtype=np.int64), np.zeros(p, dtype=bool)
    edge_keys: list[tuple[str, str]] = []
    in_lists: list[list[int]] = [[] for _ in range(n)]
    for e in range(p):
        u, v = int(cand.pair_u[e]), int(cand.pair_v[e])
        if int(cand.pair_edge_type[e]) in (EDGE_TYPE_PEDESTRIAN, EDGE_TYPE_FOLLOW) and bool(cand.pair_fixed_dir[e]):
            flip = False
        else:
            pu, pv = float(pi_np[u]), float(pi_np[v])
            flip = (pv > pu) if pu != pv else (cand.node_ids[v] < cand.node_ids[u])
        flipped[e] = flip
        s_idx, d_idx = (v, u) if flip else (u, v)
        src[e], dst[e] = s_idx, d_idx
        edge_keys.append((cand.node_ids[s_idx], cand.node_ids[d_idx]))
        in_lists[d_idx].append(e)

    graph = DirectedDBNGraph(
        cand.junction_id, cand.node_ids, cand.node_types, pi_np, src, dst,
        cand.pair_edge_type, cand.pair_conflict_subtype, tuple(edge_keys),
        np.where(flipped[:, None], cand.edge_feats_vu, cand.edge_feats_uv),
        np.where(flipped, cand.tau_in_v, cand.tau_in_u), np.where(flipped, cand.tau_out_v, cand.tau_out_u),
        np.where(flipped, cand.tau_in_u, cand.tau_in_v), np.where(flipped, cand.tau_out_u, cand.tau_out_v),
        np.where(flipped, cand.d_enter_u, cand.d_enter_v), np.where(flipped, cand.d_exit_u, cand.d_exit_v),
        cand.follow_gap_m.copy(), np.where(flipped[:, None, None], cand.overlap_vu, cand.overlap_uv),
        tuple(tuple(lst) for lst in in_lists), flipped,
    )
    if verify_dag:
        graph.assert_is_dag()
    return graph, eff_fin, eff_inf


__all__ = [
    "CONFLICT_SUBTYPE_CROSSING", "CONFLICT_SUBTYPE_DIVERGING", "CONFLICT_SUBTYPE_MERGING", "CONFLICT_SUBTYPE_NONE",
    "CandidateGraph", "DBN_GRAPH_SCHEMA_VERSION", "DirectedDBNGraph", "EDGE_FEAT_DIM",
    "EDGE_TYPE_CONFLICT", "EDGE_TYPE_FOLLOW", "EDGE_TYPE_NAMES", "EDGE_TYPE_PEDESTRIAN",
    "NODE_FEAT_DIM", "NODE_TYPE_PEDESTRIAN", "NODE_TYPE_VEHICLE", "N_TIME_BINS",
    "PRIORITY_IN_ZONE_BONUS", "PRIORITY_LANE_EPS", "PRIORITY_WAIT_MAX_S", "PRIORITY_WAIT_RATE_PER_S",
    "PedestrianV2VState", "R_COMM_DEFAULT_M", "TIME_BIN_EDGES_S", "TIME_BIN_OFFSETS_S",
    "analytical_free_eta", "compute_conflict_overlap_matrix", "compute_movement_free_eta_to_s",
    "compute_route_curve_lookahead", "compute_vehicle_priority_anchor", "compute_vehicle_reference_eta",
    "enforce_lane_monotone_priority", "extract_candidate_graph", "extract_corridor_follow_graph",
    "get_extended_conflict_table", "movement_conflict_ref_s", "movement_curve_speed_mps",
    "orient_candidate_graph", "project_vehicle_to_junction", "vehicle_physical_stopping_distance",
]
