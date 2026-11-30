"""Kinematic ETA, curvature lookahead, conflict-overlap, and priority-anchor math for the DBN."""

from __future__ import annotations

import math
from typing import Any
import weakref

import numpy as np

from nextgen.dbn.features import EDGE_TYPE_FOLLOW, _TIME_BIN_OFFSETS_NP
from nextgen.env.geometry import (
    GRAVITY_MPS2,
    ConflictType,
    ConflictZone,
    compute_movement_conflict_zone,
    compute_polyline_vcap_profile,
)
from nextgen.env.network import Movement, RoadNetwork
from nextgen.env.simulator import VehicleV2VState

PRIORITY_LANE_EPS: float = 1e-2
PRIORITY_IN_ZONE_BONUS: float = 5.0
PRIORITY_WAIT_RATE_PER_S: float = 0.20
PRIORITY_WAIT_MAX_S: float = 15.0

_EXT_CONFLICT_CACHE: weakref.WeakKeyDictionary[
    RoadNetwork, dict[tuple[str, str], ConflictZone]
] = weakref.WeakKeyDictionary()


def get_extended_conflict_table(
    network: RoadNetwork,
    *,
    vehicle_length_m: float = 4.5,
    vehicle_width_m: float = 1.85,
    sample_ds: float = 0.30,
) -> dict[tuple[str, str], ConflictZone]:
    """Return cached swept-OBB conflict zones extended by ±L/2 into adjacent approach/exit lanes."""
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
            fl_a = network.lanes.get(ma.from_lane_id)
            tl_a = network.lanes.get(ma.to_lane_id)
            for k in range(i + 1, len(j_movs)):
                mb = j_movs[k]
                if ma.from_lane_id == mb.from_lane_id:
                    ctype: ConflictType = "diverging"
                elif ma.to_lane_id == mb.to_lane_id:
                    ctype = "merging"
                else:
                    ctype = "crossing"
                fl_b = network.lanes.get(mb.from_lane_id)
                tl_b = network.lanes.get(mb.to_lane_id)
                cz = compute_movement_conflict_zone(
                    ma.movement_id,
                    ma.path,
                    mb.movement_id,
                    mb.path,
                    conflict_type=ctype,
                    length_m=vehicle_length_m,
                    width_m=vehicle_width_m,
                    sample_ds=sample_ds,
                    from_path_a=fl_a.path if fl_a is not None else None,
                    to_path_a=tl_a.path if tl_a is not None else None,
                    from_path_b=fl_b.path if fl_b is not None else None,
                    to_path_b=tl_b.path if tl_b is not None else None,
                )
                if cz is None:
                    continue
                table[(cz.movement_a, cz.movement_b)] = cz
                table[(cz.movement_b, cz.movement_a)] = ConflictZone(
                    cz.movement_b,
                    cz.movement_a,
                    cz.conflict_type,
                    cz.s_enter_b,
                    cz.s_exit_b,
                    cz.s_enter_a,
                    cz.s_exit_a,
                    cz.conflict_xy,
                )

    _EXT_CONFLICT_CACHE[network] = table
    return table


def movement_curve_speed_mps(
    mov: Movement | None,
    v_max_mps: float,
    *,
    mu_lat: float = 0.65,
    lat_mu_fraction: float = 0.80,
) -> float:
    """Minimum lateral-friction curve speed ceiling along a junction movement."""
    if mov is None:
        return max(1.0, float(v_max_mps))
    v_lim = max(0.5, min(float(v_max_mps), float(mov.speed_limit_mps)))
    a_brk = max(0.5, 0.55 * float(mu_lat) * GRAVITY_MPS2)
    profile = compute_polyline_vcap_profile(
        mov.path, v_lim, a_brk, mu_lat=mu_lat, lat_mu_fraction=lat_mu_fraction
    )
    return max(0.5, float(profile.min()))


def _collect_lookahead_slices(
    st: VehicleV2VState,
    network: RoadNetwork,
    horizon_m: float,
    v_max: float,
) -> list[tuple[Any, float, float, float, float]]:
    """Gather `(polyline, v_lim, s0, s1, d_offset)` segments covering `[0, horizon_m]` ahead."""
    slices: list[tuple[Any, float, float, float, float]] = []
    d_cursor = 0.0
    next_lane_id: str | None = None
    cur_mov_covered: str | None = None

    if st.in_junction and st.current_movement_id is not None:
        if st.current_movement_id not in network.movements:
            raise ValueError(
                f"Unknown current_movement_id {st.current_movement_id!r} for {st.id!r}."
            )
        mov0 = network.movements[st.current_movement_id]
        s0 = max(
            0.0,
            min(mov0.length_m, -float(st.dist_to_junction) if math.isfinite(st.dist_to_junction) else 0.0),
        )
        s1 = min(mov0.length_m, s0 + horizon_m)
        slices.append((mov0.path, min(v_max, float(mov0.speed_limit_mps)), s0, s1, -s0))
        d_cursor = s1 - s0
        next_lane_id = mov0.to_lane_id
        cur_mov_covered = mov0.movement_id
    elif st.current_lane_id is not None:
        if st.current_lane_id not in network.lanes:
            raise ValueError(f"Unknown current_lane_id {st.current_lane_id!r} for {st.id!r}.")
        lane0 = network.lanes[st.current_lane_id]
        if math.isfinite(st.dist_to_junction) and st.dist_to_junction >= 0.0:
            s0 = max(0.0, min(lane0.length_m, lane0.length_m - float(st.dist_to_junction)))
        else:
            s0 = lane0.path.project(float(st.x), float(st.y))[0]
        s1 = min(lane0.length_m, s0 + horizon_m)
        slices.append((lane0.path, min(v_max, float(lane0.speed_limit_mps)), s0, s1, -s0))
        d_cursor = s1 - s0

    if st.upcoming_junctions:
        up_movs = [(r.movement_id, float(r.dist_to_junction)) for r in st.upcoming_junctions]
    elif st.upcoming_movement_id is not None and math.isfinite(st.dist_to_junction):
        up_movs = [(st.upcoming_movement_id, float(st.dist_to_junction))]
    else:
        up_movs = []

    for mid, d_start in up_movs:
        if mid == cur_mov_covered:
            continue
        if d_start >= horizon_m:
            break
        if mid not in network.movements:
            raise ValueError(f"Unknown upcoming movement_id {mid!r} for {st.id!r}.")
        mov_k = network.movements[mid]

        # Fill any intervening approach lane before mov_k starts.
        if d_start > d_cursor + 1e-3:
            mid_lid = next_lane_id if next_lane_id is not None else mov_k.from_lane_id
            if mid_lid in network.lanes:
                ml = network.lanes[mid_lid]
                seg_l = min(ml.length_m, min(d_start, horizon_m) - d_cursor)
                if seg_l > 1e-3:
                    slices.append((ml.path, min(v_max, float(ml.speed_limit_mps)), 0.0, seg_l, d_cursor))
            d_cursor = min(d_start, horizon_m)

        s0 = max(0.0, -d_start)
        s1 = min(mov_k.length_m, horizon_m - d_start)
        if s1 > s0 + 1e-6:
            slices.append((mov_k.path, min(v_max, float(mov_k.speed_limit_mps)), s0, s1, d_start))
        d_cursor = max(d_cursor, d_start + mov_k.length_m)
        next_lane_id = mov_k.to_lane_id
        if d_cursor >= horizon_m:
            break

    if d_cursor < horizon_m - 1e-3 and next_lane_id is not None and next_lane_id in network.lanes:
        el = network.lanes[next_lane_id]
        s1 = min(el.length_m, horizon_m - d_cursor)
        if s1 > 1e-6:
            slices.append((el.path, min(v_max, float(el.speed_limit_mps)), 0.0, s1, d_cursor))

    return slices


def compute_route_curve_lookahead(
    st: VehicleV2VState,
    network: RoadNetwork,
    *,
    horizon_m: float = 45.0,
    mu_lat: float = 0.65,
    lat_mu_fraction: float = 0.80,
) -> tuple[float, float, float]:
    """Return `(v_cap_now, v_cap_ahead_min, dist_to_sharpest)` over `[0, horizon_m]` along route."""
    h_m = max(1.0, float(horizon_m))
    v_max = max(0.5, float(st.v_max))
    v_cur_lim = max(0.5, min(v_max, float(st.speed_limit)))
    a_brk = max(0.5, min(0.55 * abs(float(st.a_min)), 0.55 * float(mu_lat) * GRAVITY_MPS2))

    slices = _collect_lookahead_slices(st, network, h_m, v_max)
    v_cap_now = v_cur_lim
    v_cap_ahead_min = v_cur_lim
    dist_sharpest = h_m

    for path, v_lim_seg, s0, s1, d_off in slices:
        vc_grid = compute_polyline_vcap_profile(
            path, max(0.5, v_lim_seg), a_brk, mu_lat=mu_lat, lat_mu_fraction=lat_mu_fraction
        )
        s_grid = path.s
        i0 = int(np.searchsorted(s_grid, s0, side="left"))
        i1 = int(np.searchsorted(s_grid, s1, side="right"))
        s_eval = s_grid[i0:i1]
        v_eval = vc_grid[i0:i1]
        if s_eval.size > 0:
            d_knots = np.maximum(0.0, d_off + s_eval)
            v_cap_now = min(v_cap_now, float(np.sqrt(v_eval * v_eval + 2.0 * a_brk * d_knots).min()))
            k_min = int(np.argmin(v_eval))
            if float(v_eval[k_min]) < v_cap_ahead_min - 1e-6:
                v_cap_ahead_min = float(v_eval[k_min])
                dist_sharpest = float(d_knots[k_min])

        # Also check exact slice endpoints in case knots fall just outside `[s0, s1]`.
        for ds_pt, vs_pt in (
            (max(0.0, d_off + s0), float(np.interp(s0, s_grid, vc_grid))),
            (max(0.0, d_off + s1), float(np.interp(s1, s_grid, vc_grid))),
        ):
            v_cap_now = min(v_cap_now, math.sqrt(vs_pt * vs_pt + 2.0 * a_brk * ds_pt))
            if vs_pt < v_cap_ahead_min - 1e-6:
                v_cap_ahead_min = vs_pt
                dist_sharpest = ds_pt

    return (
        max(0.5, min(v_max, v_cap_now)),
        max(0.5, min(v_max, v_cap_ahead_min)),
        max(0.0, min(h_m, dist_sharpest)),
    )


def movement_conflict_ref_s(network: RoadNetwork, movement_id: str | None) -> float:
    """Mean crossing/merging conflict-zone entry arc-length `s_ref` along `movement_id`."""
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


def analytical_free_eta(
    distance_m: float,
    v_mps: float,
    v_max_mps: float,
    a_max_mps2: float,
) -> float:
    """Exact 1D free-flow arrival time (s) accelerating at `a_max` up to `v_max`."""
    v0 = max(0.0, float(v_mps))
    vmax = max(0.5, float(v_max_mps))
    amax = max(0.5, float(a_max_mps2))
    d = float(distance_m)
    if d <= 0.0:
        return max(-4.0, d / max(v0, 2.0))
    if v0 >= vmax - 1e-6:
        return d / vmax
    t_acc = (vmax - v0) / amax
    d_acc = 0.5 * (v0 + vmax) * t_acc
    if d <= d_acc:
        return (-v0 + math.sqrt(max(0.0, v0 * v0 + 2.0 * amax * d))) / amax
    return t_acc + (d - d_acc) / vmax


def compute_movement_free_eta_to_s(
    st: VehicleV2VState,
    mov: Movement | None,
    s_in_mov: float,
) -> float:
    """Causal free-flow ETA (s) to signed arc-length `s_in_mov` relative to movement entry `s=0`."""
    v_app = max(0.5, min(float(st.v_max), float(st.speed_limit)))
    v_mov = movement_curve_speed_mps(mov, float(st.v_max)) if mov is not None else v_app
    s_rel = float(s_in_mov)

    if st.in_junction:
        return analytical_free_eta(s_rel - max(0.0, -float(st.dist_to_junction)), st.v, v_mov, st.a_max)

    d_stop = float(st.dist_to_junction)
    if not math.isfinite(d_stop):
        raise ValueError(f"Vehicle {st.id!r} outside junction has non-finite dist_to_junction.")
    if s_rel <= 0.0:
        return analytical_free_eta(d_stop + s_rel, st.v, v_app, st.a_max)

    s_inside = min(s_rel, float(mov.length_m)) if mov is not None else s_rel
    s_past = max(0.0, s_rel - s_inside)
    v0 = max(0.0, float(st.v))
    a_acc = max(0.5, float(st.a_max))
    a_brk = max(0.5, min(0.55 * abs(float(st.a_min)), 0.55 * 0.65 * GRAVITY_MPS2))

    if v_mov >= v_app - 0.1 or d_stop <= 0.0:
        t_stop = analytical_free_eta(d_stop, v0, v_app, a_acc)
    else:
        # Trapezoidal accel -> cruise -> brake profile down to curve speed v_mov at the stop line.
        v_peak = min(
            v_app,
            math.sqrt(
                (a_brk * v0 * v0 + a_acc * v_mov * v_mov + 2.0 * a_acc * a_brk * d_stop)
                / (a_acc + a_brk)
            ),
        )
        if v0 >= v_mov:
            d_brk_min = (v0 * v0 - v_mov * v_mov) / (2.0 * a_brk)
            if d_stop <= d_brk_min:
                t_stop = (v0 - math.sqrt(max(0.0, v0 * v0 - 2.0 * a_brk * d_stop))) / a_brk
            else:
                d_acc = max(0.0, (v_peak * v_peak - v0 * v0) / (2.0 * a_acc))
                d_brk = max(0.0, (v_peak * v_peak - v_mov * v_mov) / (2.0 * a_brk))
                t_stop = (
                    (v_peak - v0) / a_acc
                    + max(0.0, d_stop - d_acc - d_brk) / max(0.5, v_peak)
                    + (v_peak - v_mov) / a_brk
                )
        else:
            d_to_peak = max(0.0, (v_peak * v_peak - v0 * v0) / (2.0 * a_acc))
            if d_stop <= d_to_peak:
                t_stop = (math.sqrt(v0 * v0 + 2.0 * a_acc * d_stop) - v0) / a_acc
            else:
                d_brk = max(0.0, (v_peak * v_peak - v_mov * v_mov) / (2.0 * a_brk))
                t_stop = (
                    (v_peak - v0) / a_acc
                    + max(0.0, d_stop - d_to_peak - d_brk) / max(0.5, v_peak)
                    + max(0.0, v_peak - v_mov) / a_brk
                )

    return t_stop + (s_inside + s_past) / max(1.5, v_mov)


def compute_vehicle_priority_anchor(
    st: VehicleV2VState,
    network: RoadNetwork,
    *,
    waiting_age_s: float = 0.0,
) -> float:
    """Monotonic geometry + waiting-age priority anchor.

    Uses nominal speed rather than instantaneous speed so a vehicle that slows down to
    yield never flips behind a faster newcomer and starves at the stop line.
    """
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
    wait_bonus = PRIORITY_WAIT_RATE_PER_S * min(max(0.0, float(waiting_age_s)), PRIORITY_WAIT_MAX_S)
    return float(-t_prog + in_zone + wait_bonus)


def compute_conflict_overlap_matrix(
    tau_in_src: float,
    tau_out_src: float,
    tau_in_dst: float,
    tau_out_dst: float,
    edge_type: int,
    *,
    safety_margin_s: float = 0.25,
) -> np.ndarray:
    """Exact 7x7 binary overlap indicator `M[k_src, k_dst]` over time-shift bins."""
    t_in_s = float(tau_in_src) + _TIME_BIN_OFFSETS_NP[:, None]
    t_out_s = float(tau_out_src) + _TIME_BIN_OFFSETS_NP[:, None]
    t_in_d = float(tau_in_dst) + _TIME_BIN_OFFSETS_NP[None, :]
    t_out_d = float(tau_out_dst) + _TIME_BIN_OFFSETS_NP[None, :]
    if edge_type == EDGE_TYPE_FOLLOW:
        ov = t_in_d <= (t_out_s + float(safety_margin_s))
    else:
        ov = np.maximum(t_in_s, t_in_d) <= (np.minimum(t_out_s, t_out_d) + float(safety_margin_s))
    return ov.astype(np.float32)


__all__ = [
    "PRIORITY_IN_ZONE_BONUS",
    "PRIORITY_LANE_EPS",
    "PRIORITY_WAIT_MAX_S",
    "PRIORITY_WAIT_RATE_PER_S",
    "analytical_free_eta",
    "compute_conflict_overlap_matrix",
    "compute_movement_free_eta_to_s",
    "compute_route_curve_lookahead",
    "compute_vehicle_priority_anchor",
    "get_extended_conflict_table",
    "movement_conflict_ref_s",
    "movement_curve_speed_mps",
]
