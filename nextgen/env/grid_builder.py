"""Procedural multi-intersection city grid generator."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any, Literal

import numpy as np

from nextgen.env.geometry import ConflictZone, PolylinePath, cubic_bezier_polyline
from nextgen.env.network import (
    ApproachLane,
    Crosswalk,
    Junction,
    Movement,
    RoadNetwork,
    SignalPlan,
    SignalStyle,
    TurnClass,
    _compute_junction_conflicts,
    validate_signal_plan,
)


def _resolve_block_lengths(spec: float | Sequence[float], count: int) -> list[float]:
    if count <= 0:
        return []
    if isinstance(spec, (int, float)):
        val = float(spec)
        if val <= 25.0:
            raise ValueError(f"Block length {val}m must be > 25m.")
        return [val] * count
    vals = [float(v) for v in spec]
    if len(vals) != count:
        raise ValueError(f"Expected {count} block lengths, got {len(vals)}.")
    if any(v <= 25.0 for v in vals):
        raise ValueError("All block lengths must be > 25m.")
    return vals


def _resolve_road_speed(
    speed_limit: float | tuple[float, float] | Mapping[Any, float] | Callable[[str, int], float],
    orientation: Literal["h", "v"],
    index: int,
) -> float:
    if isinstance(speed_limit, (int, float)):
        return float(speed_limit)
    if isinstance(speed_limit, tuple) and len(speed_limit) == 2:
        return float(speed_limit[0] if orientation == "h" else speed_limit[1])
    if callable(speed_limit):
        return float(speed_limit(orientation, index))
    if isinstance(speed_limit, Mapping):
        if (orientation, index) in speed_limit:
            return float(speed_limit[(orientation, index)])
        if orientation in speed_limit:
            return float(speed_limit[orientation])
        return float(speed_limit.get("default", 13.89))
    raise TypeError(f"Unsupported speed_limit specification: {type(speed_limit)!r}")


def _classify_turn(t_in: tuple[float, float], t_out: tuple[float, float]) -> TurnClass:
    dot = t_in[0] * t_out[0] + t_in[1] * t_out[1]
    cross = t_in[0] * t_out[1] - t_in[1] * t_out[0]
    if dot > 0.707:
        return "S"
    if dot < -0.707:
        return "U"
    return "L" if cross > 0.0 else "R"


def _build_grid_signal_plan(
    junction_id: str,
    movements: Sequence[Movement],
    conflicts: Sequence[ConflictZone],
    *,
    style: SignalStyle,
    green_s: float,
    yellow_s: float,
    all_red_s: float,
    offset_s: float,
) -> SignalPlan:
    """Build a coordinated NEMA or split-phase signal plan with yellow + all-red clearance."""
    movs = tuple(sorted(movements, key=lambda m: m.movement_id))
    mov_ids = tuple(m.movement_id for m in movs)
    n = len(movs)

    def _encode(active_pred: Callable[[Movement], bool], active_ch: str = "G") -> str:
        return "".join(active_ch if active_pred(m) else "r" for m in movs)

    mov_dir: dict[str, str] = {}
    for m in movs:
        yaw0 = float(m.path.yaw[0])
        cx, cy = math.cos(yaw0), math.sin(yaw0)
        if abs(cx) >= abs(cy):
            mov_dir[m.movement_id] = "E" if cx > 0.0 else "W"
        else:
            mov_dir[m.movement_id] = "N" if cy > 0.0 else "S"

    groups: list[tuple[float, Callable[[Movement], bool]]] = []
    if style == "split":
        # 4-approach split phasing avoids left-turn blocking on single-lane streets
        for d in ("E", "W", "N", "S"):
            if any(mov_dir[m.movement_id] == d for m in movs):
                groups.append((green_s, lambda m, _d=d: mov_dir[m.movement_id] == _d))
    elif style == "nema_protected":
        ew_sr = lambda m: mov_dir[m.movement_id] in ("E", "W") and m.turn in ("S", "R")
        ew_l = lambda m: mov_dir[m.movement_id] in ("E", "W") and m.turn == "L"
        ns_sr = lambda m: mov_dir[m.movement_id] in ("N", "S") and m.turn in ("S", "R")
        ns_l = lambda m: mov_dir[m.movement_id] in ("N", "S") and m.turn == "L"
        for dur, pred in (
            (green_s, ew_sr),
            (max(8.0, 0.55 * green_s), ew_l),
            (green_s, ns_sr),
            (max(8.0, 0.55 * green_s), ns_l),
        ):
            if any(pred(m) for m in movs):
                groups.append((dur, pred))
    else:
        raise ValueError(f"Unknown signal_style: {style!r}")

    all_red_str = "r" * n
    phases: list[tuple[float, str]] = []
    for dur, pred in groups:
        phases.append((float(dur), _encode(pred, "G")))
        phases.append((float(yellow_s), _encode(pred, "y")))
        phases.append((float(all_red_s), all_red_str))

    plan = SignalPlan(
        junction_id=junction_id,
        program_id=f"nema_{style}",
        movement_ids=mov_ids,
        phases=tuple(phases),
        offset_s=float(offset_s),
    )
    ok, errs = validate_signal_plan(
        plan,
        conflicts,
        min_yellow_s=max(2.5, yellow_s - 1e-6),
        require_all_red=True,
        min_all_red_s=max(0.5, all_red_s - 1e-6),
    )
    return SignalPlan(
        junction_id=plan.junction_id,
        program_id=plan.program_id,
        movement_ids=plan.movement_ids,
        phases=plan.phases,
        offset_s=plan.offset_s,
        is_valid=ok,
        validation_errors=tuple(errs),
    )


def _build_grid_movements(
    nid: str,
    inc_lanes: Sequence[ApproachLane],
    out_lanes: Sequence[ApproachLane],
    n_lanes: int,
) -> list[Movement]:
    """Generate smooth cubic Bezier turning/straight movements for one grid intersection."""
    j_movs: list[Movement] = []
    for in_l in inc_lanes:
        p0 = (float(in_l.path.xy[-1, 0]), float(in_l.path.xy[-1, 1]))
        y0 = float(in_l.path.yaw[-1])
        t0 = (math.cos(y0), math.sin(y0))
        for out_l in out_lanes:
            if out_l.to_junction == in_l.from_junction:
                continue
            p1 = (float(out_l.path.xy[0, 0]), float(out_l.path.xy[0, 1]))
            y1 = float(out_l.path.yaw[0])
            t1 = (math.cos(y1), math.sin(y1))
            turn = _classify_turn(t0, t1)
            if turn == "U":
                continue
            if n_lanes >= 2:
                # Enforce lane discipline on multi-lane approaches (0 = curb/right, n-1 = inner/left)
                if turn == "S" and in_l.lane_index != out_l.lane_index:
                    continue
                if turn == "R" and not (in_l.lane_index == 0 and out_l.lane_index == 0):
                    continue
                if turn == "L" and not (
                    in_l.lane_index == n_lanes - 1 and out_l.lane_index == n_lanes - 1
                ):
                    continue
            bez_pts = cubic_bezier_polyline(p0, t0, p1, t1, n_samples=41)
            mov_path = PolylinePath.from_points(bez_pts, resample_ds=0.20, smooth=False)
            mid = f"{in_l.lane_id}->{out_l.lane_id}"
            j_movs.append(
                Movement(
                    movement_id=mid,
                    junction_id=nid,
                    from_lane_id=in_l.lane_id,
                    to_lane_id=out_l.lane_id,
                    from_edge_id=in_l.edge_id,
                    to_edge_id=out_l.edge_id,
                    turn=turn,
                    speed_limit_mps=min(in_l.speed_limit_mps, out_l.speed_limit_mps),
                    path=mov_path,
                )
            )
    return j_movs


def build_grid_network(
    rows: int,
    cols: int,
    block_lengths_x: float | Sequence[float] = 120.0,
    block_lengths_y: float | Sequence[float] = 120.0,
    *,
    lanes_per_direction: int = 1,
    lane_width: float = 3.5,
    speed_limit: (
        float | tuple[float, float] | Mapping[Any, float] | Callable[[str, int], float]
    ) = 13.89,
    name: str | None = None,
    fringe_length: float = 90.0,
    junction_half_size: float | None = None,
    signal_style: SignalStyle | None = None,
    green_s: float = 14.0,
    yellow_s: float = 3.0,
    all_red_s: float = 1.0,
    vehicle_length_m: float = 4.5,
    vehicle_width_m: float = 1.85,
) -> RoadNetwork:
    """Build a right-hand-traffic procedural `rows x cols` urban grid network.

    Supports arbitrary grid dimensions, `lanes_per_direction >= 1`, asymmetric block lengths,
    and per-corridor speed limits. Generates smooth cubic Bezier turning arcs, exact swept-OBB
    conflict zones, validated NEMA/split signal plans, and 4 full-roadway crosswalks per box.
    """
    n_lanes = int(lanes_per_direction)
    if rows < 1 or cols < 1:
        raise ValueError(f"Grid requires rows >= 1 and cols >= 1, got ({rows}, {cols}).")
    if n_lanes < 1:
        raise ValueError(f"lanes_per_direction must be >= 1, got {lanes_per_direction}.")
    if lane_width <= vehicle_width_m + 0.2:
        raise ValueError(f"lane_width {lane_width}m must exceed vehicle_width {vehicle_width_m}m.")

    eff_j_half = (
        float(junction_half_size)
        if junction_half_size is not None
        else (9.0 if n_lanes == 1 else float(n_lanes) * float(lane_width) + 5.0)
    )
    min_j_half = float(n_lanes) * float(lane_width) + 2.0
    if eff_j_half < min_j_half:
        raise ValueError(
            f"junction_half_size {eff_j_half}m too small for {n_lanes} lane(s)/dir x "
            f"lane_width {lane_width}m (minimum {min_j_half:.2f}m)."
        )
    eff_signal_style: SignalStyle = (
        signal_style if signal_style is not None else ("split" if n_lanes == 1 else "nema_protected")
    )

    bx = _resolve_block_lengths(block_lengths_x, cols - 1)
    by = _resolve_block_lengths(block_lengths_y, rows - 1)
    net_name = name or f"grid_{rows}x{cols}"

    xs = [float(fringe_length)]
    for dx in bx:
        xs.append(xs[-1] + dx)
    ys = [float(fringe_length)]
    for dy in by:
        ys.append(ys[-1] + dy)

    node_xy: dict[str, tuple[float, float]] = {}
    is_real_inter: dict[str, bool] = {}

    for r in range(rows):
        for c in range(cols):
            jid = f"J_{r}_{c}"
            node_xy[jid] = (xs[c], ys[r])
            is_real_inter[jid] = True

    for r in range(rows):
        node_xy[f"W_{r}"] = (0.0, ys[r])
        is_real_inter[f"W_{r}"] = False
        node_xy[f"E_{r}"] = (xs[-1] + float(fringe_length), ys[r])
        is_real_inter[f"E_{r}"] = False
    for c in range(cols):
        node_xy[f"S_{c}"] = (xs[c], 0.0)
        is_real_inter[f"S_{c}"] = False
        node_xy[f"N_{c}"] = (xs[c], ys[-1] + float(fringe_length))
        is_real_inter[f"N_{c}"] = False

    half_lw = 0.5 * float(lane_width)
    j_setback = float(eff_j_half)
    lanes: dict[str, ApproachLane] = {}
    entry_lane_ids: list[str] = []
    exit_lane_ids: list[str] = []

    def add_directed_lanes(u: str, v: str, spd: float) -> None:
        ux, uy = node_xy[u]
        vx, vy = node_xy[v]
        dx, dy = vx - ux, vy - uy
        dist = math.hypot(dx, dy)
        tx, ty = dx / dist, dy / dist
        # Right-hand traffic offset (90 deg clockwise from travel tangent)
        rx, ry = ty, -tx
        s0 = j_setback if is_real_inter[u] else 0.0
        s1 = dist - (j_setback if is_real_inter[v] else 0.0)
        if s1 - s0 < 5.0:
            raise ValueError(
                f"Road segment {u}->{v} too short ({s1 - s0:.2f}m) after junction setback."
            )

        edge_id = f"{u}_to_{v}"
        is_ent = not is_real_inter[u]
        is_ext = not is_real_inter[v]
        for lane_idx in range(n_lanes):
            # lane_idx=0 is curb lane; for n_lanes==1 this equals half_lw
            lat_off = (
                half_lw
                if n_lanes == 1
                else (float(n_lanes) - 0.5 - float(lane_idx)) * float(lane_width)
            )
            p0 = (ux + s0 * tx + lat_off * rx, uy + s0 * ty + lat_off * ry)
            p1 = (ux + s1 * tx + lat_off * rx, uy + s1 * ty + lat_off * ry)
            lane_id = f"{edge_id}_{lane_idx}"
            lanes[lane_id] = ApproachLane(
                lane_id=lane_id,
                edge_id=edge_id,
                from_junction=u,
                to_junction=v,
                lane_index=lane_idx,
                width_m=float(lane_width),
                speed_limit_mps=float(spd),
                path=PolylinePath.from_points([p0, p1], resample_ds=0.5, smooth=False),
                is_entry=is_ent,
                is_exit=is_ext,
            )
            if is_ent:
                entry_lane_ids.append(lane_id)
            if is_ext:
                exit_lane_ids.append(lane_id)

    for r in range(rows):
        spd_h = _resolve_road_speed(speed_limit, "h", r)
        chain = [f"W_{r}"] + [f"J_{r}_{c}" for c in range(cols)] + [f"E_{r}"]
        for k in range(len(chain) - 1):
            add_directed_lanes(chain[k], chain[k + 1], spd_h)
            add_directed_lanes(chain[k + 1], chain[k], spd_h)

    for c in range(cols):
        spd_v = _resolve_road_speed(speed_limit, "v", c)
        chain = [f"S_{c}"] + [f"J_{r}_{c}" for r in range(rows)] + [f"N_{c}"]
        for k in range(len(chain) - 1):
            add_directed_lanes(chain[k], chain[k + 1], spd_v)
            add_directed_lanes(chain[k + 1], chain[k], spd_v)

    inc_by_node: dict[str, list[ApproachLane]] = {nid: [] for nid in node_xy}
    out_by_node: dict[str, list[ApproachLane]] = {nid: [] for nid in node_xy}
    for lane in lanes.values():
        inc_by_node[lane.to_junction].append(lane)
        out_by_node[lane.from_junction].append(lane)

    movements: dict[str, Movement] = {}
    junctions: dict[str, Junction] = {}
    mean_bx = float(np.mean(bx)) if bx else float(fringe_length)
    mean_by = float(np.mean(by)) if by else float(fringe_length)
    mean_spd = float(np.mean([lane.speed_limit_mps for lane in lanes.values()]))

    for nid, xy in node_xy.items():
        inc_lanes = sorted(inc_by_node[nid], key=lambda lane: lane.lane_id)
        out_lanes = sorted(out_by_node[nid], key=lambda lane: lane.lane_id)

        if not is_real_inter[nid]:
            junctions[nid] = Junction(
                junction_id=nid,
                xy=xy,
                radius_m=0.0,
                incoming_lane_ids=tuple(lane.lane_id for lane in inc_lanes),
                outgoing_lane_ids=tuple(lane.lane_id for lane in out_lanes),
                movement_ids=(),
                conflicts=(),
                signal_plan=None,
                crosswalks=(),
                is_intersection=False,
            )
            continue

        j_movs = _build_grid_movements(nid, inc_lanes, out_lanes, n_lanes)
        for mov in j_movs:
            movements[mov.movement_id] = mov

        conflicts = _compute_junction_conflicts(
            j_movs,
            vehicle_length_m=vehicle_length_m,
            vehicle_width_m=vehicle_width_m,
            sample_ds=0.25,
        )

        _, r_str, c_str = nid.split("_")
        travel_offset = (int(c_str) * mean_bx + int(r_str) * mean_by) / max(1.0, mean_spd)
        sig_plan = _build_grid_signal_plan(
            nid,
            j_movs,
            conflicts,
            style=eff_signal_style,
            green_s=green_s,
            yellow_s=yellow_s,
            all_red_s=all_red_s,
            offset_s=travel_offset,
        )

        jx, jy = xy
        cw_off = j_setback - 1.5
        cw_half_span = (
            float(lane_width) + 0.5 if n_lanes == 1 else float(n_lanes) * float(lane_width) + 0.5
        )
        crosswalks = (
            Crosswalk(
                f"{nid}_cw_W", nid, (jx - cw_off, jy - cw_half_span), (jx - cw_off, jy + cw_half_span), 3.0
            ),
            Crosswalk(
                f"{nid}_cw_E", nid, (jx + cw_off, jy - cw_half_span), (jx + cw_off, jy + cw_half_span), 3.0
            ),
            Crosswalk(
                f"{nid}_cw_S", nid, (jx - cw_half_span, jy - cw_off), (jx + cw_half_span, jy - cw_off), 3.0
            ),
            Crosswalk(
                f"{nid}_cw_N", nid, (jx - cw_half_span, jy + cw_off), (jx + cw_half_span, jy + cw_off), 3.0
            ),
        )

        junctions[nid] = Junction(
            junction_id=nid,
            xy=xy,
            radius_m=j_setback,
            incoming_lane_ids=tuple(lane.lane_id for lane in inc_lanes),
            outgoing_lane_ids=tuple(lane.lane_id for lane in out_lanes),
            movement_ids=tuple(sorted(m.movement_id for m in j_movs)),
            conflicts=conflicts,
            signal_plan=sig_plan,
            crosswalks=crosswalks,
            is_intersection=True,
        )

    return RoadNetwork(
        name=net_name,
        junctions=junctions,
        lanes=lanes,
        movements=movements,
        entry_lane_ids=sorted(entry_lane_ids),
        exit_lane_ids=sorted(exit_lane_ids),
    )


__all__ = ["build_grid_network"]
