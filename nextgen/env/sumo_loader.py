"""SUMO `.net.xml` / `.net.xml.gz` network importer via lazy `sumolib`."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from nextgen.env.geometry import ConflictZone, PolylinePath
from nextgen.env.network import (
    ApproachLane,
    Crosswalk,
    Junction,
    Movement,
    RoadNetwork,
    SignalPlan,
    TurnClass,
    _compute_junction_conflicts,
    validate_signal_plan,
)


def _sumo_dir_to_turn(direction: str) -> TurnClass:
    d = str(direction).lower()
    if d == "s":
        return "S"
    if d == "l":
        return "L"
    if d == "r":
        return "R"
    return "U"


def _extract_sumo_via_points(
    net: Any,
    conn: Any,
    from_shape: list[tuple[float, float]],
    to_shape: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Extract full internal `:J` polyline across single or chained SUMO `via` lanes."""
    pts: list[tuple[float, float]] = [tuple(from_shape[-1][:2])]
    via_id = conn.getViaLaneID()
    visited: set[str] = set()
    hops = 0
    while via_id and via_id not in visited and hops < 5:
        visited.add(via_id)
        hops += 1
        try:
            via_lane = net.getLane(via_id)
        except (KeyError, IndexError, ValueError):
            break
        pts.extend((float(p[0]), float(p[1])) for p in via_lane.getShape())

        # Follow chained internal lanes when SUMO splits a turn at an internal junction
        nxt_via = ""
        for out_c in via_lane.getOutgoing():
            cand_via = out_c.getViaLaneID()
            if cand_via and cand_via not in visited:
                nxt_via = cand_via
                break
            to_l = out_c.getToLane()
            if to_l is not None and to_l.getEdge().getFunction() == "internal":
                cand_id = to_l.getID()
                if cand_id not in visited:
                    nxt_via = cand_id
                    break
        via_id = nxt_via

    pts.append(tuple(to_shape[0][:2]))
    dedup: list[tuple[float, float]] = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1]) > 1e-4:
            dedup.append(pt)

    if len(dedup) < 2:
        # Zero-length internal gap: stub 0.2 m forward along the approach tangent
        p_end = from_shape[-1]
        p_prev = from_shape[-2] if len(from_shape) >= 2 else (p_end[0] - 1.0, p_end[1])
        dx, dy = p_end[0] - p_prev[0], p_end[1] - p_prev[1]
        norm = max(1e-9, math.hypot(dx, dy))
        dedup = [(p_end[0], p_end[1]), (p_end[0] + 0.2 * dx / norm, p_end[1] + 0.2 * dy / norm)]
    return dedup


def _extract_passenger_lanes(
    normal_edges: list[Any],
) -> tuple[dict[str, ApproachLane], dict[str, list[tuple[float, float]]]]:
    lanes: dict[str, ApproachLane] = {}
    raw_shapes: dict[str, list[tuple[float, float]]] = {}
    for edge in normal_edges:
        from_node_id = str(edge.getFromNode().getID())
        to_node_id = str(edge.getToNode().getID())
        edge_id = str(edge.getID())
        for lane in edge.getLanes():
            if not lane.allows("passenger"):
                continue
            shape = [(float(p[0]), float(p[1])) for p in lane.getShape()]
            if len(shape) < 2:
                continue
            try:
                poly = PolylinePath.from_points(shape, resample_ds=0.5, smooth=False)
            except ValueError:
                continue
            if poly.total_length < 0.2:
                continue
            lid = str(lane.getID())
            raw_shapes[lid] = shape
            lanes[lid] = ApproachLane(
                lane_id=lid,
                edge_id=edge_id,
                from_junction=from_node_id,
                to_junction=to_node_id,
                lane_index=int(lane.getIndex()),
                width_m=float(lane.getWidth()),
                speed_limit_mps=float(lane.getSpeed()),
                path=poly,
            )
    return lanes, raw_shapes


def _extract_crosswalks(snet: Any) -> dict[str, list[Crosswalk]]:
    crosswalks_by_junc: dict[str, list[Crosswalk]] = {}
    for edge in snet.getEdges():
        if edge.getFunction() != "crossing":
            continue
        for lane in edge.getLanes():
            shp = lane.getShape()
            if len(shp) < 2:
                continue
            # SUMO crossing edge IDs follow `:<junction_id>_c<idx>`
            eid = str(edge.getID())
            jid = (
                eid[1:].rsplit("_c", 1)[0]
                if eid.startswith(":") and "_c" in eid
                else str(edge.getFromNode().getID())
            )
            cw = Crosswalk(
                crosswalk_id=str(lane.getID()),
                junction_id=jid,
                start_xy=(float(shp[0][0]), float(shp[0][1])),
                end_xy=(float(shp[-1][0]), float(shp[-1][1])),
                width_m=float(lane.getWidth()),
            )
            crosswalks_by_junc.setdefault(jid, []).append(cw)
    return crosswalks_by_junc


def _extract_tls_programs(snet: Any) -> dict[str, tuple[str, list[tuple[float, str]], float]]:
    tls_programs: dict[str, tuple[str, list[tuple[float, str]], float]] = {}
    for tl in snet.getTrafficLights():
        tid = str(tl.getID())
        progs = tl.getPrograms()
        if not progs:
            continue
        chosen_pid = "fixed" if "fixed" in progs else ("0" if "0" in progs else next(iter(progs)))
        prog = progs[chosen_pid]
        phases = [(float(ph.duration), str(ph.state)) for ph in prog.getPhases()]
        offset = float(prog.getOffset()) if hasattr(prog, "getOffset") else 0.0
        tls_programs[tid] = (str(chosen_pid), phases, offset)
    return tls_programs


def load_sumo_network(
    net_xml_path: str | Path,
    *,
    name: str | None = None,
    include_uturns: bool = False,
    compute_conflict_zones: bool = True,
    strict_signals: bool = False,
    min_yellow_s: float = 2.5,
    allow_permissive_g: bool = False,
    vehicle_length_m: float = 4.5,
    vehicle_width_m: float = 1.85,
) -> RoadNetwork:
    """Import a SUMO `.net.xml` (or `.net.xml.gz`) into a unified `RoadNetwork`.

    Extracts passenger approach lanes, internal `:J` turning polylines, crosswalks,
    swept-OBB conflict zones, and `<tlLogic>` signal programs. Loaded signal plans are
    audited by `validate_signal_plan`; invalid plans are marked `is_valid=False` (or
    raise `ValueError` when `strict_signals=True`).
    """
    import sumolib  # lazy optional dependency

    path = Path(net_xml_path)
    if not path.exists():
        raise FileNotFoundError(f"SUMO network not found: {path}")

    snet = sumolib.net.readNet(str(path), withInternal=True, withPrograms=True)
    net_name = name or path.name.replace(".net.xml.gz", "").replace(".net.xml", "")
    normal_edges = [e for e in snet.getEdges() if e.getFunction() == ""]

    lanes, raw_shapes = _extract_passenger_lanes(normal_edges)

    movements: dict[str, Movement] = {}
    movs_by_junc: dict[str, list[Movement]] = {}
    junc_to_tls: dict[str, str] = {}
    has_incoming_conn: set[str] = set()
    has_outgoing_conn: set[str] = set()

    for edge in normal_edges:
        for _, conns in edge.getOutgoing().items():
            for conn in conns:
                fl = conn.getFromLane()
                tl = conn.getToLane()
                if fl is None or tl is None:
                    continue
                fl_id = str(fl.getID())
                tl_id = str(tl.getID())
                if fl_id not in lanes or tl_id not in lanes:
                    continue
                turn = _sumo_dir_to_turn(conn.getDirection())
                if turn == "U" and not include_uturns:
                    continue

                jid = lanes[fl_id].to_junction
                via_pts = _extract_sumo_via_points(snet, conn, raw_shapes[fl_id], raw_shapes[tl_id])
                try:
                    mov_path = PolylinePath.from_points(
                        via_pts, resample_ds=0.25, smooth=len(via_pts) > 3
                    )
                except ValueError:
                    continue

                mid = f"{fl_id}->{tl_id}"
                if mid in movements:
                    continue
                tls_id = str(conn.getTLSID() or "")
                tl_idx = int(conn.getTLLinkIndex()) if tls_id else -1

                mov = Movement(
                    movement_id=mid,
                    junction_id=jid,
                    from_lane_id=fl_id,
                    to_lane_id=tl_id,
                    from_edge_id=lanes[fl_id].edge_id,
                    to_edge_id=lanes[tl_id].edge_id,
                    turn=turn,
                    speed_limit_mps=min(
                        lanes[fl_id].speed_limit_mps, lanes[tl_id].speed_limit_mps
                    ),
                    path=mov_path,
                    tl_link_index=tl_idx,
                )
                movements[mid] = mov
                movs_by_junc.setdefault(jid, []).append(mov)
                if tls_id and jid not in junc_to_tls:
                    junc_to_tls[jid] = tls_id
                has_outgoing_conn.add(fl_id)
                has_incoming_conn.add(tl_id)

    entry_lane_ids: list[str] = []
    exit_lane_ids: list[str] = []
    updated_lanes: dict[str, ApproachLane] = {}
    for lid, lane in lanes.items():
        is_ent = (lid not in has_incoming_conn) and (lid in has_outgoing_conn)
        is_ext = (lid not in has_outgoing_conn) and (lid in has_incoming_conn)
        updated_lanes[lid] = ApproachLane(
            lane_id=lane.lane_id,
            edge_id=lane.edge_id,
            from_junction=lane.from_junction,
            to_junction=lane.to_junction,
            lane_index=lane.lane_index,
            width_m=lane.width_m,
            speed_limit_mps=lane.speed_limit_mps,
            path=lane.path,
            is_entry=is_ent,
            is_exit=is_ext,
        )
        if is_ent:
            entry_lane_ids.append(lid)
        if is_ext:
            exit_lane_ids.append(lid)
    lanes = updated_lanes

    crosswalks_by_junc = _extract_crosswalks(snet)
    tls_programs = _extract_tls_programs(snet)

    inc_by_node: dict[str, list[str]] = {}
    out_by_node: dict[str, list[str]] = {}
    for lane in lanes.values():
        inc_by_node.setdefault(lane.to_junction, []).append(lane.lane_id)
        out_by_node.setdefault(lane.from_junction, []).append(lane.lane_id)

    junctions: dict[str, Junction] = {}
    relevant_node_ids = set(inc_by_node.keys()) | set(out_by_node.keys())
    node_map = {str(n.getID()): n for n in snet.getNodes()}

    for nid in sorted(relevant_node_ids):
        snode = node_map.get(nid)
        coord = snode.getCoord() if snode is not None else (0.0, 0.0)
        xy = (float(coord[0]), float(coord[1]))
        inc_ids = tuple(sorted(inc_by_node.get(nid, ())))
        out_ids = tuple(sorted(out_by_node.get(nid, ())))
        j_movs = sorted(movs_by_junc.get(nid, ()), key=lambda m: m.movement_id)

        radii = [
            math.hypot(
                float(lanes[lid].path.xy[-1, 0]) - xy[0],
                float(lanes[lid].path.xy[-1, 1]) - xy[1],
            )
            for lid in inc_ids
        ] + [
            math.hypot(
                float(lanes[lid].path.xy[0, 0]) - xy[0],
                float(lanes[lid].path.xy[0, 1]) - xy[1],
            )
            for lid in out_ids
        ]
        radius_m = float(np.median(radii)) if radii else 0.0

        inc_edges = {lanes[lid].edge_id for lid in inc_ids}
        out_edges = {lanes[lid].edge_id for lid in out_ids}
        tls_key = junc_to_tls.get(nid, nid)
        is_inter = (len(inc_edges) >= 2 and len(out_edges) >= 2) or (tls_key in tls_programs)

        conflicts: tuple[ConflictZone, ...] = ()
        if compute_conflict_zones and len(j_movs) >= 2:
            conflicts = _compute_junction_conflicts(
                j_movs,
                vehicle_length_m=vehicle_length_m,
                vehicle_width_m=vehicle_width_m,
                sample_ds=0.35,
            )

        sig_plan: SignalPlan | None = None
        if tls_key in tls_programs:
            prog_id, raw_phases, offset = tls_programs[tls_key]
            ctrl_movs = [m for m in j_movs if m.tl_link_index >= 0]
            if ctrl_movs and raw_phases:
                mov_ids = tuple(m.movement_id for m in ctrl_movs)
                projected_phases = tuple(
                    (
                        dur,
                        "".join(
                            state_str[m.tl_link_index]
                            if 0 <= m.tl_link_index < len(state_str)
                            else "G"
                            for m in ctrl_movs
                        ),
                    )
                    for dur, state_str in raw_phases
                )
                raw_plan = SignalPlan(
                    junction_id=nid,
                    program_id=prog_id,
                    movement_ids=mov_ids,
                    phases=projected_phases,
                    offset_s=offset,
                )
                ok, errs = validate_signal_plan(
                    raw_plan,
                    conflicts,
                    min_yellow_s=min_yellow_s,
                    require_all_red=False,
                    allow_permissive_g=allow_permissive_g,
                )
                sig_plan = SignalPlan(
                    junction_id=raw_plan.junction_id,
                    program_id=raw_plan.program_id,
                    movement_ids=raw_plan.movement_ids,
                    phases=raw_plan.phases,
                    offset_s=raw_plan.offset_s,
                    is_valid=ok,
                    validation_errors=tuple(errs),
                )
                if strict_signals and not ok:
                    raise ValueError(
                        f"Invalid SignalPlan at junction {nid!r} in {path.name}: {errs[:3]}"
                    )

        junctions[nid] = Junction(
            junction_id=nid,
            xy=xy,
            radius_m=radius_m,
            incoming_lane_ids=inc_ids,
            outgoing_lane_ids=out_ids,
            movement_ids=tuple(m.movement_id for m in j_movs),
            conflicts=conflicts,
            signal_plan=sig_plan,
            crosswalks=tuple(crosswalks_by_junc.get(nid, ())),
            is_intersection=is_inter,
        )

    return RoadNetwork(
        name=net_name,
        junctions=junctions,
        lanes=lanes,
        movements=movements,
        entry_lane_ids=sorted(entry_lane_ids),
        exit_lane_ids=sorted(exit_lane_ids),
    )


__all__ = ["load_sumo_network"]
