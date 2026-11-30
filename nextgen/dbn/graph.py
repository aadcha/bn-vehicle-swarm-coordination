"""Causal per-intersection V2V/V2X candidate graph extraction.

Unified extractor used identically during training and evaluation for:
- Vehicle-vehicle `CONFLICT` pairs (crossing, merging, and diverging lane fans) using
  ±L/2 adjacent-lane-extended swept-OBB conflict zones.
- Vehicle-vehicle `FOLLOW` chains (same-approach, interior movement, cross-stub, and corridor).
- Crosswalk `PEDESTRIAN` root nodes (`priority = +inf`) using exact crosswalk conflict geometry.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import logging
import math
from typing import Any

import numpy as np

from nextgen.dbn.dag import (
    CandidateGraph,
    DirectedDBNGraph,
    enforce_lane_monotone_priority,
    orient_candidate_graph,
)
from nextgen.dbn.features import (
    CONFLICT_SUBTYPE_CROSSING,
    CONFLICT_SUBTYPE_DIVERGING,
    CONFLICT_SUBTYPE_MERGING,
    CONFLICT_SUBTYPE_NONE,
    DBN_GRAPH_SCHEMA_VERSION,
    EDGE_FEAT_DIM,
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_NAMES,
    EDGE_TYPE_PEDESTRIAN,
    NODE_FEAT_DIM,
    NODE_TYPE_PEDESTRIAN,
    NODE_TYPE_VEHICLE,
    N_TIME_BINS,
    R_COMM_DEFAULT_M,
    TIME_BIN_EDGES_S,
    TIME_BIN_OFFSETS_S,
    _encode_directed_edge,
    _encode_pedestrian_node,
    _encode_vehicle_node,
)
from nextgen.dbn.kinematics import (
    PRIORITY_IN_ZONE_BONUS,
    PRIORITY_LANE_EPS,
    PRIORITY_WAIT_MAX_S,
    PRIORITY_WAIT_RATE_PER_S,
    analytical_free_eta,
    compute_conflict_overlap_matrix,
    compute_movement_free_eta_to_s,
    compute_route_curve_lookahead,
    compute_vehicle_priority_anchor,
    get_extended_conflict_table,
    movement_conflict_ref_s,
    movement_curve_speed_mps,
)
from nextgen.env.geometry import jerk_stopping_distance
from nextgen.env.network import Movement, RoadNetwork
from nextgen.env.pedestrians import (
    CrosswalkConflictTable,
    PedestrianV2XState,
    get_crosswalk_conflict_table,
)
from nextgen.env.simulator import VehicleV2VState

logger = logging.getLogger(__name__)

_CONFLICT_TYPE_TO_SUBTYPE: dict[str, int] = {
    "crossing": CONFLICT_SUBTYPE_CROSSING,
    "merging": CONFLICT_SUBTYPE_MERGING,
    "diverging": CONFLICT_SUBTYPE_DIVERGING,
}


@dataclass(frozen=True)
class PedestrianV2VState:
    """Lightweight causal crosswalk pedestrian state (root node, `node_type == 1`)."""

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


def _as_pedestrian_v2x(
    ped: PedestrianV2XState | PedestrianV2VState,
    cw_table: CrosswalkConflictTable,
) -> PedestrianV2XState:
    """Normalize `PedestrianV2VState` to `PedestrianV2XState`, failing loudly on unknown crosswalks."""
    if isinstance(ped, PedestrianV2XState):
        return ped
    cw = cw_table.crosswalks.get(ped.crosswalk_id)
    if cw is None:
        logger.error("Pedestrian %r references unknown crosswalk_id %r.", ped.id, ped.crosswalk_id)
        raise ValueError(f"Unknown crosswalk_id {ped.crosswalk_id!r} for pedestrian {ped.id!r}.")

    x0, y0 = float(cw.start_xy[0]), float(cw.start_xy[1])
    x1, y1 = float(cw.end_xy[0]), float(cw.end_xy[1])
    dx, dy = x1 - x0, y1 - y0
    cw_len = math.hypot(dx, dy)
    if cw_len <= 1e-6:
        raise ValueError(f"Degenerate zero-length crosswalk {ped.crosswalk_id!r}.")

    tx, ty = dx / cw_len, dy / cw_len
    direction = 1 if (math.cos(float(ped.yaw)) * tx + math.sin(float(ped.yaw)) * ty) >= 0.0 else -1
    if direction == 1:
        u_proj = (float(ped.x) - x0) * tx + (float(ped.y) - y0) * ty
    else:
        u_proj = (x1 - float(ped.x)) * tx + (y1 - float(ped.y)) * ty

    is_cross = float(ped.dist_to_conflict) <= 0.0 and float(ped.free_eta) <= 1e-6
    state_name = "crossing" if is_cross else ("waiting_curb" if float(ped.v) <= 0.1 else "approaching_curb")
    return PedestrianV2XState(
        id=ped.id,
        x=float(ped.x),
        y=float(ped.y),
        yaw=float(ped.yaw),
        v=float(ped.v),
        v_walk=max(0.5, float(ped.v_max)),
        crosswalk_id=ped.crosswalk_id,
        junction_id=ped.junction_id,
        state=state_name,  # type: ignore[arg-type]
        direction=direction,
        u_along_crosswalk=max(0.0, min(cw_len, u_proj)) if is_cross else -max(0.0, float(ped.dist_to_conflict)),
        crosswalk_len=cw_len,
        radius_m=0.5 * max(0.2, float(ped.L)),
        lat_offset_m=0.0,
        est_time_to_step_off_s=0.0 if is_cross else max(0.0, float(ped.free_eta)),
        wait_elapsed_s=0.0,
    )


def project_vehicle_to_junction(st: VehicleV2VState, junction_id: str) -> VehicleV2VState | None:
    """Return vehicle state viewed from `junction_id` if it is the current or an upcoming junction."""
    if st.current_junction == junction_id:
        return st
    for ref in st.upcoming_junctions:
        if ref.junction_id == junction_id:
            return replace(
                st,
                current_junction=ref.junction_id,
                upcoming_movement_id=ref.movement_id,
                dist_to_junction=ref.dist_to_junction,
                in_junction=ref.in_junction,
                turn_intent=ref.turn_intent,
                free_eta=ref.free_eta,
            )
    return None


def _adj_can_reach(adj: list[list[int]], start: int, target: int) -> bool:
    if start == target:
        return True
    seen = {start}
    stack = [start]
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
    z0i = np.zeros(0, dtype=np.int64)
    z0f = np.zeros(0, dtype=np.float32)
    z0b = np.zeros(0, dtype=bool)
    return CandidateGraph(
        junction_id=junction_id,
        node_ids=node_ids,
        node_types=node_types if node_types is not None else np.zeros(n, dtype=np.int64),
        node_feats=node_feats if node_feats is not None else np.zeros((n, NODE_FEAT_DIM), dtype=np.float32),
        free_conflict_eta=free_etas if free_etas is not None else np.zeros(n, dtype=np.float32),
        priority_anchor=priority_anchors if priority_anchors is not None else np.zeros(n, dtype=np.float32),
        pair_u=z0i,
        pair_v=z0i,
        pair_edge_type=z0i,
        pair_conflict_subtype=z0i,
        pair_fixed_dir=z0b,
        edge_feats_uv=np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32),
        edge_feats_vu=np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32),
        tau_in_u=z0f,
        tau_out_u=z0f,
        tau_in_v=z0f,
        tau_out_v=z0f,
        d_enter_u=z0f,
        d_exit_u=z0f,
        d_enter_v=z0f,
        d_exit_v=z0f,
        follow_gap_m=z0f,
        overlap_uv=np.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=np.float32),
        overlap_vu=np.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=np.float32),
        follow_pairs_ordered=follow_pairs_ordered,
    )


@dataclass
class _PairAccumulator:
    """Collects candidate pairs and assembles dense numpy arrays for `CandidateGraph`."""

    radius: float
    pair_u: list[int] = field(default_factory=list)
    pair_v: list[int] = field(default_factory=list)
    pair_etype: list[int] = field(default_factory=list)
    pair_ctype: list[int] = field(default_factory=list)
    pair_fixed: list[bool] = field(default_factory=list)
    ef_uv: list[np.ndarray] = field(default_factory=list)
    ef_vu: list[np.ndarray] = field(default_factory=list)
    tin_u: list[float] = field(default_factory=list)
    tout_u: list[float] = field(default_factory=list)
    tin_v: list[float] = field(default_factory=list)
    tout_v: list[float] = field(default_factory=list)
    den_u: list[float] = field(default_factory=list)
    dex_u: list[float] = field(default_factory=list)
    den_v: list[float] = field(default_factory=list)
    dex_v: list[float] = field(default_factory=list)
    fgap: list[float] = field(default_factory=list)
    ov_uv: list[np.ndarray] = field(default_factory=list)
    ov_vu: list[np.ndarray] = field(default_factory=list)

    def add(
        self,
        u: int,
        v: int,
        etype: int,
        ctype: int,
        fixed: bool,
        kin_u: tuple[float, float, float, float],
        kin_v: tuple[float, float, float, float],
        tw_u: tuple[float, float],
        tw_v: tuple[float, float],
        d_u: tuple[float, float, float],
        d_v: tuple[float, float, float],
        *,
        fgap: float = 0.0,
        is_exit_cw: bool = False,
        ped_crossing: bool = False,
    ) -> None:
        self.pair_u.append(u)
        self.pair_v.append(v)
        self.pair_etype.append(etype)
        self.pair_ctype.append(ctype)
        self.pair_fixed.append(fixed)
        self.tin_u.append(float(tw_u[0]))
        self.tout_u.append(float(tw_u[1]))
        self.tin_v.append(float(tw_v[0]))
        self.tout_v.append(float(tw_v[1]))
        self.den_u.append(float(d_u[0]))
        self.dex_u.append(float(d_u[1]))
        self.den_v.append(float(d_v[0]))
        self.dex_v.append(float(d_v[1]))
        self.fgap.append(float(fgap))
        self.ef_uv.append(
            _encode_directed_edge(
                *kin_u,
                *kin_v,
                etype,
                ctype,
                *tw_u,
                *tw_v,
                self.radius,
                d_enter_dst=fgap if etype == EDGE_TYPE_FOLLOW else d_v[0],
                d_stop_dst=d_v[2],
                is_exit_crosswalk=is_exit_cw,
                ped_src_is_crossing=ped_crossing,
            )
        )
        self.ef_vu.append(
            _encode_directed_edge(
                *kin_v,
                *kin_u,
                etype,
                ctype,
                *tw_v,
                *tw_u,
                self.radius,
                d_enter_dst=fgap if etype == EDGE_TYPE_FOLLOW else d_u[0],
                d_stop_dst=d_u[2],
                is_exit_crosswalk=is_exit_cw,
                ped_src_is_crossing=False,
            )
        )
        self.ov_uv.append(compute_conflict_overlap_matrix(*tw_u, *tw_v, etype))
        self.ov_vu.append(compute_conflict_overlap_matrix(*tw_v, *tw_u, etype))

    def build_graph(
        self,
        junction_id: str,
        node_ids: tuple[str, ...],
        node_types: np.ndarray,
        node_feats: np.ndarray,
        free_etas: np.ndarray,
        priority_anchors: np.ndarray,
        follow_pairs_ordered: tuple[tuple[int, int], ...],
    ) -> CandidateGraph:
        if not self.pair_u:
            return _empty_candidate_graph(
                junction_id, node_ids, node_types, node_feats, free_etas, priority_anchors, follow_pairs_ordered
            )
        return CandidateGraph(
            junction_id=junction_id,
            node_ids=node_ids,
            node_types=node_types,
            node_feats=node_feats,
            free_conflict_eta=free_etas,
            priority_anchor=priority_anchors,
            pair_u=np.asarray(self.pair_u, dtype=np.int64),
            pair_v=np.asarray(self.pair_v, dtype=np.int64),
            pair_edge_type=np.asarray(self.pair_etype, dtype=np.int64),
            pair_conflict_subtype=np.asarray(self.pair_ctype, dtype=np.int64),
            pair_fixed_dir=np.asarray(self.pair_fixed, dtype=bool),
            edge_feats_uv=np.stack(self.ef_uv, axis=0),
            edge_feats_vu=np.stack(self.ef_vu, axis=0),
            tau_in_u=np.asarray(self.tin_u, dtype=np.float32),
            tau_out_u=np.asarray(self.tout_u, dtype=np.float32),
            tau_in_v=np.asarray(self.tin_v, dtype=np.float32),
            tau_out_v=np.asarray(self.tout_v, dtype=np.float32),
            d_enter_u=np.asarray(self.den_u, dtype=np.float32),
            d_exit_u=np.asarray(self.dex_u, dtype=np.float32),
            d_enter_v=np.asarray(self.den_v, dtype=np.float32),
            d_exit_v=np.asarray(self.dex_v, dtype=np.float32),
            follow_gap_m=np.asarray(self.fgap, dtype=np.float32),
            overlap_uv=np.stack(self.ov_uv, axis=0),
            overlap_vu=np.stack(self.ov_vu, axis=0),
            follow_pairs_ordered=follow_pairs_ordered,
        )


def _add_follow_chains(
    pairs: _PairAccumulator,
    vehs: list[VehicleV2VState],
    orig_vehs: list[VehicleV2VState],
    veh_from_lane: list[str | None],
    veh_mov_id: list[str | None],
    veh_mov_obj: list[Movement | None],
    veh_is_primary: list[bool],
    veh_d_stop: list[float],
    vid_to_idx: dict[str, int],
    n_tot: int,
    radius: float,
    network: RoadNetwork,
    ext_conflicts: dict[tuple[str, str], Any],
) -> tuple[list[tuple[int, int]], set[tuple[int, int]]]:
    """Add acyclic FOLLOW chains across interior movements, primary approaches, and upstream stubs."""
    n_veh = len(vehs)
    follow_pairs_ordered: list[tuple[int, int]] = []
    follow_pair_set: set[tuple[int, int]] = set()
    follow_adj: list[list[int]] = [[] for _ in range(n_tot)]

    def _try_add(lead_i: int, foll_i: int) -> None:
        if lead_i == foll_i or (lead_i, foll_i) in follow_pair_set or _adj_can_reach(follow_adj, foll_i, lead_i):
            return
        st_l, st_f = vehs[lead_i], vehs[foll_i]
        ml_id, mf_id = veh_mov_id[lead_i], veh_mov_id[foll_i]
        # Once the leader enters a diverging branch inside the junction, treat the pair as CONFLICT instead.
        if (
            st_l.in_junction
            and ml_id is not None
            and mf_id is not None
            and ml_id != mf_id
            and ((ml_id, mf_id) in ext_conflicts or network.conflict_between(ml_id, mf_id) is not None)
        ):
            return

        follow_pair_set.add((lead_i, foll_i))
        follow_pairs_ordered.append((lead_i, foll_i))
        follow_adj[lead_i].append(foll_i)

        tau_l = compute_movement_free_eta_to_s(st_l, veh_mov_obj[lead_i], 0.0)
        tau_f = compute_movement_free_eta_to_s(st_f, veh_mov_obj[foll_i], 0.0)
        v_ref = max(3.0, min(float(st_l.v_max), float(st_f.v_max), max(float(st_l.v), float(st_f.v), 4.0)))
        h_foll = (0.5 * (float(st_l.L) + float(st_f.L)) + 2.5) / v_ref
        orig_f = orig_vehs[foll_i]
        if orig_f.leader_id == st_l.id and math.isfinite(orig_f.leader_gap_m):
            gap_m = max(0.0, float(orig_f.leader_gap_m))
        else:
            gap_m = max(
                0.0,
                float(st_f.dist_to_junction) - float(st_l.dist_to_junction) - 0.5 * (float(st_l.L) + float(st_f.L)),
            )
        pairs.add(
            lead_i,
            foll_i,
            EDGE_TYPE_FOLLOW,
            CONFLICT_SUBTYPE_NONE,
            True,
            (st_l.x, st_l.y, st_l.yaw, st_l.v),
            (st_f.x, st_f.y, st_f.yaw, st_f.v),
            (tau_l, tau_l + h_foll),
            (tau_f, tau_f + h_foll),
            (0.0, 0.0, veh_d_stop[lead_i]),
            (gap_m, gap_m, veh_d_stop[foll_i]),
            fgap=gap_m,
        )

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
            _try_add(chain[k], chain[k + 1])

    for flid in sorted(primary_on_approach.keys()):
        chain = primary_on_approach[flid]
        chain.sort(key=lambda idx: (float(vehs[idx].dist_to_junction), vehs[idx].id))
        for k in range(len(chain) - 1):
            _try_add(chain[k], chain[k + 1])
        lid = orig_vehs[chain[0]].leader_id
        if lid is not None and lid in vid_to_idx:
            li = vid_to_idx[lid]
            if float(vehs[li].dist_to_junction) < float(vehs[chain[0]].dist_to_junction) - 1e-6:
                _try_add(li, chain[0])

    for flid, phys_seg in sorted(upstream_by_phys_seg.keys()):
        u_chain = upstream_by_phys_seg[(flid, phys_seg)]
        u_chain.sort(key=lambda idx: (float(vehs[idx].dist_to_junction), vehs[idx].id))
        for k in range(len(u_chain) - 1):
            _try_add(u_chain[k], u_chain[k + 1])
        u_front = u_chain[0]
        orig_f = orig_vehs[u_front]
        linked = False
        if (
            orig_f.leader_id is not None
            and math.isfinite(orig_f.leader_gap_m)
            and float(orig_f.leader_gap_m) <= radius
            and orig_f.leader_id in vid_to_idx
        ):
            li = vid_to_idx[orig_f.leader_id]
            if float(vehs[li].dist_to_junction) < float(vehs[u_front].dist_to_junction) - 1e-6:
                _try_add(li, u_front)
                linked = True
        if not linked and flid in primary_on_approach:
            p_rear = primary_on_approach[flid][-1]
            if float(vehs[p_rear].dist_to_junction) < float(vehs[u_front].dist_to_junction) - 1e-6:
                _try_add(p_rear, u_front)

    # Catch any remaining simulator-reported physical leader links within comms radius.
    for foll_i in range(n_veh):
        orig_f = orig_vehs[foll_i]
        lid = orig_f.leader_id
        if lid is not None and math.isfinite(orig_f.leader_gap_m) and float(orig_f.leader_gap_m) <= radius:
            li = vid_to_idx.get(lid)
            if li is not None and li != foll_i:
                if float(vehs[li].dist_to_junction) < float(vehs[foll_i].dist_to_junction) - 1e-6:
                    _try_add(li, foll_i)

    follow_pairs_ordered.sort(
        key=lambda p: (
            float(vehs[p[0]].dist_to_junction),
            float(vehs[p[1]].dist_to_junction),
            vehs[p[0]].id,
            vehs[p[1]].id,
        )
    )
    return follow_pairs_ordered, follow_pair_set


def _add_conflict_pairs(
    pairs: _PairAccumulator,
    vehs: list[VehicleV2VState],
    veh_mov_id: list[str | None],
    veh_mov_obj: list[Movement | None],
    veh_d_stop: list[float],
    follow_pair_set: set[tuple[int, int]],
    network: RoadNetwork,
    ext_conflicts: dict[tuple[str, str], Any],
) -> None:
    """Add vehicle-vehicle crossing, merging, and diverging CONFLICT candidate pairs."""
    n_veh = len(vehs)
    for a in range(n_veh - 1):
        ma_id = veh_mov_id[a]
        if ma_id is None:
            continue
        st_a, mov_a = vehs[a], veh_mov_obj[a]
        len_adj_a = 0.5 * max(0.0, float(st_a.L) - 4.5)
        for b in range(a + 1, n_veh):
            if (a, b) in follow_pair_set or (b, a) in follow_pair_set:
                continue
            mb_id = veh_mov_id[b]
            if mb_id is None or ma_id == mb_id:
                continue
            cz = ext_conflicts.get((ma_id, mb_id)) or network.conflict_between(ma_id, mb_id)
            if cz is None:
                continue

            st_b, mov_b = vehs[b], veh_mov_obj[b]
            len_adj_b = 0.5 * max(0.0, float(st_b.L) - 4.5)
            d_en_a = float(st_a.dist_to_junction) + float(cz.s_enter_a) - len_adj_a
            d_ex_a = float(st_a.dist_to_junction) + float(cz.s_exit_a) + len_adj_a
            d_en_b = float(st_b.dist_to_junction) + float(cz.s_enter_b) - len_adj_b
            d_ex_b = float(st_b.dist_to_junction) + float(cz.s_exit_b) + len_adj_b
            if d_ex_a <= -0.25 or d_ex_b <= -0.25:
                continue

            ti_a = compute_movement_free_eta_to_s(st_a, mov_a, float(cz.s_enter_a) - len_adj_a)
            to_a = max(ti_a + 0.15, compute_movement_free_eta_to_s(st_a, mov_a, float(cz.s_exit_a) + len_adj_a))
            ti_b = compute_movement_free_eta_to_s(st_b, mov_b, float(cz.s_enter_b) - len_adj_b)
            to_b = max(ti_b + 0.15, compute_movement_free_eta_to_s(st_b, mov_b, float(cz.s_exit_b) + len_adj_b))
            if cz.conflict_type not in _CONFLICT_TYPE_TO_SUBTYPE:
                raise ValueError(f"Unknown ConflictZone.conflict_type={cz.conflict_type!r}.")
            pairs.add(
                a,
                b,
                EDGE_TYPE_CONFLICT,
                _CONFLICT_TYPE_TO_SUBTYPE[cz.conflict_type],
                False,
                (st_a.x, st_a.y, st_a.yaw, st_a.v),
                (st_b.x, st_b.y, st_b.yaw, st_b.v),
                (ti_a, to_a),
                (ti_b, to_b),
                (d_en_a, d_ex_a, veh_d_stop[a]),
                (d_en_b, d_ex_b, veh_d_stop[b]),
            )


def _add_pedestrian_pairs(
    pairs: _PairAccumulator,
    peds_v2x: list[PedestrianV2XState],
    vehs: list[VehicleV2VState],
    veh_mov_obj: list[Movement | None],
    veh_d_stop: list[float],
    cw_table: CrosswalkConflictTable,
) -> None:
    """Add fixed-direction PEDESTRIAN -> VEHICLE root edges from exact crosswalk geometry."""
    n_veh = len(vehs)
    for k, ped in enumerate(peds_v2x):
        p_idx = n_veh + k
        u_cur = max(0.0, float(ped.u_along_crosswalk))
        v_w = max(0.5, float(ped.v_walk))
        t_step = float(ped.est_time_to_step_off_s)
        ped_cross = ped.state == "crossing"

        for v_idx, st_v in enumerate(vehs):
            mov_v = veh_mov_obj[v_idx]
            if mov_v is None:
                continue
            cc = cw_table.conflict_between(mov_v.movement_id, ped.crosswalk_id)
            if cc is None:
                continue
            if ped.direction == 1:
                u_en, u_ex = cc.u_enter_ped, cc.u_exit_ped
            else:
                u_en, u_ex = cc.crosswalk_len - cc.u_exit_ped, cc.crosswalk_len - cc.u_enter_ped
            if ped_cross and float(ped.u_along_crosswalk) >= u_ex + 0.10:
                continue

            len_adj_v = 0.5 * max(0.0, float(st_v.L) - 4.5)
            d_en_v = float(st_v.dist_to_junction) + float(cc.s_enter_veh) - len_adj_v
            d_ex_v = float(st_v.dist_to_junction) + float(cc.s_exit_veh) + len_adj_v
            if d_ex_v <= -0.25:
                continue

            ti_p = t_step + (u_en - u_cur) / v_w
            to_p = max(ti_p + 0.20, t_step + (u_ex - u_cur) / v_w)
            ti_v = compute_movement_free_eta_to_s(st_v, mov_v, float(cc.s_enter_veh) - len_adj_v)
            to_v = max(ti_v + 0.20, compute_movement_free_eta_to_s(st_v, mov_v, float(cc.s_exit_veh) + len_adj_v))
            pairs.add(
                p_idx,
                v_idx,
                EDGE_TYPE_PEDESTRIAN,
                CONFLICT_SUBTYPE_CROSSING,
                True,
                (ped.x, ped.y, ped.yaw, ped.v),
                (st_v.x, st_v.y, st_v.yaw, st_v.v),
                (ti_p, to_p),
                (ti_v, to_v),
                (0.0, 0.0, 0.0),
                (d_en_v, d_ex_v, veh_d_stop[v_idx]),
                is_exit_cw=bool(cc.is_exit_crosswalk),
                ped_crossing=ped_cross,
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
    """Build the strictly causal candidate interaction graph for one junction."""
    if junction_id not in network.junctions:
        raise ValueError(f"Unknown junction_id {junction_id!r} for network {network.name!r}.")
    jx, jy = network.junctions[junction_id].xy
    radius = float(r_comm_m)
    wait_map = waiting_age_by_vid or {}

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
    vehs = [p[0] for p in vehs_pairs]
    orig_vehs = [p[1] for p in vehs_pairs]

    cw_table = get_crosswalk_conflict_table(network) if pedestrians else None
    peds_v2x: list[PedestrianV2XState] = []
    seen_pids: set[str] = set()
    for raw_ped in pedestrians:
        if (
            raw_ped.id not in seen_pids
            and raw_ped.junction_id == junction_id
            and math.hypot(float(raw_ped.x) - jx, float(raw_ped.y) - jy) <= radius + 1e-9
        ):
            assert cw_table is not None
            peds_v2x.append(_as_pedestrian_v2x(raw_ped, cw_table))
            seen_pids.add(raw_ped.id)
    peds_v2x.sort(key=lambda p: p.id)

    n_veh = len(vehs)
    n_tot = n_veh + len(peds_v2x)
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
            raise ValueError(
                f"Vehicle {st.id!r} projected onto junction {junction_id!r} has non-finite dist_to_junction."
            )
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
        node_feats[idx] = _encode_vehicle_node(
            st,
            (jx, jy),
            ref_eta,
            radius,
            d_ref_enter_m=float(st.dist_to_junction) + float(s_ref),
            waiting_age_s=w_age,
        )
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

    pairs = _PairAccumulator(radius=radius)
    ext_conflicts = get_extended_conflict_table(network)
    follow_pairs_ordered, follow_pair_set = _add_follow_chains(
        pairs,
        vehs,
        orig_vehs,
        veh_from_lane,
        veh_mov_id,
        veh_mov_obj,
        veh_is_primary,
        veh_d_stop,
        vid_to_idx,
        n_tot,
        radius,
        network,
        ext_conflicts,
    )
    _add_conflict_pairs(
        pairs, vehs, veh_mov_id, veh_mov_obj, veh_d_stop, follow_pair_set, network, ext_conflicts
    )
    if peds_v2x:
        assert cw_table is not None
        _add_pedestrian_pairs(pairs, peds_v2x, vehs, veh_mov_obj, veh_d_stop, cw_table)

    return pairs.build_graph(
        junction_id,
        tuple(node_ids),
        node_types,
        node_feats,
        free_etas,
        priority_anchors,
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
    """Build a causal corridor `FOLLOW` candidate graph for mid-block and cross-boundary leaders."""
    radius = float(r_comm_m)
    wait_map = waiting_age_by_vid or {}
    needed_pairs: list[tuple[str, str]] = []
    needed_nodes: set[str] = set()

    for vid in sorted(v2v_states.keys()):
        st = v2v_states[vid]
        if vid not in in_any_junction:
            needed_nodes.add(vid)
        lid = st.leader_id
        if (
            lid is not None
            and lid in v2v_states
            and math.isfinite(st.leader_gap_m)
            and float(st.leader_gap_m) <= radius
            and (lid, vid) not in junction_covered_follow
        ):
            needed_pairs.append((lid, vid))
            needed_nodes.update((lid, vid))
    if not needed_nodes:
        return _empty_candidate_graph("__corridor__")

    node_ids = tuple(sorted(needed_nodes))
    id_to_idx = {vid: idx for idx, vid in enumerate(node_ids)}
    n = len(node_ids)
    node_types = np.full(n, NODE_TYPE_VEHICLE, dtype=np.int64)
    node_feats = np.zeros((n, NODE_FEAT_DIM), dtype=np.float32)
    free_etas = np.zeros(n, dtype=np.float32)
    priority_anchors = np.zeros(n, dtype=np.float32)
    d_stops = np.zeros(n, dtype=np.float64)

    for idx, vid in enumerate(node_ids):
        st = v2v_states[vid]
        w_age = float(wait_map.get(vid, 0.0))
        d_stops[idx] = jerk_stopping_distance(float(st.v), float(st.a), float(st.a_min), 4.0, dt_ctrl=0.10)
        if (
            st.current_junction is not None
            and st.current_junction in network.junctions
            and math.isfinite(st.dist_to_junction)
        ):
            jxy = network.junctions[st.current_junction].xy
            eta_ref = float(st.free_eta) if math.isfinite(st.free_eta) else 10.0
            p_anch = compute_vehicle_priority_anchor(st, network, waiting_age_s=w_age)
            d_ref = float(st.dist_to_junction)
        else:
            # Mid-block exit vehicle with no junction ahead: project a virtual 30m anchor along heading.
            jxy = (float(st.x) + 30.0 * math.cos(float(st.yaw)), float(st.y) + 30.0 * math.sin(float(st.yaw)))
            v_nom = max(2.0, min(float(st.v_max), float(st.speed_limit)))
            eta_ref = analytical_free_eta(30.0, st.v, v_nom, st.a_max)
            p_anch = -float(st.route_remaining) / v_nom
            d_ref = 30.0
        node_feats[idx] = _encode_vehicle_node(st, jxy, eta_ref, radius, d_ref_enter_m=d_ref, waiting_age_s=w_age)
        free_etas[idx] = float(max(-2.0, min(20.0, eta_ref)))
        priority_anchors[idx] = float(p_anch)

    needed_pairs.sort(
        key=lambda pair: (
            float(v2v_states[pair[1]].leader_gap_m),
            float(v2v_states[pair[0]].route_remaining),
            pair[0],
            pair[1],
        )
    )
    corr_adj: list[list[int]] = [[] for _ in range(n)]
    pairs = _PairAccumulator(radius=radius)
    follow_ordered: list[tuple[int, int]] = []

    for lid, fid in needed_pairs:
        u, v = id_to_idx[lid], id_to_idx[fid]
        if u == v or _adj_can_reach(corr_adj, v, u):
            continue
        corr_adj[u].append(v)
        follow_ordered.append((u, v))

        st_l, st_f = v2v_states[lid], v2v_states[fid]
        gap = max(0.0, float(st_f.leader_gap_m))
        d_cc = gap + 0.5 * (float(st_l.L) + float(st_f.L))
        v_lim_l = max(0.5, min(float(st_l.v_max), float(st_l.speed_limit)))
        v_lim_f = max(0.5, min(float(st_f.v_max), float(st_f.speed_limit)))
        tau_l = analytical_free_eta(15.0, st_l.v, v_lim_l, st_l.a_max)
        tau_f = analytical_free_eta(15.0 + d_cc, st_f.v, v_lim_f, st_f.a_max)
        v_ref = max(3.0, min(float(st_l.v_max), float(st_f.v_max), max(float(st_l.v), float(st_f.v), 4.0)))
        h_f = (0.5 * (float(st_l.L) + float(st_f.L)) + 2.5) / v_ref
        pairs.add(
            u,
            v,
            EDGE_TYPE_FOLLOW,
            CONFLICT_SUBTYPE_NONE,
            True,
            (st_l.x, st_l.y, st_l.yaw, st_l.v),
            (st_f.x, st_f.y, st_f.yaw, st_f.v),
            (tau_l, tau_l + h_f),
            (tau_f, tau_f + h_f),
            (0.0, 0.0, float(d_stops[u])),
            (gap, gap, float(d_stops[v])),
            fgap=gap,
        )

    return pairs.build_graph(
        "__corridor__",
        node_ids,
        node_types,
        node_feats,
        free_etas,
        priority_anchors,
        tuple(follow_ordered),
    )


__all__ = [
    "CONFLICT_SUBTYPE_CROSSING",
    "CONFLICT_SUBTYPE_DIVERGING",
    "CONFLICT_SUBTYPE_MERGING",
    "CONFLICT_SUBTYPE_NONE",
    "CandidateGraph",
    "DBN_GRAPH_SCHEMA_VERSION",
    "DirectedDBNGraph",
    "EDGE_FEAT_DIM",
    "EDGE_TYPE_CONFLICT",
    "EDGE_TYPE_FOLLOW",
    "EDGE_TYPE_NAMES",
    "EDGE_TYPE_PEDESTRIAN",
    "NODE_FEAT_DIM",
    "NODE_TYPE_PEDESTRIAN",
    "NODE_TYPE_VEHICLE",
    "N_TIME_BINS",
    "PRIORITY_IN_ZONE_BONUS",
    "PRIORITY_LANE_EPS",
    "PRIORITY_WAIT_MAX_S",
    "PRIORITY_WAIT_RATE_PER_S",
    "PedestrianV2VState",
    "R_COMM_DEFAULT_M",
    "TIME_BIN_EDGES_S",
    "TIME_BIN_OFFSETS_S",
    "_encode_directed_edge",
    "_encode_pedestrian_node",
    "_encode_vehicle_node",
    "analytical_free_eta",
    "compute_conflict_overlap_matrix",
    "compute_movement_free_eta_to_s",
    "compute_route_curve_lookahead",
    "compute_vehicle_priority_anchor",
    "enforce_lane_monotone_priority",
    "extract_candidate_graph",
    "extract_corridor_follow_graph",
    "get_extended_conflict_table",
    "movement_conflict_ref_s",
    "movement_curve_speed_mps",
    "orient_candidate_graph",
    "project_vehicle_to_junction",
]
