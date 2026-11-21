"""Unified strictly causal Emergent DBN Swarm Coordinator (`pure` & `meu` modes).

Implements uniform `reset(network)` and `act(sim) -> dict[str, float]` controller API
matching Stage 2 baselines, plus pure functional `act_from_states(...)` for exact prefix
causality testing (I-D1) and counterfactual DBN ablation auditing (I-D2).

Unifies intersection DBNs and cross-boundary / mid-block same-lane `FOLLOW` interactions
strictly inside `NeuralDBNUpdater` so EVERY cross-vehicle interaction passes through the
explicit CS 238 DBN graph and respects all ablation modes (`"none"`, `"empty_edges"`,
`"uniform_cpd"`, `"shuffled_parents"`) with zero bypass.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from nextgen.dbn.cpd import (
    AblationMode,
    DBNBeliefCache,
    IntersectionDBNPosteriors,
    IntersectionDBNState,
    N_ACTION,
    VALID_ABLATION_MODES,
    _deterministic_derangement,
    infer_dbn_posteriors,
)
from nextgen.dbn.graph import (
    CONFLICT_SUBTYPE_CROSSING,
    CONFLICT_SUBTYPE_NONE,
    CandidateGraph,
    EDGE_FEAT_DIM,
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_NAMES,
    EDGE_TYPE_PEDESTRIAN,
    NODE_FEAT_DIM,
    NODE_TYPE_PEDESTRIAN,
    NODE_TYPE_VEHICLE,
    N_TIME_BINS,
    PedestrianV2VState,
    R_COMM_DEFAULT_M,
    TIME_BIN_EDGES_S,
    _encode_directed_edge,
    _encode_pedestrian_node,
    _encode_vehicle_node,
    analytical_free_eta,
    compute_conflict_overlap_matrix,
    compute_movement_free_eta_to_s,
    extract_candidate_graph,
    movement_curve_speed_mps,
    project_vehicle_to_junction,
)
from nextgen.dbn.neural_updater import NeuralDBNUpdater, UnlearnedPriorDBN
from nextgen.env.network import GRAVITY_MPS2, Movement, RoadNetwork
from nextgen.env.pedestrians import (
    CrosswalkConflict,
    PedestrianV2XState,
    get_crosswalk_conflict_table,
)
from nextgen.env.simulator import TrafficSimulator, VehicleV2VState
from nextgen.policy.meu import MEUConfig, MEUResult, select_meu_action
from nextgen.policy.weaving_policy import (
    DBNWeavingPolicy,
    PARENT_FEAT_DIM,
    ParentBeliefMessage,
    VehicleDBNContext,
    build_ego_feature_vector,
    build_parent_feature_vector,
    norm_action_to_accel,
    pack_contexts_to_batch,
)

CoordinatorMode = Literal["pure", "meu"]
VALID_COORDINATOR_MODES: tuple[str, ...] = ("pure", "meu")

_PRIMARY_REPO_FALLBACK = Path("/Users/kieranpi/Desktop/Projects/Stanford/CS 238/Final Project")


def resolve_artifact_path(rel_or_abs: str | Path) -> Path:
    """Resolve `outputs/nextgen/...` locally first, then git primary worktree, then fallback."""
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return p
    if p.exists():
        return p.resolve()

    repo_root = Path(__file__).resolve().parents[2]
    local_candidate = repo_root / p
    if local_candidate.exists():
        return local_candidate

    # Detect git worktree primary repo root from `.git` file (`gitdir: .../.git/worktrees/<name>`)
    git_entry = repo_root / ".git"
    if git_entry.is_file():
        try:
            text = git_entry.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                gitdir = Path(text.split(":", 1)[1].strip())
                if not gitdir.is_absolute():
                    gitdir = (repo_root / gitdir).resolve()
                # .../<primary>/.git/worktrees/<wt_name> -> parents[2] is <primary>
                if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                    primary_root = gitdir.parent.parent.parent
                    cand = primary_root / p
                    if cand.exists():
                        return cand
        except OSError:
            pass

    fallback = _PRIMARY_REPO_FALLBACK / p
    if fallback.exists():
        return fallback
    return local_candidate


# =============================================================================
# Unified Corridor FOLLOW Candidate Graph (Cross-Boundary & Mid-Block Coverage)
# =============================================================================


def _build_corridor_follow_graph(
    v2v_states: Mapping[str, VehicleV2VState],
    junction_covered_follow: set[tuple[str, str]],
    in_any_junction: set[str],
    network: RoadNetwork,
    *,
    r_comm_m: float = R_COMM_DEFAULT_M,
) -> CandidateGraph:
    """Build causal DBN `CandidateGraph` for mid-block & cross-boundary same-lane FOLLOW pairs.

    Covers:
    1. Any vehicle outside all intersection `R_comm` neighborhoods (mid-block or exit lane).
    2. Any vehicle (even inside an intersection DBN) whose physical same-lane / cross-exit
       leader `st.leader_id` within `r_comm_m` is not already a `FOLLOW` parent in its
       intersection DBN (e.g., leader already crossed into downstream block / exit lane).
    """
    radius = float(r_comm_m)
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
            needed_nodes.add(lid)
            needed_nodes.add(vid)

    if not needed_nodes:
        return CandidateGraph(
            junction_id="__corridor__",
            node_ids=(),
            node_types=np.zeros((0,), dtype=np.int64),
            node_feats=np.zeros((0, NODE_FEAT_DIM), dtype=np.float32),
            free_conflict_eta=np.zeros((0,), dtype=np.float32),
            pair_u=np.zeros((0,), dtype=np.int64),
            pair_v=np.zeros((0,), dtype=np.int64),
            pair_edge_type=np.zeros((0,), dtype=np.int64),
            pair_conflict_subtype=np.zeros((0,), dtype=np.int64),
            pair_fixed_dir=np.zeros((0,), dtype=bool),
            edge_feats_uv=np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32),
            edge_feats_vu=np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32),
            tau_in_u=np.zeros((0,), dtype=np.float32),
            tau_out_u=np.zeros((0,), dtype=np.float32),
            tau_in_v=np.zeros((0,), dtype=np.float32),
            tau_out_v=np.zeros((0,), dtype=np.float32),
            overlap_uv=np.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=np.float32),
            overlap_vu=np.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=np.float32),
            follow_pairs_ordered=(),
        )

    node_ids = tuple(sorted(needed_nodes))
    id_to_idx = {vid: idx for idx, vid in enumerate(node_ids)}
    n = len(node_ids)

    node_types = np.full((n,), NODE_TYPE_VEHICLE, dtype=np.int64)
    node_feats = np.zeros((n, NODE_FEAT_DIM), dtype=np.float32)
    free_etas = np.zeros((n,), dtype=np.float32)

    for idx, vid in enumerate(node_ids):
        st = v2v_states[vid]
        if st.current_junction is not None and st.current_junction in network.junctions:
            jxy = network.junctions[st.current_junction].xy
            eta_ref = float(st.free_eta) if math.isfinite(st.free_eta) else 10.0
        else:
            # Virtual reference point 30m ahead along heading for exit-lane vehicles (SE(2)-invariant)
            jxy = (float(st.x) + 30.0 * math.cos(float(st.yaw)), float(st.y) + 30.0 * math.sin(float(st.yaw)))
            eta_ref = analytical_free_eta(30.0, st.v, min(st.v_max, st.speed_limit), st.a_max)
        node_feats[idx] = _encode_vehicle_node(st, jxy, eta_ref, radius)
        free_etas[idx] = float(max(-2.0, min(20.0, eta_ref)))

    # Order follow pairs tightest-gap first and guard against rare small-roundabout cycles
    needed_pairs.sort(
        key=lambda pair: (
            float(v2v_states[pair[1]].leader_gap_m),
            float(v2v_states[pair[0]].route_remaining),
            pair[0],
            pair[1],
        )
    )
    corr_adj: list[list[int]] = [[] for _ in range(n)]

    def _corr_can_reach(start: int, target: int) -> bool:
        if start == target:
            return True
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nxt in corr_adj[cur]:
                if nxt == target:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    p_u: list[int] = []
    p_v: list[int] = []
    ef_uv: list[np.ndarray] = []
    ef_vu: list[np.ndarray] = []
    tin_u: list[float] = []
    tout_u: list[float] = []
    tin_v: list[float] = []
    tout_v: list[float] = []
    ov_uv: list[np.ndarray] = []
    ov_vu: list[np.ndarray] = []
    follow_ordered: list[tuple[int, int]] = []

    for lid, fid in needed_pairs:
        u = id_to_idx[lid]
        v = id_to_idx[fid]
        if u == v or _corr_can_reach(v, u):
            continue
        corr_adj[u].append(v)
        st_l = v2v_states[lid]
        st_f = v2v_states[fid]
        gap = max(0.0, float(st_f.leader_gap_m))
        d_cc = gap + 0.5 * (float(st_l.L) + float(st_f.L))

        d_ref = 15.0
        v_lim_l = max(0.5, min(float(st_l.v_max), float(st_l.speed_limit)))
        v_lim_f = max(0.5, min(float(st_f.v_max), float(st_f.speed_limit)))
        tau_l = analytical_free_eta(d_ref, st_l.v, v_lim_l, st_l.a_max)
        tau_f = analytical_free_eta(d_ref + d_cc, st_f.v, v_lim_f, st_f.a_max)
        v_ref = max(3.0, min(float(st_l.v_max), float(st_f.v_max), max(float(st_l.v), float(st_f.v), 4.0)))
        h_follow = (0.5 * (float(st_l.L) + float(st_f.L)) + 2.5) / v_ref
        to_l = tau_l + h_follow
        to_f = tau_f + h_follow

        p_u.append(u)
        p_v.append(v)
        follow_ordered.append((u, v))
        tin_u.append(float(tau_l))
        tout_u.append(float(to_l))
        tin_v.append(float(tau_f))
        tout_v.append(float(to_f))
        ef_uv.append(
            _encode_directed_edge(
                st_l.x, st_l.y, st_l.yaw, st_l.v,
                st_f.x, st_f.y, st_f.yaw, st_f.v,
                EDGE_TYPE_FOLLOW, CONFLICT_SUBTYPE_NONE,
                tau_l, to_l, tau_f, to_f, radius,
            )
        )
        ef_vu.append(
            _encode_directed_edge(
                st_f.x, st_f.y, st_f.yaw, st_f.v,
                st_l.x, st_l.y, st_l.yaw, st_l.v,
                EDGE_TYPE_FOLLOW, CONFLICT_SUBTYPE_NONE,
                tau_f, to_f, tau_l, to_l, radius,
            )
        )
        ov_uv.append(compute_conflict_overlap_matrix(tau_l, to_l, tau_f, to_f, EDGE_TYPE_FOLLOW))
        ov_vu.append(compute_conflict_overlap_matrix(tau_f, to_f, tau_l, to_l, EDGE_TYPE_FOLLOW))

    p_cnt = len(p_u)
    if p_cnt == 0:
        return CandidateGraph(
            junction_id="__corridor__",
            node_ids=node_ids,
            node_types=node_types,
            node_feats=node_feats,
            free_conflict_eta=free_etas,
            pair_u=np.zeros((0,), dtype=np.int64),
            pair_v=np.zeros((0,), dtype=np.int64),
            pair_edge_type=np.zeros((0,), dtype=np.int64),
            pair_conflict_subtype=np.zeros((0,), dtype=np.int64),
            pair_fixed_dir=np.zeros((0,), dtype=bool),
            edge_feats_uv=np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32),
            edge_feats_vu=np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32),
            tau_in_u=np.zeros((0,), dtype=np.float32),
            tau_out_u=np.zeros((0,), dtype=np.float32),
            tau_in_v=np.zeros((0,), dtype=np.float32),
            tau_out_v=np.zeros((0,), dtype=np.float32),
            overlap_uv=np.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=np.float32),
            overlap_vu=np.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=np.float32),
            follow_pairs_ordered=(),
        )

    return CandidateGraph(
        junction_id="__corridor__",
        node_ids=node_ids,
        node_types=node_types,
        node_feats=node_feats,
        free_conflict_eta=free_etas,
        pair_u=np.asarray(p_u, dtype=np.int64),
        pair_v=np.asarray(p_v, dtype=np.int64),
        pair_edge_type=np.full((p_cnt,), EDGE_TYPE_FOLLOW, dtype=np.int64),
        pair_conflict_subtype=np.full((p_cnt,), CONFLICT_SUBTYPE_NONE, dtype=np.int64),
        pair_fixed_dir=np.ones((p_cnt,), dtype=bool),
        edge_feats_uv=np.stack(ef_uv, axis=0),
        edge_feats_vu=np.stack(ef_vu, axis=0),
        tau_in_u=np.asarray(tin_u, dtype=np.float32),
        tau_out_u=np.asarray(tout_u, dtype=np.float32),
        tau_in_v=np.asarray(tin_v, dtype=np.float32),
        tau_out_v=np.asarray(tout_v, dtype=np.float32),
        overlap_uv=np.stack(ov_uv, axis=0),
        overlap_vu=np.stack(ov_vu, axis=0),
        follow_pairs_ordered=tuple(follow_ordered),
    )


# =============================================================================
# Phase 2 Crosswalk Pedestrian Root-Node DBN Helpers
# =============================================================================

_PED_BIN_LO: tuple[float, ...] = (-1.55, *TIME_BIN_EDGES_S)
_PED_BIN_HI: tuple[float, ...] = (*TIME_BIN_EDGES_S, 5.45)
PED_VEH_CLEARANCE_PAD_M: float = 0.80
PED_CROSSWALK_U_PAD_M: float = 0.50


def build_pedestrian_time_belief(ped: PedestrianV2XState) -> tuple[np.ndarray, np.ndarray]:
    """Construct explicit normalized DBN root posteriors `(b_A_ped [4], b_T_ped [7])`.

    Models pedestrian crossing-window timing uncertainty over the 7 canonical DBN time-shift
    bins (`[-1.2..+4.5] s`), explicitly accounting for walking speed variance during crossing
    and curb-intent step-off timing spread during `approaching_curb` / `waiting_curb`.
    """
    if ped.state == "crossing":
        mu_s, sigma_s = 0.0, 0.35
        b_a = np.array([0.05, 0.85, 0.05, 0.05], dtype=np.float32)
    elif ped.state == "waiting_curb":
        mu_s, sigma_s = 0.25, 0.65
        b_a = np.array([0.10, 0.75, 0.10, 0.05], dtype=np.float32)
    else:  # approaching_curb
        mu_s, sigma_s = 0.20, 0.75
        b_a = np.array([0.10, 0.75, 0.10, 0.05], dtype=np.float32)

    inv_s = 1.0 / (max(0.1, sigma_s) * math.sqrt(2.0))
    probs = np.empty((N_TIME_BINS,), dtype=np.float64)
    for k in range(N_TIME_BINS):
        cdf_hi = 0.5 * (1.0 + math.erf((_PED_BIN_HI[k] - mu_s) * inv_s))
        cdf_lo = 0.5 * (1.0 + math.erf((_PED_BIN_LO[k] - mu_s) * inv_s))
        probs[k] = max(1e-4, cdf_hi - cdf_lo)
    probs /= float(probs.sum())
    return b_a, probs.astype(np.float32)


def _compute_veh_eta_to_s_rel(
    st: VehicleV2VState,
    mov: Movement,
    s_rel: float,
) -> float:
    """Exact causal free-flow ETA from vehicle `st` to signed arc-length `s_rel` on `mov`.

    Handles `s_rel < 0` (approach crosswalk front-bumper overhang prior to stop-line),
    `0 <= s_rel <= mov.length_m` (inside movement), and `s_rel > mov.length_m` (exit crosswalk).
    """
    d_rel = float(st.dist_to_junction) + float(s_rel)
    if s_rel <= 0.0:
        v_app = max(0.5, min(float(st.v_max), float(st.speed_limit)))
        return analytical_free_eta(d_rel, st.v, v_app, st.a_max)
    if s_rel <= mov.length_m:
        return compute_movement_free_eta_to_s(st, mov, s_rel)
    t_end = compute_movement_free_eta_to_s(st, mov, mov.length_m)
    v_mov = movement_curve_speed_mps(mov, st.v_max)
    return t_end + (float(s_rel) - float(mov.length_m)) / max(1.5, v_mov)


def _build_junction_candidate_graph_with_ped_v2x(
    junction_id: str,
    vehs: Sequence[VehicleV2VState],
    peds_v2x: Sequence[PedestrianV2XState],
    network: RoadNetwork,
    *,
    r_comm_m: float = R_COMM_DEFAULT_M,
) -> tuple[CandidateGraph, dict[tuple[str, str], CrosswalkConflict]]:
    """Build junction `CandidateGraph` with exact crosswalk-movement `EDGE_TYPE_PEDESTRIAN` edges.

    Adds `NODE_TYPE_PEDESTRIAN` root nodes (`priority = +inf`) and directs `EDGE_TYPE_PEDESTRIAN`
    edges strictly to vehicles whose upcoming/current movement geometrically intersects that
    crosswalk (both approach crosswalks AND exit crosswalks!) and where neither party has cleared.
    """
    base = extract_candidate_graph(junction_id, vehs, network, pedestrians=(), r_comm_m=r_comm_m)
    if not peds_v2x:
        return base, {}

    junc = network.junctions[junction_id]
    jx, jy = junc.xy
    radius = float(r_comm_m)
    cw_table = get_crosswalk_conflict_table(network)

    peds_sorted = sorted(peds_v2x, key=lambda p: p.id)
    n_veh = base.num_nodes
    n_ped = len(peds_sorted)
    n_tot = n_veh + n_ped

    # Map vehicle node_id -> (idx, junction-projected VehicleV2VState, Movement | None)
    veh_map = {st.id: st for st in vehs}
    veh_list: list[tuple[int, VehicleV2VState, Movement | None]] = []
    for v_idx, vid in enumerate(base.node_ids):
        st_raw = veh_map.get(vid)
        if st_raw is None:
            continue
        st_v = project_vehicle_to_junction(st_raw, junction_id) or st_raw
        mov_v = network.movements.get(st_v.upcoming_movement_id) if st_v.upcoming_movement_id is not None else None
        veh_list.append((v_idx, st_v, mov_v))

    node_ids = list(base.node_ids)
    node_types = np.empty((n_tot,), dtype=np.int64)
    node_feats = np.empty((n_tot, NODE_FEAT_DIM), dtype=np.float32)
    free_etas = np.empty((n_tot,), dtype=np.float32)
    if n_veh > 0:
        node_types[:n_veh] = base.node_types
        node_feats[:n_veh] = base.node_feats
        free_etas[:n_veh] = base.free_conflict_eta

    ped_confs: dict[tuple[str, str], CrosswalkConflict] = {}
    p_u: list[int] = []
    p_v: list[int] = []
    p_etype: list[int] = []
    p_ctype: list[int] = []
    p_fixed: list[bool] = []
    ef_uv: list[np.ndarray] = []
    ef_vu: list[np.ndarray] = []
    tin_u: list[float] = []
    tout_u: list[float] = []
    tin_v: list[float] = []
    tout_v: list[float] = []
    ov_uv: list[np.ndarray] = []
    ov_vu: list[np.ndarray] = []

    for k, ped in enumerate(peds_sorted):
        p_idx = n_veh + k
        node_ids.append(ped.id)
        node_types[p_idx] = NODE_TYPE_PEDESTRIAN

        u_cur = max(0.0, float(ped.u_along_crosswalk))
        rem_cw = max(0.0, float(ped.crosswalk_len) - u_cur)
        v_w = max(0.8, float(ped.v_walk))
        ped_v2v = PedestrianV2VState(
            id=ped.id,
            x=ped.x,
            y=ped.y,
            yaw=ped.yaw,
            v=ped.v,
            junction_id=ped.junction_id,
            crosswalk_id=ped.crosswalk_id,
            dist_to_conflict=max(0.0, -float(ped.u_along_crosswalk)),
            free_eta=float(ped.est_time_to_step_off_s),
            conflict_duration_s=max(0.5, rem_cw / v_w),
            a=0.0,
            L=2.0 * float(ped.radius_m),
            W=2.0 * float(ped.radius_m),
            v_max=max(1.2, v_w),
        )
        node_feats[p_idx] = _encode_pedestrian_node(ped_v2v, (jx, jy), radius)
        free_etas[p_idx] = float(max(-2.0, min(20.0, ped.est_time_to_step_off_s)))

        for v_idx, st_v, mov_v in veh_list:
            if mov_v is None:
                continue
            cc = cw_table.conflict_between(mov_v.movement_id, ped.crosswalk_id)
            if cc is None:
                continue

            # Map crosswalk conflict interval into pedestrian's travel direction
            if ped.direction == 1:
                u_dir_enter = cc.u_enter_ped
                u_dir_exit = cc.u_exit_ped
            else:
                u_dir_enter = cc.crosswalk_len - cc.u_exit_ped
                u_dir_exit = cc.crosswalk_len - cc.u_enter_ped

            u_enter_pad = max(0.0, u_dir_enter - PED_CROSSWALK_U_PAD_M)
            u_exit_pad = min(cc.crosswalk_len, u_dir_exit + PED_CROSSWALK_U_PAD_M)

            # Skip if pedestrian has already walked cleanly past this vehicle's lane
            if ped.state == "crossing" and float(ped.u_along_crosswalk) >= u_exit_pad:
                continue

            ped_s_pad = 0.5 * max(0.0, float(st_v.L) - 4.5) + PED_VEH_CLEARANCE_PAD_M
            d_phys_enter_v = float(st_v.dist_to_junction) + float(cc.s_enter_veh)
            d_exit_v = float(st_v.dist_to_junction) + float(cc.s_exit_veh) + ped_s_pad
            if d_exit_v <= -0.25:
                continue
            # Strict zero-deadlock priority order: P_crossing > V_in_box > P_curb > V_approaching.
            # If the pedestrian is still on the sidewalk curb (not yet crossing), do not force a
            # vehicle already physically committed onto the crosswalk OR already inside the
            # junction box clearing its exit crosswalk to stall mid-intersection (blocking cross
            # traffic); the curb pedestrian lets box-clearing traffic exit first (~0.8s) while all
            # approaching vehicles upstream of the stop-line smoothly yield to P_curb!
            if ped.state != "crossing" and (
                d_phys_enter_v <= 0.25 or (st_v.in_junction and cc.is_exit_crosswalk)
            ):
                continue

            t_step = float(ped.est_time_to_step_off_s)
            ti_p = t_step + (u_enter_pad - u_cur) / v_w
            to_p = max(ti_p + 0.25, t_step + (u_exit_pad - u_cur) / v_w)

            ti_v = _compute_veh_eta_to_s_rel(st_v, mov_v, cc.s_enter_veh - ped_s_pad)
            to_v = max(ti_v + 0.20, _compute_veh_eta_to_s_rel(st_v, mov_v, cc.s_exit_veh + ped_s_pad))

            ped_confs[(ped.id, st_v.id)] = cc
            p_u.append(p_idx)
            p_v.append(v_idx)
            p_etype.append(EDGE_TYPE_PEDESTRIAN)
            p_ctype.append(CONFLICT_SUBTYPE_CROSSING)
            p_fixed.append(True)
            tin_u.append(float(ti_p))
            tout_u.append(float(to_p))
            tin_v.append(float(ti_v))
            tout_v.append(float(to_v))
            ef_uv.append(
                _encode_directed_edge(
                    ped.x, ped.y, ped.yaw, ped.v,
                    st_v.x, st_v.y, st_v.yaw, st_v.v,
                    EDGE_TYPE_PEDESTRIAN, CONFLICT_SUBTYPE_CROSSING,
                    ti_p, to_p, ti_v, to_v, radius,
                )
            )
            ef_vu.append(
                _encode_directed_edge(
                    st_v.x, st_v.y, st_v.yaw, st_v.v,
                    ped.x, ped.y, ped.yaw, ped.v,
                    EDGE_TYPE_PEDESTRIAN, CONFLICT_SUBTYPE_CROSSING,
                    ti_v, to_v, ti_p, to_p, radius,
                )
            )
            ov_uv.append(compute_conflict_overlap_matrix(ti_p, to_p, ti_v, to_v, EDGE_TYPE_PEDESTRIAN))
            ov_vu.append(compute_conflict_overlap_matrix(ti_v, to_v, ti_p, to_p, EDGE_TYPE_PEDESTRIAN))

    if not p_u:
        return (
            CandidateGraph(
                junction_id=junction_id,
                node_ids=tuple(node_ids),
                node_types=node_types,
                node_feats=node_feats,
                free_conflict_eta=free_etas,
                pair_u=base.pair_u,
                pair_v=base.pair_v,
                pair_edge_type=base.pair_edge_type,
                pair_conflict_subtype=base.pair_conflict_subtype,
                pair_fixed_dir=base.pair_fixed_dir,
                edge_feats_uv=base.edge_feats_uv,
                edge_feats_vu=base.edge_feats_vu,
                tau_in_u=base.tau_in_u,
                tau_out_u=base.tau_out_u,
                tau_in_v=base.tau_in_v,
                tau_out_v=base.tau_out_v,
                overlap_uv=base.overlap_uv,
                overlap_vu=base.overlap_vu,
                follow_pairs_ordered=base.follow_pairs_ordered,
            ),
            ped_confs,
        )

    def _cat1(a: np.ndarray, b_list: list[Any], dt: Any) -> np.ndarray:
        b = np.asarray(b_list, dtype=dt)
        return b if a.shape[0] == 0 else np.concatenate([a, b], axis=0)

    def _cat_stack(a: np.ndarray, b_list: list[np.ndarray]) -> np.ndarray:
        b = np.stack(b_list, axis=0)
        return b if a.shape[0] == 0 else np.concatenate([a, b], axis=0)

    cand = CandidateGraph(
        junction_id=junction_id,
        node_ids=tuple(node_ids),
        node_types=node_types,
        node_feats=node_feats,
        free_conflict_eta=free_etas,
        pair_u=_cat1(base.pair_u, p_u, np.int64),
        pair_v=_cat1(base.pair_v, p_v, np.int64),
        pair_edge_type=_cat1(base.pair_edge_type, p_etype, np.int64),
        pair_conflict_subtype=_cat1(base.pair_conflict_subtype, p_ctype, np.int64),
        pair_fixed_dir=_cat1(base.pair_fixed_dir, p_fixed, bool),
        edge_feats_uv=_cat_stack(base.edge_feats_uv, ef_uv),
        edge_feats_vu=_cat_stack(base.edge_feats_vu, ef_vu),
        tau_in_u=_cat1(base.tau_in_u, tin_u, np.float32),
        tau_out_u=_cat1(base.tau_out_u, tout_u, np.float32),
        tau_in_v=_cat1(base.tau_in_v, tin_v, np.float32),
        tau_out_v=_cat1(base.tau_out_v, tout_v, np.float32),
        overlap_uv=_cat_stack(base.overlap_uv, ov_uv),
        overlap_vu=_cat_stack(base.overlap_vu, ov_vu),
        follow_pairs_ordered=base.follow_pairs_ordered,
    )
    return cand, ped_confs


def _calibrate_pedestrian_dbn_state(
    state: IntersectionDBNState,
    ped_v2x_map: Mapping[str, PedestrianV2XState],
) -> IntersectionDBNState:
    """Populate explicit CS 238 DBN root CPDs `b(T_p^t)` and `EDGE_TYPE_PEDESTRIAN` CPDs.

    Preserves all vehicle-to-vehicle neural CPDs verbatim, sets calibrated pedestrian root
    occupancy beliefs `b(T_p^t)` and causal pedestrian edge probabilities `omega_{p->v}^t`,
    and feeds the resulting `IntersectionDBNState` into exact `infer_dbn_posteriors` (which
    strictly enforces all ablations including `empty_edges` -> `omega == 0.0`).
    """
    g = state.graph
    device = state.temporal_A_cpd.device
    dtype = state.temporal_A_cpd.dtype

    temp_A = state.temporal_A_cpd.clone()
    temp_T = state.temporal_T_cpd.clone()
    obs_A = state.obs_A_lik.clone()
    obs_T = state.obs_T_lik.clone()
    leak = state.leak_yield.clone()
    edge_probs = state.edge_probs.clone()
    pair_A = state.pair_A_cpd.clone()
    pair_T = state.pair_T_shift_cpd.clone()

    ped_b_t_by_idx: dict[int, np.ndarray] = {}
    for idx in range(g.num_nodes):
        if int(g.node_types[idx]) != NODE_TYPE_PEDESTRIAN:
            continue
        ped = ped_v2x_map.get(g.node_ids[idx])
        if ped is None:
            continue
        b_a_np, b_t_np = build_pedestrian_time_belief(ped)
        ped_b_t_by_idx[idx] = b_t_np
        temp_A[idx].fill_(1.0 / N_ACTION)
        temp_T[idx].fill_(1.0 / N_TIME_BINS)
        obs_A[idx] = torch.as_tensor(b_a_np, dtype=dtype, device=device)
        obs_T[idx] = torch.as_tensor(b_t_np, dtype=dtype, device=device)
        leak[idx] = 1e-4

    unif_a = np.full((N_ACTION,), 1.0 / N_ACTION, dtype=np.float32)
    yield_a = np.array([0.04, 0.14, 0.46, 0.36], dtype=np.float32)

    for e in range(g.num_edges):
        if int(g.edge_types[e]) != EDGE_TYPE_PEDESTRIAN:
            continue
        src_idx = int(g.src[e])
        ped = ped_v2x_map.get(g.node_ids[src_idx])
        if ped is None:
            continue
        if ped.state == "crossing":
            w_ped = 0.995
        elif ped.state == "waiting_curb":
            w_ped = 0.98
        else:
            w_ped = 0.92
        edge_probs[e] = w_ped

        # Conflict-avoidance pairwise time-shift CPD: strongly shift child mass away from
        # overlapping bins into delayed clearance bins so downstream vehicles in the DBN DAG
        # accurately anticipate pedestrian-induced yielding delays via topological BP!
        ov_e = g.overlap_matrix[e]  # [7, 7]
        non_ov = np.clip(1.0 - ov_e, 1e-4, 1.0)
        non_ov /= np.maximum(1e-8, non_ov.sum(axis=-1, keepdims=True))
        pair_T[e] = torch.as_tensor(non_ov, dtype=dtype, device=device)

        # Pairwise action CPD: favor YIELD/BRAKE proportional to nominal-cruise overlap risk
        b_t_p = ped_b_t_by_idx.get(src_idx)
        p_ov_nom = float(np.dot(b_t_p, ov_e[:, 2])) if b_t_p is not None else 0.5
        p_ov_nom = max(0.0, min(1.0, p_ov_nom))
        row_a = (1.0 - p_ov_nom) * unif_a + p_ov_nom * yield_a
        row_a /= float(row_a.sum())
        pair_A[e] = torch.as_tensor(np.broadcast_to(row_a, (N_ACTION, N_ACTION)).copy(), dtype=dtype, device=device)

    return IntersectionDBNState(
        junction_id=state.junction_id,
        timestamp=state.timestamp,
        graph=state.graph,
        priority=state.priority,
        priority_finite=state.priority_finite,
        priority_residual=state.priority_residual,
        edge_probs=edge_probs,
        prev_edge_probs=state.prev_edge_probs,
        temporal_A_cpd=temp_A,
        temporal_T_cpd=temp_T,
        obs_A_lik=obs_A,
        obs_T_lik=obs_T,
        pair_A_cpd=pair_A,
        pair_T_shift_cpd=pair_T,
        leak_yield=leak,
    )


# =============================================================================
# DBN Parent Message Extraction (Strict Ablation Parity)
# =============================================================================


def _extract_graph_parent_messages(
    state: IntersectionDBNState,
    post: IntersectionDBNPosteriors,
    v2v_states: Mapping[str, VehicleV2VState],
    network: RoadNetwork,
    *,
    ablation: AblationMode,
    ablation_seed: int,
    override_b_A: Mapping[str, np.ndarray] | None = None,
    override_b_T: Mapping[str, np.ndarray] | None = None,
    ped_conflicts: Mapping[tuple[str, str], CrosswalkConflict] | None = None,
) -> dict[str, list[ParentBeliefMessage]]:
    """Convert one DBN graph + posteriors into per-vehicle `ParentBeliefMessage` lists.

    Mirrors `infer_dbn_posteriors` ablation semantics identically:
    - `empty_edges`: `omega == 0.0` (comes directly from `post.edge_probs_used`).
    - `uniform_cpd`: uniform `b_A`, `b_T`, `omega == 0.5`.
    - `shuffled_parents`: applies the exact same `(node_perm, edge_perm)` derangement so
      both policy and MEU consume the shuffled parent's beliefs and conflict windows.
    """
    g = state.graph
    n = g.num_nodes
    e_cnt = g.num_edges
    out: dict[str, list[ParentBeliefMessage]] = {vid: [] for vid in g.node_ids}
    if e_cnt == 0:
        return out

    b_A_np = post.b_A.detach().cpu().numpy().astype(np.float32, copy=False)
    b_T_np = post.b_T.detach().cpu().numpy().astype(np.float32, copy=False)
    b_A_prior_np = post.b_A_prior.detach().cpu().numpy().astype(np.float32, copy=False)
    b_T_prior_np = post.b_T_prior.detach().cpu().numpy().astype(np.float32, copy=False)
    omega_np = post.edge_probs_used.detach().cpu().numpy().astype(np.float32, copy=False)
    p_ov_np = post.p_overlap.detach().cpu().numpy().astype(np.float32, copy=False)

    if ablation == "shuffled_parents":
        node_perm = _deterministic_derangement(n, ablation_seed)
        edge_perm = _deterministic_derangement(e_cnt, ablation_seed + 131)
    else:
        node_perm = list(range(n))
        edge_perm = list(range(e_cnt))

    is_corridor = g.junction_id == "__corridor__"
    proj_cache: dict[str, VehicleV2VState] = {}

    def _state_for_graph(vid_q: str) -> VehicleV2VState | None:
        raw = v2v_states.get(vid_q)
        if raw is None or is_corridor:
            return raw
        cached = proj_cache.get(vid_q)
        if cached is not None:
            return cached
        proj = project_vehicle_to_junction(raw, g.junction_id) or raw
        proj_cache[vid_q] = proj
        return proj

    for i in range(n):
        vid = g.node_ids[i]
        st_i = _state_for_graph(vid)
        if st_i is None:
            continue  # pedestrian node (root, has no incoming edges anyway)
        mov_i = network.movements.get(st_i.upcoming_movement_id) if st_i.upcoming_movement_id is not None else None
        msgs = out[vid]

        for e in g.in_edges[i]:
            j_orig = int(g.src[e])
            if ablation == "shuffled_parents":
                e_use = edge_perm[e]
                j_use = node_perm[j_orig]
                b_a_j = b_A_prior_np[j_use]
                b_t_j = b_T_prior_np[j_use]
            else:
                e_use = e
                j_use = j_orig
                pid_j = g.node_ids[j_use]
                b_a_j = override_b_A[pid_j] if (override_b_A is not None and pid_j in override_b_A) else b_A_np[j_use]
                b_t_j = override_b_T[pid_j] if (override_b_T is not None and pid_j in override_b_T) else b_T_np[j_use]

            w_e = float(omega_np[e_use])
            p_ov = float(p_ov_np[e])
            etype = int(g.edge_types[e])
            csub = int(g.conflict_subtypes[e])
            parent_id = g.node_ids[j_use]
            st_j_orig = _state_for_graph(g.node_ids[j_orig])
            st_j_use = _state_for_graph(parent_id)

            tau_in_j = float(g.tau_in_src[e_use])
            tau_out_j = float(g.tau_out_src[e_use])
            tau_in_i = float(g.tau_in_dst[e])
            tau_out_i = float(g.tau_out_dst[e])

            d_enter_i = 0.0
            d_exit_i = 0.0
            v_j_exit = 0.0
            follow_gap = 0.0
            follow_v_j = 0.0
            follow_a_j = 0.0
            follow_a_min_j = -5.5
            follow_v_max_j = 13.89

            if etype == EDGE_TYPE_CONFLICT:
                if mov_i is not None and st_j_orig is not None and st_j_orig.upcoming_movement_id is not None:
                    cz = network.conflict_between(mov_i.movement_id, st_j_orig.upcoming_movement_id)
                    if cz is not None:
                        # Account for ConflictZone polyline knot discretization (`sample_ds=0.30 m`) + extra length
                        len_pad = 0.5 * max(0.0, float(st_i.L) - 4.5) + 0.35
                        d_enter_i = float(st_i.dist_to_junction) + float(cz.s_enter_a) - len_pad
                        d_exit_i = float(st_i.dist_to_junction) + float(cz.s_exit_a) + len_pad
                    mov_j = network.movements.get(st_j_use.upcoming_movement_id or "") if st_j_use is not None else None
                    if mov_j is not None and st_j_use is not None:
                        v_j_exit = movement_curve_speed_mps(mov_j, st_j_use.v_max)
            elif etype == EDGE_TYPE_PEDESTRIAN:
                cc = ped_conflicts.get((g.node_ids[j_orig], vid)) if ped_conflicts is not None else None
                if cc is not None:
                    ped_s_pad = 0.5 * max(0.0, float(st_i.L) - 4.5) + PED_VEH_CLEARANCE_PAD_M
                    d_enter_i = float(st_i.dist_to_junction) + float(cc.s_enter_veh) - ped_s_pad
                    d_exit_i = float(st_i.dist_to_junction) + float(cc.s_exit_veh) + ped_s_pad
                else:
                    d_enter_i = float(st_i.dist_to_junction)
                    d_exit_i = float(st_i.dist_to_junction) + float(st_i.L) + 3.0
            elif etype == EDGE_TYPE_FOLLOW:
                if ablation == "shuffled_parents" and st_j_use is not None:
                    # Use shuffled parent's kinematics & edge_feats distance
                    euclid_m = float(g.edge_feats[e_use, 6]) * R_COMM_DEFAULT_M
                    follow_gap = max(0.0, euclid_m - 0.5 * (float(st_i.L) + float(st_j_use.L)))
                    follow_v_j = float(st_j_use.v)
                    follow_a_j = float(st_j_use.a)
                    follow_a_min_j = float(st_j_use.a_min)
                    follow_v_max_j = float(st_j_use.v_max)
                elif st_j_orig is not None:
                    follow_v_j = float(st_j_orig.v)
                    follow_a_j = float(st_j_orig.a)
                    follow_a_min_j = float(st_j_orig.a_min)
                    follow_v_max_j = float(st_j_orig.v_max)
                    if st_i.leader_id == st_j_orig.id and math.isfinite(st_i.leader_gap_m):
                        follow_gap = max(0.0, float(st_i.leader_gap_m))
                    elif (
                        st_i.in_junction
                        and st_j_orig.in_junction
                        and st_i.current_movement_id is not None
                        and st_j_orig.current_movement_id is not None
                        and st_i.current_movement_id != st_j_orig.current_movement_id
                    ):
                        # Diverging same-approach vehicles inside junction box: check diverging ConflictZone
                        # Use min(arc_diff, euclid) so sharper outer curves never overestimate physical gap!
                        cz_div = network.conflict_between(st_i.current_movement_id, st_j_orig.current_movement_id)
                        if cz_div is not None and (float(st_j_orig.dist_to_junction) + float(cz_div.s_exit_b)) > -0.5:
                            d_arc = float(st_i.dist_to_junction) - float(st_j_orig.dist_to_junction)
                            d_euc = math.hypot(float(st_j_orig.x) - float(st_i.x), float(st_j_orig.y) - float(st_i.y))
                            follow_gap = max(
                                0.0,
                                min(d_arc, d_euc) - 0.5 * (float(st_i.L) + float(st_j_orig.L)),
                            )
                        else:
                            # Leader has completely turned out of ego's movement path
                            follow_gap = float("inf")
                    elif math.isfinite(st_i.dist_to_junction) and math.isfinite(st_j_orig.dist_to_junction):
                        follow_gap = max(
                            0.0,
                            (float(st_i.dist_to_junction) - float(st_j_orig.dist_to_junction))
                            - 0.5 * (float(st_i.L) + float(st_j_orig.L)),
                        )
                    else:
                        follow_gap = max(
                            0.0,
                            math.hypot(float(st_j_orig.x) - float(st_i.x), float(st_j_orig.y) - float(st_i.y))
                            - 0.5 * (float(st_i.L) + float(st_j_orig.L)),
                        )
                else:
                    follow_gap = float("inf")

            # Skip FOLLOW message only if leader already diverged cleanly out of our path
            if etype == EDGE_TYPE_FOLLOW and not math.isfinite(follow_gap):
                continue

            feat = build_parent_feature_vector(
                omega=w_e,
                b_A_j=b_a_j,
                b_T_j=b_t_j,
                p_overlap=p_ov,
                tau_in_j=tau_in_j,
                tau_out_j=tau_out_j,
                tau_in_i=tau_in_i,
                tau_out_i=tau_out_i,
                edge_type=etype,
                follow_gap_m=follow_gap if etype == EDGE_TYPE_FOLLOW else 0.0,
                follow_rel_v=(follow_v_j - float(st_i.v)) if etype == EDGE_TYPE_FOLLOW else 0.0,
            )
            msgs.append(
                ParentBeliefMessage(
                    parent_id=parent_id,
                    edge_type=etype,
                    conflict_subtype=csub,
                    omega=w_e,
                    b_A_j=b_a_j.copy(),
                    b_T_j=b_t_j.copy(),
                    p_overlap=p_ov,
                    tau_in_j=tau_in_j,
                    tau_out_j=tau_out_j,
                    tau_in_i=tau_in_i,
                    tau_out_i=tau_out_i,
                    d_enter_i=d_enter_i,
                    d_exit_i=d_exit_i,
                    v_j_exit=v_j_exit,
                    follow_gap_m=follow_gap,
                    follow_v_j=follow_v_j,
                    follow_a_j=follow_a_j,
                    follow_a_min_j=follow_a_min_j,
                    follow_v_max_j=follow_v_max_j,
                    feature_vec=feat,
                )
            )
    return out


# =============================================================================
# Step Output & Unified EmergentDBNCoordinator
# =============================================================================


@dataclass(frozen=True)
class StepInferenceBundle:
    """Rich causal inference output from one control step (for RL rollouts, MEU, & snapshots)."""

    contexts: dict[str, VehicleDBNContext]
    junction_results: dict[str, tuple[IntersectionDBNState, IntersectionDBNPosteriors]]
    corridor_result: tuple[IntersectionDBNState, IntersectionDBNPosteriors] | None


class EmergentDBNCoordinator:
    """Unified strictly causal controller coupling `NeuralDBNUpdater`, `DBNWeavingPolicy`, and MEU."""

    def __init__(
        self,
        dbn_model: NeuralDBNUpdater | UnlearnedPriorDBN,
        policy_model: DBNWeavingPolicy,
        *,
        mode: CoordinatorMode = "meu",
        ablation: AblationMode = "none",
        ablation_seed: int = 0,
        r_comm_m: float = R_COMM_DEFAULT_M,
        meu_config: MEUConfig | None = None,
        deterministic: bool = True,
        record_snapshots: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        if mode not in VALID_COORDINATOR_MODES:
            raise ValueError(f"Unknown coordinator mode {mode!r}; expected one of {VALID_COORDINATOR_MODES}.")
        if ablation not in VALID_ABLATION_MODES:
            raise ValueError(f"Unknown ablation mode {ablation!r}; expected one of {VALID_ABLATION_MODES}.")

        self.dbn_model = dbn_model
        self.policy_model = policy_model
        self.mode: CoordinatorMode = mode
        self.ablation: AblationMode = ablation
        self.ablation_seed = int(ablation_seed)
        self.r_comm_m = float(r_comm_m)
        self.meu_config = meu_config if meu_config is not None else MEUConfig()
        self.deterministic = bool(deterministic)
        self.record_snapshots = bool(record_snapshots)
        self.device = torch.device(device)

        self._network: RoadNetwork | None = None
        self.dbn_cache = DBNBeliefCache()
        self._junction_caches: dict[str, DBNBeliefCache] = {}
        self.corridor_cache = DBNBeliefCache()
        self.snapshots: list[dict[str, Any]] = []

        # Upstream speed-modulation anticipation telemetry (per (veh_id, junction_id))
        self._recorded_mod_keys: set[tuple[str, str]] = set()
        self.upstream_mod_distances_m: list[float] = []

    def reset(self, network: RoadNetwork | None = None) -> None:
        """Reset all causal belief caches, snapshot buffers, and anticipation telemetry."""
        if network is not None:
            self._network = network
        self.dbn_cache.reset()
        self._junction_caches.clear()
        self.corridor_cache.reset()
        self.snapshots.clear()
        self._recorded_mod_keys.clear()
        self.upstream_mod_distances_m.clear()

    @property
    def mean_upstream_mod_dist_m(self) -> float:
        if not self.upstream_mod_distances_m:
            return 0.0
        return float(np.mean(self.upstream_mod_distances_m))

    @torch.no_grad()
    def infer_contexts(
        self,
        network: RoadNetwork,
        v2v_states: Mapping[str, VehicleV2VState],
        timestamp: float,
        *,
        pedestrians_by_junction: Mapping[str, Sequence[PedestrianV2VState]] | None = None,
        pedestrian_v2x_states: Mapping[str, PedestrianV2XState] | None = None,
    ) -> StepInferenceBundle:
        """Run strictly causal DBN updates across all conflict junctions + unified corridor FOLLOW graph."""
        if not v2v_states:
            self.dbn_cache.prune(set())
            self._junction_caches.clear()
            self.corridor_cache.prune(set())
            return StepInferenceBundle(contexts={}, junction_results={}, corridor_result=None)

        # 1. Group active vehicles within R_comm of EVERY upcoming conflict junction along their route
        conflict_juncs = network.conflict_junctions
        hoods: dict[str, list[VehicleV2VState]] = {j.junction_id: [] for j in conflict_juncs}
        veh_desired_primary: dict[str, str | None] = {}
        for vid, st in v2v_states.items():
            if st.upcoming_junctions:
                veh_desired_primary[vid] = st.upcoming_junctions[0].junction_id
                seen_j: set[str] = set()
                for ref in st.upcoming_junctions:
                    jid = ref.junction_id
                    if jid in hoods and jid not in seen_j:
                        junc = network.junctions[jid]
                        if math.hypot(float(st.x) - junc.xy[0], float(st.y) - junc.xy[1]) <= self.r_comm_m + 1e-9:
                            hoods[jid].append(st)
                            seen_j.add(jid)
            else:
                jid = st.current_junction
                veh_desired_primary[vid] = jid if (jid is not None and jid in hoods) else None
                if jid is not None and jid in hoods:
                    junc = network.junctions[jid]
                    if math.hypot(float(st.x) - junc.xy[0], float(st.y) - junc.xy[1]) <= self.r_comm_m + 1e-9:
                        hoods[jid].append(st)
        for lst in hoods.values():
            lst.sort(key=lambda s: s.id)

        # 2. Run explicit Neural DBN inference at every conflict junction with per-junction temporal caches
        #    (prevents multi-junction vehicles from thrashing GRU hidden / b_T across simultaneous junctions!)
        junc_ped_confs: dict[str, dict[tuple[str, str], CrosswalkConflict]] = {}
        ped_v2x_by_junc: dict[str, list[PedestrianV2XState]] = {jid: [] for jid in hoods}
        if pedestrian_v2x_states:
            for ped in pedestrian_v2x_states.values():
                jid = ped.junction_id
                if jid in ped_v2x_by_junc:
                    junc = network.junctions[jid]
                    if math.hypot(float(ped.x) - junc.xy[0], float(ped.y) - junc.xy[1]) <= self.r_comm_m + 1e-9:
                        ped_v2x_by_junc[jid].append(ped)

        junc_results: dict[str, tuple[IntersectionDBNState, IntersectionDBNPosteriors]] = {}
        legacy_ped_map = pedestrians_by_junction or {}
        empty_cache = DBNBeliefCache()

        for jid in sorted(hoods.keys()):
            vehs_j = hoods[jid]
            j_peds = ped_v2x_by_junc.get(jid, [])
            leg_peds = legacy_ped_map.get(jid, ())
            if not vehs_j and not j_peds and not leg_peds:
                cand_empty = extract_candidate_graph(jid, (), network, pedestrians=(), r_comm_m=self.r_comm_m)
                junc_results[jid] = self.dbn_model.forward_junction(
                    cand_empty,
                    empty_cache,
                    timestamp=float(timestamp),
                    ablation=self.ablation,
                    ablation_seed=self.ablation_seed,
                    update_cache=False,
                )
                continue

            j_cache = self._junction_caches.get(jid)
            if j_cache is None:
                j_cache = DBNBeliefCache()
                self._junction_caches[jid] = j_cache

            # Seed newly entering vehicles' ego GRU hidden & action belief from primary cache
            # (leaving junction-local prev_b_T fresh/uniform per M3-3)
            for st_v in vehs_j:
                vid_s = st_v.id
                if vid_s not in j_cache.prev_hidden and vid_s in self.dbn_cache.prev_hidden:
                    j_cache.prev_hidden[vid_s] = self.dbn_cache.prev_hidden[vid_s]
                if vid_s not in j_cache.prev_b_A and vid_s in self.dbn_cache.prev_b_A:
                    j_cache.prev_b_A[vid_s] = self.dbn_cache.prev_b_A[vid_s]

            if not j_peds:
                cand_j = extract_candidate_graph(
                    jid,
                    vehs_j,
                    network,
                    pedestrians=leg_peds,
                    r_comm_m=self.r_comm_m,
                )
                junc_results[jid] = self.dbn_model.forward_junction(
                    cand_j,
                    j_cache,
                    timestamp=float(timestamp),
                    ablation=self.ablation,
                    ablation_seed=self.ablation_seed,
                    update_cache=True,
                )
                continue

            cand_j, p_confs = _build_junction_candidate_graph_with_ped_v2x(
                jid,
                vehs_j,
                j_peds,
                network,
                r_comm_m=self.r_comm_m,
            )
            junc_ped_confs[jid] = p_confs

            # Snapshot causal prior beliefs BEFORE forward_junction updates cache
            prev_bA_snap = [j_cache.prev_b_A.get(nid) for nid in cand_j.node_ids]
            prev_bT_snap = [
                j_cache.prev_b_T.get(nid)
                if j_cache.prev_junction.get(nid) == jid
                else None
                for nid in cand_j.node_ids
            ]

            state_raw, _ = self.dbn_model.forward_junction(
                cand_j,
                j_cache,
                timestamp=float(timestamp),
                ablation=self.ablation,
                ablation_seed=self.ablation_seed,
                update_cache=True,
            )

            dev = state_raw.temporal_A_cpd.device
            dtp = state_raw.temporal_A_cpd.dtype
            unif_a_t = torch.full((N_ACTION,), 1.0 / N_ACTION, dtype=dtp, device=dev)
            unif_t_t = torch.full((N_TIME_BINS,), 1.0 / N_TIME_BINS, dtype=dtp, device=dev)
            prev_bA_t = torch.stack(
                [t.to(device=dev, dtype=dtp) if t is not None else unif_a_t for t in prev_bA_snap], dim=0
            )
            prev_bT_t = torch.stack(
                [t.to(device=dev, dtype=dtp) if t is not None else unif_t_t for t in prev_bT_snap], dim=0
            )

            state_cal = _calibrate_pedestrian_dbn_state(state_raw, pedestrian_v2x_states or {})
            post_cal = infer_dbn_posteriors(
                state_cal,
                prev_b_A=prev_bA_t,
                prev_b_T=prev_bT_t,
                ablation=self.ablation,
                ablation_seed=self.ablation_seed,
            )

            # Commit calibrated DBN posteriors back into junction causal belief cache
            for idx, nid in enumerate(cand_j.node_ids):
                j_cache.prev_b_A[nid] = post_cal.b_A[idx]
                j_cache.prev_b_T[nid] = post_cal.b_T[idx]
                j_cache.prev_junction[nid] = jid
            for e_idx, key in enumerate(state_cal.graph.edge_keys):
                j_cache.prev_edge_prob[key] = post_cal.edge_probs_used[e_idx]

            junc_results[jid] = (state_cal, post_cal)

        # Collect per-vehicle junction beliefs & cleanly aggregated multi-junction parent messages
        veh_primary_junc: dict[str, str | None] = {}
        veh_b_A: dict[str, np.ndarray] = {}
        veh_b_T: dict[str, np.ndarray] = {}
        veh_p_yield: dict[str, float] = {}
        veh_parents: dict[str, list[ParentBeliefMessage]] = {vid: [] for vid in v2v_states}
        veh_seen_nonfollow: dict[str, set[tuple[str, int, str]]] = {vid: set() for vid in v2v_states}
        veh_follow_best: dict[str, dict[str, tuple[bool, float, int]]] = {vid: {} for vid in v2v_states}
        junction_covered_follow: set[tuple[str, str]] = set()
        in_any_junction: set[str] = set()

        for jid in sorted(junc_results.keys()):
            state_j, post_j = junc_results[jid]
            g = state_j.graph
            if g.num_nodes == 0:
                continue
            b_a_np = post_j.b_A.detach().cpu().numpy().astype(np.float32, copy=False)
            b_t_np = post_j.b_T.detach().cpu().numpy().astype(np.float32, copy=False)
            py_np = post_j.p_yield.detach().cpu().numpy().astype(np.float32, copy=False)
            j_cache = self._junction_caches.get(jid)

            for idx, vid in enumerate(g.node_ids):
                if vid not in v2v_states:
                    continue
                in_any_junction.add(vid)
                is_primary = (veh_desired_primary.get(vid) == jid)
                if is_primary or vid not in veh_b_A:
                    veh_primary_junc[vid] = jid
                    veh_b_A[vid] = b_a_np[idx].copy()
                    veh_b_T[vid] = b_t_np[idx].copy()
                    veh_p_yield[vid] = float(py_np[idx])
                    if j_cache is not None:
                        if vid in j_cache.prev_hidden:
                            self.dbn_cache.prev_hidden[vid] = j_cache.prev_hidden[vid]
                        if vid in j_cache.prev_b_A:
                            self.dbn_cache.prev_b_A[vid] = j_cache.prev_b_A[vid]
                        if vid in j_cache.prev_b_T:
                            self.dbn_cache.prev_b_T[vid] = j_cache.prev_b_T[vid]
                        self.dbn_cache.prev_junction[vid] = jid

            for e in range(g.num_edges):
                if int(g.edge_types[e]) == EDGE_TYPE_FOLLOW:
                    junction_covered_follow.add(g.edge_keys[e])

            j_msgs = _extract_graph_parent_messages(
                state_j,
                post_j,
                v2v_states,
                network,
                ablation=self.ablation,
                ablation_seed=self.ablation_seed,
                ped_conflicts=junc_ped_confs.get(jid),
            )
            for vid, msgs in j_msgs.items():
                if vid not in veh_parents or not msgs:
                    continue
                is_primary = (veh_desired_primary.get(vid) == jid)
                p_list_v = veh_parents[vid]
                seen_nf = veh_seen_nonfollow[vid]
                foll_map = veh_follow_best[vid]
                for m in msgs:
                    if m.edge_type == EDGE_TYPE_FOLLOW:
                        # Deduplicate identical physical FOLLOW parent across overlapping junction DBNs
                        prev_entry = foll_map.get(m.parent_id)
                        if prev_entry is None:
                            foll_map[m.parent_id] = (is_primary, float(m.omega), len(p_list_v))
                            p_list_v.append(m)
                        else:
                            prev_prim, prev_w, prev_idx = prev_entry
                            if (is_primary and not prev_prim) or (is_primary == prev_prim and float(m.omega) > prev_w):
                                p_list_v[prev_idx] = m
                                foll_map[m.parent_id] = (is_primary, float(m.omega), prev_idx)
                    else:
                        key_nf = (m.parent_id, int(m.edge_type), jid)
                        if key_nf not in seen_nf:
                            seen_nf.add(key_nf)
                            p_list_v.append(m)

        # 3. Unified corridor FOLLOW DBN for mid-block & cross-boundary same-lane leaders
        cand_corr = _build_corridor_follow_graph(
            v2v_states,
            junction_covered_follow,
            in_any_junction,
            network,
            r_comm_m=self.r_comm_m,
        )
        corridor_result: tuple[IntersectionDBNState, IntersectionDBNPosteriors] | None = None
        if cand_corr.num_nodes > 0:
            state_c, post_c = self.dbn_model.forward_junction(
                cand_corr,
                self.corridor_cache,
                timestamp=float(timestamp),
                ablation=self.ablation,
                ablation_seed=self.ablation_seed + 997,
                update_cache=True,
            )
            corridor_result = (state_c, post_c)
            b_a_c = post_c.b_A.detach().cpu().numpy().astype(np.float32, copy=False)
            b_t_c = post_c.b_T.detach().cpu().numpy().astype(np.float32, copy=False)
            py_c = post_c.p_yield.detach().cpu().numpy().astype(np.float32, copy=False)

            for idx, vid in enumerate(state_c.graph.node_ids):
                if vid not in veh_b_A:
                    veh_primary_junc[vid] = None
                    veh_b_A[vid] = b_a_c[idx].copy()
                    veh_b_T[vid] = b_t_c[idx].copy()
                    veh_p_yield[vid] = float(py_c[idx])

            c_msgs = _extract_graph_parent_messages(
                state_c,
                post_c,
                v2v_states,
                network,
                ablation=self.ablation,
                ablation_seed=self.ablation_seed + 997,
                override_b_A=veh_b_A if self.ablation != "shuffled_parents" else None,
                override_b_T=veh_b_T if self.ablation != "shuffled_parents" else None,
            )
            for vid, msgs in c_msgs.items():
                if vid in veh_parents and msgs:
                    foll_map = veh_follow_best[vid]
                    for m in msgs:
                        if m.edge_type == EDGE_TYPE_FOLLOW and m.parent_id in foll_map:
                            continue
                        veh_parents[vid].append(m)

        # 4. Prune caches strictly to currently active vehicle (+ active pedestrian) IDs
        active_veh_ids = set(v2v_states.keys())
        active_dbn_ids = active_veh_ids | set(pedestrian_v2x_states.keys()) if pedestrian_v2x_states else active_veh_ids
        self.dbn_cache.prune(active_dbn_ids)
        self.corridor_cache.prune(active_veh_ids)
        empty_jids: list[str] = []
        for jid_c, j_cache in self._junction_caches.items():
            j_cache.prune(active_dbn_ids)
            if not j_cache.prev_b_A and not j_cache.prev_hidden:
                empty_jids.append(jid_c)
        for jid_c in empty_jids:
            del self._junction_caches[jid_c]

        # 5. Pack final per-vehicle causal DBN contexts
        unif_a = np.full((N_ACTION,), 1.0 / N_ACTION, dtype=np.float32)
        unif_t = np.full((N_TIME_BINS,), 1.0 / N_TIME_BINS, dtype=np.float32)

        contexts: dict[str, VehicleDBNContext] = {}
        for vid in sorted(v2v_states.keys()):
            st = v2v_states[vid]
            mov = network.movements.get(st.upcoming_movement_id) if st.upcoming_movement_id is not None else None
            b_a_i = veh_b_A.get(vid, unif_a)
            b_t_i = veh_b_T.get(vid, unif_t)
            p_y_i = veh_p_yield.get(vid, 0.0)
            ego_f = build_ego_feature_vector(st, mov, b_a_i, b_t_i, p_y_i, r_comm_m=self.r_comm_m)

            p_list = tuple(veh_parents[vid])
            if p_list:
                pf_arr = np.stack([m.feature_vec for m in p_list], axis=0)
                po_arr = np.asarray([m.omega for m in p_list], dtype=np.float32)
            else:
                pf_arr = np.zeros((0, PARENT_FEAT_DIM), dtype=np.float32)
                po_arr = np.zeros((0,), dtype=np.float32)

            contexts[vid] = VehicleDBNContext(
                veh_id=vid,
                state=st,
                junction_id=veh_primary_junc.get(vid),
                upcoming_movement=mov,
                ego_feat=ego_f,
                b_A_i=b_a_i,
                b_T_i=b_t_i,
                p_yield_i=p_y_i,
                parents=p_list,
                parent_feats=pf_arr,
                parent_omegas=po_arr,
            )

        return StepInferenceBundle(
            contexts=contexts,
            junction_results=junc_results,
            corridor_result=corridor_result,
        )

    def _update_upstream_anticipation(
        self,
        ctx: VehicleDBNContext,
        a_cmd: float,
    ) -> float | None:
        """Record earliest conflict-induced upstream modulation distance before stop-line."""
        st = ctx.state
        jid = ctx.junction_id
        if jid is None or not math.isfinite(st.dist_to_junction):
            return None
        d_stop = float(st.dist_to_junction)
        if d_stop <= 0.5 or d_stop > self.r_comm_m:
            return None
        key = (ctx.veh_id, jid)
        if key in self._recorded_mod_keys:
            return None
        if a_cmd >= -0.25:
            return None
        # Require an active DBN parent edge (excludes solo curve braking!)
        max_w = float(ctx.parent_omegas.max()) if ctx.parent_omegas.size > 0 else 0.0
        if max_w < 0.20:
            return None
        # Exclude pure solo curve braking right before a left/right turn
        if st.turn_intent in ("L", "R") and ctx.upcoming_movement is not None:
            v_mov = movement_curve_speed_mps(ctx.upcoming_movement, st.v_max)
            a_brk = max(0.5, min(0.55 * abs(float(st.a_min)), 0.55 * 0.65 * GRAVITY_MPS2))
            d_curve = max(0.0, (float(st.v) ** 2 - v_mov ** 2) / (2.0 * a_brk))
            if d_stop <= d_curve + 2.5:
                return None

        self._recorded_mod_keys.add(key)
        self.upstream_mod_distances_m.append(d_stop)
        return d_stop

    @torch.no_grad()
    def act_from_states(
        self,
        network: RoadNetwork,
        v2v_states: Mapping[str, VehicleV2VState],
        timestamp: float,
        *,
        pedestrians_by_junction: Mapping[str, Sequence[PedestrianV2VState]] | None = None,
        pedestrian_v2x_states: Mapping[str, PedestrianV2XState] | None = None,
    ) -> dict[str, float]:
        """Compute strictly causal acceleration commands from V2V states + static map geometry."""
        if not v2v_states:
            self.dbn_cache.prune(set())
            self.corridor_cache.prune(set())
            return {}

        bundle = self.infer_contexts(
            network,
            v2v_states,
            timestamp,
            pedestrians_by_junction=pedestrians_by_junction,
            pedestrian_v2x_states=pedestrian_v2x_states,
        )
        ordered_vids = sorted(bundle.contexts.keys())
        ctx_list = [bundle.contexts[vid] for vid in ordered_vids]

        # Policy proposal mu_theta for all active vehicles in one vectorized batch
        self.policy_model.eval()
        batch = pack_contexts_to_batch(ctx_list, device=self.device)
        u_act, _, _, _ = self.policy_model.sample_action(batch, deterministic=self.deterministic)
        u_np = u_act.detach().cpu().numpy()

        cmds: dict[str, float] = {}
        pure_actions: dict[str, float] = {}
        meu_results: dict[str, MEUResult] = {}
        step_mod_dists: dict[str, float | None] = {}

        for idx, vid in enumerate(ordered_vids):
            ctx = ctx_list[idx]
            st = ctx.state
            a_pure = float(norm_action_to_accel(float(u_np[idx]), st.a_min, st.a_max))
            pure_actions[vid] = a_pure

            if self.mode == "meu":
                res = select_meu_action(ctx, network, a_pure, config=self.meu_config)
                a_final = max(float(st.a_min), min(float(st.a_max), float(res.a_star)))
                meu_results[vid] = res
            else:
                a_final = max(float(st.a_min), min(float(st.a_max), a_pure))

            cmds[vid] = a_final
            step_mod_dists[vid] = self._update_upstream_anticipation(ctx, a_final)

        if self.record_snapshots:
            junc_snaps: dict[str, Any] = {}
            for jid, (st_j, po_j) in bundle.junction_results.items():
                if st_j.graph.num_nodes == 0:
                    continue
                g = st_j.graph
                junc_snaps[jid] = {
                    "node_ids": list(g.node_ids),
                    "topological_order": [g.node_ids[k] for k in po_j.topological_order],
                    "edges": [
                        {
                            "src": g.edge_keys[e][0],
                            "dst": g.edge_keys[e][1],
                            "type": EDGE_TYPE_NAMES[int(g.edge_types[e])],
                            "omega": round(float(po_j.edge_probs_used[e].item()), 5),
                            "p_overlap": round(float(po_j.p_overlap[e].item()), 5),
                        }
                        for e in range(g.num_edges)
                    ],
                    "b_A": [[round(float(x), 5) for x in row] for row in po_j.b_A.detach().cpu().tolist()],
                    "b_T": [[round(float(x), 5) for x in row] for row in po_j.b_T.detach().cpu().tolist()],
                    "yield_prob": [round(float(x), 5) for x in po_j.p_yield.detach().cpu().tolist()],
                }

            veh_snaps: dict[str, Any] = {}
            for vid in ordered_vids:
                ctx = bundle.contexts[vid]
                veh_snaps[vid] = {
                    "action_pure": round(pure_actions[vid], 5),
                    "action_meu": round(meu_results[vid].a_star, 5) if vid in meu_results else round(pure_actions[vid], 5),
                    "action_cmd": round(cmds[vid], 5),
                    "yield_prob": round(float(ctx.p_yield_i), 5),
                    "dist_to_junction": (
                        round(float(ctx.state.dist_to_junction), 3)
                        if math.isfinite(ctx.state.dist_to_junction)
                        else None
                    ),
                    "v": round(float(ctx.state.v), 4),
                    "upstream_mod_distance_m": (
                        round(float(step_mod_dists[vid]), 3) if step_mod_dists[vid] is not None else None
                    ),
                }

            self.snapshots.append(
                {
                    "t": round(float(timestamp), 4),
                    "mode": self.mode,
                    "ablation": self.ablation,
                    "junctions": junc_snaps,
                    "vehicles": veh_snaps,
                }
            )

        return cmds

    def act(
        self,
        sim: TrafficSimulator,
        *,
        pedestrians_by_junction: Mapping[str, Sequence[PedestrianV2VState]] | None = None,
        pedestrian_v2x_states: Mapping[str, PedestrianV2XState] | None = None,
    ) -> dict[str, float]:
        """Uniform controller interface matching Stage 2 baselines (strictly causal V2V/V2X reads only)."""
        network = self._network if self._network is not None else sim.network
        v2v_states = sim.get_v2v_states()
        ped_v2x = (
            pedestrian_v2x_states
            if pedestrian_v2x_states is not None
            else sim.get_pedestrian_v2x_states()
        )
        return self.act_from_states(
            network,
            v2v_states,
            float(sim.t),
            pedestrians_by_junction=pedestrians_by_junction,
            pedestrian_v2x_states=ped_v2x if ped_v2x else None,
        )

    def __call__(self, sim: TrafficSimulator) -> dict[str, float]:
        return self.act(sim)


__all__ = [
    "CoordinatorMode",
    "EmergentDBNCoordinator",
    "PED_CROSSWALK_U_PAD_M",
    "PED_VEH_CLEARANCE_PAD_M",
    "StepInferenceBundle",
    "VALID_COORDINATOR_MODES",
    "build_pedestrian_time_belief",
    "resolve_artifact_path",
]
