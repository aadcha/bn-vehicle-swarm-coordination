"""Causal per-intersection V2V candidate graph & strict-DAG orientation for CS 238 DBN.

Extracts local intersection interaction graphs strictly from causal V2V broadcast state
`o_i^t = (pos, speed, heading, accel, turn_intent, dist_to_junction, free_eta, L, W, v_max, node_type)`
within `R_comm = 90.0 m`, using exact precomputed 2D swept-OBB `ConflictZone` intervals
from `nextgen.env.network`.

Zero legacy event hacks; 100% SE(2) translation/rotation invariant node & edge features;
mathematically guaranteed strict DAG acyclicity via lane-monotone priority projection.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np
import torch

from nextgen.env.geometry import ConflictZone
from nextgen.env.network import GRAVITY_MPS2, Movement, RoadNetwork
from nextgen.env.simulator import VehicleV2VState

# =============================================================================
# Constants & Canonical Time-Shift Discretization
# =============================================================================

R_COMM_DEFAULT_M: float = 90.0

NODE_TYPE_VEHICLE: int = 0
NODE_TYPE_PEDESTRIAN: int = 1

EDGE_TYPE_CONFLICT: int = 0
EDGE_TYPE_FOLLOW: int = 1
EDGE_TYPE_PEDESTRIAN: int = 2
EDGE_TYPE_NAMES: tuple[str, ...] = ("CONFLICT", "FOLLOW", "PEDESTRIAN")

CONFLICT_SUBTYPE_NONE: int = 0
CONFLICT_SUBTYPE_CROSSING: int = 1
CONFLICT_SUBTYPE_MERGING: int = 2
CONFLICT_SUBTYPE_DIVERGING: int = 3

N_TIME_BINS: int = 7
TIME_BIN_OFFSETS_S: tuple[float, ...] = (-1.2, -0.5, 0.0, 0.6, 1.4, 2.6, 4.5)
TIME_BIN_EDGES_S: tuple[float, ...] = (-0.85, -0.25, 0.30, 1.00, 2.00, 3.55)
_TIME_BIN_OFFSETS_NP: np.ndarray = np.asarray(TIME_BIN_OFFSETS_S, dtype=np.float32)

NODE_FEAT_DIM: int = 17
EDGE_FEAT_DIM: int = 16
PRIORITY_LANE_EPS: float = 1e-2


# =============================================================================
# Phase-2-Ready Pedestrian V2V / Crosswalk Observation
# =============================================================================


@dataclass(frozen=True)
class PedestrianV2VState:
    """Causal crosswalk pedestrian state (Phase-2-ready root node, `node_type == 1`)."""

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


# =============================================================================
# Exact Causal Analytical Free-Flow Conflict Arrival Windows
# =============================================================================


def movement_curve_speed_mps(
    mov: Movement | None,
    v_max_mps: float,
    *,
    mu_lat: float = 0.65,
    lat_mu_fraction: float = 0.80,
) -> float:
    """Compute physical lateral-friction curve speed ceiling inside a junction movement."""
    if mov is None:
        return max(1.0, float(v_max_mps))
    v_cap = min(float(v_max_mps), float(mov.speed_limit_mps))
    max_k = float(np.max(np.abs(mov.path.kappa))) if mov.path.kappa.size > 0 else 0.0
    if max_k > 1e-4:
        v_curve = math.sqrt((lat_mu_fraction * mu_lat * GRAVITY_MPS2) / max_k)
        v_cap = min(v_cap, v_curve)
    return max(1.0, v_cap)


def movement_conflict_ref_s(network: RoadNetwork, movement_id: str | None) -> float:
    """Static canonical conflict-zone entry arc-length `s_ref` along `movement_id`.

    Uses the mean `s_enter` across crossing/merging `ConflictZone`s on this movement
    (falling back to `0.0` stop-line if none). Purely a static property of the road map.
    """
    if movement_id is None or movement_id not in network.movements:
        return 0.0
    czs = network.conflicts_for_movement(movement_id)
    enters: list[float] = []
    for cz in czs:
        if cz.conflict_type not in ("crossing", "merging"):
            continue
        if cz.movement_a == movement_id:
            enters.append(float(cz.s_enter_a))
        elif cz.movement_b == movement_id:
            enters.append(float(cz.s_enter_b))
    if not enters:
        return 0.0
    return float(sum(enters) / len(enters))


def analytical_free_eta(
    dist_m: float,
    v_mps: float,
    v_lim_mps: float,
    a_max_mps2: float,
) -> float:
    """Exact causal free-flow travel time to cover `dist_m` under `[0, v_lim]` & `a_max`.

    For `dist_m <= 0` (point already passed), returns negative elapsed estimate `dist_m / max(v, 1.5)`
    clamped to `[-6.0, 0.0]` so conflict occupancy intervals smoothly straddle `t = 0`.
    """
    v_cur = max(0.0, float(v_mps))
    if dist_m <= 0.0:
        return max(-6.0, float(dist_m) / max(v_cur, 1.5))

    v_cap = max(0.5, float(v_lim_mps))
    v0 = min(v_cur, v_cap)
    a_acc = max(0.5, float(a_max_mps2))
    d_acc = max(0.0, (v_cap * v_cap - v0 * v0) / (2.0 * a_acc))
    if dist_m <= d_acc:
        v_end = math.sqrt(v0 * v0 + 2.0 * a_acc * dist_m)
        return (v_end - v0) / a_acc
    return (v_cap - v0) / a_acc + (dist_m - d_acc) / v_cap


def compute_movement_free_eta_to_s(
    st: VehicleV2VState,
    mov: Movement | None,
    s_in_mov: float,
) -> float:
    """Causal free-flow ETA from vehicle `st`'s current pose to arc-length `s_in_mov` in `mov`.

    Accounts analytically for both longitudinal acceleration up to `v_approach` and the
    exact physical curve-braking slowdown from `v_approach` to `v_mov` before entering a turn.
    """
    v_approach = max(0.5, min(float(st.v_max), float(st.speed_limit)))
    v_mov = movement_curve_speed_mps(mov, st.v_max)
    s_target = max(0.0, float(s_in_mov))

    if st.dist_to_junction > 0.0:
        d_stop = float(st.dist_to_junction)
        v0 = max(0.0, min(float(st.v), v_approach))
        a_acc = max(0.5, float(st.a_max))
        a_brk = max(0.5, min(0.55 * abs(float(st.a_min)), 0.55 * 0.65 * GRAVITY_MPS2))

        if v_mov >= v_approach - 0.1:
            t_stop = analytical_free_eta(d_stop, v0, v_approach, a_acc)
        else:
            # Peak speed reachable before needing to brake at `a_brk` down to `v_mov` at stop-line:
            # (v_p^2 - v0^2)/(2*a_acc) + (v_p^2 - v_mov^2)/(2*a_brk) = d_stop
            num = 2.0 * a_acc * a_brk * d_stop + a_brk * v0 * v0 + a_acc * v_mov * v_mov
            v_peak = min(v_approach, math.sqrt(max(v_mov * v_mov, num / (a_acc + a_brk))))
            if v0 >= v_mov:
                if v_peak <= v0 + 1e-6:
                    # Pure braking / short-distance approach into turn
                    t_stop = (2.0 * d_stop) / max(0.5, v0 + v_mov)
                else:
                    d_acc = max(0.0, (v_peak * v_peak - v0 * v0) / (2.0 * a_acc))
                    d_brk = max(0.0, (v_peak * v_peak - v_mov * v_mov) / (2.0 * a_brk))
                    d_crz = max(0.0, d_stop - d_acc - d_brk)
                    t_stop = (
                        (v_peak - v0) / a_acc
                        + d_crz / max(0.5, v_peak)
                        + (v_peak - v_mov) / a_brk
                    )
            else:
                # Starting below curve speed (e.g. just exited prior turn or stopped)
                d_to_peak = max(0.0, (v_peak * v_peak - v0 * v0) / (2.0 * a_acc))
                if d_stop <= d_to_peak:
                    v_end = math.sqrt(v0 * v0 + 2.0 * a_acc * d_stop)
                    t_stop = (v_end - v0) / a_acc
                else:
                    d_brk = max(0.0, (v_peak * v_peak - v_mov * v_mov) / (2.0 * a_brk))
                    d_crz = max(0.0, d_stop - d_to_peak - d_brk)
                    t_stop = (
                        (v_peak - v0) / a_acc
                        + d_crz / max(0.5, v_peak)
                        + max(0.0, v_peak - v_mov) / a_brk
                    )
        return t_stop + s_target / max(1.5, v_mov)

    # Already inside the movement: s_local = -dist_to_junction >= 0
    s_local = max(0.0, -float(st.dist_to_junction))
    d_rem = s_target - s_local
    return analytical_free_eta(d_rem, st.v, v_mov, st.a_max)


def compute_vehicle_reference_eta(st: VehicleV2VState, network: RoadNetwork) -> float:
    """Canonical causal free-flow ETA to vehicle's primary conflict-zone reference point."""
    mov_id = st.upcoming_movement_id
    mov = network.movements.get(mov_id) if mov_id is not None else None
    s_ref = movement_conflict_ref_s(network, mov_id)
    if not math.isfinite(st.dist_to_junction):
        return 15.0
    return compute_movement_free_eta_to_s(st, mov, s_ref)


def compute_conflict_overlap_matrix(
    tau_in_src: float,
    tau_out_src: float,
    tau_in_dst: float,
    tau_out_dst: float,
    edge_type: int,
    *,
    time_bin_offsets: np.ndarray = _TIME_BIN_OFFSETS_NP,
    smooth: bool = True,
) -> np.ndarray:
    """Exact/smooth precomputed `[7, 7]` conflict-interval overlap matrix `[k_src, k_dst]` in `[0, 1]`.

    - For `CONFLICT` and `PEDESTRIAN` edges:
      Computes overlap margin between shifted intervals `[tau_in_src + d_j, tau_out_src + d_j]`
      and `[tau_in_dst + d_i, tau_out_dst + d_i]`. With `smooth=True`, accounts smoothly for
      discrete time-bin half-width (~0.35 s) so close-headway conflicts vary smoothly in `(0, 1)`
      while distant intervals (`gap >= 1.5 s`) decay to `~0.0`.
    - For `FOLLOW` edges (physical leader `src` ahead of follower `dst` on same lane):
      Measures headway catch-up margin `tau_out_src + d_j - (tau_in_dst + d_i)`.
    """
    d_src = time_bin_offsets[:, None]  # [7, 1]
    d_dst = time_bin_offsets[None, :]  # [1, 7]

    in_src = float(tau_in_src) + d_src
    out_src = float(tau_out_src) + d_src
    in_dst = float(tau_in_dst) + d_dst
    out_dst = float(tau_out_dst) + d_dst

    if edge_type == EDGE_TYPE_FOLLOW:
        margin = out_src - in_dst
        if not smooth:
            return (margin >= 0.0).astype(np.float32)
        z = np.clip((margin + 0.55) / 0.35, -20.0, 20.0)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

    overlap_margin = np.minimum(out_src, out_dst) - np.maximum(in_src, in_dst)
    if not smooth:
        return (overlap_margin >= 0.0).astype(np.float32)
    z = np.clip((overlap_margin + 0.40) / 0.25, -20.0, 20.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


# =============================================================================
# Feature Builders (100% SE(2) Translation & Rotation Invariant, Pure V2V)
# =============================================================================


def _encode_vehicle_node(
    st: VehicleV2VState,
    junc_xy: tuple[float, float],
    free_conflict_eta: float,
    r_comm_m: float,
) -> np.ndarray:
    jx, jy = junc_xy
    jdx = jx - float(st.x)
    jdy = jy - float(st.y)
    cy = math.cos(float(st.yaw))
    sy = math.sin(float(st.yaw))
    j_lon = (jdx * cy + jdy * sy) / r_comm_m
    j_lat = (-jdx * sy + jdy * cy) / r_comm_m
    j_dist = math.hypot(jdx, jdy) / r_comm_m

    v_max = max(1.0, float(st.v_max))
    v_norm = float(st.v) / v_max
    v_abs = float(st.v) / 15.0
    a_norm = max(-6.0, min(4.0, float(st.a))) / 5.0
    d_junc = max(-20.0, min(r_comm_m, float(st.dist_to_junction))) / r_comm_m if math.isfinite(st.dist_to_junction) else 1.0
    eta_norm = max(-2.0, min(15.0, float(free_conflict_eta))) / 10.0

    turn = st.turn_intent
    return np.array(
        [
            j_lon,
            j_lat,
            j_dist,
            v_norm,
            v_abs,
            a_norm,
            d_junc,
            eta_norm,
            1.0 if st.in_junction else 0.0,
            1.0 if turn == "L" else 0.0,
            1.0 if turn == "S" else 0.0,
            1.0 if turn == "R" else 0.0,
            float(st.L) / 5.0,
            float(st.W) / 2.5,
            v_max / 15.0,
            float(st.speed_limit) / 15.0,
            0.0,  # is_pedestrian == 0
        ],
        dtype=np.float32,
    )


def _encode_pedestrian_node(
    ped: PedestrianV2VState,
    junc_xy: tuple[float, float],
    r_comm_m: float,
) -> np.ndarray:
    jx, jy = junc_xy
    jdx = jx - float(ped.x)
    jdy = jy - float(ped.y)
    cy = math.cos(float(ped.yaw))
    sy = math.sin(float(ped.yaw))
    j_lon = (jdx * cy + jdy * sy) / r_comm_m
    j_lat = (-jdx * sy + jdy * cy) / r_comm_m
    j_dist = math.hypot(jdx, jdy) / r_comm_m

    v_max = max(0.5, float(ped.v_max))
    return np.array(
        [
            j_lon,
            j_lat,
            j_dist,
            float(ped.v) / v_max,
            float(ped.v) / 15.0,
            max(-3.0, min(3.0, float(ped.a))) / 5.0,
            max(-10.0, min(r_comm_m, float(ped.dist_to_conflict))) / r_comm_m,
            max(-2.0, min(15.0, float(ped.free_eta))) / 10.0,
            1.0 if ped.dist_to_conflict <= 0.0 else 0.0,
            0.0,
            1.0,
            0.0,
            float(ped.L) / 5.0,
            float(ped.W) / 2.5,
            v_max / 15.0,
            v_max / 15.0,
            1.0,  # is_pedestrian == 1
        ],
        dtype=np.float32,
    )


def _encode_directed_edge(
    x_src: float,
    y_src: float,
    yaw_src: float,
    v_src: float,
    x_dst: float,
    y_dst: float,
    yaw_dst: float,
    v_dst: float,
    edge_type: int,
    conflict_subtype: int,
    tau_in_src: float,
    tau_out_src: float,
    tau_in_dst: float,
    tau_out_dst: float,
    r_comm_m: float,
) -> np.ndarray:
    """SE(2)-invariant directed edge feature vector `g_{src -> dst}` in child `dst` heading frame."""
    dx = float(x_src) - float(x_dst)
    dy = float(y_src) - float(y_dst)
    cd = math.cos(float(yaw_dst))
    sd = math.sin(float(yaw_dst))
    rel_lon = (dx * cd + dy * sd) / r_comm_m
    rel_lat = (-dx * sd + dy * cd) / r_comm_m
    euclid = math.hypot(dx, dy) / r_comm_m
    dyaw = float(yaw_src) - float(yaw_dst)

    t_in_s = max(-2.0, min(15.0, float(tau_in_src)))
    t_out_s = max(t_in_s, min(20.0, float(tau_out_src)))
    t_in_d = max(-2.0, min(15.0, float(tau_in_dst)))
    t_out_d = max(t_in_d, min(20.0, float(tau_out_dst)))

    if edge_type == EDGE_TYPE_FOLLOW:
        ov_free = t_out_s - t_in_d
    else:
        ov_free = min(t_out_s, t_out_d) - max(t_in_s, t_in_d)

    return np.array(
        [
            1.0 if edge_type == EDGE_TYPE_CONFLICT else 0.0,
            1.0 if edge_type == EDGE_TYPE_FOLLOW else 0.0,
            1.0 if edge_type == EDGE_TYPE_PEDESTRIAN else 0.0,
            1.0 if conflict_subtype == CONFLICT_SUBTYPE_MERGING else 0.0,
            rel_lon,
            rel_lat,
            euclid,
            math.cos(dyaw),
            math.sin(dyaw),
            (float(v_src) - float(v_dst)) / 15.0,
            t_in_s / 10.0,
            t_in_d / 10.0,
            max(-10.0, min(10.0, t_in_d - t_in_s)) / 5.0,
            max(-5.0, min(5.0, ov_free)) / 2.0,
            max(0.0, min(5.0, t_out_s - t_in_s)) / 2.0,
            max(0.0, min(5.0, t_out_d - t_in_d)) / 2.0,
        ],
        dtype=np.float32,
    )


# =============================================================================
# Candidate Interaction Graph & Oriented Strict DAG Dataclasses
# =============================================================================


@dataclass(frozen=True)
class CandidateGraph:
    """Causal per-intersection candidate interaction graph BEFORE priority DAG orientation.

    Stores both directions of every candidate pair `(u, v)` (`u -> v` and `v -> u`) so that:
    1. The Neural DBN Updater can run symmetric permutation-equivariant GAT layers over
       undirected/bidirectional neighborhoods before predicting priorities `pi`.
    2. `orient_candidate_graph` can orient every pair strictly along lane-monotone priority
       in O(E) time without recomputing geometry or overlap matrices.
    """

    junction_id: str
    node_ids: tuple[str, ...]               # [N]
    node_types: np.ndarray                  # int64 [N] (0=vehicle, 1=pedestrian)
    node_feats: np.ndarray                  # float32 [N, NODE_FEAT_DIM]
    free_conflict_eta: np.ndarray           # float32 [N] (causal anchor for priority)

    # Candidate pairs [P]:
    pair_u: np.ndarray                      # int64 [P]
    pair_v: np.ndarray                      # int64 [P]
    pair_edge_type: np.ndarray              # int64 [P]
    pair_conflict_subtype: np.ndarray       # int64 [P]
    pair_fixed_dir: np.ndarray              # bool [P] (True for FOLLOW and PEDESTRIAN: always u -> v)

    # Precomputed directed features & windows for BOTH orientations (u->v and v->u):
    edge_feats_uv: np.ndarray               # float32 [P, EDGE_FEAT_DIM]
    edge_feats_vu: np.ndarray               # float32 [P, EDGE_FEAT_DIM]
    tau_in_u: np.ndarray                    # float32 [P]
    tau_out_u: np.ndarray                   # float32 [P]
    tau_in_v: np.ndarray                    # float32 [P]
    tau_out_v: np.ndarray                   # float32 [P]
    overlap_uv: np.ndarray                  # float32 [P, 7, 7] (src=u, dst=v)
    overlap_vu: np.ndarray                  # float32 [P, 7, 7] (src=v, dst=u)

    # Front-to-back ordered physical FOLLOW pairs `(leader_idx, follower_idx)` for monotone priority
    follow_pairs_ordered: tuple[tuple[int, int], ...]

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def num_pairs(self) -> int:
        return int(self.pair_u.shape[0])

    def to_tensor_dict(self) -> dict[str, Any]:
        """Serialize compactly into pure Python primitives + tensors (safe for `weights_only=True`)."""
        return {
            "junction_id": self.junction_id,
            "node_ids": list(self.node_ids),
            "node_types": torch.from_numpy(self.node_types.copy()),
            "node_feats": torch.from_numpy(self.node_feats.copy()),
            "free_conflict_eta": torch.from_numpy(self.free_conflict_eta.copy()),
            "pair_u": torch.from_numpy(self.pair_u.copy()),
            "pair_v": torch.from_numpy(self.pair_v.copy()),
            "pair_edge_type": torch.from_numpy(self.pair_edge_type.copy()),
            "pair_conflict_subtype": torch.from_numpy(self.pair_conflict_subtype.copy()),
            "pair_fixed_dir": torch.from_numpy(self.pair_fixed_dir.copy()),
            "edge_feats_uv": torch.from_numpy(self.edge_feats_uv.copy()),
            "edge_feats_vu": torch.from_numpy(self.edge_feats_vu.copy()),
            "tau_in_u": torch.from_numpy(self.tau_in_u.copy()),
            "tau_out_u": torch.from_numpy(self.tau_out_u.copy()),
            "tau_in_v": torch.from_numpy(self.tau_in_v.copy()),
            "tau_out_v": torch.from_numpy(self.tau_out_v.copy()),
            "overlap_uv": torch.from_numpy(self.overlap_uv.copy()),
            "overlap_vu": torch.from_numpy(self.overlap_vu.copy()),
            "follow_pairs_ordered": [list(p) for p in self.follow_pairs_ordered],
        }

    @classmethod
    def from_tensor_dict(cls, d: Mapping[str, Any]) -> CandidateGraph:
        """Reconstruct `CandidateGraph` from `to_tensor_dict()` output."""
        return cls(
            junction_id=str(d["junction_id"]),
            node_ids=tuple(str(x) for x in d["node_ids"]),
            node_types=d["node_types"].cpu().numpy().astype(np.int64, copy=False),
            node_feats=d["node_feats"].cpu().numpy().astype(np.float32, copy=False),
            free_conflict_eta=d["free_conflict_eta"].cpu().numpy().astype(np.float32, copy=False),
            pair_u=d["pair_u"].cpu().numpy().astype(np.int64, copy=False),
            pair_v=d["pair_v"].cpu().numpy().astype(np.int64, copy=False),
            pair_edge_type=d["pair_edge_type"].cpu().numpy().astype(np.int64, copy=False),
            pair_conflict_subtype=d["pair_conflict_subtype"].cpu().numpy().astype(np.int64, copy=False),
            pair_fixed_dir=d["pair_fixed_dir"].cpu().numpy().astype(bool, copy=False),
            edge_feats_uv=d["edge_feats_uv"].cpu().numpy().astype(np.float32, copy=False),
            edge_feats_vu=d["edge_feats_vu"].cpu().numpy().astype(np.float32, copy=False),
            tau_in_u=d["tau_in_u"].cpu().numpy().astype(np.float32, copy=False),
            tau_out_u=d["tau_out_u"].cpu().numpy().astype(np.float32, copy=False),
            tau_in_v=d["tau_in_v"].cpu().numpy().astype(np.float32, copy=False),
            tau_out_v=d["tau_out_v"].cpu().numpy().astype(np.float32, copy=False),
            overlap_uv=d["overlap_uv"].cpu().numpy().astype(np.float32, copy=False),
            overlap_vu=d["overlap_vu"].cpu().numpy().astype(np.float32, copy=False),
            follow_pairs_ordered=tuple((int(p[0]), int(p[1])) for p in d["follow_pairs_ordered"]),
        )


@dataclass(frozen=True)
class DirectedDBNGraph:
    """Strictly acyclic directed intersection DBN graph `G_t = (V_J(t), E_t)`."""

    junction_id: str
    node_ids: tuple[str, ...]
    node_types: np.ndarray                  # int64 [N]
    priority: np.ndarray                    # float64 [N] (+inf for pedestrians)
    src: np.ndarray                         # int64 [E] parent index j
    dst: np.ndarray                         # int64 [E] child index i
    edge_types: np.ndarray                  # int64 [E]
    conflict_subtypes: np.ndarray           # int64 [E]
    edge_keys: tuple[tuple[str, str], ...]  # (parent_id, child_id)
    edge_feats: np.ndarray                  # float32 [E, EDGE_FEAT_DIM]
    tau_in_src: np.ndarray                  # float32 [E]
    tau_out_src: np.ndarray                 # float32 [E]
    tau_in_dst: np.ndarray                  # float32 [E]
    tau_out_dst: np.ndarray                 # float32 [E]
    overlap_matrix: np.ndarray              # float32 [E, 7, 7]
    in_edges: tuple[tuple[int, ...], ...]   # length N: incoming edge indices per node
    pair_flipped: np.ndarray                # bool [E]: True if oriented v->u instead of u->v

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def num_edges(self) -> int:
        return int(self.src.shape[0])

    def topological_order(self) -> list[int]:
        """Exact Kahn topological ordering (roots -> leaves) with deterministic priority tie-break."""
        n = self.num_nodes
        if n == 0:
            return []
        indeg = [0] * n
        out_adj: list[list[int]] = [[] for _ in range(n)]
        for e in range(self.num_edges):
            u = int(self.src[e])
            v = int(self.dst[e])
            if u == v:
                raise ValueError(f"Self-loop detected in DBN graph at node {self.node_ids[u]!r}.")
            out_adj[u].append(v)
            indeg[v] += 1

        # Deterministic root selection: higher priority first, then lexicographical node_id
        ready = sorted(
            [i for i in range(n) if indeg[i] == 0],
            key=lambda i: (-float(self.priority[i]), self.node_ids[i]),
        )
        q: deque[int] = deque(ready)
        order: list[int] = []
        while q:
            u = q.popleft()
            order.append(u)
            newly_ready: list[int] = []
            for v in out_adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    newly_ready.append(v)
            if newly_ready:
                newly_ready.sort(key=lambda i: (-float(self.priority[i]), self.node_ids[i]))
                q.extend(newly_ready)

        if len(order) != n:
            raise ValueError(
                f"Cycle detected in DirectedDBNGraph for junction {self.junction_id!r}: "
                f"visited {len(order)}/{n} nodes."
            )
        return order

    def assert_is_dag(self) -> None:
        """Strictly verify DAG acyclicity and edge priority/type orientation invariants."""
        order = self.topological_order()
        pos = {node: idx for idx, node in enumerate(order)}
        for e in range(self.num_edges):
            j = int(self.src[e])
            i = int(self.dst[e])
            if pos[j] >= pos[i]:
                raise ValueError(f"Topological violation on edge {j}->{i} in {self.junction_id!r}.")
            et = int(self.edge_types[e])
            if et == EDGE_TYPE_PEDESTRIAN:
                if int(self.node_types[j]) != NODE_TYPE_PEDESTRIAN or int(self.node_types[i]) != NODE_TYPE_VEHICLE:
                    raise ValueError(f"PEDESTRIAN edge {j}->{i} must orient pedestrian -> vehicle.")
                if not math.isinf(float(self.priority[j])) or float(self.priority[j]) <= 0.0:
                    raise ValueError(f"Pedestrian root node {self.node_ids[j]!r} must have +inf priority.")
            else:
                pj, pi = float(self.priority[j]), float(self.priority[i])
                if pj < pi - 1e-12:
                    raise ValueError(
                        f"Edge {self.node_ids[j]}->{self.node_ids[i]} violates priority ordering "
                        f"({pj:.4f} < {pi:.4f})."
                    )

    def to_inspectable_dict(self) -> dict[str, Any]:
        """JSON-safe inspectable representation (strictly `allow_nan=False` compatible)."""
        def _safe_float(val: float) -> float | str:
            if math.isinf(val):
                return "inf" if val > 0.0 else "-inf"
            if math.isnan(val):
                return "nan"
            return round(float(val), 6)

        return {
            "junction_id": self.junction_id,
            "nodes": [
                {
                    "idx": i,
                    "id": self.node_ids[i],
                    "node_type": "PEDESTRIAN" if int(self.node_types[i]) == NODE_TYPE_PEDESTRIAN else "VEHICLE",
                    "priority": _safe_float(float(self.priority[i])),
                }
                for i in range(self.num_nodes)
            ],
            "edges": [
                {
                    "idx": e,
                    "src_id": self.edge_keys[e][0],
                    "dst_id": self.edge_keys[e][1],
                    "src_idx": int(self.src[e]),
                    "dst_idx": int(self.dst[e]),
                    "edge_type": EDGE_TYPE_NAMES[int(self.edge_types[e])],
                    "tau_in_src": round(float(self.tau_in_src[e]), 4),
                    "tau_out_src": round(float(self.tau_out_src[e]), 4),
                    "tau_in_dst": round(float(self.tau_in_dst[e]), 4),
                    "tau_out_dst": round(float(self.tau_out_dst[e]), 4),
                }
                for e in range(self.num_edges)
            ],
            "topological_order": [self.node_ids[i] for i in self.topological_order()],
        }


def project_vehicle_to_junction(
    st: VehicleV2VState,
    junction_id: str,
) -> VehicleV2VState | None:
    """Project a causal `VehicleV2VState` onto a specific upcoming conflict `junction_id`.

    - When `st.current_junction == junction_id`, returns `st` verbatim (preserving 100%
      backward compatibility with single-junction callers and `replace(st, ...)` tests).
    - Otherwise searches `st.upcoming_junctions` for `junction_id` and returns a projected
      view carrying exact per-junction `(movement_id, dist_to_junction, in_junction, free_eta)`.
    """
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


def vehicle_physical_stopping_distance(
    v_mps: float,
    a_mps2: float,
    a_min_mps2: float,
    *,
    dt_ctrl: float = 0.10,
    j_max_mps3: float = 4.0,
) -> float:
    """Exact causal stopping distance from `(v, a)` with jerk ramp to `a_min` + 1 control step."""
    v_pos = max(0.0, float(v_mps))
    if v_pos <= 1e-6:
        return 0.0
    a_m = min(-0.5, float(a_min_mps2))
    jm = max(0.5, float(j_max_mps3))
    a_init = max(a_m, float(a_mps2))

    t_r = (a_init - a_m) / jm
    disc = max(0.0, a_init * a_init + 2.0 * jm * v_pos)
    t_zero = (a_init + math.sqrt(disc)) / jm
    if t_zero <= t_r:
        d_brk = max(0.0, v_pos * t_zero + 0.5 * a_init * (t_zero * t_zero) - (jm / 6.0) * (t_zero ** 3))
    else:
        v_after = max(0.0, v_pos + 0.5 * (a_init + a_m) * t_r)
        d_ramp = v_pos * t_r + (a_init / 3.0 + a_m / 6.0) * (t_r * t_r)
        d_brk = max(0.0, d_ramp + (v_after * v_after) / (2.0 * abs(a_m)))
    return d_brk + v_pos * max(0.0, float(dt_ctrl))


# =============================================================================
# Candidate Graph Extractor & Lane-Monotone DAG Orienter
# =============================================================================


def extract_candidate_graph(
    junction_id: str,
    vehicle_states: Sequence[VehicleV2VState],
    network: RoadNetwork,
    *,
    pedestrians: Sequence[PedestrianV2VState] = (),
    r_comm_m: float = R_COMM_DEFAULT_M,
) -> CandidateGraph:
    """Build local per-intersection causal candidate interaction graph strictly within `r_comm_m`.

    Pure V2V kinematics & static map conflict geometry — ZERO future info and ZERO legacy event hacks.
    Supports multi-junction `upcoming_junctions` within `r_comm_m` and physical point-of-no-return
    committed-vehicle priority consistency.
    """
    if junction_id not in network.junctions:
        raise ValueError(f"Unknown junction_id {junction_id!r} for network {network.name!r}.")
    junc = network.junctions[junction_id]
    jx, jy = junc.xy
    radius = float(r_comm_m)

    # Filter & project vehicles strictly to this junction neighborhood within R_comm
    vehs_pairs: list[tuple[VehicleV2VState, VehicleV2VState]] = []  # (projected, original)
    seen_vids: set[str] = set()
    for orig_st in vehicle_states:
        if orig_st.id in seen_vids:
            continue
        proj_st = project_vehicle_to_junction(orig_st, junction_id)
        if proj_st is None:
            continue
        if math.hypot(float(proj_st.x) - jx, float(proj_st.y) - jy) <= radius + 1e-9:
            vehs_pairs.append((proj_st, orig_st))
            seen_vids.add(orig_st.id)
    vehs_pairs.sort(key=lambda pair: pair[0].id)
    vehs: list[VehicleV2VState] = [p[0] for p in vehs_pairs]
    orig_vehs: list[VehicleV2VState] = [p[1] for p in vehs_pairs]

    # Filter Phase-2-ready pedestrians within R_comm
    peds: list[PedestrianV2VState] = []
    for ped in pedestrians:
        if ped.junction_id != junction_id:
            continue
        if math.hypot(float(ped.x) - jx, float(ped.y) - jy) <= radius + 1e-9:
            peds.append(ped)
    peds.sort(key=lambda p: p.id)

    n_veh = len(vehs)
    n_ped = len(peds)
    n_tot = n_veh + n_ped

    if n_tot == 0:
        return CandidateGraph(
            junction_id=junction_id,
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

    node_ids: list[str] = []
    node_types = np.zeros((n_tot,), dtype=np.int64)
    node_feats = np.zeros((n_tot, NODE_FEAT_DIM), dtype=np.float32)
    free_etas = np.zeros((n_tot,), dtype=np.float32)

    veh_from_lane: list[str | None] = []
    veh_mov_id: list[str | None] = []
    veh_mov_obj: list[Movement | None] = []
    veh_is_primary: list[bool] = []
    vid_to_idx: dict[str, int] = {}

    for idx, st in enumerate(vehs):
        mov_id = st.upcoming_movement_id
        mov = network.movements.get(mov_id) if mov_id is not None else None
        from_lid = mov.from_lane_id if mov is not None else st.current_lane_id
        ref_eta = compute_vehicle_reference_eta(st, network)

        node_ids.append(st.id)
        vid_to_idx[st.id] = idx
        node_types[idx] = NODE_TYPE_VEHICLE
        node_feats[idx] = _encode_vehicle_node(st, (jx, jy), ref_eta, radius)
        free_etas[idx] = float(max(-2.0, min(20.0, ref_eta)))
        veh_from_lane.append(from_lid)
        veh_mov_id.append(mov_id)
        veh_mov_obj.append(mov)
        veh_is_primary.append(orig_vehs[idx].current_junction == junction_id)

    for k, ped in enumerate(peds):
        idx = n_veh + k
        node_ids.append(ped.id)
        node_types[idx] = NODE_TYPE_PEDESTRIAN
        node_feats[idx] = _encode_pedestrian_node(ped, (jx, jy), radius)
        free_etas[idx] = float(max(-2.0, min(20.0, ped.free_eta)))

    # Collect candidate pairs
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
    follow_pairs_ordered: list[tuple[int, int]] = []
    follow_pair_set: set[tuple[int, int]] = set()

    def _add_pair(
        u: int,
        v: int,
        etype: int,
        ctype: int,
        fixed: bool,
        xu: float,
        yu: float,
        yawu: float,
        vu: float,
        xv: float,
        yv: float,
        yawv: float,
        vv: float,
        ti_u: float,
        to_u: float,
        ti_v: float,
        to_v: float,
    ) -> None:
        p_u.append(u)
        p_v.append(v)
        p_etype.append(etype)
        p_ctype.append(ctype)
        p_fixed.append(fixed)
        tin_u.append(float(ti_u))
        tout_u.append(float(to_u))
        tin_v.append(float(ti_v))
        tout_v.append(float(to_v))
        ef_uv.append(
            _encode_directed_edge(xu, yu, yawu, vu, xv, yv, yawv, vv, etype, ctype, ti_u, to_u, ti_v, to_v, radius)
        )
        ef_vu.append(
            _encode_directed_edge(xv, yv, yawv, vv, xu, yu, yawu, vu, etype, ctype, ti_v, to_v, ti_u, to_u, radius)
        )
        ov_uv.append(compute_conflict_overlap_matrix(ti_u, to_u, ti_v, to_v, etype))
        ov_vu.append(compute_conflict_overlap_matrix(ti_v, to_v, ti_u, to_u, etype))

    def _add_follow_pair(lead_i: int, foll_i: int) -> None:
        if lead_i == foll_i or (lead_i, foll_i) in follow_pair_set:
            return
        follow_pair_set.add((lead_i, foll_i))
        follow_pairs_ordered.append((lead_i, foll_i))
        st_l = vehs[lead_i]
        st_f = vehs[foll_i]

        # Reference crossing times at stop-line (s_mov = 0.0) + physical headway envelope
        tau_l = compute_movement_free_eta_to_s(st_l, veh_mov_obj[lead_i], 0.0)
        tau_f = compute_movement_free_eta_to_s(st_f, veh_mov_obj[foll_i], 0.0)
        v_ref = max(3.0, min(float(st_l.v_max), float(st_f.v_max), max(float(st_l.v), float(st_f.v), 4.0)))
        h_follow = (0.5 * (float(st_l.L) + float(st_f.L)) + 2.5) / v_ref
        _add_pair(
            lead_i,
            foll_i,
            EDGE_TYPE_FOLLOW,
            CONFLICT_SUBTYPE_NONE,
            True,
            st_l.x,
            st_l.y,
            st_l.yaw,
            st_l.v,
            st_f.x,
            st_f.y,
            st_f.yaw,
            st_f.v,
            tau_l,
            tau_l + h_follow,
            tau_f,
            tau_f + h_follow,
        )

    # 1. Same-approach FOLLOW chains (strictly ordered leader -> follower by dist_to_junction)
    #    Primary vehicles physically on `flid` form exact approach chains; upstream multi-junction
    #    vehicles link strictly via their causal same-route `leader_id` (avoiding bogus links
    #    between perpendicular upstream approaches that haven't merged onto `flid` yet).
    by_approach: dict[str, list[int]] = {}
    for idx in range(n_veh):
        flid = veh_from_lane[idx]
        if flid is not None and veh_is_primary[idx]:
            by_approach.setdefault(flid, []).append(idx)

    for flid in sorted(by_approach.keys()):
        chain = by_approach[flid]
        if len(chain) < 2:
            continue
        # Smaller dist_to_junction == further forward == physical leader
        chain.sort(key=lambda idx: (float(vehs[idx].dist_to_junction), vehs[idx].id))
        for k in range(len(chain) - 1):
            _add_follow_pair(chain[k], chain[k + 1])

    # Cross-stub physical same-route leader edges for multi-junction vehicles within R_comm
    for foll_i in range(n_veh):
        if veh_is_primary[foll_i]:
            continue
        orig_f = orig_vehs[foll_i]
        lid = orig_f.leader_id
        if lid is None or not math.isfinite(orig_f.leader_gap_m) or float(orig_f.leader_gap_m) > radius:
            continue
        lead_i = vid_to_idx.get(lid)
        if lead_i is None or lead_i == foll_i:
            continue
        if float(vehs[lead_i].dist_to_junction) < float(vehs[foll_i].dist_to_junction) - 1e-6:
            _add_follow_pair(lead_i, foll_i)

    follow_pairs_ordered.sort(
        key=lambda p: (
            float(vehs[p[0]].dist_to_junction),
            float(vehs[p[1]].dist_to_junction),
            vehs[p[0]].id,
            vehs[p[1]].id,
        )
    )

    # 2. Cross-approach / merging CONFLICT pairs using exact geometric ConflictZone intervals
    #    with kinematic point-of-no-return priority consistency (Step 2)
    for a in range(n_veh - 1):
        ma_id = veh_mov_id[a]
        if ma_id is None:
            continue
        st_a = vehs[a]
        mov_a = veh_mov_obj[a]
        len_pad_a = 0.5 * max(0.0, float(st_a.L) - 4.5) + 0.35
        d_stop_a = vehicle_physical_stopping_distance(st_a.v, st_a.a, st_a.a_min)
        for b in range(a + 1, n_veh):
            # Same-approach vehicles are already strictly ordered in FOLLOW chains
            if veh_from_lane[a] is not None and veh_from_lane[a] == veh_from_lane[b]:
                continue
            mb_id = veh_mov_id[b]
            if mb_id is None:
                continue
            cz: ConflictZone | None = network.conflict_between(ma_id, mb_id)
            if cz is None:
                continue
            st_b = vehs[b]
            # Skip only if either vehicle has already completely cleared the conflict zone
            d_out_a = float(st_a.dist_to_junction) + float(cz.s_exit_a)
            d_out_b = float(st_b.dist_to_junction) + float(cz.s_exit_b)
            if d_out_a <= -0.5 or d_out_b <= -0.5:
                continue

            mov_b = veh_mov_obj[b]
            ti_a = compute_movement_free_eta_to_s(st_a, mov_a, cz.s_enter_a)
            to_a = max(ti_a + 0.15, compute_movement_free_eta_to_s(st_a, mov_a, cz.s_exit_a))
            ti_b = compute_movement_free_eta_to_s(st_b, mov_b, cz.s_enter_b)
            to_b = max(ti_b + 0.15, compute_movement_free_eta_to_s(st_b, mov_b, cz.s_exit_b))

            if cz.conflict_type == "crossing":
                csub = CONFLICT_SUBTYPE_CROSSING
            elif cz.conflict_type == "merging":
                csub = CONFLICT_SUBTYPE_MERGING
            else:
                csub = CONFLICT_SUBTYPE_DIVERGING

            # Point-of-no-return committed-vehicle consistency:
            # Never ask a physically unstoppable vehicle to yield to one that can still stop!
            len_pad_b = 0.5 * max(0.0, float(st_b.L) - 4.5) + 0.35
            d_enter_a = float(st_a.dist_to_junction) + float(cz.s_enter_a) - len_pad_a
            d_enter_b = float(st_b.dist_to_junction) + float(cz.s_enter_b) - len_pad_b
            d_stop_b = vehicle_physical_stopping_distance(st_b.v, st_b.a, st_b.a_min)

            a_in_zone = d_enter_a <= 0.0
            b_in_zone = d_enter_b <= 0.0
            a_committed = d_enter_a <= d_stop_a
            b_committed = d_enter_b <= d_stop_b
            a_stoppable = d_enter_a > d_stop_a + 0.5
            b_stoppable = d_enter_b > d_stop_b + 0.5

            # Tier 1: Already physically inside the conflict zone ALWAYS outranks a vehicle outside it.
            # Tier 2: Past physical stopping distance (point of no return) outranks a stoppable vehicle.
            if (a_in_zone and not b_in_zone) or (a_committed and b_stoppable):
                _add_pair(
                    a, b, EDGE_TYPE_CONFLICT, csub, True,
                    st_a.x, st_a.y, st_a.yaw, st_a.v,
                    st_b.x, st_b.y, st_b.yaw, st_b.v,
                    ti_a, to_a, ti_b, to_b,
                )
            elif (b_in_zone and not a_in_zone) or (b_committed and a_stoppable):
                _add_pair(
                    b, a, EDGE_TYPE_CONFLICT, csub, True,
                    st_b.x, st_b.y, st_b.yaw, st_b.v,
                    st_a.x, st_a.y, st_a.yaw, st_a.v,
                    ti_b, to_b, ti_a, to_a,
                )
            else:
                _add_pair(
                    a, b, EDGE_TYPE_CONFLICT, csub, False,
                    st_a.x, st_a.y, st_a.yaw, st_a.v,
                    st_b.x, st_b.y, st_b.yaw, st_b.v,
                    ti_a, to_a, ti_b, to_b,
                )

    # 3. Phase-2-ready PEDESTRIAN -> VEHICLE fixed-root edges
    for k, ped in enumerate(peds):
        ped_idx = n_veh + k
        ti_p = float(ped.free_eta)
        to_p = ti_p + max(0.5, float(ped.conflict_duration_s))
        for v_idx, st_v in enumerate(vehs):
            # Vehicle's crosswalk crossing window right near junction stop-line (s_mov in [0, L])
            mov_v = veh_mov_obj[v_idx]
            ti_v = compute_movement_free_eta_to_s(st_v, mov_v, 0.0)
            to_v = max(ti_v + 0.3, compute_movement_free_eta_to_s(st_v, mov_v, float(st_v.L) + 3.0))
            _add_pair(
                ped_idx,
                v_idx,
                EDGE_TYPE_PEDESTRIAN,
                CONFLICT_SUBTYPE_CROSSING,
                True,
                ped.x,
                ped.y,
                ped.yaw,
                ped.v,
                st_v.x,
                st_v.y,
                st_v.yaw,
                st_v.v,
                ti_p,
                to_p,
                ti_v,
                to_v,
            )

    n_pairs = len(p_u)
    if n_pairs == 0:
        return CandidateGraph(
            junction_id=junction_id,
            node_ids=tuple(node_ids),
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
            follow_pairs_ordered=tuple(follow_pairs_ordered),
        )

    return CandidateGraph(
        junction_id=junction_id,
        node_ids=tuple(node_ids),
        node_types=node_types,
        node_feats=node_feats,
        free_conflict_eta=free_etas,
        pair_u=np.asarray(p_u, dtype=np.int64),
        pair_v=np.asarray(p_v, dtype=np.int64),
        pair_edge_type=np.asarray(p_etype, dtype=np.int64),
        pair_conflict_subtype=np.asarray(p_ctype, dtype=np.int64),
        pair_fixed_dir=np.asarray(p_fixed, dtype=bool),
        edge_feats_uv=np.stack(ef_uv, axis=0),
        edge_feats_vu=np.stack(ef_vu, axis=0),
        tau_in_u=np.asarray(tin_u, dtype=np.float32),
        tau_out_u=np.asarray(tout_u, dtype=np.float32),
        tau_in_v=np.asarray(tin_v, dtype=np.float32),
        tau_out_v=np.asarray(tout_v, dtype=np.float32),
        overlap_uv=np.stack(ov_uv, axis=0),
        overlap_vu=np.stack(ov_vu, axis=0),
        follow_pairs_ordered=tuple(follow_pairs_ordered),
    )


def _resolve_fixed_precedence_dag(
    cand: CandidateGraph,
) -> tuple[list[int], list[list[int]], set[int]]:
    """Build guaranteed-acyclic hard precedence DAG combining `FOLLOW` & committed `CONFLICT` pairs.

    Tier 1: physical `FOLLOW` chains (`follow_pairs_ordered`) are added first.
    Tier 2: committed-vehicle `CONFLICT` edges (`pair_fixed_dir == True`) are added greedily in
    deterministic permutation-equivariant order (earliest conflict entry `tau_in_u` first); any
    rare cycle-closing edge (e.g., 3 mutually committed vehicles) is cleanly demoted to continuous
    priority ordering so `DirectedDBNGraph.assert_is_dag()` holds unconditionally.
    """
    n = cand.num_nodes
    out_adj: list[list[int]] = [[] for _ in range(n)]
    out_sets: list[set[int]] = [set() for _ in range(n)]
    indeg = [0] * n
    demoted_pairs: set[int] = set()

    def _can_reach(start: int, target: int) -> bool:
        if start == target:
            return True
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nxt in out_adj[cur]:
                if nxt == target:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    def _try_add(u: int, v: int) -> bool:
        if u == v:
            return False
        if v in out_sets[u]:
            return True
        if _can_reach(v, u):
            return False
        out_adj[u].append(v)
        out_sets[u].add(v)
        indeg[v] += 1
        return True

    # Tier 1: physical FOLLOW chains
    for lead_idx, foll_idx in cand.follow_pairs_ordered:
        _try_add(int(lead_idx), int(foll_idx))

    # Tier 2: committed-vehicle CONFLICT pairs (sorted permutation-equivariantly by urgency & IDs)
    p = cand.num_pairs
    committed_edges: list[tuple[float, str, str, int, int, int]] = []
    for e in range(p):
        if int(cand.pair_edge_type[e]) == EDGE_TYPE_CONFLICT and bool(cand.pair_fixed_dir[e]):
            u = int(cand.pair_u[e])
            v = int(cand.pair_v[e])
            committed_edges.append(
                (float(cand.tau_in_u[e]), cand.node_ids[u], cand.node_ids[v], e, u, v)
            )
    if committed_edges:
        committed_edges.sort(key=lambda item: (item[0], item[1], item[2]))
        for _, _, _, e, u, v in committed_edges:
            if not _try_add(u, v):
                demoted_pairs.add(e)

    # Deterministic Kahn topological order of hard-precedence DAG H
    ready = sorted([i for i in range(n) if indeg[i] == 0], key=lambda i: cand.node_ids[i])
    q: deque[int] = deque(ready)
    topo: list[int] = []
    while q:
        u = q.popleft()
        topo.append(u)
        newly: list[int] = []
        for v in out_adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                newly.append(v)
        if newly:
            newly.sort(key=lambda i: cand.node_ids[i])
            q.extend(newly)

    return topo, out_adj, demoted_pairs


def enforce_lane_monotone_priority(
    cand: CandidateGraph,
    raw_priority: torch.Tensor,
    *,
    lane_eps: float = PRIORITY_LANE_EPS,
    _resolved_dag: tuple[list[int], list[list[int]], set[int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project raw neural priorities onto the lane- & committed-monotone cone (autograd-safe).

    Returns:
      - `eff_pi_finite`: `[N]` finite differentiable priority tensor (used in pairwise precedence loss).
      - `eff_pi_with_inf`: `[N]` priority tensor where pedestrian nodes (`node_type == 1`) have `+inf`.
    """
    n = cand.num_nodes
    if n == 0:
        empty = raw_priority.new_zeros((0,))
        return empty, empty

    topo, out_adj, _ = _resolved_dag if _resolved_dag is not None else _resolve_fixed_precedence_dag(cand)
    pi_list = [raw_priority[i] for i in range(n)]
    for u in topo:
        for v in out_adj[u]:
            pi_list[v] = torch.minimum(pi_list[v], pi_list[u] - lane_eps)
    eff_pi_finite = torch.stack(pi_list, dim=0)

    is_ped = torch.as_tensor(cand.node_types == NODE_TYPE_PEDESTRIAN, device=raw_priority.device)
    if bool(is_ped.any()):
        inf_t = torch.full_like(eff_pi_finite, float("inf"))
        eff_pi_with_inf = torch.where(is_ped, inf_t, eff_pi_finite)
    else:
        eff_pi_with_inf = eff_pi_finite
    return eff_pi_finite, eff_pi_with_inf


def orient_candidate_graph(
    cand: CandidateGraph,
    raw_priority: torch.Tensor | np.ndarray,
    *,
    lane_eps: float = PRIORITY_LANE_EPS,
    verify_dag: bool = False,
) -> tuple[DirectedDBNGraph, torch.Tensor, torch.Tensor]:
    """Orient all candidate pairs strictly into an acyclic `DirectedDBNGraph`.

    Guarantees:
    - `PEDESTRIAN` edges ALWAYS orient pedestrian (`+inf`) -> vehicle.
    - `FOLLOW` edges ALWAYS orient physical leader -> follower (`eff_pi[leader] > eff_pi[follower]`).
    - Accepted committed `CONFLICT` edges ALWAYS orient committed -> stoppable (`eff_pi[a] > eff_pi[b]`),
      while any rare 3-way committed cycle edge falls back cleanly to continuous priority ordering.
    - Remaining `CONFLICT` edges orient strictly along `(eff_pi[j], -id_rank[j]) > (eff_pi[i], -id_rank[i])`.
    - Strict DAG acyclicity holds by mathematical construction (every edge strictly decreases a total order).
    """
    if isinstance(raw_priority, np.ndarray):
        raw_t = torch.as_tensor(raw_priority, dtype=torch.float32)
    else:
        raw_t = raw_priority

    resolved = _resolve_fixed_precedence_dag(cand)
    _, _, demoted_pairs = resolved
    eff_pi_finite, eff_pi_with_inf = enforce_lane_monotone_priority(
        cand, raw_t, lane_eps=lane_eps, _resolved_dag=resolved
    )
    n = cand.num_nodes
    p = cand.num_pairs

    pi_np = eff_pi_with_inf.detach().cpu().numpy().astype(np.float64, copy=False)

    if p == 0:
        graph = DirectedDBNGraph(
            junction_id=cand.junction_id,
            node_ids=cand.node_ids,
            node_types=cand.node_types,
            priority=pi_np,
            src=np.zeros((0,), dtype=np.int64),
            dst=np.zeros((0,), dtype=np.int64),
            edge_types=np.zeros((0,), dtype=np.int64),
            conflict_subtypes=np.zeros((0,), dtype=np.int64),
            edge_keys=(),
            edge_feats=np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32),
            tau_in_src=np.zeros((0,), dtype=np.float32),
            tau_out_src=np.zeros((0,), dtype=np.float32),
            tau_in_dst=np.zeros((0,), dtype=np.float32),
            tau_out_dst=np.zeros((0,), dtype=np.float32),
            overlap_matrix=np.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=np.float32),
            in_edges=tuple(() for _ in range(n)),
            pair_flipped=np.zeros((0,), dtype=bool),
        )
        return graph, eff_pi_finite, eff_pi_with_inf

    src = np.empty((p,), dtype=np.int64)
    dst = np.empty((p,), dtype=np.int64)
    flipped = np.zeros((p,), dtype=bool)
    edge_keys: list[tuple[str, str]] = []
    in_lists: list[list[int]] = [[] for _ in range(n)]

    for e in range(p):
        u = int(cand.pair_u[e])
        v = int(cand.pair_v[e])
        if bool(cand.pair_fixed_dir[e]) and e not in demoted_pairs:
            flip = False
        else:
            pu = float(pi_np[u])
            pv = float(pi_np[v])
            if pu > pv:
                flip = False
            elif pv > pu:
                flip = True
            else:
                # Deterministic lexicographical tie-break matching topological_order()
                flip = cand.node_ids[v] < cand.node_ids[u]

        flipped[e] = flip
        s_idx, d_idx = (v, u) if flip else (u, v)
        src[e] = s_idx
        dst[e] = d_idx
        edge_keys.append((cand.node_ids[s_idx], cand.node_ids[d_idx]))
        in_lists[d_idx].append(e)

    flip_1d = flipped[:, None]
    flip_2d = flipped[:, None, None]
    edge_feats = np.where(flip_1d, cand.edge_feats_vu, cand.edge_feats_uv)
    tau_in_src = np.where(flipped, cand.tau_in_v, cand.tau_in_u)
    tau_out_src = np.where(flipped, cand.tau_out_v, cand.tau_out_u)
    tau_in_dst = np.where(flipped, cand.tau_in_u, cand.tau_in_v)
    tau_out_dst = np.where(flipped, cand.tau_out_u, cand.tau_out_v)
    overlap_matrix = np.where(flip_2d, cand.overlap_vu, cand.overlap_uv)

    graph = DirectedDBNGraph(
        junction_id=cand.junction_id,
        node_ids=cand.node_ids,
        node_types=cand.node_types,
        priority=pi_np,
        src=src,
        dst=dst,
        edge_types=cand.pair_edge_type,
        conflict_subtypes=cand.pair_conflict_subtype,
        edge_keys=tuple(edge_keys),
        edge_feats=edge_feats,
        tau_in_src=tau_in_src,
        tau_out_src=tau_out_src,
        tau_in_dst=tau_in_dst,
        tau_out_dst=tau_out_dst,
        overlap_matrix=overlap_matrix,
        in_edges=tuple(tuple(lst) for lst in in_lists),
        pair_flipped=flipped,
    )
    if verify_dag:
        graph.assert_is_dag()
    return graph, eff_pi_finite, eff_pi_with_inf


__all__ = [
    "CONFLICT_SUBTYPE_CROSSING",
    "CONFLICT_SUBTYPE_DIVERGING",
    "CONFLICT_SUBTYPE_MERGING",
    "CONFLICT_SUBTYPE_NONE",
    "CandidateGraph",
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
    "PRIORITY_LANE_EPS",
    "PedestrianV2VState",
    "R_COMM_DEFAULT_M",
    "TIME_BIN_EDGES_S",
    "TIME_BIN_OFFSETS_S",
    "analytical_free_eta",
    "compute_conflict_overlap_matrix",
    "compute_movement_free_eta_to_s",
    "compute_vehicle_reference_eta",
    "enforce_lane_monotone_priority",
    "extract_candidate_graph",
    "movement_conflict_ref_s",
    "movement_curve_speed_mps",
    "orient_candidate_graph",
    "project_vehicle_to_junction",
    "vehicle_physical_stopping_distance",
]
