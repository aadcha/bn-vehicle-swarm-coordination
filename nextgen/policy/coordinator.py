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
)
from nextgen.dbn.graph import (
    CONFLICT_SUBTYPE_NONE,
    CandidateGraph,
    EDGE_FEAT_DIM,
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_NAMES,
    EDGE_TYPE_PEDESTRIAN,
    NODE_FEAT_DIM,
    NODE_TYPE_VEHICLE,
    N_TIME_BINS,
    PedestrianV2VState,
    R_COMM_DEFAULT_M,
    _encode_directed_edge,
    _encode_vehicle_node,
    analytical_free_eta,
    compute_conflict_overlap_matrix,
    movement_curve_speed_mps,
)
from nextgen.dbn.neural_updater import NeuralDBNUpdater, UnlearnedPriorDBN
from nextgen.env.network import GRAVITY_MPS2, Movement, RoadNetwork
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

    # Order follow pairs front-to-back along chains so `enforce_lane_monotone_priority` is strictly acyclic
    # Leader has smaller dist_to_junction (or smaller route_remaining on exit lane)
    needed_pairs.sort(
        key=lambda pair: (
            float(v2v_states[pair[0]].route_remaining),
            pair[0],
            pair[1],
        )
    )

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
        if u == v:
            continue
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

    for i in range(n):
        vid = g.node_ids[i]
        st_i = v2v_states.get(vid)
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
            st_j_orig = v2v_states.get(g.node_ids[j_orig])
            st_j_use = v2v_states.get(parent_id)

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
                        cz_div = network.conflict_between(st_i.current_movement_id, st_j_orig.current_movement_id)
                        if cz_div is not None and (float(st_j_orig.dist_to_junction) + float(cz_div.s_exit_b)) > -0.2:
                            follow_gap = max(
                                0.0,
                                (float(st_i.dist_to_junction) - float(st_j_orig.dist_to_junction))
                                - 0.5 * (float(st_i.L) + float(st_j_orig.L)),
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
    ) -> StepInferenceBundle:
        """Run strictly causal DBN updates across all junctions + unified corridor FOLLOW graph."""
        if not v2v_states:
            self.dbn_cache.prune(set())
            self.corridor_cache.prune(set())
            return StepInferenceBundle(contexts={}, junction_results={}, corridor_result=None)

        # 1. Group active vehicles within R_comm of their upcoming/current intersection
        hoods: dict[str, list[VehicleV2VState]] = {j.junction_id: [] for j in network.intersections}
        for st in v2v_states.values():
            jid = st.current_junction
            if jid is not None and jid in hoods:
                junc = network.junctions[jid]
                if math.hypot(float(st.x) - junc.xy[0], float(st.y) - junc.xy[1]) <= self.r_comm_m + 1e-9:
                    hoods[jid].append(st)
        for lst in hoods.values():
            lst.sort(key=lambda s: s.id)

        # 2. Run explicit Neural DBN inference at every intersection
        junc_results = self.dbn_model.step_network(
            network,
            hoods,
            self.dbn_cache,
            timestamp=float(timestamp),
            pedestrians_by_junction=pedestrians_by_junction,
            r_comm_m=self.r_comm_m,
            ablation=self.ablation,
            ablation_seed=self.ablation_seed,
            update_cache=True,
        )

        # Collect per-vehicle junction beliefs & directed parent messages
        veh_primary_junc: dict[str, str | None] = {}
        veh_b_A: dict[str, np.ndarray] = {}
        veh_b_T: dict[str, np.ndarray] = {}
        veh_p_yield: dict[str, float] = {}
        veh_parents: dict[str, list[ParentBeliefMessage]] = {vid: [] for vid in v2v_states}
        junction_covered_follow: set[tuple[str, str]] = set()
        in_any_junction: set[str] = set()

        for jid, (state_j, post_j) in junc_results.items():
            g = state_j.graph
            if g.num_nodes == 0:
                continue
            b_a_np = post_j.b_A.detach().cpu().numpy().astype(np.float32, copy=False)
            b_t_np = post_j.b_T.detach().cpu().numpy().astype(np.float32, copy=False)
            py_np = post_j.p_yield.detach().cpu().numpy().astype(np.float32, copy=False)

            for idx, vid in enumerate(g.node_ids):
                if vid not in v2v_states:
                    continue
                in_any_junction.add(vid)
                veh_primary_junc[vid] = jid
                veh_b_A[vid] = b_a_np[idx].copy()
                veh_b_T[vid] = b_t_np[idx].copy()
                veh_p_yield[vid] = float(py_np[idx])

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
            )
            for vid, msgs in j_msgs.items():
                if vid in veh_parents and msgs:
                    veh_parents[vid].extend(msgs)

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
                    veh_parents[vid].extend(msgs)

        # 4. Prune caches strictly to currently active vehicle IDs
        active_ids = set(v2v_states.keys())
        self.dbn_cache.prune(active_ids)
        self.corridor_cache.prune(active_ids)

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
    ) -> dict[str, float]:
        """Uniform controller interface matching Stage 2 baselines (strictly causal V2V reads only)."""
        network = self._network if self._network is not None else sim.network
        v2v_states = sim.get_v2v_states()
        return self.act_from_states(
            network,
            v2v_states,
            float(sim.t),
            pedestrians_by_junction=pedestrians_by_junction,
        )

    def __call__(self, sim: TrafficSimulator) -> dict[str, float]:
        return self.act(sim)


__all__ = [
    "CoordinatorMode",
    "EmergentDBNCoordinator",
    "StepInferenceBundle",
    "VALID_COORDINATOR_MODES",
    "resolve_artifact_path",
]
