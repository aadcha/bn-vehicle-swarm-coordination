"""Strictly causal Emergent DBN Coordinator (`pure` and `meu` modes).

Couples `NeuralDBNUpdater` (for junction `CONFLICT`/`FOLLOW`/`PEDESTRIAN` graphs and the
corridor `FOLLOW` graph), `DBNWeavingPolicy`, and optional pure DBN-posterior MEU selection.
Uses one unified candidate-graph extractor at train and test time, with zero runtime belief
overrides, zero silent fallbacks, and zero analytical safety shields.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import logging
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
    VALID_ABLATION_MODES,
    _deterministic_derangement,
)
from nextgen.dbn.graph import (
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_NAMES,
    EDGE_TYPE_PEDESTRIAN,
    NODE_TYPE_VEHICLE,
    PedestrianV2VState,
    R_COMM_DEFAULT_M,
    extract_candidate_graph,
    extract_corridor_follow_graph,
    movement_curve_speed_mps,
    project_vehicle_to_junction,
)
from nextgen.dbn.neural_updater import NeuralDBNUpdater, UnlearnedPriorDBN
from nextgen.env.geometry import GRAVITY_MPS2, jerk_stopping_distance
from nextgen.env.network import RoadNetwork
from nextgen.env.pedestrians import PedestrianV2XState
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

logger = logging.getLogger(__name__)
CoordinatorMode = Literal["pure", "meu"]
VALID_COORDINATOR_MODES: tuple[str, ...] = ("pure", "meu")

_JunctionResult = tuple[IntersectionDBNState, IntersectionDBNPosteriors]


def resolve_artifact_path(rel_or_abs: str | Path, *, must_exist: bool = False) -> Path:
    """Resolve an artifact path locally first, then via the primary git worktree root."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        if must_exist and not p.exists():
            raise FileNotFoundError(f"Required artifact not found: {p}")
        return p
    if p.exists():
        return p.resolve()

    repo_root = Path(__file__).resolve().parents[2]
    local_cand = repo_root / p
    if local_cand.exists():
        return local_cand

    # Git worktrees store a `.git` file pointing at `<primary>/.git/worktrees/<name>`.
    git_entry = repo_root / ".git"
    if git_entry.is_file():
        text = git_entry.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir:"):
            gitdir = Path(text.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (repo_root / gitdir).resolve()
            if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                cand = gitdir.parent.parent.parent / p
                if cand.exists():
                    return cand

    if must_exist:
        raise FileNotFoundError(
            f"Required artifact not found at {local_cand} (or primary worktree)."
        )
    return local_cand


def _posteriors_to_numpy(
    post: IntersectionDBNPosteriors,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detach `(b_A, b_T, p_yield)` posteriors to float32 numpy views."""
    return (
        post.b_A.detach().cpu().numpy().astype(np.float32, copy=False),
        post.b_T.detach().cpu().numpy().astype(np.float32, copy=False),
        post.p_yield.detach().cpu().numpy().astype(np.float32, copy=False),
    )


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
    """Convert one DBN graph and its posteriors into per-vehicle `ParentBeliefMessage` lists."""
    g = state.graph
    n, e_cnt = g.num_nodes, g.num_edges
    out: dict[str, list[ParentBeliefMessage]] = {vid: [] for vid in g.node_ids}
    if e_cnt == 0:
        return out

    b_A_np, b_T_np, _ = _posteriors_to_numpy(post)
    b_A_pr = post.b_A_prior.detach().cpu().numpy().astype(np.float32, copy=False)
    b_T_pr = post.b_T_prior.detach().cpu().numpy().astype(np.float32, copy=False)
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

    def _veh_state(node_idx: int) -> VehicleV2VState:
        vid_q = g.node_ids[node_idx]
        if vid_q not in v2v_states:
            raise RuntimeError(
                f"Vehicle node {vid_q!r} in DBN graph {g.junction_id!r} missing from v2v_states."
            )
        raw = v2v_states[vid_q]
        if is_corridor:
            return raw
        cached = proj_cache.get(vid_q)
        if cached is not None:
            return cached
        proj = project_vehicle_to_junction(raw, g.junction_id)
        if proj is None:
            raise RuntimeError(
                f"Vehicle {vid_q!r} in junction {g.junction_id!r} failed junction projection."
            )
        proj_cache[vid_q] = proj
        return proj

    for i in range(n):
        if int(g.node_types[i]) != NODE_TYPE_VEHICLE:
            continue
        vid = g.node_ids[i]
        st_i = _veh_state(i)
        d_stop_i = jerk_stopping_distance(
            float(st_i.v), float(st_i.a), float(st_i.a_min), 4.0, dt_ctrl=0.10
        )
        msgs = out[vid]

        for e in g.in_edges[i]:
            j_orig = int(g.src[e])
            if ablation == "shuffled_parents":
                e_use, j_use = edge_perm[e], node_perm[j_orig]
                b_a_j, b_t_j = b_A_pr[j_use], b_T_pr[j_use]
            else:
                e_use, j_use = e, j_orig
                pid_j = g.node_ids[j_use]
                b_a_j = (
                    override_b_A[pid_j]
                    if (override_b_A is not None and pid_j in override_b_A)
                    else b_A_np[j_use]
                )
                b_t_j = (
                    override_b_T[pid_j]
                    if (override_b_T is not None and pid_j in override_b_T)
                    else b_T_np[j_use]
                )

            w_e, p_ov = float(omega_np[e_use]), float(p_ov_np[e])
            etype, csub = int(g.edge_types[e]), int(g.conflict_subtypes[e])
            tau_in_j, tau_out_j = float(g.tau_in_src[e_use]), float(g.tau_out_src[e_use])
            tau_in_i, tau_out_i = float(g.tau_in_dst[e]), float(g.tau_out_dst[e])
            d_enter_i, d_exit_i = float(g.d_enter_dst[e]), float(g.d_exit_dst[e])

            v_j_exit = follow_gap = follow_v_j = follow_a_j = 0.0
            follow_a_min_j, follow_v_max_j = -5.5, 13.89

            if etype == EDGE_TYPE_CONFLICT:
                if int(g.node_types[j_use]) == NODE_TYPE_VEHICLE:
                    st_j = _veh_state(j_use)
                    mov_j = (
                        network.movements[st_j.upcoming_movement_id]
                        if st_j.upcoming_movement_id is not None
                        else None
                    )
                    if mov_j is not None:
                        v_j_exit = movement_curve_speed_mps(mov_j, st_j.v_max)
            elif etype == EDGE_TYPE_PEDESTRIAN:
                if not (math.isfinite(d_enter_i) and math.isfinite(d_exit_i)):
                    raise ValueError(
                        f"Non-finite pedestrian crosswalk distance on edge {g.edge_keys[e]}."
                    )
            elif etype == EDGE_TYPE_FOLLOW:
                if ablation == "shuffled_parents" and int(g.node_types[j_use]) == NODE_TYPE_VEHICLE:
                    st_j = _veh_state(j_use)
                    follow_gap = max(
                        0.0,
                        float(g.edge_feats[e_use, 6]) * R_COMM_DEFAULT_M
                        - 0.5 * (float(st_i.L) + float(st_j.L)),
                    )
                else:
                    st_j = _veh_state(j_orig)
                    follow_gap = float(g.follow_gap_m[e])
                    if not math.isfinite(follow_gap):
                        raise ValueError(f"Non-finite FOLLOW gap on edge {g.edge_keys[e]}.")
                follow_v_j, follow_a_j = float(st_j.v), float(st_j.a)
                follow_a_min_j, follow_v_max_j = float(st_j.a_min), float(st_j.v_max)
            else:
                raise ValueError(f"Unknown DBN edge type {etype!r} in graph {g.junction_id!r}.")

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
                conflict_subtype=csub,
                d_enter_i=d_enter_i,
                d_exit_i=d_exit_i,
                d_stop_ego=d_stop_i,
                v_j_exit=v_j_exit,
                follow_gap_m=follow_gap if etype == EDGE_TYPE_FOLLOW else 0.0,
                follow_rel_v=(follow_v_j - float(st_i.v)) if etype == EDGE_TYPE_FOLLOW else 0.0,
                follow_a_j=follow_a_j if etype == EDGE_TYPE_FOLLOW else 0.0,
            )
            msgs.append(
                ParentBeliefMessage(
                    parent_id=g.node_ids[j_use],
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


@dataclass
class _StepBeliefAccumulator:
    """Mutable per-step scratchpad aggregating vehicle posteriors across junction + corridor DBNs."""

    parents: dict[str, list[ParentBeliefMessage]]
    follow_best: dict[str, dict[str, tuple[bool, float, int]]]
    primary_junc: dict[str, str | None] = field(default_factory=dict)
    b_A: dict[str, np.ndarray] = field(default_factory=dict)
    b_T: dict[str, np.ndarray] = field(default_factory=dict)
    p_yield: dict[str, float] = field(default_factory=dict)
    junction_covered_follow: set[tuple[str, str]] = field(default_factory=set)
    in_any_junction: set[str] = field(default_factory=set)

    @classmethod
    def for_vehicles(cls, vids: Sequence[str]) -> _StepBeliefAccumulator:
        return cls(
            parents={vid: [] for vid in vids},
            follow_best={vid: {} for vid in vids},
        )


@dataclass(frozen=True)
class StepInferenceBundle:
    """Causal inference outputs from one control step (used by RL rollouts, MEU, and viz)."""

    contexts: dict[str, VehicleDBNContext]
    junction_results: dict[str, _JunctionResult]
    corridor_result: _JunctionResult | None


class EmergentDBNCoordinator:
    """Causal controller coupling `NeuralDBNUpdater`, `DBNWeavingPolicy`, and optional MEU."""

    def __init__(
        self,
        dbn_model: NeuralDBNUpdater | UnlearnedPriorDBN,
        policy_model: DBNWeavingPolicy,
        *,
        mode: CoordinatorMode = "pure",
        ablation: AblationMode = "none",
        ablation_seed: int = 0,
        r_comm_m: float = R_COMM_DEFAULT_M,
        meu_config: MEUConfig | None = None,
        deterministic: bool = True,
        record_snapshots: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        if mode not in VALID_COORDINATOR_MODES:
            raise ValueError(
                f"Unknown coordinator mode {mode!r}; expected one of {VALID_COORDINATOR_MODES}."
            )
        if ablation not in VALID_ABLATION_MODES:
            raise ValueError(
                f"Unknown ablation mode {ablation!r}; expected one of {VALID_ABLATION_MODES}."
            )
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
        self._junction_caches: dict[str, DBNBeliefCache] = {}
        self.snapshots: list[dict[str, Any]] = []
        self._recorded_mod_keys: set[tuple[str, str]] = set()
        self.upstream_mod_distances_m: list[float] = []

    def reset(self, network: RoadNetwork | None = None) -> None:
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
        return (
            float(np.mean(self.upstream_mod_distances_m))
            if self.upstream_mod_distances_m
            else 0.0
        )

    def _clear_active_caches(self) -> None:
        self.dbn_cache.prune(set())
        self._junction_caches.clear()
        self.corridor_cache.prune(set())

    def _collect_junction_neighborhoods(
        self,
        network: RoadNetwork,
        v2v_states: Mapping[str, VehicleV2VState],
        pedestrians_by_junction: Mapping[str, Sequence[PedestrianV2XState | PedestrianV2VState]]
        | None,
        pedestrian_v2x_states: Mapping[str, PedestrianV2XState] | None,
    ) -> tuple[
        dict[str, list[VehicleV2VState]],
        dict[str, list[PedestrianV2XState | PedestrianV2VState]],
        dict[str, str | None],
    ]:
        hoods: dict[str, list[VehicleV2VState]] = {
            j.junction_id: [] for j in network.conflict_junctions
        }
        veh_desired_primary: dict[str, str | None] = {}
        r_lim = self.r_comm_m + 1e-9

        for vid, st in v2v_states.items():
            if st.upcoming_junctions:
                veh_desired_primary[vid] = st.upcoming_junctions[0].junction_id
                seen_j: set[str] = set()
                for ref in st.upcoming_junctions:
                    jid = ref.junction_id
                    if jid in hoods and jid not in seen_j:
                        jxy = network.junctions[jid].xy
                        if math.hypot(float(st.x) - jxy[0], float(st.y) - jxy[1]) <= r_lim:
                            hoods[jid].append(st)
                            seen_j.add(jid)
            else:
                jid = st.current_junction
                veh_desired_primary[vid] = jid if (jid is not None and jid in hoods) else None
                if jid is not None and jid in hoods:
                    jxy = network.junctions[jid].xy
                    if math.hypot(float(st.x) - jxy[0], float(st.y) - jxy[1]) <= r_lim:
                        hoods[jid].append(st)
        for lst in hoods.values():
            lst.sort(key=lambda s: s.id)

        peds_by_junc: dict[str, list[PedestrianV2XState | PedestrianV2VState]] = {
            jid: [] for jid in hoods
        }
        if pedestrian_v2x_states:
            for ped in pedestrian_v2x_states.values():
                if ped.junction_id in peds_by_junc:
                    jxy = network.junctions[ped.junction_id].xy
                    if math.hypot(float(ped.x) - jxy[0], float(ped.y) - jxy[1]) <= r_lim:
                        peds_by_junc[ped.junction_id].append(ped)
        if pedestrians_by_junction:
            for jid, plist in pedestrians_by_junction.items():
                if jid in peds_by_junc:
                    peds_by_junc[jid].extend(plist)
        return hoods, peds_by_junc, veh_desired_primary

    def _run_junction_dbns(
        self,
        network: RoadNetwork,
        hoods: Mapping[str, Sequence[VehicleV2VState]],
        peds_by_junc: Mapping[str, Sequence[PedestrianV2XState | PedestrianV2VState]],
        wait_ages: Mapping[str, float],
        timestamp: float,
    ) -> dict[str, _JunctionResult]:
        junc_results: dict[str, _JunctionResult] = {}
        empty_cache = DBNBeliefCache()

        for jid in sorted(hoods.keys()):
            vehs_j, j_peds = hoods[jid], peds_by_junc[jid]
            if not vehs_j and not j_peds:
                cand_empty = extract_candidate_graph(
                    jid, (), network, pedestrians=(), r_comm_m=self.r_comm_m
                )
                junc_results[jid] = self.dbn_model.forward_junction(
                    cand_empty,
                    empty_cache,
                    timestamp=float(timestamp),
                    ablation=self.ablation,
                    ablation_seed=self.ablation_seed,
                    update_cache=False,
                )
                continue

            # Warm-start a vehicle's per-junction belief cache from its latest primary cache when
            # it first enters a downstream junction's communication radius.
            j_cache = self._junction_caches.setdefault(jid, DBNBeliefCache())
            for st_v in vehs_j:
                if st_v.id not in j_cache.prev_hidden and st_v.id in self.dbn_cache.prev_hidden:
                    j_cache.prev_hidden[st_v.id] = self.dbn_cache.prev_hidden[st_v.id]
                if st_v.id not in j_cache.prev_b_A and st_v.id in self.dbn_cache.prev_b_A:
                    j_cache.prev_b_A[st_v.id] = self.dbn_cache.prev_b_A[st_v.id]

            cand_j = extract_candidate_graph(
                jid,
                vehs_j,
                network,
                pedestrians=j_peds,
                r_comm_m=self.r_comm_m,
                waiting_age_by_vid=wait_ages,
            )
            junc_results[jid] = self.dbn_model.forward_junction(
                cand_j,
                j_cache,
                timestamp=float(timestamp),
                ablation=self.ablation,
                ablation_seed=self.ablation_seed,
                update_cache=True,
            )
        return junc_results

    def _merge_junction_outputs(
        self,
        junc_results: Mapping[str, _JunctionResult],
        veh_desired_primary: Mapping[str, str | None],
        v2v_states: Mapping[str, VehicleV2VState],
        network: RoadNetwork,
        acc: _StepBeliefAccumulator,
    ) -> None:
        seen_nonfollow: dict[str, set[tuple[str, int, str]]] = {vid: set() for vid in v2v_states}

        for jid in sorted(junc_results.keys()):
            state_j, post_j = junc_results[jid]
            g = state_j.graph
            if g.num_nodes == 0:
                continue
            b_a_np, b_t_np, py_np = _posteriors_to_numpy(post_j)
            j_cache = self._junction_caches.get(jid)

            for idx, vid in enumerate(g.node_ids):
                if vid not in v2v_states:
                    continue
                acc.in_any_junction.add(vid)
                if veh_desired_primary.get(vid) == jid or vid not in acc.b_A:
                    acc.primary_junc[vid] = jid
                    acc.b_A[vid] = b_a_np[idx].copy()
                    acc.b_T[vid] = b_t_np[idx].copy()
                    acc.p_yield[vid] = float(py_np[idx])
                    if j_cache is not None:
                        for attr in ("prev_hidden", "prev_b_A", "prev_b_T"):
                            src_d, dst_d = getattr(j_cache, attr), getattr(self.dbn_cache, attr)
                            if vid in src_d:
                                dst_d[vid] = src_d[vid]
                        self.dbn_cache.prev_junction[vid] = jid

            for e in range(g.num_edges):
                if int(g.edge_types[e]) == EDGE_TYPE_FOLLOW:
                    acc.junction_covered_follow.add(g.edge_keys[e])

            j_msgs = _extract_graph_parent_messages(
                state_j,
                post_j,
                v2v_states,
                network,
                ablation=self.ablation,
                ablation_seed=self.ablation_seed,
            )
            for vid, msgs in j_msgs.items():
                if vid not in acc.parents or not msgs:
                    continue
                is_primary = veh_desired_primary.get(vid) == jid
                p_list_v, seen_nf, foll_map = (
                    acc.parents[vid],
                    seen_nonfollow[vid],
                    acc.follow_best[vid],
                )
                for m in msgs:
                    if m.edge_type == EDGE_TYPE_FOLLOW:
                        # Deduplicate the same leader across overlapping junction neighborhoods,
                        # preferring the primary junction and then the highest omega.
                        prev = foll_map.get(m.parent_id)
                        if prev is None:
                            foll_map[m.parent_id] = (is_primary, float(m.omega), len(p_list_v))
                            p_list_v.append(m)
                        elif (is_primary and not prev[0]) or (
                            is_primary == prev[0] and float(m.omega) > prev[1]
                        ):
                            p_list_v[prev[2]] = m
                            foll_map[m.parent_id] = (is_primary, float(m.omega), prev[2])
                    else:
                        key_nf = (m.parent_id, int(m.edge_type), jid)
                        if key_nf not in seen_nf:
                            seen_nf.add(key_nf)
                            p_list_v.append(m)

    def _run_corridor_dbn(
        self,
        network: RoadNetwork,
        v2v_states: Mapping[str, VehicleV2VState],
        wait_ages: Mapping[str, float],
        timestamp: float,
        acc: _StepBeliefAccumulator,
    ) -> _JunctionResult | None:
        cand_corr = extract_corridor_follow_graph(
            v2v_states,
            acc.junction_covered_follow,
            acc.in_any_junction,
            network,
            r_comm_m=self.r_comm_m,
            waiting_age_by_vid=wait_ages,
        )
        if cand_corr.num_nodes == 0:
            return None

        state_c, post_c = self.dbn_model.forward_junction(
            cand_corr,
            self.corridor_cache,
            timestamp=float(timestamp),
            ablation=self.ablation,
            ablation_seed=self.ablation_seed + 997,
            update_cache=True,
        )
        b_a_c, b_t_c, py_c = _posteriors_to_numpy(post_c)
        for idx, vid in enumerate(state_c.graph.node_ids):
            if vid not in acc.b_A:
                acc.primary_junc[vid] = None
                acc.b_A[vid] = b_a_c[idx].copy()
                acc.b_T[vid] = b_t_c[idx].copy()
                acc.p_yield[vid] = float(py_c[idx])

        # Prefer junction posteriors for leaders that are already inside a junction neighborhood.
        c_msgs = _extract_graph_parent_messages(
            state_c,
            post_c,
            v2v_states,
            network,
            ablation=self.ablation,
            ablation_seed=self.ablation_seed + 997,
            override_b_A=acc.b_A if self.ablation != "shuffled_parents" else None,
            override_b_T=acc.b_T if self.ablation != "shuffled_parents" else None,
        )
        for vid, msgs in c_msgs.items():
            if vid in acc.parents and msgs:
                for m in msgs:
                    if not (m.edge_type == EDGE_TYPE_FOLLOW and m.parent_id in acc.follow_best[vid]):
                        acc.parents[vid].append(m)
        return state_c, post_c

    def _prune_caches(
        self,
        v2v_states: Mapping[str, VehicleV2VState],
        pedestrians_by_junction: Mapping[str, Sequence[PedestrianV2XState | PedestrianV2VState]]
        | None,
        pedestrian_v2x_states: Mapping[str, PedestrianV2XState] | None,
    ) -> None:
        active_veh_ids = set(v2v_states.keys())
        active_ped_ids = set(pedestrian_v2x_states.keys()) if pedestrian_v2x_states else set()
        if pedestrians_by_junction:
            for plist in pedestrians_by_junction.values():
                active_ped_ids.update(p.id for p in plist)
        active_dbn_ids = active_veh_ids | active_ped_ids
        self.dbn_cache.prune(active_dbn_ids)
        self.corridor_cache.prune(active_veh_ids)

        empty_jids: list[str] = []
        for jid_c, jc in self._junction_caches.items():
            jc.prune(active_dbn_ids)
            if not jc.prev_b_A and not jc.prev_hidden:
                empty_jids.append(jid_c)
        for jid_c in empty_jids:
            del self._junction_caches[jid_c]

    def _build_vehicle_contexts(
        self,
        network: RoadNetwork,
        v2v_states: Mapping[str, VehicleV2VState],
        timestamp: float,
        acc: _StepBeliefAccumulator,
    ) -> dict[str, VehicleDBNContext]:
        contexts: dict[str, VehicleDBNContext] = {}
        for vid in sorted(v2v_states.keys()):
            if vid not in acc.b_A or vid not in acc.b_T or vid not in acc.p_yield:
                msg = (
                    f"Invariant violation: active vehicle {vid!r} received no DBN posterior "
                    f"at t={timestamp:.3f}."
                )
                logger.error(msg)
                raise RuntimeError(msg)
            st = v2v_states[vid]
            if st.upcoming_movement_id is not None and st.upcoming_movement_id not in network.movements:
                raise ValueError(
                    f"Vehicle {vid!r} references unknown upcoming_movement_id "
                    f"{st.upcoming_movement_id!r}."
                )
            mov = (
                network.movements[st.upcoming_movement_id]
                if st.upcoming_movement_id is not None
                else None
            )
            ego_f = build_ego_feature_vector(
                st,
                mov,
                acc.b_A[vid],
                acc.b_T[vid],
                acc.p_yield[vid],
                network=network,
                r_comm_m=self.r_comm_m,
            )
            p_list = tuple(acc.parents[vid])
            if p_list:
                pf_arr = np.stack([m.feature_vec for m in p_list], axis=0)
                po_arr = np.asarray([m.omega for m in p_list], dtype=np.float32)
            else:
                pf_arr = np.zeros((0, PARENT_FEAT_DIM), dtype=np.float32)
                po_arr = np.zeros((0,), dtype=np.float32)
            contexts[vid] = VehicleDBNContext(
                veh_id=vid,
                state=st,
                junction_id=acc.primary_junc[vid],
                upcoming_movement=mov,
                ego_feat=ego_f,
                b_A_i=acc.b_A[vid],
                b_T_i=acc.b_T[vid],
                p_yield_i=acc.p_yield[vid],
                parents=p_list,
                parent_feats=pf_arr,
                parent_omegas=po_arr,
            )
        return contexts

    @torch.no_grad()
    def infer_contexts(
        self,
        network: RoadNetwork,
        v2v_states: Mapping[str, VehicleV2VState],
        timestamp: float,
        *,
        pedestrians_by_junction: Mapping[str, Sequence[PedestrianV2XState | PedestrianV2VState]]
        | None = None,
        pedestrian_v2x_states: Mapping[str, PedestrianV2XState] | None = None,
    ) -> StepInferenceBundle:
        """Run causal Neural DBN updates across all conflict junctions and the corridor graph."""
        if not v2v_states:
            self._clear_active_caches()
            return StepInferenceBundle(contexts={}, junction_results={}, corridor_result=None)

        wait_ages = self.dbn_cache.update_waiting_ages(v2v_states, float(timestamp))
        hoods, peds_by_junc, veh_desired_primary = self._collect_junction_neighborhoods(
            network, v2v_states, pedestrians_by_junction, pedestrian_v2x_states
        )
        junc_results = self._run_junction_dbns(network, hoods, peds_by_junc, wait_ages, timestamp)

        acc = _StepBeliefAccumulator.for_vehicles(tuple(v2v_states.keys()))
        self._merge_junction_outputs(junc_results, veh_desired_primary, v2v_states, network, acc)
        corridor_result = self._run_corridor_dbn(network, v2v_states, wait_ages, timestamp, acc)
        self._prune_caches(v2v_states, pedestrians_by_junction, pedestrian_v2x_states)
        contexts = self._build_vehicle_contexts(network, v2v_states, timestamp, acc)
        return StepInferenceBundle(
            contexts=contexts, junction_results=junc_results, corridor_result=corridor_result
        )

    def _update_upstream_anticipation(self, ctx: VehicleDBNContext, a_cmd: float) -> float | None:
        """Record first distance from junction where a vehicle brakes for an active DBN parent."""
        st, jid = ctx.state, ctx.junction_id
        if jid is None or not math.isfinite(st.dist_to_junction):
            return None
        d_stop = float(st.dist_to_junction)
        key = (ctx.veh_id, jid)
        if (
            d_stop <= 0.5
            or d_stop > self.r_comm_m
            or key in self._recorded_mod_keys
            or a_cmd >= -0.25
        ):
            return None
        max_omega = float(ctx.parent_omegas.max()) if ctx.parent_omegas.size > 0 else 0.0
        if max_omega < 0.20:
            return None
        # Exclude routine braking solely for an upcoming turn's curve speed limit.
        if st.turn_intent in ("L", "R") and ctx.upcoming_movement is not None:
            v_mov = movement_curve_speed_mps(ctx.upcoming_movement, st.v_max)
            a_brk = max(0.5, min(0.55 * abs(float(st.a_min)), 0.55 * 0.65 * GRAVITY_MPS2))
            if d_stop <= max(0.0, (float(st.v) ** 2 - v_mov ** 2) / (2.0 * a_brk)) + 2.5:
                return None
        self._recorded_mod_keys.add(key)
        self.upstream_mod_distances_m.append(d_stop)
        return d_stop

    def _record_step_snapshot(
        self,
        timestamp: float,
        ordered_vids: Sequence[str],
        bundle: StepInferenceBundle,
        pure_actions: Mapping[str, float],
        meu_results: Mapping[str, MEUResult],
        cmds: Mapping[str, float],
        step_mod: Mapping[str, float | None],
    ) -> None:
        junc_snaps = {
            jid: {
                "node_ids": list(st_j.graph.node_ids),
                "topological_order": [st_j.graph.node_ids[k] for k in po_j.topological_order],
                "edges": [
                    {
                        "src": st_j.graph.edge_keys[e][0],
                        "dst": st_j.graph.edge_keys[e][1],
                        "type": EDGE_TYPE_NAMES[int(st_j.graph.edge_types[e])],
                        "omega": round(float(po_j.edge_probs_used[e].item()), 5),
                        "p_overlap": round(float(po_j.p_overlap[e].item()), 5),
                    }
                    for e in range(st_j.graph.num_edges)
                ],
                "b_A": [
                    [round(float(x), 5) for x in row] for row in po_j.b_A.detach().cpu().tolist()
                ],
                "b_T": [
                    [round(float(x), 5) for x in row] for row in po_j.b_T.detach().cpu().tolist()
                ],
                "yield_prob": [round(float(x), 5) for x in po_j.p_yield.detach().cpu().tolist()],
            }
            for jid, (st_j, po_j) in bundle.junction_results.items()
            if st_j.graph.num_nodes > 0
        }
        veh_snaps = {
            vid: {
                "action_pure": round(pure_actions[vid], 5),
                "action_meu": (
                    round(meu_results[vid].a_star, 5)
                    if vid in meu_results
                    else round(pure_actions[vid], 5)
                ),
                "action_cmd": round(cmds[vid], 5),
                "yield_prob": round(float(bundle.contexts[vid].p_yield_i), 5),
                "dist_to_junction": (
                    round(float(bundle.contexts[vid].state.dist_to_junction), 3)
                    if math.isfinite(bundle.contexts[vid].state.dist_to_junction)
                    else None
                ),
                "v": round(float(bundle.contexts[vid].state.v), 4),
                "upstream_mod_distance_m": (
                    round(float(step_mod[vid]), 3) if step_mod[vid] is not None else None
                ),
            }
            for vid in ordered_vids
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

    @torch.no_grad()
    def act_from_states(
        self,
        network: RoadNetwork,
        v2v_states: Mapping[str, VehicleV2VState],
        timestamp: float,
        *,
        pedestrians_by_junction: Mapping[str, Sequence[PedestrianV2XState | PedestrianV2VState]]
        | None = None,
        pedestrian_v2x_states: Mapping[str, PedestrianV2XState] | None = None,
    ) -> dict[str, float]:
        """Compute causal acceleration commands from V2V/V2X states and static map geometry."""
        if not v2v_states:
            self._clear_active_caches()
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
        self.policy_model.eval()
        u_act, _, _, _ = self.policy_model.sample_action(
            pack_contexts_to_batch(ctx_list, device=self.device), deterministic=self.deterministic
        )
        u_np = u_act.detach().cpu().numpy()

        cmds: dict[str, float] = {}
        pure_actions: dict[str, float] = {}
        meu_results: dict[str, MEUResult] = {}
        step_mod: dict[str, float | None] = {}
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
            step_mod[vid] = self._update_upstream_anticipation(ctx, a_final)

        if self.record_snapshots:
            self._record_step_snapshot(
                timestamp, ordered_vids, bundle, pure_actions, meu_results, cmds, step_mod
            )
        return cmds

    def act(
        self,
        sim: TrafficSimulator,
        *,
        pedestrians_by_junction: Mapping[str, Sequence[PedestrianV2XState | PedestrianV2VState]]
        | None = None,
        pedestrian_v2x_states: Mapping[str, PedestrianV2XState] | None = None,
    ) -> dict[str, float]:
        network = self._network if self._network is not None else sim.network
        ped_v2x = (
            pedestrian_v2x_states
            if pedestrian_v2x_states is not None
            else sim.get_pedestrian_v2x_states()
        )
        return self.act_from_states(
            network,
            sim.get_v2v_states(),
            float(sim.t),
            pedestrians_by_junction=pedestrians_by_junction,
            pedestrian_v2x_states=ped_v2x if ped_v2x else None,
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
