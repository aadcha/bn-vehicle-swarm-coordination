"""Unbiased multi-topology rollout dataset generator & strictly retrospective target extractor.

Guarantees:
- I-R2: Strictly calls `validate_topology_and_seed_for_split()` on every episode, rejecting
  any `zero_shot_test` topology or seed with `ValueError`.
- Zero future leakage: `CandidateGraph` inputs are extracted strictly causally at time `t`
  from V2V broadcast states; ground-truth targets (`y_action`, `y_time_bin`, `y_yield`,
  `y_precedence`) are computed strictly offline AFTER rollout completion and NEVER appear in inputs.
- Diverse behavioral mix (`gap_weave`, `cautious_yield`, `noisy_modulate`) across densities
  `0.25..0.80 veh/s` and randomized O-D routes.
- Compact tensor persistence loadable with `torch.load(..., weights_only=True)` + SHA-256 manifest.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from nextgen.data.splits import (
    SPLIT_TOPOLOGIES,
    assert_split_disjoint,
    validate_topology_and_seed_for_split,
)
from nextgen.dbn.cpd import (
    ACTION_ACCEL,
    ACTION_BRAKE,
    ACTION_CRUISE,
    ACTION_YIELD,
    N_ACTION,
)
from nextgen.dbn.graph import (
    CandidateGraph,
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN,
    NODE_TYPE_VEHICLE,
    N_TIME_BINS,
    R_COMM_DEFAULT_M,
    TIME_BIN_EDGES_S,
    analytical_free_eta,
    compute_movement_free_eta_to_s,
    extract_candidate_graph,
    movement_conflict_ref_s,
    project_vehicle_to_junction,
)
from nextgen.env.demand import generate_random_demand
from nextgen.env.network import RoadNetwork
from nextgen.env.pedestrians import (
    PedMode,
    generate_pedestrian_demand,
    get_crosswalk_conflict_table,
)
from nextgen.env.simulator import TrafficSimulator, VehicleV2VState

BehaviorPolicyName = Literal[
    "gap_weave",
    "cautious_yield",
    "noisy_modulate",
    "neural_dbn_meu",
    "neural_dbn_pure",
]


# =============================================================================
# Causal Behavioral Rollout Policies (Self-Contained, Zero Future Leakage)
# =============================================================================


class _CausalRolloutPolicy:
    """Strictly causal kinematic rollout controller for generating diverse training traffic."""

    def __init__(
        self,
        network: RoadNetwork,
        policy_name: BehaviorPolicyName,
        seed: int,
    ) -> None:
        self.network = network
        self.policy_name: BehaviorPolicyName = policy_name
        self.rng = np.random.default_rng(int(seed) + 31337)
        self._veh_cruise_factor: dict[str, float] = {}
        self._veh_ou_noise: dict[str, float] = {}

        if policy_name == "gap_weave":
            self.idm_T = 1.0
            self.idm_s0 = 2.0
            self.idm_b = 2.5
            self.weave_buf_s = 0.35
            self.conflict_horizon_s = 5.0
            self.cautious_stop = False
        elif policy_name == "cautious_yield":
            self.idm_T = 1.4
            self.idm_s0 = 2.5
            self.idm_b = 2.2
            self.weave_buf_s = 0.85
            self.conflict_horizon_s = 6.0
            self.cautious_stop = True
        elif policy_name == "noisy_modulate":
            self.idm_T = 1.15
            self.idm_s0 = 2.2
            self.idm_b = 2.4
            self.weave_buf_s = 0.45
            self.conflict_horizon_s = 5.5
            self.cautious_stop = False
        else:
            raise ValueError(f"Unknown rollout policy {policy_name!r}.")

    def _cruise_factor(self, vid: str) -> float:
        cf = self._veh_cruise_factor.get(vid)
        if cf is None:
            if self.policy_name == "noisy_modulate":
                cf = float(self.rng.uniform(0.88, 1.00))
            elif self.policy_name == "cautious_yield":
                cf = float(self.rng.uniform(0.92, 1.00))
            else:
                cf = 1.0
            self._veh_cruise_factor[vid] = cf
        return cf

    def _ou_accel_noise(self, vid: str) -> float:
        if self.policy_name != "noisy_modulate":
            return 0.0
        prev = self._veh_ou_noise.get(vid, 0.0)
        nxt = 0.82 * prev + float(self.rng.normal(0.0, 0.28))
        nxt = max(-0.9, min(0.9, nxt))
        self._veh_ou_noise[vid] = nxt
        return nxt

    def __call__(self, sim: TrafficSimulator) -> dict[str, float]:
        states = sim.get_v2v_states()
        if not states:
            return {}

        # Group approaching/traversing vehicles by current junction for local causal negotiation
        by_junc: dict[str, list[VehicleV2VState]] = {}
        for st in states.values():
            if st.current_junction is not None and st.upcoming_movement_id is not None:
                if math.isfinite(st.dist_to_junction) and st.dist_to_junction <= 75.0:
                    by_junc.setdefault(st.current_junction, []).append(st)

        # Precompute per-junction conflict priority & smooth weaving commands
        conflict_accels: dict[str, float] = {}
        for jid, vehs in by_junc.items():
            if len(vehs) < 2:
                continue
            movs = [self.network.movements.get(st.upcoming_movement_id or "") for st in vehs]
            from_lanes = [m.from_lane_id if m is not None else st.current_lane_id for st, m in zip(vehs, movs)]

            for i, st_i in enumerate(vehs):
                mov_i = movs[i]
                if mov_i is None:
                    continue
                # Never halt inside the intersection box
                if st_i.in_junction and st_i.dist_to_junction < -2.0:
                    continue

                a_best = st_i.a_max
                for j, st_j in enumerate(vehs):
                    if i == j or from_lanes[i] == from_lanes[j]:
                        continue
                    mov_j = movs[j]
                    if mov_j is None:
                        continue
                    cz = self.network.conflict_between(mov_i.movement_id, mov_j.movement_id)
                    if cz is None:
                        continue

                    d_out_j = float(st_j.dist_to_junction) + float(cz.s_exit_b)
                    d_out_i = float(st_i.dist_to_junction) + float(cz.s_exit_a)
                    if d_out_j <= -0.2 or d_out_i <= -0.2:
                        continue

                    ti_i = compute_movement_free_eta_to_s(st_i, mov_i, cz.s_enter_a)
                    to_i = max(ti_i + 0.15, compute_movement_free_eta_to_s(st_i, mov_i, cz.s_exit_a))
                    ti_j = compute_movement_free_eta_to_s(st_j, mov_j, cz.s_enter_b)
                    to_j = max(ti_j + 0.15, compute_movement_free_eta_to_s(st_j, mov_j, cz.s_exit_b))

                    if ti_i > self.conflict_horizon_s and ti_j > self.conflict_horizon_s:
                        continue

                    # Causal pairwise priority score
                    in_bonus_i = 100.0 if (st_i.in_junction or st_i.dist_to_junction + cz.s_enter_a <= 0.5) else 0.0
                    in_bonus_j = 100.0 if (st_j.in_junction or st_j.dist_to_junction + cz.s_enter_b <= 0.5) else 0.0
                    turn_bonus_i = 0.20 if st_i.turn_intent == "S" else (0.05 if st_i.turn_intent == "R" else 0.0)
                    turn_bonus_j = 0.20 if st_j.turn_intent == "S" else (0.05 if st_j.turn_intent == "R" else 0.0)
                    score_i = in_bonus_i - ti_i + turn_bonus_i
                    score_j = in_bonus_j - ti_j + turn_bonus_j

                    j_has_priority = (score_j > score_i) or (abs(score_j - score_i) <= 1e-6 and st_j.id < st_i.id)
                    if not j_has_priority:
                        continue

                    # Check if conflict windows overlap with safety buffer
                    buf = self.weave_buf_s
                    if ti_i < to_j + buf and to_i > ti_j - buf:
                        d_conf_i = float(st_i.dist_to_junction) + float(cz.s_enter_a)
                        d_stop_i = float(st_i.dist_to_junction)
                        t_clear_j = max(0.35, to_j + buf)

                        if self.cautious_stop and d_stop_i > 0.5 and d_stop_i < 28.0:
                            # Cautious policy decelerates more firmly toward stop-line when j is close
                            d_safe = max(0.6, d_stop_i - 1.2)
                            a_stop = -(st_i.v * st_i.v) / (2.0 * d_safe)
                            v_des = min(st_i.v_max, max(0.0, d_stop_i / (t_clear_j + 0.5)))
                            a_mod = min((v_des - st_i.v) / 1.0, max(st_i.a_min, a_stop))
                        elif d_conf_i > 0.5:
                            v_des = min(st_i.v_max, max(0.0, (d_conf_i - 0.8) / t_clear_j))
                            tau_track = max(0.55, min(2.2, 0.45 * t_clear_j))
                            a_mod = (v_des - st_i.v) / tau_track
                            if d_conf_i < 8.0 and to_j > 0.35:
                                a_stop = -(st_i.v * st_i.v) / (2.0 * max(0.4, d_conf_i - 0.6))
                                a_mod = min(a_mod, a_stop)
                        else:
                            continue

                        if a_mod < a_best:
                            a_best = a_mod

                if a_best < st_i.a_max - 1e-6:
                    conflict_accels[st_i.id] = a_best

        # Optional causal crosswalk-pedestrian yielding when pedestrians are active in sim
        ped_v2x = sim.get_pedestrian_v2x_states()
        if ped_v2x:
            cw_table = get_crosswalk_conflict_table(self.network)
            peds_by_junc: dict[str, list[Any]] = {}
            for ped in ped_v2x.values():
                peds_by_junc.setdefault(ped.junction_id, []).append(ped)

            for vid, st in states.items():
                if st.current_junction is None or st.upcoming_movement_id is None:
                    continue
                j_peds = peds_by_junc.get(st.current_junction)
                if not j_peds or not math.isfinite(st.dist_to_junction) or st.dist_to_junction > 75.0:
                    continue
                mov = self.network.movements.get(st.upcoming_movement_id)
                if mov is None:
                    continue
                a_ped_best = conflict_accels.get(vid, st.a_max)
                for ped in j_peds:
                    cc = cw_table.conflict_between(mov.movement_id, ped.crosswalk_id)
                    if cc is None:
                        continue
                    if ped.direction == 1:
                        u_enter, u_exit = cc.u_enter_ped, cc.u_exit_ped
                    else:
                        u_enter = cc.crosswalk_len - cc.u_exit_ped
                        u_exit = cc.crosswalk_len - cc.u_enter_ped
                    u_enter_pad = max(0.0, u_enter - 0.5)
                    u_exit_pad = min(cc.crosswalk_len, u_exit + 0.5)
                    if ped.state == "crossing" and float(ped.u_along_crosswalk) >= u_exit_pad:
                        continue
                    d_phys_enter = float(st.dist_to_junction) + float(cc.s_enter_veh)
                    d_enter = d_phys_enter - 0.8
                    d_exit = float(st.dist_to_junction) + float(cc.s_exit_veh) + 0.8
                    if d_exit <= -0.25:
                        continue
                    if ped.state != "crossing" and (d_phys_enter <= 0.25 or (st.in_junction and cc.is_exit_crosswalk)):
                        continue

                    u_cur = max(0.0, float(ped.u_along_crosswalk))
                    v_w = max(0.8, float(ped.v_walk))
                    ti_p = float(ped.est_time_to_step_off_s) + (u_enter_pad - u_cur) / v_w
                    to_p = max(ti_p + 0.3, float(ped.est_time_to_step_off_s) + (u_exit_pad - u_cur) / v_w)

                    v_app = max(0.5, min(float(st.v_max), float(st.speed_limit)))
                    ti_v = (
                        analytical_free_eta(d_enter, st.v, v_app, st.a_max)
                        if cc.s_enter_veh - 0.8 <= 0.0
                        else compute_movement_free_eta_to_s(st, mov, min(mov.length_m, max(0.0, cc.s_enter_veh - 0.8)))
                    )
                    to_v = max(ti_v + 0.25, ti_v + (d_exit - d_enter) / max(1.5, st.v))
                    if ti_v < to_p + 0.65 and to_v > ti_p - 0.45 and d_enter > 0.2:
                        t_clear = max(0.45, to_p + 0.55)
                        v_des = min(st.v_max, max(0.0, (d_enter - 0.7) / t_clear))
                        tau_tr = max(0.55, min(2.0, 0.45 * t_clear))
                        a_mod = (v_des - st.v) / tau_tr
                        if d_enter < 14.0 and to_p > 0.25:
                            a_stop = -(st.v * st.v) / (2.0 * max(0.4, d_enter - 0.5))
                            a_mod = min(a_mod, a_stop)
                        if a_mod < a_ped_best:
                            a_ped_best = a_mod
                if a_ped_best < st.a_max - 1e-6:
                    conflict_accels[vid] = a_ped_best

        cmds: dict[str, float] = {}
        for vid, st in states.items():
            v0 = max(1.0, min(float(st.v_max), float(st.speed_limit)) * self._cruise_factor(vid))
            a_max = float(st.a_max)
            a_min = float(st.a_min)
            v = float(st.v)

            # Standard causal IDM longitudinal control
            a_free = a_max * (1.0 - (v / v0) ** 4)
            if st.leader_id is not None and math.isfinite(st.leader_gap_m) and st.leader_gap_m < 90.0:
                dv = v - float(st.leader_v)
                s_star = self.idm_s0 + max(
                    0.0, v * self.idm_T + (v * dv) / (2.0 * math.sqrt(max(0.1, a_max * self.idm_b)))
                )
                gap = max(0.25, float(st.leader_gap_m))
                a_idm = a_free - a_max * ((s_star / gap) ** 2)
            else:
                a_idm = a_free

            a_cmd = a_idm + self._ou_accel_noise(vid)
            if vid in conflict_accels:
                a_cmd = min(a_cmd, conflict_accels[vid])
            cmds[vid] = max(a_min, min(a_max, float(a_cmd)))
        return cmds


# =============================================================================
# Episode Sample Dataclasses & Retrospective Target Extractor
# =============================================================================


@dataclass(frozen=True)
class JunctionStepSample:
    """One strictly causal `CandidateGraph` paired with offline retrospective ground-truth targets."""

    step_idx: int
    timestamp: float
    cand: CandidateGraph

    # Strictly retrospective node targets [N] (NEVER included in `cand.node_feats`)
    y_action: np.ndarray            # int64 [N] in {0, 1, 2, 3}
    y_action_mask: np.ndarray       # bool [N]
    y_time_bin: np.ndarray          # int64 [N] in {0, ..., 6}
    y_time_mask: np.ndarray         # bool [N]
    y_yield: np.ndarray             # float32 [N] in {0.0, 1.0}
    y_yield_mask: np.ndarray        # bool [N]

    # Strictly retrospective pairwise targets [P] aligned with `cand.pair_u[p], cand.pair_v[p]`
    y_prec_u_before_v: np.ndarray   # float32 [P] (1.0 if u crossed conflict zone before v)
    y_prec_mask: np.ndarray         # bool [P] (True ONLY for CONFLICT pairs where both cross)
    y_edge_interact: np.ndarray     # float32 [P] (1.0 if pair genuinely interacted closely in time)
    y_edge_interact_mask: np.ndarray  # bool [P]

    def to_tensor_dict(self) -> dict[str, Any]:
        return {
            "step_idx": int(self.step_idx),
            "timestamp": float(self.timestamp),
            "cand": self.cand.to_tensor_dict(),
            "y_action": torch.from_numpy(self.y_action.copy()),
            "y_action_mask": torch.from_numpy(self.y_action_mask.copy()),
            "y_time_bin": torch.from_numpy(self.y_time_bin.copy()),
            "y_time_mask": torch.from_numpy(self.y_time_mask.copy()),
            "y_yield": torch.from_numpy(self.y_yield.copy()),
            "y_yield_mask": torch.from_numpy(self.y_yield_mask.copy()),
            "y_prec_u_before_v": torch.from_numpy(self.y_prec_u_before_v.copy()),
            "y_prec_mask": torch.from_numpy(self.y_prec_mask.copy()),
            "y_edge_interact": torch.from_numpy(self.y_edge_interact.copy()),
            "y_edge_interact_mask": torch.from_numpy(self.y_edge_interact_mask.copy()),
        }

    @classmethod
    def from_tensor_dict(cls, d: dict[str, Any]) -> JunctionStepSample:
        return cls(
            step_idx=int(d["step_idx"]),
            timestamp=float(d["timestamp"]),
            cand=CandidateGraph.from_tensor_dict(d["cand"]),
            y_action=d["y_action"].cpu().numpy().astype(np.int64, copy=False),
            y_action_mask=d["y_action_mask"].cpu().numpy().astype(bool, copy=False),
            y_time_bin=d["y_time_bin"].cpu().numpy().astype(np.int64, copy=False),
            y_time_mask=d["y_time_mask"].cpu().numpy().astype(bool, copy=False),
            y_yield=d["y_yield"].cpu().numpy().astype(np.float32, copy=False),
            y_yield_mask=d["y_yield_mask"].cpu().numpy().astype(bool, copy=False),
            y_prec_u_before_v=d["y_prec_u_before_v"].cpu().numpy().astype(np.float32, copy=False),
            y_prec_mask=d["y_prec_mask"].cpu().numpy().astype(bool, copy=False),
            y_edge_interact=d["y_edge_interact"].cpu().numpy().astype(np.float32, copy=False),
            y_edge_interact_mask=d["y_edge_interact_mask"].cpu().numpy().astype(bool, copy=False),
        )


@dataclass(frozen=True)
class EpisodeRecord:
    """Chronological sequence of multi-junction causal DBN samples for one rollout episode."""

    split: Literal["train", "val"]
    topology_name: str
    seed: int
    arrival_rate_veh_per_s: float
    policy_name: BehaviorPolicyName
    cohort_sha256: str
    dt_ctrl: float
    sim_metrics: dict[str, Any]
    # List of timesteps, each timestep is a tuple of JunctionStepSamples (sorted by junction_id)
    timesteps: tuple[tuple[JunctionStepSample, ...], ...]
    ped_rate_per_junction_s: float = 0.0
    ped_cohort_sha256: str = ""

    def to_tensor_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "topology_name": self.topology_name,
            "seed": int(self.seed),
            "arrival_rate_veh_per_s": float(self.arrival_rate_veh_per_s),
            "policy_name": self.policy_name,
            "cohort_sha256": self.cohort_sha256,
            "dt_ctrl": float(self.dt_ctrl),
            "ped_rate_per_junction_s": float(self.ped_rate_per_junction_s),
            "ped_cohort_sha256": str(self.ped_cohort_sha256),
            "sim_metrics": {
                k: (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer, int)) else v))
                for k, v in self.sim_metrics.items()
            },
            "timesteps": [[s.to_tensor_dict() for s in step_samples] for step_samples in self.timesteps],
        }

    @classmethod
    def from_tensor_dict(cls, d: dict[str, Any]) -> EpisodeRecord:
        return cls(
            split=d["split"],
            topology_name=str(d["topology_name"]),
            seed=int(d["seed"]),
            arrival_rate_veh_per_s=float(d["arrival_rate_veh_per_s"]),
            policy_name=d["policy_name"],
            cohort_sha256=str(d["cohort_sha256"]),
            dt_ctrl=float(d["dt_ctrl"]),
            sim_metrics=dict(d["sim_metrics"]),
            timesteps=tuple(
                tuple(JunctionStepSample.from_tensor_dict(s) for s in step_list)
                for step_list in d["timesteps"]
            ),
            ped_rate_per_junction_s=float(d.get("ped_rate_per_junction_s", 0.0)),
            ped_cohort_sha256=str(d.get("ped_cohort_sha256", "")),
        )


def _interpolate_crossing_time(
    records: Sequence[tuple[int, float, float]],  # (step_idx, t_k, s_in_mov)
    s_target: float,
) -> float | None:
    """Find exact continuous realized timestamp when `s_in_mov` first crosses `s_target`."""
    if not records:
        return None
    for idx, (_, t_cur, s_cur) in enumerate(records):
        if s_cur >= s_target:
            if idx == 0:
                return float(t_cur)
            _, t_prev, s_prev = records[idx - 1]
            ds = s_cur - s_prev
            if ds <= 1e-9:
                return float(t_cur)
            frac = max(0.0, min(1.0, (s_target - s_prev) / ds))
            return float(t_prev + frac * (t_cur - t_prev))
    return None


def generate_episode(
    *,
    split: Literal["train", "val"],
    topology_name: str,
    seed: int,
    arrival_rate_veh_per_s: float,
    policy_name: BehaviorPolicyName,
    duration_s: float = 45.0,
    max_time_s: float | None = None,
    dt_ctrl: float = 0.10,
    r_comm_m: float = R_COMM_DEFAULT_M,
    network_cache: dict[str, RoadNetwork] | None = None,
    ped_rate_per_junction_s: float = 0.0,
    ped_mode: PedMode = "lightless_curb_assertive",
    controller: Callable[[TrafficSimulator], Mapping[str, float]] | None = None,
) -> EpisodeRecord:
    """Simulate one unbiased causal rollout and extract strictly retrospective DBN targets.

    Supports both offline behavioral policies (`gap_weave`, `cautious_yield`, `noisy_modulate`)
    and on-policy closed-loop DBN rollouts (`neural_dbn_meu`, `neural_dbn_pure`), plus optional
    crosswalk pedestrians (`ped_rate_per_junction_s > 0.0`).
    Raises `ValueError` immediately if `(topology_name, seed, split)` violates I-R2.
    """
    spec = validate_topology_and_seed_for_split(topology_name, seed, split)

    if network_cache is not None and topology_name in network_cache:
        network = network_cache[topology_name]
    else:
        network = spec.build_network()
        if network_cache is not None:
            network_cache[topology_name] = network

    demand = generate_random_demand(
        network,
        seed=int(seed),
        duration_s=float(duration_s),
        arrival_rate_veh_per_s=float(arrival_rate_veh_per_s),
    )
    ped_rate = max(0.0, float(ped_rate_per_junction_s))
    ped_cohort = (
        generate_pedestrian_demand(
            network,
            seed=int(seed),
            duration_s=float(duration_s),
            arrival_rate_per_junction_s=ped_rate,
        )
        if ped_rate > 0.0
        else None
    )
    sim = TrafficSimulator(
        network,
        demand,
        dt_ctrl=float(dt_ctrl),
        dt_phys=0.02,
        signal_mode="none",
        r_comm_m=float(r_comm_m),
        pedestrian_cohort=ped_cohort,
        ped_mode=ped_mode,
    )

    if controller is not None:
        if hasattr(controller, "reset"):
            controller.reset(network)  # type: ignore[attr-defined]
        policy: Callable[[TrafficSimulator], Mapping[str, float]] = controller
    elif policy_name in ("gap_weave", "cautious_yield", "noisy_modulate"):
        policy = _CausalRolloutPolicy(network, policy_name, seed=int(seed))
    elif policy_name in ("neural_dbn_meu", "neural_dbn_pure"):
        from nextgen.policy.coordinator import EmergentDBNCoordinator, resolve_artifact_path
        from nextgen.policy.meu import MEUConfig
        from nextgen.train.train_dbn import load_trained_dbn
        from nextgen.train.train_policy import load_trained_policy

        dbn_m, _ = load_trained_dbn(
            resolve_artifact_path("outputs/nextgen/models/dbn_updater_stage3.pt"),
            resolve_artifact_path("outputs/nextgen/models/dbn_updater_stage3_meta.json"),
            verify_sha256=True,
            device="cpu",
        )
        pol_m, _ = load_trained_policy(
            resolve_artifact_path("outputs/nextgen/models/weaving_policy_stage4.pt"),
            resolve_artifact_path("outputs/nextgen/models/weaving_policy_stage4_meta.json"),
            verify_sha256=True,
            device="cpu",
        )
        coord_mode = "meu" if policy_name == "neural_dbn_meu" else "pure"
        coord = EmergentDBNCoordinator(
            dbn_m,
            pol_m,
            mode=coord_mode,
            ablation="none",
            r_comm_m=float(r_comm_m),
            meu_config=MEUConfig(lambda_coll=100.0, gamma_dev=0.08),
            deterministic=True,
            device="cpu",
        )
        coord.reset(network)
        policy = coord
    else:
        raise ValueError(f"Unknown rollout policy {policy_name!r}.")

    build_ped_graph_fn = None
    cw_table = None
    if ped_cohort is not None:
        from nextgen.policy.coordinator import _build_junction_candidate_graph_with_ped_v2x

        build_ped_graph_fn = _build_junction_candidate_graph_with_ped_v2x
        cw_table = get_crosswalk_conflict_table(network)

    horizon = float(max_time_s) if max_time_s is not None else (float(duration_s) + 25.0)

    # Pass 1: Strictly causal rollout recording ONLY causal CandidateGraphs + raw kinematics
    raw_steps: list[tuple[int, float, dict[str, CandidateGraph], dict[str, dict[str, VehicleV2VState]]]] = []
    # Per-vehicle full trajectory for offline retrospective target extraction:
    # vid -> list of (step_idx, t_k, v, a, v_free_cap, v_cap_ahead, upcoming_movement_id, dist_to_junction)
    veh_traj: dict[str, list[tuple[int, float, float, float, float, float, str | None, float]]] = {}
    # Per-(vid, mov_id) progression: list of (step_idx, t_k, s_in_mov = -dist_to_junction)
    mov_prog: dict[tuple[str, str], list[tuple[int, float, float]]] = {}
    # Per-pedestrian realized crosswalk crossing windows for retrospective EDGE_TYPE_PEDESTRIAN labels
    ped_cw_id: dict[str, str] = {}
    ped_cross_times: dict[str, list[float]] = {}
    ped_active_times: dict[str, list[float]] = {}

    step_idx = 0
    while not sim.is_done and sim.t < horizon - 1e-9:
        t_cur = float(sim.t)
        v2v = sim.get_v2v_states()
        ped_v2x = sim.get_pedestrian_v2x_states() if ped_cohort is not None else {}

        if ped_v2x:
            for pid, ped in ped_v2x.items():
                ped_cw_id[pid] = ped.crosswalk_id
                ped_active_times.setdefault(pid, []).append(t_cur)
                if ped.state == "crossing":
                    ped_cross_times.setdefault(pid, []).append(t_cur)

        if v2v:
            hoods = sim.get_intersection_neighborhoods(r_comm_m=r_comm_m, include_exiting=False, v2v_states=v2v)
            ped_by_junc: dict[str, list[Any]] = {}
            if ped_v2x:
                for ped in ped_v2x.values():
                    jid_p = ped.junction_id
                    if jid_p in hoods:
                        jxy = network.junctions[jid_p].xy
                        if math.hypot(float(ped.x) - jxy[0], float(ped.y) - jxy[1]) <= r_comm_m + 1e-9:
                            ped_by_junc.setdefault(jid_p, []).append(ped)

            step_cands: dict[str, CandidateGraph] = {}
            step_vmap: dict[str, dict[str, VehicleV2VState]] = {}
            for jid in sorted(hoods.keys()):
                vehs = hoods[jid]
                if not vehs:
                    continue
                j_peds = ped_by_junc.get(jid)
                if j_peds and build_ped_graph_fn is not None:
                    cand_j, _ = build_ped_graph_fn(jid, vehs, j_peds, network, r_comm_m=r_comm_m)
                else:
                    cand_j = extract_candidate_graph(jid, vehs, network, r_comm_m=r_comm_m)
                step_cands[jid] = cand_j
                # Project each vehicle onto `jid` so multi-junction labels align with `cand_j`
                step_vmap[jid] = {st.id: (project_vehicle_to_junction(st, jid) or st) for st in vehs}
            if step_cands:
                raw_steps.append((step_idx, t_cur, step_cands, step_vmap))

            for vid, st in v2v.items():
                av = sim._active[vid]
                v_free_cap = min(float(av.eval_v_cap(av.s)), float(st.v_max), float(st.speed_limit))
                # Minimum physical curve speed cap within the next 28m braking horizon
                s_la = min(av.route.total_length, av.s + 28.0)
                v_cap_ahead = min(
                    v_free_cap,
                    float(av.eval_v_cap(min(av.route.total_length, av.s + 10.0))),
                    float(av.eval_v_cap(min(av.route.total_length, av.s + 20.0))),
                    float(av.eval_v_cap(s_la)),
                )
                veh_traj.setdefault(vid, []).append(
                    (
                        step_idx,
                        t_cur,
                        float(st.v),
                        float(st.a),
                        v_free_cap,
                        v_cap_ahead,
                        st.upcoming_movement_id,
                        float(st.dist_to_junction),
                    )
                )
                seen_movs: set[str] = set()
                if st.upcoming_movement_id is not None and math.isfinite(st.dist_to_junction):
                    seen_movs.add(st.upcoming_movement_id)
                    mov_prog.setdefault((vid, st.upcoming_movement_id), []).append(
                        (step_idx, t_cur, -float(st.dist_to_junction))
                    )
                for ref in st.upcoming_junctions:
                    if ref.movement_id not in seen_movs and math.isfinite(ref.dist_to_junction):
                        seen_movs.add(ref.movement_id)
                        mov_prog.setdefault((vid, ref.movement_id), []).append(
                            (step_idx, t_cur, -float(ref.dist_to_junction))
                        )

        cmds = policy(sim)
        sim.step(cmds)
        step_idx += 1

    sim_metrics = sim.episode_metrics()

    # Build O(1) lookup from (vid, step_idx) -> index inside veh_traj[vid]
    veh_step_pos: dict[tuple[str, int], int] = {}
    for vid, traj in veh_traj.items():
        for pos_i, row in enumerate(traj):
            veh_step_pos[(vid, row[0])] = pos_i

    # Cache static movement ref_s and realized crossing times
    ref_s_cache: dict[str, float] = {}
    cross_time_cache: dict[tuple[str, str, float], float | None] = {}

    def _get_ref_s(mov_id: str) -> float:
        val = ref_s_cache.get(mov_id)
        if val is None:
            val = movement_conflict_ref_s(network, mov_id)
            ref_s_cache[mov_id] = val
        return val

    def _get_cross_time(vid: str, mov_id: str, s_target: float) -> float | None:
        key = (vid, mov_id, round(float(s_target), 3))
        if key in cross_time_cache:
            return cross_time_cache[key]
        recs = mov_prog.get((vid, mov_id))
        t_c = _interpolate_crossing_time(recs, float(s_target)) if recs else None
        cross_time_cache[key] = t_c
        return t_c

    # Pass 2: Offline strictly retrospective target extraction
    action_horizon_steps = max(1, int(round(1.0 / dt_ctrl)))  # 1.0 s lookahead for realized action
    min_action_steps = max(1, int(round(0.3 / dt_ctrl)))

    episode_timesteps: list[tuple[JunctionStepSample, ...]] = []

    for s_idx, t_cur, step_cands, step_vmap in raw_steps:
        j_samples: list[JunctionStepSample] = []
        for jid in sorted(step_cands.keys()):
            cand = step_cands[jid]
            vmap = step_vmap[jid]
            n = cand.num_nodes
            p = cand.num_pairs

            y_action = np.full((n,), ACTION_CRUISE, dtype=np.int64)
            y_action_mask = np.zeros((n,), dtype=bool)
            y_time_bin = np.full((n,), 2, dtype=np.int64)  # 0.0 s center bin default
            y_time_mask = np.zeros((n,), dtype=bool)
            y_yield = np.zeros((n,), dtype=np.float32)
            y_yield_mask = np.zeros((n,), dtype=bool)

            for i, vid in enumerate(cand.node_ids):
                if int(cand.node_types[i]) != NODE_TYPE_VEHICLE:
                    continue
                traj = veh_traj.get(vid)
                pos = veh_step_pos.get((vid, s_idx))
                st = vmap.get(vid)
                if traj is None or pos is None or st is None:
                    continue

                # 1. Retrospective y_action over next 1.0 s
                end_pos = min(len(traj) - 1, pos + action_horizon_steps)
                if end_pos - pos >= min_action_steps:
                    dt_win = traj[end_pos][1] - traj[pos][1]
                    if dt_win > 0.15:
                        dv_dt = (traj[end_pos][2] - traj[pos][2]) / dt_win
                        a_min_win = min(traj[k][3] for k in range(pos, end_pos + 1))
                        v_ratio_min = min(
                            traj[k][2] / max(traj[k][4], 1.0) for k in range(pos, end_pos + 1)
                        )
                        if dv_dt <= -1.4 or a_min_win <= -2.4:
                            y_action[i] = ACTION_BRAKE
                        elif dv_dt <= -0.30 or (v_ratio_min < 0.85 and dv_dt < 0.25):
                            y_action[i] = ACTION_YIELD
                        elif dv_dt >= 0.35:
                            y_action[i] = ACTION_ACCEL
                        else:
                            y_action[i] = ACTION_CRUISE
                        y_action_mask[i] = True

                # 2. Retrospective y_time_bin & y_yield prior to conflict entry
                mov_id = st.upcoming_movement_id
                if mov_id is not None and math.isfinite(st.dist_to_junction):
                    s_ref = _get_ref_s(mov_id)
                    s_in_mov_now = -float(st.dist_to_junction)
                    if s_in_mov_now < s_ref - 0.1:
                        t_real = _get_cross_time(vid, mov_id, s_ref)
                        if t_real is not None and t_real >= t_cur - 0.05:
                            eta_free = float(cand.free_conflict_eta[i])
                            delta_t = (t_real - t_cur) - eta_free
                            bin_idx = int(np.searchsorted(TIME_BIN_EDGES_S, delta_t))
                            y_time_bin[i] = max(0, min(N_TIME_BINS - 1, bin_idx))
                            y_time_mask[i] = True

                            # Yield indicator prior to conflict: genuine traffic-induced slow/brake
                            # prior to entering junction (excludes solo curve-apex jerk overshoot)
                            t_end_y = min(t_real, t_cur + 8.0)
                            yielded = delta_t > 0.50
                            if not yielded:
                                for k in range(pos, len(traj)):
                                    _, tk, vk, ak, vf_k, v_ahead_k, _, dj_k = traj[k]
                                    if tk > t_end_y + 1e-6:
                                        break
                                    if dj_k <= 0.5:
                                        # Inside junction turn apex: only count true stopping/yielding
                                        if vk < 0.65 * max(vf_k, 1.0) and ak < 0.3:
                                            yielded = True
                                            break
                                        continue
                                    low_speed_yield = (vk < 0.85 * max(vf_k, 1.0)) and (ak < 0.45)
                                    non_curve_brake = (ak < -1.0) and (vk <= v_ahead_k + 0.35)
                                    if low_speed_yield or non_curve_brake:
                                        yielded = True
                                        break
                            y_yield[i] = 1.0 if yielded else 0.0
                            y_yield_mask[i] = True

            # 3. Retrospective pairwise crossing precedence & interaction targets
            y_prec = np.zeros((p,), dtype=np.float32)
            y_prec_mask = np.zeros((p,), dtype=bool)
            y_inter = np.zeros((p,), dtype=np.float32)
            y_inter_mask = np.zeros((p,), dtype=bool)

            for e in range(p):
                u = int(cand.pair_u[e])
                v = int(cand.pair_v[e])
                etype = int(cand.pair_edge_type[e])
                uid = cand.node_ids[u]
                vid_v = cand.node_ids[v]
                stu = vmap.get(uid)
                stv = vmap.get(vid_v)

                if etype == EDGE_TYPE_PEDESTRIAN:
                    if stv is None or cw_table is None:
                        continue
                    mv = stv.upcoming_movement_id
                    cw_id = ped_cw_id.get(uid)
                    if mv is None or cw_id is None:
                        continue
                    cc = cw_table.conflict_between(mv, cw_id)
                    if cc is None:
                        continue
                    tv = _get_cross_time(vid_v, mv, float(cc.s_enter_veh))
                    p_ts = ped_cross_times.get(uid) or ped_active_times.get(uid)
                    if tv is not None and p_ts:
                        t_p0 = p_ts[0]
                        t_p1 = p_ts[-1]
                        if max(tv, t_p1) >= t_cur - 0.1:
                            gap_s = max(0.0, t_p0 - tv, tv - t_p1)
                            y_inter[e] = 1.0 if gap_s <= 3.5 else 0.0
                            y_inter_mask[e] = True
                    continue

                if stu is None or stv is None:
                    continue

                if etype == EDGE_TYPE_CONFLICT:
                    mu = stu.upcoming_movement_id
                    mv = stv.upcoming_movement_id
                    if mu is None or mv is None:
                        continue
                    cz = network.conflict_between(mu, mv)
                    if cz is None:
                        continue
                    tu = _get_cross_time(uid, mu, cz.s_enter_a)
                    tv = _get_cross_time(vid_v, mv, cz.s_enter_b)
                    if tu is not None and tv is not None and max(tu, tv) >= t_cur - 0.1:
                        y_prec[e] = 1.0 if tu < tv else 0.0
                        y_prec_mask[e] = True
                        y_inter[e] = 1.0 if abs(tu - tv) <= 3.5 else 0.0
                        y_inter_mask[e] = True
                elif etype == EDGE_TYPE_FOLLOW:
                    # Physical leader u always precedes follower v; interaction holds if close headway
                    gap_t = float(cand.tau_in_v[e] - cand.tau_out_u[e])
                    y_inter[e] = 1.0 if gap_t <= 2.5 else 0.0
                    y_inter_mask[e] = True

            j_samples.append(
                JunctionStepSample(
                    step_idx=s_idx,
                    timestamp=t_cur,
                    cand=cand,
                    y_action=y_action,
                    y_action_mask=y_action_mask,
                    y_time_bin=y_time_bin,
                    y_time_mask=y_time_mask,
                    y_yield=y_yield,
                    y_yield_mask=y_yield_mask,
                    y_prec_u_before_v=y_prec,
                    y_prec_mask=y_prec_mask,
                    y_edge_interact=y_inter,
                    y_edge_interact_mask=y_inter_mask,
                )
            )

        if j_samples:
            episode_timesteps.append(tuple(j_samples))

    return EpisodeRecord(
        split=split,
        topology_name=topology_name,
        seed=int(seed),
        arrival_rate_veh_per_s=float(arrival_rate_veh_per_s),
        policy_name=policy_name,
        cohort_sha256=demand.cohort_sha256,
        dt_ctrl=float(dt_ctrl),
        sim_metrics=sim_metrics,
        timesteps=tuple(episode_timesteps),
        ped_rate_per_junction_s=ped_rate,
        ped_cohort_sha256=ped_cohort.ped_cohort_sha256 if ped_cohort is not None else "",
    )


# =============================================================================
# Dataset Split Generation, Serialization & SHA-256 Verification
# =============================================================================


def file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize_episodes(episodes: Sequence[EpisodeRecord]) -> dict[str, Any]:
    """Compute dataset statistics (counts, class balances, conflict counts) for manifest logging."""
    n_timesteps = 0
    n_junc_steps = 0
    n_nodes = 0
    n_pairs = 0
    action_counts = np.zeros((N_ACTION,), dtype=np.int64)
    time_counts = np.zeros((N_TIME_BINS,), dtype=np.int64)
    yield_pos = 0
    yield_tot = 0
    prec_tot = 0
    prec_pos = 0

    for ep in episodes:
        n_timesteps += len(ep.timesteps)
        for step_samples in ep.timesteps:
            for s in step_samples:
                n_junc_steps += 1
                n_nodes += s.cand.num_nodes
                n_pairs += s.cand.num_pairs
                if s.y_action_mask.any():
                    vals, cnts = np.unique(s.y_action[s.y_action_mask], return_counts=True)
                    for v, c in zip(vals, cnts):
                        action_counts[int(v)] += int(c)
                if s.y_time_mask.any():
                    vals, cnts = np.unique(s.y_time_bin[s.y_time_mask], return_counts=True)
                    for v, c in zip(vals, cnts):
                        time_counts[int(v)] += int(c)
                if s.y_yield_mask.any():
                    ym = s.y_yield[s.y_yield_mask]
                    yield_tot += int(ym.size)
                    yield_pos += int((ym > 0.5).sum())
                if s.y_prec_mask.any():
                    pm = s.y_prec_u_before_v[s.y_prec_mask]
                    prec_tot += int(pm.size)
                    prec_pos += int((pm > 0.5).sum())

    return {
        "num_episodes": len(episodes),
        "num_timesteps": n_timesteps,
        "num_junction_steps": n_junc_steps,
        "num_node_samples": n_nodes,
        "num_pair_samples": n_pairs,
        "action_counts": action_counts.tolist(),
        "time_bin_counts": time_counts.tolist(),
        "yield_total": yield_tot,
        "yield_positive_rate": round(yield_pos / max(1, yield_tot), 4),
        "precedence_total": prec_tot,
        "precedence_balance": round(prec_pos / max(1, prec_tot), 4),
    }


def save_episode_dataset(episodes: Sequence[EpisodeRecord], path: str | Path) -> str:
    """Save episode dataset as pure tensors/primitives (`weights_only=True` safe) and return SHA-256."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"episodes": [ep.to_tensor_dict() for ep in episodes]}
    torch.save(payload, out_path)
    return file_sha256(out_path)


def load_episode_dataset(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> list[EpisodeRecord]:
    """Load episode dataset safely with `torch.load(..., weights_only=True)` + optional SHA-256 check."""
    in_path = Path(path)
    if expected_sha256 is not None:
        actual = file_sha256(in_path)
        if actual != expected_sha256:
            raise ValueError(
                f"Dataset SHA-256 mismatch for {in_path}: expected {expected_sha256}, got {actual}."
            )
    payload = torch.load(in_path, map_location="cpu", weights_only=True)
    return [EpisodeRecord.from_tensor_dict(ep_d) for ep_d in payload["episodes"]]


def generate_train_val_datasets(
    output_dir: str | Path = "outputs/nextgen/datasets",
    *,
    train_episodes_per_topology: int = 8,
    val_episodes_per_topology: int = 4,
    duration_s: float = 40.0,
    max_time_s: float = 65.0,
) -> dict[str, Any]:
    """Generate unbiased, diverse TRAIN and VAL datasets strictly honoring I-R2 split disjointness.

    Sweeps densities across `[0.25, 0.80] veh/s` and rotates through all three behavioral
    rollout policies (`gap_weave`, `cautious_yield`, `noisy_modulate`).
    Saves `train_episodes.pt`, `val_episodes.pt`, and `manifest.json` with SHA-256 hashes.
    """
    assert_split_disjoint()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    policies: tuple[BehaviorPolicyName, ...] = ("gap_weave", "cautious_yield", "noisy_modulate")
    densities_grid: tuple[float, ...] = (0.30, 0.45, 0.60, 0.75, 0.35, 0.55, 0.70, 0.80, 0.25, 0.50, 0.65, 0.78)
    net_cache: dict[str, RoadNetwork] = {}

    manifest: dict[str, Any] = {
        "splits_disjoint_verified": True,
        "duration_s": float(duration_s),
        "max_time_s": float(max_time_s),
        "splits": {},
    }

    for split_name, ep_per_topo in (("train", train_episodes_per_topology), ("val", val_episodes_per_topology)):
        specs = SPLIT_TOPOLOGIES[split_name]
        episodes: list[EpisodeRecord] = []
        ep_meta: list[dict[str, Any]] = []
        seed_cursor = specs[0].seed_min

        for t_idx, spec in enumerate(specs):
            stride = max(ep_per_topo, (spec.seed_max - spec.seed_min + 1) // max(1, len(specs)))
            for k in range(ep_per_topo):
                seed = spec.seed_min + t_idx * stride + k
                rate = densities_grid[(t_idx * ep_per_topo + k) % len(densities_grid)]
                # Scale single-junction 1x1 gently within [0.25, 0.65] so it doesn't saturate fringe queues
                if spec.num_junctions == 1:
                    rate = min(rate, 0.65)
                pol = policies[(t_idx + k) % len(policies)]
                ep = generate_episode(
                    split=split_name,
                    topology_name=spec.name,
                    seed=seed,
                    arrival_rate_veh_per_s=rate,
                    policy_name=pol,
                    duration_s=duration_s,
                    max_time_s=max_time_s,
                    network_cache=net_cache,
                )
                episodes.append(ep)
                ep_meta.append(
                    {
                        "topology": spec.name,
                        "seed": seed,
                        "arrival_rate_veh_per_s": rate,
                        "policy": pol,
                        "cohort_sha256": ep.cohort_sha256,
                        "num_timesteps": len(ep.timesteps),
                        "collisions": ep.sim_metrics.get("collision_pairs", 0),
                        "completion_rate": round(float(ep.sim_metrics.get("completion_rate", 0.0)), 4),
                    }
                )

        pt_path = out_root / f"{split_name}_episodes.pt"
        sha = save_episode_dataset(episodes, pt_path)
        manifest["splits"][split_name] = {
            "file": str(pt_path),
            "sha256": sha,
            "summary": summarize_episodes(episodes),
            "episodes": ep_meta,
        }

    manifest_path = out_root / "manifest.json"
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    return manifest


__all__ = [
    "BehaviorPolicyName",
    "EpisodeRecord",
    "JunctionStepSample",
    "file_sha256",
    "generate_episode",
    "generate_train_val_datasets",
    "load_episode_dataset",
    "save_episode_dataset",
    "summarize_episodes",
]
