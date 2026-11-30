"""Causal multi-topology rollout generator and retrospective DBN target extractor.

Two-pass design:
1. Pass 1 rolls out the episode strictly causally using the exact same
   `extract_candidate_graph` seen at test time, recording per-step graphs and raw kinematics.
2. Pass 2 computes offline retrospective labels (action, arrival delay bin, yielding,
   precedence, and edge interaction) for both vehicle and pedestrian nodes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import logging
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from nextgen.data.splits import validate_topology_and_seed_for_split
from nextgen.dbn.cpd import (
    ACTION_ACCEL,
    ACTION_BRAKE,
    ACTION_CRUISE,
    ACTION_YIELD,
    DBNBeliefCache,
    N_ACTION,
)
from nextgen.dbn.graph import (
    CandidateGraph,
    DBN_GRAPH_SCHEMA_VERSION,
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN,
    NODE_TYPE_PEDESTRIAN,
    NODE_TYPE_VEHICLE,
    N_TIME_BINS,
    R_COMM_DEFAULT_M,
    TIME_BIN_EDGES_S,
    compute_movement_free_eta_to_s,
    extract_candidate_graph,
    get_extended_conflict_table,
    movement_conflict_ref_s,
    project_vehicle_to_junction,
)
from nextgen.env.demand import generate_random_demand
from nextgen.env.network import RoadNetwork
from nextgen.env.pedestrians import (
    CrosswalkConflictTable,
    PedMode,
    PedestrianV2XState,
    generate_pedestrian_demand,
    get_crosswalk_conflict_table,
)
from nextgen.env.simulator import TrafficSimulator, VehicleV2VState

logger = logging.getLogger(__name__)

BehaviorPolicyName = Literal[
    "gap_weave",
    "cautious_yield",
    "noisy_modulate",
    "neural_dbn_meu",
    "neural_dbn_pure",
]


@dataclass(frozen=True)
class _RolloutPreset:
    idm_T: float
    idm_s0: float
    idm_b: float
    weave_buf_s: float
    conflict_horizon_s: float
    cautious_stop: bool


_POLICY_PRESETS: dict[str, _RolloutPreset] = {
    "gap_weave": _RolloutPreset(
        idm_T=1.0,
        idm_s0=2.0,
        idm_b=2.5,
        weave_buf_s=0.35,
        conflict_horizon_s=5.0,
        cautious_stop=False,
    ),
    "cautious_yield": _RolloutPreset(
        idm_T=1.4,
        idm_s0=2.5,
        idm_b=2.2,
        weave_buf_s=0.85,
        conflict_horizon_s=6.0,
        cautious_stop=True,
    ),
    "noisy_modulate": _RolloutPreset(
        idm_T=1.15,
        idm_s0=2.2,
        idm_b=2.4,
        weave_buf_s=0.45,
        conflict_horizon_s=5.5,
        cautious_stop=False,
    ),
}


class _CausalRolloutPolicy:
    """Strictly causal behavioral rollout controller checking all upcoming junctions in R_comm."""

    def __init__(
        self,
        network: RoadNetwork,
        policy_name: BehaviorPolicyName,
        seed: int,
    ) -> None:
        preset = _POLICY_PRESETS.get(policy_name)
        if preset is None:
            raise ValueError(f"Unknown rollout policy {policy_name!r}.")
        self.network = network
        self.policy_name: BehaviorPolicyName = policy_name
        self.rng = np.random.default_rng(int(seed) + 31337)
        self._veh_cruise_factor: dict[str, float] = {}
        self._veh_ou_noise: dict[str, float] = {}
        self._ext_conflicts = get_extended_conflict_table(network)
        self.idm_T = preset.idm_T
        self.idm_s0 = preset.idm_s0
        self.idm_b = preset.idm_b
        self.weave_buf_s = preset.weave_buf_s
        self.conflict_horizon_s = preset.conflict_horizon_s
        self.cautious_stop = preset.cautious_stop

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
        nxt = max(-0.9, min(0.9, 0.82 * prev + float(self.rng.normal(0.0, 0.28))))
        self._veh_ou_noise[vid] = nxt
        return nxt

    def _group_vehicles_by_junction(
        self, states: Mapping[str, VehicleV2VState], r_comm: float
    ) -> dict[str, list[VehicleV2VState]]:
        # Check every upcoming junction within R_comm (not just current_junction)
        # so vehicles approaching short blocks react to downstream conflicts in time.
        by_junc: dict[str, list[VehicleV2VState]] = {}
        for st in states.values():
            if st.upcoming_junctions:
                seen_j: set[str] = set()
                for ref in st.upcoming_junctions:
                    if ref.junction_id in seen_j or not math.isfinite(ref.dist_to_junction):
                        continue
                    if float(ref.dist_to_junction) <= r_comm:
                        proj = project_vehicle_to_junction(st, ref.junction_id)
                        if proj is not None and proj.upcoming_movement_id is not None:
                            by_junc.setdefault(ref.junction_id, []).append(proj)
                            seen_j.add(ref.junction_id)
            elif st.current_junction is not None and st.upcoming_movement_id is not None:
                if math.isfinite(st.dist_to_junction) and float(st.dist_to_junction) <= r_comm:
                    by_junc.setdefault(st.current_junction, []).append(st)
        return by_junc

    def _compute_vehicle_conflict_accels(
        self, by_junc: Mapping[str, list[VehicleV2VState]]
    ) -> dict[str, float]:
        conflict_accels: dict[str, float] = {}
        for jid, vehs in by_junc.items():
            if len(vehs) < 2:
                continue
            movs = [
                self.network.movements[st.upcoming_movement_id]
                for st in vehs
                if st.upcoming_movement_id is not None
            ]
            if len(movs) != len(vehs):
                raise RuntimeError(f"Missing upcoming_movement_id in rollout junction {jid!r}.")
            from_lanes = [m.from_lane_id for m in movs]

            for i, st_i in enumerate(vehs):
                mov_i = movs[i]
                if st_i.in_junction and st_i.dist_to_junction < -2.0:
                    continue

                a_best = conflict_accels.get(st_i.id, float(st_i.a_max))
                for j, st_j in enumerate(vehs):
                    if i == j:
                        continue
                    mov_j = movs[j]
                    if mov_i.movement_id == mov_j.movement_id:
                        continue
                    # Same-lane followers upstream of the box are handled by IDM, not conflict yield.
                    if from_lanes[i] == from_lanes[j] and not (st_i.in_junction and st_j.in_junction):
                        continue
                    cz = self._ext_conflicts.get(
                        (mov_i.movement_id, mov_j.movement_id)
                    ) or self.network.conflict_between(mov_i.movement_id, mov_j.movement_id)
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

                    in_bonus_i = (
                        100.0 if (st_i.in_junction or st_i.dist_to_junction + cz.s_enter_a <= 0.5) else 0.0
                    )
                    in_bonus_j = (
                        100.0 if (st_j.in_junction or st_j.dist_to_junction + cz.s_enter_b <= 0.5) else 0.0
                    )
                    turn_bonus_i = (
                        0.20 if st_i.turn_intent == "S" else (0.05 if st_i.turn_intent == "R" else 0.0)
                    )
                    turn_bonus_j = (
                        0.20 if st_j.turn_intent == "S" else (0.05 if st_j.turn_intent == "R" else 0.0)
                    )
                    score_i = in_bonus_i - ti_i + turn_bonus_i
                    score_j = in_bonus_j - ti_j + turn_bonus_j

                    j_has_priority = (score_j > score_i) or (
                        abs(score_j - score_i) <= 1e-6 and st_j.id < st_i.id
                    )
                    if not j_has_priority:
                        continue

                    buf = self.weave_buf_s
                    if ti_i < to_j + buf and to_i > ti_j - buf:
                        d_conf_i = float(st_i.dist_to_junction) + float(cz.s_enter_a)
                        d_stop_i = float(st_i.dist_to_junction)
                        t_clear_j = max(0.35, to_j + buf)

                        if self.cautious_stop and 0.5 < d_stop_i < 28.0:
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

                if a_best < float(st_i.a_max) - 1e-6:
                    conflict_accels[st_i.id] = min(conflict_accels.get(st_i.id, a_best), a_best)
        return conflict_accels

    def _apply_pedestrian_yield_accels(
        self,
        by_junc: Mapping[str, list[VehicleV2VState]],
        ped_v2x: Mapping[str, PedestrianV2XState],
        conflict_accels: dict[str, float],
    ) -> None:
        cw_table = get_crosswalk_conflict_table(self.network)
        peds_by_junc: dict[str, list[PedestrianV2XState]] = {}
        for ped in ped_v2x.values():
            peds_by_junc.setdefault(ped.junction_id, []).append(ped)

        for jid, vehs in by_junc.items():
            j_peds = peds_by_junc.get(jid)
            if not j_peds:
                continue
            for st in vehs:
                if st.upcoming_movement_id is None:
                    continue
                mov = self.network.movements[st.upcoming_movement_id]
                a_ped_best = conflict_accels.get(st.id, float(st.a_max))
                for ped in j_peds:
                    cc = cw_table.conflict_between(mov.movement_id, ped.crosswalk_id)
                    if cc is None:
                        continue
                    if ped.direction == 1:
                        u_enter, u_exit = cc.u_enter_ped, cc.u_exit_ped
                    else:
                        u_enter = cc.crosswalk_len - cc.u_exit_ped
                        u_exit = cc.crosswalk_len - cc.u_enter_ped
                    if ped.state == "crossing" and float(ped.u_along_crosswalk) >= u_exit + 0.15:
                        continue
                    d_enter = float(st.dist_to_junction) + float(cc.s_enter_veh) - 0.5
                    d_exit = float(st.dist_to_junction) + float(cc.s_exit_veh) + 0.5
                    if d_exit <= -0.25:
                        continue
                    if ped.state != "crossing" and (
                        d_enter <= 0.25 or (st.in_junction and cc.is_exit_crosswalk)
                    ):
                        continue

                    u_cur = max(0.0, float(ped.u_along_crosswalk))
                    v_w = max(0.8, float(ped.v_walk))
                    ti_p = float(ped.est_time_to_step_off_s) + (u_enter - u_cur) / v_w
                    to_p = max(
                        ti_p + 0.3,
                        float(ped.est_time_to_step_off_s) + (u_exit - u_cur) / v_w,
                    )
                    ti_v = compute_movement_free_eta_to_s(st, mov, float(cc.s_enter_veh) - 0.5)
                    to_v = max(
                        ti_v + 0.25,
                        compute_movement_free_eta_to_s(st, mov, float(cc.s_exit_veh) + 0.5),
                    )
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
                if a_ped_best < float(st.a_max) - 1e-6:
                    conflict_accels[st.id] = min(
                        conflict_accels.get(st.id, a_ped_best), a_ped_best
                    )

    def _compute_idm_commands(
        self,
        states: Mapping[str, VehicleV2VState],
        conflict_accels: Mapping[str, float],
    ) -> dict[str, float]:
        cmds: dict[str, float] = {}
        for vid, st in states.items():
            v0 = max(1.0, min(float(st.v_max), float(st.speed_limit)) * self._cruise_factor(vid))
            a_max, a_min, v = float(st.a_max), float(st.a_min), float(st.v)
            a_free = a_max * (1.0 - (v / v0) ** 4)
            if (
                st.leader_id is not None
                and math.isfinite(st.leader_gap_m)
                and st.leader_gap_m < 90.0
            ):
                dv = v - float(st.leader_v)
                s_star = self.idm_s0 + max(
                    0.0,
                    v * self.idm_T + (v * dv) / (2.0 * math.sqrt(max(0.1, a_max * self.idm_b))),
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

    def __call__(self, sim: TrafficSimulator) -> dict[str, float]:
        states = sim.get_v2v_states()
        if not states:
            return {}
        by_junc = self._group_vehicles_by_junction(states, float(sim.r_comm_m))
        conflict_accels = self._compute_vehicle_conflict_accels(by_junc)
        ped_v2x = sim.get_pedestrian_v2x_states()
        if ped_v2x:
            self._apply_pedestrian_yield_accels(by_junc, ped_v2x, conflict_accels)
        return self._compute_idm_commands(states, conflict_accels)


@dataclass(frozen=True)
class JunctionStepSample:
    """One causal `CandidateGraph` paired with offline retrospective DBN targets."""

    step_idx: int
    timestamp: float
    cand: CandidateGraph

    y_action: np.ndarray              # int64 [N] in {0, 1, 2, 3}
    y_action_mask: np.ndarray         # bool [N]
    y_time_bin: np.ndarray            # int64 [N] in {0, ..., 6}
    y_time_mask: np.ndarray           # bool [N]
    y_yield: np.ndarray               # float32 [N] in {0.0, 1.0}
    y_yield_mask: np.ndarray          # bool [N]

    y_prec_u_before_v: np.ndarray     # float32 [P]
    y_prec_mask: np.ndarray           # bool [P]
    y_edge_interact: np.ndarray       # float32 [P]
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
    """Chronological sequence of multi-junction DBN samples for one rollout episode."""

    split: Literal["train", "val"]
    topology_name: str
    seed: int
    arrival_rate_veh_per_s: float
    policy_name: BehaviorPolicyName
    cohort_sha256: str
    dt_ctrl: float
    sim_metrics: dict[str, Any]
    timesteps: tuple[tuple[JunctionStepSample, ...], ...]
    ped_rate_per_junction_s: float = 0.0
    ped_cohort_sha256: str = ""

    def to_tensor_dict(self) -> dict[str, Any]:
        return {
            "schema_version": DBN_GRAPH_SCHEMA_VERSION,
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
                k: (
                    float(v)
                    if isinstance(v, (np.floating, float))
                    else (int(v) if isinstance(v, (np.integer, int)) else v)
                )
                for k, v in self.sim_metrics.items()
            },
            "timesteps": [
                [s.to_tensor_dict() for s in step_samples]
                for step_samples in self.timesteps
            ],
        }

    @classmethod
    def from_tensor_dict(cls, d: dict[str, Any]) -> EpisodeRecord:
        ver = d.get("schema_version")
        if ver != DBN_GRAPH_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible EpisodeRecord schema_version={ver!r}; "
                f"expected {DBN_GRAPH_SCHEMA_VERSION!r}."
            )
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
            ped_rate_per_junction_s=float(d["ped_rate_per_junction_s"]),
            ped_cohort_sha256=str(d["ped_cohort_sha256"]),
        )


@dataclass(slots=True)
class _VehTrajPoint:
    step_idx: int
    t: float
    v: float
    a: float
    v_free_cap: float
    v_cap_ahead: float
    primary_junc: str | None
    primary_mov_id: str | None
    dist_to_primary_junc: float
    state: VehicleV2VState


@dataclass(slots=True)
class _PedTrajPoint:
    step_idx: int
    t: float
    state: str
    u_along: float
    cw_len: float
    v_walk: float
    est_step_off: float


@dataclass
class _RolloutTrace:
    raw_steps: list[
        tuple[int, float, dict[str, CandidateGraph], dict[str, dict[str, VehicleV2VState]]]
    ]
    veh_traj: dict[str, list[_VehTrajPoint]]
    mov_prog: dict[tuple[str, str], list[tuple[int, float, float]]]
    ped_cw_id: dict[str, str]
    ped_dir: dict[str, int]
    ped_cw_len: dict[str, float]
    ped_traj: dict[str, list[_PedTrajPoint]]
    ped_cross_prog: dict[str, list[tuple[int, float, float]]]
    ped_first_cross_t: dict[str, float]
    ped_trip_step_off: dict[str, float]
    ped_trip_finish: dict[str, float]
    sim_metrics: dict[str, Any]


def _interpolate_crossing_time(
    records: Sequence[tuple[int, float, float]],  # (step_idx, t_k, s_or_u)
    target_val: float,
) -> float | None:
    """Linearly interpolate the continuous timestamp when `s_or_u` first crosses `target_val`."""
    if not records:
        return None
    for idx, (_, t_cur, val_cur) in enumerate(records):
        if val_cur >= target_val:
            if idx == 0:
                return float(t_cur)
            _, t_prev, val_prev = records[idx - 1]
            dv = val_cur - val_prev
            if dv <= 1e-9:
                return float(t_cur)
            frac = max(0.0, min(1.0, (target_val - val_prev) / dv))
            return float(t_prev + frac * (t_cur - t_prev))
    return None


def _run_causal_rollout(
    sim: TrafficSimulator,
    network: RoadNetwork,
    policy: Callable[[TrafficSimulator], Mapping[str, float]],
    *,
    horizon: float,
    r_comm_m: float,
) -> _RolloutTrace:
    """Pass 1: roll out strictly causally, saving CandidateGraphs and kinematics."""
    wait_cache = DBNBeliefCache()
    raw_steps: list[
        tuple[int, float, dict[str, CandidateGraph], dict[str, dict[str, VehicleV2VState]]]
    ] = []
    veh_traj: dict[str, list[_VehTrajPoint]] = {}
    mov_prog: dict[tuple[str, str], list[tuple[int, float, float]]] = {}

    ped_cw_id: dict[str, str] = {}
    ped_dir: dict[str, int] = {}
    ped_cw_len: dict[str, float] = {}
    ped_traj: dict[str, list[_PedTrajPoint]] = {}
    ped_cross_prog: dict[str, list[tuple[int, float, float]]] = {}
    ped_first_cross_t: dict[str, float] = {}

    has_peds = sim.pedestrian_cohort is not None
    step_idx = 0

    while not sim.is_done and sim.t < horizon - 1e-9:
        t_cur = float(sim.t)
        v2v = sim.get_v2v_states()
        ped_v2x = sim.get_pedestrian_v2x_states() if has_peds else {}

        for pid, ped in ped_v2x.items():
            ped_cw_id[pid] = ped.crosswalk_id
            ped_dir[pid] = int(ped.direction)
            ped_cw_len[pid] = float(ped.crosswalk_len)
            ped_traj.setdefault(pid, []).append(
                _PedTrajPoint(
                    step_idx=step_idx,
                    t=t_cur,
                    state=str(ped.state),
                    u_along=float(ped.u_along_crosswalk),
                    cw_len=float(ped.crosswalk_len),
                    v_walk=float(ped.v_walk),
                    est_step_off=float(ped.est_time_to_step_off_s),
                )
            )
            if ped.state == "crossing":
                ped_first_cross_t.setdefault(pid, t_cur)
                ped_cross_prog.setdefault(pid, []).append(
                    (step_idx, t_cur, float(ped.u_along_crosswalk))
                )

        if v2v:
            wait_ages = wait_cache.update_waiting_ages(v2v, t_cur)
            hoods = sim.get_intersection_neighborhoods(
                r_comm_m=r_comm_m, include_exiting=False, v2v_states=v2v
            )
            ped_by_junc: dict[str, list[PedestrianV2XState]] = {}
            for ped in ped_v2x.values():
                if ped.junction_id in hoods:
                    jxy = network.junctions[ped.junction_id].xy
                    if math.hypot(float(ped.x) - jxy[0], float(ped.y) - jxy[1]) <= r_comm_m + 1e-9:
                        ped_by_junc.setdefault(ped.junction_id, []).append(ped)

            step_cands: dict[str, CandidateGraph] = {}
            step_vmap: dict[str, dict[str, VehicleV2VState]] = {}
            for jid in sorted(hoods.keys()):
                vehs = hoods[jid]
                if not vehs:
                    continue
                step_cands[jid] = extract_candidate_graph(
                    jid,
                    vehs,
                    network,
                    pedestrians=ped_by_junc.get(jid, ()),
                    r_comm_m=r_comm_m,
                    waiting_age_by_vid=wait_ages,
                )
                vmap_j: dict[str, VehicleV2VState] = {}
                for st in vehs:
                    proj = project_vehicle_to_junction(st, jid)
                    if proj is None:
                        raise RuntimeError(
                            f"Vehicle {st.id!r} in neighborhood of {jid!r} failed projection."
                        )
                    vmap_j[st.id] = proj
                step_vmap[jid] = vmap_j

            if step_cands:
                raw_steps.append((step_idx, t_cur, step_cands, step_vmap))

            for vid, st in v2v.items():
                av = sim._active[vid]
                v_free_cap = min(float(av.eval_v_cap(av.s)), float(st.v_max), float(st.speed_limit))
                v_cap_ahead = min(
                    v_free_cap,
                    float(av.eval_v_cap(min(av.route.total_length, av.s + 10.0))),
                    float(av.eval_v_cap(min(av.route.total_length, av.s + 20.0))),
                    float(av.eval_v_cap(min(av.route.total_length, av.s + 28.0))),
                )
                veh_traj.setdefault(vid, []).append(
                    _VehTrajPoint(
                        step_idx=step_idx,
                        t=t_cur,
                        v=float(st.v),
                        a=float(st.a),
                        v_free_cap=v_free_cap,
                        v_cap_ahead=v_cap_ahead,
                        primary_junc=st.current_junction,
                        primary_mov_id=st.upcoming_movement_id,
                        dist_to_primary_junc=float(st.dist_to_junction),
                        state=st,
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
            wait_cache.prune(set(v2v.keys()))

        sim.step(policy(sim))
        step_idx += 1

    ped_trip_step_off: dict[str, float] = {}
    ped_trip_finish: dict[str, float] = {}
    if sim._ped_manager is not None:
        for rec in sim._ped_manager._completed:
            ped_trip_step_off[rec.ped_id] = float(rec.t_step_off)
            ped_trip_finish[rec.ped_id] = float(rec.t_finish)

    return _RolloutTrace(
        raw_steps=raw_steps,
        veh_traj=veh_traj,
        mov_prog=mov_prog,
        ped_cw_id=ped_cw_id,
        ped_dir=ped_dir,
        ped_cw_len=ped_cw_len,
        ped_traj=ped_traj,
        ped_cross_prog=ped_cross_prog,
        ped_first_cross_t=ped_first_cross_t,
        ped_trip_step_off=ped_trip_step_off,
        ped_trip_finish=ped_trip_finish,
        sim_metrics=sim.episode_metrics(),
    )


def _extract_retrospective_targets(
    trace: _RolloutTrace,
    network: RoadNetwork,
    *,
    dt_ctrl: float,
    cw_table: CrosswalkConflictTable | None,
) -> tuple[tuple[JunctionStepSample, ...], ...]:
    """Pass 2: extract retrospective action, delay-bin, yield, precedence, and edge targets."""
    ext_conflicts = get_extended_conflict_table(network)

    veh_step_pos = {
        (vid, pt.step_idx): pos_i
        for vid, traj in trace.veh_traj.items()
        for pos_i, pt in enumerate(traj)
    }
    ped_step_pos = {
        (pid, pt.step_idx): pos_i
        for pid, ptraj in trace.ped_traj.items()
        for pos_i, pt in enumerate(ptraj)
    }

    ped_mid_time: dict[str, float | None] = {}
    for pid, cw_len in trace.ped_cw_len.items():
        if pid in trace.ped_trip_step_off and pid in trace.ped_trip_finish:
            ped_mid_time[pid] = 0.5 * (trace.ped_trip_step_off[pid] + trace.ped_trip_finish[pid])
        else:
            prog = trace.ped_cross_prog.get(pid)
            ped_mid_time[pid] = _interpolate_crossing_time(prog, 0.5 * cw_len) if prog else None

    ref_s_cache: dict[str, float] = {}
    cross_time_cache: dict[tuple[str, str, float], float | None] = {}

    def get_ref_s(mov_id: str) -> float:
        val = ref_s_cache.get(mov_id)
        if val is None:
            val = movement_conflict_ref_s(network, mov_id)
            ref_s_cache[mov_id] = val
        return val

    def get_cross_time(vid: str, mov_id: str, s_target: float) -> float | None:
        key = (vid, mov_id, round(float(s_target), 3))
        if key in cross_time_cache:
            return cross_time_cache[key]
        recs = trace.mov_prog.get((vid, mov_id))
        t_c = _interpolate_crossing_time(recs, float(s_target)) if recs else None
        cross_time_cache[key] = t_c
        return t_c

    action_horizon_steps = max(1, int(round(1.0 / dt_ctrl)))
    min_action_steps = max(1, int(round(0.3 / dt_ctrl)))
    episode_timesteps: list[tuple[JunctionStepSample, ...]] = []

    for s_idx, t_cur, step_cands, step_vmap in trace.raw_steps:
        j_samples: list[JunctionStepSample] = []
        for jid in sorted(step_cands.keys()):
            cand = step_cands[jid]
            vmap = step_vmap[jid]
            n, p = cand.num_nodes, cand.num_pairs

            y_action = np.full((n,), ACTION_CRUISE, dtype=np.int64)
            y_action_mask = np.zeros((n,), dtype=bool)
            y_time_bin = np.full((n,), 2, dtype=np.int64)
            y_time_mask = np.zeros((n,), dtype=bool)
            y_yield = np.zeros((n,), dtype=np.float32)
            y_yield_mask = np.zeros((n,), dtype=bool)

            for i, nid in enumerate(cand.node_ids):
                ntype = int(cand.node_types[i])
                if ntype == NODE_TYPE_PEDESTRIAN:
                    _label_ped_node(
                        i,
                        nid,
                        s_idx,
                        t_cur,
                        trace,
                        ped_step_pos,
                        ped_mid_time,
                        y_action,
                        y_action_mask,
                        y_time_bin,
                        y_time_mask,
                    )
                    continue
                if ntype != NODE_TYPE_VEHICLE:
                    raise ValueError(f"Unknown node_type={ntype!r} for node {nid!r}.")

                _label_vehicle_node(
                    i,
                    nid,
                    jid,
                    s_idx,
                    t_cur,
                    cand,
                    vmap,
                    network,
                    trace.veh_traj,
                    veh_step_pos,
                    get_ref_s,
                    get_cross_time,
                    action_horizon_steps,
                    min_action_steps,
                    y_action,
                    y_action_mask,
                    y_time_bin,
                    y_time_mask,
                    y_yield,
                    y_yield_mask,
                )

            y_prec, y_prec_mask, y_inter, y_inter_mask = _label_candidate_pairs(
                cand,
                vmap,
                s_idx,
                t_cur,
                network,
                ext_conflicts,
                cw_table,
                trace,
                ped_step_pos,
                get_cross_time,
            )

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

    return tuple(episode_timesteps)


def _label_ped_node(
    idx: int,
    nid: str,
    s_idx: int,
    t_cur: float,
    trace: _RolloutTrace,
    ped_step_pos: Mapping[tuple[str, int], int],
    ped_mid_time: Mapping[str, float | None],
    y_action: np.ndarray,
    y_action_mask: np.ndarray,
    y_time_bin: np.ndarray,
    y_time_mask: np.ndarray,
) -> None:
    ptraj = trace.ped_traj.get(nid)
    ppos = ped_step_pos.get((nid, s_idx))
    if ptraj is None or ppos is None:
        raise RuntimeError(f"Pedestrian {nid!r} at step {s_idx} missing from ped_traj.")
    pt = ptraj[ppos]
    y_action[idx] = ACTION_CRUISE if pt.state == "crossing" else ACTION_YIELD
    y_action_mask[idx] = True

    u_mid = 0.5 * pt.cw_len
    u_cur = max(0.0, pt.u_along)
    v_walk_safe = max(0.5, pt.v_walk)
    t_mid = ped_mid_time.get(nid)
    if t_mid is not None and u_cur < u_mid and t_mid >= t_cur - 0.05:
        eta_nom = pt.est_step_off + (u_mid - u_cur) / v_walk_safe
        delta_t_ped = (t_mid - t_cur) - eta_nom
        bin_idx = int(np.searchsorted(TIME_BIN_EDGES_S, delta_t_ped))
        y_time_bin[idx] = max(0, min(N_TIME_BINS - 1, bin_idx))
        y_time_mask[idx] = True
    elif pt.state == "crossing":
        t_fin = trace.ped_trip_finish.get(nid)
        if t_fin is not None and t_fin >= t_cur - 0.05:
            eta_nom_fin = max(0.0, pt.cw_len - u_cur) / v_walk_safe
            delta_t_ped = (t_fin - t_cur) - eta_nom_fin
            bin_idx = int(np.searchsorted(TIME_BIN_EDGES_S, delta_t_ped))
            y_time_bin[idx] = max(0, min(N_TIME_BINS - 1, bin_idx))
            y_time_mask[idx] = True


def _label_vehicle_node(
    idx: int,
    nid: str,
    jid: str,
    s_idx: int,
    t_cur: float,
    cand: CandidateGraph,
    vmap: Mapping[str, VehicleV2VState],
    network: RoadNetwork,
    veh_traj: Mapping[str, list[_VehTrajPoint]],
    veh_step_pos: Mapping[tuple[str, int], int],
    get_ref_s: Callable[[str], float],
    get_cross_time: Callable[[str, str, float], float | None],
    action_horizon_steps: int,
    min_action_steps: int,
    y_action: np.ndarray,
    y_action_mask: np.ndarray,
    y_time_bin: np.ndarray,
    y_time_mask: np.ndarray,
    y_yield: np.ndarray,
    y_yield_mask: np.ndarray,
) -> None:
    traj = veh_traj.get(nid)
    pos = veh_step_pos.get((nid, s_idx))
    st = vmap.get(nid)
    if traj is None or pos is None or st is None:
        raise RuntimeError(f"Vehicle {nid!r} at step {s_idx} missing from veh_traj/vmap.")

    # Retrospective action class over the next ~1.0s window
    end_pos = min(len(traj) - 1, pos + action_horizon_steps)
    if end_pos - pos >= min_action_steps:
        dt_win = traj[end_pos].t - traj[pos].t
        if dt_win > 0.15:
            dv_dt = (traj[end_pos].v - traj[pos].v) / dt_win
            a_min_win = min(traj[k].a for k in range(pos, end_pos + 1))
            v_ratio_min = min(
                traj[k].v / max(traj[k].v_free_cap, 1.0) for k in range(pos, end_pos + 1)
            )
            if dv_dt <= -1.4 or a_min_win <= -2.4:
                y_action[idx] = ACTION_BRAKE
            elif dv_dt <= -0.30 or (v_ratio_min < 0.85 and dv_dt < 0.25):
                y_action[idx] = ACTION_YIELD
            elif dv_dt >= 0.35:
                y_action[idx] = ACTION_ACCEL
            else:
                y_action[idx] = ACTION_CRUISE
            y_action_mask[idx] = True

    # Condition delay/yield strictly on arriving at `jid`'s approach so slowing at an
    # upstream junction isn't misattributed as yielding at a downstream junction.
    mov_id = st.upcoming_movement_id
    if mov_id is None or not math.isfinite(st.dist_to_junction):
        return
    s_ref = get_ref_s(mov_id)
    if -float(st.dist_to_junction) >= s_ref - 0.1:
        return
    t_real = get_cross_time(nid, mov_id, s_ref)
    if t_real is None or t_real < t_cur - 0.05:
        return

    if traj[pos].primary_junc == jid:
        pos_start = pos
        t_start_j = t_cur
        eta_free_j = float(cand.free_conflict_eta[idx])
    else:
        pos_start = -1
        for k_arr in range(pos + 1, len(traj)):
            if traj[k_arr].primary_junc == jid:
                pos_start = k_arr
                break
        if pos_start < 0:
            return
        t_start_j = traj[pos_start].t
        if t_real < t_start_j - 0.05:
            return
        eta_free_j = compute_movement_free_eta_to_s(
            traj[pos_start].state, network.movements[mov_id], s_ref
        )

    delta_t = (t_real - t_start_j) - eta_free_j
    bin_idx = int(np.searchsorted(TIME_BIN_EDGES_S, delta_t))
    y_time_bin[idx] = max(0, min(N_TIME_BINS - 1, bin_idx))
    y_time_mask[idx] = True

    t_end_y = min(t_real, t_start_j + 8.0)
    yielded = delta_t > 0.50
    if not yielded:
        for k in range(pos_start, len(traj)):
            pt = traj[k]
            if pt.t > t_end_y + 1e-6:
                break
            if pt.primary_junc != jid:
                continue
            if pt.dist_to_primary_junc <= 0.5:
                if pt.v < 0.65 * max(pt.v_free_cap, 1.0) and pt.a < 0.3:
                    yielded = True
                    break
                continue
            low_speed_yield = (pt.v < 0.85 * max(pt.v_free_cap, 1.0)) and (pt.a < 0.45)
            non_curve_brake = (pt.a < -1.0) and (pt.v <= pt.v_cap_ahead + 0.35)
            if low_speed_yield or non_curve_brake:
                yielded = True
                break
    y_yield[idx] = 1.0 if yielded else 0.0
    y_yield_mask[idx] = True


def _label_candidate_pairs(
    cand: CandidateGraph,
    vmap: Mapping[str, VehicleV2VState],
    s_idx: int,
    t_cur: float,
    network: RoadNetwork,
    ext_conflicts: Mapping[tuple[str, str], Any],
    cw_table: CrosswalkConflictTable | None,
    trace: _RolloutTrace,
    ped_step_pos: Mapping[tuple[str, int], int],
    get_cross_time: Callable[[str, str, float], float | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = cand.num_pairs
    y_prec = np.zeros((p,), dtype=np.float32)
    y_prec_mask = np.zeros((p,), dtype=bool)
    y_inter = np.zeros((p,), dtype=np.float32)
    y_inter_mask = np.zeros((p,), dtype=bool)

    for e in range(p):
        u = int(cand.pair_u[e])
        v = int(cand.pair_v[e])
        etype = int(cand.pair_edge_type[e])
        uid, vid_v = cand.node_ids[u], cand.node_ids[v]
        stu, stv = vmap.get(uid), vmap.get(vid_v)

        if etype == EDGE_TYPE_PEDESTRIAN:
            if stv is None or cw_table is None:
                continue
            mv = stv.upcoming_movement_id
            cw_id = trace.ped_cw_id.get(uid)
            if mv is None or cw_id is None:
                continue
            cc = cw_table.conflict_between(mv, cw_id)
            if cc is None:
                continue
            tv = get_cross_time(vid_v, mv, float(cc.s_enter_veh))
            p_prog = trace.ped_cross_prog.get(uid)
            if tv is None or not p_prog:
                continue
            if trace.ped_dir[uid] == 1:
                u_lo, u_hi = cc.u_enter_ped, cc.u_exit_ped
            else:
                u_lo = cc.crosswalk_len - cc.u_exit_ped
                u_hi = cc.crosswalk_len - cc.u_enter_ped
            t_p_in = _interpolate_crossing_time(p_prog, u_lo)
            t_p_out = _interpolate_crossing_time(p_prog, u_hi)
            if t_p_in is None:
                t_p_in = p_prog[0][1]
            if t_p_out is None:
                t_p_out = trace.ped_trip_finish.get(uid, p_prog[-1][1])
            if max(tv, t_p_out) >= t_cur - 0.1:
                # If the car cleared before a curb pedestrian even stepped off, they didn't interact.
                ppos_e = ped_step_pos.get((uid, s_idx))
                ped_state_now = (
                    trace.ped_traj[uid][ppos_e].state
                    if (uid in trace.ped_traj and ppos_e is not None)
                    else "crossing"
                )
                t_step_off_p = trace.ped_trip_step_off.get(
                    uid, trace.ped_first_cross_t.get(uid, t_p_in)
                )
                if ped_state_now != "crossing" and tv < t_step_off_p - 0.25:
                    y_inter[e] = 0.0
                else:
                    gap_s = max(0.0, t_p_in - tv, tv - t_p_out)
                    y_inter[e] = 1.0 if gap_s <= 3.5 else 0.0
                y_inter_mask[e] = True
            continue

        if stu is None or stv is None:
            continue

        if etype == EDGE_TYPE_CONFLICT:
            mu, mv = stu.upcoming_movement_id, stv.upcoming_movement_id
            if mu is None or mv is None:
                continue
            cz = ext_conflicts.get((mu, mv)) or network.conflict_between(mu, mv)
            if cz is None:
                continue
            tu = get_cross_time(uid, mu, cz.s_enter_a)
            tv = get_cross_time(vid_v, mv, cz.s_enter_b)
            if tu is not None and tv is not None and max(tu, tv) >= t_cur - 0.1:
                y_prec[e] = 1.0 if tu < tv else 0.0
                y_prec_mask[e] = True
                y_inter[e] = 1.0 if abs(tu - tv) <= 3.5 else 0.0
                y_inter_mask[e] = True
        elif etype == EDGE_TYPE_FOLLOW:
            gap_t = float(cand.tau_in_v[e] - cand.tau_out_u[e])
            y_inter[e] = 1.0 if gap_t <= 2.5 else 0.0
            y_inter_mask[e] = True
        else:
            raise ValueError(f"Unknown candidate edge type {etype!r} in dataset extraction.")

    return y_prec, y_prec_mask, y_inter, y_inter_mask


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
    """Simulate one causal rollout and extract retrospective DBN training targets."""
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
    elif policy_name in _POLICY_PRESETS:
        policy = _CausalRolloutPolicy(network, policy_name, seed=int(seed))
    elif policy_name in ("neural_dbn_meu", "neural_dbn_pure"):
        raise ValueError(
            f"policy_name={policy_name!r} requires passing an explicit `controller` instance."
        )
    else:
        raise ValueError(f"Unknown rollout policy {policy_name!r}.")

    horizon = float(max_time_s) if max_time_s is not None else (float(duration_s) + 25.0)
    trace = _run_causal_rollout(
        sim, network, policy, horizon=horizon, r_comm_m=float(r_comm_m)
    )
    cw_table = get_crosswalk_conflict_table(network) if ped_cohort is not None else None
    timesteps = _extract_retrospective_targets(
        trace, network, dt_ctrl=float(dt_ctrl), cw_table=cw_table
    )

    return EpisodeRecord(
        split=split,
        topology_name=topology_name,
        seed=int(seed),
        arrival_rate_veh_per_s=float(arrival_rate_veh_per_s),
        policy_name=policy_name,
        cohort_sha256=demand.cohort_sha256,
        dt_ctrl=float(dt_ctrl),
        sim_metrics=trace.sim_metrics,
        timesteps=timesteps,
        ped_rate_per_junction_s=ped_rate,
        ped_cohort_sha256=ped_cohort.ped_cohort_sha256 if ped_cohort is not None else "",
    )


def file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize_episodes(episodes: Sequence[EpisodeRecord]) -> dict[str, Any]:
    """Compute dataset statistics (counts, class balances, conflict counts) for manifests."""
    n_timesteps = n_junc_steps = n_nodes = n_ped_nodes = n_ped_supervised_time = n_pairs = 0
    action_counts = np.zeros((N_ACTION,), dtype=np.int64)
    time_counts = np.zeros((N_TIME_BINS,), dtype=np.int64)
    yield_pos = yield_tot = prec_tot = prec_pos = 0

    for ep in episodes:
        n_timesteps += len(ep.timesteps)
        for step_samples in ep.timesteps:
            for s in step_samples:
                n_junc_steps += 1
                n_nodes += s.cand.num_nodes
                is_ped = s.cand.node_types == NODE_TYPE_PEDESTRIAN
                n_ped_nodes += int(is_ped.sum())
                n_ped_supervised_time += int((is_ped & s.y_time_mask).sum())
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
        "schema_version": DBN_GRAPH_SCHEMA_VERSION,
        "num_episodes": len(episodes),
        "num_timesteps": n_timesteps,
        "num_junction_steps": n_junc_steps,
        "num_node_samples": n_nodes,
        "num_ped_node_samples": n_ped_nodes,
        "num_ped_supervised_time": n_ped_supervised_time,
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
    payload = {
        "schema_version": DBN_GRAPH_SCHEMA_VERSION,
        "episodes": [ep.to_tensor_dict() for ep in episodes],
    }
    torch.save(payload, out_path)
    return file_sha256(out_path)


def load_episode_dataset(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> list[EpisodeRecord]:
    """Load episode dataset safely (`weights_only=True`) with strict schema and SHA-256 checks."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {in_path}")
    if expected_sha256 is not None:
        actual = file_sha256(in_path)
        if actual != expected_sha256:
            raise ValueError(
                f"Dataset SHA-256 mismatch for {in_path}: expected {expected_sha256}, got {actual}."
            )
    payload = torch.load(in_path, map_location="cpu", weights_only=True)
    ver = payload.get("schema_version")
    if ver != DBN_GRAPH_SCHEMA_VERSION:
        raise ValueError(
            f"Incompatible dataset schema_version={ver!r} in {in_path}; "
            f"expected {DBN_GRAPH_SCHEMA_VERSION!r}."
        )
    return [EpisodeRecord.from_tensor_dict(ep_d) for ep_d in payload["episodes"]]


__all__ = [
    "BehaviorPolicyName",
    "EpisodeRecord",
    "JunctionStepSample",
    "file_sha256",
    "generate_episode",
    "load_episode_dataset",
    "save_episode_dataset",
    "summarize_episodes",
]
