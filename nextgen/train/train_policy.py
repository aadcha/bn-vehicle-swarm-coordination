"""Unified v2.2 DBNWeavingPolicy trainer (Iterative On-Policy DAgger + Fixed MAPPO) & VAL evaluator.

Guarantees:
- Primary goal: standalone `neural_dbn_pure` (ZERO MEU shield!) achieves ~0 collisions, smooth curve
  entry (low `curve_auto_brake_steps`), comfortable clearances, and safe pedestrian yielding.
- Training-time-only DBN-grounded teacher for closed-loop `neural_dbn_pure` DAgger (3-4 rounds) with
  3x asymmetric under-braking loss (`a_tgt < -0.2`). NEVER deployed at runtime!
- Fixed closed-loop MAPPO (200-320 procedural episodes): once-per-pair DAG-causal collision credit,
  separate Actor/Critic optimizers, running value-target normalization, proper timeout bootstrapping
  `V(s_T)`, annealed `log_std`, `target_kl=0.04`, and minimal emergent reward.
- Strict I-R2 split isolation, zero silent fallbacks, portable repo-relative JSON paths, `weights_only=True`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from nextgen.data.dataset import file_sha256
from nextgen.data.splits import (
    TRAIN_TOPOLOGIES, VAL_TOPOLOGIES, assert_split_disjoint, validate_topology_and_seed_for_split,
)
from nextgen.dbn.cpd import AblationMode
from nextgen.dbn.graph import (
    CONFLICT_SUBTYPE_DIVERGING, CONFLICT_SUBTYPE_MERGING, EDGE_TYPE_CONFLICT, EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN, R_COMM_DEFAULT_M, compute_route_curve_lookahead,
)
from nextgen.dbn.neural_updater import NeuralDBNUpdater
from nextgen.env.demand import DemandCohort, generate_random_demand
from nextgen.env.geometry import jerk_stopping_distance, obb_signed_distance
from nextgen.env.network import RoadNetwork
from nextgen.env.pedestrians import PedMode, PedestrianV2XState, generate_pedestrian_demand
from nextgen.env.simulator import TrafficSimulator, VehicleV2VState
from nextgen.policy.coordinator import CoordinatorMode, EmergentDBNCoordinator, resolve_artifact_path
from nextgen.policy.meu import (
    MEUConfig, _BIN_HI, _BIN_LO, _BIN_WIDTH, _IDX_FOLLOW_CHK, _IDX_FOLLOW_END,
    _IDX_PROGRESS_1P5S, _ROLLOUT_DT, _ROLLOUT_T, _crossing_time_and_speed, _rollout_ego_candidates,
)
from nextgen.policy.weaving_policy import (
    DBNWeavingPolicy, EGO_FEAT_DIM, PARENT_FEAT_DIM, POLICY_SCHEMA_VERSION, PolicyBatch,
    VehicleDBNContext, accel_to_norm_action, norm_action_to_accel, pack_contexts_to_batch,
)
from nextgen.train.train_dbn import load_trained_dbn, to_portable_relpath

logger = logging.getLogger(__name__)


def make_split_episode(
    topology_name: str,
    seed: int,
    split: Literal["train", "val"],
    *,
    duration_s: float = 30.0,
    arrival_rate_veh_per_s: float = 0.65,
    ped_rate_per_junction_s: float = 0.0,
    ped_mode: PedMode = "lightless_curb_assertive",
    dt_ctrl: float = 0.10,
    dt_phys: float = 0.02,
    r_comm_m: float = R_COMM_DEFAULT_M,
    network_cache: dict[str, RoadNetwork] | None = None,
) -> tuple[RoadNetwork, DemandCohort, TrafficSimulator]:
    """Build a strictly I-R2 split-validated `(network, demand, simulator)` episode."""
    spec = validate_topology_and_seed_for_split(topology_name, int(seed), split)
    network = network_cache[topology_name] if (network_cache is not None and topology_name in network_cache) else spec.build_network()
    if network_cache is not None:
        network_cache[topology_name] = network

    demand = generate_random_demand(network, seed=int(seed), duration_s=float(duration_s), arrival_rate_veh_per_s=float(arrival_rate_veh_per_s))
    ped_rate = max(0.0, float(ped_rate_per_junction_s))
    ped_cohort = generate_pedestrian_demand(network, seed=int(seed), duration_s=float(duration_s), arrival_rate_per_junction_s=ped_rate) if ped_rate > 0.0 else None
    sim = TrafficSimulator(
        network, demand, dt_ctrl=float(dt_ctrl), dt_phys=float(dt_phys), signal_mode="none",
        r_comm_m=float(r_comm_m), pedestrian_cohort=ped_cohort, ped_mode=ped_mode,
    )
    return network, demand, sim


# =============================================================================
# Emergent Reward, Once-Per-Pair DAG-Causal Credit & Running Value Normalization
# =============================================================================


@dataclass(frozen=True)
class RewardConfig:
    veh_collision_penalty: float = 140.0
    ped_collision_penalty: float = 160.0
    clearance_threshold_m: float = 0.80
    clearance_weight: float = 1.20
    ped_clearance_threshold_m: float = 1.00
    ped_clearance_weight: float = 1.50
    delay_weight: float = 0.65
    effort_weight: float = 0.002
    jerk_weight: float = 0.005
    curve_overspeed_weight: float = 0.14
    j_max_mps3: float = 4.0


class _RunningMeanStd:
    """Welford online running mean/std tracker for MAPPO value-target normalization."""

    def __init__(self, eps: float = 1e-4) -> None:
        self.mean, self.var, self.count = 0.0, 1.0, float(eps)

    @property
    def std(self) -> float:
        return max(1.0, math.sqrt(max(self.var, 1e-6)))

    def update(self, values: np.ndarray) -> None:
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            return
        b_mean, b_var, b_cnt = float(arr.mean()), float(arr.var()), float(arr.size)
        delta, tot = b_mean - self.mean, self.count + b_cnt
        self.mean += delta * (b_cnt / tot)
        self.var = (self.var * self.count + b_var * b_cnt + (delta * delta) * self.count * b_cnt / tot) / tot
        self.count = tot


def _point_to_obb_signed_distance(
    px: float, py: float, radius: float, cx: float, cy: float, yaw: float, length: float, width: float
) -> float:
    dx, dy, c, s = px - cx, py - cy, math.cos(yaw), math.sin(yaw)
    lx, ly = dx * c + dy * s, -dx * s + dy * c
    qx, qy = max(0.0, abs(lx) - 0.5 * length), max(0.0, abs(ly) - 0.5 * width)
    return (math.hypot(qx, qy) if (qx > 0.0 or qy > 0.0) else max(abs(lx) - 0.5 * length, abs(ly) - 0.5 * width)) - radius


def _resolve_dag_causal_culprits(
    vi: str, vj: str, cur_parents_of: Mapping[str, set[str]], recent_parents: Mapping[tuple[str, str], float], t_now: float, lookback_s: float = 1.5
) -> tuple[str, ...]:
    """Assign collision/scrape credit strictly to yielding child `i` for directed edge `j -> i`."""
    ji, ij = vj in cur_parents_of.get(vi, ()), vi in cur_parents_of.get(vj, ())
    if ji != ij:
        return (vi,) if ji else (vj,)
    tj_i, ti_j = recent_parents.get((vj, vi), -1e9), recent_parents.get((vi, vj), -1e9)
    rec_ji, rec_ij = (t_now - tj_i) <= lookback_s, (t_now - ti_j) <= lookback_s
    if rec_ji != rec_ij:
        return (vi,) if rec_ji else (vj,)
    if rec_ji and rec_ij:
        return (vi,) if tj_i > ti_j else (vj,)
    return (vi, vj)


def _extract_new_collisions(
    step_collisions: Sequence[Any], ped_events_slice: Sequence[Any],
    penalized_veh: set[tuple[str, str]], penalized_ped: set[tuple[str, str]],
) -> tuple[list[tuple[str, str]], list[str]]:
    """Record ONLY the first substep each unique veh-veh or veh-ped pair enters collision."""
    new_v: list[tuple[str, str]] = []
    for ev in step_collisions:
        pair = (ev.veh_i, ev.veh_j) if ev.veh_i < ev.veh_j else (ev.veh_j, ev.veh_i)
        if pair not in penalized_veh:
            penalized_veh.add(pair)
            new_v.append(pair)
    new_p: list[str] = []
    for pe in ped_events_slice:
        pkey = (pe.veh_id, pe.ped_id)
        if pkey not in penalized_ped:
            penalized_ped.add(pkey)
            new_p.append(pe.veh_id)
    return new_v, new_p


def compute_step_emergent_rewards(
    prev_states: Mapping[str, VehicleV2VState],
    next_states: Mapping[str, VehicleV2VState],
    contexts: Mapping[str, VehicleDBNContext],
    cmds: Mapping[str, float],
    new_veh_coll_pairs: Sequence[tuple[str, str]],
    new_ped_coll_vids: Sequence[str],
    cur_parents_of: Mapping[str, set[str]],
    recent_parents: Mapping[tuple[str, str], float],
    t_now: float,
    dt_ctrl: float,
    *,
    next_ped_states: Mapping[str, PedestrianV2XState] | None = None,
    cfg: RewardConfig = RewardConfig(),
) -> dict[str, float]:
    """Compute clean emergent per-vehicle rewards with once-per-pair DAG-causal collision credit."""
    coll_pen: dict[str, float] = {}
    for vi, vj in new_veh_coll_pairs:
        culprits = _resolve_dag_causal_culprits(vi, vj, cur_parents_of, recent_parents, t_now)
        share = float(cfg.veh_collision_penalty) if len(culprits) == 1 else 0.65 * float(cfg.veh_collision_penalty)
        for c_vid in culprits:
            coll_pen[c_vid] = coll_pen.get(c_vid, 0.0) + share
    for vid_p in new_ped_coll_vids:
        coll_pen[vid_p] = coll_pen.get(vid_p, 0.0) + float(cfg.ped_collision_penalty)

    clear_pen: dict[str, float] = {}
    if cfg.clearance_weight > 0.0 and len(next_states) >= 2:
        nxt_list, thr = list(next_states.values()), float(cfg.clearance_threshold_m)
        for i in range(len(nxt_list) - 1):
            a = nxt_list[i]
            for j in range(i + 1, len(nxt_list)):
                b = nxt_list[j]
                if abs(a.x - b.x) > 8.0 or abs(a.y - b.y) > 8.0:
                    continue
                if math.hypot(a.x - b.x, a.y - b.y) > 0.5 * (math.hypot(a.L, a.W) + math.hypot(b.L, b.W)) + thr:
                    continue
                _, sd = obb_signed_distance((a.x, a.y), a.yaw, a.L, a.W, (b.x, b.y), b.yaw, b.L, b.W)
                if sd < thr:
                    pen = float(cfg.clearance_weight) * (((thr - max(0.0, sd)) / max(thr, 1e-3)) ** 2)
                    for c_vid in _resolve_dag_causal_culprits(a.id, b.id, cur_parents_of, recent_parents, t_now):
                        clear_pen[c_vid] = max(clear_pen.get(c_vid, 0.0), pen)

    if cfg.ped_clearance_weight > 0.0 and next_ped_states:
        p_thr = float(cfg.ped_clearance_threshold_m)
        for vid, st in next_states.items():
            for ped in next_ped_states.values():
                if ped.state != "crossing" or abs(st.x - ped.x) > 6.5 or abs(st.y - ped.y) > 6.5:
                    continue
                sd_p = _point_to_obb_signed_distance(ped.x, ped.y, ped.radius_m, st.x, st.y, st.yaw, st.L, st.W)
                if sd_p < p_thr:
                    pen = float(cfg.ped_clearance_weight) * (((p_thr - max(0.0, sd_p)) / max(p_thr, 1e-3)) ** 2)
                    clear_pen[vid] = max(clear_pen.get(vid, 0.0), pen)

    rewards: dict[str, float] = {}
    max_da = max(1e-3, float(cfg.j_max_mps3) * float(dt_ctrl))
    for vid, st_prev in prev_states.items():
        st_next = next_states.get(vid)
        v_cur = float(st_next.v) if st_next is not None else float(st_prev.v)
        v_max = max(1.0, float(st_prev.v_max))
        a_scale = max(1.0, float(st_prev.a_max), abs(float(st_prev.a_min)))
        a_cmd = float(cmds.get(vid, 0.0))

        delay_p = float(cfg.delay_weight) * float(dt_ctrl) * max(0.0, 1.0 - min(v_cur, v_max) / v_max)
        eff_p = float(cfg.effort_weight) * ((a_cmd / a_scale) ** 2)
        jerk_p = float(cfg.jerk_weight) * min(4.0, (abs(a_cmd - float(st_prev.a)) / max_da) ** 2)
        curve_p = 0.0
        ctx = contexts.get(vid)
        if ctx is not None and cfg.curve_overspeed_weight > 0.0:
            v_cap_now = float(ctx.ego_feat[22]) * 15.0
            v_cap_ahead = float(ctx.ego_feat[23]) * 15.0
            dist_sharp = float(ctx.ego_feat[24]) * 45.0
            v_lim_now = min(v_max, float(st_prev.speed_limit))
            if v_cap_ahead < v_lim_now - 0.15:
                d_entry = dist_sharp
                if st_prev.turn_intent in ("L", "R") and math.isfinite(st_prev.dist_to_junction) and st_prev.dist_to_junction >= 0.0:
                    d_entry = min(d_entry, float(st_prev.dist_to_junction))
                a_env = min(0.42 * abs(float(st_prev.a_min)), 2.25)
                d_avail = max(0.2, d_entry - max(0.0, float(st_prev.v) * 0.45) - 1.2)
                v_smooth = min(v_cap_now, math.sqrt(v_cap_ahead * v_cap_ahead + 2.0 * a_env * d_avail))
                over = max(0.0, (float(st_prev.v) + max(0.0, a_cmd) * 0.25) - (v_smooth - 0.15), v_cur - v_smooth)
                if over > 0.0:
                    curve_p = float(cfg.curve_overspeed_weight) * (over * over)
        rewards[vid] = -(delay_p + coll_pen.get(vid, 0.0) + clear_pen.get(vid, 0.0) + eff_p + jerk_p + curve_p)
    return rewards


# =============================================================================
# Training-Time DBN-Grounded Teacher (STRICTLY Training-Time ONLY, NEVER Runtime!)
# =============================================================================


def compute_dbn_teacher_action(
    ctx: VehicleDBNContext, network: RoadNetwork, *, meu_cfg: MEUConfig | None = None
) -> float:
    """Compute clean DBN-grounded teacher target strictly from `(ctx, network)` for DAgger supervision."""
    cfg = meu_cfg if meu_cfg is not None else MEUConfig()
    st = ctx.state
    a_min, a_max = float(st.a_min), float(st.a_max)
    v0, a0, v_max = max(0.0, float(st.v)), float(st.a), max(0.5, float(st.v_max))
    v_lim, a_scale = max(0.5, min(v_max, float(st.speed_limit))), max(1.0, a_max, abs(a_min))

    v_cap_now, v_cap_ahead, dist_sharp = compute_route_curve_lookahead(st, network, horizon_m=45.0)
    a_comf = min(0.40 * abs(a_min), 2.15)
    a_ego_cap = min(a_max, (v_lim - v0) / 0.45)

    if v_cap_ahead < v_lim - 0.15 and dist_sharp < 44.5:
        d_entry = dist_sharp
        if st.turn_intent in ("L", "R") and math.isfinite(st.dist_to_junction) and st.dist_to_junction >= 0.0:
            d_entry = min(d_entry, float(st.dist_to_junction))
        t_ramp = max(0.0, (a0 + a_comf) / float(cfg.j_max_mps3))
        d_ramp = max(0.0, v0 * t_ramp + 0.5 * max(0.0, a0) * t_ramp * t_ramp) * 0.85 + 1.8
        d_avail = max(0.3, d_entry - d_ramp)
        v_tgt_curve = min(v_lim, max(0.5, v_cap_now - 0.35), math.sqrt(v_cap_ahead * v_cap_ahead + 2.0 * a_comf * d_avail))
        if v0 > v_tgt_curve + 0.05:
            a_kin = (v_cap_ahead * v_cap_ahead - v0 * v0) / (2.0 * max(0.4, d_avail))
            a_ego_cap = min(a_ego_cap, max(a_min, min((v_tgt_curve - v0) / 0.35, max(-1.35 * a_comf, a_kin))))
        else:
            a_ego_cap = min(a_ego_cap, (v_tgt_curve - v0) / 0.45)

    a_ego_cap = max(a_min, min(a_max, a_ego_cap, (max(0.5, v_cap_now - 0.30) - v0) / 0.35))
    active_parents = [p for p in ctx.parents if p.omega > 0.03]
    if not active_parents or a_ego_cap <= a_min + 1e-4:
        return float(a_ego_cap if active_parents or a_ego_cap > a_min else a_min)

    a_cands = np.unique(np.clip(
        np.concatenate([np.linspace(a_min, a_ego_cap, 19), np.array([a0, 0.0, a_ego_cap, 0.5 * a_min, 0.25 * a_min, 0.10 * a_min])]),
        a_min, a_ego_cap,
    ))
    s_grid, v_grid, a_grid = _rollout_ego_candidates(ctx, network, a_cands, cfg)
    k_cnt, jm = int(a_cands.shape[0]), float(cfg.j_max_mps3)
    log_surv = np.zeros(k_cnt, dtype=np.float64)
    severity_pen = np.zeros(k_cnt, dtype=np.float64)

    for parent in active_parents:
        omega = float(max(0.0, min(1.0, parent.omega)))
        if parent.edge_type in (EDGE_TYPE_CONFLICT, EDGE_TYPE_PEDESTRIAN):
            is_ped = parent.edge_type == EDGE_TYPE_PEDESTRIAN
            pad_m, pad_t = (1.60, 0.48) if is_ped else (1.20, 0.32)
            phys_m = 0.35 if is_ped else 0.30
            d_ex_raw = float(parent.d_exit_i)
            d_ex = d_ex_raw + pad_m
            if d_ex <= 0.0:
                continue
            # Use true physical entry (NOT d_ent_raw - pad_m) for hard overlap so max braking stays feasible near entry!
            d_ent_raw = float(parent.d_enter_i)
            d_ent = max(0.05, d_ent_raw - phys_m) if d_ent_raw > 0.05 else d_ent_raw
            tau_in_i, v_enter_i = _crossing_time_and_speed(s_grid, v_grid, d_ent, v0)
            tau_out_i, v_exit_i = _crossing_time_and_speed(s_grid, v_grid, d_ex, v0)
            fin = np.isfinite(tau_in_i)
            tau_out_i = np.where(fin, np.maximum(tau_out_i, tau_in_i + 0.20), float("inf"))
            if parent.edge_type == EDGE_TYPE_CONFLICT and parent.conflict_subtype in (CONFLICT_SUBTYPE_MERGING, CONFLICT_SUBTYPE_DIVERGING) and parent.v_j_exit > 0.1:
                dv = np.maximum(0.0, v_exit_i - float(parent.v_j_exit))
                dt_m = (dv * dv) / (2.0 * max(1.0, abs(a_min)) * max(2.0, float(parent.v_j_exit)))
            else:
                dt_m = np.zeros(k_cnt, dtype=np.float64)
            lower = (tau_in_i - dt_m - pad_t)[:, None] - float(parent.tau_out_j)
            upper = np.where(tau_out_i[:, None] > 0.0, float("inf"), (tau_out_i + pad_t)[:, None] - float(parent.tau_in_j)) if float(parent.tau_in_j) <= 0.0 else ((tau_out_i + pad_t)[:, None] - float(parent.tau_in_j))
            inter = np.maximum(0.0, np.minimum(_BIN_HI[None, :], upper) - np.maximum(_BIN_LO[None, :], lower))
            p_ov = np.where(fin[:, None], np.clip(inter / _BIN_WIDTH[None, :], 0.0, 1.0), 0.0) @ np.asarray(parent.b_T_j, dtype=np.float64)

            # Separate smooth comfort-buffer overlap at (d_ent_raw - pad_m) ONLY when comfort boundary is reachable to stop before
            if d_ent_raw > pad_m + 0.25:
                d_buf = d_ent_raw - pad_m
                tau_in_b, _ = _crossing_time_and_speed(s_grid, v_grid, d_buf, v0)
                fin_b = np.isfinite(tau_in_b)
                tau_out_b = np.where(fin_b, np.maximum(tau_out_i, tau_in_b + 0.20), float("inf"))
                low_b = (tau_in_b - dt_m - pad_t)[:, None] - float(parent.tau_out_j)
                upp_b = np.where(tau_out_b[:, None] > 0.0, float("inf"), (tau_out_b + pad_t)[:, None] - float(parent.tau_in_j)) if float(parent.tau_in_j) <= 0.0 else ((tau_out_b + pad_t)[:, None] - float(parent.tau_in_j))
                int_b = np.maximum(0.0, np.minimum(_BIN_HI[None, :], upp_b) - np.maximum(_BIN_LO[None, :], low_b))
                p_ov_b = np.where(fin_b[:, None], np.clip(int_b / _BIN_WIDTH[None, :], 0.0, 1.0), 0.0) @ np.asarray(parent.b_T_j, dtype=np.float64)
                p_ov = np.maximum(p_ov, 0.55 * p_ov_b)

            # Prevent creeping across stop line (d_j = 0) into junction box while an imminent conflict parent is crossing
            if (not is_ped) and omega > 0.20 and 0.05 < d_ent_raw < 14.0 and float(parent.tau_out_j) > 0.15 and math.isfinite(st.dist_to_junction) and 0.20 < float(st.dist_to_junction) < d_ent_raw:
                d_box = max(0.15, float(st.dist_to_junction) - 0.55)
                tau_in_x, _ = _crossing_time_and_speed(s_grid, v_grid, d_box, v0)
                fin_x = np.isfinite(tau_in_x)
                tau_out_x = np.where(fin_x, np.maximum(tau_out_i, tau_in_x + 0.20), float("inf"))
                low_x = (tau_in_x - pad_t)[:, None] - float(parent.tau_out_j)
                upp_x = np.where(tau_out_x[:, None] > 0.0, float("inf"), (tau_out_x + pad_t)[:, None] - float(parent.tau_in_j)) if float(parent.tau_in_j) <= 0.0 else ((tau_out_x + pad_t)[:, None] - float(parent.tau_in_j))
                int_x = np.maximum(0.0, np.minimum(_BIN_HI[None, :], upp_x) - np.maximum(_BIN_LO[None, :], low_x))
                p_ov_x = np.where(fin_x[:, None], np.clip(int_x / _BIN_WIDTH[None, :], 0.0, 1.0), 0.0) @ np.asarray(parent.b_T_j, dtype=np.float64)
                p_ov = np.maximum(p_ov, 0.70 * p_ov_x)

            if d_ent_raw > -1.5 and float(p_ov.max()) > 0.05:
                idx = _IDX_FOLLOW_CHK
                d_rem = max(0.0, d_ent_raw - phys_m) - s_grid[idx]
                stop_short = np.clip((jerk_stopping_distance(v_grid[idx], a_grid[idx], a_min, jm) - d_rem) / 2.2, 0.0, 1.0)
                p_ov = np.maximum(p_ov, np.where(p_ov > 0.03, stop_short * np.minimum(1.0, p_ov * 3.0), 0.0))
                # Kinetic severity tie-breaker: when unavoidable/near-entry overlap exists, braking strictly beats creeping/ramming!
                v_imp = v_grid[min(5, int(v_grid.shape[0]) - 1)]
                severity_pen += omega * p_ov * (0.65 * (v_imp / max(2.5, v_max)) ** 2 + 0.35 * (v_imp / max(2.5, v_max)) + 0.18 * np.maximum(0.0, a_cands) / a_scale)
            p_edge = np.clip(omega * p_ov, 0.0, 1.0)
        elif parent.edge_type == EDGE_TYPE_FOLLOW:
            if not math.isfinite(parent.follow_gap_m) or parent.follow_gap_m > 95.0:
                continue
            gap0, v_j0, a_j0 = float(parent.follow_gap_m), max(0.0, float(parent.follow_v_j)), float(parent.follow_a_j)
            a_min_j, v_max_j = min(-0.5, float(parent.follow_a_min_j)), max(1.0, float(parent.follow_v_max_j))
            mode_a = np.array([min(2.8, cfg.follow_mode_accels[0]), cfg.follow_mode_accels[1], max(a_min_j, cfg.follow_mode_accels[2]), max(a_min_j, cfg.follow_mode_accels[3])])
            s_j, v_j, a_j = np.zeros((_IDX_FOLLOW_END + 1, 4)), np.full((_IDX_FOLLOW_END + 1, 4), v_j0), np.full((_IDX_FOLLOW_END + 1, 4), a_j0)
            sc, vc, ac = np.zeros(4), np.full(4, v_j0), np.full(4, a_j0)
            for si in range(_IDX_FOLLOW_END):
                h = float(_ROLLOUT_DT[si])
                a_nxt = np.clip(ac + np.clip(mode_a - ac, -jm * h, jm * h), a_min_j, 2.8)
                v_nxt = np.clip(vc + a_nxt * h, 0.0, v_max_j)
                a_eff = (v_nxt - vc) / h
                sc, vc, ac = sc + 0.5 * (vc + v_nxt) * h, v_nxt, np.where((v_nxt <= 1e-9) & (a_eff <= 0.0), 0.0, a_eff)
                s_j[si + 1], v_j[si + 1], a_j[si + 1] = sc, vc, ac
            min_gap = np.min(gap0 + s_j[:, None, :] - s_grid[: _IDX_FOLLOW_END + 1, :, None], axis=0)
            idx = _IDX_FOLLOW_CHK
            des_buf = 1.60 + 0.28 * v_grid[idx][:, None]
            m_stop = (gap0 + s_j[idx][None, :] - s_grid[idx][:, None]) + jerk_stopping_distance(v_j[idx], a_j[idx], a_min_j, jm)[None, :] - jerk_stopping_distance(v_grid[idx], a_grid[idx], a_min, jm)[:, None]
            p_mode = np.maximum(np.clip((1.65 - min_gap) / 1.65, 0.0, 1.0), np.clip((des_buf - m_stop) / np.maximum(1.5, des_buf), 0.0, 1.0))
            p_edge = np.clip(omega * (p_mode @ np.asarray(parent.b_A_j, dtype=np.float64)), 0.0, 1.0)
            if float(p_edge.max()) > 0.10:
                severity_pen += p_edge * (0.25 * (v_grid[min(5, int(v_grid.shape[0]) - 1)] / max(3.0, v_max)) ** 2)
        else:
            raise ValueError(f"Unknown DBN parent edge_type={parent.edge_type!r}.")
        log_surv += np.log(np.clip(1.0 - p_edge, 1e-9, 1.0))

    p_coll = np.clip(1.0 - np.exp(log_surv), 0.0, 1.0)
    progress_u = s_grid[_IDX_PROGRESS_1P5S] / (float(_ROLLOUT_T[_IDX_PROGRESS_1P5S]) * v_max)
    utility = progress_u - 45.0 * p_coll - 18.0 * severity_pen - 0.025 * (((a_cands - a0) / a_scale) ** 2) - 0.004 * ((a_cands / a_scale) ** 2)
    return float(a_cands[int(np.argmax(utility))])


# =============================================================================
# Shared Ragged Batch Packing, Iterative On-Policy DAgger & Fixed MAPPO
# =============================================================================


@dataclass
class _DAggerItem:
    ego_feat: np.ndarray
    parent_feats: np.ndarray
    parent_omegas: np.ndarray
    u_target: float
    a_target: float
    ret_target: float
    weight: float


@dataclass
class _StoredSample:
    ego_feat: np.ndarray
    parent_feats: np.ndarray
    parent_omegas: np.ndarray
    raw_z: float
    old_log_prob: float
    value: float
    reward: float
    advantage: float = 0.0
    ret: float = 0.0


def _pack_policy_items(items: Sequence[_DAggerItem | _StoredSample], device: torch.device) -> PolicyBatch:
    ego_arr = np.stack([s.ego_feat for s in items], axis=0)
    pf_l, po_l, pd_l = [], [], []
    for idx, s in enumerate(items):
        k = int(s.parent_feats.shape[0])
        if k > 0:
            pf_l.append(s.parent_feats)
            po_l.append(s.parent_omegas)
            pd_l.append(np.full((k,), idx, dtype=np.int64))
    if pf_l:
        pf_arr, po_arr, pd_arr = np.concatenate(pf_l, axis=0), np.concatenate(po_l, axis=0), np.concatenate(pd_l, axis=0)
    else:
        pf_arr, po_arr, pd_arr = np.zeros((0, PARENT_FEAT_DIM), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return PolicyBatch(
        ego_feats=torch.from_numpy(ego_arr).to(device=device, dtype=torch.float32),
        parent_feats=torch.from_numpy(pf_arr).to(device=device, dtype=torch.float32),
        parent_omegas=torch.from_numpy(po_arr).to(device=device, dtype=torch.float32),
        parent_dst=torch.from_numpy(pd_arr).to(device=device, dtype=torch.long),
    )


@torch.no_grad()
def _collect_dagger_round(
    dbn_model: NeuralDBNUpdater,
    policy: DBNWeavingPolicy,
    specs: Sequence[tuple[str, int, float, float]],
    *,
    execute_policy: bool,
    round_weight: float = 1.0,
    duration_s: float = 28.0,
    max_time_s: float = 70.0,
    gamma: float = 0.985,
    reward_cfg: RewardConfig = RewardConfig(),
    device: torch.device = torch.device("cpu"),
    network_cache: dict[str, RoadNetwork] | None = None,
) -> tuple[list[_DAggerItem], dict[str, Any]]:
    """Collect DAgger states (Round 0 teacher bootstrap; Rounds 1..K closed-loop `neural_dbn_pure`)."""
    dbn_model.eval()
    policy.eval()
    items: list[_DAggerItem] = []
    tot_vcols = tot_pcols = tot_cbrk = 0
    delays: list[float] = []

    for topo_name, seed, rate, ped_rate in specs:
        net, _, sim = make_split_episode(
            topo_name, seed, "train", duration_s=duration_s, arrival_rate_veh_per_s=rate,
            ped_rate_per_junction_s=ped_rate, network_cache=network_cache,
        )
        coord = EmergentDBNCoordinator(dbn_model, policy, mode="pure", ablation="none", deterministic=True, device=device)
        coord.reset(net)
        pen_v, pen_p, recent_p = set(), set(), {}
        per_veh: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]]] = {}

        while not sim.is_done and sim.t < max_time_s - 1e-9:
            t_cur, v2v = float(sim.t), sim.get_v2v_states()
            if not v2v:
                sim.step({})
                continue
            ped_v2x = sim.get_pedestrian_v2x_states() if sim.pedestrian_cohort is not None else None
            bundle = coord.infer_contexts(net, v2v, t_cur, pedestrian_v2x_states=ped_v2x if ped_v2x else None)
            vids = sorted(bundle.contexts.keys())
            ctxs = [bundle.contexts[v] for v in vids]
            cur_p: dict[str, set[str]] = {}
            for vid, ctx in zip(vids, ctxs):
                pset = {p.parent_id for p in ctx.parents if p.omega > 0.10}
                cur_p[vid] = pset
                for pid in pset:
                    recent_p[(pid, vid)] = t_cur

            u_pol_np = policy.sample_action(pack_contexts_to_batch(ctxs, device=device), deterministic=True)[0].cpu().numpy() if execute_policy else None
            cmds: dict[str, float] = {}
            step_rec: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]] = {}

            for idx, (vid, ctx) in enumerate(zip(vids, ctxs)):
                st = ctx.state
                a_tgt = compute_dbn_teacher_action(ctx, net)
                u_tgt = float(accel_to_norm_action(a_tgt, st.a_min, st.a_max))
                a_exec = float(norm_action_to_accel(float(u_pol_np[idx]), st.a_min, st.a_max)) if u_pol_np is not None else a_tgt
                cmds[vid] = max(float(st.a_min), min(float(st.a_max), a_exec))

                has_p = ctx.parent_omegas.size > 0 and float(ctx.parent_omegas.max()) > 0.20
                has_ped = any(p.edge_type == EDGE_TYPE_PEDESTRIAN and p.omega > 0.20 for p in ctx.parents)
                is_curve = float(ctx.ego_feat[23]) * 15.0 < min(st.v_max, st.speed_limit) - 0.5
                w = 3.2 if (has_ped and a_tgt < -0.2) else (2.6 if (has_p and a_tgt < -0.2) else (2.2 if (is_curve and a_tgt < -0.2) else (1.5 if (has_ped or has_p) else 1.0)))
                if execute_policy and a_tgt < -0.2 and (a_exec - a_tgt) > 0.5:
                    w *= 1.6
                elif execute_policy and is_curve and (a_exec - a_tgt) > 0.3:
                    w *= 1.5
                step_rec[vid] = (ctx.ego_feat.copy(), ctx.parent_feats.copy(), ctx.parent_omegas.copy(), u_tgt, a_tgt, w * float(round_weight))

            prev_ped_cnt = len(sim.ped_collision_events)
            step_res = sim.step(cmds)
            new_v, new_p = _extract_new_collisions(step_res.step_collisions, sim.ped_collision_events[prev_ped_cnt:], pen_v, pen_p)
            next_v2v = sim.get_v2v_states()
            next_ped = sim.get_pedestrian_v2x_states() if sim.pedestrian_cohort is not None else None
            rews = compute_step_emergent_rewards(
                v2v, next_v2v, bundle.contexts, cmds, new_v, new_p, cur_p, recent_p, t_cur, sim.dt_ctrl,
                next_ped_states=next_ped if next_ped else None, cfg=reward_cfg,
            )
            for vid, (ef, pf, po, u_t, a_t, w) in step_rec.items():
                per_veh.setdefault(vid, []).append((ef, pf, po, u_t, a_t, float(rews[vid]), w))

        for traj in per_veh.values():
            g_ret = 0.0
            for ef, pf, po, u_t, a_t, r_t, w in reversed(traj):
                g_ret = r_t + gamma * g_ret
                items.append(_DAggerItem(ef, pf, po, u_t, a_t, g_ret, w))

        m_ep = sim.episode_metrics()
        tot_vcols += int(m_ep["collision_pairs"])
        tot_pcols += int(m_ep.get("ped_collision_pairs", 0))
        tot_cbrk += int(m_ep.get("curve_auto_brake_steps", 0))
        delays.append(float(m_ep["mean_delay_all_s"]))

    return items, {
        "n_episodes": len(specs), "n_samples": len(items), "veh_collisions": tot_vcols,
        "ped_collisions": tot_pcols, "curve_auto_brake_steps": tot_cbrk,
        "mean_delay_s": round(float(np.mean(delays)) if delays else 0.0, 3),
    }


def _fit_dagger_epoch_loop(
    policy: DBNWeavingPolicy,
    items: Sequence[_DAggerItem],
    *,
    epochs: int = 12,
    batch_size: int = 256,
    actor_lr: float = 2.0e-3,
    critic_lr: float = 2.5e-3,
    underbrake_mult: float = 3.0,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float]:
    """Fit separate Actor & Critic trunks on DAgger buffer with 3x asymmetric under-braking loss."""
    policy.to(device).train()
    actor_p, critic_p = list(policy.actor_branch.parameters()), list(policy.critic_branch.parameters())
    a_opt = torch.optim.AdamW(actor_p, lr=float(actor_lr), weight_decay=2e-4)
    c_opt = torch.optim.AdamW(critic_p, lr=float(critic_lr), weight_decay=2e-4)
    a_sch = torch.optim.lr_scheduler.CosineAnnealingLR(a_opt, T_max=max(1, int(epochs)), eta_min=actor_lr * 0.15)
    c_sch = torch.optim.lr_scheduler.CosineAnnealingLR(c_opt, T_max=max(1, int(epochs)), eta_min=critic_lr * 0.15)

    rng, n = np.random.default_rng(int(seed)), len(items)
    if n == 0:
        raise ValueError("Empty DAgger buffer passed to _fit_dagger_epoch_loop.")
    v_scale = max(1.0, float(np.std([s.ret_target for s in items])))
    last_a = last_v = 0.0

    for _ in range(int(epochs)):
        perm = rng.permutation(n)
        a_sum = v_sum = 0.0
        nb = 0
        for start in range(0, n, int(batch_size)):
            sub = [items[int(k)] for k in perm[start : start + int(batch_size)]]
            batch = _pack_policy_items(sub, device)
            u_tgt = torch.tensor([s.u_target for s in sub], dtype=torch.float32, device=device).clamp(-0.985, 0.985)
            a_tgt = torch.tensor([s.a_target for s in sub], dtype=torch.float32, device=device)
            v_tgt = torch.tensor([s.ret_target for s in sub], dtype=torch.float32, device=device)
            w_t = torch.tensor([s.weight for s in sub], dtype=torch.float32, device=device)

            raw_mu, _, val = policy.forward_batch(batch)
            u_pred = torch.tanh(raw_mu)
            asym_w = torch.where(
                (a_tgt < -0.2) & (u_pred > u_tgt),
                torch.full_like(w_t, float(underbrake_mult)),
                torch.where((a_tgt < -0.02) & (u_pred > u_tgt), torch.full_like(w_t, 1.8), torch.ones_like(w_t)),
            )
            a_loss = (w_t * asym_w * F.smooth_l1_loss(u_pred, u_tgt, beta=0.06, reduction="none")).mean()
            v_err = (val - v_tgt) / v_scale
            v_loss = F.smooth_l1_loss(v_err, torch.zeros_like(v_err), beta=1.0)
            if not (bool(torch.isfinite(a_loss).item()) and bool(torch.isfinite(v_loss).item())):
                raise RuntimeError(f"Non-finite DAgger loss: actor={a_loss.item()}, critic={v_loss.item()}")

            a_opt.zero_grad(set_to_none=True)
            a_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_p, 2.0)
            a_opt.step()

            c_opt.zero_grad(set_to_none=True)
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic_p, 2.0)
            c_opt.step()
            a_sum += float(a_loss.detach().item())
            v_sum += float(v_loss.detach().item())
            nb += 1
        a_sch.step()
        c_sch.step()
        last_a, last_v = a_sum / max(1, nb), v_sum / max(1, nb)
    return {"actor_loss": round(last_a, 5), "critic_loss": round(last_v, 5), "n_samples": n}


@torch.no_grad()
def _collect_mappo_rollout(
    dbn_model: NeuralDBNUpdater,
    policy: DBNWeavingPolicy,
    topology_name: str,
    seed: int,
    arrival_rate: float,
    ped_rate: float,
    *,
    duration_s: float = 24.0,
    max_time_s: float = 64.0,
    gamma: float = 0.985,
    gae_lambda: float = 0.95,
    reward_cfg: RewardConfig = RewardConfig(),
    device: torch.device = torch.device("cpu"),
    network_cache: dict[str, RoadNetwork] | None = None,
) -> tuple[list[_StoredSample], dict[str, Any]]:
    """Run one closed-loop `mode='pure'` rollout (ZERO MEU!) with DAG credit & timeout bootstrap."""
    net, _, sim = make_split_episode(
        topology_name, seed, "train", duration_s=duration_s, arrival_rate_veh_per_s=arrival_rate,
        ped_rate_per_junction_s=ped_rate, network_cache=network_cache,
    )
    coord = EmergentDBNCoordinator(dbn_model, policy, mode="pure", ablation="none", deterministic=False, device=device)
    coord.reset(net)
    policy.eval()

    pen_v, pen_p, recent_p = set(), set(), {}
    per_veh: dict[str, list[_StoredSample]] = {}

    while not sim.is_done and sim.t < max_time_s - 1e-9:
        t_cur, v2v = float(sim.t), sim.get_v2v_states()
        if not v2v:
            sim.step({})
            continue
        ped_v2x = sim.get_pedestrian_v2x_states() if sim.pedestrian_cohort is not None else None
        bundle = coord.infer_contexts(net, v2v, t_cur, pedestrian_v2x_states=ped_v2x if ped_v2x else None)
        vids = sorted(bundle.contexts.keys())
        ctxs = [bundle.contexts[v] for v in vids]
        cur_p: dict[str, set[str]] = {}
        for vid, ctx in zip(vids, ctxs):
            pset = {p.parent_id for p in ctx.parents if p.omega > 0.10}
            cur_p[vid] = pset
            for pid in pset:
                recent_p[(pid, vid)] = t_cur

        u_act, raw_z, log_prob, val = policy.sample_action(pack_contexts_to_batch(ctxs, device=device), deterministic=False)
        u_np, z_np, lp_np, v_np = u_act.cpu().numpy(), raw_z.cpu().numpy(), log_prob.cpu().numpy(), val.cpu().numpy()
        cmds = {vid: float(norm_action_to_accel(float(u_np[i]), ctxs[i].state.a_min, ctxs[i].state.a_max)) for i, vid in enumerate(vids)}

        prev_ped_cnt = len(sim.ped_collision_events)
        step_res = sim.step(cmds)
        new_v, new_p = _extract_new_collisions(step_res.step_collisions, sim.ped_collision_events[prev_ped_cnt:], pen_v, pen_p)
        next_v2v = sim.get_v2v_states()
        next_ped = sim.get_pedestrian_v2x_states() if sim.pedestrian_cohort is not None else None
        rews = compute_step_emergent_rewards(
            v2v, next_v2v, bundle.contexts, cmds, new_v, new_p, cur_p, recent_p, t_cur, sim.dt_ctrl,
            next_ped_states=next_ped if next_ped else None, cfg=reward_cfg,
        )
        for i, vid in enumerate(vids):
            ctx = ctxs[i]
            per_veh.setdefault(vid, []).append(_StoredSample(
                ctx.ego_feat.copy(), ctx.parent_feats.copy(), ctx.parent_omegas.copy(),
                float(z_np[i]), float(lp_np[i]), float(v_np[i]), float(rews[vid]),
            ))

    # Proper timeout bootstrapping: active vehicles at t >= max_time_s bootstrap from V(s_T), never 0.0!
    bootstrap_vals: dict[str, float] = {}
    if not sim.is_done:
        v2v_end = sim.get_v2v_states()
        if v2v_end:
            ped_end = sim.get_pedestrian_v2x_states() if sim.pedestrian_cohort is not None else None
            b_end = coord.infer_contexts(net, v2v_end, float(sim.t), pedestrian_v2x_states=ped_end if ped_end else None)
            vids_e = sorted(b_end.contexts.keys())
            val_e = policy.forward_batch(pack_contexts_to_batch([b_end.contexts[v] for v in vids_e], device=device))[2].cpu().numpy()
            bootstrap_vals = {vid_e: float(val_e[i]) for i, vid_e in enumerate(vids_e)}

    all_samples: list[_StoredSample] = []
    for vid, traj in per_veh.items():
        gae, next_val = 0.0, float(bootstrap_vals.get(vid, 0.0))
        for s in reversed(traj):
            delta = s.reward + gamma * next_val - s.value
            gae = delta + gamma * gae_lambda * gae
            s.advantage, s.ret, next_val = float(gae), float(gae + s.value), s.value
        all_samples.extend(traj)
    return all_samples, sim.episode_metrics()


def _mappo_update_decoupled(
    policy: DBNWeavingPolicy,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    ret_rms: _RunningMeanStd,
    samples: Sequence[_StoredSample],
    *,
    ppo_epochs: int = 4,
    batch_size: int = 256,
    clip_eps: float = 0.16,
    ent_coef: float = 0.0005,
    max_grad_norm: float = 1.0,
    target_kl: float = 0.04,
    rng: np.random.Generator,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float]:
    """Decoupled Actor/Critic MAPPO update with running return normalization & KL early stopping."""
    policy.train()
    n = len(samples)
    if n < 16:
        return {"pi_loss": 0.0, "vf_loss": 0.0, "kl": 0.0, "ret_std": round(ret_rms.std, 3)}

    adv_all = np.array([s.advantage for s in samples], dtype=np.float64)
    ret_rms.update(np.array([s.ret for s in samples], dtype=np.float64))
    ret_scale = ret_rms.std
    adv_mean, adv_std = float(adv_all.mean()), float(adv_all.std()) + 1e-8
    for s in samples:
        s.advantage = float(max(-6.0, min(6.0, (s.advantage - adv_mean) / adv_std)))

    actor_p = list(policy.actor_branch.parameters()) + [policy.log_std]
    critic_p = list(policy.critic_branch.parameters())
    pi_sum = vf_sum = kl_sum = 0.0
    pi_n = vf_n = 0
    actor_stopped = False

    for _ in range(int(ppo_epochs)):
        perm = rng.permutation(n)
        ep_kl, ep_cnt = 0.0, 0
        for start in range(0, n, int(batch_size)):
            idxs = perm[start : start + int(batch_size)]
            if idxs.size < 8:
                continue
            sub = [samples[int(k)] for k in idxs]
            batch = _pack_policy_items(sub, device)
            raw_z = torch.tensor([s.raw_z for s in sub], dtype=torch.float32, device=device)
            old_lp = torch.tensor([s.old_log_prob for s in sub], dtype=torch.float32, device=device)
            adv = torch.tensor([s.advantage for s in sub], dtype=torch.float32, device=device)
            ret = torch.tensor([s.ret for s in sub], dtype=torch.float32, device=device)

            new_lp, ent, val = policy.evaluate_actions(batch, raw_z)
            if not (bool(torch.isfinite(new_lp).all()) and bool(torch.isfinite(val).all())):
                raise RuntimeError("Non-finite policy outputs encountered during MAPPO update.")

            v_err = (val - ret) / ret_scale
            vf_loss = F.smooth_l1_loss(v_err, torch.zeros_like(v_err), beta=1.0)
            critic_opt.zero_grad(set_to_none=True)
            vf_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic_p, float(max_grad_norm))
            critic_opt.step()
            vf_sum += float(vf_loss.detach().item())
            vf_n += 1

            if not actor_stopped:
                log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().detach().item())
                pi_loss = -torch.min(ratio * adv, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv).mean() - float(ent_coef) * ent.mean()
                actor_opt.zero_grad(set_to_none=True)
                pi_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_p, float(max_grad_norm))
                actor_opt.step()
                pi_sum += float(pi_loss.detach().item())
                kl_sum += approx_kl
                ep_kl += approx_kl
                pi_n += 1
                ep_cnt += 1

        if not actor_stopped and ep_cnt > 0 and (ep_kl / ep_cnt) > float(target_kl):
            actor_stopped = True

    return {
        "pi_loss": round(pi_sum / max(1, pi_n), 5), "vf_loss": round(vf_sum / max(1, vf_n), 5),
        "kl": round(kl_sum / max(1, pi_n), 5), "ret_std": round(float(ret_scale), 3),
    }


# =============================================================================
# Procedural Held-Out VAL Evaluation Suites & Gate I-D2 Counterfactuals
# =============================================================================


@dataclass(frozen=True)
class PolicyEvalSpec:
    topology_name: str
    seed: int
    arrival_rate_veh_per_s: float
    ped_rate_per_junction_s: float = 0.0
    duration_s: float = 35.0
    max_time_s: float = 95.0


VAL_CARS_SUITE: tuple[PolicyEvalSpec, ...] = (
    PolicyEvalSpec("val_grid2x2_125", 2000, 0.55), PolicyEvalSpec("val_grid2x2_125", 2001, 0.55),
    PolicyEvalSpec("val_grid2x2_125", 2002, 0.85), PolicyEvalSpec("val_grid2x2_125", 2003, 0.85),
    PolicyEvalSpec("val_grid2x3_115", 2000, 0.60), PolicyEvalSpec("val_grid2x3_115", 2001, 0.60),
    PolicyEvalSpec("val_grid2x3_115", 2002, 0.90), PolicyEvalSpec("val_grid2x3_115", 2003, 0.90),
)

VAL_PEDS_SUITE: tuple[PolicyEvalSpec, ...] = (
    PolicyEvalSpec("val_grid2x2_125", 2000, 0.65, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x2_125", 2001, 0.85, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x3_115", 2000, 0.70, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x3_115", 2001, 0.85, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2000, 0.90, 0.16, 35.0, 100.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2001, 1.00, 0.16, 35.0, 100.0),
)

VAL_MULTILANE_SUITE: tuple[PolicyEvalSpec, ...] = (
    PolicyEvalSpec("val_arterial_2lane_50", 2000, 1.00), PolicyEvalSpec("val_arterial_2lane_50", 2001, 1.00),
    PolicyEvalSpec("val_arterial_2lane_50", 2002, 1.15), PolicyEvalSpec("val_arterial_2lane_50", 2003, 1.15),
)

VAL_HIGHDENSITY_SUITE: tuple[PolicyEvalSpec, ...] = (
    PolicyEvalSpec("val_grid2x2_125", 2010, 1.15, 0.0, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x3_115", 2011, 1.20, 0.0, 35.0, 100.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2012, 1.25, 0.0, 35.0, 100.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2013, 1.15, 0.16, 35.0, 100.0),
)

VAL_FAST_PROBE_SUITE: tuple[PolicyEvalSpec, ...] = (
    PolicyEvalSpec("val_grid2x2_125", 2000, 0.70, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_grid2x3_115", 2003, 0.90, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_grid2x2_125", 2001, 0.85, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x3_115", 2001, 0.85, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2000, 1.00, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2001, 1.00, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2003, 1.15, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2001, 1.00, 0.16, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x2_125", 2010, 1.15, 0.0, 35.0, 100.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2012, 1.25, 0.0, 35.0, 100.0),
)


@torch.no_grad()
def evaluate_policy_suite(
    dbn_model: NeuralDBNUpdater,
    policy_model: DBNWeavingPolicy,
    specs: Sequence[PolicyEvalSpec] = VAL_CARS_SUITE,
    *,
    mode: CoordinatorMode = "pure",
    ablation: AblationMode = "none",
    ablation_seed: int = 42,
    meu_config: MEUConfig | None = None,
    device: torch.device = torch.device("cpu"),
    network_cache: dict[str, RoadNetwork] | None = None,
    return_trajectories: bool = False,
) -> tuple[dict[str, Any], list[tuple[RoadNetwork, list[tuple[float, dict[str, VehicleV2VState], dict[str, Any] | None, dict[str, float]]]]]]:
    """Evaluate coordinator strictly on held-out procedural VAL episodes (enforces I-R2)."""
    dbn_model.eval()
    policy_model.eval()
    ep_rows: list[dict[str, Any]] = []
    trajs: list[tuple[RoadNetwork, list[tuple[float, dict[str, VehicleV2VState], dict[str, Any] | None, dict[str, float]]]]] = []
    all_mod_dists: list[float] = []
    t_step_total, n_steps_total = 0.0, 0

    for sp in specs:
        net, _, sim = make_split_episode(
            sp.topology_name, sp.seed, "val", duration_s=sp.duration_s,
            arrival_rate_veh_per_s=sp.arrival_rate_veh_per_s, ped_rate_per_junction_s=sp.ped_rate_per_junction_s,
            network_cache=network_cache,
        )
        coord = EmergentDBNCoordinator(
            dbn_model, policy_model, mode=mode, ablation=ablation, ablation_seed=ablation_seed,
            meu_config=meu_config, deterministic=True, device=device,
        )
        coord.reset(net)

        ep_trace: list[tuple[float, dict[str, VehicleV2VState], dict[str, Any] | None, dict[str, float]]] = []
        while not sim.is_done and sim.t < sp.max_time_s - 1e-9:
            v2v = sim.get_v2v_states()
            ped_v2x = sim.get_pedestrian_v2x_states() if sim.pedestrian_cohort is not None else None
            t0 = time.perf_counter()
            cmds = coord.act_from_states(net, v2v, float(sim.t), pedestrian_v2x_states=ped_v2x if ped_v2x else None)
            t_step_total += time.perf_counter() - t0
            n_steps_total += 1
            if return_trajectories:
                ep_trace.append((float(sim.t), v2v, ped_v2x if ped_v2x else None, cmds))
            sim.step(cmds)

        m = sim.episode_metrics()
        all_mod_dists.extend(coord.upstream_mod_distances_m)
        min_clr, min_pclr = float(m["min_obb_clearance_m"]), float(m.get("min_ped_clearance_m", float("inf")))
        ep_rows.append({
            "topology": sp.topology_name, "seed": int(sp.seed), "rate": float(sp.arrival_rate_veh_per_s),
            "ped_rate": float(sp.ped_rate_per_junction_s), "veh_collisions": int(m["collision_pairs"]),
            "ped_collisions": int(m.get("ped_collision_pairs", 0)),
            "min_obb_clearance_m": round(min_clr, 4) if math.isfinite(min_clr) else None,
            "min_ped_clearance_m": round(min_pclr, 4) if math.isfinite(min_pclr) else None,
            "mean_delay_s": round(float(m["mean_delay_all_s"]), 4), "p95_delay_s": round(float(m["p95_delay_all_s"]), 4),
            "nonstop_rate": round(float(m["nonstop_rate"]), 4), "completion_rate": round(float(m["completion_rate"]), 4),
            "mean_ped_wait_s": round(float(m.get("ped_mean_wait_s", 0.0)), 4),
            "curve_auto_brake_steps": int(m.get("curve_auto_brake_steps", 0)),
            "mean_upstream_mod_dist_m": round(coord.mean_upstream_mod_dist_m, 2),
            "n_total": int(m["n_total"]), "n_peds": int(m.get("ped_total", 0)),
            "max_v_viol": float(m["max_v_violation_mps"]), "max_a_viol": float(m["max_a_violation_mps2"]),
            "max_jerk_viol": float(m["max_jerk_violation_mps3"]), "max_fric_viol": float(m["max_friction_violation_mps2"]),
            "nan_detected": bool(m["nan_detected"]),
        })
        if return_trajectories:
            trajs.append((net, ep_trace))

    clrs = [r["min_obb_clearance_m"] for r in ep_rows if r["min_obb_clearance_m"] is not None]
    pclrs = [r["min_ped_clearance_m"] for r in ep_rows if r["min_ped_clearance_m"] is not None]
    p_waits = [r["mean_ped_wait_s"] for r in ep_rows if r["ped_rate"] > 0.0]
    summary = {
        "mode": mode, "ablation": ablation, "n_episodes": len(ep_rows),
        "total_veh_collisions": int(sum(r["veh_collisions"] for r in ep_rows)),
        "total_ped_collisions": int(sum(r["ped_collisions"] for r in ep_rows)),
        "mean_veh_collisions": round(float(np.mean([r["veh_collisions"] for r in ep_rows])), 4),
        "mean_ped_collisions": round(float(np.mean([r["ped_collisions"] for r in ep_rows])), 4),
        "min_obb_clearance_m": round(float(min(clrs)), 4) if clrs else None,
        "mean_min_clearance_m": round(float(np.mean(clrs)), 4) if clrs else None,
        "min_ped_clearance_m": round(float(min(pclrs)), 4) if pclrs else None,
        "mean_delay_s": round(float(np.mean([r["mean_delay_s"] for r in ep_rows])), 4),
        "p95_delay_s": round(float(np.mean([r["p95_delay_s"] for r in ep_rows])), 4),
        "nonstop_rate": round(float(np.mean([r["nonstop_rate"] for r in ep_rows])), 4),
        "completion_rate": round(float(np.mean([r["completion_rate"] for r in ep_rows])), 4),
        "mean_ped_wait_s": round(float(np.mean(p_waits)), 4) if p_waits else 0.0,
        "total_curve_auto_brake_steps": int(sum(r["curve_auto_brake_steps"] for r in ep_rows)),
        "mean_curve_auto_brake_steps": round(float(np.mean([r["curve_auto_brake_steps"] for r in ep_rows])), 2),
        "mean_upstream_mod_dist_m": round(float(np.mean(all_mod_dists)) if all_mod_dists else 0.0, 2),
        "mean_step_ms": round(float((t_step_total / max(1, n_steps_total)) * 1000.0), 3),
        "max_kinematic_violation": round(float(max(max(r["max_v_viol"], r["max_a_viol"], r["max_jerk_viol"], r["max_fric_viol"]) for r in ep_rows)), 6),
        "any_nan": any(r["nan_detected"] for r in ep_rows),
        "episodes": ep_rows,
    }
    return summary, trajs


@torch.no_grad()
def compute_action_l1_delta(
    dbn_model: NeuralDBNUpdater,
    policy_model: DBNWeavingPolicy,
    ref_trajectories: Sequence[tuple[RoadNetwork, Sequence[tuple[float, dict[str, VehicleV2VState], dict[str, Any] | None, dict[str, float]]]]],
    *,
    mode: CoordinatorMode,
    ablation: AblationMode,
    ablation_seed: int = 42,
    meu_config: MEUConfig | None = None,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float]:
    """Compute matched-state counterfactual `action_L1_delta` (overall & active-interaction steps)."""
    all_d: list[float] = []
    int_d: list[float] = []
    for net, ep_trace in ref_trajectories:
        coord = EmergentDBNCoordinator(
            dbn_model, policy_model, mode=mode, ablation=ablation, ablation_seed=ablation_seed,
            meu_config=meu_config, deterministic=True, device=device,
        )
        coord.reset(net)
        for t_val, v2v, ped_v2x, ref_cmds in ep_trace:
            if not v2v:
                continue
            abl_cmds = coord.act_from_states(net, v2v, t_val, pedestrian_v2x_states=ped_v2x)
            for vid, a_ref in ref_cmds.items():
                if vid not in abl_cmds:
                    continue
                d = abs(float(abl_cmds[vid]) - float(a_ref))
                all_d.append(d)
                st = v2v[vid]
                if (st.current_junction is not None and math.isfinite(st.dist_to_junction) and st.dist_to_junction <= 80.0) or (
                    st.leader_id is not None and st.leader_gap_m < 45.0
                ):
                    int_d.append(d)
    return {
        "action_L1_delta": round(float(np.mean(all_d)) if all_d else 0.0, 4),
        "action_L1_delta_interact": round(float(np.mean(int_d)) if int_d else 0.0, 4),
        "n_action_comparisons": int(len(all_d)),
    }


def load_trained_policy(
    checkpoint_path: str | Path = "outputs/nextgen/models/weaving_policy_v22.pt",
    meta_path: str | Path | None = "outputs/nextgen/models/weaving_policy_v22_meta.json",
    *,
    verify_sha256: bool = True,
    device: str | torch.device = "cpu",
) -> tuple[DBNWeavingPolicy, dict[str, Any]]:
    """Load trained v2.2 `DBNWeavingPolicy` via `weights_only=True` + strict SHA-256 & schema verification."""
    ckpt_p = resolve_artifact_path(checkpoint_path, must_exist=True)
    meta: dict[str, Any] = {}
    if meta_path is not None:
        meta_p = resolve_artifact_path(meta_path, must_exist=True)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if verify_sha256:
            expected = meta.get("checkpoint_sha256")
            if not expected:
                raise ValueError(f"Policy meta {meta_p} missing required 'checkpoint_sha256' key.")
            actual = file_sha256(ckpt_p)
            if actual != str(expected):
                msg = f"Policy checkpoint SHA-256 mismatch for {ckpt_p}: expected {expected}, got {actual}."
                logger.error(msg)
                raise ValueError(msg)
    elif verify_sha256:
        raise ValueError("load_trained_policy(..., verify_sha256=True) requires a valid meta_path.")

    cfg = meta.get("policy_config", {})
    if cfg and "schema_version" in cfg and cfg["schema_version"] != POLICY_SCHEMA_VERSION:
        msg = f"Incompatible policy schema_version={cfg['schema_version']!r} in {ckpt_p}; expected {POLICY_SCHEMA_VERSION!r}."
        logger.error(msg)
        raise ValueError(msg)

    model = DBNWeavingPolicy(
        ego_dim=int(cfg.get("ego_dim", EGO_FEAT_DIM)), parent_dim=int(cfg.get("parent_dim", PARENT_FEAT_DIM)),
        d_ego=int(cfg.get("d_ego", 64)), d_msg=int(cfg.get("d_msg", 40)),
        d_max=int(cfg.get("d_max", 20)), d_hidden=int(cfg.get("d_hidden", 96)),
    )
    model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True), strict=True)
    model.to(device).eval()
    return model, meta


def _val_selection_score(summary: Mapping[str, Any]) -> float:
    clr = summary.get("min_obb_clearance_m")
    pclr = summary.get("min_ped_clearance_m")
    clr_bonus = min(1.0, max(-1.0, float(clr))) if clr is not None else 0.0
    pclr_bonus = min(1.0, max(-1.0, float(pclr))) if pclr is not None else 0.0
    return (
        -60.0 * float(summary["mean_veh_collisions"])
        - 80.0 * float(summary["mean_ped_collisions"])
        - 0.85 * float(summary["mean_delay_s"])
        + 2.0 * float(summary["nonstop_rate"])
        + 2.0 * clr_bonus
        + 1.5 * pclr_bonus
        - 0.15 * float(summary.get("mean_ped_wait_s", 0.0))
        - 0.002 * float(summary.get("mean_curve_auto_brake_steps", 0.0))
    )


def _build_dagger_round_specs(round_idx: int, rng: np.random.Generator) -> list[tuple[str, int, float, float]]:
    base_seed = 1500 + round_idx * 80
    plan = (
        ("train_grid1x1", 0.55, 0.0), ("train_grid1x1", 0.70, 0.18),
        ("train_grid2x2", 0.65, 0.0), ("train_grid2x2", 0.95, 0.0), ("train_grid2x2", 1.20, 0.0), ("train_grid2x2", 0.80, 0.18),
        ("train_grid2x3_asym", 0.75, 0.0), ("train_grid2x3_asym", 1.15, 0.0), ("train_grid2x3_asym", 0.85, 0.16),
        ("train_arterial_2lane", 0.95, 0.0), ("train_arterial_2lane", 1.25, 0.0), ("train_arterial_2lane", 1.30, 0.0), ("train_arterial_2lane", 1.00, 0.18),
        ("train_grid2x2_short", 0.70, 0.0), ("train_grid2x2_short", 1.15, 0.0), ("train_grid2x2_short", 0.80, 0.18),
    )
    out: list[tuple[str, int, float, float]] = []
    for k, (topo, rate, ped_r) in enumerate(plan):
        ep_seed = base_seed + k
        validate_topology_and_seed_for_split(topo, ep_seed, "train")
        out.append((topo, ep_seed, round(float(np.clip(rate + rng.uniform(-0.05, 0.05), 0.45, 1.30)), 3), ped_r))
    return out


def train_policy_v22(
    *,
    dbn_checkpoint: str | Path = "outputs/nextgen/models/dbn_updater_v22.pt",
    dbn_meta: str | Path = "outputs/nextgen/models/dbn_updater_v22_meta.json",
    init_policy_checkpoint: str | Path | None = None,
    init_policy_meta: str | Path | None = None,
    policy_checkpoint: str | Path = "outputs/nextgen/models/weaving_policy_v22.pt",
    policy_meta: str | Path = "outputs/nextgen/models/weaving_policy_v22_meta.json",
    dagger_rounds: int = 4,
    dagger_epochs_per_round: int = 12,
    mappo_iters: int = 40,
    episodes_per_iter: int = 6,
    ppo_epochs: int = 4,
    actor_lr: float = 6.0e-5,
    critic_lr: float = 4.5e-4,
    log_std_start: float = -1.80,
    log_std_end: float = -2.45,
    target_kl: float = 0.04,
    run_full_val: bool = True,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[DBNWeavingPolicy, dict[str, Any]]:
    """Train standalone v2.2 `DBNWeavingPolicy` via Iterative On-Policy DAgger + Fixed MAPPO."""
    assert_split_disjoint()
    torch.set_num_threads(4)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    device, t_all0 = torch.device("cpu"), time.perf_counter()

    dbn_ckpt_p = resolve_artifact_path(dbn_checkpoint, must_exist=True)
    dbn_meta_p = resolve_artifact_path(dbn_meta, must_exist=True)
    dbn_model, _ = load_trained_dbn(dbn_ckpt_p, dbn_meta_p, verify_sha256=True, device=device)
    dbn_sha = file_sha256(dbn_ckpt_p)

    init_pol_sha = ""
    if init_policy_checkpoint is not None:
        ip_p = resolve_artifact_path(init_policy_checkpoint, must_exist=True)
        ip_m = resolve_artifact_path(init_policy_meta, must_exist=True) if init_policy_meta is not None else None
        base_pol, _ = load_trained_policy(ip_p, ip_m, verify_sha256=(ip_m is not None), device=device)
        init_pol_sha = file_sha256(ip_p)
        policy = DBNWeavingPolicy(
            ego_dim=base_pol.ego_dim, parent_dim=base_pol.parent_dim, d_ego=base_pol.d_ego,
            d_msg=base_pol.d_msg, d_max=base_pol.d_max, d_hidden=base_pol.d_hidden, init_log_std=log_std_start,
        ).to(device)
        policy.load_state_dict({k: v.detach().cpu().clone() for k, v in base_pol.state_dict().items()}, strict=True)
    else:
        policy = DBNWeavingPolicy(init_log_std=log_std_start).to(device)

    if verbose:
        print(f"[Policy v2.2] DBN={to_portable_relpath(dbn_ckpt_p)} ({dbn_model.num_parameters}p, SHA={dbn_sha[:12]}) | Policy={policy.num_parameters}p", flush=True)

    net_cache: dict[str, RoadNetwork] = {}
    reward_cfg, rng = RewardConfig(), np.random.default_rng(int(seed) + 220)
    best_score = -float("inf")
    best_pol_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    best_stage = "init"

    if init_policy_checkpoint is not None:
        p0, _ = evaluate_policy_suite(dbn_model, policy, VAL_FAST_PROBE_SUITE, mode="pure", device=device, network_cache=net_cache)
        best_score = _val_selection_score(p0)
        if verbose:
            print(f"[VAL Probe @ init] pure: v/p={p0['total_veh_collisions']}/{p0['total_ped_collisions']} clr={p0['min_obb_clearance_m']}m del={p0['mean_delay_s']:.2f}s c_brk={p0['total_curve_auto_brake_steps']} sc={best_score:.2f}", flush=True)

    # Phase A: Iterative Closed-Loop On-Policy DAgger (Asymmetric 3x Under-Braking Loss)
    dagger_buffer: list[_DAggerItem] = []
    dagger_history: list[dict[str, Any]] = []
    for r_idx in range(int(dagger_rounds)):
        t_r0 = time.perf_counter()
        exec_pol = (r_idx > 0) or (init_policy_checkpoint is not None)
        new_items, col_stats = _collect_dagger_round(
            dbn_model, policy, _build_dagger_round_specs(r_idx, rng), execute_policy=exec_pol,
            round_weight=1.0 + 0.25 * r_idx, reward_cfg=reward_cfg, device=device, network_cache=net_cache,
        )
        dagger_buffer.extend(new_items)
        if len(dagger_buffer) > 280_000:
            dagger_buffer = dagger_buffer[-280_000:]

        lr_s = 0.78 ** r_idx
        fit_stats = _fit_dagger_epoch_loop(
            policy, dagger_buffer, epochs=int(dagger_epochs_per_round), actor_lr=2.0e-3 * lr_s,
            critic_lr=2.5e-3 * lr_s, underbrake_mult=3.0, seed=int(seed) + r_idx * 17, device=device,
        )
        probe_r, _ = evaluate_policy_suite(dbn_model, policy, VAL_FAST_PROBE_SUITE, mode="pure", device=device, network_cache=net_cache)
        sc_r = _val_selection_score(probe_r)
        if sc_r > best_score:
            best_score, best_stage = sc_r, f"dagger_round_{r_idx}"
            best_pol_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

        dt_r = time.perf_counter() - t_r0
        dagger_history.append({
            "round": r_idx, "execute_policy": exec_pol, "buffer_size": len(dagger_buffer),
            "rollout_stats": col_stats, "fit_stats": fit_stats, "val_pure_veh_cols": probe_r["total_veh_collisions"],
            "val_pure_ped_cols": probe_r["total_ped_collisions"], "val_pure_min_clr_m": probe_r["min_obb_clearance_m"],
            "val_pure_delay_s": probe_r["mean_delay_s"], "val_pure_nonstop": probe_r["nonstop_rate"],
            "val_pure_curve_auto_brk": probe_r["total_curve_auto_brake_steps"], "val_score": round(sc_r, 4), "round_s": round(dt_r, 2),
        })
        if verbose:
            print(
                f"[DAgger R{r_idx} {'PURE' if exec_pol else 'BOOT'}] buf={len(dagger_buffer):6d} tr={col_stats['veh_collisions']}/{col_stats['ped_collisions']} "
                f"a={fit_stats['actor_loss']:.4f} v={fit_stats['critic_loss']:.4f} | VAL pure: v/p={probe_r['total_veh_collisions']}/{probe_r['total_ped_collisions']} "
                f"clr={probe_r['min_obb_clearance_m']}m del={probe_r['mean_delay_s']:.2f}s ns={probe_r['nonstop_rate']:.3f} "
                f"c_brk={probe_r['total_curve_auto_brake_steps']} sc={sc_r:.2f} ({dt_r:.1f}s)", flush=True,
            )

    policy.load_state_dict(best_pol_state, strict=True)
    with torch.no_grad():
        policy.log_std.fill_(float(log_std_start))

    # Phase B: Fixed Closed-Loop MAPPO Fine-Tuning (Pure Mode, ZERO MEU Shield!)
    mappo_history: list[dict[str, Any]] = []
    if int(mappo_iters) > 0:
        actor_p = list(policy.actor_branch.parameters()) + [policy.log_std]
        critic_p = list(policy.critic_branch.parameters())
        assert {id(p) for p in actor_p}.isdisjoint({id(p) for p in critic_p})
        a_opt = torch.optim.AdamW(actor_p, lr=float(actor_lr), weight_decay=1e-4)
        c_opt = torch.optim.AdamW(critic_p, lr=float(critic_lr), weight_decay=1e-4)
        a_sch = torch.optim.lr_scheduler.CosineAnnealingLR(a_opt, T_max=max(1, int(mappo_iters)), eta_min=max(1e-5, float(actor_lr) * 0.20))
        c_sch = torch.optim.lr_scheduler.CosineAnnealingLR(c_opt, T_max=max(1, int(mappo_iters)), eta_min=max(2e-5, float(critic_lr) * 0.20))
        ret_rms, train_topos = _RunningMeanStd(), [spec.name for spec in TRAIN_TOPOLOGIES]

        for it in range(1, int(mappo_iters) + 1):
            t_it0 = time.perf_counter()
            sched_ls = float(log_std_start) + ((it - 1) / max(1, int(mappo_iters) - 1)) * (float(log_std_end) - float(log_std_start))
            with torch.no_grad():
                policy.log_std.clamp_(sched_ls - 0.12, sched_ls + 0.08)

            iter_samples: list[_StoredSample] = []
            tr_vc = tr_pc = tr_cb = 0
            tr_del, tr_ns = [], []
            for ep_k in range(int(episodes_per_iter)):
                topo = train_topos[(it * int(episodes_per_iter) + ep_k) % len(train_topos)]
                ep_seed = int(rng.integers(1000, 1999))
                rate = float(rng.uniform(0.75, 1.30) if topo == "train_arterial_2lane" else (rng.uniform(0.45, 0.80) if topo == "train_grid1x1" else rng.uniform(0.55, 1.25)))
                ped_r = float(rng.uniform(0.14, 0.20)) if ((it + ep_k) % 2 == 0) else 0.0
                s_ep, m_ep = _collect_mappo_rollout(
                    dbn_model, policy, topo, ep_seed, rate, ped_r, reward_cfg=reward_cfg, device=device, network_cache=net_cache,
                )
                iter_samples.extend(s_ep)
                tr_vc += int(m_ep["collision_pairs"])
                tr_pc += int(m_ep.get("ped_collision_pairs", 0))
                tr_cb += int(m_ep.get("curve_auto_brake_steps", 0))
                tr_del.append(float(m_ep["mean_delay_all_s"]))
                tr_ns.append(float(m_ep["nonstop_rate"]))

            upd = _mappo_update_decoupled(
                policy, a_opt, c_opt, ret_rms, iter_samples, ppo_epochs=ppo_epochs, target_kl=float(target_kl), rng=rng, device=device,
            )
            a_sch.step()
            c_sch.step()
            with torch.no_grad():
                policy.log_std.clamp_(sched_ls - 0.12, sched_ls + 0.08)

            row_m: dict[str, Any] = {
                "iter": it, "n_samples": len(iter_samples), "train_veh_cols": tr_vc, "train_ped_cols": tr_pc,
                "train_curve_auto_brk": tr_cb, "train_delay_s": round(float(np.mean(tr_del)), 3),
                "train_nonstop": round(float(np.mean(tr_ns)), 3), "log_std": round(float(policy.log_std.detach().item()), 3),
                "iter_s": round(time.perf_counter() - t_it0, 2), **upd,
            }
            if it % 6 == 0 or it == int(mappo_iters):
                val_p, _ = evaluate_policy_suite(dbn_model, policy, VAL_FAST_PROBE_SUITE, mode="pure", device=device, network_cache=net_cache)
                sc = _val_selection_score(val_p)
                row_m.update({
                    "val_pure_veh_cols": val_p["total_veh_collisions"], "val_pure_ped_cols": val_p["total_ped_collisions"],
                    "val_pure_min_clr_m": val_p["min_obb_clearance_m"], "val_pure_delay_s": val_p["mean_delay_s"],
                    "val_pure_nonstop": val_p["nonstop_rate"], "val_pure_curve_auto_brk": val_p["total_curve_auto_brake_steps"],
                    "val_score": round(sc, 4),
                })
                if sc > best_score:
                    best_score, best_stage = sc, f"mappo_iter_{it}"
                    best_pol_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            mappo_history.append(row_m)
            if verbose:
                vs = f" | VAL pure: v/p={row_m['val_pure_veh_cols']}/{row_m['val_pure_ped_cols']} clr={row_m['val_pure_min_clr_m']}m del={row_m['val_pure_delay_s']:.2f}s c_brk={row_m['val_pure_curve_auto_brk']} sc={row_m['val_score']:.2f}" if "val_score" in row_m else ""
                print(f"[MAPPO {it:02d}/{mappo_iters:02d}] n={len(iter_samples):5d} tr={tr_vc:2d}/{tr_pc:2d} del={row_m['train_delay_s']:.2f}s kl={upd['kl']:.4f} std={math.exp(row_m['log_std']):.2f}{vs} ({row_m['iter_s']:.1f}s)", flush=True)

    policy.load_state_dict(best_pol_state, strict=True)
    policy.eval()
    pol_ckpt_p = Path(policy_checkpoint)
    pol_ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_pol_state, pol_ckpt_p)
    pol_sha = file_sha256(pol_ckpt_p)

    meu_cfg = MEUConfig()
    val_suites_out: dict[str, dict[str, Any]] = {}
    val_ablation_out: dict[str, Any] = {}
    if run_full_val:
        if verbose:
            print("\n=== Full Held-Out Procedural VAL Evaluation (Pure, Pure-DBN MEU & Ablations) ===", flush=True)
        pure_tr = meu_tr = []
        for s_name, s_specs in (("val_cars", VAL_CARS_SUITE), ("val_peds", VAL_PEDS_SUITE), ("val_multilane", VAL_MULTILANE_SUITE), ("val_highdensity", VAL_HIGHDENSITY_SUITE)):
            val_suites_out[s_name] = {}
            for m_mode in ("pure", "meu"):
                res, tr = evaluate_policy_suite(
                    dbn_model, policy, s_specs, mode=m_mode, ablation="none", meu_config=meu_cfg,
                    device=device, network_cache=net_cache, return_trajectories=(s_name == "val_cars"),
                )
                val_suites_out[s_name][f"neural_dbn_{m_mode}"] = res
                if s_name == "val_cars" and m_mode == "pure":
                    pure_tr = tr
                elif s_name == "val_cars" and m_mode == "meu":
                    meu_tr = tr

        val_ablation_out["pure_none"] = {**val_suites_out["val_cars"]["neural_dbn_pure"], "action_L1_delta": 0.0, "action_L1_delta_interact": 0.0}
        val_ablation_out["meu_none"] = {**val_suites_out["val_cars"]["neural_dbn_meu"], "action_L1_delta": 0.0, "action_L1_delta_interact": 0.0}
        for abl in ("empty_edges", "uniform_cpd", "shuffled_parents"):
            mp, _ = evaluate_policy_suite(dbn_model, policy, VAL_CARS_SUITE, mode="pure", ablation=abl, ablation_seed=42, device=device, network_cache=net_cache)
            dp = compute_action_l1_delta(dbn_model, policy, pure_tr, mode="pure", ablation=abl, ablation_seed=42, device=device)
            val_ablation_out[f"pure_{abl}"] = {**mp, **dp}
            mm, _ = evaluate_policy_suite(dbn_model, policy, VAL_CARS_SUITE, mode="meu", ablation=abl, ablation_seed=42, meu_config=meu_cfg, device=device, network_cache=net_cache)
            dm = compute_action_l1_delta(dbn_model, policy, meu_tr, mode="meu", ablation=abl, ablation_seed=42, meu_config=meu_cfg, device=device)
            val_ablation_out[f"meu_{abl}"] = {**mm, **dm}

    total_wall_s = time.perf_counter() - t_all0
    meta_out: dict[str, Any] = {
        "schema_version": POLICY_SCHEMA_VERSION, "checkpoint_path": to_portable_relpath(pol_ckpt_p),
        "checkpoint_sha256": pol_sha, "dbn_checkpoint_path": to_portable_relpath(dbn_ckpt_p),
        "dbn_checkpoint_sha256": dbn_sha, "init_policy_sha256": init_pol_sha,
        "selected_stage": best_stage, "best_val_probe_score": round(float(best_score), 4),
        "policy_config": policy.config_dict(),
        "meu_config": {"lambda_coll": meu_cfg.lambda_coll, "gamma_dev": meu_cfg.gamma_dev, "effort_weight": meu_cfg.effort_weight, "j_max_mps3": meu_cfg.j_max_mps3},
        "train_config": {
            "seed": int(seed), "dagger_rounds": int(dagger_rounds), "dagger_epochs_per_round": int(dagger_epochs_per_round),
            "mappo_iters": int(mappo_iters), "episodes_per_iter": int(episodes_per_iter),
            "total_mappo_episodes": int(mappo_iters) * int(episodes_per_iter), "ppo_epochs": int(ppo_epochs),
            "actor_lr": float(actor_lr), "critic_lr": float(critic_lr), "log_std_start": float(log_std_start),
            "log_std_end": float(log_std_end), "target_kl": float(target_kl),
            "train_topologies": [s.name for s in TRAIN_TOPOLOGIES], "val_topologies": [s.name for s in VAL_TOPOLOGIES],
            "total_wall_time_s": round(float(total_wall_s), 2),
        },
        "dagger_history": dagger_history, "mappo_history": mappo_history,
        "val_suites": val_suites_out, "val_ablations": val_ablation_out,
    }
    pol_meta_p = Path(policy_meta)
    pol_meta_p.parent.mkdir(parents=True, exist_ok=True)
    pol_meta_p.write_text(json.dumps(meta_out, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")

    if verbose and run_full_val:
        for s_name, arms in val_suites_out.items():
            print(f"\n  -- {s_name} --", flush=True)
            for k, a in arms.items():
                print(
                    f"    {k:18s} | v/p={a['total_veh_collisions']:2d}/{a['total_ped_collisions']:2d} clr={a['min_obb_clearance_m']}m "
                    f"p_clr={a['min_ped_clearance_m']}m del={a['mean_delay_s']:5.2f}s p95={a['p95_delay_s']:5.2f}s "
                    f"ns={a['nonstop_rate']:.3f} comp={a['completion_rate']:.3f} c_brk={a['total_curve_auto_brake_steps']:4d} mod={a['mean_upstream_mod_dist_m']:4.1f}m",
                    flush=True,
                )
        print("\n  -- Gate I-D2 Causal Ablations on val_cars --", flush=True)
        for k, a in val_ablation_out.items():
            print(f"    {k:22s} | cols={a['total_veh_collisions']:3d} clr={a['min_obb_clearance_m']}m del={a['mean_delay_s']:5.2f}s ns={a['nonstop_rate']:.3f} L1={a['action_L1_delta']:.3f} ({a['action_L1_delta_interact']:.3f})", flush=True)
        print(f"\nPolicy v2.2 saved: {to_portable_relpath(pol_ckpt_p)} (SHA-256: {pol_sha}) in {total_wall_s:.1f}s", flush=True)
    return policy, meta_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v2.2 DBNWeavingPolicy via Iterative DAgger + Fixed MAPPO.")
    parser.add_argument("--dbn-checkpoint", type=str, default="outputs/nextgen/models/dbn_updater_v22.pt")
    parser.add_argument("--dbn-meta", type=str, default="outputs/nextgen/models/dbn_updater_v22_meta.json")
    parser.add_argument("--init-policy", type=str, default=None)
    parser.add_argument("--init-policy-meta", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default="outputs/nextgen/models/weaving_policy_v22.pt")
    parser.add_argument("--meta", type=str, default="outputs/nextgen/models/weaving_policy_v22_meta.json")
    parser.add_argument("--dagger-rounds", type=int, default=4)
    parser.add_argument("--dagger-epochs", type=int, default=12)
    parser.add_argument("--mappo-iters", type=int, default=40)
    parser.add_argument("--episodes-per-iter", type=int, default=6)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--actor-lr", type=float, default=6.0e-5)
    parser.add_argument("--critic-lr", type=float, default=4.5e-4)
    parser.add_argument("--log-std-start", type=float, default=-1.80)
    parser.add_argument("--log-std-end", type=float, default=-2.45)
    parser.add_argument("--target-kl", type=float, default=0.04)
    parser.add_argument("--skip-full-val", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_policy_v22(
        dbn_checkpoint=args.dbn_checkpoint, dbn_meta=args.dbn_meta, init_policy_checkpoint=args.init_policy,
        init_policy_meta=args.init_policy_meta, policy_checkpoint=args.checkpoint, policy_meta=args.meta,
        dagger_rounds=args.dagger_rounds, dagger_epochs_per_round=args.dagger_epochs, mappo_iters=args.mappo_iters,
        episodes_per_iter=args.episodes_per_iter, ppo_epochs=args.ppo_epochs, actor_lr=args.actor_lr,
        critic_lr=args.critic_lr, log_std_start=args.log_std_start, log_std_end=args.log_std_end,
        target_kl=args.target_kl, run_full_val=not args.skip_full_val, seed=args.seed, verbose=True,
    )


if __name__ == "__main__":
    main()

__all__ = [
    "PolicyEvalSpec", "RewardConfig", "VAL_CARS_SUITE", "VAL_FAST_PROBE_SUITE",
    "VAL_HIGHDENSITY_SUITE", "VAL_MULTILANE_SUITE", "VAL_PEDS_SUITE", "compute_action_l1_delta",
    "compute_dbn_teacher_action", "compute_step_emergent_rewards", "evaluate_policy_suite",
    "load_trained_policy", "make_split_episode", "train_policy_v22",
]
