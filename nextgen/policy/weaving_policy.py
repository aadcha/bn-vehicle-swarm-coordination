"""DBN-Conditioned Continuous Weaving Policy (~109K params, v2.2) & causal feature packing.

Strict architectural & causal guarantees (Auditor Gate I-D2):
- Ego features (`EGO_FEAT_DIM = 30`) contain ONLY ego kinematics, actual-route 45 m static
  curve ceiling (`v_cap_now`, `v_cap_ahead`, `dist_to_sharpest_curve`), absolute kinematics
  (`v/15`, `v_max/15`, `|a_min|/6`, `d_stop_ego/30`), and ego DBN posteriors `(b_A_i, b_T_i, p_yield_i)`
  — ZERO raw neighbor state.
- Parent belief messages (`PARENT_FEAT_DIM = 34`) come strictly from directed DBN parents
  `j in Pa_{G_t}(i)` (`CONFLICT`, `FOLLOW`, `PEDESTRIAN`) and carry exact conflict geometry
  (`d_enter_i`, `d_exit_i`, stopping margin, conflict subtype, `v_j_exit`, `follow_a_j`).
- Edge-type-separated pooling: separate omega-gated attention + omega-gated max-pool branches
  for `CONFLICT`, `FOLLOW`, and `PEDESTRIAN` edges.
- Completely separate Actor and Critic trunks (ZERO shared encoder weights so Critic value
  spikes can never corrupt Actor features).
- When `ablation="empty_edges"` sets `omega_{j->i}^t = 0`, ALL cross-agent parent inputs
  become identically zero bit-for-bit (zero DBN bypass).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nextgen.dbn.cpd import N_ACTION
from nextgen.dbn.graph import (
    CONFLICT_SUBTYPE_DIVERGING,
    CONFLICT_SUBTYPE_MERGING,
    CONFLICT_SUBTYPE_NONE,
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN,
    N_TIME_BINS,
    R_COMM_DEFAULT_M,
    TIME_BIN_OFFSETS_S,
    compute_route_curve_lookahead,
    movement_curve_speed_mps,
)
from nextgen.env.geometry import jerk_stopping_distance
from nextgen.env.network import Movement, RoadNetwork
from nextgen.env.simulator import VehicleV2VState

logger = logging.getLogger(__name__)

POLICY_SCHEMA_VERSION: str = "v2.2"
EGO_FEAT_DIM: int = 30
PARENT_FEAT_DIM: int = 34

_TIME_OFFSETS_NP: np.ndarray = np.asarray(TIME_BIN_OFFSETS_S, dtype=np.float32)
_CURVE_LOOKAHEAD_M: float = 45.0


# =============================================================================
# Physical Acceleration Mapping (Normalized [-1, 1] <-> [a_min, a_max])
# =============================================================================


def norm_action_to_accel(u: float | np.ndarray, a_min: float, a_max: float) -> float | np.ndarray:
    """Bijective piecewise-linear map `u in [-1, 1] -> [a_min, a_max]` with `0 -> 0` (cruise)."""
    if isinstance(u, np.ndarray):
        uc = np.clip(u, -1.0, 1.0)
        return np.where(uc >= 0.0, uc * float(a_max), uc * abs(float(a_min)))
    uc_f = max(-1.0, min(1.0, float(u)))
    return uc_f * float(a_max) if uc_f >= 0.0 else uc_f * abs(float(a_min))


def accel_to_norm_action(a: float | np.ndarray, a_min: float, a_max: float) -> float | np.ndarray:
    """Inverse map `[a_min, a_max] -> [-1, 1]` with `0 -> 0`."""
    pos_scale = max(1e-6, float(a_max))
    neg_scale = max(1e-6, abs(float(a_min)))
    if isinstance(a, np.ndarray):
        return np.clip(np.where(a >= 0.0, a / pos_scale, a / neg_scale), -1.0, 1.0)
    af = float(a)
    val = af / pos_scale if af >= 0.0 else af / neg_scale
    return max(-1.0, min(1.0, val))


def norm_action_to_accel_torch(
    u: torch.Tensor,
    a_min: torch.Tensor | float,
    a_max: torch.Tensor | float,
) -> torch.Tensor:
    """Differentiable torch version of `norm_action_to_accel`."""
    uc = u.clamp(-1.0, 1.0)
    return torch.where(uc >= 0.0, uc * a_max, uc * torch.abs(torch.as_tensor(a_min, dtype=u.dtype, device=u.device)))


# =============================================================================
# Strictly Causal DBN Context Dataclasses & Feature Builders
# =============================================================================


@dataclass(frozen=True)
class ParentBeliefMessage:
    """One directed DBN parent `j -> i` carrying strictly DBN-inferred posteriors & conflict geometry."""

    parent_id: str
    edge_type: int
    conflict_subtype: int
    omega: float
    b_A_j: np.ndarray          # float32 [4]
    b_T_j: np.ndarray          # float32 [7]
    p_overlap: float
    tau_in_j: float
    tau_out_j: float
    tau_in_i: float
    tau_out_i: float
    d_enter_i: float
    d_exit_i: float
    v_j_exit: float
    follow_gap_m: float
    follow_v_j: float
    follow_a_j: float
    follow_a_min_j: float
    follow_v_max_j: float
    feature_vec: np.ndarray    # float32 [PARENT_FEAT_DIM]


@dataclass(frozen=True)
class VehicleDBNContext:
    """Complete strictly causal DBN + ego kinematic context for vehicle `i` at step `t`."""

    veh_id: str
    state: VehicleV2VState
    junction_id: str | None
    upcoming_movement: Movement | None
    ego_feat: np.ndarray                    # float32 [EGO_FEAT_DIM]
    b_A_i: np.ndarray                       # float32 [4]
    b_T_i: np.ndarray                       # float32 [7]
    p_yield_i: float
    parents: tuple[ParentBeliefMessage, ...]
    parent_feats: np.ndarray                # float32 [K_p, PARENT_FEAT_DIM]
    parent_omegas: np.ndarray               # float32 [K_p]


def build_ego_feature_vector(
    st: VehicleV2VState,
    upcoming_mov: Movement | None,
    b_A_i: np.ndarray,
    b_T_i: np.ndarray,
    p_yield_i: float,
    *,
    network: RoadNetwork | None = None,
    r_comm_m: float = R_COMM_DEFAULT_M,
) -> np.ndarray:
    """Encode strictly ego kinematics + 45 m actual-route curve ceiling + ego DBN posteriors (`[30]`).

    Contains ZERO raw neighbor kinematics (no leader gap/speed, no crossing vehicle pose).
    """
    v_max = max(1.0, float(st.v_max))
    a_scale = max(1.0, float(st.a_max), abs(float(st.a_min)))
    v_norm = float(st.v) / v_max
    a_norm = max(-1.0, min(1.0, float(st.a) / a_scale))

    if math.isfinite(st.dist_to_junction):
        d_junc_norm = max(-0.25, min(1.0, float(st.dist_to_junction) / float(r_comm_m)))
    else:
        d_junc_norm = 1.0

    if math.isfinite(st.free_eta):
        eta_norm = max(-0.2, min(1.5, float(st.free_eta) / 10.0))
    else:
        eta_norm = 1.5

    turn = st.turn_intent
    is_l = 1.0 if turn == "L" else 0.0
    is_s = 1.0 if turn == "S" else 0.0
    is_r = 1.0 if turn == "R" else 0.0

    if network is not None:
        v_cap_now, v_cap_ahead, dist_sharp = compute_route_curve_lookahead(
            st, network, horizon_m=_CURVE_LOOKAHEAD_M
        )
    else:
        v_mov_cap = movement_curve_speed_mps(upcoming_mov, st.v_max) if upcoming_mov is not None else v_max
        v_lim_cur = min(v_max, float(st.speed_limit))
        v_cap_ahead = min(v_lim_cur, v_mov_cap)
        if upcoming_mov is not None and math.isfinite(st.dist_to_junction) and st.dist_to_junction > 0.0:
            dist_sharp = min(_CURVE_LOOKAHEAD_M, float(st.dist_to_junction))
            a_brk = max(0.5, 0.55 * abs(float(st.a_min)))
            v_cap_now = min(v_lim_cur, math.sqrt(v_cap_ahead * v_cap_ahead + 2.0 * a_brk * dist_sharp))
        else:
            dist_sharp = 0.0 if v_cap_ahead < v_lim_cur - 0.1 else _CURVE_LOOKAHEAD_M
            v_cap_now = v_cap_ahead

    upcoming_v_cap_ratio = max(0.0, min(1.0, v_cap_now / v_max))
    v_lim_ratio = max(0.0, min(1.0, min(v_max, float(st.speed_limit)) / v_max))
    in_junc_f = 1.0 if st.in_junction else 0.0
    d_stop_ego = jerk_stopping_distance(float(st.v), float(st.a), float(st.a_min), 4.0, dt_ctrl=0.10)

    out = np.empty((EGO_FEAT_DIM,), dtype=np.float32)
    out[0] = v_norm
    out[1] = a_norm
    out[2] = d_junc_norm
    out[3] = eta_norm
    out[4] = is_l
    out[5] = is_s
    out[6] = is_r
    out[7] = upcoming_v_cap_ratio
    out[8] = v_lim_ratio
    out[9] = in_junc_f
    out[10:14] = np.asarray(b_A_i, dtype=np.float32)
    out[14:21] = np.asarray(b_T_i, dtype=np.float32)
    out[21] = float(max(0.0, min(1.0, p_yield_i)))
    out[22] = v_cap_now / 15.0
    out[23] = v_cap_ahead / 15.0
    out[24] = dist_sharp / _CURVE_LOOKAHEAD_M
    out[25] = max(-1.5, min(1.5, (float(st.v) - v_cap_now) / 10.0))
    out[26] = float(st.v) / 15.0
    out[27] = v_max / 15.0
    out[28] = abs(float(st.a_min)) / 6.0
    out[29] = max(0.0, min(60.0, d_stop_ego)) / 30.0
    return out


def build_parent_feature_vector(
    *,
    omega: float,
    b_A_j: np.ndarray,
    b_T_j: np.ndarray,
    p_overlap: float,
    tau_in_j: float,
    tau_out_j: float,
    tau_in_i: float,
    tau_out_i: float,
    edge_type: int,
    conflict_subtype: int = CONFLICT_SUBTYPE_NONE,
    d_enter_i: float = 0.0,
    d_exit_i: float = 0.0,
    d_stop_ego: float = 0.0,
    v_j_exit: float = 0.0,
    follow_gap_m: float = 0.0,
    follow_rel_v: float = 0.0,
    follow_a_j: float = 0.0,
) -> np.ndarray:
    """Encode one directed DBN parent belief message with exact conflict/follow geometry (`[34]`)."""
    b_a = np.asarray(b_A_j, dtype=np.float32)
    b_t = np.asarray(b_T_j, dtype=np.float32)

    e_delta = float(np.dot(b_t, _TIME_OFFSETS_NP))
    var_delta = float(np.dot(b_t, (_TIME_OFFSETS_NP - e_delta) ** 2))
    std_tau = math.sqrt(max(0.0, var_delta))

    e_tau_in_j = float(tau_in_j) + e_delta
    e_tau_out_j = float(tau_out_j) + e_delta
    ti_i = float(tau_in_i)
    to_i = float(tau_out_i)

    if edge_type == EDGE_TYPE_FOLLOW:
        ov_margin = e_tau_out_j - ti_i
        clear_gap_s = e_tau_out_j - ti_i
    else:
        ov_margin = min(e_tau_out_j, to_i) - max(e_tau_in_j, ti_i)
        clear_gap_s = e_tau_out_j - ti_i

    is_conf = 1.0 if edge_type == EDGE_TYPE_CONFLICT else 0.0
    is_foll = 1.0 if edge_type == EDGE_TYPE_FOLLOW else 0.0
    is_ped = 1.0 if edge_type == EDGE_TYPE_PEDESTRIAN else 0.0
    d_stp = max(0.0, float(d_stop_ego))

    if edge_type == EDGE_TYPE_FOLLOW:
        gap_clamped = max(0.0, min(90.0, float(follow_gap_m)))
        f_gap_norm = gap_clamped / 30.0
        f_inv_gap = 1.0 / (1.0 + gap_clamped / 8.0)
        f_rel_v = max(-1.5, min(1.5, float(follow_rel_v) / 15.0))
        d_ent_norm = 0.0
        d_ent_inv = 0.0
        d_ex_norm = 0.0
        stop_margin_norm = max(-2.5, min(4.0, (gap_clamped - d_stp) / 15.0))
        is_merging = 0.0
        is_diverging = 0.0
        v_j_exit_norm = 0.0
        f_a_j_norm = max(-1.5, min(1.5, float(follow_a_j) / 5.0))
    else:
        f_gap_norm = 0.0
        f_inv_gap = 0.0
        f_rel_v = 0.0
        de_i = float(d_enter_i)
        dx_i = float(d_exit_i)
        d_ent_norm = max(-0.5, min(3.0, de_i / 30.0))
        d_ent_inv = 1.0 / (1.0 + max(0.0, de_i) / 5.0)
        d_ex_norm = max(-0.5, min(3.0, dx_i / 30.0))
        stop_margin_norm = max(-2.5, min(4.0, (de_i - d_stp) / 15.0))
        is_merging = 1.0 if (edge_type == EDGE_TYPE_CONFLICT and conflict_subtype == CONFLICT_SUBTYPE_MERGING) else 0.0
        is_diverging = 1.0 if (edge_type == EDGE_TYPE_CONFLICT and conflict_subtype == CONFLICT_SUBTYPE_DIVERGING) else 0.0
        v_j_exit_norm = max(0.0, min(2.0, float(v_j_exit) / 15.0)) if edge_type == EDGE_TYPE_CONFLICT else 0.0
        f_a_j_norm = 0.0

    out = np.empty((PARENT_FEAT_DIM,), dtype=np.float32)
    out[0] = float(max(0.0, min(1.0, omega)))
    out[1:5] = b_a
    out[5:12] = b_t
    out[12] = float(max(0.0, min(1.0, p_overlap)))
    out[13] = max(-0.5, min(2.0, e_tau_in_j / 10.0))
    out[14] = max(-0.5, min(2.0, e_tau_out_j / 10.0))
    out[15] = min(2.0, std_tau / 2.0)
    out[16] = max(-0.5, min(2.0, ti_i / 10.0))
    out[17] = max(-0.5, min(2.0, to_i / 10.0))
    out[18] = max(-2.5, min(2.5, ov_margin / 2.0))
    out[19] = max(-2.0, min(2.5, clear_gap_s / 4.0))
    out[20] = is_conf
    out[21] = is_foll
    out[22] = is_ped
    out[23] = f_gap_norm
    out[24] = f_inv_gap
    out[25] = f_rel_v
    out[26] = d_ent_norm
    out[27] = d_ent_inv
    out[28] = d_ex_norm
    out[29] = stop_margin_norm
    out[30] = is_merging
    out[31] = is_diverging
    out[32] = v_j_exit_norm
    out[33] = f_a_j_norm
    return out


# =============================================================================
# Ragged Batch Packing for Fast Multi-Vehicle Inference & MAPPO Updates
# =============================================================================


@dataclass(frozen=True)
class PolicyBatch:
    """Ragged batch of `B` vehicle ego features and `M` directed DBN parent messages."""

    ego_feats: torch.Tensor      # float32 [B, EGO_FEAT_DIM]
    parent_feats: torch.Tensor   # float32 [M, PARENT_FEAT_DIM]
    parent_omegas: torch.Tensor  # float32 [M]
    parent_dst: torch.Tensor     # int64 [M] in 0..B-1


def pack_contexts_to_batch(
    contexts: Sequence[VehicleDBNContext],
    *,
    device: str | torch.device = "cpu",
) -> PolicyBatch:
    """Pack a sequence of `VehicleDBNContext` objects into contiguous ragged batch tensors."""
    n = len(contexts)
    if n == 0:
        return PolicyBatch(
            ego_feats=torch.zeros((0, EGO_FEAT_DIM), dtype=torch.float32, device=device),
            parent_feats=torch.zeros((0, PARENT_FEAT_DIM), dtype=torch.float32, device=device),
            parent_omegas=torch.zeros((0,), dtype=torch.float32, device=device),
            parent_dst=torch.zeros((0,), dtype=torch.long, device=device),
        )

    ego_arr = np.stack([c.ego_feat for c in contexts], axis=0)
    pf_list: list[np.ndarray] = []
    po_list: list[np.ndarray] = []
    pd_list: list[np.ndarray] = []

    for idx, ctx in enumerate(contexts):
        k = int(ctx.parent_feats.shape[0])
        if k > 0:
            pf_list.append(ctx.parent_feats)
            po_list.append(ctx.parent_omegas)
            pd_list.append(np.full((k,), idx, dtype=np.int64))

    if pf_list:
        pf_arr = np.concatenate(pf_list, axis=0)
        po_arr = np.concatenate(po_list, axis=0)
        pd_arr = np.concatenate(pd_list, axis=0)
    else:
        pf_arr = np.zeros((0, PARENT_FEAT_DIM), dtype=np.float32)
        po_arr = np.zeros((0,), dtype=np.float32)
        pd_arr = np.zeros((0,), dtype=np.int64)

    return PolicyBatch(
        ego_feats=torch.from_numpy(ego_arr).to(device=device, dtype=torch.float32),
        parent_feats=torch.from_numpy(pf_arr).to(device=device, dtype=torch.float32),
        parent_omegas=torch.from_numpy(po_arr).to(device=device, dtype=torch.float32),
        parent_dst=torch.from_numpy(pd_arr).to(device=device, dtype=torch.long),
    )


# =============================================================================
# Edge-Type-Separated Pooling Trunk & Separate Actor-Critic DBNWeavingPolicy
# =============================================================================


class _EdgeTypeBranch(nn.Module):
    """Single edge-type omega-gated attention + omega-gated max-pool branch."""

    def __init__(self, parent_dim: int, d_ego: int, d_msg: int, d_max: int) -> None:
        super().__init__()
        self.d_msg = int(d_msg)
        self.d_max = int(d_max)
        self.parent_encoder = nn.Sequential(
            nn.Linear(parent_dim, d_msg),
            nn.LayerNorm(d_msg),
            nn.SiLU(),
            nn.Linear(d_msg, d_msg),
            nn.SiLU(),
        )
        self.att_net = nn.Sequential(
            nn.Linear(d_ego + d_msg, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        self.max_proj = nn.Linear(d_msg, d_max)

    def forward(
        self,
        h_ego: torch.Tensor,
        parent_feats: torch.Tensor,
        omega_branch: torch.Tensor,
        parent_dst: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool messages strictly weighted by `omega_branch` (bit-for-bit 0 when all `omega_branch == 0`)."""
        bsz = int(h_ego.shape[0])
        device = h_ego.device
        dtype = h_ego.dtype
        ctx_att = torch.zeros((bsz, self.d_msg), dtype=dtype, device=device)
        ctx_max = torch.zeros((bsz, self.d_max), dtype=dtype, device=device)

        if int(parent_feats.shape[0]) == 0:
            return ctx_att, ctx_max

        m_parent = self.parent_encoder(parent_feats)

        # Exact Noisy-OR existence gate: 1 - prod_e (1 - omega_e); identically 0 when all omega_branch==0
        log_surv = torch.log((1.0 - omega_branch.clamp(0.0, 1.0 - 1e-6)).clamp_min(1e-6))
        sum_log_surv = torch.zeros((bsz,), dtype=dtype, device=device)
        sum_log_surv.index_add_(0, parent_dst, log_surv)
        gate = (1.0 - torch.exp(sum_log_surv)).clamp(0.0, 1.0)

        att_in = torch.cat([h_ego[parent_dst], m_parent], dim=-1)
        att_logits = self.att_net(att_in).squeeze(-1)
        raw_score = omega_branch * F.softplus(att_logits)

        score_sum = torch.zeros((bsz,), dtype=dtype, device=device)
        score_sum.index_add_(0, parent_dst, raw_score)
        att_w = raw_score / score_sum[parent_dst].clamp_min(1e-6)

        pooled_att = torch.zeros((bsz, self.d_msg), dtype=dtype, device=device)
        pooled_att.index_add_(0, parent_dst, att_w.unsqueeze(-1) * m_parent)
        ctx_att = gate.unsqueeze(-1) * pooled_att

        max_cand = omega_branch.unsqueeze(-1) * F.relu(self.max_proj(m_parent))
        ctx_max.scatter_reduce_(
            0,
            parent_dst.unsqueeze(-1).expand(-1, self.d_max),
            max_cand,
            reduce="amax",
            include_self=True,
        )
        return ctx_att, ctx_max


class _EdgeTypeSeparatedTrunk(nn.Module):
    """Independent trunk with own ego encoder, 3 edge-type pooling branches, and scalar MLP head."""

    def __init__(
        self,
        ego_dim: int,
        parent_dim: int,
        d_ego: int,
        d_msg: int,
        d_max: int,
        d_hidden: int,
    ) -> None:
        super().__init__()
        self.ego_encoder = nn.Sequential(
            nn.Linear(ego_dim, d_ego),
            nn.LayerNorm(d_ego),
            nn.SiLU(),
            nn.Linear(d_ego, d_ego),
            nn.LayerNorm(d_ego),
            nn.SiLU(),
        )
        self.conflict_branch = _EdgeTypeBranch(parent_dim, d_ego, d_msg, d_max)
        self.follow_branch = _EdgeTypeBranch(parent_dim, d_ego, d_msg, d_max)
        self.pedestrian_branch = _EdgeTypeBranch(parent_dim, d_ego, d_msg, d_max)

        fused_dim = d_ego + 3 * (d_msg + d_max)
        self.head_mlp = nn.Sequential(
            nn.Linear(fused_dim, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )

    def encode_fused(
        self,
        ego_feats: torch.Tensor,
        parent_feats: torch.Tensor,
        parent_omegas: torch.Tensor,
        parent_dst: torch.Tensor,
    ) -> torch.Tensor:
        h_ego = self.ego_encoder(ego_feats)
        m = int(parent_feats.shape[0])
        if m > 0:
            omega = parent_omegas.clamp(0.0, 1.0)
            # Edge-type one-hot columns are at indices [20:23] = (CONFLICT, FOLLOW, PEDESTRIAN)
            etype_idx = torch.argmax(parent_feats[:, 20:23], dim=-1)
            w_conf = omega * (etype_idx == 0).to(dtype=omega.dtype)
            w_foll = omega * (etype_idx == 1).to(dtype=omega.dtype)
            w_ped = omega * (etype_idx == 2).to(dtype=omega.dtype)
        else:
            w_conf = parent_omegas
            w_foll = parent_omegas
            w_ped = parent_omegas

        att_c, max_c = self.conflict_branch(h_ego, parent_feats, w_conf, parent_dst)
        att_f, max_f = self.follow_branch(h_ego, parent_feats, w_foll, parent_dst)
        att_p, max_p = self.pedestrian_branch(h_ego, parent_feats, w_ped, parent_dst)
        return torch.cat([h_ego, att_c, max_c, att_f, max_f, att_p, max_p], dim=-1)

    def forward(
        self,
        ego_feats: torch.Tensor,
        parent_feats: torch.Tensor,
        parent_omegas: torch.Tensor,
        parent_dst: torch.Tensor,
    ) -> torch.Tensor:
        fused = self.encode_fused(ego_feats, parent_feats, parent_omegas, parent_dst)
        return self.head_mlp(fused).squeeze(-1)


class DBNWeavingPolicy(nn.Module):
    """v2.2 DBN-conditioned actor-critic continuous weaving policy (~109K params).

    Features:
    - Completely separate Actor and Critic trunks (zero shared encoder weights).
    - Edge-type-separated pooling (`CONFLICT`, `FOLLOW`, `PEDESTRIAN`) with exact Noisy-OR
      omega gating (bit-for-bit zero cross-agent bypass under `ablation="empty_edges"`).
    - Strict versioned checkpoint loading (fails loudly on incompatible v2.0/v2.1 weights).
    """

    def __init__(
        self,
        ego_dim: int = EGO_FEAT_DIM,
        parent_dim: int = PARENT_FEAT_DIM,
        d_ego: int = 64,
        d_msg: int = 40,
        d_max: int = 20,
        d_hidden: int = 96,
        init_log_std: float = -1.2,
    ) -> None:
        super().__init__()
        if int(ego_dim) != EGO_FEAT_DIM or int(parent_dim) != PARENT_FEAT_DIM:
            raise ValueError(
                f"DBNWeavingPolicy ({POLICY_SCHEMA_VERSION}) requires ego_dim={EGO_FEAT_DIM}, "
                f"parent_dim={PARENT_FEAT_DIM}; got ego_dim={ego_dim}, parent_dim={parent_dim}."
            )
        self.ego_dim = int(ego_dim)
        self.parent_dim = int(parent_dim)
        self.d_ego = int(d_ego)
        self.d_msg = int(d_msg)
        self.d_max = int(d_max)
        self.d_hidden = int(d_hidden)

        # Completely separate Actor & Critic encoders + heads (zero shared weights!)
        self.actor_branch = _EdgeTypeSeparatedTrunk(
            self.ego_dim, self.parent_dim, self.d_ego, self.d_msg, self.d_max, self.d_hidden
        )
        self.critic_branch = _EdgeTypeSeparatedTrunk(
            self.ego_dim, self.parent_dim, self.d_ego, self.d_msg, self.d_max, self.d_hidden
        )
        self.log_std = nn.Parameter(torch.full((1,), float(init_log_std), dtype=torch.float32))
        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.actor_branch.head_mlp[-1].weight, mean=0.0, std=0.02)
            nn.init.constant_(self.actor_branch.head_mlp[-1].bias, 0.15)
            nn.init.normal_(self.critic_branch.head_mlp[-1].weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.critic_branch.head_mlp[-1].bias)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict[str, Any]:
        return {
            "schema_version": POLICY_SCHEMA_VERSION,
            "separate_actor_critic": True,
            "edge_type_separated_pooling": True,
            "ego_dim": self.ego_dim,
            "parent_dim": self.parent_dim,
            "d_ego": self.d_ego,
            "d_msg": self.d_msg,
            "d_max": self.d_max,
            "d_hidden": self.d_hidden,
            "num_parameters": self.num_parameters,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False):  # type: ignore[override]
        """Fail loudly with structured diagnostics on incompatible v2.0/v2.1 checkpoint dimensions/schema."""
        if not strict:
            raise ValueError("DBNWeavingPolicy.load_state_dict forbids strict=False (zero silent partial loads).")
        w_actor_ego = state_dict.get("actor_branch.ego_encoder.0.weight")
        w_actor_conf = state_dict.get("actor_branch.conflict_branch.parent_encoder.0.weight")
        expected_ego = (self.d_ego, self.ego_dim)
        expected_par = (self.d_msg, self.parent_dim)
        if w_actor_ego is None or tuple(w_actor_ego.shape) != expected_ego:
            got = None if w_actor_ego is None else tuple(w_actor_ego.shape)
            msg = (
                f"Incompatible DBNWeavingPolicy checkpoint ({POLICY_SCHEMA_VERSION} separate Actor/Critic required): "
                f"actor_branch.ego_encoder.0.weight expected shape {expected_ego}, got {got}. "
                "Legacy v2.0/v2.1 checkpoints cannot be loaded silently; train a v2.2 policy checkpoint."
            )
            logger.error(msg)
            raise ValueError(msg)
        if w_actor_conf is None or tuple(w_actor_conf.shape) != expected_par:
            got = None if w_actor_conf is None else tuple(w_actor_conf.shape)
            msg = (
                f"Incompatible DBNWeavingPolicy checkpoint ({POLICY_SCHEMA_VERSION} required): "
                f"actor_branch.conflict_branch.parent_encoder.0.weight expected shape {expected_par}, got {got}."
            )
            logger.error(msg)
            raise ValueError(msg)
        return super().load_state_dict(state_dict, strict=True, assign=assign)

    def encode_fused(
        self,
        ego_feats: torch.Tensor,
        parent_feats: torch.Tensor,
        parent_omegas: torch.Tensor,
        parent_dst: torch.Tensor,
    ) -> torch.Tensor:
        """Return actor trunk fused representation `[B, d_ego + 3*(d_msg + d_max)]`."""
        return self.actor_branch.encode_fused(ego_feats, parent_feats, parent_omegas, parent_dst)

    def forward(
        self,
        ego_feats: torch.Tensor,
        parent_feats: torch.Tensor,
        parent_omegas: torch.Tensor,
        parent_dst: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward separate actor & critic passes returning `(raw_mu [B], std [B], value [B])`."""
        bsz = int(ego_feats.shape[0])
        if bsz == 0:
            z = torch.zeros((0,), dtype=ego_feats.dtype, device=ego_feats.device)
            return z, z, z

        raw_mu = self.actor_branch(ego_feats, parent_feats, parent_omegas, parent_dst).clamp(-4.0, 4.0)
        std = torch.exp(self.log_std.clamp(-2.8, -0.1)).expand(bsz)
        value = self.critic_branch(ego_feats, parent_feats, parent_omegas, parent_dst)
        return raw_mu, std, value

    def forward_batch(self, batch: PolicyBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward(batch.ego_feats, batch.parent_feats, batch.parent_omegas, batch.parent_dst)

    def sample_action(
        self,
        batch: PolicyBatch,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or take deterministic mean of) squashed action `u in (-1, 1)`."""
        raw_mu, std, value = self.forward_batch(batch)
        if raw_mu.numel() == 0:
            z = raw_mu
            return z, z, z, value

        dist = torch.distributions.Normal(raw_mu, std)
        raw_z = raw_mu if deterministic else dist.rsample()
        u_act = torch.tanh(raw_z)
        log_prob = dist.log_prob(raw_z) - torch.log((1.0 - u_act * u_act).clamp_min(1e-6))
        return u_act, raw_z, log_prob, value

    def evaluate_actions(
        self,
        batch: PolicyBatch,
        raw_z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate `(log_prob [B], entropy [B], value [B])` for MAPPO minibatch updates."""
        raw_mu, std, value = self.forward_batch(batch)
        dist = torch.distributions.Normal(raw_mu, std)
        u_act = torch.tanh(raw_z)
        log_prob = dist.log_prob(raw_z) - torch.log((1.0 - u_act * u_act).clamp_min(1e-6))
        entropy = dist.entropy()
        return log_prob, entropy, value


__all__ = [
    "DBNWeavingPolicy",
    "EGO_FEAT_DIM",
    "PARENT_FEAT_DIM",
    "POLICY_SCHEMA_VERSION",
    "ParentBeliefMessage",
    "PolicyBatch",
    "VehicleDBNContext",
    "accel_to_norm_action",
    "build_ego_feature_vector",
    "build_parent_feature_vector",
    "norm_action_to_accel",
    "norm_action_to_accel_torch",
    "pack_contexts_to_batch",
]
