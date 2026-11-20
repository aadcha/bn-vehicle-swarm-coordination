"""Compact DBN-Conditioned Continuous Weaving Policy (~62K params) & causal feature packing.

Strict causal coupling (Auditor Gate I-D2):
- Ego features (`EGO_FEAT_DIM = 22`) contain ONLY ego kinematics, static ego route/curve
  properties, and ego DBN posteriors `(b_A_i, b_T_i, p_yield_i)` — ZERO raw neighbor state.
- Parent belief messages (`PARENT_FEAT_DIM = 26`) come strictly from directed DBN parents
  `j in Pa_{G_t}(i)` (`CONFLICT`, `FOLLOW`, `PEDESTRIAN`) and are aggregated via a
  permutation-invariant Noisy-OR omega-gated attention + omega-gated max pool.
- When `ablation="empty_edges"` sets `omega_{j->i}^t = 0`, ALL cross-vehicle parent inputs
  become identically zero bit-for-bit (zero DBN bypass).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nextgen.dbn.cpd import N_ACTION
from nextgen.dbn.graph import (
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN,
    N_TIME_BINS,
    R_COMM_DEFAULT_M,
    TIME_BIN_OFFSETS_S,
    movement_curve_speed_mps,
)
from nextgen.env.network import Movement
from nextgen.env.simulator import VehicleV2VState

EGO_FEAT_DIM: int = 22
PARENT_FEAT_DIM: int = 26

_TIME_OFFSETS_NP: np.ndarray = np.asarray(TIME_BIN_OFFSETS_S, dtype=np.float32)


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
    r_comm_m: float = R_COMM_DEFAULT_M,
) -> np.ndarray:
    """Encode strictly ego kinematics + static ego route cap + ego DBN posteriors (`[22]`).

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

    v_mov_cap = movement_curve_speed_mps(upcoming_mov, st.v_max) if upcoming_mov is not None else v_max
    upcoming_v_cap_ratio = max(0.0, min(1.0, v_mov_cap / v_max))
    v_lim_ratio = max(0.0, min(1.0, min(v_max, float(st.speed_limit)) / v_max))
    in_junc_f = 1.0 if st.in_junction else 0.0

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
    follow_gap_m: float = 0.0,
    follow_rel_v: float = 0.0,
) -> np.ndarray:
    """Encode one directed DBN parent belief message (`[26]`)."""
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

    if edge_type == EDGE_TYPE_FOLLOW:
        gap_clamped = max(0.0, min(90.0, float(follow_gap_m)))
        f_gap_norm = gap_clamped / 30.0
        f_inv_gap = 1.0 / (1.0 + gap_clamped / 8.0)
        f_rel_v = max(-1.5, min(1.5, float(follow_rel_v) / 15.0))
    else:
        f_gap_norm = 0.0
        f_inv_gap = 0.0
        f_rel_v = 0.0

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
# Compact DBN-Conditioned Continuous Weaving Policy (Actor-Critic for MAPPO)
# =============================================================================


class DBNWeavingPolicy(nn.Module):
    """Compact (~62K param) DBN-conditioned actor-critic continuous weaving policy.

    Outputs a squashed Gaussian (`TanhNormal`) distribution over normalized longitudinal
    acceleration `u in (-1, 1)` (mapped bijectively to `[a_min, a_max]` with `0 -> 0`),
    plus scalar state-value estimate `V_theta`.
    """

    def __init__(
        self,
        ego_dim: int = EGO_FEAT_DIM,
        parent_dim: int = PARENT_FEAT_DIM,
        d_ego: int = 64,
        d_msg: int = 64,
        d_max: int = 32,
        d_hidden: int = 96,
        init_log_std: float = -1.2,
    ) -> None:
        super().__init__()
        self.ego_dim = int(ego_dim)
        self.parent_dim = int(parent_dim)
        self.d_ego = int(d_ego)
        self.d_msg = int(d_msg)
        self.d_max = int(d_max)
        self.d_hidden = int(d_hidden)

        # 1. Ego kinematic + ego DBN belief encoder
        self.ego_encoder = nn.Sequential(
            nn.Linear(self.ego_dim, self.d_ego),
            nn.LayerNorm(self.d_ego),
            nn.SiLU(),
            nn.Linear(self.d_ego, self.d_ego),
            nn.LayerNorm(self.d_ego),
            nn.SiLU(),
        )

        # 2. Directed DBN parent belief encoder + Noisy-OR omega-gated permutation-invariant pool
        self.parent_encoder = nn.Sequential(
            nn.Linear(self.parent_dim, self.d_msg),
            nn.LayerNorm(self.d_msg),
            nn.SiLU(),
            nn.Linear(self.d_msg, self.d_msg),
            nn.SiLU(),
        )
        self.att_net = nn.Sequential(
            nn.Linear(self.d_ego + self.d_msg, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.max_proj = nn.Linear(self.d_msg, self.d_max)

        fused_dim = self.d_ego + self.d_msg + self.d_max

        # 3. Actor trunk -> raw Gaussian mean (squashed through tanh to (-1, 1))
        self.actor_trunk = nn.Sequential(
            nn.Linear(fused_dim, self.d_hidden),
            nn.LayerNorm(self.d_hidden),
            nn.SiLU(),
            nn.Linear(self.d_hidden, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.full((1,), float(init_log_std), dtype=torch.float32))

        # 4. Critic trunk -> scalar value estimate V_theta
        self.critic_trunk = nn.Sequential(
            nn.Linear(fused_dim, self.d_hidden),
            nn.LayerNorm(self.d_hidden),
            nn.SiLU(),
            nn.Linear(self.d_hidden, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            # Gentle small output initialization so initial actions start smooth near cruise
            nn.init.normal_(self.actor_trunk[-1].weight, mean=0.0, std=0.02)
            nn.init.constant_(self.actor_trunk[-1].bias, 0.15)
            nn.init.normal_(self.critic_trunk[-1].weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.critic_trunk[-1].bias)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict[str, Any]:
        return {
            "ego_dim": self.ego_dim,
            "parent_dim": self.parent_dim,
            "d_ego": self.d_ego,
            "d_msg": self.d_msg,
            "d_max": self.d_max,
            "d_hidden": self.d_hidden,
            "num_parameters": self.num_parameters,
        }

    def encode_fused(
        self,
        ego_feats: torch.Tensor,
        parent_feats: torch.Tensor,
        parent_omegas: torch.Tensor,
        parent_dst: torch.Tensor,
    ) -> torch.Tensor:
        """Compute fused `[B, d_ego + d_msg + d_max]` state representation with strict omega gating."""
        bsz = int(ego_feats.shape[0])
        device = ego_feats.device
        dtype = ego_feats.dtype

        h_ego = self.ego_encoder(ego_feats)  # [B, d_ego]
        ctx_att = torch.zeros((bsz, self.d_msg), dtype=dtype, device=device)
        ctx_max = torch.zeros((bsz, self.d_max), dtype=dtype, device=device)

        m = int(parent_feats.shape[0])
        if m > 0:
            omega = parent_omegas.clamp(0.0, 1.0)
            m_parent = self.parent_encoder(parent_feats)  # [M, d_msg]

            # Exact Noisy-OR existence gate: 1 - prod_e (1 - omega_e); identically 0 when all omega==0
            log_surv = torch.log((1.0 - omega.clamp(0.0, 1.0 - 1e-6)).clamp_min(1e-6))
            sum_log_surv = torch.zeros((bsz,), dtype=dtype, device=device)
            sum_log_surv.index_add_(0, parent_dst, log_surv)
            gate = (1.0 - torch.exp(sum_log_surv)).clamp(0.0, 1.0)

            # Multiplicatively omega-weighted attention scores (identically 0 when omega==0)
            att_in = torch.cat([h_ego[parent_dst], m_parent], dim=-1)
            att_logits = self.att_net(att_in).squeeze(-1)
            raw_score = omega * F.softplus(att_logits)

            score_sum = torch.zeros((bsz,), dtype=dtype, device=device)
            score_sum.index_add_(0, parent_dst, raw_score)
            att_w = raw_score / score_sum[parent_dst].clamp_min(1e-6)

            pooled_att = torch.zeros((bsz, self.d_msg), dtype=dtype, device=device)
            pooled_att.index_add_(0, parent_dst, att_w.unsqueeze(-1) * m_parent)
            ctx_att = gate.unsqueeze(-1) * pooled_att

            # Multiplicatively omega-gated max pool (non-negative ReLU features -> identically 0 when omega==0)
            max_cand = omega.unsqueeze(-1) * F.relu(self.max_proj(m_parent))
            ctx_max.scatter_reduce_(
                0,
                parent_dst.unsqueeze(-1).expand(-1, self.d_max),
                max_cand,
                reduce="amax",
                include_self=True,
            )

        return torch.cat([h_ego, ctx_att, ctx_max], dim=-1)

    def forward(
        self,
        ego_feats: torch.Tensor,
        parent_feats: torch.Tensor,
        parent_omegas: torch.Tensor,
        parent_dst: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward actor-critic pass returning `(raw_mu [B], std [B], value [B])`."""
        bsz = int(ego_feats.shape[0])
        if bsz == 0:
            z = torch.zeros((0,), dtype=ego_feats.dtype, device=ego_feats.device)
            return z, z, z

        fused = self.encode_fused(ego_feats, parent_feats, parent_omegas, parent_dst)
        raw_mu = self.actor_trunk(fused).squeeze(-1).clamp(-4.0, 4.0)
        std = torch.exp(self.log_std.clamp(-2.8, -0.1)).expand(bsz)
        value = self.critic_trunk(fused).squeeze(-1)
        return raw_mu, std, value

    def forward_batch(self, batch: PolicyBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward(batch.ego_feats, batch.parent_feats, batch.parent_omegas, batch.parent_dst)

    def sample_action(
        self,
        batch: PolicyBatch,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or take deterministic mean of) squashed action `u in (-1, 1)`.

        Returns `(u_action [B], raw_z [B], log_prob [B], value [B])`.
        """
        raw_mu, std, value = self.forward_batch(batch)
        if raw_mu.numel() == 0:
            z = raw_mu
            return z, z, z, value

        dist = torch.distributions.Normal(raw_mu, std)
        if deterministic:
            raw_z = raw_mu
        else:
            raw_z = dist.rsample()
        u_act = torch.tanh(raw_z)
        # Exact TanhNormal change-of-variables log density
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
        # Base Gaussian entropy (clean monotone exploration proxy)
        entropy = dist.entropy()
        return log_prob, entropy, value


__all__ = [
    "DBNWeavingPolicy",
    "EGO_FEAT_DIM",
    "PARENT_FEAT_DIM",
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
