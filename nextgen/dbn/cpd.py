"""Explicit Dynamic Bayesian Network CPDs and exact differentiable DAG belief propagation.

Latent discrete variables per agent `i` at step `t`:
- Action/intent `A_i^t in {ACCEL, CRUISE, YIELD, BRAKE}` (`N_ACTION = 4`)
- Arrival-time shift `T_i^t in {0, ..., 6}` (`N_TIME_BINS = 7`, offsets `[-1.2..+4.5] s`)
- Binary conflict-yield indicator `Y_i^t in {0, 1}` (Generalized Noisy-OR over DAG parents)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Any, Literal

import numpy as np
import torch

from nextgen.dbn.graph import (
    DirectedDBNGraph,
    N_TIME_BINS,
    TIME_BIN_OFFSETS_S,
)

N_ACTION: int = 4
ACTION_ACCEL: int = 0
ACTION_CRUISE: int = 1
ACTION_YIELD: int = 2
ACTION_BRAKE: int = 3
ACTION_NAMES: tuple[str, ...] = ("ACCEL", "CRUISE", "YIELD", "BRAKE")

AblationMode = Literal["none", "empty_edges", "uniform_cpd", "shuffled_parents"]
VALID_ABLATION_MODES: tuple[str, ...] = ("none", "empty_edges", "uniform_cpd", "shuffled_parents")


def _tensor_to_safe_list(t: torch.Tensor, decimals: int = 6) -> Any:
    """Convert tensor to a nested Python list safe for `json.dumps(..., allow_nan=False)`."""
    arr = t.detach().cpu().numpy()

    def _conv(obj: Any) -> Any:
        if isinstance(obj, list):
            return [_conv(x) for x in obj]
        val = float(obj)
        if math.isinf(val):
            return "inf" if val > 0.0 else "-inf"
        if math.isnan(val):
            return "nan"
        return round(val, decimals)

    return _conv(arr.tolist())


@dataclass(frozen=True)
class IntersectionDBNState:
    """Complete explicit parameterization `(G_t, Theta_t)` of one intersection DBN."""

    junction_id: str
    timestamp: float
    graph: DirectedDBNGraph

    priority: torch.Tensor              # [N] (+inf for pedestrians)
    priority_finite: torch.Tensor       # [N] finite differentiable lane-monotone priority
    priority_residual: torch.Tensor     # [N] bounded learned residual over priority anchor
    edge_probs: torch.Tensor            # [E] omega_{j->i}^t in [0, 1]
    prev_edge_probs: torch.Tensor       # [E] omega_{j->i}^{t-1} in [0, 1]

    temporal_A_cpd: torch.Tensor        # [N, 4, 4] P(A_i^t | A_i^{t-1}, o_i^t)
    temporal_T_cpd: torch.Tensor        # [N, 7, 7] P(T_i^t | T_i^{t-1}, o_i^t)
    obs_A_lik: torch.Tensor             # [N, 4]    P(o_i^t | A_i^t)
    obs_T_lik: torch.Tensor             # [N, 7]    P(o_i^t | T_i^t)
    pair_A_cpd: torch.Tensor            # [E, 4, 4] P(A_i^t | A_j^t, E_{j->i}^t=1, g_{ij}^t)
    pair_T_shift_cpd: torch.Tensor      # [E, 7, 7] P(T_i^t | T_j^t, E_{j->i}^t=1, g_{ij}^t)
    leak_yield: torch.Tensor            # [N]       lambda_{0,i}^t in (0, 1)

    def to_inspectable_dict(self) -> dict[str, Any]:
        """Serialize the DBN graph structure and every CPD tensor to a JSON-safe dict."""
        return {
            "junction_id": self.junction_id,
            "timestamp": round(float(self.timestamp), 4),
            "action_names": list(ACTION_NAMES),
            "time_bin_offsets_s": list(TIME_BIN_OFFSETS_S),
            "graph": self.graph.to_inspectable_dict(),
            "priority": _tensor_to_safe_list(self.priority, 5),
            "edge_probs": _tensor_to_safe_list(self.edge_probs, 5),
            "prev_edge_probs": _tensor_to_safe_list(self.prev_edge_probs, 5),
            "temporal_A_cpd": _tensor_to_safe_list(self.temporal_A_cpd, 5),
            "temporal_T_cpd": _tensor_to_safe_list(self.temporal_T_cpd, 5),
            "obs_A_lik": _tensor_to_safe_list(self.obs_A_lik, 5),
            "obs_T_lik": _tensor_to_safe_list(self.obs_T_lik, 5),
            "pair_A_cpd": _tensor_to_safe_list(self.pair_A_cpd, 5),
            "pair_T_shift_cpd": _tensor_to_safe_list(self.pair_T_shift_cpd, 5),
            "leak_yield": _tensor_to_safe_list(self.leak_yield, 5),
        }


@dataclass(frozen=True)
class IntersectionDBNPosteriors:
    """Normalized DBN posteriors and exact pairwise conflict risk after topological inference."""

    junction_id: str
    timestamp: float
    node_ids: tuple[str, ...]
    topological_order: tuple[int, ...]
    ablation: AblationMode

    b_A_prior: torch.Tensor             # [N, 4] post-temporal + local obs update
    b_T_prior: torch.Tensor             # [N, 7] post-temporal + local obs update
    b_A: torch.Tensor                   # [N, 4] final posterior b(A_i^t)
    b_T: torch.Tensor                   # [N, 7] final posterior b(T_i^t)
    p_yield: torch.Tensor               # [N]    Generalized Noisy-OR yield posterior
    edge_probs_used: torch.Tensor       # [E]    effective omega_{j->i}^t used during inference
    p_overlap: torch.Tensor             # [E]    exact 2D conflict-overlap prob p_overlap(j -> i)
    edge_risk: torch.Tensor             # [E]    omega_{j->i}^t * p_overlap(j -> i)
    expected_time_shift_s: torch.Tensor # [N]    E[Delta t_i | b(T_i^t)] in seconds

    def to_inspectable_dict(self) -> dict[str, Any]:
        """Serialize inferred posteriors and per-edge conflict risk to a JSON-safe dict."""
        return {
            "junction_id": self.junction_id,
            "timestamp": round(float(self.timestamp), 4),
            "ablation": self.ablation,
            "action_names": list(ACTION_NAMES),
            "time_bin_offsets_s": list(TIME_BIN_OFFSETS_S),
            "node_ids": list(self.node_ids),
            "topological_order": [self.node_ids[i] for i in self.topological_order],
            "b_A_prior": _tensor_to_safe_list(self.b_A_prior, 5),
            "b_T_prior": _tensor_to_safe_list(self.b_T_prior, 5),
            "b_A": _tensor_to_safe_list(self.b_A, 5),
            "b_T": _tensor_to_safe_list(self.b_T, 5),
            "p_yield": _tensor_to_safe_list(self.p_yield, 5),
            "edge_probs_used": _tensor_to_safe_list(self.edge_probs_used, 5),
            "p_overlap": _tensor_to_safe_list(self.p_overlap, 5),
            "edge_risk": _tensor_to_safe_list(self.edge_risk, 5),
            "expected_time_shift_s": _tensor_to_safe_list(self.expected_time_shift_s, 4),
        }


@dataclass
class DBNBeliefCache:
    """Strictly causal temporal belief, waiting-age, and GRU hidden state cache keyed by ID."""

    prev_b_A: dict[str, torch.Tensor] = field(default_factory=dict)
    prev_b_T: dict[str, torch.Tensor] = field(default_factory=dict)
    prev_edge_prob: dict[tuple[str, str], torch.Tensor] = field(default_factory=dict)
    prev_hidden: dict[str, torch.Tensor] = field(default_factory=dict)
    prev_junction: dict[str, str] = field(default_factory=dict)
    waiting_age_s: dict[str, float] = field(default_factory=dict)
    last_wait_ts: dict[str, float] = field(default_factory=dict)

    def reset(self) -> None:
        self.prev_b_A.clear()
        self.prev_b_T.clear()
        self.prev_edge_prob.clear()
        self.prev_hidden.clear()
        self.prev_junction.clear()
        self.waiting_age_s.clear()
        self.last_wait_ts.clear()

    def detach(self) -> None:
        """Detach cached tensors in-place at truncated-BPTT boundaries."""
        self.prev_b_A = {k: v.detach() for k, v in self.prev_b_A.items()}
        self.prev_b_T = {k: v.detach() for k, v in self.prev_b_T.items()}
        self.prev_edge_prob = {k: v.detach() for k, v in self.prev_edge_prob.items()}
        self.prev_hidden = {k: v.detach() for k, v in self.prev_hidden.items()}

    def update_waiting_ages(self, v2v_states: Mapping[str, Any], timestamp: float) -> dict[str, float]:
        """Update per-vehicle waiting-age timers for non-starving priority anchoring."""
        t_now = float(timestamp)
        for vid, st in v2v_states.items():
            t_prev = self.last_wait_ts.get(vid)
            dt = max(0.0, t_now - t_prev) if t_prev is not None else 0.0
            self.last_wait_ts[vid] = t_now
            v_nom = max(2.0, min(float(st.v_max), float(st.speed_limit)))
            d_junc = float(st.dist_to_junction)
            if math.isfinite(d_junc) and -2.0 <= d_junc <= 35.0 and float(st.v) < 0.35 * v_nom:
                self.waiting_age_s[vid] = self.waiting_age_s.get(vid, 0.0) + dt
            elif float(st.v) > 0.65 * v_nom or not math.isfinite(d_junc) or d_junc < -4.0:
                self.waiting_age_s[vid] = 0.0
            else:
                self.waiting_age_s.setdefault(vid, 0.0)
        return self.waiting_age_s

    def prune(self, active_ids: set[str]) -> None:
        """Drop departed vehicles and edges so long episodes stay O(active)."""
        self.prev_b_A = {k: v for k, v in self.prev_b_A.items() if k in active_ids}
        self.prev_b_T = {k: v for k, v in self.prev_b_T.items() if k in active_ids}
        self.prev_hidden = {k: v for k, v in self.prev_hidden.items() if k in active_ids}
        self.prev_junction = {k: v for k, v in self.prev_junction.items() if k in active_ids}
        self.waiting_age_s = {k: v for k, v in self.waiting_age_s.items() if k in active_ids}
        self.last_wait_ts = {k: v for k, v in self.last_wait_ts.items() if k in active_ids}
        self.prev_edge_prob = {
            k: v for k, v in self.prev_edge_prob.items() if k[0] in active_ids and k[1] in active_ids
        }


def _deterministic_derangement(n: int, seed: int) -> list[int]:
    """Return a deterministic permutation of `0..n-1` with no fixed points (for `n >= 2`)."""
    if n <= 1:
        return list(range(n))
    rng = np.random.default_rng(int(seed) + 7919 * n)
    perm = rng.permutation(n).tolist()
    # Swap any fixed point with its cyclic neighbor so shuffled-parents never accidentally keeps self.
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    return perm


def _empty_posteriors(
    state: IntersectionDBNState,
    ablation: AblationMode,
    dtype: torch.dtype,
    device: torch.device,
) -> IntersectionDBNPosteriors:
    empty_a = torch.zeros((0, N_ACTION), dtype=dtype, device=device)
    empty_t = torch.zeros((0, N_TIME_BINS), dtype=dtype, device=device)
    empty_n = torch.zeros((0,), dtype=dtype, device=device)
    empty_e = torch.zeros((0,), dtype=dtype, device=device)
    return IntersectionDBNPosteriors(
        junction_id=state.junction_id,
        timestamp=state.timestamp,
        node_ids=(),
        topological_order=(),
        ablation=ablation,
        b_A_prior=empty_a,
        b_T_prior=empty_t,
        b_A=empty_a,
        b_T=empty_t,
        p_yield=empty_n,
        edge_probs_used=empty_e,
        p_overlap=empty_e,
        edge_risk=empty_e,
        expected_time_shift_s=empty_n,
    )


def _select_ablation_params(
    state: IntersectionDBNState,
    ablation: AblationMode,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Return effective CPD and edge-probability tensors for `ablation` without mutating `state`."""
    if ablation == "empty_edges":
        return (
            state.temporal_A_cpd,
            state.temporal_T_cpd,
            state.obs_A_lik,
            state.obs_T_lik,
            state.pair_A_cpd,
            state.pair_T_shift_cpd,
            state.leak_yield,
            torch.zeros_like(state.edge_probs),
        )
    if ablation == "uniform_cpd":
        return (
            torch.full_like(state.temporal_A_cpd, 1.0 / N_ACTION),
            torch.full_like(state.temporal_T_cpd, 1.0 / N_TIME_BINS),
            torch.full_like(state.obs_A_lik, 1.0 / N_ACTION),
            torch.full_like(state.obs_T_lik, 1.0 / N_TIME_BINS),
            torch.full_like(state.pair_A_cpd, 1.0 / N_ACTION),
            torch.full_like(state.pair_T_shift_cpd, 1.0 / N_TIME_BINS),
            torch.full_like(state.leak_yield, 0.5),
            torch.full_like(state.edge_probs, 0.5),
        )
    return (
        state.temporal_A_cpd,
        state.temporal_T_cpd,
        state.obs_A_lik,
        state.obs_T_lik,
        state.pair_A_cpd,
        state.pair_T_shift_cpd,
        state.leak_yield,
        state.edge_probs,
    )


def infer_dbn_posteriors(
    state: IntersectionDBNState,
    prev_b_A: torch.Tensor | None = None,
    prev_b_T: torch.Tensor | None = None,
    *,
    ablation: AblationMode = "none",
    ablation_seed: int = 0,
    eps: float = 1e-7,
) -> IntersectionDBNPosteriors:
    """Exact differentiable forward filtering, topological DAG message passing, and Noisy-OR.

    Steps:
    1. Temporal Chapman-Kolmogorov prediction from `prev_b_A`/`prev_b_T` (uniform for new agents).
    2. Local Bayes observation update using `obs_A_lik` and `obs_T_lik`.
    3. Topological root-to-leaf message passing with Bernoulli edge-gated parent messages,
       exact 2D conflict-overlap probability `p_overlap(j -> i)`, and Generalized Noisy-OR yield.
    """
    if ablation not in VALID_ABLATION_MODES:
        raise ValueError(
            f"Unknown ablation mode {ablation!r}; expected one of {VALID_ABLATION_MODES}."
        )

    graph = state.graph
    n = graph.num_nodes
    e_cnt = graph.num_edges
    device = state.temporal_A_cpd.device
    dtype = state.temporal_A_cpd.dtype

    if n == 0:
        return _empty_posteriors(state, ablation, dtype, device)

    offsets_t = torch.tensor(TIME_BIN_OFFSETS_S, dtype=dtype, device=device)
    order = graph.topological_order()
    (
        temporal_A_cpd,
        temporal_T_cpd,
        obs_A_lik,
        obs_T_lik,
        pair_A_cpd,
        pair_T_cpd,
        leak_yield,
        omega,
    ) = _select_ablation_params(state, ablation)

    b_A_prev = (
        torch.full((n, N_ACTION), 1.0 / N_ACTION, dtype=dtype, device=device)
        if prev_b_A is None
        else prev_b_A
    )
    b_T_prev = (
        torch.full((n, N_TIME_BINS), 1.0 / N_TIME_BINS, dtype=dtype, device=device)
        if prev_b_T is None
        else prev_b_T
    )

    pred_A = torch.einsum("ni,nij->nj", b_A_prev, temporal_A_cpd)
    pred_T = torch.einsum("ni,nij->nj", b_T_prev, temporal_T_cpd)

    unnorm_A = (pred_A * obs_A_lik).clamp_min(eps)
    b_A_prior = unnorm_A / unnorm_A.sum(dim=-1, keepdim=True)
    unnorm_T = (pred_T * obs_T_lik).clamp_min(eps)
    b_T_prior = unnorm_T / unnorm_T.sum(dim=-1, keepdim=True)

    overlap_mat = (
        torch.as_tensor(graph.overlap_matrix, dtype=dtype, device=device)
        if e_cnt > 0
        else torch.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=dtype, device=device)
    )

    if ablation == "shuffled_parents":
        node_perm = _deterministic_derangement(n, ablation_seed)
        edge_perm = _deterministic_derangement(e_cnt, ablation_seed + 131)
    else:
        node_perm = list(range(n))
        edge_perm = list(range(e_cnt))

    b_A_nodes: list[torch.Tensor] = [b_A_prior[i] for i in range(n)]
    b_T_nodes: list[torch.Tensor] = [b_T_prior[i] for i in range(n)]
    p_yield_nodes: list[torch.Tensor] = [leak_yield[i] for i in range(n)]
    p_overlap_edges: list[torch.Tensor] = [
        torch.zeros((), dtype=dtype, device=device) for _ in range(e_cnt)
    ]
    edge_risk_edges: list[torch.Tensor] = [
        torch.zeros((), dtype=dtype, device=device) for _ in range(e_cnt)
    ]

    unif_A = torch.full((N_ACTION,), 1.0 / N_ACTION, dtype=dtype, device=device)
    unif_T = torch.full((N_TIME_BINS,), 1.0 / N_TIME_BINS, dtype=dtype, device=device)

    for i in order:
        in_e = graph.in_edges[i]
        leak_i = leak_yield[i].clamp(eps, 1.0 - eps)
        if not in_e:
            b_A_nodes[i] = b_A_prior[i]
            b_T_nodes[i] = b_T_prior[i]
            p_yield_nodes[i] = leak_i
            continue

        log_A_i = torch.log(b_A_prior[i].clamp_min(eps))
        log_T_i = torch.log(b_T_prior[i].clamp_min(eps))
        no_yield_prod = 1.0 - leak_i

        for e in in_e:
            j = int(graph.src[e])
            if ablation == "shuffled_parents":
                e_use = edge_perm[e]
                b_A_j = b_A_prior[node_perm[j]]
                b_T_j = b_T_prior[node_perm[j]]
            else:
                e_use = e
                b_A_j = b_A_nodes[j]
                b_T_j = b_T_nodes[j]

            w_e = omega[e_use].clamp(0.0, 1.0)

            # Bernoulli edge gating: inactive edge contributes a neutral uniform factor.
            msg_A_active = torch.matmul(b_A_j, pair_A_cpd[e_use])
            msg_A_mix = (1.0 - w_e) * unif_A + w_e * msg_A_active
            log_A_i = log_A_i + torch.log(msg_A_mix.clamp_min(eps))

            msg_T_active = torch.matmul(b_T_j, pair_T_cpd[e_use])
            msg_T_mix = (1.0 - w_e) * unif_T + w_e * msg_T_active
            log_T_i = log_T_i + torch.log(msg_T_mix.clamp_min(eps))

            # Use child's pre-parent prior b_T_prior[i] so overlap reflects whether ego would
            # collide with parent j *unless* it yields, avoiding circularity with post-yield b_T[i].
            p_ov = torch.einsum("j,jk,k->", b_T_j, overlap_mat[e_use], b_T_prior[i]).clamp(0.0, 1.0)
            risk_e = (w_e * p_ov).clamp(0.0, 1.0 - eps)
            p_overlap_edges[e] = p_ov
            edge_risk_edges[e] = risk_e
            no_yield_prod = no_yield_prod * (1.0 - risk_e)

        b_A_nodes[i] = torch.softmax(log_A_i, dim=-1)
        b_T_nodes[i] = torch.softmax(log_T_i, dim=-1)
        p_yield_nodes[i] = (1.0 - no_yield_prod).clamp(eps, 1.0 - eps)

    b_A = torch.stack(b_A_nodes, dim=0)
    b_T = torch.stack(b_T_nodes, dim=0)
    p_yield = torch.stack(p_yield_nodes, dim=0)
    p_overlap = (
        torch.stack(p_overlap_edges, dim=0)
        if e_cnt > 0
        else torch.zeros((0,), dtype=dtype, device=device)
    )
    edge_risk = (
        torch.stack(edge_risk_edges, dim=0)
        if e_cnt > 0
        else torch.zeros((0,), dtype=dtype, device=device)
    )
    expected_shift = torch.matmul(b_T, offsets_t)

    return IntersectionDBNPosteriors(
        junction_id=state.junction_id,
        timestamp=state.timestamp,
        node_ids=graph.node_ids,
        topological_order=tuple(order),
        ablation=ablation,
        b_A_prior=b_A_prior,
        b_T_prior=b_T_prior,
        b_A=b_A,
        b_T=b_T,
        p_yield=p_yield,
        edge_probs_used=omega,
        p_overlap=p_overlap,
        edge_risk=edge_risk,
        expected_time_shift_s=expected_shift,
    )


__all__ = [
    "ACTION_ACCEL",
    "ACTION_BRAKE",
    "ACTION_CRUISE",
    "ACTION_NAMES",
    "ACTION_YIELD",
    "AblationMode",
    "DBNBeliefCache",
    "IntersectionDBNPosteriors",
    "IntersectionDBNState",
    "N_ACTION",
    "N_TIME_BINS",
    "TIME_BIN_OFFSETS_S",
    "VALID_ABLATION_MODES",
    "_deterministic_derangement",
    "infer_dbn_posteriors",
]
