"""Compact, permutation-equivariant Neural DBN Updater & Unlearned Kinematic Prior DBN.

Architecture (`NeuralDBNUpdater`, ~145K parameters):
1. Ego temporal encoder: Node MLP (`NODE_FEAT_DIM -> d_model`) + causal 1-layer `GRUCell`
   keyed strictly by `veh_id` across timesteps (`h_i^{t-1} -> h_i^t`).
2. Ego-only local CPD heads (`h_i^t` ONLY — strictly preserves DBN factorization!):
   - `temporal_A_cpd` `[N, 4, 4]` (`P(A_i^t | A_i^{t-1}, o_i^t)`)
   - `temporal_T_cpd` `[N, 7, 7]` (`P(T_i^t | T_i^{t-1}, o_i^t)`)
   - `obs_A_lik` `[N, 4]`, `obs_T_lik` `[N, 7]`
   - `leak_yield` `[N]` (`lambda_{0,i}^t`)
3. Symmetric pairwise edge encoder (`EDGE_FEAT_DIM + prev_edge_prob -> d_model`) +
   2 lightweight edge-aware multi-head Graph Attention layers over the local intersection graph.
4. Graph-coupled structure & pairwise CPD heads:
   - Priority `pi_i^t = -clip(free_conflict_eta, -2, 20) + 0.85 * tanh(res_i)` projected onto
     the lane-monotone DAG cone (`+inf` for pedestrians).
   - Temporal Markov edge persistence `(p01, p11)` -> `omega_{j->i}^t = (1 - omega^{t-1}) p01 + omega^{t-1} p11`.
   - Pairwise parent-child CPDs `pair_A_cpd` `[E, 4, 4]` and `pair_T_shift_cpd` `[E, 7, 7]`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nextgen.dbn.cpd import (
    AblationMode,
    DBNBeliefCache,
    IntersectionDBNPosteriors,
    IntersectionDBNState,
    N_ACTION,
    infer_dbn_posteriors,
)
from nextgen.dbn.graph import (
    CandidateGraph,
    DBN_GRAPH_SCHEMA_VERSION,
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    N_TIME_BINS,
    PedestrianV2VState,
    R_COMM_DEFAULT_M,
    extract_candidate_graph,
    orient_candidate_graph,
)
from nextgen.env.network import RoadNetwork
from nextgen.env.pedestrians import PedestrianV2XState
from nextgen.env.simulator import VehicleV2VState

logger = logging.getLogger(__name__)
DBN_CHECKPOINT_SCHEMA_VERSION: str = DBN_GRAPH_SCHEMA_VERSION


# =============================================================================
# Lightweight Edge-Aware Multi-Head Graph Attention Layer
# =============================================================================


class EdgeAwareGATLayer(nn.Module):
    """Permutation-equivariant multi-head edge-aware graph attention layer."""

    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.d_head))

        self.norm1 = nn.LayerNorm(self.d_model)
        self.w_q = nn.Linear(self.d_model, self.d_model)
        self.w_k = nn.Linear(self.d_model, self.d_model)
        self.w_v = nn.Linear(self.d_model, self.d_model)
        self.w_ek = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_ev = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_out = nn.Linear(self.d_model, self.d_model)

        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )

    def forward(
        self,
        z: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        e_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Update node representations `z [N, D]` over directed edges `(src_idx -> dst_idx)`."""
        n = z.shape[0]
        if n == 0:
            return z

        x = self.norm1(z)
        m = int(src_idx.shape[0])
        if m == 0:
            h = z
            return h + self.ffn(self.norm2(h))

        q_all = self.w_q(x).view(n, self.n_heads, self.d_head)
        k_all = self.w_k(x).view(n, self.n_heads, self.d_head)
        v_all = self.w_v(x).view(n, self.n_heads, self.d_head)

        q = q_all[dst_idx]  # [M, H, Dh]
        k = k_all[src_idx] + self.w_ek(e_emb).view(m, self.n_heads, self.d_head)
        v = v_all[src_idx] + self.w_ev(e_emb).view(m, self.n_heads, self.d_head)

        logits = (q * k).sum(dim=-1) * self.scale  # [M, H]

        # Numerically stable segment softmax grouped by dst_idx
        dst_exp = dst_idx.unsqueeze(-1).expand(-1, self.n_heads)
        max_per_dst = torch.full((n, self.n_heads), -1e9, dtype=logits.dtype, device=logits.device)
        max_per_dst.scatter_reduce_(0, dst_exp, logits, reduce="amax", include_self=False)
        exp_logits = torch.exp((logits - max_per_dst[dst_idx]).clamp(-30.0, 0.0))

        denom = torch.zeros((n, self.n_heads), dtype=logits.dtype, device=logits.device)
        denom.index_add_(0, dst_idx, exp_logits)
        alpha = exp_logits / denom[dst_idx].clamp_min(1e-9)  # [M, H]

        weighted_v = v * alpha.unsqueeze(-1)  # [M, H, Dh]
        agg = torch.zeros((n, self.n_heads, self.d_head), dtype=z.dtype, device=z.device)
        agg.index_add_(0, dst_idx, weighted_v)
        agg_flat = agg.reshape(n, self.d_model)

        h = z + self.w_out(agg_flat)
        return h + self.ffn(self.norm2(h))


# =============================================================================
# Compact Neural DBN Updater (~145K params)
# =============================================================================


class NeuralDBNUpdater(nn.Module):
    """Compact permutation-equivariant neural network updating explicit DBN structure & CPDs (v2.2)."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        pair_hidden: int = 48,
        priority_residual_bound: float = 3.0,
        node_feat_dim: int = NODE_FEAT_DIM,
        edge_feat_dim: int = EDGE_FEAT_DIM,
    ) -> None:
        super().__init__()
        if int(node_feat_dim) != NODE_FEAT_DIM or int(edge_feat_dim) != EDGE_FEAT_DIM:
            raise ValueError(
                f"NeuralDBNUpdater ({DBN_CHECKPOINT_SCHEMA_VERSION}) requires "
                f"node_feat_dim={NODE_FEAT_DIM}, edge_feat_dim={EDGE_FEAT_DIM}; "
                f"got node_feat_dim={node_feat_dim}, edge_feat_dim={edge_feat_dim}."
            )
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.pair_hidden = int(pair_hidden)
        self.priority_residual_bound = float(priority_residual_bound)
        self.node_feat_dim = int(node_feat_dim)
        self.edge_feat_dim = int(edge_feat_dim)

        # 1. Ego node encoder & causal GRUCell
        self.node_encoder = nn.Sequential(
            nn.Linear(NODE_FEAT_DIM, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
        )
        self.node_gru = nn.GRUCell(self.d_model, self.d_model)

        # 2. Ego-only local CPD heads (strictly conditioned on h_i^t = f(o_i^{1:t}) ONLY!)
        self.temporal_A_head = nn.Sequential(
            nn.Linear(self.d_model, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, N_ACTION * N_ACTION),
        )
        self.temporal_T_head = nn.Sequential(
            nn.Linear(self.d_model, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, N_TIME_BINS * N_TIME_BINS),
        )
        self.obs_A_head = nn.Sequential(
            nn.Linear(self.d_model, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, N_ACTION),
        )
        self.obs_T_head = nn.Sequential(
            nn.Linear(self.d_model, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, N_TIME_BINS),
        )
        self.leak_yield_head = nn.Sequential(
            nn.Linear(self.d_model, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

        # 3. Pairwise edge encoder (16 geometric features + 1 previous edge belief) & 2 GAT layers
        self.edge_encoder = nn.Sequential(
            nn.Linear(EDGE_FEAT_DIM + 1, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.gat1 = EdgeAwareGATLayer(d_model=self.d_model, n_heads=self.n_heads)
        self.gat2 = EdgeAwareGATLayer(d_model=self.d_model, n_heads=self.n_heads)

        # 4. Graph-coupled priority, Markov edge transition, and pairwise CPD heads
        self.priority_head = nn.Sequential(
            nn.Linear(self.d_model, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        pair_in = 3 * self.d_model
        self.markov_edge_head = nn.Sequential(
            nn.Linear(pair_in, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, 2),  # logits for (p01, p11)
        )
        self.pair_A_head = nn.Sequential(
            nn.Linear(pair_in, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, N_ACTION * N_ACTION),
        )
        self.pair_T_head = nn.Sequential(
            nn.Linear(pair_in, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, N_TIME_BINS * N_TIME_BINS),
        )

        # Registered identity buffers for clean temporal persistence bias
        self.register_buffer("_eye_A", torch.eye(N_ACTION, dtype=torch.float32), persistent=False)
        self.register_buffer("_eye_T", torch.eye(N_TIME_BINS, dtype=torch.float32), persistent=False)

        self._init_sensible_priors()

    def _init_sensible_priors(self) -> None:
        """Initialize output biases for stable early Markov persistence & calibrated leak."""
        with torch.no_grad():
            # Base leak yield starts modest (~0.10) so conflict edges carry primary yield mass
            nn.init.constant_(self.leak_yield_head[-1].bias, -2.2)
            # Markov edge persistence: p01 ~ 0.42, p11 ~ 0.73
            self.markov_edge_head[-1].bias[0] = -0.3
            self.markov_edge_head[-1].bias[1] = 1.0
            # Small initial priority residual so kinematic -free_eta anchor starts clean
            nn.init.zeros_(self.priority_head[-1].bias)
            nn.init.normal_(self.priority_head[-1].weight, mean=0.0, std=0.02)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict[str, int | float | str]:
        return {
            "schema_version": DBN_CHECKPOINT_SCHEMA_VERSION,
            "node_feat_dim": self.node_feat_dim,
            "edge_feat_dim": self.edge_feat_dim,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "pair_hidden": self.pair_hidden,
            "priority_residual_bound": self.priority_residual_bound,
            "num_parameters": self.num_parameters,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False):  # type: ignore[override]
        """Fail loudly with structured diagnostics on incompatible v2.0/v2.1 checkpoint dimensions."""
        if not strict:
            raise ValueError("NeuralDBNUpdater.load_state_dict forbids strict=False (zero silent partial loads).")
        w_node = state_dict.get("node_encoder.0.weight")
        w_edge = state_dict.get("edge_encoder.0.weight")
        expected_node = (self.d_model, self.node_feat_dim)
        expected_edge = (self.d_model, self.edge_feat_dim + 1)
        if w_node is None or tuple(w_node.shape) != expected_node:
            got = None if w_node is None else tuple(w_node.shape)
            msg = (
                f"Incompatible NeuralDBNUpdater checkpoint ({DBN_CHECKPOINT_SCHEMA_VERSION} required): "
                f"node_encoder.0.weight expected shape {expected_node}, got {got}. "
                "Legacy v2.0/v2.1 checkpoints cannot be loaded silently; train a v2.2 checkpoint."
            )
            logger.error(msg)
            raise ValueError(msg)
        if w_edge is None or tuple(w_edge.shape) != expected_edge:
            got = None if w_edge is None else tuple(w_edge.shape)
            msg = (
                f"Incompatible NeuralDBNUpdater checkpoint ({DBN_CHECKPOINT_SCHEMA_VERSION} required): "
                f"edge_encoder.0.weight expected shape {expected_edge}, got {got}."
            )
            logger.error(msg)
            raise ValueError(msg)
        return super().load_state_dict(state_dict, strict=True, assign=assign)

    def _device_dtype(self) -> tuple[torch.device, torch.dtype]:
        p = next(self.parameters())
        return p.device, p.dtype

    def forward_junction(
        self,
        cand: CandidateGraph,
        cache: DBNBeliefCache,
        *,
        timestamp: float = 0.0,
        ablation: AblationMode = "none",
        ablation_seed: int = 0,
        update_cache: bool = True,
        verify_dag: bool = False,
    ) -> tuple[IntersectionDBNState, IntersectionDBNPosteriors]:
        """Run one strictly causal Neural DBN update + exact DAG belief propagation at one junction."""
        device, dtype = self._device_dtype()
        n = cand.num_nodes

        if n == 0:
            empty_pi = torch.zeros((0,), dtype=dtype, device=device)
            graph, eff_fin, eff_inf = orient_candidate_graph(cand, empty_pi, verify_dag=verify_dag)
            state = IntersectionDBNState(
                junction_id=cand.junction_id,
                timestamp=float(timestamp),
                graph=graph,
                priority=eff_inf,
                priority_finite=eff_fin,
                priority_residual=empty_pi,
                edge_probs=torch.zeros((0,), dtype=dtype, device=device),
                prev_edge_probs=torch.zeros((0,), dtype=dtype, device=device),
                temporal_A_cpd=torch.zeros((0, N_ACTION, N_ACTION), dtype=dtype, device=device),
                temporal_T_cpd=torch.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=dtype, device=device),
                obs_A_lik=torch.zeros((0, N_ACTION), dtype=dtype, device=device),
                obs_T_lik=torch.zeros((0, N_TIME_BINS), dtype=dtype, device=device),
                pair_A_cpd=torch.zeros((0, N_ACTION, N_ACTION), dtype=dtype, device=device),
                pair_T_shift_cpd=torch.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=dtype, device=device),
                leak_yield=torch.zeros((0,), dtype=dtype, device=device),
            )
            post = infer_dbn_posteriors(state, ablation=ablation, ablation_seed=ablation_seed)
            return state, post

        # 1. Ego temporal state update (strictly causal per veh_id; reset prev_b_T on junction switch)
        x_node = torch.as_tensor(cand.node_feats, dtype=dtype, device=device)
        x_enc = self.node_encoder(x_node)

        prev_h_list: list[torch.Tensor] = []
        prev_bA_list: list[torch.Tensor] = []
        prev_bT_list: list[torch.Tensor] = []
        zero_h = torch.zeros((self.d_model,), dtype=dtype, device=device)
        unif_A = torch.full((N_ACTION,), 1.0 / N_ACTION, dtype=dtype, device=device)
        unif_T = torch.full((N_TIME_BINS,), 1.0 / N_TIME_BINS, dtype=dtype, device=device)

        for vid in cand.node_ids:
            ph = cache.prev_hidden.get(vid)
            prev_h_list.append(ph.to(device=device, dtype=dtype) if ph is not None else zero_h)
            pa = cache.prev_b_A.get(vid)
            prev_bA_list.append(pa.to(device=device, dtype=dtype) if pa is not None else unif_A)
            # Cross-junction guard (M3-3): arrival-time shift is junction-local, so reset when switching junctions
            if cache.prev_junction.get(vid) == cand.junction_id:
                pt = cache.prev_b_T.get(vid)
                prev_bT_list.append(pt.to(device=device, dtype=dtype) if pt is not None else unif_T)
            else:
                prev_bT_list.append(unif_T)

        prev_h = torch.stack(prev_h_list, dim=0)     # [N, D]
        prev_b_A = torch.stack(prev_bA_list, dim=0)  # [N, 4]
        prev_b_T = torch.stack(prev_bT_list, dim=0)  # [N, 7]

        h_t = self.node_gru(x_enc, prev_h)  # [N, D]

        # 2. Ego-only local CPDs (zero neighbor information!)
        temp_A_logits = self.temporal_A_head(h_t).view(n, N_ACTION, N_ACTION) + 0.8 * self._eye_A
        temp_T_logits = self.temporal_T_head(h_t).view(n, N_TIME_BINS, N_TIME_BINS) + 0.8 * self._eye_T
        temporal_A_cpd = F.softmax(temp_A_logits, dim=-1)
        temporal_T_cpd = F.softmax(temp_T_logits, dim=-1)
        obs_A_lik = F.softmax(self.obs_A_head(h_t), dim=-1)
        obs_T_lik = F.softmax(self.obs_T_head(h_t), dim=-1)
        leak_yield = torch.sigmoid(self.leak_yield_head(h_t).squeeze(-1)).clamp(1e-5, 1.0 - 1e-5)

        # 3. Symmetric bidirectional GAT over local candidate graph for structure & pairwise CPDs
        p = cand.num_pairs
        if p > 0:
            u_idx = torch.as_tensor(cand.pair_u, dtype=torch.long, device=device)
            v_idx = torch.as_tensor(cand.pair_v, dtype=torch.long, device=device)
            ef_uv = torch.as_tensor(cand.edge_feats_uv, dtype=dtype, device=device)
            ef_vu = torch.as_tensor(cand.edge_feats_vu, dtype=dtype, device=device)

            zero_s = torch.zeros((), dtype=dtype, device=device)
            prev_w_uv = torch.stack(
                [
                    cache.prev_edge_prob.get((cand.node_ids[int(cand.pair_u[k])], cand.node_ids[int(cand.pair_v[k])]), zero_s).to(
                        device=device, dtype=dtype
                    )
                    for k in range(p)
                ],
                dim=0,
            ).unsqueeze(-1)
            prev_w_vu = torch.stack(
                [
                    cache.prev_edge_prob.get((cand.node_ids[int(cand.pair_v[k])], cand.node_ids[int(cand.pair_u[k])]), zero_s).to(
                        device=device, dtype=dtype
                    )
                    for k in range(p)
                ],
                dim=0,
            ).unsqueeze(-1)

            bidir_src = torch.cat([u_idx, v_idx], dim=0)
            bidir_dst = torch.cat([v_idx, u_idx], dim=0)
            bidir_in = torch.cat(
                [
                    torch.cat([ef_uv, prev_w_uv], dim=-1),
                    torch.cat([ef_vu, prev_w_vu], dim=-1),
                ],
                dim=0,
            )
            bidir_emb = self.edge_encoder(bidir_in)
        else:
            bidir_src = torch.zeros((0,), dtype=torch.long, device=device)
            bidir_dst = torch.zeros((0,), dtype=torch.long, device=device)
            bidir_emb = torch.zeros((0, self.d_model), dtype=dtype, device=device)

        z_t = self.gat1(h_t, bidir_src, bidir_dst, bidir_emb)
        z_t = self.gat2(z_t, bidir_src, bidir_dst, bidir_emb)

        # 4. Priority prediction (monotonic progress/waiting-age anchor + bounded learned residual) & strict DAG orientation
        anchor = torch.as_tensor(cand.priority_anchor, dtype=dtype, device=device)
        pi_res = self.priority_residual_bound * torch.tanh(self.priority_head(z_t).squeeze(-1))
        raw_priority = anchor + pi_res

        graph, eff_pi_finite, eff_pi_with_inf = orient_candidate_graph(
            cand, raw_priority, verify_dag=verify_dag
        )

        # 5. Directed edge Markov transitions & pairwise CPDs
        e_cnt = graph.num_edges
        if e_cnt > 0:
            src_t = torch.as_tensor(graph.src, dtype=torch.long, device=device)
            dst_t = torch.as_tensor(graph.dst, dtype=torch.long, device=device)
            dir_ef = torch.as_tensor(graph.edge_feats, dtype=dtype, device=device)
            zero_s = torch.zeros((), dtype=dtype, device=device)
            prev_omega = torch.stack(
                [cache.prev_edge_prob.get(key, zero_s).to(device=device, dtype=dtype) for key in graph.edge_keys],
                dim=0,
            )
            dir_emb = self.edge_encoder(torch.cat([dir_ef, prev_omega.unsqueeze(-1)], dim=-1))
            pair_ctx = torch.cat([z_t[src_t], z_t[dst_t], dir_emb], dim=-1)  # [E, 3*D]

            markov_probs = torch.sigmoid(self.markov_edge_head(pair_ctx))
            p01 = markov_probs[:, 0]
            p11 = markov_probs[:, 1]
            edge_probs = ((1.0 - prev_omega) * p01 + prev_omega * p11).clamp(1e-5, 1.0 - 1e-5)

            pair_A_cpd = F.softmax(self.pair_A_head(pair_ctx).view(e_cnt, N_ACTION, N_ACTION), dim=-1)
            pair_T_shift_cpd = F.softmax(
                self.pair_T_head(pair_ctx).view(e_cnt, N_TIME_BINS, N_TIME_BINS), dim=-1
            )
        else:
            prev_omega = torch.zeros((0,), dtype=dtype, device=device)
            edge_probs = torch.zeros((0,), dtype=dtype, device=device)
            pair_A_cpd = torch.zeros((0, N_ACTION, N_ACTION), dtype=dtype, device=device)
            pair_T_shift_cpd = torch.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=dtype, device=device)

        state = IntersectionDBNState(
            junction_id=cand.junction_id,
            timestamp=float(timestamp),
            graph=graph,
            priority=eff_pi_with_inf,
            priority_finite=eff_pi_finite,
            priority_residual=pi_res,
            edge_probs=edge_probs,
            prev_edge_probs=prev_omega,
            temporal_A_cpd=temporal_A_cpd,
            temporal_T_cpd=temporal_T_cpd,
            obs_A_lik=obs_A_lik,
            obs_T_lik=obs_T_lik,
            pair_A_cpd=pair_A_cpd,
            pair_T_shift_cpd=pair_T_shift_cpd,
            leak_yield=leak_yield,
        )

        # 6. Exact differentiable topological DAG belief propagation
        post = infer_dbn_posteriors(
            state,
            prev_b_A=prev_b_A,
            prev_b_T=prev_b_T,
            ablation=ablation,
            ablation_seed=ablation_seed,
        )

        if update_cache:
            for idx, vid in enumerate(cand.node_ids):
                cache.prev_hidden[vid] = h_t[idx]
                cache.prev_b_A[vid] = post.b_A[idx]
                cache.prev_b_T[vid] = post.b_T[idx]
                cache.prev_junction[vid] = cand.junction_id
            for e_idx, key in enumerate(graph.edge_keys):
                cache.prev_edge_prob[key] = post.edge_probs_used[e_idx]

        return state, post

    def step_network(
        self,
        network: RoadNetwork,
        neighborhoods: Mapping[str, Sequence[VehicleV2VState]],
        cache: DBNBeliefCache,
        *,
        timestamp: float = 0.0,
        pedestrians_by_junction: Mapping[str, Sequence[PedestrianV2XState | PedestrianV2VState]] | None = None,
        r_comm_m: float = R_COMM_DEFAULT_M,
        ablation: AblationMode = "none",
        ablation_seed: int = 0,
        update_cache: bool = True,
        verify_dag: bool = False,
    ) -> dict[str, tuple[IntersectionDBNState, IntersectionDBNPosteriors]]:
        """Run strictly causal DBN updates across all intersections in deterministic sorted order."""
        results: dict[str, tuple[IntersectionDBNState, IntersectionDBNPosteriors]] = {}
        ped_map = pedestrians_by_junction or {}
        for jid in sorted(neighborhoods.keys()):
            vehs = neighborhoods[jid]
            peds = ped_map.get(jid, ())
            cand = extract_candidate_graph(
                jid,
                vehs,
                network,
                pedestrians=peds,
                r_comm_m=r_comm_m,
                waiting_age_by_vid=cache.waiting_age_s,
            )
            results[jid] = self.forward_junction(
                cand,
                cache,
                timestamp=timestamp,
                ablation=ablation,
                ablation_seed=ablation_seed,
                update_cache=update_cache,
                verify_dag=verify_dag,
            )
        return results


# =============================================================================
# Unlearned Kinematic / Uniform Prior DBN Baseline (Gate I-D3 Benchmark)
# =============================================================================


class UnlearnedPriorDBN:
    """Honest unlearned kinematic-prior DBN with identical interface to `NeuralDBNUpdater`.

    Uses pure kinematic urgency `-free_conflict_eta` for priority, fixed Markov edge
    persistence `(p01=0.45, p11=0.70)`, sticky temporal transition priors, simple
    unlearned acceleration Gaussian likelihood for `obs_A_lik`, uniform `obs_T_lik`,
    uniform pairwise CPDs, and fixed leak yield `0.15` inside the exact same topological
    DAG belief propagation & Generalized Noisy-OR engine.
    """

    def __init__(
        self,
        *,
        p01: float = 0.45,
        p11: float = 0.70,
        sticky_diag: float = 0.70,
        leak_yield_const: float = 0.15,
        device: str | torch.device = "cpu",
    ) -> None:
        self.p01 = float(p01)
        self.p11 = float(p11)
        self.sticky_diag = float(sticky_diag)
        self.leak_yield_const = float(leak_yield_const)
        self.device = torch.device(device)

        self._temp_A = (
            self.sticky_diag * torch.eye(N_ACTION, dtype=torch.float32, device=self.device)
            + (1.0 - self.sticky_diag) / N_ACTION
        )
        self._temp_T = (
            self.sticky_diag * torch.eye(N_TIME_BINS, dtype=torch.float32, device=self.device)
            + (1.0 - self.sticky_diag) / N_TIME_BINS
        )
        # Canonical unlearned acceleration centers for [ACCEL, CRUISE, YIELD, BRAKE]
        self._a_centers = torch.tensor([1.2, 0.0, -0.8, -2.5], dtype=torch.float32, device=self.device)

    @property
    def num_parameters(self) -> int:
        return 0

    def forward_junction(
        self,
        cand: CandidateGraph,
        cache: DBNBeliefCache,
        *,
        timestamp: float = 0.0,
        ablation: AblationMode = "none",
        ablation_seed: int = 0,
        update_cache: bool = True,
        verify_dag: bool = False,
    ) -> tuple[IntersectionDBNState, IntersectionDBNPosteriors]:
        device = self.device
        dtype = torch.float32
        n = cand.num_nodes

        if n == 0:
            empty_pi = torch.zeros((0,), dtype=dtype, device=device)
            graph, eff_fin, eff_inf = orient_candidate_graph(cand, empty_pi, verify_dag=verify_dag)
            state = IntersectionDBNState(
                junction_id=cand.junction_id,
                timestamp=float(timestamp),
                graph=graph,
                priority=eff_inf,
                priority_finite=eff_fin,
                priority_residual=empty_pi,
                edge_probs=torch.zeros((0,), dtype=dtype, device=device),
                prev_edge_probs=torch.zeros((0,), dtype=dtype, device=device),
                temporal_A_cpd=torch.zeros((0, N_ACTION, N_ACTION), dtype=dtype, device=device),
                temporal_T_cpd=torch.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=dtype, device=device),
                obs_A_lik=torch.zeros((0, N_ACTION), dtype=dtype, device=device),
                obs_T_lik=torch.zeros((0, N_TIME_BINS), dtype=dtype, device=device),
                pair_A_cpd=torch.zeros((0, N_ACTION, N_ACTION), dtype=dtype, device=device),
                pair_T_shift_cpd=torch.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=dtype, device=device),
                leak_yield=torch.zeros((0,), dtype=dtype, device=device),
            )
            post = infer_dbn_posteriors(state, ablation=ablation, ablation_seed=ablation_seed)
            return state, post

        unif_A = torch.full((N_ACTION,), 1.0 / N_ACTION, dtype=dtype, device=device)
        unif_T = torch.full((N_TIME_BINS,), 1.0 / N_TIME_BINS, dtype=dtype, device=device)
        prev_b_A = torch.stack([cache.prev_b_A.get(vid, unif_A).to(device) for vid in cand.node_ids], dim=0)
        prev_b_T = torch.stack(
            [
                cache.prev_b_T.get(vid, unif_T).to(device)
                if cache.prev_junction.get(vid) == cand.junction_id
                else unif_T
                for vid in cand.node_ids
            ],
            dim=0,
        )

        # Pure monotonic progress/waiting-age priority anchor (zero learned residual)
        raw_priority = torch.as_tensor(cand.priority_anchor, dtype=dtype, device=device)
        graph, eff_pi_finite, eff_pi_with_inf = orient_candidate_graph(cand, raw_priority, verify_dag=verify_dag)

        # Fixed sticky temporal CPDs & unlearned kinematic obs likelihoods
        temporal_A_cpd = self._temp_A.unsqueeze(0).expand(n, -1, -1).clone()
        temporal_T_cpd = self._temp_T.unsqueeze(0).expand(n, -1, -1).clone()

        # Feature index 5 is normalized current acceleration a / 5.0
        a_mps2 = torch.as_tensor(cand.node_feats[:, 5], dtype=dtype, device=device) * 5.0
        sq_dist = (a_mps2.unsqueeze(-1) - self._a_centers.unsqueeze(0)) ** 2
        obs_A_lik = F.softmax(-0.5 * sq_dist / (1.25 * 1.25), dim=-1)
        obs_T_lik = torch.full((n, N_TIME_BINS), 1.0 / N_TIME_BINS, dtype=dtype, device=device)
        leak_yield = torch.full((n,), self.leak_yield_const, dtype=dtype, device=device)

        e_cnt = graph.num_edges
        if e_cnt > 0:
            zero_s = torch.zeros((), dtype=dtype, device=device)
            prev_omega = torch.stack(
                [cache.prev_edge_prob.get(key, zero_s).to(device) for key in graph.edge_keys], dim=0
            )
            edge_probs = ((1.0 - prev_omega) * self.p01 + prev_omega * self.p11).clamp(1e-5, 1.0 - 1e-5)
            pair_A_cpd = torch.full((e_cnt, N_ACTION, N_ACTION), 1.0 / N_ACTION, dtype=dtype, device=device)
            pair_T_shift_cpd = torch.full(
                (e_cnt, N_TIME_BINS, N_TIME_BINS), 1.0 / N_TIME_BINS, dtype=dtype, device=device
            )
        else:
            prev_omega = torch.zeros((0,), dtype=dtype, device=device)
            edge_probs = torch.zeros((0,), dtype=dtype, device=device)
            pair_A_cpd = torch.zeros((0, N_ACTION, N_ACTION), dtype=dtype, device=device)
            pair_T_shift_cpd = torch.zeros((0, N_TIME_BINS, N_TIME_BINS), dtype=dtype, device=device)

        state = IntersectionDBNState(
            junction_id=cand.junction_id,
            timestamp=float(timestamp),
            graph=graph,
            priority=eff_pi_with_inf,
            priority_finite=eff_pi_finite,
            priority_residual=torch.zeros_like(eff_pi_finite),
            edge_probs=edge_probs,
            prev_edge_probs=prev_omega,
            temporal_A_cpd=temporal_A_cpd,
            temporal_T_cpd=temporal_T_cpd,
            obs_A_lik=obs_A_lik,
            obs_T_lik=obs_T_lik,
            pair_A_cpd=pair_A_cpd,
            pair_T_shift_cpd=pair_T_shift_cpd,
            leak_yield=leak_yield,
        )
        post = infer_dbn_posteriors(
            state,
            prev_b_A=prev_b_A,
            prev_b_T=prev_b_T,
            ablation=ablation,
            ablation_seed=ablation_seed,
        )
        if update_cache:
            for idx, vid in enumerate(cand.node_ids):
                cache.prev_b_A[vid] = post.b_A[idx]
                cache.prev_b_T[vid] = post.b_T[idx]
                cache.prev_junction[vid] = cand.junction_id
            for e_idx, key in enumerate(graph.edge_keys):
                cache.prev_edge_prob[key] = post.edge_probs_used[e_idx]
        return state, post

    def step_network(
        self,
        network: RoadNetwork,
        neighborhoods: Mapping[str, Sequence[VehicleV2VState]],
        cache: DBNBeliefCache,
        *,
        timestamp: float = 0.0,
        pedestrians_by_junction: Mapping[str, Sequence[PedestrianV2VState]] | None = None,
        r_comm_m: float = R_COMM_DEFAULT_M,
        ablation: AblationMode = "none",
        ablation_seed: int = 0,
        update_cache: bool = True,
        verify_dag: bool = False,
    ) -> dict[str, tuple[IntersectionDBNState, IntersectionDBNPosteriors]]:
        results: dict[str, tuple[IntersectionDBNState, IntersectionDBNPosteriors]] = {}
        ped_map = pedestrians_by_junction or {}
        for jid in sorted(neighborhoods.keys()):
            cand = extract_candidate_graph(
                jid, neighborhoods[jid], network, pedestrians=ped_map.get(jid, ()), r_comm_m=r_comm_m
            )
            results[jid] = self.forward_junction(
                cand,
                cache,
                timestamp=timestamp,
                ablation=ablation,
                ablation_seed=ablation_seed,
                update_cache=update_cache,
                verify_dag=verify_dag,
            )
        return results


__all__ = [
    "EdgeAwareGATLayer",
    "NeuralDBNUpdater",
    "UnlearnedPriorDBN",
]
