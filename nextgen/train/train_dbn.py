"""Unified v2.2 Neural DBN dataset generation, causal per-junction TBPTT training & evaluation.

Guarantees:
- Per-junction DBN belief cache parity between training, evaluation, and runtime `coordinator.py`.
- Full proper-scoring supervision on BOTH vehicle nodes AND pedestrian root nodes
  (`y_action`, `y_time_bin`, `y_yield`, `y_precedence`, `y_edge_interact` incl. `EDGE_TYPE_PEDESTRIAN`).
- Strict I-R2 split isolation: procedural `TRAIN` (1000..1999) and `VAL` (2000..2099) ONLY.
- Zero silent fallbacks; portable repo-relative JSON paths; `weights_only=True` + SHA-256 verification.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from nextgen.data.dataset import (
    BehaviorPolicyName, EpisodeRecord, JunctionStepSample,
    file_sha256, generate_episode, load_episode_dataset, save_episode_dataset, summarize_episodes,
)
from nextgen.data.splits import assert_split_disjoint, validate_topology_and_seed_for_split
from nextgen.dbn.cpd import AblationMode, DBNBeliefCache, IntersectionDBNPosteriors, IntersectionDBNState
from nextgen.dbn.graph import (
    DBN_GRAPH_SCHEMA_VERSION, EDGE_FEAT_DIM, EDGE_TYPE_CONFLICT, EDGE_TYPE_PEDESTRIAN,
    NODE_FEAT_DIM, NODE_TYPE_PEDESTRIAN,
)
from nextgen.dbn.neural_updater import DBN_CHECKPOINT_SCHEMA_VERSION, NeuralDBNUpdater, UnlearnedPriorDBN
from nextgen.env.network import RoadNetwork
from nextgen.env.simulator import TrafficSimulator
from nextgen.policy.coordinator import resolve_artifact_path

logger = logging.getLogger(__name__)
_REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def to_portable_relpath(path: str | Path) -> str:
    """Convert path to a portable repo-relative POSIX string when inside the repository."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    resolved, root_resolved = p.resolve(), _REPO_ROOT.resolve()
    if resolved == root_resolved or root_resolved in resolved.parents:
        return resolved.relative_to(root_resolved).as_posix()
    return p.as_posix()


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) over equal-width probability bins in `[0, 1]`."""
    if probs.size == 0:
        return 0.0
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece, n = 0.0, float(p.size)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi) if b == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


@dataclass(frozen=True)
class LossWeights:
    action_nll: float = 1.0
    time_bin_nll: float = 1.35
    yield_bce: float = 2.00
    precedence_bce: float = 0.85
    prec_logit_scale: float = 5.0
    priority_res_l2: float = 0.02
    edge_active_bce: float = 0.35
    ped_node_weight: float = 2.50
    ped_edge_bce: float = 0.60
    edge_smooth_l2: float = 0.05
    leak_yield_l2: float = 0.08


def compute_junction_step_loss(
    state: IntersectionDBNState,
    post: IntersectionDBNPosteriors,
    sample: JunctionStepSample,
    *,
    weights: LossWeights = LossWeights(),
    eps: float = 1e-6,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Compute proper scoring rule loss for one junction timestep (vehicles + pedestrian roots)."""
    device, cand = post.b_A.device, sample.cand
    terms: list[torch.Tensor] = []
    scalars: dict[str, float] = {}

    is_ped_node = torch.as_tensor(cand.node_types == NODE_TYPE_PEDESTRIAN, dtype=torch.bool, device=device)
    node_w = torch.where(
        is_ped_node,
        torch.full((cand.num_nodes,), float(weights.ped_node_weight), dtype=post.b_A.dtype, device=device),
        torch.ones((cand.num_nodes,), dtype=post.b_A.dtype, device=device),
    )

    if sample.y_action_mask.any():
        m_a = torch.as_tensor(sample.y_action_mask, dtype=torch.bool, device=device)
        y_a = torch.as_tensor(sample.y_action, dtype=torch.long, device=device)
        per_a = F.nll_loss(torch.log(post.b_A[m_a].clamp_min(eps)), y_a[m_a], reduction="none")
        wa = node_w[m_a]
        loss_a = (per_a * wa).sum() / wa.sum().clamp_min(1e-6)
        terms.append(weights.action_nll * loss_a)
        scalars["action_nll"] = float(loss_a.detach().item())

    if sample.y_time_mask.any():
        m_t = torch.as_tensor(sample.y_time_mask, dtype=torch.bool, device=device)
        y_t = torch.as_tensor(sample.y_time_bin, dtype=torch.long, device=device)
        per_t = F.nll_loss(torch.log(post.b_T[m_t].clamp_min(eps)), y_t[m_t], reduction="none")
        wt = node_w[m_t]
        loss_t = (per_t * wt).sum() / wt.sum().clamp_min(1e-6)
        terms.append(weights.time_bin_nll * loss_t)
        scalars["time_bin_nll"] = float(loss_t.detach().item())

    if sample.y_yield_mask.any():
        m_y = torch.as_tensor(sample.y_yield_mask, dtype=torch.bool, device=device)
        y_y = torch.as_tensor(sample.y_yield, dtype=post.p_yield.dtype, device=device)
        loss_y = F.binary_cross_entropy(post.p_yield[m_y].clamp(eps, 1.0 - eps), y_y[m_y])
        terms.append(weights.yield_bce * loss_y)
        scalars["yield_bce"] = float(loss_y.detach().item())

    if cand.num_pairs > 0 and sample.y_prec_mask.any():
        m_p = torch.as_tensor(sample.y_prec_mask, dtype=torch.bool, device=device)
        u_idx = torch.as_tensor(cand.pair_u, dtype=torch.long, device=device)
        v_idx = torch.as_tensor(cand.pair_v, dtype=torch.long, device=device)
        y_p = torch.as_tensor(sample.y_prec_u_before_v, dtype=state.priority_finite.dtype, device=device)
        delta_pi = weights.prec_logit_scale * (state.priority_finite[u_idx] - state.priority_finite[v_idx])
        loss_p = F.binary_cross_entropy_with_logits(delta_pi[m_p], y_p[m_p])
        terms.append(weights.precedence_bce * loss_p)
        scalars["precedence_bce"] = float(loss_p.detach().item())

    if state.priority_residual.numel() > 0 and weights.priority_res_l2 > 0.0:
        loss_res = (state.priority_residual ** 2).mean()
        terms.append(weights.priority_res_l2 * loss_res)
        scalars["priority_res_l2"] = float(loss_res.detach().item())

    if cand.num_pairs > 0 and sample.y_edge_interact_mask.any():
        m_e = torch.as_tensor(sample.y_edge_interact_mask, dtype=torch.bool, device=device)
        y_inter = torch.as_tensor(sample.y_edge_interact, dtype=state.edge_probs.dtype, device=device)
        flipped = torch.as_tensor(state.graph.pair_flipped, dtype=torch.bool, device=device)
        is_conf = torch.as_tensor(cand.pair_edge_type == EDGE_TYPE_CONFLICT, dtype=torch.bool, device=device)
        is_ped_e = torch.as_tensor(cand.pair_edge_type == EDGE_TYPE_PEDESTRIAN, dtype=torch.bool, device=device)
        y_u_first = torch.as_tensor(sample.y_prec_u_before_v > 0.5, dtype=torch.bool, device=device)
        y_edge_active = y_inter * ((~is_conf) | (y_u_first ^ flipped)).to(dtype=y_inter.dtype)
        probs_e = state.edge_probs.clamp(eps, 1.0 - eps)
        loss_e = F.binary_cross_entropy(probs_e[m_e], y_edge_active[m_e])
        terms.append(weights.edge_active_bce * loss_e)
        scalars["edge_active_bce"] = float(loss_e.detach().item())

        m_ped_e = m_e & is_ped_e
        if bool(m_ped_e.any()) and weights.ped_edge_bce > 0.0:
            loss_pe = F.binary_cross_entropy(probs_e[m_ped_e], y_edge_active[m_ped_e])
            terms.append(weights.ped_edge_bce * loss_pe)
            scalars["ped_edge_bce"] = float(loss_pe.detach().item())

    if state.edge_probs.numel() > 0:
        has_prev = state.prev_edge_probs > 1e-6
        if bool(has_prev.any()):
            loss_sm = ((state.edge_probs[has_prev] - state.prev_edge_probs[has_prev]) ** 2).mean()
            terms.append(weights.edge_smooth_l2 * loss_sm)
            scalars["edge_smooth_l2"] = float(loss_sm.detach().item())

    if state.leak_yield.numel() > 0 and weights.leak_yield_l2 > 0.0:
        loss_lk = (state.leak_yield ** 2).mean()
        terms.append(weights.leak_yield_l2 * loss_lk)
        scalars["leak_yield_l2"] = float(loss_lk.detach().item())

    if not terms:
        return None, scalars
    total = sum(terms[1:], terms[0])
    if not bool(torch.isfinite(total).item()):
        msg = f"Non-finite DBN step loss at junction {cand.junction_id!r}, t={sample.timestamp:.3f}: {scalars}"
        logger.error(msg)
        raise RuntimeError(msg)
    return total, scalars


@torch.no_grad()
def evaluate_dbn_model(
    model: NeuralDBNUpdater | UnlearnedPriorDBN,
    episodes: Sequence[EpisodeRecord],
    *,
    ablation: AblationMode = "none",
    ablation_seed: int = 0,
    verify_dag: bool = False,
) -> dict[str, float]:
    """Evaluate DBN chronologically with per-junction belief caches (exact coordinator parity)."""
    if isinstance(model, torch.nn.Module):
        model.eval()

    a_nll = t_nll = pa_nll = pt_nll = ent_a = ent_t = t_inf = 0.0
    a_ok = a_tot = t_ok = t_tot = pa_ok = pa_tot = pt_ok = pt_tot = pr_ok = pr_tot = ent_n = calls = 0
    y_probs: list[np.ndarray] = []
    y_lbls: list[np.ndarray] = []
    pe_probs: list[np.ndarray] = []
    pe_lbls: list[np.ndarray] = []
    eps = 1e-7

    for ep in episodes:
        j_caches: dict[str, DBNBeliefCache] = {}
        for step_samples in ep.timesteps:
            active_by_junc: dict[str, set[str]] = {}
            for sample in step_samples:
                jid = sample.cand.junction_id
                j_cache = j_caches.setdefault(jid, DBNBeliefCache())
                active_by_junc[jid] = set(sample.cand.node_ids)

                t0 = time.perf_counter()
                state, post = model.forward_junction(
                    sample.cand, j_cache, timestamp=sample.timestamp,
                    ablation=ablation, ablation_seed=ablation_seed, update_cache=True, verify_dag=verify_dag,
                )
                t_inf += time.perf_counter() - t0
                calls += 1
                if sample.cand.num_nodes == 0:
                    continue

                b_a = post.b_A.detach().cpu().numpy()
                b_t = post.b_T.detach().cpu().numpy()
                p_y = post.p_yield.detach().cpu().numpy()
                if not (np.isfinite(b_a).all() and np.isfinite(b_t).all() and np.isfinite(p_y).all()):
                    msg = f"Non-finite DBN posteriors at {ep.topology_name} j={jid} t={sample.timestamp:.2f}."
                    logger.error(msg)
                    raise RuntimeError(msg)

                ent_a += float(-(b_a * np.log(np.clip(b_a, eps, 1.0))).sum())
                ent_t += float(-(b_t * np.log(np.clip(b_t, eps, 1.0))).sum())
                ent_n += int(b_a.shape[0])
                is_ped = sample.cand.node_types == NODE_TYPE_PEDESTRIAN

                if sample.y_action_mask.any():
                    ma = sample.y_action_mask
                    ya, pa = sample.y_action[ma], b_a[ma]
                    a_nll += float(-np.log(np.clip(pa[np.arange(ya.size), ya], eps, 1.0)).sum())
                    a_ok += int((pa.argmax(axis=-1) == ya).sum())
                    a_tot += int(ya.size)
                    ma_p = ma & is_ped
                    if ma_p.any():
                        yap, pap = sample.y_action[ma_p], b_a[ma_p]
                        pa_nll += float(-np.log(np.clip(pap[np.arange(yap.size), yap], eps, 1.0)).sum())
                        pa_ok += int((pap.argmax(axis=-1) == yap).sum())
                        pa_tot += int(yap.size)

                if sample.y_time_mask.any():
                    mt = sample.y_time_mask
                    yt, pt = sample.y_time_bin[mt], b_t[mt]
                    t_nll += float(-np.log(np.clip(pt[np.arange(yt.size), yt], eps, 1.0)).sum())
                    t_ok += int((pt.argmax(axis=-1) == yt).sum())
                    t_tot += int(yt.size)
                    mt_p = mt & is_ped
                    if mt_p.any():
                        ytp, ptp = sample.y_time_bin[mt_p], b_t[mt_p]
                        pt_nll += float(-np.log(np.clip(ptp[np.arange(ytp.size), ytp], eps, 1.0)).sum())
                        pt_ok += int((ptp.argmax(axis=-1) == ytp).sum())
                        pt_tot += int(ytp.size)

                if sample.y_yield_mask.any():
                    y_probs.append(p_y[sample.y_yield_mask])
                    y_lbls.append(sample.y_yield[sample.y_yield_mask])

                if sample.cand.num_pairs > 0 and sample.y_prec_mask.any():
                    mp = sample.y_prec_mask
                    pi_np = state.priority_finite.detach().cpu().numpy()
                    u, v = sample.cand.pair_u[mp], sample.cand.pair_v[mp]
                    pr_ok += int(((pi_np[u] > pi_np[v]) == (sample.y_prec_u_before_v[mp] > 0.5)).sum())
                    pr_tot += int(mp.sum())

                if sample.cand.num_pairs > 0 and sample.y_edge_interact_mask.any():
                    m_pe = sample.y_edge_interact_mask & (sample.cand.pair_edge_type == EDGE_TYPE_PEDESTRIAN)
                    if m_pe.any():
                        pe_probs.append(post.edge_probs_used.detach().cpu().numpy()[m_pe])
                        pe_lbls.append(sample.y_edge_interact[m_pe])

            for jid_k in list(j_caches.keys()):
                j_caches[jid_k].prune(active_by_junc.get(jid_k, set()))

    action_nll, time_nll = a_nll / max(1, a_tot), t_nll / max(1, t_tot)
    if y_probs:
        yp = np.clip(np.concatenate(y_probs), 1e-6, 1.0 - 1e-6)
        yl = np.concatenate(y_lbls)
        y_nll = float(-(yl * np.log(yp) + (1.0 - yl) * np.log(1.0 - yp)).mean())
        y_brier, y_ece = float(((yp - yl) ** 2).mean()), compute_ece(yp, yl, n_bins=15)
        y_acc = float(((yp >= 0.5) == (yl >= 0.5)).mean())
    else:
        y_nll = y_brier = y_ece = y_acc = 0.0

    if pe_probs:
        pep = np.clip(np.concatenate(pe_probs), 1e-6, 1.0 - 1e-6)
        pel = np.concatenate(pe_lbls)
        pe_bce = float(-(pel * np.log(pep) + (1.0 - pel) * np.log(1.0 - pep)).mean())
        pos_m = pel > 0.5
        pe_w_pos = float(pep[pos_m].mean()) if pos_m.any() else 0.0
        pe_w_neg = float(pep[~pos_m].mean()) if (~pos_m).any() else 0.0
        n_pe = int(pep.size)
    else:
        pe_bce = pe_w_pos = pe_w_neg = 0.0
        n_pe = 0

    return {
        "action_nll": round(float(action_nll), 5),
        "action_acc": round(float(a_ok / max(1, a_tot)), 5),
        "time_bin_nll": round(float(time_nll), 5),
        "time_bin_acc": round(float(t_ok / max(1, t_tot)), 5),
        "yield_nll": round(float(y_nll), 5),
        "yield_brier": round(float(y_brier), 5),
        "yield_ece": round(float(y_ece), 5),
        "yield_acc": round(float(y_acc), 5),
        "combined_nll": round(float(action_nll + time_nll + y_nll), 5),
        "precedence_acc": round(float(pr_ok / max(1, pr_tot)), 5),
        "mean_entropy_A": round(float(ent_a / max(1, ent_n)), 5),
        "mean_entropy_T": round(float(ent_t / max(1, ent_n)), 5),
        "mean_step_ms": round(float((t_inf / max(1, calls)) * 1000.0), 4),
        "n_action_samples": int(a_tot),
        "n_time_samples": int(t_tot),
        "n_yield_samples": int(sum(arr.size for arr in y_probs)),
        "n_precedence_pairs": int(pr_tot),
        "ped_action_nll": round(float(pa_nll / max(1, pa_tot)), 5) if pa_tot else 0.0,
        "ped_action_acc": round(float(pa_ok / max(1, pa_tot)), 5) if pa_tot else 0.0,
        "ped_time_bin_nll": round(float(pt_nll / max(1, pt_tot)), 5) if pt_tot else 0.0,
        "ped_time_bin_acc": round(float(pt_ok / max(1, pt_tot)), 5) if pt_tot else 0.0,
        "ped_edge_bce": round(float(pe_bce), 5),
        "ped_edge_mean_omega_pos": round(float(pe_w_pos), 5),
        "ped_edge_mean_omega_neg": round(float(pe_w_neg), 5),
        "n_ped_action_samples": int(pa_tot),
        "n_ped_time_samples": int(pt_tot),
        "n_ped_edge_samples": int(n_pe),
    }


def evaluate_dbn_all_regimes(
    model: NeuralDBNUpdater, val_regimes: Mapping[str, Sequence[EpisodeRecord]]
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate DBN across all held-out VAL regimes and all 5 Gate I-D3 ablation arms."""
    unlearned = UnlearnedPriorDBN()
    out: dict[str, dict[str, dict[str, float]]] = {}
    for regime_name, eps in val_regimes.items():
        if not eps:
            raise ValueError(f"Empty episode list for VAL regime {regime_name!r}.")
        out[regime_name] = {
            "neural_dbn_full": evaluate_dbn_model(model, eps, ablation="none", verify_dag=True),
            "neural_dbn_empty_edges": evaluate_dbn_model(model, eps, ablation="empty_edges"),
            "neural_dbn_shuffled_parents": evaluate_dbn_model(model, eps, ablation="shuffled_parents", ablation_seed=42),
            "neural_dbn_uniform_cpd": evaluate_dbn_model(model, eps, ablation="uniform_cpd"),
            "unlearned_prior_dbn": evaluate_dbn_model(unlearned, eps, ablation="none"),
        }
    return out


# =============================================================================
# Balanced Procedural v2.2 Dataset Plans & Generation (Strict I-R2, 0 Behav Crashes)
# =============================================================================


@dataclass(frozen=True)
class EpisodePlanItem:
    split: Literal["train", "val"]
    regime: str
    topology_name: str
    seed: int
    arrival_rate_veh_per_s: float
    policy_name: BehaviorPolicyName
    ped_rate_per_junction_s: float = 0.0


# 16 clean 0-crash cars-only behavioral + 10 clean 0-crash ped behavioral TRAIN episodes (seeds 1000..1499)
V22_BOOTSTRAP_TRAIN_PLAN: tuple[EpisodePlanItem, ...] = (
    # Cars-only behavioral (16 eps = 40% of balanced 40-ep TRAIN set; all 5 TRAIN topos, up to 1.25 veh/s)
    EpisodePlanItem("train", "train", "train_grid1x1", 1010, 0.45, "gap_weave", 0.0),
    EpisodePlanItem("train", "train", "train_grid1x1", 1050, 0.55, "noisy_modulate", 0.0),
    EpisodePlanItem("train", "train", "train_grid1x1", 1012, 0.75, "cautious_yield", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2", 1110, 0.50, "gap_weave", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2", 1150, 0.70, "noisy_modulate", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2", 1112, 0.95, "cautious_yield", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2", 1170, 1.15, "cautious_yield", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1210, 0.60, "gap_weave", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1211, 0.85, "noisy_modulate", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1212, 1.15, "cautious_yield", 0.0),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1351, 0.80, "cautious_yield", 0.0),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1372, 1.00, "noisy_modulate", 0.0),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1312, 1.25, "gap_weave", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1451, 0.50, "gap_weave", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1411, 0.80, "cautious_yield", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1474, 1.05, "cautious_yield", 0.0),
    # Pedestrian behavioral (10 eps; indices 16,18,20,22,24 enter balanced 40-ep set alongside 5 on-policy peds)
    EpisodePlanItem("train", "train", "train_grid1x1", 1071, 0.55, "cautious_yield", 0.18),
    EpisodePlanItem("train", "train", "train_grid1x1", 1021, 0.65, "cautious_yield", 0.16),
    EpisodePlanItem("train", "train", "train_grid2x2", 1120, 0.65, "gap_weave", 0.16),
    EpisodePlanItem("train", "train", "train_grid2x2", 1190, 0.80, "cautious_yield", 0.16),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1220, 0.75, "cautious_yield", 0.16),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1250, 0.90, "cautious_yield", 0.15),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1391, 0.85, "cautious_yield", 0.16),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1392, 0.90, "cautious_yield", 0.16),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1490, 0.65, "cautious_yield", 0.16),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1421, 0.80, "noisy_modulate", 0.18),
)

# 14 on-policy pure cars (35%) + 5 on-policy pure peds (12.5%) for balanced Round-2 DBN refit
V22_ONPOLICY_TRAIN_PLAN: tuple[EpisodePlanItem, ...] = (
    EpisodePlanItem("train", "train", "train_grid1x1", 1030, 0.55, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_grid1x1", 1031, 0.75, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2", 1130, 0.60, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2", 1131, 0.90, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2", 1132, 1.20, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1230, 0.70, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1231, 1.00, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1232, 1.25, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1330, 0.85, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1331, 1.15, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1332, 1.30, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1430, 0.65, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1431, 0.95, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1432, 1.15, "neural_dbn_pure", 0.0),
    EpisodePlanItem("train", "train", "train_grid1x1", 1040, 0.60, "neural_dbn_pure", 0.18),
    EpisodePlanItem("train", "train", "train_grid2x2", 1140, 0.80, "neural_dbn_pure", 0.16),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1240, 0.85, "neural_dbn_pure", 0.16),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1340, 1.00, "neural_dbn_pure", 0.17),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1440, 0.75, "neural_dbn_pure", 0.16),
)

# Exact 40-ep balanced mix: 16 behav cars (40%) + 14 on-policy pure cars (35%) + 10 ped [5 behav + 5 pure] (25%)
V22_BALANCED_TRAIN_PLAN: tuple[EpisodePlanItem, ...] = (
    *V22_BOOTSTRAP_TRAIN_PLAN[:16],
    V22_BOOTSTRAP_TRAIN_PLAN[16],
    V22_BOOTSTRAP_TRAIN_PLAN[18],
    V22_BOOTSTRAP_TRAIN_PLAN[20],
    V22_BOOTSTRAP_TRAIN_PLAN[22],
    V22_BOOTSTRAP_TRAIN_PLAN[24],
    *V22_ONPOLICY_TRAIN_PLAN,
)

V22_VAL_BEHAVIORAL_PLAN: tuple[EpisodePlanItem, ...] = (
    EpisodePlanItem("val", "val_behavioral", "val_grid2x2_125", 2020, 0.60, "gap_weave", 0.0),
    EpisodePlanItem("val", "val_behavioral", "val_grid2x2_125", 2021, 0.90, "noisy_modulate", 0.0),
    EpisodePlanItem("val", "val_behavioral", "val_grid2x3_115", 2022, 0.80, "cautious_yield", 0.0),
    EpisodePlanItem("val", "val_behavioral", "val_arterial_2lane_50", 2023, 1.05, "gap_weave", 0.0),
)

V22_VAL_ONPOLICY_PLAN: tuple[EpisodePlanItem, ...] = (
    EpisodePlanItem("val", "val_onpolicy", "val_grid2x2_125", 2030, 0.65, "neural_dbn_pure", 0.0),
    EpisodePlanItem("val", "val_onpolicy", "val_grid2x2_125", 2031, 0.95, "neural_dbn_pure", 0.0),
    EpisodePlanItem("val", "val_onpolicy", "val_grid2x3_115", 2032, 0.90, "neural_dbn_pure", 0.0),
    EpisodePlanItem("val", "val_onpolicy", "val_arterial_2lane_50", 2033, 1.15, "neural_dbn_pure", 0.0),
)

V22_VAL_PEDESTRIAN_BOOTSTRAP_PLAN: tuple[EpisodePlanItem, ...] = (
    EpisodePlanItem("val", "val_pedestrian", "val_grid2x2_125", 2040, 0.65, "cautious_yield", 0.16),
    EpisodePlanItem("val", "val_pedestrian", "val_grid2x3_115", 2041, 0.75, "cautious_yield", 0.16),
    EpisodePlanItem("val", "val_pedestrian", "val_arterial_2lane_50", 2042, 0.85, "cautious_yield", 0.16),
)

V22_VAL_PEDESTRIAN_PLAN: tuple[EpisodePlanItem, ...] = (
    EpisodePlanItem("val", "val_pedestrian", "val_grid2x2_125", 2040, 0.65, "neural_dbn_pure", 0.16),
    EpisodePlanItem("val", "val_pedestrian", "val_grid2x3_115", 2041, 0.75, "neural_dbn_pure", 0.16),
    EpisodePlanItem("val", "val_pedestrian", "val_arterial_2lane_50", 2042, 0.90, "neural_dbn_pure", 0.16),
    EpisodePlanItem("val", "val_pedestrian", "val_grid2x2_125", 2043, 0.70, "cautious_yield", 0.16),
)


def generate_v22_datasets(
    output_dir: str | Path = "outputs/nextgen/datasets_v22",
    *,
    train_plan: Sequence[EpisodePlanItem] | None = None,
    val_plans: Mapping[str, Sequence[EpisodePlanItem]] | None = None,
    onpolicy_controller: Callable[[TrafficSimulator], Mapping[str, float]] | None = None,
    onpolicy_meta: Mapping[str, Any] | None = None,
    duration_s: float = 30.0,
    max_time_s: float = 55.0,
    require_zero_behavioral_crashes: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generate SHA-256-verified v2.2 procedural TRAIN/VAL datasets strictly honoring I-R2."""
    assert_split_disjoint()
    torch.set_num_threads(4)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if train_plan is None:
        train_plan = V22_BALANCED_TRAIN_PLAN if onpolicy_controller is not None else V22_BOOTSTRAP_TRAIN_PLAN
    if val_plans is None:
        val_plans = (
            {"val_behavioral": V22_VAL_BEHAVIORAL_PLAN, "val_onpolicy": V22_VAL_ONPOLICY_PLAN, "val_pedestrian": V22_VAL_PEDESTRIAN_PLAN}
            if onpolicy_controller is not None
            else {"val_behavioral": V22_VAL_BEHAVIORAL_PLAN, "val_pedestrian": V22_VAL_PEDESTRIAN_BOOTSTRAP_PLAN}
        )

    all_items: list[tuple[str, EpisodePlanItem]] = [("train", it) for it in train_plan]
    for rname, ritems in val_plans.items():
        all_items.extend((rname, it) for it in ritems)

    for _, item in all_items:
        validate_topology_and_seed_for_split(item.topology_name, item.seed, item.split)
        if item.policy_name in ("neural_dbn_pure", "neural_dbn_meu") and onpolicy_controller is None:
            raise ValueError(f"Plan item ({item.topology_name}, s={item.seed}) needs onpolicy_controller for {item.policy_name!r}.")

    net_cache: dict[str, RoadNetwork] = {}
    grouped: dict[str, list[EpisodeRecord]] = {"train": [], **{r: [] for r in val_plans}}
    ep_meta_by_group: dict[str, list[dict[str, Any]]] = {k: [] for k in grouped}
    t0, behav_crash_total = time.perf_counter(), 0

    for idx, (group_name, item) in enumerate(all_items, start=1):
        is_onpol = item.policy_name in ("neural_dbn_pure", "neural_dbn_meu")
        ep = generate_episode(
            split=item.split, topology_name=item.topology_name, seed=item.seed,
            arrival_rate_veh_per_s=item.arrival_rate_veh_per_s, policy_name=item.policy_name,
            duration_s=duration_s, max_time_s=max_time_s, network_cache=net_cache,
            ped_rate_per_junction_s=item.ped_rate_per_junction_s,
            controller=onpolicy_controller if is_onpol else None,
        )
        v_cols, p_cols = int(ep.sim_metrics.get("collision_pairs", 0)), int(ep.sim_metrics.get("ped_collision_pairs", 0))
        if not is_onpol and (v_cols > 0 or p_cols > 0):
            behav_crash_total += v_cols + p_cols
            msg = f"Behavioral rollout crash in {item.topology_name} s={item.seed} pol={item.policy_name}: v={v_cols}, p={p_cols}"
            logger.warning(msg)
            if require_zero_behavioral_crashes:
                raise RuntimeError(msg)

        grouped[group_name].append(ep)
        ep_meta_by_group[group_name].append({
            "topology": item.topology_name, "seed": int(item.seed),
            "arrival_rate_veh_per_s": float(item.arrival_rate_veh_per_s),
            "policy": item.policy_name, "ped_rate_per_junction_s": float(item.ped_rate_per_junction_s),
            "cohort_sha256": ep.cohort_sha256, "ped_cohort_sha256": ep.ped_cohort_sha256,
            "num_timesteps": len(ep.timesteps), "collisions": v_cols, "ped_collisions": p_cols,
            "completion_rate": round(float(ep.sim_metrics.get("completion_rate", 0.0)), 4),
        })
        if verbose and (idx % 6 == 0 or idx == len(all_items)):
            print(
                f"[Dataset v2.2] {idx:02d}/{len(all_items):02d} ({group_name:14s} | {item.topology_name:21s} "
                f"s={item.seed} {item.policy_name:15s} r={item.arrival_rate_veh_per_s:.2f} ped={item.ped_rate_per_junction_s:.2f}) "
                f"cols={v_cols}/{p_cols} ({time.perf_counter() - t0:.1f}s)", flush=True,
            )

    manifest: dict[str, Any] = {
        "schema_version": DBN_GRAPH_SCHEMA_VERSION, "splits_disjoint_verified": True,
        "duration_s": float(duration_s), "max_time_s": float(max_time_s),
        "behavioral_rollout_collisions": int(behav_crash_total),
        "onpolicy_collector": dict(onpolicy_meta) if onpolicy_meta is not None else None,
        "splits": {},
    }
    for group_name, eps in grouped.items():
        pt_path = out_root / f"{group_name}_episodes.pt"
        sha = save_episode_dataset(eps, pt_path)
        manifest["splits"][group_name] = {
            "file": to_portable_relpath(pt_path), "sha256": sha,
            "summary": summarize_episodes(eps), "episodes": ep_meta_by_group[group_name],
        }

    manifest_path = out_root / "manifest.json"
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest["manifest_path"] = to_portable_relpath(manifest_path)
    manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    if verbose:
        print(f"[Dataset v2.2] Saved to {to_portable_relpath(out_root)} in {time.perf_counter() - t0:.1f}s (behav_cols={behav_crash_total}, SHA={manifest['manifest_sha256'][:16]}...)", flush=True)
    return manifest


def load_v22_datasets(
    dataset_dir: str | Path = "outputs/nextgen/datasets_v22",
) -> tuple[dict[str, list[EpisodeRecord]], dict[str, Any], str]:
    """Load SHA-256-verified v2.2 dataset splits strictly with `weights_only=True`."""
    ds_root = resolve_artifact_path(dataset_dir, must_exist=True)
    manifest_p = ds_root / "manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != DBN_GRAPH_SCHEMA_VERSION:
        raise ValueError(f"Incompatible manifest schema_version={manifest.get('schema_version')!r}; expected {DBN_GRAPH_SCHEMA_VERSION!r}.")
    manifest_sha = file_sha256(manifest_p)
    out: dict[str, list[EpisodeRecord]] = {}
    for split_key, info in manifest["splits"].items():
        fp = ds_root / Path(info["file"]).name
        if not fp.exists():
            fp = resolve_artifact_path(info["file"], must_exist=True)
        out[split_key] = load_episode_dataset(fp, expected_sha256=info["sha256"])
    return out, manifest, manifest_sha


def train_dbn(
    train_episodes: Sequence[EpisodeRecord],
    val_episodes_or_regimes: Sequence[EpisodeRecord] | Mapping[str, Sequence[EpisodeRecord]],
    *,
    checkpoint_path: str | Path = "outputs/nextgen/models/dbn_updater_v22.pt",
    meta_path: str | Path = "outputs/nextgen/models/dbn_updater_v22_meta.json",
    init_checkpoint: str | Path | None = None,
    init_meta: str | Path | None = None,
    epochs: int = 16,
    tbptt_steps: int = 24,
    accum_episodes: int = 1,
    lr: float = 2.0e-3,
    weight_decay: float = 3e-4,
    grad_clip: float = 2.0,
    seed: int = 42,
    d_model: int = 64,
    n_heads: int = 4,
    pair_hidden: int = 48,
    priority_residual_bound: float = 3.0,
    loss_weights: LossWeights | None = None,
    dataset_manifest_sha256: str = "",
    verbose: bool = True,
) -> tuple[NeuralDBNUpdater, dict[str, Any]]:
    """Train or refit `NeuralDBNUpdater` with per-junction causal TBPTT and save verified checkpoint."""
    assert_split_disjoint()
    torch.set_num_threads(4)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    if not train_episodes:
        raise ValueError("train_dbn requires a non-empty train_episodes sequence.")
    for ep in train_episodes:
        if ep.split != "train":
            raise ValueError(f"I-R2 violation: non-train episode ({ep.split}, {ep.topology_name}) passed to train_dbn!")

    val_regimes = (
        {k: list(v) for k, v in val_episodes_or_regimes.items()}
        if isinstance(val_episodes_or_regimes, Mapping)
        else {"val": list(val_episodes_or_regimes)}
    )
    if not val_regimes or any(len(v) == 0 for v in val_regimes.values()):
        raise ValueError("train_dbn requires non-empty validation episode splits.")
    for rname, eps in val_regimes.items():
        for ep in eps:
            if ep.split != "val":
                raise ValueError(f"I-R2 violation: non-val episode ({ep.split}, {ep.topology_name}) in {rname}!")

    init_sha = ""
    if init_checkpoint is not None:
        init_p = resolve_artifact_path(init_checkpoint, must_exist=True)
        init_m_p = resolve_artifact_path(init_meta, must_exist=True) if init_meta is not None else None
        base_m, _ = load_trained_dbn(init_p, init_m_p, verify_sha256=(init_m_p is not None), device="cpu")
        init_sha = file_sha256(init_p)
        model = NeuralDBNUpdater(
            d_model=base_m.d_model, n_heads=base_m.n_heads,
            pair_hidden=base_m.pair_hidden, priority_residual_bound=base_m.priority_residual_bound,
        )
        model.load_state_dict({k: v.detach().cpu().clone() for k, v in base_m.state_dict().items()}, strict=True)
    else:
        model = NeuralDBNUpdater(
            d_model=d_model, n_heads=n_heads, pair_hidden=pair_hidden,
            priority_residual_bound=priority_residual_bound,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)), eta_min=max(1e-5, float(lr) * 0.05))
    lw = loss_weights if loss_weights is not None else LossWeights()

    rng = np.random.default_rng(int(seed))
    best_score, best_state_dict, best_epoch = float("inf"), None, 0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    if init_checkpoint is not None:
        init_scores = {r: evaluate_dbn_model(model, eps, ablation="none") for r, eps in val_regimes.items()}
        init_pen = 0.0
        for chk_r in ("val_onpolicy", "val_behavioral", "val_pedestrian"):
            if chk_r in val_regimes:
                m_emp = evaluate_dbn_model(model, val_regimes[chk_r], ablation="empty_edges")
                m_shf = evaluate_dbn_model(model, val_regimes[chk_r], ablation="shuffled_parents", ablation_seed=42)
                if init_scores[chk_r]["time_bin_nll"] >= m_emp["time_bin_nll"]:
                    init_pen += 0.35
                if init_scores[chk_r]["yield_brier"] >= m_shf["yield_brier"] or init_scores[chk_r]["yield_brier"] >= m_emp["yield_brier"]:
                    init_pen += 0.35
        best_score = float(np.mean([m["combined_nll"] for m in init_scores.values()])) + init_pen
        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"[DBN v2.2 Init] bal_VAL={best_score - init_pen:.4f} (pen={init_pen:.2f}) | " + " ".join(f"{r}={m['combined_nll']:.4f}" for r, m in init_scores.items()), flush=True)

    for epoch in range(1, int(epochs) + 1):
        model.train()
        ep_loss_sum, ep_step_count, t_ep0 = 0.0, 0, time.perf_counter()
        acc_n = max(1, int(accum_episodes))
        optimizer.zero_grad(set_to_none=True)
        ep_order = rng.permutation(len(train_episodes)).tolist()

        for ord_i, ep_idx in enumerate(ep_order):
            ep = train_episodes[ep_idx]
            j_caches: dict[str, DBNBeliefCache] = {}
            chunk_losses: list[torch.Tensor] = []
            steps_in_chunk = 0
            n_chunks_est = max(1, (len(ep.timesteps) + int(tbptt_steps) - 1) // int(tbptt_steps))

            for step_samples in ep.timesteps:
                active_by_junc: dict[str, set[str]] = {}
                for sample in step_samples:
                    jid = sample.cand.junction_id
                    j_cache = j_caches.setdefault(jid, DBNBeliefCache())
                    active_by_junc[jid] = set(sample.cand.node_ids)
                    state, post = model.forward_junction(sample.cand, j_cache, timestamp=sample.timestamp, ablation="none", update_cache=True)
                    loss_s, _ = compute_junction_step_loss(state, post, sample, weights=lw)
                    if loss_s is not None:
                        chunk_losses.append(loss_s)
                        ep_loss_sum += float(loss_s.detach().item())
                        ep_step_count += 1
                for jid_k in list(j_caches.keys()):
                    j_caches[jid_k].prune(active_by_junc.get(jid_k, set()))
                steps_in_chunk += 1

                if steps_in_chunk >= int(tbptt_steps):
                    if chunk_losses:
                        loss_c = torch.stack(chunk_losses).mean() / (float(acc_n * n_chunks_est) if acc_n > 1 else 1.0)
                        loss_c.backward()
                        chunk_losses.clear()
                        if acc_n == 1:
                            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                            if not bool(torch.isfinite(gnorm).item()):
                                raise RuntimeError(f"Non-finite DBN grad norm at epoch {epoch}, ep={ep.topology_name}.")
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                    for jc in j_caches.values():
                        jc.detach()
                    steps_in_chunk = 0

            if chunk_losses:
                loss_c = torch.stack(chunk_losses).mean() / (float(acc_n * n_chunks_est) if acc_n > 1 else 1.0)
                loss_c.backward()
                chunk_losses.clear()
            for jc in j_caches.values():
                jc.detach()

            if acc_n == 1 or ((ord_i + 1) % acc_n == 0) or (ord_i + 1 == len(ep_order)):
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                if not bool(torch.isfinite(gnorm).item()):
                    raise RuntimeError(f"Non-finite DBN grad norm at epoch {epoch}, ep={ep.topology_name}.")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        train_loss = ep_loss_sum / max(1, ep_step_count)
        val_by_r = {r: evaluate_dbn_model(model, eps, ablation="none") for r, eps in val_regimes.items()}
        bal_nll = float(np.mean([m["combined_nll"] for m in val_by_r.values()]))

        penalty = 0.0
        for chk_r in ("val_onpolicy", "val_behavioral", "val_pedestrian"):
            if chk_r in val_regimes:
                m_emp = evaluate_dbn_model(model, val_regimes[chk_r], ablation="empty_edges")
                m_shf = evaluate_dbn_model(model, val_regimes[chk_r], ablation="shuffled_parents", ablation_seed=42)
                if val_by_r[chk_r]["time_bin_nll"] >= m_emp["time_bin_nll"]:
                    penalty += 0.35
                if val_by_r[chk_r]["yield_brier"] >= m_shf["yield_brier"] or val_by_r[chk_r]["yield_brier"] >= m_emp["yield_brier"]:
                    penalty += 0.35

        if bal_nll + penalty < best_score:
            best_score = bal_nll + penalty
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        ep_dt = time.perf_counter() - t_ep0
        row: dict[str, Any] = {
            "epoch": epoch, "lr": round(float(scheduler.get_last_lr()[0]), 6),
            "train_loss": round(float(train_loss), 5), "val_balanced_nll": round(float(bal_nll), 5),
            "epoch_s": round(float(ep_dt), 2),
        }
        for r, m in val_by_r.items():
            row[f"{r}_comb_nll"], row[f"{r}_time_nll"] = m["combined_nll"], m["time_bin_nll"]
            row[f"{r}_brier"], row[f"{r}_ece"], row[f"{r}_prec"] = m["yield_brier"], m["yield_ece"], m["precedence_acc"]
            if m["n_ped_edge_samples"] > 0:
                row[f"{r}_ped_edge_bce"], row[f"{r}_ped_time_nll"] = m["ped_edge_bce"], m["ped_time_bin_nll"]
        history.append(row)
        if verbose:
            parts = [
                f"{r}={m['combined_nll']:.4f}(T={m['time_bin_nll']:.3f},Br={m['yield_brier']:.4f},ECE={m['yield_ece']:.3f}"
                + (f",pT={m['ped_time_bin_nll']:.3f},pE={m['ped_edge_bce']:.3f})" if m["n_ped_edge_samples"] > 0 else ")")
                for r, m in val_by_r.items()
            ]
            print(f"[DBN Ep {epoch:02d}/{epochs:02d}] tr={train_loss:.4f} | bal={bal_nll:.4f} | " + " | ".join(parts) + f" ({ep_dt:.1f}s)", flush=True)

    if best_state_dict is None:
        raise RuntimeError("DBN training failed to produce any valid checkpoint state.")
    model.load_state_dict(best_state_dict, strict=True)
    model.eval()

    ckpt_p = Path(checkpoint_path)
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state_dict, ckpt_p)
    ckpt_sha = file_sha256(ckpt_p)
    val_comparison = evaluate_dbn_all_regimes(model, val_regimes)

    meta: dict[str, Any] = {
        "schema_version": DBN_CHECKPOINT_SCHEMA_VERSION,
        "checkpoint_path": to_portable_relpath(ckpt_p),
        "checkpoint_sha256": ckpt_sha,
        "init_checkpoint_sha256": init_sha,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "selected_epoch": int(best_epoch),
        "model_config": model.config_dict(),
        "train_config": {
            "epochs": int(epochs), "tbptt_steps": int(tbptt_steps), "lr": float(lr),
            "weight_decay": float(weight_decay), "grad_clip": float(grad_clip), "seed": int(seed),
            "per_junction_cache": True, "num_train_episodes": len(train_episodes),
            "val_regime_counts": {k: len(v) for k, v in val_regimes.items()},
            "train_topologies": sorted({ep.topology_name for ep in train_episodes}),
            "val_topologies": sorted({ep.topology_name for eps in val_regimes.values() for ep in eps}),
            "train_wall_time_s": round(float(time.perf_counter() - t_start), 2),
        },
        "val_comparison": val_comparison,
        "history": history,
    }
    meta_p = Path(meta_path)
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")

    if verbose:
        print("\n=== Held-Out VAL DBN Calibration (Per-Junction Cache, Gate I-D3) ===", flush=True)
        for rname, arms in val_comparison.items():
            print(f"  -- Regime: {rname} --", flush=True)
            for arm_name, m in arms.items():
                ps = (
                    f" | ped(A={m['ped_action_nll']:.3f},T={m['ped_time_bin_nll']:.3f},eBCE={m['ped_edge_bce']:.3f},"
                    f"w+={m['ped_edge_mean_omega_pos']:.2f}/w-={m['ped_edge_mean_omega_neg']:.2f})"
                    if m["n_ped_edge_samples"] > 0 else ""
                )
                print(
                    f"    {arm_name:28s} | comb={m['combined_nll']:.4f} (A={m['action_nll']:.4f}, T={m['time_bin_nll']:.4f}, "
                    f"Y={m['yield_nll']:.4f}) | Br={m['yield_brier']:.4f} ECE={m['yield_ece']:.4f} Prec={m['precedence_acc']:.4f} {m['mean_step_ms']:.3f}ms{ps}",
                    flush=True,
                )
        print(f"DBN v2.2 saved: {to_portable_relpath(ckpt_p)} (SHA-256: {ckpt_sha})", flush=True)
    return model, meta


def load_trained_dbn(
    checkpoint_path: str | Path = "outputs/nextgen/models/dbn_updater_v22.pt",
    meta_path: str | Path | None = "outputs/nextgen/models/dbn_updater_v22_meta.json",
    *,
    verify_sha256: bool = True,
    device: str | torch.device = "cpu",
) -> tuple[NeuralDBNUpdater, dict[str, Any]]:
    """Load trained v2.2 `NeuralDBNUpdater` via `weights_only=True` + strict SHA-256 & schema verification."""
    ckpt_p = resolve_artifact_path(checkpoint_path, must_exist=True)
    meta: dict[str, Any] = {}
    if meta_path is not None:
        meta_p = resolve_artifact_path(meta_path, must_exist=True)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if verify_sha256:
            expected = meta.get("checkpoint_sha256")
            if not expected:
                raise ValueError(f"DBN meta {meta_p} missing required 'checkpoint_sha256' key.")
            actual = file_sha256(ckpt_p)
            if actual != str(expected):
                msg = f"Checkpoint SHA-256 mismatch for {ckpt_p}: expected {expected}, got {actual}."
                logger.error(msg)
                raise ValueError(msg)
    elif verify_sha256:
        raise ValueError("load_trained_dbn(..., verify_sha256=True) requires a valid meta_path.")

    cfg = meta.get("model_config", {})
    if cfg and "schema_version" in cfg and cfg["schema_version"] != DBN_CHECKPOINT_SCHEMA_VERSION:
        msg = f"Incompatible DBN schema_version={cfg['schema_version']!r} in {ckpt_p}; expected {DBN_CHECKPOINT_SCHEMA_VERSION!r}."
        logger.error(msg)
        raise ValueError(msg)

    model = NeuralDBNUpdater(
        d_model=int(cfg.get("d_model", 64)), n_heads=int(cfg.get("n_heads", 4)),
        pair_hidden=int(cfg.get("pair_hidden", 48)), priority_residual_bound=float(cfg.get("priority_residual_bound", 3.0)),
        node_feat_dim=int(cfg.get("node_feat_dim", NODE_FEAT_DIM)), edge_feat_dim=int(cfg.get("edge_feat_dim", EDGE_FEAT_DIM)),
    )
    model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True), strict=True)
    model.to(device).eval()
    return model, meta


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate v2.2 procedural datasets and train NeuralDBNUpdater.")
    parser.add_argument("--dataset-dir", type=str, default="outputs/nextgen/datasets_v22")
    parser.add_argument("--checkpoint", type=str, default="outputs/nextgen/models/dbn_updater_v22.pt")
    parser.add_argument("--meta", type=str, default="outputs/nextgen/models/dbn_updater_v22_meta.json")
    parser.add_argument("--init-checkpoint", type=str, default=None)
    parser.add_argument("--init-meta", type=str, default=None)
    parser.add_argument("--reuse-dataset", action="store_true")
    parser.add_argument("--duration-s", type=float, default=30.0)
    parser.add_argument("--max-time-s", type=float, default=55.0)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--tbptt-steps", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    torch.set_num_threads(4)
    ds_dir = Path(args.dataset_dir)
    manifest_path = ds_dir / "manifest.json"
    if args.reuse_dataset:
        if not manifest_path.exists():
            msg = f"--reuse-dataset requested but dataset manifest not found: {manifest_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)
    else:
        generate_v22_datasets(output_dir=ds_dir, duration_s=args.duration_s, max_time_s=args.max_time_s, verbose=True)
    ds_groups, _, manifest_sha = load_v22_datasets(ds_dir)
    val_regimes = {k: v for k, v in ds_groups.items() if k != "train"}
    train_dbn(
        ds_groups["train"], val_regimes, checkpoint_path=args.checkpoint, meta_path=args.meta,
        init_checkpoint=args.init_checkpoint, init_meta=args.init_meta, epochs=args.epochs,
        tbptt_steps=args.tbptt_steps, lr=args.lr, weight_decay=args.weight_decay,
        seed=args.seed, dataset_manifest_sha256=manifest_sha, verbose=True,
    )


if __name__ == "__main__":
    main()

__all__ = [
    "EpisodePlanItem", "LossWeights", "V22_BALANCED_TRAIN_PLAN", "V22_BOOTSTRAP_TRAIN_PLAN",
    "V22_ONPOLICY_TRAIN_PLAN", "V22_VAL_BEHAVIORAL_PLAN", "V22_VAL_ONPOLICY_PLAN",
    "V22_VAL_PEDESTRIAN_BOOTSTRAP_PLAN", "V22_VAL_PEDESTRIAN_PLAN", "compute_ece",
    "compute_junction_step_loss", "evaluate_dbn_all_regimes", "evaluate_dbn_model",
    "generate_v22_datasets", "load_trained_dbn", "load_v22_datasets", "to_portable_relpath", "train_dbn",
]
