"""Closed-loop minimal-objective MAPPO trainer & held-out VAL evaluator for Stage 4 weaving policy.

Strict scientific invariants:
- Minimal unbiased objective:
      r_i^t = -dt * (1 - v_i^t / v_max_i) - lambda_coll * I(collision_i^t)
              - 0.002 * (a_i^t / a_max_i)^2
  Zero heuristic safety cushions, zero stop-line hard-stop hacks, zero event rules.
- I-R2 strict split isolation: trains ONLY on `TRAIN` topologies/seeds (1000..1999),
  selects best checkpoint strictly on `VAL` topologies/seeds (2000..2099), and raises
  `ValueError` on any attempt to touch `ZERO_SHOT_TEST` topologies or seeds.
- I-D2 causal ablation verification: evaluates `neural_dbn_pure`, `neural_dbn_meu`, and
  all three DBN ablations (`empty_edges`, `uniform_cpd`, `shuffled_parents`) on identical
  SHA-256 held-out VAL cohorts plus matched-state counterfactual `action_L1_delta`.
- Tamper-evident `weights_only=True` + SHA-256 checkpoint persistence.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nextgen.data.dataset import file_sha256, load_episode_dataset
from nextgen.data.splits import (
    ALL_TOPOLOGIES,
    TRAIN_TOPOLOGIES,
    VAL_TOPOLOGIES,
    assert_split_disjoint,
    validate_topology_and_seed_for_split,
)
from nextgen.dbn.cpd import (
    AblationMode,
    DBNBeliefCache,
    N_ACTION,
)
from nextgen.dbn.graph import (
    EDGE_TYPE_CONFLICT,
    EDGE_TYPE_FOLLOW,
    EDGE_TYPE_PEDESTRIAN,
    N_TIME_BINS,
    R_COMM_DEFAULT_M,
    TIME_BIN_OFFSETS_S,
    extract_candidate_graph,
    movement_curve_speed_mps,
)
from nextgen.dbn.neural_updater import NeuralDBNUpdater
from nextgen.env.demand import DemandCohort, generate_random_demand
from nextgen.env.network import RoadNetwork
from nextgen.env.simulator import TrafficSimulator, VehicleV2VState
from nextgen.policy.coordinator import CoordinatorMode, EmergentDBNCoordinator, resolve_artifact_path
from nextgen.policy.meu import MEUConfig, select_meu_action
from nextgen.policy.weaving_policy import (
    DBNWeavingPolicy,
    EGO_FEAT_DIM,
    PARENT_FEAT_DIM,
    PolicyBatch,
    VehicleDBNContext,
    accel_to_norm_action,
    norm_action_to_accel,
    pack_contexts_to_batch,
)
from nextgen.train.train_dbn import (
    LossWeights,
    compute_junction_step_loss,
    evaluate_dbn_model,
    load_trained_dbn,
)


# =============================================================================
# Strict Split-Guarded Environment Factory (Gate I-R2)
# =============================================================================


def make_split_episode(
    topology_name: str,
    seed: int,
    split: Literal["train", "val"],
    *,
    duration_s: float = 30.0,
    arrival_rate_veh_per_s: float = 0.65,
    dt_ctrl: float = 0.10,
    dt_phys: float = 0.02,
    r_comm_m: float = R_COMM_DEFAULT_M,
    network_cache: dict[str, RoadNetwork] | None = None,
) -> tuple[RoadNetwork, DemandCohort, TrafficSimulator]:
    """Build a strictly split-validated `(network, demand, simulator)` episode (enforces I-R2)."""
    spec = validate_topology_and_seed_for_split(topology_name, int(seed), split)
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
    sim = TrafficSimulator(
        network,
        demand,
        dt_ctrl=float(dt_ctrl),
        dt_phys=float(dt_phys),
        signal_mode="none",
        r_comm_m=float(r_comm_m),
    )
    return network, demand, sim


# =============================================================================
# Minimal Unbiased Reward & Per-Vehicle GAE Buffer
# =============================================================================


@dataclass(frozen=True)
class MinimalRewardConfig:
    """Exact minimal unbiased reward: zero collisions + minimal travel-time delay."""

    collision_penalty: float = 40.0
    effort_weight: float = 0.002


def compute_step_minimal_rewards(
    prev_states: Mapping[str, VehicleV2VState],
    next_states: Mapping[str, VehicleV2VState],
    cmds: Mapping[str, float],
    collided_vids: set[str],
    dt_ctrl: float,
    cfg: MinimalRewardConfig = MinimalRewardConfig(),
) -> dict[str, float]:
    """Compute exact minimal unbiased per-vehicle reward:
    `r_i^t = -dt * (1 - v_i / v_max) - lambda_coll * I(coll_i) - 0.002 * (a_i / a_max)^2`.
    """
    rewards: dict[str, float] = {}
    for vid, st_prev in prev_states.items():
        st_next = next_states.get(vid)
        v_cur = float(st_next.v) if st_next is not None else float(st_prev.v)
        v_max = max(1.0, float(st_prev.v_max))
        a_max = max(1.0, float(st_prev.a_max))
        a_cmd = float(cmds.get(vid, 0.0))

        delay_pen = float(dt_ctrl) * max(0.0, 1.0 - min(v_cur, v_max) / v_max)
        coll_pen = float(cfg.collision_penalty) if vid in collided_vids else 0.0
        eff_pen = float(cfg.effort_weight) * ((a_cmd / a_max) ** 2)
        rewards[vid] = -(delay_pen + coll_pen + eff_pen)
    return rewards


@dataclass
class _StoredSample:
    ego_feat: np.ndarray        # float32 [EGO_FEAT_DIM]
    parent_feats: np.ndarray    # float32 [K_p, PARENT_FEAT_DIM]
    parent_omegas: np.ndarray   # float32 [K_p]
    raw_z: float
    old_log_prob: float
    value: float
    reward: float
    advantage: float = 0.0
    ret: float = 0.0


def _pack_samples(samples: Sequence[_StoredSample], device: torch.device) -> tuple[PolicyBatch, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = len(samples)
    ego_arr = np.stack([s.ego_feat for s in samples], axis=0)
    pf_list: list[np.ndarray] = []
    po_list: list[np.ndarray] = []
    pd_list: list[np.ndarray] = []
    for idx, s in enumerate(samples):
        k = int(s.parent_feats.shape[0])
        if k > 0:
            pf_list.append(s.parent_feats)
            po_list.append(s.parent_omegas)
            pd_list.append(np.full((k,), idx, dtype=np.int64))
    if pf_list:
        pf_arr = np.concatenate(pf_list, axis=0)
        po_arr = np.concatenate(po_list, axis=0)
        pd_arr = np.concatenate(pd_list, axis=0)
    else:
        pf_arr = np.zeros((0, PARENT_FEAT_DIM), dtype=np.float32)
        po_arr = np.zeros((0,), dtype=np.float32)
        pd_arr = np.zeros((0,), dtype=np.int64)

    batch = PolicyBatch(
        ego_feats=torch.from_numpy(ego_arr).to(device=device, dtype=torch.float32),
        parent_feats=torch.from_numpy(pf_arr).to(device=device, dtype=torch.float32),
        parent_omegas=torch.from_numpy(po_arr).to(device=device, dtype=torch.float32),
        parent_dst=torch.from_numpy(pd_arr).to(device=device, dtype=torch.long),
    )
    raw_z = torch.tensor([s.raw_z for s in samples], dtype=torch.float32, device=device)
    old_lp = torch.tensor([s.old_log_prob for s in samples], dtype=torch.float32, device=device)
    adv = torch.tensor([s.advantage for s in samples], dtype=torch.float32, device=device)
    ret = torch.tensor([s.ret for s in samples], dtype=torch.float32, device=device)
    return batch, raw_z, old_lp, adv, ret


# =============================================================================
# Phase A: Pure-DBN MEU Self-Distillation Warmstart (Strictly on TRAIN Split)
# =============================================================================


@dataclass
class _WarmstartItem:
    ego_feat: np.ndarray
    parent_feats: np.ndarray
    parent_omegas: np.ndarray
    u_target: float
    ret_target: float
    weight: float


def _collect_meu_warmstart_data(
    dbn_model: NeuralDBNUpdater,
    episodes_cfg: Sequence[tuple[str, int, float]],
    *,
    duration_s: float = 30.0,
    max_time_s: float = 75.0,
    gamma: float = 0.985,
    reward_cfg: MinimalRewardConfig = MinimalRewardConfig(),
    network_cache: dict[str, RoadNetwork] | None = None,
) -> list[_WarmstartItem]:
    """Collect pure CS 238 DBN-MEU trajectories strictly on TRAIN topologies for warmstart."""
    dummy_pol = DBNWeavingPolicy()
    meu_cfg = MEUConfig(gamma_dev=0.0)
    items: list[_WarmstartItem] = []

    for topo_name, seed, rate in episodes_cfg:
        net, _, sim = make_split_episode(
            topo_name,
            seed,
            "train",
            duration_s=duration_s,
            arrival_rate_veh_per_s=rate,
            network_cache=network_cache,
        )
        coord = EmergentDBNCoordinator(
            dbn_model,
            dummy_pol,
            mode="meu",
            ablation="none",
            meu_config=meu_cfg,
            deterministic=True,
        )
        coord.reset(net)

        # Record per-vehicle trajectories to compute exact discounted minimal-reward return targets
        per_veh: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]]] = {}

        while not sim.is_done and sim.t < max_time_s - 1e-9:
            v2v = sim.get_v2v_states()
            if not v2v:
                sim.step({})
                continue
            bundle = coord.infer_contexts(net, v2v, float(sim.t))
            cmds: dict[str, float] = {}
            step_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = {}

            for vid, ctx in bundle.contexts.items():
                st = ctx.state
                res = select_meu_action(ctx, net, 0.0, config=meu_cfg)
                a_star = max(float(st.a_min), min(float(st.a_max), float(res.a_star)))
                cmds[vid] = a_star
                u_t = float(accel_to_norm_action(a_star, st.a_min, st.a_max))
                # Upweight active DBN interaction steps slightly so conflict/follow modulation learns sharply
                has_active_parent = (ctx.parent_omegas.size > 0 and float(ctx.parent_omegas.max()) > 0.25)
                w = 2.5 if (has_active_parent and a_star < -0.15) else (1.5 if has_active_parent else 1.0)
                step_data[vid] = (ctx.ego_feat.copy(), ctx.parent_feats.copy(), ctx.parent_omegas.copy(), u_t, w)

            step_res = sim.step(cmds)
            collided = {ev.veh_i for ev in step_res.step_collisions} | {ev.veh_j for ev in step_res.step_collisions}
            next_v2v = sim.get_v2v_states()
            rews = compute_step_minimal_rewards(v2v, next_v2v, cmds, collided, sim.dt_ctrl, reward_cfg)

            for vid, (ef, pf, po, u_t, w) in step_data.items():
                per_veh.setdefault(vid, []).append((ef, pf, po, u_t, rews[vid], w))

        for traj in per_veh.values():
            g_ret = 0.0
            for ef, pf, po, u_t, r_t, w in reversed(traj):
                g_ret = r_t + gamma * g_ret
                items.append(_WarmstartItem(ef, pf, po, u_t, g_ret, w))

    return items


def _run_warmstart(
    policy: DBNWeavingPolicy,
    items: Sequence[_WarmstartItem],
    *,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> dict[str, float]:
    """Fit `DBNWeavingPolicy` actor + critic cleanly to pure DBN-MEU warmstart samples."""
    policy.to(device)
    policy.train()
    opt = torch.optim.AdamW(policy.parameters(), lr=float(lr), weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)), eta_min=3e-4)
    rng = np.random.default_rng(int(seed))
    n = len(items)
    last_a_loss = 0.0
    last_v_loss = 0.0

    for ep in range(1, int(epochs) + 1):
        perm = rng.permutation(n)
        a_sum = 0.0
        v_sum = 0.0
        n_batches = 0
        for start in range(0, n, int(batch_size)):
            idxs = perm[start : start + int(batch_size)]
            sub = [items[int(k)] for k in idxs]
            ego_arr = np.stack([s.ego_feat for s in sub], axis=0)
            pf_l, po_l, pd_l = [], [], []
            for bi, s in enumerate(sub):
                k = int(s.parent_feats.shape[0])
                if k > 0:
                    pf_l.append(s.parent_feats)
                    po_l.append(s.parent_omegas)
                    pd_l.append(np.full((k,), bi, dtype=np.int64))
            if pf_l:
                pf_arr = np.concatenate(pf_l, axis=0)
                po_arr = np.concatenate(po_l, axis=0)
                pd_arr = np.concatenate(pd_l, axis=0)
            else:
                pf_arr = np.zeros((0, PARENT_FEAT_DIM), dtype=np.float32)
                po_arr = np.zeros((0,), dtype=np.float32)
                pd_arr = np.zeros((0,), dtype=np.int64)

            batch = PolicyBatch(
                ego_feats=torch.from_numpy(ego_arr).to(device),
                parent_feats=torch.from_numpy(pf_arr).to(device),
                parent_omegas=torch.from_numpy(po_arr).to(device),
                parent_dst=torch.from_numpy(pd_arr).to(device),
            )
            u_tgt = torch.tensor([s.u_target for s in sub], dtype=torch.float32, device=device).clamp(-0.98, 0.98)
            v_tgt = torch.tensor([s.ret_target for s in sub], dtype=torch.float32, device=device)
            w_t = torch.tensor([s.weight for s in sub], dtype=torch.float32, device=device)

            raw_mu, _, val = policy.forward_batch(batch)
            u_pred = torch.tanh(raw_mu)
            a_loss = (w_t * F.smooth_l1_loss(u_pred, u_tgt, beta=0.10, reduction="none")).mean()
            v_loss = F.smooth_l1_loss(val, v_tgt, beta=1.0)
            loss = a_loss + 0.15 * v_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
            opt.step()
            a_sum += float(a_loss.detach().item())
            v_sum += float(v_loss.detach().item())
            n_batches += 1
        sched.step()
        last_a_loss = a_sum / max(1, n_batches)
        last_v_loss = v_sum / max(1, n_batches)

    if verbose:
        print(
            f"[Warmstart] {n} TRAIN DBN-MEU samples, {epochs} epochs | actor_loss={last_a_loss:.4f} value_loss={last_v_loss:.4f}",
            flush=True,
        )
    return {"n_samples": n, "actor_loss": round(last_a_loss, 5), "value_loss": round(last_v_loss, 5)}


# =============================================================================
# Phase B: Closed-Loop Pure-Policy MAPPO Rollout & Clipped PPO Update
# =============================================================================


@torch.no_grad()
def _collect_mappo_rollout(
    dbn_model: NeuralDBNUpdater,
    policy: DBNWeavingPolicy,
    topology_name: str,
    seed: int,
    arrival_rate: float,
    *,
    duration_s: float = 28.0,
    max_time_s: float = 70.0,
    gamma: float = 0.985,
    gae_lambda: float = 0.95,
    reward_cfg: MinimalRewardConfig = MinimalRewardConfig(),
    device: torch.device = torch.device("cpu"),
    network_cache: dict[str, RoadNetwork] | None = None,
) -> tuple[list[_StoredSample], dict[str, Any]]:
    """Run one closed-loop `mode='pure'` rollout (NO runtime MEU shield!) on TRAIN split."""
    net, _, sim = make_split_episode(
        topology_name,
        seed,
        "train",
        duration_s=duration_s,
        arrival_rate_veh_per_s=arrival_rate,
        network_cache=network_cache,
    )
    coord = EmergentDBNCoordinator(
        dbn_model,
        policy,
        mode="pure",
        ablation="none",
        deterministic=False,
        device=device,
    )
    coord.reset(net)
    policy.eval()

    per_veh_traj: dict[str, list[_StoredSample]] = {}

    while not sim.is_done and sim.t < max_time_s - 1e-9:
        v2v = sim.get_v2v_states()
        if not v2v:
            sim.step({})
            continue

        bundle = coord.infer_contexts(net, v2v, float(sim.t))
        vids = sorted(bundle.contexts.keys())
        ctxs = [bundle.contexts[vid] for vid in vids]
        batch = pack_contexts_to_batch(ctxs, device=device)
        u_act, raw_z, log_prob, val = policy.sample_action(batch, deterministic=False)

        u_np = u_act.cpu().numpy()
        z_np = raw_z.cpu().numpy()
        lp_np = log_prob.cpu().numpy()
        v_np = val.cpu().numpy()

        cmds: dict[str, float] = {}
        for i, vid in enumerate(vids):
            st = ctxs[i].state
            cmds[vid] = float(norm_action_to_accel(float(u_np[i]), st.a_min, st.a_max))

        step_res = sim.step(cmds)
        collided = {ev.veh_i for ev in step_res.step_collisions} | {ev.veh_j for ev in step_res.step_collisions}
        next_v2v = sim.get_v2v_states()
        rews = compute_step_minimal_rewards(v2v, next_v2v, cmds, collided, sim.dt_ctrl, reward_cfg)

        for i, vid in enumerate(vids):
            ctx = ctxs[i]
            per_veh_traj.setdefault(vid, []).append(
                _StoredSample(
                    ego_feat=ctx.ego_feat.copy(),
                    parent_feats=ctx.parent_feats.copy(),
                    parent_omegas=ctx.parent_omegas.copy(),
                    raw_z=float(z_np[i]),
                    old_log_prob=float(lp_np[i]),
                    value=float(v_np[i]),
                    reward=float(rews[vid]),
                )
            )

    # Compute exact per-vehicle GAE(gamma, lambda)
    all_samples: list[_StoredSample] = []
    for traj in per_veh_traj.values():
        gae = 0.0
        next_val = 0.0
        for s in reversed(traj):
            delta = s.reward + gamma * next_val - s.value
            gae = delta + gamma * gae_lambda * gae
            s.advantage = float(gae)
            s.ret = float(gae + s.value)
            next_val = s.value
        all_samples.extend(traj)

    return all_samples, sim.episode_metrics()


def _ppo_update(
    policy: DBNWeavingPolicy,
    optimizer: torch.optim.Optimizer,
    samples: Sequence[_StoredSample],
    *,
    ppo_epochs: int = 4,
    batch_size: int = 256,
    clip_eps: float = 0.18,
    vf_coef: float = 0.5,
    ent_coef: float = 0.0015,
    max_grad_norm: float = 1.0,
    target_kl: float = 0.03,
    rng: np.random.Generator,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float]:
    """Run clipped MAPPO actor-critic updates with KL early stopping."""
    policy.train()
    n = len(samples)
    if n < 16:
        return {"pi_loss": 0.0, "vf_loss": 0.0, "kl": 0.0}

    # Global advantage normalization across rollout batch
    adv_all = np.array([s.advantage for s in samples], dtype=np.float64)
    adv_mean = float(adv_all.mean())
    adv_std = float(adv_all.std()) + 1e-8
    for s in samples:
        s.advantage = float((s.advantage - adv_mean) / adv_std)

    pi_sum = 0.0
    vf_sum = 0.0
    kl_sum = 0.0
    updates = 0

    for _ in range(int(ppo_epochs)):
        perm = rng.permutation(n)
        ep_kl = 0.0
        ep_cnt = 0
        for start in range(0, n, int(batch_size)):
            idxs = perm[start : start + int(batch_size)]
            if idxs.size < 8:
                continue
            sub = [samples[int(k)] for k in idxs]
            batch, raw_z, old_lp, adv, ret = _pack_samples(sub, device)

            new_lp, ent, val = policy.evaluate_actions(batch, raw_z)
            log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)
            approx_kl = float(((ratio - 1.0) - log_ratio).mean().detach().item())

            surr1 = ratio * adv
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
            pi_loss = -torch.min(surr1, surr2).mean()
            vf_loss = F.smooth_l1_loss(val, ret, beta=2.0)
            ent_loss = -ent.mean()
            loss = pi_loss + vf_coef * vf_loss + ent_coef * ent_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), float(max_grad_norm))
            optimizer.step()

            pi_sum += float(pi_loss.detach().item())
            vf_sum += float(vf_loss.detach().item())
            kl_sum += approx_kl
            ep_kl += approx_kl
            updates += 1
            ep_cnt += 1

        if ep_cnt > 0 and (ep_kl / ep_cnt) > float(target_kl):
            break

    return {
        "pi_loss": round(pi_sum / max(1, updates), 5),
        "vf_loss": round(vf_sum / max(1, updates), 5),
        "kl": round(kl_sum / max(1, updates), 5),
    }


# =============================================================================
# Phase C: Optional Gentle Joint Fine-Tuning (DBN + Policy with DBN NLL Anchor)
# =============================================================================


def _build_differentiable_junction_batch(
    state: Any,
    post: Any,
    v2v_states: Mapping[str, VehicleV2VState],
    network: RoadNetwork,
    r_comm_m: float,
    device: torch.device,
) -> tuple[list[str], PolicyBatch]:
    """Build differentiable `PolicyBatch` tensors retaining autograd through `post` into DBN."""
    g = state.graph
    n = g.num_nodes
    offsets_t = torch.tensor(TIME_BIN_OFFSETS_S, dtype=post.b_T.dtype, device=device)

    vids: list[str] = []
    ego_rows: list[torch.Tensor] = []
    node_to_row: dict[int, int] = {}

    for i in range(n):
        vid = g.node_ids[i]
        st = v2v_states.get(vid)
        if st is None:
            continue
        mov = network.movements.get(st.upcoming_movement_id) if st.upcoming_movement_id is not None else None
        v_max = max(1.0, float(st.v_max))
        a_scale = max(1.0, float(st.a_max), abs(float(st.a_min)))
        v_mov_cap = movement_curve_speed_mps(mov, st.v_max) if mov is not None else v_max
        kin = torch.tensor(
            [
                float(st.v) / v_max,
                max(-1.0, min(1.0, float(st.a) / a_scale)),
                max(-0.25, min(1.0, float(st.dist_to_junction) / r_comm_m)) if math.isfinite(st.dist_to_junction) else 1.0,
                max(-0.2, min(1.5, float(st.free_eta) / 10.0)) if math.isfinite(st.free_eta) else 1.5,
                1.0 if st.turn_intent == "L" else 0.0,
                1.0 if st.turn_intent == "S" else 0.0,
                1.0 if st.turn_intent == "R" else 0.0,
                max(0.0, min(1.0, v_mov_cap / v_max)),
                max(0.0, min(1.0, min(v_max, float(st.speed_limit)) / v_max)),
                1.0 if st.in_junction else 0.0,
            ],
            dtype=post.b_A.dtype,
            device=device,
        )
        ego_row = torch.cat([kin, post.b_A[i], post.b_T[i], post.p_yield[i].unsqueeze(0)], dim=0)
        node_to_row[i] = len(vids)
        vids.append(vid)
        ego_rows.append(ego_row)

    if not ego_rows:
        return [], PolicyBatch(
            ego_feats=torch.zeros((0, EGO_FEAT_DIM), dtype=post.b_A.dtype, device=device),
            parent_feats=torch.zeros((0, PARENT_FEAT_DIM), dtype=post.b_A.dtype, device=device),
            parent_omegas=torch.zeros((0,), dtype=post.b_A.dtype, device=device),
            parent_dst=torch.zeros((0,), dtype=torch.long, device=device),
        )

    p_rows: list[torch.Tensor] = []
    p_oms: list[torch.Tensor] = []
    p_dsts: list[int] = []

    for i, row_i in node_to_row.items():
        st_i = v2v_states[g.node_ids[i]]
        for e in g.in_edges[i]:
            j = int(g.src[e])
            w_e = post.edge_probs_used[e].clamp(0.0, 1.0)
            b_a_j = post.b_A[j]
            b_t_j = post.b_T[j]
            p_ov = post.p_overlap[e].clamp(0.0, 1.0)
            etype = int(g.edge_types[e])

            e_delta = torch.dot(b_t_j, offsets_t)
            var_delta = torch.dot(b_t_j, (offsets_t - e_delta) ** 2).clamp_min(1e-6)
            std_tau = torch.sqrt(var_delta)

            e_ti_j = float(g.tau_in_src[e]) + e_delta
            e_to_j = float(g.tau_out_src[e]) + e_delta
            ti_i = float(g.tau_in_dst[e])
            to_i = float(g.tau_out_dst[e])

            if etype == EDGE_TYPE_FOLLOW:
                ov_margin = e_to_j - ti_i
                clear_gap = e_to_j - ti_i
            else:
                ov_margin = torch.minimum(e_to_j, torch.tensor(to_i, dtype=e_to_j.dtype, device=device)) - torch.maximum(
                    e_ti_j, torch.tensor(ti_i, dtype=e_ti_j.dtype, device=device)
                )
                clear_gap = e_to_j - ti_i

            if etype == EDGE_TYPE_FOLLOW:
                st_j = v2v_states.get(g.node_ids[j])
                gap = float(st_i.leader_gap_m) if (st_j is not None and st_i.leader_id == st_j.id and math.isfinite(st_i.leader_gap_m)) else 30.0
                gap_c = max(0.0, min(90.0, gap))
                rel_v = (float(st_j.v) - float(st_i.v)) if st_j is not None else 0.0
                f_tail = torch.tensor(
                    [0.0, 1.0, 0.0, gap_c / 30.0, 1.0 / (1.0 + gap_c / 8.0), max(-1.5, min(1.5, rel_v / 15.0))],
                    dtype=b_a_j.dtype,
                    device=device,
                )
            else:
                f_tail = torch.tensor(
                    [1.0 if etype == EDGE_TYPE_CONFLICT else 0.0, 0.0, 1.0 if etype == EDGE_TYPE_PEDESTRIAN else 0.0, 0.0, 0.0, 0.0],
                    dtype=b_a_j.dtype,
                    device=device,
                )

            p_row = torch.cat(
                [
                    w_e.unsqueeze(0),
                    b_a_j,
                    b_t_j,
                    p_ov.unsqueeze(0),
                    (e_ti_j / 10.0).clamp(-0.5, 2.0).unsqueeze(0),
                    (e_to_j / 10.0).clamp(-0.5, 2.0).unsqueeze(0),
                    (std_tau / 2.0).clamp(0.0, 2.0).unsqueeze(0),
                    torch.tensor([max(-0.5, min(2.0, ti_i / 10.0)), max(-0.5, min(2.0, to_i / 10.0))], dtype=b_a_j.dtype, device=device),
                    (ov_margin / 2.0).clamp(-2.5, 2.5).unsqueeze(0),
                    (clear_gap / 4.0).clamp(-2.0, 2.5).unsqueeze(0),
                    f_tail,
                ],
                dim=0,
            )
            p_rows.append(p_row)
            p_oms.append(w_e)
            p_dsts.append(row_i)

    ego_feats = torch.stack(ego_rows, dim=0)
    if p_rows:
        parent_feats = torch.stack(p_rows, dim=0)
        parent_omegas = torch.stack(p_oms, dim=0)
        parent_dst = torch.tensor(p_dsts, dtype=torch.long, device=device)
    else:
        parent_feats = torch.zeros((0, PARENT_FEAT_DIM), dtype=post.b_A.dtype, device=device)
        parent_omegas = torch.zeros((0,), dtype=post.b_A.dtype, device=device)
        parent_dst = torch.zeros((0,), dtype=torch.long, device=device)

    return vids, PolicyBatch(ego_feats, parent_feats, parent_omegas, parent_dst)


def _try_gentle_joint_finetune(
    base_dbn: NeuralDBNUpdater,
    base_policy: DBNWeavingPolicy,
    *,
    train_dbn_eps: Sequence[Any],
    val_dbn_eps: Sequence[Any],
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    network_cache: dict[str, RoadNetwork] | None = None,
    verbose: bool = True,
) -> tuple[NeuralDBNUpdater, DBNWeavingPolicy, dict[str, float]]:
    """Test gentle joint fine-tuning of DBN + Policy with strict Stage 3 DBN NLL anchor loss."""
    dbn_ft = NeuralDBNUpdater(
        d_model=base_dbn.d_model,
        n_heads=base_dbn.n_heads,
        pair_hidden=base_dbn.pair_hidden,
        priority_residual_bound=base_dbn.priority_residual_bound,
    ).to(device)
    dbn_ft.load_state_dict({k: v.detach().cpu().clone() for k, v in base_dbn.state_dict().items()})

    pol_ft = DBNWeavingPolicy(
        ego_dim=base_policy.ego_dim,
        parent_dim=base_policy.parent_dim,
        d_ego=base_policy.d_ego,
        d_msg=base_policy.d_msg,
        d_max=base_policy.d_max,
        d_hidden=base_policy.d_hidden,
    ).to(device)
    pol_ft.load_state_dict({k: v.detach().cpu().clone() for k, v in base_policy.state_dict().items()})

    opt = torch.optim.AdamW(
        [
            {"params": dbn_ft.parameters(), "lr": 8e-5, "weight_decay": 3e-4},
            {"params": pol_ft.parameters(), "lr": 1.2e-4, "weight_decay": 1e-4},
        ]
    )
    rng = np.random.default_rng(int(seed) + 777)
    loss_w = LossWeights()
    reward_cfg = MinimalRewardConfig()
    rollout_specs = [
        ("train_grid1x1", 1110, 0.65),
        ("train_grid2x2", 1111, 0.70),
        ("train_grid2x3_asym", 1112, 0.75),
    ]

    for round_i, (topo_name, ep_seed, rate) in enumerate(rollout_specs):
        # 1. Collect one closed-loop pure rollout + replay differentiated graph steps for policy gradient
        net, _, sim = make_split_episode(
            topo_name, ep_seed, "train", duration_s=24.0, arrival_rate_veh_per_s=rate, network_cache=network_cache
        )
        coord = EmergentDBNCoordinator(dbn_ft, pol_ft, mode="pure", ablation="none", deterministic=False, device=device)
        coord.reset(net)
        pol_ft.eval()
        dbn_ft.eval()

        step_records: list[tuple[float, dict[str, VehicleV2VState], dict[str, tuple[float, float, float, float]]]] = []
        per_veh_traj: dict[str, list[tuple[int, float, float]]] = {}

        s_idx = 0
        while not sim.is_done and sim.t < 58.0:
            t_before = float(sim.t)
            v2v = sim.get_v2v_states()
            if not v2v:
                sim.step({})
                continue
            with torch.no_grad():
                bundle = coord.infer_contexts(net, v2v, t_before)
                vids = sorted(bundle.contexts.keys())
                ctxs = [bundle.contexts[vid] for vid in vids]
                batch = pack_contexts_to_batch(ctxs, device=device)
                u_act, raw_z, old_lp, val = pol_ft.sample_action(batch, deterministic=False)

            u_np = u_act.cpu().numpy()
            z_np = raw_z.cpu().numpy()
            lp_np = old_lp.cpu().numpy()
            v_np = val.cpu().numpy()
            cmds = {vid: float(norm_action_to_accel(float(u_np[i]), ctxs[i].state.a_min, ctxs[i].state.a_max)) for i, vid in enumerate(vids)}

            step_res = sim.step(cmds)
            collided = {ev.veh_i for ev in step_res.step_collisions} | {ev.veh_j for ev in step_res.step_collisions}
            next_v2v = sim.get_v2v_states()
            rews = compute_step_minimal_rewards(v2v, next_v2v, cmds, collided, sim.dt_ctrl, reward_cfg)

            step_meta = {vid: (float(z_np[i]), float(lp_np[i]), float(v_np[i]), float(rews[vid])) for i, vid in enumerate(vids)}
            step_records.append((t_before, v2v, step_meta))
            for i, vid in enumerate(vids):
                per_veh_traj.setdefault(vid, []).append((s_idx, float(rews[vid]), float(v_np[i])))
            s_idx += 1

        # Compute GAE advantages indexed by (step_idx, vid)
        adv_map: dict[tuple[int, str], tuple[float, float]] = {}
        all_advs: list[float] = []
        for vid, traj in per_veh_traj.items():
            gae = 0.0
            nxt_v = 0.0
            for st_i, r_t, v_t in reversed(traj):
                delta = r_t + 0.985 * nxt_v - v_t
                gae = delta + 0.985 * 0.95 * gae
                adv_map[(st_i, vid)] = (gae, gae + v_t)
                all_advs.append(gae)
                nxt_v = v_t
        if not all_advs:
            continue
        adv_mu = float(np.mean(all_advs))
        adv_sd = float(np.std(all_advs)) + 1e-8

        # 2. Truncated-BPTT joint step: PPO loss flowing through DBN + DBN proper-scoring NLL anchor
        dbn_ft.train()
        pol_ft.train()
        cache = DBNBeliefCache()
        chunk_rl_losses: list[torch.Tensor] = []

        for st_i, (t_val, v2v, step_meta) in enumerate(step_records):
            hoods: dict[str, list[VehicleV2VState]] = {j.junction_id: [] for j in net.intersections}
            for st in v2v.values():
                if st.current_junction in hoods:
                    jxy = net.junctions[st.current_junction].xy
                    if math.hypot(st.x - jxy[0], st.y - jxy[1]) <= R_COMM_DEFAULT_M + 1e-9:
                        hoods[st.current_junction].append(st)

            for jid in sorted(hoods.keys()):
                vehs = sorted(hoods[jid], key=lambda s: s.id)
                if not vehs:
                    continue
                cand = extract_candidate_graph(jid, vehs, net)
                state_j, post_j = dbn_ft.forward_junction(cand, cache, timestamp=t_val, update_cache=True)
                vids_j, diff_batch = _build_differentiable_junction_batch(state_j, post_j, v2v, net, R_COMM_DEFAULT_M, device)
                if not vids_j:
                    continue
                rz_t = torch.tensor([step_meta[v][0] for v in vids_j], dtype=torch.float32, device=device)
                olp_t = torch.tensor([step_meta[v][1] for v in vids_j], dtype=torch.float32, device=device)
                adv_t = torch.tensor([(adv_map[(st_i, v)][0] - adv_mu) / adv_sd for v in vids_j], dtype=torch.float32, device=device)
                ret_t = torch.tensor([adv_map[(st_i, v)][1] for v in vids_j], dtype=torch.float32, device=device)

                new_lp, ent, val_p = pol_ft.evaluate_actions(diff_batch, rz_t)
                ratio = torch.exp((new_lp - olp_t).clamp(-8.0, 8.0))
                pi_l = -torch.min(ratio * adv_t, ratio.clamp(0.85, 1.15) * adv_t).mean()
                vf_l = F.smooth_l1_loss(val_p, ret_t, beta=2.0)
                chunk_rl_losses.append(pi_l + 0.4 * vf_l - 0.001 * ent.mean())

            cache.prune(set(v2v.keys()))
            if (st_i + 1) % 24 == 0 and chunk_rl_losses:
                rl_loss = torch.stack(chunk_rl_losses).mean()
                opt.zero_grad(set_to_none=True)
                rl_loss.backward()
                torch.nn.utils.clip_grad_norm_(list(dbn_ft.parameters()) + list(pol_ft.parameters()), 1.0)
                opt.step()
                chunk_rl_losses.clear()
                cache.detach()

        if chunk_rl_losses:
            rl_loss = torch.stack(chunk_rl_losses).mean()
            opt.zero_grad(set_to_none=True)
            rl_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(dbn_ft.parameters()) + list(pol_ft.parameters()), 1.0)
            opt.step()
            cache.detach()

        # 3. DBN NLL calibration anchor pass on 2 TRAIN episodes from Stage 3 dataset
        if train_dbn_eps:
            anchor_idxs = rng.choice(len(train_dbn_eps), size=min(2, len(train_dbn_eps)), replace=False)
            for ep_i in anchor_idxs:
                ep = train_dbn_eps[int(ep_i)]
                anc_cache = DBNBeliefCache()
                anc_losses: list[torch.Tensor] = []
                for step_samples in ep.timesteps:
                    act_ids: set[str] = set()
                    for sample in step_samples:
                        act_ids.update(sample.cand.node_ids)
                        st_a, po_a = dbn_ft.forward_junction(sample.cand, anc_cache, timestamp=sample.timestamp, update_cache=True)
                        ls, _ = compute_junction_step_loss(st_a, po_a, sample, weights=loss_w)
                        if ls is not None:
                            anc_losses.append(ls)
                    anc_cache.prune(act_ids)
                    if len(anc_losses) >= 24:
                        opt.zero_grad(set_to_none=True)
                        torch.stack(anc_losses).mean().backward()
                        torch.nn.utils.clip_grad_norm_(dbn_ft.parameters(), 1.5)
                        opt.step()
                        anc_losses.clear()
                        anc_cache.detach()
                if anc_losses:
                    opt.zero_grad(set_to_none=True)
                    torch.stack(anc_losses).mean().backward()
                    torch.nn.utils.clip_grad_norm_(dbn_ft.parameters(), 1.5)
                    opt.step()
                    anc_cache.detach()

    dbn_ft.eval()
    pol_ft.eval()
    dbn_val_metrics = evaluate_dbn_model(dbn_ft, val_dbn_eps, ablation="none") if val_dbn_eps else {}
    if verbose and dbn_val_metrics:
        print(
            f"[Joint-FT] VAL DBN calibration: comb_NLL={dbn_val_metrics['combined_nll']:.4f} "
            f"Brier={dbn_val_metrics['yield_brier']:.4f} ECE={dbn_val_metrics['yield_ece']:.4f} "
            f"Prec={dbn_val_metrics['precedence_acc']:.4f}",
            flush=True,
        )
    return dbn_ft, pol_ft, dbn_val_metrics


# =============================================================================
# Held-Out VAL Evaluation & Counterfactual DBN Ablation Suite (Gate I-D2)
# =============================================================================


VAL_SUITE_DEFAULT: tuple[tuple[str, int, float], ...] = (
    ("val_grid2x2_125", 2000, 0.55),
    ("val_grid2x2_125", 2001, 0.55),
    ("val_grid2x2_125", 2002, 0.55),
    ("val_grid2x2_125", 2003, 0.85),
    ("val_grid2x2_125", 2004, 0.85),
    ("val_grid2x2_125", 2005, 0.85),
    ("val_grid2x3_115", 2000, 0.60),
    ("val_grid2x3_115", 2001, 0.60),
    ("val_grid2x3_115", 2002, 0.60),
    ("val_grid2x3_115", 2003, 0.90),
    ("val_grid2x3_115", 2004, 0.90),
    ("val_grid2x3_115", 2005, 0.90),
)


@torch.no_grad()
def evaluate_policy_suite(
    dbn_model: NeuralDBNUpdater,
    policy_model: DBNWeavingPolicy,
    val_specs: Sequence[tuple[str, int, float]] = VAL_SUITE_DEFAULT,
    *,
    mode: CoordinatorMode = "meu",
    ablation: AblationMode = "none",
    ablation_seed: int = 42,
    duration_s: float = 35.0,
    max_time_s: float = 95.0,
    meu_config: MEUConfig | None = None,
    device: torch.device = torch.device("cpu"),
    network_cache: dict[str, RoadNetwork] | None = None,
    return_trajectories: bool = False,
) -> tuple[dict[str, Any], list[tuple[RoadNetwork, list[tuple[float, dict[str, VehicleV2VState], dict[str, float]]]]]]:
    """Evaluate coordinator strictly on held-out VAL episodes (enforces I-R2)."""
    dbn_model.eval()
    policy_model.eval()
    ep_rows: list[dict[str, Any]] = []
    trajs: list[tuple[RoadNetwork, list[tuple[float, dict[str, VehicleV2VState], dict[str, float]]]]] = []
    all_mod_dists: list[float] = []
    t_step_total = 0.0
    n_steps_total = 0

    for topo_name, seed, rate in val_specs:
        net, _, sim = make_split_episode(
            topo_name,
            seed,
            "val",
            duration_s=duration_s,
            arrival_rate_veh_per_s=rate,
            network_cache=network_cache,
        )
        coord = EmergentDBNCoordinator(
            dbn_model,
            policy_model,
            mode=mode,
            ablation=ablation,
            ablation_seed=ablation_seed,
            meu_config=meu_config,
            deterministic=True,
            device=device,
        )
        coord.reset(net)

        ep_trace: list[tuple[float, dict[str, VehicleV2VState], dict[str, float]]] = []
        while not sim.is_done and sim.t < max_time_s - 1e-9:
            v2v = sim.get_v2v_states()
            t0 = time.perf_counter()
            cmds = coord.act_from_states(net, v2v, float(sim.t))
            t_step_total += time.perf_counter() - t0
            n_steps_total += 1
            if return_trajectories:
                ep_trace.append((float(sim.t), v2v, cmds))
            sim.step(cmds)

        m = sim.episode_metrics()
        all_mod_dists.extend(coord.upstream_mod_distances_m)
        ep_rows.append(
            {
                "topology": topo_name,
                "seed": int(seed),
                "rate": float(rate),
                "collisions": int(m["collision_pairs"]),
                "collision_events": int(m["collision_events"]),
                "min_obb_clearance_m": float(m["min_obb_clearance_m"]),
                "mean_delay_s": float(m["mean_delay_all_s"]),
                "p95_delay_s": float(m["p95_delay_all_s"]),
                "nonstop_rate": float(m["nonstop_rate"]),
                "completion_rate": float(m["completion_rate"]),
                "mean_upstream_mod_dist_m": coord.mean_upstream_mod_dist_m,
                "n_total": int(m["n_total"]),
                "max_v_viol": float(m["max_v_violation_mps"]),
                "max_a_viol": float(m["max_a_violation_mps2"]),
                "max_jerk_viol": float(m["max_jerk_violation_mps3"]),
                "max_fric_viol": float(m["max_friction_violation_mps2"]),
                "nan_detected": bool(m["nan_detected"]),
            }
        )
        if return_trajectories:
            trajs.append((net, ep_trace))

    finite_clrs = [r["min_obb_clearance_m"] for r in ep_rows if math.isfinite(r["min_obb_clearance_m"])]
    for r in ep_rows:
        if not math.isfinite(r["min_obb_clearance_m"]):
            r["min_obb_clearance_m"] = None
    summary = {
        "mode": mode,
        "ablation": ablation,
        "n_episodes": len(ep_rows),
        "total_collisions": int(sum(r["collisions"] for r in ep_rows)),
        "mean_collisions": round(float(np.mean([r["collisions"] for r in ep_rows])), 4),
        "min_obb_clearance_m": round(float(min(finite_clrs)), 4) if finite_clrs else None,
        "mean_min_clearance_m": round(float(np.mean(finite_clrs)), 4) if finite_clrs else None,
        "mean_delay_s": round(float(np.mean([r["mean_delay_s"] for r in ep_rows])), 4),
        "p95_delay_s": round(float(np.mean([r["p95_delay_s"] for r in ep_rows])), 4),
        "nonstop_rate": round(float(np.mean([r["nonstop_rate"] for r in ep_rows])), 4),
        "completion_rate": round(float(np.mean([r["completion_rate"] for r in ep_rows])), 4),
        "mean_upstream_mod_dist_m": round(float(np.mean(all_mod_dists)) if all_mod_dists else 0.0, 2),
        "n_upstream_mod_events": int(len(all_mod_dists)),
        "mean_step_ms": round(float((t_step_total / max(1, n_steps_total)) * 1000.0), 3),
        "max_kinematic_violation": round(
            float(
                max(
                    max(r["max_v_viol"], r["max_a_viol"], r["max_jerk_viol"], r["max_fric_viol"])
                    for r in ep_rows
                )
            ),
            6,
        ),
        "any_nan": any(r["nan_detected"] for r in ep_rows),
        "episodes": ep_rows,
    }
    return summary, trajs


@torch.no_grad()
def compute_matched_state_action_l1_delta(
    dbn_model: NeuralDBNUpdater,
    policy_model: DBNWeavingPolicy,
    ref_trajectories: Sequence[tuple[RoadNetwork, Sequence[tuple[float, dict[str, VehicleV2VState], dict[str, float]]]]],
    *,
    mode: CoordinatorMode,
    ablation: AblationMode,
    ablation_seed: int = 42,
    meu_config: MEUConfig | None = None,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float]:
    """Compute counterfactual `action_L1_delta` on identical V2V states (overall & active-edge steps)."""
    all_diffs: list[float] = []
    interact_diffs: list[float] = []

    for net, ep_trace in ref_trajectories:
        coord = EmergentDBNCoordinator(
            dbn_model,
            policy_model,
            mode=mode,
            ablation=ablation,
            ablation_seed=ablation_seed,
            meu_config=meu_config,
            deterministic=True,
            device=device,
        )
        coord.reset(net)
        for t_val, v2v, ref_cmds in ep_trace:
            if not v2v:
                continue
            abl_cmds = coord.act_from_states(net, v2v, t_val)
            for vid, a_ref in ref_cmds.items():
                if vid not in abl_cmds:
                    continue
                d = abs(float(abl_cmds[vid]) - float(a_ref))
                all_diffs.append(d)
                st = v2v[vid]
                if (st.current_junction is not None and math.isfinite(st.dist_to_junction) and st.dist_to_junction <= 80.0) or (
                    st.leader_id is not None and st.leader_gap_m < 45.0
                ):
                    interact_diffs.append(d)

    return {
        "action_L1_delta": round(float(np.mean(all_diffs)) if all_diffs else 0.0, 4),
        "action_L1_delta_interact": round(float(np.mean(interact_diffs)) if interact_diffs else 0.0, 4),
        "n_action_comparisons": int(len(all_diffs)),
    }


# =============================================================================
# Checkpoint Persistence (Strict weights_only=True + SHA-256 Verification)
# =============================================================================


def load_trained_policy(
    checkpoint_path: str | Path = "outputs/nextgen/models/weaving_policy_stage4.pt",
    meta_path: str | Path | None = "outputs/nextgen/models/weaving_policy_stage4_meta.json",
    *,
    verify_sha256: bool = True,
    device: str | torch.device = "cpu",
) -> tuple[DBNWeavingPolicy, dict[str, Any]]:
    """Safely load trained `DBNWeavingPolicy` via `weights_only=True` + SHA-256 integrity check."""
    ckpt_p = resolve_artifact_path(checkpoint_path)
    meta: dict[str, Any] = {}
    if meta_path is not None:
        meta_p = resolve_artifact_path(meta_path)
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if verify_sha256 and "checkpoint_sha256" in meta:
                actual = file_sha256(ckpt_p)
                expected = str(meta["checkpoint_sha256"])
                if actual != expected:
                    raise ValueError(
                        f"Policy checkpoint SHA-256 mismatch for {ckpt_p}: expected {expected}, got {actual}."
                    )

    cfg = meta.get("policy_config", {})
    model = DBNWeavingPolicy(
        ego_dim=int(cfg.get("ego_dim", EGO_FEAT_DIM)),
        parent_dim=int(cfg.get("parent_dim", PARENT_FEAT_DIM)),
        d_ego=int(cfg.get("d_ego", 64)),
        d_msg=int(cfg.get("d_msg", 64)),
        d_max=int(cfg.get("d_max", 32)),
        d_hidden=int(cfg.get("d_hidden", 96)),
    )
    state_dict = torch.load(ckpt_p, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, meta


# =============================================================================
# End-to-End Stage 4 Training Pipeline
# =============================================================================


def _val_selection_score(summary: Mapping[str, Any]) -> float:
    """Strictly minimal VAL checkpoint selection score (collisions + delay + nonstop)."""
    return (
        -25.0 * float(summary["mean_collisions"])
        - float(summary["mean_delay_s"])
        + 2.0 * float(summary["nonstop_rate"])
    )


def train_stage4_policy(
    *,
    dbn_checkpoint: str | Path = "outputs/nextgen/models/dbn_updater_stage3.pt",
    dbn_meta: str | Path = "outputs/nextgen/models/dbn_updater_stage3_meta.json",
    policy_checkpoint: str | Path = "outputs/nextgen/models/weaving_policy_stage4.pt",
    policy_meta: str | Path = "outputs/nextgen/models/weaving_policy_stage4_meta.json",
    finetuned_dbn_checkpoint: str | Path = "outputs/nextgen/models/dbn_updater_stage4.pt",
    dataset_manifest: str | Path = "outputs/nextgen/datasets/manifest.json",
    warmstart_epochs: int = 18,
    mappo_iters: int = 14,
    episodes_per_iter: int = 3,
    ppo_epochs: int = 4,
    lr_mappo: float = 3.5e-4,
    test_joint_finetune: bool = True,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full Stage 4 training (warmstart + closed-loop MAPPO + optional joint FT + VAL suite)."""
    assert_split_disjoint()
    torch.set_num_threads(4)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    device = torch.device("cpu")
    t_all0 = time.perf_counter()

    # 1. Load & SHA-256-verify Stage 3 NeuralDBNUpdater
    dbn_ckpt_p = resolve_artifact_path(dbn_checkpoint)
    dbn_meta_p = resolve_artifact_path(dbn_meta)
    dbn_model, dbn_meta_dict = load_trained_dbn(dbn_ckpt_p, dbn_meta_p, verify_sha256=True, device=device)
    dbn_sha_in = file_sha256(dbn_ckpt_p)
    if verbose:
        print(f"Loaded Stage 3 DBN: {dbn_ckpt_p} (params={dbn_model.num_parameters}, SHA-256={dbn_sha_in[:16]}...)", flush=True)

    network_cache: dict[str, RoadNetwork] = {}
    policy = DBNWeavingPolicy(init_log_std=-1.35).to(device)
    if verbose:
        print(f"Initialized DBNWeavingPolicy (params={policy.num_parameters})", flush=True)

    # 2. Brief pure-DBN MEU warmstart strictly on TRAIN topologies
    warmstart_specs = [
        ("train_grid1x1", 1000, 0.55),
        ("train_grid1x1", 1001, 0.80),
        ("train_grid2x2", 1002, 0.55),
        ("train_grid2x2", 1003, 0.80),
        ("train_grid2x2", 1004, 1.00),
        ("train_grid2x3_asym", 1005, 0.65),
        ("train_grid2x3_asym", 1006, 0.90),
        ("train_grid2x3_asym", 1007, 1.05),
    ]
    t_ws0 = time.perf_counter()
    ws_items = _collect_meu_warmstart_data(dbn_model, warmstart_specs, duration_s=30.0, max_time_s=75.0, network_cache=network_cache)
    ws_stats = _run_warmstart(policy, ws_items, epochs=warmstart_epochs, lr=2.5e-3, seed=seed, device=device, verbose=verbose)
    ws_stats["wall_s"] = round(time.perf_counter() - t_ws0, 2)

    # Fast VAL probe for checkpoint selection (strictly VAL topologies/seeds!)
    val_probe_specs = [
        ("val_grid2x2_125", 2000, 0.65),
        ("val_grid2x2_125", 2003, 0.85),
        ("val_grid2x3_115", 2000, 0.70),
        ("val_grid2x3_115", 2003, 0.90),
    ]
    val_ws, _ = evaluate_policy_suite(
        dbn_model, policy, val_probe_specs, mode="pure", duration_s=30.0, max_time_s=80.0, device=device, network_cache=network_cache
    )
    best_score = _val_selection_score(val_ws)
    best_pol_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    best_stage = "warmstart"
    if verbose:
        print(
            f"[VAL Probe @ warmstart] pure: cols={val_ws['total_collisions']} "
            f"delay={val_ws['mean_delay_s']:.2f}s nonstop={val_ws['nonstop_rate']:.3f} "
            f"mod_d={val_ws['mean_upstream_mod_dist_m']:.1f}m score={best_score:.3f}",
            flush=True,
        )

    # 3. Closed-loop minimal-objective MAPPO (`mode="pure"`, NO MEU shield during RL!)
    opt = torch.optim.AdamW(policy.parameters(), lr=float(lr_mappo), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(mappo_iters)), eta_min=8e-5)
    rng = np.random.default_rng(int(seed) + 101)
    train_topo_names = [spec.name for spec in TRAIN_TOPOLOGIES]
    reward_cfg = MinimalRewardConfig()
    mappo_history: list[dict[str, Any]] = []

    for it in range(1, int(mappo_iters) + 1):
        t_it0 = time.perf_counter()
        iter_samples: list[_StoredSample] = []
        tr_cols = 0
        tr_delays: list[float] = []
        tr_nonstops: list[float] = []

        for ep_k in range(int(episodes_per_iter)):
            topo_name = train_topo_names[(it * int(episodes_per_iter) + ep_k) % len(train_topo_names)]
            ep_seed = int(rng.integers(1020, 1990))
            rate = float(rng.uniform(0.50, 0.95))
            samples_ep, m_ep = _collect_mappo_rollout(
                dbn_model,
                policy,
                topo_name,
                ep_seed,
                rate,
                duration_s=26.0,
                max_time_s=68.0,
                reward_cfg=reward_cfg,
                device=device,
                network_cache=network_cache,
            )
            iter_samples.extend(samples_ep)
            tr_cols += int(m_ep["collision_pairs"])
            tr_delays.append(float(m_ep["mean_delay_all_s"]))
            tr_nonstops.append(float(m_ep["nonstop_rate"]))

        upd = _ppo_update(
            policy,
            opt,
            iter_samples,
            ppo_epochs=ppo_epochs,
            batch_size=256,
            clip_eps=0.16,
            ent_coef=0.001,
            target_kl=0.025,
            rng=rng,
            device=device,
        )
        sched.step()
        it_dt = time.perf_counter() - t_it0

        row: dict[str, Any] = {
            "iter": it,
            "n_samples": len(iter_samples),
            "train_cols": tr_cols,
            "train_delay_s": round(float(np.mean(tr_delays)), 3),
            "train_nonstop": round(float(np.mean(tr_nonstops)), 3),
            "log_std": round(float(policy.log_std.detach().item()), 3),
            "iter_s": round(it_dt, 2),
            **upd,
        }

        if it % 2 == 0 or it == int(mappo_iters):
            val_p, _ = evaluate_policy_suite(
                dbn_model, policy, val_probe_specs, mode="pure", duration_s=30.0, max_time_s=80.0, device=device, network_cache=network_cache
            )
            sc = _val_selection_score(val_p)
            row["val_pure_cols"] = val_p["total_collisions"]
            row["val_pure_delay_s"] = val_p["mean_delay_s"]
            row["val_pure_nonstop"] = val_p["nonstop_rate"]
            row["val_score"] = round(sc, 4)
            if sc > best_score:
                best_score = sc
                best_pol_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                best_stage = f"mappo_iter_{it}"

        mappo_history.append(row)
        if verbose:
            val_str = (
                f" | VAL pure: cols={row['val_pure_cols']} delay={row['val_pure_delay_s']:.2f}s nonstop={row['val_pure_nonstop']:.3f} sc={row['val_score']:.2f}"
                if "val_score" in row
                else ""
            )
            print(
                f"[MAPPO {it:02d}/{mappo_iters:02d}] n={len(iter_samples):4d} tr_cols={tr_cols:2d} "
                f"tr_del={row['train_delay_s']:.2f}s kl={upd['kl']:.4f} std={math.exp(row['log_std']):.2f}{val_str} ({it_dt:.1f}s)",
                flush=True,
            )

    # Restore best frozen-DBN MAPPO policy checkpoint
    policy.load_state_dict(best_pol_state)
    policy.eval()

    # 4. Optional gentle joint fine-tuning experiment (DBN + Policy with DBN NLL anchor)
    joint_ft_summary: dict[str, Any] = {"tested": False, "selected": False}
    selected_dbn = dbn_model
    selected_dbn_ckpt_path = str(dbn_ckpt_p)
    selected_dbn_sha = dbn_sha_in

    if test_joint_finetune:
        manifest_p = resolve_artifact_path(dataset_manifest)
        train_dbn_eps: list[Any] = []
        val_dbn_eps: list[Any] = []
        if manifest_p.exists():
            man = json.loads(manifest_p.read_text(encoding="utf-8"))
            tr_p = resolve_artifact_path(man["splits"]["train"]["file"])
            va_p = resolve_artifact_path(man["splits"]["val"]["file"])
            if tr_p.exists() and va_p.exists():
                train_dbn_eps = load_episode_dataset(tr_p, expected_sha256=man["splits"]["train"]["sha256"])
                val_dbn_eps = load_episode_dataset(va_p, expected_sha256=man["splits"]["val"]["sha256"])

        base_dbn_cal = evaluate_dbn_model(dbn_model, val_dbn_eps, ablation="none") if val_dbn_eps else {}
        dbn_ft, pol_ft, ft_dbn_cal = _try_gentle_joint_finetune(
            dbn_model,
            policy,
            train_dbn_eps=train_dbn_eps,
            val_dbn_eps=val_dbn_eps,
            seed=seed,
            device=device,
            network_cache=network_cache,
            verbose=verbose,
        )
        val_ft_pure, _ = evaluate_policy_suite(
            dbn_ft, pol_ft, val_probe_specs, mode="pure", duration_s=30.0, max_time_s=80.0, device=device, network_cache=network_cache
        )
        sc_ft = _val_selection_score(val_ft_pure)
        # Preserve Stage 3 DBN calibration strictly (combined_nll within +0.05 & ECE <= 0.05 & prec >= 0.970)
        cal_ok = True
        if base_dbn_cal and ft_dbn_cal:
            cal_ok = (
                ft_dbn_cal["combined_nll"] <= base_dbn_cal["combined_nll"] + 0.05
                and ft_dbn_cal["yield_ece"] <= 0.05
                and ft_dbn_cal["precedence_acc"] >= 0.970
            )
        selected_ft = bool(cal_ok and sc_ft > best_score + 0.15)
        joint_ft_summary = {
            "tested": True,
            "selected": selected_ft,
            "cal_ok": cal_ok,
            "base_val_score": round(best_score, 4),
            "joint_ft_val_score": round(sc_ft, 4),
            "joint_ft_val_pure_cols": val_ft_pure["total_collisions"],
            "joint_ft_val_pure_delay_s": val_ft_pure["mean_delay_s"],
            "base_dbn_val_cal": base_dbn_cal,
            "joint_ft_dbn_val_cal": ft_dbn_cal,
        }
        if verbose:
            print(
                f"[Joint-FT Compare] base_score={best_score:.3f} vs ft_score={sc_ft:.3f} "
                f"(ft_cols={val_ft_pure['total_collisions']}, ft_del={val_ft_pure['mean_delay_s']:.2f}s, cal_ok={cal_ok}) -> "
                f"{'KEEP JOINT-FT' if selected_ft else 'KEEP FROZEN STAGE-3 DBN'}",
                flush=True,
            )
        if selected_ft:
            selected_dbn = dbn_ft
            policy = pol_ft
            best_pol_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            best_stage = "joint_finetune"
            ft_ckpt_p = Path(finetuned_dbn_checkpoint)
            ft_ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.detach().cpu().clone() for k, v in selected_dbn.state_dict().items()}, ft_ckpt_p)
            selected_dbn_ckpt_path = str(ft_ckpt_p)
            selected_dbn_sha = file_sha256(ft_ckpt_p)

    # 5. Save tamper-evident weights_only=True Stage 4 policy checkpoint + SHA-256
    pol_ckpt_p = Path(policy_checkpoint)
    pol_ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_pol_state, pol_ckpt_p)
    pol_sha = file_sha256(pol_ckpt_p)

    # 6. Full Held-Out VAL Evaluation Across ALL Required Arms + Counterfactual action_L1_delta (Gate I-D2)
    if verbose:
        print("\n=== Running Full Held-Out VAL Evaluation Suite (12 episodes, 8 arms) ===", flush=True)

    meu_eval_cfg = MEUConfig(lambda_coll=100.0, gamma_dev=0.08)
    val_pure, pure_trajs = evaluate_policy_suite(
        selected_dbn, policy, VAL_SUITE_DEFAULT, mode="pure", ablation="none",
        device=device, network_cache=network_cache, return_trajectories=True,
    )
    val_meu, meu_trajs = evaluate_policy_suite(
        selected_dbn, policy, VAL_SUITE_DEFAULT, mode="meu", ablation="none",
        meu_config=meu_eval_cfg, device=device, network_cache=network_cache, return_trajectories=True,
    )

    val_arms: dict[str, dict[str, Any]] = {
        "neural_dbn_pure": {**val_pure, "action_L1_delta": 0.0, "action_L1_delta_interact": 0.0},
        "neural_dbn_meu": {**val_meu, "action_L1_delta": 0.0, "action_L1_delta_interact": 0.0},
    }

    for abl in ("empty_edges", "uniform_cpd", "shuffled_parents"):
        m_p, _ = evaluate_policy_suite(
            selected_dbn, policy, VAL_SUITE_DEFAULT, mode="pure", ablation=abl, ablation_seed=42,
            device=device, network_cache=network_cache,
        )
        d_p = compute_matched_state_action_l1_delta(
            selected_dbn, policy, pure_trajs, mode="pure", ablation=abl, ablation_seed=42, device=device,
        )
        val_arms[f"pure_{abl}"] = {**m_p, **d_p}

        m_m, _ = evaluate_policy_suite(
            selected_dbn, policy, VAL_SUITE_DEFAULT, mode="meu", ablation=abl, ablation_seed=42,
            meu_config=meu_eval_cfg, device=device, network_cache=network_cache,
        )
        d_m = compute_matched_state_action_l1_delta(
            selected_dbn, policy, meu_trajs, mode="meu", ablation=abl, ablation_seed=42,
            meu_config=meu_eval_cfg, device=device,
        )
        val_arms[f"meu_{abl}"] = {**m_m, **d_m}

    total_wall_s = time.perf_counter() - t_all0

    meta_out = {
        "checkpoint_path": str(pol_ckpt_p),
        "checkpoint_sha256": pol_sha,
        "dbn_checkpoint_path": selected_dbn_ckpt_path,
        "dbn_checkpoint_sha256": selected_dbn_sha,
        "selected_stage": best_stage,
        "policy_config": policy.config_dict(),
        "meu_config": {
            "lambda_coll": meu_eval_cfg.lambda_coll,
            "gamma_dev": meu_eval_cfg.gamma_dev,
            "effort_weight": meu_eval_cfg.effort_weight,
            "j_max_mps3": meu_eval_cfg.j_max_mps3,
        },
        "train_config": {
            "seed": int(seed),
            "warmstart_epochs": int(warmstart_epochs),
            "mappo_iters": int(mappo_iters),
            "episodes_per_iter": int(episodes_per_iter),
            "ppo_epochs": int(ppo_epochs),
            "lr_mappo": float(lr_mappo),
            "train_topologies": [spec.name for spec in TRAIN_TOPOLOGIES],
            "val_topologies": [spec.name for spec in VAL_TOPOLOGIES],
            "total_wall_time_s": round(total_wall_s, 2),
        },
        "warmstart_stats": ws_stats,
        "mappo_history": mappo_history,
        "joint_finetune": joint_ft_summary,
        "val_arms": val_arms,
    }

    pol_meta_p = Path(policy_meta)
    pol_meta_p.parent.mkdir(parents=True, exist_ok=True)
    pol_meta_p.write_text(json.dumps(meta_out, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")

    if verbose:
        print("\n=== Held-Out VAL Comparison & Causal Ablations (12 episodes, Gate I-D2) ===", flush=True)
        for arm_name, a in val_arms.items():
            print(
                f"  {arm_name:24s} | cols={a['total_collisions']:3d} ({a['mean_collisions']:5.2f}/ep) "
                f"clr={a['min_obb_clearance_m']:6.3f}m delay={a['mean_delay_s']:5.2f}s p95={a['p95_delay_s']:5.2f}s "
                f"nonstop={a['nonstop_rate']:.3f} comp={a['completion_rate']:.3f} "
                f"mod_d={a['mean_upstream_mod_dist_m']:5.1f}m L1_d={a['action_L1_delta']:.3f} ({a['action_L1_delta_interact']:.3f})",
                flush=True,
            )
        print(f"Policy saved: {pol_ckpt_p} (SHA-256: {pol_sha})", flush=True)
        print(f"Total wall time: {total_wall_s:.1f}s", flush=True)

    return meta_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 4 DBNWeavingPolicy via minimal-objective MAPPO.")
    parser.add_argument("--dbn-checkpoint", type=str, default="outputs/nextgen/models/dbn_updater_stage3.pt")
    parser.add_argument("--dbn-meta", type=str, default="outputs/nextgen/models/dbn_updater_stage3_meta.json")
    parser.add_argument("--checkpoint", type=str, default="outputs/nextgen/models/weaving_policy_stage4.pt")
    parser.add_argument("--meta", type=str, default="outputs/nextgen/models/weaving_policy_stage4_meta.json")
    parser.add_argument("--finetuned-dbn", type=str, default="outputs/nextgen/models/dbn_updater_stage4.pt")
    parser.add_argument("--warmstart-epochs", type=int, default=18)
    parser.add_argument("--mappo-iters", type=int, default=14)
    parser.add_argument("--episodes-per-iter", type=int, default=3)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--lr-mappo", type=float, default=3.5e-4)
    parser.add_argument("--no-joint-finetune", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_stage4_policy(
        dbn_checkpoint=args.dbn_checkpoint,
        dbn_meta=args.dbn_meta,
        policy_checkpoint=args.checkpoint,
        policy_meta=args.meta,
        finetuned_dbn_checkpoint=args.finetuned_dbn,
        warmstart_epochs=args.warmstart_epochs,
        mappo_iters=args.mappo_iters,
        episodes_per_iter=args.episodes_per_iter,
        ppo_epochs=args.ppo_epochs,
        lr_mappo=args.lr_mappo,
        test_joint_finetune=not args.no_joint_finetune,
        seed=args.seed,
        verbose=True,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "MinimalRewardConfig",
    "VAL_SUITE_DEFAULT",
    "compute_matched_state_action_l1_delta",
    "compute_step_minimal_rewards",
    "evaluate_policy_suite",
    "load_trained_policy",
    "make_split_episode",
    "train_stage4_policy",
]
