"""DBNWeavingPolicy trainer (iterative on-policy DAgger + decoupled MAPPO) and VAL evaluator.

Training runs in two phases:
1. Closed-loop DAgger against a DBN-grounded teacher (training-time only, never deployed at
   runtime) with asymmetric under-braking loss so the standalone pure policy learns safe gaps.
2. Closed-loop MAPPO fine-tuning in `mode="pure"` with once-per-pair DAG-causal collision
   credit, decoupled actor/critic optimizers, running return scaling, and timeout bootstrapping.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    TRAIN_TOPOLOGIES,
    VAL_TOPOLOGIES,
    assert_split_disjoint,
    validate_topology_and_seed_for_split,
)
from nextgen.dbn.cpd import AblationMode
from nextgen.dbn.graph import EDGE_TYPE_PEDESTRIAN, R_COMM_DEFAULT_M
from nextgen.dbn.neural_updater import NeuralDBNUpdater
from nextgen.env.demand import DemandCohort, generate_random_demand
from nextgen.env.network import RoadNetwork
from nextgen.env.pedestrians import PedMode, generate_pedestrian_demand
from nextgen.env.simulator import TrafficSimulator, VehicleV2VState
from nextgen.policy.coordinator import (
    CoordinatorMode,
    EmergentDBNCoordinator,
    resolve_artifact_path,
)
from nextgen.policy.meu import MEUConfig
from nextgen.policy.weaving_policy import (
    DBNWeavingPolicy,
    EGO_FEAT_DIM,
    PARENT_FEAT_DIM,
    POLICY_SCHEMA_VERSION,
    PolicyBatch,
    VehicleDBNContext,
    accel_to_norm_action,
    norm_action_to_accel,
    pack_contexts_to_batch,
)
from nextgen.train.common import (
    clone_state_dict,
    load_verified_checkpoint_meta,
    save_checkpoint,
    seed_training,
    to_portable_relpath,
    write_json_meta,
)
from nextgen.train.rewards import (
    RewardConfig,
    _RunningMeanStd,
    _extract_new_collisions,
    _resolve_dag_causal_culprits,
    compute_step_emergent_rewards,
)
from nextgen.train.teacher import compute_dbn_teacher_action
from nextgen.train.train_dbn import load_trained_dbn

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
    """Build a split-validated `(network, demand, simulator)` episode."""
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
        dt_phys=float(dt_phys),
        signal_mode="none",
        r_comm_m=float(r_comm_m),
        pedestrian_cohort=ped_cohort,
        ped_mode=ped_mode,
    )
    return network, demand, sim


# =============================================================================
# Ragged Batch Packing, Iterative On-Policy DAgger & Decoupled MAPPO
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


def _pack_policy_items(
    items: Sequence[_DAggerItem | _StoredSample], device: torch.device
) -> PolicyBatch:
    ego_arr = np.stack([s.ego_feat for s in items], axis=0)
    pf_l: list[np.ndarray] = []
    po_l: list[np.ndarray] = []
    pd_l: list[np.ndarray] = []
    for idx, s in enumerate(items):
        k = int(s.parent_feats.shape[0])
        if k > 0:
            pf_l.append(s.parent_feats)
            po_l.append(s.parent_omegas)
            pd_l.append(np.full((k,), idx, dtype=np.int64))
    if pf_l:
        pf_arr = np.concatenate(pf_l, axis=0)
        po_arr = np.concatenate(po_l, axis=0)
        pd_arr = np.concatenate(pd_l, axis=0)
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


def _track_active_parents(
    vids: Sequence[str],
    ctxs: Sequence[VehicleDBNContext],
    recent_parents: dict[tuple[str, str], float],
    t_cur: float,
) -> dict[str, set[str]]:
    cur_p: dict[str, set[str]] = {}
    for vid, ctx in zip(vids, ctxs):
        pset = {p.parent_id for p in ctx.parents if p.omega > 0.10}
        cur_p[vid] = pset
        for pid in pset:
            recent_parents[(pid, vid)] = t_cur
    return cur_p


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
    """Collect DAgger states (round 0 teacher bootstrap; subsequent rounds closed-loop pure)."""
    dbn_model.eval()
    policy.eval()
    items: list[_DAggerItem] = []
    tot_vcols = tot_pcols = tot_cbrk = 0
    delays: list[float] = []

    for topo_name, seed, rate, ped_rate in specs:
        net, _, sim = make_split_episode(
            topo_name,
            seed,
            "train",
            duration_s=duration_s,
            arrival_rate_veh_per_s=rate,
            ped_rate_per_junction_s=ped_rate,
            network_cache=network_cache,
        )
        coord = EmergentDBNCoordinator(
            dbn_model, policy, mode="pure", ablation="none", deterministic=True, device=device
        )
        coord.reset(net)
        pen_v: set[tuple[str, str]] = set()
        pen_p: set[tuple[str, str]] = set()
        recent_p: dict[tuple[str, str], float] = {}
        per_veh: dict[
            str, list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]]
        ] = {}

        while not sim.is_done and sim.t < max_time_s - 1e-9:
            t_cur, v2v = float(sim.t), sim.get_v2v_states()
            if not v2v:
                sim.step({})
                continue
            ped_v2x = sim.get_pedestrian_v2x_states() if sim.pedestrian_cohort is not None else None
            bundle = coord.infer_contexts(
                net, v2v, t_cur, pedestrian_v2x_states=ped_v2x if ped_v2x else None
            )
            vids = sorted(bundle.contexts.keys())
            ctxs = [bundle.contexts[v] for v in vids]
            cur_p = _track_active_parents(vids, ctxs, recent_p, t_cur)

            u_pol_np = (
                policy.sample_action(
                    pack_contexts_to_batch(ctxs, device=device), deterministic=True
                )[0]
                .cpu()
                .numpy()
                if execute_policy
                else None
            )
            cmds: dict[str, float] = {}
            step_rec: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]] = {}

            for idx, (vid, ctx) in enumerate(zip(vids, ctxs)):
                st = ctx.state
                a_tgt = compute_dbn_teacher_action(ctx, net)
                u_tgt = float(accel_to_norm_action(a_tgt, st.a_min, st.a_max))
                a_exec = (
                    float(norm_action_to_accel(float(u_pol_np[idx]), st.a_min, st.a_max))
                    if u_pol_np is not None
                    else a_tgt
                )
                cmds[vid] = max(float(st.a_min), min(float(st.a_max), a_exec))

                has_p = ctx.parent_omegas.size > 0 and float(ctx.parent_omegas.max()) > 0.20
                has_ped = any(
                    p.edge_type == EDGE_TYPE_PEDESTRIAN and p.omega > 0.20 for p in ctx.parents
                )
                is_curve = float(ctx.ego_feat[23]) * 15.0 < min(st.v_max, st.speed_limit) - 0.5
                if has_ped and a_tgt < -0.2:
                    w = 3.2
                elif has_p and a_tgt < -0.2:
                    w = 2.6
                elif is_curve and a_tgt < -0.2:
                    w = 2.2
                elif has_ped or has_p:
                    w = 1.5
                else:
                    w = 1.0
                # Upweight states where the live policy under-braked relative to the teacher
                if execute_policy and a_tgt < -0.2 and (a_exec - a_tgt) > 0.5:
                    w *= 1.6
                elif execute_policy and is_curve and (a_exec - a_tgt) > 0.3:
                    w *= 1.5
                step_rec[vid] = (
                    ctx.ego_feat.copy(),
                    ctx.parent_feats.copy(),
                    ctx.parent_omegas.copy(),
                    u_tgt,
                    a_tgt,
                    w * float(round_weight),
                )

            prev_ped_cnt = len(sim.ped_collision_events)
            step_res = sim.step(cmds)
            new_v, new_p = _extract_new_collisions(
                step_res.step_collisions, sim.ped_collision_events[prev_ped_cnt:], pen_v, pen_p
            )
            next_v2v = sim.get_v2v_states()
            next_ped = sim.get_pedestrian_v2x_states() if sim.pedestrian_cohort is not None else None
            rews = compute_step_emergent_rewards(
                v2v,
                next_v2v,
                bundle.contexts,
                cmds,
                new_v,
                new_p,
                cur_p,
                recent_p,
                t_cur,
                sim.dt_ctrl,
                next_ped_states=next_ped if next_ped else None,
                cfg=reward_cfg,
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
        "n_episodes": len(specs),
        "n_samples": len(items),
        "veh_collisions": tot_vcols,
        "ped_collisions": tot_pcols,
        "curve_auto_brake_steps": tot_cbrk,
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
    """Fit separate actor & critic branches on the DAgger buffer with asymmetric under-braking loss."""
    policy.to(device).train()
    actor_p = list(policy.actor_branch.parameters())
    critic_p = list(policy.critic_branch.parameters())
    a_opt = torch.optim.AdamW(actor_p, lr=float(actor_lr), weight_decay=2e-4)
    c_opt = torch.optim.AdamW(critic_p, lr=float(critic_lr), weight_decay=2e-4)
    a_sch = torch.optim.lr_scheduler.CosineAnnealingLR(
        a_opt, T_max=max(1, int(epochs)), eta_min=actor_lr * 0.15
    )
    c_sch = torch.optim.lr_scheduler.CosineAnnealingLR(
        c_opt, T_max=max(1, int(epochs)), eta_min=critic_lr * 0.15
    )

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
            u_tgt = torch.tensor(
                [s.u_target for s in sub], dtype=torch.float32, device=device
            ).clamp(-0.985, 0.985)
            a_tgt = torch.tensor([s.a_target for s in sub], dtype=torch.float32, device=device)
            v_tgt = torch.tensor([s.ret_target for s in sub], dtype=torch.float32, device=device)
            w_t = torch.tensor([s.weight for s in sub], dtype=torch.float32, device=device)

            raw_mu, _, val = policy.forward_batch(batch)
            u_pred = torch.tanh(raw_mu)
            # Under-braking causes collisions; slight over-braking only adds delay.
            asym_w = torch.where(
                (a_tgt < -0.2) & (u_pred > u_tgt),
                torch.full_like(w_t, float(underbrake_mult)),
                torch.where(
                    (a_tgt < -0.02) & (u_pred > u_tgt),
                    torch.full_like(w_t, 1.8),
                    torch.ones_like(w_t),
                ),
            )
            a_loss = (
                w_t * asym_w * F.smooth_l1_loss(u_pred, u_tgt, beta=0.06, reduction="none")
            ).mean()
            v_err = (val - v_tgt) / v_scale
            v_loss = F.smooth_l1_loss(v_err, torch.zeros_like(v_err), beta=1.0)
            if not (bool(torch.isfinite(a_loss).item()) and bool(torch.isfinite(v_loss).item())):
                raise RuntimeError(
                    f"Non-finite DAgger loss: actor={a_loss.item()}, critic={v_loss.item()}"
                )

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
    """Run one closed-loop `mode='pure'` rollout with DAG credit and timeout bootstrapping."""
    net, _, sim = make_split_episode(
        topology_name,
        seed,
        "train",
        duration_s=duration_s,
        arrival_rate_veh_per_s=arrival_rate,
        ped_rate_per_junction_s=ped_rate,
        network_cache=network_cache,
    )
    coord = EmergentDBNCoordinator(
        dbn_model, policy, mode="pure", ablation="none", deterministic=False, device=device
    )
    coord.reset(net)
    policy.eval()

    pen_v: set[tuple[str, str]] = set()
    pen_p: set[tuple[str, str]] = set()
    recent_p: dict[tuple[str, str], float] = {}
    per_veh: dict[str, list[_StoredSample]] = {}

    while not sim.is_done and sim.t < max_time_s - 1e-9:
        t_cur, v2v = float(sim.t), sim.get_v2v_states()
        if not v2v:
            sim.step({})
            continue
        ped_v2x = sim.get_pedestrian_v2x_states() if sim.pedestrian_cohort is not None else None
        bundle = coord.infer_contexts(
            net, v2v, t_cur, pedestrian_v2x_states=ped_v2x if ped_v2x else None
        )
        vids = sorted(bundle.contexts.keys())
        ctxs = [bundle.contexts[v] for v in vids]
        cur_p = _track_active_parents(vids, ctxs, recent_p, t_cur)

        u_act, raw_z, log_prob, val = policy.sample_action(
            pack_contexts_to_batch(ctxs, device=device), deterministic=False
        )
        u_np, z_np, lp_np, v_np = (
            u_act.cpu().numpy(),
            raw_z.cpu().numpy(),
            log_prob.cpu().numpy(),
            val.cpu().numpy(),
        )
        cmds = {
            vid: float(
                norm_action_to_accel(float(u_np[i]), ctxs[i].state.a_min, ctxs[i].state.a_max)
            )
            for i, vid in enumerate(vids)
        }

        prev_ped_cnt = len(sim.ped_collision_events)
        step_res = sim.step(cmds)
        new_v, new_p = _extract_new_collisions(
            step_res.step_collisions, sim.ped_collision_events[prev_ped_cnt:], pen_v, pen_p
        )
        next_v2v = sim.get_v2v_states()
        next_ped = sim.get_pedestrian_v2x_states() if sim.pedestrian_cohort is not None else None
        rews = compute_step_emergent_rewards(
            v2v,
            next_v2v,
            bundle.contexts,
            cmds,
            new_v,
            new_p,
            cur_p,
            recent_p,
            t_cur,
            sim.dt_ctrl,
            next_ped_states=next_ped if next_ped else None,
            cfg=reward_cfg,
        )
        for i, vid in enumerate(vids):
            ctx = ctxs[i]
            per_veh.setdefault(vid, []).append(
                _StoredSample(
                    ctx.ego_feat.copy(),
                    ctx.parent_feats.copy(),
                    ctx.parent_omegas.copy(),
                    float(z_np[i]),
                    float(lp_np[i]),
                    float(v_np[i]),
                    float(rews[vid]),
                )
            )

    # Bootstrap unfinished vehicles at timeout with V(s_T) instead of truncating to 0
    bootstrap_vals: dict[str, float] = {}
    if not sim.is_done:
        v2v_end = sim.get_v2v_states()
        if v2v_end:
            ped_end = sim.get_pedestrian_v2x_states() if sim.pedestrian_cohort is not None else None
            b_end = coord.infer_contexts(
                net, v2v_end, float(sim.t), pedestrian_v2x_states=ped_end if ped_end else None
            )
            vids_e = sorted(b_end.contexts.keys())
            val_e = (
                policy.forward_batch(
                    pack_contexts_to_batch([b_end.contexts[v] for v in vids_e], device=device)
                )[2]
                .cpu()
                .numpy()
            )
            bootstrap_vals = {vid_e: float(val_e[i]) for i, vid_e in enumerate(vids_e)}

    all_samples: list[_StoredSample] = []
    for vid, traj in per_veh.items():
        gae = 0.0
        next_val = float(bootstrap_vals.get(vid, 0.0))
        for s in reversed(traj):
            delta = s.reward + gamma * next_val - s.value
            gae = delta + gamma * gae_lambda * gae
            s.advantage = float(gae)
            s.ret = float(gae + s.value)
            next_val = s.value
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
    """Decoupled actor/critic MAPPO update with running return scaling and KL early stop."""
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
                pi_loss = (
                    -torch.min(
                        ratio * adv, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
                    ).mean()
                    - float(ent_coef) * ent.mean()
                )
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
        "pi_loss": round(pi_sum / max(1, pi_n), 5),
        "vf_loss": round(vf_sum / max(1, vf_n), 5),
        "kl": round(kl_sum / max(1, pi_n), 5),
        "ret_std": round(float(ret_scale), 3),
    }


# =============================================================================
# Procedural Held-Out VAL Evaluation Suites & Counterfactuals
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
    PolicyEvalSpec("val_grid2x2_125", 2000, 0.55),
    PolicyEvalSpec("val_grid2x2_125", 2001, 0.55),
    PolicyEvalSpec("val_grid2x2_125", 2002, 0.85),
    PolicyEvalSpec("val_grid2x2_125", 2003, 0.85),
    PolicyEvalSpec("val_grid2x3_115", 2000, 0.60),
    PolicyEvalSpec("val_grid2x3_115", 2001, 0.60),
    PolicyEvalSpec("val_grid2x3_115", 2002, 0.90),
    PolicyEvalSpec("val_grid2x3_115", 2003, 0.90),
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
    PolicyEvalSpec("val_arterial_2lane_50", 2000, 1.00),
    PolicyEvalSpec("val_arterial_2lane_50", 2001, 1.00),
    PolicyEvalSpec("val_arterial_2lane_50", 2002, 1.15),
    PolicyEvalSpec("val_arterial_2lane_50", 2003, 1.15),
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

_EvalTraceStep = tuple[float, dict[str, VehicleV2VState], dict[str, Any] | None, dict[str, float]]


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
) -> tuple[dict[str, Any], list[tuple[RoadNetwork, list[_EvalTraceStep]]]]:
    """Evaluate coordinator strictly on held-out procedural VAL episodes."""
    dbn_model.eval()
    policy_model.eval()
    ep_rows: list[dict[str, Any]] = []
    trajs: list[tuple[RoadNetwork, list[_EvalTraceStep]]] = []
    all_mod_dists: list[float] = []
    t_step_total = 0.0
    n_steps_total = 0

    for sp in specs:
        net, _, sim = make_split_episode(
            sp.topology_name,
            sp.seed,
            "val",
            duration_s=sp.duration_s,
            arrival_rate_veh_per_s=sp.arrival_rate_veh_per_s,
            ped_rate_per_junction_s=sp.ped_rate_per_junction_s,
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

        ep_trace: list[_EvalTraceStep] = []
        while not sim.is_done and sim.t < sp.max_time_s - 1e-9:
            v2v = sim.get_v2v_states()
            ped_v2x = sim.get_pedestrian_v2x_states() if sim.pedestrian_cohort is not None else None
            t0 = time.perf_counter()
            cmds = coord.act_from_states(
                net, v2v, float(sim.t), pedestrian_v2x_states=ped_v2x if ped_v2x else None
            )
            t_step_total += time.perf_counter() - t0
            n_steps_total += 1
            if return_trajectories:
                ep_trace.append((float(sim.t), v2v, ped_v2x if ped_v2x else None, cmds))
            sim.step(cmds)

        m = sim.episode_metrics()
        all_mod_dists.extend(coord.upstream_mod_distances_m)
        min_clr = float(m["min_obb_clearance_m"])
        min_pclr = float(m.get("min_ped_clearance_m", float("inf")))
        ep_rows.append(
            {
                "topology": sp.topology_name,
                "seed": int(sp.seed),
                "rate": float(sp.arrival_rate_veh_per_s),
                "ped_rate": float(sp.ped_rate_per_junction_s),
                "veh_collisions": int(m["collision_pairs"]),
                "ped_collisions": int(m.get("ped_collision_pairs", 0)),
                "min_obb_clearance_m": round(min_clr, 4) if math.isfinite(min_clr) else None,
                "min_ped_clearance_m": round(min_pclr, 4) if math.isfinite(min_pclr) else None,
                "mean_delay_s": round(float(m["mean_delay_all_s"]), 4),
                "p95_delay_s": round(float(m["p95_delay_all_s"]), 4),
                "nonstop_rate": round(float(m["nonstop_rate"]), 4),
                "completion_rate": round(float(m["completion_rate"]), 4),
                "mean_ped_wait_s": round(float(m.get("ped_mean_wait_s", 0.0)), 4),
                "curve_auto_brake_steps": int(m.get("curve_auto_brake_steps", 0)),
                "mean_upstream_mod_dist_m": round(coord.mean_upstream_mod_dist_m, 2),
                "n_total": int(m["n_total"]),
                "n_peds": int(m.get("ped_total", 0)),
                "max_v_viol": float(m["max_v_violation_mps"]),
                "max_a_viol": float(m["max_a_violation_mps2"]),
                "max_jerk_viol": float(m["max_jerk_violation_mps3"]),
                "max_fric_viol": float(m["max_friction_violation_mps2"]),
                "nan_detected": bool(m["nan_detected"]),
            }
        )
        if return_trajectories:
            trajs.append((net, ep_trace))

    clrs = [r["min_obb_clearance_m"] for r in ep_rows if r["min_obb_clearance_m"] is not None]
    pclrs = [r["min_ped_clearance_m"] for r in ep_rows if r["min_ped_clearance_m"] is not None]
    p_waits = [r["mean_ped_wait_s"] for r in ep_rows if r["ped_rate"] > 0.0]
    max_kin_viol = max(
        max(r["max_v_viol"], r["max_a_viol"], r["max_jerk_viol"], r["max_fric_viol"])
        for r in ep_rows
    )
    summary = {
        "mode": mode,
        "ablation": ablation,
        "n_episodes": len(ep_rows),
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
        "mean_curve_auto_brake_steps": round(
            float(np.mean([r["curve_auto_brake_steps"] for r in ep_rows])), 2
        ),
        "mean_upstream_mod_dist_m": round(float(np.mean(all_mod_dists)) if all_mod_dists else 0.0, 2),
        "mean_step_ms": round(float((t_step_total / max(1, n_steps_total)) * 1000.0), 3),
        "max_kinematic_violation": round(float(max_kin_viol), 6),
        "any_nan": any(r["nan_detected"] for r in ep_rows),
        "episodes": ep_rows,
    }
    return summary, trajs


@torch.no_grad()
def compute_action_l1_delta(
    dbn_model: NeuralDBNUpdater,
    policy_model: DBNWeavingPolicy,
    ref_trajectories: Sequence[tuple[RoadNetwork, Sequence[_EvalTraceStep]]],
    *,
    mode: CoordinatorMode,
    ablation: AblationMode,
    ablation_seed: int = 42,
    meu_config: MEUConfig | None = None,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float]:
    """Compute matched-state counterfactual `action_L1_delta` (overall & active interactions)."""
    all_d: list[float] = []
    int_d: list[float] = []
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
                near_junc = (
                    st.current_junction is not None
                    and math.isfinite(st.dist_to_junction)
                    and st.dist_to_junction <= 80.0
                )
                near_leader = st.leader_id is not None and st.leader_gap_m < 45.0
                if near_junc or near_leader:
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
    """Load trained `DBNWeavingPolicy` via `weights_only=True` with SHA-256 & schema checks."""
    ckpt_p, meta, cfg = load_verified_checkpoint_meta(
        checkpoint_path,
        meta_path,
        config_key="policy_config",
        expected_schema_version=POLICY_SCHEMA_VERSION,
        verify_sha256=verify_sha256,
        label="Policy checkpoint",
    )
    model = DBNWeavingPolicy(
        ego_dim=int(cfg.get("ego_dim", EGO_FEAT_DIM)),
        parent_dim=int(cfg.get("parent_dim", PARENT_FEAT_DIM)),
        d_ego=int(cfg.get("d_ego", 64)),
        d_msg=int(cfg.get("d_msg", 40)),
        d_max=int(cfg.get("d_max", 20)),
        d_hidden=int(cfg.get("d_hidden", 96)),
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


def _build_dagger_round_specs(
    round_idx: int, rng: np.random.Generator
) -> list[tuple[str, int, float, float]]:
    base_seed = 1500 + round_idx * 80
    plan = (
        ("train_grid1x1", 0.55, 0.0),
        ("train_grid1x1", 0.70, 0.18),
        ("train_grid2x2", 0.65, 0.0),
        ("train_grid2x2", 0.95, 0.0),
        ("train_grid2x2", 1.20, 0.0),
        ("train_grid2x2", 0.80, 0.18),
        ("train_grid2x3_asym", 0.75, 0.0),
        ("train_grid2x3_asym", 1.15, 0.0),
        ("train_grid2x3_asym", 0.85, 0.16),
        ("train_arterial_2lane", 0.95, 0.0),
        ("train_arterial_2lane", 1.25, 0.0),
        ("train_arterial_2lane", 1.30, 0.0),
        ("train_arterial_2lane", 1.00, 0.18),
        ("train_grid2x2_short", 0.70, 0.0),
        ("train_grid2x2_short", 1.15, 0.0),
        ("train_grid2x2_short", 0.80, 0.18),
    )
    out: list[tuple[str, int, float, float]] = []
    for k, (topo, rate, ped_r) in enumerate(plan):
        ep_seed = base_seed + k
        validate_topology_and_seed_for_split(topo, ep_seed, "train")
        jittered = round(float(np.clip(rate + rng.uniform(-0.05, 0.05), 0.45, 1.30)), 3)
        out.append((topo, ep_seed, jittered, ped_r))
    return out


def _run_full_val_evaluation(
    dbn_model: NeuralDBNUpdater,
    policy: DBNWeavingPolicy,
    meu_cfg: MEUConfig,
    device: torch.device,
    net_cache: dict[str, RoadNetwork],
    verbose: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if verbose:
        print("\n=== Full Held-Out Procedural VAL Evaluation (Pure, MEU & Ablations) ===", flush=True)
    val_suites_out: dict[str, dict[str, Any]] = {}
    pure_tr: list[tuple[RoadNetwork, list[_EvalTraceStep]]] = []
    meu_tr: list[tuple[RoadNetwork, list[_EvalTraceStep]]] = []

    suites = (
        ("val_cars", VAL_CARS_SUITE),
        ("val_peds", VAL_PEDS_SUITE),
        ("val_multilane", VAL_MULTILANE_SUITE),
        ("val_highdensity", VAL_HIGHDENSITY_SUITE),
    )
    for s_name, s_specs in suites:
        val_suites_out[s_name] = {}
        for m_mode in ("pure", "meu"):
            res, tr = evaluate_policy_suite(
                dbn_model,
                policy,
                s_specs,
                mode=m_mode,
                ablation="none",
                meu_config=meu_cfg,
                device=device,
                network_cache=net_cache,
                return_trajectories=(s_name == "val_cars"),
            )
            val_suites_out[s_name][f"neural_dbn_{m_mode}"] = res
            if s_name == "val_cars" and m_mode == "pure":
                pure_tr = tr
            elif s_name == "val_cars" and m_mode == "meu":
                meu_tr = tr

    val_ablation_out: dict[str, Any] = {
        "pure_none": {
            **val_suites_out["val_cars"]["neural_dbn_pure"],
            "action_L1_delta": 0.0,
            "action_L1_delta_interact": 0.0,
        },
        "meu_none": {
            **val_suites_out["val_cars"]["neural_dbn_meu"],
            "action_L1_delta": 0.0,
            "action_L1_delta_interact": 0.0,
        },
    }
    for abl in ("empty_edges", "uniform_cpd", "shuffled_parents"):
        mp, _ = evaluate_policy_suite(
            dbn_model,
            policy,
            VAL_CARS_SUITE,
            mode="pure",
            ablation=abl,
            ablation_seed=42,
            device=device,
            network_cache=net_cache,
        )
        dp = compute_action_l1_delta(
            dbn_model, policy, pure_tr, mode="pure", ablation=abl, ablation_seed=42, device=device
        )
        val_ablation_out[f"pure_{abl}"] = {**mp, **dp}

        mm, _ = evaluate_policy_suite(
            dbn_model,
            policy,
            VAL_CARS_SUITE,
            mode="meu",
            ablation=abl,
            ablation_seed=42,
            meu_config=meu_cfg,
            device=device,
            network_cache=net_cache,
        )
        dm = compute_action_l1_delta(
            dbn_model,
            policy,
            meu_tr,
            mode="meu",
            ablation=abl,
            ablation_seed=42,
            meu_config=meu_cfg,
            device=device,
        )
        val_ablation_out[f"meu_{abl}"] = {**mm, **dm}

    return val_suites_out, val_ablation_out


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
    """Train standalone `DBNWeavingPolicy` via iterative on-policy DAgger + decoupled MAPPO."""
    assert_split_disjoint()
    seed_training(seed)
    device = torch.device("cpu")
    t_all0 = time.perf_counter()

    dbn_ckpt_p = resolve_artifact_path(dbn_checkpoint, must_exist=True)
    dbn_meta_p = resolve_artifact_path(dbn_meta, must_exist=True)
    dbn_model, _ = load_trained_dbn(dbn_ckpt_p, dbn_meta_p, verify_sha256=True, device=device)
    dbn_sha = file_sha256(dbn_ckpt_p)

    init_pol_sha = ""
    if init_policy_checkpoint is not None:
        ip_p = resolve_artifact_path(init_policy_checkpoint, must_exist=True)
        ip_m = (
            resolve_artifact_path(init_policy_meta, must_exist=True)
            if init_policy_meta is not None
            else None
        )
        base_pol, _ = load_trained_policy(
            ip_p, ip_m, verify_sha256=(ip_m is not None), device=device
        )
        init_pol_sha = file_sha256(ip_p)
        policy = DBNWeavingPolicy(
            ego_dim=base_pol.ego_dim,
            parent_dim=base_pol.parent_dim,
            d_ego=base_pol.d_ego,
            d_msg=base_pol.d_msg,
            d_max=base_pol.d_max,
            d_hidden=base_pol.d_hidden,
            init_log_std=log_std_start,
        ).to(device)
        policy.load_state_dict(clone_state_dict(base_pol), strict=True)
    else:
        policy = DBNWeavingPolicy(init_log_std=log_std_start).to(device)

    if verbose:
        print(
            f"[Policy] DBN={to_portable_relpath(dbn_ckpt_p)} "
            f"({dbn_model.num_parameters}p, SHA={dbn_sha[:12]}) | Policy={policy.num_parameters}p",
            flush=True,
        )

    net_cache: dict[str, RoadNetwork] = {}
    reward_cfg = RewardConfig()
    rng = np.random.default_rng(int(seed) + 220)
    best_score = -float("inf")
    best_pol_state = clone_state_dict(policy)
    best_stage = "init"

    if init_policy_checkpoint is not None:
        p0, _ = evaluate_policy_suite(
            dbn_model,
            policy,
            VAL_FAST_PROBE_SUITE,
            mode="pure",
            device=device,
            network_cache=net_cache,
        )
        best_score = _val_selection_score(p0)
        if verbose:
            print(
                f"[VAL Probe @ init] pure: v/p={p0['total_veh_collisions']}/{p0['total_ped_collisions']} "
                f"clr={p0['min_obb_clearance_m']}m del={p0['mean_delay_s']:.2f}s "
                f"c_brk={p0['total_curve_auto_brake_steps']} sc={best_score:.2f}",
                flush=True,
            )

    # Phase A: iterative closed-loop DAgger
    dagger_buffer: list[_DAggerItem] = []
    dagger_history: list[dict[str, Any]] = []
    for r_idx in range(int(dagger_rounds)):
        t_r0 = time.perf_counter()
        exec_pol = (r_idx > 0) or (init_policy_checkpoint is not None)
        new_items, col_stats = _collect_dagger_round(
            dbn_model,
            policy,
            _build_dagger_round_specs(r_idx, rng),
            execute_policy=exec_pol,
            round_weight=1.0 + 0.25 * r_idx,
            reward_cfg=reward_cfg,
            device=device,
            network_cache=net_cache,
        )
        dagger_buffer.extend(new_items)
        if len(dagger_buffer) > 280_000:
            dagger_buffer = dagger_buffer[-280_000:]

        lr_s = 0.78 ** r_idx
        fit_stats = _fit_dagger_epoch_loop(
            policy,
            dagger_buffer,
            epochs=int(dagger_epochs_per_round),
            actor_lr=2.0e-3 * lr_s,
            critic_lr=2.5e-3 * lr_s,
            underbrake_mult=3.0,
            seed=int(seed) + r_idx * 17,
            device=device,
        )
        probe_r, _ = evaluate_policy_suite(
            dbn_model,
            policy,
            VAL_FAST_PROBE_SUITE,
            mode="pure",
            device=device,
            network_cache=net_cache,
        )
        sc_r = _val_selection_score(probe_r)
        if sc_r > best_score:
            best_score, best_stage = sc_r, f"dagger_round_{r_idx}"
            best_pol_state = clone_state_dict(policy)

        dt_r = time.perf_counter() - t_r0
        dagger_history.append(
            {
                "round": r_idx,
                "execute_policy": exec_pol,
                "buffer_size": len(dagger_buffer),
                "rollout_stats": col_stats,
                "fit_stats": fit_stats,
                "val_pure_veh_cols": probe_r["total_veh_collisions"],
                "val_pure_ped_cols": probe_r["total_ped_collisions"],
                "val_pure_min_clr_m": probe_r["min_obb_clearance_m"],
                "val_pure_delay_s": probe_r["mean_delay_s"],
                "val_pure_nonstop": probe_r["nonstop_rate"],
                "val_pure_curve_auto_brk": probe_r["total_curve_auto_brake_steps"],
                "val_score": round(sc_r, 4),
                "round_s": round(dt_r, 2),
            }
        )
        if verbose:
            tag = "PURE" if exec_pol else "BOOT"
            print(
                f"[DAgger R{r_idx} {tag}] buf={len(dagger_buffer):6d} "
                f"tr={col_stats['veh_collisions']}/{col_stats['ped_collisions']} "
                f"a={fit_stats['actor_loss']:.4f} v={fit_stats['critic_loss']:.4f} | "
                f"VAL pure: v/p={probe_r['total_veh_collisions']}/{probe_r['total_ped_collisions']} "
                f"clr={probe_r['min_obb_clearance_m']}m del={probe_r['mean_delay_s']:.2f}s "
                f"ns={probe_r['nonstop_rate']:.3f} c_brk={probe_r['total_curve_auto_brake_steps']} "
                f"sc={sc_r:.2f} ({dt_r:.1f}s)",
                flush=True,
            )

    policy.load_state_dict(best_pol_state, strict=True)
    with torch.no_grad():
        policy.log_std.fill_(float(log_std_start))

    # Phase B: closed-loop MAPPO fine-tuning (pure mode, no MEU shield)
    mappo_history: list[dict[str, Any]] = []
    if int(mappo_iters) > 0:
        actor_p = list(policy.actor_branch.parameters()) + [policy.log_std]
        critic_p = list(policy.critic_branch.parameters())
        if not {id(p) for p in actor_p}.isdisjoint({id(p) for p in critic_p}):
            raise RuntimeError("Actor and critic parameter groups must stay strictly disjoint.")
        a_opt = torch.optim.AdamW(actor_p, lr=float(actor_lr), weight_decay=1e-4)
        c_opt = torch.optim.AdamW(critic_p, lr=float(critic_lr), weight_decay=1e-4)
        a_sch = torch.optim.lr_scheduler.CosineAnnealingLR(
            a_opt, T_max=max(1, int(mappo_iters)), eta_min=max(1e-5, float(actor_lr) * 0.20)
        )
        c_sch = torch.optim.lr_scheduler.CosineAnnealingLR(
            c_opt, T_max=max(1, int(mappo_iters)), eta_min=max(2e-5, float(critic_lr) * 0.20)
        )
        ret_rms = _RunningMeanStd()
        train_topos = [spec.name for spec in TRAIN_TOPOLOGIES]

        for it in range(1, int(mappo_iters) + 1):
            t_it0 = time.perf_counter()
            sched_ls = float(log_std_start) + (
                (it - 1) / max(1, int(mappo_iters) - 1)
            ) * (float(log_std_end) - float(log_std_start))
            with torch.no_grad():
                policy.log_std.clamp_(sched_ls - 0.12, sched_ls + 0.08)

            iter_samples: list[_StoredSample] = []
            tr_vc = tr_pc = tr_cb = 0
            tr_del: list[float] = []
            tr_ns: list[float] = []
            for ep_k in range(int(episodes_per_iter)):
                topo = train_topos[(it * int(episodes_per_iter) + ep_k) % len(train_topos)]
                ep_seed = int(rng.integers(1000, 1999))
                if topo == "train_arterial_2lane":
                    rate = float(rng.uniform(0.75, 1.30))
                elif topo == "train_grid1x1":
                    rate = float(rng.uniform(0.45, 0.80))
                else:
                    rate = float(rng.uniform(0.55, 1.25))
                ped_r = float(rng.uniform(0.14, 0.20)) if ((it + ep_k) % 2 == 0) else 0.0
                s_ep, m_ep = _collect_mappo_rollout(
                    dbn_model,
                    policy,
                    topo,
                    ep_seed,
                    rate,
                    ped_r,
                    reward_cfg=reward_cfg,
                    device=device,
                    network_cache=net_cache,
                )
                iter_samples.extend(s_ep)
                tr_vc += int(m_ep["collision_pairs"])
                tr_pc += int(m_ep.get("ped_collision_pairs", 0))
                tr_cb += int(m_ep.get("curve_auto_brake_steps", 0))
                tr_del.append(float(m_ep["mean_delay_all_s"]))
                tr_ns.append(float(m_ep["nonstop_rate"]))

            upd = _mappo_update_decoupled(
                policy,
                a_opt,
                c_opt,
                ret_rms,
                iter_samples,
                ppo_epochs=ppo_epochs,
                target_kl=float(target_kl),
                rng=rng,
                device=device,
            )
            a_sch.step()
            c_sch.step()
            with torch.no_grad():
                policy.log_std.clamp_(sched_ls - 0.12, sched_ls + 0.08)

            row_m: dict[str, Any] = {
                "iter": it,
                "n_samples": len(iter_samples),
                "train_veh_cols": tr_vc,
                "train_ped_cols": tr_pc,
                "train_curve_auto_brk": tr_cb,
                "train_delay_s": round(float(np.mean(tr_del)), 3),
                "train_nonstop": round(float(np.mean(tr_ns)), 3),
                "log_std": round(float(policy.log_std.detach().item()), 3),
                "iter_s": round(time.perf_counter() - t_it0, 2),
                **upd,
            }
            if it % 6 == 0 or it == int(mappo_iters):
                val_p, _ = evaluate_policy_suite(
                    dbn_model,
                    policy,
                    VAL_FAST_PROBE_SUITE,
                    mode="pure",
                    device=device,
                    network_cache=net_cache,
                )
                sc = _val_selection_score(val_p)
                row_m.update(
                    {
                        "val_pure_veh_cols": val_p["total_veh_collisions"],
                        "val_pure_ped_cols": val_p["total_ped_collisions"],
                        "val_pure_min_clr_m": val_p["min_obb_clearance_m"],
                        "val_pure_delay_s": val_p["mean_delay_s"],
                        "val_pure_nonstop": val_p["nonstop_rate"],
                        "val_pure_curve_auto_brk": val_p["total_curve_auto_brake_steps"],
                        "val_score": round(sc, 4),
                    }
                )
                if sc > best_score:
                    best_score, best_stage = sc, f"mappo_iter_{it}"
                    best_pol_state = clone_state_dict(policy)
            mappo_history.append(row_m)
            if verbose:
                vs = (
                    f" | VAL pure: v/p={row_m['val_pure_veh_cols']}/{row_m['val_pure_ped_cols']} "
                    f"clr={row_m['val_pure_min_clr_m']}m del={row_m['val_pure_delay_s']:.2f}s "
                    f"c_brk={row_m['val_pure_curve_auto_brk']} sc={row_m['val_score']:.2f}"
                    if "val_score" in row_m
                    else ""
                )
                print(
                    f"[MAPPO {it:02d}/{mappo_iters:02d}] n={len(iter_samples):5d} "
                    f"tr={tr_vc:2d}/{tr_pc:2d} del={row_m['train_delay_s']:.2f}s "
                    f"kl={upd['kl']:.4f} std={math.exp(row_m['log_std']):.2f}{vs} "
                    f"({row_m['iter_s']:.1f}s)",
                    flush=True,
                )

    policy.load_state_dict(best_pol_state, strict=True)
    policy.eval()
    pol_ckpt_p, pol_sha = save_checkpoint(best_pol_state, policy_checkpoint)

    meu_cfg = MEUConfig()
    if run_full_val:
        val_suites_out, val_ablation_out = _run_full_val_evaluation(
            dbn_model, policy, meu_cfg, device, net_cache, verbose
        )
    else:
        val_suites_out, val_ablation_out = {}, {}

    total_wall_s = time.perf_counter() - t_all0
    meta_out: dict[str, Any] = {
        "schema_version": POLICY_SCHEMA_VERSION,
        "checkpoint_path": to_portable_relpath(pol_ckpt_p),
        "checkpoint_sha256": pol_sha,
        "dbn_checkpoint_path": to_portable_relpath(dbn_ckpt_p),
        "dbn_checkpoint_sha256": dbn_sha,
        "init_policy_sha256": init_pol_sha,
        "selected_stage": best_stage,
        "best_val_probe_score": round(float(best_score), 4),
        "policy_config": policy.config_dict(),
        "meu_config": {
            "lambda_coll": meu_cfg.lambda_coll,
            "gamma_dev": meu_cfg.gamma_dev,
            "effort_weight": meu_cfg.effort_weight,
            "j_max_mps3": meu_cfg.j_max_mps3,
        },
        "train_config": {
            "seed": int(seed),
            "dagger_rounds": int(dagger_rounds),
            "dagger_epochs_per_round": int(dagger_epochs_per_round),
            "mappo_iters": int(mappo_iters),
            "episodes_per_iter": int(episodes_per_iter),
            "total_mappo_episodes": int(mappo_iters) * int(episodes_per_iter),
            "ppo_epochs": int(ppo_epochs),
            "actor_lr": float(actor_lr),
            "critic_lr": float(critic_lr),
            "log_std_start": float(log_std_start),
            "log_std_end": float(log_std_end),
            "target_kl": float(target_kl),
            "train_topologies": [s.name for s in TRAIN_TOPOLOGIES],
            "val_topologies": [s.name for s in VAL_TOPOLOGIES],
            "total_wall_time_s": round(float(total_wall_s), 2),
        },
        "dagger_history": dagger_history,
        "mappo_history": mappo_history,
        "val_suites": val_suites_out,
        "val_ablations": val_ablation_out,
    }
    write_json_meta(meta_out, policy_meta)

    if verbose and run_full_val:
        for s_name, arms in val_suites_out.items():
            print(f"\n  -- {s_name} --", flush=True)
            for k, a in arms.items():
                print(
                    f"    {k:18s} | v/p={a['total_veh_collisions']:2d}/{a['total_ped_collisions']:2d} "
                    f"clr={a['min_obb_clearance_m']}m p_clr={a['min_ped_clearance_m']}m "
                    f"del={a['mean_delay_s']:5.2f}s p95={a['p95_delay_s']:5.2f}s "
                    f"ns={a['nonstop_rate']:.3f} comp={a['completion_rate']:.3f} "
                    f"c_brk={a['total_curve_auto_brake_steps']:4d} "
                    f"mod={a['mean_upstream_mod_dist_m']:4.1f}m",
                    flush=True,
                )
        print("\n  -- Causal Ablations on val_cars --", flush=True)
        for k, a in val_ablation_out.items():
            print(
                f"    {k:22s} | cols={a['total_veh_collisions']:3d} "
                f"clr={a['min_obb_clearance_m']}m del={a['mean_delay_s']:5.2f}s "
                f"ns={a['nonstop_rate']:.3f} L1={a['action_L1_delta']:.3f} "
                f"({a['action_L1_delta_interact']:.3f})",
                flush=True,
            )
        print(
            f"\nPolicy saved: {to_portable_relpath(pol_ckpt_p)} "
            f"(SHA-256: {pol_sha}) in {total_wall_s:.1f}s",
            flush=True,
        )
    return policy, meta_out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train DBNWeavingPolicy via iterative DAgger + decoupled MAPPO."
    )
    parser.add_argument(
        "--dbn-checkpoint", type=str, default="outputs/nextgen/models/dbn_updater_v22.pt"
    )
    parser.add_argument(
        "--dbn-meta", type=str, default="outputs/nextgen/models/dbn_updater_v22_meta.json"
    )
    parser.add_argument("--init-policy", type=str, default=None)
    parser.add_argument("--init-policy-meta", type=str, default=None)
    parser.add_argument(
        "--checkpoint", type=str, default="outputs/nextgen/models/weaving_policy_v22.pt"
    )
    parser.add_argument(
        "--meta", type=str, default="outputs/nextgen/models/weaving_policy_v22_meta.json"
    )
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
    args = parser.parse_args(argv)
    train_policy_v22(
        dbn_checkpoint=args.dbn_checkpoint,
        dbn_meta=args.dbn_meta,
        init_policy_checkpoint=args.init_policy,
        init_policy_meta=args.init_policy_meta,
        policy_checkpoint=args.checkpoint,
        policy_meta=args.meta,
        dagger_rounds=args.dagger_rounds,
        dagger_epochs_per_round=args.dagger_epochs,
        mappo_iters=args.mappo_iters,
        episodes_per_iter=args.episodes_per_iter,
        ppo_epochs=args.ppo_epochs,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        log_std_start=args.log_std_start,
        log_std_end=args.log_std_end,
        target_kl=args.target_kl,
        run_full_val=not args.skip_full_val,
        seed=args.seed,
        verbose=True,
    )


if __name__ == "__main__":
    main()

__all__ = [
    "PolicyEvalSpec",
    "RewardConfig",
    "VAL_CARS_SUITE",
    "VAL_FAST_PROBE_SUITE",
    "VAL_HIGHDENSITY_SUITE",
    "VAL_MULTILANE_SUITE",
    "VAL_PEDS_SUITE",
    "compute_action_l1_delta",
    "compute_dbn_teacher_action",
    "compute_step_emergent_rewards",
    "evaluate_policy_suite",
    "load_trained_policy",
    "make_split_episode",
    "train_policy_v22",
]
