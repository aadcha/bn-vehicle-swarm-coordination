"""Milestone V2.1-B Training & Held-Out VAL Verification Pipeline.

Implements:
1. Step 4A — Mixed Offline + On-Policy DAgger + Pedestrian `TRAIN` & `VAL` dataset
   generation strictly honoring I-R2 split disjointness (`outputs/nextgen/datasets_v21/`).
2. Step 4B — Causal truncated-BPTT refitting of compact 154K `NeuralDBNUpdater` from Stage 3
   checkpoint (`dbn_updater_stage3.pt`) -> `outputs/nextgen/models/dbn_updater_v21.pt`,
   verifying Gate I-D3 across `val_behavioral`, `val_onpolicy`, and `val_pedestrian`.
3. Step 4C — Minimal-objective closed-loop MAPPO fine-tune of compact 62K `DBNWeavingPolicy`
   from Stage 4 checkpoint (`weaving_policy_stage4.pt`) paired with frozen
   `dbn_updater_v21.pt` -> `outputs/nextgen/models/weaving_policy_v21.pt`, with full
   Stage 3/4 vs V2.1 head-to-head held-out VAL comparison (cars-only, pedestrians,
   2-lane arterial, and I-D2 causal ablations).

Strict Scientific Integrity:
- I-R2: NEVER touches `unseen_grid3x3_asym`, `unseen_grid4x4_city`, or ANY real-world city.
- Exact compact 154K `NeuralDBNUpdater` & 62K `DBNWeavingPolicy` architectures (`N_TIME_BINS=7`).
- Exact minimal unbiased reward:
      r_i^t = -dt * (1 - v_i^t / v_max_i) - lambda_coll * I(veh_or_ped_collision_i^t)
              - 0.002 * (a_i^t / a_max_i)^2
  ZERO heuristic cushions, ZERO event hacks, ZERO runtime MEU shield during MAPPO rollouts.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from nextgen.data.dataset import (
    BehaviorPolicyName,
    EpisodeRecord,
    file_sha256,
    generate_episode,
    load_episode_dataset,
    save_episode_dataset,
    summarize_episodes,
)
from nextgen.data.splits import (
    TRAIN_TOPOLOGIES,
    VAL_TOPOLOGIES,
    assert_split_disjoint,
    validate_topology_and_seed_for_split,
)
from nextgen.dbn.cpd import AblationMode, DBNBeliefCache
from nextgen.dbn.graph import EDGE_TYPE_PEDESTRIAN, R_COMM_DEFAULT_M
from nextgen.dbn.neural_updater import NeuralDBNUpdater, UnlearnedPriorDBN
from nextgen.env.demand import DemandCohort, generate_random_demand
from nextgen.env.network import RoadNetwork
from nextgen.env.pedestrians import (
    PedMode,
    PedestrianCohort,
    generate_pedestrian_demand,
)
from nextgen.env.simulator import TrafficSimulator, VehicleV2VState
from nextgen.policy.coordinator import (
    CoordinatorMode,
    EmergentDBNCoordinator,
    resolve_artifact_path,
)
from nextgen.policy.meu import MEUConfig, select_meu_action
from nextgen.policy.weaving_policy import (
    DBNWeavingPolicy,
    PARENT_FEAT_DIM,
    PolicyBatch,
    accel_to_norm_action,
    norm_action_to_accel,
    pack_contexts_to_batch,
)
from nextgen.train.train_dbn import (
    LossWeights,
    compute_ece,
    compute_junction_step_loss,
    evaluate_dbn_model,
    load_trained_dbn,
)
from nextgen.train.train_policy import (
    MinimalRewardConfig,
    _StoredSample,
    _WarmstartItem,
    _ppo_update,
    _run_warmstart,
    compute_step_minimal_rewards,
    load_trained_policy,
)

# =============================================================================
# Split-Validated Episode Factory (With Optional Crosswalk Pedestrians)
# =============================================================================


def make_v21_split_episode(
    topology_name: str,
    seed: int,
    split: Literal["train", "val"],
    *,
    duration_s: float = 30.0,
    arrival_rate_veh_per_s: float = 0.70,
    ped_rate_per_junction_s: float = 0.0,
    ped_mode: PedMode = "lightless_curb_assertive",
    dt_ctrl: float = 0.10,
    dt_phys: float = 0.02,
    r_comm_m: float = R_COMM_DEFAULT_M,
    network_cache: dict[str, RoadNetwork] | None = None,
) -> tuple[RoadNetwork, DemandCohort, PedestrianCohort | None, TrafficSimulator]:
    """Strictly I-R2-guarded episode factory supporting optional crosswalk pedestrians."""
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
    return network, demand, ped_cohort, sim


# =============================================================================
# Step 4A: Mixed Offline + On-Policy DAgger + Pedestrian Dataset Generation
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


# 26 TRAIN episodes (strictly seeds 1000..1999 across all 5 TRAIN topologies):
# - 13 offline behavioral (50%) + 13 on-policy neural_dbn_meu (50%)
# - 11 with crosswalk pedestrians (~42%, ped_rate 0.14..0.18)
V21_TRAIN_PLAN: tuple[EpisodePlanItem, ...] = (
    # --- train_grid1x1 (4 eps: 2 offline, 2 on-policy; 2 with peds) ---
    EpisodePlanItem("train", "train", "train_grid1x1", 1010, 0.45, "gap_weave", 0.0),
    EpisodePlanItem("train", "train", "train_grid1x1", 1011, 0.55, "cautious_yield", 0.16),
    EpisodePlanItem("train", "train", "train_grid1x1", 1012, 0.55, "neural_dbn_meu", 0.0),
    EpisodePlanItem("train", "train", "train_grid1x1", 1013, 0.60, "neural_dbn_meu", 0.16),
    # --- train_grid2x2 (6 eps: 3 offline, 3 on-policy; 2 with peds) ---
    EpisodePlanItem("train", "train", "train_grid2x2", 1110, 0.45, "gap_weave", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2", 1111, 0.65, "noisy_modulate", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2", 1112, 0.70, "cautious_yield", 0.15),
    EpisodePlanItem("train", "train", "train_grid2x2", 1113, 0.55, "neural_dbn_meu", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2", 1114, 0.85, "neural_dbn_meu", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2", 1115, 0.70, "neural_dbn_meu", 0.16),
    # --- train_grid2x3_asym (5 eps: 2 offline, 3 on-policy; 2 with peds) ---
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1210, 0.55, "gap_weave", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1211, 0.75, "noisy_modulate", 0.15),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1212, 0.65, "neural_dbn_meu", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1213, 0.90, "neural_dbn_meu", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x3_asym", 1214, 0.75, "neural_dbn_meu", 0.15),
    # --- train_arterial_2lane (6 eps: 3 offline, 3 on-policy; 3 with peds) ---
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1310, 0.70, "gap_weave", 0.0),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1311, 0.90, "cautious_yield", 0.14),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1312, 0.85, "noisy_modulate", 0.17),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1313, 0.80, "neural_dbn_meu", 0.0),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1314, 1.05, "neural_dbn_meu", 0.0),
    EpisodePlanItem("train", "train", "train_arterial_2lane", 1315, 0.85, "neural_dbn_meu", 0.16),
    # --- train_grid2x2_short (5 eps: 3 offline, 2 on-policy; 2 with peds) ---
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1410, 0.55, "gap_weave", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1411, 0.75, "cautious_yield", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1412, 0.65, "noisy_modulate", 0.18),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1413, 0.75, "neural_dbn_meu", 0.0),
    EpisodePlanItem("train", "train", "train_grid2x2_short", 1414, 0.65, "neural_dbn_meu", 0.15),
)

# 10 VAL episodes (strictly seeds 2000..2099 across all 3 VAL topologies), split into 3 regimes:
V21_VAL_PLAN: tuple[EpisodePlanItem, ...] = (
    # Regime 1: val_behavioral (3 offline episodes across all 3 VAL topologies)
    EpisodePlanItem("val", "val_behavioral", "val_grid2x2_125", 2020, 0.60, "gap_weave", 0.0),
    EpisodePlanItem("val", "val_behavioral", "val_grid2x3_115", 2021, 0.70, "cautious_yield", 0.0),
    EpisodePlanItem("val", "val_behavioral", "val_arterial_2lane_50", 2022, 0.85, "noisy_modulate", 0.0),
    # Regime 2: val_onpolicy (4 on-policy cars-only episodes across all 3 VAL topologies)
    EpisodePlanItem("val", "val_onpolicy", "val_grid2x2_125", 2030, 0.60, "neural_dbn_meu", 0.0),
    EpisodePlanItem("val", "val_onpolicy", "val_grid2x2_125", 2031, 0.85, "neural_dbn_meu", 0.0),
    EpisodePlanItem("val", "val_onpolicy", "val_grid2x3_115", 2032, 0.85, "neural_dbn_meu", 0.0),
    EpisodePlanItem("val", "val_onpolicy", "val_arterial_2lane_50", 2033, 0.95, "neural_dbn_meu", 0.0),
    # Regime 3: val_pedestrian (3 crosswalk pedestrian episodes across all 3 VAL topologies)
    EpisodePlanItem("val", "val_pedestrian", "val_grid2x2_125", 2040, 0.65, "neural_dbn_meu", 0.15),
    EpisodePlanItem("val", "val_pedestrian", "val_grid2x3_115", 2041, 0.75, "neural_dbn_meu", 0.15),
    EpisodePlanItem("val", "val_pedestrian", "val_arterial_2lane_50", 2042, 0.85, "neural_dbn_meu", 0.16),
)


def generate_v21_datasets(
    output_dir: str | Path = "outputs/nextgen/datasets_v21",
    *,
    stage3_dbn_ckpt: str | Path = "outputs/nextgen/models/dbn_updater_stage3.pt",
    stage3_dbn_meta: str | Path = "outputs/nextgen/models/dbn_updater_stage3_meta.json",
    stage4_pol_ckpt: str | Path = "outputs/nextgen/models/weaving_policy_stage4.pt",
    stage4_pol_meta: str | Path = "outputs/nextgen/models/weaving_policy_stage4_meta.json",
    duration_s: float = 30.0,
    max_time_s: float = 52.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generate V2.1 mixed offline + on-policy DAgger + pedestrian TRAIN & VAL datasets (I-R2)."""
    assert_split_disjoint()
    torch.set_num_threads(4)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    dbn_p = resolve_artifact_path(stage3_dbn_ckpt)
    dbn_m_p = resolve_artifact_path(stage3_dbn_meta)
    pol_p = resolve_artifact_path(stage4_pol_ckpt)
    pol_m_p = resolve_artifact_path(stage4_pol_meta)
    dbn_s3, _ = load_trained_dbn(dbn_p, dbn_m_p, verify_sha256=True, device="cpu")
    pol_s4, _ = load_trained_policy(pol_p, pol_m_p, verify_sha256=True, device="cpu")
    onpolicy_coord = EmergentDBNCoordinator(
        dbn_s3,
        pol_s4,
        mode="meu",
        ablation="none",
        meu_config=MEUConfig(lambda_coll=100.0, gamma_dev=0.08),
        deterministic=True,
        device="cpu",
    )

    net_cache: dict[str, RoadNetwork] = {}
    t0 = time.perf_counter()

    grouped: dict[str, list[EpisodeRecord]] = {
        "train": [],
        "val_behavioral": [],
        "val_onpolicy": [],
        "val_pedestrian": [],
    }
    ep_meta_by_group: dict[str, list[dict[str, Any]]] = {k: [] for k in grouped}

    all_plan = list(V21_TRAIN_PLAN) + list(V21_VAL_PLAN)
    for idx, item in enumerate(all_plan, start=1):
        ctrl = onpolicy_coord if item.policy_name == "neural_dbn_meu" else None
        ep = generate_episode(
            split=item.split,
            topology_name=item.topology_name,
            seed=item.seed,
            arrival_rate_veh_per_s=item.arrival_rate_veh_per_s,
            policy_name=item.policy_name,
            duration_s=duration_s,
            max_time_s=max_time_s,
            network_cache=net_cache,
            ped_rate_per_junction_s=item.ped_rate_per_junction_s,
            controller=ctrl,
        )
        grouped[item.regime].append(ep)
        ep_meta_by_group[item.regime].append(
            {
                "topology": item.topology_name,
                "seed": item.seed,
                "arrival_rate_veh_per_s": item.arrival_rate_veh_per_s,
                "policy": item.policy_name,
                "ped_rate_per_junction_s": item.ped_rate_per_junction_s,
                "cohort_sha256": ep.cohort_sha256,
                "ped_cohort_sha256": ep.ped_cohort_sha256,
                "num_timesteps": len(ep.timesteps),
                "collisions": int(ep.sim_metrics.get("collision_pairs", 0)),
                "ped_collisions": int(ep.sim_metrics.get("ped_collision_pairs", 0)),
                "completion_rate": round(float(ep.sim_metrics.get("completion_rate", 0.0)), 4),
            }
        )
        if verbose and (idx % 6 == 0 or idx == len(all_plan)):
            print(
                f"[Dataset V2.1] {idx:02d}/{len(all_plan):02d} ({item.regime:14s} | {item.topology_name:21s} "
                f"s={item.seed} pol={item.policy_name:14s} ped={item.ped_rate_per_junction_s:.2f}) "
                f"cols={ep.sim_metrics.get('collision_pairs', 0)}/{ep.sim_metrics.get('ped_collision_pairs', 0)} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    manifest: dict[str, Any] = {
        "version": "v2.1",
        "splits_disjoint_verified": True,
        "duration_s": float(duration_s),
        "max_time_s": float(max_time_s),
        "onpolicy_collector": {
            "dbn_checkpoint_sha256": file_sha256(dbn_p),
            "policy_checkpoint_sha256": file_sha256(pol_p),
            "mode": "meu",
        },
        "splits": {},
    }

    for group_name, eps in grouped.items():
        pt_path = out_root / f"{group_name}_episodes.pt"
        sha = save_episode_dataset(eps, pt_path)
        manifest["splits"][group_name] = {
            "file": str(pt_path),
            "sha256": sha,
            "summary": summarize_episodes(eps),
            "episodes": ep_meta_by_group[group_name],
        }

    manifest_path = out_root / "manifest.json"
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    if verbose:
        print(
            f"[Dataset V2.1] Saved to {out_root} in {time.perf_counter() - t0:.1f}s "
            f"(manifest SHA-256: {manifest['manifest_sha256']})",
            flush=True,
        )
    return manifest


def load_v21_datasets(
    dataset_dir: str | Path = "outputs/nextgen/datasets_v21",
) -> tuple[dict[str, list[EpisodeRecord]], dict[str, Any], str]:
    """Load SHA-256-verified V2.1 dataset splits safely with `weights_only=True`."""
    ds_root = resolve_artifact_path(dataset_dir)
    manifest_p = ds_root / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest_sha = file_sha256(manifest_p)
    out: dict[str, list[EpisodeRecord]] = {}
    for split_key in ("train", "val_behavioral", "val_onpolicy", "val_pedestrian"):
        info = manifest["splits"][split_key]
        fp = Path(info["file"])
        if not fp.exists():
            fp = ds_root / fp.name
        out[split_key] = load_episode_dataset(fp, expected_sha256=info["sha256"])
    return out, manifest, manifest_sha


# =============================================================================
# Step 4B: Per-Junction-Cache Causal Evaluator & DBN Refit Trainer
# =============================================================================


@torch.no_grad()
def evaluate_dbn_per_junction(
    model: NeuralDBNUpdater | UnlearnedPriorDBN,
    episodes: Sequence[EpisodeRecord],
    *,
    ablation: AblationMode = "none",
    ablation_seed: int = 0,
    verify_dag: bool = False,
) -> dict[str, float]:
    """Evaluate DBN chronologically with per-junction caches (matching V2.1-A coordinator)."""
    if isinstance(model, torch.nn.Module):
        model.eval()

    action_nll_sum = 0.0
    action_correct = 0
    action_total = 0
    time_nll_sum = 0.0
    time_correct = 0
    time_total = 0
    yield_probs_all: list[np.ndarray] = []
    yield_labels_all: list[np.ndarray] = []
    prec_correct = 0
    prec_total = 0
    ent_a_sum = 0.0
    ent_t_sum = 0.0
    ent_total = 0
    step_calls = 0
    t_infer_total = 0.0
    eps = 1e-7

    for ep in episodes:
        j_caches: dict[str, DBNBeliefCache] = {}
        for step_samples in ep.timesteps:
            active_by_junc: dict[str, set[str]] = {}
            for sample in step_samples:
                jid = sample.cand.junction_id
                j_cache = j_caches.get(jid)
                if j_cache is None:
                    j_cache = DBNBeliefCache()
                    j_caches[jid] = j_cache
                active_by_junc[jid] = set(sample.cand.node_ids)

                t0 = time.perf_counter()
                state, post = model.forward_junction(
                    sample.cand,
                    j_cache,
                    timestamp=sample.timestamp,
                    ablation=ablation,
                    ablation_seed=ablation_seed,
                    update_cache=True,
                    verify_dag=verify_dag,
                )
                t_infer_total += time.perf_counter() - t0
                step_calls += 1

                if sample.cand.num_nodes == 0:
                    continue

                b_a = post.b_A.detach().cpu().numpy()
                b_t = post.b_T.detach().cpu().numpy()
                p_y = post.p_yield.detach().cpu().numpy()

                ent_a_sum += float(-(b_a * np.log(np.clip(b_a, eps, 1.0))).sum())
                ent_t_sum += float(-(b_t * np.log(np.clip(b_t, eps, 1.0))).sum())
                ent_total += int(b_a.shape[0])

                if sample.y_action_mask.any():
                    ma = sample.y_action_mask
                    ya = sample.y_action[ma]
                    pa = b_a[ma]
                    p_true = np.clip(pa[np.arange(ya.size), ya], eps, 1.0)
                    action_nll_sum += float(-np.log(p_true).sum())
                    action_correct += int((pa.argmax(axis=-1) == ya).sum())
                    action_total += int(ya.size)

                if sample.y_time_mask.any():
                    mt = sample.y_time_mask
                    yt = sample.y_time_bin[mt]
                    pt = b_t[mt]
                    p_true = np.clip(pt[np.arange(yt.size), yt], eps, 1.0)
                    time_nll_sum += float(-np.log(p_true).sum())
                    time_correct += int((pt.argmax(axis=-1) == yt).sum())
                    time_total += int(yt.size)

                if sample.y_yield_mask.any():
                    my = sample.y_yield_mask
                    yield_probs_all.append(p_y[my])
                    yield_labels_all.append(sample.y_yield[my])

                if sample.cand.num_pairs > 0 and sample.y_prec_mask.any():
                    mp = sample.y_prec_mask
                    pi_np = state.priority_finite.detach().cpu().numpy()
                    u = sample.cand.pair_u[mp]
                    v = sample.cand.pair_v[mp]
                    pred_u_first = pi_np[u] > pi_np[v]
                    gt_u_first = sample.y_prec_u_before_v[mp] > 0.5
                    prec_correct += int((pred_u_first == gt_u_first).sum())
                    prec_total += int(mp.sum())

            for jid_k in list(j_caches.keys()):
                j_caches[jid_k].prune(active_by_junc.get(jid_k, set()))

    action_nll = action_nll_sum / max(1, action_total)
    action_acc = action_correct / max(1, action_total)
    time_nll = time_nll_sum / max(1, time_total)
    time_acc = time_correct / max(1, time_total)

    if yield_probs_all:
        yp = np.clip(np.concatenate(yield_probs_all), 1e-6, 1.0 - 1e-6)
        yl = np.concatenate(yield_labels_all)
        yield_nll = float(-(yl * np.log(yp) + (1.0 - yl) * np.log(1.0 - yp)).mean())
        yield_brier = float(((yp - yl) ** 2).mean())
        yield_ece = compute_ece(yp, yl, n_bins=15)
        yield_acc = float(((yp >= 0.5) == (yl >= 0.5)).mean())
    else:
        yield_nll = yield_brier = yield_ece = yield_acc = 0.0

    prec_acc = prec_correct / max(1, prec_total)
    combined_nll = action_nll + time_nll + yield_nll
    return {
        "action_nll": round(float(action_nll), 5),
        "action_acc": round(float(action_acc), 5),
        "time_bin_nll": round(float(time_nll), 5),
        "time_bin_acc": round(float(time_acc), 5),
        "yield_nll": round(float(yield_nll), 5),
        "yield_brier": round(float(yield_brier), 5),
        "yield_ece": round(float(yield_ece), 5),
        "yield_acc": round(float(yield_acc), 5),
        "combined_nll": round(float(combined_nll), 5),
        "precedence_acc": round(float(prec_acc), 5),
        "mean_entropy_A": round(float(ent_a_sum / max(1, ent_total)), 5),
        "mean_entropy_T": round(float(ent_t_sum / max(1, ent_total)), 5),
        "mean_step_ms": round(float((t_infer_total / max(1, step_calls)) * 1000.0), 4),
        "n_action_samples": int(action_total),
        "n_time_samples": int(time_total),
        "n_yield_samples": int(sum(arr.size for arr in yield_probs_all)),
        "n_precedence_pairs": int(prec_total),
    }


def evaluate_dbn_all_regimes(
    model: NeuralDBNUpdater,
    val_regimes: Mapping[str, Sequence[EpisodeRecord]],
    *,
    use_per_junction_cache: bool = False,
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate a DBN model across all 3 VAL regimes and all 5 I-D3 ablation arms."""
    eval_fn = evaluate_dbn_per_junction if use_per_junction_cache else evaluate_dbn_model
    unlearned = UnlearnedPriorDBN()
    out: dict[str, dict[str, dict[str, float]]] = {}
    for regime_name, eps in val_regimes.items():
        out[regime_name] = {
            "neural_dbn_full": eval_fn(model, eps, ablation="none", verify_dag=True),
            "neural_dbn_empty_edges": eval_fn(model, eps, ablation="empty_edges"),
            "neural_dbn_shuffled_parents": eval_fn(model, eps, ablation="shuffled_parents", ablation_seed=42),
            "neural_dbn_uniform_cpd": eval_fn(model, eps, ablation="uniform_cpd"),
            "unlearned_prior_dbn": eval_fn(unlearned, eps, ablation="none"),
        }
    return out


def refit_dbn_v21(
    train_episodes: Sequence[EpisodeRecord],
    val_regimes: Mapping[str, Sequence[EpisodeRecord]],
    *,
    init_checkpoint: str | Path = "outputs/nextgen/models/dbn_updater_stage3.pt",
    init_meta: str | Path = "outputs/nextgen/models/dbn_updater_stage3_meta.json",
    output_checkpoint: str | Path = "outputs/nextgen/models/dbn_updater_v21.pt",
    output_meta: str | Path = "outputs/nextgen/models/dbn_updater_v21_meta.json",
    epochs: int = 10,
    tbptt_steps: int = 24,
    lr: float = 9e-4,
    weight_decay: float = 3e-4,
    grad_clip: float = 2.0,
    seed: int = 42,
    dataset_manifest_sha256: str = "",
    verbose: bool = True,
) -> tuple[NeuralDBNUpdater, dict[str, Any]]:
    """Refit compact 154K `NeuralDBNUpdater` from Stage 3 on mixed V2.1 TRAIN data (strict I-R2)."""
    assert_split_disjoint()
    torch.set_num_threads(4)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    for ep in train_episodes:
        if ep.split != "train":
            raise ValueError(f"I-R2 violation: non-train episode {ep.topology_name} passed to refit_dbn_v21!")
    for rname, eps in val_regimes.items():
        for ep in eps:
            if ep.split != "val":
                raise ValueError(f"I-R2 violation: non-val episode {ep.topology_name} in {rname}!")

    init_p = resolve_artifact_path(init_checkpoint)
    init_m_p = resolve_artifact_path(init_meta)
    base_stage3, _ = load_trained_dbn(init_p, init_m_p, verify_sha256=True, device="cpu")
    init_sha = file_sha256(init_p)

    # Fresh model with identical 154K architecture initialized strictly from Stage 3 weights
    model = NeuralDBNUpdater(
        d_model=base_stage3.d_model,
        n_heads=base_stage3.n_heads,
        pair_hidden=base_stage3.pair_hidden,
        priority_residual_bound=base_stage3.priority_residual_bound,
    )
    model.load_state_dict({k: v.detach().cpu().clone() for k, v in base_stage3.state_dict().items()})
    assert model.num_parameters == base_stage3.num_parameters

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)), eta_min=8e-5)
    loss_weights = LossWeights()

    # Evaluate epoch-0 Stage 3 baseline on all 3 VAL regimes
    t_start = time.perf_counter()
    s3_val_shared = evaluate_dbn_all_regimes(base_stage3, val_regimes, use_per_junction_cache=False)
    s3_bal_nll = float(
        np.mean([s3_val_shared[r]["neural_dbn_full"]["combined_nll"] for r in ("val_behavioral", "val_onpolicy", "val_pedestrian")])
    )
    if verbose:
        print(
            f"[DBN V2.1 Init @ Stage3] bal_VAL_NLL={s3_bal_nll:.4f} | "
            f"beh={s3_val_shared['val_behavioral']['neural_dbn_full']['combined_nll']:.4f} "
            f"onp={s3_val_shared['val_onpolicy']['neural_dbn_full']['combined_nll']:.4f} "
            f"(T={s3_val_shared['val_onpolicy']['neural_dbn_full']['time_bin_nll']:.4f} vs empty={s3_val_shared['val_onpolicy']['neural_dbn_empty_edges']['time_bin_nll']:.4f}) "
            f"ped={s3_val_shared['val_pedestrian']['neural_dbn_full']['combined_nll']:.4f}",
            flush=True,
        )

    best_score = s3_bal_nll
    best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    history: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(seed))

    for epoch in range(1, int(epochs) + 1):
        model.train()
        ep_order = rng.permutation(len(train_episodes)).tolist()
        ep_loss_sum = 0.0
        ep_step_count = 0
        t_ep0 = time.perf_counter()

        for ep_idx in ep_order:
            ep = train_episodes[ep_idx]
            j_caches: dict[str, DBNBeliefCache] = {}
            optimizer.zero_grad(set_to_none=True)
            chunk_losses: list[torch.Tensor] = []
            steps_in_chunk = 0

            for step_samples in ep.timesteps:
                active_by_junc: dict[str, set[str]] = {}
                for sample in step_samples:
                    jid = sample.cand.junction_id
                    j_cache = j_caches.get(jid)
                    if j_cache is None:
                        j_cache = DBNBeliefCache()
                        j_caches[jid] = j_cache
                    active_by_junc[jid] = set(sample.cand.node_ids)

                    state, post = model.forward_junction(
                        sample.cand,
                        j_cache,
                        timestamp=sample.timestamp,
                        ablation="none",
                        update_cache=True,
                    )
                    loss_s, _ = compute_junction_step_loss(state, post, sample, weights=loss_weights)
                    if loss_s is not None:
                        chunk_losses.append(loss_s)
                        ep_loss_sum += float(loss_s.detach().item())
                        ep_step_count += 1

                for jid_k in list(j_caches.keys()):
                    j_caches[jid_k].prune(active_by_junc.get(jid_k, set()))
                steps_in_chunk += 1

                if steps_in_chunk >= int(tbptt_steps):
                    if chunk_losses:
                        torch.stack(chunk_losses).mean().backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        chunk_losses.clear()
                    for jc in j_caches.values():
                        jc.detach()
                    steps_in_chunk = 0

            if chunk_losses:
                torch.stack(chunk_losses).mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for jc in j_caches.values():
                jc.detach()

        scheduler.step()
        train_loss = ep_loss_sum / max(1, ep_step_count)

        # Evaluate strictly on all 3 held-out VAL regimes (standard Stage 3 evaluator)
        m_beh = evaluate_dbn_model(model, val_regimes["val_behavioral"], ablation="none")
        m_onp = evaluate_dbn_model(model, val_regimes["val_onpolicy"], ablation="none")
        m_onp_emp = evaluate_dbn_model(model, val_regimes["val_onpolicy"], ablation="empty_edges")
        m_ped = evaluate_dbn_model(model, val_regimes["val_pedestrian"], ablation="none")
        bal_nll = (m_beh["combined_nll"] + m_onp["combined_nll"] + m_ped["combined_nll"]) / 3.0

        # Require on-policy time_bin_nll < empty_edges for candidate eligibility (if achievable)
        onp_t_beats_empty = m_onp["time_bin_nll"] < m_onp_emp["time_bin_nll"]
        eff_score = bal_nll + (0.0 if onp_t_beats_empty else 0.5)
        if eff_score < best_score:
            best_score = eff_score
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        ep_dt = time.perf_counter() - t_ep0
        row = {
            "epoch": epoch,
            "lr": round(float(scheduler.get_last_lr()[0]), 6),
            "train_loss": round(float(train_loss), 5),
            "val_balanced_nll": round(float(bal_nll), 5),
            "val_beh_nll": m_beh["combined_nll"],
            "val_onp_nll": m_onp["combined_nll"],
            "val_onp_time_nll": m_onp["time_bin_nll"],
            "val_onp_empty_time_nll": m_onp_emp["time_bin_nll"],
            "val_onp_ece": m_onp["yield_ece"],
            "val_ped_nll": m_ped["combined_nll"],
            "val_ped_ece": m_ped["yield_ece"],
            "epoch_s": round(float(ep_dt), 2),
        }
        history.append(row)
        if verbose:
            print(
                f"[DBN V2.1 Ep {epoch:02d}/{epochs:02d}] tr={train_loss:.4f} | bal_VAL={bal_nll:.4f} | "
                f"beh={m_beh['combined_nll']:.4f} onp={m_onp['combined_nll']:.4f} "
                f"(T={m_onp['time_bin_nll']:.4f} vs emp={m_onp_emp['time_bin_nll']:.4f}, ece={m_onp['yield_ece']:.4f}) "
                f"ped={m_ped['combined_nll']:.4f} (ece={m_ped['yield_ece']:.4f}) ({ep_dt:.1f}s)",
                flush=True,
            )

    model.load_state_dict(best_state_dict)
    model.eval()

    ckpt_p = Path(output_checkpoint)
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state_dict, ckpt_p)
    ckpt_sha = file_sha256(ckpt_p)

    # Full 5-arm held-out VAL evaluation (both standard shared-cache and per-junction-cache evaluators)
    v21_val_shared = evaluate_dbn_all_regimes(model, val_regimes, use_per_junction_cache=False)
    v21_val_per_junc = evaluate_dbn_all_regimes(model, val_regimes, use_per_junction_cache=True)
    s3_val_per_junc = evaluate_dbn_all_regimes(base_stage3, val_regimes, use_per_junction_cache=True)

    # Also verify zero regression on original Stage 3 offline VAL dataset if present
    orig_val_compare: dict[str, Any] = {}
    orig_man_p = resolve_artifact_path("outputs/nextgen/datasets/manifest.json")
    if orig_man_p.exists():
        orig_man = json.loads(orig_man_p.read_text(encoding="utf-8"))
        orig_val_info = orig_man["splits"]["val"]
        orig_val_p = resolve_artifact_path(orig_val_info["file"])
        if orig_val_p.exists():
            orig_val_eps = load_episode_dataset(orig_val_p, expected_sha256=orig_val_info["sha256"])
            orig_val_compare = {
                "stage3_full": evaluate_dbn_model(base_stage3, orig_val_eps, ablation="none"),
                "v21_full": evaluate_dbn_model(model, orig_val_eps, ablation="none", verify_dag=True),
                "v21_empty_edges": evaluate_dbn_model(model, orig_val_eps, ablation="empty_edges"),
            }

    total_train_s = time.perf_counter() - t_start
    meta = {
        "version": "v2.1",
        "checkpoint_path": str(ckpt_p),
        "checkpoint_sha256": ckpt_sha,
        "init_stage3_sha256": init_sha,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "selected_epoch": int(best_epoch),
        "model_config": model.config_dict(),
        "train_config": {
            "epochs": int(epochs),
            "tbptt_steps": int(tbptt_steps),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "grad_clip": float(grad_clip),
            "seed": int(seed),
            "num_train_episodes": len(train_episodes),
            "train_topologies": sorted({ep.topology_name for ep in train_episodes}),
            "val_topologies": sorted({ep.topology_name for eps in val_regimes.values() for ep in eps}),
            "train_wall_time_s": round(float(total_train_s), 2),
        },
        "stage3_val_comparison": s3_val_shared,
        "v21_val_comparison": v21_val_shared,
        "stage3_val_per_junction": s3_val_per_junc,
        "v21_val_per_junction": v21_val_per_junc,
        "orig_stage3_val_check": orig_val_compare,
        "history": history,
    }

    meta_p = Path(output_meta)
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")

    if verbose:
        print("\n=== Step 4B Held-Out VAL DBN Calibration (Stage 3 vs V2.1, Gate I-D3) ===", flush=True)
        for rname in ("val_behavioral", "val_onpolicy", "val_pedestrian"):
            print(f"  -- Regime: {rname} --", flush=True)
            s3_m = s3_val_shared[rname]["neural_dbn_full"]
            print(
                f"    {'stage3_full':26s} | comb={s3_m['combined_nll']:.4f} "
                f"(A={s3_m['action_nll']:.4f}, T={s3_m['time_bin_nll']:.4f}, Y={s3_m['yield_nll']:.4f}) | "
                f"Brier={s3_m['yield_brier']:.4f} ECE={s3_m['yield_ece']:.4f} Prec={s3_m['precedence_acc']:.4f}",
                flush=True,
            )
            for arm_k, m in v21_val_shared[rname].items():
                print(
                    f"    {'v21_' + arm_k:26s} | comb={m['combined_nll']:.4f} "
                    f"(A={m['action_nll']:.4f}, T={m['time_bin_nll']:.4f}, Y={m['yield_nll']:.4f}) | "
                    f"Brier={m['yield_brier']:.4f} ECE={m['yield_ece']:.4f} Prec={m['precedence_acc']:.4f}",
                    flush=True,
                )
        if orig_val_compare:
            print(
                f"  -- Orig Stage 3 VAL: s3={orig_val_compare['stage3_full']['combined_nll']:.4f} "
                f"vs v21={orig_val_compare['v21_full']['combined_nll']:.4f} "
                f"(empty={orig_val_compare['v21_empty_edges']['combined_nll']:.4f})",
                flush=True,
            )
        print(f"DBN V2.1 saved: {ckpt_p} (SHA-256: {ckpt_sha})", flush=True)

    return model, meta


# =============================================================================
# Step 4C: Minimal-Objective Closed-Loop MAPPO Fine-Tune (Cars + 2-Lane + Peds)
# =============================================================================


@dataclass(frozen=True)
class PolicyEvalSpec:
    topology_name: str
    seed: int
    arrival_rate_veh_per_s: float
    ped_rate_per_junction_s: float = 0.0
    duration_s: float = 35.0
    max_time_s: float = 95.0


# Held-out VAL evaluation suites (strictly VAL_TOPOLOGIES, seeds 2000..2099!)
VAL_PHASE1_CARS_SUITE: tuple[PolicyEvalSpec, ...] = (
    PolicyEvalSpec("val_grid2x2_125", 2000, 0.55, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_grid2x2_125", 2001, 0.55, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_grid2x2_125", 2002, 0.85, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_grid2x2_125", 2003, 0.85, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_grid2x3_115", 2000, 0.60, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_grid2x3_115", 2001, 0.60, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_grid2x3_115", 2002, 0.90, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_grid2x3_115", 2003, 0.90, 0.0, 35.0, 95.0),
)

VAL_PHASE2_PEDS_SUITE: tuple[PolicyEvalSpec, ...] = (
    PolicyEvalSpec("val_grid2x2_125", 2000, 0.65, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x2_125", 2001, 0.65, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x2_125", 2002, 0.85, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x2_125", 2003, 0.85, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x3_115", 2000, 0.70, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x3_115", 2001, 0.70, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x3_115", 2002, 0.85, 0.15, 35.0, 100.0),
    PolicyEvalSpec("val_grid2x3_115", 2003, 0.85, 0.15, 35.0, 100.0),
)

VAL_MULTILANE_SUITE: tuple[PolicyEvalSpec, ...] = (
    PolicyEvalSpec("val_arterial_2lane_50", 2000, 1.00, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2001, 1.00, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2002, 1.00, 0.0, 35.0, 95.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2003, 1.00, 0.0, 35.0, 95.0),
)

VAL_FAST_PROBE_SUITE: tuple[PolicyEvalSpec, ...] = (
    PolicyEvalSpec("val_grid2x2_125", 2000, 0.65, 0.0, 30.0, 80.0),
    PolicyEvalSpec("val_grid2x3_115", 2003, 0.90, 0.0, 30.0, 80.0),
    PolicyEvalSpec("val_grid2x2_125", 2001, 0.75, 0.15, 30.0, 85.0),
    PolicyEvalSpec("val_grid2x3_115", 2002, 0.75, 0.15, 30.0, 85.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2000, 1.00, 0.0, 30.0, 80.0),
    PolicyEvalSpec("val_arterial_2lane_50", 2001, 0.90, 0.15, 30.0, 85.0),
)


@torch.no_grad()
def evaluate_v21_policy_suite(
    dbn_model: NeuralDBNUpdater,
    policy_model: DBNWeavingPolicy,
    specs: Sequence[PolicyEvalSpec],
    *,
    mode: CoordinatorMode = "meu",
    ablation: AblationMode = "none",
    ablation_seed: int = 42,
    meu_config: MEUConfig | None = None,
    device: torch.device = torch.device("cpu"),
    network_cache: dict[str, RoadNetwork] | None = None,
    return_trajectories: bool = False,
) -> tuple[dict[str, Any], list[tuple[RoadNetwork, list[tuple[float, dict[str, VehicleV2VState], dict[str, Any] | None, dict[str, float]]]]]]:
    """Evaluate coordinator strictly on held-out VAL episodes (cars-only, 2-lane, or pedestrians)."""
    dbn_model.eval()
    policy_model.eval()
    ep_rows: list[dict[str, Any]] = []
    trajs: list[tuple[RoadNetwork, list[tuple[float, dict[str, VehicleV2VState], dict[str, Any] | None, dict[str, float]]]]] = []
    all_mod_dists: list[float] = []
    t_step_total = 0.0
    n_steps_total = 0

    for sp in specs:
        net, _, ped_cohort, sim = make_v21_split_episode(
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

        ep_trace: list[tuple[float, dict[str, VehicleV2VState], dict[str, Any] | None, dict[str, float]]] = []
        while not sim.is_done and sim.t < sp.max_time_s - 1e-9:
            v2v = sim.get_v2v_states()
            ped_v2x = sim.get_pedestrian_v2x_states() if ped_cohort is not None else None
            t0 = time.perf_counter()
            cmds = coord.act_from_states(
                net,
                v2v,
                float(sim.t),
                pedestrian_v2x_states=ped_v2x if ped_v2x else None,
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
                "min_obb_clearance_m": min_clr if math.isfinite(min_clr) else None,
                "min_ped_clearance_m": min_pclr if math.isfinite(min_pclr) else None,
                "mean_delay_s": float(m["mean_delay_all_s"]),
                "p95_delay_s": float(m["p95_delay_all_s"]),
                "nonstop_rate": float(m["nonstop_rate"]),
                "completion_rate": float(m["completion_rate"]),
                "mean_ped_wait_s": float(m.get("ped_mean_wait_s", 0.0)),
                "ped_completion_rate": float(m.get("ped_completion_rate", 1.0)),
                "mean_upstream_mod_dist_m": coord.mean_upstream_mod_dist_m,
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

    finite_clrs = [r["min_obb_clearance_m"] for r in ep_rows if r["min_obb_clearance_m"] is not None]
    finite_pclrs = [r["min_ped_clearance_m"] for r in ep_rows if r["min_ped_clearance_m"] is not None]
    ped_wait_rows = [r["mean_ped_wait_s"] for r in ep_rows if r["ped_rate"] > 0.0]

    summary = {
        "mode": mode,
        "ablation": ablation,
        "n_episodes": len(ep_rows),
        "total_veh_collisions": int(sum(r["veh_collisions"] for r in ep_rows)),
        "total_ped_collisions": int(sum(r["ped_collisions"] for r in ep_rows)),
        "mean_veh_collisions": round(float(np.mean([r["veh_collisions"] for r in ep_rows])), 4),
        "mean_ped_collisions": round(float(np.mean([r["ped_collisions"] for r in ep_rows])), 4),
        "min_obb_clearance_m": round(float(min(finite_clrs)), 4) if finite_clrs else None,
        "min_ped_clearance_m": round(float(min(finite_pclrs)), 4) if finite_pclrs else None,
        "mean_delay_s": round(float(np.mean([r["mean_delay_s"] for r in ep_rows])), 4),
        "p95_delay_s": round(float(np.mean([r["p95_delay_s"] for r in ep_rows])), 4),
        "nonstop_rate": round(float(np.mean([r["nonstop_rate"] for r in ep_rows])), 4),
        "completion_rate": round(float(np.mean([r["completion_rate"] for r in ep_rows])), 4),
        "mean_ped_wait_s": round(float(np.mean(ped_wait_rows)), 4) if ped_wait_rows else 0.0,
        "mean_upstream_mod_dist_m": round(float(np.mean(all_mod_dists)) if all_mod_dists else 0.0, 2),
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
def compute_v21_action_l1_delta(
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
    """Compute matched-state counterfactual `action_L1_delta` (supporting pedestrians)."""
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
        for t_val, v2v, ped_v2x, ref_cmds in ep_trace:
            if not v2v:
                continue
            abl_cmds = coord.act_from_states(net, v2v, t_val, pedestrian_v2x_states=ped_v2x)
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


def _collect_v21_meu_warmstart_data(
    dbn_model: NeuralDBNUpdater,
    specs: Sequence[tuple[str, int, float, float]],  # (topo, seed, rate, ped_rate)
    *,
    duration_s: float = 28.0,
    max_time_s: float = 75.0,
    gamma: float = 0.985,
    reward_cfg: MinimalRewardConfig = MinimalRewardConfig(),
    network_cache: dict[str, RoadNetwork] | None = None,
) -> list[_WarmstartItem]:
    """Collect pure CS 238 DBN-MEU trajectories strictly on TRAIN topologies (cars + 2-lane + peds)."""
    dummy_pol = DBNWeavingPolicy()
    meu_cfg = MEUConfig(gamma_dev=0.0)
    items: list[_WarmstartItem] = []

    for topo_name, seed, rate, ped_rate in specs:
        net, _, ped_cohort, sim = make_v21_split_episode(
            topo_name,
            seed,
            "train",
            duration_s=duration_s,
            arrival_rate_veh_per_s=rate,
            ped_rate_per_junction_s=ped_rate,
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

        per_veh: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]]] = {}
        while not sim.is_done and sim.t < max_time_s - 1e-9:
            v2v = sim.get_v2v_states()
            if not v2v:
                sim.step({})
                continue
            ped_v2x = sim.get_pedestrian_v2x_states() if ped_cohort is not None else None
            bundle = coord.infer_contexts(
                net,
                v2v,
                float(sim.t),
                pedestrian_v2x_states=ped_v2x if ped_v2x else None,
            )
            cmds: dict[str, float] = {}
            step_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = {}

            for vid, ctx in bundle.contexts.items():
                st = ctx.state
                res = select_meu_action(ctx, net, 0.0, config=meu_cfg)
                a_star = max(float(st.a_min), min(float(st.a_max), float(res.a_star)))
                cmds[vid] = a_star
                u_t = float(accel_to_norm_action(a_star, st.a_min, st.a_max))
                has_active_parent = (ctx.parent_omegas.size > 0 and float(ctx.parent_omegas.max()) > 0.25)
                has_ped_parent = any(p.edge_type == EDGE_TYPE_PEDESTRIAN and p.omega > 0.25 for p in ctx.parents)
                if has_ped_parent and a_star < -0.15:
                    w = 3.5
                elif has_ped_parent:
                    w = 2.0
                elif has_active_parent and a_star < -0.15:
                    w = 2.5
                elif has_active_parent:
                    w = 1.5
                else:
                    w = 1.0
                step_data[vid] = (ctx.ego_feat.copy(), ctx.parent_feats.copy(), ctx.parent_omegas.copy(), u_t, w)

            prev_ped_cols = len(sim.ped_collision_events)
            step_res = sim.step(cmds)
            collided = (
                {ev.veh_i for ev in step_res.step_collisions}
                | {ev.veh_j for ev in step_res.step_collisions}
                | {pe.veh_id for pe in sim.ped_collision_events[prev_ped_cols:]}
            )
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


@torch.no_grad()
def _collect_v21_mappo_rollout(
    dbn_model: NeuralDBNUpdater,
    policy: DBNWeavingPolicy,
    topology_name: str,
    seed: int,
    arrival_rate: float,
    ped_rate: float,
    *,
    duration_s: float = 26.0,
    max_time_s: float = 70.0,
    gamma: float = 0.985,
    gae_lambda: float = 0.95,
    reward_cfg: MinimalRewardConfig = MinimalRewardConfig(),
    device: torch.device = torch.device("cpu"),
    network_cache: dict[str, RoadNetwork] | None = None,
) -> tuple[list[_StoredSample], dict[str, Any]]:
    """Run one closed-loop `mode='pure'` rollout (ZERO runtime MEU shield!) on TRAIN split."""
    net, _, ped_cohort, sim = make_v21_split_episode(
        topology_name,
        seed,
        "train",
        duration_s=duration_s,
        arrival_rate_veh_per_s=arrival_rate,
        ped_rate_per_junction_s=ped_rate,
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
        ped_v2x = sim.get_pedestrian_v2x_states() if ped_cohort is not None else None
        bundle = coord.infer_contexts(
            net,
            v2v,
            float(sim.t),
            pedestrian_v2x_states=ped_v2x if ped_v2x else None,
        )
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

        prev_ped_cols = len(sim.ped_collision_events)
        step_res = sim.step(cmds)
        collided = (
            {ev.veh_i for ev in step_res.step_collisions}
            | {ev.veh_j for ev in step_res.step_collisions}
            | {pe.veh_id for pe in sim.ped_collision_events[prev_ped_cols:]}
        )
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


def _v21_val_selection_score(summary: Mapping[str, Any]) -> float:
    """Strictly minimal VAL selection score (zero collisions + low delay + high nonstop)."""
    return (
        -25.0 * float(summary["mean_veh_collisions"])
        - 35.0 * float(summary["mean_ped_collisions"])
        - float(summary["mean_delay_s"])
        + 2.0 * float(summary["nonstop_rate"])
        - 0.15 * float(summary["mean_ped_wait_s"])
    )


def train_policy_v21(
    *,
    v21_dbn_checkpoint: str | Path = "outputs/nextgen/models/dbn_updater_v21.pt",
    v21_dbn_meta: str | Path = "outputs/nextgen/models/dbn_updater_v21_meta.json",
    init_policy_checkpoint: str | Path = "outputs/nextgen/models/weaving_policy_stage4.pt",
    init_policy_meta: str | Path = "outputs/nextgen/models/weaving_policy_stage4_meta.json",
    stage3_dbn_checkpoint: str | Path = "outputs/nextgen/models/dbn_updater_stage3.pt",
    stage3_dbn_meta: str | Path = "outputs/nextgen/models/dbn_updater_stage3_meta.json",
    output_policy_checkpoint: str | Path = "outputs/nextgen/models/weaving_policy_v21.pt",
    output_policy_meta: str | Path = "outputs/nextgen/models/weaving_policy_v21_meta.json",
    warmstart_epochs: int = 14,
    mappo_iters: int = 12,
    episodes_per_iter: int = 4,
    ppo_epochs: int = 4,
    lr_mappo: float = 2.2e-4,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Fine-tune compact 62K `DBNWeavingPolicy` via minimal-objective MAPPO on V2.1 TRAIN split."""
    assert_split_disjoint()
    torch.set_num_threads(4)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    device = torch.device("cpu")
    t_all0 = time.perf_counter()

    # 1. Load & SHA-256-verify frozen V2.1 DBN, Stage 3 DBN, and Stage 4 Policy
    v21_dbn_p = resolve_artifact_path(v21_dbn_checkpoint)
    v21_dbn_m_p = resolve_artifact_path(v21_dbn_meta)
    dbn_v21, _ = load_trained_dbn(v21_dbn_p, v21_dbn_m_p, verify_sha256=True, device=device)
    dbn_v21_sha = file_sha256(v21_dbn_p)

    s3_dbn_p = resolve_artifact_path(stage3_dbn_checkpoint)
    s3_dbn_m_p = resolve_artifact_path(stage3_dbn_meta)
    dbn_s3, _ = load_trained_dbn(s3_dbn_p, s3_dbn_m_p, verify_sha256=True, device=device)

    s4_pol_p = resolve_artifact_path(init_policy_checkpoint)
    s4_pol_m_p = resolve_artifact_path(init_policy_meta)
    pol_s4, _ = load_trained_policy(s4_pol_p, s4_pol_m_p, verify_sha256=True, device=device)
    s4_pol_sha = file_sha256(s4_pol_p)

    # Initialize policy strictly from Stage 4 weights (exact 61,988-param architecture)
    policy = DBNWeavingPolicy(
        ego_dim=pol_s4.ego_dim,
        parent_dim=pol_s4.parent_dim,
        d_ego=pol_s4.d_ego,
        d_msg=pol_s4.d_msg,
        d_max=pol_s4.d_max,
        d_hidden=pol_s4.d_hidden,
    ).to(device)
    policy.load_state_dict({k: v.detach().cpu().clone() for k, v in pol_s4.state_dict().items()})
    assert policy.num_parameters == pol_s4.num_parameters

    net_cache: dict[str, RoadNetwork] = {}
    if verbose:
        print(
            f"Loaded V2.1 DBN ({dbn_v21.num_parameters} params, SHA={dbn_v21_sha[:12]}) & "
            f"Stage 4 Policy ({policy.num_parameters} params, SHA={s4_pol_sha[:12]})",
            flush=True,
        )

    # Probe Stage 4 policy + V2.1 DBN baseline BEFORE fine-tuning
    probe_s4, _ = evaluate_v21_policy_suite(
        dbn_v21, policy, VAL_FAST_PROBE_SUITE, mode="pure", device=device, network_cache=net_cache
    )
    best_score = _v21_val_selection_score(probe_s4)
    best_pol_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    best_stage = "init_stage4"
    if verbose:
        print(
            f"[VAL Probe @ init_stage4] pure: v_cols={probe_s4['total_veh_collisions']} "
            f"p_cols={probe_s4['total_ped_collisions']} delay={probe_s4['mean_delay_s']:.2f}s "
            f"nonstop={probe_s4['nonstop_rate']:.3f} ped_w={probe_s4['mean_ped_wait_s']:.2f}s sc={best_score:.3f}",
            flush=True,
        )

    # 2. Brief on-policy DBN-MEU warmstart on all 5 TRAIN topologies (cars + 2-lane + short-block + pedestrians)
    warmstart_specs = [
        ("train_grid1x1", 1500, 0.65, 0.16),
        ("train_grid2x2", 1501, 0.70, 0.0),
        ("train_grid2x2", 1502, 0.75, 0.16),
        ("train_grid2x3_asym", 1503, 0.85, 0.0),
        ("train_grid2x3_asym", 1504, 0.75, 0.15),
        ("train_arterial_2lane", 1505, 0.95, 0.0),
        ("train_arterial_2lane", 1506, 0.90, 0.16),
        ("train_arterial_2lane", 1507, 1.10, 0.0),
        ("train_grid2x2_short", 1508, 0.75, 0.0),
        ("train_grid2x2_short", 1509, 0.70, 0.16),
    ]
    t_ws0 = time.perf_counter()
    ws_items = _collect_v21_meu_warmstart_data(
        dbn_v21, warmstart_specs, duration_s=28.0, max_time_s=75.0, network_cache=net_cache
    )
    ws_stats = _run_warmstart(
        policy, ws_items, epochs=warmstart_epochs, batch_size=256, lr=1.4e-3, seed=seed, device=device, verbose=verbose
    )
    ws_stats["wall_s"] = round(time.perf_counter() - t_ws0, 2)

    # Set clean exploration std before pure closed-loop MAPPO
    with torch.no_grad():
        policy.log_std.fill_(-1.45)

    probe_ws, _ = evaluate_v21_policy_suite(
        dbn_v21, policy, VAL_FAST_PROBE_SUITE, mode="pure", device=device, network_cache=net_cache
    )
    sc_ws = _v21_val_selection_score(probe_ws)
    if sc_ws > best_score:
        best_score = sc_ws
        best_pol_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
        best_stage = "warmstart"
    if verbose:
        print(
            f"[VAL Probe @ warmstart] pure: v_cols={probe_ws['total_veh_collisions']} "
            f"p_cols={probe_ws['total_ped_collisions']} delay={probe_ws['mean_delay_s']:.2f}s "
            f"nonstop={probe_ws['nonstop_rate']:.3f} ped_w={probe_ws['mean_ped_wait_s']:.2f}s sc={sc_ws:.3f}",
            flush=True,
        )

    # 3. Pure closed-loop minimal-objective MAPPO (ZERO runtime MEU shield!)
    opt = torch.optim.AdamW(policy.parameters(), lr=float(lr_mappo), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(mappo_iters)), eta_min=5e-5)
    rng = np.random.default_rng(int(seed) + 210)
    train_topo_names = [spec.name for spec in TRAIN_TOPOLOGIES]
    reward_cfg = MinimalRewardConfig(collision_penalty=40.0, effort_weight=0.002)
    mappo_history: list[dict[str, Any]] = []

    for it in range(1, int(mappo_iters) + 1):
        t_it0 = time.perf_counter()
        iter_samples: list[_StoredSample] = []
        tr_vcols = 0
        tr_pcols = 0
        tr_delays: list[float] = []
        tr_nonstops: list[float] = []

        for ep_k in range(int(episodes_per_iter)):
            topo_name = train_topo_names[(it * int(episodes_per_iter) + ep_k) % len(train_topo_names)]
            ep_seed = int(rng.integers(1550, 1995))
            if topo_name == "train_arterial_2lane":
                rate = float(rng.uniform(0.75, 1.10))
            elif topo_name == "train_grid1x1":
                rate = float(rng.uniform(0.45, 0.70))
            else:
                rate = float(rng.uniform(0.55, 0.92))
            # ~50% of MAPPO rollouts include realistic crosswalk pedestrians
            ped_rate = float(rng.uniform(0.14, 0.18)) if ((it + ep_k) % 2 == 0) else 0.0

            samples_ep, m_ep = _collect_v21_mappo_rollout(
                dbn_v21,
                policy,
                topo_name,
                ep_seed,
                rate,
                ped_rate,
                duration_s=25.0,
                max_time_s=68.0,
                reward_cfg=reward_cfg,
                device=device,
                network_cache=net_cache,
            )
            iter_samples.extend(samples_ep)
            tr_vcols += int(m_ep["collision_pairs"])
            tr_pcols += int(m_ep.get("ped_collision_pairs", 0))
            tr_delays.append(float(m_ep["mean_delay_all_s"]))
            tr_nonstops.append(float(m_ep["nonstop_rate"]))

        upd = _ppo_update(
            policy,
            opt,
            iter_samples,
            ppo_epochs=ppo_epochs,
            batch_size=256,
            clip_eps=0.15,
            ent_coef=0.0008,
            target_kl=0.02,
            rng=rng,
            device=device,
        )
        sched.step()
        it_dt = time.perf_counter() - t_it0

        row: dict[str, Any] = {
            "iter": it,
            "n_samples": len(iter_samples),
            "train_veh_cols": tr_vcols,
            "train_ped_cols": tr_pcols,
            "train_delay_s": round(float(np.mean(tr_delays)), 3),
            "train_nonstop": round(float(np.mean(tr_nonstops)), 3),
            "log_std": round(float(policy.log_std.detach().item()), 3),
            "iter_s": round(it_dt, 2),
            **upd,
        }

        if it % 2 == 0 or it == int(mappo_iters):
            val_p, _ = evaluate_v21_policy_suite(
                dbn_v21, policy, VAL_FAST_PROBE_SUITE, mode="pure", device=device, network_cache=net_cache
            )
            sc = _v21_val_selection_score(val_p)
            row["val_pure_veh_cols"] = val_p["total_veh_collisions"]
            row["val_pure_ped_cols"] = val_p["total_ped_collisions"]
            row["val_pure_delay_s"] = val_p["mean_delay_s"]
            row["val_pure_nonstop"] = val_p["nonstop_rate"]
            row["val_pure_ped_wait_s"] = val_p["mean_ped_wait_s"]
            row["val_score"] = round(sc, 4)
            if sc > best_score:
                best_score = sc
                best_pol_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                best_stage = f"mappo_iter_{it}"

        mappo_history.append(row)
        if verbose:
            val_str = (
                f" | VAL pure: v/p_cols={row['val_pure_veh_cols']}/{row['val_pure_ped_cols']} "
                f"del={row['val_pure_delay_s']:.2f}s ns={row['val_pure_nonstop']:.3f} sc={row['val_score']:.2f}"
                if "val_score" in row
                else ""
            )
            print(
                f"[MAPPO V2.1 {it:02d}/{mappo_iters:02d}] n={len(iter_samples):5d} tr_cols={tr_vcols:2d}/{tr_pcols:2d} "
                f"tr_del={row['train_delay_s']:.2f}s kl={upd['kl']:.4f} std={math.exp(row['log_std']):.2f}{val_str} ({it_dt:.1f}s)",
                flush=True,
            )

    # Restore best VAL-selected checkpoint & save weights_only=True
    policy.load_state_dict(best_pol_state)
    policy.eval()

    pol_ckpt_p = Path(output_policy_checkpoint)
    pol_ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_pol_state, pol_ckpt_p)
    pol_sha = file_sha256(pol_ckpt_p)

    # 4. Complete Head-to-Head Held-Out VAL Evaluation (Stage 3/4 vs V2.1 across ALL suites + I-D2 ablations)
    meu_cfg = MEUConfig(lambda_coll=100.0, gamma_dev=0.08)
    if verbose:
        print("\n=== Running Full Held-Out VAL Head-to-Head Comparison (Stage 3/4 vs V2.1) ===", flush=True)

    suites = {
        "val_phase1_cars": VAL_PHASE1_CARS_SUITE,
        "val_phase2_peds": VAL_PHASE2_PEDS_SUITE,
        "val_multilane_arterial": VAL_MULTILANE_SUITE,
    }
    comparison: dict[str, dict[str, Any]] = {}
    v21_pure_trajs_p1 = []
    v21_meu_trajs_p1 = []

    for s_name, s_specs in suites.items():
        comparison[s_name] = {}
        for tag, d_m, p_m in (("stage34", dbn_s3, pol_s4), ("v21", dbn_v21, policy)):
            for m_mode in ("pure", "meu"):
                ret_t = (s_name == "val_phase1_cars" and tag == "v21")
                res, tr = evaluate_v21_policy_suite(
                    d_m,
                    p_m,
                    s_specs,
                    mode=m_mode,
                    ablation="none",
                    meu_config=meu_cfg,
                    device=device,
                    network_cache=net_cache,
                    return_trajectories=ret_t,
                )
                comparison[s_name][f"{tag}_{m_mode}"] = res
                if ret_t and m_mode == "pure":
                    v21_pure_trajs_p1 = tr
                elif ret_t and m_mode == "meu":
                    v21_meu_trajs_p1 = tr

    # Full Gate I-D2 Causal Ablation Check on VAL Phase 1 Cars-Only (matched-state action_L1_delta > 0.1)
    ablation_check: dict[str, Any] = {
        "v21_pure_none": {**comparison["val_phase1_cars"]["v21_pure"], "action_L1_delta": 0.0, "action_L1_delta_interact": 0.0},
        "v21_meu_none": {**comparison["val_phase1_cars"]["v21_meu"], "action_L1_delta": 0.0, "action_L1_delta_interact": 0.0},
    }
    for abl in ("empty_edges", "uniform_cpd", "shuffled_parents"):
        mp, _ = evaluate_v21_policy_suite(
            dbn_v21, policy, VAL_PHASE1_CARS_SUITE, mode="pure", ablation=abl, ablation_seed=42, device=device, network_cache=net_cache
        )
        dp = compute_v21_action_l1_delta(
            dbn_v21, policy, v21_pure_trajs_p1, mode="pure", ablation=abl, ablation_seed=42, device=device
        )
        ablation_check[f"v21_pure_{abl}"] = {**mp, **dp}

        mm, _ = evaluate_v21_policy_suite(
            dbn_v21, policy, VAL_PHASE1_CARS_SUITE, mode="meu", ablation=abl, ablation_seed=42, meu_config=meu_cfg, device=device, network_cache=net_cache
        )
        dm = compute_v21_action_l1_delta(
            dbn_v21, policy, v21_meu_trajs_p1, mode="meu", ablation=abl, ablation_seed=42, meu_config=meu_cfg, device=device
        )
        ablation_check[f"v21_meu_{abl}"] = {**mm, **dm}

    total_wall_s = time.perf_counter() - t_all0
    meta_out = {
        "version": "v2.1",
        "checkpoint_path": str(pol_ckpt_p),
        "checkpoint_sha256": pol_sha,
        "dbn_checkpoint_path": str(v21_dbn_p),
        "dbn_checkpoint_sha256": dbn_v21_sha,
        "init_stage4_policy_sha256": s4_pol_sha,
        "selected_stage": best_stage,
        "policy_config": policy.config_dict(),
        "meu_config": {
            "lambda_coll": meu_cfg.lambda_coll,
            "gamma_dev": meu_cfg.gamma_dev,
            "effort_weight": meu_cfg.effort_weight,
            "j_max_mps3": meu_cfg.j_max_mps3,
        },
        "train_config": {
            "seed": int(seed),
            "warmstart_epochs": int(warmstart_epochs),
            "mappo_iters": int(mappo_iters),
            "episodes_per_iter": int(episodes_per_iter),
            "ppo_epochs": int(ppo_epochs),
            "lr_mappo": float(lr_mappo),
            "train_topologies": [s.name for s in TRAIN_TOPOLOGIES],
            "val_topologies": [s.name for s in VAL_TOPOLOGIES],
            "total_wall_time_s": round(float(total_wall_s), 2),
        },
        "warmstart_stats": ws_stats,
        "mappo_history": mappo_history,
        "val_comparison": comparison,
        "val_ablation_check": ablation_check,
    }

    pol_meta_p = Path(output_policy_meta)
    pol_meta_p.parent.mkdir(parents=True, exist_ok=True)
    pol_meta_p.write_text(json.dumps(meta_out, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")

    if verbose:
        for s_name, arms in comparison.items():
            print(f"\n  -- {s_name} --", flush=True)
            for k, a in arms.items():
                print(
                    f"    {k:16s} | v/p_cols={a['total_veh_collisions']:2d}/{a['total_ped_collisions']:2d} "
                    f"clr={a['min_obb_clearance_m']}m delay={a['mean_delay_s']:5.2f}s p95={a['p95_delay_s']:5.2f}s "
                    f"ns={a['nonstop_rate']:.3f} comp={a['completion_rate']:.3f} ped_w={a['mean_ped_wait_s']:.2f}s "
                    f"mod_d={a['mean_upstream_mod_dist_m']:4.1f}m",
                    flush=True,
                )
        print("\n  -- Gate I-D2 Causal Ablations on VAL Phase 1 --", flush=True)
        for k, a in ablation_check.items():
            print(
                f"    {k:24s} | cols={a['total_veh_collisions']:3d} delay={a['mean_delay_s']:5.2f}s "
                f"ns={a['nonstop_rate']:.3f} L1_d={a['action_L1_delta']:.3f} ({a['action_L1_delta_interact']:.3f})",
                flush=True,
            )
        print(f"Policy V2.1 saved: {pol_ckpt_p} (SHA-256: {pol_sha})", flush=True)
        print(f"Step 4C total wall time: {total_wall_s:.1f}s", flush=True)

    return meta_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V2.1-B dataset expansion, DBN DAgger refit, and MAPPO fine-tune.")
    parser.add_argument("--dataset-dir", type=str, default="outputs/nextgen/datasets_v21")
    parser.add_argument("--dbn-ckpt", type=str, default="outputs/nextgen/models/dbn_updater_v21.pt")
    parser.add_argument("--dbn-meta", type=str, default="outputs/nextgen/models/dbn_updater_v21_meta.json")
    parser.add_argument("--pol-ckpt", type=str, default="outputs/nextgen/models/weaving_policy_v21.pt")
    parser.add_argument("--pol-meta", type=str, default="outputs/nextgen/models/weaving_policy_v21_meta.json")
    parser.add_argument("--reuse-dataset", action="store_true")
    parser.add_argument("--skip-dbn", action="store_true")
    parser.add_argument("--skip-policy", action="store_true")
    parser.add_argument("--dbn-epochs", type=int, default=10)
    parser.add_argument("--dbn-lr", type=float, default=9e-4)
    parser.add_argument("--warmstart-epochs", type=int, default=14)
    parser.add_argument("--mappo-iters", type=int, default=12)
    parser.add_argument("--episodes-per-iter", type=int, default=4)
    parser.add_argument("--mappo-lr", type=float, default=2.2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(4)
    t_pipe0 = time.perf_counter()

    ds_dir = Path(args.dataset_dir)
    man_p = ds_dir / "manifest.json"
    if args.reuse_dataset and man_p.exists():
        ds_groups, _, manifest_sha = load_v21_datasets(ds_dir)
        print(f"[Dataset V2.1] Reused existing verified dataset at {ds_dir} (SHA={manifest_sha[:16]}...)", flush=True)
    else:
        generate_v21_datasets(output_dir=ds_dir, verbose=True)
        ds_groups, _, manifest_sha = load_v21_datasets(ds_dir)

    val_regimes = {
        "val_behavioral": ds_groups["val_behavioral"],
        "val_onpolicy": ds_groups["val_onpolicy"],
        "val_pedestrian": ds_groups["val_pedestrian"],
    }

    if not args.skip_dbn:
        refit_dbn_v21(
            ds_groups["train"],
            val_regimes,
            output_checkpoint=args.dbn_ckpt,
            output_meta=args.dbn_meta,
            epochs=args.dbn_epochs,
            lr=args.dbn_lr,
            seed=args.seed,
            dataset_manifest_sha256=manifest_sha,
            verbose=True,
        )

    if not args.skip_policy:
        train_policy_v21(
            v21_dbn_checkpoint=args.dbn_ckpt,
            v21_dbn_meta=args.dbn_meta,
            output_policy_checkpoint=args.pol_ckpt,
            output_policy_meta=args.pol_meta,
            warmstart_epochs=args.warmstart_epochs,
            mappo_iters=args.mappo_iters,
            episodes_per_iter=args.episodes_per_iter,
            lr_mappo=args.mappo_lr,
            seed=args.seed,
            verbose=True,
        )

    print(f"\n=== V2.1-B Pipeline Complete in {time.perf_counter() - t_pipe0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()


__all__ = [
    "EpisodePlanItem",
    "PolicyEvalSpec",
    "V21_TRAIN_PLAN",
    "V21_VAL_PLAN",
    "VAL_FAST_PROBE_SUITE",
    "VAL_MULTILANE_SUITE",
    "VAL_PHASE1_CARS_SUITE",
    "VAL_PHASE2_PEDS_SUITE",
    "compute_v21_action_l1_delta",
    "evaluate_dbn_all_regimes",
    "evaluate_dbn_per_junction",
    "evaluate_v21_policy_suite",
    "generate_v21_datasets",
    "load_v21_datasets",
    "make_v21_split_episode",
    "refit_dbn_v21",
    "train_policy_v21",
]
