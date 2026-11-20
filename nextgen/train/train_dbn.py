"""Causal truncated-BPTT trainer & proper-scoring evaluator for `NeuralDBNUpdater`.

Trains the explicit CS 238 Neural DBN Updater strictly on the `TRAIN` topology/seed split
using proper scoring rules:
- Cross-entropy NLL on action posterior `b(A_i^t)` vs `y_action`
- Cross-entropy NLL on time-shift posterior `b(T_i^t)` vs `y_time_bin`
- Binary cross-entropy on Generalized Noisy-OR yield posterior `P(Y_i^t)` vs `y_yield`
- Pairwise precedence BCE on `(pi_j - pi_i)` and active conflict edge `omega_{j->i}` vs `y_precedence`
- Light temporal smoothness penalty on Markov edge probabilities

Evaluates on held-out `VAL` topologies/seeds and compares directly against:
1. `UnlearnedPriorDBN` (unlearned kinematic/uniform prior baseline), and
2. `NeuralDBNUpdater(..., ablation="empty_edges")` (`E_t = empty`),
plus `"uniform_cpd"` and `"shuffled_parents"` ablations (Auditor Gate I-D3).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from nextgen.data.dataset import (
    EpisodeRecord,
    JunctionStepSample,
    file_sha256,
    generate_train_val_datasets,
    load_episode_dataset,
)
from nextgen.data.splits import assert_split_disjoint
from nextgen.dbn.cpd import (
    AblationMode,
    DBNBeliefCache,
    IntersectionDBNPosteriors,
    IntersectionDBNState,
)
from nextgen.dbn.graph import EDGE_TYPE_CONFLICT
from nextgen.dbn.neural_updater import NeuralDBNUpdater, UnlearnedPriorDBN


# =============================================================================
# Proper Scoring & Calibration Metrics (NLL, Brier, ECE, Precedence)
# =============================================================================


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) over equal-width probability bins in `[0, 1]`."""
    if probs.size == 0:
        return 0.0
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n = float(p.size)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


# =============================================================================
# Proper Scoring Loss per Junction Timestep
# =============================================================================


@dataclass(frozen=True)
class LossWeights:
    action_nll: float = 1.0
    time_bin_nll: float = 1.35
    yield_bce: float = 1.6
    precedence_bce: float = 0.85
    prec_logit_scale: float = 5.0
    priority_res_l2: float = 0.08
    edge_active_bce: float = 0.15
    edge_smooth_l2: float = 0.05


def compute_junction_step_loss(
    state: IntersectionDBNState,
    post: IntersectionDBNPosteriors,
    sample: JunctionStepSample,
    *,
    weights: LossWeights = LossWeights(),
    eps: float = 1e-6,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Compute proper scoring rule loss for one junction timestep."""
    device = post.b_A.device
    cand = sample.cand
    terms: list[torch.Tensor] = []
    scalars: dict[str, float] = {}

    # 1. Action posterior cross-entropy NLL
    if sample.y_action_mask.any():
        m_a = torch.as_tensor(sample.y_action_mask, dtype=torch.bool, device=device)
        y_a = torch.as_tensor(sample.y_action, dtype=torch.long, device=device)
        loss_a = F.nll_loss(torch.log(post.b_A[m_a].clamp_min(eps)), y_a[m_a])
        terms.append(weights.action_nll * loss_a)
        scalars["action_nll"] = float(loss_a.detach().item())

    # 2. Arrival-time-shift bin cross-entropy NLL
    if sample.y_time_mask.any():
        m_t = torch.as_tensor(sample.y_time_mask, dtype=torch.bool, device=device)
        y_t = torch.as_tensor(sample.y_time_bin, dtype=torch.long, device=device)
        loss_t = F.nll_loss(torch.log(post.b_T[m_t].clamp_min(eps)), y_t[m_t])
        terms.append(weights.time_bin_nll * loss_t)
        scalars["time_bin_nll"] = float(loss_t.detach().item())

    # 3. Generalized Noisy-OR yield posterior BCE
    if sample.y_yield_mask.any():
        m_y = torch.as_tensor(sample.y_yield_mask, dtype=torch.bool, device=device)
        y_y = torch.as_tensor(sample.y_yield, dtype=post.p_yield.dtype, device=device)
        loss_y = F.binary_cross_entropy(post.p_yield[m_y].clamp(eps, 1.0 - eps), y_y[m_y])
        terms.append(weights.yield_bce * loss_y)
        scalars["yield_bce"] = float(loss_y.detach().item())

    # 4. Pairwise conflict precedence BCE on temperature-scaled (pi_u - pi_v) + residual L2 (M3-1)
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

    # 5. Active causal conflict/follow edge BCE
    if cand.num_pairs > 0 and sample.y_edge_interact_mask.any():
        m_e = torch.as_tensor(sample.y_edge_interact_mask, dtype=torch.bool, device=device)
        y_inter = torch.as_tensor(sample.y_edge_interact, dtype=state.edge_probs.dtype, device=device)
        flipped = torch.as_tensor(state.graph.pair_flipped, dtype=torch.bool, device=device)
        is_conf = torch.as_tensor(cand.pair_edge_type == EDGE_TYPE_CONFLICT, dtype=torch.bool, device=device)
        y_u_first = torch.as_tensor(sample.y_prec_u_before_v > 0.5, dtype=torch.bool, device=device)
        # Edge is correctly oriented iff non-conflict OR (u first and not flipped) OR (v first and flipped)
        dir_ok = (~is_conf) | (y_u_first ^ flipped)
        y_edge_active = y_inter * dir_ok.to(dtype=y_inter.dtype)
        loss_e = F.binary_cross_entropy(state.edge_probs[m_e].clamp(eps, 1.0 - eps), y_edge_active[m_e])
        terms.append(weights.edge_active_bce * loss_e)
        scalars["edge_active_bce"] = float(loss_e.detach().item())

    # 6. Light temporal edge smoothness penalty
    if state.edge_probs.numel() > 0:
        has_prev = state.prev_edge_probs > 1e-6
        if bool(has_prev.any()):
            loss_sm = ((state.edge_probs[has_prev] - state.prev_edge_probs[has_prev]) ** 2).mean()
            terms.append(weights.edge_smooth_l2 * loss_sm)
            scalars["edge_smooth_l2"] = float(loss_sm.detach().item())

    if not terms:
        return None, scalars
    total = sum(terms[1:], terms[0])
    return total, scalars


# =============================================================================
# Strictly Causal Held-Out Evaluation Engine
# =============================================================================


@torch.no_grad()
def evaluate_dbn_model(
    model: NeuralDBNUpdater | UnlearnedPriorDBN,
    episodes: Sequence[EpisodeRecord],
    *,
    ablation: AblationMode = "none",
    ablation_seed: int = 0,
    verify_dag: bool = False,
) -> dict[str, float]:
    """Evaluate `NeuralDBNUpdater` or `UnlearnedPriorDBN` chronologically over episodes."""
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
        cache = DBNBeliefCache()
        for step_samples in ep.timesteps:
            active_ids: set[str] = set()
            for sample in step_samples:
                active_ids.update(sample.cand.node_ids)
                t0 = time.perf_counter()
                state, post = model.forward_junction(
                    sample.cand,
                    cache,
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

                # Posterior entropies
                ent_a = -(b_a * np.log(np.clip(b_a, eps, 1.0))).sum(axis=-1)
                ent_t = -(b_t * np.log(np.clip(b_t, eps, 1.0))).sum(axis=-1)
                ent_a_sum += float(ent_a.sum())
                ent_t_sum += float(ent_t.sum())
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

            cache.prune(active_ids)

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
        yield_nll = 0.0
        yield_brier = 0.0
        yield_ece = 0.0
        yield_acc = 0.0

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


# =============================================================================
# Causal Truncated BPTT Trainer
# =============================================================================


def train_dbn(
    train_episodes: Sequence[EpisodeRecord],
    val_episodes: Sequence[EpisodeRecord],
    *,
    checkpoint_path: str | Path = "outputs/nextgen/models/dbn_updater_stage3.pt",
    meta_path: str | Path = "outputs/nextgen/models/dbn_updater_stage3_meta.json",
    epochs: int = 11,
    tbptt_steps: int = 24,
    lr: float = 2.2e-3,
    weight_decay: float = 3e-4,
    grad_clip: float = 2.0,
    seed: int = 42,
    d_model: int = 64,
    n_heads: int = 4,
    pair_hidden: int = 48,
    priority_residual_bound: float = 0.85,
    dataset_manifest_sha256: str = "",
    verbose: bool = True,
) -> dict[str, Any]:
    """Train `NeuralDBNUpdater` with causal truncated BPTT and save verified checkpoint + metrics."""
    assert_split_disjoint()
    torch.set_num_threads(4)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    # Guard against accidental split contamination
    for ep in train_episodes:
        if ep.split != "train":
            raise ValueError(f"I-R2 violation: non-train episode ({ep.split}, {ep.topology_name}) passed to train_dbn!")
    for ep in val_episodes:
        if ep.split != "val":
            raise ValueError(f"I-R2 violation: non-val episode ({ep.split}, {ep.topology_name}) passed to val eval!")

    model = NeuralDBNUpdater(
        d_model=d_model,
        n_heads=n_heads,
        pair_hidden=pair_hidden,
        priority_residual_bound=priority_residual_bound,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)), eta_min=1e-4)
    loss_weights = LossWeights()

    rng = np.random.default_rng(int(seed))
    best_val_nll = float("inf")
    best_state_dict: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, int(epochs) + 1):
        model.train()
        ep_order = rng.permutation(len(train_episodes)).tolist()
        ep_loss_sum = 0.0
        ep_step_count = 0
        t_ep0 = time.perf_counter()

        for ep_idx in ep_order:
            ep = train_episodes[ep_idx]
            cache = DBNBeliefCache()
            optimizer.zero_grad(set_to_none=True)
            chunk_losses: list[torch.Tensor] = []
            steps_in_chunk = 0

            for step_samples in ep.timesteps:
                active_ids: set[str] = set()
                for sample in step_samples:
                    active_ids.update(sample.cand.node_ids)
                    state, post = model.forward_junction(
                        sample.cand,
                        cache,
                        timestamp=sample.timestamp,
                        ablation="none",
                        update_cache=True,
                    )
                    loss_s, _ = compute_junction_step_loss(state, post, sample, weights=loss_weights)
                    if loss_s is not None:
                        chunk_losses.append(loss_s)
                        ep_loss_sum += float(loss_s.detach().item())
                        ep_step_count += 1

                cache.prune(active_ids)
                steps_in_chunk += 1

                if steps_in_chunk >= int(tbptt_steps):
                    if chunk_losses:
                        batch_loss = torch.stack(chunk_losses).mean()
                        batch_loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        chunk_losses.clear()
                    cache.detach()
                    steps_in_chunk = 0

            if chunk_losses:
                batch_loss = torch.stack(chunk_losses).mean()
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            cache.detach()

        scheduler.step()
        train_loss = ep_loss_sum / max(1, ep_step_count)
        val_metrics = evaluate_dbn_model(model, val_episodes, ablation="none")
        val_nll = val_metrics["combined_nll"]

        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ep_dt = time.perf_counter() - t_ep0
        row = {
            "epoch": epoch,
            "lr": round(float(scheduler.get_last_lr()[0]), 6),
            "train_loss": round(float(train_loss), 5),
            "val_combined_nll": val_metrics["combined_nll"],
            "val_action_nll": val_metrics["action_nll"],
            "val_time_bin_nll": val_metrics["time_bin_nll"],
            "val_yield_nll": val_metrics["yield_nll"],
            "val_yield_brier": val_metrics["yield_brier"],
            "val_yield_ece": val_metrics["yield_ece"],
            "val_precedence_acc": val_metrics["precedence_acc"],
            "epoch_s": round(float(ep_dt), 2),
        }
        history.append(row)
        if verbose:
            print(
                f"[Epoch {epoch:02d}/{epochs:02d}] train={train_loss:.4f} | "
                f"val_NLL={val_metrics['combined_nll']:.4f} "
                f"(A={val_metrics['action_nll']:.4f}, T={val_metrics['time_bin_nll']:.4f}, Y={val_metrics['yield_nll']:.4f}) | "
                f"Brier={val_metrics['yield_brier']:.4f} ECE={val_metrics['yield_ece']:.4f} "
                f"Prec={val_metrics['precedence_acc']:.4f} ({ep_dt:.1f}s)",
                flush=True,
            )

    assert best_state_dict is not None
    model.load_state_dict(best_state_dict)

    # Save weights-only state_dict checkpoint + compute SHA-256
    ckpt_p = Path(checkpoint_path)
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state_dict, ckpt_p)
    ckpt_sha = file_sha256(ckpt_p)

    # Full held-out VAL comparison across all 5 arms (Gate I-D3)
    unlearned = UnlearnedPriorDBN()
    val_comparison = {
        "neural_dbn_full": evaluate_dbn_model(model, val_episodes, ablation="none", verify_dag=True),
        "neural_dbn_empty_edges": evaluate_dbn_model(model, val_episodes, ablation="empty_edges"),
        "neural_dbn_uniform_cpd": evaluate_dbn_model(model, val_episodes, ablation="uniform_cpd"),
        "neural_dbn_shuffled_parents": evaluate_dbn_model(model, val_episodes, ablation="shuffled_parents", ablation_seed=42),
        "unlearned_prior_dbn": evaluate_dbn_model(unlearned, val_episodes, ablation="none"),
    }

    total_train_s = time.perf_counter() - t_start
    meta = {
        "checkpoint_path": str(ckpt_p),
        "checkpoint_sha256": ckpt_sha,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "model_config": model.config_dict(),
        "train_config": {
            "epochs": int(epochs),
            "tbptt_steps": int(tbptt_steps),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "grad_clip": float(grad_clip),
            "seed": int(seed),
            "num_train_episodes": len(train_episodes),
            "num_val_episodes": len(val_episodes),
            "train_topologies": sorted({ep.topology_name for ep in train_episodes}),
            "val_topologies": sorted({ep.topology_name for ep in val_episodes}),
            "train_wall_time_s": round(float(total_train_s), 2),
        },
        "val_comparison": val_comparison,
        "history": history,
    }

    meta_p = Path(meta_path)
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    if verbose:
        print("\n=== Held-Out VAL Comparison (Gate I-D3) ===", flush=True)
        for name, m in val_comparison.items():
            print(
                f"  {name:28s} | comb_NLL={m['combined_nll']:.4f} "
                f"(A={m['action_nll']:.4f}, T={m['time_bin_nll']:.4f}, Y={m['yield_nll']:.4f}) | "
                f"Brier={m['yield_brier']:.4f} ECE={m['yield_ece']:.4f} "
                f"Prec={m['precedence_acc']:.4f} | {m['mean_step_ms']:.3f} ms/step",
                flush=True,
            )
        print(f"Checkpoint saved: {ckpt_p} (SHA-256: {ckpt_sha})", flush=True)

    return meta


def load_trained_dbn(
    checkpoint_path: str | Path = "outputs/nextgen/models/dbn_updater_stage3.pt",
    meta_path: str | Path | None = "outputs/nextgen/models/dbn_updater_stage3_meta.json",
    *,
    verify_sha256: bool = True,
    device: str | torch.device = "cpu",
) -> tuple[NeuralDBNUpdater, dict[str, Any]]:
    """Safely load trained `NeuralDBNUpdater` via `torch.load(..., weights_only=True)` + SHA-256 check."""
    ckpt_p = Path(checkpoint_path)
    meta: dict[str, Any] = {}
    if meta_path is not None and Path(meta_path).exists():
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        if verify_sha256 and "checkpoint_sha256" in meta:
            actual = file_sha256(ckpt_p)
            expected = str(meta["checkpoint_sha256"])
            if actual != expected:
                raise ValueError(
                    f"Checkpoint SHA-256 mismatch for {ckpt_p}: expected {expected}, got {actual}."
                )

    cfg = meta.get("model_config", {})
    model = NeuralDBNUpdater(
        d_model=int(cfg.get("d_model", 64)),
        n_heads=int(cfg.get("n_heads", 4)),
        pair_hidden=int(cfg.get("pair_hidden", 48)),
        priority_residual_bound=float(cfg.get("priority_residual_bound", 0.85)),
    )
    state_dict = torch.load(ckpt_p, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate unbiased TRAIN/VAL DBN datasets and train NeuralDBNUpdater.")
    parser.add_argument("--dataset-dir", type=str, default="outputs/nextgen/datasets")
    parser.add_argument("--checkpoint", type=str, default="outputs/nextgen/models/dbn_updater_stage3.pt")
    parser.add_argument("--meta", type=str, default="outputs/nextgen/models/dbn_updater_stage3_meta.json")
    parser.add_argument("--reuse-dataset", action="store_true", help="Reuse existing dataset files if present.")
    parser.add_argument("--train-eps-per-topo", type=int, default=6)
    parser.add_argument("--val-eps-per-topo", type=int, default=4)
    parser.add_argument("--duration-s", type=float, default=35.0)
    parser.add_argument("--max-time-s", type=float, default=55.0)
    parser.add_argument("--epochs", type=int, default=11)
    parser.add_argument("--tbptt-steps", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2.2e-3)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(4)
    ds_dir = Path(args.dataset_dir)
    manifest_p = ds_dir / "manifest.json"

    if args.reuse_dataset and manifest_p.exists():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        manifest_sha = file_sha256(manifest_p)
    else:
        t0 = time.perf_counter()
        print("Generating unbiased TRAIN & VAL multi-topology rollout datasets...", flush=True)
        manifest = generate_train_val_datasets(
            output_dir=ds_dir,
            train_episodes_per_topology=args.train_eps_per_topo,
            val_episodes_per_topology=args.val_eps_per_topo,
            duration_s=args.duration_s,
            max_time_s=args.max_time_s,
        )
        manifest_sha = str(manifest["manifest_sha256"])
        print(f"Dataset generation completed in {time.perf_counter() - t0:.1f}s (manifest SHA-256: {manifest_sha})", flush=True)
        print("  TRAIN summary:", manifest["splits"]["train"]["summary"], flush=True)
        print("  VAL   summary:", manifest["splits"]["val"]["summary"], flush=True)

    train_info = manifest["splits"]["train"]
    val_info = manifest["splits"]["val"]
    train_eps = load_episode_dataset(train_info["file"], expected_sha256=train_info["sha256"])
    val_eps = load_episode_dataset(val_info["file"], expected_sha256=val_info["sha256"])

    train_dbn(
        train_eps,
        val_eps,
        checkpoint_path=args.checkpoint,
        meta_path=args.meta,
        epochs=args.epochs,
        tbptt_steps=args.tbptt_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        dataset_manifest_sha256=manifest_sha,
        verbose=True,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "LossWeights",
    "compute_ece",
    "compute_junction_step_loss",
    "evaluate_dbn_model",
    "load_trained_dbn",
    "train_dbn",
]
