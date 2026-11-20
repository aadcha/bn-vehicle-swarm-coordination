"""Comprehensive verification & honesty-audit tests for Stage 4 Policy & MEU (I-D1, I-D2, I-P3, I-R2)."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from nextgen.data import (
    ALL_TOPOLOGIES,
    ZERO_SHOT_TEST_NAMES,
    file_sha256,
)
from nextgen.dbn import (
    NeuralDBNUpdater,
    PedestrianV2VState,
)
from nextgen.env import TrafficSimulator, build_grid_network, generate_random_demand
from nextgen.policy import (
    DBNWeavingPolicy,
    EGO_FEAT_DIM,
    EmergentDBNCoordinator,
    MEUConfig,
    PARENT_FEAT_DIM,
    PolicyBatch,
    resolve_artifact_path,
    select_meu_action,
)
from nextgen.train.train_dbn import load_trained_dbn
from nextgen.train.train_policy import (
    compute_matched_state_action_l1_delta,
    evaluate_policy_suite,
    load_trained_policy,
    make_split_episode,
)

DBN_CKPT_REL = "outputs/nextgen/models/dbn_updater_stage3.pt"
DBN_META_REL = "outputs/nextgen/models/dbn_updater_stage3_meta.json"
POL_CKPT_REL = "outputs/nextgen/models/weaving_policy_stage4.pt"
POL_META_REL = "outputs/nextgen/models/weaving_policy_stage4_meta.json"


# =============================================================================
# 1. I-D1: Bit-for-Bit Prefix Causality of Full Coordinator (pure & meu)
# =============================================================================


@pytest.mark.parametrize("mode", ["pure", "meu"])
def test_coordinator_prefix_causality_bit_for_bit(mode: str) -> None:
    """I-D1: Wildly mutating all observations at t > 20 must cause 0.0 diff for all t <= 20."""
    torch.set_num_threads(4)
    torch.manual_seed(11)

    net = build_grid_network(1, 1, fringe_length=110.0, name="policy_causality_1x1")
    dem = generate_random_demand(net, seed=1012, duration_s=18.0, arrival_rate_veh_per_s=0.65)
    sim = TrafficSimulator(net, dem, dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")

    seq_orig: list[tuple[float, dict]] = []
    for _ in range(40):
        seq_orig.append((float(sim.t), sim.get_v2v_states()))
        sim.step({})

    # Perturb every vehicle observation wildly strictly for step > 20
    seq_mut: list[tuple[float, dict]] = []
    for t_idx, (t_val, vmap) in enumerate(seq_orig):
        if t_idx <= 20:
            seq_mut.append((t_val, dict(vmap)))
        else:
            wild = {}
            for k, (vid, st) in enumerate(sorted(vmap.items())):
                wild[vid] = replace(
                    st,
                    x=st.x + 14.0 * ((-1) ** k),
                    y=st.y - 16.0 * ((-1) ** k),
                    yaw=st.yaw + 1.5,
                    v=max(0.2, 13.0 - st.v),
                    a=-4.5 if k % 2 == 0 else 2.5,
                    dist_to_junction=max(-4.0, st.dist_to_junction * 0.4 + 6.0)
                    if math.isfinite(st.dist_to_junction)
                    else st.dist_to_junction,
                    free_eta=0.5 + 2.5 * (k % 3) if math.isfinite(st.free_eta) else st.free_eta,
                )
            seq_mut.append((t_val, wild))

    dbn = NeuralDBNUpdater()
    dbn.eval()
    pol = DBNWeavingPolicy()
    pol.eval()

    def _run(seq: list[tuple[float, dict]]) -> list[dict[str, float]]:
        coord = EmergentDBNCoordinator(dbn, pol, mode=mode, deterministic=True)  # type: ignore[arg-type]
        coord.reset(net)
        return [coord.act_from_states(net, vmap, t_val) for t_val, vmap in seq]

    out_a = _run(seq_orig)
    out_b = _run(seq_mut)

    checked = 0
    for t_idx in range(21):
        ca, cb = out_a[t_idx], out_b[t_idx]
        assert set(ca.keys()) == set(cb.keys())
        for vid in ca:
            checked += 1
            diff = abs(ca[vid] - cb[vid])
            assert diff == 0.0, f"I-D1 prefix causality violation ({mode}) at t={t_idx} {vid}: diff={diff}"
    assert checked > 0

    any_future_diff = any(
        abs(out_a[t_idx][vid] - out_b[t_idx][vid]) > 1e-4
        for t_idx in range(21, 40)
        for vid in out_a[t_idx]
        if vid in out_b[t_idx]
    )
    assert any_future_diff, f"Expected future mutation at t > 20 to alter actions in mode={mode}."


# =============================================================================
# 2. Structural Causal Coupling: Zero DBN Bypass & Permutation Invariance
# =============================================================================


def test_policy_zero_bypass_permutation_invariance_and_param_budget() -> None:
    """Verify omega==0 zeroes all parent messages bit-for-bit, permutation invariance, and param count."""
    torch.set_num_threads(4)
    torch.manual_seed(3)

    pol = DBNWeavingPolicy()
    pol.eval()
    assert 40_000 <= pol.num_parameters <= 80_000, f"Policy params {pol.num_parameters} outside [40K, 80K]."

    ego = torch.randn((3, EGO_FEAT_DIM), dtype=torch.float32)
    p_a = torch.randn((5, PARENT_FEAT_DIM), dtype=torch.float32)
    p_b = torch.randn((5, PARENT_FEAT_DIM), dtype=torch.float32) * 100.0
    dst = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)

    # 1. Exact bit-for-bit invariance to arbitrary parent features when omega == 0 (empty_edges)
    zeros_w = torch.zeros((5,), dtype=torch.float32)
    with torch.no_grad():
        mu_0a, std_0a, v_0a = pol(ego, p_a, zeros_w, dst)
        mu_0b, std_0b, v_0b = pol(ego, p_b, zeros_w, dst)
        mu_empty, _, v_empty = pol(
            ego,
            torch.zeros((0, PARENT_FEAT_DIM)),
            torch.zeros((0,)),
            torch.zeros((0,), dtype=torch.long),
        )

    assert float((mu_0a - mu_0b).abs().max().item()) == 0.0
    assert float((v_0a - v_0b).abs().max().item()) == 0.0
    assert float((mu_0a - mu_empty).abs().max().item()) == 0.0
    assert float((v_0a - v_empty).abs().max().item()) == 0.0

    # 2. Strict permutation invariance across parent ordering
    omegas = torch.tensor([0.92, 0.35, 0.88, 0.61, 0.14], dtype=torch.float32)
    perm = torch.tensor([4, 1, 3, 0, 2], dtype=torch.long)
    with torch.no_grad():
        mu_1, _, v_1 = pol(ego, p_a, omegas, dst)
        mu_2, _, v_2 = pol(ego, p_a[perm], omegas[perm], dst[perm])
    assert float((mu_1 - mu_2).abs().max().item()) < 1e-5
    assert float((v_1 - v_2).abs().max().item()) < 1e-5


def test_meu_zero_risk_under_empty_edges() -> None:
    """Under ablation='empty_edges', MEU P_DBN(coll | a) must collapse identically to 0.0."""
    torch.set_num_threads(4)
    net = ALL_TOPOLOGIES["val_grid2x2_125"].build_network()
    dem = generate_random_demand(net, seed=2000, duration_s=20.0, arrival_rate_veh_per_s=0.75)
    sim = TrafficSimulator(net, dem, dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")

    dbn = NeuralDBNUpdater()
    dbn.eval()
    pol = DBNWeavingPolicy()
    pol.eval()

    coord_empty = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="empty_edges")
    coord_empty.reset(net)

    checked_with_parents = 0
    for _ in range(120):
        v2v = sim.get_v2v_states()
        bundle = coord_empty.infer_contexts(net, v2v, float(sim.t))
        for ctx in bundle.contexts.values():
            if len(ctx.parents) > 0:
                checked_with_parents += 1
                assert float(ctx.parent_omegas.max()) == 0.0
                res = select_meu_action(ctx, net, 0.5, config=MEUConfig())
                assert res.p_coll_star == 0.0
                assert res.p_coll_mu == 0.0
        sim.step({})
        if checked_with_parents >= 20:
            break
    assert checked_with_parents >= 10


# =============================================================================
# 3. I-R2: Strict Split Isolation in train_policy.py
# =============================================================================


def test_train_policy_strictly_rejects_zero_shot_test_splits() -> None:
    """I-R2: make_split_episode must reject every ZERO_SHOT_TEST topology/seed & split mismatch."""
    for test_topo in sorted(ZERO_SHOT_TEST_NAMES):
        spec = ALL_TOPOLOGIES[test_topo]
        with pytest.raises(ValueError, match="I-R2"):
            make_split_episode(test_topo, spec.seed_min, "train", duration_s=5.0)
        with pytest.raises(ValueError, match="I-R2"):
            make_split_episode(test_topo, spec.seed_min, "val", duration_s=5.0)

    # Zero-shot test seeds paired with train/val topologies must fail
    with pytest.raises(ValueError, match="I-R2"):
        make_split_episode("train_grid1x1", 5000, "train", duration_s=5.0)
    with pytest.raises(ValueError, match="I-R2"):
        make_split_episode("val_grid2x2_125", 6005, "val", duration_s=5.0)

    # Cross-split mismatches must fail
    with pytest.raises(ValueError, match="I-R2"):
        make_split_episode("val_grid2x2_125", 2000, "train", duration_s=5.0)
    with pytest.raises(ValueError, match="I-R2"):
        make_split_episode("train_grid2x2", 1000, "val", duration_s=5.0)


# =============================================================================
# 4. Trained Stage 4 Checkpoint Integrity, I-P3, 0 Collisions & I-D2 Ablations
# =============================================================================


def test_trained_policy_checkpoint_integrity_and_val_zero_collisions(tmp_path: Path) -> None:
    """Verify weights_only=True + SHA-256, tamper rejection, I-P3, JSON snapshots, and 0 VAL collisions."""
    torch.set_num_threads(4)
    dbn_ckpt = resolve_artifact_path(DBN_CKPT_REL)
    dbn_meta = resolve_artifact_path(DBN_META_REL)
    pol_ckpt = resolve_artifact_path(POL_CKPT_REL)
    pol_meta = resolve_artifact_path(POL_META_REL)

    assert dbn_ckpt.exists(), f"Missing Stage 3 DBN checkpoint: {dbn_ckpt}"
    assert pol_ckpt.exists(), f"Missing Stage 4 Policy checkpoint: {pol_ckpt}"
    assert pol_meta.exists(), f"Missing Stage 4 Policy meta: {pol_meta}"

    dbn, _ = load_trained_dbn(dbn_ckpt, dbn_meta, verify_sha256=True, device="cpu")
    pol, meta = load_trained_policy(pol_ckpt, pol_meta, verify_sha256=True, device="cpu")
    assert file_sha256(pol_ckpt) == meta["checkpoint_sha256"]
    assert 40_000 <= pol.num_parameters <= 80_000

    # Tampered checkpoint must raise ValueError on SHA-256 verification
    tampered = tmp_path / "tampered_policy.pt"
    tampered.write_bytes(pol_ckpt.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_trained_policy(tampered, pol_meta, verify_sha256=True)

    # Multi-intersection held-out VAL verification (including M4-1 high-density r=1.20): 0 collisions, high nonstop, strict I-P3, JSON snapshots
    for topo_name, seed, rate in (
        ("val_grid2x2_125", 2000, 0.80),
        ("val_grid2x3_115", 2001, 0.85),
        ("val_grid2x3_115", 2010, 1.20),
    ):
        net, _, sim = make_split_episode(topo_name, seed, "val", duration_s=35.0, arrival_rate_veh_per_s=rate)
        coord = EmergentDBNCoordinator(
            dbn,
            pol,
            mode="meu",
            ablation="none",
            meu_config=MEUConfig(lambda_coll=100.0, gamma_dev=0.08),
            record_snapshots=True,
        )
        coord.reset(net)
        m = sim.run(coord, max_time_s=95.0)

        assert m["collision_pairs"] == 0, f"Unexpected VAL collision on {topo_name} s={seed}: {sim.collision_events[:2]}"
        assert m["min_obb_clearance_m"] > 0.0
        assert m["nonstop_rate"] >= 0.80, f"Low nonstop_rate={m['nonstop_rate']:.3f} on {topo_name}"
        assert m["completion_rate"] == 1.0, f"Incomplete cohort: {m['completion_rate']}"
        assert not m["nan_detected"]
        # Strict I-P3 kinematic feasibility
        assert m["max_v_violation_mps"] <= 1e-5
        assert m["max_a_violation_mps2"] <= 1e-5
        assert m["max_jerk_violation_mps3"] <= 1e-4
        assert m["max_friction_violation_mps2"] <= 1e-4
        # Early upstream modulation anticipation
        assert coord.mean_upstream_mod_dist_m >= 15.0, f"Late braking only: {coord.mean_upstream_mod_dist_m:.1f}m"
        # Strict RFC 8259 JSON serializability of DBN snapshots
        assert len(coord.snapshots) > 0
        raw_json = json.dumps(coord.snapshots[:20], allow_nan=False)
        assert len(raw_json) > 100


def test_causal_necessity_ablations_degrade_actions_and_performance_on_val() -> None:
    """I-D2: empty_edges, uniform_cpd, and shuffled_parents must shift actions > 0.05 AND degrade VAL outcomes."""
    torch.set_num_threads(4)
    dbn, _ = load_trained_dbn(
        resolve_artifact_path(DBN_CKPT_REL),
        resolve_artifact_path(DBN_META_REL),
        verify_sha256=True,
        device="cpu",
    )
    pol, _ = load_trained_policy(
        resolve_artifact_path(POL_CKPT_REL),
        resolve_artifact_path(POL_META_REL),
        verify_sha256=True,
        device="cpu",
    )

    val_specs = [
        ("val_grid2x2_125", 2003, 0.85),
        ("val_grid2x3_115", 2003, 0.90),
    ]
    net_cache: dict = {}

    for mode in ("pure", "meu"):
        meu_cfg = MEUConfig(lambda_coll=100.0, gamma_dev=0.08)
        m_full, trajs = evaluate_policy_suite(
            dbn,
            pol,
            val_specs,
            mode=mode,  # type: ignore[arg-type]
            ablation="none",
            duration_s=35.0,
            max_time_s=95.0,
            meu_config=meu_cfg,
            network_cache=net_cache,
            return_trajectories=True,
        )
        if mode == "meu":
            assert m_full["total_collisions"] == 0

        for abl in ("empty_edges", "uniform_cpd", "shuffled_parents"):
            m_abl, _ = evaluate_policy_suite(
                dbn,
                pol,
                val_specs,
                mode=mode,  # type: ignore[arg-type]
                ablation=abl,  # type: ignore[arg-type]
                ablation_seed=42,
                duration_s=35.0,
                max_time_s=95.0,
                meu_config=meu_cfg,
                network_cache=net_cache,
            )
            deltas = compute_matched_state_action_l1_delta(
                dbn,
                pol,
                trajs,
                mode=mode,  # type: ignore[arg-type]
                ablation=abl,  # type: ignore[arg-type]
                ablation_seed=42,
                meu_config=meu_cfg,
            )
            assert deltas["action_L1_delta"] > 0.05, (
                f"I-D2 violation ({mode}, {abl}): action_L1_delta={deltas['action_L1_delta']} <= 0.05"
            )
            degraded = (
                (m_abl["total_collisions"] > m_full["total_collisions"])
                or (m_abl["mean_delay_s"] > m_full["mean_delay_s"] + 0.5)
                or (m_abl["nonstop_rate"] < m_full["nonstop_rate"] - 0.05)
            )
            assert degraded, (
                f"I-D2 violation ({mode}, {abl}): ablation did not measurably degrade VAL outcomes! "
                f"full={m_full['total_collisions']} cols/{m_full['mean_delay_s']}s vs "
                f"abl={m_abl['total_collisions']} cols/{m_abl['mean_delay_s']}s"
            )


# =============================================================================
# 5. Phase-2-Ready Pedestrian Root Yielding Verification
# =============================================================================


def test_pedestrian_root_integration_in_coordinator() -> None:
    """Verify crosswalk pedestrian root node cleanly causes DBN-gated yielding in MEU & vanishes under empty_edges."""
    torch.set_num_threads(4)
    dbn, _ = load_trained_dbn(
        resolve_artifact_path(DBN_CKPT_REL),
        resolve_artifact_path(DBN_META_REL),
        verify_sha256=True,
        device="cpu",
    )
    pol, _ = load_trained_policy(
        resolve_artifact_path(POL_CKPT_REL),
        resolve_artifact_path(POL_META_REL),
        verify_sha256=True,
        device="cpu",
    )

    net = build_grid_network(1, 1, fringe_length=110.0, name="ped_test_1x1")
    dem = generate_random_demand(net, seed=1015, duration_s=12.0, arrival_rate_veh_per_s=0.35)
    sim = TrafficSimulator(net, dem, dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")

    # Advance until a vehicle is ~25-45m from J_0_0 stop-line
    target_v2v = None
    target_vid = None
    target_t = 0.0
    for _ in range(120):
        v2v = sim.get_v2v_states()
        for vid, st in v2v.items():
            if st.current_junction == "J_0_0" and 20.0 <= st.dist_to_junction <= 45.0:
                target_v2v = v2v
                target_vid = vid
                target_t = float(sim.t)
                break
        if target_v2v is not None:
            break
        sim.step({})
    assert target_v2v is not None and target_vid is not None

    st_v = target_v2v[target_vid]
    jxy = net.junctions["J_0_0"].xy
    ped = PedestrianV2VState(
        id="ped_cross_0",
        x=jxy[0] - 5.0,
        y=jxy[1],
        yaw=math.pi * 0.5,
        v=1.3,
        junction_id="J_0_0",
        crosswalk_id="J_0_0_cw_W",
        dist_to_conflict=1.0,
        free_eta=max(0.2, float(st_v.free_eta) - 0.5),
        conflict_duration_s=2.5,
    )

    coord_full = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="none")
    coord_empty = EmergentDBNCoordinator(dbn, pol, mode="meu", ablation="empty_edges")
    coord_full.reset(net)
    coord_empty.reset(net)

    cmds_full = coord_full.act_from_states(net, target_v2v, target_t, pedestrians_by_junction={"J_0_0": [ped]})
    cmds_empty = coord_empty.act_from_states(net, target_v2v, target_t, pedestrians_by_junction={"J_0_0": [ped]})

    # Under full DBN, vehicle yields smoothly to crosswalk pedestrian; under empty_edges, ignores pedestrian
    assert cmds_full[target_vid] < cmds_empty[target_vid] - 0.1, (
        f"Expected DBN pedestrian edge to induce stronger modulation: full={cmds_full[target_vid]:.3f} vs empty={cmds_empty[target_vid]:.3f}"
    )
