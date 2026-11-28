"""V2.2 unified training & verification tests: multi-lane grid geometry, I-R2 split disjointness,
fixed MAPPO primitives (once-per-pair DAG-causal credit), V2.2 DBN & Policy weights_only + SHA-256
loading + portable metadata, I-D1 bit-for-bit prefix causality (0.00e+00), I-D3 held-out VAL
calibration across all 3 regimes (incl. learned pedestrian roots), standalone `neural_dbn_pure`
zero-collision & smooth curve braking on multi-lane + pedestrian VAL, and Gate I-D2 ablations.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nextgen.data.dataset import EpisodeRecord, file_sha256, generate_episode
from nextgen.data.splits import (
    ALL_TOPOLOGIES,
    SPLIT_TOPOLOGIES,
    TRAIN_TOPOLOGIES,
    VAL_TOPOLOGIES,
    ZERO_SHOT_TEST_NAMES,
    ZERO_SHOT_TEST_SEEDS,
    assert_split_disjoint,
    validate_topology_and_seed_for_split,
)
from nextgen.dbn.graph import N_TIME_BINS
from nextgen.dbn.neural_updater import NeuralDBNUpdater, UnlearnedPriorDBN
from nextgen.env.geometry import obb_signed_distance
from nextgen.env.network import build_grid_network
from nextgen.env.pedestrians import build_crosswalk_conflict_table
from nextgen.policy.coordinator import EmergentDBNCoordinator, resolve_artifact_path
from nextgen.policy.meu import MEUConfig
from nextgen.policy.weaving_policy import DBNWeavingPolicy
from nextgen.train.train_dbn import (
    V22_BALANCED_TRAIN_PLAN,
    V22_BOOTSTRAP_TRAIN_PLAN,
    V22_VAL_BEHAVIORAL_PLAN,
    V22_VAL_ONPOLICY_PLAN,
    V22_VAL_PEDESTRIAN_PLAN,
    evaluate_dbn_model,
    load_trained_dbn,
    load_v22_datasets,
)
from nextgen.train.train_policy import (
    VAL_CARS_SUITE,
    VAL_HIGHDENSITY_SUITE,
    VAL_MULTILANE_SUITE,
    VAL_PEDS_SUITE,
    _RunningMeanStd,
    _extract_new_collisions,
    _resolve_dag_causal_culprits,
    compute_action_l1_delta,
    evaluate_policy_suite,
    load_trained_policy,
    make_split_episode,
)

V22_DATASET_DIR = "outputs/nextgen/datasets_v22"
V22_DBN_CKPT = "outputs/nextgen/models/dbn_updater_v22.pt"
V22_DBN_META = "outputs/nextgen/models/dbn_updater_v22_meta.json"
V22_POL_CKPT = "outputs/nextgen/models/weaving_policy_v22.pt"
V22_POL_META = "outputs/nextgen/models/weaving_policy_v22_meta.json"


# =============================================================================
# 1. Multi-Lane Grid Geometry, Signals, Crosswalks & 1-Lane Bit-Parity
# =============================================================================


def test_build_grid_network_multilane_2lane_geometry_conflicts_signals_crosswalks() -> None:
    """Verify lanes_per_direction=2 creates clean 2-lane right-hand geometry, conflicts, signals, crosswalks."""
    net = build_grid_network(
        1, 2, block_lengths_x=(40.0,), lanes_per_direction=2,
        lane_width=3.5, speed_limit=13.89, fringe_length=90.0, name="test_arterial_2lane",
    )
    assert len(net.intersections) == 2
    assert len(net.entry_lane_ids) == 12
    assert len(net.exit_lane_ids) == 12

    eb_outer = net.lanes["W_0_to_J_0_0_0"]
    eb_inner = net.lanes["W_0_to_J_0_0_1"]
    wb_inner = net.lanes["J_0_0_to_W_0_1"]
    wb_outer = net.lanes["J_0_0_to_W_0_0"]
    assert eb_outer.lane_index == 0 and eb_inner.lane_index == 1
    assert abs((eb_inner.path.xy[0, 1] - eb_outer.path.xy[0, 1]) - 3.5) < 1e-6
    assert abs((wb_inner.path.xy[0, 1] - eb_inner.path.xy[0, 1]) - 3.5) < 1e-6
    assert abs((wb_outer.path.xy[0, 1] - wb_inner.path.xy[0, 1]) - 3.5) < 1e-6
    assert abs(net.lanes["J_0_0_to_J_0_1_0"].length_m - 16.0) < 1e-4

    j0 = net.junctions["J_0_0"]
    assert len(j0.movement_ids) == 16
    for lid in j0.incoming_lane_ids:
        turns = {m.turn for m in net.outgoing_movements(lid)}
        assert turns == ({"S", "R"} if net.lanes[lid].lane_index == 0 else {"S", "L"})

    eb_s0 = "W_0_to_J_0_0_0->J_0_0_to_J_0_1_0"
    eb_s1 = "W_0_to_J_0_0_1->J_0_0_to_J_0_1_1"
    wb_s0 = "J_0_1_to_J_0_0_0->J_0_0_to_W_0_0"
    wb_s1 = "J_0_1_to_J_0_0_1->J_0_0_to_W_0_1"
    eb_l1 = "W_0_to_J_0_0_1->J_0_0_to_N_0_1"
    wb_l1 = "J_0_1_to_J_0_0_1->J_0_0_to_S_0_1"
    nb_s0 = "S_0_to_J_0_0_0->J_0_0_to_N_0_0"
    nb_s1 = "S_0_to_J_0_0_1->J_0_0_to_N_0_1"

    for a, b in ((eb_s0, eb_s1), (eb_s0, wb_s0), (eb_s1, wb_s1), (eb_l1, wb_l1)):
        assert net.conflict_between(a, b) is None

    for ma_id, mb_id in ((eb_s0, nb_s0), (eb_s1, nb_s1), (eb_l1, wb_s0), (eb_l1, wb_s1)):
        cz = net.conflict_between(ma_id, mb_id)
        assert cz is not None and cz.conflict_type == "crossing"
        ma, mb = net.movements[ma_id], net.movements[mb_id]
        xa, ya, yawa, _ = ma.path.eval_scalar(0.5 * (cz.s_enter_a + cz.s_exit_a))
        xb, yb, yawb, _ = mb.path.eval_scalar(0.5 * (cz.s_enter_b + cz.s_exit_b))
        coll, sd = obb_signed_distance((xa, ya), yawa, 4.5, 1.85, (xb, yb), yawb, 4.5, 1.85)
        assert coll is True and sd < 0.0

    for j in net.intersections:
        assert j.signal_plan is not None and j.signal_plan.program_id == "nema_nema_protected" and j.signal_plan.is_valid
    net_split = build_grid_network(1, 2, block_lengths_x=(40.0,), lanes_per_direction=2, signal_style="split")
    assert all(j.signal_plan is not None and j.signal_plan.is_valid for j in net_split.intersections)

    cw_table = build_crosswalk_conflict_table(net)
    for j in net.intersections:
        assert len(j.crosswalks) == 4
        for cw in j.crosswalks:
            assert abs(math.hypot(cw.end_xy[0] - cw.start_xy[0], cw.end_xy[1] - cw.start_xy[1]) - 15.0) < 1e-6
            assert len(cw_table.conflicts_for_crosswalk(cw.crosswalk_id)) >= 8

    with pytest.raises(ValueError):
        build_grid_network(1, 1, lanes_per_direction=0)


def test_build_grid_network_single_lane_bit_for_bit_backward_compat() -> None:
    """Verify lanes_per_direction=1 default matches explicit 1-lane bit-for-bit."""
    net_def = build_grid_network(2, 2, block_lengths_x=(100.0,), block_lengths_y=(100.0,), fringe_length=95.0, name="g2x2")
    net_exp = build_grid_network(
        2, 2, block_lengths_x=(100.0,), block_lengths_y=(100.0,), lanes_per_direction=1, fringe_length=95.0, name="g2x2"
    )
    assert set(net_def.lanes.keys()) == set(net_exp.lanes.keys())
    assert set(net_def.movements.keys()) == set(net_exp.movements.keys())
    for lid, lane_a in net_def.lanes.items():
        lane_b = net_exp.lanes[lid]
        assert np.array_equal(lane_a.path.xy, lane_b.path.xy)
        assert np.array_equal(lane_a.path.s, lane_b.path.s)
        assert np.array_equal(lane_a.path.kappa, lane_b.path.kappa)
    for jid, ja in net_def.junctions.items():
        jb = net_exp.junctions[jid]
        assert ja.radius_m == jb.radius_m == (9.0 if ja.is_intersection else 0.0)
        assert ja.crosswalks == jb.crosswalks


# =============================================================================
# 2. I-R2 Strict Disjointness & Fixed MAPPO Credit Assignment Unit Checks
# =============================================================================


def test_ir2_strict_disjointness_with_v22_topologies_plans_and_mappo_credit() -> None:
    """I-R2 split isolation across all v2.2 plans/suites + once-per-pair DAG-causal credit."""
    assert_split_disjoint()
    train_names = {s.name for s in TRAIN_TOPOLOGIES}
    val_names = {s.name for s in VAL_TOPOLOGIES}
    test_names = {s.name for s in SPLIT_TOPOLOGIES["zero_shot_test"]}
    assert test_names == {"unseen_grid3x3_asym", "unseen_grid4x4_city"}
    assert not (train_names & val_names) and not (train_names & test_names) and not (val_names & test_names)

    for plan in (V22_BOOTSTRAP_TRAIN_PLAN, V22_BALANCED_TRAIN_PLAN):
        for item in plan:
            assert item.split == "train" and item.topology_name in train_names
            assert item.topology_name not in ZERO_SHOT_TEST_NAMES and item.seed not in ZERO_SHOT_TEST_SEEDS
            validate_topology_and_seed_for_split(item.topology_name, item.seed, "train")

    for plan in (V22_VAL_BEHAVIORAL_PLAN, V22_VAL_ONPOLICY_PLAN, V22_VAL_PEDESTRIAN_PLAN):
        for item in plan:
            assert item.split == "val" and item.topology_name in val_names
            assert item.topology_name not in ZERO_SHOT_TEST_NAMES and item.seed not in ZERO_SHOT_TEST_SEEDS
            validate_topology_and_seed_for_split(item.topology_name, item.seed, "val")

    for suite in (VAL_CARS_SUITE, VAL_PEDS_SUITE, VAL_MULTILANE_SUITE, VAL_HIGHDENSITY_SUITE):
        for sp in suite:
            assert sp.topology_name in val_names and sp.seed not in ZERO_SHOT_TEST_SEEDS
            validate_topology_and_seed_for_split(sp.topology_name, sp.seed, "val")

    for t_name in ZERO_SHOT_TEST_NAMES:
        spec = ALL_TOPOLOGIES[t_name]
        with pytest.raises(ValueError, match="I-R2"):
            make_split_episode(t_name, spec.seed_min, "train", duration_s=5.0)
        with pytest.raises(ValueError, match="I-R2"):
            make_split_episode(t_name, spec.seed_min, "val", duration_s=5.0)
        with pytest.raises(ValueError, match="I-R2"):
            generate_episode(split="train", topology_name=t_name, seed=spec.seed_min, arrival_rate_veh_per_s=0.5, policy_name="gap_weave", duration_s=5.0)

    # Verify once-per-pair collision tracking (repeated substeps do NOT re-penalize)
    pen_v: set[tuple[str, str]] = set()
    pen_p: set[tuple[str, str]] = set()
    ev1 = SimpleNamespace(veh_i="v_b", veh_j="v_a")
    ev2 = SimpleNamespace(veh_i="v_a", veh_j="v_b")
    pe1 = SimpleNamespace(veh_id="v_a", ped_id="p_0")
    nv1, np1 = _extract_new_collisions([ev1, ev2], [pe1, pe1], pen_v, pen_p)
    assert nv1 == [("v_a", "v_b")] and np1 == ["v_a"]
    nv2, np2 = _extract_new_collisions([ev1], [pe1], pen_v, pen_p)
    assert nv2 == [] and np2 == []

    # Verify DAG-causal credit: j -> i blames ONLY yielding child i, never unobservable priority parent j
    assert _resolve_dag_causal_culprits("v_i", "v_j", {"v_i": {"v_j"}, "v_j": set()}, {}, 5.0) == ("v_i",)
    assert _resolve_dag_causal_culprits("v_i", "v_j", {"v_i": set(), "v_j": {"v_i"}}, {}, 5.0) == ("v_j",)
    assert _resolve_dag_causal_culprits("v_i", "v_j", {}, {("v_j", "v_i"): 4.2}, 5.0) == ("v_i",)

    # Verify running value-target normalizer updates cleanly
    rms = _RunningMeanStd()
    rms.update(np.array([-20.0, -10.0, 0.0, 10.0, 20.0]))
    assert rms.std > 10.0


def test_train_dbn_reuse_dataset_fails_loudly_on_missing_manifest(tmp_path: Path) -> None:
    """Zero-fallbacks gate: `train_dbn --reuse-dataset` MUST fail loudly when manifest.json is missing."""
    from nextgen.train.train_dbn import main as train_dbn_main

    with pytest.raises(FileNotFoundError, match="manifest"):
        train_dbn_main(["--dataset-dir", str(tmp_path), "--reuse-dataset"])
    assert list(tmp_path.iterdir()) == []


# =============================================================================
# 3. V2.2 Checkpoints: weights_only=True, SHA-256, Portable Meta & I-D1 Causality
# =============================================================================


def test_v22_checkpoints_weights_only_sha256_portable_paths_and_id1_prefix_causality(tmp_path: Path) -> None:
    """Verify v2.2 checkpoints, exact 155K/109K param counts, portable JSON paths, & 0.00e+00 I-D1 causality."""
    torch.set_num_threads(4)
    dbn_p = resolve_artifact_path(V22_DBN_CKPT)
    dbn_m_p = resolve_artifact_path(V22_DBN_META)
    pol_p = resolve_artifact_path(V22_POL_CKPT)
    pol_m_p = resolve_artifact_path(V22_POL_META)

    assert dbn_p.exists(), f"Missing v2.2 DBN checkpoint: {dbn_p}"
    assert dbn_m_p.exists(), f"Missing v2.2 DBN meta: {dbn_m_p}"
    assert pol_p.exists(), f"Missing v2.2 Policy checkpoint: {pol_p}"
    assert pol_m_p.exists(), f"Missing v2.2 Policy meta: {pol_m_p}"

    dbn_v22, dbn_meta = load_trained_dbn(dbn_p, dbn_m_p, verify_sha256=True, device="cpu")
    pol_v22, pol_meta = load_trained_policy(pol_p, pol_m_p, verify_sha256=True, device="cpu")

    assert dbn_v22.num_parameters == NeuralDBNUpdater().num_parameters == 155_057
    assert pol_v22.num_parameters == DBNWeavingPolicy().num_parameters == 108_545
    assert N_TIME_BINS == 7
    assert dbn_meta["schema_version"] == "v2.2"
    assert pol_meta["schema_version"] == "v2.2"
    assert file_sha256(dbn_p) == dbn_meta["checkpoint_sha256"]
    assert file_sha256(pol_p) == pol_meta["checkpoint_sha256"]

    # Portable repo-relative paths ONLY in JSON sidecars (no worktree or /Users/ paths!)
    dbn_json = json.dumps(dbn_meta, allow_nan=False)
    pol_json = json.dumps(pol_meta, allow_nan=False)
    assert "/Users/" not in dbn_json and "worktrees" not in dbn_json
    assert "/Users/" not in pol_json and "worktrees" not in pol_json

    # Fail-loud tamper detection on BOTH checkpoints
    bad_dbn = tmp_path / "tampered_dbn_v22.pt"
    bad_dbn.write_bytes(dbn_p.read_bytes() + b"\x01")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_trained_dbn(bad_dbn, dbn_m_p, verify_sha256=True)

    bad_pol = tmp_path / "tampered_pol_v22.pt"
    bad_pol.write_bytes(pol_p.read_bytes() + b"\x01")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_trained_policy(bad_pol, pol_m_p, verify_sha256=True)

    # I-D1 Bit-for-Bit Prefix Causality (0.00e+00) on 2-lane arterial WITH crosswalk pedestrians!
    net, _, sim = make_split_episode(
        "val_arterial_2lane_50", 2005, "val", duration_s=22.0, arrival_rate_veh_per_s=0.95, ped_rate_per_junction_s=0.18
    )
    seq_orig: list[tuple[float, dict, dict]] = []
    for _ in range(45):
        seq_orig.append((float(sim.t), dict(sim.get_v2v_states()), dict(sim.get_pedestrian_v2x_states())))
        sim.step({})

    cut = 22
    seq_mut: list[tuple[float, dict, dict]] = []
    for k, (t_val, v2v, ped) in enumerate(seq_orig):
        if k <= cut:
            seq_mut.append((t_val, v2v, ped))
        else:
            wild_v2v = {
                vid: replace(st, x=st.x + 14.0, y=st.y - 11.0, v=max(0.1, 12.0 - st.v), a=-4.5, dist_to_junction=max(-3.0, st.dist_to_junction * 0.4))
                for vid, st in v2v.items()
            }
            wild_ped = {
                pid: replace(p, u_along_crosswalk=0.5 * p.crosswalk_len, state="crossing", est_time_to_step_off_s=0.0)
                for pid, p in ped.items()
            }
            seq_mut.append((t_val, wild_v2v, wild_ped))

    for mode in ("pure", "meu"):
        c_a = EmergentDBNCoordinator(dbn_v22, pol_v22, mode=mode, deterministic=True)
        c_b = EmergentDBNCoordinator(dbn_v22, pol_v22, mode=mode, deterministic=True)
        c_a.reset(net)
        c_b.reset(net)

        max_prefix_diff = max_future_diff = 0.0
        for k in range(len(seq_orig)):
            ta, va, pa = seq_orig[k]
            tb, vb, pb = seq_mut[k]
            cmds_a = c_a.act_from_states(net, va, ta, pedestrian_v2x_states=pa if pa else None)
            cmds_b = c_b.act_from_states(net, vb, tb, pedestrian_v2x_states=pb if pb else None)
            assert set(cmds_a.keys()) == set(cmds_b.keys())
            for vid in cmds_a:
                d = abs(cmds_a[vid] - cmds_b[vid])
                if k <= cut:
                    max_prefix_diff = max(max_prefix_diff, d)
                else:
                    max_future_diff = max(max_future_diff, d)
        assert max_prefix_diff == 0.0, f"I-D1 violation in mode={mode}: max_prefix_diff={max_prefix_diff}"
        assert max_future_diff > 1e-3, f"Expected future mutation to alter t > {cut} commands in mode={mode}"


# =============================================================================
# 4. I-D3 Held-Out VAL Calibration Gate Across All 3 Regimes + Pedestrian Roots
# =============================================================================


def test_v22_dbn_id3_held_out_val_calibration_all_three_regimes() -> None:
    """I-D3: dbn_updater_v22 strictly beats all 4 baselines/ablations on ALL 3 VAL regimes + ped roots."""
    torch.set_num_threads(4)
    dbn_v22, _ = load_trained_dbn(
        resolve_artifact_path(V22_DBN_CKPT), resolve_artifact_path(V22_DBN_META), verify_sha256=True, device="cpu"
    )
    ds_groups, manifest, _ = load_v22_datasets(V22_DATASET_DIR)
    assert manifest["splits_disjoint_verified"] is True
    assert manifest["schema_version"] == "v2.2"

    unlearned = UnlearnedPriorDBN()
    for regime in ("val_behavioral", "val_onpolicy", "val_pedestrian"):
        eps: list[EpisodeRecord] = ds_groups[regime]
        assert len(eps) >= 3
        assert all(ep.split == "val" and ep.topology_name not in ZERO_SHOT_TEST_NAMES for ep in eps)

        m_full = evaluate_dbn_model(dbn_v22, eps, ablation="none", verify_dag=True)
        m_empty = evaluate_dbn_model(dbn_v22, eps, ablation="empty_edges")
        m_shuf = evaluate_dbn_model(dbn_v22, eps, ablation="shuffled_parents", ablation_seed=42)
        m_unif = evaluate_dbn_model(dbn_v22, eps, ablation="uniform_cpd")
        m_unlrn = evaluate_dbn_model(unlearned, eps, ablation="none")

        for name, base in (("empty_edges", m_empty), ("shuffled_parents", m_shuf), ("uniform_cpd", m_unif), ("unlearned_prior_dbn", m_unlrn)):
            assert m_full["combined_nll"] < base["combined_nll"], f"[{regime}] comb_nll {m_full['combined_nll']} not < {name} {base['combined_nll']}"
            assert m_full["time_bin_nll"] < base["time_bin_nll"], f"[{regime}] time_nll {m_full['time_bin_nll']} not < {name} {base['time_bin_nll']}"
            assert m_full["yield_brier"] < base["yield_brier"], f"[{regime}] brier {m_full['yield_brier']} not < {name} {base['yield_brier']}"

        assert m_full["yield_ece"] < m_unlrn["yield_ece"] and m_full["yield_ece"] < m_unif["yield_ece"]
        assert m_full["precedence_acc"] >= m_unlrn["precedence_acc"]
        assert m_full["mean_step_ms"] < 2.5

        if regime == "val_pedestrian":
            # Verify genuine learned pedestrian root beliefs & omega_PED discrimination (zero runtime overwrites!)
            assert m_full["n_ped_time_samples"] > 0 and m_full["n_ped_edge_samples"] > 0
            assert m_full["ped_action_nll"] < 0.05
            assert m_full["ped_time_bin_nll"] < 0.50
            assert m_full["ped_edge_mean_omega_pos"] > m_full["ped_edge_mean_omega_neg"] + 0.25


# =============================================================================
# 5. Standalone `neural_dbn_pure` Safety, Pure MEU & Honest Gate I-D2 Ablations
# =============================================================================


def test_v22_standalone_pure_policy_multilane_pedestrian_and_id2_ablations() -> None:
    """Verify standalone `neural_dbn_pure` (ZERO MEU!) + pure `neural_dbn_meu` + honest I-D2 ablations."""
    torch.set_num_threads(4)
    dbn_v22, _ = load_trained_dbn(
        resolve_artifact_path(V22_DBN_CKPT), resolve_artifact_path(V22_DBN_META), verify_sha256=True, device="cpu"
    )
    pol_v22, _ = load_trained_policy(
        resolve_artifact_path(V22_POL_CKPT), resolve_artifact_path(V22_POL_META), verify_sha256=True, device="cpu"
    )
    meu_cfg = MEUConfig()  # Pure CS 238 v2.2 defaults: lambda_coll=2.0, gamma_dev=0.60
    net_cache = {}

    # Canonical held-out procedural VAL episodes spanning all 3 VAL topologies, 2-lane arterial & pedestrians
    val_check_specs = (
        VAL_MULTILANE_SUITE[0],  # val_arterial_2lane_50, seed=2000, rate=1.00, cars-only
        VAL_PEDS_SUITE[4],       # val_arterial_2lane_50, seed=2000, rate=0.90, ped=0.16
        VAL_PEDS_SUITE[0],       # val_grid2x2_125, seed=2000, rate=0.65, ped=0.15
        VAL_PEDS_SUITE[2],       # val_grid2x3_115, seed=2000, rate=0.70, ped=0.15
    )
    res_pure, trajs_pure = evaluate_policy_suite(
        dbn_v22, pol_v22, val_check_specs, mode="pure", ablation="none", network_cache=net_cache, return_trajectories=True
    )
    assert res_pure["total_veh_collisions"] == 0, f"Unexpected veh cols in pure mode: {res_pure['episodes']}"
    assert res_pure["total_ped_collisions"] == 0, f"Unexpected ped cols in pure mode: {res_pure['episodes']}"
    assert res_pure["min_obb_clearance_m"] is not None and res_pure["min_obb_clearance_m"] > 0.5
    assert res_pure["min_ped_clearance_m"] is not None and res_pure["min_ped_clearance_m"] > 0.5
    assert res_pure["completion_rate"] == 1.0
    assert res_pure["nonstop_rate"] >= 0.70
    assert res_pure["total_curve_auto_brake_steps"] <= 10
    assert res_pure["any_nan"] is False
    assert res_pure["max_kinematic_violation"] <= 1e-4

    # Pure CS 238 MEU (lambda_coll=2.0, gamma_dev=0.60) also runs cleanly with zero NaNs/kinematic violations
    res_meu, _ = evaluate_policy_suite(
        dbn_v22, pol_v22, val_check_specs, mode="meu", ablation="none", meu_config=meu_cfg, network_cache=net_cache
    )
    assert res_meu["any_nan"] is False and res_meu["max_kinematic_violation"] <= 1e-4
    assert res_meu["total_veh_collisions"] + res_meu["total_ped_collisions"] <= 2

    # Gate I-D2 Causal Ablations on standalone `neural_dbn_pure`: empty_edges, uniform_cpd, shuffled_parents MUST break safety!
    for abl in ("empty_edges", "uniform_cpd", "shuffled_parents"):
        m_abl, _ = evaluate_policy_suite(
            dbn_v22, pol_v22, val_check_specs, mode="pure", ablation=abl, ablation_seed=42, network_cache=net_cache
        )
        d_abl = compute_action_l1_delta(dbn_v22, pol_v22, trajs_pure, mode="pure", ablation=abl, ablation_seed=42)
        assert d_abl["action_L1_delta"] > 0.10, f"I-D2 failure: pure {abl} action_L1_delta={d_abl['action_L1_delta']} <= 0.10"
        tot_cols = m_abl["total_veh_collisions"] + m_abl["total_ped_collisions"]
        assert tot_cols >= 3, f"I-D2 failure: pure {abl} only had {tot_cols} total collisions (must genuinely break safety)!"
