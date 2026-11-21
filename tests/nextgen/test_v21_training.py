"""Milestone V2.1-B verification tests: multi-lane grid geometry, I-R2 split disjointness,
dataset integrity, V2.1 DBN & Policy weights_only + SHA-256 loading, I-D1 bit-for-bit prefix
causality (0.00e+00), I-D3 held-out VAL calibration (all 3 regimes incl. on-policy Time-Bin NLL),
I-D2 causal ablations, and 0 collisions on multi-lane & pedestrian VAL.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from nextgen.data.dataset import (
    EpisodeRecord,
    file_sha256,
    generate_episode,
)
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
from nextgen.dbn.cpd import DBNBeliefCache
from nextgen.dbn.graph import N_TIME_BINS, extract_candidate_graph
from nextgen.dbn.neural_updater import NeuralDBNUpdater, UnlearnedPriorDBN
from nextgen.env.demand import generate_random_demand
from nextgen.env.geometry import obb_signed_distance
from nextgen.env.network import build_grid_network
from nextgen.env.pedestrians import build_crosswalk_conflict_table, generate_pedestrian_demand
from nextgen.env.simulator import TrafficSimulator
from nextgen.policy.coordinator import EmergentDBNCoordinator, resolve_artifact_path
from nextgen.policy.meu import MEUConfig
from nextgen.policy.weaving_policy import DBNWeavingPolicy
from nextgen.train.train_dbn import evaluate_dbn_model, load_trained_dbn
from nextgen.train.train_policy import load_trained_policy
from nextgen.train.train_v21 import (
    PolicyEvalSpec,
    V21_TRAIN_PLAN,
    V21_VAL_PLAN,
    VAL_MULTILANE_SUITE,
    VAL_PHASE1_CARS_SUITE,
    VAL_PHASE2_PEDS_SUITE,
    compute_v21_action_l1_delta,
    evaluate_v21_policy_suite,
    load_v21_datasets,
    make_v21_split_episode,
)

V21_DATASET_DIR = "outputs/nextgen/datasets_v21"
V21_DBN_CKPT = "outputs/nextgen/models/dbn_updater_v21.pt"
V21_DBN_META = "outputs/nextgen/models/dbn_updater_v21_meta.json"
V21_POL_CKPT = "outputs/nextgen/models/weaving_policy_v21.pt"
V21_POL_META = "outputs/nextgen/models/weaving_policy_v21_meta.json"


# =============================================================================
# 1. Step 3: Multi-Lane Grid Geometry, Signals, Crosswalks & 1-Lane Bit-Parity
# =============================================================================


def test_build_grid_network_multilane_2lane_geometry_conflicts_signals_crosswalks() -> None:
    """Verify lanes_per_direction=2 creates clean 2-lane right-hand geometry, conflicts, signals, crosswalks."""
    net = build_grid_network(
        1,
        2,
        block_lengths_x=(40.0,),
        lanes_per_direction=2,
        lane_width=3.5,
        speed_limit=13.89,
        fringe_length=90.0,
        name="test_arterial_2lane",
    )
    assert len(net.intersections) == 2
    assert len(net.entry_lane_ids) == 12
    assert len(net.exit_lane_ids) == 12

    # Verify strict 3.5 m separation between parallel same-direction lanes & opposing inner lanes
    eb_outer = net.lanes["W_0_to_J_0_0_0"]
    eb_inner = net.lanes["W_0_to_J_0_0_1"]
    wb_inner = net.lanes["J_0_0_to_W_0_1"]
    wb_outer = net.lanes["J_0_0_to_W_0_0"]
    assert eb_outer.lane_index == 0 and eb_inner.lane_index == 1
    assert abs((eb_inner.path.xy[0, 1] - eb_outer.path.xy[0, 1]) - 3.5) < 1e-6
    assert abs((wb_inner.path.xy[0, 1] - eb_inner.path.xy[0, 1]) - 3.5) < 1e-6
    assert abs((wb_outer.path.xy[0, 1] - wb_inner.path.xy[0, 1]) - 3.5) < 1e-6

    # Check interior 40m block length is clean (> 5m after 2 * 12m setbacks = 16.0m)
    int_lane = net.lanes["J_0_0_to_J_0_1_0"]
    assert abs(int_lane.length_m - 16.0) < 1e-4

    # Verify lane-discipline movements: right lane (_0) -> S/R only; left lane (_1) -> S/L only
    j0 = net.junctions["J_0_0"]
    assert len(j0.movement_ids) == 16
    for lid in j0.incoming_lane_ids:
        lane = net.lanes[lid]
        turns = {m.turn for m in net.outgoing_movements(lid)}
        if lane.lane_index == 0:
            assert turns == {"S", "R"}, f"Outer lane {lid} had unexpected turns {turns}"
        else:
            assert turns == {"S", "L"}, f"Inner lane {lid} had unexpected turns {turns}"

    # Parallel straight, opposing straight, and opposing left turns MUST NOT conflict
    eb_s0 = "W_0_to_J_0_0_0->J_0_0_to_J_0_1_0"
    eb_s1 = "W_0_to_J_0_0_1->J_0_0_to_J_0_1_1"
    wb_s0 = "J_0_1_to_J_0_0_0->J_0_0_to_W_0_0"
    wb_s1 = "J_0_1_to_J_0_0_1->J_0_0_to_W_0_1"
    eb_l1 = "W_0_to_J_0_0_1->J_0_0_to_N_0_1"
    wb_l1 = "J_0_1_to_J_0_0_1->J_0_0_to_S_0_1"
    nb_s0 = "S_0_to_J_0_0_0->J_0_0_to_N_0_0"
    nb_s1 = "S_0_to_J_0_0_1->J_0_0_to_N_0_1"

    assert net.conflict_between(eb_s0, eb_s1) is None
    assert net.conflict_between(eb_s0, wb_s0) is None
    assert net.conflict_between(eb_s1, wb_s1) is None
    assert net.conflict_between(eb_l1, wb_l1) is None

    # Perpendicular straight & left-vs-both-oncoming-lanes MUST have exact swept-OBB crossing conflicts
    for ma_id, mb_id in ((eb_s0, nb_s0), (eb_s1, nb_s1), (eb_l1, wb_s0), (eb_l1, wb_s1)):
        cz = net.conflict_between(ma_id, mb_id)
        assert cz is not None and cz.conflict_type == "crossing", f"Missing crossing conflict ({ma_id}, {mb_id})"
        ma, mb = net.movements[ma_id], net.movements[mb_id]
        xa, ya, yawa, _ = ma.path.eval_scalar(0.5 * (cz.s_enter_a + cz.s_exit_a))
        xb, yb, yawb, _ = mb.path.eval_scalar(0.5 * (cz.s_enter_b + cz.s_exit_b))
        coll, sd = obb_signed_distance((xa, ya), yawa, 4.5, 1.85, (xb, yb), yawb, 4.5, 1.85)
        assert coll is True and sd < 0.0

    # Valid protected NEMA signals by default, AND valid split signals on explicit request
    for j in net.intersections:
        assert j.signal_plan is not None
        assert j.signal_plan.program_id == "nema_nema_protected"
        assert j.signal_plan.is_valid is True, f"{j.junction_id}: {j.signal_plan.validation_errors}"

    net_split = build_grid_network(1, 2, block_lengths_x=(40.0,), lanes_per_direction=2, signal_style="split")
    for j in net_split.intersections:
        assert j.signal_plan is not None and j.signal_plan.is_valid is True

    # Crosswalks span full 4-lane roadway width (2 * 2 * 3.5 = 14.0 m + 1.0 m aprons = 15.0 m)
    cw_table = build_crosswalk_conflict_table(net)
    for j in net.intersections:
        assert len(j.crosswalks) == 4
        for cw in j.crosswalks:
            cw_len = math.hypot(cw.end_xy[0] - cw.start_xy[0], cw.end_xy[1] - cw.start_xy[1])
            assert abs(cw_len - 15.0) < 1e-6, f"Crosswalk {cw.crosswalk_id} len {cw_len} != 15.0 m"
            # Must conflict with all movements entering/exiting that leg (both lanes!)
            assert len(cw_table.conflicts_for_crosswalk(cw.crosswalk_id)) >= 8

    # Invalid lanes_per_direction rejected
    with pytest.raises(ValueError):
        build_grid_network(1, 1, lanes_per_direction=0)


def test_build_grid_network_single_lane_bit_for_bit_backward_compat() -> None:
    """Verify lanes_per_direction=1 default matches explicit 1-lane and exact Stage 1 geometry."""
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
        if ja.signal_plan is not None:
            assert jb.signal_plan is not None
            assert ja.signal_plan.program_id == "nema_split"
            assert ja.signal_plan.phases == jb.signal_plan.phases
            # Exact Stage 1 1-lane crosswalk span (2 * (3.5 + 0.5) = 8.0m)
            for cw in ja.crosswalks:
                assert abs(math.hypot(cw.end_xy[0] - cw.start_xy[0], cw.end_xy[1] - cw.start_xy[1]) - 8.0) < 1e-12


# =============================================================================
# 2. I-R2 Strict Disjointness Across Expanded Procedural Topologies & Datasets
# =============================================================================


def test_ir2_strict_disjointness_with_v21_topologies_and_plans() -> None:
    """I-R2: New TRAIN/VAL topologies are strictly procedural and disjoint from ZERO_SHOT_TEST."""
    assert_split_disjoint()

    train_names = {s.name for s in TRAIN_TOPOLOGIES}
    val_names = {s.name for s in VAL_TOPOLOGIES}
    test_names = {s.name for s in SPLIT_TOPOLOGIES["zero_shot_test"]}

    assert {"train_arterial_2lane", "train_grid2x2_short"} <= train_names
    assert "val_arterial_2lane_50" in val_names
    assert test_names == {"unseen_grid3x3_asym", "unseen_grid4x4_city"}
    assert not (train_names & val_names)
    assert not (train_names & test_names)
    assert not (val_names & test_names)

    # Verify V21_TRAIN_PLAN, V21_VAL_PLAN, and all VAL eval suites never touch ZERO_SHOT_TEST
    for item in V21_TRAIN_PLAN:
        assert item.split == "train"
        assert item.topology_name in train_names
        assert item.topology_name not in ZERO_SHOT_TEST_NAMES
        assert item.seed not in ZERO_SHOT_TEST_SEEDS
        validate_topology_and_seed_for_split(item.topology_name, item.seed, "train")

    for item in V21_VAL_PLAN:
        assert item.split == "val"
        assert item.topology_name in val_names
        assert item.topology_name not in ZERO_SHOT_TEST_NAMES
        assert item.seed not in ZERO_SHOT_TEST_SEEDS
        validate_topology_and_seed_for_split(item.topology_name, item.seed, "val")

    for suite in (VAL_PHASE1_CARS_SUITE, VAL_PHASE2_PEDS_SUITE, VAL_MULTILANE_SUITE):
        for sp in suite:
            assert sp.topology_name in val_names
            assert sp.seed not in ZERO_SHOT_TEST_SEEDS
            validate_topology_and_seed_for_split(sp.topology_name, sp.seed, "val")

    # Runtime I-R2 rejection for ZERO_SHOT_TEST in make_v21_split_episode & generate_episode
    for t_name in ZERO_SHOT_TEST_NAMES:
        spec = ALL_TOPOLOGIES[t_name]
        with pytest.raises(ValueError, match="I-R2"):
            make_v21_split_episode(t_name, spec.seed_min, "train", duration_s=5.0)
        with pytest.raises(ValueError, match="I-R2"):
            make_v21_split_episode(t_name, spec.seed_min, "val", duration_s=5.0)
        with pytest.raises(ValueError, match="I-R2"):
            generate_episode(
                split="train",
                topology_name=t_name,
                seed=spec.seed_min,
                arrival_rate_veh_per_s=0.5,
                policy_name="gap_weave",
                duration_s=5.0,
            )


# =============================================================================
# 3. V2.1 Checkpoints: weights_only=True, SHA-256, Architecture & I-D1 Causality
# =============================================================================


def test_v21_checkpoints_weights_only_sha256_and_id1_prefix_causality(tmp_path: Path) -> None:
    """Verify weights_only=True + SHA-256 + exact 154K/62K param counts + 0.00e+00 I-D1 prefix causality."""
    torch.set_num_threads(4)
    dbn_p = resolve_artifact_path(V21_DBN_CKPT)
    dbn_m_p = resolve_artifact_path(V21_DBN_META)
    pol_p = resolve_artifact_path(V21_POL_CKPT)
    pol_m_p = resolve_artifact_path(V21_POL_META)

    assert dbn_p.exists(), f"Missing V2.1 DBN checkpoint: {dbn_p}"
    assert dbn_m_p.exists(), f"Missing V2.1 DBN meta: {dbn_m_p}"
    assert pol_p.exists(), f"Missing V2.1 Policy checkpoint: {pol_p}"
    assert pol_m_p.exists(), f"Missing V2.1 Policy meta: {pol_m_p}"

    dbn_v21, dbn_meta = load_trained_dbn(dbn_p, dbn_m_p, verify_sha256=True, device="cpu")
    pol_v21, pol_meta = load_trained_policy(pol_p, pol_m_p, verify_sha256=True, device="cpu")

    # Exact compact 154K DBN & 62K Policy architecture + 7-bin schema preserved (ZERO bloat!)
    assert dbn_v21.num_parameters == NeuralDBNUpdater().num_parameters == 154_289
    assert pol_v21.num_parameters == DBNWeavingPolicy().num_parameters == 61_988
    assert N_TIME_BINS == 7
    assert file_sha256(dbn_p) == dbn_meta["checkpoint_sha256"]
    assert file_sha256(pol_p) == pol_meta["checkpoint_sha256"]

    # Strict RFC 8259 JSON compliance for both meta ledgers
    json.dumps(dbn_meta, allow_nan=False)
    json.dumps(pol_meta, allow_nan=False)

    # Tamper detection on BOTH checkpoints
    bad_dbn = tmp_path / "tampered_dbn_v21.pt"
    bad_dbn.write_bytes(dbn_p.read_bytes() + b"\x01")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_trained_dbn(bad_dbn, dbn_m_p, verify_sha256=True)

    bad_pol = tmp_path / "tampered_pol_v21.pt"
    bad_pol.write_bytes(pol_p.read_bytes() + b"\x01")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_trained_policy(bad_pol, pol_m_p, verify_sha256=True)

    # I-D1 Bit-for-Bit Prefix Causality (0.00e+00) on 2-lane arterial WITH crosswalk pedestrians!
    net, _, _, sim = make_v21_split_episode(
        "val_arterial_2lane_50", 2005, "val", duration_s=22.0, arrival_rate_veh_per_s=0.95, ped_rate_per_junction_s=0.18
    )
    seq_orig: list[tuple[float, dict, dict]] = []
    for _ in range(45):
        v2v = sim.get_v2v_states()
        ped = sim.get_pedestrian_v2x_states()
        seq_orig.append((float(sim.t), dict(v2v), dict(ped)))
        sim.step({})

    cut = 22
    seq_mut: list[tuple[float, dict, dict]] = []
    for k, (t_val, v2v, ped) in enumerate(seq_orig):
        if k <= cut:
            seq_mut.append((t_val, v2v, ped))
        else:
            wild_v2v = {
                vid: replace(
                    st,
                    x=st.x + 14.0,
                    y=st.y - 11.0,
                    v=max(0.1, 12.0 - st.v),
                    a=-4.5,
                    dist_to_junction=max(-3.0, st.dist_to_junction * 0.4),
                )
                for vid, st in v2v.items()
            }
            wild_ped = {
                pid: replace(p, u_along_crosswalk=0.5 * p.crosswalk_len, state="crossing", est_time_to_step_off_s=0.0)
                for pid, p in ped.items()
            }
            seq_mut.append((t_val, wild_v2v, wild_ped))

    for mode in ("pure", "meu"):
        c_a = EmergentDBNCoordinator(dbn_v21, pol_v21, mode=mode, deterministic=True)
        c_b = EmergentDBNCoordinator(dbn_v21, pol_v21, mode=mode, deterministic=True)
        c_a.reset(net)
        c_b.reset(net)

        max_prefix_diff = 0.0
        max_future_diff = 0.0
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
# 4. I-D3 Held-Out VAL Calibration Gate Across All 3 Regimes (Incl. On-Policy!)
# =============================================================================


def test_v21_dbn_id3_held_out_val_calibration_all_three_regimes() -> None:
    """I-D3: dbn_updater_v21 strictly beats empty_edges, shuffled_parents, uniform_cpd, unlearned on ALL 3 VAL regimes."""
    torch.set_num_threads(4)
    dbn_v21, _ = load_trained_dbn(
        resolve_artifact_path(V21_DBN_CKPT),
        resolve_artifact_path(V21_DBN_META),
        verify_sha256=True,
        device="cpu",
    )
    ds_groups, manifest, _ = load_v21_datasets(V21_DATASET_DIR)
    assert manifest["splits_disjoint_verified"] is True

    unlearned = UnlearnedPriorDBN()
    for regime in ("val_behavioral", "val_onpolicy", "val_pedestrian"):
        eps: list[EpisodeRecord] = ds_groups[regime]
        assert len(eps) >= 3
        assert all(ep.split == "val" and ep.topology_name not in ZERO_SHOT_TEST_NAMES for ep in eps)

        m_full = evaluate_dbn_model(dbn_v21, eps, ablation="none", verify_dag=True)
        m_empty = evaluate_dbn_model(dbn_v21, eps, ablation="empty_edges")
        m_shuf = evaluate_dbn_model(dbn_v21, eps, ablation="shuffled_parents", ablation_seed=42)
        m_unif = evaluate_dbn_model(dbn_v21, eps, ablation="uniform_cpd")
        m_unlrn = evaluate_dbn_model(unlearned, eps, ablation="none")

        for name, base in (
            ("empty_edges", m_empty),
            ("shuffled_parents", m_shuf),
            ("uniform_cpd", m_unif),
            ("unlearned_prior_dbn", m_unlrn),
        ):
            assert m_full["combined_nll"] < base["combined_nll"], (
                f"[{regime}] combined_nll {m_full['combined_nll']} not < {name} {base['combined_nll']}"
            )
            assert m_full["time_bin_nll"] < base["time_bin_nll"], (
                f"[{regime}] time_bin_nll {m_full['time_bin_nll']} not < {name} {base['time_bin_nll']}"
            )
            assert m_full["action_nll"] < base["action_nll"], (
                f"[{regime}] action_nll {m_full['action_nll']} not < {name} {base['action_nll']}"
            )
            assert m_full["yield_nll"] < base["yield_nll"], (
                f"[{regime}] yield_nll {m_full['yield_nll']} not < {name} {base['yield_nll']}"
            )
            assert m_full["yield_brier"] < base["yield_brier"], (
                f"[{regime}] yield_brier {m_full['yield_brier']} not < {name} {base['yield_brier']}"
            )

        assert m_full["yield_ece"] < m_unlrn["yield_ece"], f"[{regime}] ECE vs unlearned failed"
        assert m_full["yield_ece"] < m_unif["yield_ece"], f"[{regime}] ECE vs uniform_cpd failed"
        if regime in ("val_onpolicy", "val_pedestrian"):
            assert m_full["yield_ece"] < m_empty["yield_ece"], f"[{regime}] ECE vs empty_edges failed"
            assert m_full["yield_ece"] <= 0.04, f"[{regime}] High yield_ece: {m_full['yield_ece']}"
        assert m_full["precedence_acc"] >= m_unlrn["precedence_acc"], (
            f"[{regime}] prec_acc {m_full['precedence_acc']} < unlearned {m_unlrn['precedence_acc']}"
        )
        if regime == "val_onpolicy":
            assert m_full["precedence_acc"] >= 0.970, f"[{regime}] Low precedence_acc: {m_full['precedence_acc']}"
        assert m_full["mean_step_ms"] < 2.5, f"[{regime}] Slow DBN step: {m_full['mean_step_ms']} ms"


# =============================================================================
# 5. Zero Collisions on Multi-Lane & Pedestrian VAL + Gate I-D2 Causal Ablations
# =============================================================================


def test_v21_policy_zero_collisions_multilane_pedestrian_and_id2_ablations() -> None:
    """Verify 0 veh/ped collisions on multi-lane + pedestrian VAL, strict I-P3, and Gate I-D2 ablations."""
    torch.set_num_threads(4)
    dbn_v21, _ = load_trained_dbn(
        resolve_artifact_path(V21_DBN_CKPT),
        resolve_artifact_path(V21_DBN_META),
        verify_sha256=True,
        device="cpu",
    )
    pol_v21, _ = load_trained_policy(
        resolve_artifact_path(V21_POL_CKPT),
        resolve_artifact_path(V21_POL_META),
        verify_sha256=True,
        device="cpu",
    )
    meu_cfg = MEUConfig(lambda_coll=100.0, gamma_dev=0.08)
    net_cache = {}

    # 1. Multi-lane 2-lane arterial + crosswalk pedestrians on held-out VAL
    val_check_specs = (
        PolicyEvalSpec("val_arterial_2lane_50", 2000, 1.00, 0.0, 35.0, 95.0),
        PolicyEvalSpec("val_arterial_2lane_50", 2001, 0.90, 0.15, 35.0, 95.0),
        PolicyEvalSpec("val_grid2x2_125", 2000, 0.75, 0.15, 35.0, 95.0),
        PolicyEvalSpec("val_grid2x3_115", 2001, 0.80, 0.15, 35.0, 95.0),
    )
    res_meu, trajs_meu = evaluate_v21_policy_suite(
        dbn_v21,
        pol_v21,
        val_check_specs,
        mode="meu",
        ablation="none",
        meu_config=meu_cfg,
        network_cache=net_cache,
        return_trajectories=True,
    )
    assert res_meu["total_veh_collisions"] == 0, f"Unexpected veh cols on V2.1 VAL: {res_meu['episodes']}"
    assert res_meu["total_ped_collisions"] == 0, f"Unexpected ped cols on V2.1 VAL: {res_meu['episodes']}"
    assert res_meu["min_obb_clearance_m"] is not None and res_meu["min_obb_clearance_m"] > 0.0
    assert res_meu["min_ped_clearance_m"] is not None and res_meu["min_ped_clearance_m"] > 0.0
    assert all(ep["n_peds"] > 0 for ep in res_meu["episodes"] if ep["ped_rate"] > 0.0)
    assert res_meu["completion_rate"] == 1.0
    assert res_meu["nonstop_rate"] >= 0.70
    assert res_meu["any_nan"] is False
    assert res_meu["max_kinematic_violation"] <= 1e-4

    # 2. Gate I-D2 Causal Ablations: empty_edges, uniform_cpd, shuffled_parents must shift actions > 0.1 & degrade outcomes!
    abls = {}
    for abl in ("empty_edges", "uniform_cpd", "shuffled_parents"):
        m_abl, _ = evaluate_v21_policy_suite(
            dbn_v21,
            pol_v21,
            val_check_specs,
            mode="meu",
            ablation=abl,
            ablation_seed=42,
            meu_config=meu_cfg,
            network_cache=net_cache,
        )
        d_abl = compute_v21_action_l1_delta(
            dbn_v21,
            pol_v21,
            trajs_meu,
            mode="meu",
            ablation=abl,
            ablation_seed=42,
            meu_config=meu_cfg,
        )
        abls[abl] = (m_abl, d_abl)
        assert d_abl["action_L1_delta"] > 0.10, f"I-D2 failure: {abl} action_L1_delta={d_abl['action_L1_delta']} <= 0.10"

    # empty_edges & shuffled_parents MUST suffer collisions (proving ZERO DBN bypass!)
    emp_cols = abls["empty_edges"][0]["total_veh_collisions"] + abls["empty_edges"][0]["total_ped_collisions"]
    shuf_cols = abls["shuffled_parents"][0]["total_veh_collisions"] + abls["shuffled_parents"][0]["total_ped_collisions"]
    assert emp_cols >= 5, f"I-D2 failure: empty_edges only had {emp_cols} total collisions!"
    assert shuf_cols >= 2, f"I-D2 failure: shuffled_parents only had {shuf_cols} total collisions!"
    # uniform_cpd MUST severely degrade delay or collisions
    unif_m = abls["uniform_cpd"][0]
    assert (
        unif_m["mean_delay_s"] > res_meu["mean_delay_s"] * 1.25
        or (unif_m["total_veh_collisions"] + unif_m["total_ped_collisions"]) >= 2
    ), f"I-D2 failure: uniform_cpd did not degrade ({unif_m['mean_delay_s']}s vs {res_meu['mean_delay_s']}s)"
