"""Comprehensive verification & honesty-audit tests for v2.2 Neural DBN (I-D1, I-D2, I-R2)."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from nextgen.data import (
    ALL_TOPOLOGIES,
    SPLIT_TOPOLOGIES,
    ZERO_SHOT_TEST_NAMES,
    ZERO_SHOT_TEST_SEEDS,
    assert_split_disjoint,
    file_sha256,
    generate_episode,
    load_episode_dataset,
    save_episode_dataset,
    validate_topology_and_seed_for_split,
)
from nextgen.dbn import (
    CandidateGraph,
    DBNBeliefCache,
    DBN_CHECKPOINT_SCHEMA_VERSION,
    DBN_GRAPH_SCHEMA_VERSION,
    EDGE_FEAT_DIM,
    EDGE_TYPE_PEDESTRIAN,
    NODE_FEAT_DIM,
    NODE_TYPE_PEDESTRIAN,
    N_ACTION,
    N_TIME_BINS,
    NeuralDBNUpdater,
    PedestrianV2VState,
    UnlearnedPriorDBN,
    extract_candidate_graph,
    infer_dbn_posteriors,
    orient_candidate_graph,
)
from nextgen.env import (
    TrafficSimulator,
    VehicleSpec,
    build_crosswalk_conflict_table,
    build_grid_network,
    generate_random_demand,
    make_custom_demand,
)
from nextgen.policy.coordinator import resolve_artifact_path
from nextgen.train import compute_junction_step_loss, evaluate_dbn_model, load_trained_dbn

LEGACY_CKPT_PATH = resolve_artifact_path("outputs/nextgen/models/dbn_updater_stage3.pt")
LEGACY_META_PATH = resolve_artifact_path("outputs/nextgen/models/dbn_updater_stage3_meta.json")


# =============================================================================
# I-D1: Bit-for-Bit Prefix Causality Test
# =============================================================================


@pytest.mark.parametrize("model_kind", ["neural", "unlearned"])
def test_prefix_causality_bit_for_bit(model_kind: str) -> None:
    """I-D1: Mutating ALL observations at t > 20 must produce 0.0 bit-for-bit diff for all t <= 20."""
    torch.set_num_threads(4)
    torch.manual_seed(7)

    net = build_grid_network(1, 1, fringe_length=110.0, name="causality_1x1")
    dem = generate_random_demand(net, seed=1011, duration_s=18.0, arrival_rate_veh_per_s=0.65)
    sim = TrafficSimulator(net, dem, dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")

    jid = "J_0_0"
    seq_orig: list[tuple[float, list]] = []
    for _ in range(40):
        hoods = sim.get_intersection_neighborhoods()
        seq_orig.append((float(sim.t), list(hoods[jid])))
        sim.step({})

    seq_mut: list[tuple[float, list]] = []
    for t_idx, (t_val, vehs) in enumerate(seq_orig):
        if t_idx <= 20:
            seq_mut.append((t_val, list(vehs)))
        else:
            wild = [
                replace(
                    st,
                    x=st.x + 17.5 * ((-1) ** k),
                    y=st.y - 19.2 * ((-1) ** k),
                    yaw=st.yaw + 1.9,
                    v=max(0.1, 13.5 - st.v),
                    a=-4.8 if k % 2 == 0 else 2.7,
                    dist_to_junction=max(-5.0, st.dist_to_junction * 0.35 + 12.0),
                    free_eta=0.4 + 3.1 * (k % 3),
                )
                for k, st in enumerate(vehs)
            ]
            seq_mut.append((t_val, wild))

    if model_kind == "neural":
        model: NeuralDBNUpdater | UnlearnedPriorDBN = NeuralDBNUpdater()
        model.eval()
    else:
        model = UnlearnedPriorDBN()

    def _run_seq(seq: list[tuple[float, list]]) -> list[tuple]:
        cache = DBNBeliefCache()
        out = []
        with torch.no_grad():
            for t_val, vehs in seq:
                cand = extract_candidate_graph(jid, vehs, net)
                state, post = model.forward_junction(cand, cache, timestamp=t_val, update_cache=True)
                out.append((state, post))
        return out

    res_orig = _run_seq(seq_orig)
    res_mut = _run_seq(seq_mut)

    checked_nonempty = 0
    for t_idx in range(21):
        st_a, po_a = res_orig[t_idx]
        st_b, po_b = res_mut[t_idx]
        assert st_a.graph.node_ids == st_b.graph.node_ids
        assert st_a.graph.edge_keys == st_b.graph.edge_keys
        if st_a.graph.num_nodes == 0:
            continue
        checked_nonempty += 1
        for name, ta, tb in (
            ("priority", st_a.priority, st_b.priority),
            ("edge_probs", st_a.edge_probs, st_b.edge_probs),
            ("temporal_A_cpd", st_a.temporal_A_cpd, st_b.temporal_A_cpd),
            ("temporal_T_cpd", st_a.temporal_T_cpd, st_b.temporal_T_cpd),
            ("obs_A_lik", st_a.obs_A_lik, st_b.obs_A_lik),
            ("obs_T_lik", st_a.obs_T_lik, st_b.obs_T_lik),
            ("pair_A_cpd", st_a.pair_A_cpd, st_b.pair_A_cpd),
            ("pair_T_shift_cpd", st_a.pair_T_shift_cpd, st_b.pair_T_shift_cpd),
            ("leak_yield", st_a.leak_yield, st_b.leak_yield),
            ("b_A", po_a.b_A, po_b.b_A),
            ("b_T", po_a.b_T, po_b.b_T),
            ("p_yield", po_a.p_yield, po_b.p_yield),
            ("p_overlap", po_a.p_overlap, po_b.p_overlap),
        ):
            if ta.numel() == 0:
                assert tb.numel() == 0
                continue
            diff = float((ta - tb).abs().max().item())
            assert diff == 0.0, f"I-D1 causality violation at t={t_idx} for {name}: max_abs_diff={diff}"

    assert checked_nonempty > 0, "Expected non-empty intersection snapshots in t <= 20."

    any_future_diff = False
    for t_idx in range(21, 40):
        _, po_a = res_orig[t_idx]
        _, po_b = res_mut[t_idx]
        if po_a.b_A.shape == po_b.b_A.shape and po_a.b_A.numel() > 0:
            if float((po_a.b_A - po_b.b_A).abs().max().item()) > 1e-4:
                any_future_diff = True
                break
    assert any_future_diff, "Future mutation at t > 20 should measurably alter t > 20 posteriors."


# =============================================================================
# DAG Acyclicity, Lane-Monotonicity, Pedestrians & Normalization Invariants
# =============================================================================


def test_dag_acyclicity_pedestrian_and_probability_invariants() -> None:
    """Verify v2.2 feature dims, strict DAG acyclicity, pedestrian root edge, normalization, JSON & latency."""
    torch.set_num_threads(4)
    torch.manual_seed(13)

    assert NODE_FEAT_DIM == 23
    assert EDGE_FEAT_DIM == 22

    net = build_grid_network(1, 1, fringe_length=110.0, name="dag_1x1")
    cw_table = build_crosswalk_conflict_table(net)
    dem = generate_random_demand(net, seed=1025, duration_s=25.0, arrival_rate_veh_per_s=0.80)
    sim = TrafficSimulator(net, dem, dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")

    jid = "J_0_0"
    best_cand: CandidateGraph | None = None
    for _ in range(150):
        hoods = sim.get_intersection_neighborhoods()
        vehs = hoods[jid]
        if len(vehs) >= 4:
            # Pick a crosswalk intersected by at least one active vehicle so EDGE_TYPE_PEDESTRIAN is exercised
            cw_id = None
            for st in vehs:
                if st.upcoming_movement_id is not None:
                    confs = cw_table.conflicts_for_movement(st.upcoming_movement_id)
                    if confs:
                        cw_id = confs[0].crosswalk_id
                        break
            assert cw_id is not None
            cw = cw_table.crosswalks[cw_id]
            mx = 0.5 * (cw.start_xy[0] + cw.end_xy[0])
            my = 0.5 * (cw.start_xy[1] + cw.end_xy[1])
            yaw_cw = math.atan2(cw.end_xy[1] - cw.start_xy[1], cw.end_xy[0] - cw.start_xy[0])
            ped = PedestrianV2VState(
                id="ped_cross_0",
                x=mx,
                y=my,
                yaw=yaw_cw,
                v=1.35,
                junction_id=jid,
                crosswalk_id=cw_id,
                free_eta=1.2,
            )
            cand = extract_candidate_graph(jid, vehs, net, pedestrians=[ped])
            has_ped_edge = any(int(et) == EDGE_TYPE_PEDESTRIAN for et in cand.pair_edge_type)
            if cand.num_pairs >= 4 and len(cand.follow_pairs_ordered) >= 1 and has_ped_edge:
                best_cand = cand
                break
        sim.step({})

    assert best_cand is not None, "Expected snapshot with FOLLOW, CONFLICT, and PEDESTRIAN pairs."
    assert best_cand.node_feats.shape == (best_cand.num_nodes, NODE_FEAT_DIM)
    assert best_cand.edge_feats_uv.shape == (best_cand.num_pairs, EDGE_FEAT_DIM)
    assert bool(np.isfinite(best_cand.node_feats).all())
    assert bool(np.isfinite(best_cand.edge_feats_uv).all())

    # 1. Adversarial priority inversion stress test
    adv_raw = torch.zeros((best_cand.num_nodes,), dtype=torch.float32)
    for lead_idx, foll_idx in best_cand.follow_pairs_ordered:
        adv_raw[lead_idx] = -10.0
        adv_raw[foll_idx] = +10.0
    graph, eff_fin, eff_inf = orient_candidate_graph(best_cand, adv_raw, verify_dag=True)
    graph.assert_is_dag()
    order = graph.topological_order()
    assert len(order) == best_cand.num_nodes
    ped_idx = best_cand.node_ids.index("ped_cross_0")
    assert math.isinf(float(eff_inf[ped_idx].item())) and float(eff_inf[ped_idx].item()) > 0.0
    assert order[0] == ped_idx
    pos = {node: idx for idx, node in enumerate(order)}
    for lead_idx, foll_idx in best_cand.follow_pairs_ordered:
        assert pos[lead_idx] < pos[foll_idx]
        assert float(eff_fin[lead_idx].item()) > float(eff_fin[foll_idx].item())

    # 2. Full NeuralDBNUpdater forward + normalization + widened priority_residual_bound + JSON + latency
    model = NeuralDBNUpdater()
    model.eval()
    assert model.priority_residual_bound == 3.0
    assert 80_000 <= model.num_parameters <= 180_000

    cache = DBNBeliefCache()
    with torch.no_grad():
        state, post = model.forward_junction(best_cand, cache, timestamp=float(sim.t), verify_dag=True)

    state.graph.assert_is_dag()
    assert torch.allclose(post.b_A.sum(dim=-1), torch.ones(best_cand.num_nodes), atol=1e-5)
    assert torch.allclose(post.b_T.sum(dim=-1), torch.ones(best_cand.num_nodes), atol=1e-5)
    assert torch.allclose(state.temporal_A_cpd.sum(dim=-1), torch.ones((best_cand.num_nodes, N_ACTION)), atol=1e-5)
    assert torch.allclose(state.temporal_T_cpd.sum(dim=-1), torch.ones((best_cand.num_nodes, N_TIME_BINS)), atol=1e-5)
    assert torch.allclose(state.obs_A_lik.sum(dim=-1), torch.ones(best_cand.num_nodes), atol=1e-5)
    assert torch.allclose(state.obs_T_lik.sum(dim=-1), torch.ones(best_cand.num_nodes), atol=1e-5)
    assert torch.allclose(state.pair_A_cpd.sum(dim=-1), torch.ones((state.graph.num_edges, N_ACTION)), atol=1e-5)
    assert torch.allclose(state.pair_T_shift_cpd.sum(dim=-1), torch.ones((state.graph.num_edges, N_TIME_BINS)), atol=1e-5)

    for t_name, tensor in (
        ("edge_probs", state.edge_probs),
        ("leak_yield", state.leak_yield),
        ("b_A", post.b_A),
        ("b_T", post.b_T),
        ("p_yield", post.p_yield),
        ("p_overlap", post.p_overlap),
    ):
        assert float(tensor.min().item()) >= 0.0, f"{t_name} < 0"
        assert float(tensor.max().item()) <= 1.0, f"{t_name} > 1"

    ent_a = -(post.b_A * post.b_A.clamp_min(1e-7).log()).sum(dim=-1)
    ent_t = -(post.b_T * post.b_T.clamp_min(1e-7).log()).sum(dim=-1)
    assert float(ent_a.mean().item()) > 0.05 and float(ent_a.mean().item()) < math.log(N_ACTION)
    assert float(ent_t.mean().item()) > 0.05 and float(ent_t.mean().item()) < math.log(N_TIME_BINS)

    s_raw = json.dumps(state.to_inspectable_dict(), allow_nan=False)
    p_raw = json.dumps(post.to_inspectable_dict(), allow_nan=False)
    assert json.loads(s_raw)["junction_id"] == jid
    assert json.loads(p_raw)["ablation"] == "none"

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(100):
            model.forward_junction(best_cand, DBNBeliefCache(), timestamp=float(sim.t))
    step_ms = (time.perf_counter() - t0) / 100.0 * 1000.0
    assert step_ms < 2.0, f"Inference latency {step_ms:.3f} ms/step exceeded 2.0 ms budget."


def test_causal_ablation_modes_and_ego_factorization() -> None:
    """Verify empty_edges isolates ego completely (zero neighbor leak), uniform_cpd, and shuffled_parents."""
    torch.set_num_threads(4)
    torch.manual_seed(21)

    net = build_grid_network(1, 1, fringe_length=110.0, name="ablation_1x1")
    dem = generate_random_demand(net, seed=1004, duration_s=20.0, arrival_rate_veh_per_s=0.70)
    sim = TrafficSimulator(net, dem, dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")

    jid = "J_0_0"
    vehs = []
    for _ in range(100):
        hoods = sim.get_intersection_neighborhoods()
        if len(hoods[jid]) >= 3:
            cand_try = extract_candidate_graph(jid, hoods[jid], net)
            if cand_try.num_pairs >= 2:
                vehs = list(hoods[jid])
                break
        sim.step({})
    assert len(vehs) >= 3

    model = NeuralDBNUpdater()
    model.eval()
    cand_a = extract_candidate_graph(jid, vehs, net)

    vehs_mut = list(vehs)
    vehs_mut[1] = replace(vehs_mut[1], v=0.5, a=-4.5, dist_to_junction=5.0)
    cand_b = extract_candidate_graph(jid, vehs_mut, net)

    with torch.no_grad():
        st_full, _ = model.forward_junction(cand_a, DBNBeliefCache(), ablation="none")
        _, po_empty_a = model.forward_junction(cand_a, DBNBeliefCache(), ablation="empty_edges")
        _, po_empty_b = model.forward_junction(cand_b, DBNBeliefCache(), ablation="empty_edges")
        _, po_unif = model.forward_junction(cand_a, DBNBeliefCache(), ablation="uniform_cpd")
        _, po_shuf = model.forward_junction(cand_a, DBNBeliefCache(), ablation="shuffled_parents", ablation_seed=7)

    assert float(po_empty_a.edge_probs_used.abs().max().item()) == 0.0
    assert torch.allclose(po_empty_a.b_A, po_empty_a.b_A_prior, atol=1e-6)
    assert torch.allclose(po_empty_a.b_T, po_empty_a.b_T_prior, atol=1e-6)
    assert torch.allclose(po_empty_a.p_yield, st_full.leak_yield, atol=1e-6)
    assert float((po_empty_a.b_A[0] - po_empty_b.b_A[0]).abs().max().item()) == 0.0
    assert float((po_empty_a.b_T[0] - po_empty_b.b_T[0]).abs().max().item()) == 0.0
    assert float((po_empty_a.p_yield[0] - po_empty_b.p_yield[0]).abs().max().item()) == 0.0

    assert torch.allclose(po_unif.b_A, torch.full_like(po_unif.b_A, 1.0 / N_ACTION), atol=1e-5)
    assert torch.allclose(po_unif.b_T, torch.full_like(po_unif.b_T, 1.0 / N_TIME_BINS), atol=1e-5)

    assert torch.allclose(po_shuf.b_A.sum(dim=-1), torch.ones(cand_a.num_nodes), atol=1e-5)
    assert torch.allclose(po_shuf.b_T.sum(dim=-1), torch.ones(cand_a.num_nodes), atol=1e-5)

    with pytest.raises(ValueError):
        infer_dbn_posteriors(st_full, ablation="invalid_mode")  # type: ignore[arg-type]


def test_permutation_equivariance_and_se2_invariance() -> None:
    """Verify NeuralDBNUpdater is permutation-equivariant and v2.2 vehicle/ped features are SE(2)-invariant."""
    torch.set_num_threads(4)
    torch.manual_seed(99)

    net = build_grid_network(1, 1, fringe_length=110.0, name="equiv_1x1")
    dem = generate_random_demand(net, seed=1008, duration_s=20.0, arrival_rate_veh_per_s=0.75)
    sim = TrafficSimulator(net, dem, dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")
    jid = "J_0_0"
    cand: CandidateGraph | None = None
    vehs = []
    for _ in range(120):
        hoods = sim.get_intersection_neighborhoods()
        if len(hoods[jid]) >= 4:
            c = extract_candidate_graph(jid, hoods[jid], net)
            if c.num_pairs >= 3:
                cand = c
                vehs = list(hoods[jid])
                break
        sim.step({})
    assert cand is not None

    n = cand.num_nodes
    perm = np.array([2, 0, 3, 1] + list(range(4, n)), dtype=np.int64)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(n, dtype=np.int64)

    cand_perm = CandidateGraph(
        junction_id=cand.junction_id,
        node_ids=tuple(cand.node_ids[i] for i in perm),
        node_types=cand.node_types[perm],
        node_feats=cand.node_feats[perm],
        free_conflict_eta=cand.free_conflict_eta[perm],
        priority_anchor=cand.priority_anchor[perm],
        pair_u=inv_perm[cand.pair_u],
        pair_v=inv_perm[cand.pair_v],
        pair_edge_type=cand.pair_edge_type,
        pair_conflict_subtype=cand.pair_conflict_subtype,
        pair_fixed_dir=cand.pair_fixed_dir,
        edge_feats_uv=cand.edge_feats_uv,
        edge_feats_vu=cand.edge_feats_vu,
        tau_in_u=cand.tau_in_u,
        tau_out_u=cand.tau_out_u,
        tau_in_v=cand.tau_in_v,
        tau_out_v=cand.tau_out_v,
        d_enter_u=cand.d_enter_u,
        d_exit_u=cand.d_exit_u,
        d_enter_v=cand.d_enter_v,
        d_exit_v=cand.d_exit_v,
        follow_gap_m=cand.follow_gap_m,
        overlap_uv=cand.overlap_uv,
        overlap_vu=cand.overlap_vu,
        follow_pairs_ordered=tuple((int(inv_perm[a]), int(inv_perm[b])) for a, b in cand.follow_pairs_ordered),
    )

    model = NeuralDBNUpdater()
    model.eval()
    with torch.no_grad():
        st_a, po_a = model.forward_junction(cand, DBNBeliefCache())
        st_b, po_b = model.forward_junction(cand_perm, DBNBeliefCache())

    assert torch.allclose(st_a.priority_finite[perm], st_b.priority_finite, atol=1e-5)
    assert torch.allclose(po_a.b_A[perm], po_b.b_A, atol=1e-5)
    assert torch.allclose(po_a.b_T[perm], po_b.b_T, atol=1e-5)
    assert torch.allclose(po_a.p_yield[perm], po_b.p_yield, atol=1e-5)

    # SE(2) translation + rotation invariance of v2.2 vehicle & edge features
    from nextgen.dbn.graph import _encode_directed_edge, _encode_vehicle_node

    theta = 1.17
    ct, st_sin = math.cos(theta), math.sin(theta)
    tx, ty = 423.5, -187.2
    jx, jy = net.junctions[jid].xy
    jx_r = ct * jx - st_sin * jy + tx
    jy_r = st_sin * jx + ct * jy + ty

    v0, v1 = vehs[0], vehs[1]
    v0_r = replace(v0, x=ct * v0.x - st_sin * v0.y + tx, y=st_sin * v0.x + ct * v0.y + ty, yaw=v0.yaw + theta)
    v1_r = replace(v1, x=ct * v1.x - st_sin * v1.y + tx, y=st_sin * v1.x + ct * v1.y + ty, yaw=v1.yaw + theta)

    nf_orig = _encode_vehicle_node(v0, (jx, jy), 2.5, 90.0, d_ref_enter_m=14.0, waiting_age_s=3.5)
    nf_rot = _encode_vehicle_node(v0_r, (jx_r, jy_r), 2.5, 90.0, d_ref_enter_m=14.0, waiting_age_s=3.5)
    assert np.allclose(nf_orig, nf_rot, atol=1e-5)

    ef_orig = _encode_directed_edge(
        v0.x, v0.y, v0.yaw, v0.v, v1.x, v1.y, v1.yaw, v1.v, 0, 1, 1.0, 2.0, 1.3, 2.1, 90.0,
        d_enter_dst=12.0, d_stop_dst=7.5,
    )
    ef_rot = _encode_directed_edge(
        v0_r.x, v0_r.y, v0_r.yaw, v0_r.v, v1_r.x, v1_r.y, v1_r.yaw, v1_r.v, 0, 1, 1.0, 2.0, 1.3, 2.1, 90.0,
        d_enter_dst=12.0, d_stop_dst=7.5,
    )
    assert np.allclose(ef_orig, ef_rot, atol=1e-5)


# =============================================================================
# I-R2: Split Disjointness & Dataset Guard Tests
# =============================================================================


def test_split_disjointness_and_ir2_guards() -> None:
    """I-R2: Verify train/val/zero_shot_test are strictly disjoint and test topologies/seeds are rejected."""
    assert_split_disjoint()

    train_names = {s.name for s in SPLIT_TOPOLOGIES["train"]}
    val_names = {s.name for s in SPLIT_TOPOLOGIES["val"]}
    test_names = {s.name for s in SPLIT_TOPOLOGIES["zero_shot_test"]}
    assert train_names == {
        "train_grid1x1",
        "train_grid2x2",
        "train_grid2x3_asym",
        "train_arterial_2lane",
        "train_grid2x2_short",
    }
    assert val_names == {"val_grid2x2_125", "val_grid2x3_115", "val_arterial_2lane_50"}
    assert test_names == {"unseen_grid3x3_asym", "unseen_grid4x4_city"}
    assert not (train_names & val_names)
    assert not (train_names & test_names)
    assert not (val_names & test_names)

    train_seeds = {sd for s in SPLIT_TOPOLOGIES["train"] for sd in s.seed_range}
    val_seeds = {sd for s in SPLIT_TOPOLOGIES["val"] for sd in s.seed_range}
    assert not (train_seeds & val_seeds)
    assert not (train_seeds & ZERO_SHOT_TEST_SEEDS)
    assert not (val_seeds & ZERO_SHOT_TEST_SEEDS)

    for test_topo in ZERO_SHOT_TEST_NAMES:
        spec = ALL_TOPOLOGIES[test_topo]
        with pytest.raises(ValueError, match="I-R2"):
            validate_topology_and_seed_for_split(test_topo, spec.seed_min, "train")
        with pytest.raises(ValueError, match="I-R2"):
            validate_topology_and_seed_for_split(test_topo, spec.seed_min, "val")
        with pytest.raises(ValueError, match="I-R2"):
            generate_episode(
                split="train",
                topology_name=test_topo,
                seed=spec.seed_min,
                arrival_rate_veh_per_s=0.4,
                policy_name="gap_weave",
                duration_s=5.0,
            )

    with pytest.raises(ValueError, match="I-R2"):
        generate_episode(
            split="train",
            topology_name="train_grid1x1",
            seed=5000,
            arrival_rate_veh_per_s=0.4,
            policy_name="gap_weave",
            duration_s=5.0,
        )
    with pytest.raises(ValueError, match="I-R2"):
        generate_episode(
            split="val",
            topology_name="val_grid2x2_125",
            seed=6005,
            arrival_rate_veh_per_s=0.4,
            policy_name="gap_weave",
            duration_s=5.0,
        )

    with pytest.raises(ValueError, match="I-R2"):
        validate_topology_and_seed_for_split("val_grid2x2_125", 2000, "train")
    with pytest.raises(ValueError, match="I-R2"):
        validate_topology_and_seed_for_split("train_grid2x2", 2000, "train")
    with pytest.raises(ValueError, match="I-R2"):
        validate_topology_and_seed_for_split("val_grid2x2_125", 1000, "val")


# =============================================================================
# v2.2 Fail-Loud Checkpoint Versioning & Round-Trip Integrity
# =============================================================================


def test_v22_checkpoint_fail_loud_on_legacy_and_roundtrip_sha256(tmp_path: Path) -> None:
    """v2.2 NeuralDBNUpdater fails loudly on legacy v2.0/v2.1 checkpoints & strict=False, round-trips cleanly."""
    torch.set_num_threads(4)
    torch.manual_seed(42)

    model = NeuralDBNUpdater()
    cfg = model.config_dict()
    assert cfg["schema_version"] == DBN_CHECKPOINT_SCHEMA_VERSION == "v2.2"
    assert cfg["node_feat_dim"] == NODE_FEAT_DIM == 23
    assert cfg["edge_feat_dim"] == EDGE_FEAT_DIM == 22
    assert cfg["priority_residual_bound"] == 3.0

    # 1. Fail loudly on strict=False
    with pytest.raises(ValueError, match="strict=False"):
        model.load_state_dict(model.state_dict(), strict=False)

    # 2. Fail loudly on legacy 17-dim/16-dim state_dict (never pad/truncate!)
    legacy_sd = {k: v.clone() for k, v in model.state_dict().items()}
    legacy_sd["node_encoder.0.weight"] = torch.zeros((model.d_model, 17), dtype=torch.float32)
    with pytest.raises(ValueError, match="Incompatible NeuralDBNUpdater checkpoint"):
        model.load_state_dict(legacy_sd, strict=True)

    # If old v2.0/v2.1 checkpoint exists on disk, loading it via load_trained_dbn MUST fail loudly
    if LEGACY_CKPT_PATH.exists():
        with pytest.raises(ValueError):
            load_trained_dbn(
                LEGACY_CKPT_PATH,
                LEGACY_META_PATH if LEGACY_META_PATH.exists() else None,
                verify_sha256=False,
                device="cpu",
            )

    # 3. Valid v2.2 checkpoint save + SHA-256 reload + tamper rejection
    ckpt_p = tmp_path / "dbn_v22.pt"
    meta_p = tmp_path / "dbn_v22_meta.json"
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ckpt_p)
    sha = file_sha256(ckpt_p)
    meta_p.write_text(
        json.dumps({"checkpoint_sha256": sha, "model_config": cfg}, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    reloaded, meta = load_trained_dbn(ckpt_p, meta_p, verify_sha256=True, device="cpu")
    assert meta["checkpoint_sha256"] == sha
    assert reloaded.priority_residual_bound == 3.0
    for k, v in model.state_dict().items():
        assert torch.equal(v, reloaded.state_dict()[k])

    tampered = tmp_path / "tampered.pt"
    tampered.write_bytes(ckpt_p.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_trained_dbn(tampered, meta_p, verify_sha256=True)


# =============================================================================
# v2.2 Dataset Supervision: Pedestrian Roots, Multi-Junction Spillover, Rollout
# =============================================================================


def test_v22_dataset_pedestrian_supervision_multijunction_spillover_and_causal_rollout(tmp_path: Path) -> None:
    """Verify v2.2 dataset supervises ped root nodes, fixes multi-junction spillover, and has 0 rollout crashes."""
    torch.set_num_threads(4)
    torch.manual_seed(101)

    # 1. Short-block 2x2 episode WITH pedestrians: 0 rollout collisions & non-empty pedestrian supervision!
    ep = generate_episode(
        split="train",
        topology_name="train_grid2x2_short",
        seed=1001,
        arrival_rate_veh_per_s=0.45,
        policy_name="gap_weave",
        duration_s=22.0,
        max_time_s=45.0,
        ped_rate_per_junction_s=0.20,
    )
    assert ep.sim_metrics["collision_pairs"] == 0, f"Causal rollout crashed vehicles: {ep.sim_metrics}"
    assert ep.sim_metrics.get("ped_collision_pairs", 0) == 0, f"Causal rollout hit pedestrian: {ep.sim_metrics}"

    ped_action_sup = 0
    ped_time_sup = 0
    ped_edge_sup = 0
    for step_samples in ep.timesteps:
        for s in step_samples:
            c = s.cand
            for i in range(c.num_nodes):
                if int(c.node_types[i]) == NODE_TYPE_PEDESTRIAN:
                    if bool(s.y_action_mask[i]):
                        ped_action_sup += 1
                        assert int(s.y_action[i]) in (1, 2)  # ACTION_CRUISE (1) or ACTION_YIELD (2)
                    if bool(s.y_time_mask[i]):
                        ped_time_sup += 1
                        assert 0 <= int(s.y_time_bin[i]) < N_TIME_BINS
            for e in range(c.num_pairs):
                if int(c.pair_edge_type[e]) == EDGE_TYPE_PEDESTRIAN and bool(s.y_edge_interact_mask[e]):
                    ped_edge_sup += 1

    assert ped_action_sup > 0, "Expected supervised pedestrian action labels (y_action_mask)!"
    assert ped_time_sup > 0, "Expected supervised pedestrian time-bin labels (y_time_mask)!"
    assert ped_edge_sup > 0, "Expected supervised pedestrian edge-interaction labels!"

    # 2. v2.2 dataset save/load round-trip & fail-loud rejection of legacy schema
    ds_path = tmp_path / "v22_eps.pt"
    ds_sha = save_episode_dataset([ep], ds_path)
    loaded = load_episode_dataset(ds_path, expected_sha256=ds_sha)
    assert len(loaded) == 1
    assert loaded[0].cohort_sha256 == ep.cohort_sha256
    assert loaded[0].ped_cohort_sha256 == ep.ped_cohort_sha256

    legacy_ds = tmp_path / "legacy_eps.pt"
    torch.save({"version": 1, "episodes": []}, legacy_ds)
    with pytest.raises(ValueError, match="Incompatible dataset schema"):
        load_episode_dataset(legacy_ds)

    # 3. CandidateGraph.from_tensor_dict fails loudly on mismatched schema/dims
    bad_cand = ep.timesteps[0][0].cand.to_tensor_dict()
    bad_cand["schema_version"] = "v2.0"
    with pytest.raises(ValueError, match="Incompatible CandidateGraph schema"):
        CandidateGraph.from_tensor_dict(bad_cand)
    assert DBN_GRAPH_SCHEMA_VERSION == "v2.2"

    # 4. Mini gradient & evaluation smoke test on v2.2 NeuralDBNUpdater with pedestrian supervision
    model = NeuralDBNUpdater()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cache = DBNBeliefCache()
    losses: list[torch.Tensor] = []
    for step_samples in ep.timesteps[:30]:
        for s in step_samples:
            st, po = model.forward_junction(s.cand, cache, timestamp=s.timestamp, update_cache=True)
            loss, _ = compute_junction_step_loss(st, po, s)
            if loss is not None:
                losses.append(loss)
    assert len(losses) > 0
    total_loss = sum(losses[1:], losses[0]) / float(len(losses))
    opt.zero_grad()
    total_loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    opt.step()

    m_eval = evaluate_dbn_model(model, loaded, ablation="none", verify_dag=True)
    assert math.isfinite(m_eval["combined_nll"])
    assert math.isfinite(m_eval["yield_brier"])


def test_v22_multijunction_delay_spillover_isolation() -> None:
    """Delay incurred yielding at J_0_0 MUST NOT spill over into J_0_1's y_yield / delta_t label!"""
    net = build_grid_network(1, 2, block_lengths_x=(90.0,), fringe_length=90.0, name="spillover_1x2")
    route_eb = ("W_0_to_J_0_0_0", "J_0_0_to_J_0_1_0", "J_0_1_to_E_0_0")
    edges_eb = tuple(net.lanes[l].edge_id for l in route_eb)
    specs = [VehicleSpec("v_ego", 0.0, route_eb[0], route_eb[-1], route_eb, edges_eb, v_max_mps=13.89)]
    sim = TrafficSimulator(net, make_custom_demand(net, specs, duration_s=10.0), signal_mode="none")

    # Force v_ego to brake to a near-stop BEFORE J_0_0 (~4.0s delay at J_0_0), then cruise completely free through J_0_1!
    def _forced_j0_delay_ctrl(s: TrafficSimulator) -> dict[str, float]:
        v2v = s.get_v2v_states()
        if "v_ego" not in v2v:
            return {}
        st = v2v["v_ego"]
        if st.current_junction == "J_0_0" and st.dist_to_junction < 28.0 and s.t < 11.5:
            return {"v_ego": -4.0 if st.v > 0.2 else 0.0}
        return {"v_ego": 2.8}

    # Record trajectory and check J_0_1 conditional delay via generate_episode helper logic
    from nextgen.dbn.graph import TIME_BIN_EDGES_S, compute_movement_free_eta_to_s

    snaps = []
    while not sim.is_done and sim.t < 40.0:
        v2v = sim.get_v2v_states()
        snaps.append((float(sim.t), v2v))
        sim.step(_forced_j0_delay_ctrl(sim))

    assert sim.episode_metrics()["completion_rate"] == 1.0
    # Find actual crossing time of J_0_1 movement midpoint
    mov_j1_id = "J_0_0_to_J_0_1_0->J_0_1_to_E_0_0"
    mov_j1 = net.movements[mov_j1_id]
    s_ref_j1 = 0.5 * mov_j1.length_m
    t_cross_j1 = None
    for t_val, vmap in snaps:
        st = vmap.get("v_ego")
        if st is not None and st.in_junction and st.upcoming_movement_id == mov_j1_id:
            if -float(st.dist_to_junction) >= s_ref_j1:
                t_cross_j1 = t_val
                break
    assert t_cross_j1 is not None

    # Once v_ego is on J_0_0_to_J_0_1_0 approaching J_0_1 at full speed, conditional delta_t at J_0_1 must be ~0 (bin 2)!
    checked_j1 = 0
    for t_val, vmap in snaps:
        st = vmap.get("v_ego")
        if (
            st is not None
            and st.current_junction == "J_0_1"
            and st.current_lane_id == "J_0_0_to_J_0_1_0"
            and st.v > 12.5
            and st.dist_to_junction > 10.0
        ):
            eta_free = compute_movement_free_eta_to_s(st, mov_j1, s_ref_j1)
            dt_rem = (t_cross_j1 - t_val) - eta_free
            assert abs(dt_rem) < 0.35, f"J_0_0 delay leaked into J_0_1 conditional delta_t={dt_rem:.3f}s!"
            assert int(np.searchsorted(TIME_BIN_EDGES_S, dt_rem, side="right")) in (1, 2, 3)
            checked_j1 += 1
    assert checked_j1 >= 5


@pytest.mark.parametrize("model_kind", ["neural", "unlearned"])
def test_cross_junction_cache_resets_time_belief(model_kind: str) -> None:
    """M3-3: Consecutive-step junction switch without prune() must reset prev_b_T to uniform."""
    torch.set_num_threads(4)
    torch.manual_seed(55)

    net = build_grid_network(1, 2, block_lengths_x=(70.0,), fringe_length=90.0, name="short_block_1x2")
    dem = generate_random_demand(net, seed=1015, duration_s=15.0, arrival_rate_veh_per_s=0.45)
    sim = TrafficSimulator(net, dem, dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")

    cand_j1: CandidateGraph | None = None
    for _ in range(150):
        hoods = sim.get_intersection_neighborhoods()
        if hoods["J_0_1"]:
            cand_j1 = extract_candidate_graph("J_0_1", hoods["J_0_1"], net)
            break
        sim.step({})
    assert cand_j1 is not None and cand_j1.num_nodes >= 1

    vid0 = cand_j1.node_ids[0]
    model: NeuralDBNUpdater | UnlearnedPriorDBN = NeuralDBNUpdater() if model_kind == "neural" else UnlearnedPriorDBN()
    if isinstance(model, torch.nn.Module):
        model.eval()

    cache_switch = DBNBeliefCache()
    cache_switch.prev_junction[vid0] = "J_0_0"
    cache_switch.prev_b_T[vid0] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    cache_switch.prev_b_A[vid0] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)

    cache_fresh_T = DBNBeliefCache()
    cache_fresh_T.prev_b_A[vid0] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)

    with torch.no_grad():
        _, po_switch = model.forward_junction(cand_j1, cache_switch, timestamp=float(sim.t))
        _, po_fresh = model.forward_junction(cand_j1, cache_fresh_T, timestamp=float(sim.t))

    assert float((po_switch.b_T_prior[0] - po_fresh.b_T_prior[0]).abs().max().item()) == 0.0
    assert float((po_switch.b_A_prior[0] - po_fresh.b_A_prior[0]).abs().max().item()) == 0.0
    assert cache_switch.prev_junction[vid0] == "J_0_1"
