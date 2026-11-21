"""Comprehensive verification & honesty-audit tests for Stage 3 Neural DBN (I-D1, I-D3, I-R2)."""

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
    validate_topology_and_seed_for_split,
)
from nextgen.dbn import (
    CandidateGraph,
    DBNBeliefCache,
    N_ACTION,
    N_TIME_BINS,
    NeuralDBNUpdater,
    PedestrianV2VState,
    UnlearnedPriorDBN,
    extract_candidate_graph,
    infer_dbn_posteriors,
    orient_candidate_graph,
)
from nextgen.env import TrafficSimulator, build_grid_network, generate_random_demand
from nextgen.policy.coordinator import resolve_artifact_path
from nextgen.train import evaluate_dbn_model, load_trained_dbn

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_PATH = resolve_artifact_path("outputs/nextgen/models/dbn_updater_stage3.pt")
META_PATH = resolve_artifact_path("outputs/nextgen/models/dbn_updater_stage3_meta.json")
MANIFEST_PATH = resolve_artifact_path("outputs/nextgen/datasets/manifest.json")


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

    # Collect 40 chronological steps of causal V2V snapshots
    jid = "J_0_0"
    seq_orig: list[tuple[float, list]] = []
    for _ in range(40):
        hoods = sim.get_intersection_neighborhoods()
        seq_orig.append((float(sim.t), list(hoods[jid])))
        sim.step({})

    # Construct mutated copy where EVERY observation at step > 20 is wildly perturbed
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

    # Assert exact bit-for-bit equality (max_abs_diff == 0.0) across ALL outputs at t <= 20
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

    # Verify that the t > 20 mutation actually changed future posteriors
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
    """Verify strict DAG acyclicity (even under adversarial priorities), normalization, entropy, JSON."""
    torch.set_num_threads(4)
    torch.manual_seed(13)

    net = build_grid_network(1, 1, fringe_length=110.0, name="dag_1x1")
    dem = generate_random_demand(net, seed=1025, duration_s=25.0, arrival_rate_veh_per_s=0.80)
    sim = TrafficSimulator(net, dem, dt_ctrl=0.10, dt_phys=0.02, signal_mode="none")

    jid = "J_0_0"
    best_cand: CandidateGraph | None = None
    for _ in range(150):
        hoods = sim.get_intersection_neighborhoods()
        vehs = hoods[jid]
        if len(vehs) >= 4:
            ped = PedestrianV2VState(
                id="ped_cross_0",
                x=102.5,
                y=110.0,
                yaw=math.pi * 0.5,
                v=1.35,
                junction_id=jid,
                crosswalk_id="J_0_0_cw_W",
                free_eta=1.2,
            )
            cand = extract_candidate_graph(jid, vehs, net, pedestrians=[ped])
            if cand.num_pairs >= 4 and len(cand.follow_pairs_ordered) >= 1:
                best_cand = cand
                break
        sim.step({})

    assert best_cand is not None, "Expected a multi-vehicle snapshot with FOLLOW, CONFLICT, and PEDESTRIAN pairs."

    # 1. Adversarial priority inversion stress test (follower given huge raw priority > crossing > leader)
    adv_raw = torch.zeros((best_cand.num_nodes,), dtype=torch.float32)
    for lead_idx, foll_idx in best_cand.follow_pairs_ordered:
        adv_raw[lead_idx] = -10.0
        adv_raw[foll_idx] = +10.0
    graph, eff_fin, eff_inf = orient_candidate_graph(best_cand, adv_raw, verify_dag=True)
    graph.assert_is_dag()
    order = graph.topological_order()
    assert len(order) == best_cand.num_nodes
    # Pedestrian must be root with +inf priority
    ped_idx = best_cand.node_ids.index("ped_cross_0")
    assert math.isinf(float(eff_inf[ped_idx].item())) and float(eff_inf[ped_idx].item()) > 0.0
    assert order[0] == ped_idx
    # Every FOLLOW edge must obey physical leader -> follower
    pos = {node: idx for idx, node in enumerate(order)}
    for lead_idx, foll_idx in best_cand.follow_pairs_ordered:
        assert pos[lead_idx] < pos[foll_idx]
        assert float(eff_fin[lead_idx].item()) > float(eff_fin[foll_idx].item())

    # 2. Full NeuralDBNUpdater forward + normalization + non-degenerate entropy + JSON serialization
    model = NeuralDBNUpdater()
    model.eval()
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

    # Non-degenerate entropy check
    ent_a = -(post.b_A * post.b_A.clamp_min(1e-7).log()).sum(dim=-1)
    ent_t = -(post.b_T * post.b_T.clamp_min(1e-7).log()).sum(dim=-1)
    assert float(ent_a.mean().item()) > 0.05 and float(ent_a.mean().item()) < math.log(N_ACTION)
    assert float(ent_t.mean().item()) > 0.05 and float(ent_t.mean().item()) < math.log(N_TIME_BINS)

    # Strict JSON inspectability (allow_nan=False rejects NaN / raw Infinity)
    s_dict = state.to_inspectable_dict()
    p_dict = post.to_inspectable_dict()
    s_raw = json.dumps(s_dict, allow_nan=False)
    p_raw = json.dumps(p_dict, allow_nan=False)
    assert json.loads(s_raw)["junction_id"] == jid
    assert json.loads(p_raw)["ablation"] == "none"

    # Latency benchmark (< 2.0 ms/step)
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

    # Perturb ONLY vehicle 1 while keeping vehicle 0 identical
    vehs_mut = list(vehs)
    vehs_mut[1] = replace(vehs_mut[1], v=0.5, a=-4.5, dist_to_junction=5.0)
    cand_b = extract_candidate_graph(jid, vehs_mut, net)

    with torch.no_grad():
        st_full, po_full = model.forward_junction(cand_a, DBNBeliefCache(), ablation="none")
        _, po_empty_a = model.forward_junction(cand_a, DBNBeliefCache(), ablation="empty_edges")
        _, po_empty_b = model.forward_junction(cand_b, DBNBeliefCache(), ablation="empty_edges")
        _, po_unif = model.forward_junction(cand_a, DBNBeliefCache(), ablation="uniform_cpd")
        _, po_shuf = model.forward_junction(cand_a, DBNBeliefCache(), ablation="shuffled_parents", ablation_seed=7)

    # Under empty_edges, edge weights are 0 and vehicle 0 has ZERO dependence on vehicle 1!
    assert float(po_empty_a.edge_probs_used.abs().max().item()) == 0.0
    assert torch.allclose(po_empty_a.b_A, po_empty_a.b_A_prior, atol=1e-6)
    assert torch.allclose(po_empty_a.b_T, po_empty_a.b_T_prior, atol=1e-6)
    assert torch.allclose(po_empty_a.p_yield, st_full.leak_yield, atol=1e-6)
    assert float((po_empty_a.b_A[0] - po_empty_b.b_A[0]).abs().max().item()) == 0.0
    assert float((po_empty_a.b_T[0] - po_empty_b.b_T[0]).abs().max().item()) == 0.0
    assert float((po_empty_a.p_yield[0] - po_empty_b.p_yield[0]).abs().max().item()) == 0.0

    # Under uniform_cpd, action and time posteriors are exactly uniform
    assert torch.allclose(po_unif.b_A, torch.full_like(po_unif.b_A, 1.0 / N_ACTION), atol=1e-5)
    assert torch.allclose(po_unif.b_T, torch.full_like(po_unif.b_T, 1.0 / N_TIME_BINS), atol=1e-5)

    # Under shuffled_parents, posteriors remain valid normalized probabilities
    assert torch.allclose(po_shuf.b_A.sum(dim=-1), torch.ones(cand_a.num_nodes), atol=1e-5)
    assert torch.allclose(po_shuf.b_T.sum(dim=-1), torch.ones(cand_a.num_nodes), atol=1e-5)

    # Invalid ablation raises ValueError
    with pytest.raises(ValueError):
        infer_dbn_posteriors(st_full, ablation="invalid_mode")  # type: ignore[arg-type]


def test_permutation_equivariance_and_se2_invariance() -> None:
    """Verify NeuralDBNUpdater is permutation-equivariant and features are SE(2)-invariant."""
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

    # 1. Manual node-index permutation on CandidateGraph (bypasses ID sorting to test true GNN equivariance!)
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

    # 2. SE(2) translation + rotation invariance of pure V2V features
    from nextgen.dbn.graph import _encode_directed_edge, _encode_vehicle_node

    theta = 1.17
    ct, st_sin = math.cos(theta), math.sin(theta)
    tx, ty = 423.5, -187.2
    jx, jy = net.junctions[jid].xy
    jx_r = ct * jx - st_sin * jy + tx
    jy_r = st_sin * jx + ct * jy + ty

    v0, v1 = vehs[0], vehs[1]
    v0_r = replace(
        v0,
        x=ct * v0.x - st_sin * v0.y + tx,
        y=st_sin * v0.x + ct * v0.y + ty,
        yaw=v0.yaw + theta,
    )
    v1_r = replace(
        v1,
        x=ct * v1.x - st_sin * v1.y + tx,
        y=st_sin * v1.x + ct * v1.y + ty,
        yaw=v1.yaw + theta,
    )
    nf_orig = _encode_vehicle_node(v0, (jx, jy), 2.5, 90.0)
    nf_rot = _encode_vehicle_node(v0_r, (jx_r, jy_r), 2.5, 90.0)
    assert np.allclose(nf_orig, nf_rot, atol=1e-5)

    ef_orig = _encode_directed_edge(v0.x, v0.y, v0.yaw, v0.v, v1.x, v1.y, v1.yaw, v1.v, 0, 1, 1.0, 2.0, 1.3, 2.1, 90.0)
    ef_rot = _encode_directed_edge(v0_r.x, v0_r.y, v0_r.yaw, v0_r.v, v1_r.x, v1_r.y, v1_r.yaw, v1_r.v, 0, 1, 1.0, 2.0, 1.3, 2.1, 90.0)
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

    # Every zero-shot test topology must be rejected by both validator and dataset generator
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

    # Zero-shot test seeds paired with train/val topology must also be rejected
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

    # Cross-split mismatch (val topology in train or train seed in val) must be rejected
    with pytest.raises(ValueError, match="I-R2"):
        validate_topology_and_seed_for_split("val_grid2x2_125", 2000, "train")
    with pytest.raises(ValueError, match="I-R2"):
        validate_topology_and_seed_for_split("train_grid2x2", 2000, "train")
    with pytest.raises(ValueError, match="I-R2"):
        validate_topology_and_seed_for_split("val_grid2x2_125", 1000, "val")


# =============================================================================
# I-D3: Trained Checkpoint Integrity & Held-Out VAL Calibration Gate
# =============================================================================


def test_trained_checkpoint_and_val_calibration_gate(tmp_path: Path) -> None:
    """I-D3: Checkpoint loads with weights_only=True, passes SHA-256, and beats Unlearned & empty_edges on VAL."""
    torch.set_num_threads(4)
    assert CKPT_PATH.exists(), f"Missing trained checkpoint at {CKPT_PATH}"
    assert META_PATH.exists(), f"Missing checkpoint metadata at {META_PATH}"
    assert MANIFEST_PATH.exists(), f"Missing dataset manifest at {MANIFEST_PATH}"

    # 1. Load checkpoint strictly with weights_only=True + SHA-256 verification
    model, meta = load_trained_dbn(CKPT_PATH, META_PATH, verify_sha256=True, device="cpu")
    assert 80_000 <= model.num_parameters <= 180_000, f"Unexpected param count: {model.num_parameters}"
    assert file_sha256(CKPT_PATH) == meta["checkpoint_sha256"]

    # Tampered checkpoint must fail SHA-256 verification
    tampered = tmp_path / "tampered.pt"
    tampered.write_bytes(CKPT_PATH.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_trained_dbn(tampered, META_PATH, verify_sha256=True)

    # 2. Load held-out VAL episodes verified by manifest SHA-256 (disjoint from train!)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    val_info = manifest["splits"]["val"]
    val_path = resolve_artifact_path(val_info["file"])
    val_eps = load_episode_dataset(val_path, expected_sha256=val_info["sha256"])
    assert len(val_eps) >= 2
    assert all(ep.split == "val" for ep in val_eps)
    assert all(ep.topology_name not in ZERO_SHOT_TEST_NAMES for ep in val_eps)

    # 3. Live held-out VAL evaluation across Full Neural DBN vs empty_edges vs UnlearnedPriorDBN
    m_full = evaluate_dbn_model(model, val_eps, ablation="none", verify_dag=True)
    m_empty = evaluate_dbn_model(model, val_eps, ablation="empty_edges")
    m_unlearned = evaluate_dbn_model(UnlearnedPriorDBN(), val_eps, ablation="none")

    # Gate I-D3: Full Neural DBN strictly beats BOTH UnlearnedPriorDBN and empty_edges on NLL, Brier, ECE!
    assert m_full["combined_nll"] < m_unlearned["combined_nll"], (m_full, m_unlearned)
    assert m_full["combined_nll"] < m_empty["combined_nll"], (m_full, m_empty)

    assert m_full["action_nll"] < m_unlearned["action_nll"]
    assert m_full["action_nll"] < m_empty["action_nll"]

    assert m_full["time_bin_nll"] < m_unlearned["time_bin_nll"]
    assert m_full["time_bin_nll"] < m_empty["time_bin_nll"]

    assert m_full["yield_nll"] < m_unlearned["yield_nll"]
    assert m_full["yield_nll"] < m_empty["yield_nll"]

    assert m_full["yield_brier"] < m_unlearned["yield_brier"]
    assert m_full["yield_brier"] < m_empty["yield_brier"]

    assert m_full["yield_ece"] < m_unlearned["yield_ece"]
    assert m_full["yield_ece"] < m_empty["yield_ece"]

    # High precedence accuracy (>= unlearned -free_eta anchor, M3-1) and sub-2ms inference speed
    assert m_full["precedence_acc"] >= m_unlearned["precedence_acc"], (
        f"M3-1: neural_dbn_full prec_acc {m_full['precedence_acc']} < unlearned {m_unlearned['precedence_acc']}"
    )
    assert m_full["precedence_acc"] >= 0.970, f"Low precedence_acc: {m_full['precedence_acc']}"
    assert m_full["mean_step_ms"] < 2.0, f"Slow inference: {m_full['mean_step_ms']} ms/step"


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

    # Cache A: vehicle previously at J_0_0 with extreme peaked prev_b_T (no prune called!)
    cache_switch = DBNBeliefCache()
    cache_switch.prev_junction[vid0] = "J_0_0"
    cache_switch.prev_b_T[vid0] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    cache_switch.prev_b_A[vid0] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)

    # Cache B: identical prev_b_A, but NO prev_b_T (fresh uniform time belief for J_0_1)
    cache_fresh_T = DBNBeliefCache()
    cache_fresh_T.prev_b_A[vid0] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)

    with torch.no_grad():
        _, po_switch = model.forward_junction(cand_j1, cache_switch, timestamp=float(sim.t))
        _, po_fresh = model.forward_junction(cand_j1, cache_fresh_T, timestamp=float(sim.t))

    # Switching from J_0_0 -> J_0_1 must produce bit-for-bit identical b_T_prior as fresh uniform T
    assert float((po_switch.b_T_prior[0] - po_fresh.b_T_prior[0]).abs().max().item()) == 0.0
    assert float((po_switch.b_A_prior[0] - po_fresh.b_A_prior[0]).abs().max().item()) == 0.0
    assert cache_switch.prev_junction[vid0] == "J_0_1"
